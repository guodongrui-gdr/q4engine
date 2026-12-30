#include "engine/tokenizer/chat_adapter.hpp"
#include "engine/core/json.hpp"
#include "engine/tokenizer/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4::engine {

namespace {

std::string_view trim_ascii_ws(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return s;
}

bool is_valid_reasoning_effort(std::string_view effort) noexcept {
    return effort == "xhigh" || effort == "high" || effort == "low" || effort == "off";
}

void dedup_push_valid_stop(std::vector<int32_t>& out, int64_t id) {
    if (id < 0 || id > std::numeric_limits<int32_t>::max()) {
        return;
    }
    const auto id32 = static_cast<int32_t>(id);
    if (std::find(out.begin(), out.end(), id32) == out.end()) {
        out.push_back(id32);
    }
}

void clamp_encoded_tail(std::vector<int32_t>& out_ids,
                        size_t start_idx,
                        size_t vocab_limit,
                        size_t tok_vocab_size) {
    if (vocab_limit >= tok_vocab_size) return;
    size_t write = start_idx;
    for (size_t i = start_idx; i < out_ids.size(); ++i) {
        const int32_t id = out_ids[i];
        if (id >= 0 && static_cast<uint64_t>(id) < static_cast<uint64_t>(vocab_limit)) {
            out_ids[write++] = id;
        }
    }
    out_ids.resize(write);
}

bool load_bpe_tokenizer_checked(const std::filesystem::path& model_dir,
                                BpeTokenizer& out,
                                std::string* error) {
    const std::filesystem::path tok_path = resolve_tokenizer_json_path(model_dir);
    std::error_code ec;
    if (tok_path.empty() || !std::filesystem::exists(tok_path, ec) ||
        !std::filesystem::is_regular_file(tok_path, ec)) {
        if (error != nullptr) {
            *error = "tokenizer file not found: " + tok_path.string();
        }
        return false;
    }
    try {
        out = BpeTokenizer::from_file(tok_path.string());
    } catch (const std::exception& ex) {
        if (error != nullptr) {
            *error = "failed to load tokenizer " + tok_path.string() + ": " + ex.what();
        }
        return false;
    }
    if (!out.is_loaded()) {
        if (error != nullptr) {
            *error = "failed to load tokenizer: " + tok_path.string();
        }
        return false;
    }
    return true;
}

class BpeDecodeStream final : public IDecodeStream {
public:
    BpeDecodeStream(const BpeTokenizer& tok, bool skip_special)
        : stream_(tok.make_decode_stream(skip_special)) {}

    void step_into(int64_t token_id, std::string& out) override {
        stream_.step_into(token_id, out);
    }

    void flush_into(std::string& out) override {
        stream_.flush_into(out);
    }

    void reset() noexcept override {
        stream_.reset();
    }

private:
    BpeTokenizer::DecodeStream stream_;
};

// -----------------------------------------------------------------------------
// UTF-8 & JSON helpers (using shared q4::engine::json DOM)
// -----------------------------------------------------------------------------

void mg_append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

std::string mg_json_quote_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    json::escape_string_into(out, s);
    out.push_back('"');
    return out;
}

json::Value mg_coerce_param_value(std::string_view raw, std::string_view kind) {
    const std::string_view t = trim_ascii_ws(raw);
    if (kind == "boolean") {
        if (t == "true" || t == "True" || t == "TRUE") {
            return json::Value(true);
        }
        if (t == "false" || t == "False" || t == "FALSE") {
            return json::Value(false);
        }
    } else if (kind == "integer") {
        int64_t iv = 0;
        auto [p, ec] = std::from_chars(t.data(), t.data() + t.size(), iv);
        if (!t.empty() && ec == std::errc{} && p == t.data() + t.size()) {
            return json::Value(iv);
        }
    } else if (kind == "number") {
        if (!t.empty()) {
            std::string tmp(t);
            char* end = nullptr;
            const double dv = std::strtod(tmp.c_str(), &end);
            if (end == tmp.c_str() + tmp.size() && std::isfinite(dv)) {
                int64_t iv = 0;
                auto [p, ec] = std::from_chars(t.data(), t.data() + t.size(), iv);
                if (ec == std::errc{} && p == t.data() + t.size()) {
                    return json::Value(iv);
                }
                return json::Value(dv);
            }
        }
    } else if (kind == "array" || kind == "object") {
        json::Value parsed;
        if (json::parse(t, parsed) &&
            ((kind == "array" && parsed.is_array()) ||
             (kind == "object" && parsed.is_object()))) {
            return parsed;
        }
    } else if (kind == "null") {
        if (t == "null" || t == "None" || t == "NULL") {
            return json::Value(nullptr);
        }
    } else if (kind == "string") {
        // Per Muse Glimmer chat_template.jinja: spaces for string values are NOT stripped.
        return json::Value(std::string(raw));
    } else {
        // Unknown/untyped parameter: parse JSON literals/arrays/objects if exact, else keep raw string.
        if (t == "null") {
            return json::Value(nullptr);
        }
        if (t == "true") {
            return json::Value(true);
        }
        if (t == "false") {
            return json::Value(false);
        }
        if (!t.empty() && (t.front() == '[' || t.front() == '{' ||
                           t.front() == '-' || (t.front() >= '0' && t.front() <= '9'))) {
            json::Value parsed;
            if (json::parse(t, parsed)) {
                return parsed;
            }
        }
    }
    return json::Value(std::string(raw));
}

bool find_ascii_icase(std::string_view haystack, std::string_view needle) noexcept {
    if (needle.empty()) return true;
    if (haystack.size() < needle.size()) return false;
    const auto lower = [](char c) noexcept -> unsigned char {
        const auto u = static_cast<unsigned char>(c);
        return (u >= 'A' && u <= 'Z') ? static_cast<unsigned char>(u + ('a' - 'A')) : u;
    };
    const unsigned char first = lower(needle[0]);
    const size_t limit = haystack.size() - needle.size();
    for (size_t i = 0; i <= limit; ++i) {
        if (lower(haystack[i]) != first) continue;
        size_t j = 1;
        while (j < needle.size() && lower(haystack[i + j]) == lower(needle[j])) {
            ++j;
        }
        if (j == needle.size()) return true;
    }
    return false;
}

// Single-pass O(N) escaping for leading Muse Glimmer system/developer instructions:
// combines muse_glimmer_esc (<|, <image>, <video>) and all 4 "Reasoning effort" ->
// "Reasoning strength" casing rewrites in a single streaming write.
std::string muse_glimmer_escape_instructions(std::string_view value) {
    std::string out;
    out.reserve(value.size() + 16);
    const char* data = value.data();
    const size_t n = value.size();
    size_t run_start = 0;
    size_t i = 0;
    while (i < n) {
        const char c = data[i];
        if (c == '<') {
            const std::string_view rem(data + i, n - i);
            if (rem.starts_with("<|")) {
                if (i > run_start) out.append(data + run_start, i - run_start);
                out.append("< |", 3);
                i += 2;
                run_start = i;
                continue;
            }
            if (rem.starts_with("<image>")) {
                if (i > run_start) out.append(data + run_start, i - run_start);
                out.append("< image>", 8);
                i += 7;
                run_start = i;
                continue;
            }
            if (rem.starts_with("<video>")) {
                if (i > run_start) out.append(data + run_start, i - run_start);
                out.append("< video>", 8);
                i += 7;
                run_start = i;
                continue;
            }
        } else if ((c == 'R' || c == 'r') && n - i >= 16) {
            const std::string_view seg(data + i, 16);
            std::string_view repl;
            if (seg == "Reasoning effort") {
                repl = "Reasoning strength";
            } else if (seg == "Reasoning Effort") {
                repl = "Reasoning Strength";
            } else if (seg == "reasoning effort") {
                repl = "reasoning strength";
            } else if (seg == "REASONING EFFORT") {
                repl = "REASONING STRENGTH";
            }
            if (!repl.empty()) {
                if (i > run_start) out.append(data + run_start, i - run_start);
                out.append(repl);
                i += 16;
                run_start = i;
                continue;
            }
        }
        ++i;
    }
    if (run_start < n) {
        out.append(data + run_start, n - run_start);
    }
    return out;
}

std::string unescape_xml_attr(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '&') {
            const size_t semi = s.find(';', i + 1);
            if (semi != std::string_view::npos && semi - i <= 12) {
                const std::string_view ent = s.substr(i + 1, semi - i - 1);
                if (ent == "amp") {
                    out.push_back('&');
                    i = semi + 1;
                    continue;
                }
                if (ent == "quot") {
                    out.push_back('"');
                    i = semi + 1;
                    continue;
                }
                if (ent == "apos" || ent == "#39") {
                    out.push_back('\'');
                    i = semi + 1;
                    continue;
                }
                if (ent == "lt") {
                    out.push_back('<');
                    i = semi + 1;
                    continue;
                }
                if (ent == "gt") {
                    out.push_back('>');
                    i = semi + 1;
                    continue;
                }
                if (ent.size() >= 2 && ent[0] == '#') {
                    uint32_t cp = 0;
                    bool ok = false;
                    if (ent[1] == 'x' || ent[1] == 'X') {
                        auto [p, ec] = std::from_chars(ent.data() + 2, ent.data() + ent.size(), cp, 16);
                        ok = (ec == std::errc{} && p == ent.data() + ent.size());
                    } else {
                        auto [p, ec] = std::from_chars(ent.data() + 1, ent.data() + ent.size(), cp, 10);
                        ok = (ec == std::errc{} && p == ent.data() + ent.size());
                    }
                    if (ok && cp <= 0x10FFFFu) {
                        mg_append_utf8(out, cp);
                        i = semi + 1;
                        continue;
                    }
                }
            }
        }
        out.push_back(s[i++]);
    }
    return out;
}

std::string format_today_utc_or_local() {
    const std::time_t now = std::time(nullptr);
    std::tm tm_buf{};
    if (::localtime_r(&now, &tm_buf) == nullptr) {
        return {};
    }
    char buf[16];
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tm_buf) == 0) {
        return {};
    }
    return std::string(buf);
}

bool is_valid_muse_effort(std::string_view effort) noexcept {
    return effort == "low" || effort == "medium" || effort == "high" || effort == "xhigh";
}

// -----------------------------------------------------------------------------
// Static Muse Glimmer prompt text constants (exact match to chat_template.jinja)
// -----------------------------------------------------------------------------

constexpr std::string_view kMgSystemIdentity =
    "You are an open source large language model trained by Meta Superintelligence Labs";

constexpr std::string_view kMgToolDefsHeader =
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
    "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
    "<atem:function_calls>\n"
    "<atem:invoke name=\"$FUNCTION_NAME\">\n"
    "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
    "...\n"
    "</atem:invoke>\n"
    "</atem:function_calls>\n\n"
    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
    "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
    "Here are the functions available in JSONSchema format:\n"
    "// Tool metadata";

constexpr std::string_view kMgToolDefsFnSep = "\n// Function schemas";

constexpr std::string_view kMgToolDefsFooter =
    "\n\n"
    "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
    "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
    "to=example_tool_name_1.example_function_name_1\n\n"
    "<atem:function_calls>\n"
    "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
    "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
    "</atem:invoke>\n"
    "</atem:function_calls>\n\n"
    "to=example_tool_name_2.example_function_name_2\n\n"
    "<atem:function_calls>\n"
    "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
    "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
    "that can span\n"
    "\"multiple\" lines\n"
    "</atem:parameter>\n"
    "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
    "</atem:invoke>\n"
    "</atem:function_calls>\n\n"
    "Tool Use Constraints:\n"
    "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";

constexpr std::string_view kMgRecipientsPrefix =
    "Use the appropriate recipient for each message:\n\n"
    "- \"self\": private reasoning and tool planning.\n"
    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";

constexpr std::string_view kMgRecipientsToolLine =
    "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";

constexpr std::string_view kMgRecipientsUserLine =
    "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";

constexpr std::string_view kMgAtemOpen = "<atem:function_calls>";
constexpr std::string_view kMgAtemClose = "</atem:function_calls>";

std::string mg_render_fn_line(std::string_view name,
                              const json::Value& fn_obj,
                              bool deferred,
                              std::string_view deferred_render_mode) {
    std::string desc;
    if (const json::Value* dv = fn_obj.find("description")) {
        if (const std::string* ds = dv->as_string()) {
            desc = *ds;
        }
    }
    if (deferred) {
        std::string full_desc;
        if (deferred_render_mode != "tool_name_only") {
            full_desc.append(desc);
            full_desc.push_back(' ');
        }
        full_desc.append("[deferred: use tool_search to load full schema]");
        std::string line = "\n{\"name\": ";
        line.append(muse_glimmer_esc(mg_json_quote_str(name)));
        line.append(", \"description\": ");
        line.append(muse_glimmer_esc(mg_json_quote_str(full_desc)));
        line.append(", \"defer_loading\": true}");
        return line;
    }

    const json::Value* pv = fn_obj.find("parameters");
    std::string p_str;
    if (!pv || pv->is_null() || (pv->is_object() && pv->as_object()->empty())) {
        p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (pv->is_object() && pv->find("additionalProperties") == nullptr) {
        p_str = json::dump(*pv, /*spaced=*/true);
        if (!p_str.empty() && p_str.back() == '}') {
            p_str.pop_back();
            p_str.append(", \"additionalProperties\": false}");
        }
    } else {
        p_str = json::dump(*pv, /*spaced=*/true);
    }

    std::string line = "\n{\"name\": ";
    line.append(muse_glimmer_esc(mg_json_quote_str(name)));
    line.append(", \"description\": ");
    line.append(muse_glimmer_esc(mg_json_quote_str(desc)));
    line.append(", \"parameters\": ");
    line.append(muse_glimmer_esc(p_str));
    line.push_back('}');
    return line;
}

std::string mg_render_tool_defs_body(std::span<const ToolDefinition> tools,
                                     std::string_view deferred_render_mode,
                                     std::string& out_meta,
                                     std::string& out_fns) {
    out_meta.clear();
    out_fns.clear();
    bool loose = false;

    for (const auto& tool : tools) {
        json::Value root;
        const bool parsed = json::parse(tool.raw_json, root) && root.is_object();
        const json::Value* type_v = parsed ? root.find("type") : nullptr;
        const std::string_view tool_type =
            (type_v && type_v->as_string()) ? std::string_view(*type_v->as_string())
                                            : std::string_view{};

        if (parsed && tool_type == "namespace") {
            const json::Value* dl = root.find("defer_loading");
            const bool ns_deferred = (dl && dl->as_bool() && *dl->as_bool());
            std::string ns_name;
            if (const json::Value* nv = root.find("name"); nv && nv->as_string()) ns_name = *nv->as_string();
            std::string ns_desc;
            if (const json::Value* dv = root.find("description"); dv && dv->as_string()) ns_desc = *dv->as_string();
            const json::Value* members_v = root.find("tools");
            const json::Value::Array* members = (members_v ? members_v->as_array() : nullptr);

            bool flag_t = false;
            bool flag_f = false;
            if (members) {
                for (const auto& m : *members) {
                    const json::Value* mfn = m.find("function");
                    if (!mfn) mfn = &m;
                    const json::Value* mdl = mfn->find("defer_loading");
                    const bool is_explicit_false = (mdl && mdl->as_bool() && !*mdl->as_bool());
                    flag_t = flag_t || !is_explicit_false;
                    flag_f = flag_f || is_explicit_false;
                }
            }
            if (ns_deferred) {
                if (deferred_render_mode == "tool_name_only") {
                    ns_desc = "[deferred: use tool_search to load descriptions and schemas]";
                } else {
                    ns_desc = (ns_desc.empty() ? std::string{} : (ns_desc + " ")) +
                              "[deferred: use tool_search to discover functions]";
                }
            }
            out_meta.append("\n{\"name\": ");
            out_meta.append(muse_glimmer_esc(mg_json_quote_str(ns_name)));
            out_meta.append(", \"description\": ");
            out_meta.append(muse_glimmer_esc(mg_json_quote_str(ns_desc)));
            out_meta.append(ns_deferred ? ", \"has_deferred_functions\": true}" : "}");

            if (members) {
                for (const auto& m : *members) {
                    const json::Value* mfn = m.find("function");
                    if (!mfn) mfn = &m;
                    const json::Value* mnv = mfn->find("name");
                    const std::string_view mname =
                        (mnv && mnv->as_string()) ? std::string_view(*mnv->as_string())
                                                  : std::string_view{};
                    const json::Value* mdl = mfn->find("defer_loading");
                    const bool is_explicit_false = (mdl && mdl->as_bool() && !*mdl->as_bool());
                    const bool is_explicit_true = (mdl && mdl->as_bool() && *mdl->as_bool());
                    const bool eager = flag_t && flag_f && is_explicit_false;
                    if (!ns_deferred || eager || deferred_render_mode == "tool_name_only") {
                        std::string full_name = ns_name;
                        full_name.push_back('.');
                        full_name.append(mname);
                        const bool fn_deferred = ns_deferred ? !eager : is_explicit_true;
                        out_fns.append(
                            mg_render_fn_line(full_name, *mfn, fn_deferred, deferred_render_mode));
                    }
                }
            }
        } else {
            json::Value fallback_fn;
            const json::Value* fn = nullptr;
            if (parsed) {
                fn = root.find("function");
                if (!fn) fn = &root;
            } else {
                json::Value::Object obj;
                obj.emplace_back("name", json::Value(tool.name));
                fallback_fn = json::Value(std::move(obj));
                fn = &fallback_fn;
            }
            std::string fn_name = tool.name;
            if (const json::Value* nv = fn->find("name"); nv && nv->as_string() && !nv->as_string()->empty()) {
                fn_name = *nv->as_string();
            }
            if (!loose) {
                out_meta.append("\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            const json::Value* dl = fn->find("defer_loading");
            const bool fn_deferred = (dl && dl->as_bool() && *dl->as_bool());
            out_fns.append(mg_render_fn_line(fn_name, *fn, fn_deferred, deferred_render_mode));
        }
    }

    std::string full;
    full.reserve(kMgToolDefsHeader.size() + out_meta.size() + kMgToolDefsFnSep.size() +
                 out_fns.size() + kMgToolDefsFooter.size());
    full.append(kMgToolDefsHeader);
    full.append(out_meta);
    full.append(kMgToolDefsFnSep);
    full.append(out_fns);
    full.append(kMgToolDefsFooter);
    return full;
}

std::string mg_render_valid_recipients(std::span<const ToolDefinition> tools) {
    std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
    std::string out;
    out.reserve(512);
    out.append(kMgRecipientsPrefix);

    if (!tools.empty()) {
        std::set<std::string> extra_names;
        bool saw_loose = false;
        for (const auto& tool : tools) {
            json::Value root;
            const bool parsed = json::parse(tool.raw_json, root) && root.is_object();
            const json::Value* type_v = parsed ? root.find("type") : nullptr;
            const std::string_view tool_type =
                (type_v && type_v->as_string()) ? std::string_view(*type_v->as_string())
                                                : std::string_view{};
            if (parsed && tool_type == "namespace") {
                if (const json::Value* nv = root.find("name"); nv && nv->as_string()) {
                    extra_names.insert(*nv->as_string() + ".*");
                }
            } else if (!saw_loose) {
                saw_loose = true;
                std::string first_name = tool.name;
                if (parsed) {
                    const json::Value* fn = root.find("function");
                    if (!fn) fn = &root;
                    if (const json::Value* nv = fn->find("name");
                        nv && nv->as_string() && !nv->as_string()->empty()) {
                        first_name = *nv->as_string();
                    }
                }
                extra_names.insert("[func_name] (e.g., " + first_name + ")");
            }
        }
        for (const auto& name : extra_names) {
            recipients.push_back("\"" + muse_glimmer_esc_header(name) + "\"");
        }
        out.append(kMgRecipientsToolLine);
    }

    recipients.push_back("\"user\"");
    out.append(kMgRecipientsUserLine);
    out.append("\n# Valid recipients: ");
    for (size_t i = 0; i < recipients.size(); ++i) {
        if (i > 0) out.append(", ");
        out.append(recipients[i]);
    }
    out.push_back('.');
    return out;
}

std::string mg_render_atem(const ToolCall& tc) {
    std::string out;
    out.reserve(96 + tc.name.size() + tc.arguments.size());
    out.append("<atem:function_calls>\n<atem:invoke name=\"");
    out.append(muse_glimmer_esc_attr(tc.name));
    out.append("\">\n");

    json::Value args;
    if (json::parse(trim_ascii_ws(tc.arguments), args) && args.is_object()) {
        for (const auto& [k, v] : *args.as_object()) {
            out.append("<atem:parameter name=\"");
            out.append(muse_glimmer_esc_attr(k));
            out.append("\">");
            if (v.is_bool()) {
                out.append(*v.as_bool() ? "true" : "false");
            } else if (v.is_null()) {
                out.append("null");
            } else if (v.is_object() || v.is_array()) {
                out.append(muse_glimmer_esc(json::dump(v, /*spaced=*/true)));
            } else if (const std::string* s = v.as_string()) {
                out.append(muse_glimmer_esc(*s));
            } else {
                out.append(muse_glimmer_esc(json::dump(v, /*spaced=*/true)));
            }
            out.append("</atem:parameter>\n");
        }
    }

    out.append("</atem:invoke>\n</atem:function_calls>");
    return out;
}

std::span<const ToolDefinition> resolve_active_tools_for_req(
    const ChatCompletionRequest& req,
    std::vector<ToolDefinition>& scratch) {
    scratch.clear();
    if (req.tool_choice == "none") {
        return {};
    }
    if (req.tool_choice == "function" && !req.tool_choice_function.empty()) {
        for (const auto& t : req.tools) {
            if (t.name == req.tool_choice_function) {
                scratch.push_back(t);
                return scratch;
            }
        }
    }
    return req.tools;
}

std::string mg_resolve_tool_msg_name(const std::vector<ChatMessage>& messages,
                                     const ChatMessage& tm) {
    if (!tm.name.empty()) return tm.name;
    if (tm.tool_call_id.empty()) return {};
    std::string resolved = tm.tool_call_id;
    for (const auto& m : messages) {
        for (const auto& tc : m.tool_calls) {
            if (tc.id == tm.tool_call_id) {
                resolved = tc.name;
            }
        }
    }
    return resolved;
}

// Compute longest suffix of `buf` that matches a strict prefix of `tag`.
size_t trailing_prefix_overlap(std::string_view buf, std::string_view tag) noexcept {
    if (tag.size() <= 1) return 0;
    const size_t lim = std::min(buf.size(), tag.size() - 1);
    for (size_t k = lim; k > 0; --k) {
        if (buf.compare(buf.size() - k, k, tag, 0, k) == 0) {
            return k;
        }
    }
    return 0;
}

// -----------------------------------------------------------------------------
// Default passthrough streaming parser for generic architectures
// -----------------------------------------------------------------------------

class PassthroughChatStreamParser final : public IChatStreamParser {
public:
    explicit PassthroughChatStreamParser(std::unique_ptr<IDecodeStream> stream)
        : stream_(std::move(stream)) {
        chunk_.reserve(64);
    }

    bool push_token(int32_t token_id, const EventFn& emit) override {
        chunk_.clear();
        stream_->step_into(static_cast<int64_t>(token_id), chunk_);
        if (chunk_.empty()) return true;
        content_.append(chunk_);
        return !emit || emit(ChatStreamEvent{.content_delta = chunk_});
    }

    void flush(const EventFn& emit) override {
        if (flushed_) return;
        flushed_ = true;
        chunk_.clear();
        stream_->flush_into(chunk_);
        if (!chunk_.empty()) {
            content_.append(chunk_);
            if (emit) (void)emit(ChatStreamEvent{.content_delta = chunk_});
        }
    }

    [[nodiscard]] const std::string& content_text() const noexcept override { return content_; }
    [[nodiscard]] const std::string& reasoning_text() const noexcept override { return reasoning_; }
    [[nodiscard]] const std::vector<ToolCall>& tool_calls() const noexcept override { return tool_calls_; }
    [[nodiscard]] size_t tool_parse_failures() const noexcept override { return 0; }
    [[nodiscard]] bool has_unclosed_tool_call() const noexcept override { return false; }

private:
    std::unique_ptr<IDecodeStream> stream_;
    std::string chunk_;
    std::string content_;
    std::string reasoning_;
    std::vector<ToolCall> tool_calls_;
    bool flushed_ = false;
};

// -----------------------------------------------------------------------------
// Muse Glimmer streaming output parser (<|start|>assistant to=...<|message|>...<|eom|>)
// -----------------------------------------------------------------------------

class MuseGlimmerStreamParser final : public IChatStreamParser {
public:
    MuseGlimmerStreamParser(std::unique_ptr<IDecodeStream> stream,
                            const std::vector<ToolDefinition>& active_tools,
                            uint64_t call_group_id,
                            int64_t start_id,
                            int64_t message_id,
                            int64_t eom_id)
        : stream_(std::move(stream)),
          active_tools_(active_tools),
          tools_enabled_(!active_tools.empty()),
          call_group_id_(call_group_id),
          start_id_(start_id),
          message_id_(message_id),
          eom_id_(eom_id) {
        chunk_.reserve(64);
        header_buf_.reserve(64);
        if (tools_enabled_) {
            tool_buf_.reserve(256);
            raw_buf_.reserve(128);
        }
    }

    bool push_token(int32_t token_id, const EventFn& emit) override {
        const int64_t id = static_cast<int64_t>(token_id);
        if (id == start_id_ || id == eom_id_) {
            return handle_boundary(emit);
        }
        if (id == message_id_ && state_ == State::ExpectHeader) {
            chunk_.clear();
            stream_->flush_into(chunk_);
            stream_->reset();
            header_buf_.append(chunk_);
            enter_body_from_header();
            return true;
        }

        chunk_.clear();
        stream_->step_into(id, chunk_);
        if (chunk_.empty()) return true;

        if (state_ == State::ExpectHeader) {
            header_buf_.append(chunk_);
            // Handle plain responses without channel markers, including dry runs.
            // valid recipient headers never contain newlines and are short.
            if (header_buf_.find('\n') != std::string::npos || header_buf_.size() > 160) {
                state_ = State::InBody;
                body_mode_ = BodyMode::Content;
                std::string pending = std::move(header_buf_);
                header_buf_.clear();
                return feed_content(pending, /*flush_all=*/false, emit);
            }
            return true;
        }

        return feed_body(chunk_, /*flush_all=*/false, emit);
    }

    void flush(const EventFn& emit) override {
        if (flushed_) return;
        flushed_ = true;
        chunk_.clear();
        stream_->flush_into(chunk_);

        if (state_ == State::ExpectHeader) {
            header_buf_.append(chunk_);
            if (!header_buf_.empty()) {
                std::string pending = std::move(header_buf_);
                header_buf_.clear();
                state_ = State::InBody;
                body_mode_ = BodyMode::Content;
                (void)feed_content(pending, /*flush_all=*/true, emit);
            }
            if (in_raw_atem_) {
                in_raw_atem_ = false;
                unclosed_tool_ = true;
                (void)finalize_tool_buf(/*has_close_tag=*/false, emit);
            }
            return;
        }

        if (!chunk_.empty()) {
            (void)feed_body(chunk_, /*flush_all=*/true, emit);
        } else if (body_mode_ == BodyMode::Content && tools_enabled_ && !raw_buf_.empty()) {
            (void)feed_content("", /*flush_all=*/true, emit);
        }

        if (body_mode_ == BodyMode::ToolCall) {
            if (!trim_ascii_ws(tool_buf_).empty()) {
                const bool closed = (tool_buf_.find(kMgAtemClose) != std::string::npos);
                if (!closed) unclosed_tool_ = true;
                (void)finalize_tool_buf(closed, emit);
            }
            tool_buf_.clear();
        } else if (in_raw_atem_) {
            in_raw_atem_ = false;
            unclosed_tool_ = true;
            (void)finalize_tool_buf(/*has_close_tag=*/false, emit);
        }
    }

    [[nodiscard]] const std::string& content_text() const noexcept override { return content_; }
    [[nodiscard]] const std::string& reasoning_text() const noexcept override { return reasoning_; }
    [[nodiscard]] const std::vector<ToolCall>& tool_calls() const noexcept override { return tool_calls_; }
    [[nodiscard]] size_t tool_parse_failures() const noexcept override { return tool_parse_fail_; }
    [[nodiscard]] bool has_unclosed_tool_call() const noexcept override { return unclosed_tool_; }

private:
    enum class State : uint8_t {
        ExpectHeader,
        InBody,
    };
    enum class BodyMode : uint8_t {
        Reasoning,
        Content,
        ToolCall,
    };

    void enter_body_from_header() {
        std::string_view hdr = trim_ascii_ws(header_buf_);
        if (hdr.starts_with("assistant")) {
            hdr.remove_prefix(9);
            hdr = trim_ascii_ws(hdr);
        }
        if (hdr.starts_with("to=")) {
            hdr.remove_prefix(3);
            hdr = trim_ascii_ws(hdr);
        }
        header_buf_.clear();
        raw_buf_.clear();
        tool_buf_.clear();
        in_raw_atem_ = false;
        state_ = State::InBody;
        if (hdr == "self") {
            body_mode_ = BodyMode::Reasoning;
        } else if (hdr == "commentary" || hdr == "user" || hdr.empty() || !tools_enabled_) {
            body_mode_ = BodyMode::Content;
        } else {
            body_mode_ = BodyMode::ToolCall;
        }
    }

    bool handle_boundary(const EventFn& emit) {
        chunk_.clear();
        stream_->flush_into(chunk_);
        stream_->reset();

        if (state_ == State::InBody) {
            if (!chunk_.empty()) {
                if (!feed_body(chunk_, /*flush_all=*/true, emit)) return false;
            } else if (body_mode_ == BodyMode::Content && tools_enabled_ && !raw_buf_.empty()) {
                if (!feed_content("", /*flush_all=*/true, emit)) return false;
            }
            if (body_mode_ == BodyMode::ToolCall && !trim_ascii_ws(tool_buf_).empty()) {
                const bool closed = (tool_buf_.find(kMgAtemClose) != std::string::npos);
                if (!closed) unclosed_tool_ = true;
                if (!finalize_tool_buf(closed, emit)) return false;
            } else if (in_raw_atem_) {
                in_raw_atem_ = false;
                unclosed_tool_ = true;
                if (!finalize_tool_buf(/*has_close_tag=*/false, emit)) return false;
            }
        }
        header_buf_.clear();
        raw_buf_.clear();
        tool_buf_.clear();
        in_raw_atem_ = false;
        state_ = State::ExpectHeader;
        body_mode_ = BodyMode::Content;
        return true;
    }

    bool emit_reasoning(std::string_view text, const EventFn& emit) {
        if (text.empty()) return true;
        reasoning_.append(text);
        return !emit || emit(ChatStreamEvent{.reasoning_delta = text});
    }

    bool emit_content(std::string_view text, const EventFn& emit) {
        if (text.empty()) return true;
        content_.append(text);
        return !emit || emit(ChatStreamEvent{.content_delta = text});
    }

    bool finalize_tool_buf(bool has_close_tag, const EventFn& emit) {
        std::string buf = std::move(tool_buf_);
        tool_buf_.clear();
        if (buf.empty()) return true;

        std::vector<ToolCall> parsed;
        if (parse_atem_function_calls(buf, active_tools_, parsed) && !parsed.empty()) {
            for (auto& tc : parsed) {
                const size_t idx = tool_calls_.size();
                tc.id = "call_" + std::to_string(call_group_id_) + "_" + std::to_string(idx);
                tc.type = "function";
                tool_calls_.push_back(std::move(tc));
                if (emit && !emit(ChatStreamEvent{.tool_call = &tool_calls_.back(),
                                                  .tool_call_index = idx})) {
                    return false;
                }
            }
            return true;
        }

        ++tool_parse_fail_;
        std::string raw;
        if (in_raw_atem_ || buf.find(kMgAtemOpen) == std::string::npos) {
            raw.reserve(kMgAtemOpen.size() + buf.size() + (has_close_tag ? kMgAtemClose.size() : 0));
            raw.append(kMgAtemOpen);
            raw.append(buf);
            if (has_close_tag) raw.append(kMgAtemClose);
        } else {
            raw = std::move(buf);
        }
        return emit_content(raw, emit);
    }

    bool feed_content(std::string_view text, bool flush_all, const EventFn& emit) {
        if (!tools_enabled_) {
            return emit_content(text, emit);
        }
        raw_buf_.append(text);
        while (!raw_buf_.empty()) {
            if (in_raw_atem_) {
                const size_t close_pos = raw_buf_.find(kMgAtemClose);
                if (close_pos != std::string::npos) {
                    tool_buf_.append(raw_buf_.data(), close_pos);
                    raw_buf_.erase(0, close_pos + kMgAtemClose.size());
                    in_raw_atem_ = false;
                    if (!finalize_tool_buf(/*has_close_tag=*/true, emit)) return false;
                    continue;
                }
                if (!flush_all) {
                    const size_t hold = trailing_prefix_overlap(raw_buf_, kMgAtemClose);
                    const size_t safe = raw_buf_.size() - hold;
                    if (safe > 0) {
                        tool_buf_.append(raw_buf_.data(), safe);
                        raw_buf_.erase(0, safe);
                    }
                    break;
                }
                tool_buf_.append(raw_buf_);
                raw_buf_.clear();
                break;
            }
            const size_t open_pos = raw_buf_.find(kMgAtemOpen);
            if (open_pos != std::string::npos) {
                if (open_pos > 0) {
                    if (!emit_content(std::string_view(raw_buf_.data(), open_pos), emit)) {
                        raw_buf_.clear();
                        return false;
                    }
                }
                raw_buf_.erase(0, open_pos + kMgAtemOpen.size());
                in_raw_atem_ = true;
                tool_buf_.clear();
                continue;
            }
            if (!flush_all) {
                const size_t hold = trailing_prefix_overlap(raw_buf_, kMgAtemOpen);
                const size_t safe = raw_buf_.size() - hold;
                if (safe > 0) {
                    const bool ok = emit_content(std::string_view(raw_buf_.data(), safe), emit);
                    raw_buf_.erase(0, safe);
                    if (!ok) return false;
                }
                break;
            }
            const bool ok = emit_content(raw_buf_, emit);
            raw_buf_.clear();
            return ok;
        }
        return true;
    }

    bool feed_body(std::string_view text, bool flush_all, const EventFn& emit) {
        if (body_mode_ == BodyMode::Reasoning) {
            return emit_reasoning(text, emit);
        }
        if (body_mode_ == BodyMode::ToolCall) {
            tool_buf_.append(text);
            if (tool_buf_.find(kMgAtemClose) != std::string::npos) {
                // Keep buffering until boundary if trailing whitespace, or parse immediately
                // if closing tag ends the block cleanly.
                const size_t close_pos = tool_buf_.find(kMgAtemClose);
                const size_t after = close_pos + kMgAtemClose.size();
                std::string block = tool_buf_.substr(0, after);
                std::string tail = tool_buf_.substr(after);
                tool_buf_ = std::move(block);
                if (!finalize_tool_buf(/*has_close_tag=*/true, emit)) return false;
                if (!tail.empty() && !trim_ascii_ws(tail).empty()) {
                    tool_buf_ = std::move(tail);
                }
            }
            return true;
        }
        return feed_content(text, flush_all, emit);
    }

    std::unique_ptr<IDecodeStream> stream_;
    const std::vector<ToolDefinition>& active_tools_;
    bool tools_enabled_ = false;
    uint64_t call_group_id_ = 0;
    int64_t start_id_ = 200022;
    int64_t message_id_ = 200023;
    int64_t eom_id_ = 200007;

    State state_ = State::ExpectHeader;
    BodyMode body_mode_ = BodyMode::Content;
    bool in_raw_atem_ = false;
    bool flushed_ = false;
    bool unclosed_tool_ = false;
    size_t tool_parse_fail_ = 0;

    std::string chunk_;
    std::string header_buf_;
    std::string raw_buf_;
    std::string tool_buf_;
    std::string content_;
    std::string reasoning_;
    std::vector<ToolCall> tool_calls_;
};

// -----------------------------------------------------------------------------
// Muse Glimmer ChatAdapter (pre-tokenized static tag cache, stop {200001,200008})
// -----------------------------------------------------------------------------

class MuseGlimmerChatAdapter final : public IChatTokenizerAdapter {
public:
    MuseGlimmerChatAdapter(ModelSpec /*spec*/, BpeTokenizer tok)
        : tok_(std::move(tok)) {
        auto resolve_id = [this](std::string_view token, int64_t fallback) -> int64_t {
            const int64_t id = tok_.added_token_id(token);
            return id >= 0 ? id : fallback;
        };

        bos_id_ = resolve_id("<|begin_of_text|>", 200000);
        end_of_text_id_ = resolve_id("<|end_of_text|>", 200001);
        eom_id_ = resolve_id("<|eom|>", 200007);
        eot_id_ = resolve_id("<|eot|>", 200008);
        start_id_ = resolve_id("<|start|>", 200022);
        message_id_ = resolve_id("<|message|>", 200023);

        // Exact stop tokens per spec: {200001, 200008} (<|end_of_text|>, <|eot|>).
        // <|eom|> (200007) is NOT a stop token: it separates messages within an assistant turn.
        dedup_push_valid_stop(stop_ids_, end_of_text_id_);
        dedup_push_valid_stop(stop_ids_, eot_id_);

        auto enc = [this](std::string_view s, bool parse_special) -> std::vector<int32_t> {
            std::vector<int32_t> out;
            tok_.encode_into(s, out, parse_special);
            return out;
        };

        // Pre-tokenize static scaffolding tags once (zero repeated tokenization per request).
        tags_.bos_start_system_msg = enc("<|begin_of_text|><|start|>system<|message|>", true);
        tags_.start_system_msg = enc("<|start|>system<|message|>", true);
        tags_.start_developer_msg = enc("<|start|>developer<|message|>", true);
        tags_.start_user_msg = enc("<|start|>user<|message|>", true);
        tags_.start_assistant = enc("<|start|>assistant", true);
        tags_.start_assistant_self_msg = enc("<|start|>assistant to=self<|message|>", true);
        tags_.start_assistant_commentary_msg = enc("<|start|>assistant to=commentary<|message|>", true);
        tags_.start_assistant_user_msg = enc("<|start|>assistant to=user<|message|>", true);
        tags_.start_id = static_cast<int32_t>(start_id_);
        tags_.message_id = static_cast<int32_t>(message_id_);
        tags_.eot_id = static_cast<int32_t>(eot_id_);
        tags_.eom_id = static_cast<int32_t>(eom_id_);
        tags_.sys_preamble_body = enc(
            std::string(kMgSystemIdentity) + "\n\nKnowledge cutoff: 2026-02-28.", false);
        tags_.double_nl = enc("\n\n", false);
        tags_.effort_low = enc("Reasoning strength: 8.", false);
        tags_.effort_medium = enc("Reasoning strength: 32.", false);
        tags_.effort_high = enc("Reasoning strength: 256.", false);
        tags_.effort_xhigh = enc("Reasoning strength: 512.", false);
        tags_.recipients_no_tools = enc(mg_render_valid_recipients({}), false);
        tags_.tool_defs_header = enc(kMgToolDefsHeader, false);
        tags_.tool_defs_fn_sep = enc(kMgToolDefsFnSep, false);
        tags_.tool_defs_footer = enc(kMgToolDefsFooter, false);
        tags_.tool_output_close = enc("\n</tool_output>", false);
    }

    [[nodiscard]] std::string_view adapter_name() const noexcept override {
        return "muse-glimmer-o200k";
    }

    [[nodiscard]] ModelArchitecture architecture() const noexcept override {
        return ModelArchitecture::MuseGlimmer;
    }

    [[nodiscard]] bool is_loaded() const noexcept override {
        return tok_.is_loaded();
    }

    [[nodiscard]] size_t vocab_size() const noexcept override {
        return tok_.vocab_size();
    }

    [[nodiscard]] size_t num_merges() const noexcept override {
        return tok_.num_merges();
    }

    [[nodiscard]] std::vector<int32_t> stop_token_ids() const override {
        return stop_ids_;
    }

    [[nodiscard]] bool is_eos_token(int64_t id) const noexcept override {
        return id == end_of_text_id_ || id == eot_id_;
    }

    [[nodiscard]] int64_t added_token_id(std::string_view token) const noexcept override {
        return tok_.added_token_id(token);
    }

    void encode_into(std::string_view text,
                     std::vector<int64_t>& out,
                     bool parse_special) const override {
        tok_.encode_into(text, out, parse_special);
    }

    void decode_into(std::span<const int64_t> ids,
                     std::string& out,
                     bool skip_special) const override {
        tok_.decode_into(ids, out, skip_special);
    }

    [[nodiscard]] std::unique_ptr<IDecodeStream> make_decode_stream(
        bool skip_special) const override {
        return std::make_unique<BpeDecodeStream>(tok_, skip_special);
    }

    [[nodiscard]] std::string_view resolve_reasoning_effort(
        const ChatCompletionRequest& req) const noexcept override {
        return resolve_muse_glimmer_reasoning_effort(req.reasoning_effort, req.enable_thinking);
    }

    [[nodiscard]] std::unique_ptr<IChatStreamParser> make_chat_stream_parser(
        const std::vector<ToolDefinition>& active_tools,
        std::string_view /*effective_effort*/,
        uint64_t call_group_id) const override {
        return std::make_unique<MuseGlimmerStreamParser>(
            make_decode_stream(/*skip_special=*/true),
            active_tools,
            call_group_id,
            start_id_,
            message_id_,
            eom_id_);
    }

    void encode_cli_prompt(std::string_view system_prompt,
                           bool has_system,
                           std::string_view user_prompt,
                           std::vector<int64_t>& out) const override {
        out.clear();
        if (!has_system) {
            tok_.encode_into(user_prompt, out, /*parse_special=*/true);
            return;
        }
        ChatCompletionRequest req{};
        if (!system_prompt.empty()) {
            req.messages.push_back(ChatMessage{.role = "system", .content = std::string(system_prompt)});
        }
        req.messages.push_back(ChatMessage{.role = "user", .content = std::string(user_prompt)});
        std::vector<int32_t> ids;
        encode_chat_request(req, ids, tok_.vocab_size());
        out.reserve(ids.size());
        for (int32_t id : ids) {
            out.push_back(static_cast<int64_t>(id));
        }
    }

    void encode_chat_request(const ChatCompletionRequest& req,
                             std::vector<int32_t>& out_ids,
                             size_t max_vocab) const override {
        out_ids.clear();
        const size_t tok_vocab = tok_.vocab_size();
        const size_t vocab_limit = (max_vocab > 0) ? max_vocab : tok_vocab;
        out_ids.reserve(512 + req.messages.size() * 128);

        auto push_id = [&](int32_t id) {
            if (id >= 0 && static_cast<uint64_t>(id) < static_cast<uint64_t>(vocab_limit)) {
                out_ids.push_back(id);
            }
        };
        auto append_cached = [&](const std::vector<int32_t>& cached) {
            if (vocab_limit >= tok_vocab) {
                out_ids.insert(out_ids.end(), cached.begin(), cached.end());
            } else {
                for (int32_t id : cached) push_id(id);
            }
        };
        auto append_text = [&](std::string_view text) {
            if (text.empty()) return;
            const size_t start_idx = out_ids.size();
            tok_.encode_into(text, out_ids, /*add_special=*/false);
            clamp_encoded_tail(out_ids, start_idx, vocab_limit, tok_vocab);
        };

        std::vector<ToolDefinition> scratch_tools;
        const std::span<const ToolDefinition> active_tools =
            resolve_active_tools_for_req(req, scratch_tools);
        const std::string_view effort =
            resolve_muse_glimmer_reasoning_effort(req.reasoning_effort, req.enable_thinking);

        std::string instructions;
        size_t rest_start = 0;
        if (!req.messages.empty() &&
            (req.messages[0].role == "system" || req.messages[0].role == "developer")) {
            instructions = muse_glimmer_escape_instructions(req.messages[0].content);
            rest_start = 1;
        }

        const bool has_explicit_strength =
            find_ascii_icase(instructions, "reasoning strength:");

        // 1. System turn using pre-tokenized static scaffolding tags.
        append_cached(tags_.bos_start_system_msg);
        append_cached(tags_.sys_preamble_body);

        const std::string today = format_today_utc_or_local();
        if (!today.empty()) {
            append_text("\n\nCurrent date: " + today + ".");
        }
        if (!instructions.empty()) {
            append_cached(tags_.double_nl);
            append_text(instructions);
        }
        if (!active_tools.empty()) {
            std::string meta;
            std::string fns;
            (void)mg_render_tool_defs_body(
                active_tools, "tool_name_and_description", meta, fns);
            append_cached(tags_.double_nl);
            append_cached(tags_.tool_defs_header);
            append_text(meta);
            append_cached(tags_.tool_defs_fn_sep);
            append_text(fns);
            append_cached(tags_.tool_defs_footer);
        }
        if (!has_explicit_strength) {
            append_cached(tags_.double_nl);
            if (effort == "low") append_cached(tags_.effort_low);
            else if (effort == "medium") append_cached(tags_.effort_medium);
            else if (effort == "high") append_cached(tags_.effort_high);
            else append_cached(tags_.effort_xhigh);
        }
        append_cached(tags_.double_nl);
        if (active_tools.empty()) {
            append_cached(tags_.recipients_no_tools);
        } else {
            append_text(mg_render_valid_recipients(active_tools));
        }
        push_id(tags_.eot_id);

        // 2. Remaining conversation turns (zero tool reordering, exact Jinja order).
        const size_t n = req.messages.size();
        for (size_t i = rest_start; i < n; ++i) {
            const ChatMessage& m = req.messages[i];
            const bool is_last = (i + 1 == n);
            const int32_t end_id =
                (!is_last && req.messages[i + 1].role == m.role) ? tags_.eom_id : tags_.eot_id;

            if (m.role == "system" || m.role == "developer") {
                append_cached(m.role == "system" ? tags_.start_system_msg : tags_.start_developer_msg);
                append_text(muse_glimmer_esc(m.content));
                push_id(tags_.eot_id);
            } else if (m.role == "user") {
                append_cached(tags_.start_user_msg);
                append_text(muse_glimmer_esc(m.content));
                push_id(tags_.eot_id);
            } else if (m.role == "tool") {
                const std::string tname = mg_resolve_tool_msg_name(req.messages, m);
                push_id(tags_.start_id);
                append_text("tool " + muse_glimmer_esc_header(tname));
                push_id(tags_.message_id);
                append_text("<tool_output name=\"" + muse_glimmer_esc_attr(tname) + "\">\n");
                append_text(muse_glimmer_esc(m.content));
                append_cached(tags_.tool_output_close);
                push_id(tags_.eot_id);
            } else if (m.role == "assistant") {
                if (!m.reasoning_content.empty()) {
                    append_cached(tags_.start_assistant_self_msg);
                    append_text(muse_glimmer_esc(m.reasoning_content));
                    push_id(tags_.eom_id);
                }
                const std::string body = muse_glimmer_esc(m.content);
                if (!m.tool_calls.empty()) {
                    if (!body.empty()) {
                        append_cached(tags_.start_assistant_commentary_msg);
                        append_text(body);
                        push_id(tags_.eom_id);
                    }
                    for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                        const ToolCall& tc = m.tool_calls[ti];
                        const bool last_tc = (ti + 1 == m.tool_calls.size());
                        push_id(tags_.start_id);
                        append_text("assistant to=" + muse_glimmer_esc_header(tc.name));
                        push_id(tags_.message_id);
                        append_text(mg_render_atem(tc));
                        push_id(last_tc ? end_id : tags_.eom_id);
                    }
                } else if (!body.empty() || m.reasoning_content.empty()) {
                    append_cached(tags_.start_assistant_user_msg);
                    append_text(body);
                    push_id(tags_.eot_id);
                }
            }
        }

        // 3. Generation prompt: `<|start|>assistant` (exact Jinja suffix).
        append_cached(tags_.start_assistant);
        if (out_ids.empty()) {
            push_id(static_cast<int32_t>(bos_id_));
        }
    }

private:
    struct StaticTagCache {
        std::vector<int32_t> bos_start_system_msg;
        std::vector<int32_t> start_system_msg;
        std::vector<int32_t> start_developer_msg;
        std::vector<int32_t> start_user_msg;
        std::vector<int32_t> start_assistant;
        std::vector<int32_t> start_assistant_self_msg;
        std::vector<int32_t> start_assistant_commentary_msg;
        std::vector<int32_t> start_assistant_user_msg;
        std::vector<int32_t> sys_preamble_body;
        std::vector<int32_t> double_nl;
        std::vector<int32_t> effort_low;
        std::vector<int32_t> effort_medium;
        std::vector<int32_t> effort_high;
        std::vector<int32_t> effort_xhigh;
        std::vector<int32_t> recipients_no_tools;
        std::vector<int32_t> tool_defs_header;
        std::vector<int32_t> tool_defs_fn_sep;
        std::vector<int32_t> tool_defs_footer;
        std::vector<int32_t> tool_output_close;
        int32_t start_id = 200022;
        int32_t message_id = 200023;
        int32_t eom_id = 200007;
        int32_t eot_id = 200008;
    };

    BpeTokenizer tok_;
    int64_t bos_id_ = 200000;
    int64_t end_of_text_id_ = 200001;
    int64_t eom_id_ = 200007;
    int64_t eot_id_ = 200008;
    int64_t start_id_ = 200022;
    int64_t message_id_ = 200023;
    std::vector<int32_t> stop_ids_;
    StaticTagCache tags_;
};

// -----------------------------------------------------------------------------
// Qwen4 streaming output parser (<think>...</think> and <tool_call>...</tool_call>)
// Symmetric with MuseGlimmerStreamParser and matching serve.cpp Qwen4 semantics.
// -----------------------------------------------------------------------------

class Qwen4StreamParser final : public IChatStreamParser {
public:
    Qwen4StreamParser(std::unique_ptr<IDecodeStream> stream,
                      const std::vector<ToolDefinition>& active_tools,
                      std::string_view effective_effort,
                      uint64_t call_group_id,
                      int64_t think_start_id,
                      int64_t think_end_id,
                      int64_t tool_call_start_id,
                      int64_t tool_call_end_id)
        : stream_(std::move(stream)),
          active_tools_(active_tools),
          tools_enabled_(!active_tools.empty()),
          call_group_id_(call_group_id),
          think_start_id_(think_start_id),
          think_end_id_(think_end_id),
          tool_call_start_id_(tool_call_start_id),
          tool_call_end_id_(tool_call_end_id),
          in_thinking_(effective_effort != "off") {
        chunk_.reserve(64);
        if (tools_enabled_) {
            tool_buf_.reserve(256);
            raw_buf_.reserve(128);
        }
    }

    bool push_token(int32_t token_id, const EventFn& emit) override {
        const int64_t id = static_cast<int64_t>(token_id);
        if (think_start_id_ >= 0 && id == think_start_id_) {
            if (!in_tool_call_ && !in_thinking_) {
                chunk_.clear();
                stream_->flush_into(chunk_);
                stream_->reset();
                if (!chunk_.empty()) {
                    if (!feed_content(chunk_, /*flush_all=*/true, emit)) return false;
                } else if (tools_enabled_ && !raw_buf_.empty()) {
                    if (!feed_content("", /*flush_all=*/true, emit)) return false;
                }
                if (!in_tool_call_) {
                    in_thinking_ = true;
                }
            }
            return true;
        }
        if (think_end_id_ >= 0 && id == think_end_id_) {
            if (in_thinking_) {
                chunk_.clear();
                stream_->flush_into(chunk_);
                stream_->reset();
                if (!chunk_.empty() && !emit_reasoning(chunk_, emit)) {
                    return false;
                }
                in_thinking_ = false;
            }
            return true;
        }
        if (tools_enabled_ && tool_call_start_id_ >= 0 && id == tool_call_start_id_) {
            chunk_.clear();
            stream_->flush_into(chunk_);
            stream_->reset();
            if (in_tool_call_) {
                if (!raw_buf_.empty()) {
                    tool_buf_.append(raw_buf_);
                    raw_buf_.clear();
                }
                if (!chunk_.empty()) {
                    tool_buf_.append(chunk_);
                }
            } else if (!chunk_.empty()) {
                if (in_thinking_) {
                    if (!emit_reasoning(chunk_, emit)) return false;
                } else {
                    if (!feed_content(chunk_, /*flush_all=*/true, emit)) return false;
                }
            } else if (!in_thinking_ && !raw_buf_.empty()) {
                if (!feed_content("", /*flush_all=*/true, emit)) return false;
            }
            if (in_tool_call_) {
                if (!raw_buf_.empty()) {
                    tool_buf_.append(raw_buf_);
                    raw_buf_.clear();
                }
                unclosed_tool_ = true;
                if (!finalize_tool_buf(/*has_close_tag=*/false, emit)) return false;
            }
            in_thinking_ = false;
            in_tool_call_ = true;
            in_raw_tool_call_ = false;
            tool_buf_.clear();
            raw_buf_.clear();
            return true;
        }
        if (tools_enabled_ && tool_call_end_id_ >= 0 && id == tool_call_end_id_) {
            if (in_tool_call_) {
                chunk_.clear();
                stream_->flush_into(chunk_);
                stream_->reset();
                if (!raw_buf_.empty()) {
                    tool_buf_.append(raw_buf_);
                    raw_buf_.clear();
                }
                if (!chunk_.empty()) {
                    tool_buf_.append(chunk_);
                }
                in_tool_call_ = false;
                in_raw_tool_call_ = false;
                return finalize_tool_buf(/*has_close_tag=*/true, emit);
            }
            return true;
        }

        chunk_.clear();
        stream_->step_into(id, chunk_);
        if (chunk_.empty()) return true;
        if (in_tool_call_ && !in_raw_tool_call_) {
            tool_buf_.append(chunk_);
            return true;
        }
        if (in_thinking_) {
            return emit_reasoning(chunk_, emit);
        }
        return feed_content(chunk_, /*flush_all=*/false, emit);
    }

    void flush(const EventFn& emit) override {
        if (flushed_) return;
        flushed_ = true;
        chunk_.clear();
        stream_->flush_into(chunk_);
        if (in_tool_call_) {
            if (!raw_buf_.empty()) {
                tool_buf_.append(raw_buf_);
                raw_buf_.clear();
            }
            if (!chunk_.empty()) {
                tool_buf_.append(chunk_);
            }
            in_tool_call_ = false;
            in_raw_tool_call_ = false;
            unclosed_tool_ = true;
            (void)finalize_tool_buf(/*has_close_tag=*/false, emit);
            return;
        }
        if (!chunk_.empty()) {
            if (in_thinking_) {
                (void)emit_reasoning(chunk_, emit);
            } else {
                (void)feed_content(chunk_, /*flush_all=*/true, emit);
            }
        } else if (!in_thinking_ && tools_enabled_ && !raw_buf_.empty()) {
            (void)feed_content("", /*flush_all=*/true, emit);
        }
        if (in_tool_call_) {
            if (!raw_buf_.empty()) {
                tool_buf_.append(raw_buf_);
                raw_buf_.clear();
            }
            in_tool_call_ = false;
            in_raw_tool_call_ = false;
            unclosed_tool_ = true;
            (void)finalize_tool_buf(/*has_close_tag=*/false, emit);
        }
    }

    [[nodiscard]] const std::string& content_text() const noexcept override { return content_; }
    [[nodiscard]] const std::string& reasoning_text() const noexcept override { return reasoning_; }
    [[nodiscard]] const std::vector<ToolCall>& tool_calls() const noexcept override { return tool_calls_; }
    [[nodiscard]] size_t tool_parse_failures() const noexcept override { return tool_parse_fail_; }
    [[nodiscard]] bool has_unclosed_tool_call() const noexcept override { return unclosed_tool_; }

private:
    static constexpr std::string_view kToolOpen = "<tool_call>";
    static constexpr std::string_view kToolClose = "</tool_call>";

    bool emit_reasoning(std::string_view text, const EventFn& emit) {
        if (text.empty()) return true;
        reasoning_.append(text);
        return !emit || emit(ChatStreamEvent{.reasoning_delta = text});
    }

    bool emit_content(std::string_view text, const EventFn& emit) {
        if (text.empty()) return true;
        content_.append(text);
        return !emit || emit(ChatStreamEvent{.content_delta = text});
    }

    bool finalize_tool_buf(bool has_close_tag, const EventFn& emit) {
        std::string buf = std::move(tool_buf_);
        tool_buf_.clear();

        ToolCall tc;
        if (parse_qwen4_tool_call_body(buf, active_tools_, tc)) {
            const size_t idx = tool_calls_.size();
            tc.id = "call_" + std::to_string(call_group_id_) + "_" + std::to_string(idx);
            tc.type = "function";
            tool_calls_.push_back(std::move(tc));
            return !emit || emit(ChatStreamEvent{.tool_call = &tool_calls_.back(),
                                                 .tool_call_index = idx});
        }

        ++tool_parse_fail_;
        std::string raw;
        raw.reserve(kToolOpen.size() + buf.size() + (has_close_tag ? kToolClose.size() : 0));
        raw.append(kToolOpen);
        raw.append(buf);
        if (has_close_tag) raw.append(kToolClose);
        return emit_content(raw, emit);
    }

    bool feed_content(std::string_view text, bool flush_all, const EventFn& emit) {
        if (!tools_enabled_) {
            return emit_content(text, emit);
        }
        raw_buf_.append(text);
        while (!raw_buf_.empty()) {
            if (in_tool_call_) {
                const size_t close_pos = raw_buf_.find(kToolClose);
                if (close_pos != std::string::npos) {
                    tool_buf_.append(raw_buf_.data(), close_pos);
                    raw_buf_.erase(0, close_pos + kToolClose.size());
                    in_tool_call_ = false;
                    in_raw_tool_call_ = false;
                    if (!finalize_tool_buf(/*has_close_tag=*/true, emit)) return false;
                    continue;
                }
                if (!flush_all) {
                    const size_t hold = trailing_prefix_overlap(raw_buf_, kToolClose);
                    const size_t safe = raw_buf_.size() - hold;
                    if (safe > 0) {
                        tool_buf_.append(raw_buf_.data(), safe);
                        raw_buf_.erase(0, safe);
                    }
                    break;
                }
                tool_buf_.append(raw_buf_);
                raw_buf_.clear();
                break;
            }
            const size_t open_pos = raw_buf_.find(kToolOpen);
            if (open_pos != std::string::npos) {
                if (open_pos > 0) {
                    if (!emit_content(std::string_view(raw_buf_.data(), open_pos), emit)) {
                        raw_buf_.clear();
                        return false;
                    }
                }
                raw_buf_.erase(0, open_pos + kToolOpen.size());
                in_tool_call_ = true;
                in_raw_tool_call_ = true;
                tool_buf_.clear();
                continue;
            }
            if (!flush_all) {
                const size_t hold = trailing_prefix_overlap(raw_buf_, kToolOpen);
                const size_t safe = raw_buf_.size() - hold;
                if (safe > 0) {
                    const bool ok = emit_content(std::string_view(raw_buf_.data(), safe), emit);
                    raw_buf_.erase(0, safe);
                    if (!ok) return false;
                }
                break;
            }
            const bool ok = emit_content(raw_buf_, emit);
            raw_buf_.clear();
            return ok;
        }
        return true;
    }

    std::unique_ptr<IDecodeStream> stream_;
    const std::vector<ToolDefinition>& active_tools_;
    bool tools_enabled_ = false;
    uint64_t call_group_id_ = 0;
    int64_t think_start_id_ = Qwen4Tokenizer::kDefaultThinkStartTokenId;
    int64_t think_end_id_ = Qwen4Tokenizer::kDefaultThinkEndTokenId;
    int64_t tool_call_start_id_ = Qwen4Tokenizer::kDefaultToolCallStartTokenId;
    int64_t tool_call_end_id_ = Qwen4Tokenizer::kDefaultToolCallEndTokenId;

    bool in_thinking_ = true;
    bool in_tool_call_ = false;
    bool in_raw_tool_call_ = false;
    bool flushed_ = false;
    bool unclosed_tool_ = false;
    size_t tool_parse_fail_ = 0;

    std::string chunk_;
    std::string raw_buf_;
    std::string tool_buf_;
    std::string content_;
    std::string reasoning_;
    std::vector<ToolCall> tool_calls_;
};

class Qwen4ChatAdapter final : public IChatTokenizerAdapter {
public:
    explicit Qwen4ChatAdapter(BpeTokenizer tok) : tok_(std::move(tok)) {
        dedup_push_valid_stop(stop_ids_, tok_.eos_token_id());
        dedup_push_valid_stop(stop_ids_, tok_.im_end_id());
    }

    [[nodiscard]] std::string_view adapter_name() const noexcept override {
        return "qwen4-bpe";
    }

    [[nodiscard]] ModelArchitecture architecture() const noexcept override {
        return ModelArchitecture::Qwen4Moe;
    }

    [[nodiscard]] bool is_loaded() const noexcept override {
        return tok_.is_loaded();
    }

    [[nodiscard]] size_t vocab_size() const noexcept override {
        return tok_.vocab_size();
    }

    [[nodiscard]] size_t num_merges() const noexcept override {
        return tok_.num_merges();
    }

    [[nodiscard]] std::vector<int32_t> stop_token_ids() const override {
        return stop_ids_;
    }

    [[nodiscard]] bool is_eos_token(int64_t id) const noexcept override {
        return tok_.is_eos_token(id);
    }

    [[nodiscard]] int64_t added_token_id(std::string_view token) const noexcept override {
        return tok_.added_token_id(token);
    }

    void encode_into(std::string_view text,
                     std::vector<int64_t>& out,
                     bool parse_special) const override {
        tok_.encode_into(text, out, parse_special);
    }

    void decode_into(std::span<const int64_t> ids,
                     std::string& out,
                     bool skip_special) const override {
        tok_.decode_into(ids, out, skip_special);
    }

    [[nodiscard]] std::unique_ptr<IDecodeStream> make_decode_stream(
        bool skip_special) const override {
        return std::make_unique<BpeDecodeStream>(tok_, skip_special);
    }

    [[nodiscard]] std::string_view resolve_reasoning_effort(
        const ChatCompletionRequest& req) const noexcept override {
        if (!req.enable_thinking) return "off";
        return is_valid_reasoning_effort(req.reasoning_effort)
                   ? std::string_view(req.reasoning_effort)
                   : std::string_view("high");
    }

    [[nodiscard]] std::unique_ptr<IChatStreamParser> make_chat_stream_parser(
        const std::vector<ToolDefinition>& active_tools,
        std::string_view effective_effort,
        uint64_t call_group_id) const override {
        const int64_t think_start = tok_.think_start_id() >= 0
                                        ? tok_.think_start_id()
                                        : Qwen4Tokenizer::kDefaultThinkStartTokenId;
        const int64_t think_end = tok_.think_end_id() >= 0
                                      ? tok_.think_end_id()
                                      : Qwen4Tokenizer::kDefaultThinkEndTokenId;
        const int64_t tool_start = tok_.tool_call_start_id() >= 0
                                       ? tok_.tool_call_start_id()
                                       : Qwen4Tokenizer::kDefaultToolCallStartTokenId;
        const int64_t tool_end = tok_.tool_call_end_id() >= 0
                                     ? tok_.tool_call_end_id()
                                     : Qwen4Tokenizer::kDefaultToolCallEndTokenId;
        return std::make_unique<Qwen4StreamParser>(
            make_decode_stream(/*skip_special=*/true),
            active_tools,
            effective_effort,
            call_group_id,
            think_start,
            think_end,
            tool_start,
            tool_end);
    }

    void encode_cli_prompt(std::string_view system_prompt,
                           bool has_system,
                           std::string_view user_prompt,
                           std::vector<int64_t>& out) const override {
        out.clear();
        if (has_system) {
            tok_.encode_into("<|im_start|>system\n", out, /*parse_special=*/true);
            tok_.encode_into(system_prompt, out, /*parse_special=*/false);
            tok_.encode_into("<|im_end|>\n<|im_start|>user\n", out, /*parse_special=*/true);
            tok_.encode_into(user_prompt, out, /*parse_special=*/false);
            tok_.encode_into(
                "<|im_end|>\n<|im_start|>assistant\n<think></think>",
                out,
                /*parse_special=*/true);
        } else {
            tok_.encode_into(user_prompt, out, /*parse_special=*/true);
        }
    }

    void encode_chat_request(const ChatCompletionRequest& req,
                             std::vector<int32_t>& out_ids,
                             size_t max_vocab) const override {
        std::vector<ToolDefinition> scratch_tools;
        const std::span<const ToolDefinition> active_tools =
            resolve_active_tools_for_req(req, scratch_tools);
        tok_.encode_chat_request_into(req, active_tools, out_ids, max_vocab);
    }

private:
    BpeTokenizer tok_;
    std::vector<int32_t> stop_ids_;
};

// -----------------------------------------------------------------------------
// Hy4.1-flash-INT4 chat template, streaming parser, and tokenizer adapter
// -----------------------------------------------------------------------------

constexpr std::string_view kHy41StartTok = "<\xEF\xBD\x9C" "hy_start:opensource\xEF\xBD\x9C>";
constexpr std::string_view kHy41MiddleTok = "<\xEF\xBD\x9C" "hy_middle:opensource\xEF\xBD\x9C>";
constexpr std::string_view kHy41PadTok = "<\xEF\xBD\x9C" "hy_pad:opensource\xEF\xBD\x9C>";
constexpr std::string_view kHy41EndTok = "<\xEF\xBD\x9C" "hy_end:opensource\xEF\xBD\x9C>";
constexpr std::string_view kHy41ThinkBeginTok = "<think:opensource>";
constexpr std::string_view kHy41ThinkEndTok = "</think:opensource>";
constexpr std::string_view kHy41ToolCallBeginTok = "<tool_call:opensource>";
constexpr std::string_view kHy41ToolCallEndTok = "</tool_call:opensource>";
constexpr std::string_view kHy41ToolCallsBeginTok = "<tool_calls:opensource>";
constexpr std::string_view kHy41ToolCallsEndTok = "</tool_calls:opensource>";
constexpr std::string_view kHy41ToolRespBeginTok = "<tool_response:opensource>";
constexpr std::string_view kHy41ToolRespEndTok = "</tool_response:opensource>";
constexpr std::string_view kHy41ReasoningModeTok = "<\xEF\xBD\x9C" "reasoning_mode:opensource\xEF\xBD\x9C>";
constexpr std::string_view kHy41ArgKeyBeginTok = "<arg_key:opensource>";
constexpr std::string_view kHy41ArgKeyEndTok = "</arg_key:opensource>";
constexpr std::string_view kHy41ArgValBeginTok = "<arg_value:opensource>";
constexpr std::string_view kHy41ArgValEndTok = "</arg_value:opensource>";
constexpr std::string_view kHy41ImageStartTok =
    "<\xEF\xBD\x9C" "hy_image\xE2\x96\x81" "start:opensource\xEF\xBD\x9C>";
constexpr std::string_view kHy41ImageEndTok =
    "<\xEF\xBD\x9C" "hy_image\xE2\x96\x81" "end:opensource\xEF\xBD\x9C>";
constexpr std::string_view kHy41ImagePadTok =
    "<\xEF\xBD\x9C" "hy_image\xE2\x96\x81" "pad:opensource\xEF\xBD\x9C>";

constexpr int64_t kHy41DefaultStartId = 120000;
constexpr int64_t kHy41DefaultMiddleId = 120001;
constexpr int64_t kHy41DefaultPadId = 120002;
constexpr int64_t kHy41DefaultEndId = 120025;
constexpr int64_t kHy41DefaultThinkBeginId = 120029;
constexpr int64_t kHy41DefaultThinkEndId = 120030;
constexpr int64_t kHy41DefaultToolCallBeginId = 120033;
constexpr int64_t kHy41DefaultToolCallEndId = 120034;
constexpr int64_t kHy41DefaultToolCallsBeginId = 120035;
constexpr int64_t kHy41DefaultToolCallsEndId = 120036;
constexpr int64_t kHy41DefaultToolRespBeginId = 120037;
constexpr int64_t kHy41DefaultToolRespEndId = 120038;
constexpr int64_t kHy41DefaultReasoningModeId = 120039;
constexpr int64_t kHy41DefaultArgKeyBeginId = 120040;
constexpr int64_t kHy41DefaultArgKeyEndId = 120041;
constexpr int64_t kHy41DefaultArgValBeginId = 120042;
constexpr int64_t kHy41DefaultArgValEndId = 120043;
constexpr int64_t kHy41DefaultImageStartId = 120118;
constexpr int64_t kHy41DefaultImageEndId = 120119;
constexpr int64_t kHy41DefaultImagePadId = 120120;

enum class Hy41Tag : uint8_t {
    Start,
    Middle,
    End,
    ThinkBegin,
    ThinkEnd,
    ToolCallBegin,
    ToolCallEnd,
    ToolCallsBegin,
    ToolCallsEnd,
    ToolResponseBegin,
    ToolResponseEnd,
    ReasoningMode,
    ArgKeyBegin,
    ArgKeyEnd,
    ArgValueBegin,
    ArgValueEnd,
    ImageStart,
    ImageEnd,
    ImagePad,
};

std::string_view hy41_tag_text(Hy41Tag tag) noexcept {
    switch (tag) {
        case Hy41Tag::Start: return kHy41StartTok;
        case Hy41Tag::Middle: return kHy41MiddleTok;
        case Hy41Tag::End: return kHy41EndTok;
        case Hy41Tag::ThinkBegin: return kHy41ThinkBeginTok;
        case Hy41Tag::ThinkEnd: return kHy41ThinkEndTok;
        case Hy41Tag::ToolCallBegin: return kHy41ToolCallBeginTok;
        case Hy41Tag::ToolCallEnd: return kHy41ToolCallEndTok;
        case Hy41Tag::ToolCallsBegin: return kHy41ToolCallsBeginTok;
        case Hy41Tag::ToolCallsEnd: return kHy41ToolCallsEndTok;
        case Hy41Tag::ToolResponseBegin: return kHy41ToolRespBeginTok;
        case Hy41Tag::ToolResponseEnd: return kHy41ToolRespEndTok;
        case Hy41Tag::ReasoningMode: return kHy41ReasoningModeTok;
        case Hy41Tag::ArgKeyBegin: return kHy41ArgKeyBeginTok;
        case Hy41Tag::ArgKeyEnd: return kHy41ArgKeyEndTok;
        case Hy41Tag::ArgValueBegin: return kHy41ArgValBeginTok;
        case Hy41Tag::ArgValueEnd: return kHy41ArgValEndTok;
        case Hy41Tag::ImageStart: return kHy41ImageStartTok;
        case Hy41Tag::ImageEnd: return kHy41ImageEndTok;
        case Hy41Tag::ImagePad: return kHy41ImagePadTok;
    }
    return {};
}

bool hy41_message_has_images(const ChatMessage& m) noexcept {
    if (!m.images.empty()) return true;
    for (const auto& part : m.parts) {
        if (part.kind == ChatContentPart::Kind::Image) return true;
    }
    return false;
}

bool hy41_message_has_text_content(const ChatMessage& m) noexcept {
    if (!m.parts.empty()) {
        for (const auto& part : m.parts) {
            if (part.kind == ChatContentPart::Kind::Text && !part.text.empty()) {
                return true;
            }
        }
        return false;
    }
    return !m.content.empty();
}

// Serialize one Hy4.1 tool definition matching chat_template.jinja tool_to_json(t):
// unwraps "function" if present, omits "defer_loading" and "strict", and uses spaced JSON.
bool hy41_format_tool_json(const ToolDefinition& tool, std::string& out) {
    json::Value root;
    const bool parsed = json::parse(tool.raw_json, root) && root.is_object();
    const json::Value* fn = nullptr;
    json::Value fallback;
    if (parsed) {
        fn = root.find("function");
        if (!fn || !fn->is_object()) {
            fn = &root;
        }
    } else {
        json::Value::Object obj;
        obj.emplace_back("name", json::Value(tool.name));
        fallback = json::Value(std::move(obj));
        fn = &fallback;
    }

    if (const json::Value* dl = fn->find("defer_loading");
        dl && dl->as_bool() && *dl->as_bool()) {
        return false;
    }

    out.push_back('{');
    bool first = true;
    for (const auto& [k, v] : *fn->as_object()) {
        if (k == "defer_loading" || k == "strict") continue;
        if (!first) out.append(", ");
        first = false;
        out.push_back('"');
        json::escape_string_into(out, k);
        out.append("\": ");
        json::dump_into(v, out, /*spaced=*/true);
    }
    out.push_back('}');
    return true;
}

struct Hy41NormedItem {
    int64_t msg_idx = -1;
    std::vector<size_t> tool_cluster;
};

template <typename EmitTagFn, typename EmitTextFn>
void visit_hy41_chat_template(const ChatCompletionRequest& req,
                              std::span<const ToolDefinition> active_tools,
                              std::span<const size_t> image_token_counts,
                              const Hy41TemplateOptions& opts,
                              EmitTagFn&& emit_tag_raw,
                              EmitTextFn&& emit_text_raw) {
    std::string text_buf;
    text_buf.reserve(256);

    auto flush_text = [&]() {
        if (!text_buf.empty()) {
            emit_text_raw(std::string_view(text_buf));
            text_buf.clear();
        }
    };
    auto emit_tag = [&](Hy41Tag tag, size_t repeat = 1) {
        flush_text();
        emit_tag_raw(tag, repeat);
    };
    auto append_text = [&](std::string_view sv) {
        if (!sv.empty()) text_buf.append(sv);
    };

    // Merge consecutive tool messages into single tool clusters (matching merge_tool_responses).
    std::vector<Hy41NormedItem> normed;
    normed.reserve(req.messages.size());
    for (size_t i = 0; i < req.messages.size(); ++i) {
        if (req.messages[i].role == "tool") {
            if (normed.empty() || normed.back().msg_idx >= 0) {
                normed.push_back(Hy41NormedItem{.msg_idx = -1, .tool_cluster = {i}});
            } else {
                normed.back().tool_cluster.push_back(i);
            }
        } else {
            normed.push_back(Hy41NormedItem{.msg_idx = static_cast<int64_t>(i), .tool_cluster = {}});
        }
    }

    const bool has_leading_system =
        !normed.empty() && normed[0].msg_idx >= 0 &&
        req.messages[static_cast<size_t>(normed[0].msg_idx)].role == "system";

    int64_t last_user_index = -1;
    for (size_t i = 0; i < normed.size(); ++i) {
        if (normed[i].msg_idx >= 0 &&
            req.messages[static_cast<size_t>(normed[i].msg_idx)].role == "user") {
            last_user_index = static_cast<int64_t>(i);
        }
    }

    const std::string_view effort =
        resolve_hy41_reasoning_effort(req.reasoning_effort, req.enable_thinking);
    const bool preserved_thinking =
        opts.preserved_thinking.has_value() ? *opts.preserved_thinking : !active_tools.empty();

    size_t global_image_count = 0;

    auto emit_one_image = [&]() {
        const size_t img_idx = global_image_count;
        ++global_image_count;
        size_t num_pad_tokens = 1;
        if (!image_token_counts.empty()) {
            if (img_idx >= image_token_counts.size()) {
                throw std::invalid_argument(
                    "Hy41 image_token_counts has fewer entries than images in conversation");
            }
            num_pad_tokens = image_token_counts[img_idx];
            if (num_pad_tokens == 0) {
                throw std::invalid_argument("Hy41 image token count must be greater than zero");
            }
        }
        if (opts.add_vision_id) {
            append_text("Picture ");
            append_text(std::to_string(global_image_count));
            append_text(": ");
        }
        emit_tag(Hy41Tag::ImageStart);
        emit_tag(Hy41Tag::ImagePad, num_pad_tokens);
        emit_tag(Hy41Tag::ImageEnd);
    };

    auto emit_message_content = [&](const ChatMessage& m, bool is_system) {
        if (is_system && hy41_message_has_images(m)) {
            throw std::invalid_argument("System message cannot contain images.");
        }
        if (!m.parts.empty()) {
            for (const auto& part : m.parts) {
                if (part.kind == ChatContentPart::Kind::Text) {
                    append_text(part.text);
                } else {
                    emit_one_image();
                }
            }
        } else if (!m.images.empty()) {
            for (size_t k = 0; k < m.images.size(); ++k) {
                emit_one_image();
            }
            append_text(m.content);
        } else {
            append_text(m.content);
        }
    };

    auto emit_tools_prompt = [&]() {
        append_text(
            "# Tools\n\nYou may call one or more functions to assist with the user query."
            "\n\nYou are provided with function signatures within <tools></tools> XML tags:"
            "\n<tools>\n");
        bool first_tool = true;
        std::string tool_line;
        for (const auto& tool : active_tools) {
            tool_line.clear();
            if (!hy41_format_tool_json(tool, tool_line)) continue;
            if (!first_tool) append_text("\n");
            first_tool = false;
            append_text(tool_line);
        }
        append_text(
            "\n</tools>\n\n"
            "For function call returns, you should first print ");
        emit_tag(Hy41Tag::ToolCallsBegin);
        append_text("\nFor each function call, you should return object like:\n");
        emit_tag(Hy41Tag::ToolCallBegin);
        append_text("{function-name}");
        emit_tag(Hy41Tag::ArgKeyBegin);
        append_text("{arg-key-1}");
        emit_tag(Hy41Tag::ArgKeyEnd);
        emit_tag(Hy41Tag::ArgValueBegin);
        append_text("{arg-value-1}");
        emit_tag(Hy41Tag::ArgValueEnd);
        emit_tag(Hy41Tag::ArgKeyBegin);
        append_text("{arg-key-2}");
        emit_tag(Hy41Tag::ArgKeyEnd);
        emit_tag(Hy41Tag::ArgValueBegin);
        append_text("{arg-value-2}");
        emit_tag(Hy41Tag::ArgValueEnd);
        append_text("...");
        emit_tag(Hy41Tag::ToolCallEnd);
        append_text("\nAt the end of function call returns, you should print ");
        emit_tag(Hy41Tag::ToolCallsEnd);
    };

    // Synthesize leading system turn when messages[0] is not a system message.
    if (!has_leading_system) {
        emit_tag(Hy41Tag::Start);
        append_text("system");
        emit_tag(Hy41Tag::Middle);
        if (!active_tools.empty()) {
            emit_tools_prompt();
        }
        emit_tag(Hy41Tag::ReasoningMode);
        append_text("reasoning_effort:");
        append_text(effort);
        emit_tag(Hy41Tag::End);
    }

    bool last_is_assistant = false;
    std::vector<std::string_view> prev_tool_call_ids;

    for (size_t idx = 0; idx < normed.size(); ++idx) {
        const Hy41NormedItem& item = normed[idx];
        const bool is_last = (idx + 1 == normed.size());

        if (item.msg_idx >= 0) {
            const ChatMessage& m = req.messages[static_cast<size_t>(item.msg_idx)];
            if (m.role == "system") {
                if (hy41_message_has_images(m)) {
                    throw std::invalid_argument("System message cannot contain images.");
                }
                emit_tag(Hy41Tag::Start);
                append_text("system");
                emit_tag(Hy41Tag::Middle);
                if (idx == 0) {
                    if (!active_tools.empty()) {
                        emit_tools_prompt();
                        if (hy41_message_has_text_content(m)) {
                            append_text("\n\n");
                        }
                    }
                    emit_message_content(m, /*is_system=*/true);
                    emit_tag(Hy41Tag::ReasoningMode);
                    append_text("reasoning_effort:");
                    append_text(effort);
                } else {
                    emit_message_content(m, /*is_system=*/true);
                }
                emit_tag(Hy41Tag::End);
                prev_tool_call_ids.clear();
            } else if (m.role == "user") {
                emit_tag(Hy41Tag::Start);
                append_text("user");
                emit_tag(Hy41Tag::Middle);
                emit_message_content(m, /*is_system=*/false);
                emit_tag(Hy41Tag::End);
                prev_tool_call_ids.clear();
            } else if (m.role == "assistant") {
                const bool show_thinking =
                    (effort != "no_think") &&
                    (preserved_thinking || static_cast<int64_t>(idx) > last_user_index) &&
                    !m.reasoning_content.empty();

                emit_tag(Hy41Tag::Start);
                append_text("assistant");
                emit_tag(Hy41Tag::Middle);
                emit_tag(Hy41Tag::ThinkBegin);
                if (show_thinking) {
                    append_text(m.reasoning_content);
                }
                emit_tag(Hy41Tag::ThinkEnd);
                emit_message_content(m, /*is_system=*/false);

                if (!m.tool_calls.empty()) {
                    prev_tool_call_ids.clear();
                    bool ids_complete = true;
                    for (const auto& tc : m.tool_calls) {
                        if (!tc.id.empty()) {
                            prev_tool_call_ids.push_back(tc.id);
                        } else {
                            ids_complete = false;
                        }
                    }
                    if (!ids_complete) {
                        prev_tool_call_ids.clear();
                    }

                    emit_tag(Hy41Tag::ToolCallsBegin);
                    for (const auto& tc : m.tool_calls) {
                        emit_tag(Hy41Tag::ToolCallBegin);
                        append_text(tc.name);
                        json::Value args;
                        if (json::parse(trim_ascii_ws(tc.arguments), args) && args.is_object()) {
                            for (const auto& [k, v] : *args.as_object()) {
                                emit_tag(Hy41Tag::ArgKeyBegin);
                                append_text(k);
                                emit_tag(Hy41Tag::ArgKeyEnd);
                                emit_tag(Hy41Tag::ArgValueBegin);
                                if (const std::string* sv = v.as_string()) {
                                    append_text(*sv);
                                } else {
                                    append_text(json::dump(v, /*spaced=*/true));
                                }
                                emit_tag(Hy41Tag::ArgValueEnd);
                            }
                        }
                        emit_tag(Hy41Tag::ToolCallEnd);
                    }
                    emit_tag(Hy41Tag::ToolCallsEnd);
                } else {
                    prev_tool_call_ids.clear();
                }

                emit_tag(Hy41Tag::End);
                if (is_last) {
                    last_is_assistant = true;
                }
            } else {
                emit_tag(Hy41Tag::Start);
                append_text(m.role);
                emit_tag(Hy41Tag::Middle);
                emit_message_content(m, /*is_system=*/false);
                emit_tag(Hy41Tag::End);
                prev_tool_call_ids.clear();
            }
        } else {
            // Tool cluster: reorder by preceding assistant tool_call_ids when unambiguous.
            const auto& cluster = item.tool_cluster;
            std::vector<size_t> ordered;
            bool matched = false;
            if (!prev_tool_call_ids.empty() && prev_tool_call_ids.size() == cluster.size()) {
                ordered.reserve(cluster.size());
                matched = true;
                for (const std::string_view call_id : prev_tool_call_ids) {
                    size_t hit_count = 0;
                    size_t hit_idx = 0;
                    for (size_t mi : cluster) {
                        if (req.messages[mi].tool_call_id == call_id) {
                            ++hit_count;
                            hit_idx = mi;
                        }
                    }
                    if (hit_count == 1) {
                        ordered.push_back(hit_idx);
                    } else {
                        matched = false;
                        break;
                    }
                }
            }
            const auto& emit_order = matched ? ordered : cluster;
            emit_tag(Hy41Tag::Start);
            append_text("tool");
            emit_tag(Hy41Tag::Middle);
            for (size_t mi : emit_order) {
                emit_tag(Hy41Tag::ToolResponseBegin);
                emit_message_content(req.messages[mi], /*is_system=*/false);
                emit_tag(Hy41Tag::ToolResponseEnd);
            }
            emit_tag(Hy41Tag::End);
            prev_tool_call_ids.clear();
        }
    }

    if (opts.add_generation_prompt && !last_is_assistant) {
        emit_tag(Hy41Tag::Start);
        append_text("assistant");
        emit_tag(Hy41Tag::Middle);
        emit_tag(Hy41Tag::ThinkBegin);
        if (effort == "no_think") {
            emit_tag(Hy41Tag::ThinkEnd);
        }
    }

    flush_text();
}

// -----------------------------------------------------------------------------
// Hy4.1 streaming output parser (<think:opensource>...</think:opensource> and
// <tool_calls:opensource><tool_call:opensource>...</tool_call:opensource></tool_calls:opensource>)
// -----------------------------------------------------------------------------

class Hy41StreamParser final : public IChatStreamParser {
public:
    struct TokenIds {
        int64_t think_begin = kHy41DefaultThinkBeginId;
        int64_t think_end = kHy41DefaultThinkEndId;
        int64_t toolcall_begin = kHy41DefaultToolCallBeginId;
        int64_t toolcall_end = kHy41DefaultToolCallEndId;
        int64_t toolcalls_begin = kHy41DefaultToolCallsBeginId;
        int64_t toolcalls_end = kHy41DefaultToolCallsEndId;
        int64_t argkey_begin = kHy41DefaultArgKeyBeginId;
        int64_t argkey_end = kHy41DefaultArgKeyEndId;
        int64_t argval_begin = kHy41DefaultArgValBeginId;
        int64_t argval_end = kHy41DefaultArgValEndId;
    };

    Hy41StreamParser(std::unique_ptr<IDecodeStream> stream,
                     const std::vector<ToolDefinition>& active_tools,
                     std::string_view effective_effort,
                     uint64_t call_group_id,
                     TokenIds ids)
        : stream_(std::move(stream)),
          active_tools_(active_tools),
          tools_enabled_(!active_tools.empty()),
          call_group_id_(call_group_id),
          ids_(ids),
          in_thinking_(effective_effort != "no_think" &&
                       effective_effort != "off" &&
                       effective_effort != "none") {
        chunk_.reserve(64);
        if (tools_enabled_) {
            tool_buf_.reserve(256);
            raw_buf_.reserve(128);
        }
    }

    bool push_token(int32_t token_id, const EventFn& emit) override {
        const int64_t id = static_cast<int64_t>(token_id);

        if (ids_.think_begin >= 0 && id == ids_.think_begin) {
            if (!in_tool_calls_ && !in_thinking_) {
                chunk_.clear();
                stream_->flush_into(chunk_);
                stream_->reset();
                if (!chunk_.empty()) {
                    if (!feed_content(chunk_, /*flush_all=*/true, emit)) return false;
                } else if (tools_enabled_ && !raw_buf_.empty()) {
                    if (!feed_content("", /*flush_all=*/true, emit)) return false;
                }
                if (!in_tool_calls_) {
                    in_thinking_ = true;
                }
            }
            return true;
        }

        if (ids_.think_end >= 0 && id == ids_.think_end) {
            if (in_thinking_) {
                chunk_.clear();
                stream_->flush_into(chunk_);
                stream_->reset();
                if (!chunk_.empty() && !emit_reasoning(chunk_, emit)) {
                    return false;
                }
                in_thinking_ = false;
            }
            return true;
        }

        if (tools_enabled_) {
            if (ids_.toolcalls_begin >= 0 && id == ids_.toolcalls_begin) {
                chunk_.clear();
                stream_->flush_into(chunk_);
                stream_->reset();
                if (in_tool_calls_) {
                    if (!raw_buf_.empty()) {
                        tool_buf_.append(raw_buf_);
                        raw_buf_.clear();
                    }
                    if (!chunk_.empty()) {
                        tool_buf_.append(chunk_);
                    }
                    unclosed_tool_ = true;
                    if (!finalize_tool_buf(/*has_close_tag=*/false, emit)) return false;
                } else if (!chunk_.empty()) {
                    if (in_thinking_) {
                        if (!emit_reasoning(chunk_, emit)) return false;
                    } else {
                        if (!feed_content(chunk_, /*flush_all=*/true, emit)) return false;
                    }
                } else if (!in_thinking_ && !raw_buf_.empty()) {
                    if (!feed_content("", /*flush_all=*/true, emit)) return false;
                }
                in_thinking_ = false;
                in_tool_calls_ = true;
                in_bare_tool_call_ = false;
                in_raw_tool_ = false;
                tool_buf_.clear();
                raw_buf_.clear();
                return true;
            }

            if (ids_.toolcalls_end >= 0 && id == ids_.toolcalls_end) {
                if (in_tool_calls_) {
                    chunk_.clear();
                    stream_->flush_into(chunk_);
                    stream_->reset();
                    if (!raw_buf_.empty()) {
                        tool_buf_.append(raw_buf_);
                        raw_buf_.clear();
                    }
                    if (!chunk_.empty()) {
                        tool_buf_.append(chunk_);
                    }
                    in_tool_calls_ = false;
                    in_bare_tool_call_ = false;
                    in_raw_tool_ = false;
                    return finalize_tool_buf(/*has_close_tag=*/true, emit);
                }
                return true;
            }

            if (ids_.toolcall_begin >= 0 && id == ids_.toolcall_begin) {
                chunk_.clear();
                stream_->flush_into(chunk_);
                stream_->reset();
                if (in_tool_calls_) {
                    if (!raw_buf_.empty()) {
                        tool_buf_.append(raw_buf_);
                        raw_buf_.clear();
                    }
                    if (!chunk_.empty()) {
                        tool_buf_.append(chunk_);
                    }
                    tool_buf_.append(kHy41ToolCallBeginTok);
                    return true;
                }
                if (!chunk_.empty()) {
                    if (in_thinking_) {
                        if (!emit_reasoning(chunk_, emit)) return false;
                    } else {
                        if (!feed_content(chunk_, /*flush_all=*/true, emit)) return false;
                    }
                } else if (!in_thinking_ && !raw_buf_.empty()) {
                    if (!feed_content("", /*flush_all=*/true, emit)) return false;
                }
                in_thinking_ = false;
                in_tool_calls_ = true;
                in_bare_tool_call_ = true;
                in_raw_tool_ = false;
                tool_buf_.assign(kHy41ToolCallBeginTok);
                raw_buf_.clear();
                return true;
            }

            if (ids_.toolcall_end >= 0 && id == ids_.toolcall_end) {
                if (in_tool_calls_) {
                    chunk_.clear();
                    stream_->flush_into(chunk_);
                    stream_->reset();
                    if (!raw_buf_.empty()) {
                        tool_buf_.append(raw_buf_);
                        raw_buf_.clear();
                    }
                    if (!chunk_.empty()) {
                        tool_buf_.append(chunk_);
                    }
                    tool_buf_.append(kHy41ToolCallEndTok);
                    if (in_bare_tool_call_) {
                        in_tool_calls_ = false;
                        in_raw_tool_ = false;
                        const bool ok = finalize_tool_buf(/*has_close_tag=*/true, emit);
                        in_bare_tool_call_ = false;
                        return ok;
                    }
                }
                return true;
            }

            if (in_tool_calls_) {
                std::string_view arg_tag;
                if (ids_.argkey_begin >= 0 && id == ids_.argkey_begin) {
                    arg_tag = kHy41ArgKeyBeginTok;
                } else if (ids_.argkey_end >= 0 && id == ids_.argkey_end) {
                    arg_tag = kHy41ArgKeyEndTok;
                } else if (ids_.argval_begin >= 0 && id == ids_.argval_begin) {
                    arg_tag = kHy41ArgValBeginTok;
                } else if (ids_.argval_end >= 0 && id == ids_.argval_end) {
                    arg_tag = kHy41ArgValEndTok;
                }
                if (!arg_tag.empty()) {
                    chunk_.clear();
                    stream_->flush_into(chunk_);
                    stream_->reset();
                    if (!raw_buf_.empty()) {
                        tool_buf_.append(raw_buf_);
                        raw_buf_.clear();
                    }
                    if (!chunk_.empty()) {
                        tool_buf_.append(chunk_);
                    }
                    tool_buf_.append(arg_tag);
                    return true;
                }
            }
        }

        chunk_.clear();
        stream_->step_into(id, chunk_);
        if (chunk_.empty()) return true;
        if (in_tool_calls_ && !in_raw_tool_) {
            tool_buf_.append(chunk_);
            return true;
        }
        if (in_thinking_) {
            return emit_reasoning(chunk_, emit);
        }
        return feed_content(chunk_, /*flush_all=*/false, emit);
    }

    void flush(const EventFn& emit) override {
        if (flushed_) return;
        flushed_ = true;
        chunk_.clear();
        stream_->flush_into(chunk_);

        if (in_tool_calls_) {
            if (!raw_buf_.empty()) {
                tool_buf_.append(raw_buf_);
                raw_buf_.clear();
            }
            if (!chunk_.empty()) {
                tool_buf_.append(chunk_);
            }
            in_tool_calls_ = false;
            in_raw_tool_ = false;
            unclosed_tool_ = true;
            (void)finalize_tool_buf(/*has_close_tag=*/false, emit);
            in_bare_tool_call_ = false;
            return;
        }

        if (!chunk_.empty()) {
            if (in_thinking_) {
                (void)emit_reasoning(chunk_, emit);
            } else {
                (void)feed_content(chunk_, /*flush_all=*/true, emit);
            }
        } else if (!in_thinking_ && tools_enabled_ && !raw_buf_.empty()) {
            (void)feed_content("", /*flush_all=*/true, emit);
        }

        if (in_tool_calls_) {
            if (!raw_buf_.empty()) {
                tool_buf_.append(raw_buf_);
                raw_buf_.clear();
            }
            in_tool_calls_ = false;
            in_raw_tool_ = false;
            unclosed_tool_ = true;
            (void)finalize_tool_buf(/*has_close_tag=*/false, emit);
            in_bare_tool_call_ = false;
        }
    }

    [[nodiscard]] const std::string& content_text() const noexcept override { return content_; }
    [[nodiscard]] const std::string& reasoning_text() const noexcept override { return reasoning_; }
    [[nodiscard]] const std::vector<ToolCall>& tool_calls() const noexcept override { return tool_calls_; }
    [[nodiscard]] size_t tool_parse_failures() const noexcept override { return tool_parse_fail_; }
    [[nodiscard]] bool has_unclosed_tool_call() const noexcept override { return unclosed_tool_; }

private:
    bool emit_reasoning(std::string_view text, const EventFn& emit) {
        if (text.empty()) return true;
        reasoning_.append(text);
        return !emit || emit(ChatStreamEvent{.reasoning_delta = text});
    }

    bool emit_content(std::string_view text, const EventFn& emit) {
        if (text.empty()) return true;
        content_.append(text);
        return !emit || emit(ChatStreamEvent{.content_delta = text});
    }

    bool finalize_tool_buf(bool has_close_tag, const EventFn& emit) {
        std::string buf = std::move(tool_buf_);
        tool_buf_.clear();

        if (has_close_tag) {
            std::vector<ToolCall> parsed;
            if (parse_hy41_tool_calls(buf, active_tools_, parsed) && !parsed.empty()) {
                for (auto& tc : parsed) {
                    const size_t idx = tool_calls_.size();
                    tc.id = "call_" + std::to_string(call_group_id_) + "_" + std::to_string(idx);
                    tc.type = "function";
                    tool_calls_.push_back(std::move(tc));
                    if (emit && !emit(ChatStreamEvent{.tool_call = &tool_calls_.back(),
                                                      .tool_call_index = idx})) {
                        return false;
                    }
                }
                return true;
            }
        }

        ++tool_parse_fail_;
        std::string raw;
        if (in_bare_tool_call_) {
            raw = std::move(buf);
        } else {
            raw.reserve(kHy41ToolCallsBeginTok.size() + buf.size() +
                        (has_close_tag ? kHy41ToolCallsEndTok.size() : 0));
            raw.append(kHy41ToolCallsBeginTok);
            raw.append(buf);
            if (has_close_tag) raw.append(kHy41ToolCallsEndTok);
        }
        return emit_content(raw, emit);
    }

    bool feed_content(std::string_view text, bool flush_all, const EventFn& emit) {
        if (!tools_enabled_) {
            return emit_content(text, emit);
        }
        raw_buf_.append(text);
        while (!raw_buf_.empty()) {
            if (in_tool_calls_) {
                const size_t close_pos = raw_buf_.find(kHy41ToolCallsEndTok);
                if (close_pos != std::string::npos) {
                    tool_buf_.append(raw_buf_.data(), close_pos);
                    raw_buf_.erase(0, close_pos + kHy41ToolCallsEndTok.size());
                    in_tool_calls_ = false;
                    in_bare_tool_call_ = false;
                    in_raw_tool_ = false;
                    if (!finalize_tool_buf(/*has_close_tag=*/true, emit)) return false;
                    continue;
                }
                if (!flush_all) {
                    const size_t hold = trailing_prefix_overlap(raw_buf_, kHy41ToolCallsEndTok);
                    const size_t safe = raw_buf_.size() - hold;
                    if (safe > 0) {
                        tool_buf_.append(raw_buf_.data(), safe);
                        raw_buf_.erase(0, safe);
                    }
                    break;
                }
                tool_buf_.append(raw_buf_);
                raw_buf_.clear();
                break;
            }
            const size_t open_pos = raw_buf_.find(kHy41ToolCallsBeginTok);
            if (open_pos != std::string::npos) {
                if (open_pos > 0) {
                    if (!emit_content(std::string_view(raw_buf_.data(), open_pos), emit)) {
                        raw_buf_.clear();
                        return false;
                    }
                }
                raw_buf_.erase(0, open_pos + kHy41ToolCallsBeginTok.size());
                in_tool_calls_ = true;
                in_bare_tool_call_ = false;
                in_raw_tool_ = true;
                tool_buf_.clear();
                continue;
            }
            if (!flush_all) {
                const size_t hold = trailing_prefix_overlap(raw_buf_, kHy41ToolCallsBeginTok);
                const size_t safe = raw_buf_.size() - hold;
                if (safe > 0) {
                    const bool ok = emit_content(std::string_view(raw_buf_.data(), safe), emit);
                    raw_buf_.erase(0, safe);
                    if (!ok) return false;
                }
                break;
            }
            const bool ok = emit_content(raw_buf_, emit);
            raw_buf_.clear();
            return ok;
        }
        return true;
    }

    std::unique_ptr<IDecodeStream> stream_;
    const std::vector<ToolDefinition>& active_tools_;
    bool tools_enabled_ = false;
    uint64_t call_group_id_ = 0;
    TokenIds ids_;

    bool in_thinking_ = true;
    bool in_tool_calls_ = false;
    bool in_bare_tool_call_ = false;
    bool in_raw_tool_ = false;
    bool flushed_ = false;
    bool unclosed_tool_ = false;
    size_t tool_parse_fail_ = 0;

    std::string chunk_;
    std::string raw_buf_;
    std::string tool_buf_;
    std::string content_;
    std::string reasoning_;
    std::vector<ToolCall> tool_calls_;
};

// -----------------------------------------------------------------------------
// Hy4.1 ChatAdapter (model architecture Hy41Flash, registered as "hy41-bpe")
// -----------------------------------------------------------------------------

class Hy41ChatAdapter final : public IChatTokenizerAdapter {
public:
    Hy41ChatAdapter(ModelSpec /*spec*/, BpeTokenizer tok)
        : tok_(std::move(tok)) {
        auto resolve_id = [this](std::string_view token, int64_t fallback) -> int64_t {
            const int64_t id = tok_.added_token_id(token);
            return id >= 0 ? id : fallback;
        };

        start_id_ = resolve_id(kHy41StartTok, kHy41DefaultStartId);
        middle_id_ = resolve_id(kHy41MiddleTok, kHy41DefaultMiddleId);
        pad_id_ = resolve_id(kHy41PadTok, kHy41DefaultPadId);
        end_id_ = resolve_id(kHy41EndTok, kHy41DefaultEndId);
        think_begin_id_ = resolve_id(kHy41ThinkBeginTok, kHy41DefaultThinkBeginId);
        think_end_id_ = resolve_id(kHy41ThinkEndTok, kHy41DefaultThinkEndId);
        toolcall_begin_id_ = resolve_id(kHy41ToolCallBeginTok, kHy41DefaultToolCallBeginId);
        toolcall_end_id_ = resolve_id(kHy41ToolCallEndTok, kHy41DefaultToolCallEndId);
        toolcalls_begin_id_ = resolve_id(kHy41ToolCallsBeginTok, kHy41DefaultToolCallsBeginId);
        toolcalls_end_id_ = resolve_id(kHy41ToolCallsEndTok, kHy41DefaultToolCallsEndId);
        toolresp_begin_id_ = resolve_id(kHy41ToolRespBeginTok, kHy41DefaultToolRespBeginId);
        toolresp_end_id_ = resolve_id(kHy41ToolRespEndTok, kHy41DefaultToolRespEndId);
        reasoning_mode_id_ = resolve_id(kHy41ReasoningModeTok, kHy41DefaultReasoningModeId);
        argkey_begin_id_ = resolve_id(kHy41ArgKeyBeginTok, kHy41DefaultArgKeyBeginId);
        argkey_end_id_ = resolve_id(kHy41ArgKeyEndTok, kHy41DefaultArgKeyEndId);
        argval_begin_id_ = resolve_id(kHy41ArgValBeginTok, kHy41DefaultArgValBeginId);
        argval_end_id_ = resolve_id(kHy41ArgValEndTok, kHy41DefaultArgValEndId);
        image_start_id_ = resolve_id(kHy41ImageStartTok, kHy41DefaultImageStartId);
        image_end_id_ = resolve_id(kHy41ImageEndTok, kHy41DefaultImageEndId);
        image_pad_id_ = resolve_id(kHy41ImagePadTok, kHy41DefaultImagePadId);

        dedup_push_valid_stop(stop_ids_, end_id_);
    }

    [[nodiscard]] std::string_view adapter_name() const noexcept override {
        return "hy41-bpe";
    }

    [[nodiscard]] ModelArchitecture architecture() const noexcept override {
        return ModelArchitecture::Hy41Flash;
    }

    [[nodiscard]] bool is_loaded() const noexcept override {
        return tok_.is_loaded();
    }

    [[nodiscard]] size_t vocab_size() const noexcept override {
        return tok_.vocab_size();
    }

    [[nodiscard]] size_t num_merges() const noexcept override {
        return tok_.num_merges();
    }

    [[nodiscard]] std::vector<int32_t> stop_token_ids() const override {
        return stop_ids_;
    }

    [[nodiscard]] bool is_eos_token(int64_t id) const noexcept override {
        return id == end_id_;
    }

    [[nodiscard]] int64_t added_token_id(std::string_view token) const noexcept override {
        return tok_.added_token_id(token);
    }

    void encode_into(std::string_view text,
                     std::vector<int64_t>& out,
                     bool parse_special) const override {
        tok_.encode_into(text, out, parse_special);
    }

    void decode_into(std::span<const int64_t> ids,
                     std::string& out,
                     bool skip_special) const override {
        tok_.decode_into(ids, out, skip_special);
    }

    [[nodiscard]] std::unique_ptr<IDecodeStream> make_decode_stream(
        bool skip_special) const override {
        return std::make_unique<BpeDecodeStream>(tok_, skip_special);
    }

    [[nodiscard]] std::string_view resolve_reasoning_effort(
        const ChatCompletionRequest& req) const noexcept override {
        return resolve_hy41_reasoning_effort(req.reasoning_effort, req.enable_thinking);
    }

    [[nodiscard]] std::unique_ptr<IChatStreamParser> make_chat_stream_parser(
        const std::vector<ToolDefinition>& active_tools,
        std::string_view effective_effort,
        uint64_t call_group_id) const override {
        Hy41StreamParser::TokenIds ids{
            .think_begin = think_begin_id_,
            .think_end = think_end_id_,
            .toolcall_begin = toolcall_begin_id_,
            .toolcall_end = toolcall_end_id_,
            .toolcalls_begin = toolcalls_begin_id_,
            .toolcalls_end = toolcalls_end_id_,
            .argkey_begin = argkey_begin_id_,
            .argkey_end = argkey_end_id_,
            .argval_begin = argval_begin_id_,
            .argval_end = argval_end_id_,
        };
        return std::make_unique<Hy41StreamParser>(
            make_decode_stream(/*skip_special=*/true),
            active_tools,
            effective_effort,
            call_group_id,
            ids);
    }

    void encode_cli_prompt(std::string_view system_prompt,
                           bool has_system,
                           std::string_view user_prompt,
                           std::vector<int64_t>& out) const override {
        encode_cli_prompt(system_prompt, has_system, user_prompt, {}, out);
    }

    void encode_cli_prompt(std::string_view system_prompt,
                           bool has_system,
                           std::string_view user_prompt,
                           std::span<const size_t> image_token_counts,
                           std::vector<int64_t>& out) const override {
        out.clear();
        if (!has_system && image_token_counts.empty()) {
            tok_.encode_into(user_prompt, out, /*parse_special=*/true);
            return;
        }
        ChatCompletionRequest req{};
        if (has_system && !system_prompt.empty()) {
            req.messages.push_back(
                ChatMessage{.role = "system", .content = std::string(system_prompt)});
        }
        ChatMessage user_msg;
        user_msg.role = "user";
        user_msg.content = std::string(user_prompt);
        if (!image_token_counts.empty()) {
            user_msg.parts.reserve(image_token_counts.size() + (user_prompt.empty() ? 0 : 1));
            for (size_t i = 0; i < image_token_counts.size(); ++i) {
                user_msg.parts.push_back(ChatContentPart{
                    .kind = ChatContentPart::Kind::Image,
                    .text = {},
                    .image_index = i,
                });
            }
            if (!user_prompt.empty()) {
                user_msg.parts.push_back(ChatContentPart{
                    .kind = ChatContentPart::Kind::Text,
                    .text = std::string(user_prompt),
                    .image_index = 0,
                });
            }
        }
        req.messages.push_back(std::move(user_msg));

        std::vector<int32_t> ids;
        encode_chat_request(req, image_token_counts, ids, tok_.vocab_size());
        out.reserve(ids.size());
        for (int32_t id : ids) {
            out.push_back(static_cast<int64_t>(id));
        }
    }

    void encode_chat_request(const ChatCompletionRequest& req,
                             std::vector<int32_t>& out_ids,
                             size_t max_vocab) const override {
        encode_chat_request(req, {}, out_ids, max_vocab);
    }

    void encode_chat_request(const ChatCompletionRequest& req,
                             std::span<const size_t> image_token_counts,
                             std::vector<int32_t>& out_ids,
                             size_t max_vocab) const override {
        out_ids.clear();
        const size_t tok_vocab = tok_.vocab_size();
        const size_t vocab_limit = (max_vocab > 0) ? max_vocab : tok_vocab;

        size_t total_image_tokens = 0;
        for (size_t c : image_token_counts) total_image_tokens += c;
        out_ids.reserve(128 + req.messages.size() * 64 + total_image_tokens);

        auto resolve_tag_id = [&](Hy41Tag tag) noexcept -> int64_t {
            switch (tag) {
                case Hy41Tag::Start: return start_id_;
                case Hy41Tag::Middle: return middle_id_;
                case Hy41Tag::End: return end_id_;
                case Hy41Tag::ThinkBegin: return think_begin_id_;
                case Hy41Tag::ThinkEnd: return think_end_id_;
                case Hy41Tag::ToolCallBegin: return toolcall_begin_id_;
                case Hy41Tag::ToolCallEnd: return toolcall_end_id_;
                case Hy41Tag::ToolCallsBegin: return toolcalls_begin_id_;
                case Hy41Tag::ToolCallsEnd: return toolcalls_end_id_;
                case Hy41Tag::ToolResponseBegin: return toolresp_begin_id_;
                case Hy41Tag::ToolResponseEnd: return toolresp_end_id_;
                case Hy41Tag::ReasoningMode: return reasoning_mode_id_;
                case Hy41Tag::ArgKeyBegin: return argkey_begin_id_;
                case Hy41Tag::ArgKeyEnd: return argkey_end_id_;
                case Hy41Tag::ArgValueBegin: return argval_begin_id_;
                case Hy41Tag::ArgValueEnd: return argval_end_id_;
                case Hy41Tag::ImageStart: return image_start_id_;
                case Hy41Tag::ImageEnd: return image_end_id_;
                case Hy41Tag::ImagePad: return image_pad_id_;
            }
            return -1;
        };

        auto emit_tag = [&](Hy41Tag tag, size_t repeat) {
            const int64_t id = resolve_tag_id(tag);
            if (id < 0 || static_cast<uint64_t>(id) >= static_cast<uint64_t>(vocab_limit)) {
                return;
            }
            const auto id32 = static_cast<int32_t>(id);
            if (repeat == 1) {
                out_ids.push_back(id32);
            } else if (repeat > 1) {
                out_ids.insert(out_ids.end(), repeat, id32);
            }
        };

        auto emit_plain_text = [&](std::string_view text) {
            if (text.empty()) return;
            const size_t start_idx = out_ids.size();
            tok_.encode_into(text, out_ids, /*add_special=*/false);
            clamp_encoded_tail(out_ids, start_idx, vocab_limit, tok_vocab);
        };

        std::vector<ToolDefinition> scratch_tools;
        const std::span<const ToolDefinition> active_tools =
            resolve_active_tools_for_req(req, scratch_tools);

        Hy41TemplateOptions opts{};
        visit_hy41_chat_template(
            req, active_tools, image_token_counts, opts, emit_tag, emit_plain_text);

        if (out_ids.empty() && start_id_ >= 0 &&
            static_cast<uint64_t>(start_id_) < static_cast<uint64_t>(vocab_limit)) {
            out_ids.push_back(static_cast<int32_t>(start_id_));
        }
    }

private:
    BpeTokenizer tok_;
    int64_t start_id_ = kHy41DefaultStartId;
    int64_t middle_id_ = kHy41DefaultMiddleId;
    int64_t pad_id_ = kHy41DefaultPadId;
    int64_t end_id_ = kHy41DefaultEndId;
    int64_t think_begin_id_ = kHy41DefaultThinkBeginId;
    int64_t think_end_id_ = kHy41DefaultThinkEndId;
    int64_t toolcall_begin_id_ = kHy41DefaultToolCallBeginId;
    int64_t toolcall_end_id_ = kHy41DefaultToolCallEndId;
    int64_t toolcalls_begin_id_ = kHy41DefaultToolCallsBeginId;
    int64_t toolcalls_end_id_ = kHy41DefaultToolCallsEndId;
    int64_t toolresp_begin_id_ = kHy41DefaultToolRespBeginId;
    int64_t toolresp_end_id_ = kHy41DefaultToolRespEndId;
    int64_t reasoning_mode_id_ = kHy41DefaultReasoningModeId;
    int64_t argkey_begin_id_ = kHy41DefaultArgKeyBeginId;
    int64_t argkey_end_id_ = kHy41DefaultArgKeyEndId;
    int64_t argval_begin_id_ = kHy41DefaultArgValBeginId;
    int64_t argval_end_id_ = kHy41DefaultArgValEndId;
    int64_t image_start_id_ = kHy41DefaultImageStartId;
    int64_t image_end_id_ = kHy41DefaultImageEndId;
    int64_t image_pad_id_ = kHy41DefaultImagePadId;
    std::vector<int32_t> stop_ids_;
};

// -----------------------------------------------------------------------------
// GPT-OSS Harmony chat template, streaming parser, and tokenizer adapter
// -----------------------------------------------------------------------------

constexpr std::string_view kGptOssDefaultIdentity =
    "You are ChatGPT, a large language model trained by OpenAI.";
constexpr std::string_view kGptOssDefaultCutoff = "2024-06";

constexpr std::string_view kGptOssStartTok = "<|start|>";
constexpr std::string_view kGptOssChannelTok = "<|channel|>";
constexpr std::string_view kGptOssMessageTok = "<|message|>";
constexpr std::string_view kGptOssEndTok = "<|end|>";
constexpr std::string_view kGptOssConstrainTok = "<|constrain|>";
constexpr std::string_view kGptOssCallTok = "<|call|>";
constexpr std::string_view kGptOssReturnTok = "<|return|>";
constexpr std::string_view kGptOssEndOfTextTok = "<|endoftext|>";

constexpr int64_t kGptOssDefaultEndOfTextId = 199999;
constexpr int64_t kGptOssDefaultReturnId = 200002;
constexpr int64_t kGptOssDefaultConstrainId = 200003;
constexpr int64_t kGptOssDefaultChannelId = 200005;
constexpr int64_t kGptOssDefaultStartId = 200006;
constexpr int64_t kGptOssDefaultEndId = 200007;
constexpr int64_t kGptOssDefaultMessageId = 200008;
constexpr int64_t kGptOssDefaultCallId = 200012;

enum class GptOssTag : uint8_t {
    Start,
    Channel,
    Message,
    End,
    Constrain,
    Call,
    Return,
    EndOfText,
};

std::string_view gptoss_tag_text(GptOssTag tag) noexcept {
    switch (tag) {
        case GptOssTag::Start: return kGptOssStartTok;
        case GptOssTag::Channel: return kGptOssChannelTok;
        case GptOssTag::Message: return kGptOssMessageTok;
        case GptOssTag::End: return kGptOssEndTok;
        case GptOssTag::Constrain: return kGptOssConstrainTok;
        case GptOssTag::Call: return kGptOssCallTok;
        case GptOssTag::Return: return kGptOssReturnTok;
        case GptOssTag::EndOfText: return kGptOssEndOfTextTok;
    }
    return {};
}

bool gptoss_json_array_contains_string(const json::Value* arr_v,
                                       std::string_view target) noexcept {
    if (arr_v == nullptr || !arr_v->is_array()) return false;
    for (const auto& elem : *arr_v->as_array()) {
        if (const std::string* s = elem.as_string(); s != nullptr && *s == target) {
            return true;
        }
    }
    return false;
}

bool gptoss_is_truthy_bool(const json::Value* v) noexcept {
    return v != nullptr && v->as_bool() != nullptr && *v->as_bool();
}

std::string_view gptoss_get_string(const json::Value* v) noexcept {
    return (v != nullptr && v->as_string() != nullptr) ? std::string_view(*v->as_string())
                                                        : std::string_view{};
}

// Render a JSON Schema property into TypeScript type syntax matching chat_template.jinja.
std::string gptoss_render_typescript_type(const json::Value& param_spec, int depth = 0) {
    if (depth > 16 || !param_spec.is_object()) {
        return "any";
    }

    const json::Value* type_v = param_spec.find("type");
    const std::string_view type_str = gptoss_get_string(type_v);

    if (type_str == "array") {
        std::string out;
        const json::Value* items = param_spec.find("items");
        if (items != nullptr && items->is_object()) {
            const std::string_view item_type = gptoss_get_string(items->find("type"));
            if (item_type == "string") {
                out = "string[]";
            } else if (item_type == "number" || item_type == "integer") {
                out = "number[]";
            } else if (item_type == "boolean") {
                out = "boolean[]";
            } else {
                const std::string inner = gptoss_render_typescript_type(*items, depth + 1);
                if (inner == "object | object" || inner.size() > 50) {
                    out = "any[]";
                } else {
                    out = inner + "[]";
                }
            }
        } else {
            out = "any[]";
        }
        if (gptoss_is_truthy_bool(param_spec.find("nullable"))) {
            out.append(" | null");
        }
        return out;
    }

    if (type_v != nullptr && type_v->is_array() && !type_v->as_array()->empty()) {
        const auto& arr = *type_v->as_array();
        std::string out;
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out.append(" | ");
            if (const std::string* s = arr[i].as_string()) {
                out.append(*s);
            } else {
                out.append(json::dump(arr[i], /*spaced=*/false));
            }
        }
        return out;
    }

    if (const json::Value* one_of = param_spec.find("oneOf");
        one_of != nullptr && one_of->is_array() && !one_of->as_array()->empty()) {
        const auto& variants = *one_of->as_array();
        bool has_object_variants = false;
        for (const auto& variant : variants) {
            if (variant.is_object() && gptoss_get_string(variant.find("type")) == "object") {
                has_object_variants = true;
                break;
            }
        }
        if (has_object_variants && variants.size() > 1) {
            return "any";
        }
        std::string out;
        for (size_t i = 0; i < variants.size(); ++i) {
            const auto& variant = variants[i];
            out.append(gptoss_render_typescript_type(variant, depth + 1));
            if (variant.is_object()) {
                const std::string_view desc = gptoss_get_string(variant.find("description"));
                if (!desc.empty()) {
                    out.append("// ");
                    out.append(desc);
                }
                if (const json::Value* def = variant.find("default"); def != nullptr) {
                    out.append(" // default: ");
                    out.append(json::dump(*def, /*spaced=*/true));
                }
            }
            if (i + 1 < variants.size()) {
                out.append(" | ");
            }
        }
        return out;
    }

    if (type_str == "string") {
        if (const json::Value* enum_v = param_spec.find("enum");
            enum_v != nullptr && enum_v->is_array() && !enum_v->as_array()->empty()) {
            const auto& vals = *enum_v->as_array();
            std::string out;
            out.push_back('"');
            for (size_t i = 0; i < vals.size(); ++i) {
                if (i > 0) out.append("\" | \"");
                if (const std::string* s = vals[i].as_string()) {
                    out.append(*s);
                } else {
                    out.append(json::dump(vals[i], /*spaced=*/false));
                }
            }
            out.push_back('"');
            return out;
        }
        std::string out = "string";
        if (gptoss_is_truthy_bool(param_spec.find("nullable"))) {
            out.append(" | null");
        }
        return out;
    }

    if (type_str == "number" || type_str == "integer") {
        return "number";
    }
    if (type_str == "boolean") {
        return "boolean";
    }
    if (type_str == "object") {
        const json::Value* props = param_spec.find("properties");
        if (props != nullptr && props->is_object() && !props->as_object()->empty()) {
            const json::Value* required = param_spec.find("required");
            const auto& prop_list = *props->as_object();
            std::string out = "{\n";
            for (size_t i = 0; i < prop_list.size(); ++i) {
                const auto& [prop_name, prop_spec] = prop_list[i];
                out.append(prop_name);
                if (!gptoss_json_array_contains_string(required, prop_name)) {
                    out.push_back('?');
                }
                out.append(": ");
                out.append(gptoss_render_typescript_type(prop_spec, depth + 1));
                if (i + 1 < prop_list.size()) {
                    out.append(", ");
                }
            }
            out.push_back('}');
            return out;
        }
        return "object";
    }

    return "any";
}

// Render TypeScript `namespace functions { ... }` declarations matching chat_template.jinja.
std::string gptoss_render_tool_namespace(std::string_view namespace_name,
                                         std::span<const ToolDefinition> tools) {
    std::string out;
    out.reserve(256 + tools.size() * 192);
    out.append("## ");
    out.append(namespace_name);
    out.append("\n\nnamespace ");
    out.append(namespace_name);
    out.append(" {\n\n");

    for (const auto& tool : tools) {
        json::Value root;
        const bool parsed = json::parse(tool.raw_json, root) && root.is_object();
        const json::Value* fn = nullptr;
        json::Value fallback;
        if (parsed) {
            fn = root.find("function");
            if (fn == nullptr || !fn->is_object()) {
                fn = &root;
            }
        } else {
            json::Value::Object obj;
            obj.emplace_back("name", json::Value(tool.name));
            fallback = json::Value(std::move(obj));
            fn = &fallback;
        }

        std::string_view fn_name = gptoss_get_string(fn->find("name"));
        if (fn_name.empty()) {
            fn_name = tool.name;
        }
        const std::string_view fn_desc = gptoss_get_string(fn->find("description"));

        out.append("// ");
        out.append(fn_desc);
        out.push_back('\n');
        out.append("type ");
        out.append(fn_name);
        out.append(" = ");

        const json::Value* params = fn->find("parameters");
        const json::Value* props =
            (params != nullptr && params->is_object()) ? params->find("properties") : nullptr;
        if (props != nullptr && props->is_object() && !props->as_object()->empty()) {
            const json::Value* required = params->find("required");
            out.append("(_: {\n");
            for (const auto& [param_name, param_spec] : *props->as_object()) {
                if (param_spec.is_object()) {
                    const std::string_view pdesc = gptoss_get_string(param_spec.find("description"));
                    if (!pdesc.empty()) {
                        out.append("// ");
                        out.append(pdesc);
                        out.push_back('\n');
                    }
                }
                out.append(param_name);
                if (!gptoss_json_array_contains_string(required, param_name)) {
                    out.push_back('?');
                }
                out.append(": ");
                out.append(gptoss_render_typescript_type(param_spec));
                if (param_spec.is_object()) {
                    if (const json::Value* def = param_spec.find("default"); def != nullptr) {
                        const json::Value* enum_v = param_spec.find("enum");
                        const json::Value* one_of = param_spec.find("oneOf");
                        const bool has_enum =
                            enum_v != nullptr && enum_v->is_array() && !enum_v->as_array()->empty();
                        const bool has_one_of =
                            one_of != nullptr && one_of->is_array() && !one_of->as_array()->empty();
                        if (has_enum) {
                            out.append(", // default: ");
                            if (const std::string* ds = def->as_string()) {
                                out.append(*ds);
                            } else {
                                out.append(json::dump(*def, /*spaced=*/true));
                            }
                        } else if (has_one_of) {
                            out.append("// default: ");
                            if (const std::string* ds = def->as_string()) {
                                out.append(*ds);
                            } else {
                                out.append(json::dump(*def, /*spaced=*/true));
                            }
                        } else {
                            out.append(", // default: ");
                            out.append(json::dump(*def, /*spaced=*/true));
                        }
                    }
                }
                out.append(",\n");
            }
            out.append("}) => any;\n\n");
        } else {
            out.append("() => any;\n\n");
        }
    }

    out.append("} // namespace ");
    out.append(namespace_name);
    return out;
}

std::string gptoss_format_tool_args(std::string_view raw_args) {
    const std::string_view trimmed = trim_ascii_ws(raw_args);
    if (trimmed.empty()) {
        return "{}";
    }
    json::Value parsed;
    if (json::parse(trimmed, parsed)) {
        return std::string(trimmed);
    }
    return mg_json_quote_str(raw_args);
}

std::string gptoss_resolve_tool_name(const std::vector<ChatMessage>& messages,
                                     size_t msg_idx,
                                     const ChatMessage& tm,
                                     const std::string& last_tool_call_name) {
    if (!tm.tool_call_id.empty()) {
        // When a preceding assistant message made parallel calls, match by tool_call_id first.
        for (size_t k = msg_idx; k > 0; --k) {
            const ChatMessage& prev = messages[k - 1];
            if (prev.role == "assistant") {
                if (prev.tool_calls.size() > 1) {
                    for (const auto& tc : prev.tool_calls) {
                        if (tc.id == tm.tool_call_id && !tc.name.empty()) {
                            return tc.name;
                        }
                    }
                }
                break;
            }
            if (prev.role != "tool") {
                break;
            }
        }
    }
    if (!last_tool_call_name.empty()) {
        return last_tool_call_name;
    }
    if (!tm.name.empty()) {
        return tm.name;
    }
    if (!tm.tool_call_id.empty()) {
        for (size_t k = msg_idx; k > 0; --k) {
            for (const auto& tc : messages[k - 1].tool_calls) {
                if (tc.id == tm.tool_call_id && !tc.name.empty()) {
                    return tc.name;
                }
            }
        }
    }
    return {};
}

// Shared GPT-OSS Harmony chat template visitor used by both text rendering and
// anti-injection token encoding so both paths stay byte-for-byte identical.
template <typename EmitTagFn, typename EmitTextFn>
void visit_gptoss_chat_template(const ChatCompletionRequest& req,
                                std::span<const ToolDefinition> active_tools,
                                const GptOssTemplateOptions& opts,
                                EmitTagFn&& emit_tag_raw,
                                EmitTextFn&& emit_text_raw) {
    std::string text_buf;
    text_buf.reserve(512);

    auto flush_text = [&]() {
        if (!text_buf.empty()) {
            emit_text_raw(std::string_view(text_buf));
            text_buf.clear();
        }
    };
    auto emit_tag = [&](GptOssTag tag) {
        flush_text();
        emit_tag_raw(tag);
    };
    auto append_text = [&](std::string_view sv) {
        if (!sv.empty()) {
            text_buf.append(sv);
        }
    };

    const std::string_view identity =
        opts.model_identity.empty() ? kGptOssDefaultIdentity
                                    : std::string_view(opts.model_identity);
    const std::string_view cutoff =
        opts.cutoff_date.empty() ? kGptOssDefaultCutoff : std::string_view(opts.cutoff_date);
    const std::string_view effort =
        resolve_gptoss_reasoning_effort(req.reasoning_effort, req.enable_thinking);

    // 1. System message.
    emit_tag(GptOssTag::Start);
    append_text("system");
    emit_tag(GptOssTag::Message);
    append_text(identity);
    append_text("\nKnowledge cutoff: ");
    append_text(cutoff);
    append_text("\n");
    if (!opts.omit_current_date) {
        const std::string cdate =
            opts.current_date.empty() ? format_today_utc_or_local() : opts.current_date;
        if (!cdate.empty()) {
            append_text("Current date: ");
            append_text(cdate);
            append_text("\n\n");
        }
    }
    append_text("Reasoning: ");
    append_text(effort);
    append_text("\n\n");
    append_text(
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.");
    if (!active_tools.empty()) {
        append_text("\nCalls to these tools must go to the commentary channel: 'functions'.");
    }
    emit_tag(GptOssTag::End);

    // 2. Leading developer/system message and optional tool declarations.
    std::string_view developer_message;
    size_t loop_start = 0;
    if (!req.messages.empty() &&
        (req.messages[0].role == "developer" || req.messages[0].role == "system")) {
        developer_message = req.messages[0].content;
        loop_start = 1;
    }

    if (!developer_message.empty() || !active_tools.empty()) {
        emit_tag(GptOssTag::Start);
        append_text("developer");
        emit_tag(GptOssTag::Message);
        if (!developer_message.empty()) {
            append_text("# Instructions\n\n");
            append_text(developer_message);
            append_text("\n\n");
        }
        if (!active_tools.empty()) {
            append_text("# Tools\n\n");
            append_text(gptoss_render_tool_namespace("functions", active_tools));
        }
        emit_tag(GptOssTag::End);
    }

    // 3. Remaining conversation messages.
    std::string last_tool_call_name;
    const size_t n = req.messages.size();
    for (size_t i = loop_start; i < n; ++i) {
        const ChatMessage& m = req.messages[i];
        const bool is_last = (i + 1 == n);

        if (m.role == "assistant") {
            if (!m.tool_calls.empty()) {
                bool future_final_found = false;
                for (size_t j = i + 1; j < n; ++j) {
                    if (req.messages[j].role == "assistant" &&
                        req.messages[j].tool_calls.empty()) {
                        future_final_found = true;
                        break;
                    }
                }
                const std::string_view analysis =
                    !m.reasoning_content.empty() ? std::string_view(m.reasoning_content)
                                                 : std::string_view(m.content);
                if (!analysis.empty() && !future_final_found) {
                    emit_tag(GptOssTag::Start);
                    append_text("assistant");
                    emit_tag(GptOssTag::Channel);
                    append_text("analysis");
                    emit_tag(GptOssTag::Message);
                    append_text(analysis);
                    emit_tag(GptOssTag::End);
                }
                for (const auto& tc : m.tool_calls) {
                    emit_tag(GptOssTag::Start);
                    append_text("assistant to=functions.");
                    append_text(tc.name);
                    emit_tag(GptOssTag::Channel);
                    append_text("commentary json");
                    emit_tag(GptOssTag::Message);
                    append_text(gptoss_format_tool_args(tc.arguments));
                    emit_tag(GptOssTag::Call);
                    last_tool_call_name = tc.name;
                }
            } else if (is_last && !opts.add_generation_prompt) {
                if (!m.reasoning_content.empty()) {
                    emit_tag(GptOssTag::Start);
                    append_text("assistant");
                    emit_tag(GptOssTag::Channel);
                    append_text("analysis");
                    emit_tag(GptOssTag::Message);
                    append_text(m.reasoning_content);
                    emit_tag(GptOssTag::End);
                }
                emit_tag(GptOssTag::Start);
                append_text("assistant");
                emit_tag(GptOssTag::Channel);
                append_text("final");
                emit_tag(GptOssTag::Message);
                append_text(m.content);
                emit_tag(GptOssTag::Return);
                last_tool_call_name.clear();
            } else {
                emit_tag(GptOssTag::Start);
                append_text("assistant");
                emit_tag(GptOssTag::Channel);
                append_text("final");
                emit_tag(GptOssTag::Message);
                append_text(m.content);
                emit_tag(GptOssTag::End);
                last_tool_call_name.clear();
            }
        } else if (m.role == "tool") {
            const std::string tool_name =
                gptoss_resolve_tool_name(req.messages, i, m, last_tool_call_name);
            emit_tag(GptOssTag::Start);
            append_text("functions.");
            append_text(tool_name);
            append_text(" to=assistant");
            emit_tag(GptOssTag::Channel);
            append_text("commentary");
            emit_tag(GptOssTag::Message);
            append_text(mg_json_quote_str(m.content));
            emit_tag(GptOssTag::End);
        } else if (m.role == "user") {
            emit_tag(GptOssTag::Start);
            append_text("user");
            emit_tag(GptOssTag::Message);
            append_text(m.content);
            emit_tag(GptOssTag::End);
        }
    }

    // 4. Generation prompt.
    if (opts.add_generation_prompt) {
        emit_tag(GptOssTag::Start);
        append_text("assistant");
    }

    flush_text();
}

// -----------------------------------------------------------------------------
// GPT-OSS Harmony streaming output parser
// -----------------------------------------------------------------------------

class GptOssHarmonyStreamParser final : public IChatStreamParser {
public:
    struct TokenIds {
        int64_t start = kGptOssDefaultStartId;
        int64_t channel = kGptOssDefaultChannelId;
        int64_t message = kGptOssDefaultMessageId;
        int64_t end = kGptOssDefaultEndId;
        int64_t constrain = kGptOssDefaultConstrainId;
        int64_t call = kGptOssDefaultCallId;
        int64_t return_tok = kGptOssDefaultReturnId;
        int64_t endoftext = kGptOssDefaultEndOfTextId;
    };

    GptOssHarmonyStreamParser(std::unique_ptr<IDecodeStream> stream,
                              const std::vector<ToolDefinition>& active_tools,
                              uint64_t call_group_id,
                              TokenIds ids)
        : stream_(std::move(stream)),
          active_tools_(active_tools),
          call_group_id_(call_group_id),
          ids_(ids) {
        chunk_.reserve(64);
        scan_buf_.reserve(64);
        pre_channel_buf_.reserve(64);
        channel_buf_.reserve(64);
        tool_buf_.reserve(256);
    }

    bool push_token(int32_t token_id, const EventFn& emit) override {
        const int64_t id = static_cast<int64_t>(token_id);

        if (auto tag = match_special_token(id); tag.has_value()) {
            // Flush any pending multi-byte UTF-8 fragment and buffered scan bytes
            // belonging to the segment before this structural boundary.
            chunk_.clear();
            stream_->flush_into(chunk_);
            stream_->reset();
            if (!chunk_.empty() || !scan_buf_.empty()) {
                if (!feed_decoded_text(chunk_, /*flush_all=*/true, emit)) {
                    return false;
                }
            }
            return handle_tag(*tag, emit);
        }

        chunk_.clear();
        stream_->step_into(id, chunk_);
        if (chunk_.empty()) {
            return true;
        }
        return feed_decoded_text(chunk_, /*flush_all=*/false, emit);
    }

    void flush(const EventFn& emit) override {
        if (flushed_) return;
        flushed_ = true;

        chunk_.clear();
        stream_->flush_into(chunk_);
        stream_->reset();
        if (!chunk_.empty() || !scan_buf_.empty()) {
            (void)feed_decoded_text(chunk_, /*flush_all=*/true, emit);
        }

        if (state_ == State::ExpectPreChannel) {
            if (!pre_channel_buf_.empty() && !saw_start_token_in_segment_) {
                std::string pending = std::move(pre_channel_buf_);
                pre_channel_buf_.clear();
                state_ = State::InBody;
                body_mode_ = BodyMode::FallbackContent;
                (void)emit_content(pending, emit);
            }
            pre_channel_buf_.clear();
            return;
        }

        if (state_ == State::InBody && body_mode_ == BodyMode::ToolCall) {
            (void)finalize_tool_call(/*closed_by_tag=*/false, emit);
        }
    }

    [[nodiscard]] const std::string& content_text() const noexcept override { return content_; }
    [[nodiscard]] const std::string& reasoning_text() const noexcept override { return reasoning_; }
    [[nodiscard]] const std::vector<ToolCall>& tool_calls() const noexcept override { return tool_calls_; }
    [[nodiscard]] size_t tool_parse_failures() const noexcept override { return tool_parse_fail_; }
    [[nodiscard]] bool has_unclosed_tool_call() const noexcept override { return unclosed_tool_; }

private:
    enum class State : uint8_t {
        ExpectPreChannel,
        InChannelHeader,
        InConstrain,
        InBody,
    };

    enum class BodyMode : uint8_t {
        FallbackContent,
        Reasoning,
        Content,
        ToolCall,
    };

    struct LiteralTagEntry {
        std::string_view text;
        GptOssTag tag;
    };

    static constexpr LiteralTagEntry kLiteralTags[] = {
        {kGptOssStartTok, GptOssTag::Start},
        {kGptOssChannelTok, GptOssTag::Channel},
        {kGptOssMessageTok, GptOssTag::Message},
        {kGptOssEndTok, GptOssTag::End},
        {kGptOssConstrainTok, GptOssTag::Constrain},
        {kGptOssCallTok, GptOssTag::Call},
        {kGptOssReturnTok, GptOssTag::Return},
        {kGptOssEndOfTextTok, GptOssTag::EndOfText},
    };

    [[nodiscard]] std::optional<GptOssTag> match_special_token(int64_t id) const noexcept {
        if (ids_.start >= 0 && id == ids_.start) return GptOssTag::Start;
        if (ids_.channel >= 0 && id == ids_.channel) return GptOssTag::Channel;
        if (ids_.message >= 0 && id == ids_.message) return GptOssTag::Message;
        if (ids_.end >= 0 && id == ids_.end) return GptOssTag::End;
        if (ids_.constrain >= 0 && id == ids_.constrain) return GptOssTag::Constrain;
        if (ids_.call >= 0 && id == ids_.call) return GptOssTag::Call;
        if (ids_.return_tok >= 0 && id == ids_.return_tok) return GptOssTag::Return;
        if (ids_.endoftext >= 0 && id == ids_.endoftext) return GptOssTag::EndOfText;
        return std::nullopt;
    }

    static bool is_horiz_ws(char c) noexcept {
        return c == ' ' || c == '\t';
    }

    // Return true if `s` could still be a valid pre-<|channel|> Harmony header
    // (optional role "assistant" and/or recipient "to=<target>") with no newlines.
    static bool could_be_pre_channel_header(std::string_view s) noexcept {
        if (s.size() > 160) return false;
        for (char c : s) {
            if (c == '\n' || c == '\r') return false;
        }
        while (!s.empty() && is_horiz_ws(s.front())) {
            s.remove_prefix(1);
        }
        if (s.empty()) return true;

        auto check_to_prefix = [](std::string_view rem) noexcept -> bool {
            if (rem.empty()) return true;
            if (rem.size() < 3) {
                return std::string_view("to=").starts_with(rem);
            }
            if (!rem.starts_with("to=")) return false;
            rem.remove_prefix(3);
            // Allow recipient token followed by optional trailing horizontal whitespace only.
            size_t i = 0;
            while (i < rem.size() && !is_horiz_ws(rem[i])) ++i;
            while (i < rem.size() && is_horiz_ws(rem[i])) ++i;
            return i == rem.size();
        };

        constexpr std::string_view kAssistant = "assistant";
        if (s.size() < kAssistant.size()) {
            if (kAssistant.starts_with(s)) return true;
            return check_to_prefix(s);
        }
        if (s.starts_with(kAssistant)) {
            std::string_view after = s.substr(kAssistant.size());
            if (after.empty()) return true;
            if (!is_horiz_ws(after.front())) return false;
            while (!after.empty() && is_horiz_ws(after.front())) {
                after.remove_prefix(1);
            }
            return check_to_prefix(after);
        }
        return check_to_prefix(s);
    }

    static std::string_view extract_recipient_token(std::string_view text) noexcept {
        size_t pos = 0;
        while (pos < text.size()) {
            while (pos < text.size() &&
                   std::isspace(static_cast<unsigned char>(text[pos]))) {
                ++pos;
            }
            if (pos >= text.size()) break;
            const size_t tok_start = pos;
            while (pos < text.size() &&
                   !std::isspace(static_cast<unsigned char>(text[pos]))) {
                ++pos;
            }
            const std::string_view tok = text.substr(tok_start, pos - tok_start);
            if (tok.starts_with("to=") && tok.size() > 3) {
                return tok.substr(3);
            }
        }
        return {};
    }

    [[nodiscard]] bool matches_active_tool_name(std::string_view name) const noexcept {
        for (const auto& t : active_tools_) {
            if (t.name == name) return true;
        }
        return false;
    }

    bool emit_reasoning(std::string_view text, const EventFn& emit) {
        if (text.empty()) return true;
        reasoning_.append(text);
        return !emit || emit(ChatStreamEvent{.reasoning_delta = text});
    }

    bool emit_content(std::string_view text, const EventFn& emit) {
        if (text.empty()) return true;
        content_.append(text);
        return !emit || emit(ChatStreamEvent{.content_delta = text});
    }

    void reset_for_next_header(bool saw_start_token) {
        pre_channel_buf_.clear();
        channel_buf_.clear();
        constrain_buf_.clear();
        tool_buf_.clear();
        current_tool_name_.clear();
        state_ = State::ExpectPreChannel;
        body_mode_ = BodyMode::Content;
        saw_start_token_in_segment_ = saw_start_token;
    }

    void enter_body_from_header() {
        const std::string_view ch_trimmed = trim_ascii_ws(channel_buf_);
        size_t ch_end = 0;
        while (ch_end < ch_trimmed.size() &&
               !std::isspace(static_cast<unsigned char>(ch_trimmed[ch_end]))) {
            ++ch_end;
        }
        const std::string_view channel = ch_trimmed.substr(0, ch_end);
        const std::string_view ch_rest = ch_trimmed.substr(ch_end);

        std::string_view recipient = extract_recipient_token(pre_channel_buf_);
        if (recipient.empty()) {
            recipient = extract_recipient_token(ch_rest);
        }

        current_tool_name_.clear();
        tool_buf_.clear();
        state_ = State::InBody;

        if (channel == "analysis") {
            body_mode_ = BodyMode::Reasoning;
        } else if (channel == "commentary") {
            if (recipient.starts_with("functions.") && recipient.size() > 10) {
                current_tool_name_.assign(recipient.substr(10));
                body_mode_ = BodyMode::ToolCall;
            } else if (!recipient.empty() && recipient != "assistant" && recipient != "user" &&
                       matches_active_tool_name(recipient)) {
                current_tool_name_.assign(recipient);
                body_mode_ = BodyMode::ToolCall;
            } else {
                body_mode_ = BodyMode::Content;
            }
        } else {
            body_mode_ = BodyMode::Content;
        }

        pre_channel_buf_.clear();
        channel_buf_.clear();
        constrain_buf_.clear();
    }

    void coerce_json_args_inplace(json::Value& parsed, std::string_view fn_name) const {
        if (!parsed.is_object()) return;
        const std::unordered_map<std::string, std::string>* param_types = nullptr;
        for (const auto& t : active_tools_) {
            if (t.name == fn_name) {
                param_types = &t.param_types;
                break;
            }
        }
        if (param_types == nullptr || param_types->empty()) return;

        auto* obj = parsed.as_object();
        if (obj == nullptr) return;
        for (auto& [k, v] : *obj) {
            const auto it = param_types->find(k);
            if (it == param_types->end()) continue;
            const std::string_view kind = it->second;
            if (const std::string* sv = v.as_string(); sv != nullptr && kind != "string") {
                v = mg_coerce_param_value(*sv, kind);
            } else if (kind == "integer" && v.is_double()) {
                const double dv = *v.as_double();
                if (std::isfinite(dv) && std::trunc(dv) == dv &&
                    dv >= static_cast<double>(std::numeric_limits<int64_t>::min()) &&
                    dv <= static_cast<double>(std::numeric_limits<int64_t>::max())) {
                    v = json::Value(static_cast<int64_t>(dv));
                }
            }
        }
    }

    bool finalize_tool_call(bool closed_by_tag, const EventFn& emit) {
        std::string raw_buf = std::move(tool_buf_);
        std::string fn_name = std::move(current_tool_name_);
        tool_buf_.clear();
        current_tool_name_.clear();

        const std::string_view trimmed = trim_ascii_ws(raw_buf);
        json::Value parsed;
        bool valid_object = false;
        if (trimmed.empty() && closed_by_tag && !fn_name.empty()) {
            parsed = json::Value::make_object();
            valid_object = true;
        } else if (!trimmed.empty() && json::parse(trimmed, parsed) && parsed.is_object()) {
            valid_object = true;
        }

        if (valid_object && !fn_name.empty()) {
            coerce_json_args_inplace(parsed, fn_name);
            ToolCall tc{};
            const size_t idx = tool_calls_.size();
            tc.id = "call_" + std::to_string(call_group_id_) + "_" + std::to_string(idx);
            tc.type = "function";
            tc.name = std::move(fn_name);
            tc.arguments = json::dump(parsed, /*spaced=*/false);
            tool_calls_.push_back(std::move(tc));
            return !emit || emit(ChatStreamEvent{.tool_call = &tool_calls_.back(),
                                                 .tool_call_index = idx});
        }

        if (!closed_by_tag) {
            unclosed_tool_ = true;
        }
        ++tool_parse_fail_;
        return emit_content(raw_buf, emit);
    }

    bool handle_tag(GptOssTag tag, const EventFn& emit) {
        switch (tag) {
            case GptOssTag::Start: {
                if (state_ == State::InBody && body_mode_ == BodyMode::ToolCall) {
                    if (!finalize_tool_call(/*closed_by_tag=*/true, emit)) return false;
                }
                reset_for_next_header(/*saw_start_token=*/true);
                return true;
            }
            case GptOssTag::Channel: {
                if (state_ == State::InBody && body_mode_ == BodyMode::ToolCall) {
                    if (!finalize_tool_call(/*closed_by_tag=*/true, emit)) return false;
                    pre_channel_buf_.clear();
                } else if (state_ == State::InBody) {
                    pre_channel_buf_.clear();
                }
                channel_buf_.clear();
                constrain_buf_.clear();
                state_ = State::InChannelHeader;
                return true;
            }
            case GptOssTag::Constrain: {
                if (state_ == State::InChannelHeader) {
                    constrain_buf_.clear();
                    state_ = State::InConstrain;
                }
                return true;
            }
            case GptOssTag::Message: {
                if (state_ == State::InChannelHeader || state_ == State::InConstrain) {
                    enter_body_from_header();
                } else if (state_ == State::ExpectPreChannel) {
                    // Message token arrived without an explicit channel; emit as content.
                    pre_channel_buf_.clear();
                    channel_buf_.clear();
                    constrain_buf_.clear();
                    state_ = State::InBody;
                    body_mode_ = BodyMode::Content;
                }
                return true;
            }
            case GptOssTag::Call:
            case GptOssTag::End:
            case GptOssTag::Return:
            case GptOssTag::EndOfText: {
                if (state_ == State::InBody && body_mode_ == BodyMode::ToolCall) {
                    if (!finalize_tool_call(/*closed_by_tag=*/true, emit)) return false;
                }
                reset_for_next_header(/*saw_start_token=*/false);
                return true;
            }
        }
        return true;
    }

    bool feed_plain_segment(std::string_view text, const EventFn& emit) {
        if (text.empty()) return true;

        if (state_ == State::ExpectPreChannel) {
            pre_channel_buf_.append(text);
            if (!could_be_pre_channel_header(pre_channel_buf_)) {
                std::string pending = std::move(pre_channel_buf_);
                pre_channel_buf_.clear();
                state_ = State::InBody;
                body_mode_ = BodyMode::FallbackContent;
                return emit_content(pending, emit);
            }
            return true;
        }

        if (state_ == State::InChannelHeader) {
            channel_buf_.append(text);
            if (channel_buf_.find('\n') != std::string::npos || channel_buf_.size() > 256) {
                std::string pending = std::move(channel_buf_);
                channel_buf_.clear();
                pre_channel_buf_.clear();
                state_ = State::InBody;
                body_mode_ = BodyMode::FallbackContent;
                return emit_content(pending, emit);
            }
            return true;
        }

        if (state_ == State::InConstrain) {
            constrain_buf_.append(text);
            if (constrain_buf_.find('\n') != std::string::npos || constrain_buf_.size() > 64) {
                std::string pending = std::move(constrain_buf_);
                constrain_buf_.clear();
                state_ = State::InBody;
                body_mode_ = BodyMode::FallbackContent;
                return emit_content(pending, emit);
            }
            return true;
        }

        // State::InBody
        switch (body_mode_) {
            case BodyMode::Reasoning:
                return emit_reasoning(text, emit);
            case BodyMode::ToolCall:
                tool_buf_.append(text);
                return true;
            case BodyMode::Content:
            case BodyMode::FallbackContent:
                return emit_content(text, emit);
        }
        return true;
    }

    // Scan decoded UTF-8 text for literal Harmony structural tags while holding back
    // incomplete tag prefixes so structural tags never leak into visible text.
    bool feed_decoded_text(std::string_view text, bool flush_all, const EventFn& emit) {
        scan_buf_.append(text);
        while (!scan_buf_.empty()) {
            const size_t pos = scan_buf_.find("<|");
            if (pos == std::string::npos) {
                if (!flush_all && scan_buf_.back() == '<') {
                    if (scan_buf_.size() > 1) {
                        const std::string_view safe(scan_buf_.data(), scan_buf_.size() - 1);
                        if (!feed_plain_segment(safe, emit)) {
                            scan_buf_.clear();
                            return false;
                        }
                        scan_buf_.erase(0, scan_buf_.size() - 1);
                    }
                    break;
                }
                std::string pending = std::move(scan_buf_);
                scan_buf_.clear();
                return feed_plain_segment(pending, emit);
            }

            if (pos > 0) {
                const std::string_view prefix(scan_buf_.data(), pos);
                if (!feed_plain_segment(prefix, emit)) {
                    scan_buf_.clear();
                    return false;
                }
                scan_buf_.erase(0, pos);
            }

            // scan_buf_ now starts with "<|". Check for a full Harmony tag match or strict prefix.
            bool matched_full = false;
            bool is_partial_prefix = false;
            for (const auto& entry : kLiteralTags) {
                if (std::string_view(scan_buf_).starts_with(entry.text)) {
                    scan_buf_.erase(0, entry.text.size());
                    if (!handle_tag(entry.tag, emit)) {
                        scan_buf_.clear();
                        return false;
                    }
                    matched_full = true;
                    break;
                }
                if (entry.text.starts_with(scan_buf_)) {
                    is_partial_prefix = true;
                }
            }
            if (matched_full) {
                continue;
            }
            if (is_partial_prefix) {
                if (!flush_all) {
                    break;
                }
                std::string pending = std::move(scan_buf_);
                scan_buf_.clear();
                return feed_plain_segment(pending, emit);
            }

            // "<|" cannot match any Harmony structural tag; consume the two bytes as plain text.
            if (!feed_plain_segment("<|", emit)) {
                scan_buf_.clear();
                return false;
            }
            scan_buf_.erase(0, 2);
        }
        return true;
    }

    std::unique_ptr<IDecodeStream> stream_;
    const std::vector<ToolDefinition>& active_tools_;
    uint64_t call_group_id_ = 0;
    TokenIds ids_;

    State state_ = State::ExpectPreChannel;
    BodyMode body_mode_ = BodyMode::Content;
    bool saw_start_token_in_segment_ = false;
    bool flushed_ = false;
    bool unclosed_tool_ = false;
    size_t tool_parse_fail_ = 0;

    std::string chunk_;
    std::string scan_buf_;
    std::string pre_channel_buf_;
    std::string channel_buf_;
    std::string constrain_buf_;
    std::string current_tool_name_;
    std::string tool_buf_;
    std::string content_;
    std::string reasoning_;
    std::vector<ToolCall> tool_calls_;
};

// -----------------------------------------------------------------------------
// GPT-OSS ChatAdapter (model architecture GptOss, registered as "gpt_oss")
// -----------------------------------------------------------------------------

class GptOssChatAdapter final : public IChatTokenizerAdapter {
public:
    GptOssChatAdapter(ModelSpec spec, BpeTokenizer tok)
        : tok_(std::move(tok)) {
        auto resolve_id = [this](std::string_view token, int64_t fallback) -> int64_t {
            const int64_t id = tok_.added_token_id(token);
            return id >= 0 ? id : fallback;
        };

        endoftext_id_ = resolve_id(kGptOssEndOfTextTok, kGptOssDefaultEndOfTextId);
        return_id_ = resolve_id(kGptOssReturnTok, kGptOssDefaultReturnId);
        constrain_id_ = resolve_id(kGptOssConstrainTok, kGptOssDefaultConstrainId);
        channel_id_ = resolve_id(kGptOssChannelTok, kGptOssDefaultChannelId);
        start_id_ = resolve_id(kGptOssStartTok, kGptOssDefaultStartId);
        end_id_ = resolve_id(kGptOssEndTok, kGptOssDefaultEndId);
        message_id_ = resolve_id(kGptOssMessageTok, kGptOssDefaultMessageId);
        call_id_ = resolve_id(kGptOssCallTok, kGptOssDefaultCallId);

        // Stop tokens: <|return|> (200002), <|endoftext|> (199999), <|call|> (200012),
        // plus any valid in-vocab EOS tokens declared in spec.eos_token_ids.
        // <|end|> (200007) is not a stop token because it separates channels within a turn.
        dedup_push_valid_stop(stop_ids_, return_id_);
        dedup_push_valid_stop(stop_ids_, endoftext_id_);
        dedup_push_valid_stop(stop_ids_, call_id_);
        const size_t vocab_sz = tok_.vocab_size();
        for (int32_t id : spec.eos_token_ids) {
            if (id >= 0 && (vocab_sz == 0 || static_cast<size_t>(id) < vocab_sz)) {
                dedup_push_valid_stop(stop_ids_, static_cast<int64_t>(id));
            }
        }
    }

    [[nodiscard]] std::string_view adapter_name() const noexcept override {
        return "gpt_oss";
    }

    [[nodiscard]] ModelArchitecture architecture() const noexcept override {
        return ModelArchitecture::GptOss;
    }

    [[nodiscard]] bool is_loaded() const noexcept override {
        return tok_.is_loaded();
    }

    [[nodiscard]] size_t vocab_size() const noexcept override {
        return tok_.vocab_size();
    }

    [[nodiscard]] size_t num_merges() const noexcept override {
        return tok_.num_merges();
    }

    [[nodiscard]] std::vector<int32_t> stop_token_ids() const override {
        return stop_ids_;
    }

    [[nodiscard]] bool is_eos_token(int64_t id) const noexcept override {
        for (int32_t s : stop_ids_) {
            if (static_cast<int64_t>(s) == id) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] int64_t added_token_id(std::string_view token) const noexcept override {
        return tok_.added_token_id(token);
    }

    void encode_into(std::string_view text,
                     std::vector<int64_t>& out,
                     bool parse_special) const override {
        tok_.encode_into(text, out, parse_special);
    }

    void decode_into(std::span<const int64_t> ids,
                     std::string& out,
                     bool skip_special) const override {
        tok_.decode_into(ids, out, skip_special);
    }

    [[nodiscard]] std::unique_ptr<IDecodeStream> make_decode_stream(
        bool skip_special) const override {
        return std::make_unique<BpeDecodeStream>(tok_, skip_special);
    }

    [[nodiscard]] std::string_view resolve_reasoning_effort(
        const ChatCompletionRequest& req) const noexcept override {
        return resolve_gptoss_reasoning_effort(req.reasoning_effort, req.enable_thinking);
    }

    [[nodiscard]] std::unique_ptr<IChatStreamParser> make_chat_stream_parser(
        const std::vector<ToolDefinition>& active_tools,
        std::string_view /*effective_effort*/,
        uint64_t call_group_id) const override {
        GptOssHarmonyStreamParser::TokenIds ids{
            .start = start_id_,
            .channel = channel_id_,
            .message = message_id_,
            .end = end_id_,
            .constrain = constrain_id_,
            .call = call_id_,
            .return_tok = return_id_,
            .endoftext = endoftext_id_,
        };
        return std::make_unique<GptOssHarmonyStreamParser>(
            make_decode_stream(/*skip_special=*/true),
            active_tools,
            call_group_id,
            ids);
    }

    void encode_cli_prompt(std::string_view system_prompt,
                           bool has_system,
                           std::string_view user_prompt,
                           std::vector<int64_t>& out) const override {
        out.clear();
        if (!has_system) {
            tok_.encode_into(user_prompt, out, /*parse_special=*/true);
            return;
        }
        ChatCompletionRequest req{};
        if (!system_prompt.empty()) {
            req.messages.push_back(
                ChatMessage{.role = "system", .content = std::string(system_prompt)});
        }
        req.messages.push_back(
            ChatMessage{.role = "user", .content = std::string(user_prompt)});
        std::vector<int32_t> ids;
        encode_chat_request(req, ids, tok_.vocab_size());
        out.reserve(ids.size());
        for (int32_t id : ids) {
            out.push_back(static_cast<int64_t>(id));
        }
    }

    void encode_chat_request(const ChatCompletionRequest& req,
                             std::vector<int32_t>& out_ids,
                             size_t max_vocab) const override {
        out_ids.clear();
        const size_t tok_vocab = tok_.vocab_size();
        const size_t vocab_limit = (max_vocab > 0) ? max_vocab : tok_vocab;
        out_ids.reserve(256 + req.messages.size() * 96);

        auto resolve_tag_id = [&](GptOssTag tag) noexcept -> int64_t {
            switch (tag) {
                case GptOssTag::Start: return start_id_;
                case GptOssTag::Channel: return channel_id_;
                case GptOssTag::Message: return message_id_;
                case GptOssTag::End: return end_id_;
                case GptOssTag::Constrain: return constrain_id_;
                case GptOssTag::Call: return call_id_;
                case GptOssTag::Return: return return_id_;
                case GptOssTag::EndOfText: return endoftext_id_;
            }
            return -1;
        };

        // Structural Harmony tags become special token IDs directly; untrusted text
        // bodies are always tokenized with parse_special=false to prevent tag injection.
        auto emit_tag = [&](GptOssTag tag) {
            const int64_t id = resolve_tag_id(tag);
            if (id >= 0 && static_cast<uint64_t>(id) < static_cast<uint64_t>(vocab_limit)) {
                out_ids.push_back(static_cast<int32_t>(id));
            }
        };

        auto emit_plain_text = [&](std::string_view text) {
            if (text.empty()) return;
            const size_t start_idx = out_ids.size();
            tok_.encode_into(text, out_ids, /*add_special=*/false);
            clamp_encoded_tail(out_ids, start_idx, vocab_limit, tok_vocab);
        };

        std::vector<ToolDefinition> scratch_tools;
        const std::span<const ToolDefinition> active_tools =
            resolve_active_tools_for_req(req, scratch_tools);

        GptOssTemplateOptions opts{};
        visit_gptoss_chat_template(req, active_tools, opts, emit_tag, emit_plain_text);

        if (out_ids.empty() && start_id_ >= 0 &&
            static_cast<uint64_t>(start_id_) < static_cast<uint64_t>(vocab_limit)) {
            out_ids.push_back(static_cast<int32_t>(start_id_));
        }
    }

private:
    BpeTokenizer tok_;
    int64_t endoftext_id_ = kGptOssDefaultEndOfTextId;
    int64_t return_id_ = kGptOssDefaultReturnId;
    int64_t constrain_id_ = kGptOssDefaultConstrainId;
    int64_t channel_id_ = kGptOssDefaultChannelId;
    int64_t start_id_ = kGptOssDefaultStartId;
    int64_t end_id_ = kGptOssDefaultEndId;
    int64_t message_id_ = kGptOssDefaultMessageId;
    int64_t call_id_ = kGptOssDefaultCallId;
    std::vector<int32_t> stop_ids_;
};

class GenericBpeChatAdapter final : public IChatTokenizerAdapter {
public:
    GenericBpeChatAdapter(ModelSpec spec, BpeTokenizer tok)
        : spec_(std::move(spec)), tok_(std::move(tok)) {
        for (int32_t id : spec_.eos_token_ids) {
            dedup_push_valid_stop(stop_ids_, static_cast<int64_t>(id));
        }
        dedup_push_valid_stop(stop_ids_, tok_.eos_token_id());

        if (tok_.added_token_id("<|im_start|>") >= 0) {
            delimiter_style_ = DelimiterStyle::ChatML;
        } else if (tok_.added_token_id("<|start|>") >= 0 &&
                   tok_.added_token_id("<|message|>") >= 0 &&
                   tok_.added_token_id("<|eot|>") >= 0) {
            delimiter_style_ = DelimiterStyle::Harmony;
            has_begin_of_text_ = (tok_.added_token_id("<|begin_of_text|>") >= 0);
        } else {
            delimiter_style_ = DelimiterStyle::Plain;
        }
    }

    [[nodiscard]] std::string_view adapter_name() const noexcept override {
        return tok_.pretokenizer_kind() == PretokenizerKind::O200k ? "o200k-bpe" : "generic-bpe";
    }

    [[nodiscard]] ModelArchitecture architecture() const noexcept override {
        return spec_.arch;
    }

    [[nodiscard]] bool is_loaded() const noexcept override {
        return tok_.is_loaded();
    }

    [[nodiscard]] size_t vocab_size() const noexcept override {
        return tok_.vocab_size();
    }

    [[nodiscard]] size_t num_merges() const noexcept override {
        return tok_.num_merges();
    }

    [[nodiscard]] std::vector<int32_t> stop_token_ids() const override {
        return stop_ids_;
    }

    [[nodiscard]] bool is_eos_token(int64_t id) const noexcept override {
        if (tok_.is_eos_token(id)) {
            return true;
        }
        for (int32_t s : stop_ids_) {
            if (static_cast<int64_t>(s) == id) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] int64_t added_token_id(std::string_view token) const noexcept override {
        return tok_.added_token_id(token);
    }

    void encode_into(std::string_view text,
                     std::vector<int64_t>& out,
                     bool parse_special) const override {
        tok_.encode_into(text, out, parse_special);
    }

    void decode_into(std::span<const int64_t> ids,
                     std::string& out,
                     bool skip_special) const override {
        tok_.decode_into(ids, out, skip_special);
    }

    [[nodiscard]] std::unique_ptr<IDecodeStream> make_decode_stream(
        bool skip_special) const override {
        return std::make_unique<BpeDecodeStream>(tok_, skip_special);
    }

    void encode_cli_prompt(std::string_view system_prompt,
                           bool has_system,
                           std::string_view user_prompt,
                           std::vector<int64_t>& out) const override {
        out.clear();
        if (!has_system) {
            tok_.encode_into(user_prompt, out, /*parse_special=*/true);
            return;
        }
        if (delimiter_style_ == DelimiterStyle::ChatML) {
            tok_.encode_into("<|im_start|>system\n", out, /*parse_special=*/true);
            tok_.encode_into(system_prompt, out, /*parse_special=*/false);
            tok_.encode_into("<|im_end|>\n<|im_start|>user\n", out, /*parse_special=*/true);
            tok_.encode_into(user_prompt, out, /*parse_special=*/false);
            tok_.encode_into("<|im_end|>\n<|im_start|>assistant\n", out, /*parse_special=*/true);
        } else if (delimiter_style_ == DelimiterStyle::Harmony) {
            if (has_begin_of_text_) {
                tok_.encode_into("<|begin_of_text|>", out, /*parse_special=*/true);
            }
            tok_.encode_into("<|start|>system<|message|>", out, /*parse_special=*/true);
            tok_.encode_into(system_prompt, out, /*parse_special=*/false);
            tok_.encode_into("<|eot|><|start|>user<|message|>", out, /*parse_special=*/true);
            tok_.encode_into(user_prompt, out, /*parse_special=*/false);
            tok_.encode_into("<|eot|><|start|>assistant<|message|>", out, /*parse_special=*/true);
        } else {
            tok_.encode_into("System: ", out, /*parse_special=*/false);
            tok_.encode_into(system_prompt, out, /*parse_special=*/false);
            tok_.encode_into("\n\nUser: ", out, /*parse_special=*/false);
            tok_.encode_into(user_prompt, out, /*parse_special=*/false);
            tok_.encode_into("\n\nAssistant:", out, /*parse_special=*/false);
        }
    }

    void encode_chat_request(const ChatCompletionRequest& req,
                             std::vector<int32_t>& out_ids,
                             size_t max_vocab) const override {
        out_ids.clear();

        const size_t tok_vocab = tok_.vocab_size();
        const size_t vocab_limit = (max_vocab > 0) ? max_vocab : tok_vocab;
        out_ids.reserve(128 + req.messages.size() * 64);

        auto append_seg = [&](std::string_view text, bool parse_special) {
            if (text.empty()) return;
            const size_t start_idx = out_ids.size();
            tok_.encode_into(text, out_ids, parse_special);
            clamp_encoded_tail(out_ids, start_idx, vocab_limit, tok_vocab);
        };

        auto normalized_role = [](std::string_view raw) -> std::string_view {
            if (raw.empty()) return "user";
            if (raw == "developer") return "system";
            return raw;
        };

        if (delimiter_style_ == DelimiterStyle::ChatML) {
            for (const auto& m : req.messages) {
                const std::string_view role = normalized_role(m.role);
                append_seg("<|im_start|>", /*parse_special=*/true);
                append_seg(role, /*parse_special=*/false);
                append_seg("\n", /*parse_special=*/true);
                append_seg(m.content, /*parse_special=*/false);
                append_seg("<|im_end|>\n", /*parse_special=*/true);
            }
            append_seg("<|im_start|>assistant\n", /*parse_special=*/true);
        } else if (delimiter_style_ == DelimiterStyle::Harmony) {
            if (has_begin_of_text_) {
                append_seg("<|begin_of_text|>", /*parse_special=*/true);
            }
            for (const auto& m : req.messages) {
                const std::string_view role = normalized_role(m.role);
                append_seg("<|start|>", /*parse_special=*/true);
                append_seg(role, /*parse_special=*/false);
                append_seg("<|message|>", /*parse_special=*/true);
                append_seg(m.content, /*parse_special=*/false);
                append_seg("<|eot|>", /*parse_special=*/true);
            }
            append_seg("<|start|>assistant<|message|>", /*parse_special=*/true);
        } else {
            for (const auto& m : req.messages) {
                const std::string_view role = normalized_role(m.role);
                if (role == "system") {
                    append_seg("System: ", /*parse_special=*/false);
                } else if (role == "assistant") {
                    append_seg("Assistant: ", /*parse_special=*/false);
                } else if (role == "tool") {
                    append_seg("Tool: ", /*parse_special=*/false);
                } else {
                    append_seg("User: ", /*parse_special=*/false);
                }
                append_seg(m.content, /*parse_special=*/false);
                append_seg("\n\n", /*parse_special=*/false);
            }
            append_seg("Assistant:", /*parse_special=*/false);
        }

        if (out_ids.empty()) {
            out_ids.push_back(1);
        }
    }

private:
    enum class DelimiterStyle : uint8_t {
        ChatML = 0,
        Harmony = 1,
        Plain = 2,
    };

    ModelSpec spec_;
    BpeTokenizer tok_;
    std::vector<int32_t> stop_ids_;
    DelimiterStyle delimiter_style_ = DelimiterStyle::Plain;
    bool has_begin_of_text_ = false;
};

std::unique_ptr<IChatTokenizerAdapter> make_qwen4_adapter(
    const ModelSpec& /*spec*/,
    const std::filesystem::path& model_dir,
    std::string* error) {
    BpeTokenizer tok;
    if (!load_bpe_tokenizer_checked(model_dir, tok, error)) {
        return nullptr;
    }
    return std::make_unique<Qwen4ChatAdapter>(std::move(tok));
}

std::unique_ptr<IChatTokenizerAdapter> make_muse_glimmer_adapter(
    const ModelSpec& spec,
    const std::filesystem::path& model_dir,
    std::string* error) {
    BpeTokenizer tok;
    if (!load_bpe_tokenizer_checked(model_dir, tok, error)) {
        return nullptr;
    }
    return std::make_unique<MuseGlimmerChatAdapter>(spec, std::move(tok));
}

std::unique_ptr<IChatTokenizerAdapter> make_hy41_adapter(
    const ModelSpec& spec,
    const std::filesystem::path& model_dir,
    std::string* error) {
    BpeTokenizer tok;
    if (!load_bpe_tokenizer_checked(model_dir, tok, error)) {
        return nullptr;
    }
    return std::make_unique<Hy41ChatAdapter>(spec, std::move(tok));
}

std::unique_ptr<IChatTokenizerAdapter> make_gptoss_adapter(
    const ModelSpec& spec,
    const std::filesystem::path& model_dir,
    std::string* error) {
    BpeTokenizer tok;
    if (!load_bpe_tokenizer_checked(model_dir, tok, error)) {
        return nullptr;
    }
    return std::make_unique<GptOssChatAdapter>(spec, std::move(tok));
}

std::unique_ptr<IChatTokenizerAdapter> make_generic_bpe_adapter(
    const ModelSpec& spec,
    const std::filesystem::path& model_dir,
    std::string* error) {
    BpeTokenizer tok;
    if (!load_bpe_tokenizer_checked(model_dir, tok, error)) {
        return nullptr;
    }
    return std::make_unique<GenericBpeChatAdapter>(spec, std::move(tok));
}

}  // namespace

std::string muse_glimmer_esc(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    size_t pos = 0;
    while (pos < value.size()) {
        const size_t lt = value.find('<', pos);
        if (lt == std::string_view::npos) {
            out.append(value.data() + pos, value.size() - pos);
            break;
        }
        if (lt > pos) {
            out.append(value.data() + pos, lt - pos);
        }
        const std::string_view rem = value.substr(lt);
        if (rem.starts_with("<|")) {
            out.append("< |", 3);
            pos = lt + 2;
        } else if (rem.starts_with("<image>")) {
            out.append("< image>", 8);
            pos = lt + 7;
        } else if (rem.starts_with("<video>")) {
            out.append("< video>", 8);
            pos = lt + 7;
        } else {
            out.push_back('<');
            pos = lt + 1;
        }
    }
    return out;
}

std::string muse_glimmer_esc_header(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    const char* data = value.data();
    const size_t n = value.size();
    size_t run_start = 0;
    size_t i = 0;
    while (i < n) {
        const char c = data[i];
        if (c == '\r' || c == '\n') {
            if (i > run_start) out.append(data + run_start, i - run_start);
            out.push_back(' ');
            ++i;
            run_start = i;
            continue;
        }
        if (c == '<') {
            const std::string_view rem(data + i, n - i);
            if (rem.starts_with("<|")) {
                if (i > run_start) out.append(data + run_start, i - run_start);
                out.append("< |", 3);
                i += 2;
                run_start = i;
                continue;
            }
            if (rem.starts_with("<image>")) {
                if (i > run_start) out.append(data + run_start, i - run_start);
                out.append("< image>", 8);
                i += 7;
                run_start = i;
                continue;
            }
            if (rem.starts_with("<video>")) {
                if (i > run_start) out.append(data + run_start, i - run_start);
                out.append("< video>", 8);
                i += 7;
                run_start = i;
                continue;
            }
        }
        ++i;
    }
    if (run_start < n) {
        out.append(data + run_start, n - run_start);
    }
    return out;
}

std::string muse_glimmer_esc_attr(std::string_view value) {
    std::string out;
    out.reserve(value.size() + 8);
    const char* data = value.data();
    const size_t n = value.size();
    size_t run_start = 0;
    size_t i = 0;
    while (i < n) {
        const char c = data[i];
        if (c == '<') {
            if (i > run_start) out.append(data + run_start, i - run_start);
            const std::string_view rem(data + i, n - i);
            if (rem.starts_with("<|")) {
                out.append("&lt; |", 6);
                i += 2;
            } else if (rem.starts_with("<image>")) {
                out.append("&lt; image&gt;", 14);
                i += 7;
            } else if (rem.starts_with("<video>")) {
                out.append("&lt; video&gt;", 14);
                i += 7;
            } else {
                out.append("&lt;", 4);
                ++i;
            }
            run_start = i;
            continue;
        }
        if (c == '\r' || c == '\n' || c == '&' || c == '"' || c == '\'' || c == '>') {
            if (i > run_start) out.append(data + run_start, i - run_start);
            switch (c) {
                case '\r':
                case '\n': out.push_back(' '); break;
                case '&': out.append("&amp;", 5); break;
                case '"': out.append("&quot;", 6); break;
                case '\'': out.append("&#39;", 5); break;
                case '>': out.append("&gt;", 4); break;
                default: break;
            }
            ++i;
            run_start = i;
            continue;
        }
        ++i;
    }
    if (run_start < n) {
        out.append(data + run_start, n - run_start);
    }
    return out;
}

std::string_view resolve_muse_glimmer_reasoning_effort(
    std::string_view reasoning_effort,
    bool enable_thinking) noexcept {
    if (is_valid_muse_effort(reasoning_effort)) {
        return reasoning_effort;
    }
    if (!enable_thinking) {
        return "low";
    }
    return "xhigh";
}

int muse_glimmer_reasoning_strength(std::string_view effort) noexcept {
    if (effort == "low") return 8;
    if (effort == "medium") return 32;
    if (effort == "high") return 256;
    return 512;
}

std::string render_muse_glimmer_chat_prompt(
    const ChatCompletionRequest& req,
    const MuseGlimmerTemplateOptions& opts) {
    std::vector<ToolDefinition> scratch_tools;
    const std::span<const ToolDefinition> active_tools =
        resolve_active_tools_for_req(req, scratch_tools);
    const std::string_view effort =
        resolve_muse_glimmer_reasoning_effort(req.reasoning_effort, req.enable_thinking);
    const int strength = muse_glimmer_reasoning_strength(effort);
    const std::string_view deferred_mode =
        opts.deferred_render_mode.empty() ? std::string_view("tool_name_and_description")
                                          : std::string_view(opts.deferred_render_mode);

    std::string instructions;
    size_t rest_start = 0;
    if (!req.messages.empty() &&
        (req.messages[0].role == "system" || req.messages[0].role == "developer")) {
        instructions = muse_glimmer_escape_instructions(req.messages[0].content);
        rest_start = 1;
    }

    std::vector<std::string> sys_parts;
    sys_parts.reserve(7);
    sys_parts.emplace_back(kMgSystemIdentity);
    sys_parts.push_back("Knowledge cutoff: " +
                        (opts.cutoff_date.empty() ? std::string("2026-02-28") : opts.cutoff_date) +
                        ".");
    if (!opts.omit_current_date) {
        const std::string cdate =
            opts.current_date.empty() ? format_today_utc_or_local() : opts.current_date;
        if (!cdate.empty()) {
            sys_parts.push_back("Current date: " + cdate + ".");
        }
    }
    if (!instructions.empty()) {
        sys_parts.push_back(instructions);
    }
    if (!active_tools.empty()) {
        std::string meta;
        std::string fns;
        sys_parts.push_back(std::string(trim_ascii_ws(
            mg_render_tool_defs_body(active_tools, deferred_mode, meta, fns))));
    }
    if (!find_ascii_icase(instructions, "reasoning strength:")) {
        sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
    }
    sys_parts.push_back(std::string(trim_ascii_ws(mg_render_valid_recipients(active_tools))));

    std::string out;
    out.reserve(1024 + req.messages.size() * 256);
    out.append("<|begin_of_text|><|start|>system<|message|>");
    for (size_t i = 0; i < sys_parts.size(); ++i) {
        if (i > 0) out.append("\n\n");
        out.append(sys_parts[i]);
    }
    out.append("<|eot|>");

    const size_t n = req.messages.size();
    for (size_t i = rest_start; i < n; ++i) {
        const ChatMessage& m = req.messages[i];
        const bool is_last = (i + 1 == n);
        const std::string_view end_token =
            (!is_last && req.messages[i + 1].role == m.role) ? std::string_view("<|eom|>")
                                                             : std::string_view("<|eot|>");

        if (m.role == "system" || m.role == "developer") {
            out.append("<|start|>");
            out.append(m.role);
            out.append("<|message|>");
            out.append(muse_glimmer_esc(m.content));
            out.append("<|eot|>");
        } else if (m.role == "user") {
            out.append("<|start|>user<|message|>");
            out.append(muse_glimmer_esc(m.content));
            out.append("<|eot|>");
        } else if (m.role == "tool") {
            const std::string tname = mg_resolve_tool_msg_name(req.messages, m);
            out.append("<|start|>tool ");
            out.append(muse_glimmer_esc_header(tname));
            out.append("<|message|><tool_output name=\"");
            out.append(muse_glimmer_esc_attr(tname));
            out.append("\">\n");
            out.append(muse_glimmer_esc(m.content));
            out.append("\n</tool_output><|eot|>");
        } else if (m.role == "assistant") {
            if (!m.reasoning_content.empty()) {
                out.append("<|start|>assistant to=self<|message|>");
                out.append(muse_glimmer_esc(m.reasoning_content));
                out.append("<|eom|>");
            }
            const std::string body = muse_glimmer_esc(m.content);
            if (!m.tool_calls.empty()) {
                if (!body.empty()) {
                    out.append("<|start|>assistant to=commentary<|message|>");
                    out.append(body);
                    out.append("<|eom|>");
                }
                for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                    const ToolCall& tc = m.tool_calls[ti];
                    const bool last_tc = (ti + 1 == m.tool_calls.size());
                    out.append("<|start|>assistant to=");
                    out.append(muse_glimmer_esc_header(tc.name));
                    out.append("<|message|>");
                    out.append(mg_render_atem(tc));
                    out.append(last_tc ? end_token : std::string_view("<|eom|>"));
                }
            } else if (!body.empty() || m.reasoning_content.empty()) {
                out.append("<|start|>assistant to=user<|message|>");
                out.append(body);
                out.append("<|eot|>");
            }
        }
    }

    if (opts.add_generation_prompt) {
        out.append("<|start|>assistant");
    }
    return out;
}

bool parse_atem_function_calls(std::string_view text,
                               const std::vector<ToolDefinition>& tools,
                               std::vector<ToolCall>& out) {
    out.clear();

    // If wrapped in <atem:function_calls>...</atem:function_calls>, scan each block;
    // otherwise scan `text` directly for <atem:invoke> elements.
    std::vector<std::string_view> blocks;
    size_t search_pos = 0;
    while (search_pos < text.size()) {
        const size_t open_pos = text.find(kMgAtemOpen, search_pos);
        if (open_pos == std::string_view::npos) break;
        const size_t inner_start = open_pos + kMgAtemOpen.size();
        const size_t close_pos = text.find(kMgAtemClose, inner_start);
        if (close_pos == std::string_view::npos) {
            return false;
        }
        blocks.push_back(text.substr(inner_start, close_pos - inner_start));
        search_pos = close_pos + kMgAtemClose.size();
    }
    if (blocks.empty()) {
        // Avoid accidentally treating an unclosed <atem:function_calls> wrapper as valid.
        if (text.find(kMgAtemOpen) != std::string_view::npos) {
            return false;
        }
        blocks.push_back(text);
    }

    auto extract_name_attr = [](std::string_view tag_attrs, std::string& name_out) -> bool {
        size_t pos = 0;
        while (pos < tag_attrs.size()) {
            while (pos < tag_attrs.size() &&
                   std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) {
                ++pos;
            }
            if (pos >= tag_attrs.size()) break;
            const size_t key_start = pos;
            while (pos < tag_attrs.size() && tag_attrs[pos] != '=' &&
                   !std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) {
                ++pos;
            }
            const std::string_view key = tag_attrs.substr(key_start, pos - key_start);
            while (pos < tag_attrs.size() &&
                   std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) {
                ++pos;
            }
            if (pos >= tag_attrs.size() || tag_attrs[pos] != '=') return false;
            ++pos;
            while (pos < tag_attrs.size() &&
                   std::isspace(static_cast<unsigned char>(tag_attrs[pos]))) {
                ++pos;
            }
            if (pos >= tag_attrs.size()) return false;
            const char quote = tag_attrs[pos];
            if (quote != '"' && quote != '\'') return false;
            ++pos;
            const size_t val_end = tag_attrs.find(quote, pos);
            if (val_end == std::string_view::npos) return false;
            if (key == "name") {
                name_out = unescape_xml_attr(tag_attrs.substr(pos, val_end - pos));
                return !name_out.empty();
            }
            pos = val_end + 1;
        }
        return false;
    };

    static constexpr std::string_view kInvokeOpen = "<atem:invoke";
    static constexpr std::string_view kInvokeClose = "</atem:invoke>";
    static constexpr std::string_view kParamOpen = "<atem:parameter";
    static constexpr std::string_view kParamClose = "</atem:parameter>";

    for (std::string_view block : blocks) {
        size_t pos = 0;
        while (pos < block.size()) {
            const size_t inv_open = block.find(kInvokeOpen, pos);
            if (inv_open == std::string_view::npos) break;
            const size_t after_tag = inv_open + kInvokeOpen.size();
            if (after_tag >= block.size() ||
                !std::isspace(static_cast<unsigned char>(block[after_tag]))) {
                pos = after_tag;
                continue;
            }
            const size_t inv_gt = block.find('>', after_tag);
            if (inv_gt == std::string_view::npos) return false;
            std::string fn_name;
            if (!extract_name_attr(block.substr(after_tag, inv_gt - after_tag), fn_name)) {
                return false;
            }
            const size_t inv_body_start = inv_gt + 1;
            const size_t inv_close = block.find(kInvokeClose, inv_body_start);
            if (inv_close == std::string_view::npos) return false;
            const std::string_view inv_body =
                block.substr(inv_body_start, inv_close - inv_body_start);

            const std::unordered_map<std::string, std::string>* param_types = nullptr;
            for (const auto& t : tools) {
                if (t.name == fn_name) {
                    param_types = &t.param_types;
                    break;
                }
            }

            json::Value::Object args_obj;
            size_t ppos = 0;
            while (ppos < inv_body.size()) {
                const size_t p_open = inv_body.find(kParamOpen, ppos);
                if (p_open == std::string_view::npos) break;
                const size_t p_after_tag = p_open + kParamOpen.size();
                if (p_after_tag >= inv_body.size() ||
                    !std::isspace(static_cast<unsigned char>(inv_body[p_after_tag]))) {
                    ppos = p_after_tag;
                    continue;
                }
                const size_t p_gt = inv_body.find('>', p_after_tag);
                if (p_gt == std::string_view::npos) return false;
                std::string p_name;
                if (!extract_name_attr(
                        inv_body.substr(p_after_tag, p_gt - p_after_tag), p_name)) {
                    return false;
                }
                const size_t p_val_start = p_gt + 1;
                const size_t p_close = inv_body.find(kParamClose, p_val_start);
                if (p_close == std::string_view::npos) return false;
                // Do NOT strip whitespace from parameter values (chat_template.jinja contract).
                const std::string_view raw_val =
                    inv_body.substr(p_val_start, p_close - p_val_start);

                std::string_view kind;
                if (param_types != nullptr) {
                    if (auto it = param_types->find(p_name); it != param_types->end()) {
                        kind = it->second;
                    }
                }
                json::Value::upsert(args_obj, std::move(p_name), mg_coerce_param_value(raw_val, kind));
                ppos = p_close + kParamClose.size();
            }

            ToolCall tc{};
            tc.type = "function";
            tc.name = std::move(fn_name);
            tc.arguments = json::dump(json::Value(std::move(args_obj)), /*spaced=*/false);
            out.push_back(std::move(tc));
            pos = inv_close + kInvokeClose.size();
        }
    }

    return !out.empty();
}

std::string_view resolve_hy41_reasoning_effort(
    std::string_view reasoning_effort,
    bool enable_thinking) noexcept {
    if (!enable_thinking) {
        return "no_think";
    }
    if (reasoning_effort == "no_think" || reasoning_effort == "off" ||
        reasoning_effort == "none") {
        return "no_think";
    }
    return "high";
}

std::string render_hy41_chat_prompt(
    const ChatCompletionRequest& req,
    std::span<const size_t> image_token_counts,
    const Hy41TemplateOptions& opts) {
    std::vector<ToolDefinition> scratch_tools;
    const std::span<const ToolDefinition> active_tools =
        resolve_active_tools_for_req(req, scratch_tools);

    std::string out;
    out.reserve(512 + req.messages.size() * 128);
    visit_hy41_chat_template(
        req,
        active_tools,
        image_token_counts,
        opts,
        [&](Hy41Tag tag, size_t repeat) {
            const std::string_view tok = hy41_tag_text(tag);
            for (size_t i = 0; i < repeat; ++i) {
                out.append(tok);
            }
        },
        [&](std::string_view text) { out.append(text); });
    return out;
}

bool parse_hy41_tool_calls(std::string_view text,
                           const std::vector<ToolDefinition>& tools,
                           std::vector<ToolCall>& out) {
    out.clear();

    std::vector<std::string_view> blocks;
    size_t search_pos = 0;
    while (search_pos < text.size()) {
        const size_t open_pos = text.find(kHy41ToolCallsBeginTok, search_pos);
        if (open_pos == std::string_view::npos) break;
        const size_t inner_start = open_pos + kHy41ToolCallsBeginTok.size();
        const size_t close_pos = text.find(kHy41ToolCallsEndTok, inner_start);
        if (close_pos == std::string_view::npos) {
            return false;
        }
        blocks.push_back(text.substr(inner_start, close_pos - inner_start));
        search_pos = close_pos + kHy41ToolCallsEndTok.size();
    }
    if (blocks.empty()) {
        if (text.find(kHy41ToolCallsBeginTok) != std::string_view::npos) {
            return false;
        }
        blocks.push_back(text);
    }

    auto skip_ws = [](std::string_view s, size_t& pos) {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
            ++pos;
        }
    };

    for (std::string_view block : blocks) {
        size_t pos = 0;
        while (pos < block.size()) {
            skip_ws(block, pos);
            if (pos >= block.size()) break;
            if (!block.substr(pos).starts_with(kHy41ToolCallBeginTok)) {
                out.clear();
                return false;
            }
            const size_t body_start = pos + kHy41ToolCallBeginTok.size();
            const size_t call_close = block.find(kHy41ToolCallEndTok, body_start);
            if (call_close == std::string_view::npos) {
                out.clear();
                return false;
            }
            const std::string_view call_body = block.substr(body_start, call_close - body_start);

            const size_t first_key = call_body.find(kHy41ArgKeyBeginTok);
            const std::string_view raw_name = trim_ascii_ws(
                first_key == std::string_view::npos ? call_body : call_body.substr(0, first_key));
            if (raw_name.empty() || raw_name.find('<') != std::string_view::npos ||
                raw_name.find('\n') != std::string_view::npos) {
                out.clear();
                return false;
            }

            const std::unordered_map<std::string, std::string>* param_types = nullptr;
            for (const auto& t : tools) {
                if (t.name == raw_name) {
                    param_types = &t.param_types;
                    break;
                }
            }

            json::Value::Object args_obj;
            if (first_key != std::string_view::npos) {
                size_t apos = first_key;
                while (apos < call_body.size()) {
                    skip_ws(call_body, apos);
                    if (apos >= call_body.size()) break;
                    if (!call_body.substr(apos).starts_with(kHy41ArgKeyBeginTok)) {
                        out.clear();
                        return false;
                    }
                    const size_t k_start = apos + kHy41ArgKeyBeginTok.size();
                    const size_t k_end = call_body.find(kHy41ArgKeyEndTok, k_start);
                    if (k_end == std::string_view::npos) {
                        out.clear();
                        return false;
                    }
                    const std::string_view key_sv = call_body.substr(k_start, k_end - k_start);
                    if (key_sv.empty()) {
                        out.clear();
                        return false;
                    }
                    apos = k_end + kHy41ArgKeyEndTok.size();
                    skip_ws(call_body, apos);
                    if (!call_body.substr(apos).starts_with(kHy41ArgValBeginTok)) {
                        out.clear();
                        return false;
                    }
                    const size_t v_start = apos + kHy41ArgValBeginTok.size();
                    const size_t v_end = call_body.find(kHy41ArgValEndTok, v_start);
                    if (v_end == std::string_view::npos) {
                        out.clear();
                        return false;
                    }
                    const std::string_view raw_val = call_body.substr(v_start, v_end - v_start);
                    std::string_view kind;
                    if (param_types != nullptr) {
                        if (auto it = param_types->find(std::string(key_sv));
                            it != param_types->end()) {
                            kind = it->second;
                        }
                    }
                    json::Value::upsert(
                        args_obj, std::string(key_sv), mg_coerce_param_value(raw_val, kind));
                    apos = v_end + kHy41ArgValEndTok.size();
                }
            }

            ToolCall tc{};
            tc.type = "function";
            tc.name = std::string(raw_name);
            tc.arguments = json::dump(json::Value(std::move(args_obj)), /*spaced=*/false);
            out.push_back(std::move(tc));
            pos = call_close + kHy41ToolCallEndTok.size();
        }
    }

    return !out.empty();
}

std::string_view resolve_gptoss_reasoning_effort(
    std::string_view reasoning_effort,
    bool enable_thinking) noexcept {
    if (!enable_thinking) {
        return "low";
    }
    if (reasoning_effort == "low" || reasoning_effort == "medium" ||
        reasoning_effort == "high") {
        return reasoning_effort;
    }
    if (reasoning_effort == "off" || reasoning_effort == "none") {
        return "low";
    }
    return "medium";
}

std::string render_gptoss_chat_prompt(
    const ChatCompletionRequest& req,
    const GptOssTemplateOptions& opts) {
    std::vector<ToolDefinition> scratch_tools;
    const std::span<const ToolDefinition> active_tools =
        resolve_active_tools_for_req(req, scratch_tools);

    std::string out;
    out.reserve(512 + req.messages.size() * 192);
    visit_gptoss_chat_template(
        req,
        active_tools,
        opts,
        [&](GptOssTag tag) { out.append(gptoss_tag_text(tag)); },
        [&](std::string_view text) { out.append(text); });
    return out;
}

std::unique_ptr<IChatStreamParser> IChatTokenizerAdapter::make_chat_stream_parser(
    const std::vector<ToolDefinition>& /*active_tools*/,
    std::string_view /*effective_effort*/,
    uint64_t /*call_group_id*/) const {
    return std::make_unique<PassthroughChatStreamParser>(
        make_decode_stream(/*skip_special=*/true));
}

ChatAdapterRegistry& ChatAdapterRegistry::instance() noexcept {
    static ChatAdapterRegistry reg;
    return reg;
}

ChatAdapterRegistry::ChatAdapterRegistry() {
    adapters_.emplace(
        ModelArchitecture::Qwen4Moe,
        ChatAdapterDescriptor{
            ModelArchitecture::Qwen4Moe,
            "qwen4-bpe",
            &make_qwen4_adapter,
        });
    adapters_.emplace(
        ModelArchitecture::MuseGlimmer,
        ChatAdapterDescriptor{
            ModelArchitecture::MuseGlimmer,
            "muse-glimmer-o200k",
            &make_muse_glimmer_adapter,
        });
    adapters_.emplace(
        ModelArchitecture::Hy41Flash,
        ChatAdapterDescriptor{
            ModelArchitecture::Hy41Flash,
            "hy41-bpe",
            &make_hy41_adapter,
        });
    adapters_.emplace(
        ModelArchitecture::GptOss,
        ChatAdapterDescriptor{
            ModelArchitecture::GptOss,
            "gpt_oss",
            &make_gptoss_adapter,
        });
    adapters_.emplace(
        ModelArchitecture::GenericDense,
        ChatAdapterDescriptor{
            ModelArchitecture::GenericDense,
            "generic-bpe",
            &make_generic_bpe_adapter,
        });
    adapters_.emplace(
        ModelArchitecture::GenericMoe,
        ChatAdapterDescriptor{
            ModelArchitecture::GenericMoe,
            "generic-bpe",
            &make_generic_bpe_adapter,
        });
}

void ChatAdapterRegistry::register_adapter(ChatAdapterDescriptor desc) {
    std::lock_guard<std::mutex> lock(mu_);
    if (desc.name.empty()) {
        desc.name = std::string(model_architecture_name(desc.arch));
    }
    adapters_[desc.arch] = std::move(desc);
}

bool ChatAdapterRegistry::unregister_adapter(ModelArchitecture arch) {
    std::lock_guard<std::mutex> lock(mu_);
    return adapters_.erase(arch) > 0;
}

std::optional<ChatAdapterDescriptor> ChatAdapterRegistry::find(ModelArchitecture arch) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = adapters_.find(arch);
    if (it == adapters_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::vector<std::string> ChatAdapterRegistry::registered_names() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> names;
    names.reserve(adapters_.size());
    for (const auto& [_, desc] : adapters_) {
        names.push_back(desc.name);
    }
    std::sort(names.begin(), names.end());
    return names;
}

std::unique_ptr<IChatTokenizerAdapter> create_chat_adapter(
    const ModelSpec& spec,
    const std::filesystem::path& model_dir,
    std::string* error) {
    try {
        if (auto desc = ChatAdapterRegistry::instance().find(spec.arch);
            desc.has_value() && desc->create) {
            return desc->create(spec, model_dir, error);
        }
        return make_generic_bpe_adapter(spec, model_dir, error);
    } catch (const std::exception& ex) {
        if (error != nullptr) {
            *error = ex.what();
        }
        return nullptr;
    }
}

}  // namespace q4::engine
