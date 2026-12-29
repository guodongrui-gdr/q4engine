#include "engine/core/http_codec.hpp"
#include "engine/core/image_decode.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>

namespace q4::engine {

namespace http_detail {

namespace {

constexpr unsigned char ascii_tolower_u8(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

constexpr std::array<uint8_t, 256> make_tchar_table() noexcept {
    std::array<uint8_t, 256> t{};
    for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = 1;
    for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = 1;
    for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = 1;
    const char* specials = "!#$%&'*+-.^_`|~";
    for (const char* p = specials; *p != '\0'; ++p) {
        t[static_cast<uint8_t>(*p)] = 1;
    }
    return t;
}

constexpr std::array<uint8_t, 256> kTcharTable = make_tchar_table();

constexpr std::array<uint8_t, 256> make_json_escape_table() noexcept {
    std::array<uint8_t, 256> t{};
    for (int i = 0; i < 0x20; ++i) t[static_cast<size_t>(i)] = 8;
    t[static_cast<uint8_t>('"')] = 1;
    t[static_cast<uint8_t>('\\')] = 2;
    t[static_cast<uint8_t>('\b')] = 3;
    t[static_cast<uint8_t>('\f')] = 4;
    t[static_cast<uint8_t>('\n')] = 5;
    t[static_cast<uint8_t>('\r')] = 6;
    t[static_cast<uint8_t>('\t')] = 7;
    return t;
}

constexpr std::array<uint8_t, 256> kJsonEscapeTable = make_json_escape_table();
constexpr char kHexDigits[16] = {
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};

bool is_ascii_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

bool is_ascii_space(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

// Validate RFC 9112 HTTP-version token.
// Returns 0 if supported (HTTP/1.1 or HTTP/1.0), 505 if valid HTTP/X.Y unsupported,
// or 400 if syntactically malformed.
int validate_http_version(std::string_view ver, std::string& error) {
    if (ver == "HTTP/1.1" || ver == "HTTP/1.0") {
        return 0;
    }
    if (ver.size() == 8 && ver.substr(0, 5) == "HTTP/" &&
        is_ascii_digit(ver[5]) && ver[6] == '.' && is_ascii_digit(ver[7])) {
        error = "unsupported HTTP version";
        return 505;
    }
    error = "malformed HTTP version";
    return 400;
}

bool has_illegal_header_value_chars(std::string_view val) noexcept {
    for (unsigned char c : val) {
        if (c == '\r' || c == '\n' || c == '\0') return true;
    }
    return false;
}

bool parse_sampling(const json::Value& root, SamplingParams& sp, std::string& err) {
    if (const auto* v = root.find("temperature"); v && !v->is_null()) {
        auto d = v->to_double();
        if (!d || !std::isfinite(*d) || *d < 0.0 || *d > 100.0) {
            err = "'temperature' must be a finite number in [0.0, 100.0]";
            return false;
        }
        sp.temperature = *d;
    }
    if (const auto* v = root.find("top_p"); v && !v->is_null()) {
        auto d = v->to_double();
        if (!d || !std::isfinite(*d) || *d <= 0.0 || *d > 1.0) {
            err = "'top_p' must be a finite number in (0.0, 1.0]";
            return false;
        }
        sp.top_p = *d;
    }
    if (const auto* v = root.find("top_k"); v && !v->is_null()) {
        const int64_t* iv = v->as_int();
        if (!iv) {
            err = "'top_k' must be an integer";
            return false;
        }
        const int64_t k = *iv;
        if (k < -1 || k > 1000000) {
            err = "'top_k' must be -1 or in [0, 1000000]";
            return false;
        }
        sp.top_k = k;
    }
    if (const auto* v = root.find("repetition_penalty"); v && !v->is_null()) {
        auto d = v->to_double();
        if (!d || !std::isfinite(*d) || *d <= 0.0 || *d > 100.0) {
            err = "'repetition_penalty' must be a finite number in (0.0, 100.0]";
            return false;
        }
        sp.repetition_penalty = *d;
    }
    if (const auto* v = root.find("frequency_penalty"); v && !v->is_null()) {
        auto d = v->to_double();
        if (!d || !std::isfinite(*d) || *d < -2.0 || *d > 2.0) {
            err = "'frequency_penalty' must be a finite number in [-2.0, 2.0]";
            return false;
        }
        sp.frequency_penalty = *d;
    }
    if (const auto* v = root.find("presence_penalty"); v && !v->is_null()) {
        auto d = v->to_double();
        if (!d || !std::isfinite(*d) || *d < -2.0 || *d > 2.0) {
            err = "'presence_penalty' must be a finite number in [-2.0, 2.0]";
            return false;
        }
        sp.presence_penalty = *d;
    }
    if (const auto* v = root.find("seed"); v && !v->is_null()) {
        const int64_t* iv = v->as_int();
        if (!iv) {
            err = "'seed' must be an integer";
            return false;
        }
        sp.seed = *iv;
    }
    if (const auto* v = root.find("stop"); v && !v->is_null()) {
        static constexpr size_t kMaxStopSequences = 64;
        static constexpr size_t kMaxStopLength = 4096;
        if (const auto* s = v->as_string()) {
            if (s->size() > kMaxStopLength) {
                err = "'stop' sequence exceeds maximum length";
                return false;
            }
            sp.stop.push_back(*s);
        } else if (const auto* arr = v->as_array()) {
            if (arr->size() > kMaxStopSequences) {
                err = "'stop' array exceeds maximum of 64 entries";
                return false;
            }
            for (const auto& elem : *arr) {
                const auto* es = elem.as_string();
                if (!es) {
                    err = "each entry in 'stop' array must be a string";
                    return false;
                }
                if (es->size() > kMaxStopLength) {
                    err = "'stop' sequence exceeds maximum length";
                    return false;
                }
                sp.stop.push_back(*es);
            }
        } else {
            err = "'stop' must be a string or array of strings";
            return false;
        }
    }
    return true;
}

bool parse_max_tokens_field(const json::Value& root,
                            size_t max_tokens_limit,
                            size_t& out_max_tokens,
                            std::string& err) {
    const json::Value* v = root.find("max_tokens");
    const char* field_name = "max_tokens";
    if (!v || v->is_null()) {
        v = root.find("max_completion_tokens");
        field_name = "max_completion_tokens";
    }
    if (!v || v->is_null()) {
        out_max_tokens = std::min<size_t>(16384, max_tokens_limit > 0 ? max_tokens_limit : 16384);
        return true;
    }
    const int64_t* iv = v->as_int();
    if (!iv) {
        err = std::string("'") + field_name + "' must be an integer";
        return false;
    }
    const int64_t val = *iv;
    if (val <= 0) {
        err = std::string("'") + field_name + "' must be positive";
        return false;
    }
    if (max_tokens_limit > 0 && static_cast<uint64_t>(val) > static_cast<uint64_t>(max_tokens_limit)) {
        err = std::string("'") + field_name + "' exceeds maximum limit (" +
              std::to_string(max_tokens_limit) + ")";
        return false;
    }
    out_max_tokens = static_cast<size_t>(val);
    return true;
}

bool parse_stream_options(const json::Value& root, bool& include_usage, std::string& err,
                          bool* continuous_usage_stats = nullptr) {
    if (const auto* so = root.find("stream_options"); so && !so->is_null()) {
        if (!so->is_object()) {
            err = "'stream_options' must be an object";
            return false;
        }
        if (continuous_usage_stats) {
            if (const auto* v = so->find("continuous_usage_stats"); v && !v->is_null()) {
                if (!v->is_bool()) {
                    err = "'stream_options.continuous_usage_stats' must be a boolean";
                    return false;
                }
                *continuous_usage_stats = *v->as_bool();
            }
        }
        if (const auto* iu = so->find("include_usage"); iu && !iu->is_null()) {
            if (const auto* b = iu->as_bool()) {
                include_usage = *b;
            } else {
                err = "'stream_options.include_usage' must be a boolean";
                return false;
            }
        }
    }
    return true;
}

bool starts_with_ci(std::string_view s, std::string_view prefix) noexcept {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (ascii_tolower_u8(static_cast<unsigned char>(s[i])) !=
            ascii_tolower_u8(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

std::string infer_image_mime_from_url(std::string_view url) {
    const size_t q = url.find_first_of("?#");
    const std::string_view path = (q == std::string_view::npos) ? url : url.substr(0, q);
    const size_t dot = path.rfind('.');
    if (dot == std::string_view::npos || dot + 1 >= path.size()) return {};
    const std::string ext = ascii_to_lower(path.substr(dot + 1));
    if (ext == "png") return "image/png";
    if (ext == "jpg" || ext == "jpeg") return "image/jpeg";
    if (ext == "bmp") return "image/bmp";
    if (ext == "ppm") return "image/x-portable-pixmap";
    if (ext == "pgm") return "image/x-portable-graymap";
    if (ext == "webp") return "image/webp";
    return {};
}

bool parse_image_content_part(const json::Value& part,
                              std::string_view part_type,
                              ChatImageInput& out,
                              std::string& err) {
    out = ChatImageInput{};

    auto parse_detail_opt = [&](const json::Value& obj) -> bool {
        if (const auto* d = obj.find("detail"); d && !d->is_null()) {
            const auto* ds = d->as_string();
            if (!ds) {
                err = "image content part 'detail' must be a string";
                return false;
            }
            out.detail = *ds;
        }
        return true;
    };

    if (part_type == "image_url") {
        const auto* iu = part.find("image_url");
        if (!iu || iu->is_null()) {
            err = "content part 'image_url' is required when type is 'image_url'";
            return false;
        }
        if (const auto* s = iu->as_string()) {
            out.url = *s;
        } else if (iu->is_object()) {
            const auto* u = iu->find("url");
            if (!u || !u->is_string() || u->as_string()->empty()) {
                err = "content part 'image_url.url' must be a non-empty string";
                return false;
            }
            out.url = *u->as_string();
            if (!parse_detail_opt(*iu)) return false;
        } else {
            err = "content part 'image_url' must be a string or object";
            return false;
        }
        if (out.detail.empty() && !parse_detail_opt(part)) return false;
    } else {
        // 支持 {"type":"image", ...} 的多种常见格式：
        // 1) {"type":"image","image_url": ...}
        // 2) {"type":"image","url":"..."} / {"image":"..."} / {"path":"..."}
        // 3) {"type":"image","source":{"type":"base64","media_type":"...","data":"..."}}
        if (const auto* src = part.find("source"); src && src->is_object()) {
            const auto* stype = src->find("type");
            if (stype && stype->is_string() && ascii_iequals(*stype->as_string(), "base64")) {
                const auto* data = src->find("data");
                if (!data || !data->is_string() || data->as_string()->empty()) {
                    err = "content part 'source.data' must be a non-empty base64 string";
                    return false;
                }
                if (const auto* mt = src->find("media_type"); mt && mt->is_string()) {
                    out.mime_type = ascii_to_lower(*mt->as_string());
                } else if (const auto* mt2 = src->find("mime_type"); mt2 && mt2->is_string()) {
                    out.mime_type = ascii_to_lower(*mt2->as_string());
                }
                std::string b64_err;
                if (!decode_base64(*data->as_string(), out.raw_bytes, &b64_err)) {
                    err = "invalid base64 image payload: " + b64_err;
                    return false;
                }
                if (!parse_detail_opt(part)) return false;
                return true;
            }
            if (const auto* u = src->find("url"); u && u->is_string()) {
                out.url = *u->as_string();
            }
        }
        if (out.url.empty()) {
            if (const auto* iu = part.find("image_url"); iu && !iu->is_null()) {
                if (const auto* s = iu->as_string()) {
                    out.url = *s;
                } else if (iu->is_object()) {
                    const auto* u = iu->find("url");
                    if (!u || !u->is_string() || u->as_string()->empty()) {
                        err = "content part 'image_url.url' must be a non-empty string";
                        return false;
                    }
                    out.url = *u->as_string();
                    if (!parse_detail_opt(*iu)) return false;
                } else {
                    err = "content part 'image_url' must be a string or object";
                    return false;
                }
            } else {
                for (const char* key : {"url", "image", "path"}) {
                    if (const auto* v = part.find(key); v && !v->is_null()) {
                        const auto* s = v->as_string();
                        if (!s) {
                            err = std::string("content part '") + key + "' must be a string";
                            return false;
                        }
                        out.url = *s;
                        break;
                    }
                }
            }
        }
        if (const auto* mt = part.find("mime_type"); mt && mt->is_string()) {
            out.mime_type = ascii_to_lower(*mt->as_string());
        } else if (const auto* mt2 = part.find("media_type"); mt2 && mt2->is_string()) {
            out.mime_type = ascii_to_lower(*mt2->as_string());
        }
        if (out.detail.empty() && !parse_detail_opt(part)) return false;
    }

    if (out.url.empty()) {
        err = "image content part must provide a non-empty url or path";
        return false;
    }

    // data:image/...;base64,... 直接在解析阶段解码为原始字节；本地路径保留在 url 中。
    if (starts_with_ci(out.url, "data:")) {
        std::string decoded_mime;
        std::string decode_err;
        if (!decode_base64_data_uri(out.url, decoded_mime, out.raw_bytes, &decode_err)) {
            err = "invalid image data URI: " + decode_err;
            return false;
        }
        if (out.mime_type.empty()) {
            out.mime_type = std::move(decoded_mime);
        }
    } else if (out.mime_type.empty()) {
        out.mime_type = infer_image_mime_from_url(out.url);
    }
    return true;
}

bool parse_reasoning_field(json::Value* val, std::string& out, std::string& err) {
    out.clear();
    if (!val || val->is_null()) {
        return true;
    }
    if (auto* s = val->as_string()) {
        out = std::move(*s);
        return true;
    }
    if (const auto* arr = val->as_array()) {
        for (const auto& part : *arr) {
            if (const auto* ps = part.as_string()) {
                out += *ps;
                continue;
            }
            if (part.is_object()) {
                const auto* type = part.find("type");
                if (!type || type->is_null() ||
                    (type->is_string() && *type->as_string() == "text")) {
                    if (const auto* text = part.find("text")) {
                        if (const auto* ts = text->as_string()) {
                            out += *ts;
                        } else if (!text->is_null()) {
                            err = "reasoning part 'text' must be a string";
                            return false;
                        }
                    }
                    continue;
                }
            }
            json::dump_into(part, out);
        }
        return true;
    }
    out = json::dump(*val);
    return true;
}

std::string infer_schema_type(const json::Value& schema) {
    if (!schema.is_object()) return {};
    if (const auto* direct = schema.find("type")) {
        if (const auto* s = direct->as_string()) {
            return ascii_to_lower(*s);
        }
        if (const auto* arr = direct->as_array()) {
            for (const auto& item : *arr) {
                if (const auto* is = item.as_string()) {
                    if (*is != "null") return ascii_to_lower(*is);
                }
            }
            return "null";
        }
    }
    for (const char* union_key : {"anyOf", "oneOf"}) {
        if (const auto* choices = schema.find(union_key); choices && choices->is_array()) {
            for (const auto& choice : *choices->as_array()) {
                std::string t = infer_schema_type(choice);
                if (!t.empty() && t != "null") return t;
            }
            return {};
        }
    }
    if (schema.find("properties") != nullptr) return "object";
    if (schema.find("items") != nullptr) return "array";
    if (const auto* en = schema.find("enum"); en && en->is_array()) {
        bool any_non_null = false;
        bool all_str = true;
        bool all_bool = true;
        bool all_int = true;
        bool all_num = true;
        for (const auto& item : *en->as_array()) {
            if (item.is_null()) continue;
            any_non_null = true;
            if (!item.is_string()) all_str = false;
            if (!item.is_bool()) all_bool = false;
            if (!item.is_int()) all_int = false;
            if (!item.is_int() && !item.is_double()) all_num = false;
        }
        if (!any_non_null) return "null";
        if (all_str) return "string";
        if (all_bool) return "boolean";
        if (all_int) return "integer";
        if (all_num) return "number";
    }
    return {};
}

json::Value coerce_parameter_value(std::string_view raw, std::string_view kind) {
    if (kind == "string") {
        return json::Value(std::string(raw));
    }
    json::Value parsed;
    std::string err;
    if (!json::parse(raw, parsed, &err)) {
        return json::Value(std::string(raw));
    }
    if (kind == "integer") {
        if (parsed.is_int()) {
            return parsed;
        }
        if (auto iv = parsed.to_int()) {
            return json::Value(*iv);
        }
        return json::Value(std::string(raw));
    }
    if (kind == "number") {
        if (parsed.is_number()) {
            return parsed;
        }
        return json::Value(std::string(raw));
    }
    if (kind == "boolean") {
        return parsed.is_bool() ? std::move(parsed) : json::Value(std::string(raw));
    }
    if (kind == "object") {
        return parsed.is_object() ? std::move(parsed) : json::Value(std::string(raw));
    }
    if (kind == "array") {
        return parsed.is_array() ? std::move(parsed) : json::Value(std::string(raw));
    }
    if (kind == "null") {
        return parsed.is_null() ? json::Value(nullptr) : json::Value(std::string(raw));
    }
    return parsed;
}

bool parse_tool_calls_field(const json::Value* arr_val,
                            std::vector<ToolCall>& out,
                            std::string& err) {
    out.clear();
    if (!arr_val || arr_val->is_null()) return true;
    const auto* arr = arr_val->as_array();
    if (!arr) {
        err = "message 'tool_calls' must be an array";
        return false;
    }
    out.reserve(arr->size());
    for (const auto& item : *arr) {
        if (!item.is_object()) {
            err = "each item in 'tool_calls' must be an object";
            return false;
        }
        ToolCall tc;
        if (const auto* id = item.find("id")) {
            if (const auto* s = id->as_string()) {
                tc.id = *s;
            } else if (!id->is_null()) {
                tc.id = json::dump(*id);
            }
        }
        if (const auto* t = item.find("type")) {
            if (const auto* s = t->as_string()) tc.type = *s;
        }
        const json::Value* fn = item.find("function");
        const json::Value* name_val = nullptr;
        const json::Value* args_val = nullptr;
        if (fn && fn->is_object()) {
            name_val = fn->find("name");
            args_val = fn->find("arguments");
        } else {
            name_val = item.find("name");
            args_val = item.find("arguments");
        }
        if (name_val && name_val->is_string()) {
            tc.name = *name_val->as_string();
        }
        if (!args_val || args_val->is_null()) {
            tc.arguments = "{}";
        } else if (const auto* s = args_val->as_string()) {
            const std::string_view trimmed = trim_ws(*s);
            if (trimmed.empty()) {
                tc.arguments = "{}";
            } else {
                json::Value parsed_args;
                std::string arg_err;
                if (!json::parse(trimmed, parsed_args, &arg_err)) {
                    err = "tool_call 'arguments' is not valid JSON: " + arg_err;
                    return false;
                }
                tc.arguments = json::dump(parsed_args);
            }
        } else if (args_val->is_object() || args_val->is_array()) {
            tc.arguments = json::dump(*args_val);
        } else {
            err = "tool_call 'arguments' must be a JSON string or object";
            return false;
        }
        out.push_back(std::move(tc));
    }
    return true;
}

bool parse_tools_field(const json::Value* tools_val,
                       std::vector<ToolDefinition>& out,
                       std::string& err) {
    out.clear();
    if (!tools_val || tools_val->is_null()) return true;
    const auto* arr = tools_val->as_array();
    if (!arr) {
        err = "'tools' must be an array";
        return false;
    }
    out.reserve(arr->size());
    for (const auto& item : *arr) {
        if (!item.is_object()) {
            err = "each entry in 'tools' must be an object";
            return false;
        }
        json::Value normalized;
        const auto* type_v = item.find("type");
        const auto* fn_v = item.find("function");
        if (type_v && type_v->is_string() && *type_v->as_string() == "function" && fn_v) {
            normalized = item;
        } else if (fn_v) {
            json::Value::Object obj;
            obj.emplace_back("type", json::Value(std::string("function")));
            obj.emplace_back("function", *fn_v);
            normalized = json::Value(std::move(obj));
        } else {
            json::Value::Object obj;
            obj.emplace_back("type", json::Value(std::string("function")));
            obj.emplace_back("function", item);
            normalized = json::Value(std::move(obj));
        }

        ToolDefinition def;
        def.raw_json = json::dump(normalized);
        if (const auto* norm_fn = normalized.find("function"); norm_fn && norm_fn->is_object()) {
            if (const auto* name_v = norm_fn->find("name"); name_v && name_v->is_string()) {
                def.name = *name_v->as_string();
            }
            if (const auto* params_v = norm_fn->find("parameters"); params_v && params_v->is_object()) {
                if (const auto* props_v = params_v->find("properties"); props_v && props_v->is_object()) {
                    for (const auto& [pname, pschema] : *props_v->as_object()) {
                        std::string inferred = infer_schema_type(pschema);
                        if (!inferred.empty()) {
                            def.param_types.emplace(pname, std::move(inferred));
                        }
                    }
                }
            }
        }
        out.push_back(std::move(def));
    }
    return true;
}

bool parse_tool_choice_field(const json::Value* tc_val,
                             std::string& tool_choice,
                             std::string& tool_choice_function,
                             std::string& err) {
    tool_choice = "auto";
    tool_choice_function.clear();
    if (!tc_val || tc_val->is_null()) return true;
    if (const auto* s = tc_val->as_string()) {
        const std::string lower = ascii_to_lower(*s);
        if (lower == "auto" || lower == "none" || lower == "required") {
            tool_choice = lower;
            return true;
        }
        err = "unsupported 'tool_choice' value: " + *s;
        return false;
    }
    if (tc_val->is_object()) {
        if (const auto* fn = tc_val->find("function"); fn && fn->is_object()) {
            if (const auto* name = fn->find("name"); name && name->is_string()) {
                tool_choice = "function";
                tool_choice_function = *name->as_string();
                return true;
            }
        }
        if (const auto* type = tc_val->find("type"); type && type->is_string()) {
            const std::string lower = ascii_to_lower(*type->as_string());
            if (lower == "auto" || lower == "none" || lower == "required") {
                tool_choice = lower;
                return true;
            }
        }
        err = "object 'tool_choice' must specify function.name";
        return false;
    }
    err = "'tool_choice' must be a string or object";
    return false;
}

bool parse_response_format(const json::Value* rf_val,
                           ResponseFormat& out,
                           std::string& err) {
    out = ResponseFormat{};
    if (!rf_val || rf_val->is_null()) return true;
    if (!rf_val->is_object()) {
        err = "'response_format' must be an object";
        return false;
    }
    const json::Value* type_v = rf_val->find("type");
    if (!type_v || !type_v->is_string() || type_v->as_string()->empty()) {
        err = "'response_format.type' must be a non-empty string";
        return false;
    }
    const std::string& t = *type_v->as_string();
    if (t == "text" || t == "json_object") {
        out.type = t;
        return true;
    }
    err = "unsupported 'response_format.type': '" + t +
          "' (supported types: 'text', 'json_object')";
    return false;
}

std::mutex g_log_stderr_mu;
std::mutex g_log_stdout_mu;

void append_json_kv_str(std::string& out, bool& first, std::string_view key, std::string_view val) {
    if (!first) out.push_back(',');
    first = false;
    out.push_back('"');
    json_escape_log_into(out, key);
    out.append("\":\"", 3);
    json_escape_log_into(out, val);
    out.push_back('"');
}

void append_json_kv_u64(std::string& out, bool& first, std::string_view key, uint64_t val) {
    if (!first) out.push_back(',');
    first = false;
    out.push_back('"');
    json_escape_log_into(out, key);
    out.append("\":", 2);
    append_u64(out, val);
}

void append_json_kv_i64(std::string& out, bool& first, std::string_view key, int64_t val) {
    if (!first) out.push_back(',');
    first = false;
    out.push_back('"');
    json_escape_log_into(out, key);
    out.append("\":", 2);
    append_i64(out, val);
}

void append_json_kv_bool(std::string& out, bool& first, std::string_view key, bool val) {
    if (!first) out.push_back(',');
    first = false;
    out.push_back('"');
    json_escape_log_into(out, key);
    out.append("\":", 2);
    out.append(val ? "true" : "false");
}

void append_json_kv_ms(std::string& out, bool& first, std::string_view key, double val) {
    if (!std::isfinite(val)) return;
    if (!first) out.push_back(',');
    first = false;
    out.push_back('"');
    json_escape_log_into(out, key);
    out.append("\":", 2);
    char buf[32];
    const double clamped = val < 0.0 ? 0.0 : val;
    auto [p, ec] = std::to_chars(buf, buf + sizeof(buf), clamped, std::chars_format::fixed, 3);
    if (ec == std::errc{}) {
        out.append(buf, static_cast<size_t>(p - buf));
    } else {
        out.append("0.000", 5);
    }
}

} // namespace

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_tolower_u8(static_cast<unsigned char>(a[i])) !=
            ascii_tolower_u8(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string ascii_to_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(ascii_tolower_u8(c)));
    }
    return out;
}

std::string_view trim_ws(std::string_view s) noexcept {
    while (!s.empty() && is_ascii_space(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && is_ascii_space(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return s;
}

std::string_view trim_ows(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) {
        s.remove_suffix(1);
    }
    return s;
}

bool is_valid_header_name(std::string_view name) noexcept {
    if (name.empty()) return false;
    for (unsigned char c : name) {
        if (kTcharTable[c] == 0) return false;
    }
    return true;
}

bool has_header_token_ci(std::string_view header_val, std::string_view token) noexcept {
    size_t pos = 0;
    while (pos <= header_val.size()) {
        const size_t comma = header_val.find(',', pos);
        const std::string_view item = trim_ows(
            (comma == std::string_view::npos) ? header_val.substr(pos)
                                              : header_val.substr(pos, comma - pos));
        if (!item.empty() && ascii_iequals(item, token)) {
            return true;
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return false;
}

bool has_header_ci(const std::vector<std::pair<std::string, std::string>>& headers,
                   std::string_view name) noexcept {
    for (const auto& [k, v] : headers) {
        if (ascii_iequals(k, name)) return true;
    }
    return false;
}

void append_u64(std::string& dst, uint64_t v) {
    char buf[32];
    auto [p, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        dst.append(buf, static_cast<size_t>(p - buf));
    }
}

void append_i64(std::string& dst, int64_t v) {
    char buf[32];
    auto [p, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) {
        dst.append(buf, static_cast<size_t>(p - buf));
    }
}

int64_t unix_now() noexcept {
    return static_cast<int64_t>(std::time(nullptr));
}

std::string_view default_error_type(int code) noexcept {
    if (code == 503) return "service_unavailable_error";
    if (code >= 500) return "server_error";
    if (code == 401) return "authentication_error";
    if (code == 404) return "not_found_error";
    return "invalid_request_error";
}

std::string_view level_for_status(int status) noexcept {
    if (status >= 500) return "error";
    if (status >= 400) return "warn";
    return "info";
}

HttpResponse json_error(int code,
                        std::string_view status_text,
                        std::string_view msg,
                        std::string_view err_type) {
    if (err_type.empty()) err_type = default_error_type(code);
    HttpResponse r;
    r.status_code = code;
    r.status_text = std::string(status_text);
    r.content_type = "application/json";
    r.body.reserve(64 + msg.size() + err_type.size());
    r.body.append("{\"error\":{\"message\":\"");
    json_escape_into(r.body, msg);
    r.body.append("\",\"type\":\"");
    json_escape_into(r.body, err_type);
    r.body.append("\",\"code\":");
    append_i64(r.body, code);
    r.body.append("}}");
    return r;
}

bool percent_decode(std::string_view in, std::string& out) {
    out.clear();
    out.reserve(in.size());
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%') {
            if (i + 2 >= in.size()) return false;
            const int hi = hex_val(in[i + 1]);
            const int lo = hex_val(in[i + 2]);
            if (hi < 0 || lo < 0) return false;
            const char ch = static_cast<char>((hi << 4) | lo);
            if (ch == '\0') return false;
            out.push_back(ch);
            i += 2;
        } else {
            out.push_back(in[i]);
        }
    }
    return is_valid_utf8(out);
}

bool is_valid_request_id(std::string_view v) noexcept {
    if (v.empty() || v.size() > 128) return false;
    for (unsigned char c : v) {
        if (c < 0x21u || c > 0x7Eu) return false;
    }
    return true;
}

int parse_http_headers_strict(std::string_view head,
                              HttpRequest& out,
                              std::string& error) {
    out = HttpRequest{};
    const size_t line_end = head.find("\r\n");
    const std::string_view req_line =
        (line_end == std::string_view::npos) ? head : head.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) {
        error = "malformed HTTP request line";
        return 400;
    }
    const size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos) {
        error = "malformed HTTP request line";
        return 400;
    }
    if (req_line.find(' ', sp2 + 1) != std::string_view::npos) {
        error = "malformed HTTP request line";
        return 400;
    }
    const std::string_view method_sv = req_line.substr(0, sp1);
    const std::string_view target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::string_view version_sv = req_line.substr(sp2 + 1);

    if (!is_valid_header_name(method_sv)) {
        error = "invalid HTTP method";
        return 400;
    }
    const int ver_err = validate_http_version(version_sv, error);
    if (ver_err != 0) {
        return ver_err;
    }

    out.method.assign(method_sv.data(), method_sv.size());
    out.version.assign(version_sv.data(), version_sv.size());

    const size_t qpos = target.find('?');
    if (qpos != std::string_view::npos) {
        out.path.assign(target.data(), qpos);
        out.query.assign(target.data() + qpos + 1, target.size() - qpos - 1);
    } else {
        out.path.assign(target.data(), target.size());
    }
    const bool valid_options_star =
        (out.method == "OPTIONS" && out.path == "*" && out.query.empty());
    if (out.path.empty() || (!valid_options_star && out.path.front() != '/')) {
        error = "invalid HTTP method or target";
        return 400;
    }

    bool saw_host = false;
    bool saw_auth = false;
    bool saw_cl = false;
    size_t cl_val = 0;

    size_t pos = (line_end == std::string_view::npos) ? head.size() : line_end + 2;
    while (pos < head.size()) {
        const size_t next = head.find("\r\n", pos);
        const std::string_view line =
            (next == std::string_view::npos) ? head.substr(pos) : head.substr(pos, next - pos);
        pos = (next == std::string_view::npos) ? head.size() : next + 2;
        if (line.empty()) continue;
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) {
            error = "malformed HTTP header line";
            return 400;
        }
        // RFC 9112 §5.1: no whitespace allowed between field-name and colon.
        const std::string_view raw_name = line.substr(0, colon);
        if (!is_valid_header_name(raw_name)) {
            error = "invalid HTTP header name";
            return 400;
        }
        const std::string_view raw_val = trim_ows(line.substr(colon + 1));
        if (has_illegal_header_value_chars(raw_val)) {
            error = "invalid HTTP header value";
            return 400;
        }
        std::string k = ascii_to_lower(raw_name);
        if (k == "host") {
            if (saw_host) {
                error = "duplicate Host header";
                return 400;
            }
            saw_host = true;
            out.headers[std::move(k)] = std::string(raw_val);
        } else if (k == "authorization") {
            if (saw_auth) {
                error = "duplicate Authorization header";
                return 400;
            }
            saw_auth = true;
            out.headers[std::move(k)] = std::string(raw_val);
        } else if ((k == "x-q4-run-id" || k == "x-q4-revision") && out.headers.contains(k)) {
            error = "duplicate configuration condition";
            return 400;
        } else if (k == "content-length") {
            size_t parsed_cl = 0;
            auto [p, ec] = std::from_chars(raw_val.data(), raw_val.data() + raw_val.size(), parsed_cl);
            if (ec != std::errc{} || p != raw_val.data() + raw_val.size()) {
                error = "invalid Content-Length header";
                return 400;
            }
            if (saw_cl && parsed_cl != cl_val) {
                error = "conflicting Content-Length headers";
                return 400;
            }
            saw_cl = true;
            cl_val = parsed_cl;
            out.headers[std::move(k)] = std::string(raw_val);
        } else if (k == "connection" || k == "transfer-encoding") {
            auto it = out.headers.find(k);
            if (it != out.headers.end() && !it->second.empty()) {
                it->second.append(", ");
                it->second.append(raw_val);
            } else {
                out.headers[std::move(k)] = std::string(raw_val);
            }
        } else {
            out.headers[std::move(k)] = std::string(raw_val);
        }
    }
    return 0;
}

HeaderScanResult scan_and_validate_headers(std::string_view head, size_t max_body_bytes) {
    HeaderScanResult res{};
    auto fail = [&](int code, const char* text, std::string msg) {
        res.ok = false;
        res.error_status = code;
        res.error_status_text = text;
        res.error_message = std::move(msg);
        return res;
    };

    const size_t first_crlf = head.find("\r\n");
    const std::string_view req_line =
        (first_crlf == std::string_view::npos) ? head : head.substr(0, first_crlf);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) {
        return fail(400, "Bad Request", "malformed HTTP request line");
    }
    const size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos || req_line.find(' ', sp2 + 1) != std::string_view::npos) {
        return fail(400, "Bad Request", "malformed HTTP request line");
    }
    const std::string_view method_sv = req_line.substr(0, sp1);
    const std::string_view target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::string_view ver_sv = req_line.substr(sp2 + 1);
    if (!is_valid_header_name(method_sv)) {
        return fail(400, "Bad Request", "invalid HTTP method");
    }
    std::string ver_err;
    const int ver_rc = validate_http_version(ver_sv, ver_err);
    if (ver_rc == 505) {
        return fail(505, "HTTP Version Not Supported", std::move(ver_err));
    }
    if (ver_rc != 0) {
        return fail(400, "Bad Request", std::move(ver_err));
    }
    const size_t qpos = target.find('?');
    const std::string_view path_sv = (qpos == std::string_view::npos) ? target : target.substr(0, qpos);
    const bool valid_options_star =
        (method_sv == "OPTIONS" && path_sv == "*" && qpos == std::string_view::npos);
    if (path_sv.empty() || (!valid_options_star && path_sv.front() != '/')) {
        return fail(400, "Bad Request", "invalid HTTP method or target");
    }

    bool has_te = false;
    bool te_chunked_seen = false;
    bool te_malformed = false;
    bool te_unsupported = false;
    bool saw_host = false;
    bool saw_auth = false;

    size_t pos = first_crlf;
    while (pos != std::string_view::npos) {
        const size_t start = pos + 2;
        if (start >= head.size()) break;
        const size_t next = head.find("\r\n", start);
        const std::string_view line =
            (next == std::string_view::npos) ? head.substr(start) : head.substr(start, next - start);
        pos = next;
        if (line.empty()) continue;
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) {
            return fail(400, "Bad Request", "malformed HTTP header line");
        }
        const std::string_view hname = line.substr(0, colon);
        if (!is_valid_header_name(hname)) {
            return fail(400, "Bad Request", "invalid HTTP header name");
        }
        const std::string_view hval = trim_ows(line.substr(colon + 1));
        if (has_illegal_header_value_chars(hval)) {
            return fail(400, "Bad Request", "invalid HTTP header value");
        }
        if (ascii_iequals(hname, "host")) {
            if (saw_host) {
                return fail(400, "Bad Request", "duplicate Host header");
            }
            saw_host = true;
        } else if (ascii_iequals(hname, "authorization")) {
            if (saw_auth) {
                return fail(400, "Bad Request", "duplicate Authorization header");
            }
            saw_auth = true;
        } else if (ascii_iequals(hname, "content-length")) {
            size_t parsed_cl = 0;
            auto [p, ec] = std::from_chars(hval.data(), hval.data() + hval.size(), parsed_cl);
            if (ec != std::errc{} || p != hval.data() + hval.size()) {
                return fail(400, "Bad Request", "invalid Content-Length");
            }
            if (res.has_cl && parsed_cl != res.content_len) {
                return fail(400, "Bad Request", "conflicting Content-Length headers");
            }
            res.content_len = parsed_cl;
            res.has_cl = true;
        } else if (ascii_iequals(hname, "transfer-encoding")) {
            has_te = true;
            size_t tpos = 0;
            bool any_token = false;
            while (tpos <= hval.size()) {
                const size_t comma = hval.find(',', tpos);
                const std::string_view raw_tok = (comma == std::string_view::npos)
                                                     ? hval.substr(tpos)
                                                     : hval.substr(tpos, comma - tpos);
                const std::string_view tok = trim_ows(raw_tok);
                if (tok.empty()) {
                    te_malformed = true;
                    break;
                }
                any_token = true;
                if (te_chunked_seen) {
                    te_malformed = true;
                    break;
                }
                if (ascii_iequals(tok, "chunked")) {
                    te_chunked_seen = true;
                    res.is_chunked = true;
                } else if (ascii_iequals(tok, "identity")) {
                    // Identity transfer coding is a valid no-op.
                } else {
                    te_unsupported = true;
                }
                if (comma == std::string_view::npos) break;
                tpos = comma + 1;
            }
            if (!any_token) {
                te_malformed = true;
            }
        }
    }

    if (res.has_cl && has_te) {
        return fail(400, "Bad Request", "conflicting Content-Length and Transfer-Encoding headers");
    }
    if (te_malformed) {
        return fail(400, "Bad Request", "invalid Transfer-Encoding header");
    }
    if (te_unsupported) {
        return fail(501, "Not Implemented", "unsupported Transfer-Encoding");
    }
    if (res.content_len > max_body_bytes) {
        return fail(413, "Payload Too Large", "body exceeds limit");
    }

    res.ok = true;
    return res;
}

int ChunkedDecoder::advance(std::string_view buffer,
                            size_t body_start,
                            std::string& decoded,
                            size_t max_body_bytes,
                            size_t max_header_bytes) {
    if (!initialized) {
        pos = body_start;
        initialized = true;
    }
    while (true) {
        if (state == State::Done) return 1;
        if (state == State::SizeLine) {
            const size_t line_end = buffer.find("\r\n", pos);
            if (line_end == std::string_view::npos) {
                if (buffer.size() - pos > 64) return -1;
                return 0;
            }
            std::string_view size_sv = buffer.substr(pos, line_end - pos);
            const size_t semi = size_sv.find(';');
            if (semi != std::string_view::npos) size_sv = size_sv.substr(0, semi);
            size_sv = trim_ows(size_sv);
            if (size_sv.empty()) return -1;
            size_t chunk_sz = 0;
            auto [p, ec] =
                std::from_chars(size_sv.data(), size_sv.data() + size_sv.size(), chunk_sz, 16);
            if (ec != std::errc{} || p != size_sv.data() + size_sv.size()) return -1;
            pos = line_end + 2;
            if (chunk_sz == 0) {
                state = State::Trailer;
                continue;
            }
            if (decoded.size() > max_body_bytes || chunk_sz > max_body_bytes - decoded.size()) {
                return -2;
            }
            const size_t needed = decoded.size() + chunk_sz;
            if (decoded.capacity() < needed) {
                const size_t doubled = (decoded.capacity() <= max_body_bytes / 2)
                                           ? (decoded.capacity() * 2)
                                           : max_body_bytes;
                decoded.reserve(std::max(doubled, needed));
            }
            rem = chunk_sz;
            state = State::Data;
            continue;
        }
        if (state == State::Data) {
            const size_t avail = buffer.size() - pos;
            if (avail == 0) return 0;
            const size_t take = std::min(avail, rem);
            decoded.append(buffer.data() + pos, take);
            pos += take;
            rem -= take;
            if (rem > 0) return 0;
            state = State::DataCrlf;
            continue;
        }
        if (state == State::DataCrlf) {
            if (buffer.size() - pos < 2) return 0;
            if (buffer[pos] != '\r' || buffer[pos + 1] != '\n') return -1;
            pos += 2;
            state = State::SizeLine;
            continue;
        }
        // State::Trailer
        if (pos + 2 <= buffer.size() && buffer[pos] == '\r' && buffer[pos + 1] == '\n') {
            pos += 2;
            state = State::Done;
            return 1;
        }
        const size_t trailer_end = buffer.find("\r\n\r\n", pos);
        if (trailer_end != std::string_view::npos) {
            if (trailer_end - pos > max_header_bytes) {
                return -3;
            }
            pos = trailer_end + 4;
            state = State::Done;
            return 1;
        }
        if (buffer.size() - pos > max_header_bytes) {
            return -3;
        }
        return 0;
    }
}

bool parse_message_content(json::Value* content,
                           std::string& out,
                           std::vector<ChatImageInput>& images,
                           std::vector<ChatContentPart>& parts,
                           std::string& err) {
    out.clear();
    images.clear();
    parts.clear();
    if (!content || content->is_null()) {
        return true;
    }
    if (auto* s = content->as_string()) {
        out = std::move(*s);
        return true;
    }
    if (const auto* arr = content->as_array()) {
        size_t est = 0;
        for (const auto& part : *arr) {
            if (const auto* ps = part.as_string()) {
                est += ps->size();
            } else if (part.is_object()) {
                if (const auto* text = part.find("text")) {
                    if (const auto* ts = text->as_string()) est += ts->size();
                }
            }
        }
        if (est > 0) out.reserve(est);
        parts.reserve(arr->size());
        for (const auto& part : *arr) {
            if (const auto* ps = part.as_string()) {
                out.append(*ps);
                ChatContentPart cp{};
                cp.kind = ChatContentPart::Kind::Text;
                cp.text = *ps;
                parts.push_back(std::move(cp));
                continue;
            }
            if (!part.is_object()) {
                err = "message content array items must be strings or objects";
                return false;
            }
            const auto* type = part.find("type");
            if (!type || !type->is_string()) {
                continue;
            }
            const std::string_view type_sv = *type->as_string();
            if (type_sv == "text") {
                if (const auto* text = part.find("text")) {
                    if (const auto* ts = text->as_string()) {
                        out.append(*ts);
                        ChatContentPart cp{};
                        cp.kind = ChatContentPart::Kind::Text;
                        cp.text = *ts;
                        parts.push_back(std::move(cp));
                    } else if (!text->is_null()) {
                        err = "content part 'text' must be a string";
                        return false;
                    }
                }
            } else if (type_sv == "image_url" || type_sv == "image") {
                ChatImageInput img{};
                if (!parse_image_content_part(part, type_sv, img, err)) {
                    return false;
                }
                const size_t img_idx = images.size();
                images.push_back(std::move(img));
                ChatContentPart cp{};
                cp.kind = ChatContentPart::Kind::Image;
                cp.image_index = img_idx;
                parts.push_back(std::move(cp));
            }
        }
        return true;
    }
    err = "each message 'content' must be a string, null, or array of content parts";
    return false;
}

bool parse_message_content(json::Value* content, std::string& out, std::string& err) {
    std::vector<ChatImageInput> ignored_images;
    std::vector<ChatContentPart> ignored_parts;
    return parse_message_content(content, out, ignored_images, ignored_parts, err);
}

bool parse_completion_root(json::Value& root,
                           const std::string& default_model,
                           size_t max_tokens_limit,
                           CompletionRequest& req,
                           std::string& err,
                           int* out_status) {
    if (!root.is_object()) {
        err = "request body must be a JSON object";
        if (out_status) *out_status = 400;
        return false;
    }
    req.model = default_model;
    if (auto* v = root.find("model"); v && !v->is_null()) {
        if (auto* s = v->as_string()) {
            req.model = std::move(*s);
        } else {
            err = "'model' must be a string";
            if (out_status) *out_status = 422;
            return false;
        }
    }
    if (auto* v = root.find("prompt")) {
        if (auto* s = v->as_string()) {
            req.prompt = std::move(*s);
        } else {
            err = "'prompt' must be a string";
            if (out_status) *out_status = 422;
            return false;
        }
    } else {
        err = "missing required field 'prompt'";
        if (out_status) *out_status = 422;
        return false;
    }
    if (!parse_max_tokens_field(root, max_tokens_limit, req.max_tokens, err)) {
        if (out_status) *out_status = 422;
        return false;
    }
    if (const auto* v = root.find("stream"); v && !v->is_null()) {
        if (const auto* b = v->as_bool()) {
            req.stream = *b;
        } else {
            err = "'stream' must be a boolean";
            if (out_status) *out_status = 422;
            return false;
        }
    }
    if (!parse_stream_options(root, req.include_usage, err)) {
        if (out_status) *out_status = 422;
        return false;
    }
    if (!parse_sampling(root, req.sampling, err)) {
        if (out_status) *out_status = 422;
        return false;
    }
    return true;
}

bool parse_completion_json(std::string_view body,
                           const std::string& default_model,
                           size_t max_tokens_limit,
                           CompletionRequest& req,
                           std::string& err,
                           int* out_status) {
    json::Value root;
    if (!json::parse(body, root, &err)) {
        if (out_status) *out_status = 400;
        return false;
    }
    return parse_completion_root(root, default_model, max_tokens_limit, req, err, out_status);
}

bool parse_chat_root(json::Value& root,
                     const std::string& default_model,
                     size_t max_tokens_limit,
                     ChatCompletionRequest& req,
                     std::string& err,
                     int* out_status) {
    if (!root.is_object()) {
        err = "request body must be a JSON object";
        if (out_status) *out_status = 400;
        return false;
    }
    auto fail422 = [&]() {
        if (out_status) *out_status = 422;
        return false;
    };
    req.model = default_model;
    if (auto* v = root.find("model"); v && !v->is_null()) {
        if (auto* s = v->as_string()) {
            req.model = std::move(*s);
        } else {
            err = "'model' must be a string";
            return fail422();
        }
    }
    auto* msgs = root.find("messages");
    if (!msgs || !msgs->is_array() || msgs->as_array()->empty()) {
        err = "missing or empty 'messages' array";
        return fail422();
    }
    req.messages.reserve(msgs->as_array()->size());
    for (auto& item : *msgs->as_array()) {
        if (!item.is_object()) {
            err = "each item in 'messages' must be an object";
            return fail422();
        }
        auto* role = item.find("role");
        if (!role || !role->is_string() || role->as_string()->empty()) {
            err = "each message must have non-empty string 'role'";
            return fail422();
        }
        ChatMessage msg;
        msg.role = std::move(*role->as_string());
        if (!parse_message_content(item.find("content"), msg.content, msg.images, msg.parts, err)) {
            return fail422();
        }
        if (json::Value* rc = item.find("reasoning_content")) {
            if (!parse_reasoning_field(rc, msg.reasoning_content, err)) {
                return fail422();
            }
        } else if (json::Value* r = item.find("reasoning")) {
            if (!parse_reasoning_field(r, msg.reasoning_content, err)) {
                return fail422();
            }
        }
        if (auto* name = item.find("name"); name && name->is_string()) {
            msg.name = std::move(*name->as_string());
        }
        if (auto* tcid = item.find("tool_call_id")) {
            if (auto* s = tcid->as_string()) {
                msg.tool_call_id = std::move(*s);
            } else if (!tcid->is_null()) {
                msg.tool_call_id = json::dump(*tcid);
            }
        } else if (msg.role == "tool") {
            if (auto* id = item.find("id")) {
                if (auto* s = id->as_string()) {
                    msg.tool_call_id = std::move(*s);
                } else if (!id->is_null()) {
                    msg.tool_call_id = json::dump(*id);
                }
            }
        }
        if (!parse_tool_calls_field(item.find("tool_calls"), msg.tool_calls, err)) {
            return fail422();
        }
        req.messages.push_back(std::move(msg));
    }
    if (!parse_tools_field(root.find("tools"), req.tools, err)) return fail422();
    if (!parse_tool_choice_field(root.find("tool_choice"), req.tool_choice,
                                 req.tool_choice_function, err)) {
        return fail422();
    }
    if (!parse_response_format(root.find("response_format"), req.response_format, err)) {
        return fail422();
    }
    if (!parse_max_tokens_field(root, max_tokens_limit, req.max_tokens, err)) return fail422();
    if (const auto* v = root.find("stream"); v && !v->is_null()) {
        if (const auto* b = v->as_bool()) {
            req.stream = *b;
        } else {
            err = "'stream' must be a boolean";
            return fail422();
        }
    }
    if (!parse_stream_options(root, req.include_usage, err, &req.continuous_usage_stats)) {
        return fail422();
    }
    if (const auto* re = root.find("reasoning_effort"); re && !re->is_null()) {
        if (re->is_string()) {
            req.reasoning_effort = ascii_to_lower(*re->as_string());
        } else {
            err = "'reasoning_effort' must be a string";
            return fail422();
        }
    }
    if (const auto* ctk = root.find("chat_template_kwargs"); ctk && !ctk->is_null()) {
        if (!ctk->is_object()) {
            err = "'chat_template_kwargs' must be an object";
            return fail422();
        }
        if (const auto* et = ctk->find("enable_thinking"); et && !et->is_null()) {
            if (const auto* b = et->as_bool()) {
                req.enable_thinking = *b;
            } else {
                err = "'chat_template_kwargs.enable_thinking' must be a boolean";
                return fail422();
            }
        }
        if (req.reasoning_effort.empty()) {
            if (const auto* re = ctk->find("reasoning_effort"); re && !re->is_null()) {
                if (re->is_string()) {
                    req.reasoning_effort = ascii_to_lower(*re->as_string());
                } else {
                    err = "'chat_template_kwargs.reasoning_effort' must be a string";
                    return fail422();
                }
            }
        }
    }
    if (!parse_sampling(root, req.sampling, err)) return fail422();
    return true;
}

bool parse_chat_json(std::string_view body,
                     const std::string& default_model,
                     size_t max_tokens_limit,
                     ChatCompletionRequest& req,
                     std::string& err,
                     int* out_status) {
    json::Value root;
    if (!json::parse(body, root, &err)) {
        if (out_status) *out_status = 400;
        return false;
    }
    return parse_chat_root(root, default_model, max_tokens_limit, req, err, out_status);
}

std::string build_model_object_json(const std::string& model_id,
                                    const std::string& model_root,
                                    int64_t created,
                                    size_t max_model_len) {
    std::string out;
    out.reserve(160 + model_id.size() + model_root.size());
    out.append("{\"id\":\"");
    json_escape_into(out, model_id);
    out.append("\",\"object\":\"model\",\"created\":");
    append_i64(out, created);
    out.append(",\"owned_by\":\"q4engine\",\"root\":\"");
    json_escape_into(out, model_root);
    out.append("\",\"parent\":null,\"max_model_len\":");
    append_u64(out, max_model_len);
    out.push_back('}');
    return out;
}

std::string build_completion_json(const std::string& model, const GenerationResult& res) {
    const size_t total = res.prompt_tokens + res.completion_tokens;
    std::string out;
    out.reserve(220 + res.id.size() + model.size() + res.text.size());
    out.append("{\"id\":\"");
    json_escape_into(out, res.id);
    out.append("\",\"object\":\"text_completion\",\"created\":");
    append_i64(out, res.created);
    out.append(",\"model\":\"");
    json_escape_into(out, model);
    out.append("\",\"choices\":[{\"index\":0,\"text\":\"");
    json_escape_into(out, res.text);
    out.append("\",\"finish_reason\":\"");
    json_escape_into(out, res.finish_reason);
    out.append("\"}],\"usage\":{\"prompt_tokens\":");
    append_u64(out, res.prompt_tokens);
    out.append(",\"completion_tokens\":");
    append_u64(out, res.completion_tokens);
    out.append(",\"total_tokens\":");
    append_u64(out, total);
    out.append("}}");
    return out;
}

std::string build_chat_json(const std::string& model, const GenerationResult& res) {
    const size_t total = res.prompt_tokens + res.completion_tokens;
    const bool has_tool_calls = !res.tool_calls.empty();
    std::string_view finish_reason = res.finish_reason.empty()
                                         ? std::string_view("stop")
                                         : std::string_view(res.finish_reason);
    if (has_tool_calls && finish_reason != "length") {
        finish_reason = "tool_calls";
    }
    std::string out;
    out.reserve(280 + res.id.size() + model.size() + res.text.size() + res.reasoning_text.size() +
                res.tool_calls.size() * 128);
    out.append("{\"id\":\"");
    json_escape_into(out, res.id);
    out.append("\",\"object\":\"chat.completion\",\"created\":");
    append_i64(out, res.created);
    out.append(",\"model\":\"");
    json_escape_into(out, model);
    out.append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (has_tool_calls && res.text.empty()) {
        out.append("null");
    } else {
        out.push_back('"');
        json_escape_into(out, res.text);
        out.push_back('"');
    }
    out.append(",\"reasoning_content\":");
    if (res.reasoning_text.empty()) {
        out.append("null");
    } else {
        out.push_back('"');
        json_escape_into(out, res.reasoning_text);
        out.push_back('"');
    }
    if (has_tool_calls) {
        out.append(",\"tool_calls\":[");
        for (size_t i = 0; i < res.tool_calls.size(); ++i) {
            if (i > 0) out.push_back(',');
            const auto& tc = res.tool_calls[i];
            const std::string_view tc_type =
                tc.type.empty() ? std::string_view("function") : std::string_view(tc.type);
            out.append("{\"id\":\"");
            json_escape_into(out, tc.id);
            out.append("\",\"type\":\"");
            json_escape_into(out, tc_type);
            out.append("\",\"function\":{\"name\":\"");
            json_escape_into(out, tc.name);
            out.append("\",\"arguments\":\"");
            json_escape_into(out, tc.arguments);
            out.append("\"}}");
        }
        out.push_back(']');
    }
    out.append("},\"finish_reason\":\"");
    json_escape_into(out, finish_reason);
    out.append("\"}],\"usage\":{\"prompt_tokens\":");
    append_u64(out, res.prompt_tokens);
    out.append(",\"completion_tokens\":");
    append_u64(out, res.completion_tokens);
    out.append(",\"total_tokens\":");
    append_u64(out, total);
    out.append("}}");
    return out;
}

void append_completion_chunk_prefix(std::string& dst,
                                    std::string_view id,
                                    int64_t created,
                                    std::string_view model) {
    dst.clear();
    dst.append("{\"id\":\"");
    json_escape_into(dst, id);
    dst.append("\",\"object\":\"text_completion\",\"created\":");
    append_i64(dst, created);
    dst.append(",\"model\":\"");
    json_escape_into(dst, model);
    dst.append("\",\"choices\":[{\"index\":0,\"text\":\"");
}

void append_chat_chunk_prefix(std::string& dst,
                              std::string_view id,
                              int64_t created,
                              std::string_view model) {
    dst.clear();
    dst.append("{\"id\":\"");
    json_escape_into(dst, id);
    dst.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
    append_i64(dst, created);
    dst.append(",\"model\":\"");
    json_escape_into(dst, model);
    dst.append("\",\"choices\":[{\"index\":0,\"delta\":{");
}

void append_usage_chunk_into(std::string& out,
                             std::string_view id,
                             const char* object_type,
                             int64_t created,
                             std::string_view model,
                             size_t prompt_tokens,
                             size_t completion_tokens,
                             std::optional<double> decode_ms) {
    const size_t total = prompt_tokens + completion_tokens;
    out.clear();
    out.append("{\"id\":\"");
    json_escape_into(out, id);
    out.append("\",\"object\":\"");
    out.append(object_type);
    out.append("\",\"created\":");
    append_i64(out, created);
    out.append(",\"model\":\"");
    json_escape_into(out, model);
    out.append("\",\"choices\":[],\"usage\":{\"prompt_tokens\":");
    append_u64(out, prompt_tokens);
    out.append(",\"completion_tokens\":");
    append_u64(out, completion_tokens);
    out.append(",\"total_tokens\":");
    append_u64(out, total);
    if (decode_ms) {
        bool first = false;
        append_json_kv_ms(out, first, "decode_ms", *decode_ms);
    }
    out.append("}}");
}

void append_chat_chunk_body(std::string& dst,
                            size_t prefix_len,
                            std::string_view content_delta,
                            std::string_view reasoning_delta,
                            std::string_view finish_reason,
                            const ToolCall* tool_call,
                            size_t tool_call_index) {
    dst.resize(prefix_len);
    bool need_comma = false;
    if (!reasoning_delta.empty()) {
        dst.append("\"reasoning_content\":\"");
        json_escape_into(dst, reasoning_delta);
        dst.push_back('"');
        need_comma = true;
    }
    if (!content_delta.empty()) {
        if (need_comma) dst.push_back(',');
        dst.append("\"content\":\"");
        json_escape_into(dst, content_delta);
        dst.push_back('"');
        need_comma = true;
    }
    if (tool_call != nullptr) {
        if (need_comma) dst.push_back(',');
        const std::string_view tc_type = tool_call->type.empty()
                                             ? std::string_view("function")
                                             : std::string_view(tool_call->type);
        dst.append("\"tool_calls\":[{\"index\":");
        append_u64(dst, tool_call_index);
        dst.append(",\"id\":\"");
        json_escape_into(dst, tool_call->id);
        dst.append("\",\"type\":\"");
        json_escape_into(dst, tc_type);
        dst.append("\",\"function\":{\"name\":\"");
        json_escape_into(dst, tool_call->name);
        dst.append("\",\"arguments\":\"");
        json_escape_into(dst, tool_call->arguments);
        dst.append("\"}}]");
    }
    if (finish_reason.empty()) {
        dst.append("},\"finish_reason\":null}]}");
    } else {
        dst.append("},\"finish_reason\":\"");
        json_escape_into(dst, finish_reason);
        dst.append("\"}]}");
    }
}

} // namespace http_detail

// -----------------------------------------------------------------------------
// Public helpers declared in server.hpp / chat_types.hpp
// -----------------------------------------------------------------------------

bool is_valid_utf8(std::string_view input) noexcept {
    return json::is_valid_utf8(input);
}

bool is_valid_json_object(std::string_view input) {
    json::Value val;
    std::string err;
    return json::parse(input, val, &err) && val.is_object();
}

bool constant_time_equals(std::string_view a, std::string_view b) noexcept {
    volatile uint8_t diff = (a.size() != b.size()) ? 1u : 0u;
    const size_t n = std::max(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const uint8_t ca = (i < a.size()) ? static_cast<uint8_t>(a[i]) : 0u;
        const uint8_t cb = (i < b.size()) ? static_cast<uint8_t>(b[i]) : 0u;
        diff = static_cast<uint8_t>(diff | (ca ^ cb));
    }
    return diff == 0u;
}

std::string_view HttpRequest::header(std::string_view key) const {
    if (key.size() <= 128) {
        char buf[128];
        for (size_t i = 0; i < key.size(); ++i) {
            const auto c = static_cast<unsigned char>(key[i]);
            buf[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c);
        }
        auto it = headers.find(std::string_view(buf, key.size()));
        return it == headers.end() ? std::string_view{} : std::string_view(it->second);
    }
    const std::string lower = http_detail::ascii_to_lower(key);
    auto it = headers.find(std::string_view(lower));
    return it == headers.end() ? std::string_view{} : std::string_view(it->second);
}

void json_escape_into(std::string& out, std::string_view input) {
    json::escape_string_into(out, input);
}

std::string json_escape(std::string_view input) {
    std::string out;
    out.reserve(input.size() + 8);
    json::escape_string_into(out, input);
    return out;
}

void json_escape_log_into(std::string& dst, std::string_view input) {
    const size_t n = input.size();
    if (n == 0) return;
    const char* data = input.data();
    size_t i = 0;
    size_t run_start = 0;

    auto advance_safe_ascii = [&]() noexcept {
        if constexpr (std::endian::native == std::endian::little) {
            while (i + 8 <= n) {
                uint64_t w = 0;
                std::memcpy(&w, data + i, 8);
                const uint64_t xq = w ^ 0x2222222222222222ULL;
                const uint64_t xb = w ^ 0x5C5C5C5C5C5C5C5CULL;
                const uint64_t stop =
                    (w & 0x8080808080808080ULL) |
                    ((w - 0x2020202020202020ULL) & 0x8080808080808080ULL) |
                    ((xq - 0x0101010101010101ULL) & ~xq & 0x8080808080808080ULL) |
                    ((xb - 0x0101010101010101ULL) & ~xb & 0x8080808080808080ULL);
                if (stop != 0) {
                    i += static_cast<size_t>(std::countr_zero(stop) >> 3);
                    return;
                }
                i += 8;
            }
        }
        while (i < n) {
            const auto c = static_cast<uint8_t>(data[i]);
            if (c >= 0x80u || http_detail::kJsonEscapeTable[c] != 0) return;
            ++i;
        }
    };

    advance_safe_ascii();
    if (i == n) {
        dst.append(data, n);
        return;
    }

    size_t wpos = dst.size();
    size_t cap = std::max(dst.capacity(), wpos + n + (n >> 3) + 16);
    dst.resize(cap);
    char* out_ptr = dst.data();

    auto ensure = [&](size_t need) {
        if (wpos + need <= cap) return;
        cap = std::max(cap * 2, wpos + need + 64);
        dst.resize(cap);
        out_ptr = dst.data();
    };

    while (i < n) {
        const auto c = static_cast<uint8_t>(data[i]);
        if (c < 0x80u) {
            const uint8_t kind = http_detail::kJsonEscapeTable[c];
            if (kind == 0) {
                ++i;
                advance_safe_ascii();
                continue;
            }
            const size_t seg = i - run_start;
            ensure(seg + 6);
            if (seg > 0) {
                std::memcpy(out_ptr + wpos, data + run_start, seg);
                wpos += seg;
            }
            switch (kind) {
                case 1: out_ptr[wpos++] = '\\'; out_ptr[wpos++] = '"'; break;
                case 2: out_ptr[wpos++] = '\\'; out_ptr[wpos++] = '\\'; break;
                case 3: out_ptr[wpos++] = '\\'; out_ptr[wpos++] = 'b'; break;
                case 4: out_ptr[wpos++] = '\\'; out_ptr[wpos++] = 'f'; break;
                case 5: out_ptr[wpos++] = '\\'; out_ptr[wpos++] = 'n'; break;
                case 6: out_ptr[wpos++] = '\\'; out_ptr[wpos++] = 'r'; break;
                case 7: out_ptr[wpos++] = '\\'; out_ptr[wpos++] = 't'; break;
                default: {
                    out_ptr[wpos++] = '\\';
                    out_ptr[wpos++] = 'u';
                    out_ptr[wpos++] = '0';
                    out_ptr[wpos++] = '0';
                    out_ptr[wpos++] = http_detail::kHexDigits[(c >> 4) & 0xFu];
                    out_ptr[wpos++] = http_detail::kHexDigits[c & 0xFu];
                    break;
                }
            }
            ++i;
            run_start = i;
            advance_safe_ascii();
            continue;
        }
        if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1 < n && (static_cast<uint8_t>(data[i + 1]) & 0xC0u) == 0x80u) {
                i += 2;
                advance_safe_ascii();
                continue;
            }
        } else if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 2 < n) {
                const auto b1 = static_cast<uint8_t>(data[i + 1]);
                const auto b2 = static_cast<uint8_t>(data[i + 2]);
                const bool b1_ok = (c == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                                 : (c == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                                : ((b1 & 0xC0u) == 0x80u);
                if (b1_ok && (b2 & 0xC0u) == 0x80u) {
                    i += 3;
                    advance_safe_ascii();
                    continue;
                }
            }
        } else if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 3 < n) {
                const auto b1 = static_cast<uint8_t>(data[i + 1]);
                const auto b2 = static_cast<uint8_t>(data[i + 2]);
                const auto b3 = static_cast<uint8_t>(data[i + 3]);
                const bool b1_ok = (c == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                                 : (c == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                                : ((b1 & 0xC0u) == 0x80u);
                if (b1_ok && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                    i += 4;
                    advance_safe_ascii();
                    continue;
                }
            }
        }
        const size_t seg = i - run_start;
        ensure(seg + 6);
        if (seg > 0) {
            std::memcpy(out_ptr + wpos, data + run_start, seg);
            wpos += seg;
        }
        std::memcpy(out_ptr + wpos, "\\ufffd", 6);
        wpos += 6;
        ++i;
        run_start = i;
        advance_safe_ascii();
    }
    if (run_start < n) {
        const size_t tail = n - run_start;
        ensure(tail);
        std::memcpy(out_ptr + wpos, data + run_start, tail);
        wpos += tail;
    }
    dst.resize(wpos);
}

bool parse_log_format(std::string_view value, LogFormat& out) noexcept {
    if (value == "text") {
        out = LogFormat::Text;
        return true;
    }
    if (value == "json") {
        out = LogFormat::Json;
        return true;
    }
    return false;
}

std::string_view log_format_name(LogFormat fmt) noexcept {
    return fmt == LogFormat::Json ? "json" : "text";
}

// Several requests can finish within one millisecond on the same worker.
static std::string_view current_log_timestamp() {
    using namespace std::chrono;
    struct Stamp {
        time_t second;
        milliseconds fraction;
        char text[32];
        size_t size;
    };
    static thread_local Stamp last{};
    const auto now = system_clock::now();
    const auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    const time_t tt = system_clock::to_time_t(now);
    if (last.size && last.second == tt && last.fraction == ms) {
        return {last.text, last.size};
    }
    std::tm utc{};
    gmtime_r(&tt, &utc);
    const int n = std::snprintf(last.text, sizeof(last.text), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                                utc.tm_year + 1900, utc.tm_mon + 1, utc.tm_mday,
                                utc.tm_hour, utc.tm_min, utc.tm_sec,
                                static_cast<int>(ms.count() < 0 ? 0 : ms.count()));
    if (n <= 0) {
        last.size = 0;
        return "1970-01-01T00:00:00.000Z";
    }
    last.size = static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(last.text) - 1)));
    last.second = tt;
    last.fraction = ms;
    return {last.text, last.size};
}

std::string format_log_timestamp_iso8601() {
    return std::string(current_log_timestamp());
}

std::string format_log_json(const LogRecord& rec, std::string_view ts) {
    using namespace http_detail;
    std::string out;
    out.reserve(256);
    out.push_back('{');
    bool first = true;
    if (ts.empty()) ts = current_log_timestamp();
    append_json_kv_str(out, first, "ts", ts);
    append_json_kv_str(out, first, "level", rec.level.empty() ? "info" : rec.level);
    append_json_kv_str(out, first, "event", rec.event.empty() ? "request" : rec.event);
    if (!rec.req_id.empty()) append_json_kv_str(out, first, "req_id", rec.req_id);
    if (!rec.peer.ip.empty()) {
        append_json_kv_str(out, first, "client_ip", rec.peer.ip);
        append_json_kv_u64(out, first, "client_port", rec.peer.port);
    }
    if (!rec.user_agent.empty()) append_json_kv_str(out, first, "user_agent", rec.user_agent);
    if (!rec.method.empty()) append_json_kv_str(out, first, "method", rec.method);
    if (!rec.path.empty()) append_json_kv_str(out, first, "path", rec.path);
    if (rec.status.has_value()) append_json_kv_i64(out, first, "status", *rec.status);
    if (rec.latency_ms.has_value()) append_json_kv_ms(out, first, "latency_ms", *rec.latency_ms);
    if (rec.queue_wait_ms) append_json_kv_ms(out, first, "queue_wait_ms", *rec.queue_wait_ms);
    if (rec.tokenize_ms) append_json_kv_ms(out, first, "tokenize_ms", *rec.tokenize_ms);
    if (rec.first_step_ms) append_json_kv_ms(out, first, "first_step_ms", *rec.first_step_ms);
    if (rec.first_token_callback_ms) {
        append_json_kv_ms(out, first, "first_token_callback_ms", *rec.first_token_callback_ms);
    }
    if (rec.ttft_ms) append_json_kv_ms(out, first, "ttft_ms", *rec.ttft_ms);
    if (rec.decode_tok_s) append_json_kv_ms(out, first, "decode_tok_s", *rec.decode_tok_s);
    if (rec.prompt_tokens.has_value()) append_json_kv_u64(out, first, "prompt_tokens", *rec.prompt_tokens);
    if (rec.completion_tokens.has_value()) {
        append_json_kv_u64(out, first, "completion_tokens", *rec.completion_tokens);
    }
    if (rec.prefix_matched.has_value()) {
        append_json_kv_u64(out, first, "prefix_matched", *rec.prefix_matched);
    }
    if (rec.prefill_recompute_tokens.has_value()) {
        append_json_kv_u64(out, first, "prefill_recompute_tokens", *rec.prefill_recompute_tokens);
    }
    if (!rec.finish_reason.empty()) {
        append_json_kv_str(out, first, "finish_reason", rec.finish_reason);
    }
    if (rec.stream.has_value()) append_json_kv_bool(out, first, "stream", *rec.stream);
    if (rec.tool_calls.has_value()) append_json_kv_u64(out, first, "tool_calls", *rec.tool_calls);
    if (!rec.error_type.empty()) append_json_kv_str(out, first, "error_type", rec.error_type);
    if (!rec.message.empty()) append_json_kv_str(out, first, "message", rec.message);
    out.push_back('}');
    return out;
}

void write_log_line(FILE* stream, std::string_view line) {
    if (stream == nullptr) return;
    // Append the newline before locking so ordinary stderr logs take one write.
    std::array<char, 1024> buf;
    const bool fits = line.size() < buf.size();
    if (fits) {
        if (!line.empty()) std::memcpy(buf.data(), line.data(), line.size());
        buf[line.size()] = '\n';
    }
    std::mutex& mu = (stream == stdout) ? http_detail::g_log_stdout_mu : http_detail::g_log_stderr_mu;
    std::lock_guard<std::mutex> lock(mu);
    if (fits) {
        std::fwrite(buf.data(), 1, line.size() + 1, stream);
    } else {
        std::fwrite(line.data(), 1, line.size(), stream);
        std::fputc('\n', stream);
    }
    std::fflush(stream);
}

bool parse_qwen4_tool_call_body(std::string_view body,
                                 const std::vector<ToolDefinition>& tools,
                                 ToolCall& out) {
    out = ToolCall{};
    std::string norm;
    norm.reserve(body.size());
    for (size_t i = 0; i < body.size(); ++i) {
        if (body[i] == '\r' && i + 1 < body.size() && body[i + 1] == '\n') {
            norm.push_back('\n');
            ++i;
        } else {
            norm.push_back(body[i]);
        }
    }

    std::string_view s(norm);
    if (!s.empty() && s.front() == '\n') s.remove_prefix(1);
    if (!s.empty() && s.back() == '\n') s.remove_suffix(1);

    static constexpr std::string_view kFnOpen = "<function=";
    static constexpr std::string_view kFnClose = "</function>";
    static constexpr std::string_view kParamOpen = "<parameter=";
    static constexpr std::string_view kParamClose = "\n</parameter>";

    if (!s.starts_with(kFnOpen)) return false;
    const size_t name_start = kFnOpen.size();
    size_t name_end = s.find(">\n", name_start);
    size_t body_start = 0;
    if (name_end != std::string_view::npos) {
        body_start = name_end + 2;
    } else {
        name_end = s.find('>', name_start);
        if (name_end == std::string_view::npos) return false;
        body_start = name_end + 1;
        if (s.substr(body_start) != kFnClose) return false;
    }

    const std::string_view raw_name = http_detail::trim_ws(s.substr(name_start, name_end - name_start));
    if (raw_name.empty()) return false;

    if (!s.ends_with(kFnClose)) return false;
    const size_t body_end = s.size() - kFnClose.size();
    if (body_end < body_start) return false;

    std::string_view params_body = s.substr(body_start, body_end - body_start);

    const std::unordered_map<std::string, std::string>* param_types = nullptr;
    for (const auto& t : tools) {
        if (t.name == raw_name) {
            param_types = &t.param_types;
            break;
        }
    }

    static constexpr std::string_view kParamCloseBare = "</parameter>";
    json::Value::Object args_obj;
    size_t pos = 0;
    while (pos < params_body.size()) {
        while (pos < params_body.size() && params_body[pos] == '\n') ++pos;
        if (pos >= params_body.size()) break;
        if (!params_body.substr(pos).starts_with(kParamOpen)) {
            return false;
        }
        const size_t key_start = pos + kParamOpen.size();
        const size_t key_end = params_body.find(">\n", key_start);
        if (key_end == std::string_view::npos) return false;
        const std::string key(params_body.substr(key_start, key_end - key_start));
        const size_t val_start = key_end + 2;

        std::string_view raw_val;
        size_t next_pos = std::string_view::npos;
        if (params_body.substr(val_start).starts_with(kParamCloseBare)) {
            const size_t after = val_start + kParamCloseBare.size();
            if (after == params_body.size() || params_body[after] == '\n') {
                raw_val = std::string_view{};
                next_pos = after;
            }
        }

        if (next_pos == std::string_view::npos) {
            size_t close_pos = std::string_view::npos;
            size_t search = val_start;
            while (search <= params_body.size()) {
                const size_t candidate = params_body.find(kParamClose, search);
                if (candidate == std::string_view::npos) break;
                const size_t after = candidate + kParamClose.size();
                if (after == params_body.size() || params_body[after] == '\n') {
                    close_pos = candidate;
                    next_pos = after;
                    break;
                }
                search = candidate + 1;
            }
            if (close_pos == std::string_view::npos) return false;
            raw_val = params_body.substr(val_start, close_pos - val_start);
        }

        std::string_view kind;
        if (param_types) {
            if (auto it = param_types->find(key); it != param_types->end()) {
                kind = it->second;
            }
        }
        json::Value::upsert(args_obj, key, http_detail::coerce_parameter_value(raw_val, kind));
        pos = next_pos;
    }

    out.type = "function";
    out.name = std::string(raw_name);
    out.arguments = json::dump(json::Value(std::move(args_obj)));
    return true;
}

bool extract_json_object_param_pairs(std::string_view args_json,
                                     std::vector<std::pair<std::string, std::string>>& out) {
    out.clear();
    const std::string_view s = http_detail::trim_ws(args_json);
    if (s.empty()) {
        return true;
    }
    json::Value val;
    std::string err;
    if (!json::parse(s, val, &err) || !val.is_object()) {
        return false;
    }
    const auto* obj = val.as_object();
    out.reserve(obj->size());
    for (const auto& [k, v] : *obj) {
        if (const auto* str = v.as_string()) {
            out.emplace_back(k, *str);
        } else {
            out.emplace_back(k, json::dump(v));
        }
    }
    return true;
}

bool load_generation_config_sampling(const std::string& model_dir,
                                     SamplingParams& out,
                                     std::string* error) {
    const std::filesystem::path cfg_path =
        std::filesystem::path(model_dir) / "generation_config.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(cfg_path, ec)) {
        if (error) *error = "generation_config.json not found: " + cfg_path.string();
        return false;
    }
    const auto fsize = std::filesystem::file_size(cfg_path, ec);
    if (ec || fsize > 1024ULL * 1024ULL) {
        if (error) *error = "generation_config.json unreadable or too large: " + cfg_path.string();
        return false;
    }
    std::ifstream ifs(cfg_path, std::ios::binary);
    if (!ifs) {
        if (error) *error = "failed to open generation_config.json: " + cfg_path.string();
        return false;
    }
    std::string content;
    content.resize(static_cast<size_t>(fsize));
    if (fsize > 0 && !ifs.read(content.data(), static_cast<std::streamsize>(fsize))) {
        if (error) *error = "failed to read generation_config.json: " + cfg_path.string();
        return false;
    }

    json::Value root;
    std::string parse_err;
    if (!json::parse(content, root, &parse_err)) {
        if (error) *error = "invalid generation_config.json: " + parse_err;
        return false;
    }
    if (!root.is_object()) {
        if (error) *error = "generation_config.json root must be a JSON object";
        return false;
    }

    SamplingParams next = out;
    if (const auto* v = root.find("temperature")) {
        if (auto d = v->to_double(); d && std::isfinite(*d)) next.temperature = *d;
    }
    if (const auto* v = root.find("top_p")) {
        if (auto d = v->to_double(); d && std::isfinite(*d)) next.top_p = *d;
    }
    if (const auto* v = root.find("top_k")) {
        if (auto i = v->to_int()) next.top_k = *i;
    }
    if (const auto* v = root.find("repetition_penalty")) {
        if (auto d = v->to_double(); d && std::isfinite(*d)) next.repetition_penalty = *d;
    }
    if (const auto* v = root.find("frequency_penalty")) {
        if (auto d = v->to_double(); d && std::isfinite(*d)) next.frequency_penalty = *d;
    }
    if (const auto* v = root.find("presence_penalty")) {
        if (auto d = v->to_double(); d && std::isfinite(*d)) next.presence_penalty = *d;
    }
    if (const auto* v = root.find("do_sample")) {
        if (const auto* b = v->as_bool(); b && !*b) next.temperature = 0.0;
    }

    out = std::move(next);
    return true;
}

bool parse_http_request(std::string_view raw, HttpRequest& out, std::string& error) {
    out = HttpRequest{};
    const size_t header_end = raw.find("\r\n\r\n");
    if (header_end == std::string_view::npos) {
        error = "incomplete HTTP header block";
        return false;
    }
    const std::string_view head = raw.substr(0, header_end);
    const std::string_view rest = raw.substr(header_end + 4);
    if (http_detail::parse_http_headers_strict(head, out, error) != 0) {
        return false;
    }

    const std::string_view cl = out.header("content-length");
    const std::string_view te = out.header("transfer-encoding");
    if (!cl.empty() && !te.empty()) {
        error = "conflicting Content-Length and Transfer-Encoding headers";
        return false;
    }
    bool is_chunked = false;
    if (!te.empty()) {
        bool saw_chunked = false;
        size_t tpos = 0;
        while (tpos <= te.size()) {
            const size_t comma = te.find(',', tpos);
            const std::string_view raw_tok =
                (comma == std::string_view::npos) ? te.substr(tpos) : te.substr(tpos, comma - tpos);
            const std::string_view tok = http_detail::trim_ows(raw_tok);
            if (tok.empty() || saw_chunked) {
                error = "invalid Transfer-Encoding header";
                return false;
            }
            if (http_detail::ascii_iequals(tok, "chunked")) {
                saw_chunked = true;
                is_chunked = true;
            } else if (!http_detail::ascii_iequals(tok, "identity")) {
                error = "unsupported Transfer-Encoding";
                return false;
            }
            if (comma == std::string_view::npos) break;
            tpos = comma + 1;
        }
    }
    if (!cl.empty()) {
        size_t content_len = 0;
        auto [p, ec] = std::from_chars(cl.data(), cl.data() + cl.size(), content_len);
        if (ec != std::errc{} || p != cl.data() + cl.size()) {
            error = "invalid Content-Length header";
            return false;
        }
        if (rest.size() < content_len) {
            error = "incomplete HTTP body";
            return false;
        }
        out.body.assign(rest.data(), content_len);
    } else if (is_chunked) {
        http_detail::ChunkedDecoder dec;
        const int rc = dec.advance(rest, 0, out.body,
                                   std::numeric_limits<size_t>::max() / 2, 65536);
        if (rc != 1) {
            error = "incomplete or malformed chunked body";
            return false;
        }
    } else {
        // RFC 9112 §6.3: request with neither Content-Length nor Transfer-Encoding has 0-length body.
        out.body.clear();
    }
    return true;
}

bool should_keep_alive_http(const HttpRequest& req,
                            const HttpServerConfig& cfg,
                            size_t requests_served_on_conn,
                            bool shutting_down) noexcept {
    if (!cfg.enable_keep_alive || shutting_down ||
        requests_served_on_conn >= cfg.keep_alive_max_requests) {
        return false;
    }
    if (req.version != "HTTP/1.1") {
        return false;
    }
    const auto it = req.headers.find(std::string_view("connection"));
    if (it != req.headers.end() &&
        http_detail::has_header_token_ci(it->second, "close")) {
        return false;
    }
    return true;
}

std::string format_http_response(const HttpResponse& response) {
    const size_t content_length =
        response.content_length_override.has_value()
            ? *response.content_length_override
            : response.body.size();
    bool has_acao = false;
    for (const auto& [k, v] : response.extra_headers) {
        if (http_detail::ascii_iequals(k, "access-control-allow-origin")) {
            has_acao = true;
            break;
        }
    }
    const bool include_body = !response.content_length_override.has_value() && response.status_code != 204;
    std::string out;
    out.reserve(192 + (include_body ? response.body.size() : 0));
    out.append("HTTP/1.1 ");
    http_detail::append_i64(out, response.status_code);
    out.push_back(' ');
    out.append(response.status_text);
    out.append("\r\n");
    if (response.status_code != 204) {
        out.append("Content-Type: ");
        out.append(response.content_type);
        out.append("\r\nContent-Length: ");
        http_detail::append_u64(out, content_length);
        out.append("\r\n");
    }
    if (!has_acao && response.default_cors_wildcard) {
        out.append("Access-Control-Allow-Origin: *\r\n");
    }
    if (response.keep_alive) {
        out.append("Connection: keep-alive\r\nKeep-Alive: timeout=");
        http_detail::append_u64(out, response.keep_alive_timeout_seconds);
        out.append(", max=");
        http_detail::append_u64(out, response.keep_alive_max_requests);
        out.append("\r\n");
    } else {
        out.append("Connection: close\r\n");
    }
    for (const auto& [k, v] : response.extra_headers) {
        out.append(k);
        out.append(": ");
        out.append(v);
        out.append("\r\n");
    }
    out.append("\r\n");
    if (include_body) {
        out.append(response.body);
    }
    return out;
}

std::string format_sse_event(std::string_view data, std::string_view event) {
    std::string out;
    out.reserve(data.size() + event.size() + 32);
    if (!event.empty()) {
        out.append("event: ", 7);
        out.append(event);
        out.push_back('\n');
    }
    size_t pos = 0;
    for (;;) {
        const size_t nl = data.find('\n', pos);
        out.append("data: ", 6);
        if (nl == std::string_view::npos) {
            out.append(data.data() + pos, data.size() - pos);
            out.append("\n\n", 2);
            break;
        }
        out.append(data.data() + pos, nl - pos);
        out.push_back('\n');
        pos = nl + 1;
    }
    return out;
}

// -----------------------------------------------------------------------------
// SseWriter
// -----------------------------------------------------------------------------

SseWriter::SseWriter(SendFn send_fn, bool chunked_transfer)
    : send_fn_(std::move(send_fn)), chunked_transfer_(chunked_transfer) {
    scratch_.reserve(1024);
}

void SseWriter::set_cors_origin(std::string origin) {
    cors_origin_ = std::move(origin);
}

void SseWriter::add_header(std::string name, std::string value) {
    extra_headers_.emplace_back(std::move(name), std::move(value));
}

bool SseWriter::write_raw(std::string_view data) {
    if (!ok_) return false;
    if (!send_fn_ || !send_fn_(data)) {
        ok_ = false;
        return false;
    }
    return true;
}

bool SseWriter::send_headers(int status_code, std::string_view status_text) {
    if (headers_sent_) return ok_;
    scratch_.clear();
    scratch_.append("HTTP/1.1 ");
    http_detail::append_i64(scratch_, status_code);
    scratch_.push_back(' ');
    scratch_.append(status_text);
    scratch_.append(
        "\r\nContent-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n");
    if (!cors_origin_.empty()) {
        scratch_.append("Access-Control-Allow-Origin: ");
        scratch_.append(cors_origin_);
        scratch_.append("\r\n");
    }
    for (const auto& [k, v] : extra_headers_) {
        scratch_.append(k);
        scratch_.append(": ");
        scratch_.append(v);
        scratch_.append("\r\n");
    }
    scratch_.append("Connection: close\r\n");
    if (chunked_transfer_) {
        scratch_.append("Transfer-Encoding: chunked\r\n");
    }
    scratch_.append("\r\n");
    headers_sent_ = true;
    return write_raw(scratch_);
}

bool SseWriter::send_data(std::string_view json_payload, std::string_view event) {
    if (!headers_sent_ && !send_headers()) return false;
    static constexpr size_t kChunkPrefixPad = 20;
    const size_t start_off = chunked_transfer_ ? kChunkPrefixPad : 0;
    const size_t needed = start_off + event.size() + json_payload.size() + 32;
    if (scratch_.capacity() < needed) {
        scratch_.reserve(needed);
    }
    scratch_.resize(start_off);

    if (!event.empty()) {
        scratch_.append("event: ", 7);
        scratch_.append(event);
        scratch_.push_back('\n');
    }
    if (json_payload.find('\n') == std::string_view::npos) {
        scratch_.append("data: ", 6);
        scratch_.append(json_payload);
        scratch_.append("\n\n", 2);
    } else {
        size_t pos = 0;
        for (;;) {
            const size_t nl = json_payload.find('\n', pos);
            scratch_.append("data: ", 6);
            if (nl == std::string_view::npos) {
                scratch_.append(json_payload.substr(pos));
                scratch_.append("\n\n", 2);
                break;
            }
            scratch_.append(json_payload.substr(pos, nl - pos));
            scratch_.push_back('\n');
            pos = nl + 1;
        }
    }

    if (!chunked_transfer_) {
        return write_raw(scratch_);
    }

    const size_t body_len = scratch_.size() - kChunkPrefixPad;
    char len_buf[20];
    auto [p, ec] = std::to_chars(len_buf, len_buf + 16, body_len, 16);
    if (ec != std::errc{}) {
        ok_ = false;
        return false;
    }
    *p++ = '\r';
    *p++ = '\n';
    const size_t hdr_len = static_cast<size_t>(p - len_buf);
    const size_t frame_start = kChunkPrefixPad - hdr_len;
    std::memcpy(scratch_.data() + frame_start, len_buf, hdr_len);
    scratch_.append("\r\n", 2);
    return write_raw(std::string_view(scratch_.data() + frame_start,
                                      hdr_len + body_len + 2));
}

bool SseWriter::send_done() {
    if (finished_) return ok_;
    finished_ = true;
    if (!send_data("[DONE]")) return false;
    if (chunked_transfer_) {
        return write_raw("0\r\n\r\n");
    }
    return true;
}

} // namespace q4::engine
