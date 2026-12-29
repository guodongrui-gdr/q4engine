#include "engine/core/cuda_raii.hpp"
#include "engine/core/fast_loader.hpp"
#include "engine/core/json.hpp"
#include "engine/core/sampling.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__unix__)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

using q4::test::ScopedTempDir;

#define CHECK(expr) Q4_TEST_CHECK(expr)

void write_safetensors_shard(const std::filesystem::path& file_path,
                             std::string_view tensor_name,
                             std::span<const std::byte> payload) {
    const std::string header =
        std::string("{\"") + std::string(tensor_name) +
        "\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(payload.size()) +
        "],\"data_offsets\":[0," + std::to_string(payload.size()) + "]}}";
    const uint64_t header_len = static_cast<uint64_t>(header.size());
    std::ofstream ofs(file_path, std::ios::binary | std::ios::trunc);
    CHECK(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (!payload.empty()) {
        ofs.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
    ofs.close();
    CHECK(ofs.good());
}

void test_json_types_and_int64_precision() {
    using namespace q4::engine::json;

    const std::string_view src =
        R"({
            "null_v": null,
            "bool_t": true,
            "bool_f": false,
            "zero": 0,
            "neg_zero": -0,
            "big_pos": 9007199254740993,
            "i64_max": 9223372036854775807,
            "i64_min": -9223372036854775808,
            "overflow_i64": 18446744073709551615,
            "dbl": -3.125e2,
            "str": "hello",
            "arr": [1, "two", false, null],
            "obj": {"k1": 10, "k2": 20}
        })";

    Value root;
    std::string err;
    CHECK(parse(src, root, &err));
    CHECK(err.empty());
    CHECK(root.is_object());
    CHECK(root.type() == Type::Object);
    CHECK(root.contains("big_pos"));
    CHECK(!root.contains("missing_key"));

    // Preserve insertion order.
    const auto* obj = root.as_object();
    CHECK(obj != nullptr && obj->size() == 13);
    CHECK((*obj)[0].first == "null_v");
    CHECK((*obj)[5].first == "big_pos");
    CHECK((*obj)[12].first == "obj");

    CHECK(root.find("null_v")->is_null());
    CHECK(root.find("bool_t")->as_bool() != nullptr && *root.find("bool_t")->as_bool() == true);
    CHECK(root.find("bool_f")->as_bool() != nullptr && *root.find("bool_f")->as_bool() == false);
    CHECK(root.find("zero")->as_int() != nullptr && *root.find("zero")->as_int() == 0);
    CHECK(root.find("neg_zero")->as_int() != nullptr && *root.find("neg_zero")->as_int() == 0);

    // Exact int64 precision beyond 2^53 (9007199254740992).
    const Value* big_pos = root.find("big_pos");
    CHECK(big_pos != nullptr && big_pos->is_int());
    CHECK(*big_pos->as_int() == 9007199254740993LL);
    CHECK(big_pos->as_double() == nullptr);
    CHECK(big_pos->to_int() == 9007199254740993LL);

    const Value* i64_max = root.find("i64_max");
    CHECK(i64_max != nullptr && i64_max->is_int());
    CHECK(*i64_max->as_int() == std::numeric_limits<int64_t>::max());

    const Value* i64_min = root.find("i64_min");
    CHECK(i64_min != nullptr && i64_min->is_int());
    CHECK(*i64_min->as_int() == std::numeric_limits<int64_t>::min());

    // Numbers outside signed int64 fall back to Double.
    const Value* ov = root.find("overflow_i64");
    CHECK(ov != nullptr && ov->is_double() && ov->is_number());
    CHECK(!ov->to_int().has_value());

    const Value* dbl = root.find("dbl");
    CHECK(dbl != nullptr && dbl->is_double() && std::abs(*dbl->as_double() - (-312.5)) < 1e-12);
    CHECK(dbl->to_double().has_value() && std::abs(*dbl->to_double() - (-312.5)) < 1e-12);

    const Value* str = root.find("str");
    CHECK(str != nullptr && str->is_string() && *str->as_string() == "hello");

    const Value* arr = root.find("arr");
    CHECK(arr != nullptr && arr->is_array() && arr->as_array()->size() == 4);
    CHECK((*arr->as_array())[0].as_int() != nullptr && *(*arr->as_array())[0].as_int() == 1);

    // Round-trip compact dump preserves int64 > 2^53 and order.
    const std::string dumped = dump(root);
    CHECK(dumped.find("\"big_pos\":9007199254740993") != std::string::npos);
    CHECK(dumped.find("\"i64_max\":9223372036854775807") != std::string::npos);
    CHECK(dumped.find("\"i64_min\":-9223372036854775808") != std::string::npos);

    Value reparsed;
    CHECK(parse(dumped, reparsed, &err));
    CHECK(reparsed == root);

    // Spaced dump check.
    const Value* nested = root.find("obj");
    CHECK(nested != nullptr);
    CHECK(dump(*nested, /*spaced=*/false) == R"({"k1":10,"k2":20})");
    CHECK(dump(*nested, /*spaced=*/true) == R"({"k1": 10, "k2": 20})");
}

void test_json_surrogates_and_escaping() {
    using namespace q4::engine::json;

    // Surrogate pairs: U+1F600 (grinning face) and U+1D11E (musical G clef),
    // plus BMP escapes, embedded NUL, and standard JSON escapes.
    const std::string_view src =
        R"(["\uD83D\uDE00","\uD834\uDD1E","\u0041\u00e9\u4E2D","a\u0000b","\"\\\/\b\f\n\r\t"])";
    Value arr;
    std::string err;
    CHECK(parse(src, arr, &err));
    CHECK(arr.is_array() && arr.as_array()->size() == 5);

    const auto& v = *arr.as_array();
    CHECK(*v[0].as_string() == std::string("\xF0\x9F\x98\x80", 4));
    CHECK(*v[1].as_string() == std::string("\xF0\x9D\x84\x9E", 4));
    CHECK(*v[2].as_string() == std::string("A\xC3\xA9\xE4\xB8\xAD"));
    CHECK(*v[3].as_string() == std::string("a\0b", 3));
    CHECK(*v[4].as_string() == std::string("\"\\/\b\f\n\r\t"));

    // Escape and round-trip including embedded NUL and control characters.
    const std::string raw_ctrl = std::string("hi\x01\x1f\"\\\b\f\n\r\t") + std::string("\0", 1);
    const std::string esc = escape_string(raw_ctrl);
    CHECK(esc == R"(hi\u0001\u001f\"\\\b\f\n\r\t\u0000)");

    Value round;
    CHECK(parse(dump(arr), round, &err));
    CHECK(round == arr);

    // Reject invalid surrogates.
    for (const char* bad : {
             R"("\uD800")",
             R"("\uD800\u0041")",
             R"("\uD800x")",
             R"("\uDC00")",
             R"("\uDFFF\uD800")",
             R"("\u123")",
             R"("\u123G")"}) {
        Value out;
        std::string perr;
        CHECK(!parse(bad, out, &perr));
        CHECK(!perr.empty());
    }
}

void test_json_string_scan_boundaries() {
    using namespace q4::engine::json;

    auto check_string = [](std::string_view input, const std::string& expected) {
        Value decoded, round;
        CHECK(parse(input, decoded));
        CHECK(decoded.is_string() && *decoded.as_string() == expected);
        CHECK(parse(dump(decoded), round));
        CHECK(round == decoded);
    };
    auto reject = [](std::string_view input) {
        Value out;
        std::string err;
        CHECK(!parse(input, out, &err));
        CHECK(!err.empty());
    };

    // Move the closing quote, escape or control byte across common scan widths.
    for (size_t n : {0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 4095, 4096, 4097}) {
        const std::string pad(n, 'a');
        const std::string prefix = "\"" + pad;
        const std::string quoted = prefix + '"';
        check_string(quoted, pad);
        check_string(prefix + R"(\"\\中文\n\uD83D\uDE80尾)" + pad + '"',
                     pad + "\"\\中文\n🚀尾" + pad);

        // A quote outside the input view must not terminate the string.
        reject(std::string_view(quoted).substr(0, quoted.size() - 1));
        reject(prefix + '\\');
        reject(prefix + R"(\")");
        reject(prefix + R"(\uD83D\uDE8")");

        for (int byte = 0; byte < 0x20; ++byte) {
            const char control = static_cast<char>(byte);
            reject(prefix + control + "tail\"");
            reject(prefix + R"(\n)" + pad + control + '"');
            const std::string raw = pad + control + "tail";
            check_string(dump(Value(raw)), raw);
        }
    }
}

void test_json_depth_duplicates_and_large_object_index() {
    using namespace q4::engine::json;

    // Depth limit: max_depth = 4 allows 4 levels, rejects 5 levels (even when empty).
    Value out;
    std::string err;
    CHECK(parse("[[[[1]]]]", out, &err, /*max_depth=*/4));
    CHECK(!parse("[[[[[1]]]]]", out, &err, /*max_depth=*/4));
    CHECK(err.find("depth") != std::string::npos);
    CHECK(!parse("[[[[[]]]]]", out, &err, /*max_depth=*/4));
    CHECK(parse(R"({"a":{"b":{"c":{"d":1}}}})", out, &err, /*max_depth=*/4));
    CHECK(!parse(R"({"a":{"b":{"c":{"d":{"e":1}}}}})", out, &err, /*max_depth=*/4));

    // Duplicate keys: default overwrites in-place preserving order; strict rejects.
    CHECK(parse(R"({"a":1,"b":2,"a":3})", out, &err, 128, /*reject_duplicate_keys=*/false));
    CHECK(out.as_object()->size() == 2);
    CHECK((*out.as_object())[0].first == "a" && *(*out.as_object())[0].second.as_int() == 3);
    CHECK((*out.as_object())[1].first == "b" && *(*out.as_object())[1].second.as_int() == 2);

    err.clear();
    CHECK(!parse(R"({"a":1,"b":2,"a":3})", out, &err, 128, /*reject_duplicate_keys=*/true));
    CHECK(err.find("duplicate") != std::string::npos);

    // Large object (>= 16 keys) exercises lazy O(1) hash index + order preservation + set().
    Value large = Value::make_object();
    for (int i = 0; i < 128; ++i) {
        large.set("key_" + std::to_string(i), Value(static_cast<int64_t>(i * 10)));
    }
    for (int i = 0; i < 128; ++i) {
        const std::string k = "key_" + std::to_string(i);
        CHECK(large.contains(k));
        const Value* v = large.find(k);
        CHECK(v != nullptr && v->as_int() != nullptr && *v->as_int() == i * 10);
    }
    CHECK(!large.contains("key_999"));

    // Update existing key in-place and add new key after index is built.
    large.set("key_42", Value(9999));
    large.set("key_extra", Value("ok"));
    CHECK(*large.find("key_42")->as_int() == 9999);
    CHECK(*large.find("key_extra")->as_string() == "ok");
    CHECK((*large.as_object())[42].first == "key_42");
    CHECK((*large.as_object())[128].first == "key_extra");

    // Round-trip large object via dump -> parse.
    Value reparsed;
    CHECK(parse(dump(large), reparsed, &err, 128, /*reject_duplicate_keys=*/true));
    CHECK(reparsed == large);
    CHECK(*reparsed.find("key_42")->as_int() == 9999);
}

void test_json_malformed_inputs() {
    using namespace q4::engine::json;

    const char* bad_inputs[] = {
        "",
        "   \t\r\n  ",
        "123 456",
        "true false",
        "{} []",
        "null,",
        "[1,]",
        R"({"a":1,})",
        "01",
        "-01",
        "+1",
        ".5",
        "1.",
        "1e",
        "1e+",
        "1e-",
        "1e400",
        "NaN",
        "Infinity",
        "tru",
        "fals",
        "nul",
        "\"unterminated",
        "\"raw\nnewline\"",
        "\"raw\tcontrol\"",
        R"("\x41")",
        R"("\a")",
        "[1 2]",
        "{1:2}",
        R"({"a" 1})",
        R"({"a":)",
        "[1,2",
        "{\"a\":1",
    };

    for (const char* src : bad_inputs) {
        Value out;
        std::string err;
        CHECK(!parse(src, out, &err));
        CHECK(!err.empty());
    }
}

void test_json_concurrent_const_find() {
    using namespace q4::engine::json;

    constexpr int kNumKeys = 96;
    std::string src = "{";
    for (int i = 0; i < kNumKeys; ++i) {
        if (i > 0) src.push_back(',');
        src += "\"key_" + std::to_string(i) + "\":";
        switch (i % 4) {
            case 0:
                src += std::to_string(static_cast<int64_t>(i) * 1000003LL + 9007199254740993LL);
                break;
            case 1:
                src += "\"val_" + std::to_string(i) + "\"";
                break;
            case 2:
                src += ((i % 8) == 2) ? "true" : "false";
                break;
            case 3:
                src += "{\"id\":" + std::to_string(i) + ",\"tag\":\"nested_" + std::to_string(i) +
                       "\"}";
                break;
        }
    }
    src.push_back('}');

    Value parsed;
    std::string err;
    CHECK(parse(src, parsed, &err, 128, /*reject_duplicate_keys=*/true));
    CHECK(err.empty());
    const Value root = std::move(parsed);
    CHECK(root.is_object() && root.as_object()->size() == static_cast<size_t>(kNumKeys));

    constexpr int kThreads = 8;
    constexpr int kItersPerThread = 4000;
    std::atomic<bool> failed{false};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);

    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&root, &failed, t]() {
            for (int iter = 0; iter < kItersPerThread; ++iter) {
                const int idx = (t * 17 + iter) % kNumKeys;
                const std::string key = "key_" + std::to_string(idx);
                if (!root.contains(key)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                const Value* v = root.find(key);
                if (v == nullptr) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                switch (idx % 4) {
                    case 0: {
                        const int64_t expected =
                            static_cast<int64_t>(idx) * 1000003LL + 9007199254740993LL;
                        if (v->as_int() == nullptr || *v->as_int() != expected) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        break;
                    }
                    case 1: {
                        const std::string expected = "val_" + std::to_string(idx);
                        if (v->as_string() == nullptr || *v->as_string() != expected) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        break;
                    }
                    case 2: {
                        const bool expected = ((idx % 8) == 2);
                        if (v->as_bool() == nullptr || *v->as_bool() != expected) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        break;
                    }
                    case 3: {
                        const Value* id_v = v->find("id");
                        const Value* tag_v = v->find("tag");
                        if (id_v == nullptr || id_v->as_int() == nullptr ||
                            *id_v->as_int() != idx || tag_v == nullptr ||
                            tag_v->as_string() == nullptr ||
                            *tag_v->as_string() != ("nested_" + std::to_string(idx)) ||
                            v->contains("nope")) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        break;
                    }
                }

                const std::string miss_key = "missing_" + std::to_string((t * 31 + iter) % 128);
                if (root.contains(miss_key) || root.find(miss_key) != nullptr) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        });
    }

    for (auto& th : threads) {
        th.join();
    }
    CHECK(!failed.load());
}

void test_json_invalid_utf8_and_prng_fuzz() {
    using namespace q4::engine::json;

    // 1. Raw invalid UTF-8 byte sequences (inside strings and at top level).
    const std::vector<std::string> invalid_utf8_seqs = {
        std::string("\xC0\xAF", 2),         // 2-byte overlong '/'
        std::string("\xE0\x80\xAF", 3),     // 3-byte overlong '/'
        std::string("\xF0\x80\x80\xAF", 4), // 4-byte overlong '/'
        std::string("\x80", 1),             // lone continuation byte
        std::string("\xBF", 1),             // lone continuation byte
        std::string("\xC2", 1),             // truncated 2-byte sequence
        std::string("\xE4\xB8", 2),         // truncated 3-byte sequence
        std::string("\xF0\x9F\x9A", 3),     // truncated 4-byte sequence
        std::string("\xED\xA0\x80", 3),     // UTF-8 encoded high surrogate U+D800
        std::string("\xED\xBF\xBF", 3),     // UTF-8 encoded low surrogate U+DFFF
        std::string("\xF4\x90\x80\x80", 4), // beyond U+10FFFF (U+110000)
        std::string("\xFE", 1),             // illegal byte 0xFE
        std::string("\xFF", 1),             // illegal byte 0xFF
    };

    for (const std::string& bad_seq : invalid_utf8_seqs) {
        CHECK(!is_valid_utf8(bad_seq));

        const std::vector<std::string> cases = {
            std::string("\"") + bad_seq + "\"",
            std::string("{\"k\":\"pre") + bad_seq + "post\"}",
            bad_seq,
            std::string("{}") + bad_seq,
            bad_seq + "123",
        };
        for (const std::string& input : cases) {
            Value out;
            std::string err;
            CHECK(!parse(input, out, &err));
            CHECK(!err.empty());
        }
    }

    // 2. Deterministic PRNG fuzz: 500 malformed/mutated inputs must never crash or throw.
    std::mt19937_64 rng(0x5134F02212345678ULL);
    const std::vector<std::string> seed_corpus = {
        R"({"a":1,"b":[true,false,null,"hi\n\u4e2d"],"c":-3.5e2})",
        R"([1,2,3,{"x":"y","z":-9223372036854775808}])",
        R"("hello\uD83D\uDE00world\u0000")",
        R"({"nested":{"deep":{"k":9007199254740993}}})",
        R"([0,-0,1e-10,-99.25,[]])",
    };
    const std::vector<std::string> token_snips = {
        "\"", "\\", "{", "}", "[", "]", ":", ",", "\\u", "\\uD800", "e+", "00", "-", "null",
        std::string("\xFF", 1), std::string("\x00", 1), std::string("\xED\xA0\x80", 3),
    };

    for (int iter = 0; iter < 500; ++iter) {
        std::string s = seed_corpus[static_cast<size_t>(rng() % seed_corpus.size())];
        const int mutations = 1 + static_cast<int>(rng() % 5u);
        for (int m = 0; m < mutations; ++m) {
            const uint64_t op = rng() % 5u;
            if (op == 0 && !s.empty()) {
                // Random truncation or erase.
                const size_t pos = static_cast<size_t>(rng() % s.size());
                const size_t len = 1u + static_cast<size_t>(rng() % (s.size() - pos));
                s.erase(pos, len);
            } else if (op == 1) {
                // Insert raw random byte.
                const size_t pos = s.empty() ? 0u : static_cast<size_t>(rng() % (s.size() + 1u));
                s.insert(pos, 1u, static_cast<char>(rng() & 0xFFu));
            } else if (op == 2) {
                // Insert structural / escape / invalid UTF-8 snippet.
                const size_t pos = s.empty() ? 0u : static_cast<size_t>(rng() % (s.size() + 1u));
                const auto& snip = token_snips[static_cast<size_t>(rng() % token_snips.size())];
                s.insert(pos, snip);
            } else if (op == 3 && !s.empty()) {
                // Flip a random byte.
                const size_t pos = static_cast<size_t>(rng() % s.size());
                s[pos] = static_cast<char>(static_cast<unsigned char>(s[pos]) ^
                                           static_cast<unsigned char>(1u << (rng() % 8u)));
            } else {
                // Deep nesting stress prefix/suffix.
                const size_t depth = 1u + static_cast<size_t>(rng() % 48u);
                if ((rng() & 1u) == 0u) {
                    s = std::string(depth, '[') + s;
                } else {
                    std::string wrapped;
                    for (size_t d = 0; d < depth; ++d) wrapped += "{\"a\":";
                    wrapped += s;
                    s = std::move(wrapped);
                }
            }
        }

        Value out;
        std::string err;
        const bool ok = parse(s, out, &err, /*max_depth=*/32);
        if (ok) {
            const std::string redumped = dump(out);
            Value recheck;
            std::string reerr;
            CHECK(parse(redumped, recheck, &reerr, /*max_depth=*/32));
        } else {
            CHECK(!err.empty());
        }
    }

    // 3. Deterministic PRNG fuzz: 200 valid random nested DOMs with exact dump/parse round-trip.
    auto gen_string = [&rng](size_t max_len) -> std::string {
        static const std::vector<std::string> kAtoms = {
            "a", "Z", "0", " ", "\"", "\\", "/", "\b", "\f", "\n", "\r", "\t",
            std::string("\x00", 1), std::string("\x01", 1), std::string("\x1F", 1),
            std::string("\xC3\xA9", 2),         // U+00E9 (2-byte UTF-8)
            std::string("\xE4\xB8\xAD", 3),     // U+4E2D (3-byte UTF-8)
            std::string("\xF0\x9F\x98\x80", 4), // U+1F600 (4-byte UTF-8)
        };
        const size_t count = static_cast<size_t>(rng() % (max_len + 1u));
        std::string out;
        for (size_t i = 0; i < count; ++i) {
            out += kAtoms[static_cast<size_t>(rng() % kAtoms.size())];
        }
        return out;
    };

    auto gen_value = [&](auto& self, int depth) -> Value {
        const uint64_t kind = (depth >= 4) ? (rng() % 5u) : (rng() % 7u);
        switch (kind) {
            case 0:
                return Value::make_null();
            case 1:
                return Value((rng() & 1u) != 0u);
            case 2: {
                switch (rng() % 5u) {
                    case 0: return Value(int64_t{0});
                    case 1: return Value(std::numeric_limits<int64_t>::max());
                    case 2: return Value(std::numeric_limits<int64_t>::min());
                    case 3: return Value(int64_t{9007199254740993LL} +
                                         static_cast<int64_t>(rng() % 10000u));
                    default: return Value(static_cast<int64_t>(rng() % 200001u) - int64_t{100000});
                }
            }
            case 3: {
                // Binary-exact non-integral IEEE-754 double (odd 1/16th fraction) so
                // dump() always emits a fractional float and parse() preserves exact Double type.
                const double whole =
                    static_cast<double>(static_cast<int32_t>(rng() % 20001u) - 10000);
                const double frac = static_cast<double>((rng() % 8u) * 2u + 1u) / 16.0;
                const double dv = (whole < 0.0) ? (whole - frac) : (whole + frac);
                return Value(dv);
            }
            case 4:
                return Value(gen_string(12u));
            case 5: {
                Value::Array arr;
                const size_t n = static_cast<size_t>(rng() % 6u);
                arr.reserve(n);
                for (size_t i = 0; i < n; ++i) {
                    arr.push_back(self(self, depth + 1));
                }
                return Value(std::move(arr));
            }
            default: {
                Value obj = Value::make_object();
                // Occasionally generate >= 16 keys to exercise the O(1) object hash index.
                const size_t n = (depth == 0 && (rng() % 4u) == 0u)
                                     ? (16u + static_cast<size_t>(rng() % 8u))
                                     : static_cast<size_t>(rng() % 6u);
                for (size_t i = 0; i < n; ++i) {
                    std::string key = "k" + std::to_string(i) + "_" + gen_string(4u);
                    obj.set(std::move(key), self(self, depth + 1));
                }
                return obj;
            }
        }
    };

    for (int iter = 0; iter < 200; ++iter) {
        const Value v = gen_value(gen_value, 0);
        const std::string dumped = dump(v, /*spaced=*/false);

        Value reparsed;
        std::string err;
        CHECK(parse(dumped, reparsed, &err, 128, /*reject_duplicate_keys=*/true));
        CHECK(err.empty());
        CHECK(reparsed == v);
        CHECK(dump(reparsed, /*spaced=*/false) == dumped);

        const std::string spaced = dump(v, /*spaced=*/true);
        Value reparsed_spaced;
        CHECK(parse(spaced, reparsed_spaced, &err, 128, /*reject_duplicate_keys=*/true));
        CHECK(reparsed_spaced == v);
    }
}

void test_sampling_rng_and_penalties() {
    using namespace q4::engine;

    RequestRng rng_a(int64_t{123456789LL});
    RequestRng rng_b(int64_t{123456789LL});
    RequestRng rng_c(int64_t{987654321LL});

    bool any_diff_seed = false;
    double prev = -1.0;
    bool any_diff_step = false;
    for (int i = 0; i < 64; ++i) {
        const double a = rng_a.next_uniform();
        const double b = rng_b.next_uniform();
        const double c = rng_c.next_uniform();
        CHECK(std::isfinite(a) && a >= 0.0 && a < 1.0);
        CHECK(a == b);
        if (a != c) any_diff_seed = true;
        if (i > 0 && a != prev) any_diff_step = true;
        prev = a;
    }
    CHECK(any_diff_seed);
    CHECK(any_diff_step);

    // Entropy-seeded RNG draws valid finite uniforms in [0.0, 1.0).
    RequestRng entropy_rng;
    for (int i = 0; i < 16; ++i) {
        const double u = entropy_rng.next_uniform();
        CHECK(std::isfinite(u) && u >= 0.0 && u < 1.0);
    }

    GenerationRequest req{};
    CHECK(!has_sampling_penalties(req));

    req.repetition_penalty = 1.1;
    CHECK(has_sampling_penalties(req));
    req.repetition_penalty = 1.0;
    CHECK(!has_sampling_penalties(req));

    req.frequency_penalty = 0.25;
    CHECK(has_sampling_penalties(req));
    req.frequency_penalty = 0.0;
    CHECK(!has_sampling_penalties(req));

    req.presence_penalty = -0.5;
    CHECK(has_sampling_penalties(req));
    req.presence_penalty = 0.0;
    CHECK(!has_sampling_penalties(req));
}

void test_request_rng_traits_and_concurrent_uniqueness() {
    using namespace q4::engine;

    static_assert(std::is_nothrow_default_constructible_v<q4::engine::RequestRng>);

    constexpr size_t kThreads = 8;
    constexpr size_t kPerThread = 64;
    constexpr size_t kTotal = kThreads * kPerThread;

    std::vector<std::pair<double, double>> samples(kTotal);
    std::vector<std::thread> threads;
    threads.reserve(kThreads);

    for (size_t t = 0; t < kThreads; ++t) {
        threads.emplace_back([&samples, t]() {
            for (size_t i = 0; i < kPerThread; ++i) {
                RequestRng rng;
                const double u0 = rng.next_uniform();
                const double u1 = rng.next_uniform();
                samples[t * kPerThread + i] = {u0, u1};
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }

    std::set<std::pair<double, double>> unique_pairs;
    for (const auto& [u0, u1] : samples) {
        CHECK(std::isfinite(u0) && u0 >= 0.0 && u0 < 1.0);
        CHECK(std::isfinite(u1) && u1 >= 0.0 && u1 < 1.0);
        unique_pairs.emplace(u0, u1);
    }
    CHECK(unique_pairs.size() == kTotal);
}

void test_fast_loader_tuning() {
    using q4::engine::loader_tuning_from_env;
    struct RestoreEnvironment {
        std::vector<std::pair<const char*, std::optional<std::string>>> values;
        ~RestoreEnvironment() {
            for (const auto& [name, old] : values) {
                if (old) ::setenv(name, old->c_str(), 1);
                else ::unsetenv(name);
            }
        }
    } restore;
    for (const char* name : {"Q4_LOAD_THREADS", "Q4_LOAD_STREAMS", "Q4_LOAD_CHUNK_MIB",
                             "Q4_LOAD_READAHEAD_MIB", "Q4_LOAD_PROFILE", "Q4_LOAD_DIRECT"}) {
        const char* old = std::getenv(name);
        restore.values.emplace_back(name, old ? std::optional<std::string>(old) : std::nullopt);
        CHECK(::unsetenv(name) == 0);
    }
    const auto defaults = loader_tuning_from_env();
    CHECK(!defaults.threads && !defaults.streams && !defaults.chunk_bytes);
    CHECK(!defaults.readahead_bytes && !defaults.profile && !defaults.direct_io);

    CHECK(::setenv("Q4_LOAD_THREADS", "32", 1) == 0);
    CHECK(::setenv("Q4_LOAD_STREAMS", "16", 1) == 0);
    CHECK(::setenv("Q4_LOAD_CHUNK_MIB", "64", 1) == 0);
    CHECK(::setenv("Q4_LOAD_READAHEAD_MIB", "512", 1) == 0);
    CHECK(::setenv("Q4_LOAD_PROFILE", "1", 1) == 0);
    CHECK(::setenv("Q4_LOAD_DIRECT", "1", 1) == 0);
    const auto tuned = loader_tuning_from_env();
    CHECK(tuned.threads == 32 && tuned.streams == 16);
    CHECK(tuned.chunk_bytes == (64u << 20) && tuned.readahead_bytes == (512u << 20));
    CHECK(tuned.profile && tuned.direct_io);

    auto reject = [](const char* name, const char* value) {
        CHECK(::setenv(name, value, 1) == 0);
        bool rejected = false;
        try {
            (void)loader_tuning_from_env();
        } catch (const std::invalid_argument& error) {
            rejected = std::string_view(error.what()).find(name) != std::string_view::npos;
        }
        CHECK(rejected);
        CHECK(::setenv(name, "0", 1) == 0);
    };
    reject("Q4_LOAD_THREADS", "33");
    reject("Q4_LOAD_STREAMS", "17");
    reject("Q4_LOAD_CHUNK_MIB", "65");
    reject("Q4_LOAD_READAHEAD_MIB", "513");
    reject("Q4_LOAD_PROFILE", "2");
    reject("Q4_LOAD_DIRECT", "2");
    reject("Q4_LOAD_THREADS", "-1");
    reject("Q4_LOAD_STREAMS", "4x");
    reject("Q4_LOAD_CHUNK_MIB", "18446744073709551616");
    const auto disabled = loader_tuning_from_env();
    CHECK(!disabled.threads && !disabled.streams && !disabled.chunk_bytes);
    CHECK(!disabled.readahead_bytes && !disabled.profile && !disabled.direct_io);
}

void test_weight_reader() {
    using namespace q4::engine;
    ScopedTempDir tmp("q4-weight-reader");
    const auto shard = tmp.path / "weights.safetensors";
    constexpr size_t mib = 1u << 20;
    std::vector<std::byte> data(3 * mib + 317);
    std::mt19937 random(42);
    for (auto& b : data) b = static_cast<std::byte>(random() & 0xffu);
    write_safetensors_shard(shard, "test.weight", data);
    const size_t end = std::filesystem::file_size(shard);
    const size_t start = end - data.size();
    CHECK(start < 248 && end % 4096 != 0);

    auto exercise = [&](bool mapped, bool direct) {
        MmapShardPool original({shard}, false, mapped);
        MmapShardPool pool(std::move(original));
        const WeightReader reader(pool, direct);
        auto verify = [&](size_t offset, size_t len) {
            constexpr size_t guard = 513;
            constexpr std::byte marker{0xa5};
            const size_t capacity = reader.slot_bytes(len);
            CHECK(capacity >= len);
            std::vector<std::byte> buf(capacity + 2 * guard, marker);
            auto slot = std::span(buf).subspan(guard, capacity);
            WeightReadStats stats{};
            const auto result = reader.read(0, offset, len, slot, &stats);
            CHECK(result.size() == len);
            CHECK(std::memcmp(result.data(), data.data() + (offset - start), len) == 0);
            CHECK(std::all_of(buf.begin(), buf.begin() + guard,
                              [](std::byte b) { return b == marker; }));
            CHECK(std::all_of(buf.end() - guard, buf.end(),
                              [](std::byte b) { return b == marker; }));
            // O_DIRECT may be unavailable on the temporary filesystem. Count
            // logical payload bytes even when a physical read spans padding.
            CHECK(stats.direct_bytes + stats.buffered_bytes == len);
            CHECK((stats.direct_bytes > 0) == (stats.direct_reads > 0));
            CHECK((stats.buffered_bytes > 0) == (stats.buffered_reads > 0));
            if (mapped || !direct || len < mib) CHECK(stats.direct_reads == 0);
            CHECK(std::isfinite(stats.pread_ms) && stats.pread_ms >= 0);
            CHECK(std::isfinite(stats.evict_ms) && stats.evict_ms >= 0);
        };
        verify(end - 7, 7);
        verify(start, data.size());
        if (!mapped && direct) {
            // Two readers share one descriptor. One starts at the packed
            // expert offset, the other ends at a partial last sector.
            auto first = std::async(std::launch::async, verify, 248, mib);
            auto last = std::async(std::launch::async, verify, end - mib - 17, mib + 17);
            first.get();
            last.get();

            // A slot that only fits the exact payload cannot hold the
            // leading bytes for direct I/O. Re-read through the buffered fd.
            std::vector<std::byte> small_slot(mib);
            WeightReadStats fallback{};
            const auto slice = reader.read(0, 248, mib, small_slot, &fallback);
            CHECK(fallback.buffered_bytes == mib && fallback.direct_bytes == 0);
            CHECK(std::memcmp(slice.data(), data.data() + (248 - start), mib) == 0);
            bool overflow = false;
            try {
                (void)reader.slot_bytes(std::numeric_limits<size_t>::max());
            } catch (const std::overflow_error&) {
                overflow = true;
            }
#if defined(__linux__)
            CHECK(overflow);
#else
            (void)overflow;
#endif
        }

        std::vector<std::byte> buf(reader.slot_bytes(mib));
        const auto unprofiled = reader.read(0, 256, mib, buf);
        CHECK(unprofiled.size() == mib);
        CHECK(std::memcmp(unprofiled.data(), data.data() + (256 - start), mib) == 0);
        auto reject = [&](size_t index, size_t offset, size_t len, size_t capacity) {
            try {
                (void)reader.read(index, offset, len, std::span(buf).first(capacity));
            } catch (const std::out_of_range&) {
                return;
            } catch (const std::invalid_argument&) {
                return;
            }
            CHECK(false);
        };
        reject(1, 0, 1, buf.size());
        reject(0, end - mib + 1, mib, buf.size());
        reject(0, std::numeric_limits<size_t>::max(), 2, buf.size());
        reject(0, start, mib, mib - 1);
    };
    exercise(false, false);
    exercise(false, true);
    exercise(true, true);
}

void test_fast_loader_directory_and_mmap_pool() {
    using namespace q4::engine;

    ScopedTempDir tmp("q4-fast-loader-test");
    const std::filesystem::path model_dir = tmp.path / "snapshot";
    const std::filesystem::path blobs_dir = tmp.path / "blobs";
    std::filesystem::create_directories(model_dir);
    std::filesystem::create_directories(blobs_dir);

    std::vector<std::byte> payload_a(64);
    std::vector<std::byte> payload_b(96);
    std::vector<std::byte> payload_sym(128);
    for (size_t i = 0; i < payload_a.size(); ++i) {
        payload_a[i] = static_cast<std::byte>((i * 7u + 3u) & 0xFFu);
    }
    for (size_t i = 0; i < payload_b.size(); ++i) {
        payload_b[i] = static_cast<std::byte>((i * 13u + 19u) & 0xFFu);
    }
    for (size_t i = 0; i < payload_sym.size(); ++i) {
        payload_sym[i] = static_cast<std::byte>((i * 29u + 5u) & 0xFFu);
    }

    const std::filesystem::path shard_a = model_dir / "model-00001-of-00002.safetensors";
    const std::filesystem::path shard_b = model_dir / "model-00002-of-00002.safetensors";
    write_safetensors_shard(shard_a, "layer0.weight", payload_a);
    write_safetensors_shard(shard_b, "layer1.weight", payload_b);

    // 1. Auto-discovery via SafetensorsDirectory::open.
    const SafetensorsDirectory dir = SafetensorsDirectory::open(model_dir, 2);
    CHECK(dir.shard_count() == 2);
    CHECK(dir.tensor_count() == 2);
    CHECK(dir.total_tensor_bytes() == payload_a.size() + payload_b.size());

    const SafetensorsTensorEntry* ea = dir.find("layer0.weight");
    const SafetensorsTensorEntry* eb = dir.find("layer1.weight");
    CHECK(ea != nullptr && ea->nbytes == payload_a.size() && ea->shard_index == 0);
    CHECK(eb != nullptr && eb->nbytes == payload_b.size() && eb->shard_index == 1);
    CHECK(dir.find("nonexistent.weight") == nullptr);

    // 2. Symlinked .safetensors shard (HF Hub snapshot -> ../../blobs/<hash> layout).
    // 验证 MmapShardPool 的 O_NOFOLLOW 符号链接安全修复及 mmap/pread/copy_slice 精确读取。
    const std::filesystem::path blob_file = blobs_dir / "blob_sha256_deadbeef";
    write_safetensors_shard(blob_file, "symlinked.weight", payload_sym);
    const std::filesystem::path symlink_shard = model_dir / "symlinked-shard.safetensors";
    std::filesystem::create_symlink(blob_file, symlink_shard);
    CHECK(std::filesystem::is_symlink(symlink_shard));

    // Compute expected payload offset inside blob_file (8-byte u64 header len + header json).
    const size_t sym_file_size = std::filesystem::file_size(blob_file);
    CHECK(sym_file_size > payload_sym.size());
    const size_t sym_payload_off = sym_file_size - payload_sym.size();

    const std::vector<std::filesystem::path> pool_paths = {shard_a, symlink_shard};

    // 2a. use_mmap = true.
    {
        MmapShardPool pool(pool_paths, /*enable_readahead=*/true, /*use_mmap=*/true);
        CHECK(pool.shard_count() == 2);
        CHECK(pool.is_mapped(0) && pool.has_fd(0));
        CHECK(pool.is_mapped(1) && pool.has_fd(1));
        CHECK(pool.shard_size(1) == sym_file_size);

        // Zero-copy span_at on both regular and symlinked shard.
        const auto sp_a = pool.span_at(0, ea->file_offset, ea->nbytes);
        CHECK(sp_a.size() == payload_a.size());
        CHECK(std::memcmp(sp_a.data(), payload_a.data(), payload_a.size()) == 0);

        const auto sp_sym = pool.span_at(1, sym_payload_off, payload_sym.size());
        CHECK(sp_sym.size() == payload_sym.size());
        CHECK(std::memcmp(sp_sym.data(), payload_sym.data(), payload_sym.size()) == 0);

        // pread_slice on full and partial unaligned ranges.
        std::vector<std::byte> read_buf(payload_sym.size());
        pool.pread_slice(1, sym_payload_off, read_buf);
        CHECK(std::memcmp(read_buf.data(), payload_sym.data(), payload_sym.size()) == 0);

        std::vector<std::byte> partial_buf(37);
        pool.pread_slice(1, sym_payload_off + 17, partial_buf);
        CHECK(std::memcmp(partial_buf.data(), payload_sym.data() + 17, 37) == 0);

        // copy_slice on symlinked shard.
        std::vector<std::byte> copy_buf(payload_sym.size());
        pool.copy_slice(1, sym_payload_off, copy_buf, /*nontemporal=*/false);
        CHECK(std::memcmp(copy_buf.data(), payload_sym.data(), payload_sym.size()) == 0);

        // Out-of-bounds checks.
        bool oob_span = false;
        try {
            (void)pool.span_at(1, sym_file_size - 4, 8);
        } catch (const std::out_of_range&) {
            oob_span = true;
        }
        CHECK(oob_span);

        bool oob_pread = false;
        try {
            pool.pread_slice(1, sym_file_size - 4, partial_buf);
        } catch (const std::out_of_range&) {
            oob_pread = true;
        }
        CHECK(oob_pread);

        // Move semantics preserve mapped descriptors without double-close.
        MmapShardPool moved(std::move(pool));
        CHECK(pool.shard_count() == 0);
        CHECK(moved.shard_count() == 2 && moved.is_mapped(1));
        std::vector<std::byte> moved_buf(payload_sym.size());
        moved.pread_slice(1, sym_payload_off, moved_buf);
        CHECK(std::memcmp(moved_buf.data(), payload_sym.data(), payload_sym.size()) == 0);
    }

    // 2b. use_mmap = false (pure pread mode on regular + symlinked shard).
    {
        MmapShardPool pool(pool_paths, /*enable_readahead=*/true, /*use_mmap=*/false);
        CHECK(pool.shard_count() == 2);
        CHECK(!pool.is_mapped(0) && pool.has_fd(0));
        CHECK(!pool.is_mapped(1) && pool.has_fd(1));
        pool.advise_willneed(0, ea->file_offset, ea->nbytes);
        pool.advise_willneed(1, sym_payload_off, std::numeric_limits<size_t>::max());
        pool.advise_willneed(1, sym_file_size, 1);
        pool.advise_willneed(2, 0, 1);

        // Replay out-of-order read jobs into CPU buffers, including partial tails.
        std::vector<std::byte> dst_a(payload_a.size()), dst_sym(payload_sym.size());
        const H2DTransferItem items[] = {
            {1, sym_payload_off, dst_sym.size(), dst_sym.data()},
            {0, ea->file_offset, dst_a.size(), dst_a.data()},
        };
        size_t bytes = 0;
        CHECK(plan_weight_transfers(pool, items, 0, bytes).size() == 2);
        const auto jobs = plan_weight_transfers(pool, items, 17, bytes);
        CHECK(bytes == dst_a.size() + dst_sym.size() && jobs.size() == 12);
        CHECK(jobs.front().shard_index == 0 && jobs.back().shard_index == 1);
        for (auto it = jobs.rbegin(); it != jobs.rend(); ++it) {
            CHECK(it->nbytes <= 17);
            pool.pread_slice(it->shard_index, it->file_offset,
                             {static_cast<std::byte*>(it->dst_device), it->nbytes});
        }
        CHECK(dst_a == payload_a && dst_sym == payload_sym);
        bool rejected = false;
        try {
            const H2DTransferItem bad[] = {{1, sym_file_size, 1, dst_sym.data()}};
            (void)plan_weight_transfers(pool, bad, 17, bytes);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        CHECK(rejected);

        std::vector<std::byte> buf_a(payload_a.size());
        pool.copy_slice(0, ea->file_offset, buf_a);
        CHECK(std::memcmp(buf_a.data(), payload_a.data(), payload_a.size()) == 0);

        std::vector<std::byte> buf_sym(payload_sym.size());
        pool.pread_slice(1, sym_payload_off, buf_sym);
        CHECK(std::memcmp(buf_sym.data(), payload_sym.data(), payload_sym.size()) == 0);
    }

    // 3. MmapShardPool error reporting: missing shard, broken symlink, directory, empty file.
    {
        bool missing_threw = false;
        std::string err_msg;
        try {
            MmapShardPool bad({shard_a, model_dir / "does-not-exist.safetensors"});
        } catch (const std::runtime_error& ex) {
            missing_threw = true;
            err_msg = ex.what();
        }
        CHECK(missing_threw);
        CHECK(err_msg.find("does-not-exist.safetensors") != std::string::npos);

        const std::filesystem::path broken_link = model_dir / "broken.safetensors";
        std::filesystem::create_symlink(blobs_dir / "missing_target", broken_link);
        bool broken_threw = false;
        try {
            MmapShardPool bad({broken_link});
        } catch (const std::runtime_error&) {
            broken_threw = true;
        }
        CHECK(broken_threw);
        std::filesystem::remove(broken_link);

        bool dir_threw = false;
        try {
            MmapShardPool bad({blobs_dir});
        } catch (const std::runtime_error&) {
            dir_threw = true;
        }
        CHECK(dir_threw);

        const std::filesystem::path empty_file = tmp.path / "empty.safetensors";
        {
            std::ofstream ofs(empty_file, std::ios::binary);
            CHECK(ofs.good());
        }
        bool empty_threw = false;
        try {
            MmapShardPool bad({empty_file});
        } catch (const std::runtime_error&) {
            empty_threw = true;
        }
        CHECK(empty_threw);
    }

    // 4. SafetensorsDirectory missing-shard error reporting via model.safetensors.index.json.
    std::filesystem::remove(symlink_shard);
    const std::filesystem::path index_path = model_dir / "model.safetensors.index.json";
    {
        std::ofstream ofs(index_path, std::ios::binary | std::ios::trunc);
        ofs << R"({"weight_map":{"layer0.weight":"model-00001-of-00002.safetensors","missing.weight":"missing-shard.safetensors"}})";
        ofs.close();
        CHECK(ofs.good());
    }
    {
        bool missing_shard_threw = false;
        try {
            (void)SafetensorsDirectory::open(model_dir, 2);
        } catch (const std::runtime_error&) {
            missing_shard_threw = true;
        }
        CHECK(missing_shard_threw);
    }

    // 5. SafetensorsDirectory duplicate-tensor rejection across shards.
    {
        std::ofstream ofs(index_path, std::ios::binary | std::ios::trunc);
        ofs << R"({"weight_map":{"layer0.weight":"model-00001-of-00002.safetensors","layer1.weight":"model-00002-of-00002.safetensors"}})";
        ofs.close();
        CHECK(ofs.good());
    }
    write_safetensors_shard(shard_b, "layer0.weight", payload_b);
    {
        std::string dup_err;
        try {
            (void)SafetensorsDirectory::open(model_dir, 2);
        } catch (const std::runtime_error& ex) {
            dup_err = ex.what();
        }
        CHECK(dup_err.find("duplicate tensor 'layer0.weight'") != std::string::npos);
    }
}

void test_fast_loader_symlink_dir_and_error_paths() {
    using namespace q4::engine;

    ScopedTempDir tmp("q4-fast-loader-sym-err");
    const std::filesystem::path blobs_dir = tmp.path / "blobs";
    const std::filesystem::path model_dir = tmp.path / "snapshot";
    std::filesystem::create_directories(blobs_dir);
    std::filesystem::create_directories(model_dir);

    std::vector<std::byte> payload0(64);
    std::vector<std::byte> payload1(96);
    for (size_t i = 0; i < payload0.size(); ++i) {
        payload0[i] = static_cast<std::byte>((i * 11u + 7u) & 0xFFu);
    }
    for (size_t i = 0; i < payload1.size(); ++i) {
        payload1[i] = static_cast<std::byte>((i * 17u + 23u) & 0xFFu);
    }

    const std::filesystem::path blob0 = blobs_dir / "sha256_blob_0001";
    const std::filesystem::path blob1 = blobs_dir / "sha256_blob_0002";
    write_safetensors_shard(blob0, "blk0.weight", payload0);
    write_safetensors_shard(blob1, "blk1.weight", payload1);

    // HF Hub style relative symlinks: snapshot/model-*.safetensors -> ../blobs/sha256_*
    const std::filesystem::path link0 = model_dir / "model-00001-of-00002.safetensors";
    const std::filesystem::path link1 = model_dir / "model-00002-of-00002.safetensors";
    std::filesystem::create_symlink(std::filesystem::path("../blobs") / blob0.filename(), link0);
    std::filesystem::create_symlink(std::filesystem::path("../blobs") / blob1.filename(), link1);
    CHECK(std::filesystem::is_symlink(link0));
    CHECK(std::filesystem::is_symlink(link1));

    auto verify_open_and_read = [&](const SafetensorsDirectory& dir) {
        CHECK(dir.shard_count() == 2u);
        CHECK(dir.tensor_count() == 2u);
        CHECK(dir.total_tensor_bytes() == payload0.size() + payload1.size());

        const SafetensorsTensorEntry* e0 = dir.find("blk0.weight");
        const SafetensorsTensorEntry* e1 = dir.find("blk1.weight");
        CHECK(e0 != nullptr && e0->nbytes == payload0.size());
        CHECK(e1 != nullptr && e1->nbytes == payload1.size());
        CHECK(dir.find("missing.weight") == nullptr);

        MmapShardPool pool(dir.shard_paths(), /*enable_readahead=*/true, /*use_mmap=*/true);
        CHECK(pool.shard_count() == 2u);

        const auto sp0 = pool.span_at(e0->shard_index, e0->file_offset, e0->nbytes);
        CHECK(sp0.size() == payload0.size());
        CHECK(std::memcmp(sp0.data(), payload0.data(), payload0.size()) == 0);

        std::vector<std::byte> buf1(payload1.size());
        pool.pread_slice(e1->shard_index, e1->file_offset, buf1);
        CHECK(std::memcmp(buf1.data(), payload1.data(), payload1.size()) == 0);
    };

    // 1a. Symlink directory auto-scan (no model.safetensors.index.json).
    verify_open_and_read(SafetensorsDirectory::open(model_dir, 2));

    // 1b. Symlink directory with model.safetensors.index.json.
    {
        const std::filesystem::path index_path = model_dir / "model.safetensors.index.json";
        std::ofstream ofs(index_path, std::ios::binary | std::ios::trunc);
        CHECK(ofs.is_open());
        ofs << R"({"weight_map":{"blk0.weight":"model-00001-of-00002.safetensors","blk1.weight":"model-00002-of-00002.safetensors"}})";
        ofs.close();
        CHECK(ofs.good());
    }
    verify_open_and_read(SafetensorsDirectory::open(model_dir, 2));

    // 2. Truncated shard error paths (3 cases), all cleanly throwing std::runtime_error.
    auto expect_open_throws = [](const std::filesystem::path& dir) {
        bool threw = false;
        try {
            (void)SafetensorsDirectory::open(dir, 2);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    };

    // 2a. < 8 bytes file.
    {
        const std::filesystem::path d = tmp.path / "trunc_lt8";
        std::filesystem::create_directories(d);
        std::ofstream ofs(d / "model.safetensors", std::ios::binary | std::ios::trunc);
        ofs.write("short", 5);
        ofs.close();
        CHECK(ofs.good());
        expect_open_throws(d);
    }

    // 2b. Huge header_len declared, but file truncated.
    {
        const std::filesystem::path d = tmp.path / "trunc_hdr";
        std::filesystem::create_directories(d);
        std::ofstream ofs(d / "model.safetensors", std::ios::binary | std::ios::trunc);
        const uint64_t huge_hdr_len = 1024ULL * 1024ULL;
        ofs.write(reinterpret_cast<const char*>(&huge_hdr_len), sizeof(huge_hdr_len));
        const std::string partial = R"({"t":{"dtype":"U8")";
        ofs.write(partial.data(), static_cast<std::streamsize>(partial.size()));
        ofs.close();
        CHECK(ofs.good());
        expect_open_throws(d);
    }

    // 2c. Valid header JSON, but data_offsets exceed actual file size.
    {
        const std::filesystem::path d = tmp.path / "trunc_data";
        std::filesystem::create_directories(d);
        const std::string header =
            R"({"t":{"dtype":"U8","shape":[128],"data_offsets":[0,128]}})";
        const uint64_t hdr_len = static_cast<uint64_t>(header.size());
        std::ofstream ofs(d / "model.safetensors", std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
        const std::string short_payload(16, 'x');
        ofs.write(short_payload.data(), static_cast<std::streamsize>(short_payload.size()));
        ofs.close();
        CHECK(ofs.good());
        expect_open_throws(d);
    }

    // 3. Unreadable (chmod 000) shard error path (skipped under root where DAC is bypassed).
#if defined(__linux__) || defined(__unix__)
    if (::geteuid() != 0) {
        const std::filesystem::path d = tmp.path / "noperm_dir";
        std::filesystem::create_directories(d);
        const std::filesystem::path locked_shard = d / "model.safetensors";
        write_safetensors_shard(locked_shard, "secret.weight", payload0);

        struct ChmodRestoreGuard {
            std::filesystem::path target;
            ~ChmodRestoreGuard() noexcept {
                if (!target.empty()) {
                    (void)::chmod(target.c_str(), 0600);
                }
            }
        } restore_guard{locked_shard};

        CHECK(::chmod(locked_shard.c_str(), 0000) == 0);

        expect_open_throws(d);

        bool pool_threw = false;
        try {
            MmapShardPool bad({locked_shard});
        } catch (const std::runtime_error&) {
            pool_threw = true;
        }
        CHECK(pool_threw);
    }
#endif
}

void test_cuda_raii_traits_and_null_safety() {
#if defined(Q4_ENGINE_WITH_CUDA) || defined(__CUDACC__)
    using namespace q4::engine;

    static_assert(!std::is_copy_constructible_v<CudaDeviceBuffer<float>>);
    static_assert(!std::is_copy_assignable_v<CudaDeviceBuffer<float>>);
    static_assert(std::is_nothrow_move_constructible_v<CudaDeviceBuffer<float>>);
    static_assert(std::is_nothrow_move_assignable_v<CudaDeviceBuffer<float>>);
    static_assert(std::is_nothrow_destructible_v<CudaDeviceBuffer<float>>);

    static_assert(!std::is_copy_constructible_v<CudaPinnedBuffer<int32_t>>);
    static_assert(!std::is_copy_assignable_v<CudaPinnedBuffer<int32_t>>);
    static_assert(std::is_nothrow_move_constructible_v<CudaPinnedBuffer<int32_t>>);
    static_assert(std::is_nothrow_move_assignable_v<CudaPinnedBuffer<int32_t>>);
    static_assert(std::is_nothrow_destructible_v<CudaPinnedBuffer<int32_t>>);

    static_assert(!std::is_copy_constructible_v<CudaStream>);
    static_assert(!std::is_copy_assignable_v<CudaStream>);
    static_assert(std::is_nothrow_move_constructible_v<CudaStream>);
    static_assert(std::is_nothrow_move_assignable_v<CudaStream>);
    static_assert(std::is_nothrow_destructible_v<CudaStream>);

    static_assert(!std::is_copy_constructible_v<CudaEvent>);
    static_assert(!std::is_copy_assignable_v<CudaEvent>);
    static_assert(std::is_nothrow_move_constructible_v<CudaEvent>);
    static_assert(std::is_nothrow_move_assignable_v<CudaEvent>);
    static_assert(std::is_nothrow_destructible_v<CudaEvent>);

    static_assert(!std::is_copy_constructible_v<CudaGraphExec>);
    static_assert(!std::is_copy_assignable_v<CudaGraphExec>);
    static_assert(std::is_nothrow_move_constructible_v<CudaGraphExec>);
    static_assert(std::is_nothrow_move_assignable_v<CudaGraphExec>);
    static_assert(std::is_nothrow_destructible_v<CudaGraphExec>);

    // Null-safe construction, move, and destruction (zero CUDA calls).
    CudaDeviceBuffer<float> dev_a;
    CHECK(!dev_a && dev_a.empty() && dev_a.size() == 0 && dev_a.bytes() == 0);
    CudaDeviceBuffer<float> dev_b(std::move(dev_a));
    dev_a = std::move(dev_b);
    dev_a.reset();

    CudaPinnedBuffer<std::byte> pin_a;
    CHECK(!pin_a && pin_a.empty());
    CudaPinnedBuffer<std::byte> pin_b(std::move(pin_a));
    pin_a = std::move(pin_b);
    pin_a.reset();

    CudaStream s1;
    CHECK(!s1 && s1.get() == nullptr);
    CudaStream s2(std::move(s1));
    s1 = std::move(s2);
    s1.reset();

    CudaEvent e1;
    CHECK(!e1 && e1.get() == nullptr);
    CudaEvent e2(std::move(e1));
    e1 = std::move(e2);
    e1.reset();

    CudaGraphExec g1;
    CHECK(!g1 && g1.get() == nullptr);
    CudaGraphExec g2(std::move(g1));
    g1 = std::move(g2);
    g1.reset();
#endif
}

} // namespace

int main(int argc, char** argv) {
    q4::test::TestRunner runner("engine_core_utils_test", argc, argv);
    runner.add("test_json_types_and_int64_precision", test_json_types_and_int64_precision);
    runner.add("test_json_surrogates_and_escaping", test_json_surrogates_and_escaping);
    runner.add("test_json_string_scan_boundaries", test_json_string_scan_boundaries);
    runner.add("test_json_depth_duplicates_and_large_object_index",
               test_json_depth_duplicates_and_large_object_index);
    runner.add("test_json_malformed_inputs", test_json_malformed_inputs);
    runner.add("test_json_concurrent_const_find", test_json_concurrent_const_find);
    runner.add("test_json_invalid_utf8_and_prng_fuzz", test_json_invalid_utf8_and_prng_fuzz);
    runner.add("test_sampling_rng_and_penalties", test_sampling_rng_and_penalties);
    runner.add("test_request_rng_traits_and_concurrent_uniqueness",
               test_request_rng_traits_and_concurrent_uniqueness);
    runner.add("test_fast_loader_tuning", test_fast_loader_tuning);
    runner.add("test_weight_reader", test_weight_reader);
    runner.add("test_fast_loader_directory_and_mmap_pool",
               test_fast_loader_directory_and_mmap_pool);
    runner.add("test_fast_loader_symlink_dir_and_error_paths",
               test_fast_loader_symlink_dir_and_error_paths);
    runner.add("test_cuda_raii_traits_and_null_safety", test_cuda_raii_traits_and_null_safety);
    return runner.run_all();
}
