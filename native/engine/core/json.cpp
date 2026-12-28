#include "engine/core/json.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace q4::engine::json {

namespace detail {

struct ValueAccess {
    static std::string& emplace_string(Value& value) {
        value.obj_index_.reset();
        return value.data_.emplace<std::string>();
    }

    static Value make_object(Value::Object obj, std::vector<size_t> slots) noexcept {
        std::unique_ptr<Value::ObjectIndex> idx;
        if (!slots.empty()) {
            try {
                idx = std::make_unique<Value::ObjectIndex>(Value::ObjectIndex{std::move(slots)});
            } catch (...) {
                idx.reset();
            }
        }
        return Value(std::move(obj), std::move(idx));
    }

    static constexpr size_t index_threshold() noexcept {
        return Value::kIndexThreshold;
    }
};

} // namespace detail

namespace {

constexpr size_t kEmptySlot = std::numeric_limits<size_t>::max();

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31u);
}

uint64_t hash_seed() noexcept {
    static const uint64_t kSeed = []() noexcept -> uint64_t {
        static const uint8_t kAddrAnchor = 0;
        uint64_t seed = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        seed ^= static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&kAddrAnchor));
        try {
            std::random_device rd;
            const uint64_t hi = static_cast<uint64_t>(rd());
            const uint64_t lo = static_cast<uint64_t>(rd());
            seed ^= (hi << 32u) ^ lo;
        } catch (...) {
            // Fall back to steady_clock + address entropy.
        }
        return splitmix64(seed);
    }();
    return kSeed;
}

size_t hash_sv(std::string_view sv) noexcept {
    // Seeded 64-bit FNV-1a with SplitMix64 bit-mixing finalizer (充分打散比特位).
    uint64_t h = 14695981039346656037ULL ^ hash_seed();
    for (unsigned char c : sv) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return static_cast<size_t>(splitmix64(h));
}

size_t next_pow2(size_t n) noexcept {
    size_t p = 32;
    while (p < n && p <= (std::numeric_limits<size_t>::max() >> 1)) {
        p <<= 1;
    }
    return p;
}

void append_utf8(std::string& out, uint32_t cp) {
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

// A quote, a backslash or an ASCII control byte ends an unescaped run.
// UTF-8 was validated by Parser::run before parsing any string.
size_t string_run_end(std::string_view input, size_t i) noexcept {
#if defined(__SSE2__)
    const __m128i max_control = _mm_set1_epi8(0x1f);
    while (input.size() - i >= 16) {
        const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input.data() + i));
        const auto controls = _mm_cmpeq_epi8(_mm_max_epu8(bytes, max_control), max_control);
        const auto quotes = _mm_cmpeq_epi8(bytes, _mm_set1_epi8('"'));
        const auto escapes = _mm_cmpeq_epi8(bytes, _mm_set1_epi8('\\'));
        const auto special = _mm_or_si128(controls, _mm_or_si128(quotes, escapes));
        const auto mask = static_cast<unsigned>(_mm_movemask_epi8(special));
        if (mask) return i + std::countr_zero(mask);
        i += 16;
    }
#endif
    while (i < input.size()) {
        const auto c = static_cast<unsigned char>(input[i]);
        if (c < 0x20u || c == '"' || c == '\\') break;
        ++i;
    }
    return i;
}

class Parser {
public:
    Parser(std::string_view input, int max_depth, bool reject_duplicate_keys) noexcept
        : s_(input),
          max_depth_(max_depth < 0 ? 0 : max_depth),
          reject_duplicates_(reject_duplicate_keys) {}

    bool run(Value& out, std::string* error) {
        if (!is_valid_utf8(s_)) {
            set_error(error, "invalid UTF-8 in JSON input");
            return false;
        }
        skip_ws();
        Value tmp;
        if (!parse_value(tmp, 0, error)) {
            return false;
        }
        skip_ws();
        if (pos_ != s_.size()) {
            set_error(error, "unexpected trailing characters at byte " + std::to_string(pos_));
            return false;
        }
        out = std::move(tmp);
        return true;
    }

private:
    static void set_error(std::string* error, std::string msg) {
        if (error != nullptr) {
            *error = std::move(msg);
        }
    }

    void skip_ws() noexcept {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool consume_literal(std::string_view lit) noexcept {
        if (s_.size() - pos_ < lit.size()) return false;
        if (s_.substr(pos_, lit.size()) != lit) return false;
        pos_ += lit.size();
        return true;
    }

    static bool parse_hex4(std::string_view s, size_t pos, uint32_t& out) noexcept {
        if (s.size() - pos < 4) return false;
        static constexpr auto hex = [] {
            std::array<uint8_t, 256> values{};
            values.fill(0xff);
            for (int i = 0; i < 10; ++i) values['0' + i] = i;
            for (int i = 0; i < 6; ++i) values['A' + i] = values['a' + i] = 10 + i;
            return values;
        }();
        const auto* p = reinterpret_cast<const unsigned char*>(s.data() + pos);
        const unsigned hi = hex[p[0]], mid_hi = hex[p[1]], mid_lo = hex[p[2]], lo = hex[p[3]];
        if ((hi | mid_hi | mid_lo | lo) > 15) return false;
        out = (hi << 12) | (mid_hi << 8) | (mid_lo << 4) | lo;
        return true;
    }

    bool parse_value(Value& out, int depth, std::string* error) {
        skip_ws();
        if (pos_ >= s_.size()) {
            set_error(error, "unexpected end of JSON input");
            return false;
        }
        const char c = s_[pos_];
        if (c == '{') {
            if (depth + 1 > max_depth_) {
                set_error(error, "JSON nesting depth exceeded");
                return false;
            }
            return parse_object(out, depth + 1, error);
        }
        if (c == '[') {
            if (depth + 1 > max_depth_) {
                set_error(error, "JSON nesting depth exceeded");
                return false;
            }
            return parse_array(out, depth + 1, error);
        }
        if (c == '"') {
            return parse_string(detail::ValueAccess::emplace_string(out), error);
        }
        if (c == 't') {
            if (!consume_literal("true")) {
                set_error(error, "invalid literal at byte " + std::to_string(pos_));
                return false;
            }
            out = Value(true);
            return true;
        }
        if (c == 'f') {
            if (!consume_literal("false")) {
                set_error(error, "invalid literal at byte " + std::to_string(pos_));
                return false;
            }
            out = Value(false);
            return true;
        }
        if (c == 'n') {
            if (!consume_literal("null")) {
                set_error(error, "invalid literal at byte " + std::to_string(pos_));
                return false;
            }
            out = Value(nullptr);
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, error);
        }
        set_error(error, "unexpected character at byte " + std::to_string(pos_));
        return false;
    }

    bool parse_object(Value& out, int depth, std::string* error) {
        ++pos_; // '{'
        Value::Object obj;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            out = Value(std::move(obj));
            return true;
        }

        // Open-addressed index into obj for O(1) duplicate detection / upsert on large objects.
        std::vector<size_t> seen_slots;
        auto rehash_seen = [&]() {
            const size_t cap = next_pow2(std::max<size_t>(32, obj.size() * 2 + 8));
            seen_slots.assign(cap, kEmptySlot);
            const size_t mask = cap - 1;
            for (size_t i = 0; i < obj.size(); ++i) {
                size_t idx = hash_sv(obj[i].first) & mask;
                while (seen_slots[idx] != kEmptySlot) {
                    idx = (idx + 1) & mask;
                }
                seen_slots[idx] = i;
            }
        };

        auto find_existing = [&](std::string_view key) noexcept -> size_t {
            if (seen_slots.empty()) {
                for (size_t i = 0; i < obj.size(); ++i) {
                    if (obj[i].first == key) return i;
                }
                return kEmptySlot;
            }
            const size_t mask = seen_slots.size() - 1;
            size_t idx = hash_sv(key) & mask;
            while (seen_slots[idx] != kEmptySlot) {
                const size_t pos = seen_slots[idx];
                if (obj[pos].first == key) return pos;
                idx = (idx + 1) & mask;
            }
            return kEmptySlot;
        };

        while (true) {
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != '"') {
                set_error(error, "expected object key string at byte " + std::to_string(pos_));
                return false;
            }
            std::string key;
            if (!parse_string(key, error)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                set_error(error, "expected ':' after object key at byte " + std::to_string(pos_));
                return false;
            }
            ++pos_;
            Value val;
            if (!parse_value(val, depth, error)) return false;

            const size_t existing = find_existing(key);
            if (existing != kEmptySlot) {
                if (reject_duplicates_) {
                    set_error(error, "duplicate JSON key at byte " + std::to_string(pos_));
                    return false;
                }
                obj[existing].second = std::move(val);
            } else {
                const size_t new_pos = obj.size();
                obj.emplace_back(std::move(key), std::move(val));
                if (seen_slots.empty()) {
                    if (obj.size() >= detail::ValueAccess::index_threshold()) {
                        rehash_seen();
                    }
                } else {
                    if ((obj.size() + 1) * 2 > seen_slots.size()) {
                        rehash_seen();
                    } else {
                        const size_t mask = seen_slots.size() - 1;
                        size_t idx = hash_sv(obj[new_pos].first) & mask;
                        while (seen_slots[idx] != kEmptySlot) {
                            idx = (idx + 1) & mask;
                        }
                        seen_slots[idx] = new_pos;
                    }
                }
            }

            skip_ws();
            if (pos_ >= s_.size()) {
                set_error(error, "unterminated JSON object");
                return false;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                if (!seen_slots.empty()) {
                    out = detail::ValueAccess::make_object(std::move(obj), std::move(seen_slots));
                } else {
                    out = Value(std::move(obj));
                }
                return true;
            }
            if (s_[pos_] != ',') {
                set_error(error, "expected ',' or '}' in JSON object at byte " + std::to_string(pos_));
                return false;
            }
            ++pos_;
        }
    }

    bool parse_array(Value& out, int depth, std::string* error) {
        ++pos_; // '['
        Value::Array arr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            out = Value(std::move(arr));
            return true;
        }
        while (true) {
            Value val;
            if (!parse_value(val, depth, error)) return false;
            arr.push_back(std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) {
                set_error(error, "unterminated JSON array");
                return false;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                out = Value(std::move(arr));
                return true;
            }
            if (s_[pos_] != ',') {
                set_error(error, "expected ',' or ']' in JSON array at byte " + std::to_string(pos_));
                return false;
            }
            ++pos_;
        }
    }

    bool parse_string(std::string& out, std::string* error) {
        ++pos_; // '"'
        out.clear();
        while (pos_ < s_.size()) {
            const unsigned char ch = static_cast<unsigned char>(s_[pos_++]);
            if (ch == '"') return true;
            if (ch < 0x20u) {
                set_error(error, "unescaped control character in JSON string");
                return false;
            }
            if (ch != '\\') {
                const size_t begin = pos_ - 1;
                pos_ = string_run_end(s_, pos_);
                out.append(s_.data() + begin, pos_ - begin);
                continue;
            }
            if (pos_ >= s_.size()) {
                set_error(error, "truncated escape sequence in JSON string");
                return false;
            }
            static constexpr auto escapes = [] {
                std::array<char, 256> table{};
                table['"'] = '"';
                table['\\'] = '\\';
                table['/'] = '/';
                table['b'] = '\b';
                table['f'] = '\f';
                table['n'] = '\n';
                table['r'] = '\r';
                table['t'] = '\t';
                return table;
            }();
            const auto esc = static_cast<unsigned char>(s_[pos_++]);
            if (const char decoded = escapes[esc]) {
                out.push_back(decoded);
                continue;
            }
            if (esc != 'u') {
                set_error(error, "invalid escape character in JSON string");
                return false;
            }
            uint32_t cp = 0;
            if (!parse_hex4(s_, pos_, cp)) {
                set_error(error, "invalid \\u escape in JSON string");
                return false;
            }
            pos_ += 4;
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
                if (s_.size() - pos_ < 6 || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                    set_error(error, "missing low surrogate in JSON string");
                    return false;
                }
                uint32_t low = 0;
                if (!parse_hex4(s_, pos_ + 2, low) || low < 0xDC00u || low > 0xDFFFu) {
                    set_error(error, "invalid low surrogate in JSON string");
                    return false;
                }
                pos_ += 6;
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                set_error(error, "unexpected low surrogate in JSON string");
                return false;
            }
            append_utf8(out, cp);
        }
        set_error(error, "unterminated JSON string");
        return false;
    }

    bool parse_number(Value& out, std::string* error) {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) {
            set_error(error, "invalid JSON number");
            return false;
        }
        if (s_[pos_] == '0') {
            ++pos_;
            if (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
                set_error(error, "leading zero in JSON number");
                return false;
            }
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            set_error(error, "invalid JSON number");
            return false;
        }

        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                set_error(error, "invalid fraction in JSON number");
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                set_error(error, "invalid exponent in JSON number");
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }

        const std::string_view tok = s_.substr(start, pos_ - start);
        if (!is_float) {
            int64_t iv = 0;
            auto [p, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), iv);
            if (ec == std::errc{} && p == tok.data() + tok.size()) {
                out = Value(iv);
                return true;
            }
        }

        double dv = 0.0;
        auto [p, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), dv);
        if (ec != std::errc{} || p != tok.data() + tok.size() || !std::isfinite(dv)) {
            set_error(error, "invalid floating value in JSON number");
            return false;
        }
        out = Value(dv);
        return true;
    }

    std::string_view s_;
    int max_depth_ = 128;
    bool reject_duplicates_ = false;
    size_t pos_ = 0;
};

} // namespace

std::optional<double> Value::to_double() const noexcept {
    if (const double* d = as_double()) {
        return *d;
    }
    if (const int64_t* i = as_int()) {
        return static_cast<double>(*i);
    }
    return std::nullopt;
}

std::optional<int64_t> Value::to_int() const noexcept {
    if (const int64_t* i = as_int()) {
        return *i;
    }
    if (const double* d = as_double()) {
        if (!std::isfinite(*d)) return std::nullopt;
        // Exact integral doubles within signed 64-bit range [-2^63, 2^63).
        if (*d < -9223372036854775808.0 || *d >= 9223372036854775808.0) {
            return std::nullopt;
        }
        const double tr = std::trunc(*d);
        if (tr != *d) return std::nullopt;
        return static_cast<int64_t>(tr);
    }
    return std::nullopt;
}

void Value::rebuild_index_nothrow() noexcept {
    const Object* obj = std::get_if<Object>(&data_);
    if (obj == nullptr || obj->size() < kIndexThreshold) {
        obj_index_.reset();
        return;
    }
    try {
        auto idx = std::make_unique<ObjectIndex>();
        const size_t cap = next_pow2(obj->size() * 2 + 8);
        if (cap <= obj->size()) {
            obj_index_.reset();
            return;
        }
        idx->slots.assign(cap, kEmptySlot);
        const size_t mask = cap - 1;
        for (size_t i = 0; i < obj->size(); ++i) {
            size_t slot = hash_sv((*obj)[i].first) & mask;
            while (idx->slots[slot] != kEmptySlot) {
                slot = (slot + 1) & mask;
            }
            idx->slots[slot] = i;
        }
        obj_index_ = std::move(idx);
    } catch (...) {
        obj_index_.reset();
    }
}

size_t Value::find_index(const Object& obj, std::string_view key) const noexcept {
    if (obj_index_ != nullptr && !obj_index_->slots.empty()) {
        const auto& slots = obj_index_->slots;
        const size_t mask = slots.size() - 1;
        size_t slot = hash_sv(key) & mask;
        while (slots[slot] != kEmptySlot) {
            const size_t pos = slots[slot];
            if (obj[pos].first == key) return pos;
            slot = (slot + 1) & mask;
        }
        return kEmptySlot;
    }
    for (size_t i = 0; i < obj.size(); ++i) {
        if (obj[i].first == key) return i;
    }
    return kEmptySlot;
}

const Value* Value::find(std::string_view key) const noexcept {
    const Object* obj = as_object();
    if (obj == nullptr) return nullptr;
    const size_t idx = find_index(*obj, key);
    return idx == kEmptySlot ? nullptr : &(*obj)[idx].second;
}

Value* Value::find(std::string_view key) noexcept {
    Object* obj = std::get_if<Object>(&data_);
    if (obj == nullptr) return nullptr;
    const size_t idx = find_index(*obj, key);
    return idx == kEmptySlot ? nullptr : &(*obj)[idx].second;
}

void Value::set(std::string key, Value val) {
    Object* obj = std::get_if<Object>(&data_);
    if (obj == nullptr) {
        obj_index_.reset();
        obj = &data_.emplace<Object>();
    }
    const size_t idx = find_index(*obj, key);
    if (idx != kEmptySlot) {
        (*obj)[idx].second = std::move(val);
        return;
    }
    const size_t new_pos = obj->size();
    obj->emplace_back(std::move(key), std::move(val));
    if (obj->size() >= kIndexThreshold) {
        if (obj_index_ == nullptr || obj_index_->slots.empty() ||
            (obj->size() + 1) * 2 > obj_index_->slots.size()) {
            rebuild_index_nothrow();
        } else {
            auto& slots = obj_index_->slots;
            const size_t mask = slots.size() - 1;
            size_t slot = hash_sv((*obj)[new_pos].first) & mask;
            while (slots[slot] != kEmptySlot) {
                slot = (slot + 1) & mask;
            }
            slots[slot] = new_pos;
        }
    }
}

void Value::upsert(Object& obj, std::string key, Value val) {
    for (auto& [k, v] : obj) {
        if (k == key) {
            v = std::move(val);
            return;
        }
    }
    obj.emplace_back(std::move(key), std::move(val));
}

bool is_valid_utf8(std::string_view input) noexcept {
    const auto* data = reinterpret_cast<const unsigned char*>(input.data());
    const size_t n = input.size();
    size_t i = 0;
    while (i < n) {
        // Fast path: use a 64-bit integer to check 8 pure-ASCII bytes in parallel (一次用 64 位整数并行检查 8 个字节).
        while (i + 8 <= n) {
            uint64_t chunk = 0;
            std::memcpy(&chunk, data + i, sizeof(chunk));
            if ((chunk & 0x8080808080808080ULL) != 0) {
                break;
            }
            i += 8;
        }
        if (i >= n) break;

        const unsigned char c0 = data[i];
        if (c0 < 0x80u) {
            ++i;
            continue;
        }
        if (c0 >= 0xC2u && c0 <= 0xDFu) {
            if (i + 1 >= n) return false;
            if ((data[i + 1] & 0xC0u) != 0x80u) return false;
            i += 2;
            continue;
        }
        if (c0 == 0xE0u) {
            if (i + 2 >= n) return false;
            const unsigned char c1 = data[i + 1];
            const unsigned char c2 = data[i + 2];
            if (c1 < 0xA0u || c1 > 0xBFu || (c2 & 0xC0u) != 0x80u) return false;
            i += 3;
            continue;
        }
        if ((c0 >= 0xE1u && c0 <= 0xECu) || c0 == 0xEEu || c0 == 0xEFu) {
            if (i + 2 >= n) return false;
            if ((data[i + 1] & 0xC0u) != 0x80u || (data[i + 2] & 0xC0u) != 0x80u) return false;
            i += 3;
            continue;
        }
        if (c0 == 0xEDu) {
            if (i + 2 >= n) return false;
            const unsigned char c1 = data[i + 1];
            const unsigned char c2 = data[i + 2];
            if (c1 < 0x80u || c1 > 0x9Fu || (c2 & 0xC0u) != 0x80u) return false;
            i += 3;
            continue;
        }
        if (c0 == 0xF0u) {
            if (i + 3 >= n) return false;
            const unsigned char c1 = data[i + 1];
            const unsigned char c2 = data[i + 2];
            const unsigned char c3 = data[i + 3];
            if (c1 < 0x90u || c1 > 0xBFu ||
                (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) {
                return false;
            }
            i += 4;
            continue;
        }
        if (c0 >= 0xF1u && c0 <= 0xF3u) {
            if (i + 3 >= n) return false;
            if ((data[i + 1] & 0xC0u) != 0x80u ||
                (data[i + 2] & 0xC0u) != 0x80u ||
                (data[i + 3] & 0xC0u) != 0x80u) {
                return false;
            }
            i += 4;
            continue;
        }
        if (c0 == 0xF4u) {
            if (i + 3 >= n) return false;
            const unsigned char c1 = data[i + 1];
            const unsigned char c2 = data[i + 2];
            const unsigned char c3 = data[i + 3];
            if (c1 < 0x80u || c1 > 0x8Fu ||
                (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) {
                return false;
            }
            i += 4;
            continue;
        }
        return false;
    }
    return true;
}

bool parse(std::string_view input,
           Value& out,
           std::string* error,
           int max_depth,
           bool reject_duplicate_keys) {
    Parser parser(input, max_depth, reject_duplicate_keys);
    return parser.run(out, error);
}

void escape_string_into(std::string& out, std::string_view input) {
    static constexpr char kHex[] = "0123456789abcdef";
    constexpr uint64_t kOnes = 0x0101010101010101ULL;
    constexpr uint64_t kHighs = 0x8080808080808080ULL;
    constexpr uint64_t kCtrl = 0x2020202020202020ULL;
    constexpr uint64_t kQuote = kOnes * static_cast<uint64_t>('"');
    constexpr uint64_t kSlash = kOnes * static_cast<uint64_t>('\\');

    out.reserve(out.size() + input.size());
    const char* data = input.data();
    const size_t n = input.size();
    size_t i = 0;
    while (i < n) {
        const size_t run_start = i;
        while (i + 8 <= n) {
            uint64_t w = 0;
            std::memcpy(&w, data + i, sizeof(w));
            const uint64_t xq = w ^ kQuote;
            const uint64_t xs = w ^ kSlash;
            const uint64_t mask =
                ((w - kCtrl) & ~w) |
                ((xq - kOnes) & ~xq) |
                ((xs - kOnes) & ~xs);
            if ((mask & kHighs) != 0) {
                break;
            }
            i += 8;
        }
        while (i < n) {
            const unsigned char c = static_cast<unsigned char>(data[i]);
            if (c < 0x20u || c == '"' || c == '\\') {
                break;
            }
            ++i;
        }
        if (i > run_start) {
            out.append(data + run_start, i - run_start);
        }
        if (i >= n) break;

        const unsigned char c = static_cast<unsigned char>(data[i++]);
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                out.append("\\u00");
                out.push_back(kHex[(c >> 4) & 0x0Fu]);
                out.push_back(kHex[c & 0x0Fu]);
                break;
        }
    }
}

std::string escape_string(std::string_view input) {
    std::string out;
    escape_string_into(out, input);
    return out;
}

void dump_into(const Value& value, std::string& out, bool spaced) {
    switch (value.type()) {
        case Type::Null:
            out.append("null");
            break;
        case Type::Bool:
            out.append(*value.as_bool() ? "true" : "false");
            break;
        case Type::Int: {
            const int64_t iv = *value.as_int();
            char buf[32];
            auto [p, ec] = std::to_chars(buf, buf + sizeof(buf), iv);
            if (ec == std::errc{}) {
                out.append(buf, static_cast<size_t>(p - buf));
            } else {
                out.append(std::to_string(iv));
            }
            break;
        }
        case Type::Double: {
            const double dv = *value.as_double();
            if (!std::isfinite(dv)) {
                out.append("null");
            } else {
                char buf[64];
                auto [p, ec] = std::to_chars(buf, buf + sizeof(buf), dv);
                if (ec == std::errc{}) {
                    out.append(buf, static_cast<size_t>(p - buf));
                } else {
                    out.push_back('0');
                }
            }
            break;
        }
        case Type::String:
            out.push_back('"');
            escape_string_into(out, *value.as_string());
            out.push_back('"');
            break;
        case Type::Array: {
            const auto& arr = *value.as_array();
            out.push_back('[');
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i > 0) out.append(spaced ? ", " : ",");
                dump_into(arr[i], out, spaced);
            }
            out.push_back(']');
            break;
        }
        case Type::Object: {
            const auto& obj = *value.as_object();
            out.push_back('{');
            for (size_t i = 0; i < obj.size(); ++i) {
                if (i > 0) out.append(spaced ? ", " : ",");
                out.push_back('"');
                escape_string_into(out, obj[i].first);
                out.append(spaced ? "\": " : "\":");
                dump_into(obj[i].second, out, spaced);
            }
            out.push_back('}');
            break;
        }
    }
}

std::string dump(const Value& value, bool spaced) {
    std::string out;
    out.reserve(64);
    dump_into(value, out, spaced);
    return out;
}

} // namespace q4::engine::json
