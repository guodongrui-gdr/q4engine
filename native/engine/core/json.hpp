#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace q4::engine::json {

namespace detail {
struct ValueAccess;
} // namespace detail

enum class Type : uint8_t {
    Null = 0,
    Bool,
    Int,
    Double,
    String,
    Array,
    Object,
};

// Strict RFC 8259 JSON DOM value.
// Objects preserve insertion order via std::vector<std::pair<std::string, Value>>
// and accelerate lookups on larger objects via an eagerly maintained O(1) hash index,
// keeping const Value::find() strictly read-only and safe for concurrent readers.
class Value {
public:
    using Array = std::vector<Value>;
    using Object = std::vector<std::pair<std::string, Value>>;
    using Variant = std::variant<
        std::nullptr_t,
        bool,
        int64_t,
        double,
        std::string,
        Array,
        Object>;

    Value() noexcept = default;
    Value(std::nullptr_t) noexcept : data_(nullptr) {}
    Value(bool v) noexcept : data_(v) {}
    Value(int v) noexcept : data_(static_cast<int64_t>(v)) {}
    Value(int64_t v) noexcept : data_(v) {}
    Value(double v) noexcept : data_(v) {}
    Value(const char* v) : data_(v != nullptr ? std::string(v) : std::string()) {}
    Value(std::string_view v) : data_(std::string(v)) {}
    Value(std::string v) noexcept : data_(std::move(v)) {}
    Value(Array v) noexcept : data_(std::move(v)) {}
    Value(Object v) noexcept : data_(std::move(v)) {
        if (std::get<Object>(data_).size() >= kIndexThreshold) {
            rebuild_index_nothrow();
        }
    }

    Value(const Value& other)
        : data_(other.data_),
          obj_index_(other.obj_index_ ? std::make_unique<ObjectIndex>(*other.obj_index_) : nullptr) {}
    Value& operator=(const Value& other) {
        if (this != &other) {
            Variant new_data = other.data_;
            std::unique_ptr<ObjectIndex> new_index =
                other.obj_index_ ? std::make_unique<ObjectIndex>(*other.obj_index_) : nullptr;
            data_ = std::move(new_data);
            obj_index_ = std::move(new_index);
        }
        return *this;
    }

    Value(Value&&) noexcept = default;
    Value& operator=(Value&&) noexcept = default;
    ~Value() noexcept = default;

    [[nodiscard]] static Value make_null() noexcept { return Value(nullptr); }
    [[nodiscard]] static Value make_array() noexcept { return Value(Array{}); }
    [[nodiscard]] static Value make_object() noexcept { return Value(Object{}); }

    [[nodiscard]] Type type() const noexcept {
        return static_cast<Type>(data_.index());
    }

    [[nodiscard]] bool is_null() const noexcept { return std::holds_alternative<std::nullptr_t>(data_); }
    [[nodiscard]] bool is_bool() const noexcept { return std::holds_alternative<bool>(data_); }
    [[nodiscard]] bool is_int() const noexcept { return std::holds_alternative<int64_t>(data_); }
    [[nodiscard]] bool is_double() const noexcept { return std::holds_alternative<double>(data_); }
    [[nodiscard]] bool is_number() const noexcept { return is_int() || is_double(); }
    [[nodiscard]] bool is_string() const noexcept { return std::holds_alternative<std::string>(data_); }
    [[nodiscard]] bool is_array() const noexcept { return std::holds_alternative<Array>(data_); }
    [[nodiscard]] bool is_object() const noexcept { return std::holds_alternative<Object>(data_); }

    [[nodiscard]] const bool* as_bool() const noexcept { return std::get_if<bool>(&data_); }
    [[nodiscard]] const int64_t* as_int() const noexcept { return std::get_if<int64_t>(&data_); }
    [[nodiscard]] const double* as_double() const noexcept { return std::get_if<double>(&data_); }
    [[nodiscard]] const std::string* as_string() const noexcept { return std::get_if<std::string>(&data_); }
    [[nodiscard]] const Array* as_array() const noexcept { return std::get_if<Array>(&data_); }
    [[nodiscard]] const Object* as_object() const noexcept { return std::get_if<Object>(&data_); }

    [[nodiscard]] std::string* as_string() noexcept { return std::get_if<std::string>(&data_); }
    [[nodiscard]] Array* as_array() noexcept { return std::get_if<Array>(&data_); }
    [[nodiscard]] Object* as_object() noexcept {
        obj_index_.reset();
        return std::get_if<Object>(&data_);
    }

    // Numeric helpers that accept either Int or Double.
    [[nodiscard]] std::optional<double> to_double() const noexcept;
    [[nodiscard]] std::optional<int64_t> to_int() const noexcept;

    // O(1) object member lookup (linear scan for tiny objects < 16 keys,
    // eagerly indexed open-addressed hash table for >= 16 keys; const find is strictly read-only).
    [[nodiscard]] const Value* find(std::string_view key) const noexcept;
    [[nodiscard]] Value* find(std::string_view key) noexcept;
    [[nodiscard]] bool contains(std::string_view key) const noexcept {
        return find(key) != nullptr;
    }

    // Insert or replace a key in an Object, preserving order for existing keys.
    // If this Value is not currently an Object, it becomes an empty Object first.
    void set(std::string key, Value val);

    // Helper for building a Value::Object vector directly with in-place upsert semantics.
    static void upsert(Object& obj, std::string key, Value val);

    [[nodiscard]] bool operator==(const Value& other) const noexcept {
        return data_ == other.data_;
    }
    [[nodiscard]] bool operator!=(const Value& other) const noexcept {
        return !(*this == other);
    }

private:
    friend struct detail::ValueAccess;

    struct ObjectIndex {
        std::vector<size_t> slots;
    };

    static constexpr size_t kIndexThreshold = 16;

    Value(Object v, std::unique_ptr<ObjectIndex> index) noexcept
        : data_(std::move(v)), obj_index_(std::move(index)) {}

    [[nodiscard]] size_t find_index(const Object& obj, std::string_view key) const noexcept;
    void rebuild_index_nothrow() noexcept;

    Variant data_{nullptr};
    std::unique_ptr<ObjectIndex> obj_index_;
};

// Strict RFC 3629 UTF-8 validation (rejects overlong encodings, lone continuation bytes,
// UTF-16 surrogates U+D800..U+DFFF, and code points > U+10FFFF).
[[nodiscard]] bool is_valid_utf8(std::string_view input) noexcept;

// Strict RFC 8259 parser.
// - Rejects unescaped control characters, invalid escapes, lone UTF-16 surrogates,
//   malformed numbers (leading zeros, trailing dots, non-finite overflow), trailing
//   commas, trailing non-whitespace tokens, and nesting deeper than max_depth.
// - Preserves full signed 64-bit integer precision for integral JSON numbers in int64 range.
// - When reject_duplicate_keys is false (default), duplicate object keys overwrite in place.
//   When true, duplicate object keys fail with an error.
bool parse(std::string_view input,
           Value& out,
           std::string* error = nullptr,
           int max_depth = 128,
           bool reject_duplicate_keys = false);

// Escape a UTF-8 string for JSON string literal content (without surrounding quotes).
void escape_string_into(std::string& out, std::string_view input);
[[nodiscard]] std::string escape_string(std::string_view input);

// Serialize a Value to JSON (compact by default; spaced=true emits ", " and ": ").
void dump_into(const Value& value, std::string& out, bool spaced = false);
[[nodiscard]] std::string dump(const Value& value, bool spaced = false);

} // namespace q4::engine::json
