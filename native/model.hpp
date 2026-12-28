#pragma once
#include <cstddef>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace q4 {
struct Shape {
    static constexpr size_t hidden = 2048, vocab = 248320, layers = 40, hc = 4, rank = 256;
    static constexpr size_t max_length = 1048576, experts = 256, active = 8;
    static constexpr bool qsa(size_t i) { return i < layers && i % 4 == 3; }
};

struct TensorView {
    std::string dtype;
    std::vector<size_t> shape;
    size_t offset{}, bytes{};
    size_t shard{};
};

inline constexpr size_t kMaxSafetensorsHeaderBytes = 100ULL * 1024ULL * 1024ULL;
inline constexpr size_t kMaxSafetensorsRank = 64;

struct SafetensorsHeader {
    size_t header_bytes{};  // 8 + header_len (byte offset where tensor data starts)
    size_t file_bytes{};    // validated total shard file size
    std::map<std::string, std::string> metadata;
    std::map<std::string, TensorView, std::less<>> tensors;
};

std::string sha256(std::span<const std::byte> bytes);

// Returns element size in bytes for a valid safetensors dtype, or 0 if invalid.
size_t safetensors_dtype_size(std::string_view dtype) noexcept;

// Strict RFC 3629 UTF-8 validator (rejects overlong sequences, UTF-16 surrogates,
// codepoints > U+10FFFF, truncated sequences, and invalid continuation bytes).
bool is_valid_utf8(std::string_view text) noexcept;

// Fuzz-proof safetensors header parser from raw prefix bytes (8-byte LE header_len + JSON).
// Validates truncation, oversized header_len, strict UTF-8, strict JSON (no duplicate keys),
// valid dtypes, overflow-safe shape/byte-size arithmetic, in-bounds and non-overlapping
// data_offsets. Throws std::runtime_error on any malformed input.
SafetensorsHeader parse_safetensors_header(
    std::span<const std::byte> raw_prefix,
    size_t file_bytes,
    size_t shard_index = 0,
    size_t max_header_bytes = kMaxSafetensorsHeaderBytes);

// Fuzz-proof safetensors header reader from a regular file on disk.
// Uses RAII file descriptors (O_RDONLY | O_CLOEXEC, plus O_NOFOLLOW when
// follow_symlinks == false) with zero fd leaks, and always validates S_ISREG via fstat.
// Throws std::runtime_error on any I/O or format violation.
SafetensorsHeader read_safetensors_header(
    const std::filesystem::path& path,
    size_t shard_index = 0,
    size_t max_header_bytes = kMaxSafetensorsHeaderBytes,
    bool follow_symlinks = false);

// Read-only safetensors weight loader. Reads tensor bytes on demand without
// writable mappings or in-place type conversions. When `index` is non-empty
// and exists on disk as a regular Q4INDEX1 TSV file, shards and tensors are
// cross-checked against it; otherwise `.safetensors` files under `root` are
// discovered and indexed automatically.
class Model {
public:
    explicit Model(const std::filesystem::path& root,
                   const std::filesystem::path& index = {});
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    const TensorView& at(std::string_view name) const;
    void read(std::string_view name, size_t offset, std::span<std::byte> out) const;
    size_t size() const { return tensors_.size(); }
private:
    std::vector<int> files_;
    std::map<std::string, TensorView, std::less<>> tensors_;
};
} // namespace q4
