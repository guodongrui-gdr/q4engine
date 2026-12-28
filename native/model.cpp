#include "model.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <openssl/sha.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace q4 {
namespace {
void require(bool ok, std::string_view msg) {
    if (!ok) throw std::runtime_error(std::string(msg));
}

class ScopedFd {
public:
    ScopedFd() = default;
    explicit ScopedFd(int fd) noexcept : fd_(fd) {}
    ~ScopedFd() { reset(); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ScopedFd(ScopedFd&& other) noexcept : fd_(other.release()) {}
    ScopedFd& operator=(ScopedFd&& other) noexcept {
        if (this != &other) {
            reset(other.release());
        }
        return *this;
    }

    int get() const noexcept { return fd_; }
    bool valid() const noexcept { return fd_ >= 0; }
    int release() noexcept {
        const int fd = fd_;
        fd_ = -1;
        return fd;
    }
    void reset(int new_fd = -1) noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
        }
        fd_ = new_fd;
    }

private:
    int fd_{-1};
};

size_t number(std::string_view s) {
    require(!s.empty(), "empty offset or dimension");
    size_t x = 0;
    const char* end = s.data() + s.size();
    auto [p, ec] = std::from_chars(s.data(), end, x);
    require(ec == std::errc{} && end == p, "invalid offset or dimension");
    return x;
}

std::vector<std::string_view> split(std::string_view s, char sep) {
    std::vector<std::string_view> parts;
    for (;;) {
        const auto n = s.find(sep);
        parts.push_back(s.substr(0, n));
        if (n == std::string_view::npos) return parts;
        s.remove_prefix(n + 1);
    }
}

void read_exact(int fd, size_t pos, std::span<std::byte> out) {
    constexpr size_t kMaxOff = static_cast<size_t>(std::numeric_limits<off_t>::max());
    constexpr size_t kMaxChunk = static_cast<size_t>(std::numeric_limits<ssize_t>::max());
    while (!out.empty()) {
        require(pos <= kMaxOff && out.size() <= kMaxOff - pos,
                "file read range exceeds off_t limit");
        const size_t want = std::min(out.size(), kMaxChunk);
        const ssize_t n = ::pread(fd, out.data(), want, static_cast<off_t>(pos));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("truncated shard or failed pread");
        const auto got = static_cast<size_t>(n);
        out = out.subspan(got);
        pos += got;
    }
}

uint64_t read_u64_le(std::span<const std::byte> bytes) {
    require(bytes.size() >= 8, "truncated safetensors header length prefix");
    uint64_t v = 0;
    for (size_t i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(std::to_integer<uint8_t>(bytes[i])) << (8u * i);
    }
    return v;
}

bool is_safe_shard_filename(std::string_view name) noexcept {
    if (name.empty() || name == "." || name == "..") return false;
    for (char c : name) {
        if (c == '/' || c == '\\' || c == '\0') return false;
    }
    return true;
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
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class SafetensorsJsonParser {
public:
    SafetensorsJsonParser(std::string_view json, size_t header_bytes, size_t file_bytes, size_t shard_index)
        : src_(json), header_bytes_(header_bytes), file_bytes_(file_bytes), shard_index_(shard_index) {}

    SafetensorsHeader parse() {
        SafetensorsHeader result{};
        result.header_bytes = header_bytes_;
        result.file_bytes = file_bytes_;

        skip_ws();
        expect('{', "safetensors header must be a JSON object");
        skip_ws();

        struct Interval {
            size_t start;
            size_t end;
        };
        std::vector<Interval> intervals;
        bool seen_metadata = false;

        if (peek() == '}') {
            ++pos_;
        } else {
            for (;;) {
                skip_ws();
                std::string key = parse_string();
                skip_ws();
                expect(':', "expected ':' after object key in safetensors header");
                skip_ws();

                if (key == "__metadata__") {
                    require(!seen_metadata, "duplicate __metadata__ key in safetensors header");
                    seen_metadata = true;
                    parse_metadata_object(result.metadata);
                } else {
                    require(!key.empty(), "empty tensor key in safetensors header");
                    require(key.find('\0') == std::string::npos, "NUL byte in safetensors tensor key");
                    require(result.tensors.find(key) == result.tensors.end(),
                            "duplicate tensor key in safetensors header: " + key);
                    size_t rel_start = 0;
                    size_t rel_end = 0;
                    TensorView tv = parse_tensor_object(rel_start, rel_end);
                    result.tensors.emplace(std::move(key), std::move(tv));
                    intervals.push_back(Interval{rel_start, rel_end});
                }

                skip_ws();
                const char c = peek();
                if (c == ',') {
                    ++pos_;
                    continue;
                }
                if (c == '}') {
                    ++pos_;
                    break;
                }
                throw std::runtime_error("expected ',' or '}' in safetensors header object");
            }
        }

        skip_ws();
        require(pos_ == src_.size(), "trailing garbage after safetensors header JSON");

        // Reject any overlapping tensor data_offsets.
        std::sort(intervals.begin(), intervals.end(), [](const Interval& a, const Interval& b) {
            return (a.start < b.start) || (a.start == b.start && a.end < b.end);
        });
        for (size_t i = 1; i < intervals.size(); ++i) {
            require(intervals[i].start >= intervals[i - 1].end,
                    "overlapping tensor data_offsets in safetensors header");
        }

        return result;
    }

private:
    char peek() const {
        require(pos_ < src_.size(), "unexpected end of safetensors header JSON");
        return src_[pos_];
    }

    void expect(char expected, std::string_view msg) {
        require(pos_ < src_.size() && src_[pos_] == expected, msg);
        ++pos_;
    }

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    uint16_t parse_hex4() {
        require(src_.size() - pos_ >= 4, "truncated \\uXXXX escape in safetensors JSON");
        uint16_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            uint16_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint16_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint16_t>(10 + (c - 'a'));
            else if (c >= 'A' && c <= 'F') d = static_cast<uint16_t>(10 + (c - 'A'));
            else throw std::runtime_error("invalid hex digit in \\uXXXX escape");
            v = static_cast<uint16_t>((v << 4) | d);
        }
        return v;
    }

    std::string parse_string() {
        expect('"', "expected JSON string in safetensors header");
        std::string out;
        while (pos_ < src_.size()) {
            const unsigned char c = static_cast<unsigned char>(src_[pos_++]);
            if (c == '"') {
                return out;
            }
            if (c < 0x20u) {
                throw std::runtime_error("unescaped control character in safetensors JSON string");
            }
            if (c == '\\') {
                require(pos_ < src_.size(), "unterminated escape in safetensors JSON string");
                const char esc = src_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        const uint16_t u1 = parse_hex4();
                        if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                            throw std::runtime_error("lone low UTF-16 surrogate in JSON string");
                        }
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                            require(src_.size() - pos_ >= 2 && src_[pos_] == '\\' && src_[pos_ + 1] == 'u',
                                    "lone high UTF-16 surrogate in JSON string");
                            pos_ += 2;
                            const uint16_t u2 = parse_hex4();
                            require(u2 >= 0xDC00u && u2 <= 0xDFFFu,
                                    "invalid low UTF-16 surrogate in JSON string");
                            const uint32_t cp =
                                0x10000u + ((static_cast<uint32_t>(u1 - 0xD800u) << 10) |
                                            static_cast<uint32_t>(u2 - 0xDC00u));
                            append_utf8(out, cp);
                        } else {
                            append_utf8(out, u1);
                        }
                        break;
                    }
                    default:
                        throw std::runtime_error("invalid escape sequence in safetensors JSON string");
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        throw std::runtime_error("unterminated JSON string in safetensors header");
    }

    size_t parse_unsigned_int() {
        require(pos_ < src_.size(), "unexpected end of JSON while parsing integer");
        const char first = src_[pos_];
        require(first >= '0' && first <= '9', "expected non-negative integer in safetensors JSON");
        uint64_t val = 0;
        if (first == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                throw std::runtime_error("leading zero in safetensors JSON integer");
            }
        } else {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                const uint64_t digit = static_cast<uint64_t>(src_[pos_++] - '0');
                require(val <= (std::numeric_limits<uint64_t>::max() - digit) / 10u,
                        "integer overflow in safetensors JSON");
                val = val * 10u + digit;
            }
        }
        if (pos_ < src_.size()) {
            const char next = src_[pos_];
            require(next != '.' && next != 'e' && next != 'E',
                    "non-integer number where unsigned integer required in safetensors JSON");
        }
        require(val <= static_cast<uint64_t>(std::numeric_limits<size_t>::max()),
                "integer exceeds size_t range in safetensors JSON");
        return static_cast<size_t>(val);
    }

    void parse_metadata_object(std::map<std::string, std::string>& meta) {
        expect('{', "__metadata__ must be a JSON object");
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return;
        }
        for (;;) {
            skip_ws();
            std::string k = parse_string();
            skip_ws();
            expect(':', "expected ':' in __metadata__ object");
            skip_ws();
            std::string v = parse_string();
            require(meta.emplace(std::move(k), std::move(v)).second,
                    "duplicate key in __metadata__ object");
            skip_ws();
            const char c = peek();
            if (c == ',') {
                ++pos_;
                continue;
            }
            if (c == '}') {
                ++pos_;
                return;
            }
            throw std::runtime_error("expected ',' or '}' in __metadata__ object");
        }
    }

    std::vector<size_t> parse_shape_array() {
        expect('[', "tensor shape must be a JSON array");
        skip_ws();
        std::vector<size_t> shape;
        if (peek() == ']') {
            ++pos_;
            return shape;
        }
        for (;;) {
            skip_ws();
            require(shape.size() < kMaxSafetensorsRank, "tensor shape exceeds maximum rank");
            shape.push_back(parse_unsigned_int());
            skip_ws();
            const char c = peek();
            if (c == ',') {
                ++pos_;
                continue;
            }
            if (c == ']') {
                ++pos_;
                return shape;
            }
            throw std::runtime_error("expected ',' or ']' in tensor shape array");
        }
    }

    std::array<size_t, 2> parse_offsets_array() {
        expect('[', "data_offsets must be a JSON array");
        skip_ws();
        const size_t start = parse_unsigned_int();
        skip_ws();
        expect(',', "data_offsets must have exactly 2 elements");
        skip_ws();
        const size_t end = parse_unsigned_int();
        skip_ws();
        expect(']', "data_offsets must have exactly 2 elements");
        return {start, end};
    }

    TensorView parse_tensor_object(size_t& rel_start_out, size_t& rel_end_out) {
        expect('{', "tensor descriptor must be a JSON object");
        skip_ws();
        bool has_dtype = false;
        bool has_shape = false;
        bool has_offsets = false;
        std::string dtype;
        std::vector<size_t> shape;
        std::array<size_t, 2> offsets{0, 0};

        require(peek() != '}', "empty tensor descriptor in safetensors header");
        for (;;) {
            skip_ws();
            const std::string field = parse_string();
            skip_ws();
            expect(':', "expected ':' in tensor descriptor");
            skip_ws();

            if (field == "dtype") {
                require(!has_dtype, "duplicate dtype field in tensor descriptor");
                dtype = parse_string();
                has_dtype = true;
            } else if (field == "shape") {
                require(!has_shape, "duplicate shape field in tensor descriptor");
                shape = parse_shape_array();
                has_shape = true;
            } else if (field == "data_offsets") {
                require(!has_offsets, "duplicate data_offsets field in tensor descriptor");
                offsets = parse_offsets_array();
                has_offsets = true;
            } else {
                throw std::runtime_error("unknown field in safetensors tensor descriptor: " + field);
            }

            skip_ws();
            const char c = peek();
            if (c == ',') {
                ++pos_;
                continue;
            }
            if (c == '}') {
                ++pos_;
                break;
            }
            throw std::runtime_error("expected ',' or '}' in tensor descriptor");
        }

        require(has_dtype && has_shape && has_offsets,
                "incomplete tensor descriptor in safetensors header");

        const size_t elem_size = safetensors_dtype_size(dtype);
        require(elem_size != 0, "invalid or unsupported safetensors dtype: " + dtype);

        size_t num_elems = 1;
        for (size_t dim : shape) {
            if (dim == 0) {
                num_elems = 0;
            } else if (num_elems > 0) {
                require(dim <= std::numeric_limits<size_t>::max() / num_elems,
                        "tensor shape element count overflow");
                num_elems *= dim;
            }
        }
        require(num_elems <= std::numeric_limits<size_t>::max() / elem_size,
                "tensor byte size overflow");
        const size_t expected_bytes = num_elems * elem_size;

        const size_t rel_start = offsets[0];
        const size_t rel_end = offsets[1];
        require(rel_start <= rel_end, "reversed tensor data_offsets (start > end)");
        const size_t span_bytes = rel_end - rel_start;
        require(span_bytes == expected_bytes,
                "tensor data_offsets byte length does not match shape * dtype");

        const size_t data_section_bytes = file_bytes_ - header_bytes_;
        require(rel_start <= data_section_bytes && rel_end <= data_section_bytes,
                "tensor data_offsets out of file bounds");
        constexpr size_t kMaxOff = static_cast<size_t>(std::numeric_limits<off_t>::max());
        require(rel_end <= kMaxOff && header_bytes_ <= kMaxOff - rel_end,
                "tensor absolute file offset exceeds off_t range");

        rel_start_out = rel_start;
        rel_end_out = rel_end;

        TensorView tv{};
        tv.dtype = std::move(dtype);
        tv.shape = std::move(shape);
        tv.offset = header_bytes_ + rel_start;
        tv.bytes = span_bytes;
        tv.shard = shard_index_;
        return tv;
    }

    std::string_view src_;
    size_t pos_{0};
    size_t header_bytes_{0};
    size_t file_bytes_{0};
    size_t shard_index_{0};
};

} // namespace

std::string sha256(std::span<const std::byte> bytes) {
    std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
    require(SHA256(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(), digest.data()),
            "SHA256 failure");
    std::string hex;
    hex.reserve(SHA256_DIGEST_LENGTH * 2);
    for (unsigned int v : digest) {
        hex.push_back("0123456789abcdef"[v >> 4]);
        hex.push_back("0123456789abcdef"[v & 15]);
    }
    return hex;
}

size_t safetensors_dtype_size(std::string_view dtype) noexcept {
    if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" ||
        dtype == "F8_E4M3" || dtype == "F8_E5M2") {
        return 1;
    }
    if (dtype == "I16" || dtype == "U16" || dtype == "F16" || dtype == "BF16") {
        return 2;
    }
    if (dtype == "I32" || dtype == "U32" || dtype == "F32") {
        return 4;
    }
    if (dtype == "I64" || dtype == "U64" || dtype == "F64") {
        return 8;
    }
    return 0;
}

bool is_valid_utf8(std::string_view text) noexcept {
    const auto* p = reinterpret_cast<const unsigned char*>(text.data());
    const size_t n = text.size();
    auto is_cont = [](unsigned char c) noexcept { return (c & 0xC0u) == 0x80u; };

    size_t i = 0;
    while (i < n) {
        const unsigned char b0 = p[i];
        if (b0 <= 0x7Fu) {
            ++i;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n || !is_cont(p[i + 1])) return false;
            i += 2;
        } else if (b0 == 0xE0u) {
            if (i + 2 >= n || p[i + 1] < 0xA0u || p[i + 1] > 0xBFu || !is_cont(p[i + 2])) {
                return false;
            }
            i += 3;
        } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
            if (i + 2 >= n || !is_cont(p[i + 1]) || !is_cont(p[i + 2])) return false;
            i += 3;
        } else if (b0 == 0xEDu) {
            // Reject UTF-16 surrogates U+D800..U+DFFF (0xED 0xA0..0xBF).
            if (i + 2 >= n || p[i + 1] < 0x80u || p[i + 1] > 0x9Fu || !is_cont(p[i + 2])) {
                return false;
            }
            i += 3;
        } else if (b0 == 0xF0u) {
            if (i + 3 >= n || p[i + 1] < 0x90u || p[i + 1] > 0xBFu ||
                !is_cont(p[i + 2]) || !is_cont(p[i + 3])) {
                return false;
            }
            i += 4;
        } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
            if (i + 3 >= n || !is_cont(p[i + 1]) || !is_cont(p[i + 2]) || !is_cont(p[i + 3])) {
                return false;
            }
            i += 4;
        } else if (b0 == 0xF4u) {
            if (i + 3 >= n || p[i + 1] < 0x80u || p[i + 1] > 0x8Fu ||
                !is_cont(p[i + 2]) || !is_cont(p[i + 3])) {
                return false;
            }
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

SafetensorsHeader parse_safetensors_header(
    std::span<const std::byte> raw_prefix,
    size_t file_bytes,
    size_t shard_index,
    size_t max_header_bytes) {
    require(file_bytes >= 8 && raw_prefix.size() >= 8,
            "truncated safetensors file: shorter than 8-byte header length");
    const uint64_t header_len_u64 = read_u64_le(raw_prefix);
    require(header_len_u64 >= 2, "invalid safetensors header_len (< 2 bytes)");
    const size_t effective_max = std::min(max_header_bytes, kMaxSafetensorsHeaderBytes);
    require(header_len_u64 <= static_cast<uint64_t>(effective_max),
            "oversized safetensors header_len");
    require(header_len_u64 <= std::numeric_limits<uint64_t>::max() - 8u,
            "safetensors header_len overflow");
    const uint64_t total_header_u64 = header_len_u64 + 8u;
    require(total_header_u64 <= static_cast<uint64_t>(std::numeric_limits<size_t>::max()),
            "safetensors header size exceeds size_t");
    const size_t header_len = static_cast<size_t>(header_len_u64);
    const size_t header_bytes = static_cast<size_t>(total_header_u64);
    require(header_bytes <= file_bytes,
            "truncated safetensors file: header_len exceeds file size");
    require(raw_prefix.size() >= header_bytes,
            "truncated safetensors prefix buffer: shorter than 8 + header_len");

    const std::string_view json_sv(
        reinterpret_cast<const char*>(raw_prefix.data() + 8), header_len);
    require(json_sv.find('\0') == std::string_view::npos,
            "embedded NUL byte in safetensors header");
    require(is_valid_utf8(json_sv), "invalid UTF-8 in safetensors header");

    SafetensorsJsonParser parser(json_sv, header_bytes, file_bytes, shard_index);
    return parser.parse();
}

namespace {
SafetensorsHeader read_safetensors_header_from_fd(
    int fd,
    size_t file_bytes,
    size_t shard_index,
    size_t max_header_bytes) {
    require(file_bytes >= 8, "truncated safetensors file");
    std::array<std::byte, 8> len_buf{};
    read_exact(fd, 0, len_buf);
    const uint64_t header_len_u64 = read_u64_le(len_buf);
    require(header_len_u64 >= 2, "invalid safetensors header_len (< 2 bytes)");
    const size_t effective_max = std::min(max_header_bytes, kMaxSafetensorsHeaderBytes);
    require(header_len_u64 <= static_cast<uint64_t>(effective_max),
            "oversized safetensors header_len");
    require(header_len_u64 <= std::numeric_limits<uint64_t>::max() - 8u,
            "safetensors header_len overflow");
    const uint64_t header_bytes_u64 = header_len_u64 + 8u;
    require(header_bytes_u64 <= static_cast<uint64_t>(file_bytes),
            "truncated safetensors file: header_len exceeds file size");

    const size_t header_bytes = static_cast<size_t>(header_bytes_u64);
    std::vector<std::byte> prefix(header_bytes);
    std::copy(len_buf.begin(), len_buf.end(), prefix.begin());
    read_exact(fd, 8, std::span<std::byte>(prefix.data() + 8, header_bytes - 8));

    return parse_safetensors_header(prefix, file_bytes, shard_index, effective_max);
}
} // namespace

SafetensorsHeader read_safetensors_header(
    const std::filesystem::path& path,
    size_t shard_index,
    size_t max_header_bytes,
    bool follow_symlinks) {
    const int open_flags = O_RDONLY | O_CLOEXEC | (follow_symlinks ? 0 : O_NOFOLLOW);
    ScopedFd fd(::open(path.c_str(), open_flags));
    if (!fd.valid()) {
        throw std::runtime_error("cannot open safetensors file: " + path.string());
    }
    struct stat st{};
    require(::fstat(fd.get(), &st) == 0 && S_ISREG(st.st_mode),
            "safetensors path is not a regular file: " + path.string());
    require(st.st_size >= 8, "truncated safetensors file: " + path.string());
    const size_t file_bytes = static_cast<size_t>(st.st_size);
    return read_safetensors_header_from_fd(fd.get(), file_bytes, shard_index, max_header_bytes);
}

Model::Model(const std::filesystem::path& root, const std::filesystem::path& index) {
    bool use_index = false;
    if (!index.empty()) {
        std::error_code ec;
        if (std::filesystem::is_regular_file(index, ec) && !ec) {
            use_index = true;
        } else if (std::filesystem::exists(index, ec) && !ec) {
            throw std::runtime_error("Q4 index path is not a regular file: " + index.string());
        }
    }

    if (use_index) {
        std::ifstream file(index, std::ios::binary | std::ios::ate);
        const std::streamoff raw_len =
            file ? static_cast<std::streamoff>(file.tellg()) : std::streamoff{-1};
        if (!file || raw_len <= 0 || raw_len > 16 * 1024 * 1024) {
            throw std::runtime_error("missing or oversized Q4 index: " + index.string());
        }
        std::string raw(static_cast<size_t>(raw_len), '\0');
        file.seekg(0);
        file.read(raw.data(), static_cast<std::streamsize>(raw.size()));
        require(file.good(), "failed to read Q4 index: " + index.string());

        std::map<std::string_view, size_t> ids;
        std::vector<size_t> size, cursor;
        std::vector<SafetensorsHeader> parsed_headers;
        try {
            bool saw_header = false;
            for (auto line : split(raw, '\n')) {
                if (line.empty()) continue;
                if (!saw_header) {
                    require(line == "Q4INDEX1", "invalid Q4 index header (expected Q4INDEX1)");
                    saw_header = true;
                    continue;
                }
                auto f = split(line, '\t');
                if (f[0] == "F" && f.size() == 4) {
                    require(is_safe_shard_filename(f[1]), "unsafe shard filename in Q4 index");
                    const size_t length = number(f[2]);
                    require(length >= 10 && length <= kMaxSafetensorsHeaderBytes + 8,
                            "invalid shard header length in Q4 index");
                    const auto path = root / f[1];
                    ScopedFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
                    if (!fd.valid()) throw std::runtime_error("cannot read shard " + path.string());
                    struct stat st{};
                    require(::fstat(fd.get(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 10,
                            "bad shard type or truncated shard");
                    const size_t file_size = static_cast<size_t>(st.st_size);
                    require(length <= file_size, "shard header length exceeds file size");
                    std::vector<std::byte> header(length);
                    read_exact(fd.get(), 0, header);
                    require(sha256(header) == f[3], "shard header SHA-256 does not match Q4 index");

                    const size_t shard_id = files_.size();
                    SafetensorsHeader parsed = parse_safetensors_header(header, file_size, shard_id);
                    require(parsed.header_bytes == length, "safetensors header length mismatch");

                    const bool inserted = ids.emplace(f[1], shard_id).second;
                    require(inserted, "duplicate shard entry in Q4 index");
                    files_.push_back(fd.get());
                    fd.release();
                    size.push_back(file_size);
                    cursor.push_back(length);
                    parsed_headers.push_back(std::move(parsed));
                } else if (f[0] == "T" && f.size() == 7) {
                    auto id_it = ids.find(f[1]);
                    require(id_it != ids.end(), "unknown shard in Q4 tensor record");
                    const size_t shard = id_it->second;
                    TensorView tv{};
                    tv.shard = shard;
                    tv.dtype = std::string(f[3]);
                    require(safetensors_dtype_size(tv.dtype) != 0,
                            "invalid dtype in Q4 tensor record");
                    tv.offset = number(f[5]);
                    tv.bytes = number(f[6]);
                    if (!f[4].empty()) {
                        for (auto s : split(f[4], ',')) tv.shape.push_back(number(s));
                    }
                    require(tv.offset == cursor.at(shard), "noncontiguous tensor");
                    require(cursor[shard] <= size.at(shard) &&
                                tv.bytes <= size.at(shard) - cursor[shard],
                            "tensor exceeds shard size");

                    const auto& hdr_tensors = parsed_headers.at(shard).tensors;
                    auto hdr_it = hdr_tensors.find(f[2]);
                    require(hdr_it != hdr_tensors.end(),
                            "index tensor missing from safetensors header");
                    const TensorView& expected = hdr_it->second;
                    require(expected.dtype == tv.dtype && expected.shape == tv.shape &&
                                expected.offset == tv.offset && expected.bytes == tv.bytes,
                            "index tensor metadata mismatches safetensors header");

                    auto [t_it, inserted] = tensors_.emplace(std::string(f[2]), std::move(tv));
                    require(inserted, "duplicate tensor entry in Q4 index");
                    cursor[shard] += t_it->second.bytes;
                } else {
                    throw std::runtime_error("bad Q4 record");
                }
            }
            require(saw_header && size == cursor && !files_.empty() && !tensors_.empty(),
                    "shard extents do not match Q4 index");
        } catch (...) {
            for (int fd : files_) ::close(fd);
            files_.clear();
            tensors_.clear();
            throw;
        }
        return;
    }

    // No index file provided or present on disk: discover regular *.safetensors files directly.
    std::error_code ec;
    require(std::filesystem::is_directory(root, ec) && !ec,
            "model directory does not exist or is not a directory: " + root.string());

    std::vector<std::string> shard_names;
    std::filesystem::directory_iterator it(root, ec);
    require(!ec, "cannot scan model directory: " + root.string());
    for (const std::filesystem::directory_iterator end; it != end; it.increment(ec)) {
        require(!ec, "failed while scanning model directory: " + root.string());
        std::error_code st_ec;
        const auto st = it->symlink_status(st_ec);
        if (st_ec || !std::filesystem::is_regular_file(st)) continue;
        const std::string fname = it->path().filename().string();
        if (std::string_view(fname).ends_with(".safetensors")) {
            require(is_safe_shard_filename(fname), "unsafe shard filename: " + fname);
            shard_names.push_back(fname);
        }
    }
    require(!ec, "failed while scanning model directory: " + root.string());
    require(!shard_names.empty(), "no .safetensors shard files found in " + root.string());
    std::sort(shard_names.begin(), shard_names.end());

    files_.reserve(shard_names.size());
    try {
        for (const std::string& shard_name : shard_names) {
            const auto path = root / shard_name;
            ScopedFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
            if (!fd.valid()) {
                throw std::runtime_error("cannot read shard " + path.string());
            }
            struct stat st{};
            require(::fstat(fd.get(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 10,
                    "bad shard type or truncated shard: " + path.string());
            const size_t file_size = static_cast<size_t>(st.st_size);
            const size_t shard_id = files_.size();
            SafetensorsHeader parsed = read_safetensors_header_from_fd(
                fd.get(), file_size, shard_id, kMaxSafetensorsHeaderBytes);

            files_.push_back(fd.get());
            fd.release();
            for (auto& [name, tv] : parsed.tensors) {
                const bool inserted = tensors_.emplace(name, std::move(tv)).second;
                require(inserted, "duplicate tensor across safetensors shards: " + name);
            }
        }
        require(!files_.empty() && !tensors_.empty(),
                "no tensors found in safetensors shards under " + root.string());
    } catch (...) {
        for (int fd : files_) ::close(fd);
        files_.clear();
        tensors_.clear();
        throw;
    }
}

Model::~Model() {
    for (int fd : files_) ::close(fd);
}

const TensorView& Model::at(std::string_view name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::out_of_range("unknown tensor " + std::string(name));
    return it->second;
}

void Model::read(std::string_view name, size_t offset, std::span<std::byte> out) const {
    const auto& t = at(name);
    if (offset > t.bytes || out.size() > t.bytes - offset) {
        throw std::out_of_range("out of tensor bounds");
    }
    if (t.offset > std::numeric_limits<size_t>::max() - offset) {
        throw std::out_of_range("tensor read offset overflow");
    }
    const size_t abs_pos = t.offset + offset;
    constexpr size_t kMaxOff = static_cast<size_t>(std::numeric_limits<off_t>::max());
    if (abs_pos > kMaxOff || out.size() > kMaxOff - abs_pos) {
        throw std::out_of_range("tensor read exceeds off_t range");
    }
    read_exact(files_.at(t.shard), abs_pos, out);
}
} // namespace q4
