#include "engine/core/image_decode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace q4::engine {

namespace {

void set_error(std::string* error, std::string msg) {
    if (error != nullptr) {
        *error = std::move(msg);
    }
}

constexpr unsigned char ascii_lower(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

bool ascii_iequals_sv(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(static_cast<unsigned char>(a[i])) !=
            ascii_lower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string_view trim_ascii_ws(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                          s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' ||
                          s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

uint16_t read_be16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

uint32_t read_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

int32_t read_le_i32(const uint8_t* p) noexcept {
    const uint32_t u = read_le32(p);
    int32_t s = 0;
    std::memcpy(&s, &u, sizeof(s));
    return s;
}

uint8_t clamp_round_u8(float v) noexcept {
    if (v <= 0.0f) return 0;
    if (v >= 255.0f) return 255;
    return static_cast<uint8_t>(v + 0.5f);
}

bool validate_image_dims(uint32_t width,
                         uint32_t height,
                         const ImageDecodeLimits& limits,
                         std::string* error) {
    if (width == 0 || height == 0) {
        set_error(error, "image dimensions must be positive");
        return false;
    }
    if (width > limits.max_width || height > limits.max_height) {
        set_error(error, "image dimensions exceed safety limit");
        return false;
    }
    const uint64_t pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (pixels > limits.max_pixels ||
        pixels > (std::numeric_limits<size_t>::max() / 3u)) {
        set_error(error, "image pixel count exceeds safety limit");
        return false;
    }
    return true;
}

// ============================================================================
// Base64 解码表
// ============================================================================

constexpr std::array<int8_t, 256> make_b64_table() noexcept {
    std::array<int8_t, 256> t{};
    for (auto& v : t) v = -1;
    for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
    for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
    for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
    t[static_cast<size_t>('+')] = 62;
    t[static_cast<size_t>('/')] = 63;
    t[static_cast<size_t>('-')] = 62; // 兼容 URL 安全 Base64
    t[static_cast<size_t>('_')] = 63;
    t[static_cast<size_t>('=')] = -3;
    t[static_cast<size_t>(' ')] = -2;
    t[static_cast<size_t>('\t')] = -2;
    t[static_cast<size_t>('\r')] = -2;
    t[static_cast<size_t>('\n')] = -2;
    return t;
}

constexpr std::array<int8_t, 256> kB64Table = make_b64_table();

// ============================================================================
// RFC 1950 (zlib) + RFC 1951 (DEFLATE) 零依赖解压
// ============================================================================

struct LsbBitReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    uint64_t buf = 0;
    int cnt = 0;

    void refill() noexcept {
        while (cnt <= 56 && pos < size) {
            buf |= static_cast<uint64_t>(data[pos++]) << cnt;
            cnt += 8;
        }
    }

    bool ensure(int n) noexcept {
        if (cnt < n) refill();
        return cnt >= n;
    }

    uint32_t read_bits_unchecked(int n) noexcept {
        const uint32_t mask = (1u << n) - 1u;
        const uint32_t val = static_cast<uint32_t>(buf) & mask;
        buf >>= n;
        cnt -= n;
        return val;
    }

    bool read_bits(int n, uint32_t& out) noexcept {
        if (n == 0) {
            out = 0;
            return true;
        }
        if (!ensure(n)) return false;
        out = read_bits_unchecked(n);
        return true;
    }

    void align_byte() noexcept {
        const int drop = cnt & 7;
        buf >>= drop;
        cnt -= drop;
    }

    bool read_aligned_bytes(uint8_t* dst, size_t n) noexcept {
        align_byte();
        size_t i = 0;
        while (i < n && cnt >= 8) {
            dst[i++] = static_cast<uint8_t>(buf & 0xFFu);
            buf >>= 8;
            cnt -= 8;
        }
        const size_t rem = n - i;
        if (rem > size - pos) return false;
        if (rem > 0) {
            std::memcpy(dst + i, data + pos, rem);
            pos += rem;
        }
        return true;
    }
};

constexpr int kDeflateMaxBits = 15;
constexpr int kDeflateFastBits = 9;
constexpr int kDeflateFastSize = 1 << kDeflateFastBits;

struct DeflateHuffman {
    std::array<uint16_t, kDeflateMaxBits + 1> count{};
    std::array<uint16_t, 288> symbols{};
    std::array<uint16_t, kDeflateFastSize> fast{}; // (len << 12) | sym，0 表示未命中
    int max_len = 0;
    bool empty = true;
};

uint32_t reverse_low_bits(uint32_t v, int bits) noexcept {
    uint32_t r = 0;
    for (int i = 0; i < bits; ++i) {
        r = (r << 1) | (v & 1u);
        v >>= 1;
    }
    return r;
}

bool build_deflate_huffman(const uint8_t* lengths,
                           int num_syms,
                           DeflateHuffman& tbl) {
    tbl.count.fill(0);
    tbl.fast.fill(0);
    tbl.max_len = 0;
    tbl.empty = true;

    for (int i = 0; i < num_syms; ++i) {
        if (lengths[i] > kDeflateMaxBits) return false;
        if (lengths[i] > 0) {
            ++tbl.count[lengths[i]];
            if (lengths[i] > tbl.max_len) tbl.max_len = lengths[i];
            tbl.empty = false;
        }
    }
    if (tbl.empty) {
        return true;
    }

    // 检查是否超出满二叉树容量。
    int left = 1;
    for (int len = 1; len <= kDeflateMaxBits; ++len) {
        left = (left << 1) - static_cast<int>(tbl.count[len]);
        if (left < 0) return false;
    }

    std::array<uint16_t, kDeflateMaxBits + 1> offs{};
    uint16_t total = 0;
    for (int len = 1; len <= kDeflateMaxBits; ++len) {
        offs[len] = total;
        total = static_cast<uint16_t>(total + tbl.count[len]);
    }

    for (int sym = 0; sym < num_syms; ++sym) {
        const uint8_t l = lengths[sym];
        if (l != 0) {
            tbl.symbols[offs[l]++] = static_cast<uint16_t>(sym);
        }
    }

    // 填充 9 位快速查表（仅覆盖长度 <= 9 的高频码字）。
    uint32_t code = 0;
    int idx = 0;
    for (int len = 1; len <= kDeflateMaxBits; ++len) {
        const int c = tbl.count[len];
        for (int k = 0; k < c; ++k) {
            if (len <= kDeflateFastBits) {
                const uint32_t rev = reverse_low_bits(code, len);
                const uint16_t entry =
                    static_cast<uint16_t>((static_cast<uint32_t>(len) << 12) | tbl.symbols[idx]);
                const uint32_t step = 1u << len;
                for (uint32_t slot = rev; slot < static_cast<uint32_t>(kDeflateFastSize);
                     slot += step) {
                    tbl.fast[slot] = entry;
                }
            }
            ++code;
            ++idx;
        }
        code <<= 1;
    }
    return true;
}

int decode_deflate_symbol(LsbBitReader& br, const DeflateHuffman& tbl) noexcept {
    if (tbl.empty) return -1;
    if (br.cnt < kDeflateFastBits) br.refill();
    if (br.cnt >= 1) {
        const uint16_t entry = tbl.fast[br.buf & (kDeflateFastSize - 1u)];
        if (entry != 0) {
            const int len = entry >> 12;
            if (len <= br.cnt) {
                br.buf >>= len;
                br.cnt -= len;
                return entry & 0x0FFFu;
            }
        }
    }
    int code = 0;
    int first = 0;
    int index = 0;
    for (int len = 1; len <= tbl.max_len; ++len) {
        if (!br.ensure(1)) return -1;
        code = (code << 1) | static_cast<int>(br.read_bits_unchecked(1));
        const int c = tbl.count[len];
        if (code - c < first) {
            return tbl.symbols[static_cast<size_t>(index + (code - first))];
        }
        index += c;
        first = (first + c) << 1;
    }
    return -1;
}

bool inflate_zlib(std::span<const uint8_t> src,
                  std::vector<uint8_t>& out,
                  size_t max_out_bytes,
                  std::string* error) {
    out.clear();
    if (src.size() < 2) {
        set_error(error, "zlib stream too short");
        return false;
    }
    const uint8_t cmf = src[0];
    const uint8_t flg = src[1];
    if ((cmf & 0x0Fu) != 8u) {
        set_error(error, "unsupported zlib compression method");
        return false;
    }
    if ((cmf >> 4) > 7u) {
        set_error(error, "invalid zlib window size");
        return false;
    }
    if (((static_cast<uint32_t>(cmf) * 256u + flg) % 31u) != 0u) {
        set_error(error, "invalid zlib header checksum");
        return false;
    }
    if ((flg & 0x20u) != 0u) {
        set_error(error, "zlib preset dictionary is not supported");
        return false;
    }

    static constexpr std::array<uint16_t, 29> kLenBase = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static constexpr std::array<uint8_t, 29> kLenExtra = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static constexpr std::array<uint16_t, 30> kDistBase = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
        8193, 12289, 16385, 24577};
    static constexpr std::array<uint8_t, 30> kDistExtra = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    static constexpr std::array<uint8_t, 19> kCodeLenOrder = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

    // 预构建固定 Huffman 表（block type 1）。
    DeflateHuffman fixed_lit{};
    DeflateHuffman fixed_dist{};
    bool fixed_ready = false;

    LsbBitReader br{src.data() + 2, src.size() - 2, 0, 0, 0};

    uint32_t bfinal = 0;
    do {
        uint32_t btype = 0;
        if (!br.read_bits(1, bfinal) || !br.read_bits(2, btype)) {
            set_error(error, "truncated DEFLATE block header");
            return false;
        }
        if (btype == 0u) {
            uint8_t hdr[4]{};
            if (!br.read_aligned_bytes(hdr, 4)) {
                set_error(error, "truncated DEFLATE stored block header");
                return false;
            }
            const uint16_t len = read_le16(hdr);
            const uint16_t nlen = read_le16(hdr + 2);
            if (static_cast<uint16_t>(len ^ 0xFFFFu) != nlen) {
                set_error(error, "corrupt DEFLATE stored block length");
                return false;
            }
            if (len > max_out_bytes || out.size() > max_out_bytes - len) {
                set_error(error, "inflated PNG stream exceeds safety limit");
                return false;
            }
            const size_t old_sz = out.size();
            out.resize(old_sz + len);
            if (len > 0 && !br.read_aligned_bytes(out.data() + old_sz, len)) {
                set_error(error, "truncated DEFLATE stored block data");
                return false;
            }
        } else if (btype == 1u || btype == 2u) {
            DeflateHuffman dyn_lit{};
            DeflateHuffman dyn_dist{};
            const DeflateHuffman* lit_tbl = nullptr;
            const DeflateHuffman* dist_tbl = nullptr;

            if (btype == 1u) {
                if (!fixed_ready) {
                    std::array<uint8_t, 288> ll{};
                    for (int i = 0; i <= 143; ++i) ll[static_cast<size_t>(i)] = 8;
                    for (int i = 144; i <= 255; ++i) ll[static_cast<size_t>(i)] = 9;
                    for (int i = 256; i <= 279; ++i) ll[static_cast<size_t>(i)] = 7;
                    for (int i = 280; i <= 287; ++i) ll[static_cast<size_t>(i)] = 8;
                    std::array<uint8_t, 32> dl{};
                    dl.fill(5);
                    build_deflate_huffman(ll.data(), 288, fixed_lit);
                    build_deflate_huffman(dl.data(), 32, fixed_dist);
                    fixed_ready = true;
                }
                lit_tbl = &fixed_lit;
                dist_tbl = &fixed_dist;
            } else {
                uint32_t hlit_r = 0, hdist_r = 0, hclen_r = 0;
                if (!br.read_bits(5, hlit_r) || !br.read_bits(5, hdist_r) ||
                    !br.read_bits(4, hclen_r)) {
                    set_error(error, "truncated DEFLATE dynamic Huffman header");
                    return false;
                }
                const int hlit = static_cast<int>(hlit_r) + 257;
                const int hdist = static_cast<int>(hdist_r) + 1;
                const int hclen = static_cast<int>(hclen_r) + 4;
                if (hlit > 286 || hdist > 30) {
                    set_error(error, "invalid DEFLATE dynamic Huffman counts");
                    return false;
                }
                std::array<uint8_t, 19> cl_lens{};
                for (int i = 0; i < hclen; ++i) {
                    uint32_t v = 0;
                    if (!br.read_bits(3, v)) {
                        set_error(error, "truncated DEFLATE code-length table");
                        return false;
                    }
                    cl_lens[kCodeLenOrder[static_cast<size_t>(i)]] = static_cast<uint8_t>(v);
                }
                DeflateHuffman cl_tbl{};
                if (!build_deflate_huffman(cl_lens.data(), 19, cl_tbl) || cl_tbl.empty) {
                    set_error(error, "invalid DEFLATE code-length Huffman tree");
                    return false;
                }
                std::array<uint8_t, 320> all_lens{};
                const int total_codes = hlit + hdist;
                int idx = 0;
                while (idx < total_codes) {
                    const int sym = decode_deflate_symbol(br, cl_tbl);
                    if (sym < 0) {
                        set_error(error, "invalid DEFLATE code-length symbol");
                        return false;
                    }
                    if (sym < 16) {
                        all_lens[static_cast<size_t>(idx++)] = static_cast<uint8_t>(sym);
                    } else if (sym == 16) {
                        if (idx == 0) {
                            set_error(error, "DEFLATE repeat symbol with no previous length");
                            return false;
                        }
                        uint32_t extra = 0;
                        if (!br.read_bits(2, extra)) {
                            set_error(error, "truncated DEFLATE repeat count");
                            return false;
                        }
                        const int rep = static_cast<int>(extra) + 3;
                        if (idx + rep > total_codes) {
                            set_error(error, "DEFLATE code-length repeat out of bounds");
                            return false;
                        }
                        const uint8_t prev = all_lens[static_cast<size_t>(idx - 1)];
                        for (int r = 0; r < rep; ++r) {
                            all_lens[static_cast<size_t>(idx++)] = prev;
                        }
                    } else if (sym == 17 || sym == 18) {
                        uint32_t extra = 0;
                        const int bits = (sym == 17) ? 3 : 7;
                        const int base = (sym == 17) ? 3 : 11;
                        if (!br.read_bits(bits, extra)) {
                            set_error(error, "truncated DEFLATE zero-run count");
                            return false;
                        }
                        const int rep = static_cast<int>(extra) + base;
                        if (idx + rep > total_codes) {
                            set_error(error, "DEFLATE zero-run out of bounds");
                            return false;
                        }
                        for (int r = 0; r < rep; ++r) {
                            all_lens[static_cast<size_t>(idx++)] = 0;
                        }
                    } else {
                        set_error(error, "invalid DEFLATE code-length symbol");
                        return false;
                    }
                }
                if (all_lens[256] == 0) {
                    set_error(error, "DEFLATE block missing end-of-block symbol");
                    return false;
                }
                if (!build_deflate_huffman(all_lens.data(), hlit, dyn_lit) ||
                    !build_deflate_huffman(all_lens.data() + hlit, hdist, dyn_dist)) {
                    set_error(error, "invalid DEFLATE dynamic Huffman tree");
                    return false;
                }
                lit_tbl = &dyn_lit;
                dist_tbl = &dyn_dist;
            }

            while (true) {
                const int sym = decode_deflate_symbol(br, *lit_tbl);
                if (sym < 0) {
                    set_error(error, "invalid DEFLATE literal/length symbol");
                    return false;
                }
                if (sym < 256) {
                    if (out.size() >= max_out_bytes) {
                        set_error(error, "inflated PNG stream exceeds safety limit");
                        return false;
                    }
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256) {
                    break;
                } else if (sym <= 285) {
                    const size_t li = static_cast<size_t>(sym - 257);
                    uint32_t lextra = 0;
                    if (!br.read_bits(kLenExtra[li], lextra)) {
                        set_error(error, "truncated DEFLATE length extra bits");
                        return false;
                    }
                    const size_t match_len = static_cast<size_t>(kLenBase[li]) + lextra;

                    const int dsym = decode_deflate_symbol(br, *dist_tbl);
                    if (dsym < 0 || dsym >= 30) {
                        set_error(error, "invalid DEFLATE distance symbol");
                        return false;
                    }
                    uint32_t dextra = 0;
                    if (!br.read_bits(kDistExtra[static_cast<size_t>(dsym)], dextra)) {
                        set_error(error, "truncated DEFLATE distance extra bits");
                        return false;
                    }
                    const size_t dist = static_cast<size_t>(kDistBase[static_cast<size_t>(dsym)]) + dextra;
                    if (dist == 0 || dist > out.size()) {
                        set_error(error, "DEFLATE distance out of bounds");
                        return false;
                    }
                    if (match_len > max_out_bytes || out.size() > max_out_bytes - match_len) {
                        set_error(error, "inflated PNG stream exceeds safety limit");
                        return false;
                    }
                    const size_t old_sz = out.size();
                    out.resize(old_sz + match_len);
                    uint8_t* dst_ptr = out.data() + old_sz;
                    const uint8_t* src_ptr = dst_ptr - dist;
                    if (dist >= match_len) {
                        std::memcpy(dst_ptr, src_ptr, match_len);
                    } else {
                        for (size_t k = 0; k < match_len; ++k) {
                            dst_ptr[k] = src_ptr[k];
                        }
                    }
                } else {
                    set_error(error, "invalid DEFLATE symbol (>285)");
                    return false;
                }
            }
        } else {
            set_error(error, "invalid DEFLATE block type 3");
            return false;
        }
    } while (bfinal == 0u);

    return true;
}

// ============================================================================
// PNG 解码器（支持灰度/RGB/调色板/带透明通道、1/2/4/8/16 位深、非隔行与 Adam7）
// ============================================================================

uint8_t paeth_predictor(uint8_t a, uint8_t b, uint8_t c) noexcept {
    const int p = static_cast<int>(a) + static_cast<int>(b) - static_cast<int>(c);
    const int pa = std::abs(p - static_cast<int>(a));
    const int pb = std::abs(p - static_cast<int>(b));
    const int pc = std::abs(p - static_cast<int>(c));
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

bool unfilter_png_row(uint8_t filter_type,
                      const uint8_t* src,
                      const uint8_t* prev,
                      uint8_t* dst,
                      size_t row_bytes,
                      size_t bpp) noexcept {
    switch (filter_type) {
        case 0:
            std::memcpy(dst, src, row_bytes);
            return true;
        case 1:
            for (size_t i = 0; i < row_bytes; ++i) {
                const uint8_t a = (i >= bpp) ? dst[i - bpp] : 0;
                dst[i] = static_cast<uint8_t>((src[i] + a) & 0xFFu);
            }
            return true;
        case 2:
            if (prev == nullptr) {
                std::memcpy(dst, src, row_bytes);
            } else {
                for (size_t i = 0; i < row_bytes; ++i) {
                    dst[i] = static_cast<uint8_t>((src[i] + prev[i]) & 0xFFu);
                }
            }
            return true;
        case 3:
            for (size_t i = 0; i < row_bytes; ++i) {
                const uint8_t a = (i >= bpp) ? dst[i - bpp] : 0;
                const uint8_t b = (prev != nullptr) ? prev[i] : 0;
                dst[i] = static_cast<uint8_t>((src[i] + ((static_cast<int>(a) + b) >> 1)) & 0xFFu);
            }
            return true;
        case 4:
            for (size_t i = 0; i < row_bytes; ++i) {
                const uint8_t a = (i >= bpp) ? dst[i - bpp] : 0;
                const uint8_t b = (prev != nullptr) ? prev[i] : 0;
                const uint8_t c = (prev != nullptr && i >= bpp) ? prev[i - bpp] : 0;
                dst[i] = static_cast<uint8_t>((src[i] + paeth_predictor(a, b, c)) & 0xFFu);
            }
            return true;
        default:
            return false;
    }
}

void unpack_png_pixel_to_rgb(const uint8_t* row,
                             uint32_t x,
                             uint8_t color_type,
                             uint8_t bit_depth,
                             const std::vector<uint8_t>& palette,
                             uint8_t& r,
                             uint8_t& g,
                             uint8_t& b) noexcept {
    if (color_type == 2) {
        if (bit_depth == 8) {
            const size_t off = static_cast<size_t>(x) * 3u;
            r = row[off];
            g = row[off + 1];
            b = row[off + 2];
        } else {
            const size_t off = static_cast<size_t>(x) * 6u;
            r = row[off];
            g = row[off + 2];
            b = row[off + 4];
        }
        return;
    }
    if (color_type == 6) {
        if (bit_depth == 8) {
            const size_t off = static_cast<size_t>(x) * 4u;
            r = row[off];
            g = row[off + 1];
            b = row[off + 2];
        } else {
            const size_t off = static_cast<size_t>(x) * 8u;
            r = row[off];
            g = row[off + 2];
            b = row[off + 4];
        }
        return;
    }
    if (color_type == 4) {
        const uint8_t gray = (bit_depth == 8)
                                 ? row[static_cast<size_t>(x) * 2u]
                                 : row[static_cast<size_t>(x) * 4u];
        r = g = b = gray;
        return;
    }
    if (color_type == 0) {
        uint8_t gray = 0;
        if (bit_depth == 8) {
            gray = row[x];
        } else if (bit_depth == 16) {
            gray = row[static_cast<size_t>(x) * 2u];
        } else {
            const uint32_t ppb = 8u / bit_depth;
            const uint32_t shift = (ppb - 1u - (x % ppb)) * bit_depth;
            const uint32_t mask = (1u << bit_depth) - 1u;
            const uint32_t val = (row[x / ppb] >> shift) & mask;
            gray = static_cast<uint8_t>((val * 255u) / mask);
        }
        r = g = b = gray;
        return;
    }
    // color_type == 3（调色板索引）
    uint32_t idx = 0;
    if (bit_depth == 8) {
        idx = row[x];
    } else {
        const uint32_t ppb = 8u / bit_depth;
        const uint32_t shift = (ppb - 1u - (x % ppb)) * bit_depth;
        const uint32_t mask = (1u << bit_depth) - 1u;
        idx = (row[x / ppb] >> shift) & mask;
    }
    const size_t poff = static_cast<size_t>(idx) * 3u;
    if (poff + 2 < palette.size()) {
        r = palette[poff];
        g = palette[poff + 1];
        b = palette[poff + 2];
    } else {
        r = g = b = 0;
    }
}

bool decode_png(std::span<const uint8_t> bytes,
                RgbImage& out,
                std::string* error,
                const ImageDecodeLimits& limits) {
    static constexpr uint8_t kSig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    if (bytes.size() < 8 || std::memcmp(bytes.data(), kSig, 8) != 0) {
        set_error(error, "invalid PNG signature");
        return false;
    }

    bool saw_ihdr = false;
    bool saw_iend = false;
    uint32_t width = 0, height = 0;
    uint8_t bit_depth = 0, color_type = 0, interlace = 0;
    std::vector<uint8_t> palette;
    std::vector<uint8_t> idat;

    size_t pos = 8;
    while (pos < bytes.size()) {
        if (bytes.size() - pos < 12) {
            set_error(error, "truncated PNG chunk header");
            return false;
        }
        const uint32_t chunk_len = read_be32(bytes.data() + pos);
        const char* ctype = reinterpret_cast<const char*>(bytes.data() + pos + 4);
        pos += 8;
        if (static_cast<size_t>(chunk_len) > bytes.size() - pos - 4) {
            set_error(error, "truncated PNG chunk data");
            return false;
        }
        const uint8_t* cdata = bytes.data() + pos;
        pos += static_cast<size_t>(chunk_len) + 4; // 跳过数据与 4 字节 CRC

        if (std::memcmp(ctype, "IHDR", 4) == 0) {
            if (saw_ihdr || chunk_len != 13) {
                set_error(error, "invalid PNG IHDR chunk");
                return false;
            }
            width = read_be32(cdata);
            height = read_be32(cdata + 4);
            bit_depth = cdata[8];
            color_type = cdata[9];
            const uint8_t compression = cdata[10];
            const uint8_t filter = cdata[11];
            interlace = cdata[12];
            if (compression != 0 || filter != 0 || interlace > 1) {
                set_error(error, "unsupported PNG compression/filter/interlace mode");
                return false;
            }
            if (!validate_image_dims(width, height, limits, error)) return false;
            bool valid_fmt = false;
            if (color_type == 0) {
                valid_fmt = (bit_depth == 1 || bit_depth == 2 || bit_depth == 4 ||
                             bit_depth == 8 || bit_depth == 16);
            } else if (color_type == 2 || color_type == 4 || color_type == 6) {
                valid_fmt = (bit_depth == 8 || bit_depth == 16);
            } else if (color_type == 3) {
                valid_fmt = (bit_depth == 1 || bit_depth == 2 || bit_depth == 4 || bit_depth == 8);
            }
            if (!valid_fmt) {
                set_error(error, "unsupported PNG color_type/bit_depth combination");
                return false;
            }
            saw_ihdr = true;
        } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
            if (chunk_len == 0 || (chunk_len % 3u) != 0u || chunk_len > 768u) {
                set_error(error, "invalid PNG PLTE chunk");
                return false;
            }
            palette.assign(cdata, cdata + chunk_len);
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            if (!saw_ihdr) {
                set_error(error, "PNG IDAT before IHDR");
                return false;
            }
            if (chunk_len > limits.max_file_bytes ||
                idat.size() > limits.max_file_bytes - chunk_len) {
                set_error(error, "PNG IDAT payload exceeds safety limit");
                return false;
            }
            idat.insert(idat.end(), cdata, cdata + chunk_len);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            saw_iend = true;
            break;
        }
    }

    if (!saw_ihdr || !saw_iend || idat.empty()) {
        set_error(error, "incomplete PNG file");
        return false;
    }
    if (color_type == 3 && palette.empty()) {
        set_error(error, "indexed PNG missing PLTE chunk");
        return false;
    }

    uint32_t channels = 1;
    if (color_type == 2) channels = 3;
    else if (color_type == 4) channels = 2;
    else if (color_type == 6) channels = 4;

    const size_t bits_per_pixel = static_cast<size_t>(channels) * bit_depth;
    const size_t bpp = std::max<size_t>(1u, (bits_per_pixel + 7u) / 8u);

    std::vector<uint8_t> raw;
    if (!inflate_zlib(idat, raw, limits.max_inflate_bytes, error)) {
        return false;
    }

    out.width = width;
    out.height = height;
    out.rgb.assign(static_cast<size_t>(width) * height * 3u, 0);

    if (interlace == 0) {
        const size_t row_bytes = (static_cast<size_t>(width) * bits_per_pixel + 7u) / 8u;
        const size_t expected = static_cast<size_t>(height) * (1u + row_bytes);
        if (raw.size() < expected) {
            set_error(error, "PNG decompressed scanlines truncated");
            return false;
        }
        std::vector<uint8_t> prev_row(row_bytes, 0);
        std::vector<uint8_t> curr_row(row_bytes, 0);
        for (uint32_t y = 0; y < height; ++y) {
            const uint8_t* line = raw.data() + static_cast<size_t>(y) * (1u + row_bytes);
            if (!unfilter_png_row(line[0], line + 1, y == 0 ? nullptr : prev_row.data(),
                                  curr_row.data(), row_bytes, bpp)) {
                set_error(error, "invalid PNG scanline filter type");
                return false;
            }
            uint8_t* dst = out.rgb.data() + static_cast<size_t>(y) * width * 3u;
            for (uint32_t x = 0; x < width; ++x) {
                unpack_png_pixel_to_rgb(curr_row.data(), x, color_type, bit_depth, palette,
                                        dst[x * 3u], dst[x * 3u + 1u], dst[x * 3u + 2u]);
            }
            std::swap(prev_row, curr_row);
        }
    } else {
        // Adam7 隔行扫描（7 趟子图）。
        static constexpr uint32_t kX0[7] = {0, 4, 0, 2, 0, 1, 0};
        static constexpr uint32_t kY0[7] = {0, 0, 4, 0, 2, 0, 1};
        static constexpr uint32_t kDx[7] = {8, 8, 4, 4, 2, 2, 1};
        static constexpr uint32_t kDy[7] = {8, 8, 8, 4, 4, 2, 2};
        size_t offset = 0;
        for (int p = 0; p < 7; ++p) {
            if (width <= kX0[p] || height <= kY0[p]) continue;
            const uint32_t pw = (width - kX0[p] + kDx[p] - 1u) / kDx[p];
            const uint32_t ph = (height - kY0[p] + kDy[p] - 1u) / kDy[p];
            const size_t row_bytes = (static_cast<size_t>(pw) * bits_per_pixel + 7u) / 8u;
            const size_t pass_bytes = static_cast<size_t>(ph) * (1u + row_bytes);
            if (pass_bytes > raw.size() - offset) {
                set_error(error, "PNG Adam7 decompressed data truncated");
                return false;
            }
            std::vector<uint8_t> prev_row(row_bytes, 0);
            std::vector<uint8_t> curr_row(row_bytes, 0);
            for (uint32_t py = 0; py < ph; ++py) {
                const uint8_t* line = raw.data() + offset + static_cast<size_t>(py) * (1u + row_bytes);
                if (!unfilter_png_row(line[0], line + 1, py == 0 ? nullptr : prev_row.data(),
                                      curr_row.data(), row_bytes, bpp)) {
                    set_error(error, "invalid PNG Adam7 scanline filter type");
                    return false;
                }
                const uint32_t y = kY0[p] + py * kDy[p];
                uint8_t* dst_row = out.rgb.data() + static_cast<size_t>(y) * width * 3u;
                for (uint32_t px = 0; px < pw; ++px) {
                    const uint32_t x = kX0[p] + px * kDx[p];
                    unpack_png_pixel_to_rgb(curr_row.data(), px, color_type, bit_depth, palette,
                                            dst_row[x * 3u], dst_row[x * 3u + 1u], dst_row[x * 3u + 2u]);
                }
                std::swap(prev_row, curr_row);
            }
            offset += pass_bytes;
        }
    }
    return true;
}

// ============================================================================
// Baseline JPEG (SOF0/SOF1) 零依赖解码器
// ============================================================================

constexpr std::array<uint8_t, 64> kJpegUnzigzag = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

struct JpegHuffman {
    bool valid = false;
    std::array<uint8_t, 17> counts{};
    std::array<uint8_t, 256> symbols{};
    std::array<int32_t, 17> max_code{};
    std::array<int32_t, 17> val_offset{};
    std::array<uint16_t, 256> fast{}; // (len << 8) | sym，0 表示未命中
};

bool build_jpeg_huffman(const uint8_t counts[16],
                        const uint8_t* syms,
                        size_t sym_count,
                        JpegHuffman& h) {
    h = JpegHuffman{};
    size_t total = 0;
    for (int i = 1; i <= 16; ++i) {
        h.counts[static_cast<size_t>(i)] = counts[i - 1];
        total += counts[i - 1];
    }
    if (total > 256 || total != sym_count) return false;
    if (total > 0) {
        std::memcpy(h.symbols.data(), syms, total);
    }

    int32_t code = 0;
    int32_t idx = 0;
    for (int len = 1; len <= 16; ++len) {
        const int c = h.counts[static_cast<size_t>(len)];
        if (c == 0) {
            h.max_code[static_cast<size_t>(len)] = -1;
            h.val_offset[static_cast<size_t>(len)] = 0;
        } else {
            h.val_offset[static_cast<size_t>(len)] = idx - code;
            for (int k = 0; k < c; ++k) {
                if (len <= 8) {
                    const int shift = 8 - len;
                    const uint16_t entry = static_cast<uint16_t>((len << 8) | h.symbols[static_cast<size_t>(idx)]);
                    const int start = code << shift;
                    const int end = (code + 1) << shift;
                    for (int s = start; s < end; ++s) {
                        h.fast[static_cast<size_t>(s)] = entry;
                    }
                }
                ++code;
                ++idx;
            }
            h.max_code[static_cast<size_t>(len)] = code - 1;
        }
        code <<= 1;
    }
    h.valid = true;
    return true;
}

struct JpegBitReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    uint32_t buf = 0;
    int cnt = 0;
    uint8_t marker = 0; // 非 0 表示读到未处理的 JPEG 标记字节

    void fill() noexcept {
        while (cnt <= 24) {
            if (marker != 0 || pos >= size) {
                // 扫描段末尾或重同步点前自动补 0 位以完成最后一个符号读取。
                return;
            }
            const uint8_t b = data[pos++];
            if (b == 0xFFu) {
                uint8_t m = 0xFFu;
                while (pos < size) {
                    m = data[pos++];
                    if (m != 0xFFu) break;
                }
                if (m == 0x00u) {
                    buf = (buf << 8) | 0xFFu;
                    cnt += 8;
                } else {
                    marker = m;
                    return;
                }
            } else {
                buf = (buf << 8) | b;
                cnt += 8;
            }
        }
    }

    int decode_huffman(const JpegHuffman& h) noexcept {
        if (!h.valid) return -1;
        if (cnt < 8) fill();
        if (cnt >= 8) {
            const uint32_t top8 = (buf >> (cnt - 8)) & 0xFFu;
            const uint16_t entry = h.fast[top8];
            if (entry != 0) {
                const int len = entry >> 8;
                cnt -= len;
                return entry & 0xFFu;
            }
        }
        int32_t code = 0;
        for (int len = 1; len <= 16; ++len) {
            if (cnt < 1) {
                fill();
                if (cnt < 1) return -1;
            }
            --cnt;
            code = (code << 1) | static_cast<int32_t>((buf >> cnt) & 1u);
            if (code <= h.max_code[static_cast<size_t>(len)]) {
                const int32_t sym_idx = code + h.val_offset[static_cast<size_t>(len)];
                if (sym_idx < 0 || sym_idx >= 256) return -1;
                return h.symbols[static_cast<size_t>(sym_idx)];
            }
        }
        return -1;
    }

    bool read_bits(int n, int& out) noexcept {
        if (n == 0) {
            out = 0;
            return true;
        }
        if (cnt < n) fill();
        if (cnt < n) return false;
        cnt -= n;
        out = static_cast<int>((buf >> cnt) & ((1u << n) - 1u));
        return true;
    }

    bool consume_restart(uint8_t expected_rst) noexcept {
        // 丢弃字节内剩余填充位，定位 RST 标记。
        cnt = 0;
        buf = 0;
        if (marker == 0) {
            while (pos < size) {
                const uint8_t b = data[pos++];
                if (b == 0xFFu) {
                    while (pos < size && data[pos] == 0xFFu) ++pos;
                    if (pos < size) {
                        marker = data[pos++];
                    }
                    break;
                }
            }
        }
        if (marker != expected_rst) return false;
        marker = 0;
        return true;
    }
};

int jpeg_extend(int v, int t) noexcept {
    if (t == 0) return 0;
    const int vt = 1 << (t - 1);
    return (v < vt) ? (v + ((-1 << t) + 1)) : v;
}

// 预计算 8x8 反离散余弦变换（IDCT）基矩阵：C[u][x] = alpha(u) * cos((2x+1)*u*pi/16)。
const std::array<std::array<float, 8>, 8>& jpeg_idct_basis() noexcept {
    static const std::array<std::array<float, 8>, 8> kBasis = []() {
        std::array<std::array<float, 8>, 8> m{};
        constexpr double kPi = 3.14159265358979323846;
        for (int u = 0; u < 8; ++u) {
            const double alpha = (u == 0) ? (1.0 / std::sqrt(8.0)) : 0.5;
            for (int x = 0; x < 8; ++x) {
                m[static_cast<size_t>(u)][static_cast<size_t>(x)] =
                    static_cast<float>(alpha * std::cos((2.0 * x + 1.0) * u * kPi / 16.0));
            }
        }
        return m;
    }();
    return kBasis;
}

void jpeg_idct_8x8(const float coeff[64], uint8_t* dst, size_t dst_stride) noexcept {
    const auto& basis = jpeg_idct_basis();
    float tmp[64];
    // 行方向 1D IDCT
    for (int r = 0; r < 8; ++r) {
        const float* row = coeff + r * 8;
        float* out = tmp + r * 8;
        for (int x = 0; x < 8; ++x) {
            float sum = 0.0f;
            for (int u = 0; u < 8; ++u) {
                sum += row[u] * basis[static_cast<size_t>(u)][static_cast<size_t>(x)];
            }
            out[x] = sum;
        }
    }
    // 列方向 1D IDCT + 电平偏移 128 + 限幅 [0, 255]
    for (int x = 0; x < 8; ++x) {
        for (int y = 0; y < 8; ++y) {
            float sum = 0.0f;
            for (int v = 0; v < 8; ++v) {
                sum += tmp[v * 8 + x] * basis[static_cast<size_t>(v)][static_cast<size_t>(y)];
            }
            dst[static_cast<size_t>(y) * dst_stride + static_cast<size_t>(x)] =
                clamp_round_u8(sum + 128.0f);
        }
    }
}

struct JpegComponent {
    uint8_t id = 0;
    uint8_t h_samp = 1;
    uint8_t v_samp = 1;
    uint8_t qt_id = 0;
    uint8_t dc_tbl = 0;
    uint8_t ac_tbl = 0;
    int32_t dc_pred = 0;
    uint32_t plane_w = 0;
    uint32_t plane_h = 0;
    std::vector<uint8_t> plane;
};

bool decode_jpeg(std::span<const uint8_t> bytes,
                 RgbImage& out,
                 std::string* error,
                 const ImageDecodeLimits& limits) {
    if (bytes.size() < 4 || bytes[0] != 0xFFu || bytes[1] != 0xD8u) {
        set_error(error, "invalid JPEG SOI marker");
        return false;
    }

    std::array<std::array<uint16_t, 64>, 4> qtables{};
    std::array<bool, 4> qt_valid{};
    std::array<JpegHuffman, 4> dc_tables{};
    std::array<JpegHuffman, 4> ac_tables{};
    uint16_t restart_interval = 0;

    bool has_sof = false;
    uint32_t width = 0, height = 0;
    int num_comp = 0;
    std::array<JpegComponent, 3> comps{};
    int adobe_transform = -1; // -1=未出现, 0=RGB, 1=YCbCr

    size_t pos = 2;
    bool decoded_scan = false;

    while (pos < bytes.size()) {
        if (bytes[pos] != 0xFFu) {
            set_error(error, "expected JPEG marker prefix 0xFF");
            return false;
        }
        while (pos < bytes.size() && bytes[pos] == 0xFFu) ++pos;
        if (pos >= bytes.size()) break;
        const uint8_t marker = bytes[pos++];

        if (marker == 0xD9u) {
            break; // EOI
        }
        if (marker == 0xD8u || (marker >= 0xD0u && marker <= 0xD7u) || marker == 0x01u) {
            continue; // 无长度标记
        }
        if (bytes.size() - pos < 2) {
            set_error(error, "truncated JPEG segment length");
            return false;
        }
        const uint16_t seg_len = read_be16(bytes.data() + pos);
        if (seg_len < 2 || static_cast<size_t>(seg_len) > bytes.size() - pos) {
            set_error(error, "invalid JPEG segment length");
            return false;
        }
        const uint8_t* seg = bytes.data() + pos + 2;
        const size_t payload_len = static_cast<size_t>(seg_len) - 2u;
        pos += seg_len;

        if (marker == 0xDBu) {
            // DQT 量化表
            size_t off = 0;
            while (off < payload_len) {
                const uint8_t pq_tq = seg[off++];
                const uint8_t pq = pq_tq >> 4;
                const uint8_t tq = pq_tq & 0x0Fu;
                if (tq >= 4 || pq > 1) {
                    set_error(error, "invalid JPEG DQT header");
                    return false;
                }
                const size_t need = (pq == 0) ? 64u : 128u;
                if (payload_len - off < need) {
                    set_error(error, "truncated JPEG DQT data");
                    return false;
                }
                for (size_t i = 0; i < 64; ++i) {
                    qtables[tq][i] = (pq == 0)
                                         ? static_cast<uint16_t>(seg[off + i])
                                         : read_be16(seg + off + i * 2u);
                }
                qt_valid[tq] = true;
                off += need;
            }
        } else if (marker == 0xC4u) {
            // DHT Huffman 表
            size_t off = 0;
            while (off < payload_len) {
                if (payload_len - off < 17) {
                    set_error(error, "truncated JPEG DHT header");
                    return false;
                }
                const uint8_t tc_th = seg[off++];
                const uint8_t tc = tc_th >> 4;
                const uint8_t th = tc_th & 0x0Fu;
                if (tc > 1 || th >= 4) {
                    set_error(error, "invalid JPEG DHT table class/id");
                    return false;
                }
                const uint8_t* counts = seg + off;
                off += 16;
                size_t total = 0;
                for (int i = 0; i < 16; ++i) total += counts[i];
                if (payload_len - off < total) {
                    set_error(error, "truncated JPEG DHT symbols");
                    return false;
                }
                JpegHuffman& dst_tbl = (tc == 0) ? dc_tables[th] : ac_tables[th];
                if (!build_jpeg_huffman(counts, seg + off, total, dst_tbl)) {
                    set_error(error, "invalid JPEG Huffman table");
                    return false;
                }
                off += total;
            }
        } else if (marker == 0xDDu) {
            if (payload_len != 2) {
                set_error(error, "invalid JPEG DRI segment");
                return false;
            }
            restart_interval = read_be16(seg);
        } else if (marker == 0xEEu) {
            // APP14 Adobe 颜色空间标记
            if (payload_len >= 12 && std::memcmp(seg, "Adobe", 5) == 0) {
                adobe_transform = static_cast<int>(seg[11]);
            }
        } else if (marker == 0xC2u) {
            set_error(error, "progressive JPEG (SOF2) is not supported; use baseline JPEG");
            return false;
        } else if (marker == 0xC0u || marker == 0xC1u) {
            if (payload_len < 6) {
                set_error(error, "truncated JPEG SOF segment");
                return false;
            }
            const uint8_t precision = seg[0];
            height = read_be16(seg + 1);
            width = read_be16(seg + 3);
            num_comp = static_cast<int>(seg[5]);
            if (precision != 8) {
                set_error(error, "only 8-bit baseline JPEG is supported");
                return false;
            }
            if (num_comp != 1 && num_comp != 3) {
                set_error(error, "only 1-channel grayscale or 3-channel RGB/YCbCr JPEG is supported");
                return false;
            }
            if (!validate_image_dims(width, height, limits, error)) return false;
            if (payload_len < static_cast<size_t>(6 + num_comp * 3)) {
                set_error(error, "truncated JPEG SOF component descriptors");
                return false;
            }
            for (int c = 0; c < num_comp; ++c) {
                comps[static_cast<size_t>(c)].id = seg[6 + c * 3];
                const uint8_t hv = seg[6 + c * 3 + 1];
                comps[static_cast<size_t>(c)].h_samp = hv >> 4;
                comps[static_cast<size_t>(c)].v_samp = hv & 0x0Fu;
                comps[static_cast<size_t>(c)].qt_id = seg[6 + c * 3 + 2];
                if (comps[static_cast<size_t>(c)].h_samp == 0 ||
                    comps[static_cast<size_t>(c)].v_samp == 0 ||
                    comps[static_cast<size_t>(c)].h_samp > 4 ||
                    comps[static_cast<size_t>(c)].v_samp > 4 ||
                    comps[static_cast<size_t>(c)].qt_id >= 4) {
                    set_error(error, "invalid JPEG component sampling factor or QT id");
                    return false;
                }
            }
            has_sof = true;
        } else if (marker == 0xDAu) {
            // SOS 开始扫描并解码熵编码数据
            if (!has_sof) {
                set_error(error, "JPEG SOS before SOF");
                return false;
            }
            if (payload_len < 1) {
                set_error(error, "truncated JPEG SOS header");
                return false;
            }
            const int ns = static_cast<int>(seg[0]);
            if (ns != num_comp || payload_len != static_cast<size_t>(1 + ns * 2 + 3)) {
                set_error(error, "non-interleaved or malformed JPEG SOS is not supported");
                return false;
            }
            std::array<int, 3> scan_order{};
            for (int i = 0; i < ns; ++i) {
                const uint8_t cid = seg[1 + i * 2];
                const uint8_t td_ta = seg[1 + i * 2 + 1];
                const uint8_t td = td_ta >> 4;
                const uint8_t ta = td_ta & 0x0Fu;
                if (td >= 4 || ta >= 4 || !dc_tables[td].valid || !ac_tables[ta].valid) {
                    set_error(error, "JPEG SOS references missing Huffman table");
                    return false;
                }
                int found = -1;
                for (int c = 0; c < num_comp; ++c) {
                    if (comps[static_cast<size_t>(c)].id == cid) {
                        found = c;
                        break;
                    }
                }
                if (found < 0) {
                    set_error(error, "JPEG SOS references unknown component id");
                    return false;
                }
                comps[static_cast<size_t>(found)].dc_tbl = td;
                comps[static_cast<size_t>(found)].ac_tbl = ta;
                scan_order[static_cast<size_t>(i)] = found;
            }
            const uint8_t ss = seg[1 + ns * 2];
            const uint8_t se = seg[1 + ns * 2 + 1];
            const uint8_t ah_al = seg[1 + ns * 2 + 2];
            if (ss != 0 || se != 63 || ah_al != 0) {
                set_error(error, "unsupported non-baseline JPEG spectral selection");
                return false;
            }

            uint32_t h_max = 1, v_max = 1;
            for (int c = 0; c < num_comp; ++c) {
                if (!qt_valid[comps[static_cast<size_t>(c)].qt_id]) {
                    set_error(error, "JPEG component references missing quantization table");
                    return false;
                }
                h_max = std::max<uint32_t>(h_max, comps[static_cast<size_t>(c)].h_samp);
                v_max = std::max<uint32_t>(v_max, comps[static_cast<size_t>(c)].v_samp);
            }

            const uint32_t mcu_w = h_max * 8u;
            const uint32_t mcu_h = v_max * 8u;
            const uint32_t mcu_cols = (width + mcu_w - 1u) / mcu_w;
            const uint32_t mcu_rows = (height + mcu_h - 1u) / mcu_h;

            for (int c = 0; c < num_comp; ++c) {
                auto& comp = comps[static_cast<size_t>(c)];
                comp.plane_w = mcu_cols * comp.h_samp * 8u;
                comp.plane_h = mcu_rows * comp.v_samp * 8u;
                const uint64_t plane_sz =
                    static_cast<uint64_t>(comp.plane_w) * static_cast<uint64_t>(comp.plane_h);
                if (plane_sz > limits.max_pixels * 2u) {
                    set_error(error, "JPEG decoded plane exceeds safety limit");
                    return false;
                }
                comp.plane.assign(static_cast<size_t>(plane_sz), 128);
                comp.dc_pred = 0;
            }

            JpegBitReader br{bytes.data() + pos, bytes.size() - pos, 0, 0, 0, 0};
            uint32_t mcu_count = 0;
            uint8_t rst_idx = 0;
            float block[64];

            for (uint32_t my = 0; my < mcu_rows; ++my) {
                for (uint32_t mx = 0; mx < mcu_cols; ++mx) {
                    if (restart_interval > 0 && mcu_count > 0 &&
                        (mcu_count % restart_interval) == 0u) {
                        const uint8_t expected_rst = static_cast<uint8_t>(0xD0u + (rst_idx & 7u));
                        if (!br.consume_restart(expected_rst)) {
                            set_error(error, "missing expected JPEG RST marker");
                            return false;
                        }
                        ++rst_idx;
                        for (int c = 0; c < num_comp; ++c) {
                            comps[static_cast<size_t>(c)].dc_pred = 0;
                        }
                    }

                    for (int si = 0; si < ns; ++si) {
                        auto& comp = comps[static_cast<size_t>(scan_order[static_cast<size_t>(si)])];
                        const auto& qt = qtables[comp.qt_id];
                        const auto& dc_h = dc_tables[comp.dc_tbl];
                        const auto& ac_h = ac_tables[comp.ac_tbl];

                        for (uint32_t bv = 0; bv < comp.v_samp; ++bv) {
                            for (uint32_t bh = 0; bh < comp.h_samp; ++bh) {
                                std::memset(block, 0, sizeof(block));

                                const int dc_cat = br.decode_huffman(dc_h);
                                if (dc_cat < 0 || dc_cat > 11) {
                                    set_error(error, "invalid JPEG DC Huffman code");
                                    return false;
                                }
                                int dc_bits = 0;
                                if (!br.read_bits(dc_cat, dc_bits)) {
                                    set_error(error, "truncated JPEG DC bits");
                                    return false;
                                }
                                comp.dc_pred += jpeg_extend(dc_bits, dc_cat);
                                block[0] = static_cast<float>(comp.dc_pred) * static_cast<float>(qt[0]);

                                int k = 1;
                                while (k < 64) {
                                    const int rs = br.decode_huffman(ac_h);
                                    if (rs < 0) {
                                        set_error(error, "invalid JPEG AC Huffman code");
                                        return false;
                                    }
                                    const int run = rs >> 4;
                                    const int cat = rs & 0x0F;
                                    if (cat == 0) {
                                        if (run == 15) {
                                            k += 16;
                                            continue;
                                        }
                                        break; // EOB
                                    }
                                    k += run;
                                    if (k >= 64) {
                                        set_error(error, "JPEG AC coefficient index out of bounds");
                                        return false;
                                    }
                                    int ac_bits = 0;
                                    if (!br.read_bits(cat, ac_bits)) {
                                        set_error(error, "truncated JPEG AC bits");
                                        return false;
                                    }
                                    const int val = jpeg_extend(ac_bits, cat);
                                    block[kJpegUnzigzag[static_cast<size_t>(k)]] =
                                        static_cast<float>(val) * static_cast<float>(qt[static_cast<size_t>(k)]);
                                    ++k;
                                }

                                const uint32_t dst_x = (mx * comp.h_samp + bh) * 8u;
                                const uint32_t dst_y = (my * comp.v_samp + bv) * 8u;
                                uint8_t* dst_ptr = comp.plane.data() +
                                                   static_cast<size_t>(dst_y) * comp.plane_w + dst_x;
                                jpeg_idct_8x8(block, dst_ptr, comp.plane_w);
                            }
                        }
                    }
                    ++mcu_count;
                }
            }

            // 将各分量平面上采样并转换为 8 位 RGB。
            out.width = width;
            out.height = height;
            out.rgb.resize(static_cast<size_t>(width) * height * 3u);

            if (num_comp == 1) {
                const auto& cy = comps[0];
                for (uint32_t y = 0; y < height; ++y) {
                    const uint8_t* srow = cy.plane.data() + static_cast<size_t>(y) * cy.plane_w;
                    uint8_t* drow = out.rgb.data() + static_cast<size_t>(y) * width * 3u;
                    for (uint32_t x = 0; x < width; ++x) {
                        const uint8_t v = srow[x];
                        drow[x * 3u] = v;
                        drow[x * 3u + 1u] = v;
                        drow[x * 3u + 2u] = v;
                    }
                }
            } else {
                const bool is_rgb =
                    (adobe_transform == 0) ||
                    (adobe_transform < 0 && comps[0].id == 'R' && comps[1].id == 'G' && comps[2].id == 'B');

                auto sample_plane = [h_max, v_max](const JpegComponent& c,
                                                   uint32_t x,
                                                   uint32_t y) noexcept -> float {
                    if (c.h_samp == h_max && c.v_samp == v_max) {
                        return static_cast<float>(c.plane[static_cast<size_t>(y) * c.plane_w + x]);
                    }
                    const float sx =
                        (static_cast<float>(x) + 0.5f) * static_cast<float>(c.h_samp) /
                            static_cast<float>(h_max) -
                        0.5f;
                    const float sy =
                        (static_cast<float>(y) + 0.5f) * static_cast<float>(c.v_samp) /
                            static_cast<float>(v_max) -
                        0.5f;
                    const int max_x = static_cast<int>(c.plane_w) - 1;
                    const int max_y = static_cast<int>(c.plane_h) - 1;
                    const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, max_x);
                    const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, max_y);
                    const int x1 = std::min(x0 + 1, max_x);
                    const int y1 = std::min(y0 + 1, max_y);
                    const float fx = std::clamp(sx - static_cast<float>(x0), 0.0f, 1.0f);
                    const float fy = std::clamp(sy - static_cast<float>(y0), 0.0f, 1.0f);
                    const float p00 = static_cast<float>(c.plane[static_cast<size_t>(y0) * c.plane_w + x0]);
                    const float p10 = static_cast<float>(c.plane[static_cast<size_t>(y0) * c.plane_w + x1]);
                    const float p01 = static_cast<float>(c.plane[static_cast<size_t>(y1) * c.plane_w + x0]);
                    const float p11 = static_cast<float>(c.plane[static_cast<size_t>(y1) * c.plane_w + x1]);
                    const float top = p00 + fx * (p10 - p00);
                    const float bot = p01 + fx * (p11 - p01);
                    return top + fy * (bot - top);
                };

                for (uint32_t y = 0; y < height; ++y) {
                    uint8_t* drow = out.rgb.data() + static_cast<size_t>(y) * width * 3u;
                    for (uint32_t x = 0; x < width; ++x) {
                        const float c0 = sample_plane(comps[0], x, y);
                        const float c1 = sample_plane(comps[1], x, y);
                        const float c2 = sample_plane(comps[2], x, y);
                        if (is_rgb) {
                            drow[x * 3u] = clamp_round_u8(c0);
                            drow[x * 3u + 1u] = clamp_round_u8(c1);
                            drow[x * 3u + 2u] = clamp_round_u8(c2);
                        } else {
                            const float cb = c1 - 128.0f;
                            const float cr = c2 - 128.0f;
                            const float r = c0 + 1.402f * cr;
                            const float g = c0 - 0.344136f * cb - 0.714136f * cr;
                            const float b = c0 + 1.772f * cb;
                            drow[x * 3u] = clamp_round_u8(r);
                            drow[x * 3u + 1u] = clamp_round_u8(g);
                            drow[x * 3u + 2u] = clamp_round_u8(b);
                        }
                    }
                }
            }
            decoded_scan = true;
            break;
        }
    }

    if (!decoded_scan) {
        set_error(error, "JPEG file contains no decodable baseline scan");
        return false;
    }
    return true;
}

// ============================================================================
// BMP 解码器（支持 24 位与 32 位未压缩图像，含正/负高度与 BI_BITFIELDS）
// ============================================================================

uint8_t extract_bitfield_u8(uint32_t px, uint32_t mask) noexcept {
    if (mask == 0) return 0;
    int shift = 0;
    uint32_t m = mask;
    while ((m & 1u) == 0u) {
        m >>= 1;
        ++shift;
    }
    const uint32_t val = (px & mask) >> shift;
    if (m == 255u) return static_cast<uint8_t>(val);
    return static_cast<uint8_t>((val * 255u) / m);
}

bool decode_bmp(std::span<const uint8_t> bytes,
                RgbImage& out,
                std::string* error,
                const ImageDecodeLimits& limits) {
    if (bytes.size() < 54 || bytes[0] != 'B' || bytes[1] != 'M') {
        set_error(error, "invalid BMP header");
        return false;
    }
    const uint32_t pixel_off = read_le32(bytes.data() + 10);
    const uint32_t dib_size = read_le32(bytes.data() + 14);
    if (dib_size < 40 || pixel_off > bytes.size()) {
        set_error(error, "unsupported or truncated BMP DIB header");
        return false;
    }
    const int32_t raw_w = read_le_i32(bytes.data() + 18);
    const int32_t raw_h = read_le_i32(bytes.data() + 22);
    const uint16_t planes = read_le16(bytes.data() + 26);
    const uint16_t bpp = read_le16(bytes.data() + 28);
    const uint32_t compression = read_le32(bytes.data() + 30);

    if (raw_w <= 0 || raw_h == 0 || raw_h == std::numeric_limits<int32_t>::min()) {
        set_error(error, "invalid BMP dimensions");
        return false;
    }
    const uint32_t width = static_cast<uint32_t>(raw_w);
    const uint32_t height = static_cast<uint32_t>(raw_h < 0 ? -raw_h : raw_h);
    const bool top_down = raw_h < 0;
    if (!validate_image_dims(width, height, limits, error)) return false;

    if (planes != 1 || (bpp != 24 && bpp != 32)) {
        set_error(error, "only 24-bit and 32-bit BMP images are supported");
        return false;
    }
    if (compression != 0 && !(compression == 3 && bpp == 32)) {
        set_error(error, "compressed BMP is not supported");
        return false;
    }

    uint32_t r_mask = 0x00FF0000u;
    uint32_t g_mask = 0x0000FF00u;
    uint32_t b_mask = 0x000000FFu;
    if (compression == 3) {
        if (bytes.size() < 66) {
            set_error(error, "truncated BMP BI_BITFIELDS masks");
            return false;
        }
        r_mask = read_le32(bytes.data() + 54);
        g_mask = read_le32(bytes.data() + 58);
        b_mask = read_le32(bytes.data() + 62);
    }

    const size_t bytes_per_px = bpp / 8u;
    const size_t row_stride = ((static_cast<size_t>(width) * bytes_per_px) + 3u) & ~size_t{3u};
    if (row_stride > (bytes.size() - pixel_off) / height) {
        set_error(error, "truncated BMP pixel data");
        return false;
    }

    out.width = width;
    out.height = height;
    out.rgb.resize(static_cast<size_t>(width) * height * 3u);

    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t src_y = top_down ? y : (height - 1u - y);
        const uint8_t* srow = bytes.data() + pixel_off + static_cast<size_t>(src_y) * row_stride;
        uint8_t* drow = out.rgb.data() + static_cast<size_t>(y) * width * 3u;
        if (bpp == 24) {
            for (uint32_t x = 0; x < width; ++x) {
                drow[x * 3u] = srow[x * 3u + 2u];
                drow[x * 3u + 1u] = srow[x * 3u + 1u];
                drow[x * 3u + 2u] = srow[x * 3u];
            }
        } else if (compression == 0) {
            for (uint32_t x = 0; x < width; ++x) {
                drow[x * 3u] = srow[x * 4u + 2u];
                drow[x * 3u + 1u] = srow[x * 4u + 1u];
                drow[x * 3u + 2u] = srow[x * 4u];
            }
        } else {
            for (uint32_t x = 0; x < width; ++x) {
                const uint32_t px = read_le32(srow + x * 4u);
                drow[x * 3u] = extract_bitfield_u8(px, r_mask);
                drow[x * 3u + 1u] = extract_bitfield_u8(px, g_mask);
                drow[x * 3u + 2u] = extract_bitfield_u8(px, b_mask);
            }
        }
    }
    return true;
}

// ============================================================================
// PPM / PGM 解码器（支持 P2/P3/P5/P6，含注释行与 16 位采样）
// ============================================================================

bool next_pnm_uint(std::span<const uint8_t> bytes, size_t& pos, uint32_t& out) noexcept {
    while (pos < bytes.size()) {
        const uint8_t c = bytes[pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') {
            ++pos;
            continue;
        }
        if (c == '#') {
            while (pos < bytes.size() && bytes[pos] != '\n') ++pos;
            continue;
        }
        break;
    }
    if (pos >= bytes.size() || bytes[pos] < '0' || bytes[pos] > '9') return false;
    uint64_t val = 0;
    while (pos < bytes.size() && bytes[pos] >= '0' && bytes[pos] <= '9') {
        val = val * 10u + static_cast<uint64_t>(bytes[pos] - '0');
        if (val > std::numeric_limits<uint32_t>::max()) return false;
        ++pos;
    }
    out = static_cast<uint32_t>(val);
    return true;
}

bool decode_pnm(std::span<const uint8_t> bytes,
                RgbImage& out,
                std::string* error,
                const ImageDecodeLimits& limits) {
    if (bytes.size() < 3 || bytes[0] != 'P') {
        set_error(error, "invalid PPM/PGM magic");
        return false;
    }
    const char kind = static_cast<char>(bytes[1]);
    if (kind != '2' && kind != '3' && kind != '5' && kind != '6') {
        set_error(error, "unsupported PNM format (expected P2/P3/P5/P6)");
        return false;
    }
    size_t pos = 2;
    uint32_t width = 0, height = 0, maxval = 0;
    if (!next_pnm_uint(bytes, pos, width) ||
        !next_pnm_uint(bytes, pos, height) ||
        !next_pnm_uint(bytes, pos, maxval)) {
        set_error(error, "malformed PPM/PGM header");
        return false;
    }
    if (!validate_image_dims(width, height, limits, error)) return false;
    if (maxval == 0 || maxval > 65535u) {
        set_error(error, "invalid PPM/PGM maxval");
        return false;
    }

    const bool is_rgb = (kind == '3' || kind == '6');
    const bool is_binary = (kind == '5' || kind == '6');
    const size_t pixels = static_cast<size_t>(width) * height;
    const size_t num_samples = pixels * (is_rgb ? 3u : 1u);

    out.width = width;
    out.height = height;
    out.rgb.resize(pixels * 3u);

    auto scale_sample = [maxval](uint32_t v) noexcept -> uint8_t {
        if (maxval == 255u) return static_cast<uint8_t>(std::min(v, 255u));
        const uint32_t clamped = std::min(v, maxval);
        return static_cast<uint8_t>((clamped * 255u + maxval / 2u) / maxval);
    };

    if (is_binary) {
        if (pos >= bytes.size() ||
            !(bytes[pos] == ' ' || bytes[pos] == '\t' || bytes[pos] == '\r' || bytes[pos] == '\n')) {
            set_error(error, "missing whitespace after PPM/PGM maxval");
            return false;
        }
        ++pos;
        const size_t sample_bytes = (maxval > 255u) ? 2u : 1u;
        if (num_samples > (bytes.size() - pos) / sample_bytes) {
            set_error(error, "truncated binary PPM/PGM pixel data");
            return false;
        }
        for (size_t i = 0; i < pixels; ++i) {
            if (is_rgb) {
                for (int c = 0; c < 3; ++c) {
                    const uint32_t s = (sample_bytes == 1u)
                                           ? bytes[pos++]
                                           : read_be16(bytes.data() + pos);
                    if (sample_bytes == 2u) pos += 2u;
                    out.rgb[i * 3u + static_cast<size_t>(c)] = scale_sample(s);
                }
            } else {
                const uint32_t s = (sample_bytes == 1u)
                                       ? bytes[pos++]
                                       : read_be16(bytes.data() + pos);
                if (sample_bytes == 2u) pos += 2u;
                const uint8_t g = scale_sample(s);
                out.rgb[i * 3u] = g;
                out.rgb[i * 3u + 1u] = g;
                out.rgb[i * 3u + 2u] = g;
            }
        }
    } else {
        for (size_t i = 0; i < pixels; ++i) {
            if (is_rgb) {
                for (int c = 0; c < 3; ++c) {
                    uint32_t s = 0;
                    if (!next_pnm_uint(bytes, pos, s)) {
                        set_error(error, "truncated ASCII PPM pixel data");
                        return false;
                    }
                    out.rgb[i * 3u + static_cast<size_t>(c)] = scale_sample(s);
                }
            } else {
                uint32_t s = 0;
                if (!next_pnm_uint(bytes, pos, s)) {
                    set_error(error, "truncated ASCII PGM pixel data");
                    return false;
                }
                const uint8_t g = scale_sample(s);
                out.rgb[i * 3u] = g;
                out.rgb[i * 3u + 1u] = g;
                out.rgb[i * 3u + 2u] = g;
            }
        }
    }
    return true;
}

// ============================================================================
// Hy4.1 缩放与 Bicubic (Catmull-Rom a = -0.5) 重采样（对齐 PIL.Image.BICUBIC）
// ============================================================================

// 与 Python 内置 round() 完全一致的“四舍六入五成双”舍入函数。
int64_t round_half_to_even(double x) noexcept {
    const double fl = std::floor(x);
    const double frac = x - fl;
    const int64_t n = static_cast<int64_t>(fl);
    if (frac > 0.5) return n + 1;
    if (frac < 0.5) return n;
    return (n & 1LL) != 0 ? (n + 1) : n;
}

// Catmull-Rom (Keys cubic, a = -0.5) 卷积核函数。
double bicubic_catmull_rom(double x) noexcept {
    x = std::abs(x);
    if (x < 1.0) {
        return ((1.5 * x - 2.5) * x) * x + 1.0;
    }
    if (x < 2.0) {
        return (((-0.5 * x + 2.5) * x) - 4.0) * x + 2.0;
    }
    return 0.0;
}

struct ResampleCoeffs {
    std::vector<int> bounds; // 每输出像素 2 个整数：[xmin, count]
    std::vector<float> weights;
    int max_ksize = 0;
};

ResampleCoeffs build_bicubic_coeffs(uint32_t in_size, uint32_t out_size) {
    ResampleCoeffs rc{};
    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    const double filterscale = (scale > 1.0) ? scale : 1.0;
    const double support = 2.0 * filterscale;
    const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    rc.max_ksize = ksize;
    rc.bounds.resize(static_cast<size_t>(out_size) * 2u);
    rc.weights.assign(static_cast<size_t>(out_size) * static_cast<size_t>(ksize), 0.0f);

    const double inv_filterscale = 1.0 / filterscale;
    for (uint32_t xx = 0; xx < out_size; ++xx) {
        const double center = (static_cast<double>(xx) + 0.5) * scale;
        int xmin = static_cast<int>(std::floor(center - support + 0.5));
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(std::floor(center + support + 0.5));
        if (xmax > static_cast<int>(in_size)) xmax = static_cast<int>(in_size);
        const int count = std::max(0, xmax - xmin);

        rc.bounds[static_cast<size_t>(xx) * 2u] = xmin;
        rc.bounds[static_cast<size_t>(xx) * 2u + 1u] = count;

        float* wptr = rc.weights.data() + static_cast<size_t>(xx) * static_cast<size_t>(ksize);
        double wsum = 0.0;
        for (int i = 0; i < count; ++i) {
            const double d = (static_cast<double>(xmin + i) + 0.5 - center) * inv_filterscale;
            const double w = bicubic_catmull_rom(d);
            wptr[i] = static_cast<float>(w);
            wsum += w;
        }
        if (wsum != 0.0) {
            const float inv = static_cast<float>(1.0 / wsum);
            for (int i = 0; i < count; ++i) {
                wptr[i] *= inv;
            }
        }
    }
    return rc;
}

void resize_rgb_bicubic(const RgbImage& src,
                        uint32_t out_w,
                        uint32_t out_h,
                        std::vector<uint8_t>& out_rgb) {
    out_rgb.resize(static_cast<size_t>(out_w) * out_h * 3u);
    if (src.width == out_w && src.height == out_h) {
        std::memcpy(out_rgb.data(), src.rgb.data(), out_rgb.size());
        return;
    }

    const ResampleCoeffs hx = build_bicubic_coeffs(src.width, out_w);
    const ResampleCoeffs vy = build_bicubic_coeffs(src.height, out_h);

    // 第 1 步：水平重采样（src.height x out_w x 3，中间缓冲使用 float 保持精度）。
    std::vector<float> tmp(static_cast<size_t>(src.height) * out_w * 3u);
    for (uint32_t y = 0; y < src.height; ++y) {
        const uint8_t* srow = src.rgb.data() + static_cast<size_t>(y) * src.width * 3u;
        float* trow = tmp.data() + static_cast<size_t>(y) * out_w * 3u;
        for (uint32_t x = 0; x < out_w; ++x) {
            const int xmin = hx.bounds[static_cast<size_t>(x) * 2u];
            const int count = hx.bounds[static_cast<size_t>(x) * 2u + 1u];
            const float* w = hx.weights.data() + static_cast<size_t>(x) * static_cast<size_t>(hx.max_ksize);
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int i = 0; i < count; ++i) {
                const float wi = w[i];
                const size_t idx = static_cast<size_t>(xmin + i) * 3u;
                r += wi * static_cast<float>(srow[idx]);
                g += wi * static_cast<float>(srow[idx + 1u]);
                b += wi * static_cast<float>(srow[idx + 2u]);
            }
            // 与 Pillow 水平/垂直两趟管线对齐，中间值限幅到 [0, 255]。
            trow[static_cast<size_t>(x) * 3u] = std::clamp(r, 0.0f, 255.0f);
            trow[static_cast<size_t>(x) * 3u + 1u] = std::clamp(g, 0.0f, 255.0f);
            trow[static_cast<size_t>(x) * 3u + 2u] = std::clamp(b, 0.0f, 255.0f);
        }
    }

    // 第 2 步：垂直重采样（out_h x out_w x 3），四舍五入限幅为 8 位 RGB。
    const size_t tmp_stride = static_cast<size_t>(out_w) * 3u;
    for (uint32_t y = 0; y < out_h; ++y) {
        const int ymin = vy.bounds[static_cast<size_t>(y) * 2u];
        const int count = vy.bounds[static_cast<size_t>(y) * 2u + 1u];
        const float* w = vy.weights.data() + static_cast<size_t>(y) * static_cast<size_t>(vy.max_ksize);
        uint8_t* drow = out_rgb.data() + static_cast<size_t>(y) * tmp_stride;
        for (uint32_t x = 0; x < out_w; ++x) {
            const size_t xoff = static_cast<size_t>(x) * 3u;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int i = 0; i < count; ++i) {
                const float wi = w[i];
                const float* prow = tmp.data() + static_cast<size_t>(ymin + i) * tmp_stride + xoff;
                r += wi * prow[0];
                g += wi * prow[1];
                b += wi * prow[2];
            }
            drow[xoff] = clamp_round_u8(r);
            drow[xoff + 1u] = clamp_round_u8(g);
            drow[xoff + 2u] = clamp_round_u8(b);
        }
    }
}

} // namespace

bool decode_base64(std::string_view input,
                   std::vector<uint8_t>& out,
                   std::string* error,
                   size_t max_output_bytes) {
    out.clear();
    out.reserve(std::min(max_output_bytes, (input.size() / 4u) * 3u + 3u));

    uint32_t accum = 0;
    int group_len = 0;
    int pad_count = 0;

    for (unsigned char ch : input) {
        const int8_t val = kB64Table[ch];
        if (val == -2) continue; // 忽略空白字符
        if (val == -1) {
            set_error(error, "invalid character in base64 data");
            return false;
        }
        if (val == -3) {
            // '=' 填充符只能出现在末尾
            if (group_len < 2 || group_len + pad_count >= 4) {
                set_error(error, "invalid base64 padding position");
                return false;
            }
            ++pad_count;
            continue;
        }
        if (pad_count > 0) {
            set_error(error, "unexpected base64 data after padding");
            return false;
        }
        accum = (accum << 6) | static_cast<uint32_t>(val);
        ++group_len;
        if (group_len == 4) {
            if (out.size() > max_output_bytes || max_output_bytes - out.size() < 3u) {
                set_error(error, "decoded base64 payload exceeds safety limit");
                return false;
            }
            out.push_back(static_cast<uint8_t>((accum >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((accum >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>(accum & 0xFFu));
            accum = 0;
            group_len = 0;
        }
    }

    if (group_len == 1) {
        set_error(error, "invalid trailing base64 quantum length");
        return false;
    }
    if (group_len == 2) {
        if (pad_count != 0 && pad_count != 2) {
            set_error(error, "mismatched base64 padding length");
            return false;
        }
        if (out.size() >= max_output_bytes) {
            set_error(error, "decoded base64 payload exceeds safety limit");
            return false;
        }
        out.push_back(static_cast<uint8_t>((accum >> 4) & 0xFFu));
    } else if (group_len == 3) {
        if (pad_count != 0 && pad_count != 1) {
            set_error(error, "mismatched base64 padding length");
            return false;
        }
        if (out.size() > max_output_bytes || max_output_bytes - out.size() < 2u) {
            set_error(error, "decoded base64 payload exceeds safety limit");
            return false;
        }
        out.push_back(static_cast<uint8_t>((accum >> 10) & 0xFFu));
        out.push_back(static_cast<uint8_t>((accum >> 2) & 0xFFu));
    } else if (pad_count != 0) {
        set_error(error, "stray base64 padding");
        return false;
    }

    return true;
}

bool decode_base64_data_uri(std::string_view uri,
                            std::string& out_mime_type,
                            std::vector<uint8_t>& out_bytes,
                            std::string* error,
                            size_t max_output_bytes) {
    out_mime_type.clear();
    out_bytes.clear();

    const std::string_view trimmed = trim_ascii_ws(uri);
    if (trimmed.size() < 5 || !ascii_iequals_sv(trimmed.substr(0, 5), "data:")) {
        set_error(error, "data URI must start with 'data:'");
        return false;
    }
    const size_t comma = trimmed.find(',', 5);
    if (comma == std::string_view::npos) {
        set_error(error, "data URI missing ',' separator");
        return false;
    }

    const std::string_view meta = trimmed.substr(5, comma - 5);
    const std::string_view payload = trimmed.substr(comma + 1);

    // 解析 "<mime>[;param=val...];base64"
    bool is_base64 = false;
    std::string_view mime_sv;
    size_t pos = 0;
    bool first = true;
    while (pos <= meta.size()) {
        const size_t semi = meta.find(';', pos);
        const std::string_view tok = trim_ascii_ws(
            (semi == std::string_view::npos) ? meta.substr(pos) : meta.substr(pos, semi - pos));
        if (first) {
            first = false;
            if (ascii_iequals_sv(tok, "base64")) {
                is_base64 = true;
            } else {
                mime_sv = tok;
            }
        } else if (ascii_iequals_sv(tok, "base64")) {
            is_base64 = true;
        }
        if (semi == std::string_view::npos) break;
        pos = semi + 1;
    }

    if (!is_base64) {
        set_error(error, "only base64-encoded data URIs are supported");
        return false;
    }

    if (mime_sv.empty()) {
        out_mime_type = "application/octet-stream";
    } else {
        out_mime_type.reserve(mime_sv.size());
        for (unsigned char c : mime_sv) {
            out_mime_type.push_back(static_cast<char>(ascii_lower(c)));
        }
    }

    return decode_base64(payload, out_bytes, error, max_output_bytes);
}

bool decode_image_bytes(std::span<const uint8_t> bytes,
                        RgbImage& out,
                        std::string* error,
                        const ImageDecodeLimits& limits) {
    out = RgbImage{};
    if (bytes.empty()) {
        set_error(error, "image data is empty");
        return false;
    }
    if (bytes.size() > limits.max_file_bytes) {
        set_error(error, "image byte stream exceeds safety limit");
        return false;
    }

    // PNG: 89 50 4E 47 0D 0A 1A 0A
    if (bytes.size() >= 8 &&
        bytes[0] == 0x89u && bytes[1] == 0x50u && bytes[2] == 0x4Eu && bytes[3] == 0x47u &&
        bytes[4] == 0x0Du && bytes[5] == 0x0Au && bytes[6] == 0x1Au && bytes[7] == 0x0Au) {
        return decode_png(bytes, out, error, limits);
    }
    // JPEG: FF D8
    if (bytes.size() >= 2 && bytes[0] == 0xFFu && bytes[1] == 0xD8u) {
        return decode_jpeg(bytes, out, error, limits);
    }
    // BMP: 'B' 'M'
    if (bytes.size() >= 2 && bytes[0] == 'B' && bytes[1] == 'M') {
        return decode_bmp(bytes, out, error, limits);
    }
    // PPM / PGM: 'P' ('2' | '3' | '5' | '6')
    if (bytes.size() >= 3 && bytes[0] == 'P' &&
        (bytes[1] == '2' || bytes[1] == '3' || bytes[1] == '5' || bytes[1] == '6')) {
        return decode_pnm(bytes, out, error, limits);
    }

    set_error(error, "unsupported image format (supported: PNG, baseline JPEG, BMP, PPM/PGM)");
    return false;
}

bool decode_image_file(const std::filesystem::path& path,
                       RgbImage& out,
                       std::string* error,
                       const ImageDecodeLimits& limits) {
    out = RgbImage{};
    std::string pstr = path.string();
    if (pstr.size() >= 7 && ascii_iequals_sv(std::string_view(pstr).substr(0, 7), "file://")) {
        pstr.erase(0, 7);
        if (pstr.size() >= 10 &&
            ascii_iequals_sv(std::string_view(pstr).substr(0, 10), "localhost/")) {
            pstr.erase(0, 9);
        }
    }
    const std::filesystem::path resolved(pstr);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(resolved, ec)) {
        set_error(error, "image file not found: " + resolved.string());
        return false;
    }
    const uintmax_t fsize = std::filesystem::file_size(resolved, ec);
    if (ec || fsize == 0) {
        set_error(error, "image file is empty or unreadable: " + resolved.string());
        return false;
    }
    if (fsize > limits.max_file_bytes) {
        set_error(error, "image file exceeds safety byte limit: " + resolved.string());
        return false;
    }

    std::ifstream ifs(resolved, std::ios::binary);
    if (!ifs.is_open()) {
        set_error(error, "failed to open image file: " + resolved.string());
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(fsize))) {
        set_error(error, "failed to read image file: " + resolved.string());
        return false;
    }
    return decode_image_bytes(buf, out, error, limits);
}

bool hy41_smart_resize(uint32_t height,
                       uint32_t width,
                       uint32_t& out_height,
                       uint32_t& out_width,
                       uint32_t factor,
                       size_t min_pixels,
                       size_t max_pixels,
                       double max_ratio,
                       std::string* error) {
    out_height = 0;
    out_width = 0;
    if (height == 0 || width == 0) {
        set_error(error, "image height and width must be positive");
        return false;
    }
    if (factor == 0) {
        set_error(error, "resize factor must be positive");
        return false;
    }
    if (min_pixels > max_pixels || max_pixels == 0) {
        set_error(error, "invalid min_pixels/max_pixels bounds");
        return false;
    }

    const double long_side = static_cast<double>(std::max(height, width));
    const double short_side = static_cast<double>(std::min(height, width));
    if (long_side / short_side > max_ratio) {
        set_error(error, "image aspect ratio exceeds maximum allowed ratio");
        return false;
    }

    const double df = static_cast<double>(factor);
    int64_t h_bar = round_half_to_even(static_cast<double>(height) / df) * static_cast<int64_t>(factor);
    int64_t w_bar = round_half_to_even(static_cast<double>(width) / df) * static_cast<int64_t>(factor);

    const double hw = static_cast<double>(height) * static_cast<double>(width);
    const uint64_t area = static_cast<uint64_t>(std::max<int64_t>(0, h_bar)) *
                          static_cast<uint64_t>(std::max<int64_t>(0, w_bar));
    if (area > static_cast<uint64_t>(max_pixels)) {
        const double beta = std::sqrt(hw / static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(
            static_cast<int64_t>(factor),
            static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / df)) *
                static_cast<int64_t>(factor));
        w_bar = std::max<int64_t>(
            static_cast<int64_t>(factor),
            static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / df)) *
                static_cast<int64_t>(factor));
    } else if (area < static_cast<uint64_t>(min_pixels)) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / hw);
        h_bar = static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / df)) *
                static_cast<int64_t>(factor);
        w_bar = static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / df)) *
                static_cast<int64_t>(factor);
    }

    if (h_bar <= 0) h_bar = static_cast<int64_t>(factor);
    if (w_bar <= 0) w_bar = static_cast<int64_t>(factor);
    if (h_bar > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
        w_bar > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        set_error(error, "resized image dimensions overflow uint32_t");
        return false;
    }

    out_height = static_cast<uint32_t>(h_bar);
    out_width = static_cast<uint32_t>(w_bar);
    return true;
}

bool hy41_preprocess_image(const RgbImage& image,
                           Hy41PreprocessedImage& out,
                           const Hy41ImagePreprocessConfig& cfg,
                           std::string* error) {
    out = Hy41PreprocessedImage{};
    if (image.width == 0 || image.height == 0) {
        set_error(error, "input RGB image has zero dimension");
        return false;
    }
    const size_t expected_bytes = static_cast<size_t>(image.width) * image.height * 3u;
    if (image.rgb.size() != expected_bytes) {
        set_error(error, "input RGB buffer size does not match width * height * 3");
        return false;
    }
    if (cfg.patch_size == 0 || cfg.merge_size == 0) {
        set_error(error, "patch_size and merge_size must be positive");
        return false;
    }
    for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(cfg.mean[c]) || !std::isfinite(cfg.std[c]) || cfg.std[c] == 0.0f) {
            set_error(error, "invalid image normalization mean/std");
            return false;
        }
    }

    const uint32_t factor = (cfg.factor > 0) ? cfg.factor : (cfg.patch_size * cfg.merge_size);
    if (factor % (cfg.patch_size * cfg.merge_size) != 0u) {
        set_error(error, "factor must be a multiple of patch_size * merge_size");
        return false;
    }

    uint32_t rh = 0, rw = 0;
    if (!hy41_smart_resize(image.height, image.width, rh, rw, factor,
                           cfg.min_pixels, cfg.max_pixels, cfg.max_aspect_ratio, error)) {
        return false;
    }

    std::vector<uint8_t> resized;
    resize_rgb_bicubic(image, rw, rh, resized);

    const uint32_t p = cfg.patch_size;
    const uint32_t grid_h = rh / p;
    const uint32_t grid_w = rw / p;
    const uint32_t merged_h = grid_h / cfg.merge_size;
    const uint32_t merged_w = grid_w / cfg.merge_size;
    const size_t num_patches = static_cast<size_t>(grid_h) * grid_w;
    const size_t patch_area = static_cast<size_t>(p) * p;
    const size_t patch_dim = 3u * patch_area;

    out.orig_width = image.width;
    out.orig_height = image.height;
    out.resized_width = rw;
    out.resized_height = rh;
    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.merged_h = merged_h;
    out.merged_w = merged_w;
    out.num_image_tokens = static_cast<size_t>(merged_h) * (static_cast<size_t>(merged_w) + 1u);
    out.patch_pixels.resize(num_patches * patch_dim);

    // 预计算每个通道 0..255 的归一化查找表：(v / 255.0 - mean) / std
    float lut[3][256];
    constexpr double kRescale = 1.0 / 255.0;
    for (int c = 0; c < 3; ++c) {
        for (int v = 0; v < 256; ++v) {
            const double scaled = static_cast<double>(v) * kRescale;
            lut[c][v] = static_cast<float>((scaled - static_cast<double>(cfg.mean[c])) /
                                           static_cast<double>(cfg.std[c]));
        }
    }

    // 行主序分块重排为 [grid_h * grid_w, 3, patch_size, patch_size]，
    // 与 HYV4VLImageProcessorPil.patchify 的 (gh, mh, gw, mw, C, ph, pw) 布局逐元素一致。
    for (uint32_t pr = 0; pr < grid_h; ++pr) {
        for (uint32_t pc = 0; pc < grid_w; ++pc) {
            const size_t patch_idx = static_cast<size_t>(pr) * grid_w + pc;
            float* dst = out.patch_pixels.data() + patch_idx * patch_dim;
            float* dst_r = dst;
            float* dst_g = dst + patch_area;
            float* dst_b = dst + 2u * patch_area;
            for (uint32_t py = 0; py < p; ++py) {
                const uint32_t y = pr * p + py;
                const uint8_t* srow = resized.data() + (static_cast<size_t>(y) * rw + pc * p) * 3u;
                const size_t row_off = static_cast<size_t>(py) * p;
                for (uint32_t px = 0; px < p; ++px) {
                    dst_r[row_off + px] = lut[0][srow[px * 3u]];
                    dst_g[row_off + px] = lut[1][srow[px * 3u + 1u]];
                    dst_b[row_off + px] = lut[2][srow[px * 3u + 2u]];
                }
            }
        }
    }
    return true;
}

} // namespace q4::engine
