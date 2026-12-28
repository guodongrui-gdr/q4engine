#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace q4::engine::kv_tier {

// ============================================================================
// Storage Tier Topology & Schema Constants
// ============================================================================
// L1 = GPU VRAM (managed by SessionPool & model engines)
// L2 = Local Host RAM (active in the initial tiered cache setup)
// L3 = Local NVMe SSD (interface reserved; intentionally disabled per config)
// L4 = Remote LAN SSD node (TCP binary protocol + cost-aware failure protection)
enum class TierKind : uint8_t {
    L2HostRam = 2,
    L3LocalSsd = 3,
    L4RemoteLan = 4,
};

enum class CacheObjectKind : uint8_t {
    KvPage = 1,    // Immutable aligned full KV page (page_tokens)
    TailState = 2, // Exact resident/SWA state + optional partial tail KV page at arbitrary committed_pos
};

inline constexpr uint32_t kBlobMagic = 0x51344B56u; // "Q4KV"
inline constexpr uint16_t kBlobSchemaVersion = 1;

// ============================================================================
// 128-bit Deterministic Content-Addressed Key (Zero external dependencies)
// ============================================================================
// Stable across process restarts and across LAN nodes so L3/L4 sharing works
// out of the box without any process-local pointers or unstable hashes.
struct CacheKey {
    uint64_t hi = 0;
    uint64_t lo = 0;

    bool is_zero() const noexcept { return hi == 0 && lo == 0; }
    bool operator==(const CacheKey& o) const noexcept = default;
    bool operator!=(const CacheKey& o) const noexcept = default;
    bool operator<(const CacheKey& o) const noexcept {
        return hi != o.hi ? hi < o.hi : lo < o.lo;
    }

    std::string to_hex() const;
};

struct CacheKeyHash {
    size_t operator()(const CacheKey& k) const noexcept {
        uint64_t x = k.hi ^ (k.lo * 0x9e3779b97f4a7c15ULL);
        x ^= x >> 33u;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33u;
        return static_cast<size_t>(x);
    }
};

// Model & KV geometry fingerprint baked into every CacheKey so different models,
// KV dtypes (BF16 vs NVFP4), MTP modes, or page sizes can never collide across
// restarts or across L4 LAN nodes.
struct ModelCacheIdentity {
    std::string arch_name;      // e.g. "qwen4_moe", "muse_glimmer"
    std::string model_id;       // e.g. "Qwen4-35B-A3B-FP8"
    std::string kv_dtype;       // e.g. "nvfp4_qsa_fp32_gdn", "bf16_global_swa2048"
    uint64_t config_hash = 0;   // SessionPool / sampling/model config hash
    uint32_t page_tokens = 0;   // Tokens per full KV page (2112 for Qwen4, 256 for Muse)
    uint32_t kv_page_bytes = 0; // Packed serialized byte size of one full KV page
    uint32_t state_bytes = 0;   // Packed serialized byte size of resident/SWA state (excluding partial page)
    uint32_t extra_flags = 0;   // Bitmask (e.g., bit 0 = mtp_enabled)
    double prefill_tokens_per_sec = 10000.0; // Used by CostAwareGate

    CacheKey fingerprint(std::string_view model_revision = {}) const noexcept;
};

// Pure-CPU deterministic 128-bit hash & IEEE CRC32C helpers (header-only inline).
namespace detail {

inline constexpr uint64_t mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31u);
}

inline void hash128_update_bytes(uint64_t& h1, uint64_t& h2,
                                 const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    while (i + 16u <= len) {
        uint64_t w0 = 0;
        uint64_t w1 = 0;
        std::memcpy(&w0, p + i, 8u);
        std::memcpy(&w1, p + i + 8u, 8u);
        h1 = mix64(h1 ^ mix64(w0 ^ 0x243f6a8885a308d3ULL));
        h2 = mix64(h2 ^ mix64(w1 ^ 0x13198a2e03707344ULL));
        const uint64_t t = h1;
        h1 = mix64(h1 + h2);
        h2 = mix64(h2 ^ (t << 17u | t >> 47u));
        i += 16u;
    }
    if (i < len) {
        uint64_t tail0 = 0;
        uint64_t tail1 = 0;
        const size_t rem = len - i;
        if (rem >= 8u) {
            std::memcpy(&tail0, p + i, 8u);
            std::memcpy(&tail1, p + i + 8u, rem - 8u);
        } else {
            std::memcpy(&tail0, p + i, rem);
        }
        h1 = mix64(h1 ^ mix64(tail0 ^ static_cast<uint64_t>(rem)));
        h2 = mix64(h2 ^ mix64(tail1 ^ (static_cast<uint64_t>(rem) << 32u)));
    }
    h1 = mix64(h1 ^ static_cast<uint64_t>(len));
    h2 = mix64(h2 ^ (static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ULL));
}

inline void hash128_update_u64(uint64_t& h1, uint64_t& h2, uint64_t v) noexcept {
    hash128_update_bytes(h1, h2, &v, sizeof(v));
}

} // namespace detail

inline CacheKey ModelCacheIdentity::fingerprint(std::string_view model_revision) const noexcept {
    uint64_t h1 = 0x6a09e667f3bcc908ULL;
    uint64_t h2 = 0xbb67ae8584caa73bULL;
    detail::hash128_update_u64(h1, h2, kBlobSchemaVersion);
    detail::hash128_update_bytes(h1, h2, arch_name.data(), arch_name.size());
    detail::hash128_update_u64(h1, h2, 0xA1ULL);
    detail::hash128_update_bytes(h1, h2, model_id.data(), model_id.size());
    detail::hash128_update_u64(h1, h2, 0xB2ULL);
    detail::hash128_update_bytes(h1, h2, kv_dtype.data(), kv_dtype.size());
    detail::hash128_update_u64(h1, h2, config_hash);
    detail::hash128_update_u64(h1, h2, page_tokens);
    detail::hash128_update_u64(h1, h2, kv_page_bytes);
    detail::hash128_update_u64(h1, h2, state_bytes);
    detail::hash128_update_u64(h1, h2, extra_flags);
    // Empty revisions preserve the existing key space. Each string is mixed
    // separately with its byte length, including embedded NULs.
    if (!model_revision.empty()) {
        detail::hash128_update_u64(h1, h2, 0xC3ULL);
        detail::hash128_update_bytes(h1, h2, model_revision.data(), model_revision.size());
    }
    return CacheKey{h1, h2};
}

inline std::string CacheKey::to_hex() const {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(32, '0');
    for (int i = 0; i < 16; ++i) {
        s[static_cast<size_t>(i)] = kHex[(hi >> (60 - i * 4)) & 0xFu];
        s[static_cast<size_t>(16 + i)] = kHex[(lo >> (60 - i * 4)) & 0xFu];
    }
    return s;
}

// Compute chained 128-bit key for an aligned full KV page or a tail state snapshot.
inline CacheKey compute_kv_page_key(const CacheKey& model_fp,
                                    const CacheKey& parent_page_key,
                                    std::span<const int32_t> page_tokens) noexcept {
    uint64_t h1 = model_fp.hi ^ 0x3c6ef372fe94f82bULL;
    uint64_t h2 = model_fp.lo ^ 0xa54ff53a5f1d36f1ULL;
    detail::hash128_update_u64(h1, h2, static_cast<uint64_t>(CacheObjectKind::KvPage));
    detail::hash128_update_u64(h1, h2, parent_page_key.hi);
    detail::hash128_update_u64(h1, h2, parent_page_key.lo);
    if (!page_tokens.empty()) {
        detail::hash128_update_bytes(h1, h2, page_tokens.data(),
                                     page_tokens.size() * sizeof(int32_t));
    }
    return CacheKey{h1, h2};
}

inline CacheKey compute_tail_state_key(const CacheKey& model_fp,
                                       const CacheKey& last_full_page_key,
                                       size_t committed_pos,
                                       std::span<const int32_t> tail_tokens) noexcept {
    uint64_t h1 = model_fp.hi ^ 0x510e527fade682d1ULL;
    uint64_t h2 = model_fp.lo ^ 0x9b05688c2b3e6c1fULL;
    detail::hash128_update_u64(h1, h2, static_cast<uint64_t>(CacheObjectKind::TailState));
    detail::hash128_update_u64(h1, h2, last_full_page_key.hi);
    detail::hash128_update_u64(h1, h2, last_full_page_key.lo);
    detail::hash128_update_u64(h1, h2, static_cast<uint64_t>(committed_pos));
    if (!tail_tokens.empty()) {
        detail::hash128_update_bytes(h1, h2, tail_tokens.data(),
                                     tail_tokens.size() * sizeof(int32_t));
    }
    return CacheKey{h1, h2};
}

// Compute full prefix key chain for all aligned full pages in `tokens`.
inline std::vector<CacheKey> compute_page_key_chain(const CacheKey& model_fp,
                                                    std::span<const int32_t> tokens,
                                                    size_t page_tokens) {
    std::vector<CacheKey> keys;
    if (page_tokens == 0 || tokens.size() < page_tokens) {
        return keys;
    }
    const size_t full_pages = tokens.size() / page_tokens;
    keys.reserve(full_pages);
    CacheKey parent{};
    for (size_t i = 0; i < full_pages; ++i) {
        const auto slice = tokens.subspan(i * page_tokens, page_tokens);
        parent = compute_kv_page_key(model_fp, parent, slice);
        keys.push_back(parent);
    }
    return keys;
}

// Software Castagnoli CRC32C fallback (table-driven, portable across all architectures).
inline uint32_t crc32c_sw(const void* data, size_t len, uint32_t seed = 0u) noexcept {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1u)) : (c >> 1u);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = ~seed;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        crc = kTable[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8u);
    }
    return ~crc;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("sse4.2")))
inline uint32_t crc32c_hw_sse42(const void* data, size_t len, uint32_t seed = 0u) noexcept {
    uint64_t crc = static_cast<uint64_t>(~seed);
    const auto* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    while (i + 8u <= len) {
        uint64_t v = 0;
        std::memcpy(&v, p + i, 8u);
        crc = __builtin_ia32_crc32di(crc, v);
        i += 8u;
    }
    uint32_t crc32 = static_cast<uint32_t>(crc);
    while (i < len) {
        crc32 = __builtin_ia32_crc32qi(crc32, p[i]);
        ++i;
    }
    return ~crc32;
}
#endif

// Castagnoli CRC32C with runtime-dispatched hardware SSE4.2 acceleration.
inline uint32_t crc32c(const void* data, size_t len, uint32_t seed = 0u) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static const bool kHasSse42 = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("sse4.2") != 0;
    }();
    if (kHasSse42) {
        return crc32c_hw_sse42(data, len, seed);
    }
#endif
    return crc32c_sw(data, len, seed);
}

// ============================================================================
// Self-Describing Serialized Blob Envelope (for L2 / L3 / L4 Integrity)
// ============================================================================
// Layout: [BlobHeader (64 bytes)] [optional token_ids (token_count * 4 B)] [payload bytes]
// Including token_ids in KvPage / TailState envelopes lets us verify EXACT token
// equality on loading back to GPU (never relying solely on hashes, preserving lossless output).
struct alignas(8) BlobHeader {
    uint32_t magic = kBlobMagic;
    uint16_t schema_version = kBlobSchemaVersion;
    uint8_t object_kind = static_cast<uint8_t>(CacheObjectKind::KvPage);
    uint8_t reserved = 0;
    uint64_t key_hi = 0;
    uint64_t key_lo = 0;
    uint64_t committed_pos = 0; // For TailState: exact committed_pos; for KvPage: page_tokens
    uint32_t token_count = 0;   // Number of int32_t tokens stored immediately after header
    uint32_t state_bytes = 0;   // For TailState: bytes of state payload before partial page KV
    uint64_t payload_bytes = 0; // Total payload bytes (state_bytes + kv_bytes)
    uint32_t payload_crc32c = 0;
    uint32_t header_crc32c = 0;
};
inline constexpr size_t kBlobHeaderBytes = 56u;
static_assert(sizeof(BlobHeader) == kBlobHeaderBytes);

namespace detail {

inline void write_u16_le(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void write_u32_le(uint8_t* dst, uint32_t v) noexcept {
    for (unsigned i = 0; i < 4u; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

inline void write_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (unsigned i = 0; i < 8u; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

inline uint16_t read_u16_le(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(src[0]) |
                                 (static_cast<uint16_t>(src[1]) << 8u));
}

inline uint32_t read_u32_le(const uint8_t* src) noexcept {
    uint32_t v = 0;
    for (unsigned i = 0; i < 4u; ++i) {
        v |= static_cast<uint32_t>(src[i]) << (i * 8u);
    }
    return v;
}

inline uint64_t read_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8u; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8u);
    }
    return v;
}

} // namespace detail

// Explicit little-endian serialization matching the packed 56-byte BlobHeader wire layout.
inline void encode_blob_header(const BlobHeader& h, uint8_t* dst) noexcept {
    detail::write_u32_le(dst + 0u, h.magic);
    detail::write_u16_le(dst + 4u, h.schema_version);
    dst[6u] = h.object_kind;
    dst[7u] = h.reserved;
    detail::write_u64_le(dst + 8u, h.key_hi);
    detail::write_u64_le(dst + 16u, h.key_lo);
    detail::write_u64_le(dst + 24u, h.committed_pos);
    detail::write_u32_le(dst + 32u, h.token_count);
    detail::write_u32_le(dst + 36u, h.state_bytes);
    detail::write_u64_le(dst + 40u, h.payload_bytes);
    detail::write_u32_le(dst + 48u, h.payload_crc32c);
    detail::write_u32_le(dst + 52u, h.header_crc32c);
}

inline bool decode_blob_header(std::span<const uint8_t> src, BlobHeader& out) noexcept {
    if (src.size() < kBlobHeaderBytes) return false;
    const uint8_t* p = src.data();
    out.magic = detail::read_u32_le(p + 0u);
    out.schema_version = detail::read_u16_le(p + 4u);
    out.object_kind = p[6u];
    out.reserved = p[7u];
    out.key_hi = detail::read_u64_le(p + 8u);
    out.key_lo = detail::read_u64_le(p + 16u);
    out.committed_pos = detail::read_u64_le(p + 24u);
    out.token_count = detail::read_u32_le(p + 32u);
    out.state_bytes = detail::read_u32_le(p + 36u);
    out.payload_bytes = detail::read_u64_le(p + 40u);
    out.payload_crc32c = detail::read_u32_le(p + 48u);
    out.header_crc32c = detail::read_u32_le(p + 52u);
    return true;
}

inline uint32_t compute_header_crc(const BlobHeader& h) noexcept {
    std::array<uint8_t, kBlobHeaderBytes> wire{};
    BlobHeader copy = h;
    copy.header_crc32c = 0;
    encode_blob_header(copy, wire.data());
    return crc32c(wire.data(), kBlobHeaderBytes - sizeof(uint32_t));
}

inline bool validate_blob_envelope(std::span<const uint8_t> raw,
                                   const CacheKey& expected_key,
                                   CacheObjectKind expected_kind,
                                   std::span<const int32_t> expected_tokens,
                                   BlobHeader& out_header,
                                   std::span<const uint8_t>& out_payload) noexcept {
    out_payload = {};
    if (!decode_blob_header(raw, out_header)) return false;
    if (out_header.magic != kBlobMagic) return false;
    if (out_header.schema_version != kBlobSchemaVersion) return false;
    if (out_header.object_kind != static_cast<uint8_t>(expected_kind)) return false;
    if (out_header.key_hi != expected_key.hi || out_header.key_lo != expected_key.lo) return false;
    if (compute_header_crc(out_header) != out_header.header_crc32c) return false;

    // Check each extent against the remaining span before taking any offsets.
    // An aligned tail has exactly zero tokens, not an unchecked token list.
    if (out_header.token_count != expected_tokens.size() ||
        out_header.state_bytes > out_header.payload_bytes ||
        (expected_kind == CacheObjectKind::KvPage && out_header.state_bytes != 0)) {
        return false;
    }
    const auto body = raw.subspan(kBlobHeaderBytes);
    if (expected_tokens.size() > body.size() / sizeof(int32_t)) return false;
    const auto payload = body.subspan(expected_tokens.size_bytes());
    if (out_header.payload_bytes != payload.size() ||
        (!expected_tokens.empty() &&
         std::memcmp(body.data(), expected_tokens.data(), expected_tokens.size_bytes()) != 0) ||
        crc32c(payload.data(), payload.size()) != out_header.payload_crc32c) {
        return false;
    }
    out_payload = payload;
    return true;
}

// ============================================================================
// Configuration, Cost-Aware Gate & Telemetry
// ============================================================================
struct KvTierConfig {
    // L2 Host RAM Tier (0.0 disables L2 completely -> zero overhead)
    double l2_capacity_gb = 0.0;
    size_t l2_staging_mb = 256;       // Pinned staging buffer size (MiB)
    bool l2_write_through = true;     // Async background backup to host RAM on full page / idle tail
    // Count exporting, queued and worker-owned blobs together, separately from L2 storage.
    size_t l2_max_pending_writes = 64;
    size_t l2_max_pending_bytes = 256u * 1024u * 1024u;
    size_t tail_index_max_bytes = 16u * 1024u * 1024u; // 0 disables continuation hints only
    double l2_bandwidth_mbps = 32000.0; // Conservative PCIe+RAM effective throughput (MB/s)

    // L3 Local NVMe SSD Tier (reserved; explicitly disabled by default)
    bool enable_l3_local_ssd = false;
    std::string l3_ssd_dir;
    double l3_capacity_gb = 0.0;
    double l3_bandwidth_mbps = 4000.0;

    // L4 Remote LAN SSD Tier (optional TCP client; tuned for 100 MB/s LAN default)
    std::string l4_endpoint;           // "host:port" (empty => L4 disabled)
    double l4_bandwidth_mbps = 100.0;  // Default 100 MB/s (~1GbE LAN)
    uint32_t l4_probe_timeout_ms = 15; // Limit network delays during cache lookup
    uint32_t l4_io_timeout_ms = 2000;  // Per-batch transfer timeout
    uint32_t l4_circuit_open_ms = 5000; // Pause-use cooldown after consecutive failures (故障保护冷却时间)
    bool l4_write_through = true;      // Replicate to L4 between requests

    // Cost-aware promotion gate: only promote from a tier when
    // est_transfer_ms < est_recompute_ms * max_transfer_to_recompute_ratio.
    double max_transfer_to_recompute_ratio = 0.65;
    size_t min_promote_tokens = 256;

    // Bounds for the prefix-anchored TailState index (FIFO across anchors).
    size_t tail_index_max_anchors = 4096;
    size_t tail_index_max_entries_per_anchor = 32;
    // Immutable checkpoint revision shared by all readers/writers of this model.
    std::string model_revision{};
    // Aggregate serialized blobs retained before one L4 promotion commits to L1.
    // Independent of the per-frame wire limit and L2 capacity. Zero disables L4 reads.
    size_t l4_max_promote_bytes = 1024u * 1024u * 1024u;

    bool enabled() const noexcept {
        // L3 local SSD backend is reserved (unimplemented unless a custom L3 plugin is
        // injected via attach_custom_tier()), so config-level enabled() matches the concrete
        // tiers instantiated by TieredKvCoordinator (L2 / L4).
        return l2_capacity_bytes() > 0 || !l4_endpoint.empty();
    }

    size_t l2_capacity_bytes() const noexcept {
        if (!std::isfinite(l2_capacity_gb) || l2_capacity_gb <= 0.0) return 0;
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        constexpr size_t kMaxSafeBytes = std::numeric_limits<size_t>::max() / 2u;
        // Clamp finite input before the GiB conversion can overflow to infinity.
        constexpr double kMaxSafeGiB = static_cast<double>(kMaxSafeBytes) / kGiB;
        if (l2_capacity_gb >= kMaxSafeGiB) return kMaxSafeBytes;
        return static_cast<size_t>(l2_capacity_gb * kGiB);
    }

    size_t l2_staging_bytes() const noexcept {
        const size_t mb = l2_staging_mb > 0 ? l2_staging_mb : 64u;
        return mb * 1024ULL * 1024ULL;
    }
};

struct CostDecision {
    bool should_promote = false;
    double est_transfer_ms = 0.0;
    double est_recompute_ms = 0.0;
};

struct CostAwareGate {
    double max_ratio = 0.65;
    size_t min_tokens = 256;

    // Evaluate whether fetching `transfer_bytes` from `tier` to recover `matched_tokens`
    // is strictly faster than local GPU prefill at `prefill_tok_per_sec`.
    CostDecision evaluate(TierKind tier,
                          size_t transfer_bytes,
                          size_t matched_tokens,
                          double tier_bandwidth_mbps,
                          double prefill_tok_per_sec) const noexcept {
        CostDecision d{};
        if (matched_tokens < min_tokens || transfer_bytes == 0 ||
            tier_bandwidth_mbps <= 0.0 || prefill_tok_per_sec <= 0.0) {
            return d;
        }
        const double fixed_rtt_ms = (tier == TierKind::L4RemoteLan) ? 1.0
                                  : (tier == TierKind::L3LocalSsd)  ? 0.25
                                                                    : 0.05;
        const double transfer_mb = static_cast<double>(transfer_bytes) / (1024.0 * 1024.0);
        d.est_transfer_ms = fixed_rtt_ms + (transfer_mb / tier_bandwidth_mbps) * 1000.0;
        d.est_recompute_ms = (static_cast<double>(matched_tokens) / prefill_tok_per_sec) * 1000.0;
        d.should_promote = (d.est_transfer_ms < d.est_recompute_ms * max_ratio);
        return d;
    }
};

struct TierBackendStats {
    TierKind kind = TierKind::L2HostRam;
    bool enabled = false;
    uint64_t capacity_bytes = 0;
    uint64_t used_bytes = 0;
    uint64_t entry_count = 0;
    uint64_t probe_calls = 0;
    uint64_t get_hits = 0;
    uint64_t get_misses = 0;
    uint64_t get_bytes = 0;
    uint64_t put_ok = 0;
    uint64_t put_rejected = 0;
    uint64_t put_bytes = 0;
    uint64_t evictions = 0;
    uint64_t io_errors = 0;
    bool circuit_open = false;
};

struct KvTierStats {
    bool enabled = false;
    TierBackendStats l2{};
    TierBackendStats l3{};
    TierBackendStats l4{};
    uint64_t promote_requests = 0;
    uint64_t promote_hits = 0;
    uint64_t promote_pages = 0;
    uint64_t promote_states = 0;
    uint64_t promote_tokens = 0;
    uint64_t promote_bytes = 0;
    double promote_latency_ms_sum = 0.0;
    uint64_t promote_cost_skips = 0;
    uint64_t promote_crc_errors = 0;
    uint64_t write_through_enqueued = 0;
    uint64_t write_through_completed = 0;
    uint64_t write_through_dropped = 0;
    uint64_t write_through_bytes = 0;
    uint64_t pending_writes = 0;
    uint64_t pending_bytes = 0;
    uint64_t tail_index_bytes = 0;
    uint64_t tail_index_evictions = 0;
};

// ============================================================================
// Pluggable Storage Tier Interface (L2 Host RAM / L3 NVMe / L4 Remote LAN)
// ============================================================================
struct ProbePrefixResult {
    size_t matched_full_pages = 0; // Longest contiguous prefix of page_keys present
    bool tail_state_present = false;
    size_t tail_state_bytes = 0;
};

class IKvTierBackend {
public:
    using SharedBlob = std::shared_ptr<const std::vector<uint8_t>>;

    virtual ~IKvTierBackend() = default;

    virtual TierKind kind() const noexcept = 0;
    virtual double bandwidth_mbps() const noexcept = 0;
    virtual bool is_healthy() const noexcept { return true; }

    // Single-RTT batch prefix probe: checks contiguous full page chain starting at
    // `start_page_index` (stopping at first miss) plus optional tail state key.
    virtual ProbePrefixResult probe_prefix(std::span<const CacheKey> page_keys,
                                           size_t start_page_index,
                                           const CacheKey* optional_tail_key) = 0;

    // Fetch raw serialized blob into `out_blob`. Returns true on hit.
    virtual bool get_blob(const CacheKey& key, std::vector<uint8_t>& out_blob) = 0;

    // Fetch a shared handle without copying. The default implementation wraps get_blob.
    virtual SharedBlob get_blob_shared(const CacheKey& key) {
        auto buf = std::make_shared<std::vector<uint8_t>>();
        if (!get_blob(key, *buf)) {
            return nullptr;
        }
        return buf;
    }

    // Batch fetch for amortized LAN RTT on L4 (default loops get_blob).
    virtual size_t get_blobs_batch(std::span<const CacheKey> keys,
                                   std::vector<std::vector<uint8_t>>& out_blobs) {
        out_blobs.resize(keys.size());
        size_t hits = 0;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (get_blob(keys[i], out_blobs[i])) {
                ++hits;
            } else {
                out_blobs[i].clear();
                break;
            }
        }
        return hits;
    }

    // Zero-copy shared handle batch fetch (default wraps get_blobs_batch).
    virtual size_t get_blobs_batch_shared(std::span<const CacheKey> keys,
                                          std::vector<SharedBlob>& out_blobs) {
        std::vector<std::vector<uint8_t>> raw;
        const size_t hits = get_blobs_batch(keys, raw);
        out_blobs.assign(keys.size(), nullptr);
        if (hits > keys.size() || hits > raw.size()) return 0;
        for (size_t i = 0; i < hits; ++i) {
            out_blobs[i] = std::make_shared<std::vector<uint8_t>>(std::move(raw[i]));
        }
        return hits;
    }

    // Store raw serialized blob (immutable content-addressed; duplicate keys are idempotent).
    virtual bool put_blob(const CacheKey& key, std::span<const uint8_t> blob) = 0;

    // Zero-copy shared handle store (default delegates to put_blob).
    virtual bool put_blob_shared(const CacheKey& key, SharedBlob blob) {
        if (!blob) return false;
        return put_blob(key, *blob);
    }

    virtual void clear() = 0;
    virtual TierBackendStats stats() const = 0;
};

// ============================================================================
// Model-Specific Thin GPU Codec Interface (implemented by models/qwen4 & models/muse)
// ============================================================================
// Keeps core/ 100% decoupled from CUDA kernels and model-specific tensor layouts.
// All transfers use caller-provided pinned staging buffers and dedicated streams.
class IKvPageCodec {
public:
    virtual ~IKvPageCodec() = default;

    virtual const ModelCacheIdentity& identity() const noexcept = 0;

    // Packed byte size for a KV page holding `valid_tokens` (<= page_tokens).
    virtual size_t serialized_kv_page_bytes(size_t valid_tokens) const noexcept = 0;

    // Packed byte size for a model's resident/SWA state at `committed_pos`
    // (excluding any partial KV page bytes, which are counted via serialized_kv_page_bytes).
    virtual size_t serialized_state_bytes(size_t committed_pos) const noexcept = 0;

    // Export one GPU KV page (first `valid_tokens`) into contiguous host buffer `dst`.
    // Must synchronize its own transfer stream before returning true.
    virtual bool export_kv_page(int32_t page_id,
                                size_t valid_tokens,
                                void* host_dst,
                                size_t host_dst_bytes) = 0;

    // Import contiguous host buffer `src` into GPU KV page (first `valid_tokens`).
    virtual bool import_kv_page(int32_t page_id,
                                size_t valid_tokens,
                                const void* host_src,
                                size_t host_src_bytes) = 0;

    // Export resident/SWA state slot at `committed_pos` into `host_dst`.
    // For pure-attention models without state slots, return true with 0 bytes.
    virtual bool export_state_slot(int32_t state_slot_id,
                                   size_t committed_pos,
                                   void* host_dst,
                                   size_t host_dst_bytes) = 0;

    // Import resident/SWA state slot at `committed_pos` from `host_src`.
    virtual bool import_state_slot(int32_t state_slot_id,
                                   size_t committed_pos,
                                   const void* host_src,
                                   size_t host_src_bytes) = 0;
};

} // namespace q4::engine::kv_tier
