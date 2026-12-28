#include "engine/core/kv_tier/coordinator.hpp"
#include "engine/core/kv_tier/l2_host_tier.hpp"
#include "engine/core/kv_tier/l4_remote_tier.hpp"
#include "engine/core/kv_tier/types.hpp"
#include "l4_loopback_server.hpp"
#include "test_common.hpp"

#include <arpa/inet.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace q4::engine::kv_tier;

namespace {

#define CHECK(expr) Q4_TEST_CHECK(expr)

std::vector<int32_t> make_tokens(size_t n, uint32_t seed = 100u) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        const uint64_t v =
            (static_cast<uint64_t>(seed) * 1315423911ULL + i * 2654435761ULL) & 0x3FFFFULL;
        out[i] = static_cast<int32_t>(v);
    }
    return out;
}

std::vector<uint8_t> make_pattern_bytes(size_t len, uint32_t seed) {
    std::vector<uint8_t> out(len);
    uint64_t x = static_cast<uint64_t>(seed) ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < len; ++i) {
        x = detail::mix64(x + i);
        out[i] = static_cast<uint8_t>(x & 0xFFu);
    }
    return out;
}

// ============================================================================
// In-memory Mock IKvPageCodec simulating GPU L1 pages & resident state slots
// ============================================================================
class MockKvPageCodec final : public IKvPageCodec {
public:
    std::atomic<size_t> page_exports{0};
    std::atomic<size_t> state_exports{0};
    std::atomic<bool> throw_next_export{false};

    explicit MockKvPageCodec(ModelCacheIdentity id, size_t bytes_per_token = 64u)
        : id_(std::move(id)), bytes_per_token_(bytes_per_token) {}

    const ModelCacheIdentity& identity() const noexcept override { return id_; }

    size_t serialized_kv_page_bytes(size_t valid_tokens) const noexcept override {
        return valid_tokens * bytes_per_token_;
    }

    size_t serialized_state_bytes(size_t /*committed_pos*/) const noexcept override {
        return id_.state_bytes;
    }

    bool export_kv_page(int32_t page_id,
                        size_t valid_tokens,
                        void* host_dst,
                        size_t host_dst_bytes) override {
        ++page_exports;
        if (throw_next_export.exchange(false)) throw std::runtime_error("mock export error");
        std::lock_guard<std::mutex> lock(mu_);
        const size_t need = serialized_kv_page_bytes(valid_tokens);
        if (host_dst_bytes < need) return false;
        auto it = pages_.find(page_id);
        if (it == pages_.end() || it->second.size() < need) return false;
        if (need > 0) {
            std::memcpy(host_dst, it->second.data(), need);
        }
        return true;
    }

    bool import_kv_page(int32_t page_id,
                        size_t valid_tokens,
                        const void* host_src,
                        size_t host_src_bytes) override {
        std::lock_guard<std::mutex> lock(mu_);
        const size_t need = serialized_kv_page_bytes(valid_tokens);
        if (host_src_bytes != need) return false;
        auto& buf = pages_[page_id];
        buf.resize(need);
        if (need > 0) {
            std::memcpy(buf.data(), host_src, need);
        }
        return true;
    }

    bool export_state_slot(int32_t state_slot_id,
                           size_t committed_pos,
                           void* host_dst,
                           size_t host_dst_bytes) override {
        ++state_exports;
        std::lock_guard<std::mutex> lock(mu_);
        const size_t need = serialized_state_bytes(committed_pos);
        if (host_dst_bytes < need) return false;
        if (need == 0) return true;
        auto it = states_.find(state_slot_id);
        if (it == states_.end() || it->second.size() != need) return false;
        std::memcpy(host_dst, it->second.data(), need);
        return true;
    }

    bool import_state_slot(int32_t state_slot_id,
                           size_t committed_pos,
                           const void* host_src,
                           size_t host_src_bytes) override {
        std::lock_guard<std::mutex> lock(mu_);
        const size_t need = serialized_state_bytes(committed_pos);
        if (host_src_bytes != need) return false;
        if (need == 0) return true;
        auto& buf = states_[state_slot_id];
        buf.resize(need);
        std::memcpy(buf.data(), host_src, need);
        return true;
    }

    void write_l1_page(int32_t page_id, std::vector<uint8_t> data) {
        std::lock_guard<std::mutex> lock(mu_);
        pages_[page_id] = std::move(data);
    }

    void write_l1_state(int32_t slot_id, std::vector<uint8_t> data) {
        std::lock_guard<std::mutex> lock(mu_);
        states_[slot_id] = std::move(data);
    }

    std::vector<uint8_t> read_l1_page(int32_t page_id) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = pages_.find(page_id);
        return it != pages_.end() ? it->second : std::vector<uint8_t>{};
    }

    std::vector<uint8_t> read_l1_state(int32_t slot_id) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = states_.find(slot_id);
        return it != states_.end() ? it->second : std::vector<uint8_t>{};
    }

    void clear_l1() {
        std::lock_guard<std::mutex> lock(mu_);
        pages_.clear();
        states_.clear();
    }

    void evict_l1_page(int32_t page_id) {
        std::lock_guard<std::mutex> lock(mu_);
        pages_.erase(page_id);
    }

    void evict_l1_state(int32_t slot_id) {
        std::lock_guard<std::mutex> lock(mu_);
        states_.erase(slot_id);
    }

private:
    ModelCacheIdentity id_;
    size_t bytes_per_token_ = 64u;
    mutable std::mutex mu_;
    std::unordered_map<int32_t, std::vector<uint8_t>> pages_;
    std::unordered_map<int32_t, std::vector<uint8_t>> states_;
};

// Wrapper tier that flips one bit in the first returned blob to test CRC fallback.
class CorruptingTierWrapper : public IKvTierBackend {
public:
    explicit CorruptingTierWrapper(std::shared_ptr<IKvTierBackend> inner)
        : inner_(std::move(inner)) {}

    TierKind kind() const noexcept override { return inner_->kind(); }
    double bandwidth_mbps() const noexcept override { return inner_->bandwidth_mbps(); }
    bool is_healthy() const noexcept override { return inner_->is_healthy(); }

    ProbePrefixResult probe_prefix(std::span<const CacheKey> page_keys,
                                   size_t start_page_index,
                                   const CacheKey* optional_tail_key) override {
        return inner_->probe_prefix(page_keys, start_page_index, optional_tail_key);
    }

    bool get_blob(const CacheKey& key, std::vector<uint8_t>& out_blob) override {
        const bool ok = inner_->get_blob(key, out_blob);
        if (ok && corrupt_reads_.load(std::memory_order_acquire) && !out_blob.empty()) {
            out_blob.back() ^= 0x01u;
        }
        return ok;
    }

    std::function<void()> before_put;

    bool put_blob(const CacheKey& key, std::span<const uint8_t> blob) override {
        if (before_put) before_put();
        return inner_->put_blob(key, blob);
    }

    void clear() override { inner_->clear(); }
    TierBackendStats stats() const override { return inner_->stats(); }

    void set_corrupt_reads(bool v) { corrupt_reads_.store(v, std::memory_order_release); }

private:
    std::shared_ptr<IKvTierBackend> inner_;
    std::atomic<bool> corrupt_reads_{false};
};

// Simulate a wire frame that fits one complete page, without allocating 128 MiB.
class ShortBatchTier final : public CorruptingTierWrapper {
public:
    using CorruptingTierWrapper::CorruptingTierWrapper;
    TierKind kind() const noexcept override { return TierKind::L4RemoteLan; }

    size_t calls = 0;
    bool miss_second_page = false;
    bool omit_handles = false;

    size_t get_blobs_batch_shared(std::span<const CacheKey> keys,
                                  std::vector<SharedBlob>& out) override {
        ++calls;
        if (keys.empty() || (miss_second_page && calls == 2)) return 0;
        if (omit_handles) return 1;
        return IKvTierBackend::get_blobs_batch_shared(keys.first(1), out);
    }
};

// ============================================================================
// Test A: 128-bit CacheKey determinism & sensitivity
// ============================================================================
void test_cache_key_determinism_and_sensitivity() {
    ModelCacheIdentity base;
    base.arch_name = "qwen4_moe";
    base.model_id = "Qwen4-35B-A3B-FP8";
    base.kv_dtype = "nvfp4_qsa_fp32_gdn";
    base.config_hash = 0x1122334455667788ULL;
    base.page_tokens = 256u;
    base.kv_page_bytes = 16384u;
    base.state_bytes = 4096u;
    base.extra_flags = 0u;

    const CacheKey fp1 = base.fingerprint();
    const CacheKey fp2 = base.fingerprint();
    CHECK(!fp1.is_zero());
    CHECK(fp1 == fp2);
    CHECK(base.fingerprint("") == fp1);
    CHECK(base.fingerprint("weights-1") != fp1);
    CHECK(base.fingerprint("weights-1") != base.fingerprint("weights-2"));
    CHECK(base.fingerprint(std::string_view("r\0v", 3)) != base.fingerprint("r"));
    CHECK(fp1.to_hex().size() == 32u);

    auto shifted = base;
    shifted.arch_name += shifted.model_id.front();
    shifted.model_id.erase(0, 1);
    CHECK(shifted.fingerprint() != fp1);

    auto mod_id = base;
    mod_id.model_id = "Qwen4-35B-A3B-BF16";
    CHECK(mod_id.fingerprint() != fp1);

    auto mod_dtype = base;
    mod_dtype.kv_dtype = "bf16_global_swa2048";
    CHECK(mod_dtype.fingerprint() != fp1);

    auto mod_flags = base;
    mod_flags.extra_flags = 1u; // e.g., MTP enabled
    CHECK(mod_flags.fingerprint() != fp1);

    auto mod_page = base;
    mod_page.page_tokens = 2112u;
    CHECK(mod_page.fingerprint() != fp1);

    const auto tokens = make_tokens(600u, 7u);
    const auto chain1 = compute_page_key_chain(fp1, tokens, 256u);
    const auto chain2 = compute_page_key_chain(fp1, tokens, 256u);
    CHECK(chain1.size() == 2u);
    CHECK(chain1 == chain2);
    CHECK(chain1[0] != chain1[1]);

    // Mutate a single token in page 0 -> changes both page 0 and chained page 1.
    auto tokens_mut = tokens;
    tokens_mut[42] ^= 1;
    const auto chain_mut = compute_page_key_chain(fp1, tokens_mut, 256u);
    CHECK(chain_mut[0] != chain1[0]);
    CHECK(chain_mut[1] != chain1[1]);

    // Tail key sensitivity to committed_pos and trailing tokens.
    const auto tail_slice = std::span<const int32_t>(tokens).subspan(512u, 88u);
    const CacheKey t1 = compute_tail_state_key(fp1, chain1.back(), 600u, tail_slice);
    const CacheKey t2 = compute_tail_state_key(fp1, chain1.back(), 600u, tail_slice);
    CHECK(t1 == t2);
    const CacheKey t_diff_pos = compute_tail_state_key(fp1, chain1.back(), 601u, tail_slice);
    CHECK(t_diff_pos != t1);
    auto tail_mut = std::vector<int32_t>(tail_slice.begin(), tail_slice.end());
    tail_mut.back() += 1;
    const CacheKey t_diff_tok = compute_tail_state_key(fp1, chain1.back(), 600u, tail_mut);
    CHECK(t_diff_tok != t1);
}

// ============================================================================
// Test B: BlobHeader + CRC32C roundtrip & corruption detection
// ============================================================================
void test_blob_envelope_and_crc32c() {
    const auto tokens = make_tokens(256u, 55u);
    const auto payload = make_pattern_bytes(2048u, 99u);
    const CacheKey key{0x0123456789ABCDEFULL, 0xFEDCBA9876543210ULL};

    BlobHeader hdr{};
    hdr.magic = kBlobMagic;
    hdr.schema_version = kBlobSchemaVersion;
    hdr.object_kind = static_cast<uint8_t>(CacheObjectKind::KvPage);
    hdr.key_hi = key.hi;
    hdr.key_lo = key.lo;
    hdr.committed_pos = 256u;
    hdr.token_count = static_cast<uint32_t>(tokens.size());
    hdr.state_bytes = 0u;
    hdr.payload_bytes = static_cast<uint64_t>(payload.size());
    hdr.payload_crc32c = crc32c(payload.data(), payload.size());
    hdr.header_crc32c = compute_header_crc(hdr);

    const size_t tok_bytes = tokens.size() * sizeof(int32_t);
    std::vector<uint8_t> raw(sizeof(BlobHeader) + tok_bytes + payload.size());
    std::memcpy(raw.data(), &hdr, sizeof(BlobHeader));
    std::memcpy(raw.data() + sizeof(BlobHeader), tokens.data(), tok_bytes);
    std::memcpy(raw.data() + sizeof(BlobHeader) + tok_bytes, payload.data(), payload.size());

    BlobHeader parsed_hdr{};
    std::span<const uint8_t> parsed_payload{};
    CHECK(validate_blob_envelope(raw, key, CacheObjectKind::KvPage, tokens,
                                 parsed_hdr, parsed_payload));
    CHECK(parsed_hdr.committed_pos == 256u);
    CHECK(parsed_payload.size() == payload.size());
    CHECK(std::memcmp(parsed_payload.data(), payload.data(), payload.size()) == 0);

    // Exact lengths are required even with a valid header CRC.
    CHECK(!validate_blob_envelope(raw, key, CacheObjectKind::KvPage, {},
                                  parsed_hdr, parsed_payload));
    CHECK(parsed_payload.empty());
    for (bool invalid_state : {false, true}) {
        auto malformed = hdr;
        if (invalid_state) malformed.state_bytes = 1;
        else malformed.payload_bytes = UINT64_MAX;
        malformed.header_crc32c = compute_header_crc(malformed);
        auto bad = raw;
        std::memcpy(bad.data(), &malformed, sizeof(malformed));
        CHECK(!validate_blob_envelope(bad, key, CacheObjectKind::KvPage, tokens,
                                      parsed_hdr, parsed_payload));
    }

    // 1. Single-bit payload corruption detected.
    {
        auto bad = raw;
        bad[sizeof(BlobHeader) + tok_bytes + 777u] ^= 0x04u;
        CHECK(!validate_blob_envelope(bad, key, CacheObjectKind::KvPage, tokens,
                                      parsed_hdr, parsed_payload));
    }

    // 2. Single-bit header corruption detected.
    {
        auto bad = raw;
        bad[24u] ^= 0x80u;
        CHECK(!validate_blob_envelope(bad, key, CacheObjectKind::KvPage, tokens,
                                      parsed_hdr, parsed_payload));
    }

    // 3. Token mismatch detected.
    {
        auto wrong_tokens = tokens;
        wrong_tokens[123u] ^= 0x01;
        CHECK(!validate_blob_envelope(raw, key, CacheObjectKind::KvPage, wrong_tokens,
                                      parsed_hdr, parsed_payload));
    }

    // 4. Wrong key / wrong kind / truncated buffer rejected.
    {
        const CacheKey wrong_key{key.hi ^ 1ULL, key.lo};
        CHECK(!validate_blob_envelope(raw, wrong_key, CacheObjectKind::KvPage, tokens,
                                      parsed_hdr, parsed_payload));
        CHECK(!validate_blob_envelope(raw, key, CacheObjectKind::TailState, tokens,
                                      parsed_hdr, parsed_payload));
        CHECK(!validate_blob_envelope(std::span<const uint8_t>(raw).subspan(0, raw.size() - 1u),
                                      key, CacheObjectKind::KvPage, tokens,
                                      parsed_hdr, parsed_payload));
    }
}

// ============================================================================
// Test C: CostAwareGate at 100 MB/s LAN vs L2 Host RAM
// ============================================================================
void test_cost_aware_gate() {
    CostAwareGate gate{};
    gate.max_ratio = 0.65;
    gate.min_tokens = 256u;

    constexpr size_t k128K = 131072u;
    constexpr double kLanBw = 100.0;
    constexpr double kL2Bw = 32000.0;

    // Muse NVFP4 128K (~533 MiB, 9K tok/s):
    // L4 transfer ~5331ms vs recompute ~14564ms (ratio ~0.366 < 0.65) -> PROMOTE!
    constexpr size_t kMuse128KBytes = 533ULL * 1024ULL * 1024ULL;
    const CostDecision muse_l4 =
        gate.evaluate(TierKind::L4RemoteLan, kMuse128KBytes, k128K, kLanBw, 9000.0);
    CHECK(muse_l4.should_promote);
    CHECK(muse_l4.est_transfer_ms < muse_l4.est_recompute_ms * 0.65);

    const CostDecision muse_l2 =
        gate.evaluate(TierKind::L2HostRam, kMuse128KBytes, k128K, kL2Bw, 9000.0);
    CHECK(muse_l2.should_promote);

    // Qwen4 128K (~809 MiB, 32K tok/s):
    // L4 transfer ~8091ms vs recompute ~4096ms (ratio ~1.98 >= 0.65) -> SKIP on 100 MB/s LAN!
    constexpr size_t kQwen4128KBytes = 809ULL * 1024ULL * 1024ULL;
    const CostDecision qwen_l4 =
        gate.evaluate(TierKind::L4RemoteLan, kQwen4128KBytes, k128K, kLanBw, 32000.0);
    CHECK(!qwen_l4.should_promote);
    CHECK(qwen_l4.est_transfer_ms > qwen_l4.est_recompute_ms);

    // Qwen4 128K from L2 Host RAM (32 GB/s) -> PROMOTE!
    const CostDecision qwen_l2 =
        gate.evaluate(TierKind::L2HostRam, kQwen4128KBytes, k128K, kL2Bw, 32000.0);
    CHECK(qwen_l2.should_promote);

    // Too few tokens rejected.
    const CostDecision tiny =
        gate.evaluate(TierKind::L2HostRam, 1024u, 128u, kL2Bw, 9000.0);
    CHECK(!tiny.should_promote);
}

// ============================================================================
// Test D: L2HostTier (LRU eviction, idempotent put, oversized reject, probe, MT stress)
// ============================================================================
void test_l2_host_tier() {
    // Zero-capacity tier rejects everything cleanly.
    {
        L2HostTier zero_l2(0u);
        const auto data = make_pattern_bytes(64u, 1u);
        CHECK(!zero_l2.put_blob(CacheKey{1u, 1u}, data));
        const auto st = zero_l2.stats();
        CHECK(!st.enabled);
        CHECK(st.put_rejected == 1u);
    }

    // LRU eviction, idempotent put, oversized reject.
    {
        L2HostTier l2(2048u);
        const CacheKey kA{1u, 10u};
        const CacheKey kB{1u, 20u};
        const CacheKey kC{1u, 30u};
        const CacheKey kTail{2u, 99u};

        const auto bA = make_pattern_bytes(1024u, 1u);
        const auto bB = make_pattern_bytes(1024u, 2u);
        const auto bC = make_pattern_bytes(1024u, 3u);
        const auto bHuge = make_pattern_bytes(4096u, 4u);

        CHECK(!l2.put_blob(CacheKey{9u, 9u}, bHuge));
        CHECK(l2.stats().put_rejected == 1u);

        CHECK(l2.put_blob(kA, bA));
        CHECK(l2.put_blob(kB, bB));
        CHECK(l2.stats().used_bytes == 2048u);
        CHECK(l2.stats().entry_count == 2u);

        // Idempotent duplicate put promotes A to MRU without duplicating memory.
        CHECK(l2.put_blob(kA, bA));
        CHECK(l2.stats().used_bytes == 2048u);
        CHECK(l2.stats().entry_count == 2u);

        // Inserting C evicts B (LRU), keeping A and C.
        CHECK(l2.put_blob(kC, bC));
        CHECK(l2.contains(kA));
        CHECK(!l2.contains(kB));
        CHECK(l2.contains(kC));
        CHECK(l2.stats().evictions == 1u);

        // Get C promotes C to MRU; check returned bytes.
        std::vector<uint8_t> out;
        CHECK(l2.get_blob(kC, out));
        CHECK(out == bC);
        CHECK(!l2.get_blob(kB, out));
        CHECK(l2.stats().get_hits == 1u);
        CHECK(l2.stats().get_misses == 1u);

        // probe_prefix from start_page_index = 0 and > 0, plus tail key.
        l2.clear();
        const std::vector<CacheKey> keys = {kA, kB, kC};
        CHECK(l2.put_blob(kA, make_pattern_bytes(256u, 11u)));
        CHECK(l2.put_blob(kB, make_pattern_bytes(256u, 12u)));
        CHECK(l2.put_blob(kTail, make_pattern_bytes(512u, 13u)));

        const auto p0 = l2.probe_prefix(keys, 0u, &kTail);
        CHECK(p0.matched_full_pages == 2u);
        CHECK(p0.tail_state_present);
        CHECK(p0.tail_state_bytes == 512u);

        const auto p1 = l2.probe_prefix(keys, 1u, nullptr);
        CHECK(p1.matched_full_pages == 1u);
        CHECK(!p1.tail_state_present);

        const auto p2 = l2.probe_prefix(keys, 2u, &kTail);
        CHECK(p2.matched_full_pages == 0u);
        CHECK(p2.tail_state_present);
        CHECK(l2.stats().probe_calls == 3u);
    }

    // 8-thread concurrent stress test.
    {
        constexpr size_t kCap = 64u * 1024u;
        L2HostTier l2(kCap);
        std::atomic<bool> failed{false};

        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&, t]() {
                for (int i = 0; i < 250; ++i) {
                    const uint64_t id = static_cast<uint64_t>((t * 17 + i) % 96);
                    const CacheKey k{0xABCDu, id};
                    const auto expected = make_pattern_bytes(1024u, static_cast<uint32_t>(id));
                    (void)l2.put_blob(k, expected);

                    std::vector<uint8_t> got;
                    if (l2.get_blob(k, got) && got != expected) {
                        failed.store(true, std::memory_order_relaxed);
                    }

                    std::array<CacheKey, 3> chain = {
                        CacheKey{0xABCDu, id},
                        CacheKey{0xABCDu, (id + 1u) % 96u},
                        CacheKey{0xABCDu, (id + 2u) % 96u},
                    };
                    (void)l2.probe_prefix(chain, 0u, &k);
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        CHECK(!failed.load());
        const auto st = l2.stats();
        CHECK(st.used_bytes <= kCap);
        CHECK(st.put_ok > 0u);
        CHECK(st.probe_calls == 8u * 250u);
    }
}

// ============================================================================
// Test E: L4RemoteTier + L4LoopbackServer (TCP protocol, batch, timeout, failure pause protection)
// ============================================================================
void test_l4_remote_tier_and_circuit_breaker() {
    // Endpoint parser tests.
    {
        std::string host;
        uint16_t port = 0;
        CHECK(L4RemoteTier::parse_endpoint("127.0.0.1:9123", host, port));
        CHECK(host == "127.0.0.1" && port == 9123u);
        CHECK(L4RemoteTier::parse_endpoint("[::1]:8080", host, port));
        CHECK(host == "::1" && port == 8080u);
        CHECK(!L4RemoteTier::parse_endpoint("", host, port));
        CHECK(!L4RemoteTier::parse_endpoint("127.0.0.1", host, port));
        CHECK(!L4RemoteTier::parse_endpoint("127.0.0.1:0", host, port));
        CHECK(!L4RemoteTier::parse_endpoint("127.0.0.1:70000", host, port));
        CHECK(!L4RemoteTier::parse_endpoint(":8080", host, port));
    }

    auto backing = std::make_shared<L2HostTier>(16u * 1024u * 1024u);
    L4LoopbackServer server(backing);
    std::string err;
    CHECK(server.start(&err));
    CHECK(server.port() > 0u);

    L4RemoteTierConfig cfg;
    cfg.endpoint = server.endpoint();
    cfg.bandwidth_mbps = 100.0;
    cfg.probe_timeout_ms = 30u;
    cfg.io_timeout_ms = 500u;
    cfg.circuit_open_ms = 120u;

    L4RemoteTier client(cfg);
    CHECK(client.is_healthy());

    const CacheKey k0{10u, 0u};
    const CacheKey k1{10u, 1u};
    const CacheKey k2{10u, 2u};
    const CacheKey k3{10u, 3u};
    const CacheKey kTail{20u, 99u};

    const auto b0 = make_pattern_bytes(4096u, 100u);
    const auto b1 = make_pattern_bytes(4096u, 101u);
    const auto b2 = make_pattern_bytes(4096u, 102u);
    const auto bTail = make_pattern_bytes(1500u, 200u);

    CHECK(client.put_blob(k0, b0));
    CHECK(client.put_blob(k1, b1));
    CHECK(client.put_blob(k2, b2));
    CHECK(client.put_blob(kTail, bTail));

    // Single-RTT probe_prefix.
    const std::vector<CacheKey> chain = {k0, k1, k2, k3};
    const auto pr0 = client.probe_prefix(chain, 0u, &kTail);
    CHECK(pr0.matched_full_pages == 3u);
    CHECK(pr0.tail_state_present);
    CHECK(pr0.tail_state_bytes == bTail.size());

    const auto pr1 = client.probe_prefix(chain, 1u, nullptr);
    CHECK(pr1.matched_full_pages == 2u);
    CHECK(!pr1.tail_state_present);

    // GetBlob hit & miss.
    std::vector<uint8_t> got;
    CHECK(client.get_blob(k1, got));
    CHECK(got == b1);
    CHECK(!client.get_blob(k3, got));

    // GetBatch: contiguous prefix hits stopping at first miss.
    std::vector<std::vector<uint8_t>> batch_out;
    const size_t batch_hits = client.get_blobs_batch(chain, batch_out);
    CHECK(batch_hits == 3u);
    CHECK(batch_out.size() == 4u);
    CHECK(batch_out[0] == b0);
    CHECK(batch_out[1] == b1);
    CHECK(batch_out[2] == b2);
    CHECK(batch_out[3].empty());

    // Inject artificial delay > probe_timeout_ms to trigger timeouts & pause use after consecutive errors (故障保护).
    server.set_artificial_delay_ms(120u);

    const auto miss_timeout1 = client.probe_prefix(chain, 0u, &kTail);
    CHECK(miss_timeout1.matched_full_pages == 0u);
    CHECK(!miss_timeout1.tail_state_present);

    const auto miss_timeout2 = client.probe_prefix(chain, 0u, &kTail);
    CHECK(miss_timeout2.matched_full_pages == 0u);
    CHECK(!client.is_healthy());
    CHECK(client.stats().circuit_open);
    CHECK(client.stats().io_errors >= 2u);

    // While circuit is open, calls must fail fast without waiting for server's 120ms delay.
    const auto t0 = std::chrono::steady_clock::now();
    const auto fast_fail = client.probe_prefix(chain, 0u, &kTail);
    const auto fast_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
    CHECK(fast_fail.matched_full_pages == 0u);
    CHECK(fast_ms < 20);

    // Clear delay and wait for cooldown -> automatic probe recovery (冷却后的试探恢复).
    server.set_artificial_delay_ms(0u);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(client.is_healthy());

    const auto recovered = client.probe_prefix(chain, 0u, &kTail);
    CHECK(recovered.matched_full_pages == 3u);
    CHECK(recovered.tail_state_present);
    CHECK(!client.stats().circuit_open);

    server.stop();
}

// ============================================================================
// Test F: TieredKvCoordinator (roundtrip, require_tail_state, CRC fallback,
//         L4->L2 backfill, cost gate, and eight concurrent clients)
// ============================================================================
void test_coordinator_roundtrip_and_modes() {
    ModelCacheIdentity id;
    id.arch_name = "qwen4_moe";
    id.model_id = "Qwen4-Mock";
    id.kv_dtype = "nvfp4_qsa_fp32_gdn";
    id.config_hash = 0x55AAULL;
    id.page_tokens = 256u;
    id.kv_page_bytes = 256u * 64u;
    id.state_bytes = 4096u;
    id.prefill_tokens_per_sec = 10000.0;

    auto codec = std::make_shared<MockKvPageCodec>(id, 64u);

    KvTierConfig cfg;
    cfg.l2_capacity_gb = 0.05; // ~50 MiB
    cfg.l2_bandwidth_mbps = 32000.0;
    cfg.min_promote_tokens = 256u;

    TieredKvCoordinator coord(cfg, codec);
    CHECK(coord.enabled());

    // 500 tokens with page_tokens=256 => 1 full page (256) + 244 partial tail + state slot.
    const auto prompt = make_tokens(500u, 33u);
    const auto page0_data = make_pattern_bytes(256u * 64u, 1001u);
    const auto page1_partial = make_pattern_bytes(244u * 64u, 1002u);
    const auto state_data = make_pattern_bytes(4096u, 1003u);

    codec->write_l1_page(10, page0_data);
    codec->write_l1_page(11, page1_partial);
    codec->write_l1_state(7, state_data);

    const std::vector<int32_t> src_pages = {10, 11};
    coord.write_through_session_pages(prompt, src_pages, 0u, 1u);
    coord.flush_pending_writes();

    // Before writing tail state:
    // - require_tail_state=false should hit full page 0 (256 tokens).
    // - require_tail_state=true should miss!
    {
        const auto p_no_tail = coord.probe_prefix(prompt, 0u, false);
        CHECK(p_no_tail.hit);
        CHECK(p_no_tail.total_matched_full_pages == 1u);
        CHECK(p_no_tail.total_matched_tokens == 256u);
        CHECK(!p_no_tail.has_tail_state);

        const auto p_req_tail = coord.probe_prefix(prompt, 0u, true);
        CHECK(!p_req_tail.hit);
    }

    // Write aligned checkpoint tail at 256 tokens -> require_tail_state=true on 500-token prompt
    // should hit the 256-token checkpoint!
    const auto page_keys = compute_page_key_chain(coord.model_fingerprint(), prompt, 256u);
    CHECK(page_keys.size() == 1u);
    const auto aligned_state_data = make_pattern_bytes(4096u, 1004u);
    codec->write_l1_state(8, aligned_state_data);
    CHECK(coord.write_through_tail_state(8, -1, 256u, page_keys[0], {}));
    coord.flush_pending_writes();

    {
        const auto p_ckpt = coord.probe_prefix(prompt, 0u, true);
        CHECK(p_ckpt.hit);
        CHECK(p_ckpt.total_matched_full_pages == 1u);
        CHECK(p_ckpt.total_matched_tokens == 256u);
        CHECK(p_ckpt.has_tail_state);
    }

    // Now write exact 500-token tail state (state_slot 7 + partial page 11).
    const auto tail_tokens = std::span<const int32_t>(prompt).subspan(256u, 244u);
    CHECK(coord.write_through_tail_state(7, 11, 500u, page_keys[0], tail_tokens));
    coord.flush_pending_writes();

    // Clear L1 completely and promote into fresh target pages {20, 21} and state slot 9.
    codec->clear_l1();
    const auto probe = coord.probe_prefix(prompt, 0u, true);
    CHECK(probe.hit);
    CHECK(probe.source_tier == TierKind::L2HostRam);
    CHECK(probe.total_matched_full_pages == 1u);
    CHECK(probe.total_matched_tokens == 500u);
    CHECK(probe.has_tail_state);

    const std::vector<int32_t> dst_pages = {20, 21};
    const auto prom = coord.promote_prefix(probe, prompt, dst_pages, 9);
    CHECK(prom.ok);
    CHECK(prom.promoted_full_pages == 1u);
    CHECK(prom.promoted_tail_state);
    CHECK(prom.new_committed_tokens == 500u);
    CHECK(prom.promoted_bytes > 0u);

    // Bit-exact verification of L1 restoration.
    CHECK(codec->read_l1_page(20) == page0_data);
    CHECK(codec->read_l1_page(21) == page1_partial);
    CHECK(codec->read_l1_state(9) == state_data);

    // Prompt already fully matched in L1 -> no-op miss.
    const auto noop = coord.probe_prefix(prompt, 500u, true);
    CHECK(!noop.hit);

    const auto st = coord.stats();
    CHECK(st.promote_hits == 1u);
    CHECK(st.promote_pages == 1u);
    CHECK(st.promote_states == 1u);
    CHECK(st.promote_crc_errors == 0u);
}

void test_coordinator_crc_corruption_fallback() {
    ModelCacheIdentity id;
    id.arch_name = "muse_glimmer";
    id.model_id = "Muse-Mock";
    id.kv_dtype = "nvfp4";
    id.page_tokens = 256u;
    id.kv_page_bytes = 256u * 32u;
    id.state_bytes = 1024u;
    id.prefill_tokens_per_sec = 9000.0;

    auto codec = std::make_shared<MockKvPageCodec>(id, 32u);
    auto raw_l2 = std::make_shared<L2HostTier>(8u * 1024u * 1024u);
    auto corrupting_l2 = std::make_shared<CorruptingTierWrapper>(raw_l2);

    KvTierConfig cfg;
    cfg.l2_capacity_gb = 0.0; // We'll attach our custom L2 wrapper.
    cfg.min_promote_tokens = 256u;
    TieredKvCoordinator coord(cfg, codec);
    coord.attach_custom_tier(corrupting_l2);

    const auto prompt = make_tokens(512u, 88u);
    codec->write_l1_page(0, make_pattern_bytes(256u * 32u, 1u));
    codec->write_l1_page(1, make_pattern_bytes(256u * 32u, 2u));

    const std::vector<int32_t> pages = {0, 1};
    coord.write_through_session_pages(prompt, pages, 0u, 2u);
    coord.flush_pending_writes();

    codec->clear_l1();
    corrupting_l2->set_corrupt_reads(true);

    const auto probe = coord.probe_prefix(prompt, 0u, false);
    CHECK(probe.hit);
    CHECK(probe.total_matched_tokens == 512u);

    const std::vector<int32_t> dst = {5, 6};
    const auto prom = coord.promote_prefix(probe, prompt, dst, -1);
    CHECK(!prom.ok);
    CHECK(coord.stats().promote_crc_errors == 1u);
    // Target L1 pages must remain untouched on CRC failure.
    CHECK(codec->read_l1_page(5).empty());
    CHECK(codec->read_l1_page(6).empty());
}

void test_revision_isolation_and_short_batches() {
    ModelCacheIdentity id;
    id.page_tokens = 256u;
    id.kv_page_bytes = 256u * 32u;
    id.prefill_tokens_per_sec = 9000.0;
    auto codec = std::make_shared<MockKvPageCodec>(id, 32u);
    auto store = std::make_shared<L2HostTier>(1024u * 1024u);
    auto framed = std::make_shared<ShortBatchTier>(store);
    KvTierConfig cfg;
    cfg.l2_capacity_gb = 0;
    cfg.min_promote_tokens = 256u;
    cfg.model_revision = "rev1";

    TieredKvCoordinator writer(cfg, codec);
    writer.attach_custom_tier(store);
    const auto prompt = make_tokens(512u, 71u);
    const std::vector<int32_t> src = {0, 1};
    const std::vector<int32_t> dst = {5, 6};
    codec->write_l1_page(0, make_pattern_bytes(id.kv_page_bytes, 1u));
    codec->write_l1_page(1, make_pattern_bytes(id.kv_page_bytes, 2u));
    writer.write_through_session_pages(prompt, src, 0u, 2u);
    writer.flush_pending_writes();
    codec->clear_l1();

    TieredKvCoordinator reader(cfg, codec);
    reader.attach_custom_tier(framed);
    const auto probe = reader.probe_prefix(prompt, 0u, false);
    CHECK(probe.hit && probe.total_matched_full_pages == 2);

    cfg.model_revision = "rev2";
    TieredKvCoordinator replacement(cfg, codec);
    replacement.attach_custom_tier(framed);
    CHECK(!replacement.probe_prefix(prompt, 0u, false).hit);
    CHECK(!replacement.promote_prefix(probe, prompt, dst, -1).ok);

    // A mismatched page already in L1 would otherwise bypass envelope checks.
    const auto suffix = reader.probe_prefix(prompt, 256u, false);
    CHECK(suffix.hit && suffix.l1_matched_full_pages == 1);
    auto changed = prompt;
    changed.front() ^= 1;
    CHECK(!reader.promote_prefix(suffix, changed, dst, -1).ok);
    CHECK(framed->calls == 0);

    framed->miss_second_page = true;
    CHECK(!reader.promote_prefix(probe, prompt, dst, -1).ok);
    CHECK(framed->calls == 2);
    CHECK(codec->read_l1_page(5).empty());
    CHECK(codec->read_l1_page(6).empty());
    framed->miss_second_page = false;
    framed->omit_handles = true;
    CHECK(!reader.promote_prefix(probe, prompt, dst, -1).ok);
    CHECK(framed->calls == 3);
    framed->omit_handles = false;
    framed->calls = 0;
    framed->set_corrupt_reads(true);
    CHECK(!reader.promote_prefix(probe, prompt, dst, -1).ok);
    CHECK(framed->calls == 1); // A bad first frame must not trigger the second fetch.
    CHECK(reader.stats().promote_crc_errors == 1);
    CHECK(codec->read_l1_page(5).empty() && codec->read_l1_page(6).empty());
    framed->set_corrupt_reads(false);
    framed->calls = 0;
    CHECK(reader.promote_prefix(probe, prompt, dst, -1).ok);
    CHECK(framed->calls == 2);
    CHECK(codec->read_l1_page(5) == make_pattern_bytes(id.kv_page_bytes, 1u));
    CHECK(codec->read_l1_page(6) == make_pattern_bytes(id.kv_page_bytes, 2u));
}

void test_l4_promotion_budget() {
    ModelCacheIdentity id{};
    id.page_tokens = 8;
    id.kv_page_bytes = 256;
    id.state_bytes = 48;
    id.prefill_tokens_per_sec = 1000.0;
    auto codec = std::make_shared<MockKvPageCodec>(id, 32);
    auto store = std::make_shared<L2HostTier>(1024u * 1024u);
    auto remote = std::make_shared<ShortBatchTier>(store);
    KvTierConfig cfg;
    cfg.min_promote_tokens = 1;
    cfg.l4_max_promote_bytes = 0;
    TieredKvCoordinator local(cfg, codec);
    local.attach_custom_tier(store);

    const auto prompt = make_tokens(19);
    const auto chain = compute_page_key_chain(local.model_fingerprint(), prompt, id.page_tokens);
    const auto tail = std::span<const int32_t>(prompt).subspan(16);
    const std::vector<int32_t> src = {0, 1, 2};
    const std::vector<int32_t> dst = {5, 6, 7};
    codec->write_l1_page(0, make_pattern_bytes(256, 1));
    codec->write_l1_page(1, make_pattern_bytes(256, 2));
    codec->write_l1_page(2, make_pattern_bytes(96, 3));
    codec->write_l1_state(3, make_pattern_bytes(48, 4));
    local.write_through_session_pages(prompt, src, 0, 2);
    CHECK(local.write_through_tail_state(3, 2, prompt.size(), chain.back(), tail));
    local.flush_pending_writes();
    codec->clear_l1();

    // L2 shared handles remain usable even with L4 reads disabled.
    const auto l2 = local.probe_prefix(prompt, 0, true);
    CHECK(l2.hit && local.promote_prefix(l2, prompt, dst, 9).ok);
    codec->clear_l1();
    const size_t page_bytes = sizeof(BlobHeader) + 8 * sizeof(int32_t) + 256;
    const size_t tail_bytes = sizeof(BlobHeader) + tail.size_bytes() + 48 + 96;
    cfg.l4_max_promote_bytes = 2 * page_bytes + tail_bytes;
    TieredKvCoordinator exact(cfg, codec);
    exact.attach_custom_tier(remote);
    auto probe = exact.probe_prefix(prompt, 0, true);
    CHECK(probe.hit && probe.estimated_transfer_bytes == cfg.l4_max_promote_bytes);

    --cfg.l4_max_promote_bytes;
    TieredKvCoordinator limited(cfg, codec);
    limited.attach_custom_tier(remote);
    CHECK(!limited.probe_prefix(prompt, 0, true).hit);
    probe.estimated_transfer_bytes = 0; // A stale estimate must not bypass the budget.
    CHECK(!limited.promote_prefix(probe, prompt, dst, 9).ok);
    CHECK(remote->calls == 0 && codec->read_l1_state(9).empty());
    CHECK(codec->read_l1_page(5).empty() && codec->read_l1_page(7).empty());

    // The page size fits size_t, but multiplying it by two would wrap.
    auto huge = std::make_shared<MockKvPageCodec>(
        id, std::numeric_limits<size_t>::max() / 16 + 1);
    TieredKvCoordinator overflow(cfg, huge);
    overflow.attach_custom_tier(remote);
    CHECK(!overflow.probe_prefix(prompt, 0, true).hit);
    CHECK(!overflow.promote_prefix(probe, prompt, dst, 9).ok && remote->calls == 0);

    const auto promoted = exact.promote_prefix(probe, prompt, dst, 9);
    CHECK(promoted.ok && promoted.promoted_bytes == 2 * page_bytes + tail_bytes);
    CHECK(remote->calls == 2);
    cfg.l4_max_promote_bytes = tail_bytes;
    TieredKvCoordinator only_tail(cfg, codec);
    only_tail.attach_custom_tier(remote);
    const auto suffix = only_tail.probe_prefix(prompt, 16, true);
    CHECK(suffix.hit && suffix.estimated_transfer_bytes == tail_bytes);
    CHECK(only_tail.promote_prefix(suffix, prompt, dst, 9).ok);
    CHECK(remote->calls == 2); // The two pages already in L1 are not fetched or charged.
}

void test_coordinator_l4_backfill_and_cost_gate() {
    auto remote_store = std::make_shared<L2HostTier>(64u * 1024u * 1024u);
    L4LoopbackServer server(remote_store);
    std::string err;
    CHECK(server.start(&err));

    // 1. Muse-like identity where 100 MB/s LAN IS cost-effective:
    //    256 tokens/page, 1 KiB/tok -> 256 KiB/page; at 9000 tok/s, 1024 tokens = 113.8ms recompute
    //    vs ~11.2ms L4 transfer (1 MiB @ 100 MB/s) -> passes cost gate!
    {
        ModelCacheIdentity muse_id;
        muse_id.arch_name = "muse_glimmer";
        muse_id.model_id = "Muse-NVFP4-Sim";
        muse_id.kv_dtype = "nvfp4";
        muse_id.page_tokens = 256u;
        muse_id.kv_page_bytes = 256u * 1024u;
        muse_id.state_bytes = 2048u;
        muse_id.prefill_tokens_per_sec = 9000.0;

        auto codec = std::make_shared<MockKvPageCodec>(muse_id, 1024u);

        // Writer coordinator populates L4 only (L2 disabled).
        KvTierConfig writer_cfg;
        writer_cfg.l2_capacity_gb = 0.0;
        writer_cfg.l4_endpoint = server.endpoint();
        writer_cfg.l4_bandwidth_mbps = 100.0;
        writer_cfg.l4_write_through = true;

        TieredKvCoordinator writer(writer_cfg, codec);
        const auto prompt = make_tokens(1024u, 77u);
        std::vector<std::vector<uint8_t>> expected_pages(4);
        for (int i = 0; i < 4; ++i) {
            expected_pages[static_cast<size_t>(i)] =
                make_pattern_bytes(256u * 1024u, static_cast<uint32_t>(500 + i));
            codec->write_l1_page(i, expected_pages[static_cast<size_t>(i)]);
        }
        const std::vector<int32_t> src_pages = {0, 1, 2, 3};
        writer.write_through_session_pages(prompt, src_pages, 0u, 4u);
        writer.flush_pending_writes();

        // Reader coordinator has BOTH empty L2 and L4.
        KvTierConfig reader_cfg;
        reader_cfg.l2_capacity_gb = 0.05;
        reader_cfg.l4_endpoint = server.endpoint();
        reader_cfg.l4_bandwidth_mbps = 100.0;
        reader_cfg.l4_probe_timeout_ms = 200u;
        reader_cfg.l4_io_timeout_ms = 2000u;

        TieredKvCoordinator reader(reader_cfg, codec);
        codec->clear_l1();

        // First probe misses L2, hits L4.
        const auto p1 = reader.probe_prefix(prompt, 0u, false);
        CHECK(p1.hit);
        CHECK(p1.source_tier == TierKind::L4RemoteLan);
        CHECK(p1.total_matched_tokens == 1024u);

        const std::vector<int32_t> dst_pages = {10, 11, 12, 13};
        const auto prom1 = reader.promote_prefix(p1, prompt, dst_pages, -1);
        CHECK(prom1.ok);
        CHECK(prom1.source_tier == TierKind::L4RemoteLan);
        for (size_t i = 0; i < 4; ++i) {
            CHECK(codec->read_l1_page(dst_pages[i]) == expected_pages[i]);
        }

        // Second probe MUST hit L2 Host RAM directly due to automatic L4->L2 backfill!
        const auto p2 = reader.probe_prefix(prompt, 0u, false);
        CHECK(p2.hit);
        CHECK(p2.source_tier == TierKind::L2HostRam);
        CHECK(p2.total_matched_tokens == 1024u);
    }

    // 2. Qwen4-like high-byte-per-token & fast-prefill identity on 100 MB/s LAN:
    //    L4 must be rejected by CostAwareGate!
    {
        ModelCacheIdentity qwen_id;
        qwen_id.arch_name = "qwen4_moe";
        qwen_id.model_id = "Qwen4-FastPrefill-Sim";
        qwen_id.kv_dtype = "nvfp4_qsa_fp32_gdn";
        qwen_id.page_tokens = 256u;
        // 8 KiB/token => 1024 tokens = 8 MiB => 80ms @ 100 MB/s vs 32ms recompute @ 32K tok/s.
        qwen_id.kv_page_bytes = 256u * 8192u;
        qwen_id.state_bytes = 4096u;
        qwen_id.prefill_tokens_per_sec = 32000.0;

        auto codec = std::make_shared<MockKvPageCodec>(qwen_id, 8192u);

        KvTierConfig cfg;
        cfg.l2_capacity_gb = 0.0;
        cfg.l4_endpoint = server.endpoint();
        cfg.l4_bandwidth_mbps = 100.0;
        cfg.l4_probe_timeout_ms = 200u;
        cfg.l4_io_timeout_ms = 2000u;
        cfg.l4_write_through = true;

        TieredKvCoordinator coord(cfg, codec);
        const auto prompt = make_tokens(1024u, 91u);
        for (int i = 0; i < 4; ++i) {
            codec->write_l1_page(i, make_pattern_bytes(256u * 8192u, static_cast<uint32_t>(700 + i)));
        }
        const std::vector<int32_t> pages = {0, 1, 2, 3};
        coord.write_through_session_pages(prompt, pages, 0u, 4u);
        coord.flush_pending_writes();

        const auto probe = coord.probe_prefix(prompt, 0u, false);
        CHECK(!probe.hit);
        CHECK(probe.skipped_by_cost_gate);
        CHECK(coord.stats().promote_cost_skips == 1u);
    }

    server.stop();
}

void test_write_reservations() {
    ModelCacheIdentity id;
    id.page_tokens = 8;
    id.kv_page_bytes = 64;
    id.state_bytes = 64;
    const auto page = make_tokens(id.page_tokens);
    const auto key = compute_kv_page_key(id.fingerprint(), {}, page);
    const size_t bytes = sizeof(BlobHeader) + page.size() * sizeof(int32_t) + id.kv_page_bytes;
    for (bool limit_bytes : {false, true}) {
        auto codec = std::make_shared<MockKvPageCodec>(id, 8);
        codec->write_l1_page(0, make_pattern_bytes(64, 1));
        codec->write_l1_state(0, make_pattern_bytes(64, 2));
        KvTierConfig cfg;
        cfg.l2_max_pending_writes = limit_bytes ? 8 : 1;
        cfg.l2_max_pending_bytes = limit_bytes ? bytes : 4096;
        std::promise<void> entered, unblock;
        auto gate = unblock.get_future().share();
        auto tier = std::make_shared<CorruptingTierWrapper>(std::make_shared<L2HostTier>(4096));
        tier->before_put = [&, gate, first = true]() mutable {
            if (!first) return;
            first = false;
            entered.set_value();
            gate.wait();
            throw std::runtime_error("mock tier error");
        };
        TieredKvCoordinator coord(cfg, codec);
        coord.attach_custom_tier(tier);

        CHECK(!coord.write_through_full_page(-1, key, page));
        CHECK(coord.stats().pending_bytes == 0);
        codec->throw_next_export = true;
        bool threw = false;
        try {
            (void)coord.write_through_full_page(0, key, page);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw && coord.stats().pending_writes == 0);

        CHECK(coord.write_through_full_page(0, key, page));
        CHECK(entered.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready);
        CHECK(coord.stats().pending_bytes == bytes && coord.stats().pending_writes == 1);
        CHECK(!coord.write_through_full_page(0, key, page));
        CHECK(!coord.write_through_tail_state(0, -1, 8, key, {}));
        CHECK(codec->page_exports == 3 && codec->state_exports == 0);
        unblock.set_value();
        coord.flush_pending_writes();
        CHECK(coord.stats().pending_bytes == 0 && coord.stats().pending_writes == 0);
        CHECK(coord.stats().write_through_dropped == 3);
        CHECK(coord.write_through_tail_state(0, -1, 8, key, {}));
        coord.flush_pending_writes();
        CHECK(coord.stats().write_through_completed == 1 && codec->state_exports == 1);
    }
}

void test_tail_index_budget() {
    ModelCacheIdentity id;
    id.page_tokens = 8;
    id.kv_page_bytes = 64;
    id.state_bytes = 64;
    id.prefill_tokens_per_sec = 1000;
    auto codec = std::make_shared<MockKvPageCodec>(id, 8);
    codec->write_l1_page(0, make_pattern_bytes(64, 1));
    codec->write_l1_state(0, make_pattern_bytes(64, 2));
    KvTierConfig cfg;
    cfg.l2_capacity_gb = 0.001;
    cfg.min_promote_tokens = 1;
    cfg.tail_index_max_bytes = 512;
    TieredKvCoordinator coord(cfg, codec);
    for (uint32_t seed = 1; seed <= 24; ++seed) {
        const auto prompt = make_tokens(10, seed);
        const auto page = std::span<const int32_t>(prompt).first(8);
        const auto key = compute_kv_page_key(id.fingerprint(), {}, page);
        CHECK(coord.write_through_full_page(0, key, page));
        CHECK(coord.write_through_tail_state(0, 0, 10, key,
                                             std::span<const int32_t>(prompt).last(2)));
        coord.flush_pending_writes();
        CHECK(coord.stats().tail_index_bytes <= cfg.tail_index_max_bytes);
    }
    CHECK(coord.stats().tail_index_evictions > 0);
    // Evicting an anchor only loses its continuation hint, not the underlying blob.
    CHECK(coord.probe_prefix(make_tokens(10, 1), 0, true).hit);
    CHECK(!coord.probe_prefix(make_tokens(11, 1), 0, true).hit);
    CHECK(coord.probe_prefix(make_tokens(11, 24), 0, true).total_matched_tokens == 10);
    coord.clear();
    CHECK(coord.stats().tail_index_bytes == 0);

    cfg.tail_index_max_anchors = 1;
    cfg.tail_index_max_entries_per_anchor = 1;
    TieredKvCoordinator limited(cfg, codec);
    auto save_tail = [&](uint32_t seed, size_t len) {
        const auto prompt = make_tokens(len, seed);
        const auto page = std::span<const int32_t>(prompt).first(8);
        const auto key = compute_kv_page_key(id.fingerprint(), {}, page);
        CHECK(limited.write_through_full_page(0, key, page));
        CHECK(limited.write_through_tail_state(0, 0, len, key,
                                              std::span<const int32_t>(prompt).subspan(8)));
        limited.flush_pending_writes();
    };
    save_tail(1, 10);
    save_tail(1, 11);
    CHECK(limited.stats().tail_index_evictions == 1);
    CHECK(limited.probe_prefix(make_tokens(12, 1), 0, true).total_matched_tokens == 11);
    save_tail(2, 10);
    CHECK(limited.stats().tail_index_evictions == 2);
    CHECK(!limited.probe_prefix(make_tokens(12, 1), 0, true).hit);
    CHECK(limited.probe_prefix(make_tokens(11, 2), 0, true).total_matched_tokens == 10);
}

void test_multi_turn_concurrent_clients() {
    ModelCacheIdentity id;
    id.arch_name = "qwen4_moe";
    id.model_id = "Qwen4-8Clients";
    id.kv_dtype = "nvfp4_qsa_fp32_gdn";
    id.page_tokens = 256u;
    id.kv_page_bytes = 256u * 32u;
    id.state_bytes = 1024u;
    id.prefill_tokens_per_sec = 12000.0;

    auto codec = std::make_shared<MockKvPageCodec>(id, 32u);

    KvTierConfig cfg;
    cfg.l2_capacity_gb = 0.05; // ~50 MiB, plenty for 8 concurrent clients
    cfg.l2_max_pending_writes = 256u;
    cfg.min_promote_tokens = 256u;

    TieredKvCoordinator coord(cfg, codec);

    const auto shared_sys_prompt = make_tokens(256u, 42u);
    const auto shared_sys_page = make_pattern_bytes(256u * 32u, 42000u);

    std::atomic<bool> failed{false};
    std::vector<std::thread> clients;

    for (int a = 0; a < 8; ++a) {
        clients.emplace_back([&, a]() {
            const int32_t page_base = a * 32;
            const int32_t state_slot = a;

            // Start with shared system prompt.
            std::vector<int32_t> history = shared_sys_prompt;
            std::vector<std::vector<uint8_t>> expected_full_pages;
            expected_full_pages.push_back(shared_sys_page);

            // Seed turn 0 full page 0.
            codec->write_l1_page(page_base + 0, shared_sys_page);
            const std::vector<int32_t> p0_ids = {page_base + 0};
            coord.write_through_session_pages(history, p0_ids, 0u, 1u);

            for (int turn = 1; turn <= 3; ++turn) {
                // Append 300 tokens per turn (crosses page boundaries with unaligned tail).
                const auto turn_tokens =
                    make_tokens(300u, static_cast<uint32_t>(a * 100 + turn));
                const size_t prev_full = history.size() / 256u;
                history.insert(history.end(), turn_tokens.begin(), turn_tokens.end());
                const size_t new_full = history.size() / 256u;
                const size_t tail_len = history.size() % 256u;

                // Materialize newly completed full pages & tail in L1.
                std::vector<int32_t> session_pages(new_full + (tail_len > 0 ? 1u : 0u));
                for (size_t i = 0; i < session_pages.size(); ++i) {
                    session_pages[i] = page_base + static_cast<int32_t>(i);
                }

                for (size_t fp = prev_full; fp < new_full; ++fp) {
                    auto page_bytes = make_pattern_bytes(
                        256u * 32u, static_cast<uint32_t>(a * 1000 + fp));
                    expected_full_pages.push_back(page_bytes);
                    codec->write_l1_page(session_pages[fp], std::move(page_bytes));
                }

                std::vector<uint8_t> expected_partial;
                if (tail_len > 0) {
                    expected_partial = make_pattern_bytes(
                        tail_len * 32u, static_cast<uint32_t>(a * 2000 + turn));
                    codec->write_l1_page(session_pages[new_full], expected_partial);
                }
                const auto expected_state = make_pattern_bytes(
                    1024u, static_cast<uint32_t>(a * 3000 + turn));
                codec->write_l1_state(state_slot, expected_state);

                // Asynchronously back up newly completed full pages & exact tail state.
                coord.write_through_session_pages(history, session_pages, prev_full, new_full);
                const auto chain =
                    compute_page_key_chain(coord.model_fingerprint(), history, 256u);
                const auto tail_slice =
                    (tail_len > 0)
                        ? std::span<const int32_t>(history).subspan(new_full * 256u, tail_len)
                        : std::span<const int32_t>{};
                const int32_t partial_pid =
                    (tail_len > 0) ? session_pages[new_full] : -1;
                if (!coord.write_through_tail_state(
                        state_slot, partial_pid, history.size(), chain.back(), tail_slice)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                coord.flush_pending_writes();

                // Simulate full L1 eviction of the client's pages and state slot between turns.
                for (int32_t pid : session_pages) {
                    codec->evict_l1_page(pid);
                }
                codec->evict_l1_state(state_slot);

                // Next turn arrives: probe & promote exact history back into fresh L1 pages!
                const auto probe = coord.probe_prefix(history, 0u, true);
                if (!probe.hit || probe.total_matched_tokens != history.size() ||
                    !probe.has_tail_state) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }

                const auto prom = coord.promote_prefix(probe, history, session_pages, state_slot);
                if (!prom.ok || prom.new_committed_tokens != history.size()) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }

                // Verify bit-exact restoration across every page and state slot.
                for (size_t fp = 0; fp < new_full; ++fp) {
                    if (codec->read_l1_page(session_pages[fp]) != expected_full_pages[fp]) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
                if (tail_len > 0 &&
                    codec->read_l1_page(session_pages[new_full]) != expected_partial) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                if (codec->read_l1_state(state_slot) != expected_state) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        });
    }

    for (auto& th : clients) {
        th.join();
    }

    CHECK(!failed.load());
    const auto st = coord.stats();
    CHECK(st.promote_hits == 8u * 3u);
    CHECK(st.promote_crc_errors == 0u);
    CHECK(st.write_through_dropped == 0u);
}

void test_tail_index_pruning_and_promote_tokens_accounting() {
    // 1. KvTierConfig::enabled() matches TieredKvCoordinator::enabled() when only L3 is configured.
    {
        ModelCacheIdentity id;
        id.page_tokens = 256u;
        id.kv_page_bytes = 256u * 32u;
        id.state_bytes = 1024u;
        auto codec = std::make_shared<MockKvPageCodec>(id, 32u);

        KvTierConfig l3_only_cfg;
        l3_only_cfg.enable_l3_local_ssd = true;
        l3_only_cfg.l3_capacity_gb = 10.0;
        l3_only_cfg.l3_ssd_dir = "fixtures/unused-l3";
        CHECK(!l3_only_cfg.enabled());

        TieredKvCoordinator coord(l3_only_cfg, codec);
        CHECK(!coord.enabled());
    }

    // 2. Stale tail_index_ entries evicted from L2 are pruned on probe_prefix so subsequent
    //    probes do not waste extra tier probe calls.
    {
        ModelCacheIdentity id;
        id.arch_name = "qwen4_moe";
        id.model_id = "Qwen4-Prune-Test";
        id.kv_dtype = "nvfp4";
        id.page_tokens = 64u;
        id.kv_page_bytes = 64u * 16u;
        id.state_bytes = 512u;
        id.prefill_tokens_per_sec = 5000.0;

        auto codec = std::make_shared<MockKvPageCodec>(id, 16u);
        auto l2 = std::make_shared<L2HostTier>(1u * 1024u * 1024u);

        KvTierConfig cfg;
        cfg.min_promote_tokens = 16u;
        TieredKvCoordinator coord(cfg, codec);
        coord.attach_custom_tier(l2);

        const auto base_prompt = make_tokens(96u, 321u);
        const auto next_prompt = make_tokens(112u, 321u); // Same 96-token prefix + 16 appended
        const auto chain = compute_page_key_chain(coord.model_fingerprint(), base_prompt, 64u);
        CHECK(chain.size() == 1u);

        codec->write_l1_page(0, make_pattern_bytes(64u * 16u, 11u));
        codec->write_l1_page(1, make_pattern_bytes(32u * 16u, 12u));
        codec->write_l1_state(0, make_pattern_bytes(512u, 13u));

        CHECK(coord.write_through_full_page(0, chain[0],
                                            std::span<const int32_t>(base_prompt).subspan(0, 64u)));
        CHECK(coord.write_through_tail_state(
            0, 1, 96u, chain[0], std::span<const int32_t>(base_prompt).subspan(64u, 32u)));
        coord.flush_pending_writes();

        CHECK(coord.tail_index_anchor_count() == 1u);
        CHECK(coord.tail_index_entry_count() == 1u);
        CHECK(coord.probe_prefix(next_prompt, 0u, true).hit);

        // Simulate backing tier eviction of the tail blob while keeping the full page blob.
        std::vector<uint8_t> saved_page_blob;
        CHECK(l2->get_blob(chain[0], saved_page_blob));
        l2->clear();
        CHECK(l2->put_blob(chain[0], saved_page_blob));

        // First probe discovers the tail blob was evicted and prunes it from tail_index_.
        const uint64_t probes_before_first = l2->stats().probe_calls;
        const auto miss1 = coord.probe_prefix(next_prompt, 0u, true);
        CHECK(!miss1.hit);
        CHECK(coord.tail_index_entry_count() == 0u);
        CHECK(coord.tail_index_anchor_count() == 0u);
        CHECK(coord.stats().tail_index_bytes == 0u);
        CHECK(l2->stats().probe_calls > probes_before_first + 1u);

        // Second probe makes no wasted indexed-tail probes (only main probe + aligned fallback).
        const uint64_t probes_before_second = l2->stats().probe_calls;
        const auto miss2 = coord.probe_prefix(next_prompt, 0u, true);
        CHECK(!miss2.hit);
        const uint64_t second_delta = l2->stats().probe_calls - probes_before_second;
        CHECK(second_delta == 2u); // 1 prefix probe + 1 aligned checkpoint probe (0 stale tail probes)
    }

    // 3. promote_tokens_ counts only newly promoted tokens when L1 already matched a partial tail.
    {
        ModelCacheIdentity id;
        id.arch_name = "qwen4_moe";
        id.model_id = "Qwen4-PromoteTokens-Test";
        id.kv_dtype = "nvfp4";
        id.page_tokens = 256u;
        id.kv_page_bytes = 256u * 32u;
        id.state_bytes = 1024u;
        id.prefill_tokens_per_sec = 10000.0;

        auto codec = std::make_shared<MockKvPageCodec>(id, 32u);
        KvTierConfig cfg;
        cfg.l2_capacity_gb = 0.05;
        cfg.min_promote_tokens = 64u;

        TieredKvCoordinator coord(cfg, codec);
        const auto prompt = make_tokens(500u, 777u);
        const auto chain = compute_page_key_chain(coord.model_fingerprint(), prompt, 256u);
        CHECK(chain.size() == 1u);

        codec->write_l1_page(0, make_pattern_bytes(256u * 32u, 21u));
        codec->write_l1_page(1, make_pattern_bytes(244u * 32u, 22u));
        codec->write_l1_state(0, make_pattern_bytes(1024u, 23u));

        CHECK(coord.write_through_full_page(0, chain[0],
                                            std::span<const int32_t>(prompt).subspan(0u, 256u)));
        CHECK(coord.write_through_tail_state(
            0, 1, 500u, chain[0], std::span<const int32_t>(prompt).subspan(256u, 244u)));
        coord.flush_pending_writes();

        // Suppose L1 already matched 356 tokens (1 full page + 100 partial tail tokens).
        const auto probe = coord.probe_prefix(prompt, 356u, true);
        CHECK(probe.hit);
        CHECK(probe.l1_matched_full_pages == 1u);
        CHECK(probe.l1_matched_tokens == 356u);
        CHECK(probe.total_matched_tokens == 500u);

        const std::vector<int32_t> dst_pages = {10, 11};
        const auto prom = coord.promote_prefix(probe, prompt, dst_pages, 2);
        CHECK(prom.ok);
        CHECK(prom.new_committed_tokens == 500u);
        CHECK(coord.stats().promote_tokens == 144u);
    }
}

void test_concurrent_attach_custom_tier_and_probe() {
    ModelCacheIdentity id;
    id.arch_name = "qwen4_moe";
    id.model_id = "Qwen4-AttachRace-Test";
    id.kv_dtype = "nvfp4";
    id.page_tokens = 64u;
    id.kv_page_bytes = 64u * 16u;
    id.state_bytes = 256u;
    id.prefill_tokens_per_sec = 8000.0;

    auto codec = std::make_shared<MockKvPageCodec>(id, 16u);
    codec->write_l1_page(0, make_pattern_bytes(64u * 16u, 55u));

    KvTierConfig cfg;
    cfg.min_promote_tokens = 32u;
    TieredKvCoordinator coord(cfg, codec);

    const auto prompt = make_tokens(64u, 909u);
    const auto chain = compute_page_key_chain(coord.model_fingerprint(), prompt, 64u);
    CHECK(chain.size() == 1u);

    std::atomic<bool> stop{false};
    auto attacher = std::async(std::launch::async, [&]() {
        for (int i = 0; i < 40; ++i) {
            auto fresh_l2 = std::make_shared<L2HostTier>(1u * 1024u * 1024u);
            coord.attach_custom_tier(fresh_l2);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_acquire)) {
                (void)coord.enabled();
                (void)coord.probe_prefix(prompt, 0u, false);
                (void)coord.stats();
                (void)coord.write_through_full_page(0, chain[0], prompt);
            }
        });
    }

    // Tier replacement must finish even under continuous write pressure.
    const auto status = attacher.wait_for(std::chrono::seconds(10));
    stop.store(true, std::memory_order_release);
    for (auto& th : readers) {
        th.join();
    }
    attacher.get();
    coord.flush_pending_writes();
    CHECK(status == std::future_status::ready);
    CHECK(coord.enabled());
}

void test_l2_host_tier_shared_zero_copy_and_concurrent_rw() {
    // Verify SharedBlob zero-copy retention even after LRU eviction.
    {
        L2HostTier l2(4096u);
        const CacheKey k1{77u, 1u};
        const CacheKey k2{77u, 2u};
        const auto expected1 = make_pattern_bytes(3072u, 101u);
        auto shared_in = std::make_shared<std::vector<uint8_t>>(expected1);
        const uint8_t* orig_ptr = shared_in->data();

        CHECK(l2.put_blob_shared(k1, shared_in));
        auto got_shared = l2.get_blob_shared(k1);
        CHECK(got_shared != nullptr);
        CHECK(got_shared->data() == orig_ptr);

        // Insert k2, forcing eviction of k1 while `got_shared` is still held by reader.
        CHECK(l2.put_blob(k2, make_pattern_bytes(3072u, 202u)));
        CHECK(!l2.contains(k1));
        CHECK(l2.contains(k2));
        CHECK(*got_shared == expected1);
    }

    // Concurrent multi-threaded readers & writers exercising shared + copy paths.
    {
        constexpr size_t kCap = 128u * 1024u;
        L2HostTier l2(kCap);
        std::atomic<bool> failed{false};
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&, t]() {
                for (int i = 0; i < 200; ++i) {
                    const uint64_t id = static_cast<uint64_t>((t * 13 + i) % 64);
                    const CacheKey k{0x5555u, id};
                    const auto expected = make_pattern_bytes(4096u, static_cast<uint32_t>(id + 1));
                    if ((i & 1) == 0) {
                        auto sb = std::make_shared<std::vector<uint8_t>>(expected);
                        (void)l2.put_blob_shared(k, std::move(sb));
                    } else {
                        (void)l2.put_blob(k, expected);
                    }

                    if (auto got = l2.get_blob_shared(k); got != nullptr && *got != expected) {
                        failed.store(true, std::memory_order_relaxed);
                    }
                    std::vector<uint8_t> copied;
                    if (l2.get_blob(k, copied) && copied != expected) {
                        failed.store(true, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        CHECK(!failed.load());
        CHECK(l2.stats().used_bytes <= kCap);
    }
}

void test_l4_probe_not_blocked_by_slow_write_channel() {
    auto backing = std::make_shared<L2HostTier>(16u * 1024u * 1024u);
    L4LoopbackServer server(backing);
    std::string err;
    CHECK(server.start(&err));

    L4RemoteTierConfig cfg;
    cfg.endpoint = server.endpoint();
    cfg.bandwidth_mbps = 100.0;
    cfg.probe_timeout_ms = 80u;
    cfg.io_timeout_ms = 2000u;
    cfg.circuit_open_ms = 200u;

    L4RemoteTier client(cfg);

    const CacheKey k_existing{42u, 1u};
    const CacheKey k_slow_put{42u, 2u};
    const auto existing_blob = make_pattern_bytes(4096u, 111u);
    const auto slow_blob = make_pattern_bytes(64u * 1024u, 222u);

    // Seed k_existing before injecting write delay.
    CHECK(client.put_blob(k_existing, existing_blob));

    // Inject a 300ms delay on PutBlob ONLY (read/probe channel must stay fast).
    server.set_put_artificial_delay_ms(300u);

    std::atomic<bool> put_ok{false};
    std::thread slow_writer([&]() {
        put_ok.store(client.put_blob(k_slow_put, slow_blob), std::memory_order_release);
    });

    // Give the background write a head start so it is actively holding write_ch_.io_mutex.
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    const std::vector<CacheKey> chain = {k_existing};
    const auto t0 = std::chrono::steady_clock::now();
    const auto pr = client.probe_prefix(chain, 0u, nullptr);
    std::vector<uint8_t> fetched;
    const bool got = client.get_blob(k_existing, fetched);
    const auto fg_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();

    CHECK(pr.matched_full_pages == 1u);
    CHECK(got);
    CHECK(fetched == existing_blob);
    // Foreground probe + get must complete well before the 300ms background write finishes.
    CHECK(fg_ms < 150);

    slow_writer.join();
    CHECK(put_ok.load(std::memory_order_acquire));

    std::vector<uint8_t> slow_fetched;
    CHECK(client.get_blob(k_slow_put, slow_fetched));
    CHECK(slow_fetched == slow_blob);

    server.stop();
}

void test_kv_tier_config_l2_capacity_bounds() {
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    constexpr size_t kMaxSafeBytes = std::numeric_limits<size_t>::max() / 2u;
    constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;

    for (double bad : {kNaN, -kNaN, kInf, -kInf, -1.0, -1e-9, 0.0}) {
        KvTierConfig cfg;
        cfg.l2_capacity_gb = bad;
        CHECK(cfg.l2_capacity_bytes() == 0u);
        CHECK(!cfg.enabled());
    }

    constexpr double kMaxSafeGiB = static_cast<double>(kMaxSafeBytes) / kGiB;
    for (double huge : {kMaxSafeGiB, 1e30, 1e300, std::numeric_limits<double>::max()}) {
        KvTierConfig cfg;
        cfg.l2_capacity_gb = huge;
        CHECK(cfg.l2_capacity_bytes() == kMaxSafeBytes);
        CHECK(cfg.enabled());
    }

    {
        KvTierConfig cfg;
        cfg.l2_capacity_gb = std::nextafter(kMaxSafeGiB, 0.0);
        CHECK(cfg.l2_capacity_bytes() == static_cast<size_t>(cfg.l2_capacity_gb * kGiB));
        CHECK(cfg.l2_capacity_bytes() < kMaxSafeBytes);
    }

    {
        KvTierConfig cfg;
        cfg.l2_capacity_gb = 1.5;
        CHECK(cfg.l2_capacity_bytes() == kGiB + kGiB / 2u);
        CHECK(cfg.enabled());
    }

    {
        KvTierConfig cfg;
        cfg.l2_capacity_gb = 4.0;
        CHECK(cfg.l2_capacity_bytes() == 4ULL * kGiB);
        CHECK(cfg.enabled());
    }
}

void test_l4_malformed_and_truncated_frames() {
    using q4::test::ScopedFd;

    auto send_all = [](int fd, const uint8_t* data, size_t len) noexcept {
        size_t sent = 0;
        while (sent < len) {
            const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
            if (n > 0) {
                sent += static_cast<size_t>(n);
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            break;
        }
    };

    auto append_u32_le = [](std::vector<uint8_t>& buf, uint32_t v) {
        for (unsigned i = 0; i < 4u; ++i) {
            buf.push_back(static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu));
        }
    };
    auto append_u64_le = [](std::vector<uint8_t>& buf, uint64_t v) {
        for (unsigned i = 0; i < 8u; ++i) {
            buf.push_back(static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu));
        }
    };

    // Read at least the client's 16-byte frame header (and body if small) so closing the
    // connection sends a clean FIN rather than a TCP RST before the client reads our bytes.
    auto drain_client_request = [](int fd) noexcept {
        auto read_some = [fd](uint8_t* dst, size_t want) noexcept -> bool {
            size_t got = 0;
            while (got < want) {
                struct pollfd pfd {};
                pfd.fd = fd;
                pfd.events = POLLIN;
                const int pr = ::poll(&pfd, 1, 500);
                if (pr < 0 && errno == EINTR) continue;
                if (pr <= 0) return false;
                const ssize_t n = ::recv(fd, dst + got, want - got, 0);
                if (n > 0) {
                    got += static_cast<size_t>(n);
                    continue;
                }
                if (n < 0 && errno == EINTR) continue;
                return false;
            }
            return true;
        };

        std::array<uint8_t, 16> req_hdr{};
        if (!read_some(req_hdr.data(), req_hdr.size())) return;
        uint64_t req_body_len = 0;
        for (unsigned i = 0; i < 8u; ++i) {
            req_body_len |= static_cast<uint64_t>(req_hdr[8u + i]) << (i * 8u);
        }
        if (req_body_len > 0 && req_body_len <= 65536u) {
            std::vector<uint8_t> discard(static_cast<size_t>(req_body_len));
            (void)read_some(discard.data(), discard.size());
        }
    };

    ScopedFd listen_fd(::socket(AF_INET, SOCK_STREAM, 0));
    CHECK(static_cast<bool>(listen_fd));

    int one = 1;
    CHECK(::setsockopt(listen_fd.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) == 0);

    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(0);
    CHECK(::bind(listen_fd.get(), reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr)) == 0);
    CHECK(::listen(listen_fd.get(), 16) == 0);

    socklen_t addr_len = sizeof(addr);
    CHECK(::getsockname(listen_fd.get(), reinterpret_cast<struct sockaddr*>(&addr), &addr_len) == 0);
    const uint16_t port = ntohs(addr.sin_port);
    CHECK(port > 0u);

    std::atomic<bool> stop_server{false};
    std::atomic<int> handled_conns{0};

    std::thread server_thread([&]() {
        while (!stop_server.load(std::memory_order_acquire) &&
               handled_conns.load(std::memory_order_acquire) < 5) {
            struct pollfd pfd {};
            pfd.fd = listen_fd.get();
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, 20);
            if (pr <= 0) continue;

            ScopedFd cfd(::accept(listen_fd.get(), nullptr, nullptr));
            if (!cfd) continue;

            drain_client_request(cfd.get());

            const int step = handled_conns.fetch_add(1, std::memory_order_acq_rel);
            std::vector<uint8_t> payload;
            switch (step) {
                case 0: {
                    // 1. Half header (7 bytes only) then immediate close.
                    const uint8_t half_hdr[7] = {'Q', '4', 'L', '4', 0, 0, 0};
                    send_all(cfd.get(), half_hdr, sizeof(half_hdr));
                    break;
                }
                case 1: {
                    // 2. Invalid magic (0xDEADBEEF + 12 bytes) then immediate close.
                    append_u32_le(payload, 0xDEADBEEFu);
                    payload.resize(16u, 0u);
                    send_all(cfd.get(), payload.data(), payload.size());
                    break;
                }
                case 2: {
                    // 3. Valid magic + oversized body_len (256 MiB > 128 MiB cap) then close.
                    append_u32_le(payload, 0x51344C34u);
                    payload.push_back(0u); // status = OK
                    payload.push_back(0u);
                    payload.push_back(0u);
                    payload.push_back(0u);
                    append_u64_le(payload, 256ULL * 1024ULL * 1024ULL);
                    send_all(cfd.get(), payload.data(), payload.size());
                    break;
                }
                case 3: {
                    // 4. Mid-frame disconnect: valid magic + status=0 + body_len=4096,
                    //    only 128 body bytes sent before close.
                    append_u32_le(payload, 0x51344C34u);
                    payload.push_back(0u); // status = OK
                    payload.push_back(0u);
                    payload.push_back(0u);
                    payload.push_back(0u);
                    append_u64_le(payload, 4096ULL);
                    payload.resize(16u + 128u, 0xABu);
                    send_all(cfd.get(), payload.data(), payload.size());
                    break;
                }
                case 4: {
                    // 5. Valid ProbePrefix response frame:
                    //    magic=0x51344C34, status=0, body_len=13,
                    //    matched=1, tail_present=0, tail_bytes=0.
                    append_u32_le(payload, 0x51344C34u);
                    payload.push_back(0u); // status = OK
                    payload.push_back(0u);
                    payload.push_back(0u);
                    payload.push_back(0u);
                    append_u64_le(payload, 13ULL);
                    append_u32_le(payload, 1u); // matched_full_pages = 1
                    payload.push_back(0u);      // tail_present = 0
                    append_u64_le(payload, 0ULL); // tail_bytes = 0
                    send_all(cfd.get(), payload.data(), payload.size());

                    // Keep socket open briefly until client finishes reading or test ends.
                    for (int wait_i = 0; wait_i < 20 && !stop_server.load(std::memory_order_acquire);
                         ++wait_i) {
                        struct pollfd cpfd {};
                        cpfd.fd = cfd.get();
                        cpfd.events = POLLIN;
                        if (::poll(&cpfd, 1, 20) > 0) break;
                    }
                    break;
                }
                default:
                    break;
            }
            // ScopedFd closes cfd immediately on loop iteration end.
        }
    });

    struct ServerThreadGuard {
        std::atomic<bool>& stop;
        std::thread& th;
        ~ServerThreadGuard() noexcept {
            stop.store(true, std::memory_order_release);
            if (th.joinable()) th.join();
        }
    } server_guard{stop_server, server_thread};

    L4RemoteTierConfig cfg;
    cfg.endpoint = "127.0.0.1:" + std::to_string(port);
    cfg.bandwidth_mbps = 100.0;
    cfg.probe_timeout_ms = 200u;
    cfg.io_timeout_ms = 300u;
    cfg.circuit_open_ms = 120u;

    L4RemoteTier client(cfg);
    CHECK(client.is_healthy());

    const std::vector<CacheKey> keys = {CacheKey{100u, 1u}, CacheKey{100u, 2u}};

    // Scenario 1: half header -> probe_prefix fails safely.
    const auto p1 = client.probe_prefix(keys, 0u, nullptr);
    CHECK(p1.matched_full_pages == 0u);
    CHECK(!p1.tail_state_present);
    CHECK(client.stats().io_errors == 1u);

    // Scenario 2: invalid magic -> get_blob fails safely & pauses use after consecutive errors (>= 2 errors).
    std::vector<uint8_t> blob_out;
    CHECK(!client.get_blob(keys[0], blob_out));
    CHECK(blob_out.empty());
    CHECK(!client.is_healthy());
    CHECK(client.stats().circuit_open);
    CHECK(client.stats().io_errors >= 2u);

    // Wait for cooldown so Scenario 3 actually hits the wire (probe recovery attempt).
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(client.is_healthy());

    // Scenario 3: valid magic + 256 MiB body_len -> get_blobs_batch rejects safely & re-opens circuit.
    std::vector<std::vector<uint8_t>> batch_out;
    CHECK(client.get_blobs_batch(keys, batch_out) == 0u);
    CHECK(!client.is_healthy());
    CHECK(client.stats().circuit_open);
    CHECK(client.stats().io_errors >= 3u);

    // Wait for cooldown so Scenario 4 actually hits the wire (probe recovery attempt).
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(client.is_healthy());

    // Scenario 4: mid-frame disconnect (header claims 4096 B, only 128 B sent) -> fails safely & re-opens circuit.
    blob_out.clear();
    CHECK(!client.get_blob(keys[1], blob_out));
    CHECK(blob_out.empty());
    CHECK(!client.is_healthy());
    CHECK(client.stats().circuit_open);
    CHECK(client.stats().io_errors >= 4u);

    // Wait for cooldown -> Scenario 5 valid ProbePrefix frame triggers automatic probe recovery (冷却后的试探恢复).
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    CHECK(client.is_healthy());

    const auto recovered = client.probe_prefix(keys, 0u, nullptr);
    CHECK(recovered.matched_full_pages == 1u);
    CHECK(!recovered.tail_state_present);
    CHECK(recovered.tail_state_bytes == 0u);
    CHECK(client.is_healthy());
    CHECK(!client.stats().circuit_open);
    CHECK(handled_conns.load(std::memory_order_acquire) == 5);
}

} // namespace

int main(int argc, char** argv) {
    q4::test::TestRunner runner("engine_kv_tier_test", argc, argv);
    runner.add("test_cache_key_determinism_and_sensitivity",
               test_cache_key_determinism_and_sensitivity);
    runner.add("test_blob_envelope_and_crc32c", test_blob_envelope_and_crc32c);
    runner.add("test_cost_aware_gate", test_cost_aware_gate);
    runner.add("test_kv_tier_config_l2_capacity_bounds", test_kv_tier_config_l2_capacity_bounds);
    runner.add("test_l2_host_tier", test_l2_host_tier);
    runner.add("test_l4_remote_tier_and_circuit_breaker",
               test_l4_remote_tier_and_circuit_breaker);
    runner.add("test_l4_malformed_and_truncated_frames", test_l4_malformed_and_truncated_frames);
    runner.add("test_coordinator_roundtrip_and_modes", test_coordinator_roundtrip_and_modes);
    runner.add("test_coordinator_crc_corruption_fallback",
               test_coordinator_crc_corruption_fallback);
    runner.add("test_revision_isolation_and_short_batches",
               test_revision_isolation_and_short_batches);
    runner.add("test_l4_promotion_budget", test_l4_promotion_budget);
    runner.add("test_coordinator_l4_backfill_and_cost_gate",
               test_coordinator_l4_backfill_and_cost_gate);
    runner.add("test_write_reservations", test_write_reservations);
    runner.add("test_tail_index_budget", test_tail_index_budget);
    runner.add("test_multi_turn_concurrent_clients", test_multi_turn_concurrent_clients);
    runner.add("test_tail_index_pruning_and_promote_tokens_accounting",
               test_tail_index_pruning_and_promote_tokens_accounting);
    runner.add("test_concurrent_attach_custom_tier_and_probe",
               test_concurrent_attach_custom_tier_and_probe);
    runner.add("test_l2_host_tier_shared_zero_copy_and_concurrent_rw",
               test_l2_host_tier_shared_zero_copy_and_concurrent_rw);
    runner.add("test_l4_probe_not_blocked_by_slow_write_channel",
               test_l4_probe_not_blocked_by_slow_write_channel);
    return runner.run_all();
}
