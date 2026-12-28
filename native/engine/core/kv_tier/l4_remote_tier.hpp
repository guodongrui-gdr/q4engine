#pragma once

#include "engine/core/kv_tier/types.hpp"

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <sys/socket.h>
#include <vector>

namespace q4::engine::kv_tier {

// Wire protocol constants for L4 Remote LAN SSD Tier (compact binary TCP frames).
// Designed for single-RTT prefix probing + streaming batch transfers on 100 MB/s+ LANs.
enum class L4OpCode : uint8_t {
    ProbePrefix = 1,
    GetBlob = 2,
    PutBlob = 3,
    GetBatch = 4,
};

inline constexpr uint32_t kL4WireMagic = 0x51344C34u; // "Q4L4"
inline constexpr size_t kL4FrameHeaderBytes = 16u;
inline constexpr uint64_t kL4MaxFrameBodyBytes = 128ULL * 1024ULL * 1024ULL; // 128 MiB safety cap
inline constexpr uint32_t kL4MaxBatchKeys = 65536u;
inline constexpr uint8_t kL4StatusOk = 0u;
inline constexpr uint8_t kL4StatusMiss = 1u;
inline constexpr uint8_t kL4StatusErr = 2u;

struct L4RemoteTierConfig {
    std::string endpoint;             // "host:port"
    double bandwidth_mbps = 100.0;    // Default 100 MB/s (~1GbE LAN)
    uint32_t probe_timeout_ms = 15;
    uint32_t io_timeout_ms = 2000;
    uint32_t circuit_open_ms = 5000;
};

// L4 Remote LAN SSD client implementing IKvTierBackend over POSIX TCP sockets
// with strict per-op timeouts and automatic pause-on-failure protection (连续出错后暂停使用) so LAN stalls or
// peer reboots transparently fall back to local recomputation.
class L4RemoteTier final : public IKvTierBackend {
public:
    explicit L4RemoteTier(L4RemoteTierConfig cfg);
    ~L4RemoteTier() override;

    L4RemoteTier(const L4RemoteTier&) = delete;
    L4RemoteTier& operator=(const L4RemoteTier&) = delete;

    TierKind kind() const noexcept override { return TierKind::L4RemoteLan; }
    double bandwidth_mbps() const noexcept override { return cfg_.bandwidth_mbps; }
    bool is_healthy() const noexcept override;

    ProbePrefixResult probe_prefix(std::span<const CacheKey> page_keys,
                                   size_t start_page_index,
                                   const CacheKey* optional_tail_key) override;

    bool get_blob(const CacheKey& key, std::vector<uint8_t>& out_blob) override;
    size_t get_blobs_batch(std::span<const CacheKey> keys,
                           std::vector<std::vector<uint8_t>>& out_blobs) override;
    bool put_blob(const CacheKey& key, std::span<const uint8_t> blob) override;
    void clear() override;
    TierBackendStats stats() const override;

    static bool parse_endpoint(std::string_view endpoint,
                               std::string& out_host,
                               uint16_t& out_port) noexcept;

private:
    // Dedicated I/O channel so foreground probe/get traffic is never head-of-line
    // blocked by slow background put_blob transfers.
    struct Channel {
        std::mutex io_mutex;
        int sock_fd = -1;
    };

    struct ResolvedAddress {
        sockaddr_storage addr{};
        socklen_t addr_len = 0;
        int family = AF_UNSPEC;
        int socktype = SOCK_STREAM;
        int protocol = 0;
    };

    void resolve_endpoint_once() noexcept;
    bool circuit_allows_request() const noexcept;
    void record_failure(Channel& ch, bool immediate_open = false) noexcept;
    void record_success() noexcept;
    void close_socket_locked(Channel& ch) noexcept;
    bool ensure_connected_locked(Channel& ch, uint32_t timeout_ms);

    L4RemoteTierConfig cfg_;
    std::string host_;
    uint16_t port_ = 0;
    bool endpoint_valid_ = false;
    std::vector<ResolvedAddress> resolved_addrs_;

    Channel read_ch_;
    Channel write_ch_;

    // Lightweight metadata lock (never held across socket I/O or connect/poll).
    mutable std::mutex state_mutex_;
    std::chrono::steady_clock::time_point circuit_open_until_{};
    bool circuit_open_ = false;
    uint32_t consecutive_failures_ = 0;

    mutable uint64_t probe_calls_ = 0;
    mutable uint64_t get_hits_ = 0;
    mutable uint64_t get_misses_ = 0;
    mutable uint64_t get_bytes_ = 0;
    uint64_t put_ok_ = 0;
    uint64_t put_rejected_ = 0;
    uint64_t put_bytes_ = 0;
    uint64_t io_errors_ = 0;
};

} // namespace q4::engine::kv_tier
