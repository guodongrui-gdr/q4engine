#include "engine/core/kv_tier/l4_remote_tier.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace q4::engine::kv_tier {

namespace {

constexpr size_t kFrameHeaderBytes = kL4FrameHeaderBytes;
constexpr uint64_t kMaxFrameBodyBytes = kL4MaxFrameBodyBytes;
constexpr uint32_t kMaxBatchKeys = kL4MaxBatchKeys;

constexpr uint8_t kStatusOk = kL4StatusOk;
constexpr uint8_t kStatusMiss = kL4StatusMiss;
constexpr uint8_t kStatusErr = kL4StatusErr;

using SteadyClock = std::chrono::steady_clock;

void append_u8(std::vector<uint8_t>& buf, uint8_t v) {
    buf.push_back(v);
}

void append_u16(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (unsigned shift = 0; shift < 32u; shift += 8u) {
        buf.push_back(static_cast<uint8_t>((v >> shift) & 0xFFu));
    }
}

void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (unsigned shift = 0; shift < 64u; shift += 8u) {
        buf.push_back(static_cast<uint8_t>((v >> shift) & 0xFFu));
    }
}

void append_key(std::vector<uint8_t>& buf, const CacheKey& k) {
    append_u64(buf, k.hi);
    append_u64(buf, k.lo);
}

bool read_u8(std::span<const uint8_t> src, size_t& off, uint8_t& out) noexcept {
    if (off + 1u > src.size()) return false;
    out = src[off];
    off += 1u;
    return true;
}

bool read_u32(std::span<const uint8_t> src, size_t& off, uint32_t& out) noexcept {
    if (off + 4u > src.size()) return false;
    uint32_t v = 0;
    for (unsigned i = 0; i < 4u; ++i) {
        v |= static_cast<uint32_t>(src[off + i]) << (i * 8u);
    }
    off += 4u;
    out = v;
    return true;
}

bool read_u64(std::span<const uint8_t> src, size_t& off, uint64_t& out) noexcept {
    if (off + 8u > src.size()) return false;
    uint64_t v = 0;
    for (unsigned i = 0; i < 8u; ++i) {
        v |= static_cast<uint64_t>(src[off + i]) << (i * 8u);
    }
    off += 8u;
    out = v;
    return true;
}

bool set_nonblocking(int fd) noexcept {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

void set_tcp_nodelay(int fd) noexcept {
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

int remaining_ms(SteadyClock::time_point deadline) noexcept {
    const auto now = SteadyClock::now();
    if (now >= deadline) return 0;
    const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    if (rem <= 0) return 1;
    if (rem > std::numeric_limits<int>::max()) return std::numeric_limits<int>::max();
    return static_cast<int>(rem);
}

bool write_exact_deadline(int fd,
                          const uint8_t* data,
                          size_t len,
                          SteadyClock::time_point deadline) noexcept {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            const int rem = remaining_ms(deadline);
            if (rem <= 0) return false;
            struct pollfd pfd {};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            const int pr = ::poll(&pfd, 1, rem);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr == 0) {
                continue;
            }
            if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
                return false;
            }
            continue;
        }
        return false;
    }
    return true;
}

bool read_exact_deadline(int fd,
                         uint8_t* data,
                         size_t len,
                         SteadyClock::time_point deadline) noexcept {
    size_t got = 0;
    while (got < len) {
        const ssize_t n = ::recv(fd, data + got, len - got, 0);
        if (n > 0) {
            got += static_cast<size_t>(n);
            continue;
        }
        if (n == 0) {
            return false; // Peer closed connection.
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            const int rem = remaining_ms(deadline);
            if (rem <= 0) return false;
            struct pollfd pfd {};
            pfd.fd = fd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, rem);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr == 0) {
                continue;
            }
            if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) {
                return false;
            }
            continue;
        }
        return false;
    }
    return true;
}

bool send_frame_parts(int fd,
                      uint8_t field4,
                      uint8_t field5,
                      std::span<const uint8_t> part1,
                      std::span<const uint8_t> part2,
                      SteadyClock::time_point deadline) {
    const uint64_t total_len =
        static_cast<uint64_t>(part1.size()) + static_cast<uint64_t>(part2.size());
    std::vector<uint8_t> hdr;
    hdr.reserve(kFrameHeaderBytes);
    append_u32(hdr, kL4WireMagic);
    append_u8(hdr, field4);
    append_u8(hdr, field5);
    append_u16(hdr, 0u);
    append_u64(hdr, total_len);

    if (!write_exact_deadline(fd, hdr.data(), hdr.size(), deadline)) {
        return false;
    }
    if (!part1.empty() &&
        !write_exact_deadline(fd, part1.data(), part1.size(), deadline)) {
        return false;
    }
    if (!part2.empty() &&
        !write_exact_deadline(fd, part2.data(), part2.size(), deadline)) {
        return false;
    }
    return true;
}

bool send_frame(int fd,
                uint8_t field4,
                uint8_t field5,
                std::span<const uint8_t> body,
                SteadyClock::time_point deadline) {
    return send_frame_parts(fd, field4, field5, body, {}, deadline);
}

bool recv_response_frame(int fd,
                         uint8_t& out_status,
                         std::vector<uint8_t>& out_body,
                         SteadyClock::time_point deadline) {
    std::array<uint8_t, kFrameHeaderBytes> hdr{};
    if (!read_exact_deadline(fd, hdr.data(), hdr.size(), deadline)) {
        return false;
    }
    size_t off = 0;
    uint32_t magic = 0;
    uint8_t status = 0;
    uint8_t reserved0 = 0;
    uint8_t reserved1_lo = 0;
    uint8_t reserved1_hi = 0;
    uint64_t body_len = 0;
    if (!read_u32(hdr, off, magic) ||
        !read_u8(hdr, off, status) ||
        !read_u8(hdr, off, reserved0) ||
        !read_u8(hdr, off, reserved1_lo) ||
        !read_u8(hdr, off, reserved1_hi) ||
        !read_u64(hdr, off, body_len)) {
        return false;
    }
    (void)reserved0;
    (void)reserved1_lo;
    (void)reserved1_hi;

    if (magic != kL4WireMagic || body_len > kMaxFrameBodyBytes) {
        return false;
    }
    out_status = status;
    out_body.resize(static_cast<size_t>(body_len));
    if (body_len > 0 && !read_exact_deadline(fd, out_body.data(), out_body.size(), deadline)) {
        out_body.clear();
        return false;
    }
    return true;
}

} // namespace

// ============================================================================
// L4RemoteTier
// ============================================================================

L4RemoteTier::L4RemoteTier(L4RemoteTierConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.bandwidth_mbps <= 0.0) {
        cfg_.bandwidth_mbps = 100.0;
    }
    endpoint_valid_ = parse_endpoint(cfg_.endpoint, host_, port_);
    if (endpoint_valid_) {
        resolve_endpoint_once();
    }
}

void L4RemoteTier::resolve_endpoint_once() noexcept {
    resolved_addrs_.clear();
    if (!endpoint_valid_) {
        return;
    }

    // 1. Zero-blocking literal IPv4 fast path.
    {
        struct sockaddr_in sin {};
        sin.sin_family = AF_INET;
        sin.sin_port = htons(port_);
        if (::inet_pton(AF_INET, host_.c_str(), &sin.sin_addr) == 1) {
            ResolvedAddress ra{};
            std::memcpy(&ra.addr, &sin, sizeof(sin));
            ra.addr_len = sizeof(sin);
            ra.family = AF_INET;
            ra.socktype = SOCK_STREAM;
            ra.protocol = IPPROTO_TCP;
            try {
                resolved_addrs_.push_back(ra);
            } catch (...) {
            }
            return;
        }
    }

    // 2. Zero-blocking literal IPv6 fast path.
    {
        struct sockaddr_in6 sin6 {};
        sin6.sin6_family = AF_INET6;
        sin6.sin6_port = htons(port_);
        if (::inet_pton(AF_INET6, host_.c_str(), &sin6.sin6_addr) == 1) {
            ResolvedAddress ra{};
            std::memcpy(&ra.addr, &sin6, sizeof(sin6));
            ra.addr_len = sizeof(sin6);
            ra.family = AF_INET6;
            ra.socktype = SOCK_STREAM;
            ra.protocol = IPPROTO_TCP;
            try {
                resolved_addrs_.push_back(ra);
            } catch (...) {
            }
            return;
        }
    }

    // 3. Hostname resolution once at construction time (never under io_mutex).
    try {
        struct addrinfo hints {};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;

        const std::string port_str = std::to_string(port_);
        struct addrinfo* res = nullptr;
        if (::getaddrinfo(host_.c_str(), port_str.c_str(), &hints, &res) != 0 || res == nullptr) {
            return;
        }
        for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
            if (rp->ai_addr == nullptr || rp->ai_addrlen == 0 ||
                static_cast<size_t>(rp->ai_addrlen) > sizeof(sockaddr_storage)) {
                continue;
            }
            ResolvedAddress ra{};
            std::memcpy(&ra.addr, rp->ai_addr, static_cast<size_t>(rp->ai_addrlen));
            ra.addr_len = rp->ai_addrlen;
            ra.family = rp->ai_family;
            ra.socktype = rp->ai_socktype;
            ra.protocol = rp->ai_protocol;
            resolved_addrs_.push_back(ra);
        }
        ::freeaddrinfo(res);
    } catch (...) {
        resolved_addrs_.clear();
    }
}

L4RemoteTier::~L4RemoteTier() {
    std::scoped_lock lock(read_ch_.io_mutex, write_ch_.io_mutex);
    close_socket_locked(read_ch_);
    close_socket_locked(write_ch_);
}

bool L4RemoteTier::parse_endpoint(std::string_view endpoint,
                                  std::string& out_host,
                                  uint16_t& out_port) noexcept {
    if (endpoint.empty()) return false;

    std::string_view host_part;
    std::string_view port_part;

    if (endpoint.front() == '[') {
        const size_t close = endpoint.find(']');
        if (close == std::string_view::npos || close <= 1u) return false;
        if (close + 2u > endpoint.size() || endpoint[close + 1u] != ':') return false;
        host_part = endpoint.substr(1u, close - 1u);
        port_part = endpoint.substr(close + 2u);
    } else {
        const size_t colon = endpoint.rfind(':');
        if (colon == std::string_view::npos || colon == 0u || colon + 1u >= endpoint.size()) {
            return false;
        }
        host_part = endpoint.substr(0u, colon);
        port_part = endpoint.substr(colon + 1u);
        // Reject unbracketed IPv6 literals with multiple colons.
        if (host_part.find(':') != std::string_view::npos) {
            return false;
        }
    }

    if (host_part.empty() || port_part.empty() || port_part.size() > 5u) {
        return false;
    }

    uint32_t port_val = 0;
    for (char c : port_part) {
        if (c < '0' || c > '9') return false;
        port_val = port_val * 10u + static_cast<uint32_t>(c - '0');
    }
    if (port_val == 0u || port_val > 65535u) {
        return false;
    }

    try {
        out_host.assign(host_part.data(), host_part.size());
    } catch (...) {
        return false;
    }
    out_port = static_cast<uint16_t>(port_val);
    return true;
}

bool L4RemoteTier::circuit_allows_request() const noexcept {
    if (!endpoint_valid_) return false;
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!circuit_open_) return true;
    return SteadyClock::now() >= circuit_open_until_;
}

bool L4RemoteTier::is_healthy() const noexcept {
    return circuit_allows_request();
}

void L4RemoteTier::close_socket_locked(Channel& ch) noexcept {
    if (ch.sock_fd >= 0) {
        ::close(ch.sock_fd);
        ch.sock_fd = -1;
    }
}

void L4RemoteTier::record_failure(Channel& ch, bool immediate_open) noexcept {
    close_socket_locked(ch);
    std::lock_guard<std::mutex> lock(state_mutex_);
    ++io_errors_;
    if (immediate_open && consecutive_failures_ < 1u) {
        consecutive_failures_ = 1u;
    }
    ++consecutive_failures_;
    if (consecutive_failures_ >= 2u || circuit_open_) {
        circuit_open_ = true;
        circuit_open_until_ = SteadyClock::now() +
                              std::chrono::milliseconds(cfg_.circuit_open_ms);
    }
}

void L4RemoteTier::record_success() noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    consecutive_failures_ = 0;
    circuit_open_ = false;
}

bool L4RemoteTier::ensure_connected_locked(Channel& ch, uint32_t timeout_ms) {
    if (ch.sock_fd >= 0) {
        return true;
    }
    if (!endpoint_valid_ || resolved_addrs_.empty()) {
        if (endpoint_valid_) {
            record_failure(ch, /*immediate_open=*/true);
        }
        return false;
    }

    const auto deadline = SteadyClock::now() + std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 1u);
    int connected_fd = -1;

    for (const auto& ra : resolved_addrs_) {
        int fd = ::socket(ra.family, ra.socktype, ra.protocol);
        if (fd < 0) continue;

        if (!set_nonblocking(fd)) {
            ::close(fd);
            continue;
        }
        set_tcp_nodelay(fd);

        const int rc = ::connect(fd,
                                 reinterpret_cast<const struct sockaddr*>(&ra.addr),
                                 ra.addr_len);
        if (rc == 0) {
            connected_fd = fd;
            break;
        }
        if (errno == EINPROGRESS) {
            while (true) {
                const int rem = remaining_ms(deadline);
                if (rem <= 0) {
                    ::close(fd);
                    fd = -1;
                    break;
                }
                struct pollfd pfd {};
                pfd.fd = fd;
                pfd.events = POLLOUT;
                const int pr = ::poll(&pfd, 1, rem);
                if (pr < 0 && errno == EINTR) continue;
                if (pr <= 0) {
                    ::close(fd);
                    fd = -1;
                    break;
                }
                int so_err = 0;
                socklen_t err_len = sizeof(so_err);
                if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &err_len) != 0 || so_err != 0) {
                    ::close(fd);
                    fd = -1;
                    break;
                }
                connected_fd = fd;
                break;
            }
            if (connected_fd >= 0) break;
        } else {
            ::close(fd);
        }
    }

    if (connected_fd < 0) {
        record_failure(ch, /*immediate_open=*/true);
        return false;
    }

    ch.sock_fd = connected_fd;
    return true;
}

ProbePrefixResult L4RemoteTier::probe_prefix(std::span<const CacheKey> page_keys,
                                             size_t start_page_index,
                                             const CacheKey* optional_tail_key) {
    {
        std::lock_guard<std::mutex> slock(state_mutex_);
        ++probe_calls_;
    }

    ProbePrefixResult result{};
    if (!circuit_allows_request()) {
        return result;
    }

    const std::span<const CacheKey> suffix =
        (start_page_index < page_keys.size())
            ? page_keys.subspan(start_page_index)
            : std::span<const CacheKey>{};
    if (suffix.empty() && optional_tail_key == nullptr) {
        return result;
    }
    if (suffix.size() > kMaxBatchKeys) {
        return result;
    }

    std::vector<uint8_t> req;
    req.reserve(5u + suffix.size() * 16u + (optional_tail_key != nullptr ? 16u : 0u));
    append_u32(req, static_cast<uint32_t>(suffix.size()));
    append_u8(req, optional_tail_key != nullptr ? 1u : 0u);
    for (const auto& k : suffix) {
        append_key(req, k);
    }
    if (optional_tail_key != nullptr) {
        append_key(req, *optional_tail_key);
    }

    std::lock_guard<std::mutex> io_lock(read_ch_.io_mutex);
    if (!circuit_allows_request()) {
        return result;
    }

    const auto deadline = SteadyClock::now() +
                          std::chrono::milliseconds(cfg_.probe_timeout_ms > 0 ? cfg_.probe_timeout_ms : 1u);

    const bool reused = (read_ch_.sock_fd >= 0);
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (!ensure_connected_locked(
                read_ch_, static_cast<uint32_t>(std::max(1, remaining_ms(deadline))))) {
            return result;
        }
        uint8_t status = kStatusErr;
        std::vector<uint8_t> resp;
        if (send_frame(read_ch_.sock_fd, static_cast<uint8_t>(L4OpCode::ProbePrefix), 0u, req, deadline) &&
            recv_response_frame(read_ch_.sock_fd, status, resp, deadline)) {
            if (status != kStatusOk || resp.size() != 13u) {
                record_failure(read_ch_);
                return result;
            }
            size_t off = 0;
            uint32_t matched = 0;
            uint8_t tail_present = 0;
            uint64_t tail_bytes = 0;
            if (!read_u32(resp, off, matched) ||
                !read_u8(resp, off, tail_present) ||
                !read_u64(resp, off, tail_bytes) ||
                matched > suffix.size() || tail_present > 1u ||
                tail_bytes > kMaxFrameBodyBytes) {
                record_failure(read_ch_);
                return result;
            }
            result.matched_full_pages = matched;
            result.tail_state_present = (tail_present != 0u);
            result.tail_state_bytes = static_cast<size_t>(tail_bytes);
            record_success();
            return result;
        }

        // Retry once only if a stale keep-alive socket failed before timeout elapsed.
        if (attempt == 0 && reused && remaining_ms(deadline) > 0) {
            close_socket_locked(read_ch_);
            continue;
        }
        record_failure(read_ch_);
        return result;
    }
    return result;
}

bool L4RemoteTier::get_blob(const CacheKey& key, std::vector<uint8_t>& out_blob) {
    out_blob.clear();
    if (!circuit_allows_request()) {
        return false;
    }

    std::vector<uint8_t> req;
    req.reserve(16u);
    append_key(req, key);

    std::lock_guard<std::mutex> io_lock(read_ch_.io_mutex);
    if (!circuit_allows_request()) {
        return false;
    }

    const auto deadline = SteadyClock::now() +
                          std::chrono::milliseconds(cfg_.io_timeout_ms > 0 ? cfg_.io_timeout_ms : 1u);
    const bool reused = (read_ch_.sock_fd >= 0);

    for (int attempt = 0; attempt < 2; ++attempt) {
        if (!ensure_connected_locked(
                read_ch_, static_cast<uint32_t>(std::max(1, remaining_ms(deadline))))) {
            return false;
        }
        uint8_t status = kStatusErr;
        std::vector<uint8_t> resp;
        if (send_frame(read_ch_.sock_fd, static_cast<uint8_t>(L4OpCode::GetBlob), 0u, req, deadline) &&
            recv_response_frame(read_ch_.sock_fd, status, resp, deadline)) {
            if (status == kStatusOk) {
                record_success();
                out_blob = std::move(resp);
                std::lock_guard<std::mutex> slock(state_mutex_);
                ++get_hits_;
                get_bytes_ += out_blob.size();
                return true;
            }
            if (status == kStatusMiss) {
                record_success();
                std::lock_guard<std::mutex> slock(state_mutex_);
                ++get_misses_;
                return false;
            }
            record_failure(read_ch_);
            return false;
        }

        if (attempt == 0 && reused && remaining_ms(deadline) > 0) {
            close_socket_locked(read_ch_);
            continue;
        }
        record_failure(read_ch_);
        return false;
    }
    return false;
}

size_t L4RemoteTier::get_blobs_batch(std::span<const CacheKey> keys,
                                     std::vector<std::vector<uint8_t>>& out_blobs) {
    out_blobs.assign(keys.size(), {});
    if (keys.empty()) return 0;
    if (keys.size() > kMaxBatchKeys) return 0;

    if (!circuit_allows_request()) {
        return 0;
    }

    std::vector<uint8_t> req;
    req.reserve(4u + keys.size() * 16u);
    append_u32(req, static_cast<uint32_t>(keys.size()));
    for (const auto& k : keys) {
        append_key(req, k);
    }

    std::lock_guard<std::mutex> io_lock(read_ch_.io_mutex);
    if (!circuit_allows_request()) {
        return 0;
    }

    const auto deadline = SteadyClock::now() +
                          std::chrono::milliseconds(cfg_.io_timeout_ms > 0 ? cfg_.io_timeout_ms : 1u);
    const bool reused = (read_ch_.sock_fd >= 0);

    for (int attempt = 0; attempt < 2; ++attempt) {
        if (!ensure_connected_locked(
                read_ch_, static_cast<uint32_t>(std::max(1, remaining_ms(deadline))))) {
            return 0;
        }
        uint8_t status = kStatusErr;
        std::vector<uint8_t> resp;
        if (send_frame(read_ch_.sock_fd, static_cast<uint8_t>(L4OpCode::GetBatch), 0u, req, deadline) &&
            recv_response_frame(read_ch_.sock_fd, status, resp, deadline)) {
            if (status != kStatusOk) {
                record_failure(read_ch_);
                return 0;
            }
            size_t off = 0;
            uint32_t hit_count = 0;
            if (!read_u32(resp, off, hit_count) || hit_count > keys.size()) {
                record_failure(read_ch_);
                return 0;
            }
            size_t total_hit_bytes = 0;
            for (uint32_t i = 0; i < hit_count; ++i) {
                uint64_t blob_len = 0;
                if (!read_u64(resp, off, blob_len) || blob_len > resp.size() - off) {
                    out_blobs.assign(keys.size(), {});
                    record_failure(read_ch_);
                    return 0;
                }
                out_blobs[i].assign(resp.begin() + static_cast<std::ptrdiff_t>(off),
                                    resp.begin() + static_cast<std::ptrdiff_t>(off + blob_len));
                off += static_cast<size_t>(blob_len);
                total_hit_bytes += static_cast<size_t>(blob_len);
            }
            if (off != resp.size()) {
                out_blobs.assign(keys.size(), {});
                record_failure(read_ch_);
                return 0;
            }
            record_success();
            {
                std::lock_guard<std::mutex> slock(state_mutex_);
                get_hits_ += hit_count;
                get_bytes_ += total_hit_bytes;
                if (hit_count < keys.size()) {
                    ++get_misses_;
                }
            }
            return hit_count;
        }

        if (attempt == 0 && reused && remaining_ms(deadline) > 0) {
            close_socket_locked(read_ch_);
            continue;
        }
        record_failure(read_ch_);
        return 0;
    }
    return 0;
}

bool L4RemoteTier::put_blob(const CacheKey& key, std::span<const uint8_t> blob) {
    if (blob.size() > kMaxFrameBodyBytes - 24u) {
        std::lock_guard<std::mutex> slock(state_mutex_);
        ++put_rejected_;
        return false;
    }
    if (!circuit_allows_request()) {
        std::lock_guard<std::mutex> slock(state_mutex_);
        ++put_rejected_;
        return false;
    }

    // Build only the 24-byte PutBlob metadata prefix; stream `blob` directly with zero copy.
    std::vector<uint8_t> put_hdr;
    put_hdr.reserve(24u);
    append_key(put_hdr, key);
    append_u64(put_hdr, static_cast<uint64_t>(blob.size()));

    std::lock_guard<std::mutex> io_lock(write_ch_.io_mutex);
    if (!circuit_allows_request()) {
        std::lock_guard<std::mutex> slock(state_mutex_);
        ++put_rejected_;
        return false;
    }

    const auto deadline = SteadyClock::now() +
                          std::chrono::milliseconds(cfg_.io_timeout_ms > 0 ? cfg_.io_timeout_ms : 1u);
    const bool reused = (write_ch_.sock_fd >= 0);

    for (int attempt = 0; attempt < 2; ++attempt) {
        if (!ensure_connected_locked(
                write_ch_, static_cast<uint32_t>(std::max(1, remaining_ms(deadline))))) {
            std::lock_guard<std::mutex> slock(state_mutex_);
            ++put_rejected_;
            return false;
        }
        uint8_t status = kStatusErr;
        std::vector<uint8_t> resp;
        if (send_frame_parts(write_ch_.sock_fd, static_cast<uint8_t>(L4OpCode::PutBlob), 0u,
                             put_hdr, blob, deadline) &&
            recv_response_frame(write_ch_.sock_fd, status, resp, deadline)) {
            record_success();
            std::lock_guard<std::mutex> slock(state_mutex_);
            if (status == kStatusOk) {
                ++put_ok_;
                put_bytes_ += blob.size();
                return true;
            }
            ++put_rejected_;
            return false;
        }

        if (attempt == 0 && reused && remaining_ms(deadline) > 0) {
            close_socket_locked(write_ch_);
            continue;
        }
        record_failure(write_ch_);
        std::lock_guard<std::mutex> slock(state_mutex_);
        ++put_rejected_;
        return false;
    }
    {
        std::lock_guard<std::mutex> slock(state_mutex_);
        ++put_rejected_;
    }
    return false;
}

void L4RemoteTier::clear() {
    {
        std::scoped_lock io_lock(read_ch_.io_mutex, write_ch_.io_mutex);
        close_socket_locked(read_ch_);
        close_socket_locked(write_ch_);
    }
    std::lock_guard<std::mutex> slock(state_mutex_);
    circuit_open_ = false;
    consecutive_failures_ = 0;
}

TierBackendStats L4RemoteTier::stats() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    TierBackendStats s{};
    s.kind = TierKind::L4RemoteLan;
    s.enabled = endpoint_valid_;
    s.probe_calls = probe_calls_;
    s.get_hits = get_hits_;
    s.get_misses = get_misses_;
    s.get_bytes = get_bytes_;
    s.put_ok = put_ok_;
    s.put_rejected = put_rejected_;
    s.put_bytes = put_bytes_;
    s.io_errors = io_errors_;
    s.circuit_open = circuit_open_ && (SteadyClock::now() < circuit_open_until_);
    return s;
}

} // namespace q4::engine::kv_tier
