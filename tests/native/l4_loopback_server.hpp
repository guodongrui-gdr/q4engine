#pragma once

#include "engine/core/kv_tier/l4_remote_tier.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <span>
#include <string>
#include <sys/socket.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace q4::engine::kv_tier {

namespace l4_loopback_detail {

inline constexpr size_t kMaxLoopbackClientThreads = 64u;
using SteadyClock = std::chrono::steady_clock;

inline void append_u8(std::vector<uint8_t>& buf, uint8_t v) {
    buf.push_back(v);
}

inline void append_u16(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

inline void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (unsigned shift = 0; shift < 32u; shift += 8u) {
        buf.push_back(static_cast<uint8_t>((v >> shift) & 0xFFu));
    }
}

inline void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (unsigned shift = 0; shift < 64u; shift += 8u) {
        buf.push_back(static_cast<uint8_t>((v >> shift) & 0xFFu));
    }
}

inline bool read_u8(std::span<const uint8_t> src, size_t& off, uint8_t& out) noexcept {
    if (off + 1u > src.size()) return false;
    out = src[off];
    off += 1u;
    return true;
}

inline bool read_u32(std::span<const uint8_t> src, size_t& off, uint32_t& out) noexcept {
    if (off + 4u > src.size()) return false;
    uint32_t v = 0;
    for (unsigned i = 0; i < 4u; ++i) {
        v |= static_cast<uint32_t>(src[off + i]) << (i * 8u);
    }
    off += 4u;
    out = v;
    return true;
}

inline bool read_u64(std::span<const uint8_t> src, size_t& off, uint64_t& out) noexcept {
    if (off + 8u > src.size()) return false;
    uint64_t v = 0;
    for (unsigned i = 0; i < 8u; ++i) {
        v |= static_cast<uint64_t>(src[off + i]) << (i * 8u);
    }
    off += 8u;
    out = v;
    return true;
}

inline bool read_key(std::span<const uint8_t> src, size_t& off, CacheKey& out) noexcept {
    return read_u64(src, off, out.hi) && read_u64(src, off, out.lo);
}

inline bool set_nonblocking(int fd) noexcept {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

inline void set_tcp_nodelay(int fd) noexcept {
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

inline int remaining_ms(SteadyClock::time_point deadline) noexcept {
    const auto now = SteadyClock::now();
    if (now >= deadline) return 0;
    const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    if (rem <= 0) return 1;
    if (rem > std::numeric_limits<int>::max()) return std::numeric_limits<int>::max();
    return static_cast<int>(rem);
}

inline bool write_exact_deadline(int fd,
                                 const uint8_t* data,
                                 size_t len,
                                 SteadyClock::time_point deadline,
                                 const std::atomic<bool>& stop_flag) noexcept {
    size_t sent = 0;
    while (sent < len) {
        if (stop_flag.load(std::memory_order_acquire)) {
            return false;
        }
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
            const int wait_ms = std::min(rem, 20);
            struct pollfd pfd {};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            const int pr = ::poll(&pfd, 1, wait_ms);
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

inline bool read_exact_deadline(int fd,
                                uint8_t* data,
                                size_t len,
                                SteadyClock::time_point deadline,
                                const std::atomic<bool>& stop_flag) noexcept {
    size_t got = 0;
    while (got < len) {
        if (stop_flag.load(std::memory_order_acquire)) {
            return false;
        }
        const ssize_t n = ::recv(fd, data + got, len - got, 0);
        if (n > 0) {
            got += static_cast<size_t>(n);
            continue;
        }
        if (n == 0) {
            return false;
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            const int rem = remaining_ms(deadline);
            if (rem <= 0) return false;
            const int wait_ms = std::min(rem, 20);
            struct pollfd pfd {};
            pfd.fd = fd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, wait_ms);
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

inline bool read_first_header_idle(int fd,
                                   uint8_t* header_buf,
                                   const std::atomic<bool>& stop_flag) noexcept {
    while (!stop_flag.load(std::memory_order_acquire)) {
        const ssize_t n = ::recv(fd, header_buf, kL4FrameHeaderBytes, 0);
        if (n > 0) {
            const size_t got = static_cast<size_t>(n);
            if (got == kL4FrameHeaderBytes) {
                return true;
            }
            const auto deadline = SteadyClock::now() + std::chrono::milliseconds(5000);
            return read_exact_deadline(fd, header_buf + got, kL4FrameHeaderBytes - got,
                                       deadline, stop_flag);
        }
        if (n == 0) {
            return false;
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            struct pollfd pfd {};
            pfd.fd = fd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, 20);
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
    return false;
}

inline bool send_frame(int fd,
                       uint8_t field4,
                       uint8_t field5,
                       std::span<const uint8_t> body,
                       SteadyClock::time_point deadline,
                       const std::atomic<bool>& stop_flag) {
    std::vector<uint8_t> hdr;
    hdr.reserve(kL4FrameHeaderBytes);
    append_u32(hdr, kL4WireMagic);
    append_u8(hdr, field4);
    append_u8(hdr, field5);
    append_u16(hdr, 0u);
    append_u64(hdr, static_cast<uint64_t>(body.size()));

    if (!write_exact_deadline(fd, hdr.data(), hdr.size(), deadline, stop_flag)) {
        return false;
    }
    if (!body.empty() &&
        !write_exact_deadline(fd, body.data(), body.size(), deadline, stop_flag)) {
        return false;
    }
    return true;
}

} // namespace l4_loopback_detail

// Test-only in-process TCP loopback L4 server backed by an IKvTierBackend
// (e.g., L2HostTier). Kept out of production libraries and used only by unit tests.
class L4LoopbackServer {
public:
    explicit L4LoopbackServer(std::shared_ptr<IKvTierBackend> backing_store)
        : store_(std::move(backing_store)) {}

    ~L4LoopbackServer() {
        stop();
    }

    L4LoopbackServer(const L4LoopbackServer&) = delete;
    L4LoopbackServer& operator=(const L4LoopbackServer&) = delete;

    bool start(std::string* error = nullptr) {
        using namespace l4_loopback_detail;
        if (listen_fd_ >= 0) {
            return true;
        }
        if (!store_) {
            if (error != nullptr) *error = "L4LoopbackServer requires a non-null backing store";
            return false;
        }

        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            if (error != nullptr) *error = "socket() failed";
            return false;
        }

        int reuse = 1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        if (!set_nonblocking(fd)) {
            ::close(fd);
            if (error != nullptr) *error = "fcntl(O_NONBLOCK) failed";
            return false;
        }

        struct sockaddr_in addr {};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;

        if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            if (error != nullptr) *error = "bind(127.0.0.1:0) failed";
            return false;
        }

        socklen_t addr_len = sizeof(addr);
        if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&addr), &addr_len) != 0) {
            ::close(fd);
            if (error != nullptr) *error = "getsockname() failed";
            return false;
        }

        if (::listen(fd, 64) != 0) {
            ::close(fd);
            if (error != nullptr) *error = "listen() failed";
            return false;
        }

        listen_fd_ = fd;
        port_ = ntohs(addr.sin_port);
        stop_.store(false, std::memory_order_release);
        try {
            accept_thread_ = std::thread(&L4LoopbackServer::accept_loop, this);
        } catch (...) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            port_ = 0;
            if (error != nullptr) *error = "failed to spawn accept thread";
            return false;
        }
        return true;
    }

    void stop() {
        stop_.store(true, std::memory_order_release);
        if (listen_fd_ >= 0) {
            (void)::shutdown(listen_fd_, SHUT_RDWR);
        }
        if (accept_thread_.joinable()) {
            accept_thread_.join();
        }
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        port_ = 0;
    }

    uint16_t port() const noexcept { return port_; }
    std::string endpoint() const { return "127.0.0.1:" + std::to_string(port_); }

    void set_artificial_delay_ms(uint32_t delay_ms) noexcept {
        artificial_delay_ms_.store(delay_ms, std::memory_order_release);
    }

    void set_put_artificial_delay_ms(uint32_t delay_ms) noexcept {
        put_artificial_delay_ms_.store(delay_ms, std::memory_order_release);
    }

private:
    void accept_loop() {
        using namespace l4_loopback_detail;
        struct ClientWorker {
            std::shared_ptr<std::atomic<bool>> done;
            std::thread thread;

            ClientWorker() = default;
            ClientWorker(std::shared_ptr<std::atomic<bool>> d, std::thread t)
                : done(std::move(d)), thread(std::move(t)) {}
            ~ClientWorker() noexcept {
                if (thread.joinable()) {
                    thread.join();
                }
            }
            ClientWorker(const ClientWorker&) = delete;
            ClientWorker& operator=(const ClientWorker&) = delete;
            ClientWorker(ClientWorker&&) noexcept = default;
            ClientWorker& operator=(ClientWorker&& other) noexcept {
                if (this != &other) {
                    if (thread.joinable()) {
                        thread.join();
                    }
                    done = std::move(other.done);
                    thread = std::move(other.thread);
                }
                return *this;
            }
        };
        struct WorkerPoolGuard {
            std::vector<ClientWorker> workers;
            ~WorkerPoolGuard() noexcept {
                for (auto& w : workers) {
                    if (w.thread.joinable()) {
                        w.thread.join();
                    }
                }
            }
        } pool;
        pool.workers.reserve(kMaxLoopbackClientThreads);

        auto reap_finished = [&pool]() {
            auto it = pool.workers.begin();
            while (it != pool.workers.end()) {
                if (it->done->load(std::memory_order_acquire)) {
                    if (it->thread.joinable()) {
                        it->thread.join();
                    }
                    it = pool.workers.erase(it);
                } else {
                    ++it;
                }
            }
        };

        while (!stop_.load(std::memory_order_acquire)) {
            reap_finished();

            struct pollfd pfd {};
            pfd.fd = listen_fd_;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, 20);
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (pr == 0) {
                continue;
            }
            if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
                break;
            }
            if ((pfd.revents & POLLIN) == 0) {
                continue;
            }

            while (!stop_.load(std::memory_order_acquire)) {
                struct sockaddr_in client_addr {};
                socklen_t client_len = sizeof(client_addr);
                int client_fd = ::accept(listen_fd_,
                                         reinterpret_cast<struct sockaddr*>(&client_addr),
                                         &client_len);
                if (client_fd < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (!set_nonblocking(client_fd)) {
                    ::close(client_fd);
                    continue;
                }
                set_tcp_nodelay(client_fd);

                reap_finished();
                if (pool.workers.size() >= kMaxLoopbackClientThreads) {
                    ::close(client_fd);
                    continue;
                }

                try {
                    auto done = std::make_shared<std::atomic<bool>>(false);
                    if (pool.workers.capacity() <= pool.workers.size()) {
                        pool.workers.reserve(pool.workers.size() + 1u);
                    }
                    ClientWorker worker(
                        done,
                        std::thread([this, client_fd, done]() {
                            handle_client(client_fd);
                            done->store(true, std::memory_order_release);
                        }));
                    pool.workers.push_back(std::move(worker));
                } catch (const std::system_error&) {
                    ::close(client_fd);
                } catch (const std::bad_alloc&) {
                    ::close(client_fd);
                }
            }
        }
    }

    void handle_client(int client_fd) {
        using namespace l4_loopback_detail;
        while (!stop_.load(std::memory_order_acquire)) {
            std::array<uint8_t, kL4FrameHeaderBytes> hdr{};
            if (!read_first_header_idle(client_fd, hdr.data(), stop_)) {
                break;
            }

            size_t off = 0;
            uint32_t magic = 0;
            uint8_t opcode = 0;
            uint8_t flags = 0;
            uint8_t r0 = 0;
            uint8_t r1 = 0;
            uint64_t body_len = 0;
            if (!read_u32(hdr, off, magic) ||
                !read_u8(hdr, off, opcode) ||
                !read_u8(hdr, off, flags) ||
                !read_u8(hdr, off, r0) ||
                !read_u8(hdr, off, r1) ||
                !read_u64(hdr, off, body_len)) {
                break;
            }
            (void)flags;
            (void)r0;
            (void)r1;

            if (magic != kL4WireMagic || body_len > kL4MaxFrameBodyBytes) {
                break;
            }

            const auto io_deadline = SteadyClock::now() + std::chrono::milliseconds(5000);
            std::vector<uint8_t> body(static_cast<size_t>(body_len));
            if (body_len > 0 &&
                !read_exact_deadline(client_fd, body.data(), body.size(), io_deadline, stop_)) {
                break;
            }

            uint32_t delay_ms = artificial_delay_ms_.load(std::memory_order_acquire);
            if (static_cast<L4OpCode>(opcode) == L4OpCode::PutBlob) {
                delay_ms += put_artificial_delay_ms_.load(std::memory_order_acquire);
            }
            if (delay_ms > 0) {
                const auto delay_until = SteadyClock::now() + std::chrono::milliseconds(delay_ms);
                while (!stop_.load(std::memory_order_acquire) && SteadyClock::now() < delay_until) {
                    const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                                         delay_until - SteadyClock::now())
                                         .count();
                    if (rem <= 0) break;
                    std::this_thread::sleep_for(
                        std::chrono::milliseconds(std::min<long long>(rem, 5)));
                }
                if (stop_.load(std::memory_order_acquire)) {
                    break;
                }
            }

            const auto resp_deadline = SteadyClock::now() + std::chrono::milliseconds(5000);
            uint8_t resp_status = kL4StatusErr;
            std::vector<uint8_t> resp_body;

            size_t boff = 0;
            switch (static_cast<L4OpCode>(opcode)) {
                case L4OpCode::ProbePrefix: {
                    uint32_t num_keys = 0;
                    uint8_t has_tail = 0;
                    if (read_u32(body, boff, num_keys) &&
                        read_u8(body, boff, has_tail) &&
                        num_keys <= kL4MaxBatchKeys) {
                        const size_t expected_rem =
                            static_cast<size_t>(num_keys) * 16u + (has_tail != 0u ? 16u : 0u);
                        if (body.size() - boff == expected_rem) {
                            std::vector<CacheKey> keys(num_keys);
                            bool ok = true;
                            for (uint32_t i = 0; i < num_keys; ++i) {
                                if (!read_key(body, boff, keys[i])) {
                                    ok = false;
                                    break;
                                }
                            }
                            CacheKey tail_key{};
                            if (ok && has_tail != 0u) {
                                ok = read_key(body, boff, tail_key);
                            }
                            if (ok) {
                                const ProbePrefixResult pr = store_->probe_prefix(
                                    keys, 0u, has_tail != 0u ? &tail_key : nullptr);
                                resp_body.reserve(13u);
                                append_u32(resp_body, static_cast<uint32_t>(pr.matched_full_pages));
                                append_u8(resp_body, pr.tail_state_present ? 1u : 0u);
                                append_u64(resp_body, static_cast<uint64_t>(pr.tail_state_bytes));
                                resp_status = kL4StatusOk;
                            }
                        }
                    }
                    break;
                }
                case L4OpCode::GetBlob: {
                    CacheKey key{};
                    if (read_key(body, boff, key) && boff == body.size()) {
                        if (store_->get_blob(key, resp_body)) {
                            if (resp_body.size() <= kL4MaxFrameBodyBytes) {
                                resp_status = kL4StatusOk;
                            } else {
                                resp_body.clear();
                                resp_status = kL4StatusErr;
                            }
                        } else {
                            resp_body.clear();
                            resp_status = kL4StatusMiss;
                        }
                    }
                    break;
                }
                case L4OpCode::PutBlob: {
                    CacheKey key{};
                    uint64_t blob_len = 0;
                    if (read_key(body, boff, key) &&
                        read_u64(body, boff, blob_len) &&
                        blob_len <= body.size() - boff &&
                        boff + blob_len == body.size()) {
                        const std::span<const uint8_t> slice(body.data() + boff,
                                                             static_cast<size_t>(blob_len));
                        resp_status = store_->put_blob(key, slice) ? kL4StatusOk : kL4StatusErr;
                    }
                    break;
                }
                case L4OpCode::GetBatch: {
                    uint32_t count = 0;
                    if (read_u32(body, boff, count) &&
                        count <= kL4MaxBatchKeys &&
                        body.size() - boff == static_cast<size_t>(count) * 16u) {
                        std::vector<CacheKey> keys(count);
                        bool ok = true;
                        for (uint32_t i = 0; i < count; ++i) {
                            if (!read_key(body, boff, keys[i])) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            std::vector<IKvTierBackend::SharedBlob> blobs;
                            const size_t hits = store_->get_blobs_batch_shared(keys, blobs);
                            if (hits > keys.size() || hits > blobs.size()) break;
                            size_t capped_hits = 0;
                            size_t total_resp = 4u;
                            for (size_t i = 0; i < hits; ++i) {
                                if (!blobs[i]) break;
                                const size_t entry_bytes = 8u + blobs[i]->size();
                                if (entry_bytes > kL4MaxFrameBodyBytes - total_resp) {
                                    break;
                                }
                                total_resp += entry_bytes;
                                ++capped_hits;
                            }
                            resp_body.reserve(total_resp);
                            append_u32(resp_body, static_cast<uint32_t>(capped_hits));
                            for (size_t i = 0; i < capped_hits; ++i) {
                                append_u64(resp_body, static_cast<uint64_t>(blobs[i]->size()));
                                resp_body.insert(resp_body.end(), blobs[i]->begin(), blobs[i]->end());
                            }
                            resp_status = kL4StatusOk;
                        }
                    }
                    break;
                }
                default:
                    resp_status = kL4StatusErr;
                    break;
            }

            if (!send_frame(client_fd, resp_status, 0u, resp_body, resp_deadline, stop_)) {
                break;
            }
        }

        ::close(client_fd);
    }

    std::shared_ptr<IKvTierBackend> store_;
    int listen_fd_ = -1;
    uint16_t port_ = 0;
    std::atomic<bool> stop_{false};
    std::atomic<uint32_t> artificial_delay_ms_{0};
    std::atomic<uint32_t> put_artificial_delay_ms_{0};
    std::thread accept_thread_;
};

} // namespace q4::engine::kv_tier
