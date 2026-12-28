#pragma once

#include "engine/core/app_backend.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <random>

namespace q4::engine {

// Per-request SplitMix64 PRNG drawing fresh uniform doubles in [0.0, 1.0) for each
// stochastic sampling step (deterministic when seed is provided, entropy-seeded otherwise).
class RequestRng {
public:
    explicit RequestRng(std::optional<int64_t> seed = std::nullopt) noexcept {
        if (seed.has_value()) {
            state_ = static_cast<uint64_t>(*seed);
        } else {
            const uint64_t seq =
                entropy_counter().fetch_add(0x9e3779b97f4a7c15ULL, std::memory_order_relaxed);
            state_ = mix64(seq);
        }
    }

    double next_uniform() noexcept {
        state_ += 0x9e3779b97f4a7c15ULL;
        const uint64_t z = mix64(state_);
        return static_cast<double>(z >> 11u) * (1.0 / 9007199254740992.0);
    }

private:
    static uint64_t mix64(uint64_t z) noexcept {
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31u);
    }

    static std::atomic<uint64_t>& entropy_counter() noexcept {
        static std::atomic<uint64_t> counter{[]() noexcept -> uint64_t {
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
            return mix64(seed + 0x9e3779b97f4a7c15ULL);
        }()};
        return counter;
    }

    uint64_t state_ = 0;
};

// Returns true if any repetition/frequency/presence penalty is non-default.
inline bool has_sampling_penalties(const GenerationRequest& req) noexcept {
    return req.repetition_penalty != 1.0 ||
           req.frequency_penalty != 0.0 ||
           req.presence_penalty != 0.0;
}

} // namespace q4::engine
