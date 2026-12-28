#pragma once

#include <bit>
#include <cmath>
#include <cstdint>

namespace q4::engine {

// -----------------------------------------------------------------------------
// Portable BF16 <-> FP32 & FP8 E4M3FN helpers (IEEE 754 round-to-nearest-even)
// Shared by core/, ops/, and all model plugins without pulling model headers.
// -----------------------------------------------------------------------------
inline constexpr float bf16_bits_to_f32(uint16_t raw) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(raw) << 16);
}

inline uint16_t f32_to_bf16_bits(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float round_bf16_f32(float v) noexcept {
    return bf16_bits_to_f32(f32_to_bf16_bits(v));
}

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + std::exp(-x));
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

inline float fp8_e4m3fn_to_f32(uint8_t raw) noexcept {
    const uint32_t sign = (raw >> 7) & 1u;
    const uint32_t exp = (raw >> 3) & 0xFu;
    const uint32_t mant = raw & 0x7u;
    if (exp == 0xFu && mant == 0x7u) {
        return std::bit_cast<float>((sign << 31) | 0x7FC00000u); // NaN
    }
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp(static_cast<float>(mant), -9);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

} // namespace q4::engine
