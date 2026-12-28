// CPU-only unit tests for q4::engine SM120 NVFP4 primitives, swizzle layout,
// quantization/dequantization reference math, LM Head epilogue, and dispatch planners.
// Compiles with Q4_CUDA=OFF and runs with CUDA_VISIBLE_DEVICES=''.

#include "engine/ops/nvfp4_gemm.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace q4::engine;

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n";       \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                                 \
    do {                                                                                       \
        const double _a = static_cast<double>(a);                                              \
        const double _b = static_cast<double>(b);                                              \
        if (std::isnan(_a) || std::isnan(_b) || std::abs(_a - _b) > (tol)) {                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #a " (" << _a        \
                      << ") vs " #b " (" << _b << "), tol=" << (tol) << "\n";                  \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na == 0.0 && nb == 0.0) {
        return 1.0;
    }
    if (na == 0.0 || nb == 0.0) {
        return 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_fp4_e2m1_conversions() {
    // 1. All 16 codes exact values and sign bits.
    constexpr float kExpected[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    for (uint8_t code = 0u; code < 16u; ++code) {
        const float decoded = fp4_e2m1_nibble_to_f32(code);
        EXPECT_TRUE(decoded == kExpected[code]);
        EXPECT_TRUE(std::signbit(decoded) == ((code & 8u) != 0u));
        // Upper nibble bits must be masked off.
        EXPECT_TRUE(std::bit_cast<uint32_t>(fp4_e2m1_nibble_to_f32(
                        static_cast<uint8_t>(code | 0xF0u))) ==
                    std::bit_cast<uint32_t>(decoded));
        // Exact round-trip through encoder.
        EXPECT_TRUE(f32_to_fp4_e2m1_nibble(decoded) == code);
    }

    // 2. Signed zero.
    EXPECT_TRUE(f32_to_fp4_e2m1_nibble(0.0f) == 0u);
    EXPECT_TRUE(f32_to_fp4_e2m1_nibble(-0.0f) == 8u);

    // 3. Exact RTNE tie-to-even midpoints (positive and negative).
    struct MidpointCase {
        float val;
        uint8_t expected_mag;
        uint8_t below_mag;
        uint8_t above_mag;
    };
    constexpr MidpointCase kMidpoints[7] = {
        {0.25f, 0u, 0u, 1u}, // halfway 0.0 (even) / 0.5 (odd) -> 0.0
        {0.75f, 2u, 1u, 2u}, // halfway 0.5 (odd) / 1.0 (even) -> 1.0
        {1.25f, 2u, 2u, 3u}, // halfway 1.0 (even) / 1.5 (odd) -> 1.0
        {1.75f, 4u, 3u, 4u}, // halfway 1.5 (odd) / 2.0 (even) -> 2.0
        {2.50f, 4u, 4u, 5u}, // halfway 2.0 (even) / 3.0 (odd) -> 2.0
        {3.50f, 6u, 5u, 6u}, // halfway 3.0 (odd) / 4.0 (even) -> 4.0
        {5.00f, 6u, 6u, 7u}, // halfway 4.0 (even) / 6.0 (odd) -> 4.0
    };
    for (const auto& tc : kMidpoints) {
        const float below = std::nextafter(tc.val, 0.0f);
        const float above = std::nextafter(tc.val, 10.0f);
        EXPECT_TRUE(f32_to_fp4_e2m1_nibble(tc.val) == tc.expected_mag);
        EXPECT_TRUE(f32_to_fp4_e2m1_nibble(below) == tc.below_mag);
        EXPECT_TRUE(f32_to_fp4_e2m1_nibble(above) == tc.above_mag);

        EXPECT_TRUE(f32_to_fp4_e2m1_nibble(-tc.val) == static_cast<uint8_t>(8u | tc.expected_mag));
        EXPECT_TRUE(f32_to_fp4_e2m1_nibble(-below) == static_cast<uint8_t>(8u | tc.below_mag));
        EXPECT_TRUE(f32_to_fp4_e2m1_nibble(-above) == static_cast<uint8_t>(8u | tc.above_mag));
    }

    // 4. Saturation (>6, <-6, +/-Inf).
    for (float v : {6.0f, 6.0001f, 6.5f, 100.0f, 1e30f, std::numeric_limits<float>::infinity()}) {
        EXPECT_TRUE(f32_to_fp4_e2m1_nibble(v) == 7u);
        EXPECT_TRUE(f32_to_fp4_e2m1_nibble(-v) == 15u);
    }

    // 5. NaN -> 7u (positive MAXNORM).
    EXPECT_TRUE(f32_to_fp4_e2m1_nibble(std::numeric_limits<float>::quiet_NaN()) == 7u);
    EXPECT_TRUE(f32_to_fp4_e2m1_nibble(-std::numeric_limits<float>::quiet_NaN()) == 7u);
    EXPECT_TRUE(f32_to_fp4_e2m1_nibble(std::numeric_limits<float>::signaling_NaN()) == 7u);

    // 6. Packing helper.
    for (uint8_t lo = 0u; lo < 16u; ++lo) {
        for (uint8_t hi = 0u; hi < 16u; ++hi) {
            const uint8_t packed = pack_fp4x2(static_cast<uint8_t>(lo | 0xA0u),
                                              static_cast<uint8_t>(hi | 0x50u));
            EXPECT_TRUE((packed & 0xFu) == lo);
            EXPECT_TRUE(((packed >> 4) & 0xFu) == hi);
        }
    }
    std::cout << "[PASS] test_fp4_e2m1_conversions\n";
}

void test_fp8_e4m3fn_conversions() {
    // 1. Round-trip all 254 finite E4M3FN encodings (0x7F and 0xFF are NaN).
    int finite_count = 0;
    for (int raw_i = 0; raw_i < 256; ++raw_i) {
        const uint8_t raw = static_cast<uint8_t>(raw_i);
        const float val = fp8_e4m3fn_to_f32(raw);
        if (raw == 0x7Fu || raw == 0xFFu) {
            EXPECT_TRUE(std::isnan(val));
            continue;
        }
        ++finite_count;
        const uint8_t enc = f32_to_fp8_e4m3fn_bits(val);
        EXPECT_TRUE(enc == raw);
    }
    EXPECT_TRUE(finite_count == 254);

    // 2. Signed zeros.
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(0.0f) == 0x00u);
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(-0.0f) == 0x80u);

    // 3. Subnormal promotion boundary and subnormal RTNE ties.
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::ldexp(7.5f, -9)) == 0x08u);  // promotes to 2^-6
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(-std::ldexp(7.5f, -9)) == 0x88u);
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::ldexp(7.0f, -9)) == 0x07u);
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::ldexp(6.5f, -9)) == 0x06u);  // tie to even (6)
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::ldexp(5.5f, -9)) == 0x06u);  // tie to even (6)
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::ldexp(4.5f, -9)) == 0x04u);  // tie to even (4)
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::ldexp(3.5f, -9)) == 0x04u);  // tie to even (4)
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::ldexp(2.5f, -9)) == 0x02u);  // tie to even (2)
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::ldexp(1.5f, -9)) == 0x02u);  // tie to even (2)
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::ldexp(0.5f, -9)) == 0x00u);  // tie to even (0)
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::nextafter(std::ldexp(0.5f, -9), 1.0f)) == 0x01u);
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::ldexp(1.0f, -11)) == 0x00u);
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(-std::ldexp(1.0f, -11)) == 0x80u);
    // Just below promotion midpoint stays subnormal 0x07.
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::nextafter(std::ldexp(7.5f, -9), 0.0f)) == 0x07u);

    // 4. Normal RTNE ties.
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(1.0625f) == 0x38u);  // halfway 1.0 (0x38) / 1.125 (0x39) -> even
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(1.1875f) == 0x3Au);  // halfway 1.125 (0x39) / 1.25 (0x3A) -> even
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(1.9375f) == 0x40u);  // halfway 1.875 (0x3F) / 2.0 (0x40) -> carry
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(432.0f) == 0x7Eu);   // halfway 416 (0x7D) / 448 (0x7E) -> 0x7E
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(-432.0f) == 0xFEu);

    // 5. Saturation (>= 448 -> 0x7E, <= -448 -> 0xFE) and +/-Inf.
    for (float v : {448.0f, 448.1f, 464.0f, 480.0f, 1000.0f, 1e30f,
                    std::numeric_limits<float>::infinity()}) {
        EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(v) == 0x7Eu);
        EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(-v) == 0xFEu);
    }

    // 6. NaN -> 0x7F.
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::numeric_limits<float>::quiet_NaN()) == 0x7Fu);
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(-std::numeric_limits<float>::quiet_NaN()) == 0x7Fu);
    EXPECT_TRUE(f32_to_fp8_e4m3fn_bits(std::numeric_limits<float>::signaling_NaN()) == 0x7Fu);

    std::cout << "[PASS] test_fp8_e4m3fn_conversions\n";
}

void verify_swizzle_shape(size_t rows, size_t k, bool check_full_cpu_swizzle) {
    EXPECT_TRUE((k % static_cast<size_t>(kNvfp4BlockSize)) == 0u);
    const size_t k_blocks = k / static_cast<size_t>(kNvfp4BlockSize);
    const size_t rows_pad = nvfp4_swizzled_sf_rows(rows);
    const size_t k_blocks_pad = nvfp4_swizzled_sf_k_blocks(k);
    const size_t total = nvfp4_swizzled_sf_size(rows, k);

    EXPECT_TRUE((rows_pad % static_cast<size_t>(kNvfp4SfTileM)) == 0u);
    EXPECT_TRUE(rows_pad >= rows && rows_pad < rows + static_cast<size_t>(kNvfp4SfTileM));
    EXPECT_TRUE((k_blocks_pad % static_cast<size_t>(kNvfp4SfTileK)) == 0u);
    EXPECT_TRUE(k_blocks_pad >= k_blocks && k_blocks_pad < k_blocks + static_cast<size_t>(kNvfp4SfTileK));
    EXPECT_TRUE(total == rows_pad * k_blocks_pad);

    // Bijection over full padded domain [rows_pad, k_blocks_pad]: zero collisions, exact coverage.
    std::vector<uint8_t> seen(total, 0u);
    const size_t k_tiles = k_blocks_pad / 4u;
    for (size_t r = 0; r < rows_pad; ++r) {
        for (size_t c = 0; c < k_blocks_pad; ++c) {
            const size_t off = nvfp4_swizzled_sf_offset(r, c, k_blocks_pad);
            // Cross-check formula directly against Blackwell 128x4 spec.
            const size_t tile_m = r / 128u;
            const size_t tile_k = c / 4u;
            const size_t expected =
                ((tile_m * k_tiles + tile_k) * 32u + (r % 32u)) * 16u +
                ((r % 128u) / 32u) * 4u + (c % 4u);
            EXPECT_TRUE(off == expected);
            EXPECT_TRUE(off < total);
            if (off < total) {
                EXPECT_TRUE(seen[off] == 0u);
                seen[off] = 1u;
            }
        }
    }
    const size_t covered = static_cast<size_t>(std::count(seen.begin(), seen.end(), uint8_t{1}));
    EXPECT_TRUE(covered == total);

    // Verify nvfp4_swizzle_scales_ref_cpu writes valid cells accurately and zeros padding.
    if (check_full_cpu_swizzle) {
        std::vector<uint8_t> linear(rows * k_blocks);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < k_blocks; ++c) {
                linear[r * k_blocks + c] = static_cast<uint8_t>(((r * 131u) + (c * 17u) + 1u) & 0xFFu);
            }
        }
        std::vector<uint8_t> swizzled(total, 0xAAu);
        nvfp4_swizzle_scales_ref_cpu(linear.data(), swizzled.data(), rows, k);

        for (size_t r = 0; r < rows_pad; ++r) {
            for (size_t c = 0; c < k_blocks_pad; ++c) {
                const size_t off = nvfp4_swizzled_sf_offset(r, c, k_blocks_pad);
                if (r < rows && c < k_blocks) {
                    EXPECT_TRUE(swizzled[off] == linear[r * k_blocks + c]);
                } else {
                    EXPECT_TRUE(swizzled[off] == 0u);
                }
            }
        }
    }
}

void test_nvfp4_swizzle_bijection() {
    verify_swizzle_shape(128, 64, true);
    verify_swizzle_shape(256, 6656, true);
    verify_swizzle_shape(8704, 6656, true);
    verify_swizzle_shape(39936, 6656, true);

    // Special check for 202048 % 128 == 64 -> padded rows = 202112.
    EXPECT_TRUE((202048u % 128u) == 64u);
    EXPECT_TRUE(nvfp4_swizzled_sf_rows(202048u) == 202112u);
    verify_swizzle_shape(202048, 6656, false);

    // Quick CPU swizzle spot-check for [202048, 6656] covering boundary rows & padding.
    {
        constexpr size_t kRows = 202048u;
        constexpr size_t kCols = 6656u;
        constexpr size_t kBlocks = kCols / 16u;
        const size_t total = nvfp4_swizzled_sf_size(kRows, kCols);
        std::vector<uint8_t> linear(kRows * kBlocks);
        for (size_t r = 0; r < kRows; ++r) {
            linear[r * kBlocks + 0] = static_cast<uint8_t>((r + 1u) & 0xFFu);
            linear[r * kBlocks + (kBlocks - 1u)] = static_cast<uint8_t>((r * 3u + 7u) & 0xFFu);
        }
        std::vector<uint8_t> swizzled(total, 0xCCu);
        nvfp4_swizzle_scales_ref_cpu(linear.data(), swizzled.data(), kRows, kCols);
        const size_t k_blocks_pad = nvfp4_swizzled_sf_k_blocks(kCols);
        for (size_t r : {size_t{0}, size_t{31}, size_t{32}, size_t{127}, size_t{128},
                         size_t{202047}, size_t{202048}, size_t{202111}}) {
            for (size_t c : {size_t{0}, size_t{3}, size_t{4}, kBlocks - 1u}) {
                const size_t off = nvfp4_swizzled_sf_offset(r, c, k_blocks_pad);
                const uint8_t expected = (r < kRows) ? linear[r * kBlocks + c] : uint8_t{0};
                EXPECT_TRUE(swizzled[off] == expected);
            }
        }
    }

    // Non-aligned M and K (k_blocks not multiple of 4).
    for (size_t m : {size_t{1}, size_t{7}, size_t{17}, size_t{129}}) {
        for (size_t k : {size_t{16}, size_t{48}, size_t{64}, size_t{80}, size_t{128}}) {
            verify_swizzle_shape(m, k, true);
        }
    }
    std::cout << "[PASS] test_nvfp4_swizzle_bijection\n";
}

void test_nvfp4_quantize_dequant_cpu() {
    // 1. All-zero vector handling (zero blocks stay 0, zero global_scale_2 doesn't NaN/Inf).
    {
        constexpr size_t kLen = 128;
        std::vector<float> zeros(kLen, 0.0f);
        std::vector<uint8_t> packed(kLen / 2, 0xFFu);
        std::vector<uint8_t> scales(kLen / 16, 0xFFu);
        std::vector<float> deq(kLen, 1.0f);

        nvfp4_quantize_row_ref_cpu(zeros.data(), kLen, 0.0f, packed.data(), scales.data());
        for (uint8_t b : packed) EXPECT_TRUE(b == 0u);
        for (uint8_t s : scales) EXPECT_TRUE(s == 0u);

        nvfp4_dequant_row_ref_cpu(packed.data(), scales.data(), 0.0f, kLen, deq.data());
        for (float v : deq) EXPECT_TRUE(v == 0.0f);
    }

    // 2. Mixed zero blocks and non-zero blocks.
    {
        constexpr size_t kLen = 64;
        std::vector<float> x(kLen, 0.0f);
        // Block 1 (16..31) exact E2M1 values, scale_2 = 1.0.
        constexpr float kVals[16] = {
             0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
        };
        std::copy_n(kVals, 16, x.data() + 16);
        std::vector<uint8_t> packed(kLen / 2, 0u);
        std::vector<uint8_t> scales(kLen / 16, 0u);
        std::vector<float> deq(kLen, 0.0f);

        nvfp4_quantize_row_ref_cpu(x.data(), kLen, 1.0f, packed.data(), scales.data());
        EXPECT_TRUE(scales[0] == 0u && scales[2] == 0u && scales[3] == 0u);
        EXPECT_TRUE(fp8_e4m3fn_to_f32(scales[1]) == 1.0f);

        nvfp4_dequant_row_ref_cpu(packed.data(), scales.data(), 1.0f, kLen, deq.data());
        for (size_t i = 0; i < kLen; ++i) {
            EXPECT_NEAR(deq[i], x[i], 0.0);
        }
    }

    // 3. Random normal vectors across K = 64, 256, 6656.
    std::mt19937 rng(202604);
    std::normal_distribution<float> dist(0.0f, 1.5f);
    for (size_t k : {size_t{64}, size_t{256}, size_t{6656}}) {
        std::vector<float> x(k);
        float amax = 0.0f;
        for (float& v : x) {
            v = dist(rng);
            amax = std::max(amax, std::fabs(v));
        }
        const float g2 = amax / kNvfp4GlobalScaleNum;
        std::vector<uint8_t> packed(k / 2, 0u);
        std::vector<uint8_t> scales(k / 16, 0u);
        std::vector<float> deq(k, 0.0f);

        nvfp4_quantize_row_ref_cpu(x.data(), k, g2, packed.data(), scales.data());
        nvfp4_dequant_row_ref_cpu(packed.data(), scales.data(), g2, k, deq.data());

        for (float v : deq) {
            EXPECT_TRUE(std::isfinite(v));
        }
        const double cos_sim = cosine_similarity(x, deq);
        EXPECT_TRUE(cos_sim > 0.99);
    }

    // 4. Extremely tiny global_scale_2 (sub-threshold) stays finite.
    {
        constexpr size_t kLen = 32;
        std::vector<float> x(kLen, 1e-10f);
        std::vector<uint8_t> packed(kLen / 2, 0u);
        std::vector<uint8_t> scales(kLen / 16, 0u);
        std::vector<float> deq(kLen, 0.0f);
        nvfp4_quantize_row_ref_cpu(x.data(), kLen, 1e-35f, packed.data(), scales.data());
        nvfp4_dequant_row_ref_cpu(packed.data(), scales.data(), 1e-35f, kLen, deq.data());
        for (float v : deq) {
            EXPECT_TRUE(std::isfinite(v));
        }
    }
    std::cout << "[PASS] test_nvfp4_quantize_dequant_cpu\n";
}

void test_nvfp4_lm_head_epilogue() {
    constexpr float kMult = 0.19611613513818404f;
    constexpr float kCap = 20.0f;

    const Nvfp4LmHeadEpilogue ep{.output_multiplier = kMult, .logit_softcap = kCap};
    EXPECT_NEAR(nvfp4_apply_lm_head_epilogue(0.0f, ep), 0.0f, 0.0);

    float prev = -1e9f;
    for (float raw : {-10000.0f, -200.0f, -50.0f, -10.0f, -1.0f, 0.0f,
                      1.0f, 10.0f, 50.0f, 200.0f, 10000.0f}) {
        const float got = nvfp4_apply_lm_head_epilogue(raw, ep);
        const float expected = kCap * std::tanh((raw * kMult) / kCap);
        EXPECT_NEAR(got, expected, 1e-6);
        EXPECT_TRUE(std::fabs(got) <= kCap + 1e-6f);
        EXPECT_TRUE(got >= prev);
        // Odd symmetry.
        EXPECT_NEAR(nvfp4_apply_lm_head_epilogue(-raw, ep), -got, 1e-6);
        prev = got;
    }
    EXPECT_NEAR(nvfp4_apply_lm_head_epilogue(10000.0f, ep), kCap, 1e-6);
    EXPECT_NEAR(nvfp4_apply_lm_head_epilogue(-10000.0f, ep), -kCap, 1e-6);

    // Disabled softcap (0 and negative).
    for (float disabled_cap : {0.0f, -5.0f}) {
        const Nvfp4LmHeadEpilogue ep_off{.output_multiplier = kMult, .logit_softcap = disabled_cap};
        for (float raw : {-1000.0f, -12.5f, 0.0f, 12.5f, 1000.0f}) {
            EXPECT_NEAR(nvfp4_apply_lm_head_epilogue(raw, ep_off), raw * kMult, 1e-6);
        }
    }
    std::cout << "[PASS] test_nvfp4_lm_head_epilogue\n";
}

void test_nvfp4_planner_and_workspace() {
    // 1. Invalid inputs produce all-false plan.
    for (const auto& bad : {
             plan_nvfp4_gemm(0, 256, 6656, true),
             plan_nvfp4_gemm(-1, 256, 6656, true),
             plan_nvfp4_gemm(16, 0, 6656, true),
             plan_nvfp4_gemm(16, 256, 0, true),
             plan_nvfp4_gemm(16, 256, 6650, true), // K not multiple of 16
         }) {
        EXPECT_TRUE(!bad.use_w4a4 && !bad.use_w4a16_gemv && !bad.use_w4a16_tc);
    }

    // 2. Auto dispatch with swizzled scales and aligned N%16==0, K%64==0.
    for (int m : {1, 2, 4, 8}) {
        const auto p = plan_nvfp4_gemm(m, 8704, 6656, true, Nvfp4GemmMode::Auto);
        EXPECT_TRUE(!p.use_w4a4 && p.use_w4a16_gemv && !p.use_w4a16_tc);
        EXPECT_TRUE(p.m == m && p.n == 8704 && p.k == 6656);
    }
    for (int m : {9, 12, 15}) {
        const auto p = plan_nvfp4_gemm(m, 8704, 6656, true, Nvfp4GemmMode::Auto);
        EXPECT_TRUE(!p.use_w4a4 && !p.use_w4a16_gemv && p.use_w4a16_tc);
    }
    for (int m : {16, 32, 64, 128, 512}) {
        const auto p = plan_nvfp4_gemm(m, 8704, 6656, true, Nvfp4GemmMode::Auto);
        EXPECT_TRUE(p.use_w4a4 && !p.use_w4a16_gemv && !p.use_w4a16_tc);
    }

    // 3. Ineligible W4A4 falls back cleanly.
    {
        const auto no_sw = plan_nvfp4_gemm(64, 8704, 6656, false, Nvfp4GemmMode::Auto);
        EXPECT_TRUE(!no_sw.use_w4a4 && no_sw.use_w4a16_tc);

        const auto odd_n = plan_nvfp4_gemm(64, 8705, 6656, true, Nvfp4GemmMode::Auto);
        EXPECT_TRUE(!odd_n.use_w4a4 && odd_n.use_w4a16_tc);

        const auto k48 = plan_nvfp4_gemm(64, 256, 48, true, Nvfp4GemmMode::Auto);
        EXPECT_TRUE(!k48.use_w4a4 && k48.use_w4a16_gemv);
    }

    // 4. Explicit modes.
    {
        const auto fw16 = plan_nvfp4_gemm(64, 8704, 6656, true, Nvfp4GemmMode::ForceW4A16);
        EXPECT_TRUE(!fw16.use_w4a4 && fw16.use_w4a16_tc);

        const auto fw16_small = plan_nvfp4_gemm(4, 8704, 6656, true, Nvfp4GemmMode::ForceW4A16);
        EXPECT_TRUE(!fw16_small.use_w4a4 && fw16_small.use_w4a16_gemv);

        const auto fw4_m1 = plan_nvfp4_gemm(1, 8704, 6656, true, Nvfp4GemmMode::ForceW4A4);
        EXPECT_TRUE(fw4_m1.use_w4a4 && !fw4_m1.use_w4a16_gemv && !fw4_m1.use_w4a16_tc);

        const auto fw4_ineligible = plan_nvfp4_gemm(16, 8704, 6656, false, Nvfp4GemmMode::ForceW4A4);
        EXPECT_TRUE(!fw4_ineligible.use_w4a4 && fw4_ineligible.use_w4a16_tc);
    }

    // 5. W4A4 workspace sizing: 256B aligned, monotonic, covers all regions.
    size_t prev_ws = 0;
    for (size_t max_m : {size_t{1}, size_t{16}, size_t{64}, size_t{512}, size_t{4096}}) {
        const size_t ws = nvfp4_w4a4_workspace_bytes(max_m, 6656);
        EXPECT_TRUE((ws % 256u) == 0u);
        EXPECT_TRUE(ws >= prev_ws);
        const size_t min_needed = max_m * (6656u / 2u) + nvfp4_swizzled_sf_size(max_m, 6656u) +
                                  max_m * sizeof(float) + kNvfp4LtDefaultWorkspaceBytes;
        EXPECT_TRUE(ws >= min_needed);
        prev_ws = ws;
    }
    EXPECT_TRUE(nvfp4_w4a4_workspace_bytes(16, 33280) > nvfp4_w4a4_workspace_bytes(16, 19968));
    EXPECT_TRUE(nvfp4_w4a4_workspace_bytes(16, 19968) > nvfp4_w4a4_workspace_bytes(16, 6656));
    EXPECT_TRUE(nvfp4_w4a4_workspace_bytes(16, 6656, size_t{64} << 20) >
                nvfp4_w4a4_workspace_bytes(16, 6656, size_t{32} << 20));
    const size_t mlp_ws16 = nvfp4_mlp_w4a4_workspace_bytes(16, 6656, 19968);
    const size_t mlp_ws32 = nvfp4_mlp_w4a4_workspace_bytes(32, 6656, 19968);
    EXPECT_TRUE((mlp_ws16 % 256u) == 0u && (mlp_ws32 % 256u) == 0u);
    EXPECT_TRUE(mlp_ws32 > mlp_ws16 && mlp_ws16 >= nvfp4_w4a4_workspace_bytes(16, 19968));

    // 6. LM Head workspace sizing: 256B aligned, monotonic, top_k=0 -> 1.
    for (size_t max_m : {size_t{1}, size_t{4}, size_t{16}, size_t{64}, size_t{128}}) {
        const size_t ws0 = nvfp4_lm_head_workspace_bytes(max_m, 202048u, 0u);
        const size_t ws1 = nvfp4_lm_head_workspace_bytes(max_m, 202048u, 1u);
        const size_t ws16 = nvfp4_lm_head_workspace_bytes(max_m, 202048u, 16u);
        const size_t ws64 = nvfp4_lm_head_workspace_bytes(max_m, 202048u, 64u);
        EXPECT_TRUE(ws0 == ws1);
        EXPECT_TRUE((ws1 % 256u) == 0u && (ws16 % 256u) == 0u && (ws64 % 256u) == 0u);
        EXPECT_TRUE(ws1 < ws16 && ws16 < ws64);
        const size_t expected_blocks = std::min(static_cast<size_t>(std::max(kSm120DefaultSms * 4, 752)),
                                                (size_t{202048} + 63u) / 64u);
        EXPECT_TRUE(ws64 >= max_m * expected_blocks * 64u * (sizeof(float) + sizeof(int32_t)));
    }
    EXPECT_TRUE(nvfp4_lm_head_workspace_bytes(16, 202048u, 16u) >
                nvfp4_lm_head_workspace_bytes(4, 202048u, 16u));

    std::cout << "[PASS] test_nvfp4_planner_and_workspace\n";
}

} // namespace

int main() {
    test_fp4_e2m1_conversions();
    test_fp8_e4m3fn_conversions();
    test_nvfp4_swizzle_bijection();
    test_nvfp4_quantize_dequant_cpu();
    test_nvfp4_lm_head_epilogue();
    test_nvfp4_planner_and_workspace();

    if (g_failures == 0) {
        std::cout << "engine_nvfp4_test: ALL TESTS PASSED\n";
        return 0;
    }
    std::cerr << "engine_nvfp4_test: " << g_failures << " failure(s)\n";
    return 1;
}
