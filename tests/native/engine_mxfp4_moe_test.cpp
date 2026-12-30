// Pure-CPU unit tests for q4::engine OCP MXFP4 (FP4 E2M1 + UE8M0 block-32)
// Grouped MoE decode helpers, GLU variants, CPU reference, and workspace planner.
// Compiles with Q4_CUDA=OFF and runs with CUDA_VISIBLE_DEVICES=''.

#include "engine/ops/mxfp4_moe.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace q4::engine;

#define CHECK(expr) Q4_TEST_CHECK(expr)
#define EXPECT_NEAR(a, b, tol) Q4_TEST_EXPECT_NEAR((a), (b), (tol))

uint8_t pack_two_nibbles(uint8_t lo, uint8_t hi) noexcept {
    return static_cast<uint8_t>((lo & 0xFu) | ((hi & 0xFu) << 4u));
}

void write_mxfp4_row(
    std::vector<uint8_t>& blocks,
    std::vector<uint8_t>& scales,
    size_t row,
    size_t cols,
    const std::vector<uint8_t>& nibbles,
    const std::vector<uint8_t>& row_scales) {
    const size_t num_blocks = cols / static_cast<size_t>(kMxfp4BlockSize);
    CHECK(nibbles.size() == cols);
    CHECK(row_scales.size() == num_blocks);
    for (size_t blk = 0; blk < num_blocks; ++blk) {
        scales[row * num_blocks + blk] = row_scales[blk];
        const size_t blk_off =
            (row * num_blocks + blk) * static_cast<size_t>(kMxfp4BytesPerBlock);
        for (size_t b = 0; b < static_cast<size_t>(kMxfp4BytesPerBlock); ++b) {
            const size_t c0 = blk * static_cast<size_t>(kMxfp4BlockSize) + 2u * b;
            blocks[blk_off + b] = pack_two_nibbles(nibbles[c0], nibbles[c0 + 1u]);
        }
    }
}

void test_e2m1_nibble_decode() {
    constexpr float kExpected[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    for (uint8_t nib = 0u; nib < 16u; ++nib) {
        const float val = mxfp4_e2m1_nibble_to_f32(nib);
        CHECK(val == kExpected[nib]);
        CHECK(std::signbit(val) == ((nib & 8u) != 0u));
        // Upper bits above bit 3 must be masked off cleanly.
        const float masked = mxfp4_e2m1_nibble_to_f32(static_cast<uint8_t>(nib | 0xF0u));
        CHECK(std::bit_cast<uint32_t>(masked) == std::bit_cast<uint32_t>(val));
    }
}

void test_ue8m0_scale_decode() {
    // e = 0 -> subnormal 2^-127 (0x00400000).
    const float s0 = mxfp4_ue8m0_scale_to_f32(0u);
    CHECK(std::bit_cast<uint32_t>(s0) == 0x00400000u);
    CHECK(s0 == std::ldexp(1.0f, -127));

    // Normal powers of two: 1..254 -> 2^(e - 127).
    CHECK(mxfp4_ue8m0_scale_to_f32(1u) == std::ldexp(1.0f, -126));
    CHECK(mxfp4_ue8m0_scale_to_f32(126u) == 0.5f);
    CHECK(mxfp4_ue8m0_scale_to_f32(127u) == 1.0f);
    CHECK(mxfp4_ue8m0_scale_to_f32(128u) == 2.0f);
    CHECK(mxfp4_ue8m0_scale_to_f32(254u) == std::ldexp(1.0f, 127));
    for (int e = 1; e <= 254; ++e) {
        CHECK(mxfp4_ue8m0_scale_to_f32(static_cast<uint8_t>(e)) == std::ldexp(1.0f, e - 127));
    }

    // e = 255 -> quiet NaN.
    CHECK(std::isnan(mxfp4_ue8m0_scale_to_f32(255u)));
}

void test_mxfp4_dequant_elem_cpu() {
    constexpr size_t kRows = 3u;
    constexpr size_t kCols = 64u; // 2 blocks per row
    constexpr size_t kNumBlocks = kCols / static_cast<size_t>(kMxfp4BlockSize);

    std::vector<uint8_t> blocks(kRows * kNumBlocks * static_cast<size_t>(kMxfp4BytesPerBlock), 0u);
    std::vector<uint8_t> scales(kRows * kNumBlocks, 127u);

    const uint8_t row_scales[kRows][kNumBlocks] = {
        {127u, 128u}, // 1.0, 2.0
        {126u, 125u}, // 0.5, 0.25
        {129u,   0u}, // 4.0, 2^-127
    };

    for (size_t r = 0; r < kRows; ++r) {
        std::vector<uint8_t> nibs(kCols);
        for (size_t c = 0; c < kCols; ++c) {
            nibs[c] = static_cast<uint8_t>((r * 5u + c * 3u) & 0xFu);
        }
        write_mxfp4_row(blocks, scales, r, kCols, nibs, {row_scales[r][0], row_scales[r][1]});
    }

    for (size_t r = 0; r < kRows; ++r) {
        for (size_t c = 0; c < kCols; ++c) {
            const uint8_t expected_nib = static_cast<uint8_t>((r * 5u + c * 3u) & 0xFu);
            const float expected =
                mxfp4_e2m1_nibble_to_f32(expected_nib) *
                mxfp4_ue8m0_scale_to_f32(row_scales[r][c >> 5u]);
            const float got = mxfp4_dequant_elem_cpu(blocks.data(), scales.data(), r, c, kCols);
            CHECK(got == expected);
        }
    }
}

void test_eval_glu_variants() {
    // Standard SiLU (and None alias).
    {
        const float g = 1.5f;
        const float u = -2.25f;
        const float expected = (g / (1.0f + std::exp(-g))) * u;
        EXPECT_NEAR(mxfp4_eval_glu_f32(g, u, Mxfp4GluKind::SiLU), expected, 1e-6);
        EXPECT_NEAR(mxfp4_eval_glu_f32(g, u, Mxfp4GluKind::None), expected, 1e-6);
        // Overflow/underflow safety at extreme gate values.
        EXPECT_NEAR(mxfp4_eval_glu_f32(-100.0f, 5.0f, Mxfp4GluKind::SiLU), 0.0f, 1e-7);
        EXPECT_NEAR(mxfp4_eval_glu_f32(100.0f, 3.0f, Mxfp4GluKind::SiLU), 300.0f, 1e-5);
        EXPECT_NEAR(mxfp4_eval_glu_f32(0.0f, 7.0f, Mxfp4GluKind::SiLU), 0.0f, 1e-7);
    }

    // ClampedSwiGLU (limit = 7.0f, alpha = 1.0f, up_offset = 0.0f).
    {
        constexpr float kLimit = 7.0f;
        const float gates[] = {-100.0f, -10.0f, 0.0f, 7.0f, 20.0f};
        const float ups[] = {-20.0f, -7.0f, 0.0f, 7.0f, 20.0f};
        for (float g : gates) {
            for (float u : ups) {
                const float cg = std::min(g, kLimit);
                const float cu = std::clamp(u, -kLimit, kLimit);
                const float sig = (cg <= -88.0f) ? 0.0f : (1.0f / (1.0f + std::exp(-cg)));
                const float expected = (cg * sig) * cu;
                const float got =
                    mxfp4_eval_glu_f32(g, u, Mxfp4GluKind::ClampedSwiGLU, 1.0f, kLimit, 0.0f);
                EXPECT_NEAR(got, expected, 1e-5);
            }
        }
        // Negative gate is NOT lower-clamped (only upper-clamped at +limit).
        EXPECT_NEAR(
            mxfp4_eval_glu_f32(-100.0f, 7.0f, Mxfp4GluKind::ClampedSwiGLU, 1.0f, kLimit, 0.0f),
            0.0f, 1e-7);
        // Gate above +limit clamps to +limit; up outside [-limit, +limit] clamps both sides.
        EXPECT_NEAR(
            mxfp4_eval_glu_f32(20.0f, 20.0f, Mxfp4GluKind::ClampedSwiGLU, 1.0f, kLimit, 0.0f),
            mxfp4_eval_glu_f32(7.0f, 7.0f, Mxfp4GluKind::ClampedSwiGLU, 1.0f, kLimit, 0.0f),
            1e-6);
        EXPECT_NEAR(
            mxfp4_eval_glu_f32(20.0f, -20.0f, Mxfp4GluKind::ClampedSwiGLU, 1.0f, kLimit, 0.0f),
            mxfp4_eval_glu_f32(7.0f, -7.0f, Mxfp4GluKind::ClampedSwiGLU, 1.0f, kLimit, 0.0f),
            1e-6);
    }

    // OaiClampedSwiGLU (alpha = 1.702f, limit = 7.0f, up_offset = 1.0f).
    {
        constexpr float kAlpha = 1.702f;
        constexpr float kLimit = 7.0f;
        constexpr float kOffset = 1.0f;
        const float gates[] = {-100.0f, -5.0f, 0.0f, 3.5f, 7.0f, 20.0f};
        const float ups[] = {-20.0f, -7.0f, -1.0f, 0.0f, 7.0f, 20.0f};
        for (float g : gates) {
            for (float u : ups) {
                const float cg = std::min(g, kLimit);
                const float cu = std::clamp(u, -kLimit, kLimit);
                const float ax = kAlpha * cg;
                const float glu = (ax <= -88.0f) ? 0.0f : (cg / (1.0f + std::exp(-ax)));
                const float expected = glu * (cu + kOffset);
                const float got = mxfp4_eval_glu_f32(
                    g, u, Mxfp4GluKind::OaiClampedSwiGLU, kAlpha, kLimit, kOffset);
                EXPECT_NEAR(got, expected, 1e-5);
            }
        }
        // When up == -1.0f and up_offset == 1.0f, output must be exact 0.0f.
        EXPECT_NEAR(
            mxfp4_eval_glu_f32(
                7.0f, -1.0f, Mxfp4GluKind::OaiClampedSwiGLU, kAlpha, kLimit, kOffset),
            0.0f, 1e-7);
        // limit <= 0 disables clamping while keeping alpha and up_offset.
        const float unclamped = mxfp4_eval_glu_f32(
            10.0f, 10.0f, Mxfp4GluKind::OaiClampedSwiGLU, kAlpha, 0.0f, kOffset);
        const float expected_unclamped =
            (10.0f / (1.0f + std::exp(-kAlpha * 10.0f))) * (10.0f + kOffset);
        EXPECT_NEAR(unclamped, expected_unclamped, 1e-4);
    }
}

void test_mxfp4_moe_cpu_hand_computed() {
    // Analytical hand-computed check:
    //   M = 2 tokens, top_k = 2, E = 3 experts, H = 32, I = 32.
    //   Token 0: x = [0.25, ..., 0.25] (sum = 8.0) -> experts {0 (w=0.6), 2 (w=0.4)}
    //   Token 1: x = [0.50, ..., 0.50] (sum = 16.0) -> experts {1 (w=0.25), 0 (w=0.75)}
    //   Expert e has constant weights:
    //     gate: nibble 2 (1.0) * scale (127 + e) -> 1.0, 2.0, 4.0
    //     up:   nibble 1 (0.5) * scale 127       -> 0.5
    //     gate_up_bias: gate_bias = 0.5 * (e + 1), up_bias = -0.25 * (e + 1)
    //     down: nibble 3 (1.5) * scale 126 (0.5) -> 0.75
    //     down_bias: 0.1 * (e + 1)
    constexpr int M = 2;
    constexpr int K = 2;
    constexpr int E = 3;
    constexpr int H = 32;
    constexpr int I = 32;
    constexpr size_t kGuRows = 2u * static_cast<size_t>(I);

    std::vector<float> x(static_cast<size_t>(M * H), 0.0f);
    for (int h = 0; h < H; ++h) {
        x[static_cast<size_t>(h)] = 0.25f;
        x[static_cast<size_t>(H + h)] = 0.50f;
    }

    const std::vector<int32_t> topk_ids = {0, 2, 1, 0};
    const std::vector<float> topk_weights = {0.6f, 0.4f, 0.25f, 0.75f};

    std::vector<uint8_t> gu_blocks(
        static_cast<size_t>(E) * kGuRows * static_cast<size_t>(kMxfp4BytesPerBlock), 0u);
    std::vector<uint8_t> gu_scales(static_cast<size_t>(E) * kGuRows, 127u);
    std::vector<float> gu_bias(static_cast<size_t>(E) * kGuRows, 0.0f);

    std::vector<uint8_t> dn_blocks(
        static_cast<size_t>(E) * static_cast<size_t>(H) * static_cast<size_t>(kMxfp4BytesPerBlock),
        0u);
    std::vector<uint8_t> dn_scales(static_cast<size_t>(E) * static_cast<size_t>(H), 126u);
    std::vector<float> dn_bias(static_cast<size_t>(E) * static_cast<size_t>(H), 0.0f);

    for (int e = 0; e < E; ++e) {
        const size_t gu_row_base = static_cast<size_t>(e) * kGuRows;
        for (int j = 0; j < I; ++j) {
            const size_t g_row = gu_row_base + 2u * static_cast<size_t>(j);
            const size_t u_row = g_row + 1u;
            write_mxfp4_row(
                gu_blocks, gu_scales, g_row, H,
                std::vector<uint8_t>(H, 2u), {static_cast<uint8_t>(127 + e)});
            write_mxfp4_row(
                gu_blocks, gu_scales, u_row, H,
                std::vector<uint8_t>(H, 1u), {127u});
            gu_bias[g_row] = 0.5f * static_cast<float>(e + 1);
            gu_bias[u_row] = -0.25f * static_cast<float>(e + 1);
        }
        const size_t dn_row_base = static_cast<size_t>(e) * static_cast<size_t>(H);
        for (int h = 0; h < H; ++h) {
            write_mxfp4_row(
                dn_blocks, dn_scales, dn_row_base + static_cast<size_t>(h), I,
                std::vector<uint8_t>(I, 3u), {126u});
            dn_bias[dn_row_base + static_cast<size_t>(h)] = 0.1f * static_cast<float>(e + 1);
        }
    }

    auto hand_expected_token = [&](float x_val, int e0, float w0, int e1, float w1) -> float {
        auto expert_out = [&](int e) -> float {
            const float g_scale = std::ldexp(1.0f, e);
            const float gate = static_cast<float>(H) * x_val * (1.0f * g_scale) +
                               0.5f * static_cast<float>(e + 1);
            const float up = static_cast<float>(H) * x_val * 0.5f -
                             0.25f * static_cast<float>(e + 1);
            const float act = mxfp4_eval_glu_f32(
                gate, up, Mxfp4GluKind::OaiClampedSwiGLU, 1.702f, 7.0f, 1.0f);
            return static_cast<float>(I) * act * 0.75f + 0.1f * static_cast<float>(e + 1);
        };
        return w0 * expert_out(e0) + w1 * expert_out(e1);
    };

    const float exp_t0 = hand_expected_token(0.25f, 0, 0.6f, 2, 0.4f);
    const float exp_t1 = hand_expected_token(0.50f, 1, 0.25f, 0, 0.75f);

    // 1. fuse_residual_add = false (must overwrite pre-filled sentinel values).
    std::vector<float> out(static_cast<size_t>(M * H), 999.0f);
    mxfp4_moe_cpu(
        x.data(), out.data(), /*fuse_residual_add=*/false,
        topk_ids.data(), topk_weights.data(),
        gu_blocks.data(), gu_scales.data(), gu_bias.data(),
        dn_blocks.data(), dn_scales.data(), dn_bias.data(),
        M, K, E, H, I,
        Mxfp4GluKind::OaiClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
        1.702f, 7.0f, 1.0f);

    const float tol_t0 = std::max(1e-4f, 1e-6f * std::fabs(exp_t0));
    const float tol_t1 = std::max(1e-4f, 1e-6f * std::fabs(exp_t1));
    for (int h = 0; h < H; ++h) {
        EXPECT_NEAR(out[static_cast<size_t>(h)], exp_t0, tol_t0);
        EXPECT_NEAR(out[static_cast<size_t>(H + h)], exp_t1, tol_t1);
    }

    // 2. fuse_residual_add = true (must add MoE output to existing residual).
    std::vector<float> residual(static_cast<size_t>(M * H), 0.0f);
    for (size_t idx = 0; idx < residual.size(); ++idx) {
        residual[idx] = -3.5f + 0.125f * static_cast<float>(idx);
    }
    std::vector<float> out_fused = residual;
    mxfp4_moe_cpu(
        x.data(), out_fused.data(), /*fuse_residual_add=*/true,
        topk_ids.data(), topk_weights.data(),
        gu_blocks.data(), gu_scales.data(), gu_bias.data(),
        dn_blocks.data(), dn_scales.data(), dn_bias.data(),
        M, K, E, H, I,
        Mxfp4GluKind::OaiClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
        1.702f, 7.0f, 1.0f);

    for (size_t idx = 0; idx < out.size(); ++idx) {
        EXPECT_NEAR(out_fused[idx], residual[idx] + out[idx], 1e-5);
    }
}

void test_mxfp4_moe_cpu_interleaved_vs_splithalf_and_bias() {
    constexpr int M = 3;
    constexpr int K = 2;
    constexpr int E = 4;
    constexpr int H = 64;
    constexpr int I = 64;
    constexpr size_t kHBlocks = static_cast<size_t>(H / kMxfp4BlockSize);
    constexpr size_t kIBlocks = static_cast<size_t>(I / kMxfp4BlockSize);
    constexpr size_t kTwoI = 2u * static_cast<size_t>(I);

    std::mt19937 rng(20261229u);
    std::uniform_real_distribution<float> dist_x(-1.5f, 1.5f);
    std::uniform_real_distribution<float> dist_b(-0.5f, 0.5f);
    std::uniform_int_distribution<int> dist_nib(0, 15);
    std::uniform_int_distribution<int> dist_exp(124, 129); // 2^-3 .. 2^2

    std::vector<float> x(static_cast<size_t>(M * H));
    for (float& v : x) v = dist_x(rng);

    const std::vector<int32_t> topk_ids = {0, 3, 2, 1, 3, 0};
    const std::vector<float> topk_weights = {0.7f, 0.3f, 0.55f, 0.45f, 0.2f, 0.8f};

    const size_t gu_blk_total =
        static_cast<size_t>(E) * kTwoI * kHBlocks * static_cast<size_t>(kMxfp4BytesPerBlock);
    const size_t gu_scl_total = static_cast<size_t>(E) * kTwoI * kHBlocks;
    const size_t gu_bias_total = static_cast<size_t>(E) * kTwoI;

    std::vector<uint8_t> gu_blocks_inter(gu_blk_total, 0u);
    std::vector<uint8_t> gu_scales_inter(gu_scl_total, 127u);
    std::vector<float> gu_bias_inter(gu_bias_total, 0.0f);

    std::vector<uint8_t> gu_blocks_split(gu_blk_total, 0u);
    std::vector<uint8_t> gu_scales_split(gu_scl_total, 127u);
    std::vector<float> gu_bias_split(gu_bias_total, 0.0f);

    for (int e = 0; e < E; ++e) {
        const size_t base = static_cast<size_t>(e) * kTwoI;
        for (size_t j = 0; j < static_cast<size_t>(I); ++j) {
            std::vector<uint8_t> gn(H), un(H);
            std::vector<uint8_t> gs(kHBlocks), us(kHBlocks);
            for (int h = 0; h < H; ++h) {
                gn[static_cast<size_t>(h)] = static_cast<uint8_t>(dist_nib(rng));
                un[static_cast<size_t>(h)] = static_cast<uint8_t>(dist_nib(rng));
            }
            for (size_t b = 0; b < kHBlocks; ++b) {
                gs[b] = static_cast<uint8_t>(dist_exp(rng));
                us[b] = static_cast<uint8_t>(dist_exp(rng));
            }
            const float gb = dist_b(rng);
            const float ub = dist_b(rng);

            write_mxfp4_row(gu_blocks_inter, gu_scales_inter, base + 2u * j, H, gn, gs);
            write_mxfp4_row(gu_blocks_inter, gu_scales_inter, base + 2u * j + 1u, H, un, us);
            gu_bias_inter[base + 2u * j] = gb;
            gu_bias_inter[base + 2u * j + 1u] = ub;

            write_mxfp4_row(gu_blocks_split, gu_scales_split, base + j, H, gn, gs);
            write_mxfp4_row(gu_blocks_split, gu_scales_split, base + static_cast<size_t>(I) + j, H,
                            un, us);
            gu_bias_split[base + j] = gb;
            gu_bias_split[base + static_cast<size_t>(I) + j] = ub;
        }
    }

    const size_t dn_blk_total =
        static_cast<size_t>(E) * static_cast<size_t>(H) * kIBlocks *
        static_cast<size_t>(kMxfp4BytesPerBlock);
    const size_t dn_scl_total = static_cast<size_t>(E) * static_cast<size_t>(H) * kIBlocks;
    const size_t dn_bias_total = static_cast<size_t>(E) * static_cast<size_t>(H);

    std::vector<uint8_t> dn_blocks(dn_blk_total, 0u);
    std::vector<uint8_t> dn_scales(dn_scl_total, 127u);
    std::vector<float> dn_bias(dn_bias_total, 0.0f);
    for (int e = 0; e < E; ++e) {
        const size_t base = static_cast<size_t>(e) * static_cast<size_t>(H);
        for (size_t h = 0; h < static_cast<size_t>(H); ++h) {
            std::vector<uint8_t> dn(I);
            std::vector<uint8_t> ds(kIBlocks);
            for (int j = 0; j < I; ++j) {
                dn[static_cast<size_t>(j)] = static_cast<uint8_t>(dist_nib(rng));
            }
            for (size_t b = 0; b < kIBlocks; ++b) {
                ds[b] = static_cast<uint8_t>(dist_exp(rng));
            }
            write_mxfp4_row(dn_blocks, dn_scales, base + h, I, dn, ds);
            dn_bias[base + h] = dist_b(rng);
        }
    }

    for (bool use_bias : {false, true}) {
        std::vector<float> out_inter(static_cast<size_t>(M * H), 0.0f);
        std::vector<float> out_split(static_cast<size_t>(M * H), 0.0f);
        std::vector<float> out_repeat(static_cast<size_t>(M * H), 0.0f);

        mxfp4_moe_cpu(
            x.data(), out_inter.data(), false,
            topk_ids.data(), topk_weights.data(),
            gu_blocks_inter.data(), gu_scales_inter.data(),
            use_bias ? gu_bias_inter.data() : nullptr,
            dn_blocks.data(), dn_scales.data(),
            use_bias ? dn_bias.data() : nullptr,
            M, K, E, H, I,
            Mxfp4GluKind::ClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
            1.0f, 7.0f, 0.0f);

        mxfp4_moe_cpu(
            x.data(), out_split.data(), false,
            topk_ids.data(), topk_weights.data(),
            gu_blocks_split.data(), gu_scales_split.data(),
            use_bias ? gu_bias_split.data() : nullptr,
            dn_blocks.data(), dn_scales.data(),
            use_bias ? dn_bias.data() : nullptr,
            M, K, E, H, I,
            Mxfp4GluKind::ClampedSwiGLU, Mxfp4GateUpLayout::SplitHalf,
            1.0f, 7.0f, 0.0f);

        mxfp4_moe_cpu(
            x.data(), out_repeat.data(), false,
            topk_ids.data(), topk_weights.data(),
            gu_blocks_inter.data(), gu_scales_inter.data(),
            use_bias ? gu_bias_inter.data() : nullptr,
            dn_blocks.data(), dn_scales.data(),
            use_bias ? dn_bias.data() : nullptr,
            M, K, E, H, I,
            Mxfp4GluKind::ClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
            1.0f, 7.0f, 0.0f);

        for (size_t i = 0; i < out_inter.size(); ++i) {
            CHECK(std::isfinite(out_inter[i]));
            CHECK(std::bit_cast<uint32_t>(out_inter[i]) == std::bit_cast<uint32_t>(out_split[i]));
            CHECK(std::bit_cast<uint32_t>(out_inter[i]) == std::bit_cast<uint32_t>(out_repeat[i]));
        }
    }
}

void test_mxfp4_moe_cpu_validation() {
    // Zero tokens / zero top_k are no-ops.
    mxfp4_moe_cpu(
        nullptr, nullptr, false, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        0, 4, 8, 32, 32);
    mxfp4_moe_cpu(
        nullptr, nullptr, false, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        4, 0, 8, 32, 32);

    auto expect_invalid_arg = [](auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    };

    // Non-multiple-of-32 hidden_size / intermediate_size must throw.
    expect_invalid_arg([] {
        mxfp4_moe_cpu(
            nullptr, nullptr, false, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            1, 1, 2, 30, 32);
    });
    expect_invalid_arg([] {
        mxfp4_moe_cpu(
            nullptr, nullptr, false, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            1, 1, 2, 32, 48);
    });

    // Out-of-range expert id must throw.
    expect_invalid_arg([] {
        std::vector<float> x(32, 0.0f);
        std::vector<float> out(32, 0.0f);
        const int32_t bad_id = 2;
        const float w = 1.0f;
        std::vector<uint8_t> dummy_b(2 * 64 * 16, 0u);
        std::vector<uint8_t> dummy_s(2 * 64, 127u);
        mxfp4_moe_cpu(
            x.data(), out.data(), false, &bad_id, &w,
            dummy_b.data(), dummy_s.data(), nullptr,
            dummy_b.data(), dummy_s.data(), nullptr,
            1, 1, 2, 32, 32);
    });
}

void test_workspace_layout_and_sizing() {
    // Invalid / empty dimensions -> 0 bytes.
    CHECK(mxfp4_moe_workspace_bytes(0, 4, 2880, 2880, 128) == 0u);
    CHECK(mxfp4_moe_workspace_bytes(1, 0, 2880, 2880, 128) == 0u);
    CHECK(mxfp4_moe_workspace_bytes(1, 4, 0, 2880, 128) == 0u);
    CHECK(mxfp4_moe_workspace_bytes(1, 4, 2880, 0, 128) == 0u);
    CHECK(mxfp4_moe_workspace_bytes(1, 4, 2880, 2880, 0) == 0u);

    // Verify gpt-oss-120b shapes: H=2880, I=2880, E=128, top_k=4 across M=1, 32, 64, 4096.
    constexpr int kH = 2880;
    constexpr int kI = 2880;
    constexpr int kE = 128;
    constexpr int kTopK = 4;

    struct ShapeCase {
        int m;
        int expected_max_tiles;
        bool expected_fp32_partial;
    };
    constexpr ShapeCase kCases[] = {
        {   1,    4, true},
        {  32,  128, true},
        {  64,  144, true},
        {  65,  145, false},
        {4096, 1152, false},
    };

    size_t prev_bytes = 0u;
    for (const auto& tc : kCases) {
        const Mxfp4MoeWorkspaceLayout l =
            compute_mxfp4_moe_workspace_layout(tc.m, kTopK, kH, kI, kE);
        const size_t bytes = mxfp4_moe_workspace_bytes(tc.m, kTopK, kH, kI, kE);
        CHECK(bytes == l.total_bytes);
        CHECK(bytes > 0u);
        CHECK(l.max_tiles == tc.expected_max_tiles);
        CHECK(l.down_partial_fp32 == tc.expected_fp32_partial);

        // Every offset and total_bytes must be 256-byte aligned.
        const size_t offsets[] = {
            l.act_offset,
            l.down_partial_offset,
            l.counts_offset,
            l.offsets_offset,
            l.cursors_offset,
            l.num_tiles_offset,
            l.sorted_tok_offset,
            l.sorted_w_offset,
            l.inverse_map_offset,
            l.tiles_offset,
            l.total_bytes,
        };
        for (size_t off : offsets) {
            CHECK((off % kMxfp4MoeWorkspaceAlign) == 0u);
        }

        // Strict non-overlapping monotonic region sizes.
        const size_t max_slots = static_cast<size_t>(tc.m) * static_cast<size_t>(kTopK);
        const size_t down_elem = tc.expected_fp32_partial ? sizeof(float) : sizeof(uint16_t);
        CHECK(l.down_partial_offset >= l.act_offset + max_slots * kI * sizeof(uint16_t));
        CHECK(l.counts_offset >= l.down_partial_offset + max_slots * kH * down_elem);
        CHECK(l.offsets_offset >= l.counts_offset + static_cast<size_t>(kE) * sizeof(int32_t));
        CHECK(l.cursors_offset >= l.offsets_offset + static_cast<size_t>(kE + 1) * sizeof(int32_t));
        CHECK(l.num_tiles_offset >= l.cursors_offset + static_cast<size_t>(kE) * sizeof(int32_t));
        CHECK(l.sorted_tok_offset >= l.num_tiles_offset + sizeof(int32_t));
        CHECK(l.sorted_w_offset >= l.sorted_tok_offset + max_slots * sizeof(int32_t));
        CHECK(l.inverse_map_offset >= l.sorted_w_offset + max_slots * sizeof(float));
        CHECK(l.tiles_offset >= l.inverse_map_offset + max_slots * sizeof(int32_t));
        CHECK(l.total_bytes >=
              l.tiles_offset + static_cast<size_t>(l.max_tiles) * sizeof(Mxfp4MoeTile));

        if (tc.m != 65) {
            // M=65 drops down_partials from FP32 to BF16 so total_bytes intentionally shrinks.
            CHECK(bytes > prev_bytes);
        }
        prev_bytes = bytes;
    }
}

void test_mxfp4_moe_cpu_post_rmsnorm() {
    constexpr int M = 3;
    constexpr int K = 2;
    constexpr int E = 3;
    constexpr int H = 64;
    constexpr int I = 32;
    constexpr size_t kHBlocks = static_cast<size_t>(H / kMxfp4BlockSize);
    constexpr size_t kIBlocks = static_cast<size_t>(I / kMxfp4BlockSize);
    constexpr size_t kTwoI = 2u * static_cast<size_t>(I);

    std::mt19937 rng(20261230u);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_w(0.5f, 1.5f);
    std::uniform_int_distribution<int> dist_nib(0, 15);
    std::uniform_int_distribution<int> dist_exp(125, 128);

    std::vector<float> x(static_cast<size_t>(M * H));
    for (float& v : x) v = dist_x(rng);
    std::vector<float> norm_w(static_cast<size_t>(H));
    for (float& v : norm_w) v = dist_w(rng);

    const std::vector<int32_t> topk_ids = {0, 2, 1, 0, 2, 1};
    const std::vector<float> topk_weights = {0.6f, 0.4f, 0.3f, 0.7f, 0.5f, 0.5f};

    std::vector<uint8_t> gu_blocks(
        static_cast<size_t>(E) * kTwoI * kHBlocks * static_cast<size_t>(kMxfp4BytesPerBlock), 0u);
    std::vector<uint8_t> gu_scales(static_cast<size_t>(E) * kTwoI * kHBlocks, 127u);
    std::vector<uint8_t> dn_blocks(
        static_cast<size_t>(E) * static_cast<size_t>(H) * kIBlocks *
            static_cast<size_t>(kMxfp4BytesPerBlock),
        0u);
    std::vector<uint8_t> dn_scales(static_cast<size_t>(E) * static_cast<size_t>(H) * kIBlocks, 127u);

    for (int e = 0; e < E; ++e) {
        const size_t gu_base = static_cast<size_t>(e) * kTwoI;
        for (size_t r = 0; r < kTwoI; ++r) {
            std::vector<uint8_t> nibs(H);
            std::vector<uint8_t> scls(kHBlocks);
            for (int h = 0; h < H; ++h) nibs[static_cast<size_t>(h)] = static_cast<uint8_t>(dist_nib(rng));
            for (size_t b = 0; b < kHBlocks; ++b) scls[b] = static_cast<uint8_t>(dist_exp(rng));
            write_mxfp4_row(gu_blocks, gu_scales, gu_base + r, H, nibs, scls);
        }
        const size_t dn_base = static_cast<size_t>(e) * static_cast<size_t>(H);
        for (size_t r = 0; r < static_cast<size_t>(H); ++r) {
            std::vector<uint8_t> nibs(I);
            std::vector<uint8_t> scls(kIBlocks);
            for (int j = 0; j < I; ++j) nibs[static_cast<size_t>(j)] = static_cast<uint8_t>(dist_nib(rng));
            for (size_t b = 0; b < kIBlocks; ++b) scls[b] = static_cast<uint8_t>(dist_exp(rng));
            write_mxfp4_row(dn_blocks, dn_scales, dn_base + r, I, nibs, scls);
        }
    }

    constexpr float kEps = 1.0e-5f;
    for (bool fuse_res : {false, true}) {
        for (bool unit_offset : {false, true}) {
            std::vector<float> residual(static_cast<size_t>(M * H));
            for (size_t i = 0; i < residual.size(); ++i) {
                residual[i] = -0.5f + 0.01f * static_cast<float>(i);
            }
            std::vector<float> out_ref = residual;
            std::vector<float> out_fused = residual;
            std::vector<float> norm_out(static_cast<size_t>(M * H), 0.0f);

            mxfp4_moe_cpu(
                x.data(), out_ref.data(), fuse_res,
                topk_ids.data(), topk_weights.data(),
                gu_blocks.data(), gu_scales.data(), nullptr,
                dn_blocks.data(), dn_scales.data(), nullptr,
                M, K, E, H, I);

            mxfp4_moe_cpu(
                x.data(), out_fused.data(), fuse_res,
                topk_ids.data(), topk_weights.data(),
                gu_blocks.data(), gu_scales.data(), nullptr,
                dn_blocks.data(), dn_scales.data(), nullptr,
                M, K, E, H, I,
                Mxfp4GluKind::OaiClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
                1.702f, 7.0f, 1.0f,
                norm_w.data(), norm_out.data(), kEps, unit_offset);

            for (size_t i = 0; i < out_ref.size(); ++i) {
                CHECK(std::bit_cast<uint32_t>(out_ref[i]) == std::bit_cast<uint32_t>(out_fused[i]));
            }

            for (int t = 0; t < M; ++t) {
                const float* row = out_ref.data() + static_cast<size_t>(t) * H;
                double sq = 0.0;
                for (int h = 0; h < H; ++h) {
                    sq += static_cast<double>(row[h]) * static_cast<double>(row[h]);
                }
                const float inv_rms =
                    1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(H)) + kEps);
                for (int h = 0; h < H; ++h) {
                    const float w = unit_offset ? (1.0f + norm_w[static_cast<size_t>(h)])
                                                : norm_w[static_cast<size_t>(h)];
                    const float expected = row[h] * inv_rms * w;
                    EXPECT_NEAR(norm_out[static_cast<size_t>(t * H + h)], expected, 1e-5);
                }
            }
        }
    }

    // Weight non-null with post_rmsnorm_out == nullptr must be a valid no-op for norm.
    {
        std::vector<float> out_no_norm(static_cast<size_t>(H), 0.0f);
        mxfp4_moe_cpu(
            x.data(), out_no_norm.data(), false,
            topk_ids.data(), topk_weights.data(),
            gu_blocks.data(), gu_scales.data(), nullptr,
            dn_blocks.data(), dn_scales.data(), nullptr,
            1, K, E, H, I,
            Mxfp4GluKind::OaiClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
            1.702f, 7.0f, 1.0f,
            norm_w.data(), nullptr, kEps, false);
        for (float v : out_no_norm) {
            CHECK(std::isfinite(v));
        }
    }

    // Validation: post_rmsnorm_out != nullptr with null weight or invalid eps must throw.
    auto expect_invalid = [](auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    };
    std::vector<float> dummy_out(static_cast<size_t>(H), 0.0f);
    std::vector<float> dummy_norm(static_cast<size_t>(H), 0.0f);
    expect_invalid([&] {
        mxfp4_moe_cpu(
            x.data(), dummy_out.data(), false,
            topk_ids.data(), topk_weights.data(),
            gu_blocks.data(), gu_scales.data(), nullptr,
            dn_blocks.data(), dn_scales.data(), nullptr,
            1, K, E, H, I,
            Mxfp4GluKind::OaiClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
            1.702f, 7.0f, 1.0f,
            nullptr, dummy_norm.data(), kEps, false);
    });
    expect_invalid([&] {
        mxfp4_moe_cpu(
            x.data(), dummy_out.data(), false,
            topk_ids.data(), topk_weights.data(),
            gu_blocks.data(), gu_scales.data(), nullptr,
            dn_blocks.data(), dn_scales.data(), nullptr,
            1, K, E, H, I,
            Mxfp4GluKind::OaiClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
            1.702f, 7.0f, 1.0f,
            norm_w.data(), dummy_norm.data(), -1.0e-5f, false);
    });
    expect_invalid([&] {
        mxfp4_moe_cpu(
            x.data(), dummy_out.data(), false,
            topk_ids.data(), topk_weights.data(),
            gu_blocks.data(), gu_scales.data(), nullptr,
            dn_blocks.data(), dn_scales.data(), nullptr,
            1, K, E, H, I,
            Mxfp4GluKind::OaiClampedSwiGLU, Mxfp4GateUpLayout::Interleaved,
            1.702f, 7.0f, 1.0f,
            norm_w.data(), dummy_norm.data(), std::numeric_limits<float>::quiet_NaN(), false);
    });
}

} // namespace

int main(int argc, char** argv) {
    q4::test::TestRunner runner("engine_mxfp4_moe_test", argc, argv);
    runner.add("e2m1_nibble_decode", test_e2m1_nibble_decode);
    runner.add("ue8m0_scale_decode", test_ue8m0_scale_decode);
    runner.add("mxfp4_dequant_elem_cpu", test_mxfp4_dequant_elem_cpu);
    runner.add("eval_glu_variants", test_eval_glu_variants);
    runner.add("mxfp4_moe_cpu_hand_computed", test_mxfp4_moe_cpu_hand_computed);
    runner.add("mxfp4_moe_cpu_interleaved_vs_splithalf_and_bias",
               test_mxfp4_moe_cpu_interleaved_vs_splithalf_and_bias);
    runner.add("mxfp4_moe_cpu_validation", test_mxfp4_moe_cpu_validation);
    runner.add("workspace_layout_and_sizing", test_workspace_layout_and_sizing);
    runner.add("mxfp4_moe_cpu_post_rmsnorm", test_mxfp4_moe_cpu_post_rmsnorm);
    return runner.run_all();
}
