#pragma once

#include "engine/core/dtype.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace q4::engine::gptoss {

// ============================================================================
// OpenAI gpt-oss (GptOssForCausalLM, MXFP4 MoE) architectural constants.
// Default values match gpt-oss-120b (/var/models/gpt-oss-120b/config.json).
// ============================================================================
struct GptOssConfig {
    static constexpr size_t kNumLayers = 36;
    static constexpr size_t kNumSwaLayers = 18;    // even layers: 0, 2, ..., 34
    static constexpr size_t kNumGlobalLayers = 18; // odd  layers: 1, 3, ..., 35
    static constexpr size_t kVocabSize = 201088;
    static constexpr size_t kHiddenSize = 2880;
    static constexpr size_t kIntermediateSize = 2880;
    static constexpr size_t kGateUpRows = 2u * kIntermediateSize; // 5760 (interleaved [g0, u0, ...])

    // Grouped-Query Attention with learnable per-head sinks and bias.
    static constexpr size_t kNumQHeads = 64;
    static constexpr size_t kNumKvHeads = 8;
    static constexpr size_t kGqaGroup = kNumQHeads / kNumKvHeads; // 8
    static constexpr size_t kHeadDim = 64;
    static constexpr size_t kHalfHeadDim = kHeadDim / 2u;         // 32
    static constexpr size_t kQDim = kNumQHeads * kHeadDim;        // 4096
    static constexpr size_t kKvDim = kNumKvHeads * kHeadDim;      // 512
    static constexpr size_t kQkvDim = kQDim + 2u * kKvDim;        // 5120

    static constexpr size_t kMaxPositionEmbeddings = 131072;
    static constexpr size_t kSlidingWindow = 128;
    // Physical SWA ring holds 256 tokens (2 * sliding_window, power-of-2).
    // Decode writes directly at pos & 255 without overwriting [pos - 127, pos].
    // Prefill chunks read historical keys from the ring and current chunk keys
    // from contiguous scratch K/V, then commit the trailing <=256 tokens.
    static constexpr size_t kSwaRingCapacity = 2u * kSlidingWindow; // 256
    static constexpr size_t kPageTokens = 256;
    static constexpr size_t kMaxPagesPerSeq =
        (kMaxPositionEmbeddings + kPageTokens - 1u) / kPageTokens; // 512

    // Normalization and attention scaling.
    static constexpr float kRmsNormEps = 1.0e-5f;
    static constexpr float kAttnScale = 0.125f; // 1.0 / sqrt(64)

    // YaRN RoPE scaling (config.json: rope_type="yarn", truncate=false).
    static constexpr double kRopeTheta = 150000.0;
    static constexpr double kYarnFactor = 32.0;
    static constexpr double kYarnOriginalMaxPos = 4096.0;
    static constexpr double kYarnBetaFast = 32.0;
    static constexpr double kYarnBetaSlow = 1.0;
    static constexpr bool kYarnTruncate = false;

    // MoE routing and MXFP4 quantization (OCP FP4 E2M1 + UE8M0 block-32).
    static constexpr size_t kNumExperts = 128;
    static constexpr size_t kTopK = 4;
    static constexpr size_t kMxfp4BlockSize = 32;
    static constexpr size_t kMxfp4BytesPerBlock = 16; // 32 FP4 nibbles
    static constexpr size_t kMxfp4BlocksPerHidden = kHiddenSize / kMxfp4BlockSize; // 90
    static constexpr size_t kMxfp4PackedHiddenBytes = kHiddenSize / 2u;            // 1440
    static constexpr float kSwigluAlpha = 1.702f;
    static constexpr float kSwigluLimit = 7.0f;

    // Special token IDs (O200k Harmony).
    static constexpr int32_t kBosTokenId = 199998;          // <|startoftext|>
    static constexpr int32_t kPadTokenId = 199999;          // <|endoftext|>
    static constexpr int32_t kEosEndOfTextId = 199999;      // <|endoftext|>
    static constexpr int32_t kEosReturnId = 200002;         // <|return|>
    static constexpr int32_t kConstrainTokenId = 200003;    // <|constrain|>
    static constexpr int32_t kChannelTokenId = 200005;      // <|channel|>
    static constexpr int32_t kStartTokenId = 200006;        // <|start|>
    static constexpr int32_t kEndTokenId = 200007;          // <|end|>
    static constexpr int32_t kMessageTokenId = 200008;      // <|message|>
    static constexpr int32_t kEosCallId = 200012;           // <|call|>
    static constexpr int32_t kEndOfPromptTokenId = 200018;  // <|endofprompt|>

    // Verified checkpoint totals for /var/models/gpt-oss-120b.
    static constexpr size_t kExpectedTensorCount = 687;
    static constexpr size_t kExpectedRawWeightBytes = 65248815744ULL; // 60.768 GiB

    // KV Cache byte geometry (BF16).
    // Global KV page: [num_global_layers=18, 2 (K/V), page_tokens=256, kv_heads=8, head_dim=64] BF16
    static constexpr size_t kGlobalKvPageBytes =
        kNumGlobalLayers * 2u * kPageTokens * kNumKvHeads * kHeadDim * sizeof(uint16_t); // 9,437,184 B (9 MiB)
    // SWA-256 ring slot: [num_swa_layers=18, 2 (K/V), ring=256, kv_heads=8, head_dim=64] BF16
    static constexpr size_t kSwaSlotBytes =
        kNumSwaLayers * 2u * kSwaRingCapacity * kNumKvHeads * kHeadDim * sizeof(uint16_t); // 9,437,184 B (9 MiB)

    static constexpr bool is_swa_layer(size_t layer_idx) noexcept {
        return layer_idx < kNumLayers && ((layer_idx & 1u) == 0u);
    }

    static constexpr bool is_global_layer(size_t layer_idx) noexcept {
        return layer_idx < kNumLayers && ((layer_idx & 1u) == 1u);
    }

    static constexpr size_t swa_layer_index(size_t layer_idx) noexcept {
        return is_swa_layer(layer_idx) ? (layer_idx >> 1) : ~size_t{0};
    }

    static constexpr size_t global_layer_index(size_t layer_idx) noexcept {
        return is_global_layer(layer_idx) ? (layer_idx >> 1) : ~size_t{0};
    }
};

// Runtime-parameterized dimensions so gpt-oss-20b (24 layers, 32 experts) shares helpers cleanly.
struct GptOssRuntimeShape {
    size_t num_layers = GptOssConfig::kNumLayers;
    size_t num_experts = GptOssConfig::kNumExperts;
    size_t top_k = GptOssConfig::kTopK;
    size_t hidden_size = GptOssConfig::kHiddenSize;
    size_t intermediate_size = GptOssConfig::kIntermediateSize;
    size_t vocab_size = GptOssConfig::kVocabSize;
    size_t num_q_heads = GptOssConfig::kNumQHeads;
    size_t num_kv_heads = GptOssConfig::kNumKvHeads;
    size_t head_dim = GptOssConfig::kHeadDim;
    size_t sliding_window = GptOssConfig::kSlidingWindow;
    size_t max_position_embeddings = GptOssConfig::kMaxPositionEmbeddings;
    float rms_norm_eps = GptOssConfig::kRmsNormEps;
    float swiglu_alpha = GptOssConfig::kSwigluAlpha;
    float swiglu_limit = GptOssConfig::kSwigluLimit;

    static constexpr GptOssRuntimeShape gptoss_120b() noexcept {
        return GptOssRuntimeShape{};
    }

    static constexpr GptOssRuntimeShape gptoss_20b() noexcept {
        GptOssRuntimeShape s{};
        s.num_layers = 24;
        s.num_experts = 32;
        return s;
    }
};

static_assert(GptOssConfig::kHiddenSize % GptOssConfig::kMxfp4BlockSize == 0);
static_assert(GptOssConfig::kIntermediateSize % GptOssConfig::kMxfp4BlockSize == 0);
static_assert(GptOssConfig::kHeadDim == 64);
static_assert(GptOssConfig::kGlobalKvPageBytes == 9437184ULL);
static_assert(GptOssConfig::kSwaSlotBytes == 9437184ULL);

// ============================================================================
// Pure-CPU Mathematical Reference Primitives (shared by CPU tests & CUDA init)
// ============================================================================

// OCP MXFP4 E2M1 4-bit nibble -> FP32 value.
inline constexpr float mxfp4_e2m1_to_f32(uint8_t nibble) noexcept {
    constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nibble & 0xFu];
}

// OCP UE8M0 8-bit unsigned exponent-only scale -> FP32 (2^(e - 127)).
// e in [1..254] maps directly to IEEE-754 float32 bits (e << 23).
// e == 0 maps to 2^-127 (subnormal 0x00400000); e == 255 maps to NaN.
inline float mxfp4_ue8m0_to_f32(uint8_t e) noexcept {
    if (e == 0u) {
        return std::bit_cast<float>(uint32_t{0x00400000u});
    }
    if (e == 255u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return std::bit_cast<float>(static_cast<uint32_t>(e) << 23u);
}

// Decode one MXFP4 element at (row, col) from safetensors linear layout:
//   blocks: [rows, cols / 32, 16] U8 (low nibble = even col, high nibble = odd col)
//   scales: [rows, cols / 32] U8 (UE8M0)
inline float mxfp4_dequant_elem(
    const uint8_t* blocks,
    const uint8_t* scales,
    size_t row,
    size_t col,
    size_t cols) noexcept {
    const size_t num_blocks = cols / GptOssConfig::kMxfp4BlockSize;
    const size_t blk = col >> 5;
    const size_t in_blk = col & 31u;
    const size_t byte_idx = (row * num_blocks + blk) * GptOssConfig::kMxfp4BytesPerBlock + (in_blk >> 1);
    const uint8_t packed = blocks[byte_idx];
    const uint8_t nib = (in_blk & 1u) ? static_cast<uint8_t>(packed >> 4u)
                                      : static_cast<uint8_t>(packed & 0xFu);
    const float scale = mxfp4_ue8m0_to_f32(scales[row * num_blocks + blk]);
    return mxfp4_e2m1_to_f32(nib) * scale;
}

// OpenAI gpt-oss clamped SwiGLU activation in FP32:
//   g' = min(gate, limit)                (upper clamp only)
//   u' = clamp(up, -limit, limit)
//   out = (g' * sigmoid(alpha * g')) * (u' + 1.0)
inline float gptoss_swiglu_f32(
    float gate,
    float up,
    float alpha = GptOssConfig::kSwigluAlpha,
    float limit = GptOssConfig::kSwigluLimit) noexcept {
    const float g = (gate > limit) ? limit : gate;
    float u = up;
    if (u > limit) {
        u = limit;
    } else if (u < -limit) {
        u = -limit;
    }
    const float ax = alpha * g;
    float glu = 0.0f;
    if (ax <= -88.0f) {
        glu = 0.0f;
    } else if (ax >= 88.0f) {
        glu = g;
    } else {
        glu = g / (1.0f + std::exp(-ax));
    }
    return glu * (u + 1.0f);
}

// YaRN RoPE precomputed table for head_dim = 64 (32 frequency pairs).
struct GptOssYarnRopeTable {
    std::array<float, GptOssConfig::kHalfHeadDim> inv_freq{};
    float concentration = 1.0f;
};

inline GptOssYarnRopeTable compute_gptoss_yarn_rope(
    double rope_theta = GptOssConfig::kRopeTheta,
    double factor = GptOssConfig::kYarnFactor,
    double original_max_pos = GptOssConfig::kYarnOriginalMaxPos,
    double beta_fast = GptOssConfig::kYarnBetaFast,
    double beta_slow = GptOssConfig::kYarnBetaSlow,
    bool truncate = GptOssConfig::kYarnTruncate) noexcept {
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kDim = static_cast<double>(GptOssConfig::kHeadDim);
    GptOssYarnRopeTable t{};

    if (factor <= 1.0) {
        t.concentration = 1.0f;
        for (size_t i = 0; i < GptOssConfig::kHalfHeadDim; ++i) {
            const double exp_arg = (2.0 * static_cast<double>(i)) / kDim;
            t.inv_freq[i] = static_cast<float>(1.0 / std::pow(rope_theta, exp_arg));
        }
        return t;
    }

    t.concentration = static_cast<float>(0.1 * std::log(factor) + 1.0);
    auto corr_dim = [&](double num_rot) -> double {
        return (kDim * std::log(original_max_pos / (num_rot * 2.0 * kPi))) /
               (2.0 * std::log(rope_theta));
    };
    double low = corr_dim(beta_fast);
    double high = corr_dim(beta_slow);
    if (truncate) {
        low = std::floor(low);
        high = std::ceil(high);
    }
    if (low < 0.0) low = 0.0;
    if (high > kDim - 1.0) high = kDim - 1.0;
    const double span = (high - low > 0.001) ? (high - low) : 0.001;

    for (size_t i = 0; i < GptOssConfig::kHalfHeadDim; ++i) {
        const double exp_arg = (2.0 * static_cast<double>(i)) / kDim;
        const double freq = std::pow(rope_theta, exp_arg);
        const double inv_extrap = 1.0 / freq;
        const double inv_interp = 1.0 / (factor * freq);
        double ramp = (static_cast<double>(i) - low) / span;
        if (ramp < 0.0) ramp = 0.0;
        if (ramp > 1.0) ramp = 1.0;
        // High-frequency dims (i <= low): ramp=0 -> extrapolation (inv_extrap).
        // Low-frequency dims (i >= high): ramp=1 -> interpolation (inv_interp).
        const double inv_f = inv_interp * ramp + inv_extrap * (1.0 - ramp);
        t.inv_freq[i] = static_cast<float>(inv_f);
    }
    return t;
}

} // namespace q4::engine::gptoss
