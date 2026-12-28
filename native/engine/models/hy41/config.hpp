#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace q4::engine::hy41 {

// Core model geometry for Tencent-Hunyuan Hy4.1-flash-INT4 (HYV4FlashForConditionalGeneration).
struct Hy41Config {
    static constexpr size_t kNumLayers = 42;
    static constexpr size_t kFirstDenseLayers = 1;
    static constexpr size_t kNumMoeLayers = 41;
    static constexpr size_t kHiddenSize = 3072;
    static constexpr size_t kVocabSize = 120832;
    static constexpr size_t kMaxContextTokens = 1048576;
    static constexpr size_t kDenseIntermediateSize = 13824;

    // 4-stream Identity Hyper-Connections (iHC).
    static constexpr size_t kHcMult = 4;
    static constexpr size_t kHcFlatDim = kHcMult * kHiddenSize; // 12288
    static constexpr float kHcMagnitude = 2.0f;
    static constexpr float kHcEps = 1.0e-6f;
    static constexpr float kRmsNormEps = 1.0e-5f;

    // MLA + SWA-512 + IndexPool sparse attention.
    static constexpr size_t kNumSparseLayers = 12;
    static constexpr size_t kNumSwaLayers = 30;
    static constexpr size_t kSparseNumHeads = 32;
    static constexpr size_t kSwaNumHeads = 64;
    static constexpr size_t kQLoraRank = 1024;
    static constexpr size_t kKvLoraRank = 512;
    static constexpr size_t kQkNopeHeadDim = 192;
    static constexpr size_t kQkRopeHeadDim = 64;
    static constexpr size_t kQkHeadDim = 256;
    static constexpr size_t kVHeadDim = 256;
    static constexpr size_t kKvCompressedDim = kKvLoraRank + kQkRopeHeadDim; // 576
    static constexpr size_t kSwaWindowSize = 512; // 511 preceding + current
    static constexpr float kRopeThetaSparse = 10000000.0f;
    static constexpr float kRopeThetaSwa = 10000.0f;
    static constexpr std::array<size_t, 3> kMropeSection = {12, 10, 10};

    // IndexPool compressed sparse indexer (12 sparse layers).
    static constexpr size_t kIndexerNumHeads = 16;
    static constexpr size_t kIndexerHeadDim = 128;
    static constexpr size_t kIndexerCompressRatio = 4;
    static constexpr size_t kIndexerGroupTopK = 512;
    static constexpr size_t kIndexerCandidateTopK = 2048; // 511 prior groups * 4 + own group (<=4)

    // LatentMoE (layers 1..41, compressed-tensors INT4 symmetric group_size=128).
    static constexpr size_t kNumRoutedExperts = 512;
    static constexpr size_t kNumSharedExperts = 1;
    static constexpr size_t kTopKExperts = 16;
    static constexpr size_t kRoutedExpertHiddenSize = 1536;
    static constexpr size_t kMoeIntermediateSize = 1536;
    static constexpr size_t kInt4GroupSize = 128;
    static constexpr size_t kInt4PackFactor = 8; // 8x 4-bit nibbles per uint32
    static constexpr size_t kInt4PackedK = kRoutedExpertHiddenSize / kInt4PackFactor; // 192
    static constexpr size_t kInt4ScaleGroups = kRoutedExpertHiddenSize / kInt4GroupSize; // 12
    static constexpr float kRoutedScalingFactor = 3.998f;
    static constexpr float kSwigluLimit = 10.0f;

    // FP8 E4M3 128x128 block quantization.
    static constexpr size_t kFp8BlockSize = 128;

    // Engram N-gram memory lookup (native 16-bit BF16 mmap tables, 0-based layers {1, 11, 21, 31}).
    static constexpr size_t kNumEngramLayers = 4;
    static constexpr size_t kEngramMaxNgram = 3;
    static constexpr size_t kEngramHeadsPerOrder = 8;
    static constexpr size_t kEngramTotalHeads = 16;
    static constexpr size_t kEngramHeadDim = 96;
    static constexpr size_t kEngramEmbedDim = kEngramTotalHeads * kEngramHeadDim; // 1536
    static constexpr size_t kEngramLookupTableSize = 120818;
    static constexpr int32_t kEngramPadId = 120002;
    static constexpr int32_t kEngramCompressedPadId = 91804;
    static constexpr float kEngramBf16Eps = 0.0078125f; // torch.finfo(bfloat16).eps

    // SigLIP2 vision encoder (27-layer ViT + 2x2 perceive adapter).
    static constexpr size_t kVisionNumLayers = 27;
    static constexpr size_t kVisionHiddenSize = 1152;
    static constexpr size_t kVisionIntermediateSize = 4304;
    static constexpr size_t kVisionNumHeads = 16;
    static constexpr size_t kVisionHeadDim = 72;
    static constexpr size_t kVisionPatchSize = 16;
    static constexpr size_t kVisionSpatialMergeSize = 2;
    static constexpr size_t kVisionPosGridSize = 128;
    static constexpr size_t kVisionPosEmbedRows = 16385; // row 0 unused CLS + 128*128 grid
    static constexpr size_t kVisionPerceiveMidDim = 4608; // 1152 * 4
    static constexpr float kVisionLayerNormEps = 1.0e-5f;

    // Special token IDs.
    static constexpr int32_t kBosTokenId = 120000;
    static constexpr int32_t kMiddleTokenId = 120001;
    static constexpr int32_t kPadTokenId = 120002;
    static constexpr int32_t kDflyMaskTokenId = 120009;
    static constexpr int32_t kEosTokenId = 120025;
    static constexpr int32_t kThinkStartTokenId = 120029;
    static constexpr int32_t kThinkEndTokenId = 120030;
    static constexpr int32_t kToolCallStartTokenId = 120033;
    static constexpr int32_t kToolCallEndTokenId = 120034;
    static constexpr int32_t kToolCallsStartTokenId = 120035;
    static constexpr int32_t kToolCallsEndTokenId = 120036;
    static constexpr int32_t kToolResponseStartTokenId = 120037;
    static constexpr int32_t kToolResponseEndTokenId = 120038;
    static constexpr int32_t kReasoningModeTokenId = 120039;
    static constexpr int32_t kArgKeyStartTokenId = 120040;
    static constexpr int32_t kArgKeyEndTokenId = 120041;
    static constexpr int32_t kArgValStartTokenId = 120042;
    static constexpr int32_t kArgValEndTokenId = 120043;
    static constexpr int32_t kImageStartTokenId = 120118;
    static constexpr int32_t kImageEndTokenId = 120119;
    static constexpr int32_t kImagePadTokenId = 120120;
    static constexpr int32_t kImageNewlineTokenId = 120121;
    static constexpr int32_t kVideoStartTokenId = 120122;
    static constexpr int32_t kVideoEndTokenId = 120123;
    static constexpr int32_t kVideoPadTokenId = 120124;

    // DFly2.1 speculative drafter (5 layers, KV-share + Index-share with sparse layers).
    static constexpr size_t kDflyNumLayers = 5;
    static constexpr size_t kDflyIntermediateSize = 9216;
    static constexpr size_t kDflyBlockSize = 8; // 1 anchor + 7 draft slots
    static constexpr size_t kDflyNumDraftSlots = 7;
    static constexpr size_t kDflyLogitCorrectionIntermediate = 3072;
    static constexpr size_t kDflyLogitCorrectionRank = 128;
    static constexpr std::array<size_t, kDflyNumLayers> kDflyTargetLayers = {25, 29, 33, 37, 41};

    // 1 = sliding_attention (SWA-512), 0 = deepseek_sparse_attention (IndexPool global MLA).
    static constexpr std::array<uint8_t, kNumLayers> kSwaPattern = {
        0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1,
        0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0,
    };

    // 0-based layer indices where Engram lookup is applied before iHC attention.
    static constexpr std::array<size_t, kNumEngramLayers> kEngramLayerIndices = {1, 11, 21, 31};

    // Exact PCG64 odd hash multipliers matching HF Transformers PR #50903 / SGLang.
    static constexpr std::array<std::array<int64_t, 3>, kNumEngramLayers> kEngramMultipliers = {{
        {81853575799317LL, 39690085502883LL, 24229915018165LL}, // layer 1 (1-based 2)
        {19457948045719LL, 44729556510419LL, 84779352922315LL}, // layer 11 (1-based 12)
        {72974230057307LL, 21530602121221LL, 55998057243097LL}, // layer 21 (1-based 22)
        {29128509562787LL, 16745155128523LL, 22474588302733LL}, // layer 31 (1-based 32)
    }};

    // Flattened 16-head prime table sizes (8 bigram + 8 trigram) per Engram layer.
    static constexpr std::array<std::array<uint64_t, kEngramTotalHeads>, kNumEngramLayers>
        kEngramHeadPrimes = {{
            // Layer 1 (id=2), total rows = 164,994,380
            {10312007ULL, 10312021ULL, 10312039ULL, 10312069ULL, 10312091ULL, 10312121ULL,
             10312123ULL, 10312147ULL, 10312177ULL, 10312187ULL, 10312207ULL, 10312213ULL,
             10312229ULL, 10312241ULL, 10312249ULL, 10312259ULL},
            // Layer 11 (id=12), total rows = 164,999,008
            {10312277ULL, 10312283ULL, 10312301ULL, 10312343ULL, 10312373ULL, 10312397ULL,
             10312409ULL, 10312453ULL, 10312457ULL, 10312483ULL, 10312507ULL, 10312513ULL,
             10312531ULL, 10312543ULL, 10312567ULL, 10312571ULL},
            // Layer 21 (id=22), total rows = 165,004,086
            {10312613ULL, 10312619ULL, 10312633ULL, 10312657ULL, 10312681ULL, 10312699ULL,
             10312723ULL, 10312747ULL, 10312759ULL, 10312789ULL, 10312811ULL, 10312823ULL,
             10312867ULL, 10312873ULL, 10312889ULL, 10312903ULL},
            // Layer 31 (id=32), total rows = 165,008,942
            {10312909ULL, 10312919ULL, 10312927ULL, 10312957ULL, 10312979ULL, 10313011ULL,
             10313021ULL, 10313057ULL, 10313063ULL, 10313117ULL, 10313123ULL, 10313129ULL,
             10313161ULL, 10313179ULL, 10313189ULL, 10313201ULL},
        }};

    static constexpr bool is_swa_layer(size_t layer_idx) noexcept {
        return layer_idx < kNumLayers && kSwaPattern[layer_idx] != 0;
    }

    static constexpr bool is_sparse_layer(size_t layer_idx) noexcept {
        return layer_idx < kNumLayers && kSwaPattern[layer_idx] == 0;
    }

    static constexpr size_t layer_num_heads(size_t layer_idx) noexcept {
        return is_swa_layer(layer_idx) ? kSwaNumHeads : kSparseNumHeads;
    }

    static constexpr int engram_slot_for_layer(size_t layer_idx) noexcept {
        for (size_t i = 0; i < kNumEngramLayers; ++i) {
            if (kEngramLayerIndices[i] == layer_idx) return static_cast<int>(i);
        }
        return -1;
    }

    static constexpr int sparse_slot_for_layer(size_t layer_idx) noexcept {
        int slot = 0;
        for (size_t i = 0; i < kNumLayers; ++i) {
            if (is_sparse_layer(i)) {
                if (i == layer_idx) return slot;
                ++slot;
            }
        }
        return -1;
    }

    static constexpr int swa_slot_for_layer(size_t layer_idx) noexcept {
        int slot = 0;
        for (size_t i = 0; i < kNumLayers; ++i) {
            if (is_swa_layer(i)) {
                if (i == layer_idx) return slot;
                ++slot;
            }
        }
        return -1;
    }
};

enum class Hy41KvDtype : uint8_t {
    Bf16 = 0, // 512 latent + 64 RoPE in BF16 (1152 B/token/layer)
    Fp8 = 1,  // 512 latent in FP8 E4M3 + scales + 64 RoPE in BF16
};

} // namespace q4::engine::hy41
