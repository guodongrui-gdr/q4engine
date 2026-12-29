#pragma once

#include "engine/core/arena.hpp"
#include "engine/models/qwen4/weights.hpp"
#include "model.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// ============================================================================
// Qwen4-35B-A3B-Dflash2 architectural constants
// Matches <dflash_model_dir>/config.json (RadixArk/SpecForge
// SGLang format v1, DFlash2DraftModel).
// ============================================================================
inline constexpr size_t kDFlash2NumLayers = 5;
inline constexpr size_t kDFlash2HiddenSize = 2048;
inline constexpr size_t kDFlash2IntermediateSize = 6144;
inline constexpr size_t kDFlash2VocabSize = kVocab; // 248320
inline constexpr size_t kDFlash2NumTargetLayers = 5;
inline constexpr size_t kDFlash2TargetFeatureDim = kDFlash2NumTargetLayers * kDFlash2HiddenSize; // 10240

// Config target_layer_ids = [19, 23, 27, 31, 35]; in Qwen4 HC=4, SGLang captures
// at 0-based engine layers val + 1 = {20, 24, 28, 32, 36} immediately after
// layers[i].attn_hyper_connection.mix (block_in [M, 2048] BF16).
inline constexpr std::array<size_t, kDFlash2NumTargetLayers> kDFlash2TargetLayerIds = {
    19, 23, 27, 31, 35};
inline constexpr std::array<size_t, kDFlash2NumTargetLayers> kDFlash2CaptureEngineLayers = {
    20, 24, 28, 32, 36};

inline constexpr size_t kDFlash2NumQHeads = 16;
inline constexpr size_t kDFlash2NumKVHeads = 2;
inline constexpr size_t kDFlash2HeadDim = 128;
inline constexpr size_t kDFlash2QProjRows = kDFlash2NumQHeads * kDFlash2HeadDim; // 2048
inline constexpr size_t kDFlash2KVProjRows = kDFlash2NumKVHeads * kDFlash2HeadDim; // 256
inline constexpr size_t kDFlash2QkvFusedRows = kDFlash2QProjRows + 2u * kDFlash2KVProjRows; // 2560
inline constexpr size_t kDFlash2KvFusedRows = 2u * kDFlash2KVProjRows; // 512
inline constexpr size_t kDFlash2GateUpFusedRows = 2u * kDFlash2IntermediateSize; // 12288

inline constexpr size_t kDFlash2BlockSize = 8;
inline constexpr size_t kDFlash2MaxDraftLen = kDFlash2BlockSize - 1u; // 7
inline constexpr size_t kDFlash2SlidingWindow = 2048;
inline constexpr size_t kDFlash2WindowLeft = kDFlash2SlidingWindow - 1u; // 2047
inline constexpr int32_t kDFlash2MaskTokenId = 248077; // <|MASK|>

inline constexpr size_t kDFlash2ConvKernelSize = 2;
inline constexpr size_t kDFlash2ConvGroupSize = 16;
inline constexpr size_t kDFlash2ConvGroups = kDFlash2HiddenSize / kDFlash2ConvGroupSize; // 128
inline constexpr size_t kDFlash2ConvProjRows =
    2u * kDFlash2ConvKernelSize * kDFlash2ConvGroups; // 512 ([side, tap, group])

inline constexpr size_t kDFlash2SelectorRank = 256;
inline constexpr size_t kDFlash2SelectorTopK = 16;

inline constexpr float kDFlash2RmsEps = 1.0e-6f;
inline constexpr float kDFlash2RopeTheta = 10000000.0f; // 1e7
inline constexpr float kDFlash2OutputMultiplier = 1.0f;
inline constexpr float kDFlash2AttnScale = 0.08838834764831845f; // 128^-0.5

inline constexpr size_t kDFlash2TensorCount = 81;
inline constexpr size_t kDFlash2ExpectedParamCount = 395158784ull;
inline constexpr size_t kDFlash2ExpectedRawWeightBytes = kDFlash2ExpectedParamCount * 2ull; // 790,317,568 B

// Draft-only per-row symmetric W8A16 INT8 LM Head constants (pure FP32 row scales, ZERO E8M0).
// Strictly used ONLY for DFlash2 draft Top-16 proposals; target verify ALWAYS uses BF16 lm_head.
inline constexpr size_t kDFlash2DraftLmHeadW8DataBytes =
    kDFlash2VocabSize * kDFlash2HiddenSize * sizeof(int8_t); // 508,559,360 B (~485.0 MiB)
inline constexpr size_t kDFlash2DraftLmHeadW8ScalesBytes =
    kDFlash2VocabSize * sizeof(float); // 993,280 B (~0.95 MiB)
inline constexpr size_t kDFlash2DraftLmHeadW8TotalBytes =
    ((kDFlash2DraftLmHeadW8DataBytes + 255u) & ~size_t{255u}) +
    ((kDFlash2DraftLmHeadW8ScalesBytes + 255u) & ~size_t{255u}); // 509,552,640 B (~485.95 MiB)

// Draft-only group-wise symmetric W4A16 INT4 LM Head constants (G=128, pure FP32 scales, ZERO E8M0).
// Cuts draft LM Head DRAM reads from 508.6 MB -> 270.2 MB; target verify ALWAYS uses BF16 lm_head.
inline constexpr size_t kDFlash2DraftLmHeadW4GroupSize = 128u;
inline constexpr size_t kDFlash2DraftLmHeadW4GroupsPerRow =
    kDFlash2HiddenSize / kDFlash2DraftLmHeadW4GroupSize; // 16
inline constexpr size_t kDFlash2DraftLmHeadW4PackedCols =
    kDFlash2HiddenSize / 8u; // 256 uint32_t (8 nibbles/word)
inline constexpr size_t kDFlash2DraftLmHeadW4DataBytes =
    kDFlash2VocabSize * kDFlash2DraftLmHeadW4PackedCols * sizeof(uint32_t); // 254,279,680 B
inline constexpr size_t kDFlash2DraftLmHeadW4ScalesBytes =
    kDFlash2VocabSize * kDFlash2DraftLmHeadW4GroupsPerRow * sizeof(float); // 15,892,480 B
inline constexpr size_t kDFlash2DraftLmHeadW4TotalBytes =
    ((kDFlash2DraftLmHeadW4DataBytes + 255u) & ~size_t{255u}) +
    ((kDFlash2DraftLmHeadW4ScalesBytes + 255u) & ~size_t{255u}); // 270,172,160 B (~257.66 MiB / 270.2 MB)

// Draft-only per-row symmetric W8A16 INT8 5-layer linear weights constants (pure FP32 scales, ZERO E8M0).
// Compresses 5 layers x 6 linear projections from 492.8 MB BF16 -> 246.4 MB INT8 (+0.40 MB FP32 scales).
inline constexpr size_t kDFlash2LayerW8LinearElems =
    (kDFlash2QkvFusedRows + kDFlash2HiddenSize + kDFlash2ConvProjRows + kDFlash2ConvProjRows +
     kDFlash2GateUpFusedRows) *
        kDFlash2HiddenSize +
    kDFlash2HiddenSize * kDFlash2IntermediateSize; // 49,283,072
inline constexpr size_t kDFlash2DraftLayersW8DataBytes =
    kDFlash2NumLayers * kDFlash2LayerW8LinearElems * sizeof(int8_t); // 246,415,360 B (246.4 MB)
inline constexpr size_t kDFlash2LayerW8ScaleRows =
    kDFlash2QkvFusedRows + kDFlash2HiddenSize + kDFlash2ConvProjRows + kDFlash2ConvProjRows +
    kDFlash2GateUpFusedRows + kDFlash2HiddenSize; // 19,968

// Verification and the following draft share graph slots. Keep the existing
// 2/4/8 slots and assign one slot per extra stochastic width.
struct DFlash2BatchGraphPlan {
    size_t width;
    int slot;  // -1 requires eager or ragged verification
};

inline constexpr int dflash_batch_bucket_idx(size_t width, int block_size,
                                              bool stochastic) noexcept {
    if (block_size != 2 && block_size != 4 && !(block_size == 8 && width == 2u)) return -1;
    if (width == 2u) return 0;
    if (width == 4u) return 1;
    if (width == 8u) return 2;
    if (stochastic && width >= 5u && width <= 7u) return static_cast<int>(width) - 2;
    return -1;
}

inline constexpr size_t dflash_batch_graph_width(size_t active, bool stochastic) noexcept {
    if (active <= 2u) return 2u;
    if (active <= 4u) return 4u;
    return stochastic ? active : 8u;
}

inline constexpr DFlash2BatchGraphPlan dflash_batch_graph_plan(
    size_t active, int block_size, bool stochastic, bool enabled, size_t ar_bucket) noexcept {
    const DFlash2BatchGraphPlan fallback{active, -1};
    if (!enabled || active < 2u || active > 8u) return fallback;
    const auto width = dflash_batch_graph_width(active, stochastic);
    // GDN、PLE 与 QSA 会预留一个可写的占位空状态。对于贪心校验，
    // 填充后的固化执行图还必须保持与普通逐词生成相同的批大小形状。
    if (width > active + 1u || (!stochastic && width != active && width != ar_bucket)) {
        return fallback;
    }
    const int slot = dflash_batch_bucket_idx(width, block_size, stochastic);
    return slot < 0 ? fallback : DFlash2BatchGraphPlan{width, slot};
}

namespace detail {

// A compact upload invalidates fixed-stride ownership. Unknown rows may
// still contain live page IDs. Only an entirely cleared row is Empty.
enum class DFlashPageRow : uint8_t { Unknown, Empty, Single, Batch };
enum class DFlashPageAction : uint8_t { Reuse, Clear, Upload };

inline constexpr DFlashPageAction dflash_page_action(
    DFlashPageRow cached, DFlashPageRow owner, size_t page_count, bool dirty) noexcept {
    if (page_count == 0) {
        return cached == DFlashPageRow::Empty ? DFlashPageAction::Reuse : DFlashPageAction::Clear;
    }
    return !dirty && cached == owner ? DFlashPageAction::Reuse : DFlashPageAction::Upload;
}

} // namespace detail

// Env toggles for draft-only quantization (target verify ALWAYS remains full BF16).
// Q4_DFLASH_LM_HEAD_W4:
//   0/false/off/no -> W8A16 always (skip W4 alloc)
//   1/true/on/yes  -> (default) allocate BOTH W4 (258 MiB) + W8 (486 MiB); use W4A16 when
//                     params.greedy && params.batch_size <= 2
//                     and W8A16 otherwise (protects stochastic calibration & B>=4 multi-lane AL!)
//   2              -> W4A16 for all greedy & stochastic batch sizes (skip W8 alloc)
inline int dflash2_env_lm_head_w4_mode() noexcept {
    const char* v = std::getenv("Q4_DFLASH_LM_HEAD_W4");
    if (v == nullptr || v[0] == '\0') return 1;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] == '2' && v[1] == '\0') return 2;
    if (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return 0;
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return 0;
    return 1;
}

inline bool dflash2_env_lm_head_w4_enabled() noexcept {
    return dflash2_env_lm_head_w4_mode() > 0;
}

inline constexpr bool dflash2_should_use_w4_lm_head(int w4_mode,
                                                    bool greedy,
                                                    int batch_size) noexcept {
    return (w4_mode >= 2) || (w4_mode == 1 && greedy && batch_size <= 2);
}

// Q4_DFLASH_DRAFT_W8: default 0 (disabled / all BF16);
//   1/true/on/yes -> all 5 layers W8A16 (~246.4 MB, fastest)
//   2             -> layers 1..4 W8A16 + layer 0 BF16 (~295.7 MB, cos~0.995 on blk=8!)
inline int dflash2_env_draft_w8_mode() noexcept {
    const char* v = std::getenv("Q4_DFLASH_DRAFT_W8");
    if (v == nullptr || v[0] == '\0') return 0;
    if (v[0] == '2' && v[1] == '\0') return 2;
    if (v[0] == '1' && v[1] == '\0') return 1;
    if (v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return 1;
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N')) return 1;
    return 0;
}

inline bool dflash2_env_draft_w8_enabled() noexcept {
    return dflash2_env_draft_w8_mode() > 0;
}

// BF16 Draft KV ring buffer bytes per sequence slot:
// 5 layers * 2 (K, V) * 2048 window * 2 KV heads * 128 head_dim * 2 bytes = 10,485,760 B (10 MiB).
inline constexpr size_t kDFlash2KvSlotBytes =
    kDFlash2NumLayers * 2u * kDFlash2SlidingWindow * kDFlash2NumKVHeads * kDFlash2HeadDim * sizeof(uint16_t);
inline constexpr size_t kDFlash2KvHalfSlotElems =
    kDFlash2NumLayers * kDFlash2NumKVHeads * kDFlash2SlidingWindow * kDFlash2HeadDim; // 2,621,440 BF16

// Pre-computed speculative context KV staging layout per candidate token:
// [5 layers, 2 (K, V), 2 KV heads, 128 head_dim] BF16 = 2,560 BF16 (5,120 B; 8 tokens = 40 KB).
inline constexpr size_t kDFlash2PrecommitKvPerTokenElems =
    kDFlash2NumLayers * 2u * kDFlash2NumKVHeads * kDFlash2HeadDim; // 2,560 BF16

// ============================================================================
// Portable BF16 <-> FP32 helpers (dflash2_-prefixed to avoid header collisions)
// ============================================================================
inline constexpr float dflash2_bf16_bits_to_f32(uint16_t raw) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(raw) << 16);
}

inline uint16_t dflash2_f32_to_bf16_bits(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u); // RNE
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float dflash2_round_bf16_f32(float v) noexcept {
    return dflash2_bf16_bits_to_f32(dflash2_f32_to_bf16_bits(v));
}

// ============================================================================
// Pure-CPU checkpoint specs, validation, 256B pool layout, and VRAM budget
// ============================================================================
struct DFlash2LayerOffsets {
    size_t input_layernorm{};          // [2048]
    size_t post_attention_layernorm{}; // [2048]
    size_t qkv_proj{};                 // [2560, 2048] = [q(2048); k(256); v(256)]
    size_t o_proj{};                   // [2048, 2048]
    size_t q_norm{};                   // [128]
    size_t k_norm{};                   // [128]
    size_t attn_conv_base{};           // [2, 2, 2048]
    size_t attn_conv_proj{};           // [512, 2048]
    size_t mlp_conv_base{};            // [2, 2, 2048]
    size_t mlp_conv_proj{};            // [512, 2048]
    size_t mlp_gate_up_proj{};         // [12288, 2048] = [gate(6144); up(6144)]
    size_t mlp_down_proj{};            // [2048, 6144]
};

struct DFlash2WeightPoolLayout {
    size_t total_bf16_bytes{};
    size_t fc_weight{};                 // [2048, 10240]
    size_t hidden_norm{};               // [2048]
    size_t norm{};                      // [2048]
    size_t selector_hidden_proj{};      // [256, 2048]
    size_t selector_pred_codebook{};    // [248320, 256]
    size_t selector_succ_codebook{};    // [248320, 256]
    std::array<DFlash2LayerOffsets, kDFlash2NumLayers> layers{};
};

struct DFlash2Budget {
    size_t weights_bytes{};
    size_t kv_cache_bytes{};
    size_t workspace_bytes{};
    size_t draft_lm_head_w8_bytes{};
    size_t draft_lm_head_w4_bytes{};
    size_t draft_layers_w8_bytes{};

    size_t total_vram_bytes() const noexcept {
        return weights_bytes + kv_cache_bytes + workspace_bytes +
               draft_lm_head_w8_bytes + draft_lm_head_w4_bytes + draft_layers_w8_bytes;
    }
};

// Returns all 81 expected BF16 TensorSpecs for Qwen4-35B-A3B-Dflash2.
std::vector<TensorSpec> expected_dflash2_specs();

// Resolves a directory (containing model.safetensors) or direct .safetensors file path.
std::filesystem::path resolve_dflash2_safetensors_path(const std::filesystem::path& model_path);

// Strictly validates a parsed SafetensorsHeader against all 81 DFlash2 BF16 tensors.
// Rejects missing tensors, unexpected dtypes (including any E8M0/UE8M0), shape/byte mismatches.
ValidationReport validate_dflash2_safetensors_header(const q4::SafetensorsHeader& header);

// Reads and strictly validates model.safetensors header from disk (zero GPU needed).
ValidationReport validate_dflash2_checkpoint(const std::filesystem::path& model_dir);

// Pure-CPU 256B-aligned pool offset planner for DFlash2 weights (fuses qkv_proj & gate_up_proj).
DFlash2WeightPoolLayout plan_dflash2_weight_pool(size_t alignment = kArenaAlignment);

// 纯 CPU 精确规划常驻预提交暂存与临时缓冲区大小（与临时显存池无冲突）。
size_t calculate_dflash2_precommit_bytes(size_t max_batch_size = 1);

// 纯 CPU 精确规划 commit_context_kv + draft_block 所需的临时显存池与预提交缓冲区大小。
size_t calculate_dflash2_workspace_bytes(size_t max_batch_size = 1);

// Pure-CPU exact 256B-aligned pool size for optional draft-only W8A16 5-layer linear weights.
size_t calculate_dflash2_layers_w8_bytes(size_t alignment = kArenaAlignment);

// Pure-CPU exact VRAM budget calculator for DFlash2 weights, Draft KV cache, workspace,
// and optional draft-only quantized LM Head / 5-layer weights.
DFlash2Budget calculate_dflash2_budget(size_t max_kv_slots,
                                       size_t max_batch_size = 1,
                                       bool enable_w8_lm_head = false,
                                       bool enable_w4_lm_head = false,
                                       bool enable_w8_draft_layers = false);

// ============================================================================
// Pure-CPU FP32/BF16 reference implementation (for unit tests & golden parity)
// ============================================================================

// Standard RMSNorm (use_gemma_norm = false):
//   y[t, i] = BF16(FP32(x[t, i]) * rsqrt(mean(FP32(x[t, :])^2) + eps) * FP32(w[i]))
inline void dflash2_rms_norm_cpu(
    std::span<const uint16_t> x,
    std::span<const uint16_t> weight,
    std::span<uint16_t> out,
    size_t num_rows,
    size_t dim,
    float eps = kDFlash2RmsEps) {
    if (dim == 0 || x.size() < num_rows * dim ||
        weight.size() != dim || out.size() < num_rows * dim) {
        throw std::invalid_argument("dflash2_rms_norm_cpu: invalid shapes");
    }
    for (size_t r = 0; r < num_rows; ++r) {
        const size_t base = r * dim;
        float sum_sq = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            const float v = dflash2_bf16_bits_to_f32(x[base + i]);
            sum_sq += v * v;
        }
        const float rstd = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
        for (size_t i = 0; i < dim; ++i) {
            const float v = dflash2_bf16_bits_to_f32(x[base + i]);
            const float w = dflash2_bf16_bits_to_f32(weight[i]);
            out[base + i] = dflash2_f32_to_bf16_bits(v * rstd * w);
        }
    }
}

// NeoX-style RoPE (full rotary, pairs (i, i + D/2), FP32 trig -> BF16).
// x: [num_tokens, num_heads, head_dim] BF16, positions: [num_tokens] int32.
inline void dflash2_rope_neox_cpu(
    std::span<const uint16_t> x,
    std::span<const int32_t> positions,
    std::span<uint16_t> out,
    size_t num_tokens,
    size_t num_heads,
    size_t head_dim = kDFlash2HeadDim,
    float theta = kDFlash2RopeTheta) {
    if (head_dim == 0 || (head_dim % 2u) != 0 ||
        positions.size() < num_tokens ||
        x.size() < num_tokens * num_heads * head_dim ||
        out.size() < num_tokens * num_heads * head_dim) {
        throw std::invalid_argument("dflash2_rope_neox_cpu: invalid shapes");
    }
    const size_t half = head_dim / 2u;
    std::vector<float> inv_freq(half);
    for (size_t i = 0; i < half; ++i) {
        inv_freq[i] = 1.0f / std::pow(theta, static_cast<float>(2u * i) / static_cast<float>(head_dim));
    }
    for (size_t t = 0; t < num_tokens; ++t) {
        const float pf = static_cast<float>(positions[t]);
        for (size_t h = 0; h < num_heads; ++h) {
            const size_t base = (t * num_heads + h) * head_dim;
            for (size_t i = 0; i < half; ++i) {
                const float angle = pf * inv_freq[i];
                const float c = std::cos(angle);
                const float s = std::sin(angle);
                const float x1 = dflash2_bf16_bits_to_f32(x[base + i]);
                const float x2 = dflash2_bf16_bits_to_f32(x[base + half + i]);
                out[base + i] = dflash2_f32_to_bf16_bits(x1 * c - x2 * s);
                out[base + half + i] = dflash2_f32_to_bf16_bits(x2 * c + x1 * s);
            }
        }
    }
}

// Grouped Dynamic Causal Conv (k=2, g=16, strictly block-local within block_size).
// x:     [num_tokens, hidden_size] BF16 (num_tokens = B * block_size)
// delta: [num_tokens, 2 (side), 2 (tap), G] BF16 (full kernel_projection output)
// base:  [2 (side), 2 (tap), hidden_size] BF16
// side:  0 = pre-sublayer (in), 1 = post-sublayer (out).
inline void dflash2_grouped_dynamic_conv_cpu(
    std::span<const uint16_t> x,
    std::span<const uint16_t> delta_both_sides,
    std::span<const uint16_t> base_both_sides,
    std::span<uint16_t> out,
    size_t num_tokens,
    size_t block_size,
    int side,
    size_t hidden_size = kDFlash2HiddenSize,
    size_t group_size = kDFlash2ConvGroupSize) {
    if (block_size == 0 || hidden_size == 0 || group_size == 0 ||
        (hidden_size % group_size) != 0 || (side != 0 && side != 1)) {
        throw std::invalid_argument("dflash2_grouped_dynamic_conv_cpu: invalid config");
    }
    const size_t groups = hidden_size / group_size;
    const size_t delta_row_stride = 2u * 2u * groups;
    if (x.size() < num_tokens * hidden_size ||
        delta_both_sides.size() < num_tokens * delta_row_stride ||
        base_both_sides.size() < 2u * 2u * hidden_size ||
        out.size() < num_tokens * hidden_size) {
        throw std::invalid_argument("dflash2_grouped_dynamic_conv_cpu: invalid shapes");
    }
    const size_t base_s_off = static_cast<size_t>(side) * 2u * hidden_size;
    const size_t delta_s_off = static_cast<size_t>(side) * 2u * groups;
    for (size_t t = 0; t < num_tokens; ++t) {
        const size_t m = t % block_size;
        const size_t x_off = t * hidden_size;
        const size_t d_off = t * delta_row_stride + delta_s_off;
        for (size_t c = 0; c < hidden_size; ++c) {
            const size_t g = c / group_size;
            const float c0 = dflash2_bf16_bits_to_f32(base_both_sides[base_s_off + c]) +
                             dflash2_bf16_bits_to_f32(delta_both_sides[d_off + g]);
            float acc = c0 * dflash2_bf16_bits_to_f32(x[x_off + c]);
            if (m >= 1u) {
                const float c1 = dflash2_bf16_bits_to_f32(base_both_sides[base_s_off + hidden_size + c]) +
                                 dflash2_bf16_bits_to_f32(delta_both_sides[d_off + groups + g]);
                acc += c1 * dflash2_bf16_bits_to_f32(x[(t - 1u) * hidden_size + c]);
            }
            out[x_off + c] = dflash2_f32_to_bf16_bits(acc);
        }
    }
}

// Pure-CPU linear projection: Y[M, N] = X[M, K] @ W[N, K]^T (FP32 accum -> BF16).
inline void dflash2_linear_bf16_cpu(
    std::span<const uint16_t> x,
    std::span<const uint16_t> w,
    std::span<uint16_t> y,
    size_t m,
    size_t n,
    size_t k) {
    if (x.size() < m * k || w.size() < n * k || y.size() < m * n) {
        throw std::invalid_argument("dflash2_linear_bf16_cpu: invalid shapes");
    }
    for (size_t row = 0; row < m; ++row) {
        const size_t x_off = row * k;
        const size_t y_off = row * n;
        for (size_t col = 0; col < n; ++col) {
            const size_t w_off = col * k;
            float acc = 0.0f;
            for (size_t kk = 0; kk < k; ++kk) {
                acc += dflash2_bf16_bits_to_f32(x[x_off + kk]) *
                       dflash2_bf16_bits_to_f32(w[w_off + kk]);
            }
            y[y_off + col] = dflash2_f32_to_bf16_bits(acc);
        }
    }
}

// Pure-CPU causal sliding-window GQA attention over ring-buffered context KV + block self-KV.
// - q:         [block_size, num_q_heads, head_dim] BF16
// - k_self:    [block_size, num_kv_heads, head_dim] BF16
// - v_self:    [block_size, num_kv_heads, head_dim] BF16
// - k_ring:    [num_kv_heads, window_size, head_dim] BF16 (indexed by k_pos % window_size)
// - v_ring:    [num_kv_heads, window_size, head_dim] BF16
// - prefix_len: committed context length P (context keys live at positions [kv_valid_start, P - 1])
// - out:       [block_size, num_q_heads * head_dim] BF16
inline void dflash2_sliding_gqa_cpu(
    std::span<const uint16_t> q,
    std::span<const uint16_t> k_self,
    std::span<const uint16_t> v_self,
    std::span<const uint16_t> k_ring,
    std::span<const uint16_t> v_ring,
    std::span<uint16_t> out,
    size_t block_size,
    int32_t prefix_len,
    int32_t kv_valid_start = 0,
    size_t num_q_heads = kDFlash2NumQHeads,
    size_t num_kv_heads = kDFlash2NumKVHeads,
    size_t head_dim = kDFlash2HeadDim,
    size_t window_size = kDFlash2SlidingWindow) {
    if (block_size == 0 || num_q_heads == 0 || num_kv_heads == 0 ||
        (num_q_heads % num_kv_heads) != 0 || head_dim == 0 || window_size == 0 ||
        prefix_len < 0 || kv_valid_start < 0) {
        throw std::invalid_argument("dflash2_sliding_gqa_cpu: invalid config");
    }
    const size_t gqa_group = num_q_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int32_t w_left = static_cast<int32_t>(window_size - 1u);
    std::vector<float> acc(head_dim);

    for (size_t m = 0; m < block_size; ++m) {
        const int32_t q_pos = prefix_len + static_cast<int32_t>(m);
        const int32_t ctx_start = std::max(kv_valid_start, std::max<int32_t>(0, q_pos - w_left));
        const int32_t ctx_end = prefix_len; // exclusive
        for (size_t qh = 0; qh < num_q_heads; ++qh) {
            const size_t kvh = qh / gqa_group;
            const size_t q_off = (m * num_q_heads + qh) * head_dim;
            float max_s = -std::numeric_limits<float>::infinity();
            float sum_l = 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);

            auto attend_kv = [&](const uint16_t* k_ptr, const uint16_t* v_ptr) {
                float dot = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    dot += dflash2_bf16_bits_to_f32(q[q_off + d]) *
                           dflash2_bf16_bits_to_f32(k_ptr[d]);
                }
                const float s = dot * scale;
                const float new_m = std::fmax(max_s, s);
                const float alpha = std::exp(max_s - new_m);
                const float p = std::exp(s - new_m);
                sum_l = sum_l * alpha + p;
                max_s = new_m;
                for (size_t d = 0; d < head_dim; ++d) {
                    acc[d] = acc[d] * alpha + p * dflash2_bf16_bits_to_f32(v_ptr[d]);
                }
            };

            // 1. Cached target context KV in [ctx_start, prefix_len - 1]
            for (int32_t kp = ctx_start; kp < ctx_end; ++kp) {
                const size_t ring_idx = static_cast<size_t>(kp) % window_size;
                const size_t kv_off = (kvh * window_size + ring_idx) * head_dim;
                attend_kv(k_ring.data() + kv_off, v_ring.data() + kv_off);
            }
            // 2. Transient block self-KV in [0..m] (strictly causal)
            for (size_t j = 0; j <= m; ++j) {
                const int32_t kp = prefix_len + static_cast<int32_t>(j);
                if (q_pos - kp <= w_left) {
                    const size_t kv_off = (j * num_kv_heads + kvh) * head_dim;
                    attend_kv(k_self.data() + kv_off, v_self.data() + kv_off);
                }
            }

            const float inv_l = (sum_l > 0.0f) ? (1.0f / sum_l) : 0.0f;
            const size_t out_off = (m * num_q_heads + qh) * head_dim;
            for (size_t d = 0; d < head_dim; ++d) {
                out[out_off + d] = dflash2_f32_to_bf16_bits(acc[d] * inv_l);
            }
        }
    }
}

// Pure-CPU reference for draft-only per-row symmetric W8A16 INT8 lm_head quantization:
//   scale[r] = amax(|w[r, :]|) / 127.0f (pure FP32, ZERO E8M0)
//   q[r, k]  = round(clamp(w[r, k] / scale[r], -127, 127)) stored as int8_t.
inline void dflash2_quantize_lm_head_w8_cpu(
    std::span<const uint16_t> w_bf16,
    std::span<int8_t> out_w8,
    std::span<float> out_scales,
    size_t n,
    size_t k) {
    if (n == 0 || k == 0 ||
        w_bf16.size() < n * k ||
        out_w8.size() < n * k ||
        out_scales.size() < n) {
        throw std::invalid_argument("dflash2_quantize_lm_head_w8_cpu: invalid shapes");
    }
    for (size_t r = 0; r < n; ++r) {
        const size_t base = r * k;
        float amax = 0.0f;
        for (size_t j = 0; j < k; ++j) {
            const float av = std::fabs(dflash2_bf16_bits_to_f32(w_bf16[base + j]));
            if (av > amax) amax = av;
        }
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        out_scales[r] = scale;
        for (size_t j = 0; j < k; ++j) {
            const float v = dflash2_bf16_bits_to_f32(w_bf16[base + j]);
            const int q = static_cast<int>(std::lrintf(std::clamp(v * inv_s, -127.0f, 127.0f)));
            out_w8[base + j] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
    }
}

// Pure-CPU reference for draft-only W8A16 INT8 lm_head Top-K (strict FP32 accumulation,
// per-row FP32 scale applied after K-reduction, BF16-rounded logit comparison, lower-ID tie-break).
inline void dflash2_lm_head_w8_topk_cpu(
    std::span<const uint16_t> x_bf16,
    std::span<const int8_t> w_i8,
    std::span<const float> w_scales,
    std::span<float> out_vals,
    std::span<int32_t> out_ids,
    size_t m,
    size_t n,
    size_t k,
    size_t top_k = kDFlash2SelectorTopK) {
    if (m == 0 || n == 0 || k == 0 || top_k == 0 || top_k > n ||
        x_bf16.size() < m * k ||
        w_i8.size() < n * k ||
        w_scales.size() < n ||
        out_vals.size() < m * top_k ||
        out_ids.size() < m * top_k) {
        throw std::invalid_argument("dflash2_lm_head_w8_topk_cpu: invalid shapes");
    }
    struct Cand {
        float val;
        int32_t id;
    };
    auto better = [](const Cand& a, const Cand& b) noexcept {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    std::vector<Cand> buf(top_k);
    for (size_t row = 0; row < m; ++row) {
        const size_t x_off = row * k;
        size_t count = 0;
        for (size_t col = 0; col < n; ++col) {
            const size_t w_off = col * k;
            float acc = 0.0f;
            for (size_t kk = 0; kk < k; ++kk) {
                acc += dflash2_bf16_bits_to_f32(x_bf16[x_off + kk]) *
                       static_cast<float>(w_i8[w_off + kk]);
            }
            const Cand cand{dflash2_round_bf16_f32(acc * w_scales[col]),
                            static_cast<int32_t>(col)};
            if (count < top_k) {
                buf[count++] = cand;
                for (size_t i = count - 1u; i > 0u && better(buf[i], buf[i - 1u]); --i) {
                    std::swap(buf[i], buf[i - 1u]);
                }
            } else if (better(cand, buf[top_k - 1u])) {
                buf[top_k - 1u] = cand;
                for (size_t i = top_k - 1u; i > 0u && better(buf[i], buf[i - 1u]); --i) {
                    std::swap(buf[i], buf[i - 1u]);
                }
            }
        }
        for (size_t c = 0; c < top_k; ++c) {
            out_vals[row * top_k + c] = buf[c].val;
            out_ids[row * top_k + c] = buf[c].id;
        }
    }
}

// Pure-CPU reference for draft-only group-wise symmetric W4A16 INT4 lm_head quantization
// (G=128, pure FP32 group scales, ZERO E8M0):
//   scale[r, g] = amax(|w[r, g*128 .. g*128+127]|) / 7.0f
//   q = round(clamp(w / scale, -7, 7)) in [-7..7], stored offset-by-8 as u = q + 8 in [1..15],
//   8 nibbles packed little-endian per uint32_t ((u_i & 0xF) << (i * 4)).
inline void dflash2_quantize_lm_head_w4_cpu(
    std::span<const uint16_t> w_bf16,
    std::span<uint32_t> out_packed,
    std::span<float> out_scales,
    size_t n,
    size_t k) {
    constexpr size_t kG = kDFlash2DraftLmHeadW4GroupSize; // 128
    if (n == 0 || k == 0 || (k % kG) != 0u ||
        w_bf16.size() < n * k ||
        out_packed.size() < n * (k / 8u) ||
        out_scales.size() < n * (k / kG)) {
        throw std::invalid_argument("dflash2_quantize_lm_head_w4_cpu: invalid shapes");
    }
    const size_t groups_per_row = k / kG;
    const size_t words_per_row = k / 8u;
    for (size_t r = 0; r < n; ++r) {
        for (size_t g = 0; g < groups_per_row; ++g) {
            const size_t base = r * k + g * kG;
            float amax = 0.0f;
            for (size_t j = 0; j < kG; ++j) {
                const float av = std::fabs(dflash2_bf16_bits_to_f32(w_bf16[base + j]));
                if (av > amax) amax = av;
            }
            const float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            const float inv_s = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            out_scales[r * groups_per_row + g] = scale;
            for (size_t w = 0; w < kG / 8u; ++w) {
                uint32_t packed = 0u;
                for (size_t i = 0; i < 8u; ++i) {
                    const float v = dflash2_bf16_bits_to_f32(w_bf16[base + w * 8u + i]);
                    const int q = std::clamp(
                        static_cast<int>(std::lrintf(std::clamp(v * inv_s, -7.0f, 7.0f))),
                        -7, 7);
                    const uint32_t u = static_cast<uint32_t>(q + 8);
                    packed |= (u & 0xFu) << (i * 4u);
                }
                out_packed[r * words_per_row + g * (kG / 8u) + w] = packed;
            }
        }
    }
}

// Pure-CPU reference for draft-only W4A16 INT4 lm_head Top-K (G=128 pure FP32 group scales,
// strict FP32 accumulation per group + FMA across groups, BF16-rounded logit comparison,
// lower-ID tie-break).
inline void dflash2_lm_head_w4_topk_cpu(
    std::span<const uint16_t> x_bf16,
    std::span<const uint32_t> w_packed,
    std::span<const float> w_scales,
    std::span<float> out_vals,
    std::span<int32_t> out_ids,
    size_t m,
    size_t n,
    size_t k,
    size_t top_k = kDFlash2SelectorTopK) {
    constexpr size_t kG = kDFlash2DraftLmHeadW4GroupSize; // 128
    if (m == 0 || n == 0 || k == 0 || (k % kG) != 0u || top_k == 0 || top_k > n ||
        x_bf16.size() < m * k ||
        w_packed.size() < n * (k / 8u) ||
        w_scales.size() < n * (k / kG) ||
        out_vals.size() < m * top_k ||
        out_ids.size() < m * top_k) {
        throw std::invalid_argument("dflash2_lm_head_w4_topk_cpu: invalid shapes");
    }
    struct Cand {
        float val;
        int32_t id;
    };
    auto better = [](const Cand& a, const Cand& b) noexcept {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    const size_t groups_per_row = k / kG;
    const size_t words_per_row = k / 8u;
    std::vector<Cand> buf(top_k);
    for (size_t row = 0; row < m; ++row) {
        const size_t x_off = row * k;
        size_t count = 0;
        for (size_t col = 0; col < n; ++col) {
            float acc = 0.0f;
            for (size_t g = 0; g < groups_per_row; ++g) {
                float dg = 0.0f;
                const size_t w_base = col * words_per_row + g * (kG / 8u);
                const size_t xg_base = x_off + g * kG;
                for (size_t w = 0; w < kG / 8u; ++w) {
                    const uint32_t packed = w_packed[w_base + w];
                    for (size_t i = 0; i < 8u; ++i) {
                        const int q = static_cast<int>((packed >> (i * 4u)) & 0xFu) - 8;
                        dg += dflash2_bf16_bits_to_f32(x_bf16[xg_base + w * 8u + i]) *
                              static_cast<float>(q);
                    }
                }
                acc = std::fmaf(dg, w_scales[col * groups_per_row + g], acc);
            }
            const Cand cand{dflash2_round_bf16_f32(acc), static_cast<int32_t>(col)};
            if (count < top_k) {
                buf[count++] = cand;
                for (size_t i = count - 1u; i > 0u && better(buf[i], buf[i - 1u]); --i) {
                    std::swap(buf[i], buf[i - 1u]);
                }
            } else if (better(cand, buf[top_k - 1u])) {
                buf[top_k - 1u] = cand;
                for (size_t i = top_k - 1u; i > 0u && better(buf[i], buf[i - 1u]); --i) {
                    std::swap(buf[i], buf[i - 1u]);
                }
            }
        }
        for (size_t c = 0; c < top_k; ++c) {
            out_vals[row * top_k + c] = buf[c].val;
            out_ids[row * top_k + c] = buf[c].id;
        }
    }
}

// RequestRng draws on a 2^-53 grid. Round draft CDF endpoints to a
// 2^-24 subgrid so each interval width is exactly representable in FP32.
// Both the selector and verifier use these widths. Never round target p.
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
void dflash2_align_draft_cdf(double* probs, size_t n) noexcept {
    constexpr int scale = 1 << 24;
    double cdf = 0.0;
    int prev = 0;
    size_t last = 0;
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (size_t c = 0; c < n; ++c) {
        const double p = probs[c];
        if (!(p > 0.0)) {
            probs[c] = 0.0;
            continue;
        }
        last = c;
        cdf += p;
        const double scaled = cdf < 1.0 ? cdf * scale : scale;
        const int base = static_cast<int>(scaled);
        const int next = base + (scaled - base >= 0.5);
        probs[c] = (next - prev) * 0x1p-24;
        prev = next;
    }
    // Close the final interval without reviving a masked tail.
    if (prev < scale && n) probs[last] += (scale - prev) * 0x1p-24;
}

// Pure-CPU Low-Rank Candidate Selector (rank R=256, top_k K=16) for one sequence.
// - hp:            [gamma, R] BF16 (= pred_hidden @ hidden_projection.T)
// - cand_ids:      [gamma, K] int32 (sorted Top-K candidate token IDs per slot)
// - unary_vals:    [gamma, K] FP32  (corresponding unary logits)
// - pred_codebook: [vocab, R] BF16
// - succ_codebook: [vocab, R] BF16
// - anchor_id:     initial prev_tok
// - greedy:        if true (or temp <= 0), argmax + one-hot q; else softmax(score / max(T, 1e-5))
//                  with optional nucleus top_p truncation + draw
// - uniforms:      [gamma] in [0, 1) (required only when !greedy && temp > 0)
// - out_draft_ids: [gamma] int32
// - out_probs:     optional [gamma, K] FP32 (empty span to skip)
// - top_p:         optional nucleus threshold in (0, 1); >= 1.0 or <= 0.0 disables truncation
// - out_expected_accept: optional scalar receiving expected accepted draft count in [0, gamma]
inline void dflash2_candidate_selector_cpu(
    std::span<const uint16_t> hp,
    std::span<const int32_t> cand_ids,
    std::span<const float> unary_vals,
    std::span<const uint16_t> pred_codebook,
    std::span<const uint16_t> succ_codebook,
    int32_t anchor_id,
    size_t gamma,
    bool greedy,
    float temperature,
    std::span<const double> uniforms,
    std::span<int32_t> out_draft_ids,
    std::span<float> out_probs,
    size_t vocab_size = kDFlash2VocabSize,
    size_t rank = kDFlash2SelectorRank,
    size_t top_k = kDFlash2SelectorTopK,
    float top_p = 1.0f,
    float* out_expected_accept = nullptr) {
    if (gamma == 0 || rank == 0 || top_k == 0 || vocab_size == 0 ||
        hp.size() < gamma * rank ||
        cand_ids.size() < gamma * top_k ||
        unary_vals.size() < gamma * top_k ||
        pred_codebook.size() < vocab_size * rank ||
        succ_codebook.size() < vocab_size * rank ||
        out_draft_ids.size() < gamma ||
        (!out_probs.empty() && out_probs.size() < gamma * top_k)) {
        throw std::invalid_argument("dflash2_candidate_selector_cpu: invalid shapes");
    }
    const bool use_greedy = greedy || !(temperature > 0.0f);
    if (!use_greedy && uniforms.size() < gamma) {
        throw std::invalid_argument("dflash2_candidate_selector_cpu: missing uniforms");
    }
    if (anchor_id < 0 || static_cast<size_t>(anchor_id) >= vocab_size) {
        throw std::out_of_range("dflash2_candidate_selector_cpu: anchor_id out of range");
    }

    std::vector<float> ctx(rank);
    std::vector<float> scores(top_k);
    std::vector<double> probs(top_k);
    std::vector<size_t> order(top_k);
    int32_t prev_tok = anchor_id;
    double running_prod = 1.0;
    double exp_acc = 0.0;

    for (size_t e = 0; e < gamma; ++e) {
        const size_t p_off = static_cast<size_t>(prev_tok) * rank;
        const size_t h_off = e * rank;
        for (size_t r = 0; r < rank; ++r) {
            // Exact match to PyTorch: (pred_cb[prev_tok] * hp[e]) in BF16, then .float()
            const float prod = dflash2_bf16_bits_to_f32(pred_codebook[p_off + r]) *
                               dflash2_bf16_bits_to_f32(hp[h_off + r]);
            ctx[r] = dflash2_round_bf16_f32(prod);
        }
        for (size_t c = 0; c < top_k; ++c) {
            const int32_t cid = cand_ids[e * top_k + c];
            if (cid < 0 || static_cast<size_t>(cid) >= vocab_size) {
                throw std::out_of_range("dflash2_candidate_selector_cpu: cand_id out of range");
            }
            const size_t s_off = static_cast<size_t>(cid) * rank;
            float dot = 0.0f;
            for (size_t r = 0; r < rank; ++r) {
                dot += ctx[r] * dflash2_bf16_bits_to_f32(succ_codebook[s_off + r]);
            }
            scores[c] = unary_vals[e * top_k + c] + dflash2_round_bf16_f32(dot);
        }

        size_t chosen = 0;
        double step_conf = 0.0;
        if (use_greedy) {
            float best = scores[0];
            for (size_t c = 1; c < top_k; ++c) {
                if (scores[c] > best) {
                    best = scores[c];
                    chosen = c;
                }
            }
            if (!out_probs.empty()) {
                for (size_t c = 0; c < top_k; ++c) {
                    out_probs[e * top_k + c] = (c == chosen) ? 1.0f : 0.0f;
                }
            }
            if (out_expected_accept != nullptr) {
                double sum_e = 0.0;
                for (size_t c = 0; c < top_k; ++c) {
                    sum_e += std::exp(static_cast<double>(scores[c]) - static_cast<double>(best));
                }
                step_conf = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
            }
        } else {
            const double inv_t = 1.0 / static_cast<double>(std::fmax(temperature, 1.0e-5f));
            double max_sc = static_cast<double>(scores[0]);
            for (size_t c = 1; c < top_k; ++c) {
                max_sc = std::fmax(max_sc, static_cast<double>(scores[c]));
            }
            double sum_p = 0.0;
            for (size_t c = 0; c < top_k; ++c) {
                probs[c] = std::exp((static_cast<double>(scores[c]) - max_sc) * inv_t);
                sum_p += probs[c];
            }
            const double inv_sum = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
            for (size_t c = 0; c < top_k; ++c) {
                probs[c] *= inv_sum;
            }
            // Optional nucleus top_p truncation (matches @spec #52: descending score/prob, tie-break lower c).
            if (top_p > 0.0f && top_p < 1.0f) {
                for (size_t c = 0; c < top_k; ++c) order[c] = c;
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    if (probs[a] != probs[b]) return probs[a] > probs[b];
                    return a < b;
                });
                double cum = 0.0;
                double kept = 0.0;
                for (size_t k_i = 0; k_i < top_k; ++k_i) {
                    const size_t idx = order[k_i];
                    if (k_i == 0u || cum < static_cast<double>(top_p)) {
                        cum += probs[idx];
                        kept += probs[idx];
                    } else {
                        probs[idx] = 0.0;
                    }
                }
                if (kept > 0.0) {
                    const double inv_kept = 1.0 / kept;
                    for (size_t c = 0; c < top_k; ++c) probs[c] *= inv_kept;
                }
            }
            dflash2_align_draft_cdf(probs.data(), top_k);
            if (!out_probs.empty()) {
                for (size_t c = 0; c < top_k; ++c) {
                    out_probs[e * top_k + c] = static_cast<float>(probs[c]);
                }
            }
            double u = uniforms[e];
            if (std::isnan(u) || u < 0.0) u = 0.0;
            if (u >= 1.0) u = std::nextafter(1.0, 0.0);
            double cdf = 0.0;
            size_t last_nz = 0;
            chosen = top_k;
            for (size_t c = 0; c < top_k; ++c) {
                if (probs[c] > 0.0) {
                    last_nz = c;
                    cdf += probs[c];
                    if (u < cdf) {
                        chosen = c;
                        break;
                    }
                }
            }
            if (chosen >= top_k) chosen = last_nz;
            step_conf = probs[chosen];
        }

        if (out_expected_accept != nullptr) {
            running_prod *= step_conf;
            exp_acc += running_prod;
        }
        prev_tok = cand_ids[e * top_k + chosen];
        out_draft_ids[e] = prev_tok;
    }
    if (out_expected_accept != nullptr) {
        *out_expected_accept = static_cast<float>(exp_acc);
    }
}

// Estimated SM120 B=1 verify latencies in milliseconds for the dynamic router
// (Q4_DFLASH_TREE=3): Lin4 (M=4) vs Tree 2x4 (M=8) vs Lin8 (M=8).
inline constexpr float kDFlashRouter3StepMsLin4 = 5.95f;
inline constexpr float kDFlashRouter3StepMsTree = 6.95f;
inline constexpr float kDFlashRouter3StepMsLin8 = 7.15f;

enum class DFlashRouter3Mode : int32_t {
    Lin4 = 0,    // M=4 linear blk=4 (lowest step cost when p_b0 & chain tail are weak)
    Tree2x4 = 1, // M=8 2-branch tree (2 x blk=4, wins on high-entropy 2-way splits)
    Lin8 = 2,    // M=8 linear blk=8 (wins when chain tail e=3..6 outweighs Branch B)
};

// Pure-CPU 3-way throughput-maximizing router:
// Given per-step expected accepted drafts (E_lin4, E_tree, E_lin8) from a single
// blk=8 tree2 selector pass and optional calibration multiplier `cal_ratio`,
// selects argmax((1 + cal * E_mode) / T_mode).
inline DFlashRouter3Mode select_dflash_router3_mode(
    float e_lin4,
    float e_tree,
    float e_lin8,
    float cal_ratio = 1.0f,
    float t_lin4 = kDFlashRouter3StepMsLin4,
    float t_tree = kDFlashRouter3StepMsTree,
    float t_lin8 = kDFlashRouter3StepMsLin8) noexcept {
    const float c = (cal_ratio > 0.0f) ? cal_ratio : 1.0f;
    const float s_lin4 = (1.0f + c * (e_lin4 > 0.0f ? e_lin4 : 0.0f)) / t_lin4;
    const float s_tree = (1.0f + c * (e_tree > 0.0f ? e_tree : 0.0f)) / t_tree;
    const float s_lin8 = (e_lin8 >= 0.0f) ? ((1.0f + c * e_lin8) / t_lin8) : -1.0f;
    if (s_lin8 >= s_tree && s_lin8 >= s_lin4) return DFlashRouter3Mode::Lin8;
    if (s_tree >= s_lin4) return DFlashRouter3Mode::Tree2x4;
    return DFlashRouter3Mode::Lin4;
}

// Pure-CPU 2-Branch Low-Rank Candidate Selector (B=1, rank R=256, top_k K=16).
// Emits two branches sharing the same anchor token and Top-K unary candidate sets:
// - At slot e = 0:
//     * Greedy: Branch A picks argmax score (tie-break lower c), Branch B picks 2nd-highest
//       distinct candidate (c != chosen_a).
//     * Stochastic: Branch A draws a0 ~ q_A[0] (softmax + optional top_p); Branch B draws
//       b0 ~ q_B[0] WITHOUT replacement. Exclude a0, renormalize the remaining
//       q_A[0] and align its CDF again (falling back to one-hot on 2nd-highest raw score if
//       q_A[0] puts mass 1 on a0). Strictly preserves lossless SpecInfer step-0 verification.
// - At slots e = 1..gamma-1 (or 1..min(gamma,3)-1 for Branch B when out_router_metrics != nullptr):
//     * Branch A and Branch B each run independent bigram selector walks from a0 and b0.
// - Optional out_router_metrics[3]: receives {E_lin4 (A:0..2), E_tree (A:0..2 + B:0..2), E_lin8 (A:0..gamma-1)}.
inline void dflash2_candidate_selector_tree2_cpu(
    std::span<const uint16_t> hp,
    std::span<const int32_t> cand_ids,
    std::span<const float> unary_vals,
    std::span<const uint16_t> pred_codebook,
    std::span<const uint16_t> succ_codebook,
    int32_t anchor_id,
    size_t gamma,
    bool greedy,
    float temperature,
    std::span<const double> uniforms_a,
    std::span<const double> uniforms_b,
    std::span<int32_t> out_draft_ids_a,
    std::span<int32_t> out_draft_ids_b,
    std::span<float> out_probs_a,
    std::span<float> out_probs_b,
    size_t vocab_size = kDFlash2VocabSize,
    size_t rank = kDFlash2SelectorRank,
    size_t top_k = kDFlash2SelectorTopK,
    float top_p = 1.0f,
    float* out_expected_accept = nullptr,
    float* out_router_metrics = nullptr) {
    const size_t gamma_b = (out_router_metrics != nullptr && gamma > 3u) ? 3u : gamma;
    if (gamma == 0 || rank == 0 || top_k < 2u || vocab_size == 0 ||
        hp.size() < gamma * rank ||
        cand_ids.size() < gamma * top_k ||
        unary_vals.size() < gamma * top_k ||
        pred_codebook.size() < vocab_size * rank ||
        succ_codebook.size() < vocab_size * rank ||
        out_draft_ids_a.size() < gamma ||
        out_draft_ids_b.size() < gamma_b ||
        (!out_probs_a.empty() && out_probs_a.size() < gamma * top_k) ||
        (!out_probs_b.empty() && out_probs_b.size() < gamma_b * top_k)) {
        throw std::invalid_argument("dflash2_candidate_selector_tree2_cpu: invalid shapes");
    }
    const bool use_greedy = greedy || !(temperature > 0.0f);
    if (!use_greedy && (uniforms_a.size() < gamma || uniforms_b.size() < gamma_b)) {
        throw std::invalid_argument("dflash2_candidate_selector_tree2_cpu: missing uniforms");
    }
    if (anchor_id < 0 || static_cast<size_t>(anchor_id) >= vocab_size) {
        throw std::out_of_range("dflash2_candidate_selector_tree2_cpu: anchor_id out of range");
    }

    std::vector<float> ctx(rank);
    std::vector<float> scores(top_k);
    std::vector<double> probs(top_k);
    std::vector<size_t> order(top_k);

    auto compute_scores = [&](size_t e, int32_t prev_tok) {
        const size_t p_off = static_cast<size_t>(prev_tok) * rank;
        const size_t h_off = e * rank;
        for (size_t r = 0; r < rank; ++r) {
            const float prod = dflash2_bf16_bits_to_f32(pred_codebook[p_off + r]) *
                               dflash2_bf16_bits_to_f32(hp[h_off + r]);
            ctx[r] = dflash2_round_bf16_f32(prod);
        }
        for (size_t c = 0; c < top_k; ++c) {
            const int32_t cid = cand_ids[e * top_k + c];
            if (cid < 0 || static_cast<size_t>(cid) >= vocab_size) {
                throw std::out_of_range("dflash2_candidate_selector_tree2_cpu: cand_id out of range");
            }
            const size_t s_off = static_cast<size_t>(cid) * rank;
            float dot = 0.0f;
            for (size_t r = 0; r < rank; ++r) {
                dot += ctx[r] * dflash2_bf16_bits_to_f32(succ_codebook[s_off + r]);
            }
            scores[c] = unary_vals[e * top_k + c] + dflash2_round_bf16_f32(dot);
        }
    };

    auto compute_softmax_top_p = [&]() {
        const double inv_t = 1.0 / static_cast<double>(std::fmax(temperature, 1.0e-5f));
        double max_sc = static_cast<double>(scores[0]);
        for (size_t c = 1; c < top_k; ++c) max_sc = std::fmax(max_sc, static_cast<double>(scores[c]));
        double sum_p = 0.0;
        for (size_t c = 0; c < top_k; ++c) {
            probs[c] = std::exp((static_cast<double>(scores[c]) - max_sc) * inv_t);
            sum_p += probs[c];
        }
        const double inv_sum = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
        for (size_t c = 0; c < top_k; ++c) probs[c] *= inv_sum;

        if (top_p > 0.0f && top_p < 1.0f) {
            for (size_t c = 0; c < top_k; ++c) order[c] = c;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (probs[a] != probs[b]) return probs[a] > probs[b];
                return a < b;
            });
            double cum = 0.0;
            double kept = 0.0;
            for (size_t k_i = 0; k_i < top_k; ++k_i) {
                const size_t idx = order[k_i];
                if (k_i == 0u || cum < static_cast<double>(top_p)) {
                    cum += probs[idx];
                    kept += probs[idx];
                } else {
                    probs[idx] = 0.0;
                }
            }
            if (kept > 0.0) {
                const double inv_kept = 1.0 / kept;
                for (size_t c = 0; c < top_k; ++c) probs[c] *= inv_kept;
            }
        }
        dflash2_align_draft_cdf(probs.data(), top_k);
    };

    auto sample_from_probs = [&](double u_raw) -> size_t {
        double u = u_raw;
        if (std::isnan(u) || u < 0.0) u = 0.0;
        if (u >= 1.0) u = std::nextafter(1.0, 0.0);
        double cdf = 0.0;
        size_t last_nz = 0;
        for (size_t c = 0; c < top_k; ++c) {
            if (probs[c] > 0.0) {
                last_nz = c;
                cdf += probs[c];
                if (u < cdf) return c;
            }
        }
        return last_nz;
    };

    auto argmax_excluding = [&](size_t excl) -> size_t {
        size_t best_c = (excl == 0u) ? 1u : 0u;
        float best_v = scores[best_c];
        for (size_t c = 0; c < top_k; ++c) {
            if (c == excl) continue;
            if (scores[c] > best_v) {
                best_v = scores[c];
                best_c = c;
            }
        }
        return best_c;
    };

    double running_prod = 1.0;
    double exp_acc = 0.0;
    double exp_lin4 = 0.0;
    double exp_b = 0.0;
    double p_b0_saved = 0.0;

    // Step e = 0: shared anchor context -> Branch A (top-1 / draw) & Branch B (distinct 2nd).
    compute_scores(0u, anchor_id);
    size_t chosen_a0 = 0;
    size_t chosen_b0 = 1;
    if (use_greedy) {
        float best = scores[0];
        for (size_t c = 1; c < top_k; ++c) {
            if (scores[c] > best) {
                best = scores[c];
                chosen_a0 = c;
            }
        }
        chosen_b0 = argmax_excluding(chosen_a0);
        if (!out_probs_a.empty()) {
            for (size_t c = 0; c < top_k; ++c) out_probs_a[c] = (c == chosen_a0) ? 1.0f : 0.0f;
        }
        if (!out_probs_b.empty()) {
            for (size_t c = 0; c < top_k; ++c) out_probs_b[c] = (c == chosen_b0) ? 1.0f : 0.0f;
        }
        if (out_expected_accept != nullptr || out_router_metrics != nullptr) {
            double sum_e = 0.0;
            for (size_t c = 0; c < top_k; ++c) {
                sum_e += std::exp(static_cast<double>(scores[c]) - static_cast<double>(best));
            }
            const double step_conf = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
            running_prod *= step_conf;
            exp_acc += running_prod;
            exp_lin4 += running_prod;
            p_b0_saved = (sum_e > 0.0)
                             ? (std::exp(static_cast<double>(scores[chosen_b0]) -
                                         static_cast<double>(best)) /
                                sum_e)
                             : 0.0;
        }
    } else {
        compute_softmax_top_p();
        if (!out_probs_a.empty()) {
            for (size_t c = 0; c < top_k; ++c) out_probs_a[c] = static_cast<float>(probs[c]);
        }
        chosen_a0 = sample_from_probs(uniforms_a[0]);
        if (out_expected_accept != nullptr || out_router_metrics != nullptr) {
            running_prod *= probs[chosen_a0];
            exp_acc += running_prod;
            exp_lin4 += running_prod;
        }

        // Branch B without-replacement proposal q_B[0] conditioned on chosen_a0.
        double rem_mass = 0.0;
        for (size_t c = 0; c < top_k; ++c) {
            if (c != chosen_a0) rem_mass += probs[c];
        }
        if (rem_mass > 1.0e-12) {
            const double inv_rem = 1.0 / rem_mass;
            for (size_t c = 0; c < top_k; ++c) {
                probs[c] = (c == chosen_a0) ? 0.0 : (probs[c] * inv_rem);
            }
            dflash2_align_draft_cdf(probs.data(), top_k);
            chosen_b0 = sample_from_probs(uniforms_b[0]);
            p_b0_saved = probs[chosen_b0] * rem_mass;
        } else {
            chosen_b0 = argmax_excluding(chosen_a0);
            for (size_t c = 0; c < top_k; ++c) probs[c] = (c == chosen_b0) ? 1.0 : 0.0;
            p_b0_saved = 0.0;
        }
        if (!out_probs_b.empty()) {
            for (size_t c = 0; c < top_k; ++c) out_probs_b[c] = static_cast<float>(probs[c]);
        }
    }

    int32_t prev_a = cand_ids[chosen_a0];
    int32_t prev_b = cand_ids[chosen_b0];
    out_draft_ids_a[0] = prev_a;
    out_draft_ids_b[0] = prev_b;

    // Steps e = 1..e_end-1: independent bigram walks for Branch A (br=0) and Branch B (br=1).
    for (int br = 0; br < 2; ++br) {
        if (br == 1) {
            running_prod = p_b0_saved;
            exp_b = p_b0_saved;
        }
        int32_t prev_tok = (br == 0) ? prev_a : prev_b;
        std::span<int32_t> dst_ids = (br == 0) ? out_draft_ids_a : out_draft_ids_b;
        std::span<float> dst_probs = (br == 0) ? out_probs_a : out_probs_b;
        std::span<const double> br_u = (br == 0) ? uniforms_a : uniforms_b;
        const size_t e_end = (br == 0) ? gamma : gamma_b;
        for (size_t e = 1; e < e_end; ++e) {
            compute_scores(e, prev_tok);
            size_t chosen = 0;
            double step_conf = 0.0;
            if (use_greedy) {
                float best = scores[0];
                for (size_t c = 1; c < top_k; ++c) {
                    if (scores[c] > best) {
                        best = scores[c];
                        chosen = c;
                    }
                }
                if (!dst_probs.empty()) {
                    for (size_t c = 0; c < top_k; ++c) {
                        dst_probs[e * top_k + c] = (c == chosen) ? 1.0f : 0.0f;
                    }
                }
                if ((br == 0 && out_expected_accept != nullptr) || out_router_metrics != nullptr) {
                    double sum_e = 0.0;
                    for (size_t c = 0; c < top_k; ++c) {
                        sum_e += std::exp(static_cast<double>(scores[c]) - static_cast<double>(best));
                    }
                    step_conf = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
                }
            } else {
                compute_softmax_top_p();
                if (!dst_probs.empty()) {
                    for (size_t c = 0; c < top_k; ++c) {
                        dst_probs[e * top_k + c] = static_cast<float>(probs[c]);
                    }
                }
                chosen = sample_from_probs(br_u[e]);
                step_conf = probs[chosen];
            }
            if (br == 0) {
                if (out_expected_accept != nullptr || out_router_metrics != nullptr) {
                    running_prod *= step_conf;
                    exp_acc += running_prod;
                    if (e < 3u) exp_lin4 += running_prod;
                }
            } else if (out_router_metrics != nullptr) {
                running_prod *= step_conf;
                exp_b += running_prod;
            }
            prev_tok = cand_ids[e * top_k + chosen];
            dst_ids[e] = prev_tok;
        }
    }

    if (out_expected_accept != nullptr) {
        *out_expected_accept = static_cast<float>(exp_acc);
    }
    if (out_router_metrics != nullptr) {
        out_router_metrics[0] = static_cast<float>(exp_lin4);
        out_router_metrics[1] = static_cast<float>(exp_lin4 + exp_b);
        out_router_metrics[2] = static_cast<float>(exp_acc);
    }
}

// ============================================================================
// Pure-CPU Full Reference Model Container (for small-dim & real-weight parity)
// ============================================================================
struct DFlash2CpuLayerWeights {
    std::vector<uint16_t> input_layernorm;
    std::vector<uint16_t> post_attention_layernorm;
    std::vector<uint16_t> q_proj;
    std::vector<uint16_t> k_proj;
    std::vector<uint16_t> v_proj;
    std::vector<uint16_t> o_proj;
    std::vector<uint16_t> q_norm;
    std::vector<uint16_t> k_norm;
    std::vector<uint16_t> attn_conv_base;
    std::vector<uint16_t> attn_conv_proj;
    std::vector<uint16_t> mlp_conv_base;
    std::vector<uint16_t> mlp_conv_proj;
    std::vector<uint16_t> mlp_gate_proj;
    std::vector<uint16_t> mlp_up_proj;
    std::vector<uint16_t> mlp_down_proj;
};

struct DFlash2CpuConfig {
    size_t num_layers = kDFlash2NumLayers;
    size_t hidden_size = kDFlash2HiddenSize;
    size_t intermediate_size = kDFlash2IntermediateSize;
    size_t target_feature_dim = kDFlash2TargetFeatureDim;
    size_t num_q_heads = kDFlash2NumQHeads;
    size_t num_kv_heads = kDFlash2NumKVHeads;
    size_t head_dim = kDFlash2HeadDim;
    size_t sliding_window = kDFlash2SlidingWindow;
    size_t conv_group_size = kDFlash2ConvGroupSize;
    size_t selector_rank = kDFlash2SelectorRank;
    size_t selector_top_k = kDFlash2SelectorTopK;
    size_t vocab_size = kDFlash2VocabSize;
    int32_t mask_token_id = kDFlash2MaskTokenId;
    float rms_eps = kDFlash2RmsEps;
    float rope_theta = kDFlash2RopeTheta;
};

struct DFlash2CpuWeights {
    DFlash2CpuConfig cfg{};
    std::vector<uint16_t> fc_weight;
    std::vector<uint16_t> hidden_norm;
    std::vector<uint16_t> norm;
    std::vector<uint16_t> selector_hidden_proj;
    std::vector<uint16_t> selector_pred_codebook;
    std::vector<uint16_t> selector_succ_codebook;
    std::vector<DFlash2CpuLayerWeights> layers;
};

struct DFlash2CpuKvCache {
    size_t num_layers{};
    size_t num_kv_heads{};
    size_t sliding_window{};
    size_t head_dim{};
    // [layer, kv_head, ring_pos, head_dim]
    std::vector<uint16_t> k_ring;
    std::vector<uint16_t> v_ring;

    void init(const DFlash2CpuConfig& cfg) {
        num_layers = cfg.num_layers;
        num_kv_heads = cfg.num_kv_heads;
        sliding_window = cfg.sliding_window;
        head_dim = cfg.head_dim;
        const size_t total = num_layers * num_kv_heads * sliding_window * head_dim;
        k_ring.assign(total, 0u);
        v_ring.assign(total, 0u);
    }
};

// Loads all 81 BF16 tensors from <dflash_model_dir> into CPU RAM
// for CPU reference verification.
DFlash2CpuWeights load_dflash2_cpu_weights(const std::filesystem::path& model_dir);

// Pure-CPU full context commit: target_aux [num_tokens, target_feature_dim] ->
// ctx_hidden (optional output) + per-layer K/V scatter into ring at pos % sliding_window.
void dflash2_commit_context_cpu(
    const DFlash2CpuWeights& weights,
    DFlash2CpuKvCache& kv_cache,
    std::span<const uint16_t> target_aux,
    size_t num_tokens,
    int32_t start_pos,
    std::vector<uint16_t>* out_ctx_hidden = nullptr);

// 纯 CPU 两步投机上下文 KV 预提交参考实现（与 GPU 端
// precompute_context_kv + scatter_precomputed_kv_device 逐位一致）。
struct DFlash2CpuPrecomputedKv {
    size_t batch_size{};
    size_t block_size{};
    size_t num_layers{};
    size_t num_kv_heads{};
    size_t head_dim{};
    // [row = t * B + b, layer, kv(0=K,1=V), kvh, head_dim]
    std::vector<uint16_t> staging;
};

DFlash2CpuPrecomputedKv dflash2_precompute_context_cpu(
    const DFlash2CpuWeights& weights,
    std::span<const uint16_t> step_major_target_aux,
    size_t batch_size,
    size_t block_size,
    std::span<const int32_t> start_positions);

void dflash2_scatter_precomputed_kv_cpu(
    const DFlash2CpuPrecomputedKv& precomputed,
    std::span<DFlash2CpuKvCache> kv_caches,
    std::span<const int32_t> num_tokens, // empty => commit all block_size steps
    std::span<const int32_t> kv_slots,   // < 0 => skip lane
    std::span<const int32_t> start_positions);

// Pure-CPU full 5-layer draft block forward + optional lm_head Top-K + Low-Rank Selector.
struct DFlash2CpuDraftResult {
    std::vector<uint16_t> final_hidden; // [block_size, hidden_size] BF16
    std::vector<int32_t> cand_ids;      // [block_size - 1, top_k]
    std::vector<float> unary_vals;      // [block_size - 1, top_k]
    std::vector<int32_t> draft_tokens;  // [block_size - 1]
    std::vector<float> draft_probs;     // [block_size - 1, top_k]
};

DFlash2CpuDraftResult dflash2_draft_block_cpu(
    const DFlash2CpuWeights& weights,
    const DFlash2CpuKvCache& kv_cache,
    std::span<const uint16_t> target_embed_tokens, // [vocab_size, hidden_size] BF16
    std::span<const uint16_t> target_lm_head,      // optional [vocab_size, hidden_size] BF16 (empty => skip lm_head/selector)
    int32_t anchor_token_id,
    int32_t prefix_len,
    size_t block_size = kDFlash2BlockSize,
    int32_t kv_valid_start = 0,
    bool greedy = true,
    float temperature = 0.0f,
    std::span<const double> uniforms = {});

// ============================================================================
// CUDA / SM120 DFlash2 Runtime API (zero runtime cudaMalloc, CUDA-Graph safe)
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

struct DFlash2LayerDeviceWeights {
    q4::BF16* input_layernorm{};          // [2048]
    q4::BF16* post_attention_layernorm{}; // [2048]
    q4::BF16* qkv_proj{};                 // [2560, 2048] = [q(2048); k(256); v(256)]
    q4::BF16* kv_proj{};                  // [512, 2048]  = qkv_proj + 2048 * 2048 (256B aligned)
    q4::BF16* o_proj{};                   // [2048, 2048]
    q4::BF16* q_norm{};                   // [128]
    q4::BF16* k_norm{};                   // [128]
    q4::BF16* attn_conv_base{};           // [2, 2, 2048]
    q4::BF16* attn_conv_proj{};           // [512, 2048]
    q4::BF16* mlp_conv_base{};            // [2, 2, 2048]
    q4::BF16* mlp_conv_proj{};            // [512, 2048]
    q4::BF16* mlp_gate_up_proj{};         // [12288, 2048] = [gate(6144); up(6144)]
    q4::BF16* mlp_down_proj{};            // [2048, 6144]
};

struct DFlash2LayerW8DeviceWeights {
    int8_t* qkv_proj{};           // [2560, 2048]
    float* qkv_scales{};          // [2560] pure FP32
    int8_t* o_proj{};             // [2048, 2048]
    float* o_scales{};            // [2048] pure FP32
    int8_t* attn_conv_proj{};     // [512, 2048]
    float* attn_conv_scales{};    // [512] pure FP32
    int8_t* mlp_conv_proj{};      // [512, 2048]
    float* mlp_conv_scales{};     // [512] pure FP32
    int8_t* mlp_gate_up_proj{};   // [12288, 2048]
    float* mlp_gate_up_scales{};  // [12288] pure FP32
    int8_t* mlp_down_proj{};      // [2048, 6144]
    float* mlp_down_scales{};     // [2048] pure FP32
};

struct DFlash2DraftParams {
    const __nv_bfloat16* target_embed_tokens = nullptr; // [248320, 2048] BF16
    const __nv_bfloat16* target_lm_head = nullptr;      // [248320, 2048] BF16
    const int32_t* anchor_token_ids = nullptr;          // [B] device int32
    const int32_t* kv_slots = nullptr;                  // [B] device int32
    const int32_t* prefix_lens = nullptr;               // [B] device int32 (committed P)
    const int32_t* kv_valid_starts = nullptr;           // [B] device int32, nullable => 0
    int batch_size = 1;
    int block_size = static_cast<int>(kDFlash2BlockSize); // 2..8
    bool greedy = true;
    const float* temperatures = nullptr;                // [B] device float, nullable
    const double* selector_uniforms = nullptr;          // [B * (block_size - 1)] device double, nullable
    int32_t* out_draft_tokens = nullptr;                // [B, block_size - 1] device int32
    int32_t* out_cand_ids = nullptr;                    // optional [B, block_size - 1, 16] device int32
    float* out_draft_probs = nullptr;                   // optional [B, block_size - 1, 16] device float
    __nv_bfloat16* out_final_hidden = nullptr;          // optional [B, block_size, 2048] device BF16
    int num_sms = 0;                                    // 0 = auto-query runtime SM count via q4_get_device_sm_count()

    // 可选扩展字段（全部提供默认值以保持完全向后兼容）：
    const float* top_ps = nullptr;                      // [B] device float, nullable => 1.0 (no top_p truncation)
    float* out_expected_accept = nullptr;               // optional [B] device float in [0, block_size - 1]
    cudaStream_t aux_stream = nullptr;                  // optional aux stream for overlapping selector_hidden_proj
    cublasHandle_t aux_blas = nullptr;                  // optional cuBLAS handle bound to aux_stream
    cudaEvent_t fork_event = nullptr;                   // optional event recorded on primary before aux fork
    cudaEvent_t join_event = nullptr;                   // optional event recorded on aux before selector join
    bool use_bf16_lm_head = false;                      // force BF16 target_lm_head even when W4/W8 is ready
    int draft_lm_head_mode = -1;                        // -1=auto(env), 0=BF16, 1=W8A16, 2=W4A16
    int draft_weights_w8_mode = -1;                     // -1=auto(env Q4_DFLASH_DRAFT_W8), 0=BF16, 1=all-5L W8, 2=L1..4 W8 + L0 BF16

    // Optional B=1 2-Branch DFlash2 Tree extensions (when out_draft_tokens_b != nullptr, requires batch_size == 1):
    int32_t* out_draft_tokens_b = nullptr;              // optional [block_size - 1] device int32 (Branch B)
    float* out_draft_probs_b = nullptr;                 // optional [block_size - 1, 16] device float (Branch B q_B)
    const double* selector_uniforms_b = nullptr;        // optional [block_size - 1] device double (Branch B uniforms)
    // Optional [3] device float for 3-way zero-lag dynamic router (Q4_DFLASH_TREE=3):
    // {E_lin4 (A:0..2), E_tree (A:0..2 + B:0..2), E_lin8 (A:0..gamma-1)}. When non-null with
    // out_draft_tokens_b != nullptr, Branch B walks only e=0..min(gamma,3)-1!
    float* out_router_metrics = nullptr;
};

// Merge the W4/W8 draft head's [rows, blocks, 16] sorted lists into
// [rows, 16]. Higher scores win, with lower token IDs breaking ties.
void launch_dflash2_merge_top16(
    const float* partial_values, const int32_t* partial_ids,
    float* values, int32_t* ids, int rows, int blocks, cudaStream_t stream);

// Convenience helper for engine.cu layer-capture hook at layers {20, 24, 28, 32, 36}:
// copies block_in [num_tokens, 2048] BF16 into target_aux [num_tokens, 10240] BF16
// at column offset capture_slot_0_to_4 * 2048. CUDA-Graph safe, zero malloc.
void launch_dflash2_capture_layer(
    const __nv_bfloat16* block_in,
    __nv_bfloat16* target_aux,
    int num_tokens,
    int capture_slot_0_to_4,
    cudaStream_t stream);

// Owns all 81 DFlash2 BF16 weights (single 256B-aligned pool), BF16 Draft KV ring
// cache ([max_kv_slots, 5, 2, 2048, 128] K and V), and pre-allocated internal
// 256 字节对齐的内部临时显存池工作区。运行时零 cudaMalloc，100% 兼容 CUDA 固化执行图。
class DFlash2Model {
public:
    DFlash2Model(const std::string& model_dir,
                 size_t max_kv_slots,
                 size_t max_batch_size,
                 cudaStream_t stream);
    ~DFlash2Model();
    DFlash2Model(const DFlash2Model&) = delete;
    DFlash2Model& operator=(const DFlash2Model&) = delete;

    // One-time startup quantization of draft-only LM Head (pure FP32 scales, ZERO E8M0).
    // Original BF16 target_lm_head is strictly read-only and always used by target verify.
    // When force_w8 == false, honors 3-mode Q4_DFLASH_LM_HEAD_W4:
    //   0 -> W8A16 only (509.6 MB, skip W4 alloc)
    //   1 -> (default) BOTH W4A16 (270.2 MB, greedy B<=2) + W8A16 (509.6 MB, stochastic or B>=3)
    //   2 -> W4A16 only (270.2 MB, all greedy & stochastic batch sizes, skip W8 alloc)
    void init_draft_lm_head_w8a16(const __nv_bfloat16* target_lm_head,
                                  cudaStream_t stream,
                                  bool force_w8 = false);
    bool has_draft_lm_head_w8a16() const noexcept {
        return draft_lm_head_w8_ != nullptr && draft_lm_head_w8_scales_ != nullptr;
    }

    // Explicit one-time startup quantization of draft-only symmetric G=128 W4A16 INT4 lm_head
    // (270.2 MB, pure FP32 group scales, ZERO E8M0). Supports single-pass M<=32 Top-16.
    void init_draft_lm_head_w4a16(const __nv_bfloat16* target_lm_head, cudaStream_t stream);
    bool has_draft_lm_head_w4a16() const noexcept {
        return draft_lm_head_w4_ != nullptr && draft_lm_head_w4_scales_ != nullptr;
    }

    // Optional one-time quantization of DFlash2's 5-layer linear weights to per-row symmetric
    // W8A16 INT8 (246.4 MB + 0.40 MB pure FP32 scales, ZERO E8M0). Automatically invoked at
    // construction only when Q4_DFLASH_DRAFT_W8=1 (default 0 -> 0 bytes allocated).
    void init_draft_layers_w8a16(cudaStream_t stream);
    bool has_draft_layers_w8a16() const noexcept {
        return draft_layers_w8_pool_ != nullptr;
    }

    // Copies one sequence's Draft KV ring (10 MiB) to another slot (e.g. CoW fork / checkpoint).
    void copy_kv_slot(int src_slot, int dst_slot, cudaStream_t stream);

    // Eager host-parameterized context KV commit (prefill or B>1 decode).
    // If num_tokens > 2048, automatically slices to the last 2048 tokens.
    void commit_context_kv(const __nv_bfloat16* target_aux, // [num_tokens, 10240]
                           int num_tokens,
                           int kv_slot,
                           int start_pos,
                           cublasHandle_t blas,
                           cudaStream_t stream);

    // CUDA-Graph-safe device-parameterized context KV commit (B=1 verify -> commit).
    // Runs fc + hidden_norm + 5x kv_proj on fixed `max_tokens` (<= 8) rows and
    // scatters ONLY rows 0 .. (*num_tokens_dev - 1) into ring[(*start_pos_dev + t) & 2047]
    // for slot *kv_slot_dev. Zero host sync!
    void commit_context_kv_device(const __nv_bfloat16* target_aux, // [max_tokens, 10240]
                                  int max_tokens,                  // 1..8
                                  const int32_t* num_tokens_dev,   // [1] device int32
                                  const int32_t* kv_slot_dev,      // [1] device int32
                                  const int32_t* start_pos_dev,    // [1] device int32
                                  cublasHandle_t blas,
                                  cudaStream_t stream);

    // CUDA-Graph-safe batched device-parameterized context KV commit for:
    //   - 预热回退解码（B <= 16，max_steps = 1，num_tokens_dev = nullptr）
    //   - 批量 B=2/4、blk=4 的 CUDA 固化执行图“校验 -> 提交 -> 生成草稿”路径
    // Input `step_major_target_aux` is step-major [max_steps, batch_size, 10240] BF16
    // (row = t * batch_size + b). For each lane b, commits steps 0 .. num_tokens[b] - 1
    // (all max_steps if num_tokens_dev == nullptr) into kv_slots_dev[b] at start_pos_dev[b] + t
    // (lanes with kv_slots_dev[b] < 0 or start_pos_dev[b] < 0 are skipped). Zero host sync!
    void commit_context_kv_batch_device(const __nv_bfloat16* step_major_target_aux,
                                        int batch_size,
                                        int max_steps,
                                        const int32_t* num_tokens_dev, // nullable [B]
                                        const int32_t* kv_slots_dev,   // [B]
                                        const int32_t* start_pos_dev,  // [B]
                                        cublasHandle_t blas,
                                        cudaStream_t stream);

    // 第 36 层后异步投机上下文 KV 预提交（两步中的第一步）：
    // 为全部 `batch_size * block_size` 个候选词元（按步优先 [block_size, batch_size, 10240]，
    // 单并发时等价于 [block_size, 10240]）计算 fc + hidden_norm + 5x(kv_proj + k_norm + NeoX RoPE)，
    // 结果写入专用常驻暂存缓冲区 `[max_b * 8, 5, 2, 2, 128]`（BF16）。
    // 使用专用常驻预提交临时区（不访问 `arena_`，与 Q4Engine 及 draft_block 无竞争，
    // 运行时零 malloc，完全兼容 CUDA 固化执行图）。可在第 36 层捕获完成后立即派发到
    // 独立非阻塞流让计算与第 37-39 层、最终归一化和 lm_head 重叠执行。
    void precompute_context_kv(const __nv_bfloat16* aux_hidden_step_major,
                               int batch_size,
                               int block_size,
                               const int32_t* start_pos_dev, // [B] device int32 (<0 => skip)
                               cublasHandle_t blas,
                               cudaStream_t stream);

    // 校验后投机上下文 KV 写入（两步中的第二步）：
    // 只把已接受的行 `0 .. num_tokens_dev[b] - 1`（当 `num_tokens_dev == nullptr` 时为全部
    // `block_size` 行，单并发 blk=8 时 `<= 40 KB`）从内部暂存区写入草稿 KV 环形缓冲区
    // ring[(*start_pos_dev + t) & 2047] after verification and precomputation synchronize.
    // `kv_slots_dev[b] < 0` 或 `start_pos_dev[b] < 0` 的通道会被跳过。
    // 100% 兼容 CUDA 固化执行图与核函数提前启动衔接。
    void scatter_precomputed_kv_device(int batch_size,
                                       int block_size,
                                       const int32_t* num_tokens_dev, // nullable [B]
                                       const int32_t* kv_slots_dev,   // [B] (<0 => skip)
                                       const int32_t* start_pos_dev,  // [B] (<0 => skip)
                                       cudaStream_t stream);

    // 不规则批平坦按序列排布（row = cu_seqlens_q[b] + t，total_tokens = sum(blk_b)）的
    // 投机上下文 KV 预提交（两步中的第一步）、校验后写入（两步中的第二步）
    // 以及用于异构 B=2..8 DFlash2 校验（blk_b in {1, 2, 4, 8}）的直接提交。
    // 复用常驻预提交临时区（预计算/写入）或内部显存池 arena_（直接提交），
    // 运行时零 malloc，完整兼容 CUDA 固化执行图与核函数提前启动。
    void precompute_context_kv_ragged(const __nv_bfloat16* aux_hidden_ragged,
                                      int total_tokens,
                                      int batch_size,
                                      const int32_t* cu_seqlens_q_dev,
                                      const int32_t* seq_ids_dev,
                                      const int32_t* start_pos_dev,
                                      cublasHandle_t blas,
                                      cudaStream_t stream);

    void scatter_precomputed_kv_ragged_device(int total_tokens,
                                              int batch_size,
                                              const int32_t* cu_seqlens_q_dev,
                                              const int32_t* seq_ids_dev,
                                              const int32_t* num_tokens_dev,
                                              const int32_t* kv_slots_dev,
                                              const int32_t* start_pos_dev,
                                              cudaStream_t stream);

    void commit_context_kv_ragged_device(const __nv_bfloat16* aux_hidden_ragged,
                                         int total_tokens,
                                         int batch_size,
                                         const int32_t* cu_seqlens_q_dev,
                                         const int32_t* seq_ids_dev,
                                         const int32_t* num_tokens_dev,
                                         const int32_t* kv_slots_dev,
                                         const int32_t* start_pos_dev,
                                         cublasHandle_t blas,
                                         cudaStream_t stream);

    // Full 5-layer DFlash2 draft forward + fused LM Head Top-16 + Low-Rank Candidate Selector.
    // 100% CUDA-Graph-capture-safe, zero runtime cudaMalloc, zero host sync.
    void draft_block(const DFlash2DraftParams& params,
                     cublasHandle_t blas,
                     cudaStream_t stream);

    // Debug/parity helper: returns pointer to K/V ring cache on device.
    const q4::BF16* k_cache() const noexcept { return k_cache_; }
    const q4::BF16* v_cache() const noexcept { return v_cache_; }
    const DFlash2Budget& budget() const noexcept { return budget_; }
    const DFlash2WeightPoolLayout& layout() const noexcept { return layout_; }
    const ValidationReport& validation() const noexcept { return validation_; }
    size_t max_kv_slots() const noexcept { return max_kv_slots_; }
    size_t max_batch_size() const noexcept { return max_batch_size_; }

private:
    friend class Q4Engine;
    void release_runtime() noexcept;
    void allocate_runtime(size_t max_kv_slots, size_t max_batch_size, cudaStream_t stream);

    ValidationReport validation_{};
    DFlash2WeightPoolLayout layout_{};
    DFlash2Budget budget_{};
    size_t max_kv_slots_{};
    size_t max_batch_size_{};

    std::byte* weights_pool_{};
    q4::BF16* k_cache_{}; // [max_kv_slots, 5, 2, 2048, 128]
    q4::BF16* v_cache_{}; // [max_kv_slots, 5, 2, 2048, 128]
    int8_t* draft_lm_head_w8_{};         // optional [248320, 2048] symmetric INT8
    float* draft_lm_head_w8_scales_{};   // optional [248320] FP32 row scales
    uint32_t* draft_lm_head_w4_{};       // optional [248320, 256] packed G=128 symmetric INT4
    float* draft_lm_head_w4_scales_{};   // optional [248320, 16] pure FP32 group scales
    std::byte* draft_layers_w8_pool_{};  // optional 256B-aligned pool for 5-layer W8A16 weights
    std::array<DFlash2LayerW8DeviceWeights, kDFlash2NumLayers> layers_w8_{};
    std::unique_ptr<Arena> arena_;

    // Dedicated persistent post-layer-36 pre-commit pool (never touches arena_).
    size_t max_precommit_tokens_{};
    size_t precommit_gemm_ws_bytes_{};
    std::byte* precommit_pool_{};
    q4::BF16* precomputed_kv_staging_{}; // [max_precommit_tokens, 5, 2, 2, 128] BF16
    q4::BF16* precommit_ctx_hidden_{};   // [max_precommit_tokens, 2048] BF16
    q4::BF16* precommit_kv_proj_out_{};  // [max_precommit_tokens, 512] BF16
    void* precommit_gemm_ws_{};          // dedicated fallback GEMM workspace

    // Device pointers into weights_pool_
    q4::BF16* fc_weight_{};
    q4::BF16* hidden_norm_{};
    q4::BF16* norm_{};
    q4::BF16* selector_hidden_proj_{};
    q4::BF16* selector_pred_codebook_{};
    q4::BF16* selector_succ_codebook_{};
    std::array<DFlash2LayerDeviceWeights, kDFlash2NumLayers> layers_{};
};

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
