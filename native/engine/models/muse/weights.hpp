#pragma once

#include "engine/core/arena.hpp"
#include "engine/core/fast_loader.hpp"
#include "model.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/core/cuda_raii.hpp"
#include "engine/ops/nvfp4_gemm.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// ============================================================================
// Muse Glimmer 1.5 30B NVFP4 architectural constants
// Matches <model_dir>/{config,qat_quantization_spec}.json.
// ============================================================================
inline constexpr size_t kMuseLayers = 52;
inline constexpr size_t kMuseGlobalLayers = 13; // layer % 4 == 3: {3,7,11,...,51}
inline constexpr size_t kMuseLocalLayers = 39;  // layer % 4 != 3 (SWA-2048)
inline constexpr size_t kMuseVocab = 202048;
inline constexpr size_t kMuseHidden = 6656;
inline constexpr size_t kMuseIntermediate = 19968;
inline constexpr size_t kMuseQHeads = 32;
inline constexpr size_t kMuseKvHeads = 2;
inline constexpr size_t kMuseGqaGroup = kMuseQHeads / kMuseKvHeads; // 16
inline constexpr size_t kMuseHeadDim = 128;

inline constexpr size_t kMuseQRows = kMuseQHeads * kMuseHeadDim;       // 4096
inline constexpr size_t kMuseKvRows = kMuseKvHeads * kMuseHeadDim;     // 256
inline constexpr size_t kMuseGateRows = kMuseQHeads * kMuseHeadDim;    // 4096
inline constexpr size_t kMuseQkvgRows =
    kMuseQRows + 2u * kMuseKvRows + kMuseGateRows;                     // 8704
inline constexpr size_t kMuseGateUpRows = 2u * kMuseIntermediate;      // 39936

inline constexpr size_t kMuseNvfp4BlockSize = 16;
inline constexpr size_t kMuseNvfp4PackedHidden = kMuseHidden / 2u;             // 3328
inline constexpr size_t kMuseNvfp4ScaleColsHidden = kMuseHidden / 16u;         // 416
inline constexpr size_t kMuseNvfp4PackedOProj = kMuseQRows / 2u;               // 2048
inline constexpr size_t kMuseNvfp4ScaleColsOProj = kMuseQRows / 16u;           // 256
inline constexpr size_t kMuseNvfp4PackedDownProj = kMuseIntermediate / 2u;     // 9984
inline constexpr size_t kMuseNvfp4ScaleColsDownProj = kMuseIntermediate / 16u; // 1248

inline constexpr size_t kMuseSlidingWindow = 2048;
inline constexpr size_t kMuseMaxPositionEmbeddings = 1048576;

inline constexpr float kMuseRmsEps = 1.0e-5f;
inline constexpr float kMusePostNormEps = 1.0e-8f;
inline constexpr float kMuseRopeTheta = 500000.0f;
inline constexpr float kMuseQkScaleFactor = 3.87f;
inline constexpr float kMuseOutputMultiplier = 0.19611613513818404f;
inline constexpr float kMuseFinalLogitSoftcap = 20.0f;

// Blackwell SM120 NVFP4 128x4 SF scale-factor tile geometry
// (CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 / CUTLASS Sm1xxBlkScaledConfig).
inline constexpr size_t kMuseSfTileM = 128;
inline constexpr size_t kMuseSfTileK = 4;
inline constexpr size_t kMuseSfTileBytes = kMuseSfTileM * kMuseSfTileK; // 512

static_assert(kMuseQRows % kMuseSfTileM == 0);
static_assert(kMuseKvRows % kMuseSfTileM == 0);
static_assert(kMuseGateRows % kMuseSfTileM == 0);
static_assert(kMuseQkvgRows % kMuseSfTileM == 0);
static_assert(kMuseHidden % kMuseSfTileM == 0);
static_assert(kMuseIntermediate % kMuseSfTileM == 0);
static_assert(kMuseGateUpRows % kMuseSfTileM == 0);
static_assert(kMuseNvfp4ScaleColsHidden % kMuseSfTileK == 0);
static_assert(kMuseNvfp4ScaleColsOProj % kMuseSfTileK == 0);
static_assert(kMuseNvfp4ScaleColsDownProj % kMuseSfTileK == 0);

inline constexpr bool is_muse_global_layer(size_t layer) noexcept {
    return layer < kMuseLayers && (layer % 4u) == 3u;
}
inline constexpr bool is_muse_local_layer(size_t layer) noexcept {
    return layer < kMuseLayers && (layer % 4u) != 3u;
}
inline constexpr size_t muse_global_layer_index(size_t layer) noexcept {
    return is_muse_global_layer(layer) ? (layer / 4u) : ~size_t{0};
}
inline constexpr size_t muse_local_layer_index(size_t layer) noexcept {
    return is_muse_local_layer(layer) ? (layer - (layer / 4u)) : ~size_t{0};
}

// ============================================================================
// Muse Glimmer 1.5 DFlash2-16 Assistant architectural constants
// Matches <dflash_model_dir>/config.json.
// ============================================================================
inline constexpr size_t kMuseDFlash2Layers = 5;
inline constexpr size_t kMuseDFlash2TargetLayerCount = 5;
inline constexpr std::array<size_t, kMuseDFlash2TargetLayerCount> kMuseDFlash2TargetLayerIds = {
    1, 13, 25, 37, 49};
inline constexpr size_t kMuseDFlash2Hidden = kMuseHidden;                       // 6656
inline constexpr size_t kMuseDFlash2FcInDim =
    kMuseDFlash2TargetLayerCount * kMuseDFlash2Hidden;                          // 33280
inline constexpr size_t kMuseDFlash2FcPackedCols = kMuseDFlash2FcInDim / 2u;    // 16640
inline constexpr size_t kMuseDFlash2FcScaleCols = kMuseDFlash2FcInDim / 16u;    // 2080
inline constexpr size_t kMuseDFlash2Intermediate = kMuseIntermediate;           // 19968
inline constexpr size_t kMuseDFlash2Vocab = kMuseVocab;                         // 202048
inline constexpr size_t kMuseDFlash2QHeads = 32;
inline constexpr size_t kMuseDFlash2KvHeads = 8;
inline constexpr size_t kMuseDFlash2GqaGroup = kMuseDFlash2QHeads / kMuseDFlash2KvHeads; // 4
inline constexpr size_t kMuseDFlash2HeadDim = 128;

inline constexpr size_t kMuseDFlash2QRows = kMuseDFlash2QHeads * kMuseDFlash2HeadDim;   // 4096
inline constexpr size_t kMuseDFlash2KvRows = kMuseDFlash2KvHeads * kMuseDFlash2HeadDim; // 1024
inline constexpr size_t kMuseDFlash2KvFusedRows = 2u * kMuseDFlash2KvRows;              // 2048
inline constexpr size_t kMuseDFlash2QkvRows =
    kMuseDFlash2QRows + kMuseDFlash2KvFusedRows;                                        // 6144
inline constexpr size_t kMuseDFlash2GateUpRows = 2u * kMuseDFlash2Intermediate;         // 39936

inline constexpr size_t kMuseDFlash2BlockSize = 16;
inline constexpr size_t kMuseDFlash2MaxDraftLen = kMuseDFlash2BlockSize - 1u; // 15
inline constexpr int32_t kMuseDFlash2MaskTokenId = 201818;
inline constexpr size_t kMuseDFlash2SlidingWindow = 2048;

inline constexpr size_t kMuseDFlash2ConvKernelSize = 2;
inline constexpr size_t kMuseDFlash2ConvGroupSize = 16;
inline constexpr size_t kMuseDFlash2ConvGroups = kMuseDFlash2Hidden / kMuseDFlash2ConvGroupSize; // 416
inline constexpr size_t kMuseDFlash2ConvProjRows =
    2u * kMuseDFlash2ConvKernelSize * kMuseDFlash2ConvGroups; // 1664
inline constexpr size_t kMuseDFlash2ConvBaseElems =
    2u * kMuseDFlash2ConvKernelSize * kMuseDFlash2Hidden; // 26624 BF16
inline constexpr size_t kMuseDFlash2SelectorRank = 256;
inline constexpr size_t kMuseDFlash2SelectorTopK = 16;
inline constexpr float kMuseDFlash2RmsEps = 1.0e-5f;
inline constexpr float kMuseDFlash2RopeTheta = 500000.0f;

static_assert(kMuseDFlash2QRows % kMuseSfTileM == 0);
static_assert(kMuseDFlash2KvRows % kMuseSfTileM == 0);
static_assert(kMuseDFlash2QkvRows % kMuseSfTileM == 0);
static_assert(kMuseDFlash2FcScaleCols % kMuseSfTileK == 0);

// Exact raw text checkpoint byte totals (verified against safetensors headers).
inline constexpr size_t kMuseExpectedRawTextBytes = 15670316280ULL;
inline constexpr size_t kMuseExpectedTextTensorCount = 1619; // 7 non-layer + 52 * 31 per-layer
inline constexpr size_t kMuseDFlash2ExpectedTensorCount = 153; // 8 non-layer + 5 * 29 per-layer

// ============================================================================
// Blackwell 128x4 SF scale-factor swizzle helpers (pure CPU + device)
// ============================================================================
inline constexpr size_t muse_sf_padded_rows(size_t rows) noexcept {
    return ((rows + kMuseSfTileM - 1u) / kMuseSfTileM) * kMuseSfTileM;
}

inline constexpr size_t muse_sf_padded_cols(size_t scale_cols) noexcept {
    return ((scale_cols + kMuseSfTileK - 1u) / kMuseSfTileK) * kMuseSfTileK;
}

inline constexpr size_t muse_sf_swizzled_bytes(size_t rows, size_t scale_cols) noexcept {
    return muse_sf_padded_rows(rows) * muse_sf_padded_cols(scale_cols);
}

// Exact byte index inside Blackwell 128x4 SF tensor for logical (row r, block col c).
// Layout: tile_m = r/128, tile_k = c/4, rm = r%128, ck = c%4;
// within each 512B tile: [lane_m = rm%32][sub_m = rm/32][ck].
inline constexpr size_t muse_sf_swizzle_offset(size_t r,
                                               size_t c,
                                               size_t padded_scale_cols) noexcept {
    const size_t k_tiles = padded_scale_cols / kMuseSfTileK;
    const size_t tile_m = r / kMuseSfTileM;
    const size_t tile_k = c / kMuseSfTileK;
    const size_t rm = r % kMuseSfTileM;
    const size_t ck = c % kMuseSfTileK;
    return (tile_m * k_tiles + tile_k) * kMuseSfTileBytes +
           (rm & 31u) * 16u + (rm >> 5u) * 4u + ck;
}

// Pure-CPU reference implementation of Blackwell 128x4 SF scale swizzle.
// Zero-pads any out-of-bounds rows/cols when rows % 128 != 0 or scale_cols % 4 != 0.
void swizzle_nvfp4_scales_128x4_cpu(const uint8_t* src_linear,
                                    uint8_t* dst_swizzled,
                                    size_t rows,
                                    size_t scale_cols);

// Inverse pure-CPU unswizzle for unit tests and verification.
void unswizzle_nvfp4_scales_128x4_cpu(const uint8_t* src_swizzled,
                                      uint8_t* dst_linear,
                                      size_t rows,
                                      size_t scale_cols);

// ============================================================================
// Load options, budget, validation, and pool layout planning (pure CPU)
// ============================================================================
enum class MuseScaleSwizzleMode : uint8_t {
    None = 0,      // Row-major linear FP8 scales only
    MlpOnly = 1,   // Linear + Blackwell 128x4 swizzled scales on MLP (gate_up, down)
    AllLinear = 2, // Linear + Blackwell 128x4 swizzled scales on all layer linears (+fc)
};

struct MuseLoadOptions {
    size_t num_threads = 6;
    size_t num_streams = 2;
    size_t io_chunk_bytes = 4u << 20; // 4 MiB per slot -> 48 MiB single THP pinned buffer pool
    size_t scratch_arena_bytes = 0;
    MuseScaleSwizzleMode swizzle_mode = MuseScaleSwizzleMode::AllLinear;
    bool enable_readahead = true;
    bool nontemporal_copy = true;
    bool use_pread = true;          // Direct pread into THP pinned ring (zero mmap/munmap overhead)
    bool validate_scales = true;    // Verify all F32 weight_scale_2 / input_scale finite & > 0
    bool validate_bf16 = false;     // Optional finite check on BF16 norms / conv / selector weights
    bool require_fused_scale_match = true; // Verify bit-identical weight_scale_2 across fused groups
};

struct MuseWeightBudget {
    size_t nvfp4_data_unaligned_bytes{};
    size_t nvfp4_data_aligned_bytes{};

    size_t fp8_scale_linear_unaligned_bytes{};
    size_t fp8_scale_linear_aligned_bytes{};
    size_t fp8_scale_swizzled_aligned_bytes{};
    size_t fp8_scale_pool_bytes{};

    size_t bf16_unaligned_bytes{};
    size_t bf16_aligned_bytes{};

    size_t fp32_meta_unaligned_bytes{};
    size_t fp32_meta_aligned_bytes{};

    size_t raw_text_checkpoint_bytes{};
    size_t scratch_arena_bytes{};
    MuseScaleSwizzleMode swizzle_mode{MuseScaleSwizzleMode::AllLinear};

    size_t total_vram_weights_bytes() const noexcept {
        return nvfp4_data_aligned_bytes +
               fp8_scale_pool_bytes +
               bf16_aligned_bytes +
               fp32_meta_aligned_bytes;
    }

    size_t total_vram_bytes() const noexcept {
        return total_vram_weights_bytes() + scratch_arena_bytes;
    }
};

struct MuseDFlash2WeightBudget {
    size_t nvfp4_data_aligned_bytes{};
    size_t fp8_scale_linear_aligned_bytes{};
    size_t fp8_scale_swizzled_aligned_bytes{};
    size_t fp8_scale_pool_bytes{};
    size_t bf16_aligned_bytes{};
    size_t fp32_meta_aligned_bytes{};
    size_t raw_checkpoint_bytes{};
    MuseScaleSwizzleMode swizzle_mode{MuseScaleSwizzleMode::AllLinear};

    size_t total_vram_weights_bytes() const noexcept {
        return nvfp4_data_aligned_bytes +
               fp8_scale_pool_bytes +
               bf16_aligned_bytes +
               fp32_meta_aligned_bytes;
    }
};

struct MuseValidationReport {
    size_t checked_tensors{};
    size_t skipped_vision_tensors{};
    size_t skipped_vision_bytes{};
    size_t nvfp4_data_bytes{};
    size_t fp8_scale_bytes{};
    size_t bf16_bytes{};
    size_t fp32_meta_bytes{};

    size_t total_text_bytes() const noexcept {
        return nvfp4_data_bytes + fp8_scale_bytes + bf16_bytes + fp32_meta_bytes;
    }
};

struct MuseLoadProfile {
    double index_scan_ms = 0.0;
    double validate_ms = 0.0;
    double pool_alloc_ms = 0.0;
    double h2d_ms = 0.0;
    double swizzle_ms = 0.0;
    double total_ms = 0.0;
    size_t loaded_bytes = 0;
    size_t vram_pool_bytes = 0;
    size_t skipped_vision_tensors = 0;
    size_t skipped_vision_bytes = 0;
    size_t cuda_malloc_count = 0;

    double effective_gb_per_sec() const noexcept {
        if (h2d_ms <= 0.0 || loaded_bytes == 0) return 0.0;
        return (static_cast<double>(loaded_bytes) / 1.0e9) / (h2d_ms / 1000.0);
    }

    ColdStartProfile to_cold_start_profile() const noexcept {
        ColdStartProfile p{};
        p.index_scan_ms = index_scan_ms;
        p.pool_alloc_ms = pool_alloc_ms;
        p.weights_h2d_ms = h2d_ms + swizzle_ms;
        p.total_ms = total_ms;
        p.loaded_weight_bytes = loaded_bytes;
        return p;
    }
};

// Pure-CPU tensor spec & checkpoint validators (zero weights.tsv dependency).
struct MuseTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<size_t> shape; // Empty shape with dtype=="F32" matches scalar [] or [1]
    bool is_scalar_f32{false};

    size_t expected_bytes() const noexcept;
};

bool is_muse_vision_tensor(std::string_view name) noexcept;
std::vector<MuseTensorSpec> expected_muse_text_specs();
std::vector<MuseTensorSpec> expected_muse_dflash2_specs();

MuseValidationReport validate_muse_checkpoint(const SafetensorsDirectory& dir);
MuseValidationReport validate_muse_dflash2_checkpoint(const SafetensorsDirectory& dir);

MuseWeightBudget calculate_muse_weight_budget(const MuseLoadOptions& opts = {});
MuseDFlash2WeightBudget calculate_muse_dflash2_weight_budget(const MuseLoadOptions& opts = {});

// Pure-CPU 256B-aligned pool offset layouts (used by both loader & CPU unit tests).
struct MuseNvfp4Offsets {
    size_t data{};
    size_t scale{};
    size_t scale_swizzled{};
    bool has_swizzled{};
    size_t weight_scale_2_idx{}; // index into fp32_meta_pool
    size_t input_scale_idx{};    // index into fp32_meta_pool (SIZE_MAX if unused)
    bool has_input_scale{};
    size_t rows{};
    size_t cols{};
};

struct MuseLayerOffsets {
    MuseNvfp4Offsets qkvg_proj{};     // [8704, 6656] = [q 4096, k 256, v 256, gate 4096]
    MuseNvfp4Offsets o_proj{};        // [6656, 4096]
    MuseNvfp4Offsets mlp_gate_up{};   // [39936, 6656] = [gate 19968, up 19968]
    MuseNvfp4Offsets mlp_down{};      // [6656, 19968]
    size_t input_layernorm{};         // BF16 [6656]
    size_t post_attention_layernorm{}; // BF16 [6656]
    size_t pre_feedforward_layernorm{}; // BF16 [6656]
    size_t post_feedforward_layernorm{}; // BF16 [6656]
};

struct MuseWeightPoolLayout {
    size_t nvfp4_data_bytes{};
    size_t fp8_scale_linear_bytes{};
    size_t fp8_scale_swizzled_bytes{};
    size_t fp8_scale_pool_bytes{};
    size_t bf16_norm_bytes{};
    size_t fp32_meta_count{};
    size_t fp32_meta_bytes{};

    MuseNvfp4Offsets embed_tokens{}; // [202048, 6656]
    MuseNvfp4Offsets lm_head{};      // [202048, 6656]
    size_t final_norm{};             // BF16 [6656]
    std::array<MuseLayerOffsets, kMuseLayers> layers{};
};

struct MuseDFlash2LayerOffsets {
    MuseNvfp4Offsets qkv_proj{};      // [6144, 6656] = [q 4096, k 1024, v 1024]
    MuseNvfp4Offsets o_proj{};        // [6656, 4096]
    MuseNvfp4Offsets mlp_gate_up{};   // [39936, 6656] = [gate 19968, up 19968]
    MuseNvfp4Offsets mlp_down{};      // [6656, 19968]
    size_t input_layernorm{};         // BF16 [6656]
    size_t post_attention_layernorm{}; // BF16 [6656]
    size_t q_norm{};                  // BF16 [128]
    size_t k_norm{};                  // BF16 [128]
    size_t attn_conv_base{};          // BF16 [2, 2, 6656]
    size_t attn_conv_proj{};          // BF16 [1664, 6656]
    size_t mlp_conv_base{};           // BF16 [2, 2, 6656]
    size_t mlp_conv_proj{};           // BF16 [1664, 6656]
};

struct MuseDFlash2WeightPoolLayout {
    size_t nvfp4_data_bytes{};
    size_t fp8_scale_linear_bytes{};
    size_t fp8_scale_swizzled_bytes{};
    size_t fp8_scale_pool_bytes{};
    size_t bf16_bytes{};
    size_t fp32_meta_count{};
    size_t fp32_meta_bytes{};

    MuseNvfp4Offsets fc{};            // [6656, 33280]
    size_t hidden_norm{};             // BF16 [6656]
    size_t norm{};                    // BF16 [6656]
    size_t selector_hidden_proj{};    // BF16 [256, 6656]
    size_t selector_pred_codebook{};  // BF16 [202048, 256]
    size_t selector_succ_codebook{};  // BF16 [202048, 256]
    std::array<MuseDFlash2LayerOffsets, kMuseDFlash2Layers> layers{};
};

MuseWeightPoolLayout plan_muse_weight_pools(
    MuseScaleSwizzleMode swizzle_mode = MuseScaleSwizzleMode::AllLinear,
    size_t alignment = kArenaAlignment);

MuseDFlash2WeightPoolLayout plan_muse_dflash2_weight_pools(
    MuseScaleSwizzleMode swizzle_mode = MuseScaleSwizzleMode::AllLinear,
    size_t alignment = kArenaAlignment);

// ============================================================================
// Device weight descriptors and GPU loaders
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

struct MuseNvfp4Weight {
    const uint8_t* data{};             // [rows, cols/2] packed FP4 E2M1 (row-major, 256B aligned)
    const uint8_t* scale{};            // [rows, cols/16] FP8 E4M3FN row-major block16 scales (256B aligned)
    const uint8_t* scale_swizzled{};   // [round_up(rows,128), round_up(cols/16,4)] Blackwell 128x4 SF swizzled (nullptr if off)
    const float* weight_scale_2_dev{}; // device ptr to F32 weight_scale_2 (amax / 2688.0)
    const float* input_scale_dev{};    // device ptr to F32 static input_scale (nullptr for W4A16)
    float weight_scale_2{0.0f};        // host copy of weight_scale_2
    float input_scale{0.0f};           // host copy of static input_scale (0 if W4A16)
    size_t rows{};                     // N (output features)
    size_t cols{};                     // K (input features, unpacked count)

    // Zero-copy contiguous row slice (requires row_offset % 128 == 0 and sub_rows % 128 == 0
    // whenever scale_swizzled is non-null so swizzled 128x4 tiles remain exact & 256B aligned).
    MuseNvfp4Weight slice_rows(size_t row_offset, size_t sub_rows) const {
        if (row_offset > rows || sub_rows > rows - row_offset) {
            throw std::out_of_range("MuseNvfp4Weight::slice_rows out of bounds");
        }
        MuseNvfp4Weight sub = *this;
        sub.rows = sub_rows;
        sub.data = data + row_offset * (cols / 2u);
        sub.scale = scale + row_offset * (cols / kMuseNvfp4BlockSize);
        if (scale_swizzled != nullptr) {
            if ((row_offset % kMuseSfTileM) != 0 || (sub_rows % kMuseSfTileM) != 0) {
                sub.scale_swizzled = nullptr;
            } else {
                const size_t padded_k_sf = muse_sf_padded_cols(cols / kMuseNvfp4BlockSize);
                sub.scale_swizzled = scale_swizzled + row_offset * padded_k_sf;
            }
        }
        return sub;
    }
};

// Zero-cost conversion from MuseNvfp4Weight to Nvfp4WeightView (field-for-field identical).
inline Nvfp4WeightView to_nvfp4_view(const MuseNvfp4Weight& w) noexcept {
    Nvfp4WeightView v{};
    v.data = w.data;
    v.scale = w.scale;
    v.scale_swizzled = w.scale_swizzled;
    v.weight_scale_2_dev = w.weight_scale_2_dev;
    v.input_scale_dev = w.input_scale_dev;
    v.weight_scale_2 = w.weight_scale_2;
    v.input_scale = w.input_scale;
    v.rows = w.rows;
    v.cols = w.cols;
    return v;
}

// Fast on-GPU Blackwell 128x4 SF scale-factor swizzle kernel (single matrix).
void launch_swizzle_nvfp4_scales_128x4(const uint8_t* src_linear,
                                       uint8_t* dst_swizzled,
                                       size_t rows,
                                       size_t scale_cols,
                                       cudaStream_t stream = nullptr);

struct MuseLayerWeights {
    size_t layer_index{};
    bool is_global_layer{};
    bool is_local_layer{};
    size_t local_layer_idx{~size_t{0}};  // 0..38 for SWA layers, SIZE_MAX for global
    size_t global_layer_idx{~size_t{0}}; // 0..12 for global layers, SIZE_MAX for local

    // Fused attention projection: [q (4096), k (256), v (256), gate (4096)] x [6656]
    MuseNvfp4Weight qkv_gate{};
    // Zero-copy 256B-aligned sub-views into qkv_gate
    MuseNvfp4Weight q_proj{};
    MuseNvfp4Weight k_proj{};
    MuseNvfp4Weight v_proj{};
    MuseNvfp4Weight gate_proj{};

    MuseNvfp4Weight o_proj{}; // [6656, 4096]

    // Fused MLP projection: [gate (19968), up (19968)] x [6656]
    MuseNvfp4Weight gate_up{};
    // Zero-copy 256B-aligned sub-views into gate_up
    MuseNvfp4Weight mlp_gate_proj{};
    MuseNvfp4Weight mlp_up_proj{};

    MuseNvfp4Weight down_proj{}; // [6656, 19968]

    // BF16 RMSNorm weights [6656]
    const q4::BF16* input_layernorm{};
    const q4::BF16* post_attention_layernorm{};
    const q4::BF16* pre_feedforward_layernorm{};
    const q4::BF16* post_feedforward_layernorm{};
};

// Owns all 52-layer Muse Glimmer 1.5 30B NVFP4 text weights in 4 contiguous
// 256B-aligned GPU pools (NVFP4 data, FP8 E4M3FN linear+swizzled scales, BF16 norms,
// FP32 scalar metadata). Skips model.vision_* tensors completely.
class MuseWeights {
public:
    explicit MuseWeights(const std::filesystem::path& model_dir,
                         const MuseLoadOptions& opts = {});
    MuseWeights(const SafetensorsDirectory& dir,
                const MuseLoadOptions& opts = {});
    ~MuseWeights();

    MuseWeights(const MuseWeights&) = delete;
    MuseWeights& operator=(const MuseWeights&) = delete;
    MuseWeights(MuseWeights&& other) noexcept;
    MuseWeights& operator=(MuseWeights&& other) noexcept;

    const MuseNvfp4Weight& embed_tokens() const noexcept { return embed_tokens_; }
    const MuseNvfp4Weight& lm_head() const noexcept { return lm_head_; }
    const q4::BF16* final_norm() const noexcept { return final_norm_; }
    const MuseLayerWeights& layer(size_t i) const { return layers_.at(i); }
    const std::array<MuseLayerWeights, kMuseLayers>& layers() const noexcept { return layers_; }

    const MuseWeightBudget& budget() const noexcept { return budget_; }
    const MuseWeightPoolLayout& layout() const noexcept { return layout_; }
    const MuseValidationReport& validation() const noexcept { return validation_; }
    const MuseLoadProfile& load_profile() const noexcept { return profile_; }
    ColdStartProfile cold_start_profile() const noexcept { return profile_.to_cold_start_profile(); }

private:
    void load_from_directory(const SafetensorsDirectory& dir,
                             const MuseLoadOptions& opts,
                             double index_scan_ms);

    MuseValidationReport validation_{};
    MuseWeightBudget budget_{};
    MuseWeightPoolLayout layout_{};
    MuseLoadProfile profile_{};

    CudaDeviceBuffer<std::byte> nvfp4_data_pool_{};
    CudaDeviceBuffer<std::byte> fp8_scale_pool_{};
    CudaDeviceBuffer<std::byte> bf16_norm_pool_{};
    CudaDeviceBuffer<float> fp32_meta_pool_{};

    MuseNvfp4Weight embed_tokens_{};
    MuseNvfp4Weight lm_head_{};
    const q4::BF16* final_norm_{};
    std::array<MuseLayerWeights, kMuseLayers> layers_{};
};

struct MuseDFlash2LayerWeights {
    size_t layer_index{};

    // Fused attention QKV projection: [q (4096), k (1024), v (1024)] x [6656]
    MuseNvfp4Weight qkv_proj{};
    // Zero-copy 256B-aligned sub-views into qkv_proj
    MuseNvfp4Weight q_proj{};
    MuseNvfp4Weight kv_proj{}; // [2048, 6656] at row offset 4096
    MuseNvfp4Weight k_proj{};
    MuseNvfp4Weight v_proj{};

    MuseNvfp4Weight o_proj{}; // [6656, 4096]

    // Fused MLP projection: [gate (19968), up (19968)] x [6656]
    MuseNvfp4Weight mlp_gate_up_proj{};
    MuseNvfp4Weight mlp_gate_proj{};
    MuseNvfp4Weight mlp_up_proj{};

    MuseNvfp4Weight mlp_down_proj{}; // [6656, 19968]

    // BF16 norms & dynamic depthwise grouped convolutions
    const q4::BF16* input_layernorm{};          // [6656]
    const q4::BF16* post_attention_layernorm{}; // [6656]
    const q4::BF16* q_norm{};                   // [128]
    const q4::BF16* k_norm{};                   // [128]
    const q4::BF16* attn_conv_base{};           // [2, 2, 6656]
    const q4::BF16* attn_conv_proj{};           // [1664, 6656]
    const q4::BF16* mlp_conv_base{};            // [2, 2, 6656]
    const q4::BF16* mlp_conv_proj{};            // [1664, 6656]
};

// Owns all 5-layer Muse Glimmer 1.5 DFlash2-16 assistant weights in 4 contiguous
// 256B-aligned GPU pools (NVFP4 data, FP8 E4M3FN linear+swizzled scales, BF16
// conv/norm/selector weights, FP32 scalar metadata). Target load time < 0.5s.
class MuseDFlash2Weights {
public:
    explicit MuseDFlash2Weights(const std::filesystem::path& model_dir,
                                const MuseLoadOptions& opts = {});
    MuseDFlash2Weights(const SafetensorsDirectory& dir,
                       const MuseLoadOptions& opts = {});
    ~MuseDFlash2Weights();

    MuseDFlash2Weights(const MuseDFlash2Weights&) = delete;
    MuseDFlash2Weights& operator=(const MuseDFlash2Weights&) = delete;
    MuseDFlash2Weights(MuseDFlash2Weights&& other) noexcept;
    MuseDFlash2Weights& operator=(MuseDFlash2Weights&& other) noexcept;

    const MuseNvfp4Weight& fc() const noexcept { return fc_; }
    const q4::BF16* hidden_norm() const noexcept { return hidden_norm_; }
    const q4::BF16* norm() const noexcept { return norm_; }
    const q4::BF16* selector_hidden_proj() const noexcept { return selector_hidden_proj_; }
    const q4::BF16* selector_pred_codebook() const noexcept { return selector_pred_codebook_; }
    const q4::BF16* selector_succ_codebook() const noexcept { return selector_succ_codebook_; }
    const MuseDFlash2LayerWeights& layer(size_t i) const { return layers_.at(i); }
    const std::array<MuseDFlash2LayerWeights, kMuseDFlash2Layers>& layers() const noexcept {
        return layers_;
    }

    const MuseDFlash2WeightBudget& budget() const noexcept { return budget_; }
    const MuseDFlash2WeightPoolLayout& layout() const noexcept { return layout_; }
    const MuseValidationReport& validation() const noexcept { return validation_; }
    const MuseLoadProfile& load_profile() const noexcept { return profile_; }
    ColdStartProfile cold_start_profile() const noexcept { return profile_.to_cold_start_profile(); }

private:
    void load_from_directory(const SafetensorsDirectory& dir,
                             const MuseLoadOptions& opts,
                             double index_scan_ms);

    MuseValidationReport validation_{};
    MuseDFlash2WeightBudget budget_{};
    MuseDFlash2WeightPoolLayout layout_{};
    MuseLoadProfile profile_{};

    CudaDeviceBuffer<std::byte> nvfp4_data_pool_{};
    CudaDeviceBuffer<std::byte> fp8_scale_pool_{};
    CudaDeviceBuffer<std::byte> bf16_pool_{};
    CudaDeviceBuffer<float> fp32_meta_pool_{};

    MuseNvfp4Weight fc_{};
    const q4::BF16* hidden_norm_{};
    const q4::BF16* norm_{};
    const q4::BF16* selector_hidden_proj_{};
    const q4::BF16* selector_pred_codebook_{};
    const q4::BF16* selector_succ_codebook_{};
    std::array<MuseDFlash2LayerWeights, kMuseDFlash2Layers> layers_{};
};

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
