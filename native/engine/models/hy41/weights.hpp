#pragma once

#include "engine/core/arena.hpp"
#include "engine/core/fast_loader.hpp"
#include "engine/models/hy41/config.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "engine/core/cuda_raii.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine::hy41 {

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
using DeviceBf16 = __nv_bfloat16;
#else
using DeviceBf16 = uint16_t;
#endif

inline constexpr size_t kHy41WeightPoolAlign = 256;
inline constexpr size_t kHy41ExpectedTotalTensors = 2213;
inline constexpr size_t kHy41ExpectedDfly2Tensors = 131;
inline constexpr size_t kHy41ExpectedVisionTensors = 441;

// ============================================================================
// Tensor specification and checkpoint validation helpers (pure CPU)
// ============================================================================

struct Hy41TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<size_t> shape;

    size_t numel() const noexcept;
    size_t expected_bytes() const noexcept;
};

struct Hy41ValidationReport {
    size_t checked_tensors = 0;
    size_t gpu_resident_bytes = 0;
    size_t engram_mmap_bytes = 0;
    size_t engram_lookup_host_bytes = 0;
    size_t vision_bytes = 0;
    size_t dfly2_bytes = 0;
};

struct Hy41LoadOptions {
    size_t num_threads = 12;
    size_t num_streams = 2;
    size_t io_chunk_bytes = 16u << 20; // 16 MiB staging slot
    size_t scratch_arena_bytes = 0;
    bool load_vision = true;
    bool load_dfly2 = true;
    bool load_engram = true;
    bool enable_readahead = true;
    bool nontemporal_copy = true;
    // Use pread for the 128 GPU-bound shards to avoid temporary mmap/munmap overhead;
    // the 4 Engram shards are always mapped read-only via MmapShardPool.
    bool use_pread_for_gpu_weights = true;
    bool validate_checkpoint = true;
    // Repack routed-expert INT4 nibbles and scale tiles in-place on GPU after H2D load
    // (zero extra persistent VRAM; eliminates permute ops and scale cache-sector waste).
    bool repack_moe_int4 = true;
};

struct Hy41WeightBudget {
    // Raw unaligned byte breakdown by functional group.
    size_t global_bf16_bytes = 0;
    size_t global_fp32_bytes = 0;
    size_t ihc_fp32_bytes = 0;
    size_t attn_bf16_bytes = 0;
    size_t attn_fp8_bytes = 0;
    size_t attn_fp8_scale_bytes = 0;
    size_t attn_sink_fp32_bytes = 0;
    size_t indexer_bf16_bytes = 0;
    size_t indexer_fp32_bytes = 0;
    size_t dense0_mlp_bf16_bytes = 0;
    size_t moe_int4_packed_bytes = 0;
    size_t moe_int4_scale_bytes = 0;
    size_t moe_dense_bf16_bytes = 0;
    size_t moe_router_bias_fp32_bytes = 0;
    size_t engram_small_gpu_bytes = 0;
    size_t vision_gpu_bytes = 0;
    size_t dfly2_gpu_bytes = 0;

    // 256-byte-aligned VRAM pool sizes.
    size_t int4_packed_pool_bytes = 0;
    size_t fp8_weight_pool_bytes = 0;
    size_t bf16_pool_bytes = 0;
    size_t fp32_pool_bytes = 0;
    size_t scratch_arena_bytes = 0;

    // Native 16-bit BF16 Engram mmap tables (host virtual address space, never in VRAM)
    // and host-resident normalized vocabulary lookup table.
    size_t engram_mmap_tables_bytes = 0;
    size_t engram_lookup_table_host_bytes = 0;

    [[nodiscard]] size_t total_vram_weights_bytes() const noexcept {
        return int4_packed_pool_bytes + fp8_weight_pool_bytes +
               bf16_pool_bytes + fp32_pool_bytes;
    }

    [[nodiscard]] size_t total_vram_bytes() const noexcept {
        return total_vram_weights_bytes() + scratch_arena_bytes;
    }

    [[nodiscard]] size_t total_host_mmap_bytes() const noexcept {
        return engram_mmap_tables_bytes;
    }

    [[nodiscard]] size_t total_host_ram_bytes() const noexcept {
        return engram_lookup_table_host_bytes;
    }
};

// Pure-CPU exact VRAM and host-memory budget calculator.
Hy41WeightBudget estimate_hy41_budget(const Hy41LoadOptions& opts = {}) noexcept;

// Pure-CPU expected tensor spec list for checkpoint validation.
std::vector<Hy41TensorSpec> expected_hy41_tensor_specs(const Hy41LoadOptions& opts = {});

// Validates all required checkpoint tensors (names, dtypes, shapes, byte counts)
// against an already-scanned SafetensorsDirectory.
Hy41ValidationReport validate_hy41_checkpoint(const SafetensorsDirectory& dir,
                                              const Hy41LoadOptions& opts = {});

// ============================================================================
// Device weight views (shared across CUDA=ON and CUDA=OFF builds)
// ============================================================================

// FP8 E4M3 matrix with BF16 128x128 block scale.
struct Hy41Fp8MatrixView {
    const uint8_t* weight = nullptr;      // F8_E4M3 [rows, cols]
    const DeviceBf16* scale = nullptr;    // BF16 [scale_rows, scale_cols]
    size_t rows = 0;
    size_t cols = 0;
    size_t scale_rows = 0;
    size_t scale_cols = 0;
};

// compressed-tensors symmetric INT4 pack-quantized 2D matrix (group_size=128).
struct Hy41Int4MatrixView {
    const int32_t* packed = nullptr;      // I32 [rows, cols / 8]
    const DeviceBf16* scale = nullptr;    // BF16 [rows, cols / 128]
    size_t rows = 0;
    size_t cols = 0;
};

// compressed-tensors symmetric INT4 pack-quantized 3D routed expert weights.
struct Hy41Int4ExpertTensorView {
    const int32_t* packed = nullptr;      // I32 [num_experts, rows, cols / 8]
    const DeviceBf16* scale = nullptr;    // BF16 [num_experts, rows, cols / 128] or [num_experts, rows / 16, cols / 128, 16]
    size_t num_experts = 0;
    size_t rows = 0;
    size_t cols = 0;
    bool int4_repacked = false;
};

// 4-stream Identity Hyper-Connection parameters (strictly FP32).
struct Hy41IhcWeights {
    const float* hc_fn = nullptr;         // F32 [8, 12288]
    const float* hc_base = nullptr;       // F32 [8]
    const float* hc_scale = nullptr;      // F32 [2]
};

// Final 4-stream collapse head before model.norm (strictly FP32).
struct Hy41HcHeadWeights {
    const float* hc_head_fn = nullptr;    // F32 [4, 12288]
    const float* hc_head_base = nullptr;  // F32 [4]
    const float* hc_head_scale = nullptr; // F32 [1]
};

// 12-layer IndexPool compressed sparse indexer (4 BF16 + 4 F32 tensors).
struct Hy41IndexerWeights {
    const DeviceBf16* query_projection = nullptr;       // BF16 [2048, 1024]
    const DeviceBf16* token_key_projection = nullptr;   // BF16 [128, 3072]
    const DeviceBf16* token_key_norm = nullptr;         // BF16 [128]
    const DeviceBf16* head_weight_projection = nullptr; // BF16 [16, 3072]
    const float* key_value_projection = nullptr;        // F32 [128, 128]
    const float* key_gate_projection = nullptr;         // F32 [128, 128]
    const float* intra_group_ape = nullptr;             // F32 [4, 128]
    const float* key_norm = nullptr;                    // F32 [128]
};

// MLA / SWA-512 self-attention weights for a single decoder layer.
// Layer 0 stores q_b_proj, linear_gate, and o_proj in BF16; layers 1..41 use FP8 + BF16 scale.
struct Hy41AttentionWeights {
    size_t num_heads = 0; // 32 (sparse) or 64 (SWA)
    bool is_swa = false;
    bool is_fp8 = false;
    bool has_indexer = false;

    const DeviceBf16* q_a_proj = nullptr;            // BF16 [1024, 3072]
    const DeviceBf16* q_a_layernorm = nullptr;       // BF16 [1024]
    const DeviceBf16* kv_a_proj_with_mqa = nullptr;  // BF16 [576, 3072]
    const DeviceBf16* kv_a_layernorm = nullptr;      // BF16 [512]
    const DeviceBf16* kv_b_proj = nullptr;           // BF16 [num_heads * 448, 512]
    const float* learnable_sink_param = nullptr;     // F32 [num_heads]
    const DeviceBf16* post_proj_norm = nullptr;      // BF16 [3072]

    // Layer 0 BF16 projections (non-null iff !is_fp8).
    const DeviceBf16* q_b_proj_bf16 = nullptr;       // BF16 [8192, 1024]
    const DeviceBf16* linear_gate_bf16 = nullptr;    // BF16 [8192, 3072]
    const DeviceBf16* o_proj_bf16 = nullptr;         // BF16 [3072, 8192]

    // Layers 1..41 FP8 128x128 projections (valid iff is_fp8).
    Hy41Fp8MatrixView q_b_proj_fp8{};
    Hy41Fp8MatrixView linear_gate_fp8{};
    Hy41Fp8MatrixView o_proj_fp8{};

    // IndexPool sparse indexer (valid iff has_indexer).
    Hy41IndexerWeights indexer{};

    // True when q_a_proj [1024, 3072] and kv_a_proj_with_mqa [576, 3072] are contiguous.
    [[nodiscard]] bool has_packed_qkv_in() const noexcept {
        return q_a_proj != nullptr && kv_a_proj_with_mqa != nullptr &&
               kv_a_proj_with_mqa ==
                   q_a_proj + Hy41Config::kQLoraRank * Hy41Config::kHiddenSize;
    }

    // True when [q_a_proj, kv_a_proj_with_mqa, token_key_projection] form one contiguous [1728, 3072] block.
    [[nodiscard]] bool has_packed_qkv_token_key_in() const noexcept {
        return has_packed_qkv_in() && has_indexer &&
               indexer.token_key_projection ==
                   kv_a_proj_with_mqa + Hy41Config::kKvCompressedDim * Hy41Config::kHiddenSize;
    }
};

// Layer 0 dense SwiGLU MLP weights.
struct Hy41DenseMlpWeights {
    const DeviceBf16* gate_proj = nullptr;     // BF16 [13824, 3072]
    const DeviceBf16* up_proj = nullptr;       // BF16 [13824, 3072]
    const DeviceBf16* down_proj = nullptr;     // BF16 [3072, 13824]
    const DeviceBf16* post_fc2_norm = nullptr; // BF16 [3072]
};

// Layers 1..41 LatentMoE weights.
struct Hy41MoeWeights {
    const DeviceBf16* router_weight = nullptr;           // BF16 [512, 3072]
    const float* router_bias = nullptr;                  // F32 [512]
    const DeviceBf16* routed_expert_down_proj = nullptr; // BF16 [1536, 3072]
    const DeviceBf16* routed_expert_up_proj = nullptr;   // BF16 [3072, 1536]
    const DeviceBf16* shared_gate_proj = nullptr;        // BF16 [1536, 3072]
    const DeviceBf16* shared_up_proj = nullptr;          // BF16 [1536, 3072]
    const DeviceBf16* shared_down_proj = nullptr;        // BF16 [3072, 1536]
    const DeviceBf16* combine_output_norm = nullptr;     // BF16 [3072]

    Hy41Int4ExpertTensorView gate_up_proj{}; // [512, 3072, 1536]
    Hy41Int4ExpertTensorView down_proj{};    // [512, 1536, 1536]
    bool int4_repacked = false;

    // True when [routed_expert_down_proj, shared_gate_proj, shared_up_proj] form one contiguous [4608, 3072] block.
    [[nodiscard]] bool has_packed_moe_in() const noexcept {
        return routed_expert_down_proj != nullptr &&
               shared_gate_proj ==
                   routed_expert_down_proj +
                       Hy41Config::kRoutedExpertHiddenSize * Hy41Config::kHiddenSize &&
               shared_up_proj ==
                   shared_gate_proj +
                       Hy41Config::kMoeIntermediateSize * Hy41Config::kHiddenSize;
    }
};

// Single decoder layer (0..41).
struct Hy41LayerWeights {
    size_t layer_idx = 0;
    bool is_dense_mlp = false;
    int engram_slot = -1; // 0..3 for layers {1, 11, 21, 31}, else -1

    Hy41IhcWeights hc_attn{};
    Hy41IhcWeights hc_mlp{};
    const DeviceBf16* input_layernorm = nullptr;          // BF16 [3072]
    const DeviceBf16* post_attention_layernorm = nullptr; // BF16 [3072]

    Hy41AttentionWeights attn{};
    Hy41DenseMlpWeights dense_mlp{}; // Valid iff is_dense_mlp (layer 0)
    Hy41MoeWeights moe{};            // Valid iff !is_dense_mlp (layers 1..41)
};

// GPU-resident small projections and norms for one Engram layer ({1, 11, 21, 31}).
// Contiguous packed pointers back the per-head/per-stream pointer arrays so fused kernels
// can index linearly without pointer chasing.
struct Hy41EngramLayerWeights {
    size_t layer_idx = 0;
    size_t slot_idx = 0;

    // Contiguous [16, 96] BF16 per-head lookup RMSNorm weights.
    const DeviceBf16* lookup_per_head_norms_packed = nullptr;
    std::array<const DeviceBf16*, Hy41Config::kEngramTotalHeads> lookup_per_head_norms{};

    // Shared value projection [3072, 1536] + bias [3072].
    const DeviceBf16* value_proj_weight = nullptr;
    const DeviceBf16* value_proj_bias = nullptr;

    // Contiguous [4 * 3072, 1536] key weights and [4, 3072] biases.
    const DeviceBf16* key_proj_weights_packed = nullptr;
    const DeviceBf16* key_proj_biases_packed = nullptr;
    std::array<const DeviceBf16*, Hy41Config::kHcMult> key_proj_weights{};
    std::array<const DeviceBf16*, Hy41Config::kHcMult> key_proj_biases{};

    // Contiguous [4, 3072] key/query RMSNorm weights.
    const DeviceBf16* norm_key_weights_packed = nullptr;
    const DeviceBf16* norm_query_weights_packed = nullptr;
    std::array<const DeviceBf16*, Hy41Config::kHcMult> norm_key_weights{};
    std::array<const DeviceBf16*, Hy41Config::kHcMult> norm_query_weights{};

    // Value RMSNorm pre-gamma [3072] and contiguous [4, 3072] per-HC branch scales.
    const DeviceBf16* unified_pre_gamma = nullptr;
    const DeviceBf16* unified_per_hc_scales_packed = nullptr;
    std::array<const DeviceBf16*, Hy41Config::kHcMult> unified_per_hc_scales{};

    // True when [key_proj_weights_packed, value_proj_weight] form one contiguous [15360, 1536] matrix.
    [[nodiscard]] bool has_packed_kv_weights() const noexcept {
        return key_proj_weights_packed != nullptr &&
               value_proj_weight ==
                   key_proj_weights_packed +
                       Hy41Config::kHcMult * Hy41Config::kHiddenSize * Hy41Config::kEngramEmbedDim;
    }

    // True when [key_proj_biases_packed, value_proj_bias] form one contiguous [15360] vector.
    [[nodiscard]] bool has_packed_kv_biases() const noexcept {
        return key_proj_biases_packed != nullptr &&
               value_proj_bias ==
                   key_proj_biases_packed + Hy41Config::kHcMult * Hy41Config::kHiddenSize;
    }
};

// Read-only host mmap view over one native 16-bit BF16 Engram embedding table (~29.5 GiB).
// Never copied into GPU VRAM; kept lossless in native BF16 on host virtual memory.
struct Hy41EngramHostTable {
    size_t layer_idx = 0;
    size_t slot_idx = 0;
    size_t mmap_shard_idx = 0;
    size_t file_offset = 0;
    size_t num_rows = 0;
    size_t head_dim = Hy41Config::kEngramHeadDim;
    size_t nbytes = 0;
    const uint16_t* data = nullptr; // Native 16-bit BF16 [num_rows, 96]
    std::array<uint64_t, Hy41Config::kEngramTotalHeads> head_offsets{};
    const MmapShardPool* mmap_pool = nullptr;

    [[nodiscard]] bool valid() const noexcept {
        return data != nullptr && num_rows > 0 && head_dim == Hy41Config::kEngramHeadDim;
    }

    // Direct row pointer in native 16-bit BF16 (returns nullptr if out of bounds).
    [[nodiscard]] const uint16_t* row_ptr(uint64_t row_idx) const noexcept {
        if (data == nullptr || row_idx >= num_rows) return nullptr;
        return data + row_idx * head_dim;
    }

    // Issue asynchronous OS read-ahead (madvise(MADV_WILLNEED)) for a single row.
    void advise_row_willneed(uint64_t row_idx) const noexcept {
        if (mmap_pool == nullptr || row_idx >= num_rows) return;
        const size_t row_bytes = head_dim * sizeof(uint16_t);
        mmap_pool->advise_willneed(mmap_shard_idx, file_offset + row_idx * row_bytes, row_bytes);
    }

    // Issue asynchronous OS read-ahead for a batch of row indices.
    void advise_rows_willneed(std::span<const uint64_t> rows) const noexcept {
        if (mmap_pool == nullptr) return;
        const size_t row_bytes = head_dim * sizeof(uint16_t);
        for (uint64_t r : rows) {
            if (r < num_rows) {
                mmap_pool->advise_willneed(mmap_shard_idx, file_offset + r * row_bytes, row_bytes);
            }
        }
    }
};

// Single SigLIP2 vision transformer block (27 layers).
struct Hy41VisionLayerWeights {
    const DeviceBf16* input_layernorm_weight = nullptr;          // BF16 [1152]
    const DeviceBf16* input_layernorm_bias = nullptr;            // BF16 [1152]
    const DeviceBf16* q_proj_weight = nullptr;                   // BF16 [1152, 1152]
    const DeviceBf16* q_proj_bias = nullptr;                     // BF16 [1152]
    const DeviceBf16* k_proj_weight = nullptr;                   // BF16 [1152, 1152]
    const DeviceBf16* k_proj_bias = nullptr;                     // BF16 [1152]
    const DeviceBf16* v_proj_weight = nullptr;                   // BF16 [1152, 1152]
    const DeviceBf16* v_proj_bias = nullptr;                     // BF16 [1152]
    const DeviceBf16* o_proj_weight = nullptr;                   // BF16 [1152, 1152]
    const DeviceBf16* o_proj_bias = nullptr;                     // BF16 [1152]
    const DeviceBf16* post_attention_layernorm_weight = nullptr; // BF16 [1152]
    const DeviceBf16* post_attention_layernorm_bias = nullptr;   // BF16 [1152]
    const DeviceBf16* mlp_fc1_weight = nullptr;                  // BF16 [4304, 1152]
    const DeviceBf16* mlp_fc1_bias = nullptr;                    // BF16 [4304]
    const DeviceBf16* mlp_fc2_weight = nullptr;                  // BF16 [1152, 4304]
    const DeviceBf16* mlp_fc2_bias = nullptr;                    // BF16 [1152]
};

// Full SigLIP2 27-layer ViT + 2x2 perceive adapter weights.
struct Hy41VisionWeights {
    bool loaded = false;

    const DeviceBf16* patch_embedding_weight = nullptr;    // BF16 [1152, 3, 16, 16] == [1152, 768]
    const DeviceBf16* patch_embedding_bias = nullptr;      // BF16 [1152]
    const DeviceBf16* position_embedding_weight = nullptr; // BF16 [16385, 1152]

    std::array<Hy41VisionLayerWeights, Hy41Config::kVisionNumLayers> layers{};

    const DeviceBf16* perceive_norm_weight = nullptr;      // BF16 [1152]
    const DeviceBf16* perceive_proj0_weight = nullptr;     // BF16 [4608, 1152, 2, 2] == [4608, 4608]
    const DeviceBf16* perceive_proj0_bias = nullptr;       // BF16 [4608]
    const DeviceBf16* perceive_proj2_weight = nullptr;     // BF16 [3072, 4608, 1, 1] == [3072, 4608]
    const DeviceBf16* perceive_proj2_bias = nullptr;       // BF16 [3072]
    const DeviceBf16* perceive_image_newline = nullptr;    // BF16 [3072]
};

// Single DFly2.1 speculative drafter layer (5 layers, paired with sparse layers {25,29,33,37,41}).
struct Hy41Dfly2LayerWeights {
    size_t dfly_layer_idx = 0;
    size_t target_main_layer = 0;

    const DeviceBf16* input_layernorm = nullptr;          // BF16 [3072]
    const DeviceBf16* post_attention_layernorm = nullptr; // BF16 [3072]

    const DeviceBf16* q_a_proj = nullptr;                 // BF16 [1024, 3072]
    const DeviceBf16* q_a_layernorm = nullptr;            // BF16 [1024]
    Hy41Fp8MatrixView q_b_proj{};                         // F8_E4M3 [8192, 1024] + BF16 [64, 8]
    const DeviceBf16* kv_a_proj_with_mqa = nullptr;       // BF16 [576, 3072]
    const DeviceBf16* kv_a_layernorm = nullptr;           // BF16 [512]
    const DeviceBf16* kv_b_proj = nullptr;                // BF16 [14336, 512]
    Hy41Fp8MatrixView linear_gate{};                      // F8_E4M3 [8192, 3072] + BF16 [64, 24]
    Hy41Fp8MatrixView o_proj{};                           // F8_E4M3 [3072, 8192] + BF16 [24, 64]
    const DeviceBf16* learnable_sink_param = nullptr;     // BF16 [32] (note: BF16 in DFly2)
    const DeviceBf16* post_proj_norm = nullptr;           // BF16 [3072]

    Hy41Fp8MatrixView mlp_gate_proj{};                    // F8_E4M3 [9216, 3072] + BF16 [72, 24]
    Hy41Fp8MatrixView mlp_up_proj{};                      // F8_E4M3 [9216, 3072] + BF16 [72, 24]
    Hy41Fp8MatrixView mlp_down_proj{};                    // F8_E4M3 [3072, 9216] + BF16 [24, 72]

    // True when q_a_proj [1024, 3072] and kv_a_proj_with_mqa [576, 3072] are contiguous.
    [[nodiscard]] bool has_packed_qkv_in() const noexcept {
        return q_a_proj != nullptr && kv_a_proj_with_mqa != nullptr &&
               kv_a_proj_with_mqa ==
                   q_a_proj + Hy41Config::kQLoraRank * Hy41Config::kHiddenSize;
    }
};

// DFly2.1 MTP fuse012 weights.
struct Hy41Dfly2MtpFusionWeights {
    const DeviceBf16* enorm = nullptr;   // BF16 [3072]
    const DeviceBf16* hnorm = nullptr;   // BF16 [3072]
    const DeviceBf16* eh_proj = nullptr; // BF16 [3072, 6144]
    const DeviceBf16* gate = nullptr;    // BF16 [3072]
    const DeviceBf16* gate1 = nullptr;   // BF16 [3072]
    const DeviceBf16* gate2 = nullptr;   // BF16 [3072]
};

// DFly2.1 rank-128 INT4 logit correction weights.
struct Hy41Dfly2LogitCorrectionWeights {
    const DeviceBf16* hidden_norm = nullptr; // BF16 [3072]
    const DeviceBf16* embed_norm = nullptr;  // BF16 [3072]
    const DeviceBf16* slot_scale = nullptr;  // BF16 [7]
    Hy41Int4MatrixView gate_proj{};          // [3072, 6144]
    Hy41Int4MatrixView up_proj{};            // [3072, 6144]
    Hy41Int4MatrixView down_proj{};          // [128, 3072]
    Hy41Int4MatrixView out_proj{};           // [120832, 128]
};

// DFly2.1 confidence head weights.
struct Hy41Dfly2ConfidenceHeadWeights {
    const DeviceBf16* proj_weight = nullptr; // BF16 [1, 3200]
    const DeviceBf16* proj_bias = nullptr;   // BF16 [1]
};

// Complete DFly2.1 speculative drafter weights (all 131 tensors).
struct Hy41Dfly2Weights {
    bool loaded = false;

    std::array<Hy41Dfly2LayerWeights, Hy41Config::kDflyNumLayers> layers{};
    Hy41Dfly2MtpFusionWeights mtp_fusion{};
    const DeviceBf16* final_norm = nullptr;  // BF16 [3072]
    Hy41Fp8MatrixView lm_head{};             // F8_E4M3 [120832, 3072] + BF16 [944, 24]
    Hy41Dfly2LogitCorrectionWeights logit_correction{};
    Hy41Dfly2ConfidenceHeadWeights confidence_head{};
};

// ============================================================================
// Top-level Hy4.1-flash-INT4 weight container & parallel loader
// ============================================================================

struct Hy41LoadStats {
    double index_scan_ms = 0.0;
    double validate_ms = 0.0;
    double pool_alloc_ms = 0.0;
    double weights_h2d_ms = 0.0;
    double int4_repack_ms = 0.0;
    double engram_mmap_ms = 0.0;
    double total_ms = 0.0;
    size_t loaded_gpu_bytes = 0;
    size_t mapped_engram_bytes = 0;
};

class Hy41Weights {
public:
    Hy41Weights() = default;
    ~Hy41Weights() = default;

    Hy41Weights(const Hy41Weights&) = delete;
    Hy41Weights& operator=(const Hy41Weights&) = delete;
    Hy41Weights(Hy41Weights&& other) noexcept;
    Hy41Weights& operator=(Hy41Weights&& other) noexcept;

    // Parallel load of all 132 shards from <model_dir>.
    // Throws std::runtime_error in CPU-only builds (Q4_CUDA=OFF) for GPU weight allocation.
    static Hy41Weights load(const std::filesystem::path& model_dir,
                            const Hy41LoadOptions& opts = {});

    // Pure-CPU load of ONLY the 4 native 16-bit BF16 Engram mmap tables + lookup_table
    // (0 VRAM usage; works in both Q4_CUDA=ON and Q4_CUDA=OFF builds).
    static Hy41Weights load_engram_host_only(const std::filesystem::path& model_dir,
                                             size_t num_threads = 8);

    // Global model tensors.
    const DeviceBf16* embed_tokens() const noexcept { return embed_tokens_; }
    const DeviceBf16* lm_head() const noexcept { return lm_head_; }
    const DeviceBf16* final_norm() const noexcept { return final_norm_; }
    const Hy41HcHeadWeights& hc_head() const noexcept { return hc_head_; }

    // 42 decoder layers.
    const std::array<Hy41LayerWeights, Hy41Config::kNumLayers>& layers() const noexcept {
        return layers_;
    }
    const Hy41LayerWeights& layer(size_t idx) const noexcept { return layers_[idx]; }

    // 4 Engram layers (small GPU weights + native 16-bit BF16 host mmap tables + lookup table).
    bool has_engram() const noexcept { return engram_loaded_; }
    const std::array<Hy41EngramLayerWeights, Hy41Config::kNumEngramLayers>& engram_layers() const noexcept {
        return engram_layers_;
    }
    const Hy41EngramLayerWeights& engram_layer(size_t slot) const noexcept {
        return engram_layers_[slot];
    }
    const std::array<Hy41EngramHostTable, Hy41Config::kNumEngramLayers>& engram_tables() const noexcept {
        return engram_tables_;
    }
    const Hy41EngramHostTable& engram_table(size_t slot) const noexcept {
        return engram_tables_[slot];
    }
    std::span<const int32_t> engram_lookup_table() const noexcept {
        return engram_lookup_table_;
    }

    // SigLIP2 vision encoder.
    bool has_vision() const noexcept { return vision_.loaded; }
    const Hy41VisionWeights& vision() const noexcept { return vision_; }

    // DFly2.1 speculative drafter.
    bool has_dfly2() const noexcept { return dfly2_.loaded; }
    const Hy41Dfly2Weights& dfly2() const noexcept { return dfly2_; }

    const Hy41WeightBudget& budget() const noexcept { return budget_; }
    const Hy41LoadStats& stats() const noexcept { return stats_; }

private:
    void rebind_engram_pool_pointers() noexcept;

    const DeviceBf16* embed_tokens_ = nullptr; // BF16 [120832, 3072]
    const DeviceBf16* lm_head_ = nullptr;      // BF16 [120832, 3072]
    const DeviceBf16* final_norm_ = nullptr;   // BF16 [3072]
    Hy41HcHeadWeights hc_head_{};

    std::array<Hy41LayerWeights, Hy41Config::kNumLayers> layers_{};

    bool engram_loaded_ = false;
    std::array<Hy41EngramLayerWeights, Hy41Config::kNumEngramLayers> engram_layers_{};
    std::array<Hy41EngramHostTable, Hy41Config::kNumEngramLayers> engram_tables_{};
    std::vector<int32_t> engram_lookup_table_{}; // I32 [120818] on host

    Hy41VisionWeights vision_{};
    Hy41Dfly2Weights dfly2_{};

    Hy41WeightBudget budget_{};
    Hy41LoadStats stats_{};

    // Dedicated read-only mmap pool covering ONLY the 4 Engram shards (~118.02 GiB).
    MmapShardPool engram_mmap_pool_{};

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    // 4 large contiguous 256-byte-aligned GPU pools (~82.6 GiB total).
    CudaDeviceBuffer<std::byte> int4_packed_pool_{};
    CudaDeviceBuffer<std::byte> fp8_weight_pool_{};
    CudaDeviceBuffer<std::byte> bf16_pool_{};
    CudaDeviceBuffer<std::byte> fp32_pool_{};
#endif
};

} // namespace q4::engine::hy41
