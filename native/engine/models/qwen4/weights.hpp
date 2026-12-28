#pragma once

#include "engine/core/arena.hpp"
#include "engine/core/weight_budget.hpp"
#include "engine/models/qwen4/expert_pack.hpp"
#include "model.hpp"
#include "ple.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/core/cuda_raii.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

#define Q4_ENGINE_HAS_GPU_PLE 1

namespace q4::engine {

// Exact Qwen4-35B-A3B-FP8 architecture constants matching
// q4::Shape and q4engine/sm120/{gdn,moe,ple,head,qsa_index,qsa_attention,prefix}.py.
inline constexpr size_t kLayers = q4::Shape::layers; // 40
inline constexpr size_t kGdnLayers = 30;
inline constexpr size_t kQsaLayers = 10;
inline constexpr size_t kHidden = q4::Shape::hidden; // 2048
static_assert(kVocab == q4::Shape::vocab, "kVocab mismatch"); // 248320
inline constexpr size_t kMaxLength = q4::Shape::max_length; // 1048576

// Hyper-Connection dimensions.
inline constexpr size_t kHcStreams = q4::Shape::hc; // 4
inline constexpr size_t kHcDim = kHcStreams * kHidden; // 8192
inline constexpr size_t kHcRank = q4::Shape::rank; // 256
inline constexpr size_t kHcInjectRows = 4;
inline constexpr size_t kHcPadRows = 12; // F.pad([down, inject], (0, 0, 0, 12))
inline constexpr size_t kHcPackedRows = kHcRank + kHcInjectRows + kHcPadRows; // 272

// GDN dimensions (30 layers: layer % 4 != 3).
inline constexpr size_t kGdnQkvRows = 8192;
inline constexpr size_t kGdnZRows = 4096;
inline constexpr size_t kGdnQkvzRows = kGdnQkvRows + kGdnZRows; // 12288
inline constexpr size_t kGdnBaRows = 64; // 32 b + 32 a
inline constexpr size_t kGdnQkvzbaRows = kGdnQkvzRows + kGdnBaRows; // 12352
static_assert(kGdnQkvzbaRows % 64 == 0, "kGdnQkvzbaRows must be 64-row aligned");
inline constexpr size_t kGdnHeads = 32;
inline constexpr size_t kGdnHeadDim = 128;
inline constexpr size_t kGdnOutCols = 4096;
inline constexpr size_t kGdnConvK = 4;

// QSA dimensions (10 layers: layer % 4 == 3).
inline constexpr size_t kQsaQRows = 8192;
inline constexpr size_t kQsaKRows = 512;
inline constexpr size_t kQsaVRows = 512;
inline constexpr size_t kQsaQkvRows = kQsaQRows + kQsaKRows + kQsaVRows; // 9216
inline constexpr size_t kQsaIdxRows = 640;
inline constexpr size_t kQsaQkvIdxRows = kQsaQkvRows + kQsaIdxRows; // 9856
inline constexpr size_t kQsaOCols = 4096;
inline constexpr size_t kQsaHeadDim = 256;
inline constexpr size_t kQsaIdxHeadDim = 128;

// MoE dimensions (native FP8 E4M3 128x128 block-scaled routed experts + BF16 shared expert).
inline constexpr size_t kExperts = q4::Shape::experts; // 256
inline constexpr size_t kActiveExperts = q4::Shape::active; // 8
inline constexpr size_t kExpertIntermediate = q4::Expert::width; // 512
inline constexpr size_t kExpertGateUpRows = 2 * kExpertIntermediate; // 1024
inline constexpr size_t kFp8Block = q4::Expert::block; // 128
inline constexpr size_t kExpertW13PerExpertBytes = kExpertGateUpRows * kHidden; // 2 MiB
inline constexpr size_t kExpertW2PerExpertBytes = kHidden * kExpertIntermediate; // 1 MiB
inline constexpr size_t kExpertW13ScalePerExpertElems =
    (kExpertGateUpRows / kFp8Block) * (kHidden / kFp8Block); // 8 * 16 = 128 floats
inline constexpr size_t kExpertW2ScalePerExpertElems =
    (kHidden / kFp8Block) * (kExpertIntermediate / kFp8Block); // 16 * 4 = 64 floats
inline constexpr size_t kExpertW13LayerBytes = kExperts * kExpertW13PerExpertBytes;
inline constexpr size_t kExpertW2LayerBytes = kExperts * kExpertW2PerExpertBytes;
inline constexpr size_t kExpertW13ScaleLayerElems = kExperts * kExpertW13ScalePerExpertElems;
inline constexpr size_t kExpertW2ScaleLayerElems = kExperts * kExpertW2ScalePerExpertElems;

// Layer 1 PLE dimensions (original FP8 table on host, BF16 projections on GPU).
inline constexpr size_t kPleLayer = 1;
inline constexpr size_t kPleHeads = q4::PleTable::heads; // 16
inline constexpr size_t kPleHeadWidth = q4::PleTable::width; // 128
inline constexpr size_t kPleEmbedDim = kPleHeads * kPleHeadWidth; // 2048
inline constexpr size_t kPleShards = q4::PleTable::shards; // 128
inline constexpr size_t kPleRowsPerShard = q4::PleTable::rows_per_shard; // 1250028
inline constexpr size_t kPleTotalRows = kPleShards * kPleRowsPerShard; // 160003584
inline constexpr size_t kPleKeyRows = 8192;
inline constexpr size_t kPleValueRows = 2048;
inline constexpr size_t kPleKvRows = kPleKeyRows + kPleValueRows; // 10240
inline constexpr size_t kPleConvK = 4;

inline constexpr bool is_qsa_layer(size_t layer) noexcept {
    return q4::Shape::qsa(layer);
}
inline constexpr bool is_gdn_layer(size_t layer) noexcept {
    return layer < kLayers && !q4::Shape::qsa(layer);
}

inline constexpr size_t dtype_itemsize(std::string_view dtype) noexcept {
    if (dtype == "BF16" || dtype == "F16") return 2;
    if (dtype == "F8_E4M3" || dtype == "U8" || dtype == "I8") return 1;
    if (dtype == "F32" || dtype == "I32") return 4;
    if (dtype == "I64") return 8;
    return 0;
}

struct TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<size_t> shape;

    size_t numel() const noexcept {
        if (shape.empty()) return 0;
        size_t n = 1;
        for (size_t d : shape) n *= d;
        return n;
    }
    size_t expected_bytes() const noexcept {
        return numel() * dtype_itemsize(dtype);
    }
};

struct ValidationReport {
    size_t checked_tensors{};
    size_t bf16_bytes{};
    size_t fp8_expert_bytes{};
    size_t fp32_scale_bytes{};
    size_t ple_table_bytes{};
    size_t other_bytes{};
};

struct FiniteCheckResult {
    bool ok = true;
    size_t first_bad_index = 0;
    uint32_t bad_bits = 0; // BF16 bits or FP32 bits of first invalid element
};

// Pure-CPU tensor spec builders matching Qwen4-35B-A3B-FP8 checkpoint names.
std::string layer_prefix(size_t layer);
std::vector<TensorSpec> expected_global_specs();
std::vector<TensorSpec> expected_layer_specs(size_t layer, bool include_experts = true);
std::vector<TensorSpec> expected_ple_table_specs();
std::vector<TensorSpec> expected_all_text_specs(bool include_experts = true,
                                                bool include_ple_table = true);

// Hardened pure-CPU validation helpers enforcing accuracy red lines.
// Rejects any E8M0 / UE8M0 / MXFP scale dtype case-insensitively.
bool is_forbidden_scale_dtype(std::string_view dtype) noexcept;

// Overflow-safe expected byte count for a TensorSpec.
size_t checked_expected_bytes(const TensorSpec& spec);

// Strictly validates a single TensorView against its expected spec:
// rejects forbidden E8M0/UE8M0 dtypes, unknown dtypes, dtype/shape mismatches,
// truncated tensors, and oversized tensors.
void validate_tensor_view(std::string_view name,
                          const q4::TensorView& tv,
                          const TensorSpec& spec);

// Fast optional SIMD-accelerated NaN/Inf check helpers for dense BF16 & FP32 scales.
FiniteCheckResult check_bf16_finite(std::span<const uint16_t> values) noexcept;
FiniteCheckResult check_fp32_scales(std::span<const float> scales,
                                    bool require_positive = true) noexcept;
void validate_bf16_finite_or_throw(std::span<const uint16_t> values,
                                   std::string_view tensor_name);
void validate_fp32_scales_or_throw(std::span<const float> scales,
                                   std::string_view tensor_name,
                                   bool require_positive = true);

// Validates every checkpoint tensor name, dtype, shape, and byte size against q4::Model.
// Enforces PLAN.md accuracy red lines: no E8M0/UE8M0, native F8_E4M3 + F32 scale_inv,
// BF16 dense, original F8_E4M3 PLE shards, and zero truncation/shape mismatches.
ValidationReport validate_checkpoint_layout(const q4::Model& model,
                                            bool check_experts = true,
                                            bool check_ple_table = true);

// Exact VRAM/host-RAM budget calculator for all 40 layers, experts, PLE, and scratch.
WeightBudget calculate_weight_budget(const LoadOptions& opts = {});

// Pure-CPU offset layout planner for the 3 contiguous 256-byte-aligned GPU pools.
struct HcOffsets {
    size_t norm{};
    size_t packed_down_inject{};
    size_t up{};
};

struct GdnOffsets {
    size_t in_proj_qkvz{};
    size_t in_proj_ba{};
    size_t out_proj{};
    size_t conv1d{};
    size_t a_log{};
    size_t dt_bias{};
    size_t norm{};
    size_t in_proj_qkvzba{};
};

struct QsaOffsets {
    size_t qkv_idx_proj{};
    size_t o_proj{};
    size_t q_norm{};
    size_t k_norm{};
    size_t indexer_q_norm{};
    size_t indexer_k_norm{};
};

struct MlpOffsets {
    size_t router{};
    size_t shared_expert_gate{};
    size_t shared_expert_gate_up{};
    size_t shared_expert_down{};
    size_t w13{};
    size_t w2{};
    size_t w13_scale_inv{};
    size_t w2_scale_inv{};
};

struct PleDenseOffsets {
    size_t kv_proj{};
    size_t norm_key{};
    size_t norm_query{};
    size_t norm_conv{};
    size_t conv1d{};
    size_t weight_scale{};
};

struct LayerOffsets {
    HcOffsets attn_hc{};
    HcOffsets mlp_hc{};
    GdnOffsets gdn{};
    QsaOffsets qsa{};
    MlpOffsets mlp{};
};

struct FinalHcOffsets {
    size_t norm{};
    size_t down{};
    size_t up{};
};

struct WeightPoolLayout {
    size_t dense_bf16_bytes{};
    size_t fp8_expert_bytes{};
    size_t fp32_scale_bytes{};
    size_t embed_tokens{};
    size_t lm_head{};
    FinalHcOffsets final_hc{};
    PleDenseOffsets ple{};
    std::array<LayerOffsets, kLayers> layers{};
};

WeightPoolLayout plan_weight_pools(bool include_experts = true,
                                   size_t alignment = kArenaAlignment);

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

struct HcWeights {
    q4::BF16* norm{};
    q4::BF16* packed_down_inject{}; // [272, 8192] (256 down + 4 inject + 12 zero-pad)
    q4::BF16* up{};                 // [8192, 256]
};

struct GdnLayerWeights {
    q4::BF16* in_proj_qkvz{};   // [12288, 2048]
    q4::BF16* in_proj_ba{};     // [64, 2048]
    q4::BF16* out_proj{};       // [2048, 4096]
    q4::BF16* conv1d{};         // [8192, 4] (checkpoint [8192, 1, 4])
    q4::BF16* a_log{};          // [32]
    q4::BF16* dt_bias{};        // [32]
    q4::BF16* norm{};           // [128]
    q4::BF16* in_proj_qkvzba{}; // [12352, 2048] (contiguous qkvz + ba)
};

struct QsaLayerWeights {
    q4::BF16* qkv_idx_proj{};   // [9856, 2048] = [q 8192, k 512, v 512, idx_qk 640]
    q4::BF16* o_proj{};         // [2048, 4096]
    q4::BF16* q_norm{};         // [256]
    q4::BF16* k_norm{};         // [256]
    q4::BF16* indexer_q_norm{}; // [128]
    q4::BF16* indexer_k_norm{}; // [128]
};

// Native FP8 E4M3 128x128 block-scaled routed experts with original FP32 scale_inv.
// ZERO E8M0 requantization or mutation.
struct ExpertGroupWeights {
    std::uint8_t* w13{};  // [256, 1024, 2048] F8_E4M3 bytes (gate then up per expert)
    float* w13_scale_inv{}; // [256, 8, 16] F32
    std::uint8_t* w2{};   // [256, 2048, 512] F8_E4M3 bytes
    float* w2_scale_inv{};  // [256, 16, 4] F32
};

struct MlpWeights {
    q4::BF16* router{};                // [256, 2048]
    q4::BF16* shared_expert_gate{};    // [1, 2048]
    q4::BF16* shared_expert_gate_up{}; // [1024, 2048] (gate then up)
    q4::BF16* shared_expert_down{};    // [2048, 512]
    ExpertGroupWeights experts{};
};

struct PleDenseWeights {
    q4::BF16* kv_proj{};      // [10240, 2048] (key 8192 then value 2048)
    q4::BF16* norm_key{};     // [8192]
    q4::BF16* norm_query{};   // [8192]
    q4::BF16* norm_conv{};    // [8192]
    q4::BF16* conv1d{};       // [8192, 4] (checkpoint [8192, 1, 4])
    q4::BF16* weight_scale{}; // [1]
    uint16_t weight_scale_bits{};
};

struct LayerWeights {
    size_t layer_index{};
    bool is_qsa{};
    HcWeights attn_hc{};
    HcWeights mlp_hc{};
    GdnLayerWeights gdn{};
    QsaLayerWeights qsa{};
    MlpWeights mlp{};
};

struct FinalHcWeights {
    q4::BF16* norm{}; // [8192]
    q4::BF16* down{}; // [256, 8192]
    q4::BF16* up{};   // [8192, 256]
};

// Host-pinned staging buffer + pre-allocated device buffer for async H2D transfer
// of raw Layer-1 FP8 E4M3 PLE lookup rows (zero lossy expansion on host).
class PleStagingBuffer {
public:
    explicit PleStagingBuffer(size_t max_tokens);
    ~PleStagingBuffer();
    PleStagingBuffer(const PleStagingBuffer&) = delete;
    PleStagingBuffer& operator=(const PleStagingBuffer&) = delete;

    // Computes n-gram IDs on host, reads raw FP8 rows via q4::PleTable into pinned
    // host memory, and enqueues cudaMemcpyAsync H2D onto `stream`.
    // Returns the number of physical row reads performed.
    [[nodiscard]] size_t lookup_and_stage_async(const q4::PleTable& table,
                                                std::span<const int64_t> tokens,
                                                q4::PleTable::History prior,
                                                q4::PleTable::History& next_prior,
                                                cudaStream_t stream);

    std::uint8_t* host_raw() noexcept { return host_raw_.get(); }
    const std::uint8_t* host_raw() const noexcept { return host_raw_.get(); }
    std::uint8_t* device_raw() noexcept { return device_raw_.get(); }
    const std::uint8_t* device_raw() const noexcept { return device_raw_.get(); }
    size_t max_tokens() const noexcept { return max_tokens_; }
    size_t bytes() const noexcept { return max_tokens_ * kPleEmbedDim; }

private:
    size_t max_tokens_{};
    CudaPinnedBuffer<std::uint8_t> host_raw_{};
    CudaDeviceBuffer<std::uint8_t> device_raw_{};
    std::vector<int64_t> ngram_ids_;
};

// Owns all 40-layer Qwen4-35B-A3B-FP8 device weights in three contiguous
// 256-byte-aligned pools (dense BF16, native FP8 E4M3 experts, FP32 scale_inv),
// plus read-only q4::PleTable integration and async H2D staging buffer.
class EngineWeights {
public:
    EngineWeights(const q4::Model& model, const LoadOptions& opts = {});
    ~EngineWeights();
    EngineWeights(const EngineWeights&) = delete;
    EngineWeights& operator=(const EngineWeights&) = delete;

    // Enforces BF16 projections with FP32 accumulation (no reduced-precision reduction).
    static void enforce_fp32_accumulation(cublasHandle_t handle) {
        Q4_CHECK(cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    }

    const q4::BF16* embed_tokens() const noexcept { return embed_tokens_; }
    const q4::BF16* lm_head() const noexcept { return lm_head_; }
    const FinalHcWeights& final_hc() const noexcept { return final_hc_; }
    const PleDenseWeights& ple_dense() const noexcept { return ple_dense_; }
    const LayerWeights& layer(size_t i) const { return layers_.at(i); }
    const std::array<LayerWeights, kLayers>& layers() const noexcept { return layers_; }
    // Flat O(1)-indexed contiguous 256B-aligned per-layer expert descriptors (zero pointer chasing).
    const std::array<ExpertGroupWeights, kLayers>& layer_experts() const noexcept {
        return layer_experts_;
    }

    const q4::PleTable& ple_table() const noexcept { return ple_table_; }
    PleStagingBuffer& ple_staging() noexcept { return ple_staging_; }
    const PleStagingBuffer& ple_staging() const noexcept { return ple_staging_; }

    bool ple_table_on_gpu() const noexcept { return static_cast<bool>(ple_table_gpu_); }
    const uint8_t* ple_table_gpu() const noexcept { return ple_table_gpu_.get(); }
    void stage_ple_ids_gpu_async(std::span<const int64_t> ids, cudaStream_t stream);

    const WeightBudget& budget() const noexcept { return budget_; }
    const WeightPoolLayout& layout() const noexcept { return layout_; }
    const ValidationReport& validation() const noexcept { return validation_; }

private:
    ValidationReport validation_{};
    WeightBudget budget_{};
    WeightPoolLayout layout_{};

    CudaDeviceBuffer<std::byte> dense_bf16_pool_{};
    CudaDeviceBuffer<std::byte> fp8_expert_pool_{};
    CudaDeviceBuffer<std::byte> fp32_scale_pool_{};

    q4::BF16* embed_tokens_{};
    q4::BF16* lm_head_{};
    FinalHcWeights final_hc_{};
    PleDenseWeights ple_dense_{};
    std::array<LayerWeights, kLayers> layers_{};
    std::array<ExpertGroupWeights, kLayers> layer_experts_{};

    q4::PleTable ple_table_;
    PleStagingBuffer ple_staging_;

    CudaDeviceBuffer<uint8_t> ple_table_gpu_{};
    CudaDeviceBuffer<int64_t> ple_ids_dev_{};
    CudaPinnedBuffer<int64_t> ple_ids_host_{};
    size_t ple_ids_cap_{};
};

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
