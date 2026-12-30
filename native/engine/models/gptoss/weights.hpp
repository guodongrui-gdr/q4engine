#pragma once

#include "engine/core/arena.hpp"
#include "engine/core/fast_loader.hpp"
#include "engine/models/gptoss/config.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "engine/core/cuda_raii.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine::gptoss {

// ============================================================================
// Pure-CPU tensor specifications, checkpoint validation, and VRAM planning
// ============================================================================

struct GptOssTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<size_t> shape;

    [[nodiscard]] size_t expected_bytes() const noexcept;
};

// Returns the complete list of expected checkpoint tensors for the given model
// shape (687 tensors totaling 65,248,815,744 bytes for gpt-oss-120b).
[[nodiscard]] std::vector<GptOssTensorSpec> build_gptoss_expected_tensors(
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b());

struct GptOssValidationReport {
    size_t tensor_count = 0;
    size_t total_bytes = 0;
    size_t shard_count = 0;
    double scan_ms = 0.0;
};

// Validates every tensor name, dtype, shape, and byte length in an already
// scanned safetensors directory, rejecting any missing or unexpected tensors.
[[nodiscard]] GptOssValidationReport validate_gptoss_checkpoint(
    const SafetensorsDirectory& dir,
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b());

// Opens a safetensors checkpoint directory on CPU (0 VRAM) and validates all
// tensors against the expected layout.
[[nodiscard]] GptOssValidationReport validate_gptoss_checkpoint_dir(
    const std::filesystem::path& model_dir,
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b());

// Exact byte offsets for one transformer layer inside the two GPU weight pools.
// q_weight/k_weight/v_weight and q_bias/k_bias/v_bias are stored back-to-back
// inside qkv_weight and qkv_bias so fused QKV projections require zero extra
// copies or VRAM.
struct GptOssLayerLayoutOffsets {
    // Offsets inside bf16_pool (bytes).
    size_t input_layernorm = 0;
    size_t post_attention_layernorm = 0;
    size_t qkv_weight = 0;
    size_t q_weight = 0;
    size_t k_weight = 0;
    size_t v_weight = 0;
    size_t qkv_bias = 0;
    size_t q_bias = 0;
    size_t k_bias = 0;
    size_t v_bias = 0;
    size_t o_weight = 0;
    size_t o_bias = 0;
    size_t attn_sinks = 0;
    size_t router_weight = 0;
    size_t router_bias = 0;
    size_t gate_up_bias = 0;
    size_t down_bias = 0;

    // Offsets inside mxfp4_pool (bytes).
    size_t gate_up_blocks = 0;
    size_t gate_up_scales = 0;
    size_t down_blocks = 0;
    size_t down_scales = 0;
};

struct GptOssWeightBudget {
    size_t bf16_pool_bytes = 0;
    size_t mxfp4_pool_bytes = 0;
    size_t total_vram_bytes = 0;
    size_t raw_checkpoint_bytes = 0;

    // Top-level tensor byte offsets inside bf16_pool.
    size_t embed_off = 0;
    size_t norm_off = 0;
    size_t lm_head_off = 0;

    std::vector<GptOssLayerLayoutOffsets> layers;
};

// Computes 256-byte-aligned GPU pool offsets and total VRAM requirements for
// all BF16 and MXFP4 weights.
[[nodiscard]] GptOssWeightBudget plan_gptoss_weight_budget(
    const GptOssRuntimeShape& shape = GptOssRuntimeShape::gptoss_120b());

struct GptOssLoadStats {
    double index_scan_ms = 0.0;
    double h2d_ms = 0.0;
    size_t total_bytes = 0;
    size_t shard_count = 0;
    size_t tensor_count = 0;

    [[nodiscard]] double effective_gb_per_sec() const noexcept {
        if (h2d_ms <= 0.0 || total_bytes == 0u) {
            return 0.0;
        }
        return (static_cast<double>(total_bytes) / 1.0e9) / (h2d_ms / 1000.0);
    }
};

struct GptOssLoadOptions {
    bool validate_all = true;
    GptOssRuntimeShape shape = GptOssRuntimeShape::gptoss_120b();
    size_t num_threads = 12;
    size_t num_streams = 2;
    size_t io_chunk_bytes = 16u << 20; // 16 MiB staging slot
    bool enable_readahead = true;
    bool nontemporal_copy = true;
    bool use_pread = true; // Direct pread into pinned staging ring without mmap/munmap overhead
};

// ============================================================================
// GPU device weight views and parallel loader
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// Typed device pointers for a single gpt-oss transformer layer.
struct GptOssLayerWeights {
    const __nv_bfloat16* input_layernorm = nullptr;          // [hidden_size]
    const __nv_bfloat16* post_attention_layernorm = nullptr; // [hidden_size]
    const __nv_bfloat16* qkv_weight = nullptr;               // [q_dim + 2*kv_dim, hidden_size]
    const __nv_bfloat16* qkv_bias = nullptr;                 // [q_dim + 2*kv_dim]
    const __nv_bfloat16* o_weight = nullptr;                 // [hidden_size, q_dim]
    const __nv_bfloat16* o_bias = nullptr;                   // [hidden_size]
    const __nv_bfloat16* attn_sinks = nullptr;               // [num_q_heads]
    const __nv_bfloat16* router_weight = nullptr;            // [num_experts, hidden_size]
    const __nv_bfloat16* router_bias = nullptr;              // [num_experts]
    const uint8_t* gate_up_blocks = nullptr;                 // [num_experts, 2*inter, hidden/32, 16]
    const uint8_t* gate_up_scales = nullptr;                 // [num_experts, 2*inter, hidden/32]
    const __nv_bfloat16* gate_up_bias = nullptr;             // [num_experts, 2*inter]
    const uint8_t* down_blocks = nullptr;                    // [num_experts, hidden, inter/32, 16]
    const uint8_t* down_scales = nullptr;                    // [num_experts, hidden, inter/32]
    const __nv_bfloat16* down_bias = nullptr;                // [num_experts, hidden]
};

// Owns all gpt-oss GPU weights in two contiguous 256-byte-aligned device pools
// (BF16 dense/bias/norm weights and U8 MXFP4 expert blocks/scales).
class GptOssWeights {
public:
    GptOssWeights() noexcept = default;
    ~GptOssWeights() noexcept = default;

    GptOssWeights(const GptOssWeights&) = delete;
    GptOssWeights& operator=(const GptOssWeights&) = delete;

    GptOssWeights(GptOssWeights&& other) noexcept;
    GptOssWeights& operator=(GptOssWeights&& other) noexcept;

    [[nodiscard]] bool is_loaded() const noexcept {
        return static_cast<bool>(bf16_pool_) &&
               static_cast<bool>(mxfp4_pool_) &&
               embed_tokens != nullptr &&
               final_norm != nullptr &&
               lm_head != nullptr &&
               layers.size() == shape.num_layers &&
               shape.num_layers > 0u;
    }

    [[nodiscard]] const CudaDeviceBuffer<std::byte>& bf16_pool() const noexcept {
        return bf16_pool_;
    }
    [[nodiscard]] const CudaDeviceBuffer<std::byte>& mxfp4_pool() const noexcept {
        return mxfp4_pool_;
    }

    const __nv_bfloat16* embed_tokens = nullptr; // [vocab_size, hidden_size]
    const __nv_bfloat16* final_norm = nullptr;   // [hidden_size]
    const __nv_bfloat16* lm_head = nullptr;      // [vocab_size, hidden_size]
    std::vector<GptOssLayerWeights> layers;
    GptOssRuntimeShape shape{};
    GptOssLoadStats stats{};
    GptOssWeightBudget budget{};

private:
    friend GptOssWeights load_gptoss_weights(const SafetensorsDirectory& dir,
                                             const GptOssLoadOptions& opts);
    friend GptOssWeights load_gptoss_weights(const std::filesystem::path& model_dir,
                                             const GptOssLoadOptions& opts);

    CudaDeviceBuffer<std::byte> bf16_pool_{};
    CudaDeviceBuffer<std::byte> mxfp4_pool_{};
};

// Streams all gpt-oss checkpoint shards from disk directly into the two
// contiguous GPU pools, placing Q/K/V weights and biases directly at their
// contiguous fused qkv_weight and qkv_bias offsets.
[[nodiscard]] GptOssWeights load_gptoss_weights(
    const SafetensorsDirectory& dir,
    const GptOssLoadOptions& opts = {});

[[nodiscard]] GptOssWeights load_gptoss_weights(
    const std::filesystem::path& model_dir,
    const GptOssLoadOptions& opts = {});

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine::gptoss
