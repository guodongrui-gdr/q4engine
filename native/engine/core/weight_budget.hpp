#pragma once

#include <cstddef>
#include <filesystem>

namespace q4::engine {

inline constexpr size_t kDefaultQwen4Vocab = 248320;
inline constexpr size_t kVocab = kDefaultQwen4Vocab;

struct LoadOptions {
    size_t num_threads = 8;
    size_t io_chunk_bytes = 12u << 20; // 12 MiB per worker staging slot (exact 4 experts)
    size_t ple_max_staging_tokens = 8192;
    size_t scratch_arena_bytes = 0;
    bool validate_scales = true;
    bool load_experts = true;
    // PLE placement flags: ple_table_on_gpu keeps the raw FP8 table resident in VRAM
    // (zero host pread); pin_full_ple_table is budget-modeling only.
    bool ple_table_on_gpu = false;
    bool pin_full_ple_table = false;
    // Fast optional NaN/Inf check for dense BF16 weights during host staging.
    bool validate_dense_bf16 = false;
    // Enable OS read-ahead (madvise(MADV_WILLNEED) / posix_fadvise) and THP pinned staging.
    bool enable_readahead = true;
    // Optional checkpoint directory path; when non-empty, enables read-only mmap +
    // madvise(MADV_WILLNEED) + streaming host copy into THP pinned rings.
    std::filesystem::path model_dir{};
};

struct WeightBudget {
    // BF16 dense components (bytes).
    size_t embed_tokens_bytes{};
    size_t lm_head_bytes{};
    size_t final_hc_bytes{};
    size_t gdn_layers_dense_bytes{};
    size_t qsa_layers_dense_bytes{};
    size_t mlp_dense_bytes{};
    size_t ple_dense_bytes{};
    size_t hc_padding_bytes{};
    size_t dense_bf16_unaligned_bytes{};
    size_t dense_bf16_aligned_bytes{};

    // Native FP8 E4M3 routed experts + FP32 128x128 scale_inv (ZERO E8M0 mutation).
    size_t fp8_expert_weights_bytes{};
    size_t fp8_expert_weights_aligned_bytes{};
    size_t fp32_expert_scales_bytes{};
    size_t fp32_expert_scales_aligned_bytes{};

    // Layer 1 PLE original FP8 table + metadata.
    size_t ple_table_fp8_bytes{};
    size_t ple_metadata_bytes{};

    // Staging & scratch.
    size_t ple_staging_host_bytes{};
    size_t ple_staging_device_bytes{};
    size_t scratch_arena_bytes{};

    // Placement flags reflected from LoadOptions.
    bool ple_table_on_gpu{};
    bool pin_full_ple_table{};

    size_t total_vram_weights_bytes() const noexcept {
        return dense_bf16_aligned_bytes +
               fp8_expert_weights_aligned_bytes +
               fp32_expert_scales_aligned_bytes +
               (ple_table_on_gpu ? ple_table_fp8_bytes : 0);
    }
    size_t total_vram_bytes() const noexcept {
        return total_vram_weights_bytes() + ple_staging_device_bytes + scratch_arena_bytes;
    }
    size_t total_host_ram_bytes() const noexcept {
        const size_t full_ple = (!ple_table_on_gpu && pin_full_ple_table) ? ple_table_fp8_bytes : 0;
        return full_ple + ple_metadata_bytes + ple_staging_host_bytes;
    }
};

} // namespace q4::engine
