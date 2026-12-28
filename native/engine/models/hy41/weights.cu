#include "engine/models/hy41/weights.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#endif

namespace q4::engine::hy41 {

namespace {

constexpr size_t hy41_dtype_itemsize(std::string_view dtype) noexcept {
    if (dtype == "BF16" || dtype == "F16") return 2u;
    if (dtype == "F8_E4M3" || dtype == "U8" || dtype == "I8") return 1u;
    if (dtype == "F32" || dtype == "I32") return 4u;
    if (dtype == "I64") return 8u;
    return 0u;
}

bool is_forbidden_scale_dtype(std::string_view dtype) noexcept {
    std::string upper;
    upper.reserve(dtype.size());
    for (unsigned char c : dtype) {
        upper.push_back(static_cast<char>(std::toupper(c)));
    }
    return upper.find("E8M0") != std::string::npos ||
           upper.find("MXFP") != std::string::npos;
}

std::string format_shape(const std::vector<size_t>& shape) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << shape[i];
    }
    oss << "]";
    return oss.str();
}

constexpr size_t engram_slot_total_rows(size_t slot) noexcept {
    size_t total = 0;
    for (size_t h = 0; h < Hy41Config::kEngramTotalHeads; ++h) {
        total += static_cast<size_t>(Hy41Config::kEngramHeadPrimes[slot][h]);
    }
    return total;
}

constexpr std::array<uint64_t, Hy41Config::kEngramTotalHeads> engram_slot_head_offsets(
    size_t slot) noexcept {
    std::array<uint64_t, Hy41Config::kEngramTotalHeads> offsets{};
    uint64_t acc = 0;
    for (size_t h = 0; h < Hy41Config::kEngramTotalHeads; ++h) {
        offsets[h] = acc;
        acc += Hy41Config::kEngramHeadPrimes[slot][h];
    }
    return offsets;
}

std::string layer_prefix(size_t layer_idx) {
    return "model.layers." + std::to_string(layer_idx) + ".";
}

std::string vision_layer_prefix(size_t layer_idx) {
    return "vit.layers." + std::to_string(layer_idx) + ".";
}

std::string dfly_layer_prefix(size_t layer_idx) {
    return "model.dfly_layers." + std::to_string(layer_idx) + ".";
}

// ============================================================================
// Exact pool offset plan shared by estimate_hy41_budget() and Hy41Weights::load()
// ============================================================================

struct Fp8Offsets {
    size_t weight = 0; // inside fp8_weight_pool
    size_t scale = 0;  // inside bf16_pool
    size_t rows = 0;
    size_t cols = 0;
    size_t scale_rows = 0;
    size_t scale_cols = 0;
};

struct Int4MatrixOffsets {
    size_t packed = 0; // inside int4_packed_pool
    size_t scale = 0;  // inside bf16_pool
    size_t rows = 0;
    size_t cols = 0;
};

struct Int4ExpertOffsets {
    size_t packed = 0; // inside int4_packed_pool
    size_t scale = 0;  // inside bf16_pool
    size_t num_experts = 0;
    size_t rows = 0;
    size_t cols = 0;
};

struct IhcOffsets {
    size_t hc_fn = 0;
    size_t hc_base = 0;
    size_t hc_scale = 0;
};

struct IndexerOffsets {
    size_t query_projection = 0;
    size_t token_key_projection = 0;
    size_t token_key_norm = 0;
    size_t head_weight_projection = 0;
    size_t key_value_projection = 0;
    size_t key_gate_projection = 0;
    size_t intra_group_ape = 0;
    size_t key_norm = 0;
};

struct LayerPoolOffsets {
    IhcOffsets hc_attn{};
    IhcOffsets hc_mlp{};
    size_t input_layernorm = 0;
    size_t post_attention_layernorm = 0;

    // Attention
    size_t q_a_proj = 0;
    size_t q_a_layernorm = 0;
    size_t kv_a_proj_with_mqa = 0;
    size_t kv_a_layernorm = 0;
    size_t kv_b_proj = 0;
    size_t learnable_sink_param = 0;
    size_t post_proj_norm = 0;

    // Layer 0 BF16 attention projections
    size_t q_b_proj_bf16 = 0;
    size_t linear_gate_bf16 = 0;
    size_t o_proj_bf16 = 0;

    // Layers 1..41 FP8 attention projections
    Fp8Offsets q_b_proj_fp8{};
    Fp8Offsets linear_gate_fp8{};
    Fp8Offsets o_proj_fp8{};

    IndexerOffsets indexer{};

    // Layer 0 Dense MLP
    size_t dense_gate_proj = 0;
    size_t dense_up_proj = 0;
    size_t dense_down_proj = 0;
    size_t dense_post_fc2_norm = 0;

    // Layers 1..41 LatentMoE
    size_t router_weight = 0;
    size_t router_bias = 0;
    size_t routed_expert_down_proj = 0;
    size_t routed_expert_up_proj = 0;
    size_t shared_gate_proj = 0;
    size_t shared_up_proj = 0;
    size_t shared_down_proj = 0;
    size_t combine_output_norm = 0;
    Int4ExpertOffsets expert_gate_up{};
    Int4ExpertOffsets expert_down{};
};

struct EngramPoolOffsets {
    size_t lookup_per_head_norms_packed = 0; // contiguous [16, 96] BF16
    size_t value_proj_weight = 0;
    size_t value_proj_bias = 0;
    size_t key_proj_weights_packed = 0;      // contiguous [4 * 3072, 1536] BF16
    size_t key_proj_biases_packed = 0;       // contiguous [4, 3072] BF16
    size_t norm_key_weights_packed = 0;      // contiguous [4, 3072] BF16
    size_t norm_query_weights_packed = 0;    // contiguous [4, 3072] BF16
    size_t unified_pre_gamma = 0;
    size_t unified_per_hc_scales_packed = 0; // contiguous [4, 3072] BF16
};

struct VisionLayerPoolOffsets {
    size_t input_layernorm_weight = 0;
    size_t input_layernorm_bias = 0;
    size_t q_proj_weight = 0;
    size_t q_proj_bias = 0;
    size_t k_proj_weight = 0;
    size_t k_proj_bias = 0;
    size_t v_proj_weight = 0;
    size_t v_proj_bias = 0;
    size_t o_proj_weight = 0;
    size_t o_proj_bias = 0;
    size_t post_attention_layernorm_weight = 0;
    size_t post_attention_layernorm_bias = 0;
    size_t mlp_fc1_weight = 0;
    size_t mlp_fc1_bias = 0;
    size_t mlp_fc2_weight = 0;
    size_t mlp_fc2_bias = 0;
};

struct VisionPoolOffsets {
    size_t patch_embedding_weight = 0;
    size_t patch_embedding_bias = 0;
    size_t position_embedding_weight = 0;
    std::array<VisionLayerPoolOffsets, Hy41Config::kVisionNumLayers> layers{};
    size_t perceive_norm_weight = 0;
    size_t perceive_proj0_weight = 0;
    size_t perceive_proj0_bias = 0;
    size_t perceive_proj2_weight = 0;
    size_t perceive_proj2_bias = 0;
    size_t perceive_image_newline = 0;
};

struct Dfly2LayerPoolOffsets {
    size_t input_layernorm = 0;
    size_t post_attention_layernorm = 0;
    size_t q_a_proj = 0;
    size_t q_a_layernorm = 0;
    Fp8Offsets q_b_proj{};
    size_t kv_a_proj_with_mqa = 0;
    size_t kv_a_layernorm = 0;
    size_t kv_b_proj = 0;
    Fp8Offsets linear_gate{};
    Fp8Offsets o_proj{};
    size_t learnable_sink_param = 0;
    size_t post_proj_norm = 0;
    Fp8Offsets mlp_gate_proj{};
    Fp8Offsets mlp_up_proj{};
    Fp8Offsets mlp_down_proj{};
};

struct Dfly2PoolOffsets {
    std::array<Dfly2LayerPoolOffsets, Hy41Config::kDflyNumLayers> layers{};
    size_t mtp_enorm = 0;
    size_t mtp_hnorm = 0;
    size_t mtp_eh_proj = 0;
    size_t mtp_gate = 0;
    size_t mtp_gate1 = 0;
    size_t mtp_gate2 = 0;
    size_t final_norm = 0;
    Fp8Offsets lm_head{};
    size_t lc_hidden_norm = 0;
    size_t lc_embed_norm = 0;
    size_t lc_slot_scale = 0;
    Int4MatrixOffsets lc_gate_proj{};
    Int4MatrixOffsets lc_up_proj{};
    Int4MatrixOffsets lc_down_proj{};
    Int4MatrixOffsets lc_out_proj{};
    size_t conf_weight = 0;
    size_t conf_bias = 0;
};

struct Hy41PoolPlan {
    Hy41WeightBudget budget{};

    size_t embed_tokens = 0;
    size_t lm_head = 0;
    size_t final_norm = 0;
    size_t hc_head_fn = 0;
    size_t hc_head_base = 0;
    size_t hc_head_scale = 0;

    std::array<LayerPoolOffsets, Hy41Config::kNumLayers> layers{};
    std::array<EngramPoolOffsets, Hy41Config::kNumEngramLayers> engram{};
    VisionPoolOffsets vision{};
    Dfly2PoolOffsets dfly2{};
};

inline size_t bump_align(size_t& cursor, size_t nbytes) noexcept {
    const size_t aligned = (cursor + kHy41WeightPoolAlign - 1u) & ~(kHy41WeightPoolAlign - 1u);
    cursor = aligned + nbytes;
    return aligned;
}

Hy41PoolPlan build_hy41_pool_plan(const Hy41LoadOptions& opts) noexcept {
    Hy41PoolPlan plan{};
    auto& b = plan.budget;
    b.scratch_arena_bytes = opts.scratch_arena_bytes;

    size_t int4_cur = 0;
    size_t fp8_cur = 0;
    size_t bf16_cur = 0;
    size_t fp32_cur = 0;

    auto alloc_bf16 = [&](size_t nbytes, size_t& bucket) noexcept -> size_t {
        bucket += nbytes;
        return bump_align(bf16_cur, nbytes);
    };
    auto alloc_fp32 = [&](size_t nbytes, size_t& bucket) noexcept -> size_t {
        bucket += nbytes;
        return bump_align(fp32_cur, nbytes);
    };
    auto alloc_fp8 = [&](size_t rows, size_t cols, size_t& w_bucket, size_t& s_bucket) noexcept
        -> Fp8Offsets {
        Fp8Offsets o{};
        o.rows = rows;
        o.cols = cols;
        o.scale_rows = rows / Hy41Config::kFp8BlockSize;
        o.scale_cols = cols / Hy41Config::kFp8BlockSize;
        const size_t w_bytes = rows * cols;
        const size_t s_bytes = o.scale_rows * o.scale_cols * sizeof(uint16_t);
        w_bucket += w_bytes;
        s_bucket += s_bytes;
        o.weight = bump_align(fp8_cur, w_bytes);
        o.scale = bump_align(bf16_cur, s_bytes);
        return o;
    };
    auto alloc_int4_mat = [&](size_t rows, size_t cols, size_t& bucket) noexcept
        -> Int4MatrixOffsets {
        Int4MatrixOffsets o{};
        o.rows = rows;
        o.cols = cols;
        const size_t p_bytes = rows * (cols / Hy41Config::kInt4PackFactor) * sizeof(int32_t);
        const size_t s_bytes = rows * (cols / Hy41Config::kInt4GroupSize) * sizeof(uint16_t);
        bucket += p_bytes + s_bytes;
        o.packed = bump_align(int4_cur, p_bytes);
        o.scale = bump_align(bf16_cur, s_bytes);
        return o;
    };
    auto alloc_int4_experts = [&](size_t num_experts, size_t rows, size_t cols,
                                  size_t& p_bucket, size_t& s_bucket) noexcept
        -> Int4ExpertOffsets {
        Int4ExpertOffsets o{};
        o.num_experts = num_experts;
        o.rows = rows;
        o.cols = cols;
        const size_t p_bytes =
            num_experts * rows * (cols / Hy41Config::kInt4PackFactor) * sizeof(int32_t);
        const size_t s_bytes =
            num_experts * rows * (cols / Hy41Config::kInt4GroupSize) * sizeof(uint16_t);
        p_bucket += p_bytes;
        s_bucket += s_bytes;
        o.packed = bump_align(int4_cur, p_bytes);
        o.scale = bump_align(bf16_cur, s_bytes);
        return o;
    };

    constexpr size_t kH = Hy41Config::kHiddenSize; // 3072
    constexpr size_t kBf16 = sizeof(uint16_t);
    constexpr size_t kF32 = sizeof(float);

    // 1. Global tensors.
    plan.embed_tokens = alloc_bf16(Hy41Config::kVocabSize * kH * kBf16, b.global_bf16_bytes);
    plan.lm_head = alloc_bf16(Hy41Config::kVocabSize * kH * kBf16, b.global_bf16_bytes);
    plan.final_norm = alloc_bf16(kH * kBf16, b.global_bf16_bytes);
    plan.hc_head_fn = alloc_fp32(Hy41Config::kHcMult * Hy41Config::kHcFlatDim * kF32, b.global_fp32_bytes);
    plan.hc_head_base = alloc_fp32(Hy41Config::kHcMult * kF32, b.global_fp32_bytes);
    plan.hc_head_scale = alloc_fp32(1u * kF32, b.global_fp32_bytes);

    // 2. 42 decoder layers.
    for (size_t l = 0; l < Hy41Config::kNumLayers; ++l) {
        auto& lo = plan.layers[l];
        const size_t n_heads = Hy41Config::layer_num_heads(l);
        const bool is_sparse = Hy41Config::is_sparse_layer(l);
        const size_t q_dim = n_heads * Hy41Config::kQkHeadDim;
        const size_t kv_b_rows = n_heads * (Hy41Config::kQkNopeHeadDim + Hy41Config::kVHeadDim);

        // iHC (strict FP32).
        auto alloc_ihc = [&](IhcOffsets& ihc) noexcept {
            ihc.hc_fn = alloc_fp32(2u * Hy41Config::kHcMult * Hy41Config::kHcFlatDim * kF32, b.ihc_fp32_bytes);
            ihc.hc_base = alloc_fp32(2u * Hy41Config::kHcMult * kF32, b.ihc_fp32_bytes);
            ihc.hc_scale = alloc_fp32(2u * kF32, b.ihc_fp32_bytes);
        };
        alloc_ihc(lo.hc_attn);
        alloc_ihc(lo.hc_mlp);

        lo.input_layernorm = alloc_bf16(kH * kBf16, b.attn_bf16_bytes);
        lo.post_attention_layernorm = alloc_bf16(kH * kBf16, b.attn_bf16_bytes);

        // Attention input projections packed contiguously with zero extra VRAM:
        // [q_a_proj, kv_a_proj_with_mqa] on SWA layers ([1600, 3072]) and
        // [q_a_proj, kv_a_proj_with_mqa, token_key_projection] on sparse layers ([1728, 3072]).
        lo.q_a_proj = alloc_bf16(Hy41Config::kQLoraRank * kH * kBf16, b.attn_bf16_bytes);
        lo.kv_a_proj_with_mqa = alloc_bf16(Hy41Config::kKvCompressedDim * kH * kBf16, b.attn_bf16_bytes);
        if (is_sparse) {
            lo.indexer.token_key_projection =
                alloc_bf16(Hy41Config::kIndexerHeadDim * kH * kBf16, b.indexer_bf16_bytes);
        }
        lo.q_a_layernorm = alloc_bf16(Hy41Config::kQLoraRank * kBf16, b.attn_bf16_bytes);
        lo.kv_a_layernorm = alloc_bf16(Hy41Config::kKvLoraRank * kBf16, b.attn_bf16_bytes);
        lo.kv_b_proj = alloc_bf16(kv_b_rows * Hy41Config::kKvLoraRank * kBf16, b.attn_bf16_bytes);
        lo.learnable_sink_param = alloc_fp32(n_heads * kF32, b.attn_sink_fp32_bytes);
        lo.post_proj_norm = alloc_bf16(kH * kBf16, b.attn_bf16_bytes);

        if (l == 0) {
            lo.q_b_proj_bf16 = alloc_bf16(q_dim * Hy41Config::kQLoraRank * kBf16, b.attn_bf16_bytes);
            lo.linear_gate_bf16 = alloc_bf16(q_dim * kH * kBf16, b.attn_bf16_bytes);
            lo.o_proj_bf16 = alloc_bf16(kH * q_dim * kBf16, b.attn_bf16_bytes);
        } else {
            lo.q_b_proj_fp8 = alloc_fp8(q_dim, Hy41Config::kQLoraRank, b.attn_fp8_bytes, b.attn_fp8_scale_bytes);
            lo.linear_gate_fp8 = alloc_fp8(q_dim, kH, b.attn_fp8_bytes, b.attn_fp8_scale_bytes);
            lo.o_proj_fp8 = alloc_fp8(kH, q_dim, b.attn_fp8_bytes, b.attn_fp8_scale_bytes);
        }

        if (is_sparse) {
            auto& idx = lo.indexer;
            idx.query_projection = alloc_bf16(
                Hy41Config::kIndexerNumHeads * Hy41Config::kIndexerHeadDim * Hy41Config::kQLoraRank * kBf16,
                b.indexer_bf16_bytes);
            idx.token_key_norm = alloc_bf16(Hy41Config::kIndexerHeadDim * kBf16, b.indexer_bf16_bytes);
            idx.head_weight_projection = alloc_bf16(Hy41Config::kIndexerNumHeads * kH * kBf16, b.indexer_bf16_bytes);
            idx.key_value_projection = alloc_fp32(
                Hy41Config::kIndexerHeadDim * Hy41Config::kIndexerHeadDim * kF32, b.indexer_fp32_bytes);
            idx.key_gate_projection = alloc_fp32(
                Hy41Config::kIndexerHeadDim * Hy41Config::kIndexerHeadDim * kF32, b.indexer_fp32_bytes);
            idx.intra_group_ape = alloc_fp32(
                Hy41Config::kIndexerCompressRatio * Hy41Config::kIndexerHeadDim * kF32, b.indexer_fp32_bytes);
            idx.key_norm = alloc_fp32(Hy41Config::kIndexerHeadDim * kF32, b.indexer_fp32_bytes);
        }

        // MLP: Layer 0 dense, layers 1..41 LatentMoE.
        // Pack [routed_expert_down_proj, shared_gate_proj, shared_up_proj] contiguously ([4608, 3072])
        // by placing routed_expert_up_proj after shared_up_proj (zero extra VRAM).
        if (l == 0) {
            lo.dense_gate_proj = alloc_bf16(Hy41Config::kDenseIntermediateSize * kH * kBf16, b.dense0_mlp_bf16_bytes);
            lo.dense_up_proj = alloc_bf16(Hy41Config::kDenseIntermediateSize * kH * kBf16, b.dense0_mlp_bf16_bytes);
            lo.dense_down_proj = alloc_bf16(kH * Hy41Config::kDenseIntermediateSize * kBf16, b.dense0_mlp_bf16_bytes);
            lo.dense_post_fc2_norm = alloc_bf16(kH * kBf16, b.dense0_mlp_bf16_bytes);
        } else {
            lo.router_weight = alloc_bf16(Hy41Config::kNumRoutedExperts * kH * kBf16, b.moe_dense_bf16_bytes);
            lo.router_bias = alloc_fp32(Hy41Config::kNumRoutedExperts * kF32, b.moe_router_bias_fp32_bytes);
            lo.routed_expert_down_proj =
                alloc_bf16(Hy41Config::kRoutedExpertHiddenSize * kH * kBf16, b.moe_dense_bf16_bytes);
            lo.shared_gate_proj =
                alloc_bf16(Hy41Config::kMoeIntermediateSize * kH * kBf16, b.moe_dense_bf16_bytes);
            lo.shared_up_proj =
                alloc_bf16(Hy41Config::kMoeIntermediateSize * kH * kBf16, b.moe_dense_bf16_bytes);
            lo.routed_expert_up_proj =
                alloc_bf16(kH * Hy41Config::kRoutedExpertHiddenSize * kBf16, b.moe_dense_bf16_bytes);
            lo.shared_down_proj =
                alloc_bf16(kH * Hy41Config::kMoeIntermediateSize * kBf16, b.moe_dense_bf16_bytes);
            lo.combine_output_norm = alloc_bf16(kH * kBf16, b.moe_dense_bf16_bytes);

            lo.expert_gate_up = alloc_int4_experts(
                Hy41Config::kNumRoutedExperts,
                2u * Hy41Config::kMoeIntermediateSize,
                Hy41Config::kRoutedExpertHiddenSize,
                b.moe_int4_packed_bytes,
                b.moe_int4_scale_bytes);
            lo.expert_down = alloc_int4_experts(
                Hy41Config::kNumRoutedExperts,
                Hy41Config::kRoutedExpertHiddenSize,
                Hy41Config::kMoeIntermediateSize,
                b.moe_int4_packed_bytes,
                b.moe_int4_scale_bytes);
        }
    }

    // 3. 4 Engram layers (small projections in VRAM + native 16-bit BF16 mmap tables on host).
    // Pack key_proj_weights_packed [12288, 1536] immediately before value_proj_weight [3072, 1536]
    // so both form a contiguous [15360, 1536] BF16 matrix with zero extra VRAM (enables single
    // fused GEMM at T == 1 in engram.cu).
    if (opts.load_engram) {
        b.engram_lookup_table_host_bytes = Hy41Config::kEngramLookupTableSize * sizeof(int32_t);
        for (size_t s = 0; s < Hy41Config::kNumEngramLayers; ++s) {
            auto& eo = plan.engram[s];
            eo.lookup_per_head_norms_packed = alloc_bf16(
                Hy41Config::kEngramTotalHeads * Hy41Config::kEngramHeadDim * kBf16,
                b.engram_small_gpu_bytes);
            eo.key_proj_weights_packed = alloc_bf16(
                Hy41Config::kHcMult * kH * Hy41Config::kEngramEmbedDim * kBf16,
                b.engram_small_gpu_bytes);
            eo.value_proj_weight = alloc_bf16(
                kH * Hy41Config::kEngramEmbedDim * kBf16, b.engram_small_gpu_bytes);
            // Match weight order: [key_proj_biases_packed (12288), value_proj_bias (3072)] contiguous.
            eo.key_proj_biases_packed = alloc_bf16(
                Hy41Config::kHcMult * kH * kBf16, b.engram_small_gpu_bytes);
            eo.value_proj_bias = alloc_bf16(kH * kBf16, b.engram_small_gpu_bytes);
            eo.norm_key_weights_packed = alloc_bf16(
                Hy41Config::kHcMult * kH * kBf16, b.engram_small_gpu_bytes);
            eo.norm_query_weights_packed = alloc_bf16(
                Hy41Config::kHcMult * kH * kBf16, b.engram_small_gpu_bytes);
            eo.unified_pre_gamma = alloc_bf16(kH * kBf16, b.engram_small_gpu_bytes);
            eo.unified_per_hc_scales_packed = alloc_bf16(
                Hy41Config::kHcMult * kH * kBf16, b.engram_small_gpu_bytes);

            b.engram_mmap_tables_bytes +=
                engram_slot_total_rows(s) * Hy41Config::kEngramHeadDim * kBf16;
        }
    }

    // 4. SigLIP2 vision encoder (27-layer ViT + 2x2 perceive).
    // Pack q_proj_weight, k_proj_weight, v_proj_weight back-to-back as contiguous [3456, 1152]
    // with zero extra VRAM so vision.cu runs 1 QKV GEMM per layer instead of 3 (81 -> 27 GEMMs).
    if (opts.load_vision) {
        constexpr size_t kVH = Hy41Config::kVisionHiddenSize;       // 1152
        constexpr size_t kVI = Hy41Config::kVisionIntermediateSize; // 4304
        constexpr size_t kPatchCols = 3u * Hy41Config::kVisionPatchSize * Hy41Config::kVisionPatchSize; // 768
        auto& vo = plan.vision;

        vo.patch_embedding_weight = alloc_bf16(kVH * kPatchCols * kBf16, b.vision_gpu_bytes);
        vo.patch_embedding_bias = alloc_bf16(kVH * kBf16, b.vision_gpu_bytes);
        vo.position_embedding_weight =
            alloc_bf16(Hy41Config::kVisionPosEmbedRows * kVH * kBf16, b.vision_gpu_bytes);

        for (size_t v = 0; v < Hy41Config::kVisionNumLayers; ++v) {
            auto& vl = vo.layers[v];
            vl.input_layernorm_weight = alloc_bf16(kVH * kBf16, b.vision_gpu_bytes);
            vl.input_layernorm_bias = alloc_bf16(kVH * kBf16, b.vision_gpu_bytes);
            vl.q_proj_weight = alloc_bf16(kVH * kVH * kBf16, b.vision_gpu_bytes);
            vl.k_proj_weight = alloc_bf16(kVH * kVH * kBf16, b.vision_gpu_bytes);
            vl.v_proj_weight = alloc_bf16(kVH * kVH * kBf16, b.vision_gpu_bytes);
            vl.q_proj_bias = alloc_bf16(kVH * kBf16, b.vision_gpu_bytes);
            vl.k_proj_bias = alloc_bf16(kVH * kBf16, b.vision_gpu_bytes);
            vl.v_proj_bias = alloc_bf16(kVH * kBf16, b.vision_gpu_bytes);
            vl.o_proj_weight = alloc_bf16(kVH * kVH * kBf16, b.vision_gpu_bytes);
            vl.o_proj_bias = alloc_bf16(kVH * kBf16, b.vision_gpu_bytes);
            vl.post_attention_layernorm_weight = alloc_bf16(kVH * kBf16, b.vision_gpu_bytes);
            vl.post_attention_layernorm_bias = alloc_bf16(kVH * kBf16, b.vision_gpu_bytes);
            vl.mlp_fc1_weight = alloc_bf16(kVI * kVH * kBf16, b.vision_gpu_bytes);
            vl.mlp_fc1_bias = alloc_bf16(kVI * kBf16, b.vision_gpu_bytes);
            vl.mlp_fc2_weight = alloc_bf16(kVH * kVI * kBf16, b.vision_gpu_bytes);
            vl.mlp_fc2_bias = alloc_bf16(kVH * kBf16, b.vision_gpu_bytes);
        }

        vo.perceive_norm_weight = alloc_bf16(kVH * kBf16, b.vision_gpu_bytes);
        vo.perceive_proj0_weight =
            alloc_bf16(Hy41Config::kVisionPerceiveMidDim * Hy41Config::kVisionPerceiveMidDim * kBf16,
                       b.vision_gpu_bytes);
        vo.perceive_proj0_bias = alloc_bf16(Hy41Config::kVisionPerceiveMidDim * kBf16, b.vision_gpu_bytes);
        vo.perceive_proj2_weight =
            alloc_bf16(kH * Hy41Config::kVisionPerceiveMidDim * kBf16, b.vision_gpu_bytes);
        vo.perceive_proj2_bias = alloc_bf16(kH * kBf16, b.vision_gpu_bytes);
        vo.perceive_image_newline = alloc_bf16(kH * kBf16, b.vision_gpu_bytes);
    }

    // 5. DFly2.1 5-layer speculative drafter (all 131 tensors).
    if (opts.load_dfly2) {
        auto& d = plan.dfly2;
        constexpr size_t kDflyHeads = Hy41Config::kSparseNumHeads; // 32
        constexpr size_t kDflyQDim = kDflyHeads * Hy41Config::kQkHeadDim; // 8192
        constexpr size_t kDflyKvBRows =
            kDflyHeads * (Hy41Config::kQkNopeHeadDim + Hy41Config::kVHeadDim); // 14336
        constexpr size_t kDflyInter = Hy41Config::kDflyIntermediateSize; // 9216

        for (size_t i = 0; i < Hy41Config::kDflyNumLayers; ++i) {
            auto& dl = d.layers[i];
            dl.input_layernorm = alloc_bf16(kH * kBf16, b.dfly2_gpu_bytes);
            dl.post_attention_layernorm = alloc_bf16(kH * kBf16, b.dfly2_gpu_bytes);
            // Pack [q_a_proj, kv_a_proj_with_mqa] contiguously ([1600, 3072]) with zero extra VRAM.
            dl.q_a_proj = alloc_bf16(Hy41Config::kQLoraRank * kH * kBf16, b.dfly2_gpu_bytes);
            dl.kv_a_proj_with_mqa = alloc_bf16(Hy41Config::kKvCompressedDim * kH * kBf16, b.dfly2_gpu_bytes);
            dl.q_a_layernorm = alloc_bf16(Hy41Config::kQLoraRank * kBf16, b.dfly2_gpu_bytes);
            dl.q_b_proj = alloc_fp8(kDflyQDim, Hy41Config::kQLoraRank, b.dfly2_gpu_bytes, b.dfly2_gpu_bytes);
            dl.kv_a_layernorm = alloc_bf16(Hy41Config::kKvLoraRank * kBf16, b.dfly2_gpu_bytes);
            dl.kv_b_proj = alloc_bf16(kDflyKvBRows * Hy41Config::kKvLoraRank * kBf16, b.dfly2_gpu_bytes);
            dl.linear_gate = alloc_fp8(kDflyQDim, kH, b.dfly2_gpu_bytes, b.dfly2_gpu_bytes);
            dl.o_proj = alloc_fp8(kH, kDflyQDim, b.dfly2_gpu_bytes, b.dfly2_gpu_bytes);
            dl.learnable_sink_param = alloc_bf16(kDflyHeads * kBf16, b.dfly2_gpu_bytes);
            dl.post_proj_norm = alloc_bf16(kH * kBf16, b.dfly2_gpu_bytes);
            dl.mlp_gate_proj = alloc_fp8(kDflyInter, kH, b.dfly2_gpu_bytes, b.dfly2_gpu_bytes);
            dl.mlp_up_proj = alloc_fp8(kDflyInter, kH, b.dfly2_gpu_bytes, b.dfly2_gpu_bytes);
            dl.mlp_down_proj = alloc_fp8(kH, kDflyInter, b.dfly2_gpu_bytes, b.dfly2_gpu_bytes);
        }

        d.mtp_enorm = alloc_bf16(kH * kBf16, b.dfly2_gpu_bytes);
        d.mtp_hnorm = alloc_bf16(kH * kBf16, b.dfly2_gpu_bytes);
        d.mtp_eh_proj = alloc_bf16(kH * (2u * kH) * kBf16, b.dfly2_gpu_bytes);
        d.mtp_gate = alloc_bf16(kH * kBf16, b.dfly2_gpu_bytes);
        d.mtp_gate1 = alloc_bf16(kH * kBf16, b.dfly2_gpu_bytes);
        d.mtp_gate2 = alloc_bf16(kH * kBf16, b.dfly2_gpu_bytes);

        d.final_norm = alloc_bf16(kH * kBf16, b.dfly2_gpu_bytes);
        d.lm_head = alloc_fp8(Hy41Config::kVocabSize, kH, b.dfly2_gpu_bytes, b.dfly2_gpu_bytes);

        d.lc_hidden_norm = alloc_bf16(kH * kBf16, b.dfly2_gpu_bytes);
        d.lc_embed_norm = alloc_bf16(kH * kBf16, b.dfly2_gpu_bytes);
        d.lc_slot_scale = alloc_bf16(Hy41Config::kDflyNumDraftSlots * kBf16, b.dfly2_gpu_bytes);
        d.lc_gate_proj = alloc_int4_mat(
            Hy41Config::kDflyLogitCorrectionIntermediate, 2u * kH, b.dfly2_gpu_bytes);
        d.lc_up_proj = alloc_int4_mat(
            Hy41Config::kDflyLogitCorrectionIntermediate, 2u * kH, b.dfly2_gpu_bytes);
        d.lc_down_proj = alloc_int4_mat(
            Hy41Config::kDflyLogitCorrectionRank, Hy41Config::kDflyLogitCorrectionIntermediate, b.dfly2_gpu_bytes);
        d.lc_out_proj = alloc_int4_mat(
            Hy41Config::kVocabSize, Hy41Config::kDflyLogitCorrectionRank, b.dfly2_gpu_bytes);

        d.conf_weight = alloc_bf16(
            (kH + Hy41Config::kDflyLogitCorrectionRank) * kBf16, b.dfly2_gpu_bytes);
        d.conf_bias = alloc_bf16(1u * kBf16, b.dfly2_gpu_bytes);
    }

    b.int4_packed_pool_bytes = int4_cur;
    b.fp8_weight_pool_bytes = fp8_cur;
    b.bf16_pool_bytes = bf16_cur;
    b.fp32_pool_bytes = fp32_cur;
    return plan;
}

void validate_entry(const SafetensorsTensorEntry& entry, const Hy41TensorSpec& spec) {
    if (is_forbidden_scale_dtype(entry.dtype)) {
        throw std::runtime_error("Hy4.1 checkpoint forbidden scale dtype '" + entry.dtype +
                                 "' for tensor '" + spec.name + "'");
    }
    if (entry.dtype != spec.dtype) {
        throw std::runtime_error("Hy4.1 checkpoint dtype mismatch for '" + spec.name +
                                 "': expected " + spec.dtype + ", got " + entry.dtype);
    }
    if (entry.shape != spec.shape) {
        throw std::runtime_error("Hy4.1 checkpoint shape mismatch for '" + spec.name +
                                 "': expected " + format_shape(spec.shape) +
                                 ", got " + format_shape(entry.shape));
    }
    const size_t expected = spec.expected_bytes();
    if (entry.nbytes != expected) {
        throw std::runtime_error("Hy4.1 checkpoint byte size mismatch for '" + spec.name +
                                 "': expected " + std::to_string(expected) +
                                 ", got " + std::to_string(entry.nbytes));
    }
}

void read_and_verify_engram_lookup_table(const SafetensorsDirectory& dir,
                                         const MmapShardPool& shards,
                                         std::vector<int32_t>& out_table) {
    out_table.resize(Hy41Config::kEngramLookupTableSize);
    std::vector<int32_t> tmp(Hy41Config::kEngramLookupTableSize);
    const size_t nbytes = Hy41Config::kEngramLookupTableSize * sizeof(int32_t);

    for (size_t s = 0; s < Hy41Config::kNumEngramLayers; ++s) {
        const std::string name =
            layer_prefix(Hy41Config::kEngramLayerIndices[s]) + "engram_layer.lookup_table";
        const SafetensorsTensorEntry* entry = dir.find(name);
        if (entry == nullptr) {
            throw std::runtime_error("Hy4.1 checkpoint missing Engram lookup_table: " + name);
        }
        if (entry->dtype != "I32" || entry->nbytes != nbytes) {
            throw std::runtime_error("Hy4.1 Engram lookup_table invalid dtype/size: " + name);
        }
        std::vector<int32_t>& dst = (s == 0) ? out_table : tmp;
        shards.copy_slice(
            entry->shard_index,
            entry->file_offset,
            std::span<std::byte>(reinterpret_cast<std::byte*>(dst.data()), nbytes),
            /*nontemporal=*/false);
        if (s > 0 && std::memcmp(out_table.data(), tmp.data(), nbytes) != 0) {
            throw std::runtime_error("Hy4.1 Engram lookup_table differs across layer " +
                                     std::to_string(Hy41Config::kEngramLayerIndices[0]) +
                                     " and layer " +
                                     std::to_string(Hy41Config::kEngramLayerIndices[s]));
        }
    }
}

void map_engram_host_tables(const SafetensorsDirectory& dir,
                            MmapShardPool& out_mmap_pool,
                            std::array<Hy41EngramHostTable, Hy41Config::kNumEngramLayers>& out_tables,
                            size_t& out_mapped_bytes) {
    std::vector<std::filesystem::path> engram_shard_paths;
    engram_shard_paths.reserve(Hy41Config::kNumEngramLayers);
    std::array<const SafetensorsTensorEntry*, Hy41Config::kNumEngramLayers> entries{};

    for (size_t s = 0; s < Hy41Config::kNumEngramLayers; ++s) {
        const size_t layer_idx = Hy41Config::kEngramLayerIndices[s];
        const std::string name =
            layer_prefix(layer_idx) + "engram_layer.multi_head_embedding.embedding.weight";
        const SafetensorsTensorEntry* entry = dir.find(name);
        if (entry == nullptr) {
            throw std::runtime_error("Hy4.1 checkpoint missing Engram embedding table: " + name);
        }
        const size_t expected_rows = engram_slot_total_rows(s);
        const size_t expected_bytes = expected_rows * Hy41Config::kEngramHeadDim * sizeof(uint16_t);
        if (entry->dtype != "BF16" || entry->shape.size() != 2 ||
            entry->shape[0] != expected_rows || entry->shape[1] != Hy41Config::kEngramHeadDim ||
            entry->nbytes != expected_bytes) {
            throw std::runtime_error("Hy4.1 Engram embedding table format mismatch for " + name +
                                     ": must be native BF16 [" + std::to_string(expected_rows) +
                                     ", " + std::to_string(Hy41Config::kEngramHeadDim) + "]");
        }
        entries[s] = entry;
        engram_shard_paths.push_back(dir.shard_paths()[entry->shard_index]);
    }

    // Open read-only mmap strictly on the 4 Engram shards with sequential readahead disabled
    // so random N-gram lookups rely on explicit madvise(MADV_WILLNEED) prefetching.
    out_mmap_pool = MmapShardPool(engram_shard_paths, /*enable_readahead=*/false, /*use_mmap=*/true);
    out_mapped_bytes = 0;

    for (size_t s = 0; s < Hy41Config::kNumEngramLayers; ++s) {
        const SafetensorsTensorEntry* entry = entries[s];
        const auto raw = out_mmap_pool.span_at(s, entry->file_offset, entry->nbytes);
        if ((reinterpret_cast<uintptr_t>(raw.data()) & 1u) != 0u) {
            throw std::runtime_error("Hy4.1 Engram mmap table is not 2-byte aligned for slot " +
                                     std::to_string(s));
        }

        auto& tbl = out_tables[s];
        tbl.layer_idx = Hy41Config::kEngramLayerIndices[s];
        tbl.slot_idx = s;
        tbl.mmap_shard_idx = s;
        tbl.file_offset = entry->file_offset;
        tbl.num_rows = engram_slot_total_rows(s);
        tbl.head_dim = Hy41Config::kEngramHeadDim;
        tbl.nbytes = entry->nbytes;
        tbl.data = reinterpret_cast<const uint16_t*>(raw.data());
        tbl.head_offsets = engram_slot_head_offsets(s);
        tbl.mmap_pool = &out_mmap_pool;
        out_mapped_bytes += entry->nbytes;
    }
}

#if defined(__CUDACC__)

__device__ __forceinline__ uint32_t repack_int4_word_interleaved_dev(uint32_t w) noexcept {
    return ((w & 0x0000000Fu) <<  0) |
           ((w & 0x00000F00u) >>  4) |
           ((w & 0x000F0000u) >>  8) |
           ((w & 0x0F000000u) >> 12) |
           ((w & 0x000000F0u) << 12) |
           ((w & 0x0000F000u) <<  8) |
           ((w & 0x00F00000u) <<  4) |
           ((w & 0xF0000000u) <<  0);
}

// In-place nibble interleave: [q0,q1,q2,q3,q4,q5,q6,q7] -> [q0,q2,q4,q6,q1,q3,q5,q7].
__global__ void __launch_bounds__(256) hy41_weights_repack_int4_nibbles_kernel(
    uint32_t* __restrict__ packed_words,
    uint32_t num_vec4,
    uint32_t tail_words) {
    uint4* vec_ptr = reinterpret_cast<uint4*>(packed_words);
    const uint32_t stride = gridDim.x * blockDim.x;
    #pragma unroll 1
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_vec4; idx += stride) {
        uint4 v = vec_ptr[idx];
        v.x = repack_int4_word_interleaved_dev(v.x);
        v.y = repack_int4_word_interleaved_dev(v.y);
        v.z = repack_int4_word_interleaved_dev(v.z);
        v.w = repack_int4_word_interleaved_dev(v.w);
        vec_ptr[idx] = v;
    }
    if (blockIdx.x == 0 && threadIdx.x < tail_words) {
        const size_t pos = (static_cast<size_t>(num_vec4) << 2) + static_cast<size_t>(threadIdx.x);
        packed_words[pos] = repack_int4_word_interleaved_dev(packed_words[pos]);
    }
}

// In-place 16-row scale tile transpose: [E, rows, G] -> [E, rows / 16, G, 16].
__global__ void __launch_bounds__(256) hy41_weights_repack_int4_scales_tile16_kernel(
    uint16_t* __restrict__ scales_bf16,
    uint32_t total_tiles,
    int num_groups) {
    __shared__ uint16_t s_tile[16 * 32];
    const int tile_elems = 16 * num_groups;
    const int tid = static_cast<int>(threadIdx.x);
    #pragma unroll 1
    for (uint32_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {
        uint16_t* tile_ptr = scales_bf16 + static_cast<size_t>(t) * static_cast<size_t>(tile_elems);
        for (int i = tid; i < tile_elems; i += 256) {
            s_tile[i] = tile_ptr[i];
        }
        __syncthreads();
        for (int i = tid; i < tile_elems; i += 256) {
            const int g = i >> 4;
            const int r = i & 15;
            tile_ptr[i] = s_tile[r * num_groups + g];
        }
        __syncthreads();
    }
}

void repack_moe_expert_tensor_inplace_gpu(
    int32_t* packed,
    DeviceBf16* scale,
    size_t num_experts,
    size_t rows,
    size_t cols,
    cudaStream_t stream) {
    const size_t num_words = num_experts * rows * (cols / Hy41Config::kInt4PackFactor);
    const size_t num_vec4 = num_words >> 2;
    const uint32_t tail_words = static_cast<uint32_t>(num_words & 3u);
    const unsigned int pack_blocks = static_cast<unsigned int>(
        std::min<size_t>(65535u, std::max<size_t>(1u, (num_vec4 + 255u) / 256u)));
    hy41_weights_repack_int4_nibbles_kernel<<<pack_blocks, 256u, 0, stream>>>(
        reinterpret_cast<uint32_t*>(packed), static_cast<uint32_t>(num_vec4), tail_words);
    Q4_CHECK_CUDA_LAUNCH();

    const int num_groups = static_cast<int>(cols / Hy41Config::kInt4GroupSize);
    if ((rows % 16u) != 0u || num_groups <= 0 || num_groups > 32) {
        throw std::runtime_error("Hy4.1 INT4 scale tile repack requires rows%16==0 and 1<=G<=32");
    }
    const size_t total_tiles = num_experts * (rows / 16u);
    const unsigned int scale_blocks = static_cast<unsigned int>(
        std::min<size_t>(65535u, std::max<size_t>(1u, total_tiles)));
    hy41_weights_repack_int4_scales_tile16_kernel<<<scale_blocks, 256u, 0, stream>>>(
        reinterpret_cast<uint16_t*>(scale), static_cast<uint32_t>(total_tiles), num_groups);
    Q4_CHECK_CUDA_LAUNCH();
}

#endif // defined(__CUDACC__)

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

void push_h2d(std::vector<H2DTransferItem>& items,
              const SafetensorsDirectory& dir,
              const std::string& name,
              std::byte* dst_device,
              size_t expected_bytes) {
    const SafetensorsTensorEntry* entry = dir.find(name);
    if (entry == nullptr) {
        throw std::runtime_error("Hy4.1 loader missing tensor: " + name);
    }
    if (entry->nbytes != expected_bytes) {
        throw std::runtime_error("Hy4.1 loader byte mismatch for '" + name + "': expected " +
                                 std::to_string(expected_bytes) + ", got " +
                                 std::to_string(entry->nbytes));
    }
    items.push_back(H2DTransferItem{
        entry->shard_index,
        entry->file_offset,
        entry->nbytes,
        dst_device,
    });
}

void verify_int64_shape_tensor(const SafetensorsDirectory& dir,
                               const MmapShardPool& shards,
                               const std::string& name,
                               int64_t expected_rows,
                               int64_t expected_cols) {
    const SafetensorsTensorEntry* entry = dir.find(name);
    if (entry == nullptr || entry->dtype != "I64" || entry->nbytes != 2u * sizeof(int64_t)) {
        throw std::runtime_error("Hy4.1 DFly2 invalid weight_shape tensor: " + name);
    }
    int64_t vals[2] = {0, 0};
    shards.copy_slice(
        entry->shard_index,
        entry->file_offset,
        std::span<std::byte>(reinterpret_cast<std::byte*>(vals), sizeof(vals)),
        /*nontemporal=*/false);
    if (vals[0] != expected_rows || vals[1] != expected_cols) {
        throw std::runtime_error("Hy4.1 DFly2 weight_shape mismatch for '" + name +
                                 "': expected [" + std::to_string(expected_rows) + ", " +
                                 std::to_string(expected_cols) + "], got [" +
                                 std::to_string(vals[0]) + ", " + std::to_string(vals[1]) + "]");
    }
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace

// ============================================================================
// Pure-CPU API: specs, validation, budget estimation
// ============================================================================

size_t Hy41TensorSpec::numel() const noexcept {
    if (shape.empty()) return 0u;
    size_t n = 1u;
    for (size_t d : shape) n *= d;
    return n;
}

size_t Hy41TensorSpec::expected_bytes() const noexcept {
    return numel() * hy41_dtype_itemsize(dtype);
}

Hy41WeightBudget estimate_hy41_budget(const Hy41LoadOptions& opts) noexcept {
    return build_hy41_pool_plan(opts).budget;
}

std::vector<Hy41TensorSpec> expected_hy41_tensor_specs(const Hy41LoadOptions& opts) {
    std::vector<Hy41TensorSpec> specs;
    specs.reserve(kHy41ExpectedTotalTensors);

    constexpr size_t kH = Hy41Config::kHiddenSize;

    // 1. Global tensors (6).
    specs.push_back({"model.embed_tokens.weight", "BF16", {Hy41Config::kVocabSize, kH}});
    specs.push_back({"lm_head.weight", "BF16", {Hy41Config::kVocabSize, kH}});
    specs.push_back({"model.norm.weight", "BF16", {kH}});
    specs.push_back({"model.hc_head.hc_head_fn", "F32", {Hy41Config::kHcMult, Hy41Config::kHcFlatDim}});
    specs.push_back({"model.hc_head.hc_head_base", "F32", {Hy41Config::kHcMult}});
    specs.push_back({"model.hc_head.hc_head_scale", "F32", {1u}});

    // 2. 42 decoder layers.
    for (size_t l = 0; l < Hy41Config::kNumLayers; ++l) {
        const std::string p = layer_prefix(l);
        const size_t n_heads = Hy41Config::layer_num_heads(l);
        const bool is_sparse = Hy41Config::is_sparse_layer(l);
        const size_t q_dim = n_heads * Hy41Config::kQkHeadDim;
        const size_t q_scales = q_dim / Hy41Config::kFp8BlockSize;
        const size_t kv_b_rows = n_heads * (Hy41Config::kQkNopeHeadDim + Hy41Config::kVHeadDim);

        // iHC (6 F32).
        specs.push_back({p + "hc_attn_layer.hc_pre.hc_fn", "F32", {2u * Hy41Config::kHcMult, Hy41Config::kHcFlatDim}});
        specs.push_back({p + "hc_attn_layer.hc_pre.hc_base", "F32", {2u * Hy41Config::kHcMult}});
        specs.push_back({p + "hc_attn_layer.hc_pre.hc_scale", "F32", {2u}});
        specs.push_back({p + "hc_mlp_layer.hc_pre.hc_fn", "F32", {2u * Hy41Config::kHcMult, Hy41Config::kHcFlatDim}});
        specs.push_back({p + "hc_mlp_layer.hc_pre.hc_base", "F32", {2u * Hy41Config::kHcMult}});
        specs.push_back({p + "hc_mlp_layer.hc_pre.hc_scale", "F32", {2u}});

        // Norms (2 BF16).
        specs.push_back({p + "input_layernorm.weight", "BF16", {kH}});
        specs.push_back({p + "post_attention_layernorm.weight", "BF16", {kH}});

        // Attention common (7).
        specs.push_back({p + "self_attn.q_a_proj.weight", "BF16", {Hy41Config::kQLoraRank, kH}});
        specs.push_back({p + "self_attn.q_a_layernorm.weight", "BF16", {Hy41Config::kQLoraRank}});
        specs.push_back({p + "self_attn.kv_a_proj_with_mqa.weight", "BF16", {Hy41Config::kKvCompressedDim, kH}});
        specs.push_back({p + "self_attn.kv_a_layernorm.weight", "BF16", {Hy41Config::kKvLoraRank}});
        specs.push_back({p + "self_attn.kv_b_proj.weight", "BF16", {kv_b_rows, Hy41Config::kKvLoraRank}});
        specs.push_back({p + "self_attn.learnable_sink_param", "F32", {n_heads}});
        specs.push_back({p + "self_attn.post_proj_norm.weight", "BF16", {kH}});

        if (l == 0) {
            specs.push_back({p + "self_attn.q_b_proj.weight", "BF16", {q_dim, Hy41Config::kQLoraRank}});
            specs.push_back({p + "self_attn.linear_gate.weight", "BF16", {q_dim, kH}});
            specs.push_back({p + "self_attn.o_proj.weight", "BF16", {kH, q_dim}});
        } else {
            specs.push_back({p + "self_attn.q_b_proj.weight", "F8_E4M3", {q_dim, Hy41Config::kQLoraRank}});
            specs.push_back({p + "self_attn.q_b_proj.weight_scale", "BF16",
                             {q_scales, Hy41Config::kQLoraRank / Hy41Config::kFp8BlockSize}});
            specs.push_back({p + "self_attn.linear_gate.weight", "F8_E4M3", {q_dim, kH}});
            specs.push_back({p + "self_attn.linear_gate.weight_scale", "BF16",
                             {q_scales, kH / Hy41Config::kFp8BlockSize}});
            specs.push_back({p + "self_attn.o_proj.weight", "F8_E4M3", {kH, q_dim}});
            specs.push_back({p + "self_attn.o_proj.weight_scale", "BF16",
                             {kH / Hy41Config::kFp8BlockSize, q_scales}});
        }

        if (is_sparse) {
            const std::string ip = p + "self_attn.compressed_indexer.";
            specs.push_back({ip + "query_projection.weight", "BF16",
                             {Hy41Config::kIndexerNumHeads * Hy41Config::kIndexerHeadDim, Hy41Config::kQLoraRank}});
            specs.push_back({ip + "token_key_projection.weight", "BF16", {Hy41Config::kIndexerHeadDim, kH}});
            specs.push_back({ip + "token_key_norm.weight", "BF16", {Hy41Config::kIndexerHeadDim}});
            specs.push_back({ip + "head_weight_projection.weight", "BF16", {Hy41Config::kIndexerNumHeads, kH}});
            specs.push_back({ip + "key_value_projection.weight", "F32",
                             {Hy41Config::kIndexerHeadDim, Hy41Config::kIndexerHeadDim}});
            specs.push_back({ip + "key_gate_projection.weight", "F32",
                             {Hy41Config::kIndexerHeadDim, Hy41Config::kIndexerHeadDim}});
            specs.push_back({ip + "intra_group_ape", "F32",
                             {Hy41Config::kIndexerCompressRatio, Hy41Config::kIndexerHeadDim}});
            specs.push_back({ip + "key_norm.weight", "F32", {Hy41Config::kIndexerHeadDim}});
        }

        if (l == 0) {
            specs.push_back({p + "mlp.gate_proj.weight", "BF16", {Hy41Config::kDenseIntermediateSize, kH}});
            specs.push_back({p + "mlp.up_proj.weight", "BF16", {Hy41Config::kDenseIntermediateSize, kH}});
            specs.push_back({p + "mlp.down_proj.weight", "BF16", {kH, Hy41Config::kDenseIntermediateSize}});
            specs.push_back({p + "mlp.post_fc2_norm.weight", "BF16", {kH}});
        } else {
            specs.push_back({p + "mlp.gate.weight", "BF16", {Hy41Config::kNumRoutedExperts, kH}});
            specs.push_back({p + "mlp.gate.e_score_correction_bias", "F32", {Hy41Config::kNumRoutedExperts}});
            specs.push_back({p + "mlp.routed_expert_down_proj.weight", "BF16",
                             {Hy41Config::kRoutedExpertHiddenSize, kH}});
            specs.push_back({p + "mlp.routed_expert_up_proj.weight", "BF16",
                             {kH, Hy41Config::kRoutedExpertHiddenSize}});
            specs.push_back({p + "mlp.shared_experts.gate_proj.weight", "BF16",
                             {Hy41Config::kMoeIntermediateSize, kH}});
            specs.push_back({p + "mlp.shared_experts.up_proj.weight", "BF16",
                             {Hy41Config::kMoeIntermediateSize, kH}});
            specs.push_back({p + "mlp.shared_experts.down_proj.weight", "BF16",
                             {kH, Hy41Config::kMoeIntermediateSize}});
            specs.push_back({p + "mlp.combine_output_norm.weight", "BF16", {kH}});
            specs.push_back({p + "mlp.experts.gate_up_proj_packed", "I32",
                             {Hy41Config::kNumRoutedExperts, 2u * Hy41Config::kMoeIntermediateSize,
                              Hy41Config::kInt4PackedK}});
            specs.push_back({p + "mlp.experts.gate_up_proj_scale", "BF16",
                             {Hy41Config::kNumRoutedExperts, 2u * Hy41Config::kMoeIntermediateSize,
                              Hy41Config::kInt4ScaleGroups}});
            specs.push_back({p + "mlp.experts.down_proj_packed", "I32",
                             {Hy41Config::kNumRoutedExperts, Hy41Config::kRoutedExpertHiddenSize,
                              Hy41Config::kInt4PackedK}});
            specs.push_back({p + "mlp.experts.down_proj_scale", "BF16",
                             {Hy41Config::kNumRoutedExperts, Hy41Config::kRoutedExpertHiddenSize,
                              Hy41Config::kInt4ScaleGroups}});
        }

        const int slot = Hy41Config::engram_slot_for_layer(l);
        if (opts.load_engram && slot >= 0) {
            const std::string ep = p + "engram_layer.";
            for (size_t h = 0; h < Hy41Config::kEngramTotalHeads; ++h) {
                specs.push_back({ep + "lookup_per_head_norms." + std::to_string(h) + ".weight",
                                 "BF16", {Hy41Config::kEngramHeadDim}});
            }
            specs.push_back({ep + "value_proj.weight", "BF16", {kH, Hy41Config::kEngramEmbedDim}});
            specs.push_back({ep + "value_proj.bias", "BF16", {kH}});
            for (size_t c = 0; c < Hy41Config::kHcMult; ++c) {
                const std::string cs = std::to_string(c);
                specs.push_back({ep + "key_projs." + cs + ".weight", "BF16", {kH, Hy41Config::kEngramEmbedDim}});
                specs.push_back({ep + "key_projs." + cs + ".bias", "BF16", {kH}});
                specs.push_back({ep + "norm_key." + cs + ".weight", "BF16", {kH}});
                specs.push_back({ep + "norm_query." + cs + ".weight", "BF16", {kH}});
                specs.push_back({ep + "unified_per_hc_scales." + cs, "BF16", {kH}});
            }
            specs.push_back({ep + "unified_pre_gamma", "BF16", {kH}});
            specs.push_back({ep + "lookup_table", "I32", {Hy41Config::kEngramLookupTableSize}});
            specs.push_back({ep + "multi_head_embedding.embedding.weight", "BF16",
                             {engram_slot_total_rows(static_cast<size_t>(slot)), Hy41Config::kEngramHeadDim}});
        }
    }

    // 3. SigLIP2 vision encoder (441 tensors).
    if (opts.load_vision) {
        constexpr size_t kVH = Hy41Config::kVisionHiddenSize;
        constexpr size_t kVI = Hy41Config::kVisionIntermediateSize;
        specs.push_back({"vit.embeddings.patch_embedding.weight", "BF16",
                         {kVH, 3u, Hy41Config::kVisionPatchSize, Hy41Config::kVisionPatchSize}});
        specs.push_back({"vit.embeddings.patch_embedding.bias", "BF16", {kVH}});
        specs.push_back({"vit.embeddings.position_embedding.weight", "BF16",
                         {Hy41Config::kVisionPosEmbedRows, kVH}});

        for (size_t v = 0; v < Hy41Config::kVisionNumLayers; ++v) {
            const std::string vp = vision_layer_prefix(v);
            specs.push_back({vp + "input_layernorm.weight", "BF16", {kVH}});
            specs.push_back({vp + "input_layernorm.bias", "BF16", {kVH}});
            specs.push_back({vp + "self_attn.q_proj.weight", "BF16", {kVH, kVH}});
            specs.push_back({vp + "self_attn.q_proj.bias", "BF16", {kVH}});
            specs.push_back({vp + "self_attn.k_proj.weight", "BF16", {kVH, kVH}});
            specs.push_back({vp + "self_attn.k_proj.bias", "BF16", {kVH}});
            specs.push_back({vp + "self_attn.v_proj.weight", "BF16", {kVH, kVH}});
            specs.push_back({vp + "self_attn.v_proj.bias", "BF16", {kVH}});
            specs.push_back({vp + "self_attn.o_proj.weight", "BF16", {kVH, kVH}});
            specs.push_back({vp + "self_attn.o_proj.bias", "BF16", {kVH}});
            specs.push_back({vp + "post_attention_layernorm.weight", "BF16", {kVH}});
            specs.push_back({vp + "post_attention_layernorm.bias", "BF16", {kVH}});
            specs.push_back({vp + "mlp.dense_h_to_4h.weight", "BF16", {kVI, kVH}});
            specs.push_back({vp + "mlp.dense_h_to_4h.bias", "BF16", {kVI}});
            specs.push_back({vp + "mlp.dense_4h_to_h.weight", "BF16", {kVH, kVI}});
            specs.push_back({vp + "mlp.dense_4h_to_h.bias", "BF16", {kVH}});
        }

        specs.push_back({"vit.perceive.norm.weight", "BF16", {kVH}});
        specs.push_back({"vit.perceive.proj.0.weight", "BF16",
                         {Hy41Config::kVisionPerceiveMidDim, kVH,
                          Hy41Config::kVisionSpatialMergeSize, Hy41Config::kVisionSpatialMergeSize}});
        specs.push_back({"vit.perceive.proj.0.bias", "BF16", {Hy41Config::kVisionPerceiveMidDim}});
        specs.push_back({"vit.perceive.proj.2.weight", "BF16",
                         {kH, Hy41Config::kVisionPerceiveMidDim, 1u, 1u}});
        specs.push_back({"vit.perceive.proj.2.bias", "BF16", {kH}});
        specs.push_back({"vit.perceive.image_newline", "BF16", {kH}});
    }

    // 4. DFly2.1 5-layer speculative drafter (131 tensors).
    if (opts.load_dfly2) {
        constexpr size_t kDflyHeads = Hy41Config::kSparseNumHeads;
        constexpr size_t kDflyQDim = kDflyHeads * Hy41Config::kQkHeadDim;
        constexpr size_t kDflyKvBRows =
            kDflyHeads * (Hy41Config::kQkNopeHeadDim + Hy41Config::kVHeadDim);
        constexpr size_t kDflyInter = Hy41Config::kDflyIntermediateSize;

        for (size_t i = 0; i < Hy41Config::kDflyNumLayers; ++i) {
            const std::string dp = dfly_layer_prefix(i);
            specs.push_back({dp + "input_layernorm.weight", "BF16", {kH}});
            specs.push_back({dp + "post_attention_layernorm.weight", "BF16", {kH}});
            specs.push_back({dp + "self_attn.q_a_proj.weight", "BF16", {Hy41Config::kQLoraRank, kH}});
            specs.push_back({dp + "self_attn.q_a_layernorm.weight", "BF16", {Hy41Config::kQLoraRank}});
            specs.push_back({dp + "self_attn.q_b_proj.weight", "F8_E4M3", {kDflyQDim, Hy41Config::kQLoraRank}});
            specs.push_back({dp + "self_attn.q_b_proj.weight_scale", "BF16", {64u, 8u}});
            specs.push_back({dp + "self_attn.kv_a_proj_with_mqa.weight", "BF16", {Hy41Config::kKvCompressedDim, kH}});
            specs.push_back({dp + "self_attn.kv_a_layernorm.weight", "BF16", {Hy41Config::kKvLoraRank}});
            specs.push_back({dp + "self_attn.kv_b_proj.weight", "BF16", {kDflyKvBRows, Hy41Config::kKvLoraRank}});
            specs.push_back({dp + "self_attn.linear_gate.weight", "F8_E4M3", {kDflyQDim, kH}});
            specs.push_back({dp + "self_attn.linear_gate.weight_scale", "BF16", {64u, 24u}});
            specs.push_back({dp + "self_attn.o_proj.weight", "F8_E4M3", {kH, kDflyQDim}});
            specs.push_back({dp + "self_attn.o_proj.weight_scale", "BF16", {24u, 64u}});
            specs.push_back({dp + "self_attn.learnable_sink_param", "BF16", {kDflyHeads}});
            specs.push_back({dp + "self_attn.post_proj_norm.weight", "BF16", {kH}});
            specs.push_back({dp + "mlp.gate_proj.weight", "F8_E4M3", {kDflyInter, kH}});
            specs.push_back({dp + "mlp.gate_proj.weight_scale", "BF16", {72u, 24u}});
            specs.push_back({dp + "mlp.up_proj.weight", "F8_E4M3", {kDflyInter, kH}});
            specs.push_back({dp + "mlp.up_proj.weight_scale", "BF16", {72u, 24u}});
            specs.push_back({dp + "mlp.down_proj.weight", "F8_E4M3", {kH, kDflyInter}});
            specs.push_back({dp + "mlp.down_proj.weight_scale", "BF16", {24u, 72u}});
        }

        specs.push_back({"model.dfly_layers.mtp_fusion.enorm.weight", "BF16", {kH}});
        specs.push_back({"model.dfly_layers.mtp_fusion.hnorm.weight", "BF16", {kH}});
        specs.push_back({"model.dfly_layers.mtp_fusion.eh_proj.weight", "BF16", {kH, 2u * kH}});
        specs.push_back({"model.dfly_layers.mtp_fusion.gate", "BF16", {kH}});
        specs.push_back({"model.dfly_layers.mtp_fusion.gate1", "BF16", {kH}});
        specs.push_back({"model.dfly_layers.mtp_fusion.gate2", "BF16", {kH}});
        specs.push_back({"model.dfly_layers.final_norm.weight", "BF16", {kH}});
        specs.push_back({"model.dfly_layers.lm_head.weight", "F8_E4M3", {Hy41Config::kVocabSize, kH}});
        specs.push_back({"model.dfly_layers.lm_head.weight_scale", "BF16", {944u, 24u}});
        specs.push_back({"model.dfly_layers.confidence_head.proj.weight", "BF16",
                         {1u, kH + Hy41Config::kDflyLogitCorrectionRank}});
        specs.push_back({"model.dfly_layers.confidence_head.proj.bias", "BF16", {1u}});

        const std::string lc = "model.dfly_layers.logit_correction.";
        specs.push_back({lc + "hidden_norm.weight", "BF16", {kH}});
        specs.push_back({lc + "embed_norm.weight", "BF16", {kH}});
        specs.push_back({lc + "slot_scale", "BF16", {Hy41Config::kDflyNumDraftSlots}});

        auto push_lc_int4 = [&](const std::string& sub, size_t rows, size_t cols) {
            specs.push_back({lc + sub + ".weight_packed", "I32",
                             {rows, cols / Hy41Config::kInt4PackFactor}});
            specs.push_back({lc + sub + ".weight_scale", "BF16",
                             {rows, cols / Hy41Config::kInt4GroupSize}});
            specs.push_back({lc + sub + ".weight_shape", "I64", {2u}});
        };
        push_lc_int4("gate_proj", Hy41Config::kDflyLogitCorrectionIntermediate, 2u * kH);
        push_lc_int4("up_proj", Hy41Config::kDflyLogitCorrectionIntermediate, 2u * kH);
        push_lc_int4("down_proj", Hy41Config::kDflyLogitCorrectionRank,
                     Hy41Config::kDflyLogitCorrectionIntermediate);
        push_lc_int4("out_proj", Hy41Config::kVocabSize, Hy41Config::kDflyLogitCorrectionRank);
    }

    return specs;
}

Hy41ValidationReport validate_hy41_checkpoint(const SafetensorsDirectory& dir,
                                              const Hy41LoadOptions& opts) {
    Hy41ValidationReport report{};
    const auto specs = expected_hy41_tensor_specs(opts);

    for (const auto& [name, entry] : dir.tensors()) {
        if (is_forbidden_scale_dtype(entry.dtype)) {
            throw std::runtime_error("Hy4.1 checkpoint contains forbidden E8M0/MXFP tensor '" +
                                     name + "' (" + entry.dtype + ")");
        }
    }

    for (const auto& spec : specs) {
        const SafetensorsTensorEntry* entry = dir.find(spec.name);
        if (entry == nullptr) {
            throw std::runtime_error("Hy4.1 checkpoint missing required tensor: " + spec.name);
        }
        validate_entry(*entry, spec);
        ++report.checked_tensors;

        if (spec.name.find(".engram_layer.multi_head_embedding.embedding.weight") != std::string::npos) {
            report.engram_mmap_bytes += entry->nbytes;
        } else if (spec.name.find(".engram_layer.lookup_table") != std::string::npos) {
            report.engram_lookup_host_bytes += entry->nbytes;
        } else {
            if (spec.name.starts_with("vit.")) {
                report.vision_bytes += entry->nbytes;
            } else if (spec.name.starts_with("model.dfly_layers.")) {
                report.dfly2_bytes += entry->nbytes;
            }
            if (!spec.name.ends_with(".weight_shape")) {
                report.gpu_resident_bytes += entry->nbytes;
            }
        }
    }

    return report;
}

// ============================================================================
// Hy41Weights move semantics and host-only Engram loader
// ============================================================================

void Hy41Weights::rebind_engram_pool_pointers() noexcept {
    const MmapShardPool* pool_ptr = engram_loaded_ ? &engram_mmap_pool_ : nullptr;
    for (auto& tbl : engram_tables_) {
        if (tbl.data != nullptr) {
            tbl.mmap_pool = pool_ptr;
        }
    }
}

Hy41Weights::Hy41Weights(Hy41Weights&& other) noexcept
    : embed_tokens_(other.embed_tokens_),
      lm_head_(other.lm_head_),
      final_norm_(other.final_norm_),
      hc_head_(other.hc_head_),
      layers_(other.layers_),
      engram_loaded_(other.engram_loaded_),
      engram_layers_(other.engram_layers_),
      engram_tables_(other.engram_tables_),
      engram_lookup_table_(std::move(other.engram_lookup_table_)),
      vision_(other.vision_),
      dfly2_(other.dfly2_),
      budget_(other.budget_),
      stats_(other.stats_),
      engram_mmap_pool_(std::move(other.engram_mmap_pool_))
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
      , int4_packed_pool_(std::move(other.int4_packed_pool_)),
      fp8_weight_pool_(std::move(other.fp8_weight_pool_)),
      bf16_pool_(std::move(other.bf16_pool_)),
      fp32_pool_(std::move(other.fp32_pool_))
#endif
{
    other.engram_loaded_ = false;
    other.vision_.loaded = false;
    other.dfly2_.loaded = false;
    rebind_engram_pool_pointers();
}

Hy41Weights& Hy41Weights::operator=(Hy41Weights&& other) noexcept {
    if (this != &other) {
        embed_tokens_ = other.embed_tokens_;
        lm_head_ = other.lm_head_;
        final_norm_ = other.final_norm_;
        hc_head_ = other.hc_head_;
        layers_ = other.layers_;
        engram_loaded_ = other.engram_loaded_;
        engram_layers_ = other.engram_layers_;
        engram_tables_ = other.engram_tables_;
        engram_lookup_table_ = std::move(other.engram_lookup_table_);
        vision_ = other.vision_;
        dfly2_ = other.dfly2_;
        budget_ = other.budget_;
        stats_ = other.stats_;
        engram_mmap_pool_ = std::move(other.engram_mmap_pool_);
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        int4_packed_pool_ = std::move(other.int4_packed_pool_);
        fp8_weight_pool_ = std::move(other.fp8_weight_pool_);
        bf16_pool_ = std::move(other.bf16_pool_);
        fp32_pool_ = std::move(other.fp32_pool_);
#endif
        other.engram_loaded_ = false;
        other.vision_.loaded = false;
        other.dfly2_.loaded = false;
        rebind_engram_pool_pointers();
    }
    return *this;
}

Hy41Weights Hy41Weights::load_engram_host_only(const std::filesystem::path& model_dir,
                                               size_t num_threads) {
    StartupTimer total_timer;
    Hy41Weights out;

    const auto dir = SafetensorsDirectory::open(model_dir, num_threads);
    out.stats_.index_scan_ms = dir.scan_ms();

    StartupTimer mmap_timer;
    {
        MmapShardPool tmp_shards(dir.shard_paths(), /*enable_readahead=*/false, /*use_mmap=*/false);
        read_and_verify_engram_lookup_table(dir, tmp_shards, out.engram_lookup_table_);
    }
    map_engram_host_tables(dir, out.engram_mmap_pool_, out.engram_tables_,
                           out.stats_.mapped_engram_bytes);
    out.engram_loaded_ = true;
    out.rebind_engram_pool_pointers();
    out.stats_.engram_mmap_ms = mmap_timer.elapsed_ms();
    out.stats_.total_ms = total_timer.elapsed_ms();
    return out;
}

// ============================================================================
// Full parallel GPU + native BF16 Engram mmap loader
// ============================================================================

Hy41Weights Hy41Weights::load(const std::filesystem::path& model_dir,
                              const Hy41LoadOptions& opts) {
#if !(defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA))
    (void)model_dir;
    (void)opts;
    throw std::runtime_error("Hy41Weights::load requires a CUDA build (Q4_CUDA=ON); "
                             "use Hy41Weights::load_engram_host_only for CPU-only Engram access");
#else
    StartupTimer total_timer;
    Hy41Weights out;

    const auto dir = SafetensorsDirectory::open(model_dir, opts.num_threads);
    out.stats_.index_scan_ms = dir.scan_ms();

    if (opts.validate_checkpoint) {
        StartupTimer val_timer;
        (void)validate_hy41_checkpoint(dir, opts);
        out.stats_.validate_ms = val_timer.elapsed_ms();
    }

    const Hy41PoolPlan plan = build_hy41_pool_plan(opts);
    out.budget_ = plan.budget;

    // 1. Allocate the 4 large contiguous device pools.
    StartupTimer alloc_timer;
    out.int4_packed_pool_.allocate(plan.budget.int4_packed_pool_bytes);
    out.fp8_weight_pool_.allocate(plan.budget.fp8_weight_pool_bytes);
    out.bf16_pool_.allocate(plan.budget.bf16_pool_bytes);
    out.fp32_pool_.allocate(plan.budget.fp32_pool_bytes);
    out.stats_.pool_alloc_ms = alloc_timer.elapsed_ms();

    std::byte* int4_base = out.int4_packed_pool_.data();
    std::byte* fp8_base = out.fp8_weight_pool_.data();
    std::byte* bf16_base = out.bf16_pool_.data();
    std::byte* fp32_base = out.fp32_pool_.data();

    auto ptr_bf16 = [&](size_t off) noexcept -> const DeviceBf16* {
        return reinterpret_cast<const DeviceBf16*>(bf16_base + off);
    };
    auto ptr_fp32 = [&](size_t off) noexcept -> const float* {
        return reinterpret_cast<const float*>(fp32_base + off);
    };
    auto ptr_fp8 = [&](size_t off) noexcept -> const uint8_t* {
        return reinterpret_cast<const uint8_t*>(fp8_base + off);
    };
    auto ptr_i32 = [&](size_t off) noexcept -> const int32_t* {
        return reinterpret_cast<const int32_t*>(int4_base + off);
    };

    // 2. Plan all H2D transfers and bind typed device views.
    std::vector<H2DTransferItem> items;
    items.reserve(kHy41ExpectedTotalTensors);

    constexpr size_t kH = Hy41Config::kHiddenSize;
    constexpr size_t kBf16 = sizeof(uint16_t);
    constexpr size_t kF32 = sizeof(float);

    auto queue_bf16 = [&](const std::string& name, size_t off, size_t nbytes) -> const DeviceBf16* {
        push_h2d(items, dir, name, bf16_base + off, nbytes);
        return ptr_bf16(off);
    };
    auto queue_fp32 = [&](const std::string& name, size_t off, size_t nbytes) -> const float* {
        push_h2d(items, dir, name, fp32_base + off, nbytes);
        return ptr_fp32(off);
    };
    auto queue_fp8 = [&](const std::string& w_name, const std::string& s_name,
                         const Fp8Offsets& o) -> Hy41Fp8MatrixView {
        push_h2d(items, dir, w_name, fp8_base + o.weight, o.rows * o.cols);
        push_h2d(items, dir, s_name, bf16_base + o.scale, o.scale_rows * o.scale_cols * kBf16);
        Hy41Fp8MatrixView v{};
        v.weight = ptr_fp8(o.weight);
        v.scale = ptr_bf16(o.scale);
        v.rows = o.rows;
        v.cols = o.cols;
        v.scale_rows = o.scale_rows;
        v.scale_cols = o.scale_cols;
        return v;
    };

    // Global tensors.
    out.embed_tokens_ = queue_bf16("model.embed_tokens.weight", plan.embed_tokens,
                                   Hy41Config::kVocabSize * kH * kBf16);
    out.lm_head_ = queue_bf16("lm_head.weight", plan.lm_head,
                              Hy41Config::kVocabSize * kH * kBf16);
    out.final_norm_ = queue_bf16("model.norm.weight", plan.final_norm, kH * kBf16);
    out.hc_head_.hc_head_fn = queue_fp32("model.hc_head.hc_head_fn", plan.hc_head_fn,
                                         Hy41Config::kHcMult * Hy41Config::kHcFlatDim * kF32);
    out.hc_head_.hc_head_base = queue_fp32("model.hc_head.hc_head_base", plan.hc_head_base,
                                           Hy41Config::kHcMult * kF32);
    out.hc_head_.hc_head_scale = queue_fp32("model.hc_head.hc_head_scale", plan.hc_head_scale, kF32);

    // 42 decoder layers.
    for (size_t l = 0; l < Hy41Config::kNumLayers; ++l) {
        const std::string p = layer_prefix(l);
        const auto& lo = plan.layers[l];
        auto& lw = out.layers_[l];
        const size_t n_heads = Hy41Config::layer_num_heads(l);
        const bool is_sparse = Hy41Config::is_sparse_layer(l);
        const size_t q_dim = n_heads * Hy41Config::kQkHeadDim;
        const size_t kv_b_rows = n_heads * (Hy41Config::kQkNopeHeadDim + Hy41Config::kVHeadDim);

        lw.layer_idx = l;
        lw.is_dense_mlp = (l == 0);
        lw.engram_slot = Hy41Config::engram_slot_for_layer(l);

        // iHC.
        lw.hc_attn.hc_fn = queue_fp32(p + "hc_attn_layer.hc_pre.hc_fn", lo.hc_attn.hc_fn,
                                      2u * Hy41Config::kHcMult * Hy41Config::kHcFlatDim * kF32);
        lw.hc_attn.hc_base = queue_fp32(p + "hc_attn_layer.hc_pre.hc_base", lo.hc_attn.hc_base,
                                        2u * Hy41Config::kHcMult * kF32);
        lw.hc_attn.hc_scale = queue_fp32(p + "hc_attn_layer.hc_pre.hc_scale", lo.hc_attn.hc_scale,
                                         2u * kF32);
        lw.hc_mlp.hc_fn = queue_fp32(p + "hc_mlp_layer.hc_pre.hc_fn", lo.hc_mlp.hc_fn,
                                     2u * Hy41Config::kHcMult * Hy41Config::kHcFlatDim * kF32);
        lw.hc_mlp.hc_base = queue_fp32(p + "hc_mlp_layer.hc_pre.hc_base", lo.hc_mlp.hc_base,
                                       2u * Hy41Config::kHcMult * kF32);
        lw.hc_mlp.hc_scale = queue_fp32(p + "hc_mlp_layer.hc_pre.hc_scale", lo.hc_mlp.hc_scale,
                                        2u * kF32);

        lw.input_layernorm = queue_bf16(p + "input_layernorm.weight", lo.input_layernorm, kH * kBf16);
        lw.post_attention_layernorm =
            queue_bf16(p + "post_attention_layernorm.weight", lo.post_attention_layernorm, kH * kBf16);

        // Attention.
        auto& aw = lw.attn;
        aw.num_heads = n_heads;
        aw.is_swa = !is_sparse;
        aw.is_fp8 = (l > 0);
        aw.has_indexer = is_sparse;

        aw.q_a_proj = queue_bf16(p + "self_attn.q_a_proj.weight", lo.q_a_proj,
                                 Hy41Config::kQLoraRank * kH * kBf16);
        aw.q_a_layernorm = queue_bf16(p + "self_attn.q_a_layernorm.weight", lo.q_a_layernorm,
                                      Hy41Config::kQLoraRank * kBf16);
        aw.kv_a_proj_with_mqa = queue_bf16(p + "self_attn.kv_a_proj_with_mqa.weight",
                                           lo.kv_a_proj_with_mqa,
                                           Hy41Config::kKvCompressedDim * kH * kBf16);
        aw.kv_a_layernorm = queue_bf16(p + "self_attn.kv_a_layernorm.weight", lo.kv_a_layernorm,
                                       Hy41Config::kKvLoraRank * kBf16);
        aw.kv_b_proj = queue_bf16(p + "self_attn.kv_b_proj.weight", lo.kv_b_proj,
                                  kv_b_rows * Hy41Config::kKvLoraRank * kBf16);
        aw.learnable_sink_param = queue_fp32(p + "self_attn.learnable_sink_param",
                                             lo.learnable_sink_param, n_heads * kF32);
        aw.post_proj_norm = queue_bf16(p + "self_attn.post_proj_norm.weight", lo.post_proj_norm,
                                       kH * kBf16);

        if (l == 0) {
            aw.q_b_proj_bf16 = queue_bf16(p + "self_attn.q_b_proj.weight", lo.q_b_proj_bf16,
                                          q_dim * Hy41Config::kQLoraRank * kBf16);
            aw.linear_gate_bf16 = queue_bf16(p + "self_attn.linear_gate.weight", lo.linear_gate_bf16,
                                             q_dim * kH * kBf16);
            aw.o_proj_bf16 = queue_bf16(p + "self_attn.o_proj.weight", lo.o_proj_bf16,
                                        kH * q_dim * kBf16);
        } else {
            aw.q_b_proj_fp8 = queue_fp8(p + "self_attn.q_b_proj.weight",
                                        p + "self_attn.q_b_proj.weight_scale", lo.q_b_proj_fp8);
            aw.linear_gate_fp8 = queue_fp8(p + "self_attn.linear_gate.weight",
                                           p + "self_attn.linear_gate.weight_scale", lo.linear_gate_fp8);
            aw.o_proj_fp8 = queue_fp8(p + "self_attn.o_proj.weight",
                                      p + "self_attn.o_proj.weight_scale", lo.o_proj_fp8);
        }

        if (is_sparse) {
            const std::string ip = p + "self_attn.compressed_indexer.";
            auto& iw = aw.indexer;
            const auto& io = lo.indexer;
            iw.query_projection = queue_bf16(
                ip + "query_projection.weight", io.query_projection,
                Hy41Config::kIndexerNumHeads * Hy41Config::kIndexerHeadDim * Hy41Config::kQLoraRank * kBf16);
            iw.token_key_projection = queue_bf16(
                ip + "token_key_projection.weight", io.token_key_projection,
                Hy41Config::kIndexerHeadDim * kH * kBf16);
            iw.token_key_norm = queue_bf16(
                ip + "token_key_norm.weight", io.token_key_norm, Hy41Config::kIndexerHeadDim * kBf16);
            iw.head_weight_projection = queue_bf16(
                ip + "head_weight_projection.weight", io.head_weight_projection,
                Hy41Config::kIndexerNumHeads * kH * kBf16);
            iw.key_value_projection = queue_fp32(
                ip + "key_value_projection.weight", io.key_value_projection,
                Hy41Config::kIndexerHeadDim * Hy41Config::kIndexerHeadDim * kF32);
            iw.key_gate_projection = queue_fp32(
                ip + "key_gate_projection.weight", io.key_gate_projection,
                Hy41Config::kIndexerHeadDim * Hy41Config::kIndexerHeadDim * kF32);
            iw.intra_group_ape = queue_fp32(
                ip + "intra_group_ape", io.intra_group_ape,
                Hy41Config::kIndexerCompressRatio * Hy41Config::kIndexerHeadDim * kF32);
            iw.key_norm = queue_fp32(
                ip + "key_norm.weight", io.key_norm, Hy41Config::kIndexerHeadDim * kF32);
        }

        // MLP.
        if (l == 0) {
            auto& dw = lw.dense_mlp;
            dw.gate_proj = queue_bf16(p + "mlp.gate_proj.weight", lo.dense_gate_proj,
                                      Hy41Config::kDenseIntermediateSize * kH * kBf16);
            dw.up_proj = queue_bf16(p + "mlp.up_proj.weight", lo.dense_up_proj,
                                    Hy41Config::kDenseIntermediateSize * kH * kBf16);
            dw.down_proj = queue_bf16(p + "mlp.down_proj.weight", lo.dense_down_proj,
                                      kH * Hy41Config::kDenseIntermediateSize * kBf16);
            dw.post_fc2_norm = queue_bf16(p + "mlp.post_fc2_norm.weight", lo.dense_post_fc2_norm,
                                          kH * kBf16);
        } else {
            auto& mw = lw.moe;
            mw.router_weight = queue_bf16(p + "mlp.gate.weight", lo.router_weight,
                                          Hy41Config::kNumRoutedExperts * kH * kBf16);
            mw.router_bias = queue_fp32(p + "mlp.gate.e_score_correction_bias", lo.router_bias,
                                        Hy41Config::kNumRoutedExperts * kF32);
            mw.routed_expert_down_proj = queue_bf16(
                p + "mlp.routed_expert_down_proj.weight", lo.routed_expert_down_proj,
                Hy41Config::kRoutedExpertHiddenSize * kH * kBf16);
            mw.routed_expert_up_proj = queue_bf16(
                p + "mlp.routed_expert_up_proj.weight", lo.routed_expert_up_proj,
                kH * Hy41Config::kRoutedExpertHiddenSize * kBf16);
            mw.shared_gate_proj = queue_bf16(
                p + "mlp.shared_experts.gate_proj.weight", lo.shared_gate_proj,
                Hy41Config::kMoeIntermediateSize * kH * kBf16);
            mw.shared_up_proj = queue_bf16(
                p + "mlp.shared_experts.up_proj.weight", lo.shared_up_proj,
                Hy41Config::kMoeIntermediateSize * kH * kBf16);
            mw.shared_down_proj = queue_bf16(
                p + "mlp.shared_experts.down_proj.weight", lo.shared_down_proj,
                kH * Hy41Config::kMoeIntermediateSize * kBf16);
            mw.combine_output_norm = queue_bf16(
                p + "mlp.combine_output_norm.weight", lo.combine_output_norm, kH * kBf16);

            auto queue_experts = [&](const std::string& p_name, const std::string& s_name,
                                     const Int4ExpertOffsets& o) -> Hy41Int4ExpertTensorView {
                const size_t p_bytes =
                    o.num_experts * o.rows * (o.cols / Hy41Config::kInt4PackFactor) * sizeof(int32_t);
                const size_t s_bytes =
                    o.num_experts * o.rows * (o.cols / Hy41Config::kInt4GroupSize) * kBf16;
                push_h2d(items, dir, p_name, int4_base + o.packed, p_bytes);
                push_h2d(items, dir, s_name, bf16_base + o.scale, s_bytes);
                Hy41Int4ExpertTensorView v{};
                v.packed = ptr_i32(o.packed);
                v.scale = ptr_bf16(o.scale);
                v.num_experts = o.num_experts;
                v.rows = o.rows;
                v.cols = o.cols;
                return v;
            };
            mw.gate_up_proj = queue_experts(p + "mlp.experts.gate_up_proj_packed",
                                            p + "mlp.experts.gate_up_proj_scale",
                                            lo.expert_gate_up);
            mw.down_proj = queue_experts(p + "mlp.experts.down_proj_packed",
                                         p + "mlp.experts.down_proj_scale",
                                         lo.expert_down);
        }
    }

    // 4 Engram layers (small GPU weights packed contiguously per group).
    if (opts.load_engram) {
        for (size_t s = 0; s < Hy41Config::kNumEngramLayers; ++s) {
            const size_t layer_idx = Hy41Config::kEngramLayerIndices[s];
            const std::string ep = layer_prefix(layer_idx) + "engram_layer.";
            const auto& eo = plan.engram[s];
            auto& ew = out.engram_layers_[s];
            ew.layer_idx = layer_idx;
            ew.slot_idx = s;

            ew.lookup_per_head_norms_packed = ptr_bf16(eo.lookup_per_head_norms_packed);
            for (size_t h = 0; h < Hy41Config::kEngramTotalHeads; ++h) {
                const size_t sub_bytes = Hy41Config::kEngramHeadDim * kBf16;
                const size_t off = eo.lookup_per_head_norms_packed + h * sub_bytes;
                ew.lookup_per_head_norms[h] = queue_bf16(
                    ep + "lookup_per_head_norms." + std::to_string(h) + ".weight", off, sub_bytes);
            }

            ew.value_proj_weight = queue_bf16(ep + "value_proj.weight", eo.value_proj_weight,
                                              kH * Hy41Config::kEngramEmbedDim * kBf16);
            ew.value_proj_bias = queue_bf16(ep + "value_proj.bias", eo.value_proj_bias, kH * kBf16);

            ew.key_proj_weights_packed = ptr_bf16(eo.key_proj_weights_packed);
            ew.key_proj_biases_packed = ptr_bf16(eo.key_proj_biases_packed);
            ew.norm_key_weights_packed = ptr_bf16(eo.norm_key_weights_packed);
            ew.norm_query_weights_packed = ptr_bf16(eo.norm_query_weights_packed);
            ew.unified_per_hc_scales_packed = ptr_bf16(eo.unified_per_hc_scales_packed);

            for (size_t c = 0; c < Hy41Config::kHcMult; ++c) {
                const std::string cs = std::to_string(c);
                const size_t kw_bytes = kH * Hy41Config::kEngramEmbedDim * kBf16;
                const size_t vec_bytes = kH * kBf16;
                ew.key_proj_weights[c] = queue_bf16(
                    ep + "key_projs." + cs + ".weight", eo.key_proj_weights_packed + c * kw_bytes, kw_bytes);
                ew.key_proj_biases[c] = queue_bf16(
                    ep + "key_projs." + cs + ".bias", eo.key_proj_biases_packed + c * vec_bytes, vec_bytes);
                ew.norm_key_weights[c] = queue_bf16(
                    ep + "norm_key." + cs + ".weight", eo.norm_key_weights_packed + c * vec_bytes, vec_bytes);
                ew.norm_query_weights[c] = queue_bf16(
                    ep + "norm_query." + cs + ".weight", eo.norm_query_weights_packed + c * vec_bytes, vec_bytes);
                ew.unified_per_hc_scales[c] = queue_bf16(
                    ep + "unified_per_hc_scales." + cs, eo.unified_per_hc_scales_packed + c * vec_bytes, vec_bytes);
            }
            ew.unified_pre_gamma = queue_bf16(ep + "unified_pre_gamma", eo.unified_pre_gamma, kH * kBf16);
        }
    }

    // SigLIP2 vision encoder.
    if (opts.load_vision) {
        constexpr size_t kVH = Hy41Config::kVisionHiddenSize;
        constexpr size_t kVI = Hy41Config::kVisionIntermediateSize;
        constexpr size_t kPatchCols = 3u * Hy41Config::kVisionPatchSize * Hy41Config::kVisionPatchSize;
        const auto& vo = plan.vision;
        auto& vw = out.vision_;
        vw.loaded = true;

        vw.patch_embedding_weight = queue_bf16("vit.embeddings.patch_embedding.weight",
                                               vo.patch_embedding_weight, kVH * kPatchCols * kBf16);
        vw.patch_embedding_bias = queue_bf16("vit.embeddings.patch_embedding.bias",
                                             vo.patch_embedding_bias, kVH * kBf16);
        vw.position_embedding_weight = queue_bf16("vit.embeddings.position_embedding.weight",
                                                  vo.position_embedding_weight,
                                                  Hy41Config::kVisionPosEmbedRows * kVH * kBf16);

        for (size_t v = 0; v < Hy41Config::kVisionNumLayers; ++v) {
            const std::string vp = vision_layer_prefix(v);
            const auto& vlo = vo.layers[v];
            auto& vlw = vw.layers[v];
            vlw.input_layernorm_weight = queue_bf16(vp + "input_layernorm.weight", vlo.input_layernorm_weight, kVH * kBf16);
            vlw.input_layernorm_bias = queue_bf16(vp + "input_layernorm.bias", vlo.input_layernorm_bias, kVH * kBf16);
            vlw.q_proj_weight = queue_bf16(vp + "self_attn.q_proj.weight", vlo.q_proj_weight, kVH * kVH * kBf16);
            vlw.q_proj_bias = queue_bf16(vp + "self_attn.q_proj.bias", vlo.q_proj_bias, kVH * kBf16);
            vlw.k_proj_weight = queue_bf16(vp + "self_attn.k_proj.weight", vlo.k_proj_weight, kVH * kVH * kBf16);
            vlw.k_proj_bias = queue_bf16(vp + "self_attn.k_proj.bias", vlo.k_proj_bias, kVH * kBf16);
            vlw.v_proj_weight = queue_bf16(vp + "self_attn.v_proj.weight", vlo.v_proj_weight, kVH * kVH * kBf16);
            vlw.v_proj_bias = queue_bf16(vp + "self_attn.v_proj.bias", vlo.v_proj_bias, kVH * kBf16);
            vlw.o_proj_weight = queue_bf16(vp + "self_attn.o_proj.weight", vlo.o_proj_weight, kVH * kVH * kBf16);
            vlw.o_proj_bias = queue_bf16(vp + "self_attn.o_proj.bias", vlo.o_proj_bias, kVH * kBf16);
            vlw.post_attention_layernorm_weight =
                queue_bf16(vp + "post_attention_layernorm.weight", vlo.post_attention_layernorm_weight, kVH * kBf16);
            vlw.post_attention_layernorm_bias =
                queue_bf16(vp + "post_attention_layernorm.bias", vlo.post_attention_layernorm_bias, kVH * kBf16);
            vlw.mlp_fc1_weight = queue_bf16(vp + "mlp.dense_h_to_4h.weight", vlo.mlp_fc1_weight, kVI * kVH * kBf16);
            vlw.mlp_fc1_bias = queue_bf16(vp + "mlp.dense_h_to_4h.bias", vlo.mlp_fc1_bias, kVI * kBf16);
            vlw.mlp_fc2_weight = queue_bf16(vp + "mlp.dense_4h_to_h.weight", vlo.mlp_fc2_weight, kVH * kVI * kBf16);
            vlw.mlp_fc2_bias = queue_bf16(vp + "mlp.dense_4h_to_h.bias", vlo.mlp_fc2_bias, kVH * kBf16);
        }

        vw.perceive_norm_weight = queue_bf16("vit.perceive.norm.weight", vo.perceive_norm_weight, kVH * kBf16);
        vw.perceive_proj0_weight = queue_bf16(
            "vit.perceive.proj.0.weight", vo.perceive_proj0_weight,
            Hy41Config::kVisionPerceiveMidDim * Hy41Config::kVisionPerceiveMidDim * kBf16);
        vw.perceive_proj0_bias = queue_bf16(
            "vit.perceive.proj.0.bias", vo.perceive_proj0_bias, Hy41Config::kVisionPerceiveMidDim * kBf16);
        vw.perceive_proj2_weight = queue_bf16(
            "vit.perceive.proj.2.weight", vo.perceive_proj2_weight,
            kH * Hy41Config::kVisionPerceiveMidDim * kBf16);
        vw.perceive_proj2_bias = queue_bf16("vit.perceive.proj.2.bias", vo.perceive_proj2_bias, kH * kBf16);
        vw.perceive_image_newline = queue_bf16("vit.perceive.image_newline", vo.perceive_image_newline, kH * kBf16);
    }

    // DFly2.1 5-layer speculative drafter.
    if (opts.load_dfly2) {
        const auto& d = plan.dfly2;
        auto& dw = out.dfly2_;
        dw.loaded = true;
        constexpr size_t kDflyHeads = Hy41Config::kSparseNumHeads;
        constexpr size_t kDflyKvBRows =
            kDflyHeads * (Hy41Config::kQkNopeHeadDim + Hy41Config::kVHeadDim);

        for (size_t i = 0; i < Hy41Config::kDflyNumLayers; ++i) {
            const std::string dp = dfly_layer_prefix(i);
            const auto& dlo = d.layers[i];
            auto& dlw = dw.layers[i];
            dlw.dfly_layer_idx = i;
            dlw.target_main_layer = Hy41Config::kDflyTargetLayers[i];

            dlw.input_layernorm = queue_bf16(dp + "input_layernorm.weight", dlo.input_layernorm, kH * kBf16);
            dlw.post_attention_layernorm =
                queue_bf16(dp + "post_attention_layernorm.weight", dlo.post_attention_layernorm, kH * kBf16);
            dlw.q_a_proj = queue_bf16(dp + "self_attn.q_a_proj.weight", dlo.q_a_proj,
                                      Hy41Config::kQLoraRank * kH * kBf16);
            dlw.q_a_layernorm = queue_bf16(dp + "self_attn.q_a_layernorm.weight", dlo.q_a_layernorm,
                                           Hy41Config::kQLoraRank * kBf16);
            dlw.q_b_proj = queue_fp8(dp + "self_attn.q_b_proj.weight",
                                     dp + "self_attn.q_b_proj.weight_scale", dlo.q_b_proj);
            dlw.kv_a_proj_with_mqa = queue_bf16(dp + "self_attn.kv_a_proj_with_mqa.weight",
                                                dlo.kv_a_proj_with_mqa,
                                                Hy41Config::kKvCompressedDim * kH * kBf16);
            dlw.kv_a_layernorm = queue_bf16(dp + "self_attn.kv_a_layernorm.weight",
                                            dlo.kv_a_layernorm, Hy41Config::kKvLoraRank * kBf16);
            dlw.kv_b_proj = queue_bf16(dp + "self_attn.kv_b_proj.weight", dlo.kv_b_proj,
                                       kDflyKvBRows * Hy41Config::kKvLoraRank * kBf16);
            dlw.linear_gate = queue_fp8(dp + "self_attn.linear_gate.weight",
                                        dp + "self_attn.linear_gate.weight_scale", dlo.linear_gate);
            dlw.o_proj = queue_fp8(dp + "self_attn.o_proj.weight",
                                   dp + "self_attn.o_proj.weight_scale", dlo.o_proj);
            dlw.learnable_sink_param = queue_bf16(dp + "self_attn.learnable_sink_param",
                                                  dlo.learnable_sink_param, kDflyHeads * kBf16);
            dlw.post_proj_norm = queue_bf16(dp + "self_attn.post_proj_norm.weight",
                                            dlo.post_proj_norm, kH * kBf16);
            dlw.mlp_gate_proj = queue_fp8(dp + "mlp.gate_proj.weight",
                                          dp + "mlp.gate_proj.weight_scale", dlo.mlp_gate_proj);
            dlw.mlp_up_proj = queue_fp8(dp + "mlp.up_proj.weight",
                                        dp + "mlp.up_proj.weight_scale", dlo.mlp_up_proj);
            dlw.mlp_down_proj = queue_fp8(dp + "mlp.down_proj.weight",
                                          dp + "mlp.down_proj.weight_scale", dlo.mlp_down_proj);
        }

        dw.mtp_fusion.enorm = queue_bf16("model.dfly_layers.mtp_fusion.enorm.weight", d.mtp_enorm, kH * kBf16);
        dw.mtp_fusion.hnorm = queue_bf16("model.dfly_layers.mtp_fusion.hnorm.weight", d.mtp_hnorm, kH * kBf16);
        dw.mtp_fusion.eh_proj = queue_bf16("model.dfly_layers.mtp_fusion.eh_proj.weight",
                                           d.mtp_eh_proj, kH * (2u * kH) * kBf16);
        dw.mtp_fusion.gate = queue_bf16("model.dfly_layers.mtp_fusion.gate", d.mtp_gate, kH * kBf16);
        dw.mtp_fusion.gate1 = queue_bf16("model.dfly_layers.mtp_fusion.gate1", d.mtp_gate1, kH * kBf16);
        dw.mtp_fusion.gate2 = queue_bf16("model.dfly_layers.mtp_fusion.gate2", d.mtp_gate2, kH * kBf16);

        dw.final_norm = queue_bf16("model.dfly_layers.final_norm.weight", d.final_norm, kH * kBf16);
        dw.lm_head = queue_fp8("model.dfly_layers.lm_head.weight",
                               "model.dfly_layers.lm_head.weight_scale", d.lm_head);

        dw.confidence_head.proj_weight = queue_bf16(
            "model.dfly_layers.confidence_head.proj.weight", d.conf_weight,
            (kH + Hy41Config::kDflyLogitCorrectionRank) * kBf16);
        dw.confidence_head.proj_bias = queue_bf16(
            "model.dfly_layers.confidence_head.proj.bias", d.conf_bias, kBf16);

        const std::string lc = "model.dfly_layers.logit_correction.";
        dw.logit_correction.hidden_norm = queue_bf16(lc + "hidden_norm.weight", d.lc_hidden_norm, kH * kBf16);
        dw.logit_correction.embed_norm = queue_bf16(lc + "embed_norm.weight", d.lc_embed_norm, kH * kBf16);
        dw.logit_correction.slot_scale = queue_bf16(
            lc + "slot_scale", d.lc_slot_scale, Hy41Config::kDflyNumDraftSlots * kBf16);

        auto queue_int4_mat = [&](const std::string& sub, const Int4MatrixOffsets& o) -> Hy41Int4MatrixView {
            const size_t p_bytes = o.rows * (o.cols / Hy41Config::kInt4PackFactor) * sizeof(int32_t);
            const size_t s_bytes = o.rows * (o.cols / Hy41Config::kInt4GroupSize) * kBf16;
            push_h2d(items, dir, lc + sub + ".weight_packed", int4_base + o.packed, p_bytes);
            push_h2d(items, dir, lc + sub + ".weight_scale", bf16_base + o.scale, s_bytes);
            Hy41Int4MatrixView v{};
            v.packed = ptr_i32(o.packed);
            v.scale = ptr_bf16(o.scale);
            v.rows = o.rows;
            v.cols = o.cols;
            return v;
        };
        dw.logit_correction.gate_proj = queue_int4_mat("gate_proj", d.lc_gate_proj);
        dw.logit_correction.up_proj = queue_int4_mat("up_proj", d.lc_up_proj);
        dw.logit_correction.down_proj = queue_int4_mat("down_proj", d.lc_down_proj);
        dw.logit_correction.out_proj = queue_int4_mat("out_proj", d.lc_out_proj);
    }

    // 3. Stream all GPU tensors in parallel using FastH2D (pread or mmap).
    {
        MmapShardPool gpu_shards(dir.shard_paths(), opts.enable_readahead,
                                 /*use_mmap=*/!opts.use_pread_for_gpu_weights);

        if (opts.load_dfly2) {
            const std::string lc = "model.dfly_layers.logit_correction.";
            verify_int64_shape_tensor(dir, gpu_shards, lc + "gate_proj.weight_shape",
                                      Hy41Config::kDflyLogitCorrectionIntermediate, 2 * static_cast<int64_t>(kH));
            verify_int64_shape_tensor(dir, gpu_shards, lc + "up_proj.weight_shape",
                                      Hy41Config::kDflyLogitCorrectionIntermediate, 2 * static_cast<int64_t>(kH));
            verify_int64_shape_tensor(dir, gpu_shards, lc + "down_proj.weight_shape",
                                      Hy41Config::kDflyLogitCorrectionRank,
                                      Hy41Config::kDflyLogitCorrectionIntermediate);
            verify_int64_shape_tensor(dir, gpu_shards, lc + "out_proj.weight_shape",
                                      Hy41Config::kVocabSize, Hy41Config::kDflyLogitCorrectionRank);
        }

        if (opts.load_engram) {
            read_and_verify_engram_lookup_table(dir, gpu_shards, out.engram_lookup_table_);
        }

        FastH2DOptions fast_opts{};
        fast_opts.num_threads = std::max<size_t>(1u, opts.num_threads);
        fast_opts.num_streams = std::max<size_t>(1u, opts.num_streams);
        fast_opts.chunk_bytes = opts.io_chunk_bytes;
        fast_opts.enable_readahead = opts.enable_readahead;
        fast_opts.nontemporal_copy = opts.nontemporal_copy;
        fast_opts.prefer_pread = opts.use_pread_for_gpu_weights;

        const FastH2DStats h2d_stats = stream_shards_to_device(gpu_shards, items, fast_opts);
        out.stats_.weights_h2d_ms = h2d_stats.elapsed_ms;
        out.stats_.loaded_gpu_bytes = h2d_stats.total_bytes;
    }

    // 3b. In-place GPU repack of routed-expert INT4 weights and scale tiles (0 extra VRAM).
#if defined(__CUDACC__)
    if (opts.repack_moe_int4) {
        StartupTimer repack_timer;
        cudaStream_t repack_stream = nullptr;
        Q4_CHECK(cudaStreamCreateWithFlags(&repack_stream, cudaStreamNonBlocking));
        try {
            for (size_t l = 1; l < Hy41Config::kNumLayers; ++l) {
                const auto& lo = plan.layers[l];
                auto& mw = out.layers_[l].moe;
                repack_moe_expert_tensor_inplace_gpu(
                    reinterpret_cast<int32_t*>(int4_base + lo.expert_gate_up.packed),
                    reinterpret_cast<DeviceBf16*>(bf16_base + lo.expert_gate_up.scale),
                    lo.expert_gate_up.num_experts,
                    lo.expert_gate_up.rows,
                    lo.expert_gate_up.cols,
                    repack_stream);
                repack_moe_expert_tensor_inplace_gpu(
                    reinterpret_cast<int32_t*>(int4_base + lo.expert_down.packed),
                    reinterpret_cast<DeviceBf16*>(bf16_base + lo.expert_down.scale),
                    lo.expert_down.num_experts,
                    lo.expert_down.rows,
                    lo.expert_down.cols,
                    repack_stream);
                mw.gate_up_proj.int4_repacked = true;
                mw.down_proj.int4_repacked = true;
                mw.int4_repacked = true;
            }
            Q4_CHECK(cudaStreamSynchronize(repack_stream));
        } catch (...) {
            cudaStreamDestroy(repack_stream);
            throw;
        }
        Q4_CHECK(cudaStreamDestroy(repack_stream));
        out.stats_.int4_repack_ms = repack_timer.elapsed_ms();
    }
#endif

    // 4. Map the 4 native 16-bit BF16 Engram embedding tables read-only on host (never in VRAM).
    if (opts.load_engram) {
        StartupTimer mmap_timer;
        map_engram_host_tables(dir, out.engram_mmap_pool_, out.engram_tables_,
                               out.stats_.mapped_engram_bytes);
        out.engram_loaded_ = true;
        out.rebind_engram_pool_pointers();
        out.stats_.engram_mmap_ms = mmap_timer.elapsed_ms();
    }

    out.stats_.total_ms = total_timer.elapsed_ms();
    return out;
#endif
}

} // namespace q4::engine::hy41
