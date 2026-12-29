// Hy4.1-flash-INT4 LatentMoE router, compressed-tensors INT4 routed experts,
// and unclamped dense SwiGLU operators (pure-CPU reference + SM120 CUDA kernels).
//
// Numerical guarantees:
// - Strict FP32 accumulation in all dot products, gating, and expert reductions (ZERO TF32).
// - Router selects Top-K by (sigmoid(logit) + e_score_correction_bias) with smaller
//   expert index tie-breaking, then normalizes the unbiased sigmoid scores and scales
//   by routed_scaling_factor (default 3.998).
// - Routed experts decode symmetric INT4 weights (LSB-first 8 nibbles per 32-bit word,
//   offset-8, BF16 group-128 scale), apply clamped SwiGLU (gate upper-clamped to
//   swiglu_limit=10.0, up clamped to [-10.0, 10.0]), and perform deterministic
//   weighted reduction without atomicAdd.
// - Dense SwiGLU applies unclamped overflow-safe SiLU(gate) * up in FP32.
//
// SM120 optimization paths:
// - Router: full-GPU 512-CTA vectorized 256-bit BF16 GEMV (M=1..16), 64xM/16 TC GEMM
//   (M=17..192), and 2-stage cp.async + ldmatrix.x4 BF16 TC GEMM (M>=193) writing FP32
//   logits into static device BSS, followed by a PDL-chained 8-warp (256-thread) parallel
//   Top-16 kernel using hardware warp-max reduction (`redux.sync.max.u32`) with exact bias +
//   sigmoid + smaller-index tie-breaking (zero extra workspace, CUDA-Graph safe).
// - M == 1 Decode: zero-SMEM, zero-loop 2D grid (`(I/16, top_k)` for gate_up and
//   `(H/16, top_k)` for down_partial) with low-register 256-bit streaming INT4 loads
//   (`LDG.E.NA.EFL2.256`), hoisted scale pointers, L1-cached inputs reused across paired
//   rows, zero-permute interleaved nibble unpack, and SM120 PDL.
// - M >= 2 (Batch Decode / DFly2.1 / Prefill): on-device expert bucketing + lean
//   256-bit register-tiled GEMV for sparse buckets (count=1..4, unpacking once across tokens) +
//   high-occupancy `kTileM=16/32` W4A16 TC kernels for small/medium M + dedicated Prefill
//   `kTileM=64` W4A16 TC kernels (4x2 warp tiling, fused in-register SwiGLU, 128B weight
//   prefetch, zero host syncs, deterministic unpermute-reduce).

#include "engine/models/hy41/moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/core/cuda_raii.hpp"
#include "engine/ops/sm120_primitives.cuh"
#endif

namespace q4::engine::hy41 {

namespace {

constexpr size_t align_up_bytes(size_t value, size_t alignment) noexcept {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

// Maximum token count using FP32 down_partials (6 MiB at M=64, zero intermediate BF16 rounding).
constexpr int kHy41MoeFp32PartialMaxTokens = 64;

struct alignas(16) Hy41MoeTile {
    int32_t expert_id;
    int32_t start;
    int32_t count;
    int32_t pad; // 1 when this expert spans multiple tiles, 0 for a single-tile expert
};

struct Hy41MoeWorkspaceLayout {
    size_t act_offset = 0;
    size_t down_partial_offset = 0;
    size_t counts_offset = 0;
    size_t offsets_offset = 0;
    size_t cursors_offset = 0;
    size_t num_tiles_offset = 0;
    size_t sorted_tok_offset = 0;
    size_t sorted_w_offset = 0;
    size_t inverse_map_offset = 0;
    size_t tiles_offset = 0;
    size_t total_bytes = 0;
    int max_tiles = 0;
    bool down_partial_fp32 = true;
};

Hy41MoeWorkspaceLayout compute_moe_workspace_layout(
    int num_tokens,
    int top_k,
    int moe_intermediate_size,
    int moe_hidden_size,
    int num_experts,
    int tile_m) noexcept {
    Hy41MoeWorkspaceLayout l{};
    if (num_tokens <= 0 || top_k <= 0 || moe_intermediate_size <= 0 || moe_hidden_size <= 0) {
        return l;
    }

    const size_t total_slots =
        static_cast<size_t>(num_tokens) * static_cast<size_t>(top_k);
    const size_t act_bytes = align_up_bytes(
        total_slots * static_cast<size_t>(moe_intermediate_size) * sizeof(uint16_t),
        kHy41MoeWorkspaceAlign);

    l.down_partial_fp32 = (num_tokens <= kHy41MoeFp32PartialMaxTokens);
    const size_t down_elem_bytes = l.down_partial_fp32 ? sizeof(float) : sizeof(uint16_t);
    const size_t down_bytes = align_up_bytes(
        total_slots * static_cast<size_t>(moe_hidden_size) * down_elem_bytes,
        kHy41MoeWorkspaceAlign);

    size_t off = 0;
    l.act_offset = off;
    off += act_bytes;
    l.down_partial_offset = off;
    off += down_bytes;

    if (num_tokens >= 2) {
        const int eff_experts = std::max(num_experts, kHy41RouterMaxExperts);
        const int eff_tile_m = std::max(tile_m, 16);
        const size_t t_bound_a = total_slots;
        const size_t t_bound_b =
            (total_slots + static_cast<size_t>(eff_tile_m) - 1u) /
                static_cast<size_t>(eff_tile_m) +
            static_cast<size_t>(eff_experts);
        l.max_tiles = static_cast<int>(std::min(t_bound_a, t_bound_b));

        l.counts_offset = off;
        off += align_up_bytes(static_cast<size_t>(eff_experts) * sizeof(int32_t),
                              kHy41MoeWorkspaceAlign);
        l.offsets_offset = off;
        off += align_up_bytes(static_cast<size_t>(eff_experts + 1) * sizeof(int32_t),
                              kHy41MoeWorkspaceAlign);
        l.cursors_offset = off;
        off += align_up_bytes(static_cast<size_t>(eff_experts) * sizeof(int32_t),
                              kHy41MoeWorkspaceAlign);
        l.num_tiles_offset = off;
        off += kHy41MoeWorkspaceAlign;
        l.sorted_tok_offset = off;
        off += align_up_bytes(total_slots * sizeof(int32_t), kHy41MoeWorkspaceAlign);
        l.sorted_w_offset = off;
        off += align_up_bytes(total_slots * sizeof(float), kHy41MoeWorkspaceAlign);
        l.inverse_map_offset = off;
        off += align_up_bytes(total_slots * sizeof(int32_t), kHy41MoeWorkspaceAlign);
        l.tiles_offset = off;
        off += align_up_bytes(static_cast<size_t>(l.max_tiles) * sizeof(Hy41MoeTile),
                              kHy41MoeWorkspaceAlign);
    }

    l.total_bytes = off;
    return l;
}

void validate_router_args(
    const void* hidden,
    const void* gate_weight,
    const int32_t* topk_indices,
    const float* topk_weights,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int top_k,
    bool enforce_cuda_expert_limit) {
    if (num_tokens < 0) {
        throw std::invalid_argument("hy41_moe_router: num_tokens must be non-negative");
    }
    if (hidden_size <= 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts) {
        throw std::invalid_argument("hy41_moe_router: invalid hidden_size / num_experts / top_k");
    }
    if (enforce_cuda_expert_limit && num_experts > kHy41RouterMaxExperts) {
        throw std::invalid_argument(
            "hy41_moe_router: CUDA router supports at most " +
            std::to_string(kHy41RouterMaxExperts) + " experts");
    }
    if (num_tokens > 0 &&
        (hidden == nullptr || gate_weight == nullptr ||
         topk_indices == nullptr || topk_weights == nullptr)) {
        throw std::invalid_argument("hy41_moe_router: null buffer pointer");
    }
}

void validate_experts_args(
    const void* routed_in,
    const int32_t* topk_indices,
    const float* topk_weights,
    const int32_t* gate_up_packed,
    const void* gate_up_scale,
    const int32_t* down_packed,
    const void* down_scale,
    const void* out,
    int num_tokens,
    int moe_hidden_size,
    int moe_intermediate_size,
    int num_experts,
    int top_k) {
    if (num_tokens < 0) {
        throw std::invalid_argument("hy41_latent_moe_experts: num_tokens must be non-negative");
    }
    if (moe_hidden_size <= 0 ||
        (moe_hidden_size % static_cast<int>(Hy41Config::kInt4GroupSize)) != 0) {
        throw std::invalid_argument(
            "hy41_latent_moe_experts: moe_hidden_size must be a positive multiple of 128");
    }
    if (moe_intermediate_size <= 0 ||
        (moe_intermediate_size % static_cast<int>(Hy41Config::kInt4GroupSize)) != 0) {
        throw std::invalid_argument(
            "hy41_latent_moe_experts: moe_intermediate_size must be a positive multiple of 128");
    }
    if (num_experts <= 0 || top_k <= 0) {
        throw std::invalid_argument("hy41_latent_moe_experts: invalid num_experts or top_k");
    }
    if (num_tokens > 0 &&
        (routed_in == nullptr || topk_indices == nullptr || topk_weights == nullptr ||
         gate_up_packed == nullptr || gate_up_scale == nullptr ||
         down_packed == nullptr || down_scale == nullptr || out == nullptr)) {
        throw std::invalid_argument("hy41_latent_moe_experts: null buffer pointer");
    }
}

// Compute strict FP32 dot product between an FP32 input vector and a compressed-tensors
// symmetric INT4 row (group_size=128, 8 nibbles per 32-bit word).
// Supports both raw [E, rows, G] layout and repacked nibble-interleaved + [E, rows/16, G, 16] scales.
template <bool kRepacked>
float int4_row_dot_cpu_impl(
    const float* x,
    const int32_t* packed_row,
    const uint16_t* expert_scale_bf16,
    size_t row_in_expert,
    int k_dim) noexcept {
    const int num_groups = k_dim / static_cast<int>(Hy41Config::kInt4GroupSize);
    float total = 0.0f;
    for (int g = 0; g < num_groups; ++g) {
        const size_t sc_idx = kRepacked
            ? (((row_in_expert >> 4) * static_cast<size_t>(num_groups) + static_cast<size_t>(g)) * 16u +
               (row_in_expert & 15u))
            : (row_in_expert * static_cast<size_t>(num_groups) + static_cast<size_t>(g));
        const float scale = q4::engine::bf16_bits_to_f32(expert_scale_bf16[sc_idx]);
        const int word_base = g * 16; // 128 elements / 8 nibbles per word
        const int x_base = g * 128;
        float group_acc = 0.0f;
        for (int w_idx = 0; w_idx < 16; ++w_idx) {
            const uint32_t raw_word = static_cast<uint32_t>(packed_row[word_base + w_idx]);
            const uint32_t word = kRepacked ? hy41_unrepack_int4_word_interleaved(raw_word) : raw_word;
            const float* x_ptr = x + x_base + w_idx * 8;
            for (int lane = 0; lane < 8; ++lane) {
                const int q = static_cast<int>((word >> (4u * static_cast<unsigned>(lane))) & 0xFu) - 8;
                group_acc += static_cast<float>(q) * x_ptr[lane];
            }
        }
        total += group_acc * scale;
    }
    return total;
}

template <typename GateWeightAccessor>
void hy41_moe_router_cpu_impl(
    const uint16_t* hidden_bf16,
    GateWeightAccessor load_weight,
    const float* expert_bias_f32,
    int32_t* topk_indices,
    float* topk_weights,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int top_k,
    float routed_scaling_factor) {
    if (num_tokens == 0) {
        return;
    }

    std::vector<float> hidden_row(static_cast<size_t>(hidden_size));
    std::vector<float> probs(static_cast<size_t>(num_experts));
    std::vector<float> choices(static_cast<size_t>(num_experts));
    std::vector<uint8_t> used(static_cast<size_t>(num_experts));

    for (int t = 0; t < num_tokens; ++t) {
        const uint16_t* h_src =
            hidden_bf16 + static_cast<size_t>(t) * static_cast<size_t>(hidden_size);
        for (int d = 0; d < hidden_size; ++d) {
            hidden_row[static_cast<size_t>(d)] = q4::engine::bf16_bits_to_f32(h_src[d]);
        }

        for (int e = 0; e < num_experts; ++e) {
            float dot = 0.0f;
            const size_t row_base = static_cast<size_t>(e) * static_cast<size_t>(hidden_size);
            for (int d = 0; d < hidden_size; ++d) {
                dot += hidden_row[static_cast<size_t>(d)] * load_weight(row_base + static_cast<size_t>(d));
            }
            const float prob = q4::engine::sigmoid_f32(dot);
            const float bias = (expert_bias_f32 != nullptr) ? expert_bias_f32[e] : 0.0f;
            probs[static_cast<size_t>(e)] = prob;
            choices[static_cast<size_t>(e)] = prob + bias;
        }

        std::fill(used.begin(), used.end(), uint8_t{0});
        int32_t* idx_out = topk_indices + static_cast<size_t>(t) * static_cast<size_t>(top_k);
        float* w_out = topk_weights + static_cast<size_t>(t) * static_cast<size_t>(top_k);

        float prob_sum = 0.0f;
        for (int s = 0; s < top_k; ++s) {
            int best_e = -1;
            float best_val = -std::numeric_limits<float>::infinity();
            for (int e = 0; e < num_experts; ++e) {
                if (used[static_cast<size_t>(e)] != 0u) {
                    continue;
                }
                const float v = choices[static_cast<size_t>(e)];
                if (best_e < 0 || v > best_val || (v == best_val && e < best_e)) {
                    best_val = v;
                    best_e = e;
                }
            }
            used[static_cast<size_t>(best_e)] = 1u;
            idx_out[s] = static_cast<int32_t>(best_e);
            const float p = probs[static_cast<size_t>(best_e)];
            w_out[s] = p;
            prob_sum += p;
        }

        const float denom = prob_sum + 1.0e-20f;
        for (int s = 0; s < top_k; ++s) {
            w_out[s] = (w_out[s] / denom) * routed_scaling_factor;
        }
    }
}

} // namespace

void hy41_repack_int4_packed_cpu(int32_t* packed, size_t num_words) noexcept {
    if (packed == nullptr || num_words == 0) {
        return;
    }
    auto* words = reinterpret_cast<uint32_t*>(packed);
    for (size_t i = 0; i < num_words; ++i) {
        words[i] = hy41_repack_int4_word_interleaved(words[i]);
    }
}

void hy41_repack_int4_scales_tile16_cpu(
    uint16_t* scales_bf16,
    size_t num_experts,
    size_t rows,
    size_t num_groups) {
    if (num_experts == 0 || rows == 0 || num_groups == 0) {
        return;
    }
    if (scales_bf16 == nullptr) {
        throw std::invalid_argument("hy41_repack_int4_scales_tile16_cpu: null scales pointer");
    }
    if ((rows % 16u) != 0u) {
        throw std::invalid_argument("hy41_repack_int4_scales_tile16_cpu: rows must be a multiple of 16");
    }
    std::vector<uint16_t> tile_buf(16u * num_groups);
    const size_t total_tiles = num_experts * (rows / 16u);
    for (size_t t = 0; t < total_tiles; ++t) {
        uint16_t* tile_ptr = scales_bf16 + t * (16u * num_groups);
        for (size_t r = 0; r < 16u; ++r) {
            for (size_t g = 0; g < num_groups; ++g) {
                tile_buf[g * 16u + r] = tile_ptr[r * num_groups + g];
            }
        }
        std::memcpy(tile_ptr, tile_buf.data(), tile_buf.size() * sizeof(uint16_t));
    }
}

void hy41_repack_moe_int4_cpu(
    int32_t* packed,
    uint16_t* scales_bf16,
    size_t num_experts,
    size_t rows,
    size_t cols) {
    if ((cols % Hy41Config::kInt4GroupSize) != 0u) {
        throw std::invalid_argument("hy41_repack_moe_int4_cpu: cols must be a multiple of 128");
    }
    const size_t num_words = num_experts * rows * (cols / Hy41Config::kInt4PackFactor);
    const size_t num_groups = cols / Hy41Config::kInt4GroupSize;
    hy41_repack_int4_packed_cpu(packed, num_words);
    hy41_repack_int4_scales_tile16_cpu(scales_bf16, num_experts, rows, num_groups);
}

size_t hy41_moe_workspace_bytes(
    int num_tokens,
    int top_k,
    int moe_intermediate_size) noexcept {
    if (num_tokens <= 0 || top_k <= 0 || moe_intermediate_size <= 0) {
        return 0;
    }
    const int tile_m = (num_tokens <= 64) ? 16 : 32;
    return compute_moe_workspace_layout(
               num_tokens,
               top_k,
               moe_intermediate_size,
               moe_intermediate_size,
               kHy41RouterMaxExperts,
               tile_m)
        .total_bytes;
}

void hy41_moe_router_cpu(
    const uint16_t* hidden_bf16,
    const uint16_t* gate_weight_bf16,
    const float* expert_bias_f32,
    int32_t* topk_indices,
    float* topk_weights,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int top_k,
    float routed_scaling_factor) {
    validate_router_args(
        hidden_bf16, gate_weight_bf16, topk_indices, topk_weights,
        num_tokens, hidden_size, num_experts, top_k, false);
    hy41_moe_router_cpu_impl(
        hidden_bf16,
        [gate_weight_bf16](size_t offset) noexcept {
            return q4::engine::bf16_bits_to_f32(gate_weight_bf16[offset]);
        },
        expert_bias_f32,
        topk_indices,
        topk_weights,
        num_tokens,
        hidden_size,
        num_experts,
        top_k,
        routed_scaling_factor);
}

void hy41_moe_router_cpu(
    const uint16_t* hidden_bf16,
    const float* gate_weight_f32,
    const float* expert_bias_f32,
    int32_t* topk_indices,
    float* topk_weights,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int top_k,
    float routed_scaling_factor) {
    validate_router_args(
        hidden_bf16, gate_weight_f32, topk_indices, topk_weights,
        num_tokens, hidden_size, num_experts, top_k, false);
    hy41_moe_router_cpu_impl(
        hidden_bf16,
        [gate_weight_f32](size_t offset) noexcept {
            return gate_weight_f32[offset];
        },
        expert_bias_f32,
        topk_indices,
        topk_weights,
        num_tokens,
        hidden_size,
        num_experts,
        top_k,
        routed_scaling_factor);
}

void hy41_latent_moe_experts_cpu(
    const uint16_t* routed_in_bf16,
    const int32_t* topk_indices,
    const float* topk_weights,
    const int32_t* gate_up_packed,
    const uint16_t* gate_up_scale_bf16,
    const int32_t* down_packed,
    const uint16_t* down_scale_bf16,
    uint16_t* out_bf16,
    int num_tokens,
    int moe_hidden_size,
    int moe_intermediate_size,
    int num_experts,
    int top_k,
    float swiglu_limit,
    bool int4_repacked) {
    validate_experts_args(
        routed_in_bf16, topk_indices, topk_weights,
        gate_up_packed, gate_up_scale_bf16,
        down_packed, down_scale_bf16, out_bf16,
        num_tokens, moe_hidden_size, moe_intermediate_size, num_experts, top_k);
    if (num_tokens == 0) {
        return;
    }

    const size_t h_dim = static_cast<size_t>(moe_hidden_size);
    const size_t i_dim = static_cast<size_t>(moe_intermediate_size);
    const size_t gu_packed_stride = h_dim / Hy41Config::kInt4PackFactor;
    const size_t gu_scale_stride = h_dim / Hy41Config::kInt4GroupSize;
    const size_t gu_expert_rows = 2u * i_dim;
    const size_t dn_packed_stride = i_dim / Hy41Config::kInt4PackFactor;
    const size_t dn_scale_stride = i_dim / Hy41Config::kInt4GroupSize;

    std::vector<float> in_row(h_dim);
    std::vector<float> act_row(i_dim);
    std::vector<float> out_accum(h_dim);

    for (int t = 0; t < num_tokens; ++t) {
        const uint16_t* in_src = routed_in_bf16 + static_cast<size_t>(t) * h_dim;
        for (size_t d = 0; d < h_dim; ++d) {
            in_row[d] = q4::engine::bf16_bits_to_f32(in_src[d]);
        }

        std::fill(out_accum.begin(), out_accum.end(), 0.0f);

        const int32_t* tok_idx =
            topk_indices + static_cast<size_t>(t) * static_cast<size_t>(top_k);
        const float* tok_w =
            topk_weights + static_cast<size_t>(t) * static_cast<size_t>(top_k);

        for (int s = 0; s < top_k; ++s) {
            const int32_t expert_id = tok_idx[s];
            if (expert_id < 0 || expert_id >= num_experts) {
                continue;
            }
            const size_t e_idx = static_cast<size_t>(expert_id);
            const size_t gu_base_row = e_idx * gu_expert_rows;
            const uint16_t* gu_exp_scale =
                gate_up_scale_bf16 + gu_base_row * gu_scale_stride;

            // Step 1: gate_up_proj + clamped SwiGLU, quantized back to BF16 to match GPU workspace.
            for (size_t i = 0; i < i_dim; ++i) {
                const size_t gate_row = gu_base_row + i;
                const size_t up_row = gu_base_row + i_dim + i;
                const float g = int4_repacked
                    ? int4_row_dot_cpu_impl<true>(
                          in_row.data(),
                          gate_up_packed + gate_row * gu_packed_stride,
                          gu_exp_scale,
                          i,
                          moe_hidden_size)
                    : int4_row_dot_cpu_impl<false>(
                          in_row.data(),
                          gate_up_packed + gate_row * gu_packed_stride,
                          gu_exp_scale,
                          i,
                          moe_hidden_size);
                const float u = int4_repacked
                    ? int4_row_dot_cpu_impl<true>(
                          in_row.data(),
                          gate_up_packed + up_row * gu_packed_stride,
                          gu_exp_scale,
                          i_dim + i,
                          moe_hidden_size)
                    : int4_row_dot_cpu_impl<false>(
                          in_row.data(),
                          gate_up_packed + up_row * gu_packed_stride,
                          gu_exp_scale,
                          i_dim + i,
                          moe_hidden_size);
                const float act = hy41_clamped_swiglu_f32(g, u, swiglu_limit);
                act_row[i] = q4::engine::round_bf16_f32(act);
            }

            // Step 2: down_proj + weighted accumulation in strict FP32.
            const float weight = tok_w[s];
            const size_t dn_base_row = e_idx * h_dim;
            const uint16_t* dn_exp_scale =
                down_scale_bf16 + dn_base_row * dn_scale_stride;
            for (size_t h = 0; h < h_dim; ++h) {
                const size_t dn_row = dn_base_row + h;
                const float val = int4_repacked
                    ? int4_row_dot_cpu_impl<true>(
                          act_row.data(),
                          down_packed + dn_row * dn_packed_stride,
                          dn_exp_scale,
                          h,
                          moe_intermediate_size)
                    : int4_row_dot_cpu_impl<false>(
                          act_row.data(),
                          down_packed + dn_row * dn_packed_stride,
                          dn_exp_scale,
                          h,
                          moe_intermediate_size);
                out_accum[h] += weight * val;
            }
        }

        uint16_t* out_dst = out_bf16 + static_cast<size_t>(t) * h_dim;
        for (size_t h = 0; h < h_dim; ++h) {
            out_dst[h] = q4::engine::f32_to_bf16_bits(out_accum[h]);
        }
    }
}

void hy41_dense_swiglu_cpu(
    const uint16_t* gate_bf16,
    const uint16_t* up_bf16,
    uint16_t* out_bf16,
    size_t num_elements) {
    if (num_elements == 0) {
        return;
    }
    if (gate_bf16 == nullptr || up_bf16 == nullptr || out_bf16 == nullptr) {
        throw std::invalid_argument("hy41_dense_swiglu_cpu: null buffer pointer");
    }
    for (size_t i = 0; i < num_elements; ++i) {
        const float g = q4::engine::bf16_bits_to_f32(gate_bf16[i]);
        const float u = q4::engine::bf16_bits_to_f32(up_bf16[i]);
        out_bf16[i] = q4::engine::f32_to_bf16_bits(hy41_silu_f32(g) * u);
    }
}

// ============================================================================
// SM120 CUDA kernels and host launchers (zero stack, zero local memory, FP32)
// ============================================================================

#if defined(__CUDACC__)

namespace {

constexpr int kSmemCacheMaxDim = 4096;
constexpr int kHy41RouterBssMaxTokens = 1536;

// Static 3.00 MiB device buffer for [M_chunk, 512] FP32 router logits (0 cudaMalloc, CUDA-Graph safe).
__device__ __align__(256) float g_hy41_router_logits_bss[
    static_cast<size_t>(kHy41RouterBssMaxTokens) * kHy41RouterMaxExperts];

inline bool ptr_aligned(const void* p, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u;
}

inline bool hy41_moe_l2_keep_multitile_enabled() noexcept {
    static const bool enabled = []() {
        const char* val = std::getenv("Q4_HY41_MOE_L2_KEEP");
        return !(val != nullptr && val[0] == '0' && val[1] == '\0');
    }();
    return enabled;
}

inline bool hy41_moe_unperm_v8_enabled() noexcept {
    static const bool enabled = []() {
        const char* val = std::getenv("Q4_HY41_MOE_UNPERM_V8");
        return !(val != nullptr && val[0] == '0' && val[1] == '\0');
    }();
    return enabled;
}

template <typename KernelFn, typename... Args>
inline void launch_pdl_smem_ex(
    KernelFn fn,
    dim3 grid,
    dim3 block,
    size_t dynamic_smem_bytes,
    cudaStream_t stream,
    Args... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = dynamic_smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    Q4_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

// ----------------------------------------------------------------------------
// SM120 PTX memory, cluster, math, and INT4 unpack helpers
// ----------------------------------------------------------------------------

__device__ __forceinline__ int32_t ld_global_ca_i32(const int32_t* ptr) noexcept {
    int32_t v;
    asm volatile("ld.global.ca.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_global_ca_f32(const float* ptr) noexcept {
    float v;
    asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_ca_u4(const void* __restrict__ ptr) noexcept {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float2 ld_global_ca_f2(const void* __restrict__ ptr) noexcept {
    float2 v;
    asm volatile("ld.global.ca.v2.f32 {%0,%1}, [%2];"
                 : "=f"(v.x), "=f"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_global_ca_f4(const void* __restrict__ ptr) noexcept {
    float4 v;
    asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ld_ca_v8(
    const void* __restrict__ ptr, uint4& a, uint4& b) noexcept {
    asm volatile("ld.global.ca.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
                   "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(ptr));
}

// 128-bit streaming weight load (evicts caches on one-shot expert reads).
__device__ __forceinline__ uint4 ld_cs_u4(const void* __restrict__ ptr) noexcept {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// SM120 128-bit streaming weight load bypassing L1, evicting L2 first, 128B sector prefetch.
__device__ __forceinline__ uint4 ld_na_ef_128b_u4(const void* __restrict__ ptr) noexcept {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::128B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(policy));
    return v;
}

// SM120 128-bit streaming weight load bypassing L1 with 128-byte L2 sector prefetch.
__device__ __forceinline__ uint4 ld_na_128b_u4(const void* __restrict__ ptr) noexcept {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// SM120 128-bit read-only weight load keeping L1 briefly for sibling warps with 128B L2 prefetch.
__device__ __forceinline__ uint4 ld_nc_l1ef_128b_u4(const void* __restrict__ ptr) noexcept {
    uint4 v;
    asm volatile("ld.global.nc.L1::evict_first.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// SM120 256-bit streaming weight load bypassing L1, evicting L2 first, 128B sector prefetch.
__device__ __forceinline__ void ld_na_ef_v8(
    const void* __restrict__ ptr, uint4& a, uint4& b) noexcept {
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
                   "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(ptr));
}

// SM120 256-bit read-only load evicting L1 while retaining L2 across sibling CTAs.
__device__ __forceinline__ void ld_nc_l1ef_v8(
    const void* __restrict__ ptr, uint4& a, uint4& b) noexcept {
    asm volatile("ld.global.nc.L1::evict_first.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
                   "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(ptr));
}

// Asynchronous 16-byte global-to-shared copy (L1+L2 cached) with hardware zero-fill when invalid.
__device__ __forceinline__ void dev_cp_async16_ca_z(
    void* dst, const void* src, bool valid) noexcept {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

// Asynchronous 16-byte global-to-shared copy with hardware zero-fill when invalid.
__device__ __forceinline__ void dev_cp_async16_z(
    void* dst, const void* src, bool valid) noexcept {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ int dev_index_swz64(int row, int chunk) noexcept {
    return (row << 3) + (chunk ^ (row & 7));
}

__device__ __forceinline__ uint32_t dev_repack_int4_word_interleaved(uint32_t w) noexcept {
    return ((w & 0x0000000Fu) << 0) |
           ((w & 0x00000F00u) >> 4) |
           ((w & 0x000F0000u) >> 8) |
           ((w & 0x0F000000u) >> 12) |
           ((w & 0x000000F0u) << 12) |
           ((w & 0x0000F000u) << 8) |
           ((w & 0x00F00000u) << 4) |
           ((w & 0xF0000000u) << 0);
}

__device__ __forceinline__ float dev_fast_rcp_f32(float x) noexcept {
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float dev_sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        return dev_fast_rcp_f32(1.0f + __expf(-x));
    }
    const float e = __expf(x);
    return e * dev_fast_rcp_f32(1.0f + e);
}

__device__ __forceinline__ float dev_silu_f32(float x) noexcept {
    if (x <= -104.0f) {
        return 0.0f;
    }
    if (x >= 0.0f) {
        return x * dev_fast_rcp_f32(1.0f + __expf(-x));
    }
    const float e = __expf(x);
    return (x * e) * dev_fast_rcp_f32(1.0f + e);
}

__device__ __forceinline__ float dev_clamped_swiglu_f32(
    float gate, float up, float swiglu_limit) noexcept {
    const float g = fminf(gate, swiglu_limit);
    const float u = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
    return dev_silu_f32(g) * u;
}

__device__ __forceinline__ bool dev_is_better_choice(
    float val_a, int idx_a, float val_b, int idx_b) noexcept {
    if (idx_a < 0) {
        return false;
    }
    if (idx_b < 0) {
        return true;
    }
    return (val_a > val_b) || (val_a == val_b && idx_a < idx_b);
}

__device__ __forceinline__ __nv_bfloat162 dev_u32_to_bf162(uint32_t raw) noexcept {
    __nv_bfloat162 v;
    memcpy(&v, &raw, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t dev_bf162_to_u32(__nv_bfloat162 v) noexcept {
    uint32_t raw;
    memcpy(&raw, &v, sizeof(raw));
    return raw;
}

__device__ __forceinline__ uint32_t dev_lop3_and_or(
    uint32_t a, uint32_t b, uint32_t c) noexcept {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ uint32_t dev_sub_bf16x2(uint32_t a, uint32_t b) noexcept {
    uint32_t out;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t dev_prmt_b32(
    uint32_t a, uint32_t b, uint32_t sel) noexcept {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

// Branchless exact unpack of 8 unsigned offset-8 INT4 nibbles into 4 contiguous BF16x2 pairs:
//   b01=(q0,q1), b23=(q2,q3), b45=(q4,q5), b67=(q6,q7), q_i = u_i - 8 in [-8..+7].
// When kRepacked is true (word holds [q0,q2,q4,q6,q1,q3,q5,q7]), zero prmt.b32 ops are emitted.
template <bool kRepacked>
__device__ __forceinline__ void dev_unpack_int4x8_bf16x2(
    uint32_t word,
    uint32_t& b01, uint32_t& b23, uint32_t& b45, uint32_t& b67) noexcept {
    constexpr uint32_t kMask = 0x000F000Fu;
    constexpr uint32_t kBase = 0x43004300u; // bf162(128.0, 128.0)
    constexpr uint32_t kBias = 0x43084308u; // bf162(136.0, 136.0)
    const uint32_t r0 = dev_sub_bf16x2(dev_lop3_and_or(word, kMask, kBase), kBias);
    const uint32_t r1 = dev_sub_bf16x2(dev_lop3_and_or(word >> 4, kMask, kBase), kBias);
    const uint32_t r2 = dev_sub_bf16x2(dev_lop3_and_or(word >> 8, kMask, kBase), kBias);
    const uint32_t r3 = dev_sub_bf16x2(dev_lop3_and_or(word >> 12, kMask, kBase), kBias);
    if constexpr (kRepacked) {
        b01 = r0;
        b23 = r1;
        b45 = r2;
        b67 = r3;
    } else {
        b01 = dev_prmt_b32(r0, r1, 0x5410u);
        b23 = dev_prmt_b32(r2, r3, 0x5410u);
        b45 = dev_prmt_b32(r0, r1, 0x7632u);
        b67 = dev_prmt_b32(r2, r3, 0x7632u);
    }
}

// Strict FP32 dot product of 8 packed INT4 weights in one uint32 word with 8 FP32 inputs.
template <bool kRepacked>
__device__ __forceinline__ float dev_dot8_int4_f32_t(
    uint32_t word, float4 xa, float4 xb) noexcept {
    constexpr uint32_t kMask = 0x000F000Fu;
    constexpr uint32_t kBase = 0x43004300u;
    constexpr uint32_t kBias = 0x43084308u;
    const uint32_t r0 = dev_sub_bf16x2(dev_lop3_and_or(word, kMask, kBase), kBias);
    const uint32_t r1 = dev_sub_bf16x2(dev_lop3_and_or(word >> 4, kMask, kBase), kBias);
    const uint32_t r2 = dev_sub_bf16x2(dev_lop3_and_or(word >> 8, kMask, kBase), kBias);
    const uint32_t r3 = dev_sub_bf16x2(dev_lop3_and_or(word >> 12, kMask, kBase), kBias);
    float acc = 0.0f;
    if constexpr (kRepacked) {
        acc = fmaf(__uint_as_float(r0 << 16), xa.x, acc);
        acc = fmaf(__uint_as_float(r0 & 0xFFFF0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(r1 << 16), xa.z, acc);
        acc = fmaf(__uint_as_float(r1 & 0xFFFF0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(r2 << 16), xb.x, acc);
        acc = fmaf(__uint_as_float(r2 & 0xFFFF0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(r3 << 16), xb.z, acc);
        acc = fmaf(__uint_as_float(r3 & 0xFFFF0000u), xb.w, acc);
    } else {
        acc = fmaf(__uint_as_float(r0 << 16), xa.x, acc);
        acc = fmaf(__uint_as_float(r1 << 16), xa.y, acc);
        acc = fmaf(__uint_as_float(r2 << 16), xa.z, acc);
        acc = fmaf(__uint_as_float(r3 << 16), xa.w, acc);
        acc = fmaf(__uint_as_float(r0 & 0xFFFF0000u), xb.x, acc);
        acc = fmaf(__uint_as_float(r1 & 0xFFFF0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(r2 & 0xFFFF0000u), xb.z, acc);
        acc = fmaf(__uint_as_float(r3 & 0xFFFF0000u), xb.w, acc);
    }
    return acc;
}

// Strict FP32 dot product of 8 packed INT4 weights across 2 rows with 8 BF16 inputs in one uint4.
// Reuses the decoded BF16->FP32 inputs across both rows and uses zero prmt.b32 instructions.
template <bool kRepacked>
__device__ __forceinline__ void dev_dot8_int4_bf16u4_2rows_f32(
    uint32_t w0, uint32_t w1, uint4 x_u4, float& acc0, float& acc1) noexcept {
    constexpr uint32_t kMask = 0x000F000Fu;
    constexpr uint32_t kBase = 0x43004300u;
    constexpr uint32_t kBias = 0x43084308u;
    if constexpr (kRepacked) {
        {
            const uint32_t b0 = dev_sub_bf16x2(dev_lop3_and_or(w0, kMask, kBase), kBias);
            const uint32_t b1 = dev_sub_bf16x2(dev_lop3_and_or(w1, kMask, kBase), kBias);
            const float2 xf = __bfloat1622float2(dev_u32_to_bf162(x_u4.x));
            acc0 = fmaf(__uint_as_float(b0 << 16), xf.x, acc0);
            acc1 = fmaf(__uint_as_float(b1 << 16), xf.x, acc1);
            acc0 = fmaf(__uint_as_float(b0 & 0xFFFF0000u), xf.y, acc0);
            acc1 = fmaf(__uint_as_float(b1 & 0xFFFF0000u), xf.y, acc1);
        }
        {
            const uint32_t b0 = dev_sub_bf16x2(dev_lop3_and_or(w0 >> 4, kMask, kBase), kBias);
            const uint32_t b1 = dev_sub_bf16x2(dev_lop3_and_or(w1 >> 4, kMask, kBase), kBias);
            const float2 xf = __bfloat1622float2(dev_u32_to_bf162(x_u4.y));
            acc0 = fmaf(__uint_as_float(b0 << 16), xf.x, acc0);
            acc1 = fmaf(__uint_as_float(b1 << 16), xf.x, acc1);
            acc0 = fmaf(__uint_as_float(b0 & 0xFFFF0000u), xf.y, acc0);
            acc1 = fmaf(__uint_as_float(b1 & 0xFFFF0000u), xf.y, acc1);
        }
        {
            const uint32_t b0 = dev_sub_bf16x2(dev_lop3_and_or(w0 >> 8, kMask, kBase), kBias);
            const uint32_t b1 = dev_sub_bf16x2(dev_lop3_and_or(w1 >> 8, kMask, kBase), kBias);
            const float2 xf = __bfloat1622float2(dev_u32_to_bf162(x_u4.z));
            acc0 = fmaf(__uint_as_float(b0 << 16), xf.x, acc0);
            acc1 = fmaf(__uint_as_float(b1 << 16), xf.x, acc1);
            acc0 = fmaf(__uint_as_float(b0 & 0xFFFF0000u), xf.y, acc0);
            acc1 = fmaf(__uint_as_float(b1 & 0xFFFF0000u), xf.y, acc1);
        }
        {
            const uint32_t b0 = dev_sub_bf16x2(dev_lop3_and_or(w0 >> 12, kMask, kBase), kBias);
            const uint32_t b1 = dev_sub_bf16x2(dev_lop3_and_or(w1 >> 12, kMask, kBase), kBias);
            const float2 xf = __bfloat1622float2(dev_u32_to_bf162(x_u4.w));
            acc0 = fmaf(__uint_as_float(b0 << 16), xf.x, acc0);
            acc1 = fmaf(__uint_as_float(b1 << 16), xf.x, acc1);
            acc0 = fmaf(__uint_as_float(b0 & 0xFFFF0000u), xf.y, acc0);
            acc1 = fmaf(__uint_as_float(b1 & 0xFFFF0000u), xf.y, acc1);
        }
    } else {
        const float2 x01 = __bfloat1622float2(dev_u32_to_bf162(x_u4.x));
        const float2 x45 = __bfloat1622float2(dev_u32_to_bf162(x_u4.z));
        {
            const uint32_t q04_0 = dev_sub_bf16x2(dev_lop3_and_or(w0, kMask, kBase), kBias);
            const uint32_t q04_1 = dev_sub_bf16x2(dev_lop3_and_or(w1, kMask, kBase), kBias);
            acc0 = fmaf(__uint_as_float(q04_0 << 16), x01.x, acc0);
            acc1 = fmaf(__uint_as_float(q04_1 << 16), x01.x, acc1);
            acc0 = fmaf(__uint_as_float(q04_0 & 0xFFFF0000u), x45.x, acc0);
            acc1 = fmaf(__uint_as_float(q04_1 & 0xFFFF0000u), x45.x, acc1);
        }
        {
            const uint32_t q15_0 = dev_sub_bf16x2(dev_lop3_and_or(w0 >> 4, kMask, kBase), kBias);
            const uint32_t q15_1 = dev_sub_bf16x2(dev_lop3_and_or(w1 >> 4, kMask, kBase), kBias);
            acc0 = fmaf(__uint_as_float(q15_0 << 16), x01.y, acc0);
            acc1 = fmaf(__uint_as_float(q15_1 << 16), x01.y, acc1);
            acc0 = fmaf(__uint_as_float(q15_0 & 0xFFFF0000u), x45.y, acc0);
            acc1 = fmaf(__uint_as_float(q15_1 & 0xFFFF0000u), x45.y, acc1);
        }
        const float2 x23 = __bfloat1622float2(dev_u32_to_bf162(x_u4.y));
        const float2 x67 = __bfloat1622float2(dev_u32_to_bf162(x_u4.w));
        {
            const uint32_t q26_0 = dev_sub_bf16x2(dev_lop3_and_or(w0 >> 8, kMask, kBase), kBias);
            const uint32_t q26_1 = dev_sub_bf16x2(dev_lop3_and_or(w1 >> 8, kMask, kBase), kBias);
            acc0 = fmaf(__uint_as_float(q26_0 << 16), x23.x, acc0);
            acc1 = fmaf(__uint_as_float(q26_1 << 16), x23.x, acc1);
            acc0 = fmaf(__uint_as_float(q26_0 & 0xFFFF0000u), x67.x, acc0);
            acc1 = fmaf(__uint_as_float(q26_1 & 0xFFFF0000u), x67.x, acc1);
        }
        {
            const uint32_t q37_0 = dev_sub_bf16x2(dev_lop3_and_or(w0 >> 12, kMask, kBase), kBias);
            const uint32_t q37_1 = dev_sub_bf16x2(dev_lop3_and_or(w1 >> 12, kMask, kBase), kBias);
            acc0 = fmaf(__uint_as_float(q37_0 << 16), x23.y, acc0);
            acc1 = fmaf(__uint_as_float(q37_1 << 16), x23.y, acc1);
            acc0 = fmaf(__uint_as_float(q37_0 & 0xFFFF0000u), x67.y, acc0);
            acc1 = fmaf(__uint_as_float(q37_1 & 0xFFFF0000u), x67.y, acc1);
        }
    }
}

// Coherent L1::evict_last 128-bit global load for hot activation chunks (16B aligned).
__device__ __forceinline__ uint4 ld_el_u4(const void* __restrict__ ptr) noexcept {
    uint4 v;
    asm volatile("ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Strict FP32 dot product of 64 INT4 weights (two uint4 = 256-bit v8 load) across 2 rows
// against 64 L1-cached BF16 inputs (8 x 128-bit ld_el_u4, bounded live register window).
template <bool kRepacked>
__device__ __forceinline__ void dev_dot64_int4_v8_2rows_f32(
    uint4 wa0, uint4 wb0, uint4 wa1, uint4 wb1,
    const __nv_bfloat16* __restrict__ x_ptr64,
    float& part0, float& part1) noexcept {
    const uint4* xp = reinterpret_cast<const uint4*>(x_ptr64);
    dev_dot8_int4_bf16u4_2rows_f32<kRepacked>(wa0.x, wa1.x, ld_el_u4(xp + 0), part0, part1);
    asm volatile("" : "+f"(part0), "+f"(part1));
    dev_dot8_int4_bf16u4_2rows_f32<kRepacked>(wa0.y, wa1.y, ld_el_u4(xp + 1), part0, part1);
    asm volatile("" : "+f"(part0), "+f"(part1));
    dev_dot8_int4_bf16u4_2rows_f32<kRepacked>(wa0.z, wa1.z, ld_el_u4(xp + 2), part0, part1);
    asm volatile("" : "+f"(part0), "+f"(part1));
    dev_dot8_int4_bf16u4_2rows_f32<kRepacked>(wa0.w, wa1.w, ld_el_u4(xp + 3), part0, part1);
    asm volatile("" : "+f"(part0), "+f"(part1));
    dev_dot8_int4_bf16u4_2rows_f32<kRepacked>(wb0.x, wb1.x, ld_el_u4(xp + 4), part0, part1);
    asm volatile("" : "+f"(part0), "+f"(part1));
    dev_dot8_int4_bf16u4_2rows_f32<kRepacked>(wb0.y, wb1.y, ld_el_u4(xp + 5), part0, part1);
    asm volatile("" : "+f"(part0), "+f"(part1));
    dev_dot8_int4_bf16u4_2rows_f32<kRepacked>(wb0.z, wb1.z, ld_el_u4(xp + 6), part0, part1);
    asm volatile("" : "+f"(part0), "+f"(part1));
    dev_dot8_int4_bf16u4_2rows_f32<kRepacked>(wb0.w, wb1.w, ld_el_u4(xp + 7), part0, part1);
}

// Strict FP32 dot product of 16 BF16 elements (one 256-bit v8 pair).
__device__ __forceinline__ float dev_dot16_bf16_v8_f32(
    uint4 wa, uint4 wb, uint4 xa, uint4 xb, float acc) noexcept {
    auto pair_fma = [&](uint32_t wr, uint32_t xr) {
        const float2 wf = __bfloat1622float2(dev_u32_to_bf162(wr));
        const float2 xf = __bfloat1622float2(dev_u32_to_bf162(xr));
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
    };
    pair_fma(wa.x, xa.x);
    pair_fma(wa.y, xa.y);
    pair_fma(wa.z, xa.z);
    pair_fma(wa.w, xa.w);
    pair_fma(wb.x, xb.x);
    pair_fma(wb.y, xb.y);
    pair_fma(wb.z, xb.z);
    pair_fma(wb.w, xb.w);
    return acc;
}

template <bool kRepacked>
__device__ __forceinline__ float dev_load_scale_f32(
    const __nv_bfloat16* __restrict__ scale_base,
    int64_t expert_id,
    int rows,
    int row,
    int num_groups,
    int g) noexcept {
    if constexpr (kRepacked) {
        const int64_t tile_r =
            expert_id * static_cast<int64_t>(rows >> 4) + static_cast<int64_t>(row >> 4);
        const int64_t off =
            (tile_r * static_cast<int64_t>(num_groups) + static_cast<int64_t>(g)) * 16 +
            static_cast<int64_t>(row & 15);
        return __bfloat162float(__ldg(scale_base + off));
    } else {
        const int64_t r = expert_id * static_cast<int64_t>(rows) + static_cast<int64_t>(row);
        return __bfloat162float(__ldg(scale_base + r * static_cast<int64_t>(num_groups) + g));
    }
}

// Loads scales for adjacent even/odd rows (row0, row0 + 1).
// When kRepacked is true, both rows are contiguous in the 16-row scale tile -> single 32-bit load.
template <bool kRepacked>
__device__ __forceinline__ float2 dev_load_scale_pair_f32(
    const __nv_bfloat16* __restrict__ scale_base,
    int64_t expert_id,
    int rows,
    int row0,
    int num_groups,
    int g) noexcept {
    if constexpr (kRepacked) {
        const int64_t tile_r =
            expert_id * static_cast<int64_t>(rows >> 4) + static_cast<int64_t>(row0 >> 4);
        const int64_t off =
            (tile_r * static_cast<int64_t>(num_groups) + static_cast<int64_t>(g)) * 16 +
            static_cast<int64_t>(row0 & 15);
        const __nv_bfloat162 s2 = __ldg(reinterpret_cast<const __nv_bfloat162*>(scale_base + off));
        return __bfloat1622float2(s2);
    } else {
        const int64_t r0 = expert_id * static_cast<int64_t>(rows) + static_cast<int64_t>(row0);
        const float s0 = __bfloat162float(__ldg(scale_base + r0 * static_cast<int64_t>(num_groups) + g));
        const float s1 =
            __bfloat162float(__ldg(scale_base + (r0 + 1) * static_cast<int64_t>(num_groups) + g));
        return make_float2(s0, s1);
    }
}

// Hoisted scale base pointer for one row within an expert; advance by dev_scale_step<kRepacked>().
template <bool kRepacked>
__device__ __forceinline__ const __nv_bfloat16* dev_scale_row_ptr(
    const __nv_bfloat16* __restrict__ scale_base,
    int64_t expert_id,
    int rows,
    int row,
    int num_groups) noexcept {
    if constexpr (kRepacked) {
        const int64_t tile_r =
            expert_id * static_cast<int64_t>(rows >> 4) + static_cast<int64_t>(row >> 4);
        return scale_base +
               tile_r * static_cast<int64_t>(num_groups) * 16 +
               static_cast<int64_t>(row & 15);
    } else {
        const int64_t r = expert_id * static_cast<int64_t>(rows) + static_cast<int64_t>(row);
        return scale_base + r * static_cast<int64_t>(num_groups);
    }
}

template <bool kRepacked>
__device__ __forceinline__ constexpr int dev_scale_step() noexcept {
    return kRepacked ? 16 : 1;
}

// Maps any non-NaN IEEE-754 float to a strictly order-preserving uint32 >= 0x007FFFFFu
// (0u is reserved as the masked-out sentinel; -0.0f is canonicalized to +0.0f).
__device__ __forceinline__ uint32_t dev_f32_to_ordered_u32(float v) noexcept {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) {
        u = 0u;
    }
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Single-instruction hardware warp-wide unsigned 32-bit maximum on SM80+/SM120.
__device__ __forceinline__ uint32_t dev_redux_max_u32(uint32_t val) noexcept {
    uint32_t out;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(val));
    return out;
}

// Four consecutive BF16 Tensor Core MMAs (strict FP32 accumulation) over 64 K elements.
__device__ __forceinline__ void mma4_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0a, uint4 x0b, uint4 x1a, uint4 x1b,
    uint4 wa, uint4 wb) noexcept {
    q4::engine::mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.x, x1a.x, x0a.y, x1a.y, wa.x, wa.y);
    q4::engine::mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.z, x1a.z, x0a.w, x1a.w, wa.z, wa.w);
    q4::engine::mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.x, x1b.x, x0b.y, x1b.y, wb.x, wb.y);
    q4::engine::mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.z, x1b.z, x0b.w, x1b.w, wb.z, wb.w);
}

// ============================================================================
// 0. GPU In-Place INT4 Nibble-Interleave & Scale Tile-Transpose Kernels
// ============================================================================
__global__ void __launch_bounds__(256) hy41_moe_repack_int4_nibbles_kernel(
    uint32_t* __restrict__ packed_words,
    uint32_t num_vec4,
    uint32_t tail_words) {
    uint4* vec_ptr = reinterpret_cast<uint4*>(packed_words);
    const uint32_t stride = gridDim.x * blockDim.x;
    #pragma unroll 1
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_vec4; idx += stride) {
        uint4 v = vec_ptr[idx];
        v.x = dev_repack_int4_word_interleaved(v.x);
        v.y = dev_repack_int4_word_interleaved(v.y);
        v.z = dev_repack_int4_word_interleaved(v.z);
        v.w = dev_repack_int4_word_interleaved(v.w);
        vec_ptr[idx] = v;
    }
    if (blockIdx.x == 0 && threadIdx.x < tail_words) {
        const size_t pos = (static_cast<size_t>(num_vec4) << 2) + static_cast<size_t>(threadIdx.x);
        packed_words[pos] = dev_repack_int4_word_interleaved(packed_words[pos]);
    }
}

__global__ void __launch_bounds__(256) hy41_moe_repack_int4_scales_tile16_kernel(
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

// ============================================================================
// 1. Full-GPU High-Occupancy Router (512 experts, Top-16, zero extra workspace)
//    Stage 1a (M = 1..16):  512 CTAs x 192 threads (6 warps), 256-bit streaming
//                           BF16 GEMV writing [M, 512] FP32 logits to static BSS.
//    Stage 1b (M = 17..192): (64, ceil(M/16)) CTAs x 128 threads, 4 K-warps
//                           BF16 mma.sync.m16n8k16 (strict FP32 accum).
//    Stage 1c (M >= 193):   (16, ceil(M/64)) CTAs x 128 threads, 2-stage cp.async
//                           + ldmatrix.x4 BF16 mma.sync.m16n8k16 (BM=64,BN=32,BK=64).
//    Stage 2  (PDL-chained): Warp-parallel Top-16 over 512 FP32 logits + bias +
//                           sigmoid with exact smaller-index tie-breaking.
// ============================================================================
template <int kMTile>
__global__ void __launch_bounds__(192, 4) hy41_moe_router_gemv_512_v8_kernel(
    const __nv_bfloat16* __restrict__ hidden_bf16,
    const __nv_bfloat16* __restrict__ gate_weight_bf16,
    int num_tokens,
    int hidden_size) {
    const int expert_id = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..5
    const int lane = tid & 31;
    const int k_v8 = hidden_size >> 4; // 16 BF16 per 256-bit v8 load (192 for H=3072)

    const uint4* w_row = reinterpret_cast<const uint4*>(
        gate_weight_bf16 + static_cast<int64_t>(expert_id) * static_cast<int64_t>(hidden_size));
    const uint4* x_base = reinterpret_cast<const uint4*>(hidden_bf16);
    const int64_t x_u4_stride = static_cast<int64_t>(hidden_size >> 3);

    __shared__ float s_red[kMTile][6];

    q4::engine::pdl_wait_primary();

    if constexpr (kMTile == 1) {
        float acc = 0.0f;
        for (int v = tid; v < k_v8; v += 192) {
            uint4 wa, wb, xa, xb;
            ld_na_ef_v8(w_row + (v << 1), wa, wb);
            q4::engine::ld_el_v8(x_base + (v << 1), xa, xb);
            acc = dev_dot16_bf16_v8_f32(wa, wb, xa, xb, acc);
        }
        acc = q4::engine::warp_reduce_sum_f32(acc);
        if (lane == 0) {
            s_red[0][warp_id] = acc;
        }
        __syncthreads();
        if (tid == 0) {
            float sum = s_red[0][0];
            #pragma unroll
            for (int w = 1; w < 6; ++w) {
                sum += s_red[0][w];
            }
            g_hy41_router_logits_bss[expert_id] = sum;
        }
        q4::engine::pdl_trigger_launch();
    } else {
        float acc[kMTile];
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            acc[m] = 0.0f;
        }
        for (int v = tid; v < k_v8; v += 192) {
            uint4 wa, wb;
            ld_na_ef_v8(w_row + (v << 1), wa, wb);
            #pragma unroll
            for (int m = 0; m < kMTile; ++m) {
                if (m < num_tokens) {
                    uint4 xa, xb;
                    q4::engine::ld_el_v8(
                        x_base + static_cast<int64_t>(m) * x_u4_stride + (v << 1), xa, xb);
                    acc[m] = dev_dot16_bf16_v8_f32(wa, wb, xa, xb, acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            if (m < num_tokens) {
                const float wsum = q4::engine::warp_reduce_sum_f32(acc[m]);
                if (lane == 0) {
                    s_red[m][warp_id] = wsum;
                }
            }
        }
        __syncthreads();
        if (tid < num_tokens) {
            float sum = s_red[tid][0];
            #pragma unroll
            for (int w = 1; w < 6; ++w) {
                sum += s_red[tid][w];
            }
            g_hy41_router_logits_bss[static_cast<int64_t>(tid) * kHy41RouterMaxExperts + expert_id] =
                sum;
        }
        q4::engine::pdl_trigger_launch();
    }
}

// Medium-M router GEMM (M = 17..192): BM=16, BN=8, 4 K-warps per CTA -> 128..768 CTAs.
__global__ void __launch_bounds__(128, 4) hy41_moe_router_gemm_smallm_tc_kernel(
    const __nv_bfloat16* __restrict__ hidden_bf16,
    const __nv_bfloat16* __restrict__ gate_weight_bf16,
    int num_tokens,
    int hidden_size) {
    constexpr int kWarpsK = 4;
    __shared__ float s_red[kWarpsK][16][9];

    const int e_base = static_cast<int>(blockIdx.x) * 8;
    const int m_base = static_cast<int>(blockIdx.y) * 16;
    const int m_rem = min(16, num_tokens - m_base);
    if (m_rem <= 0) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int kw = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const int k_vec = hidden_size >> 3;

    const uint4* xb = reinterpret_cast<const uint4*>(hidden_bf16) +
                      static_cast<int64_t>(m_base) * static_cast<int64_t>(k_vec);
    const uint4* wb = reinterpret_cast<const uint4*>(gate_weight_bf16) +
                      static_cast<int64_t>(e_base + g) * static_cast<int64_t>(k_vec);

    const bool vm0 = (g < m_rem);
    const bool vm1 = (g + 8 < m_rem);
    const uint4* x0_row = vm0 ? (xb + static_cast<int64_t>(g) * k_vec) : xb;
    const uint4* x1_row = vm1 ? (xb + static_cast<int64_t>(g + 8) * k_vec) : xb;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    constexpr int kVecStride = kWarpsK * 8; // 32 uint4 = 256 BF16 per step
    q4::engine::pdl_wait_primary();
    #pragma unroll 1
    for (int kv = kw * 8 + t * 2; kv < k_vec; kv += kVecStride) {
        uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
        uint4 x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
        uint4 wa, wb_v;
        ld_nc_l1ef_v8(wb + kv, wa, wb_v);
        if (vm0) ld_ca_v8(x0_row + kv, x0a, x0b);
        if (vm1) ld_ca_v8(x1_row + kv, x1a, x1b);
        mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa, wb_v);
    }

    s_red[kw][g][2 * t] = c0;
    s_red[kw][g][2 * t + 1] = c1;
    s_red[kw][g + 8][2 * t] = c2;
    s_red[kw][g + 8][2 * t + 1] = c3;
    __syncthreads();

    const int rm = tid >> 3; // 0..15
    const int rn = tid & 7;  // 0..7
    if (rm < m_rem) {
        const float sum =
            s_red[0][rm][rn] + s_red[1][rm][rn] + s_red[2][rm][rn] + s_red[3][rm][rn];
        g_hy41_router_logits_bss[static_cast<int64_t>(m_base + rm) * kHy41RouterMaxExperts +
                                 e_base + rn] = sum;
    }
    q4::engine::pdl_trigger_launch();
}

// Prefill router GEMM (M >= 193): BM=64, BN=32, BK=64, 4 warps (2x2 of 32x16),
// 2-stage cp.async double-buffered XOR-swizzled SMEM + ldmatrix.x4 + strict FP32 MMA.
__global__ void __launch_bounds__(128, 3) hy41_moe_router_gemm_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ hidden_bf16,
    const __nv_bfloat16* __restrict__ gate_weight_bf16,
    int num_tokens,
    int hidden_size) {
    __shared__ __align__(16) uint4 s_a[2][512]; // 2 x [64, 64] BF16
    __shared__ __align__(16) uint4 s_b[2][256]; // 2 x [32, 64] BF16

    const int n_base = static_cast<int>(blockIdx.x) * 32;
    const int m_base = static_cast<int>(blockIdx.y) * 64;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1; // 0 or 1
    const int warp_n = warp_id & 1;  // 0 or 1
    const int g = lane >> 2;
    const int t = lane & 3;
    const int num_k_tiles = hidden_size >> 6; // BK = 64

    auto issue_stage = [&](int stage, int kt) {
        const int k_base = kt << 6;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = tid + s * 128;
            const int row = idx >> 3;
            const int chunk = idx & 7;
            const int gm = m_base + row;
            const bool valid = (gm < num_tokens);
            const __nv_bfloat16* src =
                hidden_bf16 +
                static_cast<int64_t>(valid ? gm : 0) * static_cast<int64_t>(hidden_size) +
                k_base + (chunk << 3);
            dev_cp_async16_z(&s_a[stage][dev_index_swz64(row, chunk)], src, valid);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 128;
            const int row = idx >> 3;
            const int chunk = idx & 7;
            const __nv_bfloat16* src =
                gate_weight_bf16 +
                static_cast<int64_t>(n_base + row) * static_cast<int64_t>(hidden_size) +
                k_base + (chunk << 3);
            dev_cp_async16_z(&s_b[stage][dev_index_swz64(row, chunk)], src, true);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float c00_0 = 0.0f, c00_1 = 0.0f, c00_2 = 0.0f, c00_3 = 0.0f;
    float c01_0 = 0.0f, c01_1 = 0.0f, c01_2 = 0.0f, c01_3 = 0.0f;
    float c10_0 = 0.0f, c10_1 = 0.0f, c10_2 = 0.0f, c10_3 = 0.0f;
    float c11_0 = 0.0f, c11_1 = 0.0f, c11_2 = 0.0f, c11_3 = 0.0f;

    q4::engine::pdl_wait_primary();

    issue_stage(0, 0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const int mat_id = lane >> 3;
    const int sub_r = lane & 7;
    const int b_row = warp_n * 16 + ((mat_id >> 1) << 3) + sub_r;
    const int b_chunk_off = mat_id & 1;
    const int a_row0 = warp_m * 32 + ((mat_id & 1) << 3) + sub_r;
    const int a_row1 = a_row0 + 16;
    const int a_chunk_off = mat_id >> 1;

    #pragma unroll 1
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < num_k_tiles) {
            issue_stage(nxt, kt + 1);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c_base = ks << 1;
            uint32_t b0_0, b1_0, b0_1, b1_1;
            q4::engine::ldmatrix_x4_b16(
                b0_0, b1_0, b0_1, b1_1, &s_b[cur][dev_index_swz64(b_row, c_base + b_chunk_off)]);

            uint32_t a0, a1, a2, a3;
            q4::engine::ldmatrix_x4_b16(
                a0, a1, a2, a3, &s_a[cur][dev_index_swz64(a_row0, c_base + a_chunk_off)]);
            q4::engine::mma_m16n8k16_bf16_f32(c00_0, c00_1, c00_2, c00_3, a0, a1, a2, a3, b0_0, b1_0);
            q4::engine::mma_m16n8k16_bf16_f32(c01_0, c01_1, c01_2, c01_3, a0, a1, a2, a3, b0_1, b1_1);

            q4::engine::ldmatrix_x4_b16(
                a0, a1, a2, a3, &s_a[cur][dev_index_swz64(a_row1, c_base + a_chunk_off)]);
            q4::engine::mma_m16n8k16_bf16_f32(c10_0, c10_1, c10_2, c10_3, a0, a1, a2, a3, b0_0, b1_0);
            q4::engine::mma_m16n8k16_bf16_f32(c11_0, c11_1, c11_2, c11_3, a0, a1, a2, a3, b0_1, b1_1);
        }

        if (kt + 1 < num_k_tiles) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }

    const int n0 = n_base + warp_n * 16 + 2 * t;
    const int n1 = n0 + 8;
    const int m00 = m_base + warp_m * 32 + g;
    const int m01 = m00 + 8;
    const int m10 = m00 + 16;
    const int m11 = m00 + 24;

    if (m00 < num_tokens) {
        float* row_dst = g_hy41_router_logits_bss + static_cast<int64_t>(m00) * kHy41RouterMaxExperts;
        *reinterpret_cast<float2*>(row_dst + n0) = make_float2(c00_0, c00_1);
        *reinterpret_cast<float2*>(row_dst + n1) = make_float2(c01_0, c01_1);
    }
    if (m01 < num_tokens) {
        float* row_dst = g_hy41_router_logits_bss + static_cast<int64_t>(m01) * kHy41RouterMaxExperts;
        *reinterpret_cast<float2*>(row_dst + n0) = make_float2(c00_2, c00_3);
        *reinterpret_cast<float2*>(row_dst + n1) = make_float2(c01_2, c01_3);
    }
    if (m10 < num_tokens) {
        float* row_dst = g_hy41_router_logits_bss + static_cast<int64_t>(m10) * kHy41RouterMaxExperts;
        *reinterpret_cast<float2*>(row_dst + n0) = make_float2(c10_0, c10_1);
        *reinterpret_cast<float2*>(row_dst + n1) = make_float2(c11_0, c11_1);
    }
    if (m11 < num_tokens) {
        float* row_dst = g_hy41_router_logits_bss + static_cast<int64_t>(m11) * kHy41RouterMaxExperts;
        *reinterpret_cast<float2*>(row_dst + n0) = make_float2(c10_2, c10_3);
        *reinterpret_cast<float2*>(row_dst + n1) = make_float2(c11_2, c11_3);
    }
    q4::engine::pdl_trigger_launch();
}

// Stage 2 PDL-chained 8-warp (256-thread) parallel Top-16 selection over 512 FP32 router logits.
// Each thread owns 2 experts (2*tid, 2*tid+1); hardware redux.sync.max.u32 + ballot/ffs finds the
// exact global maximum with smaller-index tie-breaking in 16 single-barrier rounds.
__global__ void __launch_bounds__(256, 6) hy41_moe_router_topk_512_kernel(
    const float* __restrict__ expert_bias_f32,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int num_tokens,
    float routed_scaling_factor) {
    constexpr int kTopK = 16;
    __shared__ __align__(16) float s_prob[kHy41RouterMaxExperts];
    __shared__ uint32_t s_w_ord[2][8];
    __shared__ int32_t s_w_idx[2][8];

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    // Prefetch per-expert bias before waiting on Stage 1 logits.
    float2 bias = make_float2(0.0f, 0.0f);
    if (expert_bias_f32 != nullptr) {
        bias = __ldg(reinterpret_cast<const float2*>(expert_bias_f32) + tid);
    }

    q4::engine::pdl_wait_primary();

    if (tok >= num_tokens) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const float2* lp = reinterpret_cast<const float2*>(
        g_hy41_router_logits_bss + static_cast<int64_t>(tok) * kHy41RouterMaxExperts);
    const float2 lg = ld_global_ca_f2(lp + tid);

    const float p0 = dev_sigmoid_f32(lg.x);
    const float p1 = dev_sigmoid_f32(lg.y);
    reinterpret_cast<float2*>(s_prob)[tid] = make_float2(p0, p1);

    uint32_t ord0 = dev_f32_to_ordered_u32(p0 + bias.x);
    uint32_t ord1 = dev_f32_to_ordered_u32(p1 + bias.y);
    const int e0 = tid << 1;
    const int e1 = e0 + 1;
    int my_selected_idx = 0;

    #pragma unroll
    for (int s = 0; s < kTopK; ++s) {
        const bool take0 = (ord0 >= ord1);
        const uint32_t local_ord = take0 ? ord0 : ord1;
        const int local_idx = take0 ? e0 : e1;

        const uint32_t w_max = dev_redux_max_u32(local_ord);
        const uint32_t w_eq = __ballot_sync(0xFFFFFFFFu, local_ord == w_max);
        const int w_lane = __ffs(static_cast<int>(w_eq)) - 1;
        const int w_idx = __shfl_sync(0xFFFFFFFFu, local_idx, w_lane);

        const int buf = s & 1;
        if (lane == 0) {
            s_w_ord[buf][warp_id] = w_max;
            s_w_idx[buf][warp_id] = w_idx;
        }
        __syncthreads();

        const uint32_t cand_ord = (lane < 8) ? s_w_ord[buf][lane] : 0u;
        const int cand_idx = (lane < 8) ? s_w_idx[buf][lane] : -1;
        const uint32_t g_max = dev_redux_max_u32(cand_ord);
        const uint32_t g_eq = __ballot_sync(0xFFFFFFFFu, (lane < 8) && (cand_ord == g_max));
        const int g_warp = __ffs(static_cast<int>(g_eq)) - 1;
        const int g_idx = __shfl_sync(0xFFFFFFFFu, cand_idx, g_warp);

        if (e0 == g_idx) {
            ord0 = 0u;
        }
        if (e1 == g_idx) {
            ord1 = 0u;
        }
        if (tid == s) {
            my_selected_idx = g_idx;
        }
    }

    if (tid < kTopK) {
        const float p = s_prob[my_selected_idx];
        float sum = p;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xFFFFu, sum, off);
        }
        const float inv_denom = dev_fast_rcp_f32(sum + 1.0e-20f);
        const int64_t out_off = static_cast<int64_t>(tok) * kTopK + tid;
        topk_indices[out_off] = static_cast<int32_t>(my_selected_idx);
        topk_weights[out_off] = (p * inv_denom) * routed_scaling_factor;
    }
    q4::engine::pdl_trigger_launch();
}

// ----------------------------------------------------------------------------
// General fallback Router kernel (arbitrary hidden_size, E <= 512, top_k <= E,
// BF16 or FP32 gate weights; zero stack / zero local memory)
// ----------------------------------------------------------------------------
template <typename WeightT>
__device__ __forceinline__ float dev_router_row_dot(
    const float* __restrict__ smem_hidden,
    const __nv_bfloat16* __restrict__ global_hidden,
    const WeightT* __restrict__ weight_row,
    int hidden_size,
    int lane,
    bool use_smem);

template <>
__device__ __forceinline__ float dev_router_row_dot<__nv_bfloat16>(
    const float* __restrict__ smem_hidden,
    const __nv_bfloat16* __restrict__ global_hidden,
    const __nv_bfloat16* __restrict__ weight_row,
    int hidden_size,
    int lane,
    bool use_smem) {
    float acc = 0.0f;
    const bool vec8_ok =
        use_smem && ((hidden_size & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(weight_row) & 15u) == 0u);
    if (vec8_ok) {
        const uint4* w_vec = reinterpret_cast<const uint4*>(weight_row);
        const int num_vec = hidden_size >> 3;
        for (int v = lane; v < num_vec; v += 32) {
            const uint4 raw = ld_cs_u4(w_vec + v);
            const int d_base = v << 3;
            const float4 h0 = *reinterpret_cast<const float4*>(smem_hidden + d_base);
            const float4 h1 = *reinterpret_cast<const float4*>(smem_hidden + d_base + 4);
            const float2 w0 = __bfloat1622float2(dev_u32_to_bf162(raw.x));
            const float2 w1 = __bfloat1622float2(dev_u32_to_bf162(raw.y));
            const float2 w2 = __bfloat1622float2(dev_u32_to_bf162(raw.z));
            const float2 w3 = __bfloat1622float2(dev_u32_to_bf162(raw.w));
            acc = fmaf(h0.x, w0.x, acc);
            acc = fmaf(h0.y, w0.y, acc);
            acc = fmaf(h0.z, w1.x, acc);
            acc = fmaf(h0.w, w1.y, acc);
            acc = fmaf(h1.x, w2.x, acc);
            acc = fmaf(h1.y, w2.y, acc);
            acc = fmaf(h1.z, w3.x, acc);
            acc = fmaf(h1.w, w3.y, acc);
        }
    } else if (use_smem) {
        for (int d = lane; d < hidden_size; d += 32) {
            acc = fmaf(smem_hidden[d], __bfloat162float(weight_row[d]), acc);
        }
    } else {
        for (int d = lane; d < hidden_size; d += 32) {
            acc = fmaf(__bfloat162float(global_hidden[d]), __bfloat162float(weight_row[d]), acc);
        }
    }
    return q4::engine::warp_reduce_sum_f32(acc);
}

template <>
__device__ __forceinline__ float dev_router_row_dot<float>(
    const float* __restrict__ smem_hidden,
    const __nv_bfloat16* __restrict__ global_hidden,
    const float* __restrict__ weight_row,
    int hidden_size,
    int lane,
    bool use_smem) {
    float acc = 0.0f;
    const bool vec4_ok =
        use_smem && ((hidden_size & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(weight_row) & 15u) == 0u);
    if (vec4_ok) {
        const float4* w_vec = reinterpret_cast<const float4*>(weight_row);
        const int num_vec = hidden_size >> 2;
        for (int v = lane; v < num_vec; v += 32) {
            const float4 w = w_vec[v];
            const float4 h = *reinterpret_cast<const float4*>(smem_hidden + (v << 2));
            acc = fmaf(h.x, w.x, acc);
            acc = fmaf(h.y, w.y, acc);
            acc = fmaf(h.z, w.z, acc);
            acc = fmaf(h.w, w.w, acc);
        }
    } else if (use_smem) {
        for (int d = lane; d < hidden_size; d += 32) {
            acc = fmaf(smem_hidden[d], weight_row[d], acc);
        }
    } else {
        for (int d = lane; d < hidden_size; d += 32) {
            acc = fmaf(__bfloat162float(global_hidden[d]), weight_row[d], acc);
        }
    }
    return q4::engine::warp_reduce_sum_f32(acc);
}

template <typename WeightT>
__global__ void __launch_bounds__(256) hy41_moe_router_fallback_kernel(
    const __nv_bfloat16* __restrict__ hidden_bf16,
    const WeightT* __restrict__ gate_weight,
    const float* __restrict__ expert_bias_f32,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int hidden_size,
    int num_experts,
    int top_k,
    float routed_scaling_factor,
    bool use_smem_hidden) {
    extern __shared__ float smem_hidden[];
    __shared__ float smem_prob[kHy41RouterMaxExperts];
    __shared__ float smem_choice[kHy41RouterMaxExperts];
    __shared__ uint32_t smem_used[kHy41RouterMaxExperts / 32];
    __shared__ float smem_warp_val[8];
    __shared__ int32_t smem_warp_idx[8];
    __shared__ float smem_prob_sum;

    const int token_idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* hidden_row =
        hidden_bf16 + static_cast<int64_t>(token_idx) * static_cast<int64_t>(hidden_size);

    if (use_smem_hidden) {
        for (int d = tid; d < hidden_size; d += 256) {
            smem_hidden[d] = __bfloat162float(hidden_row[d]);
        }
    }
    if (tid < (kHy41RouterMaxExperts / 32)) {
        smem_used[tid] = 0u;
    }
    if (tid == 0) {
        smem_prob_sum = 0.0f;
    }
    __syncthreads();

    for (int e = warp_id; e < num_experts; e += 8) {
        const WeightT* weight_row =
            gate_weight + static_cast<int64_t>(e) * static_cast<int64_t>(hidden_size);
        const float logit = dev_router_row_dot<WeightT>(
            smem_hidden, hidden_row, weight_row, hidden_size, lane, use_smem_hidden);
        if (lane == 0) {
            const float prob = dev_sigmoid_f32(logit);
            const float bias = (expert_bias_f32 != nullptr) ? expert_bias_f32[e] : 0.0f;
            smem_prob[e] = prob;
            smem_choice[e] = prob + bias;
        }
    }
    __syncthreads();

    int32_t* tok_idx_out =
        topk_indices + static_cast<int64_t>(token_idx) * static_cast<int64_t>(top_k);
    float* tok_w_out =
        topk_weights + static_cast<int64_t>(token_idx) * static_cast<int64_t>(top_k);

    for (int s = 0; s < top_k; ++s) {
        float best_val = 0.0f;
        int best_idx = -1;

        const int e0 = tid;
        if (e0 < num_experts) {
            if (((smem_used[e0 >> 5] >> (e0 & 31)) & 1u) == 0u) {
                best_val = smem_choice[e0];
                best_idx = e0;
            }
        }
        const int e1 = tid + 256;
        if (e1 < num_experts) {
            if (((smem_used[e1 >> 5] >> (e1 & 31)) & 1u) == 0u) {
                const float v1 = smem_choice[e1];
                if (dev_is_better_choice(v1, e1, best_val, best_idx)) {
                    best_val = v1;
                    best_idx = e1;
                }
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_val = __shfl_xor_sync(0xFFFFFFFFu, best_val, offset);
            const int other_idx = __shfl_xor_sync(0xFFFFFFFFu, best_idx, offset);
            if (dev_is_better_choice(other_val, other_idx, best_val, best_idx)) {
                best_val = other_val;
                best_idx = other_idx;
            }
        }

        if (lane == 0) {
            smem_warp_val[warp_id] = best_val;
            smem_warp_idx[warp_id] = best_idx;
        }
        __syncthreads();

        if (warp_id == 0) {
            float w_val = (lane < 8) ? smem_warp_val[lane] : 0.0f;
            int w_idx = (lane < 8) ? smem_warp_idx[lane] : -1;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                const float other_val = __shfl_xor_sync(0xFFFFFFFFu, w_val, offset);
                const int other_idx = __shfl_xor_sync(0xFFFFFFFFu, w_idx, offset);
                if (dev_is_better_choice(other_val, other_idx, w_val, w_idx)) {
                    w_val = other_val;
                    w_idx = other_idx;
                }
            }
            if (lane == 0) {
                smem_used[w_idx >> 5] |= (1u << (w_idx & 31));
                tok_idx_out[s] = static_cast<int32_t>(w_idx);
                const float p = smem_prob[w_idx];
                tok_w_out[s] = p;
                smem_prob_sum += p;
            }
        }
        __syncthreads();
    }

    const float inv_denom = dev_fast_rcp_f32(smem_prob_sum + 1.0e-20f);
    for (int s = tid; s < top_k; s += 256) {
        tok_w_out[s] = (tok_w_out[s] * inv_denom) * routed_scaling_factor;
    }
}

// ============================================================================
// 2. M == 1 Decode Fast Path (Zero-SMEM, Zero-Loop 2D Grid, Low-Register
//    256-bit Streaming INT4 Loads + Hoisted Scales + L1-Cached Inputs + PDL)
//    - gate_up: 2D grid (I/16, top_k) = 1536 CTAs x 128 threads (16 quarter-warps).
//      Zero outer loop, zero integer division, zero idle remainder pass; low register
//      footprint (6-8 CTAs/SM = 24-32 warps/SM) hides GDDR7 latency cleanly.
//    - down_partial: 2D grid (H/16, top_k) = 1536 CTAs x 64 threads (8 quarter-warps,
//      2 consecutive output rows each). Prefetches Stage 0 weights & scales BEFORE
//      pdl_wait_primary(), zero duplicate loop, 12-16 CTAs/SM = 24-32 warps/SM.
//    - reduce: Deterministic ascending s=0..top_k-1 FP32 sum -> BF16 (0 atomics).
// ============================================================================

template <bool kRepacked>
__global__ void __launch_bounds__(128, 6) hy41_moe_m1_gate_up_v8_kernel(
    const __nv_bfloat16* __restrict__ routed_in_bf16,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ gate_up_packed,
    const __nv_bfloat16* __restrict__ gate_up_scale_bf16,
    __nv_bfloat16* __restrict__ act_workspace_bf16,
    int moe_hidden_size,
    int moe_intermediate_size,
    int num_experts,
    float swiglu_limit) {
    const int tid = static_cast<int>(threadIdx.x);
    const int qw = tid >> 3;   // 0..15 quarter-warps per CTA
    const int qlane = tid & 7; // 0..7 lanes per quarter-warp
    const int g_off = qlane >> 1;
    const int half64 = qlane & 1;

    const int slot = static_cast<int>(blockIdx.y);
    const int out_row = static_cast<int>(blockIdx.x) * 16 + qw;
    const int64_t out_pos =
        static_cast<int64_t>(slot) * static_cast<int64_t>(moe_intermediate_size) + out_row;

    q4::engine::pdl_wait_primary();

    const int32_t expert_id = ld_global_ca_i32(topk_indices + slot);
    if (expert_id < 0 || expert_id >= num_experts) {
        if (qlane == 0) {
            act_workspace_bf16[out_pos] = __float2bfloat16_rn(0.0f);
        }
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int num_groups = moe_hidden_size >> 7; // multiple of 4 (12 for 1536)
    const int64_t u4_stride = static_cast<int64_t>(moe_hidden_size >> 5);
    const int gu_rows = 2 * moe_intermediate_size;
    const int64_t e64 = static_cast<int64_t>(expert_id);
    const int64_t w_row_g = e64 * static_cast<int64_t>(gu_rows) + out_row;

    const uint4* packed_u4 = reinterpret_cast<const uint4*>(gate_up_packed);
    const uint4* wg_ptr = packed_u4 + w_row_g * u4_stride + g_off * 4 + half64 * 2;
    const uint4* wu_ptr =
        packed_u4 + (w_row_g + moe_intermediate_size) * u4_stride + g_off * 4 + half64 * 2;

    constexpr int kScStep = dev_scale_step<kRepacked>();
    const __nv_bfloat16* scg_ptr = dev_scale_row_ptr<kRepacked>(
        gate_up_scale_bf16, e64, gu_rows, out_row, num_groups) + g_off * kScStep;
    const __nv_bfloat16* scu_ptr = dev_scale_row_ptr<kRepacked>(
        gate_up_scale_bf16, e64, gu_rows, moe_intermediate_size + out_row, num_groups) +
        g_off * kScStep;
    const __nv_bfloat16* x_ptr = routed_in_bf16 + (g_off << 7) + (half64 << 6);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    #pragma unroll 1
    for (int g_base = 0; g_base < num_groups; g_base += 4) {
        uint4 wag, wbg, wau, wbu;
        ld_na_ef_v8(wg_ptr, wag, wbg);
        ld_na_ef_v8(wu_ptr, wau, wbu);
        const float scg = __bfloat162float(__ldg(scg_ptr));
        const float scu = __bfloat162float(__ldg(scu_ptr));

        float part_g = 0.0f;
        float part_u = 0.0f;
        dev_dot64_int4_v8_2rows_f32<kRepacked>(wag, wbg, wau, wbu, x_ptr, part_g, part_u);
        acc_g = fmaf(part_g, scg, acc_g);
        acc_u = fmaf(part_u, scu, acc_u);

        wg_ptr += 16;
        wu_ptr += 16;
        scg_ptr += 4 * kScStep;
        scu_ptr += 4 * kScStep;
        x_ptr += 512;
    }

    acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 4);
    acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 2);
    acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 1);

    acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 4);
    acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 2);
    acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 1);

    if (qlane == 0) {
        act_workspace_bf16[out_pos] =
            __float2bfloat16_rn(dev_clamped_swiglu_f32(acc_g, acc_u, swiglu_limit));
    }
    q4::engine::pdl_trigger_launch();
}

template <bool kRepacked>
__global__ void __launch_bounds__(64, 12) hy41_moe_m1_down_partial_v8_kernel(
    const __nv_bfloat16* __restrict__ act_workspace_bf16,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ down_packed,
    const __nv_bfloat16* __restrict__ down_scale_bf16,
    float* __restrict__ down_partials_f32,
    int moe_hidden_size,
    int moe_intermediate_size,
    int num_experts) {
    const int tid = static_cast<int>(threadIdx.x);
    const int qw = tid >> 3;   // 0..7 quarter-warps per CTA (2 consecutive rows each -> 16 rows/CTA)
    const int qlane = tid & 7; // 0..7
    const int g_off = qlane >> 1;
    const int half64 = qlane & 1;

    const int slot = static_cast<int>(blockIdx.y);
    const int h0 = static_cast<int>(blockIdx.x) * 16 + (qw << 1);
    const int num_groups = moe_intermediate_size >> 7;
    const int64_t u4_stride = static_cast<int64_t>(moe_intermediate_size >> 5);
    const uint4* packed_u4 = reinterpret_cast<const uint4*>(down_packed);

    // Prefetch routing metadata and Stage 0 weights/scales BEFORE waiting on gate_up PDL.
    const int32_t exp_id = ld_global_ca_i32(topk_indices + slot);
    const float route_w = ld_global_ca_f32(topk_weights + slot);
    const bool valid_exp = (exp_id >= 0 && exp_id < num_experts);

    constexpr int kScStep = dev_scale_step<kRepacked>();
    const uint4* w0_ptr = nullptr;
    const uint4* w1_ptr = nullptr;
    const __nv_bfloat16* sc0_ptr = nullptr;
    const __nv_bfloat16* sc1_ptr = nullptr;
    uint4 wa0{0, 0, 0, 0}, wb0{0, 0, 0, 0};
    uint4 wa1{0, 0, 0, 0}, wb1{0, 0, 0, 0};
    float2 sc = make_float2(0.0f, 0.0f);

    if (valid_exp) {
        const int64_t e64 = static_cast<int64_t>(exp_id);
        const int64_t dn_row0 = e64 * static_cast<int64_t>(moe_hidden_size) + h0;
        w0_ptr = packed_u4 + dn_row0 * u4_stride + g_off * 4 + half64 * 2;
        w1_ptr = w0_ptr + u4_stride;
        ld_na_ef_v8(w0_ptr, wa0, wb0);
        ld_na_ef_v8(w1_ptr, wa1, wb1);

        sc0_ptr = dev_scale_row_ptr<kRepacked>(
            down_scale_bf16, e64, moe_hidden_size, h0, num_groups) + g_off * kScStep;
        if constexpr (kRepacked) {
            sc = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sc0_ptr)));
        } else {
            sc1_ptr = sc0_ptr + num_groups;
            sc = make_float2(__bfloat162float(__ldg(sc0_ptr)), __bfloat162float(__ldg(sc1_ptr)));
        }
    }

    q4::engine::pdl_wait_primary();

    float* dst = down_partials_f32 +
                 static_cast<int64_t>(slot) * static_cast<int64_t>(moe_hidden_size) + h0;
    if (!valid_exp) {
        if (qlane == 0) {
            *reinterpret_cast<float2*>(dst) = make_float2(0.0f, 0.0f);
        }
        q4::engine::pdl_trigger_launch();
        return;
    }

    const __nv_bfloat16* x_ptr =
        act_workspace_bf16 +
        static_cast<int64_t>(slot) * static_cast<int64_t>(moe_intermediate_size) +
        (g_off << 7) + (half64 << 6);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll 1
    for (int g_base = 0; g_base < num_groups; g_base += 4) {
        if (g_base > 0) {
            ld_na_ef_v8(w0_ptr, wa0, wb0);
            ld_na_ef_v8(w1_ptr, wa1, wb1);
            if constexpr (kRepacked) {
                sc = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sc0_ptr)));
            } else {
                sc = make_float2(__bfloat162float(__ldg(sc0_ptr)),
                                 __bfloat162float(__ldg(sc1_ptr)));
            }
        }
        float part0 = 0.0f;
        float part1 = 0.0f;
        dev_dot64_int4_v8_2rows_f32<kRepacked>(wa0, wb0, wa1, wb1, x_ptr, part0, part1);
        acc0 = fmaf(part0, sc.x, acc0);
        acc1 = fmaf(part1, sc.y, acc1);

        w0_ptr += 16;
        w1_ptr += 16;
        sc0_ptr += 4 * kScStep;
        if constexpr (!kRepacked) {
            sc1_ptr += 4;
        }
        x_ptr += 512;
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 4);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);

    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 4);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);

    if (qlane == 0) {
        *reinterpret_cast<float2*>(dst) = make_float2(route_w * acc0, route_w * acc1);
    }
    q4::engine::pdl_trigger_launch();
}

__global__ void __launch_bounds__(64) hy41_moe_m1_reduce_f32_kernel(
    const float* __restrict__ down_partials_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int moe_hidden_size,
    int top_k) {
    q4::engine::pdl_wait_primary();

    const int vec_idx = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    const int num_vec = moe_hidden_size >> 2; // float4 = 4 elements
    if (vec_idx >= num_vec) {
        return;
    }

    const int stride_vec = num_vec;
    const float4* src = reinterpret_cast<const float4*>(down_partials_f32) + vec_idx;

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < top_k; ++s) {
        const float4 v = ld_global_ca_f4(src + static_cast<int64_t>(s) * stride_vec);
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }

    uint2 packed;
    packed.x = dev_bf162_to_u32(__floats2bfloat162_rn(sum.x, sum.y));
    packed.y = dev_bf162_to_u32(__floats2bfloat162_rn(sum.z, sum.w));
    reinterpret_cast<uint2*>(out_bf16)[vec_idx] = packed;
}

// ============================================================================
// 3. On-Device Expert Grouping / Bucketing Kernels (M >= 2, E <= 512, zero sync)
// ============================================================================

// Single-CTA fused count + 512-expert parallel prefix sum + tile emit + permute
// for small/medium M (total_slots <= 2048, e.g. B=2..16 decode, DFly2.1 M=7/8).
__global__ void __launch_bounds__(512, 1) hy41_moe_fused_bucket_kernel(
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    int total_slots,
    int top_k,
    int num_experts,
    int tile_shift,
    int32_t* __restrict__ num_tiles,
    Hy41MoeTile* __restrict__ tiles,
    int32_t* __restrict__ sorted_tok_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ inverse_map) {
    constexpr int E = kHy41RouterMaxExperts; // 512
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile_m = 1 << tile_shift;

    __shared__ int32_t s_counts[E];
    __shared__ int32_t s_offsets[E];
    __shared__ int32_t s_cursors[E];
    __shared__ int32_t s_warp_c[16];
    __shared__ int32_t s_warp_t[16];

    s_counts[tid] = 0;
    s_cursors[tid] = 0;
    __syncthreads();

    q4::engine::pdl_wait_primary();

    for (int p = tid; p < total_slots; p += E) {
        const int32_t e = ld_global_ca_i32(topk_indices + p);
        if (e >= 0 && e < num_experts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    const int32_t c = (tid < num_experts) ? s_counts[tid] : 0;
    const int32_t nt = (c > 0) ? ((c + tile_m - 1) >> tile_shift) : 0;

    int32_t wc = c;
    int32_t wt = nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t pc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
        const int32_t pt = __shfl_up_sync(0xFFFFFFFFu, wt, off);
        if (lane >= off) {
            wc += pc;
            wt += pt;
        }
    }
    if (lane == 31) {
        s_warp_c[warp] = wc;
        s_warp_t[warp] = wt;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t bc = (lane < 16) ? s_warp_c[lane] : 0;
        int32_t bt = (lane < 16) ? s_warp_t[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int32_t pbc = __shfl_up_sync(0xFFFFFFFFu, bc, off);
            const int32_t pbt = __shfl_up_sync(0xFFFFFFFFu, bt, off);
            if (lane >= off) {
                bc += pbc;
                bt += pbt;
            }
        }
        if (lane < 16) {
            s_warp_c[lane] = bc;
            s_warp_t[lane] = bt;
        }
    }
    __syncthreads();

    const int32_t warp_c_base = (warp > 0) ? s_warp_c[warp - 1] : 0;
    const int32_t warp_t_base = (warp > 0) ? s_warp_t[warp - 1] : 0;
    const int32_t my_off = warp_c_base + wc - c;
    const int32_t my_toff = warp_t_base + wt - nt;

    s_offsets[tid] = my_off;
    if (tid == E - 1) {
        *num_tiles = warp_t_base + wt;
    }
    const int32_t multi_tile = (nt > 1) ? 1 : 0;
    for (int t = 0; t < nt; ++t) {
        const int32_t start_rel = t << tile_shift;
        const int32_t rem = c - start_rel;
        tiles[my_toff + t] =
            Hy41MoeTile{tid, my_off + start_rel, (rem < tile_m) ? rem : tile_m, multi_tile};
    }
    __syncthreads();

    for (int p = tid; p < total_slots; p += E) {
        const int32_t e = ld_global_ca_i32(topk_indices + p);
        if (e >= 0 && e < num_experts) {
            const int32_t pos = atomicAdd(&s_cursors[e], 1);
            const int32_t dst = s_offsets[e] + pos;
            sorted_tok_ids[dst] = (top_k == 16) ? (p >> 4) : (p / top_k);
            sorted_weights[dst] = ld_global_ca_f32(topk_weights + p);
            inverse_map[p] = dst;
        } else {
            inverse_map[p] = -1;
        }
    }
    __syncthreads();
    q4::engine::pdl_trigger_launch();
}

// Large-M Step 1: 2-bank SMEM-privatized expert histogram.
// When gridDim.x == 1 (total_slots <= 32768), overwrites expert_counts directly with 0 memsets.
__global__ void __launch_bounds__(512) hy41_moe_count_experts_kernel(
    const int32_t* __restrict__ topk_indices,
    int total_slots,
    int num_experts,
    int32_t* __restrict__ expert_counts) {
    constexpr int E = kHy41RouterMaxExperts;
    __shared__ int32_t s_c[2][E];
    const int tid = static_cast<int>(threadIdx.x);
    s_c[0][tid] = 0;
    s_c[1][tid] = 0;
    __syncthreads();

    const int bank = (tid >> 5) & 1;
    const int stride = static_cast<int>(gridDim.x) * 512;
    for (int p = static_cast<int>(blockIdx.x) * 512 + tid; p < total_slots; p += stride) {
        const int32_t e = ld_global_ca_i32(topk_indices + p);
        if (e >= 0 && e < num_experts) {
            atomicAdd(&s_c[bank][e], 1);
        }
    }
    __syncthreads();

    const int32_t sum = s_c[0][tid] + s_c[1][tid];
    if (gridDim.x == 1u) {
        expert_counts[tid] = sum;
    } else if (sum > 0) {
        atomicAdd(&expert_counts[tid], sum);
    }
}

// Large-M Step 2: 512-expert parallel prefix sum + tile emit + cursor zeroing.
__global__ void __launch_bounds__(512, 1) hy41_moe_prefix_sum_tiles_kernel(
    const int32_t* __restrict__ expert_counts,
    int num_experts,
    int tile_shift,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ num_tiles,
    Hy41MoeTile* __restrict__ tiles) {
    constexpr int E = kHy41RouterMaxExperts;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile_m = 1 << tile_shift;

    __shared__ int32_t s_warp_c[16];
    __shared__ int32_t s_warp_t[16];

    const int32_t c = (tid < num_experts) ? ld_global_ca_i32(expert_counts + tid) : 0;
    const int32_t nt = (c > 0) ? ((c + tile_m - 1) >> tile_shift) : 0;
    expert_cursors[tid] = 0;

    int32_t wc = c;
    int32_t wt = nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t pc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
        const int32_t pt = __shfl_up_sync(0xFFFFFFFFu, wt, off);
        if (lane >= off) {
            wc += pc;
            wt += pt;
        }
    }
    if (lane == 31) {
        s_warp_c[warp] = wc;
        s_warp_t[warp] = wt;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t bc = (lane < 16) ? s_warp_c[lane] : 0;
        int32_t bt = (lane < 16) ? s_warp_t[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int32_t pbc = __shfl_up_sync(0xFFFFFFFFu, bc, off);
            const int32_t pbt = __shfl_up_sync(0xFFFFFFFFu, bt, off);
            if (lane >= off) {
                bc += pbc;
                bt += pbt;
            }
        }
        if (lane < 16) {
            s_warp_c[lane] = bc;
            s_warp_t[lane] = bt;
        }
    }
    __syncthreads();

    const int32_t warp_c_base = (warp > 0) ? s_warp_c[warp - 1] : 0;
    const int32_t warp_t_base = (warp > 0) ? s_warp_t[warp - 1] : 0;
    const int32_t my_off = warp_c_base + wc - c;
    const int32_t my_toff = warp_t_base + wt - nt;

    expert_offsets[tid] = my_off;
    if (tid == E - 1) {
        expert_offsets[E] = warp_c_base + wc;
        *num_tiles = warp_t_base + wt;
    }
    const int32_t multi_tile = (nt > 1) ? 1 : 0;
    for (int t = 0; t < nt; ++t) {
        const int32_t start_rel = t << tile_shift;
        const int32_t rem = c - start_rel;
        tiles[my_toff + t] =
            Hy41MoeTile{tid, my_off + start_rel, (rem < tile_m) ? rem : tile_m, multi_tile};
    }
}

// Large-M Step 3: SMEM-privatized multi-CTA token scatter into expert buckets.
__global__ void __launch_bounds__(512) hy41_moe_permute_tokens_kernel(
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ expert_offsets,
    int total_slots,
    int top_k,
    int num_experts,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ sorted_tok_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ inverse_map) {
    constexpr int E = kHy41RouterMaxExperts;
    __shared__ int32_t s_counts[E];
    __shared__ int32_t s_base[E];

    const int tid = static_cast<int>(threadIdx.x);
    const int base_p = static_cast<int>(blockIdx.x) * 512;
    const int p = base_p + tid;

    s_counts[tid] = 0;
    __syncthreads();

    q4::engine::pdl_wait_primary();

    int32_t my_e = -1;
    float my_w = 0.0f;
    int32_t local_pos = 0;
    if (p < total_slots) {
        my_e = ld_global_ca_i32(topk_indices + p);
        if (my_e >= 0 && my_e < num_experts) {
            my_w = ld_global_ca_f32(topk_weights + p);
            local_pos = atomicAdd(&s_counts[my_e], 1);
        } else {
            my_e = -1;
        }
    }
    __syncthreads();

    const int32_t cnt = s_counts[tid];
    if (cnt > 0) {
        const int32_t global_off = ld_global_ca_i32(expert_offsets + tid);
        const int32_t cta_off =
            (gridDim.x == 1u) ? 0 : atomicAdd(&expert_cursors[tid], cnt);
        s_base[tid] = global_off + cta_off;
    }
    __syncthreads();

    if (p < total_slots) {
        if (my_e >= 0) {
            const int32_t dst = s_base[my_e] + local_pos;
            sorted_tok_ids[dst] = (top_k == 16) ? (p >> 4) : (p / top_k);
            sorted_weights[dst] = my_w;
            inverse_map[p] = dst;
        } else {
            inverse_map[p] = -1;
        }
    }
    __syncthreads();
    q4::engine::pdl_trigger_launch();
}

// ============================================================================
// 4. Grouped W4A16 Kernels (M >= 2, strict FP32 accum, zero TF32)
//    - Sparse tiles (count = 1..4, dim % 512 == 0): zero-barrier 256-bit v8
//      register-tiled GEMV unpacking each INT4 word pair once across all tokens
//      (zero hoisted-shift register blowup, low register footprint).
//    - Small/Medium-M TC tiles (kTileM = 16 or 32): single-buffered swizzled SMEM
//      with cp.async zero-fill, hoisted scale pointers, 128B L2-prefetch weight
//      loads, and mma.sync.m16n8k16 (high 3-CTA/SM occupancy).
//    - Large-M Prefill TC tiles (kTileM = 64, M >= 128): 16 KiB SMEM, 4x2 warp
//      tiling (each warp computes 32 rows x 32 tokens with overlapped Slice A/B
//      weight loads and fused in-register SwiGLU for count > 32) + full 8-warp
//      kNTiles=1..4 path for count <= 32.
//    - Repacked layout (kRepacked=true): zero prmt.b32 unpack + 16-row tiled scales.
// ============================================================================

template <bool kRetainL2>
__device__ __forceinline__ uint4 dev_ld_w_u4(const void* __restrict__ ptr) noexcept {
    if constexpr (kRetainL2) {
        return ld_nc_l1ef_128b_u4(ptr);
    } else {
        return ld_na_128b_u4(ptr);
    }
}

// Strict FP32 dot of 4 pre-unpacked BF16x2 weight pairs across 2 rows against one uint4 (8 BF16).
__device__ __forceinline__ void dev_dot8_unpacked_2rows_u4(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint4 x_u4,
    float& acc0,
    float& acc1) noexcept {
    {
        const float2 xf = __bfloat1622float2(dev_u32_to_bf162(x_u4.x));
        acc0 = fmaf(__uint_as_float(a0 << 16), xf.x, acc0);
        acc1 = fmaf(__uint_as_float(b0 << 16), xf.x, acc1);
        acc0 = fmaf(__uint_as_float(a0 & 0xFFFF0000u), xf.y, acc0);
        acc1 = fmaf(__uint_as_float(b0 & 0xFFFF0000u), xf.y, acc1);
    }
    {
        const float2 xf = __bfloat1622float2(dev_u32_to_bf162(x_u4.y));
        acc0 = fmaf(__uint_as_float(a1 << 16), xf.x, acc0);
        acc1 = fmaf(__uint_as_float(b1 << 16), xf.x, acc1);
        acc0 = fmaf(__uint_as_float(a1 & 0xFFFF0000u), xf.y, acc0);
        acc1 = fmaf(__uint_as_float(b1 & 0xFFFF0000u), xf.y, acc1);
    }
    {
        const float2 xf = __bfloat1622float2(dev_u32_to_bf162(x_u4.z));
        acc0 = fmaf(__uint_as_float(a2 << 16), xf.x, acc0);
        acc1 = fmaf(__uint_as_float(b2 << 16), xf.x, acc1);
        acc0 = fmaf(__uint_as_float(a2 & 0xFFFF0000u), xf.y, acc0);
        acc1 = fmaf(__uint_as_float(b2 & 0xFFFF0000u), xf.y, acc1);
    }
    {
        const float2 xf = __bfloat1622float2(dev_u32_to_bf162(x_u4.w));
        acc0 = fmaf(__uint_as_float(a3 << 16), xf.x, acc0);
        acc1 = fmaf(__uint_as_float(b3 << 16), xf.x, acc1);
        acc0 = fmaf(__uint_as_float(a3 & 0xFFFF0000u), xf.y, acc0);
        acc1 = fmaf(__uint_as_float(b3 & 0xFFFF0000u), xf.y, acc1);
    }
}

// Unpacks one INT4 word pair (w0, w1) once and accumulates across count=1..4 tokens.
template <bool kRepacked>
__device__ __forceinline__ void dev_dot8_int4_2rows_c14(
    uint32_t w0, uint32_t w1,
    const uint4* __restrict__ x0,
    const uint4* __restrict__ x1,
    const uint4* __restrict__ x2,
    const uint4* __restrict__ x3,
    int word_off,
    int count,
    float& p0_0, float& p1_0,
    float& p0_1, float& p1_1,
    float& p0_2, float& p1_2,
    float& p0_3, float& p1_3) noexcept {
    uint32_t a0, a1, a2, a3;
    uint32_t b0, b1, b2, b3;
    dev_unpack_int4x8_bf16x2<kRepacked>(w0, a0, a1, a2, a3);
    dev_unpack_int4x8_bf16x2<kRepacked>(w1, b0, b1, b2, b3);
    dev_dot8_unpacked_2rows_u4(a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(x0 + word_off), p0_0, p1_0);
    if (count > 1) {
        dev_dot8_unpacked_2rows_u4(a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(x1 + word_off), p0_1, p1_1);
    }
    if (count > 2) {
        dev_dot8_unpacked_2rows_u4(a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(x2 + word_off), p0_2, p1_2);
    }
    if (count > 3) {
        dev_dot8_unpacked_2rows_u4(a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(x3 + word_off), p0_3, p1_3);
    }
}

template <bool kRepacked>
__device__ __forceinline__ void dev_dot64_int4_v8_2rows_c14(
    uint4 wa0, uint4 wb0, uint4 wa1, uint4 wb1,
    const uint4* __restrict__ x0,
    const uint4* __restrict__ x1,
    const uint4* __restrict__ x2,
    const uint4* __restrict__ x3,
    int count,
    float& p0_0, float& p1_0,
    float& p0_1, float& p1_1,
    float& p0_2, float& p1_2,
    float& p0_3, float& p1_3) noexcept {
    dev_dot8_int4_2rows_c14<kRepacked>(wa0.x, wa1.x, x0, x1, x2, x3, 0, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wa0.y), "+r"(wa1.y));
    dev_dot8_int4_2rows_c14<kRepacked>(wa0.y, wa1.y, x0, x1, x2, x3, 1, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wa0.z), "+r"(wa1.z));
    dev_dot8_int4_2rows_c14<kRepacked>(wa0.z, wa1.z, x0, x1, x2, x3, 2, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wa0.w), "+r"(wa1.w));
    dev_dot8_int4_2rows_c14<kRepacked>(wa0.w, wa1.w, x0, x1, x2, x3, 3, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wb0.x), "+r"(wb1.x));
    dev_dot8_int4_2rows_c14<kRepacked>(wb0.x, wb1.x, x0, x1, x2, x3, 4, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wb0.y), "+r"(wb1.y));
    dev_dot8_int4_2rows_c14<kRepacked>(wb0.y, wb1.y, x0, x1, x2, x3, 5, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wb0.z), "+r"(wb1.z));
    dev_dot8_int4_2rows_c14<kRepacked>(wb0.z, wb1.z, x0, x1, x2, x3, 6, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wb0.w), "+r"(wb1.w));
    dev_dot8_int4_2rows_c14<kRepacked>(wb0.w, wb1.w, x0, x1, x2, x3, 7, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
}

// Sparse count = 1..4 register-tiled 256-bit GEMV for grouped gate_up (64 pairs/CTA).
// Unpacks each word pair once across all tokens in registers (zero hoisted-shift blowup).
template <bool kRepacked, int kActStride = 64>
__device__ __forceinline__ void dev_grouped_gate_up_sparse_v8(
    const __nv_bfloat16* __restrict__ routed_in_bf16,
    const int32_t* __restrict__ s_tok_ids,
    const int32_t* __restrict__ gate_up_packed,
    const __nv_bfloat16* __restrict__ gate_up_scale_bf16,
    __nv_bfloat16 (*s_act)[kActStride],
    __nv_bfloat16* __restrict__ sorted_act_bf16,
    int expert_id,
    int tile_row_base,
    int start,
    int count,
    int moe_hidden_size,
    int moe_intermediate_size,
    float swiglu_limit,
    int tid) noexcept {
    static_assert((kActStride % 8) == 0, "s_act row stride must be 16-byte aligned");
    const int qw = tid >> 3;   // 0..31 quarter-warps per CTA
    const int qlane = tid & 7; // 0..7
    const int g_off = qlane >> 1;
    const int half64 = qlane & 1;

    const int num_groups = moe_hidden_size >> 7;
    const int64_t u4_stride = static_cast<int64_t>(moe_hidden_size >> 5);
    const int64_t x_u4_stride = static_cast<int64_t>(moe_hidden_size >> 3);
    const int gu_rows = 2 * moe_intermediate_size;
    const int64_t e64 = static_cast<int64_t>(expert_id);
    const uint4* packed_u4 = reinterpret_cast<const uint4*>(gate_up_packed);
    const uint4* x_base_u4 = reinterpret_cast<const uint4*>(routed_in_bf16) +
                             (g_off << 4) + (half64 << 3);

    const uint4* x0_base = x_base_u4 + static_cast<int64_t>(s_tok_ids[0]) * x_u4_stride;
    const uint4* x1_base =
        (count > 1) ? (x_base_u4 + static_cast<int64_t>(s_tok_ids[1]) * x_u4_stride) : x0_base;
    const uint4* x2_base =
        (count > 2) ? (x_base_u4 + static_cast<int64_t>(s_tok_ids[2]) * x_u4_stride) : x0_base;
    const uint4* x3_base =
        (count > 3) ? (x_base_u4 + static_cast<int64_t>(s_tok_ids[3]) * x_u4_stride) : x0_base;

    constexpr int kScStep = dev_scale_step<kRepacked>();

    // 2 passes x 32 quarter-warps = 64 output pairs per CTA.
    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        const int local_r = p * 32 + qw;
        const int out_row = tile_row_base + local_r;
        const int64_t w_row_g = e64 * static_cast<int64_t>(gu_rows) + out_row;
        const uint4* wg_ptr = packed_u4 + w_row_g * u4_stride + g_off * 4 + half64 * 2;
        const uint4* wu_ptr =
            packed_u4 + (w_row_g + moe_intermediate_size) * u4_stride + g_off * 4 + half64 * 2;
        const __nv_bfloat16* scg_ptr = dev_scale_row_ptr<kRepacked>(
            gate_up_scale_bf16, e64, gu_rows, out_row, num_groups) + g_off * kScStep;
        const __nv_bfloat16* scu_ptr = dev_scale_row_ptr<kRepacked>(
            gate_up_scale_bf16, e64, gu_rows, moe_intermediate_size + out_row, num_groups) +
            g_off * kScStep;

        float g0 = 0.0f, u0 = 0.0f;
        float g1 = 0.0f, u1 = 0.0f;
        float g2 = 0.0f, u2 = 0.0f;
        float g3 = 0.0f, u3 = 0.0f;

        #pragma unroll 1
        for (int g_base = 0; g_base < num_groups; g_base += 4) {
            uint4 wag, wbg, wau, wbu;
            ld_na_ef_v8(wg_ptr, wag, wbg);
            ld_na_ef_v8(wu_ptr, wau, wbu);
            const float scg = __bfloat162float(__ldg(scg_ptr));
            const float scu = __bfloat162float(__ldg(scu_ptr));

            const int x_off = g_base << 4;
            float pg0 = 0.0f, pu0 = 0.0f;
            float pg1 = 0.0f, pu1 = 0.0f;
            float pg2 = 0.0f, pu2 = 0.0f;
            float pg3 = 0.0f, pu3 = 0.0f;
            dev_dot64_int4_v8_2rows_c14<kRepacked>(
                wag, wbg, wau, wbu,
                x0_base + x_off, x1_base + x_off, x2_base + x_off, x3_base + x_off, count,
                pg0, pu0, pg1, pu1, pg2, pu2, pg3, pu3);

            g0 = fmaf(pg0, scg, g0);
            u0 = fmaf(pu0, scu, u0);
            if (count > 1) {
                g1 = fmaf(pg1, scg, g1);
                u1 = fmaf(pu1, scu, u1);
            }
            if (count > 2) {
                g2 = fmaf(pg2, scg, g2);
                u2 = fmaf(pu2, scu, u2);
            }
            if (count > 3) {
                g3 = fmaf(pg3, scg, g3);
                u3 = fmaf(pu3, scu, u3);
            }

            wg_ptr += 16;
            wu_ptr += 16;
            scg_ptr += 4 * kScStep;
            scu_ptr += 4 * kScStep;
        }

        auto emit_c = [&](int c, float gv, float uv) {
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 4);
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 2);
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 1);
            uv += __shfl_xor_sync(0xFFFFFFFFu, uv, 4);
            uv += __shfl_xor_sync(0xFFFFFFFFu, uv, 2);
            uv += __shfl_xor_sync(0xFFFFFFFFu, uv, 1);
            if (qlane == 0) {
                s_act[c][local_r] =
                    __float2bfloat16_rn(dev_clamped_swiglu_f32(gv, uv, swiglu_limit));
            }
        };
        emit_c(0, g0, u0);
        if (count > 1) emit_c(1, g1, u1);
        if (count > 2) emit_c(2, g2, u2);
        if (count > 3) emit_c(3, g3, u3);
    }

    __syncthreads();
    q4::engine::pdl_trigger_launch();

    // Coalesced 128-bit stores: 64 BF16 = 8 uint4 per token.
    const int epi_tid = static_cast<int>(threadIdx.x);
    const int total_u4 = count << 3;
    for (int idx = epi_tid; idx < total_u4; idx += 256) {
        const int col = idx >> 3;
        const int u4_col = idx & 7;
        uint4* dst = reinterpret_cast<uint4*>(
            sorted_act_bf16 +
            static_cast<int64_t>(start + col) * static_cast<int64_t>(moe_intermediate_size) +
            tile_row_base);
        dst[u4_col] = reinterpret_cast<const uint4*>(s_act[col])[u4_col];
    }
}

// Unpacks one INT4 word pair (w0, w1) once and accumulates across count=1..4 contiguous rows
// (used by down_proj where sorted_act_bf16 tokens start..start+count-1 are adjacent).
template <bool kRepacked>
__device__ __forceinline__ void dev_dot8_int4_2rows_c14_contig(
    uint32_t w0, uint32_t w1,
    const uint4* __restrict__ x0,
    int64_t x_stride,
    int word_off,
    int count,
    float& p0_0, float& p1_0,
    float& p0_1, float& p1_1,
    float& p0_2, float& p1_2,
    float& p0_3, float& p1_3) noexcept {
    uint32_t a0, a1, a2, a3;
    uint32_t b0, b1, b2, b3;
    dev_unpack_int4x8_bf16x2<kRepacked>(w0, a0, a1, a2, a3);
    dev_unpack_int4x8_bf16x2<kRepacked>(w1, b0, b1, b2, b3);
    const uint4* xp = x0 + word_off;
    dev_dot8_unpacked_2rows_u4(a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(xp), p0_0, p1_0);
    if (count > 1) {
        dev_dot8_unpacked_2rows_u4(a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(xp + x_stride), p0_1, p1_1);
    }
    if (count > 2) {
        dev_dot8_unpacked_2rows_u4(a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(xp + 2 * x_stride), p0_2, p1_2);
    }
    if (count > 3) {
        dev_dot8_unpacked_2rows_u4(a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(xp + 3 * x_stride), p0_3, p1_3);
    }
}

template <bool kRepacked>
__device__ __forceinline__ void dev_dot64_int4_v8_2rows_c14_contig(
    uint4 wa0, uint4 wb0, uint4 wa1, uint4 wb1,
    const uint4* __restrict__ x0,
    int64_t x_stride,
    int count,
    float& p0_0, float& p1_0,
    float& p0_1, float& p1_1,
    float& p0_2, float& p1_2,
    float& p0_3, float& p1_3) noexcept {
    dev_dot8_int4_2rows_c14_contig<kRepacked>(wa0.x, wa1.x, x0, x_stride, 0, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wa0.y), "+r"(wa1.y));
    dev_dot8_int4_2rows_c14_contig<kRepacked>(wa0.y, wa1.y, x0, x_stride, 1, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wa0.z), "+r"(wa1.z));
    dev_dot8_int4_2rows_c14_contig<kRepacked>(wa0.z, wa1.z, x0, x_stride, 2, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wa0.w), "+r"(wa1.w));
    dev_dot8_int4_2rows_c14_contig<kRepacked>(wa0.w, wa1.w, x0, x_stride, 3, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wb0.x), "+r"(wb1.x));
    dev_dot8_int4_2rows_c14_contig<kRepacked>(wb0.x, wb1.x, x0, x_stride, 4, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wb0.y), "+r"(wb1.y));
    dev_dot8_int4_2rows_c14_contig<kRepacked>(wb0.y, wb1.y, x0, x_stride, 5, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wb0.z), "+r"(wb1.z));
    dev_dot8_int4_2rows_c14_contig<kRepacked>(wb0.z, wb1.z, x0, x_stride, 6, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
    asm volatile("" : "+r"(wb0.w), "+r"(wb1.w));
    dev_dot8_int4_2rows_c14_contig<kRepacked>(wb0.w, wb1.w, x0, x_stride, 7, count, p0_0, p1_0, p0_1, p1_1, p0_2, p1_2, p0_3, p1_3);
}

// Sparse count = 1..4 register-tiled 256-bit GEMV for grouped down_proj (128 rows/CTA).
template <bool kRepacked, typename OutT>
__device__ __forceinline__ void dev_grouped_down_sparse_v8(
    const __nv_bfloat16* __restrict__ sorted_act_bf16,
    const int32_t* __restrict__ down_packed,
    const __nv_bfloat16* __restrict__ down_scale_bf16,
    const float* __restrict__ s_w,
    OutT (*s_out)[128],
    OutT* __restrict__ down_partials,
    int expert_id,
    int tile_h_base,
    int start,
    int count,
    int moe_hidden_size,
    int moe_intermediate_size) noexcept {
    const int tid0 = static_cast<int>(threadIdx.x);
    const int qw = tid0 >> 3;
    const int qlane = tid0 & 7;
    const int g_off = qlane >> 1;
    const int half64 = qlane & 1;

    const int num_groups = moe_intermediate_size >> 7;
    const int64_t u4_stride = static_cast<int64_t>(moe_intermediate_size >> 5);
    const int64_t x_u4_stride = static_cast<int64_t>(moe_intermediate_size >> 3);
    const int64_t e64 = static_cast<int64_t>(expert_id);
    const uint4* packed_u4 = reinterpret_cast<const uint4*>(down_packed);

    const uint4* x0_base =
        reinterpret_cast<const uint4*>(sorted_act_bf16) +
        static_cast<int64_t>(start) * x_u4_stride + (g_off << 4) + (half64 << 3);

    constexpr int kScStep = dev_scale_step<kRepacked>();

    // 2 passes x 32 quarter-warps x 2 consecutive rows = 128 output rows per CTA.
    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        const int local_h = p * 64 + qw * 2;
        const int out_h0 = tile_h_base + local_h;
        const int64_t dn_row0 = e64 * static_cast<int64_t>(moe_hidden_size) + out_h0;
        const uint4* w0_ptr = packed_u4 + dn_row0 * u4_stride + g_off * 4 + half64 * 2;
        const __nv_bfloat16* sc0_ptr = dev_scale_row_ptr<kRepacked>(
            down_scale_bf16, e64, moe_hidden_size, out_h0, num_groups) + g_off * kScStep;

        float a0 = 0.0f, b0 = 0.0f;
        float a1 = 0.0f, b1 = 0.0f;
        float a2 = 0.0f, b2 = 0.0f;
        float a3 = 0.0f, b3 = 0.0f;

        #pragma unroll 1
        for (int g_base = 0; g_base < num_groups; g_base += 4) {
            uint4 wa0, wb0, wa1, wb1;
            ld_na_ef_v8(w0_ptr, wa0, wb0);
            ld_na_ef_v8(w0_ptr + u4_stride, wa1, wb1);
            float2 sc;
            if constexpr (kRepacked) {
                sc = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sc0_ptr)));
            } else {
                sc = make_float2(__bfloat162float(__ldg(sc0_ptr)),
                                 __bfloat162float(__ldg(sc0_ptr + num_groups)));
            }

            const int x_off = g_base << 4;
            float pa0 = 0.0f, pb0 = 0.0f;
            float pa1 = 0.0f, pb1 = 0.0f;
            float pa2 = 0.0f, pb2 = 0.0f;
            float pa3 = 0.0f, pb3 = 0.0f;
            dev_dot64_int4_v8_2rows_c14_contig<kRepacked>(
                wa0, wb0, wa1, wb1, x0_base + x_off, x_u4_stride, count,
                pa0, pb0, pa1, pb1, pa2, pb2, pa3, pb3);

            a0 = fmaf(pa0, sc.x, a0);
            b0 = fmaf(pb0, sc.y, b0);
            if (count > 1) {
                a1 = fmaf(pa1, sc.x, a1);
                b1 = fmaf(pb1, sc.y, b1);
            }
            if (count > 2) {
                a2 = fmaf(pa2, sc.x, a2);
                b2 = fmaf(pb2, sc.y, b2);
            }
            if (count > 3) {
                a3 = fmaf(pa3, sc.x, a3);
                b3 = fmaf(pb3, sc.y, b3);
            }

            w0_ptr += 16;
            sc0_ptr += 4 * kScStep;
        }

        auto emit_c = [&](int c, float v0, float v1) {
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
            if (qlane == 0) {
                const float w = s_w[c];
                if constexpr (std::is_same_v<OutT, float>) {
                    s_out[c][local_h + 0] = w * v0;
                    s_out[c][local_h + 1] = w * v1;
                } else {
                    s_out[c][local_h + 0] = __float2bfloat16_rn(w * v0);
                    s_out[c][local_h + 1] = __float2bfloat16_rn(w * v1);
                }
            }
        };
        emit_c(0, a0, b0);
        if (count > 1) emit_c(1, a1, b1);
        if (count > 2) emit_c(2, a2, b2);
        if (count > 3) emit_c(3, a3, b3);
    }

    __syncthreads();
    q4::engine::pdl_trigger_launch();

    const int epi_tid = static_cast<int>(threadIdx.x);
    if constexpr (std::is_same_v<OutT, float>) {
        const int total_f4 = count * 32;
        for (int idx = epi_tid; idx < total_f4; idx += 256) {
            const int col = idx >> 5;
            const int f4_col = idx & 31;
            float4* dst = reinterpret_cast<float4*>(
                down_partials +
                static_cast<int64_t>(start + col) * static_cast<int64_t>(moe_hidden_size) +
                tile_h_base);
            dst[f4_col] = reinterpret_cast<const float4*>(s_out[col])[f4_col];
        }
    } else {
        const int total_u4 = count * 16;
        for (int idx = epi_tid; idx < total_u4; idx += 256) {
            const int col = idx >> 4;
            const int u4_col = idx & 15;
            uint4* dst = reinterpret_cast<uint4*>(
                down_partials +
                static_cast<int64_t>(start + col) * static_cast<int64_t>(moe_hidden_size) +
                tile_h_base);
            dst[u4_col] = reinterpret_cast<const uint4*>(s_out[col])[u4_col];
        }
    }
}

__device__ __forceinline__ uint4 dev_lds_u4_ordered(const void* ptr) noexcept {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(addr));
    return v;
}

template <int kNTiles, bool kRepacked>
__device__ __forceinline__ void dev_w4a16_mma_word_step(
    uint32_t w0_word,
    uint32_t w1_word,
    const uint4 (*s_x)[16],
    int w_idx,
    int g,
    int t,
    float (&gd)[kNTiles][4]) noexcept {
    uint32_t a0_0, a2_0, a0_1, a2_1;
    uint32_t a1_0, a3_0, a1_1, a3_1;
    dev_unpack_int4x8_bf16x2<kRepacked>(w0_word, a0_0, a2_0, a0_1, a2_1);
    dev_unpack_int4x8_bf16x2<kRepacked>(w1_word, a1_0, a3_0, a1_1, a3_1);

    // 1-ahead double-buffered LDS.128 overlaps SMEM load of h+1 with both HMMAs of h
    // while capping live xv registers at 8 (keeps REG <= 80, STACK:0, 3 CTAs/SM).
    uint4 xv_cur = dev_lds_u4_ordered(&s_x[g][((w_idx ^ (g & 1)) << 2) | t]);
    #pragma unroll
    for (int h = 0; h < kNTiles; ++h) {
        uint4 xv_nxt;
        if (h + 1 < kNTiles) {
            const int ncol = (h + 1) * 8 + g;
            const int nsu4 = ((w_idx ^ (ncol & 1)) << 2) | t;
            xv_nxt = dev_lds_u4_ordered(&s_x[ncol][nsu4]);
        }
        q4::engine::mma_m16n8k16_bf16_f32(
            gd[h][0], gd[h][1], gd[h][2], gd[h][3],
            a0_0, a1_0, a2_0, a3_0, xv_cur.x, xv_cur.y);
        q4::engine::mma_m16n8k16_bf16_f32(
            gd[h][0], gd[h][1], gd[h][2], gd[h][3],
            a0_1, a1_1, a2_1, a3_1, xv_cur.z, xv_cur.w);
        if (h + 1 < kNTiles) {
            xv_cur = xv_nxt;
        }
    }
}

template <int kNTiles, bool kRepacked>
__device__ __forceinline__ void dev_w4a16_mma_group_accum(
    uint4 w0_u4,
    uint4 w1_u4,
    float s0,
    float s1,
    const uint4 (*s_x)[16],
    int g,
    int t,
    float (&total)[kNTiles][4]) noexcept {
    float gd[kNTiles][4];
    #pragma unroll
    for (int h = 0; h < kNTiles; ++h) {
        gd[h][0] = 0.0f;
        gd[h][1] = 0.0f;
        gd[h][2] = 0.0f;
        gd[h][3] = 0.0f;
    }
    dev_w4a16_mma_word_step<kNTiles, kRepacked>(w0_u4.x, w1_u4.x, s_x, 0, g, t, gd);
    asm volatile("" : "+r"(w0_u4.y), "+r"(w1_u4.y));
    dev_w4a16_mma_word_step<kNTiles, kRepacked>(w0_u4.y, w1_u4.y, s_x, 1, g, t, gd);
    asm volatile("" : "+r"(w0_u4.z), "+r"(w1_u4.z));
    dev_w4a16_mma_word_step<kNTiles, kRepacked>(w0_u4.z, w1_u4.z, s_x, 2, g, t, gd);
    asm volatile("" : "+r"(w0_u4.w), "+r"(w1_u4.w));
    dev_w4a16_mma_word_step<kNTiles, kRepacked>(w0_u4.w, w1_u4.w, s_x, 3, g, t, gd);
    #pragma unroll
    for (int h = 0; h < kNTiles; ++h) {
        total[h][0] = fmaf(gd[h][0], s0, total[h][0]);
        total[h][1] = fmaf(gd[h][1], s0, total[h][1]);
        total[h][2] = fmaf(gd[h][2], s1, total[h][2]);
        total[h][3] = fmaf(gd[h][3], s1, total[h][3]);
    }
}

// Single-buffered cp.async W4A16 TC K-loop for grouped gate_up (4 gate + 4 up warps,
// 64 pairs/CTA, <= 32 tokens/tile). Low SMEM & register footprint -> 3 CTAs/SM.
template <int kNTiles, bool kRetainL2, bool kRepacked>
__device__ __forceinline__ void dev_w4a16_kloop_gate_up(
    const __nv_bfloat16* __restrict__ routed_in_bf16,
    const int32_t* __restrict__ s_tok_ids,
    const uint4* __restrict__ w0_ptr,
    const uint4* __restrict__ w1_ptr,
    const __nv_bfloat16* __restrict__ sc0_ptr,
    const __nv_bfloat16* __restrict__ sc1_ptr,
    uint4 (*s_x)[16],
    int moe_hidden_size,
    int num_groups,
    int count,
    int tid,
    int g,
    int t,
    float (&total)[kNTiles][4]) noexcept {
    #pragma unroll
    for (int h = 0; h < kNTiles; ++h) {
        total[h][0] = 0.0f;
        total[h][1] = 0.0f;
        total[h][2] = 0.0f;
        total[h][3] = 0.0f;
    }

    constexpr int kScStep = dev_scale_step<kRepacked>();
    const int active_u4 = count << 4;
    const int padded_u4 = (kNTiles * 8) << 4;

    #pragma unroll 1
    for (int grp = 0; grp < num_groups; ++grp) {
        const int grp_k_base = grp << 7;
        const int load_limit = (grp == 0) ? padded_u4 : active_u4;
        for (int idx = tid; idx < load_limit; idx += 256) {
            const int col = idx >> 4;
            const int u4_idx = idx & 15;
            const int x_t = u4_idx >> 2;
            const int x_w = u4_idx & 3;
            const int su4 = ((x_w ^ (col & 1)) << 2) | x_t;
            const bool valid = (col < count);
            const int tok = valid ? s_tok_ids[col] : 0;
            const uint4* src = reinterpret_cast<const uint4*>(
                routed_in_bf16 +
                static_cast<int64_t>(tok) * static_cast<int64_t>(moe_hidden_size) +
                grp_k_base);
            dev_cp_async16_z(&s_x[col][su4], src + u4_idx, valid);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        const uint4 w0_u4 = dev_ld_w_u4<kRetainL2>(w0_ptr + grp * 4 + t);
        const uint4 w1_u4 = dev_ld_w_u4<kRetainL2>(w1_ptr + grp * 4 + t);
        const float s0 = __bfloat162float(__ldg(sc0_ptr + grp * kScStep));
        const float s1 = __bfloat162float(__ldg(sc1_ptr + grp * kScStep));

        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        dev_w4a16_mma_group_accum<kNTiles, kRepacked>(w0_u4, w1_u4, s0, s1, s_x, g, t, total);

        if (grp + 1 < num_groups) {
            __syncthreads();
        }
    }
}

template <int kNTiles, int kEpiStride>
__device__ __forceinline__ void dev_gate_up_epilogue64(
    float (&total)[kNTiles][4],
    float (&s_up)[64][kEpiStride],
    __nv_bfloat16 (*s_act)[64],
    __nv_bfloat16* __restrict__ sorted_act_bf16,
    int moe_intermediate_size,
    int tile_row_base,
    int start,
    int count,
    float swiglu_limit,
    int tid,
    int is_up,
    int sub_warp,
    int g,
    int t) noexcept {
    // Ensure all warps finished reading s_x before reusing the SMEM union for epilogue.
    __syncthreads();

    const int r0 = sub_warp * 16 + g;
    const int r1 = r0 + 8;

    if (is_up) {
        #pragma unroll
        for (int h = 0; h < kNTiles; ++h) {
            const int c0 = h * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < count) {
                s_up[r0][c0] = total[h][0];
                s_up[r1][c0] = total[h][2];
            }
            if (c1 < count) {
                s_up[r0][c1] = total[h][1];
                s_up[r1][c1] = total[h][3];
            }
        }
    }
    __syncthreads();

    if (!is_up) {
        #pragma unroll
        for (int h = 0; h < kNTiles; ++h) {
            const int c0 = h * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < count) {
                s_act[c0][r0] = __float2bfloat16_rn(
                    dev_clamped_swiglu_f32(total[h][0], s_up[r0][c0], swiglu_limit));
                s_act[c0][r1] = __float2bfloat16_rn(
                    dev_clamped_swiglu_f32(total[h][2], s_up[r1][c0], swiglu_limit));
            }
            if (c1 < count) {
                s_act[c1][r0] = __float2bfloat16_rn(
                    dev_clamped_swiglu_f32(total[h][1], s_up[r0][c1], swiglu_limit));
                s_act[c1][r1] = __float2bfloat16_rn(
                    dev_clamped_swiglu_f32(total[h][3], s_up[r1][c1], swiglu_limit));
            }
        }
    }
    __syncthreads();
    q4::engine::pdl_trigger_launch();

    // Coalesced 128-bit stores: 64 BF16 = 8 uint4 per token.
    const int total_u4 = count << 3;
    for (int idx = tid; idx < total_u4; idx += 256) {
        const int col = idx >> 3;
        const int u4_col = idx & 7;
        uint4* dst = reinterpret_cast<uint4*>(
            sorted_act_bf16 +
            static_cast<int64_t>(start + col) * static_cast<int64_t>(moe_intermediate_size) +
            tile_row_base);
        dst[u4_col] = reinterpret_cast<const uint4*>(s_act[col])[u4_col];
    }
}

template <int kTileM, bool kRetainL2, bool kRepacked>
__global__ void __launch_bounds__(256, (kTileM <= 16) ? 3 : 2) hy41_moe_grouped_gate_up_tc_kernel(
    const __nv_bfloat16* __restrict__ routed_in_bf16,
    const int32_t* __restrict__ gate_up_packed,
    const __nv_bfloat16* __restrict__ gate_up_scale_bf16,
    const int32_t* __restrict__ num_tiles_ptr,
    const Hy41MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ sorted_tok_ids,
    __nv_bfloat16* __restrict__ sorted_act_bf16,
    int moe_hidden_size,
    int moe_intermediate_size,
    float swiglu_limit) {
    q4::engine::pdl_wait_primary();

    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= ld_global_ca_i32(num_tiles_ptr)) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const uint4 raw_tile = ld_global_ca_u4(reinterpret_cast<const uint4*>(tiles) + tile_idx);
    const int expert_id = static_cast<int>(raw_tile.x);
    const int start = static_cast<int>(raw_tile.y);
    const int count = static_cast<int>(raw_tile.z);

    __shared__ int32_t s_tok_ids[kTileM];
    __shared__ __align__(16) union {
        uint4 s_x[kTileM][16];
        struct {
            float s_up[64][kTileM + 1];
            __nv_bfloat16 s_act[kTileM][64];
        } epi;
    } smem_stage;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < count) {
        s_tok_ids[tid] = ld_global_ca_i32(sorted_tok_ids + start + tid);
    }
    __syncthreads();

    const int tile_row_base = static_cast<int>(blockIdx.x) * 64;
    const int num_groups = moe_hidden_size >> 7;
    const bool can_v8_sparse =
        (count <= 4) &&
        ((num_groups & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate_up_packed) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(routed_in_bf16) & 31u) == 0u) &&
        (ld_global_ca_i32(&tiles[tile_idx].pad) == 0);

    if (can_v8_sparse) {
        dev_grouped_gate_up_sparse_v8<kRepacked>(
            routed_in_bf16, s_tok_ids, gate_up_packed, gate_up_scale_bf16,
            smem_stage.epi.s_act, sorted_act_bf16,
            expert_id, tile_row_base, start, count,
            moe_hidden_size, moe_intermediate_size, swiglu_limit, tid);
        return;
    }

    const int warp_id = tid >> 5;
    const int is_up = warp_id >> 2;
    const int sub_warp = warp_id & 3;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int64_t u4_stride = static_cast<int64_t>(moe_hidden_size >> 5);
    const int gu_rows = 2 * moe_intermediate_size;
    const int64_t e64 = static_cast<int64_t>(expert_id);
    const int row_in_exp = is_up * moe_intermediate_size + tile_row_base + sub_warp * 16 + g;
    const int64_t row0 = e64 * static_cast<int64_t>(gu_rows) + row_in_exp;

    const uint4* packed_u4 = reinterpret_cast<const uint4*>(gate_up_packed);
    const uint4* w0_ptr = packed_u4 + row0 * u4_stride;
    const uint4* w1_ptr = packed_u4 + (row0 + 8) * u4_stride;
    const __nv_bfloat16* sc0_ptr = dev_scale_row_ptr<kRepacked>(
        gate_up_scale_bf16, e64, gu_rows, row_in_exp, num_groups);
    const __nv_bfloat16* sc1_ptr = dev_scale_row_ptr<kRepacked>(
        gate_up_scale_bf16, e64, gu_rows, row_in_exp + 8, num_groups);

    if (count <= 8) {
        float total[1][4];
        dev_w4a16_kloop_gate_up<1, kRetainL2, kRepacked>(
            routed_in_bf16, s_tok_ids, w0_ptr, w1_ptr, sc0_ptr, sc1_ptr,
            smem_stage.s_x, moe_hidden_size, num_groups, count, tid, g, t, total);
        dev_gate_up_epilogue64<1, kTileM + 1>(
            total, smem_stage.epi.s_up, smem_stage.epi.s_act, sorted_act_bf16,
            moe_intermediate_size, tile_row_base, start, count, swiglu_limit,
            tid, is_up, sub_warp, g, t);
    } else if (count <= 16) {
        float total[2][4];
        dev_w4a16_kloop_gate_up<2, kRetainL2, kRepacked>(
            routed_in_bf16, s_tok_ids, w0_ptr, w1_ptr, sc0_ptr, sc1_ptr,
            smem_stage.s_x, moe_hidden_size, num_groups, count, tid, g, t, total);
        dev_gate_up_epilogue64<2, kTileM + 1>(
            total, smem_stage.epi.s_up, smem_stage.epi.s_act, sorted_act_bf16,
            moe_intermediate_size, tile_row_base, start, count, swiglu_limit,
            tid, is_up, sub_warp, g, t);
    } else if constexpr (kTileM >= 32) {
        float total[4][4];
        dev_w4a16_kloop_gate_up<4, kRetainL2, kRepacked>(
            routed_in_bf16, s_tok_ids, w0_ptr, w1_ptr, sc0_ptr, sc1_ptr,
            smem_stage.s_x, moe_hidden_size, num_groups, count, tid, g, t, total);
        dev_gate_up_epilogue64<4, kTileM + 1>(
            total, smem_stage.epi.s_up, smem_stage.epi.s_act, sorted_act_bf16,
            moe_intermediate_size, tile_row_base, start, count, swiglu_limit,
            tid, is_up, sub_warp, g, t);
    }
}

// Single-buffered cp.async W4A16 TC K-loop for down_proj (128 rows/CTA, <= 32 tokens/tile).
template <int kNTiles, bool kRetainL2, bool kRepacked>
__device__ __forceinline__ void dev_w4a16_kloop_down(
    const __nv_bfloat16* __restrict__ sorted_act_bf16,
    const uint4* __restrict__ w0_ptr,
    const uint4* __restrict__ w1_ptr,
    const __nv_bfloat16* __restrict__ sc0_ptr,
    const __nv_bfloat16* __restrict__ sc1_ptr,
    uint4 (*s_x)[16],
    int moe_intermediate_size,
    int num_groups,
    int start,
    int count,
    int tid,
    int g,
    int t,
    float (&total)[kNTiles][4]) noexcept {
    #pragma unroll
    for (int h = 0; h < kNTiles; ++h) {
        total[h][0] = 0.0f;
        total[h][1] = 0.0f;
        total[h][2] = 0.0f;
        total[h][3] = 0.0f;
    }

    constexpr int kScStep = dev_scale_step<kRepacked>();
    const int active_u4 = count << 4;
    const int padded_u4 = (kNTiles * 8) << 4;

    #pragma unroll 1
    for (int grp = 0; grp < num_groups; ++grp) {
        const int grp_k_base = grp << 7;
        const int load_limit = (grp == 0) ? padded_u4 : active_u4;
        for (int idx = tid; idx < load_limit; idx += 256) {
            const int col = idx >> 4;
            const int u4_idx = idx & 15;
            const int x_t = u4_idx >> 2;
            const int x_w = u4_idx & 3;
            const int su4 = ((x_w ^ (col & 1)) << 2) | x_t;
            const bool valid = (col < count);
            const uint4* src = reinterpret_cast<const uint4*>(
                sorted_act_bf16 +
                static_cast<int64_t>(start + (valid ? col : 0)) *
                    static_cast<int64_t>(moe_intermediate_size) +
                grp_k_base);
            dev_cp_async16_z(&s_x[col][su4], src + u4_idx, valid);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        const uint4 w0_u4 = dev_ld_w_u4<kRetainL2>(w0_ptr + grp * 4 + t);
        const uint4 w1_u4 = dev_ld_w_u4<kRetainL2>(w1_ptr + grp * 4 + t);
        const float s0 = __bfloat162float(__ldg(sc0_ptr + grp * kScStep));
        const float s1 = __bfloat162float(__ldg(sc1_ptr + grp * kScStep));

        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        dev_w4a16_mma_group_accum<kNTiles, kRepacked>(w0_u4, w1_u4, s0, s1, s_x, g, t, total);

        if (grp + 1 < num_groups) {
            __syncthreads();
        }
    }
}

template <int kNTiles, typename OutT>
__device__ __forceinline__ void dev_down_epilogue(
    float (&total)[kNTiles][4],
    const float* __restrict__ s_w,
    OutT (*s_out)[128],
    OutT* __restrict__ down_partials,
    int moe_hidden_size,
    int tile_h_base,
    int start,
    int count,
    int tid,
    int warp_id,
    int g,
    int t) noexcept {
    // Ensure all warps finished reading s_x before reusing the SMEM union for s_out.
    __syncthreads();

    const int r0 = warp_id * 16 + g;
    const int r1 = r0 + 8;

    constexpr int kPasses = (kNTiles > 2) ? 2 : 1;
    #pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int h_begin = pass * 2;
        const int h_end = (h_begin + 2 < kNTiles) ? (h_begin + 2) : kNTiles;
        const int pass_col_base = pass * 16;
        const int pass_cols = min(16, max(0, count - pass_col_base));
        if (pass_cols <= 0) {
            break;
        }

        #pragma unroll
        for (int h = h_begin; h < h_end; ++h) {
            const int c0 = h * 8 + 2 * t;
            const int c1 = c0 + 1;
            const int lc0 = c0 - pass_col_base;
            const int lc1 = c1 - pass_col_base;
            if (c0 < count) {
                const float w0 = s_w[c0];
                if constexpr (std::is_same_v<OutT, float>) {
                    s_out[lc0][r0] = w0 * total[h][0];
                    s_out[lc0][r1] = w0 * total[h][2];
                } else {
                    s_out[lc0][r0] = __float2bfloat16_rn(w0 * total[h][0]);
                    s_out[lc0][r1] = __float2bfloat16_rn(w0 * total[h][2]);
                }
            }
            if (c1 < count) {
                const float w1 = s_w[c1];
                if constexpr (std::is_same_v<OutT, float>) {
                    s_out[lc1][r0] = w1 * total[h][1];
                    s_out[lc1][r1] = w1 * total[h][3];
                } else {
                    s_out[lc1][r0] = __float2bfloat16_rn(w1 * total[h][1]);
                    s_out[lc1][r1] = __float2bfloat16_rn(w1 * total[h][3]);
                }
            }
        }
        __syncthreads();
        if (pass == kPasses - 1 || (pass_col_base + 16 >= count)) {
            q4::engine::pdl_trigger_launch();
        }

        if constexpr (std::is_same_v<OutT, float>) {
            const int total_f4 = pass_cols * 32;
            for (int idx = tid; idx < total_f4; idx += 256) {
                const int lc = idx >> 5;
                const int f4_col = idx & 31;
                float4* dst = reinterpret_cast<float4*>(
                    down_partials +
                    static_cast<int64_t>(start + pass_col_base + lc) *
                        static_cast<int64_t>(moe_hidden_size) +
                    tile_h_base);
                dst[f4_col] = reinterpret_cast<const float4*>(s_out[lc])[f4_col];
            }
        } else {
            const int total_u4 = pass_cols * 16;
            for (int idx = tid; idx < total_u4; idx += 256) {
                const int lc = idx >> 4;
                const int u4_col = idx & 15;
                uint4* dst = reinterpret_cast<uint4*>(
                    down_partials +
                    static_cast<int64_t>(start + pass_col_base + lc) *
                        static_cast<int64_t>(moe_hidden_size) +
                    tile_h_base);
                dst[u4_col] = reinterpret_cast<const uint4*>(s_out[lc])[u4_col];
            }
        }
        if (pass + 1 < kPasses) {
            __syncthreads();
        }
    }
}

template <int kTileM, bool kRetainL2, bool kRepacked, typename OutT>
__global__ void __launch_bounds__(256, (kTileM <= 16) ? 3 : 2) hy41_moe_grouped_down_tc_kernel(
    const __nv_bfloat16* __restrict__ sorted_act_bf16,
    const int32_t* __restrict__ down_packed,
    const __nv_bfloat16* __restrict__ down_scale_bf16,
    const int32_t* __restrict__ num_tiles_ptr,
    const Hy41MoeTile* __restrict__ tiles,
    const float* __restrict__ sorted_weights,
    OutT* __restrict__ down_partials,
    int moe_hidden_size,
    int moe_intermediate_size) {
    q4::engine::pdl_wait_primary();

    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= ld_global_ca_i32(num_tiles_ptr)) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const uint4 raw_tile = ld_global_ca_u4(reinterpret_cast<const uint4*>(tiles) + tile_idx);
    const int expert_id = static_cast<int>(raw_tile.x);
    const int start = static_cast<int>(raw_tile.y);
    const int count = static_cast<int>(raw_tile.z);

    __shared__ float s_w[kTileM];
    __shared__ __align__(16) union {
        uint4 s_x[kTileM][16];
        OutT s_out[16][128];
    } smem_stage;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < count) {
        s_w[tid] = ld_global_ca_f32(sorted_weights + start + tid);
    }
    __syncthreads();

    const int tile_h_base = static_cast<int>(blockIdx.x) * 128;
    const int num_groups = moe_intermediate_size >> 7;
    const bool can_v8_sparse =
        (raw_tile.w == 0u) &&
        (count <= 4) &&
        ((num_groups & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(down_packed) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(sorted_act_bf16) & 31u) == 0u);

    if (can_v8_sparse) {
        dev_grouped_down_sparse_v8<kRepacked, OutT>(
            sorted_act_bf16, down_packed, down_scale_bf16,
            s_w, smem_stage.s_out, down_partials,
            expert_id, tile_h_base, start, count,
            moe_hidden_size, moe_intermediate_size);
        return;
    }

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int64_t u4_stride = static_cast<int64_t>(moe_intermediate_size >> 5);
    const int64_t e64 = static_cast<int64_t>(expert_id);
    const int row_in_exp = tile_h_base + warp_id * 16 + g;
    const int64_t row0 = e64 * static_cast<int64_t>(moe_hidden_size) + row_in_exp;

    const uint4* packed_u4 = reinterpret_cast<const uint4*>(down_packed);
    const uint4* w0_ptr = packed_u4 + row0 * u4_stride;
    const uint4* w1_ptr = packed_u4 + (row0 + 8) * u4_stride;
    const __nv_bfloat16* sc0_ptr = dev_scale_row_ptr<kRepacked>(
        down_scale_bf16, e64, moe_hidden_size, row_in_exp, num_groups);
    const __nv_bfloat16* sc1_ptr = dev_scale_row_ptr<kRepacked>(
        down_scale_bf16, e64, moe_hidden_size, row_in_exp + 8, num_groups);

    if (count <= 8) {
        float total[1][4];
        dev_w4a16_kloop_down<1, kRetainL2, kRepacked>(
            sorted_act_bf16, w0_ptr, w1_ptr, sc0_ptr, sc1_ptr,
            smem_stage.s_x, moe_intermediate_size, num_groups, start, count, tid, g, t, total);
        dev_down_epilogue<1, OutT>(
            total, s_w, smem_stage.s_out, down_partials,
            moe_hidden_size, tile_h_base, start, count, tid, warp_id, g, t);
    } else if (count <= 16) {
        float total[2][4];
        dev_w4a16_kloop_down<2, kRetainL2, kRepacked>(
            sorted_act_bf16, w0_ptr, w1_ptr, sc0_ptr, sc1_ptr,
            smem_stage.s_x, moe_intermediate_size, num_groups, start, count, tid, g, t, total);
        dev_down_epilogue<2, OutT>(
            total, s_w, smem_stage.s_out, down_partials,
            moe_hidden_size, tile_h_base, start, count, tid, warp_id, g, t);
    } else if constexpr (kTileM >= 32) {
        float total[4][4];
        dev_w4a16_kloop_down<4, kRetainL2, kRepacked>(
            sorted_act_bf16, w0_ptr, w1_ptr, sc0_ptr, sc1_ptr,
            smem_stage.s_x, moe_intermediate_size, num_groups, start, count, tid, g, t, total);
        dev_down_epilogue<4, OutT>(
            total, s_w, smem_stage.s_out, down_partials,
            moe_hidden_size, tile_h_base, start, count, tid, warp_id, g, t);
    }
}

// ============================================================================
// 4b. High-Throughput Prefill W4A16 TC Kernels (kTileM = 64, 64-pair / 128-row)
//     - gate_up_tc64: 64 pairs x up to 64 tokens (4 gate + 4 up warps, ZERO
//       redundant weight loads), grid = (I / 64, max_tiles), 2-stage cp.async.ca
//       double-buffered SMEM (32 KiB) + L2-preserving streaming 128B weight
//       prefetch + single-pass epilogue, STACK:0.
//     - down_tc64: 128 rows x up to 64 tokens (8 row warps, ZERO redundant
//       weight loads), grid = (H / 128, max_tiles), 2-stage cp.async.ca
//       double-buffered SMEM (32 KiB) + L2-preserving streaming 128B weight
//       prefetch + single-pass BF16 epilogue, STACK:0.
//     - Fine-grained kNTiles = 1, 2, 4, 6, 8 (8, 16, 32, 48, 64 tokens) with
//       zero-prmt interleaved INT4 unpack, 16-row tiled scales, strict FP32 accum.
// ============================================================================
// Load a pair of 128-bit weight vectors: retain in L2 for multi-tile hot experts so
// sibling tiles hit L2, and evict-first for single-tile cold experts to avoid L2 thrash.
__device__ __forceinline__ void dev_ld_w_pair_tc64_u4(
    const uint4* __restrict__ w0_addr,
    const uint4* __restrict__ w1_addr,
    bool l2_keep,
    uint4& w0_out,
    uint4& w1_out) noexcept {
    if (l2_keep) {
        w0_out = ld_na_128b_u4(w0_addr);
        w1_out = ld_na_128b_u4(w1_addr);
    } else {
        w0_out = ld_na_ef_128b_u4(w0_addr);
        w1_out = ld_na_ef_128b_u4(w1_addr);
    }
}

template <int kNTiles, bool kRepacked, bool kDoubleBufX = true>
__device__ __forceinline__ void dev_w4a16_mma_word_step_tc64(
    uint32_t w0_word,
    uint32_t w1_word,
    const uint4 (*s_x)[16],
    int w_idx,
    int g,
    int t,
    float (&gd)[kNTiles][4]) noexcept {
    uint32_t a0_0, a2_0, a0_1, a2_1;
    uint32_t a1_0, a3_0, a1_1, a3_1;
    dev_unpack_int4x8_bf16x2<kRepacked>(w0_word, a0_0, a2_0, a0_1, a2_1);
    dev_unpack_int4x8_bf16x2<kRepacked>(w1_word, a1_0, a3_0, a1_1, a3_1);

    const int su4 = ((w_idx ^ (g & 1)) << 2) | t;
    #pragma unroll
    for (int h = 0; h < kNTiles; ++h) {
        const uint4 xv = s_x[h * 8 + g][su4];
        q4::engine::mma_m16n8k16_bf16_f32(
            gd[h][0], gd[h][1], gd[h][2], gd[h][3],
            a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
        q4::engine::mma_m16n8k16_bf16_f32(
            gd[h][0], gd[h][1], gd[h][2], gd[h][3],
            a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
    }
}

template <int kNTiles, bool kRepacked>
__device__ __forceinline__ void dev_w4a16_mma_group_accum_tc64(
    uint4 w0_u4,
    uint4 w1_u4,
    __nv_bfloat162 s01,
    const uint4 (*s_x)[16],
    int g,
    int t,
    float (&total)[kNTiles][4]) noexcept {
    if constexpr (kNTiles <= 4) {
        // Single pass unpacks each INT4 weight word once across all N-tiles (up to 32 tokens).
        float gd[kNTiles][4];
        #pragma unroll
        for (int h = 0; h < kNTiles; ++h) {
            gd[h][0] = 0.0f;
            gd[h][1] = 0.0f;
            gd[h][2] = 0.0f;
            gd[h][3] = 0.0f;
        }
        dev_w4a16_mma_word_step_tc64<kNTiles, kRepacked>(w0_u4.x, w1_u4.x, s_x, 0, g, t, gd);
        asm volatile("" : "+r"(w0_u4.y), "+r"(w1_u4.y));
        dev_w4a16_mma_word_step_tc64<kNTiles, kRepacked>(w0_u4.y, w1_u4.y, s_x, 1, g, t, gd);
        asm volatile("" : "+r"(w0_u4.z), "+r"(w1_u4.z));
        dev_w4a16_mma_word_step_tc64<kNTiles, kRepacked>(w0_u4.z, w1_u4.z, s_x, 2, g, t, gd);
        asm volatile("" : "+r"(w0_u4.w), "+r"(w1_u4.w));
        dev_w4a16_mma_word_step_tc64<kNTiles, kRepacked>(w0_u4.w, w1_u4.w, s_x, 3, g, t, gd);
        const float2 sf = __bfloat1622float2(s01);
        #pragma unroll
        for (int h = 0; h < kNTiles; ++h) {
            total[h][0] = fmaf(gd[h][0], sf.x, total[h][0]);
            total[h][1] = fmaf(gd[h][1], sf.x, total[h][1]);
            total[h][2] = fmaf(gd[h][2], sf.y, total[h][2]);
            total[h][3] = fmaf(gd[h][3], sf.y, total[h][3]);
        }
    } else {
        // Use 3-N-tile chunks for kNTiles=6 (1.5x fewer unpacks) and 2-N-tile chunks for
        // kNTiles=8 so peak registers stay <= 128 for 2 CTAs/SM with zero spills.
        constexpr int kChunkTiles = (kNTiles == 6) ? 3 : 2;
        static_assert((kNTiles % kChunkTiles) == 0, "kNTiles > 4 must divide evenly by kChunkTiles");
        constexpr int kChunks = kNTiles / kChunkTiles;
        #pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            if (ch > 0) {
                asm volatile("" : "+r"(w0_u4.x), "+r"(w0_u4.y), "+r"(w0_u4.z), "+r"(w0_u4.w),
                                  "+r"(w1_u4.x), "+r"(w1_u4.y), "+r"(w1_u4.z), "+r"(w1_u4.w));
            }
            float gd[kChunkTiles][4];
            #pragma unroll
            for (int h = 0; h < kChunkTiles; ++h) {
                gd[h][0] = 0.0f;
                gd[h][1] = 0.0f;
                gd[h][2] = 0.0f;
                gd[h][3] = 0.0f;
            }
            const uint4 (*s_x_ch)[16] = &s_x[ch * (kChunkTiles * 8)];
            dev_w4a16_mma_word_step_tc64<kChunkTiles, kRepacked, false>(
                w0_u4.x, w1_u4.x, s_x_ch, 0, g, t, gd);
            asm volatile("" : "+r"(w0_u4.y), "+r"(w1_u4.y));
            dev_w4a16_mma_word_step_tc64<kChunkTiles, kRepacked, false>(
                w0_u4.y, w1_u4.y, s_x_ch, 1, g, t, gd);
            asm volatile("" : "+r"(w0_u4.z), "+r"(w1_u4.z));
            dev_w4a16_mma_word_step_tc64<kChunkTiles, kRepacked, false>(
                w0_u4.z, w1_u4.z, s_x_ch, 2, g, t, gd);
            asm volatile("" : "+r"(w0_u4.w), "+r"(w1_u4.w));
            dev_w4a16_mma_word_step_tc64<kChunkTiles, kRepacked, false>(
                w0_u4.w, w1_u4.w, s_x_ch, 3, g, t, gd);
            uint32_t s01_u = dev_bf162_to_u32(s01);
            asm volatile("" : "+r"(s01_u));
            const float2 sf = __bfloat1622float2(dev_u32_to_bf162(s01_u));
            #pragma unroll
            for (int h = 0; h < kChunkTiles; ++h) {
                const int dst = ch * kChunkTiles + h;
                total[dst][0] = fmaf(gd[h][0], sf.x, total[dst][0]);
                total[dst][1] = fmaf(gd[h][1], sf.x, total[dst][1]);
                total[dst][2] = fmaf(gd[h][2], sf.y, total[dst][2]);
                total[dst][3] = fmaf(gd[h][3], sf.y, total[dst][3]);
            }
            if constexpr (kChunkTiles == 3) {
                asm volatile("" : "+f"(total[ch * kChunkTiles + 0][0]),
                                  "+f"(total[ch * kChunkTiles + 1][0]),
                                  "+f"(total[ch * kChunkTiles + 2][0]));
            } else {
                asm volatile("" : "+f"(total[ch * kChunkTiles + 0][0]),
                                  "+f"(total[ch * kChunkTiles + 1][0]));
            }
        }
    }
}

template <int kNTiles, bool kRepacked>
__device__ __forceinline__ void dev_w4a16_kloop_tc64_gate_up(
    const __nv_bfloat16* __restrict__ routed_in_bf16,
    const int32_t* __restrict__ s_tok_ids,
    const uint4* __restrict__ w0_ptr,
    const __nv_bfloat16* __restrict__ sc0_ptr,
    uint4 (*s_x)[64][16],
    int moe_hidden_size,
    int count,
    bool l2_keep,
    float (&total)[kNTiles][4]) noexcept {
    #pragma unroll
    for (int h = 0; h < kNTiles; ++h) {
        total[h][0] = 0.0f;
        total[h][1] = 0.0f;
        total[h][2] = 0.0f;
        total[h][3] = 0.0f;
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int num_groups = moe_hidden_size >> 7;
    const int sc_row8_off = kRepacked ? 8 : (num_groups << 3);
    constexpr int kScStep = dev_scale_step<kRepacked>();
    constexpr int kLoadIters = (kNTiles + 1) / 2;

    auto issue_x_stage = [&](int stage, int grp) {
        int tid_x;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid_x));
        const int col0 = tid_x >> 4;
        const int u4_idx = tid_x & 15;
        const int su4 = (((u4_idx & 3) ^ (col0 & 1)) << 2) | (u4_idx >> 2);
        const int x_u4_stride = moe_hidden_size >> 3;
        const uint4* x_grp =
            reinterpret_cast<const uint4*>(routed_in_bf16) + (grp << 4) + u4_idx;
        #pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int col = col0 + it * 16;
            if (col < kNTiles * 8) {
                if (col < count) {
                    const int64_t tok_off =
                        static_cast<int64_t>(s_tok_ids[col]) * static_cast<int64_t>(x_u4_stride);
                    dev_cp_async16_ca_z(&s_x[stage][col][su4], x_grp + tok_off, true);
                } else if (grp < 2) {
                    dev_cp_async16_ca_z(&s_x[stage][col][su4], routed_in_bf16, false);
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const uint4* wg = w0_ptr + t;
    const __nv_bfloat16* scg = sc0_ptr;

    issue_x_stage(0, 0);
    uint4 w0_u4, w1_u4;
    dev_ld_w_pair_tc64_u4(wg, wg + (moe_hidden_size >> 2), l2_keep, w0_u4, w1_u4);
    __nv_bfloat162 s01 = __halves2bfloat162(__ldg(scg), __ldg(scg + sc_row8_off));
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    #pragma unroll 1
    for (int grp = 0; grp < num_groups; ++grp) {
        const int cur = grp & 1;
        const int nxt = cur ^ 1;
        uint4 nw0{0, 0, 0, 0}, nw1{0, 0, 0, 0};
        __nv_bfloat162 ns01{};
        if (grp + 1 < num_groups) {
            issue_x_stage(nxt, grp + 1);
            wg += 4;
            scg += kScStep;
            dev_ld_w_pair_tc64_u4(wg, wg + (moe_hidden_size >> 2), l2_keep, nw0, nw1);
            ns01 = __halves2bfloat162(__ldg(scg), __ldg(scg + sc_row8_off));
        }

        dev_w4a16_mma_group_accum_tc64<kNTiles, kRepacked>(
            w0_u4, w1_u4, s01, s_x[cur], g, t, total);

        w0_u4 = nw0;
        w1_u4 = nw1;
        s01 = ns01;

        if (grp + 1 < num_groups) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }
}

template <int kNTiles>
__device__ __forceinline__ void dev_gate_up_epilogue_tc64(
    float (&total)[kNTiles][4],
    float (&s_up)[64][65],
    __nv_bfloat16 (*s_act)[72],
    const Hy41MoeTile* __restrict__ tiles,
    __nv_bfloat16* __restrict__ sorted_act_bf16,
    int moe_intermediate_size,
    int count,
    float swiglu_limit) noexcept {
    __syncthreads();

    int tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
    const int tile_row_base = static_cast<int>(blockIdx.x) * 64;
    const int start = ld_global_ca_i32(&tiles[static_cast<int>(blockIdx.y)].start);
    const int warp_id = tid >> 5;
    const int is_up = warp_id >> 2;
    const int sub_warp = warp_id & 3;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int r0 = sub_warp * 16 + g;
    const int r1 = r0 + 8;

    if (is_up) {
        #pragma unroll
        for (int h = 0; h < kNTiles; ++h) {
            const int c0 = h * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < count) {
                s_up[r0][c0] = total[h][0];
                s_up[r1][c0] = total[h][2];
            }
            if (c1 < count) {
                s_up[r0][c1] = total[h][1];
                s_up[r1][c1] = total[h][3];
            }
        }
    }
    __syncthreads();

    if (!is_up) {
        #pragma unroll
        for (int h = 0; h < kNTiles; ++h) {
            const int c0 = h * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < count) {
                s_act[c0][r0] = __float2bfloat16_rn(
                    dev_clamped_swiglu_f32(total[h][0], s_up[r0][c0], swiglu_limit));
                s_act[c0][r1] = __float2bfloat16_rn(
                    dev_clamped_swiglu_f32(total[h][2], s_up[r1][c0], swiglu_limit));
            }
            if (c1 < count) {
                s_act[c1][r0] = __float2bfloat16_rn(
                    dev_clamped_swiglu_f32(total[h][1], s_up[r0][c1], swiglu_limit));
                s_act[c1][r1] = __float2bfloat16_rn(
                    dev_clamped_swiglu_f32(total[h][3], s_up[r1][c1], swiglu_limit));
            }
        }
    }
    __syncthreads();
    q4::engine::pdl_trigger_launch();

    // Coalesced 128-bit stores: 64 BF16 = 8 uint4 (full 128B cache line) per token.
    const int total_u4 = count << 3;
    for (int idx = tid; idx < total_u4; idx += 256) {
        const int col = idx >> 3;
        const int u4_col = idx & 7;
        uint4* dst = reinterpret_cast<uint4*>(
            sorted_act_bf16 +
            static_cast<int64_t>(start + col) * static_cast<int64_t>(moe_intermediate_size) +
            tile_row_base);
        dst[u4_col] = reinterpret_cast<const uint4*>(s_act[col])[u4_col];
    }
}

template <bool kRepacked>
__global__ void __launch_bounds__(256, 2) hy41_moe_grouped_gate_up_tc64_kernel(
    const __nv_bfloat16* __restrict__ routed_in_bf16,
    const int32_t* __restrict__ gate_up_packed,
    const __nv_bfloat16* __restrict__ gate_up_scale_bf16,
    const int32_t* __restrict__ num_tiles_ptr,
    const Hy41MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ sorted_tok_ids,
    __nv_bfloat16* __restrict__ sorted_act_bf16,
    int moe_hidden_size,
    int moe_intermediate_size,
    float swiglu_limit,
    bool enable_l2_keep) {
    q4::engine::pdl_wait_primary();

    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= ld_global_ca_i32(num_tiles_ptr)) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const uint4 raw_tile = ld_global_ca_u4(reinterpret_cast<const uint4*>(tiles) + tile_idx);
    const int expert_id = static_cast<int>(raw_tile.x);
    const int start = static_cast<int>(raw_tile.y);
    const int count = static_cast<int>(raw_tile.z);
    const bool use_l2_keep = (raw_tile.w != 0u) && enable_l2_keep;

    __shared__ int32_t s_tok_ids[64];
    __shared__ __align__(16) union {
        uint4 s_x[2][64][16];
        struct {
            float s_up[64][65];
            // Padded by 8 BF16 (16 bytes) per row to avoid 4-way shared memory bank
            // conflicts while keeping 16-byte alignment for vectorized stores.
            __nv_bfloat16 s_act[64][72];
        } epi;
    } smem_stage;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < count) {
        s_tok_ids[tid] = ld_global_ca_i32(sorted_tok_ids + start + tid);
    }
    __syncthreads();

    const int tile_row_base = static_cast<int>(blockIdx.x) * 64;
    const int num_groups = moe_hidden_size >> 7;
    const bool can_v8_sparse =
        (raw_tile.w == 0u) &&
        (count <= 4) &&
        ((num_groups & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate_up_packed) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(routed_in_bf16) & 31u) == 0u);

    if (can_v8_sparse) {
        dev_grouped_gate_up_sparse_v8<kRepacked, 72>(
            routed_in_bf16, s_tok_ids, gate_up_packed, gate_up_scale_bf16,
            smem_stage.epi.s_act, sorted_act_bf16,
            expert_id, tile_row_base, start, count,
            moe_hidden_size, moe_intermediate_size, swiglu_limit, tid);
        return;
    }

    const int warp_id = tid >> 5;
    const int is_up = warp_id >> 2;
    const int sub_warp = warp_id & 3;
    const int g = (tid & 31) >> 2;

    const int u4_stride = moe_hidden_size >> 5;
    const int gu_rows = 2 * moe_intermediate_size;
    const int64_t e64 = static_cast<int64_t>(expert_id);
    const int row_in_exp = is_up * moe_intermediate_size + tile_row_base + sub_warp * 16 + g;
    const int64_t row0 = e64 * static_cast<int64_t>(gu_rows) + row_in_exp;

    const uint4* w0_ptr =
        reinterpret_cast<const uint4*>(gate_up_packed) + row0 * static_cast<int64_t>(u4_stride);
    const __nv_bfloat16* sc0_ptr = dev_scale_row_ptr<kRepacked>(
        gate_up_scale_bf16, e64, gu_rows, row_in_exp, num_groups);

    if (count <= 8) {
        float total[1][4];
        dev_w4a16_kloop_tc64_gate_up<1, kRepacked>(
            routed_in_bf16, s_tok_ids, w0_ptr, sc0_ptr,
            smem_stage.s_x, moe_hidden_size, count, use_l2_keep, total);
        dev_gate_up_epilogue_tc64<1>(
            total, smem_stage.epi.s_up, smem_stage.epi.s_act, tiles, sorted_act_bf16,
            moe_intermediate_size, count, swiglu_limit);
    } else if (count <= 16) {
        float total[2][4];
        dev_w4a16_kloop_tc64_gate_up<2, kRepacked>(
            routed_in_bf16, s_tok_ids, w0_ptr, sc0_ptr,
            smem_stage.s_x, moe_hidden_size, count, use_l2_keep, total);
        dev_gate_up_epilogue_tc64<2>(
            total, smem_stage.epi.s_up, smem_stage.epi.s_act, tiles, sorted_act_bf16,
            moe_intermediate_size, count, swiglu_limit);
    } else if (count <= 32) {
        float total[4][4];
        dev_w4a16_kloop_tc64_gate_up<4, kRepacked>(
            routed_in_bf16, s_tok_ids, w0_ptr, sc0_ptr,
            smem_stage.s_x, moe_hidden_size, count, use_l2_keep, total);
        dev_gate_up_epilogue_tc64<4>(
            total, smem_stage.epi.s_up, smem_stage.epi.s_act, tiles, sorted_act_bf16,
            moe_intermediate_size, count, swiglu_limit);
    } else if (count <= 48) {
        float total[6][4];
        dev_w4a16_kloop_tc64_gate_up<6, kRepacked>(
            routed_in_bf16, s_tok_ids, w0_ptr, sc0_ptr,
            smem_stage.s_x, moe_hidden_size, count, use_l2_keep, total);
        dev_gate_up_epilogue_tc64<6>(
            total, smem_stage.epi.s_up, smem_stage.epi.s_act, tiles, sorted_act_bf16,
            moe_intermediate_size, count, swiglu_limit);
    } else {
        float total[8][4];
        dev_w4a16_kloop_tc64_gate_up<8, kRepacked>(
            routed_in_bf16, s_tok_ids, w0_ptr, sc0_ptr,
            smem_stage.s_x, moe_hidden_size, count, use_l2_keep, total);
        dev_gate_up_epilogue_tc64<8>(
            total, smem_stage.epi.s_up, smem_stage.epi.s_act, tiles, sorted_act_bf16,
            moe_intermediate_size, count, swiglu_limit);
    }
}

template <int kNTiles, bool kRepacked>
__device__ __forceinline__ void dev_w4a16_kloop_tc64_down(
    const __nv_bfloat16* __restrict__ sorted_act_bf16,
    int start,
    const uint4* __restrict__ w0_ptr,
    const __nv_bfloat16* __restrict__ sc0_ptr,
    uint4 (*s_x)[64][16],
    int moe_intermediate_size,
    int count,
    bool l2_keep,
    float (&total)[kNTiles][4]) noexcept {
    #pragma unroll
    for (int h = 0; h < kNTiles; ++h) {
        total[h][0] = 0.0f;
        total[h][1] = 0.0f;
        total[h][2] = 0.0f;
        total[h][3] = 0.0f;
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int num_groups = moe_intermediate_size >> 7;
    const int sc_row8_off = kRepacked ? 8 : (num_groups << 3);
    constexpr int kScStep = dev_scale_step<kRepacked>();
    constexpr int kLoadIters = (kNTiles + 1) / 2;

    // Hoist the tile's starting row offset out of the K-group loop.
    const uint4* x_tile_u4 = reinterpret_cast<const uint4*>(
        sorted_act_bf16 +
        static_cast<int64_t>(start) * static_cast<int64_t>(moe_intermediate_size));

    auto issue_x_stage = [&](int stage, int grp) {
        int tid_x;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid_x));
        const int col0 = tid_x >> 4;
        const int u4_idx = tid_x & 15;
        const int su4 = (((u4_idx & 3) ^ (col0 & 1)) << 2) | (u4_idx >> 2);
        const int x_u4_stride = moe_intermediate_size >> 3;
        const uint4* x_grp = x_tile_u4 + (grp << 4) + u4_idx;
        #pragma unroll
        for (int it = 0; it < kLoadIters; ++it) {
            const int col = col0 + it * 16;
            if (col < kNTiles * 8) {
                if (col < count) {
                    const int64_t tok_off =
                        static_cast<int64_t>(col) * static_cast<int64_t>(x_u4_stride);
                    dev_cp_async16_ca_z(&s_x[stage][col][su4], x_grp + tok_off, true);
                } else if (grp < 2) {
                    dev_cp_async16_ca_z(&s_x[stage][col][su4], x_tile_u4, false);
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const uint4* wg = w0_ptr + t;
    const __nv_bfloat16* scg = sc0_ptr;

    issue_x_stage(0, 0);
    uint4 w0_u4, w1_u4;
    dev_ld_w_pair_tc64_u4(wg, wg + (moe_intermediate_size >> 2), l2_keep, w0_u4, w1_u4);
    __nv_bfloat162 s01 = __halves2bfloat162(__ldg(scg), __ldg(scg + sc_row8_off));
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    #pragma unroll 1
    for (int grp = 0; grp < num_groups; ++grp) {
        const int cur = grp & 1;
        const int nxt = cur ^ 1;
        uint4 nw0{0, 0, 0, 0}, nw1{0, 0, 0, 0};
        __nv_bfloat162 ns01{};
        if (grp + 1 < num_groups) {
            issue_x_stage(nxt, grp + 1);
            wg += 4;
            scg += kScStep;
            dev_ld_w_pair_tc64_u4(wg, wg + (moe_intermediate_size >> 2), l2_keep, nw0, nw1);
            ns01 = __halves2bfloat162(__ldg(scg), __ldg(scg + sc_row8_off));
        }

        dev_w4a16_mma_group_accum_tc64<kNTiles, kRepacked>(
            w0_u4, w1_u4, s01, s_x[cur], g, t, total);

        w0_u4 = nw0;
        w1_u4 = nw1;
        s01 = ns01;

        if (grp + 1 < num_groups) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }
}

template <int kNTiles, typename OutT>
__device__ __forceinline__ void dev_down_epilogue_tc64(
    float (&total)[kNTiles][4],
    const float* __restrict__ s_w,
    OutT (*s_out)[128],
    const Hy41MoeTile* __restrict__ tiles,
    OutT* __restrict__ down_partials,
    int moe_hidden_size,
    int count) noexcept {
    __syncthreads();

    int tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
    const int tile_h_base = static_cast<int>(blockIdx.x) * 128;
    const int start = ld_global_ca_i32(&tiles[static_cast<int>(blockIdx.y)].start);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int r0 = warp_id * 16 + g;
    const int r1 = r0 + 8;

    // BF16 output stages all 64 tokens x 128 rows in 16 KiB (single pass);
    // FP32 output stages up to 32 tokens x 128 rows in 16 KiB (1 or 2 passes).
    constexpr int kPassCols = std::is_same_v<OutT, float> ? 32 : 64;
    constexpr int kPassNTiles = kPassCols / 8;
    constexpr int kPasses = (kNTiles + kPassNTiles - 1) / kPassNTiles;

    #pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int h_begin = pass * kPassNTiles;
        const int h_end = (h_begin + kPassNTiles < kNTiles) ? (h_begin + kPassNTiles) : kNTiles;
        const int pass_col_base = pass * kPassCols;
        const int pass_cols = min(kPassCols, max(0, count - pass_col_base));
        if (pass_cols <= 0) {
            break;
        }

        #pragma unroll
        for (int h = h_begin; h < h_end; ++h) {
            const int c0 = h * 8 + 2 * t;
            const int c1 = c0 + 1;
            const int lc0 = c0 - pass_col_base;
            const int lc1 = c1 - pass_col_base;
            if (c0 < count) {
                const float w0 = s_w[c0];
                if constexpr (std::is_same_v<OutT, float>) {
                    s_out[lc0][r0] = w0 * total[h][0];
                    s_out[lc0][r1] = w0 * total[h][2];
                } else {
                    s_out[lc0][r0] = __float2bfloat16_rn(w0 * total[h][0]);
                    s_out[lc0][r1] = __float2bfloat16_rn(w0 * total[h][2]);
                }
            }
            if (c1 < count) {
                const float w1 = s_w[c1];
                if constexpr (std::is_same_v<OutT, float>) {
                    s_out[lc1][r0] = w1 * total[h][1];
                    s_out[lc1][r1] = w1 * total[h][3];
                } else {
                    s_out[lc1][r0] = __float2bfloat16_rn(w1 * total[h][1]);
                    s_out[lc1][r1] = __float2bfloat16_rn(w1 * total[h][3]);
                }
            }
        }
        __syncthreads();
        if (pass == kPasses - 1 || (pass_col_base + kPassCols >= count)) {
            q4::engine::pdl_trigger_launch();
        }

        if constexpr (std::is_same_v<OutT, float>) {
            // 128 floats = 32 float4 per token.
            const int total_f4 = pass_cols << 5;
            for (int idx = tid; idx < total_f4; idx += 256) {
                const int lc = idx >> 5;
                const int f4_col = idx & 31;
                float4* dst = reinterpret_cast<float4*>(
                    down_partials +
                    static_cast<int64_t>(start + pass_col_base + lc) *
                        static_cast<int64_t>(moe_hidden_size) +
                    tile_h_base);
                dst[f4_col] = reinterpret_cast<const float4*>(s_out[lc])[f4_col];
            }
        } else {
            // 128 BF16 = 16 uint4 (2 full 128B cache lines) per token.
            const int total_u4 = pass_cols << 4;
            for (int idx = tid; idx < total_u4; idx += 256) {
                const int lc = idx >> 4;
                const int u4_col = idx & 15;
                uint4* dst = reinterpret_cast<uint4*>(
                    down_partials +
                    static_cast<int64_t>(start + pass_col_base + lc) *
                        static_cast<int64_t>(moe_hidden_size) +
                    tile_h_base);
                dst[u4_col] = reinterpret_cast<const uint4*>(s_out[lc])[u4_col];
            }
        }
        if (pass + 1 < kPasses) {
            __syncthreads();
        }
    }
}

template <bool kRepacked, typename OutT>
__global__ void __launch_bounds__(256, 2) hy41_moe_grouped_down_tc64_kernel(
    const __nv_bfloat16* __restrict__ sorted_act_bf16,
    const int32_t* __restrict__ down_packed,
    const __nv_bfloat16* __restrict__ down_scale_bf16,
    const int32_t* __restrict__ num_tiles_ptr,
    const Hy41MoeTile* __restrict__ tiles,
    const float* __restrict__ sorted_weights,
    OutT* __restrict__ down_partials,
    int moe_hidden_size,
    int moe_intermediate_size,
    bool enable_l2_keep) {
    q4::engine::pdl_wait_primary();

    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= ld_global_ca_i32(num_tiles_ptr)) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const uint4 raw_tile = ld_global_ca_u4(reinterpret_cast<const uint4*>(tiles) + tile_idx);
    const int expert_id = static_cast<int>(raw_tile.x);
    const int start = static_cast<int>(raw_tile.y);
    const int count = static_cast<int>(raw_tile.z);
    const bool use_l2_keep = (raw_tile.w != 0u) && enable_l2_keep;

    constexpr int kOutStageCols = std::is_same_v<OutT, float> ? 32 : 64;
    __shared__ float s_w[64];
    __shared__ __align__(16) union {
        uint4 s_x[2][64][16];
        OutT s_out[kOutStageCols][128];
    } smem_stage;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < count) {
        s_w[tid] = ld_global_ca_f32(sorted_weights + start + tid);
    }
    __syncthreads();

    const int tile_h_base = static_cast<int>(blockIdx.x) * 128;
    const int num_groups = moe_intermediate_size >> 7;
    const bool can_v8_sparse =
        (raw_tile.w == 0u) &&
        (count <= 4) &&
        ((num_groups & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(down_packed) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(sorted_act_bf16) & 31u) == 0u);

    if (can_v8_sparse) {
        dev_grouped_down_sparse_v8<kRepacked, OutT>(
            sorted_act_bf16, down_packed, down_scale_bf16,
            s_w, smem_stage.s_out, down_partials,
            expert_id, tile_h_base, start, count,
            moe_hidden_size, moe_intermediate_size);
        return;
    }

    const int warp_id = tid >> 5; // 0..7 -> 128 output rows/CTA
    const int g = (tid & 31) >> 2;

    const int u4_stride = moe_intermediate_size >> 5;
    const int64_t e64 = static_cast<int64_t>(expert_id);
    const int row_in_exp = tile_h_base + warp_id * 16 + g;
    const int64_t row0 = e64 * static_cast<int64_t>(moe_hidden_size) + row_in_exp;

    const uint4* w0_ptr =
        reinterpret_cast<const uint4*>(down_packed) + row0 * static_cast<int64_t>(u4_stride);
    const __nv_bfloat16* sc0_ptr = dev_scale_row_ptr<kRepacked>(
        down_scale_bf16, e64, moe_hidden_size, row_in_exp, num_groups);

    if (count <= 8) {
        float total[1][4];
        dev_w4a16_kloop_tc64_down<1, kRepacked>(
            sorted_act_bf16, start, w0_ptr, sc0_ptr,
            smem_stage.s_x, moe_intermediate_size, count, use_l2_keep, total);
        dev_down_epilogue_tc64<1, OutT>(
            total, s_w, smem_stage.s_out, tiles, down_partials,
            moe_hidden_size, count);
    } else if (count <= 16) {
        float total[2][4];
        dev_w4a16_kloop_tc64_down<2, kRepacked>(
            sorted_act_bf16, start, w0_ptr, sc0_ptr,
            smem_stage.s_x, moe_intermediate_size, count, use_l2_keep, total);
        dev_down_epilogue_tc64<2, OutT>(
            total, s_w, smem_stage.s_out, tiles, down_partials,
            moe_hidden_size, count);
    } else if (count <= 32) {
        float total[4][4];
        dev_w4a16_kloop_tc64_down<4, kRepacked>(
            sorted_act_bf16, start, w0_ptr, sc0_ptr,
            smem_stage.s_x, moe_intermediate_size, count, use_l2_keep, total);
        dev_down_epilogue_tc64<4, OutT>(
            total, s_w, smem_stage.s_out, tiles, down_partials,
            moe_hidden_size, count);
    } else if (count <= 48) {
        float total[6][4];
        dev_w4a16_kloop_tc64_down<6, kRepacked>(
            sorted_act_bf16, start, w0_ptr, sc0_ptr,
            smem_stage.s_x, moe_intermediate_size, count, use_l2_keep, total);
        dev_down_epilogue_tc64<6, OutT>(
            total, s_w, smem_stage.s_out, tiles, down_partials,
            moe_hidden_size, count);
    } else {
        float total[8][4];
        dev_w4a16_kloop_tc64_down<8, kRepacked>(
            sorted_act_bf16, start, w0_ptr, sc0_ptr,
            smem_stage.s_x, moe_intermediate_size, count, use_l2_keep, total);
        dev_down_epilogue_tc64<8, OutT>(
            total, s_w, smem_stage.s_out, tiles, down_partials,
            moe_hidden_size, count);
    }
}

// ============================================================================
// 5. Deterministic Unpermute-Reduce Kernel (M >= 2, zero atomics, strict FP32)
// ============================================================================

// Single-CTA 96-thread (3-warp) 256-bit streaming specialization for 1536-channel BF16
// partials: each thread reads 16 BF16 elements (32 bytes) per expert with L1-bypass
// evict-first loads, accumulates all top_k partials in FP32, and writes two 128-bit stores.
__global__ void __launch_bounds__(96) hy41_moe_unpermute_reduce_bf16_h1536_v8_kernel(
    const __nv_bfloat16* __restrict__ down_partials,
    const int32_t* __restrict__ inverse_map,
    __nv_bfloat16* __restrict__ out_bf16,
    int top_k) {
    q4::engine::pdl_wait_primary();

    extern __shared__ int32_t s_inv[];

    const int token_idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int64_t slot_base = static_cast<int64_t>(token_idx) * static_cast<int64_t>(top_k);
    for (int s = tid; s < top_k; s += 96) {
        s_inv[s] = ld_global_ca_i32(inverse_map + slot_base + s);
    }
    __syncthreads();

    // 1536 BF16 = 192 uint4 = 96 x 256-bit vectors per partial row.
    constexpr int kRowU4Stride = 192;
    const int col_u4 = tid << 1;
    const uint4* src_base = reinterpret_cast<const uint4*>(down_partials) + col_u4;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    float s8 = 0.0f, s9 = 0.0f, s10 = 0.0f, s11 = 0.0f;
    float s12 = 0.0f, s13 = 0.0f, s14 = 0.0f, s15 = 0.0f;

    #pragma unroll 2
    for (int s = 0; s < top_k; ++s) {
        const int32_t pos = s_inv[s];
        if (pos >= 0) {
            uint4 raw0, raw1;
            ld_na_ef_v8(src_base + static_cast<int64_t>(pos) * kRowU4Stride, raw0, raw1);
            const float2 a0 = __bfloat1622float2(dev_u32_to_bf162(raw0.x));
            const float2 a1 = __bfloat1622float2(dev_u32_to_bf162(raw0.y));
            const float2 a2 = __bfloat1622float2(dev_u32_to_bf162(raw0.z));
            const float2 a3 = __bfloat1622float2(dev_u32_to_bf162(raw0.w));
            const float2 b0 = __bfloat1622float2(dev_u32_to_bf162(raw1.x));
            const float2 b1 = __bfloat1622float2(dev_u32_to_bf162(raw1.y));
            const float2 b2 = __bfloat1622float2(dev_u32_to_bf162(raw1.z));
            const float2 b3 = __bfloat1622float2(dev_u32_to_bf162(raw1.w));
            s0 += a0.x;
            s1 += a0.y;
            s2 += a1.x;
            s3 += a1.y;
            s4 += a2.x;
            s5 += a2.y;
            s6 += a3.x;
            s7 += a3.y;
            s8 += b0.x;
            s9 += b0.y;
            s10 += b1.x;
            s11 += b1.y;
            s12 += b2.x;
            s13 += b2.y;
            s14 += b3.x;
            s15 += b3.y;
        }
    }

    uint4 out0, out1;
    out0.x = dev_bf162_to_u32(__floats2bfloat162_rn(s0, s1));
    out0.y = dev_bf162_to_u32(__floats2bfloat162_rn(s2, s3));
    out0.z = dev_bf162_to_u32(__floats2bfloat162_rn(s4, s5));
    out0.w = dev_bf162_to_u32(__floats2bfloat162_rn(s6, s7));
    out1.x = dev_bf162_to_u32(__floats2bfloat162_rn(s8, s9));
    out1.y = dev_bf162_to_u32(__floats2bfloat162_rn(s10, s11));
    out1.z = dev_bf162_to_u32(__floats2bfloat162_rn(s12, s13));
    out1.w = dev_bf162_to_u32(__floats2bfloat162_rn(s14, s15));

    uint4* dst_u4 =
        reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(token_idx) * 1536) + col_u4;
    dst_u4[0] = out0;
    dst_u4[1] = out1;
}

template <typename PartialT>
__global__ void __launch_bounds__(128) hy41_moe_unpermute_reduce_kernel(
    const PartialT* __restrict__ down_partials,
    const int32_t* __restrict__ inverse_map,
    __nv_bfloat16* __restrict__ out_bf16,
    int moe_hidden_size,
    int top_k) {
    q4::engine::pdl_wait_primary();

    extern __shared__ int32_t s_inv[];

    const int token_idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const int64_t slot_base = static_cast<int64_t>(token_idx) * static_cast<int64_t>(top_k);
    for (int s = tid; s < top_k; s += 128) {
        s_inv[s] = ld_global_ca_i32(inverse_map + slot_base + s);
    }
    __syncthreads();

    if constexpr (std::is_same_v<PartialT, float>) {
        // Each thread accumulates 4 consecutive channels via float4.
        const int vec_col = static_cast<int>(blockIdx.y) * 128 + tid;
        const int num_vec = moe_hidden_size >> 2;
        if (vec_col >= num_vec) {
            return;
        }
        const float4* src_base = reinterpret_cast<const float4*>(down_partials);
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < top_k; ++s) {
            const int32_t pos = s_inv[s];
            if (pos >= 0) {
                const float4 v =
                    ld_global_ca_f4(src_base + static_cast<int64_t>(pos) * num_vec + vec_col);
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
        }
        uint2 packed;
        packed.x = dev_bf162_to_u32(__floats2bfloat162_rn(sum.x, sum.y));
        packed.y = dev_bf162_to_u32(__floats2bfloat162_rn(sum.z, sum.w));
        reinterpret_cast<uint2*>(
            out_bf16 + static_cast<int64_t>(token_idx) * static_cast<int64_t>(moe_hidden_size))
            [vec_col] = packed;
    } else {
        // Each thread accumulates 8 consecutive BF16 channels via uint4 in strict FP32.
        const int vec_col = static_cast<int>(blockIdx.y) * 128 + tid;
        const int num_vec = moe_hidden_size >> 3;
        if (vec_col >= num_vec) {
            return;
        }
        const uint4* src_base = reinterpret_cast<const uint4*>(down_partials);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (int s = 0; s < top_k; ++s) {
            const int32_t pos = s_inv[s];
            if (pos >= 0) {
                const uint4 raw =
                    ld_global_ca_u4(src_base + static_cast<int64_t>(pos) * num_vec + vec_col);
                const float2 a = __bfloat1622float2(dev_u32_to_bf162(raw.x));
                const float2 b = __bfloat1622float2(dev_u32_to_bf162(raw.y));
                const float2 c = __bfloat1622float2(dev_u32_to_bf162(raw.z));
                const float2 d = __bfloat1622float2(dev_u32_to_bf162(raw.w));
                s0 += a.x;
                s1 += a.y;
                s2 += b.x;
                s3 += b.y;
                s4 += c.x;
                s5 += c.y;
                s6 += d.x;
                s7 += d.y;
            }
        }
        uint4 packed;
        packed.x = dev_bf162_to_u32(__floats2bfloat162_rn(s0, s1));
        packed.y = dev_bf162_to_u32(__floats2bfloat162_rn(s2, s3));
        packed.z = dev_bf162_to_u32(__floats2bfloat162_rn(s4, s5));
        packed.w = dev_bf162_to_u32(__floats2bfloat162_rn(s6, s7));
        reinterpret_cast<uint4*>(
            out_bf16 + static_cast<int64_t>(token_idx) * static_cast<int64_t>(moe_hidden_size))
            [vec_col] = packed;
    }
}

// ============================================================================
// 6. General Vectorized Fallback Kernels (unaligned / E > 512 / H_moe > I_moe)
// ============================================================================
__device__ __forceinline__ void dev_load8_inputs_fallback(
    const float* __restrict__ smem_x,
    const __nv_bfloat16* __restrict__ global_x_bf16,
    int base_offset,
    bool use_smem,
    float4& xa,
    float4& xb) noexcept {
    if (use_smem) {
        xa = *reinterpret_cast<const float4*>(smem_x + base_offset);
        xb = *reinterpret_cast<const float4*>(smem_x + base_offset + 4);
    } else {
        const __nv_bfloat16* src = global_x_bf16 + base_offset;
        xa = make_float4(
            __bfloat162float(src[0]), __bfloat162float(src[1]),
            __bfloat162float(src[2]), __bfloat162float(src[3]));
        xb = make_float4(
            __bfloat162float(src[4]), __bfloat162float(src[5]),
            __bfloat162float(src[6]), __bfloat162float(src[7]));
    }
}

template <bool kRepacked>
__global__ void __launch_bounds__(256) hy41_latent_moe_gate_up_fallback_kernel(
    const __nv_bfloat16* __restrict__ routed_in_bf16,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ gate_up_packed,
    const __nv_bfloat16* __restrict__ gate_up_scale_bf16,
    __nv_bfloat16* __restrict__ act_workspace_bf16,
    int moe_hidden_size,
    int moe_intermediate_size,
    int num_experts,
    int top_k,
    float swiglu_limit,
    bool use_smem_in) {
    extern __shared__ float smem_in[];

    const int slot_linear = static_cast<int>(blockIdx.x);
    const int token_idx = slot_linear / top_k;
    const int row_tile_base = static_cast<int>(blockIdx.y) * 16;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int half_warp = lane >> 4;
    const int sublane = lane & 15;

    const int32_t expert_id = topk_indices[slot_linear];
    __nv_bfloat16* act_out_row =
        act_workspace_bf16 +
        static_cast<int64_t>(slot_linear) * static_cast<int64_t>(moe_intermediate_size);

    if (expert_id < 0 || expert_id >= num_experts) {
        if (tid < 16 && (row_tile_base + tid) < moe_intermediate_size) {
            act_out_row[row_tile_base + tid] = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    const __nv_bfloat16* in_row =
        routed_in_bf16 + static_cast<int64_t>(token_idx) * static_cast<int64_t>(moe_hidden_size);
    if (use_smem_in) {
        for (int d = tid; d < moe_hidden_size; d += 256) {
            smem_in[d] = __bfloat162float(in_row[d]);
        }
        __syncthreads();
    }

    const int num_groups = moe_hidden_size >> 7;
    const int64_t packed_stride = static_cast<int64_t>(moe_hidden_size >> 3);
    const int gu_rows = 2 * moe_intermediate_size;
    const int64_t e64 = static_cast<int64_t>(expert_id);
    const int64_t expert_row_base = e64 * static_cast<int64_t>(gu_rows);

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int out_row = row_tile_base + r * 8 + warp_id;
        if (out_row >= moe_intermediate_size) {
            continue;
        }
        const int64_t gate_row = expert_row_base + static_cast<int64_t>(out_row);
        const int64_t up_row = gate_row + static_cast<int64_t>(moe_intermediate_size);

        const int32_t* g_packed_ptr = gate_up_packed + gate_row * packed_stride;
        const int32_t* u_packed_ptr = gate_up_packed + up_row * packed_stride;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int g = half_warp; g < num_groups; g += 2) {
            const int word_offset = (g << 4) + sublane;
            const int x_offset = (g << 7) + (sublane << 3);
            float4 xa, xb;
            dev_load8_inputs_fallback(smem_in, in_row, x_offset, use_smem_in, xa, xb);
            const uint32_t g_word = static_cast<uint32_t>(g_packed_ptr[word_offset]);
            const uint32_t u_word = static_cast<uint32_t>(u_packed_ptr[word_offset]);
            const float g_scale = dev_load_scale_f32<kRepacked>(
                gate_up_scale_bf16, e64, gu_rows, out_row, num_groups, g);
            const float u_scale = dev_load_scale_f32<kRepacked>(
                gate_up_scale_bf16, e64, gu_rows, moe_intermediate_size + out_row, num_groups, g);
            acc_g = fmaf(dev_dot8_int4_f32_t<kRepacked>(g_word, xa, xb), g_scale, acc_g);
            acc_u = fmaf(dev_dot8_int4_f32_t<kRepacked>(u_word, xa, xb), u_scale, acc_u);
        }

        const float gate_val = q4::engine::warp_reduce_sum_f32(acc_g);
        const float up_val = q4::engine::warp_reduce_sum_f32(acc_u);
        if (lane == 0) {
            act_out_row[out_row] =
                __float2bfloat16_rn(dev_clamped_swiglu_f32(gate_val, up_val, swiglu_limit));
        }
    }
}

template <bool kRepacked>
__global__ void __launch_bounds__(128) hy41_latent_moe_down_reduce_fallback_kernel(
    const __nv_bfloat16* __restrict__ act_workspace_bf16,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ down_packed,
    const __nv_bfloat16* __restrict__ down_scale_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int moe_hidden_size,
    int moe_intermediate_size,
    int num_experts,
    int top_k,
    bool use_smem_act) {
    extern __shared__ float smem_act[];

    const int token_idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int half_warp = lane >> 4;
    const int sublane = lane & 15;

    const int out_h = static_cast<int>(blockIdx.y) * 4 + warp_id;
    const bool valid_h = (out_h < moe_hidden_size);

    const int num_groups = moe_intermediate_size >> 7;
    const int64_t packed_stride = static_cast<int64_t>(moe_intermediate_size >> 3);
    const int64_t tok_slot_base =
        static_cast<int64_t>(token_idx) * static_cast<int64_t>(top_k);

    float out_acc = 0.0f;
    for (int s = 0; s < top_k; ++s) {
        const int64_t slot_linear = tok_slot_base + static_cast<int64_t>(s);
        const int32_t expert_id = topk_indices[slot_linear];
        if (expert_id < 0 || expert_id >= num_experts) {
            continue;
        }

        const __nv_bfloat16* act_row =
            act_workspace_bf16 +
            slot_linear * static_cast<int64_t>(moe_intermediate_size);

        if (use_smem_act) {
            for (int i = tid; i < moe_intermediate_size; i += 128) {
                smem_act[i] = __bfloat162float(act_row[i]);
            }
            __syncthreads();
        }

        if (valid_h) {
            const int64_t e64 = static_cast<int64_t>(expert_id);
            const int64_t dn_row = e64 * static_cast<int64_t>(moe_hidden_size) +
                                   static_cast<int64_t>(out_h);
            const int32_t* w_packed_ptr = down_packed + dn_row * packed_stride;

            float lane_acc = 0.0f;
            for (int g = half_warp; g < num_groups; g += 2) {
                const int word_offset = (g << 4) + sublane;
                const int x_offset = (g << 7) + (sublane << 3);
                float4 xa, xb;
                dev_load8_inputs_fallback(smem_act, act_row, x_offset, use_smem_act, xa, xb);
                const uint32_t word = static_cast<uint32_t>(w_packed_ptr[word_offset]);
                const float scale = dev_load_scale_f32<kRepacked>(
                    down_scale_bf16, e64, moe_hidden_size, out_h, num_groups, g);
                lane_acc = fmaf(dev_dot8_int4_f32_t<kRepacked>(word, xa, xb), scale, lane_acc);
            }

            const float dot_val = q4::engine::warp_reduce_sum_f32(lane_acc);
            if (lane == 0) {
                out_acc = fmaf(topk_weights[slot_linear], dot_val, out_acc);
            }
        }

        if (use_smem_act) {
            __syncthreads();
        }
    }

    if (valid_h && lane == 0) {
        out_bf16[static_cast<int64_t>(token_idx) * static_cast<int64_t>(moe_hidden_size) +
                 static_cast<int64_t>(out_h)] = __float2bfloat16_rn(out_acc);
    }
}

// ============================================================================
// 7. Unclamped dense SwiGLU kernels (vectorized 128-bit path + aligned fallback)
// ============================================================================
__device__ __forceinline__ uint32_t dev_swiglu_pair_u32(uint32_t g_raw, uint32_t u_raw) noexcept {
    const float2 gf = __bfloat1622float2(dev_u32_to_bf162(g_raw));
    const float2 uf = __bfloat1622float2(dev_u32_to_bf162(u_raw));
    const float2 out_f = make_float2(
        dev_silu_f32(gf.x) * uf.x,
        dev_silu_f32(gf.y) * uf.y);
    return dev_bf162_to_u32(__float22bfloat162_rn(out_f));
}

__global__ void __launch_bounds__(256) hy41_dense_swiglu_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate_bf16,
    const __nv_bfloat16* __restrict__ up_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    size_t num_elements) {
    const size_t num_vec = num_elements >> 3;
    const uint4* g_vec = reinterpret_cast<const uint4*>(gate_bf16);
    const uint4* u_vec = reinterpret_cast<const uint4*>(up_bf16);
    uint4* o_vec = reinterpret_cast<uint4*>(out_bf16);

    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);

    for (; idx < num_vec; idx += stride) {
        const uint4 gv = ld_global_ca_u4(g_vec + idx);
        const uint4 uv = ld_global_ca_u4(u_vec + idx);
        uint4 ov;
        ov.x = dev_swiglu_pair_u32(gv.x, uv.x);
        ov.y = dev_swiglu_pair_u32(gv.y, uv.y);
        ov.z = dev_swiglu_pair_u32(gv.z, uv.z);
        ov.w = dev_swiglu_pair_u32(gv.w, uv.w);
        o_vec[idx] = ov;
    }

    const size_t tail_base = num_vec << 3;
    if (blockIdx.x == 0 && tail_base + static_cast<size_t>(threadIdx.x) < num_elements) {
        const size_t i = tail_base + static_cast<size_t>(threadIdx.x);
        const float g = __bfloat162float(gate_bf16[i]);
        const float u = __bfloat162float(up_bf16[i]);
        out_bf16[i] = __float2bfloat16_rn(dev_silu_f32(g) * u);
    }
}

__global__ void __launch_bounds__(256) hy41_dense_swiglu_scalar_kernel(
    const __nv_bfloat16* __restrict__ gate_bf16,
    const __nv_bfloat16* __restrict__ up_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    size_t num_elements) {
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                 static_cast<size_t>(threadIdx.x);
    for (; idx < num_elements; idx += stride) {
        const float g = __bfloat162float(gate_bf16[idx]);
        const float u = __bfloat162float(up_bf16[idx]);
        out_bf16[idx] = __float2bfloat16_rn(dev_silu_f32(g) * u);
    }
}

template <typename WeightT>
void launch_hy41_moe_router_fallback_impl(
    const __nv_bfloat16* hidden_bf16,
    const WeightT* gate_weight,
    const float* expert_bias_f32,
    int32_t* topk_indices,
    float* topk_weights,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int top_k,
    float routed_scaling_factor,
    cudaStream_t stream) {
    const bool use_smem_hidden = (hidden_size <= kSmemCacheMaxDim);
    const size_t smem_bytes =
        use_smem_hidden ? (static_cast<size_t>(hidden_size) * sizeof(float)) : size_t{0};

    const dim3 grid(static_cast<unsigned int>(num_tokens));
    const dim3 block(256u);
    hy41_moe_router_fallback_kernel<WeightT><<<grid, block, smem_bytes, stream>>>(
        hidden_bf16,
        gate_weight,
        expert_bias_f32,
        topk_indices,
        topk_weights,
        hidden_size,
        num_experts,
        top_k,
        routed_scaling_factor,
        use_smem_hidden);
    Q4_CHECK_CUDA_LAUNCH();
}

} // namespace

void launch_hy41_repack_moe_int4_inplace(
    int32_t* packed,
    __nv_bfloat16* scales_bf16,
    size_t num_experts,
    size_t rows,
    size_t cols,
    cudaStream_t stream) {
    if (num_experts == 0 || rows == 0 || cols == 0) {
        return;
    }
    if (packed == nullptr || scales_bf16 == nullptr) {
        throw std::invalid_argument("launch_hy41_repack_moe_int4_inplace: null pointer");
    }
    if ((rows % 16u) != 0u || (cols % Hy41Config::kInt4GroupSize) != 0u) {
        throw std::invalid_argument(
            "launch_hy41_repack_moe_int4_inplace: rows must be multiple of 16 and cols multiple of 128");
    }
    const int num_groups = static_cast<int>(cols / Hy41Config::kInt4GroupSize);
    if (num_groups > 32) {
        throw std::invalid_argument("launch_hy41_repack_moe_int4_inplace: num_groups > 32 unsupported");
    }

    const size_t num_words = num_experts * rows * (cols / Hy41Config::kInt4PackFactor);
    const size_t num_vec4 = num_words >> 2;
    const uint32_t tail_words = static_cast<uint32_t>(num_words & 3u);
    const unsigned int pack_blocks = static_cast<unsigned int>(
        std::min<size_t>(65535u, std::max<size_t>(1u, (num_vec4 + 255u) / 256u)));
    hy41_moe_repack_int4_nibbles_kernel<<<pack_blocks, 256u, 0, stream>>>(
        reinterpret_cast<uint32_t*>(packed), static_cast<uint32_t>(num_vec4), tail_words);
    Q4_CHECK_CUDA_LAUNCH();

    const size_t total_tiles = num_experts * (rows / 16u);
    const unsigned int scale_blocks = static_cast<unsigned int>(
        std::min<size_t>(65535u, std::max<size_t>(1u, total_tiles)));
    hy41_moe_repack_int4_scales_tile16_kernel<<<scale_blocks, 256u, 0, stream>>>(
        reinterpret_cast<uint16_t*>(scales_bf16), static_cast<uint32_t>(total_tiles), num_groups);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hy41_moe_router(
    const __nv_bfloat16* hidden_bf16,
    const __nv_bfloat16* gate_weight_bf16,
    const float* expert_bias_f32,
    int32_t* topk_indices,
    float* topk_weights,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int top_k,
    float routed_scaling_factor,
    cudaStream_t stream) {
    validate_router_args(
        hidden_bf16, gate_weight_bf16, topk_indices, topk_weights,
        num_tokens, hidden_size, num_experts, top_k, true);
    if (num_tokens == 0) {
        return;
    }

    const bool can_fast_512 =
        (num_experts == kHy41RouterMaxExperts) &&
        (top_k == static_cast<int>(Hy41Config::kTopKExperts)) &&
        ((hidden_size & 63) == 0) &&
        ptr_aligned(hidden_bf16, 32u) &&
        ptr_aligned(gate_weight_bf16, 32u);

    if (can_fast_512) {
        for (int m_off = 0; m_off < num_tokens; m_off += kHy41RouterBssMaxTokens) {
            const int chunk_m = std::min(kHy41RouterBssMaxTokens, num_tokens - m_off);
            const __nv_bfloat16* h_chunk =
                hidden_bf16 + static_cast<size_t>(m_off) * static_cast<size_t>(hidden_size);
            int32_t* idx_chunk =
                topk_indices + static_cast<size_t>(m_off) * static_cast<size_t>(top_k);
            float* w_chunk =
                topk_weights + static_cast<size_t>(m_off) * static_cast<size_t>(top_k);

            if (chunk_m == 1) {
                launch_pdl_smem_ex(
                    hy41_moe_router_gemv_512_v8_kernel<1>,
                    dim3(static_cast<unsigned int>(kHy41RouterMaxExperts)), dim3(192u), 0, stream,
                    h_chunk, gate_weight_bf16, chunk_m, hidden_size);
            } else if (chunk_m <= 8) {
                launch_pdl_smem_ex(
                    hy41_moe_router_gemv_512_v8_kernel<8>,
                    dim3(static_cast<unsigned int>(kHy41RouterMaxExperts)), dim3(192u), 0, stream,
                    h_chunk, gate_weight_bf16, chunk_m, hidden_size);
            } else if (chunk_m <= 16) {
                launch_pdl_smem_ex(
                    hy41_moe_router_gemv_512_v8_kernel<16>,
                    dim3(static_cast<unsigned int>(kHy41RouterMaxExperts)), dim3(192u), 0, stream,
                    h_chunk, gate_weight_bf16, chunk_m, hidden_size);
            } else if (chunk_m <= 192) {
                const dim3 grid_tc(64u, static_cast<unsigned int>((chunk_m + 15) / 16));
                launch_pdl_smem_ex(
                    hy41_moe_router_gemm_smallm_tc_kernel,
                    grid_tc, dim3(128u), 0, stream,
                    h_chunk, gate_weight_bf16, chunk_m, hidden_size);
            } else {
                const dim3 grid_tc(16u, static_cast<unsigned int>((chunk_m + 63) / 64));
                launch_pdl_smem_ex(
                    hy41_moe_router_gemm_prefill_tc_kernel,
                    grid_tc, dim3(128u), 0, stream,
                    h_chunk, gate_weight_bf16, chunk_m, hidden_size);
            }

            launch_pdl_smem_ex(
                hy41_moe_router_topk_512_kernel,
                dim3(static_cast<unsigned int>(chunk_m)), dim3(256u), 0, stream,
                expert_bias_f32, idx_chunk, w_chunk, chunk_m, routed_scaling_factor);
        }
        return;
    }

    launch_hy41_moe_router_fallback_impl<__nv_bfloat16>(
        hidden_bf16,
        gate_weight_bf16,
        expert_bias_f32,
        topk_indices,
        topk_weights,
        num_tokens,
        hidden_size,
        num_experts,
        top_k,
        routed_scaling_factor,
        stream);
}

void launch_hy41_moe_router(
    const __nv_bfloat16* hidden_bf16,
    const float* gate_weight_f32,
    const float* expert_bias_f32,
    int32_t* topk_indices,
    float* topk_weights,
    int num_tokens,
    int hidden_size,
    int num_experts,
    int top_k,
    float routed_scaling_factor,
    cudaStream_t stream) {
    validate_router_args(
        hidden_bf16, gate_weight_f32, topk_indices, topk_weights,
        num_tokens, hidden_size, num_experts, top_k, true);
    if (num_tokens == 0) {
        return;
    }
    launch_hy41_moe_router_fallback_impl<float>(
        hidden_bf16,
        gate_weight_f32,
        expert_bias_f32,
        topk_indices,
        topk_weights,
        num_tokens,
        hidden_size,
        num_experts,
        top_k,
        routed_scaling_factor,
        stream);
}

template <bool kRepacked>
void launch_hy41_latent_moe_experts_impl(
    const __nv_bfloat16* routed_in_bf16,
    const int32_t* topk_indices,
    const float* topk_weights,
    const int32_t* gate_up_packed,
    const __nv_bfloat16* gate_up_scale_bf16,
    const int32_t* down_packed,
    const __nv_bfloat16* down_scale_bf16,
    __nv_bfloat16* out_bf16,
    void* workspace,
    size_t workspace_bytes,
    int num_tokens,
    int moe_hidden_size,
    int moe_intermediate_size,
    int num_experts,
    int top_k,
    float swiglu_limit,
    cudaStream_t stream) {
    const int total_slots_est = num_tokens * top_k;
    const bool use_tc64 =
        (num_tokens >= 128) ||
        (num_tokens >= 64 && total_slots_est >= num_experts * 16);
    const int tile_m = use_tc64 ? 64 : ((num_tokens <= 64) ? 16 : 32);
    const int tile_shift = (tile_m == 16) ? 4 : ((tile_m == 32) ? 5 : 6);
    const Hy41MoeWorkspaceLayout ws_layout = compute_moe_workspace_layout(
        num_tokens, top_k, moe_intermediate_size, moe_hidden_size, num_experts, tile_m);
    const bool has_full_ws = (workspace_bytes >= ws_layout.total_bytes);

    auto* ws_base = static_cast<uint8_t*>(workspace);
    auto* act_workspace = reinterpret_cast<__nv_bfloat16*>(ws_base + ws_layout.act_offset);

    // ------------------------------------------------------------------------
    // Fast Path 1: M == 1 Decode (zero-SMEM, 4*SM wave-balanced 256-bit v8 + PDL)
    // ------------------------------------------------------------------------
    const bool can_m1_v8 =
        (num_tokens == 1) &&
        has_full_ws &&
        ((moe_hidden_size % 512) == 0) &&
        ((moe_intermediate_size % 512) == 0) &&
        ptr_aligned(routed_in_bf16, 32u) &&
        ptr_aligned(gate_up_packed, 32u) &&
        ptr_aligned(down_packed, 32u) &&
        ptr_aligned(out_bf16, 8u) &&
        ptr_aligned(workspace, 32u);

    if (can_m1_v8) {
        auto* down_partials_f32 =
            reinterpret_cast<float*>(ws_base + ws_layout.down_partial_offset);

        const dim3 grid_gu(
            static_cast<unsigned int>(moe_intermediate_size >> 4),
            static_cast<unsigned int>(top_k));
        launch_pdl_smem_ex(
            hy41_moe_m1_gate_up_v8_kernel<kRepacked>, grid_gu, dim3(128u), 0, stream,
            routed_in_bf16, topk_indices, gate_up_packed, gate_up_scale_bf16,
            act_workspace, moe_hidden_size, moe_intermediate_size, num_experts,
            swiglu_limit);

        const dim3 grid_dn(
            static_cast<unsigned int>(moe_hidden_size >> 4),
            static_cast<unsigned int>(top_k));
        launch_pdl_smem_ex(
            hy41_moe_m1_down_partial_v8_kernel<kRepacked>, grid_dn, dim3(64u), 0, stream,
            act_workspace, topk_indices, topk_weights, down_packed, down_scale_bf16,
            down_partials_f32, moe_hidden_size, moe_intermediate_size, num_experts);

        const int num_f4 = moe_hidden_size >> 2;
        const dim3 grid_red(static_cast<unsigned int>((num_f4 + 63) / 64));
        launch_pdl_smem_ex(
            hy41_moe_m1_reduce_f32_kernel, grid_red, dim3(64u), 0, stream,
            down_partials_f32, out_bf16, moe_hidden_size, top_k);
        return;
    }

    // ------------------------------------------------------------------------
    // Fast Path 2: M >= 2 Token-to-Expert Bucketing + Sparse v8 / Grouped W4A16 TC
    // ------------------------------------------------------------------------
    const bool can_grouped_tc =
        (num_tokens >= 2) &&
        has_full_ws &&
        (num_experts <= kHy41RouterMaxExperts) &&
        (ws_layout.max_tiles <= 65535) &&
        ptr_aligned(routed_in_bf16, 16u) &&
        ptr_aligned(gate_up_packed, 16u) &&
        ptr_aligned(down_packed, 16u) &&
        ptr_aligned(out_bf16, 16u) &&
        ptr_aligned(workspace, 32u);

    if (can_grouped_tc) {
        const int total_slots = num_tokens * top_k;
        auto* expert_counts = reinterpret_cast<int32_t*>(ws_base + ws_layout.counts_offset);
        auto* expert_offsets = reinterpret_cast<int32_t*>(ws_base + ws_layout.offsets_offset);
        auto* expert_cursors = reinterpret_cast<int32_t*>(ws_base + ws_layout.cursors_offset);
        auto* num_tiles_ptr = reinterpret_cast<int32_t*>(ws_base + ws_layout.num_tiles_offset);
        auto* sorted_tok_ids = reinterpret_cast<int32_t*>(ws_base + ws_layout.sorted_tok_offset);
        auto* sorted_weights = reinterpret_cast<float*>(ws_base + ws_layout.sorted_w_offset);
        auto* inverse_map = reinterpret_cast<int32_t*>(ws_base + ws_layout.inverse_map_offset);
        auto* tiles = reinterpret_cast<Hy41MoeTile*>(ws_base + ws_layout.tiles_offset);

        // Step 1: On-device expert bucketing (zero host sync).
        if (total_slots <= 2048) {
            launch_pdl_smem_ex(
                hy41_moe_fused_bucket_kernel, dim3(1u), dim3(512u), 0, stream,
                topk_indices, topk_weights, total_slots, top_k, num_experts, tile_shift,
                num_tiles_ptr, tiles, sorted_tok_ids, sorted_weights, inverse_map);
        } else {
            const unsigned int count_blocks =
                (total_slots <= 32768)
                    ? 1u
                    : std::min<unsigned int>(64u, static_cast<unsigned int>((total_slots + 511) / 512));
            if (count_blocks > 1u) {
                Q4_CHECK(cudaMemsetAsync(
                    expert_counts, 0,
                    static_cast<size_t>(kHy41RouterMaxExperts) * sizeof(int32_t), stream));
            }
            hy41_moe_count_experts_kernel<<<count_blocks, 512u, 0, stream>>>(
                topk_indices, total_slots, num_experts, expert_counts);
            Q4_CHECK_CUDA_LAUNCH();

            hy41_moe_prefix_sum_tiles_kernel<<<1u, 512u, 0, stream>>>(
                expert_counts, num_experts, tile_shift,
                expert_offsets, expert_cursors, num_tiles_ptr, tiles);
            Q4_CHECK_CUDA_LAUNCH();

            const unsigned int perm_blocks =
                static_cast<unsigned int>((total_slots + 511) / 512);
            launch_pdl_smem_ex(
                hy41_moe_permute_tokens_kernel, dim3(perm_blocks), dim3(512u), 0, stream,
                topk_indices, topk_weights, expert_offsets, total_slots, top_k, num_experts,
                expert_cursors, sorted_tok_ids, sorted_weights, inverse_map);
        }

        // Step 2: Grouped W4A16 gate_up + clamped SwiGLU -> sorted_act_bf16.
        const bool enable_l2_keep = hy41_moe_l2_keep_multitile_enabled();
        const dim3 grid_gu(
            static_cast<unsigned int>(moe_intermediate_size / 64),
            static_cast<unsigned int>(ws_layout.max_tiles));
        if (tile_m == 64) {
            launch_pdl_smem_ex(
                hy41_moe_grouped_gate_up_tc64_kernel<kRepacked>,
                grid_gu, dim3(256u), 0, stream,
                routed_in_bf16, gate_up_packed, gate_up_scale_bf16,
                num_tiles_ptr, tiles, sorted_tok_ids, act_workspace,
                moe_hidden_size, moe_intermediate_size, swiglu_limit, enable_l2_keep);
        } else if (tile_m == 16) {
            launch_pdl_smem_ex(
                hy41_moe_grouped_gate_up_tc_kernel<16, false, kRepacked>,
                grid_gu, dim3(256u), 0, stream,
                routed_in_bf16, gate_up_packed, gate_up_scale_bf16,
                num_tiles_ptr, tiles, sorted_tok_ids, act_workspace,
                moe_hidden_size, moe_intermediate_size, swiglu_limit);
        } else {
            launch_pdl_smem_ex(
                hy41_moe_grouped_gate_up_tc_kernel<32, false, kRepacked>,
                grid_gu, dim3(256u), 0, stream,
                routed_in_bf16, gate_up_packed, gate_up_scale_bf16,
                num_tiles_ptr, tiles, sorted_tok_ids, act_workspace,
                moe_hidden_size, moe_intermediate_size, swiglu_limit);
        }

        // Step 3: Grouped W4A16 down_proj + Step 4: deterministic unpermute-reduce.
        const dim3 grid_dn(
            static_cast<unsigned int>(moe_hidden_size / 128),
            static_cast<unsigned int>(ws_layout.max_tiles));
        const size_t red_smem = static_cast<size_t>(top_k) * sizeof(int32_t);

        if (ws_layout.down_partial_fp32) {
            auto* down_partials_f32 =
                reinterpret_cast<float*>(ws_base + ws_layout.down_partial_offset);
            if (tile_m == 64) {
                launch_pdl_smem_ex(
                    hy41_moe_grouped_down_tc64_kernel<kRepacked, float>,
                    grid_dn, dim3(256u), 0, stream,
                    act_workspace, down_packed, down_scale_bf16,
                    num_tiles_ptr, tiles, sorted_weights, down_partials_f32,
                    moe_hidden_size, moe_intermediate_size, enable_l2_keep);
            } else if (tile_m == 16) {
                launch_pdl_smem_ex(
                    hy41_moe_grouped_down_tc_kernel<16, false, kRepacked, float>,
                    grid_dn, dim3(256u), 0, stream,
                    act_workspace, down_packed, down_scale_bf16,
                    num_tiles_ptr, tiles, sorted_weights, down_partials_f32,
                    moe_hidden_size, moe_intermediate_size);
            } else {
                launch_pdl_smem_ex(
                    hy41_moe_grouped_down_tc_kernel<32, false, kRepacked, float>,
                    grid_dn, dim3(256u), 0, stream,
                    act_workspace, down_packed, down_scale_bf16,
                    num_tiles_ptr, tiles, sorted_weights, down_partials_f32,
                    moe_hidden_size, moe_intermediate_size);
            }
            const int num_f4 = moe_hidden_size >> 2;
            const dim3 grid_red(
                static_cast<unsigned int>(num_tokens),
                static_cast<unsigned int>((num_f4 + 127) / 128));
            launch_pdl_smem_ex(
                hy41_moe_unpermute_reduce_kernel<float>,
                grid_red, dim3(128u), red_smem, stream,
                down_partials_f32, inverse_map, out_bf16, moe_hidden_size, top_k);
        } else {
            auto* down_partials_bf16 =
                reinterpret_cast<__nv_bfloat16*>(ws_base + ws_layout.down_partial_offset);
            if (tile_m == 64) {
                launch_pdl_smem_ex(
                    hy41_moe_grouped_down_tc64_kernel<kRepacked, __nv_bfloat16>,
                    grid_dn, dim3(256u), 0, stream,
                    act_workspace, down_packed, down_scale_bf16,
                    num_tiles_ptr, tiles, sorted_weights, down_partials_bf16,
                    moe_hidden_size, moe_intermediate_size, enable_l2_keep);
            } else {
                launch_pdl_smem_ex(
                    hy41_moe_grouped_down_tc_kernel<32, false, kRepacked, __nv_bfloat16>,
                    grid_dn, dim3(256u), 0, stream,
                    act_workspace, down_packed, down_scale_bf16,
                    num_tiles_ptr, tiles, sorted_weights, down_partials_bf16,
                    moe_hidden_size, moe_intermediate_size);
            }

            const bool can_unperm_h1536_v8 =
                hy41_moe_unperm_v8_enabled() &&
                (moe_hidden_size == 1536) &&
                ptr_aligned(down_partials_bf16, 32u) &&
                ptr_aligned(out_bf16, 16u);
            if (can_unperm_h1536_v8) {
                launch_pdl_smem_ex(
                    hy41_moe_unpermute_reduce_bf16_h1536_v8_kernel,
                    dim3(static_cast<unsigned int>(num_tokens)), dim3(96u), red_smem, stream,
                    down_partials_bf16, inverse_map, out_bf16, top_k);
            } else {
                const int num_u4 = moe_hidden_size >> 3;
                const dim3 grid_red(
                    static_cast<unsigned int>(num_tokens),
                    static_cast<unsigned int>((num_u4 + 127) / 128));
                launch_pdl_smem_ex(
                    hy41_moe_unpermute_reduce_kernel<__nv_bfloat16>,
                    grid_red, dim3(128u), red_smem, stream,
                    down_partials_bf16, inverse_map, out_bf16, moe_hidden_size, top_k);
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // General fallback (arbitrary sizes, unaligned pointers, E > 512, small ws)
    // ------------------------------------------------------------------------
    const bool use_smem_in = (moe_hidden_size <= kSmemCacheMaxDim);
    const size_t smem_in_bytes =
        use_smem_in ? (static_cast<size_t>(moe_hidden_size) * sizeof(float)) : size_t{0};
    const int total_slots = num_tokens * top_k;
    const dim3 grid_gate_up(
        static_cast<unsigned int>(total_slots),
        static_cast<unsigned int>((moe_intermediate_size + 15) / 16));
    hy41_latent_moe_gate_up_fallback_kernel<kRepacked><<<grid_gate_up, 256u, smem_in_bytes, stream>>>(
        routed_in_bf16, topk_indices, gate_up_packed, gate_up_scale_bf16, act_workspace,
        moe_hidden_size, moe_intermediate_size, num_experts, top_k, swiglu_limit, use_smem_in);
    Q4_CHECK_CUDA_LAUNCH();

    const bool use_smem_act = (moe_intermediate_size <= kSmemCacheMaxDim);
    const size_t smem_act_bytes =
        use_smem_act ? (static_cast<size_t>(moe_intermediate_size) * sizeof(float)) : size_t{0};
    const dim3 grid_down(
        static_cast<unsigned int>(num_tokens),
        static_cast<unsigned int>((moe_hidden_size + 3) / 4));
    hy41_latent_moe_down_reduce_fallback_kernel<kRepacked><<<grid_down, 128u, smem_act_bytes, stream>>>(
        act_workspace, topk_indices, topk_weights, down_packed, down_scale_bf16, out_bf16,
        moe_hidden_size, moe_intermediate_size, num_experts, top_k, use_smem_act);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_hy41_latent_moe_experts(
    const __nv_bfloat16* routed_in_bf16,
    const int32_t* topk_indices,
    const float* topk_weights,
    const int32_t* gate_up_packed,
    const __nv_bfloat16* gate_up_scale_bf16,
    const int32_t* down_packed,
    const __nv_bfloat16* down_scale_bf16,
    __nv_bfloat16* out_bf16,
    void* workspace,
    size_t workspace_bytes,
    int num_tokens,
    int moe_hidden_size,
    int moe_intermediate_size,
    int num_experts,
    int top_k,
    float swiglu_limit,
    cudaStream_t stream,
    bool int4_repacked) {
    validate_experts_args(
        routed_in_bf16, topk_indices, topk_weights,
        gate_up_packed, gate_up_scale_bf16,
        down_packed, down_scale_bf16, out_bf16,
        num_tokens, moe_hidden_size, moe_intermediate_size, num_experts, top_k);
    if (num_tokens == 0) {
        return;
    }

    const size_t min_act_bytes = align_up_bytes(
        static_cast<size_t>(num_tokens) * static_cast<size_t>(top_k) *
            static_cast<size_t>(moe_intermediate_size) * sizeof(uint16_t),
        kHy41MoeWorkspaceAlign);
    if (workspace == nullptr || workspace_bytes < min_act_bytes) {
        throw std::invalid_argument(
            "launch_hy41_latent_moe_experts: workspace too small (need at least " +
            std::to_string(hy41_moe_workspace_bytes(num_tokens, top_k, moe_intermediate_size)) +
            " bytes)");
    }

    if (int4_repacked) {
        launch_hy41_latent_moe_experts_impl<true>(
            routed_in_bf16, topk_indices, topk_weights,
            gate_up_packed, gate_up_scale_bf16,
            down_packed, down_scale_bf16,
            out_bf16, workspace, workspace_bytes,
            num_tokens, moe_hidden_size, moe_intermediate_size,
            num_experts, top_k, swiglu_limit, stream);
    } else {
        launch_hy41_latent_moe_experts_impl<false>(
            routed_in_bf16, topk_indices, topk_weights,
            gate_up_packed, gate_up_scale_bf16,
            down_packed, down_scale_bf16,
            out_bf16, workspace, workspace_bytes,
            num_tokens, moe_hidden_size, moe_intermediate_size,
            num_experts, top_k, swiglu_limit, stream);
    }
}

void launch_hy41_dense_swiglu(
    const __nv_bfloat16* gate_bf16,
    const __nv_bfloat16* up_bf16,
    __nv_bfloat16* out_bf16,
    size_t num_elements,
    cudaStream_t stream) {
    if (num_elements == 0) {
        return;
    }
    if (gate_bf16 == nullptr || up_bf16 == nullptr || out_bf16 == nullptr) {
        throw std::invalid_argument("launch_hy41_dense_swiglu: null buffer pointer");
    }

    const bool aligned16 =
        ptr_aligned(gate_bf16, 16u) &&
        ptr_aligned(up_bf16, 16u) &&
        ptr_aligned(out_bf16, 16u);

    constexpr size_t kMaxGridBlocks = 65535u;
    const dim3 block(256u);

    if (aligned16 && num_elements >= 8u) {
        const size_t num_vec = num_elements >> 3;
        const size_t blocks = std::min(kMaxGridBlocks, (num_vec + 255u) / 256u);
        hy41_dense_swiglu_vec8_kernel<<<static_cast<unsigned int>(blocks), block, 0, stream>>>(
            gate_bf16, up_bf16, out_bf16, num_elements);
        Q4_CHECK_CUDA_LAUNCH();
    } else {
        const size_t blocks = std::min(kMaxGridBlocks, (num_elements + 255u) / 256u);
        hy41_dense_swiglu_scalar_kernel<<<static_cast<unsigned int>(blocks), block, 0, stream>>>(
            gate_bf16, up_bf16, out_bf16, num_elements);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

#endif // defined(__CUDACC__)

} // namespace q4::engine::hy41
