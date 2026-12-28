#pragma once

#include "engine/core/dtype.hpp"
#include "engine/models/hy41/config.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine::hy41 {

// Workspace alignment in bytes for intermediate expert activations.
inline constexpr size_t kHy41MoeWorkspaceAlign = 256;

// Maximum number of routed experts supported by the shared-memory CUDA router.
inline constexpr int kHy41RouterMaxExperts = 512;

// Overflow-safe SiLU activation in FP32: x * sigmoid(x).
inline float hy41_silu_f32(float x) noexcept {
    if (x <= -104.0f) {
        return 0.0f;
    }
    return x * q4::engine::sigmoid_f32(x);
}

// Clamped SwiGLU used by Hy4.1 routed experts:
//   g' = min(gate, swiglu_limit)   (upper bound only; no lower clamp)
//   u' = clamp(up, -swiglu_limit, swiglu_limit)
//   out = (g' * sigmoid(g')) * u'
inline float hy41_clamped_swiglu_f32(
    float gate,
    float up,
    float swiglu_limit = Hy41Config::kSwigluLimit) noexcept {
    const float g = (gate > swiglu_limit) ? swiglu_limit : gate;
    float u = up;
    if (u > swiglu_limit) {
        u = swiglu_limit;
    } else if (u < -swiglu_limit) {
        u = -swiglu_limit;
    }
    return hy41_silu_f32(g) * u;
}

// Exact compressed-tensors symmetric INT4 (LSB-first, group_size=128) element decode:
//   q = int((word >> (4 * (col & 7))) & 0xFu) - 8
//   w = float(q) * bf16_to_f32(scale[row * (cols / 128) + (col >> 7)])
inline float hy41_int4_dequant_elem(
    const int32_t* packed,
    const uint16_t* scale_bf16,
    size_t row,
    size_t col,
    size_t cols) noexcept {
    const size_t packed_stride = cols / Hy41Config::kInt4PackFactor;
    const size_t scale_stride = cols / Hy41Config::kInt4GroupSize;
    const uint32_t word = static_cast<uint32_t>(packed[row * packed_stride + (col >> 3)]);
    const int q = static_cast<int>((word >> (4u * static_cast<unsigned>(col & 7u))) & 0xFu) - 8;
    const float s = q4::engine::bf16_bits_to_f32(scale_bf16[row * scale_stride + (col >> 7)]);
    return static_cast<float>(q) * s;
}

inline float hy41_int4_dequant_elem(
    const uint32_t* packed,
    const uint16_t* scale_bf16,
    size_t row,
    size_t col,
    size_t cols) noexcept {
    return hy41_int4_dequant_elem(
        reinterpret_cast<const int32_t*>(packed), scale_bf16, row, col, cols);
}

// In-place nibble-interleave permutation for compressed-tensors INT4 words:
//   [q0,q1,q2,q3,q4,q5,q6,q7] -> [q0,q2,q4,q6,q1,q3,q5,q7]
// Allows unpacking (q0,q1), (q2,q3), (q4,q5), (q6,q7) directly into BF16x2 pairs
// via lop3 + sub.rn.bf16x2 with zero byte-permute instructions.
inline constexpr uint32_t hy41_repack_int4_word_interleaved(uint32_t w) noexcept {
    return ((w & 0x0000000Fu) << 0) |
           ((w & 0x00000F00u) >> 4) |
           ((w & 0x000F0000u) >> 8) |
           ((w & 0x0F000000u) >> 12) |
           ((w & 0x000000F0u) << 12) |
           ((w & 0x0000F000u) << 8) |
           ((w & 0x00F00000u) << 4) |
           ((w & 0xF0000000u) << 0);
}

// Inverse of hy41_repack_int4_word_interleaved: restores LSB-first [q0..q7] order.
inline constexpr uint32_t hy41_unrepack_int4_word_interleaved(uint32_t w) noexcept {
    return ((w & 0x0000000Fu) << 0) |
           ((w & 0x000F0000u) >> 12) |
           ((w & 0x000000F0u) << 4) |
           ((w & 0x00F00000u) >> 8) |
           ((w & 0x00000F00u) << 8) |
           ((w & 0x0F000000u) >> 4) |
           ((w & 0x0000F000u) << 12) |
           ((w & 0xF0000000u) << 0);
}

// Exact element decode for repacked INT4 weights (nibble-interleaved + 16-row tiled scales):
//   scale layout: [num_experts, rows / 16, cols / 128, 16] BF16 (within one expert slice:
//   [rows / 16, cols / 128, 16]).
inline float hy41_int4_dequant_elem_repacked(
    const int32_t* packed,
    const uint16_t* scale_bf16,
    size_t row,
    size_t col,
    size_t cols) noexcept {
    const size_t packed_stride = cols / Hy41Config::kInt4PackFactor;
    const size_t scale_stride = cols / Hy41Config::kInt4GroupSize;
    const uint32_t word = static_cast<uint32_t>(packed[row * packed_stride + (col >> 3)]);
    const unsigned lane = static_cast<unsigned>(col & 7u);
    const unsigned nib = ((lane & 1u) << 2) | (lane >> 1);
    const int q = static_cast<int>((word >> (4u * nib)) & 0xFu) - 8;
    const size_t scale_idx = ((row >> 4) * scale_stride + (col >> 7)) * 16u + (row & 15u);
    const float s = q4::engine::bf16_bits_to_f32(scale_bf16[scale_idx]);
    return static_cast<float>(q) * s;
}

inline float hy41_int4_dequant_elem_repacked(
    const uint32_t* packed,
    const uint16_t* scale_bf16,
    size_t row,
    size_t col,
    size_t cols) noexcept {
    return hy41_int4_dequant_elem_repacked(
        reinterpret_cast<const int32_t*>(packed), scale_bf16, row, col, cols);
}

// Pure-CPU in-place nibble-interleave repack over packed INT4 words (zero extra memory).
void hy41_repack_int4_packed_cpu(int32_t* packed, size_t num_words) noexcept;

inline void hy41_repack_int4_packed_cpu(uint32_t* packed, size_t num_words) noexcept {
    hy41_repack_int4_packed_cpu(reinterpret_cast<int32_t*>(packed), num_words);
}

// Pure-CPU in-place 16-row scale tile transpose:
//   [num_experts, rows, num_groups] -> [num_experts, rows / 16, num_groups, 16].
void hy41_repack_int4_scales_tile16_cpu(
    uint16_t* scales_bf16,
    size_t num_experts,
    size_t rows,
    size_t num_groups);

// Convenience pure-CPU in-place repack of both packed INT4 weights and BF16 scales.
void hy41_repack_moe_int4_cpu(
    int32_t* packed,
    uint16_t* scales_bf16,
    size_t num_experts,
    size_t rows,
    size_t cols);

// Required workspace bytes (256-byte aligned) for routed expert activations,
// on-device expert grouping metadata, and deterministic partial reductions.
size_t hy41_moe_workspace_bytes(
    int num_tokens,
    int top_k = static_cast<int>(Hy41Config::kTopKExperts),
    int moe_intermediate_size = static_cast<int>(Hy41Config::kMoeIntermediateSize)) noexcept;

// ============================================================================
// Pure-CPU reference implementations (always available, Q4_CUDA=ON and OFF)
// ============================================================================

// LatentMoE router (primary BF16 gate weight overload):
//   logit[e]  = dot_f32(hidden[t], gate_weight[e])
//   prob[e]   = sigmoid(logit[e])
//   choice[e] = prob[e] + expert_bias[e]
// Selects top_k experts by choice[e] (ties broken by smaller expert index), then
// normalizes the unbiased prob[idx[s]] values and multiplies by routed_scaling_factor.
void hy41_moe_router_cpu(
    const uint16_t* hidden_bf16,      // [num_tokens, hidden_size] BF16
    const uint16_t* gate_weight_bf16, // [num_experts, hidden_size] BF16
    const float* expert_bias_f32,     // [num_experts] FP32 (nullable -> treated as 0)
    int32_t* topk_indices,            // [num_tokens, top_k] int32
    float* topk_weights,              // [num_tokens, top_k] FP32
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int num_experts = static_cast<int>(Hy41Config::kNumRoutedExperts),
    int top_k = static_cast<int>(Hy41Config::kTopKExperts),
    float routed_scaling_factor = Hy41Config::kRoutedScalingFactor);

// LatentMoE router (FP32 gate weight overload for tests / FP32 compatibility).
void hy41_moe_router_cpu(
    const uint16_t* hidden_bf16,      // [num_tokens, hidden_size] BF16
    const float* gate_weight_f32,     // [num_experts, hidden_size] FP32
    const float* expert_bias_f32,     // [num_experts] FP32 (nullable -> treated as 0)
    int32_t* topk_indices,            // [num_tokens, top_k] int32
    float* topk_weights,              // [num_tokens, top_k] FP32
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int num_experts = static_cast<int>(Hy41Config::kNumRoutedExperts),
    int top_k = static_cast<int>(Hy41Config::kTopKExperts),
    float routed_scaling_factor = Hy41Config::kRoutedScalingFactor);

// LatentMoE routed experts with compressed-tensors INT4 weights (group_size=128)
// and clamped SwiGLU (swiglu_limit=10.0f).
// Layout:
//   gate_up_packed: [num_experts, 2 * I, H_moe / 8]  (rows 0..I-1 gate, I..2*I-1 up)
//   gate_up_scale:  [num_experts, 2 * I, H_moe / 128] BF16
//   down_packed:    [num_experts, H_moe, I / 8]
//   down_scale:     [num_experts, H_moe, I / 128] BF16
void hy41_latent_moe_experts_cpu(
    const uint16_t* routed_in_bf16,     // [num_tokens, moe_hidden_size] BF16
    const int32_t* topk_indices,        // [num_tokens, top_k] int32
    const float* topk_weights,          // [num_tokens, top_k] FP32
    const int32_t* gate_up_packed,      // [num_experts, 2 * I, H_moe / 8] I32
    const uint16_t* gate_up_scale_bf16, // [num_experts, 2 * I, H_moe / 128] or tiled BF16
    const int32_t* down_packed,         // [num_experts, H_moe, I / 8] I32
    const uint16_t* down_scale_bf16,    // [num_experts, H_moe, I / 128] or tiled BF16
    uint16_t* out_bf16,                 // [num_tokens, moe_hidden_size] BF16
    int num_tokens,
    int moe_hidden_size = static_cast<int>(Hy41Config::kRoutedExpertHiddenSize),
    int moe_intermediate_size = static_cast<int>(Hy41Config::kMoeIntermediateSize),
    int num_experts = static_cast<int>(Hy41Config::kNumRoutedExperts),
    int top_k = static_cast<int>(Hy41Config::kTopKExperts),
    float swiglu_limit = Hy41Config::kSwigluLimit,
    bool int4_repacked = false);

// Convenience overload accepting uint32_t packed weight pointers.
inline void hy41_latent_moe_experts_cpu(
    const uint16_t* routed_in_bf16,
    const int32_t* topk_indices,
    const float* topk_weights,
    const uint32_t* gate_up_packed,
    const uint16_t* gate_up_scale_bf16,
    const uint32_t* down_packed,
    const uint16_t* down_scale_bf16,
    uint16_t* out_bf16,
    int num_tokens,
    int moe_hidden_size = static_cast<int>(Hy41Config::kRoutedExpertHiddenSize),
    int moe_intermediate_size = static_cast<int>(Hy41Config::kMoeIntermediateSize),
    int num_experts = static_cast<int>(Hy41Config::kNumRoutedExperts),
    int top_k = static_cast<int>(Hy41Config::kTopKExperts),
    float swiglu_limit = Hy41Config::kSwigluLimit,
    bool int4_repacked = false) {
    hy41_latent_moe_experts_cpu(
        routed_in_bf16,
        topk_indices,
        topk_weights,
        reinterpret_cast<const int32_t*>(gate_up_packed),
        gate_up_scale_bf16,
        reinterpret_cast<const int32_t*>(down_packed),
        down_scale_bf16,
        out_bf16,
        num_tokens,
        moe_hidden_size,
        moe_intermediate_size,
        num_experts,
        top_k,
        swiglu_limit,
        int4_repacked);
}

// Unclamped dense SwiGLU for layer 0 Dense MLP, shared experts, and DFly2.1 Dense MLP:
//   out[i] = bf16((gate[i] * sigmoid(gate[i])) * up[i])
// Safe for in-place execution (out == gate or out == up).
void hy41_dense_swiglu_cpu(
    const uint16_t* gate_bf16, // [num_elements] BF16
    const uint16_t* up_bf16,   // [num_elements] BF16
    uint16_t* out_bf16,        // [num_elements] BF16
    size_t num_elements);

// ============================================================================
// CUDA kernel launchers (available when Q4_CUDA=ON)
// ============================================================================

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// LatentMoE router (primary BF16 gate weight overload).
void launch_hy41_moe_router(
    const __nv_bfloat16* hidden_bf16,      // [num_tokens, hidden_size] BF16
    const __nv_bfloat16* gate_weight_bf16, // [num_experts, hidden_size] BF16
    const float* expert_bias_f32,          // [num_experts] FP32 (nullable -> treated as 0)
    int32_t* topk_indices,                 // [num_tokens, top_k] int32
    float* topk_weights,                   // [num_tokens, top_k] FP32
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int num_experts = static_cast<int>(Hy41Config::kNumRoutedExperts),
    int top_k = static_cast<int>(Hy41Config::kTopKExperts),
    float routed_scaling_factor = Hy41Config::kRoutedScalingFactor,
    cudaStream_t stream = nullptr);

// LatentMoE router (FP32 gate weight overload for tests / FP32 compatibility).
void launch_hy41_moe_router(
    const __nv_bfloat16* hidden_bf16,      // [num_tokens, hidden_size] BF16
    const float* gate_weight_f32,          // [num_experts, hidden_size] FP32
    const float* expert_bias_f32,          // [num_experts] FP32 (nullable -> treated as 0)
    int32_t* topk_indices,                 // [num_tokens, top_k] int32
    float* topk_weights,                   // [num_tokens, top_k] FP32
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int num_experts = static_cast<int>(Hy41Config::kNumRoutedExperts),
    int top_k = static_cast<int>(Hy41Config::kTopKExperts),
    float routed_scaling_factor = Hy41Config::kRoutedScalingFactor,
    cudaStream_t stream = nullptr);

// In-place GPU repack of routed-expert INT4 weights (nibble interleave) and BF16 scales
// (16-row tile transpose) with zero extra VRAM.
void launch_hy41_repack_moe_int4_inplace(
    int32_t* packed,
    __nv_bfloat16* scales_bf16,
    size_t num_experts,
    size_t rows,
    size_t cols,
    cudaStream_t stream = nullptr);

// LatentMoE compressed-tensors INT4 routed experts + clamped SwiGLU + deterministic reduction.
// When int4_repacked is true, packed weights use interleaved nibbles [q0,q2,q4,q6,q1,q3,q5,q7]
// and scales use 16-row tiled layout [num_experts, rows / 16, cols / 128, 16].
void launch_hy41_latent_moe_experts(
    const __nv_bfloat16* routed_in_bf16,     // [num_tokens, moe_hidden_size] BF16
    const int32_t* topk_indices,             // [num_tokens, top_k] int32
    const float* topk_weights,               // [num_tokens, top_k] FP32
    const int32_t* gate_up_packed,           // [num_experts, 2 * I, H_moe / 8] I32
    const __nv_bfloat16* gate_up_scale_bf16, // [num_experts, 2 * I, H_moe / 128] or tiled BF16
    const int32_t* down_packed,              // [num_experts, H_moe, I / 8] I32
    const __nv_bfloat16* down_scale_bf16,    // [num_experts, H_moe, I / 128] or tiled BF16
    __nv_bfloat16* out_bf16,                 // [num_tokens, moe_hidden_size] BF16
    void* workspace,                         // >= hy41_moe_workspace_bytes(num_tokens, top_k, I)
    size_t workspace_bytes,
    int num_tokens,
    int moe_hidden_size = static_cast<int>(Hy41Config::kRoutedExpertHiddenSize),
    int moe_intermediate_size = static_cast<int>(Hy41Config::kMoeIntermediateSize),
    int num_experts = static_cast<int>(Hy41Config::kNumRoutedExperts),
    int top_k = static_cast<int>(Hy41Config::kTopKExperts),
    float swiglu_limit = Hy41Config::kSwigluLimit,
    cudaStream_t stream = nullptr,
    bool int4_repacked = false);

// Convenience overload accepting uint32_t packed weight pointers.
inline void launch_hy41_latent_moe_experts(
    const __nv_bfloat16* routed_in_bf16,
    const int32_t* topk_indices,
    const float* topk_weights,
    const uint32_t* gate_up_packed,
    const __nv_bfloat16* gate_up_scale_bf16,
    const uint32_t* down_packed,
    const __nv_bfloat16* down_scale_bf16,
    __nv_bfloat16* out_bf16,
    void* workspace,
    size_t workspace_bytes,
    int num_tokens,
    int moe_hidden_size = static_cast<int>(Hy41Config::kRoutedExpertHiddenSize),
    int moe_intermediate_size = static_cast<int>(Hy41Config::kMoeIntermediateSize),
    int num_experts = static_cast<int>(Hy41Config::kNumRoutedExperts),
    int top_k = static_cast<int>(Hy41Config::kTopKExperts),
    float swiglu_limit = Hy41Config::kSwigluLimit,
    cudaStream_t stream = nullptr,
    bool int4_repacked = false) {
    launch_hy41_latent_moe_experts(
        routed_in_bf16,
        topk_indices,
        topk_weights,
        reinterpret_cast<const int32_t*>(gate_up_packed),
        gate_up_scale_bf16,
        reinterpret_cast<const int32_t*>(down_packed),
        down_scale_bf16,
        out_bf16,
        workspace,
        workspace_bytes,
        num_tokens,
        moe_hidden_size,
        moe_intermediate_size,
        num_experts,
        top_k,
        swiglu_limit,
        stream,
        int4_repacked);
}

// Unclamped dense SwiGLU for layer 0 Dense MLP, shared experts, and DFly2.1 Dense MLP.
void launch_hy41_dense_swiglu(
    const __nv_bfloat16* gate_bf16, // [num_elements] BF16
    const __nv_bfloat16* up_bf16,   // [num_elements] BF16
    __nv_bfloat16* out_bf16,        // [num_elements] BF16
    size_t num_elements,
    cudaStream_t stream = nullptr);

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine::hy41
