#pragma once

#include "engine/core/dtype.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// ============================================================================
// Reusable SM120 OCP MXFP4 (FP4 E2M1 + UE8M0 block-32) Grouped MoE Operator
// Model-agnostic Layer-2 operator supporting arbitrary expert counts, hidden/
// intermediate dimensions (multiples of 32), optional biases, split-half or
// interleaved gate/up layouts, and standard or clamped/OAI SwiGLU activations.
// ============================================================================

inline constexpr int kMxfp4BlockSize = 32;
inline constexpr int kMxfp4BytesPerBlock = 16;
inline constexpr size_t kMxfp4MoeWorkspaceAlign = 256u;

enum class Mxfp4GluKind : uint8_t {
    None = 0,              // SiLU(gate) * up (reserved alias when alpha=1, limit<=0)
    SiLU = 1,              // silu(gate) * up
    ClampedSwiGLU = 2,     // (min(g, limit) * sigmoid(min(g, limit))) * clamp(u, -limit, limit)
    OaiClampedSwiGLU = 3,  // (min(g, limit) * sigmoid(alpha * min(g, limit))) * (clamp(u, -limit, limit) + up_offset)
};

enum class Mxfp4GateUpLayout : uint8_t {
    SplitHalf = 0,   // rows [0, I) = gate, rows [I, 2*I) = up
    Interleaved = 1, // row 2*j = gate[j], row 2*j + 1 = up[j] (OpenAI gpt-oss layout)
};

// Portable CPU OCP MXFP4 E2M1 + UE8M0 decode helpers.
inline constexpr float mxfp4_e2m1_nibble_to_f32(uint8_t nibble) noexcept {
    constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nibble & 0xFu];
}

inline float mxfp4_ue8m0_scale_to_f32(uint8_t e) noexcept {
    if (e == 0u) {
        return std::bit_cast<float>(uint32_t{0x00400000u}); // 2^-127
    }
    if (e == 255u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return std::bit_cast<float>(static_cast<uint32_t>(e) << 23u);
}

// Decode one element at (row, col) from safetensors linear MXFP4 layout:
//   blocks: [rows, cols / 32, 16] U8 (low nibble = even col, high nibble = odd col)
//   scales: [rows, cols / 32] U8 (UE8M0)
inline float mxfp4_dequant_elem_cpu(
    const uint8_t* blocks,
    const uint8_t* scales,
    size_t row,
    size_t col,
    size_t cols) noexcept {
    const size_t num_blocks = cols / static_cast<size_t>(kMxfp4BlockSize);
    const size_t blk = col >> 5;
    const size_t in_blk = col & 31u;
    const size_t byte_idx =
        (row * num_blocks + blk) * static_cast<size_t>(kMxfp4BytesPerBlock) + (in_blk >> 1);
    const uint8_t packed = blocks[byte_idx];
    const uint8_t nib = (in_blk & 1u) ? static_cast<uint8_t>(packed >> 4u)
                                      : static_cast<uint8_t>(packed & 0xFu);
    return mxfp4_e2m1_nibble_to_f32(nib) * mxfp4_ue8m0_scale_to_f32(scales[row * num_blocks + blk]);
}

inline float mxfp4_eval_glu_f32(
    float gate,
    float up,
    Mxfp4GluKind kind,
    float alpha = 1.0f,
    float limit = 0.0f,
    float up_offset = 0.0f) noexcept {
    float g = gate;
    float u = up;
    float a = 1.0f;
    float u_off = 0.0f;

    if (kind == Mxfp4GluKind::ClampedSwiGLU || kind == Mxfp4GluKind::OaiClampedSwiGLU) {
        if (limit > 0.0f) {
            if (g > limit) g = limit;
            if (u > limit) u = limit;
            else if (u < -limit) u = -limit;
        }
        if (kind == Mxfp4GluKind::OaiClampedSwiGLU) {
            a = alpha;
            u_off = up_offset;
        }
    }

    const float ax = a * g;
    float glu = 0.0f;
    if (ax <= -88.0f) {
        glu = 0.0f;
    } else if (ax >= 88.0f) {
        glu = g;
    } else {
        glu = g / (1.0f + std::exp(-ax));
    }
    return glu * (u + u_off);
}

struct alignas(16) Mxfp4MoeTile {
    int32_t expert_id;
    int32_t start;
    int32_t count;
    int32_t pad;
};

struct Mxfp4MoeWorkspaceLayout {
    size_t act_offset = 0;           // [max_slots, intermediate_size] BF16
    size_t down_partial_offset = 0;  // [max_slots, hidden_size] FP32 (small M) or BF16 (large M)
    size_t counts_offset = 0;        // [num_experts] int32
    size_t offsets_offset = 0;       // [num_experts + 1] int32
    size_t cursors_offset = 0;       // [num_experts] int32
    size_t num_tiles_offset = 0;     // 256B slot for int32 tile count
    size_t sorted_tok_offset = 0;    // [max_slots] int32
    size_t sorted_w_offset = 0;      // [max_slots] float
    size_t inverse_map_offset = 0;   // [max_slots] int32
    size_t tiles_offset = 0;         // [max_tiles] Mxfp4MoeTile
    size_t total_bytes = 0;
    int max_tiles = 0;
    bool down_partial_fp32 = true;
};

inline constexpr int kMxfp4MoeFp32PartialMaxTokens = 64;
inline constexpr int kMxfp4MoeDefaultTileM = 16;

inline constexpr size_t mxfp4_align_up(size_t value, size_t alignment) noexcept {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

inline constexpr Mxfp4MoeWorkspaceLayout compute_mxfp4_moe_workspace_layout(
    int max_tokens,
    int top_k,
    int hidden_size,
    int intermediate_size,
    int num_experts,
    int tile_m = kMxfp4MoeDefaultTileM) noexcept {
    Mxfp4MoeWorkspaceLayout l{};
    if (max_tokens <= 0 || top_k <= 0 || hidden_size <= 0 ||
        intermediate_size <= 0 || num_experts <= 0) {
        return l;
    }
    const size_t max_slots =
        static_cast<size_t>(max_tokens) * static_cast<size_t>(top_k);
    const size_t act_bytes = mxfp4_align_up(
        max_slots * static_cast<size_t>(intermediate_size) * sizeof(uint16_t),
        kMxfp4MoeWorkspaceAlign);

    l.down_partial_fp32 = (max_tokens <= kMxfp4MoeFp32PartialMaxTokens);
    const size_t down_elem = l.down_partial_fp32 ? sizeof(float) : sizeof(uint16_t);
    const size_t down_bytes = mxfp4_align_up(
        max_slots * static_cast<size_t>(hidden_size) * down_elem,
        kMxfp4MoeWorkspaceAlign);

    size_t off = 0;
    l.act_offset = off;
    off += act_bytes;
    l.down_partial_offset = off;
    off += down_bytes;

    const int eff_tile_m = tile_m > 0 ? tile_m : kMxfp4MoeDefaultTileM;
    const size_t t_bound_a = max_slots;
    const size_t t_bound_b =
        (max_slots + static_cast<size_t>(eff_tile_m) - 1u) / static_cast<size_t>(eff_tile_m) +
        static_cast<size_t>(num_experts);
    l.max_tiles = static_cast<int>(t_bound_a < t_bound_b ? t_bound_a : t_bound_b);

    l.counts_offset = off;
    off += mxfp4_align_up(static_cast<size_t>(num_experts) * sizeof(int32_t), kMxfp4MoeWorkspaceAlign);
    l.offsets_offset = off;
    off += mxfp4_align_up(static_cast<size_t>(num_experts + 1) * sizeof(int32_t), kMxfp4MoeWorkspaceAlign);
    l.cursors_offset = off;
    off += mxfp4_align_up(static_cast<size_t>(num_experts) * sizeof(int32_t), kMxfp4MoeWorkspaceAlign);
    l.num_tiles_offset = off;
    off += kMxfp4MoeWorkspaceAlign;
    l.sorted_tok_offset = off;
    off += mxfp4_align_up(max_slots * sizeof(int32_t), kMxfp4MoeWorkspaceAlign);
    l.sorted_w_offset = off;
    off += mxfp4_align_up(max_slots * sizeof(float), kMxfp4MoeWorkspaceAlign);
    l.inverse_map_offset = off;
    off += mxfp4_align_up(max_slots * sizeof(int32_t), kMxfp4MoeWorkspaceAlign);
    l.tiles_offset = off;
    off += mxfp4_align_up(static_cast<size_t>(l.max_tiles) * sizeof(Mxfp4MoeTile), kMxfp4MoeWorkspaceAlign);

    l.total_bytes = off;
    return l;
}

inline constexpr size_t mxfp4_moe_workspace_bytes(
    int max_tokens,
    int top_k,
    int hidden_size,
    int intermediate_size,
    int num_experts) noexcept {
    return compute_mxfp4_moe_workspace_layout(
        max_tokens, top_k, hidden_size, intermediate_size, num_experts, kMxfp4MoeDefaultTileM).total_bytes;
}

// Pure-CPU reference implementation (exact FP32 accumulation).
inline void mxfp4_moe_cpu(
    const float* x,                          // [num_tokens, hidden_size]
    float* out_or_residual,                  // [num_tokens, hidden_size]
    bool fuse_residual_add,                  // true => out_or_residual += moe_out
    const int32_t* topk_ids,                 // [num_tokens, top_k]
    const float* topk_weights,               // [num_tokens, top_k]
    const uint8_t* gate_up_blocks,           // [num_experts, 2*I, H/32, 16]
    const uint8_t* gate_up_scales,           // [num_experts, 2*I, H/32]
    const float* gate_up_bias,               // optional [num_experts, 2*I]
    const uint8_t* down_blocks,              // [num_experts, H, I/32, 16]
    const uint8_t* down_scales,              // [num_experts, H, I/32]
    const float* down_bias,                  // optional [num_experts, H]
    int num_tokens,
    int top_k,
    int num_experts,
    int hidden_size,
    int intermediate_size,
    Mxfp4GluKind glu_kind = Mxfp4GluKind::OaiClampedSwiGLU,
    Mxfp4GateUpLayout gate_up_layout = Mxfp4GateUpLayout::Interleaved,
    float swiglu_alpha = 1.702f,
    float swiglu_limit = 7.0f,
    float up_offset = 1.0f,
    const float* post_rmsnorm_weight = nullptr,
    float* post_rmsnorm_out = nullptr,
    float post_rmsnorm_eps = 1.0e-5f,
    bool post_rmsnorm_add_unit_offset = false) {
    if (num_tokens <= 0 || top_k <= 0) {
        return;
    }
    if (hidden_size <= 0 || intermediate_size <= 0 || num_experts <= 0 ||
        (hidden_size % kMxfp4BlockSize) != 0 || (intermediate_size % kMxfp4BlockSize) != 0) {
        throw std::invalid_argument("mxfp4_moe_cpu: invalid dimensions");
    }
    if (post_rmsnorm_out != nullptr && post_rmsnorm_weight == nullptr) {
        throw std::invalid_argument(
            "mxfp4_moe_cpu: post_rmsnorm_weight must be non-null when post_rmsnorm_out is set");
    }
    const bool do_post_rmsnorm =
        (post_rmsnorm_weight != nullptr && post_rmsnorm_out != nullptr);
    if (do_post_rmsnorm &&
        (!std::isfinite(post_rmsnorm_eps) || post_rmsnorm_eps < 0.0f)) {
        throw std::invalid_argument("mxfp4_moe_cpu: post_rmsnorm_eps must be finite and >= 0");
    }

    const size_t H = static_cast<size_t>(hidden_size);
    const size_t I = static_cast<size_t>(intermediate_size);
    const size_t two_I = 2u * I;
    const size_t h_blk = H / static_cast<size_t>(kMxfp4BlockSize);
    const size_t i_blk = I / static_cast<size_t>(kMxfp4BlockSize);
    const size_t gu_blk_stride = two_I * h_blk * static_cast<size_t>(kMxfp4BytesPerBlock);
    const size_t gu_scl_stride = two_I * h_blk;
    const size_t dn_blk_stride = H * i_blk * static_cast<size_t>(kMxfp4BytesPerBlock);
    const size_t dn_scl_stride = H * i_blk;

    std::vector<float> act(I, 0.0f);
    std::vector<float> acc(H, 0.0f);

    for (int t = 0; t < num_tokens; ++t) {
        const float* xr = x + static_cast<size_t>(t) * H;
        std::fill(acc.begin(), acc.end(), 0.0f);

        for (int k = 0; k < top_k; ++k) {
            const size_t slot = static_cast<size_t>(t) * static_cast<size_t>(top_k) + static_cast<size_t>(k);
            const int32_t eid = topk_ids[slot];
            const float ew = topk_weights[slot];
            if (eid < 0 || eid >= num_experts) {
                throw std::invalid_argument("mxfp4_moe_cpu: expert id out of range");
            }
            const size_t e = static_cast<size_t>(eid);
            const uint8_t* gu_b = gate_up_blocks + e * gu_blk_stride;
            const uint8_t* gu_s = gate_up_scales + e * gu_scl_stride;
            const float* gu_bias = gate_up_bias ? (gate_up_bias + e * two_I) : nullptr;
            const uint8_t* dn_b = down_blocks + e * dn_blk_stride;
            const uint8_t* dn_s = down_scales + e * dn_scl_stride;
            const float* dn_bias = down_bias ? (down_bias + e * H) : nullptr;

            for (size_t j = 0; j < I; ++j) {
                const size_t g_row = (gate_up_layout == Mxfp4GateUpLayout::Interleaved) ? (2u * j) : j;
                const size_t u_row = (gate_up_layout == Mxfp4GateUpLayout::Interleaved) ? (2u * j + 1u) : (I + j);
                double g_sum = gu_bias ? static_cast<double>(gu_bias[g_row]) : 0.0;
                double u_sum = gu_bias ? static_cast<double>(gu_bias[u_row]) : 0.0;
                for (size_t h = 0; h < H; ++h) {
                    const double xv = static_cast<double>(xr[h]);
                    g_sum += xv * static_cast<double>(mxfp4_dequant_elem_cpu(gu_b, gu_s, g_row, h, H));
                    u_sum += xv * static_cast<double>(mxfp4_dequant_elem_cpu(gu_b, gu_s, u_row, h, H));
                }
                act[j] = mxfp4_eval_glu_f32(
                    static_cast<float>(g_sum),
                    static_cast<float>(u_sum),
                    glu_kind, swiglu_alpha, swiglu_limit, up_offset);
            }

            for (size_t h = 0; h < H; ++h) {
                double d_sum = dn_bias ? static_cast<double>(dn_bias[h]) : 0.0;
                for (size_t j = 0; j < I; ++j) {
                    d_sum += static_cast<double>(act[j]) *
                             static_cast<double>(mxfp4_dequant_elem_cpu(dn_b, dn_s, h, j, I));
                }
                acc[h] += ew * static_cast<float>(d_sum);
            }
        }

        float* dst = out_or_residual + static_cast<size_t>(t) * H;
        double sq_sum = 0.0;
        for (size_t h = 0; h < H; ++h) {
            const float val = fuse_residual_add ? (dst[h] + acc[h]) : acc[h];
            dst[h] = val;
            if (do_post_rmsnorm) {
                sq_sum += static_cast<double>(val) * static_cast<double>(val);
            }
        }
        if (do_post_rmsnorm) {
            const float inv_rms =
                1.0f / std::sqrt(static_cast<float>(sq_sum / static_cast<double>(H)) +
                                 post_rmsnorm_eps);
            float* norm_dst = post_rmsnorm_out + static_cast<size_t>(t) * H;
            for (size_t h = 0; h < H; ++h) {
                const float w = post_rmsnorm_add_unit_offset
                                    ? (1.0f + post_rmsnorm_weight[h])
                                    : post_rmsnorm_weight[h];
                norm_dst[h] = dst[h] * inv_rms * w;
            }
        }
    }
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

struct Mxfp4ExpertWeightsView {
    const uint8_t* gate_up_blocks = nullptr;   // [num_experts, 2*I, H/32, 16] U8
    const uint8_t* gate_up_scales = nullptr;   // [num_experts, 2*I, H/32] U8 (UE8M0)
    const __nv_bfloat16* gate_up_bias = nullptr; // optional [num_experts, 2*I] BF16
    const uint8_t* down_blocks = nullptr;      // [num_experts, H, I/32, 16] U8
    const uint8_t* down_scales = nullptr;      // [num_experts, H, I/32] U8 (UE8M0)
    const __nv_bfloat16* down_bias = nullptr;  // optional [num_experts, H] BF16
    int32_t num_experts = 0;
    int32_t hidden_size = 0;
    int32_t intermediate_size = 0;
};

struct Mxfp4MoeParams {
    const __nv_bfloat16* x_bf16 = nullptr;            // [num_tokens, hidden_size]
    __nv_bfloat16* out_or_residual_bf16 = nullptr;    // [num_tokens, hidden_size]
    bool fuse_residual_add = false;                   // true => out_or_residual += moe_out

    const int32_t* topk_ids = nullptr;                // [num_tokens, top_k]
    const float* topk_weights = nullptr;              // [num_tokens, top_k]
    Mxfp4ExpertWeightsView weights{};

    int32_t num_tokens = 0;
    int32_t top_k = 0;

    Mxfp4GluKind glu_kind = Mxfp4GluKind::OaiClampedSwiGLU;
    Mxfp4GateUpLayout gate_up_layout = Mxfp4GateUpLayout::Interleaved;
    float swiglu_alpha = 1.702f;
    float swiglu_limit = 7.0f;
    float up_offset = 1.0f;

    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    bool pdl_wait = false;
    bool pdl_trigger = false;

    const __nv_bfloat16* post_rmsnorm_weight = nullptr; // optional [H]
    __nv_bfloat16* post_rmsnorm_out = nullptr;          // optional [M, H]
    float post_rmsnorm_eps = 1.0e-5f;
    bool post_rmsnorm_add_unit_offset = false;
};

// Launches high-throughput SM120 MXFP4 MoE forward pass:
//   - M == 1: zero-sort streaming 128-bit MXFP4 GEMV with fused paired GLU & reduce
//   - M >= 2: zero-sync GPU expert bucketing + register-tiled streaming GEMV for
//             sparse buckets (count <= 8) + SM120 BF16 Tensor Core W4A16 MMA
//             (strict FP32 accumulation, block-32 UE8M0 factoring) for dense buckets.
// Zero host synchronizations, CUDA-Graph safe, deterministic reduce (no atomicAdd).
void launch_mxfp4_moe(const Mxfp4MoeParams& params, cudaStream_t stream);

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
