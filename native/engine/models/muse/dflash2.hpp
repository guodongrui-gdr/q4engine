#pragma once

#include "engine/core/arena.hpp"
#include "engine/core/dtype.hpp"
#include "engine/core/fast_loader.hpp"
#include "engine/models/muse/weights.hpp"
#include "engine/ops/nvfp4_gemm.hpp"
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
#include "engine/core/cuda_raii.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// ============================================================================
// Muse Glimmer 1.5 30B NVFP4 DFlash2-16 Additional Runtime Constants
// Core architectural dimensions (kMuseDFlash2Layers=5, Hidden=6656,
// Intermediate=19968, Vocab=202048, QHeads=32, KvHeads=8, HeadDim=128,
// BlockSize=16, MaskTokenId=201818, SlidingWindow=2048, ConvGroups=416,
// ConvProjRows=1664, SelectorRank=256, SelectorTopK=16, RmsEps=1e-5,
// RopeTheta=500000) live in engine/models/muse/weights.hpp.
// ============================================================================
inline constexpr size_t kMuseDFlash2WindowLeft = kMuseDFlash2SlidingWindow - 1u; // 2047
inline constexpr bool kMuseDFlash2IsCausal = false; // config.json: "is_causal": false (bidirectional block)
inline constexpr float kMuseDFlash2AttnScale = 0.08838834764831845f; // 128^-0.5

// Sliding-window GQA split-K stride: 12 partials for B <= 2, 4 for B >= 3.
inline constexpr int muse_df_attn_split_k(int batch_size) noexcept {
    return (batch_size <= 2) ? 12 : 4;
}

// BF16 Draft KV ring buffer bytes per sequence slot:
// 5 layers * 2 (K, V) * 2048 window * 8 KV heads * 128 head_dim * 2 bytes = 41,943,040 B (40 MiB).
inline constexpr size_t kMuseDFlash2KvSlotBytes =
    kMuseDFlash2Layers * 2u * kMuseDFlash2SlidingWindow * kMuseDFlash2KvHeads *
    kMuseDFlash2HeadDim * sizeof(uint16_t);
inline constexpr size_t kMuseDFlash2KvHalfSlotElems =
    kMuseDFlash2Layers * kMuseDFlash2KvHeads * kMuseDFlash2SlidingWindow *
    kMuseDFlash2HeadDim; // 10,485,760 BF16

// Pre-computed speculative context KV staging layout per candidate token:
// [5 layers, 2 (K, V), 8 KV heads, 128 head_dim] BF16 = 10,240 BF16 (20,480 B; 16 tok = 320 KiB).
inline constexpr size_t kMuseDFlash2PrecommitKvPerTokenElems =
    kMuseDFlash2Layers * 2u * kMuseDFlash2KvHeads * kMuseDFlash2HeadDim; // 10,240 BF16

// ============================================================================
// Portable BF16 scalar helpers (muse_df_-prefixed to avoid header collisions)
// ============================================================================
inline constexpr float muse_df_bf16_bits_to_f32(uint16_t raw) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(raw) << 16);
}

inline uint16_t muse_df_f32_to_bf16_bits(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u); // RNE
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float muse_df_round_bf16_f32(float v) noexcept {
    return muse_df_bf16_bits_to_f32(muse_df_f32_to_bf16_bits(v));
}

// ============================================================================
// Pure-CPU Budget & Workspace Planners
// ============================================================================
struct MuseDFlash2Budget {
    size_t weights_bytes{};
    size_t kv_cache_bytes{};
    size_t workspace_bytes{};

    size_t total_vram_bytes() const noexcept {
        return weights_bytes + kv_cache_bytes + workspace_bytes;
    }
};

// Pure-CPU exact pre-commit persistent staging + scratch planner (zero temporary pool conflict).
size_t calculate_muse_dflash2_precommit_bytes(size_t max_batch_size = 1);

// Pure-CPU exact temporary memory pool + pre-commit buffer size planner.
size_t calculate_muse_dflash2_workspace_bytes(size_t max_batch_size = 1);

// Pure-CPU exact VRAM budget calculator for Muse DFlash2-16 weights, Draft KV, and workspace.
MuseDFlash2Budget calculate_muse_dflash2_budget(
    size_t max_kv_slots,
    size_t max_batch_size = 1,
    const MuseLoadOptions& load_opts = {});

// ============================================================================
// Pure-CPU FP32/BF16/NVFP4 Reference Implementation (unit tests & golden parity)
// ============================================================================
struct MuseDFlash2CpuNvfp4Weight {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<uint8_t> data;  // [rows, cols / 2] packed E2M1 (lo = even col, hi = odd col)
    std::vector<uint8_t> scale; // [rows, cols / 16] FP8 E4M3FN block-16 scales
    float scale_2 = 1.0f;       // FP32 per-tensor scale (dequant = e2m1 * fp8_scale * scale_2)
};

// Pure-CPU NVFP4 row dequantization -> BF16 (with optional extra scalar multiplier).
inline void muse_dflash2_dequant_nvfp4_row_cpu(
    const MuseDFlash2CpuNvfp4Weight& w,
    size_t row,
    std::span<uint16_t> out_bf16,
    float extra_scale = 1.0f) {
    if (row >= w.rows || out_bf16.size() < w.cols ||
        (w.cols % static_cast<size_t>(kNvfp4BlockSize)) != 0u) {
        throw std::invalid_argument("muse_dflash2_dequant_nvfp4_row_cpu: invalid args");
    }
    const size_t half_cols = w.cols / 2u;
    const size_t num_groups = w.cols / static_cast<size_t>(kNvfp4BlockSize);
    const uint8_t* data_row = w.data.data() + row * half_cols;
    const uint8_t* scale_row = w.scale.data() + row * num_groups;
    const float s2 = w.scale_2 * extra_scale;

    for (size_t g = 0; g < num_groups; ++g) {
        const float gs = fp8_e4m3fn_to_f32(scale_row[g]) * s2;
        const size_t col_base = g * static_cast<size_t>(kNvfp4BlockSize);
        const size_t byte_base = col_base / 2u;
        for (size_t b = 0; b < static_cast<size_t>(kNvfp4BlockSize) / 2u; ++b) {
            const uint8_t packed = data_row[byte_base + b];
            const float v0 = fp4_e2m1_nibble_to_f32(packed & 0xFu) * gs;
            const float v1 = fp4_e2m1_nibble_to_f32(packed >> 4) * gs;
            out_bf16[col_base + 2u * b] = muse_df_f32_to_bf16_bits(v0);
            out_bf16[col_base + 2u * b + 1u] = muse_df_f32_to_bf16_bits(v1);
        }
    }
}

// Pure-CPU W4A16 NVFP4 linear projection: Y[M, N] = X[M, K] @ dequant(W[N, K])^T (FP32 accum -> BF16).
inline void muse_dflash2_linear_nvfp4_cpu(
    std::span<const uint16_t> x,
    const MuseDFlash2CpuNvfp4Weight& w,
    std::span<uint16_t> y,
    size_t m) {
    const size_t n = w.rows;
    const size_t k = w.cols;
    if (k == 0 || (k % static_cast<size_t>(kNvfp4BlockSize)) != 0u ||
        x.size() < m * k || y.size() < m * n) {
        throw std::invalid_argument("muse_dflash2_linear_nvfp4_cpu: invalid shapes");
    }
    const size_t half_k = k / 2u;
    const size_t num_groups = k / static_cast<size_t>(kNvfp4BlockSize);
    const float s2 = w.scale_2;
    for (size_t row = 0; row < m; ++row) {
        const uint16_t* x_row = x.data() + row * k;
        for (size_t col = 0; col < n; ++col) {
            const uint8_t* w_row = w.data.data() + col * half_k;
            const uint8_t* sc_row = w.scale.data() + col * num_groups;
            float acc = 0.0f;
            for (size_t g = 0; g < num_groups; ++g) {
                const float gs = fp8_e4m3fn_to_f32(sc_row[g]) * s2;
                float g_dot = 0.0f;
                const size_t kb = g * static_cast<size_t>(kNvfp4BlockSize);
                const size_t bb = kb / 2u;
                for (size_t b = 0; b < static_cast<size_t>(kNvfp4BlockSize) / 2u; ++b) {
                    const uint8_t packed = w_row[bb + b];
                    g_dot += muse_df_bf16_bits_to_f32(x_row[kb + 2u * b]) *
                             fp4_e2m1_nibble_to_f32(packed & 0xFu);
                    g_dot += muse_df_bf16_bits_to_f32(x_row[kb + 2u * b + 1u]) *
                             fp4_e2m1_nibble_to_f32(packed >> 4);
                }
                acc = std::fmaf(g_dot, gs, acc);
            }
            y[row * n + col] = muse_df_f32_to_bf16_bits(acc);
        }
    }
}

// Pure-CPU W4A16 NVFP4 LM Head Top-K (with Nvfp4LmHeadEpilogue: output_multiplier & softcap).
inline void muse_dflash2_lm_head_nvfp4_topk_cpu(
    std::span<const uint16_t> x_bf16,
    const MuseDFlash2CpuNvfp4Weight& lm_head,
    std::span<float> out_vals,
    std::span<int32_t> out_ids,
    size_t m,
    size_t top_k = kMuseDFlash2SelectorTopK,
    const Nvfp4LmHeadEpilogue& epilogue = {}) {
    const size_t n = lm_head.rows;
    const size_t k = lm_head.cols;
    if (m == 0 || n == 0 || k == 0 || (k % static_cast<size_t>(kNvfp4BlockSize)) != 0u ||
        top_k == 0 || top_k > n ||
        x_bf16.size() < m * k || out_vals.size() < m * top_k || out_ids.size() < m * top_k) {
        throw std::invalid_argument("muse_dflash2_lm_head_nvfp4_topk_cpu: invalid shapes");
    }
    struct Cand {
        float val;
        int32_t id;
    };
    auto better = [](const Cand& a, const Cand& b) noexcept {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    const size_t half_k = k / 2u;
    const size_t num_groups = k / static_cast<size_t>(kNvfp4BlockSize);
    const float s2 = lm_head.scale_2;
    std::vector<Cand> buf(top_k);

    for (size_t row = 0; row < m; ++row) {
        const uint16_t* x_row = x_bf16.data() + row * k;
        size_t count = 0;
        for (size_t col = 0; col < n; ++col) {
            const uint8_t* w_row = lm_head.data.data() + col * half_k;
            const uint8_t* sc_row = lm_head.scale.data() + col * num_groups;
            float acc = 0.0f;
            for (size_t g = 0; g < num_groups; ++g) {
                const float gs = fp8_e4m3fn_to_f32(sc_row[g]) * s2;
                float g_dot = 0.0f;
                const size_t kb = g * static_cast<size_t>(kNvfp4BlockSize);
                const size_t bb = kb / 2u;
                for (size_t b = 0; b < static_cast<size_t>(kNvfp4BlockSize) / 2u; ++b) {
                    const uint8_t packed = w_row[bb + b];
                    g_dot += muse_df_bf16_bits_to_f32(x_row[kb + 2u * b]) *
                             fp4_e2m1_nibble_to_f32(packed & 0xFu);
                    g_dot += muse_df_bf16_bits_to_f32(x_row[kb + 2u * b + 1u]) *
                             fp4_e2m1_nibble_to_f32(packed >> 4);
                }
                acc = std::fmaf(g_dot, gs, acc);
            }
            const float logit = nvfp4_apply_lm_head_epilogue(acc, epilogue);
            const Cand cand{logit, static_cast<int32_t>(col)};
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

// Standard RMSNorm (w * x / rms):
//   y[t, i] = BF16(FP32(x[t, i]) * rsqrt(mean(FP32(x[t, :])^2) + eps) * FP32(w[i]))
inline void muse_dflash2_rms_norm_cpu(
    std::span<const uint16_t> x,
    std::span<const uint16_t> weight,
    std::span<uint16_t> out,
    size_t num_rows,
    size_t dim,
    float eps = kMuseDFlash2RmsEps) {
    if (dim == 0 || x.size() < num_rows * dim ||
        weight.size() != dim || out.size() < num_rows * dim) {
        throw std::invalid_argument("muse_dflash2_rms_norm_cpu: invalid shapes");
    }
    for (size_t r = 0; r < num_rows; ++r) {
        const size_t base = r * dim;
        float sum_sq = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            const float v = muse_df_bf16_bits_to_f32(x[base + i]);
            sum_sq += v * v;
        }
        const float rstd = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
        for (size_t i = 0; i < dim; ++i) {
            const float v = muse_df_bf16_bits_to_f32(x[base + i]);
            const float w = muse_df_bf16_bits_to_f32(weight[i]);
            out[base + i] = muse_df_f32_to_bf16_bits(v * rstd * w);
        }
    }
}

// NeoX-style RoPE (full rotary, pairs (i, i + D/2), FP32 trig -> BF16).
inline void muse_dflash2_rope_neox_cpu(
    std::span<const uint16_t> x,
    std::span<const int32_t> positions,
    std::span<uint16_t> out,
    size_t num_tokens,
    size_t num_heads,
    size_t head_dim = kMuseDFlash2HeadDim,
    float theta = kMuseDFlash2RopeTheta) {
    if (head_dim == 0 || (head_dim % 2u) != 0 ||
        positions.size() < num_tokens ||
        x.size() < num_tokens * num_heads * head_dim ||
        out.size() < num_tokens * num_heads * head_dim) {
        throw std::invalid_argument("muse_dflash2_rope_neox_cpu: invalid shapes");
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
                const float x1 = muse_df_bf16_bits_to_f32(x[base + i]);
                const float x2 = muse_df_bf16_bits_to_f32(x[base + half + i]);
                out[base + i] = muse_df_f32_to_bf16_bits(x1 * c - x2 * s);
                out[base + half + i] = muse_df_f32_to_bf16_bits(x2 * c + x1 * s);
            }
        }
    }
}

// Grouped Dynamic Causal Conv (k=2, g=16, strictly block-local within block_size).
// x:     [num_tokens, hidden_size] BF16 (num_tokens = B * block_size)
// delta: [num_tokens, 2 (side), 2 (tap), G] BF16 (full kernel_projection output)
// base:  [2 (side), 2 (tap), hidden_size] BF16
// side:  0 = pre-sublayer (in), 1 = post-sublayer (out).
inline void muse_dflash2_grouped_dynamic_conv_cpu(
    std::span<const uint16_t> x,
    std::span<const uint16_t> delta_both_sides,
    std::span<const uint16_t> base_both_sides,
    std::span<uint16_t> out,
    size_t num_tokens,
    size_t block_size,
    int side,
    size_t hidden_size = kMuseDFlash2Hidden,
    size_t group_size = kMuseDFlash2ConvGroupSize) {
    if (block_size == 0 || hidden_size == 0 || group_size == 0 ||
        (hidden_size % group_size) != 0 || (side != 0 && side != 1)) {
        throw std::invalid_argument("muse_dflash2_grouped_dynamic_conv_cpu: invalid config");
    }
    const size_t groups = hidden_size / group_size;
    const size_t delta_row_stride = 2u * 2u * groups;
    if (x.size() < num_tokens * hidden_size ||
        delta_both_sides.size() < num_tokens * delta_row_stride ||
        base_both_sides.size() < 2u * 2u * hidden_size ||
        out.size() < num_tokens * hidden_size) {
        throw std::invalid_argument("muse_dflash2_grouped_dynamic_conv_cpu: invalid shapes");
    }
    const size_t base_s_off = static_cast<size_t>(side) * 2u * hidden_size;
    const size_t delta_s_off = static_cast<size_t>(side) * 2u * groups;
    for (size_t t = 0; t < num_tokens; ++t) {
        const size_t m = t % block_size;
        const size_t x_off = t * hidden_size;
        const size_t d_off = t * delta_row_stride + delta_s_off;
        for (size_t c = 0; c < hidden_size; ++c) {
            const size_t g = c / group_size;
            const float c0 = muse_df_bf16_bits_to_f32(base_both_sides[base_s_off + c]) +
                             muse_df_bf16_bits_to_f32(delta_both_sides[d_off + g]);
            float acc = c0 * muse_df_bf16_bits_to_f32(x[x_off + c]);
            if (m >= 1u) {
                const float c1 =
                    muse_df_bf16_bits_to_f32(base_both_sides[base_s_off + hidden_size + c]) +
                    muse_df_bf16_bits_to_f32(delta_both_sides[d_off + groups + g]);
                acc += c1 * muse_df_bf16_bits_to_f32(x[(t - 1u) * hidden_size + c]);
            }
            out[x_off + c] = muse_df_f32_to_bf16_bits(acc);
        }
    }
}

// Pure-CPU BF16 linear projection: Y[M, N] = X[M, K] @ W[N, K]^T (FP32 accum -> BF16).
inline void muse_dflash2_linear_bf16_cpu(
    std::span<const uint16_t> x,
    std::span<const uint16_t> w,
    std::span<uint16_t> y,
    size_t m,
    size_t n,
    size_t k) {
    if (x.size() < m * k || w.size() < n * k || y.size() < m * n) {
        throw std::invalid_argument("muse_dflash2_linear_bf16_cpu: invalid shapes");
    }
    for (size_t row = 0; row < m; ++row) {
        const size_t x_off = row * k;
        const size_t y_off = row * n;
        for (size_t col = 0; col < n; ++col) {
            const size_t w_off = col * k;
            float acc = 0.0f;
            for (size_t kk = 0; kk < k; ++kk) {
                acc += muse_df_bf16_bits_to_f32(x[x_off + kk]) *
                       muse_df_bf16_bits_to_f32(w[w_off + kk]);
            }
            y[y_off + col] = muse_df_f32_to_bf16_bits(acc);
        }
    }
}

// Pure-CPU sliding-window GQA attention over ring-buffered context KV + block self-KV.
// Supports both bidirectional block attention (`is_causal = false`, Muse Glimmer default)
// and strictly causal block attention (`is_causal = true`).
inline void muse_dflash2_sliding_gqa_cpu(
    std::span<const uint16_t> q,
    std::span<const uint16_t> k_self,
    std::span<const uint16_t> v_self,
    std::span<const uint16_t> k_ring,
    std::span<const uint16_t> v_ring,
    std::span<uint16_t> out,
    size_t block_size,
    int32_t prefix_len,
    int32_t kv_valid_start = 0,
    bool is_causal = kMuseDFlash2IsCausal,
    size_t num_q_heads = kMuseDFlash2QHeads,
    size_t num_kv_heads = kMuseDFlash2KvHeads,
    size_t head_dim = kMuseDFlash2HeadDim,
    size_t window_size = kMuseDFlash2SlidingWindow) {
    if (block_size == 0 || num_q_heads == 0 || num_kv_heads == 0 ||
        (num_q_heads % num_kv_heads) != 0 || head_dim == 0 || window_size == 0 ||
        prefix_len < 0 || kv_valid_start < 0) {
        throw std::invalid_argument("muse_dflash2_sliding_gqa_cpu: invalid config");
    }
    const size_t gqa_group = num_q_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int32_t w_left = static_cast<int32_t>(window_size - 1u);
    std::vector<float> acc(head_dim);

    for (size_t m = 0; m < block_size; ++m) {
        const int32_t q_pos = prefix_len + static_cast<int32_t>(m);
        const int32_t ctx_start =
            std::max(kv_valid_start, std::max<int32_t>(0, q_pos - w_left));
        const int32_t ctx_end = prefix_len;
        const size_t self_end = is_causal ? (m + 1u) : block_size;

        for (size_t qh = 0; qh < num_q_heads; ++qh) {
            const size_t kvh = qh / gqa_group;
            const size_t q_off = (m * num_q_heads + qh) * head_dim;
            float max_s = -std::numeric_limits<float>::infinity();
            float sum_l = 0.0f;
            std::fill(acc.begin(), acc.end(), 0.0f);

            auto attend_kv = [&](const uint16_t* k_ptr, const uint16_t* v_ptr) {
                float dot = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    dot += muse_df_bf16_bits_to_f32(q[q_off + d]) *
                           muse_df_bf16_bits_to_f32(k_ptr[d]);
                }
                const float s = dot * scale;
                const float new_m = std::fmax(max_s, s);
                const float alpha = (sum_l == 0.0f) ? 0.0f : std::exp(max_s - new_m);
                const float p = std::exp(s - new_m);
                sum_l = sum_l * alpha + p;
                max_s = new_m;
                for (size_t d = 0; d < head_dim; ++d) {
                    acc[d] = acc[d] * alpha + p * muse_df_bf16_bits_to_f32(v_ptr[d]);
                }
            };

            // 1. Cached target context KV in [ctx_start, prefix_len - 1]
            for (int32_t kp = ctx_start; kp < ctx_end; ++kp) {
                const size_t ring_idx = static_cast<size_t>(kp) % window_size;
                const size_t kv_off = (kvh * window_size + ring_idx) * head_dim;
                attend_kv(k_ring.data() + kv_off, v_ring.data() + kv_off);
            }
            // 2. Transient block self-KV in [0..self_end-1]
            for (size_t j = 0; j < self_end; ++j) {
                const int32_t kp = prefix_len + static_cast<int32_t>(j);
                if ((q_pos - kp) <= w_left) {
                    const size_t kv_off = (j * num_kv_heads + kvh) * head_dim;
                    attend_kv(k_self.data() + kv_off, v_self.data() + kv_off);
                }
            }

            const float inv_l = (sum_l > 0.0f) ? (1.0f / sum_l) : 0.0f;
            const size_t out_off = (m * num_q_heads + qh) * head_dim;
            for (size_t d = 0; d < head_dim; ++d) {
                out[out_off + d] = muse_df_f32_to_bf16_bits(acc[d] * inv_l);
            }
        }
    }
}

// Pure-CPU Low-Rank Candidate Selector (rank R=256, top_k K=16, gamma <= 15) for one sequence.
inline void muse_dflash2_candidate_selector_cpu(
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
    size_t vocab_size = kMuseDFlash2Vocab,
    size_t rank = kMuseDFlash2SelectorRank,
    size_t top_k = kMuseDFlash2SelectorTopK,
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
        throw std::invalid_argument("muse_dflash2_candidate_selector_cpu: invalid shapes");
    }
    const bool use_greedy = greedy || !(temperature > 0.0f);
    if (!use_greedy && uniforms.size() < gamma) {
        throw std::invalid_argument("muse_dflash2_candidate_selector_cpu: missing uniforms");
    }
    if (anchor_id < 0 || static_cast<size_t>(anchor_id) >= vocab_size) {
        throw std::out_of_range("muse_dflash2_candidate_selector_cpu: anchor_id out of range");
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
            const float prod = muse_df_bf16_bits_to_f32(pred_codebook[p_off + r]) *
                               muse_df_bf16_bits_to_f32(hp[h_off + r]);
            ctx[r] = muse_df_round_bf16_f32(prod);
        }
        for (size_t c = 0; c < top_k; ++c) {
            const int32_t cid = cand_ids[e * top_k + c];
            if (cid < 0 || static_cast<size_t>(cid) >= vocab_size) {
                throw std::out_of_range("muse_dflash2_candidate_selector_cpu: cand_id out of range");
            }
            const size_t s_off = static_cast<size_t>(cid) * rank;
            float dot = 0.0f;
            for (size_t r = 0; r < rank; ++r) {
                dot += ctx[r] * muse_df_bf16_bits_to_f32(succ_codebook[s_off + r]);
            }
            scores[c] = unary_vals[e * top_k + c] + muse_df_round_bf16_f32(dot);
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

// ============================================================================
// Pure-CPU Full Reference Model Container (small-dim & real-weight parity)
// ============================================================================
struct MuseDFlash2CpuLayerWeights {
    std::vector<uint16_t> input_layernorm;
    std::vector<uint16_t> post_attention_layernorm;
    MuseDFlash2CpuNvfp4Weight q_proj;
    MuseDFlash2CpuNvfp4Weight k_proj;
    MuseDFlash2CpuNvfp4Weight v_proj;
    MuseDFlash2CpuNvfp4Weight o_proj;
    std::vector<uint16_t> q_norm;
    std::vector<uint16_t> k_norm;
    std::vector<uint16_t> attn_conv_base;
    std::vector<uint16_t> attn_conv_proj;
    std::vector<uint16_t> mlp_conv_base;
    std::vector<uint16_t> mlp_conv_proj;
    MuseDFlash2CpuNvfp4Weight mlp_gate_proj;
    MuseDFlash2CpuNvfp4Weight mlp_up_proj;
    MuseDFlash2CpuNvfp4Weight mlp_down_proj;
};

struct MuseDFlash2CpuConfig {
    size_t num_layers = kMuseDFlash2Layers;
    size_t hidden_size = kMuseDFlash2Hidden;
    size_t intermediate_size = kMuseDFlash2Intermediate;
    size_t target_feature_dim = kMuseDFlash2FcInDim;
    size_t num_q_heads = kMuseDFlash2QHeads;
    size_t num_kv_heads = kMuseDFlash2KvHeads;
    size_t head_dim = kMuseDFlash2HeadDim;
    size_t sliding_window = kMuseDFlash2SlidingWindow;
    size_t conv_group_size = kMuseDFlash2ConvGroupSize;
    size_t selector_rank = kMuseDFlash2SelectorRank;
    size_t selector_top_k = kMuseDFlash2SelectorTopK;
    size_t vocab_size = kMuseDFlash2Vocab;
    int32_t mask_token_id = kMuseDFlash2MaskTokenId;
    bool is_causal = kMuseDFlash2IsCausal;
    float rms_eps = kMuseDFlash2RmsEps;
    float rope_theta = kMuseDFlash2RopeTheta;
    float embed_scale = 1.0f;
    Nvfp4LmHeadEpilogue lm_head_epilogue{};
};

struct MuseDFlash2CpuWeights {
    MuseDFlash2CpuConfig cfg{};
    MuseDFlash2CpuNvfp4Weight fc;
    std::vector<uint16_t> hidden_norm;
    std::vector<uint16_t> norm;
    std::vector<uint16_t> selector_hidden_proj;
    std::vector<uint16_t> selector_pred_codebook;
    std::vector<uint16_t> selector_succ_codebook;
    std::vector<MuseDFlash2CpuLayerWeights> layers;
};

struct MuseDFlash2CpuKvCache {
    size_t num_layers{};
    size_t num_kv_heads{};
    size_t sliding_window{};
    size_t head_dim{};
    // [layer, kv_head, ring_pos, head_dim]
    std::vector<uint16_t> k_ring;
    std::vector<uint16_t> v_ring;

    void init(const MuseDFlash2CpuConfig& cfg) {
        num_layers = cfg.num_layers;
        num_kv_heads = cfg.num_kv_heads;
        sliding_window = cfg.sliding_window;
        head_dim = cfg.head_dim;
        const size_t total = num_layers * num_kv_heads * sliding_window * head_dim;
        k_ring.assign(total, 0u);
        v_ring.assign(total, 0u);
    }
};

// Pure-CPU context commit: target_aux [num_tokens, target_feature_dim] ->
// fc + hidden_norm + 5x(k/v proj + k_norm + RoPE) scatter into ring at pos % sliding_window.
void muse_dflash2_commit_context_cpu(
    const MuseDFlash2CpuWeights& weights,
    MuseDFlash2CpuKvCache& kv_cache,
    std::span<const uint16_t> target_aux,
    size_t num_tokens,
    int32_t start_pos,
    std::vector<uint16_t>* out_ctx_hidden = nullptr);

// Pure-CPU two-phase speculative context KV pre-commit reference.
struct MuseDFlash2CpuPrecomputedKv {
    size_t batch_size{};
    size_t block_size{};
    size_t num_layers{};
    size_t num_kv_heads{};
    size_t head_dim{};
    // [row = t * B + b, layer, kv(0=K,1=V), kvh, head_dim]
    std::vector<uint16_t> staging;
};

MuseDFlash2CpuPrecomputedKv muse_dflash2_precompute_context_cpu(
    const MuseDFlash2CpuWeights& weights,
    std::span<const uint16_t> step_major_target_aux,
    size_t batch_size,
    size_t block_size,
    std::span<const int32_t> start_positions);

void muse_dflash2_scatter_precomputed_kv_cpu(
    const MuseDFlash2CpuPrecomputedKv& precomputed,
    std::span<MuseDFlash2CpuKvCache> kv_caches,
    std::span<const int32_t> num_tokens, // empty => commit all block_size steps
    std::span<const int32_t> kv_slots,   // < 0 => skip lane
    std::span<const int32_t> start_positions);

struct MuseDFlash2CpuDraftResult {
    std::vector<uint16_t> final_hidden; // [block_size, hidden_size] BF16
    std::vector<int32_t> cand_ids;      // [block_size - 1, top_k]
    std::vector<float> unary_vals;      // [block_size - 1, top_k]
    std::vector<int32_t> draft_tokens;  // [block_size - 1]
    std::vector<float> draft_probs;     // [block_size - 1, top_k]
};

MuseDFlash2CpuDraftResult muse_dflash2_draft_block_cpu(
    const MuseDFlash2CpuWeights& weights,
    const MuseDFlash2CpuKvCache& kv_cache,
    const MuseDFlash2CpuNvfp4Weight& target_embed_tokens,
    const MuseDFlash2CpuNvfp4Weight* target_lm_head, // nullable => skip lm_head/selector
    int32_t anchor_token_id,
    int32_t prefix_len,
    size_t block_size = kMuseDFlash2BlockSize,
    int32_t kv_valid_start = 0,
    bool greedy = true,
    float temperature = 0.0f,
    std::span<const double> uniforms = {},
    float top_p = 1.0f);

// ============================================================================
// CUDA / SM120 Muse Glimmer DFlash2-16 Runtime API
// Zero runtime cudaMalloc, 100% CUDA-Graph safe, PDL-chained.
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

struct MuseDFlash2DraftParams {
    Nvfp4WeightView target_embed_tokens{}; // [202048, 6656] W4A16 NVFP4
    Nvfp4WeightView target_lm_head{};      // [202048, 6656] W4A16 NVFP4
    float embed_scale = 1.0f;              // locked with @muse-spec
    Nvfp4LmHeadEpilogue lm_head_epilogue{}; // locked with @muse-spec

    const int32_t* anchor_token_ids = nullptr; // [B] device int32
    const int32_t* kv_slots = nullptr;         // [B] device int32
    const int32_t* prefix_lens = nullptr;      // [B] device int32 (committed P)
    const int32_t* kv_valid_starts = nullptr;  // [B] device int32, nullable => 0
    int batch_size = 1;                        // 1..8
    int block_size = static_cast<int>(kMuseDFlash2BlockSize); // 2..16
    bool is_causal = kMuseDFlash2IsCausal;     // false = bidirectional block attention
    bool greedy = true;
    const float* temperatures = nullptr;       // [B] device float, nullable
    const float* top_ps = nullptr;             // [B] device float, nullable => 1.0
    const double* selector_uniforms = nullptr; // [B * (block_size - 1)] device double, nullable

    int32_t* out_draft_tokens = nullptr;       // [B, block_size - 1] device int32
    int32_t* out_cand_ids = nullptr;           // optional [B, block_size - 1, 16] device int32
    float* out_draft_probs = nullptr;          // optional [B, block_size - 1, 16] device float
    float* out_expected_accept = nullptr;      // optional [B] device float
    __nv_bfloat16* out_final_hidden = nullptr; // optional [B, block_size, 6656] device BF16
    int num_sms = kSm120DefaultSms;

    // Optional dual-stream overlap for selector_hidden_proj concurrently with lm_head:
    cudaStream_t aux_stream = nullptr;
    cublasHandle_t aux_blas = nullptr;
    cudaEvent_t fork_event = nullptr;
    cudaEvent_t join_event = nullptr;
};

// Layer-capture hook called by MuseEngine at target layers {1, 13, 25, 37, 49}:
// copies hidden [num_tokens, 6656] BF16 into target_aux [num_tokens, 33280] BF16
// at column offset capture_slot_0_to_4 * 6656. CUDA-Graph safe, zero malloc.
void launch_muse_dflash2_capture_layer(
    const __nv_bfloat16* hidden,
    __nv_bfloat16* target_aux,
    int num_tokens,
    int capture_slot_0_to_4,
    cudaStream_t stream);

// Owns MuseDFlash2Weights (loaded via fast_loader in <0.5s), BF16 Draft KV ring
// cache ([max_kv_slots, 5, 8, 2048, 128] K and V), pre-allocated temporary memory pool workspace,
// and dedicated persistent post-layer-49 pre-commit pool.
// Zero runtime cudaMalloc, 100% CUDA-Graph safe, PDL-chained.
class MuseDFlash2Model {
public:
    MuseDFlash2Model(const std::string& model_dir,
                     size_t max_kv_slots,
                     size_t max_batch_size,
                     cudaStream_t stream,
                     const MuseLoadOptions& load_opts = {});
    ~MuseDFlash2Model();

    // Requires idle streams. Zero slots releases the cache before resizing the main model.
    void resize_kv_slots(size_t slots, cudaStream_t stream);
    MuseDFlash2Model(const MuseDFlash2Model&) = delete;
    MuseDFlash2Model& operator=(const MuseDFlash2Model&) = delete;

    // Clears one sequence's Draft KV ring (40 MiB) asynchronously.
    void reset_kv_slot(int kv_slot, cudaStream_t stream);

    // Copies one sequence's Draft KV ring (40 MiB) to another slot (prefix fork/COW).
    void copy_kv_slot(int src_slot, int dst_slot, cudaStream_t stream);

    // Eager host-parameterized context KV commit (prefill / host-arg).
    // Automatically slices to the last 2048 tokens if num_tokens > 2048.
    void commit_context_kv(const __nv_bfloat16* target_aux, // [num_tokens, 33280]
                           int num_tokens,
                           int kv_slot,
                           int start_pos,
                           cublasHandle_t blas,
                           cudaStream_t stream);

    // CUDA-Graph-safe device-parameterized context KV commit (B=1 verify -> commit).
    void commit_context_kv_device(const __nv_bfloat16* target_aux, // [max_tokens, 33280]
                                  int max_tokens,                  // 1..16
                                  const int32_t* num_tokens_dev,   // [1] device int32
                                  const int32_t* kv_slot_dev,      // [1] device int32
                                  const int32_t* start_pos_dev,    // [1] device int32
                                  cublasHandle_t blas,
                                  cudaStream_t stream);

    // CUDA-Graph-safe batched step-major context KV commit (B=1..8).
    // Input step_major_target_aux: [max_steps, batch_size, 33280] BF16 (row = t * B + b).
    void commit_context_kv_batch_device(const __nv_bfloat16* step_major_target_aux,
                                        int batch_size,
                                        int max_steps,
                                        const int32_t* num_tokens_dev, // nullable [B]
                                        const int32_t* kv_slots_dev,   // [B]
                                        const int32_t* start_pos_dev,  // [B]
                                        cublasHandle_t blas,
                                        cudaStream_t stream);

    // Post-Layer-49 Async Speculative Context KV Pre-Commit (Step 1 of 2 / 第一步):
    // Runs fc + hidden_norm + 5x(kv_proj + k_norm + RoPE) into dedicated persistent staging
    // buffer (ZERO arena_ access, safe to fork concurrently with target layers 50-51 + lm_head).
    void precompute_context_kv(const __nv_bfloat16* aux_hidden_step_major,
                               int batch_size,
                               int block_size,
                               const int32_t* start_pos_dev, // [B] (<0 => skip)
                               cublasHandle_t blas,
                               cudaStream_t stream);

    // Post-Verify Speculative Context KV Scatter (Step 2 of 2 / 第二步):
    // Copies ONLY accepted rows 0 .. num_tokens_dev[b]-1 into Draft KV ring (PDL-chained).
    void scatter_precomputed_kv_device(int batch_size,
                                       int block_size,
                                       const int32_t* num_tokens_dev, // nullable [B]
                                       const int32_t* kv_slots_dev,   // [B]
                                       const int32_t* start_pos_dev,  // [B]
                                       cudaStream_t stream);

    // Ragged flat seq-major (row = cu_seqlens_q[b] + t) variants for heterogeneous B=2..8.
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

    // Full 5-layer Muse DFlash2-16 draft forward + fused NVFP4 LM Head Top-16 + Candidate Selector.
    // 100% CUDA-Graph-capture-safe, zero runtime cudaMalloc, zero host sync.
    void draft_block(const MuseDFlash2DraftParams& params,
                     cublasHandle_t blas,
                     cudaStream_t stream);

    // Accessors for testing, profiling, and parity verification.
    const MuseDFlash2Weights& weights() const noexcept { return *weights_; }
    const q4::BF16* k_cache() const noexcept { return k_cache_; }
    const q4::BF16* v_cache() const noexcept { return v_cache_; }
    const MuseDFlash2Budget& budget() const noexcept { return budget_; }
    const MuseValidationReport& validation() const noexcept { return weights_->validation(); }
    const ColdStartProfile& load_profile() const noexcept { return load_profile_; }
    size_t max_kv_slots() const noexcept { return max_kv_slots_; }
    size_t max_batch_size() const noexcept { return max_batch_size_; }
    bool uses_mlp_w4a4(int batch_size) const noexcept {
        return batch_size > 0 && static_cast<size_t>(batch_size) < w4a4_mlp_ready_.size() &&
               w4a4_mlp_ready_[static_cast<size_t>(batch_size)];
    }

private:
    std::unique_ptr<MuseDFlash2Weights> weights_;
    MuseDFlash2Budget budget_{};
    ColdStartProfile load_profile_{};
    size_t max_kv_slots_{};
    size_t max_batch_size_{};
    int mlp_w4a4_min_m_{32};
    std::array<bool, 9> w4a4_mlp_ready_{};

    // Draft KV ring cache ([max_kv_slots, 5, 8, 2048, 128] BF16 for K and V).
    // Single contiguous RAII allocation; k_cache_ and v_cache_ are non-owning views.
    CudaDeviceBuffer<std::byte> kv_cache_pool_{};
    q4::BF16* k_cache_{};
    q4::BF16* v_cache_{};

    std::unique_ptr<Arena> arena_;

    // Dedicated persistent post-layer-49 pre-commit pool (never touches arena_).
    size_t max_precommit_tokens_{};
    size_t precommit_gemm_ws_bytes_{};
    CudaDeviceBuffer<std::byte> precommit_pool_{};
    q4::BF16* precomputed_kv_staging_{}; // [max_precommit_tokens, 5, 2, 8, 128] BF16
    q4::BF16* precommit_ctx_hidden_{};   // [max_precommit_tokens, 6656] BF16
    q4::BF16* precommit_kv_proj_out_{};  // [max_precommit_tokens, 2048] BF16
    void* precommit_gemm_ws_{};
};

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
