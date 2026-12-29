#pragma once

#include "engine/core/dtype.hpp"
#include "engine/models/hy41/config.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine::hy41 {

// ============================================================================
// Hy4.1-flash-INT4 4 路独立超连接（iHC）、通用 RMSNorm 与嵌入 4 路展开算子
//
// 数学语义严格对齐 modeling_hy_v4_flash.py 中的：
//   - HYV4FlashUnweightedRMSNorm（注意无权重 RMS 默认使用 rms_norm_eps = 1e-5）
//   - HYV4FlashHyperConnection（4 路合并与分支残差写回，全程 FP32 权重计算）
//   - HYV4FlashHyperHead（最终 4 路合流，供输出归一化前使用）
//   - HYV4FlashRMSNorm（T5 风格乘法：weight * bf16(x * rrms)，默认 eps = 1e-5）
//   - 文本词表查表展开 4 路，以及图文融合嵌入的 4 路展开
// ============================================================================

namespace detail {

inline void validate_positive_dims(const char* fn_name,
                                   int num_tokens,
                                   int hidden_size,
                                   int hc_mult) {
    if (num_tokens < 0 || hidden_size <= 0 || hc_mult <= 0) {
        throw std::invalid_argument(std::string(fn_name) + ": invalid dimensions");
    }
}

inline std::string_view trim_ascii_ws(std::string_view sv) noexcept {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

inline bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + 32u) : ca;
        const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + 32u) : cb;
        if (la != lb) return false;
    }
    return true;
}

} // namespace detail

// Controls whether adjacent iHC post_norm_add and next-branch pre_collapse_rmsnorm
// are fused into a single operator across non-Engram boundaries. Enabled by default;
// set Q4_HY41_FUSED_IHC=0 (or false/off) to run the unfused two-step path.
inline bool hy41_fused_ihc_enabled_from_env() noexcept {
    if (const char* env = std::getenv("Q4_HY41_FUSED_IHC");
        env != nullptr && env[0] != '\0') {
        const std::string_view sv = detail::trim_ascii_ws(env);
        if (sv == "0" || detail::ascii_iequals(sv, "false") || detail::ascii_iequals(sv, "off")) {
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// 1. iHC 前置合流（4 路隐藏流 -> 1 路分支输入 + 4 路后置残差权重）
//
// 输入：
//   hidden_streams   : BF16 [num_tokens, hc_mult, hidden_size]
//   hc_fn            : FP32 [2 * hc_mult, hc_mult * hidden_size]
//   hc_base          : FP32 [2 * hc_mult]
//   hc_scale         : FP32 [2]（[0] 用于 pre 权重，[1] 用于 post 权重）
// 输出：
//   collapsed_out    : BF16 [num_tokens, hidden_size]
//   post_weights_out : FP32 [num_tokens, hc_mult]
// ----------------------------------------------------------------------------
inline void ihc_pre_collapse_cpu(
    std::span<const uint16_t> hidden_streams,
    std::span<const float> hc_fn,
    std::span<const float> hc_base,
    std::span<const float> hc_scale,
    std::span<uint16_t> collapsed_out,
    std::span<float> post_weights_out,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    float rms_eps = Hy41Config::kRmsNormEps,
    float hc_eps = Hy41Config::kHcEps,
    float hc_magnitude = Hy41Config::kHcMagnitude) {
    detail::validate_positive_dims("ihc_pre_collapse_cpu", num_tokens, hidden_size, hc_mult);
    const size_t T = static_cast<size_t>(num_tokens);
    const size_t H = static_cast<size_t>(hidden_size);
    const size_t C = static_cast<size_t>(hc_mult);
    const size_t D = C * H;
    const size_t two_c = 2u * C;

    if (hc_fn.size() < two_c * D ||
        hc_base.size() < two_c ||
        hc_scale.size() < 2u ||
        hidden_streams.size() < T * D ||
        collapsed_out.size() < T * H ||
        post_weights_out.size() < T * C) {
        throw std::invalid_argument("ihc_pre_collapse_cpu: buffer size too small");
    }
    if (num_tokens == 0) {
        return;
    }

    const float pre_scale = hc_scale[0];
    const float post_scale = hc_scale[1];
    std::vector<float> flat(D);
    std::vector<float> p_pre(C);

    for (size_t t = 0; t < T; ++t) {
        const size_t stream_base = t * D;
        double sum_sq = 0.0;
        for (size_t k = 0; k < D; ++k) {
            const float v = bf16_bits_to_f32(hidden_streams[stream_base + k]);
            flat[k] = v;
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float inv_rms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(D) + static_cast<double>(rms_eps)));

        for (size_t c = 0; c < C; ++c) {
            const float* fn_row = hc_fn.data() + c * D;
            double dot = 0.0;
            for (size_t k = 0; k < D; ++k) {
                dot += static_cast<double>(flat[k]) * static_cast<double>(fn_row[k]);
            }
            const float m = static_cast<float>(dot) * inv_rms;
            p_pre[c] = sigmoid_f32(m * pre_scale + hc_base[c]) + hc_eps;
        }

        for (size_t c = 0; c < C; ++c) {
            const float* fn_row = hc_fn.data() + (C + c) * D;
            double dot = 0.0;
            for (size_t k = 0; k < D; ++k) {
                dot += static_cast<double>(flat[k]) * static_cast<double>(fn_row[k]);
            }
            const float m = static_cast<float>(dot) * inv_rms;
            post_weights_out[t * C + c] =
                hc_magnitude * sigmoid_f32(m * post_scale + hc_base[C + c]) + hc_eps;
        }

        const size_t out_base = t * H;
        for (size_t d = 0; d < H; ++d) {
            float acc = 0.0f;
            for (size_t c = 0; c < C; ++c) {
                acc += p_pre[c] * flat[c * H + d];
            }
            collapsed_out[out_base + d] = f32_to_bf16_bits(acc);
        }
    }
}

// ----------------------------------------------------------------------------
// 1b. 融合 iHC 前置合流 + T5 RMSNorm（CPU 参考实现）
//
// 等价于先执行 ihc_pre_collapse_cpu，再对合流结果执行 hy41_rmsnorm_cpu。
// norm_weight 可为空（空时执行无权重归一化）。
// ----------------------------------------------------------------------------
inline void ihc_pre_collapse_rmsnorm_cpu(
    std::span<const uint16_t> hidden_streams,
    std::span<const float> hc_fn,
    std::span<const float> hc_base,
    std::span<const float> hc_scale,
    std::span<const uint16_t> norm_weight,
    std::span<uint16_t> normed_out,
    std::span<float> post_weights_out,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    float rms_eps = Hy41Config::kRmsNormEps,
    float hc_eps = Hy41Config::kHcEps,
    float hc_magnitude = Hy41Config::kHcMagnitude) {
    detail::validate_positive_dims(
        "ihc_pre_collapse_rmsnorm_cpu", num_tokens, hidden_size, hc_mult);
    const size_t T = static_cast<size_t>(num_tokens);
    const size_t H = static_cast<size_t>(hidden_size);
    const bool has_weight = !norm_weight.empty();
    if (normed_out.size() < T * H || (has_weight && norm_weight.size() < H)) {
        throw std::invalid_argument("ihc_pre_collapse_rmsnorm_cpu: buffer size too small");
    }
    if (num_tokens == 0) {
        return;
    }

    std::vector<uint16_t> collapsed(T * H);
    ihc_pre_collapse_cpu(
        hidden_streams, hc_fn, hc_base, hc_scale,
        collapsed, post_weights_out,
        num_tokens, hidden_size, hc_mult, rms_eps, hc_eps, hc_magnitude);

    for (size_t t = 0; t < T; ++t) {
        const size_t base = t * H;
        double sum_sq = 0.0;
        for (size_t d = 0; d < H; ++d) {
            const float v = bf16_bits_to_f32(collapsed[base + d]);
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float rrms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(H) + static_cast<double>(rms_eps)));
        if (has_weight) {
            for (size_t d = 0; d < H; ++d) {
                const float normed = round_bf16_f32(bf16_bits_to_f32(collapsed[base + d]) * rrms);
                const float w = bf16_bits_to_f32(norm_weight[d]);
                normed_out[base + d] = f32_to_bf16_bits(w * normed);
            }
        } else {
            for (size_t d = 0; d < H; ++d) {
                normed_out[base + d] = f32_to_bf16_bits(bf16_bits_to_f32(collapsed[base + d]) * rrms);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. iHC 后置残差写回（分支输出按 4 路权重加权并叠加回各路残差流）
//
// 输入：
//   residual_streams : BF16 [num_tokens, hc_mult, hidden_size]
//   branch_out       : BF16 [num_tokens, hidden_size]
//   post_weights     : FP32 [num_tokens, hc_mult]
// 输出：
//   out_streams      : BF16 [num_tokens, hc_mult, hidden_size]（允许与 residual_streams 同址）
// ----------------------------------------------------------------------------
inline void ihc_post_add_cpu(
    std::span<const uint16_t> residual_streams,
    std::span<const uint16_t> branch_out,
    std::span<const float> post_weights,
    std::span<uint16_t> out_streams,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult)) {
    detail::validate_positive_dims("ihc_post_add_cpu", num_tokens, hidden_size, hc_mult);
    const size_t T = static_cast<size_t>(num_tokens);
    const size_t H = static_cast<size_t>(hidden_size);
    const size_t C = static_cast<size_t>(hc_mult);
    const size_t D = C * H;

    if (residual_streams.size() < T * D ||
        branch_out.size() < T * H ||
        post_weights.size() < T * C ||
        out_streams.size() < T * D) {
        throw std::invalid_argument("ihc_post_add_cpu: buffer size too small");
    }
    if (num_tokens == 0) {
        return;
    }

    for (size_t t = 0; t < T; ++t) {
        const size_t stream_base = t * D;
        const size_t branch_base = t * H;
        const size_t weight_base = t * C;
        for (size_t d = 0; d < H; ++d) {
            const float b = bf16_bits_to_f32(branch_out[branch_base + d]);
            for (size_t c = 0; c < C; ++c) {
                const size_t idx = stream_base + c * H + d;
                const float r = bf16_bits_to_f32(residual_streams[idx]);
                const float w = post_weights[weight_base + c];
                out_streams[idx] = f32_to_bf16_bits(w * b + r);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2b. 融合可选残差相加 + T5 RMSNorm + iHC 后置残差写回（CPU 参考实现）
//
// 数学语义严格等价于：
//   1) 若 add_in 非空：branch = bf16(branch_out + add_in)，否则 branch = branch_out
//   2) normed = T5_RMSNorm(branch, norm_weight, rms_eps)
//   3) out_streams[t, c, d] = bf16(post_weights[t, c] * normed[t, d] + residual_streams[t, c, d])
// 支持 out_streams 与 residual_streams 同址原地更新。
// ----------------------------------------------------------------------------
inline void ihc_post_norm_add_cpu(
    std::span<const uint16_t> residual_streams,
    std::span<const uint16_t> branch_out,
    std::span<const uint16_t> add_in,
    std::span<const uint16_t> norm_weight,
    std::span<const float> post_weights,
    std::span<uint16_t> out_streams,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    float rms_eps = Hy41Config::kRmsNormEps) {
    detail::validate_positive_dims("ihc_post_norm_add_cpu", num_tokens, hidden_size, hc_mult);
    const size_t T = static_cast<size_t>(num_tokens);
    const size_t H = static_cast<size_t>(hidden_size);
    const size_t C = static_cast<size_t>(hc_mult);
    const size_t D = C * H;
    const bool has_add = !add_in.empty();
    const bool has_weight = !norm_weight.empty();

    if (residual_streams.size() < T * D ||
        branch_out.size() < T * H ||
        (has_add && add_in.size() < T * H) ||
        (has_weight && norm_weight.size() < H) ||
        post_weights.size() < T * C ||
        out_streams.size() < T * D) {
        throw std::invalid_argument("ihc_post_norm_add_cpu: buffer size too small");
    }
    if (num_tokens == 0) {
        return;
    }

    std::vector<float> buf(H);
    for (size_t t = 0; t < T; ++t) {
        const size_t branch_base = t * H;
        double sum_sq = 0.0;
        for (size_t d = 0; d < H; ++d) {
            float v = bf16_bits_to_f32(branch_out[branch_base + d]);
            if (has_add) {
                v = round_bf16_f32(v + bf16_bits_to_f32(add_in[branch_base + d]));
            }
            buf[d] = v;
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float rrms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(H) + static_cast<double>(rms_eps)));
        const size_t stream_base = t * D;
        const size_t weight_base = t * C;
        for (size_t d = 0; d < H; ++d) {
            float normed = round_bf16_f32(buf[d] * rrms);
            if (has_weight) {
                normed = round_bf16_f32(bf16_bits_to_f32(norm_weight[d]) * normed);
            }
            for (size_t c = 0; c < C; ++c) {
                const size_t idx = stream_base + c * H + d;
                const float r = bf16_bits_to_f32(residual_streams[idx]);
                const float w = post_weights[weight_base + c];
                out_streams[idx] = f32_to_bf16_bits(w * normed + r);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2c. 融合后置残差写回 + 下一分支前置合流与 T5 RMSNorm（CPU 参考实现）
//
// 数学语义严格等价于依次执行 ihc_post_norm_add_cpu 与 ihc_pre_collapse_rmsnorm_cpu。
// 支持 out_streams 与 residual_streams 同址，也支持 next_post_weights_out 与 post_weights 同址。
// ----------------------------------------------------------------------------
inline void ihc_post_norm_add_and_next_pre_collapse_rmsnorm_cpu(
    std::span<const uint16_t> residual_streams,
    std::span<const uint16_t> branch_out,
    std::span<const uint16_t> add_in,
    std::span<const uint16_t> post_norm_weight,
    std::span<const float> post_weights,
    std::span<uint16_t> out_streams,
    std::span<const float> next_hc_fn,
    std::span<const float> next_hc_base,
    std::span<const float> next_hc_scale,
    std::span<const uint16_t> next_norm_weight,
    std::span<uint16_t> next_normed_out,
    std::span<float> next_post_weights_out,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    float rms_eps = Hy41Config::kRmsNormEps,
    float hc_eps = Hy41Config::kHcEps,
    float hc_magnitude = Hy41Config::kHcMagnitude) {
    detail::validate_positive_dims(
        "ihc_post_norm_add_and_next_pre_collapse_rmsnorm_cpu",
        num_tokens, hidden_size, hc_mult);
    ihc_post_norm_add_cpu(
        residual_streams, branch_out, add_in, post_norm_weight, post_weights, out_streams,
        num_tokens, hidden_size, hc_mult, rms_eps);
    ihc_pre_collapse_rmsnorm_cpu(
        out_streams, next_hc_fn, next_hc_base, next_hc_scale, next_norm_weight,
        next_normed_out, next_post_weights_out,
        num_tokens, hidden_size, hc_mult, rms_eps, hc_eps, hc_magnitude);
}

// ----------------------------------------------------------------------------
// 3. iHC 最终输出头合流（4 路隐藏流 -> 1 路输出，供最终 RMSNorm 使用）
//
// 输入：
//   hidden_streams : BF16 [num_tokens, hc_mult, hidden_size]
//   hc_head_fn     : FP32 [hc_mult, hc_mult * hidden_size]
//   hc_head_base   : FP32 [hc_mult]
//   hc_head_scale  : FP32 [1]
// 输出：
//   out            : BF16 [num_tokens, hidden_size]
// ----------------------------------------------------------------------------
inline void ihc_head_collapse_cpu(
    std::span<const uint16_t> hidden_streams,
    std::span<const float> hc_head_fn,
    std::span<const float> hc_head_base,
    std::span<const float> hc_head_scale,
    std::span<uint16_t> out,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    float rms_eps = Hy41Config::kRmsNormEps,
    float hc_eps = Hy41Config::kHcEps) {
    detail::validate_positive_dims("ihc_head_collapse_cpu", num_tokens, hidden_size, hc_mult);
    const size_t T = static_cast<size_t>(num_tokens);
    const size_t H = static_cast<size_t>(hidden_size);
    const size_t C = static_cast<size_t>(hc_mult);
    const size_t D = C * H;

    if (hc_head_fn.size() < C * D ||
        hc_head_base.size() < C ||
        hc_head_scale.size() < 1u ||
        hidden_streams.size() < T * D ||
        out.size() < T * H) {
        throw std::invalid_argument("ihc_head_collapse_cpu: buffer size too small");
    }
    if (num_tokens == 0) {
        return;
    }

    const float scale0 = hc_head_scale[0];
    std::vector<float> flat(D);
    std::vector<float> p_pre(C);

    for (size_t t = 0; t < T; ++t) {
        const size_t stream_base = t * D;
        double sum_sq = 0.0;
        for (size_t k = 0; k < D; ++k) {
            const float v = bf16_bits_to_f32(hidden_streams[stream_base + k]);
            flat[k] = v;
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float inv_rms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(D) + static_cast<double>(rms_eps)));

        for (size_t c = 0; c < C; ++c) {
            const float* fn_row = hc_head_fn.data() + c * D;
            double dot = 0.0;
            for (size_t k = 0; k < D; ++k) {
                dot += static_cast<double>(flat[k]) * static_cast<double>(fn_row[k]);
            }
            const float m = static_cast<float>(dot) * inv_rms;
            p_pre[c] = sigmoid_f32(m * scale0 + hc_head_base[c]) + hc_eps;
        }

        const size_t out_base = t * H;
        for (size_t d = 0; d < H; ++d) {
            float acc = 0.0f;
            for (size_t c = 0; c < C; ++c) {
                acc += p_pre[c] * flat[c * H + d];
            }
            out[out_base + d] = f32_to_bf16_bits(acc);
        }
    }
}

// ----------------------------------------------------------------------------
// 3b. 融合 iHC 最终输出头合流 + T5 RMSNorm（CPU 参考实现）
// ----------------------------------------------------------------------------
inline void ihc_head_collapse_rmsnorm_cpu(
    std::span<const uint16_t> hidden_streams,
    std::span<const float> hc_head_fn,
    std::span<const float> hc_head_base,
    std::span<const float> hc_head_scale,
    std::span<const uint16_t> norm_weight,
    std::span<uint16_t> normed_out,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    float rms_eps = Hy41Config::kRmsNormEps,
    float hc_eps = Hy41Config::kHcEps) {
    detail::validate_positive_dims(
        "ihc_head_collapse_rmsnorm_cpu", num_tokens, hidden_size, hc_mult);
    const size_t T = static_cast<size_t>(num_tokens);
    const size_t H = static_cast<size_t>(hidden_size);
    const bool has_weight = !norm_weight.empty();
    if (normed_out.size() < T * H || (has_weight && norm_weight.size() < H)) {
        throw std::invalid_argument("ihc_head_collapse_rmsnorm_cpu: buffer size too small");
    }
    if (num_tokens == 0) {
        return;
    }

    std::vector<uint16_t> collapsed(T * H);
    ihc_head_collapse_cpu(
        hidden_streams, hc_head_fn, hc_head_base, hc_head_scale,
        collapsed, num_tokens, hidden_size, hc_mult, rms_eps, hc_eps);

    for (size_t t = 0; t < T; ++t) {
        const size_t base = t * H;
        double sum_sq = 0.0;
        for (size_t d = 0; d < H; ++d) {
            const float v = bf16_bits_to_f32(collapsed[base + d]);
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float rrms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(H) + static_cast<double>(rms_eps)));
        if (has_weight) {
            for (size_t d = 0; d < H; ++d) {
                const float normed = round_bf16_f32(bf16_bits_to_f32(collapsed[base + d]) * rrms);
                const float w = bf16_bits_to_f32(norm_weight[d]);
                normed_out[base + d] = f32_to_bf16_bits(w * normed);
            }
        } else {
            for (size_t d = 0; d < H; ++d) {
                normed_out[base + d] = f32_to_bf16_bits(bf16_bits_to_f32(collapsed[base + d]) * rrms);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. 通用 RMSNorm（BF16 与 FP32 两种精度版本）
//
// BF16 版本遵循标准 T5 舍入顺序：先算 bf16(x * rrms)，再与 BF16 权重相乘；
// 支持 y 与 x 同址原地覆盖，也支持按行步长（x_row_stride / y_row_stride）读写
// 紧凑拼接张量中的切片（传 0 表示按 dim 连续排布）；weight 为空时做无权重归一化。
// ----------------------------------------------------------------------------
inline void hy41_rmsnorm_cpu(
    std::span<const uint16_t> x,
    std::span<const uint16_t> weight,
    std::span<uint16_t> y,
    int num_tokens,
    int dim,
    float eps = Hy41Config::kRmsNormEps,
    int x_row_stride = 0,
    int y_row_stride = 0) {
    if (num_tokens < 0 || dim <= 0) {
        throw std::invalid_argument("hy41_rmsnorm_cpu: invalid dimensions");
    }
    if ((x_row_stride != 0 && x_row_stride < dim) ||
        (y_row_stride != 0 && y_row_stride < dim)) {
        throw std::invalid_argument("hy41_rmsnorm_cpu: row_stride must be 0 or >= dim");
    }
    const size_t T = static_cast<size_t>(num_tokens);
    const size_t D = static_cast<size_t>(dim);
    const size_t x_stride = (x_row_stride == 0) ? D : static_cast<size_t>(x_row_stride);
    const size_t y_stride = (y_row_stride == 0) ? D : static_cast<size_t>(y_row_stride);
    const size_t min_x = (T == 0) ? 0u : ((T - 1u) * x_stride + D);
    const size_t min_y = (T == 0) ? 0u : ((T - 1u) * y_stride + D);
    const bool has_weight = !weight.empty();
    if (x.size() < min_x || y.size() < min_y || (has_weight && weight.size() < D)) {
        throw std::invalid_argument("hy41_rmsnorm_cpu: buffer size too small");
    }
    if (num_tokens == 0) {
        return;
    }

    for (size_t t = 0; t < T; ++t) {
        const size_t x_base = t * x_stride;
        const size_t y_base = t * y_stride;
        double sum_sq = 0.0;
        for (size_t d = 0; d < D; ++d) {
            const float v = bf16_bits_to_f32(x[x_base + d]);
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float rrms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(D) + static_cast<double>(eps)));
        if (has_weight) {
            for (size_t d = 0; d < D; ++d) {
                const float normed = round_bf16_f32(bf16_bits_to_f32(x[x_base + d]) * rrms);
                const float w = bf16_bits_to_f32(weight[d]);
                y[y_base + d] = f32_to_bf16_bits(w * normed);
            }
        } else {
            for (size_t d = 0; d < D; ++d) {
                y[y_base + d] = f32_to_bf16_bits(bf16_bits_to_f32(x[x_base + d]) * rrms);
            }
        }
    }
}

// FP32 输入/权重/输出版本，供 IndexPool 压缩键 32 位归一化复用；支持 y 与 x 同址。
inline void hy41_rmsnorm_f32_cpu(
    std::span<const float> x,
    std::span<const float> weight,
    std::span<float> y,
    int num_tokens,
    int dim,
    float eps = Hy41Config::kRmsNormEps) {
    if (num_tokens < 0 || dim <= 0) {
        throw std::invalid_argument("hy41_rmsnorm_f32_cpu: invalid dimensions");
    }
    const size_t T = static_cast<size_t>(num_tokens);
    const size_t D = static_cast<size_t>(dim);
    const bool has_weight = !weight.empty();
    if (x.size() < T * D || y.size() < T * D || (has_weight && weight.size() < D)) {
        throw std::invalid_argument("hy41_rmsnorm_f32_cpu: buffer size too small");
    }
    if (num_tokens == 0) {
        return;
    }

    for (size_t t = 0; t < T; ++t) {
        const size_t base = t * D;
        double sum_sq = 0.0;
        for (size_t d = 0; d < D; ++d) {
            const float v = x[base + d];
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float rrms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(D) + static_cast<double>(eps)));
        if (has_weight) {
            for (size_t d = 0; d < D; ++d) {
                y[base + d] = weight[d] * (x[base + d] * rrms);
            }
        } else {
            for (size_t d = 0; d < D; ++d) {
                y[base + d] = x[base + d] * rrms;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5. 词表查表展开 4 路 & 图文融合嵌入展开 4 路
// ----------------------------------------------------------------------------
inline void hy41_embedding_expand4_cpu(
    std::span<const int32_t> token_ids,
    std::span<const uint16_t> embed_table,
    std::span<uint16_t> out_streams,
    int num_tokens,
    int vocab_size = static_cast<int>(Hy41Config::kVocabSize),
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult)) {
    detail::validate_positive_dims("hy41_embedding_expand4_cpu", num_tokens, hidden_size, hc_mult);
    if (vocab_size <= 0) {
        throw std::invalid_argument("hy41_embedding_expand4_cpu: vocab_size must be positive");
    }
    const size_t T = static_cast<size_t>(num_tokens);
    const size_t V = static_cast<size_t>(vocab_size);
    const size_t H = static_cast<size_t>(hidden_size);
    const size_t C = static_cast<size_t>(hc_mult);

    if (token_ids.size() < T ||
        embed_table.size() < V * H ||
        out_streams.size() < T * C * H) {
        throw std::invalid_argument("hy41_embedding_expand4_cpu: buffer size too small");
    }
    if (num_tokens == 0) {
        return;
    }

    for (size_t t = 0; t < T; ++t) {
        const int32_t tok = token_ids[t];
        if (tok < 0 || static_cast<size_t>(tok) >= V) {
            throw std::out_of_range("hy41_embedding_expand4_cpu: token_id out of vocab range");
        }
        const size_t src_base = static_cast<size_t>(tok) * H;
        const size_t dst_token_base = t * C * H;
        for (size_t c = 0; c < C; ++c) {
            const size_t dst_base = dst_token_base + c * H;
            for (size_t d = 0; d < H; ++d) {
                out_streams[dst_base + d] = embed_table[src_base + d];
            }
        }
    }
}

inline void hy41_expand4_from_embeds_cpu(
    std::span<const uint16_t> inputs_embeds,
    std::span<uint16_t> out_streams,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult)) {
    detail::validate_positive_dims("hy41_expand4_from_embeds_cpu", num_tokens, hidden_size, hc_mult);
    const size_t T = static_cast<size_t>(num_tokens);
    const size_t H = static_cast<size_t>(hidden_size);
    const size_t C = static_cast<size_t>(hc_mult);

    if (inputs_embeds.size() < T * H || out_streams.size() < T * C * H) {
        throw std::invalid_argument("hy41_expand4_from_embeds_cpu: buffer size too small");
    }
    if (num_tokens == 0) {
        return;
    }

    for (size_t t = 0; t < T; ++t) {
        const size_t src_base = t * H;
        const size_t dst_token_base = t * C * H;
        for (size_t c = 0; c < C; ++c) {
            const size_t dst_base = dst_token_base + c * H;
            for (size_t d = 0; d < H; ++d) {
                out_streams[dst_base + d] = inputs_embeds[src_base + d];
            }
        }
    }
}

// ============================================================================
// GPU CUDA 核函数发射接口（仅在开启 CUDA 编译时可见）
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

void launch_ihc_pre_collapse(
    const __nv_bfloat16* hidden_streams,
    const float* hc_fn,
    const float* hc_base,
    const float* hc_scale,
    __nv_bfloat16* collapsed_out,
    float* post_weights_out,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    float rms_eps = Hy41Config::kRmsNormEps,
    float hc_eps = Hy41Config::kHcEps,
    float hc_magnitude = Hy41Config::kHcMagnitude,
    cudaStream_t stream = nullptr);

// 融合 iHC 前置合流 + T5 RMSNorm（用于 input_layernorm / post_attention_layernorm），
// 省去中间合流结果的显存写回与再次读入；norm_weight 为空时做无权重归一化。
void launch_ihc_pre_collapse_rmsnorm(
    const __nv_bfloat16* hidden_streams,
    const float* hc_fn,
    const float* hc_base,
    const float* hc_scale,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* normed_out,
    float* post_weights_out,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    float rms_eps = Hy41Config::kRmsNormEps,
    float hc_eps = Hy41Config::kHcEps,
    float hc_magnitude = Hy41Config::kHcMagnitude,
    cudaStream_t stream = nullptr);

void launch_ihc_post_add(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* branch_out,
    const float* post_weights,
    __nv_bfloat16* out_streams,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    cudaStream_t stream = nullptr);

// 融合可选残差相加（add_in，可为空，如 MoE 共享专家输出）+ T5 RMSNorm（post_proj_norm /
// post_fc2_norm / combine_output_norm，可为空）+ 4 路 iHC 残差写回（支持原地更新）。
void launch_ihc_post_norm_add(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* branch_out,
    const __nv_bfloat16* add_in,
    const __nv_bfloat16* norm_weight,
    const float* post_weights,
    __nv_bfloat16* out_streams,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    float rms_eps = Hy41Config::kRmsNormEps,
    cudaStream_t stream = nullptr);

// 融合当前分支后置归一化残差写回与下一分支 iHC 前置合流 + T5 RMSNorm，
// 在更新 4 路隐藏流的同时直接消费寄存器/缓存中的新流值计算下一分支输入与后置权重。
// 支持 out_streams == residual_streams 以及 next_post_weights_out == post_weights 原地覆盖。
void launch_ihc_post_norm_add_and_next_pre_collapse_rmsnorm(
    const __nv_bfloat16* residual_streams,
    const __nv_bfloat16* branch_out,
    const __nv_bfloat16* add_in,
    const __nv_bfloat16* post_norm_weight,
    const float* post_weights,
    __nv_bfloat16* out_streams,
    const float* next_hc_fn,
    const float* next_hc_base,
    const float* next_hc_scale,
    const __nv_bfloat16* next_norm_weight,
    __nv_bfloat16* next_normed_out,
    float* next_post_weights_out,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    float rms_eps = Hy41Config::kRmsNormEps,
    float hc_eps = Hy41Config::kHcEps,
    float hc_magnitude = Hy41Config::kHcMagnitude,
    cudaStream_t stream = nullptr);

void launch_ihc_head_collapse(
    const __nv_bfloat16* hidden_streams,
    const float* hc_head_fn,
    const float* hc_head_base,
    const float* hc_head_scale,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    float rms_eps = Hy41Config::kRmsNormEps,
    float hc_eps = Hy41Config::kHcEps,
    cudaStream_t stream = nullptr);

// 融合最终输出头 4 路合流 + T5 RMSNorm（hc_head + model.norm）；norm_weight 可为空。
void launch_ihc_head_collapse_rmsnorm(
    const __nv_bfloat16* hidden_streams,
    const float* hc_head_fn,
    const float* hc_head_base,
    const float* hc_head_scale,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* normed_out,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    float rms_eps = Hy41Config::kRmsNormEps,
    float hc_eps = Hy41Config::kHcEps,
    cudaStream_t stream = nullptr);

void launch_hy41_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* y,
    int num_tokens,
    int dim,
    float eps = Hy41Config::kRmsNormEps,
    cudaStream_t stream = nullptr,
    int x_row_stride = 0,
    int y_row_stride = 0);

void launch_hy41_rmsnorm_f32(
    const float* x,
    const float* weight,
    float* y,
    int num_tokens,
    int dim,
    float eps = Hy41Config::kRmsNormEps,
    cudaStream_t stream = nullptr);

// GPU 查表展开 4 路：对越界 token_id 强制写零避免越界访存，并可在传入非空
// oob_count_out（设备端 int32_t 计数器）时原子累计越界次数。
void launch_hy41_embedding_expand4(
    const int32_t* token_ids,
    const __nv_bfloat16* embed_table,
    __nv_bfloat16* out_streams,
    int num_tokens,
    int vocab_size = static_cast<int>(Hy41Config::kVocabSize),
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    cudaStream_t stream = nullptr,
    int32_t* oob_count_out = nullptr);

void launch_hy41_expand4_from_embeds(
    const __nv_bfloat16* inputs_embeds,
    __nv_bfloat16* out_streams,
    int num_tokens,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int hc_mult = static_cast<int>(Hy41Config::kHcMult),
    cudaStream_t stream = nullptr);

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine::hy41
