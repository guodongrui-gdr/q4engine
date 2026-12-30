#pragma once

#include "engine/core/dtype.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// Reusable MoE routing strategies for SM120 architectures.
enum class MoeRoutingKind : uint8_t {
    // Select Top-K by raw (logit + bias), then apply FP32 softmax over the Top-K only.
    // Used by OpenAI gpt-oss-120b / gpt-oss-20b.
    TopKThenSoftmax = 0,
    // Apply FP32 softmax over all experts, select Top-K, optionally renormalize Top-K.
    // Used by standard Mixtral / Qwen MoE architectures.
    SoftmaxThenTopK = 1,
    // Compute p = sigmoid(logit + bias), select Top-K by (p + e_score_correction_bias),
    // gather unbiased p, optionally renormalize Top-K. Used by DeepSeek-V3 / Hy4.1.
    SigmoidBiasTopK = 2,
};

struct MoeRouterWorkspaceLayout {
    size_t logits_bf16_offset = 0;  // [max_tokens, num_experts] FP32 logits buffer (field name kept for compatibility)
    size_t gemm_ws_offset = 0;      // optional scratch for cuBLASLt / split-K GEMM
    size_t gemm_ws_bytes = 0;
    size_t total_bytes = 0;
};

inline constexpr size_t moe_router_align_up(size_t bytes, size_t alignment = 256u) noexcept {
    return (bytes + alignment - 1u) & ~(alignment - 1u);
}

inline constexpr MoeRouterWorkspaceLayout compute_moe_router_workspace_layout(
    int max_tokens,
    int num_experts,
    size_t gemm_scratch_bytes = size_t{4} << 20) noexcept {
    MoeRouterWorkspaceLayout l{};
    if (max_tokens <= 0 || num_experts <= 0) {
        return l;
    }
    const size_t logits_bytes = static_cast<size_t>(max_tokens) *
                                static_cast<size_t>(num_experts) * sizeof(float);
    l.logits_bf16_offset = 0;
    l.gemm_ws_offset = moe_router_align_up(logits_bytes, 256u);
    l.gemm_ws_bytes = moe_router_align_up(gemm_scratch_bytes, 256u);
    l.total_bytes = l.gemm_ws_offset + l.gemm_ws_bytes;
    return l;
}

inline constexpr size_t moe_router_workspace_bytes(
    int max_tokens,
    int num_experts,
    size_t gemm_scratch_bytes = size_t{4} << 20) noexcept {
    return compute_moe_router_workspace_layout(
        max_tokens, num_experts, gemm_scratch_bytes).total_bytes;
}

// Pure-CPU reference implementation matching strict FP32 accumulation and
// deterministic smaller-expert-index tie-breaking.
inline void moe_router_cpu(
    const float* x,                          // [num_tokens, hidden_size]
    const float* weight,                     // [num_experts, hidden_size]
    const float* bias,                       // optional [num_experts]
    const float* e_score_correction_bias,    // optional [num_experts] (SigmoidBiasTopK)
    int32_t* topk_ids,                       // [num_tokens, top_k]
    float* topk_weights,                     // [num_tokens, top_k]
    int num_tokens,
    int hidden_size,
    int num_experts,
    int top_k,
    MoeRoutingKind kind,
    bool norm_topk_prob = true,
    float routed_scaling_factor = 1.0f) {
    if (num_tokens <= 0 || top_k <= 0) {
        return;
    }
    if (x == nullptr || weight == nullptr || topk_ids == nullptr || topk_weights == nullptr) {
        throw std::invalid_argument("moe_router_cpu: null required pointer");
    }
    if (hidden_size <= 0 || num_experts <= 0 || top_k > num_experts) {
        throw std::invalid_argument("moe_router_cpu: invalid dimensions");
    }

    std::vector<float> logits(static_cast<size_t>(num_experts), 0.0f);
    std::vector<float> scores(static_cast<size_t>(num_experts), 0.0f);
    std::vector<float> sel_scores(static_cast<size_t>(num_experts), 0.0f);
    std::vector<uint8_t> chosen(static_cast<size_t>(num_experts), 0u);

    for (int t = 0; t < num_tokens; ++t) {
        const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(hidden_size);
        float max_logit = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < num_experts; ++e) {
            const float* wr = weight + static_cast<size_t>(e) * static_cast<size_t>(hidden_size);
            double dot = 0.0;
            for (int h = 0; h < hidden_size; ++h) {
                dot += static_cast<double>(xr[h]) * static_cast<double>(wr[h]);
            }
            if (bias != nullptr) {
                dot += static_cast<double>(bias[e]);
            }
            const float l = static_cast<float>(dot);
            logits[static_cast<size_t>(e)] = l;
            if (l > max_logit) {
                max_logit = l;
            }
        }

        if (kind == MoeRoutingKind::TopKThenSoftmax) {
            for (int e = 0; e < num_experts; ++e) {
                scores[static_cast<size_t>(e)] = logits[static_cast<size_t>(e)];
                sel_scores[static_cast<size_t>(e)] = logits[static_cast<size_t>(e)];
            }
        } else if (kind == MoeRoutingKind::SoftmaxThenTopK) {
            double sum_e = 0.0;
            for (int e = 0; e < num_experts; ++e) {
                const double ev = std::exp(static_cast<double>(logits[static_cast<size_t>(e)] - max_logit));
                scores[static_cast<size_t>(e)] = static_cast<float>(ev);
                sum_e += ev;
            }
            const float inv = sum_e > 0.0 ? static_cast<float>(1.0 / sum_e) : 0.0f;
            for (int e = 0; e < num_experts; ++e) {
                scores[static_cast<size_t>(e)] *= inv;
                sel_scores[static_cast<size_t>(e)] = scores[static_cast<size_t>(e)];
            }
        } else {
            for (int e = 0; e < num_experts; ++e) {
                const float p = sigmoid_f32(logits[static_cast<size_t>(e)]);
                scores[static_cast<size_t>(e)] = p;
                sel_scores[static_cast<size_t>(e)] =
                    p + (e_score_correction_bias != nullptr ? e_score_correction_bias[e] : 0.0f);
            }
        }

        std::fill(chosen.begin(), chosen.end(), uint8_t{0u});
        int32_t* out_ids = topk_ids + static_cast<size_t>(t) * static_cast<size_t>(top_k);
        float* out_w = topk_weights + static_cast<size_t>(t) * static_cast<size_t>(top_k);

        for (int k = 0; k < top_k; ++k) {
            int best_e = -1;
            float best_s = -std::numeric_limits<float>::infinity();
            for (int e = 0; e < num_experts; ++e) {
                if (chosen[static_cast<size_t>(e)] != 0u) continue;
                const float s = sel_scores[static_cast<size_t>(e)];
                if (best_e < 0 || s > best_s) {
                    best_e = e;
                    best_s = s;
                }
            }
            chosen[static_cast<size_t>(best_e)] = 1u;
            out_ids[k] = best_e;
            out_w[k] = scores[static_cast<size_t>(best_e)];
        }

        if (kind == MoeRoutingKind::TopKThenSoftmax) {
            float m_top = out_w[0];
            for (int k = 1; k < top_k; ++k) {
                if (out_w[k] > m_top) m_top = out_w[k];
            }
            double sum_w = 0.0;
            for (int k = 0; k < top_k; ++k) {
                const double ev = std::exp(static_cast<double>(out_w[k] - m_top));
                out_w[k] = static_cast<float>(ev);
                sum_w += ev;
            }
            const float inv = sum_w > 0.0 ? static_cast<float>(1.0 / sum_w) : 0.0f;
            for (int k = 0; k < top_k; ++k) {
                out_w[k] *= inv * routed_scaling_factor;
            }
        } else {
            if (norm_topk_prob) {
                double sum_w = 0.0;
                for (int k = 0; k < top_k; ++k) {
                    sum_w += static_cast<double>(out_w[k]);
                }
                const float denom = sum_w > 1.0e-20 ? static_cast<float>(sum_w) : 1.0e-20f;
                for (int k = 0; k < top_k; ++k) {
                    out_w[k] = (out_w[k] / denom) * routed_scaling_factor;
                }
            } else {
                for (int k = 0; k < top_k; ++k) {
                    out_w[k] *= routed_scaling_factor;
                }
            }
        }
    }
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

struct MoeRouterParams {
    const __nv_bfloat16* x = nullptr;                     // [num_tokens, hidden_size]
    const __nv_bfloat16* weight = nullptr;                // [num_experts, hidden_size]
    const __nv_bfloat16* bias = nullptr;                  // optional [num_experts]
    const float* e_score_correction_bias = nullptr;       // optional [num_experts]
    int32_t* topk_ids = nullptr;                          // [num_tokens, top_k]
    float* topk_weights = nullptr;                        // [num_tokens, top_k]

    int32_t num_tokens = 0;
    int32_t hidden_size = 0;
    int32_t num_experts = 0;
    int32_t top_k = 0;

    MoeRoutingKind kind = MoeRoutingKind::TopKThenSoftmax;
    bool norm_topk_prob = true;
    float routed_scaling_factor = 1.0f;

    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    bool pdl_wait = false;
    bool pdl_trigger = false;
};

// Launches BF16 router projection + fused bias & Top-K gating kernel.
// Zero host synchronizations, CUDA-Graph safe, strict FP32 accumulation.
void launch_moe_router_topk(
    cublasHandle_t blas,
    const MoeRouterParams& params,
    cudaStream_t stream);

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
