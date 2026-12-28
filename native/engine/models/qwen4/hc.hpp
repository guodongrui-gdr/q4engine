#pragma once

#include "engine/core/dtype.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// Qwen4-35B-A3B-FP8 Hyper-Connection and Layer-1 PLE geometry constants.
inline constexpr int kHcHiddenSize = 2048;
inline constexpr int kHcCount = 4;
inline constexpr int kHcDim = kHcHiddenSize * kHcCount;   // 8192
inline constexpr int kHcLowRank = 256;
inline constexpr int kHcPackedRows = kHcLowRank + kHcCount + 12; // 272 (padded as in gdn.py)
inline constexpr int kHcCombineNormDownFusedMaxM = 64;
inline constexpr float kRmsNormEps = 1.0e-6f;

inline constexpr int kPleKernelSize = 4;
inline constexpr int kPleDilation = 3;
inline constexpr int kPleHistoryLen = (kPleKernelSize - 1) * kPleDilation; // 9
inline constexpr int kPleChannels = kHcDim;                                 // 8192
inline constexpr int kPleValueDim = kHcHiddenSize;                          // 2048
inline constexpr float kPleGateFloor = 1.0e-6f;

// -----------------------------------------------------------------------------
// Host-testable PLE dilated convolution tap & writeback index planners
// -----------------------------------------------------------------------------
struct PleTapSource {
    bool from_state = false;
    int index = 0; // state slot [0..state_len-1] if from_state, else input row offset from q_start
};

inline PleTapSource ple_conv_tap_source(int row_in_req, int tap_k,
                                        int dilation = kPleDilation,
                                        int state_len = kPleHistoryLen) noexcept {
    const int h = row_in_req + dilation * tap_k;
    if (h < state_len) {
        return {true, h};
    }
    return {false, h - state_len};
}

inline PleTapSource ple_conv_writeback_source(int dst_slot, int qlen,
                                              int state_len = kPleHistoryLen) noexcept {
    const int m = qlen + dst_slot;
    if (m < state_len) {
        return {true, m};
    }
    return {false, m - state_len};
}

// -----------------------------------------------------------------------------
// CPU reference implementations (exact rounding boundaries matching
// q4engine/sm120/{gdn,head,ple}.py and vLLM nvidia/ops/hc.py + common/ops/ple.py)
// -----------------------------------------------------------------------------
inline void grouped_gemma_rmsnorm_cpu(
    std::span<const uint16_t> x,       // [M, dim]
    std::span<const uint16_t> weight,  // [dim] or [dim/num_groups]
    std::span<uint16_t> y,             // [M, dim]
    int num_tokens,
    int dim = kHcDim,
    int num_groups = kHcCount,
    float eps = kRmsNormEps) {
    const int group_dim = dim / num_groups;
    const bool w_shared = static_cast<int>(weight.size()) == group_dim;
    if (num_tokens < 0 || dim <= 0 || num_groups <= 0 || dim % num_groups != 0 ||
        static_cast<int>(x.size()) < num_tokens * dim ||
        static_cast<int>(y.size()) < num_tokens * dim ||
        (!w_shared && static_cast<int>(weight.size()) != dim)) {
        throw std::invalid_argument("grouped_gemma_rmsnorm_cpu: invalid shapes");
    }
    for (int t = 0; t < num_tokens; ++t) {
        for (int g = 0; g < num_groups; ++g) {
            const int base = t * dim + g * group_dim;
            float sum_sq = 0.0f;
            for (int i = 0; i < group_dim; ++i) {
                const float v = bf16_bits_to_f32(x[base + i]);
                sum_sq += v * v;
            }
            const float rrms = 1.0f / std::sqrt(sum_sq / static_cast<float>(group_dim) + eps);
            const int w_base = w_shared ? 0 : g * group_dim;
            for (int i = 0; i < group_dim; ++i) {
                const float norm = bf16_bits_to_f32(x[base + i]) * rrms;
                const float w = bf16_bits_to_f32(weight[w_base + i]);
                y[base + i] = f32_to_bf16_bits(norm + norm * w);
            }
        }
    }
}

inline void hc_combine_cpu(
    std::span<const uint16_t> residual,    // [M, hc_count * hc_dim]
    std::span<const uint16_t> routed,      // [M, hc_dim]
    std::span<const uint16_t> shared,      // [M, hc_dim] or empty
    std::span<const uint16_t> shared_gate, // [M] or empty
    std::span<const uint16_t> injection,   // [M, hc_count] or empty
    std::span<uint16_t> out,               // [M, hc_count * hc_dim]
    int num_tokens,
    int hc_dim = kHcHiddenSize,
    int hc_count = kHcCount) {
    const int dim = hc_dim * hc_count;
    const bool has_shared = !shared.empty();
    const bool has_inj = !injection.empty();
    if (has_shared != !shared_gate.empty()) {
        throw std::invalid_argument("hc_combine_cpu: shared and shared_gate must match");
    }
    for (int t = 0; t < num_tokens; ++t) {
        const float sg = has_shared ? sigmoid_f32(bf16_bits_to_f32(shared_gate[t])) : 0.0f;
        for (int s = 0; s < hc_count; ++s) {
            const float inj = has_inj
                ? 2.0f * sigmoid_f32(bf16_bits_to_f32(injection[t * hc_count + s]) / static_cast<float>(hc_count))
                : 1.0f;
            for (int i = 0; i < hc_dim; ++i) {
                // FP32 deferred gated shared combine without intermediate BF16 rounding.
                float b = bf16_bits_to_f32(routed[t * hc_dim + i]);
                if (has_shared) {
                    b += sg * bf16_bits_to_f32(shared[t * hc_dim + i]);
                }
                if (has_inj) {
                    b *= inj;
                }
                const float r = bf16_bits_to_f32(residual[t * dim + s * hc_dim + i]);
                out[t * dim + s * hc_dim + i] = f32_to_bf16_bits(r + b);
            }
        }
    }
}

inline void hc_combine_norm_cpu(
    std::span<const uint16_t> residual,    // [M, hc_count * hc_dim]
    std::span<const uint16_t> routed,      // [M, hc_dim]
    std::span<const uint16_t> shared,      // [M, hc_dim] or empty
    std::span<const uint16_t> shared_gate, // [M] or empty
    std::span<const uint16_t> injection,   // [M, hc_count] or empty
    std::span<const uint16_t> weight,      // [hc_count * hc_dim] or [hc_dim]
    std::span<uint16_t> out_residual,      // [M, hc_count * hc_dim]
    std::span<uint16_t> out_norm,          // [M, hc_count * hc_dim]
    int num_tokens,
    int hc_dim = kHcHiddenSize,
    int hc_count = kHcCount,
    float eps = kRmsNormEps) {
    hc_combine_cpu(residual, routed, shared, shared_gate, injection, out_residual,
                   num_tokens, hc_dim, hc_count);
    grouped_gemma_rmsnorm_cpu(out_residual, weight, out_norm,
                              num_tokens, hc_dim * hc_count, hc_count, eps);
}

inline void hc_combine_norm_down_cpu(
    std::span<const uint16_t> residual,    // [M, hc_count * hc_dim]
    std::span<const uint16_t> routed,      // [M, hc_dim]
    std::span<const uint16_t> shared,      // [M, hc_dim] or empty
    std::span<const uint16_t> shared_gate, // [M] or empty
    std::span<const uint16_t> injection,   // [M, hc_count] or empty
    std::span<const uint16_t> norm_weight, // [hc_count * hc_dim] or [hc_dim]
    std::span<const uint16_t> down_weight, // [out_rows, hc_count * hc_dim]
    std::span<uint16_t> out_residual,      // [M, hc_count * hc_dim]
    std::span<uint16_t> out_norm,          // [M, hc_count * hc_dim]
    std::span<uint16_t> out_packed,        // [M, out_rows]
    int num_tokens,
    int out_rows,
    int hc_dim = kHcHiddenSize,
    int hc_count = kHcCount,
    float eps = kRmsNormEps) {
    hc_combine_norm_cpu(residual, routed, shared, shared_gate, injection, norm_weight,
                        out_residual, out_norm, num_tokens, hc_dim, hc_count, eps);
    const int k_dim = hc_dim * hc_count;
    for (int t = 0; t < num_tokens; ++t) {
        const size_t x_off = static_cast<size_t>(t) * k_dim;
        const size_t y_off = static_cast<size_t>(t) * out_rows;
        for (int n = 0; n < out_rows; ++n) {
            const size_t w_off = static_cast<size_t>(n) * k_dim;
            float acc = 0.0f;
            for (int k = 0; k < k_dim; ++k) {
                acc += bf16_bits_to_f32(out_norm[x_off + k]) *
                       bf16_bits_to_f32(down_weight[w_off + k]);
            }
            out_packed[y_off + n] = f32_to_bf16_bits(acc);
        }
    }
}

inline void hc_silu_cpu(
    std::span<const uint16_t> x,
    std::span<uint16_t> y,
    int num_tokens,
    int dim = kHcLowRank,
    int hc_count = kHcCount) {
    for (int t = 0; t < num_tokens; ++t) {
        for (int i = 0; i < dim; ++i) {
            const float v = bf16_bits_to_f32(x[t * dim + i]) / static_cast<float>(hc_count);
            y[t * dim + i] = f32_to_bf16_bits(v * sigmoid_f32(v));
        }
    }
}

inline void hc_gate_mix_cpu(
    std::span<const uint16_t> x,     // [M, hc_count * hc_dim]
    std::span<const uint16_t> gate,  // [M, hc_count * hc_dim]
    std::span<uint16_t> y,           // [M, hc_dim]
    int num_tokens,
    int hc_dim = kHcHiddenSize,
    int hc_count = kHcCount) {
    const int dim = hc_dim * hc_count;
    for (int t = 0; t < num_tokens; ++t) {
        for (int i = 0; i < hc_dim; ++i) {
            float acc = 0.0f;
            for (int s = 0; s < hc_count; ++s) {
                const int idx = t * dim + s * hc_dim + i;
                const float g = sigmoid_f32(bf16_bits_to_f32(gate[idx]));
                const float v = bf16_bits_to_f32(x[idx]);
                acc += g * v;
            }
            y[t * hc_dim + i] = f32_to_bf16_bits(acc / static_cast<float>(hc_count));
        }
    }
}

inline void ple_gate_cpu(
    std::span<const uint16_t> key,         // [T, hc_count * h]
    std::span<const uint16_t> value,       // [T, h]
    std::span<const uint16_t> hidden,      // [T, hc_count * h]
    std::span<const uint16_t> norm_key_w,  // [hc_count * h]
    std::span<const uint16_t> norm_qry_w,  // [hc_count * h]
    std::span<const uint16_t> norm_conv_w, // [hc_count * h]
    std::span<uint16_t> gated,             // [T, hc_count * h]
    std::span<uint16_t> normed,            // [T, hc_count * h]
    int num_tokens,
    int h = kPleValueDim,
    int hc_count = kHcCount,
    float eps = kRmsNormEps) {
    const int dim = h * hc_count;
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(h));
    for (int t = 0; t < num_tokens; ++t) {
        for (int s = 0; s < hc_count; ++s) {
            const int base = t * dim + s * h;
            float k_sq = 0.0f;
            float q_sq = 0.0f;
            for (int i = 0; i < h; ++i) {
                const float kv = bf16_bits_to_f32(key[base + i]);
                const float qv = bf16_bits_to_f32(hidden[base + i]);
                k_sq += kv * kv;
                q_sq += qv * qv;
            }
            const float k_rrms = 1.0f / std::sqrt(k_sq / static_cast<float>(h) + eps);
            const float q_rrms = 1.0f / std::sqrt(q_sq / static_cast<float>(h) + eps);
            // Match exact intermediate BF16 materializations from common/ops/ple.py.
            float prod_sum = 0.0f;
            for (int i = 0; i < h; ++i) {
                const float kv = bf16_bits_to_f32(key[base + i]);
                const float qv = bf16_bits_to_f32(hidden[base + i]);
                const float nkv = bf16_bits_to_f32(norm_key_w[s * h + i]);
                const float nqv = bf16_bits_to_f32(norm_qry_w[s * h + i]);
                const float kn = round_bf16_f32(kv * k_rrms * (1.0f + nkv));
                const float qn = round_bf16_f32(qv * q_rrms * (1.0f + nqv));
                const float p = round_bf16_f32(kn * qn);
                prod_sum += p;
            }
            const float dot = round_bf16_f32(prod_sum);
            const float d = round_bf16_f32(dot * inv_sqrt_h);
            const float sign = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
            const float mag = round_bf16_f32(std::sqrt(std::max(std::abs(d), kPleGateFloor)));
            const float g = round_bf16_f32(sigmoid_f32(sign * mag));

            float g_sq = 0.0f;
            for (int i = 0; i < h; ++i) {
                const float v = bf16_bits_to_f32(value[t * h + i]);
                const uint16_t gb = f32_to_bf16_bits(g * v);
                gated[base + i] = gb;
                const float gf = bf16_bits_to_f32(gb);
                g_sq += gf * gf;
            }
            const float g_rrms = 1.0f / std::sqrt(g_sq / static_cast<float>(h) + eps);
            for (int i = 0; i < h; ++i) {
                const float gf = bf16_bits_to_f32(gated[base + i]);
                const float ncw = bf16_bits_to_f32(norm_conv_w[s * h + i]);
                normed[base + i] = f32_to_bf16_bits(gf * g_rrms * (1.0f + ncw));
            }
        }
    }
}

inline void ple_dilated_conv_cpu(
    std::span<const uint16_t> normed_x,       // [qlen, channels]
    std::span<const uint16_t> conv_weights,   // [channels, kernel_size]
    std::span<uint16_t> state,                // [state_len, channels] (oldest..newest, updated in place)
    std::span<uint16_t> gated_residual,       // [qlen, channels] (in/out)
    std::span<const uint16_t> outer_residual, // [qlen, channels] or empty
    int qlen,
    bool has_initial_state,
    int channels = kPleChannels,
    int kernel_size = kPleKernelSize,
    int dilation = kPleDilation) {
    const int state_len = (kernel_size - 1) * dilation;
    const bool fuse_res = !outer_residual.empty();
    for (int j = 0; j < qlen; ++j) {
        for (int c = 0; c < channels; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < kernel_size; ++k) {
                const PleTapSource src = ple_conv_tap_source(j, k, dilation, state_len);
                float tap = 0.0f;
                if (src.from_state) {
                    tap = has_initial_state
                        ? bf16_bits_to_f32(state[src.index * channels + c])
                        : 0.0f;
                } else {
                    tap = bf16_bits_to_f32(normed_x[src.index * channels + c]);
                }
                const float w = bf16_bits_to_f32(conv_weights[c * kernel_size + k]);
                acc += w * tap;
            }
            const float conv = round_bf16_f32(acc);
            const float conv_out = round_bf16_f32(conv * sigmoid_f32(conv));
            if (fuse_res) {
                const float g = bf16_bits_to_f32(gated_residual[j * channels + c]);
                const float ple_out = round_bf16_f32(g + conv_out);
                const float outer = bf16_bits_to_f32(outer_residual[j * channels + c]);
                gated_residual[j * channels + c] = f32_to_bf16_bits(outer + ple_out);
            } else {
                gated_residual[j * channels + c] = f32_to_bf16_bits(conv_out);
            }
        }
    }
    // Update history state after all tokens read the old state.
    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < state_len; ++i) {
            const PleTapSource src = ple_conv_writeback_source(i, qlen, state_len);
            uint16_t val = 0;
            if (src.from_state) {
                val = has_initial_state ? state[src.index * channels + c] : 0;
            } else {
                val = normed_x[src.index * channels + c];
            }
            state[i * channels + c] = val;
        }
    }
}

// -----------------------------------------------------------------------------
// SM120 CUDA kernel launchers (zero runtime allocations, CUDA-Graph safe)
// -----------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

void launch_grouped_gemma_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* y,
    int num_tokens,
    int stride_x,
    int stride_y,
    int dim,
    int num_groups,
    bool weight_shared,
    float eps,
    cudaStream_t stream);

void launch_hc_combine(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* routed,
    const __nv_bfloat16* shared,       // nullable
    const __nv_bfloat16* shared_gate,  // nullable iff shared == nullptr
    const __nv_bfloat16* injection,    // nullable
    __nv_bfloat16* out,
    int num_tokens,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int hc_dim,
    int hc_count,
    cudaStream_t stream);

void launch_hc_combine_norm(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* routed,
    const __nv_bfloat16* shared,       // nullable
    const __nv_bfloat16* shared_gate,  // nullable iff shared == nullptr
    const __nv_bfloat16* injection,    // nullable
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out_residual,
    __nv_bfloat16* out_norm,
    int num_tokens,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    int hc_dim,
    int hc_count,
    bool weight_shared,
    float eps,
    cudaStream_t stream);

// Fused 4-stream HC combine + grouped Gemma RMSNorm + down_inject projection [out_rows, hc_count * hc_dim].
// Matches exact BF16 rounding boundaries of launch_hc_combine_norm -> gemm_bf16(down_weight):
//   1) out_residual = BF16(residual + inj * (routed + sigmoid(shared_gate) * shared));
//   2) out_norm     = BF16(GroupedGemmaRMSNorm(out_residual, norm_weight, eps));
//   3) out_packed   = BF16(FP32_accum(out_norm @ down_weight^T)) for cols 0..out_rows-1.
// Fast SM120 path covers M = 1..64 (kHcCombineNormDownFusedMaxM), hc_dim == 2048,
// hc_count == 4（可选输入 shared 和 injection 同时支持空指针与非空指针，使用 256 位宽流式读取，严格
// FP32 累加，零寄存器溢出，零临时工作区，支持 SM120 核函数提前启动机制）：
//   - M == 1..16：先运行 combine_norm（提前触发后继启动）再接零 X 共享内存的 Cluster-4 BN=8 BF16 Tensor Core
//     down 矩阵乘（136 个线程块，留出 52 个 SM，在等待前序核函数完成前 100% 预取 4.46 MiB down_weight，并在矩阵乘完成后
//     提前触发下游 silu_up_gate_mix，使其在 4 块集群分布式共享内存归约期间预取 3/4 up_weight，寄存器 48..60，共享内存 3.2..9.7 KiB）。
//   - M == 17..64：先运行 combine_norm（提前触发后继启动）再接零 X 共享内存的 Cluster-4 BN=16 BF16 Tensor Core
//     down 矩阵乘（M=17..32 用 2 切片版本，M=33..64 用 M=32 分块版本）。
// Non-aliasing contract for the single-launch fast path: out_residual and out_norm must not alias
// residual, and out_packed must not overlap injection (aliased, unaligned, or M > 64 calls
// automatically fall back to a race-free 2-step path).
void launch_hc_combine_norm_down_fused(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* routed,
    const __nv_bfloat16* shared,       // nullable
    const __nv_bfloat16* shared_gate,  // nullable iff shared == nullptr
    const __nv_bfloat16* injection,    // nullable
    const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* down_weight,  // [out_rows, hc_count * hc_dim] row-major BF16
    __nv_bfloat16* out_residual,
    __nv_bfloat16* out_norm,
    __nv_bfloat16* out_packed,         // [num_tokens, stride_packed] BF16 (writes cols 0..out_rows-1)
    int num_tokens,
    int out_rows,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    int stride_packed,
    int hc_dim,
    int hc_count,
    bool weight_shared,
    float eps,
    cudaStream_t stream);

void launch_hc_silu(
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    int num_tokens,
    int stride_x,
    int stride_y,
    int dim,
    int hc_count,
    cudaStream_t stream);

void launch_hc_gate_mix(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    __nv_bfloat16* y,
    int num_tokens,
    int stride_x,
    int stride_gate,
    int stride_y,
    int hc_dim,
    int hc_count,
    cudaStream_t stream);

// Fused HC SiLU + Up projection [hc_count * hc_dim, hc_rank] + 4-stream gate_mix -> [M, hc_dim].
// Matches exact BF16 rounding boundaries of launch_hc_silu -> gemm_bf16(up) -> launch_hc_gate_mix:
//   1) silu(hc_packed[m, 0..hc_rank-1] / hc_count) in FP32 rounded to BF16;
//   2) matmul against row-major BF16 up_weight with strict FP32 accumulation rounded to BF16;
//   3) 4-stream sigmoid(gate_bf16) * hc_norm mix in FP32 scaled by 1/hc_count rounded to BF16.
// Fast SM120 BF16 Tensor Core path covers M = 1..64, hc_count == 4, hc_dim == 2048, hc_rank == 256
// with arbitrary row strides (e.g. stride_packed = 272 in attn_hc/mlp_hc or 256 in final_mixer).
// M = 1..16 uses single-slice CTA (grid 256); M = 17..32 uses 2x 16-row M-slices (grid 256x2,
// L2::evict_normal); M = 33..64 uses 2x 32-row M-slices (grid 256x2, L2::evict_normal).
void launch_hc_silu_up_gate_mix_fused(
    const __nv_bfloat16* hc_packed,
    const __nv_bfloat16* up_weight,
    const __nv_bfloat16* hc_norm,
    __nv_bfloat16* out,
    int num_tokens,
    int stride_packed,
    int stride_norm,
    int stride_out,
    int hc_dim,
    int hc_count,
    int hc_rank,
    cudaStream_t stream);

void launch_ple_fp8_dequant_scale(
    const uint8_t* raw_fp8,        // [num_tokens, width] E4M3FN
    const __nv_bfloat16* scale,    // [1] BF16 weight_scale
    __nv_bfloat16* out,            // [num_tokens, width] BF16
    int num_tokens,
    int width,
    cudaStream_t stream);

void launch_ple_gate(
    const __nv_bfloat16* key,         // [T, hc_count * h]
    const __nv_bfloat16* value,       // [T, h]
    const __nv_bfloat16* hidden,      // [T, hc_count * h]
    const __nv_bfloat16* norm_key_w,  // [hc_count * h]
    const __nv_bfloat16* norm_qry_w,  // [hc_count * h]
    const __nv_bfloat16* norm_conv_w, // [hc_count * h]
    __nv_bfloat16* gated,             // [T, hc_count * h]
    __nv_bfloat16* normed,            // [T, hc_count * h]
    int num_tokens,
    int stride_key,
    int stride_value,
    int h,
    int hc_count,
    float eps,
    cudaStream_t stream);

void launch_ple_dilated_conv_decode(
    const __nv_bfloat16* normed_x,        // [num_reqs, channels]
    __nv_bfloat16* conv_state,            // [slots, state_len, channels] (or strided)
    const __nv_bfloat16* conv_weights,    // [channels, kernel_size]
    __nv_bfloat16* gated_residual,        // [num_reqs, channels] (in/out)
    const __nv_bfloat16* outer_residual,  // [num_reqs, channels] (nullable)
    const int32_t* state_indices,         // [num_reqs]
    const uint8_t* has_initial_states,    // [num_reqs] (nullable -> all true)
    int num_reqs,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int64_t state_chan_stride,
    int channels,
    int kernel_size,
    int dilation,
    int null_state_id,
    cudaStream_t stream);

void launch_ple_dilated_conv_prefill(
    const __nv_bfloat16* normed_x,        // [total_tokens, channels]
    __nv_bfloat16* conv_state,            // [slots, state_len, channels] (or strided)
    const __nv_bfloat16* conv_weights,    // [channels, kernel_size]
    __nv_bfloat16* gated_residual,        // [total_tokens, channels] (in/out)
    const __nv_bfloat16* outer_residual,  // [total_tokens, channels] (nullable)
    const int32_t* state_indices,         // [num_reqs]
    const int32_t* query_start_loc,       // [num_reqs + 1]
    const uint8_t* has_initial_states,    // [num_reqs] (nullable -> all true)
    int total_tokens,
    int num_reqs,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int64_t state_chan_stride,
    int channels,
    int kernel_size,
    int dilation,
    int null_state_id,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// 依赖核函数提前启动机制的链式调用接口
// (All existing launcher signatures above remain 100% unchanged.)
// -----------------------------------------------------------------------------
void launch_hc_combine_norm_pdl(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* routed,
    const __nv_bfloat16* shared,       // nullable
    const __nv_bfloat16* shared_gate,  // nullable iff shared == nullptr
    const __nv_bfloat16* injection,    // nullable
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out_residual,
    __nv_bfloat16* out_norm,
    int num_tokens,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    int hc_dim,
    int hc_count,
    bool weight_shared,
    float eps,
    cudaStream_t stream,
    bool pdl_wait = false,
    bool pdl_trigger = true);

void launch_hc_combine_norm_down_fused_pdl(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* routed,
    const __nv_bfloat16* shared,       // nullable
    const __nv_bfloat16* shared_gate,  // nullable iff shared == nullptr
    const __nv_bfloat16* injection,    // nullable
    const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* down_weight,  // [out_rows, hc_count * hc_dim] row-major BF16
    __nv_bfloat16* out_residual,
    __nv_bfloat16* out_norm,
    __nv_bfloat16* out_packed,         // [num_tokens, stride_packed] BF16 (writes cols 0..out_rows-1)
    int num_tokens,
    int out_rows,
    int stride_res,
    int stride_routed,
    int stride_shared,
    int stride_inj,
    int stride_out,
    int stride_norm,
    int stride_packed,
    int hc_dim,
    int hc_count,
    bool weight_shared,
    float eps,
    cudaStream_t stream,
    bool pdl_wait = false,
    bool pdl_trigger = true);

void launch_hc_silu_up_gate_mix_fused_pdl(
    const __nv_bfloat16* hc_packed,
    const __nv_bfloat16* up_weight,
    const __nv_bfloat16* hc_norm,
    __nv_bfloat16* out,
    int num_tokens,
    int stride_packed,
    int stride_norm,
    int stride_out,
    int hc_dim,
    int hc_count,
    int hc_rank,
    cudaStream_t stream,
    bool pdl_wait = true,
    bool pdl_trigger = true,
    __nv_bfloat16* aux_capture_out = nullptr,
    int aux_capture_stride = 0);

void launch_ple_gate_pdl(
    const __nv_bfloat16* key,         // [T, hc_count * h]
    const __nv_bfloat16* value,       // [T, h]
    const __nv_bfloat16* hidden,      // [T, hc_count * h]
    const __nv_bfloat16* norm_key_w,  // [hc_count * h]
    const __nv_bfloat16* norm_qry_w,  // [hc_count * h]
    const __nv_bfloat16* norm_conv_w, // [hc_count * h]
    __nv_bfloat16* gated,             // [T, hc_count * h]
    __nv_bfloat16* normed,            // [T, hc_count * h]
    int num_tokens,
    int stride_key,
    int stride_value,
    int h,
    int hc_count,
    float eps,
    cudaStream_t stream,
    bool pdl_wait = false,
    bool pdl_trigger = true);

void launch_ple_dilated_conv_decode_pdl(
    const __nv_bfloat16* normed_x,        // [num_reqs, channels]
    __nv_bfloat16* conv_state,            // [slots, state_len, channels] (or strided)
    const __nv_bfloat16* conv_weights,    // [channels, kernel_size]
    __nv_bfloat16* gated_residual,        // [num_reqs, channels] (in/out)
    const __nv_bfloat16* outer_residual,  // [num_reqs, channels] (nullable)
    const int32_t* state_indices,         // [num_reqs]
    const uint8_t* has_initial_states,    // [num_reqs] (nullable -> all true)
    int num_reqs,
    int64_t state_slot_stride,
    int64_t state_time_stride,
    int64_t state_chan_stride,
    int channels,
    int kernel_size,
    int dilation,
    int null_state_id,
    cudaStream_t stream,
    bool pdl_wait = true,
    bool pdl_trigger = true);

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
