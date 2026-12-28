#pragma once

#include "engine/core/dtype.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

inline constexpr int kQwen4VocabSize = 248320;
inline constexpr int kSamplerBlocksPerRow = 128;
inline constexpr int kSamplerRadixBins = 256;
inline constexpr int kFastTopKMax = 64;
inline constexpr int kBatchedSamplerMaxFastBlocksTotal = 1024;

struct SamplingConfig {
    float temperature = 1.0f;
    int top_k = 0;               // 0 or -1 disables
    float top_p = 1.0f;          // (0, 1]
    float min_p = 0.0f;          // [0, 1]
    float repetition_penalty = 1.0f; // > 0
    float frequency_penalty = 0.0f;  // [-2, 2]
    float presence_penalty = 0.0f;   // [-2, 2]
};

// Matches q4engine/reference/sampling.py SamplingParams.__post_init__.
inline SamplingConfig normalize_sampling_config(SamplingConfig cfg) {
    if (!std::isfinite(cfg.temperature) || !std::isfinite(cfg.top_p) ||
        !std::isfinite(cfg.min_p) || !std::isfinite(cfg.repetition_penalty) ||
        !std::isfinite(cfg.frequency_penalty) || !std::isfinite(cfg.presence_penalty) ||
        cfg.temperature < 0.0f || cfg.temperature > 2.0f ||
        cfg.top_p <= 0.0f || cfg.top_p > 1.0f ||
        cfg.min_p < 0.0f || cfg.min_p > 1.0f ||
        cfg.repetition_penalty <= 0.0f ||
        std::abs(cfg.frequency_penalty) > 2.0f ||
        std::abs(cfg.presence_penalty) > 2.0f ||
        cfg.top_k < -1) {
        throw std::invalid_argument("invalid sampling parameters");
    }
    if (cfg.temperature > 0.0f && cfg.temperature < 0.01f) {
        cfg.temperature = 0.01f;
    }
    if (cfg.temperature == 0.0f) {
        cfg.top_k = 0;
        cfg.top_p = 1.0f;
        cfg.min_p = 0.0f;
    }
    if (cfg.top_k < 0) {
        cfg.top_k = 0;
    }
    return cfg;
}

// Order-preserving float -> uint32 mapping (-0.0 normalized to +0.0).
// Finite a < b iff sortable_f32_key(a) < sortable_f32_key(b).
inline constexpr uint32_t sortable_f32_key(float v) noexcept {
    if (v == 0.0f) {
        v = 0.0f; // normalize -0.0f to +0.0f
    }
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

inline constexpr float unsortable_f32_key(uint32_t key) noexcept {
    const uint32_t bits = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
    return std::bit_cast<float>(bits);
}

// -----------------------------------------------------------------------------
// Device workspace sizing (zero cudaMalloc during inference, CUDA-Graph safe)
// -----------------------------------------------------------------------------
struct SamplerWorkspaceLayout {
    size_t work_logits_offset = 0;     // [vocab_size] float32
    size_t counts_offset = 0;          // [vocab_size] int32
    size_t seen_offset = 0;            // [vocab_size] uint8
    size_t partial_vals_offset = 0;    // [blocks_per_row] float32
    size_t partial_ids_offset = 0;     // [blocks_per_row] int32
    size_t block_counts_offset = 0;    // [blocks_per_row] int32
    size_t block_sums_offset = 0;      // [blocks_per_row] double
    size_t hist_counts_offset = 0;     // [256] uint32
    size_t hist_sums_offset = 0;       // [256] double
    size_t scalar_state_offset = 0;    // scalars (threshold key, n_above, max_val, total_sum)
    size_t total_bytes = 0;
};

inline SamplerWorkspaceLayout plan_sampler_workspace(int vocab_size = kQwen4VocabSize,
                                                     int blocks_per_row = kSamplerBlocksPerRow) noexcept {
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255u) & ~size_t{255u}; };
    SamplerWorkspaceLayout l{};
    size_t off = 0;
    l.work_logits_offset = off;
    off += align256(static_cast<size_t>(vocab_size) * sizeof(float));
    l.counts_offset = off;
    off += align256(static_cast<size_t>(vocab_size) * sizeof(int32_t));
    l.seen_offset = off;
    off += align256(static_cast<size_t>(vocab_size) * sizeof(uint8_t));
    l.partial_vals_offset = off;
    off += align256(static_cast<size_t>(blocks_per_row) * sizeof(float));
    l.partial_ids_offset = off;
    off += align256(static_cast<size_t>(blocks_per_row) * sizeof(int32_t));
    l.block_counts_offset = off;
    off += align256(static_cast<size_t>(blocks_per_row) * sizeof(int32_t));
    l.block_sums_offset = off;
    off += align256(static_cast<size_t>(blocks_per_row) * sizeof(double));
    l.hist_counts_offset = off;
    off += align256(static_cast<size_t>(kSamplerRadixBins) * sizeof(uint32_t));
    l.hist_sums_offset = off;
    off += align256(static_cast<size_t>(kSamplerRadixBins) * sizeof(double));
    l.scalar_state_offset = off;
    off += align256(128u);
    l.total_bytes = off;
    return l;
}

inline int select_fast_topk_blocks_per_row(int num_rows, int vocab_size) noexcept {
    const int rows = (num_rows > 0) ? num_rows : 1;
    const int vec_blocks = (vocab_size > 0) ? ((vocab_size + 2047) / 2048) : 1;
    int target = 128;
    if (rows > 32) {
        target = 16;
    } else if (rows > 8) {
        target = 32;
    } else if (rows > 2) {
        target = 64;
    }
    int budget_cap = kBatchedSamplerMaxFastBlocksTotal / rows;
    if (budget_cap < 1) budget_cap = 1;
    int b = target;
    if (b > vec_blocks) b = vec_blocks;
    if (b > budget_cap) b = budget_cap;
    if (b < 1) b = 1;
    return b;
}

struct BatchedSamplerWorkspaceLayout {
    size_t fast_partial_vals_offset = 0; // [max_blocks_total * kFastTopKMax] float32
    size_t fast_partial_ids_offset = 0;  // [max_blocks_total * kFastTopKMax] int32
    size_t mtp_row_accept_offset = 0;    // [max_rows] uint8
    size_t mtp_row_token_offset = 0;     // [max_rows] int32
    size_t radix_workspace_offset = 0;   // single-row SamplerWorkspaceLayout for fallback
    size_t radix_workspace_bytes = 0;
    size_t total_bytes = 0;
};

inline BatchedSamplerWorkspaceLayout plan_batched_sampler_workspace(
    int max_rows,
    int vocab_size = kQwen4VocabSize,
    bool include_radix_fallback = true) noexcept {
    auto align256 = [](size_t n) noexcept -> size_t { return (n + 255u) & ~size_t{255u}; };
    const int rows = (max_rows > 0) ? max_rows : 1;
    const int blocks_per_row = select_fast_topk_blocks_per_row(rows, vocab_size);
    const size_t max_blocks_total = std::max<size_t>(
        static_cast<size_t>(rows) * static_cast<size_t>(blocks_per_row),
        static_cast<size_t>(kBatchedSamplerMaxFastBlocksTotal));
    BatchedSamplerWorkspaceLayout l{};
    size_t off = 0;
    l.fast_partial_vals_offset = off;
    off += align256(max_blocks_total * static_cast<size_t>(kFastTopKMax) * sizeof(float));
    l.fast_partial_ids_offset = off;
    off += align256(max_blocks_total * static_cast<size_t>(kFastTopKMax) * sizeof(int32_t));
    l.mtp_row_accept_offset = off;
    off += align256(static_cast<size_t>(rows) * sizeof(uint8_t));
    l.mtp_row_token_offset = off;
    off += align256(static_cast<size_t>(rows) * sizeof(int32_t));
    l.radix_workspace_offset = off;
    if (include_radix_fallback) {
        l.radix_workspace_bytes = plan_sampler_workspace(vocab_size, kSamplerBlocksPerRow).total_bytes;
        off += align256(l.radix_workspace_bytes);
    }
    l.total_bytes = off;
    return l;
}

// -----------------------------------------------------------------------------
// Exact CPU reference implementation matching q4engine/reference/sampling.py
// -----------------------------------------------------------------------------
inline int32_t greedy_argmax_bf16_cpu(std::span<const uint16_t> logits) {
    if (logits.empty()) {
        throw std::invalid_argument("greedy_argmax_bf16_cpu: empty logits");
    }
    float best_val = -std::numeric_limits<float>::infinity();
    int32_t best_id = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const float v = bf16_bits_to_f32(logits[i]);
        if (i == 0 || v > best_val) {
            best_val = v;
            best_id = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

inline int32_t greedy_argmax_f32_cpu(std::span<const float> logits) {
    if (logits.empty()) {
        throw std::invalid_argument("greedy_argmax_f32_cpu: empty logits");
    }
    float best_val = -std::numeric_limits<float>::infinity();
    int32_t best_id = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const float v = logits[i];
        if (i == 0 || v > best_val) {
            best_val = v;
            best_id = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

inline std::vector<float> process_logits_cpu(
    std::span<const float> raw_logits,
    const SamplingConfig& raw_cfg,
    std::span<const int32_t> prompt_ids = {},
    std::span<const int32_t> output_ids = {}) {
    const SamplingConfig cfg = normalize_sampling_config(raw_cfg);
    const size_t vocab = raw_logits.size();
    if (vocab == 0) {
        throw std::invalid_argument("process_logits_cpu: empty logits");
    }
    std::vector<float> x(raw_logits.begin(), raw_logits.end());
    for (float v : x) {
        if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
            throw std::invalid_argument("process_logits_cpu: NaN or +Inf logit");
        }
    }

    // 1. Penalties (matching q4engine/reference/sampling.py ordering).
    const bool has_rep = (cfg.repetition_penalty != 1.0f);
    const bool has_freq = (cfg.frequency_penalty != 0.0f);
    const bool has_pres = (cfg.presence_penalty != 0.0f);
    if (has_rep || has_freq || has_pres) {
        std::vector<int32_t> counts(vocab, 0);
        std::vector<uint8_t> seen(vocab, 0);
        for (int32_t id : output_ids) {
            if (id < 0 || static_cast<size_t>(id) >= vocab) {
                throw std::invalid_argument("output token id out of range");
            }
            counts[id] += 1;
            seen[id] = 1;
        }
        for (int32_t id : prompt_ids) {
            if (id < 0 || static_cast<size_t>(id) >= vocab) {
                throw std::invalid_argument("prompt token id out of range");
            }
            seen[id] = 1;
        }
        const float inv_rep = 1.0f / cfg.repetition_penalty;
        for (size_t i = 0; i < vocab; ++i) {
            if (has_rep && seen[i]) {
                x[i] *= (x[i] > 0.0f) ? inv_rep : cfg.repetition_penalty;
            }
            if (has_freq && counts[i] > 0) {
                x[i] -= cfg.frequency_penalty * static_cast<float>(counts[i]);
            }
            if (has_pres && counts[i] > 0) {
                x[i] -= cfg.presence_penalty;
            }
        }
    }

    // 2. Temperature scaling.
    if (cfg.temperature != 0.0f && cfg.temperature != 1.0f) {
        for (float& v : x) {
            v /= cfg.temperature;
        }
    }

    // Validate at least one finite logit remains.
    float max_val = -std::numeric_limits<float>::infinity();
    bool any_finite = false;
    for (float v : x) {
        if (std::isfinite(v)) {
            any_finite = true;
            max_val = std::max(max_val, v);
        }
    }
    if (!any_finite) {
        throw std::invalid_argument("all tokens masked");
    }

    const float neg_inf = -std::numeric_limits<float>::infinity();

    // 3. min_p filtering.
    if (cfg.min_p > 0.0f) {
        const float threshold = max_val + std::log(cfg.min_p);
        for (float& v : x) {
            if (v < threshold) {
                v = neg_inf;
            }
        }
    }

    // 4. Exact top_k with lower-token-ID tie-breaking.
    if (cfg.top_k > 0 && static_cast<size_t>(cfg.top_k) < vocab) {
        const size_t k = static_cast<size_t>(cfg.top_k);
        std::vector<float> copy(x);
        std::nth_element(copy.begin(), copy.begin() + (vocab - k), copy.end());
        const float threshold = copy[vocab - k];
        if (std::isfinite(threshold)) {
            size_t n_above = 0;
            for (float v : x) {
                if (v > threshold) {
                    ++n_above;
                }
            }
            size_t eq_keep = k - n_above;
            for (size_t i = 0; i < vocab; ++i) {
                if (x[i] < threshold) {
                    x[i] = neg_inf;
                } else if (x[i] == threshold) {
                    if (eq_keep > 0) {
                        --eq_keep;
                    } else {
                        x[i] = neg_inf;
                    }
                }
            }
        }
    }

    // 5. Nucleus (top_p) filtering in FP64 with stable lower-ID tie order.
    if (cfg.top_p < 1.0f) {
        std::vector<size_t> order;
        order.reserve(vocab);
        for (size_t i = 0; i < vocab; ++i) {
            if (std::isfinite(x[i])) {
                order.push_back(i);
            }
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return x[a] > x[b];
        });
        if (!order.empty()) {
            const double m = static_cast<double>(x[order[0]]);
            std::vector<double> cdf(order.size());
            double running = 0.0;
            for (size_t i = 0; i < order.size(); ++i) {
                running += std::exp(static_cast<double>(x[order[i]]) - m);
                cdf[i] = running;
            }
            const double cutoff = static_cast<double>(cfg.top_p) * running;
            size_t count = order.size();
            for (size_t i = 0; i < order.size(); ++i) {
                if (cdf[i] >= cutoff) {
                    count = i + 1;
                    break;
                }
            }
            for (size_t i = count; i < order.size(); ++i) {
                x[order[i]] = neg_inf;
            }
        }
    }

    return x;
}

inline std::vector<double> probabilities_cpu(
    std::span<const float> raw_logits,
    const SamplingConfig& raw_cfg,
    std::span<const int32_t> prompt_ids = {},
    std::span<const int32_t> output_ids = {}) {
    const SamplingConfig cfg = normalize_sampling_config(raw_cfg);
    const std::vector<float> x = process_logits_cpu(raw_logits, cfg, prompt_ids, output_ids);
    std::vector<double> probs(x.size(), 0.0);
    if (cfg.temperature == 0.0f) {
        probs[static_cast<size_t>(greedy_argmax_f32_cpu(x))] = 1.0;
        return probs;
    }
    double max_val = -std::numeric_limits<double>::infinity();
    for (float v : x) {
        if (std::isfinite(v)) {
            max_val = std::max(max_val, static_cast<double>(v));
        }
    }
    double sum = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        if (std::isfinite(x[i])) {
            probs[i] = std::exp(static_cast<double>(x[i]) - max_val);
            sum += probs[i];
        }
    }
    for (double& p : probs) {
        p /= sum;
    }
    return probs;
}

inline std::vector<double> probabilities_bf16_cpu(
    std::span<const uint16_t> logits,
    const SamplingConfig& cfg,
    std::span<const int32_t> prompt_ids = {},
    std::span<const int32_t> output_ids = {}) {
    std::vector<float> f32(logits.size());
    std::transform(logits.begin(), logits.end(), f32.begin(), bf16_bits_to_f32);
    return probabilities_cpu(f32, cfg, prompt_ids, output_ids);
}

inline int32_t draw_from_probs_cpu(std::span<const double> probs, double uniform_01) {
    if (probs.empty() || uniform_01 < 0.0 || uniform_01 >= 1.0 || !std::isfinite(uniform_01)) {
        throw std::invalid_argument("draw_from_probs_cpu: invalid probs or uniform");
    }
    double total = 0.0;
    int32_t last_nonzero = -1;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            total += probs[i];
            last_nonzero = static_cast<int32_t>(i);
        }
    }
    if (last_nonzero < 0 || total <= 0.0) {
        throw std::invalid_argument("draw_from_probs_cpu: zero mass");
    }
    const double threshold = std::min(uniform_01 * total, std::nextafter(total, 0.0));
    double running = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            running += probs[i];
            if (running > threshold) {
                return static_cast<int32_t>(i);
            }
        }
    }
    return last_nonzero;
}

inline int32_t sample_bf16_cpu(
    std::span<const uint16_t> logits,
    const SamplingConfig& raw_cfg,
    double uniform_01,
    std::span<const int32_t> prompt_ids = {},
    std::span<const int32_t> output_ids = {}) {
    std::vector<float> f32(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        f32[i] = bf16_bits_to_f32(logits[i]);
    }
    const SamplingConfig cfg = normalize_sampling_config(raw_cfg);
    const std::vector<float> proc = process_logits_cpu(f32, cfg, prompt_ids, output_ids);
    if (cfg.temperature == 0.0f) {
        return greedy_argmax_f32_cpu(proc);
    }
    const std::vector<double> probs = probabilities_cpu(f32, cfg, prompt_ids, output_ids);
    return draw_from_probs_cpu(probs, uniform_01);
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

struct MtpVerifyDeviceOutput;

// Fast batched fused Greedy Argmax directly on BF16 logits [batch_size, vocab_size].
// Breaks exact ties by lower token ID. Zero host sync, CUDA-Graph safe.
// partial_vals: [batch_size * blocks_per_row] FP32
// partial_ids:  [batch_size * blocks_per_row] INT32
void launch_greedy_argmax_bf16(
    const __nv_bfloat16* logits,
    int32_t* out_token_ids,
    float* partial_vals,
    int32_t* partial_ids,
    int batch_size,
    int vocab_size,
    int blocks_per_row,
    cudaStream_t stream);

// Fast single-row full-vocab sampler supporting:
// - temperature == 0 (greedy argmax, lower-ID tie-break)
// - repetition / frequency / presence penalties (exact ordering per sampling.py)
// - min_p filtering
// - exact top_k via 4-pass 8-bit radix select + lower-ID tie-break
// - exact top_p (nucleus) via 4-pass 8-bit radix mass select in FP64 + lower-ID tie-break
// - deterministic FP64 CDF draw using uniform_u in [0, 1)
// All buffers reside in caller-supplied workspace (zero cudaMalloc during inference).
void launch_sample_bf16(
    const __nv_bfloat16* logits,       // [vocab_size]
    int32_t* out_token_id,             // [1] device output
    const SamplingConfig& cfg,
    const int32_t* prompt_ids,         // nullable
    int prompt_len,
    const int32_t* output_ids,         // nullable
    int output_len,
    double uniform_u,                  // in [0, 1)
    int vocab_size,
    void* workspace,                   // >= plan_sampler_workspace(vocab_size).total_bytes
    size_t workspace_bytes,
    cudaStream_t stream);

// Fast SM120 batched BF16 sampler supporting per-row (temperature, top_k, top_p, uniform_u)
// from device arrays with zero host sync.
// - temperature <= 0: greedy argmax (lower-ID tie-break)
// - 1 <= top_k <= 64: fast 2-kernel SM120 top-K + FP64 softmax + top_p + ascending-ID draw
// - top_k == 0 || top_k > 64: exact full-vocab radix fallback (when allow_radix_fallback=true)
void launch_sample_bf16_batched(
    const __nv_bfloat16* logits,       // [batch_size, vocab_size]
    int32_t* out_token_ids,            // [batch_size] device output
    const float* temperatures,         // [batch_size] device (<= 0 => greedy)
    const int32_t* top_ks,             // [batch_size] device (<= 0 => disabled)
    const float* top_ps,               // [batch_size] device in (0, 1]
    const double* uniform_us,          // [batch_size] device in [0, 1)
    int batch_size,
    int vocab_size,
    void* workspace,                   // >= plan_batched_sampler_workspace(...).total_bytes
    size_t workspace_bytes,
    cudaStream_t stream,
    bool allow_radix_fallback = true);

// Exact lossless delta-drafter MTP rejection sampling over step-major BF16 target logits:
//   logits[(t * stride + b) * vocab_size] for t in [0..K], b in [0..B-1]
//   draft_tokens[b * K + t]               for t in [0..K-1]
//   temperatures[b], top_ks[b], top_ps[b] for b in [0..B-1]
//   u_accept[b * K + t]                   for t in [0..K-1]
//   u_sample[b * (K + 1) + t]             for t in [0..K]
// Writes MtpVerifyDeviceOutput[B] with zero host sync.
void launch_mtp_verify_stochastic_bf16(
    const __nv_bfloat16* logits,
    const int32_t* draft_tokens,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* u_accept,
    const double* u_sample,
    MtpVerifyDeviceOutput* out_results,
    int batch_size,
    int draft_len,
    int vocab_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    int batch_stride = 0,
    bool allow_radix_fallback = true);

// Exact lossless batched sampler operating directly on pre-sorted descending Top-K
// (float topk_vals[batch_size, k_max], int32 topk_ids[batch_size, k_max]) emitted by
// launch_lm_head_topk_bf16_batched (ZERO [M, vocab_size] logits DRAM traffic).
// Every active row must satisfy temperature <= 0 (greedy) or 1 <= top_k <= k_max <= 64.
// Bit-for-bit identical to launch_sample_bf16_batched / sample_bf16_cpu.
void launch_sample_from_topk_f32_batched(
    const float* topk_vals,
    const int32_t* topk_ids,
    int32_t* out_token_ids,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* uniform_us,
    int batch_size,
    int k_max,
    int vocab_size,
    cudaStream_t stream);

// Exact lossless delta-drafter MTP rejection sampling operating directly on step-major
// pre-sorted descending Top-K pairs:
//   topk_vals[(t * stride + b) * k_max + i], topk_ids[(t * stride + b) * k_max + i]
// for t in [0..draft_len], b in [0..batch_size-1], i in [0..k_max-1].
// If draft_tok is absent from exact top-K then p(draft_tok) == 0.0 -> exact rejection,
// 100% mathematically identical to full-vocab launch_mtp_verify_stochastic_bf16.
// Zero workspace, zero host sync, CUDA-Graph safe.
void launch_mtp_verify_stochastic_from_topk_f32(
    const float* topk_vals,
    const int32_t* topk_ids,
    const int32_t* draft_tokens,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* u_accept,
    const double* u_sample,
    MtpVerifyDeviceOutput* out_results,
    int batch_size,
    int draft_len,
    int k_max,
    int vocab_size,
    cudaStream_t stream,
    int batch_stride = 0);

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
