#pragma once

#include "engine/models/qwen4/engine_internal.cuh"

#if defined(__CUDACC__)

namespace q4::engine {
namespace {

// 每个线程束处理一行已排序的 BF16 输出词表头 top-k 结果，与普通逐词生成采样器（sampler.cu）
// 的温度下限、FP32 缩放及 FP64 核采样（top-p）截断逻辑保持一致。<=32 和 <=64 的扫描分别让
// 每个线程处理 1 个或 2 个相邻元素。
// Keep the verifier's logit order for its bonus and residual draws.
__device__ __forceinline__ void dflash_target_topk_row(
    const float* vals, const int32_t* ids, int k, float temp, float top_p,
    double* probs, int32_t* tokens, int32_t& count) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (k <= 1 || !(temp > 0.0f)) {
        if (lane == 0) {
            const int32_t id = eng_ld_ca_s32(ids);
            tokens[0] = !isnan(vals[0]) && id >= 0 && id < static_cast<int>(kVocab) ? id : 0;
            probs[0] = 1.0;
            count = 1;
        }
        return;
    }

    constexpr unsigned mask = 0xffffffffu;
    const bool wide = k > 32;
    const int i = wide ? 2 * lane : lane;
    const int j = wide ? i + 1 : 64;
    const int32_t id0 = i < k ? eng_ld_ca_s32(ids + i) : -1;
    const int32_t id1 = j < k ? eng_ld_ca_s32(ids + j) : -1;
    const float v0 = i < k ? vals[i] : -INFINITY;
    const float v1 = j < k ? vals[j] : -INFINITY;
    const float mx = __shfl_sync(mask, v0, 0);
    temp = fmaxf(temp, 0.01f);
    const float scaled_max = mx / temp;
    auto weight = [&](int32_t id, float v) -> double {
        if (id < 0 || id >= static_cast<int>(kVocab) || isnan(v) || v == -INFINITY) return 0.0;
        if (mx == INFINITY) return v == INFINITY ? 1.0 : 0.0;
        if (isfinite(scaled_max)) {
            return exp(static_cast<double>(v / temp) - static_cast<double>(scaled_max));
        }
        return exp((static_cast<double>(v) - static_cast<double>(mx)) *
                   (1.0 / static_cast<double>(temp)));
    };
    const double a = weight(id0, v0);
    const double b = weight(id1, v1);
    const double pair = a + b;
    double prefix = pair;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double up = __shfl_up_sync(mask, prefix, off);
        if (lane >= off) prefix += up;
    }
    const double total = __shfl_sync(mask, prefix, 31);
    if (!(total > 0.0) || !isfinite(total)) {
        if (lane == 0) {
            tokens[0] = 0;
            probs[0] = 1.0;
            count = 1;
        }
        return;
    }

    const unsigned valid = __ballot_sync(mask, pair > 0.0);
    const int last = 31 - __clz(valid);
    int keep = __shfl_sync(mask, b > 0.0 ? j + 1 : i + 1, last);
    if (top_p < 1.0f) {
        const double cutoff = static_cast<double>(top_p) * total;
        const double first = wide ? (prefix - pair) + a : prefix;
        const bool hit = i < keep && first >= cutoff;
        const unsigned hits = __ballot_sync(mask, hit || (j < keep && prefix >= cutoff));
        if (hits) keep = __shfl_sync(mask, hit ? i + 1 : j + 1, __ffs(hits) - 1);
    }
    // Re-sum only retained weights. In particular, avoid subtractive
    // cancellation at an even-index cutoff in the two-entry scan.
    double kept = (i < keep ? a : 0.0) + (j < keep ? b : 0.0);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        kept += __shfl_xor_sync(mask, kept, off);
    }
    if (i < keep) {
        tokens[i] = id0;
        probs[i] = a / kept;
    }
    if (j < keep) {
        tokens[j] = id1;
        probs[j] = b / kept;
    }
    if (lane == 0) count = keep;
}

// Exact lossless stochastic DFlash2 Block Verification (arXiv:2403.10444 Alg. 2) from fused
// target BF16 LM-head Top-K (k_max <= 64) against DFlash2's sparse 16-candidate draft
// distribution (cand_ids, draft_probs). Matches @spec #52 bit-for-bit (FP64 clamped prefix
// ratios r[s], sparse O(active_k<=64) residual mass, backward scan, last_nz & Z<=0 guards).
// Grid: (batch_size), Block: (draft_len + 1) * 32 (up to 8 warps = 256 threads in parallel!).
template <bool kDirectSlots>
__global__ __launch_bounds__(256, 4) void dflash_verify_stochastic_from_topk_kernel(
    const float* __restrict__ topk_vals,       // step-major [steps, batch_stride, k_max]
    const int32_t* __restrict__ topk_ids,      // step-major [steps, batch_stride, k_max]
    const int32_t* __restrict__ draft_tokens,  // [B, draft_len]
    const int32_t* __restrict__ cand_ids,      // compact or persistent (null => one-hot)
    const float* __restrict__ draft_probs,     // compact or persistent (null => one-hot)
    const int32_t* __restrict__ state_indices, // direct mode reads [max_slots, 7, 16]
    int max_slots,
    const float* __restrict__ temperatures,    // [B]
    const int32_t* __restrict__ top_ks,        // [B]
    const float* __restrict__ top_ps,          // [B]
    const double* __restrict__ u_accept,       // [B, draft_len]
    const double* __restrict__ u_sample,       // [B, draft_len + 1]
    int batch_size,
    int draft_len,
    int k_max,
    int batch_stride,
    const int32_t* __restrict__ start_pos_dev,
    DFlash2VerifyDeviceOutput* __restrict__ out_results,
    int32_t* __restrict__ out_commit_count_dev,
    int32_t* __restrict__ out_accepted_dev,
    int32_t* __restrict__ out_next_anchor_dev,
    int32_t* __restrict__ out_next_prefix_len_dev) {
    __shared__ int32_t s_active_k[kEngineDFlash2MaxBlockSize];
    __shared__ double s_r[kEngineDFlash2MaxBlockSize];
    __shared__ double s_p[kEngineDFlash2MaxBlockSize][64];
    __shared__ int32_t s_id[kEngineDFlash2MaxBlockSize][64];

    __shared__ float s_q[kEngineDFlash2MaxDraftLen][64];
    __shared__ double s_draft_p[kEngineDFlash2MaxDraftLen];
    __shared__ float s_draft_q[kEngineDFlash2MaxDraftLen];

    const int b = static_cast<int>(blockIdx.x);
    const int step = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (b >= batch_size || step > draft_len) return;

    const float temp = temperatures[b];
    const int req_k = top_ks[b];
    const float top_p = top_ps[b];
    const int eff_k = (temp <= 0.0f)
                          ? 1
                          : ((req_k > 0 && req_k < k_max) ? req_k : k_max);

    const size_t row_off =
        (static_cast<size_t>(step) * static_cast<size_t>(batch_stride) + static_cast<size_t>(b)) *
        static_cast<size_t>(k_max);

    // Resolve sparse draft probabilities in the warp that owns this target
    // row. Leave all FP64 ratio, residual and sampling arithmetic in lane 0.
    constexpr unsigned mask = 0xffffffffu;
    constexpr int n = kEngineDFlash2SelectorTopK;
    static_assert(n == 16);
    const size_t row = static_cast<size_t>(b) * draft_len + step;
    const int dtok = step < draft_len ? eng_ld_ca_s32(draft_tokens + row) : -1;
    int cid = dtok;
    float q = 1.0f;
    if (step < draft_len && cand_ids && draft_probs && lane < n) {
        // Draft tokens stay compact. A persisted distribution always has
        // seven rows per slot. Match the gather's zero-filled padding lanes.
        size_t dist_row = row;
        bool valid = true;
        if constexpr (kDirectSlots) {
            const int slot = eng_ld_ca_s32(state_indices + b);
            valid = slot >= 0 && slot < max_slots;
            if (valid) dist_row = static_cast<size_t>(slot) * kEngineDFlash2MaxDraftLen + step;
        }
        cid = valid ? eng_ld_ca_s32(cand_ids + dist_row * n + lane) : 0;
        const float v = valid ? draft_probs[dist_row * n + lane] : 0.0f;
        q = (isfinite(v) && v > 0.0f && v <= 1.0f) ? v : 0.0f;
    }

    dflash_target_topk_row(topk_vals + row_off, topk_ids + row_off, eff_k, temp, top_p,
                          s_p[step], s_id[step], s_active_k[step]);
    if (step < draft_len) {
        // Null distributions use a one-hot draft. For duplicate candidate
        // IDs the first occurrence wins, even when its probability is zero.
        const unsigned hits = __ballot_sync(mask, lane < n && cid == dtok);
        const float dq = __shfl_sync(mask, q, max(0, __ffs(hits) - 1));
        __syncwarp(mask);  // s_active_k and s_id may be written by other lanes.
        const int count = s_active_k[step];
        int first = 64;
        for (int base = 0; base < count; base += 32) {
            const int i = base + lane;
            const int tok = i < count ? s_id[step][i] : -1;
            const unsigned target = __ballot_sync(mask, i < count && tok == dtok);
            if (target && first == 64) first = base + __ffs(target) - 1;
            int match = -1;
            #pragma unroll
            for (int c = n - 1; c >= 0; --c) {
                if (__shfl_sync(mask, cid, c) == tok) match = c;
            }
            const float qi = __shfl_sync(mask, q, max(0, match));
            if (i < count) s_q[step][i] = match >= 0 ? qi : 0.0f;
        }
        if (lane == 0) {
            s_draft_p[step] = first < count ? s_p[step][first] : 0.0;
            s_draft_q[step] = hits ? dq : 0.0f;
        }
    }
    __syncthreads();

    // Thread (step==0, lane==0) executes exact FP64 Block Verification (arXiv:2403.10444 Alg. 2).
    if (step == 0 && lane == 0) {
        const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * static_cast<size_t>(draft_len);
        auto clamp_u01 = [](double u) -> double {
            if (isnan(u) || u < 0.0) return 0.0;
            if (u >= 1.0) return 0.9999999999999999;
            return u;
        };
        auto residual_mass_sparse = [&](int row, double scale) -> double {
            double R = 0.0;
            const int ak = s_active_k[row];
            for (int i = 0; i < ak; ++i) {
                const double diff = scale * static_cast<double>(s_p[row][i]) - static_cast<double>(s_q[row][i]);
                if (diff > 0.0) R += diff;
            }
            return R;
        };

        // Step A: Forward clamped prefix ratio s_r[0..draft_len] (clamped to 1.0 at EVERY step).
        s_r[0] = 1.0;
        for (int s = 1; s <= draft_len; ++s) {
            const double ps = s_draft_p[s - 1];
            const double qs = static_cast<double>(s_draft_q[s - 1]);
            s_r[s] = (qs > 0.0) ? fmin(s_r[s - 1] * (ps / qs), 1.0) : 0.0;
        }

        // Step B & C: Backward scan s = draft_len down to 1 for longest accepted prefix k.
        int k = 0;
        double residual_scale = 1.0;
        double cached_R = -1.0;
        for (int s = draft_len; s >= 1; --s) {
            const double rs = s_r[s];
            const double coin = clamp_u01(
                u_accept[static_cast<size_t>(b) * static_cast<size_t>(draft_len) +
                         static_cast<size_t>(s - 1)]);
            if (rs <= 0.0 || coin >= rs) continue;

            if (s == draft_len) {
                k = draft_len;
                residual_scale = rs;
                break;
            }
            if (rs >= 1.0) {
                k = s;
                residual_scale = 1.0;
                cached_R = -1.0;
                break;
            }
            const double R = residual_mass_sparse(s, rs);
            const double accept_prob = (R > 0.0) ? (R / (R + 1.0 - rs)) : 0.0;
            if (coin < accept_prob) {
                k = s;
                residual_scale = rs;
                cached_R = R;
                break;
            }
        }

        // Step D: Sample bonus / correction token at row k.
        const double u_fin = clamp_u01(
            u_sample[static_cast<size_t>(b) * static_cast<size_t>(draft_len + 1) +
                     static_cast<size_t>(k)]);
        const int ak = s_active_k[k];
        int32_t emitted = s_id[k][0];
        auto sample_pure_p = [&]() -> int32_t {
            int32_t last_nz = s_id[k][0];
            double cdf = 0.0;
            for (int i = 0; i < ak; ++i) {
                const double pi = static_cast<double>(s_p[k][i]);
                if (pi > 0.0) {
                    last_nz = s_id[k][i];
                    cdf += pi;
                    if (cdf > u_fin) return last_nz;
                }
            }
            return last_nz;
        };

        if (k == draft_len || temp <= 0.0f || eff_k <= 1) {
            emitted = sample_pure_p();
        } else {
            const double Z = (cached_R >= 0.0) ? cached_R : residual_mass_sparse(k, residual_scale);
            if (Z > 0.0) {
                const double thresh = u_fin * Z;
                int32_t last_nz = s_id[k][0];
                double cdf = 0.0;
                bool picked = false;
                for (int i = 0; i < ak; ++i) {
                    const double wi =
                        fmax(residual_scale * static_cast<double>(s_p[k][i]) - static_cast<double>(s_q[k][i]), 0.0);
                    if (wi > 0.0) {
                        last_nz = s_id[k][i];
                        cdf += wi;
                        if (cdf > thresh) {
                            emitted = last_nz;
                            picked = true;
                            break;
                        }
                    }
                }
                if (!picked) emitted = last_nz;
            } else {
                emitted = sample_pure_p();
            }
        }

        DFlash2VerifyDeviceOutput* dst = &out_results[b];
        dst->drafted = draft_len;
        dst->accepted = k;
        dst->rejected = draft_len - k;
        dst->needs_rollback = (k < draft_len) ? 1 : 0;
        dst->emitted_token = emitted;
        #pragma unroll
        for (int i = 0; i < static_cast<int>(kEngineDFlash2MaxBlockSize); ++i) {
            if (i < k) {
                dst->committed_tokens[i] = eng_ld_ca_s32(d_row + i);
            } else if (i == k) {
                dst->committed_tokens[i] = emitted;
            } else {
                dst->committed_tokens[i] = 0;
            }
        }
        if (out_commit_count_dev != nullptr) out_commit_count_dev[b] = k + 1;
        if (out_accepted_dev != nullptr) out_accepted_dev[b] = k;
        if (out_next_anchor_dev != nullptr) out_next_anchor_dev[b] = emitted;
        if (out_next_prefix_len_dev != nullptr && start_pos_dev != nullptr) {
            out_next_prefix_len_dev[b] = eng_ld_ca_s32(start_pos_dev + b) + k + 1;
        }
    }
}

} // namespace
} // namespace q4::engine

#endif // defined(__CUDACC__)
