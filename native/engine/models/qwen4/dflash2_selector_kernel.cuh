#pragma once

#include "engine/models/qwen4/dflash2.hpp"

#if defined(__CUDACC__)

namespace q4::engine {
namespace {

// One 256-thread CTA per sequence. Walk the draft in order, using 16
// threads per candidate for scores and half a warp for the distribution.
template <bool kGreedy>
__global__ __launch_bounds__(256) void dflash2_candidate_selector_kernel(
    const __nv_bfloat16* __restrict__ hp,            // [B, gamma, 256]
    const int32_t* __restrict__ cand_ids,            // [B, gamma, 16]
    const float* __restrict__ unary_vals,            // [B, gamma, 16]
    const __nv_bfloat16* __restrict__ pred_codebook, // [248320, 256]
    const __nv_bfloat16* __restrict__ succ_codebook, // [248320, 256]
    const int32_t* __restrict__ anchor_token_ids,    // [B]
    const float* __restrict__ temperatures,          // nullable [B]
    const float* __restrict__ top_ps,                // nullable [B]
    const double* __restrict__ selector_uniforms,    // nullable [B, gamma]
    int32_t* __restrict__ out_draft_tokens,          // [B, gamma]
    float* __restrict__ out_draft_probs,             // nullable [B, gamma, 16]
    float* __restrict__ out_expected_accept,         // nullable [B]
    int batch_size,
    int gamma) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    cudaGridDependencySynchronize();

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int cand = tid >> 4;                      // 0..15
    const int lane16 = tid & 15;                    // 0..15 (16 of 256 rank dims)

    __shared__ float s_ctx[256];
    __shared__ float s_scores[16];
    __shared__ double s_probs[16];
    __shared__ int32_t s_prev_tok;

    if (tid == 0) {
        s_prev_tok = anchor_token_ids[b];
    }

    // Parallel GDDR7 -> L2 prefetch of ALL gamma * 16 random succ_codebook rows (56 KiB total)
    // before step 0 runs, hiding cold codebook misses across all 7 sequential selector steps!
    if ((lane16 & 3) == 0) {
        #pragma unroll 1
        for (int pe = 0; pe < gamma; ++pe) {
            const size_t cb = (static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                               static_cast<size_t>(pe)) * kDFlash2SelectorTopK;
            const int32_t pcid = cand_ids[cb + static_cast<size_t>(cand)];
            const void* addr = succ_codebook + static_cast<size_t>(pcid) * kDFlash2SelectorRank +
                               static_cast<size_t>(lane16) * 16u;
            asm volatile("prefetch.global.L2 [%0];\n" :: "l"(addr));
        }
    }
    __syncthreads();

    const float temp = (temperatures != nullptr) ? temperatures[b] : 0.0f;
    const float top_p = (top_ps != nullptr) ? top_ps[b] : 1.0f;
    const bool use_greedy = kGreedy || !(temp > 0.0f);
    double running_prod = 1.0;
    double exp_acc = 0.0;

    #pragma unroll 1
    for (int e = 0; e < gamma; ++e) {
        const int32_t prev_tok = s_prev_tok;
        const size_t hp_base = (static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                                static_cast<size_t>(e)) * kDFlash2SelectorRank;
        const size_t cand_base = (static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                                  static_cast<size_t>(e)) * kDFlash2SelectorTopK;
        const int32_t cid = cand_ids[cand_base + static_cast<size_t>(cand)];
        const __nv_bfloat16* succ_row =
            succ_codebook + static_cast<size_t>(cid) * kDFlash2SelectorRank +
            static_cast<size_t>(lane16) * 16u;

        // Overlap succ_codebook[cid] loads IN PARALLEL with pred_codebook[prev_tok] before barrier!
        const uint4 s0_u4 = reinterpret_cast<const uint4*>(succ_row)[0];
        const uint4 s1_u4 = reinterpret_cast<const uint4*>(succ_row)[1];

        // Exact match to PyTorch: (pred_cb[prev_tok] * hp[e]) rounded to BF16, then FP32.
        const float p_val = __bfloat162float(
            pred_codebook[static_cast<size_t>(prev_tok) * kDFlash2SelectorRank + static_cast<size_t>(tid)]);
        const float h_val = __bfloat162float(hp[hp_base + static_cast<size_t>(tid)]);
        s_ctx[tid] = __bfloat162float(__float2bfloat16_rn(p_val * h_val));
        __syncthreads();

        const __nv_bfloat16* s0b = reinterpret_cast<const __nv_bfloat16*>(&s0_u4);
        const __nv_bfloat16* s1b = reinterpret_cast<const __nv_bfloat16*>(&s1_u4);

        const int r0 = lane16 * 16;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(s_ctx[r0 + i], __bfloat162float(s0b[i]), dot);
            dot = fmaf(s_ctx[r0 + 8 + i], __bfloat162float(s1b[i]), dot);
        }

        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane16 == 0) {
            const float trans_bf16 = __bfloat162float(__float2bfloat16_rn(dot));
            s_scores[cand] = unary_vals[cand_base + static_cast<size_t>(cand)] + trans_bf16;
        }
        __syncthreads();

        if (use_greedy) {
            // Parallel 16-lane warp-0 argmax + optional expected_accept (4 shfls vs 16-step serial loop!).
            if (tid < 16) {
                const float my_sc = s_scores[tid];
                float best = my_sc;
                int chosen = tid;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    const float osc = __shfl_xor_sync(0xFFFFu, best, off);
                    const int oc = __shfl_xor_sync(0xFFFFu, chosen, off);
                    if (osc > best || (osc == best && oc < chosen)) {
                        best = osc;
                        chosen = oc;
                    }
                }
                if (out_draft_probs != nullptr) {
                    out_draft_probs[cand_base + static_cast<size_t>(tid)] =
                        (tid == chosen) ? 1.0f : 0.0f;
                }
                double sum_e = 0.0;
                if (out_expected_accept != nullptr) {
                    sum_e = exp(static_cast<double>(my_sc) - static_cast<double>(best));
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        sum_e += __shfl_xor_sync(0xFFFFu, sum_e, off);
                    }
                }
                if (tid == 0) {
                    if (out_expected_accept != nullptr) {
                        const double step_conf = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
                        running_prod *= step_conf;
                        exp_acc += running_prod;
                    }
                    const int32_t next_tok = cand_ids[cand_base + static_cast<size_t>(chosen)];
                    out_draft_tokens[static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                                     static_cast<size_t>(e)] = next_tok;
                    s_prev_tok = next_tok;
                }
            }
        } else if (tid < 16) {
            // One lane per candidate. Keep the FP64 normalization sum in
            // original candidate order, including underflowed entries.
            constexpr unsigned mask = 0xffffu;
            const double inv_t = 1.0 / static_cast<double>(fmaxf(temp, 1.0e-5f));
            double max_sc = static_cast<double>(s_scores[tid]);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                max_sc = fmax(max_sc, __shfl_xor_sync(mask, max_sc, off));
            }
            const double weight = exp((static_cast<double>(s_scores[tid]) - max_sc) * inv_t);
            s_probs[tid] = weight;
            __syncwarp(mask);
            double sum_p = 0.0;
            #pragma unroll
            for (int c = 0; c < 16; ++c) sum_p += s_probs[c];
            const double inv_sum = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
            double p = weight * inv_sum;
            if (top_p > 0.0f && top_p < 1.0f) {
                // Rank the normalized values, breaking ties by candidate index.
                // A nonfinite sum follows the original insertion order.
                __syncwarp(mask);
                s_probs[tid] = p;
                __syncwarp(mask);
                int rank = tid;
                if (sum_p > 0.0) {
                    rank = 0;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        const double other = s_probs[c];
                        rank += other > p || (other == p && c < tid);
                    }
                }
                __syncwarp(mask);
                s_probs[rank] = p;
                __syncwarp(mask);

                // Each lane represents one possible cutoff in sorted order.
                // Retain the first candidate, then the ones starting below top_p.
                double prefix = 0.0;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    if (r <= tid) prefix += s_probs[r];
                }
                const double before = __shfl_up_sync(mask, prefix, 1, 16);
                const int count = __popc(__ballot_sync(mask, tid == 0 || before < top_p));
                const double kept = __shfl_sync(mask, prefix, count - 1, 16);
                if (rank >= count) p = 0.0;
                else if (kept > 0.0) p *= 1.0 / kept;
            }

            // Match dflash2_align_draft_cdf at each 24-bit interval boundary.
            // Sum prefixes in original candidate order to preserve FP64 rounding.
            const unsigned valid = __ballot_sync(mask, p > 0.0);
            const int last = valid ? 31 - __clz(valid) : 0;
            __syncwarp(mask);
            s_probs[tid] = p > 0.0 ? p : 0.0;
            __syncwarp(mask);
            double cdf = 0.0;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                if (c <= tid) cdf += s_probs[c];
            }
            constexpr int scale = 1 << 24;
            const double scaled = cdf < 1.0 ? cdf * scale : scale;
            const int base = static_cast<int>(scaled);
            const int end = tid >= last ? scale : base + (scaled - base >= 0.5);
            const int left = __shfl_up_sync(mask, end, 1, 16);
            const int mass = end - (tid == 0 ? 0 : left);
            if (out_draft_probs != nullptr) {
                out_draft_probs[cand_base + static_cast<size_t>(tid)] = mass * 0x1p-24f;
            }
            const size_t step = static_cast<size_t>(b) * gamma + e;
            double u = selector_uniforms ? selector_uniforms[step] : 0.0;
            if (isnan(u) || u < 0.0) u = 0.0;
            if (u >= 1.0) u = 0.99999999999999989;
            const int chosen = __ffs(__ballot_sync(mask, end * 0x1p-24 > u)) - 1;
            const int selected_mass = __shfl_sync(mask, mass, chosen, 16);
            if (tid == 0) {
                if (out_expected_accept != nullptr) {
                    running_prod *= selected_mass * 0x1p-24;
                    exp_acc += running_prod;
                }
                const int32_t next_tok = cand_ids[cand_base + static_cast<size_t>(chosen)];
                out_draft_tokens[step] = next_tok;
                s_prev_tok = next_tok;
            }
        }
        __syncthreads();
    }

    if (tid == 0 && out_expected_accept != nullptr) {
        out_expected_accept[b] = static_cast<float>(exp_acc);
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

} // namespace
} // namespace q4::engine

#endif // defined(__CUDACC__)
