#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#if !defined(Q4_GDN_CPU_ONLY)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// ============================================================================
// Qwen4-35B-A3B-FP8 Gated DeltaNet (GDN) architecture constants
// Matches q4engine/sm120/gdn.py and q4engine/reference/gdn.py exactly.
// ============================================================================
inline constexpr int kGdnTotalLayers = 40;
inline constexpr int kGdnNumLayers = 30;
inline constexpr int kGdnNumQHeads = 16;
inline constexpr int kGdnNumKHeads = 16;
inline constexpr int kGdnNumVHeads = 32;
inline constexpr int kGdnGroupRatio = kGdnNumVHeads / kGdnNumQHeads; // 2
inline constexpr int kGdnHeadDim = 128;
inline constexpr int kGdnQDim = kGdnNumQHeads * kGdnHeadDim;         // 2048
inline constexpr int kGdnKDim = kGdnNumKHeads * kGdnHeadDim;         // 2048
inline constexpr int kGdnVDim = kGdnNumVHeads * kGdnHeadDim;         // 4096
inline constexpr int kGdnConvDim = kGdnQDim + kGdnKDim + kGdnVDim;   // 8192
inline constexpr int kGdnQkvzDim = kGdnConvDim + kGdnVDim;           // 12288
inline constexpr int kGdnBaDim = kGdnNumVHeads * 2;                  // 64
inline constexpr int kGdnConvKernel = 4;
inline constexpr int kGdnConvHist = kGdnConvKernel - 1;              // 3
inline constexpr int kGdnChunkSize = 64;
inline constexpr float kGdnScale = 0.08838834764831845f;             // 128^-0.5
inline constexpr float kGdnNormEps = 1e-6f;
inline constexpr float kGdnL2Eps = 1e-6f;
inline constexpr float kGdnLog2Eps = 1e-10f;
inline constexpr float kGdnSoftplusThreshold = 20.0f;

// State footprint per slot (single GDN layer)
inline constexpr std::size_t kGdnRecurrentStateElems =
    std::size_t(kGdnNumVHeads) * kGdnHeadDim * kGdnHeadDim;          // 524,288 floats
inline constexpr std::size_t kGdnRecurrentStateBytes =
    kGdnRecurrentStateElems * sizeof(float);                         // 2 MiB (FP32)
inline constexpr std::size_t kGdnConvStateElems =
    std::size_t(kGdnConvDim) * kGdnConvHist;                         // 24,576 bf16
inline constexpr std::size_t kGdnConvStateBytes =
    kGdnConvStateElems * sizeof(std::uint16_t);                      // 48 KiB (BF16)
inline constexpr std::size_t kGdnAllLayersRecurrentStateBytes =
    std::size_t(kGdnNumLayers) * kGdnRecurrentStateBytes;            // 60 MiB

// Returns true for the 30 GDN layers (every layer where layer % 4 != 3).
constexpr bool is_gdn_layer(int layer) noexcept {
    return layer >= 0 && layer < kGdnTotalLayers && (layer % 4) != 3;
}

// ============================================================================
// Pure C++20 host math / reference helpers (namespace q4::engine::gdn_ref)
// Exact IEEE RNE BF16 rounding and reference semantics matching
// q4engine/reference/gdn.py and q4engine/reference/__init__.py.
// ============================================================================
namespace gdn_ref {

inline std::uint16_t fp32_to_bf16_bits(float x) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    // Round-to-nearest, ties-to-even, preserving sign of zero.
    const std::uint32_t lsb = (u >> 16) & 1u;
    return static_cast<std::uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float bf16_bits_to_fp32(std::uint16_t b) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

inline float bf16_round(float x) noexcept {
    return bf16_bits_to_fp32(fp32_to_bf16_bits(x));
}

inline float sigmoid(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float softplus_threshold20(float x) noexcept {
    // Matches q4engine/reference/gdn.py: log(1+exp(x)) for x <= 20, else x.
    return (x <= kGdnSoftplusThreshold) ? std::log1p(std::exp(x)) : x;
}

inline void compute_g_beta(
    float a,
    float b,
    float a_log,
    float dt_bias,
    float& g_out,
    float& beta_out) noexcept {
    const float sp = softplus_threshold20(a + dt_bias);
    g_out = std::exp(-std::exp(a_log) * sp);
    beta_out = sigmoid(b);
}

// Single-token causal depthwise conv1d k=4 + SiLU + [8192, 3] state shift.
// When prefill == false (decode): matches Triton causal_conv1d_update rounding
// (BF16 products summed in FP32, BF16 post-SiLU output; un-normalized).
// When prefill == true: FP32 accumulation + SiLU, Q/K L2-norm + BF16 store,
// V BF16 store.
inline void conv1d_step(
    const float* qkv,          // [8192] FP32 (exact BF16 values)
    float* conv_state,         // [8192, 3] FP32 (in/out; exact BF16 values)
    const float* conv_weight,  // [8192, 4] FP32 (exact BF16 values)
    float* out_qkv,            // [8192] FP32 (BF16-rounded on exit)
    bool prefill) {
    for (int c = 0; c < kGdnConvDim; ++c) {
        const float h0 = conv_state[c * 3 + 0];
        const float h1 = conv_state[c * 3 + 1];
        const float h2 = conv_state[c * 3 + 2];
        const float x = qkv[c];
        const float w0 = conv_weight[c * 4 + 0];
        const float w1 = conv_weight[c * 4 + 1];
        const float w2 = conv_weight[c * 4 + 2];
        const float w3 = conv_weight[c * 4 + 3];
        float acc = 0.0f;
        if (prefill) {
            acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
            out_qkv[c] = silu(acc);
        } else {
            acc = bf16_round(h0 * w0) + bf16_round(h1 * w1) +
                  bf16_round(h2 * w2) + bf16_round(x * w3);
            out_qkv[c] = bf16_round(silu(acc));
        }
        conv_state[c * 3 + 0] = h1;
        conv_state[c * 3 + 1] = h2;
        conv_state[c * 3 + 2] = x;
    }
    if (prefill) {
        // L2-normalize Q (16 heads) and K (16 heads), then round Q/K/V to BF16.
        for (int h = 0; h < kGdnNumQHeads + kGdnNumKHeads; ++h) {
            float* ptr = out_qkv + h * kGdnHeadDim;
            float sq = 0.0f;
            for (int d = 0; d < kGdnHeadDim; ++d) {
                sq += ptr[d] * ptr[d];
            }
            const float inv = 1.0f / std::sqrt(sq + kGdnL2Eps);
            for (int d = 0; d < kGdnHeadDim; ++d) {
                ptr[d] = bf16_round(ptr[d] * inv);
            }
        }
        for (int c = kGdnQDim + kGdnKDim; c < kGdnConvDim; ++c) {
            out_qkv[c] = bf16_round(out_qkv[c]);
        }
    }
}

// Prefill conv1d + Q/K L2-norm + exp-gate g + beta sigmoid + final conv state.
inline void conv1d_prefill_seq(
    const float* qkv,          // [seq_len, 8192]
    const float* ba,           // [seq_len, 64] ([b(32), a(32)])
    const float* conv_weight,  // [8192, 4]
    const float* a_log,        // [32]
    const float* dt_bias,      // [32]
    float* conv_state,         // [8192, 3] (in/out)
    int seq_len,
    bool has_initial_state,
    float* out_q,              // [seq_len, 16, 128]
    float* out_k,              // [seq_len, 16, 128]
    float* out_v,              // [seq_len, 32, 128]
    float* out_g,              // [seq_len, 32]
    float* out_beta) {         // [seq_len, 32]
    if (seq_len <= 0) return;
    if (!has_initial_state) {
        std::fill_n(conv_state, kGdnConvStateElems, 0.0f);
    }
    std::vector<float> tmp(kGdnConvDim);
    for (int t = 0; t < seq_len; ++t) {
        conv1d_step(
            qkv + std::size_t(t) * kGdnConvDim,
            conv_state,
            conv_weight,
            tmp.data(),
            /*prefill=*/true);
        std::copy_n(tmp.data(), kGdnQDim, out_q + std::size_t(t) * kGdnQDim);
        std::copy_n(tmp.data() + kGdnQDim, kGdnKDim, out_k + std::size_t(t) * kGdnKDim);
        std::copy_n(
            tmp.data() + kGdnQDim + kGdnKDim,
            kGdnVDim,
            out_v + std::size_t(t) * kGdnVDim);
        for (int h = 0; h < kGdnNumVHeads; ++h) {
            const float b = ba[std::size_t(t) * kGdnBaDim + h];
            const float a = ba[std::size_t(t) * kGdnBaDim + kGdnNumVHeads + h];
            compute_g_beta(
                a, b, a_log[h], dt_bias[h],
                out_g[std::size_t(t) * kGdnNumVHeads + h],
                out_beta[std::size_t(t) * kGdnNumVHeads + h]);
        }
    }
}

// Single-step FP32 recurrent delta rule matching q4engine/reference/gdn.py.
// Layout: state [32, 128, 128] in [h, v, k].
inline void recurrent_decode_step(
    const float* mixed_qkv,    // [8192]
    const float* ba,           // [64] ([b(32), a(32)])
    const float* a_log,        // [32]
    const float* dt_bias,      // [32]
    float* state,              // [32, 128, 128] FP32 (in/out)
    float* out_core,           // [32, 128] (BF16-rounded)
    float scale = kGdnScale,
    bool use_qk_l2norm = true) {
    std::array<float, kGdnHeadDim> q{};
    std::array<float, kGdnHeadDim> k{};
    for (int h_v = 0; h_v < kGdnNumVHeads; ++h_v) {
        const int h_qk = h_v / kGdnGroupRatio;
        const float* q_src = mixed_qkv + h_qk * kGdnHeadDim;
        const float* k_src = mixed_qkv + kGdnQDim + h_qk * kGdnHeadDim;
        const float* v_src = mixed_qkv + kGdnQDim + kGdnKDim + h_v * kGdnHeadDim;

        float q_sq = 0.0f, k_sq = 0.0f;
        for (int d = 0; d < kGdnHeadDim; ++d) {
            q[d] = q_src[d];
            k[d] = k_src[d];
            q_sq += q[d] * q[d];
            k_sq += k[d] * k[d];
        }
        const float q_inv = use_qk_l2norm ? (1.0f / std::sqrt(q_sq + kGdnL2Eps)) : 1.0f;
        const float k_inv = use_qk_l2norm ? (1.0f / std::sqrt(k_sq + kGdnL2Eps)) : 1.0f;
        for (int d = 0; d < kGdnHeadDim; ++d) {
            q[d] = q[d] * q_inv * scale;
            k[d] = k[d] * k_inv;
        }

        float decay = 0.0f, beta = 0.0f;
        compute_g_beta(
            ba[kGdnNumVHeads + h_v], ba[h_v],
            a_log[h_v], dt_bias[h_v], decay, beta);

        float* h_mat = state + std::size_t(h_v) * kGdnHeadDim * kGdnHeadDim;
        float* o_row = out_core + std::size_t(h_v) * kGdnHeadDim;
        for (int v = 0; v < kGdnHeadDim; ++v) {
            float* row = h_mat + std::size_t(v) * kGdnHeadDim;
            float kv_mem = 0.0f;
            for (int d = 0; d < kGdnHeadDim; ++d) {
                row[d] *= decay;
                kv_mem += row[d] * k[d];
            }
            const float delta = (v_src[v] - kv_mem) * beta;
            float out_v = 0.0f;
            for (int d = 0; d < kGdnHeadDim; ++d) {
                row[d] += delta * k[d];
                out_v += row[d] * q[d];
            }
            o_row[v] = bf16_round(out_v);
        }
    }
}

// Snapshot strategy for fused multi-step speculative GDN verify.
// - kAllStepsInPlace (0): in-place active slot, writes H_0..H_{steps-2} to snap+t.
// - kStride2InPlace  (1): in-place active slot, writes even H_0,H_2,H_4,H_6 to snap+t.
// - kZeroOutOfPlace  (2): preserves active slot as H_{-1}, writes ONLY final H_{steps-1} to
//                         snap+0 (ZERO intermediate snapshots -> eliminates 240 MiB/step!).
// - kMidpointOutOfPlace (3): preserves active slot as H_{-1}, writes H_{mid} to snap+1
//                            (mid = gdn_verify_midpoint_step(steps), e.g. t=3 for steps=8)
//                            and final H_{steps-1} to snap+0 (saves 180 MiB/step, bounds
//                            rollback recompute to <= 3 steps).
enum class GdnVerifySnapshotMode : int {
    kAllStepsInPlace = 0,
    kStride2InPlace = 1,
    kZeroOutOfPlace = 2,
    kMidpointOutOfPlace = 3,
};

#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr int gdn_verify_midpoint_step(int steps) noexcept {
    return (steps >= 3) ? ((steps - 1) / 2) : -1;
}

// Returns true iff step t in [0, steps - 1] writes an FP32 SSM snapshot.
// When stride2_snapshots == true, writes only even steps t in {0, 2, 4, 6}
// (for t < steps - 1); odd rollbacks advance even snapshot (accepted - 1) by
// 1 exact FP32 step via recurrent_state_step_only / launch_gdn_ssm_rollback_recompute_1step*.
constexpr bool should_snapshot_ssm_step(int t, int steps, bool stride2_snapshots) noexcept {
    return t >= 0 && t < steps - 1 && (!stride2_snapshots || ((t & 1) == 0));
}

// Single-step state-only FP32 recurrent delta rule update (reads src_state, writes dst_state;
// src_state may alias dst_state). Exact state update matching recurrent_decode_step().
inline void recurrent_state_step_only(
    const float* mixed_qkv,    // [8192]
    const float* ba,           // [64] ([b(32), a(32)])
    const float* a_log,        // [32]
    const float* dt_bias,      // [32]
    const float* src_state,    // [32, 128, 128] FP32
    float* dst_state,          // [32, 128, 128] FP32
    bool use_qk_l2norm = true) {
    std::array<float, kGdnHeadDim> k{};
    for (int h_v = 0; h_v < kGdnNumVHeads; ++h_v) {
        const int h_qk = h_v / kGdnGroupRatio;
        const float* k_src = mixed_qkv + kGdnQDim + h_qk * kGdnHeadDim;
        const float* v_src = mixed_qkv + kGdnQDim + kGdnKDim + h_v * kGdnHeadDim;

        float k_sq = 0.0f;
        for (int d = 0; d < kGdnHeadDim; ++d) {
            k[d] = k_src[d];
            k_sq += k[d] * k[d];
        }
        const float k_inv = use_qk_l2norm ? (1.0f / std::sqrt(k_sq + kGdnL2Eps)) : 1.0f;
        for (int d = 0; d < kGdnHeadDim; ++d) {
            k[d] = k[d] * k_inv;
        }

        float decay = 0.0f, beta = 0.0f;
        compute_g_beta(
            ba[kGdnNumVHeads + h_v], ba[h_v],
            a_log[h_v], dt_bias[h_v], decay, beta);

        const float* src_mat = src_state + std::size_t(h_v) * kGdnHeadDim * kGdnHeadDim;
        float* dst_mat = dst_state + std::size_t(h_v) * kGdnHeadDim * kGdnHeadDim;
        for (int v = 0; v < kGdnHeadDim; ++v) {
            const float* src_row = src_mat + std::size_t(v) * kGdnHeadDim;
            float* dst_row = dst_mat + std::size_t(v) * kGdnHeadDim;
            float kv_mem = 0.0f;
            for (int d = 0; d < kGdnHeadDim; ++d) {
                const float decayed = src_row[d] * decay;
                dst_row[d] = decayed;
                kv_mem += decayed * k[d];
            }
            const float delta = (v_src[v] - kv_mem) * beta;
            for (int d = 0; d < kGdnHeadDim; ++d) {
                dst_row[d] += delta * k[d];
            }
        }
    }
}

// Reference model of out-of-place verify + post-verify O(1) slot-map swap + exact
// k-step FP32 rollback recompute (matching gdn_recurrent_verify_multistep_impl and
// gdn_ssm_rollback_recompute_ksteps_impl bit-for-bit).
inline void verify_and_rollback_out_of_place_seq(
    const float* mixed_qkv_steps, // [steps, 8192]
    const float* ba_steps,        // [steps, 64]
    const float* a_log,           // [32]
    const float* dt_bias,         // [32]
    float* state_pool,            // [num_slots, 32, 128, 128] FP32
    std::int32_t* slot_map,       // [num_slots] logical -> physical bijection
    std::int32_t active_logical,
    std::int32_t snap_base_logical, // snap+0 = S_next, snap+1 = S_mid
    int steps,
    int accepted,
    GdnVerifySnapshotMode mode,
    float* out_core_steps,        // [steps, 32, 128] (optional, nullable)
    float scale = kGdnScale,
    bool use_qk_l2norm = true) {
    if (steps <= 0 || active_logical < 0 || snap_base_logical < 0) return;
    const int mid_step =
        (mode == GdnVerifySnapshotMode::kMidpointOutOfPlace) ? gdn_verify_midpoint_step(steps) : -1;
    const std::int32_t phys_act = slot_map[active_logical];
    const std::int32_t phys_next = slot_map[snap_base_logical + 0];
    const std::int32_t phys_mid = (mid_step >= 0) ? slot_map[snap_base_logical + 1] : -1;

    // 1. Out-of-place verify: read H_{-1} from phys_act into local register buffer,
    //    never overwrite phys_act; write optional H_{mid} to phys_mid and H_{steps-1} to phys_next.
    std::vector<float> cur(
        state_pool + std::size_t(phys_act) * kGdnRecurrentStateElems,
        state_pool + std::size_t(phys_act + 1) * kGdnRecurrentStateElems);
    std::vector<float> tmp_core(kGdnVDim);
    for (int t = 0; t < steps; ++t) {
        recurrent_decode_step(
            mixed_qkv_steps + std::size_t(t) * kGdnConvDim,
            ba_steps + std::size_t(t) * kGdnBaDim,
            a_log, dt_bias,
            cur.data(),
            (out_core_steps != nullptr) ? (out_core_steps + std::size_t(t) * kGdnVDim) : tmp_core.data(),
            scale, use_qk_l2norm);
        if (mid_step >= 0 && t == mid_step && phys_mid >= 0) {
            std::copy_n(cur.data(), kGdnRecurrentStateElems,
                        state_pool + std::size_t(phys_mid) * kGdnRecurrentStateElems);
        }
    }
    std::copy_n(cur.data(), kGdnRecurrentStateElems,
                state_pool + std::size_t(phys_next) * kGdnRecurrentStateElems);

    // 2. Post-verify commit/rollback:
    if (accepted < 0 || accepted >= steps) return;
    if (accepted == steps - 1) {
        // Full accept: O(1) slot-map swap L_act <-> L_next, ZERO rollback compute!
        std::swap(slot_map[active_logical], slot_map[snap_base_logical + 0]);
        return;
    }
    if (mid_step >= 0 && accepted == mid_step) {
        // Midpoint hit: O(1) slot-map swap L_act <-> L_mid, ZERO rollback compute!
        std::swap(slot_map[active_logical], slot_map[snap_base_logical + 1]);
        return;
    }
    // Rollback recompute: read H_{-1} (phys_act) or H_{mid} (phys_mid), step t_start..accepted,
    // write directly into phys_act.
    const bool from_mid = (mid_step >= 0 && accepted > mid_step && phys_mid >= 0);
    const int t_start = from_mid ? (mid_step + 1) : 0;
    const std::int32_t phys_src = from_mid ? phys_mid : phys_act;
    const float* src_ptr = state_pool + std::size_t(phys_src) * kGdnRecurrentStateElems;
    float* dst_ptr = state_pool + std::size_t(phys_act) * kGdnRecurrentStateElems;
    std::vector<float> rb(src_ptr, src_ptr + kGdnRecurrentStateElems);
    for (int t = t_start; t <= accepted; ++t) {
        recurrent_state_step_only(
            mixed_qkv_steps + std::size_t(t) * kGdnConvDim,
            ba_steps + std::size_t(t) * kGdnBaDim,
            a_log, dt_bias, rb.data(), rb.data(), use_qk_l2norm);
    }
    std::copy_n(rb.data(), kGdnRecurrentStateElems, dst_ptr);
}

// 64-row chunked WY gated delta rule in pure FP32 matching the device kernel
// gdn_chunked_prefill_kernel and q4engine/reference/gdn.py mathematics.
inline void chunked_prefill_seq(
    const float* q_in,         // [seq_len, 16, 128]
    const float* k_in,         // [seq_len, 16, 128]
    const float* v_in,         // [seq_len, 32, 128]
    const float* g_in,         // [seq_len, 32]
    const float* beta_in,      // [seq_len, 32]
    const float* init_state,   // [32, 128, 128] FP32 (nullptr => zeros)
    int seq_len,
    float* out_core,           // [seq_len, 32, 128] (BF16-rounded)
    float* final_state,        // [32, 128, 128] FP32
    float scale = kGdnScale) {
    if (init_state != nullptr) {
        if (final_state != init_state) {
            std::copy_n(init_state, kGdnRecurrentStateElems, final_state);
        }
    } else {
        std::fill_n(final_state, kGdnRecurrentStateElems, 0.0f);
    }
    if (seq_len <= 0) return;

    std::vector<float> h_prev(kGdnHeadDim * kGdnHeadDim);
    std::array<float, kGdnChunkSize> log_g{};
    std::array<float, kGdnChunkSize> cp{};
    std::array<float, kGdnChunkSize> gamma_end{};
    std::array<float, kGdnChunkSize> beta{};
    std::vector<float> a_inv(kGdnChunkSize * kGdnChunkSize);
    std::vector<float> m_mat(kGdnChunkSize * kGdnHeadDim);
    std::vector<float> u_mat(kGdnChunkSize * kGdnHeadDim);
    std::array<float, kGdnChunkSize> qk_row{};

    for (int h_v = 0; h_v < kGdnNumVHeads; ++h_v) {
        const int h_qk = h_v / kGdnGroupRatio;
        float* h_mat = final_state + std::size_t(h_v) * kGdnHeadDim * kGdnHeadDim;

        for (int c_start = 0; c_start < seq_len; c_start += kGdnChunkSize) {
            const int c_len = std::min(kGdnChunkSize, seq_len - c_start);
            std::copy_n(h_mat, kGdnHeadDim * kGdnHeadDim, h_prev.data());

            // Two 32-lane inclusive scans matching _log_scan in reference/gdn.py.
            for (int t = 0; t < c_len; ++t) {
                log_g[t] = std::log2(g_in[std::size_t(c_start + t) * kGdnNumVHeads + h_v] + kGdnLog2Eps);
                beta[t] = beta_in[std::size_t(c_start + t) * kGdnNumVHeads + h_v];
            }
            for (int base = 0; base < c_len; base += 32) {
                const int end = std::min(c_len, base + 32);
                for (int t = base + 1; t < end; ++t) {
                    log_g[t] += log_g[t - 1];
                }
                if (base > 0) {
                    const float carry = log_g[base - 1];
                    for (int t = base; t < end; ++t) {
                        log_g[t] += carry;
                    }
                }
            }
            for (int t = 0; t < c_len; ++t) {
                cp[t] = std::exp2(log_g[t]);
                gamma_end[t] = std::exp2(log_g[c_len - 1] - log_g[t]);
            }

            // Build A = I + gamma * (diag(beta) * tril(K K^T, -1)).
            std::fill(a_inv.begin(), a_inv.end(), 0.0f);
            for (int i = 0; i < c_len; ++i) {
                a_inv[i * kGdnChunkSize + i] = 1.0f;
                const float* ki = k_in + std::size_t(c_start + i) * kGdnKDim + h_qk * kGdnHeadDim;
                for (int j = 0; j < i; ++j) {
                    const float* kj = k_in + std::size_t(c_start + j) * kGdnKDim + h_qk * kGdnHeadDim;
                    float dot = 0.0f;
                    for (int d = 0; d < kGdnHeadDim; ++d) {
                        dot += ki[d] * kj[d];
                    }
                    const float gamma = std::exp2(log_g[i] - log_g[j]);
                    a_inv[i * kGdnChunkSize + j] = beta[i] * gamma * dot;
                }
            }

            // Invert unit lower-triangular A in-place in FP32.
            for (int i = 1; i < c_len; ++i) {
                std::array<float, kGdnChunkSize> row_vals{};
                for (int j = 0; j < i; ++j) {
                    float val = -a_inv[i * kGdnChunkSize + j];
                    for (int p = j + 1; p < i; ++p) {
                        val -= a_inv[i * kGdnChunkSize + p] * a_inv[p * kGdnChunkSize + j];
                    }
                    row_vals[j] = val;
                }
                for (int j = 0; j < i; ++j) {
                    a_inv[i * kGdnChunkSize + j] = row_vals[j];
                }
            }

            // M[t, v] = beta[t] * (V[t, v] - cp[t] * (K[t] . H_prev[v, :]))
            for (int t = 0; t < c_len; ++t) {
                const float* kt = k_in + std::size_t(c_start + t) * kGdnKDim + h_qk * kGdnHeadDim;
                const float* vt = v_in + std::size_t(c_start + t) * kGdnVDim + h_v * kGdnHeadDim;
                for (int v = 0; v < kGdnHeadDim; ++v) {
                    const float* row = h_prev.data() + std::size_t(v) * kGdnHeadDim;
                    float kh = 0.0f;
                    for (int d = 0; d < kGdnHeadDim; ++d) {
                        kh += kt[d] * row[d];
                    }
                    m_mat[t * kGdnHeadDim + v] = beta[t] * (vt[v] - cp[t] * kh);
                }
            }

            // U = A_inv @ M
            for (int t = 0; t < c_len; ++t) {
                for (int v = 0; v < kGdnHeadDim; ++v) {
                    float acc = 0.0f;
                    for (int s = 0; s <= t; ++s) {
                        acc += a_inv[t * kGdnChunkSize + s] * m_mat[s * kGdnHeadDim + v];
                    }
                    u_mat[t * kGdnHeadDim + v] = acc;
                }
            }

            // O[t, v] = ((Q[t] . H_prev[v, :]) * cp[t] + sum_{s<=t} gamma_{t,s} (Q[t].K[s]) U[s, v]) * scale
            for (int t = 0; t < c_len; ++t) {
                const float* qt = q_in + std::size_t(c_start + t) * kGdnQDim + h_qk * kGdnHeadDim;
                for (int s = 0; s <= t; ++s) {
                    const float* ks = k_in + std::size_t(c_start + s) * kGdnKDim + h_qk * kGdnHeadDim;
                    float dot = 0.0f;
                    for (int d = 0; d < kGdnHeadDim; ++d) {
                        dot += qt[d] * ks[d];
                    }
                    qk_row[s] = dot * std::exp2(log_g[t] - log_g[s]);
                }
                float* ot = out_core + std::size_t(c_start + t) * kGdnVDim + h_v * kGdnHeadDim;
                for (int v = 0; v < kGdnHeadDim; ++v) {
                    const float* row = h_prev.data() + std::size_t(v) * kGdnHeadDim;
                    float qh = 0.0f;
                    for (int d = 0; d < kGdnHeadDim; ++d) {
                        qh += qt[d] * row[d];
                    }
                    float qku = 0.0f;
                    for (int s = 0; s <= t; ++s) {
                        qku += qk_row[s] * u_mat[s * kGdnHeadDim + v];
                    }
                    ot[v] = bf16_round((qh * cp[t] + qku) * scale);
                }
            }

            // Final state: H[v, d] = H_prev[v, d] * cp[C-1] + sum_{s=0}^{C-1} (U[s, v] * gamma_end[s]) * K[s, d]
            const float decay_end = cp[c_len - 1];
            for (int v = 0; v < kGdnHeadDim; ++v) {
                float* dst = h_mat + std::size_t(v) * kGdnHeadDim;
                const float* src = h_prev.data() + std::size_t(v) * kGdnHeadDim;
                for (int d = 0; d < kGdnHeadDim; ++d) {
                    dst[d] = src[d] * decay_end;
                }
                for (int s = 0; s < c_len; ++s) {
                    const float* ks = k_in + std::size_t(c_start + s) * kGdnKDim + h_qk * kGdnHeadDim;
                    const float coeff = u_mat[s * kGdnHeadDim + v] * gamma_end[s];
                    for (int d = 0; d < kGdnHeadDim; ++d) {
                        dst[d] += coeff * ks[d];
                    }
                }
            }
        }
    }
}

// Context-parallel (CP) two-pass WY chunked prefill reference matching
// gdn_cp_chunk_local_kernel + gdn_cp_chunk_fixup_kernel exactly.
// Produces per-chunk affine transition (G_c, dH_c) and (Q_eff, O_local),
// then runs the cross-chunk state scan and output fixup.
inline void chunked_prefill_cp_seq(
    const float* q_in,         // [seq_len, 16, 128]
    const float* k_in,         // [seq_len, 16, 128]
    const float* v_in,         // [seq_len, 32, 128]
    const float* g_in,         // [seq_len, 32]
    const float* beta_in,      // [seq_len, 32]
    const float* init_state,   // [32, 128, 128] FP32 (nullptr => zeros)
    int seq_len,
    float* out_core,           // [seq_len, 32, 128] (BF16-rounded)
    float* final_state,        // [32, 128, 128] FP32
    float scale = kGdnScale) {
    if (init_state != nullptr) {
        if (final_state != init_state) {
            std::copy_n(init_state, kGdnRecurrentStateElems, final_state);
        }
    } else {
        std::fill_n(final_state, kGdnRecurrentStateElems, 0.0f);
    }
    if (seq_len <= 0) return;

    const int num_chunks = (seq_len + kGdnChunkSize - 1) / kGdnChunkSize;
    std::vector<float> cp_g(std::size_t(num_chunks) * kGdnNumVHeads * kGdnHeadDim * kGdnHeadDim);
    std::vector<float> cp_dh(std::size_t(num_chunks) * kGdnNumVHeads * kGdnHeadDim * kGdnHeadDim);
    std::vector<float> cp_qeff(std::size_t(seq_len) * kGdnVDim);
    std::vector<float> cp_olocal(std::size_t(seq_len) * kGdnVDim);

    std::array<float, kGdnChunkSize> log_g{}, cp{}, gamma_end{}, beta{};
    std::vector<float> a_inv(kGdnChunkSize * kGdnChunkSize);
    std::vector<float> qk(kGdnChunkSize * kGdnChunkSize);
    std::vector<float> u_loc(kGdnChunkSize * kGdnHeadDim);
    std::vector<float> w_mat(kGdnChunkSize * kGdnHeadDim);
    std::vector<float> h_prev(kGdnHeadDim * kGdnHeadDim);

    // Pass 1: independent per-(chunk, h_v) local WY factorization.
    for (int ch = 0; ch < num_chunks; ++ch) {
        const int c_start = ch * kGdnChunkSize;
        const int c_len = std::min(kGdnChunkSize, seq_len - c_start);
        for (int h_v = 0; h_v < kGdnNumVHeads; ++h_v) {
            const int h_qk = h_v / kGdnGroupRatio;
            for (int t = 0; t < c_len; ++t) {
                log_g[t] = std::log2(g_in[std::size_t(c_start + t) * kGdnNumVHeads + h_v] + kGdnLog2Eps);
                beta[t] = beta_in[std::size_t(c_start + t) * kGdnNumVHeads + h_v];
            }
            for (int base = 0; base < c_len; base += 32) {
                const int end = std::min(c_len, base + 32);
                for (int t = base + 1; t < end; ++t) log_g[t] += log_g[t - 1];
                if (base > 0) {
                    const float carry = log_g[base - 1];
                    for (int t = base; t < end; ++t) log_g[t] += carry;
                }
            }
            for (int t = 0; t < c_len; ++t) {
                cp[t] = std::exp2(log_g[t]);
                gamma_end[t] = std::exp2(log_g[c_len - 1] - log_g[t]);
            }

            std::fill(a_inv.begin(), a_inv.end(), 0.0f);
            std::fill(qk.begin(), qk.end(), 0.0f);
            for (int i = 0; i < c_len; ++i) {
                a_inv[i * kGdnChunkSize + i] = 1.0f;
                const float* ki = k_in + std::size_t(c_start + i) * kGdnKDim + h_qk * kGdnHeadDim;
                const float* qi = q_in + std::size_t(c_start + i) * kGdnQDim + h_qk * kGdnHeadDim;
                for (int j = 0; j <= i; ++j) {
                    const float* kj = k_in + std::size_t(c_start + j) * kGdnKDim + h_qk * kGdnHeadDim;
                    const float gamma = std::exp2(log_g[i] - log_g[j]);
                    float qdot = 0.0f;
                    for (int d = 0; d < kGdnHeadDim; ++d) qdot += qi[d] * kj[d];
                    qk[i * kGdnChunkSize + j] = qdot * gamma;
                    if (j < i) {
                        float kdot = 0.0f;
                        for (int d = 0; d < kGdnHeadDim; ++d) kdot += ki[d] * kj[d];
                        a_inv[i * kGdnChunkSize + j] = beta[i] * gamma * kdot;
                    }
                }
            }
            for (int i = 1; i < c_len; ++i) {
                std::array<float, kGdnChunkSize> row_vals{};
                for (int j = 0; j < i; ++j) {
                    float val = -a_inv[i * kGdnChunkSize + j];
                    for (int p = j + 1; p < i; ++p)
                        val -= a_inv[i * kGdnChunkSize + p] * a_inv[p * kGdnChunkSize + j];
                    row_vals[j] = val;
                }
                for (int j = 0; j < i; ++j) a_inv[i * kGdnChunkSize + j] = row_vals[j];
            }

            // U_local = A_inv @ (diag(beta) * V), W = A_inv @ (diag(beta * cp) * K)
            for (int t = 0; t < c_len; ++t) {
                for (int d = 0; d < kGdnHeadDim; ++d) {
                    float acc_u = 0.0f, acc_w = 0.0f;
                    for (int s = 0; s <= t; ++s) {
                        const float a_ts = a_inv[t * kGdnChunkSize + s];
                        const float vs = v_in[std::size_t(c_start + s) * kGdnVDim + h_v * kGdnHeadDim + d];
                        const float ks = k_in[std::size_t(c_start + s) * kGdnKDim + h_qk * kGdnHeadDim + d];
                        acc_u += a_ts * (beta[s] * vs);
                        acc_w += a_ts * (beta[s] * cp[s] * ks);
                    }
                    u_loc[t * kGdnHeadDim + d] = acc_u;
                    w_mat[t * kGdnHeadDim + d] = acc_w;
                }
            }

            float* g_dst = cp_g.data() + (std::size_t(ch) * kGdnNumVHeads + h_v) * kGdnHeadDim * kGdnHeadDim;
            float* dh_dst = cp_dh.data() + (std::size_t(ch) * kGdnNumVHeads + h_v) * kGdnHeadDim * kGdnHeadDim;
            const float decay_end = cp[c_len - 1];
            for (int r = 0; r < kGdnHeadDim; ++r) {
                for (int c = 0; c < kGdnHeadDim; ++c) {
                    float acc_g = (r == c) ? decay_end : 0.0f;
                    float acc_dh = 0.0f;
                    for (int s = 0; s < c_len; ++s) {
                        const float ks = k_in[std::size_t(c_start + s) * kGdnKDim + h_qk * kGdnHeadDim + c];
                        const float ge = gamma_end[s];
                        acc_g -= (w_mat[s * kGdnHeadDim + r] * ge) * ks;
                        acc_dh += (u_loc[s * kGdnHeadDim + r] * ge) * ks;
                    }
                    g_dst[r * kGdnHeadDim + c] = acc_g;
                    dh_dst[r * kGdnHeadDim + c] = acc_dh;
                }
            }

            for (int t = 0; t < c_len; ++t) {
                const float* qt = q_in + std::size_t(c_start + t) * kGdnQDim + h_qk * kGdnHeadDim;
                float* oe = cp_olocal.data() + std::size_t(c_start + t) * kGdnVDim + h_v * kGdnHeadDim;
                float* qe = cp_qeff.data() + std::size_t(c_start + t) * kGdnVDim + h_v * kGdnHeadDim;
                for (int d = 0; d < kGdnHeadDim; ++d) {
                    float acc_o = 0.0f, acc_qw = 0.0f;
                    for (int s = 0; s <= t; ++s) {
                        const float qk_ts = qk[t * kGdnChunkSize + s];
                        acc_o += qk_ts * u_loc[s * kGdnHeadDim + d];
                        acc_qw += qk_ts * w_mat[s * kGdnHeadDim + d];
                    }
                    oe[d] = scale * acc_o;
                    qe[d] = scale * (cp[t] * qt[d] - acc_qw);
                }
            }
        }
    }

    // Pass 2: cross-chunk state scan H = H @ G_c + dH_c and output fixup O = O_loc + Q_eff @ H^T.
    for (int h_v = 0; h_v < kGdnNumVHeads; ++h_v) {
        float* h_mat = final_state + std::size_t(h_v) * kGdnHeadDim * kGdnHeadDim;
        for (int ch = 0; ch < num_chunks; ++ch) {
            const int c_start = ch * kGdnChunkSize;
            const int c_len = std::min(kGdnChunkSize, seq_len - c_start);
            std::copy_n(h_mat, kGdnHeadDim * kGdnHeadDim, h_prev.data());

            for (int t = 0; t < c_len; ++t) {
                const float* qe = cp_qeff.data() + std::size_t(c_start + t) * kGdnVDim + h_v * kGdnHeadDim;
                const float* oe = cp_olocal.data() + std::size_t(c_start + t) * kGdnVDim + h_v * kGdnHeadDim;
                float* ot = out_core + std::size_t(c_start + t) * kGdnVDim + h_v * kGdnHeadDim;
                for (int v = 0; v < kGdnHeadDim; ++v) {
                    const float* h_row = h_prev.data() + std::size_t(v) * kGdnHeadDim;
                    float dot = 0.0f;
                    for (int k = 0; k < kGdnHeadDim; ++k) dot += qe[k] * h_row[k];
                    ot[v] = bf16_round(oe[v] + dot);
                }
            }

            const float* g_src = cp_g.data() + (std::size_t(ch) * kGdnNumVHeads + h_v) * kGdnHeadDim * kGdnHeadDim;
            const float* dh_src = cp_dh.data() + (std::size_t(ch) * kGdnNumVHeads + h_v) * kGdnHeadDim * kGdnHeadDim;
            for (int v = 0; v < kGdnHeadDim; ++v) {
                const float* h_row = h_prev.data() + std::size_t(v) * kGdnHeadDim;
                for (int c = 0; c < kGdnHeadDim; ++c) {
                    float acc = dh_src[v * kGdnHeadDim + c];
                    for (int k = 0; k < kGdnHeadDim; ++k) acc += h_row[k] * g_src[k * kGdnHeadDim + c];
                    h_mat[v * kGdnHeadDim + c] = acc;
                }
            }
        }
    }
}

// Fused RMSNorm + sigmoid gate matching q4engine/reference/gdn.py gated_norm().
// norm_before_gate = True, eps = 1e-6, activation = sigmoid.
// core: [N, 32, 128], z: [N, z_row_stride] (reads 4096 elems per token),
// norm_weight: [128], out: [N, 4096].
inline void out_rmsnorm_gate(
    const float* core,
    const float* z,
    const float* norm_weight,
    float* out,
    int n,
    int z_row_stride = kGdnVDim,
    float eps = kGdnNormEps) {
    for (int tok = 0; tok < n; ++tok) {
        const float* z_tok = z + std::size_t(tok) * z_row_stride;
        float* out_tok = out + std::size_t(tok) * kGdnVDim;
        for (int h = 0; h < kGdnNumVHeads; ++h) {
            const float* c_row = core + (std::size_t(tok) * kGdnNumVHeads + h) * kGdnHeadDim;
            const float* z_row = z_tok + h * kGdnHeadDim;
            float* o_row = out_tok + h * kGdnHeadDim;
            float sq = 0.0f;
            for (int d = 0; d < kGdnHeadDim; ++d) {
                sq += c_row[d] * c_row[d];
            }
            const float mean_sq = sq / static_cast<float>(kGdnHeadDim);
            const float inv = 1.0f / std::sqrt(mean_sq + eps);
            for (int d = 0; d < kGdnHeadDim; ++d) {
                o_row[d] = bf16_round(c_row[d] * inv * norm_weight[d] * sigmoid(z_row[d]));
            }
        }
    }
}

} // namespace gdn_ref

// ============================================================================
// CUDA / SM120 API (hidden only when Q4_GDN_CPU_ONLY is explicitly defined)
// ============================================================================
// Expose GdnVerifySnapshotMode & gdn_verify_midpoint_step at q4::engine scope.
using gdn_ref::GdnVerifySnapshotMode;
using gdn_ref::gdn_verify_midpoint_step;

// Pure-CPU stripe planner for gdn_conv1d_prefill_sweep_kernel:
// Clamps stripes to [1, max_stripes(num_seqs)] using total_tokens_hint (>= 16 tok/CTA)
// to eliminate 93.8% idle CTA launch waste on warm-prefix short suffixes (L=1..63).
constexpr int gdn_conv1d_prefill_stripes(int num_seqs, int total_tokens_hint = 0) noexcept {
    const int max_s = (num_seqs <= 1) ? 256 : ((num_seqs == 2) ? 128 : ((num_seqs <= 4) ? 64 : 32));
    if (total_tokens_hint <= 0) return max_s;
    const int denom = (num_seqs > 0) ? num_seqs : 1;
    const int avg_len = (total_tokens_hint + denom - 1) / denom;
    const int target = (avg_len + 15) / 16;
    return (target < 1) ? 1 : ((target > max_s) ? max_s : target);
}

#if !defined(Q4_GDN_CPU_ONLY)

struct GdnLayerWeights {
    const __nv_bfloat16* conv_weight = nullptr; // [8192, 4] BF16
    const __nv_bfloat16* a_log = nullptr;       // [32] BF16 (promoted to FP32 in-kernel)
    const __nv_bfloat16* dt_bias = nullptr;     // [32] BF16 (promoted to FP32 in-kernel)
    const __nv_bfloat16* norm_weight = nullptr; // [128] BF16
};

// Conv state layout per slot: logical [8192, 3] BF16.
// Default strides match contiguous [num_slots, 8192, 3].
// For vLLM transposed [num_slots, 3, 8192] view, pass ch_stride=1, tap_stride=8192.
struct GdnConvStateDesc {
    __nv_bfloat16* data = nullptr;
    std::int64_t slot_stride = static_cast<std::int64_t>(kGdnConvStateElems); // 24576
    std::int64_t ch_stride = kGdnConvHist;                                     // 3
    std::int64_t tap_stride = 1;
};

// Recurrent state layout per slot: contiguous [num_slots, 32, 128, 128] FP32.
struct GdnRecurrentStateDesc {
    float* data = nullptr;
    std::int64_t slot_stride = static_cast<std::int64_t>(kGdnRecurrentStateElems); // 524288
};

// Caller-supplied pre-allocated scratch buffers for prefill (zero cudaMalloc inside kernels/launchers).
struct GdnPrefillWorkspace {
    __nv_bfloat16* q = nullptr;    // [total_tokens, 16, 128] BF16
    __nv_bfloat16* k = nullptr;    // [total_tokens, 16, 128] BF16
    __nv_bfloat16* v = nullptr;    // [total_tokens, 32, 128] BF16
    float* g = nullptr;            // [total_tokens, 32] FP32
    float* beta = nullptr;         // [total_tokens, 32] FP32
    __nv_bfloat16* core = nullptr; // [total_tokens, 32, 128] BF16
};

// Caller-supplied pre-allocated scratch buffers for fused recurrent decode + sigmoid-RMSNorm.
// Self-resetting block counters avoid per-step cudaMemsetAsync (CUDA-Graph safe).
struct GdnDecodeFusedScratch {
    static constexpr int kVSplits = 8; // 8 * 32 heads = 256 blocks at B=1 (saturates 188 SMs)
    float* core_fp32 = nullptr;        // [max_batch, 32, 128] FP32 (or [steps, max_batch, 32, 128] for verify_multistep)
    float* partial_sq = nullptr;       // [max_batch, 32, kVSplits] FP32 (or [steps, max_batch, 32, kVSplits] for verify_multistep)
    std::int32_t* done_count = nullptr; // [max_batch, 32] int32 (initialized once to 0)
};

// Maximum fused draft+bonus steps in gdn_recurrent_verify_multistep_kernel
// (MTP K <= 5 -> K+1 <= 6; DFlash2 block_size = 8).
inline constexpr int kGdnMaxVerifySteps = 8;

constexpr std::size_t gdn_verify_core_fp32_elems(int steps, int batch_size) noexcept {
    const std::size_t s = static_cast<std::size_t>(steps > 0 ? steps : 0);
    const std::size_t b = static_cast<std::size_t>(batch_size > 0 ? batch_size : 0);
    return s * b * std::size_t(kGdnNumVHeads) * std::size_t(kGdnHeadDim);
}

constexpr std::size_t gdn_verify_partial_sq_elems(int steps, int batch_size) noexcept {
    const std::size_t s = static_cast<std::size_t>(steps > 0 ? steps : 0);
    const std::size_t b = static_cast<std::size_t>(batch_size > 0 ? batch_size : 0);
    return s * b * std::size_t(kGdnNumVHeads) * std::size_t(GdnDecodeFusedScratch::kVSplits);
}

constexpr std::size_t gdn_verify_done_count_elems(int batch_size) noexcept {
    const std::size_t b = static_cast<std::size_t>(batch_size > 0 ? batch_size : 0);
    return b * std::size_t(kGdnNumVHeads);
}

// Caller-supplied pre-allocated scratch buffers for Context-Parallel (CP) 64-row chunked prefill.
// Pass 1 runs all (32, total_chunks) blocks in parallel across all 188 SMs.
struct GdnCpWorkspace {
    float* G = nullptr;       // [total_chunks, 32, 128, 128] FP32 transition matrix
    float* dH = nullptr;      // [total_chunks, 32, 128, 128] FP32 chunk delta state
    float* U_tmp = nullptr;   // [total_chunks, 32, 64, 128] FP32 temp local U
    float* W_tmp = nullptr;   // [total_chunks, 32, 64, 128] FP32 temp W
    float* Q_eff = nullptr;   // [total_tokens, 32, 128] FP32 effective Q for fixup
    float* O_local = nullptr; // [total_tokens, 32, 128] FP32 local chunk output
};

// ----------------------------------------------------------------------------
// __global__ SM120 kernels (declared for direct launch or inspection)
// ----------------------------------------------------------------------------

// 1. Batched causal depthwise conv1d k=4 + SiLU + [8192, 3] state update.
__global__ void gdn_conv1d_decode_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ conv_weight,
    __nv_bfloat16* __restrict__ conv_state,
    const std::int32_t* __restrict__ state_indices,
    __nv_bfloat16* __restrict__ out_conv_qkv,
    int batch_size,
    std::int64_t qkv_stride,
    std::int64_t slot_stride,
    std::int64_t ch_stride,
    std::int64_t tap_stride);

// 1b. Fused multi-step verify causal depthwise conv1d k=4 + SiLU + inline
//     conv_state snapshots (steps in 1..kGdnMaxVerifySteps=8).
//     Reads conv_state[slot] ONCE into registers, shifts the 3-tap window across
//     t = 0..steps-1, writes step-major out_conv_qkv[t, b], writes post-step-t
//     conv_state snapshots to (snap_base_slot + b * snap_batch_stride + t) for
//     t < steps - 1 (when snap_base_slot >= 0), and writes final conv_state[slot] ONCE.
__global__ void gdn_conv1d_verify_multistep_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ conv_weight,
    __nv_bfloat16* __restrict__ conv_state,
    const std::int32_t* __restrict__ state_indices,
    __nv_bfloat16* __restrict__ out_conv_qkv,
    int steps,
    int batch_size,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t qkv_stride,
    std::int64_t out_stride,
    std::int64_t slot_stride,
    std::int64_t ch_stride,
    std::int64_t tap_stride,
    const std::int32_t* __restrict__ cu_seqlens_q = nullptr,
    __nv_bfloat16* __restrict__ out_ba_packed = nullptr);

// 2. Prefill causal conv1d + SiLU + Q/K L2-norm + exp-gate g + beta + final state write.
__global__ void gdn_conv1d_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ conv_weight,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_state,
    const std::int32_t* __restrict__ cu_seqlens,
    const std::int32_t* __restrict__ cache_indices,
    const bool* __restrict__ has_initial_state,
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    float* __restrict__ out_g,
    float* __restrict__ out_beta,
    std::int64_t qkv_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    std::int64_t ch_stride,
    std::int64_t tap_stride);

// 3. Batched FP32 recurrent decode ([32, 128, 128] state, 16->32 broadcast,
//    optional Q/K L2-norm, BF16 core [B, 32, 128], CUDA-Graph safe).
__global__ void gdn_recurrent_decode_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ ssm_state_indices,
    __nv_bfloat16* __restrict__ out_core,
    int batch_size,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm);

// 3b. Fused recurrent decode + output sigmoid-RMSNorm (single kernel launch!).
//     Grid: (32 * 8, B) -> 256 blocks at B=1 saturating 188 SM120 SMs.
//     128-bit streaming float4 loads/stores for FP32 state, self-resetting
//     last-block reduction for RMSNorm + sigmoid(z) (zero memset, CUDA-Graph safe).
__global__ void gdn_recurrent_decode_fused_norm_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ ssm_state_indices,
    float* __restrict__ core_fp32_scratch,
    float* __restrict__ partial_sq_scratch,
    std::int32_t* __restrict__ done_count,
    __nv_bfloat16* __restrict__ out_gated,
    int batch_size,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm);

// 3c. Fused multi-step verify recurrent decode (1..kGdnMaxVerifySteps=8):
//     Steps K+1 step-major [steps, B] tokens in registers with ONE pass over ssm_state,
//     streaming FP32 snapshots for t = 0..steps-2 (when snap_base_slot >= 0), and a
//     最后执行一次带自复位完成计数的跨线程块 RMSNorm 与 sigmoid(z) 融合归约。
//     core_fp32_scratch: [steps, B, 32, 128], partial_sq_scratch: [steps, B, 32, 8],
//     done_count: [B, 32] (initialized once to 0; self-reset atomically on exit).
__global__ void gdn_recurrent_verify_multistep_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ ssm_state_indices,
    float* __restrict__ core_fp32_scratch,
    float* __restrict__ partial_sq_scratch,
    std::int32_t* __restrict__ done_count,
    __nv_bfloat16* __restrict__ out_gated,
    int steps,
    int batch_size,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm);

// 3c-mapped. Indirect-slot-mapped variant of gdn_recurrent_verify_multistep_kernel:
//     Resolves both active slot = ssm_slot_map[ssm_state_indices[b]] and
//     snap_slot = ssm_slot_map[snap_base_slot + b * snap_batch_stride + t]
//     (enabling O(1) zero-copy SSM rollback by swapping slot-map entries).
__global__ void gdn_recurrent_verify_multistep_mapped_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ ba,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ ssm_state,
    const std::int32_t* __restrict__ ssm_state_indices,
    const std::int32_t* __restrict__ ssm_slot_map,
    float* __restrict__ core_fp32_scratch,
    float* __restrict__ partial_sq_scratch,
    std::int32_t* __restrict__ done_count,
    __nv_bfloat16* __restrict__ out_gated,
    int steps,
    int batch_size,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    float eps,
    bool use_qk_l2norm);

// 3c-rollback. CUDA-Graph-safe exact 1-step FP32 SSM rollback recompute for
//     stride-2 sparse snapshots. For each batch lane b where
//     0 <= accepted_dev[b] < steps - 1 and (accepted_dev[b] & 1) == 1
//     (i.e. accepted in {1, 3, 5} for steps=8), reads the even snapshot at
//     (snap_base_slot + b * snap_batch_stride + accepted - 1), advances 1 exact
//     FP32 GDN recurrence step using step t = accepted's conv_qkv / ba, and
//     writes the result into the active slot state_indices[b] (both resolved
//     through ssm_slot_map when non-null). Early-exits immediately otherwise.
__global__ void gdn_ssm_rollback_recompute_1step_kernel(
    float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_qkv,
    const __nv_bfloat16* __restrict__ ba,
    const std::int32_t* __restrict__ state_indices,
    const std::int32_t* __restrict__ ssm_slot_map,
    const std::int32_t* __restrict__ accepted_dev,
    int batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t conv_qkv_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm);

// Fused 30-layer variant of gdn_ssm_rollback_recompute_1step_kernel.
// conv_qkv_all layout: [30, steps * B, 8192] BF16 (step-major within each layer).
// ba_all layout:       [30, steps * B, 64]   BF16 (step-major within each layer).
__global__ void gdn_ssm_rollback_recompute_1step_all_layers_kernel(
    float* const* __restrict__ ssm_state_ptrs_dev,
    const __nv_bfloat16* const* __restrict__ a_log_ptrs_dev,
    const __nv_bfloat16* const* __restrict__ dt_bias_ptrs_dev,
    const __nv_bfloat16* __restrict__ conv_qkv_all,
    const __nv_bfloat16* __restrict__ ba_all,
    const std::int32_t* __restrict__ state_indices_dev,
    const std::int32_t* __restrict__ ssm_slot_map_dev,
    const std::int32_t* __restrict__ accepted_dev,
    int batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm);

// 3c-rollback-ksteps. CUDA-Graph-safe exact k-step (1 <= k <= steps-1) FP32 SSM rollback
// recompute for out-of-place zero-snapshot (midpoint_step < 0) and 1-midpoint
// (midpoint_step >= 0, e.g. 3 for steps=8) verify modes.
// - Early-exits on b >= active_b, logical_dst < 0, accepted < 0, accepted >= steps - 1,
//   or (midpoint_step >= 0 && accepted == midpoint_step) (handled by O(1) slot-map swap).
// - Otherwise reads H_{-1} from map[state_indices[b]] (or H_{mid} from
//   map[snap_base_slot + b * snap_batch_stride + 1] when midpoint_step >= 0 && accepted > midpoint_step)
//   ONCE into registers, steps t = t_start..accepted in registers using exact FP32 recurrence,
//   and writes H_{accepted} ONCE into map[state_indices[b]] (0-ULP bit-exact IEEE FP32).
__global__ void gdn_ssm_rollback_recompute_ksteps_kernel(
    float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_qkv,
    const __nv_bfloat16* __restrict__ ba,
    const std::int32_t* __restrict__ state_indices,
    const std::int32_t* __restrict__ ssm_slot_map,
    const std::int32_t* __restrict__ accepted_dev,
    const std::int32_t* __restrict__ active_batch_size_dev,
    int max_batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    int midpoint_step,
    std::int64_t conv_qkv_stride,
    std::int64_t ba_stride,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm);

__global__ void gdn_ssm_rollback_recompute_ksteps_all_layers_kernel(
    float* const* __restrict__ ssm_state_ptrs_dev,
    const __nv_bfloat16* const* __restrict__ a_log_ptrs_dev,
    const __nv_bfloat16* const* __restrict__ dt_bias_ptrs_dev,
    const __nv_bfloat16* __restrict__ conv_qkv_all,
    const __nv_bfloat16* __restrict__ ba_all,
    const std::int32_t* __restrict__ state_indices_dev,
    const std::int32_t* __restrict__ ssm_slot_map_dev,
    const std::int32_t* __restrict__ accepted_dev,
    const std::int32_t* __restrict__ active_batch_size_dev,
    int max_batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    int midpoint_step,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm,
    const std::int32_t* __restrict__ cu_seqlens_q_dev = nullptr,
    int total_tokens = 0);

// 3d. 寄存器常驻的顺序 FP32 递归预填充（不使用共享内存、零线程栈帧、零本地显存，
//     可变缓冲区不使用只读缓存）。 Loads ssm_state ONCE per (v_split, h_v, seq), steps all
//     seq_len tokens in registers (seq_len == 0 and slot < 0 are no-ops), writes
//     out_core and final_state ONCE. Automatically dispatched by
//     launch_gdn_chunked_prefill whenever chunk_offsets == nullptr.
__global__ void gdn_recurrent_short_prefill_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const float* initial_state,
    float* final_state,
    const std::int32_t* __restrict__ cu_seqlens,
    const std::int32_t* __restrict__ cache_indices,
    const bool* __restrict__ has_initial_state,
    __nv_bfloat16* __restrict__ out_core,
    std::int64_t slot_stride,
    float scale);

// 4. 64-row chunked WY gated delta rule in FP32 accumulation with SM120 Tensor Cores
//    (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32) -> BF16 core + FP32 final state.
//    final_state may alias initial_state for in-place update.
__global__ void gdn_chunked_prefill_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const float* initial_state,
    float* final_state,
    const std::int32_t* __restrict__ cu_seqlens,
    const std::int32_t* __restrict__ cache_indices,
    const bool* __restrict__ has_initial_state,
    __nv_bfloat16* __restrict__ out_core,
    std::int64_t slot_stride,
    float scale);

// 4b. Context-Parallel (CP) 64-row chunked WY Pass 1:
//     Parallel across ALL (h_v, global_chunk) blocks to saturate 188 SM120 SMs even at B=1.
//     Uses SM120 Tensor Cores (mma.sync.aligned.m16n8k16) for K@K^T and Q@K^T.
__global__ void gdn_cp_chunk_local_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const std::int32_t* __restrict__ cu_seqlens,
    const std::int32_t* __restrict__ chunk_offsets,
    int num_seqs,
    float* __restrict__ cp_G,
    float* __restrict__ cp_dH,
    float* __restrict__ cp_U_tmp,
    float* __restrict__ cp_W_tmp,
    float* __restrict__ cp_Q_eff,
    float* __restrict__ cp_O_local,
    float scale);

// 4c. Context-Parallel (CP) 64-row chunked WY Pass 2:
//     Scans H = H @ G_c + dH_c across chunks and writes O = O_local + Q_eff @ H^T (BF16)
//     plus final FP32 state.
__global__ void gdn_cp_chunk_fixup_kernel(
    const float* __restrict__ cp_G,
    const float* __restrict__ cp_dH,
    const float* __restrict__ cp_Q_eff,
    const float* __restrict__ cp_O_local,
    const float* initial_state,
    float* final_state,
    const std::int32_t* __restrict__ cu_seqlens,
    const std::int32_t* __restrict__ chunk_offsets,
    const std::int32_t* __restrict__ cache_indices,
    const bool* __restrict__ has_initial_state,
    __nv_bfloat16* __restrict__ out_core,
    std::int64_t slot_stride);

// 5. Fused RMSNorm + sigmoid gate (norm_before_gate=True, eps=1e-6, [N,32,128]->[N,4096] BF16).
__global__ void gdn_out_rmsnorm_gate_kernel(
    const __nv_bfloat16* __restrict__ core,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    std::int64_t z_row_stride,
    float eps);

// ----------------------------------------------------------------------------
// Host launch wrappers (zero allocations, zero host sync, CUDA-Graph safe)
// ----------------------------------------------------------------------------

void launch_gdn_conv1d_decode(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* conv_weight,
    GdnConvStateDesc conv_state,
    const std::int32_t* state_indices,
    __nv_bfloat16* out_conv_qkv,
    int batch_size,
    cudaStream_t stream,
    std::int64_t qkv_stride = kGdnQkvzDim);

// Fused multi-step verify conv1d launcher (up to kGdnMaxVerifySteps=8 steps).
// qkv: step-major [steps, batch_size, qkv_stride] BF16 (tok = t * batch_size + b).
// out_conv_qkv: step-major [steps, batch_size, out_stride] BF16.
// snap_base_slot < 0 disables snapshot writes; otherwise writes post-step-t
// conv_state for t = 0..steps-2 to slot (snap_base_slot + b * snap_batch_stride + t).
void launch_gdn_conv1d_verify_multistep(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* conv_weight,
    GdnConvStateDesc conv_state,
    const std::int32_t* state_indices,
    __nv_bfloat16* out_conv_qkv,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot = -1,
    int snap_batch_stride = 5,
    std::int64_t qkv_stride = kGdnQkvzDim,
    std::int64_t out_stride = kGdnConvDim);

// 支持 SM120 核函数提前启动的 conv1d 校验启动接口：当同一流上前一条命令是会发出提前启动信号的
// in_proj_ba / in_proj_qkvz 矩阵乘时传入 pdl_wait=true。
// 在等待前序核函数信号之前先预取不可变的 conv_weight 和互不重叠的 conv_state。
void launch_gdn_conv1d_verify_multistep_pdl(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* conv_weight,
    GdnConvStateDesc conv_state,
    const std::int32_t* state_indices,
    __nv_bfloat16* out_conv_qkv,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t qkv_stride,
    std::int64_t out_stride,
    bool pdl_wait,
    __nv_bfloat16* out_ba_packed = nullptr);

// Per-lane ragged verify conv1d launcher (flat seq-major layout: tok = cu_seqlens_q[b] + t,
// steps_b = cu_seqlens_q[b+1] - cu_seqlens_q[b] in [0..kGdnMaxVerifySteps]).
void launch_gdn_conv1d_verify_ragged_pdl(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* conv_weight,
    GdnConvStateDesc conv_state,
    const std::int32_t* state_indices,
    const std::int32_t* cu_seqlens_q,
    __nv_bfloat16* out_conv_qkv,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t qkv_stride,
    std::int64_t out_stride,
    bool pdl_wait);

void launch_gdn_conv1d_prefill(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnConvStateDesc conv_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    const GdnPrefillWorkspace& ws,
    cudaStream_t stream,
    std::int64_t qkv_stride = kGdnQkvzDim,
    std::int64_t ba_stride = kGdnBaDim);

// Flat-pointer additive conv1d prefill launcher with total_tokens_hint stripe clamping
// (for direct linkage from engine.cu without asm(...) bridges).
void launch_gdn_conv1d_prefill_hint(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* ba,
    const __nv_bfloat16* conv_weight,
    const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias,
    GdnConvStateDesc conv_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    int total_tokens_hint,
    const GdnPrefillWorkspace& ws,
    cudaStream_t stream,
    std::int64_t qkv_stride = kGdnQkvzDim,
    std::int64_t ba_stride = kGdnBaDim);

// Fused single-kernel decode (ordinary token-by-token): conv1d(Q,K,V) + SiLU + L2-norm + g/beta +
// FP32 SSM state update + RMSNorm * sigmoid(z) -> out_gated, with ZERO conv_qkv
// scratch traffic, 30 fewer launches/step, initial SSM + conv_weight + conv_state
// prefetch before waiting for the preceding kernel launch signal, and SSM/conv_state
// writeback after releasing the next kernel (overlapped with downstream out_proj!). Flat-pointer API for direct linkage from engine.cu.
// Supports disjoint logical conv_state_indices and physical ssm_state_indices.
void launch_gdn_decode_fused_conv_ssm_norm(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ba,
    const __nv_bfloat16* conv_weight,
    const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_weight,
    GdnConvStateDesc conv_state,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* conv_state_indices,
    const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int batch_size,
    cudaStream_t stream,
    std::int64_t qkvz_stride = kGdnQkvzDim,
    std::int64_t ba_stride = kGdnBaDim,
    float scale = kGdnScale,
    float eps = kGdnNormEps,
    bool use_qk_l2norm = true,
    bool pdl_wait = false);

void launch_gdn_recurrent_decode(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    __nv_bfloat16* out_core,
    int batch_size,
    cudaStream_t stream,
    std::int64_t ba_stride = kGdnBaDim,
    float scale = kGdnScale,
    bool use_qk_l2norm = true);

void launch_gdn_recurrent_decode_fused_norm(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int batch_size,
    cudaStream_t stream,
    std::int64_t z_row_stride = kGdnQkvzDim,
    std::int64_t ba_stride = kGdnBaDim,
    float scale = kGdnScale,
    float eps = kGdnNormEps,
    bool use_qk_l2norm = true);

// 支持 SM120 核函数提前启动的重载：仅当同一流上紧邻前一条命令是 launch_gdn_conv1d_decode 时传入 pdl_wait=true
// （与 ssm_state、ssm_state_indices 和权重完全分离）。pdl_wait=false 使用常规串行启动。
void launch_gdn_recurrent_decode_fused_norm(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int batch_size,
    cudaStream_t stream,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait);

// Fused multi-step verify recurrent decode launcher (up to kGdnMaxVerifySteps=8 steps).
// snap_base_slot < 0 disables snapshot writes; otherwise writes post-step-t FP32 state
// for t = 0..steps-2 to slot (snap_base_slot + b * snap_batch_stride + t).
// scratch.core_fp32 must hold gdn_verify_core_fp32_elems(steps, batch_size) floats,
// scratch.partial_sq must hold gdn_verify_partial_sq_elems(steps, batch_size) floats,
// scratch.done_count must hold gdn_verify_done_count_elems(batch_size) int32 (init 0 once).
void launch_gdn_recurrent_verify_multistep(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot = -1,
    int snap_batch_stride = 3,
    std::int64_t mixed_qkv_stride = kGdnConvDim,
    std::int64_t z_row_stride = kGdnQkvzDim,
    std::int64_t ba_stride = kGdnBaDim,
    float scale = kGdnScale,
    float eps = kGdnNormEps,
    bool use_qk_l2norm = true);

// 支持 SM120 核函数提前启动的重载：仅当同一流上紧邻前一条命令是 launch_gdn_conv1d_verify_multistep 时传入 pdl_wait=true。
void launch_gdn_recurrent_verify_multistep(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait);

// Additive stride-2 sparse FP32 SSM snapshot overload:
// When stride2_snapshots=true and snap_base_slot >= 0, writes FP32 SSM snapshots
// ONLY for even steps t in {0, 2, 4, 6} (t < steps - 1) into slot
// (snap_base_slot + b * snap_batch_stride + t), skipping odd steps {1, 3, 5}.
void launch_gdn_recurrent_verify_multistep(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    bool stride2_snapshots);

// Slot-mapped variant of launch_gdn_recurrent_verify_multistep (up to kGdnMaxVerifySteps=8).
// When ssm_slot_map != nullptr, resolves both active slot = ssm_slot_map[ssm_state_indices[b]]
// and snap_slot = ssm_slot_map[snap_base_slot + b * snap_batch_stride + t] on-device.
// When ssm_slot_map == nullptr, behaves identically to launch_gdn_recurrent_verify_multistep.
void launch_gdn_recurrent_verify_multistep_mapped(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot = -1,
    int snap_batch_stride = 5,
    std::int64_t mixed_qkv_stride = kGdnConvDim,
    std::int64_t z_row_stride = kGdnQkvzDim,
    std::int64_t ba_stride = kGdnBaDim,
    float scale = kGdnScale,
    float eps = kGdnNormEps,
    bool use_qk_l2norm = true);

// 支持 SM120 核函数提前启动的重载：仅当同一流上紧邻前一条命令是 launch_gdn_conv1d_verify_multistep 时传入 pdl_wait=true。
void launch_gdn_recurrent_verify_multistep_mapped(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait);

// Additive stride-2 sparse FP32 SSM snapshot mapped overload:
// When stride2_snapshots=true and snap_base_slot >= 0, writes FP32 SSM snapshots
// ONLY for even steps t in {0, 2, 4, 6} (t < steps - 1) into resolved slot
// ssm_slot_map[snap_base_slot + b * snap_batch_stride + t], skipping odd steps {1, 3, 5}.
void launch_gdn_recurrent_verify_multistep_mapped(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    bool stride2_snapshots);

// Additive snapshot-mode overload supporting all 4 GdnVerifySnapshotMode modes
// (kAllStepsInPlace=0, kStride2InPlace=1, kZeroOutOfPlace=2, kMidpointOutOfPlace=3).
void launch_gdn_recurrent_verify_multistep_mapped(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    GdnVerifySnapshotMode snapshot_mode);

// Flat-pointer (no GdnLayerWeights struct) snapshot-mode launcher for direct
// linkage from engine.cu without asm(...) mangling bridges.
void launch_gdn_recurrent_verify_multistep_mapped_mode(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_weight,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    int snapshot_mode);

// Per-lane ragged verify recurrent launcher (flat seq-major layout: tok = cu_seqlens_q[b] + t,
// steps_b = cu_seqlens_q[b+1] - cu_seqlens_q[b] in [0..kGdnMaxVerifySteps]).
// When steps_b == 1 (normal token-by-token lane), writes final state directly in-place to slot with zero snapshots.
void launch_gdn_recurrent_verify_ragged_mapped_mode(
    const __nv_bfloat16* mixed_qkv,
    const __nv_bfloat16* z,
    const __nv_bfloat16* ba,
    const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_weight,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    const std::int32_t* cu_seqlens_q,
    const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated,
    int batch_size,
    cudaStream_t stream,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t mixed_qkv_stride,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    int snapshot_mode);

// Single-kernel SM120 Cluster-DSMEM fused multi-step verify:
// Fuses gdn_conv1d_verify_multistep + gdn_recurrent_verify_multistep + optional
// [steps*B, 64] ba rollback copy into 1 kernel launch/layer (-60 launches/step),
// eliminating all global core_fp32/partial_sq/done_count scratch & atomics while
// remaining 0-ULP bit-exact across out_conv_qkv, conv_state (+ snapshots),
// out_ba_copy, FP32 ssm_state (modes 0..3), and out_gated.
void launch_gdn_verify_fused_conv_ssm_norm_mapped_mode(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ba,
    const __nv_bfloat16* conv_weight,
    const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* norm_weight,
    GdnConvStateDesc conv_state,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* conv_state_indices,
    const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    __nv_bfloat16* out_conv_qkv,
    __nv_bfloat16* out_ba_copy,
    __nv_bfloat16* out_gated,
    int steps,
    int batch_size,
    cudaStream_t stream,
    int conv_snap_base_slot,
    int conv_snap_batch_stride,
    int ssm_snap_base_slot,
    int ssm_snap_batch_stride,
    std::int64_t qkvz_stride,
    std::int64_t out_conv_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm,
    bool pdl_wait,
    int snapshot_mode);

// CUDA-Graph-safe single-layer exact 1-step FP32 SSM rollback recompute for stride-2 snapshots.
// Early-exits unless 0 <= accepted_dev[b] < steps - 1 && (accepted_dev[b] & 1) == 1.
void launch_gdn_ssm_rollback_recompute_1step(
    GdnRecurrentStateDesc ssm_state,
    const GdnLayerWeights& weights,
    const __nv_bfloat16* conv_qkv,
    const __nv_bfloat16* ba,
    const std::int32_t* state_indices_dev,
    const std::int32_t* ssm_slot_map_dev,
    const std::int32_t* accepted_dev,
    int batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    cudaStream_t stream,
    std::int64_t conv_qkv_stride = kGdnConvDim,
    std::int64_t ba_stride = kGdnBaDim,
    float scale = kGdnScale,
    bool use_qk_l2norm = true);

// Fused 30-layer CUDA-Graph-safe exact 1-step FP32 SSM rollback recompute for stride-2 snapshots.
// Early-exits immediately unless 0 <= accepted_dev[b] < steps - 1 && (accepted_dev[b] & 1) == 1;
// when odd rollback triggers, reads even snapshot ssm_slot_map[snap_base + b * snap_stride + (accepted - 1)],
// advances 1 exact FP32 step using layer l's step t = accepted
// (conv_qkv_all[(l * M + accepted * B + b) * 8192], ba_all[(l * M + accepted * B + b) * 64], M = steps * B),
// and writes into ssm_slot_map[state_indices[b]].
void launch_gdn_ssm_rollback_recompute_1step_all_layers(
    float* const* ssm_state_ptrs_dev,
    const __nv_bfloat16* const* a_log_ptrs_dev,
    const __nv_bfloat16* const* dt_bias_ptrs_dev,
    const __nv_bfloat16* conv_qkv_all,
    const __nv_bfloat16* ba_all,
    const std::int32_t* state_indices_dev,
    const std::int32_t* ssm_slot_map_dev,
    const std::int32_t* accepted_dev,
    int batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm,
    cudaStream_t stream);

// Single-layer CUDA-Graph-safe exact k-step FP32 SSM rollback recompute for
// out-of-place zero-snapshot (midpoint_step < 0) and 1-midpoint (midpoint_step >= 0).
void launch_gdn_ssm_rollback_recompute_ksteps(
    GdnRecurrentStateDesc ssm_state,
    const GdnLayerWeights& weights,
    const __nv_bfloat16* conv_qkv,
    const __nv_bfloat16* ba,
    const std::int32_t* state_indices_dev,
    const std::int32_t* ssm_slot_map_dev,
    const std::int32_t* accepted_dev,
    const std::int32_t* active_batch_size_dev,
    int max_batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    int midpoint_step,
    cudaStream_t stream,
    std::int64_t conv_qkv_stride = kGdnConvDim,
    std::int64_t ba_stride = kGdnBaDim,
    float scale = kGdnScale,
    bool use_qk_l2norm = true);

// Fused 30-layer CUDA-Graph-safe exact k-step FP32 SSM rollback recompute for
// out-of-place zero-snapshot (midpoint_step < 0) and 1-midpoint (midpoint_step >= 0).
void launch_gdn_ssm_rollback_recompute_ksteps_all_layers(
    float* const* ssm_state_ptrs_dev,
    const __nv_bfloat16* const* a_log_ptrs_dev,
    const __nv_bfloat16* const* dt_bias_ptrs_dev,
    const __nv_bfloat16* conv_qkv_all,
    const __nv_bfloat16* ba_all,
    const std::int32_t* state_indices_dev,
    const std::int32_t* ssm_slot_map_dev,
    const std::int32_t* accepted_dev,
    const std::int32_t* active_batch_size_dev,
    int max_batch_size,
    int steps,
    int snap_base_slot,
    int snap_batch_stride,
    int midpoint_step,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm,
    cudaStream_t stream);

// Ragged 30-layer CUDA-Graph-safe exact k-step FP32 SSM rollback recompute
// (flat seq-major per layer: stride = total_tokens * kGdnConvDim / kGdnBaDim,
// tok = cu_seqlens_q_dev[b] + t; skips lanes with steps_b <= 1).
void launch_gdn_ssm_rollback_recompute_ksteps_ragged_all_layers(
    float* const* ssm_state_ptrs_dev,
    const __nv_bfloat16* const* a_log_ptrs_dev,
    const __nv_bfloat16* const* dt_bias_ptrs_dev,
    const __nv_bfloat16* conv_qkv_all,
    const __nv_bfloat16* ba_all,
    const std::int32_t* state_indices_dev,
    const std::int32_t* ssm_slot_map_dev,
    const std::int32_t* accepted_dev,
    const std::int32_t* cu_seqlens_q_dev,
    int batch_size,
    int total_tokens,
    int snap_base_slot,
    int snap_batch_stride,
    int midpoint_step,
    std::int64_t slot_stride,
    float scale,
    bool use_qk_l2norm,
    cudaStream_t stream);

void launch_gdn_chunked_prefill(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const float* initial_state,
    GdnRecurrentStateDesc final_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    __nv_bfloat16* out_core,
    cudaStream_t stream,
    float scale = kGdnScale);

// Context-Parallel (CP) 64-row chunked prefill launcher for long sequences / B=1.
// chunk_offsets: [num_seqs + 1] prefix sum of ceil(seq_len_i / 64), total_chunks = chunk_offsets[num_seqs].
void launch_gdn_chunked_prefill_cp(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const float* initial_state,
    GdnRecurrentStateDesc final_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    int total_chunks,
    const GdnCpWorkspace& cp_ws,
    __nv_bfloat16* out_core,
    cudaStream_t stream,
    float scale = kGdnScale);

// Fused Context-Parallel (CP) 64-row chunked prefill + L2-resident RMSNorm * sigmoid(z) epilogue:
// Eliminates the out_core GDDR7 DRAM read/write round trip (1.97 GB @ 4K / 63 GB @ 128K) and 30
// out_rmsnorm_gate launches per chunk by running the last-split 64-token RMSNorm+sigmoid(z)
// directly from L2-hot out_core_staging inside Pass 2 while G[0..63] cp.async is in flight!
// Reuses unused cp_ws.W_tmp as self-initialized done_count (ZERO cudaMemsetAsync, CUDA-Graph safe,
// 0-ULP bit-exact vs launch_gdn_chunked_prefill_cp + launch_gdn_out_rmsnorm_gate).
void launch_gdn_chunked_prefill_cp_fused_norm(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    const float* g,
    const float* beta,
    const __nv_bfloat16* z,
    const __nv_bfloat16* norm_weight,
    const float* initial_state,
    GdnRecurrentStateDesc final_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    int total_chunks,
    const GdnCpWorkspace& cp_ws,
    __nv_bfloat16* out_core_staging,
    __nv_bfloat16* out_gated,
    cudaStream_t stream,
    std::int64_t z_row_stride = kGdnQkvzDim,
    float scale = kGdnScale,
    float eps = kGdnNormEps);

void launch_gdn_out_rmsnorm_gate(
    const __nv_bfloat16* core,
    const __nv_bfloat16* z,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out,
    int num_tokens,
    cudaStream_t stream,
    std::int64_t z_row_stride = kGdnQkvzDim,
    float eps = kGdnNormEps);

// Convenience fused decode core: conv1d decode -> fused(recurrent + sigmoid-RMSNorm).
// Cuts 3 launches down to 2 and eliminates core BF16 global memory write-then-read.
void launch_gdn_decode_core_fused(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnConvStateDesc conv_state,
    GdnRecurrentStateDesc ssm_state,
    const std::int32_t* state_indices,
    __nv_bfloat16* scratch_conv_qkv, // [B, 8192] BF16
    const GdnDecodeFusedScratch& fused_scratch,
    __nv_bfloat16* out_gated,        // [B, 4096] BF16
    int batch_size,
    cudaStream_t stream);

void launch_gdn_prefill_core(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ba,
    const GdnLayerWeights& weights,
    GdnConvStateDesc conv_state,
    const float* initial_ssm_state,
    GdnRecurrentStateDesc final_ssm_state,
    const std::int32_t* cu_seqlens,
    const std::int32_t* cache_indices,
    const bool* has_initial_state,
    int num_seqs,
    int total_tokens,
    const GdnPrefillWorkspace& ws,
    __nv_bfloat16* out_gated,        // [total_tokens, 4096] BF16
    cudaStream_t stream);

#endif // !defined(Q4_GDN_CPU_ONLY)

} // namespace q4::engine
