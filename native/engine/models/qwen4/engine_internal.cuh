#pragma once

#define Q4_ENGINE_USE_MAPPED_GDN_VERIFY 1

#include "engine/models/qwen4/engine.hpp"
#include "engine/ops/gemm.hpp"
#include "engine/tokenizer/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#ifndef Q4_MOE_CUDA
#define Q4_MOE_CUDA 1
#endif
#include "engine/models/qwen4/moe.hpp"
#include "engine/ops/sampler.hpp"
#include "engine/ops/sm120_primitives.cuh"
#endif

namespace q4::engine {

// Graph metadata is copied byte-for-byte, including padding. Some fields
// default to nonzero values, while initial device buffers are all zero.
template <class T>
inline void clear_graph_metadata(T* data, size_t count = 1) noexcept {
    static_assert(std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T>);
    auto bytes = std::as_writable_bytes(std::span<T>(data, count));
    std::fill(bytes.begin(), bytes.end(), std::byte{0});
}

template <class T>
inline void init_pinned_graph_metadata(T* data, size_t count = 1) {
    static_assert(std::is_trivially_destructible_v<T>);
    std::uninitialized_value_construct_n(data, count);
    clear_graph_metadata(data, count);
}

inline constexpr size_t kAuxGemvWsBytes = size_t{4} << 20; // 4 MiB for aux_stream_ Split-K GEMV

inline size_t round_up_256(size_t n) noexcept {
    return (n + 255u) & ~size_t{255u};
}

// Exact workspace bytes matching gemm.hpp::plan_lm_head_topk.
inline size_t estimate_lm_head_topk_workspace_bytes(size_t vocab_size,
                                                    size_t top_k,
                                                    size_t m,
                                                    size_t num_sms = 188u) noexcept {
    const size_t mm = std::max<size_t>(1u, m);
    const size_t kk = std::max<size_t>(1u, std::min<size_t>(top_k, 64u));
    const size_t max_useful = (vocab_size + 63u) / 64u;
    const size_t grid_blocks = std::max<size_t>(1u, std::min<size_t>(max_useful, num_sms * 2u));
    const size_t total_partials = mm * grid_blocks * kk;
    return round_up_256(total_partials * sizeof(float)) +
           round_up_256(total_partials * sizeof(int32_t));
}

// Exact per-buffer sum matching sampler.hpp::plan_sampler_workspace.
inline size_t estimate_sampler_workspace_bytes(size_t vocab_size,
                                               size_t blocks_per_row = 128u,
                                               size_t radix_bins = 256u) noexcept {
    return round_up_256(vocab_size * sizeof(float)) +       // work_logits
           round_up_256(vocab_size * sizeof(int32_t)) +     // counts
           round_up_256(vocab_size * sizeof(uint8_t)) +     // seen
           round_up_256(blocks_per_row * sizeof(float)) +   // partial_vals
           round_up_256(blocks_per_row * sizeof(int32_t)) + // partial_ids
           round_up_256(blocks_per_row * sizeof(int32_t)) + // block_counts
           round_up_256(blocks_per_row * sizeof(double)) +  // block_sums
           round_up_256(radix_bins * sizeof(uint32_t)) +    // hist_counts
           round_up_256(radix_bins * sizeof(double)) +      // hist_sums
           round_up_256(128u);                              // scalar_state
}

// Exact per-buffer sum matching sampler.hpp::plan_batched_sampler_workspace.
inline size_t estimate_batched_sampler_workspace_bytes(size_t max_rows,
                                                       size_t vocab_size,
                                                       bool include_radix_fallback = true) noexcept {
    constexpr size_t kFastK = 64u;
    constexpr size_t kMaxFastBlocksTotal = 1024u;
    const size_t rows = std::max<size_t>(max_rows, 1u);
    const size_t vec_blocks = std::max<size_t>(1u, (vocab_size + 2047u) / 2048u);
    size_t target = 128u;
    if (rows > 32u) target = 16u;
    else if (rows > 8u) target = 32u;
    else if (rows > 2u) target = 64u;
    const size_t budget_cap = std::max<size_t>(1u, kMaxFastBlocksTotal / rows);
    const size_t blocks_per_row = std::max<size_t>(1u, std::min({target, vec_blocks, budget_cap}));
    const size_t max_blocks_total = std::max<size_t>(rows * blocks_per_row, kMaxFastBlocksTotal);
    size_t off = 0;
    off += round_up_256(max_blocks_total * kFastK * sizeof(float));
    off += round_up_256(max_blocks_total * kFastK * sizeof(int32_t));
    off += round_up_256(rows * sizeof(uint8_t));
    off += round_up_256(rows * sizeof(int32_t));
    if (include_radix_fallback) {
        off += round_up_256(estimate_sampler_workspace_bytes(vocab_size));
    }
    return off;
}

inline size_t ceil_div(size_t a, size_t b) noexcept {
    return b == 0 ? 0 : (a + b - 1u) / b;
}

// Compute minimum scratch bytes needed for MoeWorkspace matching moe.hpp::moe_workspace_plan
// (kept pure-CPU here so plan_engine_memory works without CUDA headers).
inline size_t estimate_moe_workspace_bytes(size_t max_m, size_t tile_m = 16u) noexcept {
    if (max_m == 0) return 0;
    const size_t assignments = max_m * kActiveExperts;
    const size_t worst_padded = (assignments + kExperts * (tile_m - 1u)) / tile_m;
    const size_t max_tiles = std::min(assignments, worst_padded);
    size_t cur = 0;
    auto bump = [&](size_t bytes) {
        cur = round_up_256(cur) + bytes;
    };
    bump(max_m * kExperts * 2u);            // router_scores BF16
    bump(assignments * sizeof(int32_t));    // top_ids
    bump(assignments * sizeof(float));      // top_weights
    bump(max_m * sizeof(float));            // margins
    bump(max_m * kHidden);                  // a1_q FP8
    bump(max_m * (kHidden / 128u) * 4u);    // a1_scales FP32
    bump(assignments * kExpertIntermediate); // a2_q FP8
    bump(assignments * (kExpertIntermediate / 128u) * 4u); // a2_scales FP32
    bump(kExperts * sizeof(int32_t));       // expert_counts
    bump((kExperts + 1u) * sizeof(int32_t)); // expert_offsets
    bump(kExperts * sizeof(int32_t));       // expert_cursors
    bump(2u * sizeof(int32_t));             // num_tiles (two 16-row groups)
    bump(max_tiles * 12u);                  // MoeTile {int, int, int}
    bump(assignments * sizeof(int32_t));    // sorted_tok_ids
    bump(assignments * sizeof(float));      // sorted_weights
    bump(assignments * sizeof(int32_t));    // inverse_map
    // Deduplicated decode and verify preserve FP32 expert outputs through reduction.
    bump(std::max(assignments * kHidden * 2u,
                  std::min<size_t>(max_m, 32u) * kActiveExperts * kHidden * sizeof(float)));
    bump(max_m * kExpertGateUpRows * 2u);   // shared_up BF16
    bump(max_m * kExpertIntermediate * 2u); // shared_act BF16
    return round_up_256(cur);
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// ABI-matched launcher declarations for hc.cu, gemm.cu, gdn.cu, qsa.cu.
// Kept inline here to avoid symbol name collisions between weights.hpp and hc/gdn/qsa headers
// 保留在此处以避免 weights.hpp 与 hc/gdn/qsa 头文件之间的符号重名，无需修改这些已有头文件。
struct GdnConvStateDesc {
    __nv_bfloat16* data = nullptr;
    std::int64_t slot_stride = static_cast<std::int64_t>(8192u * 3u);
    std::int64_t ch_stride = 3;
    std::int64_t tap_stride = 1;
};

struct GdnRecurrentStateDesc {
    float* data = nullptr;
    std::int64_t slot_stride = static_cast<std::int64_t>(32u * 128u * 128u);
};

struct GdnPrefillWorkspace {
    __nv_bfloat16* q = nullptr;
    __nv_bfloat16* k = nullptr;
    __nv_bfloat16* v = nullptr;
    float* g = nullptr;
    float* beta = nullptr;
    __nv_bfloat16* core = nullptr;
};

struct GdnDecodeFusedScratch {
    static constexpr int kVSplits = kEngineGdnDecodeVSplits;
    float* core_fp32 = nullptr;
    float* partial_sq = nullptr;
    std::int32_t* done_count = nullptr;
};

// Mirrors of gdn.hpp verify_multistep sizing helpers (kGdnMaxVerifySteps = 8).
inline constexpr int kEngineGdnMaxVerifySteps = 8;

constexpr std::size_t engine_gdn_verify_core_fp32_elems(int steps, int batch_size) noexcept {
    const std::size_t s = static_cast<std::size_t>(steps > 0 ? steps : 0);
    const std::size_t b = static_cast<std::size_t>(batch_size > 0 ? batch_size : 0);
    return s * b * kGdnHeads * 128u;
}

constexpr std::size_t engine_gdn_verify_partial_sq_elems(int steps, int batch_size) noexcept {
    const std::size_t s = static_cast<std::size_t>(steps > 0 ? steps : 0);
    const std::size_t b = static_cast<std::size_t>(batch_size > 0 ? batch_size : 0);
    return s * b * kGdnHeads * static_cast<std::size_t>(GdnDecodeFusedScratch::kVSplits);
}

constexpr std::size_t engine_gdn_verify_done_count_elems(int batch_size) noexcept {
    const std::size_t b = static_cast<std::size_t>(batch_size > 0 ? batch_size : 0);
    return b * kGdnHeads;
}

struct GdnCpWorkspace {
    float* G = nullptr;
    float* dH = nullptr;
    float* U_tmp = nullptr;
    float* W_tmp = nullptr;
    float* Q_eff = nullptr;
    float* O_local = nullptr;
};

// Layout-identical mirror of gdn.hpp::GdnLayerWeights (used with exact Itanium ABI asm alias).
struct GdnKernelWeightsMirror {
    const __nv_bfloat16* conv_weight = nullptr;
    const __nv_bfloat16* a_log = nullptr;
    const __nv_bfloat16* dt_bias = nullptr;
    const __nv_bfloat16* norm_weight = nullptr;
};
static_assert(sizeof(GdnKernelWeightsMirror) == 4u * sizeof(void*));
static_assert(offsetof(GdnKernelWeightsMirror, norm_weight) == 3u * sizeof(void*));

struct QsaPrepareParams {
    const void* qkv = nullptr;
    const void* index_qk = nullptr;
    const int64_t* positions = nullptr;
    const int32_t* seq_ids = nullptr;
    const int32_t* cu_seqlens_q = nullptr;
    const int32_t* seq_lens = nullptr;
    const int32_t* block_table = nullptr;
    const void* rope_table = nullptr;
    const void* q_norm_w = nullptr;
    const void* k_norm_w = nullptr;
    const void* iq_norm_w = nullptr;
    const void* ik_norm_w = nullptr;

    void* q_out = nullptr;
    void* gate_out = nullptr;
    uint8_t* iq_out = nullptr;
    uint8_t* main_kv_cache = nullptr;
    uint8_t* index_k_cache = nullptr;
    void* raw_tail_k = nullptr;
    int64_t* raw_tail_pos = nullptr;

    int num_tokens = 0;
    int num_seqs = 0;
    int num_pages = 0;
    int max_pages = 0;
    int max_context = static_cast<int>(kMaxLength);
    int max_groups_per_seq = 1;
    float eps = 1e-6f;
    bool is_2d_mrope = false;
    int mrope_h = 11;
    int mrope_w = 10;
    int qkv_stride = static_cast<int>(kQsaQkvRows);
    int idx_stride = static_cast<int>(kQsaIdxRows);
    const int32_t* state_indices = nullptr;
    const uint8_t* has_initial_states = nullptr;
};

struct QsaPrepareVerifyMultistepParams {
    const void* qkv = nullptr;
    const void* index_qk = nullptr;
    const int64_t* positions = nullptr;
    const int32_t* final_seq_lens = nullptr;
    const int32_t* block_table = nullptr;
    const int32_t* state_indices = nullptr;
    const uint8_t* has_initial_states = nullptr;
    const void* rope_table = nullptr;
    const void* q_norm_w = nullptr;
    const void* k_norm_w = nullptr;
    const void* iq_norm_w = nullptr;
    const void* ik_norm_w = nullptr;

    void* q_out = nullptr;
    void* gate_out = nullptr;
    uint8_t* iq_out = nullptr;
    uint8_t* main_kv_cache = nullptr;
    uint8_t* index_k_cache = nullptr;
    void* raw_tail_k_pool = nullptr;
    int64_t* raw_tail_pos_pool = nullptr;

    int num_seqs = 0;
    int verify_steps = 0;
    int snap_base_slot = -1;
    int snap_stride = 0;
    int positions_stride = 0;
    int num_pages = 0;
    int max_pages = 0;
    int max_context = static_cast<int>(kMaxLength);
    float eps = 1e-6f;
    bool is_2d_mrope = false;
    int mrope_h = 11;
    int mrope_w = 10;
    int qkv_stride = static_cast<int>(kQsaQkvRows);
    int idx_stride = static_cast<int>(kQsaIdxRows);
    const int32_t* cu_seqlens_q = nullptr;
    const int32_t* seq_ids = nullptr;
    int total_tokens = 0;
};

struct QsaIndexParams {
    const uint8_t* iq = nullptr;
    const uint8_t* index_k_cache = nullptr;
    const int32_t* block_table = nullptr;
    const int32_t* seq_ids = nullptr;
    const int32_t* visible_blocks = nullptr;
    float* logits_workspace = nullptr;
    int32_t* selected_blocks = nullptr;

    int num_queries = 0;
    int num_seqs = 0;
    int num_pages = 0;
    int max_pages = 0;
    int max_visible_blocks = 0;
    int logits_stride = 0;
};

struct QsaAttnParams {
    const void* q = nullptr;
    const void* gate = nullptr;
    const uint8_t* main_kv_cache = nullptr;
    const int32_t* selected_blocks = nullptr;
    const int32_t* block_table = nullptr;
    const int32_t* seq_ids = nullptr;
    const int32_t* positions = nullptr;
    void* out = nullptr;

    float* partial_acc = nullptr;
    float* partial_m = nullptr;
    float* partial_l = nullptr;

    int num_queries = 0;
    int num_seqs = 0;
    int num_pages = 0;
    int max_pages = 0;
    int split_k = 1;
    float sm_scale = 0.0625f;
};

// hc.cu launchers
void launch_grouped_gemma_rmsnorm(
    const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* y,
    int num_tokens, int stride_x, int stride_y, int dim, int num_groups,
    bool weight_shared, float eps, cudaStream_t stream);

void launch_hc_combine(
    const __nv_bfloat16* residual, const __nv_bfloat16* routed,
    const __nv_bfloat16* shared, const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* injection, __nv_bfloat16* out,
    int num_tokens, int stride_res, int stride_routed, int stride_shared,
    int stride_inj, int stride_out, int hc_dim, int hc_count, cudaStream_t stream);

void launch_hc_combine_norm(
    const __nv_bfloat16* residual, const __nv_bfloat16* routed,
    const __nv_bfloat16* shared, const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* injection, const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out_residual, __nv_bfloat16* out_norm,
    int num_tokens, int stride_res, int stride_routed, int stride_shared,
    int stride_inj, int stride_out, int stride_norm, int hc_dim, int hc_count,
    bool weight_shared, float eps, cudaStream_t stream);

void launch_hc_combine_norm_down_fused(
    const __nv_bfloat16* residual, const __nv_bfloat16* routed,
    const __nv_bfloat16* shared, const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* injection, const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* down_weight,
    __nv_bfloat16* out_residual, __nv_bfloat16* out_norm, __nv_bfloat16* out_packed,
    int num_tokens, int out_rows,
    int stride_res, int stride_routed, int stride_shared, int stride_inj,
    int stride_out, int stride_norm, int stride_packed,
    int hc_dim, int hc_count, bool weight_shared, float eps, cudaStream_t stream);

void launch_hc_silu(
    const __nv_bfloat16* x, __nv_bfloat16* y,
    int num_tokens, int stride_x, int stride_y, int dim, int hc_count,
    cudaStream_t stream);

void launch_hc_gate_mix(
    const __nv_bfloat16* x, const __nv_bfloat16* gate, __nv_bfloat16* y,
    int num_tokens, int stride_x, int stride_gate, int stride_y,
    int hc_dim, int hc_count, cudaStream_t stream);

void launch_hc_silu_up_gate_mix_fused(
    const __nv_bfloat16* hc_packed, const __nv_bfloat16* up_weight,
    const __nv_bfloat16* hc_norm, __nv_bfloat16* out,
    int num_tokens, int stride_packed, int stride_norm, int stride_out,
    int hc_dim, int hc_count, int hc_rank, cudaStream_t stream);

void launch_ple_fp8_dequant_scale(
    const uint8_t* raw_fp8, const __nv_bfloat16* scale, __nv_bfloat16* out,
    int num_tokens, int width, cudaStream_t stream);

void launch_ple_gate(
    const __nv_bfloat16* key, const __nv_bfloat16* value, const __nv_bfloat16* hidden,
    const __nv_bfloat16* norm_key_w, const __nv_bfloat16* norm_qry_w,
    const __nv_bfloat16* norm_conv_w, __nv_bfloat16* gated, __nv_bfloat16* normed,
    int num_tokens, int stride_key, int stride_value, int h, int hc_count,
    float eps, cudaStream_t stream);

void launch_ple_dilated_conv_decode(
    const __nv_bfloat16* normed_x, __nv_bfloat16* conv_state,
    const __nv_bfloat16* conv_weights, __nv_bfloat16* gated_residual,
    const __nv_bfloat16* outer_residual, const int32_t* state_indices,
    const uint8_t* has_initial_states, int num_reqs,
    int64_t state_slot_stride, int64_t state_time_stride, int64_t state_chan_stride,
    int channels, int kernel_size, int dilation, int null_state_id, cudaStream_t stream);

void launch_ple_dilated_conv_prefill(
    const __nv_bfloat16* normed_x, __nv_bfloat16* conv_state,
    const __nv_bfloat16* conv_weights, __nv_bfloat16* gated_residual,
    const __nv_bfloat16* outer_residual, const int32_t* state_indices,
    const int32_t* query_start_loc, const uint8_t* has_initial_states,
    int total_tokens, int num_reqs,
    int64_t state_slot_stride, int64_t state_time_stride, int64_t state_chan_stride,
    int channels, int kernel_size, int dilation, int null_state_id, cudaStream_t stream);

void launch_hc_combine_norm_pdl(
    const __nv_bfloat16* residual, const __nv_bfloat16* routed,
    const __nv_bfloat16* shared, const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* injection, const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out_residual, __nv_bfloat16* out_norm,
    int num_tokens, int stride_res, int stride_routed, int stride_shared,
    int stride_inj, int stride_out, int stride_norm, int hc_dim, int hc_count,
    bool weight_shared, float eps, cudaStream_t stream,
    bool pdl_wait, bool pdl_trigger);

void launch_hc_combine_norm_down_fused_pdl(
    const __nv_bfloat16* residual, const __nv_bfloat16* routed,
    const __nv_bfloat16* shared, const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* injection, const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* down_weight,
    __nv_bfloat16* out_residual, __nv_bfloat16* out_norm, __nv_bfloat16* out_packed,
    int num_tokens, int out_rows,
    int stride_res, int stride_routed, int stride_shared, int stride_inj,
    int stride_out, int stride_norm, int stride_packed,
    int hc_dim, int hc_count, bool weight_shared, float eps, cudaStream_t stream,
    bool pdl_wait, bool pdl_trigger);

void launch_hc_silu_up_gate_mix_fused_pdl(
    const __nv_bfloat16* hc_packed, const __nv_bfloat16* up_weight,
    const __nv_bfloat16* hc_norm, __nv_bfloat16* out,
    int num_tokens, int stride_packed, int stride_norm, int stride_out,
    int hc_dim, int hc_count, int hc_rank, cudaStream_t stream,
    bool pdl_wait, bool pdl_trigger,
    __nv_bfloat16* aux_capture_out = nullptr,
    int aux_capture_stride = 0);

void launch_ple_gate_pdl(
    const __nv_bfloat16* key, const __nv_bfloat16* value, const __nv_bfloat16* hidden,
    const __nv_bfloat16* norm_key_w, const __nv_bfloat16* norm_qry_w,
    const __nv_bfloat16* norm_conv_w, __nv_bfloat16* gated, __nv_bfloat16* normed,
    int num_tokens, int stride_key, int stride_value, int h, int hc_count,
    float eps, cudaStream_t stream, bool pdl_wait, bool pdl_trigger);

void launch_ple_dilated_conv_decode_pdl(
    const __nv_bfloat16* normed_x, __nv_bfloat16* conv_state,
    const __nv_bfloat16* conv_weights, __nv_bfloat16* gated_residual,
    const __nv_bfloat16* outer_residual, const int32_t* state_indices,
    const uint8_t* has_initial_states, int num_reqs,
    int64_t state_slot_stride, int64_t state_time_stride, int64_t state_chan_stride,
    int channels, int kernel_size, int dilation, int null_state_id, cudaStream_t stream,
    bool pdl_wait, bool pdl_trigger);

// gemm.cu launchers
bool warmup_gemm_bf16_lt(
    int m, int n, int k, size_t workspace_bytes, cudaStream_t stream);

void gemm_bf16(
    cublasHandle_t blas, const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    int m, int n, int k, void* fp32_workspace, size_t workspace_bytes,
    cudaStream_t stream, int num_sms);

void gemm_bf16_pdl(
    cublasHandle_t blas, const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    int m, int n, int k, void* fp32_workspace, size_t workspace_bytes,
    cudaStream_t stream, int num_sms);

void gemm_bf16_pdl(
    cublasHandle_t blas, const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    int m, int n, int k, void* fp32_workspace, size_t workspace_bytes,
    cudaStream_t stream, bool pdl_wait, bool pdl_trigger, int num_sms);

void launch_lm_head_greedy_argmax_batched(
    const __nv_bfloat16* x, const __nv_bfloat16* w, int32_t* out_token_ids,
    void* workspace, size_t workspace_bytes, int m, int n, int k,
    cudaStream_t stream, int num_sms);

void launch_lm_head_greedy_argmax(
    const __nv_bfloat16* x, const __nv_bfloat16* w, int32_t* out_token_id,
    void* workspace, size_t workspace_bytes, int n, int k,
    cudaStream_t stream, int num_sms);

void launch_lm_head_topk_bf16_batched(
    const __nv_bfloat16* x, const __nv_bfloat16* w,
    float* out_vals, int32_t* out_ids,
    void* workspace, size_t workspace_bytes,
    int m, int n, int k, int top_k,
    cudaStream_t stream, int num_sms);

// gdn.cu launchers (exact mangled symbols verified against gdn.cu compilation).
void launch_gdn_conv1d_decode(
    const __nv_bfloat16* qkv, const __nv_bfloat16* conv_weight,
    GdnConvStateDesc conv_state, const std::int32_t* state_indices,
    __nv_bfloat16* out_conv_qkv, int batch_size, cudaStream_t stream,
    std::int64_t qkv_stride);

void launch_gdn_conv1d_verify_multistep(
    const __nv_bfloat16* qkv, const __nv_bfloat16* conv_weight,
    GdnConvStateDesc conv_state, const std::int32_t* state_indices,
    __nv_bfloat16* out_conv_qkv, int steps, int batch_size,
    cudaStream_t stream, int snap_base_slot, int snap_batch_stride,
    std::int64_t qkv_stride, std::int64_t out_stride);

void gdn_bridge_recurrent_decode_fused_norm_pdl(
    const __nv_bfloat16* mixed_qkv, const __nv_bfloat16* z, const __nv_bfloat16* ba,
    const GdnKernelWeightsMirror& weights, GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices, const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated, int batch_size, cudaStream_t stream,
    std::int64_t z_row_stride, std::int64_t ba_stride,
    float scale, float eps, bool use_qk_l2norm, bool pdl_wait)
    asm("_ZN2q46engine38launch_gdn_recurrent_decode_fused_normEPK13__nv_bfloat16S3_S3_RKNS0_15GdnLayerWeightsENS0_21GdnRecurrentStateDescEPKiRKNS0_21GdnDecodeFusedScratchEPS1_iP11CUstream_stllffbb");

void gdn_bridge_recurrent_verify_multistep_pdl(
    const __nv_bfloat16* mixed_qkv, const __nv_bfloat16* z, const __nv_bfloat16* ba,
    const GdnKernelWeightsMirror& weights, GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices, const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated, int steps, int batch_size, cudaStream_t stream,
    int snap_base_slot, int snap_batch_stride,
    std::int64_t mixed_qkv_stride, std::int64_t z_row_stride, std::int64_t ba_stride,
    float scale, float eps, bool use_qk_l2norm, bool pdl_wait)
    asm("_ZN2q46engine37launch_gdn_recurrent_verify_multistepEPK13__nv_bfloat16S3_S3_RKNS0_15GdnLayerWeightsENS0_21GdnRecurrentStateDescEPKiRKNS0_21GdnDecodeFusedScratchEPS1_iiP11CUstream_stiilllffbb");

void gdn_bridge_recurrent_verify_multistep_mapped_pdl(
    const __nv_bfloat16* mixed_qkv, const __nv_bfloat16* z, const __nv_bfloat16* ba,
    const GdnKernelWeightsMirror& weights, GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices, const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch, __nv_bfloat16* out_gated,
    int steps, int batch_size, cudaStream_t stream,
    int snap_base_slot, int snap_batch_stride,
    std::int64_t mixed_qkv_stride, std::int64_t z_row_stride, std::int64_t ba_stride,
    float scale, float eps, bool use_qk_l2norm, bool pdl_wait)
    asm("_ZN2q46engine44launch_gdn_recurrent_verify_multistep_mappedEPK13__nv_bfloat16S3_S3_RKNS0_15GdnLayerWeightsENS0_21GdnRecurrentStateDescEPKiS9_RKNS0_21GdnDecodeFusedScratchEPS1_iiP11CUstream_stiilllffbb");

void gdn_bridge_recurrent_verify_multistep_pdl_stride2(
    const __nv_bfloat16* mixed_qkv, const __nv_bfloat16* z, const __nv_bfloat16* ba,
    const GdnKernelWeightsMirror& weights, GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices, const GdnDecodeFusedScratch& scratch,
    __nv_bfloat16* out_gated, int steps, int batch_size, cudaStream_t stream,
    int snap_base_slot, int snap_batch_stride,
    std::int64_t mixed_qkv_stride, std::int64_t z_row_stride, std::int64_t ba_stride,
    float scale, float eps, bool use_qk_l2norm, bool pdl_wait, bool stride2_snapshots)
    asm("_ZN2q46engine37launch_gdn_recurrent_verify_multistepEPK13__nv_bfloat16S3_S3_RKNS0_15GdnLayerWeightsENS0_21GdnRecurrentStateDescEPKiRKNS0_21GdnDecodeFusedScratchEPS1_iiP11CUstream_stiilllffbbb");

void gdn_bridge_recurrent_verify_multistep_mapped_pdl_stride2(
    const __nv_bfloat16* mixed_qkv, const __nv_bfloat16* z, const __nv_bfloat16* ba,
    const GdnKernelWeightsMirror& weights, GdnRecurrentStateDesc ssm_state,
    const std::int32_t* ssm_state_indices, const std::int32_t* ssm_slot_map,
    const GdnDecodeFusedScratch& scratch, __nv_bfloat16* out_gated,
    int steps, int batch_size, cudaStream_t stream,
    int snap_base_slot, int snap_batch_stride,
    std::int64_t mixed_qkv_stride, std::int64_t z_row_stride, std::int64_t ba_stride,
    float scale, float eps, bool use_qk_l2norm, bool pdl_wait, bool stride2_snapshots)
    asm("_ZN2q46engine44launch_gdn_recurrent_verify_multistep_mappedEPK13__nv_bfloat16S3_S3_RKNS0_15GdnLayerWeightsENS0_21GdnRecurrentStateDescEPKiS9_RKNS0_21GdnDecodeFusedScratchEPS1_iiP11CUstream_stiilllffbbb");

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
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const float* g, const float* beta, const float* initial_state,
    GdnRecurrentStateDesc final_state, const std::int32_t* cu_seqlens,
    const std::int32_t* cache_indices, const bool* has_initial_state,
    int num_seqs, __nv_bfloat16* out_core, cudaStream_t stream, float scale);

void launch_gdn_chunked_prefill_cp(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const float* g, const float* beta, const float* initial_state,
    GdnRecurrentStateDesc final_state, const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets, const std::int32_t* cache_indices,
    const bool* has_initial_state, int num_seqs, int total_chunks,
    const GdnCpWorkspace& cp_ws, __nv_bfloat16* out_core,
    cudaStream_t stream, float scale);

void launch_gdn_chunked_prefill_cp_fused_norm(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const float* g, const float* beta, const __nv_bfloat16* z,
    const __nv_bfloat16* norm_weight, const float* initial_state,
    GdnRecurrentStateDesc final_state, const std::int32_t* cu_seqlens,
    const std::int32_t* chunk_offsets, const std::int32_t* cache_indices,
    const bool* has_initial_state, int num_seqs, int total_chunks,
    const GdnCpWorkspace& cp_ws, __nv_bfloat16* out_core_staging,
    __nv_bfloat16* out_gated, cudaStream_t stream,
    std::int64_t z_row_stride, float scale, float eps);

void launch_gdn_conv1d_verify_multistep_pdl(
    const __nv_bfloat16* qkv, const __nv_bfloat16* conv_weight,
    GdnConvStateDesc conv_state, const std::int32_t* state_indices,
    __nv_bfloat16* out_conv_qkv, int steps, int batch_size,
    cudaStream_t stream, int snap_base_slot, int snap_batch_stride,
    std::int64_t qkv_stride, std::int64_t out_stride, bool pdl_wait,
    __nv_bfloat16* out_ba_packed = nullptr);

void launch_gdn_conv1d_verify_ragged_pdl(
    const __nv_bfloat16* qkv, const __nv_bfloat16* conv_weight,
    GdnConvStateDesc conv_state, const std::int32_t* state_indices,
    const std::int32_t* cu_seqlens_q,
    __nv_bfloat16* out_conv_qkv, int batch_size,
    cudaStream_t stream, int snap_base_slot, int snap_batch_stride,
    std::int64_t qkv_stride, std::int64_t out_stride, bool pdl_wait);

void launch_gdn_conv1d_prefill_hint(
    const __nv_bfloat16* qkv, const __nv_bfloat16* ba,
    const __nv_bfloat16* conv_weight, const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias, GdnConvStateDesc conv_state,
    const std::int32_t* cu_seqlens, const std::int32_t* cache_indices,
    const bool* has_initial_state, int num_seqs, int total_tokens_hint,
    const GdnPrefillWorkspace& ws, cudaStream_t stream,
    std::int64_t qkv_stride, std::int64_t ba_stride);

void launch_gdn_decode_fused_conv_ssm_norm(
    const __nv_bfloat16* qkvz, const __nv_bfloat16* ba,
    const __nv_bfloat16* conv_weight, const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_weight,
    GdnConvStateDesc conv_state, GdnRecurrentStateDesc ssm_state,
    const std::int32_t* conv_state_indices, const std::int32_t* ssm_state_indices,
    const GdnDecodeFusedScratch& scratch, __nv_bfloat16* out_gated,
    int batch_size, cudaStream_t stream,
    std::int64_t qkvz_stride, std::int64_t ba_stride,
    float scale, float eps, bool use_qk_l2norm, bool pdl_wait);

void launch_gdn_verify_fused_conv_ssm_norm_mapped_mode(
    const __nv_bfloat16* qkvz, const __nv_bfloat16* ba,
    const __nv_bfloat16* conv_weight, const __nv_bfloat16* a_log,
    const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_weight,
    GdnConvStateDesc conv_state, GdnRecurrentStateDesc ssm_state,
    const std::int32_t* conv_state_indices, const std::int32_t* ssm_state_indices,
    const std::int32_t* ssm_slot_map,
    __nv_bfloat16* out_conv_qkv, __nv_bfloat16* out_ba_copy, __nv_bfloat16* out_gated,
    int steps, int batch_size, cudaStream_t stream,
    int conv_snap_base_slot, int conv_snap_batch_stride,
    int ssm_snap_base_slot, int ssm_snap_batch_stride,
    std::int64_t qkvz_stride, std::int64_t out_conv_stride, std::int64_t ba_stride,
    float scale, float eps, bool use_qk_l2norm, bool pdl_wait, int snapshot_mode);

void launch_gdn_out_rmsnorm_gate(
    const __nv_bfloat16* core, const __nv_bfloat16* z,
    const __nv_bfloat16* norm_weight, __nv_bfloat16* out,
    int num_tokens, cudaStream_t stream, std::int64_t z_row_stride, float eps);

// qsa.cu launchers
void qsa_build_rope_table(void* out_rope_bf16, int max_pos, cudaStream_t stream);
void qsa_prepare(const QsaPrepareParams& params, cudaStream_t stream);
void launch_qsa_prepare_verify_multistep(const QsaPrepareVerifyMultistepParams& params, cudaStream_t stream);
void qsa_index_score(const QsaIndexParams& params, cudaStream_t stream);
void qsa_topk512(const QsaIndexParams& params, cudaStream_t stream);
void qsa_index_select(const QsaIndexParams& params, cudaStream_t stream);
void qsa_sparse_attn_decode(const QsaAttnParams& params, cudaStream_t stream);
void qsa_sparse_attn_decode(const QsaAttnParams& params, cudaStream_t stream, int reduction_rows);
void qsa_sparse_attn_prefill(const QsaAttnParams& params, cudaStream_t stream);

inline constexpr float kEngineGdnScale = 0.08838834764831845f; // 128^-0.5
inline constexpr float kEngineNormEps = 1.0e-6f;
inline constexpr float kEngineQsaScale = 0.0625f; // 256^-0.5

// Mirrors qsa.hpp::qsa_compute_prefill_max_groups_per_seq.
// Computes a tight upper bound on newly completed 4-token compression groups per
// sequence for batched QSA prefill: even with a 1..3 token tail (past_len % 4),
// appending q tokens completes at most floor((3 + q) / 4) = (q + 3) / 4 groups.
inline int qsa_compute_prefill_max_groups_per_seq(
    int total_tokens,
    int num_seqs,
    int max_prefill_seq_len_hint,
    std::span<const int32_t> host_cu_seqlens_q) noexcept {
    if (total_tokens <= 0) return 1;
    if (num_seqs > 0 &&
        host_cu_seqlens_q.size() >= static_cast<size_t>(num_seqs) + 1u &&
        host_cu_seqlens_q[0] == 0 &&
        host_cu_seqlens_q[static_cast<size_t>(num_seqs)] == total_tokens) {
        int max_len = 0;
        bool monotonic = true;
        for (int i = 0; i < num_seqs; ++i) {
            const int32_t start = host_cu_seqlens_q[static_cast<size_t>(i)];
            const int32_t end = host_cu_seqlens_q[static_cast<size_t>(i) + 1u];
            if (end < start) {
                monotonic = false;
                break;
            }
            const int len = static_cast<int>(end - start);
            if (len > max_len) max_len = len;
        }
        if (monotonic) {
            return std::max(1, (max_len + 3) / 4);
        }
    }
    if (max_prefill_seq_len_hint > 0 && max_prefill_seq_len_hint <= total_tokens) {
        return std::max(1, (max_prefill_seq_len_hint + 3) / 4);
    }
    return std::max(1, (total_tokens + 3) / 4);
}

// Mirrors qsa.hpp::qsa_default_split_k and qsa_effective_split_k (2 KV heads).
// Dynamically queries device SM count (returns identical values on 188-SM SM120).
inline int default_qsa_split_k(int num_queries) noexcept {
    if (num_queries <= 0) return 1;
    const int num_sms = q4_get_device_sm_count();
    if (num_queries == 1) return std::max(1, num_sms / 2);
    if (num_queries == 2) return std::max(1, num_sms / 4);
    if (num_queries == 3) return std::max(1, num_sms / 6);
    if (num_queries == 4) return std::max(1, (num_sms + 4) / 8);
    if (num_queries == 5) return std::max(1, num_sms / 10);
    if (num_queries == 6) return std::max(1, num_sms / 12);
    if (num_queries == 7) return std::max(1, num_sms / 14);
    if (num_queries == 8) return std::max(1, (num_sms + 4) / 16);
    if (num_queries < 16) return std::max(1, num_sms / (num_queries * 2));
    if (num_queries == 16) return std::max(1, (num_sms + 4) / 32);
    if (num_queries < 32) {
        const int w = num_sms / (num_queries * 2);
        return w > 3 ? w : 3;
    }
    if (num_queries == 32) return 3;
    if (num_queries <= 64) return 2;
    return 1;
}

inline int effective_qsa_split_k(int num_queries, int max_split_k) noexcept {
    if (num_queries <= 0 || max_split_k <= 1) return 1;
    int eff = max_split_k;
    if (num_queries == 1 && eff > 65) {
        return 65;
    }
    const int num_sms = q4_get_device_sm_count();
    const int max_1wave_sk = num_sms / (num_queries * 2);
    if (eff > max_1wave_sk && max_1wave_sk >= 2 &&
        num_queries * 2 * eff <= 224) {
        eff = max_1wave_sk;
    }
    if (eff >= 12 && eff <= 47) {
        const int cur_tiles = (((512 + eff - 1) / eff) + 3) / 4;
        const int min_sk_same_tiles = (512 + (cur_tiles * 4) - 1) / (cur_tiles * 4);
        if (min_sk_same_tiles >= 12 && min_sk_same_tiles < eff) {
            eff = min_sk_same_tiles;
        }
    }
    return eff;
}

inline size_t gdn_layer_to_slot(size_t layer) noexcept {
    // Every 4th layer (3,7,11,...,39) is QSA; preceding 3 of each group are GDN.
    return (layer / 4u) * 3u + (layer % 4u);
}

inline size_t qsa_layer_to_slot(size_t layer) noexcept {
    return layer / 4u;
}

// Called after the final QSA prepare. The worker captures DFlash features
// up through layer 36, before any remaining work in the last layer.
inline bool prefill_outputs_ready(const EngineForwardInputs& in,
                                  const EngineForwardOutputs& out,
                                  const q4::BF16* prefill_aux) noexcept {
    if (in.num_decode_seqs != 0 || in.num_emit_seqs != 0 || in.tree_verify ||
        out.all_token_outputs || out.out_multi_hidden || out.out_token_ids ||
        out.out_logits || out.out_topk_vals || out.out_topk_ids || out.topk_k != 0 ||
        out.out_prompt_hidden || !out.packed_prompt_rows.empty()) {
        return false;
    }
    if (!out.out_dflash_aux) return true;

    // A single sequence captures its suffix, a packed batch all rows.
    constexpr int window = static_cast<int>(kEngineDFlash2SlidingWindow);
    return out.out_dflash_aux == prefill_aux && out.dflash_aux_max_rows == 0 &&
           (in.num_seqs == 1 || in.total_tokens <= window) &&
           out.dflash_aux_row_offset == std::max(0, in.total_tokens - window);
}

inline bool read_dflash_precommit_env() noexcept {
    const char* v = std::getenv("Q4_DFLASH_PRECOMMIT");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

// Q4_DFLASH_OVERLAP_ROLLBACK:
//   0 = off (serial rollback inside verify graph)
//   1 = B=1 linear and tree overlap (default)
//   2 = all batch sizes (B=1..8)
inline int read_dflash_overlap_rollback_mode_env() noexcept {
    const char* v = std::getenv("Q4_DFLASH_OVERLAP_ROLLBACK");
    if (v == nullptr || v[0] == '\0') return 1;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] == '2' && v[1] == '\0') return 2;
    return 1;
}

inline bool read_dflash_async_fallback_commit_env() noexcept {
    const char* v = std::getenv("Q4_DFLASH_ASYNC_FALLBACK_COMMIT");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}


#if defined(__CUDACC__)

namespace detail {

// 256 位宽流式读取（绕过一级缓存，二级缓存读取后不长期驻留，避免非一致性读取）。
__device__ __forceinline__ void state_copy_ld_na_ef_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// 256 位宽写回存储，使恢复后的常驻状态留在二级缓存中。
__device__ __forceinline__ void state_copy_st_wb_v8(void* ptr, const uint4& a, const uint4& b) {
    asm volatile(
        "st.global.wb.v8.b32 [%0], "
        "{%1, %2, %3, %4, %5, %6, %7, %8};\n"
        :: "l"(ptr),
           "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
           "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w));
}

} // namespace detail

// 一致性一级/二级缓存全局读取（避免在可变缓冲区上使用非一致性只读纹理缓存）。
__device__ __forceinline__ uint8_t eng_ld_ca_u8(const uint8_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.ca.u8 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ int32_t eng_ld_ca_s32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.ca.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int64_t eng_ld_ca_s64(const int64_t* ptr) {
    int64_t v;
    asm volatile("ld.global.ca.s64 %0, [%1];\n" : "=l"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint64_t eng_ld_ca_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.global.ca.u64 %0, [%1];\n" : "=l"(v) : "l"(ptr));
    return v;
}

struct alignas(32) eng_u32x8 {
    uint32_t x[8];
};

__device__ __forceinline__ eng_u32x8 eng_ld_en_v8(const void* ptr) {
    eng_u32x8 v;
    asm("ld.global.L1::evict_normal.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
          "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void eng_st_wb_v8(void* ptr, const eng_u32x8& v) {
    asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr),
                    "r"(v.x[0]), "r"(v.x[1]), "r"(v.x[2]), "r"(v.x[3]),
                    "r"(v.x[4]), "r"(v.x[5]), "r"(v.x[6]), "r"(v.x[7])
                 : "memory");
}

__device__ __forceinline__ uint4 eng_ld_ca_uint4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ int64_t eng_ple_fast_rem_nonneg(
    int64_t key, uint64_t d, uint64_t m_lo, uint64_t neg_bias, int32_t shift) {
    if (d == 1ull) return 0;
    const uint64_t u = static_cast<uint64_t>(key);
    const uint64_t t = __umul64hi(u, m_lo);
    const uint64_t q = (t + ((u - t) >> 1)) >> shift;
    uint64_t r = u - q * d;
    if (key < 0) {
        r += neg_bias;
        if (r >= d) r -= d;
    }
    return static_cast<int64_t>(r);
}

#endif // defined(__CUDACC__)

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
