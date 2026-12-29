#pragma once

#include "engine/core/dtype.hpp"
#include "engine/models/hy41/config.hpp"
#include "engine/ops/gemm.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine::hy41 {

// -----------------------------------------------------------------------------
// MLA Attention, 3D M-RoPE, and IndexPool constants
// -----------------------------------------------------------------------------
inline constexpr int kMlaKvFp8GroupSize = static_cast<int>(Hy41Config::kFp8BlockSize); // 128
inline constexpr int kMlaKvFp8ScaleGroups =
    static_cast<int>(Hy41Config::kKvLoraRank / Hy41Config::kFp8BlockSize); // 4
inline constexpr float kMlaKvFp8Max = 448.0f;
inline constexpr float kMlaSoftmaxScale = 0.0625f; // 1 / sqrt(256)
inline constexpr int kMlaKvBProjHeadStride =
    static_cast<int>(Hy41Config::kQkNopeHeadDim + Hy41Config::kVHeadDim); // 448

// Interleaved 3D M-RoPE axis selection for pair index `p` in [0, 32).
// mrope_section = {12, 10, 10}:
//   H axis (1): {1, 4, 7, 10, 13, 16, 19, 22, 25, 28}
//   W axis (2): {2, 5, 8, 11, 14, 17, 20, 23, 26, 29}
//   T axis (0): {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 31}
inline constexpr int hy41_mrope_axis_for_pair(int pair_idx) noexcept {
    if (pair_idx >= 0 && pair_idx < 30) {
        const int mod3 = pair_idx % 3;
        if (mod3 == 1) return 1;
        if (mod3 == 2) return 2;
    }
    return 0;
}

// IEEE round-to-nearest-even saturating FP32 -> FP8 E4M3FN conversion
// (matches SM120 cvt.rn.satfinite.e4m3x2.f32).
inline uint8_t hy41_f32_to_fp8_e4m3fn_bits(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return 0x7Fu; // NaN
    }
    if (abs_bits >= 0x43E00000u) { // >= 448.0f (including +Inf)
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (abs_bits == 0u) {
        return sign;
    }
    const int exp_f = static_cast<int>((abs_bits >> 23) & 0xFFu) - 127;
    const uint32_t frac = abs_bits & 0x7FFFFFu;
    if (exp_f < -6) {
        const int shift = 14 - exp_f;
        if (shift > 24) {
            return sign;
        }
        const uint32_t mant24 = frac | 0x800000u;
        uint32_t q = mant24 >> shift;
        const uint32_t rem = mant24 & ((uint32_t{1} << shift) - 1u);
        const uint32_t half = uint32_t{1} << (shift - 1);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            ++q;
        }
        if (q >= 8u) {
            return static_cast<uint8_t>(sign | 0x08u);
        }
        return static_cast<uint8_t>(sign | q);
    }
    uint32_t q = frac >> 20;
    const uint32_t rem = frac & 0xFFFFFu;
    constexpr uint32_t kHalf = 0x80000u;
    if (rem > kHalf || (rem == kHalf && (q & 1u) != 0u)) {
        ++q;
    }
    int e4 = exp_f + 7;
    if (q >= 8u) {
        q = 0u;
        ++e4;
    }
    if (e4 > 15 || (e4 == 15 && q >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | q);
}

// Workspace size helpers (256-byte aligned).
inline constexpr size_t kHy41DefaultIndexPoolScoreCapBytes = size_t{32} << 20;
inline constexpr size_t kHy41LongCtxIndexPoolScoreCapBytes = size_t{128} << 20;
inline constexpr size_t kHy41MaxIndexPoolScoreCapBytes = size_t{256} << 20;
inline constexpr size_t kHy41MinIndexPoolScoreCapMiB = 32;
inline constexpr size_t kHy41MaxIndexPoolScoreCapMiB = 256;
// Up to 32768 groups (128K context), a 32 MiB score buffer stays hot in the 96 MiB SM120 L2 cache.
// Above 32768 groups (170K..1M context), a 128 MiB score buffer cuts IndexPool scoring rounds by 4x
// while staying within the default scratch arena.
inline constexpr size_t kHy41AdaptiveScoreCapGroupThreshold = 32768u;

inline size_t hy41_indexpool_scores_workspace_bytes(int num_queries, int num_groups) noexcept {
    if (num_queries <= 0 || num_groups <= 0) {
        return 0;
    }
    const size_t raw = static_cast<size_t>(num_queries) * static_cast<size_t>(num_groups) * sizeof(float);
    return align_up_bytes(raw, kGemvWorkspaceAlign);
}

inline std::optional<size_t> hy41_parse_env_indexpool_score_cap_mib() noexcept {
    const char* env = std::getenv("Q4_HY41_INDEXPOOL_SCORE_CAP_MIB");
    if (env == nullptr || env[0] == '\0') {
        return std::nullopt;
    }
    const char* p = env;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
        ++p;
    }
    if (*p < '0' || *p > '9') {
        return std::nullopt;
    }
    size_t mib = 0u;
    while (*p >= '0' && *p <= '9') {
        const size_t digit = static_cast<size_t>(*p - '0');
        if (mib > (std::numeric_limits<size_t>::max() - digit) / 10u) {
            return std::nullopt;
        }
        mib = mib * 10u + digit;
        ++p;
    }
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') {
        ++p;
    }
    if (*p != '\0') {
        return std::nullopt;
    }
    if (mib < kHy41MinIndexPoolScoreCapMiB || mib > kHy41MaxIndexPoolScoreCapMiB) {
        return std::nullopt;
    }
    return mib;
}

inline bool hy41_indexpool_score_cap_is_explicit() noexcept {
    return hy41_parse_env_indexpool_score_cap_mib().has_value();
}

inline size_t hy41_resolve_prefill_indexpool_score_cap_bytes(
    std::optional<size_t> override_mib = std::nullopt) noexcept {
    auto clamp_or_default = [](size_t mib) noexcept -> size_t {
        if (mib < kHy41MinIndexPoolScoreCapMiB || mib > kHy41MaxIndexPoolScoreCapMiB) {
            return kHy41DefaultIndexPoolScoreCapBytes;
        }
        return mib << 20;
    };
    if (override_mib.has_value()) {
        return clamp_or_default(*override_mib);
    }
    const auto parsed = hy41_parse_env_indexpool_score_cap_mib();
    if (!parsed.has_value()) {
        return kHy41DefaultIndexPoolScoreCapBytes;
    }
    return *parsed << 20;
}

// Selects the effective score buffer cap for a given group count:
// - Explicit overrides are honored unchanged.
// - At <= 32768 groups (<= 128K context), caps at 32 MiB so scores stay L2-resident.
// - Above 32768 groups (> 128K context), allows up to at least 128 MiB (within configured_cap_bytes
//   or the long-context cap) to reduce multi-round scoring overhead.
inline size_t hy41_effective_prefill_score_cap_bytes(
    size_t num_groups,
    size_t configured_cap_bytes,
    bool explicit_override = hy41_indexpool_score_cap_is_explicit()) noexcept {
    if (explicit_override) {
        return configured_cap_bytes;
    }
    if (num_groups <= kHy41AdaptiveScoreCapGroupThreshold) {
        return std::min(configured_cap_bytes, kHy41DefaultIndexPoolScoreCapBytes);
    }
    return std::max(configured_cap_bytes, kHy41LongCtxIndexPoolScoreCapBytes);
}

struct Hy41IndexPoolWorkspacePlan {
    size_t row_bytes = 0;
    size_t cap_bytes = 0;
    size_t workspace_bytes = 0;
    size_t max_q_chunk = 0;
    size_t num_rounds = 0;
};

inline Hy41IndexPoolWorkspacePlan hy41_plan_indexpool_scores_workspace(
    size_t num_queries,
    size_t num_groups,
    size_t cap_bytes = kHy41DefaultIndexPoolScoreCapBytes) noexcept {
    Hy41IndexPoolWorkspacePlan plan{};
    plan.cap_bytes = cap_bytes;
    if (num_queries == 0u || num_groups == 0u) {
        return plan;
    }
    const size_t row_bytes = num_groups * sizeof(float);
    const size_t min_row_ws = align_up_bytes(row_bytes, kGemvWorkspaceAlign);
    const size_t full_ws = align_up_bytes(num_queries * row_bytes, kGemvWorkspaceAlign);
    const size_t effective_cap = std::max(cap_bytes, min_row_ws);
    const size_t workspace_bytes = std::min(effective_cap, std::max(min_row_ws, full_ws));
    const size_t max_q_chunk =
        (row_bytes > 0u)
            ? std::max<size_t>(1u, std::min<size_t>(num_queries, workspace_bytes / row_bytes))
            : num_queries;
    const size_t num_rounds = (num_queries + max_q_chunk - 1u) / max_q_chunk;

    plan.row_bytes = row_bytes;
    plan.cap_bytes = effective_cap;
    plan.workspace_bytes = workspace_bytes;
    plan.max_q_chunk = max_q_chunk;
    plan.num_rounds = num_rounds;
    return plan;
}

inline size_t hy41_mla_expand_gather_bytes(int kv_len) noexcept {
    if (kv_len <= 0) {
        return 0;
    }
    const size_t c_bytes = align_up_bytes(
        static_cast<size_t>(kv_len) * Hy41Config::kKvLoraRank * sizeof(uint16_t),
        kGemvWorkspaceAlign);
    const size_t rope_bytes = align_up_bytes(
        static_cast<size_t>(kv_len) * Hy41Config::kQkRopeHeadDim * sizeof(uint16_t),
        kGemvWorkspaceAlign);
    return c_bytes + rope_bytes;
}

// Shared Split-KV planner for FlashMLA absorbed decode.
// Keeps short contexts (<= 32 tokens) and wide batches (num_queries >= 16 or base_ctas >= 128)
// at split_k = 1, while giving small decode grids (B=1..8) enough parallel KV splits to
// saturate SMs even at kv_len = 64..256.
inline int hy41_mla_compute_split_k(
    int num_queries,
    int num_heads,
    int max_visible_len,
    int num_sms = kSm120DefaultSms) noexcept {
    if (num_queries <= 0 || num_heads <= 0 || max_visible_len <= 0 || num_queries >= 16) {
        return 1;
    }
    const int head_groups = (num_heads + 15) / 16;
    const int base_ctas = num_queries * head_groups;
    const int num_tiles = (max_visible_len + 15) / 16;
    const int target_ctas = std::max(1, num_sms);
    if (num_tiles <= 2 || base_ctas >= target_ctas || base_ctas >= 128) {
        return 1;
    }
    // For tiny single/two-request grids at short context (<= 256 tokens), allow 1 KV tile
    // (16 tokens) per split so all 188 SMs can share the work; otherwise require at least
    // 2 tiles (32 tokens) for small grids (< 64 CTAs) and 4 tiles (64 tokens) for larger grids.
    int min_tiles_per_split = 4;
    if (base_ctas <= 4 && num_tiles >= 4 && num_tiles <= 16) {
        min_tiles_per_split = 1;
    } else if (base_ctas < 64) {
        min_tiles_per_split = 2;
    }
    const int max_useful_splits = std::max(1, num_tiles / min_tiles_per_split);
    if (max_useful_splits <= 1) {
        return 1;
    }
    int split_k = std::min(max_useful_splits, (target_ctas + base_ctas - 1) / base_ctas);
    return std::min(split_k, 256);
}

// Workspace size helper for Split-KV FlashMLA absorbed decode partials (256-byte aligned).
inline size_t hy41_mla_split_kv_workspace_bytes(
    int num_queries,
    int num_heads,
    int max_kv_len,
    int num_sms = kSm120DefaultSms) noexcept {
    const int split_k = hy41_mla_compute_split_k(num_queries, num_heads, max_kv_len, num_sms);
    if (split_k <= 1) {
        return 0;
    }
    const size_t total_partials =
        static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) *
        static_cast<size_t>(split_k);
    const size_t o_bytes = align_up_bytes(
        total_partials * Hy41Config::kKvLoraRank * sizeof(float), kGemvWorkspaceAlign);
    const size_t ml_bytes = align_up_bytes(total_partials * sizeof(float), kGemvWorkspaceAlign);
    return o_bytes + 2u * ml_bytes;
}

// -----------------------------------------------------------------------------
// Non-owning compressed MLA KV Cache views (contiguous or paged, BF16 or FP8)
// -----------------------------------------------------------------------------
struct Hy41KvCacheCpuView {
    Hy41KvDtype dtype = Hy41KvDtype::Bf16;
    int num_tokens = 0;

    // Used when dtype == Hy41KvDtype::Bf16: [num_physical_slots, 576] BF16 bits.
    const uint16_t* kv_bf16 = nullptr;

    // Used when dtype == Hy41KvDtype::Fp8:
    //   latent_fp8:    [num_physical_slots, 512] FP8 E4M3FN
    //   latent_scales: [num_physical_slots, 4]   FP32 (group_size = 128)
    //   k_rope_bf16:   [num_physical_slots, 64]  BF16 bits
    const uint8_t* latent_fp8 = nullptr;
    const float* latent_scales = nullptr;
    const uint16_t* k_rope_bf16 = nullptr;

    // Optional paged mapping: when non-null, logical token `t` maps to
    // physical slot `page_table[t / page_size] * page_size + (t % page_size)`.
    const int32_t* page_table = nullptr;
    int page_size = 0;

    inline int physical_slot(int logical_pos) const noexcept {
        if (page_table == nullptr || page_size <= 0) {
            return logical_pos;
        }
        const int page_idx = logical_pos / page_size;
        const int page_off = logical_pos % page_size;
        return page_table[page_idx] * page_size + page_off;
    }
};

struct Hy41KvCacheCpuMutView {
    Hy41KvDtype dtype = Hy41KvDtype::Bf16;

    uint16_t* kv_bf16 = nullptr;
    uint8_t* latent_fp8 = nullptr;
    float* latent_scales = nullptr;
    uint16_t* k_rope_bf16 = nullptr;

    const int32_t* page_table = nullptr;
    int page_size = 0;

    inline int physical_slot(int logical_pos) const noexcept {
        if (page_table == nullptr || page_size <= 0) {
            return logical_pos;
        }
        const int page_idx = logical_pos / page_size;
        const int page_off = logical_pos % page_size;
        return page_table[page_idx] * page_size + page_off;
    }
};

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
struct Hy41KvCacheDeviceView {
    Hy41KvDtype dtype = Hy41KvDtype::Bf16;
    int num_tokens = 0;

    const __nv_bfloat16* kv_bf16 = nullptr;
    const uint8_t* latent_fp8 = nullptr;
    const float* latent_scales = nullptr;
    const __nv_bfloat16* k_rope_bf16 = nullptr;

    const int32_t* page_table = nullptr;
    int page_size = 0;
};

struct Hy41KvCacheDeviceMutView {
    Hy41KvDtype dtype = Hy41KvDtype::Bf16;

    __nv_bfloat16* kv_bf16 = nullptr;
    uint8_t* latent_fp8 = nullptr;
    float* latent_scales = nullptr;
    __nv_bfloat16* k_rope_bf16 = nullptr;

    const int32_t* page_table = nullptr;
    int page_size = 0;
};

// Multi-sequence CUDA-Graph-safe read-only paged KV Cache view.
// Sequence lengths and page mappings are read on GPU so the same captured graph
// replays across varying step lengths without host-side resynchronization.
struct Hy41BatchedKvCacheDeviceView {
    Hy41KvDtype dtype = Hy41KvDtype::Bf16;

    // Shared layer storage pools (same element layout as Hy41KvCacheDeviceView).
    const __nv_bfloat16* kv_bf16 = nullptr;
    const uint8_t* latent_fp8 = nullptr;
    const float* latent_scales = nullptr;
    const __nv_bfloat16* k_rope_bf16 = nullptr;

    // Per-sequence page tables on device: [num_table_rows, max_pages_per_seq].
    const int32_t* page_tables = nullptr;
    int max_pages_per_seq = 0;
    int page_size = 0;

    // Per-sequence history length on device: [num_seqs].
    const int32_t* dev_seq_lens = nullptr;
    // Optional query-to-sequence index map: [num_queries] (nullptr defaults to seq = q).
    const int32_t* query_to_seq = nullptr;
    // Optional sequence-to-page-table-row indirection: [num_seqs] (nullptr defaults to row = seq).
    const int32_t* seq_page_table_rows = nullptr;

    int num_seqs = 0;
    // Host upper bound on max(dev_seq_lens) used only to size the Split-KV launch grid.
    int max_seq_len_bound = 0;
};

// Multi-sequence CUDA-Graph-safe mutable paged KV Cache view for batched writes.
struct Hy41BatchedKvCacheDeviceMutView {
    Hy41KvDtype dtype = Hy41KvDtype::Bf16;

    __nv_bfloat16* kv_bf16 = nullptr;
    uint8_t* latent_fp8 = nullptr;
    float* latent_scales = nullptr;
    __nv_bfloat16* k_rope_bf16 = nullptr;

    // Per-sequence page tables on device: [num_table_rows, max_pages_per_seq].
    const int32_t* page_tables = nullptr;
    int max_pages_per_seq = 0;
    int page_size = 0;

    // Optional token-to-sequence index map: [num_tokens] (nullptr defaults to seq = token).
    const int32_t* token_to_seq = nullptr;
    // Optional sequence-to-page-table-row indirection: [num_seqs] (nullptr defaults to row = seq).
    const int32_t* seq_page_table_rows = nullptr;
    // Logical KV write position on device for each token: [num_tokens].
    const int32_t* dev_write_positions = nullptr;
};

// Zero-copy paged IndexPool compressed group-key view for multi-sequence scoring.
struct Hy41PagedIndexPoolDeviceView {
    // Paged compressed group keys for one sparse layer: [num_phys_pages * groups_per_page, 128] BF16.
    const __nv_bfloat16* paged_group_keys = nullptr;
    // Per-sequence page tables on device: [num_seqs, max_pages_per_seq].
    // When nullptr, `paged_group_keys` is treated as contiguous [groups, 128].
    const int32_t* page_tables = nullptr;
    int max_pages_per_seq = 0;
    int groups_per_page = 64; // 256 tokens/page / 4 tokens/group = 64

    // Per-sequence number of complete compressed groups on device: [num_seqs].
    const int32_t* dev_num_groups = nullptr;
    // Optional query-to-sequence map: [num_queries] (nullptr defaults to seq = q).
    const int32_t* query_to_seq = nullptr;
    int num_seqs = 0;
    // Host upper bound on max(dev_num_groups) used to size scoring workspace and grid.
    int max_groups_bound = 0;
};
#endif

// -----------------------------------------------------------------------------
// Pure CPU reference implementations
// -----------------------------------------------------------------------------

// Interleaved 3D M-RoPE on [num_tokens, num_heads, head_dim], rotating
// channels [rope_offset, rope_offset + rope_dim) as adjacent even/odd pairs in FP32.
// Supports in-place operation (`out.data() == in.data()`).
// When `pos_h` or `pos_w` is empty, `pos_t` is used for all three axes (1D text RoPE).
inline void hy41_mrope_cpu(
    std::span<const uint16_t> in,
    std::span<uint16_t> out,
    std::span<const int32_t> pos_t,
    std::span<const int32_t> pos_h,
    std::span<const int32_t> pos_w,
    int num_tokens,
    int num_heads,
    int head_dim,
    int rope_offset,
    int rope_dim = static_cast<int>(Hy41Config::kQkRopeHeadDim),
    float theta = Hy41Config::kRopeThetaSparse) {
    if (num_tokens < 0 || num_heads <= 0 || head_dim <= 0 ||
        rope_dim <= 0 || (rope_dim & 1) != 0 ||
        rope_offset < 0 || rope_offset + rope_dim > head_dim) {
        throw std::invalid_argument("hy41_mrope_cpu: invalid dimensions");
    }
    const size_t total = static_cast<size_t>(num_tokens) * static_cast<size_t>(num_heads) *
                         static_cast<size_t>(head_dim);
    if (in.size() < total || out.size() < total ||
        static_cast<int>(pos_t.size()) < num_tokens) {
        throw std::invalid_argument("hy41_mrope_cpu: buffer too small");
    }
    const bool has_h = !pos_h.empty();
    const bool has_w = !pos_w.empty();
    if ((has_h && static_cast<int>(pos_h.size()) < num_tokens) ||
        (has_w && static_cast<int>(pos_w.size()) < num_tokens)) {
        throw std::invalid_argument("hy41_mrope_cpu: pos_h/pos_w buffer too small");
    }
    if (num_tokens == 0) {
        return;
    }

    const int num_pairs = rope_dim / 2;
    std::vector<float> inv_freq(static_cast<size_t>(num_pairs));
    for (int p = 0; p < num_pairs; ++p) {
        inv_freq[static_cast<size_t>(p)] = static_cast<float>(
            1.0 / std::pow(static_cast<double>(theta),
                           static_cast<double>(2 * p) / static_cast<double>(rope_dim)));
    }

    for (int t = 0; t < num_tokens; ++t) {
        const int32_t pt = pos_t[static_cast<size_t>(t)];
        const int32_t ph = has_h ? pos_h[static_cast<size_t>(t)] : pt;
        const int32_t pw = has_w ? pos_w[static_cast<size_t>(t)] : pt;
        for (int h = 0; h < num_heads; ++h) {
            const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(num_heads) +
                                 static_cast<size_t>(h)) *
                                static_cast<size_t>(head_dim);
            if (out.data() != in.data()) {
                for (int d = 0; d < rope_offset; ++d) {
                    out[base + static_cast<size_t>(d)] = in[base + static_cast<size_t>(d)];
                }
                for (int d = rope_offset + rope_dim; d < head_dim; ++d) {
                    out[base + static_cast<size_t>(d)] = in[base + static_cast<size_t>(d)];
                }
            }
            for (int p = 0; p < num_pairs; ++p) {
                const int axis = hy41_mrope_axis_for_pair(p);
                const int32_t pos = (axis == 1) ? ph : ((axis == 2) ? pw : pt);
                const double angle = static_cast<double>(pos) *
                                     static_cast<double>(inv_freq[static_cast<size_t>(p)]);
                const float c = static_cast<float>(std::cos(angle));
                const float s = static_cast<float>(std::sin(angle));
                const size_t i0 = base + static_cast<size_t>(rope_offset + 2 * p);
                const size_t i1 = i0 + 1;
                const float x0 = bf16_bits_to_f32(in[i0]);
                const float x1 = bf16_bits_to_f32(in[i1]);
                out[i0] = f32_to_bf16_bits(x0 * c - x1 * s);
                out[i1] = f32_to_bf16_bits(x1 * c + x0 * s);
            }
        }
    }
}

// Appends [num_new, 576] compressed KV (first 512 = normed latent, last 64 = rotated k_rope)
// into a BF16 or FP8 KV cache starting at logical position `start_pos`.
inline void hy41_kv_cache_append_cpu(
    std::span<const uint16_t> compressed_kv, // [num_new, 576] BF16 bits
    const Hy41KvCacheCpuMutView& dst,
    int start_pos,
    int num_new) {
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim);
    constexpr int kComp = static_cast<int>(Hy41Config::kKvCompressedDim);
    if (start_pos < 0 || num_new < 0 ||
        compressed_kv.size() < static_cast<size_t>(num_new) * static_cast<size_t>(kComp)) {
        throw std::invalid_argument("hy41_kv_cache_append_cpu: invalid shapes");
    }
    for (int t = 0; t < num_new; ++t) {
        const int slot = dst.physical_slot(start_pos + t);
        const uint16_t* src_row = compressed_kv.data() + static_cast<size_t>(t) * kComp;
        if (dst.dtype == Hy41KvDtype::Bf16) {
            if (dst.kv_bf16 == nullptr) {
                throw std::invalid_argument("hy41_kv_cache_append_cpu: null kv_bf16");
            }
            uint16_t* dst_row = dst.kv_bf16 + static_cast<size_t>(slot) * kComp;
            std::copy_n(src_row, kComp, dst_row);
        } else {
            if (dst.latent_fp8 == nullptr || dst.latent_scales == nullptr ||
                dst.k_rope_bf16 == nullptr) {
                throw std::invalid_argument("hy41_kv_cache_append_cpu: null FP8 KV buffers");
            }
            uint8_t* dst_fp8 = dst.latent_fp8 + static_cast<size_t>(slot) * kLora;
            float* dst_scales = dst.latent_scales + static_cast<size_t>(slot) * kMlaKvFp8ScaleGroups;
            for (int g = 0; g < kMlaKvFp8ScaleGroups; ++g) {
                float absmax = 0.0f;
                const int off = g * kMlaKvFp8GroupSize;
                for (int d = 0; d < kMlaKvFp8GroupSize; ++d) {
                    absmax = std::max(absmax, std::fabs(bf16_bits_to_f32(src_row[off + d])));
                }
                const float scale = std::max(absmax / kMlaKvFp8Max, 1.0e-12f);
                const float inv_scale = 1.0f / scale;
                dst_scales[g] = scale;
                for (int d = 0; d < kMlaKvFp8GroupSize; ++d) {
                    dst_fp8[off + d] =
                        hy41_f32_to_fp8_e4m3fn_bits(bf16_bits_to_f32(src_row[off + d]) * inv_scale);
                }
            }
            uint16_t* dst_rope = dst.k_rope_bf16 + static_cast<size_t>(slot) * kRope;
            std::copy_n(src_row + kLora, kRope, dst_rope);
        }
    }
}

// IndexPool 4-to-1 compressed key pooling (12 sparse layers):
//   V = X W_v^T, G = X W_g^T + intra_group_ape -> per-channel FP32 softmax over 4 slots
//   -> weighted sum -> FP32 RMSNorm (eps=1e-5, key_norm_weight) -> BF16
//   -> trailing 64-dim M-RoPE using each group's first token 3D position.
inline void hy41_indexpool_compress_groups_cpu(
    std::span<const uint16_t> token_keys,      // [num_groups * 4, 128] BF16 (after token_key_norm)
    std::span<const int32_t> group_pos_t,      // [num_groups]
    std::span<const int32_t> group_pos_h,      // [num_groups] or empty
    std::span<const int32_t> group_pos_w,      // [num_groups] or empty
    std::span<const float> w_value,            // [128, 128] FP32
    std::span<const float> w_gate,             // [128, 128] FP32
    std::span<const float> intra_group_ape,    // [4, 128] FP32
    std::span<const float> key_norm_weight,    // [128] FP32
    std::span<uint16_t> out_group_keys,        // [num_groups, 128] BF16
    int num_groups,
    float rms_eps = Hy41Config::kRmsNormEps,
    float theta = Hy41Config::kRopeThetaSparse) {
    constexpr int kGroup = static_cast<int>(Hy41Config::kIndexerCompressRatio); // 4
    constexpr int kDim = static_cast<int>(Hy41Config::kIndexerHeadDim);         // 128
    constexpr int kRopeDim = static_cast<int>(Hy41Config::kQkRopeHeadDim);      // 64
    constexpr int kNopeDim = kDim - kRopeDim;                                   // 64

    if (num_groups < 0 ||
        token_keys.size() < static_cast<size_t>(num_groups) * kGroup * kDim ||
        static_cast<int>(group_pos_t.size()) < num_groups ||
        w_value.size() < static_cast<size_t>(kDim * kDim) ||
        w_gate.size() < static_cast<size_t>(kDim * kDim) ||
        intra_group_ape.size() < static_cast<size_t>(kGroup * kDim) ||
        key_norm_weight.size() < static_cast<size_t>(kDim) ||
        out_group_keys.size() < static_cast<size_t>(num_groups) * kDim) {
        throw std::invalid_argument("hy41_indexpool_compress_groups_cpu: invalid shapes");
    }
    if (num_groups == 0) {
        return;
    }

    float x_grp[kGroup][kDim];
    float pooled[kDim];
    for (int g = 0; g < num_groups; ++g) {
        for (int s = 0; s < kGroup; ++s) {
            const size_t src_off = (static_cast<size_t>(g) * kGroup + static_cast<size_t>(s)) * kDim;
            for (int k = 0; k < kDim; ++k) {
                x_grp[s][k] = bf16_bits_to_f32(token_keys[src_off + static_cast<size_t>(k)]);
            }
        }
        float sum_sq = 0.0f;
        for (int d = 0; d < kDim; ++d) {
            float v[kGroup] = {0.0f, 0.0f, 0.0f, 0.0f};
            float gt[kGroup];
            const float* wv_row = w_value.data() + static_cast<size_t>(d) * kDim;
            const float* wg_row = w_gate.data() + static_cast<size_t>(d) * kDim;
            for (int s = 0; s < kGroup; ++s) {
                gt[s] = intra_group_ape[static_cast<size_t>(s) * kDim + static_cast<size_t>(d)];
            }
            for (int k = 0; k < kDim; ++k) {
                const float wv = wv_row[k];
                const float wg = wg_row[k];
                for (int s = 0; s < kGroup; ++s) {
                    v[s] += x_grp[s][k] * wv;
                    gt[s] += x_grp[s][k] * wg;
                }
            }
            const float gmax = std::max(std::max(gt[0], gt[1]), std::max(gt[2], gt[3]));
            float ex[kGroup];
            float esum = 0.0f;
            for (int s = 0; s < kGroup; ++s) {
                ex[s] = std::exp(gt[s] - gmax);
                esum += ex[s];
            }
            const float inv_esum = 1.0f / esum;
            float pval = 0.0f;
            for (int s = 0; s < kGroup; ++s) {
                pval += v[s] * (ex[s] * inv_esum);
            }
            pooled[d] = pval;
            sum_sq += pval * pval;
        }
        const float rrms = 1.0f / std::sqrt(sum_sq / static_cast<float>(kDim) + rms_eps);
        uint16_t* out_row = out_group_keys.data() + static_cast<size_t>(g) * kDim;
        for (int d = 0; d < kDim; ++d) {
            out_row[d] = f32_to_bf16_bits(pooled[d] * rrms * key_norm_weight[static_cast<size_t>(d)]);
        }
    }

    // Apply trailing 64-dim M-RoPE using each group's first token 3D position.
    hy41_mrope_cpu(
        std::span<const uint16_t>(out_group_keys.data(), static_cast<size_t>(num_groups) * kDim),
        out_group_keys,
        group_pos_t,
        group_pos_h,
        group_pos_w,
        num_groups,
        /*num_heads=*/1,
        kDim,
        kNopeDim,
        kRopeDim,
        theta);
}

// IndexPool per-head weighting: w[q, h] = (hidden[q] @ W_hw[h]^T) / (sqrt(H_idx) * sqrt(D_idx)).
// For H_idx = 16, D_idx = 128, denominator = 32 * sqrt(2).
inline void hy41_indexpool_head_weights_cpu(
    std::span<const uint16_t> hidden,        // [num_queries, hidden_size] BF16
    std::span<const uint16_t> w_head_weight, // [num_heads, hidden_size] BF16
    std::span<float> out_weights,            // [num_queries, num_heads] FP32
    int num_queries,
    int hidden_size = static_cast<int>(Hy41Config::kHiddenSize),
    int num_heads = static_cast<int>(Hy41Config::kIndexerNumHeads),
    int head_dim = static_cast<int>(Hy41Config::kIndexerHeadDim)) {
    if (num_queries < 0 || hidden_size <= 0 || num_heads <= 0 || head_dim <= 0 ||
        hidden.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(hidden_size) ||
        w_head_weight.size() < static_cast<size_t>(num_heads) * static_cast<size_t>(hidden_size) ||
        out_weights.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads)) {
        throw std::invalid_argument("hy41_indexpool_head_weights_cpu: invalid shapes");
    }
    const float scale = 1.0f / (std::sqrt(static_cast<float>(num_heads)) *
                                std::sqrt(static_cast<float>(head_dim)));
    for (int q = 0; q < num_queries; ++q) {
        const uint16_t* h_row = hidden.data() + static_cast<size_t>(q) * static_cast<size_t>(hidden_size);
        for (int head = 0; head < num_heads; ++head) {
            const uint16_t* w_row =
                w_head_weight.data() + static_cast<size_t>(head) * static_cast<size_t>(hidden_size);
            float acc = 0.0f;
            for (int k = 0; k < hidden_size; ++k) {
                acc += bf16_bits_to_f32(h_row[k]) * bf16_bits_to_f32(w_row[k]);
            }
            out_weights[static_cast<size_t>(q) * static_cast<size_t>(num_heads) +
                        static_cast<size_t>(head)] = acc * scale;
        }
    }
}

// IndexPool compressed sparse group scoring + Top-511 expansion + own-group causal append.
// Strictly masks g >= floor(pos / group_size). Outputs fixed width `topk_tokens` (2048)
// int32 token indices per query, padding unavailable slots with -1.
inline void hy41_indexpool_select_cpu(
    std::span<const uint16_t> q_idx,          // [num_queries, 16, 128] BF16 (after trailing M-RoPE)
    std::span<const uint16_t> k_groups,       // [num_groups, 128] BF16 (compressed group keys)
    std::span<const float> head_weights,      // [num_queries, 16] FP32 (already scaled by 1/(32*sqrt(2)))
    std::span<const int32_t> query_positions, // [num_queries] 0-based logical sequence position
    std::span<int32_t> out_indices,           // [num_queries, topk_tokens] int32 (-1 padded)
    int num_queries,
    int num_groups,
    int group_size = static_cast<int>(Hy41Config::kIndexerCompressRatio),
    int topk_tokens = static_cast<int>(Hy41Config::kIndexerCandidateTopK)) {
    constexpr int kHeads = static_cast<int>(Hy41Config::kIndexerNumHeads); // 16
    constexpr int kDim = static_cast<int>(Hy41Config::kIndexerHeadDim);    // 128
    if (num_queries < 0 || num_groups < 0 || group_size <= 0 ||
        topk_tokens < group_size || (topk_tokens % group_size) != 0 ||
        q_idx.size() < static_cast<size_t>(num_queries) * kHeads * kDim ||
        k_groups.size() < static_cast<size_t>(num_groups) * kDim ||
        head_weights.size() < static_cast<size_t>(num_queries) * kHeads ||
        static_cast<int>(query_positions.size()) < num_queries ||
        out_indices.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(topk_tokens)) {
        throw std::invalid_argument("hy41_indexpool_select_cpu: invalid shapes");
    }
    if (num_queries == 0) {
        return;
    }

    const int prior_group_budget = (topk_tokens - group_size) / group_size; // 511
    const int prior_token_budget = prior_group_budget * group_size;         // 2044
    struct GroupScore {
        float score;
        int32_t group_id;
    };
    std::vector<GroupScore> scored;
    scored.reserve(static_cast<size_t>(num_groups));

    for (int q = 0; q < num_queries; ++q) {
        const int32_t pos = query_positions[static_cast<size_t>(q)];
        const int32_t own_group = (pos >= 0) ? (pos / group_size) : 0;
        const int valid_groups = std::min(num_groups, static_cast<int>(own_group));
        int32_t* out_row = out_indices.data() + static_cast<size_t>(q) * static_cast<size_t>(topk_tokens);

        if (valid_groups <= prior_group_budget) {
            // Every strictly earlier complete group fits in the budget.
            for (int g = 0; g < valid_groups; ++g) {
                for (int off = 0; off < group_size; ++off) {
                    out_row[g * group_size + off] = g * group_size + off;
                }
            }
            for (int i = valid_groups * group_size; i < prior_token_budget; ++i) {
                out_row[i] = -1;
            }
        } else {
            scored.clear();
            const uint16_t* q_base = q_idx.data() + static_cast<size_t>(q) * kHeads * kDim;
            const float* w_base = head_weights.data() + static_cast<size_t>(q) * kHeads;
            for (int g = 0; g < valid_groups; ++g) {
                const uint16_t* k_row = k_groups.data() + static_cast<size_t>(g) * kDim;
                float g_score = 0.0f;
                for (int h = 0; h < kHeads; ++h) {
                    const uint16_t* qh = q_base + static_cast<size_t>(h) * kDim;
                    float dot = 0.0f;
                    for (int d = 0; d < kDim; ++d) {
                        dot += bf16_bits_to_f32(qh[d]) * bf16_bits_to_f32(k_row[d]);
                    }
                    if (dot > 0.0f) {
                        g_score += w_base[h] * dot;
                    }
                }
                scored.push_back(GroupScore{g_score, static_cast<int32_t>(g)});
            }
            auto cmp = [](const GroupScore& a, const GroupScore& b) noexcept {
                if (a.score != b.score) return a.score > b.score;
                return a.group_id < b.group_id;
            };
            std::nth_element(
                scored.begin(),
                scored.begin() + prior_group_budget,
                scored.end(),
                cmp);
            std::sort(scored.begin(), scored.begin() + prior_group_budget, cmp);
            for (int slot = 0; slot < prior_group_budget; ++slot) {
                const int32_t gid = scored[static_cast<size_t>(slot)].group_id;
                for (int off = 0; off < group_size; ++off) {
                    out_row[slot * group_size + off] = gid * group_size + off;
                }
            }
        }

        // Unconditionally append all causal tokens in the query's own group [4*own_group .. pos].
        for (int off = 0; off < group_size; ++off) {
            const int32_t tok = own_group * group_size + off;
            out_row[prior_token_budget + off] = (pos >= 0 && tok <= pos) ? tok : -1;
        }
    }
}

// Absorbs W_UK (rows [h*448 .. h*448+191] of kv_b_proj) into q_nope (channels [0..191] of q):
//   q_absorbed[t, h, r] = sum_{d=0..191} q[t, h, d] * kv_b_proj[(h*448 + d) * 512 + r].
inline void hy41_mla_absorb_q_cpu(
    std::span<const uint16_t> q,          // [num_queries, num_heads, 256] BF16
    std::span<const uint16_t> kv_b_proj,  // [num_heads * 448, 512] BF16
    std::span<uint16_t> q_absorbed,       // [num_queries, num_heads, 512] BF16
    int num_queries,
    int num_heads) {
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192
    constexpr int kQk = static_cast<int>(Hy41Config::kQkHeadDim);       // 256
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);    // 512
    if (num_queries < 0 || num_heads <= 0 ||
        q.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) * kQk ||
        kv_b_proj.size() < static_cast<size_t>(num_heads) * kMlaKvBProjHeadStride * kLora ||
        q_absorbed.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) * kLora) {
        throw std::invalid_argument("hy41_mla_absorb_q_cpu: invalid shapes");
    }
    for (int t = 0; t < num_queries; ++t) {
        for (int h = 0; h < num_heads; ++h) {
            const uint16_t* q_row =
                q.data() + (static_cast<size_t>(t) * static_cast<size_t>(num_heads) +
                            static_cast<size_t>(h)) * kQk;
            const uint16_t* w_uk =
                kv_b_proj.data() + static_cast<size_t>(h) * kMlaKvBProjHeadStride * kLora;
            uint16_t* out_row =
                q_absorbed.data() + (static_cast<size_t>(t) * static_cast<size_t>(num_heads) +
                                     static_cast<size_t>(h)) * kLora;
            for (int r = 0; r < kLora; ++r) {
                float acc = 0.0f;
                for (int d = 0; d < kNope; ++d) {
                    acc += bf16_bits_to_f32(q_row[d]) *
                           bf16_bits_to_f32(w_uk[static_cast<size_t>(d) * kLora + static_cast<size_t>(r)]);
                }
                out_row[r] = f32_to_bf16_bits(acc);
            }
        }
    }
}

// Projects latent attention output [Tq, H, 512] FP32 via W_UV (rows [h*448+192 .. h*448+447]
// of kv_b_proj) into [Tq, H, 256] BF16, fused with optional Gated MLA (`* sigmoid(gate)`).
inline void hy41_mla_unabsorb_v_gated_cpu(
    std::span<const float> o_latent,     // [num_queries, num_heads, 512] FP32
    std::span<const uint16_t> kv_b_proj, // [num_heads * 448, 512] BF16
    std::span<const uint16_t> gate,      // [num_queries, num_heads, 256] BF16 or empty
    std::span<uint16_t> out,             // [num_queries, num_heads, 256] BF16
    int num_queries,
    int num_heads) {
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192
    constexpr int kV = static_cast<int>(Hy41Config::kVHeadDim);         // 256
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);    // 512
    const bool has_gate = !gate.empty();
    if (num_queries < 0 || num_heads <= 0 ||
        o_latent.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) * kLora ||
        kv_b_proj.size() < static_cast<size_t>(num_heads) * kMlaKvBProjHeadStride * kLora ||
        out.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) * kV ||
        (has_gate && gate.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) * kV)) {
        throw std::invalid_argument("hy41_mla_unabsorb_v_gated_cpu: invalid shapes");
    }
    for (int t = 0; t < num_queries; ++t) {
        for (int h = 0; h < num_heads; ++h) {
            const float* ol_row =
                o_latent.data() + (static_cast<size_t>(t) * static_cast<size_t>(num_heads) +
                                   static_cast<size_t>(h)) * kLora;
            const uint16_t* w_uv =
                kv_b_proj.data() + (static_cast<size_t>(h) * kMlaKvBProjHeadStride + kNope) * kLora;
            const size_t out_off = (static_cast<size_t>(t) * static_cast<size_t>(num_heads) +
                                    static_cast<size_t>(h)) * kV;
            for (int d = 0; d < kV; ++d) {
                const uint16_t* w_row = w_uv + static_cast<size_t>(d) * kLora;
                float acc = 0.0f;
                for (int r = 0; r < kLora; ++r) {
                    acc += ol_row[r] * bf16_bits_to_f32(w_row[r]);
                }
                if (has_gate) {
                    acc *= sigmoid_f32(bf16_bits_to_f32(gate[out_off + static_cast<size_t>(d)]));
                }
                out[out_off + static_cast<size_t>(d)] = f32_to_bf16_bits(acc);
            }
        }
    }
}

namespace detail {

inline void read_kv_slot_cpu(const Hy41KvCacheCpuView& kv, int logical_pos,
                             float* c_out, float* rope_out) noexcept {
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim);
    constexpr int kComp = static_cast<int>(Hy41Config::kKvCompressedDim);
    const int slot = kv.physical_slot(logical_pos);
    if (kv.dtype == Hy41KvDtype::Bf16) {
        const uint16_t* row = kv.kv_bf16 + static_cast<size_t>(slot) * kComp;
        for (int i = 0; i < kLora; ++i) {
            c_out[i] = bf16_bits_to_f32(row[i]);
        }
        for (int i = 0; i < kRope; ++i) {
            rope_out[i] = bf16_bits_to_f32(row[kLora + i]);
        }
    } else {
        const uint8_t* fp8_row = kv.latent_fp8 + static_cast<size_t>(slot) * kLora;
        const float* sc_row = kv.latent_scales + static_cast<size_t>(slot) * kMlaKvFp8ScaleGroups;
        const uint16_t* r_row = kv.k_rope_bf16 + static_cast<size_t>(slot) * kRope;
        for (int g = 0; g < kMlaKvFp8ScaleGroups; ++g) {
            const float sc = sc_row[g];
            const int off = g * kMlaKvFp8GroupSize;
            for (int d = 0; d < kMlaKvFp8GroupSize; ++d) {
                c_out[off + d] = fp8_e4m3fn_to_f32(fp8_row[off + d]) * sc;
            }
        }
        for (int i = 0; i < kRope; ++i) {
            rope_out[i] = bf16_bits_to_f32(r_row[i]);
        }
    }
}

} // namespace detail

// Absorbed MLA attention directly over compressed KV cache (BF16 or FP8, contiguous or paged).
// Supports:
//   - SWA-512 sliding window (`swa_window_size = 512`, `sparse_indices` empty)
//   - Full causal (`swa_window_size = 0`, `sparse_indices` empty)
//   - IndexPool sparse selection (`sparse_indices` non-empty, per-query or broadcast across queries)
//   - Extra temporary KV (`extra_kv_bf16` [extra_kv_len, 576]) appended causally after shared history
//     (used by DFly2.1 KV Share + Index Share!)
//   - Learnable attention sink (`sinks_f32` for main model or `sinks_bf16` for DFly2.1):
//     O_sink = sigmoid(lse - s_h) * O_std.
inline void hy41_mla_absorbed_decode_cpu(
    std::span<const uint16_t> q_absorbed,       // [Tq, H, 512] BF16
    std::span<const uint16_t> q_rope_buf,       // [Tq, H, q_rope_stride] BF16
    int q_rope_stride,                          // 256 (if packed Q) or 64 (if split q_rope)
    int q_rope_offset,                          // 192 (if packed Q) or 0 (if split q_rope)
    const Hy41KvCacheCpuView& kv_cache,
    std::span<const int32_t> query_positions,   // [Tq] or empty (defaults to history+extra-Tq+t)
    int swa_window_size,                        // 512 for SWA, 0 for full causal
    std::span<const int32_t> sparse_indices,    // [Tq, num_sparse] or [num_sparse] if broadcast, or empty
    int num_sparse_indices,
    bool broadcast_sparse_indices,
    std::span<const uint16_t> extra_kv_bf16,    // [extra_kv_len, 576] BF16 or empty
    int extra_kv_len,
    std::span<const float> sinks_f32,           // [H] FP32 or empty
    std::span<const uint16_t> sinks_bf16,       // [H] BF16 or empty
    std::span<float> o_latent,                  // [Tq, H, 512] FP32
    int num_queries,
    int num_heads,
    float softmax_scale = kMlaSoftmaxScale) {
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim);
    constexpr int kComp = static_cast<int>(Hy41Config::kKvCompressedDim);
    if (num_queries < 0 || num_heads <= 0 || q_rope_offset < 0 ||
        q_rope_offset + kRope > q_rope_stride || extra_kv_len < 0 ||
        q_absorbed.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) * kLora ||
        q_rope_buf.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) *
                                static_cast<size_t>(q_rope_stride) ||
        o_latent.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) * kLora) {
        throw std::invalid_argument("hy41_mla_absorbed_decode_cpu: invalid shapes");
    }
    if (extra_kv_len > 0 &&
        extra_kv_bf16.size() < static_cast<size_t>(extra_kv_len) * kComp) {
        throw std::invalid_argument("hy41_mla_absorbed_decode_cpu: extra_kv_bf16 too small");
    }
    if (num_queries == 0) {
        return;
    }

    const bool use_sparse = !sparse_indices.empty() && num_sparse_indices > 0;
    const bool has_sink_f32 = !sinks_f32.empty();
    const bool has_sink_bf16 = !sinks_bf16.empty();
    const int hist_len = kv_cache.num_tokens;
    const int total_len = hist_len + extra_kv_len;

    float c_buf[kLora];
    float kr_buf[kRope];
    float qa_buf[kLora];
    float qr_buf[kRope];
    float o_acc[kLora];

    for (int t = 0; t < num_queries; ++t) {
        const int32_t qpos = query_positions.empty()
                                 ? (total_len - num_queries + t)
                                 : query_positions[static_cast<size_t>(t)];
        const int32_t* sp_row = nullptr;
        if (use_sparse) {
            sp_row = broadcast_sparse_indices
                         ? sparse_indices.data()
                         : (sparse_indices.data() + static_cast<size_t>(t) *
                                                        static_cast<size_t>(num_sparse_indices));
        }

        for (int h = 0; h < num_heads; ++h) {
            const size_t q_head_idx =
                static_cast<size_t>(t) * static_cast<size_t>(num_heads) + static_cast<size_t>(h);
            const uint16_t* qa_ptr = q_absorbed.data() + q_head_idx * kLora;
            const uint16_t* qr_ptr =
                q_rope_buf.data() + q_head_idx * static_cast<size_t>(q_rope_stride) + q_rope_offset;
            for (int i = 0; i < kLora; ++i) {
                qa_buf[i] = bf16_bits_to_f32(qa_ptr[i]);
                o_acc[i] = 0.0f;
            }
            for (int i = 0; i < kRope; ++i) {
                qr_buf[i] = bf16_bits_to_f32(qr_ptr[i]);
            }

            float m_prev = -std::numeric_limits<float>::infinity();
            float l_prev = 0.0f;

            auto accumulate_key = [&](const float* c_kv, const float* k_r) {
                float dot = 0.0f;
                for (int i = 0; i < kLora; ++i) {
                    dot += qa_buf[i] * c_kv[i];
                }
                for (int i = 0; i < kRope; ++i) {
                    dot += qr_buf[i] * k_r[i];
                }
                const float score = dot * softmax_scale;
                const float m_new = std::max(m_prev, score);
                const float alpha = std::isinf(m_prev) ? 0.0f : std::exp(m_prev - m_new);
                const float p = std::exp(score - m_new);
                for (int i = 0; i < kLora; ++i) {
                    o_acc[i] = o_acc[i] * alpha + p * c_kv[i];
                }
                l_prev = l_prev * alpha + p;
                m_prev = m_new;
            };

            if (use_sparse) {
                for (int idx = 0; idx < num_sparse_indices; ++idx) {
                    const int32_t kpos = sp_row[idx];
                    if (kpos < 0 || kpos >= hist_len || kpos > qpos) {
                        continue;
                    }
                    detail::read_kv_slot_cpu(kv_cache, kpos, c_buf, kr_buf);
                    accumulate_key(c_buf, kr_buf);
                }
                // Causal attendance to extra_kv appended at [hist_len .. hist_len + extra_kv_len - 1].
                if (extra_kv_len > 0) {
                    const int e_max = std::min(extra_kv_len - 1, static_cast<int>(qpos) - hist_len);
                    for (int e = 0; e <= e_max; ++e) {
                        const uint16_t* erow = extra_kv_bf16.data() + static_cast<size_t>(e) * kComp;
                        for (int i = 0; i < kLora; ++i) {
                            c_buf[i] = bf16_bits_to_f32(erow[i]);
                        }
                        for (int i = 0; i < kRope; ++i) {
                            kr_buf[i] = bf16_bits_to_f32(erow[kLora + i]);
                        }
                        accumulate_key(c_buf, kr_buf);
                    }
                }
            } else {
                const int k_end = std::min(total_len - 1, static_cast<int>(qpos));
                const int k_start = (swa_window_size > 0)
                                        ? std::max(0, static_cast<int>(qpos) - swa_window_size + 1)
                                        : 0;
                for (int kpos = k_start; kpos <= k_end; ++kpos) {
                    if (kpos < hist_len) {
                        detail::read_kv_slot_cpu(kv_cache, kpos, c_buf, kr_buf);
                    } else {
                        const int e = kpos - hist_len;
                        const uint16_t* erow = extra_kv_bf16.data() + static_cast<size_t>(e) * kComp;
                        for (int i = 0; i < kLora; ++i) {
                            c_buf[i] = bf16_bits_to_f32(erow[i]);
                        }
                        for (int i = 0; i < kRope; ++i) {
                            kr_buf[i] = bf16_bits_to_f32(erow[kLora + i]);
                        }
                    }
                    accumulate_key(c_buf, kr_buf);
                }
            }

            float scale_out = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
            if (l_prev > 0.0f && (has_sink_f32 || has_sink_bf16)) {
                const float s_h = has_sink_f32
                                      ? sinks_f32[static_cast<size_t>(h)]
                                      : bf16_bits_to_f32(sinks_bf16[static_cast<size_t>(h)]);
                const float lse = m_prev + std::log(l_prev);
                scale_out *= sigmoid_f32(lse - s_h);
            }
            float* out_ptr = o_latent.data() + q_head_idx * kLora;
            for (int i = 0; i < kLora; ++i) {
                out_ptr[i] = o_acc[i] * scale_out;
            }
        }
    }
}

// Expands compressed KV cache [0..kv_len-1] via kv_b_proj into:
//   kv_expanded [kv_len, H, 448] BF16 (per head: [0..191]=k_nope, [192..447]=v)
//   k_rope_out  [kv_len, 64] BF16 (shared across heads).
inline void hy41_mla_expand_kv_cpu(
    const Hy41KvCacheCpuView& kv_cache,
    std::span<const uint16_t> kv_b_proj, // [H * 448, 512] BF16
    std::span<uint16_t> kv_expanded,     // [kv_len, H, 448] BF16
    std::span<uint16_t> k_rope_out,      // [kv_len, 64] BF16
    int kv_len,
    int num_heads) {
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim);
    const int n_out = num_heads * kMlaKvBProjHeadStride;
    if (kv_len < 0 || kv_len > kv_cache.num_tokens || num_heads <= 0 ||
        kv_b_proj.size() < static_cast<size_t>(n_out) * kLora ||
        kv_expanded.size() < static_cast<size_t>(kv_len) * static_cast<size_t>(n_out) ||
        k_rope_out.size() < static_cast<size_t>(kv_len) * kRope) {
        throw std::invalid_argument("hy41_mla_expand_kv_cpu: invalid shapes");
    }
    if (kv_len == 0) {
        return;
    }

    float c_buf[kLora];
    float r_buf[kRope];
    std::vector<uint16_t> c_bf16(static_cast<size_t>(kv_len) * kLora);
    for (int t = 0; t < kv_len; ++t) {
        detail::read_kv_slot_cpu(kv_cache, t, c_buf, r_buf);
        for (int i = 0; i < kLora; ++i) {
            c_bf16[static_cast<size_t>(t) * kLora + static_cast<size_t>(i)] = f32_to_bf16_bits(c_buf[i]);
        }
        for (int i = 0; i < kRope; ++i) {
            k_rope_out[static_cast<size_t>(t) * kRope + static_cast<size_t>(i)] = f32_to_bf16_bits(r_buf[i]);
        }
    }
    gemm_bf16_cpu(c_bf16, kv_b_proj, kv_expanded, kv_len, n_out, kLora);
}

// Expanded Prefill MLA Attention with fused learnable sink and optional Gated MLA.
// Supports causal, SWA-512, and IndexPool sparse indices.
inline void hy41_mla_expanded_prefill_cpu(
    std::span<const uint16_t> q,              // [Tq, H, 256] BF16 ([0..191]=q_nope, [192..255]=q_rope)
    std::span<const uint16_t> kv_expanded,    // [Tk, H, 448] BF16 ([0..191]=k_nope, [192..447]=v)
    std::span<const uint16_t> k_rope,         // [Tk, 64] BF16
    std::span<const uint16_t> gate,           // [Tq, H, 256] BF16 or empty
    std::span<const float> sinks_f32,         // [H] FP32 or empty
    std::span<const uint16_t> sinks_bf16,     // [H] BF16 or empty
    std::span<const int32_t> query_positions, // [Tq] or empty (defaults to Tk - Tq + t)
    int swa_window_size,                      // 512 for SWA, 0 for full causal
    std::span<const int32_t> sparse_indices,  // [Tq, num_sparse_indices] or empty
    int num_sparse_indices,
    std::span<uint16_t> out,                  // [Tq, H, 256] BF16
    int num_queries,
    int kv_len,
    int num_heads,
    float softmax_scale = kMlaSoftmaxScale) {
    constexpr int kNope = static_cast<int>(Hy41Config::kQkNopeHeadDim); // 192
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim); // 64
    constexpr int kQk = static_cast<int>(Hy41Config::kQkHeadDim);       // 256
    constexpr int kV = static_cast<int>(Hy41Config::kVHeadDim);         // 256
    const bool has_gate = !gate.empty();
    const bool use_sparse = !sparse_indices.empty() && num_sparse_indices > 0;
    const bool has_sink_f32 = !sinks_f32.empty();
    const bool has_sink_bf16 = !sinks_bf16.empty();

    if (num_queries < 0 || kv_len < 0 || num_heads <= 0 ||
        q.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) * kQk ||
        kv_expanded.size() < static_cast<size_t>(kv_len) * static_cast<size_t>(num_heads) *
                                 kMlaKvBProjHeadStride ||
        k_rope.size() < static_cast<size_t>(kv_len) * kRope ||
        out.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) * kV ||
        (has_gate && gate.size() < static_cast<size_t>(num_queries) * static_cast<size_t>(num_heads) * kV)) {
        throw std::invalid_argument("hy41_mla_expanded_prefill_cpu: invalid shapes");
    }
    if (num_queries == 0) {
        return;
    }

    float q_buf[kQk];
    float o_acc[kV];
    for (int t = 0; t < num_queries; ++t) {
        const int32_t qpos = query_positions.empty()
                                 ? (kv_len - num_queries + t)
                                 : query_positions[static_cast<size_t>(t)];
        const int32_t* sp_row =
            use_sparse ? (sparse_indices.data() + static_cast<size_t>(t) *
                                                      static_cast<size_t>(num_sparse_indices))
                       : nullptr;

        for (int h = 0; h < num_heads; ++h) {
            const size_t q_head_idx =
                static_cast<size_t>(t) * static_cast<size_t>(num_heads) + static_cast<size_t>(h);
            const uint16_t* q_row = q.data() + q_head_idx * kQk;
            for (int d = 0; d < kQk; ++d) {
                q_buf[d] = bf16_bits_to_f32(q_row[d]);
            }
            for (int d = 0; d < kV; ++d) {
                o_acc[d] = 0.0f;
            }

            float m_prev = -std::numeric_limits<float>::infinity();
            float l_prev = 0.0f;

            auto accumulate_expanded = [&](int kpos) {
                const uint16_t* kve =
                    kv_expanded.data() +
                    (static_cast<size_t>(kpos) * static_cast<size_t>(num_heads) +
                     static_cast<size_t>(h)) * kMlaKvBProjHeadStride;
                const uint16_t* kr = k_rope.data() + static_cast<size_t>(kpos) * kRope;
                float dot = 0.0f;
                for (int d = 0; d < kNope; ++d) {
                    dot += q_buf[d] * bf16_bits_to_f32(kve[d]);
                }
                for (int d = 0; d < kRope; ++d) {
                    dot += q_buf[kNope + d] * bf16_bits_to_f32(kr[d]);
                }
                const float score = dot * softmax_scale;
                const float m_new = std::max(m_prev, score);
                const float alpha = std::isinf(m_prev) ? 0.0f : std::exp(m_prev - m_new);
                const float p = std::exp(score - m_new);
                const uint16_t* v_ptr = kve + kNope;
                for (int d = 0; d < kV; ++d) {
                    o_acc[d] = o_acc[d] * alpha + p * bf16_bits_to_f32(v_ptr[d]);
                }
                l_prev = l_prev * alpha + p;
                m_prev = m_new;
            };

            if (use_sparse) {
                for (int idx = 0; idx < num_sparse_indices; ++idx) {
                    const int32_t kpos = sp_row[idx];
                    if (kpos < 0 || kpos >= kv_len || kpos > qpos) {
                        continue;
                    }
                    accumulate_expanded(kpos);
                }
            } else {
                const int k_end = std::min(kv_len - 1, static_cast<int>(qpos));
                const int k_start = (swa_window_size > 0)
                                        ? std::max(0, static_cast<int>(qpos) - swa_window_size + 1)
                                        : 0;
                for (int kpos = k_start; kpos <= k_end; ++kpos) {
                    accumulate_expanded(kpos);
                }
            }

            float scale_out = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
            if (l_prev > 0.0f && (has_sink_f32 || has_sink_bf16)) {
                const float s_h = has_sink_f32
                                      ? sinks_f32[static_cast<size_t>(h)]
                                      : bf16_bits_to_f32(sinks_bf16[static_cast<size_t>(h)]);
                const float lse = m_prev + std::log(l_prev);
                scale_out *= sigmoid_f32(lse - s_h);
            }
            const size_t out_off = q_head_idx * kV;
            for (int d = 0; d < kV; ++d) {
                float y = o_acc[d] * scale_out;
                if (has_gate) {
                    y *= sigmoid_f32(bf16_bits_to_f32(gate[out_off + static_cast<size_t>(d)]));
                }
                out[out_off + static_cast<size_t>(d)] = f32_to_bf16_bits(y);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// SM120 CUDA launchers (strict FP32 accum, STACK:0 LOCAL:0 LDL/STL:0 TF32:0)
// -----------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// Interleaved 3D M-RoPE launcher (in-place when out == in).
// pos_h and pos_w are nullable (when null, pos_t is used for all three axes).
void launch_hy41_mrope(
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    const int32_t* pos_t,
    const int32_t* pos_h,
    const int32_t* pos_w,
    int num_tokens,
    int num_heads,
    int head_dim,
    int rope_offset,
    int rope_dim,
    float theta,
    cudaStream_t stream);

// Appends [num_new, 576] already-normed/rotated compressed KV into BF16 or FP8 KV cache.
void launch_hy41_kv_cache_append(
    const __nv_bfloat16* compressed_kv,
    const Hy41KvCacheDeviceMutView& dst,
    int start_pos,
    int num_new,
    cudaStream_t stream);

// Fused KV preparation: takes raw kv_a_proj_with_mqa output [num_new, 576] BF16
// (or a packed strided row such as [q_a, kv_a, token_key] with row stride `kv_a_row_stride`),
// applies RMSNorm (kv_a_layernorm_weight, eps) to [0..511], applies 3D M-RoPE to [512..575],
// optionally writes contiguous BF16 [num_new, 576] to `out_bf16_576` (nullable, e.g. for DFly2 extra_kv),
// and optionally appends to `dst_cache` (when `dst_cache != nullptr`).
void launch_hy41_kv_prep_and_append(
    const __nv_bfloat16* kv_a_raw,
    const __nv_bfloat16* kv_a_layernorm_weight,
    const int32_t* pos_t,
    const int32_t* pos_h,
    const int32_t* pos_w,
    __nv_bfloat16* out_bf16_576,
    const Hy41KvCacheDeviceMutView* dst_cache,
    int start_pos,
    int num_new,
    float rms_eps,
    float theta,
    cudaStream_t stream,
    int kv_a_row_stride = static_cast<int>(Hy41Config::kKvCompressedDim));

// IndexPool 4-to-1 FP32 gated-softmax pooling + FP32 RMSNorm + trailing-64 M-RoPE.
void launch_hy41_indexpool_compress_groups(
    const __nv_bfloat16* token_keys,      // [num_groups * 4, 128] BF16
    const int32_t* group_pos_t,           // [num_groups]
    const int32_t* group_pos_h,           // [num_groups] nullable
    const int32_t* group_pos_w,           // [num_groups] nullable
    const float* w_value,                 // [128, 128] FP32
    const float* w_gate,                  // [128, 128] FP32
    const float* intra_group_ape,         // [4, 128] FP32
    const float* key_norm_weight,         // [128] FP32
    __nv_bfloat16* out_group_keys,        // [num_groups, 128] BF16
    int num_groups,
    float rms_eps,
    float theta,
    cudaStream_t stream);

// IndexPool per-head weighting: out_weights[q, h] = (hidden[q] @ W_hw[h]^T) / (32 * sqrt(2)).
void launch_hy41_indexpool_head_weights(
    const __nv_bfloat16* hidden,          // [num_queries, hidden_size] BF16
    const __nv_bfloat16* w_head_weight,   // [num_heads, hidden_size] BF16
    float* out_weights,                   // [num_queries, num_heads] FP32
    int num_queries,
    int hidden_size,
    int num_heads,
    int head_dim,
    cudaStream_t stream);

// Optional per-chunk timing callbacks for IndexPool score vs top-k selection kernels.
// Passing nullptr adds zero overhead and preserves CUDA Graph capture compatibility.
struct Hy41IndexPoolTimingHooks {
    void* user_data = nullptr;
    void (*on_score_begin)(void* user_data, cudaStream_t stream) = nullptr;
    void (*on_score_end)(void* user_data, cudaStream_t stream) = nullptr;
    void (*on_select_begin)(void* user_data, cudaStream_t stream) = nullptr;
    void (*on_select_end)(void* user_data, cudaStream_t stream) = nullptr;
};

// IndexPool 16-head ReLU group scoring + causal masking (g >= floor(pos/4)) + exact Top-511
// group expansion (2044 tokens) + unconditional own-group causal append -> fixed width 2048.
// `scores_workspace` must hold at least `num_groups * sizeof(float)` bytes (if smaller than
// `num_queries * num_groups * sizeof(float)`, queries are processed in bounded chunks automatically;
// if all queries have floor(pos/4) <= 511, workspace is not touched).
void launch_hy41_indexpool_select(
    const __nv_bfloat16* q_idx,           // [num_queries, 16, 128] BF16
    const __nv_bfloat16* k_groups,        // [num_groups, 128] BF16
    const float* head_weights,            // [num_queries, 16] FP32
    const int32_t* query_positions,       // [num_queries]
    int32_t* out_indices,                 // [num_queries, topk_tokens] int32 (-1 padded)
    void* scores_workspace,               // FP32 scratch buffer
    size_t scores_workspace_bytes,
    int num_queries,
    int num_groups,
    int group_size,
    int topk_tokens,
    cudaStream_t stream,
    const Hy41IndexPoolTimingHooks* timing_hooks = nullptr,
    size_t* out_rounds = nullptr);

// Absorbs W_UK into q_nope: q [Tq, H, 256] -> q_absorbed [Tq, H, 512] BF16.
void launch_hy41_mla_absorb_q(
    const __nv_bfloat16* q,
    const __nv_bfloat16* kv_b_proj,
    __nv_bfloat16* q_absorbed,
    int num_queries,
    int num_heads,
    cudaStream_t stream);

// Absorbed compressed-KV MLA attention (BF16 or FP8, contiguous or paged, SWA-512 / full causal /
// IndexPool sparse per-query or broadcast, optional extra_kv [extra_kv_len, 576] BF16 for DFly2
// KV Share + Index Share, fused learnable sink FP32 or BF16).
void launch_hy41_mla_absorbed_decode(
    const __nv_bfloat16* q_absorbed,      // [Tq, H, 512] BF16
    const __nv_bfloat16* q_rope_buf,      // [Tq, H, q_rope_stride] BF16
    int q_rope_stride,                    // 256 or 64
    int q_rope_offset,                    // 192 or 0
    const Hy41KvCacheDeviceView& kv_cache,
    const int32_t* query_positions,       // [Tq] nullable (defaults to hist+extra-Tq+t)
    int swa_window_size,                  // 512 for SWA, 0 for full causal
    const int32_t* sparse_indices,        // [Tq, num_sparse] or [num_sparse] if broadcast, nullable
    int num_sparse_indices,
    bool broadcast_sparse_indices,
    const __nv_bfloat16* extra_kv_bf16,   // [extra_kv_len, 576] BF16, nullable
    int extra_kv_len,
    const float* sinks_f32,               // [H] FP32, nullable
    const __nv_bfloat16* sinks_bf16,      // [H] BF16, nullable
    float* o_latent,                      // [Tq, H, 512] FP32
    int num_queries,
    int num_heads,
    float softmax_scale,
    cudaStream_t stream);

// Projects o_latent [Tq, H, 512] FP32 via W_UV -> out [Tq, H, 256] BF16,
// fused with optional Gated MLA (`gate` nullable).
void launch_hy41_mla_unabsorb_v_gated(
    const float* o_latent,
    const __nv_bfloat16* kv_b_proj,
    const __nv_bfloat16* gate,            // [Tq, H, 256] BF16, nullable
    __nv_bfloat16* out,                   // [Tq, H, 256] BF16
    int num_queries,
    int num_heads,
    cudaStream_t stream);

// Gathers and dequantizes compressed KV cache [0..kv_len-1] into contiguous
// c_kv_bf16 [kv_len, 512] BF16 and k_rope_bf16 [kv_len, 64] BF16.
void launch_hy41_mla_gather_kv_for_expand(
    const Hy41KvCacheDeviceView& kv_cache,
    __nv_bfloat16* c_kv_bf16,
    __nv_bfloat16* k_rope_bf16,
    int kv_len,
    cudaStream_t stream);

// Expands compressed KV cache [0..kv_len-1] via gather + gemm_bf16(kv_b_proj) into
// kv_expanded [kv_len, H, 448] BF16 and k_rope_out [kv_len, 64] BF16.
// `gather_and_gemm_workspace` must be at least `hy41_mla_expand_gather_bytes(kv_len)` bytes
// (extra bytes are passed to gemm_bf16 as workspace).
void launch_hy41_mla_expand_kv(
    cublasHandle_t blas,
    const Hy41KvCacheDeviceView& kv_cache,
    const __nv_bfloat16* kv_b_proj,       // [H * 448, 512] BF16
    __nv_bfloat16* kv_expanded,           // [kv_len, H, 448] BF16
    __nv_bfloat16* k_rope_out,            // [kv_len, 64] BF16
    void* gather_and_gemm_workspace,
    size_t workspace_bytes,
    int kv_len,
    int num_heads,
    cudaStream_t stream,
    int num_sms = kSm120DefaultSms);

// Expanded Prefill MLA Attention with fused learnable sink and optional Gated MLA.
void launch_hy41_mla_expanded_prefill(
    const __nv_bfloat16* q,               // [Tq, H, 256] BF16
    const __nv_bfloat16* kv_expanded,     // [Tk, H, 448] BF16
    const __nv_bfloat16* k_rope,          // [Tk, 64] BF16
    const __nv_bfloat16* gate,            // [Tq, H, 256] BF16, nullable
    const float* sinks_f32,               // [H] FP32, nullable
    const __nv_bfloat16* sinks_bf16,      // [H] BF16, nullable
    const int32_t* query_positions,       // [Tq] nullable (defaults to Tk - Tq + t)
    int swa_window_size,                  // 512 for SWA, 0 for full causal
    const int32_t* sparse_indices,        // [Tq, num_sparse_indices] nullable
    int num_sparse_indices,
    __nv_bfloat16* out,                   // [Tq, H, 256] BF16
    int num_queries,
    int kv_len,
    int num_heads,
    float softmax_scale,
    cudaStream_t stream);

// High-throughput SM120 Tensor Core Chunked Sparse / Causal FlashMLA Prefill directly over
// compressed paged KV cache (up to 1M context, zero Split-KV combine overhead, 32 heads share KV).
void launch_hy41_mla_chunked_sparse_prefill(
    const __nv_bfloat16* q_absorbed,      // [Tq, H, 512] BF16
    const __nv_bfloat16* q_rope_buf,      // [Tq, H, q_rope_stride] BF16
    int q_rope_stride,                    // 256 or 64
    int q_rope_offset,                    // 192 or 0
    const Hy41KvCacheDeviceView& kv_cache,
    const int32_t* query_positions,       // [Tq] nullable (defaults to hist - Tq + t)
    int swa_window_size,                  // 512 for SWA, 0 for full causal / sparse
    const int32_t* sparse_indices,        // [Tq, num_sparse] or [num_sparse] if broadcast, nullable
    int num_sparse_indices,
    bool broadcast_sparse_indices,
    const float* sinks_f32,               // [H] FP32, nullable
    const __nv_bfloat16* sinks_bf16,      // [H] BF16, nullable
    float* o_latent,                      // [Tq, H, 512] FP32
    int num_queries,
    int num_heads,
    float softmax_scale,
    cudaStream_t stream);

// Same as launch_hy41_mla_chunked_sparse_prefill, writing BF16 o_latent directly after strict
// FP32 accumulation and sink scaling (avoids FP32 o_latent storage and separate FP32->BF16 cast).
void launch_hy41_mla_chunked_sparse_prefill_bf16(
    const __nv_bfloat16* q_absorbed,      // [Tq, H, 512] BF16
    const __nv_bfloat16* q_rope_buf,      // [Tq, H, q_rope_stride] BF16
    int q_rope_stride,                    // 256 or 64
    int q_rope_offset,                    // 192 or 0
    const Hy41KvCacheDeviceView& kv_cache,
    const int32_t* query_positions,       // [Tq] nullable (defaults to hist - Tq + t)
    int swa_window_size,                  // 512 for SWA, 0 for full causal / sparse
    const int32_t* sparse_indices,        // [Tq, num_sparse] or [num_sparse] if broadcast, nullable
    int num_sparse_indices,
    bool broadcast_sparse_indices,
    const float* sinks_f32,               // [H] FP32, nullable
    const __nv_bfloat16* sinks_bf16,      // [H] BF16, nullable
    __nv_bfloat16* o_latent_bf16,         // [Tq, H, 512] BF16
    int num_queries,
    int num_heads,
    float softmax_scale,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// Batched / CUDA-Graph-safe MLA & Zero-Gather IndexPool launchers
// -----------------------------------------------------------------------------

// Fused batched KV preparation (RMSNorm on [0..511] + 3D M-RoPE on [512..575]) and
// per-sequence paged BF16/FP8 KV Cache write using device write positions.
// Supports strided packed input buffers (e.g. [q_a, kv_a, token_key]) via `kv_a_row_stride`.
void launch_hy41_mla_kv_write_batched(
    const __nv_bfloat16* kv_a_raw,        // [num_tokens, 576] BF16 (or strided view)
    const __nv_bfloat16* kv_a_layernorm_weight, // [512] BF16
    const int32_t* pos_t,                 // [num_tokens]
    const int32_t* pos_h,                 // [num_tokens] nullable
    const int32_t* pos_w,                 // [num_tokens] nullable
    __nv_bfloat16* out_bf16_576,          // [num_tokens, 576] BF16 nullable
    const Hy41BatchedKvCacheDeviceMutView* dst_cache, // nullable
    int num_tokens,
    float rms_eps,
    float theta,
    cudaStream_t stream,
    int kv_a_row_stride = static_cast<int>(Hy41Config::kKvCompressedDim));

// Multi-sequence CUDA-Graph-safe Absorbed FlashMLA Decode with Split-KV across SMs.
// Reads per-sequence lengths from `kv_cache.dev_seq_lens` on GPU.
// Supports SWA-512, full causal, per-query or per-seq broadcast sparse indices,
// optional per-seq `extra_kv_bf16` [num_seqs * extra_kv_len_per_seq, 576], and learnable sinks.
// When `split_workspace` is null, uses a bounded static device partial buffer automatically.
void launch_hy41_mla_absorbed_decode_batched(
    const __nv_bfloat16* q_absorbed,      // [Tq, H, 512] BF16
    const __nv_bfloat16* q_rope_buf,      // [Tq, H, q_rope_stride] BF16
    int q_rope_stride,                    // 256 or 64
    int q_rope_offset,                    // 192 or 0
    const Hy41BatchedKvCacheDeviceView& kv_cache,
    const int32_t* query_positions,       // [Tq] nullable (defaults to dev_seq_lens[seq] + extra - 1)
    int swa_window_size,                  // 512 for SWA, 0 for full causal / sparse
    const int32_t* sparse_indices,        // [Tq, num_sparse] or [num_seqs, num_sparse] if broadcast
    int num_sparse_indices,
    bool broadcast_sparse_indices,
    const __nv_bfloat16* extra_kv_bf16,   // [num_seqs * extra_kv_len_per_seq, 576] nullable
    int extra_kv_len_per_seq,
    const float* sinks_f32,               // [H] FP32 nullable
    const __nv_bfloat16* sinks_bf16,      // [H] BF16 nullable
    float* o_latent,                      // [Tq, H, 512] FP32
    int num_queries,
    int num_heads,
    float softmax_scale,
    void* split_workspace,                // nullable
    size_t split_workspace_bytes,
    cudaStream_t stream,
    int num_sms = kSm120DefaultSms);

// Zero-gather paged multi-sequence IndexPool scoring (BF16 Tensor Core) + 3-pass Top-511
// group selection + unconditional own-group causal append.
// Reads paged compressed group keys directly without full-history contiguous copy.
void launch_hy41_indexpool_batched(
    const __nv_bfloat16* q_idx,           // [num_queries, 16, 128] BF16
    const Hy41PagedIndexPoolDeviceView& k_pool,
    const float* head_weights,            // [num_queries, 16] FP32
    const int32_t* query_positions,       // [num_queries]
    int32_t* out_indices,                 // [num_queries, topk_tokens] int32 (-1 padded)
    void* scores_workspace,               // FP32 scratch buffer (>= max_groups_bound floats)
    size_t scores_workspace_bytes,
    int num_queries,
    int group_size,
    int topk_tokens,
    cudaStream_t stream,
    const Hy41IndexPoolTimingHooks* timing_hooks = nullptr,
    size_t* out_rounds = nullptr);

// SM120 Tensor Core (num_queries <= 64) or strided-batched cuBLAS (num_queries > 64) `absorb_q`
// with strict FP32 accumulation (zero TF32).
void launch_hy41_mla_absorb_q_gemm(
    cublasHandle_t blas,
    const __nv_bfloat16* q,               // [Tq, H, 256] BF16
    const __nv_bfloat16* kv_b_proj,       // [H * 448, 512] BF16
    __nv_bfloat16* q_absorbed,            // [Tq, H, 512] BF16
    int num_queries,
    int num_heads,
    cudaStream_t stream);

// SM120 Tensor Core with fused gate epilogue (num_queries <= 64) or strided-batched cuBLAS
// (num_queries > 64 when `bf16_workspace` holds >= num_queries * num_heads * 512 BF16)
// `unabsorb_v_gated` with strict FP32 accumulation (zero TF32).
void launch_hy41_mla_unabsorb_v_gated_gemm(
    cublasHandle_t blas,
    const float* o_latent,                // [Tq, H, 512] FP32
    const __nv_bfloat16* kv_b_proj,       // [H * 448, 512] BF16
    const __nv_bfloat16* gate,            // [Tq, H, 256] BF16 nullable
    __nv_bfloat16* out,                   // [Tq, H, 256] BF16
    void* bf16_workspace,                 // nullable
    size_t bf16_workspace_bytes,
    int num_queries,
    int num_heads,
    cudaStream_t stream);

// Direct BF16-input variant of `launch_hy41_mla_unabsorb_v_gated_gemm` (zero cast workspace).
// Uses SM120 Tensor Core with fused gate epilogue for num_queries <= 64 (or blas == nullptr)
// and strided-batched cuBLAS with strict FP32 accumulation (zero TF32) for num_queries > 64.
void launch_hy41_mla_unabsorb_v_gated_bf16_gemm(
    cublasHandle_t blas,
    const __nv_bfloat16* o_latent_bf16,   // [Tq, H, 512] BF16
    const __nv_bfloat16* kv_b_proj,       // [H * 448, 512] BF16
    const __nv_bfloat16* gate,            // [Tq, H, 256] BF16 nullable
    __nv_bfloat16* out,                   // [Tq, H, 256] BF16
    int num_queries,
    int num_heads,
    cudaStream_t stream);

// Windowed KV expansion for SWA-512 and long-context prefill:
// Expands only logical positions `[kv_start, kv_start + kv_count)` instead of full history.
void launch_hy41_mla_expand_kv_range(
    cublasHandle_t blas,
    const Hy41KvCacheDeviceView& kv_cache,
    const __nv_bfloat16* kv_b_proj,       // [H * 448, 512] BF16
    __nv_bfloat16* kv_expanded,           // [kv_count, H, 448] BF16
    __nv_bfloat16* k_rope_out,            // [kv_count, 64] BF16
    void* gather_and_gemm_workspace,
    size_t workspace_bytes,
    int kv_start,
    int kv_count,
    int num_heads,
    cudaStream_t stream,
    int num_sms = kSm120DefaultSms);

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine::hy41
