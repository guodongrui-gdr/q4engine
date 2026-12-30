#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#define Q4_GQA_HAS_CUDA 1
#else
#define Q4_GQA_HAS_CUDA 0
#endif

namespace q4::engine {

// ============================================================================
// Model-Agnostic Paged GQA / SWA / NVFP4-KV Default Configuration Constants
//
// All kernels in paged_gqa_{rmsnorm,prep,prefill,decode}.cu are parameterized
// at runtime via their Params structs (num_q_heads, num_kv_heads, head_dim,
// sliding_window, page_tokens, rope_theta, eps, attn_scale). The defaults below
// serve as architecture-agnostic fallbacks when callers omit explicit values.
// ============================================================================
inline constexpr int kGqaSm120DefaultSms = 188; // CPU/fallback SM count when runtime query unavailable
inline constexpr int kGqaDefaultHeadDim = 128;
inline constexpr int kGqaDefaultPageTokens = 256;
inline constexpr int kGqaDefaultSlidingWindow = 2048;
inline constexpr int kGqaDefaultMaxContext = 1048576;
inline constexpr float kGqaDefaultRopeTheta = 500000.0f;
inline constexpr float kGqaDefaultRmsNormEps = 1.0e-5f;
inline constexpr float kGqaDefaultPostNormEps = 1.0e-8f;

// ============================================================================
// Attention aliases for Muse Glimmer 1.5 30B and DFlash2-16.
// Retained for source/ABI compatibility with models/muse/ and tests/native/engine_gqa*_test.*.
// New model plugins should pass model-specific geometry directly via Params structs.
// ============================================================================
inline constexpr int kGqaMuseNumLayers = 52;
inline constexpr int kGqaMuseNumLocalLayers = 39;
inline constexpr int kGqaMuseNumGlobalLayers = 13;
inline constexpr int kGqaMuseHiddenSize = 6656;
inline constexpr int kGqaMuseIntermediateSize = 19968;
inline constexpr int kGqaMuseNumQHeads = 32;
inline constexpr int kGqaMuseNumKVHeads = 2;
inline constexpr int kGqaMuseGqaGroup = kGqaMuseNumQHeads / kGqaMuseNumKVHeads; // 16
inline constexpr int kGqaMuseHeadDim = kGqaDefaultHeadDim;                      // 128
inline constexpr int kGqaMuseQWidth = kGqaMuseNumQHeads * kGqaMuseHeadDim;      // 4096
inline constexpr int kGqaMuseKVWidth = kGqaMuseNumKVHeads * kGqaMuseHeadDim;    // 256
inline constexpr int kGqaMuseQkvGateWidth =
    kGqaMuseQWidth + 2 * kGqaMuseKVWidth + kGqaMuseQWidth;                      // 8704
inline constexpr int kGqaMuseGateOffsetInQkv =
    kGqaMuseQWidth + 2 * kGqaMuseKVWidth;                                       // 4608
inline constexpr int kGqaMuseSlidingWindow = kGqaDefaultSlidingWindow;          // 2048
inline constexpr int kGqaMuseDefaultPageTokens = kGqaDefaultPageTokens;         // 256
inline constexpr int kGqaMuseMaxContext = kGqaDefaultMaxContext;                // 1048576
inline constexpr float kGqaMuseRopeTheta = kGqaDefaultRopeTheta;                // 500000.0f
inline constexpr float kGqaMuseRmsNormEps = kGqaDefaultRmsNormEps;              // 1.0e-5f
inline constexpr float kGqaMusePostNormEps = kGqaDefaultPostNormEps;            // 1.0e-8f
inline constexpr float kGqaMuseQkScaleFactor = 3.87f;
// Verified Muse Glimmer softmax scale: qk_scale_factor / sqrt(head_dim) = 3.87 / sqrt(128).
inline constexpr float kGqaMuseAttnScale = 0.3420629036415923f;

// DFlash2-16 draft assistant attention aliases.
inline constexpr int kGqaMuseDFlashNumLayers = 5;
inline constexpr int kGqaMuseDFlashNumQHeads = 32;
inline constexpr int kGqaMuseDFlashNumKVHeads = 8;
inline constexpr int kGqaMuseDFlashGqaGroup =
    kGqaMuseDFlashNumQHeads / kGqaMuseDFlashNumKVHeads;                         // 4
inline constexpr int kGqaMuseDFlashHeadDim = kGqaDefaultHeadDim;                // 128
inline constexpr int kGqaMuseDFlashBlockSize = 16;
inline constexpr int kGqaMuseDFlashSlidingWindow = kGqaDefaultSlidingWindow;    // 2048

// QAT-Native NVFP4 Unit-Scale KV Cache Layout (head_dim = 128, block_size = 16):
// Per (token, kv_head) entry = 144 bytes (exact 16B aligned for every entry!):
//   [  0 ..  63] K_data  (64 bytes = 128 FP4 E2M1 nibbles, 16B aligned)
//   [ 64 .. 127] V_data  (64 bytes = 128 FP4 E2M1 nibbles, 16B aligned)
//   [128 .. 135] K_scale ( 8 bytes = 8 FP8 E4M3FN scales,  8B aligned)
//   [136 .. 143] V_scale ( 8 bytes = 8 FP8 E4M3FN scales,  8B aligned)
// 72 B/head for K, 72 B/head for V -> 3.556x smaller than BF16 (256 B/head).
inline constexpr int kGqaNvfp4GroupSize = 16;
inline constexpr int kGqaNvfp4HeadDim = 128;
inline constexpr int kGqaNvfp4DataBytesPerHead = kGqaNvfp4HeadDim / 2;              // 64
inline constexpr int kGqaNvfp4ScaleBytesPerHead =
    kGqaNvfp4HeadDim / kGqaNvfp4GroupSize;                                          // 8
inline constexpr int kGqaNvfp4HalfBytes =
    kGqaNvfp4DataBytesPerHead + kGqaNvfp4ScaleBytesPerHead;                         // 72
inline constexpr int kGqaNvfp4EntryBytes = 2 * kGqaNvfp4HalfBytes;                  // 144
inline constexpr int kGqaNvfp4KDataOffset = 0;
inline constexpr int kGqaNvfp4VDataOffset = 64;
inline constexpr int kGqaNvfp4KScaleOffset = 128;
inline constexpr int kGqaNvfp4VScaleOffset = 136;

// Layer index helpers for Muse Glimmer (3 local SWA + 1 global NoPE repeating).
inline constexpr bool gqa_is_muse_global_layer(int layer) noexcept {
    return layer >= 0 && layer < kGqaMuseNumLayers && ((layer % 4) == 3);
}

inline constexpr bool gqa_is_muse_local_layer(int layer) noexcept {
    return layer >= 0 && layer < kGqaMuseNumLayers && ((layer % 4) != 3);
}

inline constexpr int gqa_muse_global_layer_index(int layer) noexcept {
    return layer / 4;
}

inline constexpr int gqa_muse_local_layer_index(int layer) noexcept {
    return layer - (layer / 4);
}

// ============================================================================
// Attention & Normalization Enums
// ============================================================================
enum class GqaKvMode : int32_t {
    LocalSwaBf16 = 0,     // 2048-token ring buffer in BF16
    GlobalPagedBf16 = 1,  // Paged global NoPE KV cache in BF16
    GlobalPagedNvfp4 = 2, // Paged global NoPE KV cache in QAT-native NVFP4 unit-scale
};

enum class GqaQkNormKind : int32_t {
    None = 0,
    RmsNorm = 1, // x * rsqrt(mean(x^2) + eps) [* w] * scale
    L2Norm = 2,  // x * rsqrt(sum(x^2)  + eps) [* w] * scale
};

enum class GqaGateActivation : int32_t {
    None = 0,
    Sigmoid = 1, // attn_out * sigmoid(gate)
    SiLU = 2,    // attn_out * silu(gate)
};

enum class GqaRopeLayout : int32_t {
    HalfSplit = 0,   // pairs (d, d + head_dim/2), standard HF/Llama/Qwen/Muse
    Interleaved = 1, // pairs (2*d, 2*d + 1)
};

// ============================================================================
// KV Cache View Descriptors (CUDA-Graph-safe POD structs)
// ============================================================================
struct SwaRingKvView {
    void* k_base = nullptr; // __nv_bfloat16* (or uint16_t* on CPU)
    void* v_base = nullptr; // __nv_bfloat16* (or uint16_t* on CPU)
    int32_t num_kv_heads = kGqaMuseNumKVHeads;
    int32_t head_dim = kGqaMuseHeadDim;
    int32_t window_size = kGqaMuseSlidingWindow;
    int32_t layer_idx = 0; // local layer index in [0, num_local_layers)
    int64_t slot_stride_elems = 0;
    int64_t layer_stride_elems = 0;
    int64_t token_stride_elems = kGqaMuseNumKVHeads * kGqaMuseHeadDim;
    int64_t head_stride_elems = kGqaMuseHeadDim;

    // Default separate K/V pools: [max_slots, num_layers, window_size, num_kv_heads, head_dim]
    static constexpr SwaRingKvView make_separate(
        void* k_pool,
        void* v_pool,
        int32_t num_layers,
        int32_t layer_idx,
        int32_t window_size = kGqaMuseSlidingWindow,
        int32_t num_kv_heads = kGqaMuseNumKVHeads,
        int32_t head_dim = kGqaMuseHeadDim) noexcept {
        SwaRingKvView v{};
        v.k_base = k_pool;
        v.v_base = v_pool;
        v.num_kv_heads = num_kv_heads;
        v.head_dim = head_dim;
        v.window_size = window_size;
        v.layer_idx = layer_idx;
        v.head_stride_elems = head_dim;
        v.token_stride_elems = static_cast<int64_t>(num_kv_heads) * head_dim;
        v.layer_stride_elems = static_cast<int64_t>(window_size) * v.token_stride_elems;
        v.slot_stride_elems = static_cast<int64_t>(num_layers) * v.layer_stride_elems;
        return v;
    }

    // Combined single-pool K+V per layer: [max_slots, num_layers, 2, window_size, num_kv_heads, head_dim]
    static inline SwaRingKvView make_combined(
        void* kv_pool,
        int32_t num_layers,
        int32_t layer_idx,
        int32_t window_size = kGqaMuseSlidingWindow,
        int32_t num_kv_heads = kGqaMuseNumKVHeads,
        int32_t head_dim = kGqaMuseHeadDim) noexcept {
        const int64_t half_layer_elems =
            static_cast<int64_t>(window_size) * num_kv_heads * head_dim;
        SwaRingKvView v{};
        v.k_base = kv_pool;
        v.v_base = static_cast<uint16_t*>(kv_pool) + half_layer_elems;
        v.num_kv_heads = num_kv_heads;
        v.head_dim = head_dim;
        v.window_size = window_size;
        v.layer_idx = layer_idx;
        v.head_stride_elems = head_dim;
        v.token_stride_elems = static_cast<int64_t>(num_kv_heads) * head_dim;
        v.layer_stride_elems = 2 * half_layer_elems;
        v.slot_stride_elems = static_cast<int64_t>(num_layers) * v.layer_stride_elems;
        return v;
    }
};

struct PagedBf16KvView {
    void* k_base = nullptr; // __nv_bfloat16* (or uint16_t* on CPU)
    void* v_base = nullptr; // __nv_bfloat16* (or uint16_t* on CPU)
    const int32_t* page_table = nullptr; // [max_slots, max_pages_per_seq]
    int32_t max_pages_per_seq = 0;
    int32_t num_kv_heads = kGqaMuseNumKVHeads;
    int32_t head_dim = kGqaMuseHeadDim;
    int32_t page_tokens = kGqaMuseDefaultPageTokens;
    int32_t layer_idx = 0; // global layer index in [0, num_global_layers)
    int64_t page_stride_elems = 0;
    int64_t layer_stride_elems = 0;
    int64_t token_stride_elems = kGqaMuseNumKVHeads * kGqaMuseHeadDim;
    int64_t head_stride_elems = kGqaMuseHeadDim;

    // Single contiguous page buffer for O(1) COW memcpy:
    // [max_pages, num_global_layers, 2, page_tokens, num_kv_heads, head_dim] BF16
    // For Muse Glimmer (13 layers, 256 tokens, 2 kv_heads, 128 dim): 3,407,872 B/page.
    static inline PagedBf16KvView make_combined(
        void* kv_pages_pool,
        const int32_t* page_table,
        int32_t max_pages_per_seq,
        int32_t num_global_layers,
        int32_t layer_idx,
        int32_t page_tokens = kGqaMuseDefaultPageTokens,
        int32_t num_kv_heads = kGqaMuseNumKVHeads,
        int32_t head_dim = kGqaMuseHeadDim) noexcept {
        const int64_t half_layer_elems =
            static_cast<int64_t>(page_tokens) * num_kv_heads * head_dim;
        PagedBf16KvView v{};
        v.k_base = kv_pages_pool;
        v.v_base = static_cast<uint16_t*>(kv_pages_pool) + half_layer_elems;
        v.page_table = page_table;
        v.max_pages_per_seq = max_pages_per_seq;
        v.num_kv_heads = num_kv_heads;
        v.head_dim = head_dim;
        v.page_tokens = page_tokens;
        v.layer_idx = layer_idx;
        v.head_stride_elems = head_dim;
        v.token_stride_elems = static_cast<int64_t>(num_kv_heads) * head_dim;
        v.layer_stride_elems = 2 * half_layer_elems;
        v.page_stride_elems = static_cast<int64_t>(num_global_layers) * v.layer_stride_elems;
        return v;
    }

    // Separate K and V page pools: [max_pages, num_global_layers, page_tokens, num_kv_heads, head_dim]
    static constexpr PagedBf16KvView make_separate(
        void* k_pages_pool,
        void* v_pages_pool,
        const int32_t* page_table,
        int32_t max_pages_per_seq,
        int32_t num_global_layers,
        int32_t layer_idx,
        int32_t page_tokens = kGqaMuseDefaultPageTokens,
        int32_t num_kv_heads = kGqaMuseNumKVHeads,
        int32_t head_dim = kGqaMuseHeadDim) noexcept {
        PagedBf16KvView v{};
        v.k_base = k_pages_pool;
        v.v_base = v_pages_pool;
        v.page_table = page_table;
        v.max_pages_per_seq = max_pages_per_seq;
        v.num_kv_heads = num_kv_heads;
        v.head_dim = head_dim;
        v.page_tokens = page_tokens;
        v.layer_idx = layer_idx;
        v.head_stride_elems = head_dim;
        v.token_stride_elems = static_cast<int64_t>(num_kv_heads) * head_dim;
        v.layer_stride_elems = static_cast<int64_t>(page_tokens) * v.token_stride_elems;
        v.page_stride_elems = static_cast<int64_t>(num_global_layers) * v.layer_stride_elems;
        return v;
    }
};

struct PagedNvfp4KvView {
    uint8_t* kv_base = nullptr; // [max_pages, num_global_layers, page_tokens, num_kv_heads, 144]
    const int32_t* page_table = nullptr; // [max_slots, max_pages_per_seq]
    int32_t max_pages_per_seq = 0;
    int32_t num_kv_heads = kGqaMuseNumKVHeads;
    int32_t head_dim = kGqaNvfp4HeadDim; // 128
    int32_t page_tokens = kGqaMuseDefaultPageTokens;
    int32_t layer_idx = 0;
    int64_t page_stride_bytes = 0;
    int64_t layer_stride_bytes = 0;
    int64_t token_stride_bytes = kGqaMuseNumKVHeads * kGqaNvfp4EntryBytes; // 288
    int64_t head_stride_bytes = kGqaNvfp4EntryBytes;                       // 144

    static constexpr PagedNvfp4KvView make_default(
        uint8_t* kv_pages_pool,
        const int32_t* page_table,
        int32_t max_pages_per_seq,
        int32_t num_global_layers,
        int32_t layer_idx,
        int32_t page_tokens = kGqaMuseDefaultPageTokens,
        int32_t num_kv_heads = kGqaMuseNumKVHeads) noexcept {
        PagedNvfp4KvView v{};
        v.kv_base = kv_pages_pool;
        v.page_table = page_table;
        v.max_pages_per_seq = max_pages_per_seq;
        v.num_kv_heads = num_kv_heads;
        v.head_dim = kGqaNvfp4HeadDim;
        v.page_tokens = page_tokens;
        v.layer_idx = layer_idx;
        v.head_stride_bytes = kGqaNvfp4EntryBytes;
        v.token_stride_bytes = static_cast<int64_t>(num_kv_heads) * kGqaNvfp4EntryBytes;
        v.layer_stride_bytes = static_cast<int64_t>(page_tokens) * v.token_stride_bytes;
        v.page_stride_bytes = static_cast<int64_t>(num_global_layers) * v.layer_stride_bytes;
        return v;
    }

    static constexpr size_t bytes_per_page(
        int32_t num_global_layers = kGqaMuseNumGlobalLayers,
        int32_t page_tokens = kGqaMuseDefaultPageTokens,
        int32_t num_kv_heads = kGqaMuseNumKVHeads) noexcept {
        return static_cast<size_t>(num_global_layers) *
               static_cast<size_t>(page_tokens) *
               static_cast<size_t>(num_kv_heads) *
               static_cast<size_t>(kGqaNvfp4EntryBytes);
    }
};

// ============================================================================
// Adaptive SM120 Split-K Planner & Workspace Sizing (pure CPU/constexpr)
// ============================================================================
inline constexpr size_t gqa_align_up(size_t bytes, size_t alignment = 256) noexcept {
    return (bytes + alignment - 1) & ~(alignment - 1);
}

// Compute adaptive Split-K count to saturate SM120 (188 SMs) across decode/verify shapes.
// Targets 1 wave (~188 CTAs) for short/medium KV or 2 waves (~376 CTAs) for long KV,
// ensuring each split processes at least `min_tokens_per_split` KV tokens.
inline constexpr int plan_gqa_split_k(
    int total_q_tokens,
    int num_kv_heads,
    int max_kv_len,
    int max_split_k = 64,
    int num_sms = kGqaSm120DefaultSms,
    int min_tokens_per_split = 64) noexcept {
    if (total_q_tokens <= 0 || num_kv_heads <= 0 || max_split_k <= 1) {
        return 1;
    }
    const int base_ctas = total_q_tokens * num_kv_heads;
    // Target 2 waves for long context (> 4K), 1 wave otherwise to minimize combine overhead.
    const int target_ctas = (max_kv_len > 4096) ? (2 * num_sms) : num_sms;
    if (base_ctas >= target_ctas) {
        return 1;
    }
    int sk = target_ctas / base_ctas;
    if (sk < 1) sk = 1;
    if (max_kv_len > 0) {
        const int max_useful = (max_kv_len + min_tokens_per_split - 1) / min_tokens_per_split;
        if (sk > max_useful) sk = max_useful;
    }
    if (sk > max_split_k) sk = max_split_k;
    if (sk < 1) sk = 1;
    return sk;
}

struct GqaDecodeWorkspaceLayout {
    size_t partial_o_offset = 0; // [max_m, num_q_heads, max_split_k, head_dim] FP32
    size_t partial_m_offset = 0; // [max_m, num_q_heads, max_split_k] FP32
    size_t partial_l_offset = 0; // [max_m, num_q_heads, max_split_k] FP32
    size_t total_bytes = 0;
};

inline constexpr GqaDecodeWorkspaceLayout compute_gqa_decode_workspace_layout(
    int max_m,
    int num_q_heads,
    int head_dim,
    int max_split_k) noexcept {
    GqaDecodeWorkspaceLayout l{};
    if (max_m <= 0 || num_q_heads <= 0 || head_dim <= 0 || max_split_k <= 1) {
        return l;
    }
    const size_t q_splits = static_cast<size_t>(max_m) *
                            static_cast<size_t>(num_q_heads) *
                            static_cast<size_t>(max_split_k);
    const size_t o_bytes = q_splits * static_cast<size_t>(head_dim) * sizeof(float);
    const size_t ml_bytes = q_splits * sizeof(float);
    l.partial_o_offset = 0;
    l.partial_m_offset = gqa_align_up(o_bytes, 256);
    l.partial_l_offset = gqa_align_up(l.partial_m_offset + ml_bytes, 256);
    l.total_bytes = gqa_align_up(l.partial_l_offset + ml_bytes, 256);
    return l;
}

inline constexpr size_t gqa_decode_workspace_bytes(
    int max_m,
    int num_q_heads,
    int head_dim,
    int max_split_k) noexcept {
    return compute_gqa_decode_workspace_layout(max_m, num_q_heads, head_dim, max_split_k).total_bytes;
}

// Workspace size for Split-KV Prefill (long-prefix chunked/incremental prefill, D=128, GQA=16:1).
// Each (token, kv_head, split) partial stores 16x128 FP32 O (8192 B) + 16x(m,l) FP32 (128 B) = 8320 B.
inline constexpr size_t gqa_prefill_splitk_workspace_bytes(
    int total_q_tokens,
    int num_kv_heads,
    int num_splits) noexcept {
    if (total_q_tokens <= 0 || num_kv_heads <= 0 || num_splits <= 1) {
        return 0;
    }
    return gqa_align_up(
        static_cast<size_t>(total_q_tokens) *
        static_cast<size_t>(num_kv_heads) *
        static_cast<size_t>(num_splits) * 8320u,
        256u);
}

// ============================================================================
// Portable CPU Numeric & NVFP4 Unit-Scale Helpers (zero CUDA dependencies)
// ============================================================================
inline float gqa_bf16_bits_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t gqa_f32_to_bf16_bits(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

inline float gqa_bf16_round(float x) noexcept {
    return gqa_bf16_bits_to_f32(gqa_f32_to_bf16_bits(x));
}

inline float gqa_e4m3fn_to_f32(uint8_t b) noexcept {
    const uint32_t sign = static_cast<uint32_t>(b >> 7);
    const uint32_t exp = static_cast<uint32_t>((b >> 3) & 0x0Fu);
    const uint32_t mant = static_cast<uint32_t>(b & 0x07u);
    if (exp == 0x0Fu && mant == 0x07u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float val = (exp == 0)
        ? std::ldexp(static_cast<float>(mant), -9)
        : std::ldexp(static_cast<float>(8u + mant), static_cast<int>(exp) - 10);
    return sign ? -val : val;
}

inline uint8_t gqa_f32_to_e4m3fn(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    if (std::isnan(x)) return static_cast<uint8_t>(sign | 0x7Fu);
    const float ax = std::fabs(x);
    if (ax == 0.0f) return sign;
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);

    const uint32_t exp_f = (bits >> 23) & 0xFFu;
    const uint32_t mant_f = bits & 0x007FFFFFu;
    const int e = static_cast<int>(exp_f) - 127;
    if (e < -9) {
        if (ax > std::ldexp(1.0f, -10)) return static_cast<uint8_t>(sign | 0x01u);
        return sign;
    }
    if (e < -6) {
        const float scaled = std::ldexp(ax, 9);
        const float fl = std::floor(scaled);
        const float frac = scaled - fl;
        int m = static_cast<int>(fl);
        if (frac > 0.5f || (frac == 0.5f && (m & 1))) ++m;
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    uint32_t exp_o = static_cast<uint32_t>(e + 7);
    const uint32_t round_bit = 1u << 19;
    const uint32_t sticky = mant_f & (round_bit - 1u);
    uint32_t mant_o = mant_f >> 20;
    const uint32_t half = mant_f & round_bit;
    if (half && (sticky || (mant_o & 1u))) {
        ++mant_o;
        if (mant_o == 8u) {
            mant_o = 0u;
            ++exp_o;
        }
    }
    if (exp_o > 15u || (exp_o == 15u && mant_o >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (exp_o << 3) | mant_o);
}

inline constexpr std::array<float, 16> kGqaE2m1Lut = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline void gqa_nvfp4_pack_head_cpu(
    const float* src128,
    uint8_t* dst_data64,
    uint8_t* dst_scale8) noexcept {
    for (int g = 0; g < kGqaNvfp4ScaleBytesPerHead; ++g) {
        const float* grp = src128 + g * kGqaNvfp4GroupSize;
        float amax = 0.0f;
        bool has_nan = false;
        for (int i = 0; i < kGqaNvfp4GroupSize; ++i) {
            const float ax = std::fabs(grp[i]);
            if (std::isnan(ax)) {
                has_nan = true;
            } else if (ax > amax) {
                amax = ax;
            }
        }
        uint8_t sf = 0x7Fu;
        if (!has_nan) {
            const float raw_scale = std::clamp(amax * (1.0f / 6.0f), 0.001953125f, 448.0f);
            sf = gqa_f32_to_e4m3fn(raw_scale);
        }
        dst_scale8[g] = sf;
        const float s = gqa_e4m3fn_to_f32(sf);
        const float t0 = 0.25f * s;
        const float t1 = 0.75f * s;
        const float t2 = 1.25f * s;
        const float t3 = 1.75f * s;
        const float t4 = 2.50f * s;
        const float t5 = 3.50f * s;
        const float t6 = 5.00f * s;
        for (int i = 0; i < kGqaNvfp4GroupSize / 2; ++i) {
            const float v0 = grp[2 * i];
            const float ax0 = std::fabs(v0);
            const uint32_t c0 = static_cast<uint32_t>(ax0 > t0) +
                                static_cast<uint32_t>(ax0 >= t1) +
                                static_cast<uint32_t>(ax0 > t2) +
                                static_cast<uint32_t>(ax0 >= t3) +
                                static_cast<uint32_t>(ax0 > t4) +
                                static_cast<uint32_t>(ax0 >= t5) +
                                static_cast<uint32_t>(ax0 > t6);
            const uint8_t lo = static_cast<uint8_t>(
                c0 | ((std::bit_cast<uint32_t>(v0) >> 28) & 8u));

            const float v1 = grp[2 * i + 1];
            const float ax1 = std::fabs(v1);
            const uint32_t c1 = static_cast<uint32_t>(ax1 > t0) +
                                static_cast<uint32_t>(ax1 >= t1) +
                                static_cast<uint32_t>(ax1 > t2) +
                                static_cast<uint32_t>(ax1 >= t3) +
                                static_cast<uint32_t>(ax1 > t4) +
                                static_cast<uint32_t>(ax1 >= t5) +
                                static_cast<uint32_t>(ax1 > t6);
            const uint8_t hi = static_cast<uint8_t>(
                c1 | ((std::bit_cast<uint32_t>(v1) >> 28) & 8u));
            dst_data64[g * 8 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

inline void gqa_nvfp4_unpack_head_cpu(
    const uint8_t* src_data64,
    const uint8_t* src_scale8,
    float* dst128) noexcept {
    for (int g = 0; g < kGqaNvfp4ScaleBytesPerHead; ++g) {
        const float s = gqa_e4m3fn_to_f32(src_scale8[g]);
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = src_data64[g * 8 + i];
            dst128[g * 16 + 2 * i] = kGqaE2m1Lut[b & 0x0Fu] * s;
            dst128[g * 16 + 2 * i + 1] = kGqaE2m1Lut[(b >> 4) & 0x0Fu] * s;
        }
    }
}

inline float gqa_gate_act_cpu(float g, GqaGateActivation act) noexcept {
    if (act == GqaGateActivation::Sigmoid) {
        return 1.0f / (1.0f + std::exp(-g));
    }
    if (act == GqaGateActivation::SiLU) {
        return g / (1.0f + std::exp(-g));
    }
    return 1.0f;
}

// ============================================================================
// Pure CPU Reference Implementations (strict FP32 accumulation)
// ============================================================================
inline void gqa_rmsnorm_cpu(
    const float* x,
    const float* weight,
    float* out,
    int num_tokens,
    int hidden_size,
    float eps,
    bool add_unit_offset = false) {
    for (int t = 0; t < num_tokens; ++t) {
        const float* xr = x + static_cast<size_t>(t) * hidden_size;
        float* orow = out + static_cast<size_t>(t) * hidden_size;
        double sq = 0.0;
        for (int h = 0; h < hidden_size; ++h) {
            sq += static_cast<double>(xr[h]) * static_cast<double>(xr[h]);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / hidden_size) + eps);
        for (int h = 0; h < hidden_size; ++h) {
            const float w = weight ? (add_unit_offset ? (1.0f + weight[h]) : weight[h]) : 1.0f;
            orow[h] = xr[h] * inv * w;
        }
    }
}

inline void gqa_fused_post_norm_residual_pre_norm_cpu(
    float* x_inout,
    const float* y_in,
    const float* w_post,
    const float* w_pre,
    float* norm_out,
    int num_tokens,
    int hidden_size,
    float post_eps,
    float pre_eps,
    bool post_unit_offset = false,
    bool pre_unit_offset = false,
    bool round_residual_bf16 = true) {
    for (int t = 0; t < num_tokens; ++t) {
        float* xr = x_inout + static_cast<size_t>(t) * hidden_size;
        const float* yr = y_in + static_cast<size_t>(t) * hidden_size;
        float* nr = norm_out ? (norm_out + static_cast<size_t>(t) * hidden_size) : nullptr;
        double sq_y = 0.0;
        for (int h = 0; h < hidden_size; ++h) {
            sq_y += static_cast<double>(yr[h]) * static_cast<double>(yr[h]);
        }
        const float inv_y = 1.0f / std::sqrt(static_cast<float>(sq_y / hidden_size) + post_eps);
        double sq_x = 0.0;
        for (int h = 0; h < hidden_size; ++h) {
            const float wp = w_post ? (post_unit_offset ? (1.0f + w_post[h]) : w_post[h]) : 1.0f;
            float xn = xr[h] + yr[h] * inv_y * wp;
            if (round_residual_bf16) {
                xn = gqa_bf16_round(xn);
            }
            xr[h] = xn;
            sq_x += static_cast<double>(xn) * static_cast<double>(xn);
        }
        if (nr != nullptr) {
            const float inv_x = 1.0f / std::sqrt(static_cast<float>(sq_x / hidden_size) + pre_eps);
            for (int h = 0; h < hidden_size; ++h) {
                const float wpr = w_pre ? (pre_unit_offset ? (1.0f + w_pre[h]) : w_pre[h]) : 1.0f;
                nr[h] = xr[h] * inv_x * wpr;
            }
        }
    }
}

inline void gqa_apply_qk_norm_rope_head_cpu(
    float* head,
    int head_dim,
    GqaQkNormKind norm_kind,
    float norm_eps,
    const float* norm_weight,
    bool norm_unit_offset,
    float post_norm_scale,
    bool apply_rope,
    int32_t position,
    float rope_theta,
    GqaRopeLayout rope_layout) {
    if (norm_kind != GqaQkNormKind::None) {
        double sq = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            sq += static_cast<double>(head[d]) * static_cast<double>(head[d]);
        }
        const float denom = (norm_kind == GqaQkNormKind::RmsNorm)
            ? (static_cast<float>(sq / head_dim) + norm_eps)
            : (static_cast<float>(sq) + norm_eps);
        const float inv = (1.0f / std::sqrt(denom)) * post_norm_scale;
        for (int d = 0; d < head_dim; ++d) {
            const float w = norm_weight
                ? (norm_unit_offset ? (1.0f + norm_weight[d]) : norm_weight[d])
                : 1.0f;
            head[d] = head[d] * inv * w;
        }
    } else if (post_norm_scale != 1.0f) {
        for (int d = 0; d < head_dim; ++d) {
            head[d] *= post_norm_scale;
        }
    }

    if (apply_rope) {
        const int half = head_dim / 2;
        for (int d = 0; d < half; ++d) {
            const double inv_freq = std::pow(
                static_cast<double>(rope_theta),
                -2.0 * static_cast<double>(d) / static_cast<double>(head_dim));
            const double angle = static_cast<double>(position) * inv_freq;
            const float c = static_cast<float>(std::cos(angle));
            const float s = static_cast<float>(std::sin(angle));
            if (rope_layout == GqaRopeLayout::HalfSplit) {
                const float x0 = head[d];
                const float x1 = head[d + half];
                head[d] = x0 * c - x1 * s;
                head[d + half] = x1 * c + x0 * s;
            } else {
                const float x0 = head[2 * d];
                const float x1 = head[2 * d + 1];
                head[2 * d] = x0 * c - x1 * s;
                head[2 * d + 1] = x1 * c + x0 * s;
            }
        }
    }
}

// Single-sequence exact FP32 GQA reference (supports causal, SWA window, optional gate, optional sinks).
// q:          [q_len, num_q_heads, head_dim]
// k, v:       [kv_len, num_kv_heads, head_dim]
// gate:       optional [q_len, num_q_heads, head_dim]
// out:        [q_len, num_q_heads, head_dim]
// attn_sinks: optional [num_q_heads] learnable logit sink appended to softmax denominator (V=0).
// Token qi attends causally to k_pos in [win_start, q_pos], where q_pos = (kv_len - q_len) + qi.
// If sliding_window > 0: win_start = max(0, q_pos - sliding_window + 1), else 0.
inline void gqa_attention_seq_cpu(
    const float* q,
    const float* k,
    const float* v,
    const float* gate,
    float* out,
    int q_len,
    int kv_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float attn_scale,
    int sliding_window = 0,
    GqaGateActivation gate_act = GqaGateActivation::None,
    bool causal = true,
    const float* attn_sinks = nullptr) {
    const int gqa_group = num_q_heads / num_kv_heads;
    std::vector<float> scores(static_cast<size_t>(kv_len));
    for (int qi = 0; qi < q_len; ++qi) {
        const int q_pos = (kv_len - q_len) + qi;
        const int k_end = causal ? (q_pos + 1) : kv_len;
        const int k_start = (sliding_window > 0)
            ? std::max(0, q_pos - sliding_window + 1)
            : 0;
        for (int qh = 0; qh < num_q_heads; ++qh) {
            const int kvh = qh / gqa_group;
            const float* q_ptr =
                q + (static_cast<size_t>(qi) * num_q_heads + qh) * head_dim;
            float max_s = attn_sinks ? attn_sinks[qh] : -std::numeric_limits<float>::infinity();
            for (int ki = k_start; ki < k_end; ++ki) {
                const float* k_ptr =
                    k + (static_cast<size_t>(ki) * num_kv_heads + kvh) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_ptr[d] * k_ptr[d];
                }
                const float s = dot * attn_scale;
                scores[ki] = s;
                if (s > max_s) max_s = s;
            }
            double sum_exp = attn_sinks ? std::exp(static_cast<double>(attn_sinks[qh] - max_s)) : 0.0;
            for (int ki = k_start; ki < k_end; ++ki) {
                const float p = std::exp(scores[ki] - max_s);
                scores[ki] = p;
                sum_exp += static_cast<double>(p);
            }
            const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
            float* o_ptr =
                out + (static_cast<size_t>(qi) * num_q_heads + qh) * head_dim;
            const float* g_ptr = gate
                ? (gate + (static_cast<size_t>(qi) * num_q_heads + qh) * head_dim)
                : nullptr;
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int ki = k_start; ki < k_end; ++ki) {
                    const float* v_ptr =
                        v + (static_cast<size_t>(ki) * num_kv_heads + kvh) * head_dim;
                    acc += static_cast<double>(scores[ki]) * static_cast<double>(v_ptr[d]);
                }
                float val = static_cast<float>(acc) * inv_sum;
                if (g_ptr != nullptr && gate_act != GqaGateActivation::None) {
                    val *= gqa_gate_act_cpu(g_ptr[d], gate_act);
                }
                o_ptr[d] = val;
            }
        }
    }
}

// Standard Pre-Norm fused residual add + optional bias + optional RMSNorm CPU reference:
//   x_inout[m, h] += y_in[m, h] + (y_bias ? y_bias[h] : 0)
//   if (norm_out) norm_out[m, h] = rmsnorm(x_inout[m, :], weight, eps)
inline void gqa_residual_add_rmsnorm_cpu(
    float* x_inout,
    const float* y_in,
    const float* y_bias,
    const float* weight,
    float* norm_out,
    int num_tokens,
    int hidden_size,
    float eps,
    bool add_unit_offset = false,
    bool round_residual_bf16 = true) {
    for (int t = 0; t < num_tokens; ++t) {
        float* xr = x_inout + static_cast<size_t>(t) * hidden_size;
        const float* yr = y_in + static_cast<size_t>(t) * hidden_size;
        float* nr = norm_out ? (norm_out + static_cast<size_t>(t) * hidden_size) : nullptr;
        double sq_x = 0.0;
        for (int h = 0; h < hidden_size; ++h) {
            const float b = y_bias ? y_bias[h] : 0.0f;
            float xv = xr[h] + yr[h] + b;
            if (round_residual_bf16) {
                xv = gqa_bf16_round(xv);
            }
            xr[h] = xv;
            sq_x += static_cast<double>(xv) * static_cast<double>(xv);
        }
        if (nr != nullptr) {
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq_x / hidden_size) + eps);
            for (int h = 0; h < hidden_size; ++h) {
                const float w = weight ? (add_unit_offset ? (1.0f + weight[h]) : weight[h]) : 1.0f;
                nr[h] = xr[h] * inv * w;
            }
        }
    }
}

// ============================================================================
// CUDA Kernel Parameter Structs & Launch API
// ============================================================================
#if Q4_GQA_HAS_CUDA

struct GqaRmsNormParams {
    const __nv_bfloat16* x = nullptr;       // [num_tokens, hidden_size]
    const __nv_bfloat16* weight = nullptr;  // [hidden_size] (nullable -> 1.0)
    __nv_bfloat16* out = nullptr;           // [num_tokens, hidden_size]
    int32_t num_tokens = 0;
    int32_t hidden_size = kGqaMuseHiddenSize;
    float eps = kGqaMuseRmsNormEps;
    bool add_unit_offset = false;
    bool pdl_wait = false;
    bool pdl_trigger = false;
};

// Standard Pre-Norm fused residual add + optional bias + optional RMSNorm:
//   x_inout[m, :] += y_in[m, :] + (y_bias ? y_bias[:] : 0)
//   if (norm_out) norm_out[m, :] = rmsnorm(x_inout[m, :], weight, eps)
struct GqaResidualRmsNormParams {
    __nv_bfloat16* x_inout = nullptr;       // [num_tokens, hidden_size]
    const __nv_bfloat16* y_in = nullptr;    // [num_tokens, hidden_size]
    const __nv_bfloat16* y_bias = nullptr;  // optional [hidden_size]
    const __nv_bfloat16* weight = nullptr;  // optional [hidden_size] (nullptr -> 1.0)
    __nv_bfloat16* norm_out = nullptr;      // optional [num_tokens, hidden_size] (nullptr -> skip norm)
    int32_t num_tokens = 0;
    int32_t hidden_size = 0;
    float eps = kGqaDefaultRmsNormEps;
    bool add_unit_offset = false;
    bool pdl_wait = false;
    bool pdl_trigger = false;
};

// x[m, :] = x[m, :] + post_norm(y[m, :], w_post, post_eps)
// Optional: if norm_out != nullptr, norm_out[m, :] = pre_norm(x[m, :], w_pre, pre_eps)
struct GqaFusedNormResidualParams {
    __nv_bfloat16* x_inout = nullptr;           // [num_tokens, hidden_size]
    const __nv_bfloat16* y_in = nullptr;        // [num_tokens, hidden_size]
    const __nv_bfloat16* w_post = nullptr;      // [hidden_size] (nullable)
    const __nv_bfloat16* w_pre = nullptr;       // [hidden_size] (nullable, used if norm_out != nullptr)
    __nv_bfloat16* norm_out = nullptr;          // [num_tokens, hidden_size] (nullptr -> skip pre-norm)
    int32_t num_tokens = 0;
    int32_t hidden_size = kGqaMuseHiddenSize;
    float post_eps = kGqaMusePostNormEps;
    float pre_eps = kGqaMuseRmsNormEps;
    bool post_unit_offset = false;
    bool pre_unit_offset = false;
    bool pdl_wait = false;
    bool pdl_trigger = false;
};

struct GqaQkvPrepParams {
    // Fused input row: [Q (Q*D) | K (KV*D) | V (KV*D) | optional Gate (Q*D)]
    const __nv_bfloat16* qkv_in = nullptr; // [num_tokens, qkv_row_stride]
    __nv_bfloat16* q_out = nullptr;        // [num_tokens, num_q_heads, head_dim]
    const __nv_bfloat16* q_norm_weight = nullptr; // [head_dim] or nullptr (weightless)
    const __nv_bfloat16* k_norm_weight = nullptr; // [head_dim] or nullptr (weightless)
    const int32_t* positions = nullptr;    // [num_tokens] logical positions
    const int32_t* slot_ids = nullptr;     // [num_tokens] slot IDs (SWA slot or page_table row)

    int32_t num_tokens = 0;
    int32_t qkv_row_stride = kGqaMuseQkvGateWidth; // 8704 for fused QKV+Gate; Q*D+2*KV*D otherwise
    int32_t num_q_heads = kGqaMuseNumQHeads;
    int32_t num_kv_heads = kGqaMuseNumKVHeads;
    int32_t head_dim = kGqaMuseHeadDim;

    GqaQkNormKind qk_norm_kind = GqaQkNormKind::RmsNorm;
    float qk_norm_eps = kGqaMuseRmsNormEps;
    bool qk_norm_unit_offset = false;
    float q_post_norm_scale = 1.0f;
    float k_post_norm_scale = 1.0f;

    bool apply_rope = true; // true for Local SWA layers, false for Global NoPE layers
    float rope_theta = kGqaMuseRopeTheta;
    GqaRopeLayout rope_layout = GqaRopeLayout::HalfSplit;

    GqaKvMode kv_mode = GqaKvMode::LocalSwaBf16;
    SwaRingKvView swa_kv{};
    PagedBf16KvView paged_bf16_kv{};
    PagedNvfp4KvView paged_nvfp4_kv{};

    bool pdl_wait = false;
    bool pdl_trigger = false;

    // Optional extensions (default-null / default-1.0 preserves full backward compatibility):
    // - qkv_bias: [num_q_heads*head_dim + 2*num_kv_heads*head_dim] BF16 bias added before norm/RoPE.
    // - rope_inv_freq: [head_dim / 2] FP32 device table (YaRN / custom frequencies; nullptr uses theta).
    // - rope_concentration: magnitude multiplier applied to both cos and sin (YaRN mscale).
    // - k_chunk_out / v_chunk_out: when non-null on LocalSwaBf16, writes rotated chunk K/V
    //   contiguously [num_tokens, num_kv_heads, head_dim] instead of writing into the SWA ring.
    const __nv_bfloat16* qkv_bias = nullptr;
    const float* rope_inv_freq = nullptr;
    float rope_concentration = 1.0f;
    __nv_bfloat16* k_chunk_out = nullptr;
    __nv_bfloat16* v_chunk_out = nullptr;
};

// Commits trailing min(q_len, swa_kv.window_size) tokens per sequence from contiguous
// chunk K/V scratch buffers into the physical SWA ring at (pos % swa_kv.window_size).
struct GqaSwaRingCommitTailParams {
    const __nv_bfloat16* k_chunk = nullptr; // [total_q_tokens, num_kv_heads, head_dim]
    const __nv_bfloat16* v_chunk = nullptr; // [total_q_tokens, num_kv_heads, head_dim]
    const int32_t* cu_q_seqlens = nullptr;  // [num_seqs + 1]
    const int32_t* seq_slot_ids = nullptr;  // [num_seqs]
    const int32_t* seq_kv_lens = nullptr;   // [num_seqs] total KV length incl. current Q chunk
    int32_t num_seqs = 0;
    SwaRingKvView swa_kv{};
    bool pdl_wait = false;
    bool pdl_trigger = false;
};

struct GqaPrefillParams {
    const __nv_bfloat16* q = nullptr;       // [total_q_tokens, num_q_heads, head_dim]
    const __nv_bfloat16* gate = nullptr;    // optional [total_q_tokens, gate_row_stride] (starting at gate[0])
    __nv_bfloat16* out = nullptr;           // [total_q_tokens, num_q_heads, head_dim]
    const int32_t* cu_q_seqlens = nullptr;  // [num_seqs + 1] cumulative query token offsets
    const int32_t* seq_slot_ids = nullptr;  // [num_seqs] slot IDs
    const int32_t* seq_kv_lens = nullptr;   // [num_seqs] total KV length incl. current Q tokens

    int32_t num_seqs = 0;
    int32_t max_q_len = 0;                  // host upper bound used for dispatch and Split-KV planning
    int32_t gate_row_stride = kGqaMuseQkvGateWidth; // stride between consecutive tokens in gate
    int32_t num_q_heads = kGqaMuseNumQHeads;
    int32_t num_kv_heads = kGqaMuseNumKVHeads;
    int32_t head_dim = kGqaMuseHeadDim;

    float attn_scale = kGqaMuseAttnScale;   // verified Muse: 3.87 / sqrt(128)
    int32_t sliding_window = kGqaMuseSlidingWindow; // 0 = full causal (Global NoPE)
    GqaGateActivation gate_act = GqaGateActivation::None;

    GqaKvMode kv_mode = GqaKvMode::LocalSwaBf16;
    SwaRingKvView swa_kv{};
    PagedBf16KvView paged_bf16_kv{};
    PagedNvfp4KvView paged_nvfp4_kv{};

    bool pdl_wait = false;
    bool pdl_trigger = false;

    // Optional Split-KV Prefill scratch (nullable -> zero-workspace Br=8 path).
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    int32_t max_kv_len_hint = 0; // optional host upper bound on kv_len for Split-KV planning
    // Optional tighter per-sequence upper bound for grid.x only. Must cover every
    // cu_q_seqlens[i+1] - cu_q_seqlens[i]. Zero uses max_q_len.
    int32_t grid_max_q_len = 0;

    // Optional extensions (default-null preserves full backward compatibility):
    // - attn_sinks: [num_q_heads] BF16 learnable per-head sink logits joined in softmax denominator.
    // - k_chunk / v_chunk: when non-null on LocalSwaBf16, reads k_pos < (seq_kv_len - q_len) from
    //   swa_kv ring and k_pos >= (seq_kv_len - q_len) from contiguous [total_q_tokens, KV, D] buffers.
    const __nv_bfloat16* attn_sinks = nullptr;
    const __nv_bfloat16* k_chunk = nullptr;
    const __nv_bfloat16* v_chunk = nullptr;
};

struct GqaDecodeParams {
    const __nv_bfloat16* q = nullptr;       // [batch_size * tokens_per_seq, num_q_heads, head_dim]
    const __nv_bfloat16* gate = nullptr;    // optional [batch_size * tokens_per_seq, gate_row_stride]
    __nv_bfloat16* out = nullptr;           // [batch_size * tokens_per_seq, num_q_heads, head_dim]
    const int32_t* slot_ids = nullptr;      // [batch_size]
    const int32_t* kv_lens = nullptr;       // [batch_size] total KV len incl. tokens_per_seq query tokens
    void* workspace = nullptr;              // pre-allocated scratch for split_k > 1
    size_t workspace_bytes = 0;

    int32_t batch_size = 0;                 // B (number of sequences)
    int32_t tokens_per_seq = 1;             // 1 for AR decode; K (e.g. 16) for DFlash2 verify!
    int32_t max_kv_len_hint = 0;            // host hint for adaptive split_k (0 => auto wave-aligned)
    int32_t max_split_k = 64;               // upper bound matching workspace allocation
    int32_t gate_row_stride = kGqaMuseQkvGateWidth;
    int32_t num_q_heads = kGqaMuseNumQHeads;
    int32_t num_kv_heads = kGqaMuseNumKVHeads;
    int32_t head_dim = kGqaMuseHeadDim;

    float attn_scale = kGqaMuseAttnScale;   // verified Muse: 3.87 / sqrt(128)
    int32_t sliding_window = kGqaMuseSlidingWindow; // 0 = full causal (Global NoPE)
    GqaGateActivation gate_act = GqaGateActivation::None;

    GqaKvMode kv_mode = GqaKvMode::LocalSwaBf16;
    SwaRingKvView swa_kv{};
    PagedBf16KvView paged_bf16_kv{};
    PagedNvfp4KvView paged_nvfp4_kv{};

    bool pdl_wait = false;
    bool pdl_trigger = false;

    // Optional [num_q_heads] BF16 learnable per-head sink logits joined in softmax denominator.
    const __nv_bfloat16* attn_sinks = nullptr;
};

// DFlash2-16 5-layer bidirectional-block + causal-context SWA-2048 GQA attention
// Supports Q=32, KV=8 (GQA 4:1), head_dim=128, block_size=16 (or arbitrary B, K).
struct DFlash2GqaAttnParams {
    const __nv_bfloat16* q = nullptr;       // [batch_size, block_size, num_q_heads, head_dim]
    const __nv_bfloat16* k_block = nullptr; // [batch_size, block_size, num_kv_heads, head_dim]
    const __nv_bfloat16* v_block = nullptr; // [batch_size, block_size, num_kv_heads, head_dim]
    __nv_bfloat16* out = nullptr;           // [batch_size, block_size, num_q_heads, head_dim]
    const int32_t* slot_ids = nullptr;      // [batch_size]
    const int32_t* ctx_lens = nullptr;      // [batch_size] committed prefix context lengths in ctx_kv
    void* workspace = nullptr;              // optional split-K workspace (nullable -> split_k = 1)
    size_t workspace_bytes = 0;

    SwaRingKvView ctx_kv{};                 // 2048-ring BF16 Draft KV cache
    int32_t batch_size = 0;                 // B = 1..8+
    int32_t block_size = kGqaMuseDFlashBlockSize; // K = 16
    int32_t num_q_heads = kGqaMuseDFlashNumQHeads;
    int32_t num_kv_heads = kGqaMuseDFlashNumKVHeads;
    int32_t head_dim = kGqaMuseDFlashHeadDim;
    float attn_scale = 0.08838834764831845f;
    int32_t sliding_window = kGqaMuseDFlashSlidingWindow; // total visible window (ctx + block <= sliding_window)
    int32_t max_ctx_len_hint = 2048;
    int32_t max_split_k = 16;
    bool pdl_wait = false;
    bool pdl_trigger = false;
};

enum class Nvfp4ActScaleMode : uint8_t;

// Launch functions (defined across paged_gqa_{rmsnorm,prep,prefill,decode}.cu)
void launch_gqa_rmsnorm(const GqaRmsNormParams& params, cudaStream_t stream);
void launch_gqa_residual_add_rmsnorm(const GqaResidualRmsNormParams& params, cudaStream_t stream);
void launch_gqa_fused_norm_residual(const GqaFusedNormResidualParams& params, cudaStream_t stream);
// Fused PostNorm + Residual + PreNorm -> direct NVFP4 [M, H/2] + SF.
// Bit-exact (0 byte diffs) vs launch_gqa_fused_norm_residual + quantize_bf16_to_nvfp4_swizzled.
// Optional: norm.norm_out == nullptr skips BF16 norm output write (4x less output traffic).
void launch_gqa_fused_norm_residual_to_nvfp4(
    const GqaFusedNormResidualParams& norm,
    uint8_t* fp4_out,
    uint8_t* sf_out,
    float* out_row_s2,
    float a_gscale,
    const float* a_gscale_dev,
    Nvfp4ActScaleMode mode,
    bool swizzled_sf,
    cudaStream_t stream);
void launch_gqa_qkv_prep(const GqaQkvPrepParams& params, cudaStream_t stream);
void launch_gqa_swa_ring_commit_tail(const GqaSwaRingCommitTailParams& params, cudaStream_t stream);
void launch_gqa_prefill(const GqaPrefillParams& params, cudaStream_t stream);
void launch_gqa_decode(const GqaDecodeParams& params, cudaStream_t stream);
void launch_dflash2_gqa_attn(const DFlash2GqaAttnParams& params, cudaStream_t stream);

#endif // Q4_GQA_HAS_CUDA

} // namespace q4::engine
