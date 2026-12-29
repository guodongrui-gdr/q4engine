#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__) || (defined(__has_include) && __has_include(<cuda_runtime.h>))
#include <cuda_runtime.h>
#define Q4_QSA_HAS_CUDA_RUNTIME 1
#else
#define Q4_QSA_HAS_CUDA_RUNTIME 0
#endif

namespace q4::engine {

// ============================================================================
// Qwen4-35B-A3B-FP8 QSA architectural constants (TP=1, text + 2D M-RoPE)
// ============================================================================
inline constexpr int kQsaNumLayers = 10;
inline constexpr std::array<int, kQsaNumLayers> kQsaLayers = {
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39};

inline constexpr int kQsaMaxContext = 1048576;       // 1M full context
inline constexpr int kQsaPageSize = 2112;            // main KV page size (tokens)
inline constexpr int kQsaCompressRatio = 4;          // 4 tokens per compressed block
inline constexpr int kQsaBlocksPerPage = kQsaPageSize / kQsaCompressRatio;  // 528
inline constexpr int kQsaMaxPages = (kQsaMaxContext + kQsaPageSize - 1) / kQsaPageSize;  // 497
inline constexpr int kQsaMaxCompressedBlocks = kQsaMaxContext / kQsaCompressRatio;       // 262144
inline constexpr int kQsaTopKBlocks = 512;           // top-512 compressed blocks
inline constexpr int kQsaTopKTokens = kQsaTopKBlocks * kQsaCompressRatio;  // 2048 tokens
inline constexpr int kQsaMaxSelectedTokens =
    kQsaTopKTokens + (kQsaCompressRatio - 1);        // 2051

inline constexpr int kQsaNumQHeads = 16;
inline constexpr int kQsaNumKVHeads = 2;
inline constexpr int kQsaGqaGroup = kQsaNumQHeads / kQsaNumKVHeads;  // 8
inline constexpr int kQsaHeadDim = 256;
inline constexpr int kQsaQkvWidth = 2 * (kQsaNumQHeads + kQsaNumKVHeads) * kQsaHeadDim;  // 9216
inline constexpr int kQsaOProjWidth = kQsaNumQHeads * kQsaHeadDim;                        // 4096

inline constexpr int kQsaIndexHeads = 4;
inline constexpr int kQsaIndexDim = 128;
inline constexpr int kQsaIndexQkvWidth = (kQsaIndexHeads + 1) * kQsaIndexDim;  // 640

inline constexpr int kQsaRopeDim = 64;
inline constexpr int kQsaRopeHalf = kQsaRopeDim / 2;  // 32
inline constexpr float kQsaRopeBase = 10000000.0f;    // 1e7
inline constexpr int kQsaMRopeT = 11;
inline constexpr int kQsaMRopeH = 11;
inline constexpr int kQsaMRopeW = 10;
inline constexpr float kQsaRmsEps = 1e-6f;
inline constexpr float kQsaAttnScale = 0.0625f;       // 256^-0.5

// NVFP4 packed row layout per KV head: 128 packed E2M1 bytes + 16 E4M3FN scale bytes = 144 bytes.
// Combined K+V per (token, kv_head): 288 bytes.
// Main KV cache tensor shape: [num_pages, 2112, 2, 288] uint8.
inline constexpr int kQsaNvfp4GroupSize = 16;
inline constexpr int kQsaNvfp4DataBytes = kQsaHeadDim / 2;                // 128
inline constexpr int kQsaNvfp4ScaleBytes = kQsaHeadDim / kQsaNvfp4GroupSize;  // 16
inline constexpr int kQsaNvfp4HalfBytes = kQsaNvfp4DataBytes + kQsaNvfp4ScaleBytes;  // 144
inline constexpr int kQsaNvfp4EntryBytes = 2 * kQsaNvfp4HalfBytes;        // 288
inline constexpr int kQsaMainKvPageBytes =
    kQsaPageSize * kQsaNumKVHeads * kQsaNvfp4EntryBytes;

// Indexer KV cache tensor shape: [num_pages, 528, 1, 128] uint8 (FP8 E4M3FN).
inline constexpr int kQsaIndexKvPageBytes = kQsaBlocksPerPage * kQsaIndexDim;

// Inline query-key geometry helper
inline constexpr bool is_qsa_layer(int layer) noexcept {
    return layer >= 3 && layer < 40 && ((layer - 3) % 4 == 0);
}

struct QsaGeometry {
    int visible_blocks = 0;   // complete 4-token blocks <= position
    int chosen_blocks = 0;    // min(visible_blocks, 512)
    int tail_tokens = 0;      // open causal tail length in [0, 3]
    int attended_tokens = 0;  // chosen_blocks * 4 + tail_tokens
    int page_index = 0;       // position / 2112
    int page_offset = 0;      // position % 2112
};

// Causal visibility geometry for a 0-indexed logical token position.
inline constexpr QsaGeometry qsa_geometry(int position) {
    if (position < 0 || position >= kQsaMaxContext) {
        throw std::out_of_range("QSA position out of [0, 1048576)");
    }
    const int seq_len = position + 1;
    const int visible = seq_len / kQsaCompressRatio;
    const int chosen = visible < kQsaTopKBlocks ? visible : kQsaTopKBlocks;
    const int tail = seq_len % kQsaCompressRatio;
    return QsaGeometry{
        visible,
        chosen,
        tail,
        chosen * kQsaCompressRatio + tail,
        position / kQsaPageSize,
        position % kQsaPageSize,
    };
}

// Completed compression group range [first_group, end_group) for appended chunk [chunk_start, chunk_end].
inline constexpr std::pair<int, int> qsa_completed_groups(int chunk_start, int chunk_end) {
    if (chunk_start < 0 || chunk_end < chunk_start || chunk_end >= kQsaMaxContext) {
        throw std::out_of_range("QSA chunk range invalid");
    }
    return {chunk_start / kQsaCompressRatio, (chunk_end + 1) / kQsaCompressRatio};
}

// Computes a tight upper bound on newly completed 4-token compression groups per
// sequence for batched QSA prefill.
// Even when a sequence has an existing 1..3 token tail (past_len % 4 in {0,1,2,3}),
// appending q tokens completes floor((past_len + q) / 4) - floor(past_len / 4)
// <= floor((3 + q) / 4) = (q + 3) / 4 groups.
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

// Recommended FlashDecoding split-K count tuned to saturate SM120 (188 SMs default, 2 KV heads).
// 目标是将总线程块数（查询数 * KV 头数 * 拆分数）尽量控制在不超过 SM 数量的单轮调度内，
// 使计算负载均衡，同时兼容 2 的幂次批大小，并照顾 B={3,6} 与 MTP 投机验证的查询数 M。
inline constexpr int qsa_default_split_k(int num_queries, int num_sms = 188) noexcept {
    if (num_queries <= 0) return 1;
    const int sms = (num_sms > 0) ? num_sms : 188;
    if (sms == 188) {
        if (num_queries == 1) return 94;   // 1 * 2 * 94 = 188 个线程块（恰好用满一轮 SM）
        if (num_queries == 2) return 47;   // 2 * 2 * 47 = 188 个线程块
        if (num_queries == 3) return 31;   // 3 * 2 * 31 = 186 个线程块（恰好一轮）
        if (num_queries == 4) return 24;   // 4 * 2 * 24 = 192 个线程块（在启动器里限成一轮）
        if (num_queries == 5) return 18;   // 5 * 2 * 18 = 180 个线程块（单路投机 4 步）
        if (num_queries == 6) return 15;   // 6 * 2 * 15 = 180 个线程块（6 并发解码或 2 并发投机 2 步）
        if (num_queries == 7) return 13;   // 7 * 2 * 13 = 182 个线程块
        if (num_queries == 8) return 12;   // 8 * 2 * 12 = 192 个线程块（在启动器里限成一轮）
        if (num_queries < 16) return 188 / (num_queries * kQsaNumKVHeads);  // M=12 -> 7（168 个线程块）
        if (num_queries == 16) return 6;   // 16 * 2 * 6 = 192 个线程块（在启动器里限成一轮）
        if (num_queries < 32) {
            const int w = 188 / (num_queries * kQsaNumKVHeads);
            return w > 3 ? w : 3;          // M=18->5 (180), M=20->4 (160), M=24->3 (144)
        }
        if (num_queries == 32) return 3;   // 32 * 2 * 3 = 192 个线程块（在启动器里限成一轮）
        if (num_queries <= 64) return 2;   // 33..64 -> 132..256 个线程块（B=64 时 256 个线程块覆盖 188 个 SM）
        return 1;
    }
    const int denom = num_queries * kQsaNumKVHeads;
    if (num_queries <= 64) {
        const int sk = sms / denom;
        if (sk >= 2) return (sk > 94) ? 94 : sk;
        return (denom <= sms * 2) ? 2 : 1;
    }
    return 1;
}

// 在调用方预分配的 split_k 临时缓冲区上限内，计算与单轮 SM 调度对齐的有效 split-K 值。
inline constexpr int qsa_effective_split_k(
    int num_queries, int max_split_k, int num_sms = 188) noexcept {
    if (num_queries <= 0 || max_split_k <= 1) return 1;
    const int sms = (num_sms > 0) ? num_sms : 188;
    int eff = max_split_k;
    if (num_queries == 1 && eff > 65) {
        return 65;  // 130 个线程块：512 个块中每个线程块正好处理 2 组 4 块分片，另留 1 个处理尾部未满部分
    }
    const int max_1wave_sk = sms / (num_queries * kQsaNumKVHeads);
    const int wave_cap_ctas = sms + 36;  // 188 + 36 = 224 on SM120
    if (eff > max_1wave_sk && max_1wave_sk >= 2 &&
        num_queries * kQsaNumKVHeads * eff <= wave_cap_ctas) {
        eff = max_1wave_sk;
    }
    // Snap down slightly when it keeps the exact same ceiling of 4-block tiles for 512 blocks,
    // 减少沿 K 维度拆分产生的部分结果写回与归约流量，不增加每个线程块的计算量。
    if (eff >= 12 && eff <= 47) {
        const int cur_tiles = (((512 + eff - 1) / eff) + 3) / 4;
        const int min_sk_same_tiles = (512 + (cur_tiles * 4) - 1) / (cur_tiles * 4);
        if (min_sk_same_tiles >= 12 && min_sk_same_tiles < eff) {
            eff = min_sk_same_tiles;
        }
    }
    return eff;
}

// M-RoPE interleaved axis selector: 0 = temporal (T), 1 = height (H), 2 = width (W).
// Matches qsa_prepare.py: h_mask = (rot % 3 == 1) & (rot < 3 * MROPE_H),
//                        w_mask = (rot % 3 == 2) & (rot < 3 * MROPE_W).
inline constexpr int qsa_mrope_axis(int rot_pair,
                                    int mrope_h = kQsaMRopeH,
                                    int mrope_w = kQsaMRopeW) noexcept {
    if ((rot_pair % 3) == 1 && rot_pair < 3 * mrope_h) return 1;
    if ((rot_pair % 3) == 2 && rot_pair < 3 * mrope_w) return 2;
    return 0;
}

// ============================================================================
// Portable BF16 / FP8 E4M3FN / NVFP4 E2M1 reference helpers (CPU-testable)
// ============================================================================
inline float bf16_bits_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_bits(float x) noexcept {
    uint32_t u = std::bit_cast<uint32_t>(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);  // round-to-nearest-even
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

inline float bf16_round_f32(float x) noexcept {
    return bf16_bits_to_f32(f32_to_bf16_bits(x));
}

// FP8 E4M3FN decode (bias 7, max finite 448.0, 0x7F/0xFF = NaN, no infinities).
inline float e4m3fn_to_f32(uint8_t b) noexcept {
    const uint32_t sign = static_cast<uint32_t>(b >> 7);
    const uint32_t exp = static_cast<uint32_t>((b >> 3) & 0x0Fu);
    const uint32_t mant = static_cast<uint32_t>(b & 0x07u);
    if (exp == 0x0Fu && mant == 0x07u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float val;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(mant), -9);
    } else {
        val = std::ldexp(static_cast<float>(8u + mant), static_cast<int>(exp) - 10);
    }
    return sign ? -val : val;
}

// FP8 E4M3FN encode with round-to-nearest-even and saturation to +/-448.0.
inline uint8_t f32_to_e4m3fn(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    if (std::isnan(x)) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    const float ax = std::fabs(x);
    if (ax == 0.0f) return sign;
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);

    // Search closest of 126 non-negative finite E4M3FN values (exact RNE).
    // Fast exact bit-level conversion:
    uint32_t exp_f = (bits >> 23) & 0xFFu;
    uint32_t mant_f = bits & 0x007FFFFFu;
    int e = static_cast<int>(exp_f) - 127;
    if (e < -9) {
        // Strictly less than 2^-9; midpoint to smallest subnormal (2^-9) is 2^-10.
        if (ax > std::ldexp(1.0f, -10)) return static_cast<uint8_t>(sign | 0x01u);
        return sign;
    }
    if (e < -6) {
        // Subnormal range [2^-9, 2^-6): step is 2^-9.
        const float scaled = std::ldexp(ax, 9);
        const float fl = std::floor(scaled);
        const float frac = scaled - fl;
        int m = static_cast<int>(fl);
        if (frac > 0.5f || (frac == 0.5f && (m & 1))) ++m;
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);  // smallest normal
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    // Normal range [2^-6, 448.0)
    uint32_t exp_o = static_cast<uint32_t>(e + 7);
    uint32_t round_bit = 1u << 19;  // 23 - 3 - 1
    uint32_t sticky = mant_f & (round_bit - 1u);
    uint32_t mant_o = mant_f >> 20;
    uint32_t half = mant_f & round_bit;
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
    return static_cast<uint8_t>(sign | static_cast<uint8_t>((exp_o << 3) | mant_o));
}

// E2M1 magnitude lookup: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, bit 3 is sign.
inline constexpr std::array<float, 16> kE2M1Lut = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline constexpr float e2m1_to_f32(uint8_t nibble) noexcept {
    return kE2M1Lut[nibble & 0x0Fu];
}

// Pack 256 FP32 values (already BF16-rounded for exact vLLM parity) into 144 bytes:
// [0..127] packed E2M1 nibbles (even in low nibble, odd in high nibble),
// [128..143] 16 E4M3FN scales (one per 16-element group).
inline void pack_nvfp4_row_cpu(const float* src256, uint8_t* dst144) noexcept {
    for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
        const float* grp = src256 + g * kQsaNvfp4GroupSize;
        float amax = 0.0f;
        bool has_nan = false;
        for (int i = 0; i < kQsaNvfp4GroupSize; ++i) {
            const float ax = std::fabs(grp[i]);
            if (std::isnan(ax)) {
                has_nan = true;
            } else if (ax > amax) {
                amax = ax;
            }
        }
        uint8_t sf_byte = 0x7Fu;
        if (!has_nan) {
            const float raw_scale = std::clamp(amax * (1.0f / 6.0f),
                                               std::ldexp(1.0f, -9), 448.0f);
            sf_byte = f32_to_e4m3fn(raw_scale);
        }
        dst144[kQsaNvfp4DataBytes + g] = sf_byte;
        const float s = e4m3fn_to_f32(sf_byte);
        for (int i = 0; i < kQsaNvfp4GroupSize; i += 2) {
            auto encode_one = [s](float v) -> uint8_t {
                const float ax = std::fabs(v);
                uint32_t code = (ax > 0.25f * s) +
                                (ax >= 0.75f * s) +
                                (ax > 1.25f * s) +
                                (ax >= 1.75f * s) +
                                (ax > 2.50f * s) +
                                (ax >= 3.50f * s) +
                                (ax > 5.00f * s);
                const uint32_t sign = (std::bit_cast<uint32_t>(v) >> 31) & 1u;
                return static_cast<uint8_t>(code | (sign << 3));
            };
            const uint8_t lo = encode_one(grp[i]);
            const uint8_t hi = encode_one(grp[i + 1]);
            dst144[g * (kQsaNvfp4GroupSize / 2) + (i / 2)] =
                static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

// Unpack 144 bytes (128 packed E2M1 + 16 E4M3FN scales) into 256 FP32 values.
inline void unpack_nvfp4_row_cpu(const uint8_t* src144, float* dst256) noexcept {
    for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
        const float s = e4m3fn_to_f32(src144[kQsaNvfp4DataBytes + g]);
        for (int i = 0; i < kQsaNvfp4GroupSize; i += 2) {
            const uint8_t packed = src144[g * (kQsaNvfp4GroupSize / 2) + (i / 2)];
            dst256[g * kQsaNvfp4GroupSize + i] = e2m1_to_f32(packed & 0x0Fu) * s;
            dst256[g * kQsaNvfp4GroupSize + i + 1] = e2m1_to_f32(packed >> 4) * s;
        }
    }
}

// Order-preserving float -> uint32_t key (NaN -> 0, -0.0f canonicalized to +0.0f).
inline uint32_t float_to_ordered_u32_cpu(float x) noexcept {
    if (std::isnan(x)) return 0u;
    if (x == 0.0f) return 0x80000000u;
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Build M-RoPE cos/sin table on CPU matching q4engine/sm120/qsa_index.py:_rope().
// Output layout: [num_positions, 64] BF16 (cos[0..31], sin[0..31]).
inline void build_mrope_table_cpu(int num_positions, uint16_t* out_bf16) {
    if (num_positions < 0 || num_positions > kQsaMaxContext) {
        throw std::out_of_range("build_mrope_table_cpu: invalid num_positions");
    }
    std::array<float, kQsaRopeHalf> inv_freq{};
    for (int d = 0; d < kQsaRopeHalf; ++d) {
        inv_freq[d] = 1.0f / std::pow(kQsaRopeBase, static_cast<float>(2 * d) / static_cast<float>(kQsaRopeDim));
    }
    for (int p = 0; p < num_positions; ++p) {
        uint16_t* row = out_bf16 + static_cast<size_t>(p) * kQsaRopeDim;
        const float pf = static_cast<float>(p);
        for (int d = 0; d < kQsaRopeHalf; ++d) {
            const float angle = pf * inv_freq[d];
            row[d] = f32_to_bf16_bits(std::cos(angle));
            row[kQsaRopeHalf + d] = f32_to_bf16_bits(std::sin(angle));
        }
    }
}

// CPU reference for 4-head x 128 E4M3FN indexer scoring with ReLU sum.
inline void index_scores_cpu(int visible_blocks,
                             const uint8_t* q_e4m3_4x128,
                             const uint8_t* k_e4m3_vx128,
                             float* scores_out) noexcept {
    for (int b = 0; b < visible_blocks; ++b) {
        const uint8_t* k_row = k_e4m3_vx128 + static_cast<size_t>(b) * kQsaIndexDim;
        float total = 0.0f;
        for (int h = 0; h < kQsaIndexHeads; ++h) {
            const uint8_t* q_row = q_e4m3_4x128 + static_cast<size_t>(h) * kQsaIndexDim;
            float dot = 0.0f;
            for (int d = 0; d < kQsaIndexDim; ++d) {
                dot += e4m3fn_to_f32(q_row[d]) * e4m3fn_to_f32(k_row[d]);
            }
            if (dot > 0.0f) total += dot;
        }
        scores_out[b] = total;
    }
}

// Deterministic tie-free legal Top-512 selector (matches GPU 4-pass MSB radix select).
// Always outputs 512 entries: valid distinct block IDs in [0, visible), padded with -1 when visible < 512.
// Ties at cutoff are deterministically broken by strictly ascending block ID.
inline void topk512_select_cpu(int visible_blocks, const float* scores, int32_t* out512) {
    if (visible_blocks < 0) {
        throw std::invalid_argument("topk512_select_cpu: negative visible_blocks");
    }
    if (visible_blocks <= kQsaTopKBlocks) {
        for (int i = 0; i < kQsaTopKBlocks; ++i) {
            out512[i] = (i < visible_blocks) ? i : -1;
        }
        return;
    }
    uint32_t prefix_val = 0;
    uint32_t prefix_mask = 0;
    int remaining = kQsaTopKBlocks;
    int total_above = 0;
    std::array<uint32_t, 256> hist{};
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        hist.fill(0u);
        for (int b = 0; b < visible_blocks; ++b) {
            const uint32_t key = float_to_ordered_u32_cpu(scores[b]);
            if ((key & prefix_mask) == (prefix_val & prefix_mask)) {
                hist[(key >> shift) & 0xFFu]++;
            }
        }
        int above = 0;
        uint32_t chosen_bin = 0;
        for (int bin = 255; bin >= 0; --bin) {
            if (above + static_cast<int>(hist[bin]) >= remaining) {
                chosen_bin = static_cast<uint32_t>(bin);
                break;
            }
            above += static_cast<int>(hist[bin]);
        }
        prefix_val |= (chosen_bin << shift);
        prefix_mask |= (0xFFu << shift);
        remaining -= above;
        total_above += above;
    }
    const uint32_t cutoff = prefix_val;
    const int tie_needed = kQsaTopKBlocks - total_above;
    int gt_pos = 0;
    int eq_pos = 0;
    for (int b = 0; b < visible_blocks; ++b) {
        const uint32_t key = float_to_ordered_u32_cpu(scores[b]);
        if (key > cutoff) {
            out512[gt_pos++] = b;
        } else if (key == cutoff && eq_pos < tie_needed) {
            out512[total_above + (eq_pos++)] = b;
        }
    }
}

// CPU reference for sparse attention with NVFP4 KV, online softmax in FP32, and sigmoid gate.
// Matches q4engine/reference/qsa.py:attention(): bf16(bf16(attn_out) * sigmoid(gate)).
// When selected_blocks_512 == nullptr, implicitly uses identity blocks [0, 1, ..., chosen_blocks - 1].
inline void sparse_attn_cpu(int position,
                            const float* q_16x256,
                            const float* gate_16x256,
                            const uint8_t* main_kv_cache,
                            int num_pages,
                            const int32_t* block_table,
                            int max_pages,
                            const int32_t* selected_blocks_512,
                            float* out_bf16_expanded_16x256) {
    const QsaGeometry geom = qsa_geometry(position);
    std::vector<int> tokens;
    tokens.reserve(geom.attended_tokens);
    for (int i = 0; i < geom.chosen_blocks; ++i) {
        const int bid = (selected_blocks_512 != nullptr) ? selected_blocks_512[i] : i;
        if (bid < 0 || bid >= geom.visible_blocks) {
            throw std::out_of_range("sparse_attn_cpu: invalid selected block id");
        }
        for (int r = 0; r < kQsaCompressRatio; ++r) {
            tokens.push_back(bid * kQsaCompressRatio + r);
        }
    }
    const int tail_start = geom.visible_blocks * kQsaCompressRatio;
    for (int r = 0; r < geom.tail_tokens; ++r) {
        tokens.push_back(tail_start + r);
    }

    std::array<float, kQsaHeadDim> k_dec{};
    std::array<float, kQsaHeadDim> v_dec{};
    for (int qh = 0; qh < kQsaNumQHeads; ++qh) {
        const int kvh = qh / kQsaGqaGroup;
        const float* q = q_16x256 + qh * kQsaHeadDim;
        const float* g = gate_16x256 + qh * kQsaHeadDim;
        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        std::array<float, kQsaHeadDim> acc{};
        for (int t : tokens) {
            const int lp = t / kQsaPageSize;
            const int po = t % kQsaPageSize;
            if (lp < 0 || lp >= max_pages) throw std::out_of_range("block table overflow");
            const int pp = block_table[lp];
            if (pp < 0 || pp >= num_pages) throw std::out_of_range("physical page overflow");
            const size_t base =
                (static_cast<size_t>(pp) * kQsaPageSize + po) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                static_cast<size_t>(kvh) * kQsaNvfp4EntryBytes;
            unpack_nvfp4_row_cpu(main_kv_cache + base, k_dec.data());
            unpack_nvfp4_row_cpu(main_kv_cache + base + kQsaNvfp4HalfBytes, v_dec.data());
            float dot = 0.0f;
            for (int d = 0; d < kQsaHeadDim; ++d) dot += q[d] * k_dec[d];
            const float s = dot * kQsaAttnScale;
            const float m_new = std::fmax(m, s);
            const float alpha = std::exp(m - m_new);
            const float p = std::exp(s - m_new);
            l = l * alpha + p;
            m = m_new;
            for (int d = 0; d < kQsaHeadDim; ++d) {
                acc[d] = acc[d] * alpha + p * v_dec[d];
            }
        }
        float* out = out_bf16_expanded_16x256 + qh * kQsaHeadDim;
        for (int d = 0; d < kQsaHeadDim; ++d) {
            const float norm = bf16_round_f32(acc[d] / l);
            const float sig = 1.0f / (1.0f + std::exp(-g[d]));
            out[d] = bf16_round_f32(norm * sig);
        }
    }
}

// Workspace byte requirements for FlashDecoding split-K partial buffers (256-byte aligned).
struct QsaWorkspaceSizes {
    size_t partial_acc_bytes = 0;  // [num_queries, 16, split_k, 256] FP32
    size_t partial_m_bytes = 0;    // [num_queries, 16, split_k] FP32
    size_t partial_l_bytes = 0;    // [num_queries, 16, split_k] FP32
    size_t total_bytes = 0;
};

inline size_t qsa_align256(size_t n) noexcept {
    return (n + 255u) & ~size_t{255u};
}

inline QsaWorkspaceSizes qsa_decode_workspace_sizes(int num_queries, int split_k) {
    if (num_queries < 0 || split_k < 1) {
        throw std::invalid_argument("invalid QSA decode workspace geometry");
    }
    const size_t qhs = static_cast<size_t>(num_queries) * kQsaNumQHeads * split_k;
    const size_t acc = qsa_align256(qhs * kQsaHeadDim * sizeof(float));
    const size_t ml = qsa_align256(qhs * sizeof(float));
    return QsaWorkspaceSizes{acc, ml, ml, acc + 2 * ml};
}

// ============================================================================
// CPU reference for multi-step verify QSA prepare (step-major [verify_steps, num_seqs]).
// Matches launch_qsa_prepare_verify_multistep and serial qsa_prepare + raw-tail snapshots.
// ============================================================================
struct QsaPrepareVerifyCpuParams {
    const uint16_t* qkv = nullptr;              // [M, qkv_stride] BF16 bits (first 9216 used), step-major tok = t * num_seqs + b
    const uint16_t* index_qk = nullptr;         // [M, idx_stride] BF16 bits (first 640 used), step-major tok = t * num_seqs + b
    const int64_t* positions = nullptr;         // [M] if !is_2d_mrope, else [3, positions_stride]
    const int32_t* final_seq_lens = nullptr;    // [num_seqs] total sequence length after all verify_steps
    const int32_t* block_table = nullptr;       // [num_seqs, max_pages] physical page IDs
    const int32_t* state_indices = nullptr;     // optional [num_seqs] resident pool slot IDs (nullptr => b)
    const uint8_t* has_initial_states = nullptr;// optional [num_seqs] 0 => zero-init ring (nullptr => all 1)
    const uint16_t* rope_table = nullptr;       // [max_context, 64] BF16 bits
    const uint16_t* q_norm_w = nullptr;         // [256] BF16 bits
    const uint16_t* k_norm_w = nullptr;         // [256] BF16 bits
    const uint16_t* iq_norm_w = nullptr;        // [128] BF16 bits
    const uint16_t* ik_norm_w = nullptr;        // [128] BF16 bits

    uint16_t* q_out = nullptr;                  // [M, 16, 256] BF16 bits
    uint16_t* gate_out = nullptr;               // [M, 16, 256] BF16 bits
    uint8_t* iq_out = nullptr;                  // [M, 4, 128] FP8 E4M3FN
    uint8_t* main_kv_cache = nullptr;           // [num_pages, 2112, 2, 288] uint8 (NVFP4)
    uint8_t* index_k_cache = nullptr;           // [num_pages, 528, 1, 128] FP8 E4M3FN
    uint16_t* raw_tail_k_pool = nullptr;        // [total_slots, 4, 128] BF16 bits
    int64_t* raw_tail_pos_pool = nullptr;       // optional [total_slots, 4, 3] int64 for 2D M-RoPE

    int num_seqs = 0;
    int verify_steps = 0;
    int snap_base_slot = -1;
    int snap_stride = 0;
    int positions_stride = 0;                   // <= 0 defaults to num_seqs * verify_steps
    int num_pages = 0;
    int max_pages = 0;
    int max_context = kQsaMaxContext;
    float eps = kQsaRmsEps;
    bool is_2d_mrope = false;
    int mrope_h = kQsaMRopeH;
    int mrope_w = kQsaMRopeW;
    int qkv_stride = kQsaQkvWidth;        // BF16 elements per token row in qkv (<=0 -> 9216; 9856 for fused qkv_idx)
    int idx_stride = kQsaIndexQkvWidth;   // BF16 elements per token row in index_qk (<=0 -> 640; 9856 for fused qkv_idx)
    const int32_t* cu_seqlens_q = nullptr; // optional [num_seqs + 1]: flat seq-major ragged verify (tok = cu[b] + t)
    const int32_t* seq_ids = nullptr;      // optional [total_tokens]: sequence index per token when ragged
    int total_tokens = 0;                  // total M when cu_seqlens_q != nullptr (<=0 => num_seqs * verify_steps)
};

inline void qsa_apply_mrope_cpu(float* vec,
                                int64_t pos_t,
                                int64_t pos_h,
                                int64_t pos_w,
                                const uint16_t* rope_table,
                                int max_context,
                                bool is_2d_mrope,
                                int mrope_h,
                                int mrope_w) noexcept {
    std::array<float, kQsaRopeDim> tmp{};
    for (int r = 0; r < kQsaRopeHalf; ++r) {
        int64_t ap = pos_t;
        if (is_2d_mrope) {
            const int axis = qsa_mrope_axis(r, mrope_h, mrope_w);
            ap = (axis == 1) ? pos_h : ((axis == 2) ? pos_w : pos_t);
        }
        if (ap < 0) ap = 0;
        if (ap >= max_context) ap = max_context - 1;
        const float c = bf16_bits_to_f32(rope_table[ap * kQsaRopeDim + r]);
        const float s = bf16_bits_to_f32(rope_table[ap * kQsaRopeDim + kQsaRopeHalf + r]);
        const float lo = vec[r];
        const float hi = vec[r + kQsaRopeHalf];
        tmp[r] = bf16_round_f32(lo * c - hi * s);
        tmp[r + kQsaRopeHalf] = bf16_round_f32(hi * c + lo * s);
    }
    for (int d = 0; d < kQsaRopeDim; ++d) vec[d] = tmp[d];
}

inline void qsa_prepare_verify_multistep_cpu(const QsaPrepareVerifyCpuParams& p) {
    if (p.num_seqs <= 0) return;
    const bool is_ragged = (p.cu_seqlens_q != nullptr);
    const int total_tokens = (is_ragged && p.total_tokens > 0)
        ? p.total_tokens
        : (p.num_seqs * p.verify_steps);
    if (total_tokens <= 0) return;
    if (!is_ragged && p.verify_steps <= 0) return;
    if (p.max_context <= 0 || p.max_context > kQsaMaxContext) {
        throw std::out_of_range("qsa_prepare_verify_multistep_cpu: invalid max_context");
    }
    const int pos_stride = (p.positions_stride > 0) ? p.positions_stride : total_tokens;
    const int qkv_stride = (p.qkv_stride > 0) ? p.qkv_stride : kQsaQkvWidth;
    const int idx_stride = (p.idx_stride > 0) ? p.idx_stride : kQsaIndexQkvWidth;
    if (qkv_stride < kQsaQkvWidth || idx_stride < kQsaIndexQkvWidth) {
        throw std::invalid_argument("qsa_prepare_verify_multistep_cpu: invalid row stride");
    }

    auto gemma_rms_norm = [&](float* vec, int dim, const uint16_t* nw) {
        float sum_sq = 0.0f;
        for (int d = 0; d < dim; ++d) sum_sq += vec[d] * vec[d];
        const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + p.eps);
        for (int d = 0; d < dim; ++d) {
            vec[d] = bf16_round_f32(vec[d] * inv_rms * (bf16_bits_to_f32(nw[d]) + 1.0f));
        }
    };

    // 1. Per-token Q/gate, Main K/V NVFP4, Index Q FP8.
    std::array<float, kQsaHeadDim> tmp256{};
    std::array<float, kQsaIndexDim> tmp128{};
    auto process_token = [&](int b, int tok, int logical_pos) {
        const int64_t pos_t = p.positions[tok];
        const int64_t pos_h = p.is_2d_mrope ? p.positions[pos_stride + tok] : pos_t;
        const int64_t pos_w = p.is_2d_mrope ? p.positions[2 * pos_stride + tok] : pos_t;
        const uint16_t* qkv_row =
            p.qkv + static_cast<size_t>(tok) * static_cast<size_t>(qkv_stride);

        // Q + gate (16 heads)
        for (int h = 0; h < kQsaNumQHeads; ++h) {
            const uint16_t* src_q = qkv_row + static_cast<size_t>(2 * h) * kQsaHeadDim;
            const uint16_t* src_g = src_q + kQsaHeadDim;
            uint16_t* dst_q =
                p.q_out + (static_cast<size_t>(tok) * kQsaNumQHeads + h) * kQsaHeadDim;
            uint16_t* dst_g =
                p.gate_out + (static_cast<size_t>(tok) * kQsaNumQHeads + h) * kQsaHeadDim;
            for (int d = 0; d < kQsaHeadDim; ++d) {
                dst_g[d] = src_g[d];
                tmp256[d] = bf16_bits_to_f32(src_q[d]);
            }
            gemma_rms_norm(tmp256.data(), kQsaHeadDim, p.q_norm_w);
            qsa_apply_mrope_cpu(tmp256.data(), pos_t, pos_h, pos_w, p.rope_table,
                                p.max_context, p.is_2d_mrope, p.mrope_h, p.mrope_w);
            for (int d = 0; d < kQsaHeadDim; ++d) dst_q[d] = f32_to_bf16_bits(tmp256[d]);
        }

        // Main K & V (2 KV heads)
        if (logical_pos >= 0 && logical_pos < kQsaMaxContext) {
            const int lp = logical_pos / kQsaPageSize;
            const int po = logical_pos % kQsaPageSize;
            if (lp >= 0 && lp < p.max_pages) {
                const int pp = p.block_table[b * p.max_pages + lp];
                if (pp >= 0 && pp < p.num_pages) {
                    for (int h = 0; h < kQsaNumKVHeads; ++h) {
                        uint8_t* entry = p.main_kv_cache +
                            (static_cast<size_t>(pp) * kQsaPageSize + po) *
                                kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                            static_cast<size_t>(h) * kQsaNvfp4EntryBytes;
                        const uint16_t* src_k =
                            qkv_row + static_cast<size_t>(2 * kQsaNumQHeads + h) * kQsaHeadDim;
                        for (int d = 0; d < kQsaHeadDim; ++d) {
                            tmp256[d] = bf16_bits_to_f32(src_k[d]);
                        }
                        gemma_rms_norm(tmp256.data(), kQsaHeadDim, p.k_norm_w);
                        qsa_apply_mrope_cpu(tmp256.data(), pos_t, pos_h, pos_w, p.rope_table,
                                            p.max_context, p.is_2d_mrope, p.mrope_h, p.mrope_w);
                        pack_nvfp4_row_cpu(tmp256.data(), entry);

                        const uint16_t* src_v =
                            qkv_row +
                            static_cast<size_t>(2 * kQsaNumQHeads + kQsaNumKVHeads + h) *
                                kQsaHeadDim;
                        for (int d = 0; d < kQsaHeadDim; ++d) {
                            tmp256[d] = bf16_bits_to_f32(src_v[d]);
                        }
                        pack_nvfp4_row_cpu(tmp256.data(), entry + kQsaNvfp4HalfBytes);
                    }
                }
            }
        }

        // Index Q (4 heads)
        const uint16_t* idx_row =
            p.index_qk + static_cast<size_t>(tok) * static_cast<size_t>(idx_stride);
        for (int h = 0; h < kQsaIndexHeads; ++h) {
            const uint16_t* src_iq = idx_row + static_cast<size_t>(h) * kQsaIndexDim;
            for (int d = 0; d < kQsaIndexDim; ++d) tmp128[d] = bf16_bits_to_f32(src_iq[d]);
            gemma_rms_norm(tmp128.data(), kQsaIndexDim, p.iq_norm_w);
            qsa_apply_mrope_cpu(tmp128.data(), pos_t, pos_h, pos_w, p.rope_table,
                                p.max_context, p.is_2d_mrope, p.mrope_h, p.mrope_w);
            uint8_t* dst_iq =
                p.iq_out + (static_cast<size_t>(tok) * kQsaIndexHeads + h) * kQsaIndexDim;
            for (int d = 0; d < kQsaIndexDim; ++d) dst_iq[d] = f32_to_e4m3fn(tmp128[d]);
        }
    };

    if (is_ragged) {
        for (int b = 0; b < p.num_seqs; ++b) {
            const int row_start = p.cu_seqlens_q[b];
            const int steps_b = p.cu_seqlens_q[b + 1] - row_start;
            for (int t = 0; t < steps_b; ++t) {
                const int tok = row_start + t;
                const int logical_pos = p.final_seq_lens[b] - steps_b + t;
                process_token(b, tok, logical_pos);
            }
        }
    } else {
        for (int t = 0; t < p.verify_steps; ++t) {
            for (int b = 0; b < p.num_seqs; ++b) {
                const int tok = t * p.num_seqs + b;
                const int logical_pos = p.final_seq_lens[b] - p.verify_steps + t;
                process_token(b, tok, logical_pos);
            }
        }
    }

    // 2. Per-sequence Index K 4-token compression + raw-tail ring + inline snapshots.
    for (int b = 0; b < p.num_seqs; ++b) {
        const int row_start = is_ragged ? p.cu_seqlens_q[b] : 0;
        const int steps_b = is_ragged ? (p.cu_seqlens_q[b + 1] - row_start) : p.verify_steps;
        if (steps_b <= 0) continue;

        const int slot = (p.state_indices != nullptr) ? p.state_indices[b] : b;
        const bool has_init =
            (slot >= 0) && (p.has_initial_states == nullptr || p.has_initial_states[b] != 0u);
        std::array<std::array<uint16_t, kQsaIndexDim>, kQsaCompressRatio> ring_k{};
        std::array<std::array<int64_t, 3>, kQsaCompressRatio> ring_pos{};
        if (has_init) {
            const uint16_t* src_pool =
                p.raw_tail_k_pool +
                static_cast<size_t>(slot) * kQsaCompressRatio * kQsaIndexDim;
            for (int r = 0; r < kQsaCompressRatio; ++r) {
                std::copy_n(src_pool + r * kQsaIndexDim, kQsaIndexDim, ring_k[r].begin());
            }
            if (p.is_2d_mrope && p.raw_tail_pos_pool != nullptr) {
                const int64_t* sp =
                    p.raw_tail_pos_pool + static_cast<size_t>(slot) * kQsaCompressRatio * 3u;
                for (int r = 0; r < kQsaCompressRatio; ++r) {
                    ring_pos[r][0] = sp[r * 3 + 0];
                    ring_pos[r][1] = sp[r * 3 + 1];
                    ring_pos[r][2] = sp[r * 3 + 2];
                }
            }
        }

        const int start_pos = p.final_seq_lens[b] - steps_b;
        for (int t = 0; t < steps_b; ++t) {
            const int logical_pos = start_pos + t;
            const int tok = is_ragged ? (row_start + t) : (t * p.num_seqs + b);
            const uint16_t* src_ik =
                p.index_qk + static_cast<size_t>(tok) * static_cast<size_t>(idx_stride) +
                kQsaIndexHeads * kQsaIndexDim;

            if (logical_pos >= 0 && logical_pos < kQsaMaxContext && (logical_pos & 3) == 3) {
                const int g = logical_pos >> 2;
                const int lp = g / kQsaBlocksPerPage;
                const int po = g % kQsaBlocksPerPage;
                const int pp =
                    (lp >= 0 && lp < p.max_pages) ? p.block_table[b * p.max_pages + lp] : -1;
                if (pp >= 0 && pp < p.num_pages) {
                    for (int d = 0; d < kQsaIndexDim; ++d) {
                        float s = bf16_bits_to_f32(ring_k[0][d]) +
                                  bf16_bits_to_f32(ring_k[1][d]) +
                                  bf16_bits_to_f32(ring_k[2][d]) +
                                  bf16_bits_to_f32(src_ik[d]);
                        tmp128[d] = bf16_round_f32(s * (1.0f / static_cast<float>(kQsaCompressRatio)));
                    }
                    gemma_rms_norm(tmp128.data(), kQsaIndexDim, p.ik_norm_w);
                    const int64_t gp0 = static_cast<int64_t>(g) * kQsaCompressRatio;
                    const int64_t pos_t =
                        (p.is_2d_mrope && p.raw_tail_pos_pool != nullptr) ? ring_pos[0][0] : gp0;
                    const int64_t pos_h =
                        (p.is_2d_mrope && p.raw_tail_pos_pool != nullptr) ? ring_pos[0][1] : gp0;
                    const int64_t pos_w =
                        (p.is_2d_mrope && p.raw_tail_pos_pool != nullptr) ? ring_pos[0][2] : gp0;
                    qsa_apply_mrope_cpu(tmp128.data(), pos_t, pos_h, pos_w, p.rope_table,
                                        p.max_context, p.is_2d_mrope, p.mrope_h, p.mrope_w);
                    uint8_t* dst = p.index_k_cache +
                        (static_cast<size_t>(pp) * kQsaBlocksPerPage + po) * kQsaIndexDim;
                    for (int d = 0; d < kQsaIndexDim; ++d) dst[d] = f32_to_e4m3fn(tmp128[d]);
                }
            }

            if (logical_pos >= 0) {
                const int ring_slot = logical_pos & 3;
                std::copy_n(src_ik, kQsaIndexDim, ring_k[ring_slot].begin());
                if (p.is_2d_mrope && p.raw_tail_pos_pool != nullptr) {
                    ring_pos[ring_slot][0] = p.positions[tok];
                    ring_pos[ring_slot][1] = p.positions[pos_stride + tok];
                    ring_pos[ring_slot][2] = p.positions[2 * pos_stride + tok];
                }
            }

            if (p.snap_base_slot >= 0 && t < steps_b - 1) {
                const int dst_slot = p.snap_base_slot + b * p.snap_stride + t;
                uint16_t* dst_k = p.raw_tail_k_pool +
                    static_cast<size_t>(dst_slot) * kQsaCompressRatio * kQsaIndexDim;
                for (int r = 0; r < kQsaCompressRatio; ++r) {
                    std::copy_n(ring_k[r].begin(), kQsaIndexDim, dst_k + r * kQsaIndexDim);
                }
                if (p.is_2d_mrope && p.raw_tail_pos_pool != nullptr) {
                    int64_t* dp = p.raw_tail_pos_pool +
                        static_cast<size_t>(dst_slot) * kQsaCompressRatio * 3u;
                    for (int r = 0; r < kQsaCompressRatio; ++r) {
                        dp[r * 3 + 0] = ring_pos[r][0];
                        dp[r * 3 + 1] = ring_pos[r][1];
                        dp[r * 3 + 2] = ring_pos[r][2];
                    }
                }
            }
        }

        if (slot >= 0) {
            uint16_t* dst_k = p.raw_tail_k_pool +
                static_cast<size_t>(slot) * kQsaCompressRatio * kQsaIndexDim;
            for (int r = 0; r < kQsaCompressRatio; ++r) {
                std::copy_n(ring_k[r].begin(), kQsaIndexDim, dst_k + r * kQsaIndexDim);
            }
            if (p.is_2d_mrope && p.raw_tail_pos_pool != nullptr) {
                int64_t* dp = p.raw_tail_pos_pool +
                    static_cast<size_t>(slot) * kQsaCompressRatio * 3u;
                for (int r = 0; r < kQsaCompressRatio; ++r) {
                    dp[r * 3 + 0] = ring_pos[r][0];
                    dp[r * 3 + 1] = ring_pos[r][1];
                    dp[r * 3 + 2] = ring_pos[r][2];
                }
            }
        }
    }
}

// ============================================================================
// GPU Kernel Launch API (SM120, zero cudaMalloc, CUDA-Graph safe)
// ============================================================================
#if Q4_QSA_HAS_CUDA_RUNTIME

// Device-visible parameters for QSA prepare (handles both 1D text & 2D M-RoPE positions).
struct QsaPrepareParams {
    const void* qkv = nullptr;            // [num_tokens, qkv_stride] BF16 (first 9216 used: Q,gate + K + V)
    const void* index_qk = nullptr;       // [num_tokens, idx_stride] BF16 (first 640 used: 4 index Q + 1 index K)
    const int64_t* positions = nullptr;   // [num_tokens] if !is_2d_mrope, else [3, num_tokens]
    const int32_t* seq_ids = nullptr;     // [num_tokens] sequence slot in [0, num_seqs)
    const int32_t* cu_seqlens_q = nullptr;  // [num_seqs + 1] packed token offsets
    const int32_t* seq_lens = nullptr;    // [num_seqs] total sequence length after appending chunk
    const int32_t* block_table = nullptr; // [num_seqs, max_pages] physical page IDs
    const void* rope_table = nullptr;     // [max_context, 64] BF16 (cos[0..31], sin[0..31])
    const void* q_norm_w = nullptr;       // [256] BF16
    const void* k_norm_w = nullptr;       // [256] BF16
    const void* iq_norm_w = nullptr;      // [128] BF16
    const void* ik_norm_w = nullptr;      // [128] BF16

    void* q_out = nullptr;                // [num_tokens, 16, 256] BF16
    void* gate_out = nullptr;             // [num_tokens, 16, 256] BF16
    uint8_t* iq_out = nullptr;            // [num_tokens, 4, 128] FP8 E4M3FN
    uint8_t* main_kv_cache = nullptr;     // [num_pages, 2112, 2, 288] uint8 (NVFP4)
    uint8_t* index_k_cache = nullptr;     // [num_pages, 528, 1, 128] FP8 E4M3FN
    void* raw_tail_k = nullptr;           // [num_seqs or total_slots, 4, 128] BF16 (ring indexed by pos % 4)
    int64_t* raw_tail_pos = nullptr;      // optional [num_seqs or total_slots, 4, 3] int64 for 2D M-RoPE

    int num_tokens = 0;
    int num_seqs = 0;
    int num_pages = 0;
    int max_pages = 0;
    int max_context = kQsaMaxContext;
    int max_groups_per_seq = 1;           // upper bound on completed groups in any seq this step
    float eps = kQsaRmsEps;
    bool is_2d_mrope = false;
    int mrope_h = kQsaMRopeH;
    int mrope_w = kQsaMRopeW;
    int qkv_stride = kQsaQkvWidth;        // BF16 elements per token row in qkv (<=0 -> 9216; 9856 for fused qkv_idx)
    int idx_stride = kQsaIndexQkvWidth;   // BF16 elements per token row in index_qk (<=0 -> 640; 9856 for fused qkv_idx)

    // Optional direct resident-pool indexing (matches QsaPrepareVerifyMultistepParams):
    // - state_indices != nullptr: map seq s -> slot = state_indices[s] into raw_tail_k/raw_tail_pos
    //   (slot < 0 skips tail read/write cleanly and treats prior ring entries as zero).
    // - has_initial_states != nullptr && has_initial_states[s] == 0: treat prior ring entries as
    //   zero without reading raw_tail_k/raw_tail_pos, and zero any unwritten tail ring slots on writeback.
    const int32_t* state_indices = nullptr;
    const uint8_t* has_initial_states = nullptr;
};

// Device-visible parameters for single-launch multi-step verify QSA prepare
// (step-major [verify_steps, num_seqs], tok = t * num_seqs + b).
// One CUDA Graph compatible launch per QSA layer gathers the tail, prepares
// verification steps, saves intermediate snapshots and scatters the tail.
struct QsaPrepareVerifyMultistepParams {
    const void* qkv = nullptr;                   // [M, qkv_stride] BF16 (first 9216 used), step-major tok = t * num_seqs + b
    const void* index_qk = nullptr;              // [M, idx_stride] BF16 (first 640 used), step-major tok = t * num_seqs + b
    const int64_t* positions = nullptr;          // [M] if !is_2d_mrope, else [3, positions_stride]
    const int32_t* final_seq_lens = nullptr;     // [num_seqs] total seq length after all verify_steps
    const int32_t* block_table = nullptr;        // [num_seqs, max_pages] physical page IDs
    const int32_t* state_indices = nullptr;      // optional [num_seqs] resident pool slot IDs (nullptr => b)
    const uint8_t* has_initial_states = nullptr; // optional [num_seqs] 0 => zero-init ring (nullptr => all 1)
    const void* rope_table = nullptr;            // [max_context, 64] BF16 (cos[0..31], sin[0..31])
    const void* q_norm_w = nullptr;              // [256] BF16
    const void* k_norm_w = nullptr;              // [256] BF16
    const void* iq_norm_w = nullptr;             // [128] BF16
    const void* ik_norm_w = nullptr;             // [128] BF16

    void* q_out = nullptr;                       // [M, 16, 256] BF16
    void* gate_out = nullptr;                    // [M, 16, 256] BF16
    uint8_t* iq_out = nullptr;                   // [M, 4, 128] FP8 E4M3FN
    uint8_t* main_kv_cache = nullptr;            // [num_pages, 2112, 2, 288] uint8 (NVFP4)
    uint8_t* index_k_cache = nullptr;            // [num_pages, 528, 1, 128] FP8 E4M3FN
    void* raw_tail_k_pool = nullptr;             // [total_slots, 4, 128] BF16 (ring indexed by pos % 4)
    int64_t* raw_tail_pos_pool = nullptr;        // optional [total_slots, 4, 3] int64 for 2D M-RoPE

    int num_seqs = 0;                            // B >= 1 (e.g. 1..4)
    int verify_steps = 0;                        // steps >= 1 (e.g. 1..8), M = num_seqs * verify_steps
    int snap_base_slot = -1;                     // >= 0: snapshot t in 0..verify_steps-2 to snap_base_slot + b * snap_stride + t
    int snap_stride = 0;                         // per-sequence snapshot slot stride
    int positions_stride = 0;                    // 2D M-RoPE axis stride; <= 0 defaults to num_seqs * verify_steps
    int num_pages = 0;
    int max_pages = 0;
    int max_context = kQsaMaxContext;
    float eps = kQsaRmsEps;
    bool is_2d_mrope = false;
    int mrope_h = kQsaMRopeH;
    int mrope_w = kQsaMRopeW;
    int qkv_stride = kQsaQkvWidth;        // BF16 elements per token row in qkv (<=0 -> 9216; 9856 for fused qkv_idx)
    int idx_stride = kQsaIndexQkvWidth;   // BF16 elements per token row in index_qk (<=0 -> 640; 9856 for fused qkv_idx)
    const int32_t* cu_seqlens_q = nullptr; // optional [num_seqs + 1]: flat seq-major ragged verify (tok = cu[b] + t)
    const int32_t* seq_ids = nullptr;      // optional [total_tokens]: sequence index per token when ragged
    int total_tokens = 0;                  // total M when cu_seqlens_q != nullptr (<=0 => num_seqs * verify_steps)
};

struct QsaIndexParams {
    const uint8_t* iq = nullptr;            // [num_queries, 4, 128] FP8 E4M3FN
    const uint8_t* index_k_cache = nullptr; // [num_pages, 528, 1, 128] FP8 E4M3FN
    const int32_t* block_table = nullptr;   // [num_seqs, max_pages] physical page IDs
    const int32_t* seq_ids = nullptr;       // [num_queries] sequence index
    const int32_t* visible_blocks = nullptr;  // [num_queries] (pos + 1) / 4
    float* logits_workspace = nullptr;      // [num_queries, logits_stride] FP32
    int32_t* selected_blocks = nullptr;     // [num_queries, 512] int32 (-1 padded)

    int num_queries = 0;
    int num_seqs = 0;
    int num_pages = 0;
    int max_pages = 0;
    int max_visible_blocks = 0;             // launch upper bound (no host sync!)
    int logits_stride = 0;                  // >= max_visible_blocks (aligned)
};

struct QsaAttnParams {
    const void* q = nullptr;                // [num_queries, 16, 256] BF16
    const void* gate = nullptr;             // [num_queries, 16, 256] BF16
    const uint8_t* main_kv_cache = nullptr; // [num_pages, 2112, 2, 288] uint8 (NVFP4)
    const int32_t* selected_blocks = nullptr;  // optional [num_queries, 512] int32; nullptr => implicit identity [0..min(vis,512)-1]
    const int32_t* block_table = nullptr;   // [num_seqs, max_pages] int32
    const int32_t* seq_ids = nullptr;       // [num_queries] int32
    const int32_t* positions = nullptr;     // [num_queries] int32 (0-indexed logical position)
    void* out = nullptr;                    // [num_queries, 16, 256] BF16 (sigmoid-gated)

    // Pre-allocated contiguous scratch buffer for FlashDecoding split-K (required only when split_k > 1).
    float* partial_acc = nullptr;           // [num_queries, 16, split_k, 256] FP32
    float* partial_m = nullptr;             // [num_queries, 16, split_k] FP32
    float* partial_l = nullptr;             // [num_queries, 16, split_k] FP32

    int num_queries = 0;
    int num_seqs = 0;
    int num_pages = 0;
    int max_pages = 0;
    int split_k = 1;                        // 1 = no reduce pass; >1 = FlashDecoding split-K
    float sm_scale = kQsaAttnScale;
};

// Build [max_pos, 64] BF16 M-RoPE cos/sin table on device.
void qsa_build_rope_table(void* out_rope_bf16, int max_pos, cudaStream_t stream);

// Fused prepare pipeline:
//   1) Q/K Gemma RMSNorm + M-RoPE + NVFP4 KV quant/pack & paged scatter + Index Q norm/RoPE/E4M3
//   2) 4-row group compression of Index K to FP8 E4M3FN paged cache (race-free read of raw_tail_k)
//   3) 未压缩尾部环形缓冲区更新（每个序列写入最后 min(q_len, 4) 行）
void qsa_prepare(const QsaPrepareParams& params, cudaStream_t stream);

// Prepare all QSA verification steps in one launch.
// Supports B >= 1, verify_steps >= 1 (1..8+), 1D & 2D M-RoPE, CUDA Graph capture, and SM120 early-launch chaining.
void launch_qsa_prepare_verify_multistep(const QsaPrepareVerifyMultistepParams& params,
                                         cudaStream_t stream);

// FP8 E4M3FN Indexer scoring kernel launcher.
void qsa_index_score(const QsaIndexParams& params, cudaStream_t stream);

// Native deterministic tie-free Top-512 selector launcher (CUDA-Graph safe).
void qsa_topk512(const QsaIndexParams& params, cudaStream_t stream);

// Pre-initialize shared-memory attributes and static Split-CTA Top-512 state before graph capture.
void qsa_ensure_topk_split_workspace();

// Combined score + Top-512 selection.
void qsa_index_select(const QsaIndexParams& params, cudaStream_t stream);

// Paged sparse attention decode launcher (FlashDecoding split-K + fused sigmoid gate).
void qsa_sparse_attn_decode(const QsaAttnParams& params, cudaStream_t stream);
void qsa_sparse_attn_decode(const QsaAttnParams& params, cudaStream_t stream, int reduction_rows);

// Paged sparse attention prefill launcher (cooperative 4-token block tiles + fused sigmoid gate).
void qsa_sparse_attn_prefill(const QsaAttnParams& params, cudaStream_t stream);

#endif  // Q4_QSA_HAS_CUDA_RUNTIME

}  // namespace q4::engine
