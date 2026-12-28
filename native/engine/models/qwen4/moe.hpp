#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_MOE_CUDA)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// Frozen Qwen4-35B-A3B-FP8 TP=1 MoE geometry.
struct MoeConfig {
    static constexpr int kNumLayers = 40;
    static constexpr int kNumExperts = 256;
    static constexpr int kTopK = 8;
    static constexpr int kHiddenSize = 2048;
    static constexpr int kIntermediateSize = 512;
    static constexpr int kGateUpSize = 2 * kIntermediateSize;  // 1024
    static constexpr int kBlockSize = 128;
    static constexpr int kHiddenBlocks = kHiddenSize / kBlockSize;          // 16
    static constexpr int kInterBlocks = kIntermediateSize / kBlockSize;     // 4
    static constexpr int kGateUpBlocks = kGateUpSize / kBlockSize;          // 8
    static constexpr int kDecodeThreshold = 16;
    static constexpr int kVerifyRows = 2 * kDecodeThreshold;
    static constexpr int kSmallMTile8 = 8;
    static constexpr int kSmallMTile8Threshold = 16;
    static constexpr int kDefaultTileM = 16;
    static constexpr int kPrefillTileM = 32;
    static constexpr int kPrefillTile32Threshold = 256;
    static constexpr int kPrefillTile64 = 64;
    static constexpr int kPrefillTile64Threshold = 1024;
    static constexpr int kMaxM = 8192;
    static constexpr size_t kAlignBytes = 256;
    static constexpr float kE4M3Max = 448.0f;
    static constexpr float kQuantFloorInput = 1e-10f;
    static constexpr float kQuantFloorHidden = 1.0f / (448.0f * 512.0f);
};

enum class MoePath : int {
    Decode = 0,   // M <= 16: M=1 direct Top-8 Cluster-4; M=2..16 zero-permute dedup Cluster-2 FP8 TC
    Prefill = 1,  // M > 16:  deduplicated token-expert bucketing + tiled m16n8k32 grouped GEMM
};

enum class QuantMode : int {
    Separate = 0,  // maxima * (1/448), groups / scale
    Fused = 1,     // maxima / 448, groups * rcp(scale) (matches SM120 register kernel)
};

constexpr MoePath moe_choose_path(int m) noexcept {
    return (m <= MoeConfig::kDecodeThreshold) ? MoePath::Decode : MoePath::Prefill;
}

constexpr int moe_max_tiles(int m, int tile_m = MoeConfig::kDefaultTileM) noexcept {
    const int assignments = m * MoeConfig::kTopK;
    const int worst_padded = (assignments + MoeConfig::kNumExperts * (tile_m - 1)) / tile_m;
    return (assignments < worst_padded) ? assignments : worst_padded;
}

constexpr size_t moe_align_up(size_t offset, size_t align = MoeConfig::kAlignBytes) noexcept {
    return (offset + align - 1) & ~(align - 1);
}

struct MoeTile {
    int expert_id;
    int start;  // start index in unpadded sorted assignment array
    int count;  // active rows in this tile: 1 .. tile_m
};

// PerTile uses a local 16-bit token mask and a slot nibble for every row.
// Merged combines two router tiles, storing one slot nibble per *set bit*
// in a 32-bit mask. Entries still fit one uint4 and carry at most 16 paths.
// Both the router and its consumer must use the same layout.
enum class MoeDedupLayout { PerTile, Merged };

struct alignas(16) MoeDedupEntry {
    uint32_t expert_and_count;  // expert_id (0..255) | (count << 16), count in 1..16
    uint32_t tok_mask;          // popcount equals count
    uint32_t slots_lo;          // slot nibbles 0..7
    uint32_t slots_hi;          // slot nibbles 8..15
};
static_assert(sizeof(MoeDedupEntry) == 16, "MoeDedupEntry must be 16 bytes (1 uint4)");
static_assert(size_t(MoeConfig::kDecodeThreshold) * MoeConfig::kTopK * sizeof(MoeDedupEntry) <=
                  size_t(MoeConfig::kNumExperts) * sizeof(int32_t) +
                      moe_align_up(size_t(MoeConfig::kNumExperts + 1) * sizeof(int32_t)),
              "MoeDedupEntry[128] must fit within ws.expert_counts + ws.expert_offsets");

// 单层原生 FP8 路由专家的连续按字段排布偏移（字节/浮点数）
// matching EngineWeights::layer_experts():
//   w13:           [256, 1024, 2048] F8_E4M3 (gate [0..511] then up [512..1023])
//   w13_scale_inv: [256, 8, 16]      F32     (gate [0..3] then up [4..7])
//   w2:            [256, 2048, 512]  F8_E4M3
//   w2_scale_inv:  [256, 16, 4]      F32
struct MoeExpertSoaLayout {
    static constexpr size_t kW13ExpertBytes =
        size_t(MoeConfig::kGateUpSize) * MoeConfig::kHiddenSize;            // 2 MiB
    static constexpr size_t kW13GateOffsetBytes = 0;
    static constexpr size_t kW13UpOffsetBytes =
        size_t(MoeConfig::kIntermediateSize) * MoeConfig::kHiddenSize;      // 1 MiB
    static constexpr size_t kW13ScaleExpertElems =
        size_t(MoeConfig::kGateUpBlocks) * MoeConfig::kHiddenBlocks;        // 128 floats
    static constexpr size_t kW13GateScaleOffsetElems = 0;
    static constexpr size_t kW13UpScaleOffsetElems =
        size_t(MoeConfig::kInterBlocks) * MoeConfig::kHiddenBlocks;         // 64 floats
    static constexpr size_t kW2ExpertBytes =
        size_t(MoeConfig::kHiddenSize) * MoeConfig::kIntermediateSize;      // 1 MiB
    static constexpr size_t kW2ScaleExpertElems =
        size_t(MoeConfig::kHiddenBlocks) * MoeConfig::kInterBlocks;         // 64 floats
};

// Host-testable fixed-offset scratch workspace layout (256-byte aligned).
// Allocated once before CUDA Graph capture; zero cudaMalloc during inference.
struct MoeWorkspaceLayout {
    int max_m = 0;
    int tile_m = MoeConfig::kDefaultTileM;
    int max_assignments = 0;
    int max_tiles = 0;

    size_t router_scores_off = 0;   // [max_m, 256] BF16
    size_t top_ids_off = 0;         // [max_m, 8]   int32
    size_t top_weights_off = 0;     // [max_m, 8]   FP32
    size_t margins_off = 0;         // [max_m]      FP32
    size_t a1_q_off = 0;            // [max_m, 2048] E4M3FN
    size_t a1_scales_off = 0;       // [max_m, 16]   FP32
    size_t a2_q_off = 0;            // [max_m * 8, 512] E4M3FN
    size_t a2_scales_off = 0;       // [max_m * 8, 4]   FP32
    size_t expert_counts_off = 0;   // [256] int32
    size_t expert_offsets_off = 0;  // [257] int32
    size_t expert_cursors_off = 0;  // [256] int32
    size_t num_tiles_off = 0;       // [2]   int32
    size_t tiles_off = 0;           // [max_tiles] MoeTile
    size_t sorted_tok_ids_off = 0;  // [max_m * 8] int32
    size_t sorted_weights_off = 0;  // [max_m * 8] FP32
    size_t inverse_map_off = 0;     // [max_m * 8] int32
    size_t down_sorted_off = 0;     // [max_m * 8, 2048] BF16, FP32 for up to 32 rows
    size_t shared_up_off = 0;       // [max_m, 1024] BF16
    size_t shared_act_off = 0;      // [max_m, 512]  BF16
    size_t total_bytes = 0;
};

inline MoeWorkspaceLayout moe_workspace_plan(int max_m, int tile_m = MoeConfig::kDefaultTileM) {
    if (max_m < 1 || max_m > MoeConfig::kMaxM) {
        throw std::invalid_argument("moe_workspace_plan: max_m out of [1, 8192]");
    }
    if (tile_m < 1 || tile_m > 128) {
        throw std::invalid_argument("moe_workspace_plan: invalid tile_m");
    }
    MoeWorkspaceLayout l{};
    l.max_m = max_m;
    l.tile_m = tile_m;
    l.max_assignments = max_m * MoeConfig::kTopK;
    l.max_tiles = moe_max_tiles(max_m, tile_m);

    size_t cur = 0;
    auto alloc = [&](size_t bytes) {
        const size_t off = moe_align_up(cur);
        cur = off + bytes;
        return off;
    };

    l.router_scores_off = alloc(size_t(max_m) * MoeConfig::kNumExperts * 2);
    l.top_ids_off = alloc(size_t(l.max_assignments) * sizeof(int32_t));
    l.top_weights_off = alloc(size_t(l.max_assignments) * sizeof(float));
    l.margins_off = alloc(size_t(max_m) * sizeof(float));
    l.a1_q_off = alloc(size_t(max_m) * MoeConfig::kHiddenSize);
    l.a1_scales_off = alloc(size_t(max_m) * MoeConfig::kHiddenBlocks * sizeof(float));
    l.a2_q_off = alloc(size_t(l.max_assignments) * MoeConfig::kIntermediateSize);
    l.a2_scales_off = alloc(size_t(l.max_assignments) * MoeConfig::kInterBlocks * sizeof(float));
    l.expert_counts_off = alloc(size_t(MoeConfig::kNumExperts) * sizeof(int32_t));
    l.expert_offsets_off = alloc(size_t(MoeConfig::kNumExperts + 1) * sizeof(int32_t));
    l.expert_cursors_off = alloc(size_t(MoeConfig::kNumExperts) * sizeof(int32_t));
    l.num_tiles_off = alloc(2 * sizeof(int32_t));  // one count per 16-row decode tile
    l.tiles_off = alloc(size_t(l.max_tiles) * sizeof(MoeTile));
    l.sorted_tok_ids_off = alloc(size_t(l.max_assignments) * sizeof(int32_t));
    l.sorted_weights_off = alloc(size_t(l.max_assignments) * sizeof(float));
    l.inverse_map_off = alloc(size_t(l.max_assignments) * sizeof(int32_t));
    const size_t down_bf16_bytes = size_t(l.max_assignments) * MoeConfig::kHiddenSize * 2;
    const size_t down_dedup_fp32_bytes =
        size_t(std::min(max_m, MoeConfig::kVerifyRows)) * MoeConfig::kTopK *
        MoeConfig::kHiddenSize * sizeof(float);
    l.down_sorted_off = alloc(std::max(down_bf16_bytes, down_dedup_fp32_bytes));
    l.shared_up_off = alloc(size_t(max_m) * MoeConfig::kGateUpSize * 2);
    l.shared_act_off = alloc(size_t(max_m) * MoeConfig::kIntermediateSize * 2);
    l.total_bytes = moe_align_up(cur);
    return l;
}

// ============================================================================
// Portable CPU Reference Helpers (used by unit tests & golden cross-checks)
// ============================================================================

inline float bf16_to_f32_host(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rn_host(float x) noexcept {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    // Preserve NaN payload cleanly as quiet NaN.
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float round_bf16_host(float x) noexcept {
    return bf16_to_f32_host(f32_to_bf16_rn_host(x));
}

// Exact NVIDIA E4M3FN decode (1 sign, 4 exp bias 7, 3 mant; 0x7F/0xFF = NaN, max = 448).
inline float e4m3fn_decode_host(uint8_t code) noexcept {
    const uint32_t sign = (code >> 7) & 1u;
    const uint32_t exp = (code >> 3) & 0xFu;
    const uint32_t mant = code & 0x7u;
    if (exp == 0xFu && mant == 0x7u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float mag;
    if (exp == 0) {
        mag = std::ldexp(static_cast<float>(mant), -9);
    } else {
        mag = std::ldexp(static_cast<float>(8u + mant), static_cast<int>(exp) - 10);
    }
    return sign ? -mag : mag;
}

// Exact saturating RNE encode to finite E4M3FN (matches q4engine/reference/moe.py:encode).
inline uint8_t e4m3fn_encode_host(float x) noexcept {
    if (!std::isfinite(x)) {
        return std::signbit(x) ? 0xFEu : 0x7Eu;
    }
    const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    const float mag = std::fabs(x);
    if (mag >= MoeConfig::kE4M3Max) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    // 127 finite non-negative E4M3FN magnitudes: indices 0..126.
    int lo = 0;
    int hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const float mp = 0.5f * (e4m3fn_decode_host(static_cast<uint8_t>(mid)) +
                                 e4m3fn_decode_host(static_cast<uint8_t>(mid + 1)));
        if (mag > mp) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < 126 && (lo & 1) == 1) {
        const float mp = 0.5f * (e4m3fn_decode_host(static_cast<uint8_t>(lo)) +
                                 e4m3fn_decode_host(static_cast<uint8_t>(lo + 1)));
        if (mag == mp) {
            ++lo;
        }
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(lo));
}

inline float sigmoid_f32_host(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32_host(float x) noexcept {
    return x * sigmoid_f32_host(x);
}

// Exact shared expert activation: bf16(bf16(gate * sigmoid(gate)) * up).
inline void silu_and_mul_bf16_host(const uint16_t* gate_up, int m, int inter_size, uint16_t* out) {
    for (int row = 0; row < m; ++row) {
        const uint16_t* g = gate_up + size_t(row) * (2 * inter_size);
        const uint16_t* u = g + inter_size;
        uint16_t* y = out + size_t(row) * inter_size;
        for (int i = 0; i < inter_size; ++i) {
            const float gf = bf16_to_f32_host(g[i]);
            const float uf = bf16_to_f32_host(u[i]);
            const float s = round_bf16_host(silu_f32_host(gf));
            y[i] = f32_to_bf16_rn_host(s * uf);
        }
    }
}

// Top-8 softmax + renormalize (stable tie-break: lower expert ID wins).
inline void router_topk_host(const float* scores, int m,
                             int32_t* top_ids, float* top_weights,
                             float* margins = nullptr) {
    constexpr int E = MoeConfig::kNumExperts;
    constexpr int K = MoeConfig::kTopK;
    for (int row = 0; row < m; ++row) {
        const float* s = scores + size_t(row) * E;
        std::vector<int32_t> order(E);
        for (int i = 0; i < E; ++i) order[i] = i;
        std::partial_sort(order.begin(), order.begin() + (K + 1), order.end(),
                          [&](int32_t a, int32_t b) {
                              if (s[a] != s[b]) return s[a] > s[b];
                              return a < b;
                          });
        const float max_v = s[order[0]];
        float sum = 0.0f;
        float exps[K];
        for (int r = 0; r < K; ++r) {
            top_ids[size_t(row) * K + r] = order[r];
            exps[r] = std::exp(s[order[r]] - max_v);
            sum += exps[r];
        }
        for (int r = 0; r < K; ++r) {
            top_weights[size_t(row) * K + r] = exps[r] / sum;
        }
        if (margins != nullptr) {
            margins[row] = s[order[K - 1]] - s[order[K]];
        }
    }
}

// Dynamic 128-element per-block FP8 E4M3 activation quantization.
inline void quantize_fp8_128_host(const float* x, int m, int k,
                                  uint8_t* q, float* scales,
                                  QuantMode mode = QuantMode::Fused) {
    if (k <= 0 || (k % MoeConfig::kBlockSize) != 0) {
        throw std::invalid_argument("quantize_fp8_128_host: k must be a positive multiple of 128");
    }
    const int groups = k / MoeConfig::kBlockSize;
    for (int row = 0; row < m; ++row) {
        for (int g = 0; g < groups; ++g) {
            const float* src = x + size_t(row) * k + size_t(g) * MoeConfig::kBlockSize;
            uint8_t* dst = q + size_t(row) * k + size_t(g) * MoeConfig::kBlockSize;
            float max_abs = 0.0f;
            for (int i = 0; i < MoeConfig::kBlockSize; ++i) {
                max_abs = std::max(max_abs, std::fabs(src[i]));
            }
            const float clamped = std::max(max_abs, MoeConfig::kQuantFloorInput);
            if (mode == QuantMode::Fused) {
                const float scale = clamped / MoeConfig::kE4M3Max;
                const float inv_scale = 1.0f / scale;
                scales[size_t(row) * groups + g] = scale;
                for (int i = 0; i < MoeConfig::kBlockSize; ++i) {
                    dst[i] = e4m3fn_encode_host(src[i] * inv_scale);
                }
            } else {
                const float scale = clamped * (1.0f / MoeConfig::kE4M3Max);
                scales[size_t(row) * groups + g] = scale;
                for (int i = 0; i < MoeConfig::kBlockSize; ++i) {
                    dst[i] = e4m3fn_encode_host(src[i] / scale);
                }
            }
        }
    }
}

inline void dequantize_fp8_128_host(const uint8_t* q, const float* scales, int m, int k, float* out) {
    const int groups = k / MoeConfig::kBlockSize;
    for (int row = 0; row < m; ++row) {
        for (int g = 0; g < groups; ++g) {
            const float scale = scales[size_t(row) * groups + g];
            const size_t base = size_t(row) * k + size_t(g) * MoeConfig::kBlockSize;
            for (int i = 0; i < MoeConfig::kBlockSize; ++i) {
                out[base + i] = e4m3fn_decode_host(q[base + i]) * scale;
            }
        }
    }
}

// Fused SiLU-and-mul + 128-block FP8 quantization (matches reference/moe.py:quantize_hidden).
inline void silu_and_mul_quant_fp8_128_host(const float* gate_up, int m, int inter_size,
                                            uint8_t* q, float* scales,
                                            QuantMode mode = QuantMode::Fused) {
    if (inter_size <= 0 || (inter_size % MoeConfig::kBlockSize) != 0) {
        throw std::invalid_argument("silu_and_mul_quant_fp8_128_host: invalid inter_size");
    }
    const int groups = inter_size / MoeConfig::kBlockSize;
    std::vector<float> tmp(MoeConfig::kBlockSize);
    for (int row = 0; row < m; ++row) {
        const float* gate = gate_up + size_t(row) * (2 * inter_size);
        const float* up = gate + inter_size;
        for (int g = 0; g < groups; ++g) {
            float max_abs = 0.0f;
            for (int i = 0; i < MoeConfig::kBlockSize; ++i) {
                const int idx = g * MoeConfig::kBlockSize + i;
                float v;
                if (mode == QuantMode::Fused) {
                    v = silu_f32_host(gate[idx]) * up[idx];
                } else {
                    v = round_bf16_host(round_bf16_host(silu_f32_host(gate[idx])) * up[idx]);
                }
                tmp[i] = v;
                max_abs = std::max(max_abs, std::fabs(v));
            }
            const float scale = (mode == QuantMode::Fused)
                                    ? std::max(max_abs / MoeConfig::kE4M3Max, MoeConfig::kQuantFloorHidden)
                                    : (std::max(max_abs, MoeConfig::kQuantFloorInput) * (1.0f / MoeConfig::kE4M3Max));
            scales[size_t(row) * groups + g] = scale;
            const size_t base = size_t(row) * inter_size + size_t(g) * MoeConfig::kBlockSize;
            for (int i = 0; i < MoeConfig::kBlockSize; ++i) {
                q[base + i] = e4m3fn_encode_host(tmp[i] / scale);
            }
        }
    }
}

// 128x128 block-scaled FP8 linear in exact K-block order: (dot * a_scale) * w_scale.
inline void block_linear_fp8_host(const uint8_t* a_q, const float* a_scales, int m, int k,
                                  const uint8_t* w_q, const float* w_scales, int n, float* out) {
    const int k_blocks = k / MoeConfig::kBlockSize;
    std::fill(out, out + size_t(m) * n, 0.0f);
    for (int g = 0; g < k_blocks; ++g) {
        for (int row = 0; row < m; ++row) {
            const float sa = a_scales[size_t(row) * k_blocks + g];
            const uint8_t* a_ptr = a_q + size_t(row) * k + size_t(g) * MoeConfig::kBlockSize;
            for (int col = 0; col < n; ++col) {
                const float sw = w_scales[size_t(col / MoeConfig::kBlockSize) * k_blocks + g];
                const uint8_t* w_ptr = w_q + size_t(col) * k + size_t(g) * MoeConfig::kBlockSize;
                float dot = 0.0f;
                for (int i = 0; i < MoeConfig::kBlockSize; ++i) {
                    dot += e4m3fn_decode_host(a_ptr[i]) * e4m3fn_decode_host(w_ptr[i]);
                }
                out[size_t(row) * n + col] += (dot * sa) * sw;
            }
        }
    }
}

// Deterministic host token-expert bucketing matching the on-device prefix-sum + permute kernels.
inline void bucket_experts_host(const int32_t* top_ids, int m, int tile_m,
                                std::vector<int32_t>& expert_counts,
                                std::vector<int32_t>& expert_offsets,
                                std::vector<int32_t>& sorted_token_ids,
                                std::vector<int32_t>& inverse_map,
                                std::vector<MoeTile>& tiles) {
    constexpr int E = MoeConfig::kNumExperts;
    constexpr int K = MoeConfig::kTopK;
    const int total = m * K;
    expert_counts.assign(E, 0);
    expert_offsets.assign(E + 1, 0);
    sorted_token_ids.assign(total, -1);
    inverse_map.assign(total, -1);
    tiles.clear();

    for (int p = 0; p < total; ++p) {
        const int e = top_ids[p];
        if (e < 0 || e >= E) throw std::invalid_argument("bucket_experts_host: invalid expert id");
        ++expert_counts[e];
    }
    int off = 0;
    for (int e = 0; e < E; ++e) {
        expert_offsets[e] = off;
        const int c = expert_counts[e];
        for (int t = 0; t < c; t += tile_m) {
            tiles.push_back(MoeTile{e, off + t, std::min(tile_m, c - t)});
        }
        off += c;
    }
    expert_offsets[E] = off;

    std::vector<int32_t> cursors(E, 0);
    for (int p = 0; p < total; ++p) {
        const int e = top_ids[p];
        const int dst = expert_offsets[e] + cursors[e]++;
        sorted_token_ids[dst] = p / K;
        inverse_map[p] = dst;
    }
}

// Decode path IDs (ascending token order) from one PerTile entry.
inline int dedup_entry_decode_paths_host(const MoeDedupEntry& ent,
                                         int (&paths)[MoeConfig::kDecodeThreshold]) noexcept {
    int cnt = 0;
    uint32_t mask = ent.tok_mask & 0xFFFFu;
    for (int tok = 0; tok < MoeConfig::kDecodeThreshold && mask != 0u; ++tok) {
        if ((mask & (1u << tok)) != 0u) {
            const uint32_t sw = (tok < 8) ? ent.slots_lo : ent.slots_hi;
            const int slot = int((sw >> ((tok & 7) * 4)) & 7u);
            paths[cnt++] = (tok << 3) | slot;
            mask &= ~(1u << tok);
        }
    }
    return cnt;
}

// Deterministic host zero-permute deduplication for M = 1..16 matching moe_dedup_m2_16_kernel.
// Emits unique (expert_id, intra-token dup_rank) tiles in first-appearance order.
// For real routing (8 distinct experts per token), dup_rank is always 0 and every active expert
// collapses into 1 entry with count in 1..M (16-bit tok_mask + 4-bit per-token k_slot).
inline void dedup_experts_m2_16_host(const int32_t* top_ids, int m,
                                     std::vector<MoeDedupEntry>& entries) {
    if (m < 1 || m > MoeConfig::kDecodeThreshold) {
        throw std::invalid_argument("dedup_experts_m2_16_host: m out of [1, 16]");
    }
    const int total = m * MoeConfig::kTopK;
    int32_t keys[MoeConfig::kDecodeThreshold * MoeConfig::kTopK];
    for (int t = 0; t < m; ++t) {
        for (int s = 0; s < MoeConfig::kTopK; ++s) {
            const int p = t * MoeConfig::kTopK + s;
            const int32_t e = top_ids[p];
            if (e < 0 || e >= MoeConfig::kNumExperts) {
                throw std::invalid_argument("dedup_experts_m2_16_host: invalid expert id");
            }
            int dup_rank = 0;
            for (int prev = 0; prev < s; ++prev) {
                if (top_ids[t * MoeConfig::kTopK + prev] == e) ++dup_rank;
            }
            keys[p] = (dup_rank << 8) | e;
        }
    }
    entries.clear();
    for (int p = 0; p < total; ++p) {
        const int32_t k = keys[p];
        bool seen_before = false;
        for (int q = 0; q < p; ++q) {
            if (keys[q] == k) {
                seen_before = true;
                break;
            }
        }
        if (seen_before) continue;
        uint32_t tok_mask = 0u, slots_lo = 0u, slots_hi = 0u;
        int cnt = 0;
        for (int q = p; q < total; ++q) {
            if (keys[q] == k) {
                const int tok = q >> 3;
                const int slot = q & 7;
                tok_mask |= (1u << tok);
                if (tok < 8) slots_lo |= uint32_t(slot) << (tok * 4);
                else         slots_hi |= uint32_t(slot) << ((tok - 8) * 4);
                ++cnt;
            }
        }
        entries.push_back(MoeDedupEntry{
            uint32_t(k & 0xFF) | (uint32_t(cnt) << 16),
            tok_mask,
            slots_lo,
            slots_hi,
        });
    }
}

// Alias for M = 1..16 host zero-permute deduplication.
inline void dedup_experts_m2_8_host(const int32_t* top_ids, int m,
                                    std::vector<MoeDedupEntry>& entries) {
    dedup_experts_m2_16_host(top_ids, m, entries);
}

// Deterministic FP32 weighted unpermute-reduce into BF16 (zero atomics).
inline void weighted_unpermute_reduce_host(const float* down_sorted,
                                           const int32_t* inverse_map,
                                           const float* top_weights,
                                           int m, int hidden,
                                           bool pre_weighted,
                                           uint16_t* routed_bf16,
                                           float* routed_f32 = nullptr) {
    constexpr int K = MoeConfig::kTopK;
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < hidden; ++col) {
            float acc = 0.0f;
            for (int r = 0; r < K; ++r) {
                const int p = row * K + r;
                const float v = down_sorted[size_t(inverse_map[p]) * hidden + col];
                acc += pre_weighted ? v : (v * top_weights[p]);
            }
            if (routed_f32 != nullptr) routed_f32[size_t(row) * hidden + col] = acc;
            routed_bf16[size_t(row) * hidden + col] = f32_to_bf16_rn_host(acc);
        }
    }
}

#if defined(__CUDACC__) || defined(Q4_MOE_CUDA)

// 显存中的只读单层 MoE 权重（按字段连续存放的原生 FP8 路由专家，
// native BF16 router and shared expert; ZERO E8M0 conversion).
// Layout matches EngineWeights::layer_experts() directly with zero extra copy.
struct MoeLayerWeights {
    const __nv_bfloat16* router = nullptr;          // [256, 2048] BF16
    const __nv_bfloat16* shared_gate_up = nullptr;  // [1024, 2048] BF16 (gate concatenated with up)
    const __nv_bfloat16* shared_down = nullptr;     // [2048, 512] BF16
    const __nv_bfloat16* shared_gate = nullptr;     // [1, 2048] BF16
    const uint8_t* w13 = nullptr;                   // [256, 1024, 2048] F8_E4M3
    const float* w13_scale_inv = nullptr;           // [256, 8, 16]      F32
    const uint8_t* w2 = nullptr;                    // [256, 2048, 512]  F8_E4M3
    const float* w2_scale_inv = nullptr;            // [256, 16, 4]      F32
};

// Pre-allocated device scratch pointers derived from MoeWorkspaceLayout.
struct MoeWorkspace {
    MoeWorkspaceLayout layout{};
    __nv_bfloat16* router_scores = nullptr;
    int32_t* top_ids = nullptr;
    float* top_weights = nullptr;
    float* margins = nullptr;
    uint8_t* a1_q = nullptr;
    float* a1_scales = nullptr;
    uint8_t* a2_q = nullptr;
    float* a2_scales = nullptr;
    int32_t* expert_counts = nullptr;
    int32_t* expert_offsets = nullptr;
    int32_t* expert_cursors = nullptr;
    int32_t* num_tiles = nullptr;
    MoeTile* tiles = nullptr;
    int32_t* sorted_tok_ids = nullptr;
    float* sorted_weights = nullptr;
    int32_t* inverse_map = nullptr;
    __nv_bfloat16* down_sorted = nullptr;
    __nv_bfloat16* shared_up = nullptr;
    __nv_bfloat16* shared_act = nullptr;

    static MoeWorkspace bind(void* base_ptr, const MoeWorkspaceLayout& layout) {
        if (!base_ptr) throw std::invalid_argument("MoeWorkspace::bind: null base pointer");
        auto* p = static_cast<uint8_t*>(base_ptr);
        MoeWorkspace ws{};
        ws.layout = layout;
        ws.router_scores = reinterpret_cast<__nv_bfloat16*>(p + layout.router_scores_off);
        ws.top_ids = reinterpret_cast<int32_t*>(p + layout.top_ids_off);
        ws.top_weights = reinterpret_cast<float*>(p + layout.top_weights_off);
        ws.margins = reinterpret_cast<float*>(p + layout.margins_off);
        ws.a1_q = p + layout.a1_q_off;
        ws.a1_scales = reinterpret_cast<float*>(p + layout.a1_scales_off);
        ws.a2_q = p + layout.a2_q_off;
        ws.a2_scales = reinterpret_cast<float*>(p + layout.a2_scales_off);
        ws.expert_counts = reinterpret_cast<int32_t*>(p + layout.expert_counts_off);
        ws.expert_offsets = reinterpret_cast<int32_t*>(p + layout.expert_offsets_off);
        ws.expert_cursors = reinterpret_cast<int32_t*>(p + layout.expert_cursors_off);
        ws.num_tiles = reinterpret_cast<int32_t*>(p + layout.num_tiles_off);
        ws.tiles = reinterpret_cast<MoeTile*>(p + layout.tiles_off);
        ws.sorted_tok_ids = reinterpret_cast<int32_t*>(p + layout.sorted_tok_ids_off);
        ws.sorted_weights = reinterpret_cast<float*>(p + layout.sorted_weights_off);
        ws.inverse_map = reinterpret_cast<int32_t*>(p + layout.inverse_map_off);
        ws.down_sorted = reinterpret_cast<__nv_bfloat16*>(p + layout.down_sorted_off);
        ws.shared_up = reinterpret_cast<__nv_bfloat16*>(p + layout.shared_up_off);
        ws.shared_act = reinterpret_cast<__nv_bfloat16*>(p + layout.shared_act_off);
        return ws;
    }
};

// Separate output buffers for deferred HC gated FP32 residual combine.
struct MoeOutput {
    __nv_bfloat16* routed = nullptr;       // [M, 2048] BF16
    __nv_bfloat16* shared = nullptr;       // [M, 2048] BF16 (ungated)
    __nv_bfloat16* shared_gate = nullptr;  // [M, 1]    BF16
};

// Kernel launchers (zero host syncs, zero cudaMalloc, CUDA-Graph safe).
void launch_moe_router_topk(const __nv_bfloat16* router_logits, int m,
                            int32_t* top_ids, float* top_weights, float* margins,
                            cudaStream_t stream);

void launch_moe_quant_fp8_128(const __nv_bfloat16* x, int m, int k,
                              uint8_t* q, float* scales,
                              cudaStream_t stream);

void launch_moe_decode(const uint8_t* w13, const float* w13_scale_inv,
                       const uint8_t* w2, const float* w2_scale_inv,
                       const uint8_t* a1_q, const float* a1_scales,
                       const int32_t* top_ids, const float* top_weights,
                       int m,
                       uint8_t* a2_q, float* a2_scales,
                       __nv_bfloat16* routed_out,
                       cudaStream_t stream);

// Deterministic zero-permute deduplicated decode path for M = 2..32.
// For M > 16, ws.router_scores holds up to M*8 entries. PerTile reads two
// tile counts. Merged reads one count and requires a precomputed router table.
// down_mode: 0 = 自动（M=2..16 时使用针对二级缓存优化并做严格 FP32 归约的路径），
//            1 = force dedup_down + contiguous L2 reduce, -1 = force decode_down_reduce.
// ar_order: for M=2..8 use the M=1 gate/up reduction tree on deduplicated tiles.
void launch_moe_decode_dedup(const uint8_t* w13, const float* w13_scale_inv,
                             const uint8_t* w2, const float* w2_scale_inv,
                             const uint8_t* a1_q, const float* a1_scales,
                             const int32_t* top_ids, const float* top_weights,
                             int m,
                             MoeWorkspace& ws,
                             __nv_bfloat16* routed_out,
                             cudaStream_t stream,
                             bool pre_deduped = false,
                             int down_mode = 0,
                             bool ar_order = false,
                             MoeDedupLayout layout = MoeDedupLayout::PerTile);

// 融合激活值 FP8 量化与单线程块 M=2..16 专家去重（要求 x/a1_q 按 32 字节对齐）。
void launch_moe_quant_fp8_128_and_dedup(const __nv_bfloat16* x, int m,
                                        const int32_t* top_ids,
                                        MoeWorkspace& ws,
                                        cudaStream_t stream);

void launch_moe_prefill(const uint8_t* w13, const float* w13_scale_inv,
                        const uint8_t* w2, const float* w2_scale_inv,
                        const uint8_t* a1_q, const float* a1_scales,
                        const int32_t* top_ids, const float* top_weights,
                        int m,
                        MoeWorkspace& ws,
                        __nv_bfloat16* routed_out,
                        cudaStream_t stream,
                        int forced_tile_m = 0);

void launch_moe_unpermute_reduce(const __nv_bfloat16* down_sorted,
                                 const int32_t* inverse_map,
                                 int m,
                                 __nv_bfloat16* routed_out,
                                 cudaStream_t stream);

void launch_moe_shared_gate(const __nv_bfloat16* x,
                            const __nv_bfloat16* w,
                            int m,
                            __nv_bfloat16* out,
                            cudaStream_t stream);

void launch_moe_shared_expert(cublasHandle_t blas,
                              const __nv_bfloat16* x, int m,
                              const MoeLayerWeights& w,
                              MoeWorkspace& ws,
                              __nv_bfloat16* shared_out,
                              __nv_bfloat16* shared_gate_out,
                              cudaStream_t stream, bool batch_ar_order = false);

void launch_moe_silu_and_mul_bf16(const __nv_bfloat16* gate_up, int m, int inter_size,
                                  __nv_bfloat16* out, cudaStream_t stream);

// SM120 fused dense BF16->FP32->BF16 kernels for M = 1..64 (32B-aligned pointers).
void launch_moe_router_topk_fused(const __nv_bfloat16* x,
                                  const __nv_bfloat16* router,
                                  int m,
                                  int32_t* top_ids,
                                  float* top_weights,
                                  float* margins,
                                  cudaStream_t stream);

// SM120 fused Cluster-16 Router + Top-8 Softmax + Dynamic 128-block FP8 Quantization
// (+ optional M=2..16 zero-permute dedup when num_tiles and dedup_entries are non-null)
// for M = 1..64 (32B-aligned x, router, a1_q). Hides quant_fp8_128 behind the Cluster-16
// router GEMM + Top-8 softmax and eliminates 40 launches/step across M = 1..64.
void launch_moe_router_topk_and_quant_fused(const __nv_bfloat16* x,
                                            const __nv_bfloat16* router,
                                            int m,
                                            int32_t* top_ids,
                                            float* top_weights,
                                            float* margins,
                                            uint8_t* a1_q,
                                            float* a1_scales,
                                            cudaStream_t stream,
                                            int32_t* num_tiles = nullptr,
                                            MoeDedupEntry* dedup_entries = nullptr);

// SM120 无集群双核函数提前启动 Router + Top-8 Softmax + Dynamic 128-block FP8 Quantization
// (+ optional M=2..32 SMEM dedup) for M = 1..64 (32B-aligned x, router, a1_q).
// For M > 16, allocate M*8 entries. PerTile writes two counts with a 128-entry
// stride. Merged writes one count for M=17..32 and splits experts with >16 paths.
// Uses `temp_partial_f32` (4 * ceil(M/kMTile) * kMTile * 256 floats, e.g. ws.down_sorted) for
// Split-K=4 FP32 partials (zero global atomics, zero Cluster-16 GPC co-scheduling stalls with
// aux_stream shared_expert). When `pdl_wait_stage1` is true, the first kernel prefetches 100% of the
// router weights before `griddepcontrol.wait` to overlap with upstream `mlp_hc`.
// Otherwise X and router must be independent of the previous grid. The first
// output store still waits, allowing same-stream reuse of temp_partial_f32.
void launch_moe_router_2k_fused(const __nv_bfloat16* x,
                                const __nv_bfloat16* router,
                                int m,
                                float* temp_partial_f32,
                                int32_t* top_ids,
                                float* top_weights,
                                float* margins,
                                uint8_t* a1_q,
                                float* a1_scales,
                                cudaStream_t stream,
                                int32_t* num_tiles = nullptr,
                                MoeDedupEntry* dedup_entries = nullptr,
                                bool pdl_wait_stage1 = false,
                                MoeDedupLayout layout = MoeDedupLayout::PerTile);

void launch_moe_shared_gate_up_silu_mul(const __nv_bfloat16* x,
                                        const __nv_bfloat16* shared_gate_up,
                                        int m,
                                        __nv_bfloat16* shared_act,
                                        cudaStream_t stream);

void launch_moe_shared_down_and_gate(const __nv_bfloat16* shared_act,
                                     const __nv_bfloat16* shared_down,
                                     const __nv_bfloat16* x,
                                     const __nv_bfloat16* shared_gate,
                                     int m,
                                     __nv_bfloat16* shared_out,
                                     __nv_bfloat16* shared_gate_out,
                                     cudaStream_t stream);

// Full SM120 MoE layer forward (zero host syncs, CUDA-Graph safe).
// Caller must bind `blas` (and optional `shared_blas` if `shared_stream` is set)
// with CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION before graph capture.
// When `shared_stream`, `shared_blas`, `fork_event`, and `join_event` are all
// provided (and `shared_stream != stream`), the BF16 shared expert runs
// concurrently with routed FP8 experts using graph-safe event fork/join.
void moe_forward(cublasHandle_t blas,
                 const __nv_bfloat16* x, int m,
                 const MoeLayerWeights& weights,
                 MoeWorkspace& ws,
                 MoeOutput& out,
                 cudaStream_t stream,
                 bool record_margins = false,
                 cudaStream_t shared_stream = nullptr,
                 cublasHandle_t shared_blas = nullptr,
                 cudaEvent_t fork_event = nullptr,
                 cudaEvent_t join_event = nullptr);

// 启用核函数提前启动的重载版本：when `pdl_wait_router` is true (and Q4_MOE_ROUTER_2K=1), the first kernel of the
// Zero-Cluster 2-kernel router prefetches 100% of the router weights before `griddepcontrol.wait`
// so router DRAM latency overlaps with upstream `mlp_hc` (`hc_silu_up_gate_mix_fused_pdl`).
// ar_order selects the M=1 FP8 gate/up arithmetic order for M=2..8 verification batches.
// batch_ar_order selects the B=2..8 C2 decode order for M<=32 verification batches.
void moe_forward_pdl(cublasHandle_t blas,
                     const __nv_bfloat16* x, int m,
                     const MoeLayerWeights& weights,
                     MoeWorkspace& ws,
                     MoeOutput& out,
                     cudaStream_t stream,
                     bool record_margins,
                     cudaStream_t shared_stream,
                     cublasHandle_t shared_blas,
                     cudaEvent_t fork_event,
                     cudaEvent_t join_event,
                     bool pdl_wait_router,
                     bool ar_order = false, bool batch_ar_order = false);

#endif  // defined(__CUDACC__) || defined(Q4_MOE_CUDA)

}  // namespace q4::engine
