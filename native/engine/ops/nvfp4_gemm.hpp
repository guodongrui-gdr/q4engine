#pragma once

#include "engine/core/dtype.hpp"
#include "engine/ops/gemm.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// -----------------------------------------------------------------------------
// SM120 Blackwell NVFP4 (FP4 E2M1 + block-16 FP8 E4M3FN + FP32 tensor scale_2)
// Shared architecture-agnostic primitives for Muse Glimmer 1.5, DFlash2-16, etc.
// -----------------------------------------------------------------------------
inline constexpr int kNvfp4BlockSize = 16;
inline constexpr int kNvfp4SfTileM = 128;
inline constexpr int kNvfp4SfTileK = 4;
inline constexpr float kNvfp4MaxVal = 6.0f;
inline constexpr float kNvfp8E4M3MaxVal = 448.0f;
inline constexpr float kNvfp4GlobalScaleNum = 2688.0f; // 6.0 * 448.0
inline constexpr float kNvfp4MinBlockScale = 1.0f / 512.0f; // 2^-9
inline constexpr int kNvfp4LmHeadMaxTopK = 64;
inline constexpr int kNvfp4LmHeadMaxBatchM = 128;
inline constexpr size_t kNvfp4LtDefaultWorkspaceBytes = size_t{32} << 20;

// -----------------------------------------------------------------------------
// Portable CPU/host FP4 E2M1 & FP8 E4M3FN & Blackwell 128x4 SF swizzle helpers
// -----------------------------------------------------------------------------
inline constexpr float fp4_e2m1_nibble_to_f32(uint8_t nibble) noexcept {
    constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nibble & 0xFu];
}

// IEEE RTNE saturating FP32 -> FP4 E2M1 nibble (matches SM120 cvt.rn.satfinite.e2m1x2.f32).
inline uint8_t f32_to_fp4_e2m1_nibble(float v) noexcept {
    if (std::isnan(v)) {
        return 7u; // positive MAXNORM, matching CUDA __nv_cvt_float_to_fp4
    }
    const uint8_t sign = std::signbit(v) ? 8u : 0u;
    const float ax = std::fabs(v);
    uint8_t mag = 0u;
    if (ax <= 0.25f) {
        mag = 0u;
    } else if (ax < 0.75f) {
        mag = 1u;
    } else if (ax <= 1.25f) {
        mag = 2u;
    } else if (ax < 1.75f) {
        mag = 3u;
    } else if (ax <= 2.5f) {
        mag = 4u;
    } else if (ax < 3.5f) {
        mag = 5u;
    } else if (ax <= 5.0f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    return static_cast<uint8_t>(sign | mag);
}

// Pack two FP4 nibbles: low nibble = even column, high nibble = odd column.
inline constexpr uint8_t pack_fp4x2(uint8_t lo_even, uint8_t hi_odd) noexcept {
    return static_cast<uint8_t>((lo_even & 0xFu) | ((hi_odd & 0xFu) << 4));
}

// Bit-exact IEEE RTNE saturating FP32 -> FP8 E4M3FN (matches SM120 cvt.rn.satfinite.e4m3x2.f32).
inline uint8_t f32_to_fp8_e4m3fn_bits(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return 0x7Fu; // NaN
    }
    if (abs_bits >= 0x43E00000u) { // >= 448.0f (incl. +Inf)
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (abs_bits == 0u) {
        return sign;
    }
    const int exp_f = static_cast<int>((abs_bits >> 23) & 0xFFu) - 127;
    const uint32_t frac = abs_bits & 0x7FFFFFu;
    if (exp_f < -6) {
        // Subnormal range: representable values are m * 2^-9, m in [0..7].
        const int shift = 14 - exp_f; // >= 21
        if (shift > 24) {
            return sign; // < 2^-10 rounds to 0
        }
        const uint32_t mant24 = frac | 0x800000u;
        uint32_t q = mant24 >> shift;
        const uint32_t rem = mant24 & ((uint32_t{1} << shift) - 1u);
        const uint32_t half = uint32_t{1} << (shift - 1);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            ++q;
        }
        if (q >= 8u) {
            return static_cast<uint8_t>(sign | 0x08u); // promotes to min normal (2^-6)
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

// Blackwell SM120 / cuBLASLt VEC16_UE4M3 128x4 SF block-scale swizzle geometry.
inline constexpr size_t nvfp4_align_up(size_t value, size_t alignment) noexcept {
    return ((value + alignment - 1) / alignment) * alignment;
}

inline constexpr size_t nvfp4_swizzled_sf_rows(size_t rows) noexcept {
    return nvfp4_align_up(rows, static_cast<size_t>(kNvfp4SfTileM));
}

inline constexpr size_t nvfp4_swizzled_sf_k_blocks(size_t k) noexcept {
    return nvfp4_align_up(k / static_cast<size_t>(kNvfp4BlockSize),
                          static_cast<size_t>(kNvfp4SfTileK));
}

inline constexpr size_t nvfp4_swizzled_sf_size(size_t rows, size_t k) noexcept {
    return nvfp4_swizzled_sf_rows(rows) * nvfp4_swizzled_sf_k_blocks(k);
}

// Exact Blackwell 128x4 SF swizzle offset (matches cuBLASLt CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
// and CUTLASS Sm1xxBlkScaledConfig):
//   tile_m = r / 128, tile_k = c / 4, k_tiles = k_blocks_padded / 4
//   offset = ((tile_m * k_tiles + tile_k) * 32 + (r % 32)) * 16 + ((r % 128) / 32) * 4 + (c % 4)
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr size_t nvfp4_swizzled_sf_offset(
    size_t row, size_t k_block, size_t k_blocks_padded) noexcept {
    const size_t k_tiles = k_blocks_padded >> 2;
    const size_t tile_m = row >> 7;
    const size_t tile_k = k_block >> 2;
    const size_t r_mod_128 = row & 127u;
    const size_t inner_m_group = r_mod_128 >> 5;  // 0..3
    const size_t inner_m_lane = r_mod_128 & 31u;  // 0..31
    const size_t inner_k = k_block & 3u;          // 0..3
    return (((tile_m * k_tiles + tile_k) << 5) + inner_m_lane) * 16u +
           (inner_m_group << 2) + inner_k;
}

// -----------------------------------------------------------------------------
// Shared NVFP4 Weight Descriptor (matches MuseNvfp4Weight field-for-field)
// -----------------------------------------------------------------------------
struct Nvfp4WeightView {
    const uint8_t* data = nullptr;             // [rows, cols/2] packed FP4 E2M1 (row-major, 32B/256B aligned)
    const uint8_t* scale = nullptr;            // [rows, cols/16] FP8 E4M3FN row-major block16 scales
    const uint8_t* scale_swizzled = nullptr;   // [pad128(rows), pad4(cols/16)] 128x4 swizzled UE4M3 (nullable for W4A16-only)
    const float* weight_scale_2_dev = nullptr; // optional device ptr to FP32 weight_scale_2 (amax / 2688.0)
    const float* input_scale_dev = nullptr;    // optional device ptr to FP32 static input_scale (amax / 2688.0; nullptr for W4A16)
    float weight_scale_2 = 1.0f;               // host copy of weight_scale_2
    float input_scale = 0.0f;                  // host copy of static input_scale (>0 for W4A4 static MLP; 0 for W4A16)
    size_t rows = 0;                           // N (output features)
    size_t cols = 0;                           // K (input features, unpacked element count, multiple of 16)
};

enum class Nvfp4GemmMode : uint8_t {
    Auto = 0,       // Automatic SM120 bandwidth/compute limit estimation (带宽/算力上限估算: W4A16 vs W4A4)
    ForceW4A16 = 1, // Force W4A16 (BF16 activations x NVFP4 weights, strict FP32 accum)
    ForceW4A4 = 2,  // Force W4A4 (NVFP4 activations x NVFP4 weights via Blackwell TC, strict FP32 accum)
};

enum class Nvfp4ActScaleMode : uint8_t {
    StaticPerTensor = 0,  // Use calibrated static input_scale (single-pass quantize, 100% CUDA-Graph safe)
    DynamicPerTensor = 1, // Compute per-batch amax / 2688.0 on GPU (device alpha, CUDA-Graph safe)
    DynamicPerToken = 2,  // Compute per-row amax[m] / 2688.0 on GPU (QAT training recipe parity)
};

struct Nvfp4LmHeadEpilogue {
    float output_multiplier = 1.0f; // e.g. 0.19611613513818404f for Muse Glimmer
    float logit_softcap = 0.0f;     // e.g. 20.0f -> softcap * tanhf(v / softcap); <= 0 disables
};

struct Nvfp4GemmPlan {
    bool use_w4a4 = false;
    bool use_w4a16_gemv = false;
    bool use_w4a16_tc = false;
    int m = 0;
    int n = 0;
    int k = 0;
    int split_k = 1;
    size_t workspace_bytes = 0;
};

// Deterministic SM120 dispatch planner for Y[M, N] = X[M, K] @ W[N, K]^T.
inline Nvfp4GemmPlan plan_nvfp4_gemm(
    int m,
    int n,
    int k,
    bool has_swizzled_scales,
    Nvfp4GemmMode mode = Nvfp4GemmMode::Auto,
    int num_sms = kSm120DefaultSms) noexcept {
    (void)num_sms;
    Nvfp4GemmPlan p{};
    p.m = m;
    p.n = n;
    p.k = k;
    if (m <= 0 || n <= 0 || k <= 0 || (k % kNvfp4BlockSize) != 0) {
        return p;
    }

    const bool w4a4_eligible = has_swizzled_scales && ((n % 16) == 0) && ((k % 64) == 0);
    if (mode == Nvfp4GemmMode::ForceW4A4 && w4a4_eligible) {
        p.use_w4a4 = true;
        return p;
    }
    if (mode == Nvfp4GemmMode::Auto && w4a4_eligible && m >= 16) {
        // Select W4A4 for eligible SM120 batches with at least 16 rows.
        p.use_w4a4 = true;
        return p;
    }

    if (m <= 8 && (k % 64) == 0) {
        p.use_w4a16_gemv = true;
    } else if ((k % 64) == 0) {
        p.use_w4a16_tc = true;
    } else {
        p.use_w4a16_gemv = true;
    }
    return p;
}

// Compute caller-provided workspace bytes for W4A4 quantize + cublasLtMatmul (zero cudaMalloc).
inline constexpr size_t nvfp4_w4a4_workspace_bytes(
    size_t max_m,
    size_t max_k,
    size_t lt_workspace_bytes = kNvfp4LtDefaultWorkspaceBytes) noexcept {
    const size_t a_fp4_bytes = nvfp4_align_up(max_m * (max_k / 2), 256);
    const size_t a_sf_bytes = nvfp4_align_up(nvfp4_swizzled_sf_size(max_m, max_k), 256);
    const size_t a_gscale_bytes = nvfp4_align_up(std::max<size_t>(max_m, 1) * sizeof(float) + 256, 256);
    const size_t lt_bytes = nvfp4_align_up(lt_workspace_bytes, 256);
    return a_fp4_bytes + a_sf_bytes + a_gscale_bytes + lt_bytes;
}

// Compute caller-provided workspace bytes for end-to-end W4A4 SwiGLU MLP (covers both
// SM120a M<=32 fused mxf4nvf4 path and M>32 / fallback cublasLt path with zero cudaMalloc).
inline constexpr size_t nvfp4_mlp_w4a4_workspace_bytes(
    size_t max_m,
    size_t hidden_size,
    size_t intermediate_size,
    size_t lt_workspace_bytes = kNvfp4LtDefaultWorkspaceBytes) noexcept {
    const size_t max_k = (hidden_size >= intermediate_size) ? hidden_size : intermediate_size;
    const size_t gate_up_bf16_bytes =
        nvfp4_align_up(max_m * (intermediate_size * 2u) * sizeof(uint16_t), 256u);
    return gate_up_bf16_bytes + nvfp4_w4a4_workspace_bytes(max_m, max_k, lt_workspace_bytes);
}

// Compute caller-provided workspace bytes for fused NVFP4 LM Head greedy argmax / top-k.
inline constexpr size_t nvfp4_lm_head_workspace_bytes(
    size_t max_m,
    size_t n,
    size_t top_k = 1,
    int num_sms = kSm120DefaultSms) noexcept {
    const size_t eff_k = std::max<size_t>(1, top_k);
    const size_t max_blocks = static_cast<size_t>(std::max(num_sms * 4, 752));
    const size_t n_blocks = std::min(max_blocks, (n + 63) / 64);
    const size_t vals_bytes = nvfp4_align_up(max_m * n_blocks * eff_k * sizeof(float), 256);
    const size_t ids_bytes = nvfp4_align_up(max_m * n_blocks * eff_k * sizeof(int32_t), 256);
    const size_t m_pack_pad = nvfp4_align_up(max_m, 16u);
    const size_t pack_bytes = nvfp4_align_up(m_pack_pad * size_t{8192} * sizeof(uint16_t) + 1024u, 256);
    return vals_bytes + ids_bytes + pack_bytes;
}

// -----------------------------------------------------------------------------
// Portable CPU Reference Implementations (for CPU-only unit tests & auditing)
// -----------------------------------------------------------------------------
inline void nvfp4_swizzle_scales_ref_cpu(
    const uint8_t* scale_linear,
    uint8_t* scale_swizzled,
    size_t rows,
    size_t k) noexcept {
    const size_t k_blocks = k / static_cast<size_t>(kNvfp4BlockSize);
    const size_t k_blocks_padded = nvfp4_swizzled_sf_k_blocks(k);
    const size_t total = nvfp4_swizzled_sf_size(rows, k);
    std::fill_n(scale_swizzled, total, uint8_t{0});
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < k_blocks; ++c) {
            const size_t dst = nvfp4_swizzled_sf_offset(r, c, k_blocks_padded);
            scale_swizzled[dst] = scale_linear[r * k_blocks + c];
        }
    }
}

inline void nvfp4_dequant_row_ref_cpu(
    const uint8_t* packed_row,
    const uint8_t* scale_row,
    float weight_scale_2,
    size_t k,
    float* out_f32) noexcept {
    const size_t k_blocks = k / static_cast<size_t>(kNvfp4BlockSize);
    for (size_t b = 0; b < k_blocks; ++b) {
        const float s = fp8_e4m3fn_to_f32(scale_row[b]) * weight_scale_2;
        const size_t col0 = b * static_cast<size_t>(kNvfp4BlockSize);
        for (size_t i = 0; i < 8; ++i) {
            const uint8_t byte = packed_row[b * 8 + i];
            out_f32[col0 + i * 2 + 0] = fp4_e2m1_nibble_to_f32(byte & 0xFu) * s;
            out_f32[col0 + i * 2 + 1] = fp4_e2m1_nibble_to_f32((byte >> 4) & 0xFu) * s;
        }
    }
}

inline void nvfp4_quantize_row_ref_cpu(
    const float* in_f32,
    size_t k,
    float global_scale_2, // amax / 2688.0f
    uint8_t* out_packed,
    uint8_t* out_scale_linear) noexcept {
    const size_t k_blocks = k / static_cast<size_t>(kNvfp4BlockSize);
    const float safe_g2 = (global_scale_2 > 1e-30f) ? global_scale_2 : (1e-12f / kNvfp4GlobalScaleNum);
    for (size_t b = 0; b < k_blocks; ++b) {
        const size_t col0 = b * static_cast<size_t>(kNvfp4BlockSize);
        float amax = 0.0f;
        for (size_t i = 0; i < 16; ++i) {
            amax = std::max(amax, std::fabs(in_f32[col0 + i]));
        }
        uint8_t sf_bits = 0u;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            const float raw_sf = std::clamp(amax / (kNvfp4MaxVal * safe_g2),
                                            kNvfp4MinBlockScale, kNvfp8E4M3MaxVal);
            sf_bits = f32_to_fp8_e4m3fn_bits(raw_sf);
            const float sf_q = fp8_e4m3fn_to_f32(sf_bits);
            if (sf_q > 0.0f) {
                inv_s = 1.0f / (sf_q * safe_g2);
            }
        }
        out_scale_linear[b] = sf_bits;
        for (size_t i = 0; i < 8; ++i) {
            const uint8_t lo = f32_to_fp4_e2m1_nibble(in_f32[col0 + i * 2 + 0] * inv_s);
            const uint8_t hi = f32_to_fp4_e2m1_nibble(in_f32[col0 + i * 2 + 1] * inv_s);
            out_packed[b * 8 + i] = pack_fp4x2(lo, hi);
        }
    }
}

inline float nvfp4_apply_lm_head_epilogue(float raw_logit, const Nvfp4LmHeadEpilogue& ep) noexcept {
    float v = raw_logit * ep.output_multiplier;
    if (ep.logit_softcap > 0.0f) {
        v = ep.logit_softcap * std::tanh(v / ep.logit_softcap);
    }
    return v;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// -----------------------------------------------------------------------------
// 1. Pack Blackwell 128x4 scale factors when loading weights.
// -----------------------------------------------------------------------------
void swizzle_nvfp4_scales_128x4(
    const uint8_t* scale_linear,   // [n, k/16] row-major FP8 E4M3FN
    uint8_t* scale_swizzled,       // [pad128(n), pad4(k/16)] Blackwell 128x4 swizzled UE4M3
    int n,
    int k,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// 2. Blackwell SM120 NVFP4 W4A16 GEMV & Small-M / General GEMM (strict FP32 accum)
// -----------------------------------------------------------------------------
void nvfp4_gemm_w4a16(
    const __nv_bfloat16* x,        // [m, k] BF16 (row-major)
    const Nvfp4WeightView& w,      // [n, k] NVFP4 (uses w.data, w.scale, w.weight_scale_2)
    __nv_bfloat16* y,              // [m, n] BF16 (row-major)
    int m,
    void* workspace,               // optional scratch (nullable for split_k=1)
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait = false,
    bool pdl_trigger = false,
    int num_sms = kSm120DefaultSms);

// -----------------------------------------------------------------------------
// 3. Blackwell SM120 Native NVFP4 W4A4 Quantizers & Tensor Core GEMM
// -----------------------------------------------------------------------------

// Quantize BF16 [m, k] -> packed FP4 E2M1 [m, k/2] + Blackwell 128x4 swizzled UE4M3 scales.
// - StaticPerTensor: uses static_input_scale (>0); out_global_scale_dev optional (writes scalar if non-null).
// - DynamicPerTensor: computes batch amax / 2688.0 into out_global_scale_dev[0].
// - DynamicPerToken: computes per-row amax[row] / 2688.0 into out_global_scale_dev[row].
void quantize_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_scale_swizzled,
    float* out_global_scale_dev,
    int m,
    int k,
    float static_input_scale,
    Nvfp4ActScaleMode scale_mode,
    cudaStream_t stream);

// Fused SwiGLU + NVFP4 Activation Quantizer for MLP down_proj:
// Reads gate_up [m, 2*intermediate_size] BF16 ([gate | up] per row), computes silu(gate)*up in FP32,
// and writes packed FP4 E2M1 [m, intermediate_size/2] + 128x4 swizzled UE4M3 scales in ONE kernel!
void fused_swiglu_quantize_nvfp4_swizzled(
    const __nv_bfloat16* gate_up,
    uint8_t* out_fp4,
    uint8_t* out_scale_swizzled,
    float* out_global_scale_dev,
    int m,
    int intermediate_size,
    float static_input_scale,
    Nvfp4ActScaleMode scale_mode,
    cudaStream_t stream);

// Fused SwiGLU -> BF16 (for W4A16 MLP path on small M, with PDL chaining).
void fused_swiglu_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out_bf16,
    int m,
    int intermediate_size,
    cudaStream_t stream,
    bool pdl_wait = false,
    bool pdl_trigger = false);

// Pre-warm deterministic CUDA 13.0 cublasLt NVFP4 W4A4 heuristic cache before CUDA Graph capture.
bool warmup_nvfp4_w4a4_lt(
    int m,
    int n,
    int k,
    size_t lt_workspace_bytes = kNvfp4LtDefaultWorkspaceBytes,
    cudaStream_t stream = nullptr);

// Native SM120 NVFP4 W4A4 Tensor Core GEMM on pre-quantized swizzled activations:
// Y[m, n] (BF16) = (A_fp4 * A_sf * a_global_scale) @ (W_fp4 * W_sf * w.weight_scale_2)^T
void nvfp4_gemm_w4a4_prequant(
    const uint8_t* a_fp4,
    const uint8_t* a_scale_swizzled,
    const float* a_global_scale_dev, // [1] for Static/DynamicPerTensor, [m] for DynamicPerToken (nullable if Static host)
    float a_global_scale_host,       // used when scale_mode == StaticPerTensor and a_global_scale_dev == nullptr
    Nvfp4ActScaleMode scale_mode,
    const Nvfp4WeightView& w,
    __nv_bfloat16* y,
    int m,
    void* lt_workspace,
    size_t lt_workspace_bytes,
    cudaStream_t stream,
    int num_sms = kSm120DefaultSms);

// Convenience quantize + W4A4 TC GEMM using caller-provided workspace (>= nvfp4_w4a4_workspace_bytes).
void nvfp4_gemm_w4a4(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& w,
    __nv_bfloat16* y,
    int m,
    Nvfp4ActScaleMode scale_mode,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    int num_sms = kSm120DefaultSms);

// End-to-end NVFP4 W4A4 SwiGLU MLP: Y[m, H] = SwiGLU(X[m, H] @ W_gate_up[2I, H]^T) @ W_down[H, I]^T.
// - M <= 32 on SM120a with static w_down.input_scale > 0: quantize(X) -> fused GateUp+SwiGLU->NVFP4
//   -> PDL -> custom mxf4nvf4 Down -> BF16 without an intermediate [m, 2I] BF16 buffer.
// - M <= 32 on SM120a with dynamic down_scale_mode (e.g. DFlash2 DynamicPerToken): quantize(X) ->
//   fused GateUp+SwiGLU->BF16 -> DynamicPerToken quantize + custom mxf4nvf4 Down -> BF16.
// - M > 32 or fallback: quantize(X) -> W4A4 GateUp -> fused_swiglu_quantize_nvfp4_swizzled -> W4A4 Down.
void nvfp4_mlp_w4a4_fused(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& w_gate_up,
    const Nvfp4WeightView& w_down,
    __nv_bfloat16* y,
    int m,
    Nvfp4ActScaleMode gate_up_scale_mode,
    Nvfp4ActScaleMode down_scale_mode,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool bf16_round_before_swiglu = true,
    bool pdl_wait = false,
    bool pdl_trigger = false,
    int num_sms = kSm120DefaultSms);

// End-to-end NVFP4 W4A4 SwiGLU MLP on pre-quantized activations (e.g. from fused PreFFNorm->NVFP4):
// - M <= 32 on SM120a with static w_down.input_scale > 0: 2-kernel PDL-chained
//   GateUp+SwiGLU(BF16-reg-round)->NVFP4 + custom mxf4 Down (accepts linear OR 128x4 swizzled a_sf!).
// - M <= 32 dynamic down: fused GateUp+SwiGLU->BF16 + Dynamic down W4A4.
// - M > 32 or fallback: runs W4A4 GateUp -> fused_swiglu_quantize -> W4A4 Down (auto-swizzles a_sf if linear).
void nvfp4_mlp_w4a4_fused_prequant(
    const uint8_t* a_fp4,
    const uint8_t* a_sf,
    bool a_sf_swizzled,
    const float* a_global_scale_dev,
    float a_global_scale_host,
    Nvfp4ActScaleMode gate_up_scale_mode,
    Nvfp4ActScaleMode down_scale_mode,
    const Nvfp4WeightView& w_gate_up,
    const Nvfp4WeightView& w_down,
    __nv_bfloat16* y,
    int m,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool bf16_round_before_swiglu = true,
    bool pdl_wait = false,
    bool pdl_trigger = false,
    int num_sms = kSm120DefaultSms);

// -----------------------------------------------------------------------------
// 4. W4A16 NVFP4 embed_tokens Fast Gather-Dequant
// -----------------------------------------------------------------------------
void nvfp4_embed_tokens_gather(
    const int32_t* token_ids,      // [m] device token IDs
    const Nvfp4WeightView& embed_w,// [vocab, hidden] NVFP4 (uses data, scale, weight_scale_2)
    __nv_bfloat16* out_bf16,       // [m, hidden] BF16
    int m,
    float embed_scale = 1.0f,
    cudaStream_t stream = nullptr,
    bool pdl_trigger = false);

// -----------------------------------------------------------------------------
// 5. Fused W4A16 NVFP4 lm_head (Full Logits, Greedy Argmax, and Top-K)
// -----------------------------------------------------------------------------
// Full [m, vocab] logits materialization with fused output_multiplier + logit_softcap.
// At least one of out_logits_f32 or out_logits_bf16 must be non-null.
void nvfp4_lm_head_logits(
    const __nv_bfloat16* x,        // [m, k] BF16
    const Nvfp4WeightView& lm_head_w, // [vocab, k] NVFP4
    float* out_logits_f32,         // [m, vocab] FP32 (optional, nullable)
    __nv_bfloat16* out_logits_bf16,// [m, vocab] BF16 (optional, nullable)
    int m,
    const Nvfp4LmHeadEpilogue& epilogue,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait = false,
    int num_sms = kSm120DefaultSms);

// Fused W4A16 NVFP4 lm_head + output_multiplier + logit_softcap + Greedy Argmax (M=1..128).
// ZERO [m, vocab] logits DRAM! Ties broken by lower token ID.
void nvfp4_lm_head_greedy_argmax(
    const __nv_bfloat16* x,        // [m, k] BF16
    const Nvfp4WeightView& lm_head_w, // [vocab, k] NVFP4
    int32_t* out_token_ids,        // [m] device output
    int m,
    const Nvfp4LmHeadEpilogue& epilogue,
    void* workspace,               // >= nvfp4_lm_head_workspace_bytes(m, vocab, 1, num_sms)
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait = false,
    int num_sms = kSm120DefaultSms);

// Fused W4A16 NVFP4 lm_head + output_multiplier + logit_softcap + exact Top-K (M=1..128, 1<=top_k<=64).
// ZERO [m, vocab] logits DRAM! Emits descending (val, id) per row; ties broken by lower ID.
void nvfp4_lm_head_topk(
    const __nv_bfloat16* x,        // [m, k] BF16
    const Nvfp4WeightView& lm_head_w, // [vocab, k] NVFP4
    float* out_vals,               // [m, top_k] FP32 descending logits (post multiplier+softcap)
    int32_t* out_ids,              // [m, top_k] int32 token IDs
    int m,
    int top_k,
    const Nvfp4LmHeadEpilogue& epilogue,
    void* workspace,               // >= nvfp4_lm_head_workspace_bytes(m, vocab, top_k, num_sms)
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait = false,
    int num_sms = kSm120DefaultSms);

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
