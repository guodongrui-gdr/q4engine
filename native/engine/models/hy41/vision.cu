#include "engine/models/hy41/vision.hpp"

#include "engine/core/dtype.hpp"
#include "engine/ops/gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#include "cuda.hpp"
#include "engine/core/cuda_raii.hpp"
#include "engine/ops/sm120_primitives.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine::hy41 {

namespace {

constexpr float kInvSqrt2 = 0.7071067811865475244f;
constexpr float kVisionAttnScale = 0.11785113019775793f; // 1.0 / sqrt(72.0)

[[nodiscard]] size_t align_up_vision(size_t bytes) noexcept {
    constexpr size_t kMask = kVisionWorkspaceAlign - 1u;
    if (bytes > std::numeric_limits<size_t>::max() - kMask) {
        return std::numeric_limits<size_t>::max();
    }
    return (bytes + kMask) & ~kMask;
}

[[nodiscard]] size_t saturating_mul(size_t a, size_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > std::numeric_limits<size_t>::max() / b) {
        return std::numeric_limits<size_t>::max();
    }
    return a * b;
}

[[nodiscard]] size_t saturating_add(size_t a, size_t b) noexcept {
    if (a > std::numeric_limits<size_t>::max() - b) {
        return std::numeric_limits<size_t>::max();
    }
    return a + b;
}

struct VisionWorkspaceLayout {
    size_t buf_a_offset = 0; // hidden [N_p, 1152] / proj0_out [N_m, 4608]
    size_t buf_a_bytes = 0;
    size_t buf_b_offset = 0; // norm_buf / attn_out / fc2_out [N_p, 1152]
    size_t buf_b_bytes = 0;
    size_t buf_c_offset = 0; // patch_bf16 / qkv / mlp_mid / merged / proj2_out
    size_t buf_c_bytes = 0;
    size_t qkv_slice_bytes = 0;
    size_t gemm_ws_offset = 0;
    size_t gemm_ws_bytes = 0;
    size_t total_bytes = 0;
};

[[nodiscard]] VisionWorkspaceLayout plan_vision_workspace(
    size_t max_patches,
    size_t max_merged_tokens) noexcept {
    VisionWorkspaceLayout layout{};
    if (max_patches == 0u) {
        return layout;
    }

    const size_t min_merged = (max_patches + 3u) / 4u;
    const size_t eff_merged = std::max(max_merged_tokens, min_merged);
    constexpr size_t kBf16Bytes = sizeof(uint16_t);

    const size_t hidden_bytes =
        align_up_vision(saturating_mul(saturating_mul(max_patches, Hy41Config::kVisionHiddenSize), kBf16Bytes));
    const size_t perceive_mid_bytes =
        align_up_vision(saturating_mul(saturating_mul(eff_merged, Hy41Config::kVisionPerceiveMidDim), kBf16Bytes));
    const size_t patch_bytes =
        align_up_vision(saturating_mul(saturating_mul(max_patches, kVisionPatchDim), kBf16Bytes));
    const size_t mlp_mid_bytes =
        align_up_vision(saturating_mul(saturating_mul(max_patches, Hy41Config::kVisionIntermediateSize), kBf16Bytes));
    const size_t qkv_total_bytes = saturating_mul(size_t{3}, hidden_bytes);

    layout.qkv_slice_bytes = hidden_bytes;
    layout.buf_a_offset = 0u;
    layout.buf_a_bytes = std::max(hidden_bytes, perceive_mid_bytes);

    layout.buf_b_offset = saturating_add(layout.buf_a_offset, layout.buf_a_bytes);
    layout.buf_b_bytes = hidden_bytes;

    layout.buf_c_offset = saturating_add(layout.buf_b_offset, layout.buf_b_bytes);
    layout.buf_c_bytes = std::max({patch_bytes, qkv_total_bytes, mlp_mid_bytes, perceive_mid_bytes});

    layout.gemm_ws_offset = saturating_add(layout.buf_c_offset, layout.buf_c_bytes);
    layout.gemm_ws_bytes = align_up_vision(kVisionGemmWorkspaceBytes);

    layout.total_bytes = saturating_add(layout.gemm_ws_offset, layout.gemm_ws_bytes);
    return layout;
}

// 计算单轴双线性采样索引与插值权重，严格对齐 PyTorch UpSample.h：
// - 输出尺寸等于网格边长时，直接恒等采样（idx0 = idx1 = out_idx, w = 0）；
// - 否则使用 scale = (out_size + 0.1) / edge，real_scale = 1.0 / scale，
//   src = max(0.0, real_scale * (out_idx + 0.5) - 0.5)。
struct BilinearAxisSample {
    int idx0 = 0;
    int idx1 = 0;
    float weight = 0.0f;
};

[[nodiscard]] BilinearAxisSample compute_bilinear_axis_cpu(
    uint32_t out_idx,
    uint32_t out_size,
    size_t grid_edge) noexcept {
    BilinearAxisSample s{};
    const int edge_i = static_cast<int>(grid_edge);
    if (static_cast<size_t>(out_size) == grid_edge) {
        s.idx0 = static_cast<int>(out_idx);
        s.idx1 = static_cast<int>(out_idx);
        s.weight = 0.0f;
        return s;
    }
    const double scale = (static_cast<double>(out_size) + 0.1) / static_cast<double>(grid_edge);
    const double real_scale = 1.0 / scale;
    double src = real_scale * (static_cast<double>(out_idx) + 0.5) - 0.5;
    if (src < 0.0) {
        src = 0.0;
    }
    const int idx0 = std::min(static_cast<int>(std::floor(src)), edge_i - 1);
    const int idx1 = (idx0 < edge_i - 1) ? (idx0 + 1) : idx0;
    double w = src - static_cast<double>(idx0);
    if (w < 0.0) {
        w = 0.0;
    } else if (w > 1.0) {
        w = 1.0;
    }
    if (idx0 == idx1) {
        w = 0.0;
    }
    s.idx0 = idx0;
    s.idx1 = idx1;
    s.weight = static_cast<float>(w);
    return s;
}

[[nodiscard]] inline float gelu_exact_f32_cpu(float x) noexcept {
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

void validate_grids_and_totals(
    std::span<const Hy41GridThw> grids,
    size_t& total_patches,
    size_t& total_merged_pre,
    size_t& total_merged_out,
    bool check_cuda_grid_limits) {
    total_patches = 0u;
    total_merged_pre = 0u;
    total_merged_out = 0u;
    constexpr uint32_t kMerge = static_cast<uint32_t>(Hy41Config::kVisionSpatialMergeSize);
    for (size_t i = 0; i < grids.size(); ++i) {
        const Hy41GridThw& g = grids[i];
        if (g.t == 0u || g.h < kMerge || g.w < kMerge || (g.h % kMerge) != 0u || (g.w % kMerge) != 0u) {
            throw std::invalid_argument(
                "hy41 vision: invalid grid[" + std::to_string(i) + "] (" +
                std::to_string(g.t) + ", " + std::to_string(g.h) + ", " + std::to_string(g.w) + ")");
        }
        if (check_cuda_grid_limits && g.t > 65535u) {
            throw std::invalid_argument(
                "hy41 vision: grid[" + std::to_string(i) + "] temporal frames exceed 65535");
        }
        const size_t hw = saturating_mul(static_cast<size_t>(g.h), static_cast<size_t>(g.w));
        const size_t patches = saturating_mul(static_cast<size_t>(g.t), hw);
        const size_t h_m = static_cast<size_t>(g.h / kMerge);
        const size_t w_m = static_cast<size_t>(g.w / kMerge);
        const size_t merged_pre = saturating_mul(static_cast<size_t>(g.t), saturating_mul(h_m, w_m));
        const size_t merged_out = saturating_mul(static_cast<size_t>(g.t), saturating_mul(h_m, w_m + 1u));
        if (patches == std::numeric_limits<size_t>::max() ||
            merged_out == std::numeric_limits<size_t>::max() ||
            hw > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("hy41 vision: grid size overflow");
        }
        if (total_patches > std::numeric_limits<size_t>::max() - patches ||
            total_merged_pre > std::numeric_limits<size_t>::max() - merged_pre ||
            total_merged_out > std::numeric_limits<size_t>::max() - merged_out) {
            throw std::overflow_error("hy41 vision: total patch count overflow");
        }
        total_patches += patches;
        total_merged_pre += merged_pre;
        total_merged_out += merged_out;
    }
    if (check_cuda_grid_limits &&
        (total_patches > static_cast<size_t>(std::numeric_limits<int>::max()) ||
         total_merged_pre > static_cast<size_t>(std::numeric_limits<int>::max()))) {
        throw std::overflow_error("hy41 vision: token count exceeds int32 GEMM limit");
    }
}

void layernorm_bf16_cpu(
    std::span<const uint16_t> x,
    const uint16_t* weight,
    const uint16_t* bias,
    std::span<uint16_t> y,
    size_t num_rows,
    size_t dim,
    float eps) {
    const float inv_dim = 1.0f / static_cast<float>(dim);
    for (size_t row = 0; row < num_rows; ++row) {
        const size_t base = row * dim;
        float sum = 0.0f;
        for (size_t c = 0; c < dim; ++c) {
            sum += bf16_bits_to_f32(x[base + c]);
        }
        const float mean = sum * inv_dim;
        float var_sum = 0.0f;
        for (size_t c = 0; c < dim; ++c) {
            const float d = bf16_bits_to_f32(x[base + c]) - mean;
            var_sum += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(var_sum * inv_dim + eps);
        for (size_t c = 0; c < dim; ++c) {
            const float norm = (bf16_bits_to_f32(x[base + c]) - mean) * inv_std;
            const float val = norm * bf16_bits_to_f32(weight[c]) + bf16_bits_to_f32(bias[c]);
            y[base + c] = f32_to_bf16_bits(val);
        }
    }
}

void rmsnorm_bf16_cpu(
    std::span<const uint16_t> x,
    const uint16_t* weight,
    std::span<uint16_t> y,
    size_t num_rows,
    size_t dim,
    float eps) {
    const float inv_dim = 1.0f / static_cast<float>(dim);
    for (size_t row = 0; row < num_rows; ++row) {
        const size_t base = row * dim;
        float sq_sum = 0.0f;
        for (size_t c = 0; c < dim; ++c) {
            const float v = bf16_bits_to_f32(x[base + c]);
            sq_sum += v * v;
        }
        const float rrms = 1.0f / std::sqrt(sq_sum * inv_dim + eps);
        for (size_t c = 0; c < dim; ++c) {
            const float v = bf16_bits_to_f32(x[base + c]) * rrms * bf16_bits_to_f32(weight[c]);
            y[base + c] = f32_to_bf16_bits(v);
        }
    }
}

void linear_bf16_cpu(
    std::span<const uint16_t> x,
    const uint16_t* w,
    const uint16_t* bias,
    std::span<uint16_t> y,
    size_t m,
    size_t n,
    size_t k) {
    for (size_t row = 0; row < m; ++row) {
        const size_t x_base = row * k;
        const size_t y_base = row * n;
        for (size_t col = 0; col < n; ++col) {
            const size_t w_base = col * k;
            float acc = 0.0f;
            for (size_t kk = 0; kk < k; ++kk) {
                acc += bf16_bits_to_f32(x[x_base + kk]) * bf16_bits_to_f32(w[w_base + kk]);
            }
            float out_v = round_bf16_f32(acc);
            if (bias != nullptr) {
                out_v = round_bf16_f32(out_v + bf16_bits_to_f32(bias[col]));
            }
            y[y_base + col] = f32_to_bf16_bits(out_v);
        }
    }
}

void vision_attention_cpu(
    std::span<const uint16_t> q,
    std::span<const uint16_t> k,
    std::span<const uint16_t> v,
    std::span<uint16_t> out,
    std::span<const Hy41GridThw> grids) {
    constexpr size_t kNumHeads = Hy41Config::kVisionNumHeads;
    constexpr size_t kHeadDim = Hy41Config::kVisionHeadDim;
    constexpr size_t kHidden = Hy41Config::kVisionHiddenSize;

    std::vector<float> scores;
    size_t patch_offset = 0u;
    for (const Hy41GridThw& g : grids) {
        const size_t seq_len = static_cast<size_t>(g.h) * static_cast<size_t>(g.w);
        scores.resize(seq_len);
        for (uint32_t ft = 0; ft < g.t; ++ft) {
            const size_t frame_base = patch_offset + static_cast<size_t>(ft) * seq_len;
            for (size_t h = 0; h < kNumHeads; ++h) {
                const size_t head_off = h * kHeadDim;
                for (size_t qi = 0; qi < seq_len; ++qi) {
                    const size_t q_base = (frame_base + qi) * kHidden + head_off;
                    float max_score = -std::numeric_limits<float>::infinity();
                    for (size_t ki = 0; ki < seq_len; ++ki) {
                        const size_t k_base = (frame_base + ki) * kHidden + head_off;
                        float dot = 0.0f;
                        for (size_t d = 0; d < kHeadDim; ++d) {
                            dot += bf16_bits_to_f32(q[q_base + d]) * bf16_bits_to_f32(k[k_base + d]);
                        }
                        const float s = dot * kVisionAttnScale;
                        scores[ki] = s;
                        if (s > max_score) {
                            max_score = s;
                        }
                    }

                    float denom = 0.0f;
                    for (size_t ki = 0; ki < seq_len; ++ki) {
                        const float p = std::exp(scores[ki] - max_score);
                        scores[ki] = p;
                        denom += p;
                    }
                    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

                    const size_t out_base = (frame_base + qi) * kHidden + head_off;
                    for (size_t d = 0; d < kHeadDim; ++d) {
                        float acc = 0.0f;
                        for (size_t ki = 0; ki < seq_len; ++ki) {
                            const size_t v_base = (frame_base + ki) * kHidden + head_off;
                            acc += (scores[ki] * inv_denom) * bf16_bits_to_f32(v[v_base + d]);
                        }
                        out[out_base + d] = f32_to_bf16_bits(acc);
                    }
                }
            }
        }
        patch_offset += static_cast<size_t>(g.t) * seq_len;
    }
}

#if defined(__CUDACC__)

constexpr float kLog2E = 1.4426950408889634074f;
constexpr uint32_t kVisionMaxBatchGrids = 16u;

// 无符号 32 位快速整除（适用范围：被除数 < 2^31，除数在 [1, 2^31 - 1]），
// 编译为 UMUL.HI + SHR，彻底消除设备端整数除法函数调用。
struct VisionFastDivMod {
    uint32_t divisor = 1u;
    uint32_t mul = 0u;
    uint32_t shift = 0u;

    static VisionFastDivMod create(uint32_t d) noexcept {
        VisionFastDivMod fm{};
        fm.divisor = (d == 0u) ? 1u : d;
        if (fm.divisor == 1u) {
            return fm;
        }
        uint32_t s = 0u;
        uint32_t t = fm.divisor - 1u;
        while (t > 0u) {
            t >>= 1u;
            ++s;
        }
        if ((fm.divisor & (fm.divisor - 1u)) == 0u) {
            fm.mul = 0u;
            fm.shift = s;
            return fm;
        }
        const uint64_t num = (uint64_t{1} << (32u + s - 1u)) + static_cast<uint64_t>(fm.divisor) - 1u;
        fm.mul = static_cast<uint32_t>(num / static_cast<uint64_t>(fm.divisor));
        fm.shift = s - 1u;
        return fm;
    }

    __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
        q = (mul == 0u) ? (n >> shift) : (__umulhi(n, mul) >> shift);
        r = n - q * divisor;
    }
};

// 批量位置编码与首层归一化描述符（每批最多 16 个网格，直接按值传入常量参数区）。
struct VisionPosBatchDesc {
    uint32_t num_grids = 0u;
    uint32_t total_patches = 0u;
    size_t batch_patch_base = 0u;
    uint32_t grid_patch_start[kVisionMaxBatchGrids]{};
    uint32_t grid_patch_end[kVisionMaxBatchGrids]{};
    uint32_t grid_h[kVisionMaxBatchGrids]{};
    uint32_t grid_w[kVisionMaxBatchGrids]{};
    VisionFastDivMod div_hw[kVisionMaxBatchGrids]{};
    VisionFastDivMod div_w[kVisionMaxBatchGrids]{};
    double real_sh[kVisionMaxBatchGrids]{};
    double real_sw[kVisionMaxBatchGrids]{};
};

// 批量双向注意力描述符（将多张图/多帧的所有查询分块展平到一维网格，单次启动完成整批）。
struct VisionAttnBatchDesc {
    uint32_t num_grids = 0u;
    uint32_t total_q_tiles = 0u;
    size_t batch_patch_base = 0u;
    uint32_t grid_patch_start[kVisionMaxBatchGrids]{};
    uint32_t grid_seq_len[kVisionMaxBatchGrids]{};
    uint32_t grid_tile_start[kVisionMaxBatchGrids]{};
    uint32_t grid_tile_end[kVisionMaxBatchGrids]{};
    VisionFastDivMod div_tiles_per_frame[kVisionMaxBatchGrids]{};
};

// 批量 2x2 空间合并描述符。
struct VisionMergeBatchDesc {
    uint32_t num_grids = 0u;
    uint32_t total_merged = 0u;
    size_t src_patch_base = 0u;
    size_t dst_merged_base = 0u;
    uint32_t grid_src_start[kVisionMaxBatchGrids]{};
    uint32_t grid_dst_start[kVisionMaxBatchGrids]{};
    uint32_t grid_dst_end[kVisionMaxBatchGrids]{};
    uint32_t grid_w[kVisionMaxBatchGrids]{};
    uint32_t grid_hw[kVisionMaxBatchGrids]{};
    uint32_t grid_w_m[kVisionMaxBatchGrids]{};
    VisionFastDivMod div_hm_wm[kVisionMaxBatchGrids]{};
    VisionFastDivMod div_w_m[kVisionMaxBatchGrids]{};
};

// 批量 perceive 偏置与行尾换行拼接描述符。
struct VisionNewlineBatchDesc {
    uint32_t num_grids = 0u;
    uint32_t total_out_tokens = 0u;
    size_t src_merged_base = 0u;
    size_t dst_token_base = 0u;
    uint32_t grid_src_start[kVisionMaxBatchGrids]{};
    uint32_t grid_dst_start[kVisionMaxBatchGrids]{};
    uint32_t grid_dst_end[kVisionMaxBatchGrids]{};
    uint32_t grid_h_m[kVisionMaxBatchGrids]{};
    uint32_t grid_w_m[kVisionMaxBatchGrids]{};
    VisionFastDivMod div_frame_out[kVisionMaxBatchGrids]{};
    VisionFastDivMod div_stride_w[kVisionMaxBatchGrids]{};
};

__device__ __forceinline__ float dev_ex2_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// 正数倒数（单次牛顿迭代即可达约 23 位精度，无设备端函数调用）。
__device__ __forceinline__ float dev_fast_rcp_pos(float d) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r * fmaf(-d, r, 2.0f);
}

// 高精度无调用近似 erf GELU：基于加权极小极大偶次多项式 + 硬件 tanh.approx.f32，
// 在全部 65,280 个有限 BF16 输入上与精确 erf GELU 的最大绝对误差为 1.93e-5（小于 BF16 最小步长百倍以上）。
__device__ __forceinline__ float dev_gelu_fast_accurate(float x) {
    constexpr float kC0 = 0.7978845608f;
    constexpr float kC1 = 0.0365412350f;
    constexpr float kC2 = -0.0002075844f;
    constexpr float kC3 = -0.0000118396f;
    const float x2 = fminf(x * x, 25.0f);
    const float poly = fmaf(x2, fmaf(x2, fmaf(x2, kC3, kC2), kC1), kC0);
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(x * poly));
    return 0.5f * x * (1.0f + th);
}

// 将两个 FP32 打包为一个 BF16x2（低 16 位为 a，高 16 位为 b），用于矩阵乘概率片段。
__device__ __forceinline__ uint32_t pack_bf16x2_u32(float a, float b) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

// 单指令硬件 BF16x2 就近偶数舍入加法。
__device__ __forceinline__ uint32_t add_bf16x2_u32(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t out;
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
#else
    const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
    const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
    return pack_bf16x2_u32(fa.x + fb.x, fa.y + fb.y);
#endif
}

__device__ __forceinline__ uint4 add_bf16x8_u4(uint4 a, uint4 b) {
    return make_uint4(
        add_bf16x2_u32(a.x, b.x),
        add_bf16x2_u32(a.y, b.y),
        add_bf16x2_u32(a.z, b.z),
        add_bf16x2_u32(a.w, b.w));
}

__device__ __forceinline__ uint4 ld_global_ca_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::evict_normal.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16_vis(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans_b16_vis(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void unpack_bf16x8_to_f32(
    uint4 raw,
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7) {
    const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    v0 = p0.x;
    v1 = p0.y;
    v2 = p1.x;
    v3 = p1.y;
    v4 = p2.x;
    v5 = p2.y;
    v6 = p3.x;
    v7 = p3.y;
}

__device__ __forceinline__ uint4 pack_f32x8_to_bf16(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
    return make_uint4(
        pack_bf16x2_u32(v0, v1),
        pack_bf16x2_u32(v2, v3),
        pack_bf16x2_u32(v4, v5),
        pack_bf16x2_u32(v6, v7));
}

__device__ __forceinline__ float row4_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float row4_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

// 5 个 warp（160 线程，前 144 线程各持 8 个 FP32）完成 1152 维带偏置 LayerNorm 写回。
__device__ __forceinline__ void finish_layernorm_1152_u4(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y_row,
    int tid,
    float eps) {
    constexpr int kWarps = 5;
    constexpr float kInvHidden = 1.0f / 1152.0f;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const bool active = (tid < 144);

    __shared__ float s_sum[kWarps];
    __shared__ float s_var[kWarps];

    const float local_sum =
        active ? (((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7))) : 0.0f;
    const float w_sum = ::q4::engine::warp_reduce_sum_f32(local_sum);
    if (lane == 0) {
        s_sum[warp_id] = w_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float t = (lane < kWarps) ? s_sum[lane] : 0.0f;
        t += __shfl_xor_sync(0xffffffffu, t, 4);
        t += __shfl_xor_sync(0xffffffffu, t, 2);
        t += __shfl_xor_sync(0xffffffffu, t, 1);
        if (lane == 0) {
            s_sum[0] = t * kInvHidden;
        }
    }
    __syncthreads();

    const float mean = s_sum[0];
    const float d0 = v0 - mean;
    const float d1 = v1 - mean;
    const float d2 = v2 - mean;
    const float d3 = v3 - mean;
    const float d4 = v4 - mean;
    const float d5 = v5 - mean;
    const float d6 = v6 - mean;
    const float d7 = v7 - mean;

    const float local_var =
        active ? (fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3))) +
                  fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7))))
               : 0.0f;
    const float w_var = ::q4::engine::warp_reduce_sum_f32(local_var);
    if (lane == 0) {
        s_var[warp_id] = w_var;
    }
    __syncthreads();

    if (warp_id == 0) {
        float t = (lane < kWarps) ? s_var[lane] : 0.0f;
        t += __shfl_xor_sync(0xffffffffu, t, 4);
        t += __shfl_xor_sync(0xffffffffu, t, 2);
        t += __shfl_xor_sync(0xffffffffu, t, 1);
        if (lane == 0) {
            s_var[0] = rsqrtf(t * kInvHidden + eps);
        }
    }
    __syncthreads();

    if (active) {
        const float inv_std = s_var[0];
        const int col = tid * 8;
        float w0, w1, w2, w3, w4, w5, w6, w7;
        float b0, b1, b2, b3, b4, b5, b6, b7;
        unpack_bf16x8_to_f32(ld_global_ca_u4(weight + col), w0, w1, w2, w3, w4, w5, w6, w7);
        unpack_bf16x8_to_f32(ld_global_ca_u4(bias + col), b0, b1, b2, b3, b4, b5, b6, b7);
        *reinterpret_cast<uint4*>(y_row + col) = pack_f32x8_to_bf16(
            fmaf(d0 * inv_std, w0, b0),
            fmaf(d1 * inv_std, w1, b1),
            fmaf(d2 * inv_std, w2, b2),
            fmaf(d3 * inv_std, w3, b3),
            fmaf(d4 * inv_std, w4, b4),
            fmaf(d5 * inv_std, w5, b5),
            fmaf(d6 * inv_std, w6, b6),
            fmaf(d7 * inv_std, w7, b7));
    }
}

// 128 位向量化 FP32 -> BF16 批量转换（num_elems 必为 768 的倍数即 8 的倍数）。
__global__ __launch_bounds__(256) void hy41_fp32_to_bf16_vec_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t num_vec8) {
    const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                      static_cast<size_t>(threadIdx.x);
         idx < num_vec8;
         idx += stride) {
        const float4 a = reinterpret_cast<const float4*>(src)[idx * 2u];
        const float4 b = reinterpret_cast<const float4*>(src)[idx * 2u + 1u];
        reinterpret_cast<uint4*>(dst)[idx] =
            pack_f32x8_to_bf16(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
    }
}

// 批量融合：patch_embedding 偏置 + 2D 双线性插值位置编码 + 第 0 层 LayerNorm1（128 位向量化）。
// 每线程块 160 线程（5 warp）处理 1 个 patch 行，单次启动可覆盖最多 16 张图像/视频。
__global__ __launch_bounds__(160, 6) void hy41_patch_embed_bias_pos_ln1_batched_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ patch_bias,
    const __nv_bfloat16* __restrict__ pos_embed,
    const __nv_bfloat16* __restrict__ ln1_weight,
    const __nv_bfloat16* __restrict__ ln1_bias,
    __nv_bfloat16* __restrict__ ln1_out,
    VisionPosBatchDesc desc,
    float eps) {
    constexpr int kHidden = static_cast<int>(Hy41Config::kVisionHiddenSize);
    constexpr int kGridEdge = static_cast<int>(Hy41Config::kVisionPosGridSize);

    const uint32_t local_patch = blockIdx.x;
    if (local_patch >= desc.total_patches) {
        return;
    }

    uint32_t g = 0u;
    if (desc.num_grids > 1u) {
        for (uint32_t i = 0u; i < desc.num_grids; ++i) {
            if (local_patch < desc.grid_patch_end[i]) {
                g = i;
                break;
            }
        }
    }

    const uint32_t in_grid = local_patch - desc.grid_patch_start[g];
    uint32_t ft = 0u;
    uint32_t patch_in_frame = 0u;
    desc.div_hw[g].divmod(in_grid, ft, patch_in_frame);
    (void)ft;

    uint32_t oy = 0u;
    uint32_t ox = 0u;
    desc.div_w[g].divmod(patch_in_frame, oy, ox);

    const uint32_t h = desc.grid_h[g];
    const uint32_t w = desc.grid_w[g];

    int y0 = 0;
    int y1 = 0;
    float wy = 0.0f;
    if (h == static_cast<uint32_t>(kGridEdge)) {
        y0 = static_cast<int>(oy);
        y1 = y0;
        wy = 0.0f;
    } else {
        double sy = desc.real_sh[g] * (static_cast<double>(oy) + 0.5) - 0.5;
        if (sy < 0.0) {
            sy = 0.0;
        }
        // sy 恒非负且严格小于 128，截断取整与 floor(sy) 逐位一致且不产生函数调用。
        int iy = static_cast<int>(sy);
        if (iy > kGridEdge - 1) {
            iy = kGridEdge - 1;
        }
        y0 = iy;
        y1 = (iy < kGridEdge - 1) ? (iy + 1) : iy;
        double wy_d = sy - static_cast<double>(iy);
        if (wy_d < 0.0) {
            wy_d = 0.0;
        } else if (wy_d > 1.0) {
            wy_d = 1.0;
        }
        wy = (y0 == y1) ? 0.0f : static_cast<float>(wy_d);
    }

    int x0 = 0;
    int x1 = 0;
    float wx = 0.0f;
    if (w == static_cast<uint32_t>(kGridEdge)) {
        x0 = static_cast<int>(ox);
        x1 = x0;
        wx = 0.0f;
    } else {
        double sx = desc.real_sw[g] * (static_cast<double>(ox) + 0.5) - 0.5;
        if (sx < 0.0) {
            sx = 0.0;
        }
        int ix = static_cast<int>(sx);
        if (ix > kGridEdge - 1) {
            ix = kGridEdge - 1;
        }
        x0 = ix;
        x1 = (ix < kGridEdge - 1) ? (ix + 1) : ix;
        double wx_d = sx - static_cast<double>(ix);
        if (wx_d < 0.0) {
            wx_d = 0.0;
        } else if (wx_d > 1.0) {
            wx_d = 1.0;
        }
        wx = (x0 == x1) ? 0.0f : static_cast<float>(wx_d);
    }

    const int tid = static_cast<int>(threadIdx.x);
    const size_t row = desc.batch_patch_base + static_cast<size_t>(local_patch);
    __nv_bfloat16* dst_row = hidden + row * kHidden;
    __nv_bfloat16* out_row = ln1_out + row * kHidden;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;

    if (tid < 144) {
        const int col = tid * 8;
        const float om_wy = 1.0f - wy;
        const float om_wx = 1.0f - wx;

        // 跳过索引 0 的 CLS，读取 1..16384 网格行（128 位对齐加载）。
        const __nv_bfloat16* p00 =
            pos_embed + static_cast<size_t>(1 + y0 * kGridEdge + x0) * kHidden + col;
        const __nv_bfloat16* p01 =
            pos_embed + static_cast<size_t>(1 + y0 * kGridEdge + x1) * kHidden + col;
        const __nv_bfloat16* p10 =
            pos_embed + static_cast<size_t>(1 + y1 * kGridEdge + x0) * kHidden + col;
        const __nv_bfloat16* p11 =
            pos_embed + static_cast<size_t>(1 + y1 * kGridEdge + x1) * kHidden + col;

        const uint4 embed_u4 = add_bf16x8_u4(
            ld_global_ca_u4(dst_row + col), ld_global_ca_u4(patch_bias + col));

        float a0, a1, a2, a3, a4, a5, a6, a7;
        float b0, b1, b2, b3, b4, b5, b6, b7;
        float c0, c1, c2, c3, c4, c5, c6, c7;
        float d0, d1, d2, d3, d4, d5, d6, d7;
        unpack_bf16x8_to_f32(ld_global_ca_u4(p00), a0, a1, a2, a3, a4, a5, a6, a7);
        unpack_bf16x8_to_f32(ld_global_ca_u4(p01), b0, b1, b2, b3, b4, b5, b6, b7);
        unpack_bf16x8_to_f32(ld_global_ca_u4(p10), c0, c1, c2, c3, c4, c5, c6, c7);
        unpack_bf16x8_to_f32(ld_global_ca_u4(p11), d0, d1, d2, d3, d4, d5, d6, d7);

        auto interp = [&](float f00, float f01, float f10, float f11) -> float {
            const float top = fmaf(wx, f01, om_wx * f00);
            const float bot = fmaf(wx, f11, om_wx * f10);
            return fmaf(wy, bot, om_wy * top);
        };

        const uint4 pos_u4 = pack_f32x8_to_bf16(
            interp(a0, b0, c0, d0), interp(a1, b1, c1, d1),
            interp(a2, b2, c2, d2), interp(a3, b3, c3, d3),
            interp(a4, b4, c4, d4), interp(a5, b5, c5, d5),
            interp(a6, b6, c6, d6), interp(a7, b7, c7, d7));

        const uint4 h_u4 = add_bf16x8_u4(embed_u4, pos_u4);
        *reinterpret_cast<uint4*>(dst_row + col) = h_u4;
        unpack_bf16x8_to_f32(h_u4, v0, v1, v2, v3, v4, v5, v6, v7);
    }

    finish_layernorm_1152_u4(v0, v1, v2, v3, v4, v5, v6, v7, ln1_weight, ln1_bias, out_row, tid, eps);
}

// 融合残差加、投影偏置与下一阶段带偏置 LayerNorm（160 线程 5 warp，全 128 位访存）：
//   residual = round_bf16(residual + round_bf16(delta + proj_bias))
//   y        = LayerNorm(residual, ln_weight, ln_bias, eps)
__global__ __launch_bounds__(160, 6) void hy41_residual_bias_layernorm_1152_bf16_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* delta,
    const __nv_bfloat16* __restrict__ proj_bias,
    const __nv_bfloat16* __restrict__ ln_weight,
    const __nv_bfloat16* __restrict__ ln_bias,
    __nv_bfloat16* y,
    size_t num_rows,
    float eps) {
    constexpr int kHidden = 1152;
    const size_t row = static_cast<size_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    __nv_bfloat16* res_row = residual + row * kHidden;
    __nv_bfloat16* y_row = y + row * kHidden;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;

    if (tid < 144) {
        const int col = tid * 8;
        const uint4 r_u4 = ld_global_ca_u4(res_row + col);
        const uint4 d_u4 = ld_global_ca_u4(delta + row * kHidden + col);
        const uint4 b_u4 = ld_global_ca_u4(proj_bias + col);
        const uint4 h_u4 = add_bf16x8_u4(r_u4, add_bf16x8_u4(d_u4, b_u4));
        *reinterpret_cast<uint4*>(res_row + col) = h_u4;
        unpack_bf16x8_to_f32(h_u4, v0, v1, v2, v3, v4, v5, v6, v7);
    }

    finish_layernorm_1152_u4(v0, v1, v2, v3, v4, v5, v6, v7, ln_weight, ln_bias, y_row, tid, eps);
}

// 融合第 26 层 mlp_fc2 偏置残差与 perceive 前置 RMSNorm（160 线程 5 warp，全 128 位访存）。
__global__ __launch_bounds__(160, 6) void hy41_residual_bias_rmsnorm_1152_bf16_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* delta,
    const __nv_bfloat16* __restrict__ proj_bias,
    const __nv_bfloat16* __restrict__ rms_weight,
    __nv_bfloat16* y,
    size_t num_rows,
    float eps) {
    constexpr int kHidden = 1152;
    constexpr int kWarps = 5;
    constexpr float kInvHidden = 1.0f / 1152.0f;

    const size_t row = static_cast<size_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const bool active = (tid < 144);
    __nv_bfloat16* res_row = residual + row * kHidden;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
    if (active) {
        const int col = tid * 8;
        const uint4 r_u4 = ld_global_ca_u4(res_row + col);
        const uint4 d_u4 = ld_global_ca_u4(delta + row * kHidden + col);
        const uint4 b_u4 = ld_global_ca_u4(proj_bias + col);
        const uint4 h_u4 = add_bf16x8_u4(r_u4, add_bf16x8_u4(d_u4, b_u4));
        *reinterpret_cast<uint4*>(res_row + col) = h_u4;
        unpack_bf16x8_to_f32(h_u4, v0, v1, v2, v3, v4, v5, v6, v7);
    }

    __shared__ float s_sq[kWarps];
    const float local_sq =
        active ? (fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))) +
                  fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7))))
               : 0.0f;
    const float w_sq = ::q4::engine::warp_reduce_sum_f32(local_sq);
    if (lane == 0) {
        s_sq[warp_id] = w_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float t = (lane < kWarps) ? s_sq[lane] : 0.0f;
        t += __shfl_xor_sync(0xffffffffu, t, 4);
        t += __shfl_xor_sync(0xffffffffu, t, 2);
        t += __shfl_xor_sync(0xffffffffu, t, 1);
        if (lane == 0) {
            s_sq[0] = rsqrtf(t * kInvHidden + eps);
        }
    }
    __syncthreads();

    if (active) {
        const float rrms = s_sq[0];
        const int col = tid * 8;
        float w0, w1, w2, w3, w4, w5, w6, w7;
        unpack_bf16x8_to_f32(ld_global_ca_u4(rms_weight + col), w0, w1, w2, w3, w4, w5, w6, w7);
        *reinterpret_cast<uint4*>(y + row * kHidden + col) = pack_f32x8_to_bf16(
            v0 * rrms * w0, v1 * rrms * w1, v2 * rrms * w2, v3 * rrms * w3,
            v4 * rrms * w4, v5 * rrms * w5, v6 * rrms * w6, v7 * rrms * w7);
    }
}

// SM120 矩阵核心双向自注意力（16 头，head_dim = 72，融合 Q/K/V 偏置，批量跨多图单次启动）。
// - 每线程块 4 个 warp（128 线程）负责 64 条 query（每 warp 16 条）与 64 条 KV 分块；
// - 共享内存按 88 BF16（176 字节 = 11 * 16 字节，与 8 互质）步长对齐：前 72 维为真实数据，
//   72..79 维补零凑满 5 个 mma.sync.m16n8k16 步长，80..87 维消除共享内存 bank 冲突（零冲突）；
// - Q*K^T 与 P*V 全部使用 BF16 输入、严格 FP32 累加的 mma.sync.m16n8k16 指令（TF32:0）；
// - 在线 softmax 全程 FP32，P*V 仅计算前 9 个 8 维输出块（9 * 8 = 72 维），零冗余计算。
__global__ __launch_bounds__(128, 4) void hy41_vision_attention_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ bq,
    const __nv_bfloat16* __restrict__ bk,
    const __nv_bfloat16* __restrict__ bv,
    __nv_bfloat16* __restrict__ out,
    size_t qkv_row_stride,
    VisionAttnBatchDesc desc) {
    constexpr int kHeadDim = 72;
    constexpr int kHeadDimStride = 88; // 80（5x16 补零对齐）+ 8 填充消除全部 bank 冲突
    constexpr int kHidden = 1152;
    constexpr int kBr = 64;            // 4 warps x 16 query
    constexpr int kBc = 64;            // 每次分块加载 64 个 KV token
    constexpr float kScaleLog2E = kVisionAttnScale * kLog2E;

    const uint32_t global_tile = blockIdx.x;
    const int head = static_cast<int>(blockIdx.y);
    if (global_tile >= desc.total_q_tiles) {
        return;
    }

    uint32_t g = 0u;
    if (desc.num_grids > 1u) {
        for (uint32_t i = 0u; i < desc.num_grids; ++i) {
            if (global_tile < desc.grid_tile_end[i]) {
                g = i;
                break;
            }
        }
    }

    const uint32_t local_tile = global_tile - desc.grid_tile_start[g];
    uint32_t frame = 0u;
    uint32_t q_tile = 0u;
    desc.div_tiles_per_frame[g].divmod(local_tile, frame, q_tile);

    const int seq_len = static_cast<int>(desc.grid_seq_len[g]);
    const int q_tile_start = static_cast<int>(q_tile) * kBr;
    const size_t frame_base =
        desc.batch_patch_base + static_cast<size_t>(desc.grid_patch_start[g]) +
        static_cast<size_t>(frame) * static_cast<size_t>(seq_len);
    const size_t head_off = static_cast<size_t>(head) * kHeadDim;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // 共享内存总计约 22.4 KiB：K[64][88] + V[64][88] + 3 组 72 维偏置（启动阶段复用 K 缓冲暂存 Q）。
    alignas(16) __shared__ __nv_bfloat16 k_smem[kBc][kHeadDimStride];
    alignas(16) __shared__ __nv_bfloat16 v_smem[kBc][kHeadDimStride];
    alignas(16) __shared__ uint4 s_bq[9];
    alignas(16) __shared__ uint4 s_bk[9];
    alignas(16) __shared__ uint4 s_bv[9];

    // 1. 加载当前注意力头的 Q/K/V 偏置（共 27 个 uint4，单步完成）。
    if (tid < 9) {
        s_bq[tid] = ld_global_ca_u4(bq + head_off + static_cast<size_t>(tid) * 8u);
    } else if (tid < 18) {
        const int idx = tid - 9;
        s_bk[idx] = ld_global_ca_u4(bk + head_off + static_cast<size_t>(idx) * 8u);
    } else if (tid < 27) {
        const int idx = tid - 18;
        s_bv[idx] = ld_global_ca_u4(bv + head_off + static_cast<size_t>(idx) * 8u);
    }
    __syncthreads();

    // 2. 协作加载 Q[64, 72] + 偏置到 k_smem，并对 72..79 维及越界行清零，随后载入各 warp 寄存器。
    const int load_c = tid & 7;
    const int load_r0 = tid >> 3; // 0..15
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    {
        const uint4 bq_c = s_bq[load_c];
        #pragma unroll
        for (int step = 0; step < kBr; step += 16) {
            const int r = step + load_r0;
            const int q_idx = q_tile_start + r;
            uint4 val = zero_u4;
            if (q_idx < seq_len) {
                const __nv_bfloat16* q_ptr =
                    q + (frame_base + static_cast<size_t>(q_idx)) * qkv_row_stride + head_off +
                    static_cast<size_t>(load_c) * 8u;
                val = add_bf16x8_u4(ld_global_ca_u4(q_ptr), bq_c);
            }
            *reinterpret_cast<uint4*>(&k_smem[r][load_c * 8]) = val;
        }
        if (tid < 64) {
            const int r = tid;
            const int q_idx = q_tile_start + r;
            uint4 val = zero_u4;
            if (q_idx < seq_len) {
                const __nv_bfloat16* q_ptr =
                    q + (frame_base + static_cast<size_t>(q_idx)) * qkv_row_stride + head_off + 64u;
                val = add_bf16x8_u4(ld_global_ca_u4(q_ptr), s_bq[8]);
            }
            *reinterpret_cast<uint4*>(&k_smem[r][64]) = val;
        } else {
            *reinterpret_cast<uint4*>(&k_smem[tid - 64][72]) = zero_u4;
        }
    }
    __syncthreads();

    uint4 q_frag[5];
    {
        const int qr = warp_id * 16 + (lane & 15);
        const int qc_hi = lane >> 4;
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            ::q4::engine::ldmatrix_x4_b16(
                q_frag[i].x, q_frag[i].y, q_frag[i].z, q_frag[i].w,
                &k_smem[qr][(2 * i + qc_hi) * 8]);
        }
    }
    __syncthreads();

    // 3. 在线分块注意力主循环（严格 FP32 累加）。
    float4 o_acc[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        o_acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float m_i[2] = {-INFINITY, -INFINITY};
    float l_i[2] = {0.0f, 0.0f};

    const __nv_bfloat16* k_frame_head = k + frame_base * qkv_row_stride + head_off;
    const __nv_bfloat16* v_frame_head = v + frame_base * qkv_row_stride + head_off;
    const size_t step16_stride = static_cast<size_t>(16) * qkv_row_stride;

    const int kr = (lane & 7) + ((lane >> 4) * 8);
    const int kc = (lane >> 3) & 1;
    const int vr = lane & 15;
    const int vc_hi = lane >> 4;

    for (int k_tile_start = 0; k_tile_start < seq_len; k_tile_start += kBc) {
        const int rem = seq_len - k_tile_start;
        const int tile_len = (rem < kBc) ? rem : kBc;

        // 协作加载 K[64, 72] + bk 与 V[64, 72] + bv（全 128 位访存，零 bank 冲突）。
        {
            const uint4 bk_c = s_bk[load_c];
            const uint4 bv_c = s_bv[load_c];
            const size_t base_row_off =
                static_cast<size_t>(k_tile_start + load_r0) * qkv_row_stride +
                static_cast<size_t>(load_c) * 8u;
            const __nv_bfloat16* kp = k_frame_head + base_row_off;
            const __nv_bfloat16* vp = v_frame_head + base_row_off;
            #pragma unroll
            for (int step = 0; step < kBc; step += 16) {
                const int r = step + load_r0;
                uint4 kv = zero_u4;
                uint4 vv = zero_u4;
                if (r < tile_len) {
                    kv = add_bf16x8_u4(ld_global_ca_u4(kp), bk_c);
                    vv = add_bf16x8_u4(ld_global_ca_u4(vp), bv_c);
                }
                *reinterpret_cast<uint4*>(&k_smem[r][load_c * 8]) = kv;
                *reinterpret_cast<uint4*>(&v_smem[r][load_c * 8]) = vv;
                kp += step16_stride;
                vp += step16_stride;
            }
        }
        if (tid < 64) {
            const int r = tid;
            uint4 kv = zero_u4;
            uint4 vv = zero_u4;
            if (r < tile_len) {
                const size_t row_off =
                    static_cast<size_t>(k_tile_start + r) * qkv_row_stride + 64u;
                kv = add_bf16x8_u4(ld_global_ca_u4(k_frame_head + row_off), s_bk[8]);
                vv = add_bf16x8_u4(ld_global_ca_u4(v_frame_head + row_off), s_bv[8]);
            }
            *reinterpret_cast<uint4*>(&k_smem[r][64]) = kv;
            *reinterpret_cast<uint4*>(&v_smem[r][64]) = vv;
        } else {
            *reinterpret_cast<uint4*>(&k_smem[tid - 64][72]) = zero_u4;
        }
        __syncthreads();

        // Q[16, 80] @ K[64, 80]^T -> s_acc[16, 64]（严格 FP32 累加）。
        float4 s_acc[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            s_acc[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 b;
                ::q4::engine::ldmatrix_x4_b16(
                    b.x, b.y, b.z, b.w, &k_smem[16 * j + kr][(2 * i + kc) * 8]);
                ::q4::engine::mma_m16n8k16_bf16_f32(
                    s_acc[2 * j].x, s_acc[2 * j].y, s_acc[2 * j].z, s_acc[2 * j].w,
                    q_frag[i].x, q_frag[i].y, q_frag[i].z, q_frag[i].w, b.x, b.y);
                ::q4::engine::mma_m16n8k16_bf16_f32(
                    s_acc[2 * j + 1].x, s_acc[2 * j + 1].y, s_acc[2 * j + 1].z, s_acc[2 * j + 1].w,
                    q_frag[i].x, q_frag[i].y, q_frag[i].z, q_frag[i].w, b.z, b.w);
            }
        }

        if (tile_len < kBc) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int col0 = 8 * t + 2 * (lane & 3);
                if (col0 >= tile_len) {
                    s_acc[t].x = -INFINITY;
                    s_acc[t].z = -INFINITY;
                }
                if (col0 + 1 >= tile_len) {
                    s_acc[t].y = -INFINITY;
                    s_acc[t].w = -INFINITY;
                }
            }
        }

        // 在线 FP32 softmax + 原地打包为 BF16 概率矩阵片段 prob[4]（零共享内存中转）。
        uint4 prob[4];
        float alpha_h[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float mx = -INFINITY;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float a = h ? s_acc[t].z : s_acc[t].x;
                const float b = h ? s_acc[t].w : s_acc[t].y;
                mx = fmaxf(mx, fmaxf(a, b));
            }
            mx = row4_max_f32(mx);
            const float m_tile = mx * kScaleLog2E;
            const float m_new = (k_tile_start == 0) ? m_tile : fmaxf(m_i[h], m_tile);
            const float alpha = (k_tile_start == 0) ? 0.0f : dev_ex2_ftz(m_i[h] - m_new);
            alpha_h[h] = alpha;

            float sum = 0.0f;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float a = h ? s_acc[t].z : s_acc[t].x;
                const float b = h ? s_acc[t].w : s_acc[t].y;
                const float px = dev_ex2_ftz(fmaf(a, kScaleLog2E, -m_new));
                const float py = dev_ex2_ftz(fmaf(b, kScaleLog2E, -m_new));
                sum += px + py;
                const uint32_t packed = pack_bf16x2_u32(px, py);
                uint4& p = prob[t >> 1];
                if (t & 1) {
                    if (h) p.w = packed; else p.z = packed;
                } else {
                    if (h) p.y = packed; else p.x = packed;
                }
            }
            m_i[h] = m_new;
            l_i[h] = fmaf(l_i[h], alpha, sum);
        }

        if (k_tile_start > 0) {
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                o_acc[i].x *= alpha_h[0];
                o_acc[i].y *= alpha_h[0];
                o_acc[i].z *= alpha_h[1];
                o_acc[i].w *= alpha_h[1];
            }
        }

        // O[16, 72] += P[16, 64] @ V[64, 72]（严格 FP32 累加，最后 8 维使用 x2.trans）。
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint4 b;
                ldmatrix_x4_trans_b16_vis(
                    b.x, b.y, b.z, b.w, &v_smem[16 * j + vr][(2 * i + vc_hi) * 8]);
                ::q4::engine::mma_m16n8k16_bf16_f32(
                    o_acc[2 * i].x, o_acc[2 * i].y, o_acc[2 * i].z, o_acc[2 * i].w,
                    prob[j].x, prob[j].y, prob[j].z, prob[j].w, b.x, b.y);
                ::q4::engine::mma_m16n8k16_bf16_f32(
                    o_acc[2 * i + 1].x, o_acc[2 * i + 1].y, o_acc[2 * i + 1].z, o_acc[2 * i + 1].w,
                    prob[j].x, prob[j].y, prob[j].z, prob[j].w, b.z, b.w);
            }
            uint32_t b0, b1;
            ldmatrix_x2_trans_b16_vis(b0, b1, &v_smem[16 * j + vr][64]);
            ::q4::engine::mma_m16n8k16_bf16_f32(
                o_acc[8].x, o_acc[8].y, o_acc[8].z, o_acc[8].w,
                prob[j].x, prob[j].y, prob[j].z, prob[j].w, b0, b1);
        }
        __syncthreads();
    }

    // 4. 归约分母并经 k_smem 合并写回全局内存（128 位对齐写）。
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float lsum = row4_sum_f32(l_i[h]);
        const float inv_l = (lsum > 0.0f) ? dev_fast_rcp_pos(lsum) : 0.0f;
        const int r = warp_id * 16 + (lane >> 2) + h * 8;
        const int c_off = 2 * (lane & 3);
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            const float x = (h ? o_acc[i].z : o_acc[i].x) * inv_l;
            const float y = (h ? o_acc[i].w : o_acc[i].y) * inv_l;
            *reinterpret_cast<uint32_t*>(&k_smem[r][8 * i + c_off]) = pack_bf16x2_u32(x, y);
        }
    }
    __syncwarp();

    // 每个 warp 将自己的 16 行（每行 9 个 uint4）合并写出到 out。
    const int warp_q_base = q_tile_start + warp_id * 16;
    const int st_c = lane & 7;
    const int st_r0 = lane >> 3; // 0..3
    #pragma unroll
    for (int step = 0; step < 16; step += 4) {
        const int lr = step + st_r0;
        const int q_idx = warp_q_base + lr;
        if (q_idx < seq_len) {
            __nv_bfloat16* out_row =
                out + (frame_base + static_cast<size_t>(q_idx)) * kHidden + head_off;
            *reinterpret_cast<uint4*>(out_row + st_c * 8) =
                *reinterpret_cast<const uint4*>(&k_smem[warp_id * 16 + lr][st_c * 8]);
        }
    }
    if (lane < 16) {
        const int q_idx = warp_q_base + lane;
        if (q_idx < seq_len) {
            __nv_bfloat16* out_row =
                out + (frame_base + static_cast<size_t>(q_idx)) * kHidden + head_off;
            *reinterpret_cast<uint4*>(out_row + 64) =
                *reinterpret_cast<const uint4*>(&k_smem[warp_id * 16 + lane][64]);
        }
    }
}

// 原地融合偏置与高精度快速 GELU（128 位向量化，适用于 MLP fc1 4304 维与 perceive proj0 4608 维）。
__global__ __launch_bounds__(256) void hy41_bias_gelu_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    size_t num_rows,
    int dim) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }
    const int dim_vec8 = dim >> 3;
    auto* row_u4 = reinterpret_cast<uint4*>(x + row * static_cast<size_t>(dim));
    const auto* bias_u4 = reinterpret_cast<const uint4*>(bias);
    for (int c8 = static_cast<int>(threadIdx.x); c8 < dim_vec8; c8 += 256) {
        const uint4 sum_u4 = add_bf16x8_u4(ld_global_ca_u4(row_u4 + c8), ld_global_ca_u4(bias_u4 + c8));
        float v0, v1, v2, v3, v4, v5, v6, v7;
        unpack_bf16x8_to_f32(sum_u4, v0, v1, v2, v3, v4, v5, v6, v7);
        row_u4[c8] = pack_f32x8_to_bf16(
            dev_gelu_fast_accurate(v0), dev_gelu_fast_accurate(v1),
            dev_gelu_fast_accurate(v2), dev_gelu_fast_accurate(v3),
            dev_gelu_fast_accurate(v4), dev_gelu_fast_accurate(v5),
            dev_gelu_fast_accurate(v6), dev_gelu_fast_accurate(v7));
    }
}

// 批量 2x2 空间合并重排（128 位向量化读/写）：按 (c, kh, kw) 顺序写入 [H_m * W_m, 4608]。
__global__ __launch_bounds__(160, 6) void hy41_spatial_merge_2x2_batched_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    VisionMergeBatchDesc desc) {
    constexpr int kHidden = static_cast<int>(Hy41Config::kVisionHiddenSize);       // 1152
    constexpr int kMidDim = static_cast<int>(Hy41Config::kVisionPerceiveMidDim);   // 4608

    const uint32_t local_m = blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    if (local_m >= desc.total_merged || tid >= 144) {
        return;
    }

    uint32_t g = 0u;
    if (desc.num_grids > 1u) {
        for (uint32_t i = 0u; i < desc.num_grids; ++i) {
            if (local_m < desc.grid_dst_end[i]) {
                g = i;
                break;
            }
        }
    }

    const uint32_t in_grid = local_m - desc.grid_dst_start[g];
    uint32_t ft = 0u;
    uint32_t m_in_frame = 0u;
    desc.div_hm_wm[g].divmod(in_grid, ft, m_in_frame);

    uint32_t oh = 0u;
    uint32_t ow = 0u;
    desc.div_w_m[g].divmod(m_in_frame, oh, ow);

    const uint32_t w = desc.grid_w[g];
    const size_t frame_src_base =
        desc.src_patch_base + static_cast<size_t>(desc.grid_src_start[g]) +
        static_cast<size_t>(ft) * static_cast<size_t>(desc.grid_hw[g]);
    const size_t r0 = static_cast<size_t>(2u * oh) * static_cast<size_t>(w) + static_cast<size_t>(2u * ow);
    const size_t r1 = r0 + static_cast<size_t>(w);

    const int col = tid * 8;
    const uint4 v00 = ld_global_ca_u4(src + (frame_src_base + r0) * kHidden + col);
    const uint4 v01 = ld_global_ca_u4(src + (frame_src_base + r0 + 1u) * kHidden + col);
    const uint4 v10 = ld_global_ca_u4(src + (frame_src_base + r1) * kHidden + col);
    const uint4 v11 = ld_global_ca_u4(src + (frame_src_base + r1 + 1u) * kHidden + col);

    // 在寄存器中将 4x8 BF16 转置为 8 组 (p00[k], p01[k], p10[k], p11[k])，按 4 个 128 位 uint4 写出。
    auto interleave_pair = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) -> uint4 {
        const uint32_t p0_01 = __byte_perm(a, b, 0x5410u); // (a.lo, b.lo)
        const uint32_t p0_23 = __byte_perm(c, d, 0x5410u); // (c.lo, d.lo)
        const uint32_t p1_01 = __byte_perm(a, b, 0x7632u); // (a.hi, b.hi)
        const uint32_t p1_23 = __byte_perm(c, d, 0x7632u); // (c.hi, d.hi)
        return make_uint4(p0_01, p0_23, p1_01, p1_23);
    };

    const size_t dst_row = desc.dst_merged_base + static_cast<size_t>(local_m);
    auto* dst_u4 = reinterpret_cast<uint4*>(dst + dst_row * kMidDim + col * 4);
    dst_u4[0] = interleave_pair(v00.x, v01.x, v10.x, v11.x);
    dst_u4[1] = interleave_pair(v00.y, v01.y, v10.y, v11.y);
    dst_u4[2] = interleave_pair(v00.z, v01.z, v10.z, v11.z);
    dst_u4[3] = interleave_pair(v00.w, v01.w, v10.w, v11.w);
}

// 批量融合 perceive proj2 偏置与每合并行末尾的 image_newline 拼接（192 线程，全 128 位访存）。
__global__ __launch_bounds__(192, 6) void hy41_perceive_bias_newline_batched_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ proj2_bias,
    const __nv_bfloat16* __restrict__ image_newline,
    __nv_bfloat16* __restrict__ dst,
    VisionNewlineBatchDesc desc) {
    constexpr int kOutDim = static_cast<int>(Hy41Config::kHiddenSize); // 3072 = 384 * uint4
    constexpr int kOutVec8 = kOutDim >> 3;                             // 384

    const uint32_t local_out = blockIdx.x;
    if (local_out >= desc.total_out_tokens) {
        return;
    }

    uint32_t g = 0u;
    if (desc.num_grids > 1u) {
        for (uint32_t i = 0u; i < desc.num_grids; ++i) {
            if (local_out < desc.grid_dst_end[i]) {
                g = i;
                break;
            }
        }
    }

    const uint32_t in_grid = local_out - desc.grid_dst_start[g];
    uint32_t ft = 0u;
    uint32_t out_in_frame = 0u;
    desc.div_frame_out[g].divmod(in_grid, ft, out_in_frame);

    uint32_t oh = 0u;
    uint32_t ow = 0u;
    desc.div_stride_w[g].divmod(out_in_frame, oh, ow);

    const uint32_t w_m = desc.grid_w_m[g];
    const uint32_t h_m = desc.grid_h_m[g];
    const size_t dst_row = desc.dst_token_base + static_cast<size_t>(local_out);
    auto* dst_u4 = reinterpret_cast<uint4*>(dst + dst_row * kOutDim);
    const int tid = static_cast<int>(threadIdx.x);

    if (ow == w_m) {
        const auto* nl_u4 = reinterpret_cast<const uint4*>(image_newline);
        dst_u4[tid] = ld_global_ca_u4(nl_u4 + tid);
        dst_u4[tid + 192] = ld_global_ca_u4(nl_u4 + tid + 192);
    } else {
        const size_t src_row =
            desc.src_merged_base + static_cast<size_t>(desc.grid_src_start[g]) +
            (static_cast<size_t>(ft) * static_cast<size_t>(h_m) + static_cast<size_t>(oh)) *
                static_cast<size_t>(w_m) +
            static_cast<size_t>(ow);
        const auto* src_u4 = reinterpret_cast<const uint4*>(src + src_row * kOutDim);
        const auto* bias_u4 = reinterpret_cast<const uint4*>(proj2_bias);
        static_assert(kOutVec8 == 384, "kOutDim must be 3072 (384 x uint4)");
        dst_u4[tid] = add_bf16x8_u4(ld_global_ca_u4(src_u4 + tid), ld_global_ca_u4(bias_u4 + tid));
        dst_u4[tid + 192] = add_bf16x8_u4(
            ld_global_ca_u4(src_u4 + tid + 192), ld_global_ca_u4(bias_u4 + tid + 192));
    }
}

void validate_device_weights(const Hy41VisionWeights& w) {
    if (!w.loaded) {
        throw std::invalid_argument("launch_hy41_vision_encode: vision weights are not loaded");
    }
    if (w.patch_embedding_weight == nullptr || w.patch_embedding_bias == nullptr ||
        w.position_embedding_weight == nullptr || w.perceive_norm_weight == nullptr ||
        w.perceive_proj0_weight == nullptr || w.perceive_proj0_bias == nullptr ||
        w.perceive_proj2_weight == nullptr || w.perceive_proj2_bias == nullptr ||
        w.perceive_image_newline == nullptr) {
        throw std::invalid_argument("launch_hy41_vision_encode: missing vision top-level weight pointer");
    }
    for (size_t l = 0; l < Hy41Config::kVisionNumLayers; ++l) {
        const Hy41VisionLayerWeights& lw = w.layers[l];
        if (lw.input_layernorm_weight == nullptr || lw.input_layernorm_bias == nullptr ||
            lw.q_proj_weight == nullptr || lw.q_proj_bias == nullptr ||
            lw.k_proj_weight == nullptr || lw.k_proj_bias == nullptr ||
            lw.v_proj_weight == nullptr || lw.v_proj_bias == nullptr ||
            lw.o_proj_weight == nullptr || lw.o_proj_bias == nullptr ||
            lw.post_attention_layernorm_weight == nullptr ||
            lw.post_attention_layernorm_bias == nullptr ||
            lw.mlp_fc1_weight == nullptr || lw.mlp_fc1_bias == nullptr ||
            lw.mlp_fc2_weight == nullptr || lw.mlp_fc2_bias == nullptr) {
            throw std::invalid_argument(
                "launch_hy41_vision_encode: missing weight pointer in vision layer " +
                std::to_string(l));
        }
    }
}

#endif // defined(__CUDACC__)

} // namespace

// ============================================================================
// 3D M-RoPE 位置 ID 计算（纯 CPU）
// ============================================================================

Hy41PositionIds3D compute_hy41_3d_position_ids(
    std::span<const int32_t> input_ids,
    std::span<const uint8_t> mm_token_type_ids,
    std::span<const Hy41GridThw> image_grids,
    std::span<const Hy41GridThw> video_grids,
    uint32_t spatial_merge_size) {
    Hy41PositionIds3D out{};
    if (spatial_merge_size == 0u) {
        throw std::invalid_argument("compute_hy41_3d_position_ids: spatial_merge_size must be > 0");
    }
    const size_t seq_len = input_ids.size();
    if (seq_len == 0u) {
        return out;
    }
    if (!mm_token_type_ids.empty() && mm_token_type_ids.size() != seq_len) {
        throw std::invalid_argument(
            "compute_hy41_3d_position_ids: mm_token_type_ids length mismatch");
    }

    auto token_modality = [&](size_t idx) noexcept -> uint8_t {
        if (!mm_token_type_ids.empty()) {
            return mm_token_type_ids[idx];
        }
        const int32_t tok = input_ids[idx];
        if (tok == Hy41Config::kImagePadTokenId) {
            return 1u;
        }
        if (tok == Hy41Config::kVideoPadTokenId) {
            return 2u;
        }
        return 0u;
    };

    out.pos_t.reserve(seq_len);
    out.pos_h.reserve(seq_len);
    out.pos_w.reserve(seq_len);

    size_t img_grid_idx = 0u;
    size_t vid_grid_idx = 0u;
    int32_t current_pos = 0;
    int32_t max_all_pos = std::numeric_limits<int32_t>::min();

    size_t seg_start = 0u;
    while (seg_start < seq_len) {
        const uint8_t mod = token_modality(seg_start);
        size_t seg_end = seg_start + 1u;
        while (seg_end < seq_len && token_modality(seg_end) == mod) {
            ++seg_end;
        }
        const size_t seg_len = seg_end - seg_start;

        if (mod == 0u) {
            for (size_t i = 0; i < seg_len; ++i) {
                const int32_t p = current_pos + static_cast<int32_t>(i);
                out.pos_t.push_back(p);
                out.pos_h.push_back(p);
                out.pos_w.push_back(p);
            }
            const int32_t seg_max = current_pos + static_cast<int32_t>(seg_len) - 1;
            if (seg_max > max_all_pos) {
                max_all_pos = seg_max;
            }
            current_pos += static_cast<int32_t>(seg_len);
        } else if (mod == 1u || mod == 2u) {
            const std::span<const Hy41GridThw>& grids = (mod == 1u) ? image_grids : video_grids;
            size_t& grid_cursor = (mod == 1u) ? img_grid_idx : vid_grid_idx;
            if (grid_cursor >= grids.size()) {
                throw std::invalid_argument(
                    "compute_hy41_3d_position_ids: not enough grids for multimodal segment");
            }
            const Hy41GridThw& g = grids[grid_cursor++];
            if (g.t == 0u || (g.h % spatial_merge_size) != 0u || (g.w % spatial_merge_size) != 0u) {
                throw std::invalid_argument(
                    "compute_hy41_3d_position_ids: grid dimensions not divisible by spatial_merge_size");
            }
            const uint32_t h_m = g.h / spatial_merge_size;
            const uint32_t w_m = g.w / spatial_merge_size;
            const size_t expected_tokens = hy41_grid_num_merged_tokens(g, spatial_merge_size);
            if (expected_tokens == 0u || expected_tokens != seg_len) {
                throw std::invalid_argument(
                    "compute_hy41_3d_position_ids: multimodal token count (" +
                    std::to_string(seg_len) + ") does not match grid expected count (" +
                    std::to_string(expected_tokens) + ")");
            }

            const uint32_t block = std::max(h_m, w_m + 1u);
            int32_t seg_max = std::numeric_limits<int32_t>::min();
            for (uint32_t ft = 0; ft < g.t; ++ft) {
                const int32_t base_t = static_cast<int32_t>(ft * block);
                for (uint32_t fh = 0; fh < h_m; ++fh) {
                    for (uint32_t fw = 0; fw < w_m + 1u; ++fw) {
                        const int32_t pt = current_pos + base_t;
                        const int32_t ph = current_pos + base_t + static_cast<int32_t>(fh);
                        const int32_t pw = current_pos + base_t + static_cast<int32_t>(fw);
                        out.pos_t.push_back(pt);
                        out.pos_h.push_back(ph);
                        out.pos_w.push_back(pw);
                        const int32_t local_max = std::max({pt, ph, pw});
                        if (local_max > seg_max) {
                            seg_max = local_max;
                        }
                    }
                }
            }
            if (seg_max > max_all_pos) {
                max_all_pos = seg_max;
            }
            current_pos = seg_max + 1;
        } else {
            throw std::invalid_argument(
                "compute_hy41_3d_position_ids: unsupported modality type " +
                std::to_string(static_cast<unsigned>(mod)));
        }

        seg_start = seg_end;
    }

    out.rope_delta = max_all_pos + 1 - static_cast<int32_t>(seq_len);
    return out;
}

Hy41PositionIds3D compute_hy41_decode_position_ids(
    int32_t cache_len,
    size_t num_new_tokens,
    int32_t rope_delta) {
    Hy41PositionIds3D out{};
    out.rope_delta = rope_delta;
    out.pos_t.resize(num_new_tokens);
    out.pos_h.resize(num_new_tokens);
    out.pos_w.resize(num_new_tokens);
    for (size_t i = 0; i < num_new_tokens; ++i) {
        const int32_t p = cache_len + static_cast<int32_t>(i) + rope_delta;
        out.pos_t[i] = p;
        out.pos_h[i] = p;
        out.pos_w[i] = p;
    }
    return out;
}

// ============================================================================
// 2D 双线性位置编码插值（纯 CPU）
// ============================================================================

void interpolate_hy41_pos_embed_cpu(
    std::span<const uint16_t> position_embedding_weight,
    uint32_t height,
    uint32_t width,
    std::span<uint16_t> out_pos_embed,
    size_t hidden_size,
    size_t pos_grid_size) {
    if (height == 0u || width == 0u || hidden_size == 0u || pos_grid_size == 0u) {
        throw std::invalid_argument("interpolate_hy41_pos_embed_cpu: invalid dimensions");
    }
    const size_t required_rows = pos_grid_size * pos_grid_size + 1u;
    if (position_embedding_weight.size() < required_rows * hidden_size) {
        throw std::invalid_argument("interpolate_hy41_pos_embed_cpu: weight span too small");
    }
    const size_t out_patches = static_cast<size_t>(height) * static_cast<size_t>(width);
    if (out_pos_embed.size() < out_patches * hidden_size) {
        throw std::invalid_argument("interpolate_hy41_pos_embed_cpu: output span too small");
    }

    std::vector<BilinearAxisSample> ys(height);
    std::vector<BilinearAxisSample> xs(width);
    for (uint32_t oy = 0; oy < height; ++oy) {
        ys[oy] = compute_bilinear_axis_cpu(oy, height, pos_grid_size);
    }
    for (uint32_t ox = 0; ox < width; ++ox) {
        xs[ox] = compute_bilinear_axis_cpu(ox, width, pos_grid_size);
    }

    for (uint32_t oy = 0; oy < height; ++oy) {
        const BilinearAxisSample& sy = ys[oy];
        const float om_wy = 1.0f - sy.weight;
        const size_t row_y0 = 1u + static_cast<size_t>(sy.idx0) * pos_grid_size;
        const size_t row_y1 = 1u + static_cast<size_t>(sy.idx1) * pos_grid_size;
        for (uint32_t ox = 0; ox < width; ++ox) {
            const BilinearAxisSample& sx = xs[ox];
            const float om_wx = 1.0f - sx.weight;
            const size_t p00 = (row_y0 + static_cast<size_t>(sx.idx0)) * hidden_size;
            const size_t p01 = (row_y0 + static_cast<size_t>(sx.idx1)) * hidden_size;
            const size_t p10 = (row_y1 + static_cast<size_t>(sx.idx0)) * hidden_size;
            const size_t p11 = (row_y1 + static_cast<size_t>(sx.idx1)) * hidden_size;
            const size_t dst = (static_cast<size_t>(oy) * static_cast<size_t>(width) +
                                static_cast<size_t>(ox)) *
                               hidden_size;
            for (size_t c = 0; c < hidden_size; ++c) {
                const float top =
                    om_wx * bf16_bits_to_f32(position_embedding_weight[p00 + c]) +
                    sx.weight * bf16_bits_to_f32(position_embedding_weight[p01 + c]);
                const float bot =
                    om_wx * bf16_bits_to_f32(position_embedding_weight[p10 + c]) +
                    sx.weight * bf16_bits_to_f32(position_embedding_weight[p11 + c]);
                out_pos_embed[dst + c] = f32_to_bf16_bits(om_wy * top + sy.weight * bot);
            }
        }
    }
}

// ============================================================================
// 纯 CPU SigLIP2 视觉编码参考实现
// ============================================================================

std::vector<uint16_t> vision_encode_cpu(
    const Hy41VisionHostWeights& w,
    std::span<const float> patch_pixels_fp32,
    std::span<const uint16_t> patch_pixels_bf16,
    std::span<const Hy41GridThw> grids,
    size_t num_layers) {
    if (grids.empty()) {
        return {};
    }
    const bool has_fp32 = !patch_pixels_fp32.empty();
    const bool has_bf16 = !patch_pixels_bf16.empty();
    if (has_fp32 == has_bf16) {
        throw std::invalid_argument(
            "vision_encode_cpu: provide exactly one of patch_pixels_fp32 or patch_pixels_bf16");
    }
    if (num_layers > w.layers.size()) {
        throw std::invalid_argument(
            "vision_encode_cpu: num_layers exceeds provided host weight layers");
    }
    if (w.patch_embedding_weight == nullptr || w.patch_embedding_bias == nullptr ||
        w.position_embedding_weight == nullptr || w.perceive_norm_weight == nullptr ||
        w.perceive_proj0_weight == nullptr || w.perceive_proj0_bias == nullptr ||
        w.perceive_proj2_weight == nullptr || w.perceive_proj2_bias == nullptr ||
        w.perceive_image_newline == nullptr) {
        throw std::invalid_argument("vision_encode_cpu: missing top-level vision weight pointer");
    }
    for (size_t l = 0; l < num_layers; ++l) {
        const Hy41VisionHostLayerWeights& lw = w.layers[l];
        if (lw.input_layernorm_weight == nullptr || lw.input_layernorm_bias == nullptr ||
            lw.q_proj_weight == nullptr || lw.q_proj_bias == nullptr ||
            lw.k_proj_weight == nullptr || lw.k_proj_bias == nullptr ||
            lw.v_proj_weight == nullptr || lw.v_proj_bias == nullptr ||
            lw.o_proj_weight == nullptr || lw.o_proj_bias == nullptr ||
            lw.post_attention_layernorm_weight == nullptr ||
            lw.post_attention_layernorm_bias == nullptr ||
            lw.mlp_fc1_weight == nullptr || lw.mlp_fc1_bias == nullptr ||
            lw.mlp_fc2_weight == nullptr || lw.mlp_fc2_bias == nullptr) {
            throw std::invalid_argument(
                "vision_encode_cpu: missing weight pointer in layer " + std::to_string(l));
        }
    }

    size_t total_patches = 0u;
    size_t total_merged_pre = 0u;
    size_t total_merged_out = 0u;
    validate_grids_and_totals(
        grids, total_patches, total_merged_pre, total_merged_out, /*check_cuda_grid_limits=*/false);

    const size_t expected_pixels = total_patches * kVisionPatchDim;
    std::vector<uint16_t> pixels_bf16;
    std::span<const uint16_t> pixels_view;
    if (has_fp32) {
        if (patch_pixels_fp32.size() < expected_pixels) {
            throw std::invalid_argument("vision_encode_cpu: patch_pixels_fp32 too small");
        }
        pixels_bf16.resize(expected_pixels);
        for (size_t i = 0; i < expected_pixels; ++i) {
            pixels_bf16[i] = f32_to_bf16_bits(patch_pixels_fp32[i]);
        }
        pixels_view = pixels_bf16;
    } else {
        if (patch_pixels_bf16.size() < expected_pixels) {
            throw std::invalid_argument("vision_encode_cpu: patch_pixels_bf16 too small");
        }
        pixels_view = patch_pixels_bf16.subspan(0, expected_pixels);
    }

    constexpr size_t kHidden = Hy41Config::kVisionHiddenSize;           // 1152
    constexpr size_t kInter = Hy41Config::kVisionIntermediateSize;      // 4304
    constexpr size_t kMid = Hy41Config::kVisionPerceiveMidDim;          // 4608
    constexpr size_t kOutDim = Hy41Config::kHiddenSize;                 // 3072
    constexpr float kEps = Hy41Config::kVisionLayerNormEps;             // 1e-5

    // 1. Patch embedding + 2D 双线性位置编码
    std::vector<uint16_t> hidden(total_patches * kHidden);
    linear_bf16_cpu(
        pixels_view,
        w.patch_embedding_weight,
        w.patch_embedding_bias,
        hidden,
        total_patches,
        kHidden,
        kVisionPatchDim);

    const std::span<const uint16_t> pos_table(
        w.position_embedding_weight, Hy41Config::kVisionPosEmbedRows * kHidden);
    std::vector<uint16_t> pos_buf;
    size_t patch_offset = 0u;
    for (const Hy41GridThw& g : grids) {
        const size_t hw = static_cast<size_t>(g.h) * static_cast<size_t>(g.w);
        pos_buf.resize(hw * kHidden);
        interpolate_hy41_pos_embed_cpu(pos_table, g.h, g.w, pos_buf);
        for (uint32_t ft = 0; ft < g.t; ++ft) {
            const size_t base = (patch_offset + static_cast<size_t>(ft) * hw) * kHidden;
            for (size_t i = 0; i < hw * kHidden; ++i) {
                const float v = bf16_bits_to_f32(hidden[base + i]) + bf16_bits_to_f32(pos_buf[i]);
                hidden[base + i] = f32_to_bf16_bits(v);
            }
        }
        patch_offset += static_cast<size_t>(g.t) * hw;
    }

    // 2. ViT 编码层（默认 27 层）
    std::vector<uint16_t> norm_buf(total_patches * kHidden);
    std::vector<uint16_t> q_buf(total_patches * kHidden);
    std::vector<uint16_t> k_buf(total_patches * kHidden);
    std::vector<uint16_t> v_buf(total_patches * kHidden);
    std::vector<uint16_t> attn_out(total_patches * kHidden);
    std::vector<uint16_t> proj_out(total_patches * kHidden);
    std::vector<uint16_t> mlp_mid(total_patches * kInter);

    for (size_t l = 0; l < num_layers; ++l) {
        const Hy41VisionHostLayerWeights& lw = w.layers[l];

        layernorm_bf16_cpu(
            hidden, lw.input_layernorm_weight, lw.input_layernorm_bias, norm_buf, total_patches, kHidden, kEps);

        linear_bf16_cpu(norm_buf, lw.q_proj_weight, lw.q_proj_bias, q_buf, total_patches, kHidden, kHidden);
        linear_bf16_cpu(norm_buf, lw.k_proj_weight, lw.k_proj_bias, k_buf, total_patches, kHidden, kHidden);
        linear_bf16_cpu(norm_buf, lw.v_proj_weight, lw.v_proj_bias, v_buf, total_patches, kHidden, kHidden);

        vision_attention_cpu(q_buf, k_buf, v_buf, attn_out, grids);

        linear_bf16_cpu(attn_out, lw.o_proj_weight, lw.o_proj_bias, proj_out, total_patches, kHidden, kHidden);
        for (size_t i = 0; i < total_patches * kHidden; ++i) {
            hidden[i] = f32_to_bf16_bits(
                bf16_bits_to_f32(hidden[i]) + bf16_bits_to_f32(proj_out[i]));
        }

        layernorm_bf16_cpu(
            hidden,
            lw.post_attention_layernorm_weight,
            lw.post_attention_layernorm_bias,
            norm_buf,
            total_patches,
            kHidden,
            kEps);

        linear_bf16_cpu(norm_buf, lw.mlp_fc1_weight, lw.mlp_fc1_bias, mlp_mid, total_patches, kInter, kHidden);
        for (size_t i = 0; i < total_patches * kInter; ++i) {
            mlp_mid[i] = f32_to_bf16_bits(gelu_exact_f32_cpu(bf16_bits_to_f32(mlp_mid[i])));
        }
        linear_bf16_cpu(mlp_mid, lw.mlp_fc2_weight, lw.mlp_fc2_bias, proj_out, total_patches, kHidden, kInter);
        for (size_t i = 0; i < total_patches * kHidden; ++i) {
            hidden[i] = f32_to_bf16_bits(
                bf16_bits_to_f32(hidden[i]) + bf16_bits_to_f32(proj_out[i]));
        }
    }

    // 3. Perceive：RMSNorm -> 2x2 空间重排 (c, kh, kw) -> proj0 + GELU -> proj2 -> 拼接 image_newline
    rmsnorm_bf16_cpu(hidden, w.perceive_norm_weight, norm_buf, total_patches, kHidden, kEps);

    std::vector<uint16_t> merged(total_merged_pre * kMid);
    size_t src_patch_off = 0u;
    size_t dst_merged_off = 0u;
    for (const Hy41GridThw& g : grids) {
        const size_t h_m = static_cast<size_t>(g.h / 2u);
        const size_t w_m = static_cast<size_t>(g.w / 2u);
        const size_t hw = static_cast<size_t>(g.h) * static_cast<size_t>(g.w);
        for (uint32_t ft = 0; ft < g.t; ++ft) {
            const size_t frame_src = src_patch_off + static_cast<size_t>(ft) * hw;
            const size_t frame_dst = dst_merged_off + static_cast<size_t>(ft) * h_m * w_m;
            for (size_t oh = 0; oh < h_m; ++oh) {
                for (size_t ow = 0; ow < w_m; ++ow) {
                    const size_t dst_base = (frame_dst + oh * w_m + ow) * kMid;
                    const size_t s00 = (frame_src + (2u * oh) * g.w + (2u * ow)) * kHidden;
                    const size_t s01 = (frame_src + (2u * oh) * g.w + (2u * ow + 1u)) * kHidden;
                    const size_t s10 = (frame_src + (2u * oh + 1u) * g.w + (2u * ow)) * kHidden;
                    const size_t s11 = (frame_src + (2u * oh + 1u) * g.w + (2u * ow + 1u)) * kHidden;
                    for (size_t c = 0; c < kHidden; ++c) {
                        merged[dst_base + c * 4u + 0u] = norm_buf[s00 + c];
                        merged[dst_base + c * 4u + 1u] = norm_buf[s01 + c];
                        merged[dst_base + c * 4u + 2u] = norm_buf[s10 + c];
                        merged[dst_base + c * 4u + 3u] = norm_buf[s11 + c];
                    }
                }
            }
        }
        src_patch_off += static_cast<size_t>(g.t) * hw;
        dst_merged_off += static_cast<size_t>(g.t) * h_m * w_m;
    }

    std::vector<uint16_t> proj0_out(total_merged_pre * kMid);
    linear_bf16_cpu(
        merged, w.perceive_proj0_weight, w.perceive_proj0_bias, proj0_out, total_merged_pre, kMid, kMid);
    for (size_t i = 0; i < total_merged_pre * kMid; ++i) {
        proj0_out[i] = f32_to_bf16_bits(gelu_exact_f32_cpu(bf16_bits_to_f32(proj0_out[i])));
    }

    std::vector<uint16_t> proj2_out(total_merged_pre * kOutDim);
    linear_bf16_cpu(
        proj0_out, w.perceive_proj2_weight, w.perceive_proj2_bias, proj2_out, total_merged_pre, kOutDim, kMid);

    std::vector<uint16_t> out_features(total_merged_out * kOutDim);
    size_t src_m_off = 0u;
    size_t dst_tok_off = 0u;
    for (const Hy41GridThw& g : grids) {
        const size_t h_m = static_cast<size_t>(g.h / 2u);
        const size_t w_m = static_cast<size_t>(g.w / 2u);
        for (uint32_t ft = 0; ft < g.t; ++ft) {
            for (size_t oh = 0; oh < h_m; ++oh) {
                for (size_t ow = 0; ow < w_m; ++ow) {
                    const size_t src_row = src_m_off + (static_cast<size_t>(ft) * h_m + oh) * w_m + ow;
                    const size_t dst_row =
                        dst_tok_off + (static_cast<size_t>(ft) * h_m + oh) * (w_m + 1u) + ow;
                    std::memcpy(
                        out_features.data() + dst_row * kOutDim,
                        proj2_out.data() + src_row * kOutDim,
                        kOutDim * sizeof(uint16_t));
                }
                const size_t nl_row =
                    dst_tok_off + (static_cast<size_t>(ft) * h_m + oh) * (w_m + 1u) + w_m;
                std::memcpy(
                    out_features.data() + nl_row * kOutDim,
                    w.perceive_image_newline,
                    kOutDim * sizeof(uint16_t));
            }
        }
        src_m_off += static_cast<size_t>(g.t) * h_m * w_m;
        dst_tok_off += static_cast<size_t>(g.t) * h_m * (w_m + 1u);
    }

    return out_features;
}

// ============================================================================
// GPU 工作区大小计算与 SigLIP2 CUDA 启动入口
// ============================================================================

size_t hy41_vision_workspace_bytes(size_t max_patches, size_t max_merged_tokens) noexcept {
    return plan_vision_workspace(max_patches, max_merged_tokens).total_bytes;
}

#if defined(__CUDACC__)

void launch_hy41_vision_encode(
    cublasHandle_t blas,
    const Hy41VisionWeights& w,
    const float* patch_pixels_fp32_or_null,
    const __nv_bfloat16* patch_pixels_bf16_or_null,
    std::span<const Hy41GridThw> grids,
    __nv_bfloat16* out_features,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (grids.empty()) {
        return;
    }
    if (blas == nullptr) {
        throw std::invalid_argument("launch_hy41_vision_encode: cublasHandle_t is null");
    }
    validate_device_weights(w);

    const bool has_fp32 = (patch_pixels_fp32_or_null != nullptr);
    const bool has_bf16 = (patch_pixels_bf16_or_null != nullptr);
    if (has_fp32 == has_bf16) {
        throw std::invalid_argument(
            "launch_hy41_vision_encode: provide exactly one of FP32 or BF16 patch_pixels");
    }
    if (out_features == nullptr || workspace == nullptr) {
        throw std::invalid_argument("launch_hy41_vision_encode: output or workspace pointer is null");
    }

    size_t total_patches = 0u;
    size_t total_merged_pre = 0u;
    size_t total_merged_out = 0u;
    validate_grids_and_totals(
        grids, total_patches, total_merged_pre, total_merged_out, /*check_cuda_grid_limits=*/true);

    const VisionWorkspaceLayout ws = plan_vision_workspace(total_patches, total_merged_pre);
    if (workspace_bytes < ws.total_bytes) {
        throw std::invalid_argument(
            "launch_hy41_vision_encode: workspace_bytes (" + std::to_string(workspace_bytes) +
            ") < required (" + std::to_string(ws.total_bytes) + ")");
    }

    Q4_CHECK(cublasSetStream(blas, stream));
    Q4_CHECK(cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));

    auto* base_ptr = static_cast<std::byte*>(workspace);
    auto* buf_a = reinterpret_cast<__nv_bfloat16*>(base_ptr + ws.buf_a_offset);
    auto* buf_b = reinterpret_cast<__nv_bfloat16*>(base_ptr + ws.buf_b_offset);
    auto* buf_c = reinterpret_cast<__nv_bfloat16*>(base_ptr + ws.buf_c_offset);
    auto* q_buf = buf_c;
    auto* k_buf = reinterpret_cast<__nv_bfloat16*>(base_ptr + ws.buf_c_offset + ws.qkv_slice_bytes);
    auto* v_buf =
        reinterpret_cast<__nv_bfloat16*>(base_ptr + ws.buf_c_offset + 2u * ws.qkv_slice_bytes);
    void* gemm_ws = base_ptr + ws.gemm_ws_offset;
    const size_t gemm_ws_bytes = ws.gemm_ws_bytes;

    const int n_patches_i = static_cast<int>(total_patches);
    const int n_merged_i = static_cast<int>(total_merged_pre);
    constexpr int kHidden = static_cast<int>(Hy41Config::kVisionHiddenSize);       // 1152
    constexpr int kInter = static_cast<int>(Hy41Config::kVisionIntermediateSize);  // 4304
    constexpr int kPatchDim = static_cast<int>(kVisionPatchDim);                   // 768
    constexpr int kMid = static_cast<int>(Hy41Config::kVisionPerceiveMidDim);      // 4608
    constexpr int kOutDim = static_cast<int>(Hy41Config::kHiddenSize);             // 3072
    constexpr float kEps = Hy41Config::kVisionLayerNormEps;                        // 1e-5

    // 1. Patch 像素转 BF16（如需要）+ Patch Embedding GEMM + 批量融合偏置/2D 位置编码/第 0 层 LayerNorm1
    const __nv_bfloat16* patch_in = patch_pixels_bf16_or_null;
    if (has_fp32) {
        const size_t num_vec8 = (total_patches * kVisionPatchDim) >> 3;
        constexpr unsigned int kThreads = 256u;
        const size_t raw_blocks = (num_vec8 + kThreads - 1u) / kThreads;
        const unsigned int blocks = static_cast<unsigned int>(std::min<size_t>(raw_blocks, 65535u));
        hy41_fp32_to_bf16_vec_kernel<<<blocks, kThreads, 0, stream>>>(
            patch_pixels_fp32_or_null, buf_c, num_vec8);
        Q4_CHECK_CUDA_LAUNCH();
        patch_in = buf_c;
    }

    gemm_bf16(
        blas,
        patch_in,
        w.patch_embedding_weight,
        buf_a,
        n_patches_i,
        kHidden,
        kPatchDim,
        gemm_ws,
        gemm_ws_bytes,
        stream);

    {
        size_t batch_patch_base = 0u;
        for (size_t gi = 0u; gi < grids.size(); gi += kVisionMaxBatchGrids) {
            const size_t count = std::min<size_t>(kVisionMaxBatchGrids, grids.size() - gi);
            VisionPosBatchDesc pos_desc{};
            pos_desc.num_grids = static_cast<uint32_t>(count);
            pos_desc.batch_patch_base = batch_patch_base;
            uint32_t cum_patches = 0u;
            for (size_t k = 0u; k < count; ++k) {
                const Hy41GridThw& g = grids[gi + k];
                const uint32_t hw = g.h * g.w;
                const uint32_t patches = g.t * hw;
                pos_desc.grid_patch_start[k] = cum_patches;
                cum_patches += patches;
                pos_desc.grid_patch_end[k] = cum_patches;
                pos_desc.grid_h[k] = g.h;
                pos_desc.grid_w[k] = g.w;
                pos_desc.div_hw[k] = VisionFastDivMod::create(hw);
                pos_desc.div_w[k] = VisionFastDivMod::create(g.w);
                pos_desc.real_sh[k] =
                    static_cast<double>(Hy41Config::kVisionPosGridSize) /
                    (static_cast<double>(g.h) + 0.1);
                pos_desc.real_sw[k] =
                    static_cast<double>(Hy41Config::kVisionPosGridSize) /
                    (static_cast<double>(g.w) + 0.1);
            }
            pos_desc.total_patches = cum_patches;
            hy41_patch_embed_bias_pos_ln1_batched_kernel<<<cum_patches, 160u, 0, stream>>>(
                buf_a,
                w.patch_embedding_bias,
                w.position_embedding_weight,
                w.layers[0].input_layernorm_weight,
                w.layers[0].input_layernorm_bias,
                buf_b,
                pos_desc,
                kEps);
            Q4_CHECK_CUDA_LAUNCH();
            batch_patch_base += static_cast<size_t>(cum_patches);
        }
    }

    // 预构建注意力批描述符（最多 16 个网格合并为 1 次启动，27 层直接复用）。
    VisionAttnBatchDesc single_attn_desc{};
    std::vector<VisionAttnBatchDesc> multi_attn_descs;
    const VisionAttnBatchDesc* attn_descs_ptr = &single_attn_desc;
    size_t num_attn_batches = 0u;
    {
        size_t batch_patch_base = 0u;
        const bool use_stack = (grids.size() <= kVisionMaxBatchGrids);
        if (!use_stack) {
            multi_attn_descs.reserve((grids.size() + kVisionMaxBatchGrids - 1u) / kVisionMaxBatchGrids);
        }
        for (size_t gi = 0u; gi < grids.size(); gi += kVisionMaxBatchGrids) {
            const size_t count = std::min<size_t>(kVisionMaxBatchGrids, grids.size() - gi);
            VisionAttnBatchDesc ad{};
            ad.num_grids = static_cast<uint32_t>(count);
            ad.batch_patch_base = batch_patch_base;
            uint32_t cum_patches = 0u;
            uint32_t cum_tiles = 0u;
            for (size_t k = 0u; k < count; ++k) {
                const Hy41GridThw& g = grids[gi + k];
                const uint32_t seq_len = g.h * g.w;
                const uint32_t q_tiles_per_frame = (seq_len + 63u) >> 6;
                ad.grid_patch_start[k] = cum_patches;
                ad.grid_seq_len[k] = seq_len;
                ad.grid_tile_start[k] = cum_tiles;
                cum_tiles += g.t * q_tiles_per_frame;
                ad.grid_tile_end[k] = cum_tiles;
                ad.div_tiles_per_frame[k] = VisionFastDivMod::create(q_tiles_per_frame);
                cum_patches += g.t * seq_len;
            }
            ad.total_q_tiles = cum_tiles;
            batch_patch_base += static_cast<size_t>(cum_patches);
            if (use_stack) {
                single_attn_desc = ad;
                num_attn_batches = 1u;
            } else {
                multi_attn_descs.push_back(ad);
            }
        }
        if (!use_stack) {
            attn_descs_ptr = multi_attn_descs.data();
            num_attn_batches = multi_attn_descs.size();
        }
    }

    // 2. 27 层 SigLIP2 ViT 编码器（第 l 层开始时 buf_b 已就绪为 input_layernorm 输出）
    const unsigned int patch_blocks = static_cast<unsigned int>(total_patches);
    constexpr uintptr_t kProjBytes =
        static_cast<uintptr_t>(kHidden) * static_cast<uintptr_t>(kHidden) * sizeof(__nv_bfloat16);
    for (size_t l = 0; l < Hy41Config::kVisionNumLayers; ++l) {
        const Hy41VisionLayerWeights& lw = w.layers[l];

        // Q/K/V 线性投影（若权重连续打包则合并为单次 3456x1152 GEMM，否则分三次投影；偏置已融合进注意力核）。
        const auto q_addr = reinterpret_cast<uintptr_t>(lw.q_proj_weight);
        const auto k_addr = reinterpret_cast<uintptr_t>(lw.k_proj_weight);
        const auto v_addr = reinterpret_cast<uintptr_t>(lw.v_proj_weight);
        const bool qkv_contiguous = (k_addr == q_addr + kProjBytes) && (v_addr == k_addr + kProjBytes);

        const __nv_bfloat16* attn_q = q_buf;
        const __nv_bfloat16* attn_k = k_buf;
        const __nv_bfloat16* attn_v = v_buf;
        size_t qkv_row_stride = static_cast<size_t>(kHidden);
        if (qkv_contiguous) {
            gemm_bf16(
                blas, buf_b, lw.q_proj_weight, buf_c, n_patches_i, 3 * kHidden, kHidden,
                gemm_ws, gemm_ws_bytes, stream);
            attn_q = buf_c;
            attn_k = buf_c + kHidden;
            attn_v = buf_c + 2 * kHidden;
            qkv_row_stride = static_cast<size_t>(3 * kHidden);
        } else {
            gemm_bf16(
                blas, buf_b, lw.q_proj_weight, q_buf, n_patches_i, kHidden, kHidden,
                gemm_ws, gemm_ws_bytes, stream);
            gemm_bf16(
                blas, buf_b, lw.k_proj_weight, k_buf, n_patches_i, kHidden, kHidden,
                gemm_ws, gemm_ws_bytes, stream);
            gemm_bf16(
                blas, buf_b, lw.v_proj_weight, v_buf, n_patches_i, kHidden, kHidden,
                gemm_ws, gemm_ws_bytes, stream);
        }

        // 批量 SM120 矩阵核心双向自注意力（融合 Q/K/V 偏置，输出复用 buf_b）。
        for (size_t bi = 0u; bi < num_attn_batches; ++bi) {
            const VisionAttnBatchDesc& ad = attn_descs_ptr[bi];
            const dim3 grid_dim(ad.total_q_tiles, static_cast<unsigned int>(Hy41Config::kVisionNumHeads));
            hy41_vision_attention_bf16_kernel<<<grid_dim, 128u, 0, stream>>>(
                attn_q, attn_k, attn_v,
                lw.q_proj_bias, lw.k_proj_bias, lw.v_proj_bias,
                buf_b, qkv_row_stride, ad);
            Q4_CHECK_CUDA_LAUNCH();
        }

        // O 投影（输出复用 q_buf）+ 融合残差/偏置/LayerNorm2
        gemm_bf16(
            blas, buf_b, lw.o_proj_weight, q_buf, n_patches_i, kHidden, kHidden,
            gemm_ws, gemm_ws_bytes, stream);

        hy41_residual_bias_layernorm_1152_bf16_kernel<<<patch_blocks, 160u, 0, stream>>>(
            buf_a,
            q_buf,
            lw.o_proj_bias,
            lw.post_attention_layernorm_weight,
            lw.post_attention_layernorm_bias,
            buf_b,
            total_patches,
            kEps);
        Q4_CHECK_CUDA_LAUNCH();

        // MLP：fc1 (1152 -> 4304) -> 向量化偏置 + 高精度快速 GELU -> fc2 (4304 -> 1152)
        gemm_bf16(
            blas, buf_b, lw.mlp_fc1_weight, buf_c, n_patches_i, kInter, kHidden,
            gemm_ws, gemm_ws_bytes, stream);

        hy41_bias_gelu_inplace_bf16_kernel<<<patch_blocks, 256u, 0, stream>>>(
            buf_c, lw.mlp_fc1_bias, total_patches, kInter);
        Q4_CHECK_CUDA_LAUNCH();

        gemm_bf16(
            blas, buf_c, lw.mlp_fc2_weight, buf_b, n_patches_i, kHidden, kInter,
            gemm_ws, gemm_ws_bytes, stream);

        // 融合 fc2 偏置残差与下一层 LayerNorm1（末层则融合 perceive 前置 RMSNorm）。
        if (l + 1u < Hy41Config::kVisionNumLayers) {
            const Hy41VisionLayerWeights& next_lw = w.layers[l + 1u];
            hy41_residual_bias_layernorm_1152_bf16_kernel<<<patch_blocks, 160u, 0, stream>>>(
                buf_a,
                buf_b,
                lw.mlp_fc2_bias,
                next_lw.input_layernorm_weight,
                next_lw.input_layernorm_bias,
                buf_b,
                total_patches,
                kEps);
            Q4_CHECK_CUDA_LAUNCH();
        } else {
            hy41_residual_bias_rmsnorm_1152_bf16_kernel<<<patch_blocks, 160u, 0, stream>>>(
                buf_a,
                buf_b,
                lw.mlp_fc2_bias,
                w.perceive_norm_weight,
                buf_b,
                total_patches,
                kEps);
            Q4_CHECK_CUDA_LAUNCH();
        }
    }

    // 3. Perceive：批量 2x2 空间重排 -> proj0 + GELU -> proj2 -> 批量偏置与行尾 image_newline 拼接
    {
        size_t src_patch_base = 0u;
        size_t dst_merged_base = 0u;
        for (size_t gi = 0u; gi < grids.size(); gi += kVisionMaxBatchGrids) {
            const size_t count = std::min<size_t>(kVisionMaxBatchGrids, grids.size() - gi);
            VisionMergeBatchDesc md{};
            md.num_grids = static_cast<uint32_t>(count);
            md.src_patch_base = src_patch_base;
            md.dst_merged_base = dst_merged_base;
            uint32_t cum_src = 0u;
            uint32_t cum_dst = 0u;
            for (size_t k = 0u; k < count; ++k) {
                const Hy41GridThw& g = grids[gi + k];
                const uint32_t hw = g.h * g.w;
                const uint32_t h_m = g.h >> 1;
                const uint32_t w_m = g.w >> 1;
                const uint32_t hm_wm = h_m * w_m;
                md.grid_src_start[k] = cum_src;
                md.grid_dst_start[k] = cum_dst;
                cum_src += g.t * hw;
                cum_dst += g.t * hm_wm;
                md.grid_dst_end[k] = cum_dst;
                md.grid_w[k] = g.w;
                md.grid_hw[k] = hw;
                md.grid_w_m[k] = w_m;
                md.div_hm_wm[k] = VisionFastDivMod::create(hm_wm);
                md.div_w_m[k] = VisionFastDivMod::create(w_m);
            }
            md.total_merged = cum_dst;
            hy41_spatial_merge_2x2_batched_bf16_kernel<<<cum_dst, 160u, 0, stream>>>(buf_b, buf_c, md);
            Q4_CHECK_CUDA_LAUNCH();
            src_patch_base += static_cast<size_t>(cum_src);
            dst_merged_base += static_cast<size_t>(cum_dst);
        }
    }

    gemm_bf16(
        blas, buf_c, w.perceive_proj0_weight, buf_a, n_merged_i, kMid, kMid,
        gemm_ws, gemm_ws_bytes, stream);

    const unsigned int merged_blocks = static_cast<unsigned int>(total_merged_pre);
    hy41_bias_gelu_inplace_bf16_kernel<<<merged_blocks, 256u, 0, stream>>>(
        buf_a, w.perceive_proj0_bias, total_merged_pre, kMid);
    Q4_CHECK_CUDA_LAUNCH();

    gemm_bf16(
        blas, buf_a, w.perceive_proj2_weight, buf_c, n_merged_i, kOutDim, kMid,
        gemm_ws, gemm_ws_bytes, stream);

    {
        size_t src_merged_base = 0u;
        size_t dst_token_base = 0u;
        for (size_t gi = 0u; gi < grids.size(); gi += kVisionMaxBatchGrids) {
            const size_t count = std::min<size_t>(kVisionMaxBatchGrids, grids.size() - gi);
            VisionNewlineBatchDesc nd{};
            nd.num_grids = static_cast<uint32_t>(count);
            nd.src_merged_base = src_merged_base;
            nd.dst_token_base = dst_token_base;
            uint32_t cum_src = 0u;
            uint32_t cum_dst = 0u;
            for (size_t k = 0u; k < count; ++k) {
                const Hy41GridThw& g = grids[gi + k];
                const uint32_t h_m = g.h >> 1;
                const uint32_t w_m = g.w >> 1;
                const uint32_t stride_w = w_m + 1u;
                const uint32_t frame_out = h_m * stride_w;
                nd.grid_src_start[k] = cum_src;
                nd.grid_dst_start[k] = cum_dst;
                cum_src += g.t * h_m * w_m;
                cum_dst += g.t * frame_out;
                nd.grid_dst_end[k] = cum_dst;
                nd.grid_h_m[k] = h_m;
                nd.grid_w_m[k] = w_m;
                nd.div_frame_out[k] = VisionFastDivMod::create(frame_out);
                nd.div_stride_w[k] = VisionFastDivMod::create(stride_w);
            }
            nd.total_out_tokens = cum_dst;
            hy41_perceive_bias_newline_batched_bf16_kernel<<<cum_dst, 192u, 0, stream>>>(
                buf_c,
                w.perceive_proj2_bias,
                w.perceive_image_newline,
                out_features,
                nd);
            Q4_CHECK_CUDA_LAUNCH();
            src_merged_base += static_cast<size_t>(cum_src);
            dst_token_base += static_cast<size_t>(cum_dst);
        }
    }
}

#endif // defined(__CUDACC__)

} // namespace q4::engine::hy41
