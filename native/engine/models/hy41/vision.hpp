#pragma once

#include "engine/models/hy41/config.hpp"
#include "engine/models/hy41/weights.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine::hy41 {

// SigLIP2 视觉编码器输入 patch 维度：3 通道 x 16 x 16 = 768。
inline constexpr size_t kVisionNumChannels = 3;
inline constexpr size_t kVisionPatchDim =
    kVisionNumChannels * Hy41Config::kVisionPatchSize * Hy41Config::kVisionPatchSize; // 768
inline constexpr size_t kVisionWorkspaceAlign = 256;
// cuBLASLt BF16 严格 FP32 累加矩阵乘法工作区大小（32 MiB）。
inline constexpr size_t kVisionGemmWorkspaceBytes = size_t{32} << 20;

// ============================================================================
// 网格尺寸与 3D M-RoPE 位置 ID（纯 CPU）
// ============================================================================

// 单张图像或单段视频在视觉 patch 网格上的三维尺寸 (t, h, w)。
struct Hy41GridThw {
    uint32_t t = 1;
    uint32_t h = 0;
    uint32_t w = 0;
};

// 3D M-RoPE 位置编码索引（时间 t、高度 h、宽度 w）及增量解码偏移量 rope_delta。
struct Hy41PositionIds3D {
    std::vector<int32_t> pos_t;
    std::vector<int32_t> pos_h;
    std::vector<int32_t> pos_w;
    int32_t rope_delta = 0;
};

// 单张图像/视频的原始 patch 数量：t * h * w。
[[nodiscard]] inline size_t hy41_grid_num_patches(const Hy41GridThw& grid) noexcept {
    return static_cast<size_t>(grid.t) * static_cast<size_t>(grid.h) * static_cast<size_t>(grid.w);
}

// 单张图像/视频 2x2 空间合并后（不含行尾换行 token）的 token 数量：t * (h/m) * (w/m)。
[[nodiscard]] inline size_t hy41_grid_num_merged_pre_newline(
    const Hy41GridThw& grid,
    uint32_t spatial_merge_size = static_cast<uint32_t>(Hy41Config::kVisionSpatialMergeSize)) noexcept {
    if (spatial_merge_size == 0) {
        return 0;
    }
    const size_t h_m = static_cast<size_t>(grid.h / spatial_merge_size);
    const size_t w_m = static_cast<size_t>(grid.w / spatial_merge_size);
    return static_cast<size_t>(grid.t) * h_m * w_m;
}

// 单张图像/视频经 perceive 输出（每合并行末尾附带 1 个 image_newline）后的总 token 数量：
// t * (h/m) * (w/m + 1)。
[[nodiscard]] inline size_t hy41_grid_num_merged_tokens(
    const Hy41GridThw& grid,
    uint32_t spatial_merge_size = static_cast<uint32_t>(Hy41Config::kVisionSpatialMergeSize)) noexcept {
    if (spatial_merge_size == 0) {
        return 0;
    }
    const size_t h_m = static_cast<size_t>(grid.h / spatial_merge_size);
    const size_t w_m = static_cast<size_t>(grid.w / spatial_merge_size);
    if (h_m == 0) {
        return 0;
    }
    return static_cast<size_t>(grid.t) * h_m * (w_m + 1u);
}

// 计算图文/视频混合序列的 3D M-RoPE 位置 ID 与 rope_delta。
// - 若 mm_token_type_ids 为空，自动按 input_ids 推断模态：
//   kImagePadTokenId -> 1，kVideoPadTokenId -> 2，其余 -> 0（文本）。
// - 文本段使用连续 1D 递增位置；图像/视频段按帧分块 block = max(H_m, W_m + 1)，
//   每行包含 W_m 个合并块与 1 个行尾换行位，段结束后从段内最大位置 + 1 继续递增。
[[nodiscard]] Hy41PositionIds3D compute_hy41_3d_position_ids(
    std::span<const int32_t> input_ids,
    std::span<const uint8_t> mm_token_type_ids = {},
    std::span<const Hy41GridThw> image_grids = {},
    std::span<const Hy41GridThw> video_grids = {},
    uint32_t spatial_merge_size = static_cast<uint32_t>(Hy41Config::kVisionSpatialMergeSize));

// 计算增量解码阶段的 3D 位置 ID（三个轴均为 cache_len + i + rope_delta）。
[[nodiscard]] Hy41PositionIds3D compute_hy41_decode_position_ids(
    int32_t cache_len,
    size_t num_new_tokens,
    int32_t rope_delta);

// ============================================================================
// 2D 双线性位置编码插值与纯 CPU 视觉编码参考实现
// ============================================================================

// 将 [16385, 1152]（跳过索引 0 的 CLS，取索引 1..16384 的 128x128 网格）双线性插值到 [height * width, 1152]。
// 严格对齐 PyTorch F.interpolate(..., scale_factor=((H+0.1)/128, (W+0.1)/128), mode='bilinear', align_corners=False)。
void interpolate_hy41_pos_embed_cpu(
    std::span<const uint16_t> position_embedding_weight,
    uint32_t height,
    uint32_t width,
    std::span<uint16_t> out_pos_embed,
    size_t hidden_size = Hy41Config::kVisionHiddenSize,
    size_t pos_grid_size = Hy41Config::kVisionPosGridSize);

// 主机端 BF16（uint16_t 原始位表示）单层 SigLIP2 ViT 权重视图，供纯 CPU 参考与单元测试使用。
struct Hy41VisionHostLayerWeights {
    const uint16_t* input_layernorm_weight = nullptr;          // BF16 [1152]
    const uint16_t* input_layernorm_bias = nullptr;            // BF16 [1152]
    const uint16_t* q_proj_weight = nullptr;                   // BF16 [1152, 1152]
    const uint16_t* q_proj_bias = nullptr;                     // BF16 [1152]
    const uint16_t* k_proj_weight = nullptr;                   // BF16 [1152, 1152]
    const uint16_t* k_proj_bias = nullptr;                     // BF16 [1152]
    const uint16_t* v_proj_weight = nullptr;                   // BF16 [1152, 1152]
    const uint16_t* v_proj_bias = nullptr;                     // BF16 [1152]
    const uint16_t* o_proj_weight = nullptr;                   // BF16 [1152, 1152]
    const uint16_t* o_proj_bias = nullptr;                     // BF16 [1152]
    const uint16_t* post_attention_layernorm_weight = nullptr; // BF16 [1152]
    const uint16_t* post_attention_layernorm_bias = nullptr;   // BF16 [1152]
    const uint16_t* mlp_fc1_weight = nullptr;                  // BF16 [4304, 1152]
    const uint16_t* mlp_fc1_bias = nullptr;                    // BF16 [4304]
    const uint16_t* mlp_fc2_weight = nullptr;                  // BF16 [1152, 4304]
    const uint16_t* mlp_fc2_bias = nullptr;                    // BF16 [1152]
};

// 主机端 BF16 完整 SigLIP2 + 2x2 perceive 权重视图。
struct Hy41VisionHostWeights {
    const uint16_t* patch_embedding_weight = nullptr;    // BF16 [1152, 768]
    const uint16_t* patch_embedding_bias = nullptr;      // BF16 [1152]
    const uint16_t* position_embedding_weight = nullptr; // BF16 [16385, 1152]

    std::vector<Hy41VisionHostLayerWeights> layers{};    // 默认 27 层，单测可传 1..2 层

    const uint16_t* perceive_norm_weight = nullptr;      // BF16 [1152]
    const uint16_t* perceive_proj0_weight = nullptr;     // BF16 [4608, 4608]
    const uint16_t* perceive_proj0_bias = nullptr;       // BF16 [4608]
    const uint16_t* perceive_proj2_weight = nullptr;     // BF16 [3072, 4608]
    const uint16_t* perceive_proj2_bias = nullptr;       // BF16 [3072]
    const uint16_t* perceive_image_newline = nullptr;    // BF16 [3072]
};

// 纯 CPU 参考前向：支持传入 FP32 或 BF16 的 patch 像素（二者择一非空），
// 支持自定义执行层数 num_layers（默认 27，单测可传 0/1/2 快速核对）。
// 返回扁平化的 BF16 视觉特征，形状为 [sum_g (t * (h/2) * (w/2 + 1)), 3072]。
[[nodiscard]] std::vector<uint16_t> vision_encode_cpu(
    const Hy41VisionHostWeights& w,
    std::span<const float> patch_pixels_fp32,
    std::span<const uint16_t> patch_pixels_bf16,
    std::span<const Hy41GridThw> grids,
    size_t num_layers = Hy41Config::kVisionNumLayers);

// ============================================================================
// GPU 工作区规划与 SigLIP2 视觉编码入口
// ============================================================================

// 返回单张或多张图执行 SigLIP2 视觉编码所需的临时显存工作区字节数（256 字节对齐）。
[[nodiscard]] size_t hy41_vision_workspace_bytes(
    size_t max_patches,
    size_t max_merged_tokens) noexcept;

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// 在指定 CUDA stream 上执行完整的 SigLIP2 27 层 ViT + 2x2 perceive 合并 + image_newline 拼接。
// - patch_pixels_fp32_or_null 与 patch_pixels_bf16_or_null 二者择一非空，
//   形状为 [sum_g (t * h * w), 768]（每 patch 为 (3, 16, 16) 行主序）。
// - out_features 输出 BF16，形状为 [sum_g (t * (h/2) * (w/2 + 1)), 3072]。
// - workspace 由调用方预先分配，大小不少于 hy41_vision_workspace_bytes(total_patches, total_merged_tokens)。
void launch_hy41_vision_encode(
    cublasHandle_t blas,
    const Hy41VisionWeights& w,
    const float* patch_pixels_fp32_or_null,
    const __nv_bfloat16* patch_pixels_bf16_or_null,
    std::span<const Hy41GridThw> grids,
    __nv_bfloat16* out_features,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine::hy41
