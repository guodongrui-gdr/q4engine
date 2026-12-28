#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace q4::engine {

// 安全上限：防止畸形图片头部声明超大尺寸或压缩炸弹耗尽内存。
struct ImageDecodeLimits {
    size_t max_file_bytes = 64ULL * 1024ULL * 1024ULL;
    uint32_t max_width = 16384;
    uint32_t max_height = 16384;
    size_t max_pixels = 64ULL * 1024ULL * 1024ULL;
    size_t max_inflate_bytes = 256ULL * 1024ULL * 1024ULL;
};

// 解码后的 8 位 RGB 图像（行主序紧凑排列，长度固定为 width * height * 3）。
struct RgbImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgb;
};

// Hy4.1-flash 视觉预处理参数（默认值与 processor_config.json 一致）。
struct Hy41ImagePreprocessConfig {
    uint32_t patch_size = 16;
    uint32_t merge_size = 2;
    uint32_t factor = 32;
    size_t min_pixels = 4096;
    size_t max_pixels = 4194304;
    double max_aspect_ratio = 200.0;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std[3] = {0.5f, 0.5f, 0.5f};
};

// Hy4.1-flash 视觉预处理结果，可直接填入 GenerationRequest::images。
struct Hy41PreprocessedImage {
    uint32_t orig_width = 0;
    uint32_t orig_height = 0;
    uint32_t resized_width = 0;
    uint32_t resized_height = 0;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    uint32_t merged_h = 0;
    uint32_t merged_w = 0;
    size_t num_image_tokens = 0; // merged_h * (merged_w + 1)
    // 行主序 [grid_h * grid_w, 3, patch_size, patch_size] 归一化像素。
    std::vector<float> patch_pixels;
};

// 解码标准 Base64 字符串（忽略 ASCII 空白，严格检查非法字符和填充）。
bool decode_base64(std::string_view input,
                   std::vector<uint8_t>& out,
                   std::string* error = nullptr,
                   size_t max_output_bytes = 64ULL * 1024ULL * 1024ULL);

// 解析并解码 "data:image/...;base64,..." 形式的数据 URI。
bool decode_base64_data_uri(std::string_view uri,
                            std::string& out_mime_type,
                            std::vector<uint8_t>& out_bytes,
                            std::string* error = nullptr,
                            size_t max_output_bytes = 64ULL * 1024ULL * 1024ULL);

// 从原始字节自动识别并解码图像（PNG / Baseline JPEG / 24或32位 BMP / PPM / PGM）。
bool decode_image_bytes(std::span<const uint8_t> bytes,
                        RgbImage& out,
                        std::string* error = nullptr,
                        const ImageDecodeLimits& limits = {});

// 从本地文件路径（兼容 file:// 前缀）读取并解码图像。
bool decode_image_file(const std::filesystem::path& path,
                       RgbImage& out,
                       std::string* error = nullptr,
                       const ImageDecodeLimits& limits = {});

// 计算 Hy4.1 动态分辨率缩放后的目标 (out_height, out_width)。
bool hy41_smart_resize(uint32_t height,
                       uint32_t width,
                       uint32_t& out_height,
                       uint32_t& out_width,
                       uint32_t factor = 32,
                       size_t min_pixels = 4096,
                       size_t max_pixels = 4194304,
                       double max_ratio = 200.0,
                       std::string* error = nullptr);

// 执行 Bicubic (Catmull-Rom a=-0.5) 缩放、[-1, 1] 归一化与行主序 16x16 分块重排。
bool hy41_preprocess_image(const RgbImage& image,
                           Hy41PreprocessedImage& out,
                           const Hy41ImagePreprocessConfig& cfg = {},
                           std::string* error = nullptr);

} // namespace q4::engine
