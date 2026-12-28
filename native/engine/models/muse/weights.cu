#include "engine/models/muse/weights.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace q4::engine {

namespace {

constexpr size_t muse_dtype_itemsize(std::string_view dtype) noexcept {
    if (dtype == "BF16" || dtype == "F16") return 2u;
    if (dtype == "F8_E4M3" || dtype == "U8" || dtype == "I8") return 1u;
    if (dtype == "F32" || dtype == "I32") return 4u;
    if (dtype == "I64") return 8u;
    return 0u;
}

bool is_forbidden_e8m0_dtype(std::string_view dtype) noexcept {
    std::string upper;
    upper.reserve(dtype.size());
    for (unsigned char c : dtype) {
        upper.push_back(static_cast<char>(std::toupper(c)));
    }
    return upper.find("E8M0") != std::string::npos ||
           upper.find("MXFP") != std::string::npos;
}

std::string format_shape(const std::vector<size_t>& shape) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << shape[i];
    }
    oss << "]";
    return oss.str();
}

std::string muse_layer_prefix(size_t layer) {
    return "model.language_model.layers." + std::to_string(layer) + ".";
}

std::string dflash2_layer_prefix(size_t layer) {
    return "layers." + std::to_string(layer) + ".";
}

void push_nvfp4_specs(std::vector<MuseTensorSpec>& out,
                      const std::string& prefix,
                      size_t rows,
                      size_t cols,
                      bool with_input_scale) {
    out.push_back({prefix + ".weight", "U8", {rows, cols / 2u}, false});
    out.push_back({prefix + ".weight_scale", "F8_E4M3", {rows, cols / kMuseNvfp4BlockSize}, false});
    out.push_back({prefix + ".weight_scale_2", "F32", {}, true});
    if (with_input_scale) {
        out.push_back({prefix + ".input_scale", "F32", {}, true});
    }
}

void validate_entry_against_spec(const SafetensorsTensorEntry& entry,
                                 const MuseTensorSpec& spec) {
    if (is_forbidden_e8m0_dtype(entry.dtype)) {
        throw std::runtime_error("Muse checkpoint forbidden scale dtype '" + entry.dtype +
                                 "' for text tensor '" + spec.name + "'");
    }
    if (entry.dtype != spec.dtype) {
        throw std::runtime_error("Muse checkpoint dtype mismatch for '" + spec.name +
                                 "': expected " + spec.dtype + ", got " + entry.dtype);
    }
    if (spec.is_scalar_f32) {
        const bool ok_shape =
            entry.shape.empty() || (entry.shape.size() == 1u && entry.shape[0] == 1u);
        if (!ok_shape) {
            throw std::runtime_error("Muse checkpoint scalar shape mismatch for '" + spec.name +
                                     "': expected [] or [1], got " + format_shape(entry.shape));
        }
    } else if (entry.shape != spec.shape) {
        throw std::runtime_error("Muse checkpoint shape mismatch for '" + spec.name +
                                 "': expected " + format_shape(spec.shape) +
                                 ", got " + format_shape(entry.shape));
    }
    const size_t expected = spec.expected_bytes();
    if (entry.nbytes != expected) {
        throw std::runtime_error("Muse checkpoint byte size mismatch for '" + spec.name +
                                 "': expected " + std::to_string(expected) +
                                 ", got " + std::to_string(entry.nbytes));
    }
}

MuseValidationReport validate_specs_against_dir(const SafetensorsDirectory& dir,
                                                const std::vector<MuseTensorSpec>& specs,
                                                bool allow_vision_skip) {
    MuseValidationReport report{};

    for (const auto& [name, entry] : dir.tensors()) {
        if (allow_vision_skip && is_muse_vision_tensor(name)) {
            ++report.skipped_vision_tensors;
            report.skipped_vision_bytes += entry.nbytes;
            continue;
        }
        if (is_forbidden_e8m0_dtype(entry.dtype)) {
            throw std::runtime_error("Muse checkpoint contains forbidden E8M0/MXFP text tensor '" +
                                     name + "' with dtype '" + entry.dtype + "'");
        }
    }

    for (const auto& spec : specs) {
        const SafetensorsTensorEntry* entry = dir.find(spec.name);
        if (entry == nullptr) {
            throw std::runtime_error("Muse checkpoint missing required tensor: " + spec.name);
        }
        validate_entry_against_spec(*entry, spec);
        ++report.checked_tensors;
        if (spec.dtype == "U8") {
            report.nvfp4_data_bytes += entry->nbytes;
        } else if (spec.dtype == "F8_E4M3") {
            report.fp8_scale_bytes += entry->nbytes;
        } else if (spec.dtype == "BF16") {
            report.bf16_bytes += entry->nbytes;
        } else if (spec.dtype == "F32") {
            report.fp32_meta_bytes += entry->nbytes;
        }
    }

    return report;
}

MuseNvfp4Offsets alloc_nvfp4_offsets(size_t& data_off,
                                     size_t& scale_lin_off,
                                     size_t& meta_count,
                                     size_t rows,
                                     size_t cols,
                                     bool want_swizzled,
                                     bool has_input_scale,
                                     size_t alignment) {
    MuseNvfp4Offsets o{};
    o.rows = rows;
    o.cols = cols;
    o.has_swizzled = want_swizzled;
    o.has_input_scale = has_input_scale;

    data_off = round_up(data_off, alignment);
    o.data = data_off;
    data_off += rows * (cols / 2u);

    scale_lin_off = round_up(scale_lin_off, alignment);
    o.scale = scale_lin_off;
    scale_lin_off += rows * (cols / kMuseNvfp4BlockSize);

    o.weight_scale_2_idx = meta_count++;
    if (has_input_scale) {
        o.input_scale_idx = meta_count++;
    } else {
        o.input_scale_idx = ~size_t{0};
    }
    return o;
}

void assign_swizzled_offset(MuseNvfp4Offsets& o, size_t& swizzled_off, size_t alignment) {
    if (!o.has_swizzled) {
        o.scale_swizzled = 0u;
        return;
    }
    swizzled_off = round_up(swizzled_off, alignment);
    o.scale_swizzled = swizzled_off;
    swizzled_off += muse_sf_swizzled_bytes(o.rows, o.cols / kMuseNvfp4BlockSize);
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

void check_bf16_span_finite(std::span<const std::byte> bytes, std::string_view name) {
    if ((bytes.size() & 1u) != 0u) {
        throw std::runtime_error("BF16 tensor odd byte size: " + std::string(name));
    }
    const size_t n = bytes.size() / 2u;
    const auto* ptr = reinterpret_cast<const uint16_t*>(bytes.data());
    for (size_t i = 0; i < n; ++i) {
        if ((ptr[i] & 0x7F80u) == 0x7F80u) {
            throw std::runtime_error("Non-finite BF16 value in tensor '" + std::string(name) +
                                     "' at index " + std::to_string(i));
        }
    }
}

float read_f32_scalar(const SafetensorsDirectory& dir,
                      const MmapShardPool& shards,
                      std::string_view name,
                      bool validate_positive) {
    const SafetensorsTensorEntry* entry = dir.find(name);
    if (entry == nullptr) {
        throw std::runtime_error("Missing F32 scalar tensor: " + std::string(name));
    }
    std::byte raw[sizeof(float)];
    shards.copy_slice(entry->shard_index, entry->file_offset, std::span<std::byte>(raw, sizeof(float)), false);
    float val = 0.0f;
    std::memcpy(&val, raw, sizeof(float));
    if (validate_positive && (!std::isfinite(val) || val <= 0.0f)) {
        throw std::runtime_error("Invalid F32 scale '" + std::string(name) +
                                 "' = " + std::to_string(val));
    }
    return val;
}

float read_and_check_fused_scalar(const SafetensorsDirectory& dir,
                                  const MmapShardPool& shards,
                                  std::initializer_list<std::string> names,
                                  bool validate_positive,
                                  bool require_match) {
    float ref = 0.0f;
    bool first = true;
    std::string first_name;
    for (const auto& name : names) {
        const float v = read_f32_scalar(dir, shards, name, validate_positive);
        if (first) {
            ref = v;
            first_name = name;
            first = false;
        } else if (require_match && std::bit_cast<uint32_t>(v) != std::bit_cast<uint32_t>(ref)) {
            throw std::runtime_error("Fused group scale mismatch between '" + first_name +
                                     "' (" + std::to_string(ref) + ") and '" + name +
                                     "' (" + std::to_string(v) + ")");
        }
    }
    return ref;
}

void push_h2d_tensor(std::vector<H2DTransferItem>& items,
                     const SafetensorsDirectory& dir,
                     std::string_view name,
                     std::byte* dst_device,
                     size_t expected_bytes) {
    const SafetensorsTensorEntry* entry = dir.find(name);
    if (entry == nullptr || entry->nbytes != expected_bytes) {
        throw std::runtime_error("H2D plan mismatch for tensor: " + std::string(name));
    }
    items.push_back(H2DTransferItem{
        entry->shard_index,
        entry->file_offset,
        entry->nbytes,
        dst_device,
    });
}

void stage_bf16_tensor(std::vector<std::byte>& host_stage,
                       size_t dst_offset,
                       const SafetensorsDirectory& dir,
                       const MmapShardPool& shards,
                       std::string_view name,
                       size_t expected_bytes,
                       bool validate_finite) {
    const SafetensorsTensorEntry* entry = dir.find(name);
    if (entry == nullptr || entry->nbytes != expected_bytes) {
        throw std::runtime_error("BF16 stage mismatch for tensor: " + std::string(name));
    }
    std::span<std::byte> dst(host_stage.data() + dst_offset, expected_bytes);
    shards.copy_slice(entry->shard_index, entry->file_offset, dst, false);
    if (validate_finite) {
        check_bf16_span_finite(dst, name);
    }
}

MuseNvfp4Weight bind_nvfp4_weight(const MuseNvfp4Offsets& off,
                                  const std::byte* data_pool,
                                  const std::byte* scale_pool,
                                  const float* meta_pool_dev,
                                  const std::vector<float>& meta_host) {
    MuseNvfp4Weight w{};
    w.data = reinterpret_cast<const uint8_t*>(data_pool + off.data);
    w.scale = reinterpret_cast<const uint8_t*>(scale_pool + off.scale);
    w.scale_swizzled = off.has_swizzled
        ? reinterpret_cast<const uint8_t*>(scale_pool + off.scale_swizzled)
        : nullptr;
    w.weight_scale_2_dev = meta_pool_dev + off.weight_scale_2_idx;
    w.weight_scale_2 = meta_host[off.weight_scale_2_idx];
    if (off.has_input_scale) {
        w.input_scale_dev = meta_pool_dev + off.input_scale_idx;
        w.input_scale = meta_host[off.input_scale_idx];
    } else {
        w.input_scale_dev = nullptr;
        w.input_scale = 0.0f;
    }
    w.rows = off.rows;
    w.cols = off.cols;
    return w;
}

FastH2DOptions make_fast_h2d_options(const MuseLoadOptions& opts) noexcept {
    FastH2DOptions fast_opts{};
    fast_opts.num_threads = std::max<size_t>(1u, opts.num_threads);
    fast_opts.num_streams = std::max<size_t>(1u, opts.num_streams);
    fast_opts.chunk_bytes = opts.io_chunk_bytes;
    fast_opts.enable_readahead = opts.enable_readahead;
    fast_opts.nontemporal_copy = opts.nontemporal_copy;
    fast_opts.prefer_pread = opts.use_pread;
    return fast_opts;
}

void swizzle_nvfp4_weight(const MuseNvfp4Offsets& off,
                          std::byte* fp8_scale_pool,
                          cudaStream_t stream) {
    if (!off.has_swizzled) return;
    launch_swizzle_nvfp4_scales_128x4(
        reinterpret_cast<const uint8_t*>(fp8_scale_pool + off.scale),
        reinterpret_cast<uint8_t*>(fp8_scale_pool + off.scale_swizzled),
        off.rows,
        off.cols / kMuseNvfp4BlockSize,
        stream);
}

// Fast path kernel: exact multiples (rows % 128 == 0, scale_cols % 4 == 0).
// One warp (32 threads) processes one 128x4 (512B) SF tile:
// each lane loads 4x uint32_t (sub_m=0..3) and executes a single coalesced STG.E.128.
__global__ void swizzle_nvfp4_scales_128x4_aligned_kernel(
    const uint8_t* __restrict__ src_linear,
    uint8_t* __restrict__ dst_swizzled,
    size_t scale_cols,
    size_t k_tiles,
    size_t total_tiles) {
    const size_t global_tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t warp_id = global_tid >> 5;
    const size_t lane = threadIdx.x & 31u;
    const size_t stride_warps = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5;

    for (size_t tile_idx = warp_id; tile_idx < total_tiles; tile_idx += stride_warps) {
        const size_t tile_m = tile_idx / k_tiles;
        const size_t tile_k = tile_idx - tile_m * k_tiles;
        const size_t r0 = tile_m * 128u + lane;
        const size_t c0 = tile_k * 4u;

        const uint32_t v0 = *reinterpret_cast<const uint32_t*>(src_linear + (r0 + 0u) * scale_cols + c0);
        const uint32_t v1 = *reinterpret_cast<const uint32_t*>(src_linear + (r0 + 32u) * scale_cols + c0);
        const uint32_t v2 = *reinterpret_cast<const uint32_t*>(src_linear + (r0 + 64u) * scale_cols + c0);
        const uint32_t v3 = *reinterpret_cast<const uint32_t*>(src_linear + (r0 + 96u) * scale_cols + c0);

        uint4* tile_out = reinterpret_cast<uint4*>(dst_swizzled + tile_idx * 512u);
        tile_out[lane] = make_uint4(v0, v1, v2, v3);
    }
}

__device__ __forceinline__ uint32_t load_4_clamped_u8(const uint8_t* __restrict__ src,
                                                      size_t r,
                                                      size_t c,
                                                      size_t rows,
                                                      size_t scale_cols) {
    if (r >= rows) return 0u;
    const uint8_t* row_ptr = src + r * scale_cols + c;
    if (c + 4u <= scale_cols && ((reinterpret_cast<uintptr_t>(row_ptr) & 3u) == 0u)) {
        return *reinterpret_cast<const uint32_t*>(row_ptr);
    }
    uint32_t packed = 0u;
    if (c + 0u < scale_cols) packed |= static_cast<uint32_t>(row_ptr[0]);
    if (c + 1u < scale_cols) packed |= static_cast<uint32_t>(row_ptr[1]) << 8u;
    if (c + 2u < scale_cols) packed |= static_cast<uint32_t>(row_ptr[2]) << 16u;
    if (c + 3u < scale_cols) packed |= static_cast<uint32_t>(row_ptr[3]) << 24u;
    return packed;
}

// General path kernel: supports arbitrary (rows, scale_cols) with zero-padding.
__global__ void swizzle_nvfp4_scales_128x4_general_kernel(
    const uint8_t* __restrict__ src_linear,
    uint8_t* __restrict__ dst_swizzled,
    size_t rows,
    size_t scale_cols,
    size_t k_tiles,
    size_t total_tiles) {
    const size_t global_tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t warp_id = global_tid >> 5;
    const size_t lane = threadIdx.x & 31u;
    const size_t stride_warps = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5;

    for (size_t tile_idx = warp_id; tile_idx < total_tiles; tile_idx += stride_warps) {
        const size_t tile_m = tile_idx / k_tiles;
        const size_t tile_k = tile_idx - tile_m * k_tiles;
        const size_t r0 = tile_m * 128u + lane;
        const size_t c0 = tile_k * 4u;

        const uint32_t v0 = load_4_clamped_u8(src_linear, r0 + 0u, c0, rows, scale_cols);
        const uint32_t v1 = load_4_clamped_u8(src_linear, r0 + 32u, c0, rows, scale_cols);
        const uint32_t v2 = load_4_clamped_u8(src_linear, r0 + 64u, c0, rows, scale_cols);
        const uint32_t v3 = load_4_clamped_u8(src_linear, r0 + 96u, c0, rows, scale_cols);

        uint4* tile_out = reinterpret_cast<uint4*>(dst_swizzled + tile_idx * 512u);
        tile_out[lane] = make_uint4(v0, v1, v2, v3);
    }
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace

// ============================================================================
// Pure-CPU helpers, validators, and pool planners
// ============================================================================

size_t MuseTensorSpec::expected_bytes() const noexcept {
    const size_t elem = muse_dtype_itemsize(dtype);
    if (elem == 0u) return 0u;
    if (is_scalar_f32) return elem;
    if (shape.empty()) return 0u;
    size_t n = 1u;
    for (size_t d : shape) n *= d;
    return n * elem;
}

bool is_muse_vision_tensor(std::string_view name) noexcept {
    return name.starts_with("model.vision_") || name.starts_with("vision_");
}

void swizzle_nvfp4_scales_128x4_cpu(const uint8_t* src_linear,
                                    uint8_t* dst_swizzled,
                                    size_t rows,
                                    size_t scale_cols) {
    if (rows == 0u || scale_cols == 0u) return;
    const size_t padded_cols = muse_sf_padded_cols(scale_cols);
    const size_t total_out = muse_sf_swizzled_bytes(rows, scale_cols);
    std::memset(dst_swizzled, 0, total_out);
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* src_row = src_linear + r * scale_cols;
        for (size_t c = 0; c < scale_cols; ++c) {
            dst_swizzled[muse_sf_swizzle_offset(r, c, padded_cols)] = src_row[c];
        }
    }
}

void unswizzle_nvfp4_scales_128x4_cpu(const uint8_t* src_swizzled,
                                      uint8_t* dst_linear,
                                      size_t rows,
                                      size_t scale_cols) {
    if (rows == 0u || scale_cols == 0u) return;
    const size_t padded_cols = muse_sf_padded_cols(scale_cols);
    for (size_t r = 0; r < rows; ++r) {
        uint8_t* dst_row = dst_linear + r * scale_cols;
        for (size_t c = 0; c < scale_cols; ++c) {
            dst_row[c] = src_swizzled[muse_sf_swizzle_offset(r, c, padded_cols)];
        }
    }
}

std::vector<MuseTensorSpec> expected_muse_text_specs() {
    std::vector<MuseTensorSpec> specs;
    specs.reserve(kMuseExpectedTextTensorCount);

    push_nvfp4_specs(specs, "model.language_model.embed_tokens", kMuseVocab, kMuseHidden, false);
    push_nvfp4_specs(specs, "lm_head", kMuseVocab, kMuseHidden, false);
    specs.push_back({"model.language_model.norm.weight", "BF16", {kMuseHidden}, false});

    for (size_t l = 0; l < kMuseLayers; ++l) {
        const std::string p = muse_layer_prefix(l);
        specs.push_back({p + "input_layernorm.weight", "BF16", {kMuseHidden}, false});
        specs.push_back({p + "post_attention_layernorm.weight", "BF16", {kMuseHidden}, false});
        specs.push_back({p + "pre_feedforward_layernorm.weight", "BF16", {kMuseHidden}, false});
        specs.push_back({p + "post_feedforward_layernorm.weight", "BF16", {kMuseHidden}, false});

        push_nvfp4_specs(specs, p + "self_attn.q_proj", kMuseQRows, kMuseHidden, false);
        push_nvfp4_specs(specs, p + "self_attn.k_proj", kMuseKvRows, kMuseHidden, false);
        push_nvfp4_specs(specs, p + "self_attn.v_proj", kMuseKvRows, kMuseHidden, false);
        push_nvfp4_specs(specs, p + "self_attn.gate_proj", kMuseGateRows, kMuseHidden, false);
        push_nvfp4_specs(specs, p + "self_attn.o_proj", kMuseHidden, kMuseQRows, false);

        push_nvfp4_specs(specs, p + "mlp.gate_proj", kMuseIntermediate, kMuseHidden, true);
        push_nvfp4_specs(specs, p + "mlp.up_proj", kMuseIntermediate, kMuseHidden, true);
        push_nvfp4_specs(specs, p + "mlp.down_proj", kMuseHidden, kMuseIntermediate, true);
    }

    return specs;
}

std::vector<MuseTensorSpec> expected_muse_dflash2_specs() {
    std::vector<MuseTensorSpec> specs;
    specs.reserve(kMuseDFlash2ExpectedTensorCount);

    push_nvfp4_specs(specs, "fc", kMuseDFlash2Hidden, kMuseDFlash2FcInDim, false);
    specs.push_back({"hidden_norm.weight", "BF16", {kMuseDFlash2Hidden}, false});
    specs.push_back({"norm.weight", "BF16", {kMuseDFlash2Hidden}, false});
    specs.push_back({"candidate_selector.hidden_projection.weight",
                     "BF16",
                     {kMuseDFlash2SelectorRank, kMuseDFlash2Hidden},
                     false});
    specs.push_back({"candidate_selector.predecessor_codebook",
                     "BF16",
                     {kMuseDFlash2Vocab, kMuseDFlash2SelectorRank},
                     false});
    specs.push_back({"candidate_selector.successor_codebook",
                     "BF16",
                     {kMuseDFlash2Vocab, kMuseDFlash2SelectorRank},
                     false});

    for (size_t l = 0; l < kMuseDFlash2Layers; ++l) {
        const std::string p = dflash2_layer_prefix(l);
        specs.push_back({p + "input_layernorm.weight", "BF16", {kMuseDFlash2Hidden}, false});
        specs.push_back({p + "post_attention_layernorm.weight", "BF16", {kMuseDFlash2Hidden}, false});
        specs.push_back({p + "self_attn.q_norm.weight", "BF16", {kMuseDFlash2HeadDim}, false});
        specs.push_back({p + "self_attn.k_norm.weight", "BF16", {kMuseDFlash2HeadDim}, false});
        specs.push_back({p + "attention_conv.base_kernel",
                         "BF16",
                         {2u, kMuseDFlash2ConvKernelSize, kMuseDFlash2Hidden},
                         false});
        specs.push_back({p + "attention_conv.kernel_projection.weight",
                         "BF16",
                         {kMuseDFlash2ConvProjRows, kMuseDFlash2Hidden},
                         false});
        specs.push_back({p + "mlp_conv.base_kernel",
                         "BF16",
                         {2u, kMuseDFlash2ConvKernelSize, kMuseDFlash2Hidden},
                         false});
        specs.push_back({p + "mlp_conv.kernel_projection.weight",
                         "BF16",
                         {kMuseDFlash2ConvProjRows, kMuseDFlash2Hidden},
                         false});

        push_nvfp4_specs(specs, p + "self_attn.q_proj", kMuseDFlash2QRows, kMuseDFlash2Hidden, false);
        push_nvfp4_specs(specs, p + "self_attn.k_proj", kMuseDFlash2KvRows, kMuseDFlash2Hidden, false);
        push_nvfp4_specs(specs, p + "self_attn.v_proj", kMuseDFlash2KvRows, kMuseDFlash2Hidden, false);
        push_nvfp4_specs(specs, p + "self_attn.o_proj", kMuseDFlash2Hidden, kMuseDFlash2QRows, false);
        push_nvfp4_specs(specs, p + "mlp.gate_proj", kMuseDFlash2Intermediate, kMuseDFlash2Hidden, false);
        push_nvfp4_specs(specs, p + "mlp.up_proj", kMuseDFlash2Intermediate, kMuseDFlash2Hidden, false);
        push_nvfp4_specs(specs, p + "mlp.down_proj", kMuseDFlash2Hidden, kMuseDFlash2Intermediate, false);
    }

    return specs;
}

MuseValidationReport validate_muse_checkpoint(const SafetensorsDirectory& dir) {
    return validate_specs_against_dir(dir, expected_muse_text_specs(), /*allow_vision_skip=*/true);
}

MuseValidationReport validate_muse_dflash2_checkpoint(const SafetensorsDirectory& dir) {
    return validate_specs_against_dir(dir, expected_muse_dflash2_specs(), /*allow_vision_skip=*/false);
}

MuseWeightPoolLayout plan_muse_weight_pools(MuseScaleSwizzleMode swizzle_mode, size_t alignment) {
    MuseWeightPoolLayout layout{};
    size_t data_off = 0u;
    size_t scale_lin_off = 0u;
    size_t bf16_off = 0u;
    size_t meta_count = 0u;

    const bool swizzle_attn = (swizzle_mode == MuseScaleSwizzleMode::AllLinear);
    const bool swizzle_mlp = (swizzle_mode == MuseScaleSwizzleMode::MlpOnly ||
                              swizzle_mode == MuseScaleSwizzleMode::AllLinear);

    layout.embed_tokens = alloc_nvfp4_offsets(
        data_off, scale_lin_off, meta_count, kMuseVocab, kMuseHidden, false, false, alignment);
    layout.lm_head = alloc_nvfp4_offsets(
        data_off, scale_lin_off, meta_count, kMuseVocab, kMuseHidden, false, false, alignment);

    bf16_off = round_up(bf16_off, alignment);
    layout.final_norm = bf16_off;
    bf16_off += kMuseHidden * sizeof(uint16_t);

    for (size_t l = 0; l < kMuseLayers; ++l) {
        auto& lo = layout.layers[l];
        lo.qkvg_proj = alloc_nvfp4_offsets(
            data_off, scale_lin_off, meta_count, kMuseQkvgRows, kMuseHidden, swizzle_attn, false, alignment);
        lo.o_proj = alloc_nvfp4_offsets(
            data_off, scale_lin_off, meta_count, kMuseHidden, kMuseQRows, swizzle_attn, false, alignment);
        lo.mlp_gate_up = alloc_nvfp4_offsets(
            data_off, scale_lin_off, meta_count, kMuseGateUpRows, kMuseHidden, swizzle_mlp, true, alignment);
        lo.mlp_down = alloc_nvfp4_offsets(
            data_off, scale_lin_off, meta_count, kMuseHidden, kMuseIntermediate, swizzle_mlp, true, alignment);

        auto alloc_norm = [&]() -> size_t {
            bf16_off = round_up(bf16_off, alignment);
            const size_t cur = bf16_off;
            bf16_off += kMuseHidden * sizeof(uint16_t);
            return cur;
        };
        lo.input_layernorm = alloc_norm();
        lo.post_attention_layernorm = alloc_norm();
        lo.pre_feedforward_layernorm = alloc_norm();
        lo.post_feedforward_layernorm = alloc_norm();
    }

    layout.nvfp4_data_bytes = round_up(data_off, alignment);
    layout.fp8_scale_linear_bytes = round_up(scale_lin_off, alignment);

    size_t scale_swz_off = layout.fp8_scale_linear_bytes;
    for (size_t l = 0; l < kMuseLayers; ++l) {
        auto& lo = layout.layers[l];
        assign_swizzled_offset(lo.qkvg_proj, scale_swz_off, alignment);
        assign_swizzled_offset(lo.o_proj, scale_swz_off, alignment);
        assign_swizzled_offset(lo.mlp_gate_up, scale_swz_off, alignment);
        assign_swizzled_offset(lo.mlp_down, scale_swz_off, alignment);
    }

    layout.fp8_scale_pool_bytes = round_up(scale_swz_off, alignment);
    layout.fp8_scale_swizzled_bytes = layout.fp8_scale_pool_bytes - layout.fp8_scale_linear_bytes;
    layout.bf16_norm_bytes = round_up(bf16_off, alignment);
    layout.fp32_meta_count = meta_count;
    layout.fp32_meta_bytes = round_up(meta_count * sizeof(float), alignment);
    return layout;
}

MuseDFlash2WeightPoolLayout plan_muse_dflash2_weight_pools(MuseScaleSwizzleMode swizzle_mode,
                                                           size_t alignment) {
    MuseDFlash2WeightPoolLayout layout{};
    size_t data_off = 0u;
    size_t scale_lin_off = 0u;
    size_t bf16_off = 0u;
    size_t meta_count = 0u;

    const bool swizzle_attn = (swizzle_mode == MuseScaleSwizzleMode::AllLinear);
    const bool swizzle_mlp = (swizzle_mode == MuseScaleSwizzleMode::MlpOnly ||
                              swizzle_mode == MuseScaleSwizzleMode::AllLinear);

    layout.fc = alloc_nvfp4_offsets(
        data_off, scale_lin_off, meta_count, kMuseDFlash2Hidden, kMuseDFlash2FcInDim, swizzle_attn, false, alignment);

    auto alloc_bf16 = [&](size_t elems) -> size_t {
        bf16_off = round_up(bf16_off, alignment);
        const size_t cur = bf16_off;
        bf16_off += elems * sizeof(uint16_t);
        return cur;
    };

    layout.hidden_norm = alloc_bf16(kMuseDFlash2Hidden);
    layout.norm = alloc_bf16(kMuseDFlash2Hidden);
    layout.selector_hidden_proj = alloc_bf16(kMuseDFlash2SelectorRank * kMuseDFlash2Hidden);
    layout.selector_pred_codebook = alloc_bf16(kMuseDFlash2Vocab * kMuseDFlash2SelectorRank);
    layout.selector_succ_codebook = alloc_bf16(kMuseDFlash2Vocab * kMuseDFlash2SelectorRank);

    for (size_t l = 0; l < kMuseDFlash2Layers; ++l) {
        auto& lo = layout.layers[l];
        lo.qkv_proj = alloc_nvfp4_offsets(
            data_off, scale_lin_off, meta_count, kMuseDFlash2QkvRows, kMuseDFlash2Hidden, swizzle_attn, false, alignment);
        lo.o_proj = alloc_nvfp4_offsets(
            data_off, scale_lin_off, meta_count, kMuseDFlash2Hidden, kMuseDFlash2QRows, swizzle_attn, false, alignment);
        lo.mlp_gate_up = alloc_nvfp4_offsets(
            data_off, scale_lin_off, meta_count, kMuseDFlash2GateUpRows, kMuseDFlash2Hidden, swizzle_mlp, false, alignment);
        lo.mlp_down = alloc_nvfp4_offsets(
            data_off, scale_lin_off, meta_count, kMuseDFlash2Hidden, kMuseDFlash2Intermediate, swizzle_mlp, false, alignment);

        lo.input_layernorm = alloc_bf16(kMuseDFlash2Hidden);
        lo.post_attention_layernorm = alloc_bf16(kMuseDFlash2Hidden);
        lo.q_norm = alloc_bf16(kMuseDFlash2HeadDim);
        lo.k_norm = alloc_bf16(kMuseDFlash2HeadDim);
        lo.attn_conv_base = alloc_bf16(kMuseDFlash2ConvBaseElems);
        lo.attn_conv_proj = alloc_bf16(kMuseDFlash2ConvProjRows * kMuseDFlash2Hidden);
        lo.mlp_conv_base = alloc_bf16(kMuseDFlash2ConvBaseElems);
        lo.mlp_conv_proj = alloc_bf16(kMuseDFlash2ConvProjRows * kMuseDFlash2Hidden);
    }

    layout.nvfp4_data_bytes = round_up(data_off, alignment);
    layout.fp8_scale_linear_bytes = round_up(scale_lin_off, alignment);

    size_t scale_swz_off = layout.fp8_scale_linear_bytes;
    assign_swizzled_offset(layout.fc, scale_swz_off, alignment);
    for (size_t l = 0; l < kMuseDFlash2Layers; ++l) {
        auto& lo = layout.layers[l];
        assign_swizzled_offset(lo.qkv_proj, scale_swz_off, alignment);
        assign_swizzled_offset(lo.o_proj, scale_swz_off, alignment);
        assign_swizzled_offset(lo.mlp_gate_up, scale_swz_off, alignment);
        assign_swizzled_offset(lo.mlp_down, scale_swz_off, alignment);
    }

    layout.fp8_scale_pool_bytes = round_up(scale_swz_off, alignment);
    layout.fp8_scale_swizzled_bytes = layout.fp8_scale_pool_bytes - layout.fp8_scale_linear_bytes;
    layout.bf16_bytes = round_up(bf16_off, alignment);
    layout.fp32_meta_count = meta_count;
    layout.fp32_meta_bytes = round_up(meta_count * sizeof(float), alignment);
    return layout;
}

MuseWeightBudget calculate_muse_weight_budget(const MuseLoadOptions& opts) {
    const MuseWeightPoolLayout layout = plan_muse_weight_pools(opts.swizzle_mode, kArenaAlignment);
    MuseWeightBudget b{};
    b.swizzle_mode = opts.swizzle_mode;
    b.scratch_arena_bytes = opts.scratch_arena_bytes;

    // Exact unaligned byte counts from expected specs.
    const auto specs = expected_muse_text_specs();
    for (const auto& s : specs) {
        const size_t nb = s.expected_bytes();
        if (s.dtype == "U8") {
            b.nvfp4_data_unaligned_bytes += nb;
        } else if (s.dtype == "F8_E4M3") {
            b.fp8_scale_linear_unaligned_bytes += nb;
        } else if (s.dtype == "BF16") {
            b.bf16_unaligned_bytes += nb;
        } else if (s.dtype == "F32") {
            b.fp32_meta_unaligned_bytes += nb;
        }
    }
    b.raw_text_checkpoint_bytes =
        b.nvfp4_data_unaligned_bytes +
        b.fp8_scale_linear_unaligned_bytes +
        b.bf16_unaligned_bytes +
        b.fp32_meta_unaligned_bytes;

    b.nvfp4_data_aligned_bytes = layout.nvfp4_data_bytes;
    b.fp8_scale_linear_aligned_bytes = layout.fp8_scale_linear_bytes;
    b.fp8_scale_swizzled_aligned_bytes = layout.fp8_scale_swizzled_bytes;
    b.fp8_scale_pool_bytes = layout.fp8_scale_pool_bytes;
    b.bf16_aligned_bytes = layout.bf16_norm_bytes;
    b.fp32_meta_aligned_bytes = layout.fp32_meta_bytes;
    return b;
}

MuseDFlash2WeightBudget calculate_muse_dflash2_weight_budget(const MuseLoadOptions& opts) {
    const MuseDFlash2WeightPoolLayout layout =
        plan_muse_dflash2_weight_pools(opts.swizzle_mode, kArenaAlignment);
    MuseDFlash2WeightBudget b{};
    b.swizzle_mode = opts.swizzle_mode;

    const auto specs = expected_muse_dflash2_specs();
    for (const auto& s : specs) {
        b.raw_checkpoint_bytes += s.expected_bytes();
    }

    b.nvfp4_data_aligned_bytes = layout.nvfp4_data_bytes;
    b.fp8_scale_linear_aligned_bytes = layout.fp8_scale_linear_bytes;
    b.fp8_scale_swizzled_aligned_bytes = layout.fp8_scale_swizzled_bytes;
    b.fp8_scale_pool_bytes = layout.fp8_scale_pool_bytes;
    b.bf16_aligned_bytes = layout.bf16_bytes;
    b.fp32_meta_aligned_bytes = layout.fp32_meta_bytes;
    return b;
}

// ============================================================================
// GPU Kernels & Loaders
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

void launch_swizzle_nvfp4_scales_128x4(const uint8_t* src_linear,
                                       uint8_t* dst_swizzled,
                                       size_t rows,
                                       size_t scale_cols,
                                       cudaStream_t stream) {
    if (rows == 0u || scale_cols == 0u) return;
    const size_t m_tiles = muse_sf_padded_rows(rows) / kMuseSfTileM;
    const size_t k_tiles = muse_sf_padded_cols(scale_cols) / kMuseSfTileK;
    const size_t total_tiles = m_tiles * k_tiles;

    constexpr int kThreads = 256; // 8 warps = 8 tiles per CTA
    constexpr size_t kWarpsPerBlock = kThreads / 32u;
    const size_t raw_blocks = (total_tiles + kWarpsPerBlock - 1u) / kWarpsPerBlock;
    const unsigned int blocks = static_cast<unsigned int>(std::min<size_t>(raw_blocks, 65535u));

    const bool fast_aligned =
        ((rows & 127u) == 0u) &&
        ((scale_cols & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(src_linear) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_swizzled) & 15u) == 0u);

    if (fast_aligned) {
        swizzle_nvfp4_scales_128x4_aligned_kernel<<<blocks, kThreads, 0, stream>>>(
            src_linear, dst_swizzled, scale_cols, k_tiles, total_tiles);
    } else {
        swizzle_nvfp4_scales_128x4_general_kernel<<<blocks, kThreads, 0, stream>>>(
            src_linear, dst_swizzled, rows, scale_cols, k_tiles, total_tiles);
    }
    Q4_CHECK_CUDA_LAUNCH();
}

// ----------------------------------------------------------------------------
// MuseWeights
// ----------------------------------------------------------------------------

MuseWeights::MuseWeights(const std::filesystem::path& model_dir, const MuseLoadOptions& opts) {
    const SafetensorsDirectory dir = SafetensorsDirectory::open(
        model_dir, std::min<size_t>(std::max<size_t>(1u, opts.num_threads), 8u));
    load_from_directory(dir, opts, dir.scan_ms());
}

MuseWeights::MuseWeights(const SafetensorsDirectory& dir, const MuseLoadOptions& opts) {
    load_from_directory(dir, opts, dir.scan_ms());
}

MuseWeights::~MuseWeights() = default;

MuseWeights::MuseWeights(MuseWeights&& other) noexcept
    : validation_(other.validation_),
      budget_(other.budget_),
      layout_(other.layout_),
      profile_(other.profile_),
      nvfp4_data_pool_(std::move(other.nvfp4_data_pool_)),
      fp8_scale_pool_(std::move(other.fp8_scale_pool_)),
      bf16_norm_pool_(std::move(other.bf16_norm_pool_)),
      fp32_meta_pool_(std::move(other.fp32_meta_pool_)),
      embed_tokens_(std::exchange(other.embed_tokens_, MuseNvfp4Weight{})),
      lm_head_(std::exchange(other.lm_head_, MuseNvfp4Weight{})),
      final_norm_(std::exchange(other.final_norm_, nullptr)),
      layers_(other.layers_) {
    other.layers_.fill(MuseLayerWeights{});
}

MuseWeights& MuseWeights::operator=(MuseWeights&& other) noexcept {
    if (this != &other) {
        validation_ = other.validation_;
        budget_ = other.budget_;
        layout_ = other.layout_;
        profile_ = other.profile_;
        nvfp4_data_pool_ = std::move(other.nvfp4_data_pool_);
        fp8_scale_pool_ = std::move(other.fp8_scale_pool_);
        bf16_norm_pool_ = std::move(other.bf16_norm_pool_);
        fp32_meta_pool_ = std::move(other.fp32_meta_pool_);
        embed_tokens_ = std::exchange(other.embed_tokens_, MuseNvfp4Weight{});
        lm_head_ = std::exchange(other.lm_head_, MuseNvfp4Weight{});
        final_norm_ = std::exchange(other.final_norm_, nullptr);
        layers_ = other.layers_;
        other.layers_.fill(MuseLayerWeights{});
    }
    return *this;
}

void MuseWeights::load_from_directory(const SafetensorsDirectory& dir,
                                      const MuseLoadOptions& opts,
                                      double index_scan_ms) {
    StartupTimer total_timer;
    StartupTimer phase_timer;

    profile_ = MuseLoadProfile{};
    profile_.index_scan_ms = index_scan_ms;

    validation_ = validate_muse_checkpoint(dir);
    profile_.validate_ms = phase_timer.lap_ms();
    profile_.skipped_vision_tensors = validation_.skipped_vision_tensors;
    profile_.skipped_vision_bytes = validation_.skipped_vision_bytes;

    layout_ = plan_muse_weight_pools(opts.swizzle_mode, kArenaAlignment);
    budget_ = calculate_muse_weight_budget(opts);

    // 4 contiguous 256B-aligned RAII device pools (exact 4 device allocations).
    nvfp4_data_pool_.allocate(layout_.nvfp4_data_bytes);
    fp8_scale_pool_.allocate(layout_.fp8_scale_pool_bytes);
    bf16_norm_pool_.allocate(layout_.bf16_norm_bytes);
    fp32_meta_pool_.allocate(layout_.fp32_meta_bytes / sizeof(float));
    profile_.cuda_malloc_count = 4u;
    profile_.vram_pool_bytes = budget_.total_vram_weights_bytes();
    profile_.pool_alloc_ms = phase_timer.lap_ms();

    std::byte* nvfp4_data_ptr = nvfp4_data_pool_.data();
    std::byte* fp8_scale_ptr = fp8_scale_pool_.data();
    std::byte* bf16_norm_ptr = bf16_norm_pool_.data();
    float* fp32_meta_ptr = fp32_meta_pool_.data();

    std::vector<float> meta_host(layout_.fp32_meta_count, 0.0f);
    CudaStream aux_stream = CudaStream::create();
    {
        MmapShardPool shards(dir.shard_paths(), opts.enable_readahead, /*use_mmap=*/!opts.use_pread);

        std::vector<H2DTransferItem> h2d_items;
        h2d_items.reserve(800u);
        std::vector<std::byte> bf16_host(layout_.bf16_norm_bytes, std::byte{0});

        // Top-level embed_tokens, lm_head, final_norm.
        push_h2d_tensor(h2d_items, dir, "model.language_model.embed_tokens.weight",
                        nvfp4_data_ptr + layout_.embed_tokens.data,
                        kMuseVocab * kMuseNvfp4PackedHidden);
        push_h2d_tensor(h2d_items, dir, "model.language_model.embed_tokens.weight_scale",
                        fp8_scale_ptr + layout_.embed_tokens.scale,
                        kMuseVocab * kMuseNvfp4ScaleColsHidden);
        meta_host[layout_.embed_tokens.weight_scale_2_idx] = read_f32_scalar(
            dir, shards, "model.language_model.embed_tokens.weight_scale_2", opts.validate_scales);

        push_h2d_tensor(h2d_items, dir, "lm_head.weight",
                        nvfp4_data_ptr + layout_.lm_head.data,
                        kMuseVocab * kMuseNvfp4PackedHidden);
        push_h2d_tensor(h2d_items, dir, "lm_head.weight_scale",
                        fp8_scale_ptr + layout_.lm_head.scale,
                        kMuseVocab * kMuseNvfp4ScaleColsHidden);
        meta_host[layout_.lm_head.weight_scale_2_idx] = read_f32_scalar(
            dir, shards, "lm_head.weight_scale_2", opts.validate_scales);

        stage_bf16_tensor(bf16_host, layout_.final_norm, dir, shards,
                          "model.language_model.norm.weight",
                          kMuseHidden * sizeof(uint16_t), opts.validate_bf16);

        // 52 text layers.
        for (size_t l = 0; l < kMuseLayers; ++l) {
            const std::string p = muse_layer_prefix(l);
            const auto& lo = layout_.layers[l];

            // Fused qkv_gate = [q(4096), k(256), v(256), gate(4096)] x [6656].
            size_t row_off = 0u;
            const std::array<std::pair<const char*, size_t>, 4> qkvg_parts = {{
                {"self_attn.q_proj", kMuseQRows},
                {"self_attn.k_proj", kMuseKvRows},
                {"self_attn.v_proj", kMuseKvRows},
                {"self_attn.gate_proj", kMuseGateRows},
            }};
            for (const auto& [sub, nrows] : qkvg_parts) {
                push_h2d_tensor(h2d_items, dir, p + sub + ".weight",
                                nvfp4_data_ptr + lo.qkvg_proj.data +
                                    row_off * kMuseNvfp4PackedHidden,
                                nrows * kMuseNvfp4PackedHidden);
                push_h2d_tensor(h2d_items, dir, p + sub + ".weight_scale",
                                fp8_scale_ptr + lo.qkvg_proj.scale +
                                    row_off * kMuseNvfp4ScaleColsHidden,
                                nrows * kMuseNvfp4ScaleColsHidden);
                row_off += nrows;
            }
            meta_host[lo.qkvg_proj.weight_scale_2_idx] = read_and_check_fused_scalar(
                dir, shards,
                {p + "self_attn.q_proj.weight_scale_2",
                 p + "self_attn.k_proj.weight_scale_2",
                 p + "self_attn.v_proj.weight_scale_2",
                 p + "self_attn.gate_proj.weight_scale_2"},
                opts.validate_scales, opts.require_fused_scale_match);

            // o_proj [6656, 4096].
            push_h2d_tensor(h2d_items, dir, p + "self_attn.o_proj.weight",
                            nvfp4_data_ptr + lo.o_proj.data,
                            kMuseHidden * kMuseNvfp4PackedOProj);
            push_h2d_tensor(h2d_items, dir, p + "self_attn.o_proj.weight_scale",
                            fp8_scale_ptr + lo.o_proj.scale,
                            kMuseHidden * kMuseNvfp4ScaleColsOProj);
            meta_host[lo.o_proj.weight_scale_2_idx] = read_f32_scalar(
                dir, shards, p + "self_attn.o_proj.weight_scale_2", opts.validate_scales);

            // Fused gate_up = [gate(19968), up(19968)] x [6656].
            push_h2d_tensor(h2d_items, dir, p + "mlp.gate_proj.weight",
                            nvfp4_data_ptr + lo.mlp_gate_up.data,
                            kMuseIntermediate * kMuseNvfp4PackedHidden);
            push_h2d_tensor(h2d_items, dir, p + "mlp.up_proj.weight",
                            nvfp4_data_ptr + lo.mlp_gate_up.data +
                                kMuseIntermediate * kMuseNvfp4PackedHidden,
                            kMuseIntermediate * kMuseNvfp4PackedHidden);
            push_h2d_tensor(h2d_items, dir, p + "mlp.gate_proj.weight_scale",
                            fp8_scale_ptr + lo.mlp_gate_up.scale,
                            kMuseIntermediate * kMuseNvfp4ScaleColsHidden);
            push_h2d_tensor(h2d_items, dir, p + "mlp.up_proj.weight_scale",
                            fp8_scale_ptr + lo.mlp_gate_up.scale +
                                kMuseIntermediate * kMuseNvfp4ScaleColsHidden,
                            kMuseIntermediate * kMuseNvfp4ScaleColsHidden);
            meta_host[lo.mlp_gate_up.weight_scale_2_idx] = read_and_check_fused_scalar(
                dir, shards,
                {p + "mlp.gate_proj.weight_scale_2", p + "mlp.up_proj.weight_scale_2"},
                opts.validate_scales, opts.require_fused_scale_match);
            meta_host[lo.mlp_gate_up.input_scale_idx] = read_and_check_fused_scalar(
                dir, shards,
                {p + "mlp.gate_proj.input_scale", p + "mlp.up_proj.input_scale"},
                opts.validate_scales, opts.require_fused_scale_match);

            // down_proj [6656, 19968].
            push_h2d_tensor(h2d_items, dir, p + "mlp.down_proj.weight",
                            nvfp4_data_ptr + lo.mlp_down.data,
                            kMuseHidden * kMuseNvfp4PackedDownProj);
            push_h2d_tensor(h2d_items, dir, p + "mlp.down_proj.weight_scale",
                            fp8_scale_ptr + lo.mlp_down.scale,
                            kMuseHidden * kMuseNvfp4ScaleColsDownProj);
            meta_host[lo.mlp_down.weight_scale_2_idx] = read_f32_scalar(
                dir, shards, p + "mlp.down_proj.weight_scale_2", opts.validate_scales);
            meta_host[lo.mlp_down.input_scale_idx] = read_f32_scalar(
                dir, shards, p + "mlp.down_proj.input_scale", opts.validate_scales);

            // 4 BF16 RMSNorms.
            stage_bf16_tensor(bf16_host, lo.input_layernorm, dir, shards,
                              p + "input_layernorm.weight",
                              kMuseHidden * sizeof(uint16_t), opts.validate_bf16);
            stage_bf16_tensor(bf16_host, lo.post_attention_layernorm, dir, shards,
                              p + "post_attention_layernorm.weight",
                              kMuseHidden * sizeof(uint16_t), opts.validate_bf16);
            stage_bf16_tensor(bf16_host, lo.pre_feedforward_layernorm, dir, shards,
                              p + "pre_feedforward_layernorm.weight",
                              kMuseHidden * sizeof(uint16_t), opts.validate_bf16);
            stage_bf16_tensor(bf16_host, lo.post_feedforward_layernorm, dir, shards,
                              p + "post_feedforward_layernorm.weight",
                              kMuseHidden * sizeof(uint16_t), opts.validate_bf16);
        }

        // High-bandwidth THP pinned streaming H2D for all NVFP4 weights & FP8 linear scales.
        const FastH2DStats h2d_stats =
            stream_shards_to_device(shards, h2d_items, make_fast_h2d_options(opts));

        // Single batched copy for BF16 norms + FP32 scalar metadata.
        Q4_CHECK(cudaMemcpyAsync(bf16_norm_ptr, bf16_host.data(), bf16_host.size(),
                                 cudaMemcpyHostToDevice, aux_stream.get()));
        Q4_CHECK(cudaMemcpyAsync(fp32_meta_ptr, meta_host.data(),
                                 meta_host.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, aux_stream.get()));
        aux_stream.synchronize();

        profile_.loaded_bytes =
            h2d_stats.total_bytes + bf16_host.size() + meta_host.size() * sizeof(float);
    } // Include shard pool teardown honestly inside h2d_ms / total_ms.
    profile_.h2d_ms = phase_timer.lap_ms();

    // Fast on-GPU Blackwell 128x4 SF scale-factor swizzle asynchronously on aux_stream.
    if (opts.swizzle_mode != MuseScaleSwizzleMode::None) {
        for (size_t l = 0; l < kMuseLayers; ++l) {
            const auto& lo = layout_.layers[l];
            swizzle_nvfp4_weight(lo.qkvg_proj, fp8_scale_ptr, aux_stream.get());
            swizzle_nvfp4_weight(lo.o_proj, fp8_scale_ptr, aux_stream.get());
            swizzle_nvfp4_weight(lo.mlp_gate_up, fp8_scale_ptr, aux_stream.get());
            swizzle_nvfp4_weight(lo.mlp_down, fp8_scale_ptr, aux_stream.get());
        }
        aux_stream.synchronize();
    }
    profile_.swizzle_ms = phase_timer.lap_ms();

    // Populate structured device pointer views.
    embed_tokens_ = bind_nvfp4_weight(
        layout_.embed_tokens, nvfp4_data_ptr, fp8_scale_ptr, fp32_meta_ptr, meta_host);
    lm_head_ = bind_nvfp4_weight(
        layout_.lm_head, nvfp4_data_ptr, fp8_scale_ptr, fp32_meta_ptr, meta_host);
    final_norm_ = reinterpret_cast<const q4::BF16*>(bf16_norm_ptr + layout_.final_norm);

    for (size_t l = 0; l < kMuseLayers; ++l) {
        const auto& lo = layout_.layers[l];
        auto& lw = layers_[l];
        lw.layer_index = l;
        lw.is_global_layer = is_muse_global_layer(l);
        lw.is_local_layer = is_muse_local_layer(l);
        lw.local_layer_idx = muse_local_layer_index(l);
        lw.global_layer_idx = muse_global_layer_index(l);

        lw.qkv_gate = bind_nvfp4_weight(
            lo.qkvg_proj, nvfp4_data_ptr, fp8_scale_ptr, fp32_meta_ptr, meta_host);
        lw.q_proj = lw.qkv_gate.slice_rows(0u, kMuseQRows);
        lw.k_proj = lw.qkv_gate.slice_rows(kMuseQRows, kMuseKvRows);
        lw.v_proj = lw.qkv_gate.slice_rows(kMuseQRows + kMuseKvRows, kMuseKvRows);
        lw.gate_proj = lw.qkv_gate.slice_rows(kMuseQRows + 2u * kMuseKvRows, kMuseGateRows);

        lw.o_proj = bind_nvfp4_weight(
            lo.o_proj, nvfp4_data_ptr, fp8_scale_ptr, fp32_meta_ptr, meta_host);

        lw.gate_up = bind_nvfp4_weight(
            lo.mlp_gate_up, nvfp4_data_ptr, fp8_scale_ptr, fp32_meta_ptr, meta_host);
        lw.mlp_gate_proj = lw.gate_up.slice_rows(0u, kMuseIntermediate);
        lw.mlp_up_proj = lw.gate_up.slice_rows(kMuseIntermediate, kMuseIntermediate);

        lw.down_proj = bind_nvfp4_weight(
            lo.mlp_down, nvfp4_data_ptr, fp8_scale_ptr, fp32_meta_ptr, meta_host);

        lw.input_layernorm =
            reinterpret_cast<const q4::BF16*>(bf16_norm_ptr + lo.input_layernorm);
        lw.post_attention_layernorm =
            reinterpret_cast<const q4::BF16*>(bf16_norm_ptr + lo.post_attention_layernorm);
        lw.pre_feedforward_layernorm =
            reinterpret_cast<const q4::BF16*>(bf16_norm_ptr + lo.pre_feedforward_layernorm);
        lw.post_feedforward_layernorm =
            reinterpret_cast<const q4::BF16*>(bf16_norm_ptr + lo.post_feedforward_layernorm);
    }

    profile_.total_ms = index_scan_ms + total_timer.elapsed_ms();
}

// ----------------------------------------------------------------------------
// MuseDFlash2Weights
// ----------------------------------------------------------------------------

MuseDFlash2Weights::MuseDFlash2Weights(const std::filesystem::path& model_dir,
                                       const MuseLoadOptions& opts) {
    const SafetensorsDirectory dir = SafetensorsDirectory::open(
        model_dir, std::min<size_t>(std::max<size_t>(1u, opts.num_threads), 4u));
    load_from_directory(dir, opts, dir.scan_ms());
}

MuseDFlash2Weights::MuseDFlash2Weights(const SafetensorsDirectory& dir,
                                       const MuseLoadOptions& opts) {
    load_from_directory(dir, opts, dir.scan_ms());
}

MuseDFlash2Weights::~MuseDFlash2Weights() = default;

MuseDFlash2Weights::MuseDFlash2Weights(MuseDFlash2Weights&& other) noexcept
    : validation_(other.validation_),
      budget_(other.budget_),
      layout_(other.layout_),
      profile_(other.profile_),
      nvfp4_data_pool_(std::move(other.nvfp4_data_pool_)),
      fp8_scale_pool_(std::move(other.fp8_scale_pool_)),
      bf16_pool_(std::move(other.bf16_pool_)),
      fp32_meta_pool_(std::move(other.fp32_meta_pool_)),
      fc_(std::exchange(other.fc_, MuseNvfp4Weight{})),
      hidden_norm_(std::exchange(other.hidden_norm_, nullptr)),
      norm_(std::exchange(other.norm_, nullptr)),
      selector_hidden_proj_(std::exchange(other.selector_hidden_proj_, nullptr)),
      selector_pred_codebook_(std::exchange(other.selector_pred_codebook_, nullptr)),
      selector_succ_codebook_(std::exchange(other.selector_succ_codebook_, nullptr)),
      layers_(other.layers_) {
    other.layers_.fill(MuseDFlash2LayerWeights{});
}

MuseDFlash2Weights& MuseDFlash2Weights::operator=(MuseDFlash2Weights&& other) noexcept {
    if (this != &other) {
        validation_ = other.validation_;
        budget_ = other.budget_;
        layout_ = other.layout_;
        profile_ = other.profile_;
        nvfp4_data_pool_ = std::move(other.nvfp4_data_pool_);
        fp8_scale_pool_ = std::move(other.fp8_scale_pool_);
        bf16_pool_ = std::move(other.bf16_pool_);
        fp32_meta_pool_ = std::move(other.fp32_meta_pool_);
        fc_ = std::exchange(other.fc_, MuseNvfp4Weight{});
        hidden_norm_ = std::exchange(other.hidden_norm_, nullptr);
        norm_ = std::exchange(other.norm_, nullptr);
        selector_hidden_proj_ = std::exchange(other.selector_hidden_proj_, nullptr);
        selector_pred_codebook_ = std::exchange(other.selector_pred_codebook_, nullptr);
        selector_succ_codebook_ = std::exchange(other.selector_succ_codebook_, nullptr);
        layers_ = other.layers_;
        other.layers_.fill(MuseDFlash2LayerWeights{});
    }
    return *this;
}

void MuseDFlash2Weights::load_from_directory(const SafetensorsDirectory& dir,
                                             const MuseLoadOptions& opts,
                                             double index_scan_ms) {
    StartupTimer total_timer;
    StartupTimer phase_timer;

    profile_ = MuseLoadProfile{};
    profile_.index_scan_ms = index_scan_ms;

    validation_ = validate_muse_dflash2_checkpoint(dir);
    profile_.validate_ms = phase_timer.lap_ms();

    layout_ = plan_muse_dflash2_weight_pools(opts.swizzle_mode, kArenaAlignment);
    budget_ = calculate_muse_dflash2_weight_budget(opts);

    // 4 contiguous 256B-aligned RAII device pools (exact 4 device allocations).
    nvfp4_data_pool_.allocate(layout_.nvfp4_data_bytes);
    fp8_scale_pool_.allocate(layout_.fp8_scale_pool_bytes);
    bf16_pool_.allocate(layout_.bf16_bytes);
    fp32_meta_pool_.allocate(layout_.fp32_meta_bytes / sizeof(float));
    profile_.cuda_malloc_count = 4u;
    profile_.vram_pool_bytes = budget_.total_vram_weights_bytes();
    profile_.pool_alloc_ms = phase_timer.lap_ms();

    std::byte* nvfp4_data_ptr = nvfp4_data_pool_.data();
    std::byte* fp8_scale_ptr = fp8_scale_pool_.data();
    std::byte* bf16_ptr = bf16_pool_.data();
    float* fp32_meta_ptr = fp32_meta_pool_.data();

    std::vector<float> meta_host(layout_.fp32_meta_count, 0.0f);
    CudaStream aux_stream = CudaStream::create();
    {
        MmapShardPool shards(dir.shard_paths(), opts.enable_readahead, /*use_mmap=*/!opts.use_pread);

        std::vector<H2DTransferItem> h2d_items;
        h2d_items.reserve(160u);
        std::vector<std::byte> bf16_check_buf;

        auto push_bf16_h2d = [&](std::string_view name, size_t dst_off, size_t elems) {
            const size_t nbytes = elems * sizeof(uint16_t);
            const SafetensorsTensorEntry* entry = dir.find(name);
            if (entry == nullptr || entry->nbytes != nbytes) {
                throw std::runtime_error("DFlash2 BF16 H2D mismatch: " + std::string(name));
            }
            if (opts.validate_bf16) {
                if (shards.is_mapped(entry->shard_index)) {
                    check_bf16_span_finite(
                        shards.span_at(entry->shard_index, entry->file_offset, nbytes), name);
                } else {
                    bf16_check_buf.resize(nbytes);
                    shards.copy_slice(entry->shard_index, entry->file_offset, bf16_check_buf, false);
                    check_bf16_span_finite(bf16_check_buf, name);
                }
            }
            h2d_items.push_back(H2DTransferItem{
                entry->shard_index, entry->file_offset, nbytes, bf16_ptr + dst_off});
        };

        // Top-level fc, norms, candidate_selector.
        push_h2d_tensor(h2d_items, dir, "fc.weight",
                        nvfp4_data_ptr + layout_.fc.data,
                        kMuseDFlash2Hidden * kMuseDFlash2FcPackedCols);
        push_h2d_tensor(h2d_items, dir, "fc.weight_scale",
                        fp8_scale_ptr + layout_.fc.scale,
                        kMuseDFlash2Hidden * kMuseDFlash2FcScaleCols);
        meta_host[layout_.fc.weight_scale_2_idx] =
            read_f32_scalar(dir, shards, "fc.weight_scale_2", opts.validate_scales);

        push_bf16_h2d("hidden_norm.weight", layout_.hidden_norm, kMuseDFlash2Hidden);
        push_bf16_h2d("norm.weight", layout_.norm, kMuseDFlash2Hidden);
        push_bf16_h2d("candidate_selector.hidden_projection.weight",
                      layout_.selector_hidden_proj,
                      kMuseDFlash2SelectorRank * kMuseDFlash2Hidden);
        push_bf16_h2d("candidate_selector.predecessor_codebook",
                      layout_.selector_pred_codebook,
                      kMuseDFlash2Vocab * kMuseDFlash2SelectorRank);
        push_bf16_h2d("candidate_selector.successor_codebook",
                      layout_.selector_succ_codebook,
                      kMuseDFlash2Vocab * kMuseDFlash2SelectorRank);

        // 5 draft layers.
        for (size_t l = 0; l < kMuseDFlash2Layers; ++l) {
            const std::string p = dflash2_layer_prefix(l);
            const auto& lo = layout_.layers[l];

            // Fused qkv = [q(4096), k(1024), v(1024)] x [6656].
            size_t row_off = 0u;
            const std::array<std::pair<const char*, size_t>, 3> qkv_parts = {{
                {"self_attn.q_proj", kMuseDFlash2QRows},
                {"self_attn.k_proj", kMuseDFlash2KvRows},
                {"self_attn.v_proj", kMuseDFlash2KvRows},
            }};
            for (const auto& [sub, nrows] : qkv_parts) {
                push_h2d_tensor(h2d_items, dir, p + sub + ".weight",
                                nvfp4_data_ptr + lo.qkv_proj.data +
                                    row_off * kMuseNvfp4PackedHidden,
                                nrows * kMuseNvfp4PackedHidden);
                push_h2d_tensor(h2d_items, dir, p + sub + ".weight_scale",
                                fp8_scale_ptr + lo.qkv_proj.scale +
                                    row_off * kMuseNvfp4ScaleColsHidden,
                                nrows * kMuseNvfp4ScaleColsHidden);
                row_off += nrows;
            }
            meta_host[lo.qkv_proj.weight_scale_2_idx] = read_and_check_fused_scalar(
                dir, shards,
                {p + "self_attn.q_proj.weight_scale_2",
                 p + "self_attn.k_proj.weight_scale_2",
                 p + "self_attn.v_proj.weight_scale_2"},
                opts.validate_scales, opts.require_fused_scale_match);

            // o_proj [6656, 4096].
            push_h2d_tensor(h2d_items, dir, p + "self_attn.o_proj.weight",
                            nvfp4_data_ptr + lo.o_proj.data,
                            kMuseDFlash2Hidden * kMuseNvfp4PackedOProj);
            push_h2d_tensor(h2d_items, dir, p + "self_attn.o_proj.weight_scale",
                            fp8_scale_ptr + lo.o_proj.scale,
                            kMuseDFlash2Hidden * kMuseNvfp4ScaleColsOProj);
            meta_host[lo.o_proj.weight_scale_2_idx] = read_f32_scalar(
                dir, shards, p + "self_attn.o_proj.weight_scale_2", opts.validate_scales);

            // Fused gate_up [39936, 6656].
            push_h2d_tensor(h2d_items, dir, p + "mlp.gate_proj.weight",
                            nvfp4_data_ptr + lo.mlp_gate_up.data,
                            kMuseDFlash2Intermediate * kMuseNvfp4PackedHidden);
            push_h2d_tensor(h2d_items, dir, p + "mlp.up_proj.weight",
                            nvfp4_data_ptr + lo.mlp_gate_up.data +
                                kMuseDFlash2Intermediate * kMuseNvfp4PackedHidden,
                            kMuseDFlash2Intermediate * kMuseNvfp4PackedHidden);
            push_h2d_tensor(h2d_items, dir, p + "mlp.gate_proj.weight_scale",
                            fp8_scale_ptr + lo.mlp_gate_up.scale,
                            kMuseDFlash2Intermediate * kMuseNvfp4ScaleColsHidden);
            push_h2d_tensor(h2d_items, dir, p + "mlp.up_proj.weight_scale",
                            fp8_scale_ptr + lo.mlp_gate_up.scale +
                                kMuseDFlash2Intermediate * kMuseNvfp4ScaleColsHidden,
                            kMuseDFlash2Intermediate * kMuseNvfp4ScaleColsHidden);
            meta_host[lo.mlp_gate_up.weight_scale_2_idx] = read_and_check_fused_scalar(
                dir, shards,
                {p + "mlp.gate_proj.weight_scale_2", p + "mlp.up_proj.weight_scale_2"},
                opts.validate_scales, opts.require_fused_scale_match);

            // down_proj [6656, 19968].
            push_h2d_tensor(h2d_items, dir, p + "mlp.down_proj.weight",
                            nvfp4_data_ptr + lo.mlp_down.data,
                            kMuseDFlash2Hidden * kMuseNvfp4PackedDownProj);
            push_h2d_tensor(h2d_items, dir, p + "mlp.down_proj.weight_scale",
                            fp8_scale_ptr + lo.mlp_down.scale,
                            kMuseDFlash2Hidden * kMuseNvfp4ScaleColsDownProj);
            meta_host[lo.mlp_down.weight_scale_2_idx] = read_f32_scalar(
                dir, shards, p + "mlp.down_proj.weight_scale_2", opts.validate_scales);

            // BF16 norms & dynamic convs.
            push_bf16_h2d(p + "input_layernorm.weight", lo.input_layernorm, kMuseDFlash2Hidden);
            push_bf16_h2d(p + "post_attention_layernorm.weight",
                          lo.post_attention_layernorm, kMuseDFlash2Hidden);
            push_bf16_h2d(p + "self_attn.q_norm.weight", lo.q_norm, kMuseDFlash2HeadDim);
            push_bf16_h2d(p + "self_attn.k_norm.weight", lo.k_norm, kMuseDFlash2HeadDim);
            push_bf16_h2d(p + "attention_conv.base_kernel",
                          lo.attn_conv_base, kMuseDFlash2ConvBaseElems);
            push_bf16_h2d(p + "attention_conv.kernel_projection.weight",
                          lo.attn_conv_proj, kMuseDFlash2ConvProjRows * kMuseDFlash2Hidden);
            push_bf16_h2d(p + "mlp_conv.base_kernel",
                          lo.mlp_conv_base, kMuseDFlash2ConvBaseElems);
            push_bf16_h2d(p + "mlp_conv.kernel_projection.weight",
                          lo.mlp_conv_proj, kMuseDFlash2ConvProjRows * kMuseDFlash2Hidden);
        }

        // Stream ALL 1.87 GB directly via THP pinned hugepage ring.
        const FastH2DStats h2d_stats =
            stream_shards_to_device(shards, h2d_items, make_fast_h2d_options(opts));

        Q4_CHECK(cudaMemcpyAsync(fp32_meta_ptr, meta_host.data(),
                                 meta_host.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, aux_stream.get()));
        aux_stream.synchronize();

        profile_.loaded_bytes = h2d_stats.total_bytes + meta_host.size() * sizeof(float);
    } // Include shard pool teardown honestly inside h2d_ms / total_ms.
    profile_.h2d_ms = phase_timer.lap_ms();

    // On-GPU Blackwell 128x4 SF scale-factor swizzle.
    if (opts.swizzle_mode != MuseScaleSwizzleMode::None) {
        swizzle_nvfp4_weight(layout_.fc, fp8_scale_ptr, aux_stream.get());
        for (size_t l = 0; l < kMuseDFlash2Layers; ++l) {
            const auto& lo = layout_.layers[l];
            swizzle_nvfp4_weight(lo.qkv_proj, fp8_scale_ptr, aux_stream.get());
            swizzle_nvfp4_weight(lo.o_proj, fp8_scale_ptr, aux_stream.get());
            swizzle_nvfp4_weight(lo.mlp_gate_up, fp8_scale_ptr, aux_stream.get());
            swizzle_nvfp4_weight(lo.mlp_down, fp8_scale_ptr, aux_stream.get());
        }
        aux_stream.synchronize();
    }
    profile_.swizzle_ms = phase_timer.lap_ms();

    // Populate structured device pointer views.
    fc_ = bind_nvfp4_weight(
        layout_.fc, nvfp4_data_ptr, fp8_scale_ptr, fp32_meta_ptr, meta_host);
    hidden_norm_ = reinterpret_cast<const q4::BF16*>(bf16_ptr + layout_.hidden_norm);
    norm_ = reinterpret_cast<const q4::BF16*>(bf16_ptr + layout_.norm);
    selector_hidden_proj_ =
        reinterpret_cast<const q4::BF16*>(bf16_ptr + layout_.selector_hidden_proj);
    selector_pred_codebook_ =
        reinterpret_cast<const q4::BF16*>(bf16_ptr + layout_.selector_pred_codebook);
    selector_succ_codebook_ =
        reinterpret_cast<const q4::BF16*>(bf16_ptr + layout_.selector_succ_codebook);

    for (size_t l = 0; l < kMuseDFlash2Layers; ++l) {
        const auto& lo = layout_.layers[l];
        auto& lw = layers_[l];
        lw.layer_index = l;

        lw.qkv_proj = bind_nvfp4_weight(
            lo.qkv_proj, nvfp4_data_ptr, fp8_scale_ptr, fp32_meta_ptr, meta_host);
        lw.q_proj = lw.qkv_proj.slice_rows(0u, kMuseDFlash2QRows);
        lw.kv_proj = lw.qkv_proj.slice_rows(kMuseDFlash2QRows, kMuseDFlash2KvFusedRows);
        lw.k_proj = lw.qkv_proj.slice_rows(kMuseDFlash2QRows, kMuseDFlash2KvRows);
        lw.v_proj = lw.qkv_proj.slice_rows(
            kMuseDFlash2QRows + kMuseDFlash2KvRows, kMuseDFlash2KvRows);

        lw.o_proj = bind_nvfp4_weight(
            lo.o_proj, nvfp4_data_ptr, fp8_scale_ptr, fp32_meta_ptr, meta_host);

        lw.mlp_gate_up_proj = bind_nvfp4_weight(
            lo.mlp_gate_up, nvfp4_data_ptr, fp8_scale_ptr, fp32_meta_ptr, meta_host);
        lw.mlp_gate_proj = lw.mlp_gate_up_proj.slice_rows(0u, kMuseDFlash2Intermediate);
        lw.mlp_up_proj = lw.mlp_gate_up_proj.slice_rows(
            kMuseDFlash2Intermediate, kMuseDFlash2Intermediate);

        lw.mlp_down_proj = bind_nvfp4_weight(
            lo.mlp_down, nvfp4_data_ptr, fp8_scale_ptr, fp32_meta_ptr, meta_host);

        lw.input_layernorm =
            reinterpret_cast<const q4::BF16*>(bf16_ptr + lo.input_layernorm);
        lw.post_attention_layernorm =
            reinterpret_cast<const q4::BF16*>(bf16_ptr + lo.post_attention_layernorm);
        lw.q_norm = reinterpret_cast<const q4::BF16*>(bf16_ptr + lo.q_norm);
        lw.k_norm = reinterpret_cast<const q4::BF16*>(bf16_ptr + lo.k_norm);
        lw.attn_conv_base =
            reinterpret_cast<const q4::BF16*>(bf16_ptr + lo.attn_conv_base);
        lw.attn_conv_proj =
            reinterpret_cast<const q4::BF16*>(bf16_ptr + lo.attn_conv_proj);
        lw.mlp_conv_base =
            reinterpret_cast<const q4::BF16*>(bf16_ptr + lo.mlp_conv_base);
        lw.mlp_conv_proj =
            reinterpret_cast<const q4::BF16*>(bf16_ptr + lo.mlp_conv_proj);
    }

    profile_.total_ms = index_scan_ms + total_timer.elapsed_ms();
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
