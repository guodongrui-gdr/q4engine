#include "engine/models/muse/weights.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace {

using namespace q4::engine;

void check_cuda(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error at line ") + std::to_string(line) +
                                 " (" + expr + "): " + cudaGetErrorString(err));
    }
}

#define CHECK_CUDA(x) check_cuda((x), #x, __LINE__)

void require(bool ok, const std::string& msg) {
    if (!ok) {
        throw std::runtime_error("TEST FAILED: " + msg);
    }
}

void require_ptr_aligned_256(const void* p, const std::string& label) {
    require(p != nullptr, label + " pointer is null");
    const auto addr = reinterpret_cast<std::uintptr_t>(p);
    require((addr % kArenaAlignment) == 0,
            label + " pointer not 256B aligned: 0x" + std::to_string(addr));
}

void print_profile(const std::string& label, const MuseLoadProfile& prof) {
    std::cout << "[PROFILE] " << label
              << " index_scan_ms=" << std::fixed << std::setprecision(2) << prof.index_scan_ms
              << " validate_ms=" << prof.validate_ms
              << " pool_alloc_ms=" << prof.pool_alloc_ms
              << " h2d_ms=" << prof.h2d_ms
              << " swizzle_ms=" << prof.swizzle_ms
              << " total_ms=" << prof.total_ms
              << " loaded_bytes=" << prof.loaded_bytes
              << " vram_pool_bytes=" << prof.vram_pool_bytes
              << " cuda_mallocs=" << prof.cuda_malloc_count
              << " bw_gbps=" << prof.effective_gb_per_sec()
              << "\n";
}

std::vector<uint8_t> make_test_scales(size_t rows, size_t cols) {
    std::vector<uint8_t> buf(rows * cols);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            uint8_t v = static_cast<uint8_t>((r * 37u + c * 131u + (r >> 3u) * 17u + 1u) & 0xFFu);
            if (v == 0x00u || v == 0xA5u) {
                v = static_cast<uint8_t>(v + 1u);
            }
            buf[r * cols + c] = v;
        }
    }
    return buf;
}

void check_gpu_swizzle_shape(size_t rows, size_t scale_cols) {
    const size_t lin_bytes = rows * scale_cols;
    const size_t swz_bytes = muse_sf_swizzled_bytes(rows, scale_cols);

    const std::vector<uint8_t> h_lin = make_test_scales(rows, scale_cols);
    std::vector<uint8_t> h_ref(swz_bytes, 0xA5u);
    swizzle_nvfp4_scales_128x4_cpu(h_lin.data(), h_ref.data(), rows, scale_cols);

    uint8_t* d_lin = nullptr;
    uint8_t* d_swz = nullptr;
    CHECK_CUDA(cudaMalloc(&d_lin, lin_bytes));
    CHECK_CUDA(cudaMalloc(&d_swz, swz_bytes));
    CHECK_CUDA(cudaMemcpy(d_lin, h_lin.data(), lin_bytes, cudaMemcpyHostToDevice));
    // Pre-fill with 0xA5 so GPU kernel must explicitly zero all out-of-bounds lanes.
    CHECK_CUDA(cudaMemset(d_swz, 0xA5, swz_bytes));

    launch_swizzle_nvfp4_scales_128x4(d_lin, d_swz, rows, scale_cols, nullptr);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> h_gpu(swz_bytes, 0x5Au);
    CHECK_CUDA(cudaMemcpy(h_gpu.data(), d_swz, swz_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_lin));
    CHECK_CUDA(cudaFree(d_swz));

    if (std::memcmp(h_gpu.data(), h_ref.data(), swz_bytes) != 0) {
        for (size_t i = 0; i < swz_bytes; ++i) {
            if (h_gpu[i] != h_ref[i]) {
                throw std::runtime_error(
                    "GPU swizzle mismatch for [" + std::to_string(rows) + "," +
                    std::to_string(scale_cols) + "] at byte " + std::to_string(i) +
                    " gpu=" + std::to_string(h_gpu[i]) + " ref=" + std::to_string(h_ref[i]));
            }
        }
    }
}

void test_gpu_swizzle_kernel() {
    check_gpu_swizzle_shape(128, 4);
    check_gpu_swizzle_shape(8704, 416);
    check_gpu_swizzle_shape(6656, 1248);
    check_gpu_swizzle_shape(195, 13);
    std::cout << "[PASS] gpu_swizzle_kernel (4 shapes bit-exact)\n";
}

void check_subview_exact(const MuseNvfp4Weight& parent,
                         const MuseNvfp4Weight& sub,
                         size_t row_offset,
                         size_t sub_rows,
                         const std::string& label) {
    require(sub.rows == sub_rows, label + " rows mismatch");
    require(sub.cols == parent.cols, label + " cols mismatch");
    const size_t packed_cols = parent.cols / 2u;
    const size_t scale_cols = parent.cols / kMuseNvfp4BlockSize;
    const size_t padded_scale_cols = muse_sf_padded_cols(scale_cols);
    require(sub.data == parent.data + row_offset * packed_cols,
            label + " data pointer offset mismatch");
    require(sub.scale == parent.scale + row_offset * scale_cols,
            label + " scale pointer offset mismatch");
    if (parent.scale_swizzled != nullptr) {
        require(sub.scale_swizzled == parent.scale_swizzled + row_offset * padded_scale_cols,
                label + " scale_swizzled pointer offset mismatch");
    } else {
        require(sub.scale_swizzled == nullptr, label + " expected null scale_swizzled");
    }
    require(sub.weight_scale_2_dev == parent.weight_scale_2_dev,
            label + " weight_scale_2_dev mismatch");
    require(sub.input_scale_dev == parent.input_scale_dev,
            label + " input_scale_dev mismatch");
    require_ptr_aligned_256(sub.data, label + ".data");
    require_ptr_aligned_256(sub.scale, label + ".scale");
    if (sub.scale_swizzled != nullptr) {
        require_ptr_aligned_256(sub.scale_swizzled, label + ".scale_swizzled");
    }
}

void check_device_bytes_eq(const void* dev_ptr,
                           std::span<const std::byte> expected,
                           const std::string& label) {
    require(dev_ptr != nullptr, label + " dev_ptr is null");
    std::vector<std::byte> host(expected.size());
    CHECK_CUDA(cudaMemcpy(host.data(), dev_ptr, expected.size(), cudaMemcpyDeviceToHost));
    require(std::memcmp(host.data(), expected.data(), expected.size()) == 0,
            label + " device bytes != safetensors bytes (size=" +
                std::to_string(expected.size()) + ")");
}

void check_device_f32_eq(const float* dev_ptr,
                         float host_copy,
                         const SafetensorsDirectory& dir,
                         const MmapShardPool& shards,
                         const std::string& tensor_name,
                         const std::string& label) {
    const auto* entry = dir.find(tensor_name);
    require(entry != nullptr, label + " missing tensor " + tensor_name);
    require(entry->nbytes == sizeof(float), label + " expected 4-byte F32 scalar");
    const auto raw = shards.span_at(entry->shard_index, entry->file_offset, sizeof(float));
    float expected = 0.0f;
    std::memcpy(&expected, raw.data(), sizeof(float));
    float dev_val = 0.0f;
    require(dev_ptr != nullptr, label + " dev_ptr is null");
    CHECK_CUDA(cudaMemcpy(&dev_val, dev_ptr, sizeof(float), cudaMemcpyDeviceToHost));
    require(std::isfinite(expected) && expected > 0.0f, label + " raw scale invalid");
    require(std::memcmp(&dev_val, &expected, sizeof(float)) == 0,
            label + " device F32 != raw safetensors");
    require(std::memcmp(&host_copy, &expected, sizeof(float)) == 0,
            label + " host F32 copy != raw safetensors");
}

void check_device_swizzled_vs_cpu(const MuseNvfp4Weight& w,
                                  const std::string& label) {
    require(w.scale != nullptr && w.scale_swizzled != nullptr,
            label + " missing scale or scale_swizzled");
    const size_t scale_cols = w.cols / kMuseNvfp4BlockSize;
    const size_t lin_bytes = w.rows * scale_cols;
    const size_t swz_bytes = muse_sf_swizzled_bytes(w.rows, scale_cols);

    std::vector<uint8_t> h_lin(lin_bytes);
    std::vector<uint8_t> h_swz_gpu(swz_bytes);
    std::vector<uint8_t> h_swz_ref(swz_bytes, 0xA5u);

    CHECK_CUDA(cudaMemcpy(h_lin.data(), w.scale, lin_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_swz_gpu.data(), w.scale_swizzled, swz_bytes, cudaMemcpyDeviceToHost));
    swizzle_nvfp4_scales_128x4_cpu(h_lin.data(), h_swz_ref.data(), w.rows, scale_cols);
    require(std::memcmp(h_swz_gpu.data(), h_swz_ref.data(), swz_bytes) == 0,
            label + " GPU scale_swizzled != CPU reference swizzle");
}

void check_raw_nvfp4_slice(const MuseNvfp4Weight& w,
                           const SafetensorsDirectory& dir,
                           const MmapShardPool& shards,
                           const std::string& prefix,
                           bool check_input_scale,
                           const std::string& label) {
    const auto* w_entry = dir.find(prefix + ".weight");
    const auto* s_entry = dir.find(prefix + ".weight_scale");
    require(w_entry != nullptr && s_entry != nullptr, label + " missing safetensors entry");
    require(w_entry->nbytes == w.rows * (w.cols / 2u), label + " weight byte size mismatch");
    require(s_entry->nbytes == w.rows * (w.cols / kMuseNvfp4BlockSize),
            label + " scale byte size mismatch");

    check_device_bytes_eq(w.data,
                          shards.span_at(w_entry->shard_index, w_entry->file_offset, w_entry->nbytes),
                          label + ".weight");
    check_device_bytes_eq(w.scale,
                          shards.span_at(s_entry->shard_index, s_entry->file_offset, s_entry->nbytes),
                          label + ".weight_scale");
    check_device_f32_eq(w.weight_scale_2_dev, w.weight_scale_2, dir, shards,
                        prefix + ".weight_scale_2", label + ".weight_scale_2");
    if (check_input_scale) {
        check_device_f32_eq(w.input_scale_dev, w.input_scale, dir, shards,
                            prefix + ".input_scale", label + ".input_scale");
    }
    if (w.scale_swizzled != nullptr) {
        check_device_swizzled_vs_cpu(w, label);
    }
}

void test_muse_main_weights_gpu(const std::filesystem::path& model_dir) {
    if (model_dir.empty() || !std::filesystem::exists(model_dir / "model.safetensors.index.json")) {
        std::cout << "[SKIP] muse_main_weights_gpu ("
                  << (model_dir.empty() ? std::string("Q4_MUSE_MODEL_DIR unset")
                                        : model_dir.string() + " absent")
                  << ")\n";
        return;
    }

    const auto dir = SafetensorsDirectory::open(model_dir);
    MmapShardPool shards(dir.shard_paths(), /*enable_readahead=*/true);
    MuseWeights weights(dir);

    const auto& prof = weights.load_profile();
    print_profile("MuseWeights", prof);

    require(prof.cuda_malloc_count == 4,
            "MuseWeights cuda_malloc_count == 4, got " + std::to_string(prof.cuda_malloc_count));
    require(prof.skipped_vision_tensors == 1159,
            "MuseWeights skipped_vision_tensors == 1159, got " +
                std::to_string(prof.skipped_vision_tensors));
    require(weights.validation().checked_tensors == kMuseExpectedTextTensorCount,
            "MuseWeights checked_tensors == 1619");
    require(weights.validation().skipped_vision_tensors == 1159,
            "MuseWeights validation skipped_vision_tensors == 1159");
    require(weights.validation().total_text_bytes() == kMuseExpectedRawTextBytes,
            "MuseWeights validation total_text_bytes == 15670316280");
    require(prof.total_ms < 10000.0,
            "MuseWeights cold-start SLA exceeded: " + std::to_string(prof.total_ms) + " ms");

    // Verify all pointers non-null and 256B aligned across top-level and all 52 layers.
    auto check_w_ptrs = [](const MuseNvfp4Weight& w, bool expect_swz, const std::string& label) {
        require_ptr_aligned_256(w.data, label + ".data");
        require_ptr_aligned_256(w.scale, label + ".scale");
        if (expect_swz) {
            require_ptr_aligned_256(w.scale_swizzled, label + ".scale_swizzled");
        }
        require(w.weight_scale_2_dev != nullptr, label + ".weight_scale_2_dev null");
        require(std::isfinite(w.weight_scale_2) && w.weight_scale_2 > 0.0f,
                label + ".weight_scale_2 invalid");
    };

    check_w_ptrs(weights.embed_tokens(), false, "embed_tokens");
    check_w_ptrs(weights.lm_head(), false, "lm_head");
    require_ptr_aligned_256(weights.final_norm(), "final_norm");

    for (size_t i = 0; i < kMuseLayers; ++i) {
        const auto& l = weights.layer(i);
        const std::string p = "L" + std::to_string(i);
        require(l.layer_index == i, p + " layer_index mismatch");
        require(l.is_global_layer == is_muse_global_layer(i), p + " is_global_layer mismatch");
        require(l.is_local_layer == is_muse_local_layer(i), p + " is_local_layer mismatch");
        require(l.global_layer_idx == muse_global_layer_index(i), p + " global_layer_idx");
        require(l.local_layer_idx == muse_local_layer_index(i), p + " local_layer_idx");

        check_w_ptrs(l.qkv_gate, true, p + ".qkv_gate");
        check_subview_exact(l.qkv_gate, l.q_proj, 0, kMuseQRows, p + ".q_proj");
        check_subview_exact(l.qkv_gate, l.k_proj, kMuseQRows, kMuseKvRows, p + ".k_proj");
        check_subview_exact(l.qkv_gate, l.v_proj, kMuseQRows + kMuseKvRows, kMuseKvRows,
                            p + ".v_proj");
        check_subview_exact(l.qkv_gate, l.gate_proj, kMuseQRows + 2u * kMuseKvRows, kMuseGateRows,
                            p + ".gate_proj");
        check_w_ptrs(l.o_proj, true, p + ".o_proj");

        check_w_ptrs(l.gate_up, true, p + ".gate_up");
        check_subview_exact(l.gate_up, l.mlp_gate_proj, 0, kMuseIntermediate, p + ".mlp_gate_proj");
        check_subview_exact(l.gate_up, l.mlp_up_proj, kMuseIntermediate, kMuseIntermediate,
                            p + ".mlp_up_proj");
        check_w_ptrs(l.down_proj, true, p + ".down_proj");

        require_ptr_aligned_256(l.input_layernorm, p + ".input_layernorm");
        require_ptr_aligned_256(l.post_attention_layernorm, p + ".post_attention_layernorm");
        require_ptr_aligned_256(l.pre_feedforward_layernorm, p + ".pre_feedforward_layernorm");
        require_ptr_aligned_256(l.post_feedforward_layernorm, p + ".post_feedforward_layernorm");
    }

    // Device byte spot-checks against raw MmapShardPool safetensors bytes.
    check_raw_nvfp4_slice(weights.embed_tokens(), dir, shards,
                          "model.language_model.embed_tokens", false, "embed_tokens");
    check_raw_nvfp4_slice(weights.lm_head(), dir, shards, "lm_head", false, "lm_head");
    {
        const auto* fn = dir.find("model.language_model.norm.weight");
        require(fn != nullptr && fn->nbytes == kMuseHidden * 2u, "final_norm entry");
        check_device_bytes_eq(weights.final_norm(),
                              shards.span_at(fn->shard_index, fn->file_offset, fn->nbytes),
                              "final_norm");
    }

    // Layer 0 qkv_gate slices + swizzled scales.
    {
        const auto& l0 = weights.layer(0);
        const std::string p0 = "model.language_model.layers.0.self_attn.";
        check_raw_nvfp4_slice(l0.q_proj, dir, shards, p0 + "q_proj", false, "L0.q_proj");
        check_raw_nvfp4_slice(l0.k_proj, dir, shards, p0 + "k_proj", false, "L0.k_proj");
        check_raw_nvfp4_slice(l0.v_proj, dir, shards, p0 + "v_proj", false, "L0.v_proj");
        check_raw_nvfp4_slice(l0.gate_proj, dir, shards, p0 + "gate_proj", false, "L0.gate_proj");
        check_device_swizzled_vs_cpu(l0.qkv_gate, "L0.qkv_gate");

        const std::string m0 = "model.language_model.layers.0.mlp.";
        check_raw_nvfp4_slice(l0.mlp_gate_proj, dir, shards, m0 + "gate_proj", true,
                              "L0.mlp_gate_proj");
        check_raw_nvfp4_slice(l0.mlp_up_proj, dir, shards, m0 + "up_proj", true,
                              "L0.mlp_up_proj");
        check_device_swizzled_vs_cpu(l0.gate_up, "L0.gate_up");
    }

    // Layer 51 down_proj + swizzled scale.
    {
        const auto& l51 = weights.layer(51);
        check_raw_nvfp4_slice(l51.down_proj, dir, shards,
                              "model.language_model.layers.51.mlp.down_proj", true,
                              "L51.down_proj");
    }

    std::cout << "[PASS] muse_main_weights_gpu (all 52 layers + byte/swizzle spot-checks)\n";
}

void test_muse_dflash2_weights_gpu(const std::filesystem::path& assistant_dir) {
    if (assistant_dir.empty() ||
        (!std::filesystem::exists(assistant_dir / "model.safetensors.index.json") &&
         !std::filesystem::exists(assistant_dir / "model.safetensors"))) {
        std::cout << "[SKIP] muse_dflash2_weights_gpu ("
                  << (assistant_dir.empty() ? std::string("Q4_MUSE_DFLASH2_MODEL_DIR unset")
                                            : assistant_dir.string() + " absent")
                  << ")\n";
        return;
    }

    const auto dir = SafetensorsDirectory::open(assistant_dir);
    MmapShardPool shards(dir.shard_paths(), /*enable_readahead=*/true);
    MuseDFlash2Weights weights(dir);

    const auto& prof = weights.load_profile();
    print_profile("MuseDFlash2Weights", prof);

    require(prof.cuda_malloc_count == 4,
            "MuseDFlash2Weights cuda_malloc_count == 4, got " +
                std::to_string(prof.cuda_malloc_count));
    require(prof.skipped_vision_tensors == 0,
            "MuseDFlash2Weights skipped_vision_tensors == 0");
    require(weights.validation().checked_tensors == kMuseDFlash2ExpectedTensorCount,
            "MuseDFlash2Weights checked_tensors == 153");
    require(prof.total_ms < 2000.0,
            "MuseDFlash2Weights load exceeded 2000ms: " + std::to_string(prof.total_ms) + " ms");

    auto check_w_ptrs = [](const MuseNvfp4Weight& w, const std::string& label) {
        require_ptr_aligned_256(w.data, label + ".data");
        require_ptr_aligned_256(w.scale, label + ".scale");
        require_ptr_aligned_256(w.scale_swizzled, label + ".scale_swizzled");
        require(w.weight_scale_2_dev != nullptr, label + ".weight_scale_2_dev null");
        require(std::isfinite(w.weight_scale_2) && w.weight_scale_2 > 0.0f,
                label + ".weight_scale_2 invalid");
    };

    check_w_ptrs(weights.fc(), "df2.fc");
    require_ptr_aligned_256(weights.hidden_norm(), "df2.hidden_norm");
    require_ptr_aligned_256(weights.norm(), "df2.norm");
    require_ptr_aligned_256(weights.selector_hidden_proj(), "df2.selector_hidden_proj");
    require_ptr_aligned_256(weights.selector_pred_codebook(), "df2.selector_pred_codebook");
    require_ptr_aligned_256(weights.selector_succ_codebook(), "df2.selector_succ_codebook");

    for (size_t i = 0; i < kMuseDFlash2Layers; ++i) {
        const auto& l = weights.layer(i);
        const std::string p = "DF2.L" + std::to_string(i);
        require(l.layer_index == i, p + " layer_index mismatch");

        check_w_ptrs(l.qkv_proj, p + ".qkv_proj");
        check_subview_exact(l.qkv_proj, l.q_proj, 0, kMuseDFlash2QRows, p + ".q_proj");
        check_subview_exact(l.qkv_proj, l.kv_proj, kMuseDFlash2QRows, kMuseDFlash2KvFusedRows,
                            p + ".kv_proj");
        check_subview_exact(l.qkv_proj, l.k_proj, kMuseDFlash2QRows, kMuseDFlash2KvRows,
                            p + ".k_proj");
        check_subview_exact(l.qkv_proj, l.v_proj, kMuseDFlash2QRows + kMuseDFlash2KvRows,
                            kMuseDFlash2KvRows, p + ".v_proj");
        check_w_ptrs(l.o_proj, p + ".o_proj");

        check_w_ptrs(l.mlp_gate_up_proj, p + ".mlp_gate_up_proj");
        check_subview_exact(l.mlp_gate_up_proj, l.mlp_gate_proj, 0, kMuseDFlash2Intermediate,
                            p + ".mlp_gate_proj");
        check_subview_exact(l.mlp_gate_up_proj, l.mlp_up_proj, kMuseDFlash2Intermediate,
                            kMuseDFlash2Intermediate, p + ".mlp_up_proj");
        check_w_ptrs(l.mlp_down_proj, p + ".mlp_down_proj");

        require_ptr_aligned_256(l.input_layernorm, p + ".input_layernorm");
        require_ptr_aligned_256(l.post_attention_layernorm, p + ".post_attention_layernorm");
        require_ptr_aligned_256(l.q_norm, p + ".q_norm");
        require_ptr_aligned_256(l.k_norm, p + ".k_norm");
        require_ptr_aligned_256(l.attn_conv_base, p + ".attn_conv_base");
        require_ptr_aligned_256(l.attn_conv_proj, p + ".attn_conv_proj");
        require_ptr_aligned_256(l.mlp_conv_base, p + ".mlp_conv_base");
        require_ptr_aligned_256(l.mlp_conv_proj, p + ".mlp_conv_proj");
    }

    // Device byte spot-checks against raw MmapShardPool safetensors bytes.
    check_raw_nvfp4_slice(weights.fc(), dir, shards, "fc", false, "df2.fc");
    {
        const auto* cb = dir.find("candidate_selector.predecessor_codebook");
        require(cb != nullptr && cb->nbytes == kMuseDFlash2Vocab * kMuseDFlash2SelectorRank * 2u,
                "selector_pred_codebook entry");
        check_device_bytes_eq(weights.selector_pred_codebook(),
                              shards.span_at(cb->shard_index, cb->file_offset, cb->nbytes),
                              "df2.selector_pred_codebook");
    }
    {
        const auto& l0 = weights.layer(0);
        check_raw_nvfp4_slice(l0.q_proj, dir, shards, "layers.0.self_attn.q_proj", false,
                              "df2.L0.q_proj");
        check_raw_nvfp4_slice(l0.k_proj, dir, shards, "layers.0.self_attn.k_proj", false,
                              "df2.L0.k_proj");
        check_raw_nvfp4_slice(l0.v_proj, dir, shards, "layers.0.self_attn.v_proj", false,
                              "df2.L0.v_proj");
        check_device_swizzled_vs_cpu(l0.qkv_proj, "df2.L0.qkv_proj");
        check_device_swizzled_vs_cpu(l0.kv_proj, "df2.L0.kv_proj");

        const auto* conv = dir.find("layers.0.attention_conv.base_kernel");
        require(conv != nullptr && conv->nbytes == kMuseDFlash2ConvBaseElems * 2u,
                "df2.L0.attn_conv_base entry");
        check_device_bytes_eq(l0.attn_conv_base,
                              shards.span_at(conv->shard_index, conv->file_offset, conv->nbytes),
                              "df2.L0.attn_conv_base");

        const auto* qn = dir.find("layers.0.self_attn.q_norm.weight");
        require(qn != nullptr && qn->nbytes == kMuseDFlash2HeadDim * 2u, "df2.L0.q_norm entry");
        check_device_bytes_eq(l0.q_norm,
                              shards.span_at(qn->shard_index, qn->file_offset, qn->nbytes),
                              "df2.L0.q_norm");
    }

    std::cout << "[PASS] muse_dflash2_weights_gpu (all 5 layers + byte/swizzle spot-checks)\n";
}

} // namespace

int main(int argc, char** argv) try {
    test_gpu_swizzle_kernel();

    std::filesystem::path main_dir;
    std::filesystem::path assistant_dir;
    if (argc >= 2 && argv[1][0] != '\0') {
        main_dir = argv[1];
    } else if (const char* env_main = std::getenv("Q4_MUSE_MODEL_DIR");
               env_main != nullptr && env_main[0] != '\0') {
        main_dir = env_main;
    }
    if (argc >= 3 && argv[2][0] != '\0') {
        assistant_dir = argv[2];
    } else if (const char* env_asst = std::getenv("Q4_MUSE_DFLASH2_MODEL_DIR");
               env_asst != nullptr && env_asst[0] != '\0') {
        assistant_dir = env_asst;
    }

    test_muse_main_weights_gpu(main_dir);
    test_muse_dflash2_weights_gpu(assistant_dir);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
