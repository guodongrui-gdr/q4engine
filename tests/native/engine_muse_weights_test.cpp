#include "engine/models/muse/weights.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace q4::engine;

void require(bool ok, const std::string& msg) {
    if (!ok) {
        throw q4::test::TestFailure("TEST FAILED: " + msg);
    }
}

void require_aligned_256(size_t off, const std::string& label) {
    require((off % kArenaAlignment) == 0,
            label + " not 256B aligned: offset=" + std::to_string(off));
}

struct Range {
    size_t start;
    size_t end;
    std::string label;
};

void push_range(std::vector<Range>& v, size_t start, size_t bytes, const std::string& label) {
    require(bytes > 0, label + " has zero byte size");
    require(start <= std::numeric_limits<size_t>::max() - bytes, label + " range overflow");
    v.push_back({start, start + bytes, label});
}

void check_disjoint_aligned(std::vector<Range>& ranges,
                            size_t pool_size,
                            const std::string& pool_name) {
    require(!ranges.empty(), pool_name + " has no ranges");
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
        return a.start < b.start || (a.start == b.start && a.end < b.end);
    });
    for (size_t i = 0; i < ranges.size(); ++i) {
        require_aligned_256(ranges[i].start, pool_name + ":" + ranges[i].label);
        require(ranges[i].end <= pool_size,
                pool_name + ":" + ranges[i].label + " exceeds pool (" +
                    std::to_string(ranges[i].end) + " > " + std::to_string(pool_size) + ")");
        if (i > 0) {
            require(ranges[i].start >= ranges[i - 1].end,
                    pool_name + " overlap between " + ranges[i - 1].label + " [" +
                        std::to_string(ranges[i - 1].start) + "," +
                        std::to_string(ranges[i - 1].end) + ") and " + ranges[i].label + " [" +
                        std::to_string(ranges[i].start) + "," + std::to_string(ranges[i].end) +
                        ")");
        }
    }
}

void test_architectural_constants_and_layer_bijection() {
    // Muse Glimmer 1.5 30B NVFP4 constants.
    require(kMuseLayers == 52, "kMuseLayers == 52");
    require(kMuseGlobalLayers == 13, "kMuseGlobalLayers == 13");
    require(kMuseLocalLayers == 39, "kMuseLocalLayers == 39");
    require(kMuseGlobalLayers + kMuseLocalLayers == kMuseLayers, "global + local == 52");
    require(kMuseVocab == 202048, "kMuseVocab == 202048");
    require(kMuseHidden == 6656, "kMuseHidden == 6656");
    require(kMuseIntermediate == 19968, "kMuseIntermediate == 19968");
    require(kMuseQHeads == 32, "kMuseQHeads == 32");
    require(kMuseKvHeads == 2, "kMuseKvHeads == 2");
    require(kMuseGqaGroup == 16, "kMuseGqaGroup == 16");
    require(kMuseHeadDim == 128, "kMuseHeadDim == 128");
    require(kMuseQRows == 4096, "kMuseQRows == 4096");
    require(kMuseKvRows == 256, "kMuseKvRows == 256");
    require(kMuseGateRows == 4096, "kMuseGateRows == 4096");
    require(kMuseQkvgRows == 8704, "kMuseQkvgRows == 8704");
    require(kMuseGateUpRows == 39936, "kMuseGateUpRows == 39936");
    require(kMuseNvfp4BlockSize == 16, "kMuseNvfp4BlockSize == 16");
    require(kMuseNvfp4PackedHidden == 3328, "kMuseNvfp4PackedHidden == 3328");
    require(kMuseNvfp4ScaleColsHidden == 416, "kMuseNvfp4ScaleColsHidden == 416");
    require(kMuseNvfp4PackedOProj == 2048, "kMuseNvfp4PackedOProj == 2048");
    require(kMuseNvfp4ScaleColsOProj == 256, "kMuseNvfp4ScaleColsOProj == 256");
    require(kMuseNvfp4PackedDownProj == 9984, "kMuseNvfp4PackedDownProj == 9984");
    require(kMuseNvfp4ScaleColsDownProj == 1248, "kMuseNvfp4ScaleColsDownProj == 1248");
    require(kMuseSlidingWindow == 2048, "kMuseSlidingWindow == 2048");
    require(kMuseMaxPositionEmbeddings == 1048576, "kMuseMaxPositionEmbeddings == 1048576");
    require(kMuseSfTileM == 128, "kMuseSfTileM == 128");
    require(kMuseSfTileK == 4, "kMuseSfTileK == 4");
    require(kMuseSfTileBytes == 512, "kMuseSfTileBytes == 512");
    require(std::fabs(kMuseRmsEps - 1.0e-5f) == 0.0f, "kMuseRmsEps");
    require(std::fabs(kMusePostNormEps - 1.0e-8f) == 0.0f, "kMusePostNormEps");
    require(std::fabs(kMuseRopeTheta - 500000.0f) == 0.0f, "kMuseRopeTheta");
    require(std::fabs(kMuseQkScaleFactor - 3.87f) == 0.0f, "kMuseQkScaleFactor");
    require(kMuseOutputMultiplier > 0.196f && kMuseOutputMultiplier < 0.197f,
            "kMuseOutputMultiplier");
    require(std::fabs(kMuseFinalLogitSoftcap - 20.0f) == 0.0f, "kMuseFinalLogitSoftcap");
    require(kMuseExpectedRawTextBytes == 15670316280ULL, "kMuseExpectedRawTextBytes");
    require(kMuseExpectedTextTensorCount == 1619, "kMuseExpectedTextTensorCount");

    // Muse DFlash2-16 assistant constants.
    require(kMuseDFlash2Layers == 5, "kMuseDFlash2Layers == 5");
    require(kMuseDFlash2TargetLayerCount == 5, "kMuseDFlash2TargetLayerCount == 5");
    require(kMuseDFlash2TargetLayerIds == std::array<size_t, 5>{1, 13, 25, 37, 49},
            "kMuseDFlash2TargetLayerIds");
    require(kMuseDFlash2Hidden == 6656, "kMuseDFlash2Hidden == 6656");
    require(kMuseDFlash2FcInDim == 33280, "kMuseDFlash2FcInDim == 33280");
    require(kMuseDFlash2FcPackedCols == 16640, "kMuseDFlash2FcPackedCols == 16640");
    require(kMuseDFlash2FcScaleCols == 2080, "kMuseDFlash2FcScaleCols == 2080");
    require(kMuseDFlash2Intermediate == 19968, "kMuseDFlash2Intermediate == 19968");
    require(kMuseDFlash2Vocab == 202048, "kMuseDFlash2Vocab == 202048");
    require(kMuseDFlash2QHeads == 32, "kMuseDFlash2QHeads == 32");
    require(kMuseDFlash2KvHeads == 8, "kMuseDFlash2KvHeads == 8");
    require(kMuseDFlash2GqaGroup == 4, "kMuseDFlash2GqaGroup == 4");
    require(kMuseDFlash2HeadDim == 128, "kMuseDFlash2HeadDim == 128");
    require(kMuseDFlash2QRows == 4096, "kMuseDFlash2QRows == 4096");
    require(kMuseDFlash2KvRows == 1024, "kMuseDFlash2KvRows == 1024");
    require(kMuseDFlash2KvFusedRows == 2048, "kMuseDFlash2KvFusedRows == 2048");
    require(kMuseDFlash2QkvRows == 6144, "kMuseDFlash2QkvRows == 6144");
    require(kMuseDFlash2GateUpRows == 39936, "kMuseDFlash2GateUpRows == 39936");
    require(kMuseDFlash2BlockSize == 16, "kMuseDFlash2BlockSize == 16");
    require(kMuseDFlash2MaxDraftLen == 15, "kMuseDFlash2MaxDraftLen == 15");
    require(kMuseDFlash2MaskTokenId == 201818, "kMuseDFlash2MaskTokenId == 201818");
    require(kMuseDFlash2SlidingWindow == 2048, "kMuseDFlash2SlidingWindow == 2048");
    require(kMuseDFlash2ConvKernelSize == 2, "kMuseDFlash2ConvKernelSize == 2");
    require(kMuseDFlash2ConvGroupSize == 16, "kMuseDFlash2ConvGroupSize == 16");
    require(kMuseDFlash2ConvGroups == 416, "kMuseDFlash2ConvGroups == 416");
    require(kMuseDFlash2ConvProjRows == 1664, "kMuseDFlash2ConvProjRows == 1664");
    require(kMuseDFlash2ConvBaseElems == 26624, "kMuseDFlash2ConvBaseElems == 26624");
    require(kMuseDFlash2SelectorRank == 256, "kMuseDFlash2SelectorRank == 256");
    require(kMuseDFlash2SelectorTopK == 16, "kMuseDFlash2SelectorTopK == 16");
    require(std::fabs(kMuseDFlash2RmsEps - 1.0e-5f) == 0.0f, "kMuseDFlash2RmsEps");
    require(std::fabs(kMuseDFlash2RopeTheta - 500000.0f) == 0.0f, "kMuseDFlash2RopeTheta");
    require(kMuseDFlash2ExpectedTensorCount == 153, "kMuseDFlash2ExpectedTensorCount");

    // Exact partition and bijection across all 52 layers.
    std::set<size_t> global_ids;
    std::set<size_t> local_ids;
    for (size_t layer = 0; layer < kMuseLayers; ++layer) {
        const bool is_g = is_muse_global_layer(layer);
        const bool is_l = is_muse_local_layer(layer);
        require(is_g != is_l, "layer must be exactly one of global/local: " + std::to_string(layer));
        require(is_g == ((layer % 4u) == 3u),
                "unexpected global cadence at layer " + std::to_string(layer));

        const size_t gi = muse_global_layer_index(layer);
        const size_t li = muse_local_layer_index(layer);
        if (is_g) {
            require(gi < kMuseGlobalLayers, "global idx out of range");
            require(li == ~size_t{0}, "global layer must have sentinel local idx");
            require(global_ids.insert(gi).second, "duplicate global idx");
        } else {
            require(li < kMuseLocalLayers, "local idx out of range");
            require(gi == ~size_t{0}, "local layer must have sentinel global idx");
            require(local_ids.insert(li).second, "duplicate local idx");
        }
    }
    require(global_ids.size() == kMuseGlobalLayers, "global bijection size == 13");
    require(local_ids.size() == kMuseLocalLayers, "local bijection size == 39");
    require(*global_ids.begin() == 0 && *global_ids.rbegin() == kMuseGlobalLayers - 1,
            "global bijection range [0, 12]");
    require(*local_ids.begin() == 0 && *local_ids.rbegin() == kMuseLocalLayers - 1,
            "local bijection range [0, 38]");

    // Verify DFlash2 target layer IDs are all valid text layers.
    for (size_t lid : kMuseDFlash2TargetLayerIds) {
        require(lid < kMuseLayers, "DFlash2 target layer out of range");
    }

    // Out-of-range layer guards.
    for (size_t bad : {kMuseLayers, kMuseLayers + 1, std::numeric_limits<size_t>::max()}) {
        require(!is_muse_global_layer(bad), "oob layer must not be global");
        require(!is_muse_local_layer(bad), "oob layer must not be local");
        require(muse_global_layer_index(bad) == ~size_t{0}, "oob global idx sentinel");
        require(muse_local_layer_index(bad) == ~size_t{0}, "oob local idx sentinel");
    }

    std::cout << "[PASS] architectural_constants_and_layer_bijection\n";
}

std::vector<uint8_t> make_test_scales(size_t rows, size_t cols) {
    std::vector<uint8_t> buf(rows * cols);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            // Avoid 0x00 and sentinel 0xA5 so real data is distinct from zero-pad/uninit.
            uint8_t v = static_cast<uint8_t>((r * 37u + c * 131u + (r >> 3u) * 17u + 1u) & 0xFFu);
            if (v == 0x00u || v == 0xA5u) {
                v = static_cast<uint8_t>(v + 1u);
            }
            buf[r * cols + c] = v;
        }
    }
    return buf;
}

void check_swizzle_shape(size_t rows, size_t scale_cols) {
    const size_t padded_rows = muse_sf_padded_rows(rows);
    const size_t padded_cols = muse_sf_padded_cols(scale_cols);
    const size_t swizzled_bytes = muse_sf_swizzled_bytes(rows, scale_cols);
    require(swizzled_bytes == padded_rows * padded_cols, "swizzled bytes formula mismatch");
    require((padded_rows % kMuseSfTileM) == 0, "padded rows multiple of 128");
    require((padded_cols % kMuseSfTileK) == 0, "padded cols multiple of 4");

    const std::vector<uint8_t> linear = make_test_scales(rows, scale_cols);
    // Pre-fill destination with 0xA5 to confirm every padded lane is explicitly zeroed.
    std::vector<uint8_t> swizzled(swizzled_bytes, 0xA5u);
    swizzle_nvfp4_scales_128x4_cpu(linear.data(), swizzled.data(), rows, scale_cols);

    // Check exact offset formula, injectivity, and zero-padding of out-of-bounds lanes.
    std::vector<uint8_t> visited(swizzled_bytes, 0u);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < scale_cols; ++c) {
            const size_t off = muse_sf_swizzle_offset(r, c, padded_cols);
            require(off < swizzled_bytes, "swizzle offset out of bounds");
            require(visited[off] == 0u, "duplicate swizzle offset collision");
            visited[off] = 1u;
            require(swizzled[off] == linear[r * scale_cols + c],
                    "swizzled byte mismatch at (" + std::to_string(r) + "," +
                        std::to_string(c) + ")");
        }
    }
    for (size_t idx = 0; idx < swizzled_bytes; ++idx) {
        if (visited[idx] == 0u) {
            require(swizzled[idx] == 0x00u,
                    "out-of-bounds swizzled lane not zero-padded at idx=" + std::to_string(idx) +
                        " got=" + std::to_string(swizzled[idx]));
        }
    }

    // Exact bijective round-trip via unswizzle (pre-fill with 0x5A to verify full overwrite).
    std::vector<uint8_t> restored(linear.size(), 0x5Au);
    unswizzle_nvfp4_scales_128x4_cpu(swizzled.data(), restored.data(), rows, scale_cols);
    require(restored == linear,
            "unswizzle round-trip mismatch for shape [" + std::to_string(rows) + "," +
                std::to_string(scale_cols) + "]");
}

void test_nvfp4_scale_swizzle() {
    // Exact-multiple shapes.
    check_swizzle_shape(128, 4);
    check_swizzle_shape(256, 8);
    check_swizzle_shape(512, 416);

    // Non-multiple shapes (verify zero-padding of OOB lanes).
    check_swizzle_shape(1, 1);
    check_swizzle_shape(130, 5);
    check_swizzle_shape(200, 11);

    // Explicit spot-check offsets matching muse_sf_swizzle_offset geometry.
    {
        constexpr size_t kPaddedCols = 8; // 2 k-tiles
        require(muse_sf_swizzle_offset(0, 0, kPaddedCols) == 0, "offset(0,0)");
        require(muse_sf_swizzle_offset(0, 3, kPaddedCols) == 3, "offset(0,3)");
        require(muse_sf_swizzle_offset(32, 0, kPaddedCols) == 4, "offset(32,0)");
        require(muse_sf_swizzle_offset(64, 0, kPaddedCols) == 8, "offset(64,0)");
        require(muse_sf_swizzle_offset(96, 0, kPaddedCols) == 12, "offset(96,0)");
        require(muse_sf_swizzle_offset(1, 0, kPaddedCols) == 16, "offset(1,0)");
        require(muse_sf_swizzle_offset(31, 3, kPaddedCols) == 31 * 16 + 3, "offset(31,3)");
        require(muse_sf_swizzle_offset(127, 3, kPaddedCols) == 511, "offset(127,3)");
        require(muse_sf_swizzle_offset(0, 4, kPaddedCols) == 512, "offset(0,4)");
        require(muse_sf_swizzle_offset(128, 0, kPaddedCols) == 1024, "offset(128,0)");
    }

    // Fused row-slice invariant: swizzling [256, 8] then slicing rows [128, 256)
    // must be byte-identical to swizzling the second [128, 8] half standalone.
    {
        constexpr size_t kFullRows = 256;
        constexpr size_t kHalfRows = 128;
        constexpr size_t kCols = 8;
        const std::vector<uint8_t> full_lin = make_test_scales(kFullRows, kCols);
        std::vector<uint8_t> full_swz(muse_sf_swizzled_bytes(kFullRows, kCols), 0xA5u);
        std::vector<uint8_t> half_swz(muse_sf_swizzled_bytes(kHalfRows, kCols), 0xA5u);

        swizzle_nvfp4_scales_128x4_cpu(full_lin.data(), full_swz.data(), kFullRows, kCols);
        swizzle_nvfp4_scales_128x4_cpu(full_lin.data() + kHalfRows * kCols,
                                       half_swz.data(),
                                       kHalfRows,
                                       kCols);

        const size_t slice_offset = kHalfRows * muse_sf_padded_cols(kCols);
        require(slice_offset == half_swz.size(), "slice offset == half swizzled size");
        require(std::memcmp(full_swz.data() + slice_offset, half_swz.data(), half_swz.size()) == 0,
                "fused row-slice invariant failed for [256,8] -> [128,256)");
    }

    std::cout << "[PASS] nvfp4_scale_swizzle\n";
}

void check_nvfp4_offsets(const MuseNvfp4Offsets& off,
                         size_t expected_rows,
                         size_t expected_cols,
                         bool expect_swizzled,
                         std::vector<Range>& data_ranges,
                         std::vector<Range>& scale_ranges,
                         std::set<size_t>& meta_indices,
                         size_t fp32_meta_count,
                         const std::string& label) {
    require(off.rows == expected_rows && off.cols == expected_cols,
            label + " shape mismatch");
    require((expected_cols % kMuseNvfp4BlockSize) == 0, label + " cols must be /16");
    require(off.has_swizzled == expect_swizzled,
            label + " has_swizzled mismatch");

    const size_t data_bytes = expected_rows * (expected_cols / 2u);
    const size_t scale_cols = expected_cols / kMuseNvfp4BlockSize;
    const size_t scale_bytes = expected_rows * scale_cols;
    push_range(data_ranges, off.data, data_bytes, label + ".data");
    push_range(scale_ranges, off.scale, scale_bytes, label + ".scale");
    if (off.has_swizzled) {
        push_range(scale_ranges,
                   off.scale_swizzled,
                   muse_sf_swizzled_bytes(expected_rows, scale_cols),
                   label + ".scale_swizzled");
    }

    require(off.weight_scale_2_idx < fp32_meta_count, label + " weight_scale_2_idx OOB");
    require(meta_indices.insert(off.weight_scale_2_idx).second,
            label + " duplicate weight_scale_2_idx");
    if (off.has_input_scale) {
        require(off.input_scale_idx < fp32_meta_count, label + " input_scale_idx OOB");
        require(meta_indices.insert(off.input_scale_idx).second,
                label + " duplicate input_scale_idx");
    } else {
        require(off.input_scale_idx == std::numeric_limits<size_t>::max(),
                label + " unused input_scale_idx must be SIZE_MAX");
    }
}

void test_muse_pool_plans_and_budgets() {
    for (MuseScaleSwizzleMode mode : {MuseScaleSwizzleMode::None,
                                     MuseScaleSwizzleMode::MlpOnly,
                                     MuseScaleSwizzleMode::AllLinear}) {
        const bool swz_mlp = (mode == MuseScaleSwizzleMode::MlpOnly ||
                              mode == MuseScaleSwizzleMode::AllLinear);
        const bool swz_attn = (mode == MuseScaleSwizzleMode::AllLinear);

        const MuseWeightPoolLayout layout = plan_muse_weight_pools(mode, kArenaAlignment);
        MuseLoadOptions opts{};
        opts.swizzle_mode = mode;
        opts.scratch_arena_bytes = 256ULL << 20;
        const MuseWeightBudget budget = calculate_muse_weight_budget(opts);

        require(budget.swizzle_mode == mode, "budget swizzle_mode mismatch");
        require(budget.raw_text_checkpoint_bytes == kMuseExpectedRawTextBytes,
                "budget raw_text_checkpoint_bytes != 15670316280");
        require(budget.nvfp4_data_aligned_bytes == layout.nvfp4_data_bytes,
                "budget vs layout nvfp4_data_bytes");
        require(budget.fp8_scale_linear_aligned_bytes == layout.fp8_scale_linear_bytes,
                "budget vs layout fp8_scale_linear_bytes");
        require(budget.fp8_scale_swizzled_aligned_bytes == layout.fp8_scale_swizzled_bytes,
                "budget vs layout fp8_scale_swizzled_bytes");
        require(budget.fp8_scale_pool_bytes == layout.fp8_scale_pool_bytes,
                "budget vs layout fp8_scale_pool_bytes");
        require(budget.bf16_aligned_bytes == layout.bf16_norm_bytes,
                "budget vs layout bf16_norm_bytes");
        require(budget.fp32_meta_aligned_bytes == layout.fp32_meta_bytes,
                "budget vs layout fp32_meta_bytes");
        require(layout.fp32_meta_count * sizeof(float) <= layout.fp32_meta_bytes,
                "fp32 meta pool too small");
        require(budget.total_vram_bytes() ==
                    budget.total_vram_weights_bytes() + opts.scratch_arena_bytes,
                "total_vram_bytes math mismatch");
        if (mode == MuseScaleSwizzleMode::None) {
            require(layout.fp8_scale_swizzled_bytes == 0,
                    "None mode must have 0 swizzled scale bytes");
        } else {
            require(layout.fp8_scale_swizzled_bytes > 0,
                    "swizzle mode must allocate swizzled scale bytes");
        }
        require(layout.fp8_scale_pool_bytes >=
                    layout.fp8_scale_linear_bytes + layout.fp8_scale_swizzled_bytes,
                "scale pool smaller than linear + swizzled");

        std::vector<Range> data_ranges;
        std::vector<Range> scale_ranges;
        std::vector<Range> bf16_ranges;
        std::set<size_t> meta_indices;

        check_nvfp4_offsets(layout.embed_tokens, kMuseVocab, kMuseHidden, false,
                            data_ranges, scale_ranges, meta_indices, layout.fp32_meta_count,
                            "embed_tokens");
        check_nvfp4_offsets(layout.lm_head, kMuseVocab, kMuseHidden, false,
                            data_ranges, scale_ranges, meta_indices, layout.fp32_meta_count,
                            "lm_head");
        push_range(bf16_ranges, layout.final_norm, kMuseHidden * 2u, "final_norm");

        for (size_t i = 0; i < kMuseLayers; ++i) {
            const auto& l = layout.layers[i];
            const std::string p = "L" + std::to_string(i);
            check_nvfp4_offsets(l.qkvg_proj, kMuseQkvgRows, kMuseHidden, swz_attn,
                                data_ranges, scale_ranges, meta_indices, layout.fp32_meta_count,
                                p + ".qkvg_proj");
            check_nvfp4_offsets(l.o_proj, kMuseHidden, kMuseQRows, swz_attn,
                                data_ranges, scale_ranges, meta_indices, layout.fp32_meta_count,
                                p + ".o_proj");
            check_nvfp4_offsets(l.mlp_gate_up, kMuseGateUpRows, kMuseHidden, swz_mlp,
                                data_ranges, scale_ranges, meta_indices, layout.fp32_meta_count,
                                p + ".mlp_gate_up");
            check_nvfp4_offsets(l.mlp_down, kMuseHidden, kMuseIntermediate, swz_mlp,
                                data_ranges, scale_ranges, meta_indices, layout.fp32_meta_count,
                                p + ".mlp_down");
            push_range(bf16_ranges, l.input_layernorm, kMuseHidden * 2u, p + ".input_norm");
            push_range(bf16_ranges, l.post_attention_layernorm, kMuseHidden * 2u,
                       p + ".post_attn_norm");
            push_range(bf16_ranges, l.pre_feedforward_layernorm, kMuseHidden * 2u,
                       p + ".pre_ff_norm");
            push_range(bf16_ranges, l.post_feedforward_layernorm, kMuseHidden * 2u,
                       p + ".post_ff_norm");
        }

        check_disjoint_aligned(data_ranges, layout.nvfp4_data_bytes, "muse.nvfp4_data");
        check_disjoint_aligned(scale_ranges, layout.fp8_scale_pool_bytes, "muse.fp8_scale");
        check_disjoint_aligned(bf16_ranges, layout.bf16_norm_bytes, "muse.bf16_norm");
        require(meta_indices.size() == layout.fp32_meta_count,
                "muse fp32 meta pool slot count mismatch");
    }

    std::cout << "[PASS] muse_pool_plans_and_budgets\n";
}

void test_muse_dflash2_pool_plans_and_budgets() {
    for (MuseScaleSwizzleMode mode : {MuseScaleSwizzleMode::None,
                                     MuseScaleSwizzleMode::MlpOnly,
                                     MuseScaleSwizzleMode::AllLinear}) {
        const bool swz_mlp = (mode == MuseScaleSwizzleMode::MlpOnly ||
                              mode == MuseScaleSwizzleMode::AllLinear);
        const bool swz_other = (mode == MuseScaleSwizzleMode::AllLinear);

        const MuseDFlash2WeightPoolLayout layout =
            plan_muse_dflash2_weight_pools(mode, kArenaAlignment);
        MuseLoadOptions opts{};
        opts.swizzle_mode = mode;
        const MuseDFlash2WeightBudget budget = calculate_muse_dflash2_weight_budget(opts);

        require(budget.swizzle_mode == mode, "dflash2 budget swizzle_mode mismatch");
        require(budget.nvfp4_data_aligned_bytes == layout.nvfp4_data_bytes,
                "dflash2 budget vs layout nvfp4_data_bytes");
        require(budget.fp8_scale_linear_aligned_bytes == layout.fp8_scale_linear_bytes,
                "dflash2 budget vs layout fp8_scale_linear_bytes");
        require(budget.fp8_scale_swizzled_aligned_bytes == layout.fp8_scale_swizzled_bytes,
                "dflash2 budget vs layout fp8_scale_swizzled_bytes");
        require(budget.fp8_scale_pool_bytes == layout.fp8_scale_pool_bytes,
                "dflash2 budget vs layout fp8_scale_pool_bytes");
        require(budget.bf16_aligned_bytes == layout.bf16_bytes,
                "dflash2 budget vs layout bf16_bytes");
        require(budget.fp32_meta_aligned_bytes == layout.fp32_meta_bytes,
                "dflash2 budget vs layout fp32_meta_bytes");
        require(budget.total_vram_weights_bytes() ==
                    budget.nvfp4_data_aligned_bytes + budget.fp8_scale_pool_bytes +
                        budget.bf16_aligned_bytes + budget.fp32_meta_aligned_bytes,
                "dflash2 total_vram_weights_bytes math");
        require(layout.fp32_meta_count * sizeof(float) <= layout.fp32_meta_bytes,
                "dflash2 fp32 meta pool too small");
        if (mode == MuseScaleSwizzleMode::None) {
            require(layout.fp8_scale_swizzled_bytes == 0,
                    "dflash2 None mode must have 0 swizzled scale bytes");
        } else {
            require(layout.fp8_scale_swizzled_bytes > 0,
                    "dflash2 swizzle mode must allocate swizzled scale bytes");
        }
        require(layout.fp8_scale_pool_bytes >=
                    layout.fp8_scale_linear_bytes + layout.fp8_scale_swizzled_bytes,
                "dflash2 scale pool smaller than linear + swizzled");

        std::vector<Range> data_ranges;
        std::vector<Range> scale_ranges;
        std::vector<Range> bf16_ranges;
        std::set<size_t> meta_indices;

        check_nvfp4_offsets(layout.fc, kMuseDFlash2Hidden, kMuseDFlash2FcInDim, swz_other,
                            data_ranges, scale_ranges, meta_indices, layout.fp32_meta_count,
                            "fc");
        push_range(bf16_ranges, layout.hidden_norm, kMuseDFlash2Hidden * 2u, "hidden_norm");
        push_range(bf16_ranges, layout.norm, kMuseDFlash2Hidden * 2u, "norm");
        push_range(bf16_ranges, layout.selector_hidden_proj,
                   kMuseDFlash2SelectorRank * kMuseDFlash2Hidden * 2u, "selector_hidden_proj");
        push_range(bf16_ranges, layout.selector_pred_codebook,
                   kMuseDFlash2Vocab * kMuseDFlash2SelectorRank * 2u, "selector_pred_codebook");
        push_range(bf16_ranges, layout.selector_succ_codebook,
                   kMuseDFlash2Vocab * kMuseDFlash2SelectorRank * 2u, "selector_succ_codebook");

        for (size_t i = 0; i < kMuseDFlash2Layers; ++i) {
            const auto& l = layout.layers[i];
            const std::string p = "DF2.L" + std::to_string(i);
            check_nvfp4_offsets(l.qkv_proj, kMuseDFlash2QkvRows, kMuseDFlash2Hidden, swz_other,
                                data_ranges, scale_ranges, meta_indices, layout.fp32_meta_count,
                                p + ".qkv_proj");
            check_nvfp4_offsets(l.o_proj, kMuseDFlash2Hidden, kMuseDFlash2QRows, swz_other,
                                data_ranges, scale_ranges, meta_indices, layout.fp32_meta_count,
                                p + ".o_proj");
            check_nvfp4_offsets(l.mlp_gate_up, kMuseDFlash2GateUpRows, kMuseDFlash2Hidden, swz_mlp,
                                data_ranges, scale_ranges, meta_indices, layout.fp32_meta_count,
                                p + ".mlp_gate_up");
            check_nvfp4_offsets(l.mlp_down, kMuseDFlash2Hidden, kMuseDFlash2Intermediate, swz_mlp,
                                data_ranges, scale_ranges, meta_indices, layout.fp32_meta_count,
                                p + ".mlp_down");
            push_range(bf16_ranges, l.input_layernorm, kMuseDFlash2Hidden * 2u,
                       p + ".input_layernorm");
            push_range(bf16_ranges, l.post_attention_layernorm, kMuseDFlash2Hidden * 2u,
                       p + ".post_attention_layernorm");
            push_range(bf16_ranges, l.q_norm, kMuseDFlash2HeadDim * 2u, p + ".q_norm");
            push_range(bf16_ranges, l.k_norm, kMuseDFlash2HeadDim * 2u, p + ".k_norm");
            push_range(bf16_ranges, l.attn_conv_base, kMuseDFlash2ConvBaseElems * 2u,
                       p + ".attn_conv_base");
            push_range(bf16_ranges, l.attn_conv_proj,
                       kMuseDFlash2ConvProjRows * kMuseDFlash2Hidden * 2u, p + ".attn_conv_proj");
            push_range(bf16_ranges, l.mlp_conv_base, kMuseDFlash2ConvBaseElems * 2u,
                       p + ".mlp_conv_base");
            push_range(bf16_ranges, l.mlp_conv_proj,
                       kMuseDFlash2ConvProjRows * kMuseDFlash2Hidden * 2u, p + ".mlp_conv_proj");
        }

        check_disjoint_aligned(data_ranges, layout.nvfp4_data_bytes, "dflash2.nvfp4_data");
        check_disjoint_aligned(scale_ranges, layout.fp8_scale_pool_bytes, "dflash2.fp8_scale");
        check_disjoint_aligned(bf16_ranges, layout.bf16_bytes, "dflash2.bf16");
        require(meta_indices.size() == layout.fp32_meta_count,
                "dflash2 fp32 meta pool slot count mismatch");
    }

    std::cout << "[PASS] muse_dflash2_pool_plans_and_budgets\n";
}

void test_specs_and_vision_filter() {
    // is_muse_vision_tensor
    require(is_muse_vision_tensor("model.vision_adapter.fc1.weight"), "vision_adapter");
    require(is_muse_vision_tensor("model.vision_projection.weight"), "vision_projection");
    require(is_muse_vision_tensor("model.vision_tower.patch_embedder.patch_embedding.weight"),
            "vision_tower");
    require(!is_muse_vision_tensor("model.language_model.embed_tokens.weight"), "embed not vision");
    require(!is_muse_vision_tensor("lm_head.weight"), "lm_head not vision");
    require(!is_muse_vision_tensor("model.language_model.layers.0.self_attn.q_proj.weight"),
            "layer q_proj not vision");
    require(!is_muse_vision_tensor("model.vision"), "incomplete prefix not vision");
    require(!is_muse_vision_tensor(""), "empty string not vision");

    // Text specs: 1619 tensors, exact raw bytes 15,670,316,280.
    const auto text_specs = expected_muse_text_specs();
    require(text_specs.size() == kMuseExpectedTextTensorCount,
            "expected 1619 text specs, got " + std::to_string(text_specs.size()));
    std::set<std::string> text_names;
    size_t text_bytes = 0;
    for (const auto& s : text_specs) {
        require(!is_muse_vision_tensor(s.name), "vision tensor leaked into text specs: " + s.name);
        require(s.dtype != "E8M0" && s.dtype.find("E8M0") == std::string::npos,
                "forbidden E8M0 dtype in " + s.name);
        const size_t nb = s.expected_bytes();
        require(nb > 0, "zero-byte spec: " + s.name);
        require(text_names.insert(s.name).second, "duplicate text spec: " + s.name);
        text_bytes += nb;
    }
    require(text_bytes == kMuseExpectedRawTextBytes,
            "text specs raw bytes mismatch: " + std::to_string(text_bytes) +
                " != " + std::to_string(kMuseExpectedRawTextBytes));

    // DFlash2 specs: 153 tensors, matches budget raw_checkpoint_bytes.
    const auto df2_specs = expected_muse_dflash2_specs();
    require(df2_specs.size() == kMuseDFlash2ExpectedTensorCount,
            "expected 153 dflash2 specs, got " + std::to_string(df2_specs.size()));
    std::set<std::string> df2_names;
    size_t df2_bytes = 0;
    for (const auto& s : df2_specs) {
        require(s.dtype != "E8M0" && s.dtype.find("E8M0") == std::string::npos,
                "forbidden E8M0 dtype in " + s.name);
        const size_t nb = s.expected_bytes();
        require(nb > 0, "zero-byte dflash2 spec: " + s.name);
        require(df2_names.insert(s.name).second, "duplicate dflash2 spec: " + s.name);
        df2_bytes += nb;
    }
    const auto df2_budget = calculate_muse_dflash2_weight_budget();
    require(df2_bytes == df2_budget.raw_checkpoint_bytes,
            "dflash2 specs raw bytes mismatch vs budget: " + std::to_string(df2_bytes) +
                " != " + std::to_string(df2_budget.raw_checkpoint_bytes));

    std::cout << "[PASS] specs_and_vision_filter (text=" << text_specs.size()
              << " bytes=" << text_bytes << " df2=" << df2_specs.size()
              << " df2_bytes=" << df2_bytes << ")\n";
}

void test_live_main_checkpoint(const std::filesystem::path& main_dir) {
    if (main_dir.empty() || !std::filesystem::exists(main_dir / "model.safetensors.index.json")) {
        throw q4::test::TestSkip(
            main_dir.empty() ? "Q4_MUSE_MODEL_DIR unset" : main_dir.string() + " absent");
    }
    const auto dir = SafetensorsDirectory::open(main_dir);
    const auto report = validate_muse_checkpoint(dir);
    require(report.checked_tensors == kMuseExpectedTextTensorCount,
            "live main checked_tensors == 1619, got " +
                std::to_string(report.checked_tensors));
    require(report.skipped_vision_tensors == 1159,
            "live main skipped_vision_tensors == 1159, got " +
                std::to_string(report.skipped_vision_tensors));
    require(report.total_text_bytes() == kMuseExpectedRawTextBytes,
            "live main total_text_bytes == 15670316280, got " +
                std::to_string(report.total_text_bytes()));
    std::cout << "[PASS] live_main_checkpoint (checked=" << report.checked_tensors
              << " skipped_vision=" << report.skipped_vision_tensors
              << " text_bytes=" << report.total_text_bytes()
              << " scan_ms=" << dir.scan_ms() << ")\n";
}

void test_live_dflash2_checkpoint(const std::filesystem::path& assistant_dir) {
    if (assistant_dir.empty() ||
        (!std::filesystem::exists(assistant_dir / "model.safetensors.index.json") &&
         !std::filesystem::exists(assistant_dir / "model.safetensors"))) {
        throw q4::test::TestSkip(
            assistant_dir.empty() ? "Q4_MUSE_DFLASH2_MODEL_DIR unset"
                                  : assistant_dir.string() + " absent");
    }
    const auto dir = SafetensorsDirectory::open(assistant_dir);
    const auto report = validate_muse_dflash2_checkpoint(dir);
    require(report.checked_tensors == kMuseDFlash2ExpectedTensorCount,
            "live dflash2 checked_tensors == 153, got " +
                std::to_string(report.checked_tensors));
    require(report.skipped_vision_tensors == 0,
            "live dflash2 skipped_vision_tensors == 0, got " +
                std::to_string(report.skipped_vision_tensors));
    const auto df2_budget = calculate_muse_dflash2_weight_budget();
    require(report.total_text_bytes() == df2_budget.raw_checkpoint_bytes,
            "live dflash2 total_text_bytes mismatch vs budget");
    std::cout << "[PASS] live_dflash2_checkpoint (checked=" << report.checked_tensors
              << " skipped_vision=" << report.skipped_vision_tensors
              << " bytes=" << report.total_text_bytes()
              << " scan_ms=" << dir.scan_ms() << ")\n";
}

} // namespace

int main(int argc, char** argv) {
    const auto pos_args = q4::test::collect_positional_args(argc, argv);

    std::filesystem::path main_dir;
    if (!pos_args.empty() && !pos_args[0].empty()) {
        main_dir = pos_args[0];
    } else if (const char* env_main = std::getenv("Q4_MUSE_MODEL_DIR");
               env_main != nullptr && env_main[0] != '\0') {
        main_dir = env_main;
    }

    std::filesystem::path assistant_dir;
    if (pos_args.size() >= 2 && !pos_args[1].empty()) {
        assistant_dir = pos_args[1];
    } else if (const char* env_asst = std::getenv("Q4_MUSE_DFLASH2_MODEL_DIR");
               env_asst != nullptr && env_asst[0] != '\0') {
        assistant_dir = env_asst;
    }

    q4::test::TestRunner runner("engine_muse_weights_test", argc, argv);
    runner.add("architectural_constants_and_layer_bijection",
               test_architectural_constants_and_layer_bijection);
    runner.add("nvfp4_scale_swizzle", test_nvfp4_scale_swizzle);
    runner.add("muse_pool_plans_and_budgets", test_muse_pool_plans_and_budgets);
    runner.add("muse_dflash2_pool_plans_and_budgets", test_muse_dflash2_pool_plans_and_budgets);
    runner.add("specs_and_vision_filter", test_specs_and_vision_filter);
    runner.add("live_main_checkpoint", [&]() {
        test_live_main_checkpoint(main_dir);
    });
    runner.add("live_dflash2_checkpoint", [&]() {
        test_live_dflash2_checkpoint(assistant_dir);
    });
    return runner.run_all();
}
