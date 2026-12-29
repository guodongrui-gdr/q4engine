#include "engine/models/qwen4/dflash2.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace q4::engine;

void require(bool ok, const std::string& msg) {
    if (!ok) throw q4::test::TestFailure("TEST FAILED: " + msg);
}

void require_near(double got, double expected, double tol, const std::string& msg) {
    if (std::fabs(got - expected) > tol) {
        throw q4::test::TestFailure("TEST FAILED: " + msg +
                                    " (got=" + std::to_string(got) +
                                    ", expected=" + std::to_string(expected) + ")");
    }
}

void test_dflash_batch_graph_plan() {
    // Columns are active B=2..8. A negative slot means eager at active width.
    struct Expected { size_t width; int slot; };
    constexpr Expected greedy[] = {{2,0}, {4,1}, {4,1}, {5,-1}, {6,-1}, {8,2}, {8,2}};
    constexpr Expected sampled[] = {{2,0}, {4,1}, {4,1}, {5,3}, {6,4}, {7,5}, {8,2}};
    constexpr Expected long_block[] = {{2,0}, {3,-1}, {4,-1}, {5,-1}, {6,-1}, {7,-1}, {8,-1}};
    for (bool stochastic : {false, true}) {
        for (int blk : {2, 4, 8}) {
            for (size_t b = 2; b <= 8; ++b) {
                const auto want = (blk == 8 ? long_block : stochastic ? sampled : greedy)[b - 2];
                const auto tag = std::string(stochastic ? "sampled" : "greedy") +
                    " B=" + std::to_string(b) + " blk=" + std::to_string(blk);
                const auto plan = dflash_batch_graph_plan(b, blk, stochastic, true, b <= 4 ? 4 : 8);
                require(plan.width == want.width && plan.slot == want.slot, tag);
                const auto off = dflash_batch_graph_plan(b, blk, stochastic, false, 8);
                require(off.width == b && off.slot == -1, tag + " disabled");
                if (want.slot >= 0) {
                    require(dflash_batch_bucket_idx(want.width, blk, stochastic) == want.slot,
                            tag + " capture slot");
                    require(want.width - b <= 1, tag + " shared dummy state");
                }
            }
            for (size_t width : {0u, 1u, 3u, 9u}) {
                require(dflash_batch_bucket_idx(width, blk, stochastic) == -1,
                        "invalid physical graph width");
            }
            for (size_t width : {5u, 6u, 7u}) {
                if (!stochastic || blk == 8) {
                    require(dflash_batch_bucket_idx(width, blk, stochastic) == -1,
                            "exact slot outside stochastic blk=2/4");
                }
            }
        }
    }
    for (size_t b : {3u, 7u}) {
        const auto mismatch = dflash_batch_graph_plan(b, 4, false, true, b);
        require(mismatch.width == b && mismatch.slot == -1, "greedy AR bucket mismatch");
    }
    for (int blk : {0, 1, 3, 5, 16}) {
        require(dflash_batch_graph_plan(2, blk, true, true, 2).slot == -1, "unsupported block");
    }
}

void test_dflash_page_rows() {
    using Row = detail::DFlashPageRow;
    using Action = detail::DFlashPageAction;
    using detail::dflash_page_action;
    for (const auto owner : {Row::Single, Row::Batch}) {
        const auto other = owner == Row::Single ? Row::Batch : Row::Single;
        require(dflash_page_action(owner, owner, 1, false) == Action::Reuse,
                "clean page row with matching owner should skip upload");
        require(dflash_page_action(owner, owner, 1, true) == Action::Upload,
                "dirty page row must be refreshed");
        for (const auto cached : {Row::Unknown, Row::Empty, other}) {
            require(dflash_page_action(cached, owner, 1, false) == Action::Upload,
                    "clean input requires an upload when row ownership changed");
        }
        for (bool dirty : {false, true}) {
            require(dflash_page_action(Row::Empty, owner, 0, dirty) == Action::Reuse,
                    "already cleared row can be reused for padding");
            for (const auto cached : {Row::Unknown, Row::Single, Row::Batch}) {
                require(dflash_page_action(cached, owner, 0, dirty) == Action::Clear,
                        "padding requires a known empty row");
            }
        }
    }

    // A B=4 graph wrote the last lane. A compact B=5 eager upload with one
    // page per lane leaves those IDs intact when the next B=3 graph pads to 4.
    constexpr size_t stride = 4;
    std::array<int32_t, 5 * stride> table{};
    auto* padding = table.data() + 3 * stride;
    std::fill_n(padding, stride, 17);
    constexpr std::array<int32_t, 5> compact{11, 13, 17, 19, 23};
    std::copy(compact.begin(), compact.end(), table.begin());
    require(padding[0] == compact[2], "stale padding still aliases a live KV page");
    if (dflash_page_action(Row::Unknown, Row::Batch, 0, false) == Action::Clear) {
        std::fill_n(padding, stride, -1);
    }
    require(std::all_of(padding, padding + stride, [](int32_t id) { return id == -1; }),
            "padded KV writes must not target stale pages after compact upload");
}

void test_specs_layout_and_budget() {
    const auto specs = expected_dflash2_specs();
    require(specs.size() == kDFlash2TensorCount, "expected exactly 81 DFlash2 tensors");
    require(kDFlash2TensorCount == 81u, "kDFlash2TensorCount must be 81");
    require(kDFlash2KvSlotBytes == 10u * 1024u * 1024u, "KV slot must be exactly 10 MiB");
    require(kDFlash2CaptureEngineLayers == std::array<size_t, 5>{20, 24, 28, 32, 36},
            "capture engine layers must be {20,24,28,32,36}");

    std::set<std::string> seen;
    size_t total_raw_bytes = 0;
    for (const auto& s : specs) {
        require(seen.insert(s.name).second, "duplicate DFlash2 spec: " + s.name);
        require(s.dtype == "BF16", "all DFlash2 tensors must be BF16: " + s.name);
        require(!is_forbidden_scale_dtype(s.dtype), "forbidden dtype: " + s.dtype);
        total_raw_bytes += s.expected_bytes();
    }
    require(total_raw_bytes == kDFlash2ExpectedRawWeightBytes,
            "raw BF16 bytes mismatch: got " + std::to_string(total_raw_bytes));

    // Verify 256B alignment and non-overlap of weight pool layout.
    const auto layout = plan_dflash2_weight_pool(kArenaAlignment);
    auto chk256 = [](size_t off, const std::string& label) {
        require((off % 256u) == 0u, label + " is not 256B aligned");
    };
    chk256(layout.fc_weight, "fc_weight");
    chk256(layout.hidden_norm, "hidden_norm");
    chk256(layout.norm, "norm");
    chk256(layout.selector_hidden_proj, "selector_hidden_proj");
    chk256(layout.selector_pred_codebook, "selector_pred_codebook");
    chk256(layout.selector_succ_codebook, "selector_succ_codebook");
    chk256(layout.total_bf16_bytes, "total_bf16_bytes");
    require(layout.total_bf16_bytes >= kDFlash2ExpectedRawWeightBytes,
            "aligned pool must be >= raw weight bytes");
    require(layout.total_bf16_bytes < (size_t{800} << 20),
            "DFlash2 weights must fit under 800 MiB");

    for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
        const auto& lo = layout.layers[l];
        const std::string tag = "L" + std::to_string(l) + ".";
        chk256(lo.input_layernorm, tag + "input_layernorm");
        chk256(lo.post_attention_layernorm, tag + "post_attention_layernorm");
        chk256(lo.qkv_proj, tag + "qkv_proj");
        // Verify fused kv_proj sub-slice inside qkv_proj is also 256B aligned.
        chk256(lo.qkv_proj + kDFlash2QProjRows * kDFlash2HiddenSize * 2u, tag + "kv_proj");
        chk256(lo.o_proj, tag + "o_proj");
        chk256(lo.q_norm, tag + "q_norm");
        chk256(lo.k_norm, tag + "k_norm");
        chk256(lo.attn_conv_base, tag + "attn_conv_base");
        chk256(lo.attn_conv_proj, tag + "attn_conv_proj");
        chk256(lo.mlp_conv_base, tag + "mlp_conv_base");
        chk256(lo.mlp_conv_proj, tag + "mlp_conv_proj");
        chk256(lo.mlp_gate_up_proj, tag + "mlp_gate_up_proj");
        chk256(lo.mlp_gate_up_proj + kDFlash2IntermediateSize * kDFlash2HiddenSize * 2u, tag + "up_proj");
        chk256(lo.mlp_down_proj, tag + "mlp_down_proj");
    }

    const auto b1 = calculate_dflash2_budget(/*max_kv_slots=*/1, /*max_batch_size=*/1);
    require(b1.weights_bytes == layout.total_bf16_bytes, "budget weights mismatch");
    require(b1.kv_cache_bytes == kDFlash2KvSlotBytes, "1-slot KV cache must be 10 MiB");
    require(b1.workspace_bytes > 0 && (b1.workspace_bytes % 256u) == 0u, "workspace must be 256B aligned");
    require(b1.draft_lm_head_w8_bytes == 0u, "default budget must disable W8A16 lm_head (backward-compat)");
    require(b1.total_vram_bytes() == b1.weights_bytes + b1.kv_cache_bytes + b1.workspace_bytes,
            "total_vram_bytes sum mismatch");

    const auto b1_false = calculate_dflash2_budget(/*max_kv_slots=*/1, /*max_batch_size=*/1, false);
    require(b1_false.draft_lm_head_w8_bytes == 0u, "explicit false must have 0 W8A16 bytes");
    require(b1_false.total_vram_bytes() == b1.total_vram_bytes(), "explicit false must match default");

    const auto b1_w8 = calculate_dflash2_budget(/*max_kv_slots=*/1, /*max_batch_size=*/1, true);
    require(b1_w8.draft_lm_head_w8_bytes == kDFlash2DraftLmHeadW8TotalBytes,
            "W8A16 lm_head budget bytes mismatch");
    require((b1_w8.draft_lm_head_w8_bytes % 256u) == 0u, "W8A16 lm_head bytes must be 256B aligned");
    require(b1_w8.draft_lm_head_w8_bytes > (size_t{485} << 20) &&
                b1_w8.draft_lm_head_w8_bytes < (size_t{487} << 20),
            "W8A16 lm_head size must be ~486 MiB");
    require(b1_w8.weights_bytes == b1.weights_bytes &&
                b1_w8.kv_cache_bytes == b1.kv_cache_bytes &&
                b1_w8.workspace_bytes == b1.workspace_bytes,
            "W8A16 flag must not alter weights/kv/workspace budgets");
    require(b1_w8.total_vram_bytes() == b1.total_vram_bytes() + kDFlash2DraftLmHeadW8TotalBytes,
            "W8A16 total_vram_bytes sum mismatch");

    const auto b32 = calculate_dflash2_budget(/*max_kv_slots=*/32, /*max_batch_size=*/32);
    require(b32.kv_cache_bytes == 32u * kDFlash2KvSlotBytes, "32-slot KV cache must be 320 MiB");
    require(b32.workspace_bytes >= b1.workspace_bytes, "B=32 workspace must be >= B=1 workspace");
    require(b32.draft_lm_head_w8_bytes == 0u, "B=32 default must have 0 W8A16 bytes");
    const auto b32_w8 = calculate_dflash2_budget(/*max_kv_slots=*/32, /*max_batch_size=*/32, true);
    require(b32_w8.draft_lm_head_w8_bytes == kDFlash2DraftLmHeadW8TotalBytes,
            "B=32 W8A16 bytes mismatch");
    require(b32_w8.total_vram_bytes() == b32.total_vram_bytes() + kDFlash2DraftLmHeadW8TotalBytes,
            "B=32 W8A16 total_vram_bytes mismatch");

    // Verify strict monotonicity of workspace_bytes & precommit_bytes across all max_batch_size = 1..64
    // (guarantees Arena + pre-commit pool sized for max_batch_size never overflows on any bi <= max_batch_size).
    size_t prev_ws = 0;
    size_t prev_pc = 0;
    for (size_t bs = 1u; bs <= 64u; ++bs) {
        const size_t pc = calculate_dflash2_precommit_bytes(bs);
        const size_t ws = calculate_dflash2_workspace_bytes(bs);
        require(pc > 0u && (pc % kArenaAlignment) == 0u,
                "precommit_bytes not 256B aligned at bs=" + std::to_string(bs));
        require(pc >= prev_pc,
                "precommit_bytes must be monotonically non-decreasing at bs=" + std::to_string(bs));
        require((ws % kArenaAlignment) == 0u,
                "workspace_bytes not 256B aligned at bs=" + std::to_string(bs));
        require(ws >= prev_ws && ws > pc,
                "workspace_bytes must be monotonically non-decreasing at bs=" + std::to_string(bs));
        prev_pc = pc;
        prev_ws = ws;
    }

    // Explicitly verify M=16 split-K partials (~512 KiB) fit well inside 16 MiB
    // and workspace_bytes(4), (16), (64) are monotonic and cover M=16 split-K partials + precommit.
    constexpr size_t kM16SplitKPartialsBytes =
        16u * kDFlash2NumQHeads * 4u * (kDFlash2HeadDim + 2u) * sizeof(float); // ~520 KiB (acc=512 KiB + m/l)
    static_assert(kM16SplitKPartialsBytes < (size_t{16} << 20),
                  "M=16 split-K partials must fit well inside 16 MiB");
    const size_t ws4 = calculate_dflash2_workspace_bytes(4);
    const size_t ws16 = calculate_dflash2_workspace_bytes(16);
    const size_t ws64 = calculate_dflash2_workspace_bytes(64);
    const size_t pc4 = calculate_dflash2_precommit_bytes(4);
    const size_t pc16 = calculate_dflash2_precommit_bytes(16);
    const size_t pc64 = calculate_dflash2_precommit_bytes(64);
    require(ws4 >= pc4 + kM16SplitKPartialsBytes,
            "workspace_bytes(4) must cover precommit + M=16 split-K partials");
    require(ws16 >= ws4 && ws16 >= pc16 + kM16SplitKPartialsBytes,
            "workspace_bytes(16) must be >= workspace_bytes(4) and cover M=16 split-K partials");
    require(ws64 >= ws16 && ws64 >= pc64 + kM16SplitKPartialsBytes,
            "workspace_bytes(64) must be >= workspace_bytes(16) and cover M=16 split-K partials");

    std::cout << "[PASS] specs_layout_and_budget "
              << "(weights=" << b1.weights_bytes
              << " kv1=" << b1.kv_cache_bytes
              << " ws1=" << b1.workspace_bytes
              << " ws4=" << ws4
              << " ws16=" << ws16
              << " ws32=" << b32.workspace_bytes
              << " ws64=" << ws64
              << " w8_lm_head=" << b1_w8.draft_lm_head_w8_bytes << ")\n";
}

void test_header_validation_negative_cases() {
    // Build a valid synthetic SafetensorsHeader for all 81 specs.
    q4::SafetensorsHeader valid_hdr{};
    valid_hdr.header_bytes = 4096;
    size_t off = 0;
    for (const auto& s : expected_dflash2_specs()) {
        q4::TensorView tv{};
        tv.dtype = s.dtype;
        tv.shape = s.shape;
        tv.offset = off;
        tv.bytes = s.expected_bytes();
        off += tv.bytes;
        valid_hdr.tensors.emplace(s.name, tv);
    }
    valid_hdr.file_bytes = valid_hdr.header_bytes + off;

    const auto rep = validate_dflash2_safetensors_header(valid_hdr);
    require(rep.checked_tensors == 81u && rep.bf16_bytes == kDFlash2ExpectedRawWeightBytes,
            "synthetic valid header should pass");

    auto expect_throw = [](auto&& fn, const std::string& label) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "expected exception for " + label);
    };

    // Missing tensor
    {
        auto h = valid_hdr;
        h.tensors.erase("fc.weight");
        expect_throw([&] { (void)validate_dflash2_safetensors_header(h); }, "missing tensor");
    }
    // Extra unexpected tensor
    {
        auto h = valid_hdr;
        h.tensors.emplace("extra.weight", q4::TensorView{"BF16", {4}, off, 8, 0});
        expect_throw([&] { (void)validate_dflash2_safetensors_header(h); }, "extra tensor");
    }
    // Forbidden E8M0 dtype
    {
        auto h = valid_hdr;
        h.tensors.at("fc.weight").dtype = "F8_E8M0";
        expect_throw([&] { (void)validate_dflash2_safetensors_header(h); }, "forbidden E8M0 dtype");
    }
    // Wrong dtype (F32 instead of BF16)
    {
        auto h = valid_hdr;
        h.tensors.at("norm.weight").dtype = "F32";
        h.tensors.at("norm.weight").bytes *= 2u;
        expect_throw([&] { (void)validate_dflash2_safetensors_header(h); }, "wrong dtype F32");
    }
    // Wrong shape
    {
        auto h = valid_hdr;
        h.tensors.at("layers.0.self_attn.k_proj.weight").shape = {512, 2048};
        expect_throw([&] { (void)validate_dflash2_safetensors_header(h); }, "wrong shape");
    }
    // Truncated bytes
    {
        auto h = valid_hdr;
        h.tensors.at("hidden_norm.weight").bytes -= 2u;
        expect_throw([&] { (void)validate_dflash2_safetensors_header(h); }, "truncated bytes");
    }

    std::cout << "[PASS] header_validation_negative_cases\n";
}

void test_cpu_primitives() {
    // 1. Standard RMSNorm (use_gemma_norm = false: weight 0 => output 0; weight 2 => 2x)
    {
        std::vector<uint16_t> x = {
            dflash2_f32_to_bf16_bits(3.0f),
            dflash2_f32_to_bf16_bits(4.0f),
            dflash2_f32_to_bf16_bits(0.0f),
            dflash2_f32_to_bf16_bits(0.0f),
        };
        std::vector<uint16_t> w = {
            dflash2_f32_to_bf16_bits(0.0f),
            dflash2_f32_to_bf16_bits(2.0f),
            dflash2_f32_to_bf16_bits(1.0f),
            dflash2_f32_to_bf16_bits(1.0f),
        };
        std::vector<uint16_t> out(4);
        dflash2_rms_norm_cpu(x, w, out, 1, 4, 1e-6f);
        // mean(x^2) = 25 / 4 = 6.25, rms = 2.5
        require_near(dflash2_bf16_bits_to_f32(out[0]), 0.0, 1e-6, "standard RMSNorm w=0 must be 0");
        require_near(dflash2_bf16_bits_to_f32(out[1]), (4.0 / 2.5) * 2.0, 0.02, "standard RMSNorm w=2");
    }

    // 2. NeoX RoPE (pos=0 identity; pos=7 norm preservation & exact rotation)
    {
        constexpr size_t D = 128;
        std::vector<uint16_t> x(2 * D);
        std::mt19937 rng(123);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < 2 * D; ++i) x[i] = dflash2_f32_to_bf16_bits(dist(rng));
        std::vector<int32_t> pos = {0, 17};
        std::vector<uint16_t> out(2 * D);
        dflash2_rope_neox_cpu(x, pos, out, 2, 1, D, kDFlash2RopeTheta);
        // pos=0 is exact identity
        for (size_t i = 0; i < D; ++i) {
            require(out[i] == x[i], "NeoX RoPE pos=0 must be exact identity");
        }
        // pos=17 preserves pairwise L2 norm for each (i, i + 64)
        for (size_t i = 0; i < D / 2; ++i) {
            const float x1 = dflash2_bf16_bits_to_f32(x[D + i]);
            const float x2 = dflash2_bf16_bits_to_f32(x[D + D / 2 + i]);
            const float y1 = dflash2_bf16_bits_to_f32(out[D + i]);
            const float y2 = dflash2_bf16_bits_to_f32(out[D + D / 2 + i]);
            require_near(std::hypot(y1, y2), std::hypot(x1, x2), 0.03, "NeoX RoPE pair norm");
        }
    }

    // 3. Grouped Dynamic Causal Conv: verifies block-boundary isolation at m = 0
    {
        constexpr size_t H = 32, Gsz = 16, G = 2, blk = 4, M = 8;
        std::vector<uint16_t> x(M * H, dflash2_f32_to_bf16_bits(1.0f));
        // Make token 3 (last token of block 0) huge to verify token 4 (m=0 of block 1) ignores it!
        for (size_t c = 0; c < H; ++c) x[3 * H + c] = dflash2_f32_to_bf16_bits(100.0f);
        std::vector<uint16_t> delta(M * 2 * 2 * G, dflash2_f32_to_bf16_bits(0.5f));
        std::vector<uint16_t> base(2 * 2 * H, dflash2_f32_to_bf16_bits(1.0f));
        std::vector<uint16_t> out(M * H);
        dflash2_grouped_dynamic_conv_cpu(x, delta, base, out, M, blk, /*side=*/0, H, Gsz);
        // Token 4 is m = 0 of block 1: must equal (1.0 + 0.5) * 1.0 = 1.5, NOT 1.5 + 1.5*100!
        require_near(dflash2_bf16_bits_to_f32(out[4 * H]), 1.5, 1e-4, "conv block boundary isolation");
        // Token 5 is m = 1 of block 1: (1.5)*1.0 + (1.5)*1.0 = 3.0
        require_near(dflash2_bf16_bits_to_f32(out[5 * H]), 3.0, 1e-4, "conv tap1 inside block");
    }

    // 4. Causal Sliding-Window GQA: causality + sliding window W_left + kv_valid_start
    {
        constexpr size_t Hq = 4, Hkv = 2, D = 8, W = 8, blk = 4;
        std::vector<uint16_t> q(blk * Hq * D, dflash2_f32_to_bf16_bits(0.5f));
        std::vector<uint16_t> k_self(blk * Hkv * D, dflash2_f32_to_bf16_bits(0.25f));
        std::vector<uint16_t> v_self(blk * Hkv * D, dflash2_f32_to_bf16_bits(1.0f));
        std::vector<uint16_t> k_ring(Hkv * W * D, dflash2_f32_to_bf16_bits(0.25f));
        std::vector<uint16_t> v_ring(Hkv * W * D, dflash2_f32_to_bf16_bits(2.0f));

        // Put distinct values at ring slot 0 (which corresponds to pos=0 or pos=8)
        // At P = 10, W = 8 (W_left = 7):
        //   q_pos[0] = 10 -> window [3, 9], self [10].
        //   kv_valid_start = 6 -> only context [6, 9] visible (ring slots 6,7,0,1).
        for (size_t kvh = 0; kvh < Hkv; ++kvh) {
            for (size_t p = 2; p < 6; ++p) {
                for (size_t d = 0; d < D; ++d) {
                    // Put poison value at positions < kv_valid_start=6
                    v_ring[(kvh * W + (p % W)) * D + d] = dflash2_f32_to_bf16_bits(999.0f);
                }
            }
        }
        std::vector<uint16_t> out1(blk * Hq * D);
        dflash2_sliding_gqa_cpu(q, k_self, v_self, k_ring, v_ring, out1,
                                blk, /*prefix_len=*/10, /*kv_valid_start=*/6, Hq, Hkv, D, W);
        // Must not see 999.0 from positions 3..5! All visible V are 2.0 (4 ctx) or 1.0 (1 self) -> 1.8
        require_near(dflash2_bf16_bits_to_f32(out1[0]), 1.8, 0.05, "sliding GQA kv_valid_start masking");

        // Causality check: mutate future self-KV (m=1..3) massively; m=0 output must be bit-exact!
        for (size_t j = 1; j < blk; ++j) {
            for (size_t i = 0; i < Hkv * D; ++i) {
                v_self[j * Hkv * D + i] = dflash2_f32_to_bf16_bits(-500.0f);
            }
        }
        std::vector<uint16_t> out2(blk * Hq * D);
        dflash2_sliding_gqa_cpu(q, k_self, v_self, k_ring, v_ring, out2,
                                blk, /*prefix_len=*/10, /*kv_valid_start=*/6, Hq, Hkv, D, W);
        for (size_t i = 0; i < Hq * D; ++i) {
            require(out1[i] == out2[i], "sliding GQA must be strictly causal at m=0");
        }
    }

    // 5. Low-Rank Candidate Selector (greedy & stochastic)
    {
        constexpr size_t V = 32, R = 16, K = 4, gamma = 3;
        std::vector<uint16_t> hp(gamma * R, dflash2_f32_to_bf16_bits(1.0f));
        std::vector<uint16_t> pred_cb(V * R, dflash2_f32_to_bf16_bits(0.0f));
        std::vector<uint16_t> succ_cb(V * R, dflash2_f32_to_bf16_bits(0.0f));
        // Anchor = 1 -> boosts token 5 at e=0; token 5 -> boosts token 12 at e=1; token 12 -> boosts token 20 at e=2
        for (size_t r = 0; r < R; ++r) {
            pred_cb[1 * R + r] = dflash2_f32_to_bf16_bits(1.0f);
            succ_cb[5 * R + r] = dflash2_f32_to_bf16_bits(1.0f);
            pred_cb[5 * R + r] = dflash2_f32_to_bf16_bits(-1.0f);
            succ_cb[12 * R + r] = dflash2_f32_to_bf16_bits(-1.0f);
            pred_cb[12 * R + r] = dflash2_f32_to_bf16_bits(0.5f);
            succ_cb[20 * R + r] = dflash2_f32_to_bf16_bits(2.0f);
        }
        std::vector<int32_t> cand_ids = {
            2, 5, 3, 4,
            10, 11, 12, 13,
            18, 19, 20, 21,
        };
        // Make unary prefer index 0 slightly (+1.0), but transition (+16.0) must flip choice to 5 -> 12 -> 20!
        std::vector<float> unary = {
            1.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f,
        };
        std::vector<int32_t> draft_ids(gamma);
        std::vector<float> probs(gamma * K);
        dflash2_candidate_selector_cpu(
            hp, cand_ids, unary, pred_cb, succ_cb, /*anchor=*/1, gamma,
            /*greedy=*/true, 0.0f, {}, draft_ids, probs, V, R, K);
        require(draft_ids == std::vector<int32_t>({5, 12, 20}),
                "greedy selector must follow transition chain 1 -> 5 -> 12 -> 20");
        require_near(probs[1], 1.0, 1e-6, "greedy one-hot prob e=0");
        require_near(probs[4 + 2], 1.0, 1e-6, "greedy one-hot prob e=1");
        require_near(probs[8 + 2], 1.0, 1e-6, "greedy one-hot prob e=2");

        // Stochastic draw with T=2.0
        std::vector<double> u_lo = {0.0, 0.0, 0.0};
        std::vector<double> u_hi = {0.99999, 0.99999, 0.99999};
        std::vector<int32_t> s_lo(gamma), s_hi(gamma);
        dflash2_candidate_selector_cpu(
            hp, cand_ids, unary, pred_cb, succ_cb, /*anchor=*/1, gamma,
            /*greedy=*/false, 2.0f, u_lo, s_lo, probs, V, R, K);
        for (size_t e = 0; e < gamma; ++e) {
            double sum = 0.0;
            for (size_t c = 0; c < K; ++c) {
                require(probs[e * K + c] >= 0.0f && probs[e * K + c] <= 1.0f, "prob in [0,1]");
                sum += probs[e * K + c];
            }
            require_near(sum, 1.0, 1e-5, "stochastic selector probs must sum to 1");
        }
        dflash2_candidate_selector_cpu(
            hp, cand_ids, unary, pred_cb, succ_cb, /*anchor=*/1, gamma,
            /*greedy=*/false, 2.0f, u_hi, s_hi, {}, V, R, K);
        require(s_lo[0] == 2 && s_hi[0] == 4, "stochastic CDF endpoints mismatch");
    }

    std::cout << "[PASS] cpu_primitives\n";
}

void test_w8_lm_head_and_topk_cpu() {
    // 1. Per-row symmetric INT8 quantization + zero-row handling + dequantization accuracy.
    constexpr size_t M = 4;
    constexpr size_t N = 128;
    constexpr size_t K = 64;
    constexpr size_t TopK = 16;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<uint16_t> w_bf16(N * K, 0u);
    std::vector<uint16_t> x_bf16(M * K, 0u);
    for (size_t k = 0; k < M * K; ++k) {
        x_bf16[k] = dflash2_f32_to_bf16_bits(dist(rng));
    }
    // Keep row 0 all-zeros; populate rows 1..N-1 randomly.
    for (size_t r = 1; r < N; ++r) {
        for (size_t k = 0; k < K; ++k) {
            w_bf16[r * K + k] = dflash2_f32_to_bf16_bits(dist(rng));
        }
    }
    // Plant a strongly aligned row 37 for x[0] so Top-1 is unambiguously row 37.
    for (size_t k = 0; k < K; ++k) {
        w_bf16[37u * K + k] = dflash2_f32_to_bf16_bits(dflash2_bf16_bits_to_f32(x_bf16[k]) * 2.0f);
    }

    std::vector<int8_t> w_i8(N * K, 0);
    std::vector<float> w_scales(N, -1.0f);
    dflash2_quantize_lm_head_w8_cpu(w_bf16, w_i8, w_scales, N, K);

    require(w_scales[0] == 0.0f, "zero row must produce 0.0f scale");
    for (size_t k = 0; k < K; ++k) {
        require(w_i8[k] == 0, "zero row must quantize to all 0s");
    }
    for (size_t r = 1; r < N; ++r) {
        float amax = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            amax = std::fmax(amax, std::fabs(dflash2_bf16_bits_to_f32(w_bf16[r * K + k])));
        }
        require(w_scales[r] > 0.0f && std::isfinite(w_scales[r]), "non-zero row scale must be positive finite");
        require_near(w_scales[r], amax / 127.0f, 1e-6, "per-row FP32 scale exactness");
        for (size_t k = 0; k < K; ++k) {
            const int qv = static_cast<int>(w_i8[r * K + k]);
            require(qv >= -127 && qv <= 127, "symmetric INT8 in [-127, 127]");
            const float orig = dflash2_bf16_bits_to_f32(w_bf16[r * K + k]);
            const float deq = static_cast<float>(w_i8[r * K + k]) * w_scales[r];
            require_near(deq, orig, 0.55 * static_cast<double>(w_scales[r]) + 1e-5,
                         "symmetric INT8 dequant error bound");
        }
    }

    // 2. Top-K numerical match against BF16 reference logits on synthetic matrix.
    std::vector<float> w8_vals(M * TopK);
    std::vector<int32_t> w8_ids(M * TopK);
    dflash2_lm_head_w8_topk_cpu(x_bf16, w_i8, w_scales, w8_vals, w8_ids, M, N, K, TopK);

    double max_logit_diff = 0.0;
    for (size_t m = 0; m < M; ++m) {
        std::vector<float> ref_logits(N);
        float ref_max = -std::numeric_limits<float>::infinity();
        for (size_t n = 0; n < N; ++n) {
            float dot = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                dot += dflash2_bf16_bits_to_f32(x_bf16[m * K + k]) *
                       dflash2_bf16_bits_to_f32(w_bf16[n * K + k]);
            }
            ref_logits[n] = dflash2_round_bf16_f32(dot);
            ref_max = std::fmax(ref_max, ref_logits[n]);
        }

        std::set<int32_t> row_seen;
        for (size_t c = 0; c < TopK; ++c) {
            const int32_t id = w8_ids[m * TopK + c];
            const float val = w8_vals[m * TopK + c];
            require(id >= 0 && static_cast<size_t>(id) < N, "W8 Top-K id in bounds");
            require(row_seen.insert(id).second, "W8 Top-K duplicate id");
            require(std::isfinite(val), "W8 Top-K value finite");
            if (c > 0u) {
                const float prev_v = w8_vals[m * TopK + c - 1u];
                const int32_t prev_id = w8_ids[m * TopK + c - 1u];
                require((prev_v > val) || (prev_v == val && prev_id < id),
                        "W8 Top-K must be sorted descending with lower-ID tie-break");
            }
            const double diff = std::fabs(static_cast<double>(val) - static_cast<double>(ref_logits[static_cast<size_t>(id)]));
            if (diff > max_logit_diff) max_logit_diff = diff;
        }
        require_near(w8_vals[m * TopK], ref_max, 0.5, "W8 Top-1 logit close to BF16 max");
    }
    require(w8_ids[0] == 37, "W8 Top-1 must recover planted row 37");
    require(max_logit_diff < 0.5, "W8 vs BF16 synthetic Top-K logit diff exceeded 0.5");

    // 3. Exact tie-break check (lower token ID wins on equal BF16-rounded logit).
    {
        constexpr size_t Nt = 8, Kt = 4, TopKt = 4;
        std::vector<uint16_t> xt(Kt, dflash2_f32_to_bf16_bits(1.0f));
        std::vector<uint16_t> wt(Nt * Kt, dflash2_f32_to_bf16_bits(0.5f));
        // Rows {1, 2, 5, 7} have higher identical value (2.0), others have 0.5.
        for (size_t r : {size_t{1}, size_t{2}, size_t{5}, size_t{7}}) {
            for (size_t k = 0; k < Kt; ++k) wt[r * Kt + k] = dflash2_f32_to_bf16_bits(2.0f);
        }
        std::vector<int8_t> wt_i8(Nt * Kt);
        std::vector<float> wt_sc(Nt);
        dflash2_quantize_lm_head_w8_cpu(wt, wt_i8, wt_sc, Nt, Kt);
        std::vector<float> tv(TopKt);
        std::vector<int32_t> tid(TopKt);
        dflash2_lm_head_w8_topk_cpu(xt, wt_i8, wt_sc, tv, tid, 1u, Nt, Kt, TopKt);
        require(tid == std::vector<int32_t>({1, 2, 5, 7}),
                "W8 Top-K tie-break must prefer lower token IDs");
    }

    std::cout << "[PASS] w8_lm_head_and_topk_cpu (max_logit_diff=" << max_logit_diff << ")\n";
}

void test_selector_top_p_and_expected_accept() {
    // 1. Reordered scores + nucleus top_p truncation + zero-mass guard at u=0.999999999999.
    {
        constexpr size_t V = 32, R = 8, K = 4, gamma = 2;
        std::vector<uint16_t> hp(gamma * R, dflash2_f32_to_bf16_bits(1.0f));
        std::vector<uint16_t> pred_cb(V * R, dflash2_f32_to_bf16_bits(0.0f));
        std::vector<uint16_t> succ_cb(V * R, dflash2_f32_to_bf16_bits(0.0f));
        // Anchor = 1, and every candidate token sets pred_cb = 1.0 so step 1 also reorders.
        // Unary favors c=0 (2.0), c=1 (1.5), c=2 (1.0), c=3 (0.5),
        // but bilinear transition boosts cand_ids[*, 2] by +5.0 -> 6.0 and cand_ids[*, 3] by +4.0 -> 4.5!
        // Reordered scores = {2.0, 1.5, 6.0, 4.5}; raw probs ~ {0.0146, 0.0089, 0.7984, 0.1781}.
        // At top_p = 0.85: keeps c=2 (0.7984 < 0.85) and c=3 (cum 0.9765 >= 0.85), zeroes c=0, 1!
        std::vector<int32_t> cand_ids = {
            4, 5, 6, 7,
            8, 9, 10, 11,
        };
        std::vector<float> unary = {
            2.0f, 1.5f, 1.0f, 0.5f,
            2.0f, 1.5f, 1.0f, 0.5f,
        };
        for (size_t r = 0; r < R; ++r) {
            pred_cb[1 * R + r] = dflash2_f32_to_bf16_bits(1.0f);
            pred_cb[6 * R + r] = dflash2_f32_to_bf16_bits(1.0f);
            pred_cb[7 * R + r] = dflash2_f32_to_bf16_bits(1.0f);
            // dot over R=8 of 1.0 * val: 0.625 * 8 = 5.0, 0.5 * 8 = 4.0
            succ_cb[6 * R + r] = dflash2_f32_to_bf16_bits(0.625f);
            succ_cb[7 * R + r] = dflash2_f32_to_bf16_bits(0.5f);
            succ_cb[10 * R + r] = dflash2_f32_to_bf16_bits(0.625f);
            succ_cb[11 * R + r] = dflash2_f32_to_bf16_bits(0.5f);
        }

        const std::vector<std::vector<double>> test_uniforms = {
            {0.0, 0.0},
            {0.5, 0.5},
            {0.999999999999, 0.999999999999},
            {1.0, 1.0},
            {-0.25, std::numeric_limits<double>::quiet_NaN()},
        };
        for (const auto& u : test_uniforms) {
            std::vector<int32_t> draft_ids(gamma);
            std::vector<float> probs(gamma * K);
            float exp_acc = -1.0f;
            dflash2_candidate_selector_cpu(
                hp, cand_ids, unary, pred_cb, succ_cb, /*anchor=*/1, gamma,
                /*greedy=*/false, /*temperature=*/1.0f, u, draft_ids, probs,
                V, R, K, /*top_p=*/0.85f, &exp_acc);

            double running = 1.0;
            double expected_ea = 0.0;
            for (size_t e = 0; e < gamma; ++e) {
                require(probs[e * K + 0] == 0.0f && probs[e * K + 1] == 0.0f,
                        "top_p must zero reordered low-prob candidates c=0,1");
                require(probs[e * K + 2] > 0.0f && probs[e * K + 3] > 0.0f,
                        "top_p must keep reordered high-prob candidates c=2,3");
                double sum = 0.0;
                size_t chosen_c = K;
                for (size_t c = 0; c < K; ++c) {
                    sum += probs[e * K + c];
                    if (cand_ids[e * K + c] == draft_ids[e]) chosen_c = c;
                }
                require_near(sum, 1.0, 1e-5, "top_p normalized out_probs must sum to 1.0");
                require(chosen_c < K, "chosen draft_id must be in cand_ids");
                require(probs[e * K + chosen_c] > 0.0f,
                        "q[chosen] > 0 invariant violated (zero-mass candidate sampled!)");
                running *= static_cast<double>(probs[e * K + chosen_c]);
                expected_ea += running;
            }
            require(std::isfinite(exp_acc) && exp_acc >= 0.0f &&
                        exp_acc <= static_cast<float>(gamma),
                    "stochastic out_expected_accept must be in [0, gamma]");
            require_near(exp_acc, expected_ea, 1e-5, "stochastic out_expected_accept exactness");
        }
    }

    // 2. Zero-mass trailing candidates NEVER sampled at u=0.999999999999 (including middle nonzero c=1)
    //    AND exact tie-break favoring lower c.
    {
        constexpr size_t V = 16, R = 8, K = 4, gamma = 1;
        std::vector<uint16_t> hp(gamma * R, dflash2_f32_to_bf16_bits(0.0f));
        std::vector<uint16_t> pred_cb(V * R, dflash2_f32_to_bf16_bits(0.0f));
        std::vector<uint16_t> succ_cb(V * R, dflash2_f32_to_bf16_bits(0.0f));
        std::vector<int32_t> cand_ids = {10, 11, 12, 13};

        // 2a. All equal scores -> tie-break must prefer lower c (c=0,1 kept for top_p=0.4; c=2,3 zeroed).
        std::vector<float> equal_unary = {0.0f, 0.0f, 0.0f, 0.0f};
        std::vector<int32_t> draft_ids(1);
        std::vector<float> probs(K);
        std::vector<double> u_hi = {0.999999999999};
        float exp_acc = -1.0f;
        dflash2_candidate_selector_cpu(
            hp, cand_ids, equal_unary, pred_cb, succ_cb, /*anchor=*/0, gamma,
            /*greedy=*/false, 1.0f, u_hi, draft_ids, probs, V, R, K, /*top_p=*/0.4f, &exp_acc);
        require_near(probs[0], 0.5, 1e-5, "tie-break keeps c=0");
        require_near(probs[1], 0.5, 1e-5, "tie-break keeps c=1");
        require(probs[2] == 0.0f && probs[3] == 0.0f, "tie-break zeroes tail c=2,3");
        require(draft_ids[0] == 11, "u=0.999999999999 must pick last nonzero c=1, never zeroed tail");
        require_near(exp_acc, 0.5, 1e-5, "expected accept for single step p=0.5");

        // 2b. Single top candidate at middle index c=1 (c=0,2,3 all zeroed under top_p=0.5).
        std::vector<float> mid_unary = {0.0f, 10.0f, 0.0f, 0.0f};
        dflash2_candidate_selector_cpu(
            hp, cand_ids, mid_unary, pred_cb, succ_cb, /*anchor=*/0, gamma,
            /*greedy=*/false, 1.0f, u_hi, draft_ids, probs, V, R, K, /*top_p=*/0.5f, &exp_acc);
        require(probs[0] == 0.0f && probs[2] == 0.0f && probs[3] == 0.0f,
                "only middle c=1 should remain nonzero");
        require_near(probs[1], 1.0, 1e-5, "single surviving candidate renormalizes to 1.0");
        require(draft_ids[0] == 11, "u=0.999999999999 must sample middle nonzero c=1");
        require_near(exp_acc, 1.0, 1e-5, "single surviving candidate expected accept == 1.0");

        // 2c. top_p <= 0 or >= 1 disables truncation.
        std::vector<float> probs_no_trunc(K);
        dflash2_candidate_selector_cpu(
            hp, cand_ids, equal_unary, pred_cb, succ_cb, /*anchor=*/0, gamma,
            /*greedy=*/false, 1.0f, u_hi, draft_ids, probs_no_trunc, V, R, K, /*top_p=*/0.0f, nullptr);
        for (size_t c = 0; c < K; ++c) {
            require_near(probs_no_trunc[c], 0.25, 1e-5, "top_p=0 disables truncation");
        }
        require(draft_ids[0] == 13, "untruncated u=0.999999999999 picks last candidate c=3");
    }

    // 3. Greedy mode out_expected_accept in [0, gamma] exactness.
    {
        constexpr size_t V = 16, R = 8, K = 4, gamma = 3;
        std::vector<uint16_t> hp(gamma * R, dflash2_f32_to_bf16_bits(0.0f));
        std::vector<uint16_t> pred_cb(V * R, dflash2_f32_to_bf16_bits(0.0f));
        std::vector<uint16_t> succ_cb(V * R, dflash2_f32_to_bf16_bits(0.0f));
        std::vector<int32_t> cand_ids = {
            0, 1, 2, 3,
            4, 5, 6, 7,
            8, 9, 10, 11,
        };
        std::vector<float> equal_unary(gamma * K, 0.0f);
        std::vector<int32_t> draft_ids(gamma);
        float exp_acc_eq = -1.0f;
        dflash2_candidate_selector_cpu(
            hp, cand_ids, equal_unary, pred_cb, succ_cb, /*anchor=*/0, gamma,
            /*greedy=*/true, 0.0f, {}, draft_ids, {}, V, R, K, 1.0f, &exp_acc_eq);
        // step_conf = 0.25 -> 0.25 + 0.0625 + 0.015625 = 0.328125
        require(exp_acc_eq >= 0.0f && exp_acc_eq <= static_cast<float>(gamma),
                "greedy exp_acc in [0, gamma]");
        require_near(exp_acc_eq, 0.328125, 1e-5, "greedy equal-score exp_acc");

        std::vector<float> peaked_unary = {
            20.0f, 0.0f, 0.0f, 0.0f,
            20.0f, 0.0f, 0.0f, 0.0f,
            20.0f, 0.0f, 0.0f, 0.0f,
        };
        float exp_acc_hi = -1.0f;
        dflash2_candidate_selector_cpu(
            hp, cand_ids, peaked_unary, pred_cb, succ_cb, /*anchor=*/0, gamma,
            /*greedy=*/true, 0.0f, {}, draft_ids, {}, V, R, K, 1.0f, &exp_acc_hi);
        require(exp_acc_hi > 2.999f && exp_acc_hi <= static_cast<float>(gamma),
                "greedy peaked-score exp_acc near gamma");
    }

    std::cout << "[PASS] selector_top_p_and_expected_accept\n";
}

void test_synthetic_end_to_end_and_rollback() {
    DFlash2CpuWeights w{};
    w.cfg.num_layers = 2;
    w.cfg.hidden_size = 64;
    w.cfg.intermediate_size = 128;
    w.cfg.target_feature_dim = 5 * 64;
    w.cfg.num_q_heads = 4;
    w.cfg.num_kv_heads = 2;
    w.cfg.head_dim = 16;
    w.cfg.sliding_window = 16;
    w.cfg.conv_group_size = 16;
    w.cfg.selector_rank = 16;
    w.cfg.selector_top_k = 8;
    w.cfg.vocab_size = 64;
    w.cfg.mask_token_id = 63;

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    auto rand_vec = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = dflash2_f32_to_bf16_bits(nd(rng));
        return v;
    };
    auto ones_vec = [&](size_t n) {
        return std::vector<uint16_t>(n, dflash2_f32_to_bf16_bits(1.0f));
    };

    const auto& c = w.cfg;
    w.fc_weight = rand_vec(c.hidden_size * c.target_feature_dim);
    w.hidden_norm = ones_vec(c.hidden_size);
    w.norm = ones_vec(c.hidden_size);
    w.selector_hidden_proj = rand_vec(c.selector_rank * c.hidden_size);
    w.selector_pred_codebook = rand_vec(c.vocab_size * c.selector_rank);
    w.selector_succ_codebook = rand_vec(c.vocab_size * c.selector_rank);
    w.layers.resize(c.num_layers);
    const size_t conv_proj_dim = 2u * kDFlash2ConvKernelSize * (c.hidden_size / c.conv_group_size);
    for (size_t l = 0; l < c.num_layers; ++l) {
        auto& lw = w.layers[l];
        lw.input_layernorm = ones_vec(c.hidden_size);
        lw.post_attention_layernorm = ones_vec(c.hidden_size);
        lw.q_proj = rand_vec(c.num_q_heads * c.head_dim * c.hidden_size);
        lw.k_proj = rand_vec(c.num_kv_heads * c.head_dim * c.hidden_size);
        lw.v_proj = rand_vec(c.num_kv_heads * c.head_dim * c.hidden_size);
        lw.o_proj = rand_vec(c.hidden_size * c.num_q_heads * c.head_dim);
        lw.q_norm = ones_vec(c.head_dim);
        lw.k_norm = ones_vec(c.head_dim);
        lw.attn_conv_base = rand_vec(2u * kDFlash2ConvKernelSize * c.hidden_size);
        lw.attn_conv_proj = rand_vec(conv_proj_dim * c.hidden_size);
        lw.mlp_conv_base = rand_vec(2u * kDFlash2ConvKernelSize * c.hidden_size);
        lw.mlp_conv_proj = rand_vec(conv_proj_dim * c.hidden_size);
        lw.mlp_gate_proj = rand_vec(c.intermediate_size * c.hidden_size);
        lw.mlp_up_proj = rand_vec(c.intermediate_size * c.hidden_size);
        lw.mlp_down_proj = rand_vec(c.hidden_size * c.intermediate_size);
    }

    const auto embed = rand_vec(c.vocab_size * c.hidden_size);
    const auto lm_head = rand_vec(c.vocab_size * c.hidden_size);

    // Commit 20 tokens (> sliding_window=16 to test ring wrap-around), then commit 3 accepted tokens
    // and verify rollback semantics: uncommitted positions 23..27 never pollute ring!
    DFlash2CpuKvCache kv1{}, kv2{};
    kv1.init(c);
    kv2.init(c);
    const auto aux_prefill = rand_vec(20u * c.target_feature_dim);
    const auto aux_verify = rand_vec(8u * c.target_feature_dim);

    dflash2_commit_context_cpu(w, kv1, aux_prefill, 20u, 0);
    dflash2_commit_context_cpu(w, kv1, aux_verify, 3u, 20); // accept_len = 3

    // kv2 commits full 20 in two chunks (12 + 8) + 3 accepted -> must be 100% bit-exact with kv1!
    dflash2_commit_context_cpu(w, kv2, std::span<const uint16_t>(aux_prefill).subspan(0, 12u * c.target_feature_dim), 12u, 0);
    dflash2_commit_context_cpu(w, kv2, std::span<const uint16_t>(aux_prefill).subspan(12u * c.target_feature_dim, 8u * c.target_feature_dim), 8u, 12);
    dflash2_commit_context_cpu(w, kv2, aux_verify, 3u, 20);
    require(kv1.k_ring == kv2.k_ring && kv1.v_ring == kv2.v_ring,
            "chunked context commit must match single-shot ring state bit-for-bit");

    const auto res1 = dflash2_draft_block_cpu(w, kv1, embed, lm_head, /*anchor=*/7, /*prefix_len=*/23, 8);
    const auto res2 = dflash2_draft_block_cpu(w, kv2, embed, lm_head, /*anchor=*/7, /*prefix_len=*/23, 8);
    require(res1.draft_tokens.size() == 7u, "expected 7 draft tokens for block_size=8");
    require(res1.draft_tokens == res2.draft_tokens, "draft tokens must match bit-for-bit");
    require(res1.final_hidden == res2.final_hidden, "final hidden must match bit-for-bit");
    for (uint16_t bits : res1.final_hidden) {
        require(std::isfinite(dflash2_bf16_bits_to_f32(bits)), "non-finite value in final_hidden");
    }

    // Also test block_size = 4 and P = 0 (empty context).
    DFlash2CpuKvCache kv_empty{};
    kv_empty.init(c);
    const auto res_empty = dflash2_draft_block_cpu(w, kv_empty, embed, lm_head, /*anchor=*/3, /*prefix_len=*/0, 4);
    require(res_empty.draft_tokens.size() == 3u, "expected 3 draft tokens for block_size=4");
    for (uint16_t bits : res_empty.final_hidden) {
        require(std::isfinite(dflash2_bf16_bits_to_f32(bits)), "non-finite value at P=0");
    }

    std::cout << "[PASS] synthetic_end_to_end_and_rollback\n";
}

void test_real_checkpoint_validation(const std::filesystem::path& model_dir,
                                     const std::filesystem::path& target_model_dir = {}) {
    if (model_dir.empty()) {
        throw q4::test::TestSkip("Q4_DFLASH_MODEL_DIR unset");
    }
    const auto st_path = resolve_dflash2_safetensors_path(model_dir);
    if (!std::filesystem::exists(st_path)) {
        throw q4::test::TestSkip(st_path.string() + " absent");
    }

    const auto report = validate_dflash2_checkpoint(model_dir);
    require(report.checked_tensors == kDFlash2TensorCount,
            "real checkpoint must have exactly 81 tensors");
    require(report.bf16_bytes == kDFlash2ExpectedRawWeightBytes,
            "real checkpoint BF16 bytes mismatch");

    std::cout << "[PASS] real_checkpoint_validation "
              << "(tensors=" << report.checked_tensors
              << " bf16_bytes=" << report.bf16_bytes << ")\n";

    // End-to-end numerical match against PyTorch reference (RadixArk/SGLang c19e9c7d)
    // on real DFlash2 checkpoint + shard-32 embed_tokens & lm_head.
    constexpr const char* kShard32Name = "model-00032-of-00033.safetensors";
    std::filesystem::path shard32 = model_dir / kShard32Name;
    if (!std::filesystem::exists(shard32)) {
        if (!target_model_dir.empty()) {
            shard32 = target_model_dir / kShard32Name;
        } else {
            std::filesystem::path norm_dir = model_dir;
            if (!norm_dir.has_filename() && norm_dir.has_parent_path()) {
                norm_dir = norm_dir.parent_path();
            }
            shard32 = norm_dir.parent_path() / "Qwen4-35B-A3B-FP8" / kShard32Name;
        }
    }
    if (!std::filesystem::exists(shard32)) {
        std::cout << "[SKIP] real_checkpoint_golden_parity (target shard-32 absent: "
                  << shard32 << ")\n";
        return;
    }

    auto read_bf16_rows = [&](const q4::SafetensorsHeader& hdr, int fd,
                              const std::string& tname, int32_t row_idx,
                              uint16_t* dst) {
        const auto& tv = hdr.tensors.at(tname);
        const size_t row_bytes = kDFlash2HiddenSize * 2u;
        const size_t off = tv.offset + static_cast<size_t>(row_idx) * row_bytes;
        size_t done = 0;
        while (done < row_bytes) {
            const ssize_t n = ::pread(fd, reinterpret_cast<char*>(dst) + done,
                                      row_bytes - done, static_cast<off_t>(off + done));
            require(n > 0, "pread failed reading shard32 " + tname);
            done += static_cast<size_t>(n);
        }
    };

    const auto shdr = q4::read_safetensors_header(shard32);
    q4::test::ScopedFd sfd(::open(shard32.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    require(static_cast<bool>(sfd), "failed to open target shard32");

    // Populate a sparse embed table holding only anchor=791 and mask=248077 (zero RAM bloat).
    // Note: dflash2_draft_block_cpu indexes target_embed_tokens[tok * H]; we map anchor->0, mask->1
    // in a compact 2-row embed table by temporarily overriding w.cfg.vocab_size/mask_token_id for
    // the 5-layer backbone, then restoring real vocab_size=248320 for the Low-Rank Selector!
    DFlash2CpuWeights w = load_dflash2_cpu_weights(model_dir);
    constexpr int32_t kAnchor = 791;
    std::vector<uint16_t> two_embeds(2u * kDFlash2HiddenSize);
    read_bf16_rows(shdr, sfd.get(), "model.language_model.embed_tokens.weight", kAnchor,
                   two_embeds.data());
    read_bf16_rows(shdr, sfd.get(), "model.language_model.embed_tokens.weight", kDFlash2MaskTokenId,
                   two_embeds.data() + kDFlash2HiddenSize);

    constexpr size_t P = 4;
    std::vector<uint16_t> target_aux(P * kDFlash2TargetFeatureDim);
    for (size_t i = 0; i < target_aux.size(); ++i) {
        target_aux[i] = dflash2_f32_to_bf16_bits(std::sin(static_cast<float>(i) * 0.0013f) * 0.25f);
    }

    DFlash2CpuKvCache kv{};
    kv.init(w.cfg);
    std::vector<uint16_t> ctx_hidden;
    dflash2_commit_context_cpu(w, kv, target_aux, P, 0, &ctx_hidden);

    // Golden PyTorch ctx_hidden[0, :6]
    const std::array<float, 6> exp_ctx0 = {
        -0.29297f, -0.89453f, -0.61328f, -0.62891f, -0.60938f, -0.62109f};
    for (size_t i = 0; i < 6u; ++i) {
        require_near(dflash2_bf16_bits_to_f32(ctx_hidden[i]), exp_ctx0[i], 0.02,
                     "golden ctx_hidden[0," + std::to_string(i) + "]");
    }

    // Run full 5-layer DFlash2 forward on real weights using compact 2-row embed lookup.
    w.cfg.vocab_size = 2;
    w.cfg.mask_token_id = 1;
    const auto draft_backbone = dflash2_draft_block_cpu(
        w, kv, two_embeds, /*target_lm_head=*/{}, /*anchor_token_id=*/0,
        static_cast<int32_t>(P), kDFlash2BlockSize);
    w.cfg.vocab_size = kDFlash2VocabSize;
    w.cfg.mask_token_id = kDFlash2MaskTokenId;

    // Golden PyTorch final_hidden[1, :6] (tolerance accounts for 5-layer BF16 matmul
    // accumulation-order drift across large ~2e4 residual activations).
    const std::array<float, 6> exp_fh1 = {
        -0.625f, -7.0625f, -0.99219f, -0.37109f, 0.40234f, 3.90625f};
    std::cout << "[INFO] C++ final_hidden[0,:6]:";
    for (size_t i = 0; i < 6u; ++i)
        std::cout << " " << dflash2_bf16_bits_to_f32(draft_backbone.final_hidden[i]);
    std::cout << "\n[INFO] C++ final_hidden[1,:6]:";
    for (size_t i = 0; i < 6u; ++i)
        std::cout << " " << dflash2_bf16_bits_to_f32(draft_backbone.final_hidden[kDFlash2HiddenSize + i]);
    std::cout << "\n";
    for (size_t i = 0; i < 6u; ++i) {
        require_near(dflash2_bf16_bits_to_f32(draft_backbone.final_hidden[kDFlash2HiddenSize + i]),
                     exp_fh1[i], 0.25,
                     "golden final_hidden[1," + std::to_string(i) + "]");
    }

    // Verify real lm_head unary logits on golden Top-16 candidates + full Low-Rank Selector chain.
    const std::array<std::array<int32_t, 16>, 7> golden_cids = {{
        {311, 932, 25936, 3000, 33973, 29071, 475, 48162, 11041, 958, 7318, 11960, 364, 1429, 11203, 27778},
        {107645, 22195, 176591, 27368, 12724, 84582, 212749, 37383, 71164, 17639, 83155, 94379, 93854, 42838, 14381, 6388},
        {318, 198, 695, 220, 25, 62, 12, 888, 2228, 271, 11, 498, 1892, 15, 471, 791},
        {82, 50, 38, 19, 357, 326, 469, 16, 32, 11, 274, 220, 15, 5122, 1892, 20},
        {16, 17, 446, 1085, 1873, 3051, 466, 276, 1719, 319, 308, 371, 18927, 12, 3253, 279},
        {335, 279, 75, 264, 4779, 89, 16, 4220, 17, 2235, 25, 67, 18, 466, 70, 348},
        {68160, 27652, 172225, 71473, 26138, 28168, 79028, 31267, 15540, 66667, 238501, 78458, 242871, 71646, 43381, 82959},
    }};
    std::vector<int32_t> flat_cids(7u * 16u);
    std::vector<float> flat_unary(7u * 16u);
    std::vector<uint16_t> lm_row(kDFlash2HiddenSize);
    std::array<std::vector<uint16_t>, 7> step_lm_bf16;
    for (size_t e = 0; e < 7u; ++e) {
        step_lm_bf16[e].resize(16u * kDFlash2HiddenSize);
        const uint16_t* ph = draft_backbone.final_hidden.data() + (e + 1u) * kDFlash2HiddenSize;
        for (size_t c = 0; c < 16u; ++c) {
            const int32_t tok = golden_cids[e][c];
            flat_cids[e * 16u + c] = tok;
            read_bf16_rows(shdr, sfd.get(), "lm_head.weight", tok, lm_row.data());
            std::copy_n(lm_row.data(), kDFlash2HiddenSize,
                        step_lm_bf16[e].data() + c * kDFlash2HiddenSize);
            float dot = 0.0f;
            for (size_t d = 0; d < kDFlash2HiddenSize; ++d) {
                dot += dflash2_bf16_bits_to_f32(ph[d]) * dflash2_bf16_bits_to_f32(lm_row[d]);
            }
            flat_unary[e * 16u + c] = dflash2_round_bf16_f32(dot);
        }
    }
    sfd.reset();

    const auto pred_hidden = std::span<const uint16_t>(draft_backbone.final_hidden)
                                 .subspan(kDFlash2HiddenSize, 7u * kDFlash2HiddenSize);
    std::vector<uint16_t> hp(7u * kDFlash2SelectorRank);
    dflash2_linear_bf16_cpu(pred_hidden, w.selector_hidden_proj, hp,
                            7u, kDFlash2SelectorRank, kDFlash2HiddenSize);
    std::vector<int32_t> greedy_draft(7u);
    std::vector<float> greedy_probs(7u * 16u);
    dflash2_candidate_selector_cpu(
        hp, flat_cids, flat_unary,
        w.selector_pred_codebook, w.selector_succ_codebook,
        kAnchor, 7u, /*greedy=*/true, 0.0f, {}, greedy_draft, greedy_probs);

    const std::vector<int32_t> exp_greedy = {3000, 14381, 888, 469, 16, 17, 27652};
    require(greedy_draft == exp_greedy, "golden 7-token greedy selector path mismatch vs PyTorch!");
    std::cout << "[PASS] real_checkpoint_golden_parity (7/7 greedy tokens bit-exact vs PyTorch!)\n";

    // Verify W8A16 quantization + W8A16 Top-K on real shard-32 golden candidates reproduces
    // all 7/7 golden greedy draft tokens bit-exact!
    std::vector<int32_t> w8_flat_cids(7u * 16u);
    std::vector<float> w8_flat_unary(7u * 16u);
    std::vector<int8_t> step_w8(16u * kDFlash2HiddenSize);
    std::vector<float> step_scales(16u);
    std::vector<float> step_vals(16u);
    std::vector<int32_t> step_local_ids(16u);
    double w8_max_logit_diff = 0.0;
    for (size_t e = 0; e < 7u; ++e) {
        dflash2_quantize_lm_head_w8_cpu(
            step_lm_bf16[e], step_w8, step_scales, 16u, kDFlash2HiddenSize);
        const auto ph_e = pred_hidden.subspan(e * kDFlash2HiddenSize, kDFlash2HiddenSize);
        dflash2_lm_head_w8_topk_cpu(
            ph_e, step_w8, step_scales, step_vals, step_local_ids,
            /*m=*/1u, /*n=*/16u, kDFlash2HiddenSize, /*top_k=*/16u);
        for (size_t c = 0; c < 16u; ++c) {
            const size_t local = static_cast<size_t>(step_local_ids[c]);
            require(local < 16u, "W8 golden local candidate index out of range");
            w8_flat_cids[e * 16u + c] = golden_cids[e][local];
            w8_flat_unary[e * 16u + c] = step_vals[c];
            const double diff = std::fabs(
                static_cast<double>(step_vals[c]) -
                static_cast<double>(flat_unary[e * 16u + local]));
            if (diff > w8_max_logit_diff) w8_max_logit_diff = diff;
        }
    }
    require(w8_max_logit_diff < 0.5, "W8A16 golden unary logit diff exceeded 0.5");

    std::vector<int32_t> w8_greedy_draft(7u);
    std::vector<float> w8_greedy_probs(7u * 16u);
    float w8_exp_acc = -1.0f;
    dflash2_candidate_selector_cpu(
        hp, w8_flat_cids, w8_flat_unary,
        w.selector_pred_codebook, w.selector_succ_codebook,
        kAnchor, 7u, /*greedy=*/true, 0.0f, {}, w8_greedy_draft, w8_greedy_probs,
        kDFlash2VocabSize, kDFlash2SelectorRank, kDFlash2SelectorTopK, 1.0f, &w8_exp_acc);
    require(w8_greedy_draft == exp_greedy,
            "W8A16 golden 7-token greedy selector path mismatch vs PyTorch!");
    require(std::isfinite(w8_exp_acc) && w8_exp_acc >= 0.0f && w8_exp_acc <= 7.0f,
            "W8A16 golden exp_acc out of [0, 7]");
    std::cout << "[PASS] real_checkpoint_w8a16_golden_parity "
              << "(7/7 greedy tokens bit-exact, max_logit_diff=" << w8_max_logit_diff
              << ", exp_acc=" << w8_exp_acc << ")\n";
}

void test_precompute_and_scatter_cpu() {
    DFlash2CpuWeights w{};
    w.cfg.num_layers = 2;
    w.cfg.hidden_size = 64;
    w.cfg.intermediate_size = 128;
    w.cfg.target_feature_dim = 5 * 64;
    w.cfg.num_q_heads = 4;
    w.cfg.num_kv_heads = 2;
    w.cfg.head_dim = 16;
    w.cfg.sliding_window = 16;
    w.cfg.conv_group_size = 16;
    w.cfg.selector_rank = 16;
    w.cfg.selector_top_k = 8;
    w.cfg.vocab_size = 64;
    w.cfg.mask_token_id = 63;

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.15f);
    auto rand_vec = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = dflash2_f32_to_bf16_bits(nd(rng));
        return v;
    };
    const auto& c = w.cfg;
    w.fc_weight = rand_vec(c.hidden_size * c.target_feature_dim);
    w.hidden_norm = std::vector<uint16_t>(c.hidden_size, dflash2_f32_to_bf16_bits(1.0f));
    w.layers.resize(c.num_layers);
    for (size_t l = 0; l < c.num_layers; ++l) {
        w.layers[l].k_proj = rand_vec(c.num_kv_heads * c.head_dim * c.hidden_size);
        w.layers[l].v_proj = rand_vec(c.num_kv_heads * c.head_dim * c.hidden_size);
        w.layers[l].k_norm = std::vector<uint16_t>(c.head_dim, dflash2_f32_to_bf16_bits(1.0f));
    }

    // 1. B=1 blk=8 partial accept (accept_len = 3): precompute all 8, scatter only 0..2.
    {
        const auto aux = rand_vec(8u * c.target_feature_dim);
        DFlash2CpuKvCache ref_kv{}, pre_kv{};
        ref_kv.init(c);
        pre_kv.init(c);
        // Seed rings with distinct non-zero sentinel to verify uncommitted slots 3..7 stay untouched.
        std::fill(ref_kv.k_ring.begin(), ref_kv.k_ring.end(), dflash2_f32_to_bf16_bits(3.25f));
        std::fill(ref_kv.v_ring.begin(), ref_kv.v_ring.end(), dflash2_f32_to_bf16_bits(-2.5f));
        pre_kv.k_ring = ref_kv.k_ring;
        pre_kv.v_ring = ref_kv.v_ring;

        dflash2_commit_context_cpu(w, ref_kv, aux, /*num_tokens=*/3u, /*start_pos=*/14);

        const std::array<int32_t, 1> spos = {14};
        const std::array<int32_t, 1> ntok = {3};
        const std::array<int32_t, 1> slot = {0};
        const auto staged = dflash2_precompute_context_cpu(w, aux, /*B=*/1u, /*blk=*/8u, spos);
        std::vector<DFlash2CpuKvCache> pool = {pre_kv};
        dflash2_scatter_precomputed_kv_cpu(staged, pool, ntok, slot, spos);

        require(pool[0].k_ring == ref_kv.k_ring && pool[0].v_ring == ref_kv.v_ring,
                "B=1 two-phase precompute+scatter must match single-shot commit bit-for-bit");
    }

    // 2. B=2 blk=4 step-major with ring wrap-around, partial accept, and negative-slot skip.
    {
        constexpr size_t B = 2, Blk = 4;
        const auto aux0 = rand_vec(Blk * c.target_feature_dim);
        const auto aux1 = rand_vec(Blk * c.target_feature_dim);
        std::vector<uint16_t> step_major(B * Blk * c.target_feature_dim);
        for (size_t t = 0; t < Blk; ++t) {
            std::copy_n(aux0.data() + t * c.target_feature_dim, c.target_feature_dim,
                        step_major.data() + (t * B + 0u) * c.target_feature_dim);
            std::copy_n(aux1.data() + t * c.target_feature_dim, c.target_feature_dim,
                        step_major.data() + (t * B + 1u) * c.target_feature_dim);
        }

        std::vector<DFlash2CpuKvCache> ref_pool(2), pre_pool(2);
        for (size_t i = 0; i < 2; ++i) {
            ref_pool[i].init(c);
            pre_pool[i].init(c);
            std::fill(ref_pool[i].k_ring.begin(), ref_pool[i].k_ring.end(), dflash2_f32_to_bf16_bits(1.5f));
            pre_pool[i].k_ring = ref_pool[i].k_ring;
        }
        dflash2_commit_context_cpu(w, ref_pool[0], aux0, /*num_tokens=*/4u, /*start_pos=*/15);
        dflash2_commit_context_cpu(w, ref_pool[1], aux1, /*num_tokens=*/2u, /*start_pos=*/6);

        const std::array<int32_t, 2> spos = {15, 6};
        const std::array<int32_t, 2> ntok = {4, 2};
        const std::array<int32_t, 2> slots = {0, 1};
        const auto staged = dflash2_precompute_context_cpu(w, step_major, B, Blk, spos);
        dflash2_scatter_precomputed_kv_cpu(staged, pre_pool, ntok, slots, spos);
        require(pre_pool[0].k_ring == ref_pool[0].k_ring &&
                    pre_pool[0].v_ring == ref_pool[0].v_ring &&
                    pre_pool[1].k_ring == ref_pool[1].k_ring &&
                    pre_pool[1].v_ring == ref_pool[1].v_ring,
                "B=2 step-major two-phase precompute+scatter must match eager commit bit-for-bit");

        // Negative kv_slot skip & negative start_pos skip must leave pool untouched.
        const std::array<int32_t, 2> skip_slots = {-1, 1};
        const std::array<int32_t, 2> skip_spos = {0, -1};
        dflash2_scatter_precomputed_kv_cpu(staged, pre_pool, {}, skip_slots, skip_spos);
        require(pre_pool[0].k_ring == ref_pool[0].k_ring &&
                    pre_pool[1].k_ring == ref_pool[1].k_ring,
                "negative kv_slot / start_pos must not mutate KV cache");
    }

    std::cout << "[PASS] precompute_and_scatter_cpu\n";
}

void test_sliding_gqa_full_window_2048_cpu() {
    constexpr size_t Hq = kDFlash2NumQHeads;      // 16
    constexpr size_t Hkv = kDFlash2NumKVHeads;    // 2
    constexpr size_t Gqa = Hq / Hkv;              // 8
    constexpr size_t D = kDFlash2HeadDim;         // 128
    constexpr size_t W = kDFlash2SlidingWindow;   // 2048
    constexpr int32_t WLeft = static_cast<int32_t>(W - 1u); // 2047
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    // Deterministic production-size KV ring [Hkv=2, W=2048, D=128] and max block=8 Q/K/V.
    std::mt19937 rng(20482100);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    auto make_buf = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = dflash2_f32_to_bf16_bits(dist(rng));
        return v;
    };

    const std::vector<uint16_t> k_ring_base = make_buf(Hkv * W * D);
    const std::vector<uint16_t> v_ring_base = make_buf(Hkv * W * D);
    const std::vector<uint16_t> q_base = make_buf(8u * Hq * D);
    const std::vector<uint16_t> k_self_base = make_buf(8u * Hkv * D);
    const std::vector<uint16_t> v_self_base = make_buf(8u * Hkv * D);

    // Independent two-pass FP32 reference for sampled (m, qh) to cross-check numerical accuracy.
    auto verify_direct_ref = [&](const std::vector<uint16_t>& out,
                                 const std::vector<uint16_t>& q,
                                 const std::vector<uint16_t>& k_self,
                                 const std::vector<uint16_t>& v_self,
                                 const std::vector<uint16_t>& k_ring,
                                 const std::vector<uint16_t>& v_ring,
                                 size_t blk,
                                 int32_t prefix_len,
                                 int32_t kv_valid_start,
                                 const std::string& tag) {
        for (uint16_t bits : out) {
            require(std::isfinite(dflash2_bf16_bits_to_f32(bits)), tag + ": non-finite output");
        }
        const std::array<size_t, 3> sample_m = {0u, blk / 2u, blk - 1u};
        const std::array<size_t, 3> sample_qh = {0u, 7u, Hq - 1u};
        std::vector<double> scores;
        std::vector<const uint16_t*> v_ptrs;
        for (size_t m : sample_m) {
            const int32_t q_pos = prefix_len + static_cast<int32_t>(m);
            const int32_t ctx_start = std::max(kv_valid_start, std::max<int32_t>(0, q_pos - WLeft));
            for (size_t qh : sample_qh) {
                const size_t kvh = qh / Gqa;
                const size_t q_off = (m * Hq + qh) * D;
                scores.clear();
                v_ptrs.clear();
                for (int32_t kp = ctx_start; kp < prefix_len; ++kp) {
                    const size_t ring_idx = static_cast<size_t>(kp) % W;
                    const size_t kv_off = (kvh * W + ring_idx) * D;
                    double dot = 0.0;
                    for (size_t d = 0; d < D; ++d) {
                        dot += static_cast<double>(dflash2_bf16_bits_to_f32(q[q_off + d])) *
                               static_cast<double>(dflash2_bf16_bits_to_f32(k_ring[kv_off + d]));
                    }
                    scores.push_back(dot * static_cast<double>(scale));
                    v_ptrs.push_back(v_ring.data() + kv_off);
                }
                for (size_t j = 0; j <= m; ++j) {
                    const size_t kv_off = (j * Hkv + kvh) * D;
                    double dot = 0.0;
                    for (size_t d = 0; d < D; ++d) {
                        dot += static_cast<double>(dflash2_bf16_bits_to_f32(q[q_off + d])) *
                               static_cast<double>(dflash2_bf16_bits_to_f32(k_self[kv_off + d]));
                    }
                    scores.push_back(dot * static_cast<double>(scale));
                    v_ptrs.push_back(v_self.data() + kv_off);
                }
                double max_s = -std::numeric_limits<double>::infinity();
                for (double s : scores) max_s = std::max(max_s, s);
                double sum_w = 0.0;
                for (double& s : scores) {
                    s = std::exp(s - max_s);
                    sum_w += s;
                }
                const size_t out_off = (m * Hq + qh) * D;
                for (size_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (size_t i = 0; i < scores.size(); ++i) {
                        acc += scores[i] * static_cast<double>(dflash2_bf16_bits_to_f32(v_ptrs[i][d]));
                    }
                    const double ref = acc / sum_w;
                    const double got = static_cast<double>(dflash2_bf16_bits_to_f32(out[out_off + d]));
                    require_near(got, ref, 0.015 + 0.02 * std::fabs(ref),
                                 tag + " direct FP32 ref mismatch");
                }
            }
        }
    };

    auto poison_ring_slot = [&](std::vector<uint16_t>& kr, std::vector<uint16_t>& vr, size_t slot) {
        const uint16_t pk = dflash2_f32_to_bf16_bits(8.0f);
        const uint16_t pv = dflash2_f32_to_bf16_bits(999.0f);
        for (size_t kvh = 0; kvh < Hkv; ++kvh) {
            const size_t off = (kvh * W + slot) * D;
            std::fill_n(kr.data() + off, D, pk);
            std::fill_n(vr.data() + off, D, pv);
        }
    };

    auto row_equal = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t m) {
        const size_t row_elems = Hq * D;
        return std::equal(a.begin() + static_cast<std::ptrdiff_t>(m * row_elems),
                          a.begin() + static_cast<std::ptrdiff_t>((m + 1u) * row_elems),
                          b.begin() + static_cast<std::ptrdiff_t>(m * row_elems));
    };

    for (const size_t blk : {size_t{8}, size_t{4}}) {
        const std::vector<uint16_t> q(q_base.begin(), q_base.begin() + static_cast<std::ptrdiff_t>(blk * Hq * D));
        const std::vector<uint16_t> k_self(k_self_base.begin(), k_self_base.begin() + static_cast<std::ptrdiff_t>(blk * Hkv * D));
        const std::vector<uint16_t> v_self(v_self_base.begin(), v_self_base.begin() + static_cast<std::ptrdiff_t>(blk * Hkv * D));

        // 1. Exact full window: prefix_len = 2048 (slot 0 evicted at m=0..blk-1; slot 1 visible at m=0, evicted at m=1..blk-1)
        //    plus exact boundary prefix_len = 2047 (slot 0 visible at m=0, evicted at m=1..blk-1).
        {
            std::vector<uint16_t> out_2048(blk * Hq * D);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, k_ring_base, v_ring_base, out_2048,
                                    blk, /*prefix_len=*/2048, /*kv_valid_start=*/0, Hq, Hkv, D, W);
            verify_direct_ref(out_2048, q, k_self, v_self, k_ring_base, v_ring_base,
                              blk, 2048, 0, "P=2048 blk=" + std::to_string(blk));

            // Poison ring slot 0: q_pos - 0 = 2048 + m > 2047 for all m=0..blk-1 -> 100% bit-exact!
            auto kr0 = k_ring_base;
            auto vr0 = v_ring_base;
            poison_ring_slot(kr0, vr0, 0u);
            std::vector<uint16_t> out_p0(blk * Hq * D);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, kr0, vr0, out_p0,
                                    blk, /*prefix_len=*/2048, /*kv_valid_start=*/0, Hq, Hkv, D, W);
            require(out_p0 == out_2048,
                    "P=2048: ring slot 0 must be evicted for all m=0..blk-1");

            // Poison ring slot 1: visible at m=0 (2048-1=2047), evicted at m=1..blk-1 (2048+m-1 > 2047)!
            auto kr1 = k_ring_base;
            auto vr1 = v_ring_base;
            poison_ring_slot(kr1, vr1, 1u);
            std::vector<uint16_t> out_p1(blk * Hq * D);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, kr1, vr1, out_p1,
                                    blk, /*prefix_len=*/2048, /*kv_valid_start=*/0, Hq, Hkv, D, W);
            require(!row_equal(out_p1, out_2048, 0u),
                    "P=2048: ring slot 1 must remain visible at m=0");
            for (size_t m = 1u; m < blk; ++m) {
                require(row_equal(out_p1, out_2048, m),
                        "P=2048: ring slot 1 must be evicted at m=" + std::to_string(m));
            }

            // Boundary prefix_len = 2047: slot 0 visible at m=0 (2047-0=2047), evicted at m=1..blk-1!
            std::vector<uint16_t> out_2047(blk * Hq * D);
            std::vector<uint16_t> out_2047_p0(blk * Hq * D);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, k_ring_base, v_ring_base, out_2047,
                                    blk, /*prefix_len=*/2047, /*kv_valid_start=*/0, Hq, Hkv, D, W);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, kr0, vr0, out_2047_p0,
                                    blk, /*prefix_len=*/2047, /*kv_valid_start=*/0, Hq, Hkv, D, W);
            require(!row_equal(out_2047_p0, out_2047, 0u),
                    "P=2047: ring slot 0 must be visible at m=0");
            for (size_t m = 1u; m < blk; ++m) {
                require(row_equal(out_2047_p0, out_2047, m),
                        "P=2047: ring slot 0 must be evicted at m=" + std::to_string(m));
            }

            // Strict causality at P=2048: mutating future k_self/v_self (j > m) leaves rows 0..m bit-exact!
            for (size_t m = 0u; m + 1u < blk; ++m) {
                auto ks_mut = k_self;
                auto vs_mut = v_self;
                for (size_t j = m + 1u; j < blk; ++j) {
                    std::fill_n(ks_mut.data() + j * Hkv * D, Hkv * D, dflash2_f32_to_bf16_bits(12.0f));
                    std::fill_n(vs_mut.data() + j * Hkv * D, Hkv * D, dflash2_f32_to_bf16_bits(-777.0f));
                }
                std::vector<uint16_t> out_caus(blk * Hq * D);
                dflash2_sliding_gqa_cpu(q, ks_mut, vs_mut, k_ring_base, v_ring_base, out_caus,
                                        blk, /*prefix_len=*/2048, /*kv_valid_start=*/0, Hq, Hkv, D, W);
                for (size_t r = 0u; r <= m; ++r) {
                    require(row_equal(out_caus, out_2048, r),
                            "P=2048 causality violated at row " + std::to_string(r) +
                            " when mutating j > " + std::to_string(m));
                }
                // Mutating j == m+1 MUST affect row m+1 (proving self-KV is attended).
                require(!row_equal(out_caus, out_2048, m + 1u),
                        "P=2048 self-KV at j==m must affect row m");
            }
        }

        // 2. Ring wrap-around across boundary 2047 -> 0: prefix_len = 2100.
        //    Visible at m=0: logical [53..2099] = physical [53..2047] U [0..51].
        {
            std::vector<uint16_t> out_2100(blk * Hq * D);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, k_ring_base, v_ring_base, out_2100,
                                    blk, /*prefix_len=*/2100, /*kv_valid_start=*/0, Hq, Hkv, D, W);
            verify_direct_ref(out_2100, q, k_self, v_self, k_ring_base, v_ring_base,
                              blk, 2100, 0, "P=2100 blk=" + std::to_string(blk));

            // Physical slot 52 (logical pos 52: 2100-52=2048 > 2047) must be evicted for all m=0..blk-1!
            auto kr52 = k_ring_base;
            auto vr52 = v_ring_base;
            poison_ring_slot(kr52, vr52, 52u);
            std::vector<uint16_t> out_p52(blk * Hq * D);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, kr52, vr52, out_p52,
                                    blk, /*prefix_len=*/2100, /*kv_valid_start=*/0, Hq, Hkv, D, W);
            require(out_p52 == out_2100,
                    "P=2100: physical slot 52 (evicted pos 52) must not affect any row");

            // Physical slot 53 (logical pos 53): visible at m=0, evicted at m=1..blk-1!
            auto kr53 = k_ring_base;
            auto vr53 = v_ring_base;
            poison_ring_slot(kr53, vr53, 53u);
            std::vector<uint16_t> out_p53(blk * Hq * D);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, kr53, vr53, out_p53,
                                    blk, /*prefix_len=*/2100, /*kv_valid_start=*/0, Hq, Hkv, D, W);
            require(!row_equal(out_p53, out_2100, 0u),
                    "P=2100: physical slot 53 must be visible at m=0");
            for (size_t m = 1u; m < blk; ++m) {
                require(row_equal(out_p53, out_2100, m),
                        "P=2100: physical slot 53 must be evicted at m=" + std::to_string(m));
            }

            // Wrapped physical slot 0 (logical pos 2048) AND boundary slot 2047 (pos 2047)
            // must BOTH affect all m=0..blk-1!
            for (const size_t wrap_slot : {size_t{0}, size_t{2047}}) {
                auto krw = k_ring_base;
                auto vrw = v_ring_base;
                poison_ring_slot(krw, vrw, wrap_slot);
                std::vector<uint16_t> out_pw(blk * Hq * D);
                dflash2_sliding_gqa_cpu(q, k_self, v_self, krw, vrw, out_pw,
                                        blk, /*prefix_len=*/2100, /*kv_valid_start=*/0, Hq, Hkv, D, W);
                for (size_t m = 0u; m < blk; ++m) {
                    require(!row_equal(out_pw, out_2100, m),
                            "P=2100: wrap-boundary slot " + std::to_string(wrap_slot) +
                            " must affect row m=" + std::to_string(m));
                }
            }

            // Strict causality check at P=2100 (mutating j > m leaves rows 0..m bit-exact).
            for (size_t m = 0u; m + 1u < blk; ++m) {
                auto ks_mut = k_self;
                auto vs_mut = v_self;
                for (size_t j = m + 1u; j < blk; ++j) {
                    std::fill_n(ks_mut.data() + j * Hkv * D, Hkv * D, dflash2_f32_to_bf16_bits(12.0f));
                    std::fill_n(vs_mut.data() + j * Hkv * D, Hkv * D, dflash2_f32_to_bf16_bits(-777.0f));
                }
                std::vector<uint16_t> out_caus(blk * Hq * D);
                dflash2_sliding_gqa_cpu(q, ks_mut, vs_mut, k_ring_base, v_ring_base, out_caus,
                                        blk, /*prefix_len=*/2100, /*kv_valid_start=*/0, Hq, Hkv, D, W);
                for (size_t r = 0u; r <= m; ++r) {
                    require(row_equal(out_caus, out_2100, r),
                            "P=2100 causality violated at row " + std::to_string(r));
                }
            }
        }

        // 3. kv_valid_start = 1500: poison values placed at ALL positions < 1500 must NEVER affect output!
        //    Tested at both P=2048 (slots 0..1499 poisoned) and P=2100 (slots 52..1499 poisoned).
        {
            // 3a. P=2048, kv_valid_start=1500
            std::vector<uint16_t> out_vs2048(blk * Hq * D);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, k_ring_base, v_ring_base, out_vs2048,
                                    blk, /*prefix_len=*/2048, /*kv_valid_start=*/1500, Hq, Hkv, D, W);
            verify_direct_ref(out_vs2048, q, k_self, v_self, k_ring_base, v_ring_base,
                              blk, 2048, 1500, "P=2048 valid_start=1500 blk=" + std::to_string(blk));

            auto kr_p = k_ring_base;
            auto vr_p = v_ring_base;
            for (size_t p = 0u; p < 1500u; ++p) poison_ring_slot(kr_p, vr_p, p);
            std::vector<uint16_t> out_vs2048_poison(blk * Hq * D);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, kr_p, vr_p, out_vs2048_poison,
                                    blk, /*prefix_len=*/2048, /*kv_valid_start=*/1500, Hq, Hkv, D, W);
            require(out_vs2048_poison == out_vs2048,
                    "P=2048 kv_valid_start=1500: poisoned slots < 1500 leaked into output");

            // Slot 1500 itself IS valid and MUST affect output.
            poison_ring_slot(kr_p, vr_p, 1500u);
            std::vector<uint16_t> out_vs2048_1500(blk * Hq * D);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, kr_p, vr_p, out_vs2048_1500,
                                    blk, /*prefix_len=*/2048, /*kv_valid_start=*/1500, Hq, Hkv, D, W);
            require(out_vs2048_1500 != out_vs2048,
                    "P=2048 kv_valid_start=1500: slot 1500 must be inclusive");

            // 3b. P=2100, kv_valid_start=1500 (valid logical [1500..2099] = physical [1500..2047] U [0..51])
            std::vector<uint16_t> out_vs2100(blk * Hq * D);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, k_ring_base, v_ring_base, out_vs2100,
                                    blk, /*prefix_len=*/2100, /*kv_valid_start=*/1500, Hq, Hkv, D, W);
            verify_direct_ref(out_vs2100, q, k_self, v_self, k_ring_base, v_ring_base,
                              blk, 2100, 1500, "P=2100 valid_start=1500 blk=" + std::to_string(blk));

            auto kr_p2 = k_ring_base;
            auto vr_p2 = v_ring_base;
            for (size_t p = 52u; p < 1500u; ++p) poison_ring_slot(kr_p2, vr_p2, p);
            std::vector<uint16_t> out_vs2100_poison(blk * Hq * D);
            dflash2_sliding_gqa_cpu(q, k_self, v_self, kr_p2, vr_p2, out_vs2100_poison,
                                    blk, /*prefix_len=*/2100, /*kv_valid_start=*/1500, Hq, Hkv, D, W);
            require(out_vs2100_poison == out_vs2100,
                    "P=2100 kv_valid_start=1500: poisoned slots [52..1499] leaked into output");
        }
    }

    std::cout << "[PASS] sliding_gqa_full_window_2048_cpu "
              << "(W=2048, blk=8/4, P=2047/2048/2100 wrap, kv_valid_start=1500, strict causality)\n";
}

void test_w8_stage1_reg_top16_merge_cpu() {
    constexpr int kTopK = 16;
    constexpr int kWarp = 32;
    constexpr int kTileN = 64;
    constexpr int kWarps = 8;
    constexpr int kProdGridBlocks = 564;
    constexpr int32_t kStage2PadId = 0x7FFFFFFF;
    const float kNegInf = -std::numeric_limits<float>::infinity();

    struct TokPair {
        float val;
        int32_t id;
    };

    struct MergeStats {
        int s1_only0 = 0;
        int s1_only1 = 0;
        int s1_both_hit = 0;
        int s1_recheck_skip = 0;
        int s1_fast_reject = 0;
    };

    auto df_better_tok_cpu = [](float av, int32_t ai, float bv, int32_t bi) -> bool {
        return (av > bv) || (av == bv && ai < bi);
    };

    auto float_bits_eq = [](float a, float b) -> bool {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a, sizeof(ua));
        std::memcpy(&ub, &b, sizeof(ub));
        return ua == ub;
    };

    // Exact 32-lane simulation of df_warp_merge_top32_reg (ascending bitonic sort of cand,
    // pointwise better merge into descending best[0..31], descending bitonic merge).
    auto warp_merge_top32_reg = [&](std::array<TokPair, kWarp>& best,
                                    std::array<TokPair, kWarp> cand) {
        for (int stage = 0; stage < 5; ++stage) {
            const int size = 1 << (stage + 1);
            for (int sub = stage; sub >= 0; --sub) {
                const int mask = 1 << sub;
                std::array<TokPair, kWarp> next_cand{};
                for (int lane = 0; lane < kWarp; ++lane) {
                    const bool desc = ((lane & size) != 0) && (stage < 4);
                    const TokPair& me = cand[static_cast<size_t>(lane)];
                    const TokPair& other = cand[static_cast<size_t>(lane ^ mask)];
                    const bool lane_hi = (lane & mask) != 0;
                    const bool want_better = (lane_hi != desc);
                    const bool o_better = df_better_tok_cpu(other.val, other.id, me.val, me.id);
                    next_cand[static_cast<size_t>(lane)] =
                        (want_better ? o_better : !o_better) ? other : me;
                }
                cand = next_cand;
            }
        }
        for (int lane = 0; lane < kWarp; ++lane) {
            const TokPair& c = cand[static_cast<size_t>(lane)];
            TokPair& b = best[static_cast<size_t>(lane)];
            if (df_better_tok_cpu(c.val, c.id, b.val, b.id)) {
                b = c;
            }
        }
        for (int sub = 4; sub >= 0; --sub) {
            const int mask = 1 << sub;
            std::array<TokPair, kWarp> next_best{};
            for (int lane = 0; lane < kWarp; ++lane) {
                const TokPair& me = best[static_cast<size_t>(lane)];
                const TokPair& other = best[static_cast<size_t>(lane ^ mask)];
                const bool lane_hi = (lane & mask) != 0;
                const bool o_better = df_better_tok_cpu(other.val, other.id, me.val, me.id);
                next_best[static_cast<size_t>(lane)] =
                    (lane_hi ? !o_better : o_better) ? other : me;
            }
            best = next_best;
        }
    };

    auto oracle_topk16 = [&](const std::vector<float>& scores, int m, int n) {
        std::vector<TokPair> out(static_cast<size_t>(m) * kTopK);
        std::vector<TokPair> row(static_cast<size_t>(n));
        for (int rm = 0; rm < m; ++rm) {
            const size_t base = static_cast<size_t>(rm) * static_cast<size_t>(n);
            for (int c = 0; c < n; ++c) {
                row[static_cast<size_t>(c)] = {scores[base + static_cast<size_t>(c)], c};
            }
            std::sort(row.begin(), row.end(), [&](const TokPair& a, const TokPair& b) {
                return df_better_tok_cpu(a.val, a.id, b.val, b.id);
            });
            for (int k = 0; k < kTopK; ++k) {
                out[static_cast<size_t>(rm) * kTopK + static_cast<size_t>(k)] =
                    row[static_cast<size_t>(k)];
            }
        }
        return out;
    };

    auto simulate_stage1_and_stage2 = [&](const std::vector<float>& scores,
                                          int m,
                                          int n,
                                          int grid_blocks,
                                          MergeStats* stats) {
        const size_t num_partials = static_cast<size_t>(grid_blocks) * kTopK;
        std::vector<TokPair> partials(static_cast<size_t>(m) * num_partials);

        // First pass (chunk filtering): multi-CTA strided blk_n loop with 80-slot row state (top-16 + new[0..63]).
        for (int bid = 0; bid < grid_blocks; ++bid) {
            std::vector<std::array<TokPair, kTopK + kTileN>> s_row(static_cast<size_t>(m));
            for (int rm = 0; rm < m; ++rm) {
                for (int k = 0; k < kTopK; ++k) {
                    s_row[static_cast<size_t>(rm)][static_cast<size_t>(k)] = {kNegInf, n};
                }
            }

            const int stride_n = grid_blocks * kTileN;
            for (int blk_n = bid * kTileN; blk_n < n; blk_n += stride_n) {
                for (int rm = 0; rm < m; ++rm) {
                    auto& sr = s_row[static_cast<size_t>(rm)];
                    const size_t row_base = static_cast<size_t>(rm) * static_cast<size_t>(n);
                    for (int t = 0; t < kTileN; ++t) {
                        const int col = blk_n + t;
                        sr[static_cast<size_t>(kTopK + t)] =
                            (col < n) ? TokPair{scores[row_base + static_cast<size_t>(col)], col}
                                      : TokPair{kNegInf, n};
                    }

                    const TokPair kth = sr[static_cast<size_t>(kTopK - 1)];
                    std::array<TokPair, kWarp> v0{};
                    std::array<TokPair, kWarp> v1{};
                    bool any0 = false;
                    bool any1 = false;
                    for (int lane = 0; lane < kWarp; ++lane) {
                        v0[static_cast<size_t>(lane)] = sr[static_cast<size_t>(kTopK + lane)];
                        v1[static_cast<size_t>(lane)] =
                            sr[static_cast<size_t>(kTopK + kWarp + lane)];
                        if (df_better_tok_cpu(v0[static_cast<size_t>(lane)].val,
                                              v0[static_cast<size_t>(lane)].id,
                                              kth.val,
                                              kth.id)) {
                            any0 = true;
                        }
                        if (df_better_tok_cpu(v1[static_cast<size_t>(lane)].val,
                                              v1[static_cast<size_t>(lane)].id,
                                              kth.val,
                                              kth.id)) {
                            any1 = true;
                        }
                    }

                    if (any0 || any1) {
                        std::array<TokPair, kWarp> best{};
                        for (int lane = 0; lane < kWarp; ++lane) {
                            best[static_cast<size_t>(lane)] =
                                (lane < kTopK) ? sr[static_cast<size_t>(lane)]
                                               : TokPair{kNegInf, n};
                        }
                        if (any0) {
                            warp_merge_top32_reg(best, v0);
                        }
                        bool merged1 = false;
                        if (any1) {
                            const TokPair cur = best[static_cast<size_t>(kTopK - 1)];
                            bool recheck1 = false;
                            for (int lane = 0; lane < kWarp; ++lane) {
                                if (df_better_tok_cpu(v1[static_cast<size_t>(lane)].val,
                                                      v1[static_cast<size_t>(lane)].id,
                                                      cur.val,
                                                      cur.id)) {
                                    recheck1 = true;
                                    break;
                                }
                            }
                            if (recheck1) {
                                warp_merge_top32_reg(best, v1);
                                merged1 = true;
                            }
                        }
                        for (int lane = 0; lane < kTopK; ++lane) {
                            sr[static_cast<size_t>(lane)] = best[static_cast<size_t>(lane)];
                        }
                        if (stats != nullptr) {
                            if (any0 && !any1) {
                                ++stats->s1_only0;
                            } else if (!any0 && any1) {
                                ++stats->s1_only1;
                            } else if (any0 && any1 && merged1) {
                                ++stats->s1_both_hit;
                            } else if (any0 && any1 && !merged1) {
                                ++stats->s1_recheck_skip;
                            }
                        }
                    } else if (stats != nullptr) {
                        ++stats->s1_fast_reject;
                    }
                }
            }

            for (int rm = 0; rm < m; ++rm) {
                const auto& sr = s_row[static_cast<size_t>(rm)];
                const size_t dst =
                    static_cast<size_t>(rm) * num_partials + static_cast<size_t>(bid) * kTopK;
                for (int c = 0; c < kTopK; ++c) {
                    partials[dst + static_cast<size_t>(c)] = sr[static_cast<size_t>(c)];
                }
            }
        }

        // Second pass (merge): 8-warp register-only bitonic merge across all grid_blocks * 16 partials.
        std::vector<TokPair> out(static_cast<size_t>(m) * kTopK);
        const int n_partials = static_cast<int>(num_partials);
        constexpr int kWarpStride = kWarps * kWarp;
        for (int rm = 0; rm < m; ++rm) {
            const size_t pbase = static_cast<size_t>(rm) * num_partials;
            std::array<std::array<TokPair, kWarp>, kWarps> warp_best{};
            for (int w = 0; w < kWarps; ++w) {
                auto& best = warp_best[static_cast<size_t>(w)];
                best.fill(TokPair{kNegInf, kStage2PadId});
                for (int base = w * kWarp; base < n_partials; base += kWarpStride) {
                    const TokPair kth = best[static_cast<size_t>(kTopK - 1)];
                    std::array<TokPair, kWarp> cand{};
                    bool any = false;
                    for (int lane = 0; lane < kWarp; ++lane) {
                        const int idx = base + lane;
                        cand[static_cast<size_t>(lane)] =
                            (idx < n_partials) ? partials[pbase + static_cast<size_t>(idx)]
                                               : TokPair{kNegInf, kStage2PadId};
                        if (df_better_tok_cpu(cand[static_cast<size_t>(lane)].val,
                                              cand[static_cast<size_t>(lane)].id,
                                              kth.val,
                                              kth.id)) {
                            any = true;
                        }
                    }
                    if (any) {
                        warp_merge_top32_reg(best, cand);
                    }
                }
            }

            auto& final_best = warp_best[0];
            for (int w = 1; w < kWarps; ++w) {
                const auto& other = warp_best[static_cast<size_t>(w)];
                const TokPair kth = final_best[static_cast<size_t>(kTopK - 1)];
                bool any = false;
                for (int lane = 0; lane < kWarp; ++lane) {
                    if (df_better_tok_cpu(other[static_cast<size_t>(lane)].val,
                                          other[static_cast<size_t>(lane)].id,
                                          kth.val,
                                          kth.id)) {
                        any = true;
                        break;
                    }
                }
                if (any) {
                    warp_merge_top32_reg(final_best, other);
                }
            }

            const size_t obase = static_cast<size_t>(rm) * kTopK;
            for (int k = 0; k < kTopK; ++k) {
                out[obase + static_cast<size_t>(k)] = final_best[static_cast<size_t>(k)];
            }
        }
        return out;
    };

    auto verify_case = [&](const std::vector<float>& scores,
                           int m,
                           int n,
                           int grid_blocks,
                           const std::string& label,
                           MergeStats* stats = nullptr) {
        const auto expected = oracle_topk16(scores, m, n);
        const auto got = simulate_stage1_and_stage2(scores, m, n, grid_blocks, stats);
        require(got.size() == expected.size(), label + ": output size mismatch");
        for (int rm = 0; rm < m; ++rm) {
            for (int k = 0; k < kTopK; ++k) {
                const size_t idx = static_cast<size_t>(rm) * kTopK + static_cast<size_t>(k);
                require(got[idx].id == expected[idx].id &&
                            float_bits_eq(got[idx].val, expected[idx].val),
                        label + " mismatch at row=" + std::to_string(rm) +
                            " rank=" + std::to_string(k) +
                            " (got id=" + std::to_string(got[idx].id) +
                            " val=" + std::to_string(got[idx].val) +
                            ", expected id=" + std::to_string(expected[idx].id) +
                            " val=" + std::to_string(expected[idx].val) + ")");
            }
        }
    };

    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    const std::array<int, 5> n_sizes = {64, 127, 256, 2000, 10000};
    const std::array<int, 6> m_sizes = {1, 7, 8, 12, 14, 16};
    size_t total_cases = 0;
    MergeStats agg_stats{};

    // 1. Exhaustive random sweep over (n, m) with production grid_blocks = 564.
    for (int n : n_sizes) {
        for (int m : m_sizes) {
            std::vector<float> scores(static_cast<size_t>(m) * static_cast<size_t>(n));
            for (float& v : scores) {
                v = dflash2_round_bf16_f32(nd(rng));
            }
            verify_case(scores, m, n, kProdGridBlocks,
                        "random n=" + std::to_string(n) + " m=" + std::to_string(m),
                        &agg_stats);
            ++total_cases;
        }
    }

    // 2. Adversarial cases across multiple n (including non-multiple of 64) and m = 1, 8, 16.
    for (int n : {64, 127, 256, 2000}) {
        // 2a. All identical finite values (verifies strict smaller-id tie-breaking: 0..15).
        {
            const int m = 8;
            std::vector<float> scores(static_cast<size_t>(m) * static_cast<size_t>(n), 1.25f);
            verify_case(scores, m, n, kProdGridBlocks,
                        "all_identical_pos n=" + std::to_string(n));
            std::fill(scores.begin(), scores.end(), -3.5f);
            verify_case(scores, m, n, kProdGridBlocks,
                        "all_identical_neg n=" + std::to_string(n));
            std::fill(scores.begin(), scores.end(), kNegInf);
            verify_case(scores, m, n, kProdGridBlocks,
                        "all_neg_inf n=" + std::to_string(n));
            total_cases += 3;
        }

        // 2b. Exact ties straddling the 16th-best boundary across CTAs and both tile halves.
        {
            const int m = 16;
            std::vector<float> scores(static_cast<size_t>(m) * static_cast<size_t>(n), -10.0f);
            for (int rm = 0; rm < m; ++rm) {
                const size_t base = static_cast<size_t>(rm) * static_cast<size_t>(n);
                // 10 strictly higher scores scattered across both halves and high ids.
                for (int i = 0; i < 10; ++i) {
                    const int col = (n - 1 - i * 5 + rm) % n;
                    scores[base + static_cast<size_t>(col)] = 5.0f + static_cast<float>(i % 3);
                }
                // 20 tied boundary scores at 2.0f straddling rank 15..16 (must keep 6 lowest ids).
                for (int i = 0; i < 20; ++i) {
                    const int col = (i * 3 + 1) % n;
                    if (scores[base + static_cast<size_t>(col)] < 0.0f) {
                        scores[base + static_cast<size_t>(col)] = 2.0f;
                    }
                }
                // Also place extra ties in the second half (lane >= 32) of tile 0.
                if (n >= 64) {
                    for (int col = 34; col < 50; col += 2) {
                        if (scores[base + static_cast<size_t>(col)] < 0.0f) {
                            scores[base + static_cast<size_t>(col)] = 2.0f;
                        }
                    }
                }
            }
            verify_case(scores, m, n, kProdGridBlocks,
                        "boundary_ties n=" + std::to_string(n), &agg_stats);
            ++total_cases;
        }

        // 2c. Negative-only finite scores (including exact ties).
        {
            const int m = 12;
            std::uniform_real_distribution<float> neg_dist(-10000.0f, -100.0f);
            std::vector<float> scores(static_cast<size_t>(m) * static_cast<size_t>(n));
            for (float& v : scores) {
                v = dflash2_round_bf16_f32(neg_dist(rng));
            }
            verify_case(scores, m, n, kProdGridBlocks,
                        "negative_only n=" + std::to_string(n));
            ++total_cases;
        }

        // 2d. Sparse finite scores with mostly -INFINITY (valid -INFINITY id < n beats pad id == n).
        {
            const int m = 7;
            std::vector<float> scores(static_cast<size_t>(m) * static_cast<size_t>(n), kNegInf);
            for (int rm = 0; rm < m; ++rm) {
                const size_t base = static_cast<size_t>(rm) * static_cast<size_t>(n);
                // Fewer than 16 finite scores so valid (-INFINITY, id < n) fill the remaining ranks.
                const int num_finite = 3 + (rm % 9);
                for (int i = 0; i < num_finite; ++i) {
                    const int col = (n - 1 - i * 7 + rm * 3) % n;
                    scores[base + static_cast<size_t>(col)] = -50.0f + static_cast<float>(i);
                }
            }
            verify_case(scores, m, n, kProdGridBlocks,
                        "sparse_neg_inf n=" + std::to_string(n), &agg_stats);
            ++total_cases;
        }
    }

    // 3. Explicit multi-iteration blk_n striding test with grid_blocks = 564 (> 1 full wave:
    //    2 * 564 * 64 + 63 = 72255, non-multiple of 64) exercising all 5 first-pass branch paths:
    //    only0 (any0 && !any1), only1 (!any0 && any1), both_hit, recheck_skip, and fast_reject.
    {
        constexpr int kMultiWaveN = 2 * kProdGridBlocks * kTileN + 63; // 72255
        constexpr int m = 1;
        std::vector<float> scores(static_cast<size_t>(kMultiWaveN), -100.0f);
        const int stride = kProdGridBlocks * kTileN; // 36096

        // CTA 0:
        //   iter 0: fill top-16 with 10.0f in half 0.
        for (int i = 0; i < 16; ++i) scores[static_cast<size_t>(i)] = 10.0f;
        //   iter 1 (blk_n = stride): only half 0 hits (20.0f), half 1 stays -100.0f -> only0!
        scores[static_cast<size_t>(stride + 3)] = 20.0f;
        //   iter 2 (blk_n = 2*stride): only half 1 hits (30.0f), half 0 stays -100.0f -> only1!
        scores[static_cast<size_t>(2 * stride + 37)] = 30.0f;

        // CTA 1:
        //   iter 0: fill top-16 with 10.0f.
        for (int i = 0; i < 16; ++i) scores[static_cast<size_t>(64 + i)] = 10.0f;
        //   iter 1: half 0 raises ALL top-16 to 50.0f; half 1 has 25.0f (beats initial kth=10.0f,
        //           but LOSES to updated cur=50.0f -> recheck_skip!).
        for (int i = 0; i < 16; ++i) scores[static_cast<size_t>(stride + 64 + i)] = 50.0f;
        scores[static_cast<size_t>(stride + 64 + 40)] = 25.0f;

        // CTA 2:
        //   iter 0: fill top-16 with 10.0f.
        for (int i = 0; i < 16; ++i) scores[static_cast<size_t>(128 + i)] = 10.0f;
        //   iter 1: half 0 has 15.0f (beats 10.0f), half 1 has 60.0f (beats updated cur -> both_hit!).
        scores[static_cast<size_t>(stride + 128 + 2)] = 15.0f;
        scores[static_cast<size_t>(stride + 128 + 41)] = 60.0f;

        // CTA 3:
        //   iter 0: fill top-16 with 10.0f.
        for (int i = 0; i < 16; ++i) scores[static_cast<size_t>(192 + i)] = 10.0f;
        //   iter 1: both halves stay -100.0f -> fast_reject!

        MergeStats path_stats{};
        verify_case(scores, m, kMultiWaveN, kProdGridBlocks,
                    "multiwave_564_branches n=72255 m=1", &path_stats);
        require(path_stats.s1_only0 > 0, "expected first-pass only0 (any0 && !any1) path to execute");
        require(path_stats.s1_only1 > 0, "expected first-pass only1 (!any0 && any1) path to execute");
        require(path_stats.s1_both_hit > 0, "expected first-pass both_hit path to execute");
        require(path_stats.s1_recheck_skip > 0,
                "expected first-pass v1 recheck_skip path to execute");
        require(path_stats.s1_fast_reject > 0, "expected first-pass fast_reject path to execute");
        agg_stats.s1_only0 += path_stats.s1_only0;
        agg_stats.s1_only1 += path_stats.s1_only1;
        agg_stats.s1_both_hit += path_stats.s1_both_hit;
        agg_stats.s1_recheck_skip += path_stats.s1_recheck_skip;
        agg_stats.s1_fast_reject += path_stats.s1_fast_reject;
        ++total_cases;
    }

    // 4. Dedicated single-CTA strided multi-iteration check on n = 10000 with m = 8, 14, 16
    //    (157 consecutive tiles in one CTA, plus final partial tile col >= n padded with -INFINITY).
    for (int m : {8, 14, 16}) {
        std::vector<float> scores(static_cast<size_t>(m) * 10000u);
        for (float& v : scores) {
            v = dflash2_round_bf16_f32(nd(rng));
        }
        verify_case(scores, m, 10000, /*grid_blocks=*/1,
                    "single_cta_strided n=10000 m=" + std::to_string(m), &agg_stats);
        ++total_cases;
    }

    std::cout << "[PASS] w8_stage1_reg_top16_merge_cpu "
              << "(cases=" << total_cases
              << " grid=" << kProdGridBlocks
              << " only0=" << agg_stats.s1_only0
              << " only1=" << agg_stats.s1_only1
              << " both=" << agg_stats.s1_both_hit
              << " recheck_skip=" << agg_stats.s1_recheck_skip
              << " fast_reject=" << agg_stats.s1_fast_reject << ")\n";
}

void test_w4_budget_and_env_toggles() {
    // 1. Verify W4A16 LM head & W8A16 draft layer constants and alignment.
    require(kDFlash2DraftLmHeadW4GroupSize == 128u, "W4 group size must be 128");
    require(kDFlash2DraftLmHeadW4GroupsPerRow == 16u, "W4 groups per row must be 16");
    require(kDFlash2DraftLmHeadW4PackedCols == 256u, "W4 packed cols must be 256");
    require(kDFlash2DraftLmHeadW4DataBytes == 254279680ull,
            "kDFlash2DraftLmHeadW4DataBytes mismatch");
    require(kDFlash2DraftLmHeadW4ScalesBytes == 15892480ull,
            "kDFlash2DraftLmHeadW4ScalesBytes mismatch");
    require(kDFlash2DraftLmHeadW4TotalBytes == 270172160ull,
            "kDFlash2DraftLmHeadW4TotalBytes mismatch");
    require((kDFlash2DraftLmHeadW4TotalBytes % 256u) == 0u,
            "kDFlash2DraftLmHeadW4TotalBytes must be 256B aligned");
    require(kDFlash2DraftLayersW8DataBytes == 246415360ull,
            "kDFlash2DraftLayersW8DataBytes mismatch");

    // 2. Verify calculate_dflash2_budget for enable_w4_lm_head and enable_w8_draft_layers.
    const auto b_base = calculate_dflash2_budget(/*max_kv_slots=*/1, /*max_batch_size=*/1);
    require(b_base.draft_lm_head_w8_bytes == 0u, "default budget must have 0 W8 lm_head bytes");
    require(b_base.draft_lm_head_w4_bytes == 0u, "default budget must have 0 W4 lm_head bytes");
    require(b_base.draft_layers_w8_bytes == 0u, "default budget must have 0 W8 draft layer bytes");
    require(b_base.total_vram_bytes() ==
                b_base.weights_bytes + b_base.kv_cache_bytes + b_base.workspace_bytes,
            "base total_vram_bytes mismatch");

    const auto b_w4 = calculate_dflash2_budget(
        /*max_kv_slots=*/1, /*max_batch_size=*/1,
        /*enable_w8_lm_head=*/false, /*enable_w4_lm_head=*/true, /*enable_w8_draft_layers=*/false);
    require(b_w4.draft_lm_head_w8_bytes == 0u, "W4-only budget must have 0 W8 lm_head bytes");
    require(b_w4.draft_layers_w8_bytes == 0u, "W4-only budget must have 0 W8 draft layer bytes");
    require(b_w4.draft_lm_head_w4_bytes == kDFlash2DraftLmHeadW4TotalBytes,
            "W4A16 lm_head budget bytes mismatch");
    require((b_w4.draft_lm_head_w4_bytes % 256u) == 0u,
            "W4A16 lm_head budget bytes must be 256B aligned");
    require(b_w4.draft_lm_head_w4_bytes > (size_t{257} << 20) &&
                b_w4.draft_lm_head_w4_bytes < (size_t{259} << 20),
            "W4A16 lm_head size must be ~257.66 MiB");
    require(b_w4.total_vram_bytes() == b_base.total_vram_bytes() + kDFlash2DraftLmHeadW4TotalBytes,
            "W4A16 total_vram_bytes mismatch");

    const auto b_lw8 = calculate_dflash2_budget(
        /*max_kv_slots=*/1, /*max_batch_size=*/1,
        /*enable_w8_lm_head=*/false, /*enable_w4_lm_head=*/false, /*enable_w8_draft_layers=*/true);
    require(b_lw8.draft_lm_head_w8_bytes == 0u, "draft-W8-only must have 0 W8 lm_head bytes");
    require(b_lw8.draft_lm_head_w4_bytes == 0u, "draft-W8-only must have 0 W4 lm_head bytes");
    require(b_lw8.draft_layers_w8_bytes >= kDFlash2DraftLayersW8DataBytes,
            "draft_layers_w8_bytes must be >= kDFlash2DraftLayersW8DataBytes");
    require((b_lw8.draft_layers_w8_bytes % 256u) == 0u,
            "draft_layers_w8_bytes must be 256B aligned");
    require(b_lw8.total_vram_bytes() == b_base.total_vram_bytes() + b_lw8.draft_layers_w8_bytes,
            "draft-W8 total_vram_bytes mismatch");

    const auto b_all = calculate_dflash2_budget(
        /*max_kv_slots=*/16, /*max_batch_size=*/16,
        /*enable_w8_lm_head=*/true, /*enable_w4_lm_head=*/true, /*enable_w8_draft_layers=*/true);
    require(b_all.draft_lm_head_w8_bytes == kDFlash2DraftLmHeadW8TotalBytes,
            "all-enabled W8 lm_head bytes mismatch");
    require(b_all.draft_lm_head_w4_bytes == kDFlash2DraftLmHeadW4TotalBytes,
            "all-enabled W4 lm_head bytes mismatch");
    require(b_all.draft_layers_w8_bytes >= kDFlash2DraftLayersW8DataBytes &&
                (b_all.draft_layers_w8_bytes % 256u) == 0u,
            "all-enabled W8 draft layer bytes mismatch");
    require(b_all.total_vram_bytes() ==
                b_all.weights_bytes + b_all.kv_cache_bytes + b_all.workspace_bytes +
                b_all.draft_lm_head_w8_bytes + b_all.draft_lm_head_w4_bytes +
                b_all.draft_layers_w8_bytes,
            "all-enabled total_vram_bytes sum mismatch");

    // 3. Verify env helpers with automatic restore on scope exit.
    struct EnvGuard {
        const char* name;
        bool had_val;
        std::string old_val;
        explicit EnvGuard(const char* n) : name(n), had_val(false) {
            if (const char* v = std::getenv(name); v != nullptr) {
                had_val = true;
                old_val = v;
            }
        }
        ~EnvGuard() {
            if (had_val) {
                ::setenv(name, old_val.c_str(), 1);
            } else {
                ::unsetenv(name);
            }
        }
    };

    {
        EnvGuard guard("Q4_DFLASH_LM_HEAD_W4");
        ::unsetenv("Q4_DFLASH_LM_HEAD_W4");
        require(dflash2_env_lm_head_w4_enabled() && dflash2_env_lm_head_w4_mode() == 1,
                "Q4_DFLASH_LM_HEAD_W4 unset must default to mode 1 (W4 greedy + W8 stochastic)");
        ::setenv("Q4_DFLASH_LM_HEAD_W4", "0", 1);
        require(!dflash2_env_lm_head_w4_enabled() && dflash2_env_lm_head_w4_mode() == 0,
                "Q4_DFLASH_LM_HEAD_W4=0 must disable W4A16 lm_head (mode 0)");
        ::setenv("Q4_DFLASH_LM_HEAD_W4", "off", 1);
        require(!dflash2_env_lm_head_w4_enabled() && dflash2_env_lm_head_w4_mode() == 0,
                "Q4_DFLASH_LM_HEAD_W4=off must disable W4A16 lm_head (mode 0)");
        ::setenv("Q4_DFLASH_LM_HEAD_W4", "1", 1);
        require(dflash2_env_lm_head_w4_enabled() && dflash2_env_lm_head_w4_mode() == 1,
                "Q4_DFLASH_LM_HEAD_W4=1 must select mode 1 (W4 greedy + W8 stochastic)");
        ::setenv("Q4_DFLASH_LM_HEAD_W4", "2", 1);
        require(dflash2_env_lm_head_w4_enabled() && dflash2_env_lm_head_w4_mode() == 2,
                "Q4_DFLASH_LM_HEAD_W4=2 must select mode 2 (W4 for greedy + stochastic)");

        // Auto-dispatch policy matrix across (mode, greedy, batch_size):
        //   mode 0: always false (W8)
        //   mode 1 (default): true iff greedy && batch_size <= 2 (W4 for greedy B=1..2, W8 for stoch / B>=3)
        //   mode 2: always true (W4)
        for (int b : {1, 2, 3, 4, 8}) {
            require(!dflash2_should_use_w4_lm_head(0, true, b), "mode 0 greedy must use W8");
            require(!dflash2_should_use_w4_lm_head(0, false, b), "mode 0 stoch must use W8");
            require(dflash2_should_use_w4_lm_head(1, true, b) == (b <= 2),
                    "mode 1 greedy must use W4 iff B<=2");
            require(!dflash2_should_use_w4_lm_head(1, false, b),
                    "mode 1 stoch must always use W8");
            require(dflash2_should_use_w4_lm_head(2, true, b), "mode 2 greedy must use W4");
            require(dflash2_should_use_w4_lm_head(2, false, b), "mode 2 stoch must use W4");
        }
    }
    {
        EnvGuard guard("Q4_DFLASH_DRAFT_W8");
        ::unsetenv("Q4_DFLASH_DRAFT_W8");
        require(!dflash2_env_draft_w8_enabled() && dflash2_env_draft_w8_mode() == 0,
                "Q4_DFLASH_DRAFT_W8 unset must default to disabled (mode 0)");
        ::setenv("Q4_DFLASH_DRAFT_W8", "1", 1);
        require(dflash2_env_draft_w8_enabled() && dflash2_env_draft_w8_mode() == 1,
                "Q4_DFLASH_DRAFT_W8=1 must enable all-5L W8A16 draft layers (mode 1)");
        ::setenv("Q4_DFLASH_DRAFT_W8", "2", 1);
        require(dflash2_env_draft_w8_enabled() && dflash2_env_draft_w8_mode() == 2,
                "Q4_DFLASH_DRAFT_W8=2 must enable L1..L4 W8A16 + L0 BF16 draft layers (mode 2)");
        ::setenv("Q4_DFLASH_DRAFT_W8", "0", 1);
        require(!dflash2_env_draft_w8_enabled() && dflash2_env_draft_w8_mode() == 0,
                "Q4_DFLASH_DRAFT_W8=0 must disable W8A16 draft layers (mode 0)");
    }

    std::cout << "[PASS] w4_budget_and_env_toggles "
              << "(w4_lm_head_bytes=" << b_w4.draft_lm_head_w4_bytes
              << ", draft_w8_bytes=" << b_lw8.draft_layers_w8_bytes << ")\n";
}

void test_w4_lm_head_and_topk_cpu() {
    constexpr size_t kG = kDFlash2DraftLmHeadW4GroupSize; // 128
    constexpr size_t kTopK = kDFlash2SelectorTopK;          // 16

    auto run_matrix_case = [&](size_t N, size_t K, size_t M, size_t planted_row, uint32_t seed) {
        const size_t groups_per_row = K / kG;
        const size_t packed_cols = K / 8u;
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0f, 0.25f);

        std::vector<uint16_t> w_bf16(N * K, 0u);
        std::vector<uint16_t> x_bf16(M * K, 0u);
        for (size_t i = 0; i < M * K; ++i) {
            x_bf16[i] = dflash2_f32_to_bf16_bits(dist(rng));
        }
        // Row 0 stays all zeros; rows 1..N-1 random.
        for (size_t r = 1; r < N; ++r) {
            for (size_t j = 0; j < K; ++j) {
                w_bf16[r * K + j] = dflash2_f32_to_bf16_bits(dist(rng));
            }
        }
        // Plant strongly aligned row for x[0] so Top-1 is unambiguously planted_row.
        for (size_t j = 0; j < K; ++j) {
            w_bf16[planted_row * K + j] =
                dflash2_f32_to_bf16_bits(dflash2_bf16_bits_to_f32(x_bf16[j]) * 2.5f);
        }

        std::vector<uint32_t> w_packed(N * packed_cols, 0u);
        std::vector<float> w_scales(N * groups_per_row, -1.0f);
        dflash2_quantize_lm_head_w4_cpu(w_bf16, w_packed, w_scales, N, K);

        // Verify zero row produces 0.0f scales and all q == 0 (u == 8).
        for (size_t g = 0; g < groups_per_row; ++g) {
            require(w_scales[g] == 0.0f, "W4 zero row must produce 0.0f FP32 scale");
        }
        for (size_t pc = 0; pc < packed_cols; ++pc) {
            const uint32_t word = w_packed[pc];
            for (int nib = 0; nib < 8; ++nib) {
                const uint32_t u = (word >> (nib * 4)) & 0xFu;
                require(u == 8u, "W4 zero row must quantize every nibble to u=8 (q=0)");
            }
        }

        // Verify every non-zero row has pure FP32 group scales and q in [-7..7] (u in [1..15]).
        for (size_t r = 1; r < N; ++r) {
            for (size_t g = 0; g < groups_per_row; ++g) {
                float amax = 0.0f;
                for (size_t j = 0; j < kG; ++j) {
                    const float av = std::fabs(dflash2_bf16_bits_to_f32(w_bf16[r * K + g * kG + j]));
                    if (av > amax) amax = av;
                }
                const float sc = w_scales[r * groups_per_row + g];
                require(std::isfinite(sc) && sc >= 0.0f, "W4 group scale must be finite non-negative");
                if (amax > 0.0f) {
                    require_near(sc, amax / 7.0f, 1e-6, "W4 per-group FP32 scale exactness");
                } else {
                    require(sc == 0.0f, "W4 zero group must have 0.0f scale");
                }
                for (size_t j = 0; j < kG; ++j) {
                    const size_t k_idx = g * kG + j;
                    const uint32_t word = w_packed[r * packed_cols + (k_idx >> 3)];
                    const uint32_t u = (word >> ((k_idx & 7u) * 4u)) & 0xFu;
                    require(u >= 1u && u <= 15u, "W4 packed nibble u must be in [1..15]");
                    const int q = static_cast<int>(u) - 8;
                    require(q >= -7 && q <= 7, "W4 signed quant q must be in [-7..7]");
                    const float orig = dflash2_bf16_bits_to_f32(w_bf16[r * K + k_idx]);
                    const float deq = static_cast<float>(q) * sc;
                    require_near(deq, orig, 0.55 * static_cast<double>(sc) + 1e-5,
                                 "W4 symmetric dequant error bound");
                }
            }
        }

        // Verify Top-16 exactness vs brute-force float dot product AND recall vs BF16.
        std::vector<float> w4_vals(M * kTopK);
        std::vector<int32_t> w4_ids(M * kTopK);
        dflash2_lm_head_w4_topk_cpu(x_bf16, w_packed, w_scales, w4_vals, w4_ids, M, N, K, kTopK);

        struct Cand {
            float val;
            int32_t id;
        };
        auto better = [](const Cand& a, const Cand& b) noexcept {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        };

        size_t min_bf16_recall = kTopK;
        for (size_t m = 0; m < M; ++m) {
            std::vector<Cand> w4_brute(N);
            std::vector<Cand> bf16_ref(N);
            for (size_t r = 0; r < N; ++r) {
                float dot_w4 = 0.0f;
                float dot_bf16 = 0.0f;
                for (size_t g = 0; g < groups_per_row; ++g) {
                    const float sc = w_scales[r * groups_per_row + g];
                    float g_acc = 0.0f;
                    for (size_t j = 0; j < kG; ++j) {
                        const size_t k_idx = g * kG + j;
                        const float xv = dflash2_bf16_bits_to_f32(x_bf16[m * K + k_idx]);
                        const uint32_t word = w_packed[r * packed_cols + (k_idx >> 3)];
                        const int q = static_cast<int>((word >> ((k_idx & 7u) * 4u)) & 0xFu) - 8;
                        g_acc += xv * static_cast<float>(q);
                        dot_bf16 += xv * dflash2_bf16_bits_to_f32(w_bf16[r * K + k_idx]);
                    }
                    dot_w4 += g_acc * sc;
                }
                w4_brute[r] = {dflash2_round_bf16_f32(dot_w4), static_cast<int32_t>(r)};
                bf16_ref[r] = {dflash2_round_bf16_f32(dot_bf16), static_cast<int32_t>(r)};
            }
            std::sort(w4_brute.begin(), w4_brute.end(), better);
            std::sort(bf16_ref.begin(), bf16_ref.end(), better);

            std::set<int32_t> bf16_top;
            std::set<int32_t> w4_seen;
            for (size_t c = 0; c < kTopK; ++c) {
                bf16_top.insert(bf16_ref[c].id);
                const int32_t got_id = w4_ids[m * kTopK + c];
                const float got_val = w4_vals[m * kTopK + c];
                require(got_id >= 0 && static_cast<size_t>(got_id) < N, "W4 Top-K id out of bounds");
                require(w4_seen.insert(got_id).second, "W4 Top-K duplicate id");
                require(std::isfinite(got_val), "W4 Top-K value must be finite");
                if (c > 0u) {
                    const float pv = w4_vals[m * kTopK + c - 1u];
                    const int32_t pid = w4_ids[m * kTopK + c - 1u];
                    require((pv > got_val) || (pv == got_val && pid < got_id),
                            "W4 Top-K must be sorted descending with lower-ID tie-break");
                }
                require(got_id == w4_brute[c].id,
                        "W4 Top-16 id mismatch vs brute-force float dot product (N=" +
                            std::to_string(N) + ", K=" + std::to_string(K) + ", m=" +
                            std::to_string(m) + ", rank=" + std::to_string(c) + ")");
                require_near(got_val, w4_brute[c].val, 1e-4,
                             "W4 Top-16 value mismatch vs brute-force float dot product");
            }
            size_t recall = 0;
            for (int32_t id : w4_seen) {
                if (bf16_top.count(id) > 0u) ++recall;
            }
            if (recall < min_bf16_recall) min_bf16_recall = recall;
        }
        require(w4_ids[0] == static_cast<int32_t>(planted_row),
                "W4 Top-1 must recover planted row " + std::to_string(planted_row));
        require(min_bf16_recall >= 12u,
                "W4 vs BF16 Top-16 recall too low on synthetic matrix N=" +
                    std::to_string(N) + " K=" + std::to_string(K) +
                    " (min=" + std::to_string(min_bf16_recall) + "/16)");
        return min_bf16_recall;
    };

    const size_t recall_small = run_matrix_case(/*N=*/64, /*K=*/256, /*M=*/4, /*planted=*/37, 4201u);
    const size_t recall_prod = run_matrix_case(/*N=*/128, /*K=*/2048, /*M=*/4, /*planted=*/91, 8402u);

    // Exact tie-break check (lower token ID wins on equal BF16-rounded logit).
    {
        constexpr size_t Nt = 8, Kt = 256, TopKt = 4;
        std::vector<uint16_t> xt(Kt, dflash2_f32_to_bf16_bits(1.0f));
        std::vector<uint16_t> wt(Nt * Kt, dflash2_f32_to_bf16_bits(0.5f));
        for (size_t r : {size_t{1}, size_t{2}, size_t{5}, size_t{7}}) {
            for (size_t k = 0; k < Kt; ++k) wt[r * Kt + k] = dflash2_f32_to_bf16_bits(2.0f);
        }
        std::vector<uint32_t> wt_packed(Nt * (Kt / 8u));
        std::vector<float> wt_sc(Nt * (Kt / kG));
        dflash2_quantize_lm_head_w4_cpu(wt, wt_packed, wt_sc, Nt, Kt);
        std::vector<float> tv(TopKt);
        std::vector<int32_t> tid(TopKt);
        dflash2_lm_head_w4_topk_cpu(xt, wt_packed, wt_sc, tv, tid, 1u, Nt, Kt, TopKt);
        require(tid == std::vector<int32_t>({1, 2, 5, 7}),
                "W4 Top-K tie-break must prefer lower token IDs");
    }

    std::cout << "[PASS] w4_lm_head_and_topk_cpu "
              << "(bf16_recall_64x256_min=" << recall_small << "/16"
              << ", bf16_recall_128x2048_min=" << recall_prod << "/16)\n";
}
void test_selector_tree2_cpu() {
    constexpr size_t kV = 64;
    constexpr size_t kR = 16;
    constexpr size_t kK = 16;
    constexpr size_t kGamma = 3; // blk = 4
    constexpr int32_t kAnchor = 7;

    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<uint16_t> hp(kGamma * kR);
    std::vector<uint16_t> pred_cb(kV * kR);
    std::vector<uint16_t> succ_cb(kV * kR);
    for (auto& v : hp) v = dflash2_f32_to_bf16_bits(ud(rng));
    for (auto& v : pred_cb) v = dflash2_f32_to_bf16_bits(ud(rng));
    for (auto& v : succ_cb) v = dflash2_f32_to_bf16_bits(ud(rng));

    std::vector<int32_t> cand_ids(kGamma * kK);
    std::vector<float> unary_vals(kGamma * kK);
    for (size_t e = 0; e < kGamma; ++e) {
        for (size_t c = 0; c < kK; ++c) {
            cand_ids[e * kK + c] = static_cast<int32_t>((e * 19u + c * 3u) % kV);
            unary_vals[e * kK + c] = 1.5f - 0.12f * static_cast<float>(c) + 0.05f * ud(rng);
        }
    }

    // 1. Greedy: Branch A must match linear selector bit-for-bit; Branch B must pick a distinct
    //    slot-0 candidate (b0 != a0) and continue with exact bigram walk for e = 1..2.
    std::vector<int32_t> lin_ids(kGamma);
    std::vector<float> lin_probs(kGamma * kK);
    float lin_exp = -1.0f;
    dflash2_candidate_selector_cpu(
        hp, cand_ids, unary_vals, pred_cb, succ_cb, kAnchor, kGamma,
        /*greedy=*/true, 0.0f, {}, lin_ids, lin_probs, kV, kR, kK, 1.0f, &lin_exp);

    std::vector<int32_t> tree_a(kGamma), tree_b(kGamma);
    std::vector<float> probs_a(kGamma * kK), probs_b(kGamma * kK);
    float tree_exp = -1.0f;
    dflash2_candidate_selector_tree2_cpu(
        hp, cand_ids, unary_vals, pred_cb, succ_cb, kAnchor, kGamma,
        /*greedy=*/true, 0.0f, {}, {}, tree_a, tree_b, probs_a, probs_b, kV, kR, kK, 1.0f, &tree_exp);

    require(tree_a == lin_ids, "tree2 greedy Branch A must match linear selector bit-for-bit");
    require(probs_a == lin_probs, "tree2 greedy Branch A probs must match linear selector");
    require_near(tree_exp, lin_exp, 1e-6, "tree2 greedy expected_accept must match Branch A");
    require(tree_b[0] != tree_a[0], "tree2 greedy Branch B slot 0 must be strictly distinct from Branch A");

    // Verify Branch B continuation e=1..2 matches linear selector starting from anchor = tree_b[0].
    std::vector<int32_t> b_tail_ref(kGamma - 1u);
    dflash2_candidate_selector_cpu(
        std::span<const uint16_t>(hp).subspan(kR),
        std::span<const int32_t>(cand_ids).subspan(kK),
        std::span<const float>(unary_vals).subspan(kK),
        pred_cb, succ_cb, tree_b[0], kGamma - 1u,
        /*greedy=*/true, 0.0f, {}, b_tail_ref, {}, kV, kR, kK, 1.0f, nullptr);
    require(tree_b[1] == b_tail_ref[0] && tree_b[2] == b_tail_ref[1],
            "tree2 greedy Branch B slots 1..2 must match bigram continuation from b0");

    // 2. Stochastic: q_B[0] must zero out Branch A's chosen token and renormalize to 1.0.
    const std::array<double, kGamma> ua = {0.23, 0.61, 0.14};
    const std::array<double, kGamma> ub = {0.47, 0.82, 0.09};
    std::vector<int32_t> slin_ids(kGamma);
    std::vector<float> slin_probs(kGamma * kK);
    dflash2_candidate_selector_cpu(
        hp, cand_ids, unary_vals, pred_cb, succ_cb, kAnchor, kGamma,
        /*greedy=*/false, 0.8f, ua, slin_ids, slin_probs, kV, kR, kK, 0.9f, nullptr);
    dflash2_candidate_selector_tree2_cpu(
        hp, cand_ids, unary_vals, pred_cb, succ_cb, kAnchor, kGamma,
        /*greedy=*/false, 0.8f, ua, ub, tree_a, tree_b, probs_a, probs_b, kV, kR, kK, 0.9f, nullptr);

    require(tree_a == slin_ids, "tree2 stochastic Branch A must match linear selector");
    require(probs_a == slin_probs, "tree2 stochastic q_A must match linear selector");
    require(tree_b[0] != tree_a[0], "tree2 stochastic Branch B slot 0 must be sampled without replacement");
    double sum_qb0 = 0.0;
    for (size_t c = 0; c < kK; ++c) {
        if (cand_ids[c] == tree_a[0]) {
            require(probs_b[c] == 0.0f, "tree2 stochastic q_B[0] must put zero mass on a0");
        }
        sum_qb0 += static_cast<double>(probs_b[c]);
    }
    require_near(sum_qb0, 1.0, 1e-5, "tree2 stochastic q_B[0] must sum to 1.0");

    // 3. Degenerate stochastic (tiny top_p forces one-hot q_A[0]): q_B[0] must fall back to
    //    valid one-hot on 2nd-highest candidate with b0 != a0 and sum(q_B[0]) == 1.0.
    dflash2_candidate_selector_tree2_cpu(
        hp, cand_ids, unary_vals, pred_cb, succ_cb, kAnchor, kGamma,
        /*greedy=*/false, 0.5f, ua, ub, tree_a, tree_b, probs_a, probs_b, kV, kR, kK, 1.0e-6f, nullptr);
    require(tree_b[0] != tree_a[0], "tree2 degenerate one-hot fallback must still keep b0 != a0");
    double sum_deg = 0.0;
    for (size_t c = 0; c < kK; ++c) sum_deg += static_cast<double>(probs_b[c]);
    require_near(sum_deg, 1.0, 1e-6, "tree2 degenerate fallback q_B[0] must sum to 1.0");

    // 4. 3-way zero-lag router metrics (gamma=7: A[0..6], B[0..2], {E_lin4, E_tree, E_lin8})
    {
        constexpr size_t kG7 = 7;
        std::vector<uint16_t> hp7(kG7 * kR, dflash2_f32_to_bf16_bits(0.0f));
        std::vector<int32_t> cands7(kG7 * kK);
        std::vector<float> unary7(kG7 * kK, -10.0f);
        for (size_t e = 0; e < kG7; ++e) {
            for (size_t c = 0; c < kK; ++c) cands7[e * kK + c] = static_cast<int32_t>(c);
        }
        // Ambiguous 2-way split at slot 0 (scores 2.0 vs 1.9), weak tail -> Tree2x4 must win!
        unary7[0 * kK + 0] = 2.0f;
        unary7[0 * kK + 1] = 1.9f;
        for (size_t e = 1; e < kG7; ++e) {
            unary7[e * kK + 0] = 1.0f;
            unary7[e * kK + 1] = 0.8f;
        }
        std::vector<int32_t> da7(kG7), db3(3);
        std::vector<float> pa7(kG7 * kK), pb3(3 * kK);
        float ea7 = 0.0f;
        float metrics[3]{};
        dflash2_candidate_selector_tree2_cpu(
            hp7, cands7, unary7, pred_cb, succ_cb, /*anchor=*/0, kG7,
            /*greedy=*/true, 0.0f, {}, {}, da7, db3, pa7, pb3, kV, kR, kK, 1.0f, &ea7, metrics);
        require(da7[0] == 0 && db3[0] == 1, "router3 greedy picks top-1 & top-2 at slot 0");
        require(metrics[0] > 0.0f && metrics[1] > metrics[0] && metrics[2] >= metrics[0],
                "router3 metrics ordering E_tree > E_lin4 and E_lin8 >= E_lin4");
        require_near(metrics[2], ea7, 1e-6, "router3 E_lin8 matches out_expected_accept");
        require(select_dflash_router3_mode(metrics[0], metrics[1], metrics[2], 1.0f) ==
                    DFlashRouter3Mode::Tree2x4,
                "ambiguous 2-way split selects Tree2x4");

        // Peaked chain (score 10.0 vs -10.0 on all 7 slots) -> Lin8 must win!
        for (size_t e = 0; e < kG7; ++e) {
            for (size_t c = 0; c < kK; ++c) unary7[e * kK + c] = (c == 0) ? 10.0f : -10.0f;
        }
        dflash2_candidate_selector_tree2_cpu(
            hp7, cands7, unary7, pred_cb, succ_cb, /*anchor=*/0, kG7,
            /*greedy=*/true, 0.0f, {}, {}, da7, db3, pa7, pb3, kV, kR, kK, 1.0f, &ea7, metrics);
        require_near(metrics[0], 3.0, 1e-4, "peaked chain E_lin4 ~ 3.0");
        require_near(metrics[2], 7.0, 1e-4, "peaked chain E_lin8 ~ 7.0");
        require(select_dflash_router3_mode(metrics[0], metrics[1], metrics[2], 1.0f) ==
                    DFlashRouter3Mode::Lin8,
                "peaked chain selects Lin8");

        // Flat diffuse distribution (all 16 cands equal) -> Lin4 (M=4) must beat Tree2x4 & Lin8!
        for (size_t e = 0; e < kG7; ++e) {
            for (size_t c = 0; c < kK; ++c) unary7[e * kK + c] = 0.0f;
        }
        dflash2_candidate_selector_tree2_cpu(
            hp7, cands7, unary7, pred_cb, succ_cb, /*anchor=*/0, kG7,
            /*greedy=*/true, 0.0f, {}, {}, da7, db3, pa7, pb3, kV, kR, kK, 1.0f, &ea7, metrics);
        require(select_dflash_router3_mode(metrics[0], metrics[1], metrics[2], 1.0f) ==
                    DFlashRouter3Mode::Lin4,
                "flat diffuse distribution selects Lin4 (saves M=4->M=8 step cost)");
    }

    std::cout << "[PASS] test_selector_tree2_cpu\n";
}

} // namespace

int main(int argc, char** argv) {
    const auto pos_args = q4::test::collect_positional_args(argc, argv);

    std::filesystem::path model_dir;
    if (!pos_args.empty() && !pos_args[0].empty()) {
        model_dir = pos_args[0];
    } else if (const char* env_dflash = std::getenv("Q4_DFLASH_MODEL_DIR");
               env_dflash != nullptr && env_dflash[0] != '\0') {
        model_dir = env_dflash;
    }

    std::filesystem::path target_model_dir;
    if (pos_args.size() >= 2 && !pos_args[1].empty()) {
        target_model_dir = pos_args[1];
    } else if (const char* env_target = std::getenv("Q4_MODEL_DIR");
               env_target != nullptr && env_target[0] != '\0') {
        target_model_dir = env_target;
    }

    q4::test::TestRunner runner("engine_dflash2_test", argc, argv);
    runner.add("dflash_batch_graph_plan", test_dflash_batch_graph_plan);
    runner.add("dflash_page_rows", test_dflash_page_rows);
    runner.add("specs_layout_and_budget", test_specs_layout_and_budget);
    runner.add("header_validation_negative_cases", test_header_validation_negative_cases);
    runner.add("cpu_primitives", test_cpu_primitives);
    runner.add("w8_lm_head_and_topk_cpu", test_w8_lm_head_and_topk_cpu);
    runner.add("selector_top_p_and_expected_accept", test_selector_top_p_and_expected_accept);
    runner.add("selector_tree2_cpu", test_selector_tree2_cpu);
    runner.add("synthetic_end_to_end_and_rollback", test_synthetic_end_to_end_and_rollback);
    runner.add("precompute_and_scatter_cpu", test_precompute_and_scatter_cpu);
    runner.add("sliding_gqa_full_window_2048_cpu", test_sliding_gqa_full_window_2048_cpu);
    runner.add("w8_stage1_reg_top16_merge_cpu", test_w8_stage1_reg_top16_merge_cpu);
    runner.add("w4_budget_and_env_toggles", test_w4_budget_and_env_toggles);
    runner.add("w4_lm_head_and_topk_cpu", test_w4_lm_head_and_topk_cpu);
    runner.add("real_checkpoint_validation", [&]() {
        test_real_checkpoint_validation(model_dir, target_model_dir);
    });
    return runner.run_all();
}
