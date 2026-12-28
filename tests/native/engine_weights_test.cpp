#include "engine/core/arena.hpp"
#include "engine/models/qwen4/weights.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace q4::engine;

void require(bool ok, const std::string& msg) {
    if (!ok) throw q4::test::TestFailure("TEST FAILED: " + msg);
}

template <class Ex, class Fn>
void require_throws(Fn&& fn, const std::string& msg) {
    bool caught = false;
    try {
        fn();
    } catch (const Ex&) {
        caught = true;
    }
    require(caught, msg);
}

void test_arena_planner() {
    ArenaPlanner arena(4096);
    require(arena.capacity() == 4096, "capacity mismatch");
    require(arena.default_alignment() == 256, "default alignment must be 256");
    require(arena.used() == 0 && arena.peak() == 0 && arena.remaining() == 4096,
            "initial state mismatch");

    // 256-byte alignment check.
    const size_t a = arena.allocate(13);
    require(a == 0, "first offset must be 0");
    require(arena.used() == 13, "used after 13 bytes");

    const size_t b = arena.allocate(100);
    require(b == 256 && (b % 256) == 0, "second allocation must align to 256");
    require(arena.used() == 356, "used after 256+100");

    // Custom alignment check (512).
    const size_t c = arena.allocate(1, 512);
    require(c == 512 && (c % 512) == 0, "custom 512-byte alignment");
    require(arena.used() == 513, "used after 512+1");

    // Non-power-of-two alignment must throw.
    require_throws<std::invalid_argument>([&] { (void)arena.allocate(16, 300); },
                                          "non-pow2 alignment should throw");
    require_throws<std::invalid_argument>([&] { ArenaPlanner bad(1024, 0); },
                                          "zero default alignment should throw");
    require_throws<std::invalid_argument>([&] { ArenaPlanner bad(1024, 192); },
                                          "non-pow2 default alignment should throw");

    // Scoped mark/reset and peak preservation.
    const size_t m0 = arena.mark();
    size_t peak_inside = 0;
    {
        auto sc = arena.scope();
        const size_t d = arena.allocate_array<float>(256); // 1024 bytes at 768
        require(d == 768 && (d % 256) == 0, "scoped alloc offset");
        peak_inside = arena.used();
        require(peak_inside == 1792, "scoped used bytes");
        {
            auto inner = arena.scope();
            const size_t e = arena.allocate(512);
            require(e == 1792, "inner alloc offset");
            require(arena.peak() == 2304, "inner peak");
            // Invalid forward reset must throw.
            require_throws<std::invalid_argument>([&] { arena.reset(3000); },
                                                  "forward reset should throw");
        }
        require(arena.used() == 1792, "inner scope reset");
    }
    require(arena.mark() == m0, "outer scope reset");
    require(arena.peak() == 2304 && peak_inside == 1792, "peak retained after reset");

    // Overflow checks (capacity & size_t wraparound).
    require_throws<std::overflow_error>([&] { (void)arena.allocate(4096); },
                                          "exceeding capacity should throw");
    require_throws<std::overflow_error>(
        [&] { (void)arena.allocate(std::numeric_limits<size_t>::max()); },
        "huge byte allocation should throw");
    require_throws<std::overflow_error>(
        [&] { (void)arena.allocate_array<double>(std::numeric_limits<size_t>::max() / 2); },
        "array byte overflow should throw");

    // Resetting all returns offset to 0 while keeping peak until cleared.
    arena.reset_all();
    require(arena.used() == 0 && arena.remaining() == 4096 && arena.peak() == 2304,
            "reset_all semantics");
    arena.reset_peak();
    require(arena.peak() == 0, "reset_peak semantics");

    // Exact capacity fit check.
    const size_t exact = arena.allocate(4096);
    require(exact == 0 && arena.remaining() == 0, "exact fit");
    require_throws<std::overflow_error>([&] { (void)arena.allocate(1); },
                                          "alloc after exact fit should throw");

    std::cout << "[PASS] arena_planner\n";
}

void test_pool_layout_and_budget() {
    const auto layout = plan_weight_pools(/*include_experts=*/true, kArenaAlignment);

    auto check_aligned = [](size_t off, const std::string& label) {
        require((off % kArenaAlignment) == 0, label + " not 256B aligned: " + std::to_string(off));
    };

    struct Range {
        size_t start;
        size_t end;
        std::string label;
    };
    auto check_disjoint = [&](std::vector<Range>& ranges, size_t pool_size, const std::string& pool) {
        std::sort(ranges.begin(), ranges.end(),
                  [](const Range& x, const Range& y) { return x.start < y.start; });
        for (size_t i = 0; i < ranges.size(); ++i) {
            check_aligned(ranges[i].start, pool + ":" + ranges[i].label);
            require(ranges[i].end <= pool_size, pool + ":" + ranges[i].label + " exceeds pool");
            if (i > 0) {
                require(ranges[i].start >= ranges[i - 1].end,
                        pool + " overlap between " + ranges[i - 1].label + " and " + ranges[i].label);
            }
        }
    };

    std::vector<Range> dense_ranges, expert_ranges, scale_ranges;
    auto push = [](std::vector<Range>& v, size_t s, size_t len, const std::string& l) {
        v.push_back({s, s + len, l});
    };

    push(dense_ranges, layout.embed_tokens, kVocab * kHidden * 2, "embed_tokens");
    push(dense_ranges, layout.lm_head, kVocab * kHidden * 2, "lm_head");
    push(dense_ranges, layout.final_hc.norm, kHcDim * 2, "final_hc.norm");
    push(dense_ranges, layout.final_hc.down, kHcRank * kHcDim * 2, "final_hc.down");
    push(dense_ranges, layout.final_hc.up, kHcDim * kHcRank * 2, "final_hc.up");
    push(dense_ranges, layout.ple.kv_proj, kPleKvRows * kHidden * 2, "ple.kv");
    push(dense_ranges, layout.ple.norm_key, kHcDim * 2, "ple.norm_key");
    push(dense_ranges, layout.ple.norm_query, kHcDim * 2, "ple.norm_query");
    push(dense_ranges, layout.ple.norm_conv, kHcDim * 2, "ple.norm_conv");
    push(dense_ranges, layout.ple.conv1d, kHcDim * kPleConvK * 2, "ple.conv1d");
    push(dense_ranges, layout.ple.weight_scale, 2, "ple.scale");

    size_t gdn_count = 0, qsa_count = 0;
    for (size_t i = 0; i < kLayers; ++i) {
        const auto& l = layout.layers[i];
        const std::string p = "L" + std::to_string(i);
        push(dense_ranges, l.attn_hc.norm, kHcDim * 2, p + ".attn_hc.norm");
        push(dense_ranges, l.attn_hc.packed_down_inject, kHcPackedRows * kHcDim * 2, p + ".attn_hc.packed");
        push(dense_ranges, l.attn_hc.up, kHcDim * kHcRank * 2, p + ".attn_hc.up");
        push(dense_ranges, l.mlp_hc.norm, kHcDim * 2, p + ".mlp_hc.norm");
        push(dense_ranges, l.mlp_hc.packed_down_inject, kHcPackedRows * kHcDim * 2, p + ".mlp_hc.packed");
        push(dense_ranges, l.mlp_hc.up, kHcDim * kHcRank * 2, p + ".mlp_hc.up");

        if (is_gdn_layer(i)) {
            ++gdn_count;
            require(kGdnQkvzbaRows == 12352, "kGdnQkvzbaRows must be 12352");
            require(l.gdn.in_proj_qkvzba == l.gdn.in_proj_qkvz,
                    p + ".gdn.in_proj_qkvzba must equal in_proj_qkvz");
            require(l.gdn.in_proj_ba == l.gdn.in_proj_qkvz + kGdnQkvzRows * kHidden * 2,
                    p + ".gdn.in_proj_ba must be strictly contiguous after in_proj_qkvz");
            require((l.gdn.in_proj_ba % kArenaAlignment) == 0,
                    p + ".gdn.in_proj_ba must remain 256B aligned");
            push(dense_ranges, l.gdn.in_proj_qkvz, kGdnQkvzRows * kHidden * 2, p + ".gdn.qkvz");
            push(dense_ranges, l.gdn.in_proj_ba, kGdnBaRows * kHidden * 2, p + ".gdn.ba");
            push(dense_ranges, l.gdn.out_proj, kHidden * kGdnOutCols * 2, p + ".gdn.out");
            push(dense_ranges, l.gdn.conv1d, kGdnQkvRows * kGdnConvK * 2, p + ".gdn.conv1d");
            push(dense_ranges, l.gdn.a_log, kGdnHeads * 2, p + ".gdn.a_log");
            push(dense_ranges, l.gdn.dt_bias, kGdnHeads * 2, p + ".gdn.dt_bias");
            push(dense_ranges, l.gdn.norm, kGdnHeadDim * 2, p + ".gdn.norm");
        } else {
            ++qsa_count;
            push(dense_ranges, l.qsa.qkv_idx_proj, kQsaQkvIdxRows * kHidden * 2, p + ".qsa.qkv_idx");
            push(dense_ranges, l.qsa.o_proj, kHidden * kQsaOCols * 2, p + ".qsa.o");
            push(dense_ranges, l.qsa.q_norm, kQsaHeadDim * 2, p + ".qsa.q_norm");
            push(dense_ranges, l.qsa.k_norm, kQsaHeadDim * 2, p + ".qsa.k_norm");
            push(dense_ranges, l.qsa.indexer_q_norm, kQsaIdxHeadDim * 2, p + ".qsa.iq_norm");
            push(dense_ranges, l.qsa.indexer_k_norm, kQsaIdxHeadDim * 2, p + ".qsa.ik_norm");
        }
        push(dense_ranges, l.mlp.router, kExperts * kHidden * 2, p + ".mlp.router");
        push(dense_ranges, l.mlp.shared_expert_gate, kHidden * 2, p + ".mlp.sgate");
        push(dense_ranges, l.mlp.shared_expert_gate_up, kExpertGateUpRows * kHidden * 2, p + ".mlp.sgup");
        push(dense_ranges, l.mlp.shared_expert_down, kHidden * kExpertIntermediate * 2, p + ".mlp.sdown");

        push(expert_ranges, l.mlp.w13, kExpertW13LayerBytes, p + ".exp.w13");
        push(expert_ranges, l.mlp.w2, kExpertW2LayerBytes, p + ".exp.w2");
        push(scale_ranges, l.mlp.w13_scale_inv, kExpertW13ScaleLayerElems * sizeof(float), p + ".exp.s13");
        push(scale_ranges, l.mlp.w2_scale_inv, kExpertW2ScaleLayerElems * sizeof(float), p + ".exp.s2");
    }

    require(gdn_count == 30 && qsa_count == 10, "expected 30 GDN and 10 QSA layers");
    check_disjoint(dense_ranges, layout.dense_bf16_bytes, "dense_bf16");
    check_disjoint(expert_ranges, layout.fp8_expert_bytes, "fp8_expert");
    check_disjoint(scale_ranges, layout.fp32_scale_bytes, "fp32_scale");

    // Verify exact budget arithmetic.
    LoadOptions opts{};
    opts.ple_max_staging_tokens = 8192;
    opts.scratch_arena_bytes = 512ull << 20;
    const auto budget = calculate_weight_budget(opts);

    require(budget.embed_tokens_bytes == 1017118720ull, "embed_tokens bytes");
    require(budget.lm_head_bytes == 1017118720ull, "lm_head bytes");
    require(budget.final_hc_bytes == 8404992ull, "final_hc bytes");
    require(budget.hc_padding_bytes == 80ull * 12 * 8192 * 2, "HC padding bytes");
    require(budget.fp8_expert_weights_bytes == 40ull * 256 * 3 * 1048576ull,
            "FP8 expert bytes == 30 GiB");
    require(budget.fp8_expert_weights_bytes == budget.fp8_expert_weights_aligned_bytes,
            "FP8 experts are naturally 256B aligned");
    require(budget.fp32_expert_scales_bytes == 40ull * 256 * 3 * 256ull,
            "FP32 scale_inv bytes == 7.5 MiB");
    require(budget.fp32_expert_scales_bytes == budget.fp32_expert_scales_aligned_bytes,
            "FP32 scale_inv naturally 256B aligned");
    require(budget.ple_table_fp8_bytes == 128ull * 1250028 * 128,
            "PLE table FP8 bytes");
    require(budget.ple_metadata_bytes == 280ull, "PLE metadata bytes");
    require(budget.dense_bf16_aligned_bytes >= budget.dense_bf16_unaligned_bytes + budget.hc_padding_bytes,
            "aligned dense >= unaligned + HC padding");
    require(budget.ple_staging_host_bytes == 8192ull * 2048, "PLE host staging bytes");
    require(budget.ple_staging_device_bytes == 8192ull * 2048, "PLE device staging bytes");
    require(budget.total_vram_weights_bytes() ==
                budget.dense_bf16_aligned_bytes +
                budget.fp8_expert_weights_bytes +
                budget.fp32_expert_scales_bytes,
            "default VRAM weights exclude host PLE table");
    require(budget.total_vram_bytes() ==
                budget.total_vram_weights_bytes() +
                budget.ple_staging_device_bytes +
                opts.scratch_arena_bytes,
            "total VRAM math");
    require(budget.total_host_ram_bytes() ==
                budget.ple_metadata_bytes + budget.ple_staging_host_bytes,
            "default demand-only host RAM math");

    // Check GPU-resident PLE and full pinned host PLE variants.
    constexpr size_t kExactPleTableBytes = 20480458752ull;
    require(!LoadOptions{}.ple_table_on_gpu, "default ple_table_on_gpu must remain false");
    require(budget.ple_table_fp8_bytes == kExactPleTableBytes, "exact PLE table byte size");

    LoadOptions gpu_ple = opts;
    gpu_ple.ple_table_on_gpu = true;
    const auto bgpu = calculate_weight_budget(gpu_ple);
    require(bgpu.ple_table_on_gpu, "GPU-resident PLE flag propagated");
    require(bgpu.total_vram_weights_bytes() ==
                budget.total_vram_weights_bytes() + kExactPleTableBytes,
            "GPU-resident PLE VRAM weights math");
    require(bgpu.total_vram_bytes() ==
                budget.total_vram_bytes() + kExactPleTableBytes,
            "GPU-resident PLE total VRAM math");
    require(bgpu.total_host_ram_bytes() == budget.total_host_ram_bytes(),
            "GPU-resident PLE excludes table from host RAM");

    LoadOptions pinned_ple = opts;
    pinned_ple.pin_full_ple_table = true;
    const auto bpinned = calculate_weight_budget(pinned_ple);
    require(bpinned.total_host_ram_bytes() ==
                kExactPleTableBytes + budget.ple_metadata_bytes + budget.ple_staging_host_bytes,
            "pinned full PLE host RAM math");

    LoadOptions gpu_overrides_pinned = opts;
    gpu_overrides_pinned.ple_table_on_gpu = true;
    gpu_overrides_pinned.pin_full_ple_table = true;
    const auto bgpu_pin = calculate_weight_budget(gpu_overrides_pinned);
    require(bgpu_pin.total_vram_bytes() ==
                bpinned.total_vram_bytes() + kExactPleTableBytes,
            "ple_table_on_gpu adds exact 20,480,458,752 B to VRAM");
    require(bgpu_pin.total_host_ram_bytes() ==
                bpinned.total_host_ram_bytes() - kExactPleTableBytes,
            "ple_table_on_gpu removes exact 20,480,458,752 B from host RAM");

    std::cout << "[PASS] pool_layout_and_budget "
              << "(dense_bf16=" << budget.dense_bf16_aligned_bytes
              << " fp8_experts=" << budget.fp8_expert_weights_bytes
              << " fp32_scales=" << budget.fp32_expert_scales_bytes
              << " ple_table=" << budget.ple_table_fp8_bytes << ")\n";
}

void test_specs_uniqueness() {
    const auto specs = expected_all_text_specs(/*include_experts=*/true, /*include_ple_table=*/true);
    std::set<std::string> names;
    for (const auto& s : specs) {
        require(s.dtype != "E8M0" && s.dtype.find("E8M0") == std::string::npos,
                "forbidden E8M0 in spec: " + s.name);
        require(s.expected_bytes() > 0, "zero-sized spec: " + s.name);
        require(names.insert(s.name).second, "duplicate spec name: " + s.name);
    }
    // 5 globals + 30*22 GDN/HC/MLP dense + 10*22 QSA/HC/MLP dense + 7 PLE dense
    // + 40*256*6 experts/scales + (3+128) PLE metadata/shards = 62463 tensors.
    require(specs.size() == 5 + 40 * 22 + 7 + 40 * 256 * 6 + 131,
            "unexpected total text spec count: " + std::to_string(specs.size()));
    std::cout << "[PASS] specs_uniqueness (count=" << specs.size() << ")\n";
}

template <class Ex, class Fn>
void require_throws_containing(Fn&& fn, const std::string& substr, const std::string& msg) {
    bool caught = false;
    std::string what_msg;
    try {
        fn();
    } catch (const Ex& e) {
        caught = true;
        what_msg = e.what();
    }
    require(caught, msg + " (did not throw)");
    require(what_msg.find(substr) != std::string::npos,
            msg + " (unexpected error: '" + what_msg + "', expected substring '" + substr + "')");
}

void test_hardened_validation_and_finite_checks() {
    // 1. Forbidden E8M0 / UE8M0 / MXFP scale dtypes must be strictly rejected case-insensitively.
    for (std::string_view bad : {"E8M0", "UE8M0", "F8_E8M0", "FP8_E8M0", "E8M0FNU",
                                 "e8m0", "ue8m0", "Ue8M0", "MXFP8", "mxfp4"}) {
        require(is_forbidden_scale_dtype(bad), "expected forbidden dtype: " + std::string(bad));
        q4::TensorView tv{std::string(bad), {4, 16}, 0, 64, 0};
        TensorSpec spec{"layer.0.mlp.experts.0.gate_proj.weight_scale_inv", "F32", {4, 16}};
        require_throws_containing<std::runtime_error>(
            [&] { validate_tensor_view(spec.name, tv, spec); },
            "forbidden E8M0/UE8M0",
            "validate_tensor_view must reject " + std::string(bad));
    }
    for (std::string_view ok : {"BF16", "F16", "F8_E4M3", "F32", "I64", "I32", "U8", "I8"}) {
        require(!is_forbidden_scale_dtype(ok), "valid dtype falsely flagged: " + std::string(ok));
    }

    // 2. Valid tensor view passes.
    {
        TensorSpec spec{"model.language_model.layers.0.linear_attn.norm.weight", "BF16", {128}};
        q4::TensorView ok_tv{"BF16", {128}, 0, 256, 0};
        validate_tensor_view(spec.name, ok_tv, spec);

        // Dtype mismatch.
        q4::TensorView bad_dt{"F16", {128}, 0, 256, 0};
        require_throws_containing<std::runtime_error>(
            [&] { validate_tensor_view(spec.name, bad_dt, spec); },
            "dtype mismatch", "F16 vs BF16 mismatch");

        // Unsupported dtype.
        q4::TensorView unk_dt{"F4_E2M1", {128}, 0, 64, 0};
        require_throws_containing<std::runtime_error>(
            [&] { validate_tensor_view(spec.name, unk_dt, spec); },
            "unsupported tensor dtype", "unknown dtype");

        // Shape mismatch (wrong dim & wrong rank).
        q4::TensorView bad_shape{"BF16", {64}, 0, 128, 0};
        require_throws_containing<std::runtime_error>(
            [&] { validate_tensor_view(spec.name, bad_shape, spec); },
            "shape mismatch", "shape dim mismatch");

        q4::TensorView bad_rank{"BF16", {1, 128}, 0, 256, 0};
        require_throws_containing<std::runtime_error>(
            [&] { validate_tensor_view(spec.name, bad_rank, spec); },
            "shape mismatch", "shape rank mismatch");

        // Truncated tensor (bytes < expected, including 0 bytes).
        q4::TensorView trunc_tv{"BF16", {128}, 0, 254, 0};
        require_throws_containing<std::runtime_error>(
            [&] { validate_tensor_view(spec.name, trunc_tv, spec); },
            "truncated tensor", "truncated by 2 bytes");

        q4::TensorView zero_tv{"BF16", {128}, 0, 0, 0};
        require_throws_containing<std::runtime_error>(
            [&] { validate_tensor_view(spec.name, zero_tv, spec); },
            "truncated tensor", "zero-byte truncated tensor");

        // Oversized tensor (bytes > expected).
        q4::TensorView over_tv{"BF16", {128}, 0, 258, 0};
        require_throws_containing<std::runtime_error>(
            [&] { validate_tensor_view(spec.name, over_tv, spec); },
            "oversized tensor", "oversized by 2 bytes");
    }

    // 3. Overflow-safe checked_expected_bytes.
    require_throws<std::overflow_error>(
        [&] {
            TensorSpec huge{"huge", "BF16", {size_t(1) << 33, size_t(1) << 33}};
            (void)checked_expected_bytes(huge);
        },
        "element count overflow should throw");
    require_throws<std::runtime_error>(
        [&] {
            TensorSpec empty_shape{"empty", "BF16", {}};
            (void)checked_expected_bytes(empty_shape);
        },
        "empty shape should throw");
    require_throws<std::runtime_error>(
        [&] {
            TensorSpec zero_dim{"zero", "BF16", {16, 0}};
            (void)checked_expected_bytes(zero_dim);
        },
        "zero dim should throw");

    // 4. Fast SIMD BF16 NaN/Inf check helper across aligned and unaligned sizes.
    for (size_t n : {size_t(0), size_t(1), size_t(15), size_t(16), size_t(63),
                     size_t(64), size_t(65), size_t(127), size_t(128), size_t(131), size_t(513)}) {
        std::vector<uint16_t> buf(n);
        for (size_t i = 0; i < n; ++i) {
            // Mix +0, -0, subnormals, normal +/- values, max finite 0x7F7F / 0xFF7F.
            static constexpr uint16_t kValid[] = {
                0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x3F80u, 0xBF80u, 0x7F7Fu, 0xFF7Fu
            };
            buf[i] = kValid[i & 7u];
        }
        const auto ok_res = check_bf16_finite(buf);
        require(ok_res.ok, "valid BF16 buffer flagged bad at n=" + std::to_string(n));
        validate_bf16_finite_or_throw(buf, "test.bf16");

        if (n > 0) {
            const std::vector<size_t> positions = {0, n / 2, n - 1};
            for (size_t pos : positions) {
                for (uint16_t bad_bits : {uint16_t(0x7F80u), uint16_t(0xFF80u),
                                          uint16_t(0x7FC0u), uint16_t(0xFFC0u),
                                          uint16_t(0x7F81u)}) {
                    const uint16_t saved = buf[pos];
                    buf[pos] = bad_bits;
                    const auto res = check_bf16_finite(buf);
                    require(!res.ok && res.first_bad_index == pos && res.bad_bits == bad_bits,
                            "BF16 NaN/Inf detection mismatch at pos=" + std::to_string(pos));
                    require_throws_containing<std::runtime_error>(
                        [&] { validate_bf16_finite_or_throw(buf, "test.bf16"); },
                        "non-finite BF16", "validate_bf16_finite_or_throw must throw");
                    buf[pos] = saved;
                }
            }
        }
    }

    // 5. Fast SIMD FP32 scale_inv check helper across aligned and unaligned sizes.
    for (size_t n : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(31),
                     size_t(32), size_t(33), size_t(64), size_t(259)}) {
        std::vector<float> scales(n);
        for (size_t i = 0; i < n; ++i) {
            static constexpr uint32_t kPosBits[] = {
                0x00000001u, // smallest positive subnormal
                0x00800000u, // FLT_MIN
                0x3F800000u, // 1.0f
                0x7F7FFFFFu, // FLT_MAX
            };
            scales[i] = std::bit_cast<float>(kPosBits[i & 3u]);
        }
        require(check_fp32_scales(scales, true).ok, "valid positive FP32 scales flagged");
        require(check_fp32_scales(scales, false).ok, "valid finite FP32 scales flagged");
        validate_fp32_scales_or_throw(scales, "test.scale", true);

        if (n > 0) {
            const std::vector<size_t> positions = {0, n / 2, n - 1};
            for (size_t pos : positions) {
                const float saved = scales[pos];
                // Zero & negative rejected when require_positive=true, accepted when false.
                for (uint32_t nonpos : {0x00000000u, 0x80000000u, 0xBF800000u, 0x80000001u}) {
                    scales[pos] = std::bit_cast<float>(nonpos);
                    const auto r_pos = check_fp32_scales(scales, true);
                    require(!r_pos.ok && r_pos.first_bad_index == pos && r_pos.bad_bits == nonpos,
                            "non-positive FP32 scale not rejected");
                    require(check_fp32_scales(scales, false).ok,
                            "finite non-positive FP32 falsely rejected when require_positive=false");
                }
                // Inf & NaN rejected regardless of require_positive.
                for (uint32_t nonfin : {0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00001u}) {
                    scales[pos] = std::bit_cast<float>(nonfin);
                    const auto r1 = check_fp32_scales(scales, true);
                    const auto r2 = check_fp32_scales(scales, false);
                    require(!r1.ok && r1.first_bad_index == pos && r1.bad_bits == nonfin,
                            "non-finite FP32 not rejected (pos=true)");
                    require(!r2.ok && r2.first_bad_index == pos && r2.bad_bits == nonfin,
                            "non-finite FP32 not rejected (pos=false)");
                    require_throws_containing<std::runtime_error>(
                        [&] { validate_fp32_scales_or_throw(scales, "test.scale", true); },
                        "invalid FP32 scale_inv", "validate_fp32_scales_or_throw must throw");
                }
                scales[pos] = saved;
            }
        }
    }

    std::cout << "[PASS] hardened_validation_and_finite_checks\n";
}

void test_model_direct_safetensors_and_index() {
    struct TempDirGuard {
        std::filesystem::path root;
        ~TempDirGuard() {
            std::error_code ec;
            if (!root.empty()) {
                std::filesystem::remove_all(root, ec);
            }
        }
    };

    const std::filesystem::path base =
        std::filesystem::temp_directory_path() /
        ("q4_model_loader_test_" + std::to_string(::getpid()));
    std::error_code rm_ec;
    std::filesystem::remove_all(base, rm_ec);
    std::filesystem::create_directories(base);
    TempDirGuard cleanup{base};

    struct SyntheticTensor {
        std::string name;
        std::string dtype;
        std::vector<size_t> shape;
        std::vector<uint8_t> data;
    };

    struct WrittenShard {
        std::string filename;
        size_t header_bytes = 0;
        std::string header_sha256;
        struct TensorRecord {
            std::string name;
            std::string dtype;
            std::vector<size_t> shape;
            size_t abs_offset = 0;
            size_t bytes = 0;
        };
        std::vector<TensorRecord> records;
    };

    auto write_shard = [](const std::filesystem::path& dir,
                          const std::string& filename,
                          const std::vector<SyntheticTensor>& tensors) -> WrittenShard {
        std::ostringstream js;
        js << "{";
        size_t rel_cursor = 0;
        WrittenShard out{};
        out.filename = filename;
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (i > 0) js << ",";
            const auto& t = tensors[i];
            const size_t rel_start = rel_cursor;
            const size_t rel_end = rel_cursor + t.data.size();
            rel_cursor = rel_end;
            js << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
            for (size_t d = 0; d < t.shape.size(); ++d) {
                if (d > 0) js << ",";
                js << t.shape[d];
            }
            js << "],\"data_offsets\":[" << rel_start << "," << rel_end << "]}";
            out.records.push_back({t.name, t.dtype, t.shape, rel_start, t.data.size()});
        }
        js << "}";
        const std::string json_str = js.str();
        const uint64_t json_len = static_cast<uint64_t>(json_str.size());
        out.header_bytes = 8u + json_str.size();
        for (auto& rec : out.records) {
            rec.abs_offset += out.header_bytes;
        }

        std::vector<std::byte> header_buf(out.header_bytes);
        for (size_t b = 0; b < 8; ++b) {
            header_buf[b] = static_cast<std::byte>((json_len >> (8u * b)) & 0xFFu);
        }
        std::memcpy(header_buf.data() + 8, json_str.data(), json_str.size());
        out.header_sha256 = q4::sha256(header_buf);

        std::ofstream ofs(dir / filename, std::ios::binary | std::ios::trunc);
        require(ofs.good(), "failed to open synthetic shard for write: " + filename);
        ofs.write(reinterpret_cast<const char*>(header_buf.data()),
                  static_cast<std::streamsize>(header_buf.size()));
        for (const auto& t : tensors) {
            if (!t.data.empty()) {
                ofs.write(reinterpret_cast<const char*>(t.data.data()),
                          static_cast<std::streamsize>(t.data.size()));
            }
        }
        ofs.flush();
        require(ofs.good(), "failed writing synthetic shard: " + filename);
        return out;
    };

    auto make_pattern = [](size_t n, uint8_t seed) -> std::vector<uint8_t> {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = static_cast<uint8_t>((seed + i * 37u) & 0xFFu);
        }
        return v;
    };

    auto build_index_tsv = [](const std::vector<WrittenShard>& shards) -> std::string {
        std::ostringstream tsv;
        tsv << "Q4INDEX1\n";
        for (const auto& sh : shards) {
            tsv << "F\t" << sh.filename << "\t" << sh.header_bytes << "\t"
                << sh.header_sha256 << "\n";
        }
        for (const auto& sh : shards) {
            for (const auto& rec : sh.records) {
                tsv << "T\t" << sh.filename << "\t" << rec.name << "\t" << rec.dtype << "\t";
                for (size_t d = 0; d < rec.shape.size(); ++d) {
                    if (d > 0) tsv << ",";
                    tsv << rec.shape[d];
                }
                tsv << "\t" << rec.abs_offset << "\t" << rec.bytes << "\n";
            }
        }
        return tsv.str();
    };

    auto write_text = [](const std::filesystem::path& p, const std::string& content) {
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        require(ofs.good(), "failed to create file: " + p.string());
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
        require(ofs.good(), "failed to write file: " + p.string());
    };

    // 1. Multi-shard synthetic directory with unrelated files and a directory ending in .safetensors.
    const std::filesystem::path multi_dir = base / "multi_shard";
    std::filesystem::create_directories(multi_dir / "ignored_dir.safetensors");
    write_text(multi_dir / "config.json", R"({"model_type":"qwen4"})");

    const auto w0_bytes = make_pattern(12, 0x11u);
    const auto s0_bytes = make_pattern(8, 0x42u);
    const auto w1_bytes = make_pattern(16, 0x99u);

    const WrittenShard sh1 = write_shard(
        multi_dir,
        "model-00001-of-00002.safetensors",
        {
            {"layer0.weight", "BF16", {2, 3}, w0_bytes},
            {"layer0.scale", "F32", {2}, s0_bytes},
        });
    const WrittenShard sh2 = write_shard(
        multi_dir,
        "model-00002-of-00002.safetensors",
        {
            {"layer1.weight", "F8_E4M3", {4, 4}, w1_bytes},
        });

    auto verify_multi_model = [&](const q4::Model& m, const std::string& label) {
        require(m.size() == 3, label + ": expected 3 tensors");
        const auto& tv0 = m.at("layer0.weight");
        require(tv0.dtype == "BF16" && tv0.shape == std::vector<size_t>({2, 3}) &&
                    tv0.bytes == 12 && tv0.shard == 0,
                label + ": layer0.weight view mismatch");
        const auto& tv1 = m.at("layer0.scale");
        require(tv1.dtype == "F32" && tv1.shape == std::vector<size_t>({2}) &&
                    tv1.bytes == 8 && tv1.shard == 0,
                label + ": layer0.scale view mismatch");
        const auto& tv2 = m.at("layer1.weight");
        require(tv2.dtype == "F8_E4M3" && tv2.shape == std::vector<size_t>({4, 4}) &&
                    tv2.bytes == 16 && tv2.shard == 1,
                label + ": layer1.weight view mismatch");

        auto check_read = [&](std::string_view name, const std::vector<uint8_t>& expected) {
            std::vector<uint8_t> got(expected.size());
            m.read(name, 0, std::as_writable_bytes(std::span<uint8_t>(got)));
            require(got == expected, label + ": full read mismatch for " + std::string(name));

            if (expected.size() >= 6) {
                std::vector<uint8_t> slice(4);
                m.read(name, 2, std::as_writable_bytes(std::span<uint8_t>(slice)));
                require(std::equal(slice.begin(), slice.end(), expected.begin() + 2),
                        label + ": sub-slice read mismatch for " + std::string(name));
            }
        };
        check_read("layer0.weight", w0_bytes);
        check_read("layer0.scale", s0_bytes);
        check_read("layer1.weight", w1_bytes);

        require_throws<std::out_of_range>(
            [&] { (void)m.at("missing.tensor"); },
            label + ": unknown tensor should throw out_of_range");
        require_throws<std::out_of_range>(
            [&] {
                std::vector<uint8_t> over(13);
                m.read("layer0.weight", 0, std::as_writable_bytes(std::span<uint8_t>(over)));
            },
            label + ": out-of-bounds read should throw out_of_range");
    };

    // a) Direct load with empty index (default parameter).
    {
        q4::Model m_default(multi_dir);
        verify_multi_model(m_default, "direct_default_index");
    }
    // b) Direct load when index path does not exist on disk.
    {
        q4::Model m_missing_idx(multi_dir, multi_dir / "nonexistent-weights.tsv");
        verify_multi_model(m_missing_idx, "direct_nonexistent_index");
    }

    // 2. Single-shard model.safetensors direct discovery.
    {
        const std::filesystem::path single_dir = base / "single_shard";
        std::filesystem::create_directories(single_dir);
        const auto emb_bytes = make_pattern(12, 0x5Au);
        (void)write_shard(single_dir, "model.safetensors", {{"embed.weight", "BF16", {3, 2}, emb_bytes}});
        q4::Model m_single(single_dir);
        require(m_single.size() == 1, "single shard size");
        require(m_single.at("embed.weight").shard == 0, "single shard index");
        std::vector<uint8_t> got(emb_bytes.size());
        m_single.read("embed.weight", 0, std::as_writable_bytes(std::span<uint8_t>(got)));
        require(got == emb_bytes, "single shard read bytes");
    }

    // 3. Direct discovery rejects empty directory and duplicate tensor names across shards.
    {
        const std::filesystem::path empty_dir = base / "empty_dir";
        std::filesystem::create_directories(empty_dir);
        require_throws_containing<std::runtime_error>(
            [&] { q4::Model m(empty_dir); },
            "no .safetensors",
            "empty directory must throw");

        const std::filesystem::path dup_dir = base / "dup_dir";
        std::filesystem::create_directories(dup_dir);
        (void)write_shard(dup_dir, "model-00001-of-00002.safetensors",
                          {{"dup.weight", "BF16", {2}, make_pattern(4, 1)}});
        (void)write_shard(dup_dir, "model-00002-of-00002.safetensors",
                          {{"dup.weight", "BF16", {2}, make_pattern(4, 2)}});
        require_throws_containing<std::runtime_error>(
            [&] { q4::Model m(dup_dir); },
            "duplicate tensor",
            "duplicate tensor across shards must throw");
    }

    // 4. Valid synthetic Q4INDEX1 TSV index loads cleanly without any hardcoded SHA/counts.
    const std::string valid_tsv_content = build_index_tsv({sh1, sh2});
    const std::filesystem::path valid_tsv_path = base / "valid_weights.tsv";
    write_text(valid_tsv_path, valid_tsv_content);
    {
        q4::Model m_indexed(multi_dir, valid_tsv_path);
        verify_multi_model(m_indexed, "valid_q4index1");
    }

    // 5. Corrupt Q4INDEX1 TSV files are strictly rejected.
    {
        // Mismatched shard header SHA-256.
        std::string bad_sha = valid_tsv_content;
        const size_t pos = bad_sha.find(sh1.header_sha256);
        require(pos != std::string::npos, "found shard 1 sha in tsv");
        bad_sha[pos] = (bad_sha[pos] == '0') ? '1' : '0';
        const std::filesystem::path bad_sha_path = base / "bad_sha.tsv";
        write_text(bad_sha_path, bad_sha);
        require_throws_containing<std::runtime_error>(
            [&] { q4::Model m(multi_dir, bad_sha_path); },
            "SHA-256",
            "mismatched shard header SHA must throw");
    }
    {
        // Corrupt tensor dtype metadata.
        std::string bad_dtype = valid_tsv_content;
        const size_t pos = bad_dtype.find("\tBF16\t");
        require(pos != std::string::npos, "found BF16 in tsv");
        bad_dtype.replace(pos, 6, "\tF16\t");
        const std::filesystem::path bad_dtype_path = base / "bad_dtype.tsv";
        write_text(bad_dtype_path, bad_dtype);
        require_throws_containing<std::runtime_error>(
            [&] { q4::Model m(multi_dir, bad_dtype_path); },
            "mismatches safetensors header",
            "mismatched tensor dtype in index must throw");
    }
    {
        // Corrupt tensor shape metadata.
        std::string bad_shape = valid_tsv_content;
        const size_t pos = bad_shape.find("\t2,3\t");
        require(pos != std::string::npos, "found 2,3 shape in tsv");
        bad_shape.replace(pos, 5, "\t3,2\t");
        const std::filesystem::path bad_shape_path = base / "bad_shape.tsv";
        write_text(bad_shape_path, bad_shape);
        require_throws_containing<std::runtime_error>(
            [&] { q4::Model m(multi_dir, bad_shape_path); },
            "mismatches safetensors header",
            "mismatched tensor shape in index must throw");
    }
    {
        // Missing Q4INDEX1 header line.
        std::string no_magic = valid_tsv_content.substr(std::string("Q4INDEX1\n").size());
        const std::filesystem::path no_magic_path = base / "no_magic.tsv";
        write_text(no_magic_path, no_magic);
        require_throws_containing<std::runtime_error>(
            [&] { q4::Model m(multi_dir, no_magic_path); },
            "Q4INDEX1",
            "index missing Q4INDEX1 header must throw");
    }
    {
        // Existing non-regular index path (directory) must throw instead of silently ignoring.
        require_throws_containing<std::runtime_error>(
            [&] { q4::Model m(multi_dir, multi_dir); },
            "not a regular file",
            "directory passed as index must throw");
    }

    std::cout << "[PASS] model_direct_safetensors_and_index\n";
}

void test_checkpoint_validation(const std::filesystem::path& model_dir,
                                const std::filesystem::path& index_path) {
    if (model_dir.empty() || !std::filesystem::exists(model_dir / "model.safetensors.index.json")) {
        throw q4::test::TestSkip(
            model_dir.empty() ? "Q4_MODEL_DIR unset" : "model absent: " + model_dir.string());
    }

    q4::Model model(model_dir, index_path);
    const auto report = validate_checkpoint_layout(model, /*check_experts=*/true, /*check_ple_table=*/true);
    const auto budget = calculate_weight_budget();

    constexpr size_t kExpectedTextTensors = 5 + 40 * 22 + 7 + 40 * 256 * 6 + 131; // 62463
    require(report.checked_tensors == kExpectedTextTensors,
            "unexpected validated tensor count: " + std::to_string(report.checked_tensors));
    require(report.bf16_bytes == budget.dense_bf16_unaligned_bytes,
            "checkpoint BF16 byte sum mismatch vs budget calculator");
    require(report.fp8_expert_bytes == budget.fp8_expert_weights_bytes,
            "checkpoint FP8 expert byte sum mismatch vs budget calculator");
    require(report.fp32_scale_bytes == budget.fp32_expert_scales_bytes,
            "checkpoint FP32 scale_inv byte sum mismatch vs budget calculator");
    require(report.ple_table_bytes == budget.ple_table_fp8_bytes,
            "checkpoint PLE table byte sum mismatch vs budget calculator");
    require(report.other_bytes == budget.ple_metadata_bytes,
            "checkpoint PLE metadata byte sum mismatch vs budget calculator");

    // Verify q4::PleTable initializes cleanly and exposes valid scale/id logic on CPU.
    q4::PleTable ple(model);
    require(ple.scale_bits() != 0, "PLE scale bits must be nonzero");
    std::vector<int64_t> tokens = {1, 2, 3};
    std::vector<int64_t> ids(tokens.size() * kPleHeads);
    auto next = ple.ids(tokens, ids);
    require(next[0] == 2 && next[1] == 3, "PLE history update mismatch");

    // Spot-check raw read-only expert FP8 & FP32 scale_inv (no mutation, positive finite scales)
    // and dense BF16 finite helper against real checkpoint tensors.
    auto packed = std::make_unique<q4::Expert>();
    for (auto [layer, eid] : {std::pair{0, 0}, std::pair{1, 127}, std::pair{3, 17}, std::pair{39, 255}}) {
        q4::read_expert(model, layer, eid, *packed);
        for (int op = 0; op < 3; ++op) {
            validate_fp32_scales_or_throw(
                std::span<const float>(packed->scales[op], q4::Expert::groups),
                "spot_expert_scale", true);
        }
    }
    {
        const std::string norm_name = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight";
        std::vector<uint16_t> norm_bf16(kHcDim);
        model.read(norm_name, 0, std::as_writable_bytes(std::span<uint16_t>(norm_bf16)));
        validate_bf16_finite_or_throw(norm_bf16, norm_name);
    }

    std::cout << "[PASS] checkpoint_validation "
              << "(tensors=" << report.checked_tensors
              << " bf16=" << report.bf16_bytes
              << " fp8_experts=" << report.fp8_expert_bytes
              << " fp32_scales=" << report.fp32_scale_bytes
              << " ple_table=" << report.ple_table_bytes << ")\n";
}

} // namespace

int main(int argc, char** argv) {
    const auto pos_args = q4::test::collect_positional_args(argc, argv);

    std::filesystem::path model_dir;
    if (!pos_args.empty() && !pos_args[0].empty()) {
        model_dir = pos_args[0];
    } else if (const char* env_model = std::getenv("Q4_MODEL_DIR");
               env_model != nullptr && env_model[0] != '\0') {
        model_dir = env_model;
    }

    std::filesystem::path index_path;
    if (pos_args.size() >= 2 && !pos_args[1].empty()) {
        index_path = pos_args[1];
    } else if (const char* env_index = std::getenv("Q4_WEIGHTS_INDEX");
               env_index != nullptr && env_index[0] != '\0') {
        index_path = env_index;
    }

    q4::test::TestRunner runner("engine_weights_test", argc, argv);
    runner.add("arena_planner", test_arena_planner);
    runner.add("pool_layout_and_budget", test_pool_layout_and_budget);
    runner.add("specs_uniqueness", test_specs_uniqueness);
    runner.add("hardened_validation_and_finite_checks", test_hardened_validation_and_finite_checks);
    runner.add("model_direct_safetensors_and_index", test_model_direct_safetensors_and_index);
    runner.add("checkpoint_validation", [&]() {
        test_checkpoint_validation(model_dir, index_path);
    });
    return runner.run_all();
}
