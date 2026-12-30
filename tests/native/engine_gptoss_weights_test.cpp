#include "engine/models/gptoss/weights.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace q4::engine;
using namespace q4::engine::gptoss;

void require(bool ok, const std::string& msg) {
    if (!ok) {
        throw q4::test::TestFailure("TEST FAILED: " + msg);
    }
}

void require_aligned_256(size_t off, const std::string& label) {
    require((off % kArenaAlignment) == 0u,
            label + " not 256B aligned: offset=" + std::to_string(off));
}

struct Range {
    size_t start = 0;
    size_t end = 0;
    std::string label;
};

void push_range(std::vector<Range>& ranges, size_t start, size_t bytes, const std::string& label) {
    require(bytes > 0u, label + " has zero byte size");
    require(start <= std::numeric_limits<size_t>::max() - bytes, label + " range overflow");
    ranges.push_back(Range{start, start + bytes, label});
}

void check_disjoint_aligned(std::vector<Range>& ranges,
                            size_t pool_size,
                            const std::string& pool_name) {
    require(!ranges.empty(), pool_name + " has no ranges");
    require_aligned_256(pool_size, pool_name + " total size");
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
        return a.start < b.start || (a.start == b.start && a.end < b.end);
    });
    for (size_t i = 0; i < ranges.size(); ++i) {
        require_aligned_256(ranges[i].start, pool_name + ":" + ranges[i].label);
        require(ranges[i].end <= pool_size,
                pool_name + ":" + ranges[i].label + " exceeds pool (" +
                    std::to_string(ranges[i].end) + " > " + std::to_string(pool_size) + ")");
        if (i > 0u) {
            require(ranges[i].start >= ranges[i - 1].end,
                    pool_name + " overlap between " + ranges[i - 1].label + " [" +
                        std::to_string(ranges[i - 1].start) + "," +
                        std::to_string(ranges[i - 1].end) + ") and " + ranges[i].label + " [" +
                        std::to_string(ranges[i].start) + "," + std::to_string(ranges[i].end) +
                        ")");
        }
    }
}

void verify_budget_layout(const GptOssRuntimeShape& shape,
                          const GptOssWeightBudget& budget,
                          const std::string& label) {
    const size_t q_dim = shape.num_q_heads * shape.head_dim;
    const size_t kv_dim = shape.num_kv_heads * shape.head_dim;
    const size_t qkv_dim = q_dim + 2u * kv_dim;
    const size_t gate_up_rows = 2u * shape.intermediate_size;
    const size_t hidden_blocks = shape.hidden_size / GptOssConfig::kMxfp4BlockSize;
    const size_t inter_blocks = shape.intermediate_size / GptOssConfig::kMxfp4BlockSize;

    require(budget.layers.size() == shape.num_layers, label + " layer count mismatch");
    require(budget.total_vram_bytes == budget.bf16_pool_bytes + budget.mxfp4_pool_bytes,
            label + " total_vram_bytes != bf16 + mxfp4");
    require(budget.total_vram_bytes >= budget.raw_checkpoint_bytes,
            label + " total_vram_bytes < raw_checkpoint_bytes");

    std::vector<Range> bf16_ranges;
    std::vector<Range> mxfp4_ranges;

    const size_t embed_bytes = shape.vocab_size * shape.hidden_size * 2u;
    const size_t norm_bytes = shape.hidden_size * 2u;
    push_range(bf16_ranges, budget.embed_off, embed_bytes, "embed_tokens");
    push_range(bf16_ranges, budget.norm_off, norm_bytes, "final_norm");
    push_range(bf16_ranges, budget.lm_head_off, embed_bytes, "lm_head");

    const size_t q_w_bytes = q_dim * shape.hidden_size * 2u;
    const size_t kv_w_bytes = kv_dim * shape.hidden_size * 2u;
    const size_t qkv_w_bytes = qkv_dim * shape.hidden_size * 2u;
    const size_t q_b_bytes = q_dim * 2u;
    const size_t kv_b_bytes = kv_dim * 2u;
    const size_t qkv_b_bytes = qkv_dim * 2u;
    const size_t o_w_bytes = shape.hidden_size * q_dim * 2u;
    const size_t sinks_bytes = shape.num_q_heads * 2u;
    const size_t router_w_bytes = shape.num_experts * shape.hidden_size * 2u;
    const size_t router_b_bytes = shape.num_experts * 2u;
    const size_t gate_up_b_bytes = shape.num_experts * gate_up_rows * 2u;
    const size_t down_b_bytes = shape.num_experts * shape.hidden_size * 2u;

    const size_t gate_up_s_bytes = shape.num_experts * gate_up_rows * hidden_blocks;
    const size_t gate_up_blk_bytes = gate_up_s_bytes * GptOssConfig::kMxfp4BytesPerBlock;
    const size_t down_s_bytes = shape.num_experts * shape.hidden_size * inter_blocks;
    const size_t down_blk_bytes = down_s_bytes * GptOssConfig::kMxfp4BytesPerBlock;

    for (size_t i = 0; i < shape.num_layers; ++i) {
        const auto& lo = budget.layers[i];
        const std::string p = "layer" + std::to_string(i);

        // Verify contiguous fused QKV weight and bias sub-offsets.
        require(lo.q_weight == lo.qkv_weight, p + " q_weight != qkv_weight");
        require(lo.k_weight == lo.q_weight + q_w_bytes, p + " k_weight not contiguous after q");
        require(lo.v_weight == lo.k_weight + kv_w_bytes, p + " v_weight not contiguous after k");
        require(lo.v_weight + kv_w_bytes == lo.qkv_weight + qkv_w_bytes,
                p + " fused qkv_weight total span mismatch");

        require(lo.q_bias == lo.qkv_bias, p + " q_bias != qkv_bias");
        require(lo.k_bias == lo.q_bias + q_b_bytes, p + " k_bias not contiguous after q");
        require(lo.v_bias == lo.k_bias + kv_b_bytes, p + " v_bias not contiguous after k");
        require(lo.v_bias + kv_b_bytes == lo.qkv_bias + qkv_b_bytes,
                p + " fused qkv_bias total span mismatch");

        push_range(bf16_ranges, lo.input_layernorm, norm_bytes, p + ".input_layernorm");
        push_range(bf16_ranges, lo.post_attention_layernorm, norm_bytes,
                   p + ".post_attention_layernorm");
        push_range(bf16_ranges, lo.qkv_weight, qkv_w_bytes, p + ".qkv_weight");
        push_range(bf16_ranges, lo.qkv_bias, qkv_b_bytes, p + ".qkv_bias");
        push_range(bf16_ranges, lo.o_weight, o_w_bytes, p + ".o_weight");
        push_range(bf16_ranges, lo.o_bias, norm_bytes, p + ".o_bias");
        push_range(bf16_ranges, lo.attn_sinks, sinks_bytes, p + ".attn_sinks");
        push_range(bf16_ranges, lo.router_weight, router_w_bytes, p + ".router_weight");
        push_range(bf16_ranges, lo.router_bias, router_b_bytes, p + ".router_bias");
        push_range(bf16_ranges, lo.gate_up_bias, gate_up_b_bytes, p + ".gate_up_bias");
        push_range(bf16_ranges, lo.down_bias, down_b_bytes, p + ".down_bias");

        push_range(mxfp4_ranges, lo.gate_up_blocks, gate_up_blk_bytes, p + ".gate_up_blocks");
        push_range(mxfp4_ranges, lo.gate_up_scales, gate_up_s_bytes, p + ".gate_up_scales");
        push_range(mxfp4_ranges, lo.down_blocks, down_blk_bytes, p + ".down_blocks");
        push_range(mxfp4_ranges, lo.down_scales, down_s_bytes, p + ".down_scales");
    }

    check_disjoint_aligned(bf16_ranges, budget.bf16_pool_bytes, label + ".bf16_pool");
    check_disjoint_aligned(mxfp4_ranges, budget.mxfp4_pool_bytes, label + ".mxfp4_pool");
}

void write_synthetic_safetensors(const std::filesystem::path& file_path,
                                 const std::vector<GptOssTensorSpec>& specs) {
    std::ostringstream json;
    json << "{";
    size_t offset = 0u;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        const size_t nbytes = s.expected_bytes();
        if (i > 0u) json << ",";
        json << "\"" << s.name << "\":{\"dtype\":\"" << s.dtype << "\",\"shape\":[";
        for (size_t j = 0; j < s.shape.size(); ++j) {
            if (j > 0u) json << ",";
            json << s.shape[j];
        }
        json << "],\"data_offsets\":[" << offset << "," << (offset + nbytes) << "]}";
        offset += nbytes;
    }
    json << "}";

    const std::string header = json.str();
    const uint64_t header_len = static_cast<uint64_t>(header.size());
    std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
    require(out.good(), "failed to open synthetic safetensors file: " + file_path.string());
    out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::vector<char> zeros(offset, 0);
    if (!zeros.empty()) {
        out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
    out.flush();
    require(out.good(), "failed to write synthetic safetensors file: " + file_path.string());
}

void test_expected_tensors_120b() {
    const auto specs = build_gptoss_expected_tensors();
    require(specs.size() == GptOssConfig::kExpectedTensorCount,
            "expected 687 tensors for 120B, got " + std::to_string(specs.size()));

    std::set<std::string> names;
    std::unordered_map<std::string, GptOssTensorSpec> by_name;
    size_t total_bytes = 0u;
    for (const auto& s : specs) {
        require(names.insert(s.name).second, "duplicate tensor spec: " + s.name);
        require(s.dtype == "BF16" || s.dtype == "U8",
                "unexpected dtype '" + s.dtype + "' for " + s.name);
        const size_t nb = s.expected_bytes();
        require(nb > 0u, "zero-byte tensor spec: " + s.name);
        total_bytes += nb;
        by_name.emplace(s.name, s);
    }

    require(total_bytes == GptOssConfig::kExpectedRawWeightBytes,
            "120B raw bytes mismatch: got " + std::to_string(total_bytes) +
                ", expected " + std::to_string(GptOssConfig::kExpectedRawWeightBytes));

    // Spot-check top-level and layer-0 / layer-35 tensor shapes and dtypes.
    auto check_spec = [&](const std::string& name,
                          const std::string& dtype,
                          const std::vector<size_t>& shape) {
        const auto it = by_name.find(name);
        require(it != by_name.end(), "missing spec: " + name);
        require(it->second.dtype == dtype, "dtype mismatch for " + name);
        require(it->second.shape == shape, "shape mismatch for " + name);
    };

    check_spec("model.embed_tokens.weight", "BF16", {201088u, 2880u});
    check_spec("model.norm.weight", "BF16", {2880u});
    check_spec("lm_head.weight", "BF16", {201088u, 2880u});
    check_spec("model.layers.0.self_attn.q_proj.weight", "BF16", {4096u, 2880u});
    check_spec("model.layers.0.self_attn.k_proj.weight", "BF16", {512u, 2880u});
    check_spec("model.layers.0.self_attn.v_proj.weight", "BF16", {512u, 2880u});
    check_spec("model.layers.0.self_attn.sinks", "BF16", {64u});
    check_spec("model.layers.35.mlp.router.weight", "BF16", {128u, 2880u});
    check_spec("model.layers.35.mlp.experts.gate_up_proj_blocks", "U8", {128u, 5760u, 90u, 16u});
    check_spec("model.layers.35.mlp.experts.gate_up_proj_scales", "U8", {128u, 5760u, 90u});
    check_spec("model.layers.35.mlp.experts.gate_up_proj_bias", "BF16", {128u, 5760u});
    check_spec("model.layers.35.mlp.experts.down_proj_blocks", "U8", {128u, 2880u, 90u, 16u});
    check_spec("model.layers.35.mlp.experts.down_proj_scales", "U8", {128u, 2880u, 90u});
    check_spec("model.layers.35.mlp.experts.down_proj_bias", "BF16", {128u, 2880u});

    std::cout << "[PASS] expected_tensors_120b (count=" << specs.size()
              << " bytes=" << total_bytes << ")\n";
}

void test_weight_budget_120b() {
    const auto shape = GptOssRuntimeShape::gptoss_120b();
    const auto budget = plan_gptoss_weight_budget(shape);

    require(budget.raw_checkpoint_bytes == GptOssConfig::kExpectedRawWeightBytes,
            "budget raw_checkpoint_bytes mismatch");
    verify_budget_layout(shape, budget, "gptoss_120b");

    // Every individual Q/K/V slice inside fused QKV is also 256B-aligned for 120B.
    for (size_t i = 0; i < shape.num_layers; ++i) {
        const auto& lo = budget.layers[i];
        const std::string p = "120b.layer" + std::to_string(i);
        require_aligned_256(lo.q_weight, p + ".q_weight");
        require_aligned_256(lo.k_weight, p + ".k_weight");
        require_aligned_256(lo.v_weight, p + ".v_weight");
        require_aligned_256(lo.q_bias, p + ".q_bias");
        require_aligned_256(lo.k_bias, p + ".k_bias");
        require_aligned_256(lo.v_bias, p + ".v_bias");
    }

    const size_t padding_bytes = budget.total_vram_bytes - budget.raw_checkpoint_bytes;
    require(padding_bytes < (1u << 20),
            "unexpectedly large 256B alignment padding: " + std::to_string(padding_bytes));

    const double total_gib = static_cast<double>(budget.total_vram_bytes) /
                             static_cast<double>(1ULL << 30);
    require(total_gib > 60.75 && total_gib < 60.80,
            "expected ~60.77 GiB VRAM for 120B, got " + std::to_string(total_gib));

    std::cout << "[PASS] weight_budget_120b (bf16_pool=" << budget.bf16_pool_bytes
              << " mxfp4_pool=" << budget.mxfp4_pool_bytes
              << " total_gib=" << total_gib << " pad=" << padding_bytes << ")\n";
}

void test_gptoss_20b_shape_sanity() {
    const auto shape = GptOssRuntimeShape::gptoss_20b();
    const auto specs = build_gptoss_expected_tensors(shape);
    const auto budget = plan_gptoss_weight_budget(shape);

    require(specs.size() == 3u + 24u * 19u,
            "expected 459 tensors for 20B, got " + std::to_string(specs.size()));

    size_t sum_bytes = 0u;
    std::set<std::string> names;
    for (const auto& s : specs) {
        require(names.insert(s.name).second, "duplicate 20B spec: " + s.name);
        sum_bytes += s.expected_bytes();
    }
    require(sum_bytes == budget.raw_checkpoint_bytes,
            "20B spec byte sum != budget.raw_checkpoint_bytes");

    verify_budget_layout(shape, budget, "gptoss_20b");

    const double total_gib = static_cast<double>(budget.total_vram_bytes) /
                             static_cast<double>(1ULL << 30);
    require(total_gib > 12.0 && total_gib < 14.0,
            "expected ~12.8 GiB VRAM for 20B, got " + std::to_string(total_gib));

    std::cout << "[PASS] gptoss_20b_shape_sanity (count=" << specs.size()
              << " total_gib=" << total_gib << ")\n";
}

void test_invalid_shape_guards() {
    auto expect_invalid = [](const GptOssRuntimeShape& bad, const std::string& label) {
        bool threw_specs = false;
        try {
            (void)build_gptoss_expected_tensors(bad);
        } catch (const std::invalid_argument&) {
            threw_specs = true;
        }
        require(threw_specs, label + ": build_gptoss_expected_tensors did not throw");

        bool threw_budget = false;
        try {
            (void)plan_gptoss_weight_budget(bad);
        } catch (const std::invalid_argument&) {
            threw_budget = true;
        }
        require(threw_budget, label + ": plan_gptoss_weight_budget did not throw");
    };

    {
        auto s = GptOssRuntimeShape::gptoss_20b();
        s.num_layers = 0u;
        expect_invalid(s, "zero layers");
    }
    {
        auto s = GptOssRuntimeShape::gptoss_20b();
        s.hidden_size = 2881u; // not a multiple of 32
        expect_invalid(s, "misaligned hidden_size");
    }
    {
        auto s = GptOssRuntimeShape::gptoss_20b();
        s.intermediate_size = 60u; // not a multiple of 32
        expect_invalid(s, "misaligned intermediate_size");
    }

    std::cout << "[PASS] invalid_shape_guards\n";
}

void test_synthetic_checkpoint_validation() {
    GptOssRuntimeShape tiny{};
    tiny.num_layers = 1u;
    tiny.num_experts = 2u;
    tiny.hidden_size = 32u;
    tiny.intermediate_size = 32u;
    tiny.vocab_size = 64u;
    tiny.num_q_heads = 2u;
    tiny.num_kv_heads = 1u;
    tiny.head_dim = 16u;

    const auto specs = build_gptoss_expected_tensors(tiny);
    const auto budget = plan_gptoss_weight_budget(tiny);
    require(specs.size() == 22u, "tiny shape should have 22 tensors");

    // 1. Valid synthetic checkpoint passes cleanly.
    {
        q4::test::ScopedTempDir dir("q4-gptoss-valid");
        write_synthetic_safetensors(dir.path / "model.safetensors", specs);
        const auto report = validate_gptoss_checkpoint_dir(dir.path, tiny);
        require(report.tensor_count == specs.size(), "valid tiny tensor_count");
        require(report.total_bytes == budget.raw_checkpoint_bytes, "valid tiny total_bytes");
        require(report.shard_count == 1u, "valid tiny shard_count");
        require(report.scan_ms >= 0.0, "valid tiny scan_ms");
    }

    // 2. Missing tensor is rejected.
    {
        q4::test::ScopedTempDir dir("q4-gptoss-missing");
        auto missing = specs;
        missing.pop_back();
        write_synthetic_safetensors(dir.path / "model.safetensors", missing);
        bool threw = false;
        try {
            (void)validate_gptoss_checkpoint_dir(dir.path, tiny);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "missing tensor must throw");
    }

    // 3. Unexpected extra tensor is rejected.
    {
        q4::test::ScopedTempDir dir("q4-gptoss-extra");
        auto extra = specs;
        extra.push_back({"model.unexpected.weight", "BF16", {32u}});
        write_synthetic_safetensors(dir.path / "model.safetensors", extra);
        bool threw = false;
        try {
            (void)validate_gptoss_checkpoint_dir(dir.path, tiny);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "unexpected tensor must throw");
    }

    // 4. Dtype mismatch is rejected.
    {
        q4::test::ScopedTempDir dir("q4-gptoss-dtype");
        auto bad_dtype = specs;
        bad_dtype[1].dtype = "F32";
        write_synthetic_safetensors(dir.path / "model.safetensors", bad_dtype);
        bool threw = false;
        try {
            (void)validate_gptoss_checkpoint_dir(dir.path, tiny);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "dtype mismatch must throw");
    }

    // 5. Shape mismatch is rejected.
    {
        q4::test::ScopedTempDir dir("q4-gptoss-shape");
        auto bad_shape = specs;
        bad_shape[1].shape.assign(1u, 64u);
        write_synthetic_safetensors(dir.path / "model.safetensors", bad_shape);
        bool threw = false;
        try {
            (void)validate_gptoss_checkpoint_dir(dir.path, tiny);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "shape mismatch must throw");
    }

    std::cout << "[PASS] synthetic_checkpoint_validation\n";
}

void test_live_checkpoint_120b(const std::filesystem::path& model_dir) {
    if (model_dir.empty() ||
        (!std::filesystem::exists(model_dir / "model.safetensors.index.json") &&
         !std::filesystem::exists(model_dir / "model.safetensors"))) {
        throw q4::test::TestSkip(
            model_dir.empty() ? "gpt-oss-120b model directory not found"
                              : model_dir.string() + " checkpoint absent");
    }

    const auto report = validate_gptoss_checkpoint_dir(model_dir, GptOssRuntimeShape::gptoss_120b());
    require(report.tensor_count == GptOssConfig::kExpectedTensorCount,
            "live 120B tensor_count mismatch: got " + std::to_string(report.tensor_count));
    require(report.total_bytes == GptOssConfig::kExpectedRawWeightBytes,
            "live 120B total_bytes mismatch: got " + std::to_string(report.total_bytes));
    require(report.shard_count > 0u, "live 120B shard_count must be > 0");
    require(report.scan_ms >= 0.0, "live 120B scan_ms must be >= 0");

    std::cout << "[PASS] live_checkpoint_120b (tensors=" << report.tensor_count
              << " bytes=" << report.total_bytes
              << " shards=" << report.shard_count
              << " scan_ms=" << report.scan_ms << ")\n";
}

} // namespace

int main(int argc, char** argv) {
    const auto pos_args = q4::test::collect_positional_args(argc, argv);

    std::filesystem::path model_dir;
    if (!pos_args.empty() && !pos_args[0].empty()) {
        model_dir = pos_args[0];
    } else if (const char* env_dir = std::getenv("Q4_GPTOSS_MODEL_DIR");
               env_dir != nullptr && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (std::filesystem::exists("/var/models/gpt-oss-120b/model.safetensors.index.json")) {
        model_dir = "/var/models/gpt-oss-120b";
    }

    q4::test::TestRunner runner("engine_gptoss_weights_test", argc, argv);
    runner.add("expected_tensors_120b", test_expected_tensors_120b);
    runner.add("weight_budget_120b", test_weight_budget_120b);
    runner.add("gptoss_20b_shape_sanity", test_gptoss_20b_shape_sanity);
    runner.add("invalid_shape_guards", test_invalid_shape_guards);
    runner.add("synthetic_checkpoint_validation", test_synthetic_checkpoint_validation);
    runner.add("live_checkpoint_120b", [&]() {
        test_live_checkpoint_120b(model_dir);
    });
    return runner.run_all();
}
