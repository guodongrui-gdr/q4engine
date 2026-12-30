#include "engine/models/gptoss/weights.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace q4::engine::gptoss {

namespace {

constexpr size_t kBf16Bytes = sizeof(uint16_t);

constexpr size_t gptoss_dtype_itemsize(std::string_view dtype) noexcept {
    if (dtype == "BF16" || dtype == "F16") return 2u;
    if (dtype == "U8" || dtype == "I8" || dtype == "F8_E4M3") return 1u;
    if (dtype == "F32" || dtype == "I32") return 4u;
    if (dtype == "I64") return 8u;
    return 0u;
}

size_t checked_mul(size_t a, size_t b, const char* context) {
    if (a > 0u && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error(std::string("gpt-oss size overflow in ") + context);
    }
    return a * b;
}

size_t checked_add(size_t a, size_t b, const char* context) {
    if (b > std::numeric_limits<size_t>::max() - a) {
        throw std::overflow_error(std::string("gpt-oss offset overflow in ") + context);
    }
    return a + b;
}

struct DerivedShape {
    size_t q_dim = 0;
    size_t kv_dim = 0;
    size_t gate_up_rows = 0;
    size_t hidden_blocks = 0;
    size_t inter_blocks = 0;
};

DerivedShape validate_and_derive_shape(const GptOssRuntimeShape& shape) {
    if (shape.num_layers == 0u ||
        shape.num_experts == 0u ||
        shape.hidden_size == 0u ||
        shape.intermediate_size == 0u ||
        shape.vocab_size == 0u ||
        shape.num_q_heads == 0u ||
        shape.num_kv_heads == 0u ||
        shape.head_dim == 0u) {
        throw std::invalid_argument("gpt-oss runtime shape dimensions must all be non-zero");
    }
    if ((shape.hidden_size % GptOssConfig::kMxfp4BlockSize) != 0u) {
        throw std::invalid_argument("gpt-oss hidden_size must be a multiple of 32 for MXFP4 blocks");
    }
    if ((shape.intermediate_size % GptOssConfig::kMxfp4BlockSize) != 0u) {
        throw std::invalid_argument(
            "gpt-oss intermediate_size must be a multiple of 32 for MXFP4 blocks");
    }

    DerivedShape d{};
    d.q_dim = checked_mul(shape.num_q_heads, shape.head_dim, "q_dim");
    d.kv_dim = checked_mul(shape.num_kv_heads, shape.head_dim, "kv_dim");
    d.gate_up_rows = checked_mul(2u, shape.intermediate_size, "gate_up_rows");
    d.hidden_blocks = shape.hidden_size / GptOssConfig::kMxfp4BlockSize;
    d.inter_blocks = shape.intermediate_size / GptOssConfig::kMxfp4BlockSize;
    return d;
}

std::string layer_prefix(size_t layer_idx) {
    return "model.layers." + std::to_string(layer_idx) + ".";
}

std::string format_shape(const std::vector<size_t>& shape) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0u) oss << ", ";
        oss << shape[i];
    }
    oss << "]";
    return oss.str();
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

void push_h2d_tensor(std::vector<H2DTransferItem>& items,
                     const SafetensorsDirectory& dir,
                     std::string_view name,
                     std::string_view expected_dtype,
                     std::byte* dst_device,
                     size_t expected_bytes) {
    const SafetensorsTensorEntry* entry = dir.find(name);
    if (entry == nullptr) {
        throw std::runtime_error("gpt-oss checkpoint missing required tensor: " +
                                 std::string(name));
    }
    if (entry->dtype != expected_dtype) {
        throw std::runtime_error("gpt-oss tensor dtype mismatch for '" + std::string(name) +
                                 "': expected " + std::string(expected_dtype) +
                                 ", got " + entry->dtype);
    }
    if (entry->nbytes != expected_bytes) {
        throw std::runtime_error("gpt-oss tensor byte size mismatch for '" + std::string(name) +
                                 "': expected " + std::to_string(expected_bytes) +
                                 ", got " + std::to_string(entry->nbytes));
    }
    items.push_back(H2DTransferItem{
        entry->shard_index,
        entry->file_offset,
        entry->nbytes,
        dst_device,
    });
}

FastH2DOptions make_fast_h2d_options(const GptOssLoadOptions& opts) noexcept {
    FastH2DOptions fast_opts{};
    fast_opts.num_threads = std::max<size_t>(1u, opts.num_threads);
    fast_opts.num_streams = std::max<size_t>(1u, opts.num_streams);
    fast_opts.chunk_bytes = opts.io_chunk_bytes;
    fast_opts.enable_readahead = opts.enable_readahead;
    fast_opts.nontemporal_copy = opts.nontemporal_copy;
    fast_opts.prefer_pread = opts.use_pread;
    return fast_opts;
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace

// ============================================================================
// Pure-CPU tensor specifications, validation, and pool planning
// ============================================================================

size_t GptOssTensorSpec::expected_bytes() const noexcept {
    const size_t elem_size = gptoss_dtype_itemsize(dtype);
    if (elem_size == 0u || shape.empty()) {
        return 0u;
    }
    size_t elems = 1u;
    for (size_t dim : shape) {
        if (dim == 0u) {
            return 0u;
        }
        if (elems > std::numeric_limits<size_t>::max() / dim) {
            return 0u;
        }
        elems *= dim;
    }
    if (elems > std::numeric_limits<size_t>::max() / elem_size) {
        return 0u;
    }
    return elems * elem_size;
}

std::vector<GptOssTensorSpec> build_gptoss_expected_tensors(const GptOssRuntimeShape& shape) {
    const DerivedShape d = validate_and_derive_shape(shape);

    std::vector<GptOssTensorSpec> specs;
    specs.reserve(3u + shape.num_layers * 19u);

    // Top-level non-layer tensors (3).
    specs.push_back({"model.embed_tokens.weight", "BF16", {shape.vocab_size, shape.hidden_size}});
    specs.push_back({"model.norm.weight", "BF16", {shape.hidden_size}});
    specs.push_back({"lm_head.weight", "BF16", {shape.vocab_size, shape.hidden_size}});

    // Per-layer tensors (19 per layer).
    for (size_t i = 0; i < shape.num_layers; ++i) {
        const std::string p = layer_prefix(i);
        specs.push_back({p + "input_layernorm.weight", "BF16", {shape.hidden_size}});
        specs.push_back({p + "post_attention_layernorm.weight", "BF16", {shape.hidden_size}});

        specs.push_back({p + "self_attn.q_proj.weight", "BF16", {d.q_dim, shape.hidden_size}});
        specs.push_back({p + "self_attn.q_proj.bias", "BF16", {d.q_dim}});
        specs.push_back({p + "self_attn.k_proj.weight", "BF16", {d.kv_dim, shape.hidden_size}});
        specs.push_back({p + "self_attn.k_proj.bias", "BF16", {d.kv_dim}});
        specs.push_back({p + "self_attn.v_proj.weight", "BF16", {d.kv_dim, shape.hidden_size}});
        specs.push_back({p + "self_attn.v_proj.bias", "BF16", {d.kv_dim}});
        specs.push_back({p + "self_attn.o_proj.weight", "BF16", {shape.hidden_size, d.q_dim}});
        specs.push_back({p + "self_attn.o_proj.bias", "BF16", {shape.hidden_size}});
        specs.push_back({p + "self_attn.sinks", "BF16", {shape.num_q_heads}});

        specs.push_back({p + "mlp.router.weight", "BF16", {shape.num_experts, shape.hidden_size}});
        specs.push_back({p + "mlp.router.bias", "BF16", {shape.num_experts}});

        specs.push_back({p + "mlp.experts.gate_up_proj_blocks",
                         "U8",
                         {shape.num_experts, d.gate_up_rows, d.hidden_blocks,
                          GptOssConfig::kMxfp4BytesPerBlock}});
        specs.push_back({p + "mlp.experts.gate_up_proj_scales",
                         "U8",
                         {shape.num_experts, d.gate_up_rows, d.hidden_blocks}});
        specs.push_back({p + "mlp.experts.gate_up_proj_bias",
                         "BF16",
                         {shape.num_experts, d.gate_up_rows}});
        specs.push_back({p + "mlp.experts.down_proj_blocks",
                         "U8",
                         {shape.num_experts, shape.hidden_size, d.inter_blocks,
                          GptOssConfig::kMxfp4BytesPerBlock}});
        specs.push_back({p + "mlp.experts.down_proj_scales",
                         "U8",
                         {shape.num_experts, shape.hidden_size, d.inter_blocks}});
        specs.push_back({p + "mlp.experts.down_proj_bias",
                         "BF16",
                         {shape.num_experts, shape.hidden_size}});
    }

    return specs;
}

GptOssValidationReport validate_gptoss_checkpoint(const SafetensorsDirectory& dir,
                                                  const GptOssRuntimeShape& shape) {
    const std::vector<GptOssTensorSpec> specs = build_gptoss_expected_tensors(shape);

    std::unordered_set<std::string_view> expected_names;
    expected_names.reserve(specs.size());

    GptOssValidationReport report{};
    report.shard_count = dir.shard_count();
    report.scan_ms = dir.scan_ms();

    for (const auto& spec : specs) {
        expected_names.insert(spec.name);
        const SafetensorsTensorEntry* entry = dir.find(spec.name);
        if (entry == nullptr) {
            throw std::runtime_error("gpt-oss checkpoint missing required tensor: " + spec.name);
        }
        if (entry->dtype != spec.dtype) {
            throw std::runtime_error("gpt-oss checkpoint dtype mismatch for '" + spec.name +
                                     "': expected " + spec.dtype + ", got " + entry->dtype);
        }
        if (entry->shape != spec.shape) {
            throw std::runtime_error("gpt-oss checkpoint shape mismatch for '" + spec.name +
                                     "': expected " + format_shape(spec.shape) +
                                     ", got " + format_shape(entry->shape));
        }
        const size_t expected_nbytes = spec.expected_bytes();
        if (expected_nbytes == 0u || entry->nbytes != expected_nbytes) {
            throw std::runtime_error("gpt-oss checkpoint byte size mismatch for '" + spec.name +
                                     "': expected " + std::to_string(expected_nbytes) +
                                     ", got " + std::to_string(entry->nbytes));
        }
        ++report.tensor_count;
        report.total_bytes = checked_add(report.total_bytes, entry->nbytes, "validation total_bytes");
    }

    // Reject any unexpected extra tensors in the checkpoint.
    if (dir.tensor_count() != specs.size()) {
        for (const auto& kv : dir.tensors()) {
            if (expected_names.find(kv.first) == expected_names.end()) {
                throw std::runtime_error("gpt-oss checkpoint contains unexpected tensor: " +
                                         kv.first);
            }
        }
        throw std::runtime_error("gpt-oss checkpoint tensor count mismatch: expected " +
                                 std::to_string(specs.size()) + ", got " +
                                 std::to_string(dir.tensor_count()));
    }

    return report;
}

GptOssValidationReport validate_gptoss_checkpoint_dir(const std::filesystem::path& model_dir,
                                                      const GptOssRuntimeShape& shape) {
    const SafetensorsDirectory dir = SafetensorsDirectory::open(model_dir);
    return validate_gptoss_checkpoint(dir, shape);
}

GptOssWeightBudget plan_gptoss_weight_budget(const GptOssRuntimeShape& shape) {
    const DerivedShape d = validate_and_derive_shape(shape);

    GptOssWeightBudget budget{};
    budget.layers.resize(shape.num_layers);

    size_t bf16_off = 0u;
    size_t mxfp4_off = 0u;
    size_t raw_bytes = 0u;

    auto alloc_bf16 = [&](size_t elems) -> size_t {
        const size_t nbytes = checked_mul(elems, kBf16Bytes, "bf16 slice");
        raw_bytes = checked_add(raw_bytes, nbytes, "raw_checkpoint_bytes");
        bf16_off = round_up(bf16_off, kArenaAlignment);
        const size_t start = bf16_off;
        bf16_off = checked_add(bf16_off, nbytes, "bf16_pool");
        return start;
    };

    auto alloc_mxfp4 = [&](size_t nbytes) -> size_t {
        raw_bytes = checked_add(raw_bytes, nbytes, "raw_checkpoint_bytes");
        mxfp4_off = round_up(mxfp4_off, kArenaAlignment);
        const size_t start = mxfp4_off;
        mxfp4_off = checked_add(mxfp4_off, nbytes, "mxfp4_pool");
        return start;
    };

    // Top-level BF16 tensors.
    const size_t embed_elems = checked_mul(shape.vocab_size, shape.hidden_size, "embed_tokens");
    budget.embed_off = alloc_bf16(embed_elems);
    budget.norm_off = alloc_bf16(shape.hidden_size);
    budget.lm_head_off = alloc_bf16(embed_elems);

    // Precompute per-layer element and byte counts.
    const size_t q_weight_elems = checked_mul(d.q_dim, shape.hidden_size, "q_proj.weight");
    const size_t kv_weight_elems = checked_mul(d.kv_dim, shape.hidden_size, "kv_proj.weight");
    const size_t qkv_weight_elems = checked_add(
        q_weight_elems, checked_mul(2u, kv_weight_elems, "2*kv_weight"), "qkv_weight");
    const size_t q_weight_bytes = checked_mul(q_weight_elems, kBf16Bytes, "q_weight_bytes");
    const size_t kv_weight_bytes = checked_mul(kv_weight_elems, kBf16Bytes, "kv_weight_bytes");

    const size_t qkv_bias_elems =
        checked_add(d.q_dim, checked_mul(2u, d.kv_dim, "2*kv_dim"), "qkv_bias");
    const size_t q_bias_bytes = checked_mul(d.q_dim, kBf16Bytes, "q_bias_bytes");
    const size_t kv_bias_bytes = checked_mul(d.kv_dim, kBf16Bytes, "kv_bias_bytes");

    const size_t o_weight_elems = checked_mul(shape.hidden_size, d.q_dim, "o_proj.weight");
    const size_t router_weight_elems =
        checked_mul(shape.num_experts, shape.hidden_size, "router.weight");
    const size_t gate_up_bias_elems =
        checked_mul(shape.num_experts, d.gate_up_rows, "gate_up_proj_bias");
    const size_t down_bias_elems =
        checked_mul(shape.num_experts, shape.hidden_size, "down_proj_bias");

    const size_t gate_up_scales_bytes = checked_mul(
        checked_mul(shape.num_experts, d.gate_up_rows, "gate_up_scales rows"),
        d.hidden_blocks,
        "gate_up_scales bytes");
    const size_t gate_up_blocks_bytes = checked_mul(
        gate_up_scales_bytes, GptOssConfig::kMxfp4BytesPerBlock, "gate_up_blocks bytes");

    const size_t down_scales_bytes = checked_mul(
        checked_mul(shape.num_experts, shape.hidden_size, "down_scales rows"),
        d.inter_blocks,
        "down_scales bytes");
    const size_t down_blocks_bytes = checked_mul(
        down_scales_bytes, GptOssConfig::kMxfp4BytesPerBlock, "down_blocks bytes");

    for (size_t i = 0; i < shape.num_layers; ++i) {
        auto& lo = budget.layers[i];
        lo.input_layernorm = alloc_bf16(shape.hidden_size);
        lo.post_attention_layernorm = alloc_bf16(shape.hidden_size);

        // Contiguous fused QKV weights: [Q (q_dim), K (kv_dim), V (kv_dim)] x [hidden_size].
        lo.qkv_weight = alloc_bf16(qkv_weight_elems);
        lo.q_weight = lo.qkv_weight;
        lo.k_weight = checked_add(lo.q_weight, q_weight_bytes, "k_weight offset");
        lo.v_weight = checked_add(lo.k_weight, kv_weight_bytes, "v_weight offset");

        // Contiguous fused QKV biases: [Qb (q_dim), Kb (kv_dim), Vb (kv_dim)].
        lo.qkv_bias = alloc_bf16(qkv_bias_elems);
        lo.q_bias = lo.qkv_bias;
        lo.k_bias = checked_add(lo.q_bias, q_bias_bytes, "k_bias offset");
        lo.v_bias = checked_add(lo.k_bias, kv_bias_bytes, "v_bias offset");

        lo.o_weight = alloc_bf16(o_weight_elems);
        lo.o_bias = alloc_bf16(shape.hidden_size);
        lo.attn_sinks = alloc_bf16(shape.num_q_heads);

        lo.router_weight = alloc_bf16(router_weight_elems);
        lo.router_bias = alloc_bf16(shape.num_experts);

        lo.gate_up_bias = alloc_bf16(gate_up_bias_elems);
        lo.down_bias = alloc_bf16(down_bias_elems);

        // MXFP4 routed expert blocks and UE8M0 scales.
        lo.gate_up_blocks = alloc_mxfp4(gate_up_blocks_bytes);
        lo.gate_up_scales = alloc_mxfp4(gate_up_scales_bytes);
        lo.down_blocks = alloc_mxfp4(down_blocks_bytes);
        lo.down_scales = alloc_mxfp4(down_scales_bytes);
    }

    budget.bf16_pool_bytes = round_up(bf16_off, kArenaAlignment);
    budget.mxfp4_pool_bytes = round_up(mxfp4_off, kArenaAlignment);
    budget.total_vram_bytes =
        checked_add(budget.bf16_pool_bytes, budget.mxfp4_pool_bytes, "total_vram_bytes");
    budget.raw_checkpoint_bytes = raw_bytes;
    return budget;
}

// ============================================================================
// GPU weight container and parallel loader
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

GptOssWeights::GptOssWeights(GptOssWeights&& other) noexcept
    : embed_tokens(std::exchange(other.embed_tokens, nullptr)),
      final_norm(std::exchange(other.final_norm, nullptr)),
      lm_head(std::exchange(other.lm_head, nullptr)),
      layers(std::move(other.layers)),
      shape(other.shape),
      stats(other.stats),
      budget(std::move(other.budget)),
      bf16_pool_(std::move(other.bf16_pool_)),
      mxfp4_pool_(std::move(other.mxfp4_pool_)) {
    other.layers.clear();
}

GptOssWeights& GptOssWeights::operator=(GptOssWeights&& other) noexcept {
    if (this != &other) {
        embed_tokens = std::exchange(other.embed_tokens, nullptr);
        final_norm = std::exchange(other.final_norm, nullptr);
        lm_head = std::exchange(other.lm_head, nullptr);
        layers = std::move(other.layers);
        other.layers.clear();
        shape = other.shape;
        stats = other.stats;
        budget = std::move(other.budget);
        bf16_pool_ = std::move(other.bf16_pool_);
        mxfp4_pool_ = std::move(other.mxfp4_pool_);
    }
    return *this;
}

GptOssWeights load_gptoss_weights(const SafetensorsDirectory& dir,
                                  const GptOssLoadOptions& opts) {
    const DerivedShape d = validate_and_derive_shape(opts.shape);

    if (opts.validate_all) {
        (void)validate_gptoss_checkpoint(dir, opts.shape);
    }

    GptOssWeights weights{};
    weights.shape = opts.shape;
    weights.budget = plan_gptoss_weight_budget(opts.shape);

    // Allocate two contiguous 256-byte-aligned GPU pools (2 cudaMalloc calls total).
    weights.bf16_pool_.allocate(weights.budget.bf16_pool_bytes);
    weights.mxfp4_pool_.allocate(weights.budget.mxfp4_pool_bytes);

    std::byte* bf16_ptr = weights.bf16_pool_.data();
    std::byte* mxfp4_ptr = weights.mxfp4_pool_.data();

    // Precompute expected tensor byte sizes for H2D transfer validation.
    const size_t embed_bytes =
        checked_mul(checked_mul(opts.shape.vocab_size, opts.shape.hidden_size, "embed"), kBf16Bytes,
                    "embed_bytes");
    const size_t hidden_bf16_bytes = checked_mul(opts.shape.hidden_size, kBf16Bytes, "hidden_bf16");
    const size_t q_weight_bytes =
        checked_mul(checked_mul(d.q_dim, opts.shape.hidden_size, "q_w"), kBf16Bytes, "q_w_bytes");
    const size_t kv_weight_bytes =
        checked_mul(checked_mul(d.kv_dim, opts.shape.hidden_size, "kv_w"), kBf16Bytes, "kv_w_bytes");
    const size_t q_bias_bytes = checked_mul(d.q_dim, kBf16Bytes, "q_bias");
    const size_t kv_bias_bytes = checked_mul(d.kv_dim, kBf16Bytes, "kv_bias");
    const size_t o_weight_bytes =
        checked_mul(checked_mul(opts.shape.hidden_size, d.q_dim, "o_w"), kBf16Bytes, "o_w_bytes");
    const size_t sinks_bytes = checked_mul(opts.shape.num_q_heads, kBf16Bytes, "sinks");
    const size_t router_weight_bytes = checked_mul(
        checked_mul(opts.shape.num_experts, opts.shape.hidden_size, "router_w"), kBf16Bytes,
        "router_w_bytes");
    const size_t router_bias_bytes = checked_mul(opts.shape.num_experts, kBf16Bytes, "router_b");
    const size_t gate_up_bias_bytes = checked_mul(
        checked_mul(opts.shape.num_experts, d.gate_up_rows, "gate_up_b"), kBf16Bytes,
        "gate_up_b_bytes");
    const size_t down_bias_bytes = checked_mul(
        checked_mul(opts.shape.num_experts, opts.shape.hidden_size, "down_b"), kBf16Bytes,
        "down_b_bytes");

    const size_t gate_up_scales_bytes = checked_mul(
        checked_mul(opts.shape.num_experts, d.gate_up_rows, "gate_up_s"), d.hidden_blocks,
        "gate_up_s_bytes");
    const size_t gate_up_blocks_bytes = checked_mul(
        gate_up_scales_bytes, GptOssConfig::kMxfp4BytesPerBlock, "gate_up_blocks_bytes");
    const size_t down_scales_bytes = checked_mul(
        checked_mul(opts.shape.num_experts, opts.shape.hidden_size, "down_s"), d.inter_blocks,
        "down_s_bytes");
    const size_t down_blocks_bytes = checked_mul(
        down_scales_bytes, GptOssConfig::kMxfp4BytesPerBlock, "down_blocks_bytes");

    std::vector<H2DTransferItem> h2d_items;
    h2d_items.reserve(3u + opts.shape.num_layers * 19u);

    // Non-layer weights.
    push_h2d_tensor(h2d_items, dir, "model.embed_tokens.weight", "BF16",
                    bf16_ptr + weights.budget.embed_off, embed_bytes);
    push_h2d_tensor(h2d_items, dir, "model.norm.weight", "BF16",
                    bf16_ptr + weights.budget.norm_off, hidden_bf16_bytes);
    push_h2d_tensor(h2d_items, dir, "lm_head.weight", "BF16",
                    bf16_ptr + weights.budget.lm_head_off, embed_bytes);

    // Per-layer weights: stream q_proj, k_proj, v_proj directly into contiguous
    // slices of qkv_weight and qkv_bias.
    for (size_t i = 0; i < opts.shape.num_layers; ++i) {
        const std::string p = layer_prefix(i);
        const auto& lo = weights.budget.layers[i];

        push_h2d_tensor(h2d_items, dir, p + "input_layernorm.weight", "BF16",
                        bf16_ptr + lo.input_layernorm, hidden_bf16_bytes);
        push_h2d_tensor(h2d_items, dir, p + "post_attention_layernorm.weight", "BF16",
                        bf16_ptr + lo.post_attention_layernorm, hidden_bf16_bytes);

        push_h2d_tensor(h2d_items, dir, p + "self_attn.q_proj.weight", "BF16",
                        bf16_ptr + lo.q_weight, q_weight_bytes);
        push_h2d_tensor(h2d_items, dir, p + "self_attn.k_proj.weight", "BF16",
                        bf16_ptr + lo.k_weight, kv_weight_bytes);
        push_h2d_tensor(h2d_items, dir, p + "self_attn.v_proj.weight", "BF16",
                        bf16_ptr + lo.v_weight, kv_weight_bytes);

        push_h2d_tensor(h2d_items, dir, p + "self_attn.q_proj.bias", "BF16",
                        bf16_ptr + lo.q_bias, q_bias_bytes);
        push_h2d_tensor(h2d_items, dir, p + "self_attn.k_proj.bias", "BF16",
                        bf16_ptr + lo.k_bias, kv_bias_bytes);
        push_h2d_tensor(h2d_items, dir, p + "self_attn.v_proj.bias", "BF16",
                        bf16_ptr + lo.v_bias, kv_bias_bytes);

        push_h2d_tensor(h2d_items, dir, p + "self_attn.o_proj.weight", "BF16",
                        bf16_ptr + lo.o_weight, o_weight_bytes);
        push_h2d_tensor(h2d_items, dir, p + "self_attn.o_proj.bias", "BF16",
                        bf16_ptr + lo.o_bias, hidden_bf16_bytes);
        push_h2d_tensor(h2d_items, dir, p + "self_attn.sinks", "BF16",
                        bf16_ptr + lo.attn_sinks, sinks_bytes);

        push_h2d_tensor(h2d_items, dir, p + "mlp.router.weight", "BF16",
                        bf16_ptr + lo.router_weight, router_weight_bytes);
        push_h2d_tensor(h2d_items, dir, p + "mlp.router.bias", "BF16",
                        bf16_ptr + lo.router_bias, router_bias_bytes);

        push_h2d_tensor(h2d_items, dir, p + "mlp.experts.gate_up_proj_blocks", "U8",
                        mxfp4_ptr + lo.gate_up_blocks, gate_up_blocks_bytes);
        push_h2d_tensor(h2d_items, dir, p + "mlp.experts.gate_up_proj_scales", "U8",
                        mxfp4_ptr + lo.gate_up_scales, gate_up_scales_bytes);
        push_h2d_tensor(h2d_items, dir, p + "mlp.experts.gate_up_proj_bias", "BF16",
                        bf16_ptr + lo.gate_up_bias, gate_up_bias_bytes);

        push_h2d_tensor(h2d_items, dir, p + "mlp.experts.down_proj_blocks", "U8",
                        mxfp4_ptr + lo.down_blocks, down_blocks_bytes);
        push_h2d_tensor(h2d_items, dir, p + "mlp.experts.down_proj_scales", "U8",
                        mxfp4_ptr + lo.down_scales, down_scales_bytes);
        push_h2d_tensor(h2d_items, dir, p + "mlp.experts.down_proj_bias", "BF16",
                        bf16_ptr + lo.down_bias, down_bias_bytes);
    }

    // Stream all shards into GPU memory with parallel readers and pinned staging rings.
    StartupTimer h2d_timer;
    FastH2DStats h2d_stats{};
    {
        MmapShardPool shards(dir.shard_paths(), opts.enable_readahead, /*use_mmap=*/!opts.use_pread);
        h2d_stats = stream_shards_to_device(shards, h2d_items, make_fast_h2d_options(opts));
    }
    const double h2d_ms = h2d_timer.elapsed_ms();

    if (h2d_stats.total_bytes != weights.budget.raw_checkpoint_bytes) {
        throw std::runtime_error("gpt-oss H2D byte total mismatch: transferred " +
                                 std::to_string(h2d_stats.total_bytes) + ", expected " +
                                 std::to_string(weights.budget.raw_checkpoint_bytes));
    }

    // Bind typed device pointers into the two resident pools.
    weights.embed_tokens =
        reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + weights.budget.embed_off);
    weights.final_norm =
        reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + weights.budget.norm_off);
    weights.lm_head =
        reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + weights.budget.lm_head_off);

    weights.layers.resize(opts.shape.num_layers);
    for (size_t i = 0; i < opts.shape.num_layers; ++i) {
        const auto& lo = weights.budget.layers[i];
        auto& lw = weights.layers[i];
        lw.input_layernorm =
            reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + lo.input_layernorm);
        lw.post_attention_layernorm =
            reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + lo.post_attention_layernorm);
        lw.qkv_weight = reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + lo.qkv_weight);
        lw.qkv_bias = reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + lo.qkv_bias);
        lw.o_weight = reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + lo.o_weight);
        lw.o_bias = reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + lo.o_bias);
        lw.attn_sinks = reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + lo.attn_sinks);
        lw.router_weight = reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + lo.router_weight);
        lw.router_bias = reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + lo.router_bias);
        lw.gate_up_blocks = reinterpret_cast<const uint8_t*>(mxfp4_ptr + lo.gate_up_blocks);
        lw.gate_up_scales = reinterpret_cast<const uint8_t*>(mxfp4_ptr + lo.gate_up_scales);
        lw.gate_up_bias = reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + lo.gate_up_bias);
        lw.down_blocks = reinterpret_cast<const uint8_t*>(mxfp4_ptr + lo.down_blocks);
        lw.down_scales = reinterpret_cast<const uint8_t*>(mxfp4_ptr + lo.down_scales);
        lw.down_bias = reinterpret_cast<const __nv_bfloat16*>(bf16_ptr + lo.down_bias);
    }

    weights.stats.index_scan_ms = dir.scan_ms();
    weights.stats.h2d_ms = h2d_ms;
    weights.stats.total_bytes = h2d_stats.total_bytes;
    weights.stats.shard_count = dir.shard_count();
    weights.stats.tensor_count = h2d_items.size();
    return weights;
}

GptOssWeights load_gptoss_weights(const std::filesystem::path& model_dir,
                                  const GptOssLoadOptions& opts) {
    const size_t scan_threads = std::min<size_t>(std::max<size_t>(1u, opts.num_threads), 8u);
    const SafetensorsDirectory dir = SafetensorsDirectory::open(model_dir, scan_threads);
    return load_gptoss_weights(dir, opts);
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine::gptoss
