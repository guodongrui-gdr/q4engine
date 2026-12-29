#include "engine/models/qwen4/dflash2.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "engine/models/qwen4/dflash2_selector_kernel.cuh"
#include "engine/ops/sm120_primitives.cuh"
#endif

namespace q4::engine {
namespace {

constexpr size_t dflash2_bf16_bytes(size_t elems) noexcept {
    return elems * 2u;
}

constexpr size_t kDFlash2GemmWorkspaceBytes = size_t{16} << 20; // 16 MiB (strict FP32 cuBLASLt / GEMV)
constexpr size_t kDFlash2PrecommitGemmWsBytes = size_t{1} << 20; // 1 MiB dedicated pre-commit GEMM fallback
constexpr size_t kDFlash2LmHeadMaxBatch = 32;
constexpr size_t kDFlash2LmHeadSmallBatch = 16;

class ScopedPosixFd {
public:
    explicit ScopedPosixFd(int fd = -1) noexcept : fd_(fd) {}
    ~ScopedPosixFd() {
        if (fd_ >= 0) ::close(fd_);
    }
    ScopedPosixFd(const ScopedPosixFd&) = delete;
    ScopedPosixFd& operator=(const ScopedPosixFd&) = delete;
    int get() const noexcept { return fd_; }

private:
    int fd_{-1};
};

void pread_exact(int fd, size_t offset, std::span<std::byte> out) {
    constexpr size_t kMaxOff = static_cast<size_t>(std::numeric_limits<off_t>::max());
    constexpr size_t kMaxChunk = static_cast<size_t>(std::numeric_limits<ssize_t>::max());
    while (!out.empty()) {
        if (offset > kMaxOff || out.size() > kMaxOff - offset) {
            throw std::runtime_error("dflash2: pread offset exceeds off_t limit");
        }
        const size_t want = std::min(out.size(), kMaxChunk);
        const ssize_t n = ::pread(fd, out.data(), want, static_cast<off_t>(offset));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            throw std::runtime_error("dflash2: truncated safetensors file or failed pread");
        }
        const auto got = static_cast<size_t>(n);
        out = out.subspan(got);
        offset += got;
    }
}

// Max split-K capacity per batch size; kernels further adapt eff_splits on-device for short ctx.
// B=1 -> 32 splits x 2 KV heads = 64 CTAs at P=2048 (2x SM120 utilization vs 32 CTAs).
inline int dflash2_attn_split_k(int batch_size) noexcept {
    if (batch_size <= 1) return 32;
    if (batch_size <= 4) return 16;
    if (batch_size <= 8) return 8;
    return 4;
}

inline int dflash2_lm_head_topk_grid_blocks(int n, int num_sms = 188, int m = 8) noexcept {
    const int max_useful = (n + 63) / 64;
    const int blocks_per_sm = m <= 16 ? 3 : 2;
    const int eff_sms = (num_sms > 0) ? num_sms : 188;
    return std::max(1, std::min(max_useful, eff_sms * blocks_per_sm));
}

inline size_t dflash2_lm_head_topk_ws_bytes(int m, int num_sms = 188) noexcept {
    const int clamped_m = std::max(1, std::min(m, static_cast<int>(kDFlash2LmHeadMaxBatch)));
    // Use the largest grid even when a wide tile needs only two CTAs per SM.
    const int grid_blocks = dflash2_lm_head_topk_grid_blocks(
        static_cast<int>(kDFlash2VocabSize), num_sms, /*m=*/8);
    const size_t total_partials =
        static_cast<size_t>(clamped_m) * static_cast<size_t>(grid_blocks) * kDFlash2SelectorTopK;
    const size_t vals_b = round_up(total_partials * sizeof(float), kArenaAlignment);
    const size_t ids_b = round_up(total_partials * sizeof(int32_t), kArenaAlignment);
    return vals_b + ids_b;
}

inline size_t calculate_dflash2_arena_bytes(size_t max_batch_size, int num_sms = 188) {
    const size_t max_b = std::max<size_t>(1u, max_batch_size);
    const size_t kHuge = size_t{1} << 40;

    // Path 1: commit_context_kv / commit_context_kv_batch_device (up to 2048 tokens)
    ArenaPlanner commit_p(kHuge, kArenaAlignment);
    (void)commit_p.allocate(dflash2_bf16_bytes(kDFlash2SlidingWindow * kDFlash2HiddenSize));
    (void)commit_p.allocate(dflash2_bf16_bytes(kDFlash2SlidingWindow * kDFlash2KvFusedRows));
    (void)commit_p.allocate(kDFlash2GemmWorkspaceBytes);

    size_t peak = commit_p.used();

    // Path 2: draft_block across ALL runtime batch sizes 1 <= bi <= max_b
    // (bi * dflash2_attn_split_k(bi) is non-monotonic across split-K tier boundaries,
    // so we take the exact peak across all bi <= max_b).
    for (size_t bi = 1u; bi <= max_b; ++bi) {
        const size_t m = bi * kDFlash2BlockSize;
        const size_t g = bi * kDFlash2MaxDraftLen;
        const size_t sk = static_cast<size_t>(dflash2_attn_split_k(static_cast<int>(bi)));

        ArenaPlanner draft_p(kHuge, kArenaAlignment);
        (void)draft_p.allocate(dflash2_bf16_bytes(m * kDFlash2HiddenSize)); // x
        (void)draft_p.allocate(dflash2_bf16_bytes(m * kDFlash2HiddenSize)); // h
        (void)draft_p.allocate(dflash2_bf16_bytes(m * kDFlash2HiddenSize)); // h_in
        (void)draft_p.allocate(dflash2_bf16_bytes(m * kDFlash2ConvProjRows)); // conv_delta
        (void)draft_p.allocate(dflash2_bf16_bytes(m * kDFlash2QkvFusedRows)); // qkv_raw
        (void)draft_p.allocate(dflash2_bf16_bytes(m * kDFlash2QProjRows)); // q_rot
        (void)draft_p.allocate(dflash2_bf16_bytes(m * kDFlash2KVProjRows)); // k_rot
        (void)draft_p.allocate(dflash2_bf16_bytes(m * kDFlash2KVProjRows)); // v_self
        (void)draft_p.allocate(dflash2_bf16_bytes(m * kDFlash2HiddenSize)); // attn_out
        (void)draft_p.allocate(dflash2_bf16_bytes(m * kDFlash2HiddenSize)); // proj_out
        (void)draft_p.allocate(m * kDFlash2NumQHeads * sk * kDFlash2HeadDim * sizeof(float)); // partial_acc
        (void)draft_p.allocate(m * kDFlash2NumQHeads * sk * sizeof(float)); // partial_m
        (void)draft_p.allocate(m * kDFlash2NumQHeads * sk * sizeof(float)); // partial_l
        (void)draft_p.allocate(dflash2_bf16_bytes(m * kDFlash2GateUpFusedRows)); // mlp_gate_up
        (void)draft_p.allocate(dflash2_bf16_bytes(m * kDFlash2IntermediateSize)); // mlp_mid
        if (bi > 1u) {
            (void)draft_p.allocate(dflash2_bf16_bytes(g * kDFlash2HiddenSize)); // pred_hidden
        }
        (void)draft_p.allocate(dflash2_bf16_bytes(g * kDFlash2SelectorRank)); // hp
        (void)draft_p.allocate(g * kDFlash2SelectorTopK * sizeof(float)); // unary_vals
        (void)draft_p.allocate(g * kDFlash2SelectorTopK * sizeof(int32_t)); // cand_ids
        (void)draft_p.allocate(std::max(kDFlash2GemmWorkspaceBytes,
                                        dflash2_lm_head_topk_ws_bytes(static_cast<int>(g), num_sms)));
        (void)draft_p.allocate(size_t{256} << 10); // optional aux_stream GEMM scratch
        peak = std::max(peak, draft_p.used());
    }

    return round_up(peak + (size_t{1} << 20), kArenaAlignment); // +1 MiB headroom
}

inline float dflash2_silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

} // namespace

// ============================================================================
// Pure-CPU checkpoint specs, validation, 256B pool layout, and VRAM budget
// ============================================================================
std::vector<TensorSpec> expected_dflash2_specs() {
    std::vector<TensorSpec> out;
    out.reserve(kDFlash2TensorCount);

    // Top-level tensors (6 BF16).
    out.push_back({"fc.weight", "BF16", {kDFlash2HiddenSize, kDFlash2TargetFeatureDim}});
    out.push_back({"hidden_norm.weight", "BF16", {kDFlash2HiddenSize}});
    out.push_back({"norm.weight", "BF16", {kDFlash2HiddenSize}});
    out.push_back({"candidate_selector.hidden_projection.weight",
                   "BF16",
                   {kDFlash2SelectorRank, kDFlash2HiddenSize}});
    out.push_back({"candidate_selector.predecessor_codebook",
                   "BF16",
                   {kDFlash2VocabSize, kDFlash2SelectorRank}});
    out.push_back({"candidate_selector.successor_codebook",
                   "BF16",
                   {kDFlash2VocabSize, kDFlash2SelectorRank}});

    // Per-layer tensors (15 BF16 x 5 layers = 75).
    for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
        const std::string pfx = "layers." + std::to_string(l) + ".";
        out.push_back({pfx + "input_layernorm.weight", "BF16", {kDFlash2HiddenSize}});
        out.push_back({pfx + "post_attention_layernorm.weight", "BF16", {kDFlash2HiddenSize}});
        out.push_back({pfx + "self_attn.q_proj.weight", "BF16", {kDFlash2QProjRows, kDFlash2HiddenSize}});
        out.push_back({pfx + "self_attn.k_proj.weight", "BF16", {kDFlash2KVProjRows, kDFlash2HiddenSize}});
        out.push_back({pfx + "self_attn.v_proj.weight", "BF16", {kDFlash2KVProjRows, kDFlash2HiddenSize}});
        out.push_back({pfx + "self_attn.o_proj.weight", "BF16", {kDFlash2HiddenSize, kDFlash2QProjRows}});
        out.push_back({pfx + "self_attn.q_norm.weight", "BF16", {kDFlash2HeadDim}});
        out.push_back({pfx + "self_attn.k_norm.weight", "BF16", {kDFlash2HeadDim}});
        out.push_back({pfx + "attention_conv.base_kernel",
                       "BF16",
                       {2u, kDFlash2ConvKernelSize, kDFlash2HiddenSize}});
        out.push_back({pfx + "attention_conv.kernel_projection.weight",
                       "BF16",
                       {kDFlash2ConvProjRows, kDFlash2HiddenSize}});
        out.push_back({pfx + "mlp_conv.base_kernel",
                       "BF16",
                       {2u, kDFlash2ConvKernelSize, kDFlash2HiddenSize}});
        out.push_back({pfx + "mlp_conv.kernel_projection.weight",
                       "BF16",
                       {kDFlash2ConvProjRows, kDFlash2HiddenSize}});
        out.push_back({pfx + "mlp.gate_proj.weight",
                       "BF16",
                       {kDFlash2IntermediateSize, kDFlash2HiddenSize}});
        out.push_back({pfx + "mlp.up_proj.weight",
                       "BF16",
                       {kDFlash2IntermediateSize, kDFlash2HiddenSize}});
        out.push_back({pfx + "mlp.down_proj.weight",
                       "BF16",
                       {kDFlash2HiddenSize, kDFlash2IntermediateSize}});
    }
    return out;
}

std::filesystem::path resolve_dflash2_safetensors_path(const std::filesystem::path& model_path) {
    if (model_path.empty()) {
        throw std::invalid_argument("DFlash2 model path must not be empty");
    }
    std::error_code ec;
    if (std::filesystem::is_directory(model_path, ec)) {
        return model_path / "model.safetensors";
    }
    return model_path;
}

ValidationReport validate_dflash2_safetensors_header(const q4::SafetensorsHeader& header) {
    const auto specs = expected_dflash2_specs();
    if (header.tensors.size() != specs.size()) {
        throw std::runtime_error("DFlash2 tensor count mismatch: expected " +
                                 std::to_string(specs.size()) + ", got " +
                                 std::to_string(header.tensors.size()));
    }
    ValidationReport report{};
    for (const TensorSpec& spec : specs) {
        const auto it = header.tensors.find(spec.name);
        if (it == header.tensors.end()) {
            throw std::runtime_error("Missing DFlash2 tensor: " + spec.name);
        }
        const q4::TensorView& view = it->second;
        if (is_forbidden_scale_dtype(view.dtype)) {
            throw std::runtime_error("Forbidden E8M0/quant dtype for DFlash2 tensor " +
                                     spec.name + ": " + view.dtype);
        }
        validate_tensor_view(spec.name, view, spec);
        ++report.checked_tensors;
        report.bf16_bytes += view.bytes;
    }
    if (report.bf16_bytes != kDFlash2ExpectedRawWeightBytes) {
        throw std::runtime_error("DFlash2 total BF16 byte count mismatch: expected " +
                                 std::to_string(kDFlash2ExpectedRawWeightBytes) + ", got " +
                                 std::to_string(report.bf16_bytes));
    }
    return report;
}

ValidationReport validate_dflash2_checkpoint(const std::filesystem::path& model_dir) {
    const auto st_path = resolve_dflash2_safetensors_path(model_dir);
    const auto header = q4::read_safetensors_header(st_path);
    return validate_dflash2_safetensors_header(header);
}

DFlash2WeightPoolLayout plan_dflash2_weight_pool(size_t alignment) {
    const size_t kHuge = size_t{1} << 40;
    ArenaPlanner pool(kHuge, alignment);
    DFlash2WeightPoolLayout layout{};

    layout.fc_weight = pool.allocate(dflash2_bf16_bytes(kDFlash2HiddenSize * kDFlash2TargetFeatureDim));
    layout.hidden_norm = pool.allocate(dflash2_bf16_bytes(kDFlash2HiddenSize));
    layout.norm = pool.allocate(dflash2_bf16_bytes(kDFlash2HiddenSize));
    layout.selector_hidden_proj =
        pool.allocate(dflash2_bf16_bytes(kDFlash2SelectorRank * kDFlash2HiddenSize));
    layout.selector_pred_codebook =
        pool.allocate(dflash2_bf16_bytes(kDFlash2VocabSize * kDFlash2SelectorRank));
    layout.selector_succ_codebook =
        pool.allocate(dflash2_bf16_bytes(kDFlash2VocabSize * kDFlash2SelectorRank));

    for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
        auto& lo = layout.layers[l];
        lo.input_layernorm = pool.allocate(dflash2_bf16_bytes(kDFlash2HiddenSize));
        lo.post_attention_layernorm = pool.allocate(dflash2_bf16_bytes(kDFlash2HiddenSize));
        lo.qkv_proj = pool.allocate(dflash2_bf16_bytes(kDFlash2QkvFusedRows * kDFlash2HiddenSize));
        lo.o_proj = pool.allocate(dflash2_bf16_bytes(kDFlash2HiddenSize * kDFlash2QProjRows));
        lo.q_norm = pool.allocate(dflash2_bf16_bytes(kDFlash2HeadDim));
        lo.k_norm = pool.allocate(dflash2_bf16_bytes(kDFlash2HeadDim));
        lo.attn_conv_base =
            pool.allocate(dflash2_bf16_bytes(2u * kDFlash2ConvKernelSize * kDFlash2HiddenSize));
        lo.attn_conv_proj =
            pool.allocate(dflash2_bf16_bytes(kDFlash2ConvProjRows * kDFlash2HiddenSize));
        lo.mlp_conv_base =
            pool.allocate(dflash2_bf16_bytes(2u * kDFlash2ConvKernelSize * kDFlash2HiddenSize));
        lo.mlp_conv_proj =
            pool.allocate(dflash2_bf16_bytes(kDFlash2ConvProjRows * kDFlash2HiddenSize));
        lo.mlp_gate_up_proj =
            pool.allocate(dflash2_bf16_bytes(kDFlash2GateUpFusedRows * kDFlash2HiddenSize));
        lo.mlp_down_proj =
            pool.allocate(dflash2_bf16_bytes(kDFlash2HiddenSize * kDFlash2IntermediateSize));
    }

    layout.total_bf16_bytes = round_up(pool.used(), alignment);
    return layout;
}

size_t calculate_dflash2_precommit_bytes(size_t max_batch_size) {
    const size_t max_b = std::max<size_t>(1u, max_batch_size);
    const size_t max_tok = max_b * kDFlash2BlockSize;
    ArenaPlanner p(size_t{1} << 40, kArenaAlignment);
    (void)p.allocate(dflash2_bf16_bytes(max_tok * kDFlash2PrecommitKvPerTokenElems)); // staging
    (void)p.allocate(dflash2_bf16_bytes(max_tok * kDFlash2HiddenSize));              // ctx_hidden
    (void)p.allocate(dflash2_bf16_bytes(max_tok * kDFlash2KvFusedRows));             // kv_proj_out
    (void)p.allocate(kDFlash2PrecommitGemmWsBytes);                                  // fallback gemm ws
    return round_up(p.used(), kArenaAlignment);
}

size_t calculate_dflash2_workspace_bytes(size_t max_batch_size) {
    return calculate_dflash2_arena_bytes(max_batch_size) +
           calculate_dflash2_precommit_bytes(max_batch_size);
}

size_t calculate_dflash2_layers_w8_bytes(size_t alignment) {
    ArenaPlanner p(size_t{1} << 40, alignment);
    for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
        (void)p.allocate(kDFlash2QkvFusedRows * kDFlash2HiddenSize * sizeof(int8_t));
        (void)p.allocate(kDFlash2QkvFusedRows * sizeof(float));
        (void)p.allocate(kDFlash2HiddenSize * kDFlash2QProjRows * sizeof(int8_t));
        (void)p.allocate(kDFlash2HiddenSize * sizeof(float));
        (void)p.allocate(kDFlash2ConvProjRows * kDFlash2HiddenSize * sizeof(int8_t));
        (void)p.allocate(kDFlash2ConvProjRows * sizeof(float));
        (void)p.allocate(kDFlash2ConvProjRows * kDFlash2HiddenSize * sizeof(int8_t));
        (void)p.allocate(kDFlash2ConvProjRows * sizeof(float));
        (void)p.allocate(kDFlash2GateUpFusedRows * kDFlash2HiddenSize * sizeof(int8_t));
        (void)p.allocate(kDFlash2GateUpFusedRows * sizeof(float));
        (void)p.allocate(kDFlash2HiddenSize * kDFlash2IntermediateSize * sizeof(int8_t));
        (void)p.allocate(kDFlash2HiddenSize * sizeof(float));
    }
    return round_up(p.used(), alignment);
}

DFlash2Budget calculate_dflash2_budget(size_t max_kv_slots,
                                       size_t max_batch_size,
                                       bool enable_w8_lm_head,
                                       bool enable_w4_lm_head,
                                       bool enable_w8_draft_layers) {
    const auto pool = plan_dflash2_weight_pool(kArenaAlignment);
    DFlash2Budget b{};
    b.weights_bytes = pool.total_bf16_bytes;
    b.kv_cache_bytes = round_up(max_kv_slots * kDFlash2KvSlotBytes, kArenaAlignment);
    b.workspace_bytes = calculate_dflash2_workspace_bytes(max_batch_size);
    b.draft_lm_head_w8_bytes = enable_w8_lm_head ? kDFlash2DraftLmHeadW8TotalBytes : 0u;
    b.draft_lm_head_w4_bytes = enable_w4_lm_head ? kDFlash2DraftLmHeadW4TotalBytes : 0u;
    b.draft_layers_w8_bytes =
        enable_w8_draft_layers ? calculate_dflash2_layers_w8_bytes(kArenaAlignment) : 0u;
    return b;
}

// ============================================================================
// Pure-CPU Full Reference Loader & Forward Pass
// ============================================================================
DFlash2CpuWeights load_dflash2_cpu_weights(const std::filesystem::path& model_dir) {
    const auto st_path = resolve_dflash2_safetensors_path(model_dir);
    const auto header = q4::read_safetensors_header(st_path);
    (void)validate_dflash2_safetensors_header(header);

    ScopedPosixFd fd(::open(st_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    if (fd.get() < 0) {
        throw std::runtime_error("dflash2: failed to open " + st_path.string());
    }

    auto read_bf16 = [&](const std::string& name) -> std::vector<uint16_t> {
        const auto& tv = header.tensors.at(name);
        std::vector<uint16_t> buf(tv.bytes / 2u);
        pread_exact(fd.get(),
                    tv.offset,
                    std::as_writable_bytes(std::span<uint16_t>(buf)));
        validate_bf16_finite_or_throw(buf, name);
        return buf;
    };

    DFlash2CpuWeights w{};
    w.cfg = DFlash2CpuConfig{};
    w.fc_weight = read_bf16("fc.weight");
    w.hidden_norm = read_bf16("hidden_norm.weight");
    w.norm = read_bf16("norm.weight");
    w.selector_hidden_proj = read_bf16("candidate_selector.hidden_projection.weight");
    w.selector_pred_codebook = read_bf16("candidate_selector.predecessor_codebook");
    w.selector_succ_codebook = read_bf16("candidate_selector.successor_codebook");

    w.layers.resize(kDFlash2NumLayers);
    for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
        const std::string pfx = "layers." + std::to_string(l) + ".";
        auto& lw = w.layers[l];
        lw.input_layernorm = read_bf16(pfx + "input_layernorm.weight");
        lw.post_attention_layernorm = read_bf16(pfx + "post_attention_layernorm.weight");
        lw.q_proj = read_bf16(pfx + "self_attn.q_proj.weight");
        lw.k_proj = read_bf16(pfx + "self_attn.k_proj.weight");
        lw.v_proj = read_bf16(pfx + "self_attn.v_proj.weight");
        lw.o_proj = read_bf16(pfx + "self_attn.o_proj.weight");
        lw.q_norm = read_bf16(pfx + "self_attn.q_norm.weight");
        lw.k_norm = read_bf16(pfx + "self_attn.k_norm.weight");
        lw.attn_conv_base = read_bf16(pfx + "attention_conv.base_kernel");
        lw.attn_conv_proj = read_bf16(pfx + "attention_conv.kernel_projection.weight");
        lw.mlp_conv_base = read_bf16(pfx + "mlp_conv.base_kernel");
        lw.mlp_conv_proj = read_bf16(pfx + "mlp_conv.kernel_projection.weight");
        lw.mlp_gate_proj = read_bf16(pfx + "mlp.gate_proj.weight");
        lw.mlp_up_proj = read_bf16(pfx + "mlp.up_proj.weight");
        lw.mlp_down_proj = read_bf16(pfx + "mlp.down_proj.weight");
    }
    return w;
}

void dflash2_commit_context_cpu(
    const DFlash2CpuWeights& weights,
    DFlash2CpuKvCache& kv_cache,
    std::span<const uint16_t> target_aux,
    size_t num_tokens,
    int32_t start_pos,
    std::vector<uint16_t>* out_ctx_hidden) {
    if (num_tokens == 0) {
        if (out_ctx_hidden != nullptr) out_ctx_hidden->clear();
        return;
    }
    const auto& cfg = weights.cfg;
    if (start_pos < 0 || target_aux.size() < num_tokens * cfg.target_feature_dim) {
        throw std::invalid_argument("dflash2_commit_context_cpu: invalid shapes");
    }

    size_t skip = 0;
    if (num_tokens > cfg.sliding_window) {
        skip = num_tokens - cfg.sliding_window;
        num_tokens = cfg.sliding_window;
        start_pos += static_cast<int32_t>(skip);
    }
    const auto aux_slice = target_aux.subspan(skip * cfg.target_feature_dim,
                                              num_tokens * cfg.target_feature_dim);

    std::vector<uint16_t> ctx_fc(num_tokens * cfg.hidden_size);
    std::vector<uint16_t> ctx_hidden(num_tokens * cfg.hidden_size);
    dflash2_linear_bf16_cpu(aux_slice, weights.fc_weight, ctx_fc,
                            num_tokens, cfg.hidden_size, cfg.target_feature_dim);
    dflash2_rms_norm_cpu(ctx_fc, weights.hidden_norm, ctx_hidden,
                         num_tokens, cfg.hidden_size, cfg.rms_eps);
    if (out_ctx_hidden != nullptr) {
        *out_ctx_hidden = ctx_hidden;
    }

    std::vector<int32_t> positions(num_tokens);
    for (size_t t = 0; t < num_tokens; ++t) {
        positions[t] = start_pos + static_cast<int32_t>(t);
    }

    const size_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
    std::vector<uint16_t> k_buf(num_tokens * kv_dim);
    std::vector<uint16_t> k_normed(num_tokens * kv_dim);
    std::vector<uint16_t> k_rot(num_tokens * kv_dim);
    std::vector<uint16_t> v_buf(num_tokens * kv_dim);

    const size_t layer_stride = cfg.num_kv_heads * cfg.sliding_window * cfg.head_dim;
    for (size_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = weights.layers[l];
        dflash2_linear_bf16_cpu(ctx_hidden, lw.k_proj, k_buf, num_tokens, kv_dim, cfg.hidden_size);
        dflash2_linear_bf16_cpu(ctx_hidden, lw.v_proj, v_buf, num_tokens, kv_dim, cfg.hidden_size);
        dflash2_rms_norm_cpu(k_buf, lw.k_norm, k_normed,
                             num_tokens * cfg.num_kv_heads, cfg.head_dim, cfg.rms_eps);
        dflash2_rope_neox_cpu(k_normed, positions, k_rot,
                              num_tokens, cfg.num_kv_heads, cfg.head_dim, cfg.rope_theta);

        for (size_t t = 0; t < num_tokens; ++t) {
            const size_t ring_idx = static_cast<size_t>(positions[t]) % cfg.sliding_window;
            for (size_t kvh = 0; kvh < cfg.num_kv_heads; ++kvh) {
                const size_t src_off = (t * cfg.num_kv_heads + kvh) * cfg.head_dim;
                const size_t dst_off =
                    l * layer_stride + (kvh * cfg.sliding_window + ring_idx) * cfg.head_dim;
                std::copy_n(k_rot.data() + src_off, cfg.head_dim, kv_cache.k_ring.data() + dst_off);
                std::copy_n(v_buf.data() + src_off, cfg.head_dim, kv_cache.v_ring.data() + dst_off);
            }
        }
    }
}

DFlash2CpuPrecomputedKv dflash2_precompute_context_cpu(
    const DFlash2CpuWeights& weights,
    std::span<const uint16_t> step_major_target_aux,
    size_t batch_size,
    size_t block_size,
    std::span<const int32_t> start_positions) {
    const auto& cfg = weights.cfg;
    const size_t total_tokens = batch_size * block_size;
    if (batch_size == 0 || block_size == 0 ||
        start_positions.size() < batch_size ||
        step_major_target_aux.size() < total_tokens * cfg.target_feature_dim) {
        throw std::invalid_argument("dflash2_precompute_context_cpu: invalid shapes");
    }

    DFlash2CpuPrecomputedKv out{};
    out.batch_size = batch_size;
    out.block_size = block_size;
    out.num_layers = cfg.num_layers;
    out.num_kv_heads = cfg.num_kv_heads;
    out.head_dim = cfg.head_dim;
    const size_t per_tok = cfg.num_layers * 2u * cfg.num_kv_heads * cfg.head_dim;
    out.staging.assign(total_tokens * per_tok, 0u);

    std::vector<uint16_t> ctx_fc(total_tokens * cfg.hidden_size);
    std::vector<uint16_t> ctx_hidden(total_tokens * cfg.hidden_size);
    dflash2_linear_bf16_cpu(step_major_target_aux, weights.fc_weight, ctx_fc,
                            total_tokens, cfg.hidden_size, cfg.target_feature_dim);
    dflash2_rms_norm_cpu(ctx_fc, weights.hidden_norm, ctx_hidden,
                         total_tokens, cfg.hidden_size, cfg.rms_eps);

    std::vector<int32_t> positions(total_tokens, 0);
    std::vector<bool> valid_row(total_tokens, false);
    for (size_t row = 0; row < total_tokens; ++row) {
        const size_t t = row / batch_size;
        const size_t b = row - t * batch_size;
        if (start_positions[b] >= 0) {
            positions[row] = start_positions[b] + static_cast<int32_t>(t);
            valid_row[row] = true;
        }
    }

    const size_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
    std::vector<uint16_t> k_buf(total_tokens * kv_dim);
    std::vector<uint16_t> k_normed(total_tokens * kv_dim);
    std::vector<uint16_t> k_rot(total_tokens * kv_dim);
    std::vector<uint16_t> v_buf(total_tokens * kv_dim);

    for (size_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = weights.layers[l];
        dflash2_linear_bf16_cpu(ctx_hidden, lw.k_proj, k_buf, total_tokens, kv_dim, cfg.hidden_size);
        dflash2_linear_bf16_cpu(ctx_hidden, lw.v_proj, v_buf, total_tokens, kv_dim, cfg.hidden_size);
        dflash2_rms_norm_cpu(k_buf, lw.k_norm, k_normed,
                             total_tokens * cfg.num_kv_heads, cfg.head_dim, cfg.rms_eps);
        dflash2_rope_neox_cpu(k_normed, positions, k_rot,
                              total_tokens, cfg.num_kv_heads, cfg.head_dim, cfg.rope_theta);

        for (size_t row = 0; row < total_tokens; ++row) {
            if (!valid_row[row]) continue;
            const size_t dst_l = (row * cfg.num_layers + l) * 2u * kv_dim;
            std::copy_n(k_rot.data() + row * kv_dim, kv_dim, out.staging.data() + dst_l);
            std::copy_n(v_buf.data() + row * kv_dim, kv_dim, out.staging.data() + dst_l + kv_dim);
        }
    }
    return out;
}

void dflash2_scatter_precomputed_kv_cpu(
    const DFlash2CpuPrecomputedKv& precomputed,
    std::span<DFlash2CpuKvCache> kv_caches,
    std::span<const int32_t> num_tokens,
    std::span<const int32_t> kv_slots,
    std::span<const int32_t> start_positions) {
    const size_t B = precomputed.batch_size;
    const size_t blk = precomputed.block_size;
    if (B == 0 || blk == 0 ||
        kv_slots.size() < B || start_positions.size() < B ||
        (!num_tokens.empty() && num_tokens.size() < B)) {
        throw std::invalid_argument("dflash2_scatter_precomputed_kv_cpu: invalid args");
    }
    const size_t kv_dim = precomputed.num_kv_heads * precomputed.head_dim;
    for (size_t row = 0; row < B * blk; ++row) {
        const size_t t = row / B;
        const size_t b = row - t * B;
        const int32_t ntok = num_tokens.empty() ? static_cast<int32_t>(blk) : num_tokens[b];
        const int32_t slot = kv_slots[b];
        const int32_t spos = start_positions[b];
        if (static_cast<int32_t>(t) >= ntok || slot < 0 ||
            static_cast<size_t>(slot) >= kv_caches.size() || spos < 0) {
            continue;
        }
        auto& kv = kv_caches[static_cast<size_t>(slot)];
        const size_t ring_idx = static_cast<size_t>(spos + static_cast<int32_t>(t)) % kv.sliding_window;
        const size_t layer_stride = kv.num_kv_heads * kv.sliding_window * kv.head_dim;
        for (size_t l = 0; l < precomputed.num_layers; ++l) {
            const size_t src_l = (row * precomputed.num_layers + l) * 2u * kv_dim;
            for (size_t kvh = 0; kvh < precomputed.num_kv_heads; ++kvh) {
                const size_t dst_off =
                    l * layer_stride + (kvh * kv.sliding_window + ring_idx) * kv.head_dim;
                std::copy_n(precomputed.staging.data() + src_l + kvh * kv.head_dim,
                            kv.head_dim, kv.k_ring.data() + dst_off);
                std::copy_n(precomputed.staging.data() + src_l + kv_dim + kvh * kv.head_dim,
                            kv.head_dim, kv.v_ring.data() + dst_off);
            }
        }
    }
}

DFlash2CpuDraftResult dflash2_draft_block_cpu(
    const DFlash2CpuWeights& weights,
    const DFlash2CpuKvCache& kv_cache,
    std::span<const uint16_t> target_embed_tokens,
    std::span<const uint16_t> target_lm_head,
    int32_t anchor_token_id,
    int32_t prefix_len,
    size_t block_size,
    int32_t kv_valid_start,
    bool greedy,
    float temperature,
    std::span<const double> uniforms) {
    const auto& cfg = weights.cfg;
    if (block_size < 2u || block_size > kDFlash2BlockSize ||
        prefix_len < 0 || kv_valid_start < 0 ||
        anchor_token_id < 0 || static_cast<size_t>(anchor_token_id) >= cfg.vocab_size ||
        cfg.mask_token_id < 0 || static_cast<size_t>(cfg.mask_token_id) >= cfg.vocab_size ||
        target_embed_tokens.size() < cfg.vocab_size * cfg.hidden_size) {
        throw std::invalid_argument("dflash2_draft_block_cpu: invalid args");
    }

    const size_t H = cfg.hidden_size;
    const size_t Qdim = cfg.num_q_heads * cfg.head_dim;
    const size_t KVdim = cfg.num_kv_heads * cfg.head_dim;
    const size_t conv_proj_dim = 2u * kDFlash2ConvKernelSize * (H / cfg.conv_group_size);
    const size_t layer_stride = cfg.num_kv_heads * cfg.sliding_window * cfg.head_dim;

    std::vector<int32_t> positions(block_size);
    std::vector<uint16_t> x(block_size * H);
    for (size_t m = 0; m < block_size; ++m) {
        positions[m] = prefix_len + static_cast<int32_t>(m);
        const int32_t tok = (m == 0u) ? anchor_token_id : cfg.mask_token_id;
        std::copy_n(target_embed_tokens.data() + static_cast<size_t>(tok) * H,
                    H,
                    x.data() + m * H);
    }

    std::vector<uint16_t> h(block_size * H);
    std::vector<uint16_t> h_in(block_size * H);
    std::vector<uint16_t> conv_delta(block_size * conv_proj_dim);
    std::vector<uint16_t> q_buf(block_size * Qdim);
    std::vector<uint16_t> q_normed(block_size * Qdim);
    std::vector<uint16_t> q_rot(block_size * Qdim);
    std::vector<uint16_t> k_buf(block_size * KVdim);
    std::vector<uint16_t> k_normed(block_size * KVdim);
    std::vector<uint16_t> k_rot(block_size * KVdim);
    std::vector<uint16_t> v_buf(block_size * KVdim);
    std::vector<uint16_t> attn_out(block_size * Qdim);
    std::vector<uint16_t> proj_out(block_size * H);
    std::vector<uint16_t> conv_out(block_size * H);
    std::vector<uint16_t> gate_buf(block_size * cfg.intermediate_size);
    std::vector<uint16_t> up_buf(block_size * cfg.intermediate_size);
    std::vector<uint16_t> mlp_mid(block_size * cfg.intermediate_size);

    for (size_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = weights.layers[l];

        // Attention block
        dflash2_rms_norm_cpu(x, lw.input_layernorm, h, block_size, H, cfg.rms_eps);
        dflash2_linear_bf16_cpu(h, lw.attn_conv_proj, conv_delta, block_size, conv_proj_dim, H);
        dflash2_grouped_dynamic_conv_cpu(
            h, conv_delta, lw.attn_conv_base, h_in, block_size, block_size, 0, H, cfg.conv_group_size);

        dflash2_linear_bf16_cpu(h_in, lw.q_proj, q_buf, block_size, Qdim, H);
        dflash2_linear_bf16_cpu(h_in, lw.k_proj, k_buf, block_size, KVdim, H);
        dflash2_linear_bf16_cpu(h_in, lw.v_proj, v_buf, block_size, KVdim, H);

        dflash2_rms_norm_cpu(q_buf, lw.q_norm, q_normed, block_size * cfg.num_q_heads, cfg.head_dim, cfg.rms_eps);
        dflash2_rms_norm_cpu(k_buf, lw.k_norm, k_normed, block_size * cfg.num_kv_heads, cfg.head_dim, cfg.rms_eps);
        dflash2_rope_neox_cpu(q_normed, positions, q_rot, block_size, cfg.num_q_heads, cfg.head_dim, cfg.rope_theta);
        dflash2_rope_neox_cpu(k_normed, positions, k_rot, block_size, cfg.num_kv_heads, cfg.head_dim, cfg.rope_theta);

        const auto k_ring_l = std::span<const uint16_t>(kv_cache.k_ring).subspan(l * layer_stride, layer_stride);
        const auto v_ring_l = std::span<const uint16_t>(kv_cache.v_ring).subspan(l * layer_stride, layer_stride);
        dflash2_sliding_gqa_cpu(q_rot, k_rot, v_buf, k_ring_l, v_ring_l, attn_out,
                                block_size, prefix_len, kv_valid_start,
                                cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.sliding_window);

        dflash2_linear_bf16_cpu(attn_out, lw.o_proj, proj_out, block_size, H, Qdim);
        dflash2_grouped_dynamic_conv_cpu(
            proj_out, conv_delta, lw.attn_conv_base, conv_out, block_size, block_size, 1, H, cfg.conv_group_size);
        for (size_t i = 0; i < block_size * H; ++i) {
            x[i] = dflash2_f32_to_bf16_bits(dflash2_bf16_bits_to_f32(x[i]) +
                                            dflash2_bf16_bits_to_f32(conv_out[i]));
        }

        // MLP block
        dflash2_rms_norm_cpu(x, lw.post_attention_layernorm, h, block_size, H, cfg.rms_eps);
        dflash2_linear_bf16_cpu(h, lw.mlp_conv_proj, conv_delta, block_size, conv_proj_dim, H);
        dflash2_grouped_dynamic_conv_cpu(
            h, conv_delta, lw.mlp_conv_base, h_in, block_size, block_size, 0, H, cfg.conv_group_size);

        dflash2_linear_bf16_cpu(h_in, lw.mlp_gate_proj, gate_buf, block_size, cfg.intermediate_size, H);
        dflash2_linear_bf16_cpu(h_in, lw.mlp_up_proj, up_buf, block_size, cfg.intermediate_size, H);
        for (size_t i = 0; i < block_size * cfg.intermediate_size; ++i) {
            const float g_val = dflash2_bf16_bits_to_f32(gate_buf[i]);
            const float u_val = dflash2_bf16_bits_to_f32(up_buf[i]);
            mlp_mid[i] = dflash2_f32_to_bf16_bits(dflash2_silu_f32(g_val) * u_val);
        }
        dflash2_linear_bf16_cpu(mlp_mid, lw.mlp_down_proj, proj_out, block_size, H, cfg.intermediate_size);
        dflash2_grouped_dynamic_conv_cpu(
            proj_out, conv_delta, lw.mlp_conv_base, conv_out, block_size, block_size, 1, H, cfg.conv_group_size);
        for (size_t i = 0; i < block_size * H; ++i) {
            x[i] = dflash2_f32_to_bf16_bits(dflash2_bf16_bits_to_f32(x[i]) +
                                            dflash2_bf16_bits_to_f32(conv_out[i]));
        }
    }

    DFlash2CpuDraftResult result{};
    result.final_hidden.resize(block_size * H);
    dflash2_rms_norm_cpu(x, weights.norm, result.final_hidden, block_size, H, cfg.rms_eps);

    if (!target_lm_head.empty()) {
        if (target_lm_head.size() < cfg.vocab_size * H) {
            throw std::invalid_argument("dflash2_draft_block_cpu: target_lm_head shape mismatch");
        }
        const size_t gamma = block_size - 1u;
        const size_t top_k = std::min(cfg.selector_top_k, cfg.vocab_size);
        const auto pred_hidden = std::span<const uint16_t>(result.final_hidden).subspan(H, gamma * H);

        result.cand_ids.resize(gamma * top_k);
        result.unary_vals.resize(gamma * top_k);
        struct Cand {
            float val;
            int32_t id;
        };
        auto better = [](const Cand& a, const Cand& b) noexcept {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        };
        std::vector<Cand> top_buf(top_k);
        for (size_t e = 0; e < gamma; ++e) {
            const uint16_t* row_x = pred_hidden.data() + e * H;
            size_t count = 0;
            for (size_t v = 0; v < cfg.vocab_size; ++v) {
                const uint16_t* row_w = target_lm_head.data() + v * H;
                float acc = 0.0f;
                for (size_t d = 0; d < H; ++d) {
                    acc += dflash2_bf16_bits_to_f32(row_x[d]) * dflash2_bf16_bits_to_f32(row_w[d]);
                }
                const Cand cand{dflash2_round_bf16_f32(acc) * kDFlash2OutputMultiplier,
                                static_cast<int32_t>(v)};
                if (count < top_k) {
                    top_buf[count++] = cand;
                    for (size_t i = count - 1u; i > 0u && better(top_buf[i], top_buf[i - 1u]); --i) {
                        std::swap(top_buf[i], top_buf[i - 1u]);
                    }
                } else if (better(cand, top_buf[top_k - 1u])) {
                    top_buf[top_k - 1u] = cand;
                    for (size_t i = top_k - 1u; i > 0u && better(top_buf[i], top_buf[i - 1u]); --i) {
                        std::swap(top_buf[i], top_buf[i - 1u]);
                    }
                }
            }
            for (size_t c = 0; c < top_k; ++c) {
                result.unary_vals[e * top_k + c] = top_buf[c].val;
                result.cand_ids[e * top_k + c] = top_buf[c].id;
            }
        }

        std::vector<uint16_t> hp(gamma * cfg.selector_rank);
        dflash2_linear_bf16_cpu(pred_hidden, weights.selector_hidden_proj, hp,
                                gamma, cfg.selector_rank, H);

        result.draft_tokens.resize(gamma);
        result.draft_probs.resize(gamma * top_k);
        dflash2_candidate_selector_cpu(
            hp, result.cand_ids, result.unary_vals,
            weights.selector_pred_codebook, weights.selector_succ_codebook,
            anchor_token_id, gamma, greedy, temperature, uniforms,
            result.draft_tokens, result.draft_probs,
            cfg.vocab_size, cfg.selector_rank, top_k);
    }

    return result;
}

// ============================================================================
// CUDA / SM120 实现（运行时零 cudaMalloc，兼容 CUDA 固化执行图，支持核函数提前启动）
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// 前向声明 Q4Engine 的 SM120 BF16 矩阵乘法（支持核函数提前启动）与融合输出词表头 Top-K 启动函数
// from q4_engine_hc_gemm (avoids weights.hpp vs hc.hpp constant collisions).
void gemm_bf16(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* fp32_workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    int num_sms = 0);

void gemm_bf16_pdl(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* fp32_workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger,
    int num_sms = 0);

void launch_lm_head_topk_bf16_batched(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float* out_vals,
    int32_t* out_ids,
    void* workspace,
    size_t workspace_bytes,
    int m,
    int n,
    int k,
    int top_k,
    cudaStream_t stream,
    int num_sms = 0);

namespace {

template <typename Kernel, typename... Args>
inline void dflash2_launch_pdl(
    dim3 grid, dim3 block, cudaStream_t stream, Kernel kernel, Args... args) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    Q4_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

__device__ __forceinline__ float dflash2_warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float dflash2_warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__constant__ float kDFlash2InvFreq[64] = {
    1.000000000e+00f, 7.773650289e-01f, 6.042963862e-01f, 4.697588682e-01f,
    3.651741147e-01f, 2.838735878e-01f, 2.206734121e-01f, 1.715437919e-01f,
    1.333521456e-01f, 1.036632955e-01f, 8.058422059e-02f, 6.264335662e-02f,
    4.869675264e-02f, 3.785515204e-02f, 2.942727134e-02f, 2.287573181e-02f,
    1.778279431e-02f, 1.382372249e-02f, 1.074607857e-02f, 8.353625424e-03f,
    6.493816152e-03f, 5.048065912e-03f, 3.924189601e-03f, 3.050528001e-03f,
    2.371373819e-03f, 1.843423001e-03f, 1.433012541e-03f, 1.113973907e-03f,
    8.659643354e-04f, 6.731703761e-04f, 5.232990952e-04f, 4.067944246e-04f,
    3.162277571e-04f, 2.458243980e-04f, 1.910952997e-04f, 1.485507964e-04f,
    1.154782003e-04f, 8.976871322e-05f, 6.978306192e-05f, 5.424690971e-05f,
    4.216964953e-05f, 3.278121221e-05f, 2.548296834e-05f, 1.980956768e-05f,
    1.539926598e-05f, 1.197085021e-05f, 9.305720596e-06f, 7.233941687e-06f,
    5.623413472e-06f, 4.371444902e-06f, 3.398208264e-06f, 2.641648280e-06f,
    2.053525122e-06f, 1.596338507e-06f, 1.240937763e-06f, 9.646615808e-07f,
    7.498941841e-07f, 5.829415386e-07f, 4.531583500e-07f, 3.522694669e-07f,
    2.738419767e-07f, 2.128751646e-07f, 1.654817083e-07f, 1.286396980e-07f,
};

__device__ __forceinline__ void dflash2_rope_sincos(int pos, int i, float& sin_a, float& cos_a) {
    // FP64 range reduction into [-pi, pi] followed by SM120 SFU __sincosf:
    // high precision across full 1M context with ZERO libdevice stack frames.
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double angle = static_cast<double>(static_cast<float>(pos) * kDFlash2InvFreq[i]);
    const double k = rint(angle * kInvTwoPi);
    const float r = static_cast<float>(angle - k * kTwoPi);
    __sincosf(r, &sin_a, &cos_a);
}

__device__ __forceinline__ int dflash2_effective_splits(int total_kv, int max_split_k) {
    if (total_kv <= 32 || max_split_k <= 1) return 1;
    if (total_kv <= 128) return (max_split_k < 4) ? max_split_k : 4;
    if (total_kv <= 512) return (max_split_k < 8) ? max_split_k : 8;
    if (total_kv <= 1024) return (max_split_k < 16) ? max_split_k : 16;
    return max_split_k;
}

// XOR bank-conflict-free swizzle for 128-BF16 (256-byte) rows indexed by 8-BF16 (16-byte) chunks.
__device__ __forceinline__ int df_swz_c8(int row, int c8) {
    return c8 ^ (row & 7);
}

// SM120 256-bit coherent streaming load: bypasses L1 while keeping KV hot in L2 with 128B prefetch.
__device__ __forceinline__ void df_ld_na_en_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_normal.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

__device__ __forceinline__ void df_ldmatrix_m8n8_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void df_ldmatrix_m8n8_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

// 4-lane row reduction across t = lane & 3 (0..3) sharing the same row g = lane >> 2.
__device__ __forceinline__ float df_row4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

__device__ __forceinline__ float df_row4_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

// SM120 256 位流式权重读取，绕过 L1 并在 L2 不长期驻留（evict_first）。
__device__ __forceinline__ void df_ld_na_ef_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// SM120 256-bit streaming weight load with L2::128B prefetch + L1 bypass (read-once LM head / large projections).
__device__ __forceinline__ void df_ld_na_ef_128b_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// 256 位热激活行读取（X[m, K]，32 字节对齐），提示 L1 尽量保留（evict_last）。
__device__ __forceinline__ void df_ld_el_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::evict_last.v8.u32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

__device__ __forceinline__ void df_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void df_mma4_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0a, uint4 x0b, uint4 x1a, uint4 x1b,
    uint4 wa, uint4 wb) {
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.x, x1a.x, x0a.y, x1a.y, wa.x, wa.y);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.z, x1a.z, x0a.w, x1a.w, wa.z, wa.w);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.x, x1b.x, x0b.y, x1b.y, wb.x, wb.y);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.z, x1b.z, x0b.w, x1b.w, wb.z, wb.w);
}

// Zero-shuffle 64-K step specialized for M <= 8 (rows 8..15 zeroed in A -> eliminates x1 registers).
__device__ __forceinline__ void df_mma4_m8_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0a, uint4 x0b,
    uint4 wa, uint4 wb) {
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.x, 0u, x0a.y, 0u, wa.x, wa.y);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.z, 0u, x0a.w, 0u, wa.z, wa.w);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.x, 0u, x0b.y, 0u, wb.x, wb.y);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.z, 0u, x0b.w, 0u, wb.z, wb.w);
}

// Zero-I2F exact lossless unpack of 2 signed int8_t bytes placed in lo16/hi16 low bytes -> BF16x2.
//   mag  = (u & 0x007F007F) | 0x43004300 -> (128 + (b0 & 0x7F), 128 + (b1 & 0x7F))
//   bias = (u & 0x00800080) | 0x43004300 -> (b0<0 ? 256.0 : 128.0, b1<0 ? 256.0 : 128.0)
//   mag - bias = exact signed int8 in [-128, +127] (0 I2F/F2FP, pure LOP3 + HSUB2.BF16!).
__device__ __forceinline__ uint32_t df_i8x2_in_lo16_to_bf16x2(uint32_t u) {
    uint32_t mag, bias;
    asm("lop3.b32 %0, %1, 0x007F007F, 0x43004300, 0xEA;\n" : "=r"(mag) : "r"(u));
    asm("lop3.b32 %0, %1, 0x00800080, 0x43004300, 0xEA;\n" : "=r"(bias) : "r"(u));
    const __nv_bfloat162 r = __hsub2(
        *reinterpret_cast<const __nv_bfloat162*>(&mag),
        *reinterpret_cast<const __nv_bfloat162*>(&bias));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// Exact lossless unpack of 4 signed int8_t bytes packed in u32 -> two BF16x2 u32 words.
// Every integer in [-128, 127] is 100% bit-exact in BF16 (zero I2F, zero rounding error).
__device__ __forceinline__ void df_unpack_i8x4_to_bf16x4(
    uint32_t packed, uint32_t& out_lo, uint32_t& out_hi) {
    const uint32_t lo = __byte_perm(packed, 0u, 0x4140u);
    const uint32_t hi = __byte_perm(packed, 0u, 0x4342u);
    out_lo = df_i8x2_in_lo16_to_bf16x2(lo);
    out_hi = df_i8x2_in_lo16_to_bf16x2(hi);
}

// Interleaved 4-INT8 unpack + 1x m16n8k16 HMMA (cuts live BF16+FP32 unpack temps from 24 -> 6 regs,
// dropping <16> from REG:102 -> <=80 for 3 CTAs/SM and <8> from REG:80 -> <=64!).
__device__ __forceinline__ void df_mma4_i8_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0a, uint4 x0b, uint4 x1a, uint4 x1b,
    uint4 i8) {
    uint32_t b0, b1;
    df_unpack_i8x4_to_bf16x4(i8.x, b0, b1);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.x, x1a.x, x0a.y, x1a.y, b0, b1);
    df_unpack_i8x4_to_bf16x4(i8.y, b0, b1);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.z, x1a.z, x0a.w, x1a.w, b0, b1);
    df_unpack_i8x4_to_bf16x4(i8.z, b0, b1);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.x, x1b.x, x0b.y, x1b.y, b0, b1);
    df_unpack_i8x4_to_bf16x4(i8.w, b0, b1);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.z, x1b.z, x0b.w, x1b.w, b0, b1);
}

__device__ __forceinline__ void df_mma4_i8_m8_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0a, uint4 x0b,
    uint4 i8) {
    uint32_t b0, b1;
    df_unpack_i8x4_to_bf16x4(i8.x, b0, b1);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.x, 0u, x0a.y, 0u, b0, b1);
    df_unpack_i8x4_to_bf16x4(i8.y, b0, b1);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.z, 0u, x0a.w, 0u, b0, b1);
    df_unpack_i8x4_to_bf16x4(i8.z, b0, b1);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.x, 0u, x0b.y, 0u, b0, b1);
    df_unpack_i8x4_to_bf16x4(i8.w, b0, b1);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.z, 0u, x0b.w, 0u, b0, b1);
}

__device__ __forceinline__ bool df_better_tok(float av, int32_t ai, float bv, int32_t bi) {
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void df_warp_merge_top32_reg(
    float& best_v, int32_t& best_id, float cand_v, int32_t cand_id, int lane) {
    #pragma unroll
    for (int stage = 0; stage < 5; ++stage) {
        const int size = 1 << (stage + 1);
        const bool desc = ((lane & size) != 0) && (stage < 4);
        #pragma unroll
        for (int sub = stage; sub >= 0; --sub) {
            const int mask = 1 << sub;
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, cand_v, mask);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, cand_id, mask);
            const bool lane_hi = (lane & mask) != 0;
            const bool want_better = (lane_hi != desc);
            const bool o_better = df_better_tok(ov, oi, cand_v, cand_id);
            if (want_better ? o_better : !o_better) {
                cand_v = ov;
                cand_id = oi;
            }
        }
    }
    if (df_better_tok(cand_v, cand_id, best_v, best_id)) {
        best_v = cand_v;
        best_id = cand_id;
    }
    #pragma unroll
    for (int sub = 4; sub >= 0; --sub) {
        const int mask = 1 << sub;
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, mask);
        const bool lane_hi = (lane & mask) != 0;
        const bool o_better = df_better_tok(ov, oi, best_v, best_id);
        if (lane_hi ? !o_better : o_better) {
            best_v = ov;
            best_id = oi;
        }
    }
}

__device__ __forceinline__ bool df_better_tok_keyed(
    float av, int32_t ai, int32_t ak, float bv, int32_t bi, int32_t bk) {
    if (av != bv) return av > bv;
    if (ai != bi) return ai < bi;
    return ak < bk;
}

__device__ __forceinline__ void df_warp_merge_top32_keyed_reg(
    float& best_v, int32_t& best_id, int32_t& best_k,
    float cand_v, int32_t cand_id, int32_t cand_k, int lane) {
    #pragma unroll
    for (int stage = 0; stage < 5; ++stage) {
        const int size = 1 << (stage + 1);
        const bool desc = ((lane & size) != 0) && (stage < 4);
        #pragma unroll
        for (int sub = stage; sub >= 0; --sub) {
            const int mask = 1 << sub;
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, cand_v, mask);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, cand_id, mask);
            const int32_t ok = __shfl_xor_sync(0xFFFFFFFFu, cand_k, mask);
            const bool lane_hi = (lane & mask) != 0;
            const bool want_better = (lane_hi != desc);
            const bool o_better = df_better_tok_keyed(ov, oi, ok, cand_v, cand_id, cand_k);
            if (want_better ? o_better : !o_better) {
                cand_v = ov;
                cand_id = oi;
                cand_k = ok;
            }
        }
    }
    if (df_better_tok_keyed(cand_v, cand_id, cand_k, best_v, best_id, best_k)) {
        best_v = cand_v;
        best_id = cand_id;
        best_k = cand_k;
    }
    #pragma unroll
    for (int sub = 4; sub >= 0; --sub) {
        const int mask = 1 << sub;
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, mask);
        const int32_t ok = __shfl_xor_sync(0xFFFFFFFFu, best_k, mask);
        const bool lane_hi = (lane & mask) != 0;
        const bool o_better = df_better_tok_keyed(ov, oi, ok, best_v, best_id, best_k);
        if (lane_hi ? !o_better : o_better) {
            best_v = ov;
            best_id = oi;
            best_k = ok;
        }
    }
}

// 4-shuffle exact half-warp merge of two ALREADY-SORTED descending Top-16 lists A[0..15] and B[0..15].
// Precondition: across each 16-lane half-warp (lane16 = lane & 15, all 32 warp lanes active),
// (bv, bi) = A[lane16] and (ov, oi) = B[15 - lane16].
// Output: (bv, bi) = exact sorted descending Top-16 of A U B in 4 XOR-shuffles (5x fewer than full sort!).
__device__ __forceinline__ void df_halfwarp_merge_sorted16(
    float& bv, int32_t& bi, float ov, int32_t oi, int lane16) {
    if (df_better_tok(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
    }
    #pragma unroll
    for (int sub = 3; sub >= 0; --sub) {
        const int mask = 1 << sub;
        const float pv = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
        const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
        const bool lane_hi = (lane16 & mask) != 0;
        const bool p_better = df_better_tok(pv, pi, bv, bi);
        if (lane_hi ? !p_better : p_better) {
            bv = pv;
            bi = pi;
        }
    }
}

__device__ __forceinline__ void df_halfwarp_merge_sorted16_keyed(
    float& bv, int32_t& bi, int32_t& bk, float ov, int32_t oi, int32_t ok, int lane16) {
    if (df_better_tok_keyed(ov, oi, ok, bv, bi, bk)) {
        bv = ov;
        bi = oi;
        bk = ok;
    }
    #pragma unroll
    for (int sub = 3; sub >= 0; --sub) {
        const int mask = 1 << sub;
        const float pv = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
        const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
        const int32_t pk = __shfl_xor_sync(0xFFFFFFFFu, bk, mask);
        const bool lane_hi = (lane16 & mask) != 0;
        const bool p_better = df_better_tok_keyed(pv, pi, pk, bv, bi, bk);
        if (lane_hi ? !p_better : p_better) {
            bv = pv;
            bi = pi;
            bk = pk;
        }
    }
}

// ----------------------------------------------------------------------------
// 0. One-time W8A16 per-row symmetric INT8 quantization of target_lm_head [N, 2048]
//    Grid: (N + 7) / 8, Block: 256 (8 warps, 1 warp/row). Pure FP32 row scales, ZERO E8M0.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash2_quantize_lm_head_w8_kernel(
    const __nv_bfloat16* __restrict__ w_bf16, // [N, 2048]
    int8_t* __restrict__ out_w8,              // [N, 2048]
    float* __restrict__ out_scales,           // [N]
    int n) {
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 8 + warp_id;
    if (row >= n) return;

    const uint4* src = reinterpret_cast<const uint4*>(
        w_bf16 + static_cast<size_t>(row) * kDFlash2HiddenSize);
    uint2* dst = reinterpret_cast<uint2*>(
        out_w8 + static_cast<size_t>(row) * kDFlash2HiddenSize);

    // 2048 BF16 / 8 per uint4 = 256 uint4s; 32 lanes -> 8 uint4s/lane.
    float amax = 0.0f;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const uint4 v = src[step * 32 + lane];
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            amax = fmaxf(amax, fabsf(__bfloat162float(b[i])));
        }
    }
    amax = dflash2_warp_max(amax);

    const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) {
        out_scales[row] = scale;
    }

    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const uint4 v = src[step * 32 + lane];
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
        uint32_t w0 = 0u, w1 = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q0 = __float2int_rn(fminf(fmaxf(__bfloat162float(b[i]) * inv_s, -127.0f), 127.0f));
            const int q1 = __float2int_rn(fminf(fmaxf(__bfloat162float(b[i + 4]) * inv_s, -127.0f), 127.0f));
            w0 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) << (i * 8);
            w1 |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << (i * 8);
        }
        dst[step * 32 + lane] = make_uint2(w0, w1);
    }
}

// ----------------------------------------------------------------------------
// Draft W8A16 Top-16. Reuse one pass over the packed weights for up to 32
// proposal rows. The 8/16-row kernels use three CTAs per SM, the wider ones
// use two. Scale once after the FP32 reduction and rank BF16-rounded scores.
// ----------------------------------------------------------------------------
template <int kMTile>
__global__ __launch_bounds__(256, (kMTile >= 24) ? 2 : 3) void dflash2_lm_head_topk_w8_tc_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,      // [m, 2048] BF16, 32B aligned
    const int8_t* __restrict__ w_i8,          // [n, 2048] INT8, 32B aligned
    const float* __restrict__ w_scales,       // [n] FP32
    float* __restrict__ partial_vals,         // [m, gridDim.x, 16]
    int32_t* __restrict__ partial_ids,        // [m, gridDim.x, 16]
    int m,
    int n) {
    static_assert(kMTile == 8 || kMTile == 16 || kMTile == 24 || kMTile == 32);
    constexpr int kWarps = 8;
    constexpr int kTopK = static_cast<int>(kDFlash2SelectorTopK); // 16
    constexpr int kSmemStride = 88; // [0..15]=running top-16, [16..79]=64 new cands, +8 pad (88%32=24 -> 2-way max)
    constexpr int kVecX = static_cast<int>(kDFlash2HiddenSize / 8u);   // 256 uint4s of BF16
    constexpr int kVecW = static_cast<int>(kDFlash2HiddenSize / 16u);  // 128 uint4s of INT8

    __shared__ float s_val[kMTile][kSmemStride];
    __shared__ int32_t s_id[kMTile][kSmemStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    // Tiles above 16 rows use a second pass to initialize the running Top-16.
    #pragma unroll
    for (int offset = 0; offset < kMTile * kTopK; offset += 256) {
        if (tid + offset >= m * kTopK) continue;
        const int rm = (tid + offset) >> 4;
        const int c = tid & 15;
        s_val[rm][c] = -INFINITY;
        s_id[rm][c] = n;
    }

    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_i8);
    const int blk_n0 = static_cast<int>(blockIdx.x) * 64;
    const int blk_stride = static_cast<int>(gridDim.x) * 64;

    // Pre-ACQBULK prefetch of immutable first-iteration w_scales + first 32B w_i8 chunk!
    float sc0_pref = 0.0f;
    float sc1_pref = 0.0f;
    uint4 i8a_pref = make_uint4(0u, 0u, 0u, 0u);
    uint4 i8b_pref = make_uint4(0u, 0u, 0u, 0u);
    if (blk_n0 < n) {
        const int n_base0 = blk_n0 + warp_id * 8;
        const int col0 = n_base0 + 2 * t;
        const int col1 = col0 + 1;
        sc0_pref = (col0 < n) ? w_scales[col0] : 0.0f;
        sc1_pref = (col1 < n) ? w_scales[col1] : 0.0f;
        if (n_base0 < n) {
            const int r0 = n_base0 + g;
            const uint4* __restrict__ w_row0 =
                w_base + static_cast<int64_t>(r0 < n ? r0 : (n - 1)) * kVecW;
            df_ld_na_ef_128b_v8(w_row0 + t * 2, i8a_pref, i8b_pref);
        }
    }
    __syncthreads();

    // Wait for preceding final RMSNorm / pred_hidden extraction before reading X.
    cudaGridDependencySynchronize();

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const bool valid_m0 = (g < m);
    const bool valid_m1 = (kMTile >= 16) && (g + 8 < m);
    const uint4* __restrict__ x0_row = valid_m0 ? (x_base + static_cast<int64_t>(g) * kVecX) : x_base;
    const uint4* __restrict__ x1_row = valid_m1 ? (x_base + static_cast<int64_t>(g + 8) * kVecX) : x_base;

    const bool valid_m2 = (kMTile >= 24) && (g + 16 < m);
    const uint4* __restrict__ x2_row = valid_m2 ? (x_base + static_cast<int64_t>(g + 16) * kVecX) : x_base;
    const bool valid_m3 = (kMTile == 32) && (g + 24 < m);
    const uint4* __restrict__ x3_row = valid_m3 ? (x_base + static_cast<int64_t>(g + 24) * kVecX) : x_base;

    for (int blk_n = blk_n0; blk_n < n; blk_n += blk_stride) {
        const int n_base = blk_n + warp_id * 8;
        const int local_col0 = warp_id * 8 + 2 * t;
        const int col0 = n_base + 2 * t;
        const int col1 = col0 + 1;
        const float sc0 = (blk_n == blk_n0) ? sc0_pref : ((col0 < n) ? w_scales[col0] : 0.0f);
        const float sc1 = (blk_n == blk_n0) ? sc1_pref : ((col1 < n) ? w_scales[col1] : 0.0f);

        float c0 = 0.0f;
        float c1 = 0.0f;
        float c2 = 0.0f;
        float c3 = 0.0f;
        float c4 = 0.0f;
        float c5 = 0.0f;
        float c6 = 0.0f;
        float c7 = 0.0f;
        if (n_base < n) {
            const int r = n_base + g;
            const uint4* __restrict__ w_row =
                w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * kVecW;

            // Each 64-K step loads the packed weights once. The second MMA
            // chain matches the original tail launch (8 or 16 rows), with
            // independent FP32 accumulators and identical K order.
            auto accumulate = [&](int xv, uint4 i8) {
                uint4 x0a, x0b;
                df_ld_el_v8(x0_row + xv, x0a, x0b);
                if constexpr (kMTile == 8) {
                    df_mma4_i8_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, i8);
                } else {
                    uint4 x1a, x1b;
                    df_ld_el_v8(x1_row + xv, x1a, x1b);
                    df_mma4_i8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, i8);
                }
                if constexpr (kMTile >= 24) {
                    uint4 x2a, x2b;
                    df_ld_el_v8(x2_row + xv, x2a, x2b);
                    if constexpr (kMTile == 24) {
                        df_mma4_i8_m8_v8_bf16_f32(c4, c5, c6, c7, x2a, x2b, i8);
                    } else {
                        uint4 x3a, x3b;
                        df_ld_el_v8(x3_row + xv, x3a, x3b);
                        df_mma4_i8_v8_bf16_f32(c4, c5, c6, c7, x2a, x2b, x3a, x3b, i8);
                    }
                }
            };
            // Software-pipelined 16x128-K loop, with the last step peeled.
            uint4 i8a, i8b;
            if (blk_n == blk_n0) {
                i8a = i8a_pref;
                i8b = i8b_pref;
            } else {
                df_ld_na_ef_128b_v8(w_row + t * 2, i8a, i8b);
            }
            #pragma unroll 1
            for (int iter = 0; iter < 15; ++iter) {
                uint4 next_i8a, next_i8b;
                df_ld_na_ef_128b_v8(w_row + (iter + 1) * 8 + t * 2, next_i8a, next_i8b);
                const int xv = iter * 16 + t * 4;
                accumulate(xv, i8a);
                accumulate(xv + 2, i8b);
                i8a = next_i8a;
                i8b = next_i8b;
            }
            {
                const int xv = 15 * 16 + t * 4;
                accumulate(xv, i8a);
                accumulate(xv + 2, i8b);
            }
        }

        if (valid_m0) {
            s_val[g][16 + local_col0] =
                (col0 < n) ? __bfloat162float(__float2bfloat16_rn(c0 * sc0)) : -INFINITY;
            s_id[g][16 + local_col0] = (col0 < n) ? col0 : n;
            s_val[g][16 + local_col0 + 1] =
                (col1 < n) ? __bfloat162float(__float2bfloat16_rn(c1 * sc1)) : -INFINITY;
            s_id[g][16 + local_col0 + 1] = (col1 < n) ? col1 : n;
        }
        if constexpr (kMTile >= 16) {
            if (valid_m1) {
                s_val[g + 8][16 + local_col0] =
                    (col0 < n) ? __bfloat162float(__float2bfloat16_rn(c2 * sc0)) : -INFINITY;
                s_id[g + 8][16 + local_col0] = (col0 < n) ? col0 : n;
                s_val[g + 8][16 + local_col0 + 1] =
                    (col1 < n) ? __bfloat162float(__float2bfloat16_rn(c3 * sc1)) : -INFINITY;
                s_id[g + 8][16 + local_col0 + 1] = (col1 < n) ? col1 : n;
            }
        }
        if constexpr (kMTile >= 24) {
            if (valid_m2) {
                s_val[g + 16][16 + local_col0] =
                    (col0 < n) ? __bfloat162float(__float2bfloat16_rn(c4 * sc0)) : -INFINITY;
                s_id[g + 16][16 + local_col0] = (col0 < n) ? col0 : n;
                s_val[g + 16][16 + local_col0 + 1] =
                    (col1 < n) ? __bfloat162float(__float2bfloat16_rn(c5 * sc1)) : -INFINITY;
                s_id[g + 16][16 + local_col0 + 1] = (col1 < n) ? col1 : n;
            }
        }
        if constexpr (kMTile == 32) {
            if (valid_m3) {
                s_val[g + 24][16 + local_col0] =
                    (col0 < n) ? __bfloat162float(__float2bfloat16_rn(c6 * sc0)) : -INFINITY;
                s_id[g + 24][16 + local_col0] = (col0 < n) ? col0 : n;
                s_val[g + 24][16 + local_col0 + 1] =
                    (col1 < n) ? __bfloat162float(__float2bfloat16_rn(c7 * sc1)) : -INFINITY;
                s_id[g + 24][16 + local_col0 + 1] = (col1 < n) ? col1 : n;
            }
        }
        __syncthreads();

        // Register-only warp Top-16 merge (0 SMEM bitonic sort!) with per-half fast-reject.
        for (int rm = warp_id; rm < m; rm += kWarps) {
            const float kth_v = s_val[rm][kTopK - 1];
            const int32_t kth_id = s_id[rm][kTopK - 1];
            const float v0 = s_val[rm][16 + lane];
            const int32_t id0 = s_id[rm][16 + lane];
            const float v1 = s_val[rm][48 + lane];
            const int32_t id1 = s_id[rm][48 + lane];
            const bool any0 = __any_sync(0xFFFFFFFFu, df_better_tok(v0, id0, kth_v, kth_id));
            const bool any1 = __any_sync(0xFFFFFFFFu, df_better_tok(v1, id1, kth_v, kth_id));
            if (any0 || any1) {
                float best_v = (lane < kTopK) ? s_val[rm][lane] : -INFINITY;
                int32_t best_id = (lane < kTopK) ? s_id[rm][lane] : n;
                if (any0) {
                    df_warp_merge_top32_reg(best_v, best_id, v0, id0, lane);
                }
                if (any1) {
                    const float cur_v = __shfl_sync(0xFFFFFFFFu, best_v, kTopK - 1);
                    const int32_t cur_id = __shfl_sync(0xFFFFFFFFu, best_id, kTopK - 1);
                    if (__any_sync(0xFFFFFFFFu, df_better_tok(v1, id1, cur_v, cur_id))) {
                        df_warp_merge_top32_reg(best_v, best_id, v1, id1, lane);
                    }
                }
                if (lane < kTopK) {
                    s_val[rm][lane] = best_v;
                    s_id[rm][lane] = best_id;
                }
            }
        }
        __syncthreads();
    }

    // 提前触发第二步归约核函数启动；第二步的 ACQBULK 会等待下面所有局部结果写回完成。
    cudaTriggerProgrammaticLaunchCompletion();

    // Coalesced partial scatter in the same layout as the running Top-16.
    #pragma unroll
    for (int offset = 0; offset < kMTile * kTopK; offset += 256) {
        if (tid + offset >= m * kTopK) continue;
        const int rm = (tid + offset) >> 4;
        const int c = tid & 15;
        const size_t out_idx =
            (static_cast<size_t>(rm) * gridDim.x + blockIdx.x) * kTopK + static_cast<size_t>(c);
        partial_vals[out_idx] = s_val[rm][c];
        partial_ids[out_idx] = s_id[rm][c];
    }
}

#include "engine/models/qwen4/dflash2_w4_lmhead.cuh"

// 第二步归约：在 B = num_partials / 16 个已排序的第一步分块上，执行精确的 4 屏障两步
// 块最大值 Top-16 归约与 4 次 shuffle 半线程束双调有序合并（512 线程 = 16 个线程束，
// 核函数提前启动衔接）。
// 数学不变量：由于第一步每个分块的 16 个候选已按 df_better_tok 降序排列，
// 全局 Top-16 必然完全落在块最大值 P[b, 0] 最大的 16 个分块中。
//   子步 1：16 个线程束扫描 P[b, 0]（B=564 时 14/16 个线程束仅迭代 1 次，首轮直接做 15 步纯双调排序）
//           -> 4 次 shuffle 半线程束合并 16->8->4（4 个线程束）和 4->2->1（0 号线程束）。
//   子步 2：4 个线程束（8 个半线程束）读取 <=16 个有序分块 -> 18 次 shuffle 完成 16->8->4 与 4->2->1。
__global__ __launch_bounds__(512, 1) void dflash2_lm_head_topk16_stage2_kernel(
    const float* __restrict__ partial_vals, // [m, num_partials]
    const int32_t* __restrict__ partial_ids,
    float* __restrict__ out_vals,           // [m, 16]
    int32_t* __restrict__ out_ids,          // [m, 16]
    int m,
    int num_partials) {
    constexpr int kTopK = static_cast<int>(kDFlash2SelectorTopK); // 16
    constexpr int kWarps = 16;
    const int rm = static_cast<int>(blockIdx.x);
    if (rm >= m) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    cudaGridDependencySynchronize();

    const int tid = static_cast<int>(threadIdx.x); // 0..511
    const int warp_id = tid >> 5;                  // 0..15
    const int lane = tid & 31;                     // 0..31
    const int hw = lane >> 4;                      // 0..1
    const int lane16 = lane & 15;                  // 0..15
    const float* __restrict__ pv = partial_vals + static_cast<size_t>(rm) * num_partials;
    const int32_t* __restrict__ pi = partial_ids + static_cast<size_t>(rm) * num_partials;
    const int num_blocks = num_partials >> 4;

    __shared__ float s_bv[kWarps][kTopK];
    __shared__ int32_t s_bi[kWarps][kTopK];
    __shared__ int32_t s_bk[kWarps][kTopK];
    __shared__ int32_t s_top_blk[kTopK];

    // 子步 1 首轮：纯 32 元素降序双调排序（15 步，跳过多余合并）。
    const int b0 = warp_id * 32 + lane;
    float best_v = (b0 < num_blocks) ? pv[static_cast<size_t>(b0) * kTopK] : -INFINITY;
    int32_t best_id = (b0 < num_blocks) ? pi[static_cast<size_t>(b0) * kTopK] : 0x7FFFFFFF;
    int32_t best_blk = (b0 < num_blocks) ? b0 : 0x7FFFFFFF;
    if (warp_id * 32 < num_blocks) {
        #pragma unroll
        for (int stage = 0; stage < 5; ++stage) {
            const int size = 1 << (stage + 1);
            const bool asc = ((lane & size) != 0) && (stage < 4);
            #pragma unroll
            for (int sub = stage; sub >= 0; --sub) {
                const int mask = 1 << sub;
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, mask);
                const int32_t ok = __shfl_xor_sync(0xFFFFFFFFu, best_blk, mask);
                const bool lane_hi = (lane & mask) != 0;
                const bool want_better = (lane_hi == asc);
                const bool o_better = df_better_tok_keyed(ov, oi, ok, best_v, best_id, best_blk);
                if (want_better ? o_better : !o_better) {
                    best_v = ov;
                    best_id = oi;
                    best_blk = ok;
                }
            }
        }
    }
    if (lane >= kTopK) {
        best_v = -INFINITY;
        best_id = 0x7FFFFFFF;
        best_blk = 0x7FFFFFFF;
    }

    // Remaining passes (for B=564, only warps 0..1 run 1 extra pass!).
    #pragma unroll 1
    for (int base = (warp_id + kWarps) * 32; base < num_blocks; base += kWarps * 32) {
        const int b = base + lane;
        const float cv = (b < num_blocks) ? pv[static_cast<size_t>(b) * kTopK] : -INFINITY;
        const int32_t ci = (b < num_blocks) ? pi[static_cast<size_t>(b) * kTopK] : 0x7FFFFFFF;
        const int32_t ck = (b < num_blocks) ? b : 0x7FFFFFFF;
        const float kth_v = __shfl_sync(0xFFFFFFFFu, best_v, kTopK - 1);
        const int32_t kth_id = __shfl_sync(0xFFFFFFFFu, best_id, kTopK - 1);
        const int32_t kth_k = __shfl_sync(0xFFFFFFFFu, best_blk, kTopK - 1);
        if (__any_sync(0xFFFFFFFFu, df_better_tok_keyed(cv, ci, ck, kth_v, kth_id, kth_k))) {
            df_warp_merge_top32_keyed_reg(best_v, best_id, best_blk, cv, ci, ck, lane);
        }
    }
    if (lane < kTopK) {
        s_bv[warp_id][lane] = best_v;
        s_bi[warp_id][lane] = best_id;
        s_bk[warp_id][lane] = best_blk;
    }
    __syncthreads();

    // Level 1a: Warps 0..3 (8 half-warps) merge 16 -> 8 -> 4 in 9 shuffles (0 inner barrier!).
    // Each warp overwrites only its own first input list. Writing consecutive
    // rows here could clobber lists 1..3 while warp 0 is still reading them.
    if (warp_id < 4) {
        const int pair = warp_id * 2 + hw;
        const int wa = pair * 2;
        const int wb = wa + 1;
        const int rev = 15 - lane16;
        float av = s_bv[wa][lane16];
        int32_t ai = s_bi[wa][lane16];
        int32_t ak = s_bk[wa][lane16];
        df_halfwarp_merge_sorted16_keyed(
            av, ai, ak, s_bv[wb][rev], s_bi[wb][rev], s_bk[wb][rev], lane16);
        const float ov = __shfl_sync(0xFFFFFFFFu, av, 31 - lane);
        const int32_t oi = __shfl_sync(0xFFFFFFFFu, ai, 31 - lane);
        const int32_t ok = __shfl_sync(0xFFFFFFFFu, ak, 31 - lane);
        df_halfwarp_merge_sorted16_keyed(av, ai, ak, ov, oi, ok, lane16);
        if (lane < kTopK) {
            s_bv[4 * warp_id][lane] = av;
            s_bi[4 * warp_id][lane] = ai;
            s_bk[4 * warp_id][lane] = ak;
        }
    }
    __syncthreads();

    // Level 1b: Warp 0 (2 half-warps) merges 4 -> 2 -> 1 in 9 shuffles -> writes Top-16 block IDs.
    if (warp_id == 0) {
        const int wa = hw * 8;
        const int wb = wa + 4;
        const int rev = 15 - lane16;
        float av = s_bv[wa][lane16];
        int32_t ai = s_bi[wa][lane16];
        int32_t ak = s_bk[wa][lane16];
        df_halfwarp_merge_sorted16_keyed(
            av, ai, ak, s_bv[wb][rev], s_bi[wb][rev], s_bk[wb][rev], lane16);
        const float ov = __shfl_sync(0xFFFFFFFFu, av, 31 - lane);
        const int32_t oi = __shfl_sync(0xFFFFFFFFu, ai, 31 - lane);
        const int32_t ok = __shfl_sync(0xFFFFFFFFu, ak, 31 - lane);
        df_halfwarp_merge_sorted16_keyed(av, ai, ak, ov, oi, ok, lane16);
        if (lane < kTopK) {
            s_top_blk[lane] = (ak < num_blocks) ? ak : -1;
        }
    }
    __syncthreads();

    // Step 2a: Warps 0..3 (8 half-warps) load all 16 winning blocks (already sorted!)
    // and merge 16 -> 8 -> 4 in 9 shuffles (0 inner barrier!).
    if (warp_id < 4) {
        const int pair = warp_id * 2 + hw;
        const int ba = s_top_blk[pair * 2];
        const int bb = s_top_blk[pair * 2 + 1];
        const int rev = 15 - lane16;
        float av = -INFINITY;
        int32_t ai = 0x7FFFFFFF;
        if (ba >= 0) {
            const size_t idx = static_cast<size_t>(ba) * kTopK + static_cast<size_t>(lane16);
            av = pv[idx];
            ai = pi[idx];
        }
        float bv = -INFINITY;
        int32_t bi = 0x7FFFFFFF;
        if (bb >= 0) {
            const size_t idx = static_cast<size_t>(bb) * kTopK + static_cast<size_t>(rev);
            bv = pv[idx];
            bi = pi[idx];
        }
        df_halfwarp_merge_sorted16(av, ai, bv, bi, lane16);
        const float ov = __shfl_sync(0xFFFFFFFFu, av, 31 - lane);
        const int32_t oi = __shfl_sync(0xFFFFFFFFu, ai, 31 - lane);
        df_halfwarp_merge_sorted16(av, ai, ov, oi, lane16);
        if (lane < kTopK) {
            s_bv[warp_id][lane] = av;
            s_bi[warp_id][lane] = ai;
        }
    }
    __syncthreads();

    // Step 2b: Warp 0 (2 half-warps) merges 4 -> 2 -> 1 in 9 shuffles -> writes final Top-16!
    if (warp_id == 0) {
        const int wa = hw * 2;
        const int wb = wa + 1;
        const int rev = 15 - lane16;
        float av = s_bv[wa][lane16];
        int32_t ai = s_bi[wa][lane16];
        df_halfwarp_merge_sorted16(av, ai, s_bv[wb][rev], s_bi[wb][rev], lane16);
        const float ov = __shfl_sync(0xFFFFFFFFu, av, 31 - lane);
        const int32_t oi = __shfl_sync(0xFFFFFFFFu, ai, 31 - lane);
        df_halfwarp_merge_sorted16(av, ai, ov, oi, lane16);
        if (lane < kTopK) {
            out_vals[static_cast<size_t>(rm) * kTopK + lane] = av;
            out_ids[static_cast<size_t>(rm) * kTopK + lane] = ai;
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 1. Capture layer helper: copies block_in [M, 2048] -> target_aux [M, 10240]
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash2_capture_layer_kernel(
    const __nv_bfloat16* __restrict__ block_in,
    __nv_bfloat16* __restrict__ target_aux,
    int num_tokens,
    int capture_slot) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_tokens) return;
    const int tid = static_cast<int>(threadIdx.x); // 256 threads * 8 BF16 = 2048
    const uint4* src = reinterpret_cast<const uint4*>(
        block_in + static_cast<size_t>(row) * kDFlash2HiddenSize);
    uint4* dst = reinterpret_cast<uint4*>(
        target_aux + static_cast<size_t>(row) * kDFlash2TargetFeatureDim +
        static_cast<size_t>(capture_slot) * kDFlash2HiddenSize);
    dst[tid] = src[tid];
}

// ----------------------------------------------------------------------------
// 2. 标准 RMSNorm（维度 2048，use_gemma_norm = false，支持原地写入与核函数提前启动）
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash2_rms_norm_2048_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int num_rows,
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_rows) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Prefetch immutable norm weight before waiting on producer kernel.
    const uint4 w_vec = reinterpret_cast<const uint4*>(weight)[tid];
    cudaGridDependencySynchronize();

    const uint4 x_vec = reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(row) * kDFlash2HiddenSize)[tid];

    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&x_vec);
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&w_vec);

    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        xf[i] = __bfloat162float(xb[i]);
        sq = fmaf(xf[i], xf[i], sq);
    }

    sq = dflash2_warp_sum(sq);
    __shared__ float s_warp_sq[8];
    if (lane == 0) s_warp_sq[warp_id] = sq;
    __syncthreads();

    const float tot_sq = (s_warp_sq[0] + s_warp_sq[1]) + (s_warp_sq[2] + s_warp_sq[3]) +
                         (s_warp_sq[4] + s_warp_sq[5]) + (s_warp_sq[6] + s_warp_sq[7]);
    const float rstd = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);
    cudaTriggerProgrammaticLaunchCompletion();

    uint4 out_vec;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_vec);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16_rn(xf[i] * rstd * __bfloat162float(wb[i]));
    }
    reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * kDFlash2HiddenSize)[tid] = out_vec;
}

// The five projections read the same normalized rows. Keep each original
// K reduction and use a separate grid dimension for the non-contiguous weights.
struct DFlash2KvPtrs {
    const __nv_bfloat16* p[kDFlash2NumLayers];
};
static_assert(kDFlash2HiddenSize == 2048 && kDFlash2KvFusedRows == 512);

// Match gemv_bf16_coop_row_v8_kernel<Rows, 4, true, true, true>.
// Each thread consumes exactly 16 values. Only M=1 uses even/odd chains.
template<int Rows>
__global__ __launch_bounds__(128, 4) void dflash2_context_kv_scalar_kernel(
    const __nv_bfloat16* __restrict__ x, const __grid_constant__ DFlash2KvPtrs w,
    __nv_bfloat16* __restrict__ y) {
    const int col = blockIdx.x;
    const int l = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float sums[Rows][4];

    uint4 wa, wb;
    df_ld_na_ef_v8(w.p[l] + col * 2048 + tid * 16, wa, wb);
    cudaGridDependencySynchronize();
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        uint4 xa, xb;
        df_ld_el_v8(x + r * 2048 + tid * 16, xa, xb);
        float a = 0.f, b = 0.f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const auto* xp = reinterpret_cast<const __nv_bfloat162*>(h ? &xb : &xa);
            const auto* wp = reinterpret_cast<const __nv_bfloat162*>(h ? &wb : &wa);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(xp[j]);
                const float2 wf = __bfloat1622float2(wp[j]);
                a = fmaf(xf.x, wf.x, a);
                if constexpr (Rows == 1) b = fmaf(xf.y, wf.y, b);
                else a = fmaf(xf.y, wf.y, a);
            }
        }
        if constexpr (Rows == 1) a += b;
        a = dflash2_warp_sum(a);
        if (!(tid & 31)) sums[r][tid >> 5] = a;
    }
    cudaTriggerProgrammaticLaunchCompletion();
    __syncthreads();
    if (tid < Rows) {
        const float sum = sums[tid][0] + sums[tid][1] + sums[tid][2] + sums[tid][3];
        y[(l * Rows + tid) * 512 + col] = __float2bfloat16_rn(sum);
    }
}

// The N=512 TC plans always have 16 K warps. Both K passes use the
// same warp assignments as in gemm.cu, including the second 16-row tile.
template<int Rows>
__global__ __launch_bounds__(512, 2) void dflash2_context_kv_tc_kernel(
    const __nv_bfloat16* __restrict__ x, const __grid_constant__ DFlash2KvPtrs w,
    __nv_bfloat16* __restrict__ y, int m) {
    const int col = blockIdx.x * 8;
    const int l = blockIdx.y;
    const int tid = threadIdx.x;
    const int wk = tid >> 5, g = (tid >> 2) & 7, t = tid & 3;
    const int k = wk * 64 + t * 16;
    const auto* weight = w.p[l] + (col + g) * 2048 + k;
    uint4 wa, wb, wc, wd;
    df_ld_na_ef_v8(weight, wa, wb);
    df_ld_na_ef_v8(weight + 1024, wc, wd);
    cudaGridDependencySynchronize();

    __shared__ float2 sums[16][Rows * 4];
    #pragma unroll
    for (int r = 0; r < Rows; r += 16) {
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const auto* xp = x + k + pass * 1024;
            uint4 xa{}, xb{}, xc{}, xd{};
            if (r + g < m) df_ld_el_v8(xp + (r + g) * 2048, xa, xb);
            if (r + g + 8 < m) df_ld_el_v8(xp + (r + g + 8) * 2048, xc, xd);
            df_mma4_v8_bf16_f32(c0, c1, c2, c3, xa, xb, xc, xd,
                                 pass ? wc : wa, pass ? wd : wb);
        }
        sums[wk][(r + g) * 4 + t] = make_float2(c0, c1);
        if constexpr (Rows > 8) sums[wk][(r + g + 8) * 4 + t] = make_float2(c2, c3);
    }
    cudaTriggerProgrammaticLaunchCompletion();
    __syncthreads();
    if (tid < 4 * m) {
        float2 sum = sums[0][tid];
        #pragma unroll
        for (int i = 1; i < 16; ++i) {
            sum.x += sums[i][tid].x;
            sum.y += sums[i][tid].y;
        }
        auto* out = y + (l * m + (tid >> 2)) * 512 + col + 2 * t;
        *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(sum.x, sum.y);
    }
}

template<class Kernel, class... Args>
void dflash2_context_kv_layers(
    const std::array<DFlash2LayerDeviceWeights, kDFlash2NumLayers>& layers,
    const __nv_bfloat16* x, __nv_bfloat16* single, int m, void* ws, size_t bytes,
    cublasHandle_t blas, cudaStream_t stream, Kernel epilogue, Args... args) {
    DFlash2KvPtrs weights{}, norms{};
    for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
        weights.p[l] = layers[l].kv_proj;
        norms.p[l] = layers[l].k_norm;
    }
    // FC scratch is dead after RMSNorm. Both the eager and precommit
    // pools have room for [5, 32, 512] BF16 (160 KiB), independently.
    constexpr size_t grouped_bytes = 32 * kDFlash2PrecommitKvPerTokenElems * sizeof(__nv_bfloat16);
    static_assert(grouped_bytes <= kDFlash2GemmWorkspaceBytes &&
                  grouped_bytes <= kDFlash2PrecommitGemmWsBytes);
    if (m <= 32 && ws && bytes >= grouped_bytes) {
        auto* out = static_cast<__nv_bfloat16*>(ws);
        if (m <= 3) {
            auto kernel = m == 1 ? dflash2_context_kv_scalar_kernel<1> :
                          m == 2 ? dflash2_context_kv_scalar_kernel<2> :
                                   dflash2_context_kv_scalar_kernel<3>;
            dflash2_launch_pdl(dim3(512, kDFlash2NumLayers), dim3(128), stream, kernel, x, weights, out);
        } else {
            auto kernel = m <= 8 ? dflash2_context_kv_tc_kernel<8> :
                          m <= 16 ? dflash2_context_kv_tc_kernel<16> :
                                    dflash2_context_kv_tc_kernel<32>;
            dflash2_launch_pdl(dim3(64, kDFlash2NumLayers), dim3(512), stream, kernel, x, weights, out, m);
        }
        dflash2_launch_pdl(dim3(m, 2, kDFlash2NumLayers), dim3(64), stream, epilogue,
                           out, norms, 0, args...);
        return;
    }
    for (int l = 0; l < static_cast<int>(kDFlash2NumLayers); ++l) {
        gemm_bf16_pdl(blas, x, weights.p[l], single, m, 512, 2048, ws, bytes, stream, true, true);
        dflash2_launch_pdl(dim3(m, 2), dim3(64), stream, epilogue, single, norms, l, args...);
    }
}

// ----------------------------------------------------------------------------
// 3. 融合上下文 KV K-Norm + NeoX RoPE + 环形缓存写入（支持即时与设备端参数，核函数提前启动）
//    Grid: (max_tokens, 2 KV heads), Block: 64 threads (pairs (i, i + 64))
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void dflash2_commit_kv_scatter_kernel(
    const __nv_bfloat16* __restrict__ kv_proj_out, // [max_tokens, 512] = [k0,k1,v0,v1]
    const __grid_constant__ DFlash2KvPtrs norms,
    int first_layer,
    __nv_bfloat16* __restrict__ k_cache,           // [max_slots, 5, 2, 2048, 128]
    __nv_bfloat16* __restrict__ v_cache,           // [max_slots, 5, 2, 2048, 128]
    int max_kv_slots,
    int host_num_tokens,
    int host_kv_slot,
    int host_start_pos,
    const int32_t* __restrict__ num_tokens_dev,
    const int32_t* __restrict__ kv_slot_dev,
    const int32_t* __restrict__ start_pos_dev,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x); // 0..63

    const int layer_idx = first_layer + static_cast<int>(blockIdx.z);
    const auto* k_norm_w = norms.p[layer_idx];
    kv_proj_out += blockIdx.z * gridDim.x * kDFlash2KvFusedRows;
    const float wn1 = __bfloat162float(k_norm_w[i]);
    const float wn2 = __bfloat162float(k_norm_w[i + 64]);
    cudaGridDependencySynchronize();

    const int num_tokens = num_tokens_dev ? *num_tokens_dev : host_num_tokens;
    const int kv_slot = kv_slot_dev ? *kv_slot_dev : host_kv_slot;
    const int start_pos = start_pos_dev ? *start_pos_dev : host_start_pos;

    if (t >= num_tokens || kv_slot < 0 || kv_slot >= max_kv_slots) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int pos = start_pos + t;
    if (pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const __nv_bfloat16* k_row =
        kv_proj_out + static_cast<size_t>(t) * kDFlash2KvFusedRows + static_cast<size_t>(kvh) * 128u;
    const __nv_bfloat16* v_row =
        kv_proj_out + static_cast<size_t>(t) * kDFlash2KvFusedRows + 256u + static_cast<size_t>(kvh) * 128u;

    const float k1 = __bfloat162float(k_row[i]);
    const float k2 = __bfloat162float(k_row[i + 64]);
    float sq = k1 * k1 + k2 * k2;
    sq = dflash2_warp_sum(sq);

    __shared__ float s_w[2];
    if ((i & 31) == 0) s_w[i >> 5] = sq;
    __syncthreads();
    const float rstd = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    // Match PyTorch: RMSNorm -> BF16 -> NeoX RoPE -> BF16.
    const float kn1 = __bfloat162float(__float2bfloat16_rn(k1 * rstd * wn1));
    const float kn2 = __bfloat162float(__float2bfloat16_rn(k2 * rstd * wn2));

    float sin_a, cos_a;
    dflash2_rope_sincos(pos, i, sin_a, cos_a);
    const __nv_bfloat16 kr1 = __float2bfloat16_rn(kn1 * cos_a - kn2 * sin_a);
    const __nv_bfloat16 kr2 = __float2bfloat16_rn(kn2 * cos_a + kn1 * sin_a);

    const size_t ring_idx = static_cast<size_t>(pos) & (kDFlash2SlidingWindow - 1u);
    const size_t dst_base =
        (static_cast<size_t>(kv_slot) * kDFlash2KvHalfSlotElems) +
        (static_cast<size_t>(layer_idx) * kDFlash2NumKVHeads + static_cast<size_t>(kvh)) *
            kDFlash2SlidingWindow * kDFlash2HeadDim +
        ring_idx * kDFlash2HeadDim;

    k_cache[dst_base + i] = kr1;
    k_cache[dst_base + i + 64] = kr2;
    v_cache[dst_base + i] = v_row[i];
    v_cache[dst_base + i + 64] = v_row[i + 64];
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 3b. 批量按步优先排布的上下文 KV K-Norm + NeoX RoPE + 环形缓存写入（支持核函数提前启动）
//     Input kv_proj_out is step-major [max_steps, batch_size, 512] (row = t * B + b).
//     Grid: (max_steps * B, 2 KV heads), Block: 64 threads.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void dflash2_commit_kv_scatter_batch_kernel(
    const __nv_bfloat16* __restrict__ kv_proj_out, // [max_steps * B, 512]
    const __grid_constant__ DFlash2KvPtrs norms,
    int first_layer,
    __nv_bfloat16* __restrict__ k_cache,           // [max_slots, 5, 2, 2048, 128]
    __nv_bfloat16* __restrict__ v_cache,           // [max_slots, 5, 2, 2048, 128]
    int max_kv_slots,
    int batch_size,
    int max_steps,
    const int32_t* __restrict__ num_tokens_dev,    // nullable [B]
    const int32_t* __restrict__ kv_slots_dev,      // [B]
    const int32_t* __restrict__ start_pos_dev,     // [B]
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x);

    const int layer_idx = first_layer + static_cast<int>(blockIdx.z);
    const auto* k_norm_w = norms.p[layer_idx];
    kv_proj_out += blockIdx.z * gridDim.x * kDFlash2KvFusedRows;
    const float wn1 = __bfloat162float(k_norm_w[i]);
    const float wn2 = __bfloat162float(k_norm_w[i + 64]);
    cudaGridDependencySynchronize();

    if (row >= batch_size * max_steps) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int t = row / batch_size;
    const int b = row - t * batch_size;

    const int num_tokens = num_tokens_dev ? num_tokens_dev[b] : max_steps;
    const int kv_slot = kv_slots_dev[b];
    const int start_pos = start_pos_dev[b];
    if (t >= num_tokens || kv_slot < 0 || kv_slot >= max_kv_slots || start_pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int pos = start_pos + t;

    const __nv_bfloat16* k_row =
        kv_proj_out + static_cast<size_t>(row) * kDFlash2KvFusedRows + static_cast<size_t>(kvh) * 128u;
    const __nv_bfloat16* v_row =
        kv_proj_out + static_cast<size_t>(row) * kDFlash2KvFusedRows + 256u + static_cast<size_t>(kvh) * 128u;

    const float k1 = __bfloat162float(k_row[i]);
    const float k2 = __bfloat162float(k_row[i + 64]);
    float sq = k1 * k1 + k2 * k2;
    sq = dflash2_warp_sum(sq);

    __shared__ float s_w[2];
    if ((i & 31) == 0) s_w[i >> 5] = sq;
    __syncthreads();
    const float rstd = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float kn1 = __bfloat162float(__float2bfloat16_rn(k1 * rstd * wn1));
    const float kn2 = __bfloat162float(__float2bfloat16_rn(k2 * rstd * wn2));

    float sin_a, cos_a;
    dflash2_rope_sincos(pos, i, sin_a, cos_a);
    const __nv_bfloat16 kr1 = __float2bfloat16_rn(kn1 * cos_a - kn2 * sin_a);
    const __nv_bfloat16 kr2 = __float2bfloat16_rn(kn2 * cos_a + kn1 * sin_a);

    const size_t ring_idx = static_cast<size_t>(pos) & (kDFlash2SlidingWindow - 1u);
    const size_t dst_base =
        (static_cast<size_t>(kv_slot) * kDFlash2KvHalfSlotElems) +
        (static_cast<size_t>(layer_idx) * kDFlash2NumKVHeads + static_cast<size_t>(kvh)) *
            kDFlash2SlidingWindow * kDFlash2HeadDim +
        ring_idx * kDFlash2HeadDim;

    k_cache[dst_base + i] = kr1;
    k_cache[dst_base + i + 64] = kr2;
    v_cache[dst_base + i] = v_row[i];
    v_cache[dst_base + i + 64] = v_row[i + 64];
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 3c. 第 36 层后异步预提交暂存核函数（两步中的第一步，支持核函数提前启动）
//     Computes k_norm + NeoX RoPE on kv_proj_out [total_tokens, 512] and writes into
//     staging [row, layer_idx, 0/1(K/V), kvh, 0..127] BF16. Zero Draft KV mutation!
//     Grid: (batch_size * block_size, 2 KV heads), Block: 64 threads.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void dflash2_precompute_kv_stage_kernel(
    const __nv_bfloat16* __restrict__ kv_proj_out, // [B * blk, 512]
    const __grid_constant__ DFlash2KvPtrs norms,
    int first_layer,
    __nv_bfloat16* __restrict__ staging,           // [max_tok, 5, 2, 2, 128]
    int batch_size,
    int block_size,
    const int32_t* __restrict__ start_pos_dev,     // [B]
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x);

    const int layer_idx = first_layer + static_cast<int>(blockIdx.z);
    const auto* k_norm_w = norms.p[layer_idx];
    kv_proj_out += blockIdx.z * gridDim.x * kDFlash2KvFusedRows;
    const float wn1 = __bfloat162float(k_norm_w[i]);
    const float wn2 = __bfloat162float(k_norm_w[i + 64]);
    cudaGridDependencySynchronize();

    if (row >= batch_size * block_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int t = row / batch_size;
    const int b = row - t * batch_size;
    const int start_pos = start_pos_dev[b];
    if (start_pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int pos = start_pos + t;

    const __nv_bfloat16* k_row =
        kv_proj_out + static_cast<size_t>(row) * kDFlash2KvFusedRows + static_cast<size_t>(kvh) * 128u;
    const __nv_bfloat16* v_row =
        kv_proj_out + static_cast<size_t>(row) * kDFlash2KvFusedRows + 256u + static_cast<size_t>(kvh) * 128u;

    const float k1 = __bfloat162float(k_row[i]);
    const float k2 = __bfloat162float(k_row[i + 64]);
    float sq = k1 * k1 + k2 * k2;
    sq = dflash2_warp_sum(sq);

    __shared__ float s_w[2];
    if ((i & 31) == 0) s_w[i >> 5] = sq;
    __syncthreads();
    const float rstd = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float kn1 = __bfloat162float(__float2bfloat16_rn(k1 * rstd * wn1));
    const float kn2 = __bfloat162float(__float2bfloat16_rn(k2 * rstd * wn2));

    float sin_a, cos_a;
    dflash2_rope_sincos(pos, i, sin_a, cos_a);
    const __nv_bfloat16 kr1 = __float2bfloat16_rn(kn1 * cos_a - kn2 * sin_a);
    const __nv_bfloat16 kr2 = __float2bfloat16_rn(kn2 * cos_a + kn1 * sin_a);

    const size_t base_l =
        (static_cast<size_t>(row) * kDFlash2NumLayers + static_cast<size_t>(layer_idx)) * 512u;
    __nv_bfloat16* dst_k = staging + base_l + static_cast<size_t>(kvh) * 128u;
    __nv_bfloat16* dst_v = staging + base_l + 256u + static_cast<size_t>(kvh) * 128u;
    dst_k[i] = kr1;
    dst_k[i + 64] = kr2;
    dst_v[i] = v_row[i];
    dst_v[i + 64] = v_row[i + 64];
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// Commit speculative KV entries after verification using early kernel launch.
//     Copies ONLY accepted rows 0 .. num_tokens_dev[b]-1 (<= 40 KB for B=1 blk=8)
//     from staging [row, 5, 2, 2, 128] into Draft KV ring in 1 uint4/thread!
//     Grid: (batch_size * block_size, 5 layers), Block: 64 threads (warp0=K, warp1=V).
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void dflash2_scatter_precomputed_kv_kernel(
    const __nv_bfloat16* __restrict__ staging, // [max_tok, 5, 2, 2, 128]
    __nv_bfloat16* __restrict__ k_cache,       // [max_slots, 5, 2, 2048, 128]
    __nv_bfloat16* __restrict__ v_cache,       // [max_slots, 5, 2, 2048, 128]
    int max_kv_slots,
    int batch_size,
    int block_size,
    const int32_t* __restrict__ num_tokens_dev, // nullable [B]
    const int32_t* __restrict__ kv_slots_dev,   // [B]
    const int32_t* __restrict__ start_pos_dev)  // [B]
{
    const int row = static_cast<int>(blockIdx.x);
    const int l = static_cast<int>(blockIdx.y);
    if (row >= batch_size * block_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    // Wait for preceding verify/rollback kernel before reading mutable device metadata & staging.
    cudaGridDependencySynchronize();
    const int t = row / batch_size;
    const int b = row - t * batch_size;
    const int num_tokens = num_tokens_dev ? num_tokens_dev[b] : block_size;
    const int kv_slot = kv_slots_dev[b];
    const int start_pos = start_pos_dev[b];
    if (t >= num_tokens || kv_slot < 0 || kv_slot >= max_kv_slots || start_pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x); // 0..63
    const int is_v = tid >> 5;                     // 0=K, 1=V
    const int lane = tid & 31;
    const int kvh = lane >> 4;                     // 0..1
    const int vec8 = lane & 15;                    // 0..15 (x8 BF16 = 128)

    const size_t src_off =
        (static_cast<size_t>(row) * kDFlash2NumLayers + static_cast<size_t>(l)) * 512u +
        static_cast<size_t>(is_v) * 256u +
        static_cast<size_t>(kvh) * 128u +
        static_cast<size_t>(vec8) * 8u;

    const size_t ring_idx = static_cast<size_t>(start_pos + t) & (kDFlash2SlidingWindow - 1u);
    const size_t dst_off =
        static_cast<size_t>(kv_slot) * kDFlash2KvHalfSlotElems +
        (static_cast<size_t>(l) * kDFlash2NumKVHeads + static_cast<size_t>(kvh)) *
            kDFlash2SlidingWindow * kDFlash2HeadDim +
        ring_idx * kDFlash2HeadDim +
        static_cast<size_t>(vec8) * 8u;

    const uint4 v = *reinterpret_cast<const uint4*>(staging + src_off);
    __nv_bfloat16* dst = (is_v == 0) ? k_cache : v_cache;
    *reinterpret_cast<uint4*>(dst + dst_off) = v;
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 3d-1. 不规则批平坦按序列排布的上下文 KV K-Norm + NeoX RoPE + 环形缓存写入（支持核函数提前启动）
//        Input kv_proj_out is flat seq-major [total_tokens, 512] (row = cu[b] + t).
//        Grid: (total_tokens, 2 KV heads), Block: 64 threads.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void dflash2_commit_kv_scatter_ragged_kernel(
    const __nv_bfloat16* __restrict__ kv_proj_out, // [total_tokens, 512]
    const __grid_constant__ DFlash2KvPtrs norms,
    int first_layer,
    __nv_bfloat16* __restrict__ k_cache,           // [max_slots, 5, 2, 2048, 128]
    __nv_bfloat16* __restrict__ v_cache,           // [max_slots, 5, 2, 2048, 128]
    int max_kv_slots,
    int total_tokens,
    int batch_size,
    const int32_t* __restrict__ cu_seqlens_q_dev,  // [B + 1]
    const int32_t* __restrict__ seq_ids_dev,       // [total_tokens]
    const int32_t* __restrict__ num_tokens_dev,    // nullable [B]
    const int32_t* __restrict__ kv_slots_dev,      // [B]
    const int32_t* __restrict__ start_pos_dev,     // [B]
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x);

    const int layer_idx = first_layer + static_cast<int>(blockIdx.z);
    const auto* k_norm_w = norms.p[layer_idx];
    kv_proj_out += blockIdx.z * gridDim.x * kDFlash2KvFusedRows;
    const float wn1 = __bfloat162float(k_norm_w[i]);
    const float wn2 = __bfloat162float(k_norm_w[i + 64]);
    cudaGridDependencySynchronize();

    if (row >= total_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int b = seq_ids_dev[row];
    if (b < 0 || b >= batch_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int row_start = cu_seqlens_q_dev[b];
    const int t = row - row_start;
    if (t < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int num_tokens = num_tokens_dev
        ? num_tokens_dev[b]
        : (cu_seqlens_q_dev[b + 1] - row_start);
    const int kv_slot = kv_slots_dev[b];
    const int start_pos = start_pos_dev[b];
    if (t >= num_tokens || kv_slot < 0 || kv_slot >= max_kv_slots || start_pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int pos = start_pos + t;

    const __nv_bfloat16* k_row =
        kv_proj_out + static_cast<size_t>(row) * kDFlash2KvFusedRows + static_cast<size_t>(kvh) * 128u;
    const __nv_bfloat16* v_row =
        kv_proj_out + static_cast<size_t>(row) * kDFlash2KvFusedRows + 256u + static_cast<size_t>(kvh) * 128u;

    const float k1 = __bfloat162float(k_row[i]);
    const float k2 = __bfloat162float(k_row[i + 64]);
    float sq = k1 * k1 + k2 * k2;
    sq = dflash2_warp_sum(sq);

    __shared__ float s_w[2];
    if ((i & 31) == 0) s_w[i >> 5] = sq;
    __syncthreads();
    const float rstd = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float kn1 = __bfloat162float(__float2bfloat16_rn(k1 * rstd * wn1));
    const float kn2 = __bfloat162float(__float2bfloat16_rn(k2 * rstd * wn2));

    float sin_a, cos_a;
    dflash2_rope_sincos(pos, i, sin_a, cos_a);
    const __nv_bfloat16 kr1 = __float2bfloat16_rn(kn1 * cos_a - kn2 * sin_a);
    const __nv_bfloat16 kr2 = __float2bfloat16_rn(kn2 * cos_a + kn1 * sin_a);

    const size_t ring_idx = static_cast<size_t>(pos) & (kDFlash2SlidingWindow - 1u);
    const size_t dst_base =
        (static_cast<size_t>(kv_slot) * kDFlash2KvHalfSlotElems) +
        (static_cast<size_t>(layer_idx) * kDFlash2NumKVHeads + static_cast<size_t>(kvh)) *
            kDFlash2SlidingWindow * kDFlash2HeadDim +
        ring_idx * kDFlash2HeadDim;

    k_cache[dst_base + i] = kr1;
    k_cache[dst_base + i + 64] = kr2;
    v_cache[dst_base + i] = v_row[i];
    v_cache[dst_base + i + 64] = v_row[i + 64];
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 3d-2. 不规则批平坦按序列排布的第 36 层后异步预提交暂存核函数（支持核函数提前启动）
//        Computes k_norm + NeoX RoPE on kv_proj_out [total_tokens, 512] and writes into
//        staging [row, layer_idx, 0/1(K/V), kvh, 0..127] BF16. Zero Draft KV mutation!
//        Grid: (total_tokens, 2 KV heads), Block: 64 threads.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void dflash2_precompute_kv_stage_ragged_kernel(
    const __nv_bfloat16* __restrict__ kv_proj_out, // [total_tokens, 512]
    const __grid_constant__ DFlash2KvPtrs norms,
    int first_layer,
    __nv_bfloat16* __restrict__ staging,           // [max_tok, 5, 2, 2, 128]
    int total_tokens,
    int batch_size,
    const int32_t* __restrict__ cu_seqlens_q_dev,  // [B + 1]
    const int32_t* __restrict__ seq_ids_dev,       // [total_tokens]
    const int32_t* __restrict__ start_pos_dev,     // [B]
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x);

    const int layer_idx = first_layer + static_cast<int>(blockIdx.z);
    const auto* k_norm_w = norms.p[layer_idx];
    kv_proj_out += blockIdx.z * gridDim.x * kDFlash2KvFusedRows;
    const float wn1 = __bfloat162float(k_norm_w[i]);
    const float wn2 = __bfloat162float(k_norm_w[i + 64]);
    cudaGridDependencySynchronize();

    if (row >= total_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int b = seq_ids_dev[row];
    if (b < 0 || b >= batch_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int t = row - cu_seqlens_q_dev[b];
    const int start_pos = start_pos_dev[b];
    if (t < 0 || start_pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int pos = start_pos + t;

    const __nv_bfloat16* k_row =
        kv_proj_out + static_cast<size_t>(row) * kDFlash2KvFusedRows + static_cast<size_t>(kvh) * 128u;
    const __nv_bfloat16* v_row =
        kv_proj_out + static_cast<size_t>(row) * kDFlash2KvFusedRows + 256u + static_cast<size_t>(kvh) * 128u;

    const float k1 = __bfloat162float(k_row[i]);
    const float k2 = __bfloat162float(k_row[i + 64]);
    float sq = k1 * k1 + k2 * k2;
    sq = dflash2_warp_sum(sq);

    __shared__ float s_w[2];
    if ((i & 31) == 0) s_w[i >> 5] = sq;
    __syncthreads();
    const float rstd = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float kn1 = __bfloat162float(__float2bfloat16_rn(k1 * rstd * wn1));
    const float kn2 = __bfloat162float(__float2bfloat16_rn(k2 * rstd * wn2));

    float sin_a, cos_a;
    dflash2_rope_sincos(pos, i, sin_a, cos_a);
    const __nv_bfloat16 kr1 = __float2bfloat16_rn(kn1 * cos_a - kn2 * sin_a);
    const __nv_bfloat16 kr2 = __float2bfloat16_rn(kn2 * cos_a + kn1 * sin_a);

    const size_t base_l =
        (static_cast<size_t>(row) * kDFlash2NumLayers + static_cast<size_t>(layer_idx)) * 512u;
    __nv_bfloat16* dst_k = staging + base_l + static_cast<size_t>(kvh) * 128u;
    __nv_bfloat16* dst_v = staging + base_l + 256u + static_cast<size_t>(kvh) * 128u;
    dst_k[i] = kr1;
    dst_k[i + 64] = kr2;
    dst_v[i] = v_row[i];
    dst_v[i + 64] = v_row[i + 64];
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 3d-3. 不规则批平坦按序列排布的校验后投机 KV 写入核函数（支持核函数提前启动）
//        Copies ONLY accepted rows t < num_tokens_dev[b] from staging [row, 5, 2, 2, 128]
//        into Draft KV ring in 1 uint4/thread!
//        Grid: (total_tokens, 5 layers), Block: 64 threads (warp0=K, warp1=V).
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void dflash2_scatter_precomputed_kv_ragged_kernel(
    const __nv_bfloat16* __restrict__ staging,    // [max_tok, 5, 2, 2, 128]
    __nv_bfloat16* __restrict__ k_cache,          // [max_slots, 5, 2, 2048, 128]
    __nv_bfloat16* __restrict__ v_cache,          // [max_slots, 5, 2, 2048, 128]
    int max_kv_slots,
    int total_tokens,
    int batch_size,
    const int32_t* __restrict__ cu_seqlens_q_dev, // [B + 1]
    const int32_t* __restrict__ seq_ids_dev,      // [total_tokens]
    const int32_t* __restrict__ num_tokens_dev,   // nullable [B]
    const int32_t* __restrict__ kv_slots_dev,     // [B]
    const int32_t* __restrict__ start_pos_dev)    // [B]
{
    const int row = static_cast<int>(blockIdx.x);
    const int l = static_cast<int>(blockIdx.y);
    if (row >= total_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    cudaGridDependencySynchronize();
    const int b = seq_ids_dev[row];
    if (b < 0 || b >= batch_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int row_start = cu_seqlens_q_dev[b];
    const int t = row - row_start;
    if (t < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int num_tokens = num_tokens_dev
        ? num_tokens_dev[b]
        : (cu_seqlens_q_dev[b + 1] - row_start);
    const int kv_slot = kv_slots_dev[b];
    const int start_pos = start_pos_dev[b];
    if (t >= num_tokens || kv_slot < 0 || kv_slot >= max_kv_slots || start_pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x); // 0..63
    const int is_v = tid >> 5;                     // 0=K, 1=V
    const int lane = tid & 31;
    const int kvh = lane >> 4;                     // 0..1
    const int vec8 = lane & 15;                    // 0..15 (x8 BF16 = 128)

    const size_t src_off =
        (static_cast<size_t>(row) * kDFlash2NumLayers + static_cast<size_t>(l)) * 512u +
        static_cast<size_t>(is_v) * 256u +
        static_cast<size_t>(kvh) * 128u +
        static_cast<size_t>(vec8) * 8u;

    const size_t ring_idx = static_cast<size_t>(start_pos + t) & (kDFlash2SlidingWindow - 1u);
    const size_t dst_off =
        static_cast<size_t>(kv_slot) * kDFlash2KvHalfSlotElems +
        (static_cast<size_t>(l) * kDFlash2NumKVHeads + static_cast<size_t>(kvh)) *
            kDFlash2SlidingWindow * kDFlash2HeadDim +
        ring_idx * kDFlash2HeadDim +
        static_cast<size_t>(vec8) * 8u;

    const uint4 v = *reinterpret_cast<const uint4*>(staging + src_off);
    __nv_bfloat16* dst = (is_v == 0) ? k_cache : v_cache;
    *reinterpret_cast<uint4*>(dst + dst_off) = v;
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 3e. SM120 单波次 Split-K BF16 Tensor Core 矩阵乘法（M <= 8，严格 FP32 累加，核函数提前启动）
//     将 N=512/2048/2560 投影均衡分布到全部 188 个 SM，一次常驻完成（消除 68 个 SM 的尾延迟），
//     写入 L2 常驻的 FP32 局部结果供融合后续核函数直接消费。
//     Grid: (n / 8, split_k), Block: kWarpsK * 32.
// ----------------------------------------------------------------------------
template <int kWarpsK, int kMinBlocks, bool kUse128B>
__global__ __launch_bounds__(kWarpsK * 32, kMinBlocks) void dflash2_gemm_splitk_tc_m8_kernel(
    const __nv_bfloat16* __restrict__ x, // [m, k] BF16, 32B aligned
    const __nv_bfloat16* __restrict__ w, // [n, k] BF16, 32B aligned
    float* __restrict__ partials,        // [split_k, m, n] FP32
    int m,
    int n,
    int k,
    int k_chunk_elems) {
    __shared__ float s_red[kWarpsK][8][8];

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    const int split_idx = static_cast<int>(blockIdx.y);
    if (n_base >= n) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int wk = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int k_vec = k >> 3;
    const int kv_beg = (split_idx * k_chunk_elems) >> 3;
    const int kv_end = min(k_vec, ((split_idx + 1) * k_chunk_elems) >> 3);

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);
    const uint4* __restrict__ x0_row = (g < m) ? (x_base + static_cast<int64_t>(g) * k_vec) : x_base;
    const int r = n_base + g;
    const uint4* __restrict__ w_row =
        w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec;

    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;

    constexpr int kVecStride = kWarpsK * 8;
    int kv = kv_beg + wk * 8 + t * 2;

    // Prefetch first immutable W chunk before waiting on producer kernel.
    uint4 wa{0, 0, 0, 0}, wb{0, 0, 0, 0};
    const bool has_first = (kv + 1 < kv_end);
    if (has_first) {
        if constexpr (kUse128B) {
            df_ld_na_ef_128b_v8(w_row + kv, wa, wb);
        } else {
            df_ld_na_ef_v8(w_row + kv, wa, wb);
        }
    }
    cudaGridDependencySynchronize();

    if (has_first) {
        // 2xW software-pipelined loop: overlaps next GDDR7 weight load with current 4x HMMA.
        #pragma unroll 1
        for (; kv + kVecStride + 1 < kv_end; kv += kVecStride) {
            uint4 nwa, nwb;
            if constexpr (kUse128B) {
                df_ld_na_ef_128b_v8(w_row + kv + kVecStride, nwa, nwb);
            } else {
                df_ld_na_ef_v8(w_row + kv + kVecStride, nwa, nwb);
            }
            uint4 x0a, x0b;
            df_ld_el_v8(x0_row + kv, x0a, x0b);
            df_mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa, wb);
            wa = nwa;
            wb = nwb;
        }
        uint4 x0a, x0b;
        df_ld_el_v8(x0_row + kv, x0a, x0b);
        df_mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa, wb);
    }

    if constexpr (kWarpsK == 1) {
        cudaTriggerProgrammaticLaunchCompletion();
        if (g < m && (n_base + 2 * t) < n) {
            const size_t out_off =
                (static_cast<size_t>(split_idx) * static_cast<size_t>(m) +
                 static_cast<size_t>(g)) * static_cast<size_t>(n) +
                static_cast<size_t>(n_base + 2 * t);
            *reinterpret_cast<float2*>(partials + out_off) = make_float2(c0, c1);
        }
    } else {
        s_red[wk][g][2 * t] = c0;
        s_red[wk][g][2 * t + 1] = c1;
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();

        const int tid = static_cast<int>(threadIdx.x);
        constexpr int kThreads = kWarpsK * 32;
        for (int idx = tid; idx < 64; idx += kThreads) {
            const int rm = idx >> 3;
            const int rn = idx & 7;
            if (rm < m && (n_base + rn) < n) {
                float sum = s_red[0][rm][rn];
                #pragma unroll
                for (int w_i = 1; w_i < kWarpsK; ++w_i) {
                    sum += s_red[w_i][rm][rn];
                }
                partials[(static_cast<size_t>(split_idx) * static_cast<size_t>(m) +
                          static_cast<size_t>(rm)) * static_cast<size_t>(n) +
                         static_cast<size_t>(n_base + rn)] = sum;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3f. Fused SM120 MLP Gate+Up BF16 TC + SwiGLU for M <= 8 (-5 launches, -960 KB DRAM!)
//     Grid: 6144 / 8 = 768 个线程块（768 个块单波次全部常驻），Block: 128（4 个 K 线程束）。
//     Loads X once across both gate and up, exact BF16 boundary before SiLU(g) * u.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4) void dflash2_mlp_gate_up_swiglu_tc_m8_kernel(
    const __nv_bfloat16* __restrict__ x,          // [m, 2048] BF16, 32B aligned
    const __nv_bfloat16* __restrict__ w_gate_up,  // [12288, 2048] = [gate(6144); up(6144)]
    __nv_bfloat16* __restrict__ mlp_mid,          // [m, 6144] BF16
    int m) {
    constexpr int kWarpsK = 4;
    constexpr int kInter = static_cast<int>(kDFlash2IntermediateSize); // 6144
    constexpr int kVec = static_cast<int>(kDFlash2HiddenSize / 8u);    // 256 uint4s

    __shared__ float s_g[kWarpsK][8][8];
    __shared__ float s_u[kWarpsK][8][8];

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    if (n_base >= kInter) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int wk = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_gate_up);
    const uint4* __restrict__ x0_row = (g < m) ? (x_base + static_cast<int64_t>(g) * kVec) : x_base;
    const uint4* __restrict__ wg_row = w_base + static_cast<int64_t>(n_base + g) * kVec;
    const uint4* __restrict__ wu_row = w_base + static_cast<int64_t>(kInter + n_base + g) * kVec;

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    constexpr int kVecStride = kWarpsK * 8; // 32 uint4s = 256 BF16 per step (8 iters)
    int kv = wk * 8 + t * 2;

    // Prefetch first immutable gate & up weight chunks before waiting on conv_in.
    uint4 wga, wgb, wua, wub;
    df_ld_na_ef_128b_v8(wg_row + kv, wga, wgb);
    df_ld_na_ef_128b_v8(wu_row + kv, wua, wub);
    cudaGridDependencySynchronize();

    // 2xW software-pipelined loop: overlaps next gate+up GDDR7 loads with current 8x HMMA.
    #pragma unroll 1
    for (; kv + kVecStride + 1 < kVec; kv += kVecStride) {
        uint4 nwga, nwgb, nwua, nwub;
        df_ld_na_ef_128b_v8(wg_row + kv + kVecStride, nwga, nwgb);
        df_ld_na_ef_128b_v8(wu_row + kv + kVecStride, nwua, nwub);
        uint4 x0a, x0b;
        df_ld_el_v8(x0_row + kv, x0a, x0b);
        df_mma4_m8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, wga, wgb);
        df_mma4_m8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, wua, wub);
        wga = nwga;
        wgb = nwgb;
        wua = nwua;
        wub = nwub;
    }
    {
        uint4 x0a, x0b;
        df_ld_el_v8(x0_row + kv, x0a, x0b);
        df_mma4_m8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, wga, wgb);
        df_mma4_m8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, wua, wub);
    }

    s_g[wk][g][2 * t] = cg0;
    s_g[wk][g][2 * t + 1] = cg1;
    s_u[wk][g][2 * t] = cu0;
    s_u[wk][g][2 * t + 1] = cu1;
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 64) {
        const int rm = tid >> 3;
        const int rn = tid & 7;
        if (rm < m) {
            const float gf = s_g[0][rm][rn] + s_g[1][rm][rn] + s_g[2][rm][rn] + s_g[3][rm][rn];
            const float uf = s_u[0][rm][rn] + s_u[1][rm][rn] + s_u[2][rm][rn] + s_u[3][rm][rn];
            // Exact BF16 rounding boundary matching separate mlp_gate_up_proj + dflash2_swiglu_kernel.
            // Uses SM120 SFU MUFU.EX2 + MUFU.RCP (zero libdevice CALL/RET, 0-ULP BF16 parity).
            const float gb = __bfloat162float(__float2bfloat16_rn(gf));
            const float ub = __bfloat162float(__float2bfloat16_rn(uf));
            const float silu = gb * __frcp_rn(1.0f + __expf(-gb));
            mlp_mid[static_cast<size_t>(rm) * kInter + static_cast<size_t>(n_base + rn)] =
                __float2bfloat16_rn(silu * ub);
        }
    }
}

// ----------------------------------------------------------------------------
// 3g. SM120 单波次 Split-K BF16 Tensor Core 矩阵乘法（M in [9, 16]，严格 FP32 累加，核函数提前启动）
//     将 5 层高速融合路径扩展到 B=2 blk=8 与 B=4 blk=4（M=16），
//     复用现有融合后续核函数，不增加额外核函数启动。
// ----------------------------------------------------------------------------
template <int kWarpsK, int kMinBlocks, bool kUse128B>
__global__ __launch_bounds__(kWarpsK * 32, kMinBlocks) void dflash2_gemm_splitk_tc_m16_kernel(
    const __nv_bfloat16* __restrict__ x, // [m, k] BF16, 32B aligned
    const __nv_bfloat16* __restrict__ w, // [n, k] BF16, 32B aligned
    float* __restrict__ partials,        // [split_k, m, n] FP32
    int m,
    int n,
    int k,
    int k_chunk_elems) {
    __shared__ float s_red[kWarpsK][16][8];

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    const int split_idx = static_cast<int>(blockIdx.y);
    if (n_base >= n) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int wk = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int k_vec = k >> 3;
    const int kv_beg = (split_idx * k_chunk_elems) >> 3;
    const int kv_end = min(k_vec, ((split_idx + 1) * k_chunk_elems) >> 3);

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);
    const uint4* __restrict__ x0_row =
        (g < m) ? (x_base + static_cast<int64_t>(g) * k_vec) : x_base;
    const uint4* __restrict__ x1_row =
        (g + 8 < m) ? (x_base + static_cast<int64_t>(g + 8) * k_vec) : x_base;
    const int r = n_base + g;
    const uint4* __restrict__ w_row =
        w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec;

    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;

    constexpr int kVecStride = kWarpsK * 8;
    int kv = kv_beg + wk * 8 + t * 2;

    uint4 wa{0, 0, 0, 0}, wb{0, 0, 0, 0};
    const bool has_first = (kv + 1 < kv_end);
    if (has_first) {
        if constexpr (kUse128B) {
            df_ld_na_ef_128b_v8(w_row + kv, wa, wb);
        } else {
            df_ld_na_ef_v8(w_row + kv, wa, wb);
        }
    }
    cudaGridDependencySynchronize();

    if (has_first) {
        #pragma unroll 1
        for (; kv + kVecStride + 1 < kv_end; kv += kVecStride) {
            uint4 nwa, nwb;
            if constexpr (kUse128B) {
                df_ld_na_ef_128b_v8(w_row + kv + kVecStride, nwa, nwb);
            } else {
                df_ld_na_ef_v8(w_row + kv + kVecStride, nwa, nwb);
            }
            uint4 x0a, x0b, x1a, x1b;
            df_ld_el_v8(x0_row + kv, x0a, x0b);
            df_ld_el_v8(x1_row + kv, x1a, x1b);
            df_mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa, wb);
            wa = nwa;
            wb = nwb;
        }
        uint4 x0a, x0b, x1a, x1b;
        df_ld_el_v8(x0_row + kv, x0a, x0b);
        df_ld_el_v8(x1_row + kv, x1a, x1b);
        df_mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa, wb);
    }

    if constexpr (kWarpsK == 1) {
        cudaTriggerProgrammaticLaunchCompletion();
        if ((n_base + 2 * t) < n) {
            const size_t split_base =
                static_cast<size_t>(split_idx) * static_cast<size_t>(m) * static_cast<size_t>(n) +
                static_cast<size_t>(n_base + 2 * t);
            if (g < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g) * static_cast<size_t>(n)) =
                    make_float2(c0, c1);
            }
            if (g + 8 < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g + 8) * static_cast<size_t>(n)) =
                    make_float2(c2, c3);
            }
        }
    } else {
        s_red[wk][g][2 * t] = c0;
        s_red[wk][g][2 * t + 1] = c1;
        s_red[wk][g + 8][2 * t] = c2;
        s_red[wk][g + 8][2 * t + 1] = c3;
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();

        const int tid = static_cast<int>(threadIdx.x);
        constexpr int kThreads = kWarpsK * 32;
        #pragma unroll
        for (int idx = tid; idx < 128; idx += kThreads) {
            const int rm = idx >> 3;
            const int rn = idx & 7;
            if (rm < m && (n_base + rn) < n) {
                float sum = s_red[0][rm][rn];
                #pragma unroll
                for (int w_i = 1; w_i < kWarpsK; ++w_i) {
                    sum += s_red[w_i][rm][rn];
                }
                partials[(static_cast<size_t>(split_idx) * static_cast<size_t>(m) +
                          static_cast<size_t>(rm)) * static_cast<size_t>(n) +
                         static_cast<size_t>(n_base + rn)] = sum;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3h. Fused SM120 MLP Gate+Up BF16 TC + SwiGLU for M in [9, 16] (-5 launches, -1.92 MB DRAM!)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4) void dflash2_mlp_gate_up_swiglu_tc_m16_kernel(
    const __nv_bfloat16* __restrict__ x,          // [m, 2048] BF16, 32B aligned
    const __nv_bfloat16* __restrict__ w_gate_up,  // [12288, 2048] = [gate(6144); up(6144)]
    __nv_bfloat16* __restrict__ mlp_mid,          // [m, 6144] BF16
    int m) {
    constexpr int kWarpsK = 4;
    constexpr int kInter = static_cast<int>(kDFlash2IntermediateSize); // 6144
    constexpr int kVec = static_cast<int>(kDFlash2HiddenSize / 8u);    // 256 uint4s

    __shared__ float s_g[kWarpsK][16][8];
    __shared__ float s_u[kWarpsK][16][8];

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    if (n_base >= kInter) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int wk = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_gate_up);
    const uint4* __restrict__ x0_row =
        (g < m) ? (x_base + static_cast<int64_t>(g) * kVec) : x_base;
    const uint4* __restrict__ x1_row =
        (g + 8 < m) ? (x_base + static_cast<int64_t>(g + 8) * kVec) : x_base;
    const uint4* __restrict__ wg_row = w_base + static_cast<int64_t>(n_base + g) * kVec;
    const uint4* __restrict__ wu_row = w_base + static_cast<int64_t>(kInter + n_base + g) * kVec;

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    constexpr int kVecStride = kWarpsK * 8;
    int kv = wk * 8 + t * 2;

    uint4 wga, wgb, wua, wub;
    df_ld_na_ef_128b_v8(wg_row + kv, wga, wgb);
    df_ld_na_ef_128b_v8(wu_row + kv, wua, wub);
    cudaGridDependencySynchronize();

    #pragma unroll 1
    for (; kv + kVecStride + 1 < kVec; kv += kVecStride) {
        uint4 nwga, nwgb, nwua, nwub;
        df_ld_na_ef_128b_v8(wg_row + kv + kVecStride, nwga, nwgb);
        df_ld_na_ef_128b_v8(wu_row + kv + kVecStride, nwua, nwub);
        uint4 x0a, x0b, x1a, x1b;
        df_ld_el_v8(x0_row + kv, x0a, x0b);
        df_ld_el_v8(x1_row + kv, x1a, x1b);
        df_mma4_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, x1a, x1b, wga, wgb);
        df_mma4_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, x1a, x1b, wua, wub);
        wga = nwga;
        wgb = nwgb;
        wua = nwua;
        wub = nwub;
    }
    {
        uint4 x0a, x0b, x1a, x1b;
        df_ld_el_v8(x0_row + kv, x0a, x0b);
        df_ld_el_v8(x1_row + kv, x1a, x1b);
        df_mma4_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, x1a, x1b, wga, wgb);
        df_mma4_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, x1a, x1b, wua, wub);
    }

    s_g[wk][g][2 * t] = cg0;
    s_g[wk][g][2 * t + 1] = cg1;
    s_g[wk][g + 8][2 * t] = cg2;
    s_g[wk][g + 8][2 * t + 1] = cg3;
    s_u[wk][g][2 * t] = cu0;
    s_u[wk][g][2 * t + 1] = cu1;
    s_u[wk][g + 8][2 * t] = cu2;
    s_u[wk][g + 8][2 * t + 1] = cu3;
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();

    const int tid = static_cast<int>(threadIdx.x);
    const int rm = tid >> 3;
    const int rn = tid & 7;
    if (rm < m) {
        const float gf = s_g[0][rm][rn] + s_g[1][rm][rn] + s_g[2][rm][rn] + s_g[3][rm][rn];
        const float uf = s_u[0][rm][rn] + s_u[1][rm][rn] + s_u[2][rm][rn] + s_u[3][rm][rn];
        const float gb = __bfloat162float(__float2bfloat16_rn(gf));
        const float ub = __bfloat162float(__float2bfloat16_rn(uf));
        const float silu = gb * __frcp_rn(1.0f + __expf(-gb));
        mlp_mid[static_cast<size_t>(rm) * kInter + static_cast<size_t>(n_base + rn)] =
            __float2bfloat16_rn(silu * ub);
    }
}

#include "engine/models/qwen4/dflash2_m32_w8.cuh"

// ----------------------------------------------------------------------------
// 4. 草稿块输入词嵌入查表：[anchor_b, MASK, ..., MASK]（触发下一核函数提前启动）
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash2_embed_block_kernel(
    const __nv_bfloat16* __restrict__ embed_tokens,
    const int32_t* __restrict__ anchor_token_ids,
    __nv_bfloat16* __restrict__ out_x,
    int batch_size,
    int block_size,
    int32_t mask_token_id) {
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= batch_size * block_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    // Wait for preceding scatter/verify kernel before reading mutable anchor_token_ids.
    cudaGridDependencySynchronize();
    const int b = idx / block_size;
    const int m = idx - b * block_size;
    const int32_t tok = (m == 0) ? anchor_token_ids[b] : mask_token_id;
    const int tid = static_cast<int>(threadIdx.x);

    const uint4* src = reinterpret_cast<const uint4*>(
        embed_tokens + static_cast<size_t>(tok) * kDFlash2HiddenSize);
    uint4* dst = reinterpret_cast<uint4*>(
        out_x + static_cast<size_t>(idx) * kDFlash2HiddenSize);
    cudaTriggerProgrammaticLaunchCompletion();
    dst[tid] = src[tid];
}

// ----------------------------------------------------------------------------
// 5a. 分组动态因果卷积 side=0（子层前，k=2，g=16，块内局部计算，支持核函数提前启动）
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash2_grouped_conv_in_kernel(
    const __nv_bfloat16* __restrict__ u,           // [M, 2048]
    const __nv_bfloat16* __restrict__ delta_all,   // [M, 2, 2, 128] = [M, 512]
    const __nv_bfloat16* __restrict__ base_all,    // [2, 2, 2048]
    __nv_bfloat16* __restrict__ out,               // [M, 2048]
    int num_tokens,
    int block_size) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= num_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x); // 256 threads * 8 channels = 2048
    const int m = t % block_size;
    const int g = tid >> 1; // 8 channels/thread, 16 channels/group -> all 8 in same group

    // Prefetch immutable base_kernel weights before waiting on conv_proj GEMM.
    const uint4 b0_vec = reinterpret_cast<const uint4*>(base_all)[tid];
    uint4 b1_vec{};
    if (m >= 1) {
        b1_vec = reinterpret_cast<const uint4*>(base_all + kDFlash2HiddenSize)[tid];
    }
    cudaGridDependencySynchronize();

    const size_t delta_off = static_cast<size_t>(t) * kDFlash2ConvProjRows;
    const float d0 = __bfloat162float(delta_all[delta_off + g]);
    const uint4 u0_vec = reinterpret_cast<const uint4*>(
        u + static_cast<size_t>(t) * kDFlash2HiddenSize)[tid];
    const __nv_bfloat16* u0b = reinterpret_cast<const __nv_bfloat16*>(&u0_vec);
    const __nv_bfloat16* b0b = reinterpret_cast<const __nv_bfloat16*>(&b0_vec);

    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float c0 = __bfloat162float(b0b[i]) + d0;
        acc[i] = c0 * __bfloat162float(u0b[i]);
    }

    if (m >= 1) {
        const float d1 = __bfloat162float(delta_all[delta_off + kDFlash2ConvGroups + g]);
        const uint4 u1_vec = reinterpret_cast<const uint4*>(
            u + static_cast<size_t>(t - 1) * kDFlash2HiddenSize)[tid];
        const __nv_bfloat16* u1b = reinterpret_cast<const __nv_bfloat16*>(&u1_vec);
        const __nv_bfloat16* b1b = reinterpret_cast<const __nv_bfloat16*>(&b1_vec);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float c1 = __bfloat162float(b1b[i]) + d1;
            acc[i] = fmaf(c1, __bfloat162float(u1b[i]), acc[i]);
        }
    }

    uint4 out_vec;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_vec);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16_rn(acc[i]);
    }
    cudaTriggerProgrammaticLaunchCompletion();
    reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * kDFlash2HiddenSize)[tid] = out_vec;
}

// ----------------------------------------------------------------------------
// 5b. Fused Grouped Dynamic Conv side=1 + Residual Add + Next RMSNorm (-10 launches/step!)
//     与独立的 conv(side=1) + 残差相加 + rms_norm_2048 完全逐位一致；通过核函数提前启动衔接。
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash2_grouped_conv_residual_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ u,           // [M, 2048] (o_proj or down_proj output)
    const __nv_bfloat16* __restrict__ delta_all,   // [M, 512]
    const __nv_bfloat16* __restrict__ base_all,    // [2, 2, 2048]
    __nv_bfloat16* __restrict__ residual_io,       // [M, 2048]
    const __nv_bfloat16* __restrict__ next_norm_w, // [2048]
    __nv_bfloat16* __restrict__ out_normed,        // [M, 2048]
    int num_tokens,
    int block_size,
    bool write_residual,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= num_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m = t % block_size;
    const int g = tid >> 1;

    // Prefetch immutable conv base (side=1) + next norm weight before waiting on o_proj/down_proj.
    constexpr size_t kBaseSide1 = 2u * kDFlash2HiddenSize;
    const uint4 b0_vec = reinterpret_cast<const uint4*>(base_all + kBaseSide1)[tid];
    uint4 b1_vec{};
    if (m >= 1) {
        b1_vec = reinterpret_cast<const uint4*>(base_all + kBaseSide1 + kDFlash2HiddenSize)[tid];
    }
    const uint4 nw_vec = reinterpret_cast<const uint4*>(next_norm_w)[tid];
    cudaGridDependencySynchronize();

    const size_t delta_off =
        static_cast<size_t>(t) * kDFlash2ConvProjRows + 2u * kDFlash2ConvGroups;
    const float d0 = __bfloat162float(delta_all[delta_off + g]);
    const uint4 u0_vec = reinterpret_cast<const uint4*>(
        u + static_cast<size_t>(t) * kDFlash2HiddenSize)[tid];
    const __nv_bfloat16* u0b = reinterpret_cast<const __nv_bfloat16*>(&u0_vec);
    const __nv_bfloat16* b0b = reinterpret_cast<const __nv_bfloat16*>(&b0_vec);

    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = (__bfloat162float(b0b[i]) + d0) * __bfloat162float(u0b[i]);
    }
    if (m >= 1) {
        const float d1 = __bfloat162float(delta_all[delta_off + kDFlash2ConvGroups + g]);
        const uint4 u1_vec = reinterpret_cast<const uint4*>(
            u + static_cast<size_t>(t - 1) * kDFlash2HiddenSize)[tid];
        const __nv_bfloat16* u1b = reinterpret_cast<const __nv_bfloat16*>(&u1_vec);
        const __nv_bfloat16* b1b = reinterpret_cast<const __nv_bfloat16*>(&b1_vec);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(__bfloat162float(b1b[i]) + d1, __bfloat162float(u1b[i]), acc[i]);
        }
    }

    uint4* res_ptr = reinterpret_cast<uint4*>(
        residual_io + static_cast<size_t>(t) * kDFlash2HiddenSize) + tid;
    uint4 res_vec = *res_ptr;
    __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res_vec);

    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float conv_bf16 = __bfloat162float(__float2bfloat16_rn(acc[i]));
        const __nv_bfloat16 x_new = __float2bfloat16_rn(__bfloat162float(rb[i]) + conv_bf16);
        rb[i] = x_new;
        xf[i] = __bfloat162float(x_new);
        sq = fmaf(xf[i], xf[i], sq);
    }
    if (write_residual) {
        *res_ptr = res_vec;
    }

    sq = dflash2_warp_sum(sq);
    __shared__ float s_warp_sq[8];
    if (lane == 0) s_warp_sq[warp_id] = sq;
    __syncthreads();

    const float tot_sq = (s_warp_sq[0] + s_warp_sq[1]) + (s_warp_sq[2] + s_warp_sq[3]) +
                         (s_warp_sq[4] + s_warp_sq[5]) + (s_warp_sq[6] + s_warp_sq[7]);
    const float rstd = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);
    cudaTriggerProgrammaticLaunchCompletion();

    const __nv_bfloat16* nwb = reinterpret_cast<const __nv_bfloat16*>(&nw_vec);
    uint4 out_vec;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_vec);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16_rn(xf[i] * rstd * __bfloat162float(nwb[i]));
    }
    reinterpret_cast<uint4*>(out_normed + static_cast<size_t>(t) * kDFlash2HiddenSize)[tid] = out_vec;
}

// ----------------------------------------------------------------------------
// 6. 融合草稿 QKV 拆分 + QK-Norm + NeoX RoPE（支持核函数提前启动）
//    Grid: (M, 20 heads: 0..15=Q, 16..17=K, 18..19=V), Block: 64 threads
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void dflash2_qkv_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw, // [M, 2560]
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    const int32_t* __restrict__ prefix_lens,   // [B]
    __nv_bfloat16* __restrict__ q_rot,         // [M, 16, 128]
    __nv_bfloat16* __restrict__ k_rot,         // [M, 2, 128]
    __nv_bfloat16* __restrict__ v_self,        // [M, 2, 128]
    int num_tokens,
    int block_size,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x); // 0..63
    if (t >= num_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const __nv_bfloat16* norm_w = (h < 16) ? q_norm_w : k_norm_w;
    float wn1 = 0.0f, wn2 = 0.0f;
    if (h < 18) {
        wn1 = __bfloat162float(norm_w[i]);
        wn2 = __bfloat162float(norm_w[i + 64]);
    }
    cudaGridDependencySynchronize();

    const __nv_bfloat16* src_row =
        qkv_raw + static_cast<size_t>(t) * kDFlash2QkvFusedRows + static_cast<size_t>(h) * 128u;

    if (h >= 18) {
        const int kvh = h - 18;
        __nv_bfloat16* dst = v_self + (static_cast<size_t>(t) * 2u + static_cast<size_t>(kvh)) * 128u;
        dst[i] = src_row[i];
        dst[i + 64] = src_row[i + 64];
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const float x1 = __bfloat162float(src_row[i]);
    const float x2 = __bfloat162float(src_row[i + 64]);
    float sq = x1 * x1 + x2 * x2;
    sq = dflash2_warp_sum(sq);

    __shared__ float s_w[2];
    if ((i & 31) == 0) s_w[i >> 5] = sq;
    __syncthreads();
    const float rstd = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float xn1 = __bfloat162float(__float2bfloat16_rn(x1 * rstd * wn1));
    const float xn2 = __bfloat162float(__float2bfloat16_rn(x2 * rstd * wn2));

    const int b = t / block_size;
    const int m = t - b * block_size;
    const int pos = prefix_lens[b] + m;

    float sin_a, cos_a;
    dflash2_rope_sincos(pos, i, sin_a, cos_a);
    const __nv_bfloat16 r1 = __float2bfloat16_rn(xn1 * cos_a - xn2 * sin_a);
    const __nv_bfloat16 r2 = __float2bfloat16_rn(xn2 * cos_a + xn1 * sin_a);

    __nv_bfloat16* dst = (h < 16)
        ? (q_rot + (static_cast<size_t>(t) * 16u + static_cast<size_t>(h)) * 128u)
        : (k_rot + (static_cast<size_t>(t) * 2u + static_cast<size_t>(h - 16)) * 128u);
    cudaTriggerProgrammaticLaunchCompletion();
    dst[i] = r1;
    dst[i + 64] = r2;
}

// ----------------------------------------------------------------------------
// 6b. 融合 Split-K 归约 + 分组动态卷积（side=0）+ Delta 计算（支持核函数提前启动）
//     Reduces conv_partials[kSplitK, M, 512] -> conv_delta[M, 512] (keeping side=1 for
//     later conv_residual_rmsnorm) and caches side=0 in SMEM to compute h_in[M, 2048].
//     Grid: M, Block: 256.
// ----------------------------------------------------------------------------
template <int kSplitK, bool kEarly = false>
__global__ __launch_bounds__(256) void dflash2_reduce_grouped_conv_in_kernel(
    const __nv_bfloat16* __restrict__ u,             // [M, 2048]
    const float* __restrict__ conv_partials,         // [kSplitK, M, 512]
    const __nv_bfloat16* __restrict__ base_all,      // [2, 2, 2048]
    __nv_bfloat16* __restrict__ conv_delta_out,      // [M, 512]
    __nv_bfloat16* __restrict__ out,                 // [M, 2048]
    int num_tokens,
    int block_size) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= num_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int m = t % block_size;
    const int g = tid >> 1;

    // Prefetch immutable base_kernel weights before waiting on conv_proj split-K.
    const uint4 b0_vec = reinterpret_cast<const uint4*>(base_all)[tid];
    uint4 b1_vec{};
    if (m >= 1) {
        b1_vec = reinterpret_cast<const uint4*>(base_all + kDFlash2HiddenSize)[tid];
    }
    cudaGridDependencySynchronize();
    // The BF16 QKV and gate/up kernels wait before reading activations or reusing partials.
    if constexpr (kEarly) cudaTriggerProgrammaticLaunchCompletion();

    // Reduce both side=0 (col=tid) and side=1 (col=tid+256) in parallel across 256 threads.
    const size_t split_stride = static_cast<size_t>(num_tokens) * kDFlash2ConvProjRows;
    const size_t row_off = static_cast<size_t>(t) * kDFlash2ConvProjRows;
    float s0 = 0.0f;
    float s1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < kSplitK; ++s) {
        const float* p = conv_partials + static_cast<size_t>(s) * split_stride + row_off;
        s0 += p[tid];
        s1 += p[tid + 256];
    }
    const __nv_bfloat16 bf0 = __float2bfloat16_rn(s0);
    const __nv_bfloat16 bf1 = __float2bfloat16_rn(s1);
    conv_delta_out[row_off + tid] = bf0;
    conv_delta_out[row_off + tid + 256] = bf1;

    __shared__ float s_d0[256]; // [tap0(128), tap1(128)] for side=0
    s_d0[tid] = __bfloat162float(bf0);
    __syncthreads();

    const float d0 = s_d0[g];
    const uint4 u0_vec = reinterpret_cast<const uint4*>(
        u + static_cast<size_t>(t) * kDFlash2HiddenSize)[tid];
    const __nv_bfloat16* u0b = reinterpret_cast<const __nv_bfloat16*>(&u0_vec);
    const __nv_bfloat16* b0b = reinterpret_cast<const __nv_bfloat16*>(&b0_vec);

    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = (__bfloat162float(b0b[i]) + d0) * __bfloat162float(u0b[i]);
    }
    if (m >= 1) {
        const float d1 = s_d0[kDFlash2ConvGroups + g];
        const uint4 u1_vec = reinterpret_cast<const uint4*>(
            u + static_cast<size_t>(t - 1) * kDFlash2HiddenSize)[tid];
        const __nv_bfloat16* u1b = reinterpret_cast<const __nv_bfloat16*>(&u1_vec);
        const __nv_bfloat16* b1b = reinterpret_cast<const __nv_bfloat16*>(&b1_vec);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(__bfloat162float(b1b[i]) + d1, __bfloat162float(u1b[i]), acc[i]);
        }
    }

    uint4 out_vec;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_vec);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16_rn(acc[i]);
    }
    if constexpr (!kEarly) cudaTriggerProgrammaticLaunchCompletion();
    reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * kDFlash2HiddenSize)[tid] = out_vec;
}

// ----------------------------------------------------------------------------
// 6c. 融合 Split-K 归约 + 草稿 QKV 拆分 + QK-Norm + NeoX RoPE（支持核函数提前启动）
//     Grid: (M, 20 heads), Block: 64 threads.
// ----------------------------------------------------------------------------
template <int kSplitK>
__global__ __launch_bounds__(64) void dflash2_reduce_qkv_norm_rope_kernel(
    const float* __restrict__ qkv_partials,     // [kSplitK, M, 2560]
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    const int32_t* __restrict__ prefix_lens,    // [B]
    __nv_bfloat16* __restrict__ q_rot,          // [M, 16, 128]
    __nv_bfloat16* __restrict__ k_rot,          // [M, 2, 128]
    __nv_bfloat16* __restrict__ v_self,         // [M, 2, 128]
    int num_tokens,
    int block_size,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x); // 0..63
    if (t >= num_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const __nv_bfloat16* norm_w = (h < 16) ? q_norm_w : k_norm_w;
    float wn1 = 0.0f, wn2 = 0.0f;
    if (h < 18) {
        wn1 = __bfloat162float(norm_w[i]);
        wn2 = __bfloat162float(norm_w[i + 64]);
    }
    cudaGridDependencySynchronize();

    const size_t split_stride = static_cast<size_t>(num_tokens) * kDFlash2QkvFusedRows;
    const size_t elem_off = static_cast<size_t>(t) * kDFlash2QkvFusedRows + static_cast<size_t>(h) * 128u;
    float s1 = 0.0f;
    float s2 = 0.0f;
    #pragma unroll
    for (int s = 0; s < kSplitK; ++s) {
        const float* p = qkv_partials + static_cast<size_t>(s) * split_stride + elem_off;
        s1 += p[i];
        s2 += p[i + 64];
    }

    if (h >= 18) {
        const int kvh = h - 18;
        __nv_bfloat16* dst = v_self + (static_cast<size_t>(t) * 2u + static_cast<size_t>(kvh)) * 128u;
        cudaTriggerProgrammaticLaunchCompletion();
        dst[i] = __float2bfloat16_rn(s1);
        dst[i + 64] = __float2bfloat16_rn(s2);
        return;
    }

    // Exact BF16 rounding boundary matching separate qkv_proj + dflash2_qkv_norm_rope_kernel.
    const float x1 = __bfloat162float(__float2bfloat16_rn(s1));
    const float x2 = __bfloat162float(__float2bfloat16_rn(s2));
    float sq = x1 * x1 + x2 * x2;
    sq = dflash2_warp_sum(sq);

    __shared__ float s_w[2];
    if ((i & 31) == 0) s_w[i >> 5] = sq;
    __syncthreads();
    const float rstd = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float xn1 = __bfloat162float(__float2bfloat16_rn(x1 * rstd * wn1));
    const float xn2 = __bfloat162float(__float2bfloat16_rn(x2 * rstd * wn2));

    const int b = t / block_size;
    const int m = t - b * block_size;
    const int pos = prefix_lens[b] + m;

    float sin_a, cos_a;
    dflash2_rope_sincos(pos, i, sin_a, cos_a);
    const __nv_bfloat16 r1 = __float2bfloat16_rn(xn1 * cos_a - xn2 * sin_a);
    const __nv_bfloat16 r2 = __float2bfloat16_rn(xn2 * cos_a + xn1 * sin_a);

    __nv_bfloat16* dst = (h < 16)
        ? (q_rot + (static_cast<size_t>(t) * 16u + static_cast<size_t>(h)) * 128u)
        : (k_rot + (static_cast<size_t>(t) * 2u + static_cast<size_t>(h - 16)) * 128u);
    cudaTriggerProgrammaticLaunchCompletion();
    dst[i] = r1;
    dst[i + 64] = r2;
}

// Coherent post-ACQBULK global float4 load (prevents ptxas from emitting non-coherent
// LDG.E.128.CONSTANT or hoisting mutable producer reads above griddepcontrol.wait!).
__device__ __forceinline__ float4 df_ld_global_f4_pdl(const float* ptr) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

// ----------------------------------------------------------------------------
// 6d. 融合 Split-K 归约 + 分组动态卷积（side=1）+ 残差 + 下一层 RMSNorm（支持核函数提前启动）
//     Consumes L2-resident o_proj (kSplitK=2) or mlp_down_proj (kSplitK=3) FP32 partials
//     with ZERO extra launches and exact BF16 boundary parity!
//     Grid: M, Block: 256.
// ----------------------------------------------------------------------------
template <int kSplitK, bool kEarly = false>
__global__ __launch_bounds__(256) void dflash2_reduce_grouped_conv_residual_rmsnorm_kernel(
    const float* __restrict__ u_partials,          // [kSplitK, M, 2048]
    const __nv_bfloat16* __restrict__ delta_all,   // [M, 512]
    const __nv_bfloat16* __restrict__ base_all,    // [2, 2, 2048]
    __nv_bfloat16* __restrict__ residual_io,       // [M, 2048]
    const __nv_bfloat16* __restrict__ next_norm_w, // [2048]
    __nv_bfloat16* __restrict__ out_normed,        // [M, 2048]
    int num_tokens,
    int block_size,
    bool write_residual,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= num_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int m = t % block_size;
    const int g = tid >> 1;

    // Prefetch immutable conv base (side=1), next norm weight, AND already-ready delta_all + residual_io
    // before waiting on producer o_proj / mlp_down Split-K GEMM!
    constexpr size_t kBaseSide1 = 2u * kDFlash2HiddenSize;
    const uint4 b0_vec = reinterpret_cast<const uint4*>(base_all + kBaseSide1)[tid];
    uint4 b1_vec{};
    if (m >= 1) {
        b1_vec = reinterpret_cast<const uint4*>(base_all + kBaseSide1 + kDFlash2HiddenSize)[tid];
    }
    const uint4 nw_vec = reinterpret_cast<const uint4*>(next_norm_w)[tid];
    const size_t delta_off =
        static_cast<size_t>(t) * kDFlash2ConvProjRows + 2u * kDFlash2ConvGroups;
    const float d0 = __bfloat162float(delta_all[delta_off + g]);
    const float d1 = (m >= 1) ? __bfloat162float(delta_all[delta_off + kDFlash2ConvGroups + g]) : 0.0f;
    uint4* res_ptr = reinterpret_cast<uint4*>(
        residual_io + static_cast<size_t>(t) * kDFlash2HiddenSize) + tid;
    uint4 res_vec = *res_ptr;
    cudaGridDependencySynchronize();
    // Only the next fused convolution may prefetch. Keep the final handoff unchanged.
    if (kEarly && write_residual) cudaTriggerProgrammaticLaunchCompletion();
    asm volatile("" ::: "memory");

    const size_t split_stride = static_cast<size_t>(num_tokens) * kDFlash2HiddenSize;
    const size_t t0_off = static_cast<size_t>(t) * kDFlash2HiddenSize + static_cast<size_t>(tid) * 8u;

    float4 u0_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 u0_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < kSplitK; ++s) {
        const float* p = u_partials + static_cast<size_t>(s) * split_stride + t0_off;
        const float4 a = df_ld_global_f4_pdl(p);
        const float4 b = df_ld_global_f4_pdl(p + 4);
        u0_lo.x += a.x; u0_lo.y += a.y; u0_lo.z += a.z; u0_lo.w += a.w;
        u0_hi.x += b.x; u0_hi.y += b.y; u0_hi.z += b.z; u0_hi.w += b.w;
    }

    const __nv_bfloat16* b0b = reinterpret_cast<const __nv_bfloat16*>(&b0_vec);
    const float u0_arr[8] = {
        __bfloat162float(__float2bfloat16_rn(u0_lo.x)),
        __bfloat162float(__float2bfloat16_rn(u0_lo.y)),
        __bfloat162float(__float2bfloat16_rn(u0_lo.z)),
        __bfloat162float(__float2bfloat16_rn(u0_lo.w)),
        __bfloat162float(__float2bfloat16_rn(u0_hi.x)),
        __bfloat162float(__float2bfloat16_rn(u0_hi.y)),
        __bfloat162float(__float2bfloat16_rn(u0_hi.z)),
        __bfloat162float(__float2bfloat16_rn(u0_hi.w)),
    };

    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = (__bfloat162float(b0b[i]) + d0) * u0_arr[i];
    }

    if (m >= 1) {
        const size_t t1_off =
            static_cast<size_t>(t - 1) * kDFlash2HiddenSize + static_cast<size_t>(tid) * 8u;
        float4 u1_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 u1_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int s = 0; s < kSplitK; ++s) {
            const float* p = u_partials + static_cast<size_t>(s) * split_stride + t1_off;
            const float4 a = df_ld_global_f4_pdl(p);
            const float4 b = df_ld_global_f4_pdl(p + 4);
            u1_lo.x += a.x; u1_lo.y += a.y; u1_lo.z += a.z; u1_lo.w += a.w;
            u1_hi.x += b.x; u1_hi.y += b.y; u1_hi.z += b.z; u1_hi.w += b.w;
        }
        const __nv_bfloat16* b1b = reinterpret_cast<const __nv_bfloat16*>(&b1_vec);
        const float u1_arr[8] = {
            __bfloat162float(__float2bfloat16_rn(u1_lo.x)),
            __bfloat162float(__float2bfloat16_rn(u1_lo.y)),
            __bfloat162float(__float2bfloat16_rn(u1_lo.z)),
            __bfloat162float(__float2bfloat16_rn(u1_lo.w)),
            __bfloat162float(__float2bfloat16_rn(u1_hi.x)),
            __bfloat162float(__float2bfloat16_rn(u1_hi.y)),
            __bfloat162float(__float2bfloat16_rn(u1_hi.z)),
            __bfloat162float(__float2bfloat16_rn(u1_hi.w)),
        };
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(__bfloat162float(b1b[i]) + d1, u1_arr[i], acc[i]);
        }
    }

    __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res_vec);

    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float conv_bf16 = __bfloat162float(__float2bfloat16_rn(acc[i]));
        const __nv_bfloat16 x_new = __float2bfloat16_rn(__bfloat162float(rb[i]) + conv_bf16);
        rb[i] = x_new;
        xf[i] = __bfloat162float(x_new);
        sq = fmaf(xf[i], xf[i], sq);
    }
    if (write_residual) {
        *res_ptr = res_vec;
    }

    sq = dflash2_warp_sum(sq);
    __shared__ float s_warp_sq[8];
    if (lane == 0) s_warp_sq[warp_id] = sq;
    __syncthreads();

    const float tot_sq = (s_warp_sq[0] + s_warp_sq[1]) + (s_warp_sq[2] + s_warp_sq[3]) +
                         (s_warp_sq[4] + s_warp_sq[5]) + (s_warp_sq[6] + s_warp_sq[7]);
    const float rstd = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);
    if (!kEarly || !write_residual) cudaTriggerProgrammaticLaunchCompletion();

    const __nv_bfloat16* nwb = reinterpret_cast<const __nv_bfloat16*>(&nw_vec);
    uint4 out_vec;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_vec);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16_rn(xf[i] * rstd * __bfloat162float(nwb[i]));
    }
    reinterpret_cast<uint4*>(out_normed + static_cast<size_t>(t) * kDFlash2HiddenSize)[tid] = out_vec;
}

// ----------------------------------------------------------------------------
// 7. SM120 Tensor Core 因果滑动窗口 GQA（W=2048，16:2，Split-K，支持核函数提前启动）
//    第一步 Grid: (B * 2 个 KV 头, max_split_k)，Block: 256 线程（8 个线程束 = 4 个 Q 组 x 2 个 D 半区）
//      - q_grp  = warp_id >> 1 (0..3): owns 2 Q heads x 8 token rows = 16 Q rows (100% m16 TC width!)
//      - d_half = warp_id & 1  (0..1): owns 64 output cols (8 n8 tiles, 32 FP32 accum regs/thread)
//    SMEM: 24 KiB XOR-swizzled (0 bank conflicts, 3 CTAs/SM with MaxShared carveout, REG <= 80).
//    Strict IEEE FP32 accumulation (HMMA.16816.F32.BF16, TF32:0) & base-2 online softmax.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 3) void dflash2_sliding_gqa_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_rot,        // [B * blk, 16, 128]
    const __nv_bfloat16* __restrict__ k_self,       // [B * blk, 2, 128]
    const __nv_bfloat16* __restrict__ v_self,       // [B * blk, 2, 128]
    const __nv_bfloat16* __restrict__ k_cache,      // [max_slots, 5, 2, 2048, 128]
    const __nv_bfloat16* __restrict__ v_cache,      // [max_slots, 5, 2, 2048, 128]
    const int32_t* __restrict__ kv_slots,           // [B]
    const int32_t* __restrict__ prefix_lens,        // [B]
    const int32_t* __restrict__ kv_valid_starts,    // [B] nullable
    float* __restrict__ partial_acc,                // [B * blk, 16, split_k, 128]
    float* __restrict__ partial_m,                  // [B * blk, 16, split_k]
    float* __restrict__ partial_l,                  // [B * blk, 16, split_k]
    int layer_idx,
    int batch_size,
    int block_size,
    int split_k) {
    const int b_kvh = static_cast<int>(blockIdx.x);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int b = b_kvh >> 1;
    const int kvh = b_kvh & 1;
    if (b >= batch_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int P = prefix_lens[b];
    const int vstart = kv_valid_starts ? kv_valid_starts[b] : 0;
    const int w_lo = (P > static_cast<int>(kDFlash2WindowLeft))
                         ? (P - static_cast<int>(kDFlash2WindowLeft))
                         : 0;
    const int ctx_lo = (vstart > w_lo) ? vstart : w_lo;
    const int num_ctx = (P > ctx_lo) ? (P - ctx_lo) : 0;
    const int total_kv = num_ctx + block_size;
    const int eff_splits = dflash2_effective_splits(total_kv, split_k);

    if (split_idx >= eff_splits) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;      // 0..31
    const int q_grp = warp_id >> 1; // 0..3
    const int d_half = warp_id & 1; // 0..1
    const int g = lane >> 2;        // 0..7 (token row m within block_size)
    const int t = lane & 3;         // 0..3 (pair index within 8-col MMA tile)

    const int qh0 = kvh * 8 + q_grp * 2;

    // 16-aligned tile distribution across eff_splits: eliminates misaligned 1-key tail tiles
    // on interior splits (e.g. P=256: 7/8 splits do 2 branchless tiles instead of 3; P=2048:
    // 31/32 splits do 4 branchless tiles instead of 5!).
    const int num_tiles16 = (total_kv + 15) >> 4;
    const int base_tiles = num_tiles16 / eff_splits;
    const int rem_tiles = num_tiles16 - base_tiles * eff_splits;
    const int tile_beg = split_idx * base_tiles + ((split_idx < rem_tiles) ? split_idx : rem_tiles);
    const int tile_cnt = base_tiles + ((split_idx < rem_tiles) ? 1 : 0);
    const int kv_beg = tile_beg << 4;
    const int kv_end_raw = (tile_beg + tile_cnt) << 4;
    const int kv_end = (kv_end_raw < total_kv) ? kv_end_raw : total_kv;

    if (kv_beg >= kv_end) {
        if (d_half == 0 && t == 0 && g < block_size) {
            const size_t ml_idx0 =
                (static_cast<size_t>(b * block_size + g) * 16u + static_cast<size_t>(qh0)) *
                    static_cast<size_t>(split_k) +
                static_cast<size_t>(split_idx);
            const size_t ml_idx1 = ml_idx0 + static_cast<size_t>(split_k);
            partial_m[ml_idx0] = -INFINITY;
            partial_l[ml_idx0] = 0.0f;
            partial_m[ml_idx1] = -INFINITY;
            partial_l[ml_idx1] = 0.0f;
        }
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    cudaGridDependencySynchronize();

    __shared__ __align__(128) __nv_bfloat16 s_q[64][128]; // 16 KiB: [qh_loc * 8 + m, d_swz]
    __shared__ __align__(128) __nv_bfloat16 s_k[16][128]; //  4 KiB: [n, d_swz]
    __shared__ __align__(128) __nv_bfloat16 s_v[16][128]; //  4 KiB: [n, d_swz]

    // Cooperatively load Q into XOR-swizzled s_q[64][128], zero-padding m >= block_size.
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int u = tid + iter * 256;
        const int row = u >> 4; // 0..63
        const int c8 = u & 15;  // 0..15
        const int qh_loc = row >> 3;
        const int m_idx = row & 7;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (m_idx < block_size) {
            const int abs_qh = kvh * 8 + qh_loc;
            const size_t src_off =
                (static_cast<size_t>(b * block_size + m_idx) * 16u + static_cast<size_t>(abs_qh)) *
                    128u +
                static_cast<size_t>(c8) * 8u;
            val = *reinterpret_cast<const uint4*>(q_rot + src_off);
        }
        *reinterpret_cast<uint4*>(&s_q[row][df_swz_c8(row, c8) * 8]) = val;
    }
    __syncthreads();

    // Per-lane accumulators for 2 rows (qh0, qh1) at token m = g across 64 output cols (8 n8 tiles).
    float acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }
    float m_max0 = -INFINITY;
    float m_max1 = -INFINITY;
    float l_sum0 = 0.0f;
    float l_sum1 = 0.0f;

    const int kv_slot = kv_slots[b];
    const size_t ring_base =
        static_cast<size_t>(kv_slot) * kDFlash2KvHalfSlotElems +
        (static_cast<size_t>(layer_idx) * kDFlash2NumKVHeads + static_cast<size_t>(kvh)) *
            kDFlash2SlidingWindow * kDFlash2HeadDim;

    // Precomputed lane indices for warp-uniform 256-bit cooperative KV loads (warps 0..3 -> K, 4..7 -> V)
    // and zero-bank-conflict ldmatrix instructions.
    const int is_v = tid >> 7;           // 0 for warps 0..3 (K), 1 for warps 4..7 (V)
    const int load_r = (tid & 127) >> 3; // 0..15
    const int load_c16 = tid & 7;        // 0..7 (32-byte chunk = 16 BF16 = 2x c8)
    const int load_c8_a_swz = df_swz_c8(load_r, load_c16 * 2);
    const int load_c8_b_swz = df_swz_c8(load_r, load_c16 * 2 + 1);
    const __nv_bfloat16* kv_cache_ptr = (is_v ? v_cache : k_cache) + ring_base;
    const __nv_bfloat16* kv_self_ptr = is_v ? v_self : k_self;
    __nv_bfloat16 (*s_kv_dst)[128] = is_v ? s_v : s_k;

    const int q_ld_row = q_grp * 16 + (lane & 15);
    const int q_ld_c8_off = lane >> 4; // 0 or 1

    const int k_ld_row = ((lane >> 4) << 3) | (lane & 7); // 0..7 for 0..15, 8..15 for 16..31
    const int k_ld_c8_off = (lane >> 3) & 1;              // 0 or 1

    const int v_ld_row = lane & 15;
    const int v_ld_c8_off = lane >> 4; // 0 or 1
    const int d_col8_base = d_half * 8;

    const int q_pos = P + g;
    const int r_key0 = 2 * t;
    const int r_key1 = 2 * t + 1;
    const int r_key2 = 8 + 2 * t;
    const int r_key3 = 8 + 2 * t + 1;

    constexpr float kAttnScaleLog2e = kDFlash2AttnScale * 1.4426950408889634074f;

    for (int tile_base = kv_beg; tile_base < kv_end; tile_base += 16) {
        const int tile_len = (kv_end - tile_base < 16) ? (kv_end - tile_base) : 16;

        // 1. 通过 SM120 256 位 L1::no_allocate.L2::evict_normal 协同读取 16x128 的 K 与 V 分块。
        //    Warps 0..3 load K, warps 4..7 load V (1x LDG.E.NA.256 per thread, zero warp divergence).
        //    Zero-pad rows >= tile_len so PV MMA never touches uninitialized SMEM.
        uint4 kv_a = make_uint4(0u, 0u, 0u, 0u);
        uint4 kv_b = make_uint4(0u, 0u, 0u, 0u);
        if (load_r < tile_len) {
            const int idx = tile_base + load_r;
            const __nv_bfloat16* src;
            if (idx < num_ctx) {
                const int kp = ctx_lo + idx;
                const size_t ring_idx = static_cast<size_t>(kp) & (kDFlash2SlidingWindow - 1u);
                src = kv_cache_ptr + ring_idx * 128u + static_cast<size_t>(load_c16) * 16u;
            } else {
                const int j = idx - num_ctx;
                src = kv_self_ptr +
                      (static_cast<size_t>(b * block_size + j) * 2u + static_cast<size_t>(kvh)) * 128u +
                      static_cast<size_t>(load_c16) * 16u;
            }
            df_ld_na_en_v8(src, kv_a, kv_b);
        }
        *reinterpret_cast<uint4*>(&s_kv_dst[load_r][load_c8_a_swz * 8]) = kv_a;
        *reinterpret_cast<uint4*>(&s_kv_dst[load_r][load_c8_b_swz * 8]) = kv_b;
        __syncthreads();

        // 2. QK^T: [16, 128] @ [16, 128]^T -> [16, 16] FP32 (8 K-steps x 2 n8 tiles = 16 HMMAs)
        float s0_0 = 0.0f, s0_1 = 0.0f, s1_0 = 0.0f, s1_1 = 0.0f; // n_tile = 0 (keys 0..7)
        float s0_2 = 0.0f, s0_3 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f; // n_tile = 1 (keys 8..15)

        #pragma unroll
        for (int k8 = 0; k8 < 16; k8 += 2) {
            uint32_t qa0, qa1, qa2, qa3;
            uint32_t kb0, kb1, kb2, kb3;
            df_ldmatrix_m8n8_x4(
                qa0, qa1, qa2, qa3,
                &s_q[q_ld_row][df_swz_c8(q_ld_row, k8 + q_ld_c8_off) * 8]);
            df_ldmatrix_m8n8_x4(
                kb0, kb1, kb2, kb3,
                &s_k[k_ld_row][df_swz_c8(k_ld_row, k8 + k_ld_c8_off) * 8]);
            df_mma_m16n8k16_bf16_f32(s0_0, s0_1, s1_0, s1_1, qa0, qa1, qa2, qa3, kb0, kb1);
            df_mma_m16n8k16_bf16_f32(s0_2, s0_3, s1_2, s1_3, qa0, qa1, qa2, qa3, kb2, kb3);
        }

        // 3. Scale, mask (causal + sliding window <= 2047), and base-2 online softmax.
        const bool all_in_window =
            (tile_len == 16) &&
            (tile_base + 16 <= num_ctx) &&
            ((P + block_size - 1) - (ctx_lo + tile_base) <= static_cast<int>(kDFlash2WindowLeft));

        float alpha0, alpha1;
        uint32_t pa0, pa1, pa2, pa3;

        if (all_in_window) {
            // Branchless interior fast path: all 16 keys are strictly valid for all m < block_size.
            s0_0 *= kAttnScaleLog2e;
            s0_1 *= kAttnScaleLog2e;
            s0_2 *= kAttnScaleLog2e;
            s0_3 *= kAttnScaleLog2e;
            s1_0 *= kAttnScaleLog2e;
            s1_1 *= kAttnScaleLog2e;
            s1_2 *= kAttnScaleLog2e;
            s1_3 *= kAttnScaleLog2e;

            const float m_tile0 = df_row4_max(fmaxf(fmaxf(s0_0, s0_1), fmaxf(s0_2, s0_3)));
            const float m_tile1 = df_row4_max(fmaxf(fmaxf(s1_0, s1_1), fmaxf(s1_2, s1_3)));

            const float m_new0 = fmaxf(m_max0, m_tile0);
            const float m_new1 = fmaxf(m_max1, m_tile1);

            alpha0 = (l_sum0 == 0.0f) ? 1.0f : exp2f(m_max0 - m_new0);
            alpha1 = (l_sum1 == 0.0f) ? 1.0f : exp2f(m_max1 - m_new1);

            const float p0_0 = exp2f(s0_0 - m_new0);
            const float p0_1 = exp2f(s0_1 - m_new0);
            const float p0_2 = exp2f(s0_2 - m_new0);
            const float p0_3 = exp2f(s0_3 - m_new0);

            const float p1_0 = exp2f(s1_0 - m_new1);
            const float p1_1 = exp2f(s1_1 - m_new1);
            const float p1_2 = exp2f(s1_2 - m_new1);
            const float p1_3 = exp2f(s1_3 - m_new1);

            // Pack P directly into m16n8k16 A-fragment (0 shuffles!) and sum consistent BF16 weights.
            const __nv_bfloat162 pf0 = __floats2bfloat162_rn(p0_0, p0_1);
            const __nv_bfloat162 pf2 = __floats2bfloat162_rn(p0_2, p0_3);
            pa0 = *reinterpret_cast<const uint32_t*>(&pf0);
            pa2 = *reinterpret_cast<const uint32_t*>(&pf2);
            {
                const float2 q0_01 = __bfloat1622float2(pf0);
                const float2 q0_23 = __bfloat1622float2(pf2);
                const float l_tile0 = df_row4_sum((q0_01.x + q0_01.y) + (q0_23.x + q0_23.y));
                l_sum0 = fmaf(l_sum0, alpha0, l_tile0);
            }

            const __nv_bfloat162 pf1 = __floats2bfloat162_rn(p1_0, p1_1);
            const __nv_bfloat162 pf3 = __floats2bfloat162_rn(p1_2, p1_3);
            pa1 = *reinterpret_cast<const uint32_t*>(&pf1);
            pa3 = *reinterpret_cast<const uint32_t*>(&pf3);
            {
                const float2 q1_01 = __bfloat1622float2(pf1);
                const float2 q1_23 = __bfloat1622float2(pf3);
                const float l_tile1 = df_row4_sum((q1_01.x + q1_01.y) + (q1_23.x + q1_23.y));
                l_sum1 = fmaf(l_sum1, alpha1, l_tile1);
            }

            m_max0 = m_new0;
            m_max1 = m_new1;
        } else {
            auto key_valid = [&](int r) -> bool {
                if (r >= tile_len) return false;
                const int idx = tile_base + r;
                const int k_pos = (idx < num_ctx) ? (ctx_lo + idx) : (P + (idx - num_ctx));
                return (k_pos <= q_pos) && ((q_pos - k_pos) <= static_cast<int>(kDFlash2WindowLeft));
            };
            const bool v0 = key_valid(r_key0);
            const bool v1 = key_valid(r_key1);
            const bool v2 = key_valid(r_key2);
            const bool v3 = key_valid(r_key3);

            s0_0 = v0 ? (s0_0 * kAttnScaleLog2e) : -INFINITY;
            s0_1 = v1 ? (s0_1 * kAttnScaleLog2e) : -INFINITY;
            s0_2 = v2 ? (s0_2 * kAttnScaleLog2e) : -INFINITY;
            s0_3 = v3 ? (s0_3 * kAttnScaleLog2e) : -INFINITY;

            s1_0 = v0 ? (s1_0 * kAttnScaleLog2e) : -INFINITY;
            s1_1 = v1 ? (s1_1 * kAttnScaleLog2e) : -INFINITY;
            s1_2 = v2 ? (s1_2 * kAttnScaleLog2e) : -INFINITY;
            s1_3 = v3 ? (s1_3 * kAttnScaleLog2e) : -INFINITY;

            const float m_tile0 = df_row4_max(fmaxf(fmaxf(s0_0, s0_1), fmaxf(s0_2, s0_3)));
            const float m_tile1 = df_row4_max(fmaxf(fmaxf(s1_0, s1_1), fmaxf(s1_2, s1_3)));

            // Fully branchless, warp-uniform softmax update (all 32 lanes participate in shfl_xor_sync;
            // all-masked rows keep m_max = -INF, l_sum = 0, alpha = 1, p = 0 with zero NaN).
            const bool has_valid0 = (m_tile0 > -INFINITY);
            const bool has_valid1 = (m_tile1 > -INFINITY);

            const float m_new0 = has_valid0 ? fmaxf(m_max0, m_tile0) : m_max0;
            const float m_new1 = has_valid1 ? fmaxf(m_max1, m_tile1) : m_max1;

            const float m_ref0 = has_valid0 ? m_new0 : 0.0f;
            const float m_ref1 = has_valid1 ? m_new1 : 0.0f;

            alpha0 = (has_valid0 && l_sum0 > 0.0f) ? exp2f(m_max0 - m_ref0) : 1.0f;
            alpha1 = (has_valid1 && l_sum1 > 0.0f) ? exp2f(m_max1 - m_ref1) : 1.0f;

            const float p0_0 = has_valid0 ? exp2f(s0_0 - m_ref0) : 0.0f;
            const float p0_1 = has_valid0 ? exp2f(s0_1 - m_ref0) : 0.0f;
            const float p0_2 = has_valid0 ? exp2f(s0_2 - m_ref0) : 0.0f;
            const float p0_3 = has_valid0 ? exp2f(s0_3 - m_ref0) : 0.0f;

            const float p1_0 = has_valid1 ? exp2f(s1_0 - m_ref1) : 0.0f;
            const float p1_1 = has_valid1 ? exp2f(s1_1 - m_ref1) : 0.0f;
            const float p1_2 = has_valid1 ? exp2f(s1_2 - m_ref1) : 0.0f;
            const float p1_3 = has_valid1 ? exp2f(s1_3 - m_ref1) : 0.0f;

            const __nv_bfloat162 pf0 = __floats2bfloat162_rn(p0_0, p0_1);
            const __nv_bfloat162 pf2 = __floats2bfloat162_rn(p0_2, p0_3);
            pa0 = *reinterpret_cast<const uint32_t*>(&pf0);
            pa2 = *reinterpret_cast<const uint32_t*>(&pf2);
            {
                const float2 q0_01 = __bfloat1622float2(pf0);
                const float2 q0_23 = __bfloat1622float2(pf2);
                const float l_tile0 = df_row4_sum((q0_01.x + q0_01.y) + (q0_23.x + q0_23.y));
                l_sum0 = fmaf(l_sum0, alpha0, l_tile0);
            }

            const __nv_bfloat162 pf1 = __floats2bfloat162_rn(p1_0, p1_1);
            const __nv_bfloat162 pf3 = __floats2bfloat162_rn(p1_2, p1_3);
            pa1 = *reinterpret_cast<const uint32_t*>(&pf1);
            pa3 = *reinterpret_cast<const uint32_t*>(&pf3);
            {
                const float2 q1_01 = __bfloat1622float2(pf1);
                const float2 q1_23 = __bfloat1622float2(pf3);
                const float l_tile1 = df_row4_sum((q1_01.x + q1_01.y) + (q1_23.x + q1_23.y));
                l_sum1 = fmaf(l_sum1, alpha1, l_tile1);
            }

            m_max0 = m_new0;
            m_max1 = m_new1;
        }

        // 4. Rescale running FP32 accumulators before PV MMA.
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt][0] *= alpha0;
            acc[nt][1] *= alpha0;
            acc[nt][2] *= alpha1;
            acc[nt][3] *= alpha1;
        }

        // 5. PV: [16, 16] @ [16, 64] -> [16, 64] FP32 (4x ldmatrix.x4.trans + 8 HMMAs)
        #pragma unroll
        for (int nt2 = 0; nt2 < 4; ++nt2) {
            const int col8 = d_col8_base + nt2 * 2;
            uint32_t vb0, vb1, vb2, vb3;
            df_ldmatrix_m8n8_x4_trans(
                vb0, vb1, vb2, vb3,
                &s_v[v_ld_row][df_swz_c8(v_ld_row, col8 + v_ld_c8_off) * 8]);
            df_mma_m16n8k16_bf16_f32(
                acc[nt2 * 2 + 0][0], acc[nt2 * 2 + 0][1],
                acc[nt2 * 2 + 0][2], acc[nt2 * 2 + 0][3],
                pa0, pa1, pa2, pa3, vb0, vb1);
            df_mma_m16n8k16_bf16_f32(
                acc[nt2 * 2 + 1][0], acc[nt2 * 2 + 1][1],
                acc[nt2 * 2 + 1][2], acc[nt2 * 2 + 1][3],
                pa0, pa1, pa2, pa3, vb2, vb3);
        }

        __syncthreads();
    }

    // 6. Trigger downstream reduce CTA launch early, then scatter partial outputs.
    cudaTriggerProgrammaticLaunchCompletion();
    if (g < block_size) {
        const size_t ml_idx0 =
            (static_cast<size_t>(b * block_size + g) * 16u + static_cast<size_t>(qh0)) *
                static_cast<size_t>(split_k) +
            static_cast<size_t>(split_idx);
        const size_t ml_idx1 = ml_idx0 + static_cast<size_t>(split_k);
        const size_t acc_base0 = ml_idx0 * 128u + static_cast<size_t>(d_half * 64 + 2 * t);
        const size_t acc_base1 = ml_idx1 * 128u + static_cast<size_t>(d_half * 64 + 2 * t);

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const size_t col_off = static_cast<size_t>(nt) * 8u;
            *reinterpret_cast<float2*>(partial_acc + acc_base0 + col_off) =
                make_float2(acc[nt][0], acc[nt][1]);
            *reinterpret_cast<float2*>(partial_acc + acc_base1 + col_off) =
                make_float2(acc[nt][2], acc[nt][3]);
        }

        if (d_half == 0 && t == 0) {
            partial_m[ml_idx0] = m_max0;
            partial_l[ml_idx0] = l_sum0;
            partial_m[ml_idx1] = m_max1;
            partial_l[ml_idx1] = l_sum1;
        }
    }
}

// 第二步归约：Grid (B * block_size, 16 个 Q 头)，Block: 128 线程（4 个线程束 x 32 通道 x float4）。
// Four warps process eff_splits in parallel using coalesced 128-bit loads.
template <bool kEarly>
__global__ __launch_bounds__(128) void dflash2_sliding_gqa_reduce_kernel(
    const float* __restrict__ partial_acc,       // [M, 16, split_k, 128]
    const float* __restrict__ partial_m,         // [M, 16, split_k]
    const float* __restrict__ partial_l,         // [M, 16, split_k]
    const int32_t* __restrict__ prefix_lens,     // [B]
    const int32_t* __restrict__ kv_valid_starts, // [B] nullable
    __nv_bfloat16* __restrict__ attn_out,        // [M, 16 * 128]
    int num_tokens,
    int block_size,
    int split_k) {
    const int t = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    if (t >= num_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..3 (split-K worker)
    const int lane = tid & 31;    // 0..31 (4 head dims per lane -> 128 dims)

    const int b = t / block_size;
    const int P = prefix_lens[b];
    const int vstart = kv_valid_starts ? kv_valid_starts[b] : 0;
    const int w_lo = (P > static_cast<int>(kDFlash2WindowLeft))
                         ? (P - static_cast<int>(kDFlash2WindowLeft))
                         : 0;
    const int ctx_lo = (vstart > w_lo) ? vstart : w_lo;
    const int num_ctx = (P > ctx_lo) ? (P - ctx_lo) : 0;
    const int eff_splits = dflash2_effective_splits(num_ctx + block_size, split_k);

    cudaGridDependencySynchronize();

    const size_t base_ml = (static_cast<size_t>(t) * 16u + static_cast<size_t>(qh)) *
                           static_cast<size_t>(split_k);
    __nv_bfloat16* out_ptr =
        attn_out + (static_cast<size_t>(t) * 16u + static_cast<size_t>(qh)) * 128u +
        static_cast<size_t>(lane) * 4u;

    if (eff_splits == 1) {
        cudaTriggerProgrammaticLaunchCompletion();
        if (warp_id == 0) {
            const float l_tot = partial_l[base_ml];
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            const float4 a = *reinterpret_cast<const float4*>(
                partial_acc + base_ml * 128u + static_cast<size_t>(lane) * 4u);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(a.x * inv_l, a.y * inv_l);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(a.z * inv_l, a.w * inv_l);
            *reinterpret_cast<uint2*>(out_ptr) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&b01),
                *reinterpret_cast<const uint32_t*>(&b23));
        }
        return;
    }

    // The BF16 output projection waits before reading attn_out.
    if (kEarly && num_tokens <= 32) cudaTriggerProgrammaticLaunchCompletion();
    float m_w = -INFINITY;
    float l_w = 0.0f;
    float4 acc_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = warp_id; s < eff_splits; s += 4) {
        const float ls = partial_l[base_ml + static_cast<size_t>(s)];
        if (ls <= 0.0f) continue;
        const float ms = partial_m[base_ml + static_cast<size_t>(s)];
        const float4 vs = *reinterpret_cast<const float4*>(
            partial_acc + (base_ml + static_cast<size_t>(s)) * 128u + static_cast<size_t>(lane) * 4u);
        const float m_new = fmaxf(m_w, ms);
        const float alpha_prev = (l_w == 0.0f) ? 0.0f : exp2f(m_w - m_new);
        const float alpha_cur = exp2f(ms - m_new);
        l_w = fmaf(l_w, alpha_prev, ls * alpha_cur);
        acc_w.x = fmaf(acc_w.x, alpha_prev, vs.x * alpha_cur);
        acc_w.y = fmaf(acc_w.y, alpha_prev, vs.y * alpha_cur);
        acc_w.z = fmaf(acc_w.z, alpha_prev, vs.z * alpha_cur);
        acc_w.w = fmaf(acc_w.w, alpha_prev, vs.w * alpha_cur);
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float4 s_acc[4][32];
    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    s_acc[warp_id][lane] = acc_w;
    __syncthreads();

    if (warp_id == 0) {
        float m_tot = -INFINITY;
        float l_tot = 0.0f;
        float4 acc_tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float lw = s_l[w];
            if (lw <= 0.0f) continue;
            const float mw = s_m[w];
            const float4 vw = s_acc[w][lane];
            const float m_new = fmaxf(m_tot, mw);
            const float alpha_prev = (l_tot == 0.0f) ? 0.0f : exp2f(m_tot - m_new);
            const float alpha_cur = exp2f(mw - m_new);
            l_tot = fmaf(l_tot, alpha_prev, lw * alpha_cur);
            acc_tot.x = fmaf(acc_tot.x, alpha_prev, vw.x * alpha_cur);
            acc_tot.y = fmaf(acc_tot.y, alpha_prev, vw.y * alpha_cur);
            acc_tot.z = fmaf(acc_tot.z, alpha_prev, vw.z * alpha_cur);
            acc_tot.w = fmaf(acc_tot.w, alpha_prev, vw.w * alpha_cur);
            m_tot = m_new;
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(acc_tot.x * inv_l, acc_tot.y * inv_l);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(acc_tot.z * inv_l, acc_tot.w * inv_l);
        *reinterpret_cast<uint2*>(out_ptr) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&b01),
            *reinterpret_cast<const uint32_t*>(&b23));
    }
    __syncthreads();
    if (!kEarly || num_tokens > 32) cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 8. SwiGLU：mlp_mid [M, 6144] = BF16(SiLU(FP32(gate)) * FP32(up))（支持核函数提前启动）
//    Input gate_up [M, 12288] = [gate(6144), up(6144)]
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash2_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [M, 12288]
    __nv_bfloat16* __restrict__ mlp_mid,       // [M, 6144]
    int num_tokens) {
    const int row = static_cast<int>(blockIdx.x) / 3;
    const int chunk = static_cast<int>(blockIdx.x) - row * 3;
    if (row >= num_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int col_u4 = chunk * 256 + static_cast<int>(threadIdx.x); // 0..767

    cudaGridDependencySynchronize();

    const __nv_bfloat16* row_base = gate_up + static_cast<size_t>(row) * kDFlash2GateUpFusedRows;
    const uint4 g_vec = reinterpret_cast<const uint4*>(row_base)[col_u4];
    const uint4 u_vec = reinterpret_cast<const uint4*>(row_base + kDFlash2IntermediateSize)[col_u4];

    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&g_vec);
    const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&u_vec);

    uint4 out_vec;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_vec);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = __bfloat162float(gb[i]);
        const float silu = g / (1.0f + expf(-g));
        ob[i] = __float2bfloat16_rn(silu * __bfloat162float(ub[i]));
    }
    reinterpret_cast<uint4*>(mlp_mid + static_cast<size_t>(row) * kDFlash2IntermediateSize)[col_u4] =
        out_vec;
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 9. 从 final_hidden [B, block_size, 2048] 压缩提取 pred_hidden [B, block_size - 1, 2048]（支持核函数提前启动）
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash2_extract_pred_hidden_kernel(
    const __nv_bfloat16* __restrict__ final_hidden,
    __nv_bfloat16* __restrict__ pred_hidden,
    int batch_size,
    int block_size) {
    const int gamma = block_size - 1;
    const int dst_row = static_cast<int>(blockIdx.x);
    if (dst_row >= batch_size * gamma) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    cudaGridDependencySynchronize();
    const int b = dst_row / gamma;
    const int e = dst_row - b * gamma;
    const int src_row = b * block_size + (e + 1);
    const int tid = static_cast<int>(threadIdx.x);

    cudaTriggerProgrammaticLaunchCompletion();
    reinterpret_cast<uint4*>(pred_hidden + static_cast<size_t>(dst_row) * kDFlash2HiddenSize)[tid] =
        reinterpret_cast<const uint4*>(final_hidden + static_cast<size_t>(src_row) * kDFlash2HiddenSize)[tid];
}

// ----------------------------------------------------------------------------
// 10b. 单并发双分支树低秩候选路径选择器（R = 256，K = 16，支持核函数提前启动）
//      Reuses the exact same 256T (16 cands x 16 lanes) parallel codebook scoring
//      architecture as dflash2_candidate_selector_kernel:
//      - Step e = 0 (shared anchor): emits Branch A (top-1 / draw from q_A) and
//        distinct Branch B (2nd-highest score in greedy; without-replacement draw
//        from q_B = norm(q_A \ {a0}) in stochastic, fallback one-hot 2nd-best).
//      - Steps e = 1..gamma-1: independent bigram walks for Branch A then Branch B
//        reusing the L2-prefetched succ_codebook rows.
//      Grid: 1 block, Block: 256 threads. STACK:0, LOCAL:0, LDL/STL:0.
// ----------------------------------------------------------------------------
template<bool AdaptiveSplit>
__global__ __launch_bounds__(256) void dflash2_candidate_selector_tree2_kernel(
    const __nv_bfloat16* __restrict__ hp,            // [gamma, 256]
    const int32_t* __restrict__ cand_ids,            // [gamma, 16]
    const float* __restrict__ unary_vals,            // [gamma, 16]
    const __nv_bfloat16* __restrict__ pred_codebook, // [248320, 256]
    const __nv_bfloat16* __restrict__ succ_codebook, // [248320, 256]
    const int32_t* __restrict__ anchor_token_ids,    // [1]
    bool greedy,
    const float* __restrict__ temperatures,          // nullable [1]
    const float* __restrict__ top_ps,                // nullable [1]
    const double* __restrict__ selector_uniforms_a,  // nullable [gamma]
    const double* __restrict__ selector_uniforms_b,  // nullable [gamma]
    int32_t* __restrict__ out_draft_tokens_a,        // [gamma]
    int32_t* __restrict__ out_draft_tokens_b,        // [gamma]
    float* __restrict__ out_draft_probs_a,           // nullable [gamma, 16]
    float* __restrict__ out_draft_probs_b,           // nullable [gamma_b, 16]
    float* __restrict__ out_expected_accept,         // nullable [1]
    float* __restrict__ out_router_metrics,          // nullable [3]: {E_lin4, E_tree, E_lin8}
    int gamma) {
    if (blockIdx.x != 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    cudaGridDependencySynchronize();

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int cand = tid >> 4;                      // 0..15
    const int lane16 = tid & 15;                    // 0..15

    __shared__ float s_ctx[256];
    __shared__ float s_scores[16];
    __shared__ double s_probs[16];
    __shared__ int s_order[16];
    __shared__ int32_t s_prev_tok;
    __shared__ int32_t s_branch_start[2];

    if (tid == 0) {
        s_prev_tok = anchor_token_ids[0];
    }

    // Parallel GDDR7 -> L2 prefetch of ALL gamma * 16 random succ_codebook rows (24 KiB for blk=4).
    if ((lane16 & 3) == 0) {
        #pragma unroll 1
        for (int pe = 0; pe < gamma; ++pe) {
            const size_t cb = static_cast<size_t>(pe) * kDFlash2SelectorTopK;
            const int32_t pcid = cand_ids[cb + static_cast<size_t>(cand)];
            const void* addr = succ_codebook + static_cast<size_t>(pcid) * kDFlash2SelectorRank +
                               static_cast<size_t>(lane16) * 16u;
            asm volatile("prefetch.global.L2 [%0];\n" :: "l"(addr));
        }
    }
    __syncthreads();

    const float temp = (temperatures != nullptr) ? temperatures[0] : 0.0f;
    const float top_p = (top_ps != nullptr) ? top_ps[0] : 1.0f;
    const bool use_greedy = AdaptiveSplit || greedy || !(temp > 0.0f);
    const int gamma_b = (out_router_metrics != nullptr && gamma > 3) ? 3 : gamma;
    double best_gain = 0.0;
    double running_prod = 1.0;
    double exp_acc = 0.0;
    double exp_lin4 = 0.0;
    double exp_b = 0.0;
    double p_b0_saved = 0.0;

    // A walks the whole chain. B continues after its split token, which
    // is always at the root for stochastic draws and fixed-root greedy.
    #pragma unroll 1
    for (int br = 0; br < 2; ++br) {
        if (br == 1) {
            if (tid == 0) {
                s_prev_tok = s_branch_start[1];
                running_prod = p_b0_saved;
                exp_b = p_b0_saved;
            }
            __syncthreads();
        }
        int32_t* dst_toks = (br == 0) ? out_draft_tokens_a : out_draft_tokens_b;
        float* dst_probs = (br == 0) ? out_draft_probs_a : out_draft_probs_b;
        const double* br_uniforms = (br == 0) ? selector_uniforms_a : selector_uniforms_b;
        const int e_start = (br == 0) ? 0 : (AdaptiveSplit ? s_branch_start[0] + 1 : 1);
        const int e_end = (br == 0) ? gamma : gamma_b;

        #pragma unroll 1
        for (int e = e_start; e < e_end; ++e) {
            const int32_t prev_tok = s_prev_tok;
            const size_t hp_base = static_cast<size_t>(e) * kDFlash2SelectorRank;
            const size_t cand_base = static_cast<size_t>(e) * kDFlash2SelectorTopK;
            const int32_t cid = cand_ids[cand_base + static_cast<size_t>(cand)];
            const __nv_bfloat16* succ_row =
                succ_codebook + static_cast<size_t>(cid) * kDFlash2SelectorRank +
                static_cast<size_t>(lane16) * 16u;

            const uint4 s0_u4 = reinterpret_cast<const uint4*>(succ_row)[0];
            const uint4 s1_u4 = reinterpret_cast<const uint4*>(succ_row)[1];

            const float p_val = __bfloat162float(
                pred_codebook[static_cast<size_t>(prev_tok) * kDFlash2SelectorRank + static_cast<size_t>(tid)]);
            const float h_val = __bfloat162float(hp[hp_base + static_cast<size_t>(tid)]);
            s_ctx[tid] = __bfloat162float(__float2bfloat16_rn(p_val * h_val));
            __syncthreads();

            const __nv_bfloat16* s0b = reinterpret_cast<const __nv_bfloat16*>(&s0_u4);
            const __nv_bfloat16* s1b = reinterpret_cast<const __nv_bfloat16*>(&s1_u4);

            const int r0 = lane16 * 16;
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(s_ctx[r0 + i], __bfloat162float(s0b[i]), dot);
                dot = fmaf(s_ctx[r0 + 8 + i], __bfloat162float(s1b[i]), dot);
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            if (lane16 == 0) {
                const float trans_bf16 = __bfloat162float(__float2bfloat16_rn(dot));
                s_scores[cand] = unary_vals[cand_base + static_cast<size_t>(cand)] + trans_bf16;
            }
            __syncthreads();

            if (tid == 0) {
                int chosen = 0;
                double step_conf = 0.0;
                if (use_greedy) {
                    float best = s_scores[0];
                    #pragma unroll 1
                    for (int c = 1; c < 16; ++c) {
                        if (s_scores[c] > best) {
                            best = s_scores[c];
                            chosen = c;
                        }
                    }
                    if (dst_probs != nullptr) {
                        #pragma unroll 1
                        for (int c = 0; c < 16; ++c) {
                            dst_probs[cand_base + static_cast<size_t>(c)] = (c == chosen) ? 1.0f : 0.0f;
                        }
                    }
                    double sum_e = 0.0;
                    if ((br == 0 && out_expected_accept != nullptr) || out_router_metrics != nullptr) {
                        #pragma unroll 1
                        for (int c = 0; c < 16; ++c) {
                            sum_e += exp(static_cast<double>(s_scores[c]) - static_cast<double>(best));
                        }
                        step_conf = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
                    }
                    if (AdaptiveSplit && br == 0) {
                        // Rank an alternate by its joint prefix mass times the
                        // expected remaining length assuming 1/2 survival.
                        int alt = chosen;
                        const int32_t tok = cand_ids[cand_base + chosen];
                        #pragma unroll 1
                        for (int c = 0; c < 16; ++c) {
                            if (cand_ids[cand_base + c] != tok &&
                                (alt == chosen || s_scores[c] > s_scores[alt])) alt = c;
                        }
                        const double mass = (alt == chosen) ? 0.0 :
                            running_prod * step_conf * exp(static_cast<double>(s_scores[alt]) - best);
                        const double gain = mass * (e == 0 ? 1.75 : e == 1 ? 1.5 : 1.0);
                        if (e == 0 || gain > best_gain) {
                            best_gain = gain;
                            p_b0_saved = mass;
                            s_branch_start[0] = e;
                            s_branch_start[1] = cand_ids[cand_base + alt];
                            for (int t = 0; t < e; ++t) out_draft_tokens_b[t] = out_draft_tokens_a[t];
                            out_draft_tokens_b[e] = s_branch_start[1];
                        }
                    } else if (br == 0 && e == 0) {
                        int chosen_b0 = (chosen == 0) ? 1 : 0;
                        float best_b0 = s_scores[chosen_b0];
                        #pragma unroll 1
                        for (int c = 0; c < 16; ++c) {
                            if (c != chosen && s_scores[c] > best_b0) {
                                best_b0 = s_scores[c];
                                chosen_b0 = c;
                            }
                        }
                        if (out_draft_probs_b != nullptr) {
                            #pragma unroll 1
                            for (int c = 0; c < 16; ++c) {
                                out_draft_probs_b[c] = (c == chosen_b0) ? 1.0f : 0.0f;
                            }
                        }
                        if (out_router_metrics != nullptr) {
                            p_b0_saved =
                                (sum_e > 0.0)
                                    ? (exp(static_cast<double>(best_b0) - static_cast<double>(best)) /
                                       sum_e)
                                    : 0.0;
                        }
                        const int32_t tok_b0 = cand_ids[static_cast<size_t>(chosen_b0)];
                        out_draft_tokens_b[0] = tok_b0;
                        s_branch_start[1] = tok_b0;
                    }
                } else {
                    const double inv_t = 1.0 / static_cast<double>(fmaxf(temp, 1.0e-5f));
                    double max_sc = static_cast<double>(s_scores[0]);
                    #pragma unroll 1
                    for (int c = 1; c < 16; ++c) {
                        max_sc = fmax(max_sc, static_cast<double>(s_scores[c]));
                    }
                    double sum_p = 0.0;
                    #pragma unroll 1
                    for (int c = 0; c < 16; ++c) {
                        s_probs[c] = exp((static_cast<double>(s_scores[c]) - max_sc) * inv_t);
                        sum_p += s_probs[c];
                    }
                    const double inv_sum = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
                    #pragma unroll 1
                    for (int c = 0; c < 16; ++c) {
                        s_probs[c] *= inv_sum;
                    }
                    if (top_p > 0.0f && top_p < 1.0f) {
                        #pragma unroll 1
                        for (int c = 0; c < 16; ++c) s_order[c] = c;
                        #pragma unroll 1
                        for (int i = 1; i < 16; ++i) {
                            const int key = s_order[i];
                            const double kp = s_probs[key];
                            int j = i - 1;
                            #pragma unroll 1
                            while (j >= 0) {
                                const int cj = s_order[j];
                                const double jp = s_probs[cj];
                                if (jp < kp || (jp == kp && cj > key)) {
                                    s_order[j + 1] = cj;
                                    --j;
                                } else {
                                    break;
                                }
                            }
                            s_order[j + 1] = key;
                        }
                        double cum = 0.0;
                        double kept = 0.0;
                        const double tp = static_cast<double>(top_p);
                        #pragma unroll 1
                        for (int r = 0; r < 16; ++r) {
                            const int c = s_order[r];
                            if (r == 0 || cum < tp) {
                                cum += s_probs[c];
                                kept += s_probs[c];
                            } else {
                                s_probs[c] = 0.0;
                            }
                        }
                        if (kept > 0.0) {
                            const double inv_kept = 1.0 / kept;
                            #pragma unroll 1
                            for (int c = 0; c < 16; ++c) s_probs[c] *= inv_kept;
                        }
                    }
                    dflash2_align_draft_cdf(s_probs, 16);
                    if (dst_probs != nullptr) {
                        #pragma unroll 1
                        for (int c = 0; c < 16; ++c) {
                            dst_probs[cand_base + static_cast<size_t>(c)] = static_cast<float>(s_probs[c]);
                        }
                    }
                    double u = (br_uniforms != nullptr) ? br_uniforms[e] : 0.0;
                    if (isnan(u) || u < 0.0) u = 0.0;
                    if (u >= 1.0) u = 0.99999999999999989;
                    double cdf = 0.0;
                    int last_nz = 0;
                    bool picked = false;
                    #pragma unroll 1
                    for (int c = 0; c < 16; ++c) {
                        if (s_probs[c] <= 0.0) continue;
                        last_nz = c;
                        cdf += s_probs[c];
                        if (!picked && cdf > u) {
                            chosen = c;
                            picked = true;
                        }
                    }
                    if (!picked) chosen = last_nz;
                    step_conf = s_probs[chosen];

                    if (br == 0 && e == 0) {
                        double rem_mass = 0.0;
                        #pragma unroll 1
                        for (int c = 0; c < 16; ++c) {
                            if (c != chosen) rem_mass += s_probs[c];
                        }
                        int chosen_b0 = (chosen == 0) ? 1 : 0;
                        if (rem_mass > 1.0e-12) {
                            const double inv_rem = 1.0 / rem_mass;
                            #pragma unroll 1
                            for (int c = 0; c < 16; ++c) {
                                s_probs[c] = (c == chosen) ? 0.0 : (s_probs[c] * inv_rem);
                            }
                            dflash2_align_draft_cdf(s_probs, 16);
                            double ub0 = (selector_uniforms_b != nullptr) ? selector_uniforms_b[0] : 0.0;
                            if (isnan(ub0) || ub0 < 0.0) ub0 = 0.0;
                            if (ub0 >= 1.0) ub0 = 0.99999999999999989;
                            double cdf_b = 0.0;
                            int last_nz_b = chosen_b0;
                            bool picked_b = false;
                            #pragma unroll 1
                            for (int c = 0; c < 16; ++c) {
                                if (s_probs[c] <= 0.0) continue;
                                last_nz_b = c;
                                cdf_b += s_probs[c];
                                if (!picked_b && cdf_b > ub0) {
                                    chosen_b0 = c;
                                    picked_b = true;
                                }
                            }
                            if (!picked_b) chosen_b0 = last_nz_b;
                            p_b0_saved = s_probs[chosen_b0] * rem_mass;
                        } else {
                            float best_b0 = s_scores[chosen_b0];
                            #pragma unroll 1
                            for (int c = 0; c < 16; ++c) {
                                if (c != chosen && s_scores[c] > best_b0) {
                                    best_b0 = s_scores[c];
                                    chosen_b0 = c;
                                }
                            }
                            #pragma unroll 1
                            for (int c = 0; c < 16; ++c) s_probs[c] = (c == chosen_b0) ? 1.0 : 0.0;
                            p_b0_saved = 0.0;
                        }
                        if (out_draft_probs_b != nullptr) {
                            #pragma unroll 1
                            for (int c = 0; c < 16; ++c) out_draft_probs_b[c] = static_cast<float>(s_probs[c]);
                        }
                        const int32_t tok_b0 = cand_ids[static_cast<size_t>(chosen_b0)];
                        out_draft_tokens_b[0] = tok_b0;
                        s_branch_start[1] = tok_b0;
                    }
                }
                if (br == 0) {
                    if (out_expected_accept != nullptr || out_router_metrics != nullptr) {
                        running_prod *= step_conf;
                        exp_acc += running_prod;
                        if (e < 3) exp_lin4 += running_prod;
                    }
                } else if (out_router_metrics != nullptr) {
                    running_prod *= step_conf;
                    exp_b += running_prod;
                }
                const int32_t next_tok = cand_ids[cand_base + static_cast<size_t>(chosen)];
                dst_toks[e] = next_tok;
                s_prev_tok = next_tok;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        if (out_expected_accept != nullptr) {
            out_expected_accept[0] = static_cast<float>(exp_acc);
        }
        if (out_router_metrics != nullptr) {
            out_router_metrics[0] = static_cast<float>(exp_lin4);
            out_router_metrics[1] = static_cast<float>(exp_lin4 + exp_b);
            out_router_metrics[2] = static_cast<float>(exp_acc);
        }
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

} // namespace

void launch_dflash2_merge_top16(
    const float* partial_values, const int32_t* partial_ids,
    float* values, int32_t* ids, int rows, int blocks, cudaStream_t stream) {
    if (rows <= 0) return;
    constexpr int k = static_cast<int>(kDFlash2SelectorTopK);
    if (!partial_values || !partial_ids || !values || !ids ||
        blocks <= 0 || blocks > std::numeric_limits<int>::max() / k) {
        throw std::invalid_argument("launch_dflash2_merge_top16: invalid arguments");
    }
    dflash2_launch_pdl(dim3(static_cast<unsigned>(rows)), dim3(512u), stream,
                       dflash2_lm_head_topk16_stage2_kernel, partial_values, partial_ids,
                       values, ids, rows, blocks * k);
}

void launch_dflash2_capture_layer(
    const __nv_bfloat16* block_in,
    __nv_bfloat16* target_aux,
    int num_tokens,
    int capture_slot_0_to_4,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (block_in == nullptr || target_aux == nullptr ||
        capture_slot_0_to_4 < 0 || capture_slot_0_to_4 >= static_cast<int>(kDFlash2NumTargetLayers)) {
        throw std::invalid_argument("launch_dflash2_capture_layer: invalid arguments");
    }
    dflash2_capture_layer_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        block_in, target_aux, num_tokens, capture_slot_0_to_4);
    Q4_CHECK(cudaGetLastError());
}

// ============================================================================
// DFlash2Model lifecycle & methods
// ============================================================================
DFlash2Model::DFlash2Model(const std::string& model_dir,
                           size_t max_kv_slots,
                           size_t max_batch_size,
                           cudaStream_t stream)
    : max_kv_slots_(std::max<size_t>(1u, max_kv_slots)),
      max_batch_size_(std::max<size_t>(1u, max_batch_size)) {
    const auto st_path = resolve_dflash2_safetensors_path(model_dir);
    const auto header = q4::read_safetensors_header(st_path);
    validation_ = validate_dflash2_safetensors_header(header);
    layout_ = plan_dflash2_weight_pool(kArenaAlignment);

    ScopedPosixFd fd(::open(st_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    if (fd.get() < 0) {
        throw std::runtime_error("DFlash2Model: failed to open " + st_path.string());
    }

    std::byte* host_stage = nullptr;
    constexpr size_t kStageBytes = size_t{128} << 20; // >= largest tensor (121.25 MiB)

    auto cleanup_on_throw = [&]() noexcept {
        if (host_stage != nullptr) cudaFreeHost(host_stage);
        release_runtime();
        if (draft_layers_w8_pool_ != nullptr) {
            cudaFree(draft_layers_w8_pool_);
            draft_layers_w8_pool_ = nullptr;
        }
        if (draft_lm_head_w4_scales_ != nullptr) {
            cudaFree(draft_lm_head_w4_scales_);
            draft_lm_head_w4_scales_ = nullptr;
        }
        if (draft_lm_head_w4_ != nullptr) {
            cudaFree(draft_lm_head_w4_);
            draft_lm_head_w4_ = nullptr;
        }
        if (draft_lm_head_w8_scales_ != nullptr) {
            cudaFree(draft_lm_head_w8_scales_);
            draft_lm_head_w8_scales_ = nullptr;
        }
        if (draft_lm_head_w8_ != nullptr) {
            cudaFree(draft_lm_head_w8_);
            draft_lm_head_w8_ = nullptr;
        }
        if (weights_pool_ != nullptr) {
            cudaFree(weights_pool_);
            weights_pool_ = nullptr;
        }
    };

    try {
        Q4_CHECK(cudaMalloc(reinterpret_cast<void**>(&weights_pool_), layout_.total_bf16_bytes));
        allocate_runtime(max_kv_slots_, max_batch_size_, stream);

        auto ptr_at = [&](size_t off) noexcept -> q4::BF16* {
            return reinterpret_cast<q4::BF16*>(weights_pool_ + off);
        };

        fc_weight_ = ptr_at(layout_.fc_weight);
        hidden_norm_ = ptr_at(layout_.hidden_norm);
        norm_ = ptr_at(layout_.norm);
        selector_hidden_proj_ = ptr_at(layout_.selector_hidden_proj);
        selector_pred_codebook_ = ptr_at(layout_.selector_pred_codebook);
        selector_succ_codebook_ = ptr_at(layout_.selector_succ_codebook);

        for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
            const auto& lo = layout_.layers[l];
            auto& lw = layers_[l];
            lw.input_layernorm = ptr_at(lo.input_layernorm);
            lw.post_attention_layernorm = ptr_at(lo.post_attention_layernorm);
            lw.qkv_proj = ptr_at(lo.qkv_proj);
            lw.kv_proj = lw.qkv_proj + kDFlash2QProjRows * kDFlash2HiddenSize;
            lw.o_proj = ptr_at(lo.o_proj);
            lw.q_norm = ptr_at(lo.q_norm);
            lw.k_norm = ptr_at(lo.k_norm);
            lw.attn_conv_base = ptr_at(lo.attn_conv_base);
            lw.attn_conv_proj = ptr_at(lo.attn_conv_proj);
            lw.mlp_conv_base = ptr_at(lo.mlp_conv_base);
            lw.mlp_conv_proj = ptr_at(lo.mlp_conv_proj);
            lw.mlp_gate_up_proj = ptr_at(lo.mlp_gate_up_proj);
            lw.mlp_down_proj = ptr_at(lo.mlp_down_proj);
        }

        Q4_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host_stage), kStageBytes, cudaHostAllocDefault));

        auto upload_tensor = [&](const std::string& name, q4::BF16* dst) {
            const auto& tv = header.tensors.at(name);
            if (tv.bytes > kStageBytes) {
                throw std::runtime_error("DFlash2Model: tensor exceeds staging buffer: " + name);
            }
            pread_exact(fd.get(),
                        tv.offset,
                        std::span<std::byte>(host_stage, tv.bytes));
            validate_bf16_finite_or_throw(
                std::span<const uint16_t>(reinterpret_cast<const uint16_t*>(host_stage), tv.bytes / 2u),
                name);
            Q4_CHECK(cudaMemcpyAsync(dst, host_stage, tv.bytes, cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaStreamSynchronize(stream));
        };

        upload_tensor("fc.weight", fc_weight_);
        upload_tensor("hidden_norm.weight", hidden_norm_);
        upload_tensor("norm.weight", norm_);
        upload_tensor("candidate_selector.hidden_projection.weight", selector_hidden_proj_);
        upload_tensor("candidate_selector.predecessor_codebook", selector_pred_codebook_);
        upload_tensor("candidate_selector.successor_codebook", selector_succ_codebook_);

        for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
            const std::string pfx = "layers." + std::to_string(l) + ".";
            auto& lw = layers_[l];
            upload_tensor(pfx + "input_layernorm.weight", lw.input_layernorm);
            upload_tensor(pfx + "post_attention_layernorm.weight", lw.post_attention_layernorm);
            upload_tensor(pfx + "self_attn.q_proj.weight", lw.qkv_proj);
            upload_tensor(pfx + "self_attn.k_proj.weight", lw.kv_proj);
            upload_tensor(pfx + "self_attn.v_proj.weight",
                          lw.kv_proj + kDFlash2KVProjRows * kDFlash2HiddenSize);
            upload_tensor(pfx + "self_attn.o_proj.weight", lw.o_proj);
            upload_tensor(pfx + "self_attn.q_norm.weight", lw.q_norm);
            upload_tensor(pfx + "self_attn.k_norm.weight", lw.k_norm);
            upload_tensor(pfx + "attention_conv.base_kernel", lw.attn_conv_base);
            upload_tensor(pfx + "attention_conv.kernel_projection.weight", lw.attn_conv_proj);
            upload_tensor(pfx + "mlp_conv.base_kernel", lw.mlp_conv_base);
            upload_tensor(pfx + "mlp_conv.kernel_projection.weight", lw.mlp_conv_proj);
            upload_tensor(pfx + "mlp.gate_proj.weight", lw.mlp_gate_up_proj);
            upload_tensor(pfx + "mlp.up_proj.weight",
                          lw.mlp_gate_up_proj + kDFlash2IntermediateSize * kDFlash2HiddenSize);
            upload_tensor(pfx + "mlp.down_proj.weight", lw.mlp_down_proj);
        }

        // Unlock SM120 3 CTAs/SM for 24 KiB SMEM TC Sliding-Window GQA (3 * 25.6 KiB = 76.8 KiB > 64 KiB default).
        // Configured once outside CUDA Graph capture.
        Q4_CHECK(cudaFuncSetAttribute(
            dflash2_sliding_gqa_tc_splitk_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared));

        if (dflash2_env_draft_w8_enabled()) {
            init_draft_layers_w8a16(stream);
        }

        cudaFreeHost(host_stage);
        host_stage = nullptr;
    } catch (...) {
        cleanup_on_throw();
        throw;
    }
}

void DFlash2Model::release_runtime() noexcept {
    if (precommit_pool_ != nullptr) {
        cudaFree(precommit_pool_);
        precommit_pool_ = nullptr;
        precomputed_kv_staging_ = nullptr;
        precommit_ctx_hidden_ = nullptr;
        precommit_kv_proj_out_ = nullptr;
        precommit_gemm_ws_ = nullptr;
    }
    if (k_cache_ != nullptr) {
        cudaFree(k_cache_);
        k_cache_ = nullptr;
    }
    if (v_cache_ != nullptr) {
        cudaFree(v_cache_);
        v_cache_ = nullptr;
    }
    arena_.reset();
}

void DFlash2Model::allocate_runtime(size_t max_kv_slots, size_t max_batch_size, cudaStream_t stream) {
    max_kv_slots_ = std::max<size_t>(1u, max_kv_slots);
    max_batch_size_ = std::max<size_t>(1u, max_batch_size);
    auto next = calculate_dflash2_budget(max_kv_slots_, max_batch_size_, false);
    next.draft_lm_head_w8_bytes = budget_.draft_lm_head_w8_bytes;
    next.draft_lm_head_w4_bytes = budget_.draft_lm_head_w4_bytes;
    next.draft_layers_w8_bytes = budget_.draft_layers_w8_bytes;
    budget_ = next;
    const size_t kv_half_bytes =
        round_up(max_kv_slots_ * kDFlash2KvHalfSlotElems * sizeof(q4::BF16), kArenaAlignment);
    Q4_CHECK(cudaMalloc(reinterpret_cast<void**>(&k_cache_), kv_half_bytes));
    Q4_CHECK(cudaMalloc(reinterpret_cast<void**>(&v_cache_), kv_half_bytes));
    Q4_CHECK(cudaMemsetAsync(k_cache_, 0, kv_half_bytes, stream));
    Q4_CHECK(cudaMemsetAsync(v_cache_, 0, kv_half_bytes, stream));

    const size_t arena_bytes =
        calculate_dflash2_arena_bytes(max_batch_size_, std::max(188, q4_get_device_sm_count()));
    arena_ = std::make_unique<Arena>(arena_bytes, kArenaAlignment);

    // 分配专用的常驻第 36 层后预提交显存池（与临时显存池完全隔离，零冲突）。
    max_precommit_tokens_ = max_batch_size_ * kDFlash2BlockSize;
    precommit_gemm_ws_bytes_ = kDFlash2PrecommitGemmWsBytes;
    const size_t precommit_bytes = calculate_dflash2_precommit_bytes(max_batch_size_);
    Q4_CHECK(cudaMalloc(reinterpret_cast<void**>(&precommit_pool_), precommit_bytes));
    Q4_CHECK(cudaMemsetAsync(precommit_pool_, 0, precommit_bytes, stream));
    ArenaPlanner pc_plan(precommit_bytes, kArenaAlignment);
    const size_t off_staging =
        pc_plan.allocate(dflash2_bf16_bytes(max_precommit_tokens_ * kDFlash2PrecommitKvPerTokenElems));
    const size_t off_ctx_h =
        pc_plan.allocate(dflash2_bf16_bytes(max_precommit_tokens_ * kDFlash2HiddenSize));
    const size_t off_kv_proj =
        pc_plan.allocate(dflash2_bf16_bytes(max_precommit_tokens_ * kDFlash2KvFusedRows));
    const size_t off_gemm_ws = pc_plan.allocate(precommit_gemm_ws_bytes_);
    precomputed_kv_staging_ = reinterpret_cast<q4::BF16*>(precommit_pool_ + off_staging);
    precommit_ctx_hidden_ = reinterpret_cast<q4::BF16*>(precommit_pool_ + off_ctx_h);
    precommit_kv_proj_out_ = reinterpret_cast<q4::BF16*>(precommit_pool_ + off_kv_proj);
    precommit_gemm_ws_ = static_cast<void*>(precommit_pool_ + off_gemm_ws);
}

DFlash2Model::~DFlash2Model() {
    release_runtime();
    if (draft_layers_w8_pool_ != nullptr) cudaFree(draft_layers_w8_pool_);
    if (draft_lm_head_w4_scales_ != nullptr) cudaFree(draft_lm_head_w4_scales_);
    if (draft_lm_head_w4_ != nullptr) cudaFree(draft_lm_head_w4_);
    if (draft_lm_head_w8_scales_ != nullptr) cudaFree(draft_lm_head_w8_scales_);
    if (draft_lm_head_w8_ != nullptr) cudaFree(draft_lm_head_w8_);
    if (weights_pool_ != nullptr) cudaFree(weights_pool_);
}

void DFlash2Model::init_draft_lm_head_w4a16(const __nv_bfloat16* target_lm_head,
                                            cudaStream_t stream) {
    if (target_lm_head == nullptr) {
        throw std::invalid_argument("DFlash2Model::init_draft_lm_head_w4a16: null target_lm_head");
    }
    if (draft_lm_head_w4_ == nullptr) {
        const size_t data_bytes = round_up(kDFlash2DraftLmHeadW4DataBytes, kArenaAlignment);
        const size_t scales_bytes = round_up(kDFlash2DraftLmHeadW4ScalesBytes, kArenaAlignment);
        Q4_CHECK(cudaMalloc(reinterpret_cast<void**>(&draft_lm_head_w4_), data_bytes));
        try {
            Q4_CHECK(cudaMalloc(reinterpret_cast<void**>(&draft_lm_head_w4_scales_), scales_bytes));
        } catch (...) {
            cudaFree(draft_lm_head_w4_);
            draft_lm_head_w4_ = nullptr;
            throw;
        }
        budget_.draft_lm_head_w4_bytes = kDFlash2DraftLmHeadW4TotalBytes;
    }

    const int64_t total_groups =
        static_cast<int64_t>(kDFlash2VocabSize) * static_cast<int64_t>(kDFlash2DraftLmHeadW4GroupsPerRow);
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>(65535LL, (total_groups + 15LL) / 16LL));
    dflash2_quantize_lm_head_w4_kernel<<<blocks, 256, 0, stream>>>(
        target_lm_head, draft_lm_head_w4_, draft_lm_head_w4_scales_, total_groups);
    Q4_CHECK(cudaGetLastError());
}

void DFlash2Model::init_draft_lm_head_w8a16(const __nv_bfloat16* target_lm_head,
                                            cudaStream_t stream,
                                            bool force_w8) {
    if (target_lm_head == nullptr) {
        throw std::invalid_argument("DFlash2Model::init_draft_lm_head_w8a16: null target_lm_head");
    }
    if (!force_w8) {
        const int w4_mode = dflash2_env_lm_head_w4_mode();
        if (w4_mode >= 1) {
            init_draft_lm_head_w4a16(target_lm_head, stream);
            if (w4_mode >= 2) {
                return; // mode 2: W4A16 for both greedy & stochastic (skip W8 alloc)
            }
            // mode 1 (default): fall through to also initialize W8A16 for calibrated stochastic drafting
        }
    }
    if (draft_lm_head_w8_ == nullptr) {
        const size_t data_bytes = round_up(kDFlash2DraftLmHeadW8DataBytes, kArenaAlignment);
        const size_t scales_bytes = round_up(kDFlash2DraftLmHeadW8ScalesBytes, kArenaAlignment);
        Q4_CHECK(cudaMalloc(reinterpret_cast<void**>(&draft_lm_head_w8_), data_bytes));
        try {
            Q4_CHECK(cudaMalloc(reinterpret_cast<void**>(&draft_lm_head_w8_scales_), scales_bytes));
        } catch (...) {
            cudaFree(draft_lm_head_w8_);
            draft_lm_head_w8_ = nullptr;
            throw;
        }
        budget_.draft_lm_head_w8_bytes = kDFlash2DraftLmHeadW8TotalBytes;
    }

    const int n = static_cast<int>(kDFlash2VocabSize);
    const unsigned int blocks = static_cast<unsigned int>((n + 7) / 8);
    dflash2_quantize_lm_head_w8_kernel<<<blocks, 256, 0, stream>>>(
        target_lm_head, draft_lm_head_w8_, draft_lm_head_w8_scales_, n);
    Q4_CHECK(cudaGetLastError());
}

void DFlash2Model::init_draft_layers_w8a16(cudaStream_t stream) {
    const size_t total_bytes = calculate_dflash2_layers_w8_bytes(kArenaAlignment);
    if (draft_layers_w8_pool_ == nullptr) {
        Q4_CHECK(cudaMalloc(reinterpret_cast<void**>(&draft_layers_w8_pool_), total_bytes));
        ArenaPlanner p(total_bytes, kArenaAlignment);
        auto alloc_i8 = [&](size_t elems) -> int8_t* {
            return reinterpret_cast<int8_t*>(draft_layers_w8_pool_ + p.allocate(elems * sizeof(int8_t)));
        };
        auto alloc_f32 = [&](size_t elems) -> float* {
            return reinterpret_cast<float*>(draft_layers_w8_pool_ + p.allocate(elems * sizeof(float)));
        };
        for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
            auto& w8 = layers_w8_[l];
            w8.qkv_proj = alloc_i8(kDFlash2QkvFusedRows * kDFlash2HiddenSize);
            w8.qkv_scales = alloc_f32(kDFlash2QkvFusedRows);
            w8.o_proj = alloc_i8(kDFlash2HiddenSize * kDFlash2QProjRows);
            w8.o_scales = alloc_f32(kDFlash2HiddenSize);
            w8.attn_conv_proj = alloc_i8(kDFlash2ConvProjRows * kDFlash2HiddenSize);
            w8.attn_conv_scales = alloc_f32(kDFlash2ConvProjRows);
            w8.mlp_conv_proj = alloc_i8(kDFlash2ConvProjRows * kDFlash2HiddenSize);
            w8.mlp_conv_scales = alloc_f32(kDFlash2ConvProjRows);
            w8.mlp_gate_up_proj = alloc_i8(kDFlash2GateUpFusedRows * kDFlash2HiddenSize);
            w8.mlp_gate_up_scales = alloc_f32(kDFlash2GateUpFusedRows);
            w8.mlp_down_proj = alloc_i8(kDFlash2HiddenSize * kDFlash2IntermediateSize);
            w8.mlp_down_scales = alloc_f32(kDFlash2HiddenSize);
        }
        budget_.draft_layers_w8_bytes = total_bytes;
    }

    auto quant_mat = [&](const q4::BF16* src, int8_t* dst, float* scales, int n, int k) {
        const unsigned int blocks = static_cast<unsigned int>((n + 7) / 8);
        dflash2_quantize_rows_w8_kernel<<<blocks, 256, 0, stream>>>(src, dst, scales, n, k);
        Q4_CHECK(cudaGetLastError());
    };
    for (size_t l = 0; l < kDFlash2NumLayers; ++l) {
        const auto& lw = layers_[l];
        auto& w8 = layers_w8_[l];
        quant_mat(lw.qkv_proj, w8.qkv_proj, w8.qkv_scales,
                  static_cast<int>(kDFlash2QkvFusedRows), static_cast<int>(kDFlash2HiddenSize));
        quant_mat(lw.o_proj, w8.o_proj, w8.o_scales,
                  static_cast<int>(kDFlash2HiddenSize), static_cast<int>(kDFlash2QProjRows));
        quant_mat(lw.attn_conv_proj, w8.attn_conv_proj, w8.attn_conv_scales,
                  static_cast<int>(kDFlash2ConvProjRows), static_cast<int>(kDFlash2HiddenSize));
        quant_mat(lw.mlp_conv_proj, w8.mlp_conv_proj, w8.mlp_conv_scales,
                  static_cast<int>(kDFlash2ConvProjRows), static_cast<int>(kDFlash2HiddenSize));
        quant_mat(lw.mlp_gate_up_proj, w8.mlp_gate_up_proj, w8.mlp_gate_up_scales,
                  static_cast<int>(kDFlash2GateUpFusedRows), static_cast<int>(kDFlash2HiddenSize));
        quant_mat(lw.mlp_down_proj, w8.mlp_down_proj, w8.mlp_down_scales,
                  static_cast<int>(kDFlash2HiddenSize), static_cast<int>(kDFlash2IntermediateSize));
    }
}

void DFlash2Model::copy_kv_slot(int src_slot, int dst_slot, cudaStream_t stream) {
    if (src_slot < 0 || static_cast<size_t>(src_slot) >= max_kv_slots_ ||
        dst_slot < 0 || static_cast<size_t>(dst_slot) >= max_kv_slots_) {
        throw std::out_of_range("DFlash2Model::copy_kv_slot: slot out of range");
    }
    if (src_slot == dst_slot) return;
    const size_t half_bytes = kDFlash2KvHalfSlotElems * sizeof(q4::BF16);
    Q4_CHECK(cudaMemcpyAsync(
        k_cache_ + static_cast<size_t>(dst_slot) * kDFlash2KvHalfSlotElems,
        k_cache_ + static_cast<size_t>(src_slot) * kDFlash2KvHalfSlotElems,
        half_bytes, cudaMemcpyDeviceToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(
        v_cache_ + static_cast<size_t>(dst_slot) * kDFlash2KvHalfSlotElems,
        v_cache_ + static_cast<size_t>(src_slot) * kDFlash2KvHalfSlotElems,
        half_bytes, cudaMemcpyDeviceToDevice, stream));
}

void DFlash2Model::commit_context_kv(const __nv_bfloat16* target_aux,
                                     int num_tokens,
                                     int kv_slot,
                                     int start_pos,
                                     cublasHandle_t blas,
                                     cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (target_aux == nullptr || blas == nullptr ||
        kv_slot < 0 || static_cast<size_t>(kv_slot) >= max_kv_slots_ ||
        start_pos < 0) {
        throw std::invalid_argument("DFlash2Model::commit_context_kv: invalid arguments");
    }
    if (num_tokens > static_cast<int>(kDFlash2SlidingWindow)) {
        const int skip = num_tokens - static_cast<int>(kDFlash2SlidingWindow);
        target_aux += static_cast<size_t>(skip) * kDFlash2TargetFeatureDim;
        start_pos += skip;
        num_tokens = static_cast<int>(kDFlash2SlidingWindow);
    }

    auto scope = arena_->scope();
    q4::BF16* ctx_hidden = arena_->alloc<q4::BF16>(static_cast<size_t>(num_tokens) * kDFlash2HiddenSize);
    q4::BF16* kv_proj_out = arena_->alloc<q4::BF16>(static_cast<size_t>(num_tokens) * kDFlash2KvFusedRows);
    void* gemm_ws = arena_->alloc_bytes(kDFlash2GemmWorkspaceBytes);

    // 1. fc + hidden_norm
    gemm_bf16_pdl(blas, target_aux, fc_weight_, ctx_hidden,
                  num_tokens, static_cast<int>(kDFlash2HiddenSize), static_cast<int>(kDFlash2TargetFeatureDim),
                  gemm_ws, kDFlash2GemmWorkspaceBytes, stream,
                  /*pdl_wait=*/false, /*pdl_trigger=*/true);
    dflash2_launch_pdl(dim3(static_cast<unsigned int>(num_tokens)), dim3(256u), stream,
                       dflash2_rms_norm_2048_kernel,
                       ctx_hidden, hidden_norm_, ctx_hidden, num_tokens, kDFlash2RmsEps);

    // 2. Per-layer KV projection (directly from ctx_hidden: NO input_layernorm, NO attention_conv)
    dflash2_context_kv_layers(
        layers_, ctx_hidden, kv_proj_out, num_tokens,
        gemm_ws, kDFlash2GemmWorkspaceBytes, blas, stream,
        dflash2_commit_kv_scatter_kernel, k_cache_, v_cache_,
        static_cast<int>(max_kv_slots_),
        num_tokens, kv_slot, start_pos,
        static_cast<const int32_t*>(nullptr),
        static_cast<const int32_t*>(nullptr),
        static_cast<const int32_t*>(nullptr),
        kDFlash2RmsEps);
}

void DFlash2Model::commit_context_kv_device(const __nv_bfloat16* target_aux,
                                            int max_tokens,
                                            const int32_t* num_tokens_dev,
                                            const int32_t* kv_slot_dev,
                                            const int32_t* start_pos_dev,
                                            cublasHandle_t blas,
                                            cudaStream_t stream) {
    if (max_tokens <= 0) return;
    if (target_aux == nullptr || blas == nullptr ||
        num_tokens_dev == nullptr || kv_slot_dev == nullptr || start_pos_dev == nullptr ||
        max_tokens > static_cast<int>(kDFlash2SlidingWindow)) {
        throw std::invalid_argument("DFlash2Model::commit_context_kv_device: invalid arguments");
    }

    auto scope = arena_->scope();
    q4::BF16* ctx_hidden = arena_->alloc<q4::BF16>(static_cast<size_t>(max_tokens) * kDFlash2HiddenSize);
    q4::BF16* kv_proj_out = arena_->alloc<q4::BF16>(static_cast<size_t>(max_tokens) * kDFlash2KvFusedRows);
    void* gemm_ws = arena_->alloc_bytes(kDFlash2GemmWorkspaceBytes);

    gemm_bf16_pdl(blas, target_aux, fc_weight_, ctx_hidden,
                  max_tokens, static_cast<int>(kDFlash2HiddenSize), static_cast<int>(kDFlash2TargetFeatureDim),
                  gemm_ws, kDFlash2GemmWorkspaceBytes, stream,
                  /*pdl_wait=*/false, /*pdl_trigger=*/true);
    dflash2_launch_pdl(dim3(static_cast<unsigned int>(max_tokens)), dim3(256u), stream,
                       dflash2_rms_norm_2048_kernel,
                       ctx_hidden, hidden_norm_, ctx_hidden, max_tokens, kDFlash2RmsEps);

    dflash2_context_kv_layers(
        layers_, ctx_hidden, kv_proj_out, max_tokens,
        gemm_ws, kDFlash2GemmWorkspaceBytes, blas, stream,
        dflash2_commit_kv_scatter_kernel, k_cache_, v_cache_,
        static_cast<int>(max_kv_slots_),
        0, 0, 0,
        num_tokens_dev, kv_slot_dev, start_pos_dev,
        kDFlash2RmsEps);
}

void DFlash2Model::commit_context_kv_batch_device(const __nv_bfloat16* step_major_target_aux,
                                                  int batch_size,
                                                  int max_steps,
                                                  const int32_t* num_tokens_dev,
                                                  const int32_t* kv_slots_dev,
                                                  const int32_t* start_pos_dev,
                                                  cublasHandle_t blas,
                                                  cudaStream_t stream) {
    if (batch_size <= 0 || max_steps <= 0) return;
    const int total_tokens = batch_size * max_steps;
    if (step_major_target_aux == nullptr || blas == nullptr ||
        kv_slots_dev == nullptr || start_pos_dev == nullptr ||
        total_tokens > static_cast<int>(kDFlash2SlidingWindow)) {
        throw std::invalid_argument("DFlash2Model::commit_context_kv_batch_device: invalid arguments");
    }

    auto scope = arena_->scope();
    q4::BF16* ctx_hidden = arena_->alloc<q4::BF16>(static_cast<size_t>(total_tokens) * kDFlash2HiddenSize);
    q4::BF16* kv_proj_out = arena_->alloc<q4::BF16>(static_cast<size_t>(total_tokens) * kDFlash2KvFusedRows);
    void* gemm_ws = arena_->alloc_bytes(kDFlash2GemmWorkspaceBytes);

    gemm_bf16_pdl(blas, step_major_target_aux, fc_weight_, ctx_hidden,
                  total_tokens, static_cast<int>(kDFlash2HiddenSize), static_cast<int>(kDFlash2TargetFeatureDim),
                  gemm_ws, kDFlash2GemmWorkspaceBytes, stream,
                  /*pdl_wait=*/false, /*pdl_trigger=*/true);
    dflash2_launch_pdl(dim3(static_cast<unsigned int>(total_tokens)), dim3(256u), stream,
                       dflash2_rms_norm_2048_kernel,
                       ctx_hidden, hidden_norm_, ctx_hidden, total_tokens, kDFlash2RmsEps);

    dflash2_context_kv_layers(
        layers_, ctx_hidden, kv_proj_out, total_tokens,
        gemm_ws, kDFlash2GemmWorkspaceBytes, blas, stream,
        dflash2_commit_kv_scatter_batch_kernel, k_cache_, v_cache_,
        static_cast<int>(max_kv_slots_),
        batch_size, max_steps,
        num_tokens_dev, kv_slots_dev, start_pos_dev,
        kDFlash2RmsEps);
}

void DFlash2Model::precompute_context_kv(const __nv_bfloat16* aux_hidden_step_major,
                                         int batch_size,
                                         int block_size,
                                         const int32_t* start_pos_dev,
                                         cublasHandle_t blas,
                                         cudaStream_t stream) {
    if (batch_size <= 0 || block_size <= 0) return;
    const int total_tokens = batch_size * block_size;
    if (aux_hidden_step_major == nullptr || start_pos_dev == nullptr || blas == nullptr ||
        static_cast<size_t>(total_tokens) > max_precommit_tokens_) {
        throw std::invalid_argument("DFlash2Model::precompute_context_kv: invalid arguments");
    }

    // 使用专用常驻预提交缓冲区（完全不访问临时显存池，可安全地在独立非阻塞流上
    // 与目标模型第 37-39 层及 lm_head 重叠执行）。
    gemm_bf16_pdl(blas, aux_hidden_step_major, fc_weight_, precommit_ctx_hidden_,
                  total_tokens, static_cast<int>(kDFlash2HiddenSize),
                  static_cast<int>(kDFlash2TargetFeatureDim),
                  precommit_gemm_ws_, precommit_gemm_ws_bytes_, stream,
                  /*pdl_wait=*/false, /*pdl_trigger=*/true);
    dflash2_launch_pdl(dim3(static_cast<unsigned int>(total_tokens)), dim3(256u), stream,
                       dflash2_rms_norm_2048_kernel,
                       precommit_ctx_hidden_, hidden_norm_, precommit_ctx_hidden_,
                       total_tokens, kDFlash2RmsEps);

    dflash2_context_kv_layers(
        layers_, precommit_ctx_hidden_, precommit_kv_proj_out_, total_tokens,
        precommit_gemm_ws_, precommit_gemm_ws_bytes_, blas, stream,
        dflash2_precompute_kv_stage_kernel, precomputed_kv_staging_,
        batch_size, block_size, start_pos_dev, kDFlash2RmsEps);
}

void DFlash2Model::scatter_precomputed_kv_device(int batch_size,
                                                 int block_size,
                                                 const int32_t* num_tokens_dev,
                                                 const int32_t* kv_slots_dev,
                                                 const int32_t* start_pos_dev,
                                                 cudaStream_t stream) {
    if (batch_size <= 0 || block_size <= 0) return;
    const int total_tokens = batch_size * block_size;
    if (kv_slots_dev == nullptr || start_pos_dev == nullptr ||
        static_cast<size_t>(total_tokens) > max_precommit_tokens_) {
        throw std::invalid_argument("DFlash2Model::scatter_precomputed_kv_device: invalid arguments");
    }

    dflash2_launch_pdl(dim3(static_cast<unsigned int>(total_tokens),
                            static_cast<unsigned int>(kDFlash2NumLayers)),
                       dim3(64u), stream,
                       dflash2_scatter_precomputed_kv_kernel,
                       precomputed_kv_staging_, k_cache_, v_cache_,
                       static_cast<int>(max_kv_slots_),
                       batch_size, block_size,
                       num_tokens_dev, kv_slots_dev, start_pos_dev);
}

void DFlash2Model::precompute_context_kv_ragged(const __nv_bfloat16* aux_hidden_ragged,
                                                int total_tokens,
                                                int batch_size,
                                                const int32_t* cu_seqlens_q_dev,
                                                const int32_t* seq_ids_dev,
                                                const int32_t* start_pos_dev,
                                                cublasHandle_t blas,
                                                cudaStream_t stream) {
    if (total_tokens <= 0 || batch_size <= 0) return;
    if (aux_hidden_ragged == nullptr ||
        cu_seqlens_q_dev == nullptr ||
        seq_ids_dev == nullptr ||
        start_pos_dev == nullptr ||
        blas == nullptr ||
        static_cast<size_t>(total_tokens) > max_precommit_tokens_) {
        throw std::invalid_argument("DFlash2Model::precompute_context_kv_ragged: invalid arguments");
    }

    // 专用常驻预提交临时缓冲区（完全不访问临时显存池，可在辅助流上安全重叠执行）。
    gemm_bf16_pdl(blas, aux_hidden_ragged, fc_weight_, precommit_ctx_hidden_,
                  total_tokens, static_cast<int>(kDFlash2HiddenSize),
                  static_cast<int>(kDFlash2TargetFeatureDim),
                  precommit_gemm_ws_, precommit_gemm_ws_bytes_, stream,
                  /*pdl_wait=*/false, /*pdl_trigger=*/true);
    dflash2_launch_pdl(dim3(static_cast<unsigned int>(total_tokens)), dim3(256u), stream,
                       dflash2_rms_norm_2048_kernel,
                       precommit_ctx_hidden_, hidden_norm_, precommit_ctx_hidden_,
                       total_tokens, kDFlash2RmsEps);

    dflash2_context_kv_layers(
        layers_, precommit_ctx_hidden_, precommit_kv_proj_out_, total_tokens,
        precommit_gemm_ws_, precommit_gemm_ws_bytes_, blas, stream,
        dflash2_precompute_kv_stage_ragged_kernel, precomputed_kv_staging_,
        total_tokens, batch_size,
        cu_seqlens_q_dev, seq_ids_dev, start_pos_dev, kDFlash2RmsEps);
}

void DFlash2Model::scatter_precomputed_kv_ragged_device(int total_tokens,
                                                        int batch_size,
                                                        const int32_t* cu_seqlens_q_dev,
                                                        const int32_t* seq_ids_dev,
                                                        const int32_t* num_tokens_dev,
                                                        const int32_t* kv_slots_dev,
                                                        const int32_t* start_pos_dev,
                                                        cudaStream_t stream) {
    if (total_tokens <= 0 || batch_size <= 0) return;
    if (cu_seqlens_q_dev == nullptr ||
        seq_ids_dev == nullptr ||
        kv_slots_dev == nullptr ||
        start_pos_dev == nullptr ||
        static_cast<size_t>(total_tokens) > max_precommit_tokens_) {
        throw std::invalid_argument(
            "DFlash2Model::scatter_precomputed_kv_ragged_device: invalid arguments");
    }

    dflash2_launch_pdl(dim3(static_cast<unsigned int>(total_tokens),
                            static_cast<unsigned int>(kDFlash2NumLayers)),
                       dim3(64u), stream,
                       dflash2_scatter_precomputed_kv_ragged_kernel,
                       precomputed_kv_staging_, k_cache_, v_cache_,
                       static_cast<int>(max_kv_slots_),
                       total_tokens, batch_size,
                       cu_seqlens_q_dev, seq_ids_dev,
                       num_tokens_dev, kv_slots_dev, start_pos_dev);
}

void DFlash2Model::commit_context_kv_ragged_device(const __nv_bfloat16* aux_hidden_ragged,
                                                   int total_tokens,
                                                   int batch_size,
                                                   const int32_t* cu_seqlens_q_dev,
                                                   const int32_t* seq_ids_dev,
                                                   const int32_t* num_tokens_dev,
                                                   const int32_t* kv_slots_dev,
                                                   const int32_t* start_pos_dev,
                                                   cublasHandle_t blas,
                                                   cudaStream_t stream) {
    if (total_tokens <= 0 || batch_size <= 0) return;
    if (aux_hidden_ragged == nullptr ||
        cu_seqlens_q_dev == nullptr ||
        seq_ids_dev == nullptr ||
        kv_slots_dev == nullptr ||
        start_pos_dev == nullptr ||
        blas == nullptr ||
        total_tokens > static_cast<int>(kDFlash2SlidingWindow)) {
        throw std::invalid_argument("DFlash2Model::commit_context_kv_ragged_device: invalid arguments");
    }

    auto scope = arena_->scope();
    q4::BF16* ctx_hidden =
        arena_->alloc<q4::BF16>(static_cast<size_t>(total_tokens) * kDFlash2HiddenSize);
    q4::BF16* kv_proj_out =
        arena_->alloc<q4::BF16>(static_cast<size_t>(total_tokens) * kDFlash2KvFusedRows);
    void* gemm_ws = arena_->alloc_bytes(kDFlash2GemmWorkspaceBytes);

    gemm_bf16_pdl(blas, aux_hidden_ragged, fc_weight_, ctx_hidden,
                  total_tokens, static_cast<int>(kDFlash2HiddenSize),
                  static_cast<int>(kDFlash2TargetFeatureDim),
                  gemm_ws, kDFlash2GemmWorkspaceBytes, stream,
                  /*pdl_wait=*/false, /*pdl_trigger=*/true);
    dflash2_launch_pdl(dim3(static_cast<unsigned int>(total_tokens)), dim3(256u), stream,
                       dflash2_rms_norm_2048_kernel,
                       ctx_hidden, hidden_norm_, ctx_hidden, total_tokens, kDFlash2RmsEps);

    dflash2_context_kv_layers(
        layers_, ctx_hidden, kv_proj_out, total_tokens,
        gemm_ws, kDFlash2GemmWorkspaceBytes, blas, stream,
        dflash2_commit_kv_scatter_ragged_kernel, k_cache_, v_cache_,
        static_cast<int>(max_kv_slots_),
        total_tokens, batch_size,
        cu_seqlens_q_dev, seq_ids_dev,
        num_tokens_dev, kv_slots_dev, start_pos_dev,
        kDFlash2RmsEps);
}

void DFlash2Model::draft_block(const DFlash2DraftParams& params,
                               cublasHandle_t blas,
                               cudaStream_t stream) {
    if (blas == nullptr ||
        params.target_embed_tokens == nullptr ||
        params.target_lm_head == nullptr ||
        params.anchor_token_ids == nullptr ||
        params.kv_slots == nullptr ||
        params.prefix_lens == nullptr ||
        params.out_draft_tokens == nullptr ||
        params.batch_size < 1 || static_cast<size_t>(params.batch_size) > max_batch_size_ ||
        params.block_size < 2 || params.block_size > static_cast<int>(kDFlash2BlockSize)) {
        throw std::invalid_argument("DFlash2Model::draft_block: invalid parameters");
    }

    const int B = params.batch_size;
    const int blk = params.block_size;
    const int M = B * blk;
    const int gamma = blk - 1;
    const int G_rows = B * gamma;
    const int split_k = dflash2_attn_split_k(B);
    const int num_sms = (params.num_sms > 0) ? params.num_sms : q4_get_device_sm_count();

    auto scope = arena_->scope();
    q4::BF16* x = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kDFlash2HiddenSize);
    q4::BF16* h = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kDFlash2HiddenSize);
    q4::BF16* h_in = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kDFlash2HiddenSize);
    q4::BF16* conv_delta = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kDFlash2ConvProjRows);
    q4::BF16* qkv_raw = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kDFlash2QkvFusedRows);
    q4::BF16* q_rot = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kDFlash2QProjRows);
    q4::BF16* k_rot = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kDFlash2KVProjRows);
    q4::BF16* v_self = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kDFlash2KVProjRows);
    q4::BF16* attn_out = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kDFlash2HiddenSize);
    q4::BF16* proj_out = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kDFlash2HiddenSize);

    float* partial_acc = arena_->alloc<float>(
        static_cast<size_t>(M) * kDFlash2NumQHeads * static_cast<size_t>(split_k) * kDFlash2HeadDim);
    float* partial_m = arena_->alloc<float>(
        static_cast<size_t>(M) * kDFlash2NumQHeads * static_cast<size_t>(split_k));
    float* partial_l = arena_->alloc<float>(
        static_cast<size_t>(M) * kDFlash2NumQHeads * static_cast<size_t>(split_k));

    q4::BF16* mlp_gate_up = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kDFlash2GateUpFusedRows);
    q4::BF16* mlp_mid = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kDFlash2IntermediateSize);
    q4::BF16* pred_hidden_alloc =
        (B > 1) ? arena_->alloc<q4::BF16>(static_cast<size_t>(G_rows) * kDFlash2HiddenSize) : nullptr;
    q4::BF16* hp = arena_->alloc<q4::BF16>(static_cast<size_t>(G_rows) * kDFlash2SelectorRank);
    float* unary_vals = arena_->alloc<float>(static_cast<size_t>(G_rows) * kDFlash2SelectorTopK);
    int32_t* cand_ids = params.out_cand_ids
                            ? params.out_cand_ids
                            : arena_->alloc<int32_t>(static_cast<size_t>(G_rows) * kDFlash2SelectorTopK);
    const size_t shared_ws_bytes =
        std::max(kDFlash2GemmWorkspaceBytes, dflash2_lm_head_topk_ws_bytes(G_rows, num_sms));
    void* shared_ws = arena_->alloc_bytes(shared_ws_bytes);
    void* aux_ws = arena_->alloc_bytes(size_t{256} << 10);

    // 1. 输入词嵌入 + 第 0 层 input_layernorm（核函数提前启动衔接）
    dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                       dflash2_embed_block_kernel,
                       params.target_embed_tokens, params.anchor_token_ids, x,
                       B, blk, kDFlash2MaskTokenId);
    dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                       dflash2_rms_norm_2048_kernel,
                       x, layers_[0].input_layernorm, h, M, kDFlash2RmsEps);

    q4::BF16* final_hidden = params.out_final_hidden ? params.out_final_hidden : h;

    // 2. 5 层 DFlash2 因果滑动窗口层
    //    当 M <= 32（B=1..4 blk=2..8、B=8 blk=4、B=16 blk=2）时：
    //      - 单波次 SM120 Split-K Tensor Core 矩阵乘法（M<=8 用 m8，M=9..16 用 m16，M=17..32 用 m32），
    //        配融合后续算子（消除尾延迟，L2::128B 预取，可选环境变量控制的 W8A16 权重）
    //      - 融合 MLP Gate+Up Tensor Core + SwiGLU（减少 5 次启动，X 读取减半）
    //    全部使用严格 IEEE FP32 累加、精确 BF16 舍入边界与完整核函数提前启动衔接！
    const bool use_m8_fused = (M <= 8);
    const bool use_m16_fused = (M > 8 && M <= 16);
    const bool use_m32_fused = (M > 16 && M <= 32);
    const bool use_tc_fused = use_m8_fused || use_m16_fused || use_m32_fused;
    const int w8_layers_mode =
        (params.draft_weights_w8_mode >= 0)
            ? (has_draft_layers_w8a16() ? params.draft_weights_w8_mode : 0)
            : (has_draft_layers_w8a16() ? dflash2_env_draft_w8_mode() : 0);
    // Select once for all five layers. Mixed W8 keeps the original schedule even in layer 0.
    const bool early_bf16 = use_tc_fused && w8_layers_mode == 0;
    const auto reduce_gqa = early_bf16
        ? dflash2_sliding_gqa_reduce_kernel<true>
        : dflash2_sliding_gqa_reduce_kernel<false>;
    const auto reduce_conv_in = early_bf16
        ? dflash2_reduce_grouped_conv_in_kernel<2, true>
        : dflash2_reduce_grouped_conv_in_kernel<2>;
    const auto reduce_residual_2 = early_bf16
        ? dflash2_reduce_grouped_conv_residual_rmsnorm_kernel<2, true>
        : dflash2_reduce_grouped_conv_residual_rmsnorm_kernel<2>;
    const auto reduce_residual_3 = early_bf16
        ? dflash2_reduce_grouped_conv_residual_rmsnorm_kernel<3, true>
        : dflash2_reduce_grouped_conv_residual_rmsnorm_kernel<3>;
    float* splitk_ws = static_cast<float*>(shared_ws);
    auto launch_splitk_tc = [&](bool use_w8_l, dim3 grid, dim3 block,
                                const q4::BF16* in_x,
                                const q4::BF16* in_w_bf16,
                                const int8_t* in_w_i8,
                                const float* in_w_scales,
                                int n_out, int k_in, int k_chunk) {
        if (use_w8_l) {
            if (use_m8_fused) {
                dflash2_launch_pdl(grid, block, stream,
                                   dflash2_gemm_splitk_tc_w8_m8_kernel<4, 4, true>,
                                   in_x, in_w_i8, in_w_scales, splitk_ws, M, n_out, k_in, k_chunk);
            } else if (use_m16_fused) {
                dflash2_launch_pdl(grid, block, stream,
                                   dflash2_gemm_splitk_tc_w8_m16_kernel<4, 4, true>,
                                   in_x, in_w_i8, in_w_scales, splitk_ws, M, n_out, k_in, k_chunk);
            } else {
                dflash2_launch_pdl(grid, block, stream,
                                   dflash2_gemm_splitk_tc_w8_m32_kernel<4, 3, true>,
                                   in_x, in_w_i8, in_w_scales, splitk_ws, M, n_out, k_in, k_chunk);
            }
        } else {
            if (use_m8_fused) {
                dflash2_launch_pdl(grid, block, stream,
                                   dflash2_gemm_splitk_tc_m8_kernel<4, 4, true>,
                                   in_x, in_w_bf16, splitk_ws, M, n_out, k_in, k_chunk);
            } else if (use_m16_fused) {
                dflash2_launch_pdl(grid, block, stream,
                                   dflash2_gemm_splitk_tc_m16_kernel<4, 4, true>,
                                   in_x, in_w_bf16, splitk_ws, M, n_out, k_in, k_chunk);
            } else {
                dflash2_launch_pdl(grid, block, stream,
                                   dflash2_gemm_splitk_tc_m32_kernel<4, 3, true>,
                                   in_x, in_w_bf16, splitk_ws, M, n_out, k_in, k_chunk);
            }
        }
    };
    for (int l = 0; l < static_cast<int>(kDFlash2NumLayers); ++l) {
        const auto& lw = layers_[static_cast<size_t>(l)];
        const auto& w8 = layers_w8_[static_cast<size_t>(l)];
        const bool use_w8_l = (w8_layers_mode == 1) || (w8_layers_mode == 2 && l > 0);

        // 2a. Attention Grouped Dynamic Conv (side 0) — `h` is already RMSNorm(x, input_layernorm_l)
        if (use_tc_fused) {
            // conv_proj [M, 512]: Split-K=2 (64x2 = 128 CTAs, 2x fewer partials for reduce_conv_in<2>).
            launch_splitk_tc(use_w8_l, dim3(static_cast<unsigned int>(kDFlash2ConvProjRows / 8u), 2u),
                             dim3(128u), h, lw.attn_conv_proj, w8.attn_conv_proj, w8.attn_conv_scales,
                             static_cast<int>(kDFlash2ConvProjRows),
                             static_cast<int>(kDFlash2HiddenSize), 1024);
            dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                               reduce_conv_in,
                               h, splitk_ws, lw.attn_conv_base, conv_delta, h_in, M, blk);
        } else {
            gemm_bf16_pdl(blas, h, lw.attn_conv_proj, conv_delta,
                          M, static_cast<int>(kDFlash2ConvProjRows), static_cast<int>(kDFlash2HiddenSize),
                          shared_ws, kDFlash2GemmWorkspaceBytes, stream,
                          /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
            dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                               dflash2_grouped_conv_in_kernel,
                               h, conv_delta, lw.attn_conv_base, h_in, M, blk);
        }

        // 2b. Fused QKV projection + QK-Norm + NeoX RoPE
        if (use_tc_fused) {
            if (use_w8_l && use_m32_fused) {
                // qkv_proj W8 M=17..32: N16-tiled (160x2 = 320 CTAs, 2 N-warps share L1 X -> 2x less L2!).
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(kDFlash2QkvFusedRows / 16u), 2u),
                                   dim3(128u), stream,
                                   dflash2_gemm_splitk_tc_w8_n16_m32_kernel<2, 4, true>,
                                   h_in, w8.qkv_proj, w8.qkv_scales, splitk_ws, M,
                                   static_cast<int>(kDFlash2QkvFusedRows),
                                   static_cast<int>(kDFlash2HiddenSize), 1024);
            } else {
                // qkv_proj [M, 2560]：Split-K=2（320x2 = 640 个线程块，单波次完成），归约融合进 qkv_norm_rope。
                launch_splitk_tc(use_w8_l, dim3(static_cast<unsigned int>(kDFlash2QkvFusedRows / 8u), 2u),
                                 dim3(128u), h_in, lw.qkv_proj, w8.qkv_proj, w8.qkv_scales,
                                 static_cast<int>(kDFlash2QkvFusedRows),
                                 static_cast<int>(kDFlash2HiddenSize), 1024);
            }
            dflash2_launch_pdl(dim3(static_cast<unsigned int>(M), 20u), dim3(64u), stream,
                               dflash2_reduce_qkv_norm_rope_kernel<2>,
                               splitk_ws, lw.q_norm, lw.k_norm, params.prefix_lens,
                               q_rot, k_rot, v_self, M, blk, kDFlash2RmsEps);
        } else {
            gemm_bf16_pdl(blas, h_in, lw.qkv_proj, qkv_raw,
                          M, static_cast<int>(kDFlash2QkvFusedRows), static_cast<int>(kDFlash2HiddenSize),
                          shared_ws, kDFlash2GemmWorkspaceBytes, stream,
                          /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
            dflash2_launch_pdl(dim3(static_cast<unsigned int>(M), 20u), dim3(64u), stream,
                               dflash2_qkv_norm_rope_kernel,
                               qkv_raw, lw.q_norm, lw.k_norm, params.prefix_lens,
                               q_rot, k_rot, v_self, M, blk, kDFlash2RmsEps);
        }

        // 2c. SM120 Tensor Core 因果滑动窗口 GQA（按设备自适应 split-K，核函数提前启动衔接）
        dflash2_launch_pdl(dim3(static_cast<unsigned int>(B * 2), static_cast<unsigned int>(split_k)),
                           dim3(256u), stream,
                           dflash2_sliding_gqa_tc_splitk_kernel,
                           q_rot, k_rot, v_self, k_cache_, v_cache_,
                           params.kv_slots, params.prefix_lens, params.kv_valid_starts,
                           partial_acc, partial_m, partial_l,
                           l, B, blk, split_k);
        dflash2_launch_pdl(dim3(static_cast<unsigned int>(M), 16u), dim3(128u), stream,
                           reduce_gqa,
                           partial_acc, partial_m, partial_l,
                           params.prefix_lens, params.kv_valid_starts,
                           attn_out, M, blk, split_k);

        // 2d. o_proj + Fused Attention Conv(side=1) + Residual Add + post_attention_layernorm
        if (use_tc_fused) {
            if (use_w8_l && use_m32_fused) {
                // o_proj W8 M=17..32: N16-tiled Split-K=4 (128x4 = 512 CTAs, 64T, zero SMEM/barrier, 2x less L2 X!).
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(kDFlash2HiddenSize / 16u), 4u),
                                   dim3(64u), stream,
                                   dflash2_gemm_splitk_tc_w8_n16_m32_kernel<1, 6, true>,
                                   attn_out, w8.o_proj, w8.o_scales, splitk_ws, M,
                                   static_cast<int>(kDFlash2HiddenSize),
                                   static_cast<int>(kDFlash2QProjRows), 512);
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                                   dflash2_reduce_grouped_conv_residual_rmsnorm_kernel<4>,
                                   splitk_ws, conv_delta, lw.attn_conv_base, x,
                                   lw.post_attention_layernorm, h,
                                   M, blk, /*write_residual=*/true, kDFlash2RmsEps);
            } else {
                // o_proj [M, 2048]: Split-K=2 (256x2 = 512 CTAs, 128T kWarpsK=4, 2x fewer partials!), reduce<2>.
                launch_splitk_tc(use_w8_l, dim3(static_cast<unsigned int>(kDFlash2HiddenSize / 8u), 2u),
                                 dim3(128u), attn_out, lw.o_proj, w8.o_proj, w8.o_scales,
                                 static_cast<int>(kDFlash2HiddenSize),
                                 static_cast<int>(kDFlash2QProjRows), 1024);
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                                   reduce_residual_2,
                                   splitk_ws, conv_delta, lw.attn_conv_base, x,
                                   lw.post_attention_layernorm, h,
                                   M, blk, /*write_residual=*/true, kDFlash2RmsEps);
            }
        } else {
            gemm_bf16_pdl(blas, attn_out, lw.o_proj, proj_out,
                          M, static_cast<int>(kDFlash2HiddenSize), static_cast<int>(kDFlash2QProjRows),
                          shared_ws, kDFlash2GemmWorkspaceBytes, stream,
                          /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
            dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                               dflash2_grouped_conv_residual_rmsnorm_kernel,
                               proj_out, conv_delta, lw.attn_conv_base, x,
                               lw.post_attention_layernorm, h,
                               M, blk, /*write_residual=*/true, kDFlash2RmsEps);
        }

        // 2e. MLP Grouped Dynamic Conv (side 0)
        if (use_tc_fused) {
            launch_splitk_tc(use_w8_l, dim3(static_cast<unsigned int>(kDFlash2ConvProjRows / 8u), 2u),
                             dim3(128u), h, lw.mlp_conv_proj, w8.mlp_conv_proj, w8.mlp_conv_scales,
                             static_cast<int>(kDFlash2ConvProjRows),
                             static_cast<int>(kDFlash2HiddenSize), 1024);
            dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                               reduce_conv_in,
                               h, splitk_ws, lw.mlp_conv_base, conv_delta, h_in, M, blk);
        } else {
            gemm_bf16_pdl(blas, h, lw.mlp_conv_proj, conv_delta,
                          M, static_cast<int>(kDFlash2ConvProjRows), static_cast<int>(kDFlash2HiddenSize),
                          shared_ws, kDFlash2GemmWorkspaceBytes, stream,
                          /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
            dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                               dflash2_grouped_conv_in_kernel,
                               h, conv_delta, lw.mlp_conv_base, h_in, M, blk);
        }

        // 2f. Fused Gate/Up + SwiGLU + Down + Fused MLP Conv(side=1) + Residual + Next/Final RMSNorm
        const bool is_last = (l + 1 == static_cast<int>(kDFlash2NumLayers));
        const q4::BF16* next_norm = is_last ? norm_ : layers_[static_cast<size_t>(l + 1)].input_layernorm;
        q4::BF16* next_h = is_last ? final_hidden : h;

        if (use_tc_fused) {
            // Fused MLP Gate+Up TC + SwiGLU (768 CTAs, -5 SwiGLU launches!).
            const dim3 mlp_grid(static_cast<unsigned int>(kDFlash2IntermediateSize / 8u));
            if (use_w8_l) {
                if (use_m8_fused) {
                    dflash2_launch_pdl(mlp_grid, dim3(128u), stream,
                                       dflash2_mlp_gate_up_swiglu_tc_w8_m8_kernel,
                                       h_in, w8.mlp_gate_up_proj, w8.mlp_gate_up_scales, mlp_mid, M);
                } else if (use_m16_fused) {
                    dflash2_launch_pdl(mlp_grid, dim3(128u), stream,
                                       dflash2_mlp_gate_up_swiglu_tc_w8_m16_kernel,
                                       h_in, w8.mlp_gate_up_proj, w8.mlp_gate_up_scales, mlp_mid, M);
                } else {
                    dflash2_launch_pdl(mlp_grid, dim3(64u), stream,
                                       dflash2_mlp_gate_up_swiglu_tc_w8_m32_kernel,
                                       h_in, w8.mlp_gate_up_proj, w8.mlp_gate_up_scales, mlp_mid, M);
                }
            } else {
                if (use_m8_fused) {
                    dflash2_launch_pdl(mlp_grid, dim3(128u), stream,
                                       dflash2_mlp_gate_up_swiglu_tc_m8_kernel,
                                       h_in, lw.mlp_gate_up_proj, mlp_mid, M);
                } else if (use_m16_fused) {
                    dflash2_launch_pdl(mlp_grid, dim3(128u), stream,
                                       dflash2_mlp_gate_up_swiglu_tc_m16_kernel,
                                       h_in, lw.mlp_gate_up_proj, mlp_mid, M);
                } else {
                    dflash2_launch_pdl(mlp_grid, dim3(64u), stream,
                                       dflash2_mlp_gate_up_swiglu_tc_m32_kernel,
                                       h_in, lw.mlp_gate_up_proj, mlp_mid, M);
                }
            }
            // mlp_down_proj [M, 2048] (K=6144)：
            //   - W8 M<=16 使用 Split-K=2（512 个线程块）。
            //   - W8 M=17..32：N16 分块 Split-K=4（128x4 = 512 个线程块，128 线程，L2 的 X 流量减半，单波次完成）
            //   - BF16 M=17..32：Split-K=3，64 线程（每 SM 驻留 6 个以上线程块，768 个线程块单波次完成，消除 752+16 跨波次尾延迟）
            //   - BF16 M<=16：Split-K=3，128 线程（768 个线程块）
            if (use_w8_l && !use_m32_fused) {
                launch_splitk_tc(true, dim3(static_cast<unsigned int>(kDFlash2HiddenSize / 8u), 2u),
                                 dim3(128u), mlp_mid, lw.mlp_down_proj, w8.mlp_down_proj, w8.mlp_down_scales,
                                 static_cast<int>(kDFlash2HiddenSize),
                                 static_cast<int>(kDFlash2IntermediateSize), 3072);
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                                   dflash2_reduce_grouped_conv_residual_rmsnorm_kernel<2>,
                                   splitk_ws, conv_delta, lw.mlp_conv_base, x,
                                   next_norm, next_h,
                                   M, blk, /*write_residual=*/!is_last, kDFlash2RmsEps);
            } else if (use_w8_l && use_m32_fused) {
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(kDFlash2HiddenSize / 16u), 4u),
                                   dim3(128u), stream,
                                   dflash2_gemm_splitk_tc_w8_n16_m32_kernel<2, 4, true>,
                                   mlp_mid, w8.mlp_down_proj, w8.mlp_down_scales, splitk_ws, M,
                                   static_cast<int>(kDFlash2HiddenSize),
                                   static_cast<int>(kDFlash2IntermediateSize), 1536);
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                                   dflash2_reduce_grouped_conv_residual_rmsnorm_kernel<4>,
                                   splitk_ws, conv_delta, lw.mlp_conv_base, x,
                                   next_norm, next_h,
                                   M, blk, /*write_residual=*/!is_last, kDFlash2RmsEps);
            } else if (!use_w8_l && use_m32_fused) {
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(kDFlash2HiddenSize / 8u), 3u),
                                   dim3(64u), stream,
                                   dflash2_gemm_splitk_tc_m32_kernel<2, 6, true>,
                                   mlp_mid, lw.mlp_down_proj, splitk_ws, M,
                                   static_cast<int>(kDFlash2HiddenSize),
                                   static_cast<int>(kDFlash2IntermediateSize), 2048);
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                                   reduce_residual_3,
                                   splitk_ws, conv_delta, lw.mlp_conv_base, x,
                                   next_norm, next_h,
                                   M, blk, /*write_residual=*/!is_last, kDFlash2RmsEps);
            } else {
                launch_splitk_tc(false, dim3(static_cast<unsigned int>(kDFlash2HiddenSize / 8u), 3u),
                                 dim3(128u), mlp_mid, lw.mlp_down_proj, w8.mlp_down_proj, w8.mlp_down_scales,
                                 static_cast<int>(kDFlash2HiddenSize),
                                 static_cast<int>(kDFlash2IntermediateSize), 2048);
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                                   reduce_residual_3,
                                   splitk_ws, conv_delta, lw.mlp_conv_base, x,
                                   next_norm, next_h,
                                   M, blk, /*write_residual=*/!is_last, kDFlash2RmsEps);
            }
        } else {
            gemm_bf16_pdl(blas, h_in, lw.mlp_gate_up_proj, mlp_gate_up,
                          M, static_cast<int>(kDFlash2GateUpFusedRows), static_cast<int>(kDFlash2HiddenSize),
                          shared_ws, kDFlash2GemmWorkspaceBytes, stream,
                          /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
            dflash2_launch_pdl(dim3(static_cast<unsigned int>(M * 3)), dim3(256u), stream,
                               dflash2_swiglu_kernel,
                               mlp_gate_up, mlp_mid, M);

            gemm_bf16_pdl(blas, mlp_mid, lw.mlp_down_proj, proj_out,
                          M, static_cast<int>(kDFlash2HiddenSize), static_cast<int>(kDFlash2IntermediateSize),
                          shared_ws, kDFlash2GemmWorkspaceBytes, stream,
                          /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);

            dflash2_launch_pdl(dim3(static_cast<unsigned int>(M)), dim3(256u), stream,
                               dflash2_grouped_conv_residual_rmsnorm_kernel,
                               proj_out, conv_delta, lw.mlp_conv_base, x,
                               next_norm, next_h,
                               M, blk, /*write_residual=*/!is_last, kDFlash2RmsEps);
        }
    }

    // 3. Prediction row extraction (slots 1..block_size-1; zero-copy when B == 1)
    const q4::BF16* pred_hidden = nullptr;
    if (B == 1) {
        pred_hidden = final_hidden + kDFlash2HiddenSize;
    } else {
        dflash2_launch_pdl(dim3(static_cast<unsigned int>(G_rows)), dim3(256u), stream,
                           dflash2_extract_pred_hidden_kernel,
                           final_hidden, pred_hidden_alloc, B, blk);
        pred_hidden = pred_hidden_alloc;
    }

    // 4. Optional dual-stream overlap: fork selector_hidden_proj on aux_stream concurrently with lm_head!
    const bool use_aux_overlap = (params.aux_stream != nullptr &&
                                  params.aux_blas != nullptr &&
                                  params.fork_event != nullptr &&
                                  params.join_event != nullptr);
    if (use_aux_overlap) {
        Q4_CHECK(cudaEventRecord(params.fork_event, stream));
        Q4_CHECK(cudaStreamWaitEvent(params.aux_stream, params.fork_event, 0));
        gemm_bf16(params.aux_blas, pred_hidden, selector_hidden_proj_, hp,
                  G_rows, static_cast<int>(kDFlash2SelectorRank), static_cast<int>(kDFlash2HiddenSize),
                  aux_ws, size_t{256} << 10, params.aux_stream, num_sms);
        Q4_CHECK(cudaEventRecord(params.join_event, params.aux_stream));
    }

    // 5. Fused LM Head Top-16: W4A16 SM120 TC (270.2 MB, single-pass M<=32!), W8A16 TC, or BF16
    int lm_head_sel = 0; // 0=BF16, 1=W8A16, 2=W4A16
    if (params.use_bf16_lm_head || params.draft_lm_head_mode == 0) {
        lm_head_sel = 0;
    } else if (params.draft_lm_head_mode == 2) {
        lm_head_sel = has_draft_lm_head_w4a16() ? 2 : (has_draft_lm_head_w8a16() ? 1 : 0);
    } else if (params.draft_lm_head_mode == 1) {
        lm_head_sel = has_draft_lm_head_w8a16() ? 1 : 0;
    } else {
        const int w4_mode = dflash2_env_lm_head_w4_mode();
        const bool allow_w4 = dflash2_should_use_w4_lm_head(w4_mode, params.greedy, params.batch_size);
        if (has_draft_lm_head_w4a16() && allow_w4) {
            lm_head_sel = 2;
        } else if (has_draft_lm_head_w8a16()) {
            lm_head_sel = 1;
        } else {
            lm_head_sel = 0;
        }
    }
    const int vocab_n = static_cast<int>(kDFlash2VocabSize);
    // Keep the BF16 fallback and oversized W8 requests on 16-row chunks.
    const bool wide_head = lm_head_sel == 2 ||
                           (lm_head_sel == 1 && G_rows <= static_cast<int>(kDFlash2LmHeadMaxBatch));
    const int chunk_cap = static_cast<int>(wide_head ? kDFlash2LmHeadMaxBatch : kDFlash2LmHeadSmallBatch);
    for (int off = 0; off < G_rows; off += chunk_cap) {
        const int chunk_m = std::min(chunk_cap, G_rows - off);
        if (lm_head_sel == 2) {
            const int grid_blocks = dflash2_lm_head_w4_topk_grid_blocks(vocab_n, num_sms, chunk_m);
            const size_t total_partials =
                static_cast<size_t>(chunk_m) * static_cast<size_t>(grid_blocks) * kDFlash2SelectorTopK;
            const size_t vals_bytes = round_up(total_partials * sizeof(float), kArenaAlignment);
            auto* ws_base = static_cast<uint8_t*>(shared_ws);
            auto* partial_vals = reinterpret_cast<float*>(ws_base);
            auto* partial_ids = reinterpret_cast<int32_t*>(ws_base + vals_bytes);

            if (chunk_m <= 8) {
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(grid_blocks)), dim3(256u), stream,
                                   dflash2_lm_head_topk_w4_tc_stage1_kernel<8>,
                                   pred_hidden + static_cast<size_t>(off) * kDFlash2HiddenSize,
                                   draft_lm_head_w4_, draft_lm_head_w4_scales_,
                                   partial_vals, partial_ids, chunk_m, vocab_n);
            } else if (chunk_m <= 16) {
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(grid_blocks)), dim3(128u), stream,
                                   dflash2_lm_head_topk_w4_tc_stage1_kernel<16>,
                                   pred_hidden + static_cast<size_t>(off) * kDFlash2HiddenSize,
                                   draft_lm_head_w4_, draft_lm_head_w4_scales_,
                                   partial_vals, partial_ids, chunk_m, vocab_n);
            } else {
                dflash2_launch_pdl(dim3(static_cast<unsigned int>(grid_blocks)), dim3(128u), stream,
                                   dflash2_lm_head_topk_w4_tc_stage1_kernel<32>,
                                   pred_hidden + static_cast<size_t>(off) * kDFlash2HiddenSize,
                                   draft_lm_head_w4_, draft_lm_head_w4_scales_,
                                   partial_vals, partial_ids, chunk_m, vocab_n);
            }
            launch_dflash2_merge_top16(
                partial_vals, partial_ids,
                unary_vals + static_cast<size_t>(off) * kDFlash2SelectorTopK,
                cand_ids + static_cast<size_t>(off) * kDFlash2SelectorTopK,
                chunk_m, grid_blocks, stream);
        } else if (lm_head_sel == 1) {
            const int grid_blocks = dflash2_lm_head_topk_grid_blocks(vocab_n, num_sms, chunk_m);
            const size_t total_partials =
                static_cast<size_t>(chunk_m) * static_cast<size_t>(grid_blocks) * kDFlash2SelectorTopK;
            const size_t vals_bytes = round_up(total_partials * sizeof(float), kArenaAlignment);
            auto* ws_base = static_cast<uint8_t*>(shared_ws);
            auto* partial_vals = reinterpret_cast<float*>(ws_base);
            auto* partial_ids = reinterpret_cast<int32_t*>(ws_base + vals_bytes);

            const auto stage1 = chunk_m <= 8  ? dflash2_lm_head_topk_w8_tc_stage1_kernel<8>
                              : chunk_m <= 16 ? dflash2_lm_head_topk_w8_tc_stage1_kernel<16>
                              : chunk_m <= 24 ? dflash2_lm_head_topk_w8_tc_stage1_kernel<24>
                                              : dflash2_lm_head_topk_w8_tc_stage1_kernel<32>;
            dflash2_launch_pdl(dim3(static_cast<unsigned int>(grid_blocks)), dim3(256u), stream, stage1,
                               pred_hidden + static_cast<size_t>(off) * kDFlash2HiddenSize,
                               draft_lm_head_w8_, draft_lm_head_w8_scales_,
                               partial_vals, partial_ids, chunk_m, vocab_n);
            launch_dflash2_merge_top16(
                partial_vals, partial_ids,
                unary_vals + static_cast<size_t>(off) * kDFlash2SelectorTopK,
                cand_ids + static_cast<size_t>(off) * kDFlash2SelectorTopK,
                chunk_m, grid_blocks, stream);
        } else {
            launch_lm_head_topk_bf16_batched(
                pred_hidden + static_cast<size_t>(off) * kDFlash2HiddenSize,
                params.target_lm_head,
                unary_vals + static_cast<size_t>(off) * kDFlash2SelectorTopK,
                cand_ids + static_cast<size_t>(off) * kDFlash2SelectorTopK,
                shared_ws,
                shared_ws_bytes,
                chunk_m,
                vocab_n,
                static_cast<int>(kDFlash2HiddenSize),
                static_cast<int>(kDFlash2SelectorTopK),
                stream,
                num_sms);
        }
    }

    // 6. Low-Rank Candidate Path Selector (R = 256, K = 16, optional top_p + expected_accept)
    if (use_aux_overlap) {
        Q4_CHECK(cudaStreamWaitEvent(stream, params.join_event, 0));
    } else {
        gemm_bf16_pdl(blas, pred_hidden, selector_hidden_proj_, hp,
                      G_rows, static_cast<int>(kDFlash2SelectorRank), static_cast<int>(kDFlash2HiddenSize),
                      aux_ws, size_t{256} << 10, stream,
                      /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
    }

    if (params.out_draft_tokens_b != nullptr) {
        if (B != 1) {
            throw std::invalid_argument(
                "DFlash2Model::draft_block: 2-branch tree selector requires batch_size == 1");
        }
        // Only the three-token greedy engine tree permits shared prefixes.
        // Keep the fixed-root selector for probability outputs and sampling.
        static const bool split_enabled = [] {
            const char* value = std::getenv("Q4_DFLASH_B1_SPLIT");
            return value && value[0] == '1' && value[1] == '\0';
        }();
        const bool adaptive_split = split_enabled &&
            params.greedy && gamma == 3 && params.out_router_metrics &&
            !params.out_draft_probs && !params.out_draft_probs_b;
        dflash2_launch_pdl(dim3(1u), dim3(256u), stream,
                           adaptive_split ? dflash2_candidate_selector_tree2_kernel<true>
                                          : dflash2_candidate_selector_tree2_kernel<false>,
                           hp, cand_ids, unary_vals,
                           selector_pred_codebook_, selector_succ_codebook_,
                           params.anchor_token_ids,
                           params.greedy, params.temperatures, params.top_ps,
                           params.selector_uniforms, params.selector_uniforms_b,
                           params.out_draft_tokens, params.out_draft_tokens_b,
                           params.out_draft_probs, params.out_draft_probs_b,
                           params.out_expected_accept,
                           params.out_router_metrics,
                           gamma);
    } else {
        dflash2_launch_pdl(dim3(static_cast<unsigned int>(B)), dim3(256u), stream,
                           params.greedy ? dflash2_candidate_selector_kernel<true>
                                         : dflash2_candidate_selector_kernel<false>,
                           hp, cand_ids, unary_vals,
                           selector_pred_codebook_, selector_succ_codebook_,
                           params.anchor_token_ids,
                           params.temperatures, params.top_ps, params.selector_uniforms,
                           params.out_draft_tokens, params.out_draft_probs, params.out_expected_accept,
                           B, gamma);
    }
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
