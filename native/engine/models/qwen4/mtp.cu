#include "engine/models/qwen4/mtp.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "engine/ops/sm120_primitives.cuh"
#include <cuda_fp16.h>
#endif

namespace q4::engine {
namespace {

constexpr size_t bf16_bytes(size_t elems) noexcept {
    return elems * 2u;
}

void append_hc_specs_mtp(std::vector<TensorSpec>& out, const std::string& pfx) {
    out.push_back({pfx + "hc_norm.weight", "BF16", {kHcDim}});
    out.push_back({pfx + "input_mix_weight_down.weight", "BF16", {kHcRank, kHcDim}});
    out.push_back({pfx + "block_inject_weight.weight", "BF16", {kHcInjectRows, kHcDim}});
    out.push_back({pfx + "input_mix_weight_up.weight", "BF16", {kHcDim, kHcRank}});
}

void append_expert_specs_mtp(std::vector<TensorSpec>& out, const std::string& mlp_pfx) {
    constexpr const char* kNames[3] = {"gate", "up", "down"};
    for (size_t e = 0; e < kExperts; ++e) {
        for (int op = 0; op < 3; ++op) {
            const size_t n = (op == 2) ? kHidden : kExpertIntermediate;
            const size_t k = (op == 2) ? kExpertIntermediate : kHidden;
            std::string key = mlp_pfx + "experts." + std::to_string(e) + "." +
                              kNames[op] + "_proj.weight";
            out.push_back({key, "F8_E4M3", {n, k}});
            out.push_back({key + "_scale_inv", "F32", {n / kFp8Block, k / kFp8Block}});
        }
    }
}

HcOffsets plan_hc_mtp(ArenaPlanner& dense) {
    HcOffsets off{};
    off.norm = dense.allocate(bf16_bytes(kHcDim));
    off.packed_down_inject = dense.allocate(bf16_bytes(kHcPackedRows * kHcDim));
    off.up = dense.allocate(bf16_bytes(kHcDim * kHcRank));
    return off;
}

} // namespace

// ============================================================================
// Pure-CPU checkpoint specs, validation, pool layout, and VRAM budget
// ============================================================================
std::vector<TensorSpec> expected_mtp_specs(bool include_experts) {
    std::vector<TensorSpec> out;
    out.reserve(include_experts ? kMtpTotalTensorCount : kMtpDenseTensorCount);

    // Top-level MTP fusion & final mixer (7 BF16 tensors).
    out.push_back({"mtp.fc_embedding.weight", "BF16", {kHidden, kHidden}});
    out.push_back({"mtp.fc_hidden.weight", "BF16", {kHidden, kHidden}});
    out.push_back({"mtp.pre_fc_norm_embedding.weight", "BF16", {kHidden}});
    out.push_back({"mtp.pre_fc_norm_hidden.weight", "BF16", {kHcDim}});
    out.push_back({"mtp.hyper_connection_mixer.hc_norm.weight", "BF16", {kHcDim}});
    out.push_back({"mtp.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {kHcRank, kHcDim}});
    out.push_back({"mtp.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", {kHcDim, kHcRank}});

    // Layer 0 HC blocks (8 BF16 tensors).
    constexpr const char* kLayer = "mtp.layers.0.";
    append_hc_specs_mtp(out, std::string(kLayer) + "attn_hyper_connection.");
    append_hc_specs_mtp(out, std::string(kLayer) + "mlp_hyper_connection.");

    // Layer 0 QSA self-attention (9 BF16 tensors).
    const std::string attn = std::string(kLayer) + "self_attn.";
    out.push_back({attn + "q_proj.weight", "BF16", {kQsaQRows, kHidden}});
    out.push_back({attn + "k_proj.weight", "BF16", {kQsaKRows, kHidden}});
    out.push_back({attn + "v_proj.weight", "BF16", {kQsaVRows, kHidden}});
    out.push_back({attn + "indexer.index_qk_proj.weight", "BF16", {kQsaIdxRows, kHidden}});
    out.push_back({attn + "o_proj.weight", "BF16", {kHidden, kQsaOCols}});
    out.push_back({attn + "q_norm.weight", "BF16", {kQsaHeadDim}});
    out.push_back({attn + "k_norm.weight", "BF16", {kQsaHeadDim}});
    out.push_back({attn + "indexer.q_layernorm.weight", "BF16", {kQsaIdxHeadDim}});
    out.push_back({attn + "indexer.k_layernorm.weight", "BF16", {kQsaIdxHeadDim}});

    // Layer 0 MoE dense (5 BF16 tensors).
    const std::string mlp = std::string(kLayer) + "mlp.";
    out.push_back({mlp + "gate.weight", "BF16", {kExperts, kHidden}});
    out.push_back({mlp + "shared_expert_gate.weight", "BF16", {1, kHidden}});
    out.push_back({mlp + "shared_expert.gate_proj.weight", "BF16", {kExpertIntermediate, kHidden}});
    out.push_back({mlp + "shared_expert.up_proj.weight", "BF16", {kExpertIntermediate, kHidden}});
    out.push_back({mlp + "shared_expert.down_proj.weight", "BF16", {kHidden, kExpertIntermediate}});

    if (include_experts) {
        append_expert_specs_mtp(out, mlp);
    }
    return out;
}

ValidationReport validate_mtp_checkpoint_layout(const q4::Model& model,
                                                bool check_experts) {
    const auto specs = expected_mtp_specs(check_experts);
    ValidationReport report{};
    for (const TensorSpec& spec : specs) {
        const q4::TensorView& view = model.at(spec.name);
        if (is_forbidden_scale_dtype(view.dtype)) {
            throw std::runtime_error("Forbidden E8M0/quant-mutated dtype for MTP tensor " +
                                     spec.name + ": " + view.dtype);
        }
        if (view.dtype != spec.dtype) {
            throw std::runtime_error("MTP dtype mismatch for " + spec.name +
                                     ": expected " + spec.dtype + ", got " + view.dtype);
        }
        if (view.shape != spec.shape) {
            throw std::runtime_error("MTP shape mismatch for " + spec.name);
        }
        const size_t expected_sz = spec.expected_bytes();
        if (view.bytes != expected_sz) {
            throw std::runtime_error("MTP byte size mismatch for " + spec.name +
                                     ": expected " + std::to_string(expected_sz) +
                                     ", got " + std::to_string(view.bytes));
        }
        ++report.checked_tensors;
        if (spec.dtype == "BF16") {
            report.bf16_bytes += view.bytes;
        } else if (spec.dtype == "F8_E4M3") {
            report.fp8_expert_bytes += view.bytes;
        } else if (spec.dtype == "F32") {
            report.fp32_scale_bytes += view.bytes;
        } else {
            report.other_bytes += view.bytes;
        }
    }
    return report;
}

MtpWeightPoolLayout plan_mtp_weight_pools(bool include_experts, size_t alignment) {
    const size_t kHuge = size_t{1} << 40;
    ArenaPlanner dense(kHuge, alignment);
    ArenaPlanner fp8(kHuge, alignment);
    ArenaPlanner scales(kHuge, alignment);

    MtpWeightPoolLayout layout{};
    layout.fc_embedding = dense.allocate(bf16_bytes(kHidden * kHidden));
    layout.fc_hidden = dense.allocate(bf16_bytes(kHidden * kHidden));
    layout.pre_fc_norm_embedding = dense.allocate(bf16_bytes(kHidden));
    layout.pre_fc_norm_hidden = dense.allocate(bf16_bytes(kHcDim));

    // Final HC mixer has use_combine=False (no block_inject_weight, unpadded [256, 8192]).
    layout.final_mixer.norm = dense.allocate(bf16_bytes(kHcDim));
    layout.final_mixer.down = dense.allocate(bf16_bytes(kHcRank * kHcDim));
    layout.final_mixer.up = dense.allocate(bf16_bytes(kHcDim * kHcRank));

    layout.attn_hc = plan_hc_mtp(dense);
    layout.mlp_hc = plan_hc_mtp(dense);

    layout.qsa.qkv_idx_proj = dense.allocate(bf16_bytes(kQsaQkvIdxRows * kHidden));
    layout.qsa.o_proj = dense.allocate(bf16_bytes(kHidden * kQsaOCols));
    layout.qsa.q_norm = dense.allocate(bf16_bytes(kQsaHeadDim));
    layout.qsa.k_norm = dense.allocate(bf16_bytes(kQsaHeadDim));
    layout.qsa.indexer_q_norm = dense.allocate(bf16_bytes(kQsaIdxHeadDim));
    layout.qsa.indexer_k_norm = dense.allocate(bf16_bytes(kQsaIdxHeadDim));

    layout.mlp.router = dense.allocate(bf16_bytes(kExperts * kHidden));
    layout.mlp.shared_expert_gate = dense.allocate(bf16_bytes(kHidden));
    layout.mlp.shared_expert_gate_up = dense.allocate(bf16_bytes(kExpertGateUpRows * kHidden));
    layout.mlp.shared_expert_down = dense.allocate(bf16_bytes(kHidden * kExpertIntermediate));

    if (include_experts) {
        layout.mlp.w13 = fp8.allocate(kExpertW13LayerBytes);
        layout.mlp.w2 = fp8.allocate(kExpertW2LayerBytes);
        layout.mlp.w13_scale_inv = scales.allocate(kExpertW13ScaleLayerElems * sizeof(float));
        layout.mlp.w2_scale_inv = scales.allocate(kExpertW2ScaleLayerElems * sizeof(float));
    }

    auto align_up = [alignment](size_t n) noexcept {
        return (n + alignment - 1u) & ~(alignment - 1u);
    };
    layout.dense_bf16_bytes = align_up(dense.used());
    layout.fp8_expert_bytes = align_up(fp8.used());
    layout.fp32_scale_bytes = align_up(scales.used());
    return layout;
}

MtpBudget calculate_mtp_budget(const LoadOptions& opts) {
    const auto layout = plan_mtp_weight_pools(opts.load_experts, kArenaAlignment);
    MtpBudget b{};
    b.fc_embedding_bytes = bf16_bytes(kHidden * kHidden);
    b.fc_hidden_bytes = bf16_bytes(kHidden * kHidden);
    b.pre_fc_norms_bytes = bf16_bytes(kHidden + kHcDim);
    b.final_mixer_bytes = bf16_bytes(kHcDim + 2u * kHcRank * kHcDim);
    const size_t single_hc_unpadded =
        bf16_bytes(kHcDim + kHcRank * kHcDim + kHcInjectRows * kHcDim + kHcDim * kHcRank);
    b.layer_hc_bytes = 2u * single_hc_unpadded;
    b.hc_padding_bytes = 2u * bf16_bytes(kHcPadRows * kHcDim);
    b.qsa_dense_bytes = bf16_bytes(kQsaQkvIdxRows * kHidden + kHidden * kQsaOCols +
                                   2u * kQsaHeadDim + 2u * kQsaIdxHeadDim);
    b.mlp_dense_bytes = bf16_bytes(kExperts * kHidden + kHidden +
                                   kExpertGateUpRows * kHidden + kHidden * kExpertIntermediate);
    b.dense_bf16_unaligned_bytes =
        b.fc_embedding_bytes + b.fc_hidden_bytes + b.pre_fc_norms_bytes +
        b.final_mixer_bytes + b.layer_hc_bytes + b.qsa_dense_bytes + b.mlp_dense_bytes;
    b.dense_bf16_aligned_bytes = layout.dense_bf16_bytes;

    if (opts.load_experts) {
        b.fp8_expert_weights_bytes = kExpertW13LayerBytes + kExpertW2LayerBytes;
        b.fp8_expert_weights_aligned_bytes = layout.fp8_expert_bytes;
        b.fp32_expert_scales_bytes =
            (kExpertW13ScaleLayerElems + kExpertW2ScaleLayerElems) * sizeof(float);
        b.fp32_expert_scales_aligned_bytes = layout.fp32_scale_bytes;
    }
    b.scratch_arena_bytes = opts.scratch_arena_bytes;
    return b;
}

// ============================================================================
// CUDA / SM120 Implementation
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// 对接基础算子模块（hc.cu、gemm.cu、moe.cu、qsa.cu、sampler.cu）的核函数启动声明。
// 与 engine.cu 保持一致，避免 weights.hpp 与上述头文件发生符号重名，无需修改那些头文件。
struct QsaPrepareParams {
    const void* qkv = nullptr;
    const void* index_qk = nullptr;
    const int64_t* positions = nullptr;
    const int32_t* seq_ids = nullptr;
    const int32_t* cu_seqlens_q = nullptr;
    const int32_t* seq_lens = nullptr;
    const int32_t* block_table = nullptr;
    const void* rope_table = nullptr;
    const void* q_norm_w = nullptr;
    const void* k_norm_w = nullptr;
    const void* iq_norm_w = nullptr;
    const void* ik_norm_w = nullptr;

    void* q_out = nullptr;
    void* gate_out = nullptr;
    uint8_t* iq_out = nullptr;
    uint8_t* main_kv_cache = nullptr;
    uint8_t* index_k_cache = nullptr;
    void* raw_tail_k = nullptr;
    int64_t* raw_tail_pos = nullptr;

    int num_tokens = 0;
    int num_seqs = 0;
    int num_pages = 0;
    int max_pages = 0;
    int max_context = static_cast<int>(kMaxLength);
    int max_groups_per_seq = 1;
    float eps = 1e-6f;
    bool is_2d_mrope = false;
    int mrope_h = 11;
    int mrope_w = 10;
    int qkv_stride = static_cast<int>(kQsaQkvRows);
    int idx_stride = static_cast<int>(kQsaIdxRows);
    const int32_t* state_indices = nullptr;
    const uint8_t* has_initial_states = nullptr;
};

struct QsaIndexParams {
    const uint8_t* iq = nullptr;
    const uint8_t* index_k_cache = nullptr;
    const int32_t* block_table = nullptr;
    const int32_t* seq_ids = nullptr;
    const int32_t* visible_blocks = nullptr;
    float* logits_workspace = nullptr;
    int32_t* selected_blocks = nullptr;

    int num_queries = 0;
    int num_seqs = 0;
    int num_pages = 0;
    int max_pages = 0;
    int max_visible_blocks = 0;
    int logits_stride = 0;
};

struct QsaAttnParams {
    const void* q = nullptr;
    const void* gate = nullptr;
    const uint8_t* main_kv_cache = nullptr;
    const int32_t* selected_blocks = nullptr;
    const int32_t* block_table = nullptr;
    const int32_t* seq_ids = nullptr;
    const int32_t* positions = nullptr;
    void* out = nullptr;

    float* partial_acc = nullptr;
    float* partial_m = nullptr;
    float* partial_l = nullptr;

    int num_queries = 0;
    int num_seqs = 0;
    int num_pages = 0;
    int max_pages = 0;
    int split_k = 1;
    float sm_scale = 0.0625f;
};

struct MoeTile {
    int expert_id;
    int start;
    int count;
};

struct MoeWorkspaceLayout {
    int max_m = 0;
    int tile_m = 16;
    int max_assignments = 0;
    int max_tiles = 0;

    size_t router_scores_off = 0;
    size_t top_ids_off = 0;
    size_t top_weights_off = 0;
    size_t margins_off = 0;
    size_t a1_q_off = 0;
    size_t a1_scales_off = 0;
    size_t a2_q_off = 0;
    size_t a2_scales_off = 0;
    size_t expert_counts_off = 0;
    size_t expert_offsets_off = 0;
    size_t expert_cursors_off = 0;
    size_t num_tiles_off = 0;
    size_t tiles_off = 0;
    size_t sorted_tok_ids_off = 0;
    size_t sorted_weights_off = 0;
    size_t inverse_map_off = 0;
    size_t down_sorted_off = 0;
    size_t shared_up_off = 0;
    size_t shared_act_off = 0;
    size_t total_bytes = 0;
};

struct MoeLayerWeights {
    const __nv_bfloat16* router = nullptr;
    const __nv_bfloat16* shared_gate_up = nullptr;
    const __nv_bfloat16* shared_down = nullptr;
    const __nv_bfloat16* shared_gate = nullptr;
    const uint8_t* w13 = nullptr;
    const float* w13_scale_inv = nullptr;
    const uint8_t* w2 = nullptr;
    const float* w2_scale_inv = nullptr;
};

struct MoeWorkspace {
    MoeWorkspaceLayout layout{};
    __nv_bfloat16* router_scores = nullptr;
    int32_t* top_ids = nullptr;
    float* top_weights = nullptr;
    float* margins = nullptr;
    uint8_t* a1_q = nullptr;
    float* a1_scales = nullptr;
    uint8_t* a2_q = nullptr;
    float* a2_scales = nullptr;
    int32_t* expert_counts = nullptr;
    int32_t* expert_offsets = nullptr;
    int32_t* expert_cursors = nullptr;
    int32_t* num_tiles = nullptr;
    MoeTile* tiles = nullptr;
    int32_t* sorted_tok_ids = nullptr;
    float* sorted_weights = nullptr;
    int32_t* inverse_map = nullptr;
    __nv_bfloat16* down_sorted = nullptr;
    __nv_bfloat16* shared_up = nullptr;
    __nv_bfloat16* shared_act = nullptr;
};

struct MoeOutput {
    __nv_bfloat16* routed = nullptr;
    __nv_bfloat16* shared = nullptr;
    __nv_bfloat16* shared_gate = nullptr;
};

// External launchers from hc.cu, gemm.cu, sampler.cu, moe.cu, qsa.cu.
void launch_hc_combine_norm(
    const __nv_bfloat16* residual, const __nv_bfloat16* routed,
    const __nv_bfloat16* shared, const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* injection, const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out_residual, __nv_bfloat16* out_norm,
    int num_tokens, int stride_res, int stride_routed, int stride_shared,
    int stride_inj, int stride_out, int stride_norm, int hc_dim, int hc_count,
    bool weight_shared, float eps, cudaStream_t stream);

void launch_hc_combine_norm_down_fused(
    const __nv_bfloat16* residual, const __nv_bfloat16* routed,
    const __nv_bfloat16* shared, const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* injection, const __nv_bfloat16* norm_weight,
    const __nv_bfloat16* down_weight, __nv_bfloat16* out_residual,
    __nv_bfloat16* out_norm, __nv_bfloat16* out_packed,
    int num_tokens, int out_rows, int stride_res, int stride_routed,
    int stride_shared, int stride_inj, int stride_out, int stride_norm,
    int stride_packed, int hc_dim, int hc_count, bool weight_shared,
    float eps, cudaStream_t stream);

void launch_hc_silu(
    const __nv_bfloat16* x, __nv_bfloat16* y,
    int num_tokens, int stride_x, int stride_y, int dim, int hc_count,
    cudaStream_t stream);

void launch_hc_gate_mix(
    const __nv_bfloat16* x, const __nv_bfloat16* gate, __nv_bfloat16* y,
    int num_tokens, int stride_x, int stride_gate, int stride_y,
    int hc_dim, int hc_count, cudaStream_t stream);

void launch_hc_silu_up_gate_mix_fused(
    const __nv_bfloat16* hc_packed, const __nv_bfloat16* up_weight,
    const __nv_bfloat16* hc_norm, __nv_bfloat16* out,
    int num_tokens, int stride_packed, int stride_norm, int stride_out,
    int hc_dim, int hc_count, int hc_rank, cudaStream_t stream);

void gemm_bf16(
    cublasHandle_t blas, const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
    int m, int n, int k, void* fp32_workspace, size_t workspace_bytes,
    cudaStream_t stream, int num_sms);

void launch_lm_head_greedy_argmax(
    const __nv_bfloat16* x, const __nv_bfloat16* w, int32_t* out_token_id,
    void* workspace, size_t workspace_bytes, int n, int k,
    cudaStream_t stream, int num_sms);

void launch_lm_head_greedy_argmax_batched(
    const __nv_bfloat16* x, const __nv_bfloat16* w, int32_t* out_token_ids,
    void* workspace, size_t workspace_bytes, int m, int n, int k,
    cudaStream_t stream, int num_sms);

void launch_greedy_argmax_bf16(
    const __nv_bfloat16* logits, int32_t* out_token_ids,
    float* partial_vals, int32_t* partial_ids,
    int batch_size, int vocab_size, int blocks_per_row, cudaStream_t stream);

void moe_forward(
    cublasHandle_t blas, const __nv_bfloat16* x, int m,
    const MoeLayerWeights& weights, MoeWorkspace& ws, MoeOutput& out,
    cudaStream_t stream, bool record_margins,
    cudaStream_t shared_stream, cublasHandle_t shared_blas,
    cudaEvent_t fork_event, cudaEvent_t join_event);

void qsa_prepare(const QsaPrepareParams& params, cudaStream_t stream);
void qsa_index_score(const QsaIndexParams& params, cudaStream_t stream);
void qsa_topk512(const QsaIndexParams& params, cudaStream_t stream);
void qsa_sparse_attn_decode(const QsaAttnParams& params, cudaStream_t stream);
void qsa_sparse_attn_prefill(const QsaAttnParams& params, cudaStream_t stream);

namespace {

inline constexpr size_t kMtpGemvWsBytes = size_t{64} << 20;
inline constexpr int kMtpLmHeadArgmaxMaxBlocks = 752;

inline constexpr int mtp_qsa_split_k(int num_queries) noexcept {
    if (num_queries <= 0) return 1;
    if (num_queries == 1) return 94;
    if (num_queries == 2) return 47;
    if (num_queries <= 4) return 24;
    if (num_queries <= 8) return 12;
    if (num_queries <= 16) return 6;
    if (num_queries <= 32) return 3;
    return 1;
}

inline size_t mtp_align256(size_t n) noexcept {
    return (n + 255u) & ~size_t{255u};
}

// Layout-exact mirror of moe_workspace_plan (moe.hpp).
inline MoeWorkspaceLayout mtp_plan_moe_workspace(int max_m) {
    constexpr int kTileM = 16;
    constexpr int kE = static_cast<int>(kExperts);
    constexpr int kK = static_cast<int>(kActiveExperts);
    constexpr int kH = static_cast<int>(kHidden);
    constexpr int kI = static_cast<int>(kExpertIntermediate);
    constexpr int kGU = static_cast<int>(kExpertGateUpRows);
    constexpr int kHB = kH / 128;
    constexpr int kIB = kI / 128;

    MoeWorkspaceLayout l{};
    l.max_m = max_m;
    l.tile_m = kTileM;
    l.max_assignments = max_m * kK;
    const int worst_padded = (l.max_assignments + kE * (kTileM - 1)) / kTileM;
    l.max_tiles = std::min(l.max_assignments, worst_padded);

    size_t cur = 0;
    auto alloc = [&](size_t bytes) {
        const size_t off = mtp_align256(cur);
        cur = off + bytes;
        return off;
    };
    l.router_scores_off = alloc(static_cast<size_t>(max_m) * kE * 2u);
    l.top_ids_off = alloc(static_cast<size_t>(l.max_assignments) * sizeof(int32_t));
    l.top_weights_off = alloc(static_cast<size_t>(l.max_assignments) * sizeof(float));
    l.margins_off = alloc(static_cast<size_t>(max_m) * sizeof(float));
    l.a1_q_off = alloc(static_cast<size_t>(max_m) * kH);
    l.a1_scales_off = alloc(static_cast<size_t>(max_m) * kHB * sizeof(float));
    l.a2_q_off = alloc(static_cast<size_t>(l.max_assignments) * kI);
    l.a2_scales_off = alloc(static_cast<size_t>(l.max_assignments) * kIB * sizeof(float));
    l.expert_counts_off = alloc(static_cast<size_t>(kE) * sizeof(int32_t));
    l.expert_offsets_off = alloc(static_cast<size_t>(kE + 1) * sizeof(int32_t));
    l.expert_cursors_off = alloc(static_cast<size_t>(kE) * sizeof(int32_t));
    l.num_tiles_off = alloc(sizeof(int32_t));
    l.tiles_off = alloc(static_cast<size_t>(l.max_tiles) * sizeof(MoeTile));
    l.sorted_tok_ids_off = alloc(static_cast<size_t>(l.max_assignments) * sizeof(int32_t));
    l.sorted_weights_off = alloc(static_cast<size_t>(l.max_assignments) * sizeof(float));
    l.inverse_map_off = alloc(static_cast<size_t>(l.max_assignments) * sizeof(int32_t));
    l.down_sorted_off = alloc(static_cast<size_t>(l.max_assignments) * kH * 2u);
    l.shared_up_off = alloc(static_cast<size_t>(max_m) * kGU * 2u);
    l.shared_act_off = alloc(static_cast<size_t>(max_m) * kI * 2u);
    l.total_bytes = mtp_align256(cur);
    return l;
}

inline MoeWorkspace mtp_bind_moe_workspace(void* base_ptr, const MoeWorkspaceLayout& layout) {
    auto* p = static_cast<uint8_t*>(base_ptr);
    MoeWorkspace ws{};
    ws.layout = layout;
    ws.router_scores = reinterpret_cast<__nv_bfloat16*>(p + layout.router_scores_off);
    ws.top_ids = reinterpret_cast<int32_t*>(p + layout.top_ids_off);
    ws.top_weights = reinterpret_cast<float*>(p + layout.top_weights_off);
    ws.margins = reinterpret_cast<float*>(p + layout.margins_off);
    ws.a1_q = p + layout.a1_q_off;
    ws.a1_scales = reinterpret_cast<float*>(p + layout.a1_scales_off);
    ws.a2_q = p + layout.a2_q_off;
    ws.a2_scales = reinterpret_cast<float*>(p + layout.a2_scales_off);
    ws.expert_counts = reinterpret_cast<int32_t*>(p + layout.expert_counts_off);
    ws.expert_offsets = reinterpret_cast<int32_t*>(p + layout.expert_offsets_off);
    ws.expert_cursors = reinterpret_cast<int32_t*>(p + layout.expert_cursors_off);
    ws.num_tiles = reinterpret_cast<int32_t*>(p + layout.num_tiles_off);
    ws.tiles = reinterpret_cast<MoeTile*>(p + layout.tiles_off);
    ws.sorted_tok_ids = reinterpret_cast<int32_t*>(p + layout.sorted_tok_ids_off);
    ws.sorted_weights = reinterpret_cast<float*>(p + layout.sorted_weights_off);
    ws.inverse_map = reinterpret_cast<int32_t*>(p + layout.inverse_map_off);
    ws.down_sorted = reinterpret_cast<__nv_bfloat16*>(p + layout.down_sorted_off);
    ws.shared_up = reinterpret_cast<__nv_bfloat16*>(p + layout.shared_up_off);
    ws.shared_act = reinterpret_cast<__nv_bfloat16*>(p + layout.shared_act_off);
    return ws;
}

template <class T>
T* pool_ptr(std::byte* base, size_t offset) noexcept {
    return reinterpret_cast<T*>(base + offset);
}

void copy_tensor_h2d_chunked(const q4::Model& model,
                             std::string_view name,
                             size_t src_offset,
                             size_t bytes,
                             std::byte* dst_dev,
                             std::vector<std::byte>& host_buf,
                             cudaStream_t stream) {
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min(bytes - done, host_buf.size());
        std::span<std::byte> view(host_buf.data(), chunk);
        model.read(name, src_offset + done, view);
        Q4_CHECK(cudaMemcpyAsync(dst_dev + done, host_buf.data(), chunk,
                                 cudaMemcpyHostToDevice, stream));
        done += chunk;
    }
    Q4_CHECK(cudaStreamSynchronize(stream));
}

void validate_fp32_scales_host(std::span<const std::byte> bytes, std::string_view name) {
    const size_t n = bytes.size() / sizeof(float);
    const auto* vals = reinterpret_cast<const float*>(bytes.data());
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(vals[i]) || vals[i] < 0.0f) {
            throw std::runtime_error("Invalid FP32 scale_inv in MTP tensor " + std::string(name));
        }
    }
}

struct MtpCopyTask {
    std::string name;
    size_t bytes{};
    std::byte* dst_dev{};
    bool check_scales = false;
};

void run_copy_tasks_parallel(const q4::Model& model,
                             const std::vector<MtpCopyTask>& tasks,
                             size_t num_threads,
                             size_t io_chunk_bytes) {
    if (tasks.empty()) return;
    const size_t nthreads = std::max<size_t>(1, std::min(num_threads, tasks.size()));
    const size_t chunk = std::max<size_t>(4096, io_chunk_bytes);
    int dev_id = 0;
    Q4_CHECK(cudaGetDevice(&dev_id));

    std::atomic<size_t> next{0};
    std::mutex err_mu;
    std::exception_ptr first_err;

    auto worker = [&]() {
        try {
            Q4_CHECK(cudaSetDevice(dev_id));
            q4::Stream stream;
            std::vector<std::byte> buf(chunk);
            for (;;) {
                const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= tasks.size()) break;
                const auto& t = tasks[idx];
                if (t.check_scales && t.bytes <= buf.size()) {
                    std::span<std::byte> span(buf.data(), t.bytes);
                    model.read(t.name, 0, span);
                    validate_fp32_scales_host(span, t.name);
                    Q4_CHECK(cudaMemcpyAsync(t.dst_dev, buf.data(), t.bytes,
                                             cudaMemcpyHostToDevice, stream));
                    Q4_CHECK(cudaStreamSynchronize(stream));
                } else {
                    copy_tensor_h2d_chunked(model, t.name, 0, t.bytes, t.dst_dev, buf, stream);
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(err_mu);
            if (!first_err) first_err = std::current_exception();
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    for (size_t i = 0; i < nthreads; ++i) {
        threads.emplace_back(worker);
    }
    for (auto& th : threads) th.join();
    if (first_err) std::rethrow_exception(first_err);
}

// ============================================================================
// SM120 Kernels (zero spills, CUDA-Graph safe)
// ============================================================================

// 一致性一级/二级缓存全局读取（避免在可变缓冲区上使用非一致性只读纹理缓存）。
__device__ __forceinline__ int32_t mtp_ld_ca_s32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.ca.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int64_t mtp_ld_ca_s64(const int64_t* ptr) {
    int64_t v;
    asm volatile("ld.global.ca.s64 %0, [%1];\n" : "=l"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float mtp_ld_ca_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.ca.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ double mtp_ld_ca_f64(const double* ptr) {
    double v;
    asm volatile("ld.global.ca.f64 %0, [%1];\n" : "=d"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ __nv_bfloat16 mtp_ld_ca_bf16(const __nv_bfloat16* ptr) {
    uint16_t v;
    asm volatile("ld.global.ca.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return __ushort_as_bfloat16(v);
}

__device__ __forceinline__ uint4 mtp_ld_ca_uint4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

struct alignas(32) mtp_u32x8 {
    uint32_t x[8];
};

__device__ __forceinline__ float4 mtp_ld_en_f4(const float4* ptr) {
    float4 v;
    asm("ld.global.L1::evict_normal.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int4 mtp_ld_en_i4(const int4* ptr) {
    int4 v;
    asm("ld.global.L1::evict_normal.v4.s32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ mtp_u32x8 mtp_ld_en_v8(const void* ptr) {
    mtp_u32x8 v;
    asm("ld.global.L1::evict_normal.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
          "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mtp_st_wb_v8(void* ptr, const mtp_u32x8& v) {
    asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr),
                    "r"(v.x[0]), "r"(v.x[1]), "r"(v.x[2]), "r"(v.x[3]),
                    "r"(v.x[4]), "r"(v.x[5]), "r"(v.x[6]), "r"(v.x[7])
                 : "memory");
}

// 绕过一级缓存且读取后不长期驻留二级缓存的 256 位宽流式读取（不额外占统一寄存器，避免过度预取）。
__device__ __forceinline__ void mtp_ld_ef_efl2_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// 256 位宽流式读取（一级缓存读取后尽快释放、二级缓存正常保留，使 <=16 MiB 的 MTP 稠密权重留在 128 MiB 二级缓存中）。
__device__ __forceinline__ mtp_u32x8 mtp_ld_ef_l2en_v8(const void* ptr) {
    mtp_u32x8 v;
    asm volatile(
        "ld.global.L1::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
          "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float mtp_dot_v8_bf16(const mtp_u32x8& a, const mtp_u32x8& b, float acc) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.x[j]));
        const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x[j]));
        acc = fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
    }
    return acc;
}

__device__ __forceinline__ float mtp_ld_na_ef_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];\n"
                 : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float2 mtp_ld_cs_f32x2(const float* ptr) {
    float2 v;
    asm volatile("ld.global.cs.v2.f32 {%0, %1}, [%2];\n"
                 : "=f"(v.x), "=f"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 mtp_ld_cs_uint4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t mtp_lop3_nibble_to_bf16_pair(uint32_t shifted) {
    uint32_t out;
    // (shifted & 0x000F000Fu) | 0x43004300u => BF16 pair (128 + lo_nib, 128 + hi_nib),
    // exact for all 4-bit nibbles in [0..15] since BF16 ULP is 1.0 on [128, 255].
    asm("lop3.b32 %0, %1, 0x000F000F, 0x43004300, 0xEA;\n" : "=r"(out) : "r"(shifted));
    return out;
}

__device__ __forceinline__ uint32_t mtp_sub_bf162_136(uint32_t bf2) {
    const __nv_bfloat162 bias =
        __halves2bfloat162(__ushort_as_bfloat16(0x4308u), __ushort_as_bfloat16(0x4308u));
    const __nv_bfloat162 av = *reinterpret_cast<const __nv_bfloat162*>(&bf2);
    const __nv_bfloat162 rv = __hsub2(av, bias);
    return *reinterpret_cast<const uint32_t*>(&rv);
}

__device__ __forceinline__ float2 mtp_bf162_to_f32x2_fast(uint32_t bf2) {
    // Exact zero-FMA-pipe BF162 -> FP32x2 via ALU shift & mask.
    return make_float2(__uint_as_float(bf2 << 16), __uint_as_float(bf2 & 0xFFFF0000u));
}

__device__ __forceinline__ void mtp_mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

inline bool mtp_ptr_aligned32(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 31u) == 0u;
}

__device__ __forceinline__ bool mtp_better_tok(float a_val, int32_t a_id,
                                               float b_val, int32_t b_id) {
    return (a_val > b_val) || (a_val == b_val && a_id < b_id);
}

__device__ __forceinline__ void mtp_warp_reduce_argmax(float& val, int32_t& id) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, val, mask);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
        if (mtp_better_tok(ov, oi, val, id)) {
            val = ov;
            id = oi;
        }
    }
}

__device__ __forceinline__ float mtp_warp_reduce_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ double mtp_warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

// Single-launch B=1 fused embed_lookup + pre-FC GemmaRMSNorm + fc_embedding + fc_hidden.
// 网格: 512 个线程块（fc_embedding 与 fc_hidden 各 256），每块 256 线程（8 个线程束）。
// 每个线程束精确计算 1 个输出行（各 2048 行）；512 <= 188*4 = 752，单批调度即可全部执行。
// Eliminates 2 launches, 4 CUDA events, and intermediate normed_e/normed_h DRAM traffic.
// 严格 FP32 累加，保留 BF16 中间归一化舍入，64 寄存器，零栈帧，零本地显存。
template <bool kEmbedLookup>
__global__ __launch_bounds__(256, 4)
void mtp_fused_pre_fc_gemv_b1_kernel(
    const int64_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embeds_or_table,
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ emb_w,
    const __nv_bfloat16* __restrict__ hid_w,
    const __nv_bfloat16* __restrict__ fc_emb,
    const __nv_bfloat16* __restrict__ fc_hid,
    __nv_bfloat16* __restrict__ out_prev,
    __nv_bfloat16* __restrict__ out_hid,
    float eps) {
    constexpr int kHalfCtas = 256;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool is_hid = (static_cast<int>(blockIdx.x) >= kHalfCtas);
    const int cta_local = is_hid ? (static_cast<int>(blockIdx.x) - kHalfCtas)
                                 : static_cast<int>(blockIdx.x);
    const int row = cta_local * 8 + warp; // exact 1 row per warp in [0..2047]

    __shared__ float s_wsum[8];
    __shared__ mtp_u32x8 s_x[4][128];

    if (!is_hid) {
        const size_t emb_row_idx = kEmbedLookup
            ? static_cast<size_t>(mtp_ld_ca_s64(token_ids))
            : 0u;
        const mtp_u32x8* ev = reinterpret_cast<const mtp_u32x8*>(
            embeds_or_table + emb_row_idx * 2048u);
        mtp_u32x8 ex{};
        float sum = 0.0f;
        if (tid < 128) {
            ex = mtp_ld_en_v8(ev + tid);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&ex.x[j]));
                sum = fmaf(f.x, f.x, fmaf(f.y, f.y, sum));
            }
        }
        sum = mtp_warp_reduce_sum(sum);
        if (lane == 0 && warp < 4) s_wsum[warp] = sum;
        __syncthreads();
        const float rrms = rsqrtf(
            ((s_wsum[0] + s_wsum[2]) + (s_wsum[1] + s_wsum[3])) * (1.0f / 2048.0f) + eps);
        if (tid < 128) {
            const mtp_u32x8 ew = mtp_ld_en_v8(reinterpret_cast<const mtp_u32x8*>(emb_w) + tid);
            mtp_u32x8 eo;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 fx = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&ex.x[j]));
                const float2 fw = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&ew.x[j]));
                const __nv_bfloat162 o2 = __floats2bfloat162_rn(
                    (fx.x * rrms) * (fw.x + 1.0f),
                    (fx.y * rrms) * (fw.y + 1.0f));
                eo.x[j] = *reinterpret_cast<const uint32_t*>(&o2);
            }
            s_x[0][tid] = eo;
        }
        __syncthreads();

        const mtp_u32x8* wp = reinterpret_cast<const mtp_u32x8*>(
            fc_emb + static_cast<size_t>(row) * 2048u);
        const mtp_u32x8 w0 = mtp_ld_ef_l2en_v8(wp + lane);
        const mtp_u32x8 w1 = mtp_ld_ef_l2en_v8(wp + lane + 32);
        float acc = mtp_dot_v8_bf16(w0, s_x[0][lane], 0.0f);
        const mtp_u32x8 w2 = mtp_ld_ef_l2en_v8(wp + lane + 64);
        acc = mtp_dot_v8_bf16(w1, s_x[0][lane + 32], acc);
        const mtp_u32x8 w3 = mtp_ld_ef_l2en_v8(wp + lane + 96);
        acc = mtp_dot_v8_bf16(w2, s_x[0][lane + 64], acc);
        acc = mtp_dot_v8_bf16(w3, s_x[0][lane + 96], acc);
        acc = mtp_warp_reduce_sum(acc);
        if (lane == 0) {
            out_prev[row] = __float2bfloat16_rn(acc);
        }
    } else {
        const mtp_u32x8* hv = reinterpret_cast<const mtp_u32x8*>(hidden);
        const mtp_u32x8 h0 = mtp_ld_en_v8(hv + tid);
        const mtp_u32x8 h1 = mtp_ld_en_v8(hv + tid + 256);
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f0 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&h0.x[j]));
            const float2 f1 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&h1.x[j]));
            sum = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sum));
            sum = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum));
        }
        sum = mtp_warp_reduce_sum(sum);
        if (lane == 0) s_wsum[warp] = sum;
        __syncthreads();
        const float rrms = rsqrtf(
            (((s_wsum[0] + s_wsum[4]) + (s_wsum[2] + s_wsum[6])) +
             ((s_wsum[1] + s_wsum[5]) + (s_wsum[3] + s_wsum[7]))) * (1.0f / 8192.0f) + eps);
        const mtp_u32x8* hwv = reinterpret_cast<const mtp_u32x8*>(hid_w);
        const mtp_u32x8 hw0 = mtp_ld_en_v8(hwv + tid);
        const mtp_u32x8 hw1 = mtp_ld_en_v8(hwv + tid + 256);
        mtp_u32x8 ho0, ho1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 fx0 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&h0.x[j]));
            const float2 fw0 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&hw0.x[j]));
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(
                (fx0.x * rrms) * (fw0.x + 1.0f),
                (fx0.y * rrms) * (fw0.y + 1.0f));
            ho0.x[j] = *reinterpret_cast<const uint32_t*>(&o0);

            const float2 fx1 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&h1.x[j]));
            const float2 fw1 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&hw1.x[j]));
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(
                (fx1.x * rrms) * (fw1.x + 1.0f),
                (fx1.y * rrms) * (fw1.y + 1.0f));
            ho1.x[j] = *reinterpret_cast<const uint32_t*>(&o1);
        }
        s_x[tid >> 7][tid & 127] = ho0;
        s_x[(tid + 256) >> 7][(tid + 256) & 127] = ho1;
        __syncthreads();

        const mtp_u32x8* wp = reinterpret_cast<const mtp_u32x8*>(
            fc_hid + static_cast<size_t>(row) * 2048u);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const mtp_u32x8 w0 = mtp_ld_ef_l2en_v8(wp + lane);
        const mtp_u32x8 w1 = mtp_ld_ef_l2en_v8(wp + lane + 32);
        a0 = mtp_dot_v8_bf16(w0, s_x[0][lane], a0);
        a1 = mtp_dot_v8_bf16(w0, s_x[1][lane], a1);
        a2 = mtp_dot_v8_bf16(w0, s_x[2][lane], a2);
        a3 = mtp_dot_v8_bf16(w0, s_x[3][lane], a3);
        const mtp_u32x8 w2 = mtp_ld_ef_l2en_v8(wp + lane + 64);
        a0 = mtp_dot_v8_bf16(w1, s_x[0][lane + 32], a0);
        a1 = mtp_dot_v8_bf16(w1, s_x[1][lane + 32], a1);
        a2 = mtp_dot_v8_bf16(w1, s_x[2][lane + 32], a2);
        a3 = mtp_dot_v8_bf16(w1, s_x[3][lane + 32], a3);
        const mtp_u32x8 w3 = mtp_ld_ef_l2en_v8(wp + lane + 96);
        a0 = mtp_dot_v8_bf16(w2, s_x[0][lane + 64], a0);
        a1 = mtp_dot_v8_bf16(w2, s_x[1][lane + 64], a1);
        a2 = mtp_dot_v8_bf16(w2, s_x[2][lane + 64], a2);
        a3 = mtp_dot_v8_bf16(w2, s_x[3][lane + 64], a3);
        a0 = mtp_dot_v8_bf16(w3, s_x[0][lane + 96], a0);
        a1 = mtp_dot_v8_bf16(w3, s_x[1][lane + 96], a1);
        a2 = mtp_dot_v8_bf16(w3, s_x[2][lane + 96], a2);
        a3 = mtp_dot_v8_bf16(w3, s_x[3][lane + 96], a3);
        a0 = mtp_warp_reduce_sum(a0);
        a1 = mtp_warp_reduce_sum(a1);
        a2 = mtp_warp_reduce_sum(a2);
        a3 = mtp_warp_reduce_sum(a3);
        if (lane == 0) {
            out_hid[0 * 2048 + row] = __float2bfloat16_rn(a0);
            out_hid[1 * 2048 + row] = __float2bfloat16_rn(a1);
            out_hid[2 * 2048 + row] = __float2bfloat16_rn(a2);
            out_hid[3 * 2048 + row] = __float2bfloat16_rn(a3);
        }
    }
}

// Single-launch M=2..4 fused embed_lookup + pre-FC GemmaRMSNorm + fc_embedding + fc_hidden.
// Eliminates intermediate normed_e/normed_h DRAM round-trips, 2 kernel launches, and 2 CUDA events.
// - kM == 2, 3：256 个线程块（128 嵌入 + 128 隐状态），256 线程，32/48 KiB 共享内存（单批调度即可完成）。
// - kM == 4：   188 个线程块（60 嵌入 + 128 隐状态），512 线程，64 KiB 共享内存（刚好单批调度完成）。
// Strict FP32 accumulation, exact BF16 intermediate norm rounding, STACK:0, LOCAL:0.
template <bool kEmbedLookup, int kM, int kEmbCtas, int kHidCtas, int kWarps>
__global__ __launch_bounds__(kWarps * 32, 1)
void mtp_fused_pre_fc_gemm_smallm_kernel(
    const int64_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embeds_or_table,
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ emb_w,
    const __nv_bfloat16* __restrict__ hid_w,
    const __nv_bfloat16* __restrict__ fc_emb,
    const __nv_bfloat16* __restrict__ fc_hid,
    __nv_bfloat16* __restrict__ out_prev,
    __nv_bfloat16* __restrict__ out_hid,
    float eps) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool is_hid = (static_cast<int>(blockIdx.x) >= kEmbCtas);
    const int cta_local = is_hid ? (static_cast<int>(blockIdx.x) - kEmbCtas)
                                 : static_cast<int>(blockIdx.x);

    extern __shared__ mtp_u32x8 dyn_sx[]; // [4*kM][128] mtp_u32x8
    __shared__ float s_wsum[16];

    if (!is_hid) {
        const mtp_u32x8 ew = (tid < 128)
            ? mtp_ld_en_v8(reinterpret_cast<const mtp_u32x8*>(emb_w) + tid)
            : mtp_u32x8{};
        #pragma unroll
        for (int t = 0; t < kM; ++t) {
            const size_t emb_row = kEmbedLookup
                ? static_cast<size_t>(mtp_ld_ca_s64(token_ids + t))
                : static_cast<size_t>(t);
            mtp_u32x8 ex{};
            float sum = 0.0f;
            if (tid < 128) {
                ex = mtp_ld_en_v8(reinterpret_cast<const mtp_u32x8*>(
                    embeds_or_table + emb_row * 2048u) + tid);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 f = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(&ex.x[j]));
                    sum = fmaf(f.x, f.x, fmaf(f.y, f.y, sum));
                }
            }
            sum = mtp_warp_reduce_sum(sum);
            if (lane == 0 && warp < 4) s_wsum[warp] = sum;
            __syncthreads();
            const float rrms = rsqrtf(
                ((s_wsum[0] + s_wsum[2]) + (s_wsum[1] + s_wsum[3])) * (1.0f / 2048.0f) + eps);
            if (tid < 128) {
                mtp_u32x8 eo;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 fx = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(&ex.x[j]));
                    const float2 fw = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(&ew.x[j]));
                    const __nv_bfloat162 o2 = __floats2bfloat162_rn(
                        (fx.x * rrms) * (fw.x + 1.0f),
                        (fx.y * rrms) * (fw.y + 1.0f));
                    eo.x[j] = *reinterpret_cast<const uint32_t*>(&o2);
                }
                dyn_sx[t * 128 + tid] = eo;
            }
            __syncthreads();
        }

        const int wid = cta_local * kWarps + warp;
        constexpr int kTotalEmbWarps = kEmbCtas * kWarps;
        for (int row = wid; row < 2048; row += kTotalEmbWarps) {
            const mtp_u32x8* wp = reinterpret_cast<const mtp_u32x8*>(
                fc_emb + static_cast<size_t>(row) * 2048u);
            float acc[kM];
            #pragma unroll
            for (int t = 0; t < kM; ++t) acc[t] = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const mtp_u32x8 wv = mtp_ld_ef_l2en_v8(wp + lane + c * 32);
                #pragma unroll
                for (int t = 0; t < kM; ++t) {
                    acc[t] = mtp_dot_v8_bf16(wv, dyn_sx[t * 128 + lane + c * 32], acc[t]);
                }
            }
            #pragma unroll
            for (int t = 0; t < kM; ++t) {
                acc[t] = mtp_warp_reduce_sum(acc[t]);
                if (lane == 0) {
                    out_prev[static_cast<size_t>(t) * 2048u + row] = __float2bfloat16_rn(acc[t]);
                }
            }
        }
    } else {
        const mtp_u32x8* hwv = reinterpret_cast<const mtp_u32x8*>(hid_w);
        const mtp_u32x8 hw0 = mtp_ld_en_v8(hwv + tid);
        mtp_u32x8 hw1{};
        if constexpr (kWarps == 8) {
            hw1 = mtp_ld_en_v8(hwv + tid + 256);
        }
        #pragma unroll
        for (int t = 0; t < kM; ++t) {
            const mtp_u32x8* hv = reinterpret_cast<const mtp_u32x8*>(
                hidden + static_cast<size_t>(t) * 8192u);
            const mtp_u32x8 h0 = mtp_ld_en_v8(hv + tid);
            mtp_u32x8 h1{};
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f0 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&h0.x[j]));
                sum = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sum));
            }
            if constexpr (kWarps == 8) {
                h1 = mtp_ld_en_v8(hv + tid + 256);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 f1 = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(&h1.x[j]));
                    sum = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum));
                }
            }
            sum = mtp_warp_reduce_sum(sum);
            if (lane == 0) s_wsum[warp] = sum;
            __syncthreads();
            float total_sq = 0.0f;
            if constexpr (kWarps == 8) {
                total_sq = ((s_wsum[0] + s_wsum[4]) + (s_wsum[2] + s_wsum[6])) +
                           ((s_wsum[1] + s_wsum[5]) + (s_wsum[3] + s_wsum[7]));
            } else {
                const float lo = ((s_wsum[0] + s_wsum[4]) + (s_wsum[2] + s_wsum[6])) +
                                 ((s_wsum[1] + s_wsum[5]) + (s_wsum[3] + s_wsum[7]));
                const float hi = ((s_wsum[8] + s_wsum[12]) + (s_wsum[10] + s_wsum[14])) +
                                 ((s_wsum[9] + s_wsum[13]) + (s_wsum[11] + s_wsum[15]));
                total_sq = lo + hi;
            }
            const float rrms = rsqrtf(total_sq * (1.0f / 8192.0f) + eps);

            mtp_u32x8 ho0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 fx0 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&h0.x[j]));
                const float2 fw0 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&hw0.x[j]));
                const __nv_bfloat162 o0 = __floats2bfloat162_rn(
                    (fx0.x * rrms) * (fw0.x + 1.0f),
                    (fx0.y * rrms) * (fw0.y + 1.0f));
                ho0.x[j] = *reinterpret_cast<const uint32_t*>(&o0);
            }
            dyn_sx[(t * 4 + (tid >> 7)) * 128 + (tid & 127)] = ho0;
            if constexpr (kWarps == 8) {
                mtp_u32x8 ho1;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 fx1 = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(&h1.x[j]));
                    const float2 fw1 = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(&hw1.x[j]));
                    const __nv_bfloat162 o1 = __floats2bfloat162_rn(
                        (fx1.x * rrms) * (fw1.x + 1.0f),
                        (fx1.y * rrms) * (fw1.y + 1.0f));
                    ho1.x[j] = *reinterpret_cast<const uint32_t*>(&o1);
                }
                dyn_sx[(t * 4 + ((tid + 256) >> 7)) * 128 + ((tid + 256) & 127)] = ho1;
            }
            __syncthreads();
        }

        const int wid = cta_local * kWarps + warp;
        constexpr int kTotalHidWarps = kHidCtas * kWarps;
        for (int row = wid; row < 2048; row += kTotalHidWarps) {
            const mtp_u32x8* wp = reinterpret_cast<const mtp_u32x8*>(
                fc_hid + static_cast<size_t>(row) * 2048u);
            float acc[4 * kM];
            #pragma unroll
            for (int s = 0; s < 4 * kM; ++s) acc[s] = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const mtp_u32x8 wv = mtp_ld_ef_l2en_v8(wp + lane + c * 32);
                #pragma unroll
                for (int s = 0; s < 4 * kM; ++s) {
                    acc[s] = mtp_dot_v8_bf16(wv, dyn_sx[s * 128 + lane + c * 32], acc[s]);
                }
            }
            #pragma unroll
            for (int s = 0; s < 4 * kM; ++s) {
                acc[s] = mtp_warp_reduce_sum(acc[s]);
                if (lane == 0) {
                    out_hid[static_cast<size_t>(s) * 2048u + row] = __float2bfloat16_rn(acc[s]);
                }
            }
        }
    }
}

template <bool kEmbedLookup>
void launch_mtp_fused_pre_fc_smallm(
    const int64_t* token_ids,
    const __nv_bfloat16* embeds_or_table,
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* emb_w,
    const __nv_bfloat16* hid_w,
    const __nv_bfloat16* fc_emb,
    const __nv_bfloat16* fc_hid,
    __nv_bfloat16* out_prev,
    __nv_bfloat16* out_hid,
    int num_tokens,
    float eps,
    cudaStream_t stream) {
    if (num_tokens == 1) {
        mtp_fused_pre_fc_gemv_b1_kernel<kEmbedLookup><<<512, 256, 0, stream>>>(
            token_ids, embeds_or_table, hidden, emb_w, hid_w,
            fc_emb, fc_hid, out_prev, out_hid, eps);
    } else if (num_tokens == 2) {
        constexpr size_t kSmem2 = 8u * 128u * sizeof(mtp_u32x8); // 32 KiB
        mtp_fused_pre_fc_gemm_smallm_kernel<kEmbedLookup, 2, 128, 128, 8>
            <<<256, 256, kSmem2, stream>>>(
                token_ids, embeds_or_table, hidden, emb_w, hid_w,
                fc_emb, fc_hid, out_prev, out_hid, eps);
    } else if (num_tokens == 3) {
        constexpr size_t kSmem3 = 12u * 128u * sizeof(mtp_u32x8); // 48 KiB
        static std::once_flag s_attr3;
        std::call_once(s_attr3, []() {
            (void)cudaFuncSetAttribute(
                mtp_fused_pre_fc_gemm_smallm_kernel<kEmbedLookup, 3, 128, 128, 8>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem3);
        });
        mtp_fused_pre_fc_gemm_smallm_kernel<kEmbedLookup, 3, 128, 128, 8>
            <<<256, 256, kSmem3, stream>>>(
                token_ids, embeds_or_table, hidden, emb_w, hid_w,
                fc_emb, fc_hid, out_prev, out_hid, eps);
    } else if (num_tokens == 4) {
        constexpr size_t kSmem4 = 16u * 128u * sizeof(mtp_u32x8); // 64 KiB
        static std::once_flag s_attr4;
        std::call_once(s_attr4, []() {
            (void)cudaFuncSetAttribute(
                mtp_fused_pre_fc_gemm_smallm_kernel<kEmbedLookup, 4, 60, 128, 16>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem4);
        });
        // Fixed 60 + 128 = 188 logical CTAs matching template params <..., kEmbCtas=60, kHidCtas=128>
        // (internal kernel block partition, NOT a runtime SM count).
        mtp_fused_pre_fc_gemm_smallm_kernel<kEmbedLookup, 4, 60, 128, 16>
            <<<188, 512, kSmem4, stream>>>(
                token_ids, embeds_or_table, hidden, emb_w, hid_w,
                fc_emb, fc_hid, out_prev, out_hid, eps);
    }
    Q4_CHECK(cudaGetLastError());
}

// 单遍 256 位宽融合预投影归一化核函数，针对 Qwen4（hidden_size=2048, hc_dim=8192）特化，可选融合词嵌入查表。
// 输入只读一次，不使用非一致性只读纹理缓存，64 寄存器，零本地显存/栈帧。
template <bool kEmbedLookup>
__global__ __launch_bounds__(256, 4)
void mtp_fuse_hidden_embed_v8_2048_8192_kernel(
    const int64_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embeds_or_table,
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ emb_w,
    const __nv_bfloat16* __restrict__ hid_w,
    __nv_bfloat16* __restrict__ emb_out,
    __nv_bfloat16* __restrict__ hid_out,
    float eps) {
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const size_t emb_row_idx = kEmbedLookup
        ? static_cast<size_t>(mtp_ld_ca_s64(token_ids + tok))
        : static_cast<size_t>(tok);
    const mtp_u32x8* ev = reinterpret_cast<const mtp_u32x8*>(
        embeds_or_table + emb_row_idx * 2048u);
    const mtp_u32x8* hv = reinterpret_cast<const mtp_u32x8*>(
        hidden + static_cast<size_t>(tok) * 8192u);

    mtp_u32x8 ex{};
    float sum_e = 0.0f;
    if (tid < 128) {
        ex = mtp_ld_en_v8(ev + tid);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&ex.x[j]));
            sum_e = fmaf(f.x, f.x, fmaf(f.y, f.y, sum_e));
        }
    }
    const mtp_u32x8 h0 = mtp_ld_en_v8(hv + tid);
    const mtp_u32x8 h1 = mtp_ld_en_v8(hv + tid + 256);
    float sum_h = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&h0.x[j]));
        const float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&h1.x[j]));
        sum_h = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sum_h));
        sum_h = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum_h));
    }

    sum_e = mtp_warp_reduce_sum(sum_e);
    sum_h = mtp_warp_reduce_sum(sum_h);

    __shared__ float s_e[4];
    __shared__ float s_h[8];
    if (lane == 0) {
        if (warp < 4) s_e[warp] = sum_e;
        s_h[warp] = sum_h;
    }
    __syncthreads();

    const float rrms_e = rsqrtf(
        ((s_e[0] + s_e[2]) + (s_e[1] + s_e[3])) * (1.0f / 2048.0f) + eps);
    const float rrms_h = rsqrtf(
        (((s_h[0] + s_h[4]) + (s_h[2] + s_h[6])) +
         ((s_h[1] + s_h[5]) + (s_h[3] + s_h[7]))) * (1.0f / 8192.0f) + eps);

    if (tid < 128) {
        const mtp_u32x8 ew = mtp_ld_en_v8(reinterpret_cast<const mtp_u32x8*>(emb_w) + tid);
        mtp_u32x8 eo;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 fx = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&ex.x[j]));
            const float2 fw = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&ew.x[j]));
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(
                (fx.x * rrms_e) * (fw.x + 1.0f),
                (fx.y * rrms_e) * (fw.y + 1.0f));
            eo.x[j] = *reinterpret_cast<const uint32_t*>(&o2);
        }
        mtp_st_wb_v8(
            reinterpret_cast<mtp_u32x8*>(emb_out + static_cast<size_t>(tok) * 2048u) + tid,
            eo);
    }

    const mtp_u32x8* hwv = reinterpret_cast<const mtp_u32x8*>(hid_w);
    mtp_u32x8* hov = reinterpret_cast<mtp_u32x8*>(hid_out + static_cast<size_t>(tok) * 8192u);
    {
        const mtp_u32x8 hw0 = mtp_ld_en_v8(hwv + tid);
        mtp_u32x8 ho0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 fx = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&h0.x[j]));
            const float2 fw = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&hw0.x[j]));
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(
                (fx.x * rrms_h) * (fw.x + 1.0f),
                (fx.y * rrms_h) * (fw.y + 1.0f));
            ho0.x[j] = *reinterpret_cast<const uint32_t*>(&o2);
        }
        mtp_st_wb_v8(hov + tid, ho0);
    }
    {
        const mtp_u32x8 hw1 = mtp_ld_en_v8(hwv + tid + 256);
        mtp_u32x8 ho1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 fx = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&h1.x[j]));
            const float2 fw = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&hw1.x[j]));
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(
                (fx.x * rrms_h) * (fw.x + 1.0f),
                (fx.y * rrms_h) * (fw.y + 1.0f));
            ho1.x[j] = *reinterpret_cast<const uint32_t*>(&o2);
        }
        mtp_st_wb_v8(hov + tid + 256, ho1);
    }
}

// 通用回退版预投影 GemmaRMSNorm 拆分核函数（支持任意维度与对齐，不使用非一致性只读纹理缓存）。
__global__ void mtp_fuse_hidden_embed_kernel(
    const __nv_bfloat16* __restrict__ embeds,
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ emb_w,
    const __nv_bfloat16* __restrict__ hid_w,
    __nv_bfloat16* __restrict__ emb_out,
    __nv_bfloat16* __restrict__ hid_out,
    int hidden_size,
    int hc_dim,
    float eps) {
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 8;

    const __nv_bfloat16* e_row = embeds + static_cast<size_t>(tok) * hidden_size;
    const __nv_bfloat16* h_row = hidden + static_cast<size_t>(tok) * hc_dim;
    __nv_bfloat16* eo_row = emb_out + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* ho_row = hid_out + static_cast<size_t>(tok) * hc_dim;

    float sum_e = 0.0f;
    float sum_h = 0.0f;
    const bool vec_ok = ((hidden_size & 7) == 0) && ((hc_dim & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(e_row) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(h_row) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(emb_w) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(hid_w) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(eo_row) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(ho_row) & 15u) == 0u);

    if (vec_ok) {
        const int e_vec = hidden_size >> 3;
        const int h_vec = hc_dim >> 3;
        const uint4* ev = reinterpret_cast<const uint4*>(e_row);
        const uint4* hv = reinterpret_cast<const uint4*>(h_row);

        for (int i = tid; i < e_vec; i += blockDim.x) {
            const uint4 u = mtp_ld_ca_uint4(ev + i);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p[j]);
                sum_e += f.x * f.x + f.y * f.y;
            }
        }
        for (int i = tid; i < h_vec; i += blockDim.x) {
            const uint4 u = mtp_ld_ca_uint4(hv + i);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p[j]);
                sum_h += f.x * f.x + f.y * f.y;
            }
        }
    } else {
        for (int i = tid; i < hidden_size; i += blockDim.x) {
            const float f = __bfloat162float(mtp_ld_ca_bf16(e_row + i));
            sum_e += f * f;
        }
        for (int i = tid; i < hc_dim; i += blockDim.x) {
            const float f = __bfloat162float(mtp_ld_ca_bf16(h_row + i));
            sum_h += f * f;
        }
    }

    sum_e = mtp_warp_reduce_sum(sum_e);
    sum_h = mtp_warp_reduce_sum(sum_h);

    __shared__ float s_e[kWarps];
    __shared__ float s_h[kWarps];
    __shared__ float s_rrms_e;
    __shared__ float s_rrms_h;

    if (lane == 0) {
        s_e[warp] = sum_e;
        s_h[warp] = sum_h;
    }
    __syncthreads();

    if (warp == 0) {
        float we = (lane < kWarps) ? s_e[lane] : 0.0f;
        float wh = (lane < kWarps) ? s_h[lane] : 0.0f;
        we = mtp_warp_reduce_sum(we);
        wh = mtp_warp_reduce_sum(wh);
        if (lane == 0) {
            s_rrms_e = rsqrtf(we / static_cast<float>(hidden_size) + eps);
            s_rrms_h = rsqrtf(wh / static_cast<float>(hc_dim) + eps);
        }
    }
    __syncthreads();

    const float rrms_e = s_rrms_e;
    const float rrms_h = s_rrms_h;

    if (vec_ok) {
        const int e_vec = hidden_size >> 3;
        const int h_vec = hc_dim >> 3;
        const uint4* ev = reinterpret_cast<const uint4*>(e_row);
        const uint4* ewv = reinterpret_cast<const uint4*>(emb_w);
        uint4* eov = reinterpret_cast<uint4*>(eo_row);
        const uint4* hv = reinterpret_cast<const uint4*>(h_row);
        const uint4* hwv = reinterpret_cast<const uint4*>(hid_w);
        uint4* hov = reinterpret_cast<uint4*>(ho_row);

        for (int i = tid; i < e_vec; i += blockDim.x) {
            const uint4 ux = mtp_ld_ca_uint4(ev + i);
            const uint4 uw = mtp_ld_ca_uint4(ewv + i);
            uint4 uo;
            const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&ux);
            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&uw);
            __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&uo);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fx = __bfloat1622float2(px[j]);
                const float2 fw = __bfloat1622float2(pw[j]);
                const float ox = (fx.x * rrms_e) * (fw.x + 1.0f);
                const float oy = (fx.y * rrms_e) * (fw.y + 1.0f);
                po[j] = __floats2bfloat162_rn(ox, oy);
            }
            eov[i] = uo;
        }
        for (int i = tid; i < h_vec; i += blockDim.x) {
            const uint4 ux = mtp_ld_ca_uint4(hv + i);
            const uint4 uw = mtp_ld_ca_uint4(hwv + i);
            uint4 uo;
            const __nv_bfloat162* px = reinterpret_cast<const __nv_bfloat162*>(&ux);
            const __nv_bfloat162* pw = reinterpret_cast<const __nv_bfloat162*>(&uw);
            __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&uo);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fx = __bfloat1622float2(px[j]);
                const float2 fw = __bfloat1622float2(pw[j]);
                const float ox = (fx.x * rrms_h) * (fw.x + 1.0f);
                const float oy = (fx.y * rrms_h) * (fw.y + 1.0f);
                po[j] = __floats2bfloat162_rn(ox, oy);
            }
            hov[i] = uo;
        }
    } else {
        for (int i = tid; i < hidden_size; i += blockDim.x) {
            const float x = __bfloat162float(mtp_ld_ca_bf16(e_row + i));
            const float w = __bfloat162float(mtp_ld_ca_bf16(emb_w + i)) + 1.0f;
            eo_row[i] = __float2bfloat16_rn((x * rrms_e) * w);
        }
        for (int i = tid; i < hc_dim; i += blockDim.x) {
            const float x = __bfloat162float(mtp_ld_ca_bf16(h_row + i));
            const float w = __bfloat162float(mtp_ld_ca_bf16(hid_w + i)) + 1.0f;
            ho_row[i] = __float2bfloat16_rn((x * rrms_h) * w);
        }
    }
}

__global__ void mtp_embed_lookup_kernel(
    const int64_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    int hidden_size) {
    const int tok = static_cast<int>(blockIdx.x);
    const int64_t id = mtp_ld_ca_s64(token_ids + tok);
    const int vec_w = hidden_size >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(table + static_cast<size_t>(id) * hidden_size);
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * hidden_size);
    for (int i = static_cast<int>(threadIdx.x); i < vec_w; i += blockDim.x) {
        dst[i] = mtp_ld_ca_uint4(src + i);
    }
}

__global__ void mtp_gather_raw_tail_kernel(
    const __nv_bfloat16* __restrict__ state_k,
    const int64_t* __restrict__ state_pos,
    const int32_t* __restrict__ state_indices,
    __nv_bfloat16* __restrict__ dense_k,
    int64_t* __restrict__ dense_pos,
    int num_seqs,
    bool has_pos) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= num_seqs) return;
    const int slot = mtp_ld_ca_s32(state_indices + b);
    const int tid = static_cast<int>(threadIdx.x);
    // 4 * 128 BF16 = 1024 字节 = 32 个 256 位宽向量（单线程束一次突发完成）。
    if (tid < 32) {
        const mtp_u32x8* src =
            reinterpret_cast<const mtp_u32x8*>(state_k + static_cast<size_t>(slot) * 512u);
        mtp_u32x8* dst =
            reinterpret_cast<mtp_u32x8*>(dense_k + static_cast<size_t>(b) * 512u);
        mtp_st_wb_v8(dst + tid, mtp_ld_en_v8(src + tid));
    }
    if (has_pos && state_pos != nullptr && dense_pos != nullptr && tid < 12) {
        dense_pos[static_cast<size_t>(b) * 12u + tid] =
            mtp_ld_ca_s64(state_pos + static_cast<size_t>(slot) * 12u + tid);
    }
}

__global__ void mtp_scatter_raw_tail_kernel(
    const __nv_bfloat16* __restrict__ dense_k,
    const int64_t* __restrict__ dense_pos,
    const int32_t* __restrict__ state_indices,
    __nv_bfloat16* __restrict__ state_k,
    int64_t* __restrict__ state_pos,
    int num_seqs,
    bool has_pos) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= num_seqs) return;
    const int slot = mtp_ld_ca_s32(state_indices + b);
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 32) {
        const mtp_u32x8* src =
            reinterpret_cast<const mtp_u32x8*>(dense_k + static_cast<size_t>(b) * 512u);
        mtp_u32x8* dst =
            reinterpret_cast<mtp_u32x8*>(state_k + static_cast<size_t>(slot) * 512u);
        mtp_st_wb_v8(dst + tid, mtp_ld_en_v8(src + tid));
    }
    if (has_pos && state_pos != nullptr && dense_pos != nullptr && tid < 12) {
        state_pos[static_cast<size_t>(slot) * 12u + tid] =
            mtp_ld_ca_s64(dense_pos + static_cast<size_t>(b) * 12u + tid);
    }
}

// 快速 256 位宽前 K 行压实拷贝（64 线程 × 32 字节 = 2048 字节 = 512 个 int32）。
__global__ void mtp_compact_topk_v8_kernel(
    const int32_t* __restrict__ src_indices,
    const int64_t* __restrict__ src_positions,
    const int32_t* __restrict__ row_indices,
    int32_t* __restrict__ dst_indices,
    int64_t* __restrict__ dst_positions,
    int num_rows,
    int topk_vecs8) {
    const int out_row = static_cast<int>(blockIdx.x);
    if (out_row >= num_rows) return;
    const int src_row = mtp_ld_ca_s32(row_indices + out_row);
    const mtp_u32x8* sp = reinterpret_cast<const mtp_u32x8*>(src_indices) +
                          static_cast<size_t>(src_row) * topk_vecs8;
    mtp_u32x8* dp = reinterpret_cast<mtp_u32x8*>(dst_indices) +
                    static_cast<size_t>(out_row) * topk_vecs8;
    for (int i = static_cast<int>(threadIdx.x); i < topk_vecs8; i += static_cast<int>(blockDim.x)) {
        mtp_st_wb_v8(dp + i, mtp_ld_en_v8(sp + i));
    }
    if (threadIdx.x == 0 && src_positions != nullptr && dst_positions != nullptr) {
        dst_positions[out_row] = mtp_ld_ca_s64(src_positions + src_row);
    }
}

__global__ void mtp_compact_topk_kernel(
    const int32_t* __restrict__ src_indices,
    const int64_t* __restrict__ src_positions,
    const int32_t* __restrict__ row_indices,
    int32_t* __restrict__ dst_indices,
    int64_t* __restrict__ dst_positions,
    int num_rows,
    int topk_width) {
    const int out_row = static_cast<int>(blockIdx.x);
    if (out_row >= num_rows) return;
    const int src_row = mtp_ld_ca_s32(row_indices + out_row);
    const int32_t* sp = src_indices + static_cast<size_t>(src_row) * topk_width;
    int32_t* dp = dst_indices + static_cast<size_t>(out_row) * topk_width;
    for (int i = static_cast<int>(threadIdx.x); i < topk_width; i += blockDim.x) {
        dp[i] = mtp_ld_ca_s32(sp + i);
    }
    if (threadIdx.x == 0 && src_positions != nullptr && dst_positions != nullptr) {
        dst_positions[out_row] = mtp_ld_ca_s64(src_positions + src_row);
    }
}

__global__ void mtp_record_topk_positions_kernel(
    const int64_t* __restrict__ positions,
    int64_t* __restrict__ topk_positions,
    int num_queries) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < num_queries) {
        topk_positions[i] = mtp_ld_ca_s64(positions + i);
    }
}

// 用于草稿第 1..K-1 步的 64 线程 256 位宽共享前 K 列表刷新。
// 每线程仅需 1 次 256 位宽读写即可覆盖全部 512 个 int32（不使用非一致性只读纹理缓存）。
__global__ void mtp_refresh_shared_topk_v8_kernel(
    const int32_t* __restrict__ visible_blocks,
    int32_t* __restrict__ selected_blocks,
    int num_queries) {
    const int q = static_cast<int>(blockIdx.x);
    if (q >= num_queries) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..63
    const int vis = mtp_ld_ca_s32(visible_blocks + q);
    int32_t* row = selected_blocks + static_cast<size_t>(q) * kMtpQsaTopKWidth;
    mtp_u32x8* row_v8 = reinterpret_cast<mtp_u32x8*>(row);

    if (vis <= kMtpQsaTopKWidth) {
        const int clamped_vis = (vis > 0) ? vis : 0;
        const int base = tid * 8;
        mtp_u32x8 out;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = base + j;
            out.x[j] = static_cast<uint32_t>((idx < clamped_vis) ? idx : -1);
        }
        mtp_st_wb_v8(row_v8 + tid, out);
        return;
    }

    const int32_t newest = vis - 1;
    const mtp_u32x8 v = mtp_ld_en_v8(row_v8 + tid);
    bool found_here = false;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (static_cast<int32_t>(v.x[j]) == newest) found_here = true;
    }
    const bool found_warp = (__any_sync(0xffffffffu, found_here) != 0);
    __shared__ int s_warp_found[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_warp_found[warp] = found_warp ? 1 : 0;
    __syncthreads();
    if (tid == 0 && (s_warp_found[0] | s_warp_found[1]) == 0) {
        row[kMtpQsaTopKWidth - 1] = newest;
    }
}

// Generic scalar fallback for unaligned selected_blocks.
__global__ void mtp_refresh_shared_topk_kernel(
    const int32_t* __restrict__ visible_blocks,
    int32_t* __restrict__ selected_blocks,
    int num_queries) {
    const int q = static_cast<int>(blockIdx.x);
    if (q >= num_queries) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int vis = mtp_ld_ca_s32(visible_blocks + q);
    int32_t* row = selected_blocks + static_cast<size_t>(q) * kMtpQsaTopKWidth;

    if (vis <= kMtpQsaTopKWidth) {
        const int clamped_vis = (vis > 0) ? vis : 0;
        row[tid] = (tid < clamped_vis) ? tid : -1;
        return;
    }

    const int newest = vis - 1;
    const bool found_here = (mtp_ld_ca_s32(row + tid) == newest);
    const bool found_in_warp = (__any_sync(0xffffffffu, found_here) != 0);
    __shared__ int s_warp_found[kMtpQsaTopKWidth / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        s_warp_found[warp] = found_in_warp ? 1 : 0;
    }
    __syncthreads();

    if (warp == 0) {
        const int wf = (lane < (kMtpQsaTopKWidth / 32)) ? s_warp_found[lane] : 0;
        const bool any_found = (__any_sync(0xffffffffu, wf != 0) != 0);
        if (lane == 0 && !any_found) {
            row[kMtpQsaTopKWidth - 1] = newest;
        }
    }
}

// ============================================================================
// 草稿专用 4 位整数对称量化输出头与融合最大值筛选
// ============================================================================

// Quantizes BF16 [N, K] (K multiple of 128) into draft-only symmetric signed INT4
// weights (q in [-7, +7], stored offset-by-8 in [1..15], 8 nibbles/uint32_t) with
// pure FP32 per-group (G=128) scales (ZERO E8M0/UE8M0).
// 16 consecutive lanes (half-warp) process 1 group of 128 BF16 elements (1 uint4/lane).
__global__ void mtp_quantize_lm_head_int4_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint32_t* __restrict__ out_packed,
    float* __restrict__ out_scales,
    int64_t total_groups) {
    const int tid = static_cast<int>(threadIdx.x);
    const int half_warp = tid >> 4; // 0..15（每 256 线程块处理 16 组）
    const int sub_lane = tid & 15;  // 0..15 (1 uint4 = 8 BF16 per lane)
    const int64_t grid_groups = static_cast<int64_t>(gridDim.x) * 16LL;

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * 16LL + half_warp;
         g < total_groups;
         g += grid_groups) {
        const uint4* src = reinterpret_cast<const uint4*>(w_bf16 + g * 128LL) + sub_lane;
        const uint4 raw = mtp_ld_cs_uint4(src);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);

        float vals[8];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(p[i]);
            vals[2 * i] = f.x;
            vals[2 * i + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }

        // 16-lane butterfly max reduction across the half-warp.
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        }

        const float scale = (amax > 0.0f) ? __fdiv_rn(amax, 7.0f) : 0.0f;
        const float inv_scale = (amax > 0.0f) ? __fdiv_rn(7.0f, amax) : 0.0f;

        uint32_t packed = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float scaled = fminf(fmaxf(vals[i] * inv_scale, -7.0f), 7.0f);
            const int q = __float2int_rn(scaled);
            const uint32_t u = static_cast<uint32_t>(q + 8); // [1..15]
            packed |= (u & 0xFu) << (i * 4);
        }

        out_packed[g * 16LL + sub_lane] = packed;
        if (sub_lane == 0) {
            out_scales[g] = scale;
        }
    }
}

// 第一步（单并发）：每线程束处理 2 行的 256 位宽流式读取
// 4 位整数草稿输出头 + 块内求最大值（K=2048）。
// Uses BF162-shift zero-FMA-pipe dequant (LOP3 + HADD2.BF16 + SHL/AND), contiguous per-warp
// row chunks (100% sequential GDDR7 row-buffer & 128B scale cache-line hits, +/-1 pair balance),
// 严格 FP32 累加，并列取小编号，62 寄存器，每单元 4 个线程块，零本地显存/栈帧。
template <int kWarps>
__global__ __launch_bounds__(kWarps * 32, 4)
void mtp_draft_lm_head_int4_argmax_stage1_b1_2row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const float* __restrict__ w_scales,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int n) {
    constexpr int kThreads = kWarps * 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float4 s_x_lo4[8][32];
    __shared__ float4 s_x_hi4[8][32];
    __shared__ float s_warp_val[kWarps];
    __shared__ int32_t s_warp_id[kWarps];

    for (int idx = tid; idx < 256; idx += kThreads) {
        const uint4 u = mtp_ld_ca_uint4(reinterpret_cast<const uint4*>(x) + idx);
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 f01 = __bfloat1622float2(hp[0]);
        const float2 f23 = __bfloat1622float2(hp[1]);
        const float2 f45 = __bfloat1622float2(hp[2]);
        const float2 f67 = __bfloat1622float2(hp[3]);
        s_x_lo4[idx & 7][idx >> 3] = make_float4(f01.x, f01.y, f23.x, f23.y);
        s_x_hi4[idx & 7][idx >> 3] = make_float4(f45.x, f45.y, f67.x, f67.y);
    }
    __syncthreads();

    float best_val = -INFINITY;
    int32_t best_id = n;

    const int grp = lane >> 1;
    const size_t lane_word_off = static_cast<size_t>(lane) * 8u;
    const int total_pairs = n >> 1;
    const int total_warps = static_cast<int>(gridDim.x) * kWarps;
    const int wid = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int base_pairs = total_pairs / total_warps;
    const int rem_pairs = total_pairs - base_pairs * total_warps;
    const int p_start = wid * base_pairs + ((wid < rem_pairs) ? wid : rem_pairs);
    const int p_count = base_pairs + ((wid < rem_pairs) ? 1 : 0);
    const int r_start = p_start << 1;
    const int r_end = (p_start + p_count) << 1;

    for (int r0 = r_start; r0 < r_end; r0 += 2) {
        const int r1 = r0 + 1;
        uint4 w0a, w0b, w1a, w1b;
        const uint32_t* wp = w_packed + static_cast<size_t>(r0) * 256u + lane_word_off;
        mtp_ld_ef_efl2_v8(wp, w0a, w0b);
        mtp_ld_ef_efl2_v8(wp + 256u, w1a, w1b);
        const float* sp = w_scales + static_cast<size_t>(r0) * 16u + grp;
        const float sc0 = mtp_ld_na_ef_f32(sp);
        const float sc1 = mtp_ld_na_ef_f32(sp + 16u);

        const uint32_t w0[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
        const uint32_t w1[8] = {w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w};

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float4 xl = s_x_lo4[p][lane];
            const float4 xh = s_x_hi4[p][lane];
            const uint32_t u0 = w0[p];
            const uint32_t u1 = w1[p];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 fq0 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u0 >> (q * 4))));
                const float2 fq1 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u1 >> (q * 4))));
                const float xlo = (q == 0) ? xl.x : (q == 1 ? xl.y : (q == 2 ? xl.z : xl.w));
                const float xhi = (q == 0) ? xh.x : (q == 1 ? xh.y : (q == 2 ? xh.z : xh.w));
                acc0 = fmaf(fq0.x, xlo, acc0);
                acc1 = fmaf(fq1.x, xlo, acc1);
                acc0 = fmaf(fq0.y, xhi, acc0);
                acc1 = fmaf(fq1.y, xhi, acc1);
            }
        }

        float v0 = acc0 * sc0;
        float v1 = acc1 * sc1;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, mask);
            v1 += __shfl_down_sync(0xffffffffu, v1, mask);
        }
        if (lane == 0) {
            if (mtp_better_tok(v0, r0, best_val, best_id)) {
                best_val = v0;
                best_id = r0;
            }
            if (mtp_better_tok(v1, r1, best_val, best_id)) {
                best_val = v1;
                best_id = r1;
            }
        }
    }

    // Odd-n tail (only warp 0 handles row n-1 when n is odd).
    if ((n & 1) != 0 && wid == 0) {
        const int r0 = n - 1;
        uint4 w0a, w0b;
        mtp_ld_ef_efl2_v8(w_packed + static_cast<size_t>(r0) * 256u + lane_word_off, w0a, w0b);
        const float sc0 = mtp_ld_na_ef_f32(w_scales + static_cast<size_t>(r0) * 16u + grp);
        const uint32_t w0[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
        float acc0 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float4 xl = s_x_lo4[p][lane];
            const float4 xh = s_x_hi4[p][lane];
            const uint32_t u0 = w0[p];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 fq0 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u0 >> (q * 4))));
                const float xlo = (q == 0) ? xl.x : (q == 1 ? xl.y : (q == 2 ? xl.z : xl.w));
                const float xhi = (q == 0) ? xh.x : (q == 1 ? xh.y : (q == 2 ? xh.z : xh.w));
                acc0 = fmaf(fq0.x, xlo, acc0);
                acc0 = fmaf(fq0.y, xhi, acc0);
            }
        }
        float v0 = acc0 * sc0;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, mask);
        }
        if (lane == 0 && mtp_better_tok(v0, r0, best_val, best_id)) {
            best_val = v0;
            best_id = r0;
        }
    }

    if (lane == 0) {
        s_warp_val[warp_id] = best_val;
        s_warp_id[warp_id] = best_id;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < kWarps) ? s_warp_val[lane] : -INFINITY;
        int32_t id = (lane < kWarps) ? s_warp_id[lane] : n;
        mtp_warp_reduce_argmax(v, id);
        if (lane == 0) {
            partial_vals[blockIdx.x] = v;
            partial_ids[blockIdx.x] = id;
        }
    }
}

// 第一步（2..4 并发）：32 线程完全合并的 256 位宽流式读取（1024B/行）
// + 单行软件流水 BF16 共享内存乘加 + 块内求最大值。
// 严格 FP32 累加，并列取小编号，寄存器 <= 64，每单元 4 块，零栈帧/本地显存。
template <int kMaxM, int kWarps, int kMinBlocks>
__global__ __launch_bounds__(kWarps * 32, kMinBlocks)
void mtp_draft_lm_head_int4_argmax_stage1_ffma_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const float* __restrict__ w_scales,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int active_m,
    int n) {
    constexpr int kThreads = kWarps * 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint4 s_x[kMaxM][8][32];
    __shared__ float s_warp_val[kMaxM][kWarps];
    __shared__ int32_t s_warp_id[kMaxM][kWarps];

    for (int idx = tid; idx < kMaxM * 256; idx += kThreads) {
        const int b = idx >> 8;
        const int w = idx & 255;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (b < active_m) {
            u = mtp_ld_ca_uint4(
                reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * 2048u) + w);
        }
        s_x[b][w & 7][w >> 3] = u;
    }
    __syncthreads();

    float best_v[kMaxM];
    int32_t best_id[kMaxM];
    #pragma unroll
    for (int b = 0; b < kMaxM; ++b) {
        best_v[b] = -INFINITY;
        best_id[b] = n;
    }

    const int grp = lane >> 1;
    const size_t lane_word_off = static_cast<size_t>(lane) * 8u;
    const int total_warps = static_cast<int>(gridDim.x) * kWarps;
    const int wid = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int base_rows = n / total_warps;
    const int rem_rows = n - base_rows * total_warps;
    const int r_start = wid * base_rows + ((wid < rem_rows) ? wid : rem_rows);
    const int r_end = r_start + base_rows + ((wid < rem_rows) ? 1 : 0);

    if (r_start < r_end) {
        uint4 wa, wb;
        mtp_ld_ef_efl2_v8(w_packed + static_cast<size_t>(r_start) * 256u + lane_word_off, wa, wb);
        float sc = mtp_ld_na_ef_f32(w_scales + static_cast<size_t>(r_start) * 16u + grp);

        for (int r = r_start; r < r_end; ++r) {
            const uint32_t w0[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            const float csc = sc;
            if (r + 1 < r_end) {
                mtp_ld_ef_efl2_v8(
                    w_packed + static_cast<size_t>(r + 1) * 256u + lane_word_off, wa, wb);
                sc = mtp_ld_na_ef_f32(w_scales + static_cast<size_t>(r + 1) * 16u + grp);
            }

            float acc[kMaxM];
            #pragma unroll
            for (int b = 0; b < kMaxM; ++b) acc[b] = 0.0f;

            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t u = w0[p];
                const float2 fq0 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u)));
                const float2 fq1 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u >> 4)));
                const float2 fq2 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u >> 8)));
                const float2 fq3 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u >> 12)));
                #pragma unroll
                for (int b = 0; b < kMaxM; ++b) {
                    const uint4 xv = s_x[b][p][lane];
                    const float2 x01 = mtp_bf162_to_f32x2_fast(xv.x);
                    const float2 x23 = mtp_bf162_to_f32x2_fast(xv.y);
                    const float2 x45 = mtp_bf162_to_f32x2_fast(xv.z);
                    const float2 x67 = mtp_bf162_to_f32x2_fast(xv.w);
                    acc[b] = fmaf(fq0.x, x01.x, acc[b]);
                    acc[b] = fmaf(fq1.x, x01.y, acc[b]);
                    acc[b] = fmaf(fq2.x, x23.x, acc[b]);
                    acc[b] = fmaf(fq3.x, x23.y, acc[b]);
                    acc[b] = fmaf(fq0.y, x45.x, acc[b]);
                    acc[b] = fmaf(fq1.y, x45.y, acc[b]);
                    acc[b] = fmaf(fq2.y, x67.x, acc[b]);
                    acc[b] = fmaf(fq3.y, x67.y, acc[b]);
                }
            }

            #pragma unroll
            for (int b = 0; b < kMaxM; ++b) {
                float v = acc[b] * csc;
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    v += __shfl_down_sync(0xffffffffu, v, mask);
                }
                if (lane == 0 && mtp_better_tok(v, r, best_v[b], best_id[b])) {
                    best_v[b] = v;
                    best_id[b] = r;
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < kMaxM; ++b) {
            s_warp_val[b][warp_id] = best_v[b];
            s_warp_id[b][warp_id] = best_id[b];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int b = 0; b < active_m; ++b) {
            float v = (lane < kWarps) ? s_warp_val[b][lane] : -INFINITY;
            int32_t id = (lane < kWarps) ? s_warp_id[b][lane] : n;
            mtp_warp_reduce_argmax(v, id);
            if (lane == 0) {
                partial_vals[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = v;
                partial_ids[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = id;
            }
        }
    }
}

// 第一步（5..16 并发）：256 位宽流式读取（每条 128 字节二级缓存行含 2 组）
// + SHFL.BFLY 2 + SM120 Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
// 4 位整数草稿输出头 + 块内求最大值（K=2048，组宽 128 纯 FP32 缩放，严格 FP32 累加）。
// Single-pass for BOTH B=5..8 (kMaxM=8) AND B=9..16 (kMaxM=16, reuses dequantized A across both
// N-chunks for 2x weight bandwidth reduction!), STACK:0, LOCAL:0.
template <int kMaxM, int kWarps, int kMinBlocks>
__global__ __launch_bounds__(kWarps * 32, kMinBlocks)
void mtp_draft_lm_head_int4_argmax_stage1_mma_v8_2grp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const float* __restrict__ w_scales,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int active_m,
    int n) {
    constexpr int kThreads = kWarps * 32;
    constexpr int kNumNChunks = (kMaxM <= 8) ? 1 : 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    extern __shared__ uint8_t dyn_smem[];
    auto* s_x = reinterpret_cast<uint2(*)[16][8][32]>(dyn_smem);
    constexpr size_t kSxBytes = static_cast<size_t>(kNumNChunks) * 16u * 8u * 32u * sizeof(uint2);
    auto* s_warp_val = reinterpret_cast<float(*)[kWarps]>(dyn_smem + kSxBytes);
    auto* s_warp_id = reinterpret_cast<int32_t(*)[kWarps]>(
        dyn_smem + kSxBytes + static_cast<size_t>(kMaxM) * kWarps * sizeof(float));

    const int load_b = (kMaxM <= 8) ? 8 : 16;
    for (int idx = tid; idx < load_b * 256; idx += kThreads) {
        const int b = idx >> 8;
        const int word_in_row = idx & 255;
        const int grp = word_in_row >> 4;
        const int w_in_grp = word_in_row & 15;
        const int raw_t = w_in_grp >> 2;
        const int mapped_t = (raw_t == 1) ? 2 : ((raw_t == 2) ? 1 : raw_t);
        const int n_chunk = b >> 3;
        const int b_local = b & 7;
        const int lane_dst = (b_local << 2) | mapped_t;
        const int w = w_in_grp & 3;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (b < active_m) {
            u = mtp_ld_ca_uint4(
                reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * 2048u) + word_in_row);
        }
        s_x[n_chunk][grp][2 * w + 0][lane_dst] = make_uint2(
            (u.x & 0xFFFFu) | (u.z << 16),
            (u.x >> 16) | (u.z & 0xFFFF0000u));
        s_x[n_chunk][grp][2 * w + 1][lane_dst] = make_uint2(
            (u.y & 0xFFFFu) | (u.w << 16),
            (u.y >> 16) | (u.w & 0xFFFF0000u));
    }
    __syncthreads();

    float best_v0[kNumNChunks], best_v1[kNumNChunks];
    int32_t best_i0[kNumNChunks], best_i1[kNumNChunks];
    #pragma unroll
    for (int nc = 0; nc < kNumNChunks; ++nc) {
        best_v0[nc] = -INFINITY;
        best_v1[nc] = -INFINITY;
        best_i0[nc] = n;
        best_i1[nc] = n;
    }

    const int total_tiles16 = (n + 15) >> 4;
    const int total_warps = static_cast<int>(gridDim.x) * kWarps;
    const int wid = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int base_tiles = total_tiles16 / total_warps;
    const int rem_tiles = total_tiles16 - base_tiles * total_warps;
    const int t_start = wid * base_tiles + ((wid < rem_tiles) ? wid : rem_tiles);
    const int t_end = t_start + base_tiles + ((wid < rem_tiles) ? 1 : 0);

    for (int tile = t_start; tile < t_end; ++tile) {
        const int rbase = tile << 4;
        const int r_lo = rbase + g;
        const int r_hi = rbase + g + 8;
        const bool valid_lo = (r_lo < n);
        const bool valid_hi = (r_hi < n);
        const int p_lo = valid_lo ? r_lo : (n - 1);
        const int p_hi = valid_hi ? r_hi : (n - 1);

        const uint32_t* wlo_ptr = w_packed + static_cast<size_t>(p_lo) * 256u + t * 8;
        const uint32_t* whi_ptr = w_packed + static_cast<size_t>(p_hi) * 256u + t * 8;
        const float* slo_ptr = w_scales + static_cast<size_t>(p_lo) * 16u;
        const float* shi_ptr = w_scales + static_cast<size_t>(p_hi) * 16u;

        float acc0[kNumNChunks], acc1[kNumNChunks], acc2[kNumNChunks], acc3[kNumNChunks];
        #pragma unroll
        for (int nc = 0; nc < kNumNChunks; ++nc) {
            acc0[nc] = 0.0f; acc1[nc] = 0.0f; acc2[nc] = 0.0f; acc3[nc] = 0.0f;
        }

        uint4 loa_cur, lob_cur, hia_cur, hib_cur;
        mtp_ld_ef_efl2_v8(wlo_ptr, loa_cur, lob_cur);
        mtp_ld_ef_efl2_v8(whi_ptr, hia_cur, hib_cur);
        float2 scl_cur = mtp_ld_cs_f32x2(slo_ptr);
        float2 sch_cur = mtp_ld_cs_f32x2(shi_ptr);

        #pragma unroll 1
        for (int gp = 0; gp < 8; ++gp) {
            uint4 loa_nxt, lob_nxt, hia_nxt, hib_nxt;
            float2 scl_nxt = make_float2(0.0f, 0.0f);
            float2 sch_nxt = make_float2(0.0f, 0.0f);
            if (gp + 1 < 8) {
                mtp_ld_ef_efl2_v8(wlo_ptr + (gp + 1) * 32, loa_nxt, lob_nxt);
                mtp_ld_ef_efl2_v8(whi_ptr + (gp + 1) * 32, hia_nxt, hib_nxt);
                scl_nxt = mtp_ld_cs_f32x2(slo_ptr + (gp + 1) * 2);
                sch_nxt = mtp_ld_cs_f32x2(shi_ptr + (gp + 1) * 2);
            }

            const bool hi_half = (t >= 2);
            const uint32_t recv_lo0 = __shfl_xor_sync(0xffffffffu, hi_half ? loa_cur.x : lob_cur.x, 2);
            const uint32_t recv_lo1 = __shfl_xor_sync(0xffffffffu, hi_half ? loa_cur.y : lob_cur.y, 2);
            const uint32_t recv_lo2 = __shfl_xor_sync(0xffffffffu, hi_half ? loa_cur.z : lob_cur.z, 2);
            const uint32_t recv_lo3 = __shfl_xor_sync(0xffffffffu, hi_half ? loa_cur.w : lob_cur.w, 2);
            const uint32_t recv_hi0 = __shfl_xor_sync(0xffffffffu, hi_half ? hia_cur.x : hib_cur.x, 2);
            const uint32_t recv_hi1 = __shfl_xor_sync(0xffffffffu, hi_half ? hia_cur.y : hib_cur.y, 2);
            const uint32_t recv_hi2 = __shfl_xor_sync(0xffffffffu, hi_half ? hia_cur.z : hib_cur.z, 2);
            const uint32_t recv_hi3 = __shfl_xor_sync(0xffffffffu, hi_half ? hia_cur.w : hib_cur.w, 2);

            const uint32_t wl0[4] = {
                hi_half ? recv_lo0 : loa_cur.x, hi_half ? recv_lo1 : loa_cur.y,
                hi_half ? recv_lo2 : loa_cur.z, hi_half ? recv_lo3 : loa_cur.w
            };
            const uint32_t wh0[4] = {
                hi_half ? recv_hi0 : hia_cur.x, hi_half ? recv_hi1 : hia_cur.y,
                hi_half ? recv_hi2 : hia_cur.z, hi_half ? recv_hi3 : hia_cur.w
            };
            const uint32_t wl1[4] = {
                hi_half ? lob_cur.x : recv_lo0, hi_half ? lob_cur.y : recv_lo1,
                hi_half ? lob_cur.z : recv_lo2, hi_half ? lob_cur.w : recv_lo3
            };
            const uint32_t wh1[4] = {
                hi_half ? hib_cur.x : recv_hi0, hi_half ? hib_cur.y : recv_hi1,
                hi_half ? hib_cur.z : recv_hi2, hi_half ? hib_cur.w : recv_hi3
            };

            auto run_group = [&](int grp_idx, const uint32_t wl[4], const uint32_t wh[4],
                                 float scl, float sch) {
                float d0[kNumNChunks], d1[kNumNChunks], d2[kNumNChunks], d3[kNumNChunks];
                #pragma unroll
                for (int nc = 0; nc < kNumNChunks; ++nc) {
                    d0[nc] = 0.0f; d1[nc] = 0.0f; d2[nc] = 0.0f; d3[nc] = 0.0f;
                }
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t ul = wl[w];
                    const uint32_t uh = wh[w];
                    const uint32_t a0 = mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(ul));
                    const uint32_t a1 = mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(uh));
                    const uint32_t a2 = mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(ul >> 4));
                    const uint32_t a3 = mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(uh >> 4));
                    #pragma unroll
                    for (int nc = 0; nc < kNumNChunks; ++nc) {
                        const uint2 bx0 = s_x[nc][grp_idx][2 * w + 0][lane];
                        mtp_mma_m16n8k16_bf16(
                            d0[nc], d1[nc], d2[nc], d3[nc], a0, a1, a2, a3, bx0.x, bx0.y);
                    }
                    const uint32_t b0 = mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(ul >> 8));
                    const uint32_t b1 = mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(uh >> 8));
                    const uint32_t b2 = mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(ul >> 12));
                    const uint32_t b3 = mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(uh >> 12));
                    #pragma unroll
                    for (int nc = 0; nc < kNumNChunks; ++nc) {
                        const uint2 bx1 = s_x[nc][grp_idx][2 * w + 1][lane];
                        mtp_mma_m16n8k16_bf16(
                            d0[nc], d1[nc], d2[nc], d3[nc], b0, b1, b2, b3, bx1.x, bx1.y);
                    }
                }
                #pragma unroll
                for (int nc = 0; nc < kNumNChunks; ++nc) {
                    acc0[nc] = fmaf(d0[nc], scl, acc0[nc]);
                    acc1[nc] = fmaf(d1[nc], scl, acc1[nc]);
                    acc2[nc] = fmaf(d2[nc], sch, acc2[nc]);
                    acc3[nc] = fmaf(d3[nc], sch, acc3[nc]);
                }
            };

            run_group(2 * gp + 0, wl0, wh0, scl_cur.x, sch_cur.x);
            run_group(2 * gp + 1, wl1, wh1, scl_cur.y, sch_cur.y);

            loa_cur = loa_nxt; lob_cur = lob_nxt;
            hia_cur = hia_nxt; hib_cur = hib_nxt;
            scl_cur = scl_nxt; sch_cur = sch_nxt;
        }

        #pragma unroll
        for (int nc = 0; nc < kNumNChunks; ++nc) {
            if (valid_lo) {
                if (mtp_better_tok(acc0[nc], r_lo, best_v0[nc], best_i0[nc])) {
                    best_v0[nc] = acc0[nc]; best_i0[nc] = r_lo;
                }
                if (mtp_better_tok(acc1[nc], r_lo, best_v1[nc], best_i1[nc])) {
                    best_v1[nc] = acc1[nc]; best_i1[nc] = r_lo;
                }
            }
            if (valid_hi) {
                if (mtp_better_tok(acc2[nc], r_hi, best_v0[nc], best_i0[nc])) {
                    best_v0[nc] = acc2[nc]; best_i0[nc] = r_hi;
                }
                if (mtp_better_tok(acc3[nc], r_hi, best_v1[nc], best_i1[nc])) {
                    best_v1[nc] = acc3[nc]; best_i1[nc] = r_hi;
                }
            }
        }
    }

    #pragma unroll
    for (int nc = 0; nc < kNumNChunks; ++nc) {
        #pragma unroll
        for (int mask = 16; mask >= 4; mask >>= 1) {
            const float ov0 = __shfl_xor_sync(0xffffffffu, best_v0[nc], mask);
            const int32_t oi0 = __shfl_xor_sync(0xffffffffu, best_i0[nc], mask);
            if (mtp_better_tok(ov0, oi0, best_v0[nc], best_i0[nc])) {
                best_v0[nc] = ov0; best_i0[nc] = oi0;
            }
            const float ov1 = __shfl_xor_sync(0xffffffffu, best_v1[nc], mask);
            const int32_t oi1 = __shfl_xor_sync(0xffffffffu, best_i1[nc], mask);
            if (mtp_better_tok(ov1, oi1, best_v1[nc], best_i1[nc])) {
                best_v1[nc] = ov1; best_i1[nc] = oi1;
            }
        }
        if (g == 0) {
            const int b0 = nc * 8 + 2 * t;
            const int b1 = b0 + 1;
            if (b0 < kMaxM) {
                s_warp_val[b0][warp_id] = best_v0[nc];
                s_warp_id[b0][warp_id] = best_i0[nc];
            }
            if (b1 < kMaxM) {
                s_warp_val[b1][warp_id] = best_v1[nc];
                s_warp_id[b1][warp_id] = best_i1[nc];
            }
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int b = 0; b < active_m; ++b) {
            float v = (lane < kWarps) ? s_warp_val[b][lane] : -INFINITY;
            int32_t id = (lane < kWarps) ? s_warp_id[b][lane] : n;
            mtp_warp_reduce_argmax(v, id);
            if (lane == 0) {
                partial_vals[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = v;
                partial_ids[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = id;
            }
        }
    }
}

// 第二步：把各线程块的局部（数值, 编号）最大值归约成最终词元编号（每行 1 块）。
// 16 字节对齐时使用 128 线程 + 128 位宽 float4/int4 读取（无共享内存强同步、零线程栈帧、40 寄存器）。
__global__ void mtp_draft_lm_head_int4_argmax_stage2_kernel(
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_ids,
    int32_t* __restrict__ out_token_ids,
    int num_blocks,
    int n) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 4;

    const float* pvals = partial_vals + static_cast<size_t>(b) * num_blocks;
    const int32_t* pids = partial_ids + static_cast<size_t>(b) * num_blocks;

    float best_v = -INFINITY;
    int32_t best_id = n;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(pvals) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(pids) & 15u) == 0u);
    if (aligned16) {
        const int nb4 = num_blocks >> 2;
        for (int i = tid; i < nb4; i += 128) {
            const float4 v4 = mtp_ld_en_f4(reinterpret_cast<const float4*>(pvals) + i);
            const int4 i4 = mtp_ld_en_i4(reinterpret_cast<const int4*>(pids) + i);
            if (mtp_better_tok(v4.x, i4.x, best_v, best_id)) { best_v = v4.x; best_id = i4.x; }
            if (mtp_better_tok(v4.y, i4.y, best_v, best_id)) { best_v = v4.y; best_id = i4.y; }
            if (mtp_better_tok(v4.z, i4.z, best_v, best_id)) { best_v = v4.z; best_id = i4.z; }
            if (mtp_better_tok(v4.w, i4.w, best_v, best_id)) { best_v = v4.w; best_id = i4.w; }
        }
        for (int i = (nb4 << 2) + tid; i < num_blocks; i += 128) {
            const float v = mtp_ld_ca_f32(pvals + i);
            const int32_t id = mtp_ld_ca_s32(pids + i);
            if (mtp_better_tok(v, id, best_v, best_id)) { best_v = v; best_id = id; }
        }
    } else {
        for (int i = tid; i < num_blocks; i += 128) {
            const float v = mtp_ld_ca_f32(pvals + i);
            const int32_t id = mtp_ld_ca_s32(pids + i);
            if (mtp_better_tok(v, id, best_v, best_id)) { best_v = v; best_id = id; }
        }
    }
    mtp_warp_reduce_argmax(best_v, best_id);

    __shared__ float s_v[kWarps];
    __shared__ int32_t s_id[kWarps];
    if (lane == 0) {
        s_v[warp] = best_v;
        s_id[warp] = best_id;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < kWarps) ? s_v[lane] : -INFINITY;
        int32_t id = (lane < kWarps) ? s_id[lane] : n;
        #pragma unroll
        for (int mask = 2; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, mask);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
            if (mtp_better_tok(ov, oi, v, id)) { v = ov; id = oi; }
        }
        if (lane == 0) {
            out_token_ids[b] = id;
        }
    }
}

// ============================================================================
// Draft-Only W4A16 Symmetric INT4 lm_head Single-Pass Top-2 (B=1..4, K=2048)
// ============================================================================

__device__ __forceinline__ float2 mtp_ld_ca_f2(const float2* ptr) {
    float2 v;
    asm volatile("ld.global.ca.v2.f32 {%0, %1}, [%2];\n"
                 : "=f"(v.x), "=f"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int2 mtp_ld_ca_i2(const int2* ptr) {
    int2 v;
    asm volatile("ld.global.ca.v2.s32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mtp_top2_insert(
    float v, int32_t id,
    float& v0, int32_t& i0,
    float& v1, int32_t& i1) {
    if (mtp_better_tok(v, id, v0, i0)) {
        v1 = v0;
        i1 = i0;
        v0 = v;
        i0 = id;
    } else if (id != i0 && mtp_better_tok(v, id, v1, i1)) {
        v1 = v;
        i1 = id;
    }
}

__device__ __forceinline__ void mtp_top2_merge(
    float ov0, int32_t oi0, float ov1, int32_t oi1,
    float& v0, int32_t& i0, float& v1, int32_t& i1, int n) {
    if (oi0 < n) mtp_top2_insert(ov0, oi0, v0, i0, v1, i1);
    if (oi1 < n) mtp_top2_insert(ov1, oi1, v0, i0, v1, i1);
}

__device__ __forceinline__ void mtp_warp_reduce_top2(
    float& v0, int32_t& i0, float& v1, int32_t& i1, int n, int start_mask = 16) {
    for (int mask = start_mask; mask > 0; mask >>= 1) {
        const float ov0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const int32_t oi0 = __shfl_xor_sync(0xffffffffu, i0, mask);
        const float ov1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, mask);
        mtp_top2_merge(ov0, oi0, ov1, oi1, v0, i0, v1, i1, n);
    }
}

// 第一步（单并发）：单遍每线程束 2 行的 256 位宽流式读取 4 位整数草稿输出头，
// 返回每块前 2 名（无需额外再读一次权重）。
// 并列取小编号，严格 FP32 累加，每单元 4 块，零栈帧/本地显存。
template <int kWarps>
__global__ __launch_bounds__(kWarps * 32, 4)
void mtp_draft_lm_head_int4_top2_stage1_b1_2row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const float* __restrict__ w_scales,
    float2* __restrict__ partial_vals,
    int2* __restrict__ partial_ids,
    int n) {
    constexpr int kThreads = kWarps * 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float4 s_x_lo4[8][32];
    __shared__ float4 s_x_hi4[8][32];
    __shared__ float s_wv0[kWarps];
    __shared__ float s_wv1[kWarps];
    __shared__ int32_t s_wi0[kWarps];
    __shared__ int32_t s_wi1[kWarps];

    for (int idx = tid; idx < 256; idx += kThreads) {
        const uint4 u = mtp_ld_ca_uint4(reinterpret_cast<const uint4*>(x) + idx);
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 f01 = __bfloat1622float2(hp[0]);
        const float2 f23 = __bfloat1622float2(hp[1]);
        const float2 f45 = __bfloat1622float2(hp[2]);
        const float2 f67 = __bfloat1622float2(hp[3]);
        s_x_lo4[idx & 7][idx >> 3] = make_float4(f01.x, f01.y, f23.x, f23.y);
        s_x_hi4[idx & 7][idx >> 3] = make_float4(f45.x, f45.y, f67.x, f67.y);
    }
    __syncthreads();

    float best_v0 = -INFINITY;
    float best_v1 = -INFINITY;
    int32_t best_i0 = n;
    int32_t best_i1 = n;

    const int grp = lane >> 1;
    const size_t lane_word_off = static_cast<size_t>(lane) * 8u;
    const int total_pairs = n >> 1;
    const int total_warps = static_cast<int>(gridDim.x) * kWarps;
    const int wid = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int base_pairs = total_pairs / total_warps;
    const int rem_pairs = total_pairs - base_pairs * total_warps;
    const int p_start = wid * base_pairs + ((wid < rem_pairs) ? wid : rem_pairs);
    const int p_count = base_pairs + ((wid < rem_pairs) ? 1 : 0);
    const int r_start = p_start << 1;
    const int r_end = (p_start + p_count) << 1;

    for (int r0 = r_start; r0 < r_end; r0 += 2) {
        const int r1 = r0 + 1;
        uint4 w0a, w0b, w1a, w1b;
        const uint32_t* wp = w_packed + static_cast<size_t>(r0) * 256u + lane_word_off;
        mtp_ld_ef_efl2_v8(wp, w0a, w0b);
        mtp_ld_ef_efl2_v8(wp + 256u, w1a, w1b);
        const float* sp = w_scales + static_cast<size_t>(r0) * 16u + grp;
        const float sc0 = mtp_ld_na_ef_f32(sp);
        const float sc1 = mtp_ld_na_ef_f32(sp + 16u);

        const uint32_t w0[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
        const uint32_t w1[8] = {w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w};

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float4 xl = s_x_lo4[p][lane];
            const float4 xh = s_x_hi4[p][lane];
            const uint32_t u0 = w0[p];
            const uint32_t u1 = w1[p];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 fq0 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u0 >> (q * 4))));
                const float2 fq1 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u1 >> (q * 4))));
                const float xlo = (q == 0) ? xl.x : (q == 1 ? xl.y : (q == 2 ? xl.z : xl.w));
                const float xhi = (q == 0) ? xh.x : (q == 1 ? xh.y : (q == 2 ? xh.z : xh.w));
                acc0 = fmaf(fq0.x, xlo, acc0);
                acc1 = fmaf(fq1.x, xlo, acc1);
                acc0 = fmaf(fq0.y, xhi, acc0);
                acc1 = fmaf(fq1.y, xhi, acc1);
            }
        }

        float v0 = acc0 * sc0;
        float v1 = acc1 * sc1;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, mask);
            v1 += __shfl_down_sync(0xffffffffu, v1, mask);
        }
        if (lane == 0) {
            mtp_top2_insert(v0, r0, best_v0, best_i0, best_v1, best_i1);
            mtp_top2_insert(v1, r1, best_v0, best_i0, best_v1, best_i1);
        }
    }

    // Odd-n tail (only warp 0 handles row n-1 when n is odd).
    if ((n & 1) != 0 && wid == 0) {
        const int r0 = n - 1;
        uint4 w0a, w0b;
        mtp_ld_ef_efl2_v8(w_packed + static_cast<size_t>(r0) * 256u + lane_word_off, w0a, w0b);
        const float sc0 = mtp_ld_na_ef_f32(w_scales + static_cast<size_t>(r0) * 16u + grp);
        const uint32_t w0[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
        float acc0 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float4 xl = s_x_lo4[p][lane];
            const float4 xh = s_x_hi4[p][lane];
            const uint32_t u0 = w0[p];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 fq0 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u0 >> (q * 4))));
                const float xlo = (q == 0) ? xl.x : (q == 1 ? xl.y : (q == 2 ? xl.z : xl.w));
                const float xhi = (q == 0) ? xh.x : (q == 1 ? xh.y : (q == 2 ? xh.z : xh.w));
                acc0 = fmaf(fq0.x, xlo, acc0);
                acc0 = fmaf(fq0.y, xhi, acc0);
            }
        }
        float v0 = acc0 * sc0;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, mask);
        }
        if (lane == 0) {
            mtp_top2_insert(v0, r0, best_v0, best_i0, best_v1, best_i1);
        }
    }

    if (lane == 0) {
        s_wv0[warp_id] = best_v0;
        s_wi0[warp_id] = best_i0;
        s_wv1[warp_id] = best_v1;
        s_wi1[warp_id] = best_i1;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v0 = (lane < kWarps) ? s_wv0[lane] : -INFINITY;
        int32_t i0 = (lane < kWarps) ? s_wi0[lane] : n;
        float v1 = (lane < kWarps) ? s_wv1[lane] : -INFINITY;
        int32_t i1 = (lane < kWarps) ? s_wi1[lane] : n;
        mtp_warp_reduce_top2(v0, i0, v1, i1, n, kWarps >> 1);
        if (lane == 0) {
            partial_vals[blockIdx.x] = make_float2(v0, v1);
            partial_ids[blockIdx.x] = make_int2(i0, i1);
        }
    }
}

// 第一步（2..4 并发）：合并 256 位宽流式读取 + 单行软件流水 BF16 乘加，
// 零额外权重读取返回每块前 2 名。
// 各线程束的前 2 名累加器放在共享内存中（仅第 0 号线程更新），不增加寄存器占用。
template <int kMaxM, int kWarps, int kMinBlocks>
__global__ __launch_bounds__(kWarps * 32, kMinBlocks)
void mtp_draft_lm_head_int4_top2_stage1_ffma_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const float* __restrict__ w_scales,
    float2* __restrict__ partial_vals,
    int2* __restrict__ partial_ids,
    int active_m,
    int n) {
    constexpr int kThreads = kWarps * 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint4 s_x[kMaxM][8][32];
    __shared__ float s_wv0[kMaxM][kWarps];
    __shared__ float s_wv1[kMaxM][kWarps];
    __shared__ int32_t s_wi0[kMaxM][kWarps];
    __shared__ int32_t s_wi1[kMaxM][kWarps];

    for (int idx = tid; idx < kMaxM * 256; idx += kThreads) {
        const int b = idx >> 8;
        const int w = idx & 255;
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (b < active_m) {
            u = mtp_ld_ca_uint4(
                reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * 2048u) + w);
        }
        s_x[b][w & 7][w >> 3] = u;
    }
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < kMaxM; ++b) {
            s_wi1[b][warp_id] = n;
        }
    }
    __syncthreads();

    float best_v0[kMaxM];
    float best_v1[kMaxM];
    int32_t best_i0[kMaxM];
    #pragma unroll
    for (int b = 0; b < kMaxM; ++b) {
        best_v0[b] = -INFINITY;
        best_v1[b] = -INFINITY;
        best_i0[b] = n;
    }

    const int grp = lane >> 1;
    const size_t lane_word_off = static_cast<size_t>(lane) * 8u;
    const int total_warps = static_cast<int>(gridDim.x) * kWarps;
    const int wid = static_cast<int>(blockIdx.x) * kWarps + warp_id;
    const int base_rows = n / total_warps;
    const int rem_rows = n - base_rows * total_warps;
    const int r_start = wid * base_rows + ((wid < rem_rows) ? wid : rem_rows);
    const int r_end = r_start + base_rows + ((wid < rem_rows) ? 1 : 0);

    if (r_start < r_end) {
        uint4 wa, wb;
        mtp_ld_ef_efl2_v8(w_packed + static_cast<size_t>(r_start) * 256u + lane_word_off, wa, wb);
        float sc = mtp_ld_na_ef_f32(w_scales + static_cast<size_t>(r_start) * 16u + grp);

        for (int r = r_start; r < r_end; ++r) {
            const uint32_t w0[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            const float csc = sc;
            if (r + 1 < r_end) {
                mtp_ld_ef_efl2_v8(
                    w_packed + static_cast<size_t>(r + 1) * 256u + lane_word_off, wa, wb);
                sc = mtp_ld_na_ef_f32(w_scales + static_cast<size_t>(r + 1) * 16u + grp);
            }

            float acc[kMaxM];
            #pragma unroll
            for (int b = 0; b < kMaxM; ++b) acc[b] = 0.0f;

            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t u = w0[p];
                const float2 fq0 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u)));
                const float2 fq1 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u >> 4)));
                const float2 fq2 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u >> 8)));
                const float2 fq3 = mtp_bf162_to_f32x2_fast(
                    mtp_sub_bf162_136(mtp_lop3_nibble_to_bf16_pair(u >> 12)));
                #pragma unroll
                for (int b = 0; b < kMaxM; ++b) {
                    const uint4 xv = s_x[b][p][lane];
                    const float2 x01 = mtp_bf162_to_f32x2_fast(xv.x);
                    const float2 x23 = mtp_bf162_to_f32x2_fast(xv.y);
                    const float2 x45 = mtp_bf162_to_f32x2_fast(xv.z);
                    const float2 x67 = mtp_bf162_to_f32x2_fast(xv.w);
                    acc[b] = fmaf(fq0.x, x01.x, acc[b]);
                    acc[b] = fmaf(fq1.x, x01.y, acc[b]);
                    acc[b] = fmaf(fq2.x, x23.x, acc[b]);
                    acc[b] = fmaf(fq3.x, x23.y, acc[b]);
                    acc[b] = fmaf(fq0.y, x45.x, acc[b]);
                    acc[b] = fmaf(fq1.y, x45.y, acc[b]);
                    acc[b] = fmaf(fq2.y, x67.x, acc[b]);
                    acc[b] = fmaf(fq3.y, x67.y, acc[b]);
                }
            }

            #pragma unroll
            for (int b = 0; b < kMaxM; ++b) {
                float v = acc[b] * csc;
                #pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    v += __shfl_down_sync(0xffffffffu, v, mask);
                }
                if (lane == 0 && v >= best_v1[b]) {
                    if (mtp_better_tok(v, r, best_v0[b], best_i0[b])) {
                        best_v1[b] = best_v0[b];
                        s_wi1[b][warp_id] = best_i0[b];
                        best_v0[b] = v;
                        best_i0[b] = r;
                    } else if (r != best_i0[b] && mtp_better_tok(v, r, best_v1[b], s_wi1[b][warp_id])) {
                        best_v1[b] = v;
                        s_wi1[b][warp_id] = r;
                    }
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < kMaxM; ++b) {
            s_wv0[b][warp_id] = best_v0[b];
            s_wi0[b][warp_id] = best_i0[b];
            s_wv1[b][warp_id] = best_v1[b];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int b = 0; b < active_m; ++b) {
            float v0 = (lane < kWarps) ? s_wv0[b][lane] : -INFINITY;
            int32_t i0 = (lane < kWarps) ? s_wi0[b][lane] : n;
            float v1 = (lane < kWarps) ? s_wv1[b][lane] : -INFINITY;
            int32_t i1 = (lane < kWarps) ? s_wi1[b][lane] : n;
            mtp_warp_reduce_top2(v0, i0, v1, i1, n, kWarps >> 1);
            if (lane == 0) {
                partial_vals[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = make_float2(v0, v1);
                partial_ids[static_cast<size_t>(b) * gridDim.x + blockIdx.x] = make_int2(i0, i1);
            }
        }
    }
}

// 第二步：把各线程块的局部前 2 名归约成每行最终结果。
// Coherent ld.global.ca loads (CUDA-Graph safe), exact lower-ID tie-breaking, STACK:0 LOCAL:0.
__global__ void mtp_draft_lm_head_int4_top2_stage2_kernel(
    const float2* __restrict__ partial_vals,
    const int2* __restrict__ partial_ids,
    int32_t* __restrict__ out_token_ids,
    float* __restrict__ out_logits,
    int num_blocks,
    int n) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 4;

    const float2* pvals = partial_vals + static_cast<size_t>(b) * num_blocks;
    const int2* pids = partial_ids + static_cast<size_t>(b) * num_blocks;

    float v0 = -INFINITY;
    float v1 = -INFINITY;
    int32_t i0 = n;
    int32_t i1 = n;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(pvals) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(pids) & 15u) == 0u);
    if (aligned16) {
        const int nb2 = num_blocks >> 1;
        for (int i = tid; i < nb2; i += 128) {
            const float4 v4 = mtp_ld_en_f4(reinterpret_cast<const float4*>(pvals) + i);
            const int4 i4 = mtp_ld_en_i4(reinterpret_cast<const int4*>(pids) + i);
            mtp_top2_merge(v4.x, i4.x, v4.y, i4.y, v0, i0, v1, i1, n);
            mtp_top2_merge(v4.z, i4.z, v4.w, i4.w, v0, i0, v1, i1, n);
        }
        if ((num_blocks & 1) != 0 && tid == 0) {
            const float2 pv = mtp_ld_ca_f2(pvals + num_blocks - 1);
            const int2 pi = mtp_ld_ca_i2(pids + num_blocks - 1);
            mtp_top2_merge(pv.x, pi.x, pv.y, pi.y, v0, i0, v1, i1, n);
        }
    } else {
        for (int i = tid; i < num_blocks; i += 128) {
            const float2 pv = mtp_ld_ca_f2(pvals + i);
            const int2 pi = mtp_ld_ca_i2(pids + i);
            mtp_top2_merge(pv.x, pi.x, pv.y, pi.y, v0, i0, v1, i1, n);
        }
    }
    mtp_warp_reduce_top2(v0, i0, v1, i1, n, 16);

    __shared__ float s_v0[kWarps];
    __shared__ float s_v1[kWarps];
    __shared__ int32_t s_i0[kWarps];
    __shared__ int32_t s_i1[kWarps];
    if (lane == 0) {
        s_v0[warp] = v0;
        s_v1[warp] = v1;
        s_i0[warp] = i0;
        s_i1[warp] = i1;
    }
    __syncthreads();

    if (warp == 0) {
        float rv0 = (lane < kWarps) ? s_v0[lane] : -INFINITY;
        float rv1 = (lane < kWarps) ? s_v1[lane] : -INFINITY;
        int32_t ri0 = (lane < kWarps) ? s_i0[lane] : n;
        int32_t ri1 = (lane < kWarps) ? s_i1[lane] : n;
        mtp_warp_reduce_top2(rv0, ri0, rv1, ri1, n, 2);
        if (lane == 0) {
            out_token_ids[b * 2 + 0] = (ri0 < n) ? ri0 : 0;
            out_token_ids[b * 2 + 1] = (ri1 < n) ? ri1 : -1;
            if (out_logits != nullptr) {
                out_logits[b * 2 + 0] = (ri0 < n) ? rv0 : -INFINITY;
                out_logits[b * 2 + 1] = (ri1 < n) ? rv1 : -INFINITY;
            }
        }
    }
}

// ============================================================================
// Exact Lossless 2-Branch Tree Speculative Verification Kernels (Greedy & Stochastic)
// ============================================================================

// 极轻量的单线程束双分支贪心树校验核函数（每路批次 1 个线程，
// 不用共享内存、不用同步、一致性读取，与非投机贪心结果逐位一致）。
__global__ void mtp_verify_tree_2branch_greedy_kernel(
    const int32_t* __restrict__ draft_tokens_a,
    const int32_t* __restrict__ draft_tokens_b,
    const int32_t* __restrict__ target_tokens_a,
    const int32_t* __restrict__ target_tokens_b,
    MtpTree2BranchVerifyDeviceOutput* __restrict__ out_results,
    int batch_size,
    int draft_len,
    int target_stride) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batch_size) return;

    const int steps = draft_len + 1;
    auto load_target = [&](const int32_t* tbl, int step) -> int32_t {
        if (target_stride > 0) {
            return mtp_ld_ca_s32(tbl + static_cast<size_t>(step) * target_stride + b);
        }
        return mtp_ld_ca_s32(tbl + static_cast<size_t>(b) * steps + step);
    };

    const int32_t* da = draft_tokens_a + static_cast<size_t>(b) * draft_len;
    const int32_t* db = draft_tokens_b + static_cast<size_t>(b) * draft_len;
    const int32_t y0 = load_target(target_tokens_a, 0);

    int32_t win = 0;
    int32_t acc = 0;
    int32_t emitted = y0;

    if (draft_len > 0) {
        const int32_t a0 = mtp_ld_ca_s32(da);
        const int32_t b0 = mtp_ld_ca_s32(db);
        if (y0 == a0) {
            win = 0;
            acc = 1;
            while (acc < draft_len &&
                   mtp_ld_ca_s32(da + acc) == load_target(target_tokens_a, acc)) {
                ++acc;
            }
            emitted = load_target(target_tokens_a, acc);
        } else if (y0 == b0) {
            win = 1;
            acc = 1;
            while (acc < draft_len &&
                   mtp_ld_ca_s32(db + acc) == load_target(target_tokens_b, acc)) {
                ++acc;
            }
            emitted = load_target(target_tokens_b, acc);
        } else {
            win = 0;
            acc = 0;
            emitted = y0;
        }
    }

    MtpTree2BranchVerifyDeviceOutput res{};
    res.winning_branch = win;
    res.drafted = draft_len;
    res.accepted_len = acc;
    res.rejected = draft_len - acc;
    res.needs_rollback = (acc < draft_len) ? 1 : 0;
    res.bonus_or_corrected_token = emitted;
    const int32_t* win_d = (win == 0) ? da : db;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kMtpMaxDraftSteps + 1u); ++i) {
        if (i < acc) {
            res.emitted_tokens[i] = mtp_ld_ca_s32(win_d + i);
        } else if (i == acc) {
            res.emitted_tokens[i] = emitted;
        } else {
            res.emitted_tokens[i] = 0;
        }
    }
    out_results[b] = res;
}

__device__ __forceinline__ double mtp_sanitize_u01(double u) {
    if (isnan(u) || u <= 0.0) return 0.0;
    if (u >= 1.0) return nextafter(1.0, 0.0);
    return u;
}

__device__ __forceinline__ bool mtp_is_active_logit(float v) {
    return !isnan(v) && !(isinf(v) && v < 0.0f);
}

__device__ __forceinline__ double mtp_warp_inclusive_scan_64_f64(
    double a, double b, int lane, double& inc_a, double& inc_b) {
    const double pair = a + b;
    double p_inc = pair;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double up = __shfl_up_sync(0xFFFFFFFFu, p_inc, off);
        if (lane >= off) p_inc += up;
    }
    const double prior = p_inc - pair;
    inc_a = prior + a;
    inc_b = p_inc;
    return __shfl_sync(0xFFFFFFFFu, p_inc, 31);
}

__device__ __forceinline__ int mtp_warp_first_match_64(bool cond_a, bool cond_b) {
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, cond_a || cond_b);
    if (mask == 0u) return 64;
    const int first_lane = __ffs(mask) - 1;
    const uint32_t mask_a = __ballot_sync(0xFFFFFFFFu, cond_a);
    const bool first_is_a = ((mask_a >> first_lane) & 1u) != 0u;
    return (first_lane << 1) + (first_is_a ? 0 : 1);
}

__device__ __forceinline__ int mtp_warp_last_match_64(bool cond_a, bool cond_b) {
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, cond_a || cond_b);
    if (mask == 0u) return -1;
    const int last_lane = 31 - __clz(mask);
    const uint32_t mask_b = __ballot_sync(0xFFFFFFFFu, cond_b);
    const bool last_is_b = ((mask_b >> last_lane) & 1u) != 0u;
    return (last_lane << 1) + (last_is_b ? 1 : 0);
}

__device__ __forceinline__ void mtp_warp_bitonic_sort_64_desc(
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    double* __restrict__ s_qa,
    double* __restrict__ s_qb,
    bool perm_qa,
    bool perm_qb,
    int lane) {
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low = lane & (j - 1);
            const int ix = ((lane - low) << 1) | low;
            const int iy = ix + j;
            const float vx = s_val[ix];
            const int32_t idx = s_id[ix];
            const float vy = s_val[iy];
            const int32_t idy = s_id[iy];
            const bool desc = ((ix & k) == 0);
            const bool y_better = mtp_better_tok(vy, idy, vx, idx);
            if (desc ? y_better : !y_better) {
                s_val[ix] = vy;
                s_id[ix] = idy;
                s_val[iy] = vx;
                s_id[iy] = idx;
                if (perm_qa) {
                    const double qx = s_qa[ix];
                    s_qa[ix] = s_qa[iy];
                    s_qa[iy] = qx;
                }
                if (perm_qb) {
                    const double qx = s_qb[ix];
                    s_qb[ix] = s_qb[iy];
                    s_qb[iy] = qx;
                }
            }
            __syncwarp();
        }
    }
}

__device__ __forceinline__ void mtp_warp_bitonic_sort_64_asc_id(
    int32_t* __restrict__ s_id,
    double* __restrict__ s_prob,
    double* __restrict__ s_qa,
    double* __restrict__ s_qb,
    bool perm_qa,
    bool perm_qb,
    int lane) {
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low = lane & (j - 1);
            const int ix = ((lane - low) << 1) | low;
            const int iy = ix + j;
            const int32_t idx = s_id[ix];
            const int32_t idy = s_id[iy];
            const bool asc = ((ix & k) == 0);
            if (asc ? (idy < idx) : (idy > idx)) {
                const double px = s_prob[ix];
                const double py = s_prob[iy];
                s_id[ix] = idy;
                s_id[iy] = idx;
                s_prob[ix] = py;
                s_prob[iy] = px;
                if (perm_qa) {
                    const double qx = s_qa[ix];
                    s_qa[ix] = s_qa[iy];
                    s_qa[iy] = qx;
                }
                if (perm_qb) {
                    const double qx = s_qb[ix];
                    s_qb[ix] = s_qb[iy];
                    s_qb[iy] = qx;
                }
            }
            __syncwarp();
        }
    }
}

// 在共享内存中按词元编号升序准备归一化后的 FP64 目标分布 p(x)，
// 与 sampler.cu 的 FP64 softmax、温度截断、+Inf/NaN 处理及 top-p 截断逻辑保持一致。
__device__ __forceinline__ void mtp_warp_prepare_target_dist_64(
    const float* __restrict__ vals_row,
    const int32_t* __restrict__ ids_row,
    const float* __restrict__ qa_row,
    const float* __restrict__ qb_row,
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    double* __restrict__ s_prob,
    double* __restrict__ s_qa,
    double* __restrict__ s_qb,
    int k_max,
    int k_row,
    float temp,
    float eff_temp,
    float eff_top_p,
    int vocab_size,
    int lane) {
    const int i0 = lane << 1;
    const int i1 = i0 + 1;
    const bool has_qa = (qa_row != nullptr);
    const bool has_qb = (qb_row != nullptr);

    float v0 = (i0 < k_max) ? mtp_ld_ca_f32(vals_row + i0) : -INFINITY;
    float v1 = (i1 < k_max) ? mtp_ld_ca_f32(vals_row + i1) : -INFINITY;
    int32_t id0 = (i0 < k_max) ? mtp_ld_ca_s32(ids_row + i0) : 0x7FFFFFFF;
    int32_t id1 = (i1 < k_max) ? mtp_ld_ca_s32(ids_row + i1) : 0x7FFFFFFF;
    if (v0 == 0.0f) v0 = 0.0f;
    if (v1 == 0.0f) v1 = 0.0f;

    const bool act0 = (i0 < k_max) && (id0 >= 0 && id0 < vocab_size) && mtp_is_active_logit(v0);
    const bool act1 = (i1 < k_max) && (id1 >= 0 && id1 < vocab_size) && mtp_is_active_logit(v1);

    auto sanitize_q = [](float raw) -> double {
        const double d = static_cast<double>(raw);
        return (isfinite(d) && d > 0.0) ? d : 0.0;
    };

    double qa0 = (act0 && has_qa) ? sanitize_q(mtp_ld_ca_f32(qa_row + i0)) : 0.0;
    double qa1 = (act1 && has_qa) ? sanitize_q(mtp_ld_ca_f32(qa_row + i1)) : 0.0;
    double qb0 = (act0 && has_qb) ? sanitize_q(mtp_ld_ca_f32(qb_row + i0)) : 0.0;
    double qb1 = (act1 && has_qb) ? sanitize_q(mtp_ld_ca_f32(qb_row + i1)) : 0.0;

    if (__ballot_sync(0xFFFFFFFFu, act0 || act1) == 0u) {
        s_id[i0] = (i0 == 0) ? 0 : 0x7FFFFFFF;
        s_id[i1] = 0x7FFFFFFF;
        s_prob[i0] = (i0 == 0) ? 1.0 : 0.0;
        s_prob[i1] = 0.0;
        s_qa[i0] = 0.0;
        s_qa[i1] = 0.0;
        s_qb[i0] = 0.0;
        s_qb[i1] = 0.0;
        __syncwarp();
        return;
    }

    const float nv0 = act0 ? v0 : -INFINITY;
    const int32_t nid0 = act0 ? id0 : 0x7FFFFFFF;
    const float nv1 = act1 ? v1 : -INFINITY;
    const int32_t nid1 = act1 ? id1 : 0x7FFFFFFF;
    s_val[i0] = nv0;
    s_id[i0] = nid0;
    s_val[i1] = nv1;
    s_id[i1] = nid1;
    s_qa[i0] = qa0;
    s_qa[i1] = qa1;
    s_qb[i0] = qb0;
    s_qb[i1] = qb1;
    __syncwarp();

    const float next_v0 = __shfl_down_sync(0xFFFFFFFFu, nv0, 1);
    const int32_t next_id0 = __shfl_down_sync(0xFFFFFFFFu, nid0, 1);
    bool bad_ord = false;
    if (i0 + 1 < k_max) bad_ord |= mtp_better_tok(nv1, nid1, nv0, nid0);
    if (i1 + 1 < k_max) bad_ord |= mtp_better_tok(next_v0, next_id0, nv1, nid1);
    if (__ballot_sync(0xFFFFFFFFu, bad_ord) != 0u) {
        mtp_warp_bitonic_sort_64_desc(s_val, s_id, s_qa, s_qb, has_qa, has_qb, lane);
    }

    v0 = s_val[i0];
    id0 = s_id[i0];
    v1 = s_val[i1];
    id1 = s_id[i1];
    const bool a0 = (i0 < k_row) && (id0 < vocab_size);
    const bool a1 = (i1 < k_row) && (id1 < vocab_size);
    const bool pinf0 = a0 && isinf(v0) && v0 > 0.0f;
    const bool pinf1 = a1 && isinf(v1) && v1 > 0.0f;
    const bool any_pinf = (__ballot_sync(0xFFFFFFFFu, pinf0 || pinf1) != 0u);
    const float raw_max_v = __shfl_sync(0xFFFFFFFFu, v0, 0);

    double w0 = 0.0;
    double w1 = 0.0;
    if (temp <= 0.0f) {
        w0 = (i0 == 0 && a0) ? 1.0 : 0.0;
        w1 = 0.0;
    } else if (any_pinf) {
        w0 = pinf0 ? 1.0 : 0.0;
        w1 = pinf1 ? 1.0 : 0.0;
    } else {
        const float max_scaled_f32 = (eff_temp != 1.0f) ? (raw_max_v / eff_temp) : raw_max_v;
        if (isfinite(max_scaled_f32)) {
            const double m_d = static_cast<double>(max_scaled_f32);
            if (a0) {
                const float vs = (eff_temp != 1.0f) ? (v0 / eff_temp) : v0;
                w0 = exp(static_cast<double>(vs) - m_d);
            }
            if (a1) {
                const float vs = (eff_temp != 1.0f) ? (v1 / eff_temp) : v1;
                w1 = exp(static_cast<double>(vs) - m_d);
            }
        } else {
            const double inv_t = 1.0 / static_cast<double>(eff_temp);
            const double m_d = static_cast<double>(raw_max_v);
            if (a0) w0 = exp((static_cast<double>(v0) - m_d) * inv_t);
            if (a1) w1 = exp((static_cast<double>(v1) - m_d) * inv_t);
        }
    }

    double inc0 = 0.0, inc1 = 0.0;
    const double total_exp = mtp_warp_inclusive_scan_64_f64(w0, w1, lane, inc0, inc1);
    const int last_valid = mtp_warp_last_match_64(w0 > 0.0, w1 > 0.0);
    if (last_valid < 0 || !(total_exp > 0.0) || !isfinite(total_exp)) {
        s_id[i0] = (i0 == 0) ? 0 : 0x7FFFFFFF;
        s_id[i1] = 0x7FFFFFFF;
        s_prob[i0] = (i0 == 0) ? 1.0 : 0.0;
        s_prob[i1] = 0.0;
        s_qa[i0] = 0.0;
        s_qa[i1] = 0.0;
        s_qb[i0] = 0.0;
        s_qb[i1] = 0.0;
        __syncwarp();
        return;
    }

    int keep = last_valid + 1;
    if (eff_top_p < 1.0f) {
        const double cutoff = static_cast<double>(eff_top_p) * total_exp;
        const int first_ge = mtp_warp_first_match_64(
            (i0 < keep) && (inc0 >= cutoff),
            (i1 < keep) && (inc1 >= cutoff));
        if (first_ge < keep) {
            keep = first_ge + 1;
        }
    }

    const bool keep0 = (i0 < keep) && (w0 > 0.0);
    const bool keep1 = (i1 < keep) && (w1 > 0.0);
    s_id[i0] = keep0 ? id0 : 0x7FFFFFFF;
    s_prob[i0] = keep0 ? w0 : 0.0;
    if (!keep0) {
        s_qa[i0] = 0.0;
        s_qb[i0] = 0.0;
    }
    s_id[i1] = keep1 ? id1 : 0x7FFFFFFF;
    s_prob[i1] = keep1 ? w1 : 0.0;
    if (!keep1) {
        s_qa[i1] = 0.0;
        s_qb[i1] = 0.0;
    }
    __syncwarp();

    if (keep > 1) {
        mtp_warp_bitonic_sort_64_asc_id(s_id, s_prob, s_qa, s_qb, has_qa, has_qb, lane);
    }

    const double pw0 = s_prob[i0];
    const double pw1 = s_prob[i1];
    double tmp0 = 0.0, tmp1 = 0.0;
    const double sum_keep = mtp_warp_inclusive_scan_64_f64(pw0, pw1, lane, tmp0, tmp1);
    const double inv_sum = (sum_keep > 0.0) ? (1.0 / sum_keep) : 0.0;
    s_prob[i0] = pw0 * inv_sum;
    s_prob[i1] = pw1 * inv_sum;
    __syncwarp();
}

__device__ __forceinline__ int32_t mtp_warp_cdf_draw_64(
    const int32_t* __restrict__ s_id,
    double w0,
    double w1,
    double u_raw,
    int vocab_size,
    int lane) {
    double cdf0 = 0.0, cdf1 = 0.0;
    const double total = mtp_warp_inclusive_scan_64_f64(w0, w1, lane, cdf0, cdf1);
    const int last_nz = mtp_warp_last_match_64(w0 > 0.0, w1 > 0.0);
    if (!(total > 0.0) || last_nz < 0) return 0;
    const double u = mtp_sanitize_u01(u_raw);
    const double target = fmin(u * total, nextafter(total, 0.0));
    const int hit = mtp_warp_first_match_64(
        (w0 > 0.0) && (cdf0 > target),
        (w1 > 0.0) && (cdf1 > target));
    const int32_t chosen = (hit < 64) ? s_id[hit] : s_id[last_nz];
    return (chosen >= 0 && chosen < vocab_size) ? chosen : 0;
}

// Single-warp-per-sequence exact SpecInfer lossless 2-branch tree verifier (k_max <= 64).
// Zero __syncthreads(), deterministic FP64 softmax/top-p/CDF matching sampler.cu,
// coherent ld.global.ca reads, CUDA-Graph safe, STACK:0 LOCAL:0.
__global__ __launch_bounds__(32, 16)
void mtp_verify_tree_2branch_stochastic_kernel(
    const float* __restrict__ topk_vals_a,
    const int32_t* __restrict__ topk_ids_a,
    const float* __restrict__ topk_vals_b,
    const int32_t* __restrict__ topk_ids_b,
    const int32_t* __restrict__ draft_tokens_a,
    const int32_t* __restrict__ draft_tokens_b,
    const float* __restrict__ draft_topk_probs_a,
    const float* __restrict__ draft_topk_probs_b,
    const float* __restrict__ temperatures,
    const int32_t* __restrict__ top_ks,
    const float* __restrict__ top_ps,
    const double* __restrict__ u_accept_a,
    const double* __restrict__ u_accept_b,
    const double* __restrict__ u_sample,
    MtpTree2BranchVerifyDeviceOutput* __restrict__ out_results,
    int batch_size,
    int draft_len,
    int k_max,
    int vocab_size,
    int batch_stride) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size) return;
    const int lane = static_cast<int>(threadIdx.x);
    const int i0 = lane << 1;
    const int i1 = i0 + 1;

    __shared__ float s_val[kMtpTreeMaxTopK];
    __shared__ int32_t s_id[kMtpTreeMaxTopK];
    __shared__ double s_prob[kMtpTreeMaxTopK];
    __shared__ double s_qa[kMtpTreeMaxTopK];
    __shared__ double s_qb[kMtpTreeMaxTopK];

    float temp = mtp_ld_ca_f32(temperatures + b);
    if (isnan(temp) || temp <= 0.0f) temp = 0.0f;
    const int32_t raw_k = mtp_ld_ca_s32(top_ks + b);
    int k_row = 1;
    if (temp <= 0.0f) {
        k_row = 1;
    } else if (raw_k <= 0 || raw_k > k_max) {
        k_row = k_max;
    } else {
        k_row = raw_k;
    }
    if (k_row > vocab_size) k_row = vocab_size;
    if (k_row < 1) k_row = 1;
    const float eff_temp = (temp > 0.0f && temp < 0.01f) ? 0.01f : temp;
    const float raw_p = mtp_ld_ca_f32(top_ps + b);
    const float eff_top_p = (isnan(raw_p) || raw_p >= 1.0f) ? 1.0f : (raw_p <= 0.0f ? 0.0f : raw_p);

    const int steps = draft_len + 1;
    auto target_row_off = [&](int step) -> size_t {
        if (batch_stride > 0) {
            return (static_cast<size_t>(step) * batch_stride + b) * k_max;
        }
        return (static_cast<size_t>(b) * steps + step) * k_max;
    };
    auto draft_q_row_off = [&](int step) -> size_t {
        if (batch_stride > 0) {
            return (static_cast<size_t>(step) * batch_stride + b) * k_max;
        }
        return (static_cast<size_t>(b) * draft_len + step) * k_max;
    };

    const bool has_qa = (draft_topk_probs_a != nullptr);
    const bool has_qb = (draft_topk_probs_b != nullptr);
    const size_t off0 = target_row_off(0);
    const size_t qoff0 = (draft_len > 0) ? draft_q_row_off(0) : 0u;

    // Step 0: shared root distribution target_A[0].
    mtp_warp_prepare_target_dist_64(
        topk_vals_a + off0, topk_ids_a + off0,
        (draft_len > 0 && has_qa) ? (draft_topk_probs_a + qoff0) : nullptr,
        (draft_len > 0 && has_qb) ? (draft_topk_probs_b + qoff0) : nullptr,
        s_val, s_id, s_prob, s_qa, s_qb,
        k_max, k_row, temp, eff_temp, eff_top_p, vocab_size, lane);

    int32_t win = 0;
    int32_t acc = 0;
    int32_t emitted = 0;
    bool stopped = false;

    if (draft_len == 0) {
        const double us0 = mtp_ld_ca_f64(u_sample + static_cast<size_t>(b) * steps);
        emitted = mtp_warp_cdf_draw_64(s_id, s_prob[i0], s_prob[i1], us0, vocab_size, lane);
        stopped = true;
    } else {
        const int32_t a0 = mtp_ld_ca_s32(draft_tokens_a + static_cast<size_t>(b) * draft_len);
        const int32_t b0 = mtp_ld_ca_s32(draft_tokens_b + static_cast<size_t>(b) * draft_len);
        const int32_t id0 = s_id[i0];
        const int32_t id1 = s_id[i1];
        const double p0 = s_prob[i0];
        const double p1 = s_prob[i1];

        // Branch A check at step 0.
        const int idx_a = mtp_warp_first_match_64(
            (p0 > 0.0) && (id0 == a0),
            (p1 > 0.0) && (id1 == a0));
        const double p_a = (idx_a < kMtpTreeMaxTopK) ? s_prob[idx_a] : 0.0;
        const double q_a = has_qa ? ((idx_a < kMtpTreeMaxTopK) ? s_qa[idx_a] : 0.0) : 1.0;

        const double r1_0 = has_qa ? fmax(0.0, p0 - s_qa[i0]) : ((id0 == a0) ? 0.0 : p0);
        const double r1_1 = has_qa ? fmax(0.0, p1 - s_qa[i1]) : ((id1 == a0) ? 0.0 : p1);
        double tmp0 = 0.0, tmp1 = 0.0;
        const double z1 = mtp_warp_inclusive_scan_64_f64(r1_0, r1_1, lane, tmp0, tmp1);

        const double alpha_a = (p_a > 0.0) ? ((q_a <= 0.0) ? 1.0 : fmin(1.0, p_a / q_a)) : 0.0;
        const double ua0 = mtp_sanitize_u01(
            mtp_ld_ca_f64(u_accept_a + static_cast<size_t>(b) * draft_len));

        if (p_a > 0.0 && (ua0 < alpha_a || z1 <= 1.0e-12)) {
            win = 0;
            acc = 1;
        } else {
            // Exact residual distribution p'(x) = norm(max(0, p_target(x) - q_A(x))).
            if (z1 > 1.0e-12) {
                const double inv_z1 = 1.0 / z1;
                s_prob[i0] = r1_0 * inv_z1;
                s_prob[i1] = r1_1 * inv_z1;
                __syncwarp();
            }
            const double p1_0 = s_prob[i0];
            const double p1_1 = s_prob[i1];

            // Branch B check at step 0 against p'(x).
            const int idx_b = mtp_warp_first_match_64(
                (p1_0 > 0.0) && (id0 == b0),
                (p1_1 > 0.0) && (id1 == b0));
            const double p1_b = (idx_b < kMtpTreeMaxTopK) ? s_prob[idx_b] : 0.0;
            const double q_b = has_qb ? ((idx_b < kMtpTreeMaxTopK) ? s_qb[idx_b] : 0.0) : 1.0;

            const double r2_0 = has_qb ? fmax(0.0, p1_0 - s_qb[i0]) : ((id0 == b0) ? 0.0 : p1_0);
            const double r2_1 = has_qb ? fmax(0.0, p1_1 - s_qb[i1]) : ((id1 == b0) ? 0.0 : p1_1);
            const double z2 = mtp_warp_inclusive_scan_64_f64(r2_0, r2_1, lane, tmp0, tmp1);

            const double alpha_b =
                (p1_b > 0.0) ? ((q_b <= 0.0) ? 1.0 : fmin(1.0, p1_b / q_b)) : 0.0;
            const double ub0 = mtp_sanitize_u01(
                mtp_ld_ca_f64(u_accept_b + static_cast<size_t>(b) * draft_len));

            if (p1_b > 0.0 && (ub0 < alpha_b || z2 <= 1.0e-12)) {
                win = 1;
                acc = 1;
            } else {
                // Both rejected -> draw from residual norm(max(0, p'(x) - q_B(x))).
                const double us0 = mtp_ld_ca_f64(u_sample + static_cast<size_t>(b) * steps);
                if (z2 > 1.0e-12) {
                    emitted = mtp_warp_cdf_draw_64(s_id, r2_0, r2_1, us0, vocab_size, lane);
                } else {
                    emitted = mtp_warp_cdf_draw_64(s_id, p1_0, p1_1, us0, vocab_size, lane);
                }
                win = 0;
                acc = 0;
                stopped = true;
            }
        }
    }

    // Steps 1..K-1 along the winning branch (standard lossless rejection sampling).
    if (!stopped) {
        const int32_t* win_draft =
            ((win == 0) ? draft_tokens_a : draft_tokens_b) + static_cast<size_t>(b) * draft_len;
        const float* win_vals = (win == 0) ? topk_vals_a : topk_vals_b;
        const int32_t* win_ids = (win == 0) ? topk_ids_a : topk_ids_b;
        const float* win_q = (win == 0) ? draft_topk_probs_a : draft_topk_probs_b;
        const double* win_ua =
            ((win == 0) ? u_accept_a : u_accept_b) + static_cast<size_t>(b) * draft_len;
        const bool has_wq = (win_q != nullptr);

        for (int t = 1; t < draft_len; ++t) {
            const size_t off_t = target_row_off(t);
            const size_t qoff_t = draft_q_row_off(t);
            mtp_warp_prepare_target_dist_64(
                win_vals + off_t, win_ids + off_t,
                has_wq ? (win_q + qoff_t) : nullptr, nullptr,
                s_val, s_id, s_prob, s_qa, s_qb,
                k_max, k_row, temp, eff_temp, eff_top_p, vocab_size, lane);

            const int32_t dt = mtp_ld_ca_s32(win_draft + t);
            const int32_t id0 = s_id[i0];
            const int32_t id1 = s_id[i1];
            const double p0 = s_prob[i0];
            const double p1 = s_prob[i1];

            const int idx_d = mtp_warp_first_match_64(
                (p0 > 0.0) && (id0 == dt),
                (p1 > 0.0) && (id1 == dt));
            const double p_d = (idx_d < kMtpTreeMaxTopK) ? s_prob[idx_d] : 0.0;
            const double q_d = has_wq ? ((idx_d < kMtpTreeMaxTopK) ? s_qa[idx_d] : 0.0) : 1.0;

            const double rt0 = has_wq ? fmax(0.0, p0 - s_qa[i0]) : ((id0 == dt) ? 0.0 : p0);
            const double rt1 = has_wq ? fmax(0.0, p1 - s_qa[i1]) : ((id1 == dt) ? 0.0 : p1);
            double tmp0 = 0.0, tmp1 = 0.0;
            const double zt = mtp_warp_inclusive_scan_64_f64(rt0, rt1, lane, tmp0, tmp1);

            const double alpha =
                (p_d > 0.0) ? ((q_d <= 0.0) ? 1.0 : fmin(1.0, p_d / q_d)) : 0.0;
            const double uat = mtp_sanitize_u01(mtp_ld_ca_f64(win_ua + t));

            if (p_d > 0.0 && (uat < alpha || zt <= 1.0e-12)) {
                ++acc;
            } else {
                const double ust = mtp_ld_ca_f64(u_sample + static_cast<size_t>(b) * steps + t);
                if (zt > 1.0e-12) {
                    emitted = mtp_warp_cdf_draw_64(s_id, rt0, rt1, ust, vocab_size, lane);
                } else {
                    emitted = mtp_warp_cdf_draw_64(s_id, p0, p1, ust, vocab_size, lane);
                }
                stopped = true;
                break;
            }
        }

        // Bonus step K if all K drafts on the winning branch were accepted.
        if (!stopped) {
            const size_t off_k = target_row_off(draft_len);
            mtp_warp_prepare_target_dist_64(
                win_vals + off_k, win_ids + off_k, nullptr, nullptr,
                s_val, s_id, s_prob, s_qa, s_qb,
                k_max, k_row, temp, eff_temp, eff_top_p, vocab_size, lane);
            const double usk = mtp_ld_ca_f64(u_sample + static_cast<size_t>(b) * steps + draft_len);
            emitted = mtp_warp_cdf_draw_64(s_id, s_prob[i0], s_prob[i1], usk, vocab_size, lane);
        }
    }

    if (lane == 0) {
        MtpTree2BranchVerifyDeviceOutput res{};
        res.winning_branch = win;
        res.drafted = draft_len;
        res.accepted_len = acc;
        res.rejected = draft_len - acc;
        res.needs_rollback = (acc < draft_len) ? 1 : 0;
        res.bonus_or_corrected_token = emitted;
        const int32_t* win_d =
            ((win == 0) ? draft_tokens_a : draft_tokens_b) + static_cast<size_t>(b) * draft_len;
        #pragma unroll
        for (int i = 0; i < static_cast<int>(kMtpMaxDraftSteps + 1u); ++i) {
            if (i < acc) {
                res.emitted_tokens[i] = mtp_ld_ca_s32(win_d + i);
            } else if (i == acc) {
                res.emitted_tokens[i] = emitted;
            } else {
                res.emitted_tokens[i] = 0;
            }
        }
        out_results[b] = res;
    }
}

// 专用的极轻量单线程束贪心投机校验核函数（每路请求 1 个线程，不用共享内存、不用同步）。
__global__ void mtp_verify_drafts_greedy_kernel(
    int batch_size,
    int draft_len,
    int target_stride,
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ target_tokens,
    const int32_t* __restrict__ bonus_tokens,
    MtpVerifyDeviceOutput* __restrict__ out_results) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batch_size) return;

    const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * draft_len;
    int32_t acc = 0;
    int32_t emitted = 0;
    if (target_stride > 0) {
        while (acc < draft_len &&
               mtp_ld_ca_s32(d_row + acc) ==
                   mtp_ld_ca_s32(target_tokens + static_cast<size_t>(acc) * target_stride + b)) {
            ++acc;
        }
        emitted = (acc == draft_len)
                      ? mtp_ld_ca_s32(bonus_tokens + b)
                      : mtp_ld_ca_s32(target_tokens + static_cast<size_t>(acc) * target_stride + b);
    } else {
        const int32_t* t_row = target_tokens + static_cast<size_t>(b) * draft_len;
        while (acc < draft_len &&
               mtp_ld_ca_s32(d_row + acc) == mtp_ld_ca_s32(t_row + acc)) {
            ++acc;
        }
        emitted = (acc == draft_len)
                      ? mtp_ld_ca_s32(bonus_tokens + b)
                      : mtp_ld_ca_s32(t_row + acc);
    }

    MtpVerifyDeviceOutput res{};
    res.drafted = draft_len;
    res.accepted = acc;
    res.rejected = draft_len - acc;
    res.needs_rollback = (res.rejected > 0) ? 1 : 0;
    res.emitted_token = emitted;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kMtpMaxDraftSteps + 1u); ++i) {
        if (i < acc) {
            res.committed_tokens[i] = mtp_ld_ca_s32(d_row + i);
        } else if (i == acc) {
            res.committed_tokens[i] = emitted;
        }
    }
    out_results[b] = res;
}

// 确定性并行投机校验核函数（每条请求 1 个线程块，256 线程）。
// 同时支持贪心精确匹配与 FP64 残差截断重归一化的无损随机拒绝采样，与 mtp_verify_drafts_cpu 一致。
__global__ void mtp_verify_drafts_kernel(
    int draft_len,
    int vocab_size,
    bool greedy,
    int target_stride,
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ target_tokens,
    const int32_t* __restrict__ bonus_tokens,
    const float* __restrict__ target_probs,
    const float* __restrict__ draft_probs,
    const float* __restrict__ bonus_probs,
    const double* __restrict__ accept_uniforms,
    const double* __restrict__ resample_uniforms,
    const double* __restrict__ bonus_uniforms,
    MtpVerifyDeviceOutput* __restrict__ out_results) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int kWarps = 8;

    __shared__ int32_t s_accepted;
    __shared__ double s_warp[kWarps];
    __shared__ double s_total;
    __shared__ int32_t s_emitted;
    __shared__ int32_t s_found;

    const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * draft_len;

    if (tid == 0) {
        int32_t acc = 0;
        if (greedy) {
            if (target_stride > 0) {
                while (acc < draft_len &&
                       mtp_ld_ca_s32(d_row + acc) ==
                           mtp_ld_ca_s32(target_tokens + static_cast<size_t>(acc) * target_stride + b)) {
                    ++acc;
                }
                s_emitted = (acc == draft_len)
                                ? mtp_ld_ca_s32(bonus_tokens + b)
                                : mtp_ld_ca_s32(target_tokens + static_cast<size_t>(acc) * target_stride + b);
            } else {
                const int32_t* t_row = target_tokens + static_cast<size_t>(b) * draft_len;
                while (acc < draft_len &&
                       mtp_ld_ca_s32(d_row + acc) == mtp_ld_ca_s32(t_row + acc)) {
                    ++acc;
                }
                s_emitted = (acc == draft_len)
                                ? mtp_ld_ca_s32(bonus_tokens + b)
                                : mtp_ld_ca_s32(t_row + acc);
            }
        } else {
            while (acc < draft_len) {
                const int32_t tok = mtp_ld_ca_s32(d_row + acc);
                const size_t base = (static_cast<size_t>(b) * draft_len + acc) * vocab_size;
                const double p = static_cast<double>(mtp_ld_ca_f32(target_probs + base + tok));
                const double q = static_cast<double>(mtp_ld_ca_f32(draft_probs + base + tok));
                const double u = mtp_ld_ca_f64(accept_uniforms + static_cast<size_t>(b) * draft_len + acc);
                const bool ok = (p > 0.0) && ((q <= 0.0) || (u * q <= p));
                if (!ok) break;
                ++acc;
            }
        }
        s_accepted = acc;
    }
    __syncthreads();

    const int32_t accepted = s_accepted;

    if (!greedy) {
        const bool is_bonus = (accepted == draft_len);
        if (is_bonus && bonus_probs == nullptr) {
            if (tid == 0) {
                s_emitted = mtp_ld_ca_s32(bonus_tokens + b);
            }
        } else {
            const size_t row_off = is_bonus
                ? static_cast<size_t>(b) * vocab_size
                : (static_cast<size_t>(b) * draft_len + accepted) * vocab_size;
            const float* p_row = is_bonus ? (bonus_probs + row_off) : (target_probs + row_off);
            const float* q_row = is_bonus ? nullptr : (draft_probs + row_off);
            const double u = is_bonus ? mtp_ld_ca_f64(bonus_uniforms + b)
                                      : mtp_ld_ca_f64(resample_uniforms + b);

            // Pass 1: total mass Z (residual if rejecting, or bonus_probs if all accepted).
            double local_z = 0.0;
            for (int v = tid; v < vocab_size; v += blockDim.x) {
                const double p = static_cast<double>(mtp_ld_ca_f32(p_row + v));
                if (is_bonus) {
                    if (p > 0.0) local_z += p;
                } else {
                    const double diff = p - static_cast<double>(mtp_ld_ca_f32(q_row + v));
                    if (diff > 0.0) local_z += diff;
                }
            }
            local_z = mtp_warp_reduce_sum_f64(local_z);
            if (lane == 0) s_warp[warp] = local_z;
            __syncthreads();
            if (warp == 0) {
                double w = (lane < kWarps) ? s_warp[lane] : 0.0;
                w = mtp_warp_reduce_sum_f64(w);
                if (lane == 0) s_total = w;
            }
            __syncthreads();

            bool use_residual = (!is_bonus) && (s_total > 0.0);
            if (!is_bonus && s_total <= 0.0) {
                // Degenerate fallback to p_row when residual mass Z == 0.
                double fallback_z = 0.0;
                for (int v = tid; v < vocab_size; v += blockDim.x) {
                    const double p = static_cast<double>(mtp_ld_ca_f32(p_row + v));
                    if (p > 0.0) fallback_z += p;
                }
                fallback_z = mtp_warp_reduce_sum_f64(fallback_z);
                if (lane == 0) s_warp[warp] = fallback_z;
                __syncthreads();
                if (warp == 0) {
                    double w = (lane < kWarps) ? s_warp[lane] : 0.0;
                    w = mtp_warp_reduce_sum_f64(w);
                    if (lane == 0) s_total = w;
                }
                __syncthreads();
            }

            // Pass 2: deterministic parallel CDF scan in chunks of blockDim.x (256).
            const double total = s_total;
            const double scaled = u * total;
            const double cap = nextafter(total, 0.0);
            const double threshold = (scaled < cap) ? scaled : cap;
            if (tid == 0) {
                s_found = 0;
                s_emitted = vocab_size - 1;
            }
            __syncthreads();

            double running = 0.0;
            const int chunks = (vocab_size + static_cast<int>(blockDim.x) - 1) / static_cast<int>(blockDim.x);
            for (int c = 0; c < chunks; ++c) {
                if (s_found) break;
                const int v = c * static_cast<int>(blockDim.x) + tid;
                double val = 0.0;
                if (v < vocab_size) {
                    const double p = static_cast<double>(mtp_ld_ca_f32(p_row + v));
                    if (use_residual) {
                        const double diff = p - static_cast<double>(mtp_ld_ca_f32(q_row + v));
                        val = (diff > 0.0) ? diff : 0.0;
                    } else {
                        val = (p > 0.0) ? p : 0.0;
                    }
                }
                // Inclusive warp scan in FP64.
                double scan = val;
                #pragma unroll
                for (int offset = 1; offset < 32; offset <<= 1) {
                    const double n = __shfl_up_sync(0xffffffffu, scan, offset);
                    if (lane >= offset) scan += n;
                }
                if (lane == 31) s_warp[warp] = scan;
                __syncthreads();

                double warp_prefix = 0.0;
                #pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    if (w < warp) warp_prefix += s_warp[w];
                }
                const double global_cdf = running + warp_prefix + scan;
                const double chunk_total = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] +
                                           s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
                const bool hit = (v < vocab_size) && (val > 0.0) && (global_cdf > threshold);
                const unsigned hit_mask = __ballot_sync(0xffffffffu, hit);
                __syncthreads();
                if (lane == 0) {
                    s_warp[warp] = (hit_mask != 0u) ? static_cast<double>(__ffs(hit_mask) - 1) : -1.0;
                }
                __syncthreads();

                if (tid == 0) {
                    #pragma unroll
                    for (int w = 0; w < kWarps; ++w) {
                        if (s_warp[w] >= 0.0) {
                            const int first_v = c * static_cast<int>(blockDim.x) +
                                                w * 32 + static_cast<int>(s_warp[w]);
                            s_emitted = first_v;
                            s_found = 1;
                            break;
                        }
                    }
                }
                running += chunk_total;
                __syncthreads();
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        MtpVerifyDeviceOutput res{};
        res.drafted = draft_len;
        res.accepted = accepted;
        res.rejected = draft_len - accepted;
        res.needs_rollback = (res.rejected > 0) ? 1 : 0;
        res.emitted_token = s_emitted;
        for (int i = 0; i < accepted; ++i) {
            res.committed_tokens[i] = mtp_ld_ca_s32(d_row + i);
        }
        res.committed_tokens[accepted] = s_emitted;
        out_results[b] = res;
    }
}

struct MtpQsaChunkPlan {
    int chunk_size = 1;
    int logits_stride = 0;
    size_t buffer_bytes = 0;
};

inline MtpQsaChunkPlan plan_mtp_qsa_index_chunks(int batch_size,
                                                 int num_queries,
                                                 int max_visible_blocks) noexcept {
    constexpr size_t kMaxIndexBlocks = kMaxLength / 4u; // 262144
    const size_t clamped_b = std::max<size_t>(1u, std::min<size_t>(static_cast<size_t>(std::max(1, batch_size)), 32u));
    const size_t max_budget = clamped_b * kMaxIndexBlocks * sizeof(float);
    const size_t vis = std::clamp<size_t>(static_cast<size_t>(std::max(1, max_visible_blocks)), 1u, kMaxIndexBlocks);
    const size_t stride = (vis + 63u) & ~size_t{63u};
    const size_t per_q_bytes = stride * sizeof(float);
    const size_t max_fit = std::max<size_t>(1u, max_budget / per_q_bytes);
    const size_t q = std::max<size_t>(1u, static_cast<size_t>(num_queries));
    const size_t chunk = std::min(q, max_fit);
    MtpQsaChunkPlan p{};
    p.chunk_size = static_cast<int>(chunk);
    p.logits_stride = static_cast<int>(stride);
    p.buffer_bytes = chunk * per_q_bytes;
    return p;
}

} // namespace

// ============================================================================
// MtpWeights
// ============================================================================
MtpWeights::MtpWeights(const q4::Model& model, const LoadOptions& opts) {
    validation_ = validate_mtp_checkpoint_layout(model, opts.load_experts);
    budget_ = calculate_mtp_budget(opts);
    layout_ = plan_mtp_weight_pools(opts.load_experts, kArenaAlignment);

    try {
    if (layout_.dense_bf16_bytes > 0) {
        Q4_CHECK(cudaMalloc(&dense_bf16_pool_, layout_.dense_bf16_bytes));
        Q4_CHECK(cudaMemset(dense_bf16_pool_, 0, layout_.dense_bf16_bytes));
    }
    if (opts.load_experts && layout_.fp8_expert_bytes > 0) {
        Q4_CHECK(cudaMalloc(&fp8_expert_pool_, layout_.fp8_expert_bytes));
    }
    if (opts.load_experts && layout_.fp32_scale_bytes > 0) {
        Q4_CHECK(cudaMalloc(&fp32_scale_pool_, layout_.fp32_scale_bytes));
    }

    // Bind device pointers.
    fc_embedding_ = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.fc_embedding);
    fc_hidden_ = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.fc_hidden);
    pre_fc_norm_embedding_ = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.pre_fc_norm_embedding);
    pre_fc_norm_hidden_ = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.pre_fc_norm_hidden);

    final_mixer_.norm = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.final_mixer.norm);
    final_mixer_.down = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.final_mixer.down);
    final_mixer_.up = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.final_mixer.up);

    attn_hc_.norm = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.attn_hc.norm);
    attn_hc_.packed_down_inject = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.attn_hc.packed_down_inject);
    attn_hc_.up = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.attn_hc.up);

    mlp_hc_.norm = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.mlp_hc.norm);
    mlp_hc_.packed_down_inject = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.mlp_hc.packed_down_inject);
    mlp_hc_.up = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.mlp_hc.up);

    qsa_.qkv_idx_proj = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.qsa.qkv_idx_proj);
    qsa_.o_proj = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.qsa.o_proj);
    qsa_.q_norm = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.qsa.q_norm);
    qsa_.k_norm = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.qsa.k_norm);
    qsa_.indexer_q_norm = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.qsa.indexer_q_norm);
    qsa_.indexer_k_norm = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.qsa.indexer_k_norm);

    mlp_.router = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.mlp.router);
    mlp_.shared_expert_gate = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.mlp.shared_expert_gate);
    mlp_.shared_expert_gate_up = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.mlp.shared_expert_gate_up);
    mlp_.shared_expert_down = pool_ptr<q4::BF16>(dense_bf16_pool_, layout_.mlp.shared_expert_down);

    if (opts.load_experts) {
        mlp_.experts.w13 = pool_ptr<uint8_t>(fp8_expert_pool_, layout_.mlp.w13);
        mlp_.experts.w2 = pool_ptr<uint8_t>(fp8_expert_pool_, layout_.mlp.w2);
        mlp_.experts.w13_scale_inv = pool_ptr<float>(fp32_scale_pool_, layout_.mlp.w13_scale_inv);
        mlp_.experts.w2_scale_inv = pool_ptr<float>(fp32_scale_pool_, layout_.mlp.w2_scale_inv);
    }

    // Build parallel read-only safetensors -> GPU copy tasks.
    std::vector<MtpCopyTask> tasks;
    tasks.reserve(opts.load_experts ? kMtpTotalTensorCount : kMtpDenseTensorCount);

    auto add = [&](std::string name, size_t bytes, void* dst, bool check_scales = false) {
        tasks.push_back(MtpCopyTask{std::move(name), bytes, static_cast<std::byte*>(dst), check_scales});
    };

    add("mtp.fc_embedding.weight", bf16_bytes(kHidden * kHidden), fc_embedding_);
    add("mtp.fc_hidden.weight", bf16_bytes(kHidden * kHidden), fc_hidden_);
    add("mtp.pre_fc_norm_embedding.weight", bf16_bytes(kHidden), pre_fc_norm_embedding_);
    add("mtp.pre_fc_norm_hidden.weight", bf16_bytes(kHcDim), pre_fc_norm_hidden_);

    add("mtp.hyper_connection_mixer.hc_norm.weight", bf16_bytes(kHcDim), final_mixer_.norm);
    add("mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        bf16_bytes(kHcRank * kHcDim), final_mixer_.down);
    add("mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        bf16_bytes(kHcDim * kHcRank), final_mixer_.up);

    // Packed HC down+inject+12 zero pad (last 12 rows already zeroed by cudaMemset).
    add("mtp.layers.0.attn_hyper_connection.hc_norm.weight", bf16_bytes(kHcDim), attn_hc_.norm);
    add("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        bf16_bytes(kHcRank * kHcDim), attn_hc_.packed_down_inject);
    add("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
        bf16_bytes(kHcInjectRows * kHcDim), attn_hc_.packed_down_inject + kHcRank * kHcDim);
    add("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        bf16_bytes(kHcDim * kHcRank), attn_hc_.up);

    add("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", bf16_bytes(kHcDim), mlp_hc_.norm);
    add("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        bf16_bytes(kHcRank * kHcDim), mlp_hc_.packed_down_inject);
    add("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        bf16_bytes(kHcInjectRows * kHcDim), mlp_hc_.packed_down_inject + kHcRank * kHcDim);
    add("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        bf16_bytes(kHcDim * kHcRank), mlp_hc_.up);

    // Packed QSA [q 8192 | k 512 | v 512 | idx_qk 640] x 2048.
    add("mtp.layers.0.self_attn.q_proj.weight", bf16_bytes(kQsaQRows * kHidden), qsa_.qkv_idx_proj);
    add("mtp.layers.0.self_attn.k_proj.weight",
        bf16_bytes(kQsaKRows * kHidden), qsa_.qkv_idx_proj + kQsaQRows * kHidden);
    add("mtp.layers.0.self_attn.v_proj.weight",
        bf16_bytes(kQsaVRows * kHidden), qsa_.qkv_idx_proj + (kQsaQRows + kQsaKRows) * kHidden);
    add("mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
        bf16_bytes(kQsaIdxRows * kHidden), qsa_.qkv_idx_proj + kQsaQkvRows * kHidden);
    add("mtp.layers.0.self_attn.o_proj.weight", bf16_bytes(kHidden * kQsaOCols), qsa_.o_proj);
    add("mtp.layers.0.self_attn.q_norm.weight", bf16_bytes(kQsaHeadDim), qsa_.q_norm);
    add("mtp.layers.0.self_attn.k_norm.weight", bf16_bytes(kQsaHeadDim), qsa_.k_norm);
    add("mtp.layers.0.self_attn.indexer.q_layernorm.weight",
        bf16_bytes(kQsaIdxHeadDim), qsa_.indexer_q_norm);
    add("mtp.layers.0.self_attn.indexer.k_layernorm.weight",
        bf16_bytes(kQsaIdxHeadDim), qsa_.indexer_k_norm);

    // MoE dense + packed shared expert [gate 512 | up 512] x 2048.
    add("mtp.layers.0.mlp.gate.weight", bf16_bytes(kExperts * kHidden), mlp_.router);
    add("mtp.layers.0.mlp.shared_expert_gate.weight", bf16_bytes(kHidden), mlp_.shared_expert_gate);
    add("mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        bf16_bytes(kExpertIntermediate * kHidden), mlp_.shared_expert_gate_up);
    add("mtp.layers.0.mlp.shared_expert.up_proj.weight",
        bf16_bytes(kExpertIntermediate * kHidden),
        mlp_.shared_expert_gate_up + kExpertIntermediate * kHidden);
    add("mtp.layers.0.mlp.shared_expert.down_proj.weight",
        bf16_bytes(kHidden * kExpertIntermediate), mlp_.shared_expert_down);

    if (opts.load_experts) {
        const size_t half_w13 = kExpertW13PerExpertBytes / 2u;
        const size_t half_s13 = kExpertW13ScalePerExpertElems / 2u;
        for (size_t e = 0; e < kExperts; ++e) {
            const std::string pfx = "mtp.layers.0.mlp.experts." + std::to_string(e) + ".";
            uint8_t* w13_e = mlp_.experts.w13 + e * kExpertW13PerExpertBytes;
            uint8_t* w2_e = mlp_.experts.w2 + e * kExpertW2PerExpertBytes;
            float* s13_e = mlp_.experts.w13_scale_inv + e * kExpertW13ScalePerExpertElems;
            float* s2_e = mlp_.experts.w2_scale_inv + e * kExpertW2ScalePerExpertElems;
            add(pfx + "gate_proj.weight", half_w13, w13_e);
            add(pfx + "up_proj.weight", half_w13, w13_e + half_w13);
            add(pfx + "down_proj.weight", kExpertW2PerExpertBytes, w2_e);
            add(pfx + "gate_proj.weight_scale_inv", half_s13 * sizeof(float), s13_e, opts.validate_scales);
            add(pfx + "up_proj.weight_scale_inv", half_s13 * sizeof(float), s13_e + half_s13, opts.validate_scales);
            add(pfx + "down_proj.weight_scale_inv", kExpertW2ScalePerExpertElems * sizeof(float), s2_e, opts.validate_scales);
        }
    }

    run_copy_tasks_parallel(model, tasks, opts.num_threads, opts.io_chunk_bytes);
    } catch (...) {
        if (fp32_scale_pool_) {
            cudaFree(fp32_scale_pool_);
            fp32_scale_pool_ = nullptr;
        }
        if (fp8_expert_pool_) {
            cudaFree(fp8_expert_pool_);
            fp8_expert_pool_ = nullptr;
        }
        if (dense_bf16_pool_) {
            cudaFree(dense_bf16_pool_);
            dense_bf16_pool_ = nullptr;
        }
        throw;
    }
}

MtpWeights::~MtpWeights() {
    if (fp32_scale_pool_) cudaFree(fp32_scale_pool_);
    if (fp8_expert_pool_) cudaFree(fp8_expert_pool_);
    if (dense_bf16_pool_) cudaFree(dense_bf16_pool_);
}

// ============================================================================
// Public CUDA Kernel Launchers
// ============================================================================
void launch_mtp_pre_fc_norms_split(
    const __nv_bfloat16* inputs_embeds,
    const __nv_bfloat16* hidden_states,
    const __nv_bfloat16* norm_embed_w,
    const __nv_bfloat16* norm_hidden_w,
    __nv_bfloat16* out_normed_embed,
    __nv_bfloat16* out_normed_hidden,
    int num_tokens,
    int hidden_size,
    int hc_count,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (hidden_size <= 0 || hc_count <= 0) {
        throw std::invalid_argument("launch_mtp_pre_fc_norms_split: invalid dimensions");
    }
    const int hc_dim = hc_count * hidden_size;
    if (hidden_size == static_cast<int>(kHidden) && hc_dim == static_cast<int>(kHcDim) &&
        mtp_ptr_aligned32(inputs_embeds) && mtp_ptr_aligned32(hidden_states) &&
        mtp_ptr_aligned32(norm_embed_w) && mtp_ptr_aligned32(norm_hidden_w) &&
        mtp_ptr_aligned32(out_normed_embed) && mtp_ptr_aligned32(out_normed_hidden)) {
        mtp_fuse_hidden_embed_v8_2048_8192_kernel<false><<<num_tokens, 256, 0, stream>>>(
            nullptr, inputs_embeds, hidden_states, norm_embed_w, norm_hidden_w,
            out_normed_embed, out_normed_hidden, eps);
    } else {
        mtp_fuse_hidden_embed_kernel<<<num_tokens, 256, 0, stream>>>(
            inputs_embeds, hidden_states, norm_embed_w, norm_hidden_w,
            out_normed_embed, out_normed_hidden, hidden_size, hc_dim, eps);
    }
    Q4_CHECK(cudaGetLastError());
}

void launch_mtp_compact_topk_indices(
    const int32_t* src_indices,
    const int64_t* src_positions,
    const int32_t* row_indices,
    int32_t* dst_indices,
    int64_t* dst_positions,
    int num_rows,
    int topk_width,
    cudaStream_t stream) {
    if (num_rows <= 0 || topk_width <= 0) return;
    if ((topk_width & 7) == 0 &&
        mtp_ptr_aligned32(src_indices) && mtp_ptr_aligned32(dst_indices)) {
        const int vecs8 = topk_width >> 3;
        const int threads = (vecs8 <= 64) ? 64 : ((vecs8 <= 128) ? 128 : 256);
        mtp_compact_topk_v8_kernel<<<num_rows, threads, 0, stream>>>(
            src_indices, src_positions, row_indices,
            dst_indices, dst_positions, num_rows, vecs8);
    } else {
        mtp_compact_topk_kernel<<<num_rows, 256, 0, stream>>>(
            src_indices, src_positions, row_indices,
            dst_indices, dst_positions, num_rows, topk_width);
    }
    Q4_CHECK(cudaGetLastError());
}

void quantize_lm_head_int4(
    const __nv_bfloat16* w_bf16,
    uint32_t* out_packed,
    float* out_scales,
    int n,
    int k,
    cudaStream_t stream) {
    if (n <= 0 || k <= 0 || (k % static_cast<int>(kMtpDraftLmHeadGroupSize)) != 0) {
        throw std::invalid_argument("quantize_lm_head_int4: n > 0 and k multiple of 128 required");
    }
    if (w_bf16 == nullptr || out_packed == nullptr || out_scales == nullptr) {
        throw std::invalid_argument("quantize_lm_head_int4: null device pointer");
    }
    if ((reinterpret_cast<uintptr_t>(w_bf16) & 15u) != 0u) {
        throw std::invalid_argument("quantize_lm_head_int4: w_bf16 must be 16-byte aligned");
    }
    const int64_t total_groups =
        static_cast<int64_t>(n) * static_cast<int64_t>(k / static_cast<int>(kMtpDraftLmHeadGroupSize));
    const int blocks = static_cast<int>(std::min<int64_t>((total_groups + 15LL) / 16LL, 65535LL));
    mtp_quantize_lm_head_int4_kernel<<<blocks, 256, 0, stream>>>(
        w_bf16, out_packed, out_scales, total_groups);
    Q4_CHECK(cudaGetLastError());
}

void launch_mtp_draft_lm_head_int4_argmax(
    const __nv_bfloat16* x,
    const uint32_t* w_packed,
    const float* w_scales,
    int32_t* out_token_ids,
    void* workspace,
    size_t workspace_bytes,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    int num_sms) {
    if (m < 1 || m > static_cast<int>(kMtpMaxBatchSize)) {
        throw std::invalid_argument("launch_mtp_draft_lm_head_int4_argmax: m must be in [1, 16]");
    }
    if (n <= 0 || k != static_cast<int>(kHidden)) {
        throw std::invalid_argument("launch_mtp_draft_lm_head_int4_argmax: requires n > 0 and k == 2048");
    }
    if (x == nullptr || w_packed == nullptr || w_scales == nullptr || out_token_ids == nullptr) {
        throw std::invalid_argument("launch_mtp_draft_lm_head_int4_argmax: null device pointer");
    }
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_packed) & 31u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_scales) & 7u) != 0u) {
        throw std::invalid_argument(
            "launch_mtp_draft_lm_head_int4_argmax: x must be 16B-aligned, w_packed 32B-aligned, and w_scales 8B-aligned");
    }
    const int eff_num_sms = (num_sms > 0) ? num_sms : q4_get_device_sm_count();
    const size_t min_ws = mtp_draft_lm_head_int4_workspace_bytes(m, eff_num_sms);
    if (workspace == nullptr || workspace_bytes < min_ws) {
        throw std::invalid_argument("launch_mtp_draft_lm_head_int4_argmax: insufficient workspace");
    }

    const int max_blocks_4 = std::min(kMtpLmHeadArgmaxMaxBlocks, std::max(1, eff_num_sms) * 4);
    const int max_blocks_2 = std::max(1, std::min(max_blocks_4 / 2, std::max(1, eff_num_sms) * 2));

    int num_blocks = 1;
    if (m == 1) {
        constexpr int kWarps = 8;
        num_blocks = std::max(1, std::min(max_blocks_4, (n + kWarps * 2 - 1) / (kWarps * 2)));
    } else if (m <= 4) {
        constexpr int kWarps = 8;
        num_blocks = std::max(1, std::min(max_blocks_4, (n + kWarps - 1) / kWarps));
    } else if (m <= 8) {
        constexpr int kWarps = 8;
        num_blocks = std::max(1, std::min(max_blocks_2, (n + kWarps * 16 - 1) / (kWarps * 16)));
    } else {
        constexpr int kWarps = 16;
        num_blocks = std::max(1, std::min(max_blocks_2, (n + kWarps * 16 - 1) / (kWarps * 16)));
    }

    auto* base = static_cast<uint8_t*>(workspace);
    const size_t vals_bytes = mtp_align256(static_cast<size_t>(m) * num_blocks * sizeof(float));
    auto* partial_vals = reinterpret_cast<float*>(base);
    auto* partial_ids = reinterpret_cast<int32_t*>(base + vals_bytes);

    if (m == 1) {
        mtp_draft_lm_head_int4_argmax_stage1_b1_2row_kernel<8>
            <<<num_blocks, 256, 0, stream>>>(
                x, w_packed, w_scales, partial_vals, partial_ids, n);
    } else if (m == 2) {
        mtp_draft_lm_head_int4_argmax_stage1_ffma_v8_kernel<2, 8, 4>
            <<<num_blocks, 256, 0, stream>>>(
                x, w_packed, w_scales, partial_vals, partial_ids, m, n);
    } else if (m <= 4) {
        mtp_draft_lm_head_int4_argmax_stage1_ffma_v8_kernel<4, 8, 4>
            <<<num_blocks, 256, 0, stream>>>(
                x, w_packed, w_scales, partial_vals, partial_ids, m, n);
    } else if (m <= 8) {
        constexpr size_t kSmem8 = 16u * 8u * 32u * sizeof(uint2) + 8u * 8u * (sizeof(float) + sizeof(int32_t));
        mtp_draft_lm_head_int4_argmax_stage1_mma_v8_2grp_kernel<8, 8, 2>
            <<<num_blocks, 256, kSmem8, stream>>>(
                x, w_packed, w_scales, partial_vals, partial_ids, m, n);
    } else {
        constexpr size_t kSmem16 =
            2u * 16u * 8u * 32u * sizeof(uint2) + 16u * 16u * (sizeof(float) + sizeof(int32_t));
        static std::once_flag s_attr16;
        std::call_once(s_attr16, []() {
            (void)cudaFuncSetAttribute(
                mtp_draft_lm_head_int4_argmax_stage1_mma_v8_2grp_kernel<16, 16, 1>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem16);
        });
        mtp_draft_lm_head_int4_argmax_stage1_mma_v8_2grp_kernel<16, 16, 1>
            <<<num_blocks, 512, kSmem16, stream>>>(
                x, w_packed, w_scales, partial_vals, partial_ids, m, n);
    }
    Q4_CHECK(cudaGetLastError());

    mtp_draft_lm_head_int4_argmax_stage2_kernel<<<m, 128, 0, stream>>>(
        partial_vals, partial_ids, out_token_ids, num_blocks, n);
    Q4_CHECK(cudaGetLastError());
}

void mtp_draft_step(
    const MtpDraftStepParams& p,
    MtpDraftStepOutputs& out,
    const MtpWeights& weights,
    Arena& arena,
    cublasHandle_t blas,
    cudaStream_t stream) {
    const int M = p.total_tokens;
    const int B = p.num_seqs;
    if (M <= 0 || B <= 0) return;
    const int num_sms = (p.num_sms > 0) ? p.num_sms : q4_get_device_sm_count();

    const bool skip_topk = p.skip_topk || (p.share_topk_index && p.spec_step_idx > 0);
    if (skip_topk && p.shared_topk_indices == nullptr) {
        throw std::invalid_argument("mtp_draft_step: shared_topk_indices required when skip_topk=true");
    }

    auto scope = arena.scope();
    Q4_CHECK(cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    const bool dual = (p.aux_stream != nullptr && p.aux_blas != nullptr &&
                       p.moe_fork_event != nullptr && p.moe_join_event != nullptr);
    if (dual) {
        Q4_CHECK(cublasSetMathMode(p.aux_blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    }

    constexpr size_t kMtpAuxGemvWsBytes = size_t{4} << 20;
    constexpr size_t kMtpPrimGemvWsBytes = kMtpGemvWsBytes - kMtpAuxGemvWsBytes;
    uint8_t* gemv_ws_all = static_cast<uint8_t*>(arena.alloc_bytes(kMtpGemvWsBytes, kArenaAlignment));
    void* gemv_ws = gemv_ws_all;
    void* aux_gemv_ws = gemv_ws_all + kMtpPrimGemvWsBytes;

    // 1 + 2. Fused token embedding lookup + 1-pass 256-bit pre-FC norms + fc_embedding + fc_hidden.
    __nv_bfloat16* normed_e = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHidden);
    __nv_bfloat16* normed_h = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcDim);
    __nv_bfloat16* prev_block_out = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHidden);
    __nv_bfloat16* hc_hidden = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcDim);
    __nv_bfloat16* hc_next = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcDim);
    __nv_bfloat16* hc_norm = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcDim);
    __nv_bfloat16* hc_packed = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcPackedRows);
    __nv_bfloat16* hc_packed_next = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcPackedRows);
    __nv_bfloat16* hc_low_act = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcRank);
    __nv_bfloat16* hc_up_out = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcDim);
    __nv_bfloat16* block_in = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHidden);

    const bool can_fuse_pre_fc =
        (M >= 1 && M <= 4) &&
        mtp_ptr_aligned32(p.multi_hidden_in) &&
        mtp_ptr_aligned32(weights.pre_fc_norm_embedding()) &&
        mtp_ptr_aligned32(weights.pre_fc_norm_hidden()) &&
        mtp_ptr_aligned32(weights.fc_embedding()) &&
        mtp_ptr_aligned32(weights.fc_hidden()) &&
        ((p.inputs_embeds == nullptr && p.input_ids != nullptr &&
          p.shared_embed_tokens != nullptr && mtp_ptr_aligned32(p.shared_embed_tokens)) ||
         (p.inputs_embeds != nullptr && mtp_ptr_aligned32(p.inputs_embeds)));

    if (can_fuse_pre_fc) {
        if (p.inputs_embeds == nullptr) {
            launch_mtp_fused_pre_fc_smallm<true>(
                p.input_ids, p.shared_embed_tokens, p.multi_hidden_in,
                weights.pre_fc_norm_embedding(), weights.pre_fc_norm_hidden(),
                weights.fc_embedding(), weights.fc_hidden(),
                prev_block_out, hc_hidden, M, p.eps, stream);
        } else {
            launch_mtp_fused_pre_fc_smallm<false>(
                nullptr, p.inputs_embeds, p.multi_hidden_in,
                weights.pre_fc_norm_embedding(), weights.pre_fc_norm_hidden(),
                weights.fc_embedding(), weights.fc_hidden(),
                prev_block_out, hc_hidden, M, p.eps, stream);
        }
    } else {
        if (p.inputs_embeds == nullptr) {
            if (p.input_ids == nullptr || p.shared_embed_tokens == nullptr) {
                throw std::invalid_argument("mtp_draft_step: need inputs_embeds or (input_ids + shared_embed_tokens)");
            }
            if (mtp_ptr_aligned32(p.shared_embed_tokens) && mtp_ptr_aligned32(p.multi_hidden_in) &&
                mtp_ptr_aligned32(weights.pre_fc_norm_embedding()) &&
                mtp_ptr_aligned32(weights.pre_fc_norm_hidden()) &&
                mtp_ptr_aligned32(normed_e) && mtp_ptr_aligned32(normed_h)) {
                // 单核融合：查词嵌入表 + 256 位宽单遍归一化（省去单独查表启动与显存往返）。
                mtp_fuse_hidden_embed_v8_2048_8192_kernel<true><<<M, 256, 0, stream>>>(
                    p.input_ids, p.shared_embed_tokens, p.multi_hidden_in,
                    weights.pre_fc_norm_embedding(), weights.pre_fc_norm_hidden(),
                    normed_e, normed_h, p.eps);
                Q4_CHECK(cudaGetLastError());
            } else {
                __nv_bfloat16* looked_up = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHidden);
                mtp_embed_lookup_kernel<<<M, 256, 0, stream>>>(
                    p.input_ids, p.shared_embed_tokens, looked_up, static_cast<int>(kHidden));
                Q4_CHECK(cudaGetLastError());
                launch_mtp_pre_fc_norms_split(
                    looked_up, p.multi_hidden_in,
                    weights.pre_fc_norm_embedding(), weights.pre_fc_norm_hidden(),
                    normed_e, normed_h,
                    M, static_cast<int>(kHidden), static_cast<int>(kHcStreams), p.eps, stream);
            }
        } else {
            launch_mtp_pre_fc_norms_split(
                p.inputs_embeds, p.multi_hidden_in,
                weights.pre_fc_norm_embedding(), weights.pre_fc_norm_hidden(),
                normed_e, normed_h,
                M, static_cast<int>(kHidden), static_cast<int>(kHcStreams), p.eps, stream);
        }

        if (dual) {
            // Overlap independent fc_embedding [M, 2048] on aux_stream with fc_hidden [4*M, 2048] on primary.
            Q4_CHECK(cudaEventRecord(p.moe_fork_event, stream));
            Q4_CHECK(cudaStreamWaitEvent(p.aux_stream, p.moe_fork_event, 0));
            gemm_bf16(p.aux_blas, normed_e, weights.fc_embedding(), prev_block_out,
                      M, static_cast<int>(kHidden), static_cast<int>(kHidden),
                      aux_gemv_ws, kMtpAuxGemvWsBytes, p.aux_stream, num_sms);
            Q4_CHECK(cudaEventRecord(p.moe_join_event, p.aux_stream));
            gemm_bf16(blas, normed_h, weights.fc_hidden(), hc_hidden,
                      M * static_cast<int>(kHcStreams),
                      static_cast<int>(kHidden), static_cast<int>(kHidden),
                      gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);
            Q4_CHECK(cudaStreamWaitEvent(stream, p.moe_join_event, 0));
        } else {
            gemm_bf16(blas, normed_e, weights.fc_embedding(), prev_block_out,
                      M, static_cast<int>(kHidden), static_cast<int>(kHidden),
                      gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);
            gemm_bf16(blas, normed_h, weights.fc_hidden(), hc_hidden,
                      M * static_cast<int>(kHcStreams),
                      static_cast<int>(kHidden), static_cast<int>(kHidden),
                      gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);
        }
    }

    auto run_hc_mix = [&](const HcWeights& hc,
                          const __nv_bfloat16* routed,
                          const __nv_bfloat16* shared,
                          const __nv_bfloat16* shared_gate,
                          const __nv_bfloat16* inj,
                          int inj_stride,
                          __nv_bfloat16* dst_block_in) {
        if (M <= 8) {
            launch_hc_combine_norm_down_fused(
                hc_hidden, routed, shared, shared_gate, inj, hc.norm,
                hc.packed_down_inject, hc_next, hc_norm, hc_packed_next,
                M, static_cast<int>(kHcRank + kHcInjectRows),
                static_cast<int>(kHcDim), static_cast<int>(kHidden),
                static_cast<int>(kHidden), inj_stride,
                static_cast<int>(kHcDim), static_cast<int>(kHcDim),
                static_cast<int>(kHcPackedRows),
                static_cast<int>(kHidden), static_cast<int>(kHcStreams),
                /*weight_shared=*/false, p.eps, stream);
            std::swap(hc_hidden, hc_next);
            std::swap(hc_packed, hc_packed_next);
            launch_hc_silu_up_gate_mix_fused(
                hc_packed, hc.up, hc_norm, dst_block_in, M,
                static_cast<int>(kHcPackedRows), static_cast<int>(kHcDim),
                static_cast<int>(kHidden), static_cast<int>(kHidden),
                static_cast<int>(kHcStreams), static_cast<int>(kHcRank), stream);
            return;
        }
        launch_hc_combine_norm(
            hc_hidden, routed, shared, shared_gate, inj, hc.norm,
            hc_next, hc_norm,
            M, static_cast<int>(kHcDim), static_cast<int>(kHidden),
            static_cast<int>(kHidden), inj_stride,
            static_cast<int>(kHcDim), static_cast<int>(kHcDim),
            static_cast<int>(kHidden), static_cast<int>(kHcStreams),
            /*weight_shared=*/false, p.eps, stream);
        std::swap(hc_hidden, hc_next);

        gemm_bf16(blas, hc_norm, hc.packed_down_inject, hc_packed_next,
                  M, static_cast<int>(kHcPackedRows), static_cast<int>(kHcDim),
                  gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);
        std::swap(hc_packed, hc_packed_next);
        if (M <= 16) {
            launch_hc_silu_up_gate_mix_fused(
                hc_packed, hc.up, hc_norm, dst_block_in, M,
                static_cast<int>(kHcPackedRows), static_cast<int>(kHcDim),
                static_cast<int>(kHidden), static_cast<int>(kHidden),
                static_cast<int>(kHcStreams), static_cast<int>(kHcRank), stream);
        } else {
            launch_hc_silu(hc_packed, hc_low_act, M,
                           static_cast<int>(kHcPackedRows), static_cast<int>(kHcRank),
                           static_cast<int>(kHcRank), static_cast<int>(kHcStreams), stream);
            gemm_bf16(blas, hc_low_act, hc.up, hc_up_out,
                      M, static_cast<int>(kHcDim), static_cast<int>(kHcRank),
                      gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);
            launch_hc_gate_mix(hc_norm, hc_up_out, dst_block_in, M,
                               static_cast<int>(kHcDim), static_cast<int>(kHcDim),
                               static_cast<int>(kHidden),
                               static_cast<int>(kHidden), static_cast<int>(kHcStreams), stream);
        }
    };

    // 3. attn_hyper_connection.combine_and_mix with prev_injection = nullptr (unit weight).
    run_hc_mix(weights.attn_hc(), prev_block_out, nullptr, nullptr, nullptr, 0, block_in);
    const __nv_bfloat16* attn_inj = hc_packed + kHcRank;

    // 4. QSA self-attention (reuses qsa_prepare, conditional index_score+topk512, sparse_attn).
    __nv_bfloat16* qsa_qkv_idx_buf =
        arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kQsaQkvIdxRows);
    __nv_bfloat16* qsa_qkv = qsa_qkv_idx_buf;
    __nv_bfloat16* qsa_idx = qsa_qkv_idx_buf + static_cast<size_t>(M) * kQsaQkvRows;
    __nv_bfloat16* qsa_q_out = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * 4096u);
    __nv_bfloat16* qsa_gate_out = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * 4096u);
    uint8_t* qsa_iq_out = arena.alloc<uint8_t>(static_cast<size_t>(M) * 512u);
    __nv_bfloat16* qsa_attn_out = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * 4096u);
    __nv_bfloat16* attn_out = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHidden);
    __nv_bfloat16* qsa_dense_raw_k = arena.alloc<__nv_bfloat16>(static_cast<size_t>(B) * 512u);
    int64_t* qsa_dense_raw_pos = arena.alloc<int64_t>(static_cast<size_t>(B) * 12u);

    const QsaLayerWeights& qw = weights.qsa();
    if (M == 1) {
        // Single fused [9856, 2048] projection with zero split copy at M=1.
        gemm_bf16(blas, block_in, qw.qkv_idx_proj, qsa_qkv_idx_buf,
                  1, static_cast<int>(kQsaQkvIdxRows), static_cast<int>(kHidden),
                  gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);
    } else if (dual) {
        const __nv_bfloat16* w_idx = qw.qkv_idx_proj + kQsaQkvRows * kHidden;
        Q4_CHECK(cudaEventRecord(p.moe_fork_event, stream));
        Q4_CHECK(cudaStreamWaitEvent(p.aux_stream, p.moe_fork_event, 0));
        gemm_bf16(p.aux_blas, block_in, w_idx, qsa_idx,
                  M, static_cast<int>(kQsaIdxRows), static_cast<int>(kHidden),
                  aux_gemv_ws, kMtpAuxGemvWsBytes, p.aux_stream, num_sms);
        Q4_CHECK(cudaEventRecord(p.moe_join_event, p.aux_stream));
        gemm_bf16(blas, block_in, qw.qkv_idx_proj, qsa_qkv,
                  M, static_cast<int>(kQsaQkvRows), static_cast<int>(kHidden),
                  gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);
        Q4_CHECK(cudaStreamWaitEvent(stream, p.moe_join_event, 0));
    } else {
        gemm_bf16(blas, block_in, qw.qkv_idx_proj, qsa_qkv,
                  M, static_cast<int>(kQsaQkvRows), static_cast<int>(kHidden),
                  gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);
        gemm_bf16(blas, block_in, qw.qkv_idx_proj + kQsaQkvRows * kHidden, qsa_idx,
                  M, static_cast<int>(kQsaIdxRows), static_cast<int>(kHidden),
                  gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);
    }

    mtp_gather_raw_tail_kernel<<<B, 32, 0, stream>>>(
        p.qsa_raw_tail_k, p.qsa_raw_tail_pos, p.state_indices,
        qsa_dense_raw_k, qsa_dense_raw_pos, B, p.is_2d_mrope);
    Q4_CHECK(cudaGetLastError());

    QsaPrepareParams pp{};
    pp.qkv = qsa_qkv;
    pp.index_qk = qsa_idx;
    pp.positions = p.positions;
    pp.seq_ids = p.seq_ids;
    pp.cu_seqlens_q = p.cu_seqlens_q;
    pp.seq_lens = p.seq_lens;
    pp.block_table = p.block_table;
    pp.rope_table = p.rope_table;
    pp.q_norm_w = qw.q_norm;
    pp.k_norm_w = qw.k_norm;
    pp.iq_norm_w = qw.indexer_q_norm;
    pp.ik_norm_w = qw.indexer_k_norm;
    pp.q_out = qsa_q_out;
    pp.gate_out = qsa_gate_out;
    pp.iq_out = qsa_iq_out;
    pp.main_kv_cache = p.kv_main_cache;
    pp.index_k_cache = p.kv_index_cache;
    pp.raw_tail_k = qsa_dense_raw_k;
    pp.raw_tail_pos = p.is_2d_mrope ? qsa_dense_raw_pos : nullptr;
    pp.num_tokens = M;
    pp.num_seqs = B;
    pp.num_pages = p.num_kv_pages;
    pp.max_pages = p.max_pages;
    pp.max_context = static_cast<int>(kMaxLength);
    pp.max_groups_per_seq = p.is_decode ? 1 : std::max(1, (M + 3) / 4);
    pp.eps = p.eps;
    pp.is_2d_mrope = p.is_2d_mrope;
    qsa_prepare(pp, stream);

    mtp_scatter_raw_tail_kernel<<<B, 32, 0, stream>>>(
        qsa_dense_raw_k, qsa_dense_raw_pos, p.state_indices,
        p.qsa_raw_tail_k, p.qsa_raw_tail_pos, B, p.is_2d_mrope);
    Q4_CHECK(cudaGetLastError());

    int32_t* selected_blocks = p.shared_topk_indices;
    if (selected_blocks == nullptr) {
        selected_blocks = arena.alloc<int32_t>(static_cast<size_t>(M) * kMtpQsaTopKWidth);
    }

    if (!skip_topk) {
        const auto idx_plan = plan_mtp_qsa_index_chunks(B, M, p.max_visible_blocks);
        float* qsa_index_logits = reinterpret_cast<float*>(
            arena.alloc_bytes(idx_plan.buffer_bytes, kArenaAlignment));
        const int clamped_vis = static_cast<int>(std::clamp<size_t>(
            static_cast<size_t>(std::max(1, p.max_visible_blocks)), 1u, kMaxLength / 4u));
        for (int q_off = 0; q_off < M; q_off += idx_plan.chunk_size) {
            const int this_chunk = std::min(idx_plan.chunk_size, M - q_off);
            QsaIndexParams ip{};
            ip.iq = qsa_iq_out + static_cast<size_t>(q_off) * 512u;
            ip.index_k_cache = p.kv_index_cache;
            ip.block_table = p.block_table;
            ip.seq_ids = p.seq_ids + q_off;
            ip.visible_blocks = p.visible_blocks + q_off;
            ip.logits_workspace = qsa_index_logits;
            ip.selected_blocks = selected_blocks + static_cast<size_t>(q_off) * kMtpQsaTopKWidth;
            ip.num_queries = this_chunk;
            ip.num_seqs = B;
            ip.num_pages = p.num_kv_pages;
            ip.max_pages = p.max_pages;
            ip.max_visible_blocks = clamped_vis;
            ip.logits_stride = idx_plan.logits_stride;
            qsa_index_score(ip, stream);
            qsa_topk512(ip, stream);
        }
        if (p.shared_topk_positions != nullptr) {
            constexpr int kThreads = 256;
            mtp_record_topk_positions_kernel<<<(M + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                p.positions, p.shared_topk_positions, M);
            Q4_CHECK(cudaGetLastError());
        }
    } else if (p.visible_blocks != nullptr) {
        if (mtp_ptr_aligned32(selected_blocks)) {
            mtp_refresh_shared_topk_v8_kernel<<<M, 64, 0, stream>>>(
                p.visible_blocks, selected_blocks, M);
        } else {
            mtp_refresh_shared_topk_kernel<<<M, kMtpQsaTopKWidth, 0, stream>>>(
                p.visible_blocks, selected_blocks, M);
        }
        Q4_CHECK(cudaGetLastError());
    }

    const int split_k = p.is_decode ? mtp_qsa_split_k(M) : 1;
    float* partial_acc = nullptr;
    float* partial_m = nullptr;
    float* partial_l = nullptr;
    if (split_k > 1) {
        const size_t qhs = static_cast<size_t>(M) * 16u * static_cast<size_t>(split_k);
        partial_acc = arena.alloc<float>(qhs * 256u);
        partial_m = arena.alloc<float>(qhs);
        partial_l = arena.alloc<float>(qhs);
    }

    QsaAttnParams ap{};
    ap.q = qsa_q_out;
    ap.gate = qsa_gate_out;
    ap.main_kv_cache = p.kv_main_cache;
    ap.selected_blocks = selected_blocks;
    ap.block_table = p.block_table;
    ap.seq_ids = p.seq_ids;
    ap.positions = p.positions_i32;
    ap.out = qsa_attn_out;
    ap.partial_acc = partial_acc;
    ap.partial_m = partial_m;
    ap.partial_l = partial_l;
    ap.num_queries = M;
    ap.num_seqs = B;
    ap.num_pages = p.num_kv_pages;
    ap.max_pages = p.max_pages;
    ap.split_k = split_k;
    ap.sm_scale = p.sm_scale;
    if (p.is_decode) {
        qsa_sparse_attn_decode(ap, stream);
    } else {
        qsa_sparse_attn_prefill(ap, stream);
    }

    gemm_bf16(blas, qsa_attn_out, qw.o_proj, attn_out,
              M, static_cast<int>(kHidden), static_cast<int>(kQsaOCols),
              gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);

    // 5. mlp_hyper_connection.combine_and_mix.
    run_hc_mix(weights.mlp_hc(), attn_out, nullptr, nullptr, attn_inj,
               static_cast<int>(kHcPackedRows), block_in);
    const __nv_bfloat16* mlp_inj = hc_packed + kHcRank;

    // 6. 混合专家层（按字段连续存放的原生 FP8 路由专家 || 可选 BF16 共享专家）。
    __nv_bfloat16* moe_routed = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHidden);
    __nv_bfloat16* moe_shared = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHidden);
    __nv_bfloat16* moe_shared_gate = arena.alloc<__nv_bfloat16>(static_cast<size_t>(M));
    const auto moe_layout = mtp_plan_moe_workspace(M);
    void* moe_ws_mem = arena.alloc_bytes(moe_layout.total_bytes, kArenaAlignment);
    MoeWorkspace moe_ws = mtp_bind_moe_workspace(moe_ws_mem, moe_layout);

    const MlpWeights& mp = weights.mlp();
    MoeLayerWeights mw{};
    mw.router = mp.router;
    mw.shared_gate_up = mp.shared_expert_gate_up;
    mw.shared_down = mp.shared_expert_down;
    mw.shared_gate = mp.shared_expert_gate;
    mw.w13 = mp.experts.w13;
    mw.w13_scale_inv = mp.experts.w13_scale_inv;
    mw.w2 = mp.experts.w2;
    mw.w2_scale_inv = mp.experts.w2_scale_inv;

    MoeOutput mo{moe_routed, moe_shared, moe_shared_gate};
    moe_forward(blas, block_in, M, mw, moe_ws, mo, stream,
                /*record_margins=*/false,
                dual ? p.aux_stream : nullptr,
                dual ? p.aux_blas : nullptr,
                dual ? p.moe_fork_event : nullptr,
                dual ? p.moe_join_event : nullptr);

    // 7. mtp.hyper_connection_mixer (use_combine=False):
    //    - emits next_multi_hidden [T, 8192] (pre-final-mixer combined multi-stream)
    //    - emits sample_hidden     [T, 2048] (collapsed single-stream for shared LM head)
    const FinalHcWeights& fhc = weights.final_mixer();
    __nv_bfloat16* multi_out = out.next_multi_hidden != nullptr
                                   ? out.next_multi_hidden
                                   : arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHcDim);
    __nv_bfloat16* sample_out = out.sample_hidden != nullptr
                                    ? out.sample_hidden
                                    : arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kHidden);

    if (M <= 8) {
        launch_hc_combine_norm_down_fused(
            hc_hidden, moe_routed, moe_shared, moe_shared_gate, mlp_inj, fhc.norm,
            fhc.down, multi_out, hc_norm, hc_low_act,
            M, static_cast<int>(kHcRank),
            static_cast<int>(kHcDim), static_cast<int>(kHidden),
            static_cast<int>(kHidden), static_cast<int>(kHcPackedRows),
            static_cast<int>(kHcDim), static_cast<int>(kHcDim),
            static_cast<int>(kHcRank),
            static_cast<int>(kHidden), static_cast<int>(kHcStreams),
            /*weight_shared=*/false, p.eps, stream);
        launch_hc_silu_up_gate_mix_fused(
            hc_low_act, fhc.up, hc_norm, sample_out, M,
            static_cast<int>(kHcRank), static_cast<int>(kHcDim),
            static_cast<int>(kHidden), static_cast<int>(kHidden),
            static_cast<int>(kHcStreams), static_cast<int>(kHcRank), stream);
    } else {
        launch_hc_combine_norm(
            hc_hidden, moe_routed, moe_shared, moe_shared_gate, mlp_inj, fhc.norm,
            multi_out, hc_norm,
            M, static_cast<int>(kHcDim), static_cast<int>(kHidden),
            static_cast<int>(kHidden), static_cast<int>(kHcPackedRows),
            static_cast<int>(kHcDim), static_cast<int>(kHcDim),
            static_cast<int>(kHidden), static_cast<int>(kHcStreams),
            /*weight_shared=*/false, p.eps, stream);
        gemm_bf16(blas, hc_norm, fhc.down, hc_low_act,
                  M, static_cast<int>(kHcRank), static_cast<int>(kHcDim),
                  gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);
        if (M <= 16) {
            launch_hc_silu_up_gate_mix_fused(
                hc_low_act, fhc.up, hc_norm, sample_out, M,
                static_cast<int>(kHcRank), static_cast<int>(kHcDim),
                static_cast<int>(kHidden), static_cast<int>(kHidden),
                static_cast<int>(kHcStreams), static_cast<int>(kHcRank), stream);
        } else {
            launch_hc_silu(hc_low_act, hc_low_act, M,
                           static_cast<int>(kHcRank), static_cast<int>(kHcRank),
                           static_cast<int>(kHcRank), static_cast<int>(kHcStreams), stream);
            gemm_bf16(blas, hc_low_act, fhc.up, hc_up_out,
                      M, static_cast<int>(kHcDim), static_cast<int>(kHcRank),
                      gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);
            launch_hc_gate_mix(hc_norm, hc_up_out, sample_out, M,
                               static_cast<int>(kHcDim), static_cast<int>(kHcDim),
                               static_cast<int>(kHidden),
                               static_cast<int>(kHidden), static_cast<int>(kHcStreams), stream);
        }
    }

    // 8. Draft LM Head (optional if caller only consumes sample_hidden).
    // 贪心草稿且已提供量化权重时，优先使用草稿专用 4 位整数融合最大值核函数；
    // 否则回退到 BF16 共享输出头 shared_lm_head。
    const bool use_int4_draft_lm =
        p.draft_lm_head_int4 != nullptr &&
        p.draft_lm_head_scales != nullptr &&
        p.greedy &&
        out.out_logits == nullptr &&
        out.out_token_ids != nullptr &&
        M >= 1 &&
        M <= static_cast<int>(kMtpMaxBatchSize);
    if (use_int4_draft_lm) {
        const size_t lm_ws_bytes = mtp_draft_lm_head_int4_workspace_bytes(M, num_sms);
        void* lm_ws = arena.alloc_bytes(lm_ws_bytes, kArenaAlignment);
        launch_mtp_draft_lm_head_int4_argmax(
            sample_out, p.draft_lm_head_int4, p.draft_lm_head_scales,
            out.out_token_ids, lm_ws, lm_ws_bytes,
            M, static_cast<int>(kVocab), static_cast<int>(kHidden),
            stream, num_sms);
    } else if (p.shared_lm_head != nullptr && (out.out_logits != nullptr || out.out_token_ids != nullptr)) {
        if (M >= 1 && M <= static_cast<int>(kMtpMaxDraftSteps + 1u) && p.greedy &&
            out.out_logits == nullptr && out.out_token_ids != nullptr) {
            const int bf16_lm_sms = std::min(num_sms, kMtpLmHeadArgmaxMaxBlocks / 4);
            const size_t lm_ws_bytes =
                static_cast<size_t>(M) * kMtpLmHeadArgmaxMaxBlocks *
                    (sizeof(float) + sizeof(int32_t)) +
                512u;
            void* lm_ws = arena.alloc_bytes(lm_ws_bytes, kArenaAlignment);
            if (M == 1) {
                launch_lm_head_greedy_argmax(
                    sample_out, p.shared_lm_head, out.out_token_ids,
                    lm_ws, lm_ws_bytes, static_cast<int>(kVocab), static_cast<int>(kHidden),
                    stream, bf16_lm_sms);
            } else {
                launch_lm_head_greedy_argmax_batched(
                    sample_out, p.shared_lm_head, out.out_token_ids,
                    lm_ws, lm_ws_bytes, M, static_cast<int>(kVocab), static_cast<int>(kHidden),
                    stream, bf16_lm_sms);
            }
        } else {
            __nv_bfloat16* logits = out.out_logits != nullptr
                ? out.out_logits
                : arena.alloc<__nv_bfloat16>(static_cast<size_t>(M) * kVocab);
            gemm_bf16(blas, sample_out, p.shared_lm_head, logits,
                      M, static_cast<int>(kVocab), static_cast<int>(kHidden),
                      gemv_ws, kMtpPrimGemvWsBytes, stream, num_sms);
            if (out.out_token_ids != nullptr && p.greedy) {
                constexpr int kBlocksPerRow = 128;
                float* pvals = arena.alloc<float>(static_cast<size_t>(M) * kBlocksPerRow);
                int32_t* pids = arena.alloc<int32_t>(static_cast<size_t>(M) * kBlocksPerRow);
                launch_greedy_argmax_bf16(logits, out.out_token_ids, pvals, pids,
                                          M, static_cast<int>(kVocab), kBlocksPerRow, stream);
            }
        }
    }
}

void mtp_verify_drafts(const MtpVerifyParams& params, cudaStream_t stream) {
    if (params.batch_size <= 0) return;
    if (params.draft_len < 0 || params.draft_len > static_cast<int>(kMtpMaxDraftSteps)) {
        throw std::invalid_argument("mtp_verify_drafts: draft_len must be in [0, 5]");
    }
    if (params.vocab_size <= 0 || params.out_results == nullptr) {
        throw std::invalid_argument("mtp_verify_drafts: invalid vocab_size or null output");
    }
    if (params.greedy) {
        if ((params.draft_len > 0 && (params.draft_tokens == nullptr || params.target_tokens == nullptr)) ||
            params.bonus_tokens == nullptr) {
            throw std::invalid_argument("mtp_verify_drafts: missing greedy inputs");
        }
    } else {
        if ((params.draft_len > 0 && (params.draft_tokens == nullptr || params.target_probs == nullptr ||
                                      params.draft_probs == nullptr || params.accept_uniforms == nullptr ||
                                      params.resample_uniforms == nullptr)) ||
            (params.bonus_probs == nullptr && params.bonus_tokens == nullptr) ||
            (params.bonus_probs != nullptr && params.bonus_uniforms == nullptr)) {
            throw std::invalid_argument("mtp_verify_drafts: missing stochastic inputs");
        }
    }
    if (params.target_stride < 0 ||
        (params.target_stride > 0 && params.target_stride < params.batch_size)) {
        throw std::invalid_argument("mtp_verify_drafts: invalid target_stride");
    }
    if (params.greedy) {
        const int blocks = (params.batch_size + 31) / 32;
        mtp_verify_drafts_greedy_kernel<<<blocks, 32, 0, stream>>>(
            params.batch_size, params.draft_len, params.target_stride,
            params.draft_tokens, params.target_tokens, params.bonus_tokens,
            params.out_results);
    } else {
        mtp_verify_drafts_kernel<<<params.batch_size, 256, 0, stream>>>(
            params.draft_len, params.vocab_size, params.greedy, params.target_stride,
            params.draft_tokens, params.target_tokens, params.bonus_tokens,
            params.target_probs, params.draft_probs, params.bonus_probs,
            params.accept_uniforms, params.resample_uniforms, params.bonus_uniforms,
            params.out_results);
    }
    Q4_CHECK(cudaGetLastError());
}

void launch_mtp_draft_lm_head_int4_top2(
    const __nv_bfloat16* x,
    const uint32_t* w_packed,
    const float* w_scales,
    int32_t* out_token_ids,
    float* out_logits,
    void* workspace,
    size_t workspace_bytes,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    int num_sms) {
    if (m < 1 || m > 4) {
        throw std::invalid_argument("launch_mtp_draft_lm_head_int4_top2: m must be in [1, 4]");
    }
    if (n <= 0 || k != static_cast<int>(kHidden)) {
        throw std::invalid_argument("launch_mtp_draft_lm_head_int4_top2: requires n > 0 and k == 2048");
    }
    if (x == nullptr || w_packed == nullptr || w_scales == nullptr || out_token_ids == nullptr) {
        throw std::invalid_argument("launch_mtp_draft_lm_head_int4_top2: null device pointer");
    }
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_packed) & 31u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_scales) & 7u) != 0u) {
        throw std::invalid_argument(
            "launch_mtp_draft_lm_head_int4_top2: x must be 16B-aligned, w_packed 32B-aligned, and w_scales 8B-aligned");
    }
    const int eff_num_sms = (num_sms > 0) ? num_sms : q4_get_device_sm_count();
    const size_t min_ws = mtp_draft_lm_head_int4_top2_workspace_bytes(m, eff_num_sms);
    if (workspace == nullptr || workspace_bytes < min_ws ||
        (reinterpret_cast<uintptr_t>(workspace) & 7u) != 0u) {
        throw std::invalid_argument(
            "launch_mtp_draft_lm_head_int4_top2: workspace must be 8B-aligned with sufficient bytes");
    }

    const int max_blocks_4 = std::min(kMtpLmHeadArgmaxMaxBlocks, std::max(1, eff_num_sms) * 4);
    constexpr int kWarps = 8;
    const int num_blocks = (m == 1)
        ? std::max(1, std::min(max_blocks_4, (n + kWarps * 2 - 1) / (kWarps * 2)))
        : std::max(1, std::min(max_blocks_4, (n + kWarps - 1) / kWarps));

    auto* base = static_cast<uint8_t*>(workspace);
    const size_t vals_bytes = mtp_align256(static_cast<size_t>(m) * num_blocks * sizeof(float2));
    auto* partial_vals = reinterpret_cast<float2*>(base);
    auto* partial_ids = reinterpret_cast<int2*>(base + vals_bytes);

    if (m == 1) {
        mtp_draft_lm_head_int4_top2_stage1_b1_2row_kernel<8>
            <<<num_blocks, 256, 0, stream>>>(
                x, w_packed, w_scales, partial_vals, partial_ids, n);
    } else if (m == 2) {
        mtp_draft_lm_head_int4_top2_stage1_ffma_v8_kernel<2, 8, 4>
            <<<num_blocks, 256, 0, stream>>>(
                x, w_packed, w_scales, partial_vals, partial_ids, m, n);
    } else {
        mtp_draft_lm_head_int4_top2_stage1_ffma_v8_kernel<4, 8, 4>
            <<<num_blocks, 256, 0, stream>>>(
                x, w_packed, w_scales, partial_vals, partial_ids, m, n);
    }
    Q4_CHECK(cudaGetLastError());

    mtp_draft_lm_head_int4_top2_stage2_kernel<<<m, 128, 0, stream>>>(
        partial_vals, partial_ids, out_token_ids, out_logits, num_blocks, n);
    Q4_CHECK(cudaGetLastError());
}

void launch_mtp_verify_tree_2branch_greedy(
    const int32_t* draft_tokens_a,
    const int32_t* draft_tokens_b,
    const int32_t* target_tokens_a,
    const int32_t* target_tokens_b,
    MtpTree2BranchVerifyDeviceOutput* out_results,
    int batch_size,
    int draft_len,
    cudaStream_t stream,
    int target_stride) {
    if (batch_size <= 0) return;
    if (draft_len < 0 || draft_len > static_cast<int>(kMtpMaxDraftSteps)) {
        throw std::invalid_argument(
            "launch_mtp_verify_tree_2branch_greedy: draft_len must be in [0, 5]");
    }
    if (target_tokens_a == nullptr || target_tokens_b == nullptr || out_results == nullptr) {
        throw std::invalid_argument(
            "launch_mtp_verify_tree_2branch_greedy: null target or output pointer");
    }
    if (draft_len > 0 && (draft_tokens_a == nullptr || draft_tokens_b == nullptr)) {
        throw std::invalid_argument(
            "launch_mtp_verify_tree_2branch_greedy: null draft pointer for draft_len > 0");
    }
    if (target_stride < 0 || (target_stride > 0 && target_stride < batch_size)) {
        throw std::invalid_argument(
            "launch_mtp_verify_tree_2branch_greedy: invalid target_stride");
    }
    const int blocks = (batch_size + 31) / 32;
    mtp_verify_tree_2branch_greedy_kernel<<<blocks, 32, 0, stream>>>(
        draft_tokens_a, draft_tokens_b, target_tokens_a, target_tokens_b,
        out_results, batch_size, draft_len, target_stride);
    Q4_CHECK(cudaGetLastError());
}

void launch_mtp_verify_tree_2branch_stochastic(
    const float* topk_vals_a,
    const int32_t* topk_ids_a,
    const float* topk_vals_b,
    const int32_t* topk_ids_b,
    const int32_t* draft_tokens_a,
    const int32_t* draft_tokens_b,
    const float* draft_topk_probs_a,
    const float* draft_topk_probs_b,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* u_accept_a,
    const double* u_accept_b,
    const double* u_sample,
    MtpTree2BranchVerifyDeviceOutput* out_results,
    int batch_size,
    int draft_len,
    int k_max,
    int vocab_size,
    cudaStream_t stream,
    int batch_stride) {
    if (batch_size <= 0) return;
    if (draft_len < 0 || draft_len > static_cast<int>(kMtpMaxDraftSteps)) {
        throw std::invalid_argument(
            "launch_mtp_verify_tree_2branch_stochastic: draft_len must be in [0, 5]");
    }
    if (k_max <= 0 || k_max > kMtpTreeMaxTopK || vocab_size <= 0) {
        throw std::invalid_argument(
            "launch_mtp_verify_tree_2branch_stochastic: k_max must be in [1, 64] and vocab_size > 0");
    }
    if (topk_vals_a == nullptr || topk_ids_a == nullptr ||
        topk_vals_b == nullptr || topk_ids_b == nullptr ||
        temperatures == nullptr || top_ks == nullptr || top_ps == nullptr ||
        u_sample == nullptr || out_results == nullptr) {
        throw std::invalid_argument(
            "launch_mtp_verify_tree_2branch_stochastic: null required device pointer");
    }
    if (draft_len > 0 && (draft_tokens_a == nullptr || draft_tokens_b == nullptr ||
                          u_accept_a == nullptr || u_accept_b == nullptr)) {
        throw std::invalid_argument(
            "launch_mtp_verify_tree_2branch_stochastic: null draft or uniform pointer for draft_len > 0");
    }
    if (batch_stride < 0 || (batch_stride > 0 && batch_stride < batch_size)) {
        throw std::invalid_argument(
            "launch_mtp_verify_tree_2branch_stochastic: invalid batch_stride");
    }
    mtp_verify_tree_2branch_stochastic_kernel<<<batch_size, 32, 0, stream>>>(
        topk_vals_a, topk_ids_a, topk_vals_b, topk_ids_b,
        draft_tokens_a, draft_tokens_b, draft_topk_probs_a, draft_topk_probs_b,
        temperatures, top_ks, top_ps, u_accept_a, u_accept_b, u_sample,
        out_results, batch_size, draft_len, k_max, vocab_size, batch_stride);
    Q4_CHECK(cudaGetLastError());
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
