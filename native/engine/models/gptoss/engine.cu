#include "engine/models/gptoss/engine.hpp"

#include "engine/ops/gemm.hpp"
#include "engine/ops/moe_routing.hpp"
#include "engine/ops/mxfp4_moe.hpp"
#include "engine/ops/paged_gqa_attn.hpp"
#include "engine/ops/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/core/cuda_graph_cache.hpp"
#include "engine/core/cuda_raii.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

namespace detail {
namespace {
thread_local int32_t g_gptoss_mixed_prefill_max_kv_len_hint = 0;
} // namespace

void set_gptoss_mixed_prefill_max_kv_len_hint(int32_t max_kv_len) noexcept {
    g_gptoss_mixed_prefill_max_kv_len_hint = max_kv_len;
}

int32_t take_gptoss_mixed_prefill_max_kv_len_hint() noexcept {
    const int32_t v = g_gptoss_mixed_prefill_max_kv_len_hint;
    g_gptoss_mixed_prefill_max_kv_len_hint = 0;
    return v;
}
} // namespace detail

// ============================================================================
// Pure-CPU Helpers, Memory Planner, Stage Profiler Formatting & Validation
// ============================================================================

std::vector<size_t> effective_gptoss_cuda_graph_buckets(const GptOssEngineConfig& cfg) {
    if (!cfg.enable_cuda_graphs) {
        return {};
    }
    std::vector<size_t> out;
    out.reserve(cfg.cuda_graph_buckets.size());
    for (size_t b : cfg.cuda_graph_buckets) {
        if (b >= 1u && b <= cfg.max_batch_size) {
            out.push_back(b);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

const char* gptoss_stage_profile_name(GptOssStageProfileId id) noexcept {
    switch (id) {
        case GptOssStageProfileId::Embed: return "Embed";
        case GptOssStageProfileId::Norm: return "Norm";
        case GptOssStageProfileId::QKV: return "QKV";
        case GptOssStageProfileId::AttnSwa: return "AttnSwa";
        case GptOssStageProfileId::AttnGlobal: return "AttnGlobal";
        case GptOssStageProfileId::OProj: return "OProj";
        case GptOssStageProfileId::Router: return "Router";
        case GptOssStageProfileId::MoeMxfp4: return "MoeMxfp4";
        case GptOssStageProfileId::LmHead: return "LmHead";
        case GptOssStageProfileId::HostSync: return "HostSync";
        case GptOssStageProfileId::Count: break;
    }
    return "Unknown";
}

std::string format_gptoss_stage_profile_text(const GptOssStageProfileReport& rep) {
    return format_stage_profile_text(
        rep.profiled_steps,
        rep.total_measured_us,
        rep.stages,
        StageProfileTextOptions{"GptOss Stage Profile", /*tabular=*/false, 0u});
}

std::string format_gptoss_stage_profile_json(const GptOssStageProfileReport& rep) {
    return format_stage_profile_json(
        rep.enabled,
        rep.profiled_steps,
        rep.total_measured_us,
        rep.stages,
        StageProfileJsonOptions{
            /*stages_as_object=*/true,
            /*include_per_step_us=*/false,
            /*skip_zero_calls=*/false});
}

namespace {

inline constexpr size_t kGptOssGemmWorkspaceBytes = kLtMaxWorkspaceBytes; // 32 MiB
inline constexpr size_t kGptOssRouterGemmWsBytes = size_t{4} << 20;       // 4 MiB
inline constexpr int kGptOssMaxDecodeSplitK = 64;

inline constexpr size_t align256(size_t n) noexcept {
    return (n + 255u) & ~size_t{255u};
}

} // namespace

size_t compute_gptoss_min_scratch_bytes(
    size_t max_tokens,
    size_t max_batch,
    const GptOssRuntimeShape& shape) noexcept {
    const size_t M = std::max<size_t>(max_tokens, 16u);
    const size_t B = std::max<size_t>(max_batch, 1u);
    const size_t H = shape.hidden_size;
    const size_t I = shape.intermediate_size;
    const size_t V = shape.vocab_size;
    const size_t Q_dim = shape.num_q_heads * shape.head_dim;
    const size_t KV_dim = shape.num_kv_heads * shape.head_dim;
    const size_t QKV_dim = Q_dim + 2u * KV_dim;

    // Persistent activation buffers held across the layer loop.
    const size_t persistent_step =
        align256(M * H * sizeof(uint16_t)) * 3u +     // x_hidden, norm_buf, proj_out_buf
        align256(M * sizeof(int32_t));                // tok_swa_slots

    // Attention branch peak (scoped per layer; memory reclaimed before MoE).
    const size_t decode_sk_ws = gqa_decode_workspace_bytes(
        static_cast<int>(B),
        static_cast<int>(shape.num_q_heads),
        static_cast<int>(shape.head_dim),
        kGptOssMaxDecodeSplitK);
    const size_t attn_branch =
        align256(M * QKV_dim * sizeof(uint16_t)) +    // qkv_buf
        align256(M * Q_dim * sizeof(uint16_t)) * 2u + // q_buf + attn_out_buf
        align256(M * KV_dim * sizeof(uint16_t)) * 2u + // k_chunk_buf + v_chunk_buf (SWA prefill)
        align256(kGptOssGemmWorkspaceBytes) +         // cuBLASLt / BF16 GEMM workspace
        align256(decode_sk_ws);                       // Global decode Split-K partials

    // MXFP4 MoE branch peak (scoped per layer; reuses attention scratch memory).
    // Include M <= 64 FP32 partial-sum peak so small-M decode never exceeds large-M BF16 sizing.
    const size_t small_m = std::min<size_t>(M, static_cast<size_t>(kMxfp4MoeFp32PartialMaxTokens));
    const size_t moe_ws_large = mxfp4_moe_workspace_bytes(
        static_cast<int>(M),
        static_cast<int>(shape.top_k),
        static_cast<int>(H),
        static_cast<int>(I),
        static_cast<int>(shape.num_experts));
    const size_t moe_ws_small = mxfp4_moe_workspace_bytes(
        static_cast<int>(small_m),
        static_cast<int>(shape.top_k),
        static_cast<int>(H),
        static_cast<int>(I),
        static_cast<int>(shape.num_experts));
    const size_t router_ws = moe_router_workspace_bytes(
        static_cast<int>(M),
        static_cast<int>(shape.num_experts),
        kGptOssRouterGemmWsBytes);
    const size_t moe_branch =
        align256(M * shape.top_k * sizeof(int32_t)) + // topk_ids
        align256(M * shape.top_k * sizeof(float)) +   // topk_weights
        align256(router_ws) +
        align256(std::max(moe_ws_large, moe_ws_small));

    // Final norm gather + LM head + optional full-vocab sampler workspace.
    const int argmax_chunk = static_cast<int>(std::min<size_t>(B, kLmHeadArgmaxMaxBatchM));
    const int topk_chunk = static_cast<int>(std::min<size_t>(B, kLmHeadMaxBatchM));
    const size_t argmax_ws = plan_lm_head_argmax(
        static_cast<int>(V), static_cast<int>(H), kSm120DefaultSms, argmax_chunk)
        .total_workspace_bytes;
    const size_t topk_ws = plan_lm_head_topk(
        static_cast<int>(V), static_cast<int>(H), kGptOssDecodeTopK, topk_chunk, kSm120DefaultSms)
        .total_workspace_bytes;
    const size_t sampler_ws = plan_sampler_workspace(
        static_cast<int>(V), kSamplerBlocksPerRow).total_bytes;
    const size_t lm_branch =
        align256(B * H * sizeof(uint16_t)) * 2u +     // emit_buf + emit_norm_buf
        align256(std::max({argmax_ws, topk_ws, kGptOssGemmWorkspaceBytes})) +
        align256(sampler_ws);

    const size_t peak = persistent_step + std::max({attn_branch, moe_branch, lm_branch});
    return std::max(kGptOssDefaultScratchBytes, align256(peak + (size_t{16} << 20)));
}

GptOssEngineMemoryPlan plan_gptoss_engine_memory(const GptOssEngineConfig& cfg) {
    GptOssEngineMemoryPlan p{};
    p.vram_capacity_bytes =
        cfg.vram_capacity_bytes > 0u ? cfg.vram_capacity_bytes : kGptOssSm120VramBytes;

    p.weights = gptoss::plan_gptoss_weight_budget(cfg.shape);
    p.weight_vram_bytes = p.weights.raw_checkpoint_bytes;
    p.bf16_weights_vram_bytes = p.weights.bf16_pool_bytes;
    p.mxfp4_weights_vram_bytes = p.weights.mxfp4_pool_bytes;
    p.weights_total_vram_bytes = p.weights.total_vram_bytes;

    p.max_kv_pages = std::max<size_t>(cfg.max_kv_pages, 2u);
    p.kv_page_bytes = gptoss_global_kv_page_bytes(cfg.shape);
    p.global_kv_pool_bytes = p.max_kv_pages * p.kv_page_bytes;

    p.max_swa_slots = std::max<size_t>(cfg.max_swa_slots, cfg.max_batch_size + 2u);
    p.swa_slot_bytes = gptoss_swa_slot_bytes(cfg.shape);
    p.swa_ring_pool_bytes = p.max_swa_slots * p.swa_slot_bytes;

    p.min_scratch_bytes =
        compute_gptoss_min_scratch_bytes(cfg.max_batched_tokens, cfg.max_batch_size, cfg.shape);
    p.scratch_arena_bytes = (cfg.scratch_bytes > 0u)
                                ? std::max(cfg.scratch_bytes, p.min_scratch_bytes)
                                : p.min_scratch_bytes;

    if (cfg.enable_cuda_graphs) {
        const auto buckets = effective_gptoss_cuda_graph_buckets(cfg);
        const size_t max_p = std::min(p.max_kv_pages, gptoss_max_pages_per_seq(cfg.shape));
        p.cuda_graph_io_bytes =
            align256((5u + max_p) * std::max<size_t>(cfg.max_batch_size, 1u) * sizeof(int32_t)) +
            (size_t{2} << 20);
        p.cuda_graph_driver_overhead_bytes = buckets.size() * (size_t{8} << 20);
        p.cuda_graphs_total_bytes = p.cuda_graph_io_bytes + p.cuda_graph_driver_overhead_bytes;
    }

    p.total_vram_bytes = p.weights_total_vram_bytes +
                         p.global_kv_pool_bytes +
                         p.swa_ring_pool_bytes +
                         p.scratch_arena_bytes +
                         p.cuda_graphs_total_bytes;

    p.fits_vram = p.total_vram_bytes <= p.vram_capacity_bytes;
    if (p.total_vram_bytes <= p.vram_capacity_bytes) {
        p.headroom_bytes = static_cast<int64_t>(p.vram_capacity_bytes - p.total_vram_bytes);
    } else {
        p.headroom_bytes = -static_cast<int64_t>(p.total_vram_bytes - p.vram_capacity_bytes);
    }

    p.pages_for_128k_single_seq = gptoss_max_pages_per_seq(cfg.shape);
    p.supports_128k_single_seq = p.max_kv_pages >= p.pages_for_128k_single_seq;
    return p;
}

GptOssKvAutoSizeResult resolve_gptoss_auto_kv_pages(
    const GptOssEngineConfig& cfg,
    size_t device_total_vram_bytes,
    size_t device_free_vram_bytes,
    double gpu_memory_utilization,
    bool explicit_kv_cap,
    size_t runtime_reserve_bytes) {
    GptOssKvAutoSizeResult res{};
    res.device_total_vram_bytes = device_total_vram_bytes;
    res.device_free_vram_bytes = device_free_vram_bytes;
    res.per_page_bytes = gptoss_global_kv_page_bytes(cfg.shape);

    if (!std::isfinite(gpu_memory_utilization) ||
        gpu_memory_utilization < 0.10 ||
        gpu_memory_utilization > 0.98) {
        res.error = "gpu_memory_utilization must be in [0.10, 0.98]";
        return res;
    }

    GptOssEngineConfig probe = cfg;
    probe.max_kv_pages = 2u;
    const GptOssEngineMemoryPlan base_plan = plan_gptoss_engine_memory(probe);
    const size_t fixed_non_kv =
        base_plan.total_vram_bytes - base_plan.global_kv_pool_bytes;
    res.fixed_non_kv_bytes = fixed_non_kv;

    const size_t target_total = static_cast<size_t>(
        static_cast<double>(device_total_vram_bytes) * gpu_memory_utilization);
    const size_t other_used =
        device_total_vram_bytes > device_free_vram_bytes
            ? (device_total_vram_bytes - device_free_vram_bytes)
            : 0u;
    const size_t cap_by_util =
        target_total > (other_used + runtime_reserve_bytes)
            ? (target_total - other_used - runtime_reserve_bytes)
            : 0u;
    const size_t cap_by_free =
        device_free_vram_bytes > runtime_reserve_bytes
            ? (device_free_vram_bytes - runtime_reserve_bytes)
            : 0u;
    const size_t budget = std::min(cap_by_util, cap_by_free);

    if (budget <= fixed_non_kv || res.per_page_bytes == 0u) {
        res.error = "insufficient VRAM headroom for gpt-oss auto KV cache sizing";
        return res;
    }

    size_t pages = (budget - fixed_non_kv) / res.per_page_bytes;
    if (explicit_kv_cap && cfg.max_kv_pages > 0u && pages > cfg.max_kv_pages) {
        pages = cfg.max_kv_pages;
        res.capped_by_explicit = true;
    }
    if (pages < 2u) {
        res.error = "auto KV cache sizing yielded < 2 pages";
        return res;
    }
    res.ok = true;
    res.resolved_max_kv_pages = pages;
    res.kv_cache_bytes = pages * res.per_page_bytes;
    return res;
}

GptOssDryRunStats dry_run_gptoss_step(const GptOssEngineConfig& cfg,
                                      std::span<const int32_t> prompt_ids,
                                      size_t gen_tokens) {
    GptOssDryRunStats st{};
    st.memory_plan = plan_gptoss_engine_memory(cfg);
    st.prompt_tokens = prompt_ids.size();
    st.gen_tokens = gen_tokens;
    const size_t chunk = std::max<size_t>(cfg.max_batched_tokens, 64u);
    st.prefill_steps = (prompt_ids.size() + chunk - 1u) / chunk;
    st.decode_steps = gen_tokens;
    if (cfg.enable_cuda_graphs) {
        st.cuda_graph_launches = gen_tokens;
        st.eager_launches = st.prefill_steps;
    } else {
        st.cuda_graph_launches = 0u;
        st.eager_launches = st.prefill_steps + gen_tokens;
    }
    return st;
}

bool validate_gptoss_forward_inputs(const GptOssForwardInputs& in, std::string* err) {
    auto fail = [&](const char* msg) -> bool {
        if (err != nullptr) *err = msg;
        return false;
    };
    if (in.num_seqs <= 0) return fail("num_seqs must be > 0");
    if (in.total_tokens <= 0) return fail("total_tokens must be > 0");
    if (in.max_pages <= 0) return fail("max_pages must be > 0");
    if (in.token_ids == nullptr) return fail("token_ids must be non-null");
    if (in.positions == nullptr) return fail("positions must be non-null");
    if (in.seq_ids == nullptr) return fail("seq_ids must be non-null");
    if (in.swa_slot_ids == nullptr) return fail("swa_slot_ids must be non-null");
    if (in.seq_lens == nullptr) return fail("seq_lens must be non-null");
    if (in.block_table == nullptr) return fail("block_table must be non-null");
    if (in.num_decode_seqs < 0 || in.num_prefill_seqs < 0) {
        return fail("num_decode_seqs and num_prefill_seqs must be >= 0");
    }
    if (in.num_decode_seqs > 0 && in.num_prefill_seqs > 0) {
        if (in.num_decode_seqs + in.num_prefill_seqs != in.num_seqs) {
            return fail("mixed batch: num_decode_seqs + num_prefill_seqs != num_seqs");
        }
        if (in.prefill_cu_seqlens_q == nullptr) {
            return fail("mixed batch: prefill_cu_seqlens_q must be non-null");
        }
    }
    if (in.max_prefill_q_len != 0) {
        const int prefill_tokens = in.total_tokens - in.num_decode_seqs;
        const int prefill_seqs = in.num_seqs - in.num_decode_seqs;
        if (in.max_prefill_q_len < 0 || in.max_prefill_q_len > prefill_tokens ||
            static_cast<int64_t>(in.max_prefill_q_len) * prefill_seqs < prefill_tokens) {
            return fail("max_prefill_q_len is inconsistent with the packed prefill batch");
        }
    }
    return true;
}

// ============================================================================
// CUDA / SM120 GptOssEngine Implementation
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

namespace {

// Zero-spill vectorized BF16 token embedding lookup (STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0).
__global__ void gptoss_embed_gather_bf16_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ out,
    int32_t total_tokens,
    int32_t hidden_vec8,
    int32_t vocab_size) {
    const int row = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= total_tokens || col >= hidden_vec8) return;
    int32_t tok = token_ids[row];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const size_t stride = static_cast<size_t>(hidden_vec8) * 8u;
    const uint4* src_v = reinterpret_cast<const uint4*>(
        embed_table + static_cast<size_t>(tok) * stride);
    uint4* dst_v = reinterpret_cast<uint4*>(
        out + static_cast<size_t>(row) * stride);
    dst_v[col] = src_v[col];
}

// Per-token SWA ring slot gather for ragged prefill and mixed batches.
__global__ void gptoss_gather_tok_swa_slots_kernel(
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ swa_slot_ids,
    int32_t* __restrict__ out_tok_swa_slots,
    int32_t total_tokens) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < total_tokens) {
        const int32_t s = seq_ids[idx];
        out_tok_swa_slots[idx] = swa_slot_ids[s];
    }
}

// Vectorized row gather for emitting only the last (or selected) token per sequence into final norm + lm_head.
__global__ void gptoss_gather_emit_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ emit_indices,
    const int32_t* __restrict__ cu_seqlens_q,
    __nv_bfloat16* __restrict__ dst,
    int32_t num_emit,
    int32_t hidden_vec8) {
    const int row = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= num_emit || col >= hidden_vec8) return;
    const int32_t src_row = (emit_indices != nullptr)
                                ? emit_indices[row]
                                : (cu_seqlens_q[row + 1] - 1);
    const size_t stride = static_cast<size_t>(hidden_vec8) * 8u;
    const uint4* src_v = reinterpret_cast<const uint4*>(
        src + static_cast<size_t>(src_row) * stride);
    uint4* dst_v = reinterpret_cast<uint4*>(
        dst + static_cast<size_t>(row) * stride);
    dst_v[col] = src_v[col];
}

using GptOssStageProfiler =
    CudaStageProfiler<GptOssStageProfileId, &gptoss_stage_profile_name, 512>;
using GptOssStageGuard = GptOssStageProfiler::ScopedStage;

enum class GptOssForwardMode : uint8_t {
    Prefill = 0,
    Decode = 1,
    Mixed = 2,
};

bool shape_matches_weights(const GptOssRuntimeShape& a,
                           const GptOssRuntimeShape& b) noexcept {
    return a.num_layers == b.num_layers &&
           a.num_experts == b.num_experts &&
           a.top_k == b.top_k &&
           a.hidden_size == b.hidden_size &&
           a.intermediate_size == b.intermediate_size &&
           a.vocab_size == b.vocab_size &&
           a.num_q_heads == b.num_q_heads &&
           a.num_kv_heads == b.num_kv_heads &&
           a.head_dim == b.head_dim;
}

} // namespace

struct GptOssEngine::Impl {
    GptOssEngineConfig cfg;
    GptOssEngineMemoryPlan plan;
    ColdStartProfile cold_start;
    int num_sms = kSm120DefaultSms;
    float rope_concentration = 1.0f;

    // Device weights, precomputed RoPE table, temporary scratch arena, persistent KV pools,
    // and fixed-address Graph I/O storage. Declared BEFORE streams/cuBLAS/graphs so C++
    // reverse-order destruction destroys graphs, profiler events, cuBLAS handle, and streams
    // BEFORE freeing device memory.
    gptoss::GptOssWeights weights;
    CudaDeviceBuffer<float> yarn_inv_freq_dev;
    std::unique_ptr<Arena> arena;

    CudaDeviceBuffer<std::byte> swa_kv_pool;
    CudaDeviceBuffer<std::byte> global_kv_pool;
    CudaDeviceBuffer<int32_t> iota_seq_ids_dev;

    struct DecodeIoStorage {
        CudaDeviceBuffer<int32_t> input_slab;
        CudaDeviceBuffer<int32_t> out_token_ids;
        CudaDeviceBuffer<float> out_topk_vals;
        CudaDeviceBuffer<int32_t> out_topk_ids;
    } decode_io_storage;
    GptOssDecodeGraphIO decode_io{};

    // Streams, sync event, cuBLAS handle, and stage profiler.
    CudaStream stream;
    CudaStream transfer_stream;
    CudaEvent transfer_sync_event;
    CublasHandle blas;
    GptOssStageProfiler profiler;

    // Lazy per-bucket CUDA Graph executable cache (destroyed first).
    CudaGraphCache<uint64_t> decode_graphs;

    void sync_streams_noexcept() noexcept {
        if (stream) (void)cudaStreamSynchronize(stream.get());
        if (transfer_stream) (void)cudaStreamSynchronize(transfer_stream.get());
    }

    explicit Impl(GptOssEngineConfig c) : cfg(std::move(c)) {
        try {
            initialize();
        } catch (...) {
            sync_streams_noexcept();
            throw;
        }
    }

    ~Impl() noexcept { sync_streams_noexcept(); }

    void initialize() {
        StartupTimer total_timer;
        if ((cfg.shape.hidden_size % 32u) != 0u ||
            (cfg.shape.intermediate_size % 32u) != 0u ||
            cfg.shape.head_dim != GptOssConfig::kHeadDim ||
            cfg.shape.num_layers == 0u ||
            (cfg.shape.num_layers % 2u) != 0u) {
            throw std::invalid_argument("GptOssEngine: unsupported GptOssRuntimeShape geometry");
        }

        plan = plan_gptoss_engine_memory(cfg);

        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            int sms = 0;
            if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                sms > 0) {
                num_sms = sms;
            }
        }

        stream = CudaStream::create(cudaStreamNonBlocking);
        transfer_stream = CudaStream::create(cudaStreamNonBlocking);
        transfer_sync_event = CudaEvent::create(cudaEventDisableTiming);
        blas = CublasHandle::create();
        blas.bind(stream.get());

        // 1. Load gpt-oss BF16 + MXFP4 weights into two contiguous 256B-aligned GPU pools.
        gptoss::GptOssLoadOptions lo{};
        lo.shape = cfg.shape;
        weights = gptoss::load_gptoss_weights(cfg.model_dir, lo);
        cold_start.index_scan_ms = weights.stats.index_scan_ms;
        cold_start.weights_h2d_ms = weights.stats.h2d_ms;
        cold_start.loaded_weight_bytes = weights.stats.total_bytes;

        // 2. Upload precomputed YaRN RoPE inverse frequency table [head_dim / 2] FP32.
        StartupTimer pool_timer;
        const gptoss::GptOssYarnRopeTable yarn = gptoss::compute_gptoss_yarn_rope();
        rope_concentration = yarn.concentration;
        yarn_inv_freq_dev.allocate(yarn.inv_freq.size());
        Q4_CHECK(cudaMemcpyAsync(
            yarn_inv_freq_dev.get(),
            yarn.inv_freq.data(),
            yarn_inv_freq_dev.bytes(),
            cudaMemcpyHostToDevice,
            stream.get()));

        // 3. Allocate persistent KV pools, scratch arena, and fixed Graph I/O slabs.
        allocate_runtime_storage();
        cold_start.pool_alloc_ms = pool_timer.elapsed_ms();

        // 4. Deterministic strict-FP32 cuBLASLt heuristic pre-warm (zero live GPU timing).
        StartupTimer warm_timer;
        const int H = static_cast<int>(cfg.shape.hidden_size);
        const int Q_dim = static_cast<int>(cfg.shape.num_q_heads * cfg.shape.head_dim);
        const int QKV_dim = Q_dim + 2 * static_cast<int>(cfg.shape.num_kv_heads * cfg.shape.head_dim);
        const int E = static_cast<int>(cfg.shape.num_experts);
        for (int wm : {8, 16, 24, 32, 48, 64, 128, 256, 512}) {
            (void)warmup_gemm_bf16_lt(wm, QKV_dim, H, kGptOssGemmWorkspaceBytes, stream.get());
            (void)warmup_gemm_bf16_lt(wm, H, Q_dim, kGptOssGemmWorkspaceBytes, stream.get());
        }
        // Pre-warm the strict-FP32-output cublasGemmEx path used by the router for M > 128 so
        // its one-time cubin initialization does not land inside the first prefill request.
        if (weights.is_loaded() && !weights.layers.empty() && blas.get() != nullptr && arena != nullptr) {
            constexpr int kWarmM = 256;
            auto warm_scope = arena->scope();
            __nv_bfloat16* x_warm = arena->alloc<__nv_bfloat16>(static_cast<size_t>(kWarmM) * H);
            float* y_warm = arena->alloc<float>(static_cast<size_t>(kWarmM) * E);
            Q4_CHECK(cudaMemsetAsync(
                x_warm, 0, static_cast<size_t>(kWarmM) * H * sizeof(__nv_bfloat16), stream.get()));
            Q4_CHECK(cublasSetStream(blas.get(), stream.get()));
            Q4_CHECK(cublasSetMathMode(blas.get(), CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
            constexpr float alpha = 1.0f;
            constexpr float beta = 0.0f;
            Q4_CHECK(cublasGemmEx(
                blas.get(),
                CUBLAS_OP_T, CUBLAS_OP_N,
                E, kWarmM, H,
                &alpha,
                weights.layers[0].router_weight, CUDA_R_16BF, H,
                x_warm, CUDA_R_16BF, H,
                &beta,
                y_warm, CUDA_R_32F, E,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT));
        }
        stream.synchronize();
        cold_start.warmup_ms = warm_timer.elapsed_ms();
        cold_start.total_ms = total_timer.elapsed_ms();

        if (cfg.enable_stage_profile) {
            profiler.set_enabled(true);
        }
    }

    void allocate_runtime_storage() {
        arena = std::make_unique<Arena>(plan.scratch_arena_bytes);
        swa_kv_pool.allocate(plan.swa_ring_pool_bytes);
        Q4_CHECK(cudaMemsetAsync(swa_kv_pool.get(), 0, swa_kv_pool.bytes(), stream.get()));
        global_kv_pool.allocate(plan.global_kv_pool_bytes);
        Q4_CHECK(cudaMemsetAsync(global_kv_pool.get(), 0, global_kv_pool.bytes(), stream.get()));

        const size_t max_b = std::max<size_t>(cfg.max_batch_size, 1u);
        std::vector<int32_t> host_iota(max_b);
        for (size_t i = 0; i < max_b; ++i) {
            host_iota[i] = static_cast<int32_t>(i);
        }
        iota_seq_ids_dev.allocate(max_b);
        Q4_CHECK(cudaMemcpyAsync(iota_seq_ids_dev.get(), host_iota.data(),
                                 iota_seq_ids_dev.bytes(), cudaMemcpyHostToDevice, stream.get()));

        const size_t max_p = std::min(plan.max_kv_pages, gptoss_max_pages_per_seq(cfg.shape));
        allocate_fixed_io_slabs(max_b, max_p);
    }

    void allocate_fixed_io_slabs(size_t max_b, size_t max_p) {
        decode_io.max_batch = max_b;
        decode_io.max_pages = max_p;
        decode_io_storage.input_slab.allocate((5u + max_p) * max_b);
        decode_io.input_slab = decode_io_storage.input_slab.get();
        decode_io.token_ids = decode_io.input_slab;
        decode_io.positions = decode_io.token_ids + max_b;
        decode_io.seq_ids = decode_io.positions + max_b;
        decode_io.swa_slot_ids = decode_io.seq_ids + max_b;
        decode_io.seq_lens = decode_io.swa_slot_ids + max_b;
        decode_io.block_table = decode_io.seq_lens + max_b;

        decode_io_storage.out_token_ids.allocate(max_b);
        decode_io.out_token_ids = decode_io_storage.out_token_ids.get();
        decode_io_storage.out_topk_vals.allocate(max_b * static_cast<size_t>(kGptOssDecodeTopK));
        decode_io.out_topk_vals = decode_io_storage.out_topk_vals.get();
        decode_io_storage.out_topk_ids.allocate(max_b * static_cast<size_t>(kGptOssDecodeTopK));
        decode_io.out_topk_ids = decode_io_storage.out_topk_ids.get();

        Q4_CHECK(cudaMemsetAsync(decode_io.input_slab, 0,
                                 decode_io_storage.input_slab.bytes(), stream.get()));

        // Seed distinct SWA slots, iota seq_ids, and seq_lens=1 so warmup and graph capture
        // execute with valid, race-free metadata.
        std::vector<int32_t> iota(max_b);
        std::vector<int32_t> swa_slots(max_b);
        std::vector<int32_t> ones(max_b, 1);
        for (size_t i = 0; i < max_b; ++i) {
            iota[i] = static_cast<int32_t>(i);
            swa_slots[i] = static_cast<int32_t>(i % plan.max_swa_slots);
        }
        Q4_CHECK(cudaMemcpyAsync(decode_io.seq_ids, iota.data(),
                                 max_b * sizeof(int32_t), cudaMemcpyHostToDevice, stream.get()));
        Q4_CHECK(cudaMemcpyAsync(decode_io.swa_slot_ids, swa_slots.data(),
                                 max_b * sizeof(int32_t), cudaMemcpyHostToDevice, stream.get()));
        Q4_CHECK(cudaMemcpyAsync(decode_io.seq_lens, ones.data(),
                                 max_b * sizeof(int32_t), cudaMemcpyHostToDevice, stream.get()));
    }

    void run_layers(const GptOssForwardInputs& in,
                    GptOssForwardMode mode,
                    nv_bfloat16* logits_out,
                    int32_t* token_ids_out,
                    float* topk_vals_out,
                    int32_t* topk_ids_out,
                    int top_k,
                    cudaStream_t s,
                    int32_t prefill_max_kv_len_hint = 0) {
        const auto& sh = cfg.shape;
        const int M = in.total_tokens;
        const int B = in.num_seqs;
        const int H = static_cast<int>(sh.hidden_size);
        const int I = static_cast<int>(sh.intermediate_size);
        const int V = static_cast<int>(sh.vocab_size);
        const int E = static_cast<int>(sh.num_experts);
        const int K_top = static_cast<int>(sh.top_k);
        const int num_q_heads = static_cast<int>(sh.num_q_heads);
        const int num_kv_heads = static_cast<int>(sh.num_kv_heads);
        const int head_dim = static_cast<int>(sh.head_dim);
        const int Q_dim = num_q_heads * head_dim;
        const int KV_dim = num_kv_heads * head_dim;
        const int QKV_dim = Q_dim + 2 * KV_dim;
        const int num_swa_layers = static_cast<int>(gptoss_num_swa_layers(sh));
        const int num_global_layers = static_cast<int>(gptoss_num_global_layers(sh));
        const int swa_ring_cap = static_cast<int>(gptoss_swa_ring_capacity(sh));
        const int sliding_win = static_cast<int>(sh.sliding_window);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const int hidden_vec8 = H / 8;
        const int num_emit = (in.num_emit_seqs >= 0) ? in.num_emit_seqs : B;
        const bool fuse_final_norm =
            (mode == GptOssForwardMode::Decode) &&
            (num_emit > 0) &&
            (num_emit == M) &&
            (in.emit_token_indices == nullptr);

        auto scope = arena->scope();

        // Core activation buffers valid across all transformer layers.
        __nv_bfloat16* x_hidden = arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * H);
        __nv_bfloat16* norm_buf = arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * H);
        __nv_bfloat16* proj_out_buf = arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * H);

        // Per-token SWA slot IDs (for SWA qkv_prep).
        // In pure decode (M == B, seq_ids[i] == i), in.swa_slot_ids is already per-token.
        const int32_t* tok_swa_slots = in.swa_slot_ids;
        if (mode != GptOssForwardMode::Decode) {
            int32_t* tmp_slots = arena->alloc<int32_t>(static_cast<size_t>(M));
            const int threads = 256;
            const int blocks = (M + threads - 1) / threads;
            gptoss_gather_tok_swa_slots_kernel<<<blocks, threads, 0, s>>>(
                in.seq_ids, in.swa_slot_ids, tmp_slots, M);
            Q4_CHECK_CUDA_LAUNCH();
            tok_swa_slots = tmp_slots;
        }

        // Step 0: BF16 token embedding gather -> layer 0 input_layernorm.
        {
            GptOssStageGuard g(profiler, GptOssStageProfileId::Embed, s);
            const dim3 block(256, 1, 1);
            const dim3 grid((hidden_vec8 + 255) / 256, static_cast<unsigned>(M), 1);
            gptoss_embed_gather_bf16_kernel<<<grid, block, 0, s>>>(
                in.token_ids, weights.embed_tokens, x_hidden, M, hidden_vec8, V);
            Q4_CHECK_CUDA_LAUNCH();
        }

        {
            GptOssStageGuard g(profiler, GptOssStageProfileId::Norm, s);
            GqaRmsNormParams in0_norm{};
            in0_norm.x = x_hidden;
            in0_norm.weight = weights.layers[0].input_layernorm;
            in0_norm.out = norm_buf;
            in0_norm.num_tokens = M;
            in0_norm.hidden_size = H;
            in0_norm.eps = sh.rms_norm_eps;
            in0_norm.add_unit_offset = false;
            in0_norm.pdl_wait = false;
            in0_norm.pdl_trigger = true;
            launch_gqa_rmsnorm(in0_norm, s);
        }

        // Alternating SWA-128 (even layers) / Full-128K (odd layers) transformer loop.
        for (size_t layer_idx = 0; layer_idx < sh.num_layers; ++layer_idx) {
            const gptoss::GptOssLayerWeights& L = weights.layers[layer_idx];
            const bool is_swa = gptoss_is_swa_layer(layer_idx, sh.num_layers);

            // ---- Attention Block (scoped so MoE reuses the exact same scratch memory) ----
            {
                auto attn_scope = arena->scope();
                __nv_bfloat16* qkv_buf =
                    arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * QKV_dim);
                __nv_bfloat16* q_buf =
                    arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * Q_dim);
                __nv_bfloat16* attn_out_buf =
                    arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * Q_dim);
                void* gemm_ws = arena->alloc_bytes(kGptOssGemmWorkspaceBytes);

                // QKV projection: x_norm [M, H] @ qkv_weight [QKV_dim, H]^T -> [M, QKV_dim]
                {
                    GptOssStageGuard g(profiler, GptOssStageProfileId::QKV, s);
                    gemm_bf16_pdl(blas.get(), norm_buf, L.qkv_weight, qkv_buf,
                                  M, QKV_dim, H,
                                  gemm_ws, kGptOssGemmWorkspaceBytes, s,
                                  /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
                }

                // QKV Prep (bias + YaRN RoPE + KV write) + Attention (+ SWA tail commit for prefill).
                {
                    GptOssStageGuard g(profiler,
                                       is_swa ? GptOssStageProfileId::AttnSwa
                                              : GptOssStageProfileId::AttnGlobal,
                                       s);

                    const SwaRingKvView swa_view = is_swa
                        ? SwaRingKvView::make_combined(
                              swa_kv_pool.get(),
                              num_swa_layers,
                              static_cast<int32_t>(gptoss_swa_layer_index(layer_idx, sh.num_layers)),
                              swa_ring_cap,
                              num_kv_heads,
                              head_dim)
                        : SwaRingKvView{};

                    const PagedBf16KvView global_view = !is_swa
                        ? PagedBf16KvView::make_combined(
                              global_kv_pool.get(),
                              in.block_table,
                              in.max_pages,
                              num_global_layers,
                              static_cast<int32_t>(gptoss_global_layer_index(layer_idx, sh.num_layers)),
                              static_cast<int32_t>(kGptOssPageTokens),
                              num_kv_heads,
                              head_dim)
                        : PagedBf16KvView{};

                    auto make_base_prep = [&]() -> GqaQkvPrepParams {
                        GqaQkvPrepParams prep{};
                        prep.qkv_row_stride = QKV_dim;
                        prep.num_q_heads = num_q_heads;
                        prep.num_kv_heads = num_kv_heads;
                        prep.head_dim = head_dim;
                        prep.qk_norm_kind = GqaQkNormKind::None;
                        prep.qk_norm_eps = sh.rms_norm_eps;
                        prep.qk_norm_unit_offset = false;
                        prep.q_post_norm_scale = 1.0f;
                        prep.k_post_norm_scale = 1.0f;
                        prep.apply_rope = true;
                        prep.rope_theta = static_cast<float>(GptOssConfig::kRopeTheta);
                        prep.rope_layout = GqaRopeLayout::HalfSplit;
                        prep.qkv_bias = L.qkv_bias;
                        prep.rope_inv_freq = yarn_inv_freq_dev.get();
                        prep.rope_concentration = rope_concentration;
                        prep.kv_mode =
                            is_swa ? GqaKvMode::LocalSwaBf16 : GqaKvMode::GlobalPagedBf16;
                        prep.swa_kv = swa_view;
                        prep.paged_bf16_kv = global_view;
                        prep.pdl_wait = true;
                        prep.pdl_trigger = true;
                        return prep;
                    };

                    if (mode == GptOssForwardMode::Decode) {
                        GqaQkvPrepParams prep = make_base_prep();
                        prep.qkv_in = qkv_buf;
                        prep.q_out = q_buf;
                        prep.positions = in.positions;
                        prep.slot_ids = is_swa ? tok_swa_slots : in.seq_ids;
                        prep.num_tokens = M;
                        launch_gqa_qkv_prep(prep, s);

                        void* sk_ws = nullptr;
                        size_t sk_ws_bytes = 0;
                        int32_t max_sk = 1;
                        if (!is_swa) {
                            max_sk = kGptOssMaxDecodeSplitK;
                            sk_ws_bytes = gqa_decode_workspace_bytes(B, num_q_heads, head_dim, max_sk);
                            if (sk_ws_bytes > 0u) {
                                sk_ws = arena->alloc_bytes(sk_ws_bytes);
                            }
                        }

                        GqaDecodeParams dec{};
                        dec.q = q_buf;
                        dec.gate = nullptr;
                        dec.out = attn_out_buf;
                        dec.slot_ids = is_swa ? in.swa_slot_ids : iota_seq_ids_dev.get();
                        dec.kv_lens = in.seq_lens;
                        dec.workspace = sk_ws;
                        dec.workspace_bytes = sk_ws_bytes;
                        dec.batch_size = B;
                        dec.tokens_per_seq = 1;
                        dec.max_kv_len_hint = in.max_kv_len;
                        dec.max_split_k = max_sk;
                        dec.gate_row_stride = 0;
                        dec.num_q_heads = num_q_heads;
                        dec.num_kv_heads = num_kv_heads;
                        dec.head_dim = head_dim;
                        dec.attn_scale = attn_scale;
                        dec.sliding_window = is_swa ? sliding_win : 0;
                        dec.gate_act = GqaGateActivation::None;
                        dec.kv_mode = prep.kv_mode;
                        dec.swa_kv = swa_view;
                        dec.paged_bf16_kv = global_view;
                        dec.attn_sinks = L.attn_sinks;
                        dec.pdl_wait = true;
                        dec.pdl_trigger = true;
                        launch_gqa_decode(dec, s);
                    } else if (mode == GptOssForwardMode::Prefill) {
                        __nv_bfloat16* k_chunk_buf = is_swa
                            ? arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * KV_dim)
                            : nullptr;
                        __nv_bfloat16* v_chunk_buf = is_swa
                            ? arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * KV_dim)
                            : nullptr;

                        GqaQkvPrepParams prep = make_base_prep();
                        prep.qkv_in = qkv_buf;
                        prep.q_out = q_buf;
                        prep.positions = in.positions;
                        prep.slot_ids = is_swa ? tok_swa_slots : in.seq_ids;
                        prep.num_tokens = M;
                        prep.k_chunk_out = k_chunk_buf;
                        prep.v_chunk_out = v_chunk_buf;
                        launch_gqa_qkv_prep(prep, s);

                        GqaPrefillParams pf{};
                        pf.q = q_buf;
                        pf.gate = nullptr;
                        pf.out = attn_out_buf;
                        pf.cu_q_seqlens = in.cu_seqlens_q;
                        pf.seq_slot_ids = is_swa ? in.swa_slot_ids : iota_seq_ids_dev.get();
                        pf.seq_kv_lens = in.seq_lens;
                        pf.num_seqs = B;
                        pf.max_q_len = M;
                        pf.grid_max_q_len = in.max_prefill_q_len;
                        pf.gate_row_stride = 0;
                        pf.num_q_heads = num_q_heads;
                        pf.num_kv_heads = num_kv_heads;
                        pf.head_dim = head_dim;
                        pf.attn_scale = attn_scale;
                        pf.sliding_window = is_swa ? sliding_win : 0;
                        pf.gate_act = GqaGateActivation::None;
                        pf.kv_mode = prep.kv_mode;
                        pf.swa_kv = swa_view;
                        pf.paged_bf16_kv = global_view;
                        pf.workspace = gemm_ws;
                        pf.workspace_bytes = kGptOssGemmWorkspaceBytes;
                        pf.max_kv_len_hint = in.max_kv_len;
                        pf.attn_sinks = L.attn_sinks;
                        pf.k_chunk = k_chunk_buf;
                        pf.v_chunk = v_chunk_buf;
                        pf.pdl_wait = true;
                        pf.pdl_trigger = true;
                        launch_gqa_prefill(pf, s);

                        if (is_swa) {
                            GqaSwaRingCommitTailParams commit{};
                            commit.k_chunk = k_chunk_buf;
                            commit.v_chunk = v_chunk_buf;
                            commit.cu_q_seqlens = in.cu_seqlens_q;
                            commit.seq_slot_ids = in.swa_slot_ids;
                            commit.seq_kv_lens = in.seq_lens;
                            commit.num_seqs = B;
                            commit.swa_kv = swa_view;
                            commit.pdl_wait = true;
                            commit.pdl_trigger = true;
                            launch_gqa_swa_ring_commit_tail(commit, s);
                        }
                    } else {
                        // Unified Mixed Prefill + Decode:
                        // Decode lanes occupy [0, B_d) (tokens [0, B_d)),
                        // Prefill lanes occupy [B_d, B) (tokens [B_d, M)).
                        const int B_d = in.num_decode_seqs;
                        const int B_p = in.num_prefill_seqs;
                        const int M_p = M - B_d;

                        if (is_swa) {
                            __nv_bfloat16* k_chunk_buf =
                                arena->alloc<__nv_bfloat16>(static_cast<size_t>(M_p) * KV_dim);
                            __nv_bfloat16* v_chunk_buf =
                                arena->alloc<__nv_bfloat16>(static_cast<size_t>(M_p) * KV_dim);

                            // 1) Decode SWA prep + decode attention over [0, B_d).
                            GqaQkvPrepParams prep_d = make_base_prep();
                            prep_d.qkv_in = qkv_buf;
                            prep_d.q_out = q_buf;
                            prep_d.positions = in.positions;
                            prep_d.slot_ids = tok_swa_slots;
                            prep_d.num_tokens = B_d;
                            launch_gqa_qkv_prep(prep_d, s);

                            GqaDecodeParams dec{};
                            dec.q = q_buf;
                            dec.gate = nullptr;
                            dec.out = attn_out_buf;
                            dec.slot_ids = in.swa_slot_ids;
                            dec.kv_lens = in.seq_lens;
                            dec.workspace = nullptr;
                            dec.workspace_bytes = 0;
                            dec.batch_size = B_d;
                            dec.tokens_per_seq = 1;
                            dec.max_kv_len_hint = in.max_kv_len;
                            dec.max_split_k = 1;
                            dec.gate_row_stride = 0;
                            dec.num_q_heads = num_q_heads;
                            dec.num_kv_heads = num_kv_heads;
                            dec.head_dim = head_dim;
                            dec.attn_scale = attn_scale;
                            dec.sliding_window = sliding_win;
                            dec.gate_act = GqaGateActivation::None;
                            dec.kv_mode = GqaKvMode::LocalSwaBf16;
                            dec.swa_kv = swa_view;
                            dec.attn_sinks = L.attn_sinks;
                            dec.pdl_wait = true;
                            dec.pdl_trigger = true;
                            launch_gqa_decode(dec, s);

                            // 2) Prefill SWA prep (contiguous chunk K/V) + prefill attention + tail commit.
                            GqaQkvPrepParams prep_p = make_base_prep();
                            prep_p.qkv_in = qkv_buf + static_cast<size_t>(B_d) * QKV_dim;
                            prep_p.q_out = q_buf + static_cast<size_t>(B_d) * Q_dim;
                            prep_p.positions = in.positions + B_d;
                            prep_p.slot_ids = tok_swa_slots + B_d;
                            prep_p.num_tokens = M_p;
                            prep_p.k_chunk_out = k_chunk_buf;
                            prep_p.v_chunk_out = v_chunk_buf;
                            launch_gqa_qkv_prep(prep_p, s);

                            GqaPrefillParams pf{};
                            pf.q = q_buf + static_cast<size_t>(B_d) * Q_dim;
                            pf.gate = nullptr;
                            pf.out = attn_out_buf + static_cast<size_t>(B_d) * Q_dim;
                            pf.cu_q_seqlens = in.prefill_cu_seqlens_q;
                            pf.seq_slot_ids = in.swa_slot_ids + B_d;
                            pf.seq_kv_lens = in.seq_lens + B_d;
                            pf.num_seqs = B_p;
                            pf.max_q_len = M_p;
                            pf.grid_max_q_len = in.max_prefill_q_len;
                            pf.gate_row_stride = 0;
                            pf.num_q_heads = num_q_heads;
                            pf.num_kv_heads = num_kv_heads;
                            pf.head_dim = head_dim;
                            pf.attn_scale = attn_scale;
                            pf.sliding_window = sliding_win;
                            pf.gate_act = GqaGateActivation::None;
                            pf.kv_mode = GqaKvMode::LocalSwaBf16;
                            pf.swa_kv = swa_view;
                            pf.workspace = gemm_ws;
                            pf.workspace_bytes = kGptOssGemmWorkspaceBytes;
                            pf.max_kv_len_hint = (prefill_max_kv_len_hint > 0)
                                                     ? prefill_max_kv_len_hint
                                                     : in.max_kv_len;
                            pf.attn_sinks = L.attn_sinks;
                            pf.k_chunk = k_chunk_buf;
                            pf.v_chunk = v_chunk_buf;
                            pf.pdl_wait = true;
                            pf.pdl_trigger = true;
                            launch_gqa_prefill(pf, s);

                            GqaSwaRingCommitTailParams commit{};
                            commit.k_chunk = k_chunk_buf;
                            commit.v_chunk = v_chunk_buf;
                            commit.cu_q_seqlens = in.prefill_cu_seqlens_q;
                            commit.seq_slot_ids = in.swa_slot_ids + B_d;
                            commit.seq_kv_lens = in.seq_lens + B_d;
                            commit.num_seqs = B_p;
                            commit.swa_kv = swa_view;
                            commit.pdl_wait = true;
                            commit.pdl_trigger = true;
                            launch_gqa_swa_ring_commit_tail(commit, s);
                        } else {
                            // Global layer: single prep for all M tokens into paged KV pool.
                            GqaQkvPrepParams prep = make_base_prep();
                            prep.qkv_in = qkv_buf;
                            prep.q_out = q_buf;
                            prep.positions = in.positions;
                            prep.slot_ids = in.seq_ids;
                            prep.num_tokens = M;
                            launch_gqa_qkv_prep(prep, s);

                            // Decode attention over [0, B_d) with Split-K workspace.
                            const size_t sk_ws_bytes = gqa_decode_workspace_bytes(
                                B_d, num_q_heads, head_dim, kGptOssMaxDecodeSplitK);
                            void* sk_ws = (sk_ws_bytes > 0u) ? arena->alloc_bytes(sk_ws_bytes) : nullptr;

                            GqaDecodeParams dec{};
                            dec.q = q_buf;
                            dec.gate = nullptr;
                            dec.out = attn_out_buf;
                            dec.slot_ids = iota_seq_ids_dev.get();
                            dec.kv_lens = in.seq_lens;
                            dec.workspace = sk_ws;
                            dec.workspace_bytes = sk_ws_bytes;
                            dec.batch_size = B_d;
                            dec.tokens_per_seq = 1;
                            dec.max_kv_len_hint = in.max_kv_len;
                            dec.max_split_k = kGptOssMaxDecodeSplitK;
                            dec.gate_row_stride = 0;
                            dec.num_q_heads = num_q_heads;
                            dec.num_kv_heads = num_kv_heads;
                            dec.head_dim = head_dim;
                            dec.attn_scale = attn_scale;
                            dec.sliding_window = 0;
                            dec.gate_act = GqaGateActivation::None;
                            dec.kv_mode = GqaKvMode::GlobalPagedBf16;
                            dec.paged_bf16_kv = global_view;
                            dec.attn_sinks = L.attn_sinks;
                            dec.pdl_wait = true;
                            dec.pdl_trigger = true;
                            launch_gqa_decode(dec, s);

                            // Prefill attention over [B_d, B) with offset page table.
                            PagedBf16KvView pf_global_view = global_view;
                            pf_global_view.page_table =
                                in.block_table + static_cast<size_t>(B_d) * in.max_pages;

                            GqaPrefillParams pf{};
                            pf.q = q_buf + static_cast<size_t>(B_d) * Q_dim;
                            pf.gate = nullptr;
                            pf.out = attn_out_buf + static_cast<size_t>(B_d) * Q_dim;
                            pf.cu_q_seqlens = in.prefill_cu_seqlens_q;
                            pf.seq_slot_ids = iota_seq_ids_dev.get();
                            pf.seq_kv_lens = in.seq_lens + B_d;
                            pf.num_seqs = B_p;
                            pf.max_q_len = M_p;
                            pf.grid_max_q_len = in.max_prefill_q_len;
                            pf.gate_row_stride = 0;
                            pf.num_q_heads = num_q_heads;
                            pf.num_kv_heads = num_kv_heads;
                            pf.head_dim = head_dim;
                            pf.attn_scale = attn_scale;
                            pf.sliding_window = 0;
                            pf.gate_act = GqaGateActivation::None;
                            pf.kv_mode = GqaKvMode::GlobalPagedBf16;
                            pf.paged_bf16_kv = pf_global_view;
                            pf.workspace = gemm_ws;
                            pf.workspace_bytes = kGptOssGemmWorkspaceBytes;
                            pf.max_kv_len_hint = (prefill_max_kv_len_hint > 0)
                                                     ? prefill_max_kv_len_hint
                                                     : in.max_kv_len;
                            pf.attn_sinks = L.attn_sinks;
                            pf.pdl_wait = true;
                            pf.pdl_trigger = true;
                            launch_gqa_prefill(pf, s);
                        }
                    }
                }

                // O projection: attn_out [M, Q_dim] @ o_weight [H, Q_dim]^T -> [M, H]
                {
                    GptOssStageGuard g(profiler, GptOssStageProfileId::OProj, s);
                    gemm_bf16_pdl(blas.get(), attn_out_buf, L.o_weight, proj_out_buf,
                                  M, H, Q_dim,
                                  gemm_ws, kGptOssGemmWorkspaceBytes, s,
                                  /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
                }
            } // attn_scope closes -> QKV/Q/Attn/chunk/Split-K scratch reclaimed!

            // Fused residual add + o_bias + post_attention_layernorm:
            //   x_hidden += proj_out_buf + L.o_bias
            //   norm_buf = rmsnorm(x_hidden, L.post_attention_layernorm, eps)
            {
                GptOssStageGuard g(profiler, GptOssStageProfileId::Norm, s);
                GqaResidualRmsNormParams rn{};
                rn.x_inout = x_hidden;
                rn.y_in = proj_out_buf;
                rn.y_bias = L.o_bias;
                rn.weight = L.post_attention_layernorm;
                rn.norm_out = norm_buf;
                rn.num_tokens = M;
                rn.hidden_size = H;
                rn.eps = sh.rms_norm_eps;
                rn.add_unit_offset = false;
                rn.pdl_wait = true;
                rn.pdl_trigger = true;
                launch_gqa_residual_add_rmsnorm(rn, s);
            }

            // ---- MoE Block (Router TopKThenSoftmax + MXFP4 OaiClampedSwiGLU fused into x_hidden) ----
            {
                auto moe_scope = arena->scope();
                int32_t* topk_ids = arena->alloc<int32_t>(static_cast<size_t>(M) * K_top);
                float* topk_weights = arena->alloc<float>(static_cast<size_t>(M) * K_top);

                // Router: Top-K over (x_norm @ router_weight^T + router_bias), then FP32 softmax over Top-K.
                {
                    GptOssStageGuard g(profiler, GptOssStageProfileId::Router, s);
                    const size_t r_ws_bytes =
                        moe_router_workspace_bytes(M, E, kGptOssRouterGemmWsBytes);
                    void* r_ws = arena->alloc_bytes(r_ws_bytes);

                    MoeRouterParams rp{};
                    rp.x = norm_buf;
                    rp.weight = L.router_weight;
                    rp.bias = L.router_bias;
                    rp.e_score_correction_bias = nullptr;
                    rp.topk_ids = topk_ids;
                    rp.topk_weights = topk_weights;
                    rp.num_tokens = M;
                    rp.hidden_size = H;
                    rp.num_experts = E;
                    rp.top_k = K_top;
                    rp.kind = MoeRoutingKind::TopKThenSoftmax;
                    rp.norm_topk_prob = true;
                    rp.routed_scaling_factor = 1.0f;
                    rp.workspace = r_ws;
                    rp.workspace_bytes = r_ws_bytes;
                    rp.pdl_wait = true;
                    rp.pdl_trigger = true;
                    launch_moe_router_topk(blas.get(), rp, s);
                }

                // MXFP4 MoE with interleaved gate/up, OpenAI clamped SwiGLU, fused residual add
                // into x_hidden, and fused post-RMSNorm into norm_buf for the next layer (or
                // final_norm in ungathered Decode).
                {
                    GptOssStageGuard g(profiler, GptOssStageProfileId::MoeMxfp4, s);
                    const size_t moe_ws_bytes = mxfp4_moe_workspace_bytes(M, K_top, H, I, E);
                    void* moe_ws = arena->alloc_bytes(moe_ws_bytes);

                    Mxfp4MoeParams mp{};
                    mp.x_bf16 = norm_buf;
                    mp.out_or_residual_bf16 = x_hidden;
                    mp.fuse_residual_add = true;
                    mp.topk_ids = topk_ids;
                    mp.topk_weights = topk_weights;
                    mp.weights.gate_up_blocks = L.gate_up_blocks;
                    mp.weights.gate_up_scales = L.gate_up_scales;
                    mp.weights.gate_up_bias = L.gate_up_bias;
                    mp.weights.down_blocks = L.down_blocks;
                    mp.weights.down_scales = L.down_scales;
                    mp.weights.down_bias = L.down_bias;
                    mp.weights.num_experts = E;
                    mp.weights.hidden_size = H;
                    mp.weights.intermediate_size = I;
                    mp.num_tokens = M;
                    mp.top_k = K_top;
                    mp.glu_kind = Mxfp4GluKind::OaiClampedSwiGLU;
                    mp.gate_up_layout = Mxfp4GateUpLayout::Interleaved;
                    mp.swiglu_alpha = sh.swiglu_alpha;
                    mp.swiglu_limit = sh.swiglu_limit;
                    mp.up_offset = 1.0f;
                    mp.workspace = moe_ws;
                    mp.workspace_bytes = moe_ws_bytes;
                    mp.pdl_wait = true;
                    mp.pdl_trigger = true;
                    if (layer_idx + 1u < sh.num_layers) {
                        mp.post_rmsnorm_weight = weights.layers[layer_idx + 1u].input_layernorm;
                        mp.post_rmsnorm_out = norm_buf;
                        mp.post_rmsnorm_eps = sh.rms_norm_eps;
                        mp.post_rmsnorm_add_unit_offset = false;
                    } else if (fuse_final_norm) {
                        mp.post_rmsnorm_weight = weights.final_norm;
                        mp.post_rmsnorm_out = norm_buf;
                        mp.post_rmsnorm_eps = sh.rms_norm_eps;
                        mp.post_rmsnorm_add_unit_offset = false;
                    }
                    launch_mxfp4_moe(mp, s);
                }
            } // moe_scope closes -> router & MXFP4 MoE scratch reclaimed!
        } // end transformer layer loop

        // Final step: optional row gather + final_norm (unless fused into the last MoE layer) + LM head.
        if (num_emit <= 0) {
            return;
        }

        auto lm_scope = arena->scope();
        const __nv_bfloat16* norm_in = x_hidden;
        __nv_bfloat16* lm_in = norm_buf;

        if (mode != GptOssForwardMode::Decode &&
            (in.emit_token_indices != nullptr || num_emit != M)) {
            __nv_bfloat16* emit_buf =
                arena->alloc<__nv_bfloat16>(static_cast<size_t>(num_emit) * H);
            const dim3 block(256, 1, 1);
            const dim3 grid((hidden_vec8 + 255) / 256, static_cast<unsigned>(num_emit), 1);
            gptoss_gather_emit_rows_bf16_kernel<<<grid, block, 0, s>>>(
                x_hidden, in.emit_token_indices, in.cu_seqlens_q, emit_buf, num_emit, hidden_vec8);
            Q4_CHECK_CUDA_LAUNCH();
            norm_in = emit_buf;
            lm_in = arena->alloc<__nv_bfloat16>(static_cast<size_t>(num_emit) * H);
        }

        if (!fuse_final_norm) {
            GptOssStageGuard g(profiler, GptOssStageProfileId::Norm, s);
            GqaRmsNormParams fn{};
            fn.x = norm_in;
            fn.weight = weights.final_norm;
            fn.out = lm_in;
            fn.num_tokens = num_emit;
            fn.hidden_size = H;
            fn.eps = sh.rms_norm_eps;
            fn.add_unit_offset = false;
            fn.pdl_wait = true;
            fn.pdl_trigger = true;
            launch_gqa_rmsnorm(fn, s);
        }

        {
            GptOssStageGuard g(profiler, GptOssStageProfileId::LmHead, s);
            if (topk_vals_out != nullptr && topk_ids_out != nullptr) {
                const int eff_k = std::clamp(top_k, 1, kLmHeadMaxTopK);
                const int chunk_cap = std::min(num_emit, kLmHeadMaxBatchM);
                const size_t ws_bytes = plan_lm_head_topk(V, H, eff_k, chunk_cap, num_sms)
                                            .total_workspace_bytes;
                void* lm_ws = arena->alloc_bytes(ws_bytes);
                for (int off = 0; off < num_emit; off += kLmHeadMaxBatchM) {
                    const int cnt = std::min(num_emit - off, kLmHeadMaxBatchM);
                    launch_lm_head_topk_bf16_batched(
                        lm_in + static_cast<size_t>(off) * H,
                        weights.lm_head,
                        topk_vals_out + static_cast<size_t>(off) * eff_k,
                        topk_ids_out + static_cast<size_t>(off) * eff_k,
                        lm_ws, ws_bytes,
                        cnt, V, H, eff_k, s, num_sms);
                }
            } else if (logits_out == nullptr && token_ids_out != nullptr) {
                // Fused BF16 LM head + greedy argmax (zero [M, vocab] logits DRAM).
                const int chunk_cap = std::min(num_emit, kLmHeadArgmaxMaxBatchM);
                const size_t ws_bytes = plan_lm_head_argmax(V, H, num_sms, chunk_cap)
                                            .total_workspace_bytes;
                void* lm_ws = arena->alloc_bytes(ws_bytes);
                for (int off = 0; off < num_emit; off += kLmHeadArgmaxMaxBatchM) {
                    const int cnt = std::min(num_emit - off, kLmHeadArgmaxMaxBatchM);
                    launch_lm_head_greedy_argmax_batched(
                        lm_in + static_cast<size_t>(off) * H,
                        weights.lm_head,
                        token_ids_out + off,
                        lm_ws, ws_bytes,
                        cnt, V, H, s, num_sms);
                }
            } else if (logits_out != nullptr) {
                void* gemm_ws = arena->alloc_bytes(kGptOssGemmWorkspaceBytes);
                gemm_bf16(blas.get(), lm_in, weights.lm_head, logits_out,
                          num_emit, V, H, gemm_ws, kGptOssGemmWorkspaceBytes, s, num_sms);
                if (token_ids_out != nullptr) {
                    const SamplingConfig scfg{
                        in.sampling.greedy ? 0.0f : in.sampling.temperature,
                        in.sampling.top_k,
                        in.sampling.top_p,
                        in.sampling.min_p,
                        in.sampling.repetition_penalty,
                        in.sampling.frequency_penalty,
                        in.sampling.presence_penalty};
                    const auto sws_layout = plan_sampler_workspace(V, kSamplerBlocksPerRow);
                    void* sws = arena->alloc_bytes(sws_layout.total_bytes);
                    for (int r = 0; r < num_emit; ++r) {
                        launch_sample_bf16(
                            logits_out + static_cast<size_t>(r) * V,
                            token_ids_out + r,
                            scfg,
                            (r == 0) ? in.prompt_ids_i32 : nullptr,
                            (r == 0) ? in.prompt_len : 0,
                            (r == 0) ? in.output_ids_i32 : nullptr,
                            (r == 0) ? in.output_len : 0,
                            in.sampling.uniform_u,
                            V,
                            sws,
                            sws_layout.total_bytes,
                            s);
                    }
                }
            }
        }
    }

    static uint64_t decode_graph_key(size_t bucket, bool topk_mode) noexcept {
        return (static_cast<uint64_t>(bucket) << 1u) | (topk_mode ? 1ULL : 0ULL);
    }

    GptOssForwardInputs make_decode_graph_inputs(size_t bucket) const noexcept {
        GptOssForwardInputs in{};
        in.token_ids = decode_io.token_ids;
        in.positions = decode_io.positions;
        in.seq_ids = decode_io.seq_ids;
        in.swa_slot_ids = decode_io.swa_slot_ids;
        in.seq_lens = decode_io.seq_lens;
        in.block_table = decode_io.block_table;
        in.num_seqs = static_cast<int>(bucket);
        in.total_tokens = static_cast<int>(bucket);
        in.max_pages = static_cast<int>(decode_io.max_pages);
        in.max_kv_len = 0; // Wave-aligned fixed split-K inside CUDA Graph
        in.num_emit_seqs = static_cast<int>(bucket);
        return in;
    }
};

// ============================================================================
// GptOssEngine Public Methods
// ============================================================================
GptOssEngine::GptOssEngine(GptOssEngineConfig cfg)
    : impl_(std::make_unique<Impl>(std::move(cfg))) {}

GptOssEngine::~GptOssEngine() = default;

void GptOssEngine::reconfigure_pools_keeping_weights(GptOssEngineConfig next) {
    auto& e = *impl_;
    if (next.model_dir != e.cfg.model_dir || !shape_matches_weights(next.shape, e.cfg.shape)) {
        throw std::invalid_argument("GptOss runtime update cannot change loaded model weights");
    }
    const auto next_plan = plan_gptoss_engine_memory(next);
    if (!next_plan.fits_vram) {
        throw std::invalid_argument("GptOss runtime update exceeds device VRAM capacity");
    }

    e.stream.synchronize();
    e.transfer_stream.synchronize();

    // Release captured graphs and old pools while keeping the 60.77 GiB weights resident.
    e.decode_graphs.clear();
    e.decode_io = {};
    e.decode_io_storage = {};
    e.arena.reset();
    e.swa_kv_pool.reset();
    e.global_kv_pool.reset();
    e.iota_seq_ids_dev.reset();

    e.cfg = std::move(next);
    e.plan = next_plan;
    e.allocate_runtime_storage();
    e.stream.synchronize();
}

const GptOssEngineConfig& GptOssEngine::config() const noexcept { return impl_->cfg; }
const GptOssEngineMemoryPlan& GptOssEngine::memory_plan() const noexcept { return impl_->plan; }
const ColdStartProfile& GptOssEngine::cold_start_profile() const noexcept { return impl_->cold_start; }
const gptoss::GptOssWeights& GptOssEngine::weights() const noexcept { return impl_->weights; }
cudaStream_t GptOssEngine::primary_stream() const noexcept { return impl_->stream.get(); }
const GptOssDecodeGraphIO& GptOssEngine::decode_graph_io() const noexcept { return impl_->decode_io; }

void GptOssEngine::forward_prefill(const GptOssForwardInputs& in,
                                   nv_bfloat16* logits_out,
                                   int32_t* token_ids_out,
                                   cudaStream_t stream) {
    std::string err;
    if (!validate_gptoss_forward_inputs(in, &err)) {
        throw std::invalid_argument("GptOssEngine::forward_prefill: " + err);
    }
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->run_layers(in, GptOssForwardMode::Prefill,
                      logits_out, token_ids_out, nullptr, nullptr, 0, s);
    impl_->profiler.flush_step(s);
}

void GptOssEngine::forward_prefill_topk(const GptOssForwardInputs& in,
                                        float* topk_vals_out,
                                        int32_t* topk_ids_out,
                                        int top_k,
                                        cudaStream_t stream) {
    std::string err;
    if (!validate_gptoss_forward_inputs(in, &err)) {
        throw std::invalid_argument("GptOssEngine::forward_prefill_topk: " + err);
    }
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->run_layers(in, GptOssForwardMode::Prefill,
                      nullptr, nullptr, topk_vals_out, topk_ids_out, top_k, s);
    impl_->profiler.flush_step(s);
}

void GptOssEngine::forward_mixed(const GptOssForwardInputs& in,
                                 nv_bfloat16* logits_out,
                                 int32_t* token_ids_out,
                                 cudaStream_t stream) {
    const int32_t prefill_max_kv_len_hint = detail::take_gptoss_mixed_prefill_max_kv_len_hint();
    std::string err;
    if (!validate_gptoss_forward_inputs(in, &err)) {
        throw std::invalid_argument("GptOssEngine::forward_mixed: " + err);
    }
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->run_layers(in, GptOssForwardMode::Mixed,
                      logits_out, token_ids_out, nullptr, nullptr, 0, s,
                      prefill_max_kv_len_hint);
    impl_->profiler.flush_step(s);
}

void GptOssEngine::forward_mixed_topk(const GptOssForwardInputs& in,
                                      float* topk_vals_out,
                                      int32_t* topk_ids_out,
                                      int top_k,
                                      cudaStream_t stream) {
    const int32_t prefill_max_kv_len_hint = detail::take_gptoss_mixed_prefill_max_kv_len_hint();
    std::string err;
    if (!validate_gptoss_forward_inputs(in, &err)) {
        throw std::invalid_argument("GptOssEngine::forward_mixed_topk: " + err);
    }
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->run_layers(in, GptOssForwardMode::Mixed,
                      nullptr, nullptr, topk_vals_out, topk_ids_out, top_k, s,
                      prefill_max_kv_len_hint);
    impl_->profiler.flush_step(s);
}

void GptOssEngine::forward_decode(const GptOssForwardInputs& in,
                                  nv_bfloat16* logits_out,
                                  int32_t* token_ids_out,
                                  cudaStream_t stream) {
    std::string err;
    if (!validate_gptoss_forward_inputs(in, &err)) {
        throw std::invalid_argument("GptOssEngine::forward_decode: " + err);
    }
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->run_layers(in, GptOssForwardMode::Decode,
                      logits_out, token_ids_out, nullptr, nullptr, 0, s);
    impl_->profiler.flush_step(s);
}

void GptOssEngine::forward_decode_topk(const GptOssForwardInputs& in,
                                       float* topk_vals_out,
                                       int32_t* topk_ids_out,
                                       int top_k,
                                       cudaStream_t stream) {
    std::string err;
    if (!validate_gptoss_forward_inputs(in, &err)) {
        throw std::invalid_argument("GptOssEngine::forward_decode_topk: " + err);
    }
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    impl_->run_layers(in, GptOssForwardMode::Decode,
                      nullptr, nullptr, topk_vals_out, topk_ids_out, top_k, s);
    impl_->profiler.flush_step(s);
}

bool GptOssEngine::has_decode_graph(size_t bucket, bool topk_mode) const noexcept {
    return impl_->decode_graphs.contains(Impl::decode_graph_key(bucket, topk_mode));
}

bool GptOssEngine::capture_decode_graph(size_t bucket, bool topk_mode, int top_k) {
    if (!impl_->cfg.enable_cuda_graphs || bucket == 0u || bucket > impl_->decode_io.max_batch) {
        return false;
    }
    const uint64_t key = Impl::decode_graph_key(bucket, topk_mode);
    if (impl_->decode_graphs.contains(key)) {
        return true;
    }

    struct ProfilerPauseGuard {
        GptOssStageProfiler& prof;
        bool prev_enabled;
        explicit ProfilerPauseGuard(GptOssStageProfiler& p)
            : prof(p), prev_enabled(p.enabled()) {
            if (prev_enabled) prof.set_enabled(false);
        }
        ~ProfilerPauseGuard() noexcept {
            if (prev_enabled) {
                try {
                    prof.set_enabled(true);
                } catch (...) {
                }
            }
        }
    } prof_guard(impl_->profiler);

    const GptOssForwardInputs in = impl_->make_decode_graph_inputs(bucket);
    cudaStream_t s = impl_->stream.get();

    // Warm up once eagerly so cuBLASLt caches and driver state are initialized before capture.
    impl_->run_layers(in, GptOssForwardMode::Decode,
                      nullptr,
                      topk_mode ? nullptr : impl_->decode_io.out_token_ids,
                      topk_mode ? impl_->decode_io.out_topk_vals : nullptr,
                      topk_mode ? impl_->decode_io.out_topk_ids : nullptr,
                      top_k, s);
    impl_->stream.synchronize();

    try {
        impl_->decode_graphs.capture(
            key,
            s,
            [&]() {
                impl_->run_layers(in, GptOssForwardMode::Decode,
                                  nullptr,
                                  topk_mode ? nullptr : impl_->decode_io.out_token_ids,
                                  topk_mode ? impl_->decode_io.out_topk_vals : nullptr,
                                  topk_mode ? impl_->decode_io.out_topk_ids : nullptr,
                                  top_k, s);
            },
            cudaStreamCaptureModeRelaxed);
    } catch (...) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

void GptOssEngine::launch_decode_graph(size_t bucket, bool topk_mode, cudaStream_t stream) {
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    // When stage micro-profiling is enabled, execute eagerly so per-stage CUDA events record.
    if (impl_->profiler.enabled()) {
        const GptOssForwardInputs in = impl_->make_decode_graph_inputs(bucket);
        impl_->run_layers(in, GptOssForwardMode::Decode,
                          nullptr,
                          topk_mode ? nullptr : impl_->decode_io.out_token_ids,
                          topk_mode ? impl_->decode_io.out_topk_vals : nullptr,
                          topk_mode ? impl_->decode_io.out_topk_ids : nullptr,
                          kGptOssDecodeTopK, s);
        impl_->profiler.flush_step(s);
        return;
    }
    const uint64_t key = Impl::decode_graph_key(bucket, topk_mode);
    if (!impl_->decode_graphs.launch(key, s)) {
        throw std::runtime_error("GptOssEngine::launch_decode_graph: bucket not captured");
    }
}

size_t GptOssEngine::prewarm_decode_graphs(std::span<const size_t> buckets,
                                           bool include_topk,
                                           int top_k) {
    if (!impl_->cfg.enable_cuda_graphs) {
        return 0u;
    }
    std::vector<size_t> targets;
    if (buckets.empty()) {
        targets = effective_gptoss_cuda_graph_buckets(impl_->cfg);
    } else {
        targets.assign(buckets.begin(), buckets.end());
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    }
    size_t captured = 0u;
    for (size_t b : targets) {
        if (b == 0u || b > impl_->decode_io.max_batch) continue;
        if (capture_decode_graph(b, /*topk_mode=*/false, top_k)) {
            ++captured;
        }
        if (include_topk && capture_decode_graph(b, /*topk_mode=*/true, top_k)) {
            ++captured;
        }
    }
    return captured;
}

void GptOssEngine::copy_kv_page_async(PageId dst_page,
                                      PageId src_page,
                                      size_t valid_tokens,
                                      cudaStream_t stream) {
    (void)valid_tokens;
    if (dst_page == src_page || dst_page < 0 || src_page < 0) return;
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    const size_t page_bytes = impl_->plan.kv_page_bytes;
    auto* base = impl_->global_kv_pool.get();
    Q4_CHECK(cudaMemcpyAsync(
        base + static_cast<size_t>(dst_page) * page_bytes,
        base + static_cast<size_t>(src_page) * page_bytes,
        page_bytes,
        cudaMemcpyDeviceToDevice,
        s));
}

void GptOssEngine::copy_swa_slot_async(int32_t dst_slot,
                                       int32_t src_slot,
                                       cudaStream_t stream) {
    if (dst_slot == src_slot || dst_slot < 0 || src_slot < 0) return;
    cudaStream_t s = (stream != nullptr) ? stream : impl_->stream.get();
    const size_t slot_bytes = impl_->plan.swa_slot_bytes;
    auto* base = impl_->swa_kv_pool.get();
    Q4_CHECK(cudaMemcpyAsync(
        base + static_cast<size_t>(dst_slot) * slot_bytes,
        base + static_cast<size_t>(src_slot) * slot_bytes,
        slot_bytes,
        cudaMemcpyDeviceToDevice,
        s));
}

size_t GptOssEngine::serialized_kv_page_bytes(size_t valid_tokens) const noexcept {
    return gptoss_serialized_kv_page_bytes(valid_tokens, impl_->cfg.shape);
}

size_t GptOssEngine::serialized_swa_slot_bytes(size_t committed_pos) const noexcept {
    return gptoss_serialized_swa_slot_bytes(committed_pos, impl_->cfg.shape);
}

bool GptOssEngine::export_kv_page_to_host(PageId page,
                                          size_t valid_tokens,
                                          void* host_dst,
                                          size_t dst_bytes) {
    if (!impl_->global_kv_pool || !impl_->transfer_stream || !impl_->transfer_sync_event) {
        return false;
    }
    if (page < 0 || static_cast<size_t>(page) >= impl_->plan.max_kv_pages ||
        valid_tokens > kGptOssPageTokens) {
        return false;
    }
    if (valid_tokens == 0u) {
        return true;
    }
    const size_t need = serialized_kv_page_bytes(valid_tokens);
    if (host_dst == nullptr || dst_bytes < need) {
        return false;
    }
    if (cudaEventRecord(impl_->transfer_sync_event.get(), impl_->stream.get()) != cudaSuccess) {
        return false;
    }
    if (cudaStreamWaitEvent(impl_->transfer_stream.get(), impl_->transfer_sync_event.get(), 0) !=
        cudaSuccess) {
        return false;
    }

    const auto& sh = impl_->cfg.shape;
    const auto* dev_page =
        impl_->global_kv_pool.get() + static_cast<size_t>(page) * impl_->plan.kv_page_bytes;
    cudaError_t st = cudaSuccess;
    if (valid_tokens == kGptOssPageTokens) {
        st = cudaMemcpyAsync(host_dst, dev_page, need, cudaMemcpyDeviceToHost,
                             impl_->transfer_stream.get());
    } else {
        // Layout: [max_pages, num_global_layers, 2(K/V), 256_tokens, num_kv_heads, head_dim] BF16
        const size_t tok_bytes = sh.num_kv_heads * sh.head_dim * sizeof(uint16_t);
        const size_t dev_pitch = kGptOssPageTokens * tok_bytes;
        const size_t width = valid_tokens * tok_bytes;
        const size_t rows = gptoss_num_global_layers(sh) * 2u;
        st = cudaMemcpy2DAsync(host_dst, width, dev_page, dev_pitch, width, rows,
                               cudaMemcpyDeviceToHost, impl_->transfer_stream.get());
    }
    if (st != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(impl_->transfer_stream.get()) == cudaSuccess;
}

bool GptOssEngine::import_kv_page_from_host(PageId page,
                                            size_t valid_tokens,
                                            const void* host_src,
                                            size_t src_bytes) {
    if (!impl_->global_kv_pool || !impl_->transfer_stream) {
        return false;
    }
    if (page < 0 || static_cast<size_t>(page) >= impl_->plan.max_kv_pages ||
        valid_tokens > kGptOssPageTokens) {
        return false;
    }
    if (valid_tokens == 0u) {
        return true;
    }
    const size_t need = serialized_kv_page_bytes(valid_tokens);
    if (host_src == nullptr || src_bytes < need) {
        return false;
    }

    const auto& sh = impl_->cfg.shape;
    auto* dev_page =
        impl_->global_kv_pool.get() + static_cast<size_t>(page) * impl_->plan.kv_page_bytes;
    cudaError_t st = cudaSuccess;
    if (valid_tokens == kGptOssPageTokens) {
        st = cudaMemcpyAsync(dev_page, host_src, need, cudaMemcpyHostToDevice,
                             impl_->transfer_stream.get());
    } else {
        const size_t tok_bytes = sh.num_kv_heads * sh.head_dim * sizeof(uint16_t);
        const size_t dev_pitch = kGptOssPageTokens * tok_bytes;
        const size_t width = valid_tokens * tok_bytes;
        const size_t rows = gptoss_num_global_layers(sh) * 2u;
        st = cudaMemcpy2DAsync(dev_page, dev_pitch, host_src, width, width, rows,
                               cudaMemcpyHostToDevice, impl_->transfer_stream.get());
    }
    if (st != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(impl_->transfer_stream.get()) == cudaSuccess;
}

bool GptOssEngine::export_swa_slot_to_host(int32_t swa_slot,
                                           size_t committed_pos,
                                           void* host_dst,
                                           size_t dst_bytes) {
    if (!impl_->swa_kv_pool || !impl_->transfer_stream || !impl_->transfer_sync_event) {
        return false;
    }
    if (swa_slot < 0 || static_cast<size_t>(swa_slot) >= impl_->plan.max_swa_slots) {
        return false;
    }
    const auto& sh = impl_->cfg.shape;
    const size_t win = std::min<size_t>(committed_pos, sh.sliding_window);
    if (win == 0u) {
        return true;
    }
    const size_t need = serialized_swa_slot_bytes(committed_pos);
    if (host_dst == nullptr || dst_bytes < need) {
        return false;
    }
    if (cudaEventRecord(impl_->transfer_sync_event.get(), impl_->stream.get()) != cudaSuccess) {
        return false;
    }
    if (cudaStreamWaitEvent(impl_->transfer_stream.get(), impl_->transfer_sync_event.get(), 0) !=
        cudaSuccess) {
        return false;
    }

    // SwaRingKvView::make_combined layout:
    //   [max_swa_slots, num_swa_layers, 2(K/V), ring_cap, num_kv_heads, head_dim] BF16
    const size_t ring_cap = gptoss_swa_ring_capacity(sh);
    const size_t half_layers = gptoss_num_swa_layers(sh) * 2u;
    const size_t tok_bytes = sh.num_kv_heads * sh.head_dim * sizeof(uint16_t);
    const size_t dev_pitch = ring_cap * tok_bytes;
    const size_t host_pitch = win * tok_bytes;

    const size_t start_pos = committed_pos - win;
    const size_t ring_start = start_pos % ring_cap;
    const size_t first_len = std::min<size_t>(win, ring_cap - ring_start);
    const size_t second_len = win - first_len;

    const auto* dev_slot =
        impl_->swa_kv_pool.get() + static_cast<size_t>(swa_slot) * impl_->plan.swa_slot_bytes;
    auto* host_out = static_cast<std::byte*>(host_dst);

    if (cudaMemcpy2DAsync(host_out, host_pitch,
                          dev_slot + ring_start * tok_bytes, dev_pitch,
                          first_len * tok_bytes, half_layers,
                          cudaMemcpyDeviceToHost, impl_->transfer_stream.get()) != cudaSuccess) {
        return false;
    }
    if (second_len > 0u) {
        if (cudaMemcpy2DAsync(host_out + first_len * tok_bytes, host_pitch,
                              dev_slot, dev_pitch,
                              second_len * tok_bytes, half_layers,
                              cudaMemcpyDeviceToHost, impl_->transfer_stream.get()) != cudaSuccess) {
            return false;
        }
    }
    return cudaStreamSynchronize(impl_->transfer_stream.get()) == cudaSuccess;
}

bool GptOssEngine::import_swa_slot_from_host(int32_t swa_slot,
                                             size_t committed_pos,
                                             const void* host_src,
                                             size_t src_bytes) {
    if (!impl_->swa_kv_pool || !impl_->transfer_stream) {
        return false;
    }
    if (swa_slot < 0 || static_cast<size_t>(swa_slot) >= impl_->plan.max_swa_slots) {
        return false;
    }
    const auto& sh = impl_->cfg.shape;
    const size_t win = std::min<size_t>(committed_pos, sh.sliding_window);
    if (win == 0u) {
        return true;
    }
    const size_t need = serialized_swa_slot_bytes(committed_pos);
    if (host_src == nullptr || src_bytes < need) {
        return false;
    }

    const size_t ring_cap = gptoss_swa_ring_capacity(sh);
    const size_t half_layers = gptoss_num_swa_layers(sh) * 2u;
    const size_t tok_bytes = sh.num_kv_heads * sh.head_dim * sizeof(uint16_t);
    const size_t dev_pitch = ring_cap * tok_bytes;
    const size_t host_pitch = win * tok_bytes;

    const size_t start_pos = committed_pos - win;
    const size_t ring_start = start_pos % ring_cap;
    const size_t first_len = std::min<size_t>(win, ring_cap - ring_start);
    const size_t second_len = win - first_len;

    auto* dev_slot =
        impl_->swa_kv_pool.get() + static_cast<size_t>(swa_slot) * impl_->plan.swa_slot_bytes;
    const auto* host_in = static_cast<const std::byte*>(host_src);

    if (cudaMemcpy2DAsync(dev_slot + ring_start * tok_bytes, dev_pitch,
                          host_in, host_pitch,
                          first_len * tok_bytes, half_layers,
                          cudaMemcpyHostToDevice, impl_->transfer_stream.get()) != cudaSuccess) {
        return false;
    }
    if (second_len > 0u) {
        if (cudaMemcpy2DAsync(dev_slot, dev_pitch,
                              host_in + first_len * tok_bytes, host_pitch,
                              second_len * tok_bytes, half_layers,
                              cudaMemcpyHostToDevice, impl_->transfer_stream.get()) != cudaSuccess) {
            return false;
        }
    }
    return cudaStreamSynchronize(impl_->transfer_stream.get()) == cudaSuccess;
}

void GptOssEngine::set_stage_profile_enabled(bool enabled) {
    impl_->profiler.set_enabled(enabled);
}

void GptOssEngine::reset_stage_profile() {
    impl_->profiler.reset();
}

GptOssStageProfileReport GptOssEngine::stage_profile_report() const {
    return impl_->profiler.report();
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
