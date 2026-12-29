#include "engine/models/hy41/engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/ops/gemm.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine::hy41 {

// ============================================================================
// 纯 CPU 辅助函数与显存规划（Q4_CUDA=ON/OFF 均可用）
// ============================================================================

const char* hy41_stage_profile_name(Hy41StageProfileId id) noexcept {
    switch (id) {
        case Hy41StageProfileId::Vision: return "Vision";
        case Hy41StageProfileId::Embed: return "Embed";
        case Hy41StageProfileId::Engram: return "Engram";
        case Hy41StageProfileId::Ihc: return "Ihc";
        case Hy41StageProfileId::MlaAttn: return "MlaAttn";
        case Hy41StageProfileId::IndexPool: return "IndexPool";
        case Hy41StageProfileId::IndexPoolScore: return "IndexPoolScore";
        case Hy41StageProfileId::IndexPoolSelect: return "IndexPoolSelect";
        case Hy41StageProfileId::MlpMoe: return "MlpMoe";
        case Hy41StageProfileId::LmHead: return "LmHead";
        case Hy41StageProfileId::Dfly2Draft: return "Dfly2Draft";
        case Hy41StageProfileId::Dfly2Verify: return "Dfly2Verify";
        case Hy41StageProfileId::EngramCpuWait: return "EngramCpuWait";
        case Hy41StageProfileId::HostSync: return "HostSync";
        case Hy41StageProfileId::Count: break;
    }
    return "Unknown";
}

namespace {

inline constexpr size_t align256(size_t n) noexcept {
    return (n + 255u) & ~size_t{255u};
}

inline constexpr size_t kHy41MaxGraphEngramTokens = 64; // 覆盖 B<=32 逐词解码与 B<=8, S<=7 (M<=64) 投机校验
inline constexpr int kHy41GraphSegments = 5; // Seg0: Embed+L0, Seg1..3: Engram0..2+10层, Seg4: Engram3+L31..41+head

size_t resolve_config_prefill_indexpool_score_cap_bytes(const Hy41EngineConfig& cfg) noexcept {
    if (cfg.prefill_indexpool_score_cap_bytes == 0u) {
        return hy41_resolve_prefill_indexpool_score_cap_bytes();
    }
    const size_t clamped = std::clamp(
        cfg.prefill_indexpool_score_cap_bytes,
        kHy41DefaultIndexPoolScoreCapBytes,
        kHy41MaxIndexPoolScoreCapBytes);
    return align256(clamped);
}

} // namespace

std::optional<size_t> hy41_parse_explicit_indexpool_score_cap_bytes_from_env() noexcept {
    const auto mib = hy41_parse_env_indexpool_score_cap_mib();
    if (!mib.has_value()) {
        return std::nullopt;
    }
    return align256(*mib << 20);
}

size_t hy41_select_adaptive_indexpool_score_cap_bytes(
    size_t total_complete_groups,
    std::optional<size_t> explicit_cap_bytes) noexcept {
    if (explicit_cap_bytes.has_value() && *explicit_cap_bytes > 0u) {
        return align256(std::clamp(
            *explicit_cap_bytes,
            kHy41DefaultIndexPoolScoreCapBytes,
            kHy41MaxIndexPoolScoreCapBytes));
    }
    return (total_complete_groups > kHy41AdaptiveScoreCapGroupThreshold)
               ? kHy41LongCtxIndexPoolScoreCapBytes
               : kHy41DefaultIndexPoolScoreCapBytes;
}

size_t compute_hy41_min_scratch_bytes(
    size_t max_tokens,
    size_t prefill_indexpool_score_cap_bytes) noexcept {
    const size_t M = std::max<size_t>(max_tokens, 16u);
    const size_t score_cap = align256(
        (prefill_indexpool_score_cap_bytes > 0u)
            ? std::max(prefill_indexpool_score_cap_bytes, kHy41DefaultIndexPoolScoreCapBytes)
            : kHy41DefaultIndexPoolScoreCapBytes);
    const size_t persistent =
        align256(M * Hy41Config::kHcFlatDim * 2u) +        // x_streams [M, 4, 3072]
        align256(M * Hy41Config::kHiddenSize * 2u) * 2u +  // h_norm, h_out
        align256(M * Hy41Config::kHcMult * sizeof(float)); // post_weights [M, 4]

    // 注意力分支峰值：q_resid + q_full + gate + kv_a + attn_out + 扩展 KV（<=2048）+ 投影工作区 + IndexPool
    const size_t attn_branch =
        align256(M * Hy41Config::kQLoraRank * 2u) +
        align256(M * Hy41Config::kSwaNumHeads * Hy41Config::kQkHeadDim * 2u) * 3u +
        align256(M * Hy41Config::kKvCompressedDim * 2u) +
        align256(kHy41SwaRingCapacity * Hy41Config::kSwaNumHeads * kMlaKvBProjHeadStride * 2u) +
        align256(kHy41SwaRingCapacity * Hy41Config::kQkRopeHeadDim * 2u) +
        align256(hy41_fp8_linear_workspace_bytes(
                     static_cast<int>(Hy41Config::kSwaNumHeads * Hy41Config::kQkHeadDim),
                     static_cast<int>(Hy41Config::kHiddenSize), 4096) +
                 (size_t{32} << 20)) +
        align256(M * Hy41Config::kIndexerCandidateTopK * sizeof(int32_t)) +
        score_cap;

    // MLP / LatentMoE 分支峰值
    const size_t moe_branch =
        align256(M * Hy41Config::kDenseIntermediateSize * 2u) * 2u +
        align256(hy41_moe_workspace_bytes(static_cast<int>(M))) +
        (size_t{48} << 20);

    // 视觉编码分支峰值（支持单张至 1024x1024 = 4096 patches）
    const size_t vision_branch = hy41_vision_workspace_bytes(4096u, 1056u);

    const size_t peak = persistent + std::max({attn_branch, moe_branch, vision_branch});
    return std::max(kHy41DefaultScratchBytes, align256(peak + (size_t{16} << 20)));
}

Hy41EngineMemoryPlan plan_hy41_engine_memory(const Hy41EngineConfig& cfg) noexcept {
    Hy41EngineMemoryPlan p{};
    p.vram_capacity_bytes =
        cfg.vram_capacity_bytes > 0 ? cfg.vram_capacity_bytes : kHy41Sm120VramBytes;
    p.kv_dtype = cfg.kv_dtype;

    Hy41LoadOptions lo{};
    lo.load_vision = cfg.load_vision;
    lo.load_dfly2 = cfg.load_dfly2;
    lo.load_engram = cfg.load_engram;
    p.weights = estimate_hy41_budget(lo);
    p.weights_total_vram_bytes = p.weights.total_vram_weights_bytes();
    p.engram_host_mmap_bytes = p.weights.total_host_mmap_bytes();
    p.engram_host_ram_bytes = p.weights.total_host_ram_bytes();

    p.max_kv_pages = std::max<size_t>(cfg.max_kv_pages, 2u);
    p.kv_page_bytes = hy41_total_kv_page_bytes(cfg.kv_dtype);
    p.sparse_kv_pool_bytes = p.max_kv_pages * hy41_sparse_kv_page_bytes(cfg.kv_dtype);
    p.indexpool_keys_pool_bytes = p.max_kv_pages * kHy41IndexPoolPageBytes;

    p.max_swa_slots = std::max<size_t>(cfg.max_swa_slots, cfg.max_batch_size + 2u);
    p.swa_slot_bytes = hy41_swa_slot_bytes(cfg.kv_dtype);
    p.swa_ring_pool_bytes = p.max_swa_slots * p.swa_slot_bytes;

    // 每槽元数据：最近 16 个 token 键（12 层 * 16 * 128 * 2B）+ DFly2 索引缓存 + 最后隐藏状态 + 滑窗页表
    const size_t per_slot_meta =
        align256(Hy41Config::kNumSparseLayers * kHy41RecentTokenKeyRing *
                 Hy41Config::kIndexerHeadDim * 2u) +
        align256(Hy41Config::kDflyNumLayers * Hy41Config::kDflyBlockSize *
                 Hy41Config::kIndexerCandidateTopK * sizeof(int32_t)) +
        align256(Hy41Config::kDflyBlockSize * Hy41Config::kHiddenSize * 2u) +
        align256(kHy41MaxPagesPerSeq * sizeof(int32_t));
    p.slot_meta_vram_bytes = p.max_swa_slots * per_slot_meta;

    const size_t max_toks = std::max<size_t>(cfg.max_batched_tokens, 16u);
    const bool has_explicit_cap =
        (cfg.prefill_indexpool_score_cap_bytes > 0u) ||
        hy41_parse_explicit_indexpool_score_cap_bytes_from_env().has_value();
    const size_t score_cap = resolve_config_prefill_indexpool_score_cap_bytes(cfg);
    const size_t planning_score_cap =
        has_explicit_cap ? score_cap
                         : std::max(score_cap, kHy41LongCtxIndexPoolScoreCapBytes);
    p.prefill_indexpool_score_cap_bytes = score_cap;
    p.min_scratch_bytes = compute_hy41_min_scratch_bytes(max_toks, planning_score_cap);
    p.scratch_arena_bytes = (cfg.scratch_bytes > 0)
                                ? std::max(cfg.scratch_bytes, p.min_scratch_bytes)
                                : p.min_scratch_bytes;

    if (cfg.load_engram) {
        // 双缓冲 4 槽异步流水线 + 固定图地址暂存区（覆盖 AR 批量 <= 32 与投机校验 M <= 64）。
        p.engram_staging_vram_bytes =
            2u * Hy41Config::kNumEngramLayers *
            (align256(max_toks * Hy41Config::kEngramEmbedDim * 2u) + align256(max_toks)) +
            Hy41Config::kNumEngramLayers *
            (align256(kHy41MaxGraphEngramTokens * Hy41Config::kEngramEmbedDim * 2u) +
             align256(kHy41MaxGraphEngramTokens));
    }
    if (cfg.load_dfly2) {
        const size_t df_batch = std::clamp<size_t>(cfg.max_batch_size, 1u, kDfly2MaxBatchSize);
        p.dfly2_workspace_bytes =
            plan_dfly2_workspace(Hy41Config::kDflyNumDraftSlots).total_bytes +
            plan_dfly2_batched_workspace(df_batch, Hy41Config::kDflyNumDraftSlots).total_bytes;
    }

    p.total_vram_bytes = p.weights_total_vram_bytes +
                         p.sparse_kv_pool_bytes +
                         p.indexpool_keys_pool_bytes +
                         p.swa_ring_pool_bytes +
                         p.slot_meta_vram_bytes +
                         p.scratch_arena_bytes +
                         p.engram_staging_vram_bytes +
                         p.dfly2_workspace_bytes;

    p.fits_vram = p.total_vram_bytes <= p.vram_capacity_bytes;
    if (p.total_vram_bytes <= p.vram_capacity_bytes) {
        p.headroom_bytes = static_cast<int64_t>(p.vram_capacity_bytes - p.total_vram_bytes);
    } else {
        p.headroom_bytes = -static_cast<int64_t>(p.total_vram_bytes - p.vram_capacity_bytes);
    }
    return p;
}

Hy41KvAutoSizeResult resolve_hy41_auto_kv_pages(
    const Hy41EngineConfig& cfg,
    size_t device_total_vram_bytes,
    size_t device_free_vram_bytes,
    double gpu_memory_utilization,
    bool explicit_kv_cap,
    size_t runtime_reserve_bytes) {
    Hy41KvAutoSizeResult res{};
    res.device_total_vram_bytes = device_total_vram_bytes;
    res.device_free_vram_bytes = device_free_vram_bytes;
    res.per_page_bytes = hy41_total_kv_page_bytes(cfg.kv_dtype);

    if (!std::isfinite(gpu_memory_utilization) ||
        gpu_memory_utilization < 0.10 ||
        gpu_memory_utilization > 0.98) {
        res.error = "gpu_memory_utilization must be in [0.10, 0.98]";
        return res;
    }

    Hy41EngineConfig probe = cfg;
    probe.max_kv_pages = 2u;
    const Hy41EngineMemoryPlan base_plan = plan_hy41_engine_memory(probe);
    const size_t fixed_non_kv =
        base_plan.total_vram_bytes -
        (base_plan.sparse_kv_pool_bytes + base_plan.indexpool_keys_pool_bytes);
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
        res.error = "insufficient VRAM headroom for Hy4.1 auto KV cache sizing";
        return res;
    }

    size_t pages = (budget - fixed_non_kv) / res.per_page_bytes;
    if (explicit_kv_cap && cfg.max_kv_pages > 0 && pages > cfg.max_kv_pages) {
        pages = cfg.max_kv_pages;
        res.capped_by_explicit = true;
    }
    if (pages < 2u) {
        res.error = "Hy4.1 auto KV cache sizing yielded < 2 pages";
        return res;
    }
    res.ok = true;
    res.resolved_max_kv_pages = pages;
    res.kv_cache_bytes = pages * res.per_page_bytes;
    return res;
}

Hy41DryRunStats dry_run_hy41_step(const Hy41EngineConfig& cfg,
                                  std::span<const int32_t> prompt_ids,
                                  size_t image_tokens,
                                  size_t gen_tokens) noexcept {
    Hy41DryRunStats st{};
    st.memory_plan = plan_hy41_engine_memory(cfg);
    st.prompt_tokens = prompt_ids.size();
    st.image_tokens = image_tokens;
    st.gen_tokens = gen_tokens;
    const size_t chunk = std::max<size_t>(
        64u, std::min<size_t>(cfg.max_batched_tokens, kHy41SafePrefillChunk));
    st.prefill_steps = (prompt_ids.size() + chunk - 1u) / chunk;
    st.decode_steps = gen_tokens;
    return st;
}

bool validate_hy41_sequence_input(const Hy41SequenceForwardInput& in, std::string* err) {
    auto fail = [&](const char* msg) -> bool {
        if (err != nullptr) *err = msg;
        return false;
    };
    if (in.token_ids.empty()) return fail("token_ids must not be empty");
    if (in.start_pos < 0) return fail("start_pos must be >= 0");
    if (in.swa_slot < 0) return fail("swa_slot must be >= 0");
    if (!in.pos_t.empty() && in.pos_t.size() != in.token_ids.size()) {
        return fail("pos_t size must match token_ids");
    }
    if (!in.pos_h.empty() && in.pos_h.size() != in.token_ids.size()) {
        return fail("pos_h size must match token_ids");
    }
    if (!in.pos_w.empty() && in.pos_w.size() != in.token_ids.size()) {
        return fail("pos_w size must match token_ids");
    }
    const size_t end_pos = static_cast<size_t>(in.start_pos) + in.token_ids.size();
    const size_t need_pages = (end_pos + kHy41PageTokens - 1u) / kHy41PageTokens;
    if (in.page_table.size() < need_pages) {
        return fail("page_table has fewer pages than required by start_pos + num_tokens");
    }
    return true;
}

bool validate_hy41_decode_batch_item(const Hy41DecodeBatchItem& item, std::string* err) {
    auto fail = [&](const char* msg) -> bool {
        if (err != nullptr) *err = msg;
        return false;
    };
    if (item.start_pos < 0) return fail("start_pos must be >= 0");
    if (item.swa_slot < 0) return fail("swa_slot must be >= 0");
    const size_t end_pos = static_cast<size_t>(item.start_pos) + 1u;
    const size_t need_pages = (end_pos + kHy41PageTokens - 1u) / kHy41PageTokens;
    if (item.page_table.size() < need_pages) {
        return fail("page_table has fewer pages than required by start_pos + 1");
    }
    return true;
}

// ============================================================================
// CUDA 核函数与 Hy41Engine 完整实现（仅 Q4_CUDA=ON 编译）
// ============================================================================

#if defined(__CUDACC__)

namespace {

// 固定布局的批量解码元数据块（单次锁页异步 H2D，支持 CUDA Graph 固定地址复用）。
struct Hy41DecodeMetaSlab {
    int32_t token_ids[kHy41MaxDecodeBatch]{};
    int32_t pos_t[kHy41MaxDecodeBatch]{};
    int32_t pos_h[kHy41MaxDecodeBatch]{};
    int32_t pos_w[kHy41MaxDecodeBatch]{};
    int32_t query_positions[kHy41MaxDecodeBatch]{};
    int32_t seq_lens[kHy41MaxDecodeBatch]{};       // 写入本步 1 token 后的逻辑长度
    int32_t num_groups[kHy41MaxDecodeBatch]{};     // (start_pos + 1) / 4
    int32_t swa_slots[kHy41MaxDecodeBatch]{};
    int32_t group_pos_t[kHy41MaxDecodeBatch * 2]{};
    int32_t group_pos_h[kHy41MaxDecodeBatch * 2]{};
    int32_t group_pos_w[kHy41MaxDecodeBatch * 2]{};
    float temperatures[kHy41MaxDecodeBatch]{};
    int32_t top_ks[kHy41MaxDecodeBatch]{};
    float top_ps[kHy41MaxDecodeBatch]{};
    double uniform_us[kHy41MaxDecodeBatch]{};
};

// 固定布局的批量 DFly2.1 校验元数据块（将 9 次零散 H2D 合并为 1 次锁页拷贝，支持 CUDA Graph 固定地址复用）。
struct Hy41Dfly2VerifyMetaSlab {
    int32_t qpos[kDfly2MaxBatchSize * Hy41Config::kDflyBlockSize]{};
    int32_t q2s[kDfly2MaxBatchSize * Hy41Config::kDflyBlockSize]{};
    int32_t seq_lens[kDfly2MaxBatchSize]{};
    int32_t num_groups[kDfly2MaxBatchSize]{};
    int32_t swa_slots[kDfly2MaxBatchSize]{};
    int32_t start_pos[kDfly2MaxBatchSize]{};
    int32_t gp_t[kDfly2MaxBatchSize * 2]{};
    int32_t gp_h[kDfly2MaxBatchSize * 2]{};
    int32_t gp_w[kDfly2MaxBatchSize * 2]{};
};

__device__ __forceinline__ void hy41_pdl_wait_primary() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void hy41_pdl_trigger_launch() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename KernelFn, typename... Args>
inline void launch_hy41_pdl_kernel(KernelFn kernel,
                                   dim3 grid,
                                   dim3 block,
                                   size_t smem_bytes,
                                   cudaStream_t stream,
                                   Args... args) {
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem_bytes;
    config.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
    Q4_CHECK(cudaLaunchKernelEx(&config, kernel, args...));
}

// 静态设备临时缓冲：保存 IndexPool 并行压缩第一阶段输出的 pooled[b, g_loc, 128]（32 KiB，零 cudaMalloc）。
__device__ float g_hy41_idx_compress_pooled_bss[
    kHy41MaxDecodeBatch * 2 * Hy41Config::kIndexerHeadDim];

// 将视觉编码器输出的 [num_img_tokens, 3072] BF16 特征覆盖写入 4 路隐藏流对应的 image_pad 槽位。
__global__ void hy41_scatter_image_features_kernel(
    const __nv_bfloat16* __restrict__ vision_features,
    const int32_t* __restrict__ target_token_indices,
    __nv_bfloat16* __restrict__ hidden_streams,
    int num_img_tokens,
    int hidden_size) {
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= num_img_tokens) return;
    const int tok_idx = target_token_indices[idx];
    const __nv_bfloat16* src = vision_features + static_cast<size_t>(idx) * hidden_size;
    __nv_bfloat16* dst_base =
        hidden_streams + static_cast<size_t>(tok_idx) * (Hy41Config::kHcMult * hidden_size);
    for (int d = static_cast<int>(threadIdx.x); d < hidden_size; d += static_cast<int>(blockDim.x)) {
        const __nv_bfloat16 v = src[d];
        dst_base[0 * hidden_size + d] = v;
        dst_base[1 * hidden_size + d] = v;
        dst_base[2 * hidden_size + d] = v;
        dst_base[3 * hidden_size + d] = v;
    }
}

// 构造 IndexPool 4-to-1 分组压缩输入（供任意长度预填充使用）：先读历史尾部，再拼新 token 键。
__global__ void hy41_indexpool_assemble_keys_kernel(
    const __nv_bfloat16* __restrict__ recent_ring, // [16, 128]
    const __nv_bfloat16* __restrict__ new_keys,    // [num_new, 128]
    __nv_bfloat16* __restrict__ out_keys,          // [tail_len + num_new, 128]
    int group_start_pos,
    int tail_len,
    int total_len) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x);
    constexpr int kDim = static_cast<int>(Hy41Config::kIndexerHeadDim);
    if (row >= total_len || col >= kDim) return;
    __nv_bfloat16 v;
    if (row < tail_len) {
        const int ring_slot = (group_start_pos + row) & static_cast<int>(kHy41RecentTokenKeyRing - 1u);
        v = recent_ring[ring_slot * kDim + col];
    } else {
        v = new_keys[(row - tail_len) * kDim + col];
    }
    out_keys[row * kDim + col] = v;
}

// 将新 token 键写入该槽的最近 16 项环形缓冲，供跨步成组与投机回滚复用。
__global__ void hy41_indexpool_update_recent_kernel(
    const __nv_bfloat16* __restrict__ new_keys, // [num_new, 128]
    __nv_bfloat16* __restrict__ recent_ring,    // [16, 128]
    int start_pos,
    int num_new) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x);
    constexpr int kDim = static_cast<int>(Hy41Config::kIndexerHeadDim);
    if (row >= num_new || col >= kDim) return;
    const int ring_slot = (start_pos + row) & static_cast<int>(kHy41RecentTokenKeyRing - 1u);
    recent_ring[ring_slot * kDim + col] = new_keys[row * kDim + col];
}

// 将新压缩出的组键 [num_new_groups, 128] 写入分页组键池。
__global__ void hy41_indexpool_scatter_groups_kernel(
    const __nv_bfloat16* __restrict__ new_groups,
    __nv_bfloat16* __restrict__ paged_group_pool,
    const int32_t* __restrict__ page_table,
    int start_group,
    int num_new_groups) {
    const int g = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x);
    constexpr int kDim = static_cast<int>(Hy41Config::kIndexerHeadDim);
    constexpr int kGpp = static_cast<int>(kHy41GroupsPerPage);
    if (g >= num_new_groups || col >= kDim) return;
    const int logical_g = start_group + g;
    const int phys_page = page_table[logical_g / kGpp];
    const int phys_g = phys_page * kGpp + (logical_g % kGpp);
    paged_group_pool[static_cast<size_t>(phys_g) * kDim + col] =
        new_groups[static_cast<size_t>(g) * kDim + col];
}

__device__ __forceinline__ int hy41_mrope_axis_dev(int pair_idx) noexcept {
    if (pair_idx >= 0 && pair_idx < 30) {
        const int mod3 = pair_idx % 3;
        if (mod3 == 1) return 1;
        if (mod3 == 2) return 2;
    }
    return 0;
}

__device__ __forceinline__ float hy41_fast_rcp_f32(float x) noexcept {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(r, fmaf(-x, r, 1.0f), r);
    return r;
}

__device__ __forceinline__ float hy41_fast_exp_f32(float x) noexcept {
    constexpr float kLog2E = 1.44269504088896340736f;
    float r;
    const float y = x * kLog2E;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
    return r;
}

__device__ __forceinline__ float hy41_silu_f32_dev(float x) noexcept {
    if (x <= -104.0f) return 0.0f;
    if (x >= 0.0f) {
        return x * hy41_fast_rcp_f32(1.0f + hy41_fast_exp_f32(-x));
    }
    const float e = hy41_fast_exp_f32(x);
    return (x * e) * hy41_fast_rcp_f32(1.0f + e);
}

__device__ __forceinline__ uint32_t hy41_swiglu_pair_u32_dev(
    uint32_t g_raw, uint32_t u_raw) noexcept {
    __nv_bfloat162 g2;
    __nv_bfloat162 u2;
    memcpy(&g2, &g_raw, sizeof(g2));
    memcpy(&u2, &u_raw, sizeof(u2));
    const float2 gf = __bfloat1622float2(g2);
    const float2 uf = __bfloat1622float2(u2);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(
        hy41_silu_f32_dev(gf.x) * uf.x,
        hy41_silu_f32_dev(gf.y) * uf.y);
    uint32_t out_raw;
    memcpy(&out_raw, &o2, sizeof(out_raw));
    return out_raw;
}

// Unclamped SwiGLU over row-packed [num_rows, 2 * inter_size] BF16 ([gate | up] per row).
// Requires inter_size to be a multiple of 8 (inter_vec = inter_size / 8) and 16-byte alignment.
__global__ __launch_bounds__(192, 4) void hy41_swiglu_interleaved_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int num_rows,
    int inter_vec) {
    const size_t row_in_stride = static_cast<size_t>(inter_vec) * 2u;
    const size_t row_out_stride = static_cast<size_t>(inter_vec);
    const auto* in_v = reinterpret_cast<const uint4*>(gate_up);
    auto* out_v = reinterpret_cast<uint4*>(out);

    for (int row = static_cast<int>(blockIdx.x); row < num_rows;
         row += static_cast<int>(gridDim.x)) {
        const uint4* g_row = in_v + static_cast<size_t>(row) * row_in_stride;
        const uint4* u_row = g_row + row_out_stride;
        uint4* o_row = out_v + static_cast<size_t>(row) * row_out_stride;
        for (int c = static_cast<int>(threadIdx.x); c < inter_vec;
             c += static_cast<int>(blockDim.x)) {
            const uint4 gv = g_row[c];
            const uint4 uv = u_row[c];
            uint4 ov;
            ov.x = hy41_swiglu_pair_u32_dev(gv.x, uv.x);
            ov.y = hy41_swiglu_pair_u32_dev(gv.y, uv.y);
            ov.z = hy41_swiglu_pair_u32_dev(gv.z, uv.z);
            ov.w = hy41_swiglu_pair_u32_dev(gv.w, uv.w);
            o_row[c] = ov;
        }
    }
}

// 并行多序列 IndexPool 成组压缩第一阶段（32*B 块 × 128 线程，每 warp 负责 1 个输出通道）：
// 每线程仅执行 1 次合并的 128 位 float4 权重读取，单次遍历权重同时处理至多 2 个新完成分组，
// 将 pooled[b, g_loc, 128] 写入静态设备缓冲并触发下阶段提前启动（100% 适配 CUDA Graph，零栈帧）。
__global__ __launch_bounds__(128, 8) void hy41_indexpool_batch_compress_stage1_kernel(
    const __nv_bfloat16* __restrict__ new_keys,     // [batch_size * tokens_per_seq, 128]
    const __nv_bfloat16* __restrict__ recent_ring_base, // [max_swa_slots, 12, 16, 128]
    const int32_t* __restrict__ dev_swa_slots,      // [batch_size]
    const int32_t* __restrict__ dev_start_pos,      // [batch_size]
    const float* __restrict__ w_value,              // [128, 128]
    const float* __restrict__ w_gate,               // [128, 128]
    const float* __restrict__ intra_group_ape,      // [4, 128]
    int batch_size,
    int sparse_idx,
    int tokens_per_seq) {
    constexpr int kDim = static_cast<int>(Hy41Config::kIndexerHeadDim); // 128
    constexpr int kRing = static_cast<int>(kHy41RecentTokenKeyRing);    // 16

    const int b = static_cast<int>(blockIdx.x);
    const int d_base = static_cast<int>(blockIdx.y) * 4;
    const int tid = static_cast<int>(threadIdx.x);
    if (b >= batch_size || d_base >= kDim || tid >= kDim) {
        hy41_pdl_trigger_launch();
        return;
    }

    const int sp = __ldg(&dev_start_pos[b]);
    const int tail = sp & 3;
    int ng = (tail + tokens_per_seq) >> 2;
    if (ng <= 0) {
        hy41_pdl_trigger_launch();
        return;
    }
    if (ng > 2) ng = 2;

    const int slot = __ldg(&dev_swa_slots[b]);
    const __nv_bfloat16* ring =
        recent_ring_base +
        (static_cast<size_t>(slot) * Hy41Config::kNumSparseLayers +
         static_cast<size_t>(sparse_idx)) *
            static_cast<size_t>(kRing * kDim);
    const __nv_bfloat16* seq_new =
        new_keys + static_cast<size_t>(b) * static_cast<size_t>(tokens_per_seq * kDim);

    __shared__ float s_x[8][kDim];
    const int first_pos0 = sp - tail;
    const int total_toks = ng << 2;
    for (int s = 0; s < total_toks; ++s) {
        const int p = first_pos0 + s;
        const __nv_bfloat16 v =
            (p < sp) ? ring[(p & (kRing - 1)) * kDim + tid]
                     : seq_new[(p - sp) * kDim + tid];
        s_x[s][tid] = __bfloat162float(v);
    }
    __syncthreads();

    const int warp = tid >> 5; // 0..3
    const int lane = tid & 31; // 0..31
    const int d = d_base + warp;

    const float4 wv = __ldg(
        reinterpret_cast<const float4*>(w_value + static_cast<size_t>(d) * kDim + lane * 4));
    const float4 wg = __ldg(
        reinterpret_cast<const float4*>(w_gate + static_cast<size_t>(d) * kDim + lane * 4));

    const float ape0 = (lane == 0) ? __ldg(&intra_group_ape[0 * kDim + d]) : 0.0f;
    const float ape1 = (lane == 0) ? __ldg(&intra_group_ape[1 * kDim + d]) : 0.0f;
    const float ape2 = (lane == 0) ? __ldg(&intra_group_ape[2 * kDim + d]) : 0.0f;
    const float ape3 = (lane == 0) ? __ldg(&intra_group_ape[3 * kDim + d]) : 0.0f;

    for (int g_loc = 0; g_loc < ng; ++g_loc) {
        const int s0 = g_loc << 2;
        const float4 x0 = *reinterpret_cast<const float4*>(&s_x[s0 + 0][lane * 4]);
        float v0 = fmaf(x0.x, wv.x, fmaf(x0.y, wv.y, fmaf(x0.z, wv.z, x0.w * wv.w)));
        float g0 = fmaf(x0.x, wg.x, fmaf(x0.y, wg.y, fmaf(x0.z, wg.z, x0.w * wg.w)));

        const float4 x1 = *reinterpret_cast<const float4*>(&s_x[s0 + 1][lane * 4]);
        float v1 = fmaf(x1.x, wv.x, fmaf(x1.y, wv.y, fmaf(x1.z, wv.z, x1.w * wv.w)));
        float g1 = fmaf(x1.x, wg.x, fmaf(x1.y, wg.y, fmaf(x1.z, wg.z, x1.w * wg.w)));

        const float4 x2 = *reinterpret_cast<const float4*>(&s_x[s0 + 2][lane * 4]);
        float v2 = fmaf(x2.x, wv.x, fmaf(x2.y, wv.y, fmaf(x2.z, wv.z, x2.w * wv.w)));
        float g2 = fmaf(x2.x, wg.x, fmaf(x2.y, wg.y, fmaf(x2.z, wg.z, x2.w * wg.w)));

        const float4 x3 = *reinterpret_cast<const float4*>(&s_x[s0 + 3][lane * 4]);
        float v3 = fmaf(x3.x, wv.x, fmaf(x3.y, wv.y, fmaf(x3.z, wv.z, x3.w * wv.w)));
        float g3 = fmaf(x3.x, wg.x, fmaf(x3.y, wg.y, fmaf(x3.z, wg.z, x3.w * wg.w)));

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, off);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, off);
            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, off);
            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, off);
            g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, off);
            g1 += __shfl_xor_sync(0xFFFFFFFFu, g1, off);
            g2 += __shfl_xor_sync(0xFFFFFFFFu, g2, off);
            g3 += __shfl_xor_sync(0xFFFFFFFFu, g3, off);
        }

        if (lane == 0) {
            g0 += ape0;
            g1 += ape1;
            g2 += ape2;
            g3 += ape3;
            const float gmax = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
            const float e0 = hy41_fast_exp_f32(g0 - gmax);
            const float e1 = hy41_fast_exp_f32(g1 - gmax);
            const float e2 = hy41_fast_exp_f32(g2 - gmax);
            const float e3 = hy41_fast_exp_f32(g3 - gmax);
            const float inv_esum = hy41_fast_rcp_f32(e0 + e1 + e2 + e3);
            const float pooled =
                (fmaf(v0, e0, fmaf(v1, e1, fmaf(v2, e2, v3 * e3)))) * inv_esum;
            g_hy41_idx_compress_pooled_bss[(b * 2 + g_loc) * kDim + d] = pooled;
        }
    }
    hy41_pdl_trigger_launch();
}

// 并行多序列 IndexPool 成组压缩第二阶段：RMSNorm + 尾部 64 维 3D M-RoPE + 分页写回 + 更新最近 16 项环形缓冲。
__global__ __launch_bounds__(128, 8) void hy41_indexpool_batch_compress_stage2_kernel(
    const __nv_bfloat16* __restrict__ new_keys,     // [batch_size * tokens_per_seq, 128]
    __nv_bfloat16* __restrict__ recent_ring_base,   // [max_swa_slots, 12, 16, 128]
    __nv_bfloat16* __restrict__ paged_group_pool,   // [max_kv_pages * 64, 128]
    const int32_t* __restrict__ page_tables,        // [batch_size, kHy41MaxPagesPerSeq]
    const int32_t* __restrict__ dev_swa_slots,      // [batch_size]
    const int32_t* __restrict__ dev_start_pos,      // [batch_size]
    const int32_t* __restrict__ dev_group_pos_t,    // [batch_size, 2]
    const int32_t* __restrict__ dev_group_pos_h,    // [batch_size, 2]
    const int32_t* __restrict__ dev_group_pos_w,    // [batch_size, 2]
    const float* __restrict__ key_norm_weight,      // [128]
    int batch_size,
    int sparse_idx,
    int tokens_per_seq,
    float rms_eps,
    float neg_two_log2_theta_over_d) {
    constexpr int kDim = static_cast<int>(Hy41Config::kIndexerHeadDim); // 128
    constexpr int kGpp = static_cast<int>(kHy41GroupsPerPage);          // 64
    constexpr int kRing = static_cast<int>(kHy41RecentTokenKeyRing);    // 16
    constexpr float kInvDim = 1.0f / 128.0f;

    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= batch_size || d >= kDim) {
        hy41_pdl_trigger_launch();
        return;
    }

    const int slot = __ldg(&dev_swa_slots[b]);
    const int sp = __ldg(&dev_start_pos[b]);
    const float kn_w = __ldg(&key_norm_weight[d]);
    __nv_bfloat16* ring =
        recent_ring_base +
        (static_cast<size_t>(slot) * Hy41Config::kNumSparseLayers +
         static_cast<size_t>(sparse_idx)) *
            static_cast<size_t>(kRing * kDim);
    const __nv_bfloat16* seq_new =
        new_keys + static_cast<size_t>(b) * static_cast<size_t>(tokens_per_seq * kDim);

    const int tail = sp & 3;
    int ng = (tail + tokens_per_seq) >> 2;
    if (ng > 2) ng = 2;

    hy41_pdl_wait_primary();

    if (ng > 0) {
        __shared__ float s_warp_sq[4];
        __shared__ __nv_bfloat16 s_out[kDim];
        const int warp = d >> 5;
        const int lane = d & 31;
        const int32_t* pt = page_tables + static_cast<size_t>(b) * kHy41MaxPagesPerSeq;

        for (int g_loc = 0; g_loc < ng; ++g_loc) {
            const int first_pos = (sp - tail) + (g_loc << 2);
            const int logical_g = first_pos >> 2;
            const float pooled = g_hy41_idx_compress_pooled_bss[(b * 2 + g_loc) * kDim + d];

            float sq = pooled * pooled;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            }
            if (lane == 0) {
                s_warp_sq[warp] = sq;
            }
            __syncthreads();

            const float total_sq = s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3];
            const float rrms = rsqrtf(total_sq * kInvDim + rms_eps);
            s_out[d] = __float2bfloat16_rn(pooled * rrms * kn_w);
            __syncthreads();

            if (d >= 64 && d < 96) {
                const int pair = d - 64;
                const int axis = hy41_mrope_axis_dev(pair);
                const int gidx = b * 2 + g_loc;
                const int32_t pos =
                    (axis == 1) ? __ldg(&dev_group_pos_h[gidx])
                                : ((axis == 2) ? __ldg(&dev_group_pos_w[gidx])
                                               : __ldg(&dev_group_pos_t[gidx]));
                const float inv_freq = exp2f(static_cast<float>(pair) * neg_two_log2_theta_over_d);
                const float angle = static_cast<float>(pos) * inv_freq;
                float sin_v = 0.0f, cos_v = 0.0f;
                __sincosf(angle, &sin_v, &cos_v);
                const int i0 = 64 + 2 * pair;
                const float x0 = __bfloat162float(s_out[i0]);
                const float x1 = __bfloat162float(s_out[i0 + 1]);
                s_out[i0] = __float2bfloat16_rn(fmaf(x0, cos_v, -x1 * sin_v));
                s_out[i0 + 1] = __float2bfloat16_rn(fmaf(x1, cos_v, x0 * sin_v));
            }
            __syncthreads();

            const int phys_page = __ldg(&pt[logical_g >> 6]);
            const int phys_g = phys_page * kGpp + (logical_g & (kGpp - 1));
            paged_group_pool[static_cast<size_t>(phys_g) * kDim + d] = s_out[d];
            __syncthreads();
        }
    }

    // 在成组读取完历史尾部后，写入本步所有新 token 键至环形缓冲。
    for (int t = 0; t < tokens_per_seq; ++t) {
        ring[((sp + t) & (kRing - 1)) * kDim + d] = seq_new[t * kDim + d];
    }
    hy41_pdl_trigger_launch();
}

// 将批量前向输出的最终隐藏状态按 swa_slot 分散保存到持久化槽位（零主机循环，适配 CUDA Graph）。
__global__ __launch_bounds__(192, 4) void hy41_scatter_slot_hiddens_batch_kernel(
    const __nv_bfloat16* __restrict__ h_norm,         // [batch_size * tokens_per_seq, 3072]
    __nv_bfloat16* __restrict__ slot_hidden_base,     // [max_swa_slots, 8, 3072]
    const int32_t* __restrict__ dev_swa_slots,        // [batch_size]
    int batch_size,
    int tokens_per_seq) {
    constexpr int kHidden = static_cast<int>(Hy41Config::kHiddenSize); // 3072
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (b >= batch_size || t >= tokens_per_seq) return;
    const int slot = __ldg(&dev_swa_slots[b]);
    const auto* src = reinterpret_cast<const uint4*>(
        h_norm + (static_cast<size_t>(b) * tokens_per_seq + t) * kHidden);
    auto* dst = reinterpret_cast<uint4*>(
        slot_hidden_base +
        (static_cast<size_t>(slot) * Hy41Config::kDflyBlockSize + static_cast<size_t>(t)) *
            kHidden);
    const int tid = static_cast<int>(threadIdx.x);
    dst[tid] = src[tid];
    dst[tid + 192] = src[tid + 192];
}

// 将批量 IndexPool 稀疏索引按 swa_slot 分散保存到 DFly2 目标层缓存（零主机循环，适配 CUDA Graph）。
__global__ __launch_bounds__(256, 4) void hy41_scatter_slot_dfly_indices_batch_kernel(
    const int32_t* __restrict__ sparse_indices_dev,   // [batch_size * tokens_per_seq, 2048]
    int32_t* __restrict__ slot_dfly_indices_base,     // [max_swa_slots, 5, 8, 2048]
    const int32_t* __restrict__ dev_swa_slots,        // [batch_size]
    int dfly_idx,
    int batch_size,
    int tokens_per_seq) {
    constexpr int kTopK = static_cast<int>(Hy41Config::kIndexerCandidateTopK); // 2048
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (b >= batch_size || t >= tokens_per_seq) return;
    const int slot = __ldg(&dev_swa_slots[b]);
    const auto* src = reinterpret_cast<const int4*>(
        sparse_indices_dev + (static_cast<size_t>(b) * tokens_per_seq + t) * kTopK);
    auto* dst = reinterpret_cast<int4*>(
        slot_dfly_indices_base +
        ((static_cast<size_t>(slot) * Hy41Config::kDflyNumLayers +
          static_cast<size_t>(dfly_idx)) *
             Hy41Config::kDflyBlockSize +
         static_cast<size_t>(t)) *
            kTopK);
    const int tid = static_cast<int>(threadIdx.x);
    dst[tid] = src[tid];
    dst[tid + 256] = src[tid + 256];
}

// 为批量 DFly2.1 草稿收集连续的锚点隐藏状态与 5 个目标层稀疏索引（单次核函数启动）。
__global__ __launch_bounds__(256, 4) void hy41_gather_dfly2_batch_inputs_kernel(
    const __nv_bfloat16* __restrict__ slot_hidden_base,     // [max_swa_slots, 8, 3072]
    const int32_t* __restrict__ slot_dfly_indices_base,     // [max_swa_slots, 5, 8, 2048]
    const int32_t* __restrict__ dev_swa_slots,              // [batch_size]
    __nv_bfloat16* __restrict__ out_h_prev,                 // [batch_size, 3072]
    int32_t* __restrict__ out_sparse_indices,               // [5, batch_size, 2048]
    int batch_size) {
    const int task = static_cast<int>(blockIdx.x); // 0: h_prev, 1..5: dfly layer sparse indices
    const int b = static_cast<int>(blockIdx.y);
    if (b >= batch_size || task > static_cast<int>(Hy41Config::kDflyNumLayers)) return;
    const int slot = __ldg(&dev_swa_slots[b]);
    const int tid = static_cast<int>(threadIdx.x);

    if (task == 0) {
        constexpr int kHidden = static_cast<int>(Hy41Config::kHiddenSize);
        constexpr int kVec = kHidden / 8; // 384 uint4
        const auto* src = reinterpret_cast<const uint4*>(
            slot_hidden_base + static_cast<size_t>(slot) * Hy41Config::kDflyBlockSize * kHidden);
        auto* dst = reinterpret_cast<uint4*>(out_h_prev + static_cast<size_t>(b) * kHidden);
        for (int i = tid; i < kVec; i += 256) {
            dst[i] = src[i];
        }
    } else {
        constexpr int kTopK = static_cast<int>(Hy41Config::kIndexerCandidateTopK);
        const int df_i = task - 1;
        const auto* src = reinterpret_cast<const int4*>(
            slot_dfly_indices_base +
            (static_cast<size_t>(slot) * Hy41Config::kDflyNumLayers + static_cast<size_t>(df_i)) *
                Hy41Config::kDflyBlockSize * kTopK);
        auto* dst = reinterpret_cast<int4*>(
            out_sparse_indices +
            (static_cast<size_t>(df_i) * static_cast<size_t>(batch_size) + static_cast<size_t>(b)) *
                kTopK);
        dst[tid] = src[tid];
        dst[tid + 256] = src[tid + 256];
    }
}

// 复制单页跨 12 层的定长连续元素块（用于 SessionPool 页写时复制）。
__global__ void hy41_copy_strided_bytes_kernel(
    const uint8_t* __restrict__ src_base,
    uint8_t* __restrict__ dst_base,
    size_t layer_stride_bytes,
    size_t src_page_off_bytes,
    size_t dst_page_off_bytes,
    size_t copy_bytes_per_layer,
    int num_layers) {
    const int layer = static_cast<int>(blockIdx.y);
    if (layer >= num_layers) return;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = static_cast<size_t>(layer) * layer_stride_bytes;
    if (idx < copy_bytes_per_layer) {
        dst_base[base + dst_page_off_bytes + idx] = src_base[base + src_page_off_bytes + idx];
    }
}

inline int hy41_dfly_target_idx(size_t layer_idx) noexcept {
    for (size_t i = 0; i < Hy41Config::kDflyNumLayers; ++i) {
        if (Hy41Config::kDflyTargetLayers[i] == layer_idx) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

inline int hy41_decode_idx_bucket(int max_groups) noexcept {
    if (max_groups <= 511) return 0;
    if (max_groups <= 1024) return 1;
    if (max_groups <= 4096) return 2;
    if (max_groups <= 16384) return 3;
    if (max_groups <= 65536) return 4;
    return -1; // 超长上下文回退动态批量路径
}

inline int hy41_decode_bucket_max_groups(int bucket) noexcept {
    switch (bucket) {
        case 0: return 511;
        case 1: return 1024;
        case 2: return 4096;
        case 3: return 16384;
        case 4: return 65536;
        default: return 511;
    }
}

inline int hy41_decode_bucket_max_seq_len(int bucket) noexcept {
    switch (bucket) {
        case 0: return 2048;
        case 1: return 4096;
        case 2: return 16384;
        case 3: return 65536;
        case 4: return 262144;
        default: return 2048;
    }
}

inline bool hy41_is_graph_batch_size(int b) noexcept {
    return b == 1 || b == 2 || b == 3 || b == 4 || b == 6 ||
           b == 8 || b == 12 || b == 16 || b == 24 || b == 32;
}

inline bool hy41_env_disables_graph() noexcept {
    const char* v = std::getenv("Q4_HY41_DISABLE_GRAPH");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool hy41_env_disables_dfly2_graph() noexcept {
    const char* v = std::getenv("Q4_HY41_DISABLE_DFLY2_GRAPH");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool hy41_shared_aux_stream_enabled() noexcept {
    const char* v = std::getenv("Q4_HY41_SHARED_AUX_STREAM");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

struct DecodeGraphKey {
    int batch_size = 0;
    int idx_bucket = 0;
    int head_mode = 0; // 0: 贪心, 1: 融合 Top-K(<=32), 2: 融合 Top-K(<=64), 3: 无词表头（仅捕获 42 层主体）
    bool engram_masked = false;

    bool operator==(const DecodeGraphKey&) const noexcept = default;
};

struct DecodeGraphEntry {
    DecodeGraphKey key{};
    int seen_count = 0;
    bool capture_failed = false;
    bool captured = false;
    std::array<cudaGraphExec_t, kHy41GraphSegments> seg_execs{};
};

struct Dfly2DraftGraphKey {
    int batch_size = 0;
    int num_slots = 0;
    int idx_bucket = 0;
    bool is_greedy = true;

    bool operator==(const Dfly2DraftGraphKey&) const noexcept = default;
};

struct Dfly2DraftGraphEntry {
    Dfly2DraftGraphKey key{};
    int seen_count = 0;
    bool capture_failed = false;
    bool captured = false;
    cudaGraphExec_t exec = nullptr;
};

struct Dfly2VerifyGraphKey {
    int batch_size = 0;
    int num_slots = 0;
    int idx_bucket = 0;
    int head_mode = 0; // 0: 全批贪心, 1: 随机或混合采样

    bool operator==(const Dfly2VerifyGraphKey&) const noexcept = default;
};

struct Dfly2VerifyGraphEntry {
    Dfly2VerifyGraphKey key{};
    int seen_count = 0;
    bool capture_failed = false;
    bool captured = false;
    std::array<cudaGraphExec_t, kHy41GraphSegments> seg_execs{};
};

} // namespace

struct Hy41Engine::Impl {
    struct IhcNextBranchSpec {
        const float* hc_fn = nullptr;
        const float* hc_base = nullptr;
        const float* hc_scale = nullptr;
        const __nv_bfloat16* norm_weight = nullptr;
    };

    Hy41EngineConfig cfg{};
    Hy41EngineMemoryPlan plan{};
    Hy41Weights& weights;
    bool fused_ihc_enabled = true;
    std::optional<size_t> explicit_prefill_score_cap_bytes{};

    CudaStream primary_stream{};
    CudaStream aux_stream{};
    CudaStream transfer_stream{};
    CudaStream engram_copy_stream{};
    CublasHandle blas{};
    CublasHandle aux_blas{};
    CudaEvent aux_fork_ev{};
    CudaEvent aux_join_ev{};

    // 12 层稀疏层分页 KV 缓存池（BF16 或 FP8）+ 分页 IndexPool 压缩组键池。
    CudaDeviceBuffer<__nv_bfloat16> sparse_kv_bf16{};
    CudaDeviceBuffer<uint8_t> sparse_kv_fp8_latent{};
    CudaDeviceBuffer<float> sparse_kv_fp8_scales{};
    CudaDeviceBuffer<__nv_bfloat16> sparse_kv_fp8_rope{};
    CudaDeviceBuffer<__nv_bfloat16> indexpool_group_keys{}; // [12, max_kv_pages * 64, 128]

    // 30 层 SWA-512 滑窗环形页池（每槽 8 页 = 2048 token）。
    CudaDeviceBuffer<__nv_bfloat16> swa_kv_bf16{};
    CudaDeviceBuffer<uint8_t> swa_kv_fp8_latent{};
    CudaDeviceBuffer<float> swa_kv_fp8_scales{};
    CudaDeviceBuffer<__nv_bfloat16> swa_kv_fp8_rope{};

    // 每槽固定 SWA 环形页表 [max_swa_slots, kHy41MaxPagesPerSeq]。
    CudaDeviceBuffer<int32_t> swa_page_tables{};

    // 每槽最近 16 个 token 键环形缓冲 [max_swa_slots, 12, 16, 128] BF16。
    CudaDeviceBuffer<__nv_bfloat16> recent_token_keys{};
    struct SlotPosHistory {
        std::array<int32_t, kHy41RecentTokenKeyRing> pos_t{};
        std::array<int32_t, kHy41RecentTokenKeyRing> pos_h{};
        std::array<int32_t, kHy41RecentTokenKeyRing> pos_w{};
    };
    std::vector<SlotPosHistory> slot_pos_history{};

    // 每槽保存最后隐藏状态 [max_swa_slots, 8, 3072] 与 5 个 DFly2 目标稀疏层索引 [max_swa_slots, 5, 8, 2048]。
    CudaDeviceBuffer<__nv_bfloat16> slot_last_hiddens{};
    CudaDeviceBuffer<int32_t> slot_dfly_sparse_indices{};

    // 单序列（预填充/通用）锁页主机与持久化设备元数据缓冲（零每步堆分配、零可分页拷贝）。
    CudaPinnedBuffer<int32_t> host_token_ids{};
    CudaPinnedBuffer<int32_t> host_pos_t{};
    CudaPinnedBuffer<int32_t> host_pos_h{};
    CudaPinnedBuffer<int32_t> host_pos_w{};
    CudaPinnedBuffer<int32_t> host_query_positions{};
    CudaPinnedBuffer<int32_t> host_query_positions_rel{};
    CudaPinnedBuffer<int32_t> host_page_table{};
    CudaPinnedBuffer<int32_t> host_img_slot_indices{};
    CudaPinnedBuffer<int32_t> host_group_pos_t{};
    CudaPinnedBuffer<int32_t> host_group_pos_h{};
    CudaPinnedBuffer<int32_t> host_group_pos_w{};
    CudaPinnedBuffer<int32_t> host_out_token_ids{};
    CudaPinnedBuffer<int32_t> host_single_num_groups{};
    CudaPinnedBuffer<int32_t> host_prefill_q2s{};
    CudaPinnedBuffer<int32_t> host_prefill_swa_slots{};
    CudaPinnedBuffer<int32_t> host_prefill_num_groups{};
    CudaPinnedBuffer<float> host_single_temp{};
    CudaPinnedBuffer<int32_t> host_single_topk{};
    CudaPinnedBuffer<float> host_single_topp{};
    CudaPinnedBuffer<double> host_single_u{};

    CudaDeviceBuffer<int32_t> dev_token_ids{};
    CudaDeviceBuffer<int32_t> dev_pos_t{};
    CudaDeviceBuffer<int32_t> dev_pos_h{};
    CudaDeviceBuffer<int32_t> dev_pos_w{};
    CudaDeviceBuffer<int32_t> dev_query_positions{};
    CudaDeviceBuffer<int32_t> dev_query_positions_rel{};
    CudaDeviceBuffer<int32_t> dev_page_table{};
    CudaDeviceBuffer<int32_t> dev_img_slot_indices{};
    CudaDeviceBuffer<int32_t> dev_group_pos_t{};
    CudaDeviceBuffer<int32_t> dev_group_pos_h{};
    CudaDeviceBuffer<int32_t> dev_group_pos_w{};
    CudaDeviceBuffer<int32_t> dev_out_token_ids{};
    CudaDeviceBuffer<int32_t> dev_single_num_groups{};
    CudaDeviceBuffer<int32_t> dev_prefill_q2s{};
    CudaDeviceBuffer<int32_t> dev_prefill_swa_slots{};
    CudaDeviceBuffer<int32_t> dev_prefill_num_groups{};
    CudaDeviceBuffer<int32_t> dev_zero_seq_ids{};
    CudaDeviceBuffer<float> dev_single_temp{};
    CudaDeviceBuffer<int32_t> dev_single_topk{};
    CudaDeviceBuffer<float> dev_single_topp{};
    CudaDeviceBuffer<double> dev_single_u{};
    CudaDeviceBuffer<int32_t> dev_penalty_prompt_ids{};
    CudaDeviceBuffer<int32_t> dev_penalty_output_ids{};

    // 批量逐词解码（B = 1..32）单块元数据与分页页表（固定设备地址，支持 CUDA Graph）。
    CudaPinnedBuffer<Hy41DecodeMetaSlab> host_decode_meta{};
    CudaDeviceBuffer<Hy41DecodeMetaSlab> dev_decode_meta{};
    CudaPinnedBuffer<int32_t> host_batch_page_tables{};
    CudaDeviceBuffer<int32_t> dev_batch_page_tables{};

    // 4 层原生 16 位 BF16 Engram 后台异步预取流水线 + 固定图地址暂存区（覆盖 M <= 64）。
    std::unique_ptr<Hy41EngramPipeline> engram_pipeline{};
    std::array<CudaDeviceBuffer<__nv_bfloat16>, Hy41Config::kNumEngramLayers> dev_engram_graph_bf16{};
    std::array<CudaDeviceBuffer<uint8_t>, Hy41Config::kNumEngramLayers> dev_engram_graph_mask{};
    std::array<CudaEvent, Hy41Config::kNumEngramLayers> engram_graph_events{};
    std::vector<int32_t> engram_doc_offsets_host{};
    std::vector<int32_t> engram_seq_ids_host{};
    std::vector<int32_t> engram_tokens_host{};
    std::vector<int32_t> engram_start_pos_host{};
    std::vector<int32_t> engram_prev1_host{};
    std::vector<int32_t> engram_prev2_host{};

    // DFly2.1 单序列与批量（B = 1..8）零主机同步执行缓冲 + 零拷贝主机映射流式交接缓冲。
    Hy41Dfly2Runner dfly2_runner{};
    Hy41Dfly2BatchedWorkspace dfly2_batched_ws{};
    CudaPinnedBuffer<Dfly2BatchedMetaSlab> host_dfly2_batch_slab{};
    CudaDeviceBuffer<Dfly2BatchedMetaSlab> dev_dfly2_batch_slab{};
    CudaPinnedBuffer<Hy41Dfly2VerifyMetaSlab> host_dfly2_verify_meta{};
    CudaDeviceBuffer<Hy41Dfly2VerifyMetaSlab> dev_dfly2_verify_meta{};
    CudaPinnedBuffer<int32_t> host_dfly2_draft_counts{};
    CudaPinnedBuffer<Dfly2VerifyDeviceOutput> host_dfly2_verify_out{};
    CudaDeviceBuffer<int32_t> dev_dfly2_draft_tokens{};
    CudaDeviceBuffer<float> dev_dfly2_draft_confs{};
    CudaDeviceBuffer<int32_t> dev_dfly2_draft_counts{};
    CudaDeviceBuffer<Dfly2VerifyDeviceOutput> dev_dfly2_verify_out{};
    CudaDeviceBuffer<int32_t> dev_dfly2_verify_tokens{};
    CudaDeviceBuffer<int32_t> dev_dfly2_verify_pos_t{};
    CudaDeviceBuffer<int32_t> dev_dfly2_verify_pos_h{};
    CudaDeviceBuffer<int32_t> dev_dfly2_verify_pos_w{};
    CudaDeviceBuffer<__nv_bfloat16> dev_dfly2_batch_h_prev{};
    CudaDeviceBuffer<int32_t> dev_dfly2_batch_sparse_idx{};
    // cudaHostAllocMapped 锁页映射缓冲：GPU 草稿逐槽发布 token 与就绪计数，CPU 后台实时预取 Engram。
    int32_t* mapped_draft_tokens_host = nullptr;
    int32_t* mapped_draft_tokens_dev = nullptr;
    int32_t* mapped_draft_ready_slot_host = nullptr;
    int32_t* mapped_draft_ready_slot_dev = nullptr;

    // 分段解码与 DFly2.1 投机解码 CUDA Graph 缓存。
    bool graph_enabled = true;
    bool dfly2_graph_enabled = true;
    std::vector<DecodeGraphEntry> decode_graphs{};
    std::vector<Dfly2DraftGraphEntry> dfly2_draft_graphs{};
    std::vector<Dfly2VerifyGraphEntry> dfly2_verify_graphs{};

    // 临时显存池（推理期零 cudaMalloc）。
    std::unique_ptr<Arena> arena{};

    // 阶段耗时统计（启用时才分配 CUDA Event；关闭时零事件、零主机计时开销）。
    using Hy41StageProfiler =
        CudaStageProfiler<Hy41StageProfileId, &hy41_stage_profile_name, 2048>;

    struct OptionalStageScope {
        Hy41StageProfiler* prof = nullptr;
        cudaStream_t stream = nullptr;
        size_t idx = Hy41StageProfiler::kInvalidRecord;

        OptionalStageScope(Hy41StageProfiler& p, bool enabled, Hy41StageProfileId id, cudaStream_t s)
            : prof(enabled ? &p : nullptr),
              stream(s),
              idx(enabled ? p.begin(id, s) : Hy41StageProfiler::kInvalidRecord) {}

        ~OptionalStageScope() noexcept {
            if (prof != nullptr && idx != Hy41StageProfiler::kInvalidRecord) {
                try {
                    prof->end(idx, stream);
                } catch (...) {
                }
            }
        }

        OptionalStageScope(const OptionalStageScope&) = delete;
        OptionalStageScope& operator=(const OptionalStageScope&) = delete;
    };

    struct IndexPoolStageHookCtx {
        Hy41StageProfiler* profiler = nullptr;
        size_t active_idx = Hy41StageProfiler::kInvalidRecord;
    };

    static void on_indexpool_score_begin(void* ud, cudaStream_t s) {
        auto* ctx = static_cast<IndexPoolStageHookCtx*>(ud);
        ctx->active_idx = ctx->profiler->begin(Hy41StageProfileId::IndexPoolScore, s);
    }

    static void on_indexpool_score_end(void* ud, cudaStream_t s) {
        auto* ctx = static_cast<IndexPoolStageHookCtx*>(ud);
        ctx->profiler->end(ctx->active_idx, s);
        ctx->active_idx = Hy41StageProfiler::kInvalidRecord;
    }

    static void on_indexpool_select_begin(void* ud, cudaStream_t s) {
        auto* ctx = static_cast<IndexPoolStageHookCtx*>(ud);
        ctx->active_idx = ctx->profiler->begin(Hy41StageProfileId::IndexPoolSelect, s);
    }

    static void on_indexpool_select_end(void* ud, cudaStream_t s) {
        auto* ctx = static_cast<IndexPoolStageHookCtx*>(ud);
        ctx->profiler->end(ctx->active_idx, s);
        ctx->active_idx = Hy41StageProfiler::kInvalidRecord;
    }

    Hy41IndexPoolTimingHooks make_indexpool_timing_hooks(IndexPoolStageHookCtx& ctx) noexcept {
        ctx.profiler = &stage_profiler;
        ctx.active_idx = Hy41StageProfiler::kInvalidRecord;
        Hy41IndexPoolTimingHooks hooks{};
        hooks.user_data = &ctx;
        hooks.on_score_begin = &Impl::on_indexpool_score_begin;
        hooks.on_score_end = &Impl::on_indexpool_score_end;
        hooks.on_select_begin = &Impl::on_indexpool_select_begin;
        hooks.on_select_end = &Impl::on_indexpool_select_end;
        return hooks;
    }

    mutable std::mutex stage_profile_mu_{};
    std::atomic<bool> stage_profile_enabled{false};
    Hy41StageProfiler stage_profiler{};
    StageTimingEntry cpu_engram_wait_entry{
        hy41_stage_profile_name(Hy41StageProfileId::EngramCpuWait)};
    StageTimingEntry cpu_host_sync_entry{
        hy41_stage_profile_name(Hy41StageProfileId::HostSync)};
    size_t last_indexpool_score_rounds = 0;
    size_t last_scratch_peak_bytes = 0;

    void record_cpu_wait_us(Hy41StageProfileId id, double us) {
        std::lock_guard<std::mutex> lock(stage_profile_mu_);
        if (id == Hy41StageProfileId::EngramCpuWait) {
            cpu_engram_wait_entry.record(us);
        } else if (id == Hy41StageProfileId::HostSync) {
            cpu_host_sync_entry.record(us);
        }
    }

    void sync_stream_profiled(cudaStream_t stream, bool prof_on) {
        if (!prof_on) {
            Q4_CHECK(cudaStreamSynchronize(stream));
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        Q4_CHECK(cudaStreamSynchronize(stream));
        const double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count();
        record_cpu_wait_us(Hy41StageProfileId::HostSync, us);
    }

    void flush_stage_profile_step(cudaStream_t stream, bool prof_on) {
        if (!prof_on) return;
        std::lock_guard<std::mutex> lock(stage_profile_mu_);
        stage_profiler.flush_step(stream, hy41_stage_profile_sub_stage_mask());
    }

    explicit Impl(Hy41Weights& resident_weights) : weights(resident_weights) {}

    void initialize(Hy41EngineConfig c, ColdStartProfile* cold_start) {
        cfg = std::move(c);
        StartupTimer total_timer;
        if (cfg.max_batch_size == 0) cfg.max_batch_size = 1;
        if (cfg.max_batch_size > kHy41MaxDecodeBatch) cfg.max_batch_size = kHy41MaxDecodeBatch;
        if (cfg.max_batched_tokens == 0) cfg.max_batched_tokens = 1024;
        if (cfg.max_kv_pages < 2u) cfg.max_kv_pages = 2u;
        if (cfg.max_swa_slots < cfg.max_batch_size + 2u) {
            cfg.max_swa_slots = cfg.max_batch_size + 2u;
        }
        if (cfg.prefill_indexpool_score_cap_bytes > 0u) {
            explicit_prefill_score_cap_bytes = align256(std::clamp(
                cfg.prefill_indexpool_score_cap_bytes,
                kHy41DefaultIndexPoolScoreCapBytes,
                kHy41MaxIndexPoolScoreCapBytes));
        } else {
            explicit_prefill_score_cap_bytes =
                hy41_parse_explicit_indexpool_score_cap_bytes_from_env();
        }
        cfg.prefill_indexpool_score_cap_bytes =
            resolve_config_prefill_indexpool_score_cap_bytes(cfg);
        fused_ihc_enabled = hy41_fused_ihc_enabled_from_env();
        if (hy41_env_disables_graph()) {
            cfg.enable_cuda_graph = false;
            cfg.enable_dfly2_graph = false;
        }
        if (hy41_env_disables_dfly2_graph()) {
            cfg.enable_dfly2_graph = false;
        }
        graph_enabled = cfg.enable_cuda_graph;
        dfly2_graph_enabled = cfg.enable_cuda_graph && cfg.enable_dfly2_graph;
        stage_profile_enabled.store(cfg.enable_stage_profile, std::memory_order_release);
        stage_profiler.set_enabled(cfg.enable_stage_profile);
        cpu_engram_wait_entry =
            StageTimingEntry{hy41_stage_profile_name(Hy41StageProfileId::EngramCpuWait)};
        cpu_host_sync_entry =
            StageTimingEntry{hy41_stage_profile_name(Hy41StageProfileId::HostSync)};

        plan = plan_hy41_engine_memory(cfg);

        primary_stream = CudaStream::create(cudaStreamNonBlocking);
        aux_stream = CudaStream::create(cudaStreamNonBlocking);
        transfer_stream = CudaStream::create(cudaStreamNonBlocking);
        engram_copy_stream = CudaStream::create(cudaStreamNonBlocking);
        blas = CublasHandle::create();
        blas.bind(primary_stream.get());
        aux_blas = CublasHandle::create();
        aux_blas.bind(aux_stream.get());
        aux_fork_ev = CudaEvent::create(cudaEventDisableTiming);
        aux_join_ev = CudaEvent::create(cudaEventDisableTiming);

        if (cold_start) {
            Hy41LoadOptions lo{};
            lo.load_vision = cfg.load_vision;
            lo.load_dfly2 = cfg.load_dfly2;
            lo.load_engram = cfg.load_engram;
            weights = Hy41Weights::load(cfg.model_dir, lo);
            cold_start->index_scan_ms = weights.stats().index_scan_ms;
            cold_start->weights_h2d_ms = weights.stats().weights_h2d_ms;
            cold_start->loaded_weight_bytes = weights.stats().loaded_gpu_bytes;
        }

        StartupTimer pool_timer;
        allocate_pools();
        if (cold_start) {
            cold_start->pool_alloc_ms = pool_timer.elapsed_ms();
            cold_start->total_ms = total_timer.elapsed_ms();
        }
    }

    ~Impl() noexcept {
        destroy_decode_graphs();
        destroy_dfly2_graphs();
        // Join the Engram poller before freeing the mapped DFly2 buffers it reads.
        engram_pipeline.reset();
        if (mapped_draft_tokens_host != nullptr) {
            (void)cudaFreeHost(mapped_draft_tokens_host);
            mapped_draft_tokens_host = nullptr;
            mapped_draft_tokens_dev = nullptr;
        }
        if (mapped_draft_ready_slot_host != nullptr) {
            (void)cudaFreeHost(mapped_draft_ready_slot_host);
            mapped_draft_ready_slot_host = nullptr;
            mapped_draft_ready_slot_dev = nullptr;
        }
    }

    void destroy_decode_graphs() noexcept {
        for (auto& entry : decode_graphs) {
            for (auto& exec : entry.seg_execs) {
                if (exec != nullptr) {
                    (void)cudaGraphExecDestroy(exec);
                    exec = nullptr;
                }
            }
            entry.captured = false;
        }
        decode_graphs.clear();
    }

    void destroy_dfly2_graphs() noexcept {
        for (auto& entry : dfly2_draft_graphs) {
            if (entry.exec != nullptr) {
                (void)cudaGraphExecDestroy(entry.exec);
                entry.exec = nullptr;
            }
            entry.captured = false;
        }
        dfly2_draft_graphs.clear();
        for (auto& entry : dfly2_verify_graphs) {
            for (auto& exec : entry.seg_execs) {
                if (exec != nullptr) {
                    (void)cudaGraphExecDestroy(exec);
                    exec = nullptr;
                }
            }
            entry.captured = false;
        }
        dfly2_verify_graphs.clear();
    }

    void allocate_pools() {
        const size_t sparse_slots = plan.max_kv_pages * kHy41PageTokens;
        const size_t swa_slots = plan.max_swa_slots * kHy41SwaRingCapacity;

        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            sparse_kv_bf16.allocate(Hy41Config::kNumSparseLayers * sparse_slots *
                                    Hy41Config::kKvCompressedDim);
            swa_kv_bf16.allocate(Hy41Config::kNumSwaLayers * swa_slots *
                                 Hy41Config::kKvCompressedDim);
        } else {
            sparse_kv_fp8_latent.allocate(Hy41Config::kNumSparseLayers * sparse_slots *
                                          Hy41Config::kKvLoraRank);
            sparse_kv_fp8_scales.allocate(Hy41Config::kNumSparseLayers * sparse_slots *
                                          static_cast<size_t>(kMlaKvFp8ScaleGroups));
            sparse_kv_fp8_rope.allocate(Hy41Config::kNumSparseLayers * sparse_slots *
                                        Hy41Config::kQkRopeHeadDim);

            swa_kv_fp8_latent.allocate(Hy41Config::kNumSwaLayers * swa_slots *
                                       Hy41Config::kKvLoraRank);
            swa_kv_fp8_scales.allocate(Hy41Config::kNumSwaLayers * swa_slots *
                                       static_cast<size_t>(kMlaKvFp8ScaleGroups));
            swa_kv_fp8_rope.allocate(Hy41Config::kNumSwaLayers * swa_slots *
                                     Hy41Config::kQkRopeHeadDim);
        }

        indexpool_group_keys.allocate(Hy41Config::kNumSparseLayers * plan.max_kv_pages *
                                      kHy41GroupsPerPage * Hy41Config::kIndexerHeadDim);

        // 初始化每槽固定 SWA 环形页表：逻辑页 p -> swa_slot * 8 + (p % 8)。
        std::vector<int32_t> h_swa_pt(plan.max_swa_slots * kHy41MaxPagesPerSeq);
        for (size_t s = 0; s < plan.max_swa_slots; ++s) {
            for (size_t p = 0; p < kHy41MaxPagesPerSeq; ++p) {
                h_swa_pt[s * kHy41MaxPagesPerSeq + p] =
                    static_cast<int32_t>(s * kHy41SwaRingPages + (p % kHy41SwaRingPages));
            }
        }
        swa_page_tables.allocate(h_swa_pt.size());
        Q4_CHECK(cudaMemcpy(swa_page_tables.data(), h_swa_pt.data(),
                            h_swa_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        recent_token_keys.allocate(plan.max_swa_slots * Hy41Config::kNumSparseLayers *
                                   kHy41RecentTokenKeyRing * Hy41Config::kIndexerHeadDim);
        slot_pos_history.resize(plan.max_swa_slots);

        slot_last_hiddens.allocate(plan.max_swa_slots * Hy41Config::kDflyBlockSize *
                                   Hy41Config::kHiddenSize);
        slot_dfly_sparse_indices.allocate(plan.max_swa_slots * Hy41Config::kDflyNumLayers *
                                          Hy41Config::kDflyBlockSize *
                                          Hy41Config::kIndexerCandidateTopK);

        const size_t max_toks = std::max<size_t>(cfg.max_batched_tokens, kHy41SafePrefillChunk);
        const size_t max_grp_pos = (max_toks / 4u) + 4u;
        const size_t out_tok_cap = std::max<size_t>(max_toks, 64u);

        host_token_ids.allocate(max_toks);
        host_pos_t.allocate(max_toks);
        host_pos_h.allocate(max_toks);
        host_pos_w.allocate(max_toks);
        host_query_positions.allocate(max_toks);
        host_query_positions_rel.allocate(max_toks);
        host_page_table.allocate(kHy41MaxPagesPerSeq);
        host_img_slot_indices.allocate(max_toks);
        host_group_pos_t.allocate(max_grp_pos);
        host_group_pos_h.allocate(max_grp_pos);
        host_group_pos_w.allocate(max_grp_pos);
        host_out_token_ids.allocate(out_tok_cap);
        host_single_num_groups.allocate(1u);
        host_prefill_q2s.allocate(max_toks);
        host_prefill_swa_slots.allocate(kHy41MaxDecodeBatch);
        host_prefill_num_groups.allocate(kHy41MaxDecodeBatch);
        host_single_temp.allocate(out_tok_cap);
        host_single_topk.allocate(out_tok_cap);
        host_single_topp.allocate(out_tok_cap);
        host_single_u.allocate(out_tok_cap);

        dev_token_ids.allocate(max_toks);
        dev_pos_t.allocate(max_toks);
        dev_pos_h.allocate(max_toks);
        dev_pos_w.allocate(max_toks);
        dev_query_positions.allocate(max_toks);
        dev_query_positions_rel.allocate(max_toks);
        dev_page_table.allocate(kHy41MaxPagesPerSeq);
        dev_img_slot_indices.allocate(max_toks);
        dev_group_pos_t.allocate(max_grp_pos);
        dev_group_pos_h.allocate(max_grp_pos);
        dev_group_pos_w.allocate(max_grp_pos);
        dev_out_token_ids.allocate(out_tok_cap);
        dev_single_num_groups.allocate(1u);
        dev_prefill_q2s.allocate(max_toks);
        dev_prefill_swa_slots.allocate(kHy41MaxDecodeBatch);
        dev_prefill_num_groups.allocate(kHy41MaxDecodeBatch);
        dev_zero_seq_ids.allocate(max_toks);
        Q4_CHECK(cudaMemset(dev_zero_seq_ids.data(), 0, max_toks * sizeof(int32_t)));
        dev_single_temp.allocate(out_tok_cap);
        dev_single_topk.allocate(out_tok_cap);
        dev_single_topp.allocate(out_tok_cap);
        dev_single_u.allocate(out_tok_cap);

        host_decode_meta.allocate(1u);
        dev_decode_meta.allocate(1u);
        host_batch_page_tables.allocate(kHy41MaxDecodeBatch * kHy41MaxPagesPerSeq);
        dev_batch_page_tables.allocate(kHy41MaxDecodeBatch * kHy41MaxPagesPerSeq);

        if (weights.has_engram()) {
            engram_pipeline = std::make_unique<Hy41EngramPipeline>(
                std::max<size_t>(cfg.engram_gather_threads, 1u));
            engram_pipeline->ensure_capacity(max_toks);
            for (size_t s = 0; s < Hy41Config::kNumEngramLayers; ++s) {
                dev_engram_graph_bf16[s].allocate(
                    kHy41MaxGraphEngramTokens * Hy41Config::kEngramEmbedDim);
                dev_engram_graph_mask[s].allocate(kHy41MaxGraphEngramTokens);
                engram_graph_events[s] = CudaEvent::create(cudaEventDisableTiming);
            }
            engram_doc_offsets_host.reserve(max_toks);
            engram_seq_ids_host.reserve(max_toks);
            engram_tokens_host.reserve(max_toks);
            engram_start_pos_host.reserve(kHy41MaxDecodeBatch);
            engram_prev1_host.reserve(kHy41MaxDecodeBatch);
            engram_prev2_host.reserve(kHy41MaxDecodeBatch);
        }

        if (weights.has_dfly2()) {
            const size_t df_batch = std::clamp<size_t>(cfg.max_batch_size, 1u, kDfly2MaxBatchSize);
            dfly2_runner.init(Hy41Config::kDflyNumDraftSlots);
            dfly2_batched_ws.init(df_batch, Hy41Config::kDflyNumDraftSlots);

            host_dfly2_batch_slab.allocate(1u);
            dev_dfly2_batch_slab.allocate(1u);
            host_dfly2_verify_meta.allocate(1u);
            dev_dfly2_verify_meta.allocate(1u);
            host_dfly2_draft_counts.allocate(kDfly2MaxBatchSize);
            host_dfly2_verify_out.allocate(kDfly2MaxBatchSize);

            dev_dfly2_draft_tokens.allocate(kDfly2MaxBatchSize * Hy41Config::kDflyNumDraftSlots);
            dev_dfly2_draft_confs.allocate(kDfly2MaxBatchSize * Hy41Config::kDflyNumDraftSlots);
            dev_dfly2_draft_counts.allocate(kDfly2MaxBatchSize);
            dev_dfly2_verify_out.allocate(kDfly2MaxBatchSize);
            dev_dfly2_verify_tokens.allocate(kDfly2MaxBatchSize * Hy41Config::kDflyBlockSize);
            dev_dfly2_verify_pos_t.allocate(kDfly2MaxBatchSize * Hy41Config::kDflyBlockSize);
            dev_dfly2_verify_pos_h.allocate(kDfly2MaxBatchSize * Hy41Config::kDflyBlockSize);
            dev_dfly2_verify_pos_w.allocate(kDfly2MaxBatchSize * Hy41Config::kDflyBlockSize);
            dev_dfly2_batch_h_prev.allocate(kDfly2MaxBatchSize * Hy41Config::kHiddenSize);
            dev_dfly2_batch_sparse_idx.allocate(
                Hy41Config::kDflyNumLayers * kDfly2MaxBatchSize * Hy41Config::kIndexerCandidateTopK);

            const size_t mapped_tok_bytes =
                kDfly2MaxBatchSize * Hy41Config::kDflyNumDraftSlots * sizeof(int32_t);
            Q4_CHECK(cudaHostAlloc(
                reinterpret_cast<void**>(&mapped_draft_tokens_host),
                mapped_tok_bytes, cudaHostAllocMapped));
            Q4_CHECK(cudaHostGetDevicePointer(
                reinterpret_cast<void**>(&mapped_draft_tokens_dev),
                mapped_draft_tokens_host, 0u));
            std::memset(mapped_draft_tokens_host, 0, mapped_tok_bytes);

            Q4_CHECK(cudaHostAlloc(
                reinterpret_cast<void**>(&mapped_draft_ready_slot_host),
                64u, cudaHostAllocMapped));
            Q4_CHECK(cudaHostGetDevicePointer(
                reinterpret_cast<void**>(&mapped_draft_ready_slot_dev),
                mapped_draft_ready_slot_host, 0u));
            *mapped_draft_ready_slot_host = 0;
        }

        arena = std::make_unique<Arena>(plan.scratch_arena_bytes);
    }

    Hy41KvCacheDeviceView make_sparse_kv_view(int sparse_idx,
                                              const int32_t* page_table_dev,
                                              int num_tokens) const noexcept {
        Hy41KvCacheDeviceView v{};
        v.dtype = cfg.kv_dtype;
        v.num_tokens = num_tokens;
        v.page_table = page_table_dev;
        v.page_size = static_cast<int>(kHy41PageTokens);
        const size_t slots_per_layer = plan.max_kv_pages * kHy41PageTokens;
        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            v.kv_bf16 = sparse_kv_bf16.data() +
                        static_cast<size_t>(sparse_idx) * slots_per_layer *
                            Hy41Config::kKvCompressedDim;
        } else {
            v.latent_fp8 = sparse_kv_fp8_latent.data() +
                           static_cast<size_t>(sparse_idx) * slots_per_layer *
                               Hy41Config::kKvLoraRank;
            v.latent_scales = sparse_kv_fp8_scales.data() +
                              static_cast<size_t>(sparse_idx) * slots_per_layer *
                                  static_cast<size_t>(kMlaKvFp8ScaleGroups);
            v.k_rope_bf16 = sparse_kv_fp8_rope.data() +
                            static_cast<size_t>(sparse_idx) * slots_per_layer *
                                Hy41Config::kQkRopeHeadDim;
        }
        return v;
    }

    Hy41KvCacheDeviceMutView make_sparse_kv_mut_view(int sparse_idx,
                                                     const int32_t* page_table_dev) noexcept {
        Hy41KvCacheDeviceMutView v{};
        v.dtype = cfg.kv_dtype;
        v.page_table = page_table_dev;
        v.page_size = static_cast<int>(kHy41PageTokens);
        const size_t slots_per_layer = plan.max_kv_pages * kHy41PageTokens;
        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            v.kv_bf16 = sparse_kv_bf16.data() +
                        static_cast<size_t>(sparse_idx) * slots_per_layer *
                            Hy41Config::kKvCompressedDim;
        } else {
            v.latent_fp8 = sparse_kv_fp8_latent.data() +
                           static_cast<size_t>(sparse_idx) * slots_per_layer *
                               Hy41Config::kKvLoraRank;
            v.latent_scales = sparse_kv_fp8_scales.data() +
                              static_cast<size_t>(sparse_idx) * slots_per_layer *
                                  static_cast<size_t>(kMlaKvFp8ScaleGroups);
            v.k_rope_bf16 = sparse_kv_fp8_rope.data() +
                            static_cast<size_t>(sparse_idx) * slots_per_layer *
                                Hy41Config::kQkRopeHeadDim;
        }
        return v;
    }

    Hy41KvCacheDeviceView make_swa_kv_view(int swa_layer_idx,
                                           int32_t swa_slot,
                                           int num_tokens) const noexcept {
        Hy41KvCacheDeviceView v{};
        v.dtype = cfg.kv_dtype;
        v.num_tokens = num_tokens;
        v.page_table = swa_page_tables.data() +
                       static_cast<size_t>(swa_slot) * kHy41MaxPagesPerSeq;
        v.page_size = static_cast<int>(kHy41PageTokens);
        const size_t slots_per_layer = plan.max_swa_slots * kHy41SwaRingCapacity;
        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            v.kv_bf16 = swa_kv_bf16.data() +
                        static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                            Hy41Config::kKvCompressedDim;
        } else {
            v.latent_fp8 = swa_kv_fp8_latent.data() +
                           static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                               Hy41Config::kKvLoraRank;
            v.latent_scales = swa_kv_fp8_scales.data() +
                              static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                                  static_cast<size_t>(kMlaKvFp8ScaleGroups);
            v.k_rope_bf16 = swa_kv_fp8_rope.data() +
                            static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                                Hy41Config::kQkRopeHeadDim;
        }
        return v;
    }

    Hy41KvCacheDeviceMutView make_swa_kv_mut_view(int swa_layer_idx,
                                                  int32_t swa_slot) noexcept {
        Hy41KvCacheDeviceMutView v{};
        v.dtype = cfg.kv_dtype;
        v.page_table = swa_page_tables.data() +
                       static_cast<size_t>(swa_slot) * kHy41MaxPagesPerSeq;
        v.page_size = static_cast<int>(kHy41PageTokens);
        const size_t slots_per_layer = plan.max_swa_slots * kHy41SwaRingCapacity;
        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            v.kv_bf16 = swa_kv_bf16.data() +
                        static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                            Hy41Config::kKvCompressedDim;
        } else {
            v.latent_fp8 = swa_kv_fp8_latent.data() +
                           static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                               Hy41Config::kKvLoraRank;
            v.latent_scales = swa_kv_fp8_scales.data() +
                              static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                                  static_cast<size_t>(kMlaKvFp8ScaleGroups);
            v.k_rope_bf16 = swa_kv_fp8_rope.data() +
                            static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                                Hy41Config::kQkRopeHeadDim;
        }
        return v;
    }

    Hy41BatchedKvCacheDeviceView make_batched_sparse_kv_view(
        int sparse_idx,
        const int32_t* page_tables_dev,
        const int32_t* dev_seq_lens,
        const int32_t* query_to_seq,
        int num_seqs,
        int max_seq_len_bound) const noexcept {
        Hy41BatchedKvCacheDeviceView v{};
        v.dtype = cfg.kv_dtype;
        v.page_tables = page_tables_dev;
        v.max_pages_per_seq = static_cast<int>(kHy41MaxPagesPerSeq);
        v.page_size = static_cast<int>(kHy41PageTokens);
        v.dev_seq_lens = dev_seq_lens;
        v.query_to_seq = query_to_seq;
        v.seq_page_table_rows = nullptr;
        v.num_seqs = num_seqs;
        v.max_seq_len_bound = max_seq_len_bound;
        const size_t slots_per_layer = plan.max_kv_pages * kHy41PageTokens;
        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            v.kv_bf16 = sparse_kv_bf16.data() +
                        static_cast<size_t>(sparse_idx) * slots_per_layer *
                            Hy41Config::kKvCompressedDim;
        } else {
            v.latent_fp8 = sparse_kv_fp8_latent.data() +
                           static_cast<size_t>(sparse_idx) * slots_per_layer *
                               Hy41Config::kKvLoraRank;
            v.latent_scales = sparse_kv_fp8_scales.data() +
                              static_cast<size_t>(sparse_idx) * slots_per_layer *
                                  static_cast<size_t>(kMlaKvFp8ScaleGroups);
            v.k_rope_bf16 = sparse_kv_fp8_rope.data() +
                            static_cast<size_t>(sparse_idx) * slots_per_layer *
                                Hy41Config::kQkRopeHeadDim;
        }
        return v;
    }

    Hy41BatchedKvCacheDeviceMutView make_batched_sparse_kv_mut_view(
        int sparse_idx,
        const int32_t* page_tables_dev,
        const int32_t* token_to_seq,
        const int32_t* dev_write_positions) noexcept {
        Hy41BatchedKvCacheDeviceMutView v{};
        v.dtype = cfg.kv_dtype;
        v.page_tables = page_tables_dev;
        v.max_pages_per_seq = static_cast<int>(kHy41MaxPagesPerSeq);
        v.page_size = static_cast<int>(kHy41PageTokens);
        v.token_to_seq = token_to_seq;
        v.seq_page_table_rows = nullptr;
        v.dev_write_positions = dev_write_positions;
        const size_t slots_per_layer = plan.max_kv_pages * kHy41PageTokens;
        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            v.kv_bf16 = sparse_kv_bf16.data() +
                        static_cast<size_t>(sparse_idx) * slots_per_layer *
                            Hy41Config::kKvCompressedDim;
        } else {
            v.latent_fp8 = sparse_kv_fp8_latent.data() +
                           static_cast<size_t>(sparse_idx) * slots_per_layer *
                               Hy41Config::kKvLoraRank;
            v.latent_scales = sparse_kv_fp8_scales.data() +
                              static_cast<size_t>(sparse_idx) * slots_per_layer *
                                  static_cast<size_t>(kMlaKvFp8ScaleGroups);
            v.k_rope_bf16 = sparse_kv_fp8_rope.data() +
                            static_cast<size_t>(sparse_idx) * slots_per_layer *
                                Hy41Config::kQkRopeHeadDim;
        }
        return v;
    }

    Hy41BatchedKvCacheDeviceView make_batched_swa_kv_view(
        int swa_layer_idx,
        const int32_t* dev_swa_slots,
        const int32_t* dev_seq_lens,
        const int32_t* query_to_seq,
        int num_seqs,
        int max_seq_len_bound) const noexcept {
        Hy41BatchedKvCacheDeviceView v{};
        v.dtype = cfg.kv_dtype;
        v.page_tables = swa_page_tables.data();
        v.max_pages_per_seq = static_cast<int>(kHy41MaxPagesPerSeq);
        v.page_size = static_cast<int>(kHy41PageTokens);
        v.dev_seq_lens = dev_seq_lens;
        v.query_to_seq = query_to_seq;
        v.seq_page_table_rows = dev_swa_slots;
        v.num_seqs = num_seqs;
        v.max_seq_len_bound = max_seq_len_bound;
        const size_t slots_per_layer = plan.max_swa_slots * kHy41SwaRingCapacity;
        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            v.kv_bf16 = swa_kv_bf16.data() +
                        static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                            Hy41Config::kKvCompressedDim;
        } else {
            v.latent_fp8 = swa_kv_fp8_latent.data() +
                           static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                               Hy41Config::kKvLoraRank;
            v.latent_scales = swa_kv_fp8_scales.data() +
                              static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                                  static_cast<size_t>(kMlaKvFp8ScaleGroups);
            v.k_rope_bf16 = swa_kv_fp8_rope.data() +
                            static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                                Hy41Config::kQkRopeHeadDim;
        }
        return v;
    }

    Hy41BatchedKvCacheDeviceMutView make_batched_swa_kv_mut_view(
        int swa_layer_idx,
        const int32_t* dev_swa_slots,
        const int32_t* token_to_seq,
        const int32_t* dev_write_positions) noexcept {
        Hy41BatchedKvCacheDeviceMutView v{};
        v.dtype = cfg.kv_dtype;
        v.page_tables = swa_page_tables.data();
        v.max_pages_per_seq = static_cast<int>(kHy41MaxPagesPerSeq);
        v.page_size = static_cast<int>(kHy41PageTokens);
        v.token_to_seq = token_to_seq;
        v.seq_page_table_rows = dev_swa_slots;
        v.dev_write_positions = dev_write_positions;
        const size_t slots_per_layer = plan.max_swa_slots * kHy41SwaRingCapacity;
        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            v.kv_bf16 = swa_kv_bf16.data() +
                        static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                            Hy41Config::kKvCompressedDim;
        } else {
            v.latent_fp8 = swa_kv_fp8_latent.data() +
                           static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                               Hy41Config::kKvLoraRank;
            v.latent_scales = swa_kv_fp8_scales.data() +
                              static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                                  static_cast<size_t>(kMlaKvFp8ScaleGroups);
            v.k_rope_bf16 = swa_kv_fp8_rope.data() +
                            static_cast<size_t>(swa_layer_idx) * slots_per_layer *
                                Hy41Config::kQkRopeHeadDim;
        }
        return v;
    }

    __nv_bfloat16* indexpool_layer_pool(int sparse_idx) noexcept {
        return indexpool_group_keys.data() +
               static_cast<size_t>(sparse_idx) * plan.max_kv_pages * kHy41GroupsPerPage *
                   Hy41Config::kIndexerHeadDim;
    }

    __nv_bfloat16* slot_recent_ring(int32_t swa_slot, int sparse_idx) noexcept {
        return recent_token_keys.data() +
               (static_cast<size_t>(swa_slot) * Hy41Config::kNumSparseLayers +
                static_cast<size_t>(sparse_idx)) *
                   kHy41RecentTokenKeyRing * Hy41Config::kIndexerHeadDim;
    }

    __nv_bfloat16* slot_hidden_row(int32_t swa_slot, size_t row_idx) noexcept {
        return slot_last_hiddens.data() +
               (static_cast<size_t>(swa_slot) * Hy41Config::kDflyBlockSize + row_idx) *
                   Hy41Config::kHiddenSize;
    }

    int32_t* slot_dfly_indices_row(int32_t swa_slot, size_t dfly_idx, size_t row_idx) noexcept {
        return slot_dfly_sparse_indices.data() +
               ((static_cast<size_t>(swa_slot) * Hy41Config::kDflyNumLayers + dfly_idx) *
                    Hy41Config::kDflyBlockSize +
                row_idx) *
                   Hy41Config::kIndexerCandidateTopK;
    }

    void ensure_step_capacity(size_t num_tokens) {
        if (num_tokens > dev_token_ids.size()) {
            const size_t grp_cap = (num_tokens / 4u) + 4u;
            host_token_ids.allocate(num_tokens);
            host_pos_t.allocate(num_tokens);
            host_pos_h.allocate(num_tokens);
            host_pos_w.allocate(num_tokens);
            host_query_positions.allocate(num_tokens);
            host_query_positions_rel.allocate(num_tokens);
            host_prefill_q2s.allocate(num_tokens);
            host_img_slot_indices.allocate(num_tokens);
            host_group_pos_t.allocate(grp_cap);
            host_group_pos_h.allocate(grp_cap);
            host_group_pos_w.allocate(grp_cap);
            host_out_token_ids.allocate(std::max<size_t>(num_tokens, 64u));
            host_single_temp.allocate(std::max<size_t>(num_tokens, 64u));
            host_single_topk.allocate(std::max<size_t>(num_tokens, 64u));
            host_single_topp.allocate(std::max<size_t>(num_tokens, 64u));
            host_single_u.allocate(std::max<size_t>(num_tokens, 64u));

            dev_token_ids.allocate(num_tokens);
            dev_pos_t.allocate(num_tokens);
            dev_pos_h.allocate(num_tokens);
            dev_pos_w.allocate(num_tokens);
            dev_query_positions.allocate(num_tokens);
            dev_query_positions_rel.allocate(num_tokens);
            dev_prefill_q2s.allocate(num_tokens);
            dev_img_slot_indices.allocate(num_tokens);
            dev_group_pos_t.allocate(grp_cap);
            dev_group_pos_h.allocate(grp_cap);
            dev_group_pos_w.allocate(grp_cap);
            dev_out_token_ids.allocate(std::max<size_t>(num_tokens, 64u));
            dev_zero_seq_ids.allocate(num_tokens);
            Q4_CHECK(cudaMemset(dev_zero_seq_ids.data(), 0, num_tokens * sizeof(int32_t)));
            dev_single_temp.allocate(std::max<size_t>(num_tokens, 64u));
            dev_single_topk.allocate(std::max<size_t>(num_tokens, 64u));
            dev_single_topp.allocate(std::max<size_t>(num_tokens, 64u));
            dev_single_u.allocate(std::max<size_t>(num_tokens, 64u));
        }
        if (engram_pipeline) {
            engram_pipeline->ensure_capacity(num_tokens);
        }
    }

    void ensure_group_pos_capacity(size_t num_groups) {
        if (num_groups > dev_group_pos_t.size()) {
            const size_t cap = std::max<size_t>(num_groups, dev_group_pos_t.size() + 32u);
            host_group_pos_t.allocate(cap);
            host_group_pos_h.allocate(cap);
            host_group_pos_w.allocate(cap);
            dev_group_pos_t.allocate(cap);
            dev_group_pos_h.allocate(cap);
            dev_group_pos_w.allocate(cap);
        }
    }

    void ensure_penalty_capacity(size_t prompt_need, size_t output_need) {
        if (prompt_need > dev_penalty_prompt_ids.size()) {
            dev_penalty_prompt_ids.allocate(std::max<size_t>(prompt_need, 256u));
        }
        if (output_need > dev_penalty_output_ids.size()) {
            dev_penalty_output_ids.allocate(std::max<size_t>(output_need, 256u));
        }
    }

    // ------------------------------------------------------------------------
    // 公共 MLP / LatentMoE 分支发射器（支持任意 M，融合 iHC 前后置归一化与 T==1 门控合并）
    // ------------------------------------------------------------------------
    void emit_mlp_or_moe_branch(
        const Hy41LayerWeights& lw,
        __nv_bfloat16* x_streams,
        __nv_bfloat16* h_norm,
        __nv_bfloat16* h_out,
        float* post_weights,
        int M,
        cudaStream_t stream,
        bool prof_on = false,
        bool pre_already_computed = false,
        const IhcNextBranchSpec* next_branch = nullptr,
        bool allow_aux_overlap = false) {
        auto mlp_scope = arena->scope();

        // 融合 iHC 前置合流 + post_attention_layernorm（当上一分支已融合计算时直接跳过）。
        if (!pre_already_computed) {
            OptionalStageScope ihc_pre(stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
            launch_ihc_pre_collapse_rmsnorm(
                x_streams, lw.hc_mlp.hc_fn, lw.hc_mlp.hc_base, lw.hc_mlp.hc_scale,
                lw.post_attention_layernorm, h_norm, post_weights, M,
                static_cast<int>(Hy41Config::kHiddenSize),
                static_cast<int>(Hy41Config::kHcMult),
                Hy41Config::kRmsNormEps, Hy41Config::kHcEps, Hy41Config::kHcMagnitude, stream);
        }

        const size_t gemm_ws_bytes =
            (M >= kLtSmallMinM) ? kLtMaxWorkspaceBytes : (size_t{256} << 10);
        void* gemm_ws = arena->alloc_bytes(gemm_ws_bytes);

        if (lw.is_dense_mlp) {
            const Hy41DenseMlpWeights& dw = lw.dense_mlp;
            {
                OptionalStageScope mlp_prof(
                    stage_profiler, prof_on, Hy41StageProfileId::MlpMoe, stream);
                if (M <= 32) {
                    __nv_bfloat16* mlp_act = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(M) * Hy41Config::kDenseIntermediateSize);
                    gemm_bf16_gate_up_swiglu(
                        h_norm, dw.gate_proj, dw.up_proj, mlp_act, M,
                        static_cast<int>(Hy41Config::kDenseIntermediateSize),
                        static_cast<int>(Hy41Config::kHiddenSize),
                        stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);
                    gemm_bf16_pdl(
                        blas.get(), mlp_act, dw.down_proj, h_out, M,
                        static_cast<int>(Hy41Config::kHiddenSize),
                        static_cast<int>(Hy41Config::kDenseIntermediateSize),
                        gemm_ws, gemm_ws_bytes, stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);
                } else {
                    __nv_bfloat16* mlp_g = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(M) * Hy41Config::kDenseIntermediateSize);
                    __nv_bfloat16* mlp_u = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(M) * Hy41Config::kDenseIntermediateSize);
                    gemm_bf16(blas.get(), h_norm, dw.gate_proj, mlp_g, M,
                              static_cast<int>(Hy41Config::kDenseIntermediateSize),
                              static_cast<int>(Hy41Config::kHiddenSize),
                              gemm_ws, gemm_ws_bytes, stream);
                    gemm_bf16(blas.get(), h_norm, dw.up_proj, mlp_u, M,
                              static_cast<int>(Hy41Config::kDenseIntermediateSize),
                              static_cast<int>(Hy41Config::kHiddenSize),
                              gemm_ws, gemm_ws_bytes, stream);
                    launch_hy41_dense_swiglu(
                        mlp_g, mlp_u, mlp_g,
                        static_cast<size_t>(M) * Hy41Config::kDenseIntermediateSize, stream);
                    gemm_bf16(blas.get(), mlp_g, dw.down_proj, h_out, M,
                              static_cast<int>(Hy41Config::kHiddenSize),
                              static_cast<int>(Hy41Config::kDenseIntermediateSize),
                              gemm_ws, gemm_ws_bytes, stream);
                }
            }
            // 融合 post_fc2_norm + iHC 后置残差写回（若指定下一分支则同时融合下一分支前置合流归一化）。
            {
                OptionalStageScope ihc_post(
                    stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
                if (next_branch != nullptr) {
                    launch_ihc_post_norm_add_and_next_pre_collapse_rmsnorm(
                        x_streams, h_out, nullptr, dw.post_fc2_norm, post_weights, x_streams,
                        next_branch->hc_fn, next_branch->hc_base, next_branch->hc_scale,
                        next_branch->norm_weight, h_norm, post_weights, M,
                        static_cast<int>(Hy41Config::kHiddenSize),
                        static_cast<int>(Hy41Config::kHcMult),
                        Hy41Config::kRmsNormEps, Hy41Config::kHcEps, Hy41Config::kHcMagnitude,
                        stream);
                } else {
                    launch_ihc_post_norm_add(
                        x_streams, h_out, nullptr, dw.post_fc2_norm, post_weights, x_streams, M,
                        static_cast<int>(Hy41Config::kHiddenSize),
                        static_cast<int>(Hy41Config::kHcMult),
                        Hy41Config::kRmsNormEps, stream);
                }
            }
        } else {
            const Hy41MoeWeights& mw = lw.moe;
            __nv_bfloat16* sh_out = arena->alloc<__nv_bfloat16>(
                static_cast<size_t>(M) * Hy41Config::kHiddenSize);
            {
                OptionalStageScope moe_prof(
                    stage_profiler, prof_on, Hy41StageProfileId::MlpMoe, stream);
                int32_t* topk_idx = arena->alloc<int32_t>(
                    static_cast<size_t>(M) * Hy41Config::kTopKExperts);
                float* topk_w = arena->alloc<float>(
                    static_cast<size_t>(M) * Hy41Config::kTopKExperts);
                __nv_bfloat16* routed_in = arena->alloc<__nv_bfloat16>(
                    static_cast<size_t>(M) * Hy41Config::kRoutedExpertHiddenSize);
                __nv_bfloat16* routed_out_lat = arena->alloc<__nv_bfloat16>(
                    static_cast<size_t>(M) * Hy41Config::kRoutedExpertHiddenSize);
                const size_t moe_ws_bytes = hy41_moe_workspace_bytes(M);
                void* moe_ws = arena->alloc_bytes(moe_ws_bytes);

                constexpr size_t kSharedInter = Hy41Config::kMoeIntermediateSize;
                static_assert(kSharedInter % 8u == 0u,
                              "Shared expert intermediate size must be a multiple of 8");
                constexpr size_t kAuxGemmWsBytes = size_t{16} << 20;
                constexpr size_t kAuxArenaHeadroomBytes = size_t{32} << 20;
                const bool shared_gate_up_contiguous =
                    (mw.shared_gate_proj != nullptr) &&
                    (mw.shared_up_proj ==
                     mw.shared_gate_proj + kSharedInter * Hy41Config::kHiddenSize);
                const size_t sh_packed_bytes =
                    align256(static_cast<size_t>(M) * 2u * kSharedInter * sizeof(__nv_bfloat16)) +
                    align256(static_cast<size_t>(M) * kSharedInter * sizeof(__nv_bfloat16));
                const size_t sh_unpacked_bytes =
                    2u * align256(static_cast<size_t>(M) * kSharedInter * sizeof(__nv_bfloat16));
                const size_t sh_inter_bytes =
                    (M <= 64)
                        ? align256(static_cast<size_t>(M) * kSharedInter * sizeof(__nv_bfloat16))
                        : (shared_gate_up_contiguous ? sh_packed_bytes : sh_unpacked_bytes);

                bool stream_capturing = false;
                if (allow_aux_overlap && M >= 16) {
                    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                    stream_capturing =
                        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
                        (cap_status != cudaStreamCaptureStatusNone);
                }
                const bool use_aux_overlap =
                    allow_aux_overlap &&
                    !stream_capturing &&
                    (M >= 16) &&
                    hy41_shared_aux_stream_enabled() &&
                    (arena->remaining() >=
                     kAuxGemmWsBytes + sh_inter_bytes + kAuxArenaHeadroomBytes);

                auto emit_shared_expert = [&](cublasHandle_t sh_blas,
                                              void* sh_ws,
                                              size_t sh_ws_bytes,
                                              cudaStream_t sh_stream) {
                    // Use fused Gate+Up+SwiGLU for small batches (M <= 64). For larger prefill
                    // batches, run one packed [shared_gate, shared_up] GEMM when weights are
                    // contiguous so h_norm is read once before the interleaved SwiGLU kernel.
                    if (M <= 64) {
                        __nv_bfloat16* sh_act = arena->alloc<__nv_bfloat16>(
                            static_cast<size_t>(M) * kSharedInter);
                        gemm_bf16_gate_up_swiglu(
                            h_norm, mw.shared_gate_proj, mw.shared_up_proj, sh_act, M,
                            static_cast<int>(kSharedInter),
                            static_cast<int>(Hy41Config::kHiddenSize),
                            sh_stream, /*pdl_wait=*/!use_aux_overlap, /*pdl_trigger=*/true);
                        gemm_bf16_pdl(
                            sh_blas, sh_act, mw.shared_down_proj, sh_out, M,
                            static_cast<int>(Hy41Config::kHiddenSize),
                            static_cast<int>(kSharedInter),
                            sh_ws, sh_ws_bytes, sh_stream, /*pdl_wait=*/true,
                            /*pdl_trigger=*/!use_aux_overlap);
                    } else if (shared_gate_up_contiguous &&
                               arena->remaining() >= sh_packed_bytes) {
                        __nv_bfloat16* sh_gu = arena->alloc<__nv_bfloat16>(
                            static_cast<size_t>(M) * 2u * kSharedInter);
                        __nv_bfloat16* sh_act = arena->alloc<__nv_bfloat16>(
                            static_cast<size_t>(M) * kSharedInter);
                        gemm_bf16(sh_blas, h_norm, mw.shared_gate_proj, sh_gu, M,
                                  static_cast<int>(2u * kSharedInter),
                                  static_cast<int>(Hy41Config::kHiddenSize),
                                  sh_ws, sh_ws_bytes, sh_stream);
                        constexpr int kInterVec = static_cast<int>(kSharedInter / 8u);
                        const unsigned int grid_rows =
                            static_cast<unsigned int>(std::min(M, 65535));
                        hy41_swiglu_interleaved_vec8_kernel<<<grid_rows, 192u, 0, sh_stream>>>(
                            sh_gu, sh_act, M, kInterVec);
                        Q4_CHECK_CUDA_LAUNCH();
                        gemm_bf16(sh_blas, sh_act, mw.shared_down_proj, sh_out, M,
                                  static_cast<int>(Hy41Config::kHiddenSize),
                                  static_cast<int>(kSharedInter),
                                  sh_ws, sh_ws_bytes, sh_stream);
                    } else {
                        __nv_bfloat16* sh_g = arena->alloc<__nv_bfloat16>(
                            static_cast<size_t>(M) * kSharedInter);
                        __nv_bfloat16* sh_u = arena->alloc<__nv_bfloat16>(
                            static_cast<size_t>(M) * kSharedInter);
                        gemm_bf16(sh_blas, h_norm, mw.shared_gate_proj, sh_g, M,
                                  static_cast<int>(kSharedInter),
                                  static_cast<int>(Hy41Config::kHiddenSize),
                                  sh_ws, sh_ws_bytes, sh_stream);
                        gemm_bf16(sh_blas, h_norm, mw.shared_up_proj, sh_u, M,
                                  static_cast<int>(kSharedInter),
                                  static_cast<int>(Hy41Config::kHiddenSize),
                                  sh_ws, sh_ws_bytes, sh_stream);
                        launch_hy41_dense_swiglu(
                            sh_g, sh_u, sh_g,
                            static_cast<size_t>(M) * kSharedInter, sh_stream);
                        gemm_bf16(sh_blas, sh_g, mw.shared_down_proj, sh_out, M,
                                  static_cast<int>(Hy41Config::kHiddenSize),
                                  static_cast<int>(kSharedInter),
                                  sh_ws, sh_ws_bytes, sh_stream);
                    }
                };

                // Run the shared expert concurrently on aux_stream during prefill so its GEMMs
                // overlap with the routed MoE path using a disjoint workspace.
                if (use_aux_overlap) {
                    void* aux_gemm_ws = arena->alloc_bytes(kAuxGemmWsBytes);
                    Q4_CHECK(cudaEventRecord(aux_fork_ev.get(), stream));
                    Q4_CHECK(cudaStreamWaitEvent(aux_stream.get(), aux_fork_ev.get(), 0));
                    emit_shared_expert(
                        aux_blas.get(), aux_gemm_ws, kAuxGemmWsBytes, aux_stream.get());
                    Q4_CHECK(cudaEventRecord(aux_join_ev.get(), aux_stream.get()));
                }

                launch_hy41_moe_router(
                    h_norm, mw.router_weight, mw.router_bias, topk_idx, topk_w, M,
                    static_cast<int>(Hy41Config::kHiddenSize),
                    static_cast<int>(Hy41Config::kNumRoutedExperts),
                    static_cast<int>(Hy41Config::kTopKExperts),
                    Hy41Config::kRoutedScalingFactor, stream);

                gemm_bf16_pdl(
                    blas.get(), h_norm, mw.routed_expert_down_proj, routed_in, M,
                    static_cast<int>(Hy41Config::kRoutedExpertHiddenSize),
                    static_cast<int>(Hy41Config::kHiddenSize),
                    gemm_ws, gemm_ws_bytes, stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);

                launch_hy41_latent_moe_experts(
                    routed_in, topk_idx, topk_w,
                    mw.gate_up_proj.packed, mw.gate_up_proj.scale,
                    mw.down_proj.packed, mw.down_proj.scale,
                    routed_out_lat, moe_ws, moe_ws_bytes, M,
                    static_cast<int>(Hy41Config::kRoutedExpertHiddenSize),
                    static_cast<int>(Hy41Config::kMoeIntermediateSize),
                    static_cast<int>(Hy41Config::kNumRoutedExperts),
                    static_cast<int>(Hy41Config::kTopKExperts),
                    Hy41Config::kSwigluLimit, stream, mw.int4_repacked);

                gemm_bf16_pdl(
                    blas.get(), routed_out_lat, mw.routed_expert_up_proj, h_out, M,
                    static_cast<int>(Hy41Config::kHiddenSize),
                    static_cast<int>(Hy41Config::kRoutedExpertHiddenSize),
                    gemm_ws, gemm_ws_bytes, stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);

                if (use_aux_overlap) {
                    Q4_CHECK(cudaStreamWaitEvent(stream, aux_join_ev.get(), 0));
                } else {
                    emit_shared_expert(blas.get(), gemm_ws, gemm_ws_bytes, stream);
                }
            }

            // 单次融合：h_out + sh_out -> combine_output_norm -> 4 路 iHC 残差写回（可选同时融合下一分支前置合流）。
            {
                OptionalStageScope ihc_post(
                    stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
                if (next_branch != nullptr) {
                    launch_ihc_post_norm_add_and_next_pre_collapse_rmsnorm(
                        x_streams, h_out, sh_out, mw.combine_output_norm, post_weights, x_streams,
                        next_branch->hc_fn, next_branch->hc_base, next_branch->hc_scale,
                        next_branch->norm_weight, h_norm, post_weights, M,
                        static_cast<int>(Hy41Config::kHiddenSize),
                        static_cast<int>(Hy41Config::kHcMult),
                        Hy41Config::kRmsNormEps, Hy41Config::kHcEps, Hy41Config::kHcMagnitude,
                        stream);
                } else {
                    launch_ihc_post_norm_add(
                        x_streams, h_out, sh_out, mw.combine_output_norm, post_weights, x_streams, M,
                        static_cast<int>(Hy41Config::kHiddenSize),
                        static_cast<int>(Hy41Config::kHcMult),
                        Hy41Config::kRmsNormEps, stream);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 多序列通用注意力分支发射器（供批量 AR 解码、CUDA Graph 与批量 DFly2.1 校验复用）
    // ------------------------------------------------------------------------
    void emit_batched_attention_branch(
        size_t layer_idx,
        __nv_bfloat16* x_streams,
        __nv_bfloat16* h_norm,
        __nv_bfloat16* h_out,
        float* post_weights,
        int batch_size,
        int tokens_per_seq,
        const int32_t* pos_t_dev,
        const int32_t* pos_h_dev,
        const int32_t* pos_w_dev,
        const int32_t* query_positions_dev,
        const int32_t* query_to_seq_dev, // nullable when tokens_per_seq == 1
        const int32_t* dev_seq_lens,
        const int32_t* dev_num_groups,
        const int32_t* dev_swa_slots,
        const int32_t* dev_start_pos,
        const int32_t* dev_group_pos_t,
        const int32_t* dev_group_pos_h,
        const int32_t* dev_group_pos_w,
        const int32_t* dev_page_tables,
        int max_seq_len_bound,
        int max_groups_bound,
        cudaStream_t stream,
        bool prof_on = false,
        size_t* out_indexpool_rounds = nullptr,
        bool pre_already_computed = false,
        const IhcNextBranchSpec* next_branch = nullptr) {
        auto attn_scope = arena->scope();
        const Hy41LayerWeights& lw = weights.layer(layer_idx);
        const Hy41AttentionWeights& aw = lw.attn;
        const int M = batch_size * tokens_per_seq;
        const int num_heads = static_cast<int>(aw.num_heads);
        const int q_dim = num_heads * static_cast<int>(Hy41Config::kQkHeadDim);
        const float theta = aw.is_swa ? Hy41Config::kRopeThetaSwa : Hy41Config::kRopeThetaSparse;

        if (!pre_already_computed) {
            OptionalStageScope ihc_pre(stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
            launch_ihc_pre_collapse_rmsnorm(
                x_streams, lw.hc_attn.hc_fn, lw.hc_attn.hc_base, lw.hc_attn.hc_scale,
                lw.input_layernorm, h_norm, post_weights, M,
                static_cast<int>(Hy41Config::kHiddenSize),
                static_cast<int>(Hy41Config::kHcMult),
                Hy41Config::kRmsNormEps, Hy41Config::kHcEps, Hy41Config::kHcMagnitude, stream);
        }

        const size_t mla_pre_prof =
            prof_on ? stage_profiler.begin(Hy41StageProfileId::MlaAttn, stream)
                    : Hy41StageProfiler::kInvalidRecord;

        __nv_bfloat16* q_resid =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * Hy41Config::kQLoraRank);
        __nv_bfloat16* q_full =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * static_cast<size_t>(q_dim));
        __nv_bfloat16* gate =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * static_cast<size_t>(q_dim));
        __nv_bfloat16* attn_out =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * static_cast<size_t>(q_dim));

        const size_t proj_ws_bytes =
            (M > kHy41Fp8DirectMaxM)
                ? (hy41_fp8_linear_workspace_bytes(
                       q_dim, static_cast<int>(Hy41Config::kHiddenSize), 4096) +
                   (size_t{32} << 20))
                : ((M >= kLtSmallMinM) ? kLtMaxWorkspaceBytes : (size_t{256} << 10));
        void* proj_ws = arena->alloc_bytes(proj_ws_bytes);

        const bool packed_qkv_tk =
            !aw.is_swa && aw.has_indexer && aw.has_packed_qkv_token_key_in();
        const bool packed_qkv = packed_qkv_tk || aw.has_packed_qkv_in();
        const int packed_qkv_stride = packed_qkv_tk
            ? static_cast<int>(Hy41Config::kQLoraRank + Hy41Config::kKvCompressedDim +
                               Hy41Config::kIndexerHeadDim)
            : (packed_qkv
                   ? static_cast<int>(Hy41Config::kQLoraRank + Hy41Config::kKvCompressedDim)
                   : static_cast<int>(Hy41Config::kKvCompressedDim));

        __nv_bfloat16* qkv_packed = nullptr;
        __nv_bfloat16* kv_a_ptr = nullptr;
        if (packed_qkv) {
            qkv_packed = arena->alloc<__nv_bfloat16>(
                static_cast<size_t>(M) * static_cast<size_t>(packed_qkv_stride));
            gemm_bf16_pdl(blas.get(), h_norm, aw.q_a_proj, qkv_packed, M,
                          packed_qkv_stride, static_cast<int>(Hy41Config::kHiddenSize),
                          proj_ws, proj_ws_bytes, stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);
            launch_hy41_rmsnorm(qkv_packed, aw.q_a_layernorm, q_resid, M,
                                static_cast<int>(Hy41Config::kQLoraRank),
                                Hy41Config::kRmsNormEps, stream,
                                /*x_row_stride=*/packed_qkv_stride, /*y_row_stride=*/0);
            kv_a_ptr = qkv_packed + Hy41Config::kQLoraRank;
        } else {
            kv_a_ptr = arena->alloc<__nv_bfloat16>(
                static_cast<size_t>(M) * Hy41Config::kKvCompressedDim);
            gemm_bf16_pdl(blas.get(), h_norm, aw.q_a_proj, q_resid, M,
                          static_cast<int>(Hy41Config::kQLoraRank),
                          static_cast<int>(Hy41Config::kHiddenSize),
                          proj_ws, proj_ws_bytes, stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);
            launch_hy41_rmsnorm(q_resid, aw.q_a_layernorm, q_resid, M,
                                static_cast<int>(Hy41Config::kQLoraRank),
                                Hy41Config::kRmsNormEps, stream);
            gemm_bf16_pdl(blas.get(), h_norm, aw.kv_a_proj_with_mqa, kv_a_ptr, M,
                          static_cast<int>(Hy41Config::kKvCompressedDim),
                          static_cast<int>(Hy41Config::kHiddenSize),
                          proj_ws, proj_ws_bytes, stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);
        }

        if (aw.is_fp8) {
            launch_hy41_fp8_linear(blas.get(), q_resid, aw.q_b_proj_fp8.weight,
                                   aw.q_b_proj_fp8.scale, q_full, M, q_dim,
                                   static_cast<int>(Hy41Config::kQLoraRank),
                                   proj_ws, proj_ws_bytes, stream);
            launch_hy41_fp8_linear(blas.get(), h_norm, aw.linear_gate_fp8.weight,
                                   aw.linear_gate_fp8.scale, gate, M, q_dim,
                                   static_cast<int>(Hy41Config::kHiddenSize),
                                   proj_ws, proj_ws_bytes, stream);
        } else {
            gemm_bf16_pdl(blas.get(), q_resid, aw.q_b_proj_bf16, q_full, M, q_dim,
                          static_cast<int>(Hy41Config::kQLoraRank),
                          proj_ws, proj_ws_bytes, stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);
            gemm_bf16_pdl(blas.get(), h_norm, aw.linear_gate_bf16, gate, M, q_dim,
                          static_cast<int>(Hy41Config::kHiddenSize),
                          proj_ws, proj_ws_bytes, stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);
        }

        launch_hy41_mrope(q_full, q_full, pos_t_dev, pos_h_dev, pos_w_dev,
                          M, num_heads, static_cast<int>(Hy41Config::kQkHeadDim),
                          static_cast<int>(Hy41Config::kQkNopeHeadDim),
                          static_cast<int>(Hy41Config::kQkRopeHeadDim),
                          theta, stream);

        Hy41BatchedKvCacheDeviceView kv_view{};
        Hy41BatchedKvCacheDeviceMutView kv_mut{};
        int sparse_idx = -1;
        if (aw.is_swa) {
            const int swa_layer_idx = Hy41Config::swa_slot_for_layer(layer_idx);
            kv_mut = make_batched_swa_kv_mut_view(
                swa_layer_idx, dev_swa_slots, query_to_seq_dev, query_positions_dev);
            kv_view = make_batched_swa_kv_view(
                swa_layer_idx, dev_swa_slots, dev_seq_lens, query_to_seq_dev,
                batch_size, max_seq_len_bound);
        } else {
            sparse_idx = Hy41Config::sparse_slot_for_layer(layer_idx);
            kv_mut = make_batched_sparse_kv_mut_view(
                sparse_idx, dev_page_tables, query_to_seq_dev, query_positions_dev);
            kv_view = make_batched_sparse_kv_view(
                sparse_idx, dev_page_tables, dev_seq_lens, query_to_seq_dev,
                batch_size, max_seq_len_bound);
        }

        launch_hy41_mla_kv_write_batched(
            kv_a_ptr, aw.kv_a_layernorm, pos_t_dev, pos_h_dev, pos_w_dev,
            nullptr, &kv_mut, M, Hy41Config::kRmsNormEps, theta, stream,
            /*kv_a_row_stride=*/packed_qkv_stride);

        const bool run_indexer = !aw.is_swa && aw.has_indexer;
        if (run_indexer && prof_on) {
            stage_profiler.end(mla_pre_prof, stream);
        }

        int32_t* sparse_indices_dev = nullptr;
        if (run_indexer) {
            sparse_indices_dev = arena->alloc<int32_t>(
                static_cast<size_t>(M) * Hy41Config::kIndexerCandidateTopK);
            auto idx_scope = arena->scope();

            __nv_bfloat16* q_idx = arena->alloc<__nv_bfloat16>(
                static_cast<size_t>(M) * Hy41Config::kIndexerNumHeads *
                Hy41Config::kIndexerHeadDim);
            __nv_bfloat16* new_tok_keys = arena->alloc<__nv_bfloat16>(
                static_cast<size_t>(M) * Hy41Config::kIndexerHeadDim);
            float* head_weights = arena->alloc<float>(
                static_cast<size_t>(M) * Hy41Config::kIndexerNumHeads);

            {
                OptionalStageScope ip_prep(
                    stage_profiler, prof_on, Hy41StageProfileId::IndexPool, stream);
                gemm_bf16_pdl(blas.get(), q_resid, aw.indexer.query_projection, q_idx, M,
                              static_cast<int>(Hy41Config::kIndexerNumHeads * Hy41Config::kIndexerHeadDim),
                              static_cast<int>(Hy41Config::kQLoraRank),
                              proj_ws, proj_ws_bytes, stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);
                launch_hy41_mrope(
                    q_idx, q_idx, pos_t_dev, pos_h_dev, pos_w_dev,
                    M, static_cast<int>(Hy41Config::kIndexerNumHeads),
                    static_cast<int>(Hy41Config::kIndexerHeadDim),
                    static_cast<int>(Hy41Config::kIndexerHeadDim - Hy41Config::kQkRopeHeadDim),
                    static_cast<int>(Hy41Config::kQkRopeHeadDim),
                    Hy41Config::kRopeThetaSparse, stream);

                if (packed_qkv_tk) {
                    launch_hy41_rmsnorm(
                        qkv_packed + Hy41Config::kQLoraRank + Hy41Config::kKvCompressedDim,
                        aw.indexer.token_key_norm, new_tok_keys, M,
                        static_cast<int>(Hy41Config::kIndexerHeadDim),
                        Hy41Config::kRmsNormEps, stream,
                        /*x_row_stride=*/packed_qkv_stride, /*y_row_stride=*/0);
                } else {
                    gemm_bf16_pdl(blas.get(), h_norm, aw.indexer.token_key_projection, new_tok_keys, M,
                                  static_cast<int>(Hy41Config::kIndexerHeadDim),
                                  static_cast<int>(Hy41Config::kHiddenSize),
                                  proj_ws, proj_ws_bytes, stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);
                    launch_hy41_rmsnorm(new_tok_keys, aw.indexer.token_key_norm, new_tok_keys, M,
                                        static_cast<int>(Hy41Config::kIndexerHeadDim),
                                        Hy41Config::kRmsNormEps, stream);
                }

                // 两阶段并行成组压缩（32*B 块合并 128 位访存 + 提前启动衔接）完成分页写回与环形缓冲更新。
                const float neg_two_log2_theta_over_d = static_cast<float>(
                    -2.0 * std::log2(static_cast<double>(Hy41Config::kRopeThetaSparse)) /
                    static_cast<double>(Hy41Config::kQkRopeHeadDim));
                const dim3 idx_s1_grid(static_cast<unsigned int>(batch_size), 32u);
                hy41_indexpool_batch_compress_stage1_kernel<<<
                    idx_s1_grid, static_cast<unsigned int>(Hy41Config::kIndexerHeadDim), 0, stream>>>(
                    new_tok_keys,
                    recent_token_keys.data(),
                    dev_swa_slots,
                    dev_start_pos,
                    aw.indexer.key_value_projection,
                    aw.indexer.key_gate_projection,
                    aw.indexer.intra_group_ape,
                    batch_size,
                    sparse_idx,
                    tokens_per_seq);
                Q4_CHECK_CUDA_LAUNCH();
                launch_hy41_pdl_kernel(
                    hy41_indexpool_batch_compress_stage2_kernel,
                    dim3(static_cast<unsigned int>(batch_size)),
                    dim3(static_cast<unsigned int>(Hy41Config::kIndexerHeadDim)),
                    0u, stream,
                    new_tok_keys,
                    recent_token_keys.data(),
                    indexpool_layer_pool(sparse_idx),
                    dev_page_tables,
                    dev_swa_slots,
                    dev_start_pos,
                    dev_group_pos_t,
                    dev_group_pos_h,
                    dev_group_pos_w,
                    aw.indexer.key_norm,
                    batch_size,
                    sparse_idx,
                    tokens_per_seq,
                    Hy41Config::kRmsNormEps,
                    neg_two_log2_theta_over_d);

                launch_hy41_indexpool_head_weights(
                    h_norm, aw.indexer.head_weight_projection, head_weights, M,
                    static_cast<int>(Hy41Config::kHiddenSize),
                    static_cast<int>(Hy41Config::kIndexerNumHeads),
                    static_cast<int>(Hy41Config::kIndexerHeadDim), stream);
            }

            Hy41PagedIndexPoolDeviceView k_pool{};
            k_pool.paged_group_keys = indexpool_layer_pool(sparse_idx);
            k_pool.page_tables = dev_page_tables;
            k_pool.max_pages_per_seq = static_cast<int>(kHy41MaxPagesPerSeq);
            k_pool.groups_per_page = static_cast<int>(kHy41GroupsPerPage);
            k_pool.dev_num_groups = dev_num_groups;
            k_pool.query_to_seq = query_to_seq_dev;
            k_pool.num_seqs = batch_size;
            k_pool.max_groups_bound = max_groups_bound;

            // 批量解码与校验路径固定使用 32 MiB 默认分数缓冲上限。
            void* scores_ws = nullptr;
            size_t scores_ws_bytes = 0u;
            if (max_groups_bound > 511) {
                const Hy41IndexPoolWorkspacePlan ws_plan = hy41_plan_indexpool_scores_workspace(
                    static_cast<size_t>(M),
                    static_cast<size_t>(max_groups_bound),
                    kHy41DefaultIndexPoolScoreCapBytes);
                scores_ws_bytes = ws_plan.workspace_bytes;
                scores_ws = arena->alloc_bytes(scores_ws_bytes);
            }

            IndexPoolStageHookCtx hook_ctx{};
            Hy41IndexPoolTimingHooks hooks{};
            if (prof_on) {
                hooks = make_indexpool_timing_hooks(hook_ctx);
            }
            size_t layer_rounds = 0u;
            launch_hy41_indexpool_batched(
                q_idx, k_pool, head_weights, query_positions_dev,
                sparse_indices_dev, scores_ws, scores_ws_bytes,
                M, static_cast<int>(Hy41Config::kIndexerCompressRatio),
                static_cast<int>(Hy41Config::kIndexerCandidateTopK), stream,
                prof_on ? &hooks : nullptr, &layer_rounds);
            if (out_indexpool_rounds != nullptr) {
                *out_indexpool_rounds += layer_rounds;
            }

            // 为 DFly2.1 保存 5 个目标稀疏层 {25,29,33,37,41} 的稀疏索引。
            const int df_idx = hy41_dfly_target_idx(layer_idx);
            if (df_idx >= 0) {
                OptionalStageScope ip_save(
                    stage_profiler, prof_on, Hy41StageProfileId::IndexPool, stream);
                const dim3 sc_grid(static_cast<unsigned int>(batch_size),
                                   static_cast<unsigned int>(tokens_per_seq));
                hy41_scatter_slot_dfly_indices_batch_kernel<<<sc_grid, 256, 0, stream>>>(
                    sparse_indices_dev, slot_dfly_sparse_indices.data(), dev_swa_slots,
                    df_idx, batch_size, tokens_per_seq);
                Q4_CHECK_CUDA_LAUNCH();
            }
        }

        const size_t mla_post_prof =
            (run_indexer && prof_on)
                ? stage_profiler.begin(Hy41StageProfileId::MlaAttn, stream)
                : mla_pre_prof;

        // 多序列 SM120 矩阵核心 Absorbed FlashMLA 注意力（支持 Split-KV）。
        {
            auto abs_scope = arena->scope();
            __nv_bfloat16* q_abs = arena->alloc<__nv_bfloat16>(
                static_cast<size_t>(M) * static_cast<size_t>(num_heads) *
                Hy41Config::kKvLoraRank);
            float* o_lat = arena->alloc<float>(
                static_cast<size_t>(M) * static_cast<size_t>(num_heads) *
                Hy41Config::kKvLoraRank);

            const int swa_window = aw.is_swa ? static_cast<int>(Hy41Config::kSwaWindowSize) : 0;
            const int max_vis =
                sparse_indices_dev
                    ? static_cast<int>(Hy41Config::kIndexerCandidateTopK)
                    : (aw.is_swa ? std::min(max_seq_len_bound, swa_window) : max_seq_len_bound);
            const size_t split_ws_bytes =
                hy41_mla_split_kv_workspace_bytes(M, num_heads, max_vis);
            void* split_ws = (split_ws_bytes > 0u) ? arena->alloc_bytes(split_ws_bytes) : nullptr;

            launch_hy41_mla_absorb_q_gemm(blas.get(), q_full, aw.kv_b_proj, q_abs, M, num_heads, stream);
            launch_hy41_mla_absorbed_decode_batched(
                q_abs, q_full,
                static_cast<int>(Hy41Config::kQkHeadDim),
                static_cast<int>(Hy41Config::kQkNopeHeadDim),
                kv_view, query_positions_dev,
                swa_window, sparse_indices_dev,
                sparse_indices_dev ? static_cast<int>(Hy41Config::kIndexerCandidateTopK) : 0,
                /*broadcast_sparse_indices=*/false,
                nullptr, 0,
                aw.learnable_sink_param, nullptr,
                o_lat, M, num_heads, kMlaSoftmaxScale,
                split_ws, split_ws_bytes, stream);

            const size_t unabs_bf16_bytes =
                (M >= 4)
                    ? align256(static_cast<size_t>(M) * static_cast<size_t>(num_heads) *
                               Hy41Config::kKvLoraRank * sizeof(__nv_bfloat16))
                    : size_t{0};
            void* unabs_ws = (unabs_bf16_bytes > 0u) ? arena->alloc_bytes(unabs_bf16_bytes) : nullptr;
            launch_hy41_mla_unabsorb_v_gated_gemm(
                blas.get(), o_lat, aw.kv_b_proj, gate, attn_out,
                unabs_ws, unabs_bf16_bytes, M, num_heads, stream);
        }

        // o_proj -> 融合 post_proj_norm + iHC 后置残差写回。
        if (aw.is_fp8) {
            launch_hy41_fp8_linear(blas.get(), attn_out, aw.o_proj_fp8.weight,
                                   aw.o_proj_fp8.scale, h_out, M,
                                   static_cast<int>(Hy41Config::kHiddenSize), q_dim,
                                   proj_ws, proj_ws_bytes, stream);
        } else {
            gemm_bf16_pdl(blas.get(), attn_out, aw.o_proj_bf16, h_out, M,
                          static_cast<int>(Hy41Config::kHiddenSize), q_dim,
                          proj_ws, proj_ws_bytes, stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);
        }
        if (prof_on) {
            stage_profiler.end(mla_post_prof, stream);
        }
        {
            OptionalStageScope ihc_post(stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
            if (next_branch != nullptr) {
                launch_ihc_post_norm_add_and_next_pre_collapse_rmsnorm(
                    x_streams, h_out, nullptr, aw.post_proj_norm, post_weights, x_streams,
                    next_branch->hc_fn, next_branch->hc_base, next_branch->hc_scale,
                    next_branch->norm_weight, h_norm, post_weights, M,
                    static_cast<int>(Hy41Config::kHiddenSize),
                    static_cast<int>(Hy41Config::kHcMult),
                    Hy41Config::kRmsNormEps, Hy41Config::kHcEps, Hy41Config::kHcMagnitude, stream);
            } else {
                launch_ihc_post_norm_add(
                    x_streams, h_out, nullptr, aw.post_proj_norm, post_weights, x_streams, M,
                    static_cast<int>(Hy41Config::kHiddenSize),
                    static_cast<int>(Hy41Config::kHcMult),
                    Hy41Config::kRmsNormEps, stream);
            }
        }
    }

    // ------------------------------------------------------------------------
    // SigLIP2 视觉编码
    // ------------------------------------------------------------------------
    size_t encode_images_impl(std::span<const MultimodalImageInput> images,
                              CudaDeviceBuffer<__nv_bfloat16>& out_features,
                              cudaStream_t stream) {
        if (images.empty()) {
            out_features.reset();
            return 0u;
        }
        if (!weights.has_vision()) {
            throw std::runtime_error("Hy41Engine: vision encoder weights are not loaded");
        }
        if (stream == nullptr) stream = primary_stream.get();
        blas.bind(stream);

        std::vector<Hy41GridThw> grids;
        grids.reserve(images.size());
        size_t total_patches = 0;
        size_t total_merged_tokens = 0;
        for (const auto& img : images) {
            Hy41GridThw g{1u, img.grid_h, img.grid_w};
            const size_t n_patches = hy41_grid_num_patches(g);
            const size_t n_merged = hy41_grid_num_merged_tokens(g);
            if (n_patches == 0 || n_merged == 0 ||
                img.patch_pixels.size() < n_patches * kVisionPatchDim) {
                throw std::invalid_argument("Hy41Engine::encode_images: invalid MultimodalImageInput");
            }
            grids.push_back(g);
            total_patches += n_patches;
            total_merged_tokens += n_merged;
        }

        std::vector<float> host_pixels;
        host_pixels.reserve(total_patches * kVisionPatchDim);
        for (size_t i = 0; i < images.size(); ++i) {
            const size_t n_elems = hy41_grid_num_patches(grids[i]) * kVisionPatchDim;
            host_pixels.insert(host_pixels.end(),
                               images[i].patch_pixels.begin(),
                               images[i].patch_pixels.begin() + static_cast<ptrdiff_t>(n_elems));
        }

        out_features.allocate(total_merged_tokens * Hy41Config::kHiddenSize);
        const size_t pixels_bytes = host_pixels.size() * sizeof(float);
        const size_t ws_bytes = hy41_vision_workspace_bytes(total_patches, total_merged_tokens);
        const bool prof_on = stage_profile_enabled.load(std::memory_order_acquire);

        if (align256(pixels_bytes) + align256(ws_bytes) <= arena->remaining()) {
            auto scope = arena->scope();
            float* dev_pixels = arena->alloc<float>(host_pixels.size());
            void* ws = arena->alloc_bytes(ws_bytes);
            Q4_CHECK(cudaMemcpyAsync(dev_pixels, host_pixels.data(), pixels_bytes,
                                     cudaMemcpyHostToDevice, stream));
            {
                OptionalStageScope vis_prof(
                    stage_profiler, prof_on, Hy41StageProfileId::Vision, stream);
                launch_hy41_vision_encode(blas.get(), weights.vision(), dev_pixels, nullptr,
                                          grids, out_features.data(), ws, ws_bytes, stream);
            }
            sync_stream_profiled(stream, prof_on);
        } else {
            CudaDeviceBuffer<float> dev_pixels(host_pixels.size());
            CudaDeviceBuffer<std::byte> ws(ws_bytes);
            Q4_CHECK(cudaMemcpyAsync(dev_pixels.data(), host_pixels.data(), pixels_bytes,
                                     cudaMemcpyHostToDevice, stream));
            {
                OptionalStageScope vis_prof(
                    stage_profiler, prof_on, Hy41StageProfileId::Vision, stream);
                launch_hy41_vision_encode(blas.get(), weights.vision(), dev_pixels.data(), nullptr,
                                          grids, out_features.data(), ws.data(), ws_bytes, stream);
            }
            sync_stream_profiled(stream, prof_on);
        }
        flush_stage_profile_step(stream, prof_on);
        return total_merged_tokens;
    }

    // ------------------------------------------------------------------------
    // 单序列 42 层完整前向（预填充、多模态分块预填充与带惩罚/校验回退路径）
    // ------------------------------------------------------------------------
    void forward_sequence_impl(const Hy41SequenceForwardInput& in,
                               __nv_bfloat16* logits_out,
                               std::vector<int32_t>* out_token_ids,
                               cudaStream_t stream,
                               bool flush_profiler = true) {
        std::string val_err;
        if (!validate_hy41_sequence_input(in, &val_err)) {
            throw std::invalid_argument("Hy41Engine::forward_sequence: " + val_err);
        }
        if (static_cast<size_t>(in.swa_slot) >= plan.max_swa_slots) {
            throw std::out_of_range("Hy41Engine::forward_sequence: swa_slot out of range");
        }
        if (stream == nullptr) stream = primary_stream.get();
        blas.bind(stream);

        const int T = static_cast<int>(in.token_ids.size());
        const int start_pos = in.start_pos;
        const int kv_len = start_pos + T;
        ensure_step_capacity(static_cast<size_t>(T));

        const bool prof_on = stage_profile_enabled.load(std::memory_order_acquire);
        if (arena->used() == 0u) {
            arena->reset_peak();
        }
        size_t step_indexpool_rounds = 0u;
        const SamplingConfig scfg = normalize_sampling_config(in.sampling);
        const bool has_penalties = (scfg.repetition_penalty != 1.0f) ||
                                   (scfg.frequency_penalty != 0.0f) ||
                                   (scfg.presence_penalty != 0.0f);
        // 仅单序列无惩罚预填充（T > 1 且非全 token 校验）使用自适应/可配置的分数缓冲上限：
        // 未显式指定 Q4_HY41_INDEXPOOL_SCORE_CAP_MIB 时，<=128K 上下文保持 32 MiB 保留 L2 局部性，
        // >128K 上下文自动放大至 128 MiB（零额外显存，复用默认 640 MiB 临时池）以减少多轮扫描。
        const bool use_prefill_score_cap =
            in.is_prefill_call && (T > 1) && !in.emit_all_tokens &&
            !has_penalties && in.penalty_prompt_ids.empty() && in.penalty_output_ids.empty();
        const size_t total_complete_groups_sz =
            static_cast<size_t>(kv_len / static_cast<int>(Hy41Config::kIndexerCompressRatio));
        const size_t score_cap_bytes =
            use_prefill_score_cap
                ? hy41_select_adaptive_indexpool_score_cap_bytes(
                      total_complete_groups_sz, explicit_prefill_score_cap_bytes)
                : kHy41DefaultIndexPoolScoreCapBytes;

        auto finalize_step = [&]() {
            last_indexpool_score_rounds = step_indexpool_rounds;
            last_scratch_peak_bytes = arena->peak();
            if (flush_profiler) {
                flush_stage_profile_step(stream, prof_on);
            }
        };

        // 1. 在 Layer 0 启动前提交全部 4 层 Engram 后台预取与收集任务（与 GPU 层 0..30 重叠）。
        const bool use_engram = weights.has_engram() && (engram_pipeline != nullptr);
        if (use_engram) {
            engram_doc_offsets_host.resize(static_cast<size_t>(T));
            for (int i = 0; i < T; ++i) {
                engram_doc_offsets_host[static_cast<size_t>(i)] = start_pos + i;
            }
            engram_pipeline->submit_layers(
                weights.engram_tables(),
                weights.engram_lookup_table(),
                in.token_ids,
                engram_doc_offsets_host,
                in.prev_token_1,
                in.prev_token_2);
        }

        // 2. 填充锁页主机元数据缓冲并异步 H2D（零每步堆分配、零可分页拷贝）。
        auto& pos_hist = slot_pos_history[static_cast<size_t>(in.swa_slot)];
        int32_t* h_tok = host_token_ids.data();
        int32_t* h_pt = host_pos_t.data();
        int32_t* h_ph = host_pos_h.data();
        int32_t* h_pw = host_pos_w.data();
        int32_t* h_qp = host_query_positions.data();
        int32_t* h_qp_rel = host_query_positions_rel.data();

        const int swa_kv_start =
            std::max(0, start_pos - static_cast<int>(Hy41Config::kSwaWindowSize) + 1);
        const int swa_kv_count = kv_len - swa_kv_start;

        for (int i = 0; i < T; ++i) {
            const size_t ui = static_cast<size_t>(i);
            h_tok[ui] = in.token_ids[ui];
            const int32_t pt = in.pos_t.empty() ? (start_pos + i) : in.pos_t[ui];
            const int32_t ph = in.pos_h.empty() ? pt : in.pos_h[ui];
            const int32_t pw = in.pos_w.empty() ? pt : in.pos_w[ui];
            h_pt[ui] = pt;
            h_ph[ui] = ph;
            h_pw[ui] = pw;
            h_qp[ui] = start_pos + i;
            h_qp_rel[ui] = (start_pos + i) - swa_kv_start;
            const size_t ring_idx = static_cast<size_t>(start_pos + i) & (kHy41RecentTokenKeyRing - 1u);
            pos_hist.pos_t[ring_idx] = pt;
            pos_hist.pos_h[ring_idx] = ph;
            pos_hist.pos_w[ring_idx] = pw;
        }
        std::memcpy(host_page_table.data(), in.page_table.data(),
                    in.page_table.size() * sizeof(int32_t));

        const int tail_len = start_pos % static_cast<int>(Hy41Config::kIndexerCompressRatio);
        const int group_start_pos = start_pos - tail_len;
        const int total_after_tail = tail_len + T;
        const int newly_completed_groups =
            total_after_tail / static_cast<int>(Hy41Config::kIndexerCompressRatio);
        const int start_group = start_pos / static_cast<int>(Hy41Config::kIndexerCompressRatio);
        const int total_complete_groups = kv_len / static_cast<int>(Hy41Config::kIndexerCompressRatio);
        host_single_num_groups.data()[0] = total_complete_groups;

        Q4_CHECK(cudaMemcpyAsync(dev_token_ids.data(), h_tok,
                                 static_cast<size_t>(T) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(dev_pos_t.data(), h_pt,
                                 static_cast<size_t>(T) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(dev_pos_h.data(), h_ph,
                                 static_cast<size_t>(T) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(dev_pos_w.data(), h_pw,
                                 static_cast<size_t>(T) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(dev_query_positions.data(), h_qp,
                                 static_cast<size_t>(T) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
        if (T >= 16 && swa_kv_start > 0) {
            Q4_CHECK(cudaMemcpyAsync(dev_query_positions_rel.data(), h_qp_rel,
                                     static_cast<size_t>(T) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
        }
        Q4_CHECK(cudaMemcpyAsync(dev_page_table.data(), host_page_table.data(),
                                 in.page_table.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(dev_single_num_groups.data(), host_single_num_groups.data(),
                                 sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        if (newly_completed_groups > 0) {
            int32_t* gp_t = host_group_pos_t.data();
            int32_t* gp_h = host_group_pos_h.data();
            int32_t* gp_w = host_group_pos_w.data();
            for (int g = 0; g < newly_completed_groups; ++g) {
                const int first_pos =
                    group_start_pos + g * static_cast<int>(Hy41Config::kIndexerCompressRatio);
                if (first_pos < start_pos) {
                    const size_t ring_idx =
                        static_cast<size_t>(first_pos) & (kHy41RecentTokenKeyRing - 1u);
                    gp_t[g] = pos_hist.pos_t[ring_idx];
                    gp_h[g] = pos_hist.pos_h[ring_idx];
                    gp_w[g] = pos_hist.pos_w[ring_idx];
                } else {
                    const size_t off = static_cast<size_t>(first_pos - start_pos);
                    gp_t[g] = h_pt[off];
                    gp_h[g] = h_ph[off];
                    gp_w[g] = h_pw[off];
                }
            }
            const size_t gp_bytes = static_cast<size_t>(newly_completed_groups) * sizeof(int32_t);
            Q4_CHECK(cudaMemcpyAsync(dev_group_pos_t.data(), gp_t, gp_bytes,
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(dev_group_pos_h.data(), gp_h, gp_bytes,
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(dev_group_pos_w.data(), gp_w, gp_bytes,
                                     cudaMemcpyHostToDevice, stream));
        }

        // 3. 词表查表展开 4 路 + 图像特征覆盖 image_pad(120120) 槽位。
        auto step_scope = arena->scope();
        __nv_bfloat16* x_streams =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(T) * Hy41Config::kHcFlatDim);
        __nv_bfloat16* h_norm =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(T) * Hy41Config::kHiddenSize);
        __nv_bfloat16* h_out =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(T) * Hy41Config::kHiddenSize);
        float* post_weights =
            arena->alloc<float>(static_cast<size_t>(T) * Hy41Config::kHcMult);

        {
            OptionalStageScope emb_prof(stage_profiler, prof_on, Hy41StageProfileId::Embed, stream);
            launch_hy41_embedding_expand4(
                dev_token_ids.data(), weights.embed_tokens(), x_streams, T,
                static_cast<int>(Hy41Config::kVocabSize),
                static_cast<int>(Hy41Config::kHiddenSize),
                static_cast<int>(Hy41Config::kHcMult),
                stream);

            if (in.vision_features_dev != nullptr && in.vision_feature_total > in.vision_feature_offset) {
                size_t n_img = 0u;
                int32_t* h_img_slots = host_img_slot_indices.data();
                for (int i = 0; i < T; ++i) {
                    if (in.token_ids[static_cast<size_t>(i)] == Hy41Config::kImagePadTokenId) {
                        h_img_slots[n_img++] = i;
                    }
                }
                if (n_img > 0u) {
                    if (in.vision_feature_offset + n_img > in.vision_feature_total) {
                        throw std::invalid_argument(
                            "Hy41Engine: image_pad token count exceeds available vision features");
                    }
                    Q4_CHECK(cudaMemcpyAsync(dev_img_slot_indices.data(), h_img_slots,
                                             n_img * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
                    const __nv_bfloat16* feat_base =
                        static_cast<const __nv_bfloat16*>(in.vision_features_dev) +
                        in.vision_feature_offset * Hy41Config::kHiddenSize;
                    hy41_scatter_image_features_kernel<<<
                        static_cast<unsigned int>(n_img), 256, 0, stream>>>(
                        feat_base, dev_img_slot_indices.data(), x_streams,
                        static_cast<int>(n_img), static_cast<int>(Hy41Config::kHiddenSize));
                    Q4_CHECK_CUDA_LAUNCH();
                }
            }
        }

        // 4. 42 层完整前向循环。
        const bool fuse_ihc = fused_ihc_enabled;
        bool attn_pre_ready = false;
        for (size_t layer_idx = 0; layer_idx < Hy41Config::kNumLayers; ++layer_idx) {
            const Hy41LayerWeights& lw = weights.layer(layer_idx);

            // 4a. 4 层 16 位原生 BF16 Engram 融合（层 1, 11, 21, 31）：等待后台收集并异步 H2D。
            if (use_engram && lw.engram_slot >= 0) {
                const size_t eslot = static_cast<size_t>(lw.engram_slot);
                Hy41EngramSlotView ev{};
                if (prof_on) {
                    const auto tw0 = std::chrono::steady_clock::now();
                    ev = engram_pipeline->wait_and_h2d_async(
                        eslot, stream, engram_copy_stream.get());
                    const double wait_us = std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - tw0).count();
                    record_cpu_wait_us(Hy41StageProfileId::EngramCpuWait, wait_us);
                } else {
                    ev = engram_pipeline->wait_and_h2d_async(
                        eslot, stream, engram_copy_stream.get());
                }
                auto eng_scope = arena->scope();
                const size_t eng_ws_bytes = hy41_engram_workspace_bytes(static_cast<size_t>(T));
                void* eng_ws = arena->alloc_bytes(eng_ws_bytes);
                OptionalStageScope eng_prof(
                    stage_profiler, prof_on, Hy41StageProfileId::Engram, stream);
                launch_hy41_engram_forward(
                    blas.get(), weights.engram_layer(eslot),
                    ev.device_bf16, ev.device_mask,
                    x_streams, static_cast<size_t>(T),
                    eng_ws, eng_ws_bytes, stream);
            }

            // 4b. 注意力分支（融合 iHC 前置归一化 -> MLA/SWA/零拷贝分页 IndexPool -> 融合后置写回）。
            {
                auto attn_scope = arena->scope();
                const Hy41AttentionWeights& aw = lw.attn;
                const int num_heads = static_cast<int>(aw.num_heads);
                const int q_dim = num_heads * static_cast<int>(Hy41Config::kQkHeadDim);
                const float theta = aw.is_swa ? Hy41Config::kRopeThetaSwa : Hy41Config::kRopeThetaSparse;

                if (!attn_pre_ready) {
                    OptionalStageScope ihc_pre(
                        stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
                    launch_ihc_pre_collapse_rmsnorm(
                        x_streams, lw.hc_attn.hc_fn, lw.hc_attn.hc_base, lw.hc_attn.hc_scale,
                        lw.input_layernorm, h_norm, post_weights, T,
                        static_cast<int>(Hy41Config::kHiddenSize),
                        static_cast<int>(Hy41Config::kHcMult),
                        Hy41Config::kRmsNormEps, Hy41Config::kHcEps, Hy41Config::kHcMagnitude, stream);
                }

                const size_t mla_pre_prof =
                    prof_on ? stage_profiler.begin(Hy41StageProfileId::MlaAttn, stream)
                            : Hy41StageProfiler::kInvalidRecord;

                __nv_bfloat16* q_resid =
                    arena->alloc<__nv_bfloat16>(static_cast<size_t>(T) * Hy41Config::kQLoraRank);
                __nv_bfloat16* q_full =
                    arena->alloc<__nv_bfloat16>(static_cast<size_t>(T) * static_cast<size_t>(q_dim));
                __nv_bfloat16* gate =
                    arena->alloc<__nv_bfloat16>(static_cast<size_t>(T) * static_cast<size_t>(q_dim));
                __nv_bfloat16* attn_out =
                    arena->alloc<__nv_bfloat16>(static_cast<size_t>(T) * static_cast<size_t>(q_dim));

                const size_t proj_ws_bytes =
                    (T > kHy41Fp8DirectMaxM)
                        ? std::min<size_t>(
                              size_t{64} << 20,
                              std::max<size_t>(
                                  size_t{32} << 20,
                                  hy41_fp8_linear_workspace_bytes(
                                      q_dim, static_cast<int>(Hy41Config::kHiddenSize), 4096) +
                                      (size_t{32} << 20)))
                        : ((T >= kLtSmallMinM) ? kLtMaxWorkspaceBytes : (size_t{256} << 10));
                void* proj_ws = arena->alloc_bytes(proj_ws_bytes);

                const bool packed_qkv_tk =
                    !aw.is_swa && aw.has_indexer && aw.has_packed_qkv_token_key_in();
                const bool packed_qkv = packed_qkv_tk || aw.has_packed_qkv_in();
                const int packed_qkv_stride = packed_qkv_tk
                    ? static_cast<int>(Hy41Config::kQLoraRank + Hy41Config::kKvCompressedDim +
                                       Hy41Config::kIndexerHeadDim)
                    : (packed_qkv
                           ? static_cast<int>(Hy41Config::kQLoraRank + Hy41Config::kKvCompressedDim)
                           : static_cast<int>(Hy41Config::kKvCompressedDim));

                __nv_bfloat16* qkv_packed = nullptr;
                __nv_bfloat16* kv_a_ptr = nullptr;
                if (packed_qkv) {
                    qkv_packed = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(T) * static_cast<size_t>(packed_qkv_stride));
                    gemm_bf16(blas.get(), h_norm, aw.q_a_proj, qkv_packed, T,
                              packed_qkv_stride, static_cast<int>(Hy41Config::kHiddenSize),
                              proj_ws, proj_ws_bytes, stream);
                    launch_hy41_rmsnorm(qkv_packed, aw.q_a_layernorm, q_resid, T,
                                        static_cast<int>(Hy41Config::kQLoraRank),
                                        Hy41Config::kRmsNormEps, stream,
                                        /*x_row_stride=*/packed_qkv_stride, /*y_row_stride=*/0);
                    kv_a_ptr = qkv_packed + Hy41Config::kQLoraRank;
                } else {
                    kv_a_ptr = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(T) * Hy41Config::kKvCompressedDim);
                    gemm_bf16(blas.get(), h_norm, aw.q_a_proj, q_resid, T,
                              static_cast<int>(Hy41Config::kQLoraRank),
                              static_cast<int>(Hy41Config::kHiddenSize),
                              proj_ws, proj_ws_bytes, stream);
                    launch_hy41_rmsnorm(q_resid, aw.q_a_layernorm, q_resid, T,
                                        static_cast<int>(Hy41Config::kQLoraRank),
                                        Hy41Config::kRmsNormEps, stream);
                    gemm_bf16(blas.get(), h_norm, aw.kv_a_proj_with_mqa, kv_a_ptr, T,
                              static_cast<int>(Hy41Config::kKvCompressedDim),
                              static_cast<int>(Hy41Config::kHiddenSize),
                              proj_ws, proj_ws_bytes, stream);
                }

                if (aw.is_fp8) {
                    launch_hy41_fp8_linear(blas.get(), q_resid, aw.q_b_proj_fp8.weight,
                                           aw.q_b_proj_fp8.scale, q_full, T, q_dim,
                                           static_cast<int>(Hy41Config::kQLoraRank),
                                           proj_ws, proj_ws_bytes, stream);
                    launch_hy41_fp8_linear(blas.get(), h_norm, aw.linear_gate_fp8.weight,
                                           aw.linear_gate_fp8.scale, gate, T, q_dim,
                                           static_cast<int>(Hy41Config::kHiddenSize),
                                           proj_ws, proj_ws_bytes, stream);
                } else {
                    gemm_bf16(blas.get(), q_resid, aw.q_b_proj_bf16, q_full, T, q_dim,
                              static_cast<int>(Hy41Config::kQLoraRank),
                              proj_ws, proj_ws_bytes, stream);
                    gemm_bf16(blas.get(), h_norm, aw.linear_gate_bf16, gate, T, q_dim,
                              static_cast<int>(Hy41Config::kHiddenSize),
                              proj_ws, proj_ws_bytes, stream);
                }

                launch_hy41_mrope(q_full, q_full, dev_pos_t.data(), dev_pos_h.data(), dev_pos_w.data(),
                                  T, num_heads, static_cast<int>(Hy41Config::kQkHeadDim),
                                  static_cast<int>(Hy41Config::kQkNopeHeadDim),
                                  static_cast<int>(Hy41Config::kQkRopeHeadDim),
                                  theta, stream);

                Hy41KvCacheDeviceView kv_view{};
                Hy41KvCacheDeviceMutView kv_mut{};
                int sparse_idx = -1;
                if (aw.is_swa) {
                    const int swa_layer_idx = Hy41Config::swa_slot_for_layer(layer_idx);
                    kv_mut = make_swa_kv_mut_view(swa_layer_idx, in.swa_slot);
                    kv_view = make_swa_kv_view(swa_layer_idx, in.swa_slot, kv_len);
                } else {
                    sparse_idx = Hy41Config::sparse_slot_for_layer(layer_idx);
                    kv_mut = make_sparse_kv_mut_view(sparse_idx, dev_page_table.data());
                    kv_view = make_sparse_kv_view(sparse_idx, dev_page_table.data(), kv_len);
                }

                launch_hy41_kv_prep_and_append(
                    kv_a_ptr, aw.kv_a_layernorm, dev_pos_t.data(), dev_pos_h.data(), dev_pos_w.data(),
                    nullptr, &kv_mut, start_pos, T, Hy41Config::kRmsNormEps, theta, stream,
                    /*kv_a_row_stride=*/packed_qkv_stride);

                const bool run_indexer = !aw.is_swa && aw.has_indexer;
                if (run_indexer && prof_on) {
                    stage_profiler.end(mla_pre_prof, stream);
                }

                // 稀疏层执行零拷贝分页 IndexPool 索引器（完全省去全历史组键收集拷贝）。
                int32_t* sparse_indices_dev = nullptr;
                if (run_indexer) {
                    sparse_indices_dev = arena->alloc<int32_t>(
                        static_cast<size_t>(T) * Hy41Config::kIndexerCandidateTopK);
                    auto idx_scope = arena->scope();

                    __nv_bfloat16* q_idx = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(T) * Hy41Config::kIndexerNumHeads *
                        Hy41Config::kIndexerHeadDim);
                    __nv_bfloat16* new_tok_keys = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(T) * Hy41Config::kIndexerHeadDim);
                    float* head_weights = arena->alloc<float>(
                        static_cast<size_t>(T) * Hy41Config::kIndexerNumHeads);

                    {
                        OptionalStageScope ip_prep(
                            stage_profiler, prof_on, Hy41StageProfileId::IndexPool, stream);
                        gemm_bf16(blas.get(), q_resid, aw.indexer.query_projection, q_idx, T,
                                  static_cast<int>(Hy41Config::kIndexerNumHeads *
                                                   Hy41Config::kIndexerHeadDim),
                                  static_cast<int>(Hy41Config::kQLoraRank),
                                  proj_ws, proj_ws_bytes, stream);
                        launch_hy41_mrope(
                            q_idx, q_idx, dev_pos_t.data(), dev_pos_h.data(), dev_pos_w.data(),
                            T, static_cast<int>(Hy41Config::kIndexerNumHeads),
                            static_cast<int>(Hy41Config::kIndexerHeadDim),
                            static_cast<int>(Hy41Config::kIndexerHeadDim - Hy41Config::kQkRopeHeadDim),
                            static_cast<int>(Hy41Config::kQkRopeHeadDim),
                            Hy41Config::kRopeThetaSparse, stream);

                        if (packed_qkv_tk) {
                            launch_hy41_rmsnorm(
                                qkv_packed + Hy41Config::kQLoraRank + Hy41Config::kKvCompressedDim,
                                aw.indexer.token_key_norm, new_tok_keys, T,
                                static_cast<int>(Hy41Config::kIndexerHeadDim),
                                Hy41Config::kRmsNormEps, stream,
                                /*x_row_stride=*/packed_qkv_stride, /*y_row_stride=*/0);
                        } else {
                            gemm_bf16(blas.get(), h_norm, aw.indexer.token_key_projection, new_tok_keys, T,
                                      static_cast<int>(Hy41Config::kIndexerHeadDim),
                                      static_cast<int>(Hy41Config::kHiddenSize),
                                      proj_ws, proj_ws_bytes, stream);
                            launch_hy41_rmsnorm(new_tok_keys, aw.indexer.token_key_norm, new_tok_keys, T,
                                                static_cast<int>(Hy41Config::kIndexerHeadDim),
                                                Hy41Config::kRmsNormEps, stream);
                        }

                        __nv_bfloat16* recent_ring = slot_recent_ring(in.swa_slot, sparse_idx);
                        if (newly_completed_groups > 0) {
                            __nv_bfloat16* assembled = arena->alloc<__nv_bfloat16>(
                                static_cast<size_t>(total_after_tail) * Hy41Config::kIndexerHeadDim);
                            __nv_bfloat16* new_groups = arena->alloc<__nv_bfloat16>(
                                static_cast<size_t>(newly_completed_groups) *
                                Hy41Config::kIndexerHeadDim);

                            hy41_indexpool_assemble_keys_kernel<<<
                                static_cast<unsigned int>(total_after_tail),
                                static_cast<unsigned int>(Hy41Config::kIndexerHeadDim), 0, stream>>>(
                                recent_ring, new_tok_keys, assembled,
                                group_start_pos, tail_len, total_after_tail);
                            Q4_CHECK_CUDA_LAUNCH();

                            launch_hy41_indexpool_compress_groups(
                                assembled, dev_group_pos_t.data(), dev_group_pos_h.data(),
                                dev_group_pos_w.data(),
                                aw.indexer.key_value_projection,
                                aw.indexer.key_gate_projection,
                                aw.indexer.intra_group_ape,
                                aw.indexer.key_norm,
                                new_groups, newly_completed_groups,
                                Hy41Config::kRmsNormEps, Hy41Config::kRopeThetaSparse, stream);

                            hy41_indexpool_scatter_groups_kernel<<<
                                static_cast<unsigned int>(newly_completed_groups),
                                static_cast<unsigned int>(Hy41Config::kIndexerHeadDim), 0, stream>>>(
                                new_groups, indexpool_layer_pool(sparse_idx), dev_page_table.data(),
                                start_group, newly_completed_groups);
                            Q4_CHECK_CUDA_LAUNCH();
                        }

                        hy41_indexpool_update_recent_kernel<<<
                            static_cast<unsigned int>(T),
                            static_cast<unsigned int>(Hy41Config::kIndexerHeadDim), 0, stream>>>(
                            new_tok_keys, recent_ring, start_pos, T);
                        Q4_CHECK_CUDA_LAUNCH();

                        launch_hy41_indexpool_head_weights(
                            h_norm, aw.indexer.head_weight_projection, head_weights, T,
                            static_cast<int>(Hy41Config::kHiddenSize),
                            static_cast<int>(Hy41Config::kIndexerNumHeads),
                            static_cast<int>(Hy41Config::kIndexerHeadDim), stream);
                    }

                    Hy41PagedIndexPoolDeviceView k_pool{};
                    k_pool.paged_group_keys = indexpool_layer_pool(sparse_idx);
                    k_pool.page_tables = dev_page_table.data();
                    k_pool.max_pages_per_seq = static_cast<int>(kHy41MaxPagesPerSeq);
                    k_pool.groups_per_page = static_cast<int>(kHy41GroupsPerPage);
                    k_pool.dev_num_groups = dev_single_num_groups.data();
                    k_pool.query_to_seq = dev_zero_seq_ids.data();
                    k_pool.num_seqs = 1;
                    k_pool.max_groups_bound = total_complete_groups;

                    void* scores_ws = nullptr;
                    size_t scores_ws_bytes = 0u;
                    if (total_complete_groups > 511) {
                        const size_t avail_cap =
                            (arena->remaining() > (size_t{4} << 20))
                                ? (arena->remaining() - (size_t{4} << 20))
                                : kHy41DefaultIndexPoolScoreCapBytes;
                        const size_t effective_score_cap =
                            std::min(score_cap_bytes,
                                     std::max<size_t>(kHy41DefaultIndexPoolScoreCapBytes, avail_cap));
                        const Hy41IndexPoolWorkspacePlan ws_plan =
                            hy41_plan_indexpool_scores_workspace(
                                static_cast<size_t>(T),
                                static_cast<size_t>(total_complete_groups),
                                effective_score_cap);
                        scores_ws_bytes = ws_plan.workspace_bytes;
                        scores_ws = arena->alloc_bytes(scores_ws_bytes);
                    }

                    IndexPoolStageHookCtx hook_ctx{};
                    Hy41IndexPoolTimingHooks hooks{};
                    if (prof_on) {
                        hooks = make_indexpool_timing_hooks(hook_ctx);
                    }
                    size_t layer_rounds = 0u;
                    launch_hy41_indexpool_batched(
                        q_idx, k_pool, head_weights, dev_query_positions.data(),
                        sparse_indices_dev, scores_ws, scores_ws_bytes,
                        T, static_cast<int>(Hy41Config::kIndexerCompressRatio),
                        static_cast<int>(Hy41Config::kIndexerCandidateTopK), stream,
                        prof_on ? &hooks : nullptr, &layer_rounds);
                    step_indexpool_rounds += layer_rounds;

                    // 为 DFly2.1 保存 5 个目标稀疏层 {25,29,33,37,41} 的稀疏索引。
                    const int df_idx = hy41_dfly_target_idx(layer_idx);
                    if (df_idx >= 0) {
                        OptionalStageScope ip_save(
                            stage_profiler, prof_on, Hy41StageProfileId::IndexPool, stream);
                        if (in.emit_all_tokens &&
                            static_cast<size_t>(T) <= Hy41Config::kDflyBlockSize) {
                            Q4_CHECK(cudaMemcpyAsync(
                                slot_dfly_indices_row(in.swa_slot, static_cast<size_t>(df_idx), 0u),
                                sparse_indices_dev,
                                static_cast<size_t>(T) * Hy41Config::kIndexerCandidateTopK *
                                    sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, stream));
                        } else {
                            Q4_CHECK(cudaMemcpyAsync(
                                slot_dfly_indices_row(in.swa_slot, static_cast<size_t>(df_idx), 0u),
                                sparse_indices_dev +
                                    static_cast<size_t>(T - 1) * Hy41Config::kIndexerCandidateTopK,
                                Hy41Config::kIndexerCandidateTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                }

                const size_t mla_post_prof =
                    (run_indexer && prof_on)
                        ? stage_profiler.begin(Hy41StageProfileId::MlaAttn, stream)
                        : mla_pre_prof;

                // 执行 MLA 注意力：
                // - SWA-512 预填充（T >= 16）：只展开窗口 [swa_kv_start, kv_len)（<=2048），
                //   始终走高速 SM120 矩阵核心 FlashAttention！
                // - 稀疏层中短上下文预填充（T >= 16 且 kv_len <= 8192，且临时显存充足）：
                //   kv_len <= 2048 走全因果矩阵核心 FlashAttention，2048 < kv_len <= 8192 走带位图跳块的
                //   稀疏矩阵核心 FlashAttention（消除 4K 预填充回退解码核的性能断崖）！
                // - 超长上下文稀疏预填充（kv_len > 8192，T >= 16）：单次调用压缩 KV 32 头共享预填充核，
                //   避免 256-token 切片碎片化！
                const int swa_window = aw.is_swa ? static_cast<int>(Hy41Config::kSwaWindowSize) : 0;
                const int exp_count_cand = aw.is_swa ? swa_kv_count : kv_len;
                const size_t gather_bytes_cand =
                    hy41_mla_expand_gather_bytes(exp_count_cand) + (size_t{16} << 20);
                const size_t need_exp_bytes =
                    align256(static_cast<size_t>(exp_count_cand) * static_cast<size_t>(num_heads) *
                             static_cast<size_t>(kMlaKvBProjHeadStride) * sizeof(__nv_bfloat16)) +
                    align256(static_cast<size_t>(exp_count_cand) * Hy41Config::kQkRopeHeadDim *
                             sizeof(__nv_bfloat16)) +
                    align256(gather_bytes_cand) + size_t{4096};
                const bool exp_fits_arena = need_exp_bytes <= arena->remaining();
                const bool swa_expanded_ok =
                    aw.is_swa && (T >= 16) &&
                    (swa_kv_count <= static_cast<int>(kHy41SwaRingCapacity)) && exp_fits_arena;
                const bool sparse_expanded_ok =
                    !aw.is_swa && (T >= 16) && (kv_len <= 8192) && exp_fits_arena;

                if (swa_expanded_ok || sparse_expanded_ok) {
                    auto exp_scope = arena->scope();
                    const int exp_start = aw.is_swa ? swa_kv_start : 0;
                    const int exp_count = exp_count_cand;
                    const int32_t* exp_qpos =
                        (aw.is_swa && exp_start > 0) ? dev_query_positions_rel.data()
                                                     : dev_query_positions.data();
                    const bool pass_sparse_idx =
                        !aw.is_swa && (kv_len > static_cast<int>(Hy41Config::kIndexerCandidateTopK)) &&
                        (sparse_indices_dev != nullptr);

                    __nv_bfloat16* kv_expanded = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(exp_count) * static_cast<size_t>(num_heads) *
                        static_cast<size_t>(kMlaKvBProjHeadStride));
                    __nv_bfloat16* k_rope_out = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(exp_count) * Hy41Config::kQkRopeHeadDim);
                    void* gather_ws = arena->alloc_bytes(gather_bytes_cand);

                    launch_hy41_mla_expand_kv_range(
                        blas.get(), kv_view, aw.kv_b_proj, kv_expanded, k_rope_out,
                        gather_ws, gather_bytes_cand, exp_start, exp_count, num_heads, stream);
                    // 注意：稀疏层在 kv_len <= 2048 时与全因果完全一致，传 nullptr 命中全因果矩阵核心；
                    // 2048 < kv_len <= 8192 传 sparse_indices_dev 命中稀疏矩阵核心预填充核。
                    launch_hy41_mla_expanded_prefill(
                        q_full, kv_expanded, k_rope_out, gate,
                        aw.learnable_sink_param, nullptr,
                        exp_qpos, swa_window,
                        pass_sparse_idx ? sparse_indices_dev : nullptr,
                        pass_sparse_idx ? static_cast<int>(Hy41Config::kIndexerCandidateTopK) : 0,
                        attn_out, T, exp_count, num_heads, kMlaSoftmaxScale, stream);
                } else {
                    auto abs_scope = arena->scope();
                    const bool use_chunked_sparse_prefill = (!aw.is_swa && T >= 16);
                    // Chunked sparse prefill writes BF16 o_latent directly (no FP32 buffer or
                    // separate FP32->BF16 conversion workspace).
                    const size_t per_q_bytes =
                        static_cast<size_t>(num_heads) * Hy41Config::kKvLoraRank *
                        (use_chunked_sparse_prefill
                             ? (2u * sizeof(__nv_bfloat16))
                             : (sizeof(__nv_bfloat16) + sizeof(float) + sizeof(__nv_bfloat16)));
                    const size_t avail = arena->remaining();
                    const int max_q_fit =
                        (avail > (size_t{1} << 20))
                            ? std::max(1, static_cast<int>((avail - (size_t{1} << 20)) / per_q_bytes))
                            : 1;
                    const int chunk_q = use_chunked_sparse_prefill
                                            ? std::min(T, max_q_fit)
                                            : std::min(T, std::min(256, max_q_fit));
                    __nv_bfloat16* q_abs = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(chunk_q) * static_cast<size_t>(num_heads) *
                        Hy41Config::kKvLoraRank);
                    __nv_bfloat16* o_lat_bf16 = nullptr;
                    float* o_lat = nullptr;
                    size_t unabs_bf16_bytes = 0u;
                    void* unabs_ws = nullptr;
                    if (use_chunked_sparse_prefill) {
                        o_lat_bf16 = arena->alloc<__nv_bfloat16>(
                            static_cast<size_t>(chunk_q) * static_cast<size_t>(num_heads) *
                            Hy41Config::kKvLoraRank);
                    } else {
                        o_lat = arena->alloc<float>(
                            static_cast<size_t>(chunk_q) * static_cast<size_t>(num_heads) *
                            Hy41Config::kKvLoraRank);
                        unabs_bf16_bytes =
                            (chunk_q >= 4)
                                ? align256(static_cast<size_t>(chunk_q) *
                                           static_cast<size_t>(num_heads) *
                                           Hy41Config::kKvLoraRank * sizeof(__nv_bfloat16))
                                : size_t{0};
                        unabs_ws = (unabs_bf16_bytes > 0u) ? arena->alloc_bytes(unabs_bf16_bytes)
                                                           : nullptr;
                    }

                    for (int q_off = 0; q_off < T; q_off += chunk_q) {
                        const int cur_q = std::min(chunk_q, T - q_off);
                        const __nv_bfloat16* q_cur =
                            q_full + static_cast<size_t>(q_off) * static_cast<size_t>(q_dim);
                        const __nv_bfloat16* g_cur =
                            gate + static_cast<size_t>(q_off) * static_cast<size_t>(q_dim);
                        __nv_bfloat16* o_cur =
                            attn_out + static_cast<size_t>(q_off) * static_cast<size_t>(q_dim);
                        const int32_t* sp_cur =
                            sparse_indices_dev
                                ? (sparse_indices_dev +
                                   static_cast<size_t>(q_off) * Hy41Config::kIndexerCandidateTopK)
                                : nullptr;

                        launch_hy41_mla_absorb_q_gemm(
                            blas.get(), q_cur, aw.kv_b_proj, q_abs, cur_q, num_heads, stream);
                        if (use_chunked_sparse_prefill) {
                            launch_hy41_mla_chunked_sparse_prefill_bf16(
                                q_abs, q_cur,
                                static_cast<int>(Hy41Config::kQkHeadDim),
                                static_cast<int>(Hy41Config::kQkNopeHeadDim),
                                kv_view, dev_query_positions.data() + q_off,
                                swa_window, sp_cur,
                                sp_cur ? static_cast<int>(Hy41Config::kIndexerCandidateTopK) : 0,
                                /*broadcast_sparse_indices=*/false,
                                aw.learnable_sink_param, nullptr,
                                o_lat_bf16, cur_q, num_heads, kMlaSoftmaxScale, stream);
                            launch_hy41_mla_unabsorb_v_gated_bf16_gemm(
                                blas.get(), o_lat_bf16, aw.kv_b_proj, g_cur, o_cur,
                                cur_q, num_heads, stream);
                        } else {
                            launch_hy41_mla_absorbed_decode(
                                q_abs, q_cur,
                                static_cast<int>(Hy41Config::kQkHeadDim),
                                static_cast<int>(Hy41Config::kQkNopeHeadDim),
                                kv_view, dev_query_positions.data() + q_off,
                                swa_window, sp_cur,
                                sp_cur ? static_cast<int>(Hy41Config::kIndexerCandidateTopK) : 0,
                                /*broadcast_sparse_indices=*/false,
                                nullptr, 0,
                                aw.learnable_sink_param, nullptr,
                                o_lat, cur_q, num_heads, kMlaSoftmaxScale, stream);
                            launch_hy41_mla_unabsorb_v_gated_gemm(
                                blas.get(), o_lat, aw.kv_b_proj, g_cur, o_cur,
                                unabs_ws, unabs_bf16_bytes, cur_q, num_heads, stream);
                        }
                    }
                }

                // o_proj -> 融合 post_proj_norm + iHC 后置残差写回。
                if (aw.is_fp8) {
                    launch_hy41_fp8_linear(blas.get(), attn_out, aw.o_proj_fp8.weight,
                                           aw.o_proj_fp8.scale, h_out, T,
                                           static_cast<int>(Hy41Config::kHiddenSize), q_dim,
                                           proj_ws, proj_ws_bytes, stream);
                } else {
                    gemm_bf16(blas.get(), attn_out, aw.o_proj_bf16, h_out, T,
                              static_cast<int>(Hy41Config::kHiddenSize), q_dim,
                              proj_ws, proj_ws_bytes, stream);
                }
                if (prof_on) {
                    stage_profiler.end(mla_post_prof, stream);
                }
                {
                    OptionalStageScope ihc_post(
                        stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
                    if (fuse_ihc) {
                        launch_ihc_post_norm_add_and_next_pre_collapse_rmsnorm(
                            x_streams, h_out, nullptr, aw.post_proj_norm, post_weights, x_streams,
                            lw.hc_mlp.hc_fn, lw.hc_mlp.hc_base, lw.hc_mlp.hc_scale,
                            lw.post_attention_layernorm, h_norm, post_weights, T,
                            static_cast<int>(Hy41Config::kHiddenSize),
                            static_cast<int>(Hy41Config::kHcMult),
                            Hy41Config::kRmsNormEps, Hy41Config::kHcEps, Hy41Config::kHcMagnitude,
                            stream);
                    } else {
                        launch_ihc_post_norm_add(
                            x_streams, h_out, nullptr, aw.post_proj_norm, post_weights, x_streams, T,
                            static_cast<int>(Hy41Config::kHiddenSize),
                            static_cast<int>(Hy41Config::kHcMult),
                            Hy41Config::kRmsNormEps, stream);
                    }
                }
            }

            // 4c. MLP / LatentMoE 分支（非 Engram 层边界直接融合下一层注意力前置合流归一化）。
            const bool fuse_to_next_attn =
                fuse_ihc &&
                (layer_idx + 1u < Hy41Config::kNumLayers) &&
                (Hy41Config::engram_slot_for_layer(layer_idx + 1u) < 0);
            IhcNextBranchSpec next_attn{};
            if (fuse_to_next_attn) {
                const Hy41LayerWeights& next_lw = weights.layer(layer_idx + 1u);
                next_attn = IhcNextBranchSpec{
                    next_lw.hc_attn.hc_fn,
                    next_lw.hc_attn.hc_base,
                    next_lw.hc_attn.hc_scale,
                    next_lw.input_layernorm,
                };
            }
            emit_mlp_or_moe_branch(
                lw, x_streams, h_norm, h_out, post_weights, T, stream, prof_on,
                /*pre_already_computed=*/fuse_ihc,
                fuse_to_next_attn ? &next_attn : nullptr,
                /*allow_aux_overlap=*/true);
            attn_pre_ready = fuse_to_next_attn;
        }

        // 5. 融合 hc_head 合流 + model.norm（最终归一化）+ 保存锚点隐藏状态供 DFly2.1 使用。
        {
            OptionalStageScope ihc_head(stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
            const Hy41HcHeadWeights& hch = weights.hc_head();
            launch_ihc_head_collapse_rmsnorm(
                x_streams, hch.hc_head_fn, hch.hc_head_base, hch.hc_head_scale,
                weights.final_norm(), h_norm, T,
                static_cast<int>(Hy41Config::kHiddenSize),
                static_cast<int>(Hy41Config::kHcMult),
                Hy41Config::kRmsNormEps, Hy41Config::kHcEps, stream);

            if (in.emit_all_tokens && static_cast<size_t>(T) <= Hy41Config::kDflyBlockSize) {
                Q4_CHECK(cudaMemcpyAsync(
                    slot_hidden_row(in.swa_slot, 0u), h_norm,
                    static_cast<size_t>(T) * Hy41Config::kHiddenSize * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream));
            } else {
                Q4_CHECK(cudaMemcpyAsync(
                    slot_hidden_row(in.swa_slot, 0u),
                    h_norm + static_cast<size_t>(T - 1) * Hy41Config::kHiddenSize,
                    Hy41Config::kHiddenSize * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }

        // 6. 主 BF16 lm_head（严格 FP32 累加）与无损采样 / 贪心输出。
        if (in.skip_lm_head || (logits_out == nullptr && out_token_ids == nullptr)) {
            finalize_step();
            return;
        }

        const int num_emit = in.emit_all_tokens ? T : 1;
        const __nv_bfloat16* emit_h =
            in.emit_all_tokens ? h_norm
                               : (h_norm + static_cast<size_t>(T - 1) * Hy41Config::kHiddenSize);
        const int vocab = static_cast<int>(Hy41Config::kVocabSize);
        const bool fast_greedy =
            (logits_out == nullptr) && (scfg.temperature == 0.0f) && !has_penalties &&
            (num_emit <= kLmHeadArgmaxMaxBatchM);
        const bool fast_topk =
            (logits_out == nullptr) && (scfg.temperature > 0.0f) && !has_penalties &&
            (scfg.min_p == 0.0f) && (scfg.top_k >= 1) && (scfg.top_k <= kLmHeadMaxTopK) &&
            (num_emit <= kLmHeadMaxBatchM);

        auto head_scope = arena->scope();
        if (fast_greedy) {
            {
                OptionalStageScope lm_prof(
                    stage_profiler, prof_on, Hy41StageProfileId::LmHead, stream);
                const LmHeadArgmaxPlan plan_arg =
                    plan_lm_head_argmax(vocab, static_cast<int>(Hy41Config::kHiddenSize),
                                        kSm120DefaultSms, num_emit);
                void* arg_ws = arena->alloc_bytes(plan_arg.total_workspace_bytes);
                launch_lm_head_greedy_argmax_batched(
                    emit_h, weights.lm_head(), dev_out_token_ids.data(),
                    arg_ws, plan_arg.total_workspace_bytes,
                    num_emit, vocab, static_cast<int>(Hy41Config::kHiddenSize), stream);
            }
            if (out_token_ids != nullptr) {
                Q4_CHECK(cudaMemcpyAsync(host_out_token_ids.data(), dev_out_token_ids.data(),
                                         static_cast<size_t>(num_emit) * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
                sync_stream_profiled(stream, prof_on);
                out_token_ids->assign(host_out_token_ids.data(),
                                      host_out_token_ids.data() + num_emit);
            }
            finalize_step();
            return;
        }

        if (fast_topk) {
            {
                OptionalStageScope lm_prof(
                    stage_profiler, prof_on, Hy41StageProfileId::LmHead, stream);
                const int k_max = scfg.top_k;
                const LmHeadTopKPlan tk_plan = plan_lm_head_topk(
                    vocab, static_cast<int>(Hy41Config::kHiddenSize), k_max, num_emit);
                float* topk_vals = arena->alloc<float>(static_cast<size_t>(num_emit) * k_max);
                int32_t* topk_ids = arena->alloc<int32_t>(static_cast<size_t>(num_emit) * k_max);
                void* tk_ws = arena->alloc_bytes(tk_plan.total_workspace_bytes);

                for (int r = 0; r < num_emit; ++r) {
                    host_single_temp.data()[r] = scfg.temperature;
                    host_single_topk.data()[r] = scfg.top_k;
                    host_single_topp.data()[r] = scfg.top_p;
                    host_single_u.data()[r] = in.uniform_u;
                }
                Q4_CHECK(cudaMemcpyAsync(dev_single_temp.data(), host_single_temp.data(),
                                         static_cast<size_t>(num_emit) * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
                Q4_CHECK(cudaMemcpyAsync(dev_single_topk.data(), host_single_topk.data(),
                                         static_cast<size_t>(num_emit) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
                Q4_CHECK(cudaMemcpyAsync(dev_single_topp.data(), host_single_topp.data(),
                                         static_cast<size_t>(num_emit) * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
                Q4_CHECK(cudaMemcpyAsync(dev_single_u.data(), host_single_u.data(),
                                         static_cast<size_t>(num_emit) * sizeof(double),
                                         cudaMemcpyHostToDevice, stream));

                launch_lm_head_topk_bf16_batched(
                    emit_h, weights.lm_head(), topk_vals, topk_ids,
                    tk_ws, tk_plan.total_workspace_bytes,
                    num_emit, vocab, static_cast<int>(Hy41Config::kHiddenSize), k_max, stream);
                launch_sample_from_topk_f32_batched(
                    topk_vals, topk_ids, dev_out_token_ids.data(),
                    dev_single_temp.data(), dev_single_topk.data(),
                    dev_single_topp.data(), dev_single_u.data(),
                    num_emit, k_max, vocab, stream);
            }
            if (out_token_ids != nullptr) {
                Q4_CHECK(cudaMemcpyAsync(host_out_token_ids.data(), dev_out_token_ids.data(),
                                         static_cast<size_t>(num_emit) * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
                sync_stream_profiled(stream, prof_on);
                out_token_ids->assign(host_out_token_ids.data(),
                                      host_out_token_ids.data() + num_emit);
            }
            finalize_step();
            return;
        }

        __nv_bfloat16* logits_buf = logits_out;
        if (logits_buf == nullptr) {
            logits_buf = arena->alloc<__nv_bfloat16>(
                static_cast<size_t>(num_emit) * static_cast<size_t>(vocab));
        }
        {
            OptionalStageScope lm_prof(stage_profiler, prof_on, Hy41StageProfileId::LmHead, stream);
            const size_t lm_gemm_ws_bytes = size_t{32} << 20;
            void* lm_gemm_ws = arena->alloc_bytes(lm_gemm_ws_bytes);
            gemm_bf16(blas.get(), emit_h, weights.lm_head(), logits_buf, num_emit, vocab,
                      static_cast<int>(Hy41Config::kHiddenSize), lm_gemm_ws, lm_gemm_ws_bytes, stream);

            if (out_token_ids != nullptr) {
                const SamplerWorkspaceLayout sws_layout = plan_sampler_workspace(vocab);
                void* sampler_ws = arena->alloc_bytes(sws_layout.total_bytes);

                const int32_t* dev_p_prompt = nullptr;
                const int32_t* dev_p_output = nullptr;
                if (has_penalties) {
                    ensure_penalty_capacity(in.penalty_prompt_ids.size(), in.penalty_output_ids.size());
                    if (!in.penalty_prompt_ids.empty()) {
                        Q4_CHECK(cudaMemcpyAsync(dev_penalty_prompt_ids.data(),
                                                 in.penalty_prompt_ids.data(),
                                                 in.penalty_prompt_ids.size() * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream));
                        dev_p_prompt = dev_penalty_prompt_ids.data();
                    }
                    if (!in.penalty_output_ids.empty()) {
                        Q4_CHECK(cudaMemcpyAsync(dev_penalty_output_ids.data(),
                                                 in.penalty_output_ids.data(),
                                                 in.penalty_output_ids.size() * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream));
                        dev_p_output = dev_penalty_output_ids.data();
                    }
                }

                for (int r = 0; r < num_emit; ++r) {
                    launch_sample_bf16(
                        logits_buf + static_cast<size_t>(r) * static_cast<size_t>(vocab),
                        dev_out_token_ids.data() + r,
                        scfg,
                        dev_p_prompt, static_cast<int>(in.penalty_prompt_ids.size()),
                        dev_p_output, static_cast<int>(in.penalty_output_ids.size()),
                        in.uniform_u, vocab, sampler_ws, sws_layout.total_bytes, stream);
                }
            }
        }
        if (out_token_ids != nullptr) {
            Q4_CHECK(cudaMemcpyAsync(host_out_token_ids.data(), dev_out_token_ids.data(),
                                     static_cast<size_t>(num_emit) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
            sync_stream_profiled(stream, prof_on);
            out_token_ids->assign(host_out_token_ids.data(),
                                  host_out_token_ids.data() + num_emit);
        }
        finalize_step();
    }

    // ------------------------------------------------------------------------
    // 多序列并行纯文本预填充（B = 1..32，无视觉输入、无采样惩罚）
    // ------------------------------------------------------------------------
    void forward_prefill_batch_impl(
        std::span<const Hy41SequenceForwardInput> items,
        std::vector<std::optional<int32_t>>& out_next_tokens,
        cudaStream_t stream) {
        if (items.empty()) {
            out_next_tokens.clear();
            return;
        }
        if (items.size() > kHy41MaxDecodeBatch) {
            throw std::invalid_argument(
                "Hy41Engine::forward_prefill_batch: batch size exceeds 32");
        }
        if (stream == nullptr) stream = primary_stream.get();
        blas.bind(stream);

        struct SeqMeta {
            int offset = 0;
            int num_tokens = 0;
            int start_pos = 0;
            int kv_len = 0;
            int swa_kv_start = 0;
            int swa_kv_count = 0;
            int tail_len = 0;
            int group_start_pos = 0;
            int total_after_tail = 0;
            int newly_completed_groups = 0;
            int start_group = 0;
            int total_complete_groups = 0;
            int group_pos_offset = 0;
            int32_t swa_slot = 0;
            SamplingConfig scfg{};
            bool skip_lm_head = false;
        };

        const int B = static_cast<int>(items.size());
        std::array<SeqMeta, kHy41MaxDecodeBatch> meta{};
        int M = 0;
        int total_new_groups = 0;
        size_t max_pages = 1u;
        bool any_swa_rel = false;

        for (int b = 0; b < B; ++b) {
            const auto& in = items[static_cast<size_t>(b)];
            std::string val_err;
            if (!validate_hy41_sequence_input(in, &val_err)) {
                throw std::invalid_argument("Hy41Engine::forward_prefill_batch: " + val_err);
            }
            if (static_cast<size_t>(in.swa_slot) >= plan.max_swa_slots) {
                throw std::out_of_range("Hy41Engine::forward_prefill_batch: swa_slot out of range");
            }
            if (in.vision_features_dev != nullptr) {
                throw std::invalid_argument(
                    "Hy41Engine::forward_prefill_batch: vision inputs must use forward_sequence");
            }
            if (in.emit_all_tokens) {
                throw std::invalid_argument(
                    "Hy41Engine::forward_prefill_batch: emit_all_tokens is not supported");
            }
            if (in.token_ids.size() > kHy41SafePrefillChunk) {
                throw std::invalid_argument(
                    "Hy41Engine::forward_prefill_batch: sequence chunk exceeds SWA safe limit (1536)");
            }
            const SamplingConfig scfg = normalize_sampling_config(in.sampling);
            const bool has_penalties = (scfg.repetition_penalty != 1.0f) ||
                                       (scfg.frequency_penalty != 0.0f) ||
                                       (scfg.presence_penalty != 0.0f);
            if (has_penalties || !in.penalty_prompt_ids.empty() || !in.penalty_output_ids.empty()) {
                throw std::invalid_argument(
                    "Hy41Engine::forward_prefill_batch: sampling penalties must use forward_sequence");
            }
            for (int prev = 0; prev < b; ++prev) {
                if (meta[static_cast<size_t>(prev)].swa_slot == in.swa_slot) {
                    throw std::invalid_argument(
                        "Hy41Engine::forward_prefill_batch: duplicate swa_slot in batch");
                }
            }

            SeqMeta& sm = meta[static_cast<size_t>(b)];
            sm.offset = M;
            sm.num_tokens = static_cast<int>(in.token_ids.size());
            sm.start_pos = in.start_pos;
            sm.kv_len = sm.start_pos + sm.num_tokens;
            sm.swa_kv_start =
                std::max(0, sm.start_pos - static_cast<int>(Hy41Config::kSwaWindowSize) + 1);
            sm.swa_kv_count = sm.kv_len - sm.swa_kv_start;
            sm.tail_len = sm.start_pos % static_cast<int>(Hy41Config::kIndexerCompressRatio);
            sm.group_start_pos = sm.start_pos - sm.tail_len;
            sm.total_after_tail = sm.tail_len + sm.num_tokens;
            sm.newly_completed_groups =
                sm.total_after_tail / static_cast<int>(Hy41Config::kIndexerCompressRatio);
            sm.start_group = sm.start_pos / static_cast<int>(Hy41Config::kIndexerCompressRatio);
            sm.total_complete_groups =
                sm.kv_len / static_cast<int>(Hy41Config::kIndexerCompressRatio);
            sm.group_pos_offset = total_new_groups;
            sm.swa_slot = in.swa_slot;
            sm.scfg = scfg;
            sm.skip_lm_head = in.skip_lm_head;

            M += sm.num_tokens;
            total_new_groups += sm.newly_completed_groups;
            max_pages = std::max(max_pages,
                                 std::min<size_t>(in.page_table.size(), kHy41MaxPagesPerSeq));
            if (sm.num_tokens >= 16 && sm.swa_kv_start > 0) {
                any_swa_rel = true;
            }
        }

        ensure_step_capacity(static_cast<size_t>(M));
        if (total_new_groups > 0) {
            ensure_group_pos_capacity(static_cast<size_t>(total_new_groups));
        }

        const bool prof_on = stage_profile_enabled.load(std::memory_order_acquire);
        if (arena->used() == 0u) {
            arena->reset_peak();
        }
        size_t step_indexpool_rounds = 0u;
        auto finalize_step = [&]() {
            last_indexpool_score_rounds = step_indexpool_rounds;
            last_scratch_peak_bytes = arena->peak();
            flush_stage_profile_step(stream, prof_on);
        };

        // 1. 填充锁页主机元数据缓冲并更新每槽位置历史环。
        int32_t* h_tok = host_token_ids.data();
        int32_t* h_pt = host_pos_t.data();
        int32_t* h_ph = host_pos_h.data();
        int32_t* h_pw = host_pos_w.data();
        int32_t* h_qp = host_query_positions.data();
        int32_t* h_qp_rel = host_query_positions_rel.data();
        int32_t* h_q2s = host_prefill_q2s.data();
        int32_t* h_swa_slots = host_prefill_swa_slots.data();
        int32_t* h_num_groups = host_prefill_num_groups.data();
        int32_t* gp_t = host_group_pos_t.data();
        int32_t* gp_h = host_group_pos_h.data();
        int32_t* gp_w = host_group_pos_w.data();

        for (int b = 0; b < B; ++b) {
            const auto& in = items[static_cast<size_t>(b)];
            const SeqMeta& sm = meta[static_cast<size_t>(b)];
            auto& pos_hist = slot_pos_history[static_cast<size_t>(sm.swa_slot)];

            h_swa_slots[b] = sm.swa_slot;
            h_num_groups[b] = sm.total_complete_groups;

            const size_t np = std::min<size_t>(in.page_table.size(), kHy41MaxPagesPerSeq);
            std::memcpy(
                host_batch_page_tables.data() + static_cast<size_t>(b) * kHy41MaxPagesPerSeq,
                in.page_table.data(),
                np * sizeof(int32_t));

            for (int i = 0; i < sm.num_tokens; ++i) {
                const size_t ui = static_cast<size_t>(i);
                const size_t dst = static_cast<size_t>(sm.offset + i);
                h_tok[dst] = in.token_ids[ui];
                const int32_t pt = in.pos_t.empty() ? (sm.start_pos + i) : in.pos_t[ui];
                const int32_t ph = in.pos_h.empty() ? pt : in.pos_h[ui];
                const int32_t pw = in.pos_w.empty() ? pt : in.pos_w[ui];
                h_pt[dst] = pt;
                h_ph[dst] = ph;
                h_pw[dst] = pw;
                h_qp[dst] = sm.start_pos + i;
                h_qp_rel[dst] = (sm.start_pos + i) - sm.swa_kv_start;
                h_q2s[dst] = b;
            }

            // 先读取历史未满分组的首 token 3D 位置，再写入本步新 token 位置，避免跨 16 槽回绕覆盖。
            for (int g = 0; g < sm.newly_completed_groups; ++g) {
                const int first_pos =
                    sm.group_start_pos + g * static_cast<int>(Hy41Config::kIndexerCompressRatio);
                const int g_dst = sm.group_pos_offset + g;
                if (first_pos < sm.start_pos) {
                    const size_t ring_idx =
                        static_cast<size_t>(first_pos) & (kHy41RecentTokenKeyRing - 1u);
                    gp_t[g_dst] = pos_hist.pos_t[ring_idx];
                    gp_h[g_dst] = pos_hist.pos_h[ring_idx];
                    gp_w[g_dst] = pos_hist.pos_w[ring_idx];
                } else {
                    const size_t src = static_cast<size_t>(sm.offset + (first_pos - sm.start_pos));
                    gp_t[g_dst] = h_pt[src];
                    gp_h[g_dst] = h_ph[src];
                    gp_w[g_dst] = h_pw[src];
                }
            }

            for (int i = 0; i < sm.num_tokens; ++i) {
                const size_t src = static_cast<size_t>(sm.offset + i);
                const size_t ring_idx =
                    static_cast<size_t>(sm.start_pos + i) & (kHy41RecentTokenKeyRing - 1u);
                pos_hist.pos_t[ring_idx] = h_pt[src];
                pos_hist.pos_h[ring_idx] = h_ph[src];
                pos_hist.pos_w[ring_idx] = h_pw[src];
            }
        }

        // 2. 在 Layer 0 启动前向后台提交全部 B 条序列的 4 层 Engram 预取（按 seq_id 严格隔离 N-gram）。
        const bool use_engram = weights.has_engram() && (engram_pipeline != nullptr);
        if (use_engram) {
            engram_tokens_host.assign(h_tok, h_tok + M);
            engram_seq_ids_host.assign(h_q2s, h_q2s + M);
            engram_doc_offsets_host.assign(h_qp, h_qp + M);
            engram_prev1_host.resize(static_cast<size_t>(B));
            engram_prev2_host.resize(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                engram_prev1_host[static_cast<size_t>(b)] = items[static_cast<size_t>(b)].prev_token_1;
                engram_prev2_host[static_cast<size_t>(b)] = items[static_cast<size_t>(b)].prev_token_2;
            }
            engram_pipeline->submit_layers(
                weights.engram_tables(),
                weights.engram_lookup_table(),
                engram_tokens_host,
                engram_seq_ids_host,
                engram_doc_offsets_host,
                engram_prev1_host,
                engram_prev2_host);
        }

        // 3. 异步 H2D 拷贝整批元数据与分页页表。
        const size_t m_i32_bytes = static_cast<size_t>(M) * sizeof(int32_t);
        const size_t b_i32_bytes = static_cast<size_t>(B) * sizeof(int32_t);
        Q4_CHECK(cudaMemcpyAsync(dev_token_ids.data(), h_tok, m_i32_bytes,
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(dev_pos_t.data(), h_pt, m_i32_bytes,
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(dev_pos_h.data(), h_ph, m_i32_bytes,
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(dev_pos_w.data(), h_pw, m_i32_bytes,
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(dev_query_positions.data(), h_qp, m_i32_bytes,
                                 cudaMemcpyHostToDevice, stream));
        if (any_swa_rel) {
            Q4_CHECK(cudaMemcpyAsync(dev_query_positions_rel.data(), h_qp_rel, m_i32_bytes,
                                     cudaMemcpyHostToDevice, stream));
        }
        Q4_CHECK(cudaMemcpyAsync(dev_prefill_q2s.data(), h_q2s, m_i32_bytes,
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(dev_prefill_swa_slots.data(), h_swa_slots, b_i32_bytes,
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(dev_prefill_num_groups.data(), h_num_groups, b_i32_bytes,
                                 cudaMemcpyHostToDevice, stream));
        if (B == 1) {
            Q4_CHECK(cudaMemcpyAsync(dev_batch_page_tables.data(),
                                     host_batch_page_tables.data(),
                                     max_pages * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
        } else {
            Q4_CHECK(cudaMemcpy2DAsync(
                dev_batch_page_tables.data(), kHy41MaxPagesPerSeq * sizeof(int32_t),
                host_batch_page_tables.data(), kHy41MaxPagesPerSeq * sizeof(int32_t),
                max_pages * sizeof(int32_t), static_cast<size_t>(B),
                cudaMemcpyHostToDevice, stream));
        }
        if (total_new_groups > 0) {
            const size_t gp_bytes = static_cast<size_t>(total_new_groups) * sizeof(int32_t);
            Q4_CHECK(cudaMemcpyAsync(dev_group_pos_t.data(), gp_t, gp_bytes,
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(dev_group_pos_h.data(), gp_h, gp_bytes,
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(dev_group_pos_w.data(), gp_w, gp_bytes,
                                     cudaMemcpyHostToDevice, stream));
        }

        // 4. 整批词表查表展开 4 路隐藏流。
        auto step_scope = arena->scope();
        __nv_bfloat16* x_streams =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * Hy41Config::kHcFlatDim);
        __nv_bfloat16* h_norm =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * Hy41Config::kHiddenSize);
        __nv_bfloat16* h_out =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * Hy41Config::kHiddenSize);
        float* post_weights =
            arena->alloc<float>(static_cast<size_t>(M) * Hy41Config::kHcMult);

        {
            OptionalStageScope emb_prof(stage_profiler, prof_on, Hy41StageProfileId::Embed, stream);
            launch_hy41_embedding_expand4(
                dev_token_ids.data(), weights.embed_tokens(), x_streams, M,
                static_cast<int>(Hy41Config::kVocabSize),
                static_cast<int>(Hy41Config::kHiddenSize),
                static_cast<int>(Hy41Config::kHcMult),
                stream);
        }

        // 5. 42 层批量前向：所有权重投影、Engram、KV 写入与 MoE 整批执行；
        //    IndexPool 分组压缩/检索与 MLA 核心注意力按序列独立切片执行以保持零浪费与精确等价。
        const bool fuse_ihc = fused_ihc_enabled;
        bool attn_pre_ready = false;
        for (size_t layer_idx = 0; layer_idx < Hy41Config::kNumLayers; ++layer_idx) {
            const Hy41LayerWeights& lw = weights.layer(layer_idx);

            // 5a. 4 层 16 位原生 BF16 Engram 融合（层 1, 11, 21, 31）。
            if (use_engram && lw.engram_slot >= 0) {
                const size_t eslot = static_cast<size_t>(lw.engram_slot);
                Hy41EngramSlotView ev{};
                if (prof_on) {
                    const auto tw0 = std::chrono::steady_clock::now();
                    ev = engram_pipeline->wait_and_h2d_async(
                        eslot, stream, engram_copy_stream.get());
                    const double wait_us = std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - tw0).count();
                    record_cpu_wait_us(Hy41StageProfileId::EngramCpuWait, wait_us);
                } else {
                    ev = engram_pipeline->wait_and_h2d_async(
                        eslot, stream, engram_copy_stream.get());
                }
                auto eng_scope = arena->scope();
                const size_t eng_ws_bytes = hy41_engram_workspace_bytes(static_cast<size_t>(M));
                void* eng_ws = arena->alloc_bytes(eng_ws_bytes);
                OptionalStageScope eng_prof(
                    stage_profiler, prof_on, Hy41StageProfileId::Engram, stream);
                launch_hy41_engram_forward(
                    blas.get(), weights.engram_layer(eslot),
                    ev.device_bf16, ev.device_mask,
                    x_streams, static_cast<size_t>(M),
                    eng_ws, eng_ws_bytes, stream);
            }

            // 5b. 注意力分支。
            {
                auto attn_scope = arena->scope();
                const Hy41AttentionWeights& aw = lw.attn;
                const int num_heads = static_cast<int>(aw.num_heads);
                const int q_dim = num_heads * static_cast<int>(Hy41Config::kQkHeadDim);
                const float theta = aw.is_swa ? Hy41Config::kRopeThetaSwa : Hy41Config::kRopeThetaSparse;

                if (!attn_pre_ready) {
                    OptionalStageScope ihc_pre(
                        stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
                    launch_ihc_pre_collapse_rmsnorm(
                        x_streams, lw.hc_attn.hc_fn, lw.hc_attn.hc_base, lw.hc_attn.hc_scale,
                        lw.input_layernorm, h_norm, post_weights, M,
                        static_cast<int>(Hy41Config::kHiddenSize),
                        static_cast<int>(Hy41Config::kHcMult),
                        Hy41Config::kRmsNormEps, Hy41Config::kHcEps, Hy41Config::kHcMagnitude, stream);
                }

                const size_t mla_pre_prof =
                    prof_on ? stage_profiler.begin(Hy41StageProfileId::MlaAttn, stream)
                            : Hy41StageProfiler::kInvalidRecord;

                __nv_bfloat16* q_resid =
                    arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * Hy41Config::kQLoraRank);
                __nv_bfloat16* q_full =
                    arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * static_cast<size_t>(q_dim));
                __nv_bfloat16* gate =
                    arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * static_cast<size_t>(q_dim));
                __nv_bfloat16* attn_out =
                    arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * static_cast<size_t>(q_dim));

                const size_t proj_ws_bytes =
                    (M > kHy41Fp8DirectMaxM)
                        ? std::min<size_t>(
                              size_t{64} << 20,
                              std::max<size_t>(
                                  size_t{32} << 20,
                                  hy41_fp8_linear_workspace_bytes(
                                      q_dim, static_cast<int>(Hy41Config::kHiddenSize), 4096) +
                                      (size_t{32} << 20)))
                        : ((M >= kLtSmallMinM) ? kLtMaxWorkspaceBytes : (size_t{256} << 10));
                void* proj_ws = arena->alloc_bytes(proj_ws_bytes);

                const bool packed_qkv_tk =
                    !aw.is_swa && aw.has_indexer && aw.has_packed_qkv_token_key_in();
                const bool packed_qkv = packed_qkv_tk || aw.has_packed_qkv_in();
                const int packed_qkv_stride = packed_qkv_tk
                    ? static_cast<int>(Hy41Config::kQLoraRank + Hy41Config::kKvCompressedDim +
                                       Hy41Config::kIndexerHeadDim)
                    : (packed_qkv
                           ? static_cast<int>(Hy41Config::kQLoraRank + Hy41Config::kKvCompressedDim)
                           : static_cast<int>(Hy41Config::kKvCompressedDim));

                __nv_bfloat16* qkv_packed = nullptr;
                __nv_bfloat16* kv_a_ptr = nullptr;
                if (packed_qkv) {
                    qkv_packed = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(M) * static_cast<size_t>(packed_qkv_stride));
                    gemm_bf16(blas.get(), h_norm, aw.q_a_proj, qkv_packed, M,
                              packed_qkv_stride, static_cast<int>(Hy41Config::kHiddenSize),
                              proj_ws, proj_ws_bytes, stream);
                    launch_hy41_rmsnorm(qkv_packed, aw.q_a_layernorm, q_resid, M,
                                        static_cast<int>(Hy41Config::kQLoraRank),
                                        Hy41Config::kRmsNormEps, stream,
                                        /*x_row_stride=*/packed_qkv_stride, /*y_row_stride=*/0);
                    kv_a_ptr = qkv_packed + Hy41Config::kQLoraRank;
                } else {
                    kv_a_ptr = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(M) * Hy41Config::kKvCompressedDim);
                    gemm_bf16(blas.get(), h_norm, aw.q_a_proj, q_resid, M,
                              static_cast<int>(Hy41Config::kQLoraRank),
                              static_cast<int>(Hy41Config::kHiddenSize),
                              proj_ws, proj_ws_bytes, stream);
                    launch_hy41_rmsnorm(q_resid, aw.q_a_layernorm, q_resid, M,
                                        static_cast<int>(Hy41Config::kQLoraRank),
                                        Hy41Config::kRmsNormEps, stream);
                    gemm_bf16(blas.get(), h_norm, aw.kv_a_proj_with_mqa, kv_a_ptr, M,
                              static_cast<int>(Hy41Config::kKvCompressedDim),
                              static_cast<int>(Hy41Config::kHiddenSize),
                              proj_ws, proj_ws_bytes, stream);
                }

                if (aw.is_fp8) {
                    launch_hy41_fp8_linear(blas.get(), q_resid, aw.q_b_proj_fp8.weight,
                                           aw.q_b_proj_fp8.scale, q_full, M, q_dim,
                                           static_cast<int>(Hy41Config::kQLoraRank),
                                           proj_ws, proj_ws_bytes, stream);
                    launch_hy41_fp8_linear(blas.get(), h_norm, aw.linear_gate_fp8.weight,
                                           aw.linear_gate_fp8.scale, gate, M, q_dim,
                                           static_cast<int>(Hy41Config::kHiddenSize),
                                           proj_ws, proj_ws_bytes, stream);
                } else {
                    gemm_bf16(blas.get(), q_resid, aw.q_b_proj_bf16, q_full, M, q_dim,
                              static_cast<int>(Hy41Config::kQLoraRank),
                              proj_ws, proj_ws_bytes, stream);
                    gemm_bf16(blas.get(), h_norm, aw.linear_gate_bf16, gate, M, q_dim,
                              static_cast<int>(Hy41Config::kHiddenSize),
                              proj_ws, proj_ws_bytes, stream);
                }

                launch_hy41_mrope(q_full, q_full, dev_pos_t.data(), dev_pos_h.data(), dev_pos_w.data(),
                                  M, num_heads, static_cast<int>(Hy41Config::kQkHeadDim),
                                  static_cast<int>(Hy41Config::kQkNopeHeadDim),
                                  static_cast<int>(Hy41Config::kQkRopeHeadDim),
                                  theta, stream);

                // 单次批量 KV 写入：SWA 层按各序列 swa_slot 写入 2048 环形页池，稀疏层按各序列分页页表写入。
                Hy41BatchedKvCacheDeviceMutView batched_kv_mut{};
                int sparse_idx = -1;
                int swa_layer_idx = -1;
                if (aw.is_swa) {
                    swa_layer_idx = Hy41Config::swa_slot_for_layer(layer_idx);
                    batched_kv_mut = make_batched_swa_kv_mut_view(
                        swa_layer_idx, dev_prefill_swa_slots.data(),
                        dev_prefill_q2s.data(), dev_query_positions.data());
                } else {
                    sparse_idx = Hy41Config::sparse_slot_for_layer(layer_idx);
                    batched_kv_mut = make_batched_sparse_kv_mut_view(
                        sparse_idx, dev_batch_page_tables.data(),
                        dev_prefill_q2s.data(), dev_query_positions.data());
                }
                launch_hy41_mla_kv_write_batched(
                    kv_a_ptr, aw.kv_a_layernorm, dev_pos_t.data(), dev_pos_h.data(), dev_pos_w.data(),
                    nullptr, &batched_kv_mut, M, Hy41Config::kRmsNormEps, theta, stream,
                    /*kv_a_row_stride=*/packed_qkv_stride);

                const bool run_indexer = !aw.is_swa && aw.has_indexer;
                if (run_indexer && prof_on) {
                    stage_profiler.end(mla_pre_prof, stream);
                }

                int32_t* sparse_indices_dev = nullptr;
                if (run_indexer) {
                    sparse_indices_dev = arena->alloc<int32_t>(
                        static_cast<size_t>(M) * Hy41Config::kIndexerCandidateTopK);
                    auto idx_scope = arena->scope();

                    __nv_bfloat16* q_idx = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(M) * Hy41Config::kIndexerNumHeads *
                        Hy41Config::kIndexerHeadDim);
                    __nv_bfloat16* new_tok_keys = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(M) * Hy41Config::kIndexerHeadDim);
                    float* head_weights = arena->alloc<float>(
                        static_cast<size_t>(M) * Hy41Config::kIndexerNumHeads);

                    {
                        OptionalStageScope ip_prep(
                            stage_profiler, prof_on, Hy41StageProfileId::IndexPool, stream);
                        gemm_bf16(blas.get(), q_resid, aw.indexer.query_projection, q_idx, M,
                                  static_cast<int>(Hy41Config::kIndexerNumHeads *
                                                   Hy41Config::kIndexerHeadDim),
                                  static_cast<int>(Hy41Config::kQLoraRank),
                                  proj_ws, proj_ws_bytes, stream);
                        launch_hy41_mrope(
                            q_idx, q_idx, dev_pos_t.data(), dev_pos_h.data(), dev_pos_w.data(),
                            M, static_cast<int>(Hy41Config::kIndexerNumHeads),
                            static_cast<int>(Hy41Config::kIndexerHeadDim),
                            static_cast<int>(Hy41Config::kIndexerHeadDim - Hy41Config::kQkRopeHeadDim),
                            static_cast<int>(Hy41Config::kQkRopeHeadDim),
                            Hy41Config::kRopeThetaSparse, stream);

                        if (packed_qkv_tk) {
                            launch_hy41_rmsnorm(
                                qkv_packed + Hy41Config::kQLoraRank + Hy41Config::kKvCompressedDim,
                                aw.indexer.token_key_norm, new_tok_keys, M,
                                static_cast<int>(Hy41Config::kIndexerHeadDim),
                                Hy41Config::kRmsNormEps, stream,
                                /*x_row_stride=*/packed_qkv_stride, /*y_row_stride=*/0);
                        } else {
                            gemm_bf16(blas.get(), h_norm, aw.indexer.token_key_projection, new_tok_keys, M,
                                      static_cast<int>(Hy41Config::kIndexerHeadDim),
                                      static_cast<int>(Hy41Config::kHiddenSize),
                                      proj_ws, proj_ws_bytes, stream);
                            launch_hy41_rmsnorm(new_tok_keys, aw.indexer.token_key_norm, new_tok_keys, M,
                                                static_cast<int>(Hy41Config::kIndexerHeadDim),
                                                Hy41Config::kRmsNormEps, stream);
                        }

                        launch_hy41_indexpool_head_weights(
                            h_norm, aw.indexer.head_weight_projection, head_weights, M,
                            static_cast<int>(Hy41Config::kHiddenSize),
                            static_cast<int>(Hy41Config::kIndexerNumHeads),
                            static_cast<int>(Hy41Config::kIndexerHeadDim), stream);

                        for (int b = 0; b < B; ++b) {
                            const SeqMeta& sm = meta[static_cast<size_t>(b)];
                            const __nv_bfloat16* seq_new_keys =
                                new_tok_keys + static_cast<size_t>(sm.offset) * Hy41Config::kIndexerHeadDim;
                            __nv_bfloat16* recent_ring = slot_recent_ring(sm.swa_slot, sparse_idx);
                            const int32_t* dev_pt_b =
                                dev_batch_page_tables.data() + static_cast<size_t>(b) * kHy41MaxPagesPerSeq;

                            if (sm.newly_completed_groups > 0) {
                                auto cmp_scope = arena->scope();
                                __nv_bfloat16* assembled = arena->alloc<__nv_bfloat16>(
                                    static_cast<size_t>(sm.total_after_tail) * Hy41Config::kIndexerHeadDim);
                                __nv_bfloat16* new_groups = arena->alloc<__nv_bfloat16>(
                                    static_cast<size_t>(sm.newly_completed_groups) *
                                    Hy41Config::kIndexerHeadDim);

                                hy41_indexpool_assemble_keys_kernel<<<
                                    static_cast<unsigned int>(sm.total_after_tail),
                                    static_cast<unsigned int>(Hy41Config::kIndexerHeadDim), 0, stream>>>(
                                    recent_ring, seq_new_keys, assembled,
                                    sm.group_start_pos, sm.tail_len, sm.total_after_tail);
                                Q4_CHECK_CUDA_LAUNCH();

                                launch_hy41_indexpool_compress_groups(
                                    assembled,
                                    dev_group_pos_t.data() + sm.group_pos_offset,
                                    dev_group_pos_h.data() + sm.group_pos_offset,
                                    dev_group_pos_w.data() + sm.group_pos_offset,
                                    aw.indexer.key_value_projection,
                                    aw.indexer.key_gate_projection,
                                    aw.indexer.intra_group_ape,
                                    aw.indexer.key_norm,
                                    new_groups, sm.newly_completed_groups,
                                    Hy41Config::kRmsNormEps, Hy41Config::kRopeThetaSparse, stream);

                                hy41_indexpool_scatter_groups_kernel<<<
                                    static_cast<unsigned int>(sm.newly_completed_groups),
                                    static_cast<unsigned int>(Hy41Config::kIndexerHeadDim), 0, stream>>>(
                                    new_groups, indexpool_layer_pool(sparse_idx), dev_pt_b,
                                    sm.start_group, sm.newly_completed_groups);
                                Q4_CHECK_CUDA_LAUNCH();
                            }

                            hy41_indexpool_update_recent_kernel<<<
                                static_cast<unsigned int>(sm.num_tokens),
                                static_cast<unsigned int>(Hy41Config::kIndexerHeadDim), 0, stream>>>(
                                seq_new_keys, recent_ring, sm.start_pos, sm.num_tokens);
                            Q4_CHECK_CUDA_LAUNCH();
                        }
                    }

                    // 每条序列独立按自身 total_complete_groups 检索，避免长短混批时短序列对最大长度多余打分。
                    for (int b = 0; b < B; ++b) {
                        auto sel_scope = arena->scope();
                        const SeqMeta& sm = meta[static_cast<size_t>(b)];
                        const int32_t* dev_pt_b =
                            dev_batch_page_tables.data() + static_cast<size_t>(b) * kHy41MaxPagesPerSeq;

                        Hy41PagedIndexPoolDeviceView k_pool{};
                        k_pool.paged_group_keys = indexpool_layer_pool(sparse_idx);
                        k_pool.page_tables = dev_pt_b;
                        k_pool.max_pages_per_seq = static_cast<int>(kHy41MaxPagesPerSeq);
                        k_pool.groups_per_page = static_cast<int>(kHy41GroupsPerPage);
                        k_pool.dev_num_groups = dev_prefill_num_groups.data() + b;
                        k_pool.query_to_seq = dev_zero_seq_ids.data();
                        k_pool.num_seqs = 1;
                        k_pool.max_groups_bound = sm.total_complete_groups;

                        const size_t base_cap =
                            (sm.num_tokens > 1)
                                ? hy41_select_adaptive_indexpool_score_cap_bytes(
                                      static_cast<size_t>(sm.total_complete_groups),
                                      explicit_prefill_score_cap_bytes)
                                : kHy41DefaultIndexPoolScoreCapBytes;
                        const size_t avail_cap =
                            (arena->remaining() > (size_t{4} << 20))
                                ? (arena->remaining() - (size_t{4} << 20))
                                : kHy41DefaultIndexPoolScoreCapBytes;
                        const size_t score_cap_bytes =
                            std::min(base_cap, std::max<size_t>(kHy41DefaultIndexPoolScoreCapBytes, avail_cap));

                        void* scores_ws = nullptr;
                        size_t scores_ws_bytes = 0u;
                        if (sm.total_complete_groups > 511) {
                            const Hy41IndexPoolWorkspacePlan ws_plan =
                                hy41_plan_indexpool_scores_workspace(
                                    static_cast<size_t>(sm.num_tokens),
                                    static_cast<size_t>(sm.total_complete_groups),
                                    score_cap_bytes);
                            scores_ws_bytes = ws_plan.workspace_bytes;
                            scores_ws = arena->alloc_bytes(scores_ws_bytes);
                        }

                        IndexPoolStageHookCtx hook_ctx{};
                        Hy41IndexPoolTimingHooks hooks{};
                        if (prof_on) {
                            hooks = make_indexpool_timing_hooks(hook_ctx);
                        }
                        size_t layer_rounds = 0u;
                        launch_hy41_indexpool_batched(
                            q_idx + static_cast<size_t>(sm.offset) *
                                        Hy41Config::kIndexerNumHeads * Hy41Config::kIndexerHeadDim,
                            k_pool,
                            head_weights + static_cast<size_t>(sm.offset) * Hy41Config::kIndexerNumHeads,
                            dev_query_positions.data() + sm.offset,
                            sparse_indices_dev +
                                static_cast<size_t>(sm.offset) * Hy41Config::kIndexerCandidateTopK,
                            scores_ws, scores_ws_bytes,
                            sm.num_tokens, static_cast<int>(Hy41Config::kIndexerCompressRatio),
                            static_cast<int>(Hy41Config::kIndexerCandidateTopK), stream,
                            prof_on ? &hooks : nullptr, &layer_rounds);
                        step_indexpool_rounds += layer_rounds;
                    }

                    // 为 DFly2.1 保存 5 个目标稀疏层 {25,29,33,37,41} 每条序列最后一行稀疏索引。
                    const int df_idx = hy41_dfly_target_idx(layer_idx);
                    if (df_idx >= 0) {
                        OptionalStageScope ip_save(
                            stage_profiler, prof_on, Hy41StageProfileId::IndexPool, stream);
                        for (int b = 0; b < B; ++b) {
                            const SeqMeta& sm = meta[static_cast<size_t>(b)];
                            const size_t last_row = static_cast<size_t>(sm.offset + sm.num_tokens - 1);
                            Q4_CHECK(cudaMemcpyAsync(
                                slot_dfly_indices_row(sm.swa_slot, static_cast<size_t>(df_idx), 0u),
                                sparse_indices_dev + last_row * Hy41Config::kIndexerCandidateTopK,
                                Hy41Config::kIndexerCandidateTopK * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                }

                const size_t mla_post_prof =
                    (run_indexer && prof_on)
                        ? stage_profiler.begin(Hy41StageProfileId::MlaAttn, stream)
                        : mla_pre_prof;

                // 按序列执行 MLA 核心注意力，与单序列前向保持完全一致的展开/吸收分流规则。
                const int swa_window = aw.is_swa ? static_cast<int>(Hy41Config::kSwaWindowSize) : 0;
                for (int b = 0; b < B; ++b) {
                    auto seq_attn_scope = arena->scope();
                    const SeqMeta& sm = meta[static_cast<size_t>(b)];
                    const int T_b = sm.num_tokens;
                    const Hy41KvCacheDeviceView kv_view =
                        aw.is_swa
                            ? make_swa_kv_view(swa_layer_idx, sm.swa_slot, sm.kv_len)
                            : make_sparse_kv_view(
                                  sparse_idx,
                                  dev_batch_page_tables.data() +
                                      static_cast<size_t>(b) * kHy41MaxPagesPerSeq,
                                  sm.kv_len);

                    const __nv_bfloat16* q_seq =
                        q_full + static_cast<size_t>(sm.offset) * static_cast<size_t>(q_dim);
                    const __nv_bfloat16* gate_seq =
                        gate + static_cast<size_t>(sm.offset) * static_cast<size_t>(q_dim);
                    __nv_bfloat16* out_seq =
                        attn_out + static_cast<size_t>(sm.offset) * static_cast<size_t>(q_dim);
                    const int32_t* sp_seq =
                        sparse_indices_dev
                            ? (sparse_indices_dev +
                               static_cast<size_t>(sm.offset) * Hy41Config::kIndexerCandidateTopK)
                            : nullptr;
                    const int32_t* qpos_seq = dev_query_positions.data() + sm.offset;
                    const int32_t* qpos_rel_seq = dev_query_positions_rel.data() + sm.offset;

                    const int exp_count_cand = aw.is_swa ? sm.swa_kv_count : sm.kv_len;
                    const size_t gather_bytes_cand =
                        hy41_mla_expand_gather_bytes(exp_count_cand) + (size_t{16} << 20);
                    const size_t need_exp_bytes =
                        align256(static_cast<size_t>(exp_count_cand) * static_cast<size_t>(num_heads) *
                                 static_cast<size_t>(kMlaKvBProjHeadStride) * sizeof(__nv_bfloat16)) +
                        align256(static_cast<size_t>(exp_count_cand) * Hy41Config::kQkRopeHeadDim *
                                 sizeof(__nv_bfloat16)) +
                        align256(gather_bytes_cand) + size_t{4096};
                    const bool exp_fits_arena = need_exp_bytes <= arena->remaining();
                    const bool swa_expanded_ok =
                        aw.is_swa && (T_b >= 16) &&
                        (sm.swa_kv_count <= static_cast<int>(kHy41SwaRingCapacity)) && exp_fits_arena;
                    const bool sparse_expanded_ok =
                        !aw.is_swa && (T_b >= 16) && (sm.kv_len <= 8192) && exp_fits_arena;

                    if (swa_expanded_ok || sparse_expanded_ok) {
                        const int exp_start = aw.is_swa ? sm.swa_kv_start : 0;
                        const int exp_count = exp_count_cand;
                        const int32_t* exp_qpos =
                            (aw.is_swa && exp_start > 0) ? qpos_rel_seq : qpos_seq;
                        const bool pass_sparse_idx =
                            !aw.is_swa &&
                            (sm.kv_len > static_cast<int>(Hy41Config::kIndexerCandidateTopK)) &&
                            (sp_seq != nullptr);

                        __nv_bfloat16* kv_expanded = arena->alloc<__nv_bfloat16>(
                            static_cast<size_t>(exp_count) * static_cast<size_t>(num_heads) *
                            static_cast<size_t>(kMlaKvBProjHeadStride));
                        __nv_bfloat16* k_rope_out = arena->alloc<__nv_bfloat16>(
                            static_cast<size_t>(exp_count) * Hy41Config::kQkRopeHeadDim);
                        void* gather_ws = arena->alloc_bytes(gather_bytes_cand);

                        launch_hy41_mla_expand_kv_range(
                            blas.get(), kv_view, aw.kv_b_proj, kv_expanded, k_rope_out,
                            gather_ws, gather_bytes_cand, exp_start, exp_count, num_heads, stream);
                        launch_hy41_mla_expanded_prefill(
                            q_seq, kv_expanded, k_rope_out, gate_seq,
                            aw.learnable_sink_param, nullptr,
                            exp_qpos, swa_window,
                            pass_sparse_idx ? sp_seq : nullptr,
                            pass_sparse_idx ? static_cast<int>(Hy41Config::kIndexerCandidateTopK) : 0,
                            out_seq, T_b, exp_count, num_heads, kMlaSoftmaxScale, stream);
                    } else {
                        const bool use_chunked_sparse_prefill = (!aw.is_swa && T_b >= 16);
                        // Chunked sparse prefill writes BF16 o_latent directly (no FP32 buffer or
                        // separate FP32->BF16 conversion workspace).
                        const size_t per_q_bytes =
                            static_cast<size_t>(num_heads) * Hy41Config::kKvLoraRank *
                            (use_chunked_sparse_prefill
                                 ? (2u * sizeof(__nv_bfloat16))
                                 : (sizeof(__nv_bfloat16) + sizeof(float) + sizeof(__nv_bfloat16)));
                        const size_t avail = arena->remaining();
                        const int max_q_fit =
                            (avail > (size_t{1} << 20))
                                ? std::max(1, static_cast<int>((avail - (size_t{1} << 20)) / per_q_bytes))
                                : 1;
                        const int chunk_q = use_chunked_sparse_prefill
                                                ? std::min(T_b, max_q_fit)
                                                : std::min(T_b, std::min(256, max_q_fit));
                        __nv_bfloat16* q_abs = arena->alloc<__nv_bfloat16>(
                            static_cast<size_t>(chunk_q) * static_cast<size_t>(num_heads) *
                            Hy41Config::kKvLoraRank);
                        __nv_bfloat16* o_lat_bf16 = nullptr;
                        float* o_lat = nullptr;
                        size_t unabs_bf16_bytes = 0u;
                        void* unabs_ws = nullptr;
                        if (use_chunked_sparse_prefill) {
                            o_lat_bf16 = arena->alloc<__nv_bfloat16>(
                                static_cast<size_t>(chunk_q) * static_cast<size_t>(num_heads) *
                                Hy41Config::kKvLoraRank);
                        } else {
                            o_lat = arena->alloc<float>(
                                static_cast<size_t>(chunk_q) * static_cast<size_t>(num_heads) *
                                Hy41Config::kKvLoraRank);
                            unabs_bf16_bytes =
                                (chunk_q >= 4)
                                    ? align256(static_cast<size_t>(chunk_q) *
                                               static_cast<size_t>(num_heads) *
                                               Hy41Config::kKvLoraRank * sizeof(__nv_bfloat16))
                                    : size_t{0};
                            unabs_ws = (unabs_bf16_bytes > 0u)
                                           ? arena->alloc_bytes(unabs_bf16_bytes)
                                           : nullptr;
                        }

                        for (int q_off = 0; q_off < T_b; q_off += chunk_q) {
                            const int cur_q = std::min(chunk_q, T_b - q_off);
                            const __nv_bfloat16* q_cur =
                                q_seq + static_cast<size_t>(q_off) * static_cast<size_t>(q_dim);
                            const __nv_bfloat16* g_cur =
                                gate_seq + static_cast<size_t>(q_off) * static_cast<size_t>(q_dim);
                            __nv_bfloat16* o_cur =
                                out_seq + static_cast<size_t>(q_off) * static_cast<size_t>(q_dim);
                            const int32_t* sp_cur =
                                sp_seq
                                    ? (sp_seq +
                                       static_cast<size_t>(q_off) * Hy41Config::kIndexerCandidateTopK)
                                    : nullptr;

                            launch_hy41_mla_absorb_q_gemm(
                                blas.get(), q_cur, aw.kv_b_proj, q_abs, cur_q, num_heads, stream);
                            if (use_chunked_sparse_prefill) {
                                launch_hy41_mla_chunked_sparse_prefill_bf16(
                                    q_abs, q_cur,
                                    static_cast<int>(Hy41Config::kQkHeadDim),
                                    static_cast<int>(Hy41Config::kQkNopeHeadDim),
                                    kv_view, qpos_seq + q_off,
                                    swa_window, sp_cur,
                                    sp_cur ? static_cast<int>(Hy41Config::kIndexerCandidateTopK) : 0,
                                    /*broadcast_sparse_indices=*/false,
                                    aw.learnable_sink_param, nullptr,
                                    o_lat_bf16, cur_q, num_heads, kMlaSoftmaxScale, stream);
                                launch_hy41_mla_unabsorb_v_gated_bf16_gemm(
                                    blas.get(), o_lat_bf16, aw.kv_b_proj, g_cur, o_cur,
                                    cur_q, num_heads, stream);
                            } else {
                                launch_hy41_mla_absorbed_decode(
                                    q_abs, q_cur,
                                    static_cast<int>(Hy41Config::kQkHeadDim),
                                    static_cast<int>(Hy41Config::kQkNopeHeadDim),
                                    kv_view, qpos_seq + q_off,
                                    swa_window, sp_cur,
                                    sp_cur ? static_cast<int>(Hy41Config::kIndexerCandidateTopK) : 0,
                                    /*broadcast_sparse_indices=*/false,
                                    nullptr, 0,
                                    aw.learnable_sink_param, nullptr,
                                    o_lat, cur_q, num_heads, kMlaSoftmaxScale, stream);
                                launch_hy41_mla_unabsorb_v_gated_gemm(
                                    blas.get(), o_lat, aw.kv_b_proj, g_cur, o_cur,
                                    unabs_ws, unabs_bf16_bytes, cur_q, num_heads, stream);
                            }
                        }
                    }
                }

                // 整批 o_proj -> 融合 post_proj_norm + iHC 后置残差写回。
                if (aw.is_fp8) {
                    launch_hy41_fp8_linear(blas.get(), attn_out, aw.o_proj_fp8.weight,
                                           aw.o_proj_fp8.scale, h_out, M,
                                           static_cast<int>(Hy41Config::kHiddenSize), q_dim,
                                           proj_ws, proj_ws_bytes, stream);
                } else {
                    gemm_bf16(blas.get(), attn_out, aw.o_proj_bf16, h_out, M,
                              static_cast<int>(Hy41Config::kHiddenSize), q_dim,
                              proj_ws, proj_ws_bytes, stream);
                }
                if (prof_on) {
                    stage_profiler.end(mla_post_prof, stream);
                }
                {
                    OptionalStageScope ihc_post(
                        stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
                    if (fuse_ihc) {
                        launch_ihc_post_norm_add_and_next_pre_collapse_rmsnorm(
                            x_streams, h_out, nullptr, aw.post_proj_norm, post_weights, x_streams,
                            lw.hc_mlp.hc_fn, lw.hc_mlp.hc_base, lw.hc_mlp.hc_scale,
                            lw.post_attention_layernorm, h_norm, post_weights, M,
                            static_cast<int>(Hy41Config::kHiddenSize),
                            static_cast<int>(Hy41Config::kHcMult),
                            Hy41Config::kRmsNormEps, Hy41Config::kHcEps, Hy41Config::kHcMagnitude,
                            stream);
                    } else {
                        launch_ihc_post_norm_add(
                            x_streams, h_out, nullptr, aw.post_proj_norm, post_weights, x_streams, M,
                            static_cast<int>(Hy41Config::kHiddenSize),
                            static_cast<int>(Hy41Config::kHcMult),
                            Hy41Config::kRmsNormEps, stream);
                    }
                }
            }

            // 5c. 整批 MLP / LatentMoE 分支（非 Engram 层边界直接融合下一层注意力前置合流归一化）。
            const bool fuse_to_next_attn =
                fuse_ihc &&
                (layer_idx + 1u < Hy41Config::kNumLayers) &&
                (Hy41Config::engram_slot_for_layer(layer_idx + 1u) < 0);
            IhcNextBranchSpec next_attn{};
            if (fuse_to_next_attn) {
                const Hy41LayerWeights& next_lw = weights.layer(layer_idx + 1u);
                next_attn = IhcNextBranchSpec{
                    next_lw.hc_attn.hc_fn,
                    next_lw.hc_attn.hc_base,
                    next_lw.hc_attn.hc_scale,
                    next_lw.input_layernorm,
                };
            }
            emit_mlp_or_moe_branch(
                lw, x_streams, h_norm, h_out, post_weights, M, stream, prof_on,
                /*pre_already_computed=*/fuse_ihc,
                fuse_to_next_attn ? &next_attn : nullptr,
                /*allow_aux_overlap=*/true);
            attn_pre_ready = fuse_to_next_attn;
        }

        // 6. 最终归一化 + 为每条序列保存锚点隐藏状态供后续 DFly2.1 使用。
        {
            OptionalStageScope ihc_head(stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
            const Hy41HcHeadWeights& hch = weights.hc_head();
            launch_ihc_head_collapse_rmsnorm(
                x_streams, hch.hc_head_fn, hch.hc_head_base, hch.hc_head_scale,
                weights.final_norm(), h_norm, M,
                static_cast<int>(Hy41Config::kHiddenSize),
                static_cast<int>(Hy41Config::kHcMult),
                Hy41Config::kRmsNormEps, Hy41Config::kHcEps, stream);

            for (int b = 0; b < B; ++b) {
                const SeqMeta& sm = meta[static_cast<size_t>(b)];
                const size_t last_row = static_cast<size_t>(sm.offset + sm.num_tokens - 1);
                Q4_CHECK(cudaMemcpyAsync(
                    slot_hidden_row(sm.swa_slot, 0u),
                    h_norm + last_row * Hy41Config::kHiddenSize,
                    Hy41Config::kHiddenSize * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }

        // 7. 仅对需要产出首词的序列打包执行批量主 BF16 lm_head 与无损采样。
        out_next_tokens.assign(static_cast<size_t>(B), std::nullopt);

        std::array<int, kHy41MaxDecodeBatch> greedy_seqs{};
        std::array<int, kHy41MaxDecodeBatch> topk_seqs{};
        std::array<int, kHy41MaxDecodeBatch> general_seqs{};
        int n_greedy = 0;
        int n_topk = 0;
        int n_general = 0;
        int topk_max_k = 0;

        for (int b = 0; b < B; ++b) {
            const SeqMeta& sm = meta[static_cast<size_t>(b)];
            if (sm.skip_lm_head) continue;
            if (sm.scfg.temperature == 0.0f) {
                greedy_seqs[static_cast<size_t>(n_greedy++)] = b;
            } else if (sm.scfg.min_p == 0.0f &&
                       sm.scfg.top_k >= 1 && sm.scfg.top_k <= kLmHeadMaxTopK) {
                topk_seqs[static_cast<size_t>(n_topk++)] = b;
                topk_max_k = std::max(topk_max_k, sm.scfg.top_k);
            } else {
                general_seqs[static_cast<size_t>(n_general++)] = b;
            }
        }

        const int B_emit = n_greedy + n_topk + n_general;
        if (B_emit == 0) {
            finalize_step();
            return;
        }

        std::array<int, kHy41MaxDecodeBatch> emit_order{};
        int emit_cursor = 0;
        for (int i = 0; i < n_greedy; ++i) {
            emit_order[static_cast<size_t>(emit_cursor++)] = greedy_seqs[static_cast<size_t>(i)];
        }
        for (int i = 0; i < n_topk; ++i) {
            emit_order[static_cast<size_t>(emit_cursor++)] = topk_seqs[static_cast<size_t>(i)];
        }
        for (int i = 0; i < n_general; ++i) {
            emit_order[static_cast<size_t>(emit_cursor++)] = general_seqs[static_cast<size_t>(i)];
        }

        auto head_scope = arena->scope();
        __nv_bfloat16* emit_h = arena->alloc<__nv_bfloat16>(
            static_cast<size_t>(B_emit) * Hy41Config::kHiddenSize);
        for (int r = 0; r < B_emit; ++r) {
            const SeqMeta& sm = meta[static_cast<size_t>(emit_order[static_cast<size_t>(r)])];
            const size_t last_row = static_cast<size_t>(sm.offset + sm.num_tokens - 1);
            Q4_CHECK(cudaMemcpyAsync(
                emit_h + static_cast<size_t>(r) * Hy41Config::kHiddenSize,
                h_norm + last_row * Hy41Config::kHiddenSize,
                Hy41Config::kHiddenSize * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
        }

        const int vocab = static_cast<int>(Hy41Config::kVocabSize);
        {
            OptionalStageScope lm_prof(stage_profiler, prof_on, Hy41StageProfileId::LmHead, stream);

            if (n_greedy > 0) {
                auto g_scope = arena->scope();
                const LmHeadArgmaxPlan plan_arg =
                    plan_lm_head_argmax(vocab, static_cast<int>(Hy41Config::kHiddenSize),
                                        kSm120DefaultSms, n_greedy);
                void* arg_ws = arena->alloc_bytes(plan_arg.total_workspace_bytes);
                launch_lm_head_greedy_argmax_batched(
                    emit_h, weights.lm_head(), dev_out_token_ids.data(),
                    arg_ws, plan_arg.total_workspace_bytes,
                    n_greedy, vocab, static_cast<int>(Hy41Config::kHiddenSize), stream);
            }

            if (n_topk > 0) {
                auto tk_scope = arena->scope();
                const LmHeadTopKPlan tk_plan = plan_lm_head_topk(
                    vocab, static_cast<int>(Hy41Config::kHiddenSize), topk_max_k, n_topk);
                float* topk_vals = arena->alloc<float>(static_cast<size_t>(n_topk) * topk_max_k);
                int32_t* topk_ids = arena->alloc<int32_t>(static_cast<size_t>(n_topk) * topk_max_k);
                void* tk_ws = arena->alloc_bytes(tk_plan.total_workspace_bytes);

                for (int i = 0; i < n_topk; ++i) {
                    const int b = topk_seqs[static_cast<size_t>(i)];
                    const SamplingConfig& sc = meta[static_cast<size_t>(b)].scfg;
                    host_single_temp.data()[i] = sc.temperature;
                    host_single_topk.data()[i] = sc.top_k;
                    host_single_topp.data()[i] = sc.top_p;
                    host_single_u.data()[i] = items[static_cast<size_t>(b)].uniform_u;
                }
                Q4_CHECK(cudaMemcpyAsync(dev_single_temp.data(), host_single_temp.data(),
                                         static_cast<size_t>(n_topk) * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
                Q4_CHECK(cudaMemcpyAsync(dev_single_topk.data(), host_single_topk.data(),
                                         static_cast<size_t>(n_topk) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
                Q4_CHECK(cudaMemcpyAsync(dev_single_topp.data(), host_single_topp.data(),
                                         static_cast<size_t>(n_topk) * sizeof(float),
                                         cudaMemcpyHostToDevice, stream));
                Q4_CHECK(cudaMemcpyAsync(dev_single_u.data(), host_single_u.data(),
                                         static_cast<size_t>(n_topk) * sizeof(double),
                                         cudaMemcpyHostToDevice, stream));

                launch_lm_head_topk_bf16_batched(
                    emit_h + static_cast<size_t>(n_greedy) * Hy41Config::kHiddenSize,
                    weights.lm_head(), topk_vals, topk_ids,
                    tk_ws, tk_plan.total_workspace_bytes,
                    n_topk, vocab, static_cast<int>(Hy41Config::kHiddenSize), topk_max_k, stream);
                launch_sample_from_topk_f32_batched(
                    topk_vals, topk_ids, dev_out_token_ids.data() + n_greedy,
                    dev_single_temp.data(), dev_single_topk.data(),
                    dev_single_topp.data(), dev_single_u.data(),
                    n_topk, topk_max_k, vocab, stream);
            }

            if (n_general > 0) {
                auto gen_scope = arena->scope();
                const int gen_off = n_greedy + n_topk;
                __nv_bfloat16* logits_buf = arena->alloc<__nv_bfloat16>(
                    static_cast<size_t>(n_general) * static_cast<size_t>(vocab));
                const size_t lm_gemm_ws_bytes = size_t{32} << 20;
                void* lm_gemm_ws = arena->alloc_bytes(lm_gemm_ws_bytes);
                gemm_bf16(blas.get(),
                          emit_h + static_cast<size_t>(gen_off) * Hy41Config::kHiddenSize,
                          weights.lm_head(), logits_buf, n_general, vocab,
                          static_cast<int>(Hy41Config::kHiddenSize),
                          lm_gemm_ws, lm_gemm_ws_bytes, stream);

                const SamplerWorkspaceLayout sws_layout = plan_sampler_workspace(vocab);
                void* sampler_ws = arena->alloc_bytes(sws_layout.total_bytes);
                for (int i = 0; i < n_general; ++i) {
                    const int b = general_seqs[static_cast<size_t>(i)];
                    launch_sample_bf16(
                        logits_buf + static_cast<size_t>(i) * static_cast<size_t>(vocab),
                        dev_out_token_ids.data() + gen_off + i,
                        meta[static_cast<size_t>(b)].scfg,
                        nullptr, 0, nullptr, 0,
                        items[static_cast<size_t>(b)].uniform_u,
                        vocab, sampler_ws, sws_layout.total_bytes, stream);
                }
            }
        }

        Q4_CHECK(cudaMemcpyAsync(host_out_token_ids.data(), dev_out_token_ids.data(),
                                 static_cast<size_t>(B_emit) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
        sync_stream_profiled(stream, prof_on);
        for (int r = 0; r < B_emit; ++r) {
            out_next_tokens[static_cast<size_t>(emit_order[static_cast<size_t>(r)])] =
                host_out_token_ids.data()[r];
        }
        finalize_step();
    }

    // ------------------------------------------------------------------------
    // 分段解码图段发射器（段 0..4，与动态批量解码共用完全一致的算子序列）
    // ------------------------------------------------------------------------
    void emit_decode_segment(
        int seg_idx,
        int B,
        int max_seq_len_bound,
        int max_groups_bound,
        int head_mode,
        __nv_bfloat16* x_streams,
        __nv_bfloat16* h_norm,
        __nv_bfloat16* h_out,
        float* post_weights,
        const __nv_bfloat16* engram_bf16_dev,
        const uint8_t* engram_mask_dev,
        cudaStream_t stream,
        bool prof_on = false,
        size_t* out_indexpool_rounds = nullptr) {
        Hy41DecodeMetaSlab* dmeta = dev_decode_meta.data();

        // 5 段划分严格对齐 4 个 Engram 层 {1, 11, 21, 31}：
        //   Seg 0: Embed + L0
        //   Seg 1: Engram0 + L1..10
        //   Seg 2: Engram1 + L11..20
        //   Seg 3: Engram2 + L21..30
        //   Seg 4: Engram3 + L31..41 + hc_head + final_norm + scatter_hiddens + [lm_head]
        size_t l_begin = 0u;
        size_t l_end = 0u;
        int engram_slot = -1;
        switch (seg_idx) {
            case 0: l_begin = 0u;  l_end = 1u;  engram_slot = -1; break;
            case 1: l_begin = 1u;  l_end = 11u; engram_slot = 0;  break;
            case 2: l_begin = 11u; l_end = 21u; engram_slot = 1;  break;
            case 3: l_begin = 21u; l_end = 31u; engram_slot = 2;  break;
            case 4: l_begin = 31u; l_end = 42u; engram_slot = 3;  break;
            default: return;
        }

        if (seg_idx == 0) {
            OptionalStageScope emb_prof(stage_profiler, prof_on, Hy41StageProfileId::Embed, stream);
            launch_hy41_embedding_expand4(
                dmeta->token_ids, weights.embed_tokens(), x_streams, B,
                static_cast<int>(Hy41Config::kVocabSize),
                static_cast<int>(Hy41Config::kHiddenSize),
                static_cast<int>(Hy41Config::kHcMult),
                stream);
        }

        if (engram_slot >= 0 && weights.has_engram() && engram_bf16_dev != nullptr) {
            auto eng_scope = arena->scope();
            const size_t eng_ws_bytes = hy41_engram_workspace_bytes(static_cast<size_t>(B));
            void* eng_ws = arena->alloc_bytes(eng_ws_bytes);
            OptionalStageScope eng_prof(stage_profiler, prof_on, Hy41StageProfileId::Engram, stream);
            launch_hy41_engram_forward(
                blas.get(), weights.engram_layer(static_cast<size_t>(engram_slot)),
                engram_bf16_dev, engram_mask_dev,
                x_streams, static_cast<size_t>(B),
                eng_ws, eng_ws_bytes, stream);
        }

        const bool fuse_ihc = fused_ihc_enabled;
        bool attn_pre_ready = false;
        for (size_t layer_idx = l_begin; layer_idx < l_end; ++layer_idx) {
            const Hy41LayerWeights& lw = weights.layer(layer_idx);
            const IhcNextBranchSpec mlp_next{
                lw.hc_mlp.hc_fn,
                lw.hc_mlp.hc_base,
                lw.hc_mlp.hc_scale,
                lw.post_attention_layernorm,
            };
            emit_batched_attention_branch(
                layer_idx, x_streams, h_norm, h_out, post_weights,
                B, /*tokens_per_seq=*/1,
                dmeta->pos_t, dmeta->pos_h, dmeta->pos_w,
                dmeta->query_positions,
                /*query_to_seq_dev=*/nullptr,
                dmeta->seq_lens,
                dmeta->num_groups,
                dmeta->swa_slots,
                dmeta->query_positions, // tokens_per_seq == 1 时 start_pos == query_positions
                dmeta->group_pos_t,
                dmeta->group_pos_h,
                dmeta->group_pos_w,
                dev_batch_page_tables.data(),
                max_seq_len_bound,
                max_groups_bound,
                stream,
                prof_on,
                out_indexpool_rounds,
                /*pre_already_computed=*/attn_pre_ready,
                fuse_ihc ? &mlp_next : nullptr);

            const bool fuse_to_next_attn =
                fuse_ihc &&
                (layer_idx + 1u < l_end) &&
                (Hy41Config::engram_slot_for_layer(layer_idx + 1u) < 0);
            IhcNextBranchSpec next_attn{};
            if (fuse_to_next_attn) {
                const Hy41LayerWeights& next_lw = weights.layer(layer_idx + 1u);
                next_attn = IhcNextBranchSpec{
                    next_lw.hc_attn.hc_fn,
                    next_lw.hc_attn.hc_base,
                    next_lw.hc_attn.hc_scale,
                    next_lw.input_layernorm,
                };
            }
            emit_mlp_or_moe_branch(
                lw, x_streams, h_norm, h_out, post_weights, B, stream,
                prof_on,
                /*pre_already_computed=*/fuse_ihc,
                fuse_to_next_attn ? &next_attn : nullptr);
            attn_pre_ready = fuse_to_next_attn;
        }

        if (seg_idx == 4) {
            {
                OptionalStageScope ihc_head(
                    stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
                const Hy41HcHeadWeights& hch = weights.hc_head();
                launch_ihc_head_collapse_rmsnorm(
                    x_streams, hch.hc_head_fn, hch.hc_head_base, hch.hc_head_scale,
                    weights.final_norm(), h_norm, B,
                    static_cast<int>(Hy41Config::kHiddenSize),
                    static_cast<int>(Hy41Config::kHcMult),
                    Hy41Config::kRmsNormEps, Hy41Config::kHcEps, stream);

                // 保存每个序列的锚点隐藏状态到各自的 swa_slot 第 0 行。
                hy41_scatter_slot_hiddens_batch_kernel<<<
                    dim3(static_cast<unsigned int>(B), 1u), 192, 0, stream>>>(
                    h_norm, slot_last_hiddens.data(), dmeta->swa_slots, B, 1);
                Q4_CHECK_CUDA_LAUNCH();
            }

            const int vocab = static_cast<int>(Hy41Config::kVocabSize);
            if (head_mode == 0) {
                auto head_scope = arena->scope();
                OptionalStageScope lm_prof(
                    stage_profiler, prof_on, Hy41StageProfileId::LmHead, stream);
                const LmHeadArgmaxPlan plan_arg =
                    plan_lm_head_argmax(vocab, static_cast<int>(Hy41Config::kHiddenSize),
                                        kSm120DefaultSms, B);
                void* arg_ws = arena->alloc_bytes(plan_arg.total_workspace_bytes);
                launch_lm_head_greedy_argmax_batched(
                    h_norm, weights.lm_head(), dev_out_token_ids.data(),
                    arg_ws, plan_arg.total_workspace_bytes,
                    B, vocab, static_cast<int>(Hy41Config::kHiddenSize), stream);
            } else if (head_mode == 1 || head_mode == 2) {
                auto head_scope = arena->scope();
                OptionalStageScope lm_prof(
                    stage_profiler, prof_on, Hy41StageProfileId::LmHead, stream);
                // head_mode == 1 命中压缩 Top-32 快速通道（12 KiB 共享内存），head_mode == 2 覆盖 Top-33..64。
                const int k_max = (head_mode == 1) ? 32 : kLmHeadMaxTopK;
                const LmHeadTopKPlan tk_plan = plan_lm_head_topk(
                    vocab, static_cast<int>(Hy41Config::kHiddenSize), k_max, B);
                float* topk_vals = arena->alloc<float>(static_cast<size_t>(B) * k_max);
                int32_t* topk_ids = arena->alloc<int32_t>(static_cast<size_t>(B) * k_max);
                void* tk_ws = arena->alloc_bytes(tk_plan.total_workspace_bytes);

                launch_lm_head_topk_bf16_batched(
                    h_norm, weights.lm_head(), topk_vals, topk_ids,
                    tk_ws, tk_plan.total_workspace_bytes,
                    B, vocab, static_cast<int>(Hy41Config::kHiddenSize), k_max, stream);
                launch_sample_from_topk_f32_batched(
                    topk_vals, topk_ids, dev_out_token_ids.data(),
                    dmeta->temperatures, dmeta->top_ks, dmeta->top_ps, dmeta->uniform_us,
                    B, k_max, vocab, stream);
            }
        }
    }

    DecodeGraphEntry& find_or_create_decode_graph(const DecodeGraphKey& key) {
        for (auto& e : decode_graphs) {
            if (e.key == key) return e;
        }
        decode_graphs.push_back(DecodeGraphEntry{key, 0, false, false, {}});
        return decode_graphs.back();
    }

    bool capture_decode_graph_entry(
        DecodeGraphEntry& entry,
        __nv_bfloat16* x_streams,
        __nv_bfloat16* h_norm,
        __nv_bfloat16* h_out,
        float* post_weights,
        cudaStream_t stream) {
        const int B = entry.key.batch_size;
        const int max_groups_bound = hy41_decode_bucket_max_groups(entry.key.idx_bucket);
        const int max_seq_len_bound = hy41_decode_bucket_max_seq_len(entry.key.idx_bucket);
        const int head_mode = entry.key.head_mode;

        Q4_CHECK(cudaStreamSynchronize(stream));
        blas.bind(stream);

        for (int seg = 0; seg < kHy41GraphSegments; ++seg) {
            const __nv_bfloat16* eng_bf16 =
                (seg >= 1 && weights.has_engram())
                    ? dev_engram_graph_bf16[static_cast<size_t>(seg - 1)].data()
                    : nullptr;
            const uint8_t* eng_mask =
                (seg >= 1 && weights.has_engram() && entry.key.engram_masked)
                    ? dev_engram_graph_mask[static_cast<size_t>(seg - 1)].data()
                    : nullptr;

            cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                goto fail_capture;
            }
            try {
                emit_decode_segment(
                    seg, B, max_seq_len_bound, max_groups_bound, head_mode,
                    x_streams, h_norm, h_out, post_weights,
                    eng_bf16, eng_mask, stream);
            } catch (...) {
                cudaGraph_t dummy = nullptr;
                (void)cudaStreamEndCapture(stream, &dummy);
                if (dummy != nullptr) (void)cudaGraphDestroy(dummy);
                (void)cudaGetLastError();
                goto fail_capture;
            }
            cudaGraph_t raw_graph = nullptr;
            err = cudaStreamEndCapture(stream, &raw_graph);
            if (err != cudaSuccess || raw_graph == nullptr) {
                if (raw_graph != nullptr) (void)cudaGraphDestroy(raw_graph);
                (void)cudaGetLastError();
                goto fail_capture;
            }
            cudaGraphExec_t exec = nullptr;
            err = cudaGraphInstantiate(&exec, raw_graph, nullptr, nullptr, 0);
            (void)cudaGraphDestroy(raw_graph);
            if (err != cudaSuccess || exec == nullptr) {
                (void)cudaGetLastError();
                goto fail_capture;
            }
            entry.seg_execs[static_cast<size_t>(seg)] = exec;
        }
        entry.captured = true;
        return true;

    fail_capture:
        for (auto& exec : entry.seg_execs) {
            if (exec != nullptr) {
                (void)cudaGraphExecDestroy(exec);
                exec = nullptr;
            }
        }
        entry.captured = false;
        entry.capture_failed = true;
        return false;
    }

    // ------------------------------------------------------------------------
    // 多序列并行逐词解码（B = 1..32，支持分段 CUDA Graph）
    // ------------------------------------------------------------------------
    void forward_decode_batch_impl(std::span<const Hy41DecodeBatchItem> items,
                                   std::vector<int32_t>& out_token_ids,
                                   cudaStream_t stream) {
        if (items.empty()) {
            out_token_ids.clear();
            return;
        }
        if (items.size() > kHy41MaxDecodeBatch) {
            throw std::invalid_argument(
                "Hy41Engine::forward_decode_batch: batch size exceeds 32");
        }
        if (stream == nullptr) stream = primary_stream.get();
        blas.bind(stream);

        const int B = static_cast<int>(items.size());
        Hy41DecodeMetaSlab* hmeta = host_decode_meta.data();
        *hmeta = Hy41DecodeMetaSlab{};

        bool all_greedy_no_pen = true;
        bool all_topk_fast = true;
        bool any_penalties = false;
        bool any_min_p = false;
        bool any_engram_inactive = false;
        int max_fast_topk = 0;
        int max_seq_len = 0;
        int max_groups = 0;
        size_t max_pages = 1u;

        std::array<SamplingConfig, kHy41MaxDecodeBatch> norm_scfgs{};
        std::array<bool, kHy41MaxDecodeBatch> item_has_pen{};

        for (int b = 0; b < B; ++b) {
            const auto& it = items[static_cast<size_t>(b)];
            std::string val_err;
            if (!validate_hy41_decode_batch_item(it, &val_err)) {
                throw std::invalid_argument("Hy41Engine::forward_decode_batch: " + val_err);
            }
            if (static_cast<size_t>(it.swa_slot) >= plan.max_swa_slots) {
                throw std::out_of_range("Hy41Engine::forward_decode_batch: swa_slot out of range");
            }
            const int32_t sp = it.start_pos;
            const int32_t new_len = sp + 1;
            const int32_t ng = new_len / static_cast<int>(Hy41Config::kIndexerCompressRatio);
            max_seq_len = std::max(max_seq_len, static_cast<int>(new_len));
            max_groups = std::max(max_groups, static_cast<int>(ng));

            if (it.token_id == Hy41Config::kImagePadTokenId ||
                it.token_id == Hy41Config::kVideoPadTokenId ||
                it.token_id == Hy41Config::kEngramPadId) {
                any_engram_inactive = true;
            }

            hmeta->token_ids[b] = it.token_id;
            hmeta->pos_t[b] = it.pos_t;
            hmeta->pos_h[b] = it.pos_h;
            hmeta->pos_w[b] = it.pos_w;
            hmeta->query_positions[b] = sp;
            hmeta->seq_lens[b] = new_len;
            hmeta->num_groups[b] = ng;
            hmeta->swa_slots[b] = it.swa_slot;

            auto& pos_hist = slot_pos_history[static_cast<size_t>(it.swa_slot)];
            const size_t ring_idx = static_cast<size_t>(sp) & (kHy41RecentTokenKeyRing - 1u);
            pos_hist.pos_t[ring_idx] = it.pos_t;
            pos_hist.pos_h[ring_idx] = it.pos_h;
            pos_hist.pos_w[ring_idx] = it.pos_w;

            // 若本步完成一个 4-token 分组（sp % 4 == 3），填入该组首 token（sp - 3）的 3D 位置。
            const int first_pos = sp - (sp & 3);
            const size_t first_ring =
                static_cast<size_t>(first_pos) & (kHy41RecentTokenKeyRing - 1u);
            hmeta->group_pos_t[b * 2] = pos_hist.pos_t[first_ring];
            hmeta->group_pos_h[b * 2] = pos_hist.pos_h[first_ring];
            hmeta->group_pos_w[b * 2] = pos_hist.pos_w[first_ring];

            const size_t np = std::min<size_t>(it.page_table.size(), kHy41MaxPagesPerSeq);
            max_pages = std::max(max_pages, np);
            std::memcpy(
                host_batch_page_tables.data() + static_cast<size_t>(b) * kHy41MaxPagesPerSeq,
                it.page_table.data(),
                np * sizeof(int32_t));

            const SamplingConfig sc = normalize_sampling_config(it.sampling);
            norm_scfgs[static_cast<size_t>(b)] = sc;
            const bool pen = (sc.repetition_penalty != 1.0f) ||
                             (sc.frequency_penalty != 0.0f) ||
                             (sc.presence_penalty != 0.0f);
            item_has_pen[static_cast<size_t>(b)] = pen;
            if (pen) any_penalties = true;
            if (sc.min_p > 0.0f) any_min_p = true;
            if (pen || sc.temperature != 0.0f) all_greedy_no_pen = false;
            if (pen || sc.min_p > 0.0f ||
                (sc.temperature > 0.0f && (sc.top_k <= 0 || sc.top_k > kLmHeadMaxTopK))) {
                all_topk_fast = false;
            }
            if (sc.temperature > 0.0f) {
                max_fast_topk = std::max(max_fast_topk, sc.top_k);
            }
            hmeta->temperatures[b] = sc.temperature;
            hmeta->top_ks[b] = sc.top_k;
            hmeta->top_ps[b] = sc.top_p;
            hmeta->uniform_us[b] = it.uniform_u;
        }

        const int head_mode =
            all_greedy_no_pen ? 0 : (all_topk_fast ? ((max_fast_topk <= 32) ? 1 : 2) : 3);

        // 1. 立即向后台线程池提交全部 B 个序列的 4 层 Engram 预取与收集（与 GPU 重叠）。
        const bool use_engram = weights.has_engram() && (engram_pipeline != nullptr);
        if (use_engram) {
            engram_tokens_host.resize(static_cast<size_t>(B));
            engram_seq_ids_host.resize(static_cast<size_t>(B));
            engram_doc_offsets_host.resize(static_cast<size_t>(B));
            engram_prev1_host.resize(static_cast<size_t>(B));
            engram_prev2_host.resize(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                const auto& it = items[static_cast<size_t>(b)];
                engram_tokens_host[static_cast<size_t>(b)] = it.token_id;
                engram_seq_ids_host[static_cast<size_t>(b)] = b;
                engram_doc_offsets_host[static_cast<size_t>(b)] = it.start_pos;
                engram_prev1_host[static_cast<size_t>(b)] = it.prev_token_1;
                engram_prev2_host[static_cast<size_t>(b)] = it.prev_token_2;
            }
            engram_pipeline->submit_layers(
                weights.engram_tables(),
                weights.engram_lookup_table(),
                engram_tokens_host,
                engram_seq_ids_host,
                engram_doc_offsets_host,
                engram_prev1_host,
                engram_prev2_host);
        }

        // 2. 仅 2 次轻量锁页异步 H2D：单块元数据 + 活跃页表切片。
        Q4_CHECK(cudaMemcpyAsync(dev_decode_meta.data(), hmeta, sizeof(Hy41DecodeMetaSlab),
                                 cudaMemcpyHostToDevice, stream));
        if (B == 1) {
            Q4_CHECK(cudaMemcpyAsync(dev_batch_page_tables.data(),
                                     host_batch_page_tables.data(),
                                     max_pages * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
        } else {
            Q4_CHECK(cudaMemcpy2DAsync(
                dev_batch_page_tables.data(), kHy41MaxPagesPerSeq * sizeof(int32_t),
                host_batch_page_tables.data(), kHy41MaxPagesPerSeq * sizeof(int32_t),
                max_pages * sizeof(int32_t), static_cast<size_t>(B),
                cudaMemcpyHostToDevice, stream));
        }

        // 3. 固定地址的持久化临时缓冲（在 arena 起始位置分配，确保图捕获与回放地址完全一致）。
        const bool prof_on = stage_profile_enabled.load(std::memory_order_acquire);
        const bool arena_at_zero = (arena->used() == 0u);
        if (arena_at_zero) {
            arena->reset_peak();
        }
        size_t step_indexpool_rounds = 0u;
        auto step_scope = arena->scope();
        __nv_bfloat16* x_streams =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(B) * Hy41Config::kHcFlatDim);
        __nv_bfloat16* h_norm =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(B) * Hy41Config::kHiddenSize);
        __nv_bfloat16* h_out =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(B) * Hy41Config::kHiddenSize);
        float* post_weights =
            arena->alloc<float>(static_cast<size_t>(B) * Hy41Config::kHcMult);

        // 4. 判定是否可命中分段 CUDA Graph（B ∈ {1,2,3,4,6,8,12,16,24,32} 且上下文在图桶范围内）。
        const int idx_bucket = hy41_decode_idx_bucket(max_groups);
        const bool can_graph =
            graph_enabled && !prof_on && arena_at_zero &&
            (stream == primary_stream.get()) &&
            hy41_is_graph_batch_size(B) && (idx_bucket >= 0);

        bool ran_graph = false;
        if (can_graph) {
            DecodeGraphKey gkey{B, idx_bucket, head_mode, any_engram_inactive};
            DecodeGraphEntry& gentry = find_or_create_decode_graph(gkey);
            if (!gentry.capture_failed) {
                if (gentry.captured) {
                    ran_graph = true;
                } else if (gentry.seen_count >= 1) {
                    // 第 2 次遇到同配置时（cuBLAS 缓存已由第 1 次动态执行预热完成）捕获 5 段图。
                    ran_graph = capture_decode_graph_entry(
                        gentry, x_streams, h_norm, h_out, post_weights, stream);
                }
                ++gentry.seen_count;
            }
            if (ran_graph) {
                Q4_CHECK(cudaGraphLaunch(gentry.seg_execs[0], stream));
                for (size_t eslot = 0u; eslot < Hy41Config::kNumEngramLayers; ++eslot) {
                    if (use_engram) {
                        engram_pipeline->wait_slot_host(eslot);
                        Q4_CHECK(cudaMemcpyAsync(
                            dev_engram_graph_bf16[eslot].data(),
                            engram_pipeline->slot_host_bf16(eslot),
                            static_cast<size_t>(B) * Hy41Config::kEngramEmbedDim * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, engram_copy_stream.get()));
                        if (any_engram_inactive) {
                            Q4_CHECK(cudaMemcpyAsync(
                                dev_engram_graph_mask[eslot].data(),
                                engram_pipeline->slot_host_mask(eslot),
                                static_cast<size_t>(B) * sizeof(uint8_t),
                                cudaMemcpyHostToDevice, engram_copy_stream.get()));
                        }
                        Q4_CHECK(cudaEventRecord(engram_graph_events[eslot].get(),
                                                 engram_copy_stream.get()));
                        Q4_CHECK(cudaStreamWaitEvent(stream, engram_graph_events[eslot].get(), 0u));
                    }
                    Q4_CHECK(cudaGraphLaunch(gentry.seg_execs[eslot + 1u], stream));
                }
                if (max_groups > 511) {
                    step_indexpool_rounds =
                        Hy41Config::kNumSparseLayers *
                        hy41_plan_indexpool_scores_workspace(
                            static_cast<size_t>(B),
                            static_cast<size_t>(hy41_decode_bucket_max_groups(idx_bucket)),
                            kHy41DefaultIndexPoolScoreCapBytes).num_rounds;
                }
            }
        }

        // 5. 动态批量回退路径（首次预热、未分桶批量、超 256K 或关闭图捕获时）。
        if (!ran_graph) {
            const int seq_bound = std::max(max_seq_len, 1);
            emit_decode_segment(
                0, B, seq_bound, max_groups, head_mode,
                x_streams, h_norm, h_out, post_weights,
                nullptr, nullptr, stream, prof_on, &step_indexpool_rounds);
            for (size_t eslot = 0u; eslot < Hy41Config::kNumEngramLayers; ++eslot) {
                const __nv_bfloat16* eng_bf16 = nullptr;
                const uint8_t* eng_mask = nullptr;
                if (use_engram) {
                    Hy41EngramSlotView ev{};
                    if (prof_on) {
                        const auto tw0 = std::chrono::steady_clock::now();
                        ev = engram_pipeline->wait_and_h2d_async(
                            eslot, stream, engram_copy_stream.get());
                        const double wait_us = std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - tw0).count();
                        record_cpu_wait_us(Hy41StageProfileId::EngramCpuWait, wait_us);
                    } else {
                        ev = engram_pipeline->wait_and_h2d_async(
                            eslot, stream, engram_copy_stream.get());
                    }
                    eng_bf16 = ev.device_bf16;
                    eng_mask = ev.device_mask;
                }
                emit_decode_segment(
                    static_cast<int>(eslot + 1u), B, seq_bound, max_groups, head_mode,
                    x_streams, h_norm, h_out, post_weights,
                    eng_bf16, eng_mask, stream, prof_on, &step_indexpool_rounds);
            }
        }

        // 6. 若为通用采样模式（head_mode == 3：top_k==0 / top_k>64 / min_p>0 / 带惩罚），
        //    在 42 层完成后执行主 BF16 lm_head 与精确采样。
        if (head_mode == 3) {
            auto head_scope = arena->scope();
            OptionalStageScope lm_prof(stage_profiler, prof_on, Hy41StageProfileId::LmHead, stream);
            const int vocab = static_cast<int>(Hy41Config::kVocabSize);
            __nv_bfloat16* logits_buf =
                arena->alloc<__nv_bfloat16>(static_cast<size_t>(B) * static_cast<size_t>(vocab));
            const size_t lm_gemm_ws_bytes = size_t{32} << 20;
            void* lm_gemm_ws = arena->alloc_bytes(lm_gemm_ws_bytes);
            gemm_bf16(blas.get(), h_norm, weights.lm_head(), logits_buf, B, vocab,
                      static_cast<int>(Hy41Config::kHiddenSize), lm_gemm_ws, lm_gemm_ws_bytes, stream);

            if (!any_penalties && !any_min_p) {
                const BatchedSamplerWorkspaceLayout bsws =
                    plan_batched_sampler_workspace(B, vocab, /*include_radix_fallback=*/true);
                void* bsws_buf = arena->alloc_bytes(bsws.total_bytes);
                Hy41DecodeMetaSlab* dmeta = dev_decode_meta.data();
                launch_sample_bf16_batched(
                    logits_buf, dev_out_token_ids.data(),
                    dmeta->temperatures, dmeta->top_ks, dmeta->top_ps, dmeta->uniform_us,
                    B, vocab, bsws_buf, bsws.total_bytes, stream,
                    /*allow_radix_fallback=*/true);
            } else {
                const SamplerWorkspaceLayout sws_layout = plan_sampler_workspace(vocab);
                void* sampler_ws = arena->alloc_bytes(sws_layout.total_bytes);
                for (int b = 0; b < B; ++b) {
                    const auto& it = items[static_cast<size_t>(b)];
                    const int32_t* dev_p_prompt = nullptr;
                    const int32_t* dev_p_output = nullptr;
                    if (item_has_pen[static_cast<size_t>(b)]) {
                        ensure_penalty_capacity(it.penalty_prompt_ids.size(),
                                                it.penalty_output_ids.size());
                        if (!it.penalty_prompt_ids.empty()) {
                            Q4_CHECK(cudaMemcpyAsync(dev_penalty_prompt_ids.data(),
                                                     it.penalty_prompt_ids.data(),
                                                     it.penalty_prompt_ids.size() * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, stream));
                            dev_p_prompt = dev_penalty_prompt_ids.data();
                        }
                        if (!it.penalty_output_ids.empty()) {
                            Q4_CHECK(cudaMemcpyAsync(dev_penalty_output_ids.data(),
                                                     it.penalty_output_ids.data(),
                                                     it.penalty_output_ids.size() * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, stream));
                            dev_p_output = dev_penalty_output_ids.data();
                        }
                    }
                    launch_sample_bf16(
                        logits_buf + static_cast<size_t>(b) * static_cast<size_t>(vocab),
                        dev_out_token_ids.data() + b,
                        norm_scfgs[static_cast<size_t>(b)],
                        dev_p_prompt, static_cast<int>(it.penalty_prompt_ids.size()),
                        dev_p_output, static_cast<int>(it.penalty_output_ids.size()),
                        it.uniform_u, vocab, sampler_ws, sws_layout.total_bytes, stream);
                }
            }
        }

        // 7. 步尾单次锁页 D2H + 流同步返回全部 B 个生成 token ID。
        Q4_CHECK(cudaMemcpyAsync(host_out_token_ids.data(), dev_out_token_ids.data(),
                                 static_cast<size_t>(B) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
        sync_stream_profiled(stream, prof_on);
        out_token_ids.assign(host_out_token_ids.data(), host_out_token_ids.data() + B);
        last_indexpool_score_rounds = step_indexpool_rounds;
        last_scratch_peak_bytes = arena->peak();
        flush_stage_profile_step(stream, prof_on);
    }

    // ------------------------------------------------------------------------
    // DFly2.1 草稿与 5 段校验 CUDA Graph 发射器与缓存管理（覆盖 B = 1..8）
    // ------------------------------------------------------------------------
    void emit_dfly2_draft_body(
        int B,
        size_t S,
        int max_seq_len_bound,
        bool is_greedy,
        cudaStream_t stream) {
        const Hy41Dfly2VerifyMetaSlab* dvmeta = dev_dfly2_verify_meta.data();
        const Dfly2BatchedMetaSlab* dslab = dev_dfly2_batch_slab.data();

        // 统一使用单核收集锚点隐藏状态与 5 层稀疏索引（B=1 与 B=2..8 完全共用固定地址，支持图捕获）。
        const dim3 g_grid(static_cast<unsigned int>(1u + Hy41Config::kDflyNumLayers),
                          static_cast<unsigned int>(B));
        hy41_gather_dfly2_batch_inputs_kernel<<<g_grid, 256, 0, stream>>>(
            slot_last_hiddens.data(),
            slot_dfly_sparse_indices.data(),
            dvmeta->swa_slots,
            dev_dfly2_batch_h_prev.data(),
            dev_dfly2_batch_sparse_idx.data(),
            B);
        Q4_CHECK_CUDA_LAUNCH();

        Dfly2SharedLayerKvBatchedDeviceView shared_kvb[Hy41Config::kDflyNumLayers]{};
        const size_t slots_per_layer = plan.max_kv_pages * kHy41PageTokens;
        for (size_t i = 0u; i < Hy41Config::kDflyNumLayers; ++i) {
            const int sparse_idx =
                Hy41Config::sparse_slot_for_layer(Hy41Config::kDflyTargetLayers[i]);
            auto& sv = shared_kvb[i];
            sv.dtype = cfg.kv_dtype;
            if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
                sv.kv_bf16 = sparse_kv_bf16.data() +
                             static_cast<size_t>(sparse_idx) * slots_per_layer *
                                 Hy41Config::kKvCompressedDim;
            } else {
                sv.latent_fp8 = sparse_kv_fp8_latent.data() +
                                static_cast<size_t>(sparse_idx) * slots_per_layer *
                                    Hy41Config::kKvLoraRank;
                sv.latent_scales = sparse_kv_fp8_scales.data() +
                                   static_cast<size_t>(sparse_idx) * slots_per_layer *
                                       static_cast<size_t>(kMlaKvFp8ScaleGroups);
                sv.k_rope_bf16 = sparse_kv_fp8_rope.data() +
                                 static_cast<size_t>(sparse_idx) * slots_per_layer *
                                     Hy41Config::kQkRopeHeadDim;
            }
            sv.page_tables = dev_batch_page_tables.data();
            sv.max_pages_per_seq = static_cast<int>(kHy41MaxPagesPerSeq);
            sv.page_size = static_cast<int>(kHy41PageTokens);
            sv.sparse_indices =
                dev_dfly2_batch_sparse_idx.data() +
                i * static_cast<size_t>(B) * Hy41Config::kIndexerCandidateTopK;
            sv.sparse_indices_stride = static_cast<int>(Hy41Config::kIndexerCandidateTopK);
            sv.num_sparse_indices = static_cast<int>(Hy41Config::kIndexerCandidateTopK);
            sv.max_kv_len_bound = max_seq_len_bound;
        }

        Dfly2RuntimeConfig rcfg{};
        rcfg.num_draft_slots = S;
        rcfg.confidence_threshold = cfg.dfly2_confidence_threshold;
        rcfg.min_draft_tokens = 1u;
        rcfg.enable_logit_correction = true;
        rcfg.enable_confidence_head = true;
        rcfg.force_greedy_fast_path = is_greedy;

        const SamplingConfig draft_scfg =
            is_greedy ? SamplingConfig{0.0f, 0, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f}
                      : SamplingConfig{1.0f, 0, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f};
        launch_dfly2_draft_gpu_batched(
            blas.get(), weights.dfly2(), weights.embed_tokens(), shared_kvb,
            dslab->anchor_token_ids, dslab->hist_lens,
            dev_dfly2_batch_h_prev.data(),
            dslab->pos_t, dslab->pos_h, dslab->pos_w,
            dslab,
            rcfg, draft_scfg, B,
            dfly2_batched_ws.data(), dfly2_batched_ws.bytes(),
            dev_dfly2_draft_tokens.data(),
            dev_dfly2_draft_confs.data(),
            dev_dfly2_draft_counts.data(), stream);
    }

    void emit_dfly2_verify_segment(
        int seg_idx,
        int B,
        size_t S,
        int max_seq_len_bound,
        int max_groups_bound,
        int head_mode,
        __nv_bfloat16* x_streams,
        __nv_bfloat16* h_norm,
        __nv_bfloat16* h_out,
        float* post_weights,
        const __nv_bfloat16* engram_bf16_dev,
        const uint8_t* engram_mask_dev,
        cudaStream_t stream,
        bool prof_on = false,
        size_t* out_indexpool_rounds = nullptr) {
        const int block_len = static_cast<int>(S + 1u);
        const int M = B * block_len;
        const Hy41Dfly2VerifyMetaSlab* dvmeta = dev_dfly2_verify_meta.data();
        const Dfly2BatchedMetaSlab* dslab = dev_dfly2_batch_slab.data();

        size_t l_begin = 0u;
        size_t l_end = 0u;
        int engram_slot = -1;
        switch (seg_idx) {
            case 0: l_begin = 0u;  l_end = 1u;  engram_slot = -1; break;
            case 1: l_begin = 1u;  l_end = 11u; engram_slot = 0;  break;
            case 2: l_begin = 11u; l_end = 21u; engram_slot = 1;  break;
            case 3: l_begin = 21u; l_end = 31u; engram_slot = 2;  break;
            case 4: l_begin = 31u; l_end = 42u; engram_slot = 3;  break;
            default: return;
        }

        if (seg_idx == 0) {
            {
                OptionalStageScope dv_prof(
                    stage_profiler, prof_on, Hy41StageProfileId::Dfly2Verify, stream);
                launch_dfly2_prepare_verify_gpu(
                    dslab->anchor_token_ids,
                    dev_dfly2_draft_tokens.data(),
                    dev_dfly2_draft_counts.data(),
                    dvmeta->start_pos,
                    dslab->rope_deltas,
                    B, static_cast<int>(S), static_cast<int>(S),
                    dev_dfly2_verify_tokens.data(),
                    dev_dfly2_verify_pos_t.data(),
                    dev_dfly2_verify_pos_h.data(),
                    dev_dfly2_verify_pos_w.data(),
                    stream,
                    dslab);
            }
            {
                OptionalStageScope emb_prof(
                    stage_profiler, prof_on, Hy41StageProfileId::Embed, stream);
                launch_hy41_embedding_expand4(
                    dev_dfly2_verify_tokens.data(), weights.embed_tokens(), x_streams, M,
                    static_cast<int>(Hy41Config::kVocabSize),
                    static_cast<int>(Hy41Config::kHiddenSize),
                    static_cast<int>(Hy41Config::kHcMult),
                    stream);
            }
        }

        if (engram_slot >= 0 && weights.has_engram() && engram_bf16_dev != nullptr) {
            auto eng_scope = arena->scope();
            const size_t eng_ws_bytes = hy41_engram_workspace_bytes(static_cast<size_t>(M));
            void* eng_ws = arena->alloc_bytes(eng_ws_bytes);
            OptionalStageScope eng_prof(stage_profiler, prof_on, Hy41StageProfileId::Engram, stream);
            launch_hy41_engram_forward(
                blas.get(), weights.engram_layer(static_cast<size_t>(engram_slot)),
                engram_bf16_dev, engram_mask_dev,
                x_streams, static_cast<size_t>(M),
                eng_ws, eng_ws_bytes, stream);
        }

        const bool fuse_ihc = fused_ihc_enabled;
        bool attn_pre_ready = false;
        for (size_t layer_idx = l_begin; layer_idx < l_end; ++layer_idx) {
            const Hy41LayerWeights& lw = weights.layer(layer_idx);
            const IhcNextBranchSpec mlp_next{
                lw.hc_mlp.hc_fn,
                lw.hc_mlp.hc_base,
                lw.hc_mlp.hc_scale,
                lw.post_attention_layernorm,
            };
            emit_batched_attention_branch(
                layer_idx, x_streams, h_norm, h_out, post_weights,
                B, block_len,
                dev_dfly2_verify_pos_t.data(),
                dev_dfly2_verify_pos_h.data(),
                dev_dfly2_verify_pos_w.data(),
                dvmeta->qpos,
                dvmeta->q2s,
                dvmeta->seq_lens,
                dvmeta->num_groups,
                dvmeta->swa_slots,
                dvmeta->start_pos,
                dvmeta->gp_t,
                dvmeta->gp_h,
                dvmeta->gp_w,
                dev_batch_page_tables.data(),
                max_seq_len_bound,
                max_groups_bound,
                stream,
                prof_on,
                out_indexpool_rounds,
                /*pre_already_computed=*/attn_pre_ready,
                fuse_ihc ? &mlp_next : nullptr);

            const bool fuse_to_next_attn =
                fuse_ihc &&
                (layer_idx + 1u < l_end) &&
                (Hy41Config::engram_slot_for_layer(layer_idx + 1u) < 0);
            IhcNextBranchSpec next_attn{};
            if (fuse_to_next_attn) {
                const Hy41LayerWeights& next_lw = weights.layer(layer_idx + 1u);
                next_attn = IhcNextBranchSpec{
                    next_lw.hc_attn.hc_fn,
                    next_lw.hc_attn.hc_base,
                    next_lw.hc_attn.hc_scale,
                    next_lw.input_layernorm,
                };
            }
            emit_mlp_or_moe_branch(
                lw, x_streams, h_norm, h_out, post_weights, M, stream,
                prof_on,
                /*pre_already_computed=*/fuse_ihc,
                fuse_to_next_attn ? &next_attn : nullptr);
            attn_pre_ready = fuse_to_next_attn;
        }

        if (seg_idx == 4) {
            {
                OptionalStageScope ihc_head(
                    stage_profiler, prof_on, Hy41StageProfileId::Ihc, stream);
                const Hy41HcHeadWeights& hch = weights.hc_head();
                launch_ihc_head_collapse_rmsnorm(
                    x_streams, hch.hc_head_fn, hch.hc_head_base, hch.hc_head_scale,
                    weights.final_norm(), h_norm, M,
                    static_cast<int>(Hy41Config::kHiddenSize),
                    static_cast<int>(Hy41Config::kHcMult),
                    Hy41Config::kRmsNormEps, Hy41Config::kHcEps, stream);

                hy41_scatter_slot_hiddens_batch_kernel<<<
                    dim3(static_cast<unsigned int>(B), static_cast<unsigned int>(block_len)),
                    192, 0, stream>>>(
                    h_norm, slot_last_hiddens.data(), dvmeta->swa_slots, B, block_len);
                Q4_CHECK_CUDA_LAUNCH();
            }

            const int vocab = static_cast<int>(Hy41Config::kVocabSize);
            Dfly2VerifyDeviceOutput* dev_vout = dev_dfly2_verify_out.data();
            {
                auto head_scope = arena->scope();
                if (head_mode == 0) {
                    {
                        OptionalStageScope lm_prof(
                            stage_profiler, prof_on, Hy41StageProfileId::LmHead, stream);
                        const LmHeadArgmaxPlan plan_arg =
                            plan_lm_head_argmax(vocab, static_cast<int>(Hy41Config::kHiddenSize),
                                                kSm120DefaultSms, M);
                        void* arg_ws = arena->alloc_bytes(plan_arg.total_workspace_bytes);
                        launch_lm_head_greedy_argmax_batched(
                            h_norm, weights.lm_head(), dev_out_token_ids.data(),
                            arg_ws, plan_arg.total_workspace_bytes,
                            M, vocab, static_cast<int>(Hy41Config::kHiddenSize), stream);
                    }
                    {
                        OptionalStageScope dv_prof(
                            stage_profiler, prof_on, Hy41StageProfileId::Dfly2Verify, stream);
                        launch_dfly2_verify_batched(
                            nullptr, dev_out_token_ids.data(),
                            dev_dfly2_draft_tokens.data(),
                            dev_dfly2_draft_counts.data(),
                            dslab, B, static_cast<int>(S), static_cast<int>(S), vocab,
                            dfly2_batched_ws.data(), dfly2_batched_ws.bytes(),
                            dev_vout, nullptr, nullptr, stream);
                    }
                } else {
                    __nv_bfloat16* verify_logits = arena->alloc<__nv_bfloat16>(
                        static_cast<size_t>(M) * static_cast<size_t>(vocab));
                    {
                        OptionalStageScope lm_prof(
                            stage_profiler, prof_on, Hy41StageProfileId::LmHead, stream);
                        const size_t lm_gemm_ws_bytes = size_t{32} << 20;
                        void* lm_gemm_ws = arena->alloc_bytes(lm_gemm_ws_bytes);
                        gemm_bf16(blas.get(), h_norm, weights.lm_head(), verify_logits, M, vocab,
                                  static_cast<int>(Hy41Config::kHiddenSize),
                                  lm_gemm_ws, lm_gemm_ws_bytes, stream);
                    }
                    {
                        OptionalStageScope dv_prof(
                            stage_profiler, prof_on, Hy41StageProfileId::Dfly2Verify, stream);
                        launch_dfly2_verify_batched(
                            verify_logits, nullptr,
                            dev_dfly2_draft_tokens.data(),
                            dev_dfly2_draft_counts.data(),
                            dslab, B, static_cast<int>(S), static_cast<int>(S), vocab,
                            dfly2_batched_ws.data(), dfly2_batched_ws.bytes(),
                            dev_vout, nullptr, nullptr, stream);
                    }
                }
            }

            {
                OptionalStageScope dv_shift(
                    stage_profiler, prof_on, Hy41StageProfileId::Dfly2Verify, stream);
                launch_dfly2_shift_state_gpu(
                    slot_last_hiddens.data(),
                    slot_dfly_sparse_indices.data(),
                    dev_vout,
                    dvmeta->swa_slots,
                    B,
                    static_cast<int>(Hy41Config::kDflyBlockSize),
                    static_cast<int>(Hy41Config::kHiddenSize),
                    static_cast<int>(Hy41Config::kDflyNumLayers),
                    static_cast<int>(Hy41Config::kIndexerCandidateTopK),
                    stream);
            }
        }
    }

    Dfly2DraftGraphEntry& find_or_create_dfly2_draft_graph(const Dfly2DraftGraphKey& key) {
        for (auto& e : dfly2_draft_graphs) {
            if (e.key == key) return e;
        }
        dfly2_draft_graphs.push_back(Dfly2DraftGraphEntry{key, 0, false, false, nullptr});
        return dfly2_draft_graphs.back();
    }

    Dfly2VerifyGraphEntry& find_or_create_dfly2_verify_graph(const Dfly2VerifyGraphKey& key) {
        for (auto& e : dfly2_verify_graphs) {
            if (e.key == key) return e;
        }
        dfly2_verify_graphs.push_back(Dfly2VerifyGraphEntry{key, 0, false, false, {}});
        return dfly2_verify_graphs.back();
    }

    bool capture_dfly2_draft_graph_entry(Dfly2DraftGraphEntry& entry, cudaStream_t stream) {
        const int B = entry.key.batch_size;
        const size_t S = static_cast<size_t>(entry.key.num_slots);
        const int max_seq_len_bound = hy41_decode_bucket_max_seq_len(entry.key.idx_bucket);
        const bool is_greedy = entry.key.is_greedy;

        Q4_CHECK(cudaStreamSynchronize(stream));
        blas.bind(stream);

        cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            entry.capture_failed = true;
            return false;
        }
        try {
            emit_dfly2_draft_body(B, S, max_seq_len_bound, is_greedy, stream);
        } catch (...) {
            cudaGraph_t dummy = nullptr;
            (void)cudaStreamEndCapture(stream, &dummy);
            if (dummy != nullptr) (void)cudaGraphDestroy(dummy);
            (void)cudaGetLastError();
            entry.capture_failed = true;
            return false;
        }
        cudaGraph_t raw_graph = nullptr;
        err = cudaStreamEndCapture(stream, &raw_graph);
        if (err != cudaSuccess || raw_graph == nullptr) {
            if (raw_graph != nullptr) (void)cudaGraphDestroy(raw_graph);
            (void)cudaGetLastError();
            entry.capture_failed = true;
            return false;
        }
        cudaGraphExec_t exec = nullptr;
        err = cudaGraphInstantiate(&exec, raw_graph, nullptr, nullptr, 0);
        (void)cudaGraphDestroy(raw_graph);
        if (err != cudaSuccess || exec == nullptr) {
            (void)cudaGetLastError();
            entry.capture_failed = true;
            return false;
        }
        entry.exec = exec;
        entry.captured = true;
        return true;
    }

    bool capture_dfly2_verify_graph_entry(
        Dfly2VerifyGraphEntry& entry,
        __nv_bfloat16* x_streams,
        __nv_bfloat16* h_norm,
        __nv_bfloat16* h_out,
        float* post_weights,
        cudaStream_t stream) {
        const int B = entry.key.batch_size;
        const size_t S = static_cast<size_t>(entry.key.num_slots);
        const int max_groups_bound = hy41_decode_bucket_max_groups(entry.key.idx_bucket);
        const int max_seq_len_bound = hy41_decode_bucket_max_seq_len(entry.key.idx_bucket);
        const int head_mode = entry.key.head_mode;

        Q4_CHECK(cudaStreamSynchronize(stream));
        blas.bind(stream);

        for (int seg = 0; seg < kHy41GraphSegments; ++seg) {
            const __nv_bfloat16* eng_bf16 =
                (seg >= 1 && weights.has_engram())
                    ? dev_engram_graph_bf16[static_cast<size_t>(seg - 1)].data()
                    : nullptr;
            const uint8_t* eng_mask =
                (seg >= 1 && weights.has_engram())
                    ? dev_engram_graph_mask[static_cast<size_t>(seg - 1)].data()
                    : nullptr;

            cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                goto fail_capture;
            }
            try {
                emit_dfly2_verify_segment(
                    seg, B, S, max_seq_len_bound, max_groups_bound, head_mode,
                    x_streams, h_norm, h_out, post_weights,
                    eng_bf16, eng_mask, stream);
            } catch (...) {
                cudaGraph_t dummy = nullptr;
                (void)cudaStreamEndCapture(stream, &dummy);
                if (dummy != nullptr) (void)cudaGraphDestroy(dummy);
                (void)cudaGetLastError();
                goto fail_capture;
            }
            cudaGraph_t raw_graph = nullptr;
            err = cudaStreamEndCapture(stream, &raw_graph);
            if (err != cudaSuccess || raw_graph == nullptr) {
                if (raw_graph != nullptr) (void)cudaGraphDestroy(raw_graph);
                (void)cudaGetLastError();
                goto fail_capture;
            }
            cudaGraphExec_t exec = nullptr;
            err = cudaGraphInstantiate(&exec, raw_graph, nullptr, nullptr, 0);
            (void)cudaGraphDestroy(raw_graph);
            if (err != cudaSuccess || exec == nullptr) {
                (void)cudaGetLastError();
                goto fail_capture;
            }
            entry.seg_execs[static_cast<size_t>(seg)] = exec;
        }
        entry.captured = true;
        return true;

    fail_capture:
        for (auto& exec : entry.seg_execs) {
            if (exec != nullptr) {
                (void)cudaGraphExecDestroy(exec);
                exec = nullptr;
            }
        }
        entry.captured = false;
        entry.capture_failed = true;
        return false;
    }

    // ------------------------------------------------------------------------
    // 批量 DFly2.1 投机解码（B = 1..8，无惩罚路径：
    //   草稿图 + 5 段校验图 + 主机映射流式 Engram 重叠 + 异构 want_drafts）
    // ------------------------------------------------------------------------
    void step_dfly2_speculative_batch_impl(
        std::span<const Hy41Dfly2BatchItem> items,
        size_t max_draft_slots,
        std::vector<Hy41Engine::Dfly2StepOutcome>& outcomes,
        cudaStream_t stream) {
        if (!weights.has_dfly2()) {
            throw std::runtime_error("Hy41Engine: DFly2.1 weights are not loaded");
        }
        if (items.empty()) {
            outcomes.clear();
            return;
        }
        if (items.size() > kDfly2MaxBatchSize) {
            throw std::invalid_argument(
                "Hy41Engine::step_dfly2_speculative_batch: batch size exceeds 8");
        }
        if (stream == nullptr) stream = primary_stream.get();
        blas.bind(stream);

        const int B = static_cast<int>(items.size());
        const size_t S = std::clamp<size_t>(max_draft_slots, 1u, Hy41Config::kDflyNumDraftSlots);
        const int block_len = static_cast<int>(S + 1u);
        const int M = B * block_len;

        if (!dfly2_batched_ws.initialized() ||
            dfly2_batched_ws.max_batch_size() < static_cast<size_t>(B)) {
            destroy_dfly2_graphs();
            dfly2_batched_ws.init(static_cast<size_t>(B), Hy41Config::kDflyNumDraftSlots);
        }

        const bool use_engram = weights.has_engram() && (engram_pipeline != nullptr);
        Dfly2BatchedMetaSlab* hslab = host_dfly2_batch_slab.data();
        *hslab = Dfly2BatchedMetaSlab{};
        hslab->batch_size = B;
        hslab->num_slots = static_cast<int32_t>(S);
        hslab->mapped_draft_tokens = use_engram ? mapped_draft_tokens_dev : nullptr;
        hslab->mapped_draft_ready_slot = use_engram ? mapped_draft_ready_slot_dev : nullptr;

        Hy41Dfly2VerifyMetaSlab* hvmeta = host_dfly2_verify_meta.data();
        *hvmeta = Hy41Dfly2VerifyMetaSlab{};

        bool all_greedy = true;
        int max_seq_len = 0;
        int max_groups = 0;
        size_t max_pages = 1u;
        std::array<uint8_t, kDfly2MaxBatchSize> eff_wants{};

        for (int b = 0; b < B; ++b) {
            const auto& it = items[static_cast<size_t>(b)];
            if (it.start_pos < 0 || it.swa_slot < 0 ||
                static_cast<size_t>(it.swa_slot) >= plan.max_swa_slots) {
                throw std::invalid_argument(
                    "Hy41Engine::step_dfly2_speculative_batch: invalid start_pos or swa_slot");
            }
            const size_t end_pos = static_cast<size_t>(it.start_pos) + static_cast<size_t>(block_len);
            const size_t need_pages = (end_pos + kHy41PageTokens - 1u) / kHy41PageTokens;
            if (it.page_table.size() < need_pages) {
                throw std::invalid_argument(
                    "Hy41Engine::step_dfly2_speculative_batch: page_table too small");
            }

            const SamplingConfig sc = normalize_sampling_config(it.sampling);
            if (sc.temperature > 0.0f) all_greedy = false;

            const uint8_t eff_want = (it.want_drafts > 0u)
                ? std::min<uint8_t>(it.want_drafts, static_cast<uint8_t>(S))
                : static_cast<uint8_t>(S);
            eff_wants[static_cast<size_t>(b)] = eff_want;

            hslab->anchor_token_ids[b] = it.anchor_token_id;
            hslab->hist_lens[b] = it.start_pos;
            hslab->rope_deltas[b] = it.rope_delta;
            hslab->active_mask[b] = 1;
            hslab->want_drafts[b] = eff_want;
            hslab->temperatures[b] = sc.temperature;
            hslab->top_ks[b] = sc.top_k;
            hslab->top_ps[b] = sc.top_p;
            hslab->min_ps[b] = sc.min_p;

            for (size_t s = 0u; s < S; ++s) {
                const int32_t p3d = it.start_pos + static_cast<int32_t>(s) + it.rope_delta;
                hslab->pos_t[static_cast<size_t>(b) * S + s] = p3d;
                hslab->pos_h[static_cast<size_t>(b) * S + s] = p3d;
                hslab->pos_w[static_cast<size_t>(b) * S + s] = p3d;
                hslab->draft_uniforms[static_cast<size_t>(b) * Hy41Config::kDflyNumDraftSlots + s] =
                    it.draft_uniforms[s];
                hslab->verify_u_accept[static_cast<size_t>(b) * Hy41Config::kDflyNumDraftSlots + s] =
                    it.verify_u_accept[s];
            }
            for (size_t s = 0u; s <= S; ++s) {
                hslab->verify_u_sample[static_cast<size_t>(b) * Hy41Config::kDflyBlockSize + s] =
                    it.verify_u_sample[s];
            }

            const size_t np = std::min<size_t>(it.page_table.size(), kHy41MaxPagesPerSeq);
            max_pages = std::max(max_pages, np);
            std::memcpy(
                host_batch_page_tables.data() + static_cast<size_t>(b) * kHy41MaxPagesPerSeq,
                it.page_table.data(),
                np * sizeof(int32_t));

            const int32_t new_len = it.start_pos + block_len;
            const int32_t ng = new_len / static_cast<int>(Hy41Config::kIndexerCompressRatio);
            max_seq_len = std::max(max_seq_len, static_cast<int>(new_len));
            max_groups = std::max(max_groups, static_cast<int>(ng));

            hvmeta->seq_lens[b] = new_len;
            hvmeta->num_groups[b] = ng;
            hvmeta->swa_slots[b] = it.swa_slot;
            hvmeta->start_pos[b] = it.start_pos;

            auto& pos_hist = slot_pos_history[static_cast<size_t>(it.swa_slot)];
            const int tail = it.start_pos & 3;
            const int grp_start = it.start_pos - tail;
            for (int g_loc = 0; g_loc < 2; ++g_loc) {
                const int first_pos = grp_start + g_loc * 4;
                if (first_pos < it.start_pos) {
                    const size_t ridx =
                        static_cast<size_t>(first_pos) & (kHy41RecentTokenKeyRing - 1u);
                    hvmeta->gp_t[b * 2 + g_loc] = pos_hist.pos_t[ridx];
                    hvmeta->gp_h[b * 2 + g_loc] = pos_hist.pos_h[ridx];
                    hvmeta->gp_w[b * 2 + g_loc] = pos_hist.pos_w[ridx];
                } else {
                    const int32_t p3d = first_pos + it.rope_delta;
                    hvmeta->gp_t[b * 2 + g_loc] = p3d;
                    hvmeta->gp_h[b * 2 + g_loc] = p3d;
                    hvmeta->gp_w[b * 2 + g_loc] = p3d;
                }
            }
            for (int t = 0; t < block_len; ++t) {
                const int32_t lp = it.start_pos + t;
                const int32_t p3d = lp + it.rope_delta;
                hvmeta->qpos[b * block_len + t] = lp;
                hvmeta->q2s[b * block_len + t] = b;
                const size_t ridx = static_cast<size_t>(lp) & (kHy41RecentTokenKeyRing - 1u);
                pos_hist.pos_t[ridx] = p3d;
                pos_hist.pos_h[ridx] = p3d;
                pos_hist.pos_w[ridx] = p3d;
            }
        }

        // 1. 仅 3 次轻量锁页异步 H2D：草稿元数据块 + 校验元数据块 + 活跃页表。
        Q4_CHECK(cudaMemcpyAsync(dev_dfly2_batch_slab.data(), hslab, sizeof(Dfly2BatchedMetaSlab),
                                 cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(dev_dfly2_verify_meta.data(), hvmeta,
                                 sizeof(Hy41Dfly2VerifyMetaSlab),
                                 cudaMemcpyHostToDevice, stream));
        if (B == 1) {
            Q4_CHECK(cudaMemcpyAsync(dev_batch_page_tables.data(),
                                     host_batch_page_tables.data(),
                                     max_pages * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
        } else {
            Q4_CHECK(cudaMemcpy2DAsync(
                dev_batch_page_tables.data(), kHy41MaxPagesPerSeq * sizeof(int32_t),
                host_batch_page_tables.data(), kHy41MaxPagesPerSeq * sizeof(int32_t),
                max_pages * sizeof(int32_t), static_cast<size_t>(B),
                cudaMemcpyHostToDevice, stream));
        }

        // 2. 在 arena 起始位置分配固定地址缓冲，以便草稿图与 5 段校验图捕获与回放地址完全一致。
        const bool prof_on = stage_profile_enabled.load(std::memory_order_acquire);
        const bool arena_at_zero = (arena->used() == 0u);
        if (arena_at_zero) {
            arena->reset_peak();
        }
        size_t step_indexpool_rounds = 0u;
        auto step_scope = arena->scope();
        __nv_bfloat16* x_streams =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * Hy41Config::kHcFlatDim);
        __nv_bfloat16* h_norm =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * Hy41Config::kHiddenSize);
        __nv_bfloat16* h_out =
            arena->alloc<__nv_bfloat16>(static_cast<size_t>(M) * Hy41Config::kHiddenSize);
        float* post_weights =
            arena->alloc<float>(static_cast<size_t>(M) * Hy41Config::kHcMult);

        // 3. 在启动流式 Engram 轮询线程前先完成图捕获检查，避免捕获耗时影响后台轮询超时。
        const int idx_bucket = hy41_decode_idx_bucket(max_groups);
        const int verify_head_mode = all_greedy ? 0 : 1;
        const bool can_dfly2_graph =
            dfly2_graph_enabled && !prof_on && arena_at_zero &&
            (stream == primary_stream.get()) && (idx_bucket >= 0);

        Dfly2DraftGraphEntry* dentry = nullptr;
        Dfly2VerifyGraphEntry* ventry = nullptr;
        if (can_dfly2_graph) {
            dentry = &find_or_create_dfly2_draft_graph(
                Dfly2DraftGraphKey{B, static_cast<int>(S), idx_bucket, all_greedy});
            if (!dentry->capture_failed) {
                if (!dentry->captured && dentry->seen_count >= 1) {
                    (void)capture_dfly2_draft_graph_entry(*dentry, stream);
                }
                ++dentry->seen_count;
            }
            ventry = &find_or_create_dfly2_verify_graph(
                Dfly2VerifyGraphKey{B, static_cast<int>(S), idx_bucket, verify_head_mode});
            if (!ventry->capture_failed) {
                if (!ventry->captured && ventry->seen_count >= 1) {
                    (void)capture_dfly2_verify_graph_entry(
                        *ventry, x_streams, h_norm, h_out, post_weights, stream);
                }
                ++ventry->seen_count;
            }
        }

        // 4. 在 GPU 草稿发射前复位就绪计数并启动流式 Engram 后台预取（锚点与每槽草稿全程与 GPU 草稿并行），
        //    异常退出时通过自动守卫调用 cancel_streaming() 确保后台线程永不挂起。
        struct StreamingCancelGuard {
            Hy41EngramPipeline* pipe = nullptr;
            bool active = false;
            ~StreamingCancelGuard() noexcept {
                if (active && pipe != nullptr) {
                    pipe->cancel_streaming();
                }
            }
        } streaming_guard{engram_pipeline.get(), false};

        if (use_engram) {
            __atomic_store_n(mapped_draft_ready_slot_host, 0, __ATOMIC_RELEASE);
            engram_tokens_host.resize(static_cast<size_t>(B));
            engram_start_pos_host.resize(static_cast<size_t>(B));
            engram_prev1_host.resize(static_cast<size_t>(B));
            engram_prev2_host.resize(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                const auto& it = items[static_cast<size_t>(b)];
                engram_tokens_host[static_cast<size_t>(b)] = it.anchor_token_id;
                engram_start_pos_host[static_cast<size_t>(b)] = it.start_pos;
                engram_prev1_host[static_cast<size_t>(b)] = it.prev_token_1;
                engram_prev2_host[static_cast<size_t>(b)] = it.prev_token_2;
            }
            Hy41EngramDfly2StreamingDesc sdesc{};
            sdesc.mapped_draft_tokens = mapped_draft_tokens_host;
            sdesc.mapped_draft_counts = nullptr; // GPU 对提前停止/超出 want_drafts 的槽位已直接写 -1
            sdesc.mapped_draft_ready_slot = mapped_draft_ready_slot_host;
            sdesc.num_draft_slots = S;
            sdesc.draft_stride = S;
            sdesc.ready_slot_base = 0;
            sdesc.poll_timeout_ms = 5000u;
            engram_pipeline->submit_dfly2_streaming(
                weights.engram_tables(),
                weights.engram_lookup_table(),
                engram_tokens_host,
                engram_start_pos_host,
                engram_prev1_host,
                engram_prev2_host,
                sdesc);
            streaming_guard.active = true;
        }

        // 5. 发射 5 层 DFly2.1 GPU 草稿（优先命中草稿图，否则走动态批量路径）。
        if (dentry != nullptr && dentry->captured) {
            Q4_CHECK(cudaGraphLaunch(dentry->exec, stream));
        } else {
            OptionalStageScope df_draft(
                stage_profiler, prof_on, Hy41StageProfileId::Dfly2Draft, stream);
            emit_dfly2_draft_body(B, S, std::max(max_seq_len, 1), all_greedy, stream);
        }

        // 6. 紧接草稿无缝发射 5 段主模型校验（零 draft_d2h_event 阻塞等待，Seg0..4 与 Engram 0..3 全重叠）。
        const bool use_verify_graph = (ventry != nullptr && ventry->captured);
        if (use_verify_graph) {
            Q4_CHECK(cudaGraphLaunch(ventry->seg_execs[0], stream));
            for (size_t eslot = 0u; eslot < Hy41Config::kNumEngramLayers; ++eslot) {
                if (use_engram) {
                    engram_pipeline->wait_slot_host(eslot);
                    Q4_CHECK(cudaMemcpyAsync(
                        dev_engram_graph_bf16[eslot].data(),
                        engram_pipeline->slot_host_bf16(eslot),
                        static_cast<size_t>(M) * Hy41Config::kEngramEmbedDim * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice, engram_copy_stream.get()));
                    Q4_CHECK(cudaMemcpyAsync(
                        dev_engram_graph_mask[eslot].data(),
                        engram_pipeline->slot_host_mask(eslot),
                        static_cast<size_t>(M) * sizeof(uint8_t),
                        cudaMemcpyHostToDevice, engram_copy_stream.get()));
                    Q4_CHECK(cudaEventRecord(engram_graph_events[eslot].get(),
                                             engram_copy_stream.get()));
                    Q4_CHECK(cudaStreamWaitEvent(stream, engram_graph_events[eslot].get(), 0u));
                }
                Q4_CHECK(cudaGraphLaunch(ventry->seg_execs[eslot + 1u], stream));
            }
            if (max_groups > 511) {
                step_indexpool_rounds =
                    Hy41Config::kNumSparseLayers *
                    hy41_plan_indexpool_scores_workspace(
                        static_cast<size_t>(M),
                        static_cast<size_t>(hy41_decode_bucket_max_groups(idx_bucket)),
                        kHy41DefaultIndexPoolScoreCapBytes).num_rounds;
            }
        } else {
            const int seq_bound = std::max(max_seq_len, 1);
            emit_dfly2_verify_segment(
                0, B, S, seq_bound, max_groups, verify_head_mode,
                x_streams, h_norm, h_out, post_weights,
                nullptr, nullptr, stream, prof_on, &step_indexpool_rounds);
            for (size_t eslot = 0u; eslot < Hy41Config::kNumEngramLayers; ++eslot) {
                const __nv_bfloat16* eng_bf16 = nullptr;
                const uint8_t* eng_mask = nullptr;
                if (use_engram) {
                    Hy41EngramSlotView ev{};
                    if (prof_on) {
                        const auto tw0 = std::chrono::steady_clock::now();
                        ev = engram_pipeline->wait_and_h2d_async(
                            eslot, stream, engram_copy_stream.get());
                        const double wait_us = std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - tw0).count();
                        record_cpu_wait_us(Hy41StageProfileId::EngramCpuWait, wait_us);
                    } else {
                        ev = engram_pipeline->wait_and_h2d_async(
                            eslot, stream, engram_copy_stream.get());
                    }
                    eng_bf16 = ev.device_bf16;
                    eng_mask = ev.device_mask;
                }
                emit_dfly2_verify_segment(
                    static_cast<int>(eslot + 1u), B, S, seq_bound, max_groups, verify_head_mode,
                    x_streams, h_norm, h_out, post_weights,
                    eng_bf16, eng_mask, stream, prof_on, &step_indexpool_rounds);
            }
        }
        streaming_guard.active = false;

        // 7. 步尾仅一次紧凑锁页 D2H（verify_out + draft_counts）+ 单次流同步！
        Q4_CHECK(cudaMemcpyAsync(
            host_dfly2_verify_out.data(), dev_dfly2_verify_out.data(),
            static_cast<size_t>(B) * sizeof(Dfly2VerifyDeviceOutput),
            cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaMemcpyAsync(
            host_dfly2_draft_counts.data(), dev_dfly2_draft_counts.data(),
            static_cast<size_t>(B) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, stream));
        sync_stream_profiled(stream, prof_on);
        last_indexpool_score_rounds = step_indexpool_rounds;
        last_scratch_peak_bytes = arena->peak();
        flush_stage_profile_step(stream, prof_on);

        outcomes.resize(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            const Dfly2VerifyDeviceOutput& vo = host_dfly2_verify_out.data()[b];
            const int max_w = static_cast<int>(eff_wants[static_cast<size_t>(b)]);
            const int dcnt = std::clamp<int>(host_dfly2_draft_counts.data()[b], 0, max_w);
            auto& out = outcomes[static_cast<size_t>(b)];
            out = Hy41Engine::Dfly2StepOutcome{};
            out.drafted = static_cast<size_t>(dcnt);
            out.accepted = static_cast<size_t>(std::clamp<int>(vo.accepted_drafts, 0, max_w));
            out.verify.accepted_drafts = out.accepted;
            out.verify.emitted_count = static_cast<size_t>(
                std::clamp<int>(vo.emitted_count, 1, max_w + 1));
            out.verify.next_token = vo.next_token;
            for (size_t i = 0u; i < out.verify.emitted_count; ++i) {
                out.verify.emitted_tokens[i] = vo.emitted_tokens[i];
            }
        }
    }

    // ------------------------------------------------------------------------
    // 单序列 DFly2.1 投机解码入口（无惩罚走零同步 GPU 流水线，带惩罚走 CPU FP64 无损校验）
    // ------------------------------------------------------------------------
    Hy41Engine::Dfly2StepOutcome step_dfly2_speculative_impl(
        int32_t swa_slot,
        std::span<const PageId> page_table,
        int32_t anchor_token_id,
        int32_t start_pos,
        int32_t rope_delta,
        int32_t prev_token_1,
        int32_t prev_token_2,
        const SamplingConfig& sampling,
        bool penalties_active,
        std::span<const int32_t> penalty_prompt_ids,
        std::span<const int32_t> penalty_output_ids,
        std::span<const double> draft_uniforms,
        std::span<const double> verify_u_accept,
        std::span<const double> verify_u_sample,
        size_t max_draft_slots,
        cudaStream_t stream) {
        if (!weights.has_dfly2()) {
            throw std::runtime_error("Hy41Engine: DFly2.1 weights are not loaded");
        }
        if (stream == nullptr) stream = primary_stream.get();

        const size_t num_slots =
            std::clamp<size_t>(max_draft_slots, 1u, Hy41Config::kDflyNumDraftSlots);

        // 无惩罚路径（涵盖贪心与随机 top_k / top_p / min_p）：直接走零同步 GPU 流水线。
        if (!penalties_active) {
            Hy41Dfly2BatchItem item{};
            item.swa_slot = swa_slot;
            item.page_table = page_table;
            item.anchor_token_id = anchor_token_id;
            item.start_pos = start_pos;
            item.rope_delta = rope_delta;
            item.prev_token_1 = prev_token_1;
            item.prev_token_2 = prev_token_2;
            item.want_drafts = static_cast<uint8_t>(num_slots);
            item.sampling = sampling;
            for (size_t i = 0u; i < std::min(num_slots, draft_uniforms.size()); ++i) {
                item.draft_uniforms[i] = draft_uniforms[i];
            }
            for (size_t i = 0u; i < std::min(num_slots, verify_u_accept.size()); ++i) {
                item.verify_u_accept[i] = verify_u_accept[i];
            }
            for (size_t i = 0u; i < std::min(num_slots + 1u, verify_u_sample.size()); ++i) {
                item.verify_u_sample[i] = verify_u_sample[i];
            }
            std::vector<Hy41Engine::Dfly2StepOutcome> outcomes;
            step_dfly2_speculative_batch_impl(
                std::span<const Hy41Dfly2BatchItem>(&item, 1u), num_slots, outcomes, stream);
            return outcomes.empty() ? Hy41Engine::Dfly2StepOutcome{} : outcomes[0];
        }

        // 带 repetition/frequency/presence 惩罚路径：保留精确 CPU FP64 无损分块校验。
        blas.bind(stream);
        std::memcpy(host_page_table.data(), page_table.data(),
                    page_table.size() * sizeof(int32_t));
        Q4_CHECK(cudaMemcpyAsync(dev_page_table.data(), host_page_table.data(),
                                 page_table.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));

        Dfly2SharedLayerKvDeviceView shared_kv[Hy41Config::kDflyNumLayers]{};
        for (size_t i = 0; i < Hy41Config::kDflyNumLayers; ++i) {
            const int sparse_idx =
                Hy41Config::sparse_slot_for_layer(Hy41Config::kDflyTargetLayers[i]);
            shared_kv[i].kv_cache = make_sparse_kv_view(sparse_idx, dev_page_table.data(), start_pos);
            shared_kv[i].sparse_indices = slot_dfly_indices_row(swa_slot, i, 0u);
            shared_kv[i].num_sparse_indices = static_cast<int>(Hy41Config::kIndexerCandidateTopK);
        }

        const Hy41PositionIds3D draft_pos =
            compute_hy41_decode_position_ids(start_pos, num_slots, rope_delta);
        Dfly2RuntimeConfig rcfg{};
        rcfg.num_draft_slots = num_slots;
        rcfg.confidence_threshold = cfg.dfly2_confidence_threshold;
        rcfg.min_draft_tokens = 1u;
        rcfg.enable_logit_correction = true;
        rcfg.enable_confidence_head = true;

        SamplingConfig draft_scfg = normalize_sampling_config(sampling);
        draft_scfg.repetition_penalty = 1.0f;
        draft_scfg.frequency_penalty = 0.0f;
        draft_scfg.presence_penalty = 0.0f;

        const bool prof_on = stage_profile_enabled.load(std::memory_order_acquire);
        if (arena->used() == 0u) {
            arena->reset_peak();
        }
        Dfly2DraftOutput draft_out{};
        {
            OptionalStageScope df_draft(
                stage_profiler, prof_on, Hy41StageProfileId::Dfly2Draft, stream);
            draft_out = dfly2_runner.draft(
                blas.get(), weights.dfly2(), weights.embed_tokens(), shared_kv,
                anchor_token_id, slot_hidden_row(swa_slot, 0u),
                draft_pos.pos_t, draft_pos.pos_h, draft_pos.pos_w,
                rcfg, draft_scfg, draft_uniforms, stream);
        }

        const size_t k = std::min<size_t>(draft_out.count, num_slots);
        std::vector<int32_t> verify_tokens;
        verify_tokens.reserve(k + 1u);
        verify_tokens.push_back(anchor_token_id);
        for (size_t i = 0; i < k; ++i) {
            verify_tokens.push_back(draft_out.tokens[i]);
        }

        const Hy41PositionIds3D verify_pos =
            compute_hy41_decode_position_ids(start_pos, verify_tokens.size(), rope_delta);

        Hy41SequenceForwardInput fin{};
        fin.token_ids = verify_tokens;
        fin.pos_t = verify_pos.pos_t;
        fin.pos_h = verify_pos.pos_h;
        fin.pos_w = verify_pos.pos_w;
        fin.start_pos = start_pos;
        fin.prev_token_1 = prev_token_1;
        fin.prev_token_2 = prev_token_2;
        fin.swa_slot = swa_slot;
        fin.page_table = page_table;
        fin.emit_all_tokens = true;
        fin.skip_lm_head = false;
        fin.sampling = sampling;
        fin.penalty_prompt_ids = penalty_prompt_ids;
        fin.penalty_output_ids = penalty_output_ids;

        const SamplingConfig norm_scfg = normalize_sampling_config(sampling);
        Hy41Engine::Dfly2StepOutcome outcome{};
        outcome.drafted = k;

        {
            auto vscope = arena->scope();
            __nv_bfloat16* verify_logits = arena->alloc<__nv_bfloat16>(
                (k + 1u) * Hy41Config::kVocabSize);
            forward_sequence_impl(fin, verify_logits, nullptr, stream, /*flush_profiler=*/false);
            const std::span<const int32_t> draft_span(draft_out.tokens.data(), k);
            {
                OptionalStageScope df_verify(
                    stage_profiler, prof_on, Hy41StageProfileId::Dfly2Verify, stream);
                outcome.verify = dfly2_runner.verify(
                    verify_logits, draft_span, norm_scfg, verify_u_accept, verify_u_sample,
                    static_cast<int>(Hy41Config::kVocabSize), stream,
                    penalty_prompt_ids, penalty_output_ids);
            }
            outcome.accepted = outcome.verify.accepted_drafts;
        }

        const size_t acc_row = outcome.accepted;
        if (acc_row > 0u) {
            OptionalStageScope df_shift(
                stage_profiler, prof_on, Hy41StageProfileId::Dfly2Verify, stream);
            Q4_CHECK(cudaMemcpyAsync(
                slot_hidden_row(swa_slot, 0u),
                slot_hidden_row(swa_slot, acc_row),
                Hy41Config::kHiddenSize * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream));
            for (size_t i = 0; i < Hy41Config::kDflyNumLayers; ++i) {
                Q4_CHECK(cudaMemcpyAsync(
                    slot_dfly_indices_row(swa_slot, i, 0u),
                    slot_dfly_indices_row(swa_slot, i, acc_row),
                    Hy41Config::kIndexerCandidateTopK * sizeof(int32_t),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
        flush_stage_profile_step(stream, prof_on);
        return outcome;
    }

    void copy_kv_page_async_impl(PageId dst_page,
                                 PageId src_page,
                                 size_t valid_tokens,
                                 cudaStream_t stream) {
        if (dst_page == src_page || dst_page < 0 || src_page < 0) return;
        if (stream == nullptr) stream = primary_stream.get();
        const size_t toks = std::min<size_t>(valid_tokens, kHy41PageTokens);
        if (toks == 0u) return;

        auto launch_copy = [&](const void* base_src, void* base_dst,
                               size_t layer_stride_b, size_t page_stride_b, size_t copy_b,
                               int n_layers) {
            if (copy_b == 0u) return;
            dim3 grid(static_cast<unsigned int>((copy_b + 255u) / 256u),
                      static_cast<unsigned int>(n_layers));
            hy41_copy_strided_bytes_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(base_src),
                static_cast<uint8_t*>(base_dst),
                layer_stride_b,
                static_cast<size_t>(src_page) * page_stride_b,
                static_cast<size_t>(dst_page) * page_stride_b,
                copy_b, n_layers);
            Q4_CHECK_CUDA_LAUNCH();
        };

        const size_t slots_per_layer = plan.max_kv_pages * kHy41PageTokens;
        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            const size_t tok_b = Hy41Config::kKvCompressedDim * sizeof(__nv_bfloat16);
            launch_copy(sparse_kv_bf16.data(), sparse_kv_bf16.data(),
                        slots_per_layer * tok_b, kHy41PageTokens * tok_b, toks * tok_b,
                        static_cast<int>(Hy41Config::kNumSparseLayers));
        } else {
            launch_copy(sparse_kv_fp8_latent.data(), sparse_kv_fp8_latent.data(),
                        slots_per_layer * Hy41Config::kKvLoraRank,
                        kHy41PageTokens * Hy41Config::kKvLoraRank,
                        toks * Hy41Config::kKvLoraRank,
                        static_cast<int>(Hy41Config::kNumSparseLayers));
            const size_t sc_tok_b = static_cast<size_t>(kMlaKvFp8ScaleGroups) * sizeof(float);
            launch_copy(sparse_kv_fp8_scales.data(), sparse_kv_fp8_scales.data(),
                        slots_per_layer * sc_tok_b, kHy41PageTokens * sc_tok_b, toks * sc_tok_b,
                        static_cast<int>(Hy41Config::kNumSparseLayers));
            const size_t rp_tok_b = Hy41Config::kQkRopeHeadDim * sizeof(__nv_bfloat16);
            launch_copy(sparse_kv_fp8_rope.data(), sparse_kv_fp8_rope.data(),
                        slots_per_layer * rp_tok_b, kHy41PageTokens * rp_tok_b, toks * rp_tok_b,
                        static_cast<int>(Hy41Config::kNumSparseLayers));
        }

        const size_t groups = toks / Hy41Config::kIndexerCompressRatio;
        const size_t g_b = Hy41Config::kIndexerHeadDim * sizeof(__nv_bfloat16);
        launch_copy(indexpool_group_keys.data(), indexpool_group_keys.data(),
                    plan.max_kv_pages * kHy41GroupsPerPage * g_b,
                    kHy41GroupsPerPage * g_b, groups * g_b,
                    static_cast<int>(Hy41Config::kNumSparseLayers));
    }

    void copy_swa_slot_async_impl(int32_t dst_slot, int32_t src_slot, cudaStream_t stream) {
        if (dst_slot == src_slot || dst_slot < 0 || src_slot < 0) return;
        if (stream == nullptr) stream = primary_stream.get();
        auto launch_copy = [&](const void* base_src, void* base_dst,
                               size_t layer_stride_b, size_t slot_stride_b, int n_layers) {
            dim3 grid(static_cast<unsigned int>((slot_stride_b + 255u) / 256u),
                      static_cast<unsigned int>(n_layers));
            hy41_copy_strided_bytes_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(base_src),
                static_cast<uint8_t*>(base_dst),
                layer_stride_b,
                static_cast<size_t>(src_slot) * slot_stride_b,
                static_cast<size_t>(dst_slot) * slot_stride_b,
                slot_stride_b, n_layers);
            Q4_CHECK_CUDA_LAUNCH();
        };
        const size_t slots_per_layer = plan.max_swa_slots * kHy41SwaRingCapacity;
        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            const size_t tok_b = Hy41Config::kKvCompressedDim * sizeof(__nv_bfloat16);
            launch_copy(swa_kv_bf16.data(), swa_kv_bf16.data(),
                        slots_per_layer * tok_b, kHy41SwaRingCapacity * tok_b,
                        static_cast<int>(Hy41Config::kNumSwaLayers));
        } else {
            launch_copy(swa_kv_fp8_latent.data(), swa_kv_fp8_latent.data(),
                        slots_per_layer * Hy41Config::kKvLoraRank,
                        kHy41SwaRingCapacity * Hy41Config::kKvLoraRank,
                        static_cast<int>(Hy41Config::kNumSwaLayers));
            const size_t sc_tok_b = static_cast<size_t>(kMlaKvFp8ScaleGroups) * sizeof(float);
            launch_copy(swa_kv_fp8_scales.data(), swa_kv_fp8_scales.data(),
                        slots_per_layer * sc_tok_b, kHy41SwaRingCapacity * sc_tok_b,
                        static_cast<int>(Hy41Config::kNumSwaLayers));
            const size_t rp_tok_b = Hy41Config::kQkRopeHeadDim * sizeof(__nv_bfloat16);
            launch_copy(swa_kv_fp8_rope.data(), swa_kv_fp8_rope.data(),
                        slots_per_layer * rp_tok_b, kHy41SwaRingCapacity * rp_tok_b,
                        static_cast<int>(Hy41Config::kNumSwaLayers));
        }
        const size_t recent_slot_b = Hy41Config::kNumSparseLayers * kHy41RecentTokenKeyRing *
                                     Hy41Config::kIndexerHeadDim * sizeof(__nv_bfloat16);
        Q4_CHECK(cudaMemcpyAsync(
            reinterpret_cast<uint8_t*>(recent_token_keys.data()) +
                static_cast<size_t>(dst_slot) * recent_slot_b,
            reinterpret_cast<const uint8_t*>(recent_token_keys.data()) +
                static_cast<size_t>(src_slot) * recent_slot_b,
            recent_slot_b, cudaMemcpyDeviceToDevice, stream));
        slot_pos_history[static_cast<size_t>(dst_slot)] =
            slot_pos_history[static_cast<size_t>(src_slot)];
    }

    bool transfer_kv_page_host(PageId page,
                               size_t valid_tokens,
                               void* host_ptr,
                               size_t host_bytes,
                               bool to_host) {
        if (page < 0 || static_cast<size_t>(page) >= plan.max_kv_pages || host_ptr == nullptr) {
            return false;
        }
        const size_t toks = std::min<size_t>(valid_tokens, kHy41PageTokens);
        const size_t need = hy41_serialized_kv_page_bytes(cfg.kv_dtype, toks);
        if (host_bytes < need) return false;
        if (need == 0u) return true;

        cudaStream_t ts = transfer_stream.get();
        const cudaMemcpyKind kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        uint8_t* h_cursor = static_cast<uint8_t*>(host_ptr);
        const size_t slots_per_layer = plan.max_kv_pages * kHy41PageTokens;

        auto xfer_layers = [&](void* dev_base, size_t layer_stride_b, size_t page_stride_b,
                               size_t chunk_b, size_t n_layers) {
            for (size_t l = 0; l < n_layers; ++l) {
                uint8_t* d_ptr = static_cast<uint8_t*>(dev_base) +
                                 l * layer_stride_b + static_cast<size_t>(page) * page_stride_b;
                if (to_host) {
                    Q4_CHECK(cudaMemcpyAsync(h_cursor, d_ptr, chunk_b, kind, ts));
                } else {
                    Q4_CHECK(cudaMemcpyAsync(d_ptr, h_cursor, chunk_b, kind, ts));
                }
                h_cursor += chunk_b;
            }
        };

        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            const size_t tok_b = Hy41Config::kKvCompressedDim * sizeof(__nv_bfloat16);
            xfer_layers(sparse_kv_bf16.data(), slots_per_layer * tok_b,
                        kHy41PageTokens * tok_b, toks * tok_b, Hy41Config::kNumSparseLayers);
        } else {
            xfer_layers(sparse_kv_fp8_latent.data(), slots_per_layer * Hy41Config::kKvLoraRank,
                        kHy41PageTokens * Hy41Config::kKvLoraRank,
                        toks * Hy41Config::kKvLoraRank, Hy41Config::kNumSparseLayers);
            const size_t sc_b = static_cast<size_t>(kMlaKvFp8ScaleGroups) * sizeof(float);
            xfer_layers(sparse_kv_fp8_scales.data(), slots_per_layer * sc_b,
                        kHy41PageTokens * sc_b, toks * sc_b, Hy41Config::kNumSparseLayers);
            const size_t rp_b = Hy41Config::kQkRopeHeadDim * sizeof(__nv_bfloat16);
            xfer_layers(sparse_kv_fp8_rope.data(), slots_per_layer * rp_b,
                        kHy41PageTokens * rp_b, toks * rp_b, Hy41Config::kNumSparseLayers);
        }
        const size_t complete_groups = toks / Hy41Config::kIndexerCompressRatio;
        const size_t g_b = Hy41Config::kIndexerHeadDim * sizeof(__nv_bfloat16);
        if (complete_groups > 0u) {
            xfer_layers(indexpool_group_keys.data(),
                        plan.max_kv_pages * kHy41GroupsPerPage * g_b,
                        kHy41GroupsPerPage * g_b,
                        complete_groups * g_b, Hy41Config::kNumSparseLayers);
        }
        Q4_CHECK(cudaStreamSynchronize(ts));
        return true;
    }

    bool transfer_swa_slot_host(int32_t swa_slot,
                                size_t committed_pos,
                                void* host_ptr,
                                size_t host_bytes,
                                bool to_host) {
        if (swa_slot < 0 || static_cast<size_t>(swa_slot) >= plan.max_swa_slots ||
            host_ptr == nullptr) {
            return false;
        }
        const size_t win = std::min<size_t>(committed_pos, Hy41Config::kSwaWindowSize);
        const size_t need = hy41_serialized_swa_slot_bytes(cfg.kv_dtype, committed_pos);
        if (host_bytes < need) return false;
        if (need == 0u) return true;

        cudaStream_t ts = transfer_stream.get();
        const cudaMemcpyKind kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        uint8_t* h_cursor = static_cast<uint8_t*>(host_ptr);
        const size_t start_pos = committed_pos - win;
        const size_t ring_start = start_pos % kHy41SwaRingCapacity;
        const size_t first_len = std::min<size_t>(win, kHy41SwaRingCapacity - ring_start);
        const size_t second_len = win - first_len;
        const size_t slots_per_layer = plan.max_swa_slots * kHy41SwaRingCapacity;

        auto xfer_ring = [&](void* dev_base, size_t tok_b) {
            const size_t layer_stride = slots_per_layer * tok_b;
            const size_t slot_off = static_cast<size_t>(swa_slot) * kHy41SwaRingCapacity * tok_b;
            for (size_t l = 0; l < Hy41Config::kNumSwaLayers; ++l) {
                uint8_t* base = static_cast<uint8_t*>(dev_base) + l * layer_stride + slot_off;
                if (first_len > 0u) {
                    if (to_host) {
                        Q4_CHECK(cudaMemcpyAsync(h_cursor, base + ring_start * tok_b,
                                                 first_len * tok_b, kind, ts));
                    } else {
                        Q4_CHECK(cudaMemcpyAsync(base + ring_start * tok_b, h_cursor,
                                                 first_len * tok_b, kind, ts));
                    }
                    h_cursor += first_len * tok_b;
                }
                if (second_len > 0u) {
                    if (to_host) {
                        Q4_CHECK(cudaMemcpyAsync(h_cursor, base, second_len * tok_b, kind, ts));
                    } else {
                        Q4_CHECK(cudaMemcpyAsync(base, h_cursor, second_len * tok_b, kind, ts));
                    }
                    h_cursor += second_len * tok_b;
                }
            }
        };

        if (cfg.kv_dtype == Hy41KvDtype::Bf16) {
            xfer_ring(swa_kv_bf16.data(), Hy41Config::kKvCompressedDim * sizeof(__nv_bfloat16));
        } else {
            xfer_ring(swa_kv_fp8_latent.data(), Hy41Config::kKvLoraRank);
            xfer_ring(swa_kv_fp8_scales.data(), static_cast<size_t>(kMlaKvFp8ScaleGroups) * sizeof(float));
            xfer_ring(swa_kv_fp8_rope.data(), Hy41Config::kQkRopeHeadDim * sizeof(__nv_bfloat16));
        }
        Q4_CHECK(cudaStreamSynchronize(ts));
        return true;
    }
};

Hy41Engine::Hy41Engine(Hy41EngineConfig cfg)
    : impl_(std::make_unique<Impl>(weights_)) {
    impl_->initialize(std::move(cfg), &cold_start_);
}

void Hy41Engine::rebuild_runtime(Hy41EngineConfig cfg) {
    if (impl_) {
        Q4_CHECK(cudaStreamSynchronize(impl_->primary_stream.get()));
        Q4_CHECK(cudaStreamSynchronize(impl_->aux_stream.get()));
        Q4_CHECK(cudaStreamSynchronize(impl_->transfer_stream.get()));
        Q4_CHECK(cudaStreamSynchronize(impl_->engram_copy_stream.get()));
    }
    // Release all graphs and pools first so resizing never needs two full KV caches.
    // The weights and Engram tables stay resident even if a new allocation fails.
    impl_.reset();
    auto next = std::make_unique<Impl>(weights_);
    next->initialize(std::move(cfg), nullptr);
    impl_ = std::move(next);
}

void Hy41Engine::update_decode_options(const Hy41EngineConfig& cfg) {
    Q4_CHECK(cudaStreamSynchronize(impl_->primary_stream.get()));
    if (!cfg.enable_cuda_graph) impl_->destroy_decode_graphs();
    if (!cfg.enable_dfly2_graph || !cfg.enable_dfly2_spec ||
        cfg.dfly2_draft_slots != impl_->cfg.dfly2_draft_slots) {
        impl_->destroy_dfly2_graphs();
    }
    impl_->cfg = cfg;
    impl_->graph_enabled = cfg.enable_cuda_graph;
    impl_->dfly2_graph_enabled = cfg.enable_cuda_graph && cfg.enable_dfly2_graph;
}

Hy41Engine::~Hy41Engine() = default;

const Hy41EngineConfig& Hy41Engine::config() const noexcept { return impl_->cfg; }
const Hy41EngineMemoryPlan& Hy41Engine::memory_plan() const noexcept { return impl_->plan; }
const ColdStartProfile& Hy41Engine::cold_start_profile() const noexcept { return cold_start_; }
const Hy41Weights& Hy41Engine::weights() const noexcept { return impl_->weights; }
cudaStream_t Hy41Engine::primary_stream() const noexcept { return impl_->primary_stream.get(); }
bool Hy41Engine::has_vision() const noexcept { return impl_->weights.has_vision(); }
bool Hy41Engine::has_engram() const noexcept { return impl_->weights.has_engram(); }
bool Hy41Engine::has_dfly2() const noexcept { return impl_->weights.has_dfly2(); }

size_t Hy41Engine::encode_images(std::span<const MultimodalImageInput> images,
                                 CudaDeviceBuffer<__nv_bfloat16>& out_features,
                                 cudaStream_t stream) {
    return impl_->encode_images_impl(images, out_features, stream);
}

void Hy41Engine::forward_sequence(const Hy41SequenceForwardInput& in,
                                  __nv_bfloat16* logits_out,
                                  std::vector<int32_t>* out_token_ids,
                                  cudaStream_t stream) {
    impl_->forward_sequence_impl(in, logits_out, out_token_ids, stream);
}

void Hy41Engine::forward_prefill_batch(std::span<const Hy41SequenceForwardInput> items,
                                       std::vector<std::optional<int32_t>>& out_next_tokens,
                                       cudaStream_t stream) {
    impl_->forward_prefill_batch_impl(items, out_next_tokens, stream);
}

void Hy41Engine::forward_decode_batch(std::span<const Hy41DecodeBatchItem> items,
                                      std::vector<int32_t>& out_token_ids,
                                      cudaStream_t stream) {
    impl_->forward_decode_batch_impl(items, out_token_ids, stream);
}

Hy41Engine::Dfly2StepOutcome Hy41Engine::step_dfly2_speculative(
    int32_t swa_slot,
    std::span<const PageId> page_table,
    int32_t anchor_token_id,
    int32_t start_pos,
    int32_t rope_delta,
    int32_t prev_token_1,
    int32_t prev_token_2,
    const SamplingConfig& sampling,
    bool penalties_active,
    std::span<const int32_t> penalty_prompt_ids,
    std::span<const int32_t> penalty_output_ids,
    std::span<const double> draft_uniforms,
    std::span<const double> verify_u_accept,
    std::span<const double> verify_u_sample,
    size_t max_draft_slots,
    cudaStream_t stream) {
    return impl_->step_dfly2_speculative_impl(
        swa_slot, page_table, anchor_token_id, start_pos, rope_delta,
        prev_token_1, prev_token_2, sampling, penalties_active,
        penalty_prompt_ids, penalty_output_ids, draft_uniforms,
        verify_u_accept, verify_u_sample, max_draft_slots, stream);
}

void Hy41Engine::step_dfly2_speculative_batch(
    std::span<const Hy41Dfly2BatchItem> items,
    size_t max_draft_slots,
    std::vector<Dfly2StepOutcome>& outcomes,
    cudaStream_t stream) {
    impl_->step_dfly2_speculative_batch_impl(items, max_draft_slots, outcomes, stream);
}

void Hy41Engine::copy_kv_page_async(PageId dst_page,
                                    PageId src_page,
                                    size_t valid_tokens,
                                    cudaStream_t stream) {
    impl_->copy_kv_page_async_impl(dst_page, src_page, valid_tokens, stream);
}

void Hy41Engine::copy_swa_slot_async(int32_t dst_slot, int32_t src_slot, cudaStream_t stream) {
    impl_->copy_swa_slot_async_impl(dst_slot, src_slot, stream);
}

size_t Hy41Engine::serialized_kv_page_bytes(size_t valid_tokens) const noexcept {
    return hy41_serialized_kv_page_bytes(impl_->cfg.kv_dtype, valid_tokens);
}

size_t Hy41Engine::serialized_swa_slot_bytes(size_t committed_pos) const noexcept {
    return hy41_serialized_swa_slot_bytes(impl_->cfg.kv_dtype, committed_pos);
}

bool Hy41Engine::export_kv_page_to_host(PageId page,
                                        size_t valid_tokens,
                                        void* host_dst,
                                        size_t dst_bytes) {
    return impl_->transfer_kv_page_host(page, valid_tokens, host_dst, dst_bytes, /*to_host=*/true);
}

bool Hy41Engine::import_kv_page_from_host(PageId page,
                                          size_t valid_tokens,
                                          const void* host_src,
                                          size_t src_bytes) {
    return impl_->transfer_kv_page_host(page, valid_tokens, const_cast<void*>(host_src),
                                        src_bytes, /*to_host=*/false);
}

bool Hy41Engine::export_swa_slot_to_host(int32_t swa_slot,
                                         size_t committed_pos,
                                         void* host_dst,
                                         size_t dst_bytes) {
    return impl_->transfer_swa_slot_host(swa_slot, committed_pos, host_dst, dst_bytes, /*to_host=*/true);
}

bool Hy41Engine::import_swa_slot_from_host(int32_t swa_slot,
                                           size_t committed_pos,
                                           const void* host_src,
                                           size_t src_bytes) {
    return impl_->transfer_swa_slot_host(swa_slot, committed_pos, const_cast<void*>(host_src),
                                         src_bytes, /*to_host=*/false);
}

void Hy41Engine::set_stage_profile_enabled(bool enabled) {
    std::lock_guard<std::mutex> lock(impl_->stage_profile_mu_);
    impl_->cfg.enable_stage_profile = enabled;
    impl_->stage_profile_enabled.store(enabled, std::memory_order_release);
    impl_->stage_profiler.set_enabled(enabled);
}

void Hy41Engine::reset_stage_profile() {
    std::lock_guard<std::mutex> lock(impl_->stage_profile_mu_);
    impl_->stage_profiler.reset();
    impl_->cpu_engram_wait_entry = StageTimingEntry{
        hy41_stage_profile_name(Hy41StageProfileId::EngramCpuWait)};
    impl_->cpu_host_sync_entry = StageTimingEntry{
        hy41_stage_profile_name(Hy41StageProfileId::HostSync)};
}

Hy41StageProfileReport Hy41Engine::stage_profile_report() const {
    std::lock_guard<std::mutex> lock(impl_->stage_profile_mu_);
    Hy41StageProfileReport rep = impl_->stage_profiler.report();
    rep.stages[static_cast<size_t>(Hy41StageProfileId::EngramCpuWait)] =
        impl_->cpu_engram_wait_entry;
    rep.stages[static_cast<size_t>(Hy41StageProfileId::EngramCpuWait)].name =
        hy41_stage_profile_name(Hy41StageProfileId::EngramCpuWait);
    rep.stages[static_cast<size_t>(Hy41StageProfileId::HostSync)] =
        impl_->cpu_host_sync_entry;
    rep.stages[static_cast<size_t>(Hy41StageProfileId::HostSync)].name =
        hy41_stage_profile_name(Hy41StageProfileId::HostSync);
    return rep;
}

size_t Hy41Engine::last_indexpool_score_rounds() const noexcept {
    return impl_->last_indexpool_score_rounds;
}

size_t Hy41Engine::last_scratch_peak_bytes() const noexcept {
    return impl_->last_scratch_peak_bytes;
}

#endif // defined(__CUDACC__)

} // namespace q4::engine::hy41
