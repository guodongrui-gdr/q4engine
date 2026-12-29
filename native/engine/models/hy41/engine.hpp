#pragma once

#include "engine/core/app_backend.hpp"
#include "engine/core/arena.hpp"
#include "engine/core/fast_loader.hpp"
#include "engine/core/model_spec.hpp"
#include "engine/core/session.hpp"
#include "engine/core/stage_profiler.hpp"
#include "engine/models/hy41/config.hpp"
#include "engine/models/hy41/dfly2.hpp"
#include "engine/models/hy41/engram.hpp"
#include "engine/models/hy41/fp8_linear.hpp"
#include "engine/models/hy41/ihc.hpp"
#include "engine/models/hy41/mla_attn.hpp"
#include "engine/models/hy41/moe.hpp"
#include "engine/models/hy41/vision.hpp"
#include "engine/models/hy41/weights.hpp"
#include "engine/ops/sampler.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "engine/core/cuda_raii.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace q4::engine { class Hy41EngineBackend; }
#endif

namespace q4::engine::hy41 {

// ============================================================================
// Hy4.1-flash-INT4 分页 KV Cache 与滑窗缓存几何常量
// ============================================================================
inline constexpr size_t kHy41PageTokens = 256;
inline constexpr size_t kHy41GroupsPerPage = kHy41PageTokens / Hy41Config::kIndexerCompressRatio; // 64
inline constexpr size_t kHy41MaxPagesPerSeq =
    (Hy41Config::kMaxContextTokens + kHy41PageTokens - 1u) / kHy41PageTokens; // 4096

// 30 层 SWA-512 滑窗注意力使用每槽 8 页（2048 token）物理环形页池：
// 只要单次预填充或校验分块 <= 1536 token（2048 - 512），就绝不会覆盖当前 512 窗口仍需读取的历史槽位。
inline constexpr size_t kHy41SwaRingPages = 8;
inline constexpr size_t kHy41SwaRingCapacity = kHy41SwaRingPages * kHy41PageTokens; // 2048
inline constexpr size_t kHy41SafePrefillChunk = kHy41SwaRingCapacity - Hy41Config::kSwaWindowSize; // 1536
inline constexpr size_t kHy41RecentTokenKeyRing = 16; // 每槽保留最近 16 个 token 键，支持投机回滚零重算
inline constexpr size_t kHy41MaxDecodeBatch = 32;

// 单 token 压缩 KV 字节数：
// - BF16：576 * 2 = 1152 B（512 维压缩潜变量 + 64 维 RoPE 键）
// - FP8：512 * 1 + 4 * 4 + 64 * 2 = 656 B（512 维 FP8 + 4 个 FP32 分组缩放 + 64 维 BF16 RoPE 键）
inline constexpr size_t kHy41KvTokenBf16Bytes = Hy41Config::kKvCompressedDim * 2u; // 1152 B
inline constexpr size_t kHy41KvTokenFp8Bytes =
    Hy41Config::kKvLoraRank * sizeof(uint8_t) +
    static_cast<size_t>(kMlaKvFp8ScaleGroups) * sizeof(float) +
    Hy41Config::kQkRopeHeadDim * 2u; // 656 B

inline constexpr size_t kHy41SparseKvBf16PageBytes =
    Hy41Config::kNumSparseLayers * kHy41PageTokens * kHy41KvTokenBf16Bytes; // 3,538,944 B
inline constexpr size_t kHy41SparseKvFp8PageBytes =
    Hy41Config::kNumSparseLayers * kHy41PageTokens * kHy41KvTokenFp8Bytes;  // 2,015,232 B
inline constexpr size_t kHy41IndexPoolPageBytes =
    Hy41Config::kNumSparseLayers * kHy41GroupsPerPage * Hy41Config::kIndexerHeadDim * 2u; // 196,608 B

inline constexpr size_t kHy41SwaSlotBf16Bytes =
    Hy41Config::kNumSwaLayers * kHy41SwaRingCapacity * kHy41KvTokenBf16Bytes; // 70,778,880 B
inline constexpr size_t kHy41SwaSlotFp8Bytes =
    Hy41Config::kNumSwaLayers * kHy41SwaRingCapacity * kHy41KvTokenFp8Bytes;  // 40,304,640 B

inline constexpr size_t kHy41Sm120VramBytes = size_t{96} * (size_t{1} << 30);
inline constexpr size_t kHy41DefaultScratchBytes = size_t{640} << 20; // 640 MiB

inline constexpr const char* hy41_kv_dtype_name(Hy41KvDtype dt) noexcept {
    return dt == Hy41KvDtype::Fp8 ? "fp8" : "bf16";
}

inline constexpr size_t hy41_sparse_kv_page_bytes(Hy41KvDtype dt) noexcept {
    return dt == Hy41KvDtype::Fp8 ? kHy41SparseKvFp8PageBytes : kHy41SparseKvBf16PageBytes;
}

inline constexpr size_t hy41_total_kv_page_bytes(Hy41KvDtype dt) noexcept {
    return hy41_sparse_kv_page_bytes(dt) + kHy41IndexPoolPageBytes;
}

inline constexpr size_t hy41_swa_slot_bytes(Hy41KvDtype dt) noexcept {
    return dt == Hy41KvDtype::Fp8 ? kHy41SwaSlotFp8Bytes : kHy41SwaSlotBf16Bytes;
}

inline constexpr size_t hy41_serialized_kv_page_bytes(Hy41KvDtype dt,
                                                      size_t valid_tokens) noexcept {
    const size_t toks = valid_tokens > kHy41PageTokens ? kHy41PageTokens : valid_tokens;
    if (toks == 0u) return 0u;
    const size_t kv_bytes =
        Hy41Config::kNumSparseLayers * toks *
        (dt == Hy41KvDtype::Fp8 ? kHy41KvTokenFp8Bytes : kHy41KvTokenBf16Bytes);
    const size_t complete_groups = toks / Hy41Config::kIndexerCompressRatio;
    const size_t idx_bytes =
        Hy41Config::kNumSparseLayers * complete_groups * Hy41Config::kIndexerHeadDim * 2u;
    return kv_bytes + idx_bytes;
}

inline constexpr size_t hy41_serialized_swa_slot_bytes(Hy41KvDtype dt,
                                                       size_t committed_pos) noexcept {
    const size_t win = committed_pos < Hy41Config::kSwaWindowSize
                           ? committed_pos
                           : Hy41Config::kSwaWindowSize;
    return Hy41Config::kNumSwaLayers * win *
           (dt == Hy41KvDtype::Fp8 ? kHy41KvTokenFp8Bytes : kHy41KvTokenBf16Bytes);
}

// ============================================================================
// 引擎配置与纯 CPU 显存规划（Q4_CUDA=OFF 时亦可完整使用）
// ============================================================================

struct Hy41EngineConfig {
    std::string model_dir;
    size_t max_batch_size = 8;
    size_t max_batched_tokens = 1024;
    size_t max_kv_pages = 512;
    size_t max_swa_slots = 10; // max_batch_size + 2
    size_t scratch_bytes = 0;  // 0 表示自动按批大小规划临时显存池
    size_t prefill_indexpool_score_cap_bytes = 0; // 0 uses Q4_HY41_INDEXPOOL_SCORE_CAP_MIB if set, otherwise adaptive sizing (32 MiB up to 128K context, 128 MiB above 128K)
    Hy41KvDtype kv_dtype = Hy41KvDtype::Bf16;
    bool load_vision = true;
    bool load_dfly2 = true;
    bool load_engram = true;
    bool enable_dfly2_spec = true;
    size_t dfly2_draft_slots = Hy41Config::kDflyNumDraftSlots; // 1..7
    float dfly2_confidence_threshold = 0.0f;
    double gpu_memory_utilization = 0.0;
    bool max_kv_pages_explicit = false;
    size_t vram_capacity_bytes = kHy41Sm120VramBytes;
    uint64_t config_hash = 0;
    bool enable_stage_profile = false;
    bool enable_cuda_graph = true;
    bool enable_dfly2_graph = true;
    size_t engram_gather_threads = default_engram_gather_threads();
};

enum class Hy41StageProfileId : size_t {
    Vision = 0,
    Embed,
    Engram,
    Ihc,
    MlaAttn,
    IndexPool,
    IndexPoolScore,
    IndexPoolSelect,
    MlpMoe,
    LmHead,
    Dfly2Draft,
    Dfly2Verify,
    EngramCpuWait,
    HostSync,
    Count
};

const char* hy41_stage_profile_name(Hy41StageProfileId id) noexcept;
using Hy41StageProfileReport = BasicStageProfileReport<Hy41StageProfileId, &hy41_stage_profile_name>;

// CPU wait stages overlap GPU execution and are reported separately from GPU event totals.
inline constexpr uint64_t hy41_stage_profile_sub_stage_mask() noexcept {
    return (uint64_t{1} << static_cast<size_t>(Hy41StageProfileId::EngramCpuWait)) |
           (uint64_t{1} << static_cast<size_t>(Hy41StageProfileId::HostSync));
}

size_t compute_hy41_min_scratch_bytes(
    size_t max_tokens,
    size_t prefill_indexpool_score_cap_bytes = kHy41DefaultIndexPoolScoreCapBytes) noexcept;

struct Hy41EngineMemoryPlan {
    Hy41WeightBudget weights{};
    size_t weights_total_vram_bytes = 0;
    size_t engram_host_mmap_bytes = 0;
    size_t engram_host_ram_bytes = 0;

    Hy41KvDtype kv_dtype = Hy41KvDtype::Bf16;
    size_t max_kv_pages = 0;
    size_t kv_page_bytes = 0;
    size_t sparse_kv_pool_bytes = 0;
    size_t indexpool_keys_pool_bytes = 0;

    size_t max_swa_slots = 0;
    size_t swa_slot_bytes = 0;
    size_t swa_ring_pool_bytes = 0;
    size_t slot_meta_vram_bytes = 0;

    size_t prefill_indexpool_score_cap_bytes = kHy41DefaultIndexPoolScoreCapBytes;
    size_t min_scratch_bytes = 0;
    size_t scratch_arena_bytes = 0;
    size_t engram_staging_vram_bytes = 0;
    size_t dfly2_workspace_bytes = 0;

    size_t total_vram_bytes = 0;
    size_t vram_capacity_bytes = 0;
    int64_t headroom_bytes = 0;
    bool fits_vram = false;
};

Hy41EngineMemoryPlan plan_hy41_engine_memory(const Hy41EngineConfig& cfg) noexcept;

struct Hy41KvAutoSizeResult {
    bool ok = false;
    std::string error;
    size_t device_total_vram_bytes = 0;
    size_t device_free_vram_bytes = 0;
    size_t fixed_non_kv_bytes = 0;
    size_t per_page_bytes = 0;
    size_t resolved_max_kv_pages = 0;
    size_t kv_cache_bytes = 0;
    bool capped_by_explicit = false;
};

Hy41KvAutoSizeResult resolve_hy41_auto_kv_pages(
    const Hy41EngineConfig& cfg,
    size_t device_total_vram_bytes,
    size_t device_free_vram_bytes,
    double gpu_memory_utilization,
    bool explicit_kv_cap = false,
    size_t runtime_reserve_bytes = size_t{2} << 30);

struct Hy41DryRunStats {
    Hy41EngineMemoryPlan memory_plan{};
    size_t prompt_tokens = 0;
    size_t image_tokens = 0;
    size_t gen_tokens = 0;
    size_t prefill_steps = 0;
    size_t decode_steps = 0;
};

Hy41DryRunStats dry_run_hy41_step(const Hy41EngineConfig& cfg,
                                  std::span<const int32_t> prompt_ids,
                                  size_t image_tokens,
                                  size_t gen_tokens) noexcept;

// ============================================================================
// 前向输入描述（纯 CPU 可构造与校验）
// ============================================================================

struct Hy41SequenceForwardInput {
    std::span<const int32_t> token_ids{};    // 当前步追加的 token ID [T]
    std::span<const int32_t> pos_t{};        // 3D M-RoPE 时间位置 [T]
    std::span<const int32_t> pos_h{};        // 3D M-RoPE 高度位置 [T]（空则复用 pos_t）
    std::span<const int32_t> pos_w{};        // 3D M-RoPE 宽度位置 [T]（空则复用 pos_t）
    int32_t start_pos = 0;                   // 序列逻辑起始位置（已提交长度）
    int32_t prev_token_1 = Hy41Config::kEngramPadId; // start_pos - 1 处历史 token（供 Engram 2/3-gram）
    int32_t prev_token_2 = Hy41Config::kEngramPadId; // start_pos - 2 处历史 token（供 Engram 3-gram）
    int32_t swa_slot = 0;                    // 持久化滑窗槽位 [0, max_swa_slots)
    std::span<const PageId> page_table{};    // 稀疏层逻辑页 -> 物理页映射
    // 可选预计算好的视觉特征指针（[total_img_tokens, 3072] BF16）与当前分块起始视觉 token 偏移。
    const void* vision_features_dev = nullptr;
    size_t vision_feature_offset = 0;
    size_t vision_feature_total = 0;
    // 是否对所有 T 个位置都投影 lm_head（DFly2.1 校验步为 true，普通预填充仅取最后一个 token）。
    bool emit_all_tokens = false;
    bool skip_lm_head = false;
    // 仅单序列无惩罚预填充设为 true，以启用单序列预填充专用的 IndexPool 分数工作区上限。
    bool is_prefill_call = false;
    SamplingConfig sampling{0.0f, 0, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    double uniform_u = 0.5;
    std::span<const int32_t> penalty_prompt_ids{};
    std::span<const int32_t> penalty_output_ids{};
};

bool validate_hy41_sequence_input(const Hy41SequenceForwardInput& in, std::string* err = nullptr);

// 单条多序列并行逐词解码输入（用于 Hy41Engine::forward_decode_batch）。
struct Hy41DecodeBatchItem {
    int32_t token_id = 0;
    int32_t pos_t = 0;
    int32_t pos_h = 0;
    int32_t pos_w = 0;
    int32_t start_pos = 0; // 当前步追加前已提交长度
    int32_t prev_token_1 = Hy41Config::kEngramPadId;
    int32_t prev_token_2 = Hy41Config::kEngramPadId;
    int32_t swa_slot = 0;
    std::span<const PageId> page_table{};
    SamplingConfig sampling{0.0f, 0, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    double uniform_u = 0.5;
    std::span<const int32_t> penalty_prompt_ids{};
    std::span<const int32_t> penalty_output_ids{};
};

// 单条多序列并行 DFly2.1 投机解码输入（用于 Hy41Engine::step_dfly2_speculative_batch）。
struct Hy41Dfly2BatchItem {
    int32_t swa_slot = 0;
    std::span<const PageId> page_table{};
    int32_t anchor_token_id = 0;
    int32_t start_pos = 0;
    int32_t rope_delta = 0;
    int32_t prev_token_1 = Hy41Config::kEngramPadId;
    int32_t prev_token_2 = Hy41Config::kEngramPadId;
    uint8_t want_drafts = 0; // 0 表示沿用整批 num_draft_slots，>0 表示单序列草稿上限（1..num_draft_slots）
    SamplingConfig sampling{0.0f, 0, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    std::array<double, Hy41Config::kDflyNumDraftSlots> draft_uniforms{};
    std::array<double, Hy41Config::kDflyNumDraftSlots> verify_u_accept{};
    std::array<double, Hy41Config::kDflyBlockSize> verify_u_sample{};
};

bool validate_hy41_decode_batch_item(const Hy41DecodeBatchItem& item, std::string* err = nullptr);

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// ============================================================================
// Hy41Engine：Hy4.1-flash-INT4 完整 42 层 SM120 推理引擎
// ============================================================================
class Hy41Engine {
public:
    explicit Hy41Engine(Hy41EngineConfig cfg);
    ~Hy41Engine();

    Hy41Engine(const Hy41Engine&) = delete;
    Hy41Engine& operator=(const Hy41Engine&) = delete;

    const Hy41EngineConfig& config() const noexcept;
    const Hy41EngineMemoryPlan& memory_plan() const noexcept;
    const ColdStartProfile& cold_start_profile() const noexcept;
    const Hy41Weights& weights() const noexcept;
    cudaStream_t primary_stream() const noexcept;

    bool has_vision() const noexcept;
    bool has_engram() const noexcept;
    bool has_dfly2() const noexcept;

    // 对一组预处理后的图像执行 SigLIP2 27 层 ViT + 2x2 perceive 编码，
    // 输出连续的 [sum(num_image_tokens), 3072] BF16 视觉特征到 out_features。
    size_t encode_images(std::span<const MultimodalImageInput> images,
                         CudaDeviceBuffer<__nv_bfloat16>& out_features,
                         cudaStream_t stream = nullptr);

    // 单序列 42 层完整前向（覆盖预填充、增量追加、单步解码与 DFly2.1 多 token 校验）。
    // - 若 in.skip_lm_head == true：跳过 lm_head，仅更新 KV/IndexPool 与最后隐藏状态。
    // - 若 logits_out != nullptr：输出 [num_emit, 120832] BF16 logits。
    // - 若 out_token_ids != nullptr：输出 [num_emit] 主机侧采样/贪心结果 token ID。
    void forward_sequence(const Hy41SequenceForwardInput& in,
                          __nv_bfloat16* logits_out,
                          std::vector<int32_t>* out_token_ids,
                          cudaStream_t stream = nullptr);

    // 多序列并行纯文本预填充（B = 1..32，无视觉特征、无采样惩罚）：
    // 将多条序列的预填充 token 拼接为单个批量共享 42 层线性投影、MoE 与主 BF16 lm_head 权重读取，
    // 同时严格隔离每条序列各自的 KV Cache、IndexPool 历史状态与 Engram N-gram 边界。
    void forward_prefill_batch(std::span<const Hy41SequenceForwardInput> items,
                               std::vector<std::optional<int32_t>>& out_next_tokens,
                               cudaStream_t stream = nullptr);

    // 多序列并行逐词解码（B = 1..32）：所有层权重与主输出词表头仅读取一次，
    // 常见批量（1,2,3,4,6,8,12,16,24,32）自动启用 5 段式 CUDA Graph 消除核函数启动开销（可通过 Q4_HY41_DISABLE_GRAPH=1 关闭）。
    void forward_decode_batch(std::span<const Hy41DecodeBatchItem> items,
                              std::vector<int32_t>& out_token_ids,
                              cudaStream_t stream = nullptr);

    // DFly2.1 投机解码一步：基于 slot 保存的最后隐藏状态与 5 个稀疏层索引执行 5 层草稿生成，
    // 再由主模型 42 层 + BF16 lm_head 严格无损校验，并自动将状态（隐藏状态、稀疏索引）
    // 对齐至已接收位置。
    struct Dfly2StepOutcome {
        size_t drafted = 0;
        size_t accepted = 0;
        Dfly2VerifyResult verify{};
    };

    Dfly2StepOutcome step_dfly2_speculative(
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
        cudaStream_t stream = nullptr);

    // 多序列并行 DFly2.1 投机解码（B = 1..8，无惩罚路径）：
    // 批量 5 层草稿生成 + 单次 M=B*(S+1) 主模型 42 层校验 + GPU 零同步无损校验与状态对齐。
    void step_dfly2_speculative_batch(std::span<const Hy41Dfly2BatchItem> items,
                                      size_t max_draft_slots,
                                      std::vector<Dfly2StepOutcome>& outcomes,
                                      cudaStream_t stream = nullptr);

    // KV 页与滑窗槽位异步拷贝（供 SessionPool 写时复制与前缀复用）。
    void copy_kv_page_async(PageId dst_page,
                            PageId src_page,
                            size_t valid_tokens = kHy41PageTokens,
                            cudaStream_t stream = nullptr);
    void copy_swa_slot_async(int32_t dst_slot,
                             int32_t src_slot,
                             cudaStream_t stream = nullptr);

    // L2 主机内存分页缓存序列化接口（经独立传输流与主机内存交换）。
    size_t serialized_kv_page_bytes(size_t valid_tokens) const noexcept;
    size_t serialized_swa_slot_bytes(size_t committed_pos) const noexcept;
    bool export_kv_page_to_host(PageId page,
                                size_t valid_tokens,
                                void* host_dst,
                                size_t dst_bytes);
    bool import_kv_page_from_host(PageId page,
                                  size_t valid_tokens,
                                  const void* host_src,
                                  size_t src_bytes);
    bool export_swa_slot_to_host(int32_t swa_slot,
                                 size_t committed_pos,
                                 void* host_dst,
                                 size_t dst_bytes);
    bool import_swa_slot_from_host(int32_t swa_slot,
                                   size_t committed_pos,
                                   const void* host_src,
                                   size_t src_bytes);

    // 阶段耗时统计与单步诊断指标接口。
    void set_stage_profile_enabled(bool enabled);
    void reset_stage_profile();
    Hy41StageProfileReport stage_profile_report() const;
    size_t last_indexpool_score_rounds() const noexcept;
    size_t last_scratch_peak_bytes() const noexcept;

private:
    friend class ::q4::engine::Hy41EngineBackend;
    // The backend drains the worker and detaches the KV codec before rebuilding.
    void rebuild_runtime(Hy41EngineConfig cfg);
    void update_decode_options(const Hy41EngineConfig& cfg);
    struct Impl;
    Hy41Weights weights_;
    ColdStartProfile cold_start_{};
    std::unique_ptr<Impl> impl_;
};

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine::hy41
