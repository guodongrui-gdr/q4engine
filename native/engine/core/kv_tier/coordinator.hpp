#pragma once

#include "engine/core/kv_tier/l2_host_tier.hpp"
#include "engine/core/kv_tier/l4_remote_tier.hpp"
#include "engine/core/kv_tier/types.hpp"

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "engine/core/cuda_raii.hpp"
#endif

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4::engine::kv_tier {

// Result of probing L2 / (optional L4) for a prompt prefix extending beyond what L1 matched.
struct TieredProbeResult {
    bool hit = false;
    TierKind source_tier = TierKind::L2HostRam;
    size_t l1_matched_full_pages = 0;
    size_t l1_matched_tokens = 0;
    size_t total_matched_full_pages = 0; // >= l1_matched_full_pages
    size_t total_matched_tokens = 0;     // full pages * page_tokens + optional tail
    bool has_tail_state = false;
    CacheKey tail_state_key{};
    std::vector<CacheKey> page_keys;     // Full key chain for [0, total_matched_full_pages)
    size_t estimated_transfer_bytes = 0;
    bool skipped_by_cost_gate = false;
};

// Result of promoting blobs from L2/L4 into L1 GPU pages & state slot via IKvPageCodec.
struct TieredPromoteResult {
    bool ok = false;
    TierKind source_tier = TierKind::L2HostRam;
    size_t promoted_full_pages = 0;
    bool promoted_tail_state = false;
    size_t new_committed_tokens = 0; // Total tokens now resident in L1 after promotion
    size_t promoted_bytes = 0;
    double latency_ms = 0.0;
};

// Unified model-agnostic coordinator orchestrating L1 GPU <-> L2 Host RAM <-> [L3 reserved] <-> L4 LAN.
// - Hot-path safe: zero runtime allocations on L1 CUDA Graph pools; all promotion happens at
//   admission time; all background backups to memory/remote cache happen asynchronously on a bounded worker.
// - Lossless: every promoted blob is verified via 128-bit CacheKey + CRC32C + exact token match.
class TieredKvCoordinator {
public:
    TieredKvCoordinator(KvTierConfig cfg, std::shared_ptr<IKvPageCodec> codec);
    ~TieredKvCoordinator();

    TieredKvCoordinator(const TieredKvCoordinator&) = delete;
    TieredKvCoordinator& operator=(const TieredKvCoordinator&) = delete;

    // Optional custom tier injection (e.g., for unit testing or future L3 plugins).
    void attach_custom_tier(std::shared_ptr<IKvTierBackend> tier);

    bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
    const KvTierConfig& config() const noexcept { return cfg_; }
    const ModelCacheIdentity& identity() const noexcept { return codec_->identity(); }
    const CacheKey& model_fingerprint() const noexcept { return model_fp_; }

    // Step 1 (Admission): Probe L2 (and L4 if configured & cost-effective) for a prefix
    // longer than `l1_matched_tokens`.
    // When `require_tail_state` is true (e.g. hybrid recurrent models like Qwen4 where GDN state
    // cannot be resumed from mid-sequence KV pages alone), only hits with a matching tail state
    // snapshot are returned.
    TieredProbeResult probe_prefix(std::span<const int32_t> prompt_tokens,
                                   size_t l1_matched_tokens,
                                   bool require_tail_state = false);

    // Step 2 (Admission): Fetch matched blobs from L2/L4, verify CRC32C & exact token equality,
    // and import them into the L1 GPU `target_pages` and optional `target_state_slot`.
    // `target_pages` must have size >= pages_for_tokens(probe.total_matched_tokens).
    // Returns promoted page/state counts; on any CRC/IO error returns ok=false cleanly.
    TieredPromoteResult promote_prefix(const TieredProbeResult& probe,
                                       std::span<const int32_t> prompt_tokens,
                                       std::span<const int32_t> target_pages,
                                       int32_t target_state_slot);

    // Export one full immutable KV page from GPU L1 and asynchronously store in L2 (and L4).
    // The GPU->Staging export completes synchronously on the codec's transfer stream before
    // returning so the caller may safely reuse/mutate L1 afterwards; envelope CRC & L2/L4 puts
    // happen asynchronously on the background worker thread.
    bool write_through_full_page(int32_t page_id,
                                 const CacheKey& page_key,
                                 std::span<const int32_t> page_tokens);

    // Export an exact session tail state (plus optional partial tail KV page when
    // committed_pos % page_tokens != 0) from GPU L1 and asynchronously store in L2 (and L4).
    bool write_through_tail_state(int32_t state_slot_id,
                                  int32_t partial_page_id,
                                  size_t committed_pos,
                                  const CacheKey& last_full_page_key,
                                  std::span<const int32_t> tail_tokens);

    // Convenience helper: compute chained keys and back up all newly completed full pages asynchronously
    // in `[prev_full_pages, new_full_pages)` for a session.
    void write_through_session_pages(std::span<const int32_t> session_tokens,
                                     std::span<const int32_t> session_pages,
                                     size_t prev_full_pages,
                                     size_t new_full_pages);

    // Wait until all queued async background backup tasks finish (useful in tests & graceful shutdown).
    void flush_pending_writes();

    // Clear all volatile tier contents (L2) and reset counters where appropriate.
    void clear();

    KvTierStats stats() const;

    // Diagnostic counts for the bounded prefix-anchored TailState index.
    size_t tail_index_anchor_count() const;
    size_t tail_index_entry_count() const;

private:
    struct TierSnapshot {
        std::shared_ptr<IKvTierBackend> l2;
        std::shared_ptr<IKvTierBackend> l3;
        std::shared_ptr<IKvTierBackend> l4;
    };

    struct WriteTask {
        CacheKey key{};
        CacheKey anchor_full_page_key{};
        CacheObjectKind kind = CacheObjectKind::KvPage;
        size_t committed_pos = 0;
        uint32_t state_bytes = 0;
        uint32_t token_count = 0;
        std::vector<uint8_t> blob; // One buffer for the header, tokens and payload.
    };

    struct TailIndexEntry {
        CacheKey tail_key{};
        size_t committed_pos = 0;
        std::vector<int32_t> tail_tokens;

        size_t accounted_bytes() const noexcept {
            // Charge anchor and FIFO keys even when a bucket is shared.
            return sizeof(TailIndexEntry) + 2 * sizeof(CacheKey) +
                   tail_tokens.size() * sizeof(int32_t);
        }
    };

    void worker_loop();
    void process_write_task(WriteTask task);
    void index_tail(const WriteTask& task, std::span<const uint8_t> blob);
    void prune_tail_index_entries(const std::vector<std::pair<CacheKey, CacheKey>>& stale_entries);
    bool export_and_enqueue(WriteTask task, std::span<const int32_t> tokens,
                            int32_t state_slot, int32_t page_id, size_t kv_bytes);
    void release_write(size_t bytes);
    TierSnapshot snapshot_tiers() const;
    std::shared_ptr<IKvTierBackend> find_tier(TierKind kind) const;

    KvTierConfig cfg_;
    std::shared_ptr<IKvPageCodec> codec_;
    CacheKey model_fp_{};
    CostAwareGate cost_gate_{};
    std::atomic<bool> enabled_{false};

    mutable std::mutex tiers_mutex_;
    std::shared_ptr<IKvTierBackend> l2_tier_;
    std::shared_ptr<IKvTierBackend> l3_tier_; // Reserved (nullptr when local SSD disabled)
    std::shared_ptr<IKvTierBackend> l4_tier_;
    std::mutex attach_mutex_;

    // Prefix-anchored index of written TailState snapshots (last_full_page_key -> entries),
    // enabling O(1) exact tail-state recovery on multi-turn requests with appended suffixes.
    mutable std::mutex tail_index_mutex_;
    std::unordered_map<CacheKey, std::vector<TailIndexEntry>, CacheKeyHash> tail_index_;
    std::deque<CacheKey> tail_anchors_; // FIFO, one record per distinct anchor
    size_t tail_index_bytes_ = 0;
    uint64_t tail_index_evictions_ = 0;

    // Background worker for CRC32C envelope packing & L2/L4 replication (never stalls GPU).
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::condition_variable flush_cv_;
    std::deque<WriteTask> write_queue_;
    size_t pending_writes_ = 0;
    size_t pending_bytes_ = 0;
    bool stop_worker_ = false;
    std::thread worker_thread_;

    // Reusable pinned host staging buffer (auto-released CudaPinnedBuffer when CUDA is
    // available; direct pageable task.blob fallback in pure-CPU builds) guarded by staging_mutex_.
    bool ensure_pinned_staging_locked(size_t bytes) noexcept;
    void release_staging_locked() noexcept;

    std::mutex staging_mutex_;
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    CudaPinnedBuffer<uint8_t> staging_pinned_{};
    size_t checked_out_pinned_bytes_ = 0;
#endif

    // Telemetry counters.
    mutable std::mutex stats_mutex_;
    uint64_t promote_requests_ = 0;
    uint64_t promote_hits_ = 0;
    uint64_t promote_pages_ = 0;
    uint64_t promote_states_ = 0;
    uint64_t promote_tokens_ = 0;
    uint64_t promote_bytes_ = 0;
    double promote_latency_ms_sum_ = 0.0;
    uint64_t promote_cost_skips_ = 0;
    uint64_t promote_crc_errors_ = 0;
    uint64_t write_through_enqueued_ = 0;
    uint64_t write_through_completed_ = 0;
    uint64_t write_through_dropped_ = 0;
    uint64_t write_through_bytes_ = 0;
};

} // namespace q4::engine::kv_tier
