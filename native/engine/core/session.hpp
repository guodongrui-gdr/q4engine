#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace q4::engine {

// Architectural constants for Qwen4-35B-A3B-FP8 (TP=1, PLAN.md & q4engine/session/budget.py).
struct SessionGeometry {
    static constexpr size_t kPageTokens = 2112;
    static constexpr size_t kCompressRatio = 4;
    static constexpr size_t kCompressedBlocksPerPage = kPageTokens / kCompressRatio; // 528
    static constexpr size_t kTopKBlocks = 512;                                       // 2048 tokens
    static constexpr size_t kVllmAlignTokens = 2176;
    static constexpr size_t kMaxContextTokens = 1048576;                             // 1,048,576
    static constexpr size_t kMaxPagesPerSequence =
        (kMaxContextTokens + kPageTokens - 1) / kPageTokens;                         // 497

    static constexpr size_t kGdnLayers = 30;
    static constexpr size_t kQsaLayers = 10;

    static constexpr size_t kGdnStateBytesPerLayer = 32ULL * 128ULL * 128ULL * 4ULL;       // 2 MiB FP32
    static constexpr size_t kConvStateBytesPerLayer = 8192ULL * 3ULL * 2ULL;               // 48 KiB BF16
    static constexpr size_t kPleHistoryBytes = 9ULL * 8192ULL * 2ULL;                      // 144 KiB BF16
    static constexpr size_t kRawRingRowBytes = kQsaLayers * (128ULL * 2ULL + 3ULL * 8ULL); // 2,800 B

    static constexpr size_t kNvfp4KvRowBytes =
        kQsaLayers * 2ULL * 2ULL * (256ULL / 2ULL + 256ULL / 16ULL);                       // 5,760 B/tok
    static constexpr size_t kFp8IndexerGroupBytes = kQsaLayers * 128ULL;                   // 1,280 B/blk
    static constexpr size_t kKvPageBytes =
        kPageTokens * kNvfp4KvRowBytes + kCompressedBlocksPerPage * kFp8IndexerGroupBytes; // 12,840,960 B
    static constexpr size_t kResidentStateBytes =
        kGdnLayers * (kGdnStateBytesPerLayer + kConvStateBytesPerLayer) +
        kPleHistoryBytes + (kCompressRatio - 1) * kRawRingRowBytes;                        // 64,544,976 B
};

using PageId = int32_t;
using StateSlotId = int32_t;
using SessionId = uint64_t;

inline constexpr PageId kInvalidPage = -1;
inline constexpr StateSlotId kInvalidStateSlot = -1;
inline constexpr SessionId kInvalidSession = 0;

struct PageCopyOp {
    PageId src_page = kInvalidPage;
    PageId dst_page = kInvalidPage;
    size_t logical_page_index = 0;
    size_t valid_tokens = 0;
};

struct StateCopyOp {
    StateSlotId src_slot = kInvalidStateSlot;
    StateSlotId dst_slot = kInvalidStateSlot;
    size_t committed_pos = 0;
};

struct WritePlan {
    std::vector<PageCopyOp> page_copies;
    std::optional<StateCopyOp> state_copy;
    std::vector<PageId> newly_allocated_pages;
    StateSlotId target_state_slot = kInvalidStateSlot;
    std::vector<PageId> target_pages;
};

struct SessionPoolConfig {
    size_t max_pages = 512;
    size_t max_state_slots = 64;
    size_t page_tokens = SessionGeometry::kPageTokens;
    size_t max_seq_len = SessionGeometry::kMaxContextTokens;
    size_t compress_ratio = SessionGeometry::kCompressRatio;
    size_t max_context_tokens = SessionGeometry::kMaxContextTokens;
    size_t kv_page_bytes = SessionGeometry::kKvPageBytes;
    size_t resident_state_bytes = SessionGeometry::kResidentStateBytes;
    size_t vllm_align_tokens = SessionGeometry::kVllmAlignTokens;
    bool uses_resident_states = true;
    uint64_t config_hash = 0;
    // Optional hard byte budgets; 0 disables the byte cap (count cap still applies).
    size_t max_kv_bytes = 0;
    size_t max_state_bytes = 0;
    bool enable_prefix_cache = true;
    bool enable_resident_tail = true;
    bool enable_checkpoints = true;
    // 0 disables automatic interval checkpointing on commit_tokens.
    size_t checkpoint_interval = 0;
};

struct StateSnapshot {
    StateSlotId slot = kInvalidStateSlot;
    size_t committed_pos = 0;
    uint64_t config_hash = 0;
    uint64_t prefix_hash = 0;
    uint64_t lru_tick = 0;
};

enum class ForkPages {
    All,
    CommittedOnly,
};

enum class PrefixMatchKind {
    Miss,
    AlignedPrefixHit,
    CheckpointStateHit,
    ExactResidentTail,
};

struct PrefixMatch {
    PrefixMatchKind kind = PrefixMatchKind::Miss;
    SessionId source_session = kInvalidSession;
    size_t matched_tokens = 0;
    size_t matched_full_pages = 0;
    size_t recompute_tokens = 0;
    // Diagnostic comparison vs vLLM's 2176-token prefix alignment boundary.
    size_t aligned_vllm_recompute_tokens = 0;
    size_t resident_tail_saved_tokens = 0;
    StateSlotId state_slot = kInvalidStateSlot;
    std::vector<PageId> shared_pages;
};

struct PrefixReservation {
    size_t pages = 0;
    size_t state_slots = 0; // 0 or 1
    bool valid = true;
};

struct SessionView {
    SessionId id = kInvalidSession;
    SessionId parent_id = kInvalidSession;
    uint64_t config_hash = 0;
    size_t committed_pos = 0;
    std::optional<int32_t> pending_token;
    size_t page_count = 0;
    StateSlotId state_slot = kInvalidStateSlot;
    bool state_valid = true;
    bool active = false;
    bool pinned = false;
    uint64_t last_access_tick = 0;
    size_t checkpoint_count = 0;
};

struct SessionStats {
    size_t active_sessions = 0;
    size_t idle_sessions = 0;
    size_t used_pages = 0;
    size_t free_pages = 0;
    size_t cached_unreferenced_pages = 0;
    size_t max_pages = 0;
    size_t used_state_slots = 0;
    size_t free_state_slots = 0;
    size_t max_state_slots = 0;
    size_t prefix_entries = 0;
    size_t total_prefix_lookups = 0;
    size_t resident_tail_hits = 0;
    size_t checkpoint_hits = 0;
    size_t aligned_prefix_hits = 0;
    size_t prefix_misses = 0;
    size_t total_tokens_saved_by_tail = 0;
    size_t cow_forks = 0;
    size_t cow_page_copies = 0;
    size_t cow_state_copies = 0;
    size_t rollbacks = 0;
    size_t cancellations = 0;
    size_t lru_page_evictions = 0;
    size_t lru_state_evictions = 0;
    size_t lru_session_evictions = 0;
    uint64_t lru_session_page_evictions = 0;
    uint64_t lru_session_state_evictions = 0;
    // Detailed prefix-cache & idle-resource eviction telemetry.
    size_t prefix_hits = 0;
    size_t prefix_tokens_matched = 0;
    size_t prefix_evictions = 0;
    size_t idle_state_evictions = 0;
    size_t idle_page_evictions = 0;
};

struct SessionCapacitySnapshot {
    size_t max_pages = 0;
    size_t free_pages = 0;
    size_t active_or_pinned_pages = 0;
    size_t reclaimable_idle_pages = 0;
    size_t max_state_slots = 0;
    size_t free_state_slots = 0;
    size_t reclaimable_idle_state_slots = 0;
};

struct CommitTokenBatchEntry {
    SessionId id = kInvalidSession;
    std::span<const int32_t> new_tokens{};
    std::optional<int32_t> pending_token = std::nullopt;
};

// Pure C++20 session state, decoupled QSA KV page allocator, resident tail
// GDN/Conv/PLE 状态缓存、精确前缀哈希表、写时复制零拷贝分叉、回滚
// and LRU eviction manager. Zero CUDA/Python dependencies.
class SessionPool {
public:
    explicit SessionPool(SessionPoolConfig config = {});

    // Compute exact deterministic chained block hash over tokens.
    static uint64_t hash_block(uint64_t prev_hash, uint64_t config_hash,
                               std::span<const int32_t> tokens);
    // Deterministic page-chained prefix hash matching checkpoint prefix_hash.
    static uint64_t hash_prefix_chained(uint64_t config_hash,
                                        size_t page_tokens,
                                        std::span<const int32_t> tokens);

    // Session lifecycle.
    SessionId create_session(uint64_t config_hash = 0, SessionId requested_id = kInvalidSession);
    bool destroy_session(SessionId id);
    bool has_session(SessionId id) const;
    std::optional<SessionView> inspect_session(SessionId id) const;
    std::vector<int32_t> session_tokens(SessionId id) const;
    std::vector<PageId> session_pages(SessionId id) const;
    std::vector<StateSnapshot> session_checkpoints(SessionId id) const;

    bool set_active(SessionId id, bool active);
    bool set_pinned(SessionId id, bool pinned);
    // A completed stream awaiting its final callback can be evicted, but its
    // resident tail and checkpoints are not eligible for prefix attachment.
    bool set_awaiting_delivery(SessionId id, bool pending);

    // Exact prefix & resident tail lookup (checks config_hash + exact token equality).
    // If preferred_session != kInvalidSession, prioritizes that session's live resident tail.
    // Set record_stats=false for speculative/planning probes so Prometheus counters stay 1x exact.
    // Callers replaying a cached first token can require an idle full-prompt source.
    // Active shorter prefixes remain eligible for COW and suffix prefill.
    PrefixMatch lookup_prefix(std::span<const int32_t> prompt_tokens,
                              uint64_t config_hash,
                              SessionId preferred_session = kInvalidSession,
                              bool record_stats = true,
                              bool require_idle_full_tail = false) const;

    // Count resources newly protected by attaching a lookup result to a fresh
    // active session. A miss costs zero. Unavailable resources set valid=false.
    // This planning probe excludes subsequent COW and append allocations.
    // attach_prefix still validates the prompt tokens and configuration.
    PrefixReservation prefix_reservation(const PrefixMatch& match) const;

    // Record prefix-match telemetry for a cached PrefixMatch obtained with record_stats=false.
    void record_prefix_match_stats(const PrefixMatch& match) const;

    // Monotonic epoch incremented on any session/page/checkpoint/prefix mutation.
    uint64_t mutation_epoch() const noexcept {
        return mutation_epoch_.load(std::memory_order_acquire);
    }

    // Bind matched full KV pages (and optional resident/checkpoint state) to dst_session.
    // Performs O(1) refcount increments with zero KV or state copies.
    bool attach_prefix(SessionId dst_session,
                       const PrefixMatch& match,
                       std::span<const int32_t> prompt_tokens,
                       std::string* error = nullptr);

    // Both modes share the state slot and every page containing committed tokens.
    // Scratch branches also inherit reserved pages by default. Idle prompt
    // snapshots can leave those pages exclusively owned by the live request.
    SessionId fork_session(SessionId parent_id,
                           SessionId child_id = kInvalidSession,
                           std::string* error = nullptr,
                           ForkPages pages = ForkPages::All);

    // 为写入分配或按写时复制物化独占的状态槽和 KV 页
    // write_end_pos. Returns copy ops that engine.cu must execute before writing.
    std::optional<WritePlan> prepare_write(SessionId id,
                                           size_t write_end_pos,
                                           std::string* error = nullptr);
    // Reusable-buffer variant of prepare_write() that avoids per-step heap allocations
    // on the steady-state decode fast path by reusing `out`'s vector capacities.
    bool prepare_write_into(SessionId id,
                            size_t write_end_pos,
                            WritePlan& out,
                            std::string* error = nullptr);

    // Commit newly computed tokens after forward execution succeeds.
    // Registers newly completed full pages in the prefix hash table.
    bool commit_tokens(SessionId id,
                       std::span<const int32_t> new_tokens,
                       std::optional<int32_t> pending_token = std::nullopt,
                       std::string* error = nullptr);

    // Commit all entries while holding mutex_ once.
    // On failure, reports the failing entry index (if non-null) and error message.
    bool commit_tokens_batch(std::span<const CommitTokenBatchEntry> entries,
                             std::string* error = nullptr,
                             size_t* failed_index = nullptr);

    // Returns the longest exact token prefix boundary (<= prompt_tokens.size()) shared with at
    // least `min_other_sessions` other resident sessions sharing `config_hash` (uses the O(1)
    // anchor hash index; useful for automatic shared system-prompt checkpointing).
    size_t find_shared_prefix_boundary(std::span<const int32_t> prompt_tokens,
                                       uint64_t config_hash,
                                       SessionId exclude_session = kInvalidSession,
                                       size_t min_other_sessions = 1) const;

    // Record an output token that has been sampled but not yet forwarded.
    bool set_pending_token(SessionId id, std::optional<int32_t> pending_token);

    // 通过写时复制引用计数为当前已提交状态槽拍快照（修改前不拷贝数据）。
    bool save_checkpoint(SessionId id, std::string* error = nullptr);

    // Roll back committed position to target_pos (<= committed_pos), freeing tail pages
    // and restoring exact checkpoint state if available (else marking state_valid=false).
    bool rollback(SessionId id, size_t target_pos, std::string* error = nullptr);

    // Cancel an in-flight request. If keep_resident_tail is true, unpins/deactivates the
    // session while keeping its committed tail reusable until LRU eviction.
    bool cancel_session(SessionId id, bool keep_resident_tail = false);

    // 分配或释放投机解码草稿/校验使用的临时状态槽。
    StateSlotId allocate_scratch_state_slot(std::string* error = nullptr);
    bool release_scratch_state_slot(StateSlotId slot);

    // Explicit LRU eviction entry points. Return number of items actually evicted.
    size_t evict_lru_pages(size_t needed_pages);
    size_t evict_lru_states(size_t needed_states);

    // Refcount and diagnostic helpers.
    int32_t page_refcount(PageId page) const;
    int32_t state_refcount(StateSlotId slot) const;
    SessionStats stats() const;
    SessionCapacitySnapshot capacity_snapshot() const;
    const SessionPoolConfig& config() const { return cfg_; }
    size_t effective_max_pages() const { return max_pages_; }
    size_t effective_max_state_slots() const { return max_state_slots_; }

    // Exhaustive structural consistency check (refcounts, free lists, bounds, prefix table).
    bool verify_invariants(std::string& error) const;

private:
    struct PrefixKey {
        uint64_t prev_hash = 0;
        uint64_t block_hash = 0;
        uint64_t config_hash = 0;
        bool operator==(const PrefixKey& o) const = default;
    };
    struct PrefixKeyHash {
        size_t operator()(const PrefixKey& k) const noexcept;
    };
    struct SessionRecord {
        SessionId id = kInvalidSession;
        SessionId parent_id = kInvalidSession;
        uint64_t config_hash = 0;
        size_t committed_pos = 0;
        std::optional<int32_t> pending_token;
        std::vector<int32_t> tokens;
        std::vector<PageId> pages;
        StateSlotId state_slot = kInvalidStateSlot;
        bool state_valid = true;
        bool active = false;
        bool pinned = false;
        bool awaiting_delivery = false;
        uint64_t last_access_tick = 0;
        size_t hashed_full_pages = 0;
        uint64_t hashed_prev_hash = 0;
        size_t ckpt_hashed_pages = 0;
        uint64_t ckpt_hashed_prev = 0;
        std::vector<StateSnapshot> checkpoints;
        // Intrusive session LRU list (head = oldest last_access_tick, tail = newest).
        SessionRecord* lru_prev = nullptr;
        SessionRecord* lru_next = nullptr;
        // Intrusive anchor prefix hash index for O(1) lookup_prefix().
        SessionRecord* anchor_prev = nullptr;
        SessionRecord* anchor_next = nullptr;
        uint32_t anchor_bucket = 0;
        uint8_t anchor_len = 0;   // 0 = unindexed, 1..15 = short bucket, 16 = long anchor bucket
        bool anchor_short = false;
    };
    struct SessionTableSlot {
        SessionId id = kInvalidSession;
        std::unique_ptr<SessionRecord> rec;
    };

    static bool is_protected(const SessionRecord& s) noexcept {
        return s.active || s.pinned;
    }

    size_t div_page_tokens(size_t tokens) const noexcept;
    size_t div_page_tokens_bounded(size_t tokens) const noexcept;
    size_t pages_for_tokens(size_t tokens) const noexcept;
    uint64_t next_tick() const noexcept { return ++tick_; }

    // Fast open-addressing session table helpers (all require mutex_ held).
    static size_t session_bucket_for(SessionId id, unsigned shift) noexcept;
    void grow_session_table_locked();
    SessionRecord* find_session_slow_locked(SessionId id) const noexcept;
    SessionRecord* find_session_locked(SessionId id) const noexcept {
        if (id != kInvalidSession && id == last_session_id_) [[likely]] {
            return last_session_ptr_;
        }
        return find_session_slow_locked(id);
    }
    bool contains_session_locked(SessionId id) const noexcept;
    SessionRecord* insert_session_locked(std::unique_ptr<SessionRecord> rec);
    void remove_session_from_table_locked(SessionId id);

    // Intrusive session LRU helpers (all require mutex_ held).
    void append_session_lru_locked(SessionRecord* s) noexcept;
    void move_session_to_lru_tail_locked(SessionRecord* s) noexcept;
    void touch_session_lru_locked(SessionRecord* s) noexcept {
        s->last_access_tick = next_tick();
        if (s != session_lru_tail_) [[unlikely]] {
            move_session_to_lru_tail_locked(s);
        }
    }
    void unlink_session_lru_locked(SessionRecord* s) noexcept;

    // Incremental protection tracking for O(1) capacity_snapshot() & prepare_write().
    void protect_page_locked(PageId page) noexcept;
    void unprotect_page_locked(PageId page) noexcept;
    void protect_state_locked(StateSlotId slot) noexcept;
    void unprotect_state_locked(StateSlotId slot) noexcept;
    void set_session_protection_locked(SessionRecord& s, bool new_active, bool new_pinned) noexcept;

    // Page/state refcount & intrusive freelist/prefix table helpers.
    void retain_page(PageId page);
    void release_page(PageId page);
    void retain_state(StateSlotId slot);
    void release_state(StateSlotId slot);
    void push_back_cached_free_locked(PageId page) noexcept;
    void remove_from_cached_free_locked(PageId page) noexcept;
    PageId find_prefix_page_locked(const PrefixKey& key,
                                   std::span<const int32_t> slice) const noexcept;
    void erase_prefix_for_page_locked(PageId page) noexcept;

    PageId alloc_page_locked(std::string* error);
    StateSlotId alloc_state_locked(std::string* error);
    size_t evict_one_cached_page_locked();
    bool evict_one_idle_checkpoint_locked();
    bool evict_one_idle_session_for_pages_locked();
    bool evict_one_idle_session_for_states_locked();
    struct EraseReclaimCounts {
        size_t pages_freed = 0;
        size_t states_freed = 0;
    };

    void register_full_pages_locked(SessionRecord& s);
    uint64_t compute_checkpoint_hash_locked(SessionRecord& s);
    bool commit_tokens_locked(SessionId id,
                              std::span<const int32_t> new_tokens,
                              std::optional<int32_t> pending_token,
                              std::string* error);
    void unlink_session_anchor_locked(SessionRecord& s) noexcept;
    void sync_session_anchor_locked(SessionRecord& s) noexcept;
    static constexpr size_t kPrefixAnchorTokens = 16;
    static uint64_t hash_anchor_prefix(uint64_t config_hash,
                                       const int32_t* tokens,
                                       size_t len) noexcept;
    EraseReclaimCounts erase_session_locked(SessionId id);

    // Generation-stamped scratch markers (zero heap allocation on hot paths).
    uint32_t next_page_mark_gen_locked() const noexcept;
    uint32_t next_state_mark_gen_locked() const noexcept;
    void record_prefix_match_stats_locked(const PrefixMatch& match) const noexcept;
    void bump_mutation_epoch_locked() noexcept {
        mutation_epoch_.fetch_add(1, std::memory_order_release);
    }

    SessionPoolConfig cfg_;
    size_t max_pages_ = 0;
    size_t max_state_slots_ = 0;
    // Fast reciprocal division multiplier for cfg_.page_tokens (0 disables fast path).
    uint64_t page_div_mult_ = 0;

    mutable std::mutex mutex_;
    mutable uint64_t tick_ = 0;
    SessionId next_session_id_ = 1;

    // Physical page metadata & intrusive cached-free LRU list.
    std::vector<int32_t> page_refcounts_;
    std::vector<int32_t> page_protected_refs_;
    size_t protected_pages_count_ = 0;
    std::vector<uint8_t> page_is_cached_free_;
    std::vector<PageId> plain_free_pages_;
    std::vector<PageId> cached_free_prev_;
    std::vector<PageId> cached_free_next_;
    PageId cached_free_head_ = kInvalidPage; // front = LRU
    PageId cached_free_tail_ = kInvalidPage; // back = MRU
    size_t cached_free_count_ = 0;

    // Intrusive flat prefix hash table (1-to-1 bijection with page_has_prefix_key_).
    std::vector<PageId> prefix_buckets_;
    size_t prefix_bucket_mask_ = 0;
    size_t prefix_entry_count_ = 0;
    std::vector<PrefixKey> page_prefix_key_;
    std::vector<uint8_t> page_has_prefix_key_;
    std::vector<uint32_t> page_prefix_bucket_;
    std::vector<PageId> page_prefix_prev_;
    std::vector<PageId> page_prefix_next_;
    std::vector<uint64_t> page_prefix_lru_tick_;
    std::vector<std::vector<int32_t>> page_prefix_tokens_;

    // Resident state slot metadata & freelist.
    std::vector<int32_t> state_refcounts_;
    std::vector<int32_t> state_protected_refs_;
    size_t protected_states_count_ = 0;
    std::vector<int32_t> scratch_state_refcounts_;
    std::vector<StateSlotId> free_state_slots_;

    // Open-addressing session table (power-of-2, backward-shift deletion) + intrusive LRU list.
    std::vector<SessionTableSlot> session_table_;
    unsigned session_hash_shift_ = 58; // 64 - log2(64)
    size_t session_count_ = 0;
    size_t active_session_count_ = 0;
    size_t total_checkpoints_ = 0;
    SessionRecord* session_lru_head_ = nullptr;
    SessionRecord* session_lru_tail_ = nullptr;
    mutable SessionId last_session_id_ = kInvalidSession;
    mutable SessionRecord* last_session_ptr_ = nullptr;

    // Intrusive O(1) anchor hash indices over live sessions (committed_pos > 0):
    // - tail_anchor_buckets_: committed_pos >= kPrefixAnchorTokens (16-token prefix hash)
    // - short_anchor_buckets_: 1 <= committed_pos < kPrefixAnchorTokens (first-token hash)
    std::vector<SessionRecord*> tail_anchor_buckets_;
    size_t tail_anchor_mask_ = 0;
    std::vector<SessionRecord*> short_anchor_buckets_;
    size_t short_anchor_mask_ = 0;
    size_t anchor_indexed_count_ = 0;

    // Reusable generation-stamped scratch arrays for duplicate/reclaimability checks.
    mutable std::vector<uint32_t> page_mark_;
    mutable uint32_t page_mark_gen_ = 0;
    mutable std::vector<uint32_t> state_mark_;
    mutable uint32_t state_mark_gen_ = 0;

    mutable SessionStats stats_{};
    std::atomic<uint64_t> mutation_epoch_{0};
};

} // namespace q4::engine
