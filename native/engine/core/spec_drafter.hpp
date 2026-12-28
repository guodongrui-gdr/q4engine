#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace q4::engine {

inline constexpr size_t kSpecMaxDraftLen = 5;
inline constexpr size_t kSpecExtMaxDraftLen = 7;

enum class DraftSource : uint8_t {
    None = 0,
    Suffix = 1,
    ToolTemplate = 2,
};

struct DraftProposal {
    size_t count = 0;
    std::array<int32_t, kSpecMaxDraftLen> tokens{};
    DraftSource source = DraftSource::None;
};

struct DraftProposalExt {
    size_t count = 0;
    std::array<int32_t, kSpecExtMaxDraftLen> tokens{};
    DraftSource source = DraftSource::None;
};

// ============================================================================
// 1. AdaptiveDepthControllerV2 (K = 1..5, EWMA + hysteresis, zero oscillation)
// ============================================================================
struct AdaptiveDepthConfigV2 {
    size_t min_depth = 1;
    size_t max_depth = kSpecMaxDraftLen;
    size_t initial_depth = 3;
    float ewma_alpha = 0.25f;
    float initial_ewma = 0.60f;
    float up_threshold = 0.72f;
    float down_threshold = 0.42f;
    uint32_t up_streak_required = 2;
    uint32_t down_streak_required = 2;
    uint32_t zero_accept_streak_required = 3;
    uint32_t reverse_cooldown_steps = 1;
};

class AdaptiveDepthControllerV2 {
public:
    explicit AdaptiveDepthControllerV2(size_t runtime_mtp_depth = kSpecMaxDraftLen,
                                       AdaptiveDepthConfigV2 cfg = {}) noexcept
        : cfg_(cfg) {
        reset(runtime_mtp_depth);
    }

    void reset(size_t runtime_mtp_depth) noexcept {
        sanitize_config();
        const size_t cap = std::min<size_t>({cfg_.max_depth, runtime_mtp_depth, kSpecMaxDraftLen});
        if (cap == 0u) {
            enabled_ = false;
            effective_min_ = 0u;
            effective_max_ = 0u;
            current_depth_ = 0u;
        } else {
            enabled_ = true;
            effective_max_ = cap;
            effective_min_ = std::clamp<size_t>(cfg_.min_depth, 1u, effective_max_);
            current_depth_ = std::clamp<size_t>(cfg_.initial_depth, effective_min_, effective_max_);
        }
        ewma_ = std::clamp(cfg_.initial_ewma, 0.0f, 1.0f);
        up_streak_ = 0u;
        down_streak_ = 0u;
        zero_streak_ = 0u;
        reverse_cooldown_ = 0u;
        last_dir_ = 0;
        steps_ = 0u;
    }

    void reset(size_t runtime_mtp_depth, AdaptiveDepthConfigV2 cfg) noexcept {
        cfg_ = cfg;
        reset(runtime_mtp_depth);
    }

    // Update controller after one verify cycle and return updated K in [min_depth, max_depth] (or 0 if disabled).
    size_t observe(size_t accepted, size_t drafted) noexcept {
        if (!enabled_ || drafted == 0u) {
            return current_depth_;
        }
        ++steps_;
        const size_t acc = std::min(accepted, drafted);
        const float rate = static_cast<float>(acc) / static_cast<float>(drafted);
        ewma_ = (1.0f - cfg_.ewma_alpha) * ewma_ + cfg_.ewma_alpha * rate;

        if (acc == 0u) {
            ++zero_streak_;
        } else {
            zero_streak_ = 0u;
        }

        if (ewma_ >= cfg_.up_threshold && rate >= cfg_.up_threshold) {
            ++up_streak_;
            down_streak_ = 0u;
        } else if (ewma_ < cfg_.down_threshold && rate < cfg_.down_threshold) {
            ++down_streak_;
            up_streak_ = 0u;
        } else {
            up_streak_ = 0u;
            down_streak_ = 0u;
        }

        const bool can_step_up =
            (current_depth_ < effective_max_) && (last_dir_ >= 0 || reverse_cooldown_ == 0u);
        const bool can_step_down =
            (current_depth_ > effective_min_) && (last_dir_ <= 0 || reverse_cooldown_ == 0u);

        bool transitioned = false;
        if (up_streak_ >= cfg_.up_streak_required) {
            if (can_step_up) {
                ++current_depth_;
                up_streak_ = 0u;
                down_streak_ = 0u;
                last_dir_ = +1;
                reverse_cooldown_ = cfg_.reverse_cooldown_steps;
                transitioned = true;
            }
        } else if (down_streak_ >= cfg_.down_streak_required ||
                   (zero_streak_ >= cfg_.zero_accept_streak_required &&
                    ewma_ < cfg_.up_threshold)) {
            if (can_step_down) {
                --current_depth_;
                up_streak_ = 0u;
                down_streak_ = 0u;
                if (zero_streak_ >= cfg_.zero_accept_streak_required) {
                    zero_streak_ = 0u;
                }
                last_dir_ = -1;
                reverse_cooldown_ = cfg_.reverse_cooldown_steps;
                transitioned = true;
            }
        }

        if (!transitioned && reverse_cooldown_ > 0u) {
            --reverse_cooldown_;
        }

        return current_depth_;
    }

    // Convenience overload matching signed-int call sites.
    int on_verify(int accepted, int drafted) noexcept {
        const size_t acc = accepted > 0 ? static_cast<size_t>(accepted) : 0u;
        const size_t dr = drafted > 0 ? static_cast<size_t>(drafted) : 0u;
        return static_cast<int>(observe(acc, dr));
    }

    // Desired next draft length clamped to [0, min(current_depth, remaining_tokens_including_current - 1)].
    size_t next_draft_k(size_t remaining_tokens_including_current) const noexcept {
        if (!enabled_ || remaining_tokens_including_current <= 1u) {
            return 0u;
        }
        return std::min<size_t>(current_depth_, remaining_tokens_including_current - 1u);
    }

    bool enabled() const noexcept { return enabled_; }
    size_t current_depth() const noexcept { return current_depth_; }
    size_t min_depth() const noexcept { return effective_min_; }
    size_t max_depth() const noexcept { return effective_max_; }
    float ewma() const noexcept { return ewma_; }
    uint32_t zero_streak() const noexcept { return zero_streak_; }
    uint64_t steps() const noexcept { return steps_; }
    const AdaptiveDepthConfigV2& config() const noexcept { return cfg_; }

private:
    void sanitize_config() noexcept {
        if (!std::isfinite(cfg_.ewma_alpha)) cfg_.ewma_alpha = 0.25f;
        if (!std::isfinite(cfg_.initial_ewma)) cfg_.initial_ewma = 0.60f;
        if (!std::isfinite(cfg_.down_threshold)) cfg_.down_threshold = 0.42f;
        if (!std::isfinite(cfg_.up_threshold)) cfg_.up_threshold = 0.72f;
        cfg_.ewma_alpha = std::clamp(cfg_.ewma_alpha, 0.01f, 1.0f);
        cfg_.initial_ewma = std::clamp(cfg_.initial_ewma, 0.0f, 1.0f);
        cfg_.down_threshold = std::clamp(cfg_.down_threshold, 0.0f, 1.0f);
        cfg_.up_threshold = std::clamp(cfg_.up_threshold, cfg_.down_threshold, 1.0f);
        if (cfg_.up_streak_required == 0u) cfg_.up_streak_required = 1u;
        if (cfg_.down_streak_required == 0u) cfg_.down_streak_required = 1u;
        if (cfg_.zero_accept_streak_required == 0u) cfg_.zero_accept_streak_required = 1u;
    }

    AdaptiveDepthConfigV2 cfg_{};
    bool enabled_ = false;
    size_t effective_min_ = 0u;
    size_t effective_max_ = 0u;
    size_t current_depth_ = 0u;
    float ewma_ = 0.60f;
    uint32_t up_streak_ = 0u;
    uint32_t down_streak_ = 0u;
    uint32_t zero_streak_ = 0u;
    uint32_t reverse_cooldown_ = 0u;
    int last_dir_ = 0;
    uint64_t steps_ = 0u;
};

// ============================================================================
// 2. SuffixDraftIndex (O(1) bounded 3..6-gram suffix matcher, zero-alloc hot path)
// ============================================================================
struct SuffixIndexConfig {
    // Must be power-of-two (rounded up automatically; minimum 64).
    size_t ring_capacity = 65536u;
    // Buckets per N-gram order (4 ways per 64B cache-line bucket; rounded up to power-of-two).
    size_t buckets_per_order = 32768u;
};

class SuffixDraftIndex {
public:
    static constexpr size_t kMinGram = 3u;
    static constexpr size_t kMaxGram = 6u;
    static constexpr size_t kNumOrders = kMaxGram - kMinGram + 1u; // 4 orders: 3,4,5,6
    static constexpr size_t kWays = 4u;

    explicit SuffixDraftIndex(SuffixIndexConfig cfg = {}) {
        const size_t raw_ring = std::max<size_t>(cfg.ring_capacity, 64u);
        ring_cap_ = std::bit_ceil(raw_ring);
        ring_mask_ = ring_cap_ - 1u;

        const size_t raw_buckets = std::max<size_t>(cfg.buckets_per_order, 16u);
        num_buckets_ = std::bit_ceil(raw_buckets);
        bucket_mask_ = num_buckets_ - 1u;

        ring_.assign(ring_cap_, 0);
        for (size_t o = 0u; o < kNumOrders; ++o) {
            tables_[o].assign(num_buckets_, Bucket{});
        }
        generation_ = 1u;
        total_tokens_ = 0u;
    }

    // O(1) reset (zero heap allocation).
    void reset() noexcept {
        total_tokens_ = 0u;
        ++generation_;
        if (generation_ == 0u) {
            for (size_t o = 0u; o < kNumOrders; ++o) {
                std::fill(tables_[o].begin(), tables_[o].end(), Bucket{});
            }
            generation_ = 1u;
        }
    }

    // Append a prompt (or multi-turn chunk) to the rolling history and index all 3..6-grams.
    void ingest_prompt(std::span<const int32_t> prompt_tokens) noexcept {
        if (prompt_tokens.empty()) {
            return;
        }
        // If prompt alone overwrites the entire ring, reset in O(1) and ingest only the live tail.
        if (prompt_tokens.size() >= ring_cap_) {
            reset();
            prompt_tokens = prompt_tokens.subspan(prompt_tokens.size() - ring_cap_);
        }
        for (int32_t tok : prompt_tokens) {
            append_token(tok);
        }
    }

    // O(1), zero-allocation append + incremental 3..6-gram indexing.
    void append_token(int32_t token_id) noexcept {
        // Rebase before uint32_t position limit (4B+ tokens in one session).
        if (total_tokens_ >= kRebaseThreshold) {
            rebase_positions();
        }

        const uint32_t write_idx = total_tokens_;
        ring_[static_cast<size_t>(write_idx) & ring_mask_] = token_id;
        ++total_tokens_;

        const uint32_t live_len = live_length();
        if (live_len < kMinGram) {
            return;
        }

        const size_t max_n = std::min<size_t>(kMaxGram, static_cast<size_t>(live_len));
        const uint32_t oldest = oldest_valid_index();

        // Backward incremental hash from newest token: covers n = 3..max_n in 6 ops total.
        uint64_t h = hash_seed();
        for (size_t k = 0u; k < max_n; ++k) {
            const uint32_t idx = total_tokens_ - 1u - static_cast<uint32_t>(k);
            h = hash_step(h, ring_[static_cast<size_t>(idx) & ring_mask_]);
            const size_t n = k + 1u;
            if (n >= kMinGram) {
                insert_gram(n - kMinGram, finalize_hash(h), total_tokens_, oldest + static_cast<uint32_t>(n));
            }
        }
    }

    // O(1) longest-match (6->5->4->3-gram) proposal given an explicit history tail.
    // Writes up to min(max_drafts, out_tokens.size(), kSpecMaxDraftLen) tokens and returns count.
    size_t propose(std::span<const int32_t> history_tail,
                   size_t max_drafts,
                   std::span<int32_t> out_tokens) const noexcept {
        return propose_impl<kSpecMaxDraftLen>(history_tail, max_drafts, out_tokens);
    }

    // Convenience overload proposing directly from the index's own live ring tail (zero-alloc).
    size_t propose(size_t max_drafts, std::span<int32_t> out_tokens) const noexcept {
        std::array<int32_t, kMaxGram> tail_buf{};
        const size_t len = copy_tail(tail_buf);
        return propose(std::span<const int32_t>(tail_buf.data(), len), max_drafts, out_tokens);
    }

    // Extended O(1) longest-match proposal capped at kSpecExtMaxDraftLen (7) for DFlash2.
    size_t propose_ext(std::span<const int32_t> history_tail,
                       size_t max_drafts,
                       std::span<int32_t> out_tokens) const noexcept {
        return propose_impl<kSpecExtMaxDraftLen>(history_tail, max_drafts, out_tokens);
    }

    // Convenience overload proposing directly from the index's own live ring tail (zero-alloc).
    size_t propose_ext(size_t max_drafts, std::span<int32_t> out_tokens) const noexcept {
        std::array<int32_t, kMaxGram> tail_buf{};
        const size_t len = copy_tail(tail_buf);
        return propose_ext(std::span<const int32_t>(tail_buf.data(), len), max_drafts, out_tokens);
    }

    // Copy up to dst.size() most recent live tokens in chronological order into dst.
    size_t copy_tail(std::span<int32_t> dst) const noexcept {
        const size_t avail = static_cast<size_t>(live_length());
        const size_t n = std::min(avail, dst.size());
        const uint32_t start = total_tokens_ - static_cast<uint32_t>(n);
        for (size_t i = 0u; i < n; ++i) {
            dst[i] = ring_[static_cast<size_t>(start + static_cast<uint32_t>(i)) & ring_mask_];
        }
        return n;
    }

    size_t ring_capacity() const noexcept { return ring_cap_; }
    size_t buckets_per_order() const noexcept { return num_buckets_; }
    uint32_t total_tokens() const noexcept { return total_tokens_; }
    uint32_t live_length() const noexcept {
        return total_tokens_ > static_cast<uint32_t>(ring_cap_)
                   ? static_cast<uint32_t>(ring_cap_)
                   : total_tokens_;
    }

private:
    static constexpr uint32_t kRebaseThreshold = 0xF0000000u;

    template <size_t MaxCap>
    size_t propose_impl(std::span<const int32_t> history_tail,
                        size_t max_drafts,
                        std::span<int32_t> out_tokens) const noexcept {
        const size_t cap = std::min<size_t>({max_drafts, out_tokens.size(), MaxCap});
        if (cap == 0u || history_tail.size() < kMinGram || total_tokens_ <= kMinGram) {
            return 0u;
        }

        const size_t max_n = std::min<size_t>(kMaxGram, history_tail.size());
        std::array<uint64_t, kNumOrders> hashes{};
        uint64_t h = hash_seed();
        for (size_t k = 0u; k < max_n; ++k) {
            const int32_t tok = history_tail[history_tail.size() - 1u - k];
            h = hash_step(h, tok);
            const size_t n = k + 1u;
            if (n >= kMinGram) {
                hashes[n - kMinGram] = finalize_hash(h);
            }
        }

        const uint32_t oldest = oldest_valid_index();

        // Longest match first: 6 -> 5 -> 4 -> 3.
        for (size_t n = max_n; n >= kMinGram; --n) {
            const uint64_t fh = hashes[n - kMinGram];
            const size_t bidx = static_cast<size_t>(fh) & bucket_mask_;
            const uint32_t sig = static_cast<uint32_t>(fh >> 32);
            const Bucket& bucket = tables_[n - kMinGram][bidx];

            uint32_t best_ep = 0u;
            for (size_t w = 0u; w < kWays; ++w) {
                const Entry& e = bucket.ways[w];
                if (e.gen != generation_ || e.sig != sig) {
                    continue;
                }
                if (e.end_pos > best_ep && is_valid_match(e.end_pos, n, oldest, history_tail)) {
                    best_ep = e.end_pos;
                } else if (e.prev_pos > best_ep && is_valid_match(e.prev_pos, n, oldest, history_tail)) {
                    best_ep = e.prev_pos;
                }
            }

            if (best_ep > 0u) {
                const size_t avail = static_cast<size_t>(total_tokens_ - best_ep);
                const size_t count = std::min(cap, avail);
                for (size_t i = 0u; i < count; ++i) {
                    out_tokens[i] = ring_[static_cast<size_t>(best_ep + static_cast<uint32_t>(i)) & ring_mask_];
                }
                return count;
            }
        }
        return 0u;
    }

    struct Entry {
        uint32_t sig = 0u;
        uint32_t gen = 0u;
        uint32_t end_pos = 0u;  // 1-based exclusive end position in logical stream
        uint32_t prev_pos = 0u; // previous exclusive end position
    };
    static_assert(sizeof(Entry) == 16u);

    struct alignas(64) Bucket {
        std::array<Entry, kWays> ways{};
    };
    static_assert(sizeof(Bucket) == 64u);

    static constexpr uint64_t hash_seed() noexcept { return 0x243f6a8885a308d3ULL; }

    static inline uint64_t hash_step(uint64_t h, int32_t tok) noexcept {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }

    static inline uint64_t finalize_hash(uint64_t h) noexcept {
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        return h;
    }

    uint32_t oldest_valid_index() const noexcept {
        return total_tokens_ > static_cast<uint32_t>(ring_cap_)
                   ? (total_tokens_ - static_cast<uint32_t>(ring_cap_))
                   : 0u;
    }

    void insert_gram(size_t order_idx,
                     uint64_t fh,
                     uint32_t new_end_pos,
                     uint32_t min_live_end_pos) noexcept {
        const size_t bidx = static_cast<size_t>(fh) & bucket_mask_;
        const uint32_t sig = static_cast<uint32_t>(fh >> 32);
        Bucket& bucket = tables_[order_idx][bidx];

        size_t victim = 0u;
        uint32_t victim_pos = UINT32_MAX;
        bool found_empty = false;

        for (size_t w = 0u; w < kWays; ++w) {
            Entry& e = bucket.ways[w];
            if (e.gen == generation_ && e.sig == sig) {
                e.prev_pos = e.end_pos;
                e.end_pos = new_end_pos;
                return;
            }
            if (!found_empty) {
                if (e.gen != generation_ || e.end_pos < min_live_end_pos) {
                    victim = w;
                    found_empty = true;
                } else if (e.end_pos < victim_pos) {
                    victim_pos = e.end_pos;
                    victim = w;
                }
            }
        }

        Entry& dst = bucket.ways[victim];
        dst.sig = sig;
        dst.gen = generation_;
        dst.end_pos = new_end_pos;
        dst.prev_pos = 0u;
    }

    bool is_valid_match(uint32_t ep,
                        size_t n,
                        uint32_t oldest,
                        std::span<const int32_t> history_tail) const noexcept {
        if (ep < static_cast<uint32_t>(n) || ep >= total_tokens_) {
            return false;
        }
        const uint32_t start = ep - static_cast<uint32_t>(n);
        if (start < oldest) {
            return false;
        }
        const size_t tail_base = history_tail.size() - n;
        for (size_t k = 0u; k < n; ++k) {
            const int32_t ring_tok =
                ring_[static_cast<size_t>(start + static_cast<uint32_t>(k)) & ring_mask_];
            if (ring_tok != history_tail[tail_base + k]) {
                return false;
            }
        }
        return true;
    }

    void rebase_positions() {
        const uint32_t live = live_length();
        if (live == 0u) {
            reset();
            return;
        }
        const size_t start_slot = static_cast<size_t>(oldest_valid_index()) & ring_mask_;
        if (live == ring_cap_ && start_slot != 0u) {
            std::rotate(ring_.begin(),
                        ring_.begin() + static_cast<ptrdiff_t>(start_slot),
                        ring_.end());
        }
        reset();
        for (uint32_t i = 0u; i < live; ++i) {
            append_token(ring_[i]);
        }
    }

    size_t ring_cap_ = 0u;
    size_t ring_mask_ = 0u;
    size_t num_buckets_ = 0u;
    size_t bucket_mask_ = 0u;
    uint32_t generation_ = 1u;
    uint32_t total_tokens_ = 0u;
    std::vector<int32_t> ring_;
    std::array<std::vector<Bucket>, kNumOrders> tables_;
};

// ============================================================================
// 3. ToolTemplateDrafter (Qwen4 XML & JSON deterministic template drafter)
// ============================================================================
struct PreTokenizedToolSpec {
    std::vector<int32_t> name_tokens;
    std::vector<std::vector<int32_t>> param_name_tokens;
};

struct ToolMarkers {
    // Qwen4 XML tool-call markers (any empty vector disables that marker):
    //   <tool_call>\n<function={name}>\n<parameter={param}>\n{val}\n</parameter>\n</function>\n</tool_call>
    std::vector<int32_t> xml_call_open;       // "<tool_call>\n<function="
    std::vector<int32_t> xml_fn_to_param;     // ">\n<parameter="
    std::vector<int32_t> xml_param_close_tag; // ">\n"
    std::vector<int32_t> xml_param_end;       // "</parameter>\n"
    std::vector<int32_t> xml_call_close;      // "</function>\n</tool_call>"
    // Optional: "<parameter=" for 2nd+ params. Auto-derived from xml_fn_to_param if omitted.
    std::vector<int32_t> xml_param_open;

    // JSON tool-call markers (any empty vector disables that marker):
    //   {"name": "{name}", "arguments": {"{param}": ...}}
    std::vector<int32_t> json_name_open;      // "{\"name\": \""
    std::vector<int32_t> json_name_to_args;   // "\", \"arguments\": {\""
    std::vector<int32_t> json_param_sep;      // "\": "
    std::vector<int32_t> json_next_param;     // ", \""
};

struct ToolDrafterConfig {
    // Bounded tail window scanned per propose() call (guarantees O(1) latency at 64K+ context).
    size_t max_scan_window = 256u;
    // Minimum partial prefix length required to trigger json_name_open completion.
    size_t min_json_open_prefix = 1u;
};

class ToolTemplateDrafter {
public:
    explicit ToolTemplateDrafter(ToolDrafterConfig cfg = {}) noexcept : cfg_(cfg) {
        if (cfg_.max_scan_window == 0u) cfg_.max_scan_window = 256u;
        if (cfg_.min_json_open_prefix == 0u) cfg_.min_json_open_prefix = 1u;
    }

    void configure(ToolMarkers markers, std::vector<PreTokenizedToolSpec> specs) {
        markers_ = std::move(markers);
        specs_ = std::move(specs);
        derive_helpers();
    }

    void clear() noexcept {
        markers_ = ToolMarkers{};
        specs_.clear();
        derived_xml_param_open_.clear();
        has_rules_ = false;
    }

    bool has_rules() const noexcept { return has_rules_; }
    const ToolMarkers& markers() const noexcept { return markers_; }
    const std::vector<PreTokenizedToolSpec>& specs() const noexcept { return specs_; }

    // Deterministically propose up to min(max_drafts, out_tokens.size(), kSpecMaxDraftLen)
    // continuation tokens from the recent generated token tail. Zero heap allocations.
    size_t propose(std::span<const int32_t> history_tail,
                   size_t max_drafts,
                   std::span<int32_t> out_tokens) const noexcept {
        return propose_impl<kSpecMaxDraftLen>(history_tail, max_drafts, out_tokens);
    }

    // Extended deterministic proposal capped at kSpecExtMaxDraftLen (7) for DFlash2.
    size_t propose_ext(std::span<const int32_t> history_tail,
                       size_t max_drafts,
                       std::span<int32_t> out_tokens) const noexcept {
        return propose_impl<kSpecExtMaxDraftLen>(history_tail, max_drafts, out_tokens);
    }

private:
    static constexpr size_t kNpos = static_cast<size_t>(-1);

    template <size_t MaxCap>
    size_t propose_impl(std::span<const int32_t> history_tail,
                        size_t max_drafts,
                        std::span<int32_t> out_tokens) const noexcept {
        const size_t cap = std::min<size_t>({max_drafts, out_tokens.size(), MaxCap});
        if (!has_rules_ || cap == 0u || history_tail.empty()) {
            return 0u;
        }

        const size_t win_len = std::min(history_tail.size(), cfg_.max_scan_window);
        const std::span<const int32_t> win = history_tail.subspan(history_tail.size() - win_len);

        const size_t xml_open_end = find_last_end(win, markers_.xml_call_open);
        const size_t xml_close_end = find_last_end(win, markers_.xml_call_close);
        const size_t json_open_end = find_last_end(win, markers_.json_name_open);

        const bool xml_active =
            (xml_open_end != kNpos) && (xml_close_end == kNpos || xml_open_end > xml_close_end);
        const bool json_active =
            (json_open_end != kNpos) && (!xml_active || json_open_end > xml_open_end);

        if (xml_active && !json_active) {
            return propose_in_xml(win.subspan(xml_open_end), cap, out_tokens);
        }
        if (json_active) {
            return propose_in_json(win.subspan(json_open_end), cap, out_tokens);
        }

        return propose_standalone_marker(win, cap, out_tokens);
    }

    struct DraftBuf {
        std::array<int32_t, kSpecExtMaxDraftLen> data{};
        size_t len = 0u;

        void append(std::span<const int32_t> src, size_t cap) noexcept {
            for (int32_t t : src) {
                if (len >= cap) break;
                data[len++] = t;
            }
        }
    };

    void derive_helpers() {
        derived_xml_param_open_.clear();
        if (!markers_.xml_param_open.empty()) {
            derived_xml_param_open_ = markers_.xml_param_open;
        } else if (!markers_.xml_fn_to_param.empty() &&
                   !markers_.xml_param_close_tag.empty() &&
                   markers_.xml_fn_to_param.size() > markers_.xml_param_close_tag.size() &&
                   starts_with(markers_.xml_fn_to_param, markers_.xml_param_close_tag)) {
            derived_xml_param_open_.assign(
                markers_.xml_fn_to_param.begin() +
                    static_cast<ptrdiff_t>(markers_.xml_param_close_tag.size()),
                markers_.xml_fn_to_param.end());
        }

        has_rules_ = !markers_.xml_call_open.empty() || !markers_.xml_param_end.empty() ||
                     !markers_.xml_call_close.empty() || !markers_.json_name_open.empty();
    }

    static bool starts_with(std::span<const int32_t> seq,
                            std::span<const int32_t> prefix) noexcept {
        if (prefix.size() > seq.size()) return false;
        for (size_t i = 0u; i < prefix.size(); ++i) {
            if (seq[i] != prefix[i]) return false;
        }
        return true;
    }

    static bool ends_with(std::span<const int32_t> seq,
                          std::span<const int32_t> suffix) noexcept {
        if (suffix.size() > seq.size()) return false;
        const size_t off = seq.size() - suffix.size();
        for (size_t i = 0u; i < suffix.size(); ++i) {
            if (seq[off + i] != suffix[i]) return false;
        }
        return true;
    }

    // Returns exclusive end position of the LAST occurrence of needle in haystack, or kNpos.
    static size_t find_last_end(std::span<const int32_t> haystack,
                                std::span<const int32_t> needle) noexcept {
        if (needle.empty() || needle.size() > haystack.size()) return kNpos;
        for (size_t pos = haystack.size() - needle.size() + 1u; pos-- > 0u;) {
            if (starts_with(haystack.subspan(pos), needle)) {
                return pos + needle.size();
            }
        }
        return kNpos;
    }

    // Returns start position of the FIRST occurrence of needle in haystack, or kNpos.
    static size_t find_first_pos(std::span<const int32_t> haystack,
                                 std::span<const int32_t> needle) noexcept {
        if (needle.empty() || needle.size() > haystack.size()) return kNpos;
        const size_t limit = haystack.size() - needle.size();
        for (size_t pos = 0u; pos <= limit; ++pos) {
            if (starts_with(haystack.subspan(pos), needle)) {
                return pos;
            }
        }
        return kNpos;
    }

    // Longest strict prefix of marker (len in [min_len, marker.size()-1]) that is a suffix of win.
    static size_t longest_strict_prefix_at_end(std::span<const int32_t> win,
                                               std::span<const int32_t> marker,
                                               size_t min_len = 1u) noexcept {
        if (marker.size() <= 1u || win.empty()) return 0u;
        const size_t max_p = std::min(win.size(), marker.size() - 1u);
        for (size_t p = max_p; p >= min_len; --p) {
            if (ends_with(win, marker.subspan(0u, p))) {
                return p;
            }
        }
        return 0u;
    }

    // Merge a candidate continuation into an LCP accumulator.
    static void merge_lcp(bool& has_acc, DraftBuf& acc, const DraftBuf& cand) noexcept {
        if (!has_acc) {
            acc = cand;
            has_acc = true;
            return;
        }
        const size_t m = std::min(acc.len, cand.len);
        size_t k = 0u;
        while (k < m && acc.data[k] == cand.data[k]) {
            ++k;
        }
        acc.len = k;
    }

    static size_t emit(const DraftBuf& buf, std::span<int32_t> out) noexcept {
        for (size_t i = 0u; i < buf.len; ++i) {
            out[i] = buf.data[i];
        }
        return buf.len;
    }

    // Append unique single-param suffix (if tool has exactly 1 param) into buf.
    void append_unique_param_suffix_xml(const PreTokenizedToolSpec& spec,
                                        DraftBuf& buf,
                                        size_t cap) const noexcept {
        if (spec.param_name_tokens.size() == 1u && !spec.param_name_tokens[0].empty()) {
            buf.append(spec.param_name_tokens[0], cap);
            buf.append(markers_.xml_param_close_tag, cap);
        }
    }

    void append_unique_param_suffix_json(const PreTokenizedToolSpec& spec,
                                         DraftBuf& buf,
                                         size_t cap) const noexcept {
        if (spec.param_name_tokens.size() == 1u && !spec.param_name_tokens[0].empty()) {
            buf.append(spec.param_name_tokens[0], cap);
            buf.append(markers_.json_param_sep, cap);
        }
    }

    // Build continuation for a matched tool name (XML) starting at offset `typed_len` in name.
    DraftBuf build_xml_tool_continuation(const PreTokenizedToolSpec& spec,
                                         size_t typed_len,
                                         size_t cap) const noexcept {
        DraftBuf buf{};
        const std::span<const int32_t> name = spec.name_tokens;
        if (typed_len < name.size()) {
            buf.append(name.subspan(typed_len), cap);
        }
        if (spec.param_name_tokens.empty()) {
            buf.append(markers_.xml_param_close_tag, cap);
            buf.append(markers_.xml_call_close, cap);
        } else {
            buf.append(markers_.xml_fn_to_param, cap);
            append_unique_param_suffix_xml(spec, buf, cap);
        }
        return buf;
    }

    // Build continuation for a matched tool name (JSON) starting at offset `typed_len` in name.
    DraftBuf build_json_tool_continuation(const PreTokenizedToolSpec& spec,
                                          size_t typed_len,
                                          size_t cap) const noexcept {
        DraftBuf buf{};
        const std::span<const int32_t> name = spec.name_tokens;
        if (typed_len < name.size()) {
            buf.append(name.subspan(typed_len), cap);
        }
        if (!spec.param_name_tokens.empty()) {
            buf.append(markers_.json_name_to_args, cap);
            append_unique_param_suffix_json(spec, buf, cap);
        }
        return buf;
    }

    size_t find_exact_tool(std::span<const int32_t> name) const noexcept {
        if (name.empty()) return kNpos;
        for (size_t i = 0u; i < specs_.size(); ++i) {
            if (specs_[i].name_tokens.size() == name.size() &&
                starts_with(specs_[i].name_tokens, name)) {
                return i;
            }
        }
        return kNpos;
    }

    size_t match_param_slot(const PreTokenizedToolSpec& spec,
                            std::span<const int32_t> param_seg,
                            std::span<const int32_t> close_sep,
                            size_t cap,
                            std::span<int32_t> out) const noexcept {
        bool has_acc = false;
        DraftBuf acc{};

        for (const auto& p : spec.param_name_tokens) {
            if (p.empty()) continue;
            const std::span<const int32_t> pspan(p);
            if (starts_with(pspan, param_seg)) {
                DraftBuf cand{};
                cand.append(pspan.subspan(param_seg.size()), cap);
                cand.append(close_sep, cap);
                merge_lcp(has_acc, acc, cand);
            } else if (param_seg.size() > pspan.size() && starts_with(param_seg, pspan)) {
                const std::span<const int32_t> rem = param_seg.subspan(pspan.size());
                if (rem.size() < close_sep.size() && starts_with(close_sep, rem)) {
                    DraftBuf cand{};
                    cand.append(close_sep.subspan(rem.size()), cap);
                    merge_lcp(has_acc, acc, cand);
                }
            }
        }
        return has_acc ? emit(acc, out) : 0u;
    }

    size_t propose_in_xml(std::span<const int32_t> after_open,
                          size_t cap,
                          std::span<int32_t> out) const noexcept {
        // Check if we already passed xml_fn_to_param (>\n<parameter=).
        const size_t fn_sep_pos = find_first_pos(after_open, markers_.xml_fn_to_param);
        if (fn_sep_pos == kNpos) {
            // Still in tool name (or partial xml_fn_to_param / 0-param close).
            bool has_acc = false;
            DraftBuf acc{};
            for (const auto& spec : specs_) {
                if (spec.name_tokens.empty()) continue;
                const std::span<const int32_t> nspan(spec.name_tokens);
                if (starts_with(nspan, after_open)) {
                    DraftBuf cand = build_xml_tool_continuation(spec, after_open.size(), cap);
                    merge_lcp(has_acc, acc, cand);
                } else if (after_open.size() > nspan.size() && starts_with(after_open, nspan)) {
                    const std::span<const int32_t> rem = after_open.subspan(nspan.size());
                    if (!spec.param_name_tokens.empty()) {
                        if (rem.size() < markers_.xml_fn_to_param.size() &&
                            starts_with(markers_.xml_fn_to_param, rem)) {
                            DraftBuf cand{};
                            cand.append(std::span<const int32_t>(markers_.xml_fn_to_param)
                                            .subspan(rem.size()),
                                        cap);
                            append_unique_param_suffix_xml(spec, cand, cap);
                            merge_lcp(has_acc, acc, cand);
                        }
                    } else {
                        // 0-param tool: rem may be prefix of xml_param_close_tag + xml_call_close.
                        const size_t c1 = markers_.xml_param_close_tag.size();
                        const size_t c2 = markers_.xml_call_close.size();
                        if (rem.size() < c1 + c2) {
                            bool ok = true;
                            for (size_t i = 0u; i < rem.size(); ++i) {
                                const int32_t expected =
                                    i < c1 ? markers_.xml_param_close_tag[i]
                                           : markers_.xml_call_close[i - c1];
                                if (rem[i] != expected) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (ok) {
                                DraftBuf cand{};
                                for (size_t i = rem.size(); i < c1 + c2 && cand.len < cap; ++i) {
                                    cand.data[cand.len++] =
                                        i < c1 ? markers_.xml_param_close_tag[i]
                                               : markers_.xml_call_close[i - c1];
                                }
                                merge_lcp(has_acc, acc, cand);
                            }
                        }
                    }
                }
            }
            return has_acc ? emit(acc, out) : 0u;
        }

        // Past xml_fn_to_param: verify tool name is registered.
        const size_t tool_idx = find_exact_tool(after_open.subspan(0u, fn_sep_pos));
        if (tool_idx == kNpos) {
            return 0u; // Unknown tool -> None
        }
        const PreTokenizedToolSpec& spec = specs_[tool_idx];
        const std::span<const int32_t> after_fn =
            after_open.subspan(fn_sep_pos + markers_.xml_fn_to_param.size());

        // Find the most recent </parameter>\n inside this tool call.
        const size_t last_pend_end = find_last_end(after_fn, markers_.xml_param_end);
        std::span<const int32_t> param_seg = after_fn;

        if (last_pend_end != kNpos) {
            const std::span<const int32_t> after_pend = after_fn.subspan(last_pend_end);
            if (after_pend.empty()) {
                return 0u; // Ambiguous: could start another <parameter= or </function>
            }
            if (!derived_xml_param_open_.empty() &&
                starts_with(after_pend, derived_xml_param_open_)) {
                param_seg = after_pend.subspan(derived_xml_param_open_.size());
            } else {
                // Check partial prefix of <parameter= vs </function>\n</tool_call> via LCP.
                bool has_acc = false;
                DraftBuf acc{};
                if (!derived_xml_param_open_.empty() &&
                    after_pend.size() < derived_xml_param_open_.size() &&
                    starts_with(derived_xml_param_open_, after_pend)) {
                    DraftBuf cand{};
                    cand.append(std::span<const int32_t>(derived_xml_param_open_)
                                    .subspan(after_pend.size()),
                                cap);
                    merge_lcp(has_acc, acc, cand);
                }
                if (!markers_.xml_call_close.empty() &&
                    after_pend.size() < markers_.xml_call_close.size() &&
                    starts_with(markers_.xml_call_close, after_pend)) {
                    DraftBuf cand{};
                    cand.append(std::span<const int32_t>(markers_.xml_call_close)
                                    .subspan(after_pend.size()),
                                cap);
                    merge_lcp(has_acc, acc, cand);
                }
                return has_acc ? emit(acc, out) : 0u;
            }
        }

        // Now param_seg starts right after <parameter=.
        const size_t close_tag_pos = find_first_pos(param_seg, markers_.xml_param_close_tag);
        if (close_tag_pos == kNpos) {
            // Typing parameter name (or partial xml_param_close_tag).
            return match_param_slot(spec, param_seg, markers_.xml_param_close_tag, cap, out);
        }

        // Inside parameter value: only complete a partial </parameter>\n at the tail.
        const std::span<const int32_t> val_tail =
            param_seg.subspan(close_tag_pos + markers_.xml_param_close_tag.size());
        const size_t p = longest_strict_prefix_at_end(val_tail, markers_.xml_param_end, 1u);
        if (p > 0u) {
            DraftBuf buf{};
            buf.append(std::span<const int32_t>(markers_.xml_param_end).subspan(p), cap);
            return emit(buf, out);
        }
        return 0u;
    }

    size_t propose_in_json(std::span<const int32_t> after_open,
                           size_t cap,
                           std::span<int32_t> out) const noexcept {
        const size_t args_sep_pos = find_first_pos(after_open, markers_.json_name_to_args);
        if (args_sep_pos == kNpos) {
            // Typing JSON tool name (or partial json_name_to_args).
            bool has_acc = false;
            DraftBuf acc{};
            for (const auto& spec : specs_) {
                if (spec.name_tokens.empty()) continue;
                const std::span<const int32_t> nspan(spec.name_tokens);
                if (starts_with(nspan, after_open)) {
                    DraftBuf cand = build_json_tool_continuation(spec, after_open.size(), cap);
                    merge_lcp(has_acc, acc, cand);
                } else if (after_open.size() > nspan.size() && starts_with(after_open, nspan)) {
                    const std::span<const int32_t> rem = after_open.subspan(nspan.size());
                    if (!spec.param_name_tokens.empty() &&
                        rem.size() < markers_.json_name_to_args.size() &&
                        starts_with(markers_.json_name_to_args, rem)) {
                        DraftBuf cand{};
                        cand.append(std::span<const int32_t>(markers_.json_name_to_args)
                                        .subspan(rem.size()),
                                    cap);
                        append_unique_param_suffix_json(spec, cand, cap);
                        merge_lcp(has_acc, acc, cand);
                    }
                }
            }
            return has_acc ? emit(acc, out) : 0u;
        }

        // Past json_name_to_args: verify tool name is registered.
        const size_t tool_idx = find_exact_tool(after_open.subspan(0u, args_sep_pos));
        if (tool_idx == kNpos) {
            return 0u; // Unknown tool -> None
        }
        const PreTokenizedToolSpec& spec = specs_[tool_idx];
        const std::span<const int32_t> after_args =
            after_open.subspan(args_sep_pos + markers_.json_name_to_args.size());

        std::span<const int32_t> param_seg = after_args;
        const size_t last_next_end = find_last_end(after_args, markers_.json_next_param);
        if (last_next_end != kNpos) {
            // Only treat as a new key if the previous key was already closed by json_param_sep.
            const std::span<const int32_t> before_next =
                after_args.subspan(0u, last_next_end - markers_.json_next_param.size());
            if (find_first_pos(before_next, markers_.json_param_sep) != kNpos) {
                param_seg = after_args.subspan(last_next_end);
            }
        }

        if (find_first_pos(param_seg, markers_.json_param_sep) == kNpos) {
            return match_param_slot(spec, param_seg, markers_.json_param_sep, cap, out);
        }
        // Past json_param_sep (in value or post-call prose): allow a new opening marker.
        return propose_standalone_marker(after_open, cap, out);
    }

    size_t propose_standalone_marker(std::span<const int32_t> win,
                                     size_t cap,
                                     std::span<int32_t> out) const noexcept {
        struct Cand {
            std::span<const int32_t> marker;
            size_t min_prefix;
            int chain_mode; // 0 = none, 1 = xml tool LCP, 2 = json tool LCP
        };
        const std::array<Cand, 4> cands = {{
            {markers_.xml_call_open, 1u, 1},
            {markers_.json_name_open, cfg_.min_json_open_prefix, 2},
            {markers_.xml_param_end, 1u, 0},
            {markers_.xml_call_close, 1u, 0},
        }};

        size_t best_match = 0u;
        std::array<size_t, 4> match_lens{};
        for (size_t i = 0u; i < cands.size(); ++i) {
            match_lens[i] =
                longest_strict_prefix_at_end(win, cands[i].marker, cands[i].min_prefix);
            if (match_lens[i] > best_match) {
                best_match = match_lens[i];
            }
        }
        if (best_match == 0u) {
            return 0u;
        }

        bool has_acc = false;
        DraftBuf acc{};
        for (size_t i = 0u; i < cands.size(); ++i) {
            if (match_lens[i] != best_match) continue;
            DraftBuf base{};
            base.append(cands[i].marker.subspan(best_match), cap);

            if (cands[i].chain_mode != 0 && !specs_.empty() && base.len < cap) {
                bool has_tool_acc = false;
                DraftBuf tool_acc{};
                const size_t rem_cap = cap - base.len;
                for (const auto& spec : specs_) {
                    if (spec.name_tokens.empty()) continue;
                    DraftBuf tc = (cands[i].chain_mode == 1)
                                      ? build_xml_tool_continuation(spec, 0u, rem_cap)
                                      : build_json_tool_continuation(spec, 0u, rem_cap);
                    merge_lcp(has_tool_acc, tool_acc, tc);
                }
                if (has_tool_acc && tool_acc.len > 0u) {
                    base.append(std::span<const int32_t>(tool_acc.data.data(), tool_acc.len), cap);
                }
            }
            merge_lcp(has_acc, acc, base);
        }
        return has_acc ? emit(acc, out) : 0u;
    }

    ToolDrafterConfig cfg_{};
    ToolMarkers markers_{};
    std::vector<PreTokenizedToolSpec> specs_{};
    std::vector<int32_t> derived_xml_param_open_{};
    bool has_rules_ = false;
};

// ============================================================================
// 4. HybridSpecDrafter (ToolTemplate -> Suffix -> None fallback + Adaptive K)
// ============================================================================
struct HybridSpecDrafterConfig {
    AdaptiveDepthConfigV2 depth_cfg{};
    SuffixIndexConfig suffix_cfg{};
    ToolDrafterConfig tool_cfg{};
    bool enable_tool_template = true;
    bool enable_suffix_index = true;
    size_t suffix_min_drafts = 1u;
    uint32_t suffix_reject_cooldown = 0u;
};

class HybridSpecDrafter {
public:
    explicit HybridSpecDrafter(HybridSpecDrafterConfig cfg = {},
                               size_t runtime_mtp_depth = kSpecMaxDraftLen)
        : cfg_(cfg),
          depth_(runtime_mtp_depth, cfg.depth_cfg),
          suffix_(cfg.suffix_cfg),
          tool_(cfg.tool_cfg) {
        if (cfg_.suffix_min_drafts == 0u) cfg_.suffix_min_drafts = 1u;
    }

    void configure_tools(ToolMarkers markers, std::vector<PreTokenizedToolSpec> specs) {
        tool_.configure(std::move(markers), std::move(specs));
    }

    void clear_tools() noexcept { tool_.clear(); }

    void reset(size_t runtime_mtp_depth = kSpecMaxDraftLen) noexcept {
        depth_.reset(runtime_mtp_depth, cfg_.depth_cfg);
        suffix_.reset();
        suffix_cooldown_ = 0u;
    }

    void ingest_prompt(std::span<const int32_t> prompt_tokens) noexcept {
        suffix_.ingest_prompt(prompt_tokens);
    }

    void append_token(int32_t token_id) noexcept { suffix_.append_token(token_id); }

    void append_tokens(std::span<const int32_t> tokens) noexcept {
        for (int32_t t : tokens) {
            suffix_.append_token(t);
        }
    }

    // Propose up to max_drafts tokens using an explicit history tail.
    // Priority: ToolTemplate (highest confidence) -> Suffix (exact copy) -> None (MTP neural).
    DraftProposal propose(std::span<const int32_t> history_tail,
                          size_t max_drafts = kSpecMaxDraftLen) const noexcept {
        return propose_impl<DraftProposal, kSpecMaxDraftLen>(history_tail, max_drafts);
    }

    // Zero-allocation propose using the internal rolling history tail.
    DraftProposal propose(size_t max_drafts = kSpecMaxDraftLen) const noexcept {
        std::array<int32_t, kStackTailWindow> tail_buf{};
        const size_t scan_cap = std::min<size_t>(cfg_.tool_cfg.max_scan_window, kStackTailWindow);
        const size_t len = suffix_.copy_tail(std::span<int32_t>(tail_buf.data(), scan_cap));
        return propose(std::span<const int32_t>(tail_buf.data(), len), max_drafts);
    }

    // Extended propose (up to kSpecExtMaxDraftLen = 7) for DFlash2 using an explicit history tail.
    // Priority: ToolTemplate (highest confidence) -> Suffix (exact copy) -> None (neural drafter).
    DraftProposalExt propose_ext(std::span<const int32_t> history_tail,
                                 size_t max_drafts = kSpecExtMaxDraftLen) const noexcept {
        return propose_impl<DraftProposalExt, kSpecExtMaxDraftLen>(history_tail, max_drafts);
    }

    // Zero-allocation extended propose using the internal rolling history tail.
    DraftProposalExt propose_ext(size_t max_drafts = kSpecExtMaxDraftLen) const noexcept {
        std::array<int32_t, kStackTailWindow> tail_buf{};
        const size_t scan_cap = std::min<size_t>(cfg_.tool_cfg.max_scan_window, kStackTailWindow);
        const size_t len = suffix_.copy_tail(std::span<int32_t>(tail_buf.data(), scan_cap));
        return propose_ext(std::span<const int32_t>(tail_buf.data(), len), max_drafts);
    }

    // Feedback hook after target verification.
    // Returns updated adaptive depth K.
    size_t on_verify(size_t accepted,
                     size_t drafted,
                     DraftSource source = DraftSource::None) noexcept {
        if (source == DraftSource::Suffix) {
            if (accepted == 0u) {
                suffix_cooldown_ = cfg_.suffix_reject_cooldown;
            } else {
                suffix_cooldown_ = 0u;
            }
            return depth_.current_depth();
        }
        if (source == DraftSource::ToolTemplate) {
            if (accepted > 0u) {
                suffix_cooldown_ = 0u;
            }
            return depth_.current_depth();
        }
        // Neural MTP verify feedback updates adaptive depth and ticks suffix cooldown.
        if (suffix_cooldown_ > 0u) {
            --suffix_cooldown_;
        }
        return depth_.observe(accepted, drafted);
    }

    AdaptiveDepthControllerV2& depth() noexcept { return depth_; }
    const AdaptiveDepthControllerV2& depth() const noexcept { return depth_; }
    SuffixDraftIndex& suffix() noexcept { return suffix_; }
    const SuffixDraftIndex& suffix() const noexcept { return suffix_; }
    ToolTemplateDrafter& tool() noexcept { return tool_; }
    const ToolTemplateDrafter& tool() const noexcept { return tool_; }

private:
    static constexpr size_t kStackTailWindow = 256u;

    template <typename ProposalT, size_t MaxCap>
    ProposalT propose_impl(std::span<const int32_t> history_tail,
                           size_t max_drafts) const noexcept {
        ProposalT prop{};
        const size_t cap = std::min<size_t>(max_drafts, MaxCap);
        if (cap == 0u || history_tail.empty()) {
            return prop;
        }

        if (cfg_.enable_tool_template && tool_.has_rules()) {
            size_t n = 0u;
            if constexpr (MaxCap > kSpecMaxDraftLen) {
                n = tool_.propose_ext(history_tail, cap, prop.tokens);
            } else {
                n = tool_.propose(history_tail, cap, prop.tokens);
            }
            if (n > 0u) {
                prop.count = n;
                prop.source = DraftSource::ToolTemplate;
                return prop;
            }
        }

        if (cfg_.enable_suffix_index && suffix_cooldown_ == 0u) {
            size_t n = 0u;
            if constexpr (MaxCap > kSpecMaxDraftLen) {
                n = suffix_.propose_ext(history_tail, cap, prop.tokens);
            } else {
                n = suffix_.propose(history_tail, cap, prop.tokens);
            }
            if (n >= cfg_.suffix_min_drafts) {
                prop.count = n;
                prop.source = DraftSource::Suffix;
                return prop;
            }
            prop.tokens = {};
        }

        return prop;
    }

    HybridSpecDrafterConfig cfg_{};
    AdaptiveDepthControllerV2 depth_;
    SuffixDraftIndex suffix_;
    ToolTemplateDrafter tool_;
    uint32_t suffix_cooldown_ = 0u;
};

} // namespace q4::engine
