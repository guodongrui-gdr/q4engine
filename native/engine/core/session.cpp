#include "engine/core/session.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace q4::engine {
namespace {

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t wymix64(uint64_t a, uint64_t b) noexcept {
#ifdef __SIZEOF_INT128__
    __extension__ using u128 = unsigned __int128;
    const u128 r = static_cast<u128>(a) * static_cast<u128>(b);
    return static_cast<uint64_t>(r) ^ static_cast<uint64_t>(r >> 64);
#else
    const uint64_t x = a ^ b;
    return splitmix64(x ^ (a * 0x9e3779b97f4a7c15ULL));
#endif
}

inline uint64_t load_u64_unaligned(const void* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline size_t next_pow2(size_t n) noexcept {
    size_t p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

inline unsigned log2_pow2(size_t n) noexcept {
    unsigned k = 0;
    while ((size_t{1} << k) < n) {
        ++k;
    }
    return k;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, cold))
#endif
void set_error(std::string* error, const char* msg) {
    if (error != nullptr) {
        *error = msg;
    }
}

inline bool tokens_equal(std::span<const int32_t> a, std::span<const int32_t> b) noexcept {
    if (a.size() != b.size()) return false;
    return a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(int32_t)) == 0;
}

// O(1) fast-reject prefix match check before invoking full memcmp.
// Catches both different-prefix sessions (index 0) and shared-system-prompt
// different-tail sessions (index len-1 and midpoint) in <= 3 scalar loads.
inline bool tokens_equal_fast_reject(const int32_t* a, const int32_t* b, size_t len) noexcept {
    if (len == 0) return true;
    if (a[len - 1] != b[len - 1]) return false;
    if (a[0] != b[0]) return false;
    if (len > 2 && a[len >> 1] != b[len >> 1]) return false;
    return std::memcmp(a, b, len * sizeof(int32_t)) == 0;
}

} // namespace

size_t SessionPool::PrefixKeyHash::operator()(const PrefixKey& k) const noexcept {
    uint64_t h = splitmix64(k.prev_hash);
    h ^= splitmix64(k.block_hash + 0x517cc1b727220a95ULL);
    h ^= splitmix64(k.config_hash + 0x9e3779b97f4a7c15ULL);
    return static_cast<size_t>(h);
}

uint64_t SessionPool::hash_block(uint64_t prev_hash, uint64_t config_hash,
                                 std::span<const int32_t> tokens) {
    static constexpr uint64_t kP0 = 0xa0761d6478bd642fULL;
    static constexpr uint64_t kP1 = 0xe7037ed1a0b428dbULL;
    static constexpr uint64_t kP2 = 0x8ebc6af09c88c6e3ULL;
    static constexpr uint64_t kP3 = 0x589965cc75374cc3ULL;

    const size_t n = tokens.size();
    const uint64_t seed = splitmix64(prev_hash ^ splitmix64(config_hash) ^ static_cast<uint64_t>(n));
    uint64_t h0 = seed ^ kP0;
    uint64_t h1 = (seed + kP1) ^ kP1;
    uint64_t h2 = (seed + kP2) ^ kP2;
    uint64_t h3 = (seed + kP3) ^ kP3;

    const int32_t* ptr = tokens.data();
    size_t i = 0;
    // 4-lane parallel 64x64->128 multiply-fold: 8 tokens (32 bytes) per iteration.
    for (; i + 8 <= n; i += 8) {
        const uint64_t v0 = load_u64_unaligned(ptr + i);
        const uint64_t v1 = load_u64_unaligned(ptr + i + 2);
        const uint64_t v2 = load_u64_unaligned(ptr + i + 4);
        const uint64_t v3 = load_u64_unaligned(ptr + i + 6);
        h0 = wymix64(h0 ^ v0, kP0);
        h1 = wymix64(h1 ^ v1, kP1);
        h2 = wymix64(h2 ^ v2, kP2);
        h3 = wymix64(h3 ^ v3, kP3);
    }

    uint64_t h = wymix64(h0 ^ h1, h2 ^ h3 ^ kP0);
    for (; i + 2 <= n; i += 2) {
        const uint64_t v = load_u64_unaligned(ptr + i);
        h = wymix64(h ^ v, kP1);
    }
    if (i < n) {
        const uint64_t last = static_cast<uint32_t>(ptr[i]);
        h = wymix64(h ^ (last | (0x1ULL << 32)), kP2);
    }
    return splitmix64(h ^ static_cast<uint64_t>(n) ^ prev_hash);
}

uint64_t SessionPool::hash_prefix_chained(uint64_t config_hash,
                                          size_t page_tokens,
                                          std::span<const int32_t> tokens) {
    if (page_tokens == 0 || tokens.empty()) {
        return hash_block(0, config_hash, tokens);
    }
    const size_t full_pages = tokens.size() / page_tokens;
    uint64_t prev_hash = 0;
    for (size_t i = 0; i < full_pages; ++i) {
        prev_hash = hash_block(prev_hash, config_hash,
                               tokens.subspan(i * page_tokens, page_tokens));
    }
    const size_t tail_start = full_pages * page_tokens;
    const size_t tail_len = tokens.size() - tail_start;
    if (tail_len == 0) {
        return prev_hash;
    }
    return hash_block(prev_hash, config_hash, tokens.subspan(tail_start, tail_len));
}

SessionPool::SessionPool(SessionPoolConfig config) : cfg_(config) {
    if (cfg_.compress_ratio == 0) {
        throw std::invalid_argument("compress_ratio must be positive");
    }
    if (cfg_.page_tokens == 0 || cfg_.page_tokens % cfg_.compress_ratio != 0) {
        throw std::invalid_argument("page_tokens must be positive and divisible by compress_ratio");
    }
    if (cfg_.max_context_tokens == 0) {
        throw std::invalid_argument("max_context_tokens must be positive");
    }
    if (cfg_.max_seq_len == 0 || cfg_.max_seq_len > cfg_.max_context_tokens) {
        throw std::invalid_argument(
            "max_seq_len must be in [1, " + std::to_string(cfg_.max_context_tokens) + "]");
    }

#ifdef __SIZEOF_INT128__
    if (cfg_.page_tokens <= (size_t{1} << 30)) {
        __extension__ using u128 = unsigned __int128;
        const u128 d = static_cast<u128>(cfg_.page_tokens);
        // ceil(2^64 / d): exact for all x <= 2^64 / d (and x <= max_seq_len <= 1M << 2^34).
        page_div_mult_ = static_cast<uint64_t>(((u128{1} << 64) + d - 1) / d);
    }
#endif

    max_pages_ = cfg_.max_pages;
    if (cfg_.max_kv_bytes > 0 && cfg_.kv_page_bytes > 0) {
        const size_t by_bytes = cfg_.max_kv_bytes / cfg_.kv_page_bytes;
        max_pages_ = std::min(max_pages_, by_bytes);
    }

    if (!cfg_.uses_resident_states) {
        max_state_slots_ = 0;
    } else {
        max_state_slots_ = cfg_.max_state_slots;
        if (cfg_.max_state_bytes > 0 && cfg_.resident_state_bytes > 0) {
            const size_t by_bytes = cfg_.max_state_bytes / cfg_.resident_state_bytes;
            max_state_slots_ = std::min(max_state_slots_, by_bytes);
        }
    }

    page_refcounts_.assign(max_pages_, 0);
    page_protected_refs_.assign(max_pages_, 0);
    page_is_cached_free_.assign(max_pages_, 0);
    cached_free_prev_.assign(max_pages_, kInvalidPage);
    cached_free_next_.assign(max_pages_, kInvalidPage);
    plain_free_pages_.reserve(max_pages_);
    for (size_t i = max_pages_; i > 0; --i) {
        plain_free_pages_.push_back(static_cast<PageId>(i - 1));
    }

    if (max_pages_ > 0) {
        const size_t nbuckets = next_pow2(std::max<size_t>(16, max_pages_ * 2));
        prefix_buckets_.assign(nbuckets, kInvalidPage);
        prefix_bucket_mask_ = nbuckets - 1;
    }
    page_prefix_key_.resize(max_pages_);
    page_has_prefix_key_.assign(max_pages_, 0);
    page_prefix_bucket_.assign(max_pages_, 0);
    page_prefix_prev_.assign(max_pages_, kInvalidPage);
    page_prefix_next_.assign(max_pages_, kInvalidPage);
    page_prefix_lru_tick_.assign(max_pages_, 0);
    page_prefix_tokens_.resize(max_pages_);

    state_refcounts_.assign(max_state_slots_, 0);
    state_protected_refs_.assign(max_state_slots_, 0);
    scratch_state_refcounts_.assign(max_state_slots_, 0);
    free_state_slots_.reserve(max_state_slots_);
    for (size_t i = max_state_slots_; i > 0; --i) {
        free_state_slots_.push_back(static_cast<StateSlotId>(i - 1));
    }

    constexpr size_t kInitialSessionCap = 64;
    session_table_.resize(kInitialSessionCap);
    session_hash_shift_ = 64u - log2_pow2(kInitialSessionCap);

    constexpr size_t kTailAnchorBuckets = 256;
    constexpr size_t kShortAnchorBuckets = 128;
    tail_anchor_buckets_.assign(kTailAnchorBuckets, nullptr);
    tail_anchor_mask_ = kTailAnchorBuckets - 1;
    short_anchor_buckets_.assign(kShortAnchorBuckets, nullptr);
    short_anchor_mask_ = kShortAnchorBuckets - 1;

    page_mark_.assign(max_pages_, 0);
    state_mark_.assign(max_state_slots_, 0);
}

uint64_t SessionPool::hash_anchor_prefix(uint64_t config_hash,
                                         const int32_t* tokens,
                                         size_t len) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL ^ (config_hash * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

void SessionPool::unlink_session_anchor_locked(SessionRecord& s) noexcept {
    if (s.anchor_len == 0) return;
    auto& buckets = s.anchor_short ? short_anchor_buckets_ : tail_anchor_buckets_;
    SessionRecord*& head = buckets[s.anchor_bucket];
    if (s.anchor_prev != nullptr) {
        s.anchor_prev->anchor_next = s.anchor_next;
    } else if (head == &s) {
        head = s.anchor_next;
    }
    if (s.anchor_next != nullptr) {
        s.anchor_next->anchor_prev = s.anchor_prev;
    }
    s.anchor_prev = nullptr;
    s.anchor_next = nullptr;
    s.anchor_bucket = 0;
    s.anchor_len = 0;
    s.anchor_short = false;
    --anchor_indexed_count_;
}

void SessionPool::sync_session_anchor_locked(SessionRecord& s) noexcept {
    const size_t cpos = std::min(s.committed_pos, s.tokens.size());
    if (cpos == 0) {
        unlink_session_anchor_locked(s);
        return;
    }
    const bool want_short = (cpos < kPrefixAnchorTokens);
    const size_t want_len = want_short ? 1u : kPrefixAnchorTokens;
    const uint64_t h = hash_anchor_prefix(s.config_hash, s.tokens.data(), want_len);
    const uint32_t want_bucket = static_cast<uint32_t>(
        h & (want_short ? short_anchor_mask_ : tail_anchor_mask_));

    // Fast path: steady-state decode growing past 16 tokens does zero work!
    if (s.anchor_len == want_len && s.anchor_short == want_short &&
        s.anchor_bucket == want_bucket) [[likely]] {
        return;
    }
    unlink_session_anchor_locked(s);
    auto& buckets = want_short ? short_anchor_buckets_ : tail_anchor_buckets_;
    SessionRecord*& head = buckets[want_bucket];
    s.anchor_prev = nullptr;
    s.anchor_next = head;
    if (head != nullptr) {
        head->anchor_prev = &s;
    }
    head = &s;
    s.anchor_bucket = want_bucket;
    s.anchor_len = static_cast<uint8_t>(want_len);
    s.anchor_short = want_short;
    ++anchor_indexed_count_;
}

inline size_t SessionPool::div_page_tokens(size_t tokens) const noexcept {
#ifdef __SIZEOF_INT128__
    if (page_div_mult_ != 0 && tokens <= (size_t{1} << 30)) [[likely]] {
        __extension__ using u128 = unsigned __int128;
        return static_cast<size_t>((static_cast<u128>(tokens) * page_div_mult_) >> 64);
    }
#endif
    return tokens / cfg_.page_tokens;
}

inline size_t SessionPool::div_page_tokens_bounded(size_t tokens) const noexcept {
#ifdef __SIZEOF_INT128__
    if (page_div_mult_ != 0) [[likely]] {
        __extension__ using u128 = unsigned __int128;
        return static_cast<size_t>((static_cast<u128>(tokens) * page_div_mult_) >> 64);
    }
#endif
    return tokens / cfg_.page_tokens;
}

inline size_t SessionPool::pages_for_tokens(size_t tokens) const noexcept {
    if (tokens == 0) return 0;
    return 1 + div_page_tokens(tokens - 1);
}

inline size_t SessionPool::session_bucket_for(SessionId id, unsigned shift) noexcept {
    // Fibonacci hashing: 1 multiply + 1 shift, excellent dispersion for sequential SessionIds.
    return static_cast<size_t>((id * 11400714819323198485ULL) >> shift);
}

void SessionPool::grow_session_table_locked() {
    const size_t new_cap = session_table_.size() * 2;
    const unsigned new_shift = 64u - log2_pow2(new_cap);
    const size_t new_mask = new_cap - 1;
    std::vector<SessionTableSlot> next(new_cap);
    for (auto& slot : session_table_) {
        if (slot.id == kInvalidSession) continue;
        size_t idx = session_bucket_for(slot.id, new_shift);
        while (next[idx].id != kInvalidSession) {
            idx = (idx + 1) & new_mask;
        }
        next[idx] = std::move(slot);
    }
    session_table_.swap(next);
    session_hash_shift_ = new_shift;
}

SessionPool::SessionRecord* SessionPool::find_session_slow_locked(SessionId id) const noexcept {
    if (id == kInvalidSession || session_count_ == 0) return nullptr;
    const size_t mask = session_table_.size() - 1;
    size_t idx = session_bucket_for(id, session_hash_shift_);
    for (;;) {
        const auto& slot = session_table_[idx];
        if (slot.id == id) {
            last_session_id_ = id;
            last_session_ptr_ = slot.rec.get();
            return last_session_ptr_;
        }
        if (slot.id == kInvalidSession) return nullptr;
        idx = (idx + 1) & mask;
    }
}

bool SessionPool::contains_session_locked(SessionId id) const noexcept {
    return find_session_locked(id) != nullptr;
}

SessionPool::SessionRecord* SessionPool::insert_session_locked(std::unique_ptr<SessionRecord> rec) {
    if ((session_count_ + 1) * 2 > session_table_.size()) {
        grow_session_table_locked();
    }
    const SessionId id = rec->id;
    SessionRecord* raw = rec.get();
    const size_t mask = session_table_.size() - 1;
    size_t idx = session_bucket_for(id, session_hash_shift_);
    while (session_table_[idx].id != kInvalidSession) {
        idx = (idx + 1) & mask;
    }
    session_table_[idx].id = id;
    session_table_[idx].rec = std::move(rec);
    ++session_count_;
    last_session_id_ = id;
    last_session_ptr_ = raw;
    return raw;
}

void SessionPool::remove_session_from_table_locked(SessionId id) {
    if (id == kInvalidSession || session_count_ == 0) return;
    if (id == last_session_id_) {
        last_session_id_ = kInvalidSession;
        last_session_ptr_ = nullptr;
    }
    const size_t mask = session_table_.size() - 1;
    size_t idx = session_bucket_for(id, session_hash_shift_);
    while (session_table_[idx].id != id) {
        if (session_table_[idx].id == kInvalidSession) return;
        idx = (idx + 1) & mask;
    }
    session_table_[idx].rec.reset();
    session_table_[idx].id = kInvalidSession;
    --session_count_;

    // Backward-shift deletion (Knuth Algorithm R): zero tombstones, constant probe length forever.
    size_t hole = idx;
    size_t cur = (hole + 1) & mask;
    while (session_table_[cur].id != kInvalidSession) {
        const size_t home = session_bucket_for(session_table_[cur].id, session_hash_shift_);
        if (((hole - home) & mask) < ((cur - home) & mask)) {
            session_table_[hole] = std::move(session_table_[cur]);
            session_table_[cur].id = kInvalidSession;
            hole = cur;
        }
        cur = (cur + 1) & mask;
    }
}

void SessionPool::append_session_lru_locked(SessionRecord* s) noexcept {
    s->lru_prev = session_lru_tail_;
    s->lru_next = nullptr;
    if (session_lru_tail_ != nullptr) {
        session_lru_tail_->lru_next = s;
    } else {
        session_lru_head_ = s;
    }
    session_lru_tail_ = s;
}

void SessionPool::move_session_to_lru_tail_locked(SessionRecord* s) noexcept {
    if (s->lru_prev != nullptr) {
        s->lru_prev->lru_next = s->lru_next;
    } else {
        session_lru_head_ = s->lru_next;
    }
    if (s->lru_next != nullptr) {
        s->lru_next->lru_prev = s->lru_prev;
    }
    s->lru_prev = session_lru_tail_;
    s->lru_next = nullptr;
    if (session_lru_tail_ != nullptr) {
        session_lru_tail_->lru_next = s;
    } else {
        session_lru_head_ = s;
    }
    session_lru_tail_ = s;
}

void SessionPool::unlink_session_lru_locked(SessionRecord* s) noexcept {
    if (s->lru_prev != nullptr) {
        s->lru_prev->lru_next = s->lru_next;
    } else {
        session_lru_head_ = s->lru_next;
    }
    if (s->lru_next != nullptr) {
        s->lru_next->lru_prev = s->lru_prev;
    } else {
        session_lru_tail_ = s->lru_prev;
    }
    s->lru_prev = nullptr;
    s->lru_next = nullptr;
}

inline void SessionPool::protect_page_locked(PageId page) noexcept {
    const size_t idx = static_cast<size_t>(page);
    if (++page_protected_refs_[idx] == 1) {
        ++protected_pages_count_;
    }
}

inline void SessionPool::unprotect_page_locked(PageId page) noexcept {
    const size_t idx = static_cast<size_t>(page);
    if (--page_protected_refs_[idx] == 0) {
        --protected_pages_count_;
    }
}

inline void SessionPool::protect_state_locked(StateSlotId slot) noexcept {
    const size_t idx = static_cast<size_t>(slot);
    if (++state_protected_refs_[idx] == 1) {
        ++protected_states_count_;
    }
}

inline void SessionPool::unprotect_state_locked(StateSlotId slot) noexcept {
    const size_t idx = static_cast<size_t>(slot);
    if (--state_protected_refs_[idx] == 0) {
        --protected_states_count_;
    }
}

void SessionPool::set_session_protection_locked(SessionRecord& s,
                                                bool new_active,
                                                bool new_pinned) noexcept {
    const bool was_active = s.active;
    const bool was_prot = is_protected(s);
    s.active = new_active;
    s.pinned = new_pinned;
    if (was_active != new_active) {
        if (new_active) {
            ++active_session_count_;
        } else {
            --active_session_count_;
        }
    }
    const bool now_prot = is_protected(s);
    if (was_prot == now_prot) return;
    if (now_prot) {
        for (PageId p : s.pages) {
            protect_page_locked(p);
        }
        if (s.state_slot != kInvalidStateSlot) {
            protect_state_locked(s.state_slot);
        }
        for (const auto& ckpt : s.checkpoints) {
            if (ckpt.slot != kInvalidStateSlot) {
                protect_state_locked(ckpt.slot);
            }
        }
    } else {
        for (PageId p : s.pages) {
            unprotect_page_locked(p);
        }
        if (s.state_slot != kInvalidStateSlot) {
            unprotect_state_locked(s.state_slot);
        }
        for (const auto& ckpt : s.checkpoints) {
            if (ckpt.slot != kInvalidStateSlot) {
                unprotect_state_locked(ckpt.slot);
            }
        }
    }
}

uint32_t SessionPool::next_page_mark_gen_locked() const noexcept {
    if (++page_mark_gen_ == 0) {
        std::fill(page_mark_.begin(), page_mark_.end(), 0);
        page_mark_gen_ = 1;
    }
    return page_mark_gen_;
}

uint32_t SessionPool::next_state_mark_gen_locked() const noexcept {
    if (++state_mark_gen_ == 0) {
        std::fill(state_mark_.begin(), state_mark_.end(), 0);
        state_mark_gen_ = 1;
    }
    return state_mark_gen_;
}

void SessionPool::push_back_cached_free_locked(PageId page) noexcept {
    const size_t idx = static_cast<size_t>(page);
    cached_free_prev_[idx] = cached_free_tail_;
    cached_free_next_[idx] = kInvalidPage;
    if (cached_free_tail_ != kInvalidPage) {
        cached_free_next_[static_cast<size_t>(cached_free_tail_)] = page;
    } else {
        cached_free_head_ = page;
    }
    cached_free_tail_ = page;
    page_is_cached_free_[idx] = 1;
    ++cached_free_count_;
}

void SessionPool::remove_from_cached_free_locked(PageId page) noexcept {
    const size_t idx = static_cast<size_t>(page);
    if (!page_is_cached_free_[idx]) return;
    const PageId prev = cached_free_prev_[idx];
    const PageId next = cached_free_next_[idx];
    if (prev != kInvalidPage) {
        cached_free_next_[static_cast<size_t>(prev)] = next;
    } else {
        cached_free_head_ = next;
    }
    if (next != kInvalidPage) {
        cached_free_prev_[static_cast<size_t>(next)] = prev;
    } else {
        cached_free_tail_ = prev;
    }
    cached_free_prev_[idx] = kInvalidPage;
    cached_free_next_[idx] = kInvalidPage;
    page_is_cached_free_[idx] = 0;
    --cached_free_count_;
}

void SessionPool::retain_page(PageId page) {
    if (page < 0 || static_cast<size_t>(page) >= max_pages_) {
        throw std::out_of_range("invalid PageId in retain_page");
    }
    const size_t idx = static_cast<size_t>(page);
    if (page_refcounts_[idx] == 0 && page_is_cached_free_[idx]) {
        remove_from_cached_free_locked(page);
    }
    ++page_refcounts_[idx];
}

void SessionPool::release_page(PageId page) {
    if (page < 0 || static_cast<size_t>(page) >= max_pages_) {
        throw std::out_of_range("invalid PageId in release_page");
    }
    const size_t idx = static_cast<size_t>(page);
    if (page_refcounts_[idx] <= 0) {
        throw std::logic_error("double release of physical page");
    }
    --page_refcounts_[idx];
    if (page_refcounts_[idx] == 0) {
        if (page_has_prefix_key_[idx]) {
            push_back_cached_free_locked(page);
        } else {
            plain_free_pages_.push_back(page);
        }
    }
}

void SessionPool::retain_state(StateSlotId slot) {
    if (slot < 0 || static_cast<size_t>(slot) >= max_state_slots_) {
        throw std::out_of_range("invalid StateSlotId in retain_state");
    }
    ++state_refcounts_[static_cast<size_t>(slot)];
}

void SessionPool::release_state(StateSlotId slot) {
    if (slot < 0 || static_cast<size_t>(slot) >= max_state_slots_) {
        throw std::out_of_range("invalid StateSlotId in release_state");
    }
    const size_t idx = static_cast<size_t>(slot);
    if (state_refcounts_[idx] <= 0) {
        throw std::logic_error("double release of state slot");
    }
    --state_refcounts_[idx];
    if (state_refcounts_[idx] == 0) {
        free_state_slots_.push_back(slot);
    }
}

PageId SessionPool::find_prefix_page_locked(const PrefixKey& key,
                                            std::span<const int32_t> slice) const noexcept {
    if (prefix_entry_count_ == 0) return kInvalidPage;
    const size_t b = PrefixKeyHash{}(key) & prefix_bucket_mask_;
    for (PageId p = prefix_buckets_[b]; p != kInvalidPage;
         p = page_prefix_next_[static_cast<size_t>(p)]) {
        const size_t pidx = static_cast<size_t>(p);
        if (page_prefix_key_[pidx] == key &&
            tokens_equal(page_prefix_tokens_[pidx], slice)) {
            return p;
        }
    }
    return kInvalidPage;
}

void SessionPool::erase_prefix_for_page_locked(PageId page) noexcept {
    const size_t idx = static_cast<size_t>(page);
    if (!page_has_prefix_key_[idx]) return;
    const size_t b = page_prefix_bucket_[idx];
    const PageId prev = page_prefix_prev_[idx];
    const PageId next = page_prefix_next_[idx];
    if (prev != kInvalidPage) {
        page_prefix_next_[static_cast<size_t>(prev)] = next;
    } else {
        prefix_buckets_[b] = next;
    }
    if (next != kInvalidPage) {
        page_prefix_prev_[static_cast<size_t>(next)] = prev;
    }
    page_prefix_prev_[idx] = kInvalidPage;
    page_prefix_next_[idx] = kInvalidPage;
    page_has_prefix_key_[idx] = 0;
    page_prefix_tokens_[idx].clear();
    --prefix_entry_count_;
}

size_t SessionPool::evict_one_cached_page_locked() {
    if (cached_free_head_ == kInvalidPage) return 0;
    const PageId page = cached_free_head_;
    const bool had_prefix = page_has_prefix_key_[static_cast<size_t>(page)] != 0;
    remove_from_cached_free_locked(page);
    erase_prefix_for_page_locked(page);
    plain_free_pages_.push_back(page);
    ++stats_.lru_page_evictions;
    if (had_prefix) {
        ++stats_.prefix_evictions;
    }
    bump_mutation_epoch_locked();
    return 1;
}

bool SessionPool::evict_one_idle_checkpoint_locked() {
    if (total_checkpoints_ == 0) return false;

    // Single pass across all 3 priority tiers (identical victim ordering to the 3-pass policy):
    //   tier 0: !active && !pinned && (slot == kInvalid || rc <= 1)
    //   tier 1:  active && !pinned && (slot == kInvalid || (rc <= 1 && slot != s.state_slot))
    //   tier 2: !active && !pinned && (slot != kInvalid && rc > 1)
    SessionRecord* best_rec[3] = {nullptr, nullptr, nullptr};
    size_t best_idx[3] = {0, 0, 0};
    uint64_t best_tick[3] = {
        std::numeric_limits<uint64_t>::max(),
        std::numeric_limits<uint64_t>::max(),
        std::numeric_limits<uint64_t>::max(),
    };

    for (SessionRecord* s = session_lru_head_; s != nullptr; s = s->lru_next) {
        if (s->pinned || s->checkpoints.empty()) continue;
        for (size_t i = 0; i < s->checkpoints.size(); ++i) {
            const StateSlotId slot = s->checkpoints[i].slot;
            const uint64_t t = s->checkpoints[i].lru_tick;
            int tier = -1;
            if (!s->active) {
                if (slot == kInvalidStateSlot ||
                    state_refcounts_[static_cast<size_t>(slot)] <= 1) {
                    tier = 0;
                } else {
                    tier = 2;
                }
            } else {
                if (slot == kInvalidStateSlot ||
                    (state_refcounts_[static_cast<size_t>(slot)] <= 1 && slot != s->state_slot)) {
                    tier = 1;
                }
            }
            if (tier >= 0 && t < best_tick[tier]) {
                best_tick[tier] = t;
                best_rec[tier] = s;
                best_idx[tier] = i;
            }
        }
    }

    int chosen = -1;
    for (int t = 0; t < 3; ++t) {
        if (best_rec[t] != nullptr) {
            chosen = t;
            break;
        }
    }
    if (chosen < 0) return false;

    SessionRecord& victim_rec = *best_rec[chosen];
    const size_t victim_idx = best_idx[chosen];
    const bool was_idle = !victim_rec.active;
    const bool was_prot = is_protected(victim_rec);
    auto& ckpts = victim_rec.checkpoints;
    const StateSlotId slot = ckpts[victim_idx].slot;
    ckpts.erase(ckpts.begin() + static_cast<ptrdiff_t>(victim_idx));
    --total_checkpoints_;
    if (slot != kInvalidStateSlot) {
        if (was_prot) {
            unprotect_state_locked(slot);
        }
        release_state(slot);
        if (was_idle && state_refcounts_[static_cast<size_t>(slot)] == 0) {
            ++stats_.idle_state_evictions;
        }
    }
    ++stats_.lru_state_evictions;
    bump_mutation_epoch_locked();
    return true;
}

bool SessionPool::evict_one_idle_session_for_pages_locked() {
    // Walk session_lru_head_ -> tail (oldest last_access_tick first!):
    // - First idle, unpinned, non-empty session with an exclusive page (rc == 1) is the
    //   exact global LRU victim for pass 0 -> stop immediately!
    // - Track the first idle, unpinned, non-empty session as pass 1 fallback.
    SessionRecord* victim = nullptr;
    SessionRecord* fallback = nullptr;
    for (SessionRecord* s = session_lru_head_; s != nullptr; s = s->lru_next) {
        if (s->active || s->pinned || s->pages.empty()) continue;
        if (fallback == nullptr) {
            fallback = s;
        }
        // Check from tail page backwards: partial/newly appended tail pages are most likely exclusive.
        bool has_exclusive = false;
        for (size_t i = s->pages.size(); i > 0; --i) {
            if (page_refcounts_[static_cast<size_t>(s->pages[i - 1])] == 1) {
                has_exclusive = true;
                break;
            }
        }
        if (has_exclusive) {
            victim = s;
            break;
        }
    }
    if (victim == nullptr) {
        victim = fallback;
    }
    if (victim == nullptr) return false;
    const EraseReclaimCounts reclaimed = erase_session_locked(victim->id);
    stats_.idle_page_evictions += reclaimed.pages_freed;
    stats_.idle_state_evictions += reclaimed.states_freed;
    ++stats_.lru_session_evictions;
    ++stats_.lru_session_page_evictions;
    return true;
}

bool SessionPool::evict_one_idle_session_for_states_locked() {
    // Walk session_lru_head_ -> tail (oldest last_access_tick first!):
    // - First idle, unpinned session holding an exclusive state slot (rc == 1) is the
    //   exact global LRU victim for pass 0 -> stop immediately!
    // - Track the first idle, unpinned session holding any state/checkpoint as fallback.
    SessionRecord* victim = nullptr;
    SessionRecord* fallback = nullptr;
    for (SessionRecord* s = session_lru_head_; s != nullptr; s = s->lru_next) {
        if (s->active || s->pinned) continue;
        bool holds_state = (s->state_slot != kInvalidStateSlot);
        bool has_exclusive =
            holds_state && state_refcounts_[static_cast<size_t>(s->state_slot)] == 1;
        if (!has_exclusive) {
            for (const auto& ckpt : s->checkpoints) {
                if (ckpt.slot != kInvalidStateSlot) {
                    holds_state = true;
                    if (state_refcounts_[static_cast<size_t>(ckpt.slot)] == 1) {
                        has_exclusive = true;
                        break;
                    }
                }
            }
        }
        if (!holds_state) continue;
        if (fallback == nullptr) {
            fallback = s;
        }
        if (has_exclusive) {
            victim = s;
            break;
        }
    }
    if (victim == nullptr) {
        victim = fallback;
    }
    if (victim == nullptr) return false;
    const EraseReclaimCounts reclaimed = erase_session_locked(victim->id);
    stats_.idle_page_evictions += reclaimed.pages_freed;
    stats_.idle_state_evictions += reclaimed.states_freed;
    ++stats_.lru_session_evictions;
    ++stats_.lru_session_state_evictions;
    return true;
}

PageId SessionPool::alloc_page_locked(std::string* error) {
    for (;;) {
        if (!plain_free_pages_.empty()) {
            const PageId page = plain_free_pages_.back();
            plain_free_pages_.pop_back();
            retain_page(page);
            return page;
        }
        if (evict_one_cached_page_locked() > 0) {
            continue;
        }
        if (evict_one_idle_session_for_pages_locked()) {
            continue;
        }
        set_error(error, "KV page budget exhausted (all pages pinned or active)");
        return kInvalidPage;
    }
}

StateSlotId SessionPool::alloc_state_locked(std::string* error) {
    for (;;) {
        if (!free_state_slots_.empty()) {
            const StateSlotId slot = free_state_slots_.back();
            free_state_slots_.pop_back();
            retain_state(slot);
            return slot;
        }
        if (evict_one_idle_checkpoint_locked()) {
            continue;
        }
        if (evict_one_idle_session_for_states_locked()) {
            continue;
        }
        // Last resort when no idle sessions remain: drop one shared checkpoint on
        // an active unpinned session (excluding its own live state_slot) so a
        // subsequent pass can free the slot if all sharers release it.
        if (total_checkpoints_ > 0) {
            SessionRecord* victim_rec = nullptr;
            size_t victim_idx = 0;
            uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
            for (SessionRecord* s = session_lru_head_; s != nullptr; s = s->lru_next) {
                if (s->pinned || !s->active || s->checkpoints.empty()) continue;
                for (size_t i = 0; i < s->checkpoints.size(); ++i) {
                    const StateSlotId slot = s->checkpoints[i].slot;
                    if (slot != kInvalidStateSlot && slot == s->state_slot) continue;
                    if (s->checkpoints[i].lru_tick < oldest_tick) {
                        oldest_tick = s->checkpoints[i].lru_tick;
                        victim_rec = s;
                        victim_idx = i;
                    }
                }
            }
            if (victim_rec != nullptr) {
                const bool was_prot = is_protected(*victim_rec);
                auto& ckpts = victim_rec->checkpoints;
                const StateSlotId slot = ckpts[victim_idx].slot;
                ckpts.erase(ckpts.begin() + static_cast<ptrdiff_t>(victim_idx));
                --total_checkpoints_;
                if (slot != kInvalidStateSlot) {
                    if (was_prot) {
                        unprotect_state_locked(slot);
                    }
                    release_state(slot);
                }
                ++stats_.lru_state_evictions;
                bump_mutation_epoch_locked();
                continue;
            }
        }
        set_error(error, "state slot budget exhausted (all slots pinned or active)");
        return kInvalidStateSlot;
    }
}

SessionPool::EraseReclaimCounts SessionPool::erase_session_locked(SessionId id) {
    EraseReclaimCounts reclaimed{};
    SessionRecord* s = find_session_locked(id);
    if (s == nullptr) return reclaimed;
    bump_mutation_epoch_locked();

    const bool was_prot = is_protected(*s);
    if (s->active) {
        --active_session_count_;
    }
    total_checkpoints_ -= s->checkpoints.size();

    for (const auto& ckpt : s->checkpoints) {
        if (ckpt.slot != kInvalidStateSlot) {
            if (was_prot) {
                unprotect_state_locked(ckpt.slot);
            }
            release_state(ckpt.slot);
            if (state_refcounts_[static_cast<size_t>(ckpt.slot)] == 0) {
                ++reclaimed.states_freed;
            }
        }
    }
    if (s->state_slot != kInvalidStateSlot) {
        if (was_prot) {
            unprotect_state_locked(s->state_slot);
        }
        release_state(s->state_slot);
        if (state_refcounts_[static_cast<size_t>(s->state_slot)] == 0) {
            ++reclaimed.states_freed;
        }
    }
    for (PageId p : s->pages) {
        if (was_prot) {
            unprotect_page_locked(p);
        }
        release_page(p);
        if (page_refcounts_[static_cast<size_t>(p)] == 0) {
            ++reclaimed.pages_freed;
        }
    }

    unlink_session_anchor_locked(*s);
    unlink_session_lru_locked(s);
    remove_session_from_table_locked(id);
    return reclaimed;
}

void SessionPool::register_full_pages_locked(SessionRecord& s) {
    if (!cfg_.enable_prefix_cache || max_pages_ == 0) return;
    const size_t full_pages = std::min(div_page_tokens(s.committed_pos), s.pages.size());
    if (full_pages <= s.hashed_full_pages) return;
    uint64_t prev_hash = s.hashed_prev_hash;
    for (size_t i = s.hashed_full_pages; i < full_pages; ++i) {
        const PageId page = s.pages[i];
        const size_t start = i * cfg_.page_tokens;
        const std::span<const int32_t> slice(s.tokens.data() + start, cfg_.page_tokens);
        const uint64_t bhash = hash_block(prev_hash, s.config_hash, slice);
        const PrefixKey key{prev_hash, bhash, s.config_hash};
        prev_hash = bhash;

        const size_t pidx = static_cast<size_t>(page);
        if (page_has_prefix_key_[pidx]) {
            continue;
        }

        const size_t b = PrefixKeyHash{}(key) & prefix_bucket_mask_;
        bool duplicate = false;
        for (PageId existing = prefix_buckets_[b]; existing != kInvalidPage;
             existing = page_prefix_next_[static_cast<size_t>(existing)]) {
            const size_t eidx = static_cast<size_t>(existing);
            if (page_prefix_key_[eidx] == key &&
                tokens_equal(page_prefix_tokens_[eidx], slice)) {
                page_prefix_lru_tick_[eidx] = next_tick();
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;

        // Allocate/copy token slice BEFORE mutating prefix metadata & bucket links
        // so OOM leaves the 1-to-1 prefix bijection intact.
        page_prefix_tokens_[pidx].assign(slice.begin(), slice.end());
        page_prefix_key_[pidx] = key;
        page_has_prefix_key_[pidx] = 1;
        page_prefix_bucket_[pidx] = static_cast<uint32_t>(b);
        page_prefix_lru_tick_[pidx] = next_tick();

        const PageId old_head = prefix_buckets_[b];
        page_prefix_prev_[pidx] = kInvalidPage;
        page_prefix_next_[pidx] = old_head;
        if (old_head != kInvalidPage) {
            page_prefix_prev_[static_cast<size_t>(old_head)] = page;
        }
        prefix_buckets_[b] = page;
        ++prefix_entry_count_;
    }
    s.hashed_full_pages = full_pages;
    s.hashed_prev_hash = prev_hash;
    s.ckpt_hashed_pages = full_pages;
    s.ckpt_hashed_prev = prev_hash;
}

uint64_t SessionPool::compute_checkpoint_hash_locked(SessionRecord& s) {
    const size_t full_pages = div_page_tokens_bounded(s.committed_pos);
    if (s.hashed_full_pages > s.ckpt_hashed_pages && s.hashed_full_pages <= full_pages) {
        s.ckpt_hashed_pages = s.hashed_full_pages;
        s.ckpt_hashed_prev = s.hashed_prev_hash;
    }
    uint64_t prev_hash = s.ckpt_hashed_prev;
    for (size_t i = s.ckpt_hashed_pages; i < full_pages; ++i) {
        const size_t start = i * cfg_.page_tokens;
        const std::span<const int32_t> slice(s.tokens.data() + start, cfg_.page_tokens);
        prev_hash = hash_block(prev_hash, s.config_hash, slice);
    }
    s.ckpt_hashed_pages = full_pages;
    s.ckpt_hashed_prev = prev_hash;

    const size_t tail_start = full_pages * cfg_.page_tokens;
    const size_t tail_len = s.committed_pos - tail_start;
    if (tail_len == 0) {
        return (full_pages == 0) ? hash_block(0, s.config_hash, {}) : prev_hash;
    }
    const std::span<const int32_t> tail(s.tokens.data() + tail_start, tail_len);
    return hash_block(prev_hash, s.config_hash, tail);
}

SessionId SessionPool::create_session(uint64_t config_hash, SessionId requested_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    SessionId id = requested_id;
    if (id == kInvalidSession) {
        while (contains_session_locked(next_session_id_) || next_session_id_ == kInvalidSession) {
            ++next_session_id_;
        }
        id = next_session_id_++;
    } else if (contains_session_locked(id)) {
        return kInvalidSession;
    }
    auto rec = std::make_unique<SessionRecord>();
    rec->id = id;
    rec->config_hash = (config_hash == 0) ? cfg_.config_hash : config_hash;
    rec->last_access_tick = next_tick();
    SessionRecord* raw = insert_session_locked(std::move(rec));
    append_session_lru_locked(raw);
    bump_mutation_epoch_locked();
    return id;
}

bool SessionPool::destroy_session(SessionId id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!contains_session_locked(id)) return false;
    erase_session_locked(id);
    return true;
}

bool SessionPool::has_session(SessionId id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return contains_session_locked(id);
}

std::optional<SessionView> SessionPool::inspect_session(SessionId id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const SessionRecord* s = find_session_locked(id);
    if (s == nullptr) return std::nullopt;
    return SessionView{
        .id = s->id,
        .parent_id = s->parent_id,
        .config_hash = s->config_hash,
        .committed_pos = s->committed_pos,
        .pending_token = s->pending_token,
        .page_count = s->pages.size(),
        .state_slot = s->state_slot,
        .state_valid = s->state_valid,
        .active = s->active,
        .pinned = s->pinned,
        .last_access_tick = s->last_access_tick,
        .checkpoint_count = s->checkpoints.size(),
    };
}

std::vector<int32_t> SessionPool::session_tokens(SessionId id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const SessionRecord* s = find_session_locked(id);
    if (s == nullptr) return {};
    return s->tokens;
}

std::vector<PageId> SessionPool::session_pages(SessionId id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const SessionRecord* s = find_session_locked(id);
    if (s == nullptr) return {};
    return s->pages;
}

std::vector<StateSnapshot> SessionPool::session_checkpoints(SessionId id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const SessionRecord* s = find_session_locked(id);
    if (s == nullptr) return {};
    return s->checkpoints;
}

bool SessionPool::set_active(SessionId id, bool active) {
    std::lock_guard<std::mutex> lock(mutex_);
    SessionRecord* s = find_session_locked(id);
    if (s == nullptr) return false;
    if (s->active != active) bump_mutation_epoch_locked();
    set_session_protection_locked(*s, active, s->pinned);
    touch_session_lru_locked(s);
    return true;
}

bool SessionPool::set_pinned(SessionId id, bool pinned) {
    std::lock_guard<std::mutex> lock(mutex_);
    SessionRecord* s = find_session_locked(id);
    if (s == nullptr) return false;
    set_session_protection_locked(*s, s->active, pinned);
    touch_session_lru_locked(s);
    return true;
}

bool SessionPool::set_awaiting_delivery(SessionId id, bool pending) {
    std::lock_guard<std::mutex> lock(mutex_);
    SessionRecord* s = find_session_locked(id);
    if (s == nullptr) return false;
    if (s->awaiting_delivery != pending) {
        s->awaiting_delivery = pending;
        if (pending) set_session_protection_locked(*s, false, false);
        bump_mutation_epoch_locked();
    }
    return true;
}

void SessionPool::record_prefix_match_stats_locked(const PrefixMatch& match) const noexcept {
    ++stats_.total_prefix_lookups;
    if (match.kind == PrefixMatchKind::ExactResidentTail) {
        ++stats_.resident_tail_hits;
        ++stats_.prefix_hits;
        stats_.prefix_tokens_matched += match.matched_tokens;
        stats_.total_tokens_saved_by_tail += match.resident_tail_saved_tokens;
    } else if (match.kind == PrefixMatchKind::CheckpointStateHit) {
        ++stats_.checkpoint_hits;
        ++stats_.prefix_hits;
        stats_.prefix_tokens_matched += match.matched_tokens;
        stats_.total_tokens_saved_by_tail += match.resident_tail_saved_tokens;
    } else if (match.kind == PrefixMatchKind::AlignedPrefixHit) {
        ++stats_.aligned_prefix_hits;
        ++stats_.prefix_hits;
        stats_.prefix_tokens_matched += match.matched_tokens;
    } else {
        ++stats_.prefix_misses;
    }
}

void SessionPool::record_prefix_match_stats(const PrefixMatch& match) const {
    std::lock_guard<std::mutex> lock(mutex_);
    record_prefix_match_stats_locked(match);
}

PrefixMatch SessionPool::lookup_prefix(std::span<const int32_t> prompt_tokens,
                                       uint64_t config_hash,
                                       SessionId preferred_session,
                                       bool record_stats,
                                       bool require_idle_full_tail) const {
    const uint64_t eff_cfg = (config_hash == 0) ? cfg_.config_hash : config_hash;
    const size_t prompt_len = prompt_tokens.size();
    const int32_t* prompt_ptr = prompt_tokens.data();

    const auto align_mod = [this](size_t tokens) noexcept -> size_t {
        return cfg_.vllm_align_tokens > 0 ? (tokens % cfg_.vllm_align_tokens) : 0;
    };

    auto make_empty_match = [&]() -> PrefixMatch {
        PrefixMatch m;
        m.recompute_tokens = prompt_len;
        m.aligned_vllm_recompute_tokens =
            (cfg_.vllm_align_tokens > 0 && prompt_len >= cfg_.vllm_align_tokens)
                ? align_mod(prompt_len)
                : prompt_len;
        return m;
    };

    std::unique_lock<std::mutex> lock(mutex_);
    PrefixMatch best = make_empty_match();

    auto run_resident_and_checkpoint_search = [&]() -> bool {
        // 1. Check Exact Resident Tail (eliminates alignment tail recomputation).
        if (cfg_.enable_resident_tail && prompt_len > 0 && session_count_ > 0) {
            const SessionRecord* best_tail = nullptr;
            size_t best_tail_tokens = 0;

            auto consider_tail = [&](const SessionRecord& s) {
                if (s.awaiting_delivery) return;
                if (cfg_.uses_resident_states) {
                    if (!s.state_valid || s.state_slot == kInvalidStateSlot) return;
                }
                if (s.config_hash != eff_cfg) return;
                const size_t cpos = s.committed_pos;
                if (cpos == 0 || cpos > prompt_len || cpos <= best_tail_tokens) return;
                // Newly attached siblings sit at the head of the anchor chain until
                // their first decode commit. Keep scanning for the idle snapshot.
                if (require_idle_full_tail && cpos == prompt_len && s.active) return;
                if (pages_for_tokens(cpos) > s.pages.size()) return;
                if (!tokens_equal_fast_reject(s.tokens.data(), prompt_ptr, cpos)) return;
                best_tail = &s;
                best_tail_tokens = cpos;
            };

            if (preferred_session != kInvalidSession) {
                if (const SessionRecord* pref = find_session_locked(preferred_session)) {
                    consider_tail(*pref);
                }
            }
            // Always scan remaining resident sessions unless preferred_session already matched
            // the entire prompt (prevents a shorter ancestor preferred_session from masking a
            // longer resident tail; cpos <= best_tail_tokens fast-rejects in nanoseconds).
            if (best_tail_tokens < prompt_len) {
                // O(1) anchor hash index lookup (exact equality still verified via tokens_equal_fast_reject).
                if (prompt_len >= kPrefixAnchorTokens) {
                    const uint32_t lb = static_cast<uint32_t>(
                        hash_anchor_prefix(eff_cfg, prompt_ptr, kPrefixAnchorTokens) &
                        tail_anchor_mask_);
                    for (const SessionRecord* s = tail_anchor_buckets_[lb]; s != nullptr;
                         s = s->anchor_next) {
                        consider_tail(*s);
                        if (best_tail_tokens == prompt_len) break;
                    }
                }
                if (best_tail_tokens + 1u < kPrefixAnchorTokens) {
                    const uint32_t sb = static_cast<uint32_t>(
                        hash_anchor_prefix(eff_cfg, prompt_ptr, 1u) & short_anchor_mask_);
                    for (const SessionRecord* s = short_anchor_buckets_[sb]; s != nullptr;
                         s = s->anchor_next) {
                        consider_tail(*s);
                        if (best_tail_tokens == prompt_len) break;
                    }
                }
            }
            if (best_tail != nullptr) {
                const size_t needed_pages = pages_for_tokens(best_tail_tokens);
                best.kind = PrefixMatchKind::ExactResidentTail;
                best.source_session = best_tail->id;
                best.matched_tokens = best_tail_tokens;
                best.matched_full_pages = div_page_tokens(best_tail_tokens);
                best.recompute_tokens = prompt_len - best_tail_tokens;
                best.aligned_vllm_recompute_tokens = align_mod(best_tail_tokens);
                best.resident_tail_saved_tokens = align_mod(best_tail_tokens);
                best.state_slot = cfg_.uses_resident_states ? best_tail->state_slot : kInvalidStateSlot;
                best.shared_pages.assign(
                    best_tail->pages.begin(),
                    best_tail->pages.begin() + static_cast<ptrdiff_t>(needed_pages));
                return true;
            }
        }

        // 2. Check retained checkpoints for longest exact state+KV match.
        if (cfg_.uses_resident_states && cfg_.enable_checkpoints && total_checkpoints_ > 0 &&
            prompt_len > 0) {
            const SessionRecord* best_ckpt_rec = nullptr;
            const StateSnapshot* best_ckpt = nullptr;
            size_t best_ckpt_tokens = 0;

            auto consider_ckpt_session = [&](const SessionRecord& s) {
                if (s.awaiting_delivery || s.checkpoints.empty() || s.config_hash != eff_cfg) return;
                for (const auto& ckpt : s.checkpoints) {
                    if (ckpt.config_hash != eff_cfg || ckpt.slot == kInvalidStateSlot) continue;
                    const size_t cpos = ckpt.committed_pos;
                    if (cpos == 0 || cpos > prompt_len || cpos <= best_ckpt_tokens) continue;
                    if (cpos > s.tokens.size()) continue;
                    if (pages_for_tokens(cpos) > s.pages.size()) continue;
                    if (!tokens_equal_fast_reject(s.tokens.data(), prompt_ptr, cpos)) continue;
                    best_ckpt_rec = &s;
                    best_ckpt = &ckpt;
                    best_ckpt_tokens = cpos;
                }
            };
            if (prompt_len >= kPrefixAnchorTokens) {
                const uint32_t lb = static_cast<uint32_t>(
                    hash_anchor_prefix(eff_cfg, prompt_ptr, kPrefixAnchorTokens) & tail_anchor_mask_);
                for (const SessionRecord* s = tail_anchor_buckets_[lb]; s != nullptr;
                     s = s->anchor_next) {
                    consider_ckpt_session(*s);
                    if (best_ckpt_tokens == prompt_len) break;
                }
            }
            if (best_ckpt_tokens + 1u < kPrefixAnchorTokens) {
                const uint32_t sb = static_cast<uint32_t>(
                    hash_anchor_prefix(eff_cfg, prompt_ptr, 1u) & short_anchor_mask_);
                for (const SessionRecord* s = short_anchor_buckets_[sb]; s != nullptr;
                     s = s->anchor_next) {
                    consider_ckpt_session(*s);
                    if (best_ckpt_tokens == prompt_len) break;
                }
            }

            if (best_ckpt_rec != nullptr) {
                const size_t needed_pages = pages_for_tokens(best_ckpt_tokens);
                best.kind = PrefixMatchKind::CheckpointStateHit;
                best.source_session = best_ckpt_rec->id;
                best.matched_tokens = best_ckpt_tokens;
                best.matched_full_pages = div_page_tokens(best_ckpt_tokens);
                best.recompute_tokens = prompt_len - best_ckpt_tokens;
                best.aligned_vllm_recompute_tokens = align_mod(best_ckpt_tokens);
                best.resident_tail_saved_tokens = align_mod(best_ckpt_tokens);
                best.state_slot = best_ckpt->slot;
                best.shared_pages.assign(
                    best_ckpt_rec->pages.begin(),
                    best_ckpt_rec->pages.begin() + static_cast<ptrdiff_t>(needed_pages));
            }
        }
        return false;
    };

    if (run_resident_and_checkpoint_search()) {
        if (record_stats) {
            record_prefix_match_stats_locked(best);
        }
        return best;
    }

    // 3. Check page-aligned prefix block hash table (exact token verification).
    // Compute per-page chained hashes OUTSIDE mutex_ so long prompts (up to 1M tokens)
    // do not block concurrent decode commits / prepare_write calls.
    if (cfg_.enable_prefix_cache && prefix_entry_count_ > 0 && prompt_len >= cfg_.page_tokens) {
        const size_t max_full = div_page_tokens(prompt_len);
        if (max_full * cfg_.page_tokens > best.matched_tokens) {
            const uint64_t epoch_before = mutation_epoch_.load(std::memory_order_relaxed);
            lock.unlock();

            std::vector<PrefixKey> keys;
            keys.reserve(max_full);
            uint64_t prev_hash = 0;
            for (size_t i = 0; i < max_full; ++i) {
                const auto slice = prompt_tokens.subspan(i * cfg_.page_tokens, cfg_.page_tokens);
                const uint64_t bhash = hash_block(prev_hash, eff_cfg, slice);
                keys.push_back(PrefixKey{prev_hash, bhash, eff_cfg});
                prev_hash = bhash;
            }

            lock.lock();
            if (mutation_epoch_.load(std::memory_order_relaxed) != epoch_before) {
                best = make_empty_match();
                if (run_resident_and_checkpoint_search()) {
                    if (record_stats) {
                        record_prefix_match_stats_locked(best);
                    }
                    return best;
                }
            }

            if (prefix_entry_count_ > 0 && max_full * cfg_.page_tokens > best.matched_tokens) {
                std::vector<PageId> matched_pages;
                for (size_t i = 0; i < max_full; ++i) {
                    const auto slice = prompt_tokens.subspan(i * cfg_.page_tokens, cfg_.page_tokens);
                    const PageId found = find_prefix_page_locked(keys[i], slice);
                    if (found == kInvalidPage) break;
                    if (matched_pages.empty()) {
                        matched_pages.reserve(max_full);
                    }
                    matched_pages.push_back(found);
                }
                const size_t page_matched_tokens = matched_pages.size() * cfg_.page_tokens;
                if (page_matched_tokens > best.matched_tokens) {
                    best.kind = PrefixMatchKind::AlignedPrefixHit;
                    best.source_session = kInvalidSession;
                    best.matched_tokens = page_matched_tokens;
                    best.matched_full_pages = matched_pages.size();
                    best.recompute_tokens = prompt_len - page_matched_tokens;
                    best.aligned_vllm_recompute_tokens = align_mod(page_matched_tokens);
                    best.resident_tail_saved_tokens = 0;
                    best.state_slot = kInvalidStateSlot;
                    best.shared_pages = std::move(matched_pages);
                }
            }
        }
    }

    if (record_stats) {
        record_prefix_match_stats_locked(best);
    }
    return best;
}

PrefixReservation SessionPool::prefix_reservation(const PrefixMatch& match) const {
    if (match.kind == PrefixMatchKind::Miss || match.matched_tokens == 0) return {};
    std::lock_guard<std::mutex> lock(mutex_);
    constexpr PrefixReservation invalid{0, 0, false};
    const size_t n = pages_for_tokens(match.matched_tokens);
    if (match.matched_tokens > cfg_.max_seq_len || match.shared_pages.size() < n) return invalid;

    PrefixReservation reservation;
    const SessionRecord* source = nullptr;
    if (match.kind == PrefixMatchKind::AlignedPrefixHit) {
        if (match.matched_tokens % cfg_.page_tokens != 0) return invalid;
    } else {
        source = find_session_locked(match.source_session);
        if (!source || source->awaiting_delivery || source->committed_pos < match.matched_tokens ||
            source->pages.size() < n) {
            return invalid;
        }
        if (match.kind == PrefixMatchKind::ExactResidentTail) {
            if (source->committed_pos != match.matched_tokens ||
                (cfg_.uses_resident_states &&
                 (!source->state_valid || source->state_slot != match.state_slot))) return invalid;
        } else if (match.kind != PrefixMatchKind::CheckpointStateHit ||
                   std::none_of(source->checkpoints.begin(), source->checkpoints.end(),
                                [&](const StateSnapshot& snapshot) {
                                    return snapshot.slot == match.state_slot &&
                                           snapshot.committed_pos == match.matched_tokens;
                                })) {
            return invalid;
        }
        if (cfg_.uses_resident_states) {
            const size_t slot = static_cast<size_t>(match.state_slot);
            if (slot >= max_state_slots_ || state_refcounts_[slot] <= 0) return invalid;
            reservation.state_slots = state_protected_refs_[slot] == 0 ? 1u : 0u;
        }
    }

    // Live session pages are unique by construction. Cached-only hits may
    // refer to unreferenced pages that are still in the prefix table.
    const uint32_t mark = source ? 0 : next_page_mark_gen_locked();
    for (size_t i = 0; i < n; ++i) {
        const size_t p = static_cast<size_t>(match.shared_pages[i]);
        if (p >= max_pages_) return invalid;
        if (source) {
            if (source->pages[i] != match.shared_pages[i]) return invalid;
        } else {
            if (!page_has_prefix_key_[p] || page_mark_[p] == mark) return invalid;
            page_mark_[p] = mark;
        }
        if (page_protected_refs_[p] == 0) ++reservation.pages;
    }
    return reservation;
}

bool SessionPool::attach_prefix(SessionId dst_session,
                                const PrefixMatch& match,
                                std::span<const int32_t> prompt_tokens,
                                std::string* error) {
    // For AlignedPrefixHit, precompute chained per-page hashes OUTSIDE mutex_ so
    // long prompts do not stall concurrent session operations.
    std::vector<PrefixKey> precomputed_aligned_keys;
    uint64_t precomputed_cfg_hash = 0;
    if (match.kind == PrefixMatchKind::AlignedPrefixHit &&
        match.matched_tokens > 0 &&
        match.matched_tokens <= prompt_tokens.size() &&
        prompt_tokens.size() <= cfg_.max_seq_len &&
        (match.matched_tokens % cfg_.page_tokens) == 0) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const SessionRecord* dst_ptr = find_session_locked(dst_session);
            if (dst_ptr == nullptr) {
                set_error(error, "destination session not found");
                return false;
            }
            precomputed_cfg_hash = dst_ptr->config_hash;
        }
        const size_t needed_pages = pages_for_tokens(match.matched_tokens);
        if (match.shared_pages.size() >= needed_pages) {
            precomputed_aligned_keys.reserve(needed_pages);
            uint64_t prev_hash = 0;
            for (size_t i = 0; i < needed_pages; ++i) {
                const auto slice = prompt_tokens.subspan(i * cfg_.page_tokens, cfg_.page_tokens);
                const uint64_t bhash = hash_block(prev_hash, precomputed_cfg_hash, slice);
                precomputed_aligned_keys.push_back(PrefixKey{prev_hash, bhash, precomputed_cfg_hash});
                prev_hash = bhash;
            }
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    SessionRecord* dst_ptr = find_session_locked(dst_session);
    if (dst_ptr == nullptr) {
        set_error(error, "destination session not found");
        return false;
    }
    if (match.matched_tokens > prompt_tokens.size()) {
        set_error(error, "prefix match exceeds prompt token length");
        return false;
    }
    if (prompt_tokens.size() > cfg_.max_seq_len) {
        set_error(error, "prompt exceeds max_seq_len");
        return false;
    }
    SessionRecord& dst = *dst_ptr;
    if (match.kind == PrefixMatchKind::Miss || match.matched_tokens == 0) {
        touch_session_lru_locked(&dst);
        return true;
    }

    // Resuming the exact same session in place: validate without double-retaining.
    if (match.kind == PrefixMatchKind::ExactResidentTail &&
        match.source_session == dst_session) {
        const bool state_ok = !cfg_.uses_resident_states ||
                              (dst.state_slot == match.state_slot && dst.state_valid);
        if (!dst.awaiting_delivery && dst.committed_pos == match.matched_tokens && state_ok &&
            tokens_equal(dst.tokens, prompt_tokens.subspan(0, match.matched_tokens))) {
            touch_session_lru_locked(&dst);
            return true;
        }
        set_error(error, "stale resident tail match for session");
        return false;
    }

    const size_t needed_pages = pages_for_tokens(match.matched_tokens);
    if (match.shared_pages.size() < needed_pages) {
        set_error(error, "prefix match missing required KV pages");
        return false;
    }

    // Validate page bounds & uniqueness with zero-allocation generation marker.
    const uint32_t mark = next_page_mark_gen_locked();
    for (size_t i = 0; i < needed_pages; ++i) {
        const PageId p = match.shared_pages[i];
        if (p < 0 || static_cast<size_t>(p) >= max_pages_) {
            set_error(error, "prefix match contains out-of-range page");
            return false;
        }
        const size_t pidx = static_cast<size_t>(p);
        if (page_mark_[pidx] == mark) {
            set_error(error, "prefix match contains duplicate KV page");
            return false;
        }
        page_mark_[pidx] = mark;
    }

    size_t attached_hashed_full_pages = 0;
    uint64_t attached_hashed_prev_hash = 0;
    size_t attached_ckpt_hashed_pages = 0;
    uint64_t attached_ckpt_hashed_prev = 0;

    if (match.kind == PrefixMatchKind::AlignedPrefixHit) {
        if (match.matched_tokens % cfg_.page_tokens != 0) {
            set_error(error, "aligned prefix match is not page-aligned");
            return false;
        }
        const bool use_precomputed =
            (precomputed_aligned_keys.size() == needed_pages &&
             precomputed_cfg_hash == dst.config_hash);
        uint64_t prev_hash = 0;
        for (size_t i = 0; i < needed_pages; ++i) {
            const PageId p = match.shared_pages[i];
            const size_t pidx = static_cast<size_t>(p);
            if (!page_has_prefix_key_[pidx] ||
                (page_refcounts_[pidx] <= 0 && !page_is_cached_free_[pidx])) {
                set_error(error, "aligned prefix page was evicted");
                return false;
            }
            const auto slice = prompt_tokens.subspan(i * cfg_.page_tokens, cfg_.page_tokens);
            PrefixKey expected_key{};
            if (use_precomputed) {
                expected_key = precomputed_aligned_keys[i];
            } else {
                const uint64_t bhash = hash_block(prev_hash, dst.config_hash, slice);
                expected_key = PrefixKey{prev_hash, bhash, dst.config_hash};
            }
            if (!(page_prefix_key_[pidx] == expected_key)) {
                set_error(error, "aligned prefix page key or config_hash mismatch (stale match)");
                return false;
            }
            if (!tokens_equal(page_prefix_tokens_[pidx], slice)) {
                set_error(error, "aligned prefix page token mismatch (stale match)");
                return false;
            }
            prev_hash = expected_key.block_hash;
        }
        attached_hashed_full_pages = needed_pages;
        attached_hashed_prev_hash = prev_hash;
        attached_ckpt_hashed_pages = needed_pages;
        attached_ckpt_hashed_prev = prev_hash;
    } else {
        const SessionRecord* src_ptr = find_session_locked(match.source_session);
        if (src_ptr == nullptr) {
            set_error(error, "prefix match source session no longer exists");
            return false;
        }
        const SessionRecord& src = *src_ptr;
        if (src.awaiting_delivery) {
            set_error(error, "prefix match source is awaiting delivery");
            return false;
        }
        if (src.config_hash != dst.config_hash) {
            set_error(error, "prefix match config_hash mismatch");
            return false;
        }
        if (src.pages.size() < needed_pages || src.committed_pos < match.matched_tokens) {
            set_error(error, "prefix match source session rolled back or truncated");
            return false;
        }
        for (size_t i = 0; i < needed_pages; ++i) {
            const PageId p = match.shared_pages[i];
            if (page_refcounts_[static_cast<size_t>(p)] <= 0 || src.pages[i] != p) {
                set_error(error, "prefix match page is stale or no longer live");
                return false;
            }
        }
        if (!tokens_equal(std::span<const int32_t>(src.tokens.data(), match.matched_tokens),
                          prompt_tokens.subspan(0, match.matched_tokens))) {
            set_error(error, "prefix match source session tokens diverged");
            return false;
        }
        if (match.kind == PrefixMatchKind::ExactResidentTail) {
            if (cfg_.uses_resident_states) {
                if (!src.state_valid || src.committed_pos != match.matched_tokens ||
                    src.state_slot == kInvalidStateSlot || src.state_slot != match.state_slot) {
                    set_error(error, "resident tail match is stale");
                    return false;
                }
            } else if (src.committed_pos != match.matched_tokens) {
                set_error(error, "resident tail match is stale");
                return false;
            }
        } else if (match.kind == PrefixMatchKind::CheckpointStateHit) {
            bool found_ckpt = false;
            for (const auto& ckpt : src.checkpoints) {
                if (ckpt.committed_pos == match.matched_tokens &&
                    ckpt.slot == match.state_slot &&
                    ckpt.slot != kInvalidStateSlot &&
                    ckpt.config_hash == dst.config_hash) {
                    found_ckpt = true;
                    break;
                }
            }
            if (!found_ckpt) {
                set_error(error, "checkpoint match was evicted or invalidated");
                return false;
            }
        }
        const size_t matched_full_pages = div_page_tokens(match.matched_tokens);
        if (src.hashed_full_pages <= matched_full_pages) {
            attached_hashed_full_pages = src.hashed_full_pages;
            attached_hashed_prev_hash = src.hashed_prev_hash;
        }
        if (src.ckpt_hashed_pages <= matched_full_pages) {
            attached_ckpt_hashed_pages = src.ckpt_hashed_pages;
            attached_ckpt_hashed_prev = src.ckpt_hashed_prev;
        } else {
            attached_ckpt_hashed_pages = attached_hashed_full_pages;
            attached_ckpt_hashed_prev = attached_hashed_prev_hash;
        }
    }

    // Validate state slot when attaching a state-bearing hit.
    const bool attach_state =
        cfg_.uses_resident_states &&
        (match.kind == PrefixMatchKind::ExactResidentTail ||
         match.kind == PrefixMatchKind::CheckpointStateHit) &&
        match.state_slot != kInvalidStateSlot;
    if (attach_state) {
        if (match.state_slot < 0 ||
            static_cast<size_t>(match.state_slot) >= max_state_slots_ ||
            state_refcounts_[static_cast<size_t>(match.state_slot)] <= 0) {
            set_error(error, "state slot from match is no longer live");
            return false;
        }
    }

    // Allocate new vectors before mutating dst for strong exception safety.
    std::vector<PageId> new_pages;
    new_pages.reserve(needed_pages);
    for (size_t i = 0; i < needed_pages; ++i) {
        new_pages.push_back(match.shared_pages[i]);
    }
    std::vector<int32_t> new_tokens(
        prompt_tokens.begin(),
        prompt_tokens.begin() + static_cast<ptrdiff_t>(match.matched_tokens));

    // Retain new resources BEFORE releasing dst's previous resources so any
    // self-overlap (shared pages or dst's own checkpoint slot) never drops a
    // refcount to 0 and corrupts plain_free_pages_ or free_state_slots_.
    const bool dst_prot = is_protected(dst);
    for (PageId p : new_pages) {
        retain_page(p);
        if (dst_prot) protect_page_locked(p);
    }
    if (attach_state) {
        retain_state(match.state_slot);
        if (dst_prot) protect_state_locked(match.state_slot);
    }

    total_checkpoints_ -= dst.checkpoints.size();
    for (const auto& ckpt : dst.checkpoints) {
        if (ckpt.slot != kInvalidStateSlot) {
            if (dst_prot) unprotect_state_locked(ckpt.slot);
            release_state(ckpt.slot);
        }
    }
    dst.checkpoints.clear();
    if (dst.state_slot != kInvalidStateSlot) {
        if (dst_prot) unprotect_state_locked(dst.state_slot);
        release_state(dst.state_slot);
        dst.state_slot = kInvalidStateSlot;
    }
    for (PageId p : dst.pages) {
        if (dst_prot) unprotect_page_locked(p);
        release_page(p);
    }

    dst.pages.swap(new_pages);
    if (attach_state) {
        dst.state_slot = match.state_slot;
        dst.state_valid = true;
    } else {
        dst.state_slot = kInvalidStateSlot;
        dst.state_valid = !cfg_.uses_resident_states;
    }
    dst.tokens.swap(new_tokens);
    dst.committed_pos = match.matched_tokens;
    dst.pending_token.reset();
    dst.hashed_full_pages = attached_hashed_full_pages;
    dst.hashed_prev_hash = attached_hashed_prev_hash;
    dst.ckpt_hashed_pages = attached_ckpt_hashed_pages;
    dst.ckpt_hashed_prev = attached_ckpt_hashed_prev;
    sync_session_anchor_locked(dst);
    touch_session_lru_locked(&dst);
    bump_mutation_epoch_locked();
    return true;
}

SessionId SessionPool::fork_session(SessionId parent_id,
                                    SessionId child_id,
                                    std::string* error,
                                    ForkPages pages) {
    std::lock_guard<std::mutex> lock(mutex_);
    SessionRecord* parent_ptr = find_session_locked(parent_id);
    if (parent_ptr == nullptr) {
        set_error(error, "parent session not found");
        return kInvalidSession;
    }
    SessionRecord& parent = *parent_ptr;
    if (parent.awaiting_delivery) {
        set_error(error, "cannot fork a session awaiting delivery");
        return kInvalidSession;
    }
    if (child_id == kInvalidSession) {
        while (contains_session_locked(next_session_id_) || next_session_id_ == kInvalidSession) {
            ++next_session_id_;
        }
        child_id = next_session_id_++;
    } else if (contains_session_locked(child_id)) {
        set_error(error, "child session id already exists");
        return kInvalidSession;
    }

    auto child = std::make_unique<SessionRecord>();
    child->id = child_id;
    child->parent_id = parent_id;
    child->config_hash = parent.config_hash;
    child->committed_pos = parent.committed_pos;
    child->pending_token.reset();
    child->tokens = parent.tokens;
    const size_t count = pages == ForkPages::CommittedOnly
        ? pages_for_tokens(parent.committed_pos) : parent.pages.size();
    if (count > parent.pages.size()) {
        set_error(error, "committed prefix exceeds the parent page table");
        return kInvalidSession;
    }
    child->pages.assign(parent.pages.begin(), parent.pages.begin() + count);
    child->state_slot = parent.state_slot;
    child->state_valid = parent.state_valid;
    child->active = false;
    child->pinned = false;
    child->hashed_full_pages = parent.hashed_full_pages;
    child->hashed_prev_hash = parent.hashed_prev_hash;
    child->ckpt_hashed_pages = parent.ckpt_hashed_pages;
    child->ckpt_hashed_prev = parent.ckpt_hashed_prev;

    // Ensure session table has capacity BEFORE retaining pages/state so OOM cannot leak refcounts.
    if ((session_count_ + 1) * 2 > session_table_.size()) {
        grow_session_table_locked();
    }

    touch_session_lru_locked(&parent);
    child->last_access_tick = parent.last_access_tick;

    // 写时复制共享：只增加引用计数，不复制任何 KV 页或状态字节。
    for (PageId p : child->pages) {
        retain_page(p);
    }
    if (child->state_slot != kInvalidStateSlot) {
        retain_state(child->state_slot);
    }
    SessionRecord* raw_child = insert_session_locked(std::move(child));
    sync_session_anchor_locked(*raw_child);
    append_session_lru_locked(raw_child);
    ++stats_.cow_forks;
    bump_mutation_epoch_locked();
    return child_id;
}

std::optional<WritePlan> SessionPool::prepare_write(SessionId id,
                                                    size_t write_end_pos,
                                                    std::string* error) {
    std::optional<WritePlan> out(std::in_place);
    if (!prepare_write_into(id, write_end_pos, *out, error)) {
        return std::nullopt;
    }
    return out;
}

bool SessionPool::prepare_write_into(SessionId id,
                                     size_t write_end_pos,
                                     WritePlan& out,
                                     std::string* error) {
    std::lock_guard<std::mutex> lock(mutex_);
    SessionRecord* s_ptr = find_session_locked(id);
    if (s_ptr == nullptr) [[unlikely]] {
        set_error(error, "session not found");
        return false;
    }
    if (write_end_pos > cfg_.max_seq_len) [[unlikely]] {
        set_error(error,
                  ("write_end_pos exceeds max_seq_len (" + std::to_string(cfg_.max_seq_len) + ")").c_str());
        return false;
    }
    SessionRecord& s = *s_ptr;
    const size_t target_pages =
        (write_end_pos == 0) ? 0u : (1u + div_page_tokens_bounded(write_end_pos - 1));
    if (target_pages > max_pages_) [[unlikely]] {
        set_error(error, "write_end_pos exceeds KV page pool capacity");
        return false;
    }

    const size_t tail_idx = div_page_tokens_bounded(s.committed_pos);
    const size_t partial = s.committed_pos - tail_idx * cfg_.page_tokens;
    const bool needs_tail_cow =
        (partial != 0 && write_end_pos > s.committed_pos && tail_idx < s.pages.size()) &&
        (page_refcounts_[static_cast<size_t>(s.pages[tail_idx])] > 1 ||
         page_has_prefix_key_[static_cast<size_t>(s.pages[tail_idx])]);

    // Pre-allocated uncommitted pages in [first_uncommitted, min(s.pages.size(), target_pages))
    // that are shared or prefix-cached must be replaced with fresh exclusive pages before writing.
    const size_t first_uncommitted = (partial == 0) ? tail_idx : (tail_idx + 1);
    const size_t check_end = std::min(s.pages.size(), target_pages);
    size_t trailing_replacements_needed = 0;
    for (size_t idx = first_uncommitted; idx < check_end; ++idx) {
        const PageId p = s.pages[idx];
        if (page_refcounts_[static_cast<size_t>(p)] > 1 ||
            page_has_prefix_key_[static_cast<size_t>(p)]) {
            ++trailing_replacements_needed;
        }
    }
    const size_t appended_pages_needed =
        (s.pages.size() < target_pages) ? (target_pages - s.pages.size()) : 0;
    const size_t additional_pages_needed =
        (needs_tail_cow ? 1u : 0u) + trailing_replacements_needed + appended_pages_needed;
    const bool needs_new_state =
        cfg_.uses_resident_states &&
        (s.state_slot == kInvalidStateSlot ||
         state_refcounts_[static_cast<size_t>(s.state_slot)] > 1);
    const size_t additional_states_needed = needs_new_state ? 1u : 0u;

    // Steady-state decode fast path: exclusive state & pages already allocated.
    // Reuses `out`'s existing vector buffers to avoid per-step heap churn.
    if (additional_pages_needed == 0 && additional_states_needed == 0) [[likely]] {
        touch_session_lru_locked(&s);
        out.page_copies.clear();
        out.state_copy.reset();
        out.newly_allocated_pages.clear();
        out.target_state_slot = s.state_slot;
        out.target_pages.resize(s.pages.size());
        if (!s.pages.empty()) {
            std::memcpy(out.target_pages.data(), s.pages.data(),
                        s.pages.size() * sizeof(PageId));
        }
        return true;
    }

    if (additional_states_needed > 0 && max_state_slots_ == 0) {
        set_error(error, "state slot budget exhausted (max_state_slots == 0)");
        return false;
    }

    // Exact upfront reclaimability check so impossible/OOM requests fail cleanly
    // WITHOUT needlessly evicting innocent idle sessions, checkpoints, or prefix cache pages.
    if (additional_states_needed > free_state_slots_.size()) {
        const uint32_t mark = next_state_mark_gen_locked();
        size_t non_reclaimable_states = 0;
        for (const SessionRecord* rec = session_lru_head_; rec != nullptr; rec = rec->lru_next) {
            if (rec->state_slot != kInvalidStateSlot &&
                (rec->active || rec->pinned || rec->id == id)) {
                const size_t idx = static_cast<size_t>(rec->state_slot);
                if (state_mark_[idx] != mark) {
                    state_mark_[idx] = mark;
                    ++non_reclaimable_states;
                }
            }
            if (rec->pinned) {
                for (const auto& ckpt : rec->checkpoints) {
                    if (ckpt.slot != kInvalidStateSlot) {
                        const size_t idx = static_cast<size_t>(ckpt.slot);
                        if (state_mark_[idx] != mark) {
                            state_mark_[idx] = mark;
                            ++non_reclaimable_states;
                        }
                    }
                }
            }
        }
        for (size_t i = 0; i < max_state_slots_; ++i) {
            if (scratch_state_refcounts_[i] > 0 && state_mark_[i] != mark) {
                ++non_reclaimable_states;
            }
        }
        if (additional_states_needed > max_state_slots_ - non_reclaimable_states) {
            set_error(error, "state slot budget exhausted (all slots pinned or active)");
            return false;
        }
    }

    if (additional_pages_needed > plain_free_pages_.size() + cached_free_count_) {
        size_t non_reclaimable_pages = protected_pages_count_;
        if (!is_protected(s)) {
            for (PageId p : s.pages) {
                if (page_protected_refs_[static_cast<size_t>(p)] == 0) {
                    ++non_reclaimable_pages;
                }
            }
        }
        if (additional_pages_needed > max_pages_ - non_reclaimable_pages) {
            set_error(error, "KV page budget exhausted (all pages pinned or active)");
            return false;
        }
    }

    const bool prev_active = s.active;
    // Protect this session from self-eviction while acquiring resources, keeping
    // incremental protection refcounts consistent if alloc_state_locked() evicts
    // a checkpoint belonging to this session while active.
    set_session_protection_locked(s, true, s.pinned);
    touch_session_lru_locked(&s);

    std::optional<StateCopyOp> pending_state_copy;
    std::optional<PageCopyOp> pending_tail_copy;

    // 1. 确保拥有可写的独占状态槽（若仍被共享且有效，先做写时复制）。
    // Defer mutating s.state_slot / s.pages and releasing old resources until
    // all allocations succeed so a failed prepare_write leaves session state intact.
    StateSlotId next_state_slot = s.state_slot;
    StateSlotId allocated_state_slot = kInvalidStateSlot;
    StateSlotId deferred_release_state = kInvalidStateSlot;
    bool did_cow_state = false;

    PageId deferred_release_page = kInvalidPage;
    PageId cow_new_page = kInvalidPage;
    size_t cow_tail_idx = 0;

    struct TrailingPageReplacement {
        size_t logical_idx = 0;
        PageId old_page = kInvalidPage;
        PageId new_page = kInvalidPage;
    };
    static constexpr size_t kInlineCap = 4;
    TrailingPageReplacement inline_trailing[kInlineCap];
    size_t inline_trailing_count = 0;
    std::vector<TrailingPageReplacement> trailing_replacements;

    PageId inline_appended[kInlineCap];
    size_t inline_appended_count = 0;
    std::vector<PageId> appended_pages;

    // RAII guard ensures allocated state/pages are released and s.active / protection
    // refcounts are restored on both early return and thrown exceptions (e.g. std::bad_alloc).
    struct RollbackGuard {
        SessionPool* pool;
        SessionRecord* rec;
        bool prev_active;
        StateSlotId& allocated_state;
        PageId& cow_page;
        TrailingPageReplacement* inline_trailing_ptr;
        size_t& inline_trailing_n;
        std::vector<TrailingPageReplacement>& trailing;
        PageId* inline_appended_ptr;
        size_t& inline_appended_n;
        std::vector<PageId>& appended;
        bool armed = true;

        ~RollbackGuard() {
            if (!armed) return;
            if (allocated_state != kInvalidStateSlot) {
                pool->release_state(allocated_state);
            }
            if (cow_page != kInvalidPage) {
                pool->release_page(cow_page);
            }
            for (size_t i = 0; i < inline_trailing_n; ++i) {
                if (inline_trailing_ptr[i].new_page != kInvalidPage) {
                    pool->release_page(inline_trailing_ptr[i].new_page);
                }
            }
            for (const auto& rep : trailing) {
                if (rep.new_page != kInvalidPage) {
                    pool->release_page(rep.new_page);
                }
            }
            for (size_t i = 0; i < inline_appended_n; ++i) {
                pool->release_page(inline_appended_ptr[i]);
            }
            for (PageId fresh : appended) {
                pool->release_page(fresh);
            }
            pool->set_session_protection_locked(*rec, prev_active, rec->pinned);
        }
    } rollback_guard{this, &s, prev_active, allocated_state_slot, cow_new_page,
                     inline_trailing, inline_trailing_count, trailing_replacements,
                     inline_appended, inline_appended_count, appended_pages};

    if (cfg_.uses_resident_states) {
        if (s.state_slot == kInvalidStateSlot) {
            const StateSlotId fresh = alloc_state_locked(error);
            if (fresh == kInvalidStateSlot) {
                return false;
            }
            next_state_slot = fresh;
            allocated_state_slot = fresh;
        } else if (state_refcounts_[static_cast<size_t>(s.state_slot)] > 1) {
            const StateSlotId old_slot = s.state_slot;
            const StateSlotId new_slot = alloc_state_locked(error);
            if (new_slot == kInvalidStateSlot) {
                return false;
            }
            if (s.state_valid) {
                pending_state_copy = StateCopyOp{
                    .src_slot = old_slot,
                    .dst_slot = new_slot,
                    .committed_pos = s.committed_pos,
                };
                did_cow_state = true;
            }
            next_state_slot = new_slot;
            allocated_state_slot = new_slot;
            deferred_release_state = old_slot;
        }
    }

    // 2. 若需向共享或缓存命中的未满尾页追加数据，仅复制这一页。
    //    Completed full pages are immutable and remain shared across forks.
    //    Defer releasing old_page until after step 3 so alloc_page_locked() can
    //    never evict and recycle old_page into out.newly_allocated_pages.
    if (needs_tail_cow) {
        const PageId old_page = s.pages[tail_idx];
        const PageId new_page = alloc_page_locked(error);
        if (new_page == kInvalidPage) {
            return false;
        }
        cow_tail_idx = tail_idx;
        cow_new_page = new_page;
        deferred_release_page = old_page;
        pending_tail_copy = PageCopyOp{
            .src_page = old_page,
            .dst_page = new_page,
            .logical_page_index = tail_idx,
            .valid_tokens = partial,
        };
    }

    // 2b. Replace any shared or prefix-cached pre-allocated uncommitted trailing pages
    //     that fall inside the write range (0 committed tokens -> fresh page, no copy op).
    if (trailing_replacements_needed > 0) {
        if (trailing_replacements_needed > kInlineCap) {
            trailing_replacements.reserve(trailing_replacements_needed);
        }
        for (size_t idx = first_uncommitted; idx < check_end; ++idx) {
            const PageId old_page = s.pages[idx];
            if (page_refcounts_[static_cast<size_t>(old_page)] > 1 ||
                page_has_prefix_key_[static_cast<size_t>(old_page)]) {
                const PageId fresh = alloc_page_locked(error);
                if (fresh == kInvalidPage) {
                    return false;
                }
                const TrailingPageReplacement rep{
                    .logical_idx = idx,
                    .old_page = old_page,
                    .new_page = fresh,
                };
                if (trailing_replacements_needed <= kInlineCap) {
                    inline_trailing[inline_trailing_count++] = rep;
                } else {
                    trailing_replacements.push_back(rep);
                }
            }
        }
    }

    // 3. Allocate any new pages needed beyond current capacity.
    if (appended_pages_needed > 0) {
        if (s.pages.capacity() < target_pages) {
            s.pages.reserve(target_pages);
        }
        if (appended_pages_needed > kInlineCap) {
            appended_pages.reserve(appended_pages_needed);
        }
        for (size_t i = 0; i < appended_pages_needed; ++i) {
            const PageId fresh = alloc_page_locked(error);
            if (fresh == kInvalidPage) {
                return false;
            }
            if (appended_pages_needed <= kInlineCap) {
                inline_appended[inline_appended_count++] = fresh;
            } else {
                appended_pages.push_back(fresh);
            }
        }
    }

    const size_t total_trailing = inline_trailing_count + trailing_replacements.size();
    const size_t total_appended = inline_appended_count + appended_pages.size();

    // Reserve output vectors before committing/disarming so any bad_alloc rolls back cleanly.
    if (pending_tail_copy.has_value()) {
        out.page_copies.reserve(1);
    }
    out.newly_allocated_pages.reserve(total_trailing + total_appended);
    out.target_pages.reserve(s.pages.size() + total_appended);
    rollback_guard.armed = false;

    out.page_copies.clear();
    if (pending_tail_copy.has_value()) {
        out.page_copies.push_back(*pending_tail_copy);
    }
    out.state_copy = pending_state_copy;
    out.newly_allocated_pages.clear();

    set_session_protection_locked(s, prev_active, s.pinned);
    const bool prot = is_protected(s);

    if (allocated_state_slot != kInvalidStateSlot) {
        if (prot) protect_state_locked(allocated_state_slot);
        if (deferred_release_state != kInvalidStateSlot) {
            if (prot) unprotect_state_locked(deferred_release_state);
            release_state(deferred_release_state);
        }
    }
    s.state_slot = next_state_slot;
    if (did_cow_state) {
        ++stats_.cow_state_copies;
    }
    if (cow_new_page != kInvalidPage) {
        if (prot) {
            protect_page_locked(cow_new_page);
            unprotect_page_locked(deferred_release_page);
        }
        s.pages[cow_tail_idx] = cow_new_page;
        release_page(deferred_release_page);
        ++stats_.cow_page_copies;
    }
    auto apply_trailing = [&](const TrailingPageReplacement& rep) {
        if (prot) {
            protect_page_locked(rep.new_page);
            unprotect_page_locked(rep.old_page);
        }
        s.pages[rep.logical_idx] = rep.new_page;
        release_page(rep.old_page);
        out.newly_allocated_pages.push_back(rep.new_page);
    };
    for (size_t i = 0; i < inline_trailing_count; ++i) {
        apply_trailing(inline_trailing[i]);
    }
    for (const auto& rep : trailing_replacements) {
        apply_trailing(rep);
    }
    auto apply_appended = [&](PageId fresh) {
        if (prot) protect_page_locked(fresh);
        s.pages.push_back(fresh);
        out.newly_allocated_pages.push_back(fresh);
    };
    for (size_t i = 0; i < inline_appended_count; ++i) {
        apply_appended(inline_appended[i]);
    }
    for (PageId fresh : appended_pages) {
        apply_appended(fresh);
    }
    out.target_state_slot = s.state_slot;
    out.target_pages.resize(s.pages.size());
    if (!s.pages.empty()) {
        std::memcpy(out.target_pages.data(), s.pages.data(),
                    s.pages.size() * sizeof(PageId));
    }
    bump_mutation_epoch_locked();
    return true;
}

bool SessionPool::commit_tokens(SessionId id,
                                std::span<const int32_t> new_tokens,
                                std::optional<int32_t> pending_token,
                                std::string* error) {
    std::lock_guard<std::mutex> lock(mutex_);
    return commit_tokens_locked(id, new_tokens, pending_token, error);
}

bool SessionPool::commit_tokens_batch(std::span<const CommitTokenBatchEntry> entries,
                                      std::string* error,
                                      size_t* failed_index) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (!commit_tokens_locked(e.id, e.new_tokens, e.pending_token, error)) {
            if (failed_index != nullptr) *failed_index = i;
            return false;
        }
    }
    return true;
}

size_t SessionPool::find_shared_prefix_boundary(std::span<const int32_t> prompt_tokens,
                                                uint64_t config_hash,
                                                SessionId exclude_session,
                                                size_t min_other_sessions) const {
    if (prompt_tokens.empty() || min_other_sessions == 0) return 0;
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t eff_cfg = (config_hash == 0) ? cfg_.config_hash : config_hash;
    const size_t prompt_len = prompt_tokens.size();
    const int32_t* prompt_ptr = prompt_tokens.data();

    std::vector<size_t> lcps;
    auto collect_bucket = [&](const SessionRecord* head) {
        for (const SessionRecord* s = head; s != nullptr; s = s->anchor_next) {
            if (s->id == exclude_session || s->config_hash != eff_cfg) continue;
            const size_t cap = std::min({prompt_len, s->committed_pos, s->tokens.size()});
            if (cap == 0) continue;
            size_t lcp = 0;
            while (lcp < cap && s->tokens[lcp] == prompt_ptr[lcp]) {
                ++lcp;
            }
            if (lcp > 0) lcps.push_back(lcp);
        }
    };
    if (prompt_len >= kPrefixAnchorTokens) {
        const uint32_t lb = static_cast<uint32_t>(
            hash_anchor_prefix(eff_cfg, prompt_ptr, kPrefixAnchorTokens) & tail_anchor_mask_);
        collect_bucket(tail_anchor_buckets_[lb]);
    }
    if (lcps.size() < min_other_sessions) {
        const uint32_t sb = static_cast<uint32_t>(
            hash_anchor_prefix(eff_cfg, prompt_ptr, 1u) & short_anchor_mask_);
        collect_bucket(short_anchor_buckets_[sb]);
    }
    if (lcps.size() < min_other_sessions) return 0;
    const size_t nth = min_other_sessions - 1u;
    std::nth_element(lcps.begin(), lcps.begin() + static_cast<ptrdiff_t>(nth), lcps.end(),
                     std::greater<size_t>{});
    return lcps[nth];
}

bool SessionPool::commit_tokens_locked(SessionId id,
                                       std::span<const int32_t> new_tokens,
                                       std::optional<int32_t> pending_token,
                                       std::string* error) {
    SessionRecord* s_ptr = find_session_locked(id);
    if (s_ptr == nullptr) {
        set_error(error, "session not found");
        return false;
    }
    bump_mutation_epoch_locked();
    SessionRecord& s = *s_ptr;
    const size_t n_new = new_tokens.size();
    const size_t prev_pos = s.committed_pos;

    // Hot decode fast path: single-token commit (1 fast reciprocal multiply, 0 divisions).
    if (n_new == 1) {
        if (prev_pos >= cfg_.max_seq_len) [[unlikely]] {
            set_error(error,
                      ("commit exceeds max_seq_len (" + std::to_string(cfg_.max_seq_len) + ")").c_str());
            return false;
        }
        const size_t new_pos = prev_pos + 1;
        const size_t page_idx = div_page_tokens_bounded(prev_pos);
        const size_t needed_pages = page_idx + 1;
        if (s.pages.size() < needed_pages) [[unlikely]] {
            set_error(error, "insufficient allocated pages; call prepare_write first");
            return false;
        }
        if (cfg_.uses_resident_states) {
            if (s.state_slot == kInvalidStateSlot) [[unlikely]] {
                set_error(error, "missing state slot; call prepare_write first");
                return false;
            }
            if (state_refcounts_[static_cast<size_t>(s.state_slot)] > 1) [[unlikely]] {
                set_error(error,
                          "state slot is shared (checkpointed or forked); call prepare_write first");
                return false;
            }
        }
        const size_t pidx = static_cast<size_t>(s.pages[page_idx]);
        if (page_refcounts_[pidx] > 1 || page_has_prefix_key_[pidx]) [[unlikely]] {
            set_error(error,
                      "target KV page is shared or prefix-cached; call prepare_write first");
            return false;
        }

        s.tokens.push_back(new_tokens[0]);
        s.committed_pos = new_pos;
        s.pending_token = pending_token;
        s.state_valid = true;
        if (s.anchor_len != kPrefixAnchorTokens) [[unlikely]] {
            sync_session_anchor_locked(s);
        }
        touch_session_lru_locked(&s);

        if (new_pos == needed_pages * cfg_.page_tokens) [[unlikely]] {
            register_full_pages_locked(s);
        }

        if (cfg_.uses_resident_states && cfg_.checkpoint_interval > 0 && cfg_.enable_checkpoints &&
            new_pos / cfg_.checkpoint_interval > prev_pos / cfg_.checkpoint_interval) [[unlikely]] {
            bool duplicate = false;
            for (auto& ckpt : s.checkpoints) {
                if (ckpt.committed_pos == s.committed_pos) {
                    ckpt.lru_tick = next_tick();
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                s.checkpoints.reserve(s.checkpoints.size() + 1);
                const uint64_t prefix_hash = compute_checkpoint_hash_locked(s);
                retain_state(s.state_slot);
                if (is_protected(s)) protect_state_locked(s.state_slot);
                s.checkpoints.push_back(StateSnapshot{
                    .slot = s.state_slot,
                    .committed_pos = s.committed_pos,
                    .config_hash = s.config_hash,
                    .prefix_hash = prefix_hash,
                    .lru_tick = next_tick(),
                });
                ++total_checkpoints_;
            }
        }
        return true;
    }

    if (n_new > cfg_.max_seq_len || prev_pos > cfg_.max_seq_len - n_new) {
        set_error(error,
                  ("commit exceeds max_seq_len (" + std::to_string(cfg_.max_seq_len) + ")").c_str());
        return false;
    }
    const size_t new_pos = prev_pos + n_new;
    const size_t needed_pages = pages_for_tokens(new_pos);
    if (s.pages.size() < needed_pages) {
        set_error(error, "insufficient allocated pages; call prepare_write first");
        return false;
    }
    if (cfg_.uses_resident_states) {
        if (new_pos > 0 && s.state_slot == kInvalidStateSlot) {
            set_error(error, "missing state slot; call prepare_write first");
            return false;
        }
        if (n_new > 0 && s.state_slot != kInvalidStateSlot &&
            state_refcounts_[static_cast<size_t>(s.state_slot)] > 1) {
            set_error(error,
                      "state slot is shared (checkpointed or forked); call prepare_write first");
            return false;
        }
    }
    if (n_new > 0) {
        const size_t first_write_page = div_page_tokens(prev_pos);
        const size_t last_write_page = div_page_tokens(new_pos - 1);
        for (size_t idx = first_write_page; idx <= last_write_page; ++idx) {
            const size_t pidx = static_cast<size_t>(s.pages[idx]);
            if (page_refcounts_[pidx] > 1 || page_has_prefix_key_[pidx]) {
                set_error(error,
                          "target KV page is shared or prefix-cached; call prepare_write first");
                return false;
            }
        }
        // Leave modest headroom after bulk prefill so the first decode token avoids
        // an immediate full-vector reallocation & memcpy.
        if (s.tokens.empty() && n_new >= 1024 && s.tokens.capacity() < new_pos) {
            s.tokens.reserve(std::min(cfg_.max_seq_len, new_pos + 1024));
        }
        s.tokens.insert(s.tokens.end(), new_tokens.begin(), new_tokens.end());
    }
    s.committed_pos = new_pos;
    s.pending_token = pending_token;
    s.state_valid = true;
    if (s.anchor_len != kPrefixAnchorTokens) {
        sync_session_anchor_locked(s);
    }
    touch_session_lru_locked(&s);

    register_full_pages_locked(s);

    if (cfg_.uses_resident_states && cfg_.checkpoint_interval > 0 && cfg_.enable_checkpoints &&
        s.state_slot != kInvalidStateSlot &&
        new_pos / cfg_.checkpoint_interval > prev_pos / cfg_.checkpoint_interval) {
        bool duplicate = false;
        for (auto& ckpt : s.checkpoints) {
            if (ckpt.committed_pos == s.committed_pos) {
                ckpt.lru_tick = next_tick();
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            s.checkpoints.reserve(s.checkpoints.size() + 1);
            const uint64_t prefix_hash = compute_checkpoint_hash_locked(s);
            retain_state(s.state_slot);
            if (is_protected(s)) protect_state_locked(s.state_slot);
            s.checkpoints.push_back(StateSnapshot{
                .slot = s.state_slot,
                .committed_pos = s.committed_pos,
                .config_hash = s.config_hash,
                .prefix_hash = prefix_hash,
                .lru_tick = next_tick(),
            });
            ++total_checkpoints_;
        }
    }
    return true;
}

bool SessionPool::set_pending_token(SessionId id, std::optional<int32_t> pending_token) {
    std::lock_guard<std::mutex> lock(mutex_);
    SessionRecord* s = find_session_locked(id);
    if (s == nullptr) return false;
    s->pending_token = pending_token;
    touch_session_lru_locked(s);
    bump_mutation_epoch_locked();
    return true;
}

bool SessionPool::save_checkpoint(SessionId id, std::string* error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!cfg_.uses_resident_states) {
        set_error(error, "resident states are disabled for this session pool");
        return false;
    }
    SessionRecord* s_ptr = find_session_locked(id);
    if (s_ptr == nullptr) {
        set_error(error, "session not found");
        return false;
    }
    SessionRecord& s = *s_ptr;
    if (!s.state_valid || s.state_slot == kInvalidStateSlot) {
        set_error(error, "session has no valid state slot to checkpoint");
        return false;
    }
    // Avoid duplicate checkpoint at the same committed position.
    for (auto& ckpt : s.checkpoints) {
        if (ckpt.committed_pos == s.committed_pos) {
            ckpt.lru_tick = next_tick();
            return true;
        }
    }
    // Reserve before retaining so OOM in push_back never leaks state refcounts.
    s.checkpoints.reserve(s.checkpoints.size() + 1);
    const uint64_t prefix_hash = compute_checkpoint_hash_locked(s);
    retain_state(s.state_slot);
    if (is_protected(s)) protect_state_locked(s.state_slot);
    s.checkpoints.push_back(StateSnapshot{
        .slot = s.state_slot,
        .committed_pos = s.committed_pos,
        .config_hash = s.config_hash,
        .prefix_hash = prefix_hash,
        .lru_tick = next_tick(),
    });
    ++total_checkpoints_;
    touch_session_lru_locked(&s);
    bump_mutation_epoch_locked();
    return true;
}

bool SessionPool::rollback(SessionId id, size_t target_pos, std::string* error) {
    std::lock_guard<std::mutex> lock(mutex_);
    SessionRecord* s_ptr = find_session_locked(id);
    if (s_ptr == nullptr) {
        set_error(error, "session not found");
        return false;
    }
    bump_mutation_epoch_locked();
    SessionRecord& s = *s_ptr;
    if (target_pos > s.committed_pos) {
        set_error(error, "rollback target_pos exceeds committed_pos");
        return false;
    }
    const size_t old_pos = s.committed_pos;
    const bool prot = is_protected(s);
    s.pending_token.reset();
    touch_session_lru_locked(&s);
    ++stats_.rollbacks;

    const size_t keep_pages = pages_for_tokens(target_pos);
    if (target_pos == old_pos) {
        // Still reclaim any uncommitted pre-allocated trailing pages (and state if at pos 0).
        while (s.pages.size() > keep_pages) {
            const PageId p = s.pages.back();
            if (prot) unprotect_page_locked(p);
            release_page(p);
            s.pages.pop_back();
        }
        if (target_pos == 0) {
            total_checkpoints_ -= s.checkpoints.size();
            for (const auto& ckpt : s.checkpoints) {
                if (ckpt.slot != kInvalidStateSlot) {
                    if (prot) unprotect_state_locked(ckpt.slot);
                    release_state(ckpt.slot);
                }
            }
            s.checkpoints.clear();
            if (s.state_slot != kInvalidStateSlot) {
                if (prot) unprotect_state_locked(s.state_slot);
                release_state(s.state_slot);
                s.state_slot = kInvalidStateSlot;
            }
            s.state_valid = true;
        }
        return true;
    }

    s.tokens.resize(target_pos);
    s.committed_pos = target_pos;
    sync_session_anchor_locked(s);
    const size_t target_full_pages = div_page_tokens(target_pos);
    if (target_full_pages < s.hashed_full_pages) {
        s.hashed_full_pages = 0;
        s.hashed_prev_hash = 0;
    }
    if (target_full_pages < s.ckpt_hashed_pages) {
        s.ckpt_hashed_pages = 0;
        s.ckpt_hashed_prev = 0;
    }

    while (s.pages.size() > keep_pages) {
        const PageId p = s.pages.back();
        if (prot) unprotect_page_locked(p);
        release_page(p);
        s.pages.pop_back();
    }

    // Drop checkpoints strictly past target_pos (or all checkpoints when rolling back to 0).
    for (auto cit = s.checkpoints.begin(); cit != s.checkpoints.end();) {
        if (target_pos == 0 || cit->committed_pos > target_pos) {
            if (cit->slot != kInvalidStateSlot) {
                if (prot) unprotect_state_locked(cit->slot);
                release_state(cit->slot);
            }
            cit = s.checkpoints.erase(cit);
            --total_checkpoints_;
        } else {
            ++cit;
        }
    }

    if (target_pos == 0) {
        if (s.state_slot != kInvalidStateSlot) {
            if (prot) unprotect_state_locked(s.state_slot);
            release_state(s.state_slot);
            s.state_slot = kInvalidStateSlot;
        }
        s.state_valid = true;
        return true;
    }

    // Restore exact checkpoint state if one exists at target_pos; otherwise mark dirty.
    for (auto cit = s.checkpoints.rbegin(); cit != s.checkpoints.rend(); ++cit) {
        if (cit->committed_pos == target_pos && cit->slot != kInvalidStateSlot) {
            retain_state(cit->slot);
            if (prot) protect_state_locked(cit->slot);
            if (s.state_slot != kInvalidStateSlot) {
                if (prot) unprotect_state_locked(s.state_slot);
                release_state(s.state_slot);
            }
            s.state_slot = cit->slot;
            s.state_valid = true;
            cit->lru_tick = next_tick();
            return true;
        }
    }

    // Pure paged attention has no hidden recurrent state to invalidate on rollback.
    if (!cfg_.uses_resident_states) {
        s.state_valid = true;
        return true;
    }

    // No exact state snapshot at target_pos: invalidate resident state so callers
    // must replay from the highest checkpoint <= target_pos (never serve stale state).
    s.state_valid = false;
    return true;
}

bool SessionPool::cancel_session(SessionId id, bool keep_resident_tail) {
    std::lock_guard<std::mutex> lock(mutex_);
    SessionRecord* s_ptr = find_session_locked(id);
    if (s_ptr == nullptr) return false;
    ++stats_.cancellations;
    bump_mutation_epoch_locked();
    if (keep_resident_tail) {
        SessionRecord& s = *s_ptr;
        // Clear active/pinned first so incremental protection counts drop cleanly before trim.
        set_session_protection_locked(s, false, false);
        s.pending_token.reset();
        touch_session_lru_locked(&s);
        // Immediately release any uncommitted pre-allocated trailing pages.
        const size_t keep_pages = pages_for_tokens(s.committed_pos);
        while (s.pages.size() > keep_pages) {
            release_page(s.pages.back());
            s.pages.pop_back();
        }
        // If cancelled before committing any tokens, release unused state slot & checkpoints.
        if (s.committed_pos == 0) {
            total_checkpoints_ -= s.checkpoints.size();
            for (const auto& ckpt : s.checkpoints) {
                if (ckpt.slot != kInvalidStateSlot) release_state(ckpt.slot);
            }
            s.checkpoints.clear();
            if (s.state_slot != kInvalidStateSlot) {
                release_state(s.state_slot);
                s.state_slot = kInvalidStateSlot;
            }
            s.state_valid = true;
        }
        return true;
    }
    erase_session_locked(id);
    return true;
}

StateSlotId SessionPool::allocate_scratch_state_slot(std::string* error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!cfg_.uses_resident_states) {
        set_error(error, "resident states are disabled for this session pool");
        return kInvalidStateSlot;
    }
    const StateSlotId slot = alloc_state_locked(error);
    if (slot != kInvalidStateSlot) {
        ++scratch_state_refcounts_[static_cast<size_t>(slot)];
    }
    return slot;
}

bool SessionPool::release_scratch_state_slot(StateSlotId slot) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (slot < 0 || static_cast<size_t>(slot) >= max_state_slots_) return false;
    const size_t idx = static_cast<size_t>(slot);
    if (scratch_state_refcounts_[idx] <= 0 || state_refcounts_[idx] <= 0) return false;
    --scratch_state_refcounts_[idx];
    release_state(slot);
    return true;
}

size_t SessionPool::evict_lru_pages(size_t needed_pages) {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t evicted = 0;
    while (plain_free_pages_.size() + cached_free_count_ < needed_pages) {
        if (!evict_one_idle_session_for_pages_locked()) break;
        ++evicted;
    }
    while (plain_free_pages_.size() < needed_pages) {
        if (evict_one_cached_page_locked() == 0) break;
        ++evicted;
    }
    if (evicted > 0) bump_mutation_epoch_locked();
    return evicted;
}

size_t SessionPool::evict_lru_states(size_t needed_states) {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t evicted = 0;
    while (free_state_slots_.size() < needed_states) {
        if (evict_one_idle_checkpoint_locked()) {
            ++evicted;
        } else if (evict_one_idle_session_for_states_locked()) {
            ++evicted;
        } else {
            break;
        }
    }
    if (evicted > 0) bump_mutation_epoch_locked();
    return evicted;
}

int32_t SessionPool::page_refcount(PageId page) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (page < 0 || static_cast<size_t>(page) >= max_pages_) return -1;
    return page_refcounts_[static_cast<size_t>(page)];
}

int32_t SessionPool::state_refcount(StateSlotId slot) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (slot < 0 || static_cast<size_t>(slot) >= max_state_slots_) return -1;
    return state_refcounts_[static_cast<size_t>(slot)];
}

SessionStats SessionPool::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    SessionStats out = stats_;
    out.max_pages = max_pages_;
    out.max_state_slots = max_state_slots_;
    out.cached_unreferenced_pages = cached_free_count_;
    out.free_pages = plain_free_pages_.size() + cached_free_count_;
    out.used_pages = max_pages_ - out.free_pages;
    out.free_state_slots = free_state_slots_.size();
    out.used_state_slots = max_state_slots_ - out.free_state_slots;
    out.prefix_entries = prefix_entry_count_;
    out.active_sessions = active_session_count_;
    out.idle_sessions = session_count_ - active_session_count_;
    return out;
}

SessionCapacitySnapshot SessionPool::capacity_snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    SessionCapacitySnapshot out{};
    out.max_pages = max_pages_;
    out.free_pages = plain_free_pages_.size() + cached_free_count_;
    out.active_or_pinned_pages = protected_pages_count_;
    const size_t used_pages = max_pages_ - out.free_pages;
    out.reclaimable_idle_pages =
        (used_pages > protected_pages_count_) ? (used_pages - protected_pages_count_) : 0u;

    out.max_state_slots = max_state_slots_;
    out.free_state_slots = free_state_slots_.size();
    const size_t used_states = max_state_slots_ - out.free_state_slots;
    out.reclaimable_idle_state_slots =
        (used_states > protected_states_count_) ? (used_states - protected_states_count_) : 0u;
    return out;
}

bool SessionPool::verify_invariants(std::string& error) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<int32_t> expected_page_refs(max_pages_, 0);
    std::vector<int32_t> expected_state_refs(max_state_slots_, 0);
    std::vector<int32_t> expected_prot_page_refs(max_pages_, 0);
    std::vector<int32_t> expected_prot_state_refs(max_state_slots_, 0);

    size_t table_live_count = 0;
    size_t expected_active_sessions = 0;
    size_t expected_total_checkpoints = 0;

    for (const auto& slot : session_table_) {
        if (slot.id == kInvalidSession) {
            if (slot.rec != nullptr) {
                error = "session_table_ empty slot holds non-null record";
                return false;
            }
            continue;
        }
        if (slot.rec == nullptr || slot.rec->id != slot.id) {
            error = "session_table_ key/record mismatch for " + std::to_string(slot.id);
            return false;
        }
        ++table_live_count;
        const SessionId sid = slot.id;
        const SessionRecord& s = *slot.rec;
        if (s.active) ++expected_active_sessions;
        expected_total_checkpoints += s.checkpoints.size();

        if (s.committed_pos != s.tokens.size()) {
            error = "session " + std::to_string(sid) + " committed_pos != tokens.size()";
            return false;
        }
        if (s.committed_pos > cfg_.max_seq_len) {
            error = "session " + std::to_string(sid) + " exceeds max_seq_len";
            return false;
        }
        if (s.pages.size() < pages_for_tokens(s.committed_pos)) {
            error = "session " + std::to_string(sid) + " has fewer pages than committed_pos";
            return false;
        }
        if (s.hashed_full_pages > s.committed_pos / cfg_.page_tokens) {
            error = "session " + std::to_string(sid) + " hashed_full_pages exceeds full pages";
            return false;
        }
        if (s.ckpt_hashed_pages > s.committed_pos / cfg_.page_tokens) {
            error = "session " + std::to_string(sid) + " ckpt_hashed_pages exceeds full pages";
            return false;
        }
        if (cfg_.uses_resident_states && s.committed_pos > 0 && s.state_valid &&
            s.state_slot == kInvalidStateSlot) {
            error = "session " + std::to_string(sid) + " state_valid=true with invalid state_slot";
            return false;
        }
        const bool prot = is_protected(s);
        for (PageId p : s.pages) {
            if (p < 0 || static_cast<size_t>(p) >= max_pages_) {
                error = "session " + std::to_string(sid) + " has out-of-range page";
                return false;
            }
            ++expected_page_refs[static_cast<size_t>(p)];
            if (prot) ++expected_prot_page_refs[static_cast<size_t>(p)];
        }
        if (s.state_slot != kInvalidStateSlot) {
            if (s.state_slot < 0 || static_cast<size_t>(s.state_slot) >= max_state_slots_) {
                error = "session " + std::to_string(sid) + " has out-of-range state slot";
                return false;
            }
            ++expected_state_refs[static_cast<size_t>(s.state_slot)];
            if (prot) ++expected_prot_state_refs[static_cast<size_t>(s.state_slot)];
        }
        for (const auto& ckpt : s.checkpoints) {
            if (ckpt.committed_pos > s.committed_pos) {
                error = "session " + std::to_string(sid) + " has checkpoint past committed_pos";
                return false;
            }
            if (ckpt.slot != kInvalidStateSlot) {
                if (ckpt.slot < 0 || static_cast<size_t>(ckpt.slot) >= max_state_slots_) {
                    error = "session " + std::to_string(sid) + " has out-of-range checkpoint slot";
                    return false;
                }
                ++expected_state_refs[static_cast<size_t>(ckpt.slot)];
                if (prot) ++expected_prot_state_refs[static_cast<size_t>(ckpt.slot)];
            }
        }
    }

    if (table_live_count != session_count_) {
        error = "session_table_ live count != session_count_";
        return false;
    }
    if (expected_active_sessions != active_session_count_) {
        error = "active_session_count_ mismatch";
        return false;
    }
    if (expected_total_checkpoints != total_checkpoints_) {
        error = "total_checkpoints_ mismatch";
        return false;
    }

    // Verify intrusive session LRU list links, count, and non-decreasing last_access_tick order.
    size_t lru_count = 0;
    uint64_t prev_tick = 0;
    SessionRecord* prev_node = nullptr;
    for (SessionRecord* cur = session_lru_head_; cur != nullptr; cur = cur->lru_next) {
        if (++lru_count > session_count_) {
            error = "cycle detected in session LRU list";
            return false;
        }
        if (cur->lru_prev != prev_node) {
            error = "broken lru_prev pointer in session LRU list";
            return false;
        }
        if (cur->last_access_tick < prev_tick) {
            error = "session LRU list out of last_access_tick order";
            return false;
        }
        if (find_session_locked(cur->id) != cur) {
            error = "session LRU node missing from session_table_";
            return false;
        }
        prev_tick = cur->last_access_tick;
        prev_node = cur;
    }
    if (lru_count != session_count_ || prev_node != session_lru_tail_) {
        error = "session LRU list count or tail mismatch";
        return false;
    }

    size_t zero_pages = 0;
    size_t used_pages = 0;
    size_t hashed_pages_count = 0;
    size_t expected_prot_pages = 0;
    for (size_t i = 0; i < max_pages_; ++i) {
        if (page_refcounts_[i] < 0) {
            error = "page " + std::to_string(i) + " has negative refcount";
            return false;
        }
        if (page_refcounts_[i] != expected_page_refs[i]) {
            error = "page " + std::to_string(i) + " refcount mismatch";
            return false;
        }
        if (page_protected_refs_[i] != expected_prot_page_refs[i]) {
            error = "page " + std::to_string(i) + " protected refcount mismatch";
            return false;
        }
        if (expected_prot_page_refs[i] > 0) ++expected_prot_pages;

        if (page_refcounts_[i] == 0) {
            ++zero_pages;
            if (page_has_prefix_key_[i] && !page_is_cached_free_[i]) {
                error = "zero-ref hashed page " + std::to_string(i) + " missing from cached_free";
                return false;
            }
            if (!page_has_prefix_key_[i] && page_is_cached_free_[i]) {
                error = "unhashed page " + std::to_string(i) + " marked cached_free";
                return false;
            }
        } else {
            ++used_pages;
            if (page_is_cached_free_[i]) {
                error = "live page " + std::to_string(i) + " marked cached-free";
                return false;
            }
        }
        if (page_has_prefix_key_[i]) {
            ++hashed_pages_count;
        }
    }
    if (expected_prot_pages != protected_pages_count_) {
        error = "protected_pages_count_ mismatch";
        return false;
    }
    if (used_pages + zero_pages != max_pages_) {
        error = "page conservation violation (used + free != total)";
        return false;
    }
    if (zero_pages != plain_free_pages_.size() + cached_free_count_) {
        error = "free page count mismatch";
        return false;
    }

    // Verify plain_free_pages_ and intrusive cached_free list are duplicate-free, disjoint,
    // and cover every zero-refcount page exactly once.
    std::vector<uint8_t> seen_free_page(max_pages_, 0);
    for (PageId p : plain_free_pages_) {
        if (p < 0 || static_cast<size_t>(p) >= max_pages_) {
            error = "plain_free_pages_ contains out-of-range page";
            return false;
        }
        const size_t idx = static_cast<size_t>(p);
        if (page_refcounts_[idx] != 0 || page_is_cached_free_[idx] || page_has_prefix_key_[idx]) {
            error = "plain_free_pages_ contains live or cached page " + std::to_string(p);
            return false;
        }
        if (seen_free_page[idx]) {
            error = "duplicate page " + std::to_string(p) + " in plain_free_pages_";
            return false;
        }
        seen_free_page[idx] = 1;
    }
    size_t walked_cached = 0;
    PageId prev_cached = kInvalidPage;
    for (PageId p = cached_free_head_; p != kInvalidPage;
         p = cached_free_next_[static_cast<size_t>(p)]) {
        if (p < 0 || static_cast<size_t>(p) >= max_pages_) {
            error = "cached_free list contains out-of-range page";
            return false;
        }
        const size_t idx = static_cast<size_t>(p);
        if (cached_free_prev_[idx] != prev_cached) {
            error = "cached_free_prev_ mismatch for page " + std::to_string(p);
            return false;
        }
        if (page_refcounts_[idx] != 0 || !page_is_cached_free_[idx] || !page_has_prefix_key_[idx]) {
            error = "cached_free list contains invalid state for page " + std::to_string(p);
            return false;
        }
        if (seen_free_page[idx]) {
            error = "duplicate or overlapping page " + std::to_string(p) + " in cached_free list";
            return false;
        }
        seen_free_page[idx] = 1;
        prev_cached = p;
        if (++walked_cached > max_pages_) {
            error = "cycle detected in cached_free list";
            return false;
        }
    }
    if (walked_cached != cached_free_count_ || prev_cached != cached_free_tail_) {
        error = "cached_free list count or tail mismatch";
        return false;
    }

    // Verify exact state slot refcounts (session + checkpoint + scratch) and free list.
    size_t zero_states = 0;
    size_t used_states = 0;
    size_t expected_prot_states = 0;
    for (size_t i = 0; i < max_state_slots_; ++i) {
        if (scratch_state_refcounts_[i] < 0 || state_refcounts_[i] < 0) {
            error = "state slot " + std::to_string(i) + " has negative refcount";
            return false;
        }
        if (state_refcounts_[i] != expected_state_refs[i] + scratch_state_refcounts_[i]) {
            error = "state slot " + std::to_string(i) + " exact refcount mismatch";
            return false;
        }
        if (state_protected_refs_[i] != expected_prot_state_refs[i]) {
            error = "state slot " + std::to_string(i) + " protected refcount mismatch";
            return false;
        }
        if (expected_prot_state_refs[i] > 0) ++expected_prot_states;

        if (state_refcounts_[i] == 0) {
            ++zero_states;
        } else {
            ++used_states;
        }
    }
    if (expected_prot_states != protected_states_count_) {
        error = "protected_states_count_ mismatch";
        return false;
    }
    if (used_states + zero_states != max_state_slots_) {
        error = "state slot conservation violation (used + free != total)";
        return false;
    }
    if (zero_states != free_state_slots_.size()) {
        error = "free state slot count mismatch";
        return false;
    }
    std::vector<uint8_t> seen_free_state(max_state_slots_, 0);
    for (StateSlotId slot : free_state_slots_) {
        if (slot < 0 || static_cast<size_t>(slot) >= max_state_slots_) {
            error = "free_state_slots_ contains out-of-range slot";
            return false;
        }
        const size_t idx = static_cast<size_t>(slot);
        if (state_refcounts_[idx] != 0) {
            error = "free_state_slots_ contains live slot " + std::to_string(slot);
            return false;
        }
        if (seen_free_state[idx]) {
            error = "duplicate slot " + std::to_string(slot) + " in free_state_slots_";
            return false;
        }
        seen_free_state[idx] = 1;
    }

    // Verify 1-to-1 bijection between intrusive prefix_buckets_ and page_has_prefix_key_.
    size_t total_prefix_entries = 0;
    std::vector<uint8_t> seen_prefix_page(max_pages_, 0);
    for (size_t b = 0; b < prefix_buckets_.size(); ++b) {
        PageId prev_p = kInvalidPage;
        for (PageId p = prefix_buckets_[b]; p != kInvalidPage;
             p = page_prefix_next_[static_cast<size_t>(p)]) {
            if (p < 0 || static_cast<size_t>(p) >= max_pages_) {
                error = "prefix_buckets_ contains out-of-range page";
                return false;
            }
            const size_t pidx = static_cast<size_t>(p);
            if (!page_has_prefix_key_[pidx]) {
                error = "prefix_buckets_ points to unhashed page " + std::to_string(p);
                return false;
            }
            if (page_prefix_prev_[pidx] != prev_p) {
                error = "page_prefix_prev_ mismatch for page " + std::to_string(p);
                return false;
            }
            if (page_prefix_bucket_[pidx] != b ||
                (PrefixKeyHash{}(page_prefix_key_[pidx]) & prefix_bucket_mask_) != b) {
                error = "prefix bucket index mismatch for page " + std::to_string(p);
                return false;
            }
            if (seen_prefix_page[pidx]) {
                error = "page " + std::to_string(p) + " registered twice in prefix_buckets_";
                return false;
            }
            seen_prefix_page[pidx] = 1;
            const PrefixKey& key = page_prefix_key_[pidx];
            if (page_prefix_tokens_[pidx].size() != cfg_.page_tokens) {
                error = "prefix entry token length != page_tokens";
                return false;
            }
            if (hash_block(key.prev_hash, key.config_hash, page_prefix_tokens_[pidx]) !=
                key.block_hash) {
                error = "prefix entry block hash mismatch";
                return false;
            }
            prev_p = p;
            if (++total_prefix_entries > max_pages_) {
                error = "cycle detected in prefix_buckets_";
                return false;
            }
        }
    }
    if (total_prefix_entries != prefix_entry_count_) {
        error = "prefix_buckets_ entry count != prefix_entry_count_";
        return false;
    }
    if (total_prefix_entries != hashed_pages_count) {
        error = "prefix_buckets_ entry count != page_has_prefix_key_ count";
        return false;
    }
    if (stats_.prefix_hits !=
        stats_.resident_tail_hits + stats_.checkpoint_hits + stats_.aligned_prefix_hits) {
        error = "prefix_hits telemetry mismatch";
        return false;
    }
    if (stats_.prefix_hits + stats_.prefix_misses != stats_.total_prefix_lookups) {
        error = "prefix_hits + prefix_misses != total_prefix_lookups";
        return false;
    }
    if (stats_.prefix_tokens_matched < stats_.total_tokens_saved_by_tail) {
        error = "prefix_tokens_matched < total_tokens_saved_by_tail";
        return false;
    }
    if (stats_.prefix_evictions > stats_.lru_page_evictions) {
        error = "prefix_evictions > lru_page_evictions";
        return false;
    }
    // Verify intrusive anchor hash index bijection & bucket integrity.
    size_t anchor_seen = 0;
    auto check_anchor_table = [&](const std::vector<SessionRecord*>& buckets,
                                  size_t mask, bool expect_short) -> bool {
        for (size_t b = 0; b < buckets.size(); ++b) {
            const SessionRecord* prev = nullptr;
            for (const SessionRecord* s = buckets[b]; s != nullptr; s = s->anchor_next) {
                if (s->anchor_prev != prev || s->anchor_bucket != b ||
                    s->anchor_short != expect_short) {
                    error = "anchor hash bucket linkage mismatch";
                    return false;
                }
                const size_t cpos = std::min(s->committed_pos, s->tokens.size());
                if (cpos == 0 || (cpos < kPrefixAnchorTokens) != expect_short) {
                    error = "anchor hash bucket length class mismatch";
                    return false;
                }
                const size_t want_len = expect_short ? 1u : kPrefixAnchorTokens;
                const uint32_t want_b = static_cast<uint32_t>(
                    hash_anchor_prefix(s->config_hash, s->tokens.data(), want_len) & mask);
                if (s->anchor_len != want_len || want_b != b) {
                    error = "anchor hash bucket hash mismatch";
                    return false;
                }
                prev = s;
                if (++anchor_seen > session_count_) {
                    error = "cycle or duplicate in anchor hash index";
                    return false;
                }
            }
        }
        return true;
    };
    if (!check_anchor_table(tail_anchor_buckets_, tail_anchor_mask_, false) ||
        !check_anchor_table(short_anchor_buckets_, short_anchor_mask_, true)) {
        return false;
    }
    if (anchor_seen != anchor_indexed_count_) {
        error = "anchor_indexed_count_ mismatch";
        return false;
    }
    size_t live_nonempty = 0;
    for (const SessionRecord* s = session_lru_head_; s != nullptr; s = s->lru_next) {
        if (std::min(s->committed_pos, s->tokens.size()) > 0) ++live_nonempty;
    }
    if (live_nonempty != anchor_indexed_count_) {
        error = "live non-empty session count != anchor_indexed_count_";
        return false;
    }
    return true;
}

} // namespace q4::engine
