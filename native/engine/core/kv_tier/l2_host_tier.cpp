#include "engine/core/kv_tier/l2_host_tier.hpp"

namespace q4::engine::kv_tier {

L2HostTier::L2HostTier(size_t capacity_bytes, double bandwidth_mbps)
    : capacity_bytes_(capacity_bytes),
      bandwidth_mbps_(bandwidth_mbps > 0.0 ? bandwidth_mbps : 32000.0) {}

void L2HostTier::evict_until_fits_locked(size_t incoming_bytes,
                                         std::vector<SharedBlob>& evicted) {
    while (!lru_.empty() && used_bytes_ > capacity_bytes_ - incoming_bytes) {
        Entry& victim = lru_.back();
        used_bytes_ -= victim.size_bytes;
        index_.erase(victim.key);
        if (victim.data) {
            evicted.push_back(std::move(victim.data));
        }
        lru_.pop_back();
        ++evictions_;
    }
}

ProbePrefixResult L2HostTier::probe_prefix(std::span<const CacheKey> page_keys,
                                           size_t start_page_index,
                                           const CacheKey* optional_tail_key) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++probe_calls_;

    ProbePrefixResult res{};
    if (start_page_index < page_keys.size()) {
        for (size_t i = start_page_index; i < page_keys.size(); ++i) {
            if (index_.find(page_keys[i]) == index_.end()) {
                break;
            }
            ++res.matched_full_pages;
        }
    }

    if (optional_tail_key != nullptr) {
        auto it = index_.find(*optional_tail_key);
        if (it != index_.end()) {
            res.tail_state_present = true;
            res.tail_state_bytes = it->second->size_bytes;
        }
    }
    return res;
}

IKvTierBackend::SharedBlob L2HostTier::get_blob_shared(const CacheKey& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = index_.find(key);
    if (it == index_.end()) {
        ++get_misses_;
        return nullptr;
    }

    // Move accessed entry to MRU position (front of list).
    lru_.splice(lru_.begin(), lru_, it->second);
    ++get_hits_;
    get_bytes_ += it->second->size_bytes;
    return it->second->data;
}

bool L2HostTier::get_blob(const CacheKey& key, std::vector<uint8_t>& out_blob) {
    // Acquire immutable shared_ptr under mutex_, then copy payload AFTER releasing mutex_.
    SharedBlob shared = get_blob_shared(key);
    if (!shared) {
        out_blob.clear();
        return false;
    }
    out_blob = *shared;
    return true;
}

size_t L2HostTier::get_blobs_batch_shared(std::span<const CacheKey> keys,
                                          std::vector<SharedBlob>& out_blobs) {
    out_blobs.assign(keys.size(), nullptr);
    if (keys.empty()) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    size_t hits = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        auto it = index_.find(keys[i]);
        if (it == index_.end()) {
            ++get_misses_;
            break;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        out_blobs[i] = it->second->data;
        ++get_hits_;
        get_bytes_ += it->second->size_bytes;
        ++hits;
    }
    return hits;
}

size_t L2HostTier::get_blobs_batch(std::span<const CacheKey> keys,
                                   std::vector<std::vector<uint8_t>>& out_blobs) {
    std::vector<SharedBlob> shared_blobs;
    const size_t hits = get_blobs_batch_shared(keys, shared_blobs);
    out_blobs.assign(keys.size(), {});
    for (size_t i = 0; i < hits; ++i) {
        if (shared_blobs[i]) {
            out_blobs[i] = *shared_blobs[i];
        }
    }
    return hits;
}

bool L2HostTier::put_blob_shared(const CacheKey& key, SharedBlob blob) {
    if (!blob) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++put_rejected_;
        return false;
    }
    const size_t blob_size = blob->size();

    // Defer deallocation of evicted buffers until AFTER mutex_ is released.
    std::vector<SharedBlob> evicted;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (capacity_bytes_ == 0 || blob_size > capacity_bytes_) {
            ++put_rejected_;
            return false;
        }

        auto it = index_.find(key);
        if (it != index_.end()) {
            // Content-addressed duplicate put is idempotent: promote to MRU without duplicating RAM.
            lru_.splice(lru_.begin(), lru_, it->second);
            ++put_ok_;
            return true;
        }

        // Reserve bucket capacity before evicting so OOM never leaves orphan nodes
        // or needlessly evicts valid entries.
        index_.reserve(index_.size() + 1u);
        evict_until_fits_locked(blob_size, evicted);

        Entry entry;
        entry.key = key;
        entry.data = std::move(blob);
        entry.size_bytes = blob_size;
        lru_.push_front(std::move(entry));
        try {
            index_.emplace(key, lru_.begin());
        } catch (...) {
            lru_.pop_front();
            throw;
        }
        used_bytes_ += blob_size;
        ++put_ok_;
        put_bytes_ += blob_size;
    }
    return true;
}

bool L2HostTier::put_blob(const CacheKey& key, std::span<const uint8_t> blob) {
    // Fast O(1) locked check for oversized/disabled or already-present duplicate key so
    // duplicate puts avoid allocation, and new puts copy completely outside mutex_.
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (capacity_bytes_ == 0 || blob.size() > capacity_bytes_) {
            ++put_rejected_;
            return false;
        }
        auto it = index_.find(key);
        if (it != index_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            ++put_ok_;
            return true;
        }
    }

    auto shared = std::make_shared<std::vector<uint8_t>>(blob.begin(), blob.end());
    return put_blob_shared(key, std::move(shared));
}

void L2HostTier::clear() {
    // Swap out storage under mutex_ so freeing potentially tens of GiB runs outside mutex_.
    std::list<Entry> old_lru;
    std::unordered_map<CacheKey, std::list<Entry>::iterator, CacheKeyHash> old_index;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        old_lru.swap(lru_);
        old_index.swap(index_);
        used_bytes_ = 0;
    }
}

bool L2HostTier::contains(const CacheKey& key) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return index_.find(key) != index_.end();
}

TierBackendStats L2HostTier::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    TierBackendStats s{};
    s.kind = TierKind::L2HostRam;
    s.enabled = (capacity_bytes_ > 0);
    s.capacity_bytes = capacity_bytes_;
    s.used_bytes = used_bytes_;
    s.entry_count = index_.size();
    s.probe_calls = probe_calls_;
    s.get_hits = get_hits_;
    s.get_misses = get_misses_;
    s.get_bytes = get_bytes_;
    s.put_ok = put_ok_;
    s.put_rejected = put_rejected_;
    s.put_bytes = put_bytes_;
    s.evictions = evictions_;
    s.io_errors = 0;
    s.circuit_open = false;
    return s;
}

} // namespace q4::engine::kv_tier
