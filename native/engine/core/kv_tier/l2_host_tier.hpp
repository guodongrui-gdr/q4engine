#pragma once

#include "engine/core/kv_tier/types.hpp"

#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace q4::engine::kv_tier {

// Thread-safe L2 Local Host RAM Tier with byte-capped LRU eviction.
// Uses ordinary pageable host memory (NOT cudaHostAlloc) so allocating tens of GiB
// never pins/starves the host OS on 125 GiB workstations. PCIe DMA goes through a
// small bounded StagingRing in TieredKvCoordinator.
class L2HostTier final : public IKvTierBackend {
public:
    explicit L2HostTier(size_t capacity_bytes, double bandwidth_mbps = 32000.0);
    ~L2HostTier() override = default;

    L2HostTier(const L2HostTier&) = delete;
    L2HostTier& operator=(const L2HostTier&) = delete;

    TierKind kind() const noexcept override { return TierKind::L2HostRam; }
    double bandwidth_mbps() const noexcept override { return bandwidth_mbps_; }

    ProbePrefixResult probe_prefix(std::span<const CacheKey> page_keys,
                                   size_t start_page_index,
                                   const CacheKey* optional_tail_key) override;

    bool get_blob(const CacheKey& key, std::vector<uint8_t>& out_blob) override;
    SharedBlob get_blob_shared(const CacheKey& key) override;
    size_t get_blobs_batch(std::span<const CacheKey> keys,
                           std::vector<std::vector<uint8_t>>& out_blobs) override;
    size_t get_blobs_batch_shared(std::span<const CacheKey> keys,
                                  std::vector<SharedBlob>& out_blobs) override;
    bool put_blob(const CacheKey& key, std::span<const uint8_t> blob) override;
    bool put_blob_shared(const CacheKey& key, SharedBlob blob) override;
    void clear() override;
    TierBackendStats stats() const override;

    bool contains(const CacheKey& key) const;
    size_t capacity_bytes() const noexcept { return capacity_bytes_; }

private:
    struct Entry {
        CacheKey key{};
        SharedBlob data;
        size_t size_bytes = 0;
    };

    void evict_until_fits_locked(size_t incoming_bytes, std::vector<SharedBlob>& evicted);

    const size_t capacity_bytes_ = 0;
    const double bandwidth_mbps_ = 32000.0;

    mutable std::mutex mutex_;
    // Front = MRU, Back = LRU
    std::list<Entry> lru_;
    std::unordered_map<CacheKey, std::list<Entry>::iterator, CacheKeyHash> index_;
    size_t used_bytes_ = 0;

    mutable uint64_t probe_calls_ = 0;
    mutable uint64_t get_hits_ = 0;
    mutable uint64_t get_misses_ = 0;
    mutable uint64_t get_bytes_ = 0;
    uint64_t put_ok_ = 0;
    uint64_t put_rejected_ = 0;
    uint64_t put_bytes_ = 0;
    uint64_t evictions_ = 0;
};

} // namespace q4::engine::kv_tier
