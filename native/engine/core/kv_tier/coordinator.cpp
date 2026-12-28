#include "engine/core/kv_tier/coordinator.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>

namespace q4::engine::kv_tier {

namespace {

using SteadyClock = std::chrono::steady_clock;

struct TierCandidate {
    bool valid = false;
    bool cost_gate_passed = false;
    TierKind tier = TierKind::L2HostRam;
    size_t total_matched_full_pages = 0;
    size_t total_matched_tokens = 0;
    bool has_tail_state = false;
    CacheKey tail_state_key{};
    size_t estimated_transfer_bytes = 0;
};

// L4 owns a fresh copy of each blob until all frames validate. Charge the
// exact envelopes using local geometry, never the peer's reported tail size.
std::optional<size_t> l4_promotion_bytes(const IKvPageCodec& codec, size_t full_pages,
                                         size_t matched_tokens, bool has_tail, size_t limit) {
    const size_t page_tokens = codec.identity().page_tokens;
    if (!page_tokens || full_pages > matched_tokens / page_tokens) return std::nullopt;
    size_t remaining = limit;
    const auto charge = [&](size_t count, size_t bytes) {
        if (count && bytes > remaining / count) return false;
        remaining -= count * bytes;
        return true;
    };
    if (!charge(full_pages, sizeof(BlobHeader)) ||
        !charge(full_pages * page_tokens, sizeof(int32_t)) ||
        !charge(full_pages, codec.serialized_kv_page_bytes(page_tokens))) {
        return std::nullopt;
    }
    if (has_tail) {
        const size_t tail_tokens = matched_tokens % page_tokens;
        if (!charge(1, sizeof(BlobHeader)) ||
            !charge(tail_tokens, sizeof(int32_t)) ||
            !charge(1, codec.serialized_state_bytes(matched_tokens)) ||
            (tail_tokens && !charge(1, codec.serialized_kv_page_bytes(tail_tokens)))) {
            return std::nullopt;
        }
    }
    return limit - remaining;
}

} // namespace

TieredKvCoordinator::TieredKvCoordinator(KvTierConfig cfg, std::shared_ptr<IKvPageCodec> codec)
    : cfg_(std::move(cfg)), codec_(std::move(codec)) {
    if (codec_) {
        model_fp_ = codec_->identity().fingerprint(cfg_.model_revision);
    }

    cost_gate_.max_ratio = cfg_.max_transfer_to_recompute_ratio;
    cost_gate_.min_tokens = cfg_.min_promote_tokens;

    if (cfg_.l2_capacity_bytes() > 0) {
        l2_tier_ = std::make_shared<L2HostTier>(cfg_.l2_capacity_bytes(), cfg_.l2_bandwidth_mbps);
    }

    // L3 local SSD tier is intentionally left null (disabled per platform configuration).
    l3_tier_.reset();

    if (!cfg_.l4_endpoint.empty()) {
        L4RemoteTierConfig l4_cfg;
        l4_cfg.endpoint = cfg_.l4_endpoint;
        l4_cfg.bandwidth_mbps = cfg_.l4_bandwidth_mbps;
        l4_cfg.probe_timeout_ms = cfg_.l4_probe_timeout_ms;
        l4_cfg.io_timeout_ms = cfg_.l4_io_timeout_ms;
        l4_cfg.circuit_open_ms = cfg_.l4_circuit_open_ms;
        l4_tier_ = std::make_shared<L4RemoteTier>(std::move(l4_cfg));
    }

    const bool is_enabled = (codec_ != nullptr) &&
                            (l2_tier_ != nullptr || l3_tier_ != nullptr || l4_tier_ != nullptr);
    enabled_.store(is_enabled, std::memory_order_release);

    if (is_enabled) {
        worker_thread_ = std::thread(&TieredKvCoordinator::worker_loop, this);
    }
}

TieredKvCoordinator::~TieredKvCoordinator() {
    if (worker_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            stop_worker_ = true;
        }
        queue_cv_.notify_all();
        worker_thread_.join();
    }
    {
        std::lock_guard<std::mutex> slock(staging_mutex_);
        release_staging_locked();
    }
}

bool TieredKvCoordinator::ensure_pinned_staging_locked(size_t bytes) noexcept {
    if (bytes == 0u) {
        return false;
    }
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    if (staging_pinned_ && staging_pinned_.bytes() >= bytes) {
        return true;
    }
    // Only pin up to configured staging cap; never pin unbounded OS RAM.
    const size_t pin_limit = cfg_.l2_staging_bytes();
    const char* visible = std::getenv("CUDA_VISIBLE_DEVICES");
    if (checked_out_pinned_bytes_ <= pin_limit &&
        bytes <= pin_limit - checked_out_pinned_bytes_ &&
        (!visible || *visible != '\0')) {
        CudaPinnedBuffer<uint8_t> fresh;
        if (fresh.try_allocate(bytes, cudaHostAllocDefault)) {
            staging_pinned_ = std::move(fresh);
            return true;
        }
    }
#else
    (void)bytes;
#endif
    return false;
}

void TieredKvCoordinator::release_staging_locked() noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    staging_pinned_.reset();
#endif
}

void TieredKvCoordinator::attach_custom_tier(std::shared_ptr<IKvTierBackend> tier) {
    if (!tier) return;
    std::lock_guard<std::mutex> attach_lock(attach_mutex_);
    if (worker_thread_.joinable()) {
        flush_pending_writes();
    }
    {
        std::lock_guard<std::mutex> tier_lock(tiers_mutex_);
        switch (tier->kind()) {
            case TierKind::L2HostRam:
                l2_tier_ = std::move(tier);
                break;
            case TierKind::L3LocalSsd:
                l3_tier_ = std::move(tier);
                break;
            case TierKind::L4RemoteLan:
                l4_tier_ = std::move(tier);
                break;
        }
    }
    if (codec_ != nullptr) {
        if (!worker_thread_.joinable()) {
            {
                std::lock_guard<std::mutex> qlock(queue_mutex_);
                stop_worker_ = false;
            }
            worker_thread_ = std::thread(&TieredKvCoordinator::worker_loop, this);
        }
        enabled_.store(true, std::memory_order_release);
    }
}

TieredKvCoordinator::TierSnapshot TieredKvCoordinator::snapshot_tiers() const {
    std::lock_guard<std::mutex> lock(tiers_mutex_);
    return TierSnapshot{l2_tier_, l3_tier_, l4_tier_};
}

std::shared_ptr<IKvTierBackend> TieredKvCoordinator::find_tier(TierKind kind) const {
    std::lock_guard<std::mutex> lock(tiers_mutex_);
    switch (kind) {
        case TierKind::L2HostRam: return l2_tier_;
        case TierKind::L3LocalSsd: return l3_tier_;
        case TierKind::L4RemoteLan: return l4_tier_;
    }
    return nullptr;
}

void TieredKvCoordinator::prune_tail_index_entries(
    const std::vector<std::pair<CacheKey, CacheKey>>& stale_entries) {
    if (stale_entries.empty()) return;
    std::lock_guard<std::mutex> lock(tail_index_mutex_);
    for (const auto& [anchor_key, tail_key] : stale_entries) {
        auto it = tail_index_.find(anchor_key);
        if (it == tail_index_.end()) continue;
        auto& bucket = it->second;
        for (auto bit = bucket.begin(); bit != bucket.end();) {
            if (bit->tail_key == tail_key) {
                const size_t entry_bytes = bit->accounted_bytes();
                tail_index_bytes_ =
                    (tail_index_bytes_ >= entry_bytes) ? (tail_index_bytes_ - entry_bytes) : 0u;
                bit = bucket.erase(bit);
            } else {
                ++bit;
            }
        }
        if (bucket.empty()) {
            tail_index_.erase(it);
            tail_anchors_.erase(
                std::remove(tail_anchors_.begin(), tail_anchors_.end(), anchor_key),
                tail_anchors_.end());
        }
    }
}

size_t TieredKvCoordinator::tail_index_anchor_count() const {
    std::lock_guard<std::mutex> lock(tail_index_mutex_);
    return tail_index_.size();
}

size_t TieredKvCoordinator::tail_index_entry_count() const {
    std::lock_guard<std::mutex> lock(tail_index_mutex_);
    size_t total = 0;
    for (const auto& [_, bucket] : tail_index_) {
        total += bucket.size();
    }
    return total;
}

TieredProbeResult TieredKvCoordinator::probe_prefix(std::span<const int32_t> prompt_tokens,
                                                    size_t l1_matched_tokens,
                                                    bool require_tail_state) {
    TieredProbeResult result{};
    if (!enabled_.load(std::memory_order_acquire) || !codec_) {
        return result;
    }

    const TierSnapshot tiers = snapshot_tiers();
    if (!tiers.l2 && !tiers.l3 && !tiers.l4) {
        return result;
    }

    const auto& id = codec_->identity();
    const size_t page_tokens = id.page_tokens;
    if (page_tokens == 0 || prompt_tokens.empty() || l1_matched_tokens >= prompt_tokens.size()) {
        return result;
    }

    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        ++promote_requests_;
    }

    const std::vector<CacheKey> all_page_keys =
        compute_page_key_chain(model_fp_, prompt_tokens, page_tokens);
    const size_t full_page_count = all_page_keys.size();
    const size_t l1_full_pages = l1_matched_tokens / page_tokens;
    const size_t tail_len = prompt_tokens.size() % page_tokens;
    const CacheKey last_full_key = (full_page_count > 0) ? all_page_keys.back() : CacheKey{};
    const std::span<const int32_t> tail_slice =
        (tail_len > 0)
            ? prompt_tokens.subspan(full_page_count * page_tokens, tail_len)
            : std::span<const int32_t>{};
    const CacheKey exact_tail_key =
        compute_tail_state_key(model_fp_, last_full_key, prompt_tokens.size(), tail_slice);

    const size_t full_page_bytes = codec_->serialized_kv_page_bytes(page_tokens);

    std::vector<std::pair<CacheKey, CacheKey>> candidate_stale;
    std::vector<CacheKey> live_tail_keys;
    bool all_active_tiers_probed_cleanly = true;

    auto probe_single_tier = [&](const std::shared_ptr<IKvTierBackend>& tier) -> TierCandidate {
        TierCandidate cand{};
        if (!tier || (tier->kind() == TierKind::L4RemoteLan && !cfg_.l4_max_promote_bytes)) {
            return cand;
        }
        if (!tier->is_healthy()) {
            all_active_tiers_probed_cleanly = false;
            return cand;
        }
        cand.tier = tier->kind();
        const uint64_t io_errors_before =
            (tier->kind() == TierKind::L2HostRam) ? 0u : tier->stats().io_errors;

        const ProbePrefixResult pr =
            tier->probe_prefix(all_page_keys, l1_full_pages, &exact_tail_key);
        if (pr.matched_full_pages > full_page_count - l1_full_pages) {
            all_active_tiers_probed_cleanly = false;
            return cand;
        }
        const size_t matched_full_pages = l1_full_pages + pr.matched_full_pages;

        size_t tail_blob_bytes = 0;
        std::vector<std::pair<CacheKey, CacheKey>> tier_missed_tails;

        if (pr.tail_state_present && matched_full_pages == full_page_count) {
            cand.total_matched_full_pages = full_page_count;
            cand.total_matched_tokens = prompt_tokens.size();
            cand.has_tail_state = true;
            cand.tail_state_key = exact_tail_key;
            tail_blob_bytes = pr.tail_state_bytes;
            live_tail_keys.push_back(exact_tail_key);
        } else {
            // Check prefix-anchored tail index for multi-turn requests where
            // the previous turn's TailState sits at an earlier committed_pos <= prompt_tokens.size().
            bool found_indexed_tail = false;
            const size_t min_k = l1_full_pages;
            for (size_t k = matched_full_pages + 1u; k-- > min_k;) {
                const CacheKey anchor_key =
                    (k > 0u) ? all_page_keys[k - 1u] : CacheKey{};
                std::vector<TailIndexEntry> matches;
                {
                    std::lock_guard<std::mutex> lock(tail_index_mutex_);
                    const auto it = tail_index_.find(anchor_key);
                    if (it != tail_index_.end()) {
                        for (const auto& entry : it->second) {
                            if (entry.committed_pos <= l1_matched_tokens ||
                                entry.committed_pos > prompt_tokens.size()) {
                                continue;
                            }
                            if (entry.committed_pos / page_tokens != k) {
                                continue;
                            }
                            const size_t tlen = entry.tail_tokens.size();
                            if (entry.committed_pos != k * page_tokens + tlen) {
                                continue;
                            }
                            if (tlen > 0u &&
                                std::memcmp(prompt_tokens.data() + k * page_tokens,
                                            entry.tail_tokens.data(),
                                            tlen * sizeof(int32_t)) != 0) {
                                continue;
                            }
                            matches.push_back(entry);
                        }
                    }
                }
                if (!matches.empty()) {
                    std::sort(matches.begin(), matches.end(),
                              [](const TailIndexEntry& a, const TailIndexEntry& b) {
                                  return a.committed_pos > b.committed_pos;
                              });
                    for (const auto& entry : matches) {
                        const ProbePrefixResult pr_tail =
                            tier->probe_prefix({}, 0u, &entry.tail_key);
                        if (pr_tail.tail_state_present) {
                            cand.total_matched_full_pages = k;
                            cand.total_matched_tokens = entry.committed_pos;
                            cand.has_tail_state = true;
                            cand.tail_state_key = entry.tail_key;
                            tail_blob_bytes = pr_tail.tail_state_bytes;
                            live_tail_keys.push_back(entry.tail_key);
                            found_indexed_tail = true;
                            break;
                        }
                        tier_missed_tails.emplace_back(anchor_key, entry.tail_key);
                    }
                    if (found_indexed_tail) {
                        break;
                    }
                }
            }

            if (!found_indexed_tail && matched_full_pages > l1_full_pages) {
                const size_t aligned_pos = matched_full_pages * page_tokens;
                if (require_tail_state) {
                    // Fallback: check checkpointed tail state at aligned full-page boundary
                    // (e.g., populated by a remote peer on L4 not in local tail_index_).
                    if (aligned_pos < prompt_tokens.size()) {
                        const CacheKey aligned_last_key = all_page_keys[matched_full_pages - 1u];
                        const CacheKey aligned_tail_key =
                            compute_tail_state_key(model_fp_, aligned_last_key, aligned_pos, {});
                        const ProbePrefixResult pr2 =
                            tier->probe_prefix({}, 0u, &aligned_tail_key);
                        if (pr2.tail_state_present) {
                            cand.total_matched_full_pages = matched_full_pages;
                            cand.total_matched_tokens = aligned_pos;
                            cand.has_tail_state = true;
                            cand.tail_state_key = aligned_tail_key;
                            tail_blob_bytes = pr2.tail_state_bytes;
                            live_tail_keys.push_back(aligned_tail_key);
                        }
                    }
                } else {
                    cand.total_matched_full_pages = matched_full_pages;
                    cand.total_matched_tokens = aligned_pos;
                    cand.has_tail_state = false;
                }
            }
        }

        if (!tier_missed_tails.empty()) {
            const bool tier_clean =
                tier->is_healthy() &&
                (tier->kind() == TierKind::L2HostRam ||
                 tier->stats().io_errors == io_errors_before);
            if (tier_clean) {
                candidate_stale.insert(
                    candidate_stale.end(), tier_missed_tails.begin(), tier_missed_tails.end());
            } else {
                all_active_tiers_probed_cleanly = false;
            }
        }

        if (cand.total_matched_tokens <= l1_matched_tokens) {
            return cand;
        }
        if (require_tail_state && !cand.has_tail_state) {
            return cand;
        }

        const size_t pages_to_fetch = cand.total_matched_full_pages - l1_full_pages;
        size_t transfer_bytes = 0;
        if (cand.tier == TierKind::L4RemoteLan) {
            const auto bytes = l4_promotion_bytes(*codec_, pages_to_fetch,
                cand.total_matched_tokens, cand.has_tail_state, cfg_.l4_max_promote_bytes);
            if (!bytes) return cand;
            transfer_bytes = *bytes;
        } else {
            transfer_bytes = pages_to_fetch * full_page_bytes;
        }
        if (cand.has_tail_state && cand.tier != TierKind::L4RemoteLan) {
            if (tail_blob_bytes > 0) {
                transfer_bytes += tail_blob_bytes;
            } else {
                const size_t cand_tail_len =
                    cand.total_matched_tokens - cand.total_matched_full_pages * page_tokens;
                transfer_bytes += codec_->serialized_state_bytes(cand.total_matched_tokens);
                if (cand_tail_len > 0) {
                    transfer_bytes += codec_->serialized_kv_page_bytes(cand_tail_len);
                }
            }
        }

        cand.valid = true;
        cand.estimated_transfer_bytes = transfer_bytes;

        const size_t gained_tokens = cand.total_matched_tokens - l1_matched_tokens;
        const CostDecision decision = cost_gate_.evaluate(
            tier->kind(), transfer_bytes, gained_tokens,
            tier->bandwidth_mbps(), id.prefill_tokens_per_sec);
        cand.cost_gate_passed = decision.should_promote;
        return cand;
    };

    TierCandidate best_passed{};
    bool any_cost_rejected = false;

    auto consider = [&](const TierCandidate& cand) {
        if (!cand.valid) return;
        if (!cand.cost_gate_passed) {
            any_cost_rejected = true;
            return;
        }
        if (!best_passed.valid ||
            cand.total_matched_tokens > best_passed.total_matched_tokens) {
            best_passed = cand;
        }
    };

    // Probe L2 first; skip slower tiers if L2 already satisfies the full prompt and passes cost gate.
    const TierCandidate l2_cand = probe_single_tier(tiers.l2);
    consider(l2_cand);

    const bool l2_full_hit =
        best_passed.valid && best_passed.total_matched_tokens == prompt_tokens.size();

    bool probed_l3 = false;
    bool probed_l4 = false;
    if (!l2_full_hit) {
        if (tiers.l3) {
            probed_l3 = true;
            consider(probe_single_tier(tiers.l3));
        }
        if (tiers.l4) {
            const bool l3_full_hit =
                best_passed.valid && best_passed.total_matched_tokens == prompt_tokens.size();
            if (!l3_full_hit) {
                probed_l4 = true;
                consider(probe_single_tier(tiers.l4));
            }
        }
    }

    if ((tiers.l3 && !probed_l3) || (tiers.l4 && !probed_l4)) {
        all_active_tiers_probed_cleanly = false;
    }

    // Prune tail_index_ entries confirmed evicted across every active healthy tier so
    // future probes never incur repeated stale-key RTT cascades on L4.
    if (all_active_tiers_probed_cleanly && !candidate_stale.empty()) {
        std::vector<std::pair<CacheKey, CacheKey>> to_prune;
        to_prune.reserve(candidate_stale.size());
        for (const auto& item : candidate_stale) {
            const bool still_live =
                std::find(live_tail_keys.begin(), live_tail_keys.end(), item.second) !=
                live_tail_keys.end();
            if (!still_live) {
                to_prune.push_back(item);
            }
        }
        prune_tail_index_entries(to_prune);
    }

    if (any_cost_rejected) {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        ++promote_cost_skips_;
    }

    if (!best_passed.valid) {
        result.skipped_by_cost_gate = any_cost_rejected;
        return result;
    }

    result.hit = true;
    result.source_tier = best_passed.tier;
    result.l1_matched_full_pages = l1_full_pages;
    result.l1_matched_tokens = l1_matched_tokens;
    result.total_matched_full_pages = best_passed.total_matched_full_pages;
    result.total_matched_tokens = best_passed.total_matched_tokens;
    result.has_tail_state = best_passed.has_tail_state;
    result.tail_state_key = best_passed.tail_state_key;
    result.page_keys.assign(
        all_page_keys.begin(),
        all_page_keys.begin() + static_cast<std::ptrdiff_t>(best_passed.total_matched_full_pages));
    result.estimated_transfer_bytes = best_passed.estimated_transfer_bytes;
    result.skipped_by_cost_gate = false;
    return result;
}

TieredPromoteResult TieredKvCoordinator::promote_prefix(const TieredProbeResult& probe,
                                                        std::span<const int32_t> prompt_tokens,
                                                        std::span<const int32_t> target_pages,
                                                        int32_t target_state_slot) {
    const auto t0 = SteadyClock::now();

    TieredPromoteResult res{};
    res.source_tier = probe.source_tier;

    if (!enabled_.load(std::memory_order_acquire) || !codec_ || !probe.hit) {
        return res;
    }
    const std::shared_ptr<IKvTierBackend> tier = find_tier(probe.source_tier);
    if (!tier) {
        return res;
    }

    const size_t page_tokens = codec_->identity().page_tokens;
    if (page_tokens == 0 ||
        probe.total_matched_tokens > prompt_tokens.size() ||
        probe.total_matched_tokens <= probe.l1_matched_tokens ||
        probe.l1_matched_full_pages != probe.l1_matched_tokens / page_tokens ||
        probe.total_matched_full_pages != probe.total_matched_tokens / page_tokens ||
        probe.page_keys.size() != probe.total_matched_full_pages) {
        return res;
    }

    const size_t aligned_tokens = probe.total_matched_full_pages * page_tokens;
    const size_t tail_tokens_len = probe.total_matched_tokens - aligned_tokens;
    if (tail_tokens_len > 0 && !probe.has_tail_state) {
        return res;
    }

    const size_t needed_pages = probe.total_matched_full_pages + (tail_tokens_len > 0 ? 1u : 0u);
    if (target_pages.size() < needed_pages) {
        return res;
    }

    const size_t num_fetch_pages = probe.total_matched_full_pages - probe.l1_matched_full_pages;
    // A caller can supply a probe from a coordinator with a different budget.
    if (probe.source_tier == TierKind::L4RemoteLan &&
        !l4_promotion_bytes(*codec_, num_fetch_pages, probe.total_matched_tokens,
                            probe.has_tail_state, cfg_.l4_max_promote_bytes)) {
        return res;
    }

    // A probe may be stale or belong to another checkpoint. Bind every key
    // to this request, including pages already in L1 that won't be fetched.
    CacheKey anchor{};
    for (size_t i = 0; i < probe.total_matched_full_pages; ++i) {
        anchor = compute_kv_page_key(model_fp_, anchor,
                                     prompt_tokens.subspan(i * page_tokens, page_tokens));
        if (anchor != probe.page_keys[i]) return res;
    }
    if (probe.has_tail_state &&
        probe.tail_state_key != compute_tail_state_key(
            model_fp_, anchor, probe.total_matched_tokens,
            prompt_tokens.subspan(aligned_tokens, tail_tokens_len))) {
        return res;
    }

    // 1. Validate each batch before retaining its blobs or fetching another frame.
    const size_t expected_full_page_bytes = codec_->serialized_kv_page_bytes(page_tokens);
    std::vector<std::span<const uint8_t>> page_payloads(num_fetch_pages);
    std::vector<IKvTierBackend::SharedBlob> page_blobs;
    auto remaining = std::span<const CacheKey>(probe.page_keys).subspan(probe.l1_matched_full_pages);
    page_blobs.reserve(num_fetch_pages);
    while (!remaining.empty()) {
        // L4 may stop at the wire frame limit after any complete page. Only
        // advance by actual hits, so a real miss ends the next read immediately.
        std::vector<IKvTierBackend::SharedBlob> batch;
        const size_t hits = tier->get_blobs_batch_shared(remaining, batch);
        if (!hits || hits > remaining.size() || batch.size() < hits ||
            (hits < remaining.size() && probe.source_tier != TierKind::L4RemoteLan)) {
            return res;
        }
        for (size_t i = 0; i < hits; ++i) {
            if (!batch[i]) return res;
            const size_t idx = page_blobs.size();
            const size_t page_idx = probe.l1_matched_full_pages + idx;
            const auto expected_tokens = prompt_tokens.subspan(page_idx * page_tokens, page_tokens);
            BlobHeader hdr{};
            if (!validate_blob_envelope(*batch[i], probe.page_keys[page_idx],
                                        CacheObjectKind::KvPage, expected_tokens,
                                        hdr, page_payloads[idx]) ||
                hdr.committed_pos != page_tokens ||
                page_payloads[idx].size() != expected_full_page_bytes) {
                std::lock_guard<std::mutex> lock(stats_mutex_);
                ++promote_crc_errors_;
                return res;
            }
            page_blobs.push_back(std::move(batch[i]));
        }
        remaining = remaining.subspan(hits);
    }

    // 2. Fetch and validate the optional tail before mutating GPU L1.
    IKvTierBackend::SharedBlob tail_blob;
    BlobHeader tail_hdr{};
    std::span<const uint8_t> tail_payload{};
    if (probe.has_tail_state) {
        tail_blob = tier->get_blob_shared(probe.tail_state_key);
        if (!tail_blob) return res;
        const std::span<const int32_t> expected_tail_tokens =
            (tail_tokens_len > 0)
                ? prompt_tokens.subspan(aligned_tokens, tail_tokens_len)
                : std::span<const int32_t>{};
        const size_t expected_state_bytes =
            codec_->serialized_state_bytes(probe.total_matched_tokens);
        const size_t expected_partial_kv_bytes =
            (tail_tokens_len > 0) ? codec_->serialized_kv_page_bytes(tail_tokens_len) : 0u;

        if (!validate_blob_envelope(*tail_blob, probe.tail_state_key,
                                    CacheObjectKind::TailState, expected_tail_tokens,
                                    tail_hdr, tail_payload) ||
            tail_hdr.committed_pos != probe.total_matched_tokens ||
            tail_hdr.token_count != tail_tokens_len ||
            tail_hdr.state_bytes != expected_state_bytes ||
            tail_payload.size() < expected_state_bytes ||
            tail_payload.size() - expected_state_bytes != expected_partial_kv_bytes) {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            ++promote_crc_errors_;
            return res;
        }
    }

    // 3. Import validated payloads into L1 GPU pages and state slot via pinned staging buffer.
    size_t promoted_bytes = 0;
    {
        std::lock_guard<std::mutex> lock(staging_mutex_);
        for (size_t i = 0; i < num_fetch_pages; ++i) {
            const size_t page_idx = probe.l1_matched_full_pages + i;
            const auto payload = page_payloads[i];
            const void* src_ptr = payload.data();
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
            if (!payload.empty() && ensure_pinned_staging_locked(payload.size())) {
                std::memcpy(staging_pinned_.data(), payload.data(), payload.size());
                src_ptr = staging_pinned_.data();
            }
#endif
            if (!codec_->import_kv_page(target_pages[page_idx], page_tokens,
                                        src_ptr, payload.size())) {
                return res;
            }
            promoted_bytes += page_blobs[i]->size();
        }

        if (probe.has_tail_state) {
            const size_t st_bytes = static_cast<size_t>(tail_hdr.state_bytes);
            const size_t partial_kv_bytes = tail_payload.size() - st_bytes;
            const uint8_t* state_ptr = (st_bytes > 0) ? tail_payload.data() : nullptr;
            const uint8_t* partial_ptr =
                (partial_kv_bytes > 0) ? (tail_payload.data() + st_bytes) : nullptr;
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
            if (!tail_payload.empty() && ensure_pinned_staging_locked(tail_payload.size())) {
                std::memcpy(staging_pinned_.data(), tail_payload.data(), tail_payload.size());
                state_ptr = (st_bytes > 0) ? staging_pinned_.data() : nullptr;
                partial_ptr = (partial_kv_bytes > 0) ? (staging_pinned_.data() + st_bytes) : nullptr;
            }
#endif
            if (!codec_->import_state_slot(target_state_slot, probe.total_matched_tokens,
                                           state_ptr, st_bytes)) {
                return res;
            }

            if (tail_tokens_len > 0 && partial_kv_bytes > 0) {
                if (!codec_->import_kv_page(target_pages[probe.total_matched_full_pages],
                                            tail_tokens_len, partial_ptr, partial_kv_bytes)) {
                    return res;
                }
            }
            promoted_bytes += tail_blob->size();
        }
    }

    // 4. Backfill L2 Host RAM automatically when promoting from a deeper tier (e.g. L4 LAN),
    //    passing SharedBlob directly to avoid redundant copies into L2.
    if (probe.source_tier != TierKind::L2HostRam) {
        const std::shared_ptr<IKvTierBackend> l2 = find_tier(TierKind::L2HostRam);
        if (l2) {
            for (size_t i = 0; i < num_fetch_pages; ++i) {
                const size_t page_idx = probe.l1_matched_full_pages + i;
                (void)l2->put_blob_shared(probe.page_keys[page_idx], page_blobs[i]);
            }
            if (probe.has_tail_state) {
                (void)l2->put_blob_shared(probe.tail_state_key, tail_blob);
            }
        }
    }

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();

    res.ok = true;
    res.promoted_full_pages = num_fetch_pages;
    res.promoted_tail_state = probe.has_tail_state;
    res.new_committed_tokens = probe.total_matched_tokens;
    res.promoted_bytes = promoted_bytes;
    res.latency_ms = elapsed_ms;

    // Count strictly newly promoted tokens beyond what L1 already matched (including any
    // partial tail page already resident in L1).
    const size_t base_l1_tokens = std::max(
        probe.l1_matched_tokens, probe.l1_matched_full_pages * page_tokens);
    const size_t newly_promoted_tokens =
        (probe.total_matched_tokens > base_l1_tokens)
            ? (probe.total_matched_tokens - base_l1_tokens)
            : 0u;

    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        ++promote_hits_;
        promote_pages_ += num_fetch_pages;
        if (probe.has_tail_state) {
            ++promote_states_;
        }
        promote_tokens_ += newly_promoted_tokens;
        promote_bytes_ += promoted_bytes;
        promote_latency_ms_sum_ += elapsed_ms;
    }

    return res;
}

bool TieredKvCoordinator::write_through_full_page(int32_t page_id,
                                                  const CacheKey& page_key,
                                                  std::span<const int32_t> page_tokens) {
    if (!enabled_.load(std::memory_order_acquire) || !codec_) return false;
    if (!cfg_.l2_write_through && !cfg_.l4_write_through &&
        find_tier(TierKind::L3LocalSsd) == nullptr) {
        return false;
    }

    const size_t expected_page_tokens = codec_->identity().page_tokens;
    if (expected_page_tokens == 0 || page_tokens.size() != expected_page_tokens) {
        return false;
    }

    const size_t kv_bytes = codec_->serialized_kv_page_bytes(expected_page_tokens);
    if (kv_bytes == 0) {
        return false;
    }

    WriteTask task;
    task.key = page_key;
    task.kind = CacheObjectKind::KvPage;
    task.committed_pos = expected_page_tokens;
    task.state_bytes = 0;
    return export_and_enqueue(std::move(task), page_tokens, -1, page_id, kv_bytes);
}

bool TieredKvCoordinator::write_through_tail_state(int32_t state_slot_id,
                                                   int32_t partial_page_id,
                                                   size_t committed_pos,
                                                   const CacheKey& last_full_page_key,
                                                   std::span<const int32_t> tail_tokens) {
    if (!enabled_.load(std::memory_order_acquire) || !codec_ || committed_pos == 0) return false;
    if (!cfg_.l2_write_through && !cfg_.l4_write_through &&
        find_tier(TierKind::L3LocalSsd) == nullptr) {
        return false;
    }

    const size_t page_tokens = codec_->identity().page_tokens;
    if (page_tokens == 0) return false;

    const size_t expected_tail_len = committed_pos % page_tokens;
    if (tail_tokens.size() != expected_tail_len) {
        return false;
    }

    const size_t state_bytes = codec_->serialized_state_bytes(committed_pos);
    const size_t partial_kv_bytes =
        (expected_tail_len > 0) ? codec_->serialized_kv_page_bytes(expected_tail_len) : 0u;
    if (state_bytes > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    WriteTask task;
    task.key = compute_tail_state_key(model_fp_, last_full_page_key, committed_pos, tail_tokens);
    task.anchor_full_page_key = last_full_page_key;
    task.kind = CacheObjectKind::TailState;
    task.committed_pos = committed_pos;
    task.state_bytes = static_cast<uint32_t>(state_bytes);
    return export_and_enqueue(std::move(task), tail_tokens, state_slot_id,
                              partial_page_id, partial_kv_bytes);
}

void TieredKvCoordinator::write_through_session_pages(std::span<const int32_t> session_tokens,
                                                      std::span<const int32_t> session_pages,
                                                      size_t prev_full_pages,
                                                      size_t new_full_pages) {
    if (!enabled_.load(std::memory_order_acquire) || !codec_) return;
    const size_t page_tokens = codec_->identity().page_tokens;
    if (page_tokens == 0 || new_full_pages <= prev_full_pages) return;

    const size_t max_full = std::min(
        new_full_pages, std::min(session_pages.size(), session_tokens.size() / page_tokens));
    if (max_full <= prev_full_pages) return;

    const std::vector<CacheKey> keys = compute_page_key_chain(
        model_fp_, session_tokens.subspan(0u, max_full * page_tokens), page_tokens);
    for (size_t i = prev_full_pages; i < max_full; ++i) {
        (void)write_through_full_page(
            session_pages[i], keys[i], session_tokens.subspan(i * page_tokens, page_tokens));
    }
}

bool TieredKvCoordinator::export_and_enqueue(WriteTask metadata,
                                             std::span<const int32_t> tokens,
                                             int32_t state_slot,
                                             int32_t page_id,
                                             size_t kv_bytes) {
    // Token count is bounded by the codec's uint32_t page size. Reserve before
    // staging or invoking the codec, including the envelope and token copy.
    const size_t prefix = sizeof(BlobHeader) + tokens.size_bytes();
    const size_t fixed = prefix + metadata.state_bytes;
    const size_t cap = cfg_.l2_max_pending_bytes;
    {
        // Replacing a tier drains all outstanding writes. Pause new reservations
        // during that drain so continuous producers cannot starve the swap.
        // Only admission needs this gate, never export, completion or release.
        std::lock_guard<std::mutex> admission(attach_mutex_);
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stop_worker_) return false;
        if (pending_writes_ >= cfg_.l2_max_pending_writes ||
            fixed > cap - pending_bytes_ || kv_bytes > cap - pending_bytes_ - fixed) {
            std::lock_guard<std::mutex> sl(stats_mutex_);
            ++write_through_dropped_;
            return false;
        }
        ++pending_writes_;
        pending_bytes_ += fixed + kv_bytes;
    }
    struct Reservation {
        TieredKvCoordinator& owner;
        size_t bytes;
        ~Reservation() { if (bytes) owner.release_write(bytes); }
    } reservation{*this, fixed + kv_bytes};

    // Destroy the blob before releasing its reservation on every failed export.
    // Pre-allocate and fault the full pageable envelope buffer OUTSIDE staging_mutex_.
    auto task = std::move(metadata);
    const size_t payload_bytes = task.state_bytes + kv_bytes;
    task.token_count = static_cast<uint32_t>(tokens.size());
    task.blob.resize(prefix + payload_bytes);
    if (!tokens.empty()) {
        std::memcpy(task.blob.data() + kBlobHeaderBytes, tokens.data(), tokens.size_bytes());
    }

    if (payload_bytes > 0u || task.kind == CacheObjectKind::TailState) {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        CudaPinnedBuffer<uint8_t> detached_pinned;
        size_t detached_bytes = 0;
        {
            std::lock_guard<std::mutex> lock(staging_mutex_);
            const bool use_pinned =
                (payload_bytes > 0u) && ensure_pinned_staging_locked(payload_bytes);
            uint8_t* export_dst =
                use_pinned ? staging_pinned_.data() : (task.blob.data() + prefix);
            if (task.kind == CacheObjectKind::TailState &&
                !codec_->export_state_slot(state_slot, task.committed_pos,
                                           task.state_bytes ? export_dst : nullptr,
                                           task.state_bytes)) {
                return false;
            }
            if (kv_bytes && !codec_->export_kv_page(page_id, tokens.size(),
                                                    export_dst + task.state_bytes, kv_bytes)) {
                return false;
            }
            if (use_pinned) {
                // Detach pinned buffer so large pinned->pageable memcpy runs outside staging_mutex_.
                detached_pinned = std::move(staging_pinned_);
                detached_bytes = detached_pinned.bytes();
                checked_out_pinned_bytes_ += detached_bytes;
            }
        }
        if (detached_pinned) {
            struct PinnedReturnGuard {
                TieredKvCoordinator& owner;
                CudaPinnedBuffer<uint8_t>& buf;
                size_t bytes;
                ~PinnedReturnGuard() noexcept {
                    std::lock_guard<std::mutex> lock(owner.staging_mutex_);
                    owner.checked_out_pinned_bytes_ -= bytes;
                    if (buf && buf.bytes() > owner.staging_pinned_.bytes()) {
                        // Swap so any smaller buffer is freed outside staging_mutex_.
                        std::swap(owner.staging_pinned_, buf);
                    }
                }
            } return_guard{*this, detached_pinned, detached_bytes};
            std::memcpy(task.blob.data() + prefix, detached_pinned.data(), payload_bytes);
        }
#else
        std::lock_guard<std::mutex> lock(staging_mutex_);
        uint8_t* export_dst = task.blob.data() + prefix;
        if (task.kind == CacheObjectKind::TailState &&
            !codec_->export_state_slot(state_slot, task.committed_pos,
                                       task.state_bytes ? export_dst : nullptr,
                                       task.state_bytes)) {
            return false;
        }
        if (kv_bytes && !codec_->export_kv_page(page_id, tokens.size(),
                                                export_dst + task.state_bytes, kv_bytes)) {
            return false;
        }
#endif
    }
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stop_worker_) return false;
        write_queue_.push_back(std::move(task));
        reservation.bytes = 0; // The worker owns this reservation until the blob is freed.
        std::lock_guard<std::mutex> sl(stats_mutex_);
        ++write_through_enqueued_;
    }
    queue_cv_.notify_one();
    return true;
}

void TieredKvCoordinator::release_write(size_t bytes) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    pending_bytes_ -= bytes;
    if (--pending_writes_ == 0) flush_cv_.notify_all();
}

void TieredKvCoordinator::worker_loop() {
    while (true) {
        WriteTask task;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this]() { return stop_worker_ || !write_queue_.empty(); });
            if (write_queue_.empty()) {
                if (stop_worker_) break;
                continue;
            }
            task = std::move(write_queue_.front());
            write_queue_.pop_front();
        }

        const size_t bytes = task.blob.size();
        try {
            process_write_task(std::move(task));
        } catch (...) {
            // A failing optional tier must not terminate the inference process.
            std::lock_guard<std::mutex> lock(stats_mutex_);
            ++write_through_dropped_;
        }
        release_write(bytes);
    }
}

void TieredKvCoordinator::process_write_task(WriteTask task) {
    auto& blob = task.blob;
    const size_t prefix = sizeof(BlobHeader) + task.token_count * sizeof(int32_t);
    BlobHeader hdr{};
    hdr.magic = kBlobMagic;
    hdr.schema_version = kBlobSchemaVersion;
    hdr.object_kind = static_cast<uint8_t>(task.kind);
    hdr.reserved = 0;
    hdr.key_hi = task.key.hi;
    hdr.key_lo = task.key.lo;
    hdr.committed_pos = static_cast<uint64_t>(task.committed_pos);
    hdr.token_count = task.token_count;
    hdr.state_bytes = task.state_bytes;
    hdr.payload_bytes = blob.size() - prefix;
    hdr.payload_crc32c = crc32c(blob.data() + prefix, blob.size() - prefix);
    hdr.header_crc32c = compute_header_crc(hdr);
    encode_blob_header(hdr, blob.data());

    // Freeze the already-assembled envelope into an immutable SharedBlob (O(1) move, zero copy)
    // so L2HostTier takes ownership directly without duplicating multi-MiB payloads.
    const size_t blob_size = blob.size();
    IKvTierBackend::SharedBlob shared_blob =
        std::make_shared<std::vector<uint8_t>>(std::move(blob));
    const TierSnapshot tiers = snapshot_tiers();

    bool wrote_any = false;
    if (tiers.l2 && cfg_.l2_write_through) {
        if (tiers.l2->put_blob_shared(task.key, shared_blob)) {
            wrote_any = true;
        }
    }
    if (tiers.l3) {
        if (tiers.l3->put_blob_shared(task.key, shared_blob)) {
            wrote_any = true;
        }
    }
    if (tiers.l4 && cfg_.l4_write_through && tiers.l4->is_healthy()) {
        if (tiers.l4->put_blob_shared(task.key, shared_blob)) {
            wrote_any = true;
        }
    }

    if (wrote_any && task.kind == CacheObjectKind::TailState) {
        index_tail(task, *shared_blob);
    }

    std::lock_guard<std::mutex> lock(stats_mutex_);
    ++write_through_completed_;
    if (wrote_any) {
        write_through_bytes_ += blob_size;
    }
}

void TieredKvCoordinator::index_tail(const WriteTask& task, std::span<const uint8_t> blob) {
    const size_t cap = cfg_.tail_index_max_bytes;
    if (!cap || !cfg_.tail_index_max_anchors || !cfg_.tail_index_max_entries_per_anchor) return;

    TailIndexEntry entry{task.key, task.committed_pos, {}};
    entry.tail_tokens.resize(task.token_count);
    if (task.token_count) {
        std::memcpy(entry.tail_tokens.data(), blob.data() + sizeof(BlobHeader),
                    task.token_count * sizeof(int32_t));
    }
    const size_t bytes = entry.accounted_bytes();
    if (bytes > cap) return;

    std::lock_guard<std::mutex> lock(tail_index_mutex_);
    const auto anchor = task.anchor_full_page_key;
    if (auto it = tail_index_.find(anchor); it != tail_index_.end()) {
        auto& bucket = it->second;
        for (const auto& e : bucket) {
            if (e.tail_key == task.key) return;
        }
        if (bucket.size() >= cfg_.tail_index_max_entries_per_anchor) {
            tail_index_bytes_ -= bucket.front().accounted_bytes();
            bucket.erase(bucket.begin());
            ++tail_index_evictions_;
        }
    }

    // Evict entire oldest anchors. These are only continuation hints; exact
    // tail requests still probe the content-addressed tiers directly.
    while (!tail_anchors_.empty() &&
           (tail_index_bytes_ > cap - bytes ||
            (tail_index_.size() >= cfg_.tail_index_max_anchors && !tail_index_.contains(anchor)))) {
        auto victim = tail_index_.find(tail_anchors_.front());
        if (victim != tail_index_.end()) {
            for (const auto& e : victim->second) tail_index_bytes_ -= e.accounted_bytes();
            tail_index_evictions_ += victim->second.size();
            tail_index_.erase(victim);
        }
        tail_anchors_.pop_front();
    }
    auto [it, created] = tail_index_.try_emplace(anchor);
    try {
        it->second.push_back(std::move(entry));
        if (created) tail_anchors_.push_back(anchor);
    } catch (...) {
        if (created) tail_index_.erase(it);
        throw;
    }
    tail_index_bytes_ += bytes;
}

void TieredKvCoordinator::flush_pending_writes() {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    flush_cv_.wait(lock, [this]() { return pending_writes_ == 0; });
}

void TieredKvCoordinator::clear() {
    flush_pending_writes();
    {
        std::lock_guard<std::mutex> lock(tail_index_mutex_);
        tail_index_.clear();
        tail_anchors_.clear();
        tail_index_bytes_ = 0;
    }
    const TierSnapshot tiers = snapshot_tiers();
    if (tiers.l2) {
        tiers.l2->clear();
    }
    if (tiers.l3) {
        tiers.l3->clear();
    }
}

KvTierStats TieredKvCoordinator::stats() const {
    KvTierStats s{};
    s.enabled = enabled_.load(std::memory_order_acquire);
    const TierSnapshot tiers = snapshot_tiers();
    if (tiers.l2) {
        s.l2 = tiers.l2->stats();
    } else {
        s.l2.kind = TierKind::L2HostRam;
    }
    if (tiers.l3) {
        s.l3 = tiers.l3->stats();
    } else {
        s.l3.kind = TierKind::L3LocalSsd;
    }
    if (tiers.l4) {
        s.l4 = tiers.l4->stats();
    } else {
        s.l4.kind = TierKind::L4RemoteLan;
    }

    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        s.pending_writes = pending_writes_;
        s.pending_bytes = pending_bytes_;
    }
    {
        std::lock_guard<std::mutex> lock(tail_index_mutex_);
        s.tail_index_bytes = tail_index_bytes_;
        s.tail_index_evictions = tail_index_evictions_;
    }
    std::lock_guard<std::mutex> lock(stats_mutex_);
    s.promote_requests = promote_requests_;
    s.promote_hits = promote_hits_;
    s.promote_pages = promote_pages_;
    s.promote_states = promote_states_;
    s.promote_tokens = promote_tokens_;
    s.promote_bytes = promote_bytes_;
    s.promote_latency_ms_sum = promote_latency_ms_sum_;
    s.promote_cost_skips = promote_cost_skips_;
    s.promote_crc_errors = promote_crc_errors_;
    s.write_through_enqueued = write_through_enqueued_;
    s.write_through_completed = write_through_completed_;
    s.write_through_dropped = write_through_dropped_;
    s.write_through_bytes = write_through_bytes_;
    return s;
}

} // namespace q4::engine::kv_tier
