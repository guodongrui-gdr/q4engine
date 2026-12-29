#include "engine/core/scheduler.hpp"
#include "engine/core/server.hpp"
#include "engine/core/session.hpp"
#include "test_common.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace q4::engine;

namespace {

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        std::ostringstream oss;
        oss << "FAIL line " << line << ": " << expr;
        throw q4::test::TestFailure(oss.str());
    }
}

#define CHECK(expr) require((expr), #expr, __LINE__)

std::vector<int32_t> make_tokens(size_t n, int32_t seed = 100) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<int32_t>((static_cast<uint64_t>(seed) * 1315423911ULL + i * 2654435761ULL) & 0x3FFFFULL);
    }
    return out;
}

void assert_pool_invariants(const SessionPool& pool) {
    std::string err;
    if (!pool.verify_invariants(err)) {
        throw q4::test::TestFailure("Invariant violation: " + err);
    }
}

// -----------------------------------------------------------------------------
// SessionPool tests
// -----------------------------------------------------------------------------

void test_geometry_and_budgets() {
    static_assert(SessionGeometry::kPageTokens == 2112);
    static_assert(SessionGeometry::kCompressRatio == 4);
    static_assert(SessionGeometry::kCompressedBlocksPerPage == 528);
    static_assert(SessionGeometry::kTopKBlocks == 512);
    static_assert(SessionGeometry::kMaxContextTokens == 1048576);
    static_assert(SessionGeometry::kMaxPagesPerSequence == 497);
    static_assert(SessionGeometry::kGdnStateBytesPerLayer == 32ULL * 128ULL * 128ULL * 4ULL);
    static_assert(SessionGeometry::kKvPageBytes == 12840960ULL);
    static_assert(SessionGeometry::kResidentStateBytes == 64544976ULL);
    static_assert(131072 % SessionGeometry::kVllmAlignTokens == 512);
    static_assert(524288 % SessionGeometry::kVllmAlignTokens == 2048);

    SessionPoolConfig cfg;
    cfg.max_pages = 100;
    cfg.max_kv_bytes = 3 * SessionGeometry::kKvPageBytes + 1000;
    cfg.max_state_slots = 50;
    cfg.max_state_bytes = 2 * SessionGeometry::kResidentStateBytes + 500;
    SessionPool pool(cfg);
    CHECK(pool.effective_max_pages() == 3);
    CHECK(pool.effective_max_state_slots() == 2);
    assert_pool_invariants(pool);

    // Reject writes exceeding max_seq_len (1,048,576) without silent truncation.
    SessionPool big(SessionPoolConfig{.max_pages = 500, .max_state_slots = 4});
    const SessionId sid = big.create_session(0xABCD);
    std::string err;
    CHECK(!big.prepare_write(sid, SessionGeometry::kMaxContextTokens + 1, &err).has_value());
    CHECK(!err.empty());
    assert_pool_invariants(big);
}

void test_resident_tail_vs_aligned_prefix_and_boundaries() {
    SessionPoolConfig cfg;
    cfg.max_pages = 64;
    cfg.max_state_slots = 16;
    cfg.config_hash = 0x1234;
    SessionPool pool(cfg);

    // Test adjacent boundary lengths around page (2112) and vLLM alignment (2176).
    const std::vector<size_t> boundaries = {2111, 2112, 2113, 2175, 2176, 2177};
    for (size_t idx = 0; idx < boundaries.size(); ++idx) {
        const size_t prefix_len = boundaries[idx];
        const size_t append_len = 64;
        auto full_prompt = make_tokens(prefix_len + append_len, static_cast<int32_t>(idx + 1));
        std::span<const int32_t> prefix(full_prompt.data(), prefix_len);

        const SessionId sid = pool.create_session(0x1234);
        auto wp = pool.prepare_write(sid, prefix_len);
        CHECK(wp.has_value());
        CHECK(pool.commit_tokens(sid, prefix, /*pending_token=*/9999));

        auto view = pool.inspect_session(sid);
        CHECK(view.has_value());
        CHECK(view->committed_pos == prefix_len);
        CHECK(view->pending_token.has_value() && *view->pending_token == 9999);

        // Same-session incremental lookup hits ExactResidentTail (0 alignment recompute!).
        const auto tail_hit = pool.lookup_prefix(full_prompt, 0x1234, sid);
        CHECK(tail_hit.kind == PrefixMatchKind::ExactResidentTail);
        CHECK(tail_hit.matched_tokens == prefix_len);
        CHECK(tail_hit.recompute_tokens == append_len);
        CHECK(tail_hit.aligned_vllm_recompute_tokens == (prefix_len % 2176));
        CHECK(tail_hit.resident_tail_saved_tokens == (prefix_len % 2176));
        CHECK(tail_hit.state_slot == view->state_slot);

        // Attaching same-session resident tail must NOT double-retain refcounts.
        const int32_t slot_rc_before = pool.state_refcount(view->state_slot);
        CHECK(pool.attach_prefix(sid, tail_hit, full_prompt));
        CHECK(pool.state_refcount(view->state_slot) == slot_rc_before);

        // Config mismatch MUST NOT hit.
        const auto wrong_cfg = pool.lookup_prefix(full_prompt, 0xDEAD, sid);
        CHECK(wrong_cfg.kind == PrefixMatchKind::Miss);

        // Single token mutation in prefix MUST NOT hit resident tail.
        auto mutated = full_prompt;
        mutated[prefix_len / 2] ^= 1;
        const auto bad_tok = pool.lookup_prefix(mutated, 0x1234, sid);
        CHECK(bad_tok.kind == PrefixMatchKind::Miss);

        // Destroy session: completed full 2112-token pages remain in prefix cache!
        CHECK(pool.destroy_session(sid));
        if (prefix_len >= 2112) {
            const auto aligned = pool.lookup_prefix(full_prompt, 0x1234);
            CHECK(aligned.kind == PrefixMatchKind::AlignedPrefixHit);
            CHECK(aligned.matched_full_pages == 1);
            CHECK(aligned.matched_tokens == 2112);
            CHECK(aligned.recompute_tokens == full_prompt.size() - 2112);
            CHECK(aligned.state_slot == kInvalidStateSlot);

            const SessionId s2 = pool.create_session(0x1234);
            CHECK(pool.attach_prefix(s2, aligned, full_prompt));
            CHECK(pool.page_refcount(aligned.shared_pages[0]) == 1);
            auto v2 = pool.inspect_session(s2);
            CHECK(v2.has_value() && !v2->state_valid); // KV hit only, no GDN state yet
            CHECK(pool.destroy_session(s2));
        } else {
            const auto miss = pool.lookup_prefix(full_prompt, 0x1234);
            CHECK(miss.kind == PrefixMatchKind::Miss);
        }
        assert_pool_invariants(pool);
    }

    // Verify 128K + 512 incremental append recomputation accounting.
    SessionPool big(SessionPoolConfig{.max_pages = 128, .max_state_slots = 4, .config_hash = 42});
    constexpr size_t k128K = 131072; // 128 * 1024; 131072 % 2176 == 512
    auto big_prompt = make_tokens(k128K + 512, 777);
    const SessionId bs = big.create_session(42);
    CHECK(big.prepare_write(bs, k128K).has_value());
    CHECK(big.commit_tokens(bs, std::span<const int32_t>(big_prompt.data(), k128K)));
    const auto bm = big.lookup_prefix(big_prompt, 42, bs);
    CHECK(bm.kind == PrefixMatchKind::ExactResidentTail);
    CHECK(bm.matched_tokens == k128K);
    CHECK(bm.recompute_tokens == 512);
    CHECK(bm.aligned_vllm_recompute_tokens == 512);
    CHECK(bm.resident_tail_saved_tokens == 512);
    assert_pool_invariants(big);
}

void test_cow_fork_isolation_and_refcounting() {
    SessionPool pool(SessionPoolConfig{.max_pages = 32, .max_state_slots = 8, .config_hash = 7});
    const SessionId parent = pool.create_session(7);
    const size_t initial_len = 2112 + 300; // 1 full page + 1 partial tail page
    auto base_tokens = make_tokens(initial_len, 11);

    auto pw = pool.prepare_write(parent, initial_len);
    CHECK(pw.has_value());
    CHECK(pw->page_copies.empty());
    CHECK(!pw->state_copy.has_value());
    CHECK(pool.commit_tokens(parent, base_tokens));

    const auto parent_pages_before = pool.session_pages(parent);
    const auto parent_slot_before = pool.inspect_session(parent)->state_slot;
    CHECK(parent_pages_before.size() == 2);
    CHECK(pool.page_refcount(parent_pages_before[0]) == 1);
    CHECK(pool.page_refcount(parent_pages_before[1]) == 1);
    CHECK(pool.state_refcount(parent_slot_before) == 1);

    // O(1) COW fork: zero copies, refcounts bumped to 2.
    const SessionId child = pool.fork_session(parent);
    CHECK(child != kInvalidSession);
    CHECK(pool.page_refcount(parent_pages_before[0]) == 2);
    CHECK(pool.page_refcount(parent_pages_before[1]) == 2);
    CHECK(pool.state_refcount(parent_slot_before) == 2);
    CHECK(pool.stats().cow_page_copies == 0);
    CHECK(pool.stats().cow_state_copies == 0);

    // Mutate child: must COW-copy state slot + partial tail page ONLY.
    // Full page 0 MUST remain shared with refcount 2!
    auto child_ext = make_tokens(2000, 99); // pushes child across page 1 boundary into page 2
    auto cw = pool.prepare_write(child, initial_len + child_ext.size());
    CHECK(cw.has_value());
    CHECK(cw->state_copy.has_value());
    CHECK(cw->state_copy->src_slot == parent_slot_before);
    CHECK(cw->state_copy->dst_slot != parent_slot_before);
    CHECK(cw->page_copies.size() == 1);
    CHECK(cw->page_copies[0].logical_page_index == 1);
    CHECK(cw->page_copies[0].src_page == parent_pages_before[1]);
    CHECK(cw->page_copies[0].dst_page != parent_pages_before[1]);
    CHECK(cw->page_copies[0].valid_tokens == 300);
    CHECK(cw->newly_allocated_pages.size() == 1);

    CHECK(pool.page_refcount(parent_pages_before[0]) == 2); // still shared!
    CHECK(pool.page_refcount(parent_pages_before[1]) == 1); // decoupled!
    CHECK(pool.state_refcount(parent_slot_before) == 1);    // decoupled!
    CHECK(pool.commit_tokens(child, child_ext));

    // Parent remains completely isolated and intact.
    auto pv = pool.inspect_session(parent);
    CHECK(pv->committed_pos == initial_len);
    CHECK(pool.session_pages(parent) == parent_pages_before);
    CHECK(pool.session_tokens(parent) == base_tokens);

    // Second fork from parent (multi-way).
    const SessionId child2 = pool.fork_session(parent);
    CHECK(child2 != kInvalidSession);
    CHECK(pool.page_refcount(parent_pages_before[0]) == 3);
    CHECK(pool.page_refcount(parent_pages_before[1]) == 2);
    CHECK(pool.state_refcount(parent_slot_before) == 2);

    // Clean teardown restores zero live refs.
    CHECK(pool.destroy_session(child));
    CHECK(pool.destroy_session(child2));
    CHECK(pool.destroy_session(parent));
    CHECK(pool.page_refcount(parent_pages_before[0]) == 0);
    CHECK(pool.page_refcount(parent_pages_before[1]) == 0);
    CHECK(pool.state_refcount(parent_slot_before) == 0);
    assert_pool_invariants(pool);
}

void test_rollback_and_cancel() {
    SessionPool pool(SessionPoolConfig{
        .max_pages = 32, .max_state_slots = 8, .config_hash = 5, .enable_checkpoints = true});
    const SessionId sid = pool.create_session(5);

    auto t1 = make_tokens(2112, 1);
    auto t2 = make_tokens(500, 2);
    auto t3 = make_tokens(2000, 3);

    CHECK(pool.prepare_write(sid, 2112).has_value());
    CHECK(pool.commit_tokens(sid, t1));
    CHECK(pool.save_checkpoint(sid)); // checkpoint at 2112
    const StateSlotId ckpt_slot = pool.inspect_session(sid)->state_slot;
    CHECK(pool.state_refcount(ckpt_slot) == 2); // live + checkpoint

    CHECK(pool.prepare_write(sid, 2112 + 500).has_value());
    CHECK(pool.commit_tokens(sid, t2));
    CHECK(pool.prepare_write(sid, 2112 + 500 + 2000).has_value());
    CHECK(pool.commit_tokens(sid, t3, /*pending=*/123));

    // Rollback beyond committed_pos must fail cleanly.
    std::string err;
    CHECK(!pool.rollback(sid, 99999, &err));

    // Rollback to un-checkpointed interior position 2200 -> state_valid=false, page count=2.
    CHECK(pool.rollback(sid, 2200));
    auto v = pool.inspect_session(sid);
    CHECK(v->committed_pos == 2200);
    CHECK(!v->pending_token.has_value());
    CHECK(v->page_count == 2);
    CHECK(!v->state_valid);

    // Rollback to exact checkpoint 2112 -> restores ckpt_slot and state_valid=true, page count=1!
    CHECK(pool.rollback(sid, 2112));
    v = pool.inspect_session(sid);
    CHECK(v->committed_pos == 2112);
    CHECK(v->page_count == 1);
    CHECK(v->state_slot == ckpt_slot);
    CHECK(v->state_valid);

    // Cancel keeping resident tail -> still reusable via lookup_prefix!
    CHECK(pool.cancel_session(sid, /*keep_resident_tail=*/true));
    CHECK(pool.has_session(sid));
    std::vector<int32_t> probe = t1;
    probe.push_back(42);
    const auto hit = pool.lookup_prefix(probe, 5, sid);
    CHECK(hit.kind == PrefixMatchKind::ExactResidentTail);
    CHECK(hit.matched_tokens == 2112);

    // Rollback to 0 releases state & pages cleanly.
    CHECK(pool.rollback(sid, 0));
    v = pool.inspect_session(sid);
    CHECK(v->committed_pos == 0 && v->page_count == 0 && v->state_slot == kInvalidStateSlot);
    CHECK(pool.cancel_session(sid, /*keep_resident_tail=*/false));
    CHECK(!pool.has_session(sid));
    assert_pool_invariants(pool);
}

void test_lru_eviction() {
    SessionPool pool(SessionPoolConfig{.max_pages = 4, .max_state_slots = 3, .config_hash = 9});
    const SessionId s1 = pool.create_session(9); // LRU
    const SessionId s2 = pool.create_session(9); // pinned
    const SessionId s3 = pool.create_session(9); // active

    auto tok1 = make_tokens(2112, 10);
    auto tok2 = make_tokens(2112, 20);
    auto tok3 = make_tokens(2112, 30);

    CHECK(pool.prepare_write(s1, 2112).has_value());
    CHECK(pool.commit_tokens(s1, tok1));
    CHECK(pool.prepare_write(s2, 2112).has_value());
    CHECK(pool.commit_tokens(s2, tok2));
    CHECK(pool.set_pinned(s2, true));
    CHECK(pool.prepare_write(s3, 2112).has_value());
    CHECK(pool.commit_tokens(s3, tok3));
    CHECK(pool.set_active(s3, true));

    // Only 1 free page & 0 free state slots left. Allocate s4 -> MUST evict s1 (idle LRU)!
    const SessionId s4 = pool.create_session(9);
    auto tok4 = make_tokens(2112, 40);
    CHECK(pool.prepare_write(s4, 2112).has_value());
    CHECK(pool.commit_tokens(s4, tok4));
    CHECK(!pool.has_session(s1)); // evicted!
    CHECK(pool.has_session(s2));  // pinned survived!
    CHECK(pool.has_session(s3));  // active survived!
    CHECK(pool.stats().lru_session_evictions >= 1);

    // Pin s4 too -> now all 3 state slots are pinned/active; s5 allocation MUST fail cleanly.
    CHECK(pool.set_pinned(s4, true));
    const SessionId s5 = pool.create_session(9);
    std::string err;
    CHECK(!pool.prepare_write(s5, 2112, &err).has_value());
    CHECK(!err.empty());
    CHECK(pool.destroy_session(s5));

    // Unpin s2 & s4, destroy s2 -> its full page enters cached_free_pages_; explicit evict reclaims it.
    CHECK(pool.set_pinned(s2, false));
    CHECK(pool.set_pinned(s4, false));
    CHECK(pool.destroy_session(s2));
    CHECK(pool.stats().cached_unreferenced_pages >= 1);
    CHECK(pool.evict_lru_pages(2) >= 1);
    CHECK(pool.stats().lru_page_evictions >= 1);

    // State checkpoint eviction before live session eviction.
    CHECK(pool.has_session(s4));
    CHECK(pool.save_checkpoint(s4));
    const size_t evicted_states = pool.evict_lru_states(2);
    CHECK(evicted_states >= 1);
    CHECK(pool.stats().lru_state_evictions >= 1);
    assert_pool_invariants(pool);
}

// -----------------------------------------------------------------------------
// Scheduler & MTP3 tests
// -----------------------------------------------------------------------------

void test_scheduler_continuous_batching_and_chunked_prefill() {
    SchedulerConfig cfg;
    cfg.max_batched_tokens = 8192;
    cfg.max_batch_size = 32;
    cfg.max_prefill_chunk = 8192;
    cfg.prefill_starvation_steps = 3;
    cfg.decode_starvation_steps = 2;
    cfg.mtp_depth = 0;
    Scheduler sched(cfg);

    // CUDA Graph bucket selector checks for {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}.
    CHECK(sched.select_cuda_graph_bucket(0) == 0);
    CHECK(sched.select_cuda_graph_bucket(1) == 1);
    CHECK(sched.select_cuda_graph_bucket(2) == 2);
    CHECK(sched.select_cuda_graph_bucket(3) == 3);
    CHECK(sched.select_cuda_graph_bucket(4) == 4);
    CHECK(sched.select_cuda_graph_bucket(5) == 6);
    CHECK(sched.select_cuda_graph_bucket(6) == 6);
    CHECK(sched.select_cuda_graph_bucket(7) == 8);
    CHECK(sched.select_cuda_graph_bucket(8) == 8);
    CHECK(sched.select_cuda_graph_bucket(9) == 12);
    CHECK(sched.select_cuda_graph_bucket(12) == 12);
    CHECK(sched.select_cuda_graph_bucket(13) == 16);
    CHECK(sched.select_cuda_graph_bucket(17) == 24);
    CHECK(sched.select_cuda_graph_bucket(24) == 24);
    CHECK(sched.select_cuda_graph_bucket(25) == 32);
    CHECK(sched.select_cuda_graph_bucket(32) == 32);
    CHECK(sched.select_cuda_graph_bucket(33) == 0); // eager fallback

    // Max length enforcement (no silent truncation!).
    CHECK(sched.enqueue(999, 1, make_tokens(1000000, 1), 50000) == ScheduleStatus::ExceedsMaxLength);

    // Enqueue 1 decode request (already precomputed) + 1 large 20,000-token cold prefill.
    CHECK(sched.enqueue(1, 10, make_tokens(100, 1), 5, /*precomputed_prefix_tokens=*/100) ==
          ScheduleStatus::Ok);
    CHECK(sched.enqueue(2, 20, make_tokens(20000, 2), 4, /*precomputed_prefix_tokens=*/0) ==
          ScheduleStatus::Ok);

    // Step 1: 1 decode token + 8191 prefill chunk (total == max_batched_tokens == 8192).
    const auto s1 = sched.schedule_step();
    CHECK(s1.has_decode && s1.has_prefill);
    CHECK(s1.total_scheduled_tokens == 8192);
    CHECK(s1.decode_tokens == 1);
    CHECK(s1.prefill_tokens == 8191);
    CHECK(s1.decode_batch_size == 1);
    CHECK(s1.cuda_graph_bucket == 1);
    for (const auto& item : s1.items) {
        CHECK(sched.on_step_complete(item.request_id, item.num_tokens, item.is_prefill ? 0 : 1));
    }

    // Step 2: 1 decode token + 8191 prefill chunk.
    const auto s2 = sched.schedule_step();
    CHECK(s2.prefill_tokens == 8191);
    for (const auto& item : s2.items) {
        CHECK(sched.on_step_complete(item.request_id, item.num_tokens, item.is_prefill ? 0 : 1));
    }

    // Step 3: remaining 20000 - 16382 = 3618 tokens finish prefill!
    const auto s3 = sched.schedule_step();
    CHECK(s3.prefill_tokens == 3618);
    for (const auto& item : s3.items) {
        if (item.request_id == 2) CHECK(item.is_last_prefill_chunk);
        CHECK(sched.on_step_complete(item.request_id, item.num_tokens, item.is_prefill ? 0 : 1));
    }

    // Step 4: both requests are now decoding -> bucket 2, CUDA-Graph safe, dual-stream overlap!
    ScheduleOutput reusable;
    reusable.items.reserve(32);
    sched.schedule_step(reusable);
    CHECK(reusable.has_decode && !reusable.has_prefill);
    CHECK(reusable.decode_batch_size == 2);
    CHECK(reusable.cuda_graph_bucket == 2);
    CHECK(reusable.overlap.cuda_graph_safe);
    CHECK(reusable.overlap.enable_dual_stream);
    CHECK(reusable.overlap.overlap_moe_shared_expert);
    CHECK(reusable.overlap.overlap_gdn_in_proj_ba);
    CHECK(reusable.overlap.graph_bucket == 2);

    // Dynamic MTP depth recommendation checks (depth 0 when configured 0, scaling when 3).
    CHECK(sched.recommend_mtp_depth(1, 0.9) == 0);
    SchedulerConfig mcfg;
    mcfg.mtp_depth = 3;
    Scheduler msched(mcfg);
    CHECK(msched.recommend_mtp_depth(1, 0.6) == 3);
    CHECK(msched.recommend_mtp_depth(1, 0.15) == 2);
    CHECK(msched.recommend_mtp_depth(4, 0.6) == 3);
    CHECK(msched.recommend_mtp_depth(8, 0.5) == 1);
    CHECK(msched.recommend_mtp_depth(16, 0.5) == 0);
    CHECK(msched.recommend_mtp_depth(32, 0.9) == 1);

    // Cancel request 1 and preempt request 2.
    sched.cancel(1);
    sched.preempt(2);
    CHECK(sched.empty());
    CHECK(sched.stats().total_cancelled == 1);
    CHECK(sched.stats().total_preempted == 1);
}

void test_scheduler_separate_prefill_and_decode() {
    SchedulerConfig cfg;
    cfg.allow_mixed_steps = false;
    cfg.max_batched_tokens = 8;
    cfg.max_prefill_chunk = 8;
    cfg.prefill_starvation_steps = 1;
    Scheduler sched(cfg);
    CHECK(sched.enqueue(1, 1, make_tokens(2, 1), 16, 2) == ScheduleStatus::Ok);
    CHECK(sched.enqueue(2, 2, make_tokens(16, 2), 4) == ScheduleStatus::Ok);

    // Decode has spare capacity, but the prompt must wait for a separate step.
    size_t prompt_steps = 0;
    for (size_t i = 0; i < 5; ++i) {
        const auto step = sched.schedule_step();
        CHECK(step.has_decode != step.has_prefill);
        CHECK(step.has_prefill == (i % 2 == 1));
        if (step.has_prefill) {
            ++prompt_steps;
            CHECK(step.prefill_tokens == cfg.max_batched_tokens);
        }
        if (i == 4) CHECK(step.decode_batch_size == 2);
        for (const auto& item : step.items) {
            CHECK(sched.on_step_complete(item.request_id, item.num_tokens, item.is_prefill ? 0 : 1));
        }
    }
    CHECK(prompt_steps == 2);
}

void test_scheduler_starvation_guard() {
    SchedulerConfig cfg;
    cfg.max_batched_tokens = 4; // tight budget: 1 MTP3 decode consumes all 4 tokens!
    cfg.max_batch_size = 4;
    cfg.prefill_starvation_steps = 2;
    cfg.decode_starvation_steps = 4;
    cfg.mtp_depth = 3;
    Scheduler sched(cfg);

    CHECK(sched.enqueue(1, 1, make_tokens(10, 1), 10, 10) == ScheduleStatus::Ok);
    CHECK(sched.enqueue(2, 2, make_tokens(4, 2), 4, 0) == ScheduleStatus::Ok);

    // Steps 1 & 2: decode takes all 4 tokens -> prefill waits (wait_steps becomes 1, then 2).
    const auto s1 = sched.schedule_step();
    CHECK(s1.has_decode && !s1.has_prefill);
    const auto s2 = sched.schedule_step();
    CHECK(s2.has_decode && !s2.has_prefill);

    // Step 3: wait_steps == 2 >= prefill_starvation_steps -> starvation guard forces prefill!
    const auto s3 = sched.schedule_step();
    CHECK(s3.has_prefill);
    CHECK(s3.prefill_starvation_triggered);
    CHECK(sched.stats().prefill_starvation_events == 1);
}

void test_mtp3_state_machine() {
    // Default depth 0 rejects drafting.
    MtpController disabled;
    CHECK(disabled.depth() == 0);
    std::string err;
    CHECK(!disabled.begin_draft(&err));

    MtpController mtp(3);
    mtp.reset(100);
    CHECK(mtp.phase() == MtpPhase::Idle);

    // 1. Full accept (3/3 + bonus = 4 tokens committed).
    CHECK(mtp.begin_draft());
    CHECK(mtp.push_draft_token(10, 1));
    CHECK(mtp.push_draft_token(20, 2));
    CHECK(mtp.push_draft_token(30, 3));
    CHECK(!mtp.push_draft_token(40, 4, &err)); // exceeds depth 3
    CHECK(mtp.begin_verify());
    const int32_t full_target[3] = {10, 20, 30};
    auto r1 = mtp.resolve_verify(full_target, 40);
    CHECK(r1.has_value());
    CHECK(r1->accepted == 3 && r1->rejected == 0 && !r1->needs_rollback);
    CHECK(r1->new_committed_pos == 104);
    CHECK(r1->committed_tokens == (std::vector<int32_t>{10, 20, 30, 40}));
    CHECK(r1->discarded_state_slots.empty());
    CHECK(r1->phase == MtpPhase::Committed);

    // 2. Partial accept (1/3 + correction = 2 tokens committed, rollback to 105).
    CHECK(mtp.begin_draft());
    CHECK(mtp.push_draft_token(50, 11));
    CHECK(mtp.push_draft_token(60, 12));
    CHECK(mtp.push_draft_token(70, 13));
    CHECK(mtp.begin_verify());
    const int32_t partial_target[3] = {50, 99, 70};
    auto r2 = mtp.resolve_verify(partial_target, 80);
    CHECK(r2.has_value());
    CHECK(r2->accepted == 1 && r2->rejected == 2 && r2->needs_rollback);
    CHECK(r2->rollback_to_pos == 105);
    CHECK(r2->new_committed_pos == 106);
    CHECK(r2->committed_tokens == (std::vector<int32_t>{50, 99}));
    CHECK(r2->accepted_state_slots == (std::vector<StateSlotId>{11}));
    CHECK(r2->discarded_state_slots == (std::vector<StateSlotId>{12, 13}));
    CHECK(r2->phase == MtpPhase::RolledBack);

    // 3. Zero accept (0/3 + correction = 1 token committed, rollback to 106).
    CHECK(mtp.begin_draft());
    CHECK(mtp.push_draft_token(1, 21));
    CHECK(mtp.push_draft_token(2, 22));
    CHECK(mtp.push_draft_token(3, 23));
    CHECK(mtp.begin_verify());
    const int32_t zero_target[3] = {9, 2, 3};
    auto r3 = mtp.resolve_verify(zero_target, 4);
    CHECK(r3.has_value());
    CHECK(r3->accepted == 0 && r3->rejected == 3 && r3->needs_rollback);
    CHECK(r3->rollback_to_pos == 106);
    CHECK(r3->new_committed_pos == 107);
    CHECK(r3->committed_tokens == (std::vector<int32_t>{9}));
    CHECK(r3->discarded_state_slots == (std::vector<StateSlotId>{21, 22, 23}));

    // 4. Stochastic verify count (2/3 accepted).
    CHECK(mtp.begin_draft());
    CHECK(mtp.push_draft_token(7, 31));
    CHECK(mtp.push_draft_token(8, 32));
    CHECK(mtp.push_draft_token(9, 33));
    CHECK(mtp.begin_verify());
    auto r4 = mtp.resolve_verify_count(2, 88);
    CHECK(r4.has_value());
    CHECK(r4->accepted == 2 && r4->rejected == 1 && r4->new_committed_pos == 110);
    CHECK(r4->discarded_state_slots == (std::vector<StateSlotId>{33}));

    // 5. Abort & rollback leaves committed_pos unchanged.
    CHECK(mtp.begin_draft());
    CHECK(mtp.push_draft_token(100, 41));
    auto disc = mtp.abort_and_rollback();
    CHECK(disc == (std::vector<StateSlotId>{41}));
    CHECK(mtp.committed_pos() == 110);
    CHECK(mtp.phase() == MtpPhase::RolledBack);

    // Check aggregate stats.
    const auto& st = mtp.stats();
    CHECK(st.verify_steps == 4);
    CHECK(st.drafted_tokens == 12);
    CHECK(st.accepted_tokens == 6);
    CHECK(st.rejected_tokens == 6);
    CHECK(st.bonus_tokens == 4);
    CHECK(st.committed_tokens == 10);
    CHECK(st.accept_histogram[0] == 1);
    CHECK(st.accept_histogram[1] == 1);
    CHECK(st.accept_histogram[2] == 1);
    CHECK(st.accept_histogram[3] == 1);
    CHECK(std::fabs(st.acceptance_rate() - 0.5) < 1e-9);
    CHECK(std::fabs(st.mean_committed_per_step() - 2.5) < 1e-9);
}

// -----------------------------------------------------------------------------
// HttpServer & SSE tests (socketpair + ephemeral loopback port 0 ONLY)
// -----------------------------------------------------------------------------

std::string read_all_fd(int fd) {
    std::string out;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        out.append(buf, static_cast<size_t>(n));
    }
    return out;
}

std::string roundtrip_socketpair(HttpServer& server, const std::string& raw_req) {
    int fds[2]{-1, -1};
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    q4::test::ScopedFd client_fd(fds[0]);
    q4::test::ScopedFd server_fd(fds[1]);
    std::thread srv([&]() {
        server.serve_connection(server_fd.get());
        server_fd.reset();
    });
    try {
        const ssize_t sent = ::send(client_fd.get(), raw_req.data(), raw_req.size(), MSG_NOSIGNAL);
        CHECK(sent == static_cast<ssize_t>(raw_req.size()));
        ::shutdown(client_fd.get(), SHUT_WR);
        std::string resp = read_all_fd(client_fd.get());
        client_fd.reset();
        srv.join();
        return resp;
    } catch (...) {
        client_fd.reset();
        if (srv.joinable()) srv.join();
        throw;
    }
}

void test_http_disconnect_before_first_token() {
    using namespace std::chrono_literals;
    auto exercise = [](bool chat, bool stream, bool disconnect) {
        HttpServerConfig cfg{};
        cfg.port = 0;
        cfg.read_timeout_ms = cfg.write_timeout_ms = 1000;
        HttpServer server(cfg);
        int fds[2]{-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);

        bool entered = false;
        auto handler = [&](const auto& req, const HttpServer::StreamCallback& on_delta) {
            entered = true;
            CHECK(static_cast<bool>(on_delta) == stream);
            CHECK(req.is_cancelled && !req.is_cancelled());
            GenerationResult result{};
            if (disconnect) {
                // Close only after HTTP dispatch, before any token or SSE write.
                CHECK(::close(fds[0]) == 0);
                const auto deadline = std::chrono::steady_clock::now() + 1s;
                while (!req.is_cancelled()) {
                    CHECK(std::chrono::steady_clock::now() < deadline);
                    std::this_thread::sleep_for(1ms);
                }
                return result;
            }
            // A client that finished sending can still read. Exercise the
            // disconnect probe after the 25 ms SSE polling interval.
            if (stream) std::this_thread::sleep_for(30ms);
            CHECK(!req.is_cancelled());
            result.text = "still-connected";
            result.completion_tokens = 1;
            result.finish_reason = "stop";
            if (on_delta) CHECK(on_delta(result.text));
            return result;
        };
        server.set_completion_handler(handler);
        server.set_chat_completion_handler(handler);

        const std::string path = chat ? "/v1/chat/completions" : "/v1/completions";
        std::string body = chat ? R"({"messages":[{"role":"user","content":"hi"}])"
                                : R"({"prompt":"hi")";
        body += stream ? R"(,"stream":true})" : R"(,"stream":false})";
        const std::string raw =
            "POST " + path + " HTTP/1.1\r\nHost: local\r\nConnection: close\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        CHECK(::send(fds[0], raw.data(), raw.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(raw.size()));
        CHECK(::shutdown(fds[0], SHUT_WR) == 0);
        server.serve_connection(fds[1]);
        CHECK(::close(fds[1]) == 0);
        CHECK(entered);
        if (!disconnect) {
            const std::string response = read_all_fd(fds[0]);
            CHECK(::close(fds[0]) == 0);
            CHECK(response.find("HTTP/1.1 200 OK") != std::string::npos);
            CHECK(response.find("still-connected") != std::string::npos);
            if (stream) CHECK(response.find("data: [DONE]") != std::string::npos);
        }
    };
    for (bool chat : {false, true}) {
        for (bool stream : {false, true}) {
            exercise(chat, stream, /*disconnect=*/true);
            exercise(chat, stream, /*disconnect=*/false);
        }
    }
}

void test_http_parsing_and_sse_framing() {
    HttpRequest req;
    std::string err;
    const std::string raw =
        "POST /v1/completions?debug=1 HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: 27\r\n\r\n"
        "{\"prompt\":\"hi\",\"stream\":!0}";
    CHECK(parse_http_request(raw, req, err));
    CHECK(req.method == "POST");
    CHECK(req.path == "/v1/completions");
    CHECK(req.query == "debug=1");
    CHECK(req.header("CONTENT-TYPE") == "application/json");
    CHECK(req.body.size() == 27);

    // Incomplete Content-Length rejected.
    CHECK(!parse_http_request("POST /x HTTP/1.1\r\nContent-Length: 50\r\n\r\nshort", req, err));

    // SSE multi-line & event framing.
    CHECK(format_sse_event("{\"a\":1}") == "data: {\"a\":1}\n\n");
    CHECK(format_sse_event("line1\nline2", "delta") ==
          "event: delta\ndata: line1\ndata: line2\n\n");
    CHECK(json_escape("a\"b\\c\n\t") == "a\\\"b\\\\c\\n\\t");
}

void test_http_endpoints_and_socketpair_streaming() {
    HttpServerConfig cfg;
    cfg.port = 0;
    cfg.model_id = "Qwen4-35B-A3B-FP8";
    cfg.model_root = "/models/test-qwen4";
    HttpServer server(cfg);

    server.set_completion_handler(
        [](const CompletionRequest& req, const HttpServer::StreamCallback& on_delta) {
            CHECK(req.prompt == "Hello \"Q4\"");
            CHECK(std::fabs(req.sampling.temperature - 0.7) < 1e-9);
            CHECK(req.sampling.top_k == 20);
            GenerationResult res;
            res.id = "cmpl-test";
            res.created = 1700000000;
            res.text = "world!";
            res.prompt_tokens = 3;
            res.completion_tokens = 2;
            res.finish_reason = "stop";
            if (on_delta) {
                on_delta("wor");
                on_delta("ld!");
            }
            return res;
        });

    server.set_chat_completion_handler(
        [](const ChatCompletionRequest& req, const HttpServer::StreamCallback& on_delta) {
            CHECK(req.messages.size() == 2);
            CHECK(req.messages[0].role == "system");
            CHECK(req.messages[1].content == "ping");
            GenerationResult res;
            res.id = "chat-test";
            res.created = 1700000001;
            res.text = "pong";
            res.prompt_tokens = 5;
            res.completion_tokens = 1;
            res.finish_reason = "stop";
            if (on_delta) {
                on_delta("po");
                on_delta("ng");
            }
            return res;
        });

    // /health, HEAD /health, /ping
    HttpRequest hreq;
    hreq.method = "GET";
    hreq.path = "/health";
    const auto hresp = server.handle_request(hreq);
    CHECK(hresp.status_code == 200);
    CHECK(hresp.body.find("\"status\":\"ok\"") != std::string::npos);

    const std::string head_resp = roundtrip_socketpair(
        server, "HEAD /health HTTP/1.1\r\nHost: local\r\n\r\n");
    CHECK(head_resp.find("HTTP/1.1 200 OK") != std::string::npos);
    CHECK(head_resp.find("Access-Control-Allow-Origin: *") != std::string::npos);
    const std::string expected_cl = "Content-Length: " + std::to_string(hresp.body.size());
    CHECK(head_resp.find(expected_cl) != std::string::npos);
    const size_t head_sep = head_resp.find("\r\n\r\n");
    CHECK(head_sep != std::string::npos);
    CHECK(head_resp.substr(head_sep + 4).empty());

    hreq.path = "/ping";
    const auto presp = server.handle_request(hreq);
    CHECK(presp.status_code == 200);
    CHECK(presp.body.find("\"status\":\"ok\"") != std::string::npos);

    // /version
    hreq.path = "/version";
    const auto vresp = server.handle_request(hreq);
    CHECK(vresp.status_code == 200);
    CHECK(vresp.body == "{\"version\":\"q4engine-sm120\"}");

    // /v1/models and /v1/models/<id>
    hreq.path = "/v1/models";
    const auto mresp = server.handle_request(hreq);
    CHECK(mresp.status_code == 200);
    CHECK(mresp.body.find("Qwen4-35B-A3B-FP8") != std::string::npos);
    CHECK(mresp.body.find("\"object\":\"model\"") != std::string::npos);
    CHECK(mresp.body.find("\"created\":") != std::string::npos);
    CHECK(mresp.body.find("\"owned_by\":\"q4engine\"") != std::string::npos);
    CHECK(mresp.body.find("\"root\":\"Qwen4-35B-A3B-FP8\"") != std::string::npos);
    CHECK(mresp.body.find(cfg.model_root) == std::string::npos);
    CHECK(mresp.body.find("\"parent\":null") != std::string::npos);
    CHECK(mresp.body.find("1048576") != std::string::npos);

    hreq.path = "/v1/models/Qwen4-35B-A3B-FP8";
    const auto m1resp = server.handle_request(hreq);
    CHECK(m1resp.status_code == 200);
    CHECK(m1resp.body.find(R"("root":"Qwen4-35B-A3B-FP8")") != std::string::npos);
    CHECK(m1resp.body.find(cfg.model_root) == std::string::npos);
    CHECK(m1resp.body.find("\"id\":\"Qwen4-35B-A3B-FP8\"") != std::string::npos);
    CHECK(m1resp.body.find("\"object\":\"model\"") != std::string::npos);

    hreq.path = "/v1/models/does-not-exist";
    const auto m404 = server.handle_request(hreq);
    CHECK(m404.status_code == 404);
    CHECK(m404.body.find("\"error\":") != std::string::npos);

    // OPTIONS CORS preflight (path and literal '*')
    const std::string opt_resp = roundtrip_socketpair(
        server, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: local\r\n\r\n");
    CHECK(opt_resp.find("HTTP/1.1 204 No Content") != std::string::npos);
    CHECK(opt_resp.find("Access-Control-Allow-Origin: *") != std::string::npos);
    CHECK(opt_resp.find("Access-Control-Allow-Methods: GET, POST, HEAD, OPTIONS") != std::string::npos);
    CHECK(opt_resp.find("Access-Control-Allow-Headers: Content-Type, Authorization") != std::string::npos);

    const std::string opt_star_resp = roundtrip_socketpair(
        server, "OPTIONS * HTTP/1.1\r\nHost: local\r\n\r\n");
    CHECK(opt_star_resp.find("HTTP/1.1 204 No Content") != std::string::npos);
    CHECK(opt_star_resp.find("Access-Control-Allow-Origin: *") != std::string::npos);

    // Non-OPTIONS '*' must still be rejected by parse_http_request.
    HttpRequest bad_star;
    std::string bad_star_err;
    CHECK(!parse_http_request("GET * HTTP/1.1\r\nHost: local\r\n\r\n", bad_star, bad_star_err));

    // Sync /v1/completions via socketpair
    const std::string comp_body =
        "{\"prompt\":\"Hello \\\"Q4\\\"\",\"max_tokens\":16,\"temperature\":0.7,\"top_k\":20,\"stream\":false}";
    const std::string comp_raw =
        "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: " +
        std::to_string(comp_body.size()) + "\r\n\r\n" + comp_body;
    const std::string comp_resp = roundtrip_socketpair(server, comp_raw);
    CHECK(comp_resp.find("HTTP/1.1 200 OK") != std::string::npos);
    CHECK(comp_resp.find("\"text\":\"world!\"") != std::string::npos);

    // Streaming SSE /v1/completions via socketpair
    const std::string sbody =
        "{\"prompt\":\"Hello \\\"Q4\\\"\",\"max_tokens\":16,\"temperature\":0.7,\"top_k\":20,\"stream\":true}";
    const std::string sraw =
        "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: " +
        std::to_string(sbody.size()) + "\r\n\r\n" + sbody;
    const std::string sresp = roundtrip_socketpair(server, sraw);
    CHECK(sresp.find("Content-Type: text/event-stream") != std::string::npos);
    CHECK(sresp.find("Transfer-Encoding: chunked") != std::string::npos);
    CHECK(sresp.find("\"text\":\"wor\"") != std::string::npos);
    CHECK(sresp.find("\"text\":\"ld!\"") != std::string::npos);
    CHECK(sresp.find("data: [DONE]\n\n") != std::string::npos);

    // Streaming SSE /v1/chat/completions via socketpair
    const std::string cbody =
        "{\"messages\":[{\"role\":\"system\",\"content\":\"hi\"},{\"role\":\"user\",\"content\":\"ping\"}],\"stream\":true}";
    const std::string craw =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: " +
        std::to_string(cbody.size()) + "\r\n\r\n" + cbody;
    const std::string cresp = roundtrip_socketpair(server, craw);
    CHECK(cresp.find("chat.completion.chunk") != std::string::npos);
    CHECK(cresp.find("\"content\":\"po\"") != std::string::npos);
    CHECK(cresp.find("\"content\":\"ng\"") != std::string::npos);
    CHECK(cresp.find("data: [DONE]\n\n") != std::string::npos);

    // /metrics
    server.record_prefix_hits(131072, 1);
    server.record_mtp_stats(6, 2);
    hreq.method = "GET";
    hreq.path = "/metrics";
    const auto met = server.handle_request(hreq);
    CHECK(met.status_code == 200);
    CHECK(met.body.find("q4engine_prefix_hit_tokens_total 131072") != std::string::npos);
    CHECK(met.body.find("q4engine_resident_tail_hits_total 1") != std::string::npos);
    CHECK(met.body.find("q4engine_mtp_accepted_tokens_total 6") != std::string::npos);

    // Error status checks
    hreq.path = "/unknown";
    CHECK(server.handle_request(hreq).status_code == 404);
    hreq.method = "POST";
    hreq.path = "/health";
    CHECK(server.handle_request(hreq).status_code == 405);
    hreq.path = "/v1/completions";
    hreq.body = "{bad json";
    CHECK(server.handle_request(hreq).status_code == 400);
}

void test_openai_vllm_parity_and_reasoning() {
    HttpServerConfig cfg;
    cfg.port = 0;
    cfg.model_id = "Qwen4-35B-A3B-FP8";
    HttpServer server(cfg);

    bool saw_default_16384 = false;
    bool saw_max_completion_tokens = false;
    bool saw_enable_thinking_false = false;
    bool saw_enable_thinking_default = false;
    bool saw_include_usage_false = false;

    server.set_completion_handler(
        [&](const CompletionRequest& req, const HttpServer::StreamCallback& on_delta) {
            if (req.prompt == "default_len") {
                CHECK(req.max_tokens == 16384);
                saw_default_16384 = true;
            } else if (req.prompt == "mct") {
                CHECK(req.max_tokens == 77);
                saw_max_completion_tokens = true;
            }
            if (!req.include_usage) {
                saw_include_usage_false = true;
            }
            GenerationResult res;
            res.id = "cmpl-parity";
            res.created = 1700000010;
            res.text = "ok";
            res.prompt_tokens = 4;
            res.completion_tokens = 1;
            res.finish_reason = "stop";
            if (on_delta) on_delta("ok");
            return res;
        });

    server.set_chat_reasoning_stream_handler(
        [&](const ChatCompletionRequest& req,
            const HttpServer::ReasoningStreamCallback& on_delta) {
            CHECK(req.messages.size() == 3);
            CHECK(req.messages[0].role == "system");
            CHECK(req.messages[0].content.empty()); // null content
            CHECK(req.messages[1].role == "user");
            CHECK(req.messages[1].content == "hel" "lo!"); // concatenated parts
            CHECK(req.messages[2].role == "user");
            CHECK(req.messages[2].content == "go");

            GenerationResult res;
            res.id = "chat-parity";
            res.created = 1700000011;
            res.prompt_tokens = 10;
            res.completion_tokens = 5;
            res.finish_reason = "stop";

            if (!req.enable_thinking) {
                saw_enable_thinking_false = true;
                CHECK(req.max_tokens == 33);
                res.text = "direct";
                if (on_delta) on_delta("direct", "");
            } else {
                saw_enable_thinking_default = true;
                CHECK(req.max_tokens == 16384);
                res.reasoning_text = "step1 step2";
                res.text = "final answer";
                if (on_delta) {
                    on_delta("", "step1 ");
                    on_delta("", "step2");
                    on_delta("final ", "");
                    on_delta("answer", "");
                }
            }
            return res;
        });

    // max_tokens omitted -> default 16384
    HttpRequest r1;
    r1.method = "POST";
    r1.path = "/v1/completions";
    r1.body = R"({"prompt":"default_len"})";
    CHECK(server.handle_request(r1).status_code == 200);
    CHECK(saw_default_16384);

    // max_tokens null + max_completion_tokens set
    r1.body = R"({"prompt":"mct","max_tokens":null,"max_completion_tokens":77})";
    CHECK(server.handle_request(r1).status_code == 200);
    CHECK(saw_max_completion_tokens);

    // SSE completions with stream_options.include_usage=false suppresses usage chunk
    const std::string c_nousage_body =
        R"({"prompt":"mct","max_completion_tokens":77,"stream":true,"stream_options":{"include_usage":false}})";
    const std::string c_nousage_raw =
        "POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: " +
        std::to_string(c_nousage_body.size()) + "\r\n\r\n" + c_nousage_body;
    const std::string c_nousage_resp = roundtrip_socketpair(server, c_nousage_raw);
    CHECK(saw_include_usage_false);
    CHECK(c_nousage_resp.find("\"choices\":[]") == std::string::npos);
    CHECK(c_nousage_resp.find("data: [DONE]\n\n") != std::string::npos);

    // Sync chat with null content, array content parts, default enable_thinking=true & reasoning_content
    HttpRequest r2;
    r2.method = "POST";
    r2.path = "/v1/chat/completions";
    r2.body = R"({"messages":[{"role":"system","content":null},{"role":"user","content":[{"type":"text","text":"hel"},{"type":"text","text":"lo!"}]},{"role":"user","content":"go"}]})";
    const auto sync_chat = server.handle_request(r2);
    CHECK(sync_chat.status_code == 200);
    CHECK(saw_enable_thinking_default);
    CHECK(sync_chat.body.find("\"reasoning_content\":\"step1 step2\"") != std::string::npos);
    CHECK(sync_chat.body.find("\"content\":\"final answer\"") != std::string::npos);

    // Sync chat with enable_thinking=false & max_completion_tokens=33 -> reasoning_content:null
    r2.body = R"({"messages":[{"role":"system","content":null},{"role":"user","content":[{"type":"text","text":"hel"},{"type":"text","text":"lo!"}]},{"role":"user","content":"go"}],"max_completion_tokens":33,"chat_template_kwargs":{"enable_thinking":false}})";
    const auto sync_nothink = server.handle_request(r2);
    CHECK(sync_nothink.status_code == 200);
    CHECK(saw_enable_thinking_false);
    CHECK(sync_nothink.body.find("\"reasoning_content\":null") != std::string::npos);
    CHECK(sync_nothink.body.find("\"content\":\"direct\"") != std::string::npos);

    // SSE chat with reasoning_content chunks + final usage chunk before [DONE]
    const std::string s_chat_body =
        R"({"messages":[{"role":"system","content":null},{"role":"user","content":[{"type":"text","text":"hel"},{"type":"text","text":"lo!"}]},{"role":"user","content":"go"}],"stream":true,"stream_options":{"include_usage":true}})";
    const std::string s_chat_raw =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: " +
        std::to_string(s_chat_body.size()) + "\r\n\r\n" + s_chat_body;
    const std::string s_chat_resp = roundtrip_socketpair(server, s_chat_raw);
    CHECK(s_chat_resp.find("Access-Control-Allow-Origin: *") != std::string::npos);
    CHECK(s_chat_resp.find("\"reasoning_content\":\"step1 \"") != std::string::npos);
    CHECK(s_chat_resp.find("\"reasoning_content\":\"step2\"") != std::string::npos);
    CHECK(s_chat_resp.find("\"content\":\"final \"") != std::string::npos);
    CHECK(s_chat_resp.find("\"content\":\"answer\"") != std::string::npos);
    const size_t usage_pos = s_chat_resp.find("\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}");
    const size_t done_pos = s_chat_resp.find("data: [DONE]\n\n");
    CHECK(usage_pos != std::string::npos);
    CHECK(done_pos != std::string::npos);
    CHECK(usage_pos < done_pos);
}

void test_qwen4_tool_calling() {
    // 1. extract_json_object_param_pairs preserves key insertion order and formats correctly.
    {
        std::vector<std::pair<std::string, std::string>> pairs;
        CHECK(extract_json_object_param_pairs(
            R"({"z_str":"hello","a_int":42,"b_float":3.5,"c_bool":true,"d_arr":[1,"x"],"e_obj":{"k":"v"},"f_null":null,"utf8":"你好"})",
            pairs));
        CHECK(pairs.size() == 8);
        CHECK(pairs[0].first == "z_str" && pairs[0].second == "hello");
        CHECK(pairs[1].first == "a_int" && pairs[1].second == "42");
        CHECK(pairs[2].first == "b_float" && pairs[2].second == "3.5");
        CHECK(pairs[3].first == "c_bool" && pairs[3].second == "true");
        CHECK(pairs[4].first == "d_arr" && pairs[4].second == R"([1,"x"])");
        CHECK(pairs[5].first == "e_obj" && pairs[5].second == R"({"k":"v"})");
        CHECK(pairs[6].first == "f_null" && pairs[6].second == "null");
        CHECK(pairs[7].first == "utf8" && pairs[7].second == "你好");

        CHECK(extract_json_object_param_pairs("", pairs) && pairs.empty());
        CHECK(extract_json_object_param_pairs("{}", pairs) && pairs.empty());
        CHECK(!extract_json_object_param_pairs("[1,2,3]", pairs));
        CHECK(!extract_json_object_param_pairs("{bad", pairs));
    }

    // 2. parse_qwen4_tool_call_body: schema coercion, multi-line strings, zero-param, CRLF, malformed.
    {
        ToolDefinition td;
        td.name = "run_job";
        td.param_types = {
            {"zip", "string"},
            {"flag_str", "string"},
            {"count", "integer"},
            {"ratio", "number"},
            {"enabled", "boolean"},
            {"tags", "array"},
            {"meta", "object"},
            {"empty", "null"},
            {"script", "string"},
        };
        std::vector<ToolDefinition> tools = {td};

        ToolCall tc;
        const std::string body =
            "\r\n<function= run_job >\r\n"
            "<parameter=zip>\r\n00123\r\n</parameter>\r\n"
            "<parameter=flag_str>\r\ntrue\r\n</parameter>\r\n"
            "<parameter=count>\r\n7.0\r\n</parameter>\r\n"
            "<parameter=ratio>\r\n2.5\r\n</parameter>\r\n"
            "<parameter=enabled>\r\ntrue\r\n</parameter>\r\n"
            "<parameter=tags>\r\n[\"a\", 2]\r\n</parameter>\r\n"
            "<parameter=meta>\r\n{\"nested\": true}\r\n</parameter>\r\n"
            "<parameter=empty>\r\nnull\r\n</parameter>\r\n"
            "<parameter=script>\r\nline1\r\nline2\r\n</function>\r\n</parameter>\r\n"
            "</function>\r\n";
        CHECK(parse_qwen4_tool_call_body(body, tools, tc));
        CHECK(tc.type == "function");
        CHECK(tc.name == "run_job");
        CHECK(tc.arguments ==
              R"({"zip":"00123","flag_str":"true","count":7,"ratio":2.5,"enabled":true,"tags":["a",2],"meta":{"nested":true},"empty":null,"script":"line1\nline2\n</function>"})");

        // Wrong-type fallback to string for integer/boolean/object/array/null.
        ToolCall fb;
        const std::string fb_body =
            "\n<function=run_job>\n"
            "<parameter=count>\ntrue\n</parameter>\n"
            "<parameter=enabled>\nyes\n</parameter>\n"
            "<parameter=tags>\n{\"not\":\"array\"}\n</parameter>\n"
            "<parameter=meta>\n[1,2]\n</parameter>\n"
            "<parameter=empty>\n123\n</parameter>\n"
            "</function>\n";
        CHECK(parse_qwen4_tool_call_body(fb_body, tools, fb));
        CHECK(fb.arguments ==
              R"({"count":"true","enabled":"yes","tags":"{\"not\":\"array\"}","meta":"[1,2]","empty":"123"})");

        // Zero-parameter function.
        ToolCall zero;
        CHECK(parse_qwen4_tool_call_body("\n<function=get_time>\n</function>\n", tools, zero));
        CHECK(zero.name == "get_time");
        CHECK(zero.arguments == "{}");

        // Malformed blocks rejected.
        ToolCall bad;
        CHECK(!parse_qwen4_tool_call_body("\n<function=>\n</function>\n", tools, bad));
        CHECK(!parse_qwen4_tool_call_body("\n<function=foo>\n<parameter=a>\n1\n", tools, bad));
        CHECK(!parse_qwen4_tool_call_body("not a function block", tools, bad));
        CHECK(!parse_qwen4_tool_call_body("\n<function=foo>\n<parameter=a>\n1\n</parameter>\n", tools, bad));
        CHECK(!parse_qwen4_tool_call_body("\n<function=foo>\n</function>\nextra", tools, bad));
    }

    // 3. Full HTTP parse_chat_json + sync/SSE tool_calls responses + deterministic key order.
    HttpServerConfig cfg;
    cfg.port = 0;
    cfg.model_id = "Qwen4-35B-A3B-FP8";
    HttpServer server(cfg);

    int case_idx = 0;
    server.set_chat_full_stream_handler(
        [&](const ChatCompletionRequest& req,
            const HttpServer::ChatFullStreamCallback& on_event) -> GenerationResult {
            ++case_idx;
            // Verify tools normalization & _schema_type inference on every request.
            CHECK(req.tools.size() == 3);
            CHECK(req.tools[0].name == "weather");
            // Preserves insertion order z_city before a_unit!
            const size_t z_pos = req.tools[0].raw_json.find("\"z_city\"");
            const size_t a_pos = req.tools[0].raw_json.find("\"a_unit\"");
            CHECK(z_pos != std::string::npos && a_pos != std::string::npos && z_pos < a_pos);
            CHECK(req.tools[0].param_types.at("z_city") == "string");
            CHECK(req.tools[0].param_types.at("a_unit") == "string"); // enum of strings
            CHECK(req.tools[0].param_types.at("days") == "integer"); // type list ["integer","null"]
            CHECK(req.tools[0].param_types.at("cfg") == "object");   // anyOf
            CHECK(req.tools[0].param_types.at("tags") == "array");   // items
            CHECK(req.tools[0].param_types.at("flag") == "boolean"); // enum of bools
            CHECK(req.tools[0].param_types.at("level") == "integer");// enum of ints
            CHECK(req.tools[0].param_types.at("score") == "number"); // enum of mixed int/float
            CHECK(req.tools[0].param_types.at("opt") == "object");   // properties

            // Tool #2 had {"function": {...}} without "type" -> normalized.
            CHECK(req.tools[1].name == "wrapped");
            CHECK(req.tools[1].raw_json.find(R"({"type":"function","function":{)") == 0);
            // Tool #3 was bare schema -> normalized.
            CHECK(req.tools[2].name == "bare");
            CHECK(req.tools[2].raw_json.find(R"({"type":"function","function":{)") == 0);

            // Verify prior assistant tool_calls (string and object args) & tool role.
            CHECK(req.messages.size() == 4);
            CHECK(req.messages[1].role == "assistant");
            CHECK(req.messages[1].reasoning_content == "thinking step");
            CHECK(req.messages[1].tool_calls.size() == 2);
            CHECK(req.messages[1].tool_calls[0].id == "call_a");
            CHECK(req.messages[1].tool_calls[0].name == "weather");
            CHECK(req.messages[1].tool_calls[0].arguments == R"({"z_city":"Paris","a_unit":"c"})");
            CHECK(req.messages[1].tool_calls[1].id == "call_b");
            CHECK(req.messages[1].tool_calls[1].name == "bare");
            CHECK(req.messages[1].tool_calls[1].arguments == R"({"second":2,"first":1})");
            CHECK(req.messages[2].role == "tool");
            CHECK(req.messages[2].tool_call_id == "call_a");
            CHECK(req.messages[2].name == "weather");
            CHECK(req.messages[3].role == "tool");
            CHECK(req.messages[3].tool_call_id == "call_b"); // fallback from "id"

            if (case_idx == 1) {
                CHECK(req.tool_choice == "auto");
                CHECK(req.reasoning_effort == "low");
            } else if (case_idx == 2) {
                CHECK(req.tool_choice == "function");
                CHECK(req.tool_choice_function == "weather");
                CHECK(req.reasoning_effort == "xhigh");
            } else if (case_idx == 3) {
                CHECK(req.tool_choice == "none");
            } else if (case_idx == 4) {
                CHECK(req.tool_choice == "required");
            }

            GenerationResult res;
            res.id = "chatcmpl-tool";
            res.created = 1700000100;
            res.prompt_tokens = 25;
            res.completion_tokens = 12;
            if (case_idx == 3) {
                res.text = "no tools used";
                res.finish_reason = "stop";
                return res;
            }
            res.reasoning_text = "plan call";
            res.finish_reason = "stop"; // HttpServer must upgrade to "tool_calls"
            ToolCall call0;
            call0.id = "call_1_0";
            call0.type = "function";
            call0.name = "weather";
            call0.arguments = R"({"z_city":"Tokyo","a_unit":"c"})";
            res.tool_calls.push_back(call0);
            if (on_event) {
                CHECK(on_event(ChatStreamEvent{.reasoning_delta = "plan call"}));
                CHECK(on_event(ChatStreamEvent{.tool_call = &res.tool_calls[0], .tool_call_index = 0}));
            }
            return res;
        });

    const std::string common_tools =
        R"("tools":[)"
        R"({"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"z_city":{"type":"string"},"a_unit":{"enum":["c","f",null]},"days":{"type":["integer","null"]},"cfg":{"anyOf":[{"type":"null"},{"type":"object"}]},"tags":{"items":{"type":"string"}},"flag":{"enum":[true,false]},"level":{"enum":[1,2,3]},"score":{"enum":[1,2.5]},"opt":{"properties":{"x":{"type":"number"}}}}}}},)"
        R"({"function":{"name":"wrapped","parameters":{"type":"object","properties":{}}}},)"
        R"({"name":"bare","parameters":{"type":"object","properties":{"first":{"type":"integer"},"second":{"type":"integer"}}}})"
        R"(])";
    const std::string common_msgs =
        R"("messages":[)"
        R"({"role":"user","content":"weather?"},)"
        R"({"role":"assistant","reasoning":"thinking step","content":null,"tool_calls":[)"
        R"({"id":"call_a","type":"function","function":{"name":"weather","arguments":"{\"z_city\":\"Paris\",\"a_unit\":\"c\"}"}},)"
        R"({"id":"call_b","type":"function","function":{"name":"bare","arguments":{"second":2,"first":1}}})"
        R"(]},)"
        R"({"role":"tool","tool_call_id":"call_a","name":"weather","content":"20C"},)"
        R"({"role":"tool","id":"call_b","content":"ok"})"
        R"(])";

    // Sync tool_calls response (auto + chat_template_kwargs.reasoning_effort="low")
    HttpRequest r;
    r.method = "POST";
    r.path = "/v1/chat/completions";
    r.body = "{" + common_msgs + "," + common_tools +
             R"(,"tool_choice":"auto","chat_template_kwargs":{"reasoning_effort":"low"}})";
    const auto sync_tc = server.handle_request(r);
    CHECK(sync_tc.status_code == 200);
    CHECK(sync_tc.body.find(R"("content":null)") != std::string::npos);
    CHECK(sync_tc.body.find(R"("reasoning_content":"plan call")") != std::string::npos);
    CHECK(sync_tc.body.find(R"("tool_calls":[{"id":"call_1_0","type":"function","function":{"name":"weather","arguments":"{\"z_city\":\"Tokyo\",\"a_unit\":\"c\"}"}}])") != std::string::npos);
    CHECK(sync_tc.body.find(R"("finish_reason":"tool_calls")") != std::string::npos);

    // SSE tool_calls response (named function + top-level reasoning_effort="xhigh")
    const std::string sse_body =
        "{" + common_msgs + "," + common_tools +
        R"(,"tool_choice":{"type":"function","function":{"name":"weather"}},"reasoning_effort":"xhigh","stream":true,"stream_options":{"include_usage":true}})";
    const std::string sse_raw =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Length: " +
        std::to_string(sse_body.size()) + "\r\n\r\n" + sse_body;
    const std::string sse_resp = roundtrip_socketpair(server, sse_raw);
    CHECK(sse_resp.find(R"("reasoning_content":"plan call")") != std::string::npos);
    CHECK(sse_resp.find(R"("delta":{"tool_calls":[{"index":0,"id":"call_1_0","type":"function","function":{"name":"weather","arguments":"{\"z_city\":\"Tokyo\",\"a_unit\":\"c\"}"}}]},"finish_reason":null)") != std::string::npos);
    CHECK(sse_resp.find(R"("finish_reason":"tool_calls")") != std::string::npos);
    const size_t usage_pos = sse_resp.find(R"("choices":[],"usage":{"prompt_tokens":25,"completion_tokens":12,"total_tokens":37})");
    const size_t done_pos = sse_resp.find("data: [DONE]\n\n");
    CHECK(usage_pos != std::string::npos && done_pos != std::string::npos && usage_pos < done_pos);

    // tool_choice: "none" with no tool calls preserves existing JSON shape.
    r.body = "{" + common_msgs + "," + common_tools + R"(,"tool_choice":"none"})";
    const auto none_resp = server.handle_request(r);
    CHECK(none_resp.status_code == 200);
    CHECK(none_resp.body.find(R"("content":"no tools used")") != std::string::npos);
    CHECK(none_resp.body.find("\"tool_calls\"") == std::string::npos);
    CHECK(none_resp.body.find(R"("finish_reason":"stop")") != std::string::npos);

    // tool_choice: "required"
    r.body = "{" + common_msgs + "," + common_tools + R"(,"tool_choice":"required"})";
    const auto req_resp = server.handle_request(r);
    CHECK(req_resp.status_code == 200);
    CHECK(req_resp.body.find(R"("finish_reason":"tool_calls")") != std::string::npos);

}

void test_http_ephemeral_loopback() {
    HttpServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0; // OS assigns ephemeral port
    HttpServer server(cfg);
    std::string err;
    CHECK(server.start(&err));
    const uint16_t port = server.bound_port();
    CHECK(port != 0);

    const int sock = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(sock >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    CHECK(::connect(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    // read_all_fd waits for EOF. Ask for close instead of paying one keep-alive
    // timeout for each of these independent connections.
    const std::string req =
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    CHECK(::send(sock, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));
    const std::string resp = read_all_fd(sock);
    ::close(sock);
    CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos);
    CHECK(resp.find("\"ready\":true") != std::string::npos);

    // Regression test: send multiple sequential requests and verify accept_loop reaps
    // finished connection threads while running (no unbounded thread handle growth).
    constexpr int kSequentialReqs = 10;
    for (int i = 0; i < kSequentialReqs; ++i) {
        const int s = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(s >= 0);
        CHECK(::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        CHECK(::send(s, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));
        const std::string r = read_all_fd(s);
        ::close(s);
        CHECK(r.find("HTTP/1.1 200 OK") != std::string::npos);
    }
    bool reaped = false;
    for (int attempt = 0; attempt < 50; ++attempt) {
        if (server.tracked_connection_threads() == 0) {
            reaped = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(reaped);

    server.stop();
    CHECK(!server.is_running());
    CHECK(server.tracked_connection_threads() == 0);
}

void test_session_incremental_prefix_hash_and_mtp_commit() {
    constexpr uint64_t kCfgHash = 0x55AA;
    SessionPool pool(SessionPoolConfig{
        .max_pages = 64,
        .max_state_slots = 16,
        .config_hash = kCfgHash,
        .enable_prefix_cache = true,
        .enable_resident_tail = true,
        .enable_checkpoints = true,
    });

    // 1. Multi-token MTP commits (1..4 tokens/step) straddling 2112-token page boundaries.
    const SessionId s1 = pool.create_session(kCfgHash);
    auto stream = make_tokens(2112 * 3 + 50, 314);
    size_t pos = 0;
    const size_t steps[] = {1, 2, 3, 4};
    size_t step_i = 0;
    while (pos < stream.size()) {
        const size_t take = std::min(steps[step_i & 3], stream.size() - pos);
        CHECK(pool.prepare_write(s1, pos + take).has_value());
        CHECK(pool.commit_tokens(s1, std::span<const int32_t>(stream.data() + pos, take)));
        pos += take;
        ++step_i;
    }
    CHECK(pool.inspect_session(s1)->committed_pos == stream.size());
    CHECK(pool.stats().prefix_entries == 3);

    // 2. COW fork from s1 and extend child across a 4th page boundary.
    const SessionId child = pool.fork_session(s1);
    CHECK(child != kInvalidSession);
    auto child_tail = make_tokens(2112, 999);
    CHECK(pool.prepare_write(child, stream.size() + child_tail.size()).has_value());
    CHECK(pool.commit_tokens(child, child_tail));
    CHECK(pool.stats().prefix_entries == 4);

    // 3. Cross-session attach_prefix (AlignedPrefixHit after destroying s1) + extend across boundary.
    std::vector<int32_t> child_full = stream;
    child_full.insert(child_full.end(), child_tail.begin(), child_tail.end());
    CHECK(pool.destroy_session(s1));
    CHECK(pool.destroy_session(child));

    const auto aligned = pool.lookup_prefix(child_full, kCfgHash);
    CHECK(aligned.kind == PrefixMatchKind::AlignedPrefixHit);
    CHECK(aligned.matched_full_pages == 4);
    CHECK(aligned.matched_tokens == 4 * 2112);

    const SessionId s2 = pool.create_session(kCfgHash);
    CHECK(pool.attach_prefix(s2, aligned, child_full));
    auto s2_extra = make_tokens(2112 + 20, 404);
    CHECK(pool.prepare_write(s2, aligned.matched_tokens + s2_extra.size()).has_value());
    CHECK(pool.commit_tokens(s2, s2_extra));
    CHECK(pool.stats().prefix_entries == 5);

    // 4. Rollback across page boundary (5 full pages -> inside page 3) then commit divergent tokens.
    CHECK(pool.rollback(s2, 2112 * 3 + 10));
    auto alt_tokens = make_tokens(2112 * 2, 707);
    CHECK(pool.prepare_write(s2, 2112 * 3 + 10 + alt_tokens.size()).has_value());
    CHECK(pool.commit_tokens(s2, alt_tokens));

    // Verify both the old 5-page chain (still cached unreferenced) and the new divergent page hit.
    std::vector<int32_t> alt_full = pool.session_tokens(s2);
    CHECK(pool.destroy_session(s2));
    const auto old_hit = pool.lookup_prefix(child_full, kCfgHash);
    CHECK(old_hit.kind == PrefixMatchKind::AlignedPrefixHit);
    CHECK(old_hit.matched_full_pages == 4);
    const auto alt_hit = pool.lookup_prefix(alt_full, kCfgHash);
    CHECK(alt_hit.kind == PrefixMatchKind::AlignedPrefixHit);
    CHECK(alt_hit.matched_full_pages == 5);

    // 5. Eviction clears prefix entries cleanly.
    const size_t evicted = pool.evict_lru_pages(64);
    CHECK(evicted >= 5);
    const auto post_evict = pool.lookup_prefix(alt_full, kCfgHash);
    CHECK(post_evict.kind == PrefixMatchKind::Miss);
    assert_pool_invariants(pool);

    // 6. Tight-pool regression (max_pages=3 & max_pages=4): rolling back into a full
    //    cached page and extending into a new page must NEVER alias copy.src_page with
    //    newly_allocated_pages[0].
    {
        SessionPool tight(SessionPoolConfig{
            .max_pages = 3, .max_state_slots = 2, .config_hash = kCfgHash});
        const SessionId ts = tight.create_session(kCfgHash);
        auto two_pages = make_tokens(2112 * 2, 55);
        CHECK(tight.prepare_write(ts, two_pages.size()).has_value());
        CHECK(tight.commit_tokens(ts, two_pages));
        CHECK(tight.rollback(ts, 2112 + 10));
        std::string err;
        // Needs 4 distinct pages while copy source page 1 is pinned: must fail cleanly
        // without aliasing, keeping invariants intact.
        CHECK(!tight.prepare_write(ts, 2112 * 2 + 100, &err).has_value());
        CHECK(!err.empty());
        assert_pool_invariants(tight);
    }
    {
        SessionPool tight4(SessionPoolConfig{
            .max_pages = 4, .max_state_slots = 2, .config_hash = kCfgHash});
        const SessionId ts = tight4.create_session(kCfgHash);
        auto two_pages = make_tokens(2112 * 2, 56);
        CHECK(tight4.prepare_write(ts, two_pages.size()).has_value());
        CHECK(tight4.commit_tokens(ts, two_pages));
        const PageId cached_p1 = tight4.session_pages(ts)[1];
        CHECK(tight4.rollback(ts, 2112 + 10));
        auto plan = tight4.prepare_write(ts, 2112 * 2 + 100);
        CHECK(plan.has_value());
        CHECK(plan->page_copies.size() == 1);
        CHECK(plan->page_copies[0].src_page == cached_p1);
        CHECK(plan->newly_allocated_pages.size() == 1);
        CHECK(plan->newly_allocated_pages[0] != plan->page_copies[0].src_page);
        CHECK(plan->newly_allocated_pages[0] != plan->page_copies[0].dst_page);
        // Old cached page 1 is still intact in prefix cache.
        CHECK(tight4.lookup_prefix(two_pages, kCfgHash).matched_full_pages == 2);
        assert_pool_invariants(tight4);
    }
}

void test_scheduler_copy_safety_and_buckets() {
    SchedulerConfig cfg;
    cfg.max_batched_tokens = 256;
    cfg.max_batch_size = 32;
    cfg.max_prefill_chunk = 64;
    cfg.mtp_depth = 3;
    Scheduler sched(cfg);

    // Enqueue 32 concurrent decode requests with mixed MTP depths (0..3).
    for (uint64_t id = 1; id <= 32; ++id) {
        const size_t depth = static_cast<size_t>((id - 1) % 4);
        CHECK(sched.enqueue(id, id, make_tokens(32, static_cast<int32_t>(id)), 100, 32, depth) ==
              ScheduleStatus::Ok);
    }

    // Copy-construct and copy-assign must rebind internal queue pointers safely.
    Scheduler sched_copy(sched);
    Scheduler sched_assign;
    sched_assign = sched_copy;

    ScheduleOutput out;
    out.items.reserve(32);
    sched_assign.schedule_step(out);
    CHECK(out.has_decode && !out.has_prefill);
    CHECK(out.decode_batch_size == 32);
    CHECK(out.cuda_graph_bucket == 32);
    CHECK(out.overlap.cuda_graph_safe);
    // 8 * (1 + 2 + 3 + 4) = 80 decode tokens.
    CHECK(out.decode_tokens == 80);

    // Cancel down through buckets 32 -> 16 -> 8 -> 4 -> 2 -> 1 -> 0.
    const size_t targets[] = {16, 8, 4, 2, 1, 0};
    uint64_t next_cancel = 32;
    for (size_t target : targets) {
        while (next_cancel > target) {
            sched_assign.cancel(next_cancel);
            --next_cancel;
        }
        sched_assign.schedule_step(out);
        CHECK(out.decode_batch_size == target);
        CHECK(out.cuda_graph_bucket == target);
        if (target == 0) {
            CHECK(!out.has_decode && !out.overlap.cuda_graph_safe);
        } else {
            CHECK(out.has_decode && out.overlap.cuda_graph_safe);
        }
    }
    // Original scheduler must be completely unaffected by copy/assign mutations.
    sched.schedule_step(out);
    CHECK(out.decode_batch_size == 32);
    CHECK(out.decode_tokens == 80);
}

void test_session_commit_and_scheduler_microbench() {
    using Clock = std::chrono::steady_clock;

    // Micro-bench 1: SessionPool::commit_tokens at 32K context (15 full pages cached).
    constexpr uint64_t kCfgHash = 0xBEEF;
    constexpr size_t kPrefill = 2112 * 15; // 31,680 tokens
    constexpr size_t kDecodeSteps = 500;
    SessionPool pool(SessionPoolConfig{
        .max_pages = 32,
        .max_state_slots = 4,
        .config_hash = kCfgHash,
        .enable_prefix_cache = true,
    });
    const SessionId sid = pool.create_session(kCfgHash);
    auto prefill = make_tokens(kPrefill, 123);
    CHECK(pool.prepare_write(sid, kPrefill + kDecodeSteps).has_value());
    CHECK(pool.commit_tokens(sid, prefill));
    CHECK(pool.stats().prefix_entries == 15);

    const auto t0 = Clock::now();
    for (size_t i = 0; i < kDecodeSteps; ++i) {
        const int32_t tok = static_cast<int32_t>(50000 + i);
        CHECK(pool.commit_tokens(sid, std::span<const int32_t>(&tok, 1)));
    }
    const auto t1 = Clock::now();
    const double commit_ns =
        std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kDecodeSteps);
    CHECK(pool.inspect_session(sid)->committed_pos == kPrefill + kDecodeSteps);
    CHECK(pool.stats().prefix_entries == 15);
    assert_pool_invariants(pool);

    // Micro-bench 2: Scheduler::schedule_step decode-only B=16 MTP=3 (10,000 steps).
    SchedulerConfig scfg;
    scfg.max_batched_tokens = 256;
    scfg.max_batch_size = 32;
    scfg.max_prefill_chunk = 64;
    scfg.mtp_depth = 3;
    Scheduler dsched(scfg);
    for (uint64_t id = 1; id <= 16; ++id) {
        CHECK(dsched.enqueue(id, id, make_tokens(64, static_cast<int32_t>(id)), 100000, 64, 3) ==
              ScheduleStatus::Ok);
    }
    ScheduleOutput out;
    out.items.reserve(32);
    constexpr size_t kSchedSteps = 10000;
    const auto t2 = Clock::now();
    for (size_t s = 0; s < kSchedSteps; ++s) {
        dsched.schedule_step(out);
        CHECK(out.decode_batch_size == 16 && out.cuda_graph_bucket == 16 && out.decode_tokens == 64);
    }
    const auto t3 = Clock::now();
    const double sched_decode_ns =
        std::chrono::duration<double, std::nano>(t3 - t2).count() / static_cast<double>(kSchedSteps);

    // Micro-bench 3: Scheduler::schedule_step mixed B=16 decode + 4 chunked prefills.
    for (uint64_t id = 17; id <= 20; ++id) {
        CHECK(dsched.enqueue(id, id, make_tokens(4096, static_cast<int32_t>(id)), 64, 0, 3) ==
              ScheduleStatus::Ok);
    }
    const auto t4 = Clock::now();
    for (size_t s = 0; s < kSchedSteps; ++s) {
        dsched.schedule_step(out);
        CHECK(out.decode_batch_size == 16 && out.has_prefill && out.prefill_tokens == 192);
    }
    const auto t5 = Clock::now();
    const double sched_mixed_ns =
        std::chrono::duration<double, std::nano>(t5 - t4).count() / static_cast<double>(kSchedSteps);

    std::cout << "  [bench] session commit_tokens@32K: " << commit_ns << " ns/step"
              << " | sched decode B16+MTP3: " << sched_decode_ns << " ns/step"
              << " | sched mixed B16+4P: " << sched_mixed_ns << " ns/step\n";
}

void test_generation_config_and_default_sampling() {
    namespace fs = std::filesystem;

    // 1. Bare HttpServerConfig{} retains deterministic greedy struct defaults.
    {
        const HttpServerConfig bare{};
        CHECK(bare.default_sampling.temperature == 0.0);
        CHECK(bare.default_sampling.top_p == 1.0);
        CHECK(bare.default_sampling.top_k == -1);
        CHECK(bare.default_sampling.repetition_penalty == 1.0);
        CHECK(bare.default_sampling.frequency_penalty == 0.0);
        CHECK(bare.default_sampling.presence_penalty == 0.0);
    }

    // 2. Real model generation_config.json loads official Qwen4 defaults when Q4_MODEL_DIR is set.
    if (const char* env_q4 = std::getenv("Q4_MODEL_DIR");
        env_q4 != nullptr && env_q4[0] != '\0') {
        const fs::path q4_dir(env_q4);
        if (fs::exists(q4_dir / "generation_config.json")) {
            SamplingParams sp{};
            std::string err;
            CHECK(load_generation_config_sampling(q4_dir.string(), sp, &err));
            CHECK(err.empty());
            CHECK(std::fabs(sp.temperature - 1.0) < 1e-12);
            CHECK(std::fabs(sp.top_p - 0.95) < 1e-12);
            CHECK(sp.top_k == 20);
        }
    }

    // 3. Missing, malformed, non-object, do_sample=false, and null/partial configs.
    q4::test::ScopedTempDir scoped_tmp("q4-gen-cfg-test");
    const fs::path& tmp_dir = scoped_tmp.path;

    auto write_cfg = [&](const std::string& content) {
        std::ofstream ofs(tmp_dir / "generation_config.json", std::ios::binary | std::ios::trunc);
        CHECK(ofs.good());
        ofs << content;
        ofs.close();
        CHECK(ofs.good());
    };

    // Missing directory leaves `out` untouched.
    {
        SamplingParams sp{};
        sp.temperature = 0.77;
        sp.top_p = 0.88;
        sp.top_k = 33;
        std::string err;
        CHECK(!load_generation_config_sampling((tmp_dir / "missing_dir").string(), sp, &err));
        CHECK(!err.empty());
        CHECK(std::fabs(sp.temperature - 0.77) < 1e-12);
        CHECK(std::fabs(sp.top_p - 0.88) < 1e-12);
        CHECK(sp.top_k == 33);
    }

    // Malformed JSON returns false and leaves `out` untouched.
    {
        write_cfg("{not valid json");
        SamplingParams sp{};
        sp.temperature = 0.65;
        sp.top_k = 12;
        std::string err;
        CHECK(!load_generation_config_sampling(tmp_dir.string(), sp, &err));
        CHECK(!err.empty());
        CHECK(std::fabs(sp.temperature - 0.65) < 1e-12);
        CHECK(sp.top_k == 12);
    }

    // Non-object JSON returns false and leaves `out` untouched.
    {
        write_cfg("[1, 2, 3]");
        SamplingParams sp{};
        sp.temperature = 0.55;
        std::string err;
        CHECK(!load_generation_config_sampling(tmp_dir.string(), sp, &err));
        CHECK(!err.empty());
        CHECK(std::fabs(sp.temperature - 0.55) < 1e-12);
    }

    // do_sample: false forces temperature = 0.0 even if temperature is present.
    {
        write_cfg(R"({"do_sample":false,"temperature":0.9,"top_p":0.9,"top_k":40})");
        SamplingParams sp{};
        std::string err;
        CHECK(load_generation_config_sampling(tmp_dir.string(), sp, &err));
        CHECK(sp.temperature == 0.0);
        CHECK(std::fabs(sp.top_p - 0.9) < 1e-12);
        CHECK(sp.top_k == 40);
    }

    // Null / missing fields do not clobber existing values; penalty fields parse cleanly.
    {
        write_cfg(
            R"({"temperature":null,"top_p":null,"top_k":null,"repetition_penalty":1.15,"frequency_penalty":0.25,"presence_penalty":0.35})");
        SamplingParams sp{};
        sp.temperature = 0.8;
        sp.top_p = 0.92;
        sp.top_k = 16;
        std::string err;
        CHECK(load_generation_config_sampling(tmp_dir.string(), sp, &err));
        CHECK(std::fabs(sp.temperature - 0.8) < 1e-12);
        CHECK(std::fabs(sp.top_p - 0.92) < 1e-12);
        CHECK(sp.top_k == 16);
        CHECK(std::fabs(sp.repetition_penalty - 1.15) < 1e-12);
        CHECK(std::fabs(sp.frequency_penalty - 0.25) < 1e-12);
        CHECK(std::fabs(sp.presence_penalty - 0.35) < 1e-12);
    }

    // 4. HttpServer propagates default_sampling for omitted/null fields, and allows explicit overrides (incl. temperature=0).
    {
        HttpServerConfig cfg;
        cfg.port = 0;
        cfg.model_id = "Qwen4-35B-A3B-FP8";
        cfg.default_sampling.temperature = 1.0;
        cfg.default_sampling.top_p = 0.95;
        cfg.default_sampling.top_k = 20;
        cfg.default_sampling.repetition_penalty = 1.05;
        cfg.default_sampling.frequency_penalty = 0.1;
        cfg.default_sampling.presence_penalty = 0.2;

        HttpServer server(cfg);
        SamplingParams last_cmpl{};
        SamplingParams last_chat{};

        server.set_completion_handler(
            [&](const CompletionRequest& req, const HttpServer::StreamCallback& on_delta) {
                last_cmpl = req.sampling;
                GenerationResult res;
                res.id = "cmpl-samp";
                res.text = "ok";
                res.finish_reason = "stop";
                if (on_delta) on_delta("ok");
                return res;
            });
        server.set_chat_completion_handler(
            [&](const ChatCompletionRequest& req, const HttpServer::StreamCallback& on_delta) {
                last_chat = req.sampling;
                GenerationResult res;
                res.id = "chat-samp";
                res.text = "ok";
                res.finish_reason = "stop";
                if (on_delta) on_delta("ok");
                return res;
            });

        // Helper for SSE via socketpair (hits pre_parsed_json path).
        auto post_sse = [&](const std::string& path, const std::string& body) {
            const std::string raw =
                "POST " + path + " HTTP/1.1\r\nHost: local\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\n\r\n" + body;
            const std::string resp = roundtrip_socketpair(server, raw);
            CHECK(resp.find("200 OK") != std::string::npos);
        };

        auto check_defaults = [&](const SamplingParams& s) {
            CHECK(std::fabs(s.temperature - 1.0) < 1e-12);
            CHECK(std::fabs(s.top_p - 0.95) < 1e-12);
            CHECK(s.top_k == 20);
            CHECK(std::fabs(s.repetition_penalty - 1.05) < 1e-12);
            CHECK(std::fabs(s.frequency_penalty - 0.1) < 1e-12);
            CHECK(std::fabs(s.presence_penalty - 0.2) < 1e-12);
        };

        // /v1/completions sync: omitted
        HttpRequest r;
        r.method = "POST";
        r.path = "/v1/completions";
        r.body = R"({"prompt":"hi"})";
        CHECK(server.handle_request(r).status_code == 200);
        check_defaults(last_cmpl);

        // /v1/completions sync: explicit nulls do not overwrite defaults
        r.body = R"({"prompt":"hi","temperature":null,"top_p":null,"top_k":null,"repetition_penalty":null,"frequency_penalty":null,"presence_penalty":null})";
        CHECK(server.handle_request(r).status_code == 200);
        check_defaults(last_cmpl);

        // /v1/completions sync: explicit temperature=0 (int) forces greedy while inheriting top_p/top_k
        r.body = R"({"prompt":"hi","temperature":0})";
        CHECK(server.handle_request(r).status_code == 200);
        CHECK(last_cmpl.temperature == 0.0);
        CHECK(std::fabs(last_cmpl.top_p - 0.95) < 1e-12);
        CHECK(last_cmpl.top_k == 20);

        // /v1/completions stream: omitted & temperature=0.0 (float)
        post_sse("/v1/completions", R"({"prompt":"hi","stream":true})");
        check_defaults(last_cmpl);
        post_sse("/v1/completions", R"({"prompt":"hi","stream":true,"temperature":0.0})");
        CHECK(last_cmpl.temperature == 0.0);
        CHECK(last_cmpl.top_k == 20);

        // /v1/chat/completions sync: omitted, nulls, explicit temperature=0, explicit overrides
        r.path = "/v1/chat/completions";
        r.body = R"({"messages":[{"role":"user","content":"hi"}]})";
        CHECK(server.handle_request(r).status_code == 200);
        check_defaults(last_chat);

        r.body = R"({"messages":[{"role":"user","content":"hi"}],"temperature":null,"top_p":null,"top_k":null})";
        CHECK(server.handle_request(r).status_code == 200);
        check_defaults(last_chat);

        r.body = R"({"messages":[{"role":"user","content":"hi"}],"temperature":0})";
        CHECK(server.handle_request(r).status_code == 200);
        CHECK(last_chat.temperature == 0.0);
        CHECK(std::fabs(last_chat.top_p - 0.95) < 1e-12);
        CHECK(last_chat.top_k == 20);

        r.body = R"({"messages":[{"role":"user","content":"hi"}],"temperature":0.4,"top_p":0.8,"top_k":5})";
        CHECK(server.handle_request(r).status_code == 200);
        CHECK(std::fabs(last_chat.temperature - 0.4) < 1e-12);
        CHECK(std::fabs(last_chat.top_p - 0.8) < 1e-12);
        CHECK(last_chat.top_k == 5);

        // /v1/chat/completions stream: omitted & nulls & temperature=0
        post_sse("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"stream":true})");
        check_defaults(last_chat);
        post_sse("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"temperature":null,"top_p":null,"top_k":null})");
        check_defaults(last_chat);
        post_sse("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"temperature":0})");
        CHECK(last_chat.temperature == 0.0);
        CHECK(std::fabs(last_chat.top_p - 0.95) < 1e-12);
        CHECK(last_chat.top_k == 20);
    }

}

void test_http_handler_exception_isolation() {
    HttpServerConfig cfg;
    cfg.port = 0; // ephemeral loopback only
    cfg.model_id = "Qwen4-35B-A3B-FP8";
    HttpServer server(cfg);

    // Helper for raw POST via socketpair().
    auto post_sock = [&](const std::string& path, const std::string& body) {
        const std::string raw =
            "POST " + path + " HTTP/1.1\r\nHost: local\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        return roundtrip_socketpair(server, raw);
    };

    // 1. Sync handlers throwing std::runtime_error -> HTTP 500 + requests_error incremented.
    server.set_completion_handler(
        [](const CompletionRequest&, const HttpServer::StreamCallback&) -> GenerationResult {
            throw std::runtime_error("kv pool exhausted \"sync\"\nline2");
        });
    server.set_chat_completion_handler(
        [](const ChatCompletionRequest&, const HttpServer::StreamCallback&) -> GenerationResult {
            throw std::runtime_error("chat backend failed");
        });

    uint64_t expected_errors = server.metrics_snapshot().requests_error;

    // Direct handle_request() path.
    {
        HttpRequest req;
        req.method = "POST";
        req.path = "/v1/completions";
        req.body = R"({"prompt":"hi"})";
        const auto resp = server.handle_request(req);
        ++expected_errors;
        CHECK(resp.status_code == 500);
        CHECK(resp.body.find("\"error\":") != std::string::npos);
        CHECK(resp.body.find("kv pool exhausted \\\"sync\\\"\\nline2") != std::string::npos);
        CHECK(resp.body.find("\"code\":500") != std::string::npos);
        CHECK(server.metrics_snapshot().requests_error == expected_errors);
        CHECK(server.metrics_snapshot().requests_active == 0);

        req.path = "/v1/chat/completions";
        req.body = R"({"messages":[{"role":"user","content":"hi"}]})";
        const auto cresp = server.handle_request(req);
        ++expected_errors;
        CHECK(cresp.status_code == 500);
        CHECK(cresp.body.find("\"error\":") != std::string::npos);
        CHECK(cresp.body.find("chat backend failed") != std::string::npos);
        CHECK(cresp.body.find("\"code\":500") != std::string::npos);
        CHECK(server.metrics_snapshot().requests_error == expected_errors);
        CHECK(server.metrics_snapshot().requests_active == 0);
    }

    // socketpair() pre-parsed JSON fast path for sync requests.
    {
        const std::string resp = post_sock("/v1/completions", R"({"prompt":"hi","stream":false})");
        ++expected_errors;
        CHECK(resp.find("HTTP/1.1 500 Internal Server Error") != std::string::npos);
        CHECK(resp.find("\"error\":") != std::string::npos);
        CHECK(server.metrics_snapshot().requests_error == expected_errors);
        CHECK(server.metrics_snapshot().requests_active == 0);

        const std::string cresp = post_sock(
            "/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"stream":false})");
        ++expected_errors;
        CHECK(cresp.find("HTTP/1.1 500 Internal Server Error") != std::string::npos);
        CHECK(cresp.find("chat backend failed") != std::string::npos);
        CHECK(server.metrics_snapshot().requests_error == expected_errors);
        CHECK(server.metrics_snapshot().requests_active == 0);
    }

    // 2. Streaming handlers throwing BEFORE sending deltas -> HTTP 500 JSON over socketpair().
    {
        const std::string resp = post_sock("/v1/completions", R"({"prompt":"hi","stream":true})");
        ++expected_errors;
        CHECK(resp.find("HTTP/1.1 500 Internal Server Error") != std::string::npos);
        CHECK(resp.find("Content-Type: application/json") != std::string::npos);
        CHECK(resp.find("\"error\":") != std::string::npos);
        CHECK(resp.find("kv pool exhausted") != std::string::npos);
        CHECK(resp.find("[DONE]") == std::string::npos);
        CHECK(server.metrics_snapshot().requests_error == expected_errors);
        CHECK(server.metrics_snapshot().requests_active == 0);

        const std::string cresp = post_sock(
            "/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"stream":true})");
        ++expected_errors;
        CHECK(cresp.find("HTTP/1.1 500 Internal Server Error") != std::string::npos);
        CHECK(cresp.find("Content-Type: application/json") != std::string::npos);
        CHECK(cresp.find("chat backend failed") != std::string::npos);
        CHECK(cresp.find("[DONE]") == std::string::npos);
        CHECK(server.metrics_snapshot().requests_error == expected_errors);
        CHECK(server.metrics_snapshot().requests_active == 0);
    }

    // 3. Streaming handlers throwing AFTER sending deltas -> SSE error JSON payload + [DONE].
    server.set_completion_handler(
        [](const CompletionRequest&, const HttpServer::StreamCallback& on_delta) -> GenerationResult {
            on_delta("partial");
            throw std::runtime_error("mid-stream \"boom\"\nkv");
        });
    server.set_chat_completion_handler(
        [](const ChatCompletionRequest&, const HttpServer::StreamCallback& on_delta) -> GenerationResult {
            on_delta("hello");
            throw std::runtime_error("chat mid-stream fail");
        });

    {
        const std::string resp = post_sock("/v1/completions", R"({"prompt":"hi","stream":true})");
        ++expected_errors;
        CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(resp.find("Content-Type: text/event-stream") != std::string::npos);
        CHECK(resp.find("\"text\":\"partial\"") != std::string::npos);
        CHECK(resp.find("\"error\":{\"message\":\"mid-stream \\\"boom\\\"\\nkv\",\"code\":500}") !=
              std::string::npos);
        CHECK(resp.find("data: [DONE]\n\n") != std::string::npos);
        CHECK(server.metrics_snapshot().requests_error == expected_errors);
        CHECK(server.metrics_snapshot().requests_active == 0);

        const std::string cresp = post_sock(
            "/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"stream":true})");
        ++expected_errors;
        CHECK(cresp.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(cresp.find("Content-Type: text/event-stream") != std::string::npos);
        CHECK(cresp.find("\"content\":\"hello\"") != std::string::npos);
        CHECK(cresp.find("\"error\":{\"message\":\"chat mid-stream fail\",\"code\":500}") !=
              std::string::npos);
        CHECK(cresp.find("data: [DONE]\n\n") != std::string::npos);
        CHECK(server.metrics_snapshot().requests_error == expected_errors);
        CHECK(server.metrics_snapshot().requests_active == 0);
    }

    // 4. Non-std::exception throw + concurrent accept_loop() resilience.
    server.set_completion_handler(
        [](const CompletionRequest& req, const HttpServer::StreamCallback&) -> GenerationResult {
            if (req.prompt == "bad") throw 42;
            GenerationResult res;
            res.text = "alive";
            res.finish_reason = "stop";
            return res;
        });

    {
        HttpRequest req;
        req.method = "POST";
        req.path = "/v1/completions";
        req.body = R"({"prompt":"bad"})";
        const auto resp = server.handle_request(req);
        ++expected_errors;
        CHECK(resp.status_code == 500);
        CHECK(resp.body.find("unknown handler exception") != std::string::npos);
        CHECK(server.metrics_snapshot().requests_error == expected_errors);
    }

    std::string start_err;
    CHECK(server.start(&start_err));
    const uint16_t port = server.bound_port();
    CHECK(port > 0);
    auto send_tcp = [&](const std::string& path, const std::string& body) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(fd >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
        CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        const std::string raw =
            "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        CHECK(::send(fd, raw.data(), raw.size(), 0) == static_cast<ssize_t>(raw.size()));
        const std::string resp = read_all_fd(fd);
        ::close(fd);
        return resp;
    };

    std::vector<std::thread> clients;
    std::atomic<int> got_500{0};
    for (int i = 0; i < 4; ++i) {
        clients.emplace_back([&]() {
            const std::string r = send_tcp("/v1/completions", R"({"prompt":"bad","stream":true})");
            if (r.find("HTTP/1.1 500 Internal Server Error") != std::string::npos) {
                got_500.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& t : clients) t.join();
    CHECK(got_500.load() == 4);
    const std::string ok_resp = send_tcp("/v1/completions", R"({"prompt":"ok","stream":false})");
    CHECK(ok_resp.find("HTTP/1.1 200 OK") != std::string::npos);
    CHECK(ok_resp.find("\"text\":\"alive\"") != std::string::npos);
    server.stop();

}

void assert_sched_invariants(const Scheduler& sched) {
    std::string err;
    if (!sched.verify_invariants(err)) {
        throw q4::test::TestFailure("Scheduler invariant violation: " + err);
    }
}

void test_session_and_scheduler_hardening_edge_cases() {
    // 1. max_new_tokens == 0 (cold prefill-only, fully precomputed, max_seq_len boundary, overflow).
    {
        SchedulerConfig scfg;
        scfg.max_batched_tokens = 64;
        scfg.max_batch_size = 4;
        scfg.max_prefill_chunk = 32;
        scfg.max_seq_len = 256;
        Scheduler sched(scfg);

        // Overflow guard: prompt + SIZE_MAX must return ExceedsMaxLength, not wrap around.
        CHECK(sched.enqueue(1, 1, make_tokens(10, 1), std::numeric_limits<size_t>::max()) ==
              ScheduleStatus::ExceedsMaxLength);
        CHECK(sched.enqueue(1, 1, make_tokens(256, 1), 1) == ScheduleStatus::ExceedsMaxLength);
        // Exact max_seq_len with max_new_tokens == 0 succeeds!
        CHECK(sched.enqueue(1, 1, make_tokens(256, 1), 0) == ScheduleStatus::Ok);
        assert_sched_invariants(sched);

        size_t chunks = 0;
        while (!sched.empty()) {
            const auto out = sched.schedule_step();
            CHECK(out.items.size() == 1 && out.items[0].is_prefill);
            CHECK(sched.on_step_complete(1, out.items[0].num_tokens, 0));
            assert_sched_invariants(sched);
            ++chunks;
        }
        CHECK(chunks == 8); // 256 / 32
        CHECK(sched.stats().total_completed == 1);
        CHECK(sched.stats().total_decode_tokens == 0);
        CHECK(sched.stats().total_prefill_tokens == 256);

        // Fully precomputed max_new_tokens == 0 completes immediately without queueing.
        CHECK(sched.enqueue(2, 2, make_tokens(64, 2), 0, /*precomputed=*/64) == ScheduleStatus::Ok);
        CHECK(sched.empty());
        CHECK(sched.stats().total_completed == 2);

        // Immediate request_id reuse after completion, cancel, and preempt.
        CHECK(sched.enqueue(1, 10, make_tokens(16, 3), 4, 16) == ScheduleStatus::Ok);
        auto disc1 = sched.preempt(1);
        CHECK(disc1.empty());
        CHECK(sched.stats().total_preempted == 1);
        // Idempotent second preempt & rejected on_step_complete on preempted request.
        CHECK(sched.preempt(1).empty());
        CHECK(sched.stats().total_preempted == 1);
        CHECK(!sched.on_step_complete(1, 1, 1));
        // Reuse id 1 immediately!
        CHECK(sched.enqueue(1, 11, make_tokens(16, 4), 2, 16) == ScheduleStatus::Ok);
        CHECK(sched.cancel(1).empty());
        CHECK(sched.stats().total_cancelled == 1);
        CHECK(sched.empty());
        assert_sched_invariants(sched);
    }

    // 2. Prompt exceeding pool capacity & reclaimable capacity fails WITHOUT collateral eviction.
    {
        SessionPool pool(SessionPoolConfig{
            .max_pages = 4,
            .max_state_slots = 3,
            .page_tokens = 32,
            .config_hash = 0xCA9A,
        });
        const SessionId idle = pool.create_session(0xCA9A);
        CHECK(pool.prepare_write(idle, 32).has_value());
        CHECK(pool.commit_tokens(idle, make_tokens(32, 1)));
        CHECK(pool.set_active(idle, false));

        const SessionId act = pool.create_session(0xCA9A);
        CHECK(pool.set_active(act, true));
        CHECK(pool.prepare_write(act, 64).has_value()); // 2 pages active
        CHECK(pool.commit_tokens(act, make_tokens(64, 2)));

        const SessionId probe = pool.create_session(0xCA9A);
        std::string err;
        // Exceeds total pool capacity (5 pages > 4).
        CHECK(!pool.prepare_write(probe, 32 * 5, &err).has_value());
        CHECK(!err.empty());
        // Exceeds reclaimable capacity (needs 3 pages, only 2 reclaimable because act holds 2).
        err.clear();
        CHECK(!pool.prepare_write(probe, 32 * 3, &err).has_value());
        CHECK(!err.empty());
        // Idle session and its prefix cache entry MUST survive unharmed!
        CHECK(pool.has_session(idle));
        CHECK(pool.stats().lru_session_evictions == 0);
        CHECK(pool.stats().lru_page_evictions == 0);
        CHECK(pool.destroy_session(probe));
        assert_pool_invariants(pool);

        // Zero-budget pool rejects cleanly without crash.
        SessionPool zero_pool(SessionPoolConfig{.max_pages = 0, .max_state_slots = 0, .page_tokens = 32});
        const SessionId zs = zero_pool.create_session();
        CHECK(!zero_pool.prepare_write(zs, 1, &err).has_value());
        assert_pool_invariants(zero_pool);
    }

    // 3. Pre-allocated shared trailing pages COW isolation & commit_tokens page-exclusivity guard.
    {
        SessionPool pool(SessionPoolConfig{
            .max_pages = 16,
            .max_state_slots = 4,
            .page_tokens = 32,
            .config_hash = 0xF02C,
        });
        const SessionId parent = pool.create_session(0xF02C);
        CHECK(pool.prepare_write(parent, 96).has_value()); // pre-alloc 3 pages
        CHECK(pool.commit_tokens(parent, make_tokens(32, 7))); // exact page 0 full, pages 1..2 empty
        const auto p_pages = pool.session_pages(parent);
        CHECK(p_pages.size() == 3);

        const SessionId child = pool.fork_session(parent);
        CHECK(child != kInvalidSession);
        CHECK(pool.page_refcount(p_pages[0]) == 2);
        CHECK(pool.page_refcount(p_pages[1]) == 2);
        CHECK(pool.page_refcount(p_pages[2]) == 2);

        // Child writes into pages 1 and 2 (exact boundary partial == 0): MUST replace shared
        // trailing pages 1 & 2 with fresh exclusive pages while keeping full page 0 shared!
        auto cw = pool.prepare_write(child, 96);
        CHECK(cw.has_value());
        CHECK(cw->page_copies.empty()); // trailing pages had 0 committed tokens
        CHECK(cw->newly_allocated_pages.size() == 2);
        const auto c_pages = pool.session_pages(child);
        CHECK(c_pages[0] == p_pages[0]);
        CHECK(c_pages[1] != p_pages[1] && c_pages[2] != p_pages[2]);
        CHECK(pool.page_refcount(p_pages[0]) == 2);
        CHECK(pool.page_refcount(p_pages[1]) == 1);
        CHECK(pool.page_refcount(p_pages[2]) == 1);
        CHECK(pool.page_refcount(c_pages[1]) == 1);
        CHECK(pool.page_refcount(c_pages[2]) == 1);
        CHECK(pool.commit_tokens(child, make_tokens(64, 8)));

        // Rollback into prefix-cached full page 0 without prepare_write -> commit_tokens MUST reject!
        CHECK(pool.rollback(parent, 16));
        std::string err;
        CHECK(!pool.commit_tokens(parent, make_tokens(8, 9), std::nullopt, &err));
        CHECK(!err.empty());
        // Calling prepare_write COW-copies cached page 0 -> commit_tokens succeeds.
        auto pw = pool.prepare_write(parent, 24);
        CHECK(pw.has_value() && pw->page_copies.size() == 1);
        CHECK(pool.commit_tokens(parent, make_tokens(8, 9)));
        assert_pool_invariants(pool);
    }

    // 4. Stale / ABA / config-mismatch attach_prefix rejection.
    {
        SessionPool pool(SessionPoolConfig{
            .max_pages = 2,
            .max_state_slots = 4,
            .page_tokens = 32,
            .config_hash = 0x1111,
        });
        auto tok_a = make_tokens(32, 100);
        auto tok_b = make_tokens(32, 200);
        auto tok_c = make_tokens(32, 300);

        const SessionId s1 = pool.create_session(0x1111);
        CHECK(pool.prepare_write(s1, 32).has_value());
        CHECK(pool.commit_tokens(s1, tok_a));
        CHECK(pool.destroy_session(s1)); // page 0 now cached-free with tok_a

        const auto stale_match = pool.lookup_prefix(tok_a, 0x1111);
        CHECK(stale_match.kind == PrefixMatchKind::AlignedPrefixHit);

        // Wrong config_hash on dst session MUST fail!
        const SessionId wrong_cfg = pool.create_session(0x2222);
        std::string err;
        CHECK(!pool.attach_prefix(wrong_cfg, stale_match, tok_a, &err));
        CHECK(pool.destroy_session(wrong_cfg));

        // ABA reuse: evict cached page and refill ALL pages with tok_b & tok_c.
        CHECK(pool.evict_lru_pages(2) >= 1);
        const SessionId sb = pool.create_session(0x1111);
        CHECK(pool.prepare_write(sb, 64).has_value());
        std::vector<int32_t> bc = tok_b;
        bc.insert(bc.end(), tok_c.begin(), tok_c.end());
        CHECK(pool.commit_tokens(sb, bc));

        // Attaching stale_match (whose PageId is now live & hashed for tok_b/tok_c!) MUST fail!
        const SessionId sd = pool.create_session(0x1111);
        err.clear();
        CHECK(!pool.attach_prefix(sd, stale_match, tok_a, &err));
        CHECK(!err.empty());
        CHECK(pool.destroy_session(sd));
        CHECK(pool.destroy_session(sb));
        assert_pool_invariants(pool);
    }

    // 5. Cancel-before-prefill-complete, mid-prefill cancel, same-pos rollback, scratch slot safety.
    {
        SessionPool pool(SessionPoolConfig{
            .max_pages = 8,
            .max_state_slots = 4,
            .page_tokens = 32,
            .config_hash = 0xC4C1,
        });
        const SessionId s0 = pool.create_session(0xC4C1);
        CHECK(pool.prepare_write(s0, 128).has_value()); // 4 pages + 1 state, 0 tokens committed!
        CHECK(pool.stats().used_pages == 4 && pool.stats().used_state_slots == 1);
        // Cancel before prefill completes with keep_resident_tail=true: frees ALL 4 pages + state!
        CHECK(pool.cancel_session(s0, /*keep_resident_tail=*/true));
        CHECK(pool.has_session(s0));
        CHECK(pool.stats().used_pages == 0 && pool.stats().used_state_slots == 0);
        CHECK(pool.destroy_session(s0));

        // Mid-prefill cancel: 160 pre-allocated (5 pages), 40 committed (2 pages) -> trims 3 pages!
        const SessionId s1 = pool.create_session(0xC4C1);
        CHECK(pool.prepare_write(s1, 160).has_value());
        auto t40 = make_tokens(40, 55);
        CHECK(pool.commit_tokens(s1, t40));
        CHECK(pool.inspect_session(s1)->page_count == 5);
        CHECK(pool.cancel_session(s1, /*keep_resident_tail=*/true));
        CHECK(pool.inspect_session(s1)->page_count == 2);
        CHECK(pool.stats().used_pages == 2);
        // Committed resident tail is still reusable!
        std::vector<int32_t> probe = t40;
        probe.push_back(99);
        CHECK(pool.lookup_prefix(probe, 0xC4C1, s1).kind == PrefixMatchKind::ExactResidentTail);

        // Same-pos rollback trims excess pre-allocated pages.
        CHECK(pool.prepare_write(s1, 160).has_value());
        CHECK(pool.inspect_session(s1)->page_count == 5);
        CHECK(pool.rollback(s1, 40));
        CHECK(pool.inspect_session(s1)->page_count == 2);

        // Scratch state slot safety: cannot release live session slot or double-release scratch slot.
        const StateSlotId live_slot = pool.inspect_session(s1)->state_slot;
        CHECK(!pool.release_scratch_state_slot(live_slot));
        const StateSlotId sc = pool.allocate_scratch_state_slot();
        CHECK(sc != kInvalidStateSlot && sc != live_slot);
        CHECK(pool.release_scratch_state_slot(sc));
        CHECK(!pool.release_scratch_state_slot(sc)); // double-release rejected

        CHECK(pool.destroy_session(s1));
        CHECK(pool.evict_lru_pages(8) >= 1);
        CHECK(pool.stats().used_pages == 0 && pool.stats().used_state_slots == 0);
        assert_pool_invariants(pool);
    }

    // 6. Anti-starvation fairness: oversubscribed decodes, 512K prefill vs 128-tok chat, mutual starvation,
    //    and MTP depth > max_batched_tokens clamp (no livelock).
    {
        // 6a. 12 decodes competing for max_batch_size=4: every decode progresses smoothly.
        SchedulerConfig dcfg;
        dcfg.max_batched_tokens = 64;
        dcfg.max_batch_size = 4;
        dcfg.decode_starvation_steps = 2;
        Scheduler dsched(dcfg);
        for (uint64_t id = 1; id <= 12; ++id) {
            CHECK(dsched.enqueue(id, id, make_tokens(8, static_cast<int32_t>(id)), 6, 8) ==
                  ScheduleStatus::Ok);
        }
        std::unordered_map<uint64_t, size_t> runs;
        for (size_t step = 0; step < 30 && !dsched.empty(); ++step) {
            const auto out = dsched.schedule_step();
            CHECK(out.decode_batch_size <= 4);
            for (const auto& item : out.items) {
                ++runs[item.request_id];
                CHECK(dsched.on_step_complete(item.request_id, item.num_tokens, 1));
            }
            assert_sched_invariants(dsched);
        }
        CHECK(dsched.empty());
        CHECK(dsched.stats().total_completed == 12);
        for (uint64_t id = 1; id <= 12; ++id) {
            CHECK(runs[id] == 6);
        }

        // 6b. 512K long chunked prefill + 128-tok interactive chat prefill + active decode.
        SchedulerConfig lcfg;
        lcfg.max_batched_tokens = 8192;
        lcfg.max_batch_size = 8;
        lcfg.max_prefill_chunk = 8192;
        lcfg.prefill_starvation_steps = 4;
        lcfg.decode_starvation_steps = 2;
        Scheduler lsched(lcfg);
        CHECK(lsched.enqueue(1, 1, make_tokens(64, 1), 100, 64) == ScheduleStatus::Ok);      // interactive decode
        CHECK(lsched.enqueue(2, 2, make_tokens(524288, 2), 4, 0) == ScheduleStatus::Ok);     // 512K prefill
        CHECK(lsched.enqueue(3, 3, make_tokens(128, 3), 4, 0) == ScheduleStatus::Ok);        // 128-tok chat
        size_t chat_prefill_done_step = 0;
        for (size_t step = 1; step <= 10; ++step) {
            const auto out = lsched.schedule_step();
            // Active decode MUST run every single step (zero stalls!).
            bool saw_decode_1 = false;
            for (const auto& item : out.items) {
                if (item.request_id == 1) saw_decode_1 = true;
                if (item.request_id == 3 && item.is_prefill && item.is_last_prefill_chunk) {
                    chat_prefill_done_step = step;
                }
                CHECK(lsched.on_step_complete(item.request_id, item.num_tokens, item.is_prefill ? 0 : 1));
            }
            CHECK(saw_decode_1);
            assert_sched_invariants(lsched);
        }
        // Short 128-tok chat prefill MUST finish by step 2 (not trapped behind 64 chunks of 512K!).
        CHECK(chat_prefill_done_step >= 1 && chat_prefill_done_step <= 2);

        // 6c. Mutual starvation deadlock breaker (max_batch_size=1, threshold=1, 2 decodes + 2 prefills).
        SchedulerConfig mcfg;
        mcfg.max_batched_tokens = 4;
        mcfg.max_batch_size = 1;
        mcfg.max_prefill_chunk = 4;
        mcfg.prefill_starvation_steps = 1;
        mcfg.decode_starvation_steps = 1;
        mcfg.mtp_depth = 3;
        Scheduler msched(mcfg);
        CHECK(msched.enqueue(1, 1, make_tokens(8, 1), 3, 8) == ScheduleStatus::Ok);
        CHECK(msched.enqueue(2, 2, make_tokens(8, 2), 3, 8) == ScheduleStatus::Ok);
        CHECK(msched.enqueue(3, 3, make_tokens(8, 3), 2, 0) == ScheduleStatus::Ok);
        CHECK(msched.enqueue(4, 4, make_tokens(8, 4), 2, 0) == ScheduleStatus::Ok);
        size_t msteps = 0;
        while (!msched.empty() && msteps < 100) {
            const auto out = msched.schedule_step();
            CHECK(out.items.size() == 1);
            const auto& it = out.items[0];
            CHECK(msched.on_step_complete(it.request_id, it.num_tokens, it.is_prefill ? 0 : 1));
            assert_sched_invariants(msched);
            ++msteps;
        }
        CHECK(msched.empty());
        CHECK(msched.stats().total_completed == 4);

        // 6d. Small max_batched_tokens=2 with mtp_depth=5 never livelocks.
        SchedulerConfig tcfg;
        tcfg.max_batched_tokens = 2;
        tcfg.max_batch_size = 2;
        tcfg.mtp_depth = 5;
        Scheduler tsched(tcfg);
        CHECK(tsched.enqueue(1, 1, make_tokens(8, 1), 3, 8, 5) == ScheduleStatus::Ok);
        for (size_t s = 0; s < 3; ++s) {
            const auto out = tsched.schedule_step();
            CHECK(out.items.size() == 1);
            CHECK(out.items[0].num_tokens <= 2);
            CHECK(tsched.on_step_complete(1, out.items[0].num_tokens, 1));
        }
        CHECK(tsched.empty());
        assert_sched_invariants(tsched);
    }

    // 7. MTP partial-accept page-boundary rollbacks (straddling 2112 boundary with depth 4).
    {
        SessionPool pool(SessionPoolConfig{
            .max_pages = 8,
            .max_state_slots = 8,
            .page_tokens = 2112,
            .config_hash = 0xAA79,
            .enable_checkpoints = true,
        });
        const SessionId sid = pool.create_session(0xAA79);
        auto base = make_tokens(2110, 12); // 2 tokens before 2112 boundary
        CHECK(pool.prepare_write(sid, 2110).has_value());
        CHECK(pool.commit_tokens(sid, base));
        CHECK(pool.save_checkpoint(sid));

        MtpController mtp(4);
        mtp.reset(2110);
        CHECK(mtp.begin_draft());
        for (int i = 0; i < 4; ++i) {
            const StateSlotId sc = pool.allocate_scratch_state_slot();
            CHECK(sc != kInvalidStateSlot);
            CHECK(mtp.push_draft_token(500 + i, sc));
        }
        CHECK(mtp.begin_verify());
        // Pre-allocate across boundary 2110 -> 2115 (allocates page 1).
        CHECK(pool.prepare_write(sid, 2115).has_value());
        CHECK(pool.inspect_session(sid)->page_count == 2);
        // Partial accept: accept 1 draft (pos 2110) + correction (pos 2111) -> exact boundary 2112!
        auto vr = mtp.resolve_verify_count(1, 999);
        CHECK(vr.has_value() && vr->needs_rollback && vr->new_committed_pos == 2112);
        CHECK(pool.commit_tokens(sid, vr->committed_tokens));
        // Trim excess page 1 via same-pos rollback!
        CHECK(pool.rollback(sid, 2112));
        CHECK(pool.inspect_session(sid)->page_count == 1);
        CHECK(pool.stats().prefix_entries == 1); // page 0 completed at exact 2112!
        for (StateSlotId sc : vr->accepted_state_slots) CHECK(pool.release_scratch_state_slot(sc));
        for (StateSlotId sc : vr->discarded_state_slots) CHECK(pool.release_scratch_state_slot(sc));
        CHECK(pool.destroy_session(sid));
        CHECK(pool.evict_lru_pages(8) >= 1);
        CHECK(pool.stats().used_pages == 0 && pool.stats().used_state_slots == 0);
        assert_pool_invariants(pool);
    }

}

void test_10000_step_stateful_fuzz_soak() {
    // -------------------------------------------------------------------------
    // 第一部分：10,000 步随机有状态模糊与长时间稳定性压力测试，
    // 组合 SessionPool + Scheduler + MtpController 在高资源压力下运行，
    // 并在每一步后断言完整资源守恒、影子 token 校验、前缀精确性与无饿死。
    // -------------------------------------------------------------------------
    constexpr size_t kSteps = 10000;
    constexpr size_t kPageTokens = 32;
    constexpr size_t kMaxPages = 96;
    constexpr size_t kMaxStateSlots = 24;
    constexpr uint64_t kCfgA = 0xA11CE;
    constexpr uint64_t kCfgB = 0xB0B00;

    SessionPool pool(SessionPoolConfig{
        .max_pages = kMaxPages,
        .max_state_slots = kMaxStateSlots,
        .page_tokens = kPageTokens,
        .max_seq_len = 4096,
        .config_hash = kCfgA,
        .enable_prefix_cache = true,
        .enable_resident_tail = true,
        .enable_checkpoints = true,
        .checkpoint_interval = 96,
    });

    SchedulerConfig scfg;
    scfg.max_batched_tokens = 256;
    scfg.max_batch_size = 8;
    scfg.max_prefill_chunk = 96;
    scfg.max_seq_len = 4096;
    scfg.prefill_starvation_steps = 4;
    scfg.decode_starvation_steps = 3;
    scfg.mtp_depth = 4;
    Scheduler sched(scfg);

    std::mt19937_64 rng(0x20261224ULL);
    auto rand_range = [&](size_t lo, size_t hi) -> size_t {
        return lo + static_cast<size_t>(rng() % (hi - lo + 1));
    };

    // Shared prefix templates to drive frequent ExactResidentTail, CheckpointStateHit,
    // AlignedPrefixHit, and prefix misses across two config_hashes.
    std::vector<std::vector<int32_t>> prefix_templates;
    for (int t = 0; t < 8; ++t) {
        prefix_templates.push_back(make_tokens(512, 1000 + t * 37));
    }

    struct ActiveReqMeta {
        uint64_t req_id = 0;
        SessionId sid = kInvalidSession;
        uint64_t cfg_hash = kCfgA;
        std::vector<int32_t> prompt;
        size_t max_new = 0;
        size_t prefill_committed = 0;
        size_t gen_committed = 0;
        size_t steps_without_progress = 0;
        std::vector<StateSlotId> live_scratch;
    };

    // Shadow ground-truth oracle for every session still alive in pool.
    std::unordered_map<SessionId, std::vector<int32_t>> oracle_tokens;
    std::unordered_map<uint64_t, ActiveReqMeta> active_reqs;
    std::vector<uint64_t> active_req_ids;
    std::vector<SessionId> idle_sids;
    std::vector<StateSlotId> floating_scratch;

    uint64_t next_req_id = 1;
    std::vector<uint64_t> recyclable_req_ids;

    size_t stat_enqueued = 0;
    size_t stat_completed = 0;
    size_t stat_cancelled = 0;
    size_t stat_preempted = 0;
    size_t stat_forks = 0;
    size_t stat_rollbacks = 0;
    size_t stat_oom_rejects = 0;
    size_t stat_mtp_steps = 0;
    size_t stat_prefix_hits = 0;
    size_t max_observed_wait = 0;

    auto prune_evicted_oracle = [&]() {
        for (auto it = oracle_tokens.begin(); it != oracle_tokens.end();) {
            if (!pool.has_session(it->first)) {
                it = oracle_tokens.erase(it);
            } else {
                ++it;
            }
        }
        idle_sids.erase(
            std::remove_if(idle_sids.begin(), idle_sids.end(),
                           [&](SessionId sid) { return !pool.has_session(sid); }),
            idle_sids.end());
    };

    auto release_req_scratch = [&](ActiveReqMeta& meta) {
        for (StateSlotId sc : meta.live_scratch) {
            CHECK(pool.release_scratch_state_slot(sc));
        }
        meta.live_scratch.clear();
    };

    auto remove_active_req = [&](uint64_t rid) {
        auto it = active_reqs.find(rid);
        if (it != active_reqs.end()) {
            release_req_scratch(it->second);
            active_reqs.erase(it);
        }
        active_req_ids.erase(std::remove(active_req_ids.begin(), active_req_ids.end(), rid),
                             active_req_ids.end());
        if (recyclable_req_ids.size() < 64) {
            recyclable_req_ids.push_back(rid);
        }
    };

    auto build_prompt = [&]() -> std::pair<std::vector<int32_t>, uint64_t> {
        const uint64_t cfg_h = (rng() % 5 == 0) ? kCfgB : kCfgA;
        const size_t cls = rng() % 10;
        size_t len = 32;
        if (cls < 3) {
            len = rand_range(4, 64); // short interactive chat
        } else if (cls < 6) {
            // Exact page / boundary lengths
            static constexpr size_t kBounds[] = {31, 32, 33, 63, 64, 65, 95, 96, 97, 128};
            len = kBounds[rng() % (sizeof(kBounds) / sizeof(kBounds[0]))];
        } else if (cls < 9) {
            len = rand_range(128, 384); // multi-page chunked prefill
        } else {
            len = rand_range(kMaxPages * kPageTokens + 1, kMaxPages * kPageTokens + 256); // oversized!
        }

        std::vector<int32_t> prompt;
        prompt.reserve(len);
        if (rng() % 3 != 0 && len <= 512) {
            const auto& tmpl = prefix_templates[rng() % prefix_templates.size()];
            const size_t min_shared = std::min<size_t>(16, len);
            const size_t shared = std::min(len, rand_range(min_shared, len));
            prompt.insert(prompt.end(), tmpl.begin(), tmpl.begin() + static_cast<ptrdiff_t>(shared));
        }
        while (prompt.size() < len) {
            prompt.push_back(static_cast<int32_t>(rng() & 0x3FFFFULL));
        }
        return {std::move(prompt), cfg_h};
    };

    auto verify_all = [&]() {
        assert_pool_invariants(pool);
        assert_sched_invariants(sched);
        prune_evicted_oracle();

        const auto st = pool.stats();
        CHECK(st.used_pages + st.free_pages == st.max_pages);
        CHECK(st.used_state_slots + st.free_state_slots == st.max_state_slots);

        // Verify shadow oracle matches pool token state for every active request session.
        for (const auto& [rid, meta] : active_reqs) {
            (void)rid;
            CHECK(pool.has_session(meta.sid));
            const auto view = pool.inspect_session(meta.sid);
            CHECK(view.has_value() && view->active);
            const auto actual = pool.session_tokens(meta.sid);
            CHECK(actual == oracle_tokens.at(meta.sid));
        }
    };

    ScheduleOutput step_out;
    step_out.items.reserve(16);

    for (size_t step = 0; step < kSteps; ++step) {
        // 1. Random arrivals (including max_tokens==0, oversized prompts, prefix reuse, ID reuse).
        const size_t arrivals = (active_reqs.size() < 12) ? rand_range(0, 2) : (rng() % 5 == 0 ? 1 : 0);
        for (size_t a = 0; a < arrivals; ++a) {
            auto [prompt, cfg_h] = build_prompt();
            const size_t max_new = (rng() % 10 == 0) ? 0 : rand_range(1, 20);
            const size_t mtp_d = rand_range(0, 4);

            SessionId preferred = kInvalidSession;
            if (!idle_sids.empty() && rng() % 2 == 0) {
                preferred = idle_sids[rng() % idle_sids.size()];
            }
            const auto match = pool.lookup_prefix(prompt, cfg_h, preferred);
            // Prefix-match exactness assertion!
            if (match.kind != PrefixMatchKind::Miss) {
                CHECK(match.matched_tokens > 0 && match.matched_tokens <= prompt.size());
                CHECK(match.matched_tokens + match.recompute_tokens == prompt.size());
                if (match.kind == PrefixMatchKind::ExactResidentTail ||
                    match.kind == PrefixMatchKind::CheckpointStateHit) {
                    CHECK(pool.has_session(match.source_session));
                    const auto src_toks = pool.session_tokens(match.source_session);
                    CHECK(src_toks.size() >= match.matched_tokens);
                    CHECK(std::equal(src_toks.begin(),
                                     src_toks.begin() + static_cast<ptrdiff_t>(match.matched_tokens),
                                     prompt.begin()));
                }
                ++stat_prefix_hits;
            }

            const SessionId sid = pool.create_session(cfg_h);
            CHECK(sid != kInvalidSession);
            pool.set_active(sid, true);
            oracle_tokens[sid] = {};

            size_t precomputed = 0;
            // Attach state-bearing hits (or aligned hits if we replay from 0/start).
            if (match.kind == PrefixMatchKind::ExactResidentTail ||
                match.kind == PrefixMatchKind::CheckpointStateHit) {
                std::string aerr;
                CHECK(pool.attach_prefix(sid, match, prompt, &aerr));
                precomputed = match.matched_tokens;
                oracle_tokens[sid].assign(prompt.begin(),
                                          prompt.begin() + static_cast<ptrdiff_t>(precomputed));
            } else if (match.kind == PrefixMatchKind::AlignedPrefixHit && rng() % 3 == 0) {
                // Exercise AlignedPrefixHit attach & teardown cleanly too.
                std::string aerr;
                CHECK(pool.attach_prefix(sid, match, prompt, &aerr));
                precomputed = match.matched_tokens;
                oracle_tokens[sid].assign(prompt.begin(),
                                          prompt.begin() + static_cast<ptrdiff_t>(precomputed));
            }

            // 准备写入初始分块（30% 请求直接尝试整段提示词，以测试超限内存耗尽场景）。
            const size_t initial_write_end =
                (rng() % 3 == 0)
                    ? prompt.size()
                    : std::min(prompt.size(), precomputed + std::min<size_t>(scfg.max_prefill_chunk, prompt.size() - precomputed));
            std::string perr;
            auto wp = pool.prepare_write(sid, std::max(initial_write_end, precomputed), &perr);
            if (!wp.has_value()) {
                ++stat_oom_rejects;
                CHECK(pool.destroy_session(sid));
                oracle_tokens.erase(sid);
                continue;
            }

            uint64_t rid = 0;
            if (!recyclable_req_ids.empty() && rng() % 2 == 0) {
                rid = recyclable_req_ids.back();
                recyclable_req_ids.pop_back();
            } else {
                rid = next_req_id++;
            }

            const ScheduleStatus st = sched.enqueue(rid, sid, prompt, max_new, precomputed, mtp_d);
            if (st != ScheduleStatus::Ok) {
                CHECK(pool.destroy_session(sid));
                oracle_tokens.erase(sid);
                continue;
            }
            ++stat_enqueued;

            if (max_new == 0 && precomputed == prompt.size()) {
                // Completed immediately in enqueue!
                ++stat_completed;
                pool.set_active(sid, false);
                idle_sids.push_back(sid);
                continue;
            }

            ActiveReqMeta meta;
            meta.req_id = rid;
            meta.sid = sid;
            meta.cfg_hash = cfg_h;
            meta.prompt = std::move(prompt);
            meta.max_new = max_new;
            meta.prefill_committed = precomputed;
            active_reqs.emplace(rid, std::move(meta));
            active_req_ids.push_back(rid);
        }

        // 2. 随机异常故障注入操作：写时复制分叉、手动检查点、显式回滚、
        //    预填充/逐词生成中途取消、抢占、LRU 回收、临时草稿槽位。
        const size_t chaos = rng() % 20;
        if (chaos == 0 && !idle_sids.empty()) {
            prune_evicted_oracle();
            if (!idle_sids.empty()) {
                const SessionId parent = idle_sids[rng() % idle_sids.size()];
                const SessionId child = pool.fork_session(parent);
                if (child != kInvalidSession) {
                    oracle_tokens[child] = oracle_tokens.at(parent);
                    idle_sids.push_back(child);
                    ++stat_forks;
                }
            }
        } else if (chaos == 1 && !active_req_ids.empty()) {
            // Sudden mid-prefill or mid-decode cancellation!
            const uint64_t rid = active_req_ids[rng() % active_req_ids.size()];
            auto& meta = active_reqs.at(rid);
            const SessionId sid = meta.sid;
            auto disc = sched.cancel(rid);
            for (StateSlotId sc : disc) {
                auto it = std::find(meta.live_scratch.begin(), meta.live_scratch.end(), sc);
                if (it != meta.live_scratch.end()) {
                    meta.live_scratch.erase(it);
                    CHECK(pool.release_scratch_state_slot(sc));
                }
            }
            const bool keep_tail = (rng() % 2 == 0);
            CHECK(pool.cancel_session(sid, keep_tail));
            if (keep_tail) {
                idle_sids.push_back(sid);
            } else {
                oracle_tokens.erase(sid);
            }
            remove_active_req(rid);
            ++stat_cancelled;
        } else if (chaos == 2 && !active_req_ids.empty()) {
            // Preempt an active request and free/idle its session.
            const uint64_t rid = active_req_ids[rng() % active_req_ids.size()];
            auto& meta = active_reqs.at(rid);
            const SessionId sid = meta.sid;
            auto disc = sched.preempt(rid);
            for (StateSlotId sc : disc) {
                auto it = std::find(meta.live_scratch.begin(), meta.live_scratch.end(), sc);
                if (it != meta.live_scratch.end()) {
                    meta.live_scratch.erase(it);
                    CHECK(pool.release_scratch_state_slot(sc));
                }
            }
            CHECK(pool.set_active(sid, false));
            idle_sids.push_back(sid);
            remove_active_req(rid);
            ++stat_preempted;
        } else if (chaos == 3 && !idle_sids.empty()) {
            // Rollback an idle session to a random interior, exact page boundary, or 0 position.
            prune_evicted_oracle();
            if (!idle_sids.empty()) {
                const SessionId sid = idle_sids[rng() % idle_sids.size()];
                const auto view = pool.inspect_session(sid);
                if (view.has_value()) {
                    size_t target = 0;
                    if (view->committed_pos > 0) {
                        const size_t mode = rng() % 4;
                        if (mode == 0) target = 0;
                        else if (mode == 1) target = view->committed_pos;
                        else if (mode == 2) target = (view->committed_pos / kPageTokens) * kPageTokens;
                        else target = rand_range(0, view->committed_pos);
                    }
                    CHECK(pool.rollback(sid, target));
                    oracle_tokens[sid].resize(target);
                    ++stat_rollbacks;
                }
            }
        } else if (chaos == 4) {
            pool.evict_lru_pages(rand_range(1, 8));
            pool.evict_lru_states(rand_range(1, 3));
        } else if (chaos == 5) {
            // Allocate or release floating scratch slot (tests exact scratch accounting).
            if (floating_scratch.size() < 2 && rng() % 2 == 0) {
                const StateSlotId sc = pool.allocate_scratch_state_slot();
                if (sc != kInvalidStateSlot) floating_scratch.push_back(sc);
            } else if (!floating_scratch.empty()) {
                CHECK(pool.release_scratch_state_slot(floating_scratch.back()));
                floating_scratch.pop_back();
            }
        } else if (chaos == 6 && !idle_sids.empty()) {
            prune_evicted_oracle();
            if (!idle_sids.empty()) {
                const SessionId sid = idle_sids[rng() % idle_sids.size()];
                pool.save_checkpoint(sid); // may return false if state_valid==false; always safe
            }
        }

        // 3. Run one continuous-batching scheduler step!
        sched.schedule_step(step_out);
        CHECK(step_out.total_scheduled_tokens <= scfg.max_batched_tokens);
        CHECK(step_out.items.size() <= scfg.max_batch_size);

        std::set<uint64_t> scheduled_rids;
        for (const auto& item : step_out.items) {
            scheduled_rids.insert(item.request_id);
            auto it = active_reqs.find(item.request_id);
            CHECK(it != active_reqs.end());
            ActiveReqMeta& meta = it->second;
            meta.steps_without_progress = 0;

            if (item.is_prefill) {
                const size_t target_end = item.start_pos + item.num_tokens;
                std::string perr;
                auto wp = pool.prepare_write(meta.sid, target_end, &perr);
                if (!wp.has_value()) {
                    // 预填充中途内存耗尽：干净取消并回收资源！
                    ++stat_oom_rejects;
                    sched.cancel(item.request_id);
                    CHECK(pool.cancel_session(meta.sid, /*keep_resident_tail=*/false));
                    oracle_tokens.erase(meta.sid);
                    remove_active_req(item.request_id);
                    ++stat_cancelled;
                    continue;
                }
                const std::span<const int32_t> chunk(meta.prompt.data() + item.start_pos, item.num_tokens);
                std::string cerr;
                CHECK(pool.commit_tokens(meta.sid, chunk, std::nullopt, &cerr));
                auto& ot = oracle_tokens.at(meta.sid);
                ot.insert(ot.end(), chunk.begin(), chunk.end());
                meta.prefill_committed += item.num_tokens;

                const bool finish_now = (meta.max_new == 0 && item.is_last_prefill_chunk);
                CHECK(sched.on_step_complete(item.request_id, item.num_tokens, 0, finish_now));
                if (finish_now) {
                    ++stat_completed;
                    CHECK(pool.set_active(meta.sid, false));
                    idle_sids.push_back(meta.sid);
                    remove_active_req(item.request_id);
                }
            } else {
                SchedulerRequest* req = sched.find_request(item.request_id);
                CHECK(req != nullptr);
                const size_t cur_pos = oracle_tokens.at(meta.sid).size();
                size_t committed_n = 1;
                std::vector<int32_t> emit_tokens;

                // Exercise MTP draft -> verify -> partial-accept/rollback with real scratch slots!
                if (item.mtp_draft_count > 0 && rng() % 2 == 0) {
                    req->mtp.reset(cur_pos);
                    CHECK(req->mtp.begin_draft());
                    size_t pushed = 0;
                    for (size_t d = 0; d < item.mtp_draft_count; ++d) {
                        StateSlotId sc = pool.allocate_scratch_state_slot();
                        if (sc != kInvalidStateSlot) {
                            meta.live_scratch.push_back(sc);
                        }
                        if (req->mtp.push_draft_token(static_cast<int32_t>(70000 + d + step), sc)) {
                            ++pushed;
                        } else if (sc != kInvalidStateSlot) {
                            meta.live_scratch.pop_back();
                            CHECK(pool.release_scratch_state_slot(sc));
                        }
                    }
                    if (pushed > 0) {
                        CHECK(req->mtp.begin_verify());
                        const size_t accepted = rand_range(0, pushed);
                        auto vr = req->mtp.resolve_verify_count(
                            accepted, static_cast<int32_t>(80000 + step));
                        CHECK(vr.has_value());
                        ++stat_mtp_steps;
                        // Release all draft scratch slots (accepted + discarded).
                        for (StateSlotId sc : vr->accepted_state_slots) {
                            auto sit = std::find(meta.live_scratch.begin(), meta.live_scratch.end(), sc);
                            CHECK(sit != meta.live_scratch.end());
                            meta.live_scratch.erase(sit);
                            CHECK(pool.release_scratch_state_slot(sc));
                        }
                        for (StateSlotId sc : vr->discarded_state_slots) {
                            auto sit = std::find(meta.live_scratch.begin(), meta.live_scratch.end(), sc);
                            CHECK(sit != meta.live_scratch.end());
                            meta.live_scratch.erase(sit);
                            CHECK(pool.release_scratch_state_slot(sc));
                        }
                        const size_t rem_gen = meta.max_new - meta.gen_committed;
                        committed_n = std::min(vr->committed_tokens.size(), rem_gen);
                        emit_tokens.assign(vr->committed_tokens.begin(),
                                           vr->committed_tokens.begin() + static_cast<ptrdiff_t>(committed_n));
                    }
                }
                if (emit_tokens.empty()) {
                    emit_tokens.push_back(static_cast<int32_t>(90000 + (step & 0xFFFF)));
                    committed_n = 1;
                }

                // Pre-allocate speculative horizon (up to 1 + mtp_draft_count) and trim on partial accept!
                const size_t spec_end = cur_pos + std::max(committed_n, item.num_tokens);
                std::string perr;
                auto wp = pool.prepare_write(meta.sid, std::min(spec_end, scfg.max_seq_len), &perr);
                if (!wp.has_value()) {
                    ++stat_oom_rejects;
                    sched.cancel(item.request_id);
                    CHECK(pool.cancel_session(meta.sid, /*keep_resident_tail=*/false));
                    oracle_tokens.erase(meta.sid);
                    remove_active_req(item.request_id);
                    ++stat_cancelled;
                    continue;
                }
                std::string cerr;
                CHECK(pool.commit_tokens(meta.sid, emit_tokens, std::nullopt, &cerr));
                auto& ot = oracle_tokens.at(meta.sid);
                ot.insert(ot.end(), emit_tokens.begin(), emit_tokens.end());
                meta.gen_committed += committed_n;
                if (committed_n < item.num_tokens) {
                    // Trim any unused speculative page allocated across a page boundary.
                    CHECK(pool.rollback(meta.sid, ot.size()));
                }

                const bool reached_eos = (rng() % 25 == 0);
                const bool done = reached_eos || meta.gen_committed >= meta.max_new;
                CHECK(sched.on_step_complete(item.request_id, item.num_tokens, committed_n, reached_eos));
                if (done) {
                    ++stat_completed;
                    CHECK(pool.set_active(meta.sid, false));
                    idle_sids.push_back(meta.sid);
                    remove_active_req(item.request_id);
                }
            }
        }

        // Check anti-starvation bound for every remaining active request!
        for (auto& [rid, meta] : active_reqs) {
            if (!scheduled_rids.contains(rid)) {
                ++meta.steps_without_progress;
                max_observed_wait = std::max(max_observed_wait, meta.steps_without_progress);
                // Hard anti-starvation ceiling: no active request may go unscheduled > 40 steps.
                CHECK(meta.steps_without_progress <= 40);
            }
        }

        // Full invariant verification after EVERY SINGLE STEP!
        verify_all();
    }

    // Drain all remaining active requests cleanly and verify 100% resource recovery!
    size_t drain_steps = 0;
    while (!sched.empty()) {
        CHECK(++drain_steps < 5000);
        sched.schedule_step(step_out);
        CHECK(!step_out.items.empty());
        for (const auto& item : step_out.items) {
            auto& meta = active_reqs.at(item.request_id);
            if (item.is_prefill) {
                const size_t target_end = item.start_pos + item.num_tokens;
                if (!pool.prepare_write(meta.sid, target_end).has_value()) {
                    sched.cancel(item.request_id);
                    CHECK(pool.cancel_session(meta.sid, false));
                    oracle_tokens.erase(meta.sid);
                    remove_active_req(item.request_id);
                    continue;
                }
                const std::span<const int32_t> chunk(meta.prompt.data() + item.start_pos, item.num_tokens);
                CHECK(pool.commit_tokens(meta.sid, chunk));
                auto& ot = oracle_tokens.at(meta.sid);
                ot.insert(ot.end(), chunk.begin(), chunk.end());
                const bool finish_now = (meta.max_new == 0 && item.is_last_prefill_chunk);
                CHECK(sched.on_step_complete(item.request_id, item.num_tokens, 0, finish_now));
                if (finish_now) {
                    CHECK(pool.set_active(meta.sid, false));
                    idle_sids.push_back(meta.sid);
                    remove_active_req(item.request_id);
                }
            } else {
                const size_t cur_pos = oracle_tokens.at(meta.sid).size();
                if (!pool.prepare_write(meta.sid, cur_pos + 1).has_value()) {
                    sched.cancel(item.request_id);
                    CHECK(pool.cancel_session(meta.sid, false));
                    oracle_tokens.erase(meta.sid);
                    remove_active_req(item.request_id);
                    continue;
                }
                const int32_t tok = 42;
                CHECK(pool.commit_tokens(meta.sid, std::span<const int32_t>(&tok, 1)));
                oracle_tokens.at(meta.sid).push_back(tok);
                ++meta.gen_committed;
                CHECK(sched.on_step_complete(item.request_id, item.num_tokens, 1,
                                             meta.gen_committed >= meta.max_new));
                if (meta.gen_committed >= meta.max_new) {
                    CHECK(pool.set_active(meta.sid, false));
                    idle_sids.push_back(meta.sid);
                    remove_active_req(item.request_id);
                }
            }
        }
        verify_all();
    }
    CHECK(active_reqs.empty());

    // Release floating scratch slots, destroy all idle sessions, evict prefix cache -> 100% FREE!
    for (StateSlotId sc : floating_scratch) {
        CHECK(pool.release_scratch_state_slot(sc));
    }
    floating_scratch.clear();
    prune_evicted_oracle();
    for (SessionId sid : idle_sids) {
        if (pool.has_session(sid)) {
            CHECK(pool.destroy_session(sid));
        }
    }
    idle_sids.clear();
    oracle_tokens.clear();
    pool.evict_lru_pages(kMaxPages);
    pool.evict_lru_states(kMaxStateSlots);
    assert_pool_invariants(pool);
    assert_sched_invariants(sched);

    const auto final_st = pool.stats();
    CHECK(final_st.used_pages == 0);
    CHECK(final_st.free_pages == kMaxPages);
    CHECK(final_st.cached_unreferenced_pages == 0);
    CHECK(final_st.used_state_slots == 0);
    CHECK(final_st.free_state_slots == kMaxStateSlots);
    CHECK(final_st.prefix_entries == 0);
    CHECK(final_st.active_sessions == 0 && final_st.idle_sessions == 0);

    // -------------------------------------------------------------------------
    // 第二部分：真实几何尺寸 (page_tokens=2112) 下混合 128 token 短对话与 128K-512K
    // 长上下文长时间稳定性压力测试，覆盖取消、2176 边界与内存耗尽拒绝。
    // -------------------------------------------------------------------------
    {
        constexpr size_t kRealMaxPages = 300; // fits 512K (249 pages) + chats, rejects 2x512K cleanly!
        SessionPool real_pool(SessionPoolConfig{
            .max_pages = kRealMaxPages,
            .max_state_slots = 16,
            .page_tokens = SessionGeometry::kPageTokens,
            .max_seq_len = SessionGeometry::kMaxContextTokens,
            .config_hash = 0x5120,
            .enable_prefix_cache = true,
            .enable_resident_tail = true,
            .enable_checkpoints = true,
        });
        SchedulerConfig rcfg;
        rcfg.max_batched_tokens = 8192;
        rcfg.max_batch_size = 16;
        rcfg.max_prefill_chunk = 8192;
        rcfg.prefill_starvation_steps = 4;
        rcfg.decode_starvation_steps = 2;
        Scheduler rsched(rcfg);

        auto tok_512k = make_tokens(524288, 512);
        auto tok_128k = make_tokens(131072, 128);
        auto tok_chat = make_tokens(128, 7);

        // Admit 512K prompt (249 pages) + 3 interactive 128-tok chat requests concurrently.
        const SessionId s_512k = real_pool.create_session(0x5120);
        real_pool.set_active(s_512k, true);
        CHECK(real_pool.prepare_write(s_512k, 524288).has_value());
        CHECK(rsched.enqueue(1, s_512k, tok_512k, 2, 0) == ScheduleStatus::Ok);

        std::vector<SessionId> chat_sids;
        for (uint64_t i = 0; i < 3; ++i) {
            const SessionId cs = real_pool.create_session(0x5120);
            real_pool.set_active(cs, true);
            CHECK(real_pool.prepare_write(cs, 128 + 8).has_value());
            CHECK(rsched.enqueue(10 + i, cs, tok_chat, 4, 0) == ScheduleStatus::Ok);
            chat_sids.push_back(cs);
        }

        // Second 128K prompt (63 pages) exceeds remaining capacity (249 + 3 + 63 = 315 > 300):
        // MUST fail cleanly without harming active 512K or chat sessions!
        const SessionId s_oom = real_pool.create_session(0x5120);
        std::string oom_err;
        CHECK(!real_pool.prepare_write(s_oom, 131072, &oom_err).has_value());
        CHECK(real_pool.destroy_session(s_oom));
        assert_pool_invariants(real_pool);

        // Run 10 chunked steps, verify all 3 chats finish while 512K is still mid-prefill,
        // then suddenly cancel 512K mid-prefill keeping resident tail (trims uncommitted pages!).
        size_t chats_done = 0;
        for (size_t s = 0; s < 10; ++s) {
            const auto out = rsched.schedule_step();
            for (const auto& item : out.items) {
                if (item.request_id == 1) {
                    CHECK(real_pool.commit_tokens(
                        s_512k, std::span<const int32_t>(tok_512k.data() + item.start_pos, item.num_tokens)));
                    CHECK(rsched.on_step_complete(1, item.num_tokens, 0));
                } else {
                    const size_t idx = static_cast<size_t>(item.request_id - 10);
                    if (item.is_prefill) {
                        CHECK(real_pool.commit_tokens(
                            chat_sids[idx],
                            std::span<const int32_t>(tok_chat.data() + item.start_pos, item.num_tokens)));
                        CHECK(rsched.on_step_complete(item.request_id, item.num_tokens, 0));
                    } else {
                        const int32_t tok = 99;
                        CHECK(real_pool.commit_tokens(chat_sids[idx], std::span<const int32_t>(&tok, 1)));
                        const auto* r = rsched.find_request(item.request_id);
                        const bool fin = (r != nullptr && r->generated_tokens + 1 >= r->max_new_tokens);
                        CHECK(rsched.on_step_complete(item.request_id, item.num_tokens, 1, fin));
                        if (fin) {
                            ++chats_done;
                            real_pool.set_active(chat_sids[idx], false);
                        }
                    }
                }
            }
            assert_pool_invariants(real_pool);
            assert_sched_invariants(rsched);
        }
        CHECK(chats_done == 3); // all 3 interactive chats finished cleanly during 512K prefill!

        // Suddenly cancel 512K mid-prefill: trims ~210 uncommitted pages immediately!
        rsched.cancel(1);
        CHECK(real_pool.cancel_session(s_512k, /*keep_resident_tail=*/true));
        const auto v512 = real_pool.inspect_session(s_512k);
        CHECK(v512.has_value() && v512->committed_pos > 0 && v512->committed_pos < 524288);
        CHECK(v512->page_count == (v512->committed_pos + 2111) / 2112);
        // Now 128K prompt (63 pages) fits cleanly right away!
        const SessionId s_128k = real_pool.create_session(0x5120);
        real_pool.set_active(s_128k, true);
        CHECK(real_pool.prepare_write(s_128k, 131072).has_value());
        CHECK(real_pool.commit_tokens(s_128k, tok_128k));
        // Clean teardown -> 100% resource conservation.
        CHECK(real_pool.destroy_session(s_128k));
        CHECK(real_pool.destroy_session(s_512k));
        for (SessionId cs : chat_sids) {
            if (real_pool.has_session(cs)) CHECK(real_pool.destroy_session(cs));
        }
        real_pool.evict_lru_pages(kRealMaxPages);
        assert_pool_invariants(real_pool);
        assert_sched_invariants(rsched);
        CHECK(real_pool.stats().used_pages == 0 && real_pool.stats().free_pages == kRealMaxPages);
        CHECK(real_pool.stats().used_state_slots == 0 && real_pool.stats().free_state_slots == 16);
    }

    std::cout << "  [fuzz-10k] steps=" << kSteps
              << " enqueued=" << stat_enqueued
              << " completed=" << stat_completed
              << " cancelled=" << stat_cancelled
              << " preempted=" << stat_preempted
              << " forks=" << stat_forks
              << " rollbacks=" << stat_rollbacks
              << " mtp_steps=" << stat_mtp_steps
              << " prefix_hits=" << stat_prefix_hits
              << " oom_rejects=" << stat_oom_rejects
              << " max_wait=" << max_observed_wait << "\n";
}

void test_production_sla_priority_backpressure_and_telemetry() {
    // 1. Default values for SchedulerConfig & enqueue().
    {
        const SchedulerConfig def{};
        CHECK(def.max_queued_requests == 0);
        CHECK(def.priority_aging_steps == 4);
        CHECK(def.max_aging_deadline_steps == 0);

        Scheduler sched(def);
        CHECK(!sched.is_queue_full());
        CHECK(sched.queued_requests() == 0);
        CHECK(sched.enqueue(1, 1, make_tokens(16, 1), 4, 16) == ScheduleStatus::Ok);
        const SchedulerRequest* r = sched.find_request(1);
        CHECK(r != nullptr);
        CHECK(r->priority == RequestPriority::Normal);
        CHECK(r->deadline_steps == 0);
        assert_sched_invariants(sched);
    }

    // 2. Per-request priority ordering in decode & prefill queues (Critical > Interactive > Normal > Batch).
    {
        SchedulerConfig cfg;
        cfg.max_batched_tokens = 8192;
        cfg.max_batch_size = 2;
        cfg.max_prefill_chunk = 8192;
        cfg.priority_aging_steps = 4;
        cfg.max_aging_deadline_steps = 8;
        Scheduler sched(cfg);

        // Enqueue decodes in reverse priority order.
        CHECK(sched.enqueue(1, 1, make_tokens(16, 1), 3, 16, std::nullopt, RequestPriority::Batch) ==
              ScheduleStatus::Ok);
        CHECK(sched.enqueue(2, 2, make_tokens(16, 2), 3, 16, std::nullopt, RequestPriority::Normal) ==
              ScheduleStatus::Ok);
        CHECK(sched.enqueue(3, 3, make_tokens(16, 3), 3, 16, std::nullopt, RequestPriority::Interactive) ==
              ScheduleStatus::Ok);
        CHECK(sched.enqueue(4, 4, make_tokens(16, 4), 3, 16, std::nullopt, RequestPriority::Critical) ==
              ScheduleStatus::Ok);

        const auto s1 = sched.schedule_step();
        CHECK(s1.items.size() == 2);
        CHECK(s1.items[0].request_id == 4 && s1.items[0].priority == RequestPriority::Critical);
        CHECK(s1.items[1].request_id == 3 && s1.items[1].priority == RequestPriority::Interactive);
        CHECK(!s1.deadline_aging_triggered);
        assert_sched_invariants(sched);

        // Same priority ordering in prefill queue.
        Scheduler psched(cfg);
        CHECK(psched.enqueue(10, 10, make_tokens(4096, 10), 2, 0, std::nullopt, RequestPriority::Batch) ==
              ScheduleStatus::Ok);
        CHECK(psched.enqueue(11, 11, make_tokens(4096, 11), 2, 0, std::nullopt, RequestPriority::Normal) ==
              ScheduleStatus::Ok);
        CHECK(psched.enqueue(12, 12, make_tokens(128, 12), 2, 0, std::nullopt, RequestPriority::Interactive) ==
              ScheduleStatus::Ok);
        CHECK(psched.enqueue(13, 13, make_tokens(128, 13), 2, 0, std::nullopt, RequestPriority::Critical) ==
              ScheduleStatus::Ok);

        const auto p1 = psched.schedule_step();
        CHECK(p1.items.size() == 2);
        CHECK(p1.items[0].request_id == 13 && p1.items[0].priority == RequestPriority::Critical);
        CHECK(p1.items[1].request_id == 12 && p1.items[1].priority == RequestPriority::Interactive);
        assert_sched_invariants(psched);
    }

    // 3. Hard anti-starvation deadline aging under continuous Critical flood (priority_aging_steps=0).
    {
        SchedulerConfig cfg;
        cfg.max_batched_tokens = 64;
        cfg.max_batch_size = 1;
        cfg.decode_starvation_steps = 4;
        cfg.prefill_starvation_steps = 8;
        cfg.priority_aging_steps = 0; // disable gradual boost; test hard deadline strictly
        cfg.max_aging_deadline_steps = 5;
        Scheduler sched(cfg);

        CHECK(sched.enqueue(1, 1, make_tokens(8, 1), 2, 8, std::nullopt, RequestPriority::Batch) ==
              ScheduleStatus::Ok);
        uint64_t crit_id = 100;
        bool batch_aged_scheduled = false;
        size_t batch_first_run_step = 0;
        for (size_t step = 1; step <= 8; ++step) {
            // Keep injecting a fresh Critical decode every step to attempt starving Batch.
            CHECK(sched.enqueue(crit_id, crit_id, make_tokens(8, static_cast<int32_t>(crit_id)),
                                1, 8, std::nullopt, RequestPriority::Critical) ==
                  ScheduleStatus::Ok);
            ++crit_id;
            const auto out = sched.schedule_step();
            CHECK(out.items.size() == 1);
            if (out.items[0].request_id == 1) {
                batch_aged_scheduled = true;
                batch_first_run_step = step;
                CHECK(out.items[0].deadline_aged);
                CHECK(out.deadline_aging_triggered);
                CHECK(sched.on_step_complete(1, 1, 1, false));
                break;
            }
            CHECK(sched.on_step_complete(out.items[0].request_id, 1, 1, true));
            assert_sched_invariants(sched);
        }
        CHECK(batch_aged_scheduled);
        CHECK(batch_first_run_step == 6); // waited steps 1..5 -> deadline==5 triggered on step 6!
        CHECK(sched.stats().deadline_aging_promotions == 1);
        assert_sched_invariants(sched);
    }

    // 4. Gradual priority aging + per-request custom deadline_steps override on prefill.
    {
        SchedulerConfig cfg;
        cfg.max_batched_tokens = 64;
        cfg.max_batch_size = 1;
        cfg.priority_aging_steps = 2;      // +1 tier every 2 stall steps
        cfg.max_aging_deadline_steps = 12; // hard deadline far away
        Scheduler sched(cfg);

        CHECK(sched.enqueue(1, 1, make_tokens(8, 1), 2, 8, std::nullopt, RequestPriority::Batch) ==
              ScheduleStatus::Ok);
        CHECK(sched.enqueue(2, 2, make_tokens(8, 2), 10, 8, std::nullopt, RequestPriority::Interactive) ==
              ScheduleStatus::Ok);
        // Batch (-1) vs Interactive (+1): needs 2 tiers * 2 steps = 4 stalls to tie Interactive (+1),
        // then wins on step 5 via wait_steps tie-break before hard deadline 12!
        size_t batch_step = 0;
        for (size_t step = 1; step <= 6; ++step) {
            const auto out = sched.schedule_step();
            CHECK(out.items.size() == 1);
            if (out.items[0].request_id == 1) {
                batch_step = step;
                CHECK(!out.items[0].deadline_aged); // promoted via gradual aging before hard deadline
                break;
            }
            CHECK(sched.on_step_complete(2, 1, 1, false));
        }
        CHECK(batch_step == 5);
        assert_sched_invariants(sched);

        // Per-request custom deadline_steps=2 on Interactive prefill overrides busy Batch decodes on step 3.
        SchedulerConfig pcfg;
        pcfg.max_batched_tokens = 64;
        pcfg.max_batch_size = 2;
        pcfg.prefill_starvation_steps = 10;
        pcfg.decode_starvation_steps = 10;
        Scheduler psched(pcfg);
        CHECK(psched.enqueue(1, 1, make_tokens(8, 1), 10, 8, std::nullopt, RequestPriority::Batch) ==
              ScheduleStatus::Ok);
        CHECK(psched.enqueue(2, 2, make_tokens(8, 2), 10, 8, std::nullopt, RequestPriority::Batch) ==
              ScheduleStatus::Ok);
        CHECK(psched.enqueue(3, 3, make_tokens(16, 3), 2, 0, std::nullopt,
                             RequestPriority::Interactive, /*deadline_steps=*/2) == ScheduleStatus::Ok);
        const auto s1 = psched.schedule_step();
        CHECK(!s1.has_prefill);
        const auto s2 = psched.schedule_step();
        CHECK(!s2.has_prefill);
        const auto s3 = psched.schedule_step();
        CHECK(s3.has_prefill && s3.deadline_aging_triggered);
        CHECK(s3.items[0].request_id == 3 && s3.items[0].deadline_aged);
        CHECK(psched.stats().deadline_aging_promotions == 1);
        assert_sched_invariants(psched);
    }

    // 5. 软准入上限 max_queued_requests：排队过满时暂时拒收（返回 QueueFull，绝不静默丢弃）。
    {
        SchedulerConfig cfg;
        cfg.max_batched_tokens = 256;
        cfg.max_batch_size = 4;
        cfg.max_queued_requests = 3;
        Scheduler sched(cfg);

        CHECK(sched.enqueue(1, 1, make_tokens(16, 1), 4, 16) == ScheduleStatus::Ok);
        CHECK(sched.enqueue(2, 2, make_tokens(16, 2), 4, 16) == ScheduleStatus::Ok);
        CHECK(!sched.is_queue_full());
        CHECK(sched.enqueue(3, 3, make_tokens(16, 3), 4, 0) == ScheduleStatus::Ok);
        CHECK(sched.is_queue_full());
        CHECK(sched.queued_requests() == 3);

        // 参数校验错误优先返回，不会增加排队过满拒收计数。
        CHECK(sched.enqueue(1, 1, make_tokens(16, 1), 4, 16) == ScheduleStatus::DuplicateRequest);
        CHECK(sched.enqueue(0, 9, make_tokens(16, 9), 4, 16) == ScheduleStatus::InvalidRequest);
        CHECK(sched.stats().total_rejected_backpressure == 0);

        // 合法新请求在排队过满时应被干净拒收并返回 QueueFull（即使为 Critical 优先级）。
        CHECK(sched.enqueue(4, 4, make_tokens(16, 4), 4, 16, std::nullopt, RequestPriority::Critical) ==
              ScheduleStatus::QueueFull);
        CHECK(sched.enqueue(5, 5, make_tokens(16, 5), 0, 16) == ScheduleStatus::QueueFull);
        CHECK(sched.stats().total_rejected_backpressure == 2);
        CHECK(sched.queued_requests() == 3);
        CHECK(sched.find_request(4) == nullptr && sched.find_request(5) == nullptr);
        CHECK(sched.find_request(1) != nullptr && sched.find_request(2) != nullptr &&
              sched.find_request(3) != nullptr);
        assert_sched_invariants(sched);

        // Cancelling, preempting, or completing frees admission slots cleanly.
        sched.cancel(1);
        CHECK(!sched.is_queue_full());
        CHECK(sched.enqueue(4, 4, make_tokens(16, 4), 1, 16) == ScheduleStatus::Ok);
        CHECK(sched.is_queue_full());
        sched.preempt(2);
        CHECK(!sched.is_queue_full());
        CHECK(sched.enqueue(5, 5, make_tokens(16, 5), 1, 16) == ScheduleStatus::Ok);
        CHECK(sched.is_queue_full());
        // Complete request 4 -> opens slot again.
        const auto stp = sched.schedule_step();
        CHECK(!stp.items.empty());
        CHECK(sched.on_step_complete(4, 1, 1, true));
        CHECK(!sched.is_queue_full());
        CHECK(sched.enqueue(6, 6, make_tokens(16, 6), 1, 16) == ScheduleStatus::Ok);
        assert_sched_invariants(sched);
    }

    // 6. Detailed SessionPool telemetry: prefix_hits, prefix_misses, prefix_tokens_matched,
    //    prefix_evictions, idle_state_evictions, idle_page_evictions.
    {
        SessionPool pool(SessionPoolConfig{
            .max_pages = 4,
            .max_state_slots = 3,
            .page_tokens = 32,
            .config_hash = 0x7E1E,
            .enable_prefix_cache = true,
            .enable_resident_tail = true,
            .enable_checkpoints = true,
        });

        auto s0 = pool.stats();
        CHECK(s0.prefix_hits == 0 && s0.prefix_misses == 0 && s0.prefix_tokens_matched == 0 &&
              s0.prefix_evictions == 0 && s0.idle_state_evictions == 0 && s0.idle_page_evictions == 0);

        auto t_base = make_tokens(48, 1); // 1 full page (32) + 16 partial tail
        auto t_ext = make_tokens(16, 2);
        std::vector<int32_t> t_full = t_base;
        t_full.insert(t_full.end(), t_ext.begin(), t_ext.end()); // 64 tokens (2 full pages)

        // Miss on empty pool.
        CHECK(pool.lookup_prefix(t_full, 0x7E1E).kind == PrefixMatchKind::Miss);
        CHECK(pool.stats().prefix_misses == 1 && pool.stats().prefix_hits == 0);

        // Populate session 1 (48 tokens), checkpoint at 48, then advance to 64.
        const SessionId sid1 = pool.create_session(0x7E1E);
        CHECK(pool.prepare_write(sid1, 48).has_value());
        CHECK(pool.commit_tokens(sid1, t_base));
        CHECK(pool.save_checkpoint(sid1));

        // ExactResidentTail hit (48 tokens).
        const auto m_tail = pool.lookup_prefix(t_full, 0x7E1E, sid1);
        CHECK(m_tail.kind == PrefixMatchKind::ExactResidentTail && m_tail.matched_tokens == 48);
        CHECK(pool.stats().prefix_hits == 1 && pool.stats().resident_tail_hits == 1);
        CHECK(pool.stats().prefix_tokens_matched == 48);

        // Advance sid1 to 64 tokens; now query a divergent prompt matching the checkpoint at 48.
        CHECK(pool.prepare_write(sid1, 64).has_value());
        CHECK(pool.commit_tokens(sid1, t_ext));
        std::vector<int32_t> t_div = t_base;
        t_div.push_back(t_ext[0] ^ 0xFF);
        const auto m_ckpt = pool.lookup_prefix(t_div, 0x7E1E);
        CHECK(m_ckpt.kind == PrefixMatchKind::CheckpointStateHit && m_ckpt.matched_tokens == 48);
        CHECK(pool.stats().prefix_hits == 2 && pool.stats().checkpoint_hits == 1);
        CHECK(pool.stats().prefix_tokens_matched == 96);

        // Destroy sid1 manually (NOT an eviction!) -> full pages remain in prefix cache.
        CHECK(pool.destroy_session(sid1));
        CHECK(pool.stats().prefix_evictions == 0);
        CHECK(pool.stats().idle_page_evictions == 0);
        CHECK(pool.stats().idle_state_evictions == 0);

        // AlignedPrefixHit (64 tokens across 2 cached pages).
        const auto m_aligned = pool.lookup_prefix(t_full, 0x7E1E);
        CHECK(m_aligned.kind == PrefixMatchKind::AlignedPrefixHit && m_aligned.matched_tokens == 64);
        CHECK(pool.stats().prefix_hits == 3 && pool.stats().aligned_prefix_hits == 1);
        CHECK(pool.stats().prefix_tokens_matched == 160);
        CHECK(pool.stats().prefix_hits + pool.stats().prefix_misses ==
              pool.stats().total_prefix_lookups);

        // Explicit LRU eviction of the 2 cached prefix pages -> prefix_evictions == 2.
        CHECK(pool.evict_lru_pages(4) == 2);
        CHECK(pool.stats().prefix_evictions == 2);
        CHECK(pool.stats().lru_page_evictions == 2);
        CHECK(pool.stats().idle_page_evictions == 0);

        // Now test idle_state_evictions and idle_page_evictions (including COW shared-slot accounting).
        const SessionId idle_a = pool.create_session(0x7E1E);
        CHECK(pool.prepare_write(idle_a, 20).has_value()); // 1 unhashed page, 1 state slot
        CHECK(pool.commit_tokens(idle_a, make_tokens(20, 10)));
        const SessionId idle_fork = pool.fork_session(idle_a); // shares page & state (rc=2!)
        CHECK(idle_fork != kInvalidSession);
        CHECK(pool.set_active(idle_a, false));
        CHECK(pool.set_active(idle_fork, false));

        // Fill remaining 2 state slots with active sessions.
        const SessionId act1 = pool.create_session(0x7E1E);
        CHECK(pool.set_active(act1, true));
        CHECK(pool.prepare_write(act1, 20).has_value());
        CHECK(pool.commit_tokens(act1, make_tokens(20, 20)));

        const SessionId act2 = pool.create_session(0x7E1E);
        CHECK(pool.set_active(act2, true));
        CHECK(pool.prepare_write(act2, 20).has_value());
        CHECK(pool.commit_tokens(act2, make_tokens(20, 30)));

        // All 3 state slots now live (1 shared by idle_a+idle_fork, 1 act1, 1 act2).
        // Allocate act3 -> MUST evict BOTH idle_a and idle_fork to free that 1 shared state slot
        // and 1 shared page (exact physical count == 1 state, 1 page — zero double-counting!).
        const SessionId act3 = pool.create_session(0x7E1E);
        CHECK(pool.set_active(act3, true));
        CHECK(pool.prepare_write(act3, 20).has_value());
        CHECK(pool.commit_tokens(act3, make_tokens(20, 40)));

        const auto st_after = pool.stats();
        CHECK(!pool.has_session(idle_a) && !pool.has_session(idle_fork));
        CHECK(st_after.lru_session_evictions == 2);
        CHECK(st_after.idle_state_evictions == 1); // exact 1 physical slot reclaimed!
        CHECK(st_after.idle_page_evictions == 1);  // exact 1 physical page reclaimed!

        // Clean teardown.
        CHECK(pool.destroy_session(act1));
        CHECK(pool.destroy_session(act2));
        CHECK(pool.destroy_session(act3));
        assert_pool_invariants(pool);
    }

}

void test_50000_step_multitenant_1m_64concurrent_soak() {
    // -------------------------------------------------------------------------
    // 50,000 步生产稳定性与性能目标长时间压力测试：
    // - 4 个租户突发请求（Critical / Interactive / Normal / Batch）
    // - 64+ 并发活跃请求（达到 max_batch_size=32 的 2 倍超额）
    // - 软准入上限 max_queued_requests=72，触发排队过满暂时拒收 (QueueFull)
    // - 多个完整 100 万上下文 (1,048,576 token, 497 页) 请求（真实几何尺寸 page_tokens=2112），
    //   覆盖精确 1M 边界与预填充中途取消
    // - 全量不变量校验、无饿死、无泄漏，结束时 100% 回收全部资源。
    // -------------------------------------------------------------------------
    constexpr size_t kSteps = 50000;
    constexpr size_t kPageTokens = SessionGeometry::kPageTokens;       // 2112
    constexpr size_t kMaxSeqLen = SessionGeometry::kMaxContextTokens;  // 1,048,576
    constexpr size_t kMaxPages = 1024;                                 // 497 (1M) + 64-conc + cache
    constexpr size_t kMaxStateSlots = 96;                              // 64+ active + scratch + idle
    constexpr size_t kMaxQueued = 72;                                  // 大于 64 并发 + 排队过满暂时拒收上限

    SessionPool pool(SessionPoolConfig{
        .max_pages = kMaxPages,
        .max_state_slots = kMaxStateSlots,
        .page_tokens = kPageTokens,
        .max_seq_len = kMaxSeqLen,
        .config_hash = 0x7E00,
        .enable_prefix_cache = true,
        .enable_resident_tail = true,
        .enable_checkpoints = true,
        .checkpoint_interval = 0,
    });

    SchedulerConfig scfg;
    scfg.max_batched_tokens = 8192;
    scfg.max_batch_size = 32;
    scfg.max_prefill_chunk = 8192;
    scfg.max_seq_len = kMaxSeqLen;
    scfg.prefill_starvation_steps = 8;
    scfg.decode_starvation_steps = 4;
    scfg.mtp_depth = 3;
    scfg.max_queued_requests = kMaxQueued;
    scfg.priority_aging_steps = 4;
    scfg.max_aging_deadline_steps = 16;
    Scheduler sched(scfg);

    // Pre-build 1M-context template & per-tenant shared prefix templates once (zero per-step RNG bloat).
    const std::vector<int32_t> tmpl_1m = make_tokens(kMaxSeqLen, 1048576);
    static constexpr uint64_t kTenantCfg[4] = {0x7E00, 0x7E01, 0x7E02, 0x7E03};
    static constexpr RequestPriority kTenantPrio[4] = {
        RequestPriority::Critical,
        RequestPriority::Interactive,
        RequestPriority::Normal,
        RequestPriority::Batch,
    };
    static constexpr size_t kTenantDeadline[4] = {4, 8, 0, 0};

    std::vector<std::vector<int32_t>> tenant_prefixes(4);
    for (size_t t = 0; t < 4; ++t) {
        tenant_prefixes[t] = make_tokens(kPageTokens * 2 + 256, static_cast<int32_t>(5000 + t * 97));
    }

    // Verify 1M + 1 token is strictly rejected with ExceedsMaxLength.
    CHECK(sched.enqueue(99999999ULL, 1, tmpl_1m, 1, 0, std::nullopt, RequestPriority::Batch) ==
          ScheduleStatus::ExceedsMaxLength);

    std::mt19937_64 rng(0x50000A11CEULL);
    auto rand_range = [&](size_t lo, size_t hi) -> size_t {
        return lo + static_cast<size_t>(rng() % (hi - lo + 1));
    };

    struct SoakReq {
        uint64_t req_id = 0;
        SessionId sid = kInvalidSession;
        size_t tenant = 0;
        bool is_1m = false;
        bool cancel_1m_mid = false;
        size_t prompt_len = 0;
        size_t max_new = 0;
        size_t committed_len = 0;
        size_t gen_committed = 0;
        size_t steps_without_progress = 0;
        // For non-1M requests store prompt; 1M requests reference tmpl_1m directly.
        std::vector<int32_t> prompt;
        std::vector<StateSlotId> live_scratch;
    };

    std::unordered_map<uint64_t, SoakReq> active_reqs;
    std::vector<uint64_t> active_ids;
    std::vector<SessionId> idle_sids;
    std::vector<StateSlotId> floating_scratch;
    uint64_t next_req_id = 1;
    uint64_t active_1m_req_id = 0;
    size_t next_1m_wave = 0;
    static constexpr size_t k1MWaveSteps[] = {500, 8000, 16000, 24000, 32000, 40000};
    constexpr size_t kNum1MWaves = sizeof(k1MWaveSteps) / sizeof(k1MWaveSteps[0]);

    size_t peak_concurrent = 0;
    size_t completed_1m = 0;
    size_t cancelled_1m_mid = 0;
    size_t total_completed = 0;
    size_t total_cancelled = 0;
    size_t total_preempted = 0;
    size_t total_oom_rejects = 0;
    size_t total_backpressure = 0;
    size_t total_forks = 0;
    size_t total_rollbacks = 0;
    size_t total_mtp_steps = 0;
    size_t max_wait_by_tenant[4] = {0, 0, 0, 0};
    size_t max_wait_overall = 0;

    auto prune_idle = [&]() {
        idle_sids.erase(
            std::remove_if(idle_sids.begin(), idle_sids.end(),
                           [&](SessionId sid) { return !pool.has_session(sid); }),
            idle_sids.end());
    };

    auto release_req_scratch = [&](SoakReq& r) {
        for (StateSlotId sc : r.live_scratch) {
            CHECK(pool.release_scratch_state_slot(sc));
        }
        r.live_scratch.clear();
    };

    auto erase_active = [&](uint64_t rid) {
        if (rid == active_1m_req_id) active_1m_req_id = 0;
        auto it = active_reqs.find(rid);
        if (it != active_reqs.end()) {
            release_req_scratch(it->second);
            active_reqs.erase(it);
        }
        active_ids.erase(std::remove(active_ids.begin(), active_ids.end(), rid), active_ids.end());
    };

    auto admit_tenant_request = [&](size_t tenant) -> bool {
        const uint64_t cfg_h = kTenantCfg[tenant];
        size_t len = 128;
        size_t max_new = 8;
        if (tenant == 0) {
            len = rand_range(64, 512);
            max_new = rand_range(4, 14);
        } else if (tenant == 1) {
            len = rand_range(256, kPageTokens + 512);
            max_new = rand_range(6, 20);
        } else if (tenant == 2) {
            len = rand_range(kPageTokens, kPageTokens * 2 + 128);
            max_new = rand_range(4, 16);
        } else {
            len = rand_range(kPageTokens + 64, kPageTokens * 3 + 128);
            max_new = rand_range(4, 16);
        }

        std::vector<int32_t> prompt;
        prompt.reserve(len);
        const auto& pfx = tenant_prefixes[tenant];
        if (rng() % 5 != 0) {
            const size_t shared = std::min(len, std::min(pfx.size(), rand_range(64, pfx.size())));
            prompt.insert(prompt.end(), pfx.begin(), pfx.begin() + static_cast<ptrdiff_t>(shared));
        }
        while (prompt.size() < len) {
            prompt.push_back(static_cast<int32_t>(rng() & 0x3FFFFULL));
        }

        // Probe prefix cache before admission (exercises hits + misses telemetry).
        SessionId preferred = kInvalidSession;
        if (!idle_sids.empty() && rng() % 2 == 0) {
            preferred = idle_sids[rng() % idle_sids.size()];
        }
        const auto match = pool.lookup_prefix(prompt, cfg_h, preferred);
        if (match.kind != PrefixMatchKind::Miss) {
            CHECK(match.matched_tokens > 0 && match.matched_tokens <= prompt.size());
            CHECK(match.matched_tokens + match.recompute_tokens == prompt.size());
        }

        const SessionId sid = pool.create_session(cfg_h);
        CHECK(sid != kInvalidSession);
        pool.set_active(sid, true);

        size_t precomputed = 0;
        if (match.kind == PrefixMatchKind::ExactResidentTail ||
            match.kind == PrefixMatchKind::CheckpointStateHit ||
            (match.kind == PrefixMatchKind::AlignedPrefixHit && rng() % 2 == 0)) {
            if (pool.attach_prefix(sid, match, prompt)) {
                precomputed = match.matched_tokens;
            }
        }

        const size_t init_end = std::min(
            prompt.size(),
            precomputed + std::min<size_t>(scfg.max_prefill_chunk, prompt.size() - precomputed));
        if (!pool.prepare_write(sid, std::max(init_end, precomputed)).has_value()) {
            ++total_oom_rejects;
            CHECK(pool.destroy_session(sid));
            return false;
        }

        const uint64_t rid = next_req_id++;
        const size_t mtp_d = (tenant <= 1) ? rand_range(0, 3) : rand_range(0, 2);
        const ScheduleStatus st = sched.enqueue(
            rid, sid, prompt, max_new, precomputed, mtp_d, kTenantPrio[tenant], kTenantDeadline[tenant]);
        if (st == ScheduleStatus::QueueFull) {
            ++total_backpressure;
            CHECK(pool.destroy_session(sid));
            return false;
        }
        CHECK(st == ScheduleStatus::Ok);

        SoakReq req;
        req.req_id = rid;
        req.sid = sid;
        req.tenant = tenant;
        req.prompt_len = prompt.size();
        req.max_new = max_new;
        req.committed_len = precomputed;
        req.prompt = std::move(prompt);
        active_reqs.emplace(rid, std::move(req));
        active_ids.push_back(rid);
        peak_concurrent = std::max(peak_concurrent, active_reqs.size());
        return true;
    };

    auto admit_1m_request = [&](size_t wave_idx) {
        // Evict stale idle sessions if needed so 1M request (497 pages) fits comfortably alongside 64 active.
        prune_idle();
        while (idle_sids.size() > 8) {
            if (pool.has_session(idle_sids.front())) {
                CHECK(pool.destroy_session(idle_sids.front()));
            }
            idle_sids.erase(idle_sids.begin());
        }
        const bool exact_1m_prefill_only = (wave_idx % 2 == 0);
        const bool cancel_mid = (wave_idx == 4);
        const size_t plen = exact_1m_prefill_only ? kMaxSeqLen : (kMaxSeqLen - 4);
        const size_t max_new = exact_1m_prefill_only ? 0 : 4;

        std::vector<int32_t> prompt_1m(tmpl_1m.begin(), tmpl_1m.begin() + static_cast<ptrdiff_t>(plen));
        const SessionId sid = pool.create_session(kTenantCfg[3]);
        CHECK(sid != kInvalidSession);
        pool.set_active(sid, true);

        const size_t init_write = cancel_mid ? plen : std::min<size_t>(scfg.max_prefill_chunk, plen);
        if (!pool.prepare_write(sid, init_write).has_value()) {
            // Try freeing idle prefix cache pages once before admitting 1M pre-alloc.
            pool.evict_lru_pages(512);
            if (!pool.prepare_write(sid, init_write).has_value()) {
                ++total_oom_rejects;
                CHECK(pool.destroy_session(sid));
                return;
            }
        }

        const uint64_t rid = next_req_id++;
        const ScheduleStatus st = sched.enqueue(
            rid, sid, std::move(prompt_1m), max_new, 0, /*mtp_depth=*/0,
            RequestPriority::Batch, /*deadline_steps=*/12);
        if (st == ScheduleStatus::QueueFull) {
            ++total_backpressure;
            CHECK(pool.destroy_session(sid));
            return;
        }
        CHECK(st == ScheduleStatus::Ok);

        SoakReq req;
        req.req_id = rid;
        req.sid = sid;
        req.tenant = 3;
        req.is_1m = true;
        req.cancel_1m_mid = cancel_mid;
        req.prompt_len = plen;
        req.max_new = max_new;
        active_reqs.emplace(rid, std::move(req));
        active_ids.push_back(rid);
        active_1m_req_id = rid;
        peak_concurrent = std::max(peak_concurrent, active_reqs.size());
        assert_pool_invariants(pool);
    };

    auto check_fast_invariants = [&]() {
        assert_sched_invariants(sched);
        CHECK(sched.queued_requests() <= kMaxQueued);
        const auto st = pool.stats();
        CHECK(st.used_pages + st.free_pages == kMaxPages);
        CHECK(st.used_state_slots + st.free_state_slots == kMaxStateSlots);
        CHECK(st.prefix_hits == st.resident_tail_hits + st.checkpoint_hits + st.aligned_prefix_hits);
        CHECK(st.prefix_hits + st.prefix_misses == st.total_prefix_lookups);
        CHECK(st.prefix_tokens_matched >= st.total_tokens_saved_by_tail);
        CHECK(st.prefix_evictions <= st.lru_page_evictions);
    };

    ScheduleOutput step_out;
    step_out.items.reserve(scfg.max_batch_size);

    for (size_t step = 0; step < kSteps; ++step) {
        // 1. Trigger scheduled 1M-context waves (1,048,576 tokens = 497 pages!).
        if (next_1m_wave < kNum1MWaves && step >= k1MWaveSteps[next_1m_wave] &&
            active_1m_req_id == 0 && active_reqs.size() < kMaxQueued) {
            admit_1m_request(next_1m_wave);
            ++next_1m_wave;
        }

        // 2. Multi-tenant burst waves every 500 steps pushing past 64 concurrent & max_queued_requests=72.
        if (step % 500 == 0) {
            const size_t burst_target = (active_1m_req_id != 0) ? 76 : 80;
            for (size_t b = 0; b < burst_target && active_reqs.size() <= kMaxQueued; ++b) {
                const size_t tenant = b % 4;
                if (!admit_tenant_request(tenant) && sched.is_queue_full()) {
                    // Fire 2 more rejections to verify repeated QueueFull stability.
                    admit_tenant_request(0);
                    admit_tenant_request(3);
                    break;
                }
            }
            assert_pool_invariants(pool);
        } else {
            // Steady multi-tenant background traffic maintaining high concurrency (~36..66).
            const size_t target_conc = (active_1m_req_id != 0) ? 40 : 52;
            const size_t arrivals = (active_reqs.size() < target_conc) ? rand_range(1, 3) : (rng() % 4 == 0 ? 1 : 0);
            for (size_t a = 0; a < arrivals; ++a) {
                const size_t tenant = static_cast<size_t>(rng() % 4);
                admit_tenant_request(tenant);
            }
        }

        // 3. 周期性异常故障注入操作：写时复制分叉、检查点、回滚、取消、抢占、LRU 回收、临时槽位。
        const size_t chaos = rng() % 40;
        if (chaos == 0 && !idle_sids.empty()) {
            prune_idle();
            if (!idle_sids.empty()) {
                const SessionId parent = idle_sids[rng() % idle_sids.size()];
                const auto pv = pool.inspect_session(parent);
                // Avoid forking 1M idle session to keep memory bounded cleanly.
                if (pv.has_value() && pv->page_count <= 8) {
                    const SessionId child = pool.fork_session(parent);
                    if (child != kInvalidSession) {
                        idle_sids.push_back(child);
                        ++total_forks;
                    }
                }
            }
        } else if (chaos == 1 && !idle_sids.empty()) {
            prune_idle();
            if (!idle_sids.empty()) {
                const SessionId sid = idle_sids[rng() % idle_sids.size()];
                pool.save_checkpoint(sid);
            }
        } else if (chaos == 2 && !idle_sids.empty()) {
            prune_idle();
            if (!idle_sids.empty()) {
                const SessionId sid = idle_sids[rng() % idle_sids.size()];
                const auto v = pool.inspect_session(sid);
                if (v.has_value() && v->committed_pos > 0 && v->page_count <= 8) {
                    const size_t target = (rng() % 2 == 0) ? 0 : (v->committed_pos / 2);
                    CHECK(pool.rollback(sid, target));
                    ++total_rollbacks;
                }
            }
        } else if (chaos == 3 && !active_ids.empty()) {
            const uint64_t rid = active_ids[rng() % active_ids.size()];
            auto& meta = active_reqs.at(rid);
            if (!meta.is_1m) {
                const SessionId sid = meta.sid;
                auto disc = sched.cancel(rid);
                for (StateSlotId sc : disc) {
                    auto sit = std::find(meta.live_scratch.begin(), meta.live_scratch.end(), sc);
                    if (sit != meta.live_scratch.end()) {
                        meta.live_scratch.erase(sit);
                        CHECK(pool.release_scratch_state_slot(sc));
                    }
                }
                const bool keep_tail = (rng() % 2 == 0);
                CHECK(pool.cancel_session(sid, keep_tail));
                if (keep_tail) idle_sids.push_back(sid);
                erase_active(rid);
                ++total_cancelled;
            }
        } else if (chaos == 4 && !active_ids.empty()) {
            const uint64_t rid = active_ids[rng() % active_ids.size()];
            auto& meta = active_reqs.at(rid);
            if (!meta.is_1m) {
                const SessionId sid = meta.sid;
                auto disc = sched.preempt(rid);
                for (StateSlotId sc : disc) {
                    auto sit = std::find(meta.live_scratch.begin(), meta.live_scratch.end(), sc);
                    if (sit != meta.live_scratch.end()) {
                        meta.live_scratch.erase(sit);
                        CHECK(pool.release_scratch_state_slot(sc));
                    }
                }
                CHECK(pool.set_active(sid, false));
                idle_sids.push_back(sid);
                erase_active(rid);
                ++total_preempted;
            }
        } else if (chaos == 5) {
            if (floating_scratch.size() < 2 && rng() % 2 == 0) {
                const StateSlotId sc = pool.allocate_scratch_state_slot();
                if (sc != kInvalidStateSlot) floating_scratch.push_back(sc);
            } else if (!floating_scratch.empty()) {
                CHECK(pool.release_scratch_state_slot(floating_scratch.back()));
                floating_scratch.pop_back();
            }
        } else if (chaos == 6) {
            pool.evict_lru_pages(rand_range(1, 8));
            pool.evict_lru_states(rand_range(1, 2));
        }

        // 4. Execute one continuous-batching scheduler step!
        sched.schedule_step(step_out);
        CHECK(step_out.total_scheduled_tokens <= scfg.max_batched_tokens);
        CHECK(step_out.items.size() <= scfg.max_batch_size);

        std::vector<uint64_t> scheduled_rids;
        scheduled_rids.reserve(step_out.items.size());
        for (const auto& item : step_out.items) {
            scheduled_rids.push_back(item.request_id);
            auto it = active_reqs.find(item.request_id);
            CHECK(it != active_reqs.end());
            SoakReq& meta = it->second;
            meta.steps_without_progress = 0;

            if (item.is_prefill) {
                const size_t target_end = item.start_pos + item.num_tokens;
                if (!pool.prepare_write(meta.sid, target_end).has_value()) {
                    ++total_oom_rejects;
                    sched.cancel(item.request_id);
                    CHECK(pool.cancel_session(meta.sid, false));
                    erase_active(item.request_id);
                    ++total_cancelled;
                    continue;
                }
                const int32_t* src_ptr = meta.is_1m ? tmpl_1m.data() : meta.prompt.data();
                const std::span<const int32_t> chunk(src_ptr + item.start_pos, item.num_tokens);
                CHECK(pool.commit_tokens(meta.sid, chunk));
                meta.committed_len += item.num_tokens;

                // Mid-prefill cancel for designated 1M wave after ~300K tokens to verify instant page trim!
                if (meta.is_1m && meta.cancel_1m_mid && meta.committed_len >= 300000) {
                    const SessionId sid = meta.sid;
                    sched.cancel(item.request_id);
                    CHECK(pool.cancel_session(sid, /*keep_resident_tail=*/true));
                    const auto v1m = pool.inspect_session(sid);
                    CHECK(v1m.has_value() && v1m->committed_pos == meta.committed_len);
                    CHECK(v1m->page_count == (v1m->committed_pos + kPageTokens - 1) / kPageTokens);
                    CHECK(v1m->page_count < 200); // trimmed ~300+ uncommitted pages immediately!
                    CHECK(pool.destroy_session(sid));
                    erase_active(item.request_id);
                    ++cancelled_1m_mid;
                    ++total_cancelled;
                    assert_pool_invariants(pool);
                    continue;
                }

                const bool finish_now = (meta.max_new == 0 && item.is_last_prefill_chunk);
                CHECK(sched.on_step_complete(item.request_id, item.num_tokens, 0, finish_now));
                if (finish_now) {
                    const bool was_1m = meta.is_1m;
                    const SessionId sid = meta.sid;
                    if (was_1m) {
                        const auto v1m = pool.inspect_session(sid);
                        CHECK(v1m.has_value() && v1m->committed_pos == kMaxSeqLen);
                        CHECK(v1m->page_count == SessionGeometry::kMaxPagesPerSequence); // 497!
                        ++completed_1m;
                    }
                    ++total_completed;
                    CHECK(pool.set_active(sid, false));
                    if (was_1m) {
                        // Destroy 1M session so its 497 pages move into cached prefix pool for LRU eviction!
                        CHECK(pool.destroy_session(sid));
                    } else {
                        idle_sids.push_back(sid);
                    }
                    erase_active(item.request_id);
                    if (was_1m) assert_pool_invariants(pool);
                }
            } else {
                SchedulerRequest* req = sched.find_request(item.request_id);
                CHECK(req != nullptr);
                size_t committed_n = 1;
                std::vector<int32_t> emit_tokens;

                if (item.mtp_draft_count > 0 && !meta.is_1m && rng() % 3 == 0) {
                    req->mtp.reset(meta.committed_len);
                    CHECK(req->mtp.begin_draft());
                    size_t pushed = 0;
                    for (size_t d = 0; d < item.mtp_draft_count; ++d) {
                        StateSlotId sc = pool.allocate_scratch_state_slot();
                        if (sc != kInvalidStateSlot) meta.live_scratch.push_back(sc);
                        if (req->mtp.push_draft_token(static_cast<int32_t>(70000 + d + (step & 0xFF)), sc)) {
                            ++pushed;
                        } else if (sc != kInvalidStateSlot) {
                            meta.live_scratch.pop_back();
                            CHECK(pool.release_scratch_state_slot(sc));
                        }
                    }
                    if (pushed > 0) {
                        CHECK(req->mtp.begin_verify());
                        const size_t accepted = rand_range(0, pushed);
                        auto vr = req->mtp.resolve_verify_count(
                            accepted, static_cast<int32_t>(80000 + (step & 0xFFFF)));
                        CHECK(vr.has_value());
                        ++total_mtp_steps;
                        for (StateSlotId sc : vr->accepted_state_slots) {
                            auto sit = std::find(meta.live_scratch.begin(), meta.live_scratch.end(), sc);
                            CHECK(sit != meta.live_scratch.end());
                            meta.live_scratch.erase(sit);
                            CHECK(pool.release_scratch_state_slot(sc));
                        }
                        for (StateSlotId sc : vr->discarded_state_slots) {
                            auto sit = std::find(meta.live_scratch.begin(), meta.live_scratch.end(), sc);
                            CHECK(sit != meta.live_scratch.end());
                            meta.live_scratch.erase(sit);
                            CHECK(pool.release_scratch_state_slot(sc));
                        }
                        const size_t rem_gen = meta.max_new - meta.gen_committed;
                        committed_n = std::min(vr->committed_tokens.size(), rem_gen);
                        emit_tokens.assign(vr->committed_tokens.begin(),
                                           vr->committed_tokens.begin() + static_cast<ptrdiff_t>(committed_n));
                    }
                }
                if (emit_tokens.empty()) {
                    emit_tokens.push_back(static_cast<int32_t>(90000 + (step & 0xFFFF)));
                    committed_n = 1;
                }

                const size_t target_end = std::min(meta.committed_len + committed_n, kMaxSeqLen);
                if (!pool.prepare_write(meta.sid, target_end).has_value()) {
                    ++total_oom_rejects;
                    sched.cancel(item.request_id);
                    CHECK(pool.cancel_session(meta.sid, false));
                    erase_active(item.request_id);
                    ++total_cancelled;
                    continue;
                }
                CHECK(pool.commit_tokens(meta.sid, emit_tokens));
                meta.committed_len += committed_n;
                meta.gen_committed += committed_n;

                const bool reached_eos = (!meta.is_1m && rng() % 30 == 0);
                const bool done = reached_eos || meta.gen_committed >= meta.max_new;
                CHECK(sched.on_step_complete(item.request_id, item.num_tokens, committed_n, reached_eos));
                if (done) {
                    const bool was_1m = meta.is_1m;
                    const SessionId sid = meta.sid;
                    if (was_1m) {
                        const auto v1m = pool.inspect_session(sid);
                        CHECK(v1m.has_value() && v1m->committed_pos == kMaxSeqLen);
                        CHECK(v1m->page_count == SessionGeometry::kMaxPagesPerSequence); // 497!
                        ++completed_1m;
                    }
                    ++total_completed;
                    CHECK(pool.set_active(sid, false));
                    if (was_1m) {
                        CHECK(pool.destroy_session(sid));
                    } else {
                        idle_sids.push_back(sid);
                    }
                    erase_active(item.request_id);
                    if (was_1m) assert_pool_invariants(pool);
                }
            }
        }

        // 5. Hard zero-starvation check across ALL active requests and ALL 4 priority tiers!
        std::sort(scheduled_rids.begin(), scheduled_rids.end());
        for (auto& [rid, meta] : active_reqs) {
            if (!std::binary_search(scheduled_rids.begin(), scheduled_rids.end(), rid)) {
                ++meta.steps_without_progress;
                max_wait_by_tenant[meta.tenant] =
                    std::max(max_wait_by_tenant[meta.tenant], meta.steps_without_progress);
                max_wait_overall = std::max(max_wait_overall, meta.steps_without_progress);
                // Hard anti-starvation ceiling across 72 concurrent requests + 1M context!
                CHECK(meta.steps_without_progress <= 48);
            }
        }

        // 6. Fast invariants every single step + exhaustive pool invariants every 500 steps.
        check_fast_invariants();
        if (step % 500 == 499) {
            assert_pool_invariants(pool);
        }
    }

    // Drain all remaining active requests cleanly.
    size_t drain_steps = 0;
    while (!sched.empty()) {
        CHECK(++drain_steps < 10000);
        sched.schedule_step(step_out);
        CHECK(!step_out.items.empty());
        for (const auto& item : step_out.items) {
            auto& meta = active_reqs.at(item.request_id);
            if (item.is_prefill) {
                const size_t target_end = item.start_pos + item.num_tokens;
                if (!pool.prepare_write(meta.sid, target_end).has_value()) {
                    sched.cancel(item.request_id);
                    CHECK(pool.cancel_session(meta.sid, false));
                    erase_active(item.request_id);
                    continue;
                }
                const int32_t* src_ptr = meta.is_1m ? tmpl_1m.data() : meta.prompt.data();
                CHECK(pool.commit_tokens(meta.sid, std::span<const int32_t>(src_ptr + item.start_pos, item.num_tokens)));
                meta.committed_len += item.num_tokens;
                const bool finish_now = (meta.max_new == 0 && item.is_last_prefill_chunk);
                CHECK(sched.on_step_complete(item.request_id, item.num_tokens, 0, finish_now));
                if (finish_now) {
                    if (meta.is_1m) ++completed_1m;
                    ++total_completed;
                    const SessionId sid = meta.sid;
                    CHECK(pool.set_active(sid, false));
                    idle_sids.push_back(sid);
                    erase_active(item.request_id);
                }
            } else {
                const size_t target_end = std::min(meta.committed_len + 1, kMaxSeqLen);
                if (!pool.prepare_write(meta.sid, target_end).has_value()) {
                    sched.cancel(item.request_id);
                    CHECK(pool.cancel_session(meta.sid, false));
                    erase_active(item.request_id);
                    continue;
                }
                const int32_t tok = 42;
                CHECK(pool.commit_tokens(meta.sid, std::span<const int32_t>(&tok, 1)));
                ++meta.committed_len;
                ++meta.gen_committed;
                const bool done = (meta.gen_committed >= meta.max_new);
                CHECK(sched.on_step_complete(item.request_id, item.num_tokens, 1, done));
                if (done) {
                    if (meta.is_1m) ++completed_1m;
                    ++total_completed;
                    const SessionId sid = meta.sid;
                    CHECK(pool.set_active(sid, false));
                    idle_sids.push_back(sid);
                    erase_active(item.request_id);
                }
            }
        }
        check_fast_invariants();
    }
    CHECK(active_reqs.empty());
    CHECK(sched.empty() && sched.queued_requests() == 0);

    // Teardown: release floating scratch slots, destroy idle sessions, evict all prefix cache -> 100% FREE!
    for (StateSlotId sc : floating_scratch) {
        CHECK(pool.release_scratch_state_slot(sc));
    }
    floating_scratch.clear();
    prune_idle();
    for (SessionId sid : idle_sids) {
        if (pool.has_session(sid)) {
            CHECK(pool.destroy_session(sid));
        }
    }
    idle_sids.clear();
    pool.evict_lru_pages(kMaxPages);
    pool.evict_lru_states(kMaxStateSlots);
    assert_pool_invariants(pool);
    assert_sched_invariants(sched);

    const auto pst = pool.stats();
    const auto sst = sched.stats();

    // 100% resource recovery assertions.
    CHECK(pst.used_pages == 0 && pst.free_pages == kMaxPages);
    CHECK(pst.cached_unreferenced_pages == 0);
    CHECK(pst.used_state_slots == 0 && pst.free_state_slots == kMaxStateSlots);
    CHECK(pst.prefix_entries == 0);
    CHECK(pst.active_sessions == 0 && pst.idle_sessions == 0);

    // 生产稳定性/性能目标与遥测覆盖率断言。
    CHECK(peak_concurrent >= 64);
    CHECK(completed_1m >= 5);
    CHECK(cancelled_1m_mid == 1);
    CHECK(sst.total_rejected_backpressure > 0 && sst.total_rejected_backpressure == total_backpressure);
    CHECK(sst.deadline_aging_promotions > 0);
    CHECK(pst.prefix_hits > 0 && pst.prefix_misses > 0);
    CHECK(pst.prefix_tokens_matched > 0);
    CHECK(pst.prefix_evictions > 0);
    CHECK(pst.idle_state_evictions > 0);
    CHECK(pst.idle_page_evictions > 0);

    std::cout << "  [soak-50k] steps=" << kSteps
              << " peak_conc=" << peak_concurrent
              << " 1M_done=" << completed_1m
              << " 1M_mid_cancel=" << cancelled_1m_mid
              << " completed=" << total_completed
              << " cancelled=" << total_cancelled
              << " preempted=" << total_preempted
              << " backpressure=" << sst.total_rejected_backpressure
              << " aging_promos=" << sst.deadline_aging_promotions
              << " max_wait(C/I/N/B)=" << max_wait_by_tenant[0] << "/"
              << max_wait_by_tenant[1] << "/" << max_wait_by_tenant[2] << "/"
              << max_wait_by_tenant[3]
              << " prefix_hits=" << pst.prefix_hits
              << " misses=" << pst.prefix_misses
              << " tok_matched=" << pst.prefix_tokens_matched
              << " pfx_evict=" << pst.prefix_evictions
              << " idle_st_evict=" << pst.idle_state_evictions
              << " idle_pg_evict=" << pst.idle_page_evictions
              << " forks=" << total_forks
              << " rollbacks=" << total_rollbacks
              << " mtp_steps=" << total_mtp_steps
              << " oom=" << total_oom_rejects << "\n";
}

void test_decode_protected_srpt_chunked_prefill_scheduler() {
    std::string err;

    // 1. Lone prefill (no active decode) uses full 8192 chunk.
    {
        SchedulerConfig cfg{};
        cfg.max_batched_tokens = 8192;
        cfg.max_prefill_chunk = 8192;
        cfg.max_prefill_chunk_with_decode = 1024;
        cfg.decode_steps_per_prefill_chunk = 2;
        cfg.short_prefill_fast_tokens = 512;
        cfg.short_prefill_first = true;
        cfg.prefill_starvation_steps = 8;
        cfg.decode_starvation_steps = 4;
        cfg.mtp_depth = 3;
        Scheduler sched(cfg);

        CHECK(sched.enqueue(1, 1, make_tokens(20000, 11), 64) == ScheduleStatus::Ok);
        ScheduleOutput out = sched.schedule_step();
        CHECK(out.has_prefill && !out.has_decode);
        CHECK(out.prefill_tokens == 8192);
        CHECK(sched.stats().prefill_chunks_throttled_for_decode == 0);
        CHECK(sched.on_step_complete(1, 8192, 0, false));

        // Now add an active decode (computed == prompt_len).
        CHECK(sched.enqueue(2, 2, make_tokens(128, 22), 64, /*precomputed=*/128) ==
              ScheduleStatus::Ok);
        // Step 2: decode + throttled 1024-token prefill chunk -> sets cooldown=2.
        out = sched.schedule_step();
        CHECK(out.has_decode && out.has_prefill);
        CHECK(out.prefill_tokens == 1024);
        CHECK(sched.stats().prefill_chunks_throttled_for_decode == 1);
        for (const auto& it : out.items) {
            CHECK(sched.on_step_complete(it.request_id, it.num_tokens,
                                         it.is_prefill ? 0 : 1, false));
        }

        // Steps 3 & 4: decode-only cooldown steps defer the giant prefill.
        out = sched.schedule_step();
        CHECK(out.has_decode && !out.has_prefill);
        CHECK(sched.stats().decode_cadence_prefill_deferrals == 1);
        for (const auto& it : out.items) {
            CHECK(sched.on_step_complete(it.request_id, it.num_tokens, 1, false));
        }

        // Inject a 158-token short prefill during cooldown: fast lane MUST run immediately!
        CHECK(sched.enqueue(3, 3, make_tokens(158, 33), 64) == ScheduleStatus::Ok);
        out = sched.schedule_step();
        CHECK(out.has_decode && out.has_prefill);
        CHECK(out.prefill_tokens == 158);
        CHECK(out.items.size() == 2 && out.items[1].request_id == 3);
        CHECK(sched.stats().short_prefill_fast_lane_hits >= 1);
        CHECK(sched.verify_invariants(err));
    }

    // 2. SRPT ordering + copy safety of decode_only_cooldown_ + zero starvation of giant prefill.
    {
        SchedulerConfig cfg{};
        cfg.max_batched_tokens = 8192;
        cfg.max_prefill_chunk = 8192;
        cfg.max_prefill_chunk_with_decode = 1024;
        cfg.decode_steps_per_prefill_chunk = 2;
        cfg.short_prefill_fast_tokens = 512;
        cfg.short_prefill_first = true;
        cfg.prefill_starvation_steps = 8;
        cfg.decode_starvation_steps = 4;
        cfg.mtp_depth = 3;
        Scheduler sched(cfg);

        // Enqueue a giant 718K prefill first, then a 4K medium prefill, then a 158-tok short prefill,
        // alongside an active decode request.
        CHECK(sched.enqueue(10, 10, make_tokens(40000, 1), 32) == ScheduleStatus::Ok);
        CHECK(sched.enqueue(11, 11, make_tokens(4000, 2), 32) == ScheduleStatus::Ok);
        CHECK(sched.enqueue(12, 12, make_tokens(158, 3), 32) == ScheduleStatus::Ok);
        CHECK(sched.enqueue(20, 20, make_tokens(100, 4), 200, /*precomputed=*/100) ==
              ScheduleStatus::Ok);

        // Copy scheduler before stepping to verify copy ctor/assign preserve cooldown cleanly.
        Scheduler sched_copy = sched;
        CHECK(sched_copy.verify_invariants(err));

        size_t giant_progress = 0;
        size_t decode_steps_seen = 0;
        bool saw_12_before_11 = false;
        bool saw_11_before_10 = false;
        bool done_12 = false;
        bool done_11 = false;
        for (int step = 0; step < 160 && !sched.empty(); ++step) {
            ScheduleOutput out = sched.schedule_step();
            CHECK(out.prefill_tokens <= 1024 || !out.has_decode ||
                  out.items.size() >= 2);
            if (out.has_decode) {
                ++decode_steps_seen;
                // Every non-fast-lane co-scheduled chunk respects the 1024 cap.
                CHECK(out.prefill_tokens <= 1024 + 512);
            }
            for (const auto& it : out.items) {
                if (it.request_id == 12 && !done_11) saw_12_before_11 = true;
                if (it.request_id == 11 && giant_progress == 0) saw_11_before_10 = true;
                if (it.is_prefill && it.request_id == 10) giant_progress += it.num_tokens;
                CHECK(sched.on_step_complete(it.request_id, it.num_tokens,
                                             it.is_prefill ? 0 : 1, false));
                if (it.request_id == 12) done_12 = true;
                if (it.request_id == 11 && sched.find_request(11) != nullptr &&
                    sched.find_request(11)->remaining_prefill() == 0) {
                    done_11 = true;
                }
            }
            CHECK(sched.verify_invariants(err));
        }
        CHECK(done_12);
        CHECK(saw_12_before_11);
        CHECK(saw_11_before_10);
        CHECK(giant_progress == 40000);
        CHECK(decode_steps_seen >= 100);
        CHECK(sched.stats().prefill_chunks_throttled_for_decode > 0);
        CHECK(sched.stats().decode_cadence_prefill_deferrals > 0);
        CHECK(sched.stats().short_prefill_fast_lane_hits > 0);
    }

}

void test_decode_recent_grace_window() {
    std::string err;

    // a) decode_recent_grace_steps == 0 disables the grace period:
    //    once decode finishes, giant cold prefill immediately gets full max_prefill_chunk.
    {
        SchedulerConfig cfg{};
        cfg.max_batched_tokens = 8192;
        cfg.max_prefill_chunk = 8192;
        cfg.max_prefill_chunk_with_decode = 1024;
        cfg.decode_steps_per_prefill_chunk = 0;
        cfg.decode_recent_grace_steps = 0;
        Scheduler sched(cfg);

        CHECK(sched.enqueue(1, 1, make_tokens(64, 1), 1, /*precomputed=*/64) == ScheduleStatus::Ok);
        ScheduleOutput out = sched.schedule_step();
        CHECK(out.has_decode && !out.has_prefill);
        CHECK(sched.on_step_complete(1, 1, 1, false));
        CHECK(sched.empty());

        CHECK(sched.enqueue(2, 2, make_tokens(20000, 2), 16) == ScheduleStatus::Ok);
        out = sched.schedule_step();
        CHECK(out.has_prefill && !out.has_decode);
        CHECK(out.prefill_tokens == 8192);
        CHECK(sched.stats().prefill_chunks_throttled_for_decode == 0);
        CHECK(sched.verify_invariants(err));
    }

    // b) decode_recent_grace_steps == 2 throttles prefill to max_prefill_chunk_with_decode
    //    for exactly 2 post-decode steps (even across multiple prefills in a single step),
    //    then restores full max_prefill_chunk on step 3.
    {
        SchedulerConfig cfg{};
        cfg.max_batched_tokens = 8192;
        cfg.max_prefill_chunk = 8192;
        cfg.max_prefill_chunk_with_decode = 1024;
        cfg.decode_steps_per_prefill_chunk = 0;
        cfg.decode_recent_grace_steps = 2;
        Scheduler sched(cfg);

        CHECK(sched.enqueue(1, 1, make_tokens(64, 10), 1, /*precomputed=*/64) == ScheduleStatus::Ok);
        ScheduleOutput out = sched.schedule_step();
        CHECK(out.has_decode && !out.has_prefill);
        CHECK(sched.on_step_complete(1, 1, 1, false));
        CHECK(sched.empty());

        CHECK(sched.enqueue(2, 2, make_tokens(20000, 20), 16) == ScheduleStatus::Ok);
        CHECK(sched.enqueue(3, 3, make_tokens(20000, 30), 16) == ScheduleStatus::Ok);

        // Post-decode step 1: throttled to 1024 total across both waiting prefills.
        out = sched.schedule_step();
        CHECK(out.has_prefill && !out.has_decode);
        CHECK(out.items.size() == 1);
        CHECK(out.prefill_tokens == 1024);
        CHECK(sched.stats().prefill_chunks_throttled_for_decode == 1);
        CHECK(sched.on_step_complete(out.items[0].request_id, out.items[0].num_tokens, 0, false));

        // Copy scheduler mid-grace to verify decode_grace_remaining_ is copy-safe.
        Scheduler sched_copy = sched;
        CHECK(sched_copy.verify_invariants(err));

        // Post-decode step 2: still throttled to 1024 total.
        out = sched.schedule_step();
        CHECK(out.has_prefill && !out.has_decode);
        CHECK(out.items.size() == 1);
        CHECK(out.prefill_tokens == 1024);
        CHECK(sched.stats().prefill_chunks_throttled_for_decode == 2);
        CHECK(sched.on_step_complete(out.items[0].request_id, out.items[0].num_tokens, 0, false));

        // Post-decode step 3: grace expired, full 8192 chunk restored.
        out = sched.schedule_step();
        CHECK(out.has_prefill && !out.has_decode);
        CHECK(out.prefill_tokens == 8192);
        CHECK(sched.stats().prefill_chunks_throttled_for_decode == 2);
        CHECK(sched.verify_invariants(err));

        // Verify copied scheduler preserved exact 1 remaining grace step -> 1024 then 8192.
        ScheduleOutput copy_out = sched_copy.schedule_step();
        CHECK(copy_out.prefill_tokens == 1024);
        CHECK(sched_copy.on_step_complete(copy_out.items[0].request_id, copy_out.items[0].num_tokens, 0, false));
        copy_out = sched_copy.schedule_step();
        CHECK(copy_out.prefill_tokens == 8192);
    }

    // c) New decode arrival resets decode_grace_remaining_ back to 2, and fully idle step clears it.
    {
        SchedulerConfig cfg{};
        cfg.max_batched_tokens = 8192;
        cfg.max_prefill_chunk = 8192;
        cfg.max_prefill_chunk_with_decode = 1024;
        cfg.decode_steps_per_prefill_chunk = 0;
        cfg.decode_recent_grace_steps = 2;
        Scheduler sched(cfg);

        CHECK(sched.enqueue(1, 1, make_tokens(64, 1), 1, /*precomputed=*/64) == ScheduleStatus::Ok);
        ScheduleOutput out = sched.schedule_step();
        CHECK(out.has_decode);
        CHECK(sched.on_step_complete(1, 1, 1, false));

        CHECK(sched.enqueue(2, 2, make_tokens(30000, 2), 16) == ScheduleStatus::Ok);
        // Consume 1 grace step (2 -> 1).
        out = sched.schedule_step();
        CHECK(out.prefill_tokens == 1024);
        CHECK(sched.on_step_complete(2, 1024, 0, false));

        // New decode request arrives and completes -> refreshes grace back to 2.
        CHECK(sched.enqueue(3, 3, make_tokens(64, 3), 1, /*precomputed=*/64) == ScheduleStatus::Ok);
        out = sched.schedule_step();
        CHECK(out.has_decode && out.has_prefill);
        CHECK(out.prefill_tokens == 1024);
        for (const auto& it : out.items) {
            CHECK(sched.on_step_complete(it.request_id, it.num_tokens,
                                         it.is_prefill ? 0 : 1, false));
        }
        CHECK(sched.queued_requests() == 1); // only req 2 remains

        // Both post-decode steps 1 and 2 must be throttled again; step 3 gets full 8192.
        out = sched.schedule_step();
        CHECK(out.has_prefill && !out.has_decode && out.prefill_tokens == 1024);
        CHECK(sched.on_step_complete(2, 1024, 0, false));
        out = sched.schedule_step();
        CHECK(out.has_prefill && !out.has_decode && out.prefill_tokens == 1024);
        CHECK(sched.on_step_complete(2, 1024, 0, false));
        out = sched.schedule_step();
        CHECK(out.has_prefill && !out.has_decode && out.prefill_tokens == 8192);
        CHECK(sched.on_step_complete(2, 8192, 0, false));

        // Fully idle step clears decode_grace_remaining_.
        CHECK(sched.enqueue(4, 4, make_tokens(64, 4), 1, /*precomputed=*/64) == ScheduleStatus::Ok);
        out = sched.schedule_step();
        CHECK(out.has_decode);
        CHECK(sched.on_step_complete(4, 1, 1, false));
        CHECK(sched.cancel(2).empty());
        CHECK(sched.empty());
        out = sched.schedule_step(); // both queues empty -> clears grace
        CHECK(out.items.empty());
        CHECK(sched.enqueue(5, 5, make_tokens(20000, 5), 16) == ScheduleStatus::Ok);
        out = sched.schedule_step();
        CHECK(out.prefill_tokens == 8192);
        CHECK(sched.verify_invariants(err));
    }

    // d) reset() clears decode_grace_remaining_ (as well as queues and stats).
    {
        SchedulerConfig cfg{};
        cfg.max_batched_tokens = 8192;
        cfg.max_prefill_chunk = 8192;
        cfg.max_prefill_chunk_with_decode = 1024;
        cfg.decode_steps_per_prefill_chunk = 0;
        cfg.decode_recent_grace_steps = 2;
        Scheduler sched(cfg);

        CHECK(sched.enqueue(1, 1, make_tokens(64, 1), 1, /*precomputed=*/64) == ScheduleStatus::Ok);
        ScheduleOutput out = sched.schedule_step();
        CHECK(out.has_decode);
        CHECK(sched.on_step_complete(1, 1, 1, false));

        sched.reset();
        CHECK(sched.empty());
        CHECK(sched.queued_requests() == 0);
        CHECK(sched.stats().total_steps == 0);
        CHECK(sched.verify_invariants(err));

        CHECK(sched.enqueue(2, 2, make_tokens(20000, 2), 16) == ScheduleStatus::Ok);
        out = sched.schedule_step();
        CHECK(out.has_prefill && !out.has_decode);
        CHECK(out.prefill_tokens == 8192);
        CHECK(sched.stats().prefill_chunks_throttled_for_decode == 0);
        CHECK(sched.verify_invariants(err));
    }

}

void test_session_capacity_snapshot() {
    SessionPoolConfig cfg{};
    cfg.max_pages = 32;
    cfg.max_state_slots = 8;
    cfg.max_seq_len = 32768;
    cfg.enable_prefix_cache = true;
    cfg.enable_resident_tail = true;
    cfg.enable_checkpoints = true;
    SessionPool pool(cfg);

    const SessionCapacitySnapshot c0 = pool.capacity_snapshot();
    CHECK(c0.max_pages == 32 && c0.free_pages == 32);
    CHECK(c0.active_or_pinned_pages == 0 && c0.reclaimable_idle_pages == 0);
    CHECK(c0.max_state_slots == 8 && c0.free_state_slots == 8);
    CHECK(c0.reclaimable_idle_state_slots == 0);

    std::string err;
    const auto p_tokens = make_tokens(4500, 77); // 3 pages (2 full + 1 partial)
    const SessionId s1 = pool.create_session(0x1111);
    CHECK(s1 != kInvalidSession);
    pool.set_active(s1, true);
    CHECK(pool.prepare_write(s1, p_tokens.size(), &err).has_value());
    CHECK(pool.commit_tokens(s1, p_tokens, std::nullopt, &err));

    // Active session holds 3 pages and 1 state slot; nothing is reclaimable yet.
    const SessionCapacitySnapshot c1 = pool.capacity_snapshot();
    CHECK(c1.active_or_pinned_pages == 3);
    CHECK(c1.reclaimable_idle_pages == 0);
    CHECK(c1.free_pages == 29);
    CHECK(c1.free_state_slots == 7 && c1.reclaimable_idle_state_slots == 0);

    // Fork COW child and deactivate child: shared pages/state MUST still count as active_or_pinned!
    const SessionId s2 = pool.fork_session(s1);
    CHECK(s2 != kInvalidSession);
    pool.set_active(s2, false);
    pool.set_pinned(s2, false);
    const SessionCapacitySnapshot c2 = pool.capacity_snapshot();
    CHECK(c2.active_or_pinned_pages == 3);
    CHECK(c2.reclaimable_idle_pages == 0);
    CHECK(c2.reclaimable_idle_state_slots == 0);

    // Create a second independent session and deactivate it -> its 2 pages & 1 state slot are reclaimable.
    const SessionId s3 = pool.create_session(0x2222);
    CHECK(s3 != kInvalidSession);
    const auto s3_tokens = make_tokens(3000, 88); // 2 pages
    CHECK(pool.prepare_write(s3, s3_tokens.size(), &err).has_value());
    CHECK(pool.commit_tokens(s3, s3_tokens, std::nullopt, &err));
    pool.set_active(s3, false);
    pool.set_pinned(s3, false);
    const SessionCapacitySnapshot c3 = pool.capacity_snapshot();
    CHECK(c3.active_or_pinned_pages == 3);
    CHECK(c3.reclaimable_idle_pages == 2);
    CHECK(c3.free_pages == 27);
    CHECK(c3.reclaimable_idle_state_slots == 1);
    CHECK(c3.free_state_slots == 6);

}

void test_prefix_reservation() {
    SessionPool pool(SessionPoolConfig{.max_pages = 8, .max_state_slots = 4});
    constexpr size_t page = SessionGeometry::kPageTokens;
    const auto prompt = make_tokens(2 * page + 17);
    auto check = [&](const PrefixMatch& match, size_t pages, size_t slots) {
        const auto epoch = pool.mutation_epoch();
        const auto reservation = pool.prefix_reservation(match);
        CHECK(reservation.valid);
        CHECK(reservation.pages == pages && reservation.state_slots == slots);
        CHECK(pool.mutation_epoch() == epoch);
    };
    check({}, 0, 0);
    const SessionId source = pool.create_session();
    CHECK(pool.prepare_write(source, 4 * page).has_value());
    CHECK(pool.commit_tokens(source, prompt));
    const auto match = pool.lookup_prefix(prompt, 0, source);
    CHECK(match.kind == PrefixMatchKind::ExactResidentTail);
    check(match, 3, 1);
    auto extra = match;
    extra.shared_pages.push_back(kInvalidPage); // attach ignores uncommitted trailing pages
    check(extra, 3, 1);
    auto truncated = match;
    truncated.shared_pages.pop_back();
    CHECK(!pool.prefix_reservation(truncated).valid);

    const SessionId branch = pool.create_session();
    CHECK(pool.set_active(branch, true));
    CHECK(pool.attach_prefix(branch, match, prompt));
    CHECK(pool.capacity_snapshot().active_or_pinned_pages == 3);
    check(match, 0, 0);
    CHECK(pool.prepare_write(branch, prompt.size() + 1).has_value());
    check(match, 1, 1); // only the partial tail and source slot lost protection
    CHECK(pool.set_pinned(source, true));
    check(match, 0, 0);
    CHECK(pool.set_pinned(source, false));
    CHECK(pool.destroy_session(branch));
    check(match, 3, 1);

    CHECK(pool.save_checkpoint(source));
    CHECK(pool.prepare_write(source, prompt.size() + 1).has_value());
    CHECK(pool.commit_tokens(source, make_tokens(1)));
    CHECK(!pool.prefix_reservation(match).valid);
    const auto checkpoint = pool.lookup_prefix(prompt, 0);
    CHECK(checkpoint.kind == PrefixMatchKind::CheckpointStateHit);
    check(checkpoint, 3, 1);
    CHECK(pool.destroy_session(source));
    CHECK(!pool.prefix_reservation(checkpoint).valid);
    auto cached = pool.lookup_prefix(prompt, 0);
    CHECK(cached.kind == PrefixMatchKind::AlignedPrefixHit);
    check(cached, 2, 0);
    cached.shared_pages[1] = cached.shared_pages[0];
    CHECK(!pool.prefix_reservation(cached).valid);
    cached.shared_pages[0] = kInvalidPage;
    CHECK(!pool.prefix_reservation(cached).valid);
    assert_pool_invariants(pool);
}

void test_session_large_pool_bench_and_invariants() {
    using Clock = std::chrono::steady_clock;

    // 1. Deterministic hash_block sensitivity checks (start/mid/end token flip, prev_hash, config_hash, length).
    {
        auto tok = make_tokens(2112, 42);
        const uint64_t h0 = SessionPool::hash_block(0, 0x1111, tok);
        CHECK(h0 == SessionPool::hash_block(0, 0x1111, tok));
        CHECK(h0 != SessionPool::hash_block(1, 0x1111, tok));
        CHECK(h0 != SessionPool::hash_block(0, 0x2222, tok));
        CHECK(h0 != SessionPool::hash_block(0, 0x1111, std::span<const int32_t>(tok.data(), 2111)));
        for (size_t pos : {size_t{0}, size_t{7}, size_t{1055}, size_t{2110}, size_t{2111}}) {
            auto mut = tok;
            mut[pos] ^= 1;
            CHECK(SessionPool::hash_block(0, 0x1111, mut) != h0);
        }
    }

    // 2. 精确验证已缓存空闲页 FIFO/LRU 回收顺序、链表中部保留/重放及 capacity_snapshot 结果完全一致。
    {
        SessionPool pool(SessionPoolConfig{
            .max_pages = 8,
            .max_state_slots = 8,
            .page_tokens = 16,
            .config_hash = 0xCAFE,
        });
        std::vector<std::vector<int32_t>> toks;
        std::vector<PageId> pages;
        for (int i = 0; i < 4; ++i) {
            toks.push_back(make_tokens(16, 100 + i));
            const SessionId sid = pool.create_session(0xCAFE);
            CHECK(pool.prepare_write(sid, 16).has_value());
            CHECK(pool.commit_tokens(sid, toks.back()));
            pages.push_back(pool.session_pages(sid)[0]);
            CHECK(pool.destroy_session(sid)); // enters cached-free in order: 0, 1, 2, 3
        }
        assert_pool_invariants(pool);
        // Re-attach page 1 (middle of cached-free list), then destroy -> moves page 1 to MRU tail (order: 0, 2, 3, 1).
        const auto m1 = pool.lookup_prefix(toks[1], 0xCAFE);
        CHECK(m1.kind == PrefixMatchKind::AlignedPrefixHit && m1.shared_pages[0] == pages[1]);
        const SessionId tmp = pool.create_session(0xCAFE);
        CHECK(pool.attach_prefix(tmp, m1, toks[1]));
        CHECK(pool.destroy_session(tmp));
        assert_pool_invariants(pool);

        // Evict 1 cached page -> must evict page 0 (LRU head), keeping 1, 2, 3.
        // Note: 4 plain free + 4 cached free = 8 total, so request plain_free >= 5 to force 1 cached eviction.
        CHECK(pool.evict_lru_pages(5) == 1);
        CHECK(pool.lookup_prefix(toks[0], 0xCAFE).kind == PrefixMatchKind::Miss);
        CHECK(pool.lookup_prefix(toks[2], 0xCAFE).kind == PrefixMatchKind::AlignedPrefixHit);
        CHECK(pool.lookup_prefix(toks[3], 0xCAFE).kind == PrefixMatchKind::AlignedPrefixHit);
        CHECK(pool.lookup_prefix(toks[1], 0xCAFE).kind == PrefixMatchKind::AlignedPrefixHit);
        // Evict 1 more -> must evict page 2 next, keeping 3 and 1!
        CHECK(pool.evict_lru_pages(6) == 1);
        CHECK(pool.lookup_prefix(toks[2], 0xCAFE).kind == PrefixMatchKind::Miss);
        CHECK(pool.lookup_prefix(toks[3], 0xCAFE).kind == PrefixMatchKind::AlignedPrefixHit);
        CHECK(pool.lookup_prefix(toks[1], 0xCAFE).kind == PrefixMatchKind::AlignedPrefixHit);
        assert_pool_invariants(pool);
    }

    // 2b. 回归测试：在状态槽紧张时，对持有检查点的空闲未固定会话调用 prepare_write()，
    //     当 alloc_state_locked() 回收该会话自身检查点（包括第一级独占检查点回收和最后手段的共享活跃检查点回收）
    //     以及回滚失败时，state_protected_refs_ 必须保持精确。
    {
        // Case A: tier-1 eviction of idle session's own exclusive checkpoint during prepare_write().
        SessionPool pool(SessionPoolConfig{
            .max_pages = 8,
            .max_state_slots = 2,
            .page_tokens = 16,
            .config_hash = 0x566A,
            .enable_checkpoints = true,
        });
        const SessionId s = pool.create_session(0x566A);
        CHECK(pool.prepare_write(s, 8).has_value());
        CHECK(pool.commit_tokens(s, make_tokens(8, 1)));
        CHECK(pool.save_checkpoint(s)); // ckpt0 on slot A (rc[A]=2)
        // COW-allocate slot B so ckpt0 holds slot A exclusively (rc[A]=1) and live state is slot B.
        CHECK(pool.prepare_write(s, 16).has_value());
        CHECK(pool.commit_tokens(s, make_tokens(8, 2)));
        CHECK(pool.save_checkpoint(s)); // ckpt1 on slot B (rc[B]=2)
        // Now max_state_slots=2 is 100% full (slot A exclusive in ckpt0, slot B shared live+ckpt1),
        // and session `s` is IDLE & UNPINNED (!active && !pinned).
        CHECK(!pool.inspect_session(s)->active && !pool.inspect_session(s)->pinned);
        CHECK(pool.stats().free_state_slots == 0);
        // Calling prepare_write() needs a COW state slot -> temporarily marks `s` active and
        // evicts `s`'s own ckpt0 (slot A, tier-1) to satisfy the allocation!
        auto wp = pool.prepare_write(s, 24);
        CHECK(wp.has_value());
        CHECK(wp->state_copy.has_value());
        assert_pool_invariants(pool);
        const auto snap = pool.capacity_snapshot();
        CHECK(snap.active_or_pinned_pages == 0);
        CHECK(snap.reclaimable_idle_state_slots == 2);
        CHECK(pool.commit_tokens(s, make_tokens(8, 3)));
        assert_pool_invariants(pool);
    }
    {
        // Case B: last-resort shared active-checkpoint eviction on an idle unpinned session
        // during prepare_write() (all 3 slots occupied: A shared by s1.ckpt & s2.ckpt,
        // B shared by idle s1.live & active s3.live, C held by active s2.live).
        SessionPool pool(SessionPoolConfig{
            .max_pages = 16,
            .max_state_slots = 3,
            .page_tokens = 16,
            .config_hash = 0x566B,
            .enable_checkpoints = true,
        });
        auto tok8 = make_tokens(8, 10);
        const SessionId s1 = pool.create_session(0x566B);
        CHECK(pool.prepare_write(s1, 8).has_value());
        CHECK(pool.commit_tokens(s1, tok8));
        CHECK(pool.save_checkpoint(s1)); // s1.ckpt = A (rc[A]=2)

        const SessionId s2 = pool.create_session(0x566B);
        const auto m = pool.lookup_prefix(tok8, 0x566B, s1);
        CHECK(m.kind == PrefixMatchKind::ExactResidentTail);
        CHECK(pool.attach_prefix(s2, m, tok8));
        CHECK(pool.save_checkpoint(s2)); // s2.ckpt = A (rc[A]=4)

        CHECK(pool.prepare_write(s1, 16).has_value()); // s1.live = B
        CHECK(pool.commit_tokens(s1, make_tokens(8, 11)));
        CHECK(pool.prepare_write(s2, 16).has_value()); // s2.live = C (rc[A]=2: s1.ckpt + s2.ckpt)
        CHECK(pool.commit_tokens(s2, make_tokens(8, 12)));
        CHECK(pool.set_active(s2, true));

        const SessionId s3 = pool.fork_session(s1); // s3.live = B (rc[B]=2)
        CHECK(s3 != kInvalidSession);
        CHECK(pool.set_active(s3, true));
        CHECK(!pool.inspect_session(s1)->active && !pool.inspect_session(s1)->pinned);
        CHECK(pool.stats().free_state_slots == 0);

        // prepare_write(s1) temporarily activates s1 -> all 3 sessions are active,
        // forcing the last-resort active shared-checkpoint eviction loop on s1 & s2!
        auto wp = pool.prepare_write(s1, 24);
        CHECK(wp.has_value());
        CHECK(wp->state_copy.has_value());
        assert_pool_invariants(pool);
        CHECK(!pool.inspect_session(s1)->active);
        CHECK(pool.commit_tokens(s1, make_tokens(8, 13)));
        assert_pool_invariants(pool);
    }

    // 3. Large KV pool (2048 pages, 64 state slots) micro-benchmarks:
    //    - match_prefix@64K (AlignedPrefixHit + ExactResidentTail multi-session)
    //    - prepare_write@128K steady-state
    //    - capacity_snapshot@2048p
    //    - LRU eviction under pressure@2048p
    constexpr uint64_t kCfgHash = 0x64C0;
    constexpr size_t kLargeMaxPages = 2048;
    constexpr size_t kLargeMaxStates = 64;
    constexpr size_t kPageTok = SessionGeometry::kPageTokens; // 2112
    constexpr size_t k64KFullPages = 30;                      // 63,360 tokens (~64K)
    constexpr size_t k64KTokens = k64KFullPages * kPageTok + 512; // 63,872 tokens

    SessionPool pool(SessionPoolConfig{
        .max_pages = kLargeMaxPages,
        .max_state_slots = kLargeMaxStates,
        .config_hash = kCfgHash,
        .enable_prefix_cache = true,
        .enable_resident_tail = true,
        .enable_checkpoints = true,
    });

    // Populate 16 idle sessions sharing a 32K system prefix + distinct 32K tails (~496 pages total).
    auto shared_sys = make_tokens(15 * kPageTok, 700);
    std::vector<std::vector<int32_t>> session_prompts;
    std::vector<SessionId> idle_sids;
    session_prompts.reserve(16);
    idle_sids.reserve(16);
    for (int i = 0; i < 16; ++i) {
        std::vector<int32_t> p = shared_sys;
        auto tail = make_tokens(k64KTokens - shared_sys.size(), 800 + i);
        p.insert(p.end(), tail.begin(), tail.end());
        const SessionId sid = pool.create_session(kCfgHash);
        CHECK(pool.prepare_write(sid, p.size()).has_value());
        CHECK(pool.commit_tokens(sid, p));
        CHECK(pool.set_active(sid, false));
        session_prompts.push_back(std::move(p));
        idle_sids.push_back(sid);
    }

    // Create and destroy one 64K session so its 30 full pages sit in cached-free prefix cache.
    auto cached_64k = make_tokens(k64KTokens, 999);
    {
        const SessionId cs = pool.create_session(kCfgHash);
        CHECK(pool.prepare_write(cs, cached_64k.size()).has_value());
        CHECK(pool.commit_tokens(cs, cached_64k));
        CHECK(pool.destroy_session(cs));
    }
    assert_pool_invariants(pool);

    // 3a. match_prefix@64K (AlignedPrefixHit across 30 full pages + 16 live idle sessions scanned).
    constexpr size_t kMatchIters = 100;
    const auto mp0 = Clock::now();
    for (size_t i = 0; i < kMatchIters; ++i) {
        const auto m = pool.lookup_prefix(cached_64k, kCfgHash);
        CHECK(m.kind == PrefixMatchKind::AlignedPrefixHit);
        CHECK(m.matched_full_pages == k64KFullPages);
    }
    const auto mp1 = Clock::now();
    const double match_aligned_us =
        std::chrono::duration<double, std::micro>(mp1 - mp0).count() / static_cast<double>(kMatchIters);

    // 3b. match_prefix@64K (ExactResidentTail across 16 sessions sharing 32K prefix, no preferred_session).
    std::vector<int32_t> tail_probe = session_prompts[12];
    tail_probe.push_back(12345);
    const auto rt0 = Clock::now();
    for (size_t i = 0; i < kMatchIters; ++i) {
        const auto m = pool.lookup_prefix(tail_probe, kCfgHash);
        CHECK(m.kind == PrefixMatchKind::ExactResidentTail);
        CHECK(m.source_session == idle_sids[12]);
        CHECK(m.matched_tokens == k64KTokens);
    }
    const auto rt1 = Clock::now();
    const double match_tail_us =
        std::chrono::duration<double, std::micro>(rt1 - rt0).count() / static_cast<double>(kMatchIters);

    // 3c. prepare_write@128K steady-state decode + capacity_snapshot@2048p.
    constexpr size_t k128K = 131072;
    const SessionId active_sid = pool.create_session(kCfgHash);
    CHECK(pool.set_active(active_sid, true));
    auto tok_128k = make_tokens(k128K, 555);
    CHECK(pool.prepare_write(active_sid, k128K + 512).has_value());
    CHECK(pool.commit_tokens(active_sid, tok_128k));

    constexpr size_t kPrepIters = 2000;
    const auto pw0 = Clock::now();
    for (size_t i = 0; i < kPrepIters; ++i) {
        auto plan = pool.prepare_write(active_sid, k128K + 1);
        CHECK(plan.has_value());
        CHECK(plan->target_pages.size() == (k128K + 512 + kPageTok - 1) / kPageTok);
    }
    const auto pw1 = Clock::now();
    const double prep_128k_ns =
        std::chrono::duration<double, std::nano>(pw1 - pw0).count() / static_cast<double>(kPrepIters);

    constexpr size_t kSnapIters = 2000;
    size_t snap_sum = 0;
    const auto cs0 = Clock::now();
    for (size_t i = 0; i < kSnapIters; ++i) {
        const auto snap = pool.capacity_snapshot();
        snap_sum += snap.reclaimable_idle_pages;
        CHECK(snap.max_pages == kLargeMaxPages);
        CHECK(snap.active_or_pinned_pages == 63);
    }
    const auto cs1 = Clock::now();
    CHECK(snap_sum > 0);
    const double snap_2048_ns =
        std::chrono::duration<double, std::nano>(cs1 - cs0).count() / static_cast<double>(kSnapIters);

    // 3d. LRU eviction benchmark on full 2048-page pool: fill remaining pages with idle sessions, then churn.
    CHECK(pool.destroy_session(active_sid));
    while (pool.stats().free_pages >= 32 && pool.stats().free_state_slots >= 2) {
        const SessionId sid = pool.create_session(kCfgHash);
        auto p = make_tokens(32 * kPageTok, static_cast<int32_t>(sid + 2000));
        if (!pool.prepare_write(sid, p.size()).has_value()) {
            CHECK(pool.destroy_session(sid));
            break;
        }
        CHECK(pool.commit_tokens(sid, p));
        CHECK(pool.set_active(sid, false));
    }
    const size_t evicts_before = pool.stats().lru_page_evictions + pool.stats().lru_session_evictions;
    constexpr size_t kChurnSessions = 20;
    const auto ev0 = Clock::now();
    for (size_t i = 0; i < kChurnSessions; ++i) {
        const SessionId sid = pool.create_session(kCfgHash);
        auto wp = pool.prepare_write(sid, 64 * kPageTok);
        CHECK(wp.has_value());
        CHECK(pool.set_active(sid, false));
    }
    const auto ev1 = Clock::now();
    const size_t evicts_after = pool.stats().lru_page_evictions + pool.stats().lru_session_evictions;
    CHECK(evicts_after > evicts_before);
    const double churn_us =
        std::chrono::duration<double, std::micro>(ev1 - ev0).count() / static_cast<double>(kChurnSessions);
    assert_pool_invariants(pool);

    std::cout << "  [bench-sess] match_prefix@64K(aligned): " << match_aligned_us << " us"
              << " | match_prefix@64K(tail-16s): " << match_tail_us << " us"
              << " | prepare_write@128K: " << prep_128k_ns << " ns"
              << " | capacity_snapshot@2048p: " << snap_2048_ns << " ns"
              << " | lru_churn_64p@2048p: " << churn_us << " us\n";
}

void test_streaming_tail_visibility() {
    SessionPool pool(SessionPoolConfig{.max_pages = 2, .max_state_slots = 2});
    const auto tokens = make_tokens(7);
    const SessionId sid = pool.create_session();
    CHECK(pool.set_active(sid, true));
    CHECK(pool.set_pinned(sid, true));
    CHECK(pool.prepare_write(sid, tokens.size()).has_value());
    CHECK(pool.commit_tokens(sid, tokens));
    const auto hit = pool.lookup_prefix(tokens, 0, sid, false);
    CHECK(hit.source_session == sid);
    const auto epoch = pool.mutation_epoch();
    CHECK(pool.set_awaiting_delivery(sid, true));
    CHECK(pool.mutation_epoch() != epoch);
    CHECK(pool.capacity_snapshot().active_or_pinned_pages == 0);
    CHECK(!pool.prefix_reservation(hit).valid);
    CHECK(pool.fork_session(sid) == kInvalidSession);
    CHECK(pool.lookup_prefix(tokens, 0, sid, false).kind == PrefixMatchKind::Miss);
    CHECK(pool.lookup_prefix(make_tokens(10), 0, sid, false).kind == PrefixMatchKind::Miss);
    const auto dst = pool.create_session();
    CHECK(!pool.attach_prefix(dst, hit, tokens));
    CHECK(!pool.attach_prefix(sid, hit, tokens));
    CHECK(pool.set_awaiting_delivery(sid, false));
    CHECK(pool.lookup_prefix(tokens, 0, sid, false).source_session == sid);
    CHECK(pool.attach_prefix(dst, hit, tokens));
    CHECK(pool.set_awaiting_delivery(sid, true));
    CHECK(pool.destroy_session(sid));
    CHECK(!pool.set_awaiting_delivery(sid, false));
    assert_pool_invariants(pool);
}

void test_idle_full_tail_under_concurrent_forks() {
    for (const size_t n : {7u, 4135u}) {
        // Enough for the original, a longer preferred completion and eight
        // private tails. Full pages on the original remain shared.
        const size_t full = n / SessionGeometry::kPageTokens;
        SessionPool pool(SessionPoolConfig{.max_pages = 10 + 2 * full, .max_state_slots = 10});
        const auto prompt = make_tokens(n);
        const auto longer = make_tokens(n + 1);
        const SessionId source = pool.create_session();
        CHECK(pool.prepare_write(source, n).has_value());
        CHECK(pool.commit_tokens(source, prompt));
        const SessionId previous = pool.create_session();
        CHECK(pool.prepare_write(previous, n + 1).has_value());
        CHECK(pool.commit_tokens(previous, longer));

        SessionId sibling = kInvalidSession;
        for (int lane = 0; lane < 8; ++lane) {
            const auto hit = pool.lookup_prefix(prompt, 0, previous, false,
                                                /*require_idle_full_tail=*/true);
            CHECK(hit.kind == PrefixMatchKind::ExactResidentTail);
            CHECK(hit.source_session == source);
            CHECK(hit.matched_tokens == n);
            sibling = pool.create_session();
            CHECK(pool.set_active(sibling, true));
            CHECK(pool.attach_prefix(sibling, hit, prompt));
            const auto plan = pool.prepare_write(sibling, n + 1);
            CHECK(plan && plan->state_copy && plan->state_copy->src_slot == hit.state_slot);
            CHECK(plan->page_copies.size() == 1);
            CHECK(plan->page_copies.front().src_page == hit.shared_pages.back());
            CHECK(pool.lookup_prefix(prompt, 0, previous, false).source_session == sibling);
            CHECK(pool.lookup_prefix(prompt, 0, sibling, false, true).source_session == source);
            assert_pool_invariants(pool);
        }
        CHECK(pool.stats().total_prefix_lookups == 0);
        CHECK(pool.stats().lru_session_evictions == 0);
        CHECK(pool.stats().free_pages == 0);
        CHECK(pool.stats().free_state_slots == 0);
        CHECK(pool.destroy_session(previous));
        CHECK(pool.lookup_prefix(longer, 0, sibling, false, true).source_session == sibling);
        const auto epoch = pool.mutation_epoch();
        CHECK(pool.set_active(source, true));
        CHECK(pool.mutation_epoch() != epoch);
        CHECK(pool.lookup_prefix(prompt, 0, source, false, true).kind !=
              PrefixMatchKind::ExactResidentTail);
        assert_pool_invariants(pool);
    }
}

void test_lookup_prefix_preferred_no_mask_and_record_stats() {
    SessionPool pool(SessionPoolConfig{
        .max_pages = 32,
        .max_state_slots = 16,
        .page_tokens = 64,
        .config_hash = 0xCAFE,
        .enable_prefix_cache = true,
        .enable_resident_tail = true,
        .enable_checkpoints = true,
    });

    // Build a 400-token conversation:
    // - short_sid has the 100-token ancestor prefix (passed as preferred_session!)
    // - long_sid  has the 350-token extended resident tail
    auto full_prompt = make_tokens(400, 42);
    const std::vector<int32_t> short_toks(full_prompt.begin(), full_prompt.begin() + 100);
    const std::vector<int32_t> long_toks(full_prompt.begin(), full_prompt.begin() + 350);

    const SessionId short_sid = pool.create_session(0xCAFE);
    CHECK(pool.prepare_write(short_sid, short_toks.size()).has_value());
    CHECK(pool.commit_tokens(short_sid, short_toks));
    CHECK(pool.set_active(short_sid, false));

    const SessionId long_sid = pool.create_session(0xCAFE);
    CHECK(pool.prepare_write(long_sid, long_toks.size()).has_value());
    CHECK(pool.commit_tokens(long_sid, long_toks));
    CHECK(pool.set_active(long_sid, false));

    const uint64_t epoch_before_reads = pool.mutation_epoch();

    // 1. 回归检查：传入较短祖先作为 preferred_session 绝不能掩盖更长的 long_sid；
    //    同时验证 record_stats=false 时，探测查询后统计计数仍保持为 0。
    const PrefixMatch probe =
        pool.lookup_prefix(full_prompt, 0xCAFE, short_sid, /*record_stats=*/false);
    CHECK(probe.kind == PrefixMatchKind::ExactResidentTail);
    CHECK(probe.source_session == long_sid);
    CHECK(probe.matched_tokens == 350u);
    CHECK(probe.recompute_tokens == 50u);
    CHECK(pool.mutation_epoch() == epoch_before_reads);

    const SessionStats st0 = pool.stats();
    CHECK(st0.total_prefix_lookups == 0u);
    CHECK(st0.resident_tail_hits == 0u);
    CHECK(st0.prefix_hits == 0u);
    CHECK(st0.prefix_tokens_matched == 0u);

    // 2. Repeated planning probes (e.g. queued across 5 ticks) keep stats at 0.
    for (int tick = 0; tick < 5; ++tick) {
        const PrefixMatch p2 =
            pool.lookup_prefix(full_prompt, 0xCAFE, short_sid, /*record_stats=*/false);
        CHECK(p2.source_session == long_sid && p2.matched_tokens == 350u);
    }
    CHECK(pool.stats().prefix_hits == 0u);

    // 3. Reusing cached match records exact 1x metrics (no 2.0x inflation!).
    pool.record_prefix_match_stats(probe);
    const SessionStats st1 = pool.stats();
    CHECK(st1.total_prefix_lookups == 1u);
    CHECK(st1.resident_tail_hits == 1u);
    CHECK(st1.prefix_hits == 1u);
    CHECK(st1.prefix_tokens_matched == 350u);

    // 4. Exact full-prompt match on preferred_session still returns preferred_session cleanly.
    const PrefixMatch exact_pref =
        pool.lookup_prefix(short_toks, 0xCAFE, short_sid, /*record_stats=*/true);
    CHECK(exact_pref.kind == PrefixMatchKind::ExactResidentTail);
    CHECK(exact_pref.source_session == short_sid);
    CHECK(exact_pref.matched_tokens == 100u);
    CHECK(pool.stats().prefix_hits == 2u);
    CHECK(pool.stats().prefix_tokens_matched == 450u);

    // 5. Mutations & internal evictions strictly bump mutation_epoch() (so cached planner
    //    matches invalidate if any eviction or scratch alloc reclaimed a checkpoint/prefix page).
    const SessionId new_sid = pool.create_session(0xCAFE);
    CHECK(pool.mutation_epoch() > epoch_before_reads);
    const uint64_t epoch_after_create = pool.mutation_epoch();
    CHECK(pool.destroy_session(new_sid));
    CHECK(pool.mutation_epoch() > epoch_after_create);

    // Trigger checkpoint eviction via allocate_scratch_state_slot() and cached-page eviction:
    // both MUST bump mutation_epoch()!
    {
        SessionPool ev_pool(SessionPoolConfig{
            .max_pages = 2,
            .max_state_slots = 2,
            .page_tokens = 16,
            .config_hash = 0xBEEF,
            .enable_prefix_cache = true,
            .enable_resident_tail = true,
            .enable_checkpoints = true,
        });
        const SessionId s0 = ev_pool.create_session(0xBEEF);
        CHECK(ev_pool.prepare_write(s0, 32).has_value());
        CHECK(ev_pool.commit_tokens(s0, make_tokens(16, 1)));
        CHECK(ev_pool.save_checkpoint(s0));
        // Mutate s0 so checkpoint slot != active slot (uses all 2 state slots).
        CHECK(ev_pool.prepare_write(s0, 32).has_value());
        CHECK(ev_pool.commit_tokens(s0, make_tokens(8, 2)));
        CHECK(ev_pool.set_active(s0, true));
        const uint64_t ep_before_ckpt_evict = ev_pool.mutation_epoch();
        const StateSlotId sc = ev_pool.allocate_scratch_state_slot();
        CHECK(sc != kInvalidStateSlot);
        CHECK(ev_pool.mutation_epoch() > ep_before_ckpt_evict);
        CHECK(ev_pool.release_scratch_state_slot(sc));
        CHECK(ev_pool.destroy_session(s0));

        // Now cached-free prefix page exists; evict_lru_pages must bump mutation_epoch().
        const uint64_t ep_before_page_evict = ev_pool.mutation_epoch();
        CHECK(ev_pool.evict_lru_pages(2) >= 1u);
        CHECK(ev_pool.mutation_epoch() > ep_before_page_evict);
        assert_pool_invariants(ev_pool);
    }

    assert_pool_invariants(pool);
}

void test_session_anchor_index_batch_commit_and_shared_prefix() {
    // 1. 验证 O(1) 锚点哈希索引与暴力线性扫描结果完全一致，覆盖：
    //    - 64 个包含不同前缀、短尾 (<16) 与长尾 (>=16) 的会话
    //    - 分叉、检查点、回滚、回收与 config_hash 隔离。
    SessionPoolConfig cfg{};
    cfg.page_tokens = 16;
    cfg.max_pages = 512;
    cfg.max_state_slots = 128;
    cfg.enable_prefix_cache = true;
    cfg.enable_resident_tail = true;
    cfg.enable_checkpoints = true;
    SessionPool pool(cfg);

    struct RefSess {
        SessionId sid = kInvalidSession;
        uint64_t cfg_hash = 0;
        std::vector<int32_t> tokens;
        bool has_ckpt = false;
        size_t ckpt_pos = 0;
    };
    std::vector<RefSess> refs;
    constexpr uint64_t kCfgA = 0xA1B2ULL;
    constexpr uint64_t kCfgB = 0xC3D4ULL;

    for (size_t i = 0; i < 64; ++i) {
        const uint64_t ch = (i % 5 == 0) ? kCfgB : kCfgA;
        const SessionId sid = pool.create_session(ch);
        std::vector<int32_t> toks;
        if (i < 8) {
            // Short (<16) sessions testing short_anchor_buckets_.
            const size_t n = 1 + i * 2; // 1,3,5,7,9,11,13,15
            toks.reserve(n);
            for (size_t t = 0; t < n; ++t) toks.push_back(static_cast<int32_t>(500 + (i % 3) + t));
        } else if (i < 16) {
            // Shared 24-token system prompt + unique suffix (tests collision & shared boundary!).
            for (size_t t = 0; t < 24; ++t) toks.push_back(static_cast<int32_t>(9000 + t));
            for (size_t t = 0; t < 8 + i; ++t) toks.push_back(static_cast<int32_t>(100 + i * 31 + t));
        } else {
            // Distinct 16-token anchors.
            for (size_t t = 0; t < 20 + (i % 12); ++t) {
                toks.push_back(static_cast<int32_t>(i * 1000 + t));
            }
        }
        CHECK(pool.prepare_write(sid, toks.size()).has_value());
        CHECK(pool.commit_tokens(sid, toks));
        bool ckpt = false;
        size_t cpos = 0;
        if (i % 7 == 0 && toks.size() >= 10) {
            CHECK(pool.save_checkpoint(sid));
            ckpt = true;
            cpos = toks.size();
        }
        refs.push_back({sid, ch, toks, ckpt, cpos});
    }
    assert_pool_invariants(pool);

    // Fork a shared-system session and roll back past the 16-token anchor boundary.
    const SessionId forked = pool.fork_session(refs[10].sid);
    CHECK(forked != kInvalidSession);
    CHECK(pool.rollback(forked, 5)); // crosses >=16 -> <16 boundary!
    CHECK(pool.rollback(forked, 0)); // crosses <16 -> 0 (unindexed)!
    CHECK(pool.destroy_session(forked));
    assert_pool_invariants(pool);

    // Grow a short session across 15 -> 16 -> 17 boundary.
    const int32_t grow1 = 777;
    const SessionId short_sid = refs[7].sid; // len 15
    CHECK(pool.prepare_write(short_sid, 20).has_value());
    CHECK(pool.commit_tokens(short_sid, std::span<const int32_t>(&grow1, 1)));
    refs[7].tokens.push_back(grow1);
    const int32_t grow2 = 778;
    CHECK(pool.commit_tokens(short_sid, std::span<const int32_t>(&grow2, 1)));
    refs[7].tokens.push_back(grow2);
    assert_pool_invariants(pool);

    // 对每个参考提示词、未命中场景及错误的 config_hash 与线性扫描逐一核对结果完全一致。
    auto linear_best_tail = [&](std::span<const int32_t> prompt, uint64_t ch) -> size_t {
        size_t best = 0;
        for (const auto& r : refs) {
            if (r.cfg_hash != ch) continue;
            if (r.tokens.size() <= prompt.size() && r.tokens.size() > best &&
                std::equal(r.tokens.begin(), r.tokens.end(), prompt.begin())) {
                best = r.tokens.size();
            }
        }
        return best;
    };
    for (const auto& r : refs) {
        std::vector<int32_t> query = r.tokens;
        query.push_back(424242);
        const auto m = pool.lookup_prefix(query, r.cfg_hash, kInvalidSession, /*record_stats=*/false);
        const size_t exp = linear_best_tail(query, r.cfg_hash);
        CHECK(m.matched_tokens == exp);
    }
    const std::vector<int32_t> miss_q = {999991, 999992, 999993, 999994};
    CHECK(pool.lookup_prefix(miss_q, kCfgA, kInvalidSession, false).kind == PrefixMatchKind::Miss);

    // 2. find_shared_prefix_boundary: finds the 24-token shared system prompt across sessions 8..15
    //    (note i=10 has kCfgB, so kCfgB finds 1 match while unused 0xDEADULL finds 0).
    std::vector<int32_t> sys_query = refs[8].tokens;
    CHECK(pool.find_shared_prefix_boundary(sys_query, kCfgA, refs[8].sid, /*min_other=*/1) >= 24u);
    CHECK(pool.find_shared_prefix_boundary(sys_query, kCfgA, refs[8].sid, /*min_other=*/5) >= 24u);
    CHECK(pool.find_shared_prefix_boundary(sys_query, kCfgB, refs[8].sid, /*min_other=*/1) >= 24u);
    CHECK(pool.find_shared_prefix_boundary(sys_query, 0xDEADULL, refs[8].sid, /*min_other=*/1) == 0u);

    // 3. commit_tokens_batch: single-mutex commit matches sequential commit_tokens exactly.
    std::vector<SessionId> batch_sids;
    std::vector<std::array<int32_t, 1>> batch_toks(8);
    std::vector<CommitTokenBatchEntry> batch_entries(8);
    for (size_t i = 0; i < 8; ++i) {
        const SessionId sid = pool.create_session(kCfgA);
        CHECK(pool.prepare_write(sid, 16).has_value());
        batch_sids.push_back(sid);
        batch_toks[i][0] = static_cast<int32_t>(3000 + i);
        batch_entries[i] = CommitTokenBatchEntry{
            sid, std::span<const int32_t>(batch_toks[i].data(), 1), static_cast<int32_t>(4000 + i)};
    }
    std::string berr;
    size_t fail_idx = 999;
    CHECK(pool.commit_tokens_batch(batch_entries, &berr, &fail_idx));
    for (size_t i = 0; i < 8; ++i) {
        const auto v = pool.inspect_session(batch_sids[i]);
        CHECK(v.has_value() && v->committed_pos == 1u &&
              v->pending_token.has_value() && *v->pending_token == static_cast<int32_t>(4000 + i));
    }
    // Failure reporting test (invalid session id).
    const std::array<CommitTokenBatchEntry, 1> bad = {{
        CommitTokenBatchEntry{999999, std::span<const int32_t>(batch_toks[0].data(), 1), std::nullopt}
    }};
    CHECK(!pool.commit_tokens_batch(bad, &berr, &fail_idx) && fail_idx == 0u);
    assert_pool_invariants(pool);

    // 4. Microbench: S=64 lookup_prefix latency (1000 iterations).
    const std::vector<int32_t> bench_q = refs[21].tokens;
    const auto t0 = std::chrono::steady_clock::now();
    size_t sink = 0;
    for (int it = 0; it < 1000; ++it) {
        sink += pool.lookup_prefix(bench_q, refs[21].cfg_hash, kInvalidSession, false).matched_tokens;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ns_per_lookup =
        std::chrono::duration<double, std::nano>(t1 - t0).count() / 1000.0;
    CHECK(sink > 0);
    std::cout << "  [bench-sess] lookup_prefix@S=64 (anchor-hash): " << ns_per_lookup
              << " ns/lookup\n";
}

void test_http_worker_pool_and_protocol_hardening() {
    // 1. Persistent worker pool reuses threads across separate Connection: close TCP sockets.
    {
        HttpServerConfig cfg{};
        cfg.bind_address = "127.0.0.1";
        cfg.port = 0;
        cfg.max_concurrent_connections = 4;
        cfg.enable_keep_alive = false;
        HttpServer server(cfg);

        std::mutex tid_mu;
        std::set<std::thread::id> seen_tids;
        server.set_completion_handler(
            [&](const CompletionRequest&, const HttpServer::StreamCallback&) {
                {
                    std::lock_guard<std::mutex> lk(tid_mu);
                    seen_tids.insert(std::this_thread::get_id());
                }
                GenerationResult res;
                res.id = "cmpl-pool";
                res.text = "ok";
                res.prompt_tokens = 1;
                res.completion_tokens = 1;
                res.finish_reason = "stop";
                return res;
            });

        std::string err;
        CHECK(server.start(&err));
        const uint16_t port = server.bound_port();
        CHECK(port != 0);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);

        const std::string body = R"({"prompt":"hi","max_tokens":1,"stream":false})";
        const std::string req =
            "POST /v1/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n"
            "Connection: close\r\n\r\n" + body;

        constexpr int kSeqConns = 12;
        for (int i = 0; i < kSeqConns; ++i) {
            const int s = ::socket(AF_INET, SOCK_STREAM, 0);
            CHECK(s >= 0);
            CHECK(::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
            CHECK(::send(s, req.data(), req.size(), MSG_NOSIGNAL) ==
                  static_cast<ssize_t>(req.size()));
            const std::string resp = read_all_fd(s);
            ::close(s);
            CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos);
        }

        const size_t pool_sz = server.worker_pool_size();
        CHECK(pool_sz >= 1u && pool_sz <= cfg.max_concurrent_connections);
        {
            std::lock_guard<std::mutex> lk(tid_mu);
            CHECK(!seen_tids.empty() && seen_tids.size() <= pool_sz &&
                  seen_tids.size() < static_cast<size_t>(kSeqConns));
        }

        bool idle = false;
        for (int attempt = 0; attempt < 50; ++attempt) {
            if (server.tracked_connection_threads() == 0) {
                idle = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(idle);

        server.stop();
        CHECK(server.worker_pool_size() == 0u);
        CHECK(server.tracked_connection_threads() == 0u);
    }

    // 2. HTTP/1.1 解析与帧边界安全加固：拒绝同时携带 CL+TE、不支持的 Transfer-Encoding、
    //    超大 chunked trailer，以及单次解析处理畸形 JSON。
    {
        HttpRequest parsed;
        std::string perr;
        CHECK(!parse_http_request(
            "POST /v1/completions HTTP/1.1\r\nHost: x\r\n"
            "Content-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n{}",
            parsed, perr));
        CHECK(!parse_http_request(
            "POST /v1/completions HTTP/1.1\r\nHost: x\r\n"
            "Transfer-Encoding: gzip\r\n\r\n{}",
            parsed, perr));

        HttpServerConfig cfg{};
        cfg.port = 0;
        cfg.max_header_bytes = 256;
        cfg.max_body_bytes = 4096;
        HttpServer server(cfg);
        server.set_completion_handler(
            [](const CompletionRequest&, const HttpServer::StreamCallback&) {
                GenerationResult r;
                r.id = "cmpl-hdr";
                r.text = "ok";
                r.prompt_tokens = 1;
                r.completion_tokens = 1;
                r.finish_reason = "stop";
                return r;
            });

        // CL + TE smuggling -> 400 Bad Request.
        const std::string r_clte = roundtrip_socketpair(
            server,
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
        CHECK(r_clte.find("HTTP/1.1 400 Bad Request") != std::string::npos);

        // Unsupported Transfer-Encoding -> 501 Not Implemented.
        const std::string r_gzip = roundtrip_socketpair(
            server,
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Transfer-Encoding: gzip\r\n\r\n{}");
        CHECK(r_gzip.find("HTTP/1.1 501 Not Implemented") != std::string::npos);

        const std::string r_deflate = roundtrip_socketpair(
            server,
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Transfer-Encoding: deflate, chunked\r\n\r\n0\r\n\r\n");
        CHECK(r_deflate.find("HTTP/1.1 501 Not Implemented") != std::string::npos);

        // Duplicate chunked Transfer-Encoding -> 400 Bad Request.
        const std::string r_dup_te = roundtrip_socketpair(
            server,
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Transfer-Encoding: chunked, chunked\r\n\r\n0\r\n\r\n");
        CHECK(r_dup_te.find("HTTP/1.1 400 Bad Request") != std::string::npos);

        // Valid Transfer-Encoding: identity on GET -> 200 OK.
        const std::string r_ident = roundtrip_socketpair(
            server,
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Transfer-Encoding: identity\r\nConnection: close\r\n\r\n");
        CHECK(r_ident.find("HTTP/1.1 200 OK") != std::string::npos);

        // Valid chunked request with small trailer -> 200 OK.
        const std::string ok_body = R"({"prompt":"ok","max_tokens":1})";
        char hex_len[32];
        std::snprintf(hex_len, sizeof(hex_len), "%zx", ok_body.size());
        const std::string r_small_trailer = roundtrip_socketpair(
            server,
            std::string("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n") +
                hex_len + "\r\n" + ok_body + "\r\n0\r\nX-Trailer: ok\r\n\r\n");
        CHECK(r_small_trailer.find("HTTP/1.1 200 OK") != std::string::npos);

        // Oversized chunked trailer (> max_header_bytes = 256) -> 431.
        const std::string r_big_trailer = roundtrip_socketpair(
            server,
            std::string("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n") +
                hex_len + "\r\n" + ok_body + "\r\n0\r\nX-Trailer: " +
                std::string(400, 'T') + "\r\n\r\n");
        CHECK(r_big_trailer.find("HTTP/1.1 431 Request Header Fields Too Large") !=
              std::string::npos);

        // Unterminated oversized chunked trailer -> 431 immediately.
        const std::string r_unterm_trailer = roundtrip_socketpair(
            server,
            std::string("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                        "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n") +
                hex_len + "\r\n" + ok_body + "\r\n0\r\nX-Trailer: " +
                std::string(400, 'U'));
        CHECK(r_unterm_trailer.find("HTTP/1.1 431 Request Header Fields Too Large") !=
              std::string::npos);

        // Malformed JSON and non-object JSON return 400 Bad Request cleanly.
        const std::string r_bad_json = roundtrip_socketpair(
            server,
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Length: 9\r\nConnection: close\r\n\r\n{bad json");
        CHECK(r_bad_json.find("HTTP/1.1 400 Bad Request") != std::string::npos);

        const std::string r_arr_json = roundtrip_socketpair(
            server,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Length: 7\r\nConnection: close\r\n\r\n[1,2,3]");
        CHECK(r_arr_json.find("HTTP/1.1 400 Bad Request") != std::string::npos &&
              r_arr_json.find("request body must be a JSON object") != std::string::npos);
    }

    // 3. Keep-alive read deadline: keep_alive_timeout_ms applies ONLY while waiting for the
    //    first byte of the next request, then switches to read_timeout_ms for header/body read.
    {
        HttpServerConfig cfg{};
        cfg.bind_address = "127.0.0.1";
        cfg.port = 0;
        cfg.enable_keep_alive = true;
        cfg.keep_alive_timeout_ms = 120;
        cfg.read_timeout_ms = 2000;
        cfg.keep_alive_max_requests = 5;
        HttpServer server(cfg);
        server.set_completion_handler(
            [](const CompletionRequest& r, const HttpServer::StreamCallback&) {
                GenerationResult res;
                res.id = "cmpl-ka";
                res.text = r.prompt;
                res.prompt_tokens = 1;
                res.completion_tokens = 1;
                res.finish_reason = "stop";
                return res;
            });

        std::string err;
        CHECK(server.start(&err));
        const uint16_t port = server.bound_port();
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(fd >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
        CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

        auto read_one_http = [&](std::string& rx) -> std::string {
            char buf[2048];
            for (;;) {
                const size_t hend = rx.find("\r\n\r\n");
                if (hend != std::string::npos) {
                    const std::string_view head(rx.data(), hend);
                    size_t cl = 0;
                    const size_t cl_pos = head.find("Content-Length: ");
                    if (cl_pos != std::string_view::npos) {
                        const size_t start = cl_pos + 16;
                        const size_t end = head.find("\r\n", start);
                        cl = std::stoul(std::string(head.substr(start, end - start)));
                    }
                    const size_t total = hend + 4 + cl;
                    if (rx.size() >= total) {
                        std::string out = rx.substr(0, total);
                        rx.erase(0, total);
                        return out;
                    }
                }
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return {};
                rx.append(buf, static_cast<size_t>(n));
            }
        };

        std::string rx;
        const std::string req1 = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        CHECK(::send(fd, req1.data(), req1.size(), MSG_NOSIGNAL) ==
              static_cast<ssize_t>(req1.size()));
        const std::string resp1 = read_one_http(rx);
        CHECK(resp1.find("HTTP/1.1 200 OK") != std::string::npos &&
              resp1.find("Connection: keep-alive\r\n") != std::string::npos);

        // Wait 20ms (< keep_alive_timeout_ms=120ms), send headers + first byte of body,
        // then pause 220ms (> keep_alive_timeout_ms=120ms, < read_timeout_ms=2000ms)
        // before sending the rest of the body. Must succeed with 200 OK (not 408)!
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const std::string body2 = R"({"prompt":"slow-body-ok","max_tokens":1,"stream":false})";
        const std::string part1 =
            "POST /v1/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body2.size()) + "\r\n\r\n" +
            body2.substr(0, 1);
        const std::string part2 = body2.substr(1);
        CHECK(::send(fd, part1.data(), part1.size(), MSG_NOSIGNAL) ==
              static_cast<ssize_t>(part1.size()));
        std::this_thread::sleep_for(std::chrono::milliseconds(220));
        CHECK(::send(fd, part2.data(), part2.size(), MSG_NOSIGNAL) ==
              static_cast<ssize_t>(part2.size()));

        const std::string resp2 = read_one_http(rx);
        CHECK(resp2.find("HTTP/1.1 200 OK") != std::string::npos &&
              resp2.find("slow-body-ok") != std::string::npos);

        // Now stay idle with 0 bytes: keep_alive_timeout_ms (120ms) must close cleanly with EOF.
        const auto idle_t0 = std::chrono::steady_clock::now();
        std::string trailing = read_all_fd(fd);
        const auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - idle_t0)
                                 .count();
        ::close(fd);
        CHECK(trailing.empty());
        CHECK(idle_ms < 1500);
        server.stop();
    }

}

void test_session_checkpoint_hash_consistency_and_prepare_write_into() {
    constexpr uint64_t kCfg = 0xC0FFEE1234ULL;
    constexpr size_t kPage = SessionGeometry::kPageTokens;
    const auto full_stream = make_tokens(kPage * 3 + 500, 777);

    auto verify_ckpts_match_reference = [&](const SessionPool& pool, SessionId sid,
                                            const std::vector<int32_t>& tokens) {
        const auto ckpts = pool.session_checkpoints(sid);
        CHECK(!ckpts.empty());
        for (const auto& ckpt : ckpts) {
            CHECK(ckpt.committed_pos <= tokens.size());
            const uint64_t expected = SessionPool::hash_prefix_chained(
                kCfg, kPage, std::span<const int32_t>(tokens.data(), ckpt.committed_pos));
            CHECK(ckpt.prefix_hash == expected);
        }
    };

    // 1. Compare cached (enable_prefix_cache=true + checkpoint_interval) vs uncached pools,
    //    bulk vs 1-by-1/MTP commits, fork, attach_prefix, and rollback + re-commit.
    SessionPool pool_cached(SessionPoolConfig{
        .max_pages = 64,
        .max_state_slots = 32,
        .config_hash = kCfg,
        .enable_prefix_cache = true,
        .enable_resident_tail = true,
        .enable_checkpoints = true,
        .checkpoint_interval = 1000,
    });
    SessionPool pool_uncached(SessionPoolConfig{
        .max_pages = 64,
        .max_state_slots = 32,
        .config_hash = kCfg,
        .enable_prefix_cache = false,
        .enable_resident_tail = true,
        .enable_checkpoints = true,
        .checkpoint_interval = 0,
    });

    // Bulk session with explicit checkpoints at exact page boundaries and mid-page tails.
    const SessionId s_bulk = pool_cached.create_session(kCfg);
    const std::vector<size_t> stops = {50, kPage, kPage + 333, kPage * 2, kPage * 3, full_stream.size()};
    size_t prev = 0;
    for (size_t stop : stops) {
        CHECK(pool_cached.prepare_write(s_bulk, stop).has_value());
        CHECK(pool_cached.commit_tokens(
            s_bulk, std::span<const int32_t>(full_stream.data() + prev, stop - prev)));
        CHECK(pool_cached.save_checkpoint(s_bulk));
        prev = stop;
    }
    verify_ckpts_match_reference(pool_cached, s_bulk, full_stream);

    // Uncached pool (enable_prefix_cache=false): incremental ckpt hash matches bit-for-bit.
    const SessionId s_uncached = pool_uncached.create_session(kCfg);
    prev = 0;
    for (size_t stop : stops) {
        CHECK(pool_uncached.prepare_write(s_uncached, stop).has_value());
        CHECK(pool_uncached.commit_tokens(
            s_uncached, std::span<const int32_t>(full_stream.data() + prev, stop - prev)));
        CHECK(pool_uncached.save_checkpoint(s_uncached));
        prev = stop;
    }
    verify_ckpts_match_reference(pool_uncached, s_uncached, full_stream);

    // Fork at kPage + 333, extend to full_stream.size(), checkpoint, verify identical hash.
    const SessionId s_fork_parent = pool_cached.create_session(kCfg);
    CHECK(pool_cached.prepare_write(s_fork_parent, kPage + 333).has_value());
    CHECK(pool_cached.commit_tokens(
        s_fork_parent, std::span<const int32_t>(full_stream.data(), kPage + 333)));
    const SessionId s_fork_child = pool_cached.fork_session(s_fork_parent);
    CHECK(s_fork_child != kInvalidSession);
    CHECK(pool_cached.prepare_write(s_fork_child, full_stream.size()).has_value());
    CHECK(pool_cached.commit_tokens(
        s_fork_child,
        std::span<const int32_t>(full_stream.data() + kPage + 333,
                                 full_stream.size() - (kPage + 333))));
    CHECK(pool_cached.save_checkpoint(s_fork_child));
    verify_ckpts_match_reference(pool_cached, s_fork_child, full_stream);

    // Rollback across page boundaries, re-commit identical tokens, checkpoint, verify identical hash.
    CHECK(pool_cached.rollback(s_fork_child, 500));
    CHECK(pool_cached.prepare_write(s_fork_child, full_stream.size()).has_value());
    CHECK(pool_cached.commit_tokens(
        s_fork_child,
        std::span<const int32_t>(full_stream.data() + 500, full_stream.size() - 500)));
    CHECK(pool_cached.save_checkpoint(s_fork_child));
    verify_ckpts_match_reference(pool_cached, s_fork_child, full_stream);

    // Attach prefix from s_bulk (CheckpointStateHit / ExactResidentTail) + checkpoint.
    const SessionId s_attached = pool_cached.create_session(kCfg);
    const auto match = pool_cached.lookup_prefix(full_stream, kCfg, s_bulk, false);
    CHECK(match.matched_tokens == full_stream.size());
    CHECK(pool_cached.attach_prefix(s_attached, match, full_stream));
    CHECK(pool_cached.save_checkpoint(s_attached));
    verify_ckpts_match_reference(pool_cached, s_attached, full_stream);

    // 2. prepare_write_into steady-state fast path reuses WritePlan buffer without reallocation,
    //    and matches prepare_write across page-boundary appends and COW.
    const SessionId s_reuse = pool_uncached.create_session(kCfg);
    WritePlan reusable_plan;
    reusable_plan.target_pages.reserve(16);
    CHECK(pool_uncached.prepare_write_into(s_reuse, kPage + 10, reusable_plan));
    CHECK(reusable_plan.target_pages.size() == 2u);
    CHECK(pool_uncached.commit_tokens(
        s_reuse, std::span<const int32_t>(full_stream.data(), kPage)));

    const PageId* stable_ptr = reusable_plan.target_pages.data();
    for (size_t step = 0; step < 8; ++step) {
        CHECK(pool_uncached.prepare_write_into(s_reuse, kPage + step + 1, reusable_plan));
        CHECK(reusable_plan.page_copies.empty());
        CHECK(!reusable_plan.state_copy.has_value());
        CHECK(reusable_plan.newly_allocated_pages.empty());
        CHECK(reusable_plan.target_pages.size() == 2u);
        CHECK(reusable_plan.target_pages.data() == stable_ptr);
        CHECK(pool_uncached.commit_tokens(
            s_reuse, std::span<const int32_t>(full_stream.data() + kPage + step, 1)));
    }
    // Crossing into page 3 via prepare_write_into allocates 1 new page cleanly.
    CHECK(pool_uncached.prepare_write_into(s_reuse, kPage * 2 + 5, reusable_plan));
    CHECK(reusable_plan.target_pages.size() == 3u);
    CHECK(reusable_plan.newly_allocated_pages.size() == 1u);

    assert_pool_invariants(pool_cached);
    assert_pool_invariants(pool_uncached);
}

q4::test::ScopedFd connect_loopback_fd(uint16_t port) {
    q4::test::ScopedFd fd(::socket(AF_INET, SOCK_STREAM, 0));
    CHECK(static_cast<bool>(fd));
    timeval tv{};
    tv.tv_sec = 5;
    tv.tv_usec = 0;
    (void)::setsockopt(fd.get(), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd.get(), SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    CHECK(::connect(fd.get(), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    return fd;
}

bool send_all_raw(int fd, std::string_view data) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

std::string read_one_http_response(int fd, std::string& rx, bool expect_body = true) {
    char buf[4096];
    for (;;) {
        const size_t hend = rx.find("\r\n\r\n");
        if (hend != std::string::npos) {
            size_t cl = 0;
            if (expect_body) {
                const std::string_view head(rx.data(), hend);
                const size_t cl_pos = head.find("Content-Length: ");
                if (cl_pos != std::string_view::npos) {
                    const size_t start = cl_pos + 16;
                    const size_t end = head.find("\r\n", start);
                    const std::string_view cl_sv =
                        (end == std::string_view::npos) ? head.substr(start)
                                                        : head.substr(start, end - start);
                    cl = std::stoul(std::string(cl_sv));
                }
            }
            const size_t total = hend + 4 + cl;
            if (rx.size() >= total) {
                std::string out = rx.substr(0, total);
                rx.erase(0, total);
                return out;
            }
        }
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return {};
        }
        if (n == 0) return {};
        rx.append(buf, static_cast<size_t>(n));
    }
}

bool wait_for_zero_tracked_threads(const HttpServer& server, int max_ms = 2000) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(max_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (server.tracked_connection_threads() == 0) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return server.tracked_connection_threads() == 0;
}

std::string roundtrip_socketpair_best_effort(HttpServer& server, std::string_view raw_req) {
    int fds[2]{-1, -1};
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    q4::test::ScopedFd client_fd(fds[0]);
    q4::test::ScopedFd server_fd(fds[1]);
    std::thread srv([&]() {
        server.serve_connection(server_fd.get());
        server_fd.reset();
    });
    try {
        (void)send_all_raw(client_fd.get(), raw_req);
        (void)::shutdown(client_fd.get(), SHUT_WR);
        std::string resp = read_all_fd(client_fd.get());
        client_fd.reset();
        srv.join();
        return resp;
    } catch (...) {
        client_fd.reset();
        if (srv.joinable()) srv.join();
        throw;
    }
}

void test_epoll_concurrent_idle_keep_alive_isolation() {
    HttpServerConfig cfg{};
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.enable_keep_alive = true;
    cfg.keep_alive_timeout_ms = 5000;
    cfg.max_concurrent_connections = 32;
    HttpServer server(cfg);

    server.set_completion_handler(
        [](const CompletionRequest& req, const HttpServer::StreamCallback&) {
            GenerationResult res;
            res.id = "cmpl-epoll-ka";
            res.text = req.prompt.empty() ? "ok" : req.prompt;
            res.prompt_tokens = 1;
            res.completion_tokens = 1;
            res.finish_reason = "stop";
            return res;
        });

    std::string err;
    CHECK(server.start(&err));
    const uint16_t port = server.bound_port();
    CHECK(port != 0);

    // 1. Open 12 concurrent Keep-Alive connections, complete one GET /health on each,
    //    and keep all 12 sockets open and idle.
    constexpr size_t kIdleConns = 12;
    std::vector<q4::test::ScopedFd> idle_fds;
    idle_fds.reserve(kIdleConns);
    std::vector<std::string> idle_rxs(kIdleConns);
    const std::string health_req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";

    for (size_t i = 0; i < kIdleConns; ++i) {
        q4::test::ScopedFd fd = connect_loopback_fd(port);
        CHECK(send_all_raw(fd.get(), health_req));
        const std::string resp = read_one_http_response(fd.get(), idle_rxs[i]);
        CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(resp.find("Connection: keep-alive\r\n") != std::string::npos);
        idle_fds.push_back(std::move(fd));
    }

    // 2. Idle Keep-Alive connections must be parked in epoll and hold 0 worker threads.
    CHECK(wait_for_zero_tracked_threads(server, 2000));

    // 3. While all 12 idle connections remain open, issue 8 concurrent POST /v1/completions.
    constexpr size_t kBurstClients = 8;
    std::vector<uint8_t> burst_ok(kBurstClients, 0);
    std::vector<std::thread> clients;
    clients.reserve(kBurstClients);
    const auto burst_t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < kBurstClients; ++i) {
        clients.emplace_back([&, i]() {
            try {
                q4::test::ScopedFd fd = connect_loopback_fd(port);
                const std::string body =
                    "{\"prompt\":\"burst-" + std::to_string(i) +
                    "\",\"max_tokens\":1,\"stream\":false}";
                const std::string req =
                    "POST /v1/completions HTTP/1.1\r\n"
                    "Host: 127.0.0.1\r\n"
                    "Content-Type: application/json\r\n"
                    "Content-Length: " + std::to_string(body.size()) + "\r\n"
                    "Connection: close\r\n\r\n" + body;
                if (!send_all_raw(fd.get(), req)) return;
                const std::string resp = read_all_fd(fd.get());
                burst_ok[i] = ((resp.find("HTTP/1.1 200 OK") != std::string::npos) &&
                               (resp.find("\"text\":\"burst-" + std::to_string(i) + "\"") !=
                                std::string::npos))
                                  ? 1u
                                  : 0u;
            } catch (...) {
                burst_ok[i] = 0;
            }
        });
    }
    for (auto& t : clients) {
        t.join();
    }
    const auto burst_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - burst_t0)
                              .count();
    for (size_t i = 0; i < kBurstClients; ++i) {
        CHECK(burst_ok[i]);
    }
    CHECK(burst_ms < 3000);

    // 4. Verify an originally idle Keep-Alive connection can still serve a second request.
    const std::string body2 = R"({"prompt":"reused-ka","max_tokens":1,"stream":false})";
    const std::string req2 =
        "POST /v1/completions HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(body2.size()) + "\r\n"
        "Connection: close\r\n\r\n" + body2;
    CHECK(send_all_raw(idle_fds[0].get(), req2));
    const std::string resp2 = read_one_http_response(idle_fds[0].get(), idle_rxs[0]);
    CHECK(resp2.find("HTTP/1.1 200 OK") != std::string::npos);
    CHECK(resp2.find("\"text\":\"reused-ka\"") != std::string::npos);

    idle_fds.clear();
    server.stop();
    CHECK(!server.is_running());
}

void test_graceful_shutdown_idle_keep_alive_silent_eof() {
    HttpServerConfig cfg{};
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.enable_keep_alive = true;
    cfg.keep_alive_timeout_ms = 5000;
    HttpServer server(cfg);

    std::string err;
    CHECK(server.start(&err));
    const uint16_t port = server.bound_port();
    CHECK(port != 0);

    q4::test::ScopedFd fd = connect_loopback_fd(port);
    const std::string req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    CHECK(send_all_raw(fd.get(), req));
    std::string rx;
    const std::string resp = read_one_http_response(fd.get(), rx);
    CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos);
    CHECK(resp.find("Connection: keep-alive\r\n") != std::string::npos);
    CHECK(rx.empty());

    // Wait for connection to return to the epoll reactor as idle Keep-Alive.
    CHECK(wait_for_zero_tracked_threads(server, 2000));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    // Graceful shutdown must close idle Keep-Alive sockets with exact 0-byte clean EOF (no 503).
    server.stop();

    std::string trailing;
    char buf[256];
    bool got_clean_eof = false;
    for (;;) {
        const ssize_t n = ::recv(fd.get(), buf, sizeof(buf), 0);
        if (n == 0) {
            got_clean_eof = true;
            break;
        }
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        trailing.append(buf, static_cast<size_t>(n));
    }
    CHECK(got_clean_eof);
    CHECK(trailing.empty());
    CHECK(trailing.find("503") == std::string::npos);
}

void test_tcp_fin_half_close_cancels_before_first_token() {
    for (bool stream : {false, true}) {
        HttpServerConfig cfg{};
        cfg.bind_address = "127.0.0.1";
        cfg.port = 0;
        cfg.enable_keep_alive = false;
        cfg.shutdown_drain_timeout_ms = 2000;
        HttpServer server(cfg);

        std::promise<void> entered_promise;
        std::future<void> entered_future = entered_promise.get_future();
        std::promise<void> exited_promise;
        std::future<void> exited_future = exited_promise.get_future();
        std::atomic<bool> entered_once{false};
        std::atomic<bool> initial_not_cancelled{false};
        std::atomic<bool> observed_cancelled{false};

        server.set_completion_handler(
            [&](const CompletionRequest& req, const HttpServer::StreamCallback&) {
                const bool init_ok = static_cast<bool>(req.is_cancelled) && !req.is_cancelled();
                initial_not_cancelled.store(init_ok, std::memory_order_release);
                if (!entered_once.exchange(true, std::memory_order_acq_rel)) {
                    entered_promise.set_value();
                }
                const auto deadline =
                    std::chrono::steady_clock::now() + std::chrono::seconds(2);
                bool cancelled = false;
                while (std::chrono::steady_clock::now() < deadline) {
                    if (req.is_cancelled && req.is_cancelled()) {
                        cancelled = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                observed_cancelled.store(cancelled, std::memory_order_release);
                GenerationResult res;
                res.id = "cmpl-fin";
                res.finish_reason = cancelled ? "cancelled" : "stop";
                exited_promise.set_value();
                return res;
            });

        std::string err;
        CHECK(server.start(&err));
        const uint16_t port = server.bound_port();
        CHECK(port != 0);

        q4::test::ScopedFd client_fd = connect_loopback_fd(port);
        const std::string body =
            stream ? R"({"prompt":"fin-stream","max_tokens":8,"stream":true})"
                   : R"({"prompt":"fin-sync","max_tokens":8,"stream":false})";
        const std::string req =
            "POST /v1/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n"
            "Connection: close\r\n\r\n" + body;
        CHECK(send_all_raw(client_fd.get(), req));

        CHECK(entered_future.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
        // Send TCP FIN via close() before any first token is produced.
        client_fd.reset();

        CHECK(exited_future.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
        CHECK(initial_not_cancelled.load(std::memory_order_acquire));
        CHECK(observed_cancelled.load(std::memory_order_acquire));
        CHECK(wait_for_zero_tracked_threads(server, 2000));

        server.stop();
        CHECK(!server.is_running());
    }
}

void test_rfc9112_http_boundaries_and_ping_auth() {
    // (a), (b), (c): RFC 9112 obs-fold/colon-whitespace, conflicting Content-Length, HTTP/2.0 -> 505.
    {
        HttpServerConfig cfg{};
        cfg.bind_address = "127.0.0.1";
        cfg.port = 0;
        HttpServer server(cfg);
        std::string err;
        CHECK(server.start(&err));
        const uint16_t port = server.bound_port();
        CHECK(port != 0);

        auto tcp_exchange = [&](std::string_view raw) -> std::string {
            q4::test::ScopedFd fd = connect_loopback_fd(port);
            CHECK(send_all_raw(fd.get(), raw));
            return read_all_fd(fd.get());
        };

        // (a) Whitespace before colon -> 400 Bad Request.
        const std::string r_ws_colon = tcp_exchange(
            "POST /v1/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Length : 2\r\n\r\n{}");
        CHECK(r_ws_colon.find("HTTP/1.1 400 Bad Request") != std::string::npos);

        // (b) Conflicting double Content-Length -> 400 Bad Request.
        const std::string r_dup_cl = tcp_exchange(
            "POST /v1/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Length: 5\r\n"
            "Content-Length: 6\r\n\r\nhello");
        CHECK(r_dup_cl.find("HTTP/1.1 400 Bad Request") != std::string::npos);

        // (c) Unsupported HTTP version -> 505 HTTP Version Not Supported.
        const std::string r_http2 = tcp_exchange(
            "GET /health HTTP/2.0\r\n"
            "Host: 127.0.0.1\r\n\r\n");
        CHECK(r_http2.find("HTTP/1.1 505 HTTP Version Not Supported") != std::string::npos);

        server.stop();
    }

    // (d) Pipelining under tight max_body_bytes = 64 must NOT falsely trigger 413.
    {
        HttpServerConfig cfg{};
        cfg.bind_address = "127.0.0.1";
        cfg.port = 0;
        cfg.max_body_bytes = 64;
        cfg.enable_keep_alive = true;
        cfg.keep_alive_timeout_ms = 5000;
        HttpServer server(cfg);
        server.set_completion_handler(
            [](const CompletionRequest& req, const HttpServer::StreamCallback&) {
                GenerationResult res;
                res.id = "cmpl-pipe";
                res.text = req.prompt;
                res.prompt_tokens = 1;
                res.completion_tokens = 1;
                res.finish_reason = "stop";
                return res;
            });

        std::string err;
        CHECK(server.start(&err));
        const uint16_t port = server.bound_port();
        CHECK(port != 0);

        const std::string body1 = R"({"prompt":"pipeline-req-1","max_tokens":1})";
        const std::string body2 = R"({"prompt":"pipeline-req-2","max_tokens":1})";
        CHECK(body1.size() <= cfg.max_body_bytes && body2.size() <= cfg.max_body_bytes);

        const std::string req1 =
            "POST /v1/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body1.size()) + "\r\n\r\n" + body1;
        const std::string req2 =
            "POST /v1/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body2.size()) + "\r\n"
            "Connection: close\r\n\r\n" + body2;
        const std::string pipelined = req1 + req2;
        CHECK(pipelined.size() > 2 * cfg.max_body_bytes);

        q4::test::ScopedFd fd = connect_loopback_fd(port);
        const ssize_t sent = ::send(fd.get(), pipelined.data(), pipelined.size(), MSG_NOSIGNAL);
        CHECK(sent == static_cast<ssize_t>(pipelined.size()));

        std::string rx;
        const std::string resp1 = read_one_http_response(fd.get(), rx);
        const std::string resp2 = read_one_http_response(fd.get(), rx);
        CHECK(resp1.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(resp1.find("\"text\":\"pipeline-req-1\"") != std::string::npos);
        CHECK(resp1.find("413") == std::string::npos);
        CHECK(resp2.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(resp2.find("\"text\":\"pipeline-req-2\"") != std::string::npos);
        CHECK(resp2.find("413") == std::string::npos);

        server.stop();
    }

    // (e) /ping is auth-exempt when api_key is configured; /v1/models requires Bearer token.
    {
        HttpServerConfig cfg{};
        cfg.bind_address = "127.0.0.1";
        cfg.port = 0;
        cfg.api_key = "test-only-token";
        HttpServer server(cfg);
        std::string err;
        CHECK(server.start(&err));
        const uint16_t port = server.bound_port();
        CHECK(port != 0);

        auto tcp_req = [&](std::string_view raw, bool expect_body) -> std::string {
            q4::test::ScopedFd fd = connect_loopback_fd(port);
            CHECK(send_all_raw(fd.get(), raw));
            std::string rx;
            return read_one_http_response(fd.get(), rx, expect_body);
        };

        const std::string r_get_ping = tcp_req(
            "GET /ping HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", true);
        CHECK(r_get_ping.find("HTTP/1.1 200 OK") != std::string::npos);

        const std::string r_head_ping = tcp_req(
            "HEAD /ping HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", false);
        CHECK(r_head_ping.find("HTTP/1.1 200 OK") != std::string::npos);
        const size_t head_sep = r_head_ping.find("\r\n\r\n");
        CHECK(head_sep != std::string::npos && r_head_ping.substr(head_sep + 4).empty());

        const std::string r_models_no_auth = tcp_req(
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", true);
        CHECK(r_models_no_auth.find("HTTP/1.1 401 Unauthorized") != std::string::npos);

        const std::string r_models_auth = tcp_req(
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Authorization: Bearer test-only-token\r\nConnection: close\r\n\r\n",
            true);
        CHECK(r_models_auth.find("HTTP/1.1 200 OK") != std::string::npos);

        server.stop();
    }
}

void test_http_parser_lightweight_fuzz() {
    HttpServerConfig cfg{};
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.read_timeout_ms = 200;
    cfg.write_timeout_ms = 1000;
    cfg.keep_alive_timeout_ms = 200;
    cfg.max_header_bytes = 1024;
    cfg.max_body_bytes = 2048;
    HttpServer server(cfg);

    server.set_completion_handler(
        [](const CompletionRequest&, const HttpServer::StreamCallback&) {
            GenerationResult res;
            res.id = "cmpl-fuzz";
            res.text = "alive";
            res.prompt_tokens = 1;
            res.completion_tokens = 1;
            res.finish_reason = "stop";
            return res;
        });

    std::string err;
    CHECK(server.start(&err));
    const uint16_t port = server.bound_port();
    CHECK(port != 0);

    std::vector<std::string> corpus;
    corpus.reserve(160);

    // 1. Blank lines & empty payloads.
    corpus.emplace_back("");
    corpus.emplace_back("\r\n");
    corpus.emplace_back("\r\n\r\n");
    corpus.emplace_back("\n\n");
    corpus.emplace_back("   \r\n\r\n");
    corpus.emplace_back("\t\t\r\n\r\n");

    // 2. Invalid method names & malformed request lines.
    corpus.emplace_back("G@T /health HTTP/1.1\r\nHost: x\r\n\r\n");
    corpus.emplace_back(" /health HTTP/1.1\r\nHost: x\r\n\r\n");
    corpus.emplace_back("GET\t/health HTTP/1.1\r\nHost: x\r\n\r\n");
    corpus.emplace_back("GE\x01T /health HTTP/1.1\r\nHost: x\r\n\r\n");
    corpus.emplace_back("POST/v1/completions HTTP/1.1\r\nHost: x\r\n\r\n");
    corpus.emplace_back("GET health HTTP/1.1\r\nHost: x\r\n\r\n");
    corpus.emplace_back("GET * HTTP/1.1\r\nHost: x\r\n\r\n");
    corpus.emplace_back("GET /health\r\nHost: x\r\n\r\n");
    corpus.emplace_back("GET\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/1.1 EXTRA\r\nHost: x\r\n\r\n");

    // 3. Overlong URL & overlong headers.
    corpus.push_back("GET /" + std::string(1400, 'a') + " HTTP/1.1\r\nHost: x\r\n\r\n");
    corpus.push_back("GET /health HTTP/1.1\r\nX-Big: " + std::string(1400, 'b') + "\r\n\r\n");
    {
        std::string many_hdrs = "GET /health HTTP/1.1\r\nHost: x\r\n";
        for (int i = 0; i < 64; ++i) {
            many_hdrs += "X-H-" + std::to_string(i) + ": vvvvvvvvvvvvvvvv\r\n";
        }
        many_hdrs += "\r\n";
        corpus.push_back(std::move(many_hdrs));
    }

    // 4. Unsupported / malformed HTTP versions.
    corpus.emplace_back("GET /health HTTP/0.9\r\nHost: x\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/9.9\r\nHost: x\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/2.0\r\nHost: x\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/1.2\r\nHost: x\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/1.11\r\nHost: x\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/a.b\r\nHost: x\r\n\r\n");
    corpus.emplace_back("GET /health HTTX/1.1\r\nHost: x\r\n\r\n");

    // 5. Header syntax violations: whitespace before colon, missing colon, illegal chars, duplicates.
    corpus.emplace_back("GET /health HTTP/1.1\r\nHost : x\r\n\r\n");
    corpus.emplace_back("POST /v1/completions HTTP/1.1\r\nContent-Length\t: 2\r\n\r\n{}");
    corpus.emplace_back("GET /health HTTP/1.1\r\n X-Fold: bar\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/1.1\r\n: empty-name\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/1.1\r\nNoColonHeader\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/1.1\r\nX-Bad(Name): 1\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/1.1\r\nX-Bad@Name: 1\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n");
    corpus.emplace_back(
        "GET /health HTTP/1.1\r\nAuthorization: Bearer a\r\nAuthorization: Bearer b\r\n\r\n");

    // 6. Content-Length edge cases (conflicting, negative, overflow, non-numeric, CL+TE smuggling).
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: -1\r\n\r\n{}");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: -999\r\n\r\n{}");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: +5\r\n\r\nhello");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: abc\r\n\r\n{}");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 1 2\r\n\r\n{}");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: \r\n\r\n{}");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\n"
        "Content-Length: 999999999999999999999999999999\r\n\r\n{}");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\n"
        "Content-Length: 18446744073709551615\r\n\r\n{}");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\n"
        "Content-Length: 18446744073709551616\r\n\r\n{}");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 4096\r\n\r\n{}");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n"
        "Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n"
        "Content-Length: 0\r\n\r\n0\r\n\r\n");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: gzip\r\n\r\n{}");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked, chunked\r\n\r\n0\r\n\r\n");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: ,chunked\r\n\r\n0\r\n\r\n");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: \r\n\r\n0\r\n\r\n");

    // 7. Malformed chunked transfer-encoding payloads.
    const std::string kChunkHdr =
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n";
    corpus.push_back(kChunkHdr + "zz\r\n\r\n");
    corpus.push_back(kChunkHdr + "1g\r\n\r\n");
    corpus.push_back(kChunkHdr + "-1\r\n\r\n");
    corpus.push_back(kChunkHdr + "-a\r\n\r\n");
    corpus.push_back(kChunkHdr + "ffffffffffffffffffff\r\n\r\n");
    corpus.push_back(kChunkHdr + "10000000000000000\r\n\r\n");
    corpus.push_back(kChunkHdr + std::string(96, '1'));
    corpus.push_back(kChunkHdr + "4\r\nabcdXX0\r\n\r\n");
    corpus.push_back(kChunkHdr + "10\r\nabc");
    corpus.push_back(kChunkHdr + "4\r\nab");
    corpus.push_back(kChunkHdr + "4\r\nabcd\r\n");
    corpus.push_back(kChunkHdr + "0\r\n");
    corpus.push_back(kChunkHdr + "\r\n0\r\n\r\n");
    corpus.push_back(kChunkHdr + "900\r\n" + std::string(0x900, 'x') + "\r\n0\r\n\r\n");
    corpus.push_back(kChunkHdr + "0\r\nX-Tr: " + std::string(1300, 't') + "\r\n\r\n");
    corpus.push_back(kChunkHdr + "0\r\nX-Tr: truncated");

    // 8. Requests containing NUL ('\0') and isolated CR ('\r').
    {
        std::string s = "GET /he";
        s.push_back('\0');
        s += "alth HTTP/1.1\r\nHost: x\r\n\r\n";
        corpus.push_back(std::move(s));
    }
    {
        std::string s = "GET /health HTTP/1.1\r\nX-Nul: a";
        s.push_back('\0');
        s += "b\r\n\r\n";
        corpus.push_back(std::move(s));
    }
    corpus.emplace_back("GET /health HTTP/1.1\r\nX-CR: a\rb\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/1.1\r\rHost: x\r\n\r\n");
    corpus.emplace_back("GET /health HTTP/1.1\nHost: x\n\n");
    {
        std::string body("\0\r\0\r", 4);
        corpus.push_back("POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 4\r\n\r\n" +
                         body);
    }

    // 9. Truncated / half-sent requests.
    corpus.emplace_back("GET /hea");
    corpus.emplace_back("POST /v1/completions HTTP/1.1\r\nHost: x\r\n");
    corpus.emplace_back(
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 50\r\n\r\n{\"prompt\":");

    // 10. Deterministic PRNG mutated requests + raw random bytes (reach >= 150 total cases).
    std::mt19937 rng(0x51A7F00Du);
    const std::vector<std::string> seeds = {
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 16\r\n\r\n{\"prompt\":\"hi\"} ",
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
    };
    const char special_bytes[] = {'\0', '\r', '\n', ':', ' ', '\t', ';', ',', '"', '{', '}', '\x7f'};
    for (int i = 0; i < 45; ++i) {
        std::string s = seeds[static_cast<size_t>(i) % seeds.size()];
        const int ops = 1 + static_cast<int>(rng() % 5);
        for (int op = 0; op < ops; ++op) {
            const uint32_t kind = rng() % 4;
            if (kind == 0 && !s.empty()) {
                s[rng() % s.size()] = special_bytes[rng() % sizeof(special_bytes)];
            } else if (kind == 1 && !s.empty()) {
                s[rng() % s.size()] = static_cast<char>(rng() & 0xFFu);
            } else if (kind == 2 && s.size() > 2) {
                s.resize(1 + (rng() % (s.size() - 1)));
            } else {
                const size_t pos = s.empty() ? 0 : (rng() % s.size());
                s.insert(pos, 1, special_bytes[rng() % sizeof(special_bytes)]);
            }
        }
        corpus.push_back(std::move(s));
    }
    for (int i = 0; i < 30; ++i) {
        const size_t len = 1 + (rng() % 192);
        std::string raw(len, '\0');
        for (size_t j = 0; j < len; ++j) {
            raw[j] = static_cast<char>(rng() & 0xFFu);
        }
        corpus.push_back(std::move(raw));
    }

    CHECK(corpus.size() >= 120u);

    // Feed 100+ cases via socketpair and 20 evenly-spread cases across all categories over
    // real 127.0.0.1 TCP sockets to verify epoll reactor resilience.
    constexpr size_t kTcpCases = 20;
    const size_t stride = std::max<size_t>(1u, corpus.size() / kTcpCases);
    size_t sp_count = 0;
    size_t tcp_count = 0;
    for (size_t i = 0; i < corpus.size(); ++i) {
        if (tcp_count < kTcpCases && (i % stride == 0)) {
            q4::test::ScopedFd fd = connect_loopback_fd(port);
            (void)send_all_raw(fd.get(), corpus[i]);
            (void)::shutdown(fd.get(), SHUT_WR);
            (void)read_all_fd(fd.get());
            ++tcp_count;
        } else {
            (void)roundtrip_socketpair_best_effort(server, corpus[i]);
            ++sp_count;
        }
    }
    CHECK(sp_count >= 100u);
    CHECK(tcp_count == kTcpCases);

    // Also exercise 1 real-TCP partial request left open until read_timeout_ms (200ms) -> 408.
    {
        q4::test::ScopedFd fd = connect_loopback_fd(port);
        CHECK(send_all_raw(fd.get(), "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"));
        const std::string timeout_resp = read_all_fd(fd.get());
        CHECK(timeout_resp.find("HTTP/1.1 408 Request Timeout") != std::string::npos);
    }

    // Server must remain completely healthy for valid GET /health and POST /v1/completions.
    {
        q4::test::ScopedFd fd = connect_loopback_fd(port);
        const std::string req =
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        CHECK(send_all_raw(fd.get(), req));
        const std::string resp = read_all_fd(fd.get());
        CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos);
    }
    {
        q4::test::ScopedFd fd = connect_loopback_fd(port);
        const std::string body = R"({"prompt":"post-fuzz","max_tokens":1,"stream":false})";
        const std::string req =
            "POST /v1/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n"
            "Connection: close\r\n\r\n" + body;
        CHECK(send_all_raw(fd.get(), req));
        const std::string resp = read_all_fd(fd.get());
        CHECK(resp.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(resp.find("\"text\":\"alive\"") != std::string::npos);
    }

    server.stop();
    CHECK(!server.is_running());
}

} // namespace

int main(int argc, char** argv) {
    q4::test::TestRunner runner("engine_runtime_test", argc, argv);
    runner.run("test_geometry_and_budgets", test_geometry_and_budgets);
    runner.run("test_resident_tail_vs_aligned_prefix_and_boundaries",
               test_resident_tail_vs_aligned_prefix_and_boundaries);
    runner.run("test_cow_fork_isolation_and_refcounting",
               test_cow_fork_isolation_and_refcounting);
    runner.run("test_rollback_and_cancel", test_rollback_and_cancel);
    runner.run("test_lru_eviction", test_lru_eviction);
    runner.run("test_scheduler_continuous_batching_and_chunked_prefill",
               test_scheduler_continuous_batching_and_chunked_prefill);
    runner.run("test_scheduler_separate_prefill_and_decode", test_scheduler_separate_prefill_and_decode);
    runner.run("test_scheduler_starvation_guard", test_scheduler_starvation_guard);
    runner.run("test_mtp3_state_machine", test_mtp3_state_machine);
    runner.run("test_http_parsing_and_sse_framing", test_http_parsing_and_sse_framing);
    runner.run("test_http_disconnect_before_first_token",
               test_http_disconnect_before_first_token);
    runner.run("test_http_endpoints_and_socketpair_streaming",
               test_http_endpoints_and_socketpair_streaming);
    runner.run("test_openai_vllm_parity_and_reasoning",
               test_openai_vllm_parity_and_reasoning);
    runner.run("test_qwen4_tool_calling", test_qwen4_tool_calling);
    runner.run("test_http_ephemeral_loopback", test_http_ephemeral_loopback);
    runner.run("test_session_incremental_prefix_hash_and_mtp_commit",
               test_session_incremental_prefix_hash_and_mtp_commit);
    runner.run("test_scheduler_copy_safety_and_buckets",
               test_scheduler_copy_safety_and_buckets);
    runner.run("test_session_commit_and_scheduler_microbench",
               test_session_commit_and_scheduler_microbench);
    runner.run("test_generation_config_and_default_sampling",
               test_generation_config_and_default_sampling);
    runner.run("test_http_handler_exception_isolation",
               test_http_handler_exception_isolation);
    runner.run("test_session_and_scheduler_hardening_edge_cases",
               test_session_and_scheduler_hardening_edge_cases);
    runner.run("test_10000_step_stateful_fuzz_soak", test_10000_step_stateful_fuzz_soak);
    runner.run("test_production_sla_priority_backpressure_and_telemetry",
               test_production_sla_priority_backpressure_and_telemetry);
    runner.run("test_50000_step_multitenant_1m_64concurrent_soak",
               test_50000_step_multitenant_1m_64concurrent_soak);
    runner.run("test_decode_protected_srpt_chunked_prefill_scheduler",
               test_decode_protected_srpt_chunked_prefill_scheduler);
    runner.run("test_decode_recent_grace_window", test_decode_recent_grace_window);
    runner.run("test_session_capacity_snapshot", test_session_capacity_snapshot);
    runner.run("test_prefix_reservation", test_prefix_reservation);
    runner.run("test_session_large_pool_bench_and_invariants",
               test_session_large_pool_bench_and_invariants);
    runner.run("test_session_anchor_index_batch_commit_and_shared_prefix",
               test_session_anchor_index_batch_commit_and_shared_prefix);
    runner.run("test_streaming_tail_visibility", test_streaming_tail_visibility);
    runner.run("test_idle_full_tail_under_concurrent_forks",
               test_idle_full_tail_under_concurrent_forks);
    runner.run("test_lookup_prefix_preferred_no_mask_and_record_stats",
               test_lookup_prefix_preferred_no_mask_and_record_stats);
    runner.run("test_http_worker_pool_and_protocol_hardening",
               test_http_worker_pool_and_protocol_hardening);
    runner.run("test_session_checkpoint_hash_consistency_and_prepare_write_into",
               test_session_checkpoint_hash_consistency_and_prepare_write_into);
    runner.run("test_epoll_concurrent_idle_keep_alive_isolation",
               test_epoll_concurrent_idle_keep_alive_isolation);
    runner.run("test_graceful_shutdown_idle_keep_alive_silent_eof",
               test_graceful_shutdown_idle_keep_alive_silent_eof);
    runner.run("test_tcp_fin_half_close_cancels_before_first_token",
               test_tcp_fin_half_close_cancels_before_first_token);
    runner.run("test_rfc9112_http_boundaries_and_ping_auth",
               test_rfc9112_http_boundaries_and_ping_auth);
    runner.run("test_http_parser_lightweight_fuzz",
               test_http_parser_lightweight_fuzz);
    return runner.finish();
}
