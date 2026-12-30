#include "engine/models/muse/cuda_backend.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace q4::engine;

namespace {

int g_checks = 0;

void expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_kv_dtype_env_fallback_and_setter() {
    // 1. Before any explicit set_muse_default_global_kv_dtype() call,
    //    Q4_MUSE_KV_DTYPE acts as env fallback.
    ::unsetenv("Q4_MUSE_KV_DTYPE");
    expect(muse_default_global_kv_dtype() == MuseGlobalKvDtype::Bf16,
           "default global KV dtype is Bf16 when env unset");

    ::setenv("Q4_MUSE_KV_DTYPE", "nvfp4", 1);
    expect(muse_default_global_kv_dtype() == MuseGlobalKvDtype::Nvfp4,
           "Q4_MUSE_KV_DTYPE=nvfp4 selects Nvfp4");

    ::setenv("Q4_MUSE_KV_DTYPE", "NVFP4", 1);
    expect(muse_default_global_kv_dtype() == MuseGlobalKvDtype::Nvfp4,
           "Q4_MUSE_KV_DTYPE=NVFP4 (case-insensitive) selects Nvfp4");

    ::setenv("Q4_MUSE_KV_DTYPE", "bf16", 1);
    expect(muse_default_global_kv_dtype() == MuseGlobalKvDtype::Bf16,
           "Q4_MUSE_KV_DTYPE=bf16 selects Bf16");

    // 2. Explicit setter overrides env fallback cleanly.
    ::setenv("Q4_MUSE_KV_DTYPE", "bf16", 1);
    set_muse_default_global_kv_dtype(MuseGlobalKvDtype::Nvfp4);
    expect(muse_default_global_kv_dtype() == MuseGlobalKvDtype::Nvfp4,
           "explicit setter overrides env fallback to Nvfp4");

    ::setenv("Q4_MUSE_KV_DTYPE", "nvfp4", 1);
    set_muse_default_global_kv_dtype(MuseGlobalKvDtype::Bf16);
    expect(muse_default_global_kv_dtype() == MuseGlobalKvDtype::Bf16,
           "explicit setter overrides env fallback back to Bf16");

    ::unsetenv("Q4_MUSE_KV_DTYPE");
}

void test_muse_live_kv_admission() {
    GenerationRequest request{};
    request.prompt_ids.resize(kMusePageTokens - 1);
    request.max_tokens = 1;
    expect(muse_request_kv_pages(request) == 1, "prompt and output exactly fill one KV page");
    request.max_tokens = 2;
    expect(muse_request_kv_pages(request) == 2, "output crosses the page boundary");

    expect(muse_can_admit_kv(10, 0, 9, 0.5), "idle worker can exceed the soft watermark");
    expect(!muse_can_admit_kv(10, 0, 10, 0), "one page stays pinned for graph padding");
    expect(!muse_can_admit_kv(10, 10, 1, 0), "full pool cannot admit another page");
    expect(muse_can_admit_kv(10, 2, 2, 0.2), "small requests bypass the soft limit");
    expect(!muse_can_admit_kv(10, 8, 2, 0.2), "small requests obey the physical limit");
    expect(muse_can_admit_kv(10, 2, 7, 0), "zero watermark permits all remaining pages");
    expect(!muse_can_admit_kv(10, 2, 8, 0), "zero watermark still protects the pad page");

    BackendConfig cfg{};
    cfg.kv_admission_watermark = 0.9;
    expect(!cfg.live_watermark && cfg.admission_watermark() == 0.9,
           "static configuration has no live controller");
    cfg.live_watermark = std::make_shared<std::atomic<double>>(0.5);
    const auto worker = cfg;
    expect(!muse_can_admit_kv(10, 2, 4, worker.admission_watermark()),
           "live watermark defers a large request while busy");
    cfg.live_watermark->store(0.7);
    expect(muse_can_admit_kv(10, 2, 4, worker.admission_watermark()),
           "worker observes the raised watermark at the exact reservation boundary");
}

void test_to_muse_engine_config_mapping() {
    set_muse_default_global_kv_dtype(MuseGlobalKvDtype::Bf16);

    BackendConfig bc{};
    bc.model_dir = "fixtures/muse";
    bc.dflash_model_dir = "fixtures/muse-draft";
    bc.dflash_block_size = 16;
    bc.max_batch_size = 16;
    bc.max_batched_tokens = 4096;
    bc.max_kv_pages = 512;
    bc.enable_cuda_graphs = false;
    bc.config_hash = 0xCAFEBABE12345678ULL;
    bc.dry_run = true;

    const MuseEngineConfig ec = to_muse_engine_config(bc);
    expect(ec.model_dir == bc.model_dir, "model_dir mapped faithfully");
    expect(ec.dflash_model_dir == bc.dflash_model_dir, "dflash_model_dir mapped faithfully");
    expect(ec.dflash_block_size == 16u, "dflash_block_size=16 mapped faithfully");
    expect(ec.max_batch_size == 16u, "max_batch_size mapped faithfully");
    expect(ec.max_batched_tokens == 4096u, "max_batched_tokens mapped faithfully");
    expect(ec.max_kv_pages == 512u, "max_kv_pages mapped faithfully");
    expect(ec.max_swa_slots == 18u, "max_swa_slots defaults to max_batch_size + 2");
    expect(ec.global_kv_dtype == MuseGlobalKvDtype::Bf16, "global_kv_dtype follows default");
    expect(!ec.enable_cuda_graphs, "enable_cuda_graphs=false mapped faithfully");
    expect(ec.config_hash == bc.config_hash, "config_hash mapped faithfully");
    expect(ec.scratch_bytes == 0u,
           "default 256 MiB scratch_arena_bytes maps to 0 (auto-size)");

    // Explicit non-default scratch & NVFP4 KV toggle.
    set_muse_default_global_kv_dtype(MuseGlobalKvDtype::Nvfp4);
    bc.scratch_arena_bytes = size_t{2} << 30;
    bc.enable_cuda_graphs = true;
    const MuseEngineConfig ec2 = to_muse_engine_config(bc);
    expect(ec2.scratch_bytes == (size_t{2} << 30),
           "explicit scratch_arena_bytes propagated faithfully");
    expect(ec2.global_kv_dtype == MuseGlobalKvDtype::Nvfp4,
           "NVFP4 KV dtype reflected in to_muse_engine_config");
    expect(ec2.enable_cuda_graphs, "enable_cuda_graphs=true mapped faithfully");

    // Auto KV sizing via gpu_memory_utilization (pure-CPU dry_run=true).
    BackendConfig auto_bc{};
    auto_bc.dry_run = true;
    auto_bc.max_batch_size = 32;
    auto_bc.gpu_memory_utilization = 0.85;
    const MuseEngineConfig auto_ec = to_muse_engine_config(auto_bc);
    expect(auto_ec.max_kv_pages > 4096u,
           "auto KV sizing at 0.85 util on 96 GiB easily exceeds 1M context (4096 pages)");

    set_muse_default_global_kv_dtype(MuseGlobalKvDtype::Bf16);
}

void test_muse_budget_from_engine() {
    set_muse_default_global_kv_dtype(MuseGlobalKvDtype::Bf16);

    BackendConfig bc{};
    bc.dry_run = true;
    bc.max_batch_size = 32;
    bc.max_batched_tokens = 8192;
    bc.max_kv_pages = kMuseMaxPagesPerSeq; // 4096 pages = 1M context
    bc.enable_cuda_graphs = true;

    const MuseEngineConfig ec = to_muse_engine_config(bc);
    const MuseEngineMemoryPlan plan = plan_muse_engine_memory(ec);
    const BudgetSnapshot snap = muse_backend_budget_from_engine(bc);

    expect(snap.max_kv_pages == plan.max_kv_pages, "max_kv_pages matches plan");
    expect(snap.max_resident_states == plan.max_swa_slots,
           "max_resident_states maps max_swa_slots");
    expect(snap.kv_cache_bytes == plan.global_kv_pool_bytes + plan.dflash_kv_cache_bytes,
           "kv_cache_bytes matches global + dflash KV pool");
    expect(snap.resident_state_bytes == plan.swa_ring_pool_bytes,
           "resident_state_bytes matches SWA ring pool");
    expect(snap.weights.scratch_arena_bytes == plan.scratch_arena_bytes,
           "scratch_arena_bytes matches plan");
    expect(snap.total_vram_bytes() == plan.total_vram_bytes,
           "BudgetSnapshot::total_vram_bytes matches plan_muse_engine_memory exactly");
    expect(snap.fits_96gb() == plan.fits_vram,
           "fits_96gb agrees with plan.fits_vram");
    expect(snap.headroom_96gb_bytes() == plan.headroom_bytes,
           "headroom_96gb_bytes agrees with plan.headroom_bytes");
    expect(snap.fits_96gb(), "1M single-seq BF16 KV + 34 SWA slots fits 96 GiB");

    // NVFP4 KV must be strictly smaller than BF16 KV for same page count.
    set_muse_default_global_kv_dtype(MuseGlobalKvDtype::Nvfp4);
    const BudgetSnapshot snap_fp4 = muse_backend_budget_from_engine(bc);
    expect(snap_fp4.kv_cache_bytes < snap.kv_cache_bytes,
           "NVFP4 global KV pool is smaller than BF16 global KV pool");
    expect(snap_fp4.total_vram_bytes() ==
               plan_muse_engine_memory(to_muse_engine_config(bc)).total_vram_bytes,
           "NVFP4 BudgetSnapshot matches plan_muse_engine_memory exactly");

    // DFlash2-16 enabled adds assistant weights + KV + workspace cleanly.
    bc.dflash_model_dir = "fixtures/draft";
    bc.dflash_block_size = 16;
    const BudgetSnapshot snap_df = muse_backend_budget_from_engine(bc);
    const MuseEngineMemoryPlan plan_df = plan_muse_engine_memory(to_muse_engine_config(bc));
    expect(snap_df.draft_bytes == plan_df.dflash_total_vram_bytes,
           "DFlash2 draft budget includes weights, KV Cache and workspace");
    expect(snap_df.total_vram_bytes() == plan_df.total_vram_bytes,
           "DFlash2 BudgetSnapshot matches plan_muse_engine_memory exactly");
    expect(snap_df.total_vram_bytes() > snap_fp4.total_vram_bytes(),
           "DFlash2 increases planned VRAM footprint");
    expect(snap_df.fits_96gb(), "Muse + NVFP4 KV + DFlash2-16 fits 96 GiB");

    set_muse_default_global_kv_dtype(MuseGlobalKvDtype::Bf16);
}

void test_registry_registration_and_device_guard() {
    // Explicit registration ensures MuseGlimmer is present in ModelBackendRegistry.
    ModelBackendRegistry::instance().unregister_backend(ModelArchitecture::MuseGlimmer);
    expect(!muse_cuda_backend_registered(),
           "muse_cuda_backend_registered is false after unregister");

    register_muse_cuda_backend();
    expect(muse_cuda_backend_registered(),
           "muse_cuda_backend_registered is true after register_muse_cuda_backend");

    const auto found = ModelBackendRegistry::instance().find(ModelArchitecture::MuseGlimmer);
    expect(found.has_value(), "ModelBackendRegistry::find(MuseGlimmer) succeeds");
    expect(found->arch == ModelArchitecture::MuseGlimmer, "descriptor arch is MuseGlimmer");
    expect(found->name == "muse_glimmer", "descriptor name is muse_glimmer");
    expect(static_cast<bool>(found->create_cuda), "descriptor has create_cuda factory");
    expect(static_cast<bool>(found->estimate_budget), "descriptor has estimate_budget hook");

    const auto by_name = ModelBackendRegistry::instance().find_by_name("muse_glimmer");
    expect(by_name.has_value() && by_name->arch == ModelArchitecture::MuseGlimmer,
           "ModelBackendRegistry::find_by_name('muse_glimmer') succeeds");

    // compute_budget_snapshot dispatches through the registered estimate_budget hook.
    BackendConfig bc{};
    bc.architecture = "muse_glimmer";
    bc.dry_run = true;
    bc.max_kv_pages = 512;
    const ModelSpec muse_spec = ModelSpec::muse_glimmer_1_5_30b_nvfp4();
    const BudgetSnapshot via_core = compute_budget_snapshot(bc, muse_spec);
    const BudgetSnapshot direct = muse_backend_budget_from_engine(bc);
    expect(via_core.total_vram_bytes() == direct.total_vram_bytes(),
           "compute_budget_snapshot dispatches to muse_backend_budget_from_engine");

    // With CUDA_VISIBLE_DEVICES='' (standard CPU test env), device check returns false cleanly.
    std::string err;
    const bool avail = muse_cuda_backend_device_available(&err);
    expect(!avail, "muse_cuda_backend_device_available returns false with no GPU visible");
    expect(!err.empty(), "muse_cuda_backend_device_available provides diagnostic message");

    BackendConfig live_cfg{};
    live_cfg.architecture = "muse_glimmer";
    live_cfg.dry_run = false;
    err.clear();
    auto live = create_engine_backend(live_cfg, &err);
    expect(live == nullptr, "create_engine_backend(dry_run=false) fails cleanly without GPU");
    expect(!err.empty(), "create_engine_backend reports clear error without GPU");

    // Runtime bridge hooks gracefully handle non-Muse backends (e.g. DryRunBackend).
    BackendConfig dry_cfg{};
    dry_cfg.architecture = "muse_glimmer";
    dry_cfg.dry_run = true;
    auto dry = create_engine_backend(dry_cfg, &err);
    expect(dry != nullptr && dry->is_dry_run(), "DryRunBackend still works for muse_glimmer");
    expect(!is_muse_cuda_backend(*dry), "DryRunBackend is not identified as MuseEngineBackend");
    expect(!set_muse_backend_stage_profile_enabled(*dry, true),
           "stage profile bridge returns false for non-Muse backend");
    expect(!get_muse_backend_cold_start_profile(*dry).has_value(),
           "cold start profile bridge returns nullopt for non-Muse backend");
}

void test_decode_graph_bucket_selection() {
    const std::array<size_t, 10> buckets = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
    expect(select_muse_decode_graph_bucket(0, buckets) == 0u, "batch=0 -> bucket 0");
    expect(select_muse_decode_graph_bucket(1, buckets) == 1u, "batch=1 -> bucket 1");
    expect(select_muse_decode_graph_bucket(2, buckets) == 2u, "batch=2 -> bucket 2");
    expect(select_muse_decode_graph_bucket(5, buckets) == 6u, "batch=5 -> bucket 6");
    expect(select_muse_decode_graph_bucket(7, buckets) == 8u, "batch=7 -> bucket 8");
    expect(select_muse_decode_graph_bucket(9, buckets) == 12u, "batch=9 -> bucket 12");
    expect(select_muse_decode_graph_bucket(16, buckets) == 16u, "batch=16 -> bucket 16");
    expect(select_muse_decode_graph_bucket(17, buckets) == 24u, "batch=17 -> bucket 24");
    expect(select_muse_decode_graph_bucket(32, buckets) == 32u, "batch=32 -> bucket 32");
    expect(select_muse_decode_graph_bucket(33, buckets) == 0u,
           "batch=33 > max bucket -> eager fallback 0");

    // Unsorted bucket list still returns smallest >= batch_size.
    const std::array<size_t, 4> unsorted = {16, 4, 8, 2};
    expect(select_muse_decode_graph_bucket(5, unsorted) == 8u,
           "unsorted bucket list selects smallest fitting bucket");

    // Fine-grained DFlash2-16 verify graph bucket selector {1, 2, 3, 4, 6, 8}.
    expect(select_muse_dflash_verify_bucket(0) == 0u, "dflash bucket(0) == 0");
    expect(select_muse_dflash_verify_bucket(1) == 1u, "dflash bucket(1) == 1");
    expect(select_muse_dflash_verify_bucket(2) == 2u, "dflash bucket(2) == 2");
    expect(select_muse_dflash_verify_bucket(3) == 3u, "dflash bucket(3) == 3");
    expect(select_muse_dflash_verify_bucket(4) == 4u, "dflash bucket(4) == 4");
    expect(select_muse_dflash_verify_bucket(5) == 6u, "dflash bucket(5) == 6");
    expect(select_muse_dflash_verify_bucket(6) == 6u, "dflash bucket(6) == 6");
    expect(select_muse_dflash_verify_bucket(7) == 8u, "dflash bucket(7) == 8");
    expect(select_muse_dflash_verify_bucket(8) == 8u, "dflash bucket(8) == 8");

    // Verify B=48 and B=64 decode graph buckets and the sliding-window-safe 4K single-chunk prefill helper.
    const std::array<size_t, 12> buckets64 = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64};
    expect(select_muse_decode_graph_bucket(33, buckets64) == 48u, "batch=33 -> bucket 48");
    expect(select_muse_decode_graph_bucket(48, buckets64) == 48u, "batch=48 -> bucket 48");
    expect(select_muse_decode_graph_bucket(49, buckets64) == 64u, "batch=49 -> bucket 64");
    expect(select_muse_decode_graph_bucket(64, buckets64) == 64u, "batch=64 -> bucket 64");
    expect(select_muse_decode_graph_bucket(65, buckets64) == 0u, "batch=65 -> eager fallback 0");

    expect(muse_safe_swa_prefill_chunk(0) == 4096u,
           "start_pos==0 allows full M=4096 single-chunk prefill with zero SWA wrap");
    expect(muse_safe_swa_prefill_chunk(1024) == 3072u,
           "start_pos==1024 allows 3072-token SWA-safe chunk");
    expect(muse_safe_swa_prefill_chunk(2048) == 2048u,
           "start_pos==2048 caps SWA-safe chunk at 2048");
    expect(muse_safe_swa_prefill_chunk(8192) == 2048u,
           "start_pos>=2048 caps SWA-safe chunk at 2048");

    // Coalesced stochastic slab layout alignment & bounds check.
    const auto sl = muse_dflash_stoch_slab_layout(kMuseDFlashMaxVerifyBatch, kMuseDFlashMaxBlockSize);
    expect((sl.off_u_accept % 8u) == 0u && (sl.off_u_sample % 8u) == 0u &&
               (sl.off_selector_uniforms % 8u) == 0u &&
               (sl.off_seed_selector_uniforms % 8u) == 0u &&
               (sl.total_bytes % 8u) == 0u && sl.total_bytes > sl.off_top_ps,
           "DFlash2 coalesced stochastic slab layout is 8-byte aligned and monotonic");
}

void test_swa_slot_lru_and_prefix_recompute() {
    // 4 total slots => slots 0, 1, 2 usable; slot 3 permanently pinned pad slot.
    MuseSwaSlotManager mgr(4);
    expect(mgr.total_slots() == 4u && mgr.usable_slots() == 3u && mgr.pad_slot() == 3,
           "SWA manager reserves last slot as pad");
    expect(mgr.entry(3) != nullptr && mgr.entry(3)->pinned, "pad slot is permanently pinned");

    // Acquire slot for session 101 (cold).
    const auto a1 = mgr.acquire(/*sid=*/101, /*preferred_src_sid=*/kInvalidSession, 0);
    expect(a1.slot == 0 && !a1.swa_reused && a1.copy_from_slot == -1,
           "first cold acquire gets slot 0");
    mgr.release_pin(a1.slot, /*committed_pos=*/1000, /*keep_cached=*/true);

    // Acquire slot for session 102 extending session 101 at exact matched_tokens=1000:
    // empty slot 1 exists, so it copies from slot 0 (preserving session 101's cache!).
    const auto a2 = mgr.acquire(/*sid=*/102, /*preferred_src_sid=*/101, /*matched_tokens=*/1000);
    expect(a2.slot == 1 && a2.swa_reused && a2.copy_from_slot == 0 && !a2.dflash_kv_preserved,
           "SWA prefix hit copies into empty slot to preserve parent cache");
    mgr.release_pin(a2.slot, /*committed_pos=*/1500, /*keep_cached=*/true);

    // Fill slot 2 with session 103 and keep cached.
    const auto a3 = mgr.acquire(/*sid=*/103, kInvalidSession, 0);
    expect(a3.slot == 2 && !a3.swa_reused, "third session occupies last empty slot 2");
    mgr.release_pin(a3.slot, /*committed_pos=*/500, /*keep_cached=*/true);

    // Now all 3 usable slots are occupied (unpinned): 0 (101@1000), 1 (102@1500), 2 (103@500).
    // Extending session 102@1500 with NO empty slots reuses slot 1 in-place (zero copy + DFlash KV preserved!).
    const auto a4 = mgr.acquire(/*sid=*/104, /*preferred_src_sid=*/102, /*matched_tokens=*/1500);
    expect(a4.slot == 1 && a4.swa_reused && a4.copy_from_slot == -1 && a4.dflash_kv_preserved,
           "SWA prefix hit reuses unpinned parent slot in-place when no empty slot exists");

    // While slot 1 (104@1500) is PINNED, a sibling 105 extending 104@1500 must evict LRU (slot 0)
    // and copy from slot 1!
    const auto a5 = mgr.acquire(/*sid=*/105, /*preferred_src_sid=*/104, /*matched_tokens=*/1500);
    expect(a5.slot == 0 && a5.swa_reused && a5.copy_from_slot == 1,
           "SWA hit on pinned parent evicts LRU slot and requests SWA copy");

    // Pin slot 2 as well; now all 3 usable slots are pinned -> next acquire returns -1.
    const auto a6 = mgr.acquire(/*sid=*/106, kInvalidSession, 0);
    expect(a6.slot == 2 && !a6.swa_reused, "evicts remaining unpinned slot 2");
    const auto a7 = mgr.acquire(/*sid=*/107, kInvalidSession, 0);
    expect(a7.slot == -1, "returns -1 when all non-pad SWA slots are pinned (never steals pad slot)");

    // Release without caching frees slot immediately.
    mgr.release_pin(a6.slot, 0, /*keep_cached=*/false);
    const auto a8 = mgr.acquire(/*sid=*/108, kInvalidSession, 0);
    expect(a8.slot == 2 && !a8.swa_reused, "uncached release immediately returns empty slot");
    mgr.release_pin(a4.slot, 1600, true);
    mgr.release_pin(a5.slot, 1600, true);
    mgr.release_pin(a8.slot, 200, true);

    // Invalidating session 108 clears its cached slot.
    mgr.invalidate_session(108);
    expect(mgr.entry(2)->owner_session == kInvalidSession,
           "invalidate_session clears unpinned slot");

    // Prefix recompute window math:
    // - SWA reused, partial match -> 0 recompute
    expect(muse_compute_swa_recompute_start(4096, 5000, /*swa_reused=*/true) == 4096u,
           "SWA reused partial match skips all 4096 matched tokens");
    // - SWA reused, full prompt match -> step back by 1 to emit first token
    expect(muse_compute_swa_recompute_start(4096, 4096, /*swa_reused=*/true) == 4095u,
           "SWA reused full match recomputes only final prompt token");
    // - SWA NOT reused, matched=4096 (> 2048) -> skips first 2048 Global KV tokens, recomputes last 2048!
    expect(muse_compute_swa_recompute_start(4096, 5000, /*swa_reused=*/false) == 2048u,
           "SWA miss with 4096 matched skips first 2048 Global KV tokens and recomputes 2048 SWA window");
    // - SWA NOT reused, matched=1000 (< 2048) -> recomputes from 0 so SWA ring is exact
    expect(muse_compute_swa_recompute_start(1000, 5000, /*swa_reused=*/false) == 0u,
           "SWA miss with matched < 2048 recomputes full matched prefix");
    // - SWA NOT reused, matched=8192 == prompt_len -> skips 6144 Global KV tokens, recomputes 2048!
    expect(muse_compute_swa_recompute_start(8192, 8192, /*swa_reused=*/false) == 6144u,
           "SWA miss on 8192 full match skips 6144 Global KV tokens and recomputes last 2048");
}

void test_rng_and_topk_cpu_sampler() {
    MuseRequestRng r1(int64_t{12345});
    MuseRequestRng r2(int64_t{12345});
    MuseRequestRng r3(int64_t{54321});
    bool diverged = false;
    for (int i = 0; i < 32; ++i) {
        const double u1 = r1.next_uniform();
        const double u2 = r2.next_uniform();
        const double u3 = r3.next_uniform();
        expect(u1 == u2, "identical seeds produce identical uniforms");
        expect(u1 >= 0.0 && u1 < 1.0, "uniform in [0.0, 1.0)");
        if (u1 != u3) diverged = true;
    }
    expect(diverged, "different seeds diverge");

    // Top-K CPU sampler correctness (unsorted input, greedy, top-k, top-p, uniform draw).
    const std::array<float, 4> vals = {1.0f, 10.0f, 9.0f, -5.0f};
    const std::array<int32_t, 4> ids = {10, 42, 77, 99};

    expect(muse_sample_from_topk_cpu(vals, ids, /*temp=*/0.0f, 0, 1.0f, 0.99) == 42,
           "temp=0 picks argmax (42)");
    expect(muse_sample_from_topk_cpu(vals, ids, /*temp=*/1.0f, /*top_k=*/1, 1.0f, 0.99) == 42,
           "top_k=1 picks argmax (42)");
    expect(muse_sample_from_topk_cpu(vals, ids, /*temp=*/1.0f, /*top_k=*/2, 1.0f, 0.01) == 42,
           "low uniform picks highest prob token (42)");
    expect(muse_sample_from_topk_cpu(vals, ids, /*temp=*/1.0f, /*top_k=*/2, 1.0f, 0.99) == 77,
           "high uniform with top_k=2 picks second token (77)");
    // Tight top_p=0.5 forces nucleus to only token 42 (p(42) = e^0/(e^0+e^-1+...) > 0.73).
    expect(muse_sample_from_topk_cpu(vals, ids, /*temp=*/1.0f, 0, /*top_p=*/0.5f, 0.999) == 42,
           "tight top_p=0.5 restricts nucleus to top-1 token");

    GenerationRequest req{};
    expect(!muse_has_sampling_penalties(req), "default request has no penalties");
    req.repetition_penalty = 1.15;
    expect(muse_has_sampling_penalties(req), "repetition_penalty detected");
    req.repetition_penalty = 1.0;
    req.presence_penalty = 0.3;
    expect(muse_has_sampling_penalties(req), "presence_penalty detected");
}

void test_dflash2_verify_selection_and_verifiers() {
    // 1. DFlash2-16 eligibility selection predicate.
    expect(muse_dflash_can_use_spec_decode(true, 16, false, 10, 100, 1048576),
           "DFlash2-16 eligible for penalty-free request with remaining >= 2");
    expect(!muse_dflash_can_use_spec_decode(false, 16, false, 10, 100, 1048576),
           "DFlash2 disabled -> ineligible");
    expect(!muse_dflash_can_use_spec_decode(true, 16, true, 10, 100, 1048576),
           "penalties active -> ineligible (falls back to eager AR)");
    expect(!muse_dflash_can_use_spec_decode(true, 16, false, 1, 100, 1048576),
           "remaining=1 -> ineligible (AR decode is faster)");
    expect(!muse_dflash_can_use_spec_decode(true, 16, false, 10, 1048570, 1048576),
           "insufficient headroom before max_seq_len -> ineligible");
    expect(!muse_dflash_can_use_spec_decode(true, 1, false, 10, 100, 1048576),
           "block_size < 2 -> ineligible");
    expect(!muse_dflash_can_use_spec_decode(true, 17, false, 10, 100, 1048576),
           "block_size > 16 -> ineligible");

    // 2. Greedy verifier: full accept (K=15 drafts -> 16 committed tokens).
    std::array<int32_t, 15> drafts{};
    std::array<int32_t, 16> targets{};
    for (size_t i = 0; i < 15; ++i) {
        drafts[i] = static_cast<int32_t>(100 + i);
        targets[i] = static_cast<int32_t>(100 + i);
    }
    targets[15] = 999; // bonus token
    const auto v_full = muse_dflash_verify_greedy_cpu(drafts, targets);
    expect(v_full.drafted == 15 && v_full.accepted == 15 && v_full.rejected == 0 &&
               v_full.needs_rollback == 0 && v_full.emitted_token == 999,
           "DFlash2-16 greedy full accept commits all 15 drafts + bonus");
    expect(v_full.committed_tokens[14] == 114 && v_full.committed_tokens[15] == 999,
           "DFlash2-16 greedy committed_tokens exact");

    // 3. Greedy verifier: partial accept at index 4 (accepts 4, rejects 11, emits correction).
    targets[4] = 777;
    const auto v_part = muse_dflash_verify_greedy_cpu(drafts, targets);
    expect(v_part.drafted == 15 && v_part.accepted == 4 && v_part.rejected == 11 &&
               v_part.needs_rollback == 1 && v_part.emitted_token == 777,
           "DFlash2-16 greedy partial accept stops at first mismatch and signals O(1) rollback");
    expect(v_part.committed_tokens[3] == 103 && v_part.committed_tokens[4] == 777,
           "DFlash2-16 greedy partial accept committed_tokens exact");

    // 4. Greedy verifier: zero accept.
    targets[0] = 555;
    const auto v_zero = muse_dflash_verify_greedy_cpu(drafts, targets);
    expect(v_zero.accepted == 0 && v_zero.rejected == 15 && v_zero.needs_rollback == 1 &&
               v_zero.emitted_token == 555 && v_zero.committed_tokens[0] == 555,
           "DFlash2-16 greedy zero accept emits target[0]");

    // 5. Stochastic Block Verification (muse_dflash_verify_stochastic_cpu).
    // Construct K=3 drafts, block_size=4, k_max=4 where target strongly favors draft tokens.
    constexpr int K = 3;
    constexpr int BSIZE = K + 1;
    constexpr int KMAX = 4;
    std::vector<float> topk_vals(BSIZE * KMAX, -20.0f);
    std::vector<int32_t> topk_ids(BSIZE * KMAX, 0);
    const std::array<int32_t, K> st_drafts = {11, 22, 33};
    const std::array<int32_t, BSIZE> favored = {11, 22, 33, 44};
    for (int t = 0; t < BSIZE; ++t) {
        topk_vals[t * KMAX + 0] = 10.0f;
        topk_ids[t * KMAX + 0] = favored[static_cast<size_t>(t)];
        topk_vals[t * KMAX + 1] = 0.0f;
        topk_ids[t * KMAX + 1] = 500 + t;
        topk_vals[t * KMAX + 2] = -5.0f;
        topk_ids[t * KMAX + 2] = 600 + t;
        topk_vals[t * KMAX + 3] = -10.0f;
        topk_ids[t * KMAX + 3] = 700 + t;
    }
    std::vector<int32_t> cand_ids(K * 16, 0);
    std::vector<float> draft_probs(K * 16, 0.0f);
    for (int i = 0; i < K; ++i) {
        cand_ids[i * 16 + 0] = st_drafts[static_cast<size_t>(i)];
        draft_probs[i * 16 + 0] = 0.99f;
        cand_ids[i * 16 + 1] = 500 + i;
        draft_probs[i * 16 + 1] = 0.01f;
    }
    const std::array<double, K> u_acc = {0.1, 0.1, 0.1};
    const std::array<double, BSIZE> u_samp = {0.1, 0.1, 0.1, 0.1};

    const auto vs_full = muse_dflash_verify_stochastic_cpu(
        topk_vals, topk_ids, st_drafts, cand_ids, draft_probs,
        /*temperature=*/1.0f, /*top_k=*/4, /*top_p=*/1.0f,
        u_acc, u_samp, KMAX);
    expect(vs_full.drafted == K && vs_full.accepted == K && vs_full.rejected == 0 &&
               vs_full.needs_rollback == 0 && vs_full.emitted_token == 44,
           "DFlash2 stochastic Block Verification accepts high-probability drafts + bonus 44");

    // Force mismatch on step 1 (target strongly prefers 901 over draft 22).
    topk_ids[1 * KMAX + 0] = 901;
    topk_vals[1 * KMAX + 0] = 15.0f;
    topk_ids[1 * KMAX + 1] = 22;
    topk_vals[1 * KMAX + 1] = -15.0f;
    const auto vs_part = muse_dflash_verify_stochastic_cpu(
        topk_vals, topk_ids, st_drafts, cand_ids, draft_probs,
        /*temperature=*/1.0f, /*top_k=*/4, /*top_p=*/1.0f,
        u_acc, u_samp, KMAX);
    expect(vs_part.drafted == K && vs_part.accepted == 1 && vs_part.rejected == 2 &&
               vs_part.needs_rollback == 1 && vs_part.emitted_token == 901,
           "DFlash2 stochastic Block Verification rejects low-prob draft and resamples 901");
}

} // namespace

int main() {
    test_kv_dtype_env_fallback_and_setter();
    test_muse_live_kv_admission();
    test_to_muse_engine_config_mapping();
    test_muse_budget_from_engine();
    test_registry_registration_and_device_guard();
    test_decode_graph_bucket_selection();
    test_swa_slot_lru_and_prefix_recompute();
    test_rng_and_topk_cpu_sampler();
    test_dflash2_verify_selection_and_verifiers();
    std::cout << "engine_muse_backend_test PASS (" << g_checks << " checks)\n";
    return 0;
}
