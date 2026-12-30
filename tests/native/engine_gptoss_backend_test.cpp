#include "engine/models/gptoss/cuda_backend.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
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

void test_to_gptoss_engine_config_mapping() {
    BackendConfig bc{};
    bc.model_dir = "/tmp/nonexistent-gptoss-model";
    bc.architecture = "gpt_oss";
    bc.kv_cache_dtype = "bf16";
    bc.max_batch_size = 32;
    bc.max_batched_tokens = 4096;
    bc.max_kv_pages = 512;
    bc.enable_cuda_graphs = false;
    bc.config_hash = 0x123456789ABCDEF0ULL;
    bc.dry_run = true;

    const GptOssEngineConfig ec = to_gptoss_engine_config(bc);
    expect(ec.model_dir == bc.model_dir, "model_dir mapped faithfully");
    expect(ec.max_batch_size == 32u, "max_batch_size mapped faithfully");
    expect(ec.max_batched_tokens == 4096u, "max_batched_tokens mapped faithfully");
    expect(ec.max_kv_pages == 512u, "max_kv_pages mapped faithfully");
    expect(ec.max_swa_slots == 34u, "max_swa_slots defaults to max_batch_size + 2");
    expect(!ec.enable_cuda_graphs, "enable_cuda_graphs=false mapped faithfully");
    expect(ec.config_hash == bc.config_hash, "config_hash mapped faithfully");
    expect(ec.scratch_bytes == 0u,
           "default 256 MiB scratch_arena_bytes maps to 0 (auto-size)");
    expect(ec.shape.num_layers == GptOssConfig::kNumLayers &&
               ec.shape.num_experts == GptOssConfig::kNumExperts,
           "default runtime shape matches gpt-oss-120b");

    // Explicit non-default scratch and 20B architecture alias.
    bc.architecture = "gpt_oss_20b";
    bc.scratch_arena_bytes = size_t{1} << 30;
    bc.enable_cuda_graphs = true;
    const GptOssEngineConfig ec20 = to_gptoss_engine_config(bc);
    expect(ec20.scratch_bytes == (size_t{1} << 30),
           "explicit scratch_arena_bytes propagated faithfully");
    expect(ec20.enable_cuda_graphs, "enable_cuda_graphs=true mapped faithfully");
    expect(ec20.shape.num_layers == 24u && ec20.shape.num_experts == 32u,
           "gpt_oss_20b architecture alias selects 24-layer 32-expert shape");

    // Non-BF16 kv_cache_dtype must be rejected.
    bool threw_bad_dtype = false;
    try {
        BackendConfig bad = bc;
        bad.kv_cache_dtype = "nvfp4";
        (void)to_gptoss_engine_config(bad);
    } catch (const std::invalid_argument&) {
        threw_bad_dtype = true;
    }
    expect(threw_bad_dtype, "unsupported kv_cache_dtype rejected with invalid_argument");

    // Auto KV sizing via gpu_memory_utilization (pure-CPU dry_run=true).
    BackendConfig auto_bc{};
    auto_bc.dry_run = true;
    auto_bc.max_batch_size = 64;
    auto_bc.gpu_memory_utilization = 0.90;
    const GptOssEngineConfig auto_ec = to_gptoss_engine_config(auto_bc);
    expect(auto_ec.max_kv_pages >= 2000u,
           "auto KV sizing at 0.90 util on 96 GiB yields >= 2000 BF16 KV pages");
}

void test_gptoss_budget_from_engine() {
    BackendConfig bc{};
    bc.dry_run = true;
    bc.max_batch_size = 64;
    bc.max_batched_tokens = 8192;
    bc.max_kv_pages = kGptOssMaxPagesPerSeq; // 512 pages = 128K single-seq context
    bc.enable_cuda_graphs = true;

    const GptOssEngineConfig ec = to_gptoss_engine_config(bc);
    const GptOssEngineMemoryPlan plan = plan_gptoss_engine_memory(ec);
    const BudgetSnapshot snap = gptoss_backend_budget_from_engine(bc);

    expect(snap.max_kv_pages == plan.max_kv_pages, "max_kv_pages matches plan");
    expect(snap.max_resident_states == plan.max_swa_slots,
           "max_resident_states maps max_swa_slots");
    expect(snap.kv_cache_bytes == plan.global_kv_pool_bytes,
           "kv_cache_bytes matches global KV pool");
    expect(snap.resident_state_bytes == plan.swa_ring_pool_bytes,
           "resident_state_bytes matches SWA ring pool");
    expect(snap.weights.scratch_arena_bytes == plan.scratch_arena_bytes,
           "scratch_arena_bytes matches plan");
    expect(snap.cuda_graph_overhead_bytes == plan.cuda_graphs_total_bytes,
           "cuda_graph_overhead_bytes matches plan");
    expect(snap.total_vram_bytes() == plan.total_vram_bytes,
           "BudgetSnapshot::total_vram_bytes matches plan_gptoss_engine_memory exactly");
    expect(snap.fits_96gb() == plan.fits_vram,
           "fits_96gb agrees with plan.fits_vram");
    expect(snap.headroom_96gb_bytes() == plan.headroom_bytes,
           "headroom_96gb_bytes agrees with plan.headroom_bytes");
    expect(snap.fits_96gb(), "gpt-oss-120b + 128K BF16 KV + 66 SWA slots fits 96 GiB");
}

void test_registry_registration_and_device_guard() {
    // Unregister and verify explicit registration restores ModelBackendRegistry entry.
    ModelBackendRegistry::instance().unregister_backend(ModelArchitecture::GptOss);
    expect(!gptoss_cuda_backend_registered(),
           "gptoss_cuda_backend_registered is false after unregister");

    register_gptoss_cuda_backend();
    expect(gptoss_cuda_backend_registered(),
           "gptoss_cuda_backend_registered is true after register_gptoss_cuda_backend");

    const auto found = ModelBackendRegistry::instance().find(ModelArchitecture::GptOss);
    expect(found.has_value(), "ModelBackendRegistry::find(GptOss) succeeds");
    expect(found->arch == ModelArchitecture::GptOss, "descriptor arch is GptOss");
    expect(found->name == "gpt_oss", "descriptor name is gpt_oss");
    expect(static_cast<bool>(found->create_cuda), "descriptor has create_cuda factory");
    expect(static_cast<bool>(found->estimate_budget), "descriptor has estimate_budget hook");

    const auto by_name = ModelBackendRegistry::instance().find_by_name("gpt_oss");
    expect(by_name.has_value() && by_name->arch == ModelArchitecture::GptOss,
           "ModelBackendRegistry::find_by_name('gpt_oss') succeeds");

    // compute_budget_snapshot dispatches through the registered estimate_budget hook.
    BackendConfig bc{};
    bc.architecture = "gpt_oss";
    bc.dry_run = true;
    bc.max_kv_pages = 512;
    const ModelSpec spec = ModelSpec::gpt_oss_120b_mxfp4();
    const BudgetSnapshot via_core = compute_budget_snapshot(bc, spec);
    const BudgetSnapshot direct = gptoss_backend_budget_from_engine(bc);
    expect(via_core.total_vram_bytes() == direct.total_vram_bytes(),
           "compute_budget_snapshot dispatches to gptoss_backend_budget_from_engine");

    // With CUDA_VISIBLE_DEVICES='' (standard CPU test env), device probe fails cleanly.
    std::string err;
    const bool avail = gptoss_cuda_backend_device_available(&err);
    expect(!avail, "gptoss_cuda_backend_device_available returns false with no GPU visible");
    expect(!err.empty(), "gptoss_cuda_backend_device_available provides diagnostic message");

    BackendConfig live_cfg{};
    live_cfg.architecture = "gpt_oss";
    live_cfg.dry_run = false;
    err.clear();
    auto live = create_engine_backend(live_cfg, &err);
    expect(live == nullptr, "create_engine_backend(dry_run=false) fails cleanly without GPU");
    expect(!err.empty(), "create_engine_backend reports clear error without GPU");

    // Runtime bridge hooks gracefully handle non-GptOss backends (e.g. DryRunBackend).
    BackendConfig dry_cfg{};
    dry_cfg.architecture = "gpt_oss";
    dry_cfg.dry_run = true;
    auto dry = create_engine_backend(dry_cfg, &err);
    expect(dry != nullptr && dry->is_dry_run(), "DryRunBackend works for gpt_oss");
    expect(!is_gptoss_cuda_backend(*dry), "DryRunBackend is not identified as GptOssCudaBackend");
    expect(!set_gptoss_backend_stage_profile_enabled(*dry, true),
           "stage profile bridge returns false for non-GptOss backend");
    expect(!get_gptoss_backend_cold_start_profile(*dry).has_value(),
           "cold start profile bridge returns nullopt for non-GptOss backend");
    expect(get_gptoss_backend_extra_graph_bucket_hits(*dry, 48u) == 0u &&
               get_gptoss_backend_extra_graph_bucket_hits(*dry, 64u) == 0u,
           "extra graph bucket hits returns 0 for non-GptOss backend");
}

void test_swa_slot_lru_and_prefix_recompute() {
    // 4 total slots => slots 0, 1, 2 usable; slot 3 permanently pinned pad slot.
    GptOssSwaSlotManager mgr(4);
    expect(mgr.total_slots() == 4u && mgr.usable_slots() == 3u && mgr.pad_slot() == 3,
           "SWA manager reserves last slot as pad");
    expect(mgr.entry(3) != nullptr && mgr.entry(3)->pinned, "pad slot is permanently pinned");
    expect(mgr.has_available_slot(), "fresh SWA manager has available usable slots");

    // Acquire slot for session 201 (cold).
    const auto a1 = mgr.acquire(/*sid=*/201, /*preferred_src_sid=*/kInvalidSession, 0);
    expect(a1.slot == 0 && !a1.swa_reused && a1.copy_from_slot == -1,
           "first cold acquire gets slot 0");
    mgr.release_pin(a1.slot, /*committed_pos=*/1000, /*keep_cached=*/true);

    // Acquire slot for session 202 extending session 201 at matched_tokens=1000:
    // empty slot 1 exists, so it copies from slot 0 (preserving session 201's cache).
    const auto a2 = mgr.acquire(/*sid=*/202, /*preferred_src_sid=*/201, /*matched_tokens=*/1000);
    expect(a2.slot == 1 && a2.swa_reused && a2.copy_from_slot == 0,
           "SWA prefix hit copies into empty slot to preserve parent cache");
    mgr.release_pin(a2.slot, /*committed_pos=*/1500, /*keep_cached=*/true);

    // Fill slot 2 with session 203 and keep cached.
    const auto a3 = mgr.acquire(/*sid=*/203, kInvalidSession, 0);
    expect(a3.slot == 2 && !a3.swa_reused, "third session occupies last empty slot 2");
    mgr.release_pin(a3.slot, /*committed_pos=*/500, /*keep_cached=*/true);

    // Extending session 202@1500 with no empty slots reuses slot 1 in-place (zero copy).
    const auto a4 = mgr.acquire(/*sid=*/204, /*preferred_src_sid=*/202, /*matched_tokens=*/1500);
    expect(a4.slot == 1 && a4.swa_reused && a4.copy_from_slot == -1,
           "SWA prefix hit reuses unpinned parent slot in-place when no empty slot exists");

    // While slot 1 (204@1500) is pinned, sibling 205 extending 204@1500 evicts LRU (slot 0)
    // and copies from slot 1.
    const auto a5 = mgr.acquire(/*sid=*/205, /*preferred_src_sid=*/204, /*matched_tokens=*/1500);
    expect(a5.slot == 0 && a5.swa_reused && a5.copy_from_slot == 1,
           "SWA hit on pinned parent evicts LRU slot and requests SWA copy");

    // Pin remaining slot 2; now all 3 usable slots are pinned -> next acquire returns -1.
    const auto a6 = mgr.acquire(/*sid=*/206, kInvalidSession, 0);
    expect(a6.slot == 2 && !a6.swa_reused, "evicts remaining unpinned slot 2");
    expect(!mgr.has_available_slot(), "no available slot when all usable slots are pinned");
    const auto a7 = mgr.acquire(/*sid=*/207, kInvalidSession, 0);
    expect(a7.slot == -1, "returns -1 when all non-pad SWA slots are pinned (never steals pad)");

    // Release without caching frees slot immediately.
    mgr.release_pin(a6.slot, 0, /*keep_cached=*/false);
    expect(mgr.has_available_slot(), "uncached release restores slot availability");
    const auto a8 = mgr.acquire(/*sid=*/208, kInvalidSession, 0);
    expect(a8.slot == 2 && !a8.swa_reused, "uncached release immediately returns empty slot");
    mgr.release_pin(a4.slot, 1600, true);
    mgr.release_pin(a5.slot, 1600, true);
    mgr.release_pin(a8.slot, 200, true);

    mgr.invalidate_session(208);
    expect(mgr.entry(2)->owner_session == kInvalidSession,
           "invalidate_session clears unpinned slot");

    // Prefix recompute window math for SWA-128:
    expect(gptoss_compute_swa_recompute_start(1024, 2000, /*swa_reused=*/true) == 1024u,
           "SWA reused partial match skips all 1024 matched tokens");
    expect(gptoss_compute_swa_recompute_start(1024, 1024, /*swa_reused=*/true) == 1023u,
           "SWA reused full match recomputes only final prompt token");
    expect(gptoss_compute_swa_recompute_start(1024, 2000, /*swa_reused=*/false) == 896u,
           "SWA miss with 1024 matched skips 896 Global KV tokens and recomputes 128 SWA window");
    expect(gptoss_compute_swa_recompute_start(100, 500, /*swa_reused=*/false) == 0u,
           "SWA miss with matched < 128 recomputes full matched prefix");
    expect(gptoss_compute_swa_recompute_start(512, 512, /*swa_reused=*/false) == 384u,
           "SWA miss on 512 full match skips 384 Global KV tokens and recomputes last 128");
}

void test_live_kv_admission_and_rebuild_predicate() {
    GenerationRequest req{};
    req.prompt_ids.resize(kGptOssPageTokens - 1);
    req.max_tokens = 1;
    expect(gptoss_request_kv_pages(req) == 1u, "prompt + output exactly fill one KV page");
    req.max_tokens = 2;
    expect(gptoss_request_kv_pages(req) == 2u, "output crosses page boundary");

    expect(gptoss_can_admit_kv(10, 0, 9, 0.5), "idle worker can exceed soft watermark");
    expect(!gptoss_can_admit_kv(10, 0, 10, 0.0), "one page stays pinned for graph padding");
    expect(!gptoss_can_admit_kv(10, 10, 1, 0.0), "full pool cannot admit another page");
    expect(gptoss_can_admit_kv(10, 2, 2, 0.2), "small requests bypass soft watermark");
    expect(!gptoss_can_admit_kv(10, 8, 2, 0.2), "small requests obey physical page limit");
    expect(gptoss_can_admit_kv(10, 2, 7, 0.0), "zero watermark permits all remaining pages");
    expect(!gptoss_can_admit_kv(10, 2, 8, 0.0), "zero watermark still protects pad page");

    BackendConfig cfg{};
    cfg.kv_admission_watermark = 0.85;
    expect(!cfg.live_watermark && cfg.admission_watermark() == 0.85,
           "static configuration reports static watermark");
    cfg.live_watermark = std::make_shared<std::atomic<double>>(0.5);
    expect(!gptoss_can_admit_kv(10, 2, 4, cfg.admission_watermark()),
           "live watermark defers large request while busy");
    cfg.live_watermark->store(0.7);
    expect(gptoss_can_admit_kv(10, 2, 4, cfg.admission_watermark()),
           "raised live watermark admits request immediately");

    // Hot-reload rebuild predicate checks.
    GptOssEngineConfig base{};
    GptOssEngineConfig same = base;
    expect(!gptoss_requires_runtime_rebuild(base, same),
           "identical engine config requires no rebuild");
    GptOssEngineConfig changed = base;
    changed.max_kv_pages = base.max_kv_pages + 64u;
    expect(gptoss_requires_runtime_rebuild(base, changed),
           "changing max_kv_pages triggers runtime rebuild");
    changed = base;
    changed.max_batch_size = 32u;
    expect(gptoss_requires_runtime_rebuild(base, changed),
           "changing max_batch_size triggers runtime rebuild");
    changed = base;
    changed.enable_cuda_graphs = !base.enable_cuda_graphs;
    expect(gptoss_requires_runtime_rebuild(base, changed),
           "toggling enable_cuda_graphs triggers runtime rebuild");
}

void test_rng_and_topk_sampler() {
    GptOssRequestRng r1(int64_t{42});
    GptOssRequestRng r2(int64_t{42});
    GptOssRequestRng r3(int64_t{99});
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

    const std::array<float, 4> vals = {1.0f, 10.0f, 9.0f, -5.0f};
    const std::array<int32_t, 4> ids = {10, 42, 77, 99};
    expect(gptoss_sample_from_topk_cpu(vals, ids, 0.0f, 0, 1.0f, 0.99) == 42,
           "temp=0 picks argmax");
    expect(gptoss_sample_from_topk_cpu(vals, ids, 1.0f, 1, 1.0f, 0.99) == 42,
           "top_k=1 picks argmax");
    expect(gptoss_sample_from_topk_cpu(vals, ids, 1.0f, 2, 1.0f, 0.01) == 42,
           "low uniform picks highest prob token");
    expect(gptoss_sample_from_topk_cpu(vals, ids, 1.0f, 2, 1.0f, 0.99) == 77,
           "high uniform with top_k=2 picks second token");
    expect(gptoss_sample_from_topk_cpu(vals, ids, 1.0f, 0, 0.5f, 0.999) == 42,
           "tight top_p restricts nucleus to top-1 token");

    GenerationRequest req{};
    expect(!gptoss_has_sampling_penalties(req), "default request has no penalties");
    req.repetition_penalty = 1.1;
    expect(gptoss_has_sampling_penalties(req), "repetition_penalty detected");
    req.repetition_penalty = 1.0;
    req.frequency_penalty = 0.2;
    expect(gptoss_has_sampling_penalties(req), "frequency_penalty detected");
}

} // namespace

int main() {
    test_to_gptoss_engine_config_mapping();
    test_gptoss_budget_from_engine();
    test_registry_registration_and_device_guard();
    test_swa_slot_lru_and_prefix_recompute();
    test_live_kv_admission_and_rebuild_predicate();
    test_rng_and_topk_sampler();
    std::cout << "engine_gptoss_backend_test PASS (" << g_checks << " checks)\n";
    return 0;
}
