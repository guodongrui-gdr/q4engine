#include "engine/models/qwen4/cuda_backend_internal.hpp"
#include "engine/models/qwen4/dflash2.hpp"
#include "engine/core/generation_delivery.hpp"

#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>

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

void test_to_engine_config_mapping() {
    BackendConfig bc{};
    expect(bc.index_path.empty() && EngineConfig{}.index_path.empty(),
           "weight discovery defaults to safetensors without a TSV");
    bc.model_dir = "fixtures/model";
    bc.index_path = "fixtures/weights.tsv";
    bc.max_batch_size = 16;
    bc.max_batched_tokens = 4096;
    bc.max_kv_pages = 320;
    bc.max_resident_states = 24;
    bc.mtp_depth = 2;
    bc.enable_cuda_graphs = false;
    bc.config_hash = 0x123456789ABCDEF0ULL;

    const EngineConfig ec = to_engine_config(bc);
    expect(ec.model_dir == bc.model_dir, "model_dir mapped faithfully");
    expect(ec.index_path == bc.index_path, "index_path mapped faithfully");
    expect(ec.max_batch_size == 16, "max_batch_size mapped faithfully");
    expect(ec.max_batched_tokens == 4096, "max_batched_tokens mapped faithfully");
    expect(ec.max_kv_pages == 320, "max_kv_pages mapped faithfully");
    expect(ec.max_resident_states == 24, "max_resident_states mapped faithfully");
    expect(ec.mtp_depth == 2, "mtp_depth mapped faithfully");
    expect(!ec.enable_cuda_graphs, "enable_cuda_graphs=false mapped faithfully");
    expect(ec.config_hash == bc.config_hash, "config_hash mapped faithfully");
    expect(ec.scratch_bytes == 0,
           "default 256 MiB scratch_arena_bytes maps to 0 (auto-size)");

    bc.scratch_arena_bytes = size_t{4} << 30;
    bc.enable_cuda_graphs = true;
    const EngineConfig ec2 = to_engine_config(bc);
    expect(ec2.scratch_bytes == (size_t{4} << 30),
           "explicit non-default scratch_arena_bytes propagated faithfully");
    expect(ec2.enable_cuda_graphs, "enable_cuda_graphs=true mapped faithfully");

    // Undersized explicit scratch_bytes must clamp up to min_scratch_bytes to prevent arena overflow.
    EngineConfig small_scratch = ec2;
    small_scratch.scratch_bytes = size_t{512} << 20;
    const EngineMemoryPlan small_plan = plan_engine_memory(small_scratch);
    expect(small_plan.min_scratch_bytes > (size_t{512} << 20),
           "4096-token Qwen4 plan requires more than 512 MiB scratch");
    expect(small_plan.scratch_arena_bytes == small_plan.min_scratch_bytes,
           "undersized explicit scratch_bytes clamps to min_scratch_bytes");

    EngineConfig large_scratch = ec2;
    large_scratch.scratch_bytes = small_plan.min_scratch_bytes + (size_t{64} << 20);
    const EngineMemoryPlan large_plan = plan_engine_memory(large_scratch);
    expect(large_plan.scratch_arena_bytes == large_scratch.scratch_bytes,
           "explicit scratch_bytes above minimum is honored");
}

void test_budget_consistency_with_plan_engine_memory() {
    BackendConfig bc{};
    bc.max_batch_size = 1;
    bc.max_batched_tokens = 8192;
    bc.max_kv_pages = SessionGeometry::kMaxPagesPerSequence; // 497 (1M single-seq)
    bc.max_resident_states = 2;
    bc.enable_cuda_graphs = true;

    const EngineMemoryPlan plan = plan_engine_memory(to_engine_config(bc));
    const BudgetSnapshot snap = backend_budget_from_engine(bc);

    expect(snap.max_kv_pages == plan.max_kv_pages, "max_kv_pages matches plan");
    expect(snap.max_resident_states == plan.max_resident_states,
           "max_resident_states matches plan");
    expect(snap.kv_cache_bytes == plan.kv_cache_total_bytes,
           "kv_cache_bytes matches plan");
    expect(snap.resident_state_bytes == plan.resident_states_total_bytes,
           "resident_state_bytes matches plan");
    expect(snap.weights.scratch_arena_bytes == plan.scratch_arena_bytes,
           "scratch_arena_bytes matches plan");
    expect(snap.cuda_graph_overhead_bytes ==
               plan.cuda_graphs_total_bytes + plan.rope_table_bytes,
           "cuda_graph_overhead_bytes includes graph + rope table bytes");
    expect(snap.total_vram_bytes() == plan.total_vram_bytes,
           "total_vram_bytes matches plan_engine_memory exactly");
    expect(snap.total_host_ram_bytes() == plan.host_ram_bytes,
           "total_host_ram_bytes matches plan_engine_memory exactly");
    expect(snap.fits_96gb() == plan.fits_vram,
           "fits_96gb agrees with plan.fits_vram");
    expect(snap.headroom_96gb_bytes() == plan.headroom_bytes,
           "headroom_96gb_bytes agrees with plan.headroom_bytes");
    expect(snap.fits_96gb(), "1M single-seq config fits 96 GiB");

    // 128K x 32 config check.
    BackendConfig bc32{};
    bc32.max_batch_size = 32;
    bc32.max_batched_tokens = 8192;
    bc32.max_kv_pages = 32u * 63u;
    bc32.max_resident_states = 32;
    bc32.enable_cuda_graphs = true;
    const EngineMemoryPlan plan32 = plan_engine_memory(to_engine_config(bc32));
    const BudgetSnapshot snap32 = backend_budget_from_engine(bc32);
    expect(snap32.total_vram_bytes() == plan32.total_vram_bytes,
           "128K x 32 total_vram_bytes matches plan_engine_memory exactly");
    expect(snap32.fits_96gb(), "128K x 32 fits 96 GiB");
}

void test_factory_registration_and_no_gpu_error() {
    register_cuda_backend_factory(nullptr);
    expect(!q4_cuda_backend_registered(),
           "factory initially unregistered after reset");

    register_q4_cuda_backend();
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    expect(q4_cuda_backend_registered(),
           "CUDA build registers Q4EngineBackend factory");
#else
    expect(!q4_cuda_backend_registered(),
           "CPU-only build leaves CUDA factory unregistered");
#endif

    // Verify clean failure when model_dir is omitted on live backend, then configure a mock path.
    BackendConfig live_cfg{};
    live_cfg.dry_run = false;
    std::string err;
    auto missing_model = create_engine_backend(live_cfg, &err);
    expect(missing_model == nullptr && err.find("missing model directory") != std::string::npos,
           "create_engine_backend(dry_run=false) requires --model / Q4_MODEL_DIR");

    live_cfg.model_dir = "/models/mock-qwen4";
    err.clear();
    const bool avail = cuda_backend_device_available(&err);
    expect(!avail, "cuda_backend_device_available returns false under CUDA_VISIBLE_DEVICES=''");
    expect(!err.empty(), "cuda_backend_device_available provides diagnostic error");

    err.clear();
    auto live = create_engine_backend(live_cfg, &err);
    expect(live == nullptr,
           "create_engine_backend(dry_run=false) returns nullptr with no CUDA device");
    expect(!err.empty(),
           "create_engine_backend(dry_run=false) reports clear error string");

    // Verify custom factory hook is observable via q4_cuda_backend_registered().
    auto dummy_factory = [](const BackendConfig&, std::string* e) -> std::unique_ptr<IEngineBackend> {
        if (e != nullptr) *e = "dummy factory invoked";
        return nullptr;
    };
    register_cuda_backend_factory(dummy_factory);
#if !defined(__CUDACC__) && !defined(Q4_ENGINE_WITH_CUDA)
    expect(q4_cuda_backend_registered(),
           "q4_cuda_backend_registered observes registered factory on CPU build");
#endif
    err.clear();
    auto dummy_res = create_engine_backend(live_cfg, &err);
    expect(dummy_res == nullptr && err == "dummy factory invoked",
           "create_engine_backend dispatches through registered factory");
    register_cuda_backend_factory(nullptr);

    // Dry-run backend must continue to succeed regardless of CUDA availability.
    BackendConfig dry_cfg{};
    dry_cfg.dry_run = true;
    err.clear();
    auto dry = create_engine_backend(dry_cfg, &err);
    expect(dry != nullptr && dry->is_dry_run() && dry->is_ready(),
           "dry_run backend stays available with no CUDA device");
}

void test_request_rng_and_penalties_helpers() {
    // Determinism for identical seeds.
    RequestRng a(int64_t{42});
    RequestRng b(int64_t{42});
    bool any_distinct = false;
    double prev = -1.0;
    for (int i = 0; i < 64; ++i) {
        const double ua = a.next_uniform();
        const double ub = b.next_uniform();
        expect(ua == ub, "same seed must produce identical uniform_u sequence");
        expect(ua >= 0.0 && ua < 1.0, "uniform_u must lie in [0.0, 1.0)");
        if (i > 0 && ua != prev) any_distinct = true;
        prev = ua;
    }
    expect(any_distinct, "RequestRng must produce distinct values across steps");

    // Different seeds diverge.
    RequestRng c(int64_t{43});
    RequestRng d(int64_t{42});
    expect(c.next_uniform() != d.next_uniform(),
           "different seeds must produce distinct sequences");

    // Unseeded PRNG does not collapse to constant 0.5.
    RequestRng unseeded;
    bool unseeded_varied = false;
    const double u0 = unseeded.next_uniform();
    expect(u0 >= 0.0 && u0 < 1.0, "unseeded uniform_u must lie in [0.0, 1.0)");
    for (int i = 0; i < 16; ++i) {
        const double ui = unseeded.next_uniform();
        expect(ui >= 0.0 && ui < 1.0, "unseeded uniform_u must lie in [0.0, 1.0)");
        if (ui != u0 && ui != 0.5) unseeded_varied = true;
    }
    expect(unseeded_varied, "unseeded RequestRng must vary across draws");

    // Penalty detection helper.
    GenerationRequest req{};
    expect(!has_sampling_penalties(req), "default GenerationRequest has no penalties");
    req.repetition_penalty = 1.1;
    expect(has_sampling_penalties(req), "repetition_penalty != 1.0 detected");
    req.repetition_penalty = 1.0;
    req.frequency_penalty = 0.2;
    expect(has_sampling_penalties(req), "frequency_penalty != 0.0 detected");
    req.frequency_penalty = 0.0;
    req.presence_penalty = -0.1;
    expect(has_sampling_penalties(req), "presence_penalty != 0.0 detected");
    req.greedy = true;
    req.temperature = 0.8;
    req.top_k = 20;
    auto policy = make_qwen4_sampling_options(req);
    expect(!policy.greedy && policy.temperature == 0.0f,
           "explicit greedy applies penalties before argmax");
    req.greedy = false;
    policy = make_qwen4_sampling_options(req);
    expect(!policy.greedy && policy.temperature == 0.8f,
           "stochastic penalty path keeps its temperature");
    req.top_k = 1;
    policy = make_qwen4_sampling_options(req);
    expect(!policy.greedy && policy.temperature == 0.0f,
           "top_k=1 still applies penalties before argmax");
    req.presence_penalty = 0.0;
    policy = make_qwen4_sampling_options(req);
    expect(policy.greedy && policy.temperature == 0.0f,
           "top_k=1 shares the greedy target path");
}

void test_select_decode_graph_bucket() {
    const std::array<size_t, 6> buckets = {1, 2, 4, 8, 16, 32};
    expect(select_decode_graph_bucket(0, buckets) == 0, "bucket(0) == 0");
    expect(select_decode_graph_bucket(1, buckets) == 1, "bucket(1) == 1");
    expect(select_decode_graph_bucket(2, buckets) == 2, "bucket(2) == 2");
    expect(select_decode_graph_bucket(3, buckets) == 4, "bucket(3) == 4");
    expect(select_decode_graph_bucket(4, buckets) == 4, "bucket(4) == 4");
    expect(select_decode_graph_bucket(5, buckets) == 8, "bucket(5) == 8");
    expect(select_decode_graph_bucket(8, buckets) == 8, "bucket(8) == 8");
    expect(select_decode_graph_bucket(9, buckets) == 16, "bucket(9) == 16");
    expect(select_decode_graph_bucket(16, buckets) == 16, "bucket(16) == 16");
    expect(select_decode_graph_bucket(17, buckets) == 32, "bucket(17) == 32");
    expect(select_decode_graph_bucket(32, buckets) == 32, "bucket(32) == 32");
    expect(select_decode_graph_bucket(33, buckets) == 0, "bucket(33) == 0");

    // Empty bucket list and unsorted bucket list handling.
    expect(select_decode_graph_bucket(1, {}) == 0, "empty buckets returns 0");
    const std::array<size_t, 3> unsorted = {16, 4, 8};
    expect(select_decode_graph_bucket(5, unsorted) == 8, "unsorted buckets picks smallest fit");
    expect(select_decode_graph_bucket(17, unsorted) == 0, "unsorted buckets returns 0 if none fits");
}

void test_to_engine_config_and_budget_with_mtp3() {
    BackendConfig bc{};
    bc.max_batch_size = 32;
    bc.max_batched_tokens = 8192;
    bc.max_kv_pages = 512;
    bc.max_resident_states = 32;
    bc.mtp_depth = 3;
    bc.enable_cuda_graphs = true;

    const EngineConfig ec = to_engine_config(bc);
    expect(ec.mtp_depth == 3, "to_engine_config preserves mtp_depth=3");
    expect(ec.max_batch_size == 32, "to_engine_config preserves max_batch_size=32");
    expect(ec.enable_cuda_graphs, "to_engine_config preserves enable_cuda_graphs=true");

    const EngineMemoryPlan plan = plan_engine_memory(ec);
    const BudgetSnapshot snap = backend_budget_from_engine(bc);
    expect(snap.draft_bytes == plan.mtp_total_vram_bytes, "MTP is a subset of the planned VRAM");
    expect(snap.total_vram_bytes() == plan.total_vram_bytes,
           "mtp_depth=3 total_vram_bytes matches plan_engine_memory");
    expect(snap.total_host_ram_bytes() == plan.host_ram_bytes,
           "mtp_depth=3 total_host_ram_bytes matches plan_engine_memory");
    expect(snap.fits_96gb() == plan.fits_vram,
           "mtp_depth=3 fits_96gb matches plan.fits_vram");
}

void test_dflash_budget_breakdown() {
    BackendConfig cfg{};
    cfg.dry_run = true;
    cfg.dflash_model_dir = "/tmp/fake-dflash";
    const EngineMemoryPlan plan = plan_engine_memory(to_engine_config(cfg));
    const BudgetSnapshot snap = backend_budget_from_engine(cfg);
    expect(plan.dflash_total_vram_bytes > 0 && snap.draft_bytes == plan.dflash_total_vram_bytes,
           "DFlash2 draft budget includes the verification snapshots");
    expect(snap.gdn_recurrent_state_bytes == plan.gdn_recurrent_state_bytes,
           "GDN recurrent state excludes verification snapshots");
    expect(snap.kv_cache_bytes == plan.kv_cache_total_bytes + plan.dflash_kv_cache_bytes,
           "KV Cache includes draft pages");
    expect(snap.resident_state_bytes == plan.resident_states_total_bytes + plan.dflash_snapshot_states_bytes,
           "resident states include DFlash2 snapshots");
    expect(snap.total_vram_bytes() == plan.total_vram_bytes,
           "planned VRAM includes DFlash2 exactly once");
}

void test_to_engine_config_ple_table_auto_enable() {
    // 1. Live (!dry_run) config with sufficient headroom auto-enables GPU-resident PLE table.
    BackendConfig live{};
    live.dry_run = false;
    live.max_batch_size = 32;
    live.max_batched_tokens = 8192;
    live.max_kv_pages = 280;
    live.max_resident_states = 40;
    live.enable_cuda_graphs = true;

    const EngineConfig live_ec = to_engine_config(live);
    expect(live_ec.ple_table_on_gpu,
           "live (!dry_run) default config auto-enables ple_table_on_gpu");
    const EngineMemoryPlan live_plan = plan_engine_memory(live_ec);
    expect(live_plan.fits_vram && live_plan.headroom_bytes >= (int64_t{2} << 30),
           "live ple_table_on_gpu config fits 96 GiB with >= 2 GiB headroom");

    // 2. dry_run == true keeps ple_table_on_gpu == false so dry-run budgets stay unchanged.
    BackendConfig dry = live;
    dry.dry_run = true;
    const EngineConfig dry_ec = to_engine_config(dry);
    expect(!dry_ec.ple_table_on_gpu,
           "dry_run config keeps ple_table_on_gpu == false");

    // 3. Oversized KV pool leaving < 2 GiB headroom keeps ple_table_on_gpu == false.
    BackendConfig huge_kv = live;
    huge_kv.max_kv_pages = 3200;
    const EngineConfig huge_ec = to_engine_config(huge_kv);
    expect(!huge_ec.ple_table_on_gpu,
           "max_kv_pages=3200 without >= 2 GiB headroom keeps ple_table_on_gpu == false");
    EngineConfig huge_probe = huge_ec;
    huge_probe.ple_table_on_gpu = true;
    const EngineMemoryPlan huge_plan = plan_engine_memory(huge_probe);
    expect(!huge_plan.fits_vram || huge_plan.headroom_bytes < (int64_t{2} << 30),
           "probe confirms max_kv_pages=3200 with ple_table_on_gpu lacks 2 GiB headroom");
}

void test_pack_batched_prefill_inputs() {
    BatchedPrefillPack pack;

    // 1. Empty batch clears output cleanly.
    pack.token_ids.push_back(999);
    pack_batched_prefill_inputs({}, 16, pack);
    expect(pack.num_seqs == 0 && pack.total_tokens == 0 && pack.total_chunks == 0,
           "empty pack resets counters");
    expect(!pack.use_chunked_cp && pack.token_ids.empty() && pack.block_table.empty(),
           "empty pack clears buffers");

    // 2. Variable-length multi-sequence pack with chunk offsets, zero-padded block table,
    //    mixed start_pos, empty pages, and initial states.
    std::vector<int32_t> p0(10), p1(135), p2(64);
    for (size_t i = 0; i < p0.size(); ++i) p0[i] = static_cast<int32_t>(100 + i);
    for (size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<int32_t>(1000 + i);
    for (size_t i = 0; i < p2.size(); ++i) p2[i] = static_cast<int32_t>(2000 + i);
    const std::vector<PageId> pages0 = {7, 9};
    const std::vector<PageId> pages1 = {};
    const std::vector<PageId> pages2 = {3, 4, 5, 6, 8};

    const std::array<BatchedPrefillSeqDesc, 3> seqs = {{
        {p0, 0, 10, 11, pages0, false},
        {p1, 6, 129, 22, pages1, true},
        {p2, 0, 64, 33, pages2, false},
    }};
    pack_batched_prefill_inputs(seqs, 16, pack);

    expect(pack.num_seqs == 3, "num_seqs == 3");
    expect(pack.total_tokens == 203, "total_tokens == 203");
    expect(pack.total_chunks == 5, "total_chunks == ceil(10/64)+ceil(129/64)+ceil(64/64) == 5");
    expect(pack.use_chunked_cp, "use_chunked_cp true when any seq > 64");
    expect(pack.max_pages_used == 5, "max_pages_used == max page count across batch");
    expect(pack.max_visible_blocks == static_cast<int32_t>((134u + 1u) / 4u),
           "max_visible_blocks reflects max pos across batch");

    expect(pack.cu_seqlens_q.size() == 4 && pack.cu_seqlens_q[0] == 0 &&
               pack.cu_seqlens_q[1] == 10 && pack.cu_seqlens_q[2] == 139 &&
               pack.cu_seqlens_q[3] == 203,
           "cu_seqlens_q matches prefix sums");
    expect(pack.chunk_offsets.size() == 4 && pack.chunk_offsets[0] == 0 &&
               pack.chunk_offsets[1] == 1 && pack.chunk_offsets[2] == 4 &&
               pack.chunk_offsets[3] == 5,
           "chunk_offsets matches ceil(n/64) prefix sums");
    expect(pack.state_indices[0] == 11 && pack.state_indices[1] == 22 &&
               pack.state_indices[2] == 33,
           "state_indices packed in order");
    expect(pack.seq_lens[0] == 10 && pack.seq_lens[1] == 135 && pack.seq_lens[2] == 64,
           "seq_lens reflect start_pos + num_tokens");
    expect(pack.has_initial_states[0] == 0 && pack.has_initial_states[1] == 1 &&
               pack.has_initial_states[2] == 0,
           "has_initial_states packed per seq");

    // Token / position / seq_id boundaries.
    expect(pack.token_ids[0] == 100 && pack.seq_ids[0] == 0 && pack.positions[0] == 0 &&
               pack.positions_i32[0] == 0 && pack.visible_blocks[0] == 0,
           "seq 0 first token metadata");
    expect(pack.token_ids[9] == 109 && pack.seq_ids[9] == 0 && pack.positions[9] == 9,
           "seq 0 last token metadata");
    expect(pack.token_ids[10] == 1006 && pack.seq_ids[10] == 1 && pack.positions[10] == 6 &&
               pack.positions_i32[10] == 6 && pack.visible_blocks[10] == 1,
           "seq 1 first token starts at start_pos=6");
    expect(pack.token_ids[138] == 1134 && pack.seq_ids[138] == 1 && pack.positions[138] == 134,
           "seq 1 last token metadata");
    expect(pack.token_ids[139] == 2000 && pack.seq_ids[139] == 2 && pack.positions[139] == 0,
           "seq 2 first token metadata");
    expect(pack.token_ids[202] == 2063 && pack.seq_ids[202] == 2 && pack.positions[202] == 63,
           "seq 2 last token metadata");

    // Zero-padded block_table rows [3, 5].
    expect(pack.block_table.size() == 15, "block_table size == num_seqs * max_pages_used");
    expect(pack.block_table[0] == 7 && pack.block_table[1] == 9 &&
               pack.block_table[2] == 0 && pack.block_table[3] == 0 && pack.block_table[4] == 0,
           "seq 0 block_table row zero-padded");
    for (size_t c = 0; c < 5; ++c) {
        expect(pack.block_table[5 + c] == 0, "seq 1 empty pages row all zero");
    }
    expect(pack.block_table[10] == 3 && pack.block_table[14] == 8,
           "seq 2 block_table row packed fully");

    // 3. Short sequences with total_tokens <= 64 disable chunked CP.
    const std::array<BatchedPrefillSeqDesc, 2> short_seqs = {{
        {p2, 0, 16, 1, pages0, false},
        {p2, 0, 20, 2, pages2, true},
    }};
    pack_batched_prefill_inputs(short_seqs, 3, pack);
    expect(pack.num_seqs == 2 && pack.total_tokens == 36 && pack.total_chunks == 2,
           "short batch counts exact (and reuse clears previous batch)");
    expect(!pack.use_chunked_cp, "use_chunked_cp false when all n_i <= 64 and total_tokens <= 64");
    expect(pack.max_pages_used == 3, "max_pages_used clamped to max_pages_cap=3");
    expect(pack.block_table.size() == 6 && pack.block_table[0] == 7 &&
               pack.block_table[1] == 9 && pack.block_table[2] == 0 &&
               pack.block_table[3] == 3 && pack.block_table[4] == 4 && pack.block_table[5] == 5,
           "clamped block_table rows match");

    // 4. Individual n_i <= 64 but total_tokens > 64 enables chunked CP.
    const std::array<BatchedPrefillSeqDesc, 2> mid_seqs = {{
        {p2, 0, 40, 1, pages0, false},
        {p2, 0, 40, 2, pages0, false},
    }};
    pack_batched_prefill_inputs(mid_seqs, 16, pack);
    expect(pack.total_tokens == 80 && pack.total_chunks == 2 && pack.use_chunked_cp,
           "use_chunked_cp true when total_tokens > 64 even if each n_i <= 64");
}

void test_select_mtp_verify_batch() {
    // 1. B=6 concurrent greedy requests with valid K=3 drafts -> all batched at K=3.
    std::vector<MtpBatchLaneCandidate> c6;
    for (uint64_t i = 0; i < 6; ++i) {
        c6.push_back({i + 1, true, true, 3, 20, true});
    }
    const auto s6 = select_mtp_verify_batch(c6, 3, 16);
    expect(s6.draft_len == 3 && s6.verify_indices.size() == 6 && s6.fallback_indices.empty(),
           "B=6 greedy MTP3 requests all selected at K=3");

    // 2. B=20 with max_mtp_batch=16 -> first 16 selected, 4 graceful fallback.
    std::vector<MtpBatchLaneCandidate> c20;
    for (uint64_t i = 0; i < 20; ++i) {
        c20.push_back({i + 1, true, true, 3, 50, true});
    }
    const auto s20 = select_mtp_verify_batch(c20, 3, 16);
    expect(s20.draft_len == 3 && s20.verify_indices.size() == 16 && s20.fallback_indices.size() == 4,
           "B=20 caps MTP batch at 16 and routes 4 to fallback");

    // 3. Ineligible lanes (non-greedy, missing drafts, remaining <= 1, no pending_tok) fallback.
    const std::array<MtpBatchLaneCandidate, 6> mixed_elig = {{
        {1, true, true, 3, 10, true},   // eligible
        {2, false, true, 3, 10, true},  // non-greedy
        {3, true, false, 3, 10, true},  // no drafts
        {4, true, true, 3, 1, true},    // remaining <= 1
        {5, true, true, 3, 10, false},  // no pending_tok
        {6, true, true, 3, 10, true},   // eligible
    }};
    const auto sm = select_mtp_verify_batch(mixed_elig, 3, 16);
    expect(sm.draft_len == 3 && sm.verify_indices.size() == 2 &&
               sm.verify_indices[0] == 0 && sm.verify_indices[1] == 5 &&
               sm.fallback_indices.size() == 4,
           "only eligible greedy lanes enter MTP verify batch");

    // 4. Mixed K throughput selection:
    //    {3,3,3,3,2} -> K=3 (4*4=16 > 5*3=15)
    //    {2,2,2,2,3} -> K=2 (5*3=15 > 1*4=4)
    const std::array<MtpBatchLaneCandidate, 5> mk_a = {{
        {1, true, true, 3, 10, true},
        {2, true, true, 3, 10, true},
        {3, true, true, 3, 10, true},
        {4, true, true, 3, 10, true},
        {5, true, true, 2, 10, true},
    }};
    const auto sa = select_mtp_verify_batch(mk_a, 3, 16);
    expect(sa.draft_len == 3 && sa.verify_indices.size() == 4 && sa.fallback_indices.size() == 1 &&
               sa.fallback_indices[0] == 4,
           "mixed {3,3,3,3,2} picks K=3 and falls back lane 4");

    const std::array<MtpBatchLaneCandidate, 5> mk_b = {{
        {1, true, true, 2, 10, true},
        {2, true, true, 2, 10, true},
        {3, true, true, 2, 10, true},
        {4, true, true, 2, 10, true},
        {5, true, true, 3, 10, true},
    }};
    const auto sb = select_mtp_verify_batch(mk_b, 3, 16);
    expect(sb.draft_len == 2 && sb.verify_indices.size() == 5 && sb.fallback_indices.empty(),
           "mixed {2,2,2,2,3} picks K=2 including all 5 lanes");

    // 5. Token cap limits verify batch size so B*(K+1) <= max_tokens_cap.
    const auto sc = select_mtp_verify_batch(c6, 3, 16, /*max_tokens_cap=*/12);
    expect(sc.draft_len == 3 && sc.verify_indices.size() == 3 && sc.fallback_indices.size() == 3,
           "max_tokens_cap=12 limits K=3 batch to 3 lanes");

    // 6. mtp_depth=0 sends everything to fallback.
    const auto s0 = select_mtp_verify_batch(c6, 0, 16);
    expect(s0.draft_len == 0 && s0.verify_indices.empty() && s0.fallback_indices.size() == 6,
           "mtp_depth=0 routes all lanes to fallback");
}

void test_pack_mtp_verify_step_major_and_ple_prior() {
    constexpr size_t B = 4;
    constexpr size_t K = 3;
    const std::array<int32_t, K> d0 = {101, 102, 103};
    const std::array<int32_t, K> d1 = {201, 202, 203};
    const std::array<int32_t, K> d2 = {301, 302, 303};
    const std::array<int32_t, K> d3 = {401, 402, 403};
    const std::vector<PageId> p0 = {5, 6};
    const std::vector<PageId> p1 = {7};
    const std::vector<PageId> p2 = {8, 9, 10};
    const std::vector<PageId> p3 = {11, 12};

    const std::array<MtpVerifyLaneDesc, B> lanes = {{
        {100, d0, 10, 1, p0, {10, 11}},
        {200, d1, 20, 2, p1, {20, 21}},
        {300, d2, 30, 3, p2, {30, 31}},
        {400, d3, 40, 4, p3, {40, 41}},
    }};

    MtpVerifyPack pack;
    pack_mtp_verify_step_major(lanes, K, 16, pack);

    expect(pack.batch_size == 4 && pack.draft_len == 3 && pack.steps == 4 &&
               pack.total_tokens == 16 && pack.max_pages_used == 3,
           "verify pack dimensions match B=4, K=3");
    expect(pack.cu_seqlens_q.size() == 5 && pack.cu_seqlens_q[0] == 0 &&
               pack.cu_seqlens_q[4] == 4,
           "verify cu_seqlens_q is [0,1,2,3,4]");
    expect(pack.seq_lens[0] == 14 && pack.seq_lens[3] == 44, "verify seq_lens = start_pos + 4");

    // Step-major verification: token_ids[t * B + b]
    expect(pack.token_ids[0 * B + 0] == 100 && pack.token_ids[1 * B + 0] == 101 &&
               pack.token_ids[3 * B + 0] == 103,
           "lane 0 step-major tokens");
    expect(pack.token_ids[0 * B + 2] == 300 && pack.token_ids[2 * B + 2] == 302 &&
               pack.positions[2 * B + 2] == 32 && pack.seq_ids[2 * B + 2] == 2 &&
               pack.visible_blocks[2 * B + 2] == 8,
           "lane 2 step-major metadata");

    // Zero-padded block_table rows [B, 3].
    expect(pack.block_table[1 * 3 + 0] == 7 && pack.block_table[1 * 3 + 1] == 0 &&
               pack.block_table[1 * 3 + 2] == 0,
           "lane 1 block_table row zero-padded");

    // PLE prior advancement ONLY over accepted tokens (never rejected drafts):
    const auto ple0 = advance_ple_prior_for_accepted({10, 11}, pack.token_ids, B, 0, /*accepted=*/0);
    expect(ple0[0] == 11 && ple0[1] == 100, "accepted=0 advances PLE by pending_tok only");
    const auto ple1 = advance_ple_prior_for_accepted({20, 21}, pack.token_ids, B, 1, /*accepted=*/1);
    expect(ple1[0] == 200 && ple1[1] == 201, "accepted=1 advances PLE by [pending, d0] only");
    const auto ple2 = advance_ple_prior_for_accepted({30, 31}, pack.token_ids, B, 2, /*accepted=*/2);
    expect(ple2[0] == 301 && ple2[1] == 302, "accepted=2 advances PLE by [pending, d0, d1] only");
    const auto ple3 = advance_ple_prior_for_accepted({40, 41}, pack.token_ids, B, 3, /*accepted=*/3);
    expect(ple3[0] == 402 && ple3[1] == 403, "accepted=3 advances PLE by [pending, d0, d1, d2]");
}

void test_pack_mtp_sync_eos_and_mixed_accepts() {
    constexpr size_t B_v = 4;
    const std::array<int32_t, 3> d0 = {};
    const std::array<int32_t, 3> d1 = {201, 202, 203};
    const std::array<int32_t, 3> d2 = {301};
    const std::array<int32_t, 3> d3 = {401, 402};
    const std::vector<PageId> p0 = {5, 6};
    const std::vector<PageId> p1 = {7};
    const std::vector<PageId> p2 = {8};
    const std::vector<PageId> p3 = {9, 10, 11};

    // Lane 0: accepted=0, continues (next_k=3)
    // Lane 1: accepted=3, hit EOS mid-draft (finished=true) -> excluded
    // Lane 2: accepted=1, remaining_after_commit=1 -> excluded
    // Lane 3: accepted=2, remaining_after_commit=2 (next_k=1)
    const std::array<MtpSyncLaneInput, B_v> sync_in = {{
        {0, 0, 999, false, 11, 10, 1, p0, std::span<const int32_t>(d0.data(), 0)},
        {1, 3, 888, true,  24, 10, 2, p1, std::span<const int32_t>(d1.data(), 3)},
        {2, 1, 777, false, 32,  1, 3, p2, std::span<const int32_t>(d2.data(), 1)},
        {3, 2, 666, false, 43,  2, 4, p3, std::span<const int32_t>(d3.data(), 2)},
    }};

    MtpSyncPack sp;
    pack_mtp_sync_from_verify(sync_in, B_v, 3, 16, sp);

    expect(sp.num_seqs == 2, "only lanes 0 and 3 continue into re-draft");
    expect(sp.total_tokens == 4, "total_tokens = (0+1) + (2+1) == 4");
    expect(sp.draft_steps == 3, "draft_steps = max(3, 1) == 3");
    expect(sp.orig_lanes.size() == 2 && sp.orig_lanes[0] == 0 && sp.orig_lanes[1] == 3,
           "orig_lanes preserves mapping to verify batch");
    expect(sp.lane_next_k[0] == 3 && sp.lane_next_k[1] == 1,
           "per-lane next_k preserved (3 for lane 0, 1 for lane 3)");
    expect(sp.cu_seqlens_q.size() == 3 && sp.cu_seqlens_q[0] == 0 &&
               sp.cu_seqlens_q[1] == 1 && sp.cu_seqlens_q[2] == 4,
           "sync cu_seqlens_q exact");
    expect(sp.seq_lens[0] == 11 && sp.seq_lens[1] == 43, "sync seq_lens exact");
    expect(sp.max_pages_used == 3, "sync max_pages_used == 3");

    // Lane 0 (sync_idx=0): 1 token -> shifted=[999], unshifted pos=10, src_row=0*4+0=0
    expect(sp.draft_token_ids[0] == 999 && sp.positions[0] == 10 &&
               sp.seq_ids[0] == 0 && sp.src_row_indices[0] == 0,
           "sync lane 0 token metadata exact");

    // Lane 3 (sync_idx=1): 3 tokens -> shifted=[401, 402, 666], unshifted pos=[40,41,42],
    // src_row = [0*4+3, 1*4+3, 2*4+3] = [3, 7, 11]
    expect(sp.draft_token_ids[1] == 401 && sp.draft_token_ids[2] == 402 &&
               sp.draft_token_ids[3] == 666,
           "sync lane 3 shifted tokens exact");
    expect(sp.positions[1] == 40 && sp.positions[2] == 41 && sp.positions[3] == 42,
           "sync lane 3 unshifted positions exact");
    expect(sp.src_row_indices[1] == 3 && sp.src_row_indices[2] == 7 &&
               sp.src_row_indices[3] == 11,
           "sync lane 3 step-major src_row_indices exact");
    expect(sp.seq_ids[1] == 1 && sp.seq_ids[2] == 1 && sp.seq_ids[3] == 1,
           "sync lane 3 seq_ids exact");
}

void test_budget_consistency_batched_mtp_vram() {
    for (size_t max_b : {size_t{1}, size_t{4}, size_t{16}, size_t{32}}) {
        BackendConfig bc{};
        bc.dry_run = true;
        bc.max_batch_size = max_b;
        bc.max_batched_tokens = 8192;
        bc.max_kv_pages = 1024;
        bc.max_resident_states = 32;
        bc.mtp_depth = 3;
        bc.enable_cuda_graphs = true;

        const EngineConfig ec = to_engine_config(bc);
        const EngineMemoryPlan plan = plan_engine_memory(ec);
        const BudgetSnapshot snap = backend_budget_from_engine(bc);
        expect(snap.total_vram_bytes() == plan.total_vram_bytes,
               "batched MTP3 total_vram_bytes matches plan");
        expect(plan.mtp_snapshot_states_bytes ==
                   std::max<size_t>(mtp_verify_snapshot_slot_count(max_b, 3),
                                    kMtpMaxDraftSteps + 1u) *
                       plan.resident_state_slot_bytes,
               "batched MTP3 snapshot bytes match allocated slot formula");
        expect(plan.fits_vram, "batched MTP3 fits 96 GiB");
    }

    // Check live q4_serve config (max_batch_size=32, max_kv_pages=1024, mtp_depth=3, GPU PLE).
    BackendConfig live{};
    live.dry_run = false;
    live.max_batch_size = 32;
    live.max_batched_tokens = 8192;
    live.max_kv_pages = 1024;
    live.max_resident_states = 32;
    live.mtp_depth = 3;
    live.enable_cuda_graphs = true;
    const EngineConfig live_ec = to_engine_config(live);
    const EngineMemoryPlan live_plan = plan_engine_memory(live_ec);
    expect(live_plan.fits_vram && live_plan.headroom_bytes >= (int64_t{2} << 30),
           "live q4_serve config with batched MTP=3 (B=16) fits 96 GiB with >=2 GiB headroom");
}

void test_pack_mtp_verify_padded_buckets_and_sync() {
    constexpr size_t K = 3;
    constexpr StateSlotId kPadSlot = 31;
    constexpr PageId kPadPage = 999;

    const std::array<int32_t, K> d0 = {101, 102, 103};
    const std::array<int32_t, K> d1 = {201, 202, 203};
    const std::array<int32_t, K> d2 = {301, 302, 303};
    const std::array<int32_t, K> d3 = {401, 402, 403};
    const std::array<int32_t, K> d4 = {501, 502, 503};
    const std::vector<PageId> p0 = {10, 11};
    const std::vector<PageId> p1 = {12};
    const std::vector<PageId> p2 = {13, 14, 15};
    const std::vector<PageId> p3 = {16};
    const std::vector<PageId> p4 = {17, 18};

    const std::array<MtpVerifyLaneDesc, 5> all_lanes = {{
        {100, d0, 10, 1, p0, {10, 11}},
        {200, d1, 20, 2, p1, {20, 21}},
        {300, d2, 30, 3, p2, {30, 31}},
        {400, d3, 40, 4, p3, {40, 41}},
        {500, d4, 50, 5, p4, {50, 51}},
    }};

    // Test (B_live=3 -> B_pad=4) and (B_live=5 -> B_pad=8) and exact (B_live=4 -> B_pad=4).
    struct Case {
        size_t b_live;
        size_t b_pad;
    };
    const std::array<Case, 3> cases = {{{3, 4}, {5, 8}, {4, 4}}};
    for (const auto& c : cases) {
        MtpVerifyPack pack;
        pack_mtp_verify_step_major(
            std::span<const MtpVerifyLaneDesc>(all_lanes.data(), c.b_live),
            K, 16, pack, c.b_pad, kPadSlot, kPadPage);

        expect(pack.batch_size == static_cast<int32_t>(c.b_pad) &&
                   pack.active_batch_size == static_cast<int32_t>(c.b_live) &&
                   pack.total_tokens == static_cast<int32_t>(c.b_pad * (K + 1u)),
               "padded verify pack dimensions match B_pad");
        expect(pack.cu_seqlens_q.size() == c.b_pad + 1u &&
                   pack.cu_seqlens_q[c.b_pad] == static_cast<int32_t>(c.b_pad),
               "padded cu_seqlens_q covers all B_pad lanes");
        // Live lanes keep exact state, pages, has_initial_states=1, and step-major stride B_pad.
        for (size_t b = 0; b < c.b_live; ++b) {
            expect(pack.has_initial_states[b] == 1u, "live lane has_initial_states == 1");
            expect(pack.state_indices[b] == static_cast<int32_t>(all_lanes[b].state_slot),
                   "live lane preserves state slot");
            expect(pack.token_ids[0 * c.b_pad + b] == all_lanes[b].pending_tok &&
                       pack.token_ids[2 * c.b_pad + b] == all_lanes[b].drafts[1],
                   "live lane step-major tokens use B_pad stride");
            expect(pack.positions[3 * c.b_pad + b] ==
                       static_cast<int64_t>(all_lanes[b].start_pos + 3u),
                   "live lane step-major positions use B_pad stride");
            expect(pack.seq_ids[1 * c.b_pad + b] == static_cast<int32_t>(b),
                   "live lane seq_id matches lane index");
        }
        // Padded tail lanes are strictly isolated.
        const size_t mp = static_cast<size_t>(pack.max_pages_used);
        for (size_t b = c.b_live; b < c.b_pad; ++b) {
            expect(pack.has_initial_states[b] == 0u, "padded lane has_initial_states == 0");
            expect(pack.state_indices[b] == static_cast<int32_t>(kPadSlot),
                   "padded lane uses isolated pad_state_slot");
            expect(pack.block_table[b * mp] == static_cast<int32_t>(kPadPage),
                   "padded lane uses isolated pad_page_id");
            for (size_t col = 1; col < mp; ++col) {
                expect(pack.block_table[b * mp + col] == 0,
                       "padded lane tail block_table cols are zero");
            }
            expect(pack.seq_lens[b] == static_cast<int32_t>(K + 1u),
                   "padded lane seq_lens == steps");
            expect(pack.visible_blocks[0 * c.b_pad + b] == 0 &&
                       pack.visible_blocks[3 * c.b_pad + b] == 1,
                   "padded lane visible_blocks valid");
        }
    }

    // Verify PLE prior advance & sync row mapping with B_live=3 padded to B_pad=4.
    MtpVerifyPack pack4;
    pack_mtp_verify_step_major(
        std::span<const MtpVerifyLaneDesc>(all_lanes.data(), 3),
        K, 16, pack4, 4, kPadSlot, kPadPage);
    const auto ple1 = advance_ple_prior_for_accepted({20, 21}, pack4.token_ids, 4, 1, /*accepted=*/2);
    expect(ple1[0] == 201 && ple1[1] == 202,
           "padded PLE prior advance respects B_pad=4 stride and accepted prefix");
    const auto ple2 = advance_ple_prior_for_accepted({30, 31}, pack4.token_ids, 4, 2, /*accepted=*/0);
    expect(ple2[0] == 31 && ple2[1] == 300,
           "padded PLE prior advance with accepted=0 advances pending_tok only");

    // Lane 0: accept 3, continues; Lane 1: accept 1, EOS mid-draft (excluded); Lane 2: accept 2, continues.
    const std::array<MtpSyncLaneInput, 3> sync_in = {{
        {0, 3, 900, false, 14, 10, 1, p0, std::span<const int32_t>(d0.data(), 3)},
        {1, 1, 800, true,  22, 10, 2, p1, std::span<const int32_t>(d1.data(), 1)},
        {2, 2, 700, false, 33,  5, 3, p2, std::span<const int32_t>(d2.data(), 2)},
    }};
    MtpSyncPack sp;
    pack_mtp_sync_from_verify(sync_in, /*verify_batch_size=*/4, 3, 16, sp);
    expect(sp.num_seqs == 2 && sp.total_tokens == 7,
           "padded sync excludes EOS lane and keeps exact token count");
    // Lane 0 src_rows with B_pad=4: [0, 4, 8, 12]
    expect(sp.src_row_indices[0] == 0 && sp.src_row_indices[1] == 4 &&
               sp.src_row_indices[2] == 8 && sp.src_row_indices[3] == 12,
           "lane 0 src_row_indices use B_pad=4 stride");
    // Lane 2 src_rows with B_pad=4: [2, 6, 10]
    expect(sp.src_row_indices[4] == 2 && sp.src_row_indices[5] == 6 &&
               sp.src_row_indices[6] == 10,
           "lane 2 src_row_indices use B_pad=4 stride");

    // Validation guard: padding without valid pad_state_slot / pad_page_id must throw.
    bool threw = false;
    try {
        MtpVerifyPack bad;
        pack_mtp_verify_step_major(
            std::span<const MtpVerifyLaneDesc>(all_lanes.data(), 3),
            K, 16, bad, 4, kInvalidStateSlot, kPadPage);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect(threw, "padding with invalid pad_state_slot throws");
}

void test_mtp_batch_transitions_1_2_3_1_and_ple_commit() {
    // 回归测试：模拟 B=1 -> B=2 -> B=3 (补齐至 4) -> B=1 切换及混合接受数 {0, 1, 2, 3}，
    // 验证 PLE 历史记录与串行普通逐词生成 (MTP=0) 提交顺序完全一致，不会越过被拒草稿。
    constexpr size_t K = 3;
    constexpr StateSlotId kPadSlot = 31;
    constexpr PageId kPadPage = 999;

    struct LaneTrack {
        q4::PleTable::History ple_prior{10, 11};
        q4::PleTable::History ple_ref{10, 11};
        size_t pos = 8;
        StateSlotId slot = 1;
        std::vector<PageId> pages{1};
        int32_t pending = 100;
        std::array<int32_t, K> drafts{101, 102, 103};
    };
    std::array<LaneTrack, 3> tracks = {{
        {{10, 11}, {10, 11}, 8,  1, {1, 2}, 100, {101, 102, 103}},
        {{20, 21}, {20, 21}, 16, 2, {3},    200, {201, 202, 203}},
        {{30, 31}, {30, 31}, 24, 3, {4, 5}, 300, {301, 302, 303}},
    }};

    struct Step {
        size_t b_live;
        std::array<size_t, 3> accepted;
        std::array<int32_t, 3> emitted;
    };
    const std::array<Step, 4> steps = {{
        {1, {0, 0, 0}, {110, 0, 0}},   // B=1 (accepted=0)
        {2, {2, 1, 0}, {120, 220, 0}}, // B=2 (exact bucket 2)
        {3, {3, 0, 2}, {130, 230, 330}}, // B=3 (padded to bucket 4)
        {1, {1, 0, 0}, {140, 0, 0}},   // B=1 again
    }};

    for (size_t s = 0; s < steps.size(); ++s) {
        const auto& st = steps[s];
        const size_t b_cap = (st.b_live == 1) ? 1u : select_mtp_graph_bucket(st.b_live, 32);
        std::vector<MtpVerifyLaneDesc> descs;
        for (size_t b = 0; b < st.b_live; ++b) {
            descs.push_back(MtpVerifyLaneDesc{
                tracks[b].pending, tracks[b].drafts, tracks[b].pos,
                tracks[b].slot, tracks[b].pages, tracks[b].ple_prior});
        }
        MtpVerifyPack pack;
        pack_mtp_verify_step_major(
            descs, K, 16, pack, b_cap,
            b_cap > st.b_live ? kPadSlot : kInvalidStateSlot,
            b_cap > st.b_live ? kPadPage : kInvalidPage);

        std::vector<MtpSyncLaneInput> sync_in;
        for (size_t b = 0; b < st.b_live; ++b) {
            const size_t a = st.accepted[b];
            const size_t n_commit = a + 1u;
            tracks[b].ple_prior = advance_ple_prior_for_accepted(
                tracks[b].ple_prior, pack.token_ids, b_cap, b, a);
            // Reference MTP=0: advance one token at a time over [pending, d_0..d_{a-1}].
            for (size_t i = 0; i < n_commit; ++i) {
                const int32_t tok = (i == 0) ? tracks[b].pending : tracks[b].drafts[i - 1u];
                tracks[b].ple_ref[0] = tracks[b].ple_ref[1];
                tracks[b].ple_ref[1] = static_cast<int64_t>(tok);
            }
            expect(tracks[b].ple_prior == tracks[b].ple_ref,
                   "MTP PLE prior matches sequential MTP=0 across batch transition");

            tracks[b].pos += n_commit;
            sync_in.push_back(MtpSyncLaneInput{
                b, static_cast<int32_t>(a), st.emitted[b], false,
                tracks[b].pos, 16, tracks[b].slot, tracks[b].pages,
                std::span<const int32_t>(tracks[b].drafts.data(), a)});
            tracks[b].pending = st.emitted[b];
            for (size_t d = 0; d < K; ++d) {
                tracks[b].drafts[d] = st.emitted[b] + static_cast<int32_t>(d + 1u);
            }
        }
        MtpSyncPack sp;
        pack_mtp_sync_from_verify(sync_in, b_cap, K, 16, sp);
        expect(sp.num_seqs == static_cast<int32_t>(st.b_live),
               "sync preserves all continuing lanes across batch transition");
        size_t off = 0;
        for (size_t b = 0; b < st.b_live; ++b) {
            const size_t n_commit = st.accepted[b] + 1u;
            for (size_t i = 0; i < n_commit; ++i) {
                expect(sp.src_row_indices[off + i] == static_cast<int32_t>(i * b_cap + b),
                       "sync src_row_indices match step-major verify layout");
            }
            off += n_commit;
        }
    }
}

void test_prefill_slot_reuse_isolation() {
    // Reusing a previously-freed state_slot with has_initial_state=false across
    // consecutive prefill packs must produce 100% isolated metadata (zero leakage).
    const std::vector<int32_t> p_prev = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    const std::vector<PageId> pages_prev = {5, 6, 7};
    BatchedPrefillPack pack1;
    const std::array<BatchedPrefillSeqDesc, 1> d1 = {{
        {p_prev, 2, 8, /*state_slot=*/0, pages_prev, /*has_initial_state=*/true},
    }};
    pack_batched_prefill_inputs(d1, /*max_pages_cap=*/16, pack1);
    expect(pack1.has_initial_states.size() == 1 && pack1.has_initial_states[0] == 1u,
           "first pack has_initial_states == 1");
    expect(pack1.seq_lens[0] == 10 && pack1.max_pages_used == 3,
           "first pack seq_lens/max_pages_used exact");

    // Second request reuses slot 0 with start_pos=0, has_initial_state=false, fewer pages.
    const std::vector<int32_t> p_zh(34, 42);
    const std::vector<PageId> pages_zh = {0};
    BatchedPrefillPack pack2;
    const std::array<BatchedPrefillSeqDesc, 1> d2 = {{
        {p_zh, 0, 34, /*state_slot=*/0, pages_zh, /*has_initial_state=*/false},
    }};
    pack_batched_prefill_inputs(d2, /*max_pages_cap=*/16, pack2);
    expect(pack2.has_initial_states.size() == 1 && pack2.has_initial_states[0] == 0u,
           "reused slot pack resets has_initial_states == 0");
    expect(pack2.seq_lens[0] == 34 && pack2.positions[0] == 0 && pack2.positions_i32[0] == 0,
           "reused slot pack resets seq_lens and positions");
    expect(pack2.max_pages_used == 1 && pack2.block_table.size() == 1 && pack2.block_table[0] == 0,
           "reused slot pack isolates block_table");
    expect(pack2.visible_blocks[0] == 0 && pack2.visible_blocks[33] == 8,
           "reused slot pack visible_blocks exact for M=34");
    expect(pack2.cu_seqlens_q[0] == 0 && pack2.cu_seqlens_q[1] == 34 &&
               pack2.chunk_offsets[0] == 0 && pack2.chunk_offsets[1] == 1 &&
               !pack2.use_chunked_cp,
           "reused slot pack cu_seqlens/chunk_offsets exact for M=34");

    // Mixed batch B=4 with fresh slots: zero-padded block_table & zero has_initial_states.
    const std::vector<int32_t> p_a(30, 1), p_b(31, 2), p_c(34, 3), p_d(29, 4);
    const std::vector<PageId> pg_a = {1}, pg_b = {2, 3}, pg_c = {4}, pg_d = {5};
    BatchedPrefillPack pack_b4;
    const std::array<BatchedPrefillSeqDesc, 4> db4 = {{
        {p_a, 0, 30, 0, pg_a, false},
        {p_b, 0, 31, 1, pg_b, false},
        {p_c, 0, 34, 2, pg_c, false},
        {p_d, 0, 29, 3, pg_d, false},
    }};
    pack_batched_prefill_inputs(db4, /*max_pages_cap=*/16, pack_b4);
    expect(pack_b4.has_initial_states == std::vector<uint8_t>({0u, 0u, 0u, 0u}),
           "mixed_B4 has_initial_states all zero");
    expect(pack_b4.max_pages_used == 2 && pack_b4.block_table.size() == 8 &&
               pack_b4.block_table[1] == 0 && pack_b4.block_table[5] == 0 &&
               pack_b4.block_table[7] == 0,
           "mixed_B4 block_table rows strictly zero-padded");
}

void test_verified_output_limit() {
    GenerationRequest req{};
    req.max_tokens = 5;
    constexpr std::array<int32_t, 4> block{11, 12, 13, kImEndTokenId};
    auto limit = verified_output_limit(req, 1, block);
    expect(limit.count == block.size() && limit.hit_stop,
           "stop in final position includes bonus token and preserves exact state");
    limit = verified_output_limit(req, 3, block);
    expect(limit.count == 2 && !limit.hit_stop, "length precedes later stop");
    limit = verified_output_limit(req, 6, block);
    expect(limit.count == 0 && !limit.hit_stop, "exhausted budget never wraps");
    req.stop_token_ids = {99, 12};
    limit = verified_output_limit(req, 3, block);
    expect(limit.count == 2 && limit.hit_stop, "stop at length boundary wins");
    req.stop_token_ids = {99};
    limit = verified_output_limit(req, 1, block);
    expect(limit.count == block.size() && !limit.hit_stop, "custom stops override defaults");
    req.stop_token_ids = {11};
    limit = verified_output_limit(req, 1, block);
    expect(limit.count == 1 && limit.hit_stop, "stop inside accepted drafts truncates the tail");

    SessionPoolConfig cfg{};
    cfg.page_tokens = 32;
    cfg.max_pages = 8;
    cfg.max_state_slots = 4;
    SessionPool pool(cfg);
    const auto live = pool.create_session(0);
    pool.set_active(live, true);
    const std::vector<int32_t> prompt(29, 7);
    expect(pool.prepare_write(live, 36).has_value() && pool.commit_tokens(live, prompt, 10),
           "prepare prompt three tokens short of a page boundary");
    const auto snap = pool.fork_session(live);
    expect(snap != kInvalidSession && pool.prepare_write(live, 36).has_value(),
           "private writable tail forked from prompt");
    if (limit.count == block.size()) {
        constexpr std::array<int32_t, 4> inputs{10, 11, 12, 13};
        expect(pool.commit_tokens(live, inputs, block.back()), "commit complete block");
        pool.set_active(live, false);
    } else {
        pool.destroy_session(live);
    }
    auto longer = prompt;
    longer.insert(longer.end(), {10, 11, 12, 13});
    const auto match = pool.lookup_prefix(longer, 0, live);
    expect(!pool.has_session(live) && pool.stats().prefix_entries == 0,
           "truncated tail cannot leave a resident session or publish a full page");
    expect(match.kind == PrefixMatchKind::ExactResidentTail && match.source_session == snap &&
               match.matched_tokens == prompt.size(),
           "prompt snapshot remains the longest reusable prefix");
    std::string error;
    expect(pool.verify_invariants(error), "session invariants after discarding truncated tail");
}

void test_exact_resident_tail_pending_token_guards() {
    SessionView source{};
    source.id = 19;
    source.state_slot = 3;
    source.committed_pos = 4096;
    const PromptHiddenTag tag{source.id, source.committed_pos};
    expect(tag.matches(source, 3, 4096), "cached hidden row matches its idle prompt");
    const PromptHiddenTag packed{source.id, source.committed_pos, PromptCapture::PackedTopK};
    EngineSamplingOptions opts{};
    expect(tag.supports(opts) && !packed.supports(opts), "packed rows skip greedy replay");
    opts.greedy = false;
    opts.temperature = 0.8f;
    for (int k : {0, 1, 2, 20, 64, 65}) {
        opts.top_k = k;
        expect(packed.supports(opts) == (k >= 2 && k <= 64), "packed top-k replay limits");
    }
    opts.top_k = 20;
    opts.repetition_penalty = 1.2f;
    expect(tag.supports(opts) && !packed.supports(opts), "packed rows skip penalty replay");
    expect(!tag.matches(source, 2, 4096) && !tag.matches(source, 3, 4095),
           "a moved slot or shorter prefix cannot use the cached row");
    source.active = true;
    expect(!tag.matches(source, 3, 4096), "active state may be changing");
    source.active = false;
    ++source.id;
    expect(!tag.matches(source, 3, 4096), "reassigned slot is not the same session");
    --source.id;
    source.state_valid = false;
    expect(!tag.matches(source, 3, 4096), "invalidated state cannot supply a hidden row");
    constexpr size_t page = SessionGeometry::kPageTokens;
    SessionCapacitySnapshot cap{};
    cap.reclaimable_idle_pages = 4;
    cap.reclaimable_idle_state_slots = 2;
    const auto partial = prompt_write_reservation({4, 1}, 4 * page - 2, 4 * page - 1);
    const auto aligned = prompt_write_reservation({3, 1}, 3 * page, 4 * page);
    expect(!can_attach_prompt_tail(cap, partial),
           "partial fourth source page must be copied before writing");
    expect(can_attach_prompt_tail(cap, aligned),
           "aligned three-page prefix leaves one new writable page");
    ++cap.free_pages;
    expect(can_attach_prompt_tail(cap, partial),
           "free space for one private tail allows reuse");
    --cap.reclaimable_idle_state_slots;
    expect(!can_attach_prompt_tail(cap, aligned),
           "an attached source also needs a new writable state");
    const auto shared = prompt_write_reservation({0, 0}, 3 * page, 4 * page);
    expect(shared.pages == 1 && shared.state_slots == 1 && can_attach_prompt_tail(cap, shared),
           "active shared pages are not charged against the idle budget again");
    expect(!can_attach_prompt_tail(cap, prompt_write_reservation({0, 0, false}, 0, 1)),
           "stale prefix cannot be attached");
    // Full-prompt ExactResidentTail reuse guards.
    expect(can_reuse_exact_tail_pending_token(
               /*req_greedy=*/true, /*req_penalties_active=*/false,
               std::optional<int32_t>{42}, /*is_stop_for_req=*/false),
           "greedy non-penalized in-vocab non-stop pending token is reusable");
    expect(!can_reuse_exact_tail_pending_token(
               /*req_greedy=*/false, /*req_penalties_active=*/false,
               std::optional<int32_t>{42}, /*is_stop_for_req=*/false),
           "non-greedy request must not reuse cached pending token");
    expect(!can_reuse_exact_tail_pending_token(
               /*req_greedy=*/true, /*req_penalties_active=*/true,
               std::optional<int32_t>{42}, /*is_stop_for_req=*/false),
           "penalized request must not reuse cached pending token");
    expect(!can_reuse_exact_tail_pending_token(
               /*req_greedy=*/true, /*req_penalties_active=*/false,
               std::nullopt, /*is_stop_for_req=*/false),
           "missing pending token is not reusable");
    expect(!can_reuse_exact_tail_pending_token(
               /*req_greedy=*/true, /*req_penalties_active=*/false,
               std::optional<int32_t>{-1}, /*is_stop_for_req=*/false),
           "negative pending token is not reusable");
    expect(!can_reuse_exact_tail_pending_token(
               /*req_greedy=*/true, /*req_penalties_active=*/false,
               std::optional<int32_t>{static_cast<int32_t>(kVocab)}, /*is_stop_for_req=*/false),
           "out-of-vocab pending token is not reusable");
    expect(!can_reuse_exact_tail_pending_token(
               /*req_greedy=*/true, /*req_penalties_active=*/false,
               std::optional<int32_t>{248046}, /*is_stop_for_req=*/true),
           "stop token from prior request must not be reused");

    // Finalize cache-clearing policy.
    expect(!should_clear_cached_pending_token(
               /*req_greedy=*/true, /*req_penalties_active=*/false,
               /*pending_is_stop_token=*/false),
           "greedy non-penalized non-stop pending token stays cached");
    expect(should_clear_cached_pending_token(
               /*req_greedy=*/false, /*req_penalties_active=*/false,
               /*pending_is_stop_token=*/false),
           "non-greedy pending token must be cleared on finalize");
    expect(should_clear_cached_pending_token(
               /*req_greedy=*/true, /*req_penalties_active=*/true,
               /*pending_is_stop_token=*/false),
           "penalized pending token must be cleared on finalize");
    expect(should_clear_cached_pending_token(
               /*req_greedy=*/true, /*req_penalties_active=*/false,
               /*pending_is_stop_token=*/true),
           "stop pending token must be cleared on finalize");
}

void test_stochastic_mtp_and_graph_routing() {
    // 1. MTP prefill enablement: enabled for both greedy and stochastic when !penalties_active,
    //    disabled when penalties_active or mtp_depth == 0.
    expect(should_use_mtp_prefill(/*mtp_depth=*/3, /*engine_mtp_enabled=*/true, /*penalties=*/false),
           "penalty-free request with MTP=3 enables MTP prefill");
    expect(!should_use_mtp_prefill(/*mtp_depth=*/3, /*engine_mtp_enabled=*/true, /*penalties=*/true),
           "penalized request disables MTP prefill");
    expect(!should_use_mtp_prefill(/*mtp_depth=*/0, /*engine_mtp_enabled=*/true, /*penalties=*/false),
           "mtp_depth=0 disables MTP prefill");
    expect(!should_use_mtp_prefill(/*mtp_depth=*/3, /*engine_mtp_enabled=*/false, /*penalties=*/false),
           "engine mtp disabled disables MTP prefill");

    // 2. Decode route classification: greedy -> GreedyGraph, stochastic penalty-free -> StochasticGraph,
    //    penalized or graphs-disabled -> Eager.
    expect(classify_decode_route(/*graphs=*/true, /*greedy=*/true, /*penalties=*/false) ==
               DecodeRoute::GreedyGraph,
           "greedy penalty-free routes to GreedyGraph");
    expect(classify_decode_route(/*graphs=*/true, /*greedy=*/false, /*penalties=*/false) ==
               DecodeRoute::StochasticGraph,
           "stochastic penalty-free routes to StochasticGraph");
    expect(classify_decode_route(/*graphs=*/true, /*greedy=*/false, /*penalties=*/true) ==
               DecodeRoute::Eager,
           "stochastic penalized routes to Eager");
    expect(classify_decode_route(/*graphs=*/true, /*greedy=*/true, /*penalties=*/true) ==
               DecodeRoute::Eager,
           "greedy penalized routes to Eager");
    expect(classify_decode_route(/*graphs=*/false, /*greedy=*/false, /*penalties=*/false) ==
               DecodeRoute::Eager,
           "graphs disabled routes stochastic to Eager");
    expect(classify_decode_route(/*graphs=*/true, /*greedy=*/true, /*penalties=*/false,
                                 /*unify_mixed_temp=*/true) == DecodeRoute::StochasticGraph,
           "greedy penalty-free unifies into StochasticGraph when mixed with temp>0");
    expect(classify_decode_route(/*graphs=*/true, /*greedy=*/true, /*penalties=*/true,
                                 /*unify_mixed_temp=*/true) == DecodeRoute::Eager,
           "penalized greedy stays Eager even when unify_mixed_temp is true");
    expect(classify_decode_route(/*graphs=*/false, /*greedy=*/true, /*penalties=*/false,
                                 /*unify_mixed_temp=*/true) == DecodeRoute::Eager,
           "graphs disabled stays Eager even when unify_mixed_temp is true");

    // 3. Partitioned MTP verify lane selection cleanly separates greedy vs stochastic batches
    //    while routing penalized / no-draft / remaining<=1 lanes to fallback.
    const std::array<MtpBatchLaneCandidate, 8> mixed = {{
        {1, /*greedy=*/true,  true, 3, 16, true, /*penalties=*/false}, // greedy MTP
        {2, /*greedy=*/false, true, 3, 16, true, /*penalties=*/false}, // stochastic MTP
        {3, /*greedy=*/false, true, 3, 16, true, /*penalties=*/true},  // penalized -> fallback
        {4, /*greedy=*/true,  true, 3, 16, true, /*penalties=*/false}, // greedy MTP
        {5, /*greedy=*/false, true, 3, 16, true, /*penalties=*/false}, // stochastic MTP
        {6, /*greedy=*/false, true, 3,  1, true, /*penalties=*/false}, // rem<=1 -> fallback (StochasticGraph!)
        {7, /*greedy=*/false, false, 0, 16, true, /*penalties=*/false}, // no drafts -> fallback
        {8, /*greedy=*/false, true, 3, 16, true, /*penalties=*/false}, // stochastic MTP
    }};
    const auto ps = select_mtp_verify_lanes(mixed, /*mtp_depth=*/3, /*max_mtp_batch=*/16);
    expect(ps.greedy_draft_len == 3 && ps.greedy_verify_indices.size() == 2 &&
               ps.greedy_verify_indices[0] == 0 && ps.greedy_verify_indices[1] == 3,
           "greedy penalty-free lanes separated cleanly into greedy MTP batch");
    expect(ps.stochastic_draft_len == 3 && ps.stochastic_verify_indices.size() == 3 &&
               ps.stochastic_verify_indices[0] == 1 && ps.stochastic_verify_indices[1] == 4 &&
               ps.stochastic_verify_indices[2] == 7,
           "stochastic penalty-free lanes batched cleanly into stochastic MTP batch");
    expect(ps.fallback_indices.size() == 3 && ps.fallback_indices[0] == 2 &&
               ps.fallback_indices[1] == 5 && ps.fallback_indices[2] == 6,
           "penalized, rem<=1, and no-draft lanes routed cleanly to fallback");

    // 4. Pure stochastic B=20 with max_mtp_batch=16 caps stochastic MTP at 16 and falls back 4
    //    (which then enter StochasticGraph decode!).
    std::vector<MtpBatchLaneCandidate> s20;
    for (uint64_t i = 0; i < 20; ++i) {
        s20.push_back({i + 1, /*greedy=*/false, true, 3, 32, true, /*penalties=*/false});
    }
    const auto ps20 = select_mtp_verify_lanes(s20, 3, 16);
    expect(ps20.greedy_verify_indices.empty() && ps20.greedy_draft_len == 0,
           "no greedy lanes in pure stochastic batch");
    expect(ps20.stochastic_draft_len == 3 && ps20.stochastic_verify_indices.size() == 16 &&
               ps20.fallback_indices.size() == 4,
           "pure stochastic B=20 batches 16 into stochastic MTP and routes 4 to fallback");
}

void test_mtp_greedy_redraft_gate() {
    std::array<MtpSyncLaneInput, 8> lanes{};
    std::array<GenerationSummary, 8> summaries{};
    for (size_t i = 0; i < lanes.size(); ++i) {
        lanes[i].orig_lane = i;
        lanes[i].remaining_after_commit = 48;
        summaries[i].mtp_drafted_tokens = 6;
    }
    auto skip = [&](size_t b, int k = 3, bool stochastic = false) {
        return should_skip_mtp_redraft({lanes.data(), b}, k, stochastic,
            [&](size_t i) -> const GenerationSummary& { return summaries[i]; });
    };
    expect(!skip(4) && !skip(8), "give a new group time to establish its acceptance rate");
    for (auto& s : summaries) {
        s.mtp_drafted_tokens = 9;
        s.mtp_accepted_tokens = 2;
    }
    expect(skip(4) && skip(8), "low common acceptance skips the next greedy draft");
    expect(!skip(1) && !skip(2) && !skip(3) && !skip(8, 3, true) &&
               !skip(8, 2) && !skip(8, 4),
           "small batches, stochastic sampling and other depths keep their own policies");
    lanes[3].finished = true;
    expect(!skip(4), "a draining group can immediately resume small-batch verify");
    lanes[3].finished = false;
    lanes[2].remaining_after_commit = 7;
    expect(!skip(4), "unequal remaining lengths retain the draft path");
    lanes[2].remaining_after_commit = 48;
    summaries[2] = GenerationSummary{};
    expect(!skip(4) && !skip(8), "a new request never inherits another wave's bypass");
    for (auto& s : summaries) {
        s.mtp_drafted_tokens = 12;
        s.mtp_accepted_tokens = 3;
    }
    expect(!skip(4) && skip(8), "a wider synchronized group needs more shared accepts");
    for (auto& s : summaries) s.mtp_accepted_tokens = 9;
    expect(!skip(4) && !skip(8), "high acceptance keeps batched MTP");
}

void test_mtp_greedy_ar_groups() {
    BackendConfig backend{};
    backend.max_batch_size = 16;
    backend.mtp_depth = 5;
    backend.enable_cuda_graphs = true;
    const EngineConfig cfg = to_engine_config(backend);
    expect(cfg.mtp_sync_greedy, "backend enables common greedy MTP prefix");
    const MtpBatchLaneCandidate ready{1, true, true, 5, 32, true, false};
    auto select = [&](std::vector<MtpBatchLaneCandidate> lanes,
                      size_t cap = 128, bool custom = false) {
        align_mtp_greedy_candidates(lanes, cfg, cap, true, custom);
        return select_mtp_verify_lanes(lanes, cfg.mtp_depth, cfg.max_batch_size, cap);
    };
    const std::array<size_t, 8> expected_rows{1, 2, 3, 4, 6, 6, 8, 8};
    for (size_t b = 1; b <= expected_rows.size(); ++b) {
        std::vector<MtpBatchLaneCandidate> lanes;
        lanes.reserve(expected_rows.size());
        for (size_t i = 0; i < b; ++i) lanes.push_back(ready);
        const size_t rows = select_decode_graph_bucket(b, cfg.cuda_graph_buckets);
        const auto full = select(lanes);
        expect(rows == expected_rows[b - 1u] && full.greedy_verify_indices.size() == b &&
                   full.greedy_draft_len == static_cast<int>(std::min<size_t>(5, 32 / rows - 1)),
               "greedy MTP verifies the full AR group within the 32-row limit");
        lanes.front().remaining_tokens = 2;
        const auto tail = select(lanes);
        expect(tail.greedy_verify_indices.size() == b && tail.greedy_draft_len == 1,
               "a short tail caps K across the whole greedy batch");
        lanes.front().remaining_tokens = 1;
        expect(select(lanes).fallback_indices.size() == b,
               "last token takes the entire group through AR even with drafts ready");
    }
    std::vector<MtpBatchLaneCandidate> lanes(5, ready);
    expect(select(lanes, 11).fallback_indices.size() == 5 &&
               select(lanes, 12).greedy_draft_len == 1,
           "B=5 requires six physical rows even in eager verify");
    expect(select(lanes, 128, true).fallback_indices.size() == 5,
           "custom stops retain the original AR group");
    lanes.back().has_mtp_drafts = false;
    expect(select(lanes).fallback_indices.size() == 5, "cold lane prevents greedy splitting");
    lanes.back() = ready;
    lanes.back().use_greedy = false;
    expect(select(lanes).fallback_indices.size() == 5, "mixed temperature uses unified AR");
    for (auto& lane : lanes) lane.use_greedy = false;
    expect(select(lanes).stochastic_verify_indices.size() == 5,
           "stochastic MTP still verifies independently");

    // 默认停止词命中已准备好的草稿：逐一比较各路 CPU 普通逐词生成前缀，
    // 并仅按原始补齐步长同步尚未结束的请求。
    constexpr std::array<int32_t, 3> normal{11, 12, 13};
    constexpr std::array<int32_t, 3> stopped{11, kImEndTokenId, 13};
    constexpr std::array<PageId, 1> pages{1};
    const auto ref = mtp_verify_drafts_cpu(stopped, stopped, 14);
    const auto limit = verified_output_limit(GenerationRequest{}, 0, ref.committed_tokens);
    expect(limit.hit_stop && limit.count == 2, "stop inside matching drafts ends the prefix");
    const size_t accepted = limit.count - 1u;
    std::vector<MtpSyncLaneInput> sync;
    for (size_t b = 0; b < 5; ++b) {
        const auto& d = b == 1 ? stopped : normal;
        const auto result = mtp_build_verify_result(d, accepted, d[accepted], 8);
        expect(result.new_committed_pos == 10 && result.committed_tokens.size() == 2 &&
                   std::equal(result.committed_tokens.begin(), result.committed_tokens.end(), d.begin()),
               "common prefix includes the exact AR token at the stopping position");
        sync.push_back({b, static_cast<int32_t>(accepted), d[accepted], b == 1,
                        result.new_committed_pos, 8, static_cast<StateSlotId>(b), pages, d});
    }
    MtpSyncPack packed;
    pack_mtp_sync_from_verify(sync, 6, 3, 1, packed);
    expect(packed.orig_lanes == std::vector<size_t>({0, 2, 3, 4}) &&
               packed.src_row_indices == std::vector<int32_t>({0, 6, 2, 8, 3, 9, 4, 10}),
           "stopped and padded lanes never enter the next draft");
}

void test_mtp5_config_budget_and_pack() {
    for (size_t depth : {size_t{4}, size_t{5}}) {
        BackendConfig bc{};
        bc.dry_run = true;
        bc.max_batch_size = 32;
        bc.max_batched_tokens = 8192;
        bc.max_kv_pages = 512;
        bc.max_resident_states = 32;
        bc.mtp_depth = depth;
        bc.enable_cuda_graphs = true;

        const EngineConfig ec = to_engine_config(bc);
        expect(ec.mtp_depth == depth, "to_engine_config preserves mtp_depth=4/5");
        const EngineMemoryPlan plan = plan_engine_memory(ec);
        const BudgetSnapshot snap = backend_budget_from_engine(bc);
        expect(snap.total_vram_bytes() == plan.total_vram_bytes,
               "mtp_depth=4/5 total_vram_bytes matches plan_engine_memory");
        expect(plan.mtp_draft_lm_head_bytes == kMtpDraftLmHeadTotalBytes,
               "mtp_depth=4/5 includes draft INT4 lm_head bytes");
        expect(plan.mtp_snapshot_states_bytes ==
                   mtp_verify_snapshot_slot_count(32, depth) * plan.resident_state_slot_bytes,
               "mtp_depth=4/5 snapshot bytes match dynamic slot formula");
        expect(plan.fits_vram, "mtp_depth=4/5 config fits 96 GiB");
    }

    // Verify select_mtp_verify_lanes + pack_mtp_verify_step_major + pack_mtp_sync_from_verify for K=5.
    const std::array<MtpBatchLaneCandidate, 3> c3 = {{
        {1, true,  true, 5, 20, true, false},
        {2, false, true, 5, 20, true, false},
        {3, true,  true, 4, 20, true, false},
    }};
    const auto sel5 = select_mtp_verify_lanes(c3, /*mtp_depth=*/5, /*max_mtp_batch=*/16);
    expect(sel5.greedy_draft_len == 4 && sel5.greedy_verify_indices.size() == 2,
           "2 lanes at K=4 (10 tok) beat 1 lane at K=5 (6 tok)");
    expect(sel5.stochastic_draft_len == 5 && sel5.stochastic_verify_indices.size() == 1 &&
               sel5.stochastic_verify_indices[0] == 1,
           "stochastic lane selects K=5");

    const std::array<int32_t, 5> d0 = {101, 102, 103, 104, 105};
    const std::array<int32_t, 5> d1 = {201, 202, 203, 204, 205};
    const std::vector<PageId> p0 = {1, 2};
    const std::vector<PageId> p1 = {3};
    const std::array<MtpVerifyLaneDesc, 2> lanes = {{
        {100, d0, 10, 1, p0, {8, 9}},
        {200, d1, 20, 2, p1, {18, 19}},
    }};
    MtpVerifyPack pack;
    pack_mtp_verify_step_major(lanes, /*draft_len=*/5, 16, pack);
    expect(pack.batch_size == 2 && pack.draft_len == 5 && pack.steps == 6 &&
               pack.total_tokens == 12,
           "K=5 verify pack has steps=6, total_tokens=12");
    expect(pack.token_ids[5 * 2 + 0] == 105 && pack.token_ids[5 * 2 + 1] == 205,
           "K=5 step-major token 5 matches draft[4]");

    const auto ple_acc5 = advance_ple_prior_for_accepted({8, 9}, pack.token_ids, 2, 0, /*accepted=*/5);
    expect(ple_acc5[0] == 104 && ple_acc5[1] == 105, "K=5 full accept advances PLE to (d3, d4)");
    const auto ple_acc4 = advance_ple_prior_for_accepted({18, 19}, pack.token_ids, 2, 1, /*accepted=*/4);
    expect(ple_acc4[0] == 203 && ple_acc4[1] == 204, "K=5 accept=4 advances PLE to (d2, d3)");

    const std::array<MtpSyncLaneInput, 2> sync_in = {{
        {0, 5, 900, false, 16, 12, 1, p0, std::span<const int32_t>(d0.data(), 5)},
        {1, 4, 800, false, 25,  3, 2, p1, std::span<const int32_t>(d1.data(), 4)},
    }};
    MtpSyncPack sp;
    pack_mtp_sync_from_verify(sync_in, 2, /*mtp_depth=*/5, 16, sp);
    expect(sp.num_seqs == 2 && sp.total_tokens == 11 && sp.draft_steps == 5,
           "K=5 sync packs 6+5=11 tokens with draft_steps=5");
    expect(sp.lane_next_k[0] == 5 && sp.lane_next_k[1] == 2,
           "K=5 sync clamps lane_next_k by remaining_after_commit - 1");
}

void test_kv_pressure_admission_and_rollback_invariants() {
    // Pure-CPU simulation of Q4EngineBackend::admit_request() + finalize_request()
    // under 613K + 195K + 188K + 82K concurrent KV pressure (513 pages + 1 pad page).
    constexpr uint64_t kCfgHash = 0x1503BEEF;
    constexpr size_t kT613 = 613000;
    constexpr size_t kT195 = 195000;
    constexpr size_t kT188 = 188000;
    constexpr size_t kT82  =  82000;
    auto pages_for = [](size_t n) {
        return (n + SessionGeometry::kPageTokens - 1) / SessionGeometry::kPageTokens;
    };
    const size_t total_pages = 1 + pages_for(kT613) + pages_for(kT195) +
                               pages_for(kT188) + pages_for(kT82);

    SessionPool pool(SessionPoolConfig{
        .max_pages = total_pages,
        .max_state_slots = 8,
        .config_hash = kCfgHash,
        .enable_prefix_cache = true,
        .enable_resident_tail = true,
        .enable_checkpoints = true,
    });
    std::unordered_map<SessionId, q4::PleTable::History> ple_histories;
    SessionId last_session_id = kInvalidSession;

    auto prune_evicted = [&]() {
        std::erase_if(ple_histories, [&](const auto& kv) {
            return !pool.has_session(kv.first);
        });
        if (last_session_id != kInvalidSession && !pool.has_session(last_session_id)) {
            last_session_id = kInvalidSession;
        }
    };

    auto admit_sim = [&](std::span<const int32_t> prompt, size_t max_new,
                         bool force_fail_after_attach, std::string& out_err) -> SessionId {
        const PrefixMatch raw = pool.lookup_prefix(prompt, kCfgHash, last_session_id);
        PrefixMatch match{};
        if (raw.matched_tokens > 0 && raw.matched_tokens < prompt.size() &&
            raw.state_slot != kInvalidStateSlot &&
            (raw.kind == PrefixMatchKind::ExactResidentTail ||
             raw.kind == PrefixMatchKind::CheckpointStateHit)) {
            match = raw;
        }

        const SessionId sid = pool.create_session(kCfgHash);
        if (sid == kInvalidSession) {
            out_err = "create_session failed";
            return kInvalidSession;
        }
        // Mirror Q4EngineBackend::admit_request fix: mark active immediately.
        pool.set_active(sid, true);

        if (match.matched_tokens > 0) {
            if (!pool.attach_prefix(sid, match, prompt, &out_err)) {
                pool.destroy_session(sid);
                return kInvalidSession;
            }
        }
        if (force_fail_after_attach) {
            out_err = "simulated mid-admission failure after attach_prefix";
            ple_histories.erase(sid);
            pool.destroy_session(sid);
            return kInvalidSession;
        }

        const size_t ev_before = pool.stats().lru_session_evictions;
        auto wp = pool.prepare_write(sid, prompt.size() + max_new, &out_err);
        if (!wp.has_value()) {
            if (pool.stats().lru_session_evictions != ev_before) {
                prune_evicted();
            }
            ple_histories.erase(sid);
            pool.destroy_session(sid);
            return kInvalidSession;
        }
        const bool had_evictions = (pool.stats().lru_session_evictions != ev_before);
        q4::PleTable::History prior = q4::PleTable::initial;
        if (match.matched_tokens > 0) {
            auto it = ple_histories.find(match.source_session);
            if (match.kind == PrefixMatchKind::ExactResidentTail && it != ple_histories.end()) {
                prior = it->second;
            }
        }
        if (had_evictions) {
            prune_evicted();
        }
        ple_histories[sid] = prior;
        return sid;
    };

    // Permanent pinned pad session.
    const SessionId pad_sid = pool.create_session(kCfgHash);
    pool.set_active(pad_sid, true);
    pool.set_pinned(pad_sid, true);
    expect(pool.prepare_write(pad_sid, 1).has_value(), "pad session allocated");

    // Idle cached session with resident tail & PLE history entry.
    std::vector<int32_t> idle_prompt(16 * SessionGeometry::kPageTokens, 7);
    std::string err;
    const SessionId idle_sid = admit_sim(idle_prompt, 1, false, err);
    expect(idle_sid != kInvalidSession, "idle session admitted");
    expect(pool.commit_tokens(idle_sid, idle_prompt, 99), "idle session committed");
    pool.set_active(idle_sid, false);
    last_session_id = idle_sid;

    // Admit 613K, 195K, 188K concurrently active.
    std::vector<int32_t> p613(kT613, 1);
    std::vector<int32_t> p195(kT195, 2);
    std::vector<int32_t> p188(kT188, 3);
    std::vector<int32_t> p82(kT82, 4);

    const SessionId r1 = admit_sim(p613, 0, false, err);
    expect(r1 != kInvalidSession && pool.commit_tokens(r1, p613, 10), "R1 613K admitted+committed");
    const SessionId r2 = admit_sim(p195, 0, false, err);
    expect(r2 != kInvalidSession && pool.commit_tokens(r2, p195, 20), "R2 195K admitted+committed");
    const SessionId r3 = admit_sim(p188, 0, false, err);
    expect(r3 != kInvalidSession && pool.commit_tokens(r3, p188, 30), "R3 188K admitted+committed");

    // Simulate failed admission that attaches R3's exact resident tail and then throws:
    // R3's state and page refcounts MUST return cleanly to 1.
    std::vector<int32_t> p188_ext = p188;
    p188_ext.push_back(31);
    const StateSlotId r3_slot = pool.inspect_session(r3)->state_slot;
    const PageId r3_last_page = pool.session_pages(r3).back();
    const SessionId failed_attach = admit_sim(p188_ext, 1, /*force_fail_after_attach=*/true, err);
    expect(failed_attach == kInvalidSession, "simulated mid-admission failure returns invalid");
    expect(pool.state_refcount(r3_slot) == 1 && pool.page_refcount(r3_last_page) == 1,
           "failed admit_request releases attached refcounts back to live sibling R3");

    // Admit R4 (82K): evicts idle_sid cleanly, prunes ple_histories & last_session_id,
    // and keeps active siblings R1, R2, R3 + pad_sid completely intact.
    const SessionId r4 = admit_sim(p82, 0, false, err);
    expect(r4 != kInvalidSession && pool.commit_tokens(r4, p82, 40), "R4 82K admitted+committed");
    expect(!pool.has_session(idle_sid), "idle_sid evicted by R4");
    expect(ple_histories.count(idle_sid) == 0, "evicted idle_sid pruned from ple_histories");
    expect(last_session_id == kInvalidSession, "evicted last_session_id cleared cleanly");
    expect(pool.has_session(r1) && pool.has_session(r2) && pool.has_session(r3) &&
               pool.has_session(r4) && pool.has_session(pad_sid),
           "all 4 active requests + pad_sid remain live");

    // Repeated failed admissions under full KV pressure leak zero pages, states, or ple_histories.
    const SessionStats before_fail = pool.stats();
    const size_t ple_before = ple_histories.size();
    std::vector<int32_t> p_extra(8192, 55);
    for (int i = 0; i < 5; ++i) {
        err.clear();
        const SessionId rf = admit_sim(p_extra, 16, false, err);
        expect(rf == kInvalidSession && !err.empty(), "over-budget admission rejected cleanly");
    }
    const SessionStats after_fail = pool.stats();
    expect(after_fail.free_pages == before_fail.free_pages &&
               after_fail.free_state_slots == before_fail.free_state_slots &&
               ple_histories.size() == ple_before,
           "repeated failed admissions leak zero pages, states, or ple_histories");
    std::string inv_err;
    expect(pool.verify_invariants(inv_err),
           inv_err.empty() ? "pool invariants hold under KV pressure" : inv_err.c_str());
}

void test_should_batch_prefill_item() {
    // Greedy and stochastic penalty-free non-MTP requests both batch prefill cleanly.
    expect(should_batch_prefill_item(/*penalties_active=*/false, /*mtp_for_req=*/false, 64, 8192),
           "penalty-free non-MTP request (greedy or stochastic) is prefill-batch eligible");
    expect(!should_batch_prefill_item(/*penalties_active=*/true, /*mtp_for_req=*/false, 64, 8192),
           "penalized request stays on single-item prefill path");
    expect(!should_batch_prefill_item(/*penalties_active=*/false, /*mtp_for_req=*/true, 64, 8192),
           "MTP-enabled request stays on single-item prefill+draft path");
    expect(!should_batch_prefill_item(/*penalties_active=*/false, /*mtp_for_req=*/false, 0, 8192),
           "zero-token prefill item is ineligible");
    expect(!should_batch_prefill_item(/*penalties_active=*/false, /*mtp_for_req=*/false, 9000, 8192),
           "over-budget prefill item is ineligible");
}

void test_mtp_adaptive_depth_controller() {
    // Starts at configured_k (3) with zero warmup penalty on high-accept prompts.
    MtpAdaptiveDepthController ctrl(3);
    expect(ctrl.configured_k() == 3 && ctrl.current_k() == 3 && ctrl.zero_streak() == 0,
           "adaptive depth controller starts at configured_k=3");

    // High-accept trace (count_1_100 / python_code): stays at K=3 throughout.
    const std::array<int, 6> hi_accepts = {3, 3, 2, 3, 1, 3};
    for (int a : hi_accepts) {
        const int k = ctrl.on_verify(a, ctrl.current_k());
        expect(k == 3, "high-accept sequence stays at K=3 with zero regression");
    }

    // Drop to K=2 when ewma_accept < 0.26 (without hitting zero_streak >= 3).
    ctrl.reset(3);
    // Alternate 0/3 and 1/3 (avg rate=0.167, zero_streak <= 1) until ewma < 0.26 lowers K to 2.
    for (int i = 0; i < 20 && ctrl.current_k() == 3; ++i) {
        ctrl.on_verify(i % 2, 3);
    }
    expect(ctrl.ewma_accept() < 0.26f && ctrl.current_k() == 2,
           "ewma_accept < 0.26 lowers K from 3 to 2");

    // Step down K=3 -> K=2 on zero_streak==3, then K=2 -> K=1 on zero_streak==4.
    ctrl.reset(3);
    expect(ctrl.on_verify(0, 3) == 3 && ctrl.zero_streak() == 1,
           "1st zero accept keeps K=3 while ewma >= 0.26");
    expect(ctrl.on_verify(0, 3) == 3 && ctrl.zero_streak() == 2,
           "2nd zero accept keeps K=3 while ewma >= 0.26");
    expect(ctrl.on_verify(0, 3) == 2 && ctrl.zero_streak() == 3,
           "3rd consecutive zero accept steps K=3 down to K=2");
    expect(ctrl.on_verify(0, 2) == 1 && ctrl.zero_streak() == 4,
           "4th consecutive zero accept drops to K=1");

    // Immediate step-up whenever accepted == K!
    expect(ctrl.on_verify(1, 1) == 2 && ctrl.zero_streak() == 0,
           "full accept at K=1 immediately steps up to K=2");
    expect(ctrl.on_verify(2, 2) == 3,
           "full accept at K=2 immediately steps up to K=3");
    expect(ctrl.on_verify(3, 3) == 3,
           "full accept at K=3 stays capped at configured_k=3");

    // Drop to K=1 when ewma_accept < 0.22 even if zero_streak == 0 (e.g. from low ewma).
    ctrl.reset(3);
    ctrl.on_verify(0, 3);
    ctrl.on_verify(0, 3); // K=1, ewma=0.422
    ctrl.on_verify(0, 1); // ewma=0.316
    ctrl.on_verify(0, 1); // ewma=0.237
    ctrl.on_verify(0, 1); // ewma=0.178 < 0.22
    expect(ctrl.ewma_accept() < 0.22f && ctrl.current_k() == 1,
           "ewma_accept < 0.22 keeps K=1");
    // Step up to K=2 on 1/1, then 1/2 keeps ewma low so drops back to K=1 if <0.22 or stays K=2 if <0.42.
    expect(ctrl.on_verify(1, 1) == 2, "1/1 steps up to K=2 even from low ewma");

    // next_draft_k clamps cleanly to rem_after_pre - 1.
    ctrl.reset(3);
    expect(ctrl.next_draft_k(10) == 3, "next_draft_k returns current_k when plenty remain");
    expect(ctrl.next_draft_k(3) == 2, "next_draft_k clamps to rem_after_pre - 1 == 2");
    expect(ctrl.next_draft_k(2) == 1, "next_draft_k clamps to rem_after_pre - 1 == 1");
    expect(ctrl.next_draft_k(1) == 0, "next_draft_k returns 0 when rem_after_pre == 1");

    // Mode-aware reset_for_mode + allow_downshift toggle.
    ctrl.reset_for_mode(3, /*is_stochastic=*/false);
    expect(ctrl.allow_downshift() && ctrl.current_k() == 3,
           "greedy mode initializes at K=3 with adaptive downshift enabled");
    expect(ctrl.on_verify(0, 3) == 3 && ctrl.on_verify(0, 3) == 2 && ctrl.on_verify(0, 2) == 1,
           "greedy mode steps down 3 -> 2 -> 1 on sustained zero streaks (2/3)");
    // Anti-thrash step-up from K=1 requires 2 consecutive 1/1 accepts in greedy mode.
    expect(ctrl.on_verify(1, 1) == 1 && ctrl.on_verify(1, 1) == 2,
           "greedy mode requires 2 consecutive 1/1 accepts to step up 1 -> 2");
    expect(ctrl.on_verify(2, 2) == 3,
           "greedy mode steps up 2 -> 3 immediately on 2/2");

    // High-accept greedy trace (python_code / count_1_100) stays locked at K=3.
    ctrl.reset_for_mode(3, /*is_stochastic=*/false);
    for (int a : std::array<int, 8>{3, 2, 3, 2, 3, 1, 3, 3}) {
        expect(ctrl.on_verify(a, ctrl.current_k()) == 3,
               "greedy high-accept trace stays locked at K=3");
    }

    MtpAdaptiveDepthConfig fixed_cfg = MtpAdaptiveDepthConfig::for_greedy();
    fixed_cfg.allow_downshift = false;
    ctrl.reset(3, fixed_cfg);
    expect(!ctrl.allow_downshift() && ctrl.current_k() == 3,
           "explicit allow_downshift=false keeps K=3");
    for (int i = 0; i < 6; ++i) {
        expect(ctrl.on_verify(0, 3) == 3, "allow_downshift=false stays at K=3 on zero streaks");
    }
    expect(ctrl.zero_streak() == 6 && ctrl.ewma_accept() < 0.20f,
           "allow_downshift=false still tracks zero_streak and ewma_accept for N-gram gating");

    // Stochastic mode uses proven W21 adaptive thresholds.
    ctrl.reset_for_mode(3, /*is_stochastic=*/true);
    expect(ctrl.allow_downshift() && ctrl.current_k() == 3,
           "stochastic mode enables adaptive downshift");
    expect(ctrl.on_verify(0, 3) == 3 && ctrl.on_verify(0, 3) == 3 && ctrl.on_verify(0, 3) == 2 &&
               ctrl.on_verify(0, 2) == 1,
           "stochastic mode steps down 3 -> 2 -> 1 on zero streaks");

    // Edge cases: configured_k = 0 and configured_k = 1.
    MtpAdaptiveDepthController ctrl0(0);
    expect(ctrl0.current_k() == 0 && ctrl0.next_draft_k(10) == 0, "configured_k=0 stays 0");
    MtpAdaptiveDepthController ctrl1(1);
    expect(ctrl1.on_verify(0, 1) == 1 && ctrl1.on_verify(1, 1) == 1, "configured_k=1 stays 1");
}

void test_prompt_history_ngram_index() {
    PromptHistoryNgramIndex idx;
    std::array<int32_t, 5> out{};

    // Short / empty history produces no proposal.
    expect(idx.propose(out, 3, 5) == 0, "empty history proposes 0");
    const std::vector<int32_t> short_h = {1, 2, 3, 4, 5};
    idx.reset(short_h);
    expect(idx.propose(out, 3, 5) == 0, "short non-repeating history proposes 0");

    // 4-gram exact match prefers MOST RECENT prior occurrence strictly before tail.
    // Occurrence 1 at [0..3] -> continues [101, 102, 103, 104, 105]
    // Occurrence 2 at [10..13] -> continues [201, 202, 203, 204, 205]
    // Current tail at [20..23] == {10, 20, 30, 40}
    const std::vector<int32_t> hist4 = {
        10, 20, 30, 40, 101, 102, 103, 104, 105, 999,
        10, 20, 30, 40, 201, 202, 203, 204, 205, 888,
        10, 20, 30, 40
    };
    idx.reset(hist4);
    int L = idx.propose(out, 3, 5);
    expect(L == 5 && out[0] == 201 && out[1] == 202 && out[2] == 203 &&
               out[3] == 204 && out[4] == 205,
           "4-gram lookup selects most recent occurrence and proposes K=5 continuation");

    // 4-gram takes priority over 3-gram when both exist in history.
    // Earlier 4-gram {1,2,3,4} -> [50,51,52,53]; later 3-gram {2,3,4} (preceded by 9) -> [60,61,62,63].
    const std::vector<int32_t> hist_prio = {
        1, 2, 3, 4, 50, 51, 52, 53, 77,
        9, 2, 3, 4, 60, 61, 62, 63, 88,
        1, 2, 3, 4
    };
    idx.reset(hist_prio);
    L = idx.propose(out, 3, 5);
    expect(L == 5 && out[0] == 50 && out[1] == 51 && out[2] == 52 && out[3] == 53,
           "4-gram match takes priority over more recent 3-gram match");

    // 3-gram fallback when no 4-gram matches.
    const std::vector<int32_t> hist3 = {
        7, 2, 3, 4, 70, 71, 72, 73, 74,
        9, 2, 3, 4
    };
    idx.reset(hist3);
    L = idx.propose(out, 3, 5);
    expect(L == 5 && out[0] == 70 && out[1] == 71 && out[2] == 72 &&
               out[3] == 73 && out[4] == 74,
           "3-gram fallback triggers when 4-gram misses");

    // Continuation length clamping: only 3 tokens available after match -> L == 3.
    const std::vector<int32_t> hist_short_cont = {
        10, 20, 30, 40, 55, 66, 77
    };
    idx.reset(hist_short_cont);
    idx.append(10);
    idx.append(20);
    idx.append(30);
    idx.append(40);
    // Available continuation from ep=4 to N=11 is 7 tokens; test max_len=4 cap.
    L = idx.propose(out, 3, 4);
    expect(L == 4 && out[0] == 55 && out[1] == 66 && out[2] == 77 && out[3] == 10,
           "propose clamps length to max_len=4");

    // Recent overlap fallback via prev_end_pos:
    // {1,2,3,4} at ep=4 (has long continuation [301,302,303,304]), then again at ep=10 (only 1 token before tail).
    // Tail ends at N=11: ep=10 has avail=1 (<3), must fall back cleanly to prev_end_pos=4!
    const std::vector<int32_t> hist_prev = {
        1, 2, 3, 4, 301, 302, 303, 304,
        1, 2, 3, 4, 1, 2, 3, 4
    };
    idx.reset(hist_prev);
    L = idx.propose(out, 3, 5);
    expect(L >= 3 && out[0] == 1 && out[1] == 2 && out[2] == 3,
           "overlapping periodic repetition proposes valid continuation without self-match");

    // Cooldown guard: accepted==0 triggers 2-cycle cooldown; 2 ticks restore; accepted>0 clears.
    idx.on_verify_result(0);
    expect(!idx.can_propose() && idx.cooldown() == 2 && idx.propose(out, 3, 5) == 0,
           "accepted==0 engages 2-cycle N-gram cooldown");
    idx.tick_cooldown();
    expect(!idx.can_propose() && idx.cooldown() == 1 && idx.propose(out, 3, 5) == 0,
           "after 1 tick cooldown is 1 and N-gram remains suppressed");
    idx.tick_cooldown();
    expect(idx.can_propose() && idx.cooldown() == 0 && idx.propose(out, 3, 5) >= 3,
           "after 2 ticks cooldown expires and N-gram proposes again");
    idx.on_verify_result(3);
    expect(idx.can_propose() && idx.cooldown() == 0, "positive accept keeps cooldown at 0");

    // Latency sanity: 2000 append + propose ops should be well under 1 us/op on CPU.
    std::vector<int32_t> base(512);
    for (size_t i = 0; i < base.size(); ++i) base[i] = static_cast<int32_t>(i % 128);
    idx.reset(base);
    const auto t0 = std::chrono::steady_clock::now();
    int hits = 0;
    for (int i = 0; i < 2000; ++i) {
        idx.append(static_cast<int32_t>(i % 128));
        if (idx.propose(out, 3, 5) >= 3) ++hits;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_op =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / 2000.0;
    expect(hits > 1900, "repeating stream produces high N-gram hit rate");
    expect(us_per_op < 5.0, "N-gram append+propose stays fast O(1) (< 5 us/op)");

    // Past kMaxHistoryTokens (65,536): never propose from a frozen history tail.
    std::vector<int32_t> capped(PromptHistoryNgramIndex::kMaxHistoryTokens);
    for (size_t i = 0; i < capped.size(); ++i) capped[i] = static_cast<int32_t>(i % 16);
    idx.reset(capped);
    expect(idx.size() == PromptHistoryNgramIndex::kMaxHistoryTokens,
           "history fills up to kMaxHistoryTokens");
    expect(idx.propose(out, 3, 5) == 0,
           "frozen history tail at kMaxHistoryTokens never proposes stale drafts");
}

void test_b1_k4_k5_buffer_safety_under_mtp3() {
    // 验证 B=1 快照槽位分配公式：即使配置 mtp_depth=3 且 max_batch_size=1，
    // K=5 (槽位 t=0..4) 也绝不会与 B=1 占位空槽发生冲突。
    for (size_t max_b : {size_t{1}, size_t{2}, size_t{4}, size_t{16}, size_t{32}}) {
        for (size_t depth : {size_t{1}, size_t{2}, size_t{3}, size_t{4}, size_t{5}}) {
            const size_t base = mtp_verify_snapshot_slot_count(max_b, depth);
            const size_t alloc_snaps = std::max<size_t>(base, kMtpMaxDraftSteps + 1u);
            const size_t dummy_offset = alloc_snaps - 1u;
            // Lane 0 snapshots for K=5 use offsets t = 0, 1, 2, 3, 4.
            expect(dummy_offset >= kMtpMaxDraftSteps,
                   "B=1 dummy slot never collides with K=5 snapshot slots t=0..4");
            // When max_b >= 2 && depth >= 3, base >= 7 >= 6 => ZERO extra snapshot slots!
            if (max_b >= 2u && depth >= 3u) {
                expect(alloc_snaps == base,
                       "max_b >= 2 && mtp_depth >= 3 allocates zero extra snapshot slots");
            }
        }
    }

    // Verify select_mtp_verify_lanes with B=1 N-gram (eff_select_depth=5) selects K=5,
    // while B>=2 (eff_select_depth=3) caps K<=3 even if one lane previously had 5 N-gram drafts.
    const std::array<MtpBatchLaneCandidate, 1> b1_ng = {{
        {1, true, true, 5, 20, true, false},
    }};
    const auto sel_b1 = select_mtp_verify_lanes(b1_ng, /*mtp_depth=*/5, /*max_mtp_batch=*/16);
    expect(sel_b1.greedy_verify_indices.size() == 1 && sel_b1.greedy_draft_len == 5,
           "B=1 N-gram lane selects full K=5 under eff_select_depth=5");

    const std::array<MtpBatchLaneCandidate, 2> b2_mixed = {{
        {1, true, true, 5, 20, true, false},
        {2, true, true, 3, 20, true, false},
    }};
    const auto sel_b2 = select_mtp_verify_lanes(b2_mixed, /*mtp_depth=*/3, /*max_mtp_batch=*/16);
    expect(sel_b2.greedy_verify_indices.size() == 2 && sel_b2.greedy_draft_len == 3,
           "B=2 verify caps K<=3 cleanly even when lane 0 has 5 N-gram drafts");
}

void test_committed_only_prompt_snapshot() {
    constexpr size_t page = 32;
    constexpr size_t end = 4 * page;
    constexpr auto mode = ForkPages::CommittedOnly;
    expect(prompt_tail_snapshot_required_free_pages(31, end, 2, page, mode) == 4,
           "partial tail, two missing pages and one spare page");
    expect(prompt_tail_snapshot_required_free_pages(32, end, 2, page, mode) == 3,
           "aligned prompt still accounts for two missing pages and headroom");
    for (size_t len : {31u, 32u, 33u}) {
        const size_t committed = (len + page - 1) / page;
        const size_t partial = len % page != 0;
        const size_t trailing = end / page - committed;
        const auto need = prompt_tail_snapshot_required_free_pages(len, end, 5, page, mode);
        const auto old_need = prompt_tail_snapshot_required_free_pages(len, end, 5, page);
        SessionCapacitySnapshot cap{};
        cap.free_pages = 2;
        cap.free_state_slots = 2;
        expect(need == 2 && can_snapshot_prompt_tail(cap, need) &&
                   !can_snapshot_prompt_tail(cap, old_need),
               "only committed-page fork fits with two spare pages and two spare states");
        --cap.free_state_slots;
        expect(!can_snapshot_prompt_tail(cap, need), "preserve spare state requirement");
        cap.reclaimable_idle_state_slots = 1;
        --cap.free_pages;
        expect(!can_snapshot_prompt_tail(cap, need), "preserve spare page requirement");
        ++cap.reclaimable_idle_pages;
        expect(can_snapshot_prompt_tail(cap, need), "idle slots and pages remain reclaimable");

        for (bool compact : {false, true}) {
            SessionPoolConfig cfg{};
            cfg.page_tokens = page;
            cfg.max_pages = 5 + (compact ? need : old_need);
            cfg.max_state_slots = 3;
            SessionPool pool(cfg);
            const auto live = pool.create_session();
            const std::vector<int32_t> prompt(len, 13);
            expect(pool.set_active(live, true) &&
                       pool.prepare_write(live, end + 1).has_value() &&
                       pool.commit_tokens(live, prompt, 71), "reserve one extra lookahead page");
            const auto before = pool.session_pages(live);
            const auto slot = pool.inspect_session(live)->state_slot;
            const auto snap = compact ? pool.fork_session(live, kInvalidSession, nullptr, mode)
                                      : pool.fork_session(live);
            expect(snap != kInvalidSession && pool.state_refcount(slot) == 2 &&
                       !pool.inspect_session(snap)->pending_token, "shared state and clean pending token");
            const auto snapshot = pool.session_pages(snap);
            expect(snapshot.size() == (compact ? committed : before.size()) &&
                       std::equal(snapshot.begin(), snapshot.end(), before.begin()),
                   "snapshot page list is the exact requested prefix");
            for (size_t i = 0; i < before.size(); ++i) {
                expect(pool.page_refcount(before[i]) == (i < snapshot.size() ? 2 : 1),
                       "only inherited pages acquire an extra reference");
            }
            const auto write = pool.prepare_write(live, end);
            expect(write && write->state_copy && write->state_copy->src_slot == slot &&
                       write->state_copy->dst_slot != slot && write->state_copy->committed_pos == len &&
                       write->page_copies.size() == partial &&
                       write->newly_allocated_pages.size() == (compact ? 0u : trailing),
                   "preserve state and partial-page COW, replace only shared reservations");
            expect(pool.stats().used_pages == 5 + partial + (compact ? 0u : trailing) &&
                       pool.stats().used_state_slots == 2 && pool.stats().lru_session_evictions == 0,
                   "measure exact physical page delta with no state cost or eviction");
            for (size_t i = committed; i < before.size(); ++i) {
                const bool unchanged = compact || i >= end / page;
                expect((write->target_pages[i] == before[i]) == unchanged,
                       "live reservation and lookahead page identity");
            }
            const std::vector<int32_t> continuation(end - len, 71);
            expect(pool.commit_tokens(live, continuation) && pool.session_tokens(snap) == prompt,
                   "writes through every reserved decode page leave snapshot intact");
            const auto hit = pool.lookup_prefix(prompt, 0, snap, false, true);
            expect(hit.kind == PrefixMatchKind::ExactResidentTail && hit.source_session == snap &&
                       hit.state_slot == slot && hit.shared_pages.size() == committed,
                   "idle snapshot remains reusable at the original slot");
            std::string error;
            expect(pool.verify_invariants(error), "snapshot invariants after decode");
            expect(pool.destroy_session(live) && pool.destroy_session(snap) &&
                       pool.stats().used_pages == 0 && pool.stats().used_state_slots == 0 &&
                       pool.verify_invariants(error), "all snapshot references released");
        }
    }
}

void test_prompt_tail_snapshot_free_page_guard() {
    constexpr size_t P = SessionGeometry::kPageTokens; // 2112

    // Short prompt + short decode within 1 page: 1 partial tail COW + 1 headroom = 2.
    expect(prompt_tail_snapshot_required_free_pages(128, 128 + 64, 1, P) == 2u,
           "single-page prompt + short decode requires 2 free pages");

    // Exact page boundary (no partial tail COW), 1 uncommitted trailing page pre-allocated:
    // trailing_replacements = 1 -> 1 + 1 headroom = 2.
    expect(prompt_tail_snapshot_required_free_pages(P, P + 100, 2, P) == 2u,
           "page-aligned prompt with 1 trailing page requires 2 free pages");

    // Partial prompt (500 tokens) with max_tokens > 2112 (e.g. target_end = 500 + 5000 = 5500 -> 3 pages):
    // committed_pages = 1, current_pages = 3 -> needs_tail_cow(1) + trailing_replacements(2) + headroom(1) = 4.
    expect(prompt_tail_snapshot_required_free_pages(500, 5500, 3, P) == 4u,
           "max_tokens > 2112 accounts for tail COW + 2 trailing uncommitted pages + headroom");

    // Large max_tokens = 10000 on 100-token prompt (5 pre-allocated pages):
    // needs_tail_cow(1) + trailing_replacements(4) + headroom(1) = 6.
    expect(prompt_tail_snapshot_required_free_pages(100, 10100, 5, P) == 6u,
           "large max_tokens scales required free pages linearly with trailing uncommitted pages");

    // Extra appended pages if current_pages < target_pages are also counted.
    expect(prompt_tail_snapshot_required_free_pages(100, 10100, 2, P) == 6u,
           "unallocated target pages beyond current_pages are included in guard");
}

void test_should_batch_mtp_prefill_item_and_adaptive_no_upshift_on_reject() {
    // Batched MTP prefill eligibility: penalty-free, MTP enabled, last chunk, max_new > 0, in budget.
    expect(should_batch_mtp_prefill_item(false, true, true, 64, 128, 8192),
           "eligible last-chunk MTP prefill item batches cleanly");
    expect(!should_batch_mtp_prefill_item(true, true, true, 64, 128, 8192),
           "penalized MTP prefill item stays single-seq");
    expect(!should_batch_mtp_prefill_item(false, false, true, 64, 128, 8192),
           "non-MTP item does not enter MTP prefill batch helper");
    expect(!should_batch_mtp_prefill_item(false, true, false, 64, 128, 8192),
           "non-last chunked MTP prefill stays on single-seq sync-only path");
    expect(!should_batch_mtp_prefill_item(false, true, true, 0, 128, 8192),
           "max_new_tokens==0 stays single-seq");
    expect(!should_batch_mtp_prefill_item(false, true, true, 64, 0, 8192),
           "zero-token chunk is ineligible");
    expect(!should_batch_mtp_prefill_item(false, true, true, 64, 9000, 8192),
           "over-budget chunk is ineligible");

    // Regression test: greedy adaptive depth controller at K=1 MUST NOT upshift 1 -> 2 on acc==0
    // when drop_to_1_thresh <= ewma < drop_to_2_thresh (e.g. after 1/1 raised ewma to 0.39, then 0/1 -> 0.294).
    MtpAdaptiveDepthController ctrl;
    ctrl.reset_for_mode(3, /*is_stochastic=*/false);
    ctrl.on_verify(0, 3); // ewma=0.4875, K=3
    ctrl.on_verify(0, 3); // ewma=0.3656, K=2
    ctrl.on_verify(0, 2); // ewma=0.2742, K=1
    ctrl.on_verify(0, 1); // ewma=0.2057, K=1
    expect(ctrl.current_k() == 1, "controller dropped to K=1 on zero streak");
    expect(ctrl.on_verify(1, 1) == 1, "first 1/1 keeps K=1 under step_up_streak_from_1=2");
    expect(ctrl.ewma_accept() > 0.35f, "ewma rose above 0.35 after 1/1");
    expect(ctrl.on_verify(0, 1) == 1,
           "rejection (acc==0) at K=1 with ewma in [0.28, 0.42) must NEVER upshift K=1 -> K=2");

    // Batched B>=2 warming: low-accept straggler tracked at K=3 enters B=1 tail already at K=1.
    ctrl.reset_for_mode(3, /*is_stochastic=*/false);
    for (int i = 0; i < 6; ++i) {
        ctrl.on_verify(0, 3);
    }
    expect(ctrl.current_k() == 1 && ctrl.next_draft_k(20) == 1,
           "batched low-accept straggler transitions to B=1 already downshifted to K=1");
}

} // namespace

void test_plan_pending_admissions() {
    AdmissionPlanConfig cfg{};
    cfg.enable_lpm = true;
    cfg.short_prefill_first = true;
    cfg.prefix_coalesce_min_tokens = 4096;
    cfg.kv_admission_watermark = 0.90;
    cfg.max_wait_ticks = 32;

    SessionCapacitySnapshot cap{};
    cap.max_pages = 1024;
    cap.free_pages = 1024;
    cap.active_or_pinned_pages = 0;
    cap.reclaimable_idle_pages = 0;
    cap.max_state_slots = 32;
    cap.free_state_slots = 32;
    cap.reclaimable_idle_state_slots = 0;

    // 1. Simultaneous 3 x 266K identical-prefix burst -> ONLY leader 0 admitted, 1 & 2 coalesced.
    {
        std::vector<AdmissionCandidate> cands(3);
        for (size_t i = 0; i < 3; ++i) {
            cands[i].index = i;
            cands[i].prompt_len = 266069;
            cands[i].matched_tokens = 0;
            cands[i].recompute_tokens = 266069;
            cands[i].prefix_fingerprint = 0xABCDEF0123456789ULL;
            cands[i].needed_pages = 127;
            cands[i].has_large_prefix = true;
        }
        const AdmissionPlanResult r1 = plan_pending_admissions(cands, {}, 32, 0, cap, cfg);
        expect(r1.admit_indices.size() == 1 && r1.admit_indices[0] == 0,
               "3x266K burst admits only leader 0");
        expect(r1.deferred_prefix_coalesce == 2,
               "3x266K burst defers 2 duplicate followers");

        // While leader is still prefilling, followers stay deferred.
        const uint64_t inflight[1] = {0xABCDEF0123456789ULL};
        std::vector<AdmissionCandidate> followers = {cands[1], cands[2]};
        SessionCapacitySnapshot cap_after = cap;
        cap_after.active_or_pinned_pages = 127;
        cap_after.free_pages = 897;
        cap_after.free_state_slots = 31;
        const AdmissionPlanResult r2 =
            plan_pending_admissions(followers, inflight, 31, 1, cap_after, cfg);
        expect(r2.admit_indices.empty() && r2.deferred_prefix_coalesce == 2,
               "followers stay deferred while leader is prefilling");

        // Once leader finishes prefill (removed from active_prefill_fps) & prefix hits, both admit!
        followers[0].matched_tokens = 266069;
        followers[0].recompute_tokens = 0;
        followers[0].needed_pages = 1;
        followers[1].matched_tokens = 266069;
        followers[1].recompute_tokens = 0;
        followers[1].needed_pages = 1;
        const AdmissionPlanResult r3 =
            plan_pending_admissions(followers, {}, 31, 1, cap_after, cfg);
        expect(r3.admit_indices.size() == 2 && r3.deferred_prefix_coalesce == 0,
               "followers admit immediately as cache hits once leader finishes prefill");
    }

    // 2. Simultaneous 16 x 128-token short burst -> all 16 admitted immediately (no coalescing).
    {
        std::vector<AdmissionCandidate> cands(16);
        for (size_t i = 0; i < 16; ++i) {
            cands[i].index = i;
            cands[i].prompt_len = 128;
            cands[i].recompute_tokens = 128;
            cands[i].prefix_fingerprint = 0x1111ULL;
            cands[i].needed_pages = 1;
            cands[i].has_large_prefix = false;
        }
        const AdmissionPlanResult r = plan_pending_admissions(cands, {}, 32, 0, cap, cfg);
        expect(r.admit_indices.size() == 16 && r.deferred_prefix_coalesce == 0,
               "16x128 short burst admits all 16 immediately");
    }

    // 3. LPM ordering: cached 200K > cached 20K > uncached 10K > uncached 100K.
    {
        std::vector<AdmissionCandidate> cands(4);
        cands[0] = {0, 100000, 0, 100000, 1, 48, 0, true};
        cands[1] = {1, 20100, 20000, 100, 2, 1, 0, true};
        cands[2] = {2, 10000, 0, 10000, 3, 5, 0, true};
        cands[3] = {3, 200150, 200000, 150, 4, 1, 0, true};
        const AdmissionPlanResult r = plan_pending_admissions(cands, {}, 4, 0, cap, cfg);
        expect(r.admit_indices.size() == 4 &&
                   r.admit_indices[0] == 3 &&
                   r.admit_indices[1] == 1 &&
                   r.admit_indices[2] == 2 &&
                   r.admit_indices[3] == 0,
               "LPM orders longest cached hit first, then SRPT among misses");
    }

    // 4. KV watermark guard defers giant cold prefill, allows tiny cached follow-up, preserves idle liveness.
    {
        SessionCapacitySnapshot hot_cap = cap;
        hot_cap.active_or_pinned_pages = 850; // 83% used; watermark = 921 pages
        hot_cap.free_pages = 174;
        hot_cap.free_state_slots = 8;

        std::vector<AdmissionCandidate> cands(2);
        cands[0] = {0, 200000, 0, 200000, 10, 96, 0, true}; // 850+96=946 > 921 -> defer
        cands[1] = {1, 20000, 19950, 50, 11, 1, 0, true};   // tiny cached follow-up -> admit!
        const AdmissionPlanResult r = plan_pending_admissions(cands, {}, 8, 2, hot_cap, cfg);
        expect(r.admit_indices.size() == 1 && r.admit_indices[0] == 1 &&
                   r.deferred_kv_watermark == 1,
               "watermark defers giant cold prefill while admitting tiny cached follow-up");

        // When active_count == 0, liveness guarantee always admits one request.
        std::vector<AdmissionCandidate> lone = {cands[0]};
        const AdmissionPlanResult r_idle = plan_pending_admissions(lone, {}, 8, 0, hot_cap, cfg);
        expect(r_idle.admit_indices.size() == 1 && r_idle.admit_indices[0] == 0,
               "idle engine always admits at least one request for liveness");
    }

    // 5. Anti-starvation aging promotes waited request ahead of fresh cache hit.
    {
        std::vector<AdmissionCandidate> cands(2);
        cands[0] = {0, 100000, 0, 100000, 10, 48, 32, true};  // aged!
        cands[1] = {1, 20000, 19900, 100, 11, 1, 0, true};    // fresh hit
        const AdmissionPlanResult r = plan_pending_admissions(cands, {}, 1, 1, cap, cfg);
        expect(r.admit_indices.size() == 1 && r.admit_indices[0] == 0,
               "anti-starvation aging promotes aged request ahead of fresh hit");
    }
}

void test_pack_mixed_batch_inputs() {
    MixedBatchPack pack;

    // 1. Both empty clears stale pack state cleanly.
    pack.token_ids.push_back(42);
    pack.num_seqs = 7;
    pack_mixed_batch_inputs({}, {}, 16, pack);
    expect(pack.num_seqs == 0 && pack.total_tokens == 0 && pack.num_emit_seqs == 0 &&
               pack.token_ids.empty() && pack.emit_token_indices.empty(),
           "empty mixed pack clears all fields");

    // Helper binding MixedBatchPack into EngineForwardInputs and checking validate_mixed_forward_inputs.
    auto check_valid_forward_inputs = [](const MixedBatchPack& p) {
        EngineForwardInputs fin{};
        fin.token_ids = p.token_ids.data();
        fin.positions = p.positions.data();
        fin.positions_i32 = p.positions_i32.data();
        fin.seq_ids = p.seq_ids.data();
        fin.state_indices = p.state_indices.data();
        fin.cu_seqlens_q = p.cu_seqlens_q.data();
        if (p.use_chunked_cp_prefill) {
            fin.chunk_offsets = p.prefill_chunk_offsets.data();
            fin.total_chunks = p.prefill_total_chunks;
        }
        fin.seq_lens = p.seq_lens.data();
        fin.visible_blocks = p.visible_blocks.data();
        fin.block_table = p.block_table.data();
        fin.has_initial_states = p.has_initial_states.data();
        fin.num_seqs = p.num_seqs;
        fin.total_tokens = p.total_tokens;
        fin.max_pages = p.max_pages_used;
        fin.max_visible_blocks =
            std::max(p.max_visible_blocks_decode, p.max_visible_blocks_prefill);
        fin.num_decode_seqs = p.num_decode_seqs;
        fin.num_prefill_seqs = p.num_prefill_seqs;
        fin.max_prefill_seq_len = p.max_prefill_seq_len;
        fin.max_visible_blocks_decode = p.max_visible_blocks_decode;
        fin.max_visible_blocks_prefill = p.max_visible_blocks_prefill;
        fin.prefill_cu_seqlens_q = p.prefill_cu_seqlens_q.data();
        fin.prefill_seq_ids = p.prefill_seq_ids.data();
        fin.emit_token_indices = p.emit_token_indices.data();
        fin.num_emit_seqs = p.num_emit_seqs;
        std::string err;
        expect(validate_mixed_forward_inputs(fin, &err),
               "packed MixedBatchPack satisfies validate_mixed_forward_inputs");
    };

    // 2. Decode-first layout, partial last prefill chunks, mixed has_initial_states,
    //    asymmetric context (128K decode + cold/warm short prefill), and chunked CP prefill.
    std::vector<int32_t> p0(200), p1(80), p2(130);
    for (size_t i = 0; i < p0.size(); ++i) p0[i] = static_cast<int32_t>(1000 + i);
    for (size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<int32_t>(2000 + i);
    for (size_t i = 0; i < p2.size(); ++i) p2[i] = static_cast<int32_t>(3000 + i);
    const std::vector<PageId> dp0 = {11, 12, 13};
    const std::vector<PageId> dp1 = {21};
    const std::vector<PageId> pp0 = {31, 32};
    const std::vector<PageId> pp1 = {41, 42, 43, 44};
    const std::vector<PageId> pp2 = {51};

    const std::array<MixedDecodeSeqDesc, 2> decs = {{
        {9001, 131071, 2, dp0}, // 128K decode context -> vis = 32768
        {9002, 19, 5, dp1},     // short decode -> vis = 5
    }};
    const std::array<MixedPrefillSeqDesc, 3> prefs_partial = {{
        {p0, 0, 128, /*is_last=*/false, 7, pp0, /*has_init=*/false}, // cold non-last
        {p1, 16, 64, /*is_last=*/true, 8, pp1, /*has_init=*/true},   // warm last
        {p2, 0, 10, /*is_last=*/false, 9, pp2, /*has_init=*/false},  // cold non-last
    }};

    pack_mixed_batch_inputs(decs, prefs_partial, 16, pack, 32, 8192);
    check_valid_forward_inputs(pack);

    expect(pack.num_decode_seqs == 2 && pack.num_prefill_seqs == 3 && pack.num_seqs == 5,
           "mixed seq counts exact");
    expect(pack.prefill_tokens == 202 && pack.total_tokens == 204,
           "mixed token counts exact (2 decode + 202 prefill)");
    expect(pack.max_prefill_seq_len == 128, "max_prefill_seq_len == 128");
    expect(pack.prefill_total_chunks == 4,
           "prefill_total_chunks == ceil(128/64)+ceil(64/64)+ceil(10/64) == 4");
    expect(pack.use_chunked_cp_prefill, "use_chunked_cp_prefill true for M_p=202");
    expect(pack.max_pages_used == 4, "max_pages_used == 4 across decode+prefill");
    expect(pack.max_visible_blocks_decode == 32768,
           "max_visible_blocks_decode reflects 128K decode context");
    expect(pack.max_visible_blocks_prefill == 32,
           "max_visible_blocks_prefill stays small (32) despite 128K decode context");

    // Decode-first unified arrays:
    expect(pack.token_ids[0] == 9001 && pack.positions[0] == 131071 &&
               pack.positions_i32[0] == 131071 && pack.seq_ids[0] == 0 &&
               pack.visible_blocks[0] == 32768 && pack.seq_lens[0] == 131072 &&
               pack.state_indices[0] == 2 && pack.has_initial_states[0] == 1u,
           "decode lane 0 packed first with has_initial_states=1");
    expect(pack.token_ids[1] == 9002 && pack.positions[1] == 19 &&
               pack.seq_ids[1] == 1 && pack.seq_lens[1] == 20 &&
               pack.state_indices[1] == 5 && pack.has_initial_states[1] == 1u,
           "decode lane 1 packed second with has_initial_states=1");

    // Prefill slice [2, 204):
    expect(pack.cu_seqlens_q.size() == 6 &&
               pack.cu_seqlens_q[0] == 0 && pack.cu_seqlens_q[1] == 1 &&
               pack.cu_seqlens_q[2] == 2 && pack.cu_seqlens_q[3] == 130 &&
               pack.cu_seqlens_q[4] == 194 && pack.cu_seqlens_q[5] == 204,
           "unified cu_seqlens_q exact");
    expect(pack.prefill_cu_seqlens_q.size() == 4 &&
               pack.prefill_cu_seqlens_q[0] == 0 && pack.prefill_cu_seqlens_q[1] == 128 &&
               pack.prefill_cu_seqlens_q[2] == 192 && pack.prefill_cu_seqlens_q[3] == 202,
           "0-based prefill_cu_seqlens_q exact");
    expect(pack.prefill_chunk_offsets.size() == 4 &&
               pack.prefill_chunk_offsets[0] == 0 && pack.prefill_chunk_offsets[1] == 2 &&
               pack.prefill_chunk_offsets[2] == 3 && pack.prefill_chunk_offsets[3] == 4,
           "0-based prefill_chunk_offsets exact");
    expect(pack.prefill_seq_ids.size() == 202 &&
               pack.prefill_seq_ids[0] == 0 && pack.prefill_seq_ids[127] == 0 &&
               pack.prefill_seq_ids[128] == 1 && pack.prefill_seq_ids[191] == 1 &&
               pack.prefill_seq_ids[192] == 2 && pack.prefill_seq_ids[201] == 2,
           "0-based prefill_seq_ids exact");
    expect(pack.seq_ids[2] == 2 && pack.seq_ids[130] == 3 && pack.seq_ids[194] == 4,
           "unified seq_ids shift prefill seqs by B_d");
    expect(pack.token_ids[2] == 1000 && pack.token_ids[130] == 2016 &&
               pack.positions[130] == 16 && pack.seq_lens[3] == 80,
           "prefill token/pos/seq_len honor start_pos");
    expect(pack.has_initial_states[2] == 0u && pack.has_initial_states[3] == 1u &&
               pack.has_initial_states[4] == 0u,
           "mixed has_initial_states isolates cold vs warm prefill lanes");

    // Partial last-chunk selective emission: decodes [0, 1] + prefill 1 (last token row 193).
    expect(pack.num_emit_seqs == 3 && pack.emit_token_indices.size() == 3 &&
               pack.emit_token_indices[0] == 0 && pack.emit_token_indices[1] == 1 &&
               pack.emit_token_indices[2] == 193,
           "partial emit_token_indices selects decodes + only last-chunk prefill");
    expect(pack.emit_to_decode_idx[0] == 0 && pack.emit_to_prefill_idx[0] == -1 &&
               pack.emit_to_decode_idx[1] == 1 && pack.emit_to_prefill_idx[1] == -1 &&
               pack.emit_to_decode_idx[2] == -1 && pack.emit_to_prefill_idx[2] == 1,
           "emit index maps cleanly back to decode/prefill lane");

    // Block table zero-padding [5, 4]:
    expect(pack.block_table.size() == 20 &&
               pack.block_table[0] == 11 && pack.block_table[2] == 13 && pack.block_table[3] == 0 &&
               pack.block_table[4] == 21 && pack.block_table[5] == 0 &&
               pack.block_table[12] == 41 && pack.block_table[15] == 44,
           "mixed block_table zero-padded to [B, max_pages_used]");

    // 3. 0 last prefill chunks -> emits ONLY decode lanes (num_emit_seqs == B_d), short prefill disables CP.
    const std::array<MixedPrefillSeqDesc, 2> prefs_none_last = {{
        {p2, 0, 16, /*is_last=*/false, 7, pp0, false},
        {p2, 0, 20, /*is_last=*/false, 8, pp2, true},
    }};
    pack_mixed_batch_inputs(decs, prefs_none_last, 16, pack, 32, 8192);
    check_valid_forward_inputs(pack);
    expect(pack.num_emit_seqs == 2 && pack.emit_token_indices[0] == 0 &&
               pack.emit_token_indices[1] == 1 && !pack.use_chunked_cp_prefill,
           "0 last prefill chunks emits only B_d decode seqs and disables CP for M_p=36");

    // 4. All last prefill chunks + reverse asymmetry (short decode + 64K incremental prefill).
    std::vector<int32_t> long_p(65600, 77);
    const std::array<MixedDecodeSeqDesc, 1> short_dec = {{{555, 11, 1, dp1}}};
    const std::array<MixedPrefillSeqDesc, 2> prefs_all_last = {{
        {long_p, 65536, 32, /*is_last=*/true, 3, pp0, true},
        {p1, 0, 32, /*is_last=*/true, 4, pp1, false},
    }};
    pack_mixed_batch_inputs(short_dec, prefs_all_last, 2, pack, 32, 8192);
    check_valid_forward_inputs(pack);
    expect(pack.num_emit_seqs == 3 &&
               pack.emit_token_indices[0] == 0 &&
               pack.emit_token_indices[1] == 32 &&
               pack.emit_token_indices[2] == 64 &&
               pack.emit_to_prefill_idx[1] == 0 &&
               pack.emit_to_prefill_idx[2] == 1,
           "all-last prefill chunks emits B_d + B_p tokens at exact last rows");
    expect(pack.max_visible_blocks_decode == 3 &&
               pack.max_visible_blocks_prefill == static_cast<int32_t>((65567u + 1u) / 4u),
           "reverse asymmetric max_visible_blocks (short decode vs 64K prefill) exact");
    expect(pack.max_pages_used == 2, "max_pages_used clamped to max_pages_cap=2");

    // 5. Bounds & overflow validation guards.
    auto expect_throws_pack = [](auto fn, const char* msg) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect(threw, msg);
    };

    expect_throws_pack([&]() { pack_mixed_batch_inputs(decs, {}, 16, pack); },
                       "decode-only throws invalid_argument");
    expect_throws_pack([&]() { pack_mixed_batch_inputs({}, prefs_all_last, 16, pack); },
                       "prefill-only throws invalid_argument");
    expect_throws_pack([&]() { pack_mixed_batch_inputs(decs, prefs_none_last, 0, pack); },
                       "max_pages_cap=0 throws");
    expect_throws_pack([&]() { pack_mixed_batch_inputs(decs, prefs_none_last, 16, pack, 3, 8192); },
                       "B_d + B_p > max_batch_cap throws");
    expect_throws_pack([&]() { pack_mixed_batch_inputs(decs, prefs_none_last, 16, pack, 32, 10); },
                       "B_d + M_p > max_tokens_cap throws");

    const std::array<MixedDecodeSeqDesc, 1> bad_slot_dec = {{{1, 5, kInvalidStateSlot, dp1}}};
    expect_throws_pack([&]() { pack_mixed_batch_inputs(bad_slot_dec, prefs_none_last, 16, pack); },
                       "invalid decode state_slot throws");

    const std::array<MixedPrefillSeqDesc, 1> bad_zero_pf = {{{p1, 0, 0, true, 3, pp0, false}}};
    expect_throws_pack([&]() { pack_mixed_batch_inputs(short_dec, bad_zero_pf, 16, pack); },
                       "zero-token prefill throws");

    const std::array<MixedPrefillSeqDesc, 1> bad_oob_pf = {{{p1, 50, 40, true, 3, pp0, false}}};
    expect_throws_pack([&]() { pack_mixed_batch_inputs(short_dec, bad_oob_pf, 16, pack); },
                       "out-of-bounds prefill chunk throws");

    const std::array<MixedDecodeSeqDesc, 1> bad_pos_dec = {
        {{1, static_cast<size_t>(std::numeric_limits<int32_t>::max()), 1, dp1}}};
    expect_throws_pack([&]() { pack_mixed_batch_inputs(bad_pos_dec, prefs_none_last, 16, pack); },
                       "decode pos int32 overflow throws");
}

void test_should_use_mixed_batch_policy_and_backend_metrics() {
    // 1. Pure decode (M_p == 0 or B_p == 0) NEVER enters mixed batch (stays on CUDA Graph).
    {
        MixedBatchPolicyInput in{};
        in.num_decode_seqs = 4;
        in.num_prefill_seqs = 0;
        in.prefill_tokens = 0;
        expect(!should_use_mixed_batch(in), "pure decode (B_p=0, M_p=0) -> false");
        in.num_prefill_seqs = 1;
        in.prefill_tokens = 0;
        expect(!should_use_mixed_batch(in), "M_p==0 -> false");
    }

    // 2. Pure prefill (B_d == 0) or feature flag disabled -> false.
    {
        MixedBatchPolicyInput in{};
        in.num_decode_seqs = 0;
        in.num_prefill_seqs = 2;
        in.prefill_tokens = 1024;
        expect(!should_use_mixed_batch(in), "pure prefill (B_d=0) -> false");

        in.num_decode_seqs = 4;
        in.enable_mixed_batch = false;
        expect(!should_use_mixed_batch(in), "enable_mixed_batch=false -> false");
    }

    // 3. Standard MTP=0 mixed batch -> true across all valid (B_d, M_p), respecting caps.
    {
        MixedBatchPolicyInput in{};
        in.enable_mixed_batch = true;
        in.num_decode_seqs = 1;
        in.num_prefill_seqs = 1;
        in.prefill_tokens = 1;
        in.max_batch_size = 32;
        in.max_batched_tokens = 8192;
        expect(should_use_mixed_batch(in), "minimal mixed (B_d=1, M_p=1) -> true");

        in.num_decode_seqs = 16;
        in.num_prefill_seqs = 16;
        in.prefill_tokens = 8176; // 16 + 8176 == 8192, 16 + 16 == 32
        expect(should_use_mixed_batch(in), "exact max_batch & max_tokens boundary -> true");

        in.prefill_tokens = 8177;
        expect(!should_use_mixed_batch(in), "B_d + M_p > max_batched_tokens -> false");

        in.prefill_tokens = 1024;
        in.num_prefill_seqs = 17; // 16 + 17 = 33 > 32
        expect(!should_use_mixed_batch(in), "B_d + B_p > max_batch_size -> false");
    }

    // 4. MTP Threshold #3: Rule B vs Rule A.
    {
        MixedBatchPolicyInput rule_b{};
        rule_b.enable_mixed_batch = true;
        rule_b.num_decode_seqs = 1;
        rule_b.num_prefill_seqs = 1;
        rule_b.prefill_tokens = 1024;
        rule_b.mtp_depth = 3;
        rule_b.decode_steps_per_prefill_chunk = 0;
        rule_b.decode_has_ready_drafts = true;
        rule_b.max_decode_mtp_ewma = 0.65f;
        expect(!should_use_mixed_batch(rule_b),
               "MTP Rule B (B_d=1, ready, ewma>=0.50, cooldown=0, M_p>=512) -> false");

        rule_b.num_decode_seqs = 2;
        expect(!should_use_mixed_batch(rule_b),
               "MTP Rule B (B_d=2, ready, ewma>=0.50, cooldown=0, M_p>=512) -> false");

        // Rule A overrides:
        MixedBatchPolicyInput a_cooldown = rule_b;
        a_cooldown.decode_steps_per_prefill_chunk = 2;
        expect(should_use_mixed_batch(a_cooldown),
               "MTP Rule A (decode_steps_per_prefill_chunk >= 1) -> true");

        MixedBatchPolicyInput a_bd4 = rule_b;
        a_bd4.num_decode_seqs = 4;
        expect(should_use_mixed_batch(a_bd4), "MTP Rule A (B_d >= 4) -> true");

        MixedBatchPolicyInput a_no_drafts = rule_b;
        a_no_drafts.decode_has_ready_drafts = false;
        expect(should_use_mixed_batch(a_no_drafts), "MTP Rule A (no ready drafts) -> true");

        MixedBatchPolicyInput a_low_ewma = rule_b;
        a_low_ewma.max_decode_mtp_ewma = 0.34f;
        expect(should_use_mixed_batch(a_low_ewma), "MTP Rule A (ewma < 0.50) -> true");

        MixedBatchPolicyInput a_short_pf = rule_b;
        a_short_pf.prefill_tokens = 256;
        expect(should_use_mixed_batch(a_short_pf), "MTP Rule A (M_p < 512) -> true");
    }

    // 5. Verify BackendConfig defaults & DryRunBackend::metrics().session_capacity population.
    {
        BackendConfig cfg{};
        expect(cfg.enable_mixed_batch == true &&
                   cfg.enable_tree_mtp == true &&
                   cfg.enable_mixed_mtp == true &&
                   cfg.enable_tool_spec == true &&
                   cfg.adaptive_mtp_max_depth == 5u &&
                   cfg.max_prefill_chunk == 8192u &&
                   cfg.decode_recent_grace_steps == 0u &&
                   cfg.prewarm_small_graphs == false,
               "BackendConfig mixed batch and small-batch defaults match contract");

        cfg.dry_run = true;
        cfg.decode_recent_grace_steps = 2;
        DryRunBackend backend(cfg);
        GenerationRequest req{};
        req.prompt_ids = {10, 20, 30, 40, 50};
        req.max_tokens = 4;
        req.commit_to_cache = true;
        (void)backend.generate(req);
        const BackendMetrics bm = backend.metrics();
        expect(bm.session_capacity.max_pages > 0 &&
                   bm.session_capacity.reclaimable_idle_pages >= 1u,
               "DryRunBackend::metrics() populates session_capacity with reclaimable_idle_pages");
        expect(bm.mixed_batch_steps_total == 0 &&
                   bm.mixed_batch_decode_tokens_total == 0 &&
                   bm.mixed_batch_prefill_tokens_total == 0 &&
                   bm.tree_mtp_steps_total == 0 &&
                   bm.tree_mtp_branch_b_wins_total == 0 &&
                   bm.spec_tool_hits_total == 0 &&
                   bm.mixed_mtp_steps_total == 0,
               "BackendMetrics mixed_batch & low-B mega counters default cleanly to 0");

        // Verify wire_serve_handlers /metrics exports all 4 new counters.
        HttpServer srv;
        wire_serve_handlers(srv, backend);
        HttpRequest mreq{};
        mreq.method = "GET";
        mreq.path = "/metrics";
        const HttpResponse mresp = srv.handle_request(mreq);
        expect(mresp.status_code == 200, "/metrics returns HTTP 200");
        expect(mresp.body.find("q4engine_tree_mtp_steps_total 0") != std::string::npos,
               "/metrics exports q4engine_tree_mtp_steps_total");
        expect(mresp.body.find("q4engine_tree_mtp_branch_b_wins_total 0") != std::string::npos,
               "/metrics exports q4engine_tree_mtp_branch_b_wins_total");
        expect(mresp.body.find("q4engine_spec_tool_hits_total 0") != std::string::npos,
               "/metrics exports q4engine_spec_tool_hits_total");
        expect(mresp.body.find("q4engine_mixed_mtp_steps_total 0") != std::string::npos,
               "/metrics exports q4engine_mixed_mtp_steps_total");
    }
}

void test_should_use_mixed_mtp_and_pack() {
    // 1. 策略检查：B_d 在 [1..4]、K 对齐、最大 token/批量上限，以及超限时回退到普通混合批处理。
    MixedMtpPolicyInput in{};
    in.enable_mixed_batch = true;
    in.enable_mixed_mtp = true;
    in.mtp_depth = 3;
    in.num_decode_seqs = 1;
    in.num_prefill_seqs = 1;
    in.prefill_tokens = 1024;
    in.draft_len = 3;
    in.all_decode_have_ready_drafts = true;
    in.any_penalties_active = false;
    in.max_batch_size = 32;
    in.max_batched_tokens = 8192;
    in.max_mtp_batch = 16;

    expect(should_use_mixed_mtp(in), "mixed MTP eligible for B_d=1, K=3, M_p=1024");
    in.num_decode_seqs = 4;
    expect(should_use_mixed_mtp(in), "mixed MTP eligible for B_d=4, K=3, M_p=1024");
    in.num_decode_seqs = 5;
    expect(!should_use_mixed_mtp(in), "mixed MTP rejects B_d=5 (> 4) -> falls back to mixed batching without MTP");
    in.num_decode_seqs = 0;
    expect(!should_use_mixed_mtp(in), "mixed MTP rejects B_d=0");

    // Disabled flags / penalties / missing drafts / K bounds:
    in.num_decode_seqs = 2;
    in.enable_mixed_mtp = false;
    expect(!should_use_mixed_mtp(in), "enable_mixed_mtp=false disables mixed MTP");
    in.enable_mixed_mtp = true;
    in.enable_mixed_batch = false;
    expect(!should_use_mixed_mtp(in), "enable_mixed_batch=false disables mixed MTP");
    in.enable_mixed_batch = true;
    in.all_decode_have_ready_drafts = false;
    expect(!should_use_mixed_mtp(in), "missing ready drafts falls back cleanly to mixed batching without MTP");
    in.all_decode_have_ready_drafts = true;
    in.any_penalties_active = true;
    expect(!should_use_mixed_mtp(in), "penalties active falls back cleanly");
    in.any_penalties_active = false;
    in.draft_len = 0;
    expect(!should_use_mixed_mtp(in), "draft_len=0 rejected");
    in.draft_len = 4; // > mtp_depth=3
    expect(!should_use_mixed_mtp(in), "draft_len > mtp_depth rejected");
    in.draft_len = 2; // min ready K=2 <= mtp_depth=3
    expect(should_use_mixed_mtp(in), "uniform min ready K=2 <= mtp_depth=3 accepted");

    // Exact max_tokens cap: B_d*(K+1) + M_p <= max_batched_tokens.
    in.num_decode_seqs = 4;
    in.draft_len = 3; // M_d = 4 * 4 = 16
    in.max_batched_tokens = 1024;
    in.prefill_tokens = 1008; // 16 + 1008 == 1024
    expect(should_use_mixed_mtp(in), "exact B_d*(K+1) + M_p == max_batched_tokens accepted");
    in.prefill_tokens = 1009; // 16 + 1009 == 1025 > 1024
    expect(!should_use_mixed_mtp(in), "B_d*(K+1) + M_p > max_batched_tokens falls back to mixed batching without MTP");

    // 验证回退到普通混合批处理后仍能正常处理该超限场景 (4 + 1009 <= 1024)。
    MixedBatchPolicyInput fallback_batch{};
    fallback_batch.enable_mixed_batch = true;
    fallback_batch.num_decode_seqs = 4;
    fallback_batch.num_prefill_seqs = 1;
    fallback_batch.prefill_tokens = 1009;
    fallback_batch.max_batch_size = 32;
    fallback_batch.max_batched_tokens = 1024;
    fallback_batch.mtp_depth = 3;
    expect(should_use_mixed_batch(fallback_batch), "mixed batching without MTP accepts B_d=4, M_p=1009 when mixed MTP overflows");

    // 2. 打包混合批处理 MTP 验证输入，并用引擎的 validate_mixed_forward_inputs 校验。
    const std::array<int32_t, 3> d0 = {101, 102, 103};
    const std::array<int32_t, 3> d1 = {201, 202, 203};
    const std::vector<PageId> dp0 = {10, 11};
    const std::vector<PageId> dp1 = {12};
    const std::array<MtpVerifyLaneDesc, 2> dec_lanes = {{
        {100, d0, 20, 1, dp0, {1, 2}},
        {200, d1, 40, 2, dp1, {3, 4}},
    }};

    std::vector<int32_t> pf0(128, 700), pf1(32, 800);
    const std::vector<PageId> pp0 = {20, 21, 22};
    const std::vector<PageId> pp1 = {23};
    const std::array<MixedPrefillSeqDesc, 2> pf_seqs = {{
        {pf0, 0, 128, /*is_last=*/false, 5, pp0, false},
        {pf1, 0, 32, /*is_last=*/true, 6, pp1, false},
    }};

    MixedMtpBatchPack mp;
    pack_mixed_mtp_batch_inputs(dec_lanes, 3, pf_seqs, 16, mp, 32, 8192);
    expect(mp.num_decode_seqs == 2 && mp.num_prefill_seqs == 2 && mp.num_seqs == 4,
           "mixed MTP pack seq counts exact");
    expect(mp.draft_len == 3 && mp.decode_steps == 4 && mp.decode_tokens == 8 &&
               mp.prefill_tokens == 160 && mp.total_tokens == 168,
           "mixed MTP pack token counts exact (2*4 + 160 == 168)");
    expect(mp.num_emit_seqs == 9 && mp.num_prefill_emit == 1 &&
               mp.emit_token_indices[0] == 0 && mp.emit_token_indices[7] == 7 &&
               mp.emit_token_indices[8] == 167 && mp.prefill_emit_to_lane[0] == 1,
           "mixed MTP emit_token_indices emits all M_d decode rows + last-chunk prefill rows");
    // Step-major decode token verification [4, 2]:
    expect(mp.token_ids[0 * 2 + 0] == 100 && mp.token_ids[0 * 2 + 1] == 200 &&
               mp.token_ids[3 * 2 + 0] == 103 && mp.token_ids[3 * 2 + 1] == 203 &&
               mp.seq_lens[0] == 24 && mp.seq_lens[1] == 44,
           "mixed MTP decode slice uses exact step-major [K+1, B_d] layout");

    EngineForwardInputs fin{};
    fin.token_ids = mp.token_ids.data();
    fin.positions = mp.positions.data();
    fin.positions_i32 = mp.positions_i32.data();
    fin.seq_ids = mp.seq_ids.data();
    fin.state_indices = mp.state_indices.data();
    fin.cu_seqlens_q = mp.cu_seqlens_q.data();
    if (mp.use_chunked_cp_prefill) {
        fin.chunk_offsets = mp.prefill_chunk_offsets.data();
        fin.total_chunks = mp.prefill_total_chunks;
    }
    fin.seq_lens = mp.seq_lens.data();
    fin.visible_blocks = mp.visible_blocks.data();
    fin.block_table = mp.block_table.data();
    fin.has_initial_states = mp.has_initial_states.data();
    fin.num_seqs = mp.num_seqs;
    fin.total_tokens = mp.total_tokens;
    fin.max_pages = mp.max_pages_used;
    fin.max_visible_blocks = std::max(mp.max_visible_blocks_decode, mp.max_visible_blocks_prefill);
    fin.num_decode_seqs = mp.num_decode_seqs;
    fin.num_prefill_seqs = mp.num_prefill_seqs;
    fin.decode_mtp_tokens_per_seq = mp.decode_steps;
    fin.max_prefill_seq_len = mp.max_prefill_seq_len;
    fin.max_visible_blocks_decode = mp.max_visible_blocks_decode;
    fin.max_visible_blocks_prefill = mp.max_visible_blocks_prefill;
    fin.prefill_cu_seqlens_q = mp.prefill_cu_seqlens_q.data();
    fin.prefill_seq_ids = mp.prefill_seq_ids.data();
    fin.emit_token_indices = mp.emit_token_indices.data();
    fin.num_emit_seqs = mp.num_emit_seqs;
    std::string verr;
    expect(validate_mixed_forward_inputs(fin, &verr),
           "packed MixedMtpBatchPack satisfies validate_mixed_forward_inputs");
}

void test_hybrid_spec_drafter_integration() {
    // 1. Adaptive K=1..5 capped cleanly by mtp_depth and adaptive_mtp_max_depth.
    BackendConfig cfg{};
    cfg.mtp_depth = 3;
    cfg.adaptive_mtp_max_depth = 5;
    expect(effective_adaptive_mtp_depth(cfg) == 3u,
           "effective_adaptive_mtp_depth caps adaptive_mtp_max_depth=5 by mtp_depth=3");

    cfg.mtp_depth = 5;
    cfg.adaptive_mtp_max_depth = 5;
    expect(effective_adaptive_mtp_depth(cfg) == 5u,
           "effective_adaptive_mtp_depth reaches 5 when mtp_depth=5");

    cfg.adaptive_mtp_max_depth = 4;
    expect(effective_adaptive_mtp_depth(cfg) == 4u,
           "effective_adaptive_mtp_depth honors adaptive_mtp_max_depth=4 < mtp_depth=5");

    cfg.adaptive_mtp_max_depth = 5;
    HybridSpecDrafter drafter(make_hybrid_spec_drafter_config(cfg),
                              effective_adaptive_mtp_depth(cfg));
    expect(drafter.depth().current_depth() == 3u && drafter.depth().max_depth() == 5u,
           "HybridSpecDrafter starts at K=3 with max_depth=5");

    // Sustained high acceptance ramps K=3 -> 4 -> 5.
    for (int i = 0; i < 8; ++i) {
        const size_t k = drafter.depth().current_depth();
        drafter.on_verify(k, k, DraftSource::None);
    }
    expect(drafter.depth().current_depth() == 5u,
           "AdaptiveDepthControllerV2 scales up to K=5 on 100% accept streak");

    // Sustained zero acceptance ramps K=5 -> ... -> 1 without dropping below 1.
    for (int i = 0; i < 20; ++i) {
        const size_t k = drafter.depth().current_depth();
        drafter.on_verify(0u, k, DraftSource::None);
    }
    expect(drafter.depth().current_depth() == 1u,
           "AdaptiveDepthControllerV2 scales down to K=1 on zero-accept streak");

    // 2. Suffix hit works immediately with zero external tool setup.
    drafter.reset(effective_adaptive_mtp_depth(cfg));
    const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 90, 10, 20, 30, 40};
    drafter.ingest_prompt(prompt);
    size_t tool_hits = 0;
    const DraftProposal sp = propose_spec_draft_for_step(drafter, 20u, 5u, &tool_hits);
    expect(sp.source == DraftSource::Suffix && sp.count == 5u &&
               sp.tokens[0] == 50 && sp.tokens[1] == 60 && sp.tokens[2] == 70 &&
               sp.tokens[3] == 80 && sp.tokens[4] == 90,
           "HybridSpecDrafter suffix hit proposes exact 5-token continuation");
    expect(tool_hits == 0u, "suffix hit does not increment tool_hits_counter");

    // 3. ToolTemplate hit takes priority and increments tool_hits_counter.
    ToolMarkers markers{};
    markers.xml_call_open = {1000, 1001};
    markers.xml_fn_to_param = {1002, 1003};
    markers.xml_param_close_tag = {1004};
    markers.xml_param_end = {1005};
    markers.xml_call_close = {1006, 1007};
    PreTokenizedToolSpec spec{};
    spec.name_tokens = {2001, 2002};
    spec.param_name_tokens = {{3001, 3002}};
    drafter.configure_tools(markers, {spec});

    drafter.reset(effective_adaptive_mtp_depth(cfg));
    const std::vector<int32_t> tool_ctx = {5, 6, 7, 1000, 1001, 2001};
    drafter.ingest_prompt(tool_ctx);
    const DraftProposal tp = propose_spec_draft_for_step(drafter, 20u, 5u, &tool_hits);
    expect(tp.source == DraftSource::ToolTemplate && tp.count == 5u &&
               tp.tokens[0] == 2002 && tp.tokens[1] == 1002 && tp.tokens[2] == 1003 &&
               tp.tokens[3] == 3001 && tp.tokens[4] == 3002,
           "HybridSpecDrafter ToolTemplate hit proposes exact tool/param continuation");
    expect(tool_hits == 1u, "ToolTemplate hit increments spec_tool_hits counter");

    // Disabled enable_tool_spec suppresses ToolTemplate proposals.
    BackendConfig no_tool_cfg = cfg;
    no_tool_cfg.enable_tool_spec = false;
    HybridSpecDrafter no_tool(make_hybrid_spec_drafter_config(no_tool_cfg),
                              effective_adaptive_mtp_depth(no_tool_cfg));
    no_tool.configure_tools(markers, {spec});
    no_tool.ingest_prompt(tool_ctx);
    const DraftProposal ntp = propose_spec_draft_for_step(no_tool, 20u, 5u, &tool_hits);
    expect(ntp.source == DraftSource::None && ntp.count == 0u && tool_hits == 1u,
           "enable_tool_spec=false disables ToolTemplate proposals");

    // Extended 7-token DFlash2 HybridSpecDrafter match selector.
    {
        HybridSpecDrafter df_drafter(make_hybrid_spec_drafter_config(cfg), kSpecMaxDraftLen);
        const std::vector<int32_t> long_rep = {
            10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
            99, 98, 97,
            10, 11, 12, 13
        };
        df_drafter.ingest_prompt(long_rep);
        const DraftProposalExt ext7 = df_drafter.propose_ext(kSpecExtMaxDraftLen);
        expect(ext7.source == DraftSource::Suffix && ext7.count == 7u &&
                   ext7.tokens[0] == 14 && ext7.tokens[6] == 20,
               "HybridSpecDrafter::propose_ext returns full 7-token exact suffix match for DFlash2 blk=8");
        expect(select_dflash_hybrid_spec_block_size(8, 7u, false) == 8,
               "7-token exact match skips neural draft at blk=8");
        expect(select_dflash_hybrid_spec_block_size(8, 5u, false) == 0,
               "5-token match does not skip blk=8 when downsize disabled");
        expect(select_dflash_hybrid_spec_block_size(8, 5u, true) == 4,
               "5-token match downsizes cleanly to blk=4 when allowed");
        expect(select_dflash_hybrid_spec_block_size(4, 3u, false) == 4,
               "3-token exact match skips neural draft at blk=4");
        expect(select_dflash_hybrid_spec_block_size(4, 2u, true) == 0,
               "2-token match does not skip blk=4");
    }

    // 合并后的混合批处理（含普通与 MTP 验证模式）主机到设备元信息缓冲区大小检查。
    {
        const size_t slab_bytes = compute_mixed_h2d_slab_bytes(
            /*max_tokens=*/8192, /*max_batch=*/32, /*max_pages=*/512,
            /*mtp_max_verify_drafts=*/16u * 5u);
        expect((slab_bytes % 256u) == 0u && slab_bytes > 8192u * 28u + 32u * 512u * 4u,
               "compute_mixed_h2d_slab_bytes is 256B-aligned and covers all mixed batch metadata with and without MTP");
    }
}

void test_default_buckets_and_prewarm_list() {
    // Verify 10-bucket CUDA Graph table {1, 2, 3, 4, 6, 8, 12, 16, 24, 32} and 80 MiB overhead budget.
    const std::array<size_t, 10> expected_buckets = {
        1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u, 24u, 32u};
    expect(kDefaultCudaGraphBuckets == expected_buckets,
           "kDefaultCudaGraphBuckets equals {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}");
    expect(kDefaultGraphBucketOverheadBytes == 80ULL * 1024ULL * 1024ULL,
           "kDefaultGraphBucketOverheadBytes equals 80 MiB (10 x 8 MiB)");

    // Exact bucket selection including B=3, B=6, B=12, and B=24 buckets.
    expect(select_decode_graph_bucket(0, kDefaultCudaGraphBuckets) == 0u, "bucket(0)==0");
    expect(select_decode_graph_bucket(1, kDefaultCudaGraphBuckets) == 1u, "bucket(1)==1");
    expect(select_decode_graph_bucket(2, kDefaultCudaGraphBuckets) == 2u, "bucket(2)==2");
    expect(select_decode_graph_bucket(3, kDefaultCudaGraphBuckets) == 3u, "bucket(3)==3");
    expect(select_decode_graph_bucket(4, kDefaultCudaGraphBuckets) == 4u, "bucket(4)==4");
    expect(select_decode_graph_bucket(5, kDefaultCudaGraphBuckets) == 6u, "bucket(5)==6");
    expect(select_decode_graph_bucket(6, kDefaultCudaGraphBuckets) == 6u, "bucket(6)==6");
    expect(select_decode_graph_bucket(7, kDefaultCudaGraphBuckets) == 8u, "bucket(7)==8");
    expect(select_decode_graph_bucket(9, kDefaultCudaGraphBuckets) == 12u, "bucket(9)==12");
    expect(select_decode_graph_bucket(12, kDefaultCudaGraphBuckets) == 12u, "bucket(12)==12");
    expect(select_decode_graph_bucket(13, kDefaultCudaGraphBuckets) == 16u, "bucket(13)==16");
    expect(select_decode_graph_bucket(16, kDefaultCudaGraphBuckets) == 16u, "bucket(16)==16");
    expect(select_decode_graph_bucket(17, kDefaultCudaGraphBuckets) == 24u, "bucket(17)==24");
    expect(select_decode_graph_bucket(24, kDefaultCudaGraphBuckets) == 24u, "bucket(24)==24");
    expect(select_decode_graph_bucket(25, kDefaultCudaGraphBuckets) == 32u, "bucket(25)==32");
    expect(select_decode_graph_bucket(32, kDefaultCudaGraphBuckets) == 32u, "bucket(32)==32");
    expect(select_decode_graph_bucket(33, kDefaultCudaGraphBuckets) == 0u, "bucket(33)==0");

    // Prewarm small graph buckets equals {1, 2, 3, 4, 6}, all present in kDefaultCudaGraphBuckets.
    const std::array<size_t, 5> expected_prewarm = {1u, 2u, 3u, 4u, 6u};
    expect(kPrewarmSmallGraphBuckets == expected_prewarm,
           "kPrewarmSmallGraphBuckets equals {1, 2, 3, 4, 6}");
    for (size_t b : kPrewarmSmallGraphBuckets) {
        expect(select_decode_graph_bucket(b, kDefaultCudaGraphBuckets) == b,
               "every prewarm bucket is an exact match in kDefaultCudaGraphBuckets");
    }
}

void test_dflash_adaptive_controller() {
    {
        DFlashAdaptiveController batch(8);
        expect(batch.initial_synchronized_delay(1, 7, 0.0f) == 0 &&
               batch.initial_synchronized_delay(3, 7, -1.0f) == 0 &&
               batch.initial_synchronized_delay(3, 7, std::numeric_limits<float>::quiet_NaN()) == 0,
               "single lanes and unknown confidence skip the initial delay");
        expect(batch.initial_synchronized_delay(2, 7, 1.79f) == 64 &&
               batch.initial_synchronized_delay(2, 7, 1.80f) == 0 &&
               batch.initial_synchronized_delay(3, 7, 2.39f) == 64 &&
               batch.initial_synchronized_delay(4, 7, 2.40f) == 0,
               "long drafts use a higher threshold from three lanes onward");
        expect(batch.initial_synchronized_delay(3, 3, 1.79f) == 64 &&
               batch.initial_synchronized_delay(3, 3, 1.80f) == 0 &&
               batch.initial_synchronized_delay(3, 1, 0.99f) == 64 &&
               batch.initial_synchronized_delay(3, 1, 1.00f) == 0,
               "short drafts cap the threshold at the attainable acceptance");
        batch.on_verify(3, 7);
        expect(batch.initial_synchronized_delay(3, 7, 0.0f) == 0,
               "verified lanes skip the initial delay");
        DFlashAdaptiveConfig short_probe{};
        short_probe.probe_interval = 2;
        batch.reset(4, short_probe);
        expect(batch.synchronized_probe_delay() == 8 &&
               batch.initial_synchronized_delay(3, 3, 0.9f) == 8,
               "batch cooldown follows both probe interval and block size");
    }
    const auto check_start = [](int first, int second, bool slow) {
        DFlashAdaptiveController batch(8);
        batch.on_verify(first, 7);
        expect(!batch.slow_synchronized_start(first), "one verify is too early");
        batch.on_verify(second, 7);
        expect(batch.slow_synchronized_start(first + second) == slow,
               "slow start requires at most one acceptance across two verifies");
        batch.on_verify(0, 7);
        expect(!batch.slow_synchronized_start(first + second), "third verify skips startup check");
    };
    check_start(0, 0, true);
    check_start(0, 1, true);
    check_start(1, 0, true);
    check_start(1, 1, false);
    check_start(2, 0, false);

    // 1. High-AL code stays locked at blk=8 and does NOT defer async next draft.
    DFlashAdaptiveController code_ctrl(8);
    expect(code_ctrl.configured_block_size() == 8 && code_ctrl.active_block_size() == 8 &&
               !code_ctrl.in_bypass() && !code_ctrl.may_transition_block_size(),
           "DFlashAdaptiveController starts at configured blk=8");
    for (int i = 0; i < 12; ++i) {
        const int blk = code_ctrl.on_verify(/*accepted=*/5, /*drafted_k=*/7, /*exp=*/4.5f);
        expect(blk == 8 && !code_ctrl.in_bypass() && !code_ctrl.may_transition_block_size(),
               "high-AL code stays locked at blk=8 with async draft overlap");
    }
    expect(code_ctrl.exp_cal_ratio() > 0.95f && code_ctrl.calibrated_expected_accept() > 4.0f,
           "well-calibrated code preserves calibrated_expected_accept");

    // 2. Low-AL prose with OVERCONFIDENT expected_accept:
    //    EMA calibration ratio (actual/predicted) decays so prose NEVER vetoes bypass!
    DFlashAdaptiveController ctrl(8);
    // Step 1 (acc=0, raw exp=1.5): warmup (< 2 steps) keeps blk=8 (EWMA = 1.95 >= 1.50+0.40).
    expect(ctrl.on_verify(0, 7, 1.5f) == 8,
           "warmup step 1 keeps blk=8 even on acc=0");
    expect(!ctrl.may_transition_block_size(),
           "EWMA=1.95 (>= 1.50+0.40) keeps async draft overlap enabled");
    // Step 2 (acc=0, raw exp=1.5): EWMA drops to 1.2675 < 1.50 -> steps down 8 -> 4.
    expect(ctrl.on_verify(0, 7, 1.5f) == 4 && !ctrl.in_bypass(),
           "low-AL prose steps down 8 -> 4 after warmup");
    // Step 3 (acc=0, raw exp=1.5): EWMA = 0.8239 >= 0.45 -> stays at blk=4.
    expect(ctrl.on_verify(0, 3, 1.5f) == 4 && ctrl.may_transition_block_size(),
           "EWMA 0.82 >= 0.45 stays at blk=4 and predicts transition");
    // Step 4 (acc=0, raw exp=1.5): EWMA = 0.5355 >= 0.45 -> stays at blk=4.
    expect(ctrl.on_verify(0, 3, 1.5f) == 4 && !ctrl.in_bypass(),
           "EWMA 0.54 >= 0.45 stays at blk=4 (cost-aware threshold)");
    // Step 5 (acc=0, raw exp=1.5): EWMA = 0.3481 < 0.45; cal_ratio = 0.7^5 = 0.1681
    // -> cal_exp = 1.5 * 0.1681 = 0.25 < 1.15 -> ENTERS BYPASS even though raw exp=1.5 >= 1.15!
    expect(ctrl.on_verify(0, 3, 1.5f) == 0 && ctrl.in_bypass() && ctrl.active_block_size() == 0,
           "EMA-calibrated expected_accept prevents overconfident prose from vetoing bypass");
    expect(ctrl.exp_cal_ratio() < 0.20f && ctrl.calibrated_expected_accept() < 0.35f,
           "exp_cal_ratio decayed sharply on repeated actual=0 vs predicted=1.5");

    // First 7 regular decode steps remain in bypass; after step 7 completes, is_last_bypass_step() is true;
    // step 8 arms probe (blk=4).
    for (int i = 0; i < 7; ++i) {
        expect(!ctrl.is_last_bypass_step(),
               "is_last_bypass_step is false before 7 completed bypass steps");
        ctrl.on_bypass_step();
        expect(ctrl.in_bypass() && !ctrl.is_probing() && ctrl.active_block_size() == 0,
               "stays in bypass for first 7 steps");
    }
    expect(ctrl.is_last_bypass_step(), "7th completed bypass step precedes probe step");
    ctrl.on_bypass_step();
    expect(!ctrl.in_bypass() && ctrl.is_probing() && ctrl.active_block_size() == 4 &&
               ctrl.may_transition_block_size(),
           "8th bypass step arms blk=4 probe and flags may_transition_block_size");

    // Failed probe (still low-AL prose) returns cleanly to bypass for another 8 steps.
    expect(ctrl.on_verify(0, 3, 1.5f) == 0 && ctrl.in_bypass() && !ctrl.is_probing() &&
               ctrl.bypass_steps() == 0,
           "failed probe with overconfident exp_acc still returns cleanly to bypass");

    // Advance another 8 steps to trigger second probe.
    for (int i = 0; i < 8; ++i) ctrl.on_bypass_step();
    expect(ctrl.is_probing() && ctrl.active_block_size() == 4,
           "second probe armed after another 8 bypass steps");

    // Transition to high-AL code: probe accepts 3/3 -> recovers to blk=4, then immediately climbs 4 -> 8!
    expect(ctrl.on_verify(3, 3, 2.5f) == 4 && !ctrl.in_bypass() && !ctrl.is_probing(),
           "successful probe recovers out of bypass to blk=4");
    expect(ctrl.on_verify(3, 3, 1.5f) == 8 && ctrl.active_block_size() == 8,
           "2nd consecutive 3/3 accept after probe escapes blk=4 immediately back to blk=8");

    // A low-AL lane co-scheduled with a healthy peer can recover on a
    // successful verify even if the usual probe timer has not expired.
    {
        DFlashAdaptiveController hitch(8), peer(8);
        for (int i = 0; i < 6; ++i) hitch.on_verify(0, 3, 0.3f);
        const std::array<const DFlashAdaptiveController*, 2> pair = {&hitch, &peer};
        const auto plan = DFlashAdaptiveController::select_ragged_lane_block_sizes(8, pair);
        expect(hitch.in_bypass() && plan.lane_blk[0] == 4,
               "a bypassed lane can still share a ragged verify");
        expect(hitch.on_verify(3, 3) == 4 && !hitch.in_bypass(),
               "successful co-scheduled probe restores the lane before the timer fires");
        peer.on_bypass_step();
        peer.on_verify(3, 3);
        expect(peer.bypass_steps() == 0,
               "a verify resets an interrupted batch bypass streak");
    }

    // 3. Roach Motel escape paths from blk=4 (k=3):
    // 3a) 2 consecutive 3/3 accepts with no expected_accept signal promotes 4 -> 8 even if EWMA < 2.15.
    {
        DFlashAdaptiveController streak_ctrl(8);
        streak_ctrl.on_verify(0, 7, 0.3f); // warmup
        expect(streak_ctrl.on_verify(0, 7, 0.3f) == 4, "demoted to blk=4");
        expect(streak_ctrl.on_verify(0, 3, 0.3f) == 4, "EWMA lowered to ~0.82 at blk=4");
        expect(streak_ctrl.on_verify(3, 3, -1.0f) == 4, "1st 3/3 accept keeps blk=4 (EWMA ~1.58)");
        expect(streak_ctrl.may_transition_block_size(),
               "streak=1 flags may_transition_block_size before potential 4->8 promotion");
        expect(streak_ctrl.on_verify(3, 3, -1.0f) == 8,
               "2nd consecutive 3/3 accept promotes 4 -> 8 immediately without expected_accept");
    }
    // 3b) calibrated expected_accept >= 2.10 promotes 4 -> 8 immediately on a single blk=4 step
    //     (while an overconfident prior suppresses a false promotion).
    {
        DFlashAdaptiveController exp_over(8);
        exp_over.on_verify(0, 7, 0.3f); // cal_ratio=0.70
        expect(exp_over.on_verify(0, 7, 0.3f) == 4, "demoted to blk=4 (cal_ratio=0.49)");
        expect(exp_over.on_verify(2, 3, 2.5f) == 4 &&
                   exp_over.calibrated_expected_accept() < 2.10f,
               "overconfident prior calibrates raw exp_acc=2.5 below 2.10 and avoids false promotion");

        DFlashAdaptiveController exp_ctrl(8);
        exp_ctrl.on_verify(0, 7, -1.0f); // unbiased prior (cal_ratio stays 1.0)
        expect(exp_ctrl.on_verify(0, 7, -1.0f) == 4, "demoted to blk=4");
        expect(exp_ctrl.on_verify(2, 3, 2.5f) == 8 &&
                   exp_ctrl.calibrated_expected_accept() >= 2.10f,
               "calibrated expected_accept >= 2.10 immediately promotes 4 -> 8");
    }
    // 3c) EWMA >= 2.15 promotes 4 -> 8 on strong non-3/3 recovery.
    {
        DFlashAdaptiveController ewma_ctrl(8);
        ewma_ctrl.on_verify(0, 7, 0.3f);
        expect(ewma_ctrl.on_verify(0, 7, 0.3f) == 4, "demoted to blk=4"); // EWMA = 1.2675
        expect(ewma_ctrl.on_verify(3, 3, 1.5f) == 4, "EWMA = 1.874 < 2.15 stays blk=4");
        expect(ewma_ctrl.on_verify(2, 3, 1.5f) == 4, "EWMA = 1.918 < 2.15 stays blk=4");
        expect(ewma_ctrl.on_verify(3, 3, 1.5f) == 8 && ewma_ctrl.ewma_accepted() >= 2.15f,
               "EWMA >= 2.15 promotes 4 -> 8");
    }

    // 4. Moderately low AL (acc=1 -> AL=2.0): settles at cheap blk=4 without bypassing.
    DFlashAdaptiveController med_ctrl(8);
    for (int i = 0; i < 10; ++i) {
        med_ctrl.on_verify(1, med_ctrl.active_block_size() - 1, 1.0f);
    }
    expect(med_ctrl.active_block_size() == 4 && !med_ctrl.in_bypass(),
           "AL=2.0 settles cleanly at cheap blk=4 without bypassing");

    // 5. Configured blk=4 never exceeds 4.
    DFlashAdaptiveController cfg4(4);
    expect(cfg4.active_block_size() == 4, "cfg_blk=4 starts at 4");
    for (int i = 0; i < 6; ++i) expect(cfg4.on_verify(3, 3, 2.9f) == 4, "cfg_blk=4 never exceeds 4");

    // 6. B=2..8 batch routing (blk=4 cap + cost-aware mean AL + calibrated expected_accept guard).
    DFlashAdaptiveController b_hi1(8), b_hi2(8), b_mid1(8), b_mid2(8), b_lo1(8), b_lo2(8);
    for (int i = 0; i < 6; ++i) {
        b_hi1.on_verify(3, 3, 2.8f);
        b_hi2.on_verify(3, 3, 2.8f);
        b_mid1.on_verify(1, 3, 0.9f); // rolling AL -> ~2.0
        b_mid2.on_verify(1, 3, 0.9f); // rolling AL -> ~2.0 (pair mean ~2.0 >= 1.80)
        b_lo1.on_verify(0, 3, 1.9f);  // rolling AL -> ~1.23, raw exp=1.9 BUT cal_exp << 1.8!
        b_lo2.on_verify(0, 3, 1.9f);  // rolling AL -> ~1.23
    }
    const std::array<const DFlashAdaptiveController*, 2> hi_b2 = {&b_hi1, &b_hi2};
    expect(DFlashAdaptiveController::select_batch_block_size(8, hi_b2) == 4,
           "high-AL B=2 caps block_size at blk=4");
    const std::array<const DFlashAdaptiveController*, 2> mid_b2 = {&b_mid1, &b_mid2};
    expect(DFlashAdaptiveController::select_batch_block_size(8, mid_b2) == 4,
           "B=2 with mean AL ~2.0 (>= 1.80) stays on blk=4");
    const std::array<const DFlashAdaptiveController*, 4> mixed_b4 = {&b_hi1, &b_hi2, &b_lo1, &b_lo2};
    expect(DFlashAdaptiveController::select_batch_block_size(8, mixed_b4) == 4,
           "mixed B=4 with mean AL >= 1.75 stays on blk=4");
    const std::array<const DFlashAdaptiveController*, 2> lo_b2 = {&b_lo1, &b_lo2};
    expect(DFlashAdaptiveController::select_batch_block_size(8, lo_b2) == 0,
           "low-AL B=2 with overconfident raw exp_acc=1.9 still bypasses cleanly (cal_exp < 1.8)");

    // B=2 tighter prose-tail guard (mean AL ~1.62 < 1.80 -> bypasses to regular graphed decode!).
    DFlashAdaptiveController b_tail1(8), b_tail2(8);
    for (int i = 0; i < 6; ++i) {
        b_tail1.on_verify(1, 3, 0.9f); // AL ~2.0
        b_tail2.on_verify(0, 3, 0.3f); // AL ~1.23 (pair mean ~1.62 < 1.80)
    }
    const std::array<const DFlashAdaptiveController*, 2> tail_b2 = {&b_tail1, &b_tail2};
    expect(DFlashAdaptiveController::select_batch_block_size(8, tail_b2) == 0,
           "B=2 prose tail (mean AL ~1.62 < 1.80) bypasses to regular graphed decode");

    // B=5..8 uses higher threshold (1.90).
    DFlashAdaptiveController b5_lo(8), b5_hi(8);
    for (int i = 0; i < 6; ++i) {
        b5_lo.on_verify(1, 3, 0.9f); // AL ~2.0
        b5_hi.on_verify(0, 3, 0.3f); // AL ~1.23
    }
    const std::array<const DFlashAdaptiveController*, 6> b6_low = {
        &b5_lo, &b5_lo, &b5_lo, &b5_lo, &b5_hi, &b5_hi}; // mean ~1.74 < 1.90
    expect(DFlashAdaptiveController::select_batch_block_size(8, b6_low) == 0,
           "B=6 with mean AL ~1.74 (< 1.90) bypasses to regular graphed decode");

    // Genuine high calibrated expected_accept >= 1.80 on a lane keeps B=2 on blk=4
    // even when mean rolling AL < 1.80.
    DFlashAdaptiveController b_lo_exp;
    b_lo_exp.reset(8);
    b_lo_exp.on_verify(0, 7, -1.0f);
    b_lo_exp.on_verify(0, 7, -1.0f);
    b_lo_exp.on_verify(0, 3, -1.0f); // ewma=0.824 (AL=1.824), unbiased cal_ratio=1.0
    b_lo_exp.on_verify(0, 3, 3.0f);  // ewma=0.535 (AL=1.535), cal_ratio=0.70, cal_exp=2.10 >= 1.80
    const std::array<const DFlashAdaptiveController*, 2> lo_with_exp_b2 = {&b_lo_exp, &b_lo2};
    expect(b_lo_exp.calibrated_expected_accept() >= 1.80f &&
               DFlashAdaptiveController::select_batch_block_size(8, lo_with_exp_b2) == 4,
           "B=2 with genuine high calibrated_expected_accept stays on blk=4");

    for (int i = 0; i < 12; ++i) {
        b_lo1.on_bypass_step();
        b_lo2.on_bypass_step();
    }
    expect(DFlashAdaptiveController::select_batch_block_size(8, lo_b2) == 4,
           "low-AL B=2 arms blk=4 probe after 12 bypass steps");
}

void test_compact_ar_graphs() {
    BackendConfig bc{};
    bc.dry_run = true;
    bc.max_batch_size = bc.max_resident_states = 8;
    bc.enable_cuda_graphs = true;
    const auto ec = to_engine_config(bc);
    auto physical = [](const EngineConfig& cfg) {
        std::vector<size_t> rows;
        for (const auto& b : plan_engine_memory(cfg).graph_buckets) rows.push_back(b.bucket_size);
        return rows;
    };
    const std::vector<size_t> logical{1, 2, 3, 4, 6, 8};
    const std::vector<size_t> compact{1, 2, 3, 4, 5, 6, 7, 8};
    expect(effective_cuda_graph_buckets(ec) == logical && physical(ec) == compact,
           "only the physical worker graph pool adds 5 and 7");
    const auto b5 = select_decode_graph_bucket(5, ec.cuda_graph_buckets);
    const auto b7 = select_decode_graph_bucket(7, ec.cuda_graph_buckets);
    const auto df = dflash_batch_graph_plan(7, 4, false, true, b7);
    expect(b5 == 6 && b7 == 8 && df.width == 8 && df.slot >= 0,
           "DFlash greedy still captures a padded B7 graph with the original AR order");
    auto off = ec;
    off.enable_compact_ar_graphs = false;
    expect(physical(off) == logical, "direct engine bucket defaults remain available");
    const auto with = plan_engine_memory(ec);
    const auto without = plan_engine_memory(off);
    expect(with.cuda_graph_fixed_buffers_bytes > without.cuda_graph_fixed_buffers_bytes &&
               with.cuda_graph_fixed_buffers_bytes - without.cuda_graph_fixed_buffers_bytes <
                   kVocab * sizeof(uint16_t),
           "compact buckets stage metadata without reserving full-vocabulary logits");
    expect(with.cuda_graph_driver_overhead_bytes > without.cuda_graph_driver_overhead_bytes &&
               with.min_scratch_bytes == without.min_scratch_bytes,
           "extra graphs reserve node memory and keep the same forward scratch");
    off = ec;
    off.cuda_graph_buckets = {1, 2, 3, 4, 5, 8};
    expect(!compact_ar_bucket(off, 5) && compact_ar_bucket(off, 7),
           "a user-supplied exact width does not change arithmetic");
    off.cuda_graph_buckets = {1, 2, 3, 4, 8};
    expect(!compact_ar_bucket(off, 5) && compact_ar_bucket(off, 7),
           "the compact path requires a one-row pad");
    off = ec;
    off.max_resident_states = 7;
    expect(physical(off) == logical, "no extra graph when fewer than eight slots fit");
    off = ec;
    off.max_batched_tokens = 7;
    expect(physical(off) == logical, "no extra graph when staging capacity is limited");
    bc.mtp_depth = 1;
    expect(physical(to_engine_config(bc)) == logical, "MTP uses original buckets");
    bc.enable_cuda_graphs = false;
    expect(physical(to_engine_config(bc)).empty(), "no graph allocation in eager mode");
}

void test_b64_bucket_config_and_profiler_bridge() {
    // 1. max_batch_size=32 keeps 10 buckets {1,2,3,4,6,8,12,16,24,32} unchanged for scheduling.
    BackendConfig bc32{};
    bc32.dry_run = true;
    bc32.max_batch_size = 32;
    bc32.max_resident_states = 64;
    bc32.enable_cuda_graphs = true;
    const EngineConfig ec32 = to_engine_config(bc32);
    const std::vector<size_t> expected10 = {1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u, 24u, 32u};
    expect(ec32.cuda_graph_buckets == expected10,
           "max_batch_size=32 keeps exact 10 CUDA Graph buckets");
    expect(select_decode_graph_bucket(32, ec32.cuda_graph_buckets) == 32u,
           "bucket(32) == 32 for max_batch_size=32");
    expect(select_decode_graph_bucket(64, ec32.cuda_graph_buckets) == 0u,
           "bucket(64) == 0 when max_batch_size=32");

    // 2. max_batch_size=64 && max_resident_states=64 appends bucket 64.
    BackendConfig bc64{};
    bc64.dry_run = true;
    bc64.max_batch_size = 64;
    bc64.max_resident_states = 64;
    bc64.enable_cuda_graphs = true;
    const EngineConfig ec64 = to_engine_config(bc64);
    const std::vector<size_t> expected11 = {1u, 2u, 3u, 4u, 6u, 8u, 12u, 16u, 24u, 32u, 64u};
    expect(ec64.cuda_graph_buckets == expected11,
           "max_batch_size=64 && max_resident_states=64 appends bucket 64");
    expect(select_decode_graph_bucket(64, ec64.cuda_graph_buckets) == 64u,
           "bucket(64) == 64 when max_batch_size=64 && max_resident_states=64");
    expect(select_decode_graph_bucket(33, ec64.cuda_graph_buckets) == 64u,
           "bucket(33) == 64 when bucket 64 is enabled");

    // 3. max_batch_size=64 && max_resident_states=32 does NOT include bucket 64.
    BackendConfig bc64_low_states = bc64;
    bc64_low_states.max_resident_states = 32;
    const EngineConfig ec64_low = to_engine_config(bc64_low_states);
    expect(ec64_low.cuda_graph_buckets == expected10,
           "max_batch_size=64 && max_resident_states=32 does NOT append bucket 64");

    // 4. Stage-profiler & extra-bucket bridges on DryRunBackend are safe no-ops.
    DryRunBackend dry(bc64);
    expect(!set_backend_stage_profile_enabled(dry, true),
           "set_backend_stage_profile_enabled returns false on DryRunBackend");
    reset_backend_stage_profile(dry);
    const StageProfileReport rep = get_backend_stage_profile(dry);
    expect(!rep.enabled && rep.profiled_steps == 0 && rep.total_measured_us == 0.0,
           "get_backend_stage_profile returns disabled empty report on DryRunBackend");
    expect(get_backend_extra_graph_bucket_hits(dry, 64) == 0u,
           "get_backend_extra_graph_bucket_hits returns 0 on DryRunBackend");
}

void test_collect_superseded_ancestor_sessions() {
    SessionPoolConfig pcfg{};
    pcfg.max_pages = 32;
    pcfg.max_state_slots = 16;
    pcfg.enable_prefix_cache = true;
    pcfg.enable_resident_tail = true;
    SessionPool pool(pcfg);

    // Create permanent pad session (active + pinned).
    const SessionId pad_sid = pool.create_session(0);
    pool.set_active(pad_sid, true);
    pool.set_pinned(pad_sid, true);
    auto wp_pad = pool.prepare_write(pad_sid, 1);
    expect(wp_pad.has_value(), "pad session prepared");

    std::unordered_map<SessionId, SessionId> parent_map;
    std::unordered_map<SessionId, SessionId> snap_map;

    // Turn 1: prompt [1..10], snapshot snap1 at pos 10, decode +5 -> committed_pos = 15.
    const std::vector<int32_t> t1_prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const std::vector<int32_t> t1_comp = {11, 12, 13, 14, 15};
    const SessionId sid1 = pool.create_session(0);
    pool.set_active(sid1, true);
    expect(pool.prepare_write(sid1, 20).has_value(), "sid1 prepare_write");
    expect(pool.commit_tokens(sid1, t1_prompt, std::nullopt), "sid1 commit prompt");
    const SessionId snap1 = pool.fork_session(sid1);
    expect(snap1 != kInvalidSession, "snap1 forked");
    snap_map[sid1] = snap1;
    expect(pool.prepare_write(sid1, 20).has_value(), "sid1 cow prepare_write");
    expect(pool.commit_tokens(sid1, t1_comp, std::nullopt), "sid1 commit completion");
    pool.set_active(sid1, false);

    // Turn 2: extends sid1 (ExactResidentTail), forks snap2 at pos 18, decodes +4 -> pos 22.
    std::vector<int32_t> t2_prompt = t1_prompt;
    t2_prompt.insert(t2_prompt.end(), t1_comp.begin(), t1_comp.end());
    t2_prompt.insert(t2_prompt.end(), {16, 17, 18});
    const PrefixMatch m2 = pool.lookup_prefix(t2_prompt, 0, sid1);
    expect(m2.kind == PrefixMatchKind::ExactResidentTail && m2.source_session == sid1,
           "Turn 2 hits sid1 ExactResidentTail");
    const SessionId sid2 = pool.create_session(0);
    pool.set_active(sid2, true);
    expect(pool.attach_prefix(sid2, m2, t2_prompt), "sid2 attach_prefix");
    parent_map[sid2] = sid1;
    expect(pool.prepare_write(sid2, 30).has_value(), "sid2 prepare_write");
    const std::vector<int32_t> t2_tail = {16, 17, 18};
    expect(pool.commit_tokens(sid2, t2_tail, std::nullopt), "sid2 commit prompt tail");
    const SessionId snap2 = pool.fork_session(sid2);
    expect(snap2 != kInvalidSession, "snap2 forked");
    snap_map[sid2] = snap2;
    expect(pool.prepare_write(sid2, 30).has_value(), "sid2 cow prepare_write");
    const std::vector<int32_t> t2_comp = {19, 20, 21, 22};
    expect(pool.commit_tokens(sid2, t2_comp, std::nullopt), "sid2 commit completion");
    pool.set_active(sid2, false);

    // Guard: current_committed_pos <= parent_committed_pos returns nothing.
    expect(collect_superseded_ancestor_sessions(
               sid2, sid1, 15, 15, pad_sid, parent_map, snap_map, pool)
               .empty(),
           "no superseding when current_committed_pos <= parent_committed_pos");

    // Turn 2 finish reclaims snap1 (Turn 1 prompt snap), keeping sid1 alive for 1-turn retry.
    const auto dead2 = collect_superseded_ancestor_sessions(
        sid2, sid1, 22, 15, pad_sid, parent_map, snap_map, pool);
    expect(dead2.size() == 1u && dead2[0] == snap1,
           "Turn 2 supersedes Turn 1 prompt snapshot (snap1) only");
    expect(pool.destroy_session(dead2[0]), "snap1 destroyed cleanly");
    expect(pool.has_session(sid1) && pool.has_session(sid2) && pool.has_session(snap2),
           "sid1 (parent), sid2, and snap2 stay alive after Turn 2");

    // Turn 3: extends sid2 -> commits pos 28 -> supersedes BOTH snap2 AND grandparent sid1!
    std::vector<int32_t> t3_prompt = t2_prompt;
    t3_prompt.insert(t3_prompt.end(), t2_comp.begin(), t2_comp.end());
    t3_prompt.insert(t3_prompt.end(), {23, 24});
    const PrefixMatch m3 = pool.lookup_prefix(t3_prompt, 0, sid2);
    expect(m3.kind == PrefixMatchKind::ExactResidentTail && m3.source_session == sid2,
           "Turn 3 hits sid2 ExactResidentTail");
    const SessionId sid3 = pool.create_session(0);
    pool.set_active(sid3, true);
    expect(pool.attach_prefix(sid3, m3, t3_prompt), "sid3 attach_prefix");
    parent_map[sid3] = sid2;
    expect(pool.prepare_write(sid3, 40).has_value(), "sid3 prepare_write");
    const std::vector<int32_t> t3_tail = {23, 24, 25, 26, 27, 28};
    expect(pool.commit_tokens(sid3, t3_tail, std::nullopt), "sid3 commit");
    pool.set_active(sid3, false);

    // Guard: if grandparent sid1 is temporarily active (e.g. concurrent fork), it is NOT reclaimed.
    pool.set_active(sid1, true);
    const auto dead3_active = collect_superseded_ancestor_sessions(
        sid3, sid2, 28, 22, pad_sid, parent_map, snap_map, pool);
    expect(dead3_active.size() == 1u && dead3_active[0] == snap2,
           "active grandparent sid1 is never reclaimed");
    pool.set_active(sid1, false);

    // Guard: pad_sid is never reclaimed even if referenced in maps.
    std::unordered_map<SessionId, SessionId> bad_snap_map = snap_map;
    bad_snap_map[sid2] = pad_sid;
    const auto dead3_pad = collect_superseded_ancestor_sessions(
        sid3, sid2, 28, 22, pad_sid, parent_map, bad_snap_map, pool);
    expect(dead3_pad.size() == 1u && dead3_pad[0] == sid1,
           "pad_sid is never returned by collect_superseded_ancestor_sessions");

    // Normal Turn 3 finish reclaims both snap2 and sid1 while keeping sid2, sid3, and invariants intact.
    const auto dead3 = collect_superseded_ancestor_sessions(
        sid3, sid2, 28, 22, pad_sid, parent_map, snap_map, pool);
    expect(dead3.size() == 2u && dead3[0] == snap2 && dead3[1] == sid1,
           "Turn 3 supersedes both snap2 and grandparent sid1");
    for (SessionId d : dead3) {
        expect(pool.destroy_session(d), "superseded session destroyed cleanly");
    }
    expect(pool.has_session(sid2) && pool.has_session(sid3) && pool.has_session(pad_sid),
           "parent sid2, current sid3, and pad_sid remain alive");
    std::string inv_err;
    expect(pool.verify_invariants(inv_err), "SessionPool invariants hold after superseding");
}

void test_dflash_prefix_kv_ring_reuse() {
    // 1. ExactResidentTail exact match retains valid_start=0.
    const auto r_exact = resolve_dflash_prefix_kv_meta(
        PrefixMatchKind::ExactResidentTail, 512u, DFlashKvMeta{512u, 0u});
    expect(r_exact.kv_len == 512u && r_exact.valid_start == 0u,
           "ExactResidentTail exact match keeps Draft KV warm");

    // 2. ExactResidentTail EOS overshoot < 2048 (no wrap): ring 100% intact.
    const auto r_eos_small = resolve_dflash_prefix_kv_meta(
        PrefixMatchKind::ExactResidentTail, 497u, DFlashKvMeta{500u, 0u});
    expect(r_eos_small.kv_len == 497u && r_eos_small.valid_start == 0u,
           "ExactResidentTail EOS overshoot (< 2048, kv_len <= 2048) preserves valid_start=0");

    // 3. ExactResidentTail EOS overshoot < 2048 with kv_len > 2048: advances valid_start
    //    past the ring-wrapped overwritten prefix so future tokens are never read!
    const auto r_eos_large = resolve_dflash_prefix_kv_meta(
        PrefixMatchKind::ExactResidentTail, 2400u, DFlashKvMeta{2500u, 0u});
    expect(r_eos_large.kv_len == 2400u && r_eos_large.valid_start == 452u,
           "ExactResidentTail overshoot with kv_len=2500 sets valid_start=2500-2048=452");

    // 4. ExactResidentTail overshoot >= 2048 (full ring wrap-around): invalidated cleanly.
    const auto r_wrap = resolve_dflash_prefix_kv_meta(
        PrefixMatchKind::ExactResidentTail, 900u, DFlashKvMeta{2948u, 0u});
    expect(r_wrap.kv_len == 900u && r_wrap.valid_start == 900u,
           "overshoot == 2048 invalidates ring cleanly");
    const auto r_wrap2 = resolve_dflash_prefix_kv_meta(
        PrefixMatchKind::ExactResidentTail, 900u, DFlashKvMeta{3500u, 0u});
    expect(r_wrap2.kv_len == 900u && r_wrap2.valid_start == 900u,
           "overshoot > 2048 invalidates ring cleanly");

    // 5. CheckpointStateHit retains warm Draft KV on both exact and intact-overshoot slots.
    const auto r_ckpt = resolve_dflash_prefix_kv_meta(
        PrefixMatchKind::CheckpointStateHit, 2112u, DFlashKvMeta{2112u, 0u});
    expect(r_ckpt.kv_len == 2112u && r_ckpt.valid_start == 64u,
           "CheckpointStateHit at 2112 keeps full 2048-token sliding window [64, 2112)");
    const auto r_ckpt_short = resolve_dflash_prefix_kv_meta(
        PrefixMatchKind::CheckpointStateHit, 1024u, DFlashKvMeta{1024u, 0u});
    expect(r_ckpt_short.kv_len == 1024u && r_ckpt_short.valid_start == 0u,
           "CheckpointStateHit at 1024 keeps [0, 1024) warm");

    // 6. Missing slot metadata, slot_kv_len < matched_tokens, AlignedPrefixHit, and Miss.
    const auto r_none = resolve_dflash_prefix_kv_meta(
        PrefixMatchKind::CheckpointStateHit, 1024u, std::nullopt);
    expect(r_none.kv_len == 1024u && r_none.valid_start == 1024u,
           "missing slot metadata falls back to cold valid_start == matched_tokens");
    const auto r_short_slot = resolve_dflash_prefix_kv_meta(
        PrefixMatchKind::ExactResidentTail, 1024u, DFlashKvMeta{900u, 0u});
    expect(r_short_slot.kv_len == 1024u && r_short_slot.valid_start == 1024u,
           "slot_kv_len < matched_tokens falls back to cold valid_start == matched_tokens");
    const auto r_aligned = resolve_dflash_prefix_kv_meta(
        PrefixMatchKind::AlignedPrefixHit, 2112u, DFlashKvMeta{2112u, 0u});
    expect(r_aligned.kv_len == 2112u && r_aligned.valid_start == 2112u,
           "AlignedPrefixHit (no resident state) starts cold");
    const auto r_miss = resolve_dflash_prefix_kv_meta(
        PrefixMatchKind::Miss, 0u, DFlashKvMeta{500u, 0u});
    expect(r_miss.kv_len == 0u && r_miss.valid_start == 0u,
           "Miss resets kv_len=0, valid_start=0");

    // 7. StateSlotId propagation across StateCopyOp keeps checkpoint slot frozen while live slot advances.
    std::unordered_map<StateSlotId, DFlashKvMeta> slot_meta;
    slot_meta[3] = DFlashKvMeta{1024u, 0u}; // checkpoint slot 3 frozen at 1024
    WritePlan wp{};
    wp.state_copy = StateCopyOp{3, 7, 1024u};
    wp.target_state_slot = 7;
    if (wp.state_copy.has_value()) {
        slot_meta[wp.state_copy->dst_slot] = slot_meta[wp.state_copy->src_slot];
    }
    slot_meta[7].kv_len = 1500u; // live slot 7 decodes further
    expect(slot_meta[3].kv_len == 1024u && slot_meta[3].valid_start == 0u,
           "checkpoint slot 3 metadata stays frozen after StateCopyOp");
    expect(slot_meta[7].kv_len == 1500u && slot_meta[7].valid_start == 0u,
           "live slot 7 inherits metadata and advances independently");
}

void test_dflash_prefill_batch_mixed_and_warm_fallback_gating() {
    // 1. 批量预填充启用条件检查。
    expect(select_dflash_prefill_batch_mode(false, 8u, 4u, 1024u, false) ==
               DFlashPrefillBatchMode::Disabled,
           "DFlash2 disabled returns Disabled");
    expect(select_dflash_prefill_batch_mode(true, 8u, 4u, 4096u, false) ==
               DFlashPrefillBatchMode::SkipDraftKv,
           "B=8 (> df_max_b=4) skips Draft KV commit -> 1.00x batched prefill");
    expect(select_dflash_prefill_batch_mode(true, 16u, 4u, 8192u, true) ==
               DFlashPrefillBatchMode::SkipDraftKv,
           "B=16 stochastic skips Draft KV commit -> 1.00x batched prefill");
    expect(select_dflash_prefill_batch_mode(true, 4u, 4u, 2048u, false) ==
               DFlashPrefillBatchMode::CaptureAndCommit,
           "B=4 greedy with total_toks=2048 uses CaptureAndCommit batched prefill");
    expect(select_dflash_prefill_batch_mode(true, 2u, 4u, 2049u, false) ==
               DFlashPrefillBatchMode::FallbackSingleSeq,
           "B<=4 with total_toks > 2048 falls back to single-seq prefill");
    expect(select_dflash_prefill_batch_mode(true, 2u, 4u, 512u, true) ==
               DFlashPrefillBatchMode::FallbackSingleSeq,
           "B<=4 with stochastic emit falls back to single-seq prefill for aux capture");
    for (size_t b : {2u, 4u, 8u, 9u}) {
        for (size_t rows : {0u, 1u, 512u, 2048u, 2049u}) {
            const auto mode = select_dflash_prefill_batch_mode(true, b, 8, rows, true, 2048, true);
            expect(mode == (b > 8 ? DFlashPrefillBatchMode::SkipDraftKv
                                : (rows > 0 && rows <= 2048
                                       ? DFlashPrefillBatchMode::CaptureAndCommit
                                       : DFlashPrefillBatchMode::FallbackSingleSeq)),
                   "stochastic capture requires both draft capacity and a full packed aux buffer");
        }
    }
    for (size_t k : {1u, 3u, 7u}) {
        RequestRng greedy(41), a(42), b(43), ref_greedy(41), ref_a(42), ref_b(43);
        DFlashDraftSampling pack;
        pack.set_lane(0, k, true, 1.0f, 0.7f, greedy);
        expect(pack.greedy && pack.temperatures[0] == 0.0f && pack.top_ps[0] == 1.0f,
               "greedy row retained within a mixed draft");
        pack.set_lane(1, k, false, 0.6f, 0.8f, a);
        pack.set_lane(7, k, false, 0.9f, 0.5f, b);
        expect(!pack.greedy && pack.temperatures[1] == 0.6f && pack.top_ps[7] == 0.5f,
               "stochastic draft has per-request sampling parameters");
        for (size_t j = 0; j < k; ++j) {
            expect(pack.uniforms[k + j] == ref_a.next_uniform() &&
                       pack.uniforms[7 * k + j] == ref_b.next_uniform(),
                   "draft sampling uses packed K stride and independent random streams");
        }
        expect(greedy.next_uniform() == ref_greedy.next_uniform() &&
                   a.next_uniform() == ref_a.next_uniform() && b.next_uniform() == ref_b.next_uniform(),
               "exactly K random draws for stochastic rows, none for greedy");
    }

    // 2. 混合批处理重新启用条件检查。
    expect(allow_mixed_batch_with_dflash(false, 1u, 4u, true),
           "mixed batch allowed when DFlash2 disabled");
    expect(allow_mixed_batch_with_dflash(true, 8u, 4u, true),
           "mixed batch allowed when B=8 > df_max_b=4");
    expect(allow_mixed_batch_with_dflash(true, 2u, 4u, false),
           "mixed batch allowed when B<=4 and no decode lane has active DFlash2 drafts");
    expect(!allow_mixed_batch_with_dflash(true, 2u, 4u, true),
           "mixed batch deferred when B<=4 and decode lanes hold active DFlash2 drafts");

    // 3. 回退逐词生成时保持草稿 KV 预热的启用条件检查。
    expect(!should_warm_dflash_fallback_decode(false, 1u, 1u, true, true),
           "warm fallback disabled when DFlash2 runtime not ready");
    expect(should_warm_dflash_fallback_decode(true, 1u, 1u, false, false),
           "B=1 bypass fallback keeps Draft KV warm");
    expect(should_warm_dflash_fallback_decode(true, 8u, 8u, false, false),
           "B=8 wave keeps Draft KV warm");
    expect(!should_warm_dflash_fallback_decode(true, 12u, 16u, false, false),
           "pure B=12 non-cached wave skips fallback commit (0 overhead)");
    expect(!should_warm_dflash_fallback_decode(true, 16u, 16u, false, false),
           "pure B=16 non-cached wave skips fallback commit (0 overhead)");
    expect(should_warm_dflash_fallback_decode(true, 12u, 16u, true, false),
           "B=12 wave with commit_to_cache commits warm Draft KV");
    expect(should_warm_dflash_fallback_decode(true, 12u, 16u, false, true),
           "B=12 wave with rem==1 commits warm Draft KV");
    expect(!should_warm_dflash_fallback_decode(true, 24u, 32u, true, true),
           "B_pad=32 (> 16 aux buf cap) safely skips fallback commit");
}

void test_dflash_decode_buffers() {
    struct Lane {
        struct { size_t max_tokens = 8; } req;
        struct { float temperature = 1.0f; int top_k = 20; } base_sampling;
        bool use_greedy = false;
        bool penalties_active = false;
        std::optional<int32_t> pending_tok = 0;
        size_t emitted = 1;
        size_t next_decode_pos = 62;
    };
    detail::DFlashDecodeBuffers<Lane> buffers;
    std::weak_ptr<Lane> completed;
    std::shared_ptr<Lane> pending;
    std::vector<ScheduledItem> decode;
    {
        auto step = buffers.begin_step();
        for (size_t i = 0; i < 8; ++i) {
            auto lane = std::make_shared<Lane>();
            lane->use_greedy = i % 2 == 0;
            if (i == 0) completed = lane;
            if (i == 1) pending = lane;
            if (i == 2) lane->penalties_active = true;
            if (i == 3) lane->base_sampling.top_k = 65;
            if (i == 4) lane->pending_tok.reset();
            if (i == 5) lane->emitted = 7;
            if (i == 6) lane->next_decode_pos = 63;
            ScheduledItem item{};
            item.request_id = i;
            step.add(item, lane, 64);
        }
        expect(buffers.greedy.items.size() == 1 && buffers.greedy.items[0].request_id == 0,
               "token zero and exactly two remaining positions are eligible");
        expect(buffers.stochastic.items.size() == 2 &&
               buffers.stochastic.items[0].request_id == 1 &&
               buffers.stochastic.items[1].request_id == 7,
               "stochastic lanes retain order");
        expect(buffers.fallback.size() == 5, "only eligible lanes enter verification");
        for (size_t i = 0; i < buffers.fallback.size(); ++i) {
            expect(buffers.fallback[i].request_id == i + 2, "AR fallback retains order");
        }
        buffers.greedy.ready = buffers.greedy.candidates;
        buffers.stochastic.ready = buffers.stochastic.candidates;
        decode.swap(buffers.fallback);
    }
    expect(completed.expired() && pending.use_count() == 1,
           "scratch releases requests without releasing pending draft ownership");
    expect(decode.size() == 5 && buffers.fallback.empty(), "fallback survives the step");
    const auto capacity = buffers.stochastic.candidates.capacity();
    struct Interrupt {};
    try {
        auto step = buffers.begin_step();
        step.add(ScheduledItem{}, pending, 64);
        buffers.stochastic.ready = buffers.stochastic.candidates;
        throw Interrupt{};
    } catch (const Interrupt&) {
    }
    for (const auto* group : {&buffers.greedy, &buffers.stochastic}) {
        expect(group->items.empty() && group->candidates.empty() && group->ready.empty(),
               "exception releases both groups");
    }
    expect(pending.use_count() == 1 && capacity >= 2 &&
           buffers.stochastic.candidates.capacity() == capacity,
           "step cleanup retains capacity only");
}

void test_dflash_stochastic_top_k_guard() {
    // Greedy is always eligible unless penalties are active.
    expect(is_dflash_sampling_eligible(true, 0.0f, -1, false),
           "greedy with top_k=-1 is eligible");
    expect(is_dflash_sampling_eligible(true, 0.0f, 100, false),
           "greedy with top_k=100 is eligible");
    expect(!is_dflash_sampling_eligible(true, 0.0f, 20, true),
           "greedy with penalties is ineligible");

    // Non-greedy temperature <= 0 (effective greedy) is eligible.
    expect(is_dflash_sampling_eligible(false, 0.0f, -1, false),
           "non-greedy temp=0 with top_k=-1 is eligible");

    // Stochastic with 1 <= top_k <= 64 is eligible.
    expect(is_dflash_sampling_eligible(false, 0.7f, 1, false),
           "stochastic top_k=1 is eligible");
    expect(is_dflash_sampling_eligible(false, 0.7f, 20, false),
           "stochastic top_k=20 is eligible");
    expect(is_dflash_sampling_eligible(false, 0.7f, 64, false),
           "stochastic top_k=64 is eligible");

    // Stochastic with top_k <= 0 or top_k > 64 MUST be guarded off (never CPU sort!).
    expect(!is_dflash_sampling_eligible(false, 0.7f, 0, false),
           "stochastic top_k=0 is guarded off DFlash2");
    expect(!is_dflash_sampling_eligible(false, 0.7f, -1, false),
           "stochastic top_k=-1 (full-vocab) is guarded off DFlash2");
    expect(!is_dflash_sampling_eligible(false, 0.7f, 65, false),
           "stochastic top_k=65 (> 64) is guarded off DFlash2");
    expect(!is_dflash_sampling_eligible(false, 1.0f, 100, false),
           "stochastic top_k=100 (> 64) is guarded off DFlash2");
    expect(!is_dflash_sampling_eligible(false, 0.7f, 20, true),
           "stochastic with penalties is ineligible");
}

void test_warm_kv_prompt_tail_snapshot_gate() {
    // 1. 线上已预热 KV 池场景（空闲页和空闲状态槽看似不足，但存在可回收空闲会话）：
    //    free_pages=8 (<< req_free_pages=18), free_state_slots=1 (< 2),
    //    reclaimable_idle_pages=1384, reclaimable_idle_state_slots=62 -> 必须允许保存快照！
    {
        SessionCapacitySnapshot warm{};
        warm.max_pages = 1393;
        warm.free_pages = 8;
        warm.active_or_pinned_pages = 1;
        warm.reclaimable_idle_pages = 1384;
        warm.max_state_slots = 64;
        warm.free_state_slots = 1;
        warm.reclaimable_idle_state_slots = 62;
        expect(can_snapshot_prompt_tail(warm, 18u),
               "warm KV pool with reclaimable idle pages/states allows prompt-tail snapshot");
    }

    // 2. Truly saturated active pool (no free AND no reclaimable headroom) -> MUST DENY.
    {
        SessionCapacitySnapshot full{};
        full.max_pages = 64;
        full.free_pages = 2;
        full.active_or_pinned_pages = 62;
        full.reclaimable_idle_pages = 0;
        full.max_state_slots = 8;
        full.free_state_slots = 1;
        full.reclaimable_idle_state_slots = 0;
        expect(!can_snapshot_prompt_tail(full, 1u),
               "pool with only 1 total available state slot denies snapshot");
        full.free_state_slots = 2;
        expect(!can_snapshot_prompt_tail(full, 5u),
               "pool with insufficient free+reclaimable pages denies snapshot");
    }

    // 3. End-to-end SessionPool warm-KV test: fill pool with idle sessions until free_pages == 0
    //    and free_state_slots == 0, then verify can_snapshot_prompt_tail() passes and fork + prepare_write
    //    succeeds by reclaiming oldest idle sessions while keeping the new prompt snapshot alive!
    {
        SessionPoolConfig pcfg{};
        pcfg.max_pages = 16;
        pcfg.max_state_slots = 8;
        pcfg.page_tokens = 32;
        pcfg.enable_resident_tail = true;
        SessionPool pool(pcfg);

        // Fill 6 idle sessions (2 pages each = 12 pages) so pool is warm.
        for (int i = 0; i < 6; ++i) {
            const SessionId sid = pool.create_session(0);
            expect(pool.prepare_write(sid, 64).has_value(), "idle fill prepare_write");
            std::vector<int32_t> toks(40, 100 + i);
            expect(pool.commit_tokens(sid, toks), "idle fill commit");
            pool.set_active(sid, false);
        }

        // Active request uses remaining 4 pages (so free_pages == 0, free_state_slots == 1).
        const SessionId active_sid = pool.create_session(0);
        pool.set_active(active_sid, true);
        expect(pool.prepare_write(active_sid, 128).has_value(), "active prepare_write");
        std::vector<int32_t> prompt(50, 777);
        expect(pool.commit_tokens(active_sid, prompt), "active commit prompt");
        const auto st = pool.stats();
        expect(st.free_pages == 0u && st.free_state_slots == 1u,
               "warm pool has 0 raw free_pages and 1 raw free_state_slot");

        const size_t req_free = prompt_tail_snapshot_required_free_pages(
            prompt.size(), 128, 4, pcfg.page_tokens);
        const SessionCapacitySnapshot cap = pool.capacity_snapshot();
        expect(can_snapshot_prompt_tail(cap, req_free),
               "can_snapshot_prompt_tail succeeds via reclaimable idle pages/states");

        const SessionId snap_sid = pool.fork_session(active_sid);
        expect(snap_sid != kInvalidSession, "prompt snapshot forked on warm pool");
        auto cow_plan = pool.prepare_write(active_sid, 128);
        expect(cow_plan.has_value(), "CoW prepare_write succeeds by reclaiming oldest idle sessions");
        expect(pool.has_session(snap_sid), "fresh prompt snapshot survives LRU eviction");
        std::string inv_err;
        expect(pool.verify_invariants(inv_err), "SessionPool invariants hold after warm-KV snapshot");
    }
}

void test_dflash_batch_b8_gdn_snapshot_and_memory_plan() {
    // 1. Constant invariant: DFlash2 verify batch cap raised to 8.
    static_assert(kEngineDFlash2MaxVerifyBatch == 8u,
                  "kEngineDFlash2MaxVerifyBatch must be 8");
    expect(kEngineDFlash2MaxVerifyBatch == 8u,
           "kEngineDFlash2MaxVerifyBatch == 8u");

    // 2. GDN verify snapshot mode parsing (env override strings).
    expect(dflash_configured_gdn_verify_mode("zero") == 2,
           "gdn verify mode 'zero' -> 2");
    expect(dflash_configured_gdn_verify_mode("2") == 2,
           "gdn verify mode '2' -> 2");
    expect(dflash_configured_gdn_verify_mode("midpoint") == 3,
           "gdn verify mode 'midpoint' -> 3");
    expect(dflash_configured_gdn_verify_mode("mid") == 3,
           "gdn verify mode 'mid' -> 3");
    expect(dflash_configured_gdn_verify_mode("3") == 3,
           "gdn verify mode '3' -> 3");
    expect(dflash_configured_gdn_verify_mode("stride2") == 1,
           "gdn verify mode 'stride2' -> 1");
    expect(dflash_configured_gdn_verify_mode("1") == 1,
           "gdn verify mode '1' -> 1");
    expect(dflash_configured_gdn_verify_mode("all") == 0,
           "gdn verify mode 'all' -> 0");
    expect(dflash_configured_gdn_verify_mode("0") == 0,
           "gdn verify mode '0' -> 0");
    expect(dflash_configured_gdn_verify_mode("") == 2,
           "gdn verify mode empty string defaults to 2 (zero-snapshot)");
    expect(dflash_configured_gdn_verify_mode("unknown") == 2,
           "gdn verify mode unknown string defaults to 2 (zero-snapshot)");

    // 3. Stride & slot count math across modes (df_max_b=8, df_draft_len=7).
    expect(dflash_gdn_ssm_snapshot_stride_for_mode(7u, 2) == 1u,
           "mode=2 stride == 1");
    expect(dflash_gdn_ssm_snapshot_stride_for_mode(7u, 3) == 2u,
           "mode=3 stride == 2");
    expect(dflash_gdn_ssm_snapshot_stride_for_mode(7u, 1) == 7u,
           "mode=1 stride == df_draft_len");
    expect(dflash_gdn_ssm_snapshot_stride_for_mode(7u, 0) == 7u,
           "mode=0 stride == df_draft_len");
    expect(dflash_gdn_ssm_snapshot_stride_for_mode(0u, 1) == 1u &&
               dflash_gdn_ssm_snapshot_stride_for_mode(0u, 0) == 1u,
           "stride clamps df_draft_len=0 to 1 for modes 0/1");

    expect(dflash_gdn_ssm_snapshot_slots_for_mode(8u, 7u, 2) == 9u,
           "mode=2 slots(8,7) == 9 (df_max_b + 1, not 57)");
    expect(dflash_gdn_ssm_snapshot_slots_for_mode(8u, 7u, 3) == 17u,
           "mode=3 slots(8,7) == 17");
    expect(dflash_gdn_ssm_snapshot_slots_for_mode(8u, 7u, 1) == 57u,
           "mode=1 slots(8,7) == 57");
    expect(dflash_gdn_ssm_snapshot_slots_for_mode(8u, 7u, 0) == 57u,
           "mode=0 slots(8,7) == 57");
    expect(dflash_gdn_ssm_snapshot_slots_for_mode(8u, 3u, 2) == 9u &&
               dflash_gdn_ssm_snapshot_slots_for_mode(8u, 3u, 3) == 17u &&
               dflash_gdn_ssm_snapshot_slots_for_mode(8u, 3u, 1) == 25u &&
               dflash_gdn_ssm_snapshot_slots_for_mode(8u, 3u, 0) == 25u,
           "slots(8,3) matches mode formulas for blk=4");
    expect(dflash_gdn_ssm_snapshot_slots_for_mode(4u, 7u, 2) == 5u &&
               dflash_gdn_ssm_snapshot_slots_for_mode(4u, 7u, 3) == 9u &&
               dflash_gdn_ssm_snapshot_slots_for_mode(4u, 7u, 1) == 29u &&
               dflash_gdn_ssm_snapshot_slots_for_mode(4u, 7u, 0) == 29u,
           "slots(4,7) matches mode formulas");
    expect(dflash_gdn_ssm_snapshot_slots_for_mode(2u, 7u, 2) == 5u &&
               dflash_gdn_ssm_snapshot_slots_for_mode(3u, 7u, 2) == 5u &&
               dflash_gdn_ssm_snapshot_slots_for_mode(2u, 3u, 2) == 5u &&
               dflash_gdn_ssm_snapshot_slots_for_mode(1u, 7u, 2) == 2u,
           "B_max in {2,3} reserves >=5 GDN SSM snapshot slots for B=1 2-branch tree dummy1");

    // 4. Pure-CPU plan_engine_memory accounting for compact GDN SSM snapshot slots.
    EngineConfig cfg{};
    cfg.dflash_model_dir = "/dummy";
    cfg.max_batch_size = 8u;
    cfg.max_resident_states = 16u;
    cfg.dflash_block_size = 8u;
    const EngineMemoryPlan plan = plan_engine_memory(cfg);

    const size_t per_slot_gdn_ssm =
        kGdnLayers * 32u * 128u * 128u * sizeof(float); // 60 MiB
    const size_t per_slot_gdn_conv =
        kGdnLayers * 8192u * 3u * sizeof(uint16_t);
    const size_t per_slot_ple = 9u * 8192u * sizeof(uint16_t);
    const size_t per_slot_raw_ring = kQsaLayers * kEngineRawTailPerLayerSlotBytes;
    const size_t per_slot_small = per_slot_gdn_conv + per_slot_ple + per_slot_raw_ring;
    expect(plan.resident_state_slot_bytes == per_slot_gdn_ssm + per_slot_small,
           "resident_state_slot_bytes == per_slot_gdn_ssm + per_slot_small");

    const char* env_gdn = std::getenv("Q4_GDN_VERIFY_MODE");
    const int active_mode = dflash_configured_gdn_verify_mode();
    if (env_gdn == nullptr || env_gdn[0] == '\0') {
        expect(active_mode == 2,
               "default dflash_configured_gdn_verify_mode() is 2 when env unset");
    }
    const size_t full_snaps = 8u * 7u + 1u; // 57
    const size_t gdn_snaps =
        dflash_gdn_ssm_snapshot_slots_for_mode(8u, 7u, active_mode);
    const size_t expected_snap_bytes =
        gdn_snaps * per_slot_gdn_ssm + full_snaps * per_slot_small;
    expect(plan.dflash_snapshot_states_bytes == expected_snap_bytes,
           "plan.dflash_snapshot_states_bytes matches compact GDN SSM + full small slots");
    if (active_mode == 2) {
        expect(plan.dflash_snapshot_states_bytes ==
                   9u * per_slot_gdn_ssm + 57u * per_slot_small,
               "mode=2 allocates exactly 9 GDN SSM + 57 small snapshot slots");
        const size_t saved_bytes =
            57u * plan.resident_state_slot_bytes - plan.dflash_snapshot_states_bytes;
        expect(saved_bytes == 48u * per_slot_gdn_ssm,
               "mode=2 saves exactly 48 * 60 MiB (2880 MiB) vs 57 full snapshot slots");
    }
    expect(plan.dflash_total_vram_bytes ==
               plan.dflash_weights_bytes + plan.dflash_kv_cache_bytes +
                   plan.dflash_workspace_bytes + plan.dflash_snapshot_states_bytes,
           "dflash_total_vram_bytes sums all DFlash2 sub-components");
}

void test_dflash_batch_b8_gating_and_meta_slab() {
    constexpr size_t kDfMaxB = 8u;

    // 1. 启用条件检查扫描：在 df_max_b = 8 时覆盖 B = 1..8（上限内）与 B = 9（超上限）。
    for (size_t b = 1u; b <= 9u; ++b) {
        const bool in_cap = (b <= kDfMaxB);

        expect(select_dflash_prefill_batch_mode(false, b, kDfMaxB, 1024u, false) ==
                   DFlashPrefillBatchMode::Disabled,
               "prefill mode Disabled when DFlash2 hw disabled for B=1..9");

        expect(select_dflash_prefill_batch_mode(true, b, kDfMaxB, 1024u, false) ==
                   (in_cap ? DFlashPrefillBatchMode::CaptureAndCommit
                           : DFlashPrefillBatchMode::SkipDraftKv),
               "prefill mode routes B=1..8 greedy <=2048 to CaptureAndCommit, B=9 to SkipDraftKv");
        expect(select_dflash_prefill_batch_mode(true, b, kDfMaxB, 2048u, false) ==
                   (in_cap ? DFlashPrefillBatchMode::CaptureAndCommit
                           : DFlashPrefillBatchMode::SkipDraftKv),
               "prefill mode boundary total_tokens=2048 across B=1..9");
        expect(select_dflash_prefill_batch_mode(true, b, kDfMaxB, 2049u, false) ==
                   (in_cap ? DFlashPrefillBatchMode::FallbackSingleSeq
                           : DFlashPrefillBatchMode::SkipDraftKv),
               "prefill mode boundary total_tokens=2049 across B=1..9");
        expect(select_dflash_prefill_batch_mode(true, b, kDfMaxB, 512u, true) ==
                   (in_cap ? DFlashPrefillBatchMode::FallbackSingleSeq
                           : DFlashPrefillBatchMode::SkipDraftKv),
               "prefill mode stochastic emit across B=1..9");

        expect(allow_mixed_batch_with_dflash(false, b, kDfMaxB, true),
               "mixed batch allowed when DFlash2 disabled for B=1..9");
        expect(allow_mixed_batch_with_dflash(true, b, kDfMaxB, false),
               "mixed batch allowed when no decode lane has drafts for B=1..9");
        expect(allow_mixed_batch_with_dflash(true, b, kDfMaxB, true) == !in_cap,
               "mixed batch deferred for B=1..8 with active drafts, allowed for B=9");

        const size_t pad_b = in_cap ? b : 16u;
        expect(!should_warm_dflash_fallback_decode(false, b, pad_b, true, true),
               "warm fallback false when DFlash2 hw disabled for B=1..9");
        expect(should_warm_dflash_fallback_decode(true, b, pad_b, false, false) == in_cap,
               "warm fallback true for B=1..8 and false for non-cached B=9 wave");
    }

    expect(should_warm_dflash_fallback_decode(true, 9u, 16u, true, false),
           "B=9 wave with commit_to_cache commits warm Draft KV");
    expect(should_warm_dflash_fallback_decode(true, 9u, 16u, false, true),
           "B=9 wave with rem==1 commits warm Draft KV");
    expect(!should_warm_dflash_fallback_decode(true, 9u, 0u, true, true),
           "sub_batch_pad_size=0 disables warm fallback");
    expect(!should_warm_dflash_fallback_decode(true, 9u, 32u, true, true),
           "sub_batch_pad_size=32 (>16) disables warm fallback");

    // 2. Q4Engine DFlash2 batch verify ABI / slab / defaults checks.
#if defined(Q4_ENGINE_WITH_CUDA)
    static_assert(alignof(Q4Engine::DFlash2BatchVerifyMetaSlab) >= 16u,
                  "DFlash2BatchVerifyMetaSlab must be at least 16-byte aligned");
    static_assert(sizeof(Q4Engine::DFlash2BatchVerifyMetaSlab) <= 4096u,
                  "DFlash2BatchVerifyMetaSlab must fit in <= 4096 bytes");
    static_assert(std::is_trivially_copyable_v<Q4Engine::DFlash2BatchVerifyMetaSlab>,
                  "DFlash2BatchVerifyMetaSlab must be trivially copyable for single H2D memcpy");
    expect(alignof(Q4Engine::DFlash2BatchVerifyMetaSlab) >= 16u,
           "alignof(DFlash2BatchVerifyMetaSlab) >= 16");
    expect(sizeof(Q4Engine::DFlash2BatchVerifyMetaSlab) <= 4096u,
           "sizeof(DFlash2BatchVerifyMetaSlab) <= 4096");

    const Q4Engine::DFlash2BatchLaneInput lane{};
    expect(lane.device_draft_lane == -1,
           "DFlash2BatchLaneInput{}.device_draft_lane == -1");
    expect(lane.block_table_dirty == true,
           "DFlash2BatchLaneInput{}.block_table_dirty == true");
    expect(lane.state_slot == kInvalidStateSlot,
           "DFlash2BatchLaneInput{}.state_slot == kInvalidStateSlot");
    expect(lane.top_k == -1 && lane.top_p == 1.0f,
           "DFlash2BatchLaneInput{} default top_k/top_p");

    const Q4Engine::DFlash2BatchVerifyInputs vin{};
    expect(vin.device_draft_stride == 0,
           "DFlash2BatchVerifyInputs{}.device_draft_stride == 0");
    expect(vin.block_size == static_cast<int>(kEngineDFlash2MaxBlockSize) &&
               !vin.launch_next_draft,
           "DFlash2BatchVerifyInputs{} default block_size/launch_next_draft");

    const Q4Engine::DFlash2VerifyBatchResult vres{};
    expect(vres.batch_size == 0 && vres.bucket_batch_size == 0,
           "DFlash2VerifyBatchResult{} default batch_size/bucket_batch_size");
    expect(vres.lanes.size() == 8u,
           "DFlash2VerifyBatchResult{}.lanes.size() == 8u");
#endif
}
void test_dflash_proposal_grid() {
    // Equal mass on three IDs, with the remaining candidates masked by
    // underflow. The nearest binary32 values for three thirds do not sum to 1.
    constexpr size_t k = kEngineDFlash2SelectorTopK;
    std::array<int32_t, k> ids{};
    std::array<float, k> scores{};
    std::array<uint16_t, k> codebook{};
    for (size_t i = 0; i < k; ++i) {
        ids[i] = static_cast<int32_t>(i);
        scores[i] = i < 3 ? 0.0f : -1000.0f;
    }
    constexpr double edge = 5592405 * 0x1p-24;
    constexpr double last = 1.0 - 0x1p-53;
    constexpr std::array<double, 6> draws{
        0.0, edge - 0x1p-53, edge, 1.0 - edge - 0x1p-53, 1.0 - edge, last};
    const std::array<uint16_t, 1> hp{};
    const std::array<float, 8> logits{};
    const std::array<int32_t, 8> targets{0, 1, 2, 3, 0, 1, 2, 3};
    const std::array<double, 2> bonus{};
    double first_mass = 0.0;
    for (size_t i = 0; i < draws.size(); ++i) {
        const std::array<double, 1> u{draws[i]}, ub{last};
        std::array<int32_t, 1> a{}, b{}, lin{};
        std::array<float, k> qa{}, qb{}, qlin{};
        dflash2_candidate_selector_cpu(hp, ids, scores, codebook, codebook, 0, 1,
            false, 1.0f, u, lin, qlin, k, 1, k);
        dflash2_candidate_selector_tree2_cpu(hp, ids, scores, codebook, codebook, 0, 1,
            false, 1.0f, u, ub, a, b, qa, qb, k, 1, k);
        expect(lin == a && qlin == qa && a[0] == static_cast<int32_t>(i / 2),
               "selector intervals include the left boundary only");
        expect(qa[0] == edge && qa[1] == 1.0 - 2.0 * edge && qa[2] == edge,
               "three equal scores use exact adjacent CDF differences");
        expect(a[0] != b[0] && qb[a[0]] == 0.0f && qb[b[0]] > 0.0f,
               "tree B draws from a separate conditional CDF");
        for (const auto* row : {&qa, &qb}) {
            double total = 0.0;
            for (float p : *row) {
                expect(p >= 0 && p <= 1 && std::floor(p * 0x1p24) == p * 0x1p24,
                       "every draft interval is an exact multiple of 2^-24");
                total += p;
            }
            expect(total == 1.0, "FP32 proposal covers every RNG grid point exactly once");
        }
        // K=1, p = (1/4,1/4,1/4,1/4). Rejection can only emit ID 3.
        // The second target row also contains IDs 0..3 and may repeat ID 0.
        const std::array<double, 1> coin{i % 2 ? last : 0.0};
        const auto r = dflash2_verify_tree_2branch_stochastic_cpu(
            logits, targets, logits, targets, a, b, ids, qa, qb, 1.0f, 4, 1.0f,
            coin, ub, bonus, 4);
        expect(r.committed_tokens[0] == (i % 2 ? 3 : a[0]), "root acceptance or residual");
        if (i == 0) expect(r.committed_tokens[1] == 0, "bonus may repeat accepted token");
        if (i % 2 == 0) {
            const double q = qa[a[0]];
            const double n_accept = std::ceil((0.25 / q) * 0x1p53);
            const double mass = q * (n_accept * 0x1p-53);
            expect(std::fabs(mass - 0.25) <= 0x1p-53, "K=1 accepted mass on the 53-bit grid");
            first_mass += mass;
        }
    }
    expect(std::fabs(1.0 - first_mass - 0.25) <= 0x1p-52, "K=1 residual mass");
}

void test_dflash_target_topk_row() {
    std::array<float, 64> vals{};
    std::array<int32_t, 64> ids{};
    for (int i = 0; i < 64; ++i) ids[i] = i + 1;
    double p[64]{};
    int32_t tokens[64]{};
    auto row = [&](size_t k, float temperature, float top_p) {
        return dflash_target_topk_row_cpu({vals.data(), k}, {ids.data(), k},
                                         temperature, top_p, p, tokens);
    };
    expect(row(64, 0.0f, 1.0f) == 1 && tokens[0] == 1 && p[0] == 1.0,
           "mixed zero-temperature row keeps exactly the first token");
    expect(row(5, 1.0f, 0.8f) == 5 && p[4] == 0.2,
           "float 0.8 times five exceeds four at the AR FP64 cutoff");
    expect(row(5, 1.0f, std::nextafter(0.8f, 0.0f)) == 4 && p[3] == 0.25,
           "one ULP below 0.8 keeps four equally likely tokens");
    for (size_t k : {1u, 2u, 16u, 20u, 31u, 32u, 33u, 34u, 63u, 64u}) {
        const int expected = static_cast<int>((k + 1) / 2);
        expect(row(k, 0.7f, 0.5f) == expected && p[expected - 1] == 1.0 / expected &&
                   tokens[expected - 1] == expected,
               "uniform top-p cutoff preserves rank for both scan widths");
    }
    vals[1] = -0.005f;
    expect(row(2, 0.001f, 1.0f) == 2 && std::fabs(p[1] - 1.0 / (1.0 + std::exp(0.5))) < 1e-15,
           "AR applies a 0.01 floor to positive temperatures");
    vals[0] = vals[1] = std::numeric_limits<float>::infinity();
    expect(row(64, 1.0f, 1.0f) == 2 && p[0] == 0.5 && p[1] == 0.5,
           "infinite maxima divide the mass equally");
    vals.fill(-std::numeric_limits<float>::infinity());
    expect(row(64, 1.0f, 0.9f) == 1 && tokens[0] == 0 && p[0] == 1.0,
           "fully masked target row falls back to token zero");
}

void test_dflash2_tree_verify_lossless_and_env() {
    // The routing decision for a stochastic proposal must not depend on
    // the sampled branch. Preserve explicit linear and forced-tree modes.
    for (int mode = 0; mode <= 3; ++mode) {
        expect(dflash_verification_mode(mode, false) == mode,
               "greedy verification preserves all routing options");
        expect(dflash_verification_mode(mode, true) == (mode == 3 ? 1 : mode),
               "stochastic verification selects the route before sampling");
    }
    // 1. Q4_DFLASH_TREE env parsing
    expect(parse_dflash_tree_mode(nullptr) == 1, "Q4_DFLASH_TREE unset defaults to 1 (adaptive)");
    expect(parse_dflash_tree_mode("") == 1, "Q4_DFLASH_TREE empty defaults to 1");
    expect(parse_dflash_tree_mode("0") == 0, "Q4_DFLASH_TREE=0 disables tree");
    expect(parse_dflash_tree_mode("off") == 0, "Q4_DFLASH_TREE=off disables tree");
    expect(parse_dflash_tree_mode("false") == 0, "Q4_DFLASH_TREE=false disables tree");
    expect(parse_dflash_tree_mode("1") == 1, "Q4_DFLASH_TREE=1 enables adaptive tree");
    expect(parse_dflash_tree_mode("auto") == 1, "Q4_DFLASH_TREE=auto enables adaptive tree");
    expect(parse_dflash_tree_mode("2") == 2, "Q4_DFLASH_TREE=2 forces tree");
    expect(parse_dflash_tree_mode("force") == 2, "Q4_DFLASH_TREE=force forces tree");
    expect(parse_dflash_tree_mode("always") == 2, "Q4_DFLASH_TREE=always forces tree");
    expect(parse_dflash_tree_mode("3") == 3, "Q4_DFLASH_TREE=3 enables 3-way dynamic router");
    expect(parse_dflash_tree_mode("router") == 3, "Q4_DFLASH_TREE=router enables 3-way dynamic router");
    expect(parse_dflash_tree_mode("router3") == 3, "Q4_DFLASH_TREE=router3 enables 3-way dynamic router");
    expect(parse_dflash_tree_mode("dynamic") == 3, "Q4_DFLASH_TREE=dynamic enables 3-way dynamic router");

    // 2. 贪心双分支树形校验器：在所有分支结果下与普通逐词贪心生成结果完全一致。
    {
        const std::array<int32_t, 3> da = {10, 20, 30};
        const std::array<int32_t, 3> db = {11, 21, 31};

        // Branch A full accept (3/3 + bonus 40)
        {
            const std::array<int32_t, 4> ta = {10, 20, 30, 40};
            const std::array<int32_t, 4> tb = {10, 99, 98, 97};
            const auto r = dflash2_verify_tree_2branch_greedy_cpu(da, db, ta, tb);
            expect(r.winning_branch == 0 && r.accepted == 3 && r.needs_rollback == 0 &&
                       r.emitted_token == 40 && r.committed_tokens[0] == 10 &&
                       r.committed_tokens[1] == 20 && r.committed_tokens[2] == 30 &&
                       r.committed_tokens[3] == 40,
                   "tree greedy: Branch A full accept");
        }
        // Branch B wins at step 0, accepts 2/3 + corrected 55 (Branch A missed step 0!)
        {
            const std::array<int32_t, 4> ta = {11, 99, 98, 97};
            const std::array<int32_t, 4> tb = {11, 21, 55, 96};
            const auto r = dflash2_verify_tree_2branch_greedy_cpu(da, db, ta, tb);
            expect(r.winning_branch == 1 && r.accepted == 2 && r.needs_rollback == 1 &&
                       r.emitted_token == 55 && r.committed_tokens[0] == 11 &&
                       r.committed_tokens[1] == 21 && r.committed_tokens[2] == 55,
                   "tree greedy: Branch B partial accept");
        }
        // Branch B full accept (3/3 + bonus 77)
        {
            const std::array<int32_t, 4> ta = {11, 88, 87, 86};
            const std::array<int32_t, 4> tb = {11, 21, 31, 77};
            const auto r = dflash2_verify_tree_2branch_greedy_cpu(da, db, ta, tb);
            expect(r.winning_branch == 1 && r.accepted == 3 && r.needs_rollback == 0 &&
                       r.emitted_token == 77 && r.committed_tokens[0] == 11 &&
                       r.committed_tokens[1] == 21 && r.committed_tokens[2] == 31 &&
                       r.committed_tokens[3] == 77,
                   "tree greedy: Branch B full accept");
        }
        // A and B can share any number of verified tokens. Poison the
        // unchosen suffix to catch switching lanes after a divergence.
        {
            const std::array<int32_t, 3> late = {10, 20, 31};
            const std::array<int32_t, 4> ta = {10, 20, 31, 99};
            const std::array<int32_t, 4> tb = {10, 20, 31, 44};
            const auto r = dflash2_verify_tree_2branch_greedy_cpu(da, late, ta, tb);
            expect(r.winning_branch == 1 && r.accepted == 3 &&
                       r.committed_tokens[2] == 31 && r.emitted_token == 44,
                   "shared prefix permits a final-slot split and branch B bonus");
            const auto same = dflash2_verify_tree_2branch_greedy_cpu(da, da, ta, ta);
            expect(same.winning_branch == 0 && same.accepted == 2 && same.emitted_token == 31,
                   "identical drafts use the root lane for correction");
            const auto wrong = dflash2_verify_tree_2branch_greedy_cpu(da, db, ta, tb);
            expect(wrong.winning_branch == 0 && wrong.accepted == 2 && wrong.emitted_token == 31,
                   "a matching suffix cannot revive a rejected root");
            const int32_t mid[] = {10, 21, 31};
            const int32_t rows[] = {10, 10, 21, 21, 31, 55, 88, 77};
            const auto m = match_dflash_greedy_tree(da.data(), mid, 3, rows, rows + 1, 2);
            expect(m.branch == 1 && m.accepted == 2 && m.emitted == 55,
                   "step-major target reads branch B after a shared token");
        }
        // Both branches miss at step 0 -> corrected token 66, win=0, acc=0
        {
            const std::array<int32_t, 4> ta = {66, 88, 87, 86};
            const std::array<int32_t, 4> tb = {66, 78, 77, 76};
            const auto r = dflash2_verify_tree_2branch_greedy_cpu(da, db, ta, tb);
            expect(r.winning_branch == 0 && r.accepted == 0 && r.needs_rollback == 1 &&
                       r.emitted_token == 66 && r.committed_tokens[0] == 66,
                   "tree greedy: both miss emits target root argmax");
        }
    }

    // 3. Stochastic 2-branch tree verifier: Monte Carlo exact distribution losslessness proof!
    //    Small 4-token vocab {0, 1, 2, 3} with high-entropy prose-like root distribution p_0
    //    and state-dependent transitions p_1(. | x0), p_2(. | x0, x1).
    {
        constexpr int kV = 4;
        constexpr int kK = 3;
        constexpr int kSteps = 4;
        constexpr int kMax = 4;
        const std::array<double, kV> p0 = {0.32, 0.28, 0.24, 0.16};
        // Conditional target p1(x1 | x0)
        const std::array<std::array<double, kV>, kV> p1 = {{
            {{0.10, 0.45, 0.30, 0.15}},
            {{0.40, 0.15, 0.25, 0.20}},
            {{0.25, 0.35, 0.10, 0.30}},
            {{0.30, 0.20, 0.40, 0.10}},
        }};
        // Imperfect draft proposals q0, q1(. | x0), q2(. | x1) (deliberately mismatched from target!)
        const std::array<double, kV> q0 = {0.42, 0.22, 0.21, 0.15};
        const std::array<std::array<double, kV>, kV> q1 = {{
            {{0.20, 0.35, 0.30, 0.15}},
            {{0.30, 0.25, 0.25, 0.20}},
            {{0.20, 0.40, 0.20, 0.20}},
            {{0.25, 0.25, 0.35, 0.15}},
        }};

        auto probs_to_logits = [](const std::array<double, kV>& probs,
                                  float* out_vals, int32_t* out_ids) {
            std::array<int32_t, kV> ord = {0, 1, 2, 3};
            std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
                return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)];
            });
            for (int i = 0; i < kV; ++i) {
                out_ids[i] = ord[static_cast<size_t>(i)];
                out_vals[i] = static_cast<float>(std::log(probs[static_cast<size_t>(ord[static_cast<size_t>(i)])]));
            }
        };

        auto sample_cat = [](const std::array<double, kV>& p, double u) -> int32_t {
            double cdf = 0.0;
            for (int i = 0; i < kV; ++i) {
                cdf += p[static_cast<size_t>(i)];
                if (u < cdf) return i;
            }
            return kV - 1;
        };

        std::mt19937_64 rng(20261225ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        constexpr int kTrials = 160000;
        std::array<int64_t, kV> x0_counts{};
        std::array<std::array<int64_t, kV>, kV> x01_counts{};
        int64_t step0_a_acc = 0;
        int64_t step0_b_acc = 0;
        int64_t total_acc = 0;

        std::array<float, kSteps * kMax> vals_a{}, vals_b{};
        std::array<int32_t, kSteps * kMax> ids_a{}, ids_b{};
        std::array<int32_t, kK * kEngineDFlash2SelectorTopK> cand_ids{};
        std::array<float, kK * kEngineDFlash2SelectorTopK> dp_a{}, dp_b{};
        for (int e = 0; e < kK; ++e) {
            for (size_t c = 0; c < kEngineDFlash2SelectorTopK; ++c) {
                cand_ids[static_cast<size_t>(e) * kEngineDFlash2SelectorTopK + c] =
                    (c < static_cast<size_t>(kV)) ? static_cast<int32_t>(c) : -1;
            }
        }
        probs_to_logits(p0, vals_a.data(), ids_a.data());
        probs_to_logits(p0, vals_b.data(), ids_b.data());

        for (int tr = 0; tr < kTrials; ++tr) {
            // Draft Branch A step 0 from q0, Branch B step 0 WITHOUT replacement from q0 \ {a0}!
            const int32_t a0 = sample_cat(q0, u01(rng));
            std::array<double, kV> qb0 = q0;
            qb0[static_cast<size_t>(a0)] = 0.0;
            const double rem = 1.0 - q0[static_cast<size_t>(a0)];
            for (double& v : qb0) v /= rem;
            const int32_t b0 = sample_cat(qb0, u01(rng));

            const int32_t a1 = sample_cat(q1[static_cast<size_t>(a0)], u01(rng));
            const int32_t b1 = sample_cat(q1[static_cast<size_t>(b0)], u01(rng));
            const int32_t a2 = sample_cat(q1[static_cast<size_t>(a1)], u01(rng));
            const int32_t b2 = sample_cat(q1[static_cast<size_t>(b1)], u01(rng));
            const std::array<int32_t, kK> da = {a0, a1, a2};
            const std::array<int32_t, kK> db = {b0, b1, b2};

            for (int c = 0; c < kV; ++c) {
                dp_a[static_cast<size_t>(c)] = static_cast<float>(q0[static_cast<size_t>(c)]);
                dp_b[static_cast<size_t>(c)] = static_cast<float>(qb0[static_cast<size_t>(c)]);
                dp_a[kEngineDFlash2SelectorTopK + static_cast<size_t>(c)] =
                    static_cast<float>(q1[static_cast<size_t>(a0)][static_cast<size_t>(c)]);
                dp_b[kEngineDFlash2SelectorTopK + static_cast<size_t>(c)] =
                    static_cast<float>(q1[static_cast<size_t>(b0)][static_cast<size_t>(c)]);
                dp_a[2u * kEngineDFlash2SelectorTopK + static_cast<size_t>(c)] =
                    static_cast<float>(q1[static_cast<size_t>(a1)][static_cast<size_t>(c)]);
                dp_b[2u * kEngineDFlash2SelectorTopK + static_cast<size_t>(c)] =
                    static_cast<float>(q1[static_cast<size_t>(b1)][static_cast<size_t>(c)]);
            }

            probs_to_logits(p1[static_cast<size_t>(a0)], vals_a.data() + kMax, ids_a.data() + kMax);
            probs_to_logits(p1[static_cast<size_t>(b0)], vals_b.data() + kMax, ids_b.data() + kMax);
            probs_to_logits(p1[static_cast<size_t>(a1)], vals_a.data() + 2 * kMax, ids_a.data() + 2 * kMax);
            probs_to_logits(p1[static_cast<size_t>(b1)], vals_b.data() + 2 * kMax, ids_b.data() + 2 * kMax);
            probs_to_logits(p1[static_cast<size_t>(a2)], vals_a.data() + 3 * kMax, ids_a.data() + 3 * kMax);
            probs_to_logits(p1[static_cast<size_t>(b2)], vals_b.data() + 3 * kMax, ids_b.data() + 3 * kMax);

            const std::array<double, kK> uaa = {u01(rng), u01(rng), u01(rng)};
            const std::array<double, kK> uab = {u01(rng), u01(rng), u01(rng)};
            const std::array<double, kSteps> us = {u01(rng), u01(rng), u01(rng), u01(rng)};

            const auto res = dflash2_verify_tree_2branch_stochastic_cpu(
                vals_a, ids_a, vals_b, ids_b, da, db, cand_ids, dp_a, dp_b,
                /*temperature=*/1.0f, /*top_k=*/kV, /*top_p=*/1.0f,
                uaa, uab, us, kMax);

            const int32_t x0 = res.committed_tokens[0];
            ++x0_counts[static_cast<size_t>(x0)];
            total_acc += res.accepted;
            if (res.accepted >= 1) {
                if (res.winning_branch == 0) ++step0_a_acc;
                else ++step0_b_acc;
                // Token x1 is directly emitted by step-1 (either accepted draft or residual/bonus)!
                const int32_t x1 = res.committed_tokens[1];
                ++x01_counts[static_cast<size_t>(x0)][static_cast<size_t>(x1)];
            } else {
                // 第 0 步被拒时，从普通逐词生成的精确分布 p1(. | x0) 采样下一词，以校验完整两步联合分布。
                const int32_t x1 = sample_cat(p1[static_cast<size_t>(x0)], u01(rng));
                ++x01_counts[static_cast<size_t>(x0)][static_cast<size_t>(x1)];
            }
        }

        // Check step-0 marginal L_inf error < 0.005 (standard error ~ 0.0012 at 160k trials)
        for (int i = 0; i < kV; ++i) {
            const double emp = static_cast<double>(x0_counts[static_cast<size_t>(i)]) / kTrials;
            expect(std::fabs(emp - p0[static_cast<size_t>(i)]) < 0.005,
                   "stochastic tree verify preserves exact step-0 target marginal");
        }
        // Check 2-step joint P(x0, x1) L_inf error < 0.005 across all 16 pairs!
        for (int i = 0; i < kV; ++i) {
            for (int j = 0; j < kV; ++j) {
                const double emp =
                    static_cast<double>(x01_counts[static_cast<size_t>(i)][static_cast<size_t>(j)]) / kTrials;
                const double exact = p0[static_cast<size_t>(i)] * p1[static_cast<size_t>(i)][static_cast<size_t>(j)];
                expect(std::fabs(emp - exact) < 0.005,
                       "stochastic tree verify preserves exact 2-step joint target distribution");
            }
        }
        // Verify Branch B actually contributes meaningful step-0 saves!
        expect(step0_b_acc > kTrials / 25,
               "stochastic 2-branch tree Branch B rescues significant step-0 rejections");
        expect(step0_a_acc + step0_b_acc > step0_a_acc + 5000,
               "2-branch tree strictly boosts step-0 hit rate over single chain");
        expect(total_acc > 0, "stochastic tree accepts drafts");
    }
}

void test_dflash_ragged_lane_block_size_selection() {
    // Helper to build a controller in a specific steady state.
    auto make_high_al = [](int cfg_blk, int acc) {
        DFlashAdaptiveController c(cfg_blk);
        for (int i = 0; i < 6; ++i) {
            c.on_verify(acc, cfg_blk - 1, static_cast<float>(acc));
        }
        return c;
    };
    auto make_bypass = [](int cfg_blk) {
        DFlashAdaptiveController c(cfg_blk);
        // Drive ewma_accepted < 0.05 (truly 0%-accept lane -> stays blk=1 even when co-scheduled).
        for (int i = 0; i < 10; ++i) {
            c.on_verify(0, 3, 0.0f);
        }
        expect(c.in_bypass() && c.active_block_size() == 0 && c.ewma_accepted() < 0.05f,
               "helper builds truly 0%-accept bypassed controller");
        return c;
    };

    // 1. mixed_B4: count=8, code=8, en=bypass, zh=bypass -> {8, 8, 1, 1}, total=18!
    DFlashAdaptiveController c_count = make_high_al(8, 7);
    DFlashAdaptiveController c_code = make_high_al(8, 5);
    DFlashAdaptiveController c_en = make_bypass(8);
    DFlashAdaptiveController c_zh = make_bypass(8);
    {
        const std::array<const DFlashAdaptiveController*, 4> lanes = {
            &c_count, &c_code, &c_en, &c_zh};
        const RaggedBatchPlan plan =
            DFlashAdaptiveController::select_ragged_lane_block_sizes(8, lanes);
        expect(!plan.all_bypass && !plan.is_uniform && plan.uniform_blk == 0,
               "mixed_B4 is neither all_bypass nor uniform");
        expect(plan.total_tokens == 18, "mixed_B4 total_tokens == 18");
        expect(plan.lane_blk[0] == 8 && plan.lane_blk[1] == 8 &&
                   plan.lane_blk[2] == 1 && plan.lane_blk[3] == 1,
               "mixed_B4 lane_blk == {8, 8, 1, 1}");
    }

    // 2. en probing (12 bypass steps -> blk=4 probe): {8, 8, 4, 1}, total=21!
    {
        DFlashAdaptiveController c_en_probe = c_en;
        for (int i = 0; i < 12; ++i) c_en_probe.on_bypass_step();
        expect(c_en_probe.is_probing() && c_en_probe.active_block_size() == 4,
               "en arms blk=4 probe after 12 bypass steps");
        const std::array<const DFlashAdaptiveController*, 4> lanes = {
            &c_count, &c_code, &c_en_probe, &c_zh};
        const RaggedBatchPlan plan =
            DFlashAdaptiveController::select_ragged_lane_block_sizes(8, lanes);
        expect(!plan.all_bypass && !plan.is_uniform,
               "en probing mixed_B4 is ragged");
        expect(plan.total_tokens == 21, "en probing total_tokens == 21");
        expect(plan.lane_blk[0] == 8 && plan.lane_blk[1] == 8 &&
                   plan.lane_blk[2] == 4 && plan.lane_blk[3] == 1,
               "en probing lane_blk == {8, 8, 4, 1}");
    }

    // 3. All 4 in bypass -> all_bypass == true!
    {
        const std::array<const DFlashAdaptiveController*, 4> lanes = {
            &c_en, &c_zh, &c_en, &c_zh};
        const RaggedBatchPlan plan =
            DFlashAdaptiveController::select_ragged_lane_block_sizes(8, lanes);
        expect(plan.all_bypass && !plan.is_uniform && plan.uniform_blk == 0,
               "all 4 in bypass sets all_bypass == true");
        expect(plan.lane_blk[0] == 1 && plan.lane_blk[1] == 1 &&
                   plan.lane_blk[2] == 1 && plan.lane_blk[3] == 1,
               "all 4 in bypass maps all lane_blk to 1");
    }

    // 4. Homogeneous high-AL B=2 ({8, 8}) -> is_uniform == true, uniform_blk == 8, total == 16!
    {
        const std::array<const DFlashAdaptiveController*, 2> lanes = {&c_count, &c_code};
        const RaggedBatchPlan plan =
            DFlashAdaptiveController::select_ragged_lane_block_sizes(8, lanes);
        expect(!plan.all_bypass && plan.is_uniform && plan.uniform_blk == 8 &&
                   plan.total_tokens == 16,
               "homogeneous high-AL B=2 returns is_uniform=true, uniform_blk=8, total=16");
        expect(plan.lane_blk[0] == 8 && plan.lane_blk[1] == 8,
               "homogeneous high-AL B=2 lane_blk == {8, 8}");
    }

    // 5. B=8 budget cap (max_total_tokens = 32):
    // 5a) 8 lanes all wanting 8 (sum=64) trims cleanly down to {4,4,4,4,4,4,4,4} (sum=32).
    {
        const std::array<const DFlashAdaptiveController*, 8> lanes = {
            &c_count, &c_count, &c_count, &c_count,
            &c_code, &c_code, &c_code, &c_code};
        const RaggedBatchPlan plan =
            DFlashAdaptiveController::select_ragged_lane_block_sizes(8, lanes, 32);
        expect(!plan.all_bypass && plan.is_uniform && plan.uniform_blk == 4 &&
                   plan.total_tokens == 32,
               "B=8 all wanting 8 trims cleanly to uniform {4 x 8} with total_tokens == 32");
        for (size_t i = 0; i < 8u; ++i) {
            expect(plan.lane_blk[i] == 4, "B=8 trimmed lane_blk[i] == 4");
        }
    }
    // 5b) Mixed B=8 (4x8 + 4x1 = 36) trims lowest-AL 8 -> 4 so sum == 32!
    {
        DFlashAdaptiveController c_hi_a = make_high_al(8, 7); // highest AL
        DFlashAdaptiveController c_hi_b = make_high_al(8, 6);
        DFlashAdaptiveController c_hi_c = make_high_al(8, 5);
        DFlashAdaptiveController c_hi_low = make_high_al(8, 3); // lowest AL among blk=8 lanes
        expect(c_hi_low.active_block_size() == 8 && c_hi_low.rolling_al() < c_hi_c.rolling_al(),
               "lowest-AL blk=8 lane stays at blk=8 with strictly lower rolling_al()");
        const std::array<const DFlashAdaptiveController*, 8> lanes = {
            &c_hi_a, &c_hi_b, &c_hi_c, &c_hi_low,
            &c_en, &c_zh, &c_en, &c_zh};
        const RaggedBatchPlan plan =
            DFlashAdaptiveController::select_ragged_lane_block_sizes(8, lanes, 32);
        expect(!plan.all_bypass && !plan.is_uniform && plan.total_tokens == 32,
               "mixed B=8 (4x8 + 4x1) trims to total_tokens == 32");
        expect(plan.lane_blk[0] == 8 && plan.lane_blk[1] == 8 &&
                   plan.lane_blk[2] == 8 && plan.lane_blk[3] == 4 &&
                   plan.lane_blk[4] == 1 && plan.lane_blk[5] == 1 &&
                   plan.lane_blk[6] == 1 && plan.lane_blk[7] == 1,
               "mixed B=8 trims lowest-AL lane 3 from 8 -> 4 ({8,8,8,4,1,1,1,1})");
    }
    // 5c) Tight budget demotes 4 -> 2 after all 8s are demoted to 4.
    {
        DFlashAdaptiveController c_med_hi = make_high_al(4, 3);
        DFlashAdaptiveController c_med_lo = make_high_al(4, 1);
        const std::array<const DFlashAdaptiveController*, 4> lanes = {
            &c_med_hi, &c_med_lo, &c_med_hi, &c_med_lo};
        const RaggedBatchPlan plan =
            DFlashAdaptiveController::select_ragged_lane_block_sizes(4, lanes, 12);
        expect(!plan.all_bypass && !plan.is_uniform && plan.total_tokens == 12,
               "tight budget demotes lowest-AL blk=4 lanes to blk=2");
        expect(plan.lane_blk[0] == 4 && plan.lane_blk[1] == 2 &&
                   plan.lane_blk[2] == 4 && plan.lane_blk[3] == 2,
               "tight budget produces {4, 2, 4, 2}");
    }
    // 5d) Empty / disabled cfg_blk returns all_bypass.
    {
        const RaggedBatchPlan empty_plan =
            DFlashAdaptiveController::select_ragged_lane_block_sizes(8, {});
        expect(empty_plan.all_bypass && empty_plan.total_tokens == 0,
               "empty lanes returns all_bypass");
        const std::array<const DFlashAdaptiveController*, 2> lanes = {&c_count, &c_code};
        const RaggedBatchPlan dis_plan =
            DFlashAdaptiveController::select_ragged_lane_block_sizes(1, lanes);
        expect(dis_plan.all_bypass, "cfg_blk < 2 returns all_bypass");
    }

    // 5e) 协同调度顺带投机（其他请求正在投机时，ewma >= 0.05 的旁路请求顺带按 blk=4 参与，避免拖尾饿死；
    //     全部处于旁路时保持普通逐词生成）。
    {
        DFlashAdaptiveController c_en_mod(8);
        c_en_mod.on_verify(1, 7, 0.4f);
        c_en_mod.on_verify(0, 7, 0.4f);
        c_en_mod.on_verify(0, 3, 0.4f);
        c_en_mod.on_verify(0, 3, 0.4f);
        c_en_mod.on_verify(0, 3, 0.4f); // ewma ~ 0.294 < 0.45 -> bypass at B=1, hitchhike blk=4 when co-scheduled
        expect(c_en_mod.in_bypass() && c_en_mod.ewma_accepted() >= 0.05f,
               "moderate-ewma lane is bypassed standalone with ewma >= 0.05");
        const std::array<const DFlashAdaptiveController*, 4> lanes = {
            &c_count, &c_code, &c_en_mod, &c_zh};
        const RaggedBatchPlan plan =
            DFlashAdaptiveController::select_ragged_lane_block_sizes(8, lanes, 32);
        expect(!plan.all_bypass && !plan.is_uniform && plan.total_tokens == 21,
               "co-scheduled moderate-ewma lane hitchhikes at blk=4 ({8,8,4,1}, M=21)");
        expect(plan.lane_blk[0] == 8 && plan.lane_blk[1] == 8 &&
                   plan.lane_blk[2] == 4 && plan.lane_blk[3] == 1,
               "co-scheduled hitchhike produces {8, 8, 4, 1}");
        const std::array<const DFlashAdaptiveController*, 2> only_bypass = {&c_en_mod, &c_zh};
        const RaggedBatchPlan all_bp =
            DFlashAdaptiveController::select_ragged_lane_block_sizes(8, only_bypass, 32);
        expect(all_bp.all_bypass, "all-bypass batch still routes to AR even with moderate ewma");
        // Stochastic tight-cap B=8 (max_total_tokens=16) demotes cleanly to uniform {2 x 8} (M=16).
        const std::array<const DFlashAdaptiveController*, 8> b8_lanes = {
            &c_count, &c_count, &c_code, &c_code,
            &c_en_mod, &c_en_mod, &c_en_mod, &c_en_mod};
        const RaggedBatchPlan b8_stoch =
            DFlashAdaptiveController::select_ragged_lane_block_sizes(8, b8_lanes, 16);
        expect(!b8_stoch.all_bypass && b8_stoch.is_uniform && b8_stoch.uniform_blk == 2 &&
                   b8_stoch.total_tokens == 16,
               "B=8 with max_total_tokens=16 demotes cleanly to uniform {2 x 8} (M=16)");
    }

    // 6. Ragged ABI defaults & slab size check.
#if defined(Q4_ENGINE_WITH_CUDA)
    const Q4Engine::DFlash2BatchLaneInput lane{};
    expect(lane.block_size == 0,
           "DFlash2BatchLaneInput{}.block_size == 0");
    static_assert(sizeof(Q4Engine::DFlash2BatchVerifyMetaSlab) <= 4096u,
                  "sizeof(DFlash2BatchVerifyMetaSlab) must be <= 4096");
    expect(sizeof(Q4Engine::DFlash2BatchVerifyMetaSlab) <= 4096u,
           "sizeof(DFlash2BatchVerifyMetaSlab) <= 4096");
#endif
}

void test_can_fold_mixed_n1_to_decode_graph() {
    MixedFoldN1PolicyInput base{};
    base.enabled = true;
    base.enable_cuda_graphs = true;
    base.mtp_enabled = false;
    base.cache_packed_hidden_needed = false;
    base.unify_mixed_temp = true;
    base.any_greedy = true;
    base.any_stochastic = false;
    base.num_decode_seqs = 3;
    base.num_prefill_seqs = 1;
    base.all_prefill_are_warm_n1 = true;
    base.graph_bucket = 4;

    expect(can_fold_mixed_n1_to_decode_graph(base),
           "eligible greedy 3 decode + 1 warm N=1 prefill folds into B=4 decode graph");

    // Disabled env gate blocks folding.
    {
        auto p = base;
        p.enabled = false;
        expect(!can_fold_mixed_n1_to_decode_graph(p), "Q4_QWEN4_MIXED_FOLD_N1=0 disables folding");
    }
    // Graphs disabled, MTP enabled, or packed prompt hidden required blocks folding.
    {
        auto p = base;
        p.enable_cuda_graphs = false;
        expect(!can_fold_mixed_n1_to_decode_graph(p), "disabled CUDA graphs block folding");
        p = base;
        p.mtp_enabled = true;
        expect(!can_fold_mixed_n1_to_decode_graph(p), "MTP enabled blocks folding");
        p = base;
        p.cache_packed_hidden_needed = true;
        expect(!can_fold_mixed_n1_to_decode_graph(p), "packed prompt hidden capture blocks folding");
    }
    // Cold or multi-token prefill blocks folding.
    {
        auto p = base;
        p.all_prefill_are_warm_n1 = false;
        expect(!can_fold_mixed_n1_to_decode_graph(p), "cold or multi-token prefill blocks folding");
    }
    // Mixed greedy + stochastic requires unify_mixed_temp.
    {
        auto p = base;
        p.any_greedy = true;
        p.any_stochastic = true;
        p.unify_mixed_temp = true;
        expect(can_fold_mixed_n1_to_decode_graph(p),
               "unified mixed-temp allows folding greedy + stochastic lanes");
        p.unify_mixed_temp = false;
        expect(!can_fold_mixed_n1_to_decode_graph(p),
               "mixed greedy + stochastic without unify_mixed_temp blocks folding");
    }
    // Insufficient graph bucket blocks folding.
    {
        auto p = base;
        p.graph_bucket = 3;
        expect(!can_fold_mixed_n1_to_decode_graph(p), "graph_bucket < B_d + B_p blocks folding");
    }
}

void test_dflash_stoch_batch_gate_modes() {
    // 1. Environment variable parsing & mode defaults (retired cost aliases fall back to IncludeB3).
    {
        expect(parse_dflash_stoch_gate_mode(nullptr) == DFlashStochBatchGateMode::IncludeB3 &&
                   parse_dflash_stoch_gate_mode("") == DFlashStochBatchGateMode::IncludeB3 &&
                   parse_dflash_stoch_gate_mode("unknown") == DFlashStochBatchGateMode::IncludeB3 &&
                   parse_dflash_stoch_gate_mode("b3") == DFlashStochBatchGateMode::IncludeB3 &&
                   parse_dflash_stoch_gate_mode("include_b3") == DFlashStochBatchGateMode::IncludeB3 &&
                   parse_dflash_stoch_gate_mode("1") == DFlashStochBatchGateMode::IncludeB3 &&
                   parse_dflash_stoch_gate_mode("cost") == DFlashStochBatchGateMode::IncludeB3 &&
                   parse_dflash_stoch_gate_mode("cost_aware") == DFlashStochBatchGateMode::IncludeB3 &&
                   parse_dflash_stoch_gate_mode("2") == DFlashStochBatchGateMode::IncludeB3,
               "default/unknown/b3/include_b3/1 and retired cost aliases map to IncludeB3");
        expect(parse_dflash_stoch_gate_mode("legacy") == DFlashStochBatchGateMode::Legacy &&
                   parse_dflash_stoch_gate_mode("0") == DFlashStochBatchGateMode::Legacy,
               "legacy/0 map to Legacy");
        expect(std::string_view(dflash_stoch_gate_mode_name(DFlashStochBatchGateMode::Legacy)) == "legacy" &&
                   std::string_view(dflash_stoch_gate_mode_name(DFlashStochBatchGateMode::IncludeB3)) == "b3",
               "mode names format cleanly");

        const auto def_cfg = parse_dflash_adaptive_config(nullptr, nullptr, nullptr);
        expect(def_cfg.stoch_gate_mode == DFlashStochBatchGateMode::IncludeB3 &&
                   def_cfg.stoch_gate_min_batch == 3u &&
                   DFlashAdaptiveController::effective_stoch_gate_min_batch(def_cfg) == 3u &&
                   def_cfg.probe_interval == 8,
               "default adaptive config uses IncludeB3 with min_batch=3 and probe_interval=8");

        // Explicit Legacy mode defaults to min_batch=4 and honors MIN_B=3 override.
        const auto legacy_cfg = parse_dflash_adaptive_config(nullptr, "legacy", nullptr);
        expect(legacy_cfg.stoch_gate_mode == DFlashStochBatchGateMode::Legacy &&
                   legacy_cfg.stoch_gate_min_batch == 4u &&
                   DFlashAdaptiveController::effective_stoch_gate_min_batch(legacy_cfg) == 4u,
               "explicit Legacy mode defaults min_batch to 4");
        const auto legacy_min_b3_cfg = parse_dflash_adaptive_config(nullptr, "legacy", "3");
        expect(legacy_min_b3_cfg.stoch_gate_mode == DFlashStochBatchGateMode::Legacy &&
                   DFlashAdaptiveController::effective_stoch_gate_min_batch(legacy_min_b3_cfg) == 3u,
               "Q4_DFLASH_STOCH_GATE_MIN_B=3 lowers min_batch to 3 in Legacy mode");

        // IncludeB3 defaults to min_batch=3 and honors explicit MIN_B overrides in [2, 8].
        const auto b3_cfg = parse_dflash_adaptive_config("12", "b3", nullptr);
        const auto def_min_b2_cfg = parse_dflash_adaptive_config(nullptr, nullptr, "2");
        const auto def_min_b4_cfg = parse_dflash_adaptive_config(nullptr, nullptr, "4");
        const auto bad_lo_cfg = parse_dflash_adaptive_config(nullptr, "b3", "1");
        const auto bad_hi_cfg = parse_dflash_adaptive_config(nullptr, "b3", "9");
        expect(b3_cfg.stoch_gate_mode == DFlashStochBatchGateMode::IncludeB3 &&
                   b3_cfg.probe_interval == 12 &&
                   DFlashAdaptiveController::effective_stoch_gate_min_batch(b3_cfg) == 3u &&
                   DFlashAdaptiveController::effective_stoch_gate_min_batch(def_min_b2_cfg) == 2u &&
                   DFlashAdaptiveController::effective_stoch_gate_min_batch(def_min_b4_cfg) == 4u &&
                   DFlashAdaptiveController::effective_stoch_gate_min_batch(bad_lo_cfg) == 3u &&
                   DFlashAdaptiveController::effective_stoch_gate_min_batch(bad_hi_cfg) == 3u,
               "IncludeB3 honors probe_interval and valid MIN_B overrides while ignoring out-of-range values");

        // Direct C++ config mutation yields mode-appropriate default min_batch.
        DFlashAdaptiveConfig direct_legacy{};
        direct_legacy.stoch_gate_mode = DFlashStochBatchGateMode::Legacy;
        DFlashAdaptiveConfig direct_b3{};
        direct_b3.stoch_gate_mode = DFlashStochBatchGateMode::IncludeB3;
        expect(DFlashAdaptiveController::effective_stoch_gate_min_batch(direct_legacy) == 4u &&
                   DFlashAdaptiveController::effective_stoch_gate_min_batch(direct_b3) == 3u,
               "direct C++ Legacy/IncludeB3 configs resolve default effective min_batch to 4/3");
    }

    auto make_prose = [](int steps, int acc_a, int acc_b, float raw_exp) {
        DFlashAdaptiveController c(8);
        for (int i = 0; i < steps; ++i) {
            c.on_verify((i % 2 == 0) ? acc_a : acc_b, 3, raw_exp);
        }
        return c;
    };
    auto make_code = [](int steps, int acc, int k) {
        DFlashAdaptiveController c(8);
        for (int i = 0; i < steps; ++i) {
            c.on_verify(acc, k, static_cast<float>(acc));
        }
        return c;
    };

    // 2. Legacy mode exact regression: B=3 skips batch fallback; B>=4 triggers unless probing/high_exp.
    {
        const DFlashAdaptiveConfig legacy_cfg =
            parse_dflash_adaptive_config(nullptr, "legacy", nullptr);
        DFlashAdaptiveController p0 = make_prose(6, 0, 0, 0.3f);
        DFlashAdaptiveController p1 = make_prose(6, 0, 1, 0.3f);
        DFlashAdaptiveController p2 = make_prose(6, 0, 0, 0.3f);
        DFlashAdaptiveController p3 = make_prose(6, 0, 0, 0.3f);
        const std::array<const DFlashAdaptiveController*, 3> b3 = {&p0, &p1, &p2};
        const std::array<const DFlashAdaptiveController*, 4> b4 = {&p0, &p1, &p2, &p3};

        expect(!DFlashAdaptiveController::should_trigger_stoch_batch_fallback(
                   8, b3, /*gate=*/true, /*stoch=*/true, legacy_cfg),
               "Legacy mode does NOT trigger batch fallback at B=3");
        expect(DFlashAdaptiveController::should_trigger_stoch_batch_fallback(
                   8, b4, /*gate=*/true, /*stoch=*/true, legacy_cfg),
               "Legacy mode triggers batch fallback at B=4 on low acceptance");
        expect(!DFlashAdaptiveController::should_trigger_stoch_batch_fallback(
                   8, b4, /*gate=*/false, /*stoch=*/true, legacy_cfg),
               "gate_stoch_batch=false disables fallback in Legacy mode");
        expect(!DFlashAdaptiveController::should_trigger_stoch_batch_fallback(
                   8, b4, /*gate=*/true, /*stoch=*/false, legacy_cfg),
               "greedy batches never trigger stochastic batch fallback");

        // Legacy mode preserves single-lane probing veto.
        DFlashAdaptiveController p_probe = p0;
        for (int i = 0; i < 8; ++i) p_probe.on_bypass_step();
        expect(p_probe.is_probing(), "probe lane armed after 8 bypass steps");
        const std::array<const DFlashAdaptiveController*, 4> b4_probe = {&p_probe, &p1, &p2, &p3};
        expect(!DFlashAdaptiveController::should_trigger_stoch_batch_fallback(
                   8, b4_probe, true, true, legacy_cfg),
               "Legacy mode preserves single-lane probing veto");
    }

    // 3. IncludeB3 default (and Legacy + MIN_B=3): B=3 triggers fallback; B=1 and B=2 protected.
    {
        const DFlashAdaptiveConfig def_cfg{};
        const DFlashAdaptiveConfig b3_cfg = parse_dflash_adaptive_config(nullptr, "b3", nullptr);
        const DFlashAdaptiveConfig min3_cfg =
            parse_dflash_adaptive_config(nullptr, "legacy", "3");
        DFlashAdaptiveController p0 = make_prose(6, 0, 0, 0.3f);
        DFlashAdaptiveController p1 = make_prose(6, 0, 1, 0.3f);
        DFlashAdaptiveController p2 = make_prose(6, 0, 0, 0.3f);
        DFlashAdaptiveController c0 = make_code(6, 3, 3);
        const std::array<const DFlashAdaptiveController*, 1> b1 = {&p0};
        const std::array<const DFlashAdaptiveController*, 2> b2 = {&p0, &p1};
        const std::array<const DFlashAdaptiveController*, 3> b3_lo = {&p0, &p1, &p2};
        const std::array<const DFlashAdaptiveController*, 3> b3_hi = {&c0, &c0, &c0};

        expect(!DFlashAdaptiveController::should_trigger_stoch_batch_fallback(
                   8, b1, true, true, def_cfg) &&
                   !DFlashAdaptiveController::should_trigger_stoch_batch_fallback(
                       8, b2, true, true, def_cfg),
               "default IncludeB3 leaves B=1 and B=2 untouched");
        expect(DFlashAdaptiveController::should_trigger_stoch_batch_fallback(
                   8, b3_lo, true, true, def_cfg) &&
                   DFlashAdaptiveController::should_trigger_stoch_batch_fallback(
                       8, b3_lo, true, true, b3_cfg) &&
                   DFlashAdaptiveController::should_trigger_stoch_batch_fallback(
                       8, b3_lo, true, true, min3_cfg),
               "default IncludeB3, explicit b3, and Legacy+MIN_B=3 trigger batch fallback at B=3 on low-AL prose");
        expect(!DFlashAdaptiveController::should_trigger_stoch_batch_fallback(
                   8, b3_hi, true, true, def_cfg),
               "IncludeB3 keeps high-AL B=3 active");
    }
}

// Exercise the same caller/worker handshake as both model backends, with no
// engine, CUDA device or loopback connection.
static void test_generation_delivery() {
    using q4::engine::detail::GenerationDelivery;
    using namespace std::chrono_literals;
    for (bool throw_from_probe : {false, true}) {
        GenerationDelivery state;
        state.has_callback = true;
        std::promise<void> woken;
        auto notified = woken.get_future();
        auto caller = std::async(std::launch::async, [&] {
            const auto owner = std::this_thread::get_id();
            return state.wait([&] {
                if (std::this_thread::get_id() != owner) throw std::logic_error("wrong thread");
                std::lock_guard lock(state.mu);
                if (throw_from_probe) throw std::runtime_error("probe failed");
                return true;
            }, {}, [&] { woken.set_value(); });
        });
        expect(notified.wait_for(2s) == std::future_status::ready,
               "cancel wakes worker before the first token");
        expect(caller.wait_for(0s) != std::future_status::ready,
               "caller waits for request cleanup");
        {
            std::lock_guard lock(state.mu);
            expect(state.cancelled && !state.delivered, "prefill cancelled before delivery");
            state.finished = true;
        }
        state.cv.notify_one();
        bool threw = false;
        try {
            const auto summary = caller.get();
            expect(summary.finish_reason == "cancelled" && !summary.completion_tokens,
                   "cancelled prefill has no output");
        } catch (const std::runtime_error& ex) {
            threw = std::string_view(ex.what()) == "probe failed";
        }
        expect(threw == throw_from_probe, "probe errors propagate after cleanup");
    }

    for (const bool stop_early : {false, true}) {
        GenerationDelivery state;
        state.has_callback = true;
        state.awaiting_delivery = true;
        state.summary.finish_reason = "stop";
        for (int32_t id : {42, 43, 44}) {
            GenerationToken token{};
            token.token_id = id;
            token.text = deterministic_token_piece(id, state.emitted++);
            state.summary.output_ids.push_back(id);
            state.summary.text += token.text;
            state.token_queue.push_back(std::move(token));
        }
        state.summary.completion_tokens = state.emitted;
        size_t calls = 0;
        const auto result = state.wait({}, [&](const GenerationToken& token) {
            std::lock_guard lock(state.mu);
            expect(token.token_id == 42 + static_cast<int32_t>(calls++), "token ordering");
            return !stop_early;
        }, [&] {
            std::lock_guard lock(state.mu);
            expect(state.delivered == calls && state.cancelled == stop_early,
                   "worker observes delivery and cancellation before wakeup");
            state.finished = true;
        });
        expect(calls == (stop_early ? 1u : 3u) && calls == result.completion_tokens,
               "speculative callbacks stop at the requested boundary");
        expect(result.finish_reason == (stop_early ? "cancelled" : "stop") &&
                   result.text == (stop_early ? deterministic_token_piece(42, 0)
                                              : state.summary.text),
               "speculative text and completion status match delivered tokens");
    }
}

int main() {
    test_generation_delivery();
    test_to_engine_config_mapping();
    test_budget_consistency_with_plan_engine_memory();
    test_factory_registration_and_no_gpu_error();
    test_request_rng_and_penalties_helpers();
    test_select_decode_graph_bucket();
    test_to_engine_config_and_budget_with_mtp3();
    test_dflash_budget_breakdown();
    test_to_engine_config_ple_table_auto_enable();
    test_pack_batched_prefill_inputs();
    test_select_mtp_verify_batch();
    test_pack_mtp_verify_step_major_and_ple_prior();
    test_pack_mtp_sync_eos_and_mixed_accepts();
    test_budget_consistency_batched_mtp_vram();
    test_pack_mtp_verify_padded_buckets_and_sync();
    test_mtp_batch_transitions_1_2_3_1_and_ple_commit();
    test_prefill_slot_reuse_isolation();
    test_verified_output_limit();
    test_exact_resident_tail_pending_token_guards();
    test_stochastic_mtp_and_graph_routing();
    test_mtp_greedy_redraft_gate();
    test_mtp_greedy_ar_groups();
    test_mtp5_config_budget_and_pack();
    test_kv_pressure_admission_and_rollback_invariants();
    test_should_batch_prefill_item();
    test_mtp_adaptive_depth_controller();
    test_prompt_history_ngram_index();
    test_b1_k4_k5_buffer_safety_under_mtp3();
    test_plan_pending_admissions();
    test_committed_only_prompt_snapshot();
    test_prompt_tail_snapshot_free_page_guard();
    test_should_batch_mtp_prefill_item_and_adaptive_no_upshift_on_reject();
    test_pack_mixed_batch_inputs();
    test_should_use_mixed_batch_policy_and_backend_metrics();
    test_should_use_mixed_mtp_and_pack();
    test_hybrid_spec_drafter_integration();
    test_default_buckets_and_prewarm_list();
    test_dflash_adaptive_controller();
    test_compact_ar_graphs();
    test_b64_bucket_config_and_profiler_bridge();
    test_collect_superseded_ancestor_sessions();
    test_dflash_prefix_kv_ring_reuse();
    test_dflash_prefill_batch_mixed_and_warm_fallback_gating();
    test_dflash_decode_buffers();
    test_dflash_stochastic_top_k_guard();
    test_warm_kv_prompt_tail_snapshot_gate();
    test_dflash_batch_b8_gdn_snapshot_and_memory_plan();
    test_dflash_batch_b8_gating_and_meta_slab();
    test_dflash_proposal_grid();
    test_dflash_target_topk_row();
    test_dflash2_tree_verify_lossless_and_env();
    test_dflash_ragged_lane_block_size_selection();
    test_can_fold_mixed_n1_to_decode_graph();
    test_dflash_stoch_batch_gate_modes();
    std::cout << "PASS: engine_cuda_backend_test (" << g_checks << " checks)\n";
    return 0;
}
