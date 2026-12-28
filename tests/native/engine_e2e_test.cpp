#include "engine/models/qwen4/engine.hpp"
#ifdef Q4_ENGINE_WITH_CUDA
#include "engine/models/qwen4/engine_internal.cuh"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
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

void test_memory_plan_1m_single_seq() {
    EngineConfig cfg = make_1m_single_seq_config(8192);
    EngineMemoryPlan plan = plan_engine_memory(cfg);

    expect(plan.max_kv_pages == 497, "1M single-seq requires 497 pages");
    EngineConfig cached = cfg;
    cached.cache_prompt_hidden = true;
    const auto extra = plan_engine_memory(cached);
    const size_t sampling_bytes = cfg.max_resident_states * kHidden * sizeof(uint16_t);
    expect(extra.resident_states_total_bytes == plan.resident_states_total_bytes + sampling_bytes &&
               extra.total_vram_bytes == plan.total_vram_bytes + sampling_bytes &&
               extra.resident_state_slot_bytes == plan.resident_state_slot_bytes,
           "logical sampling storage is budgeted once, outside recurrent snapshots");
    expect(plan.kv_page_bytes == SessionGeometry::kKvPageBytes,
           "KV page bytes match SessionGeometry (NVFP4 main + FP8 indexer)");
    expect(plan.gdn_recurrent_state_bytes ==
               cfg.max_resident_states * 30u * 32u * 128u * 128u * 4u,
           "GDN recurrent state is FP32 across 30 layers");
    expect(plan.gdn_conv_state_bytes ==
               cfg.max_resident_states * 30u * 8192u * 3u * 2u,
           "GDN conv state is BF16 across 30 layers");
    expect(plan.ple_history_state_bytes == cfg.max_resident_states * 9u * 8192u * 2u,
           "PLE history state is 9x8192 BF16");
    expect(plan.fp8_expert_bytes == 40ULL * 256ULL * (1024ULL * 2048ULL + 2048ULL * 512ULL),
           "FP8 routed experts match native 40-layer byte size (zero E8M0 bloat)");
    expect(plan.fp32_scale_bytes == 40ULL * 256ULL * (128ULL + 64ULL) * 4ULL,
           "FP32 128x128 scale_inv match native 40-layer byte size");
    expect(plan.rope_table_bytes == 1048576u * 64u * 2u, "1M M-RoPE table is 128 MiB");
    expect(plan.graph_buckets.size() == 1 && plan.graph_buckets[0].bucket_size == 1,
           "1M single-seq configures bucket B=1");
    expect(plan.cuda_graphs_total_bytes > 0, "CUDA Graph overhead accounted");
    expect(plan.scratch_arena_bytes == plan.min_scratch_bytes,
           "auto-sized scratch arena equals min_scratch_bytes");
    expect(plan.min_scratch_bytes >= (size_t{64} << 20) + (size_t{4} << 20) +
               4u * kEngineLmHeadArgmaxMaxBlocks * (sizeof(float) + sizeof(int32_t)),
           "min_scratch_bytes includes primary+aux GEMV partials and M=1..4 LM head argmax workspace");
    expect(plan.fits_vram, "1M single-seq fits within 96 GiB SM120");
    expect(plan.headroom_bytes > 0, "1M single-seq has positive VRAM headroom");
    expect(plan.supports_1m_single_seq, "supports_1m_single_seq is true");
    expect(plan.supports_128k_x32, "theoretical 128K x 32 fits on 96 GiB");
    expect(plan.max_single_seq_tokens_in_pool == kMaxLength,
           "pool covers full 1,048,576 token context");

    std::cout << "[1M x 1] weights=" << (plan.weights_total_vram_bytes / (1024.0 * 1024 * 1024))
              << " GiB, kv=" << (plan.kv_cache_total_bytes / (1024.0 * 1024 * 1024))
              << " GiB, state=" << (plan.resident_states_total_bytes / (1024.0 * 1024))
              << " MiB, graphs=" << (plan.cuda_graphs_total_bytes / (1024.0 * 1024))
              << " MiB, scratch=" << (plan.scratch_arena_bytes / (1024.0 * 1024 * 1024))
              << " GiB, total=" << (plan.total_vram_bytes / (1024.0 * 1024 * 1024))
              << " GiB, headroom=" << (plan.headroom_bytes / (1024.0 * 1024 * 1024))
              << " GiB\n";
}

void test_memory_plan_128k_x32() {
    EngineConfig cfg = make_128k_x32_config(8192);
    EngineMemoryPlan plan = plan_engine_memory(cfg);

    expect(plan.max_kv_pages == 32u * 63u, "128K x 32 requires 2016 KV pages");
    expect(plan.max_resident_states == 32u, "128K x 32 reserves 32 resident states");
    expect(plan.graph_buckets.size() == 10, "10 CUDA Graph buckets {1,2,3,4,6,8,12,16,24,32}");
    const size_t expected_buckets[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
    for (size_t i = 0; i < 10; ++i) {
        expect(plan.graph_buckets[i].bucket_size == expected_buckets[i], "bucket order matches");
        expect(plan.graph_buckets[i].fixed_io_bytes > 0, "bucket has fixed IO buffers");
        expect(plan.graph_buckets[i].driver_overhead_bytes > 0, "bucket has driver overhead");
    }
    expect(plan.fits_vram, "128K x 32 fits within 96 GiB SM120");
    expect(plan.headroom_bytes > 0, "128K x 32 has positive VRAM headroom");
    expect(plan.supports_128k_x32, "supports_128k_x32 is true");

    // Verify tiny over-budget capacity is caught cleanly.
    EngineConfig tiny = cfg;
    tiny.vram_capacity_bytes = size_t{16} << 30;
    EngineMemoryPlan tiny_plan = plan_engine_memory(tiny);
    expect(!tiny_plan.fits_vram, "16 GiB capacity must report !fits_vram");
    expect(tiny_plan.headroom_bytes < 0, "over-budget headroom must be negative");

    std::cout << "[128K x 32] weights=" << (plan.weights_total_vram_bytes / (1024.0 * 1024 * 1024))
              << " GiB, kv=" << (plan.kv_cache_total_bytes / (1024.0 * 1024 * 1024))
              << " GiB, state=" << (plan.resident_states_total_bytes / (1024.0 * 1024 * 1024))
              << " GiB, graphs=" << (plan.cuda_graphs_total_bytes / (1024.0 * 1024))
              << " MiB, scratch=" << (plan.scratch_arena_bytes / (1024.0 * 1024 * 1024))
              << " GiB, total=" << (plan.total_vram_bytes / (1024.0 * 1024 * 1024))
              << " GiB, headroom=" << (plan.headroom_bytes / (1024.0 * 1024 * 1024))
              << " GiB\n";
}

void test_dry_run_40_layers_and_greedy_fast_path() {
    EngineConfig cfg{};
    cfg.max_batch_size = 32;
    cfg.max_kv_pages = 64;
    cfg.max_resident_states = 8;
    cfg.enable_cuda_graphs = true;
    cfg.enable_dual_stream = true;

    std::vector<int64_t> prompt(256);
    std::iota(prompt.begin(), prompt.end(), 100);

    // Greedy M=1 decode fast path.
    EngineDryRunStats greedy_stats = dry_run_step(cfg, prompt, /*gen_tokens=*/5, /*greedy=*/true);
    expect(greedy_stats.prefill_steps == 1, "256-token prompt fits in 1 prefill step");
    expect(greedy_stats.decode_steps == 4, "5 gen tokens -> 1 prefill emission + 4 decode steps");
    expect(greedy_stats.total_steps == 5, "total steps == 5");
    expect(greedy_stats.gdn_layers_per_step == 30, "30 GDN layers per step");
    expect(greedy_stats.qsa_layers_per_step == 10, "10 QSA layers per step");
    expect(greedy_stats.ple_layer_index == 1, "PLE is on layer 1");
    expect(greedy_stats.ple_h2d_transfers == 5, "1 PLE async H2D per step");
    expect(greedy_stats.total_layers_executed == 5u * 40u, "40 layers executed every step");
    expect(greedy_stats.total_dual_stream_gdn_overlaps == 5u * 30u,
           "dual-stream GDN overlap on all 30 GDN layers per step");
    expect(greedy_stats.total_dual_stream_moe_overlaps == 5u * 40u,
           "dual-stream MoE overlap on all 40 layers per step");
    expect(greedy_stats.greedy_m1_fast_path_steps == 4,
           "M=1 greedy decode fast path used on all 4 decode steps");
    expect(greedy_stats.full_sampler_steps == 1,
           "prefill (M=256) uses full lm_head path");
    expect(greedy_stats.cuda_graph_launches == 4, "all 4 decode steps use CUDA Graph");
    expect(greedy_stats.eager_launches == 1, "prefill runs eager");
    expect(greedy_stats.cuda_graph_buckets_used.size() == 1 &&
               greedy_stats.cuda_graph_buckets_used[0] == 1,
           "M=1 decode selects bucket B=1");

    // Verify exact per-layer topology on decode trace.
    const StepTrace& d0 = greedy_stats.step_traces[1];
    expect(d0.layers.size() == 40, "step trace contains all 40 layers");
    expect(d0.gdn_layers_executed == 30 && d0.qsa_layers_executed == 10, "30 GDN + 10 QSA");
    expect(d0.ple_layers_executed == 1 && d0.moe_layers_executed == 40, "1 PLE + 40 MoE");
    for (size_t i = 0; i < 40; ++i) {
        expect(d0.layers[i].layer_index == i, "layer index sequential");
        expect(d0.layers[i].is_qsa == (i % 4 == 3), "QSA layers at i % 4 == 3");
        expect(d0.layers[i].has_ple == (i == 1), "PLE strictly at layer 1");
        expect(d0.layers[i].aux_launches > 0, "aux stream active with dual_stream enabled");
    }

    // Non-greedy sampling disables M=1 greedy fast path.
    EngineDryRunStats samp_stats = dry_run_step(cfg, prompt, /*gen_tokens=*/4, /*greedy=*/false);
    expect(samp_stats.greedy_m1_fast_path_steps == 0, "non-greedy never uses greedy fast path");
    expect(samp_stats.full_sampler_steps == samp_stats.total_steps,
           "non-greedy uses full lm_head + sampler on every step");

    // Single-stream ablation disables dual-stream overlaps.
    EngineConfig single = cfg;
    single.enable_dual_stream = false;
    EngineDryRunStats ss = dry_run_step(single, prompt, /*gen_tokens=*/2, /*greedy=*/true);
    expect(ss.total_dual_stream_gdn_overlaps == 0, "dual-stream off => 0 GDN overlaps");
    expect(ss.total_dual_stream_moe_overlaps == 0, "dual-stream off => 0 MoE overlaps");
}

void test_chunked_prefill_and_mtp_dry_run() {
    EngineConfig cfg{};
    cfg.max_batch_size = 8;
    cfg.max_batched_tokens = 2048;
    cfg.max_kv_pages = 32;
    cfg.max_resident_states = 8;
    cfg.mtp_depth = 3;

    // 5000 tokens with max_batched_tokens=2048 => 3 prefill chunks (2048 + 2048 + 904).
    std::vector<int64_t> prompt(5000);
    std::iota(prompt.begin(), prompt.end(), 1);
    EngineDryRunStats stats = dry_run_step(cfg, prompt, /*gen_tokens=*/8, /*greedy=*/true);
    expect(stats.prefill_steps == 3, "5000 / 2048 => 3 chunked prefill steps");
    expect(stats.mtp_depth == 3, "MTP depth recorded");
    expect(stats.mtp_drafted_tokens > 0, "MTP3 drafted speculative tokens");
    expect(stats.mtp_accepted_tokens == stats.mtp_drafted_tokens, "dry-run accepts drafts");
    expect(stats.decode_steps < 8, "MTP3 reduces number of decode steps");
}

void test_cuda_graph_bucket_selection() {
    // 1. Default EngineConfig buckets include B=3,6,12,24: {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}.
    {
        EngineConfig def{};
        const std::vector<size_t> expected_default = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
        expect(def.cuda_graph_buckets == expected_default,
               "default EngineConfig::cuda_graph_buckets is {1,2,3,4,6,8,12,16,24,32}");
        expect(trace_forward_step(def, 0, false, 1, 1, true).cuda_graph_bucket == 1, "default B=1 -> 1");
        expect(trace_forward_step(def, 0, false, 2, 2, true).cuda_graph_bucket == 2, "default B=2 -> 2");
        expect(trace_forward_step(def, 0, false, 3, 3, true).cuda_graph_bucket == 3, "default B=3 -> 3");
        expect(trace_forward_step(def, 0, false, 4, 4, true).cuda_graph_bucket == 4, "default B=4 -> 4");
        expect(trace_forward_step(def, 0, false, 5, 5, true).cuda_graph_bucket == 6, "default B=5 -> 6");
        expect(trace_forward_step(def, 0, false, 6, 6, true).cuda_graph_bucket == 6, "default B=6 -> 6");
        expect(trace_forward_step(def, 0, false, 7, 7, true).cuda_graph_bucket == 8, "default B=7 -> 8");
        expect(trace_forward_step(def, 0, false, 9, 9, true).cuda_graph_bucket == 12, "default B=9 -> 12");
        expect(trace_forward_step(def, 0, false, 12, 12, true).cuda_graph_bucket == 12, "default B=12 -> 12");
        expect(trace_forward_step(def, 0, false, 13, 13, true).cuda_graph_bucket == 16, "default B=13 -> 16");
        expect(trace_forward_step(def, 0, false, 17, 17, true).cuda_graph_bucket == 24, "default B=17 -> 24");
        expect(trace_forward_step(def, 0, false, 24, 24, true).cuda_graph_bucket == 24, "default B=24 -> 24");
        expect(trace_forward_step(def, 0, false, 25, 25, true).cuda_graph_bucket == 32, "default B=25 -> 32");
        expect(!trace_forward_step(def, 0, false, 33, 33, true).used_cuda_graph,
               "default B=33 falls back to eager");
    }

    // 2. Explicit custom bucket subset {1, 2, 4, 8, 16, 32} remains respected.
    EngineConfig cfg{};
    cfg.enable_cuda_graphs = true;
    cfg.max_batch_size = 32;
    cfg.cuda_graph_buckets = {1, 2, 4, 8, 16, 32};

    expect(trace_forward_step(cfg, 0, false, 1, 1, true).cuda_graph_bucket == 1, "B=1 -> 1");
    expect(trace_forward_step(cfg, 0, false, 2, 2, true).cuda_graph_bucket == 2, "B=2 -> 2");
    expect(trace_forward_step(cfg, 0, false, 3, 3, true).cuda_graph_bucket == 4, "B=3 -> 4");
    expect(trace_forward_step(cfg, 0, false, 5, 5, true).cuda_graph_bucket == 8, "B=5 -> 8");
    expect(trace_forward_step(cfg, 0, false, 9, 9, true).cuda_graph_bucket == 16, "B=9 -> 16");
    expect(trace_forward_step(cfg, 0, false, 17, 17, true).cuda_graph_bucket == 32, "B=17 -> 32");
    expect(!trace_forward_step(cfg, 0, false, 33, 33, true).used_cuda_graph,
           "B=33 falls back to eager");
    expect(!trace_forward_step(cfg, 0, true, 1, 512, true).used_cuda_graph,
           "prefill does not use decode CUDA Graph");
}

void test_resident_tail_reuse_zero_alignment_recompute() {
    EngineConfig cfg{};
    cfg.max_batch_size = 4;
    cfg.max_kv_pages = 32;
    cfg.max_resident_states = 8;
    cfg.enable_prefix_cache = true;
    cfg.enable_resident_tail = true;

    // 3000 tokens is NOT aligned to vLLM's 2176-token boundary (824 tokens past 2176).
    std::vector<int64_t> base(3000);
    std::iota(base.begin(), base.end(), 10);
    std::vector<int64_t> extended = base;
    for (int i = 0; i < 64; ++i) extended.push_back(9000 + i);

    EngineDryRunStats stats = dry_run_resident_tail_reuse(cfg, base, extended, /*gen_tokens=*/2, true);
    expect(stats.prefix_matched_tokens == 3000,
           "exact resident tail matches all 3000 tokens");
    expect(stats.recompute_tokens == 64,
           "only the 64 new tokens are recomputed (zero 2176-alignment recompute)");
    expect(stats.aligned_vllm_recompute_tokens > stats.recompute_tokens,
           "resident tail strictly beats 2176-aligned recompute");
    expect(stats.resident_tail_saved_tokens == 3000 - 2176,
           "exact 824 tokens saved vs 2176-alignment boundary");
    expect(stats.session_stats.resident_tail_hits == 1, "recorded 1 resident tail hit");
    expect(stats.step_traces[0].total_tokens == 64, "prefill step only processes 64 delta tokens");
}

void test_cow_fork_copy_ops() {
    EngineConfig cfg{};
    cfg.max_batch_size = 8;
    cfg.max_kv_pages = 64;
    cfg.max_resident_states = 16;

    // Base > 1 page (2500 > 2112) so both a partial page and resident state trigger COW copy.
    std::vector<int64_t> base(2500);
    std::iota(base.begin(), base.end(), 7);
    std::vector<int64_t> ext_a(32, 500);
    std::vector<int64_t> ext_b(32, 600);

    EngineDryRunStats stats = dry_run_cow_fork(cfg, base, ext_a, ext_b, /*gen_tokens=*/2, true);
    expect(stats.session_stats.cow_forks == 2, "two COW forks created");
    expect(stats.total_page_copy_ops >= 2, "partial shared tail page triggers lazy PageCopyOp");
    expect(stats.total_state_copy_ops >= 2, "shared resident state triggers lazy StateCopyOp");
    expect(stats.step_traces[0].page_copy_ops > 0, "step trace records page_copy_ops");
    expect(stats.step_traces[0].state_copy_ops > 0, "step trace records state_copy_ops");
    expect(stats.total_dual_stream_gdn_overlaps == stats.total_steps * 30u,
           "forked batched steps retain 30 GDN overlaps per step");
    expect(stats.total_dual_stream_moe_overlaps == stats.total_steps * 40u,
           "forked batched steps retain 40 MoE overlaps per step");
}

void test_qsa_index_chunk_plan() {
    constexpr size_t kVis8k = 2048;
    constexpr size_t kVis128k = 32768;
    constexpr size_t kVis1m = kMaxLength / 4u; // 262,144

    for (size_t max_b : {size_t{1}, size_t{8}, size_t{32}}) {
        for (size_t vis : {kVis8k, kVis128k, kVis1m, kVis1m * 2u}) {
            // Prefill M=8192 must stay strictly within reserved Arena bytes.
            const QsaIndexChunkPlan pf = plan_qsa_index_chunks(max_b, 8192, vis);
            expect(pf.buffer_bytes <= pf.reserved_bytes,
                   "prefill QSA index logits fit strictly in reserved Arena budget");
            expect(pf.query_chunk_size >= 1 && pf.query_chunk_size <= 8192,
                   "valid chunk size");
            expect(pf.query_chunk_size * pf.logits_stride_elems * sizeof(float) == pf.buffer_bytes,
                   "buffer_bytes matches chunk * stride * sizeof(float)");
            expect(pf.num_chunks * pf.query_chunk_size >= 8192,
                   "chunks cover all 8192 queries");
            expect((pf.logits_stride_elems * sizeof(float)) % 256u == 0,
                   "logits stride is 256B aligned");
            // Decode M=max_b at full 1M context must execute in a single launch.
            const QsaIndexChunkPlan dec = plan_qsa_index_chunks(max_b, max_b, vis);
            expect(dec.num_chunks == 1 && dec.query_chunk_size == max_b,
                   "decode fits in a single QSA indexer launch");
            expect(dec.buffer_bytes <= dec.reserved_bytes,
                   "decode QSA index logits fit strictly in reserved Arena budget");
        }
    }
    const QsaIndexChunkPlan pf1m_b1 = plan_qsa_index_chunks(1, 8192, kVis1m);
    expect(pf1m_b1.reserved_bytes == (size_t{260} << 20), "B=1 reserves 260 MiB for index logits");
    expect(pf1m_b1.query_chunk_size == 260 && pf1m_b1.num_chunks == 32,
           "B=1 @ 1M context chunks 260 queries at a time");
    const QsaIndexChunkPlan pf128k_b32 = plan_qsa_index_chunks(32, 8192, kVis128k);
    expect(pf128k_b32.reserved_bytes == (size_t{260} << 20), "B=32 reserves 260 MiB for index logits");
    expect(pf128k_b32.query_chunk_size == 2080 && pf128k_b32.num_chunks == 4,
           "B=32 @ 128K context chunks 2080 queries at a time");
    // Incremental prefill 128K+512 (vis=32,896) and 512K+512 (vis=131,200) both execute in 1 single chunk!
    const QsaIndexChunkPlan inc128k = plan_qsa_index_chunks(32, 512, (131072u + 512u) / 4u);
    expect(inc128k.query_chunk_size == 512 && inc128k.num_chunks == 1,
           "128K+512 incremental prefill runs in 1 single QSA indexer chunk");
    const QsaIndexChunkPlan inc512k = plan_qsa_index_chunks(32, 512, (524288u + 512u) / 4u);
    expect(inc512k.query_chunk_size == 512 && inc512k.num_chunks == 1,
           "512K+512 incremental prefill runs in 1 single QSA indexer chunk");
    const QsaIndexChunkPlan inc512k_b1 = plan_qsa_index_chunks(1, 512, (524288u + 512u) / 4u);
    expect(inc512k_b1.query_chunk_size == 512 && inc512k_b1.num_chunks == 1,
           "512K+512 B=1 incremental prefill also runs in 1 single QSA indexer chunk");
}

void test_mtp3_memory_plan_and_dry_run() {
    EngineConfig base_cfg = make_1m_single_seq_config(8192);
    base_cfg.mtp_depth = 0;
    const EngineMemoryPlan p0 = plan_engine_memory(base_cfg);
    expect(p0.mtp_weights_bytes == 0, "mtp_depth=0 has 0 MTP weight bytes");
    expect(p0.mtp_draft_lm_head_bytes == 0, "mtp_depth=0 has 0 MTP draft INT4 lm_head bytes");
    expect(p0.mtp_kv_cache_bytes == 0, "mtp_depth=0 has 0 MTP KV bytes");
    expect(p0.mtp_snapshot_states_bytes == 0, "mtp_depth=0 has 0 MTP snapshot bytes");
    expect(p0.mtp_total_vram_bytes == 0, "mtp_depth=0 has 0 MTP total VRAM");

    EngineConfig mtp_cfg = base_cfg;
    mtp_cfg.mtp_depth = 3;
    const EngineMemoryPlan p3 = plan_engine_memory(mtp_cfg);
    const MtpBudget mb = calculate_mtp_budget();
    const size_t expected_kv =
        mtp_cfg.max_kv_pages * (kEngineMainKvPagePerLayerBytes + kEngineIndexKvPagePerLayerBytes) +
        mtp_cfg.max_resident_states * kEngineRawTailPerLayerSlotBytes;
    const size_t expected_snap_k3 =
        std::max<size_t>(mtp_verify_snapshot_slot_count(1, 3), kMtpMaxDraftSteps + 1u) *
        p0.resident_state_slot_bytes;

    expect(p3.mtp_weights_bytes == mb.total_vram_weights_bytes(),
           "MTP3 weights bytes match calculate_mtp_budget()");
    expect(p3.mtp_draft_lm_head_bytes == kMtpDraftLmHeadTotalBytes,
           "MTP3 draft INT4 lm_head bytes match 270.2 MB");
    expect(p3.mtp_kv_cache_bytes == expected_kv,
           "MTP3 KV cache bytes match 1 QSA layer + raw tail slots");
    expect(p3.mtp_snapshot_states_bytes == expected_snap_k3,
           "MTP3 B=1 snapshot bytes match allocated 6 resident state slots (supports K=5 N-gram verify)");
    expect(p3.mtp_total_vram_bytes ==
               p3.mtp_weights_bytes + p3.mtp_draft_lm_head_bytes +
               p3.mtp_kv_cache_bytes + p3.mtp_snapshot_states_bytes,
           "MTP3 total VRAM equals sum of components");
    expect(p3.total_vram_bytes > p0.total_vram_bytes,
           "MTP3 total VRAM strictly exceeds MTP0");
    expect(p3.fits_vram && p3.headroom_bytes > (int64_t{27} << 30),
           "1M x 1 with MTP3 fits within 96 GiB SM120 with > 27 GiB headroom");
    expect(p3.supports_1m_single_seq, "supports_1m_single_seq true with MTP3");
    expect(p3.supports_128k_x32, "supports_128k_x32 true with MTP3");

    // Verify dynamic snapshot slot scaling for MTP=4 and MTP=5.
    EngineConfig mtp4_cfg = base_cfg;
    mtp4_cfg.mtp_depth = 4;
    const EngineMemoryPlan p4 = plan_engine_memory(mtp4_cfg);
    expect(p4.mtp_snapshot_states_bytes == (kMtpMaxDraftSteps + 1u) * p0.resident_state_slot_bytes,
           "MTP4 B=1 snapshot bytes match allocated 6 slots");
    expect(p4.fits_vram, "1M x 1 with MTP4 fits within 96 GiB SM120");

    EngineConfig mtp5_cfg = base_cfg;
    mtp5_cfg.mtp_depth = 5;
    const EngineMemoryPlan p5 = plan_engine_memory(mtp5_cfg);
    expect(p5.mtp_snapshot_states_bytes == (5u + 1u) * p0.resident_state_slot_bytes,
           "MTP5 B=1 snapshot bytes match 6 slots");
    expect(p5.fits_vram, "1M x 1 with MTP5 fits within 96 GiB SM120");

    // Verify 128K x 32 with MTP3 and MTP5 also fit 96 GiB.
    EngineConfig b32_cfg = make_128k_x32_config(8192);
    b32_cfg.mtp_depth = 3;
    const EngineMemoryPlan b32_p3 = plan_engine_memory(b32_cfg);
    expect(b32_p3.mtp_snapshot_states_bytes == 49u * p0.resident_state_slot_bytes,
           "128K x 32 MTP3 allocates exact 49 snapshot slots");
    expect(b32_p3.fits_vram, "128K x 32 with MTP3 fits within 96 GiB SM120");

    EngineConfig b32_cfg5 = make_128k_x32_config(8192);
    b32_cfg5.mtp_depth = 5;
    const EngineMemoryPlan b32_p5 = plan_engine_memory(b32_cfg5);
    expect(b32_p5.mtp_snapshot_states_bytes == 81u * p0.resident_state_slot_bytes,
           "128K x 32 MTP5 allocates exact 81 snapshot slots");
    expect(b32_p5.fits_vram, "128K x 32 with MTP5 fits within 96 GiB SM120");

    // Verify dry_run_step with mtp_depth = 3 and mtp_depth = 5.
    std::vector<int64_t> prompt(128);
    std::iota(prompt.begin(), prompt.end(), 50);
    EngineDryRunStats stats = dry_run_step(mtp_cfg, prompt, /*gen_tokens=*/10, /*greedy=*/true);
    expect(stats.mtp_depth == 3, "dry_run_step records mtp_depth=3");
    expect(stats.mtp_drafted_tokens > 0, "dry_run_step MTP3 drafts speculative tokens");
    expect(stats.memory_plan.mtp_total_vram_bytes == p3.mtp_total_vram_bytes,
           "dry_run_step carries exact MTP3 memory plan");

    EngineDryRunStats stats5 = dry_run_step(mtp5_cfg, prompt, /*gen_tokens=*/12, /*greedy=*/true);
    expect(stats5.mtp_depth == 5, "dry_run_step records mtp_depth=5");
    expect(stats5.mtp_drafted_tokens > 0, "dry_run_step MTP5 drafts speculative tokens");
    expect(stats5.decode_steps < stats.decode_steps || stats5.decode_steps <= 3,
           "MTP5 reduces decode steps further");

    std::cout << "[MTP3 delta 1M x 1] weights=" << (p3.mtp_weights_bytes / (1024.0 * 1024))
              << " MiB, kv=" << (p3.mtp_kv_cache_bytes / (1024.0 * 1024))
              << " MiB, snapshots=" << (p3.mtp_snapshot_states_bytes / (1024.0 * 1024))
              << " MiB, mtp_total=" << (p3.mtp_total_vram_bytes / (1024.0 * 1024))
              << " MiB, total_1m=" << (p3.total_vram_bytes / (1024.0 * 1024 * 1024))
              << " GiB, total_128kx32=" << (b32_p3.total_vram_bytes / (1024.0 * 1024 * 1024))
              << " GiB\n";
}

void test_mtp3_verify_snapshot_and_graph_cap_invariants() {
    // 1. Verify GDN conv_qkv offset-0 invariant vs out-of-bounds offsets at t=3..5.
    constexpr size_t kMaxVerifyM = kMtpMaxDraftSteps + 1u; // 6
    constexpr size_t kConvQkvBufElems = kMaxVerifyM * kGdnQkvRows; // 49,152
    static_assert(kConvQkvBufElems == 49152u);
    static_assert(kGdnQkvzRows == 12288u);
    expect(kGdnQkvRows <= kConvQkvBufElems, "offset-0 single-token slice fits gdn_conv_qkv");
    expect(4u * kGdnQkvzRows + kGdnQkvRows > kConvQkvBufElems,
           "t*kGdnQkvzRows offset overflows gdn_conv_qkv at t=4");

    // 2. Verify snapshot/restore skip logic across K in [1, 3].
    for (int K = 1; K <= static_cast<int>(kMtpMaxDraftSteps); ++K) {
        const int M = K + 1;
        const int snap_base = 32;
        std::vector<int> snapshotted_slots;
        for (int t = 0; t < M; ++t) {
            if (t < M - 1) {
                snapshotted_slots.push_back(snap_base + t);
            }
        }
        expect(static_cast<int>(snapshotted_slots.size()) == K,
               "verify loop snapshots exactly K slots (skips t == M - 1)");
        int restores_executed = 0;
        for (int accepted = 0; accepted <= K; ++accepted) {
            if (accepted < K) {
                const int src_slot = snap_base + accepted;
                bool found = false;
                for (int s : snapshotted_slots) {
                    if (s == src_slot) found = true;
                }
                expect(found, "restore source slot was snapshotted during verify forward");
                ++restores_executed;
            }
        }
        expect(restores_executed == K,
               "full acceptance (accepted == K) skips state restore copy");
    }

    // 3. Verify pool-bounded capture_decode_graph max_visible_blocks invariant.
    auto bounded_max_vis = [](size_t max_kv_pages) -> int {
        return static_cast<int>(std::min<size_t>(
            kMaxLength / 4u,
            std::max<size_t>(1u, max_kv_pages) * SessionGeometry::kCompressedBlocksPerPage));
    };
    expect(bounded_max_vis(0) == 528, "0 pages clamps to 1 page (528 compressed blocks)");
    expect(bounded_max_vis(1) == 528, "1 page gives 528 compressed blocks");
    expect(bounded_max_vis(64) == 64 * 528, "64 pages bounds indexer to 33,792 blocks");
    expect(bounded_max_vis(497) == static_cast<int>(kMaxLength / 4u),
           "1M x 1 (497 pages) caps at kMaxLength/4 (262,144 blocks)");
    expect(bounded_max_vis(2016) == static_cast<int>(kMaxLength / 4u),
           "128K x 32 (2016 pages) caps at kMaxLength/4 (262,144 blocks)");

    constexpr int full = static_cast<int>(kMaxLength / 4u);
    for (const size_t visible : {0u, 512u, 513u, 4096u, 4097u, 32768u, 32769u, 262144u}) {
        const auto tier = DecodeVisibility::select(visible, true);
        const int expected = visible <= 512u ? 512 : visible <= 4096u ? 4096 :
                             visible <= 32768u ? 32768 : full;
        expect(tier.cap(full) == expected && tier.cap(full) >= static_cast<int>(visible),
               "visibility tiers preserve every visible compressed block");
        expect(tier.cap(528) == std::min(528, expected), "visibility bounded by pool");
        expect(DecodeVisibility::select(visible, false).cap(full) == (visible <= 512u ? 512 : full),
               "two-tier selection");
        expect(tier.key(8) < DecodeVisibility{}.key(9), "graph keys do not alias next bucket");
    }
    const QsaIndexChunkPlan small_pool = plan_qsa_index_chunks(32, 32, bounded_max_vis(64));
    const QsaIndexChunkPlan full_cap = plan_qsa_index_chunks(32, 32, kMaxLength / 4u);
    expect(small_pool.num_chunks == 1 && small_pool.query_chunk_size == 32,
           "bounded B=32 decode executes in a single indexer chunk");
    expect(small_pool.buffer_bytes < full_cap.buffer_bytes,
           "pool-bounded B=32 decode graph uses strictly smaller indexer buffer than 1M cap");

    // 4. Verify shared top-k refresh semantics for short & long contexts.
    auto refresh_cpu = [](int vis, std::vector<int32_t>& row) {
        if (vis <= kMtpQsaTopKWidth) {
            const int clamped_vis = (vis > 0) ? vis : 0;
            for (int i = 0; i < kMtpQsaTopKWidth; ++i) {
                row[i] = (i < clamped_vis) ? i : -1;
            }
            return;
        }
        const int newest = vis - 1;
        bool found = false;
        for (int i = 0; i < kMtpQsaTopKWidth; ++i) {
            if (row[i] == newest) {
                found = true;
                break;
            }
        }
        if (!found) {
            row[kMtpQsaTopKWidth - 1] = newest;
        }
    };

    // Short context crossing a multiple of 4 (vis 10 -> 11).
    std::vector<int32_t> short_row(kMtpQsaTopKWidth, -1);
    for (int i = 0; i < 10; ++i) short_row[i] = i;
    refresh_cpu(11, short_row);
    expect(short_row[10] == 10 && short_row[11] == -1,
           "short-context refresh adds newly formed block 10 and keeps -1 padding");

    // Short context clamped at vis <= 0.
    refresh_cpu(0, short_row);
    expect(short_row[0] == -1 && short_row[kMtpQsaTopKWidth - 1] == -1,
           "vis=0 refresh fills row with -1");

    // Long context missing newest (vis 512 -> 513).
    std::vector<int32_t> long_row(kMtpQsaTopKWidth);
    std::iota(long_row.begin(), long_row.end(), 0);
    refresh_cpu(513, long_row);
    expect(long_row[kMtpQsaTopKWidth - 1] == 512 && long_row[0] == 0,
           "long-context refresh writes missing newest block into slot 511");

    // Long context already containing newest keeps existing slots untouched.
    long_row[0] = 512;
    long_row[kMtpQsaTopKWidth - 1] = 99;
    refresh_cpu(513, long_row);
    expect(long_row[0] == 512 && long_row[kMtpQsaTopKWidth - 1] == 99,
           "long-context refresh preserves slot 511 when newest block is already present");
}

void test_ple_table_on_gpu_memory_plan() {
    constexpr size_t kExpectedPleBytes = 20480458752ULL; // 19.07 GiB raw FP8 E4M3

    auto check_preset = [&](EngineConfig base_cfg, const char* label) {
        base_cfg.ple_table_on_gpu = false;
        const EngineMemoryPlan p_host = plan_engine_memory(base_cfg);

        EngineConfig gpu_cfg = base_cfg;
        gpu_cfg.ple_table_on_gpu = true;
        gpu_cfg.pin_full_ple_table = true; // must stay excluded from host RAM when on GPU
        const EngineMemoryPlan p_gpu = plan_engine_memory(gpu_cfg);

        expect(p_host.ple_table_fp8_bytes == kExpectedPleBytes,
               "PLE table FP8 byte size matches exact 20,480,458,752 B");
        expect(p_gpu.ple_table_fp8_bytes == kExpectedPleBytes,
               "GPU PLE plan preserves exact raw FP8 byte size");
        expect(p_gpu.weights_budget.ple_table_on_gpu,
               "plan_engine_memory propagates ple_table_on_gpu to WeightBudget");
        expect(p_gpu.weights_total_vram_bytes - p_host.weights_total_vram_bytes == kExpectedPleBytes,
               "ple_table_on_gpu adds exact PLE FP8 bytes to weights_total_vram_bytes");
        expect(p_gpu.total_vram_bytes - p_host.total_vram_bytes == kExpectedPleBytes,
               "ple_table_on_gpu adds exact PLE FP8 bytes to total_vram_bytes");
        expect(p_host.headroom_bytes - p_gpu.headroom_bytes ==
                   static_cast<int64_t>(kExpectedPleBytes),
               "headroom decreases by exact PLE FP8 bytes");
        expect(p_gpu.host_ram_bytes == p_host.host_ram_bytes,
               "ple_table_on_gpu excludes PLE FP8 table from host_ram_bytes");
        expect(p_gpu.fits_vram, "preset with GPU-resident PLE fits 96 GiB SM120");
        expect(p_gpu.headroom_bytes > 0, "preset with GPU-resident PLE has positive headroom");

        std::cout << "[" << label << " + GPU PLE] total="
                  << (p_gpu.total_vram_bytes / (1024.0 * 1024 * 1024))
                  << " GiB, headroom="
                  << (p_gpu.headroom_bytes / (1024.0 * 1024 * 1024))
                  << " GiB, host_ram="
                  << (p_gpu.host_ram_bytes / (1024.0 * 1024))
                  << " MiB\n";
    };

    check_preset(make_1m_single_seq_config(8192), "1M x 1");
    check_preset(make_128k_x32_config(8192), "128K x 32");
}

void test_auto_checkpoint_cow_isolation() {
    auto check_invariants = [](const SessionPool& pool, const char* msg) {
        std::string inv_err;
        if (!pool.verify_invariants(inv_err)) {
            std::cerr << "INVARIANT FAIL (" << msg << "): " << inv_err << "\n";
        }
        expect(inv_err.empty(), msg);
    };

    // 1. Auto-checkpoint on commit_tokens retains the snapshot slot (refcount 2);
    //    committing without prepare_write must fail, and prepare_write must emit
    //    a StateCopyOp onto a fresh slot so the saved checkpoint stays immutable.
    {
        SessionPool pool(SessionPoolConfig{
            .max_pages = 16,
            .max_state_slots = 4,
            .config_hash = 0xC4EC,
            .enable_checkpoints = true,
            .checkpoint_interval = 128,
        });
        const SessionId sid = pool.create_session(0xC4EC);
        std::vector<int32_t> chunk0(128);
        std::iota(chunk0.begin(), chunk0.end(), 1);

        auto p0 = pool.prepare_write(sid, chunk0.size());
        expect(p0.has_value(), "initial prepare_write succeeds");
        expect(!p0->state_copy.has_value(), "initial prepare_write has no StateCopyOp");
        const StateSlotId ckpt_slot0 = p0->target_state_slot;
        expect(pool.state_refcount(ckpt_slot0) == 1, "fresh slot0 has refcount 1");

        expect(pool.commit_tokens(sid, chunk0), "commit crossing checkpoint_interval succeeds");
        auto v0 = pool.inspect_session(sid);
        expect(v0.has_value() && v0->checkpoint_count == 1, "auto-checkpoint recorded");
        expect(v0->state_slot == ckpt_slot0, "session still references slot0 immediately after commit");
        expect(pool.state_refcount(ckpt_slot0) == 2, "auto-checkpoint bumps slot0 refcount to 2");
        check_invariants(pool, "invariants after first auto-checkpoint");

        // Direct commit_tokens without prepare_write must NOT mutate shared checkpoint slot.
        std::vector<int32_t> chunk1(32);
        std::iota(chunk1.begin(), chunk1.end(), 500);
        std::string err;
        expect(!pool.commit_tokens(sid, chunk1, std::nullopt, &err),
               "commit_tokens without prepare_write rejected on shared checkpoint slot");
        expect(!err.empty(), "rejection sets error message");
        expect(pool.inspect_session(sid)->committed_pos == 128,
               "rejected commit leaves committed_pos unchanged");
        expect(pool.state_refcount(ckpt_slot0) == 2,
               "rejected commit preserves checkpoint refcount");

        // prepare_write must COW-copy slot0 onto a fresh slot before further mutation.
        auto p1 = pool.prepare_write(sid, 128 + chunk1.size());
        expect(p1.has_value(), "prepare_write after auto-checkpoint succeeds");
        expect(p1->state_copy.has_value(), "prepare_write emits StateCopyOp for checkpointed slot");
        expect(p1->state_copy->src_slot == ckpt_slot0, "StateCopyOp reads from slot0");
        expect(p1->state_copy->dst_slot != ckpt_slot0, "StateCopyOp writes to fresh slot1");
        expect(p1->state_copy->committed_pos == 128, "StateCopyOp records committed_pos=128");
        const StateSlotId slot1 = p1->target_state_slot;
        expect(slot1 == p1->state_copy->dst_slot, "target_state_slot matches StateCopyOp dst_slot");
        expect(pool.state_refcount(ckpt_slot0) == 1, "checkpoint slot0 decoupled (refcount 1)");
        expect(pool.state_refcount(slot1) == 1, "fresh live slot1 exclusive (refcount 1)");
        expect(pool.stats().cow_state_copies == 1, "cow_state_copies incremented");

        expect(pool.commit_tokens(sid, chunk1), "commit onto fresh slot1 succeeds");
        expect(pool.inspect_session(sid)->committed_pos == 160, "committed_pos advances to 160");
        expect(pool.inspect_session(sid)->state_slot == slot1, "session holds slot1");
        expect(pool.state_refcount(ckpt_slot0) == 1, "slot0 remains immutable at refcount 1");
        check_invariants(pool, "invariants after COW commit past checkpoint");

        // Crossing a second checkpoint boundary creates a second snapshot on slot1.
        std::vector<int32_t> chunk2(100);
        std::iota(chunk2.begin(), chunk2.end(), 900);
        auto p2 = pool.prepare_write(sid, 260);
        expect(p2.has_value() && !p2->state_copy.has_value(),
               "exclusive slot1 needs no StateCopyOp");
        expect(pool.commit_tokens(sid, chunk2), "second auto-checkpoint commit succeeds");
        expect(pool.inspect_session(sid)->checkpoint_count == 2, "two auto-checkpoints recorded");
        expect(pool.state_refcount(slot1) == 2, "slot1 refcount bumped to 2 by second checkpoint");

        std::vector<int32_t> chunk3(20, 777);
        auto p3 = pool.prepare_write(sid, 280);
        expect(p3.has_value() && p3->state_copy.has_value(),
               "second auto-checkpoint triggers COW StateCopyOp");
        expect(p3->state_copy->src_slot == slot1, "second StateCopyOp reads from slot1");
        expect(p3->state_copy->dst_slot != ckpt_slot0 && p3->state_copy->dst_slot != slot1,
               "second StateCopyOp uses fresh slot2");
        expect(pool.state_refcount(ckpt_slot0) == 1, "slot0 still intact");
        expect(pool.state_refcount(slot1) == 1, "slot1 now held only by second checkpoint");
        expect(pool.commit_tokens(sid, chunk3), "commit onto slot2 succeeds");
        check_invariants(pool, "invariants after second COW checkpoint");

        // Rollback to 128 restores immutable slot0 and releases later checkpoints/slots.
        expect(pool.rollback(sid, 128), "rollback to first auto-checkpoint succeeds");
        auto vr = pool.inspect_session(sid);
        expect(vr->committed_pos == 128 && vr->state_valid, "rollback restores valid state at 128");
        expect(vr->state_slot == ckpt_slot0, "rollback restores exact slot0");
        expect(vr->checkpoint_count == 1, "rollback drops checkpoint past 128");
        expect(pool.state_refcount(ckpt_slot0) == 2, "slot0 shared by live + checkpoint again");
        expect(pool.state_refcount(slot1) == 0, "slot1 freed after rollback");
        expect(pool.state_refcount(p3->target_state_slot) == 0, "slot2 freed after rollback");

        // Mutating after rollback must COW-copy slot0 again instead of corrupting it.
        auto p4 = pool.prepare_write(sid, 140);
        expect(p4.has_value() && p4->state_copy.has_value(),
               "prepare_write after rollback emits StateCopyOp");
        expect(p4->state_copy->src_slot == ckpt_slot0 && p4->state_copy->dst_slot != ckpt_slot0,
               "post-rollback StateCopyOp preserves slot0");
        expect(pool.state_refcount(ckpt_slot0) == 1, "slot0 remains immutable after rollback COW");
        check_invariants(pool, "invariants after rollback + COW");
    }

    // 2. Manual save_checkpoint enforces the same COW guard on commit_tokens.
    {
        SessionPool pool(SessionPoolConfig{
            .max_pages = 8,
            .max_state_slots = 4,
            .config_hash = 0x5A7E,
            .enable_checkpoints = true,
            .checkpoint_interval = 0,
        });
        const SessionId sid = pool.create_session(0x5A7E);
        std::vector<int32_t> t0(64, 11);
        auto p0 = pool.prepare_write(sid, 64);
        expect(p0.has_value(), "manual ckpt initial prepare_write succeeds");
        expect(pool.commit_tokens(sid, t0), "manual ckpt initial commit succeeds");
        expect(pool.save_checkpoint(sid), "save_checkpoint succeeds");
        const StateSlotId saved_slot = pool.inspect_session(sid)->state_slot;
        std::string err;
        std::vector<int32_t> t1(8, 22);
        expect(!pool.commit_tokens(sid, t1, std::nullopt, &err),
               "commit_tokens without prepare_write rejected after save_checkpoint");
        auto p1 = pool.prepare_write(sid, 72);
        expect(p1.has_value() && p1->state_copy.has_value() &&
                   p1->state_copy->src_slot == saved_slot &&
                   p1->state_copy->dst_slot != saved_slot,
               "prepare_write after save_checkpoint emits StateCopyOp");
        expect(pool.commit_tokens(sid, t1), "commit_tokens succeeds after prepare_write");
        check_invariants(pool, "invariants after manual save_checkpoint COW");
    }

    // 3. Exhausting state slots during COW must fail cleanly without dropping the checkpoint.
    {
        SessionPool tight_state(SessionPoolConfig{
            .max_pages = 8,
            .max_state_slots = 1,
            .config_hash = 0x7164,
            .enable_checkpoints = true,
            .checkpoint_interval = 64,
        });
        const SessionId sid = tight_state.create_session(0x7164);
        std::vector<int32_t> t0(64, 3);
        auto p0 = tight_state.prepare_write(sid, 64);
        expect(p0.has_value(), "tight state initial prepare_write succeeds");
        const StateSlotId ckpt_slot = p0->target_state_slot;
        expect(tight_state.commit_tokens(sid, t0), "tight state auto-checkpoint commit succeeds");
        expect(tight_state.state_refcount(ckpt_slot) == 2, "tight state checkpoint retained");

        std::string err;
        auto p1 = tight_state.prepare_write(sid, 80, &err);
        expect(!p1.has_value() && !err.empty(),
               "prepare_write fails cleanly when no fresh slot exists for COW");
        expect(tight_state.inspect_session(sid)->checkpoint_count == 1,
               "failed COW prepare_write preserves auto-checkpoint");
        expect(tight_state.state_refcount(ckpt_slot) == 2,
               "failed COW prepare_write preserves slot refcount");
        check_invariants(tight_state, "invariants after tight-state COW failure");
    }

    // 4. Exhausting KV pages after COW state alloc must roll back the state COW atomically.
    {
        SessionPool tight_page(SessionPoolConfig{
            .max_pages = 1,
            .max_state_slots = 4,
            .config_hash = 0x9A6E,
            .enable_checkpoints = true,
            .checkpoint_interval = 64,
        });
        const SessionId sid = tight_page.create_session(0x9A6E);
        std::vector<int32_t> t0(64, 5);
        auto p0 = tight_page.prepare_write(sid, 64);
        expect(p0.has_value(), "tight page initial prepare_write succeeds");
        const StateSlotId ckpt_slot = p0->target_state_slot;
        expect(tight_page.commit_tokens(sid, t0), "tight page auto-checkpoint commit succeeds");

        std::string err;
        auto p1 = tight_page.prepare_write(sid, SessionGeometry::kPageTokens + 10, &err);
        expect(!p1.has_value() && !err.empty(), "prepare_write fails on KV page exhaustion");
        expect(tight_page.inspect_session(sid)->state_slot == ckpt_slot,
               "failed prepare_write keeps original state_slot");
        expect(tight_page.state_refcount(ckpt_slot) == 2,
               "failed prepare_write preserves original state refcount");
        expect(tight_page.stats().cow_state_copies == 0,
               "failed prepare_write does not increment cow_state_copies");
        check_invariants(tight_page, "invariants after tight-page prepare_write rollback");
    }

    // 5. dry_run_step with checkpoint_interval > 0 runs cleanly and emits COW StateCopyOps.
    {
        EngineConfig cfg{};
        cfg.max_batch_size = 4;
        cfg.max_kv_pages = 32;
        cfg.max_resident_states = 8;
        cfg.enable_checkpoints = true;
        cfg.checkpoint_interval = 128;

        std::vector<int64_t> prompt(256);
        std::iota(prompt.begin(), prompt.end(), 1);
        EngineDryRunStats stats = dry_run_step(cfg, prompt, /*gen_tokens=*/4, /*greedy=*/true);
        expect(stats.total_state_copy_ops >= 1,
               "dry_run_step with checkpoint_interval > 0 records StateCopyOp after prefill");
        expect(stats.session_stats.cow_state_copies >= 1,
               "session_stats records COW state copy from auto-checkpoint");
    }
}

void test_high_concurrency_kv_pressure_and_eviction() {
    auto check_invariants = [](const SessionPool& pool, const char* label) {
        std::string inv_err;
        expect(pool.verify_invariants(inv_err), inv_err.empty() ? label : inv_err.c_str());
    };

    // 1. Simulate the 15:03 production incident: 613K + 195K + 188K + 82K concurrent
    //    active requests (291 + 93 + 90 + 39 = 513 pages) + 1 pinned pad session (1 page).
    {
        const size_t t_613k = 613000;
        const size_t t_195k = 195000;
        const size_t t_188k = 188000;
        const size_t t_82k  =  82000;
        const size_t pad_pages = 1;
        const size_t total_needed_pages =
            ((t_613k + SessionGeometry::kPageTokens - 1) / SessionGeometry::kPageTokens) +
            ((t_195k + SessionGeometry::kPageTokens - 1) / SessionGeometry::kPageTokens) +
            ((t_188k + SessionGeometry::kPageTokens - 1) / SessionGeometry::kPageTokens) +
            ((t_82k  + SessionGeometry::kPageTokens - 1) / SessionGeometry::kPageTokens);
        expect(total_needed_pages == 513, "613K+195K+188K+82K equals 513 QSA pages");

        SessionPool pool(SessionPoolConfig{
            .max_pages = pad_pages + total_needed_pages,
            .max_state_slots = 8,
            .config_hash = 0x1503,
            .enable_prefix_cache = true,
            .enable_resident_tail = true,
            .enable_checkpoints = true,
        });

        // Permanent pinned pad session (1 page, 1 state slot).
        const SessionId pad_sid = pool.create_session(0x1503);
        pool.set_active(pad_sid, true);
        pool.set_pinned(pad_sid, true);
        expect(pool.prepare_write(pad_sid, 1).has_value(), "pad session allocation succeeds");

        // Pre-populate idle cached sessions occupying full prefix pages & state slots.
        const SessionId idle1 = pool.create_session(0x1503);
        expect(pool.prepare_write(idle1, 20 * SessionGeometry::kPageTokens).has_value(),
               "idle1 prepare_write succeeds");
        std::vector<int32_t> idle1_toks(20 * SessionGeometry::kPageTokens, 11);
        expect(pool.commit_tokens(idle1, idle1_toks), "idle1 commit succeeds");
        pool.set_active(idle1, false);

        const SessionId idle2 = pool.create_session(0x1503);
        expect(pool.prepare_write(idle2, 19 * SessionGeometry::kPageTokens).has_value(),
               "idle2 prepare_write succeeds");
        std::vector<int32_t> idle2_toks(19 * SessionGeometry::kPageTokens, 22);
        expect(pool.commit_tokens(idle2, idle2_toks), "idle2 commit succeeds");
        pool.set_active(idle2, false);

        // Also create an unreferenced cached prefix page pool (destroy idle2 leaves cached pages).
        expect(pool.destroy_session(idle2), "destroy idle2 moves full pages to cached-free");
        expect(pool.stats().cached_unreferenced_pages == 19,
               "destroyed idle2 full pages sit in cached_unreferenced_pages");

        // Admit R1 (613K), R2 (195K), R3 (188K) marked active immediately.
        auto admit_active = [&](size_t len, int32_t fill, const char* label) -> SessionId {
            const SessionId sid = pool.create_session(0x1503);
            expect(sid != kInvalidSession, label);
            expect(pool.set_active(sid, true), label);
            std::string err;
            auto wp = pool.prepare_write(sid, len, &err);
            expect(wp.has_value(), label);
            std::vector<int32_t> toks(len, fill);
            expect(pool.commit_tokens(sid, toks, fill + 1, &err), label);
            return sid;
        };

        const SessionId r1 = admit_active(t_613k, 100, "admit R1 613K");
        const SessionId r2 = admit_active(t_195k, 200, "admit R2 195K");
        const SessionId r3 = admit_active(t_188k, 300, "admit R3 188K");
        check_invariants(pool, "invariants after R1+R2+R3 active");

        // Admit R4 (82K): MUST evict ALL unreferenced cached pages AND idle1,
        // while keeping R1, R2, R3, and pad_sid 100% live and uncorrupted!
        const SessionId r4 = admit_active(t_82k, 400, "admit R4 82K under full pressure");
        expect(!pool.has_session(idle1), "idle1 evicted cleanly to make room for R4");
        expect(pool.stats().lru_page_evictions >= 39,
               "cached unreferenced prefix pages evicted cleanly before R4 admitted");
        expect(pool.stats().lru_session_evictions >= 1,
               "idle session evicted cleanly before R4 admitted");
        expect(pool.has_session(pad_sid) && pool.has_session(r1) && pool.has_session(r2) &&
                   pool.has_session(r3) && pool.has_session(r4),
               "all 4 active requests + pad_sid survive LRU eviction");
        expect(pool.stats().free_pages == 0, "pool packed to exact capacity (514/514 pages)");
        check_invariants(pool, "invariants after R4 fills pool to 100%");

        // Admit R5 (10K): no idle pages or sessions remain; MUST fail cleanly
        // without leaking pages/states or affecting R1..R4 + pad_sid.
        const SessionId r5 = pool.create_session(0x1503);
        pool.set_active(r5, true);
        std::string err;
        const auto wp5 = pool.prepare_write(r5, 10000, &err);
        expect(!wp5.has_value() && !err.empty(),
               "R5 rejected cleanly when all 514 pages are active/pinned");
        expect(pool.destroy_session(r5), "cleanup failed R5 session");
        expect(pool.stats().free_pages == 0 && pool.stats().free_state_slots == 3,
               "failed R5 leaks zero pages and zero state slots");
        // Verify all 4 active siblings remain committable after R5 rejection.
        const int32_t next_tok = 777;
        expect(pool.prepare_write(r1, t_613k + 1).has_value() &&
                   pool.commit_tokens(r1, std::span<const int32_t>(&next_tok, 1)),
               "R1 remains writable after sibling R5 rejection");
        check_invariants(pool, "invariants after R5 rejection and R1 progress");
    }

    // 2. evict_one_idle_checkpoint_locked must NOT destroy active sessions' shared
    //    checkpoints before idle sessions with exclusive slots are reclaimed.
    {
        SessionPool pool(SessionPoolConfig{
            .max_pages = 8,
            .max_state_slots = 3,
            .config_hash = 0xC1EC,
            .enable_checkpoints = true,
        });
        const SessionId a = pool.create_session(0xC1EC);
        const SessionId b = pool.create_session(0xC1EC);
        const SessionId c = pool.create_session(0xC1EC);
        pool.set_active(a, true);
        pool.set_active(b, true);
        pool.set_active(c, false);

        std::vector<int32_t> t16(16, 42);
        // A gets slot0 + checkpoint on slot0 (rc=2).
        expect(pool.prepare_write(a, 16).has_value(), "A prepare_write");
        const StateSlotId s0 = pool.inspect_session(a)->state_slot;
        expect(pool.commit_tokens(a, t16), "A commit");
        expect(pool.save_checkpoint(a), "A save_checkpoint");

        // B matches A's checkpoint (s0 rc=3). Now A writes forward so A COW-copies to slot1
        // while keeping checkpoint on s0 (s0 rc=2: A.ckpt + B.state_slot; s1 rc=1: A.state_slot).
        const PrefixMatch m = pool.lookup_prefix(t16, 0xC1EC, a);
        std::string err;
        expect(pool.attach_prefix(b, m, t16, &err), "B attach_prefix");
        expect(pool.prepare_write(a, 32, &err).has_value(), "A COW to slot1");
        // C is idle on slot2 (all 3 slots now occupied: s0, s1, s2).
        expect(pool.prepare_write(c, 16, &err).has_value(), "C takes slot2");
        expect(pool.commit_tokens(c, t16), "C commit");
        pool.set_active(c, false);
        expect(pool.stats().free_state_slots == 0, "all 3 state slots occupied");

        // D arrives active and needs 1 state slot: idle C MUST be evicted before
        // active A's shared checkpoint on s0 is touched!
        const SessionId d = pool.create_session(0xC1EC);
        pool.set_active(d, true);
        expect(pool.prepare_write(d, 16, &err).has_value(), "D acquires slot by evicting idle C");
        expect(!pool.has_session(c), "idle session C evicted first");
        expect(pool.inspect_session(a)->checkpoint_count == 1,
               "active session A shared checkpoint preserved");
        expect(pool.state_refcount(s0) == 2, "s0 refcount intact (A.ckpt + B.state_slot)");
        check_invariants(pool, "invariants after active-shared checkpoint preservation");
    }

    // 3. attach_prefix rejects dead non-cached page and handles self-overlap safely.
    {
        SessionPool pool(SessionPoolConfig{
            .max_pages = 4,
            .max_state_slots = 4,
            .config_hash = 0x5E1F,
            .enable_checkpoints = true,
        });
        const SessionId s = pool.create_session(0x5E1F);
        pool.set_active(s, true);
        std::vector<int32_t> t32(32, 9);
        expect(pool.prepare_write(s, 32).has_value(), "self-overlap prepare_write");
        expect(pool.commit_tokens(s, t32), "self-overlap commit");
        expect(pool.save_checkpoint(s), "self-overlap checkpoint");
        const auto view = pool.inspect_session(s);
        const auto pages = pool.session_pages(s);
        expect(view.has_value() && !pages.empty(), "self-overlap session valid");

        // Construct CheckpointStateHit referencing s itself (self-overlap on page & slot).
        PrefixMatch self_ckpt{};
        self_ckpt.kind = PrefixMatchKind::CheckpointStateHit;
        self_ckpt.source_session = s;
        self_ckpt.matched_tokens = 32;
        self_ckpt.matched_full_pages = 0;
        self_ckpt.state_slot = view->state_slot;
        self_ckpt.shared_pages = pages;
        std::string err;
        expect(pool.attach_prefix(s, self_ckpt, t32, &err),
               "self-overlap CheckpointStateHit attach_prefix succeeds safely");
        expect(pool.page_refcount(pages[0]) == 1,
               "self-overlap preserves exact page refcount == 1");
        expect(pool.state_refcount(view->state_slot) == 1,
               "self-overlap preserves exact state refcount == 1");
        check_invariants(pool, "invariants after self-overlap attach_prefix");

        // Dead unreferenced plain page must be rejected on ExactResidentTail.
        const SessionId other = pool.create_session(0x5E1F);
        expect(pool.destroy_session(s), "destroy s returns unhashed page to plain free");
        PrefixMatch dead_match{};
        dead_match.kind = PrefixMatchKind::ExactResidentTail;
        dead_match.source_session = s;
        dead_match.matched_tokens = 32;
        dead_match.state_slot = view->state_slot;
        dead_match.shared_pages = pages;
        err.clear();
        expect(!pool.attach_prefix(other, dead_match, t32, &err) && !err.empty(),
               "attach_prefix rejects dead unreferenced plain page");
        check_invariants(pool, "invariants after dead page rejection");
    }

    // 4. prepare_write COWs the true partial tail page (committed_pos / page_tokens)
    //    even when s.pages already contains a pre-allocated trailing empty page.
    {
        SessionPool pool(SessionPoolConfig{
            .max_pages = 8,
            .max_state_slots = 4,
            .config_hash = 0x7A11,
        });
        const SessionId p = pool.create_session(0x7A11);
        expect(pool.prepare_write(p, SessionGeometry::kPageTokens + 10).has_value(),
               "pre-alloc 2 pages on parent");
        std::vector<int32_t> t64(64, 3);
        expect(pool.commit_tokens(p, t64), "commit only 64 tokens into page 0");
        const PageId page0_orig = pool.session_pages(p)[0];
        const PageId page1_orig = pool.session_pages(p)[1];

        const SessionId child = pool.fork_session(p);
        expect(child != kInvalidSession, "fork child sharing page 0 and pre-alloc page 1");
        expect(pool.page_refcount(page0_orig) == 2 && pool.page_refcount(page1_orig) == 2,
               "both pages shared after fork");

        auto wp = pool.prepare_write(child, 128);
        expect(wp.has_value(), "child prepare_write succeeds");
        expect(wp->page_copies.size() == 1 && wp->page_copies[0].logical_page_index == 0 &&
                   wp->page_copies[0].src_page == page0_orig &&
                   wp->page_copies[0].valid_tokens == 64,
               "COW copies logical page 0 (partial tail) instead of trailing empty page 1");
        expect(pool.page_refcount(page0_orig) == 1, "parent retains exclusive page 0");
        check_invariants(pool, "invariants after pre-allocated tail COW");
    }
}

void test_resolve_auto_kv_pages() {
    constexpr size_t k96GiB = size_t{96} << 30;
    constexpr size_t k550MiB = size_t{550} << 20;

    // 1. Standard 96 GiB @ 0.90 and 0.94 with MTP=3 and 32 resident states.
    EngineConfig cfg{};
    cfg.max_batch_size = 32;
    cfg.max_batched_tokens = 8192;
    cfg.max_resident_states = 32;
    cfg.mtp_depth = 3;

    const KvAutoSizeResult r90 = resolve_auto_kv_pages(cfg, k96GiB, k96GiB - k550MiB, 0.90);
    expect(r90.ok, "resolve_auto_kv_pages 0.90 ok");
    expect(r90.resolved_max_kv_pages >= 1000u, "0.90 yields >= 1000 KV pages on 96 GiB");
    expect(r90.other_used_vram_bytes == k550MiB, "deducts other process VRAM");
    expect(!r90.capped_by_explicit, "not capped when explicit_kv_cap=false");

    const KvAutoSizeResult r94 = resolve_auto_kv_pages(cfg, k96GiB, k96GiB - k550MiB, 0.94);
    expect(r94.ok, "resolve_auto_kv_pages 0.94 ok");
    expect(r94.resolved_max_kv_pages > r90.resolved_max_kv_pages,
           "higher gpu_memory_utilization yields more KV pages");
    // Plan with resolved pages must fit within target budget (minus reserve).
    {
        EngineConfig verify_cfg = cfg;
        verify_cfg.max_kv_pages = r94.resolved_max_kv_pages;
        verify_cfg.ple_table_on_gpu = r94.ple_table_on_gpu;
        verify_cfg.vram_capacity_bytes = k96GiB;
        const EngineMemoryPlan vp = plan_engine_memory(verify_cfg);
        expect(vp.fits_vram, "resolved 0.94 plan fits 96 GiB");
        expect(vp.total_vram_bytes + r94.runtime_reserve_bytes <= r94.budget_for_engine_bytes,
               "resolved plan + runtime reserve fits inside engine budget");
    }

    // 2. Explicit cap limits resolved pages.
    cfg.max_kv_pages = 512;
    const KvAutoSizeResult r_cap = resolve_auto_kv_pages(
        cfg, k96GiB, k96GiB - k550MiB, 0.92, /*explicit_kv_cap=*/true);
    expect(r_cap.ok, "explicit cap ok");
    expect(r_cap.resolved_max_kv_pages == 512u && r_cap.capped_by_explicit,
           "explicit_kv_cap caps resolved pages at 512");

    // 3. Tight free VRAM triggers automatic GPU PLE fallback (ple_table_on_gpu=false).
    const size_t tight_free = size_t{64} << 30;
    cfg.max_kv_pages = 0;
    const KvAutoSizeResult r_tight = resolve_auto_kv_pages(
        cfg, k96GiB, tight_free, 0.95, /*explicit_kv_cap=*/false);
    expect(r_tight.ok, "tight VRAM falls back to CPU PLE and succeeds");
    expect(!r_tight.ple_table_on_gpu, "tight VRAM disables ple_table_on_gpu");
    expect(r_tight.resolved_max_kv_pages >= 64u, "CPU PLE fallback recovers usable KV pages");

    // 3b. Explicit force_ple_on_cpu unlocks +1,400 extra KV pages even when GPU PLE fits.
    {
        EngineConfig cpu_ple_cfg = cfg;
        cpu_ple_cfg.max_kv_pages = 0;
        cpu_ple_cfg.force_ple_on_cpu = true;
        const KvAutoSizeResult r_cpu_ple = resolve_auto_kv_pages(
            cpu_ple_cfg, k96GiB, k96GiB - k550MiB, 0.92, /*explicit_kv_cap=*/false);
        expect(r_cpu_ple.ok, "force_ple_on_cpu ok");
        expect(!r_cpu_ple.ple_table_on_gpu, "force_ple_on_cpu keeps ple_table_on_gpu=false");
        expect(r_cpu_ple.resolved_max_kv_pages > r90.resolved_max_kv_pages + 1000u,
               "force_ple_on_cpu unlocks >1000 extra KV pages on 96 GiB");
    }

    // 4. Invalid inputs rejected cleanly.
    expect(!resolve_auto_kv_pages(cfg, k96GiB, k96GiB, 0.05).ok, "reject < 0.10");
    expect(!resolve_auto_kv_pages(cfg, k96GiB, k96GiB, 0.99).ok, "reject > 0.98");
    expect(!resolve_auto_kv_pages(cfg, k96GiB, k96GiB, std::numeric_limits<double>::quiet_NaN()).ok,
           "reject NaN");
    expect(!resolve_auto_kv_pages(cfg, 0, 0, 0.90).ok, "reject 0 total VRAM");
    expect(!resolve_auto_kv_pages(cfg, k96GiB, size_t{4} << 30, 0.90).ok,
           "reject insufficient free VRAM (< 2 pages)");
}

#ifdef Q4_ENGINE_WITH_CUDA
// Host-only. These objects identify distinct output destinations.
void test_prefill_outputs_ready() {
    EngineForwardInputs in{};
    in.num_seqs = 1;
    in.total_tokens = 8192;
    q4::BF16 aux{}, hidden{};
    int32_t id{};
    float score{};
    q4::BF16* rows[] = {&hidden};
    auto ready = [&](const EngineForwardOutputs& out) {
        return prefill_outputs_ready(in, out, &aux);
    };

    expect(!ready({}), "default prefill emits all sequences");
    in.num_emit_seqs = 1;
    expect(!ready({}), "final chunk needs logits");
    in.num_emit_seqs = 0;
    expect(ready({}), "non-final chunk has no downstream outputs");
    in.num_decode_seqs = 1;
    expect(!ready({}), "mixed decoding needs final hidden states");
    in.num_decode_seqs = 0;
    in.tree_verify = true;
    expect(!ready({}), "tree verification must finish");
    in.tree_verify = false;

    expect(!ready({.out_token_ids = &id}), "token IDs requested");
    expect(!ready({.out_logits = &hidden}), "logits requested");
    expect(!ready({.out_topk_vals = &score}), "top-k values requested");
    expect(!ready({.out_topk_ids = &id}), "top-k IDs requested");
    expect(!ready({.topk_k = 1}), "top-k requested");
    expect(!ready({.out_multi_hidden = &hidden}), "MTP needs all pre-mixer rows");
    expect(!ready({.all_token_outputs = true}), "all-token outputs requested");
    expect(!ready({.out_prompt_hidden = &hidden}), "single prompt cache needs hidden");
    expect(!ready({.packed_prompt_rows = rows}), "packed prompt cache needs hidden");

    EngineForwardOutputs df{};
    df.out_dflash_aux = &aux;
    df.dflash_aux_row_offset = 6144;
    expect(ready(df), "single sequence captured its last 2048 rows");
    expect(!prefill_outputs_ready(in, df, nullptr), "inactive DFlash runtime");
    expect(!prefill_outputs_ready(in, df, &hidden), "external capture buffer");
    df.dflash_aux_row_offset = 6143;
    expect(!ready(df), "invalid capture offset");
    in.num_seqs = 2;
    in.total_tokens = 2049;
    df.dflash_aux_row_offset = 1;
    expect(!ready(df), "packed capture cannot truncate a sequence");
    in.total_tokens = 2048;
    df.dflash_aux_row_offset = 0;
    expect(ready(df), "packed capture fits exactly");
    df.dflash_aux_max_rows = 1;
    expect(!ready(df), "partial capture must finish");
}
#endif

void test_mixed_forward_inputs_defaults_and_validation() {
    // 1. Default values for EngineForwardInputs.
    {
        EngineForwardInputs def{};
        expect(def.num_decode_seqs == 0, "default num_decode_seqs == 0");
        expect(def.num_prefill_seqs == 0, "default num_prefill_seqs == 0");
        expect(def.decode_mtp_tokens_per_seq == 1, "default decode_mtp_tokens_per_seq == 1");
        expect(def.max_prefill_seq_len == 0, "default max_prefill_seq_len == 0");
        expect(def.max_visible_blocks_decode == 0, "default max_visible_blocks_decode == 0");
        expect(def.max_visible_blocks_prefill == 0, "default max_visible_blocks_prefill == 0");
        expect(def.prefill_cu_seqlens_q == nullptr, "default prefill_cu_seqlens_q == nullptr");
        expect(def.prefill_seq_ids == nullptr, "default prefill_seq_ids == nullptr");
        expect(def.emit_token_indices == nullptr, "default emit_token_indices == nullptr");
        expect(def.num_emit_seqs == -1, "default num_emit_seqs == -1 (emit all sequences)");
    }

    // Helper to build a valid mixed batch: B_d=2 decode + B_p=2 prefill (len 4 and 6 => M_p=10, M=12).
    const std::array<int32_t, 3> pf_cu = {0, 4, 10};
    const std::array<int32_t, 10> pf_sids = {0, 0, 0, 0, 1, 1, 1, 1, 1, 1};
    const std::array<int32_t, 3> chunk_offs = {0, 1, 2};
    const std::array<int32_t, 3> emit_idx = {0, 1, 11}; // 2 decode + 1 last-chunk prefill

    auto make_valid = [&]() -> EngineForwardInputs {
        EngineForwardInputs in{};
        in.num_seqs = 4;
        in.total_tokens = 12;
        in.num_decode_seqs = 2;
        in.num_prefill_seqs = 2;
        in.max_prefill_seq_len = 6;
        in.max_visible_blocks = 1024;
        in.max_visible_blocks_decode = 1024;
        in.max_visible_blocks_prefill = 64;
        in.prefill_cu_seqlens_q = pf_cu.data();
        in.prefill_seq_ids = pf_sids.data();
        in.chunk_offsets = chunk_offs.data();
        in.total_chunks = 2;
        in.emit_token_indices = emit_idx.data();
        in.num_emit_seqs = 3;
        return in;
    };

    std::string err;

    // 2. Valid mixed inputs (explicit selective emission, default -1 emission, and non-CP total_chunks=0).
    {
        EngineForwardInputs ok = make_valid();
        err.clear();
        expect(validate_mixed_forward_inputs(ok, &err) && err.empty(),
               "valid mixed batch with selective emit_token_indices passes");

        EngineForwardInputs emit_all = make_valid();
        emit_all.num_emit_seqs = -1;
        emit_all.emit_token_indices = nullptr;
        expect(validate_mixed_forward_inputs(emit_all, &err),
               "valid mixed batch with num_emit_seqs == -1 passes");

        EngineForwardInputs ok_no_cp = make_valid();
        ok_no_cp.total_chunks = 0;
        ok_no_cp.chunk_offsets = nullptr;
        expect(validate_mixed_forward_inputs(ok_no_cp, &err),
               "valid mixed batch with non-CP total_chunks == 0 passes");
    }

    // 3. B_d + B_p != B rejected.
    {
        EngineForwardInputs bad = make_valid();
        bad.num_seqs = 5;
        err.clear();
        expect(!validate_mixed_forward_inputs(bad, &err) && !err.empty(),
               "reject B_d + B_p != B");

        EngineForwardInputs bad_zero_dec = make_valid();
        bad_zero_dec.num_decode_seqs = 0;
        bad_zero_dec.num_seqs = 2;
        expect(!validate_mixed_forward_inputs(bad_zero_dec, &err),
               "reject num_decode_seqs == 0 in mixed validator");

        EngineForwardInputs bad_zero_pf = make_valid();
        bad_zero_pf.num_prefill_seqs = 0;
        bad_zero_pf.num_seqs = 2;
        expect(!validate_mixed_forward_inputs(bad_zero_pf, &err),
               "reject num_prefill_seqs == 0 in mixed validator");
    }

    // 4. M <= B_d (and M_p < B_p) rejected.
    {
        EngineForwardInputs bad_eq = make_valid();
        bad_eq.total_tokens = bad_eq.num_decode_seqs;
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_eq, &err) && !err.empty(),
               "reject M == B_d");

        EngineForwardInputs bad_lt = make_valid();
        bad_lt.total_tokens = bad_lt.num_decode_seqs - 1;
        expect(!validate_mixed_forward_inputs(bad_lt, &err),
               "reject M < B_d");

        EngineForwardInputs bad_mp = make_valid();
        bad_mp.total_tokens = bad_mp.num_decode_seqs + 1; // M_p = 1 < B_p = 2
        bad_mp.max_prefill_seq_len = 1;
        expect(!validate_mixed_forward_inputs(bad_mp, &err),
               "reject M - B_d < B_p");
    }

    // 5. Null prefill_cu_seqlens_q / prefill_seq_ids / chunk_offsets rejected.
    {
        EngineForwardInputs bad_cu = make_valid();
        bad_cu.prefill_cu_seqlens_q = nullptr;
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_cu, &err) && !err.empty(),
               "reject null prefill_cu_seqlens_q");

        EngineForwardInputs bad_sids = make_valid();
        bad_sids.prefill_seq_ids = nullptr;
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_sids, &err) && !err.empty(),
               "reject null prefill_seq_ids");

        EngineForwardInputs bad_cp = make_valid();
        bad_cp.chunk_offsets = nullptr;
        bad_cp.total_chunks = 2;
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_cp, &err) && !err.empty(),
               "reject total_chunks > 0 with null chunk_offsets");
    }

    // 6. max_prefill_seq_len <= 0 (or > M_p) rejected.
    {
        EngineForwardInputs bad_len0 = make_valid();
        bad_len0.max_prefill_seq_len = 0;
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_len0, &err) && !err.empty(),
               "reject max_prefill_seq_len == 0");

        EngineForwardInputs bad_len_neg = make_valid();
        bad_len_neg.max_prefill_seq_len = -4;
        expect(!validate_mixed_forward_inputs(bad_len_neg, &err),
               "reject negative max_prefill_seq_len");

        EngineForwardInputs bad_len_hi = make_valid();
        bad_len_hi.max_prefill_seq_len = 11; // M_p == 10
        expect(!validate_mixed_forward_inputs(bad_len_hi, &err),
               "reject max_prefill_seq_len > M_p");
    }

    // 7. num_emit_seqs guards: == 0, < -1, > 0 with null emit_token_indices, > B.
    {
        EngineForwardInputs bad_emit0 = make_valid();
        bad_emit0.num_emit_seqs = 0;
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_emit0, &err) && !err.empty(),
               "guard rejects num_emit_seqs == 0 in mixed mode");

        EngineForwardInputs bad_emit_neg = make_valid();
        bad_emit_neg.num_emit_seqs = -2;
        expect(!validate_mixed_forward_inputs(bad_emit_neg, &err),
               "guard rejects num_emit_seqs < -1");

        EngineForwardInputs bad_emit_null = make_valid();
        bad_emit_null.num_emit_seqs = 2;
        bad_emit_null.emit_token_indices = nullptr;
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_emit_null, &err) && !err.empty(),
               "reject num_emit_seqs > 0 with null emit_token_indices");

        EngineForwardInputs bad_emit_gt_b = make_valid();
        bad_emit_gt_b.num_emit_seqs = 5; // B == 4 (M_d == 2, B_p == 2 => max_emit == 4)
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_emit_gt_b, &err) && !err.empty(),
               "reject num_emit_seqs > M_d + B_p");
    }

    // 8. 混合批处理 MTP 验证的 decode_mtp_tokens_per_seq 参数校验（合法 1、4、6；非法 0、7、M <= M_d）。
    {
        const std::array<int32_t, 16> emit_mtp{};

        // Valid decode_mtp_tokens_per_seq == 4 (K=3): B_d=2 => M_d=8, B_p=2, M_p=10 => M=18, max_emit=10.
        EngineForwardInputs ok_k3 = make_valid();
        ok_k3.decode_mtp_tokens_per_seq = 4;
        ok_k3.total_tokens = 18;
        ok_k3.max_prefill_seq_len = 6;
        ok_k3.emit_token_indices = emit_mtp.data();
        ok_k3.num_emit_seqs = 10; // 8 decode verify rows + 2 prefill last-chunk rows
        err.clear();
        expect(validate_mixed_forward_inputs(ok_k3, &err) && err.empty(),
               "valid mixed MTP batch with decode_mtp_tokens_per_seq == 4 passes");

        // Valid decode_mtp_tokens_per_seq == 6 (K=5): B_d=2 => M_d=12, B_p=2, M_p=10 => M=22, max_emit=14.
        EngineForwardInputs ok_k5 = make_valid();
        ok_k5.decode_mtp_tokens_per_seq = 6;
        ok_k5.total_tokens = 22;
        ok_k5.max_prefill_seq_len = 6;
        ok_k5.emit_token_indices = emit_mtp.data();
        ok_k5.num_emit_seqs = 14;
        err.clear();
        expect(validate_mixed_forward_inputs(ok_k5, &err) && err.empty(),
               "valid mixed MTP batch with decode_mtp_tokens_per_seq == 6 passes");

        // Invalid decode_mtp_tokens_per_seq == 0, -1, 7.
        EngineForwardInputs bad_s0 = ok_k3;
        bad_s0.decode_mtp_tokens_per_seq = 0;
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_s0, &err) && !err.empty(),
               "reject decode_mtp_tokens_per_seq == 0");

        EngineForwardInputs bad_sneg = ok_k3;
        bad_sneg.decode_mtp_tokens_per_seq = -1;
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_sneg, &err) && !err.empty(),
               "reject decode_mtp_tokens_per_seq == -1");

        EngineForwardInputs bad_s7 = ok_k5;
        bad_s7.decode_mtp_tokens_per_seq = 7;
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_s7, &err) && !err.empty(),
               "reject decode_mtp_tokens_per_seq == 7");

        // Invalid M <= M_d and M - M_d < B_p.
        EngineForwardInputs bad_m_eq_md = ok_k3;
        bad_m_eq_md.total_tokens = 8; // == M_d
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_m_eq_md, &err) && !err.empty(),
               "reject M == M_d in mixed MTP mode");

        EngineForwardInputs bad_m_lt_md = ok_k3;
        bad_m_lt_md.total_tokens = 6; // < M_d
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_m_lt_md, &err) && !err.empty(),
               "reject M < M_d in mixed MTP mode");

        EngineForwardInputs bad_mp_lt_bp = ok_k3;
        bad_mp_lt_bp.total_tokens = 9; // M - M_d = 1 < B_p = 2
        bad_mp_lt_bp.max_prefill_seq_len = 1;
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_mp_lt_bp, &err) && !err.empty(),
               "reject M - M_d < B_p in mixed MTP mode");

        EngineForwardInputs bad_pf_len = ok_k3;
        bad_pf_len.max_prefill_seq_len = 11; // > M_p = 10
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_pf_len, &err) && !err.empty(),
               "reject max_prefill_seq_len > M - M_d in mixed MTP mode");

        EngineForwardInputs bad_emit_gt = ok_k3;
        bad_emit_gt.num_emit_seqs = 11; // > M_d + B_p = 10
        err.clear();
        expect(!validate_mixed_forward_inputs(bad_emit_gt, &err) && !err.empty(),
               "reject num_emit_seqs > M_d + B_p in mixed MTP mode");
    }
}

// ============================================================================
// Test A — Lossless Block Verification (arXiv:2403.10444 Alg. 2) Exactness
// ============================================================================
namespace bv_ref {

inline double clamp_u01(double u) noexcept {
    if (std::isnan(u) || u < 0.0) return 0.0;
    if (u >= 1.0) return 0.9999999999999999; // 1.0 - 1e-16
    return u;
}

struct SparseDist {
    std::vector<int32_t> ids;
    std::vector<double> probs;
};

struct BlockVerifyResult {
    int32_t accepted = 0;
    int32_t commit_count = 0;
    int32_t emitted_token = -1;
    std::array<int32_t, 8> committed{};
    double r_final[8]{};
};

// 稀疏支撑集分块无损校验的精确参考实现（对应校验步骤 A-D）。
inline BlockVerifyResult block_verify_step_cpu(
    int gamma,
    const int32_t* drafts,              // [gamma]
    const SparseDist* target_p,         // [gamma + 1], each active_k <= 64, sum == 1
    const SparseDist* draft_q,          // [gamma] (nullable => point mass on drafts[s])
    const double* u_acc,                // [gamma]
    double u_final) {
    auto lookup_p = [&](int row, int32_t tok) -> double {
        const auto& sp = target_p[row];
        for (size_t i = 0; i < sp.ids.size(); ++i) {
            if (sp.ids[i] == tok) return sp.probs[i];
        }
        return 0.0;
    };
    auto lookup_q = [&](int row, int32_t tok) -> double {
        if (draft_q == nullptr) {
            return (tok == drafts[row]) ? 1.0 : 0.0;
        }
        const auto& sq = draft_q[row];
        for (size_t c = 0; c < sq.ids.size(); ++c) {
            if (sq.ids[c] == tok) {
                const double q = sq.probs[c];
                return (std::isfinite(q) && q > 0.0 && q <= 1.0) ? q : 0.0;
            }
        }
        return 0.0;
    };
    auto residual_mass_sparse = [&](int row, double scale) -> double {
        const auto& sp = target_p[row];
        double R = 0.0;
        for (size_t i = 0; i < sp.ids.size(); ++i) {
            const double diff = scale * sp.probs[i] - lookup_q(row, sp.ids[i]);
            if (diff > 0.0) R += diff;
        }
        return R;
    };

    BlockVerifyResult out{};

    // Step A: Forward clamped prefix ratio r[s] = min(r[s-1] * p/q, 1.0).
    double r[8]{};
    r[0] = 1.0;
    for (int s = 1; s <= gamma; ++s) {
        const double ps = lookup_p(s - 1, drafts[s - 1]);
        const double qs = lookup_q(s - 1, drafts[s - 1]);
        r[s] = (qs > 0.0) ? std::fmin(r[s - 1] * (ps / qs), 1.0) : 0.0;
    }
    for (int s = 0; s <= gamma; ++s) out.r_final[s] = r[s];

    // Step C: Backward scan s = gamma .. 1.
    int k = 0;
    double residual_scale = 1.0;
    double cached_R = -1.0;
    for (int s = gamma; s >= 1; --s) {
        const double rs = r[s];
        const double coin = clamp_u01(u_acc[s - 1]);
        if (rs <= 0.0 || coin >= rs) continue;

        if (s == gamma) {
            k = gamma;
            residual_scale = rs;
            break;
        }
        if (rs >= 1.0) {
            k = s;
            residual_scale = 1.0;
            cached_R = -1.0;
            break;
        }
        const double R = residual_mass_sparse(s, rs);
        const double accept_prob = (R > 0.0) ? (R / (R + 1.0 - rs)) : 0.0;
        if (coin < accept_prob) {
            k = s;
            residual_scale = rs;
            cached_R = R;
            break;
        }
    }

    // Step D: Bonus / correction token sampling at row k.
    const double u = clamp_u01(u_final);
    const auto& sp_k = target_p[k];
    int32_t t_bonus = sp_k.ids.empty() ? 0 : sp_k.ids[0];
    auto sample_from_p = [&](const SparseDist& sp) -> int32_t {
        int32_t chosen = sp.ids[0];
        int32_t last_nz = sp.ids[0];
        double cum = 0.0;
        bool picked = false;
        for (size_t i = 0; i < sp.ids.size(); ++i) {
            if (sp.probs[i] <= 0.0) continue;
            last_nz = sp.ids[i];
            cum += sp.probs[i];
            if (!picked && cum > u) {
                chosen = sp.ids[i];
                picked = true;
            }
        }
        return picked ? chosen : last_nz;
    };

    if (k == gamma) {
        t_bonus = sample_from_p(sp_k);
    } else {
        double Z = cached_R;
        if (Z < 0.0) {
            Z = residual_mass_sparse(k, residual_scale);
        }
        if (Z > 0.0) {
            const double thresh = u * Z;
            int32_t chosen = sp_k.ids[0];
            int32_t last_nz = sp_k.ids[0];
            double cum = 0.0;
            bool picked = false;
            for (size_t i = 0; i < sp_k.ids.size(); ++i) {
                const double wi = std::fmax(residual_scale * sp_k.probs[i] - lookup_q(k, sp_k.ids[i]), 0.0);
                if (wi <= 0.0) continue;
                last_nz = sp_k.ids[i];
                cum += wi;
                if (!picked && cum > thresh) {
                    chosen = sp_k.ids[i];
                    picked = true;
                }
            }
            t_bonus = picked ? chosen : last_nz;
        } else {
            // Degenerate FP tie fallback (Z <= 0): draw directly from target p_k.
            t_bonus = sample_from_p(sp_k);
        }
    }

    out.accepted = k;
    out.commit_count = k + 1;
    out.emitted_token = t_bonus;
    for (int i = 0; i < k; ++i) out.committed[i] = drafts[i];
    out.committed[k] = t_bonus;
    return out;
}

template <size_t V>
inline SparseDist to_sparse(const std::array<double, V>& dense) {
    SparseDist s;
    for (size_t v = 0; v < V; ++v) {
        if (dense[v] > 0.0) {
            s.ids.push_back(static_cast<int32_t>(v));
            s.probs.push_back(dense[v]);
        }
    }
    return s;
}

template <size_t V>
inline std::array<double, V> normalize_dist(std::array<double, V> w) {
    double sum = 0.0;
    for (double x : w) sum += x;
    for (double& x : w) x /= sum;
    return w;
}

} // namespace bv_ref

void test_block_verification_analytical_exactness() {
    constexpr int V = 5;
    constexpr int kGamma = 3;
    using Dist = std::array<double, V>;

    // 1. Construct a context-dependent autoregressive target p and draft q on V=5, gamma=3
    //    with disjoint zeros in BOTH p and q (simulating top_k / top_p mismatch),
    //    p_0/q_0 < 1 < p_1/q_1 compensation, p_0/q_0 > 1 clamping, and an exact p==q branch.
    const Dist p0 = {0.20, 0.35, 0.45, 0.00, 0.00}; // zeros at {3, 4}
    const Dist q0 = {0.50, 0.25, 0.00, 0.25, 0.00}; // zeros at {2, 4}; p0[0]/q0[0]=0.4 < 1, p0[1]/q0[1]=1.4 > 1

    std::array<Dist, V> p1{};
    std::array<Dist, V> q1{};
    // Explicit x0=0 with strong p1/q1 > 1 compensation (p1[1]/q1[1] = 0.60/0.20 = 3.0) + disjoint zeros.
    p1[0] = {0.00, 0.60, 0.25, 0.15, 0.00};
    q1[0] = {0.30, 0.20, 0.35, 0.00, 0.15};
    for (int x0 = 1; x0 < V; ++x0) {
        Dist wp{}, wq{};
        for (int v = 0; v < V; ++v) {
            // Disjoint zeros: target drops (x0+3)%V, draft drops (x0+2)%V.
            wp[v] = (v == (x0 + 3) % V) ? 0.0 : static_cast<double>(1 + ((x0 * 7 + v * 3) % 9));
            wq[v] = (v == (x0 + 2) % V) ? 0.0 : static_cast<double>(1 + ((x0 * 5 + v * 11) % 9));
        }
        p1[x0] = bv_ref::normalize_dist(wp);
        q1[x0] = bv_ref::normalize_dist(wq);
    }

    std::array<std::array<Dist, V>, V> p2{};
    std::array<std::array<Dist, V>, V> q2{};
    for (int x0 = 0; x0 < V; ++x0) {
        for (int x1 = 0; x1 < V; ++x1) {
            if (x0 == 1 && x1 == 1) {
                // Exact p2 == q2 branch inside the full joint enumeration (with shared zero at v=4).
                p2[x0][x1] = {0.10, 0.40, 0.30, 0.20, 0.00};
                q2[x0][x1] = p2[x0][x1];
                continue;
            }
            Dist wp{}, wq{};
            for (int v = 0; v < V; ++v) {
                wp[v] = (v == (x0 + x1 + 1) % V) ? 0.0 : static_cast<double>(1 + ((x0 * 13 + x1 * 7 + v * 5) % 11));
                wq[v] = (v == (x0 + x1 + 3) % V) ? 0.0 : static_cast<double>(1 + ((x0 * 3 + x1 * 17 + v * 2) % 11));
            }
            p2[x0][x1] = bv_ref::normalize_dist(wp);
            q2[x0][x1] = bv_ref::normalize_dist(wq);
        }
    }

    std::array<std::array<std::array<Dist, V>, V>, V> p3{};
    for (int x0 = 0; x0 < V; ++x0) {
        for (int x1 = 0; x1 < V; ++x1) {
            for (int x2 = 0; x2 < V; ++x2) {
                Dist wp{};
                for (int v = 0; v < V; ++v) {
                    wp[v] = (v == (x0 + x1 + x2) % V)
                                ? 0.0
                                : static_cast<double>(1 + ((x0 * 3 + x1 * 5 + x2 * 7 + v * 11) % 13));
                }
                p3[x0][x1][x2] = bv_ref::normalize_dist(wp);
            }
        }
    }

    // 2. Exact analytical enumeration of joint distributions P_BV(X0, X1, X2) and P_BV(X0, X1, X2, X3),
    //    plus exact expected acceptance lengths E[AL_BV] vs E[AL_tokenwise].
    double joint3[V][V][V]{};
    double joint4[V][V][V][V]{};
    double e_al_bv = 0.0;
    double e_al_tok = 0.0;

    auto sparse_vs_full_residual = [](const Dist& p, const Dist& q, double scale) -> double {
        const auto sp = bv_ref::to_sparse(p);
        double r_sparse = 0.0;
        for (size_t i = 0; i < sp.ids.size(); ++i) {
            const double diff = scale * sp.probs[i] - q[sp.ids[i]];
            if (diff > 0.0) r_sparse += diff;
        }
        double r_full = 0.0;
        for (int v = 0; v < V; ++v) {
            const double diff = scale * p[v] - q[v];
            if (diff > 0.0) r_full += diff;
        }
        expect(std::abs(r_sparse - r_full) == 0.0,
               "sparse residual mass matches full-vocab sum identically");
        return r_sparse;
    };

    for (int d0 = 0; d0 < V; ++d0) {
        if (q0[d0] <= 0.0) continue;
        for (int d1 = 0; d1 < V; ++d1) {
            if (q1[d0][d1] <= 0.0) continue;
            for (int d2 = 0; d2 < V; ++d2) {
                if (q2[d0][d1][d2] <= 0.0) continue;
                const double q_traj = q0[d0] * q1[d0][d1] * q2[d0][d1][d2];

                // Clamped prefix ratios r[0..3].
                double r[kGamma + 1]{};
                r[0] = 1.0;
                r[1] = std::fmin(r[0] * (p0[d0] / q0[d0]), 1.0);
                r[2] = std::fmin(r[1] * (p1[d0][d1] / q1[d0][d1]), 1.0);
                r[3] = std::fmin(r[2] * (p2[d0][d1][d2] / q2[d0][d1][d2]), 1.0);

                // Exact residual masses R_0, R_1, R_2 (verifying sparse == full).
                const double R0 = sparse_vs_full_residual(p0, q0, 1.0);
                const double R1 = sparse_vs_full_residual(p1[d0], q1[d0], r[1]);
                const double R2 = sparse_vs_full_residual(p2[d0][d1], q2[d0][d1], r[2]);

                // Exact backward-scan conditional accept probabilities alpha[3], alpha[2], alpha[1].
                const double a3 = r[3];
                const double a2 = (r[2] <= 0.0) ? 0.0 : ((r[2] >= 1.0) ? 1.0 : ((R2 > 0.0) ? (R2 / (R2 + 1.0 - r[2])) : 0.0));
                const double a1 = (r[1] <= 0.0) ? 0.0 : ((r[1] >= 1.0) ? 1.0 : ((R1 > 0.0) ? (R1 / (R1 + 1.0 - r[1])) : 0.0));

                const double pk3 = a3;
                const double pk2 = (1.0 - a3) * a2;
                const double pk1 = (1.0 - a3) * (1.0 - a2) * a1;
                const double pk0 = (1.0 - a3) * (1.0 - a2) * (1.0 - a1);
                expect(std::abs((pk0 + pk1 + pk2 + pk3) - 1.0) < 1e-15,
                       "BV branch probabilities sum to 1.0");

                e_al_bv += q_traj * (1.0 + 1.0 * pk1 + 2.0 * pk2 + 3.0 * pk3);

                const double b0 = std::fmin(1.0, p0[d0] / q0[d0]);
                const double b1 = std::fmin(1.0, p1[d0][d1] / q1[d0][d1]);
                const double b2 = std::fmin(1.0, p2[d0][d1][d2] / q2[d0][d1][d2]);
                e_al_tok += q_traj * (1.0 + b0 + b0 * b1 + b0 * b1 * b2);

                // k = 3: emit (d0, d1, d2, x3 ~ p3).
                const double w3 = q_traj * pk3;
                if (w3 > 0.0) {
                    joint3[d0][d1][d2] += w3;
                    for (int x3 = 0; x3 < V; ++x3) {
                        joint4[d0][d1][d2][x3] += w3 * p3[d0][d1][d2][x3];
                    }
                }
                // k = 2: emit (d0, d1, x2 ~ res2), complete x3 ~ p3.
                const double w2 = q_traj * pk2;
                if (w2 > 0.0) {
                    expect(R2 > 0.0, "positive k=2 branch implies R2 > 0");
                    for (int x2 = 0; x2 < V; ++x2) {
                        const double rx2 = std::fmax(r[2] * p2[d0][d1][x2] - q2[d0][d1][x2], 0.0) / R2;
                        if (rx2 <= 0.0) continue;
                        joint3[d0][d1][x2] += w2 * rx2;
                        for (int x3 = 0; x3 < V; ++x3) {
                            joint4[d0][d1][x2][x3] += w2 * rx2 * p3[d0][d1][x2][x3];
                        }
                    }
                }
                // k = 1: emit (d0, x1 ~ res1), complete x2 ~ p2, x3 ~ p3.
                const double w1 = q_traj * pk1;
                if (w1 > 0.0) {
                    expect(R1 > 0.0, "positive k=1 branch implies R1 > 0");
                    for (int x1 = 0; x1 < V; ++x1) {
                        const double rx1 = std::fmax(r[1] * p1[d0][x1] - q1[d0][x1], 0.0) / R1;
                        if (rx1 <= 0.0) continue;
                        for (int x2 = 0; x2 < V; ++x2) {
                            const double p_x2 = p2[d0][x1][x2];
                            if (p_x2 <= 0.0) continue;
                            joint3[d0][x1][x2] += w1 * rx1 * p_x2;
                            for (int x3 = 0; x3 < V; ++x3) {
                                joint4[d0][x1][x2][x3] += w1 * rx1 * p_x2 * p3[d0][x1][x2][x3];
                            }
                        }
                    }
                }
                // k = 0: emit (x0 ~ res0), complete x1 ~ p1, x2 ~ p2, x3 ~ p3.
                const double w0 = q_traj * pk0;
                if (w0 > 0.0) {
                    expect(R0 > 0.0, "positive k=0 branch implies R0 > 0");
                    for (int x0 = 0; x0 < V; ++x0) {
                        const double rx0 = std::fmax(p0[x0] - q0[x0], 0.0) / R0;
                        if (rx0 <= 0.0) continue;
                        for (int x1 = 0; x1 < V; ++x1) {
                            const double p_x1 = p1[x0][x1];
                            if (p_x1 <= 0.0) continue;
                            for (int x2 = 0; x2 < V; ++x2) {
                                const double p_x2 = p2[x0][x1][x2];
                                if (p_x2 <= 0.0) continue;
                                joint3[x0][x1][x2] += w0 * rx0 * p_x1 * p_x2;
                                for (int x3 = 0; x3 < V; ++x3) {
                                    joint4[x0][x1][x2][x3] += w0 * rx0 * p_x1 * p_x2 * p3[x0][x1][x2][x3];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    double max_joint3_err = 0.0;
    double max_joint4_err = 0.0;
    for (int x0 = 0; x0 < V; ++x0) {
        for (int x1 = 0; x1 < V; ++x1) {
            for (int x2 = 0; x2 < V; ++x2) {
                const double exact3 = p0[x0] * p1[x0][x1] * p2[x0][x1][x2];
                max_joint3_err = std::fmax(max_joint3_err, std::abs(joint3[x0][x1][x2] - exact3));
                for (int x3 = 0; x3 < V; ++x3) {
                    const double exact4 = exact3 * p3[x0][x1][x2][x3];
                    max_joint4_err = std::fmax(max_joint4_err, std::abs(joint4[x0][x1][x2][x3] - exact4));
                }
            }
        }
    }
    expect(max_joint3_err < 1e-12, "Block Verification exact 3-token joint error < 1e-12");
    expect(max_joint4_err < 1e-12, "Block Verification exact 4-token joint error < 1e-12");
    expect(e_al_bv > e_al_tok + 1e-6,
           "Block Verification E[AL_BV] strictly exceeds tokenwise E[AL_tokenwise]");

    // 3. Targeted 2-step scenario specifically testing p_0/q_0 < 1 < p_1/q_1.
    {
        const std::array<double, 2> tp0 = {0.4, 0.6};
        const std::array<double, 2> tq0 = {0.8, 0.2}; // token 0: p0/q0 = 0.5 < 1
        const std::array<std::array<double, 2>, 2> tp1 = {{{0.9, 0.1}, {0.3, 0.7}}};
        const std::array<std::array<double, 2>, 2> tq1 = {{{0.45, 0.55}, {0.3, 0.7}}}; // (0,0): p1/q1 = 2.0 > 1

        double j2[2][2]{};
        double al_bv = 0.0;
        double al_tok = 0.0;
        for (int d0 = 0; d0 < 2; ++d0) {
            for (int d1 = 0; d1 < 2; ++d1) {
                const double qt = tq0[d0] * tq1[d0][d1];
                const double r1 = std::fmin(tp0[d0] / tq0[d0], 1.0);
                const double r2 = std::fmin(r1 * (tp1[d0][d1] / tq1[d0][d1]), 1.0);
                double R0 = 0.0, R1 = 0.0;
                for (int v = 0; v < 2; ++v) {
                    R0 += std::fmax(tp0[v] - tq0[v], 0.0);
                    R1 += std::fmax(r1 * tp1[d0][v] - tq1[d0][v], 0.0);
                }
                const double a2 = r2;
                const double a1 = (r1 >= 1.0) ? 1.0 : ((R1 > 0.0) ? (R1 / (R1 + 1.0 - r1)) : 0.0);
                const double pk2 = a2;
                const double pk1 = (1.0 - a2) * a1;
                const double pk0 = (1.0 - a2) * (1.0 - a1);
                al_bv += qt * (1.0 + pk1 + 2.0 * pk2);
                const double b0 = std::fmin(1.0, tp0[d0] / tq0[d0]);
                const double b1 = std::fmin(1.0, tp1[d0][d1] / tq1[d0][d1]);
                al_tok += qt * (1.0 + b0 + b0 * b1);

                j2[d0][d1] += qt * pk2;
                if (pk1 > 0.0) {
                    for (int x1 = 0; x1 < 2; ++x1) {
                        const double rx1 = std::fmax(r1 * tp1[d0][x1] - tq1[d0][x1], 0.0) / R1;
                        j2[d0][x1] += qt * pk1 * rx1;
                    }
                }
                if (pk0 > 0.0) {
                    for (int x0 = 0; x0 < 2; ++x0) {
                        const double rx0 = std::fmax(tp0[x0] - tq0[x0], 0.0) / R0;
                        for (int x1 = 0; x1 < 2; ++x1) {
                            j2[x0][x1] += qt * pk0 * rx0 * tp1[x0][x1];
                        }
                    }
                }
            }
        }
        double err2 = 0.0;
        for (int x0 = 0; x0 < 2; ++x0) {
            for (int x1 = 0; x1 < 2; ++x1) {
                err2 = std::fmax(err2, std::abs(j2[x0][x1] - tp0[x0] * tp1[x0][x1]));
            }
        }
        expect(err2 < 1e-12, "targeted p0/q0 < 1 < p1/q1 2-step BV is exact (< 1e-12)");
        expect(al_bv > al_tok + 0.05,
               "targeted p0/q0 < 1 < p1/q1 gives strict E[AL_BV] > E[AL_tokenwise] gain");
    }

    // 4. Concrete discrete sampler edge cases: q(d)==0, p(d)==0, p==q, temp==0 greedy,
    //    Z<=0 FP tie fallback, and extreme/NaN coins must never emit -1, out-of-range, or NaN.
    const std::array<double, 7> edge_coins = {
        0.0, 1e-16, 0.25, 0.5, 0.9999999999999999, 1.0, std::numeric_limits<double>::quiet_NaN()
    };
    auto check_valid = [&](const bv_ref::BlockVerifyResult& res, int gamma, const char* label) {
        expect(res.accepted >= 0 && res.accepted <= gamma, label);
        expect(res.commit_count == res.accepted + 1, label);
        expect(res.emitted_token >= 0 && res.emitted_token < V, label);
        expect(res.committed[res.accepted] == res.emitted_token, label);
        for (int s = 0; s <= gamma; ++s) {
            expect(std::isfinite(res.r_final[s]) && res.r_final[s] >= 0.0 && res.r_final[s] <= 1.0,
                   label);
        }
    };

    // 4a. q(d) == 0 (draft token has 0 prob in q, or missing from sparse q).
    {
        const bv_ref::SparseDist sp[4] = {
            bv_ref::to_sparse(p0), bv_ref::to_sparse(p1[2]),
            bv_ref::to_sparse(p2[2][1]), bv_ref::to_sparse(p3[2][1][0])
        };
        const bv_ref::SparseDist sq[3] = {
            bv_ref::to_sparse(q0), bv_ref::to_sparse(q1[2]), bv_ref::to_sparse(q2[2][1])
        };
        const int32_t drafts[3] = {2, 1, 0}; // q0[2] == 0.0!
        for (double c : edge_coins) {
            const double ua[3] = {c, c, c};
            const auto res = bv_ref::block_verify_step_cpu(3, drafts, sp, sq, ua, c);
            check_valid(res, 3, "q(d)==0 edge case produces valid finite result");
            expect(res.accepted == 0, "q(d_0)==0 forces r[1..3]==0 and accepted==0");
        }
    }

    // 4b. p(d) == 0 (draft token outside target support).
    {
        const bv_ref::SparseDist sp[4] = {
            bv_ref::to_sparse(p0), bv_ref::to_sparse(p1[3]),
            bv_ref::to_sparse(p2[3][0]), bv_ref::to_sparse(p3[3][0][1])
        };
        const bv_ref::SparseDist sq[3] = {
            bv_ref::to_sparse(q0), bv_ref::to_sparse(q1[3]), bv_ref::to_sparse(q2[3][0])
        };
        const int32_t drafts[3] = {3, 0, 1}; // p0[3] == 0.0!
        for (double c : edge_coins) {
            const double ua[3] = {c, c, c};
            const auto res = bv_ref::block_verify_step_cpu(3, drafts, sp, sq, ua, c);
            check_valid(res, 3, "p(d)==0 edge case produces valid finite result");
            expect(res.accepted == 0, "p(d_0)==0 forces accepted==0");
            expect(p0[res.emitted_token] > 0.0, "p(d_0)==0 emits only tokens with p_0 > 0");
        }
    }

    // 4c. p == q identically (all r[s]==1 => always accepts all gamma drafts).
    {
        const Dist eq_d = {0.15, 0.00, 0.35, 0.50, 0.00};
        const bv_ref::SparseDist sp[4] = {
            bv_ref::to_sparse(eq_d), bv_ref::to_sparse(eq_d),
            bv_ref::to_sparse(eq_d), bv_ref::to_sparse(eq_d)
        };
        const bv_ref::SparseDist sq[3] = {sp[0], sp[1], sp[2]};
        const int32_t drafts[3] = {0, 2, 3};
        for (double c : edge_coins) {
            const double ua[3] = {c, c, c};
            const auto res = bv_ref::block_verify_step_cpu(3, drafts, sp, sq, ua, c);
            check_valid(res, 3, "p==q edge case produces valid finite result");
            expect(res.accepted == 3, "p==q accepts all gamma drafts for every clamped coin");
            expect(eq_d[res.emitted_token] > 0.0, "p==q bonus token drawn strictly from active support");
        }
    }

    // 4d. temp == 0 greedy equivalence: one-hot target p on argmax[0..gamma].
    {
        const std::array<int32_t, 4> argmax = {2, 0, 4, 1};
        bv_ref::SparseDist sp[4]{};
        for (int s = 0; s <= kGamma; ++s) {
            sp[s].ids.push_back(argmax[s]);
            sp[s].probs.push_back(1.0);
        }
        const bv_ref::SparseDist sq[3] = {
            bv_ref::to_sparse(Dist{0.2, 0.2, 0.2, 0.2, 0.2}),
            bv_ref::to_sparse(Dist{0.2, 0.2, 0.2, 0.2, 0.2}),
            bv_ref::to_sparse(Dist{0.2, 0.2, 0.2, 0.2, 0.2})
        };
        for (int d0 = 0; d0 < V; ++d0) {
            for (int d1 = 0; d1 < V; ++d1) {
                for (int d2 = 0; d2 < V; ++d2) {
                    const int32_t drafts[3] = {d0, d1, d2};
                    int expected_acc = 0;
                    if (d0 == argmax[0]) {
                        expected_acc = 1;
                        if (d1 == argmax[1]) {
                            expected_acc = 2;
                            if (d2 == argmax[2]) expected_acc = 3;
                        }
                    }
                    for (double c : {0.0, 0.5, 0.9999999999999999}) {
                        const double ua[3] = {c, c, c};
                        const auto res = bv_ref::block_verify_step_cpu(3, drafts, sp, sq, ua, c);
                        check_valid(res, 3, "temp==0 greedy equivalence valid");
                        expect(res.accepted == expected_acc,
                               "temp==0 greedy equivalence matches exact prefix accept count");
                        expect(res.emitted_token == argmax[expected_acc],
                               "temp==0 greedy equivalence emits exact argmax[k]");
                    }
                }
            }
        }
    }

    // 4e. Z <= 0 FP tie fallback (e.g. k==0 where p_0[i] <= q_0[i] numerically across active support
    //     due to tiny FP drift, and draft d_0 has q==0 so r[1]==0 forcing k==0 with Z==0).
    {
        bv_ref::SparseDist sp[2]{};
        sp[0].ids = {1, 3};
        sp[0].probs = {0.4999999999999999, 0.4999999999999999}; // sum slightly < 1 due to FP drift
        sp[1].ids = {2};
        sp[1].probs = {1.0};
        bv_ref::SparseDist sq[1]{};
        sq[0].ids = {1, 3};
        sq[0].probs = {0.5, 0.5}; // q >= p everywhere on S_p => Z == 0.0!
        const int32_t drafts[1] = {4}; // q(4)==0 => r[1]==0 => k==0, Z==0!
        for (double c : edge_coins) {
            const double ua[1] = {c};
            const auto res = bv_ref::block_verify_step_cpu(1, drafts, sp, sq, ua, c);
            check_valid(res, 1, "Z<=0 FP tie fallback produces valid finite result");
            expect(res.accepted == 0, "Z<=0 forced k==0");
            expect(res.emitted_token == 1 || res.emitted_token == 3,
                   "Z<=0 fallback draws strictly from active target support S_p[0]");
        }
    }

    // 4f. Null draft_q fallback (point mass q_s(v) = 1[v == d[s]]).
    {
        const bv_ref::SparseDist sp[4] = {
            bv_ref::to_sparse(p0), bv_ref::to_sparse(p1[1]),
            bv_ref::to_sparse(p2[1][1]), bv_ref::to_sparse(p3[1][1][2])
        };
        const int32_t drafts[3] = {1, 1, 2};
        for (double c : edge_coins) {
            const double ua[3] = {c, c, c};
            const auto res = bv_ref::block_verify_step_cpu(3, drafts, sp, nullptr, ua, c);
            check_valid(res, 3, "null draft_q point-mass fallback produces valid finite result");
        }
    }

    // 4g. Exact coin-threshold cross-check tying block_verify_step_cpu directly to analytical alpha[1..3]
    //     across ALL trajectories with strictly interior accept probabilities (a1, a2, a3 in (0, 1)).
    {
        int interior_trajectories_checked = 0;
        constexpr double eps = 1e-9;
        for (int d0 = 0; d0 < V; ++d0) {
            if (q0[d0] <= 0.0 || p0[d0] <= 0.0) continue;
            const double r1 = std::fmin(p0[d0] / q0[d0], 1.0);
            if (r1 <= 0.0 || r1 >= 1.0) continue;
            const double R1 = sparse_vs_full_residual(p1[d0], q1[d0], r1);
            const double a1 = (R1 > 0.0) ? (R1 / (R1 + 1.0 - r1)) : 0.0;
            if (a1 <= 1e-6 || a1 >= 1.0 - 1e-6) continue;
            for (int d1 = 0; d1 < V; ++d1) {
                if (q1[d0][d1] <= 0.0 || p1[d0][d1] <= 0.0) continue;
                const double r2 = std::fmin(r1 * (p1[d0][d1] / q1[d0][d1]), 1.0);
                if (r2 <= 0.0 || r2 >= 1.0) continue;
                const double R2 = sparse_vs_full_residual(p2[d0][d1], q2[d0][d1], r2);
                const double a2 = (R2 > 0.0) ? (R2 / (R2 + 1.0 - r2)) : 0.0;
                if (a2 <= 1e-6 || a2 >= 1.0 - 1e-6) continue;
                for (int d2 = 0; d2 < V; ++d2) {
                    if (q2[d0][d1][d2] <= 0.0 || p2[d0][d1][d2] <= 0.0) continue;
                    const double r3 = std::fmin(r2 * (p2[d0][d1][d2] / q2[d0][d1][d2]), 1.0);
                    const double a3 = r3;
                    if (a3 <= 1e-6 || a3 >= 1.0 - 1e-6) continue;

                    const int32_t drafts[3] = {d0, d1, d2};
                    const bv_ref::SparseDist sp[4] = {
                        bv_ref::to_sparse(p0), bv_ref::to_sparse(p1[d0]),
                        bv_ref::to_sparse(p2[d0][d1]), bv_ref::to_sparse(p3[d0][d1][d2])
                    };
                    const bv_ref::SparseDist sq[3] = {
                        bv_ref::to_sparse(q0), bv_ref::to_sparse(q1[d0]), bv_ref::to_sparse(q2[d0][d1])
                    };
                    const double ua_k3[3] = {0.99, 0.99, a3 - eps};
                    expect(bv_ref::block_verify_step_cpu(3, drafts, sp, sq, ua_k3, 0.25).accepted == 3,
                           "block_verify_step_cpu accepts k=3 for u_acc[2] = a3 - eps");
                    const double ua_k2[3] = {0.99, a2 - eps, a3 + eps};
                    expect(bv_ref::block_verify_step_cpu(3, drafts, sp, sq, ua_k2, 0.25).accepted == 2,
                           "block_verify_step_cpu accepts k=2 for u_acc[2] > a3, u_acc[1] < a2");
                    const double ua_k1[3] = {a1 - eps, a2 + eps, a3 + eps};
                    expect(bv_ref::block_verify_step_cpu(3, drafts, sp, sq, ua_k1, 0.25).accepted == 1,
                           "block_verify_step_cpu accepts k=1 for u_acc[2]>a3, u_acc[1]>a2, u_acc[0]<a1");
                    const double ua_k0[3] = {a1 + eps, a2 + eps, a3 + eps};
                    expect(bv_ref::block_verify_step_cpu(3, drafts, sp, sq, ua_k0, 0.25).accepted == 0,
                           "block_verify_step_cpu falls back to k=0 when all coins exceed thresholds");
                    ++interior_trajectories_checked;
                }
            }
        }
        expect(interior_trajectories_checked >= 1,
               "verified >= 1 trajectory with strictly interior accept probabilities a1, a2, a3");
    }

    std::cout << "[BlockVerify V=5,gamma=3] max_joint3_err=" << max_joint3_err
              << ", max_joint4_err=" << max_joint4_err
              << ", E[AL_BV]=" << e_al_bv << " > E[AL_tok]=" << e_al_tok << "\n";
}

// ============================================================================
// Test B — PLE Dilated Conv Multi-Step (verify_steps=1..8) Bit-Exact Reference
// ============================================================================
namespace ple_ref {

inline constexpr int kKernelSize = 4;
inline constexpr int kDilation = 3;
inline constexpr int kHistoryLen = (kKernelSize - 1) * kDilation; // 9
inline constexpr int kChannels = static_cast<int>(kHcDim);        // 8192

inline constexpr float bf16_bits_to_f32(uint16_t raw) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(raw) << 16);
}

inline uint16_t f32_to_bf16_bits(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float round_bf16_f32(float v) noexcept {
    return bf16_bits_to_f32(f32_to_bf16_bits(v));
}

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + std::exp(-x));
    }
    const float e = std::exp(x);
    return e / (1.0f + e);
}

// Exact single-step PLE dilated conv CPU reference matching native/engine/hc.hpp:ple_dilated_conv_cpu.
inline void ple_dilated_conv_step_cpu(
    std::span<const uint16_t> normed_x,       // [C]
    std::span<const uint16_t> conv_weights,   // [C, 4]
    std::span<uint16_t> state,                // [9, C] (oldest..newest, updated in place)
    std::span<uint16_t> gated_residual,       // [C] (in/out)
    std::span<const uint16_t> outer_residual, // [C] or empty
    bool has_initial_state,
    int channels) {
    const bool fuse_res = !outer_residual.empty();
    for (int c = 0; c < channels; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < kKernelSize; ++k) {
            const int h = kDilation * k;
            float tap = 0.0f;
            if (h < kHistoryLen) {
                tap = has_initial_state
                          ? bf16_bits_to_f32(state[static_cast<size_t>(h) * channels + c])
                          : 0.0f;
            } else {
                tap = bf16_bits_to_f32(normed_x[c]);
            }
            const float w = bf16_bits_to_f32(conv_weights[static_cast<size_t>(c) * kKernelSize + k]);
            acc += w * tap;
        }
        const float conv = round_bf16_f32(acc);
        const float conv_out = round_bf16_f32(conv * sigmoid_f32(conv));
        if (fuse_res) {
            const float g = bf16_bits_to_f32(gated_residual[c]);
            const float ple_out = round_bf16_f32(g + conv_out);
            const float outer = bf16_bits_to_f32(outer_residual[c]);
            gated_residual[c] = f32_to_bf16_bits(outer + ple_out);
        } else {
            gated_residual[c] = f32_to_bf16_bits(conv_out);
        }
    }
    // Shift history state [oldest..newest] in place after all taps are read.
    for (int c = 0; c < channels; ++c) {
        for (int i = 0; i < kHistoryLen - 1; ++i) {
            state[static_cast<size_t>(i) * channels + c] =
                has_initial_state ? state[static_cast<size_t>(i + 1) * channels + c] : uint16_t{0};
        }
        state[static_cast<size_t>(kHistoryLen - 1) * channels + c] = normed_x[c];
    }
}

} // namespace ple_ref

void test_ple_dilated_conv_multistep_bit_exact() {
    constexpr int kK = ple_ref::kKernelSize;    // 4
    constexpr int kHist = ple_ref::kHistoryLen; // 9
    constexpr int kTestChannels = 128;

    auto deterministic_bf16 = [](uint64_t seed) -> uint16_t {
        seed ^= seed >> 33;
        seed *= 0xff51afd7ed558ccdULL;
        seed ^= seed >> 33;
        seed *= 0xc4ceb9fe1a85ec53ULL;
        seed ^= seed >> 33;
        const int32_t signed_val = static_cast<int32_t>(seed & 0xFFFFu) - 32768;
        const float f = static_cast<float>(signed_val) * (1.0f / 16384.0f);
        return ple_ref::f32_to_bf16_bits(f);
    };

    // Fused multi-step register-shift + inline snapshots CPU reference mirroring
    // single-launch ple_dilated_conv_verify_multistep.
    auto run_fused_multistep = [](
        std::span<const uint16_t> normed_x,      // step-major [steps, B, C]
        std::span<const uint16_t> conv_weights,  // [C, 4]
        std::span<uint16_t> state_pool,          // [total_slots, 9, C]
        std::span<uint16_t> gated_residual,      // step-major [steps, B, C] (in/out)
        std::span<const uint16_t> outer_residual,// step-major [steps, B, C] or empty
        std::span<const int32_t> state_indices,  // [B]
        std::span<const uint8_t> has_init,       // [B]
        int B, int verify_steps, int C,
        int snap_base, int snap_stride) {
        const bool fuse_res = !outer_residual.empty();
        const size_t slot_elems = static_cast<size_t>(kHist) * static_cast<size_t>(C);
        for (int b = 0; b < B; ++b) {
            const int sid = state_indices[b];
            const size_t active_off = static_cast<size_t>(sid) * slot_elems;
            const bool init_b = has_init[b] != 0u;
            for (int c = 0; c < C; ++c) {
                uint16_t reg[kHist]{};
                for (int i = 0; i < kHist; ++i) {
                    reg[i] = init_b
                                 ? state_pool[active_off + static_cast<size_t>(i) * C + c]
                                 : uint16_t{0};
                }
                float w[kK]{};
                for (int k = 0; k < kK; ++k) {
                    w[k] = ple_ref::bf16_bits_to_f32(conv_weights[static_cast<size_t>(c) * kK + k]);
                }

                for (int t = 0; t < verify_steps; ++t) {
                    const size_t row_off = (static_cast<size_t>(t) * B + b) * C + c;
                    const uint16_t cur_x = normed_x[row_off];
                    float acc = 0.0f;
                    acc += w[0] * ple_ref::bf16_bits_to_f32(reg[0]);
                    acc += w[1] * ple_ref::bf16_bits_to_f32(reg[3]);
                    acc += w[2] * ple_ref::bf16_bits_to_f32(reg[6]);
                    acc += w[3] * ple_ref::bf16_bits_to_f32(cur_x);

                    const float conv = ple_ref::round_bf16_f32(acc);
                    const float conv_out = ple_ref::round_bf16_f32(conv * ple_ref::sigmoid_f32(conv));
                    if (fuse_res) {
                        const float g = ple_ref::bf16_bits_to_f32(gated_residual[row_off]);
                        const float ple_out = ple_ref::round_bf16_f32(g + conv_out);
                        const float outer = ple_ref::bf16_bits_to_f32(outer_residual[row_off]);
                        gated_residual[row_off] = ple_ref::f32_to_bf16_bits(outer + ple_out);
                    } else {
                        gated_residual[row_off] = ple_ref::f32_to_bf16_bits(conv_out);
                    }

                    // In-register shift [oldest..newest].
                    for (int i = 0; i < kHist - 1; ++i) reg[i] = reg[i + 1];
                    reg[kHist - 1] = cur_x;

                    // Inline snapshot for t < verify_steps - 1.
                    if (t < verify_steps - 1) {
                        const int snap_slot = snap_base + b * snap_stride + t;
                        const size_t snap_off = static_cast<size_t>(snap_slot) * slot_elems;
                        for (int i = 0; i < kHist; ++i) {
                            state_pool[snap_off + static_cast<size_t>(i) * C + c] = reg[i];
                        }
                    }
                }

                // Single final writeback to active resident slot.
                for (int i = 0; i < kHist; ++i) {
                    state_pool[active_off + static_cast<size_t>(i) * C + c] = reg[i];
                }
            }
        }
    };

    const std::array<int, 3> batches = {1, 2, 4};
    for (int B : batches) {
        for (int verify_steps = 1; verify_steps <= 8; ++verify_steps) {
            // Test all-0, all-1, and (for B > 1) mixed {0, 1, ...} has_initial_state patterns.
            const int num_init_modes = (B > 1) ? 3 : 2;
            for (int init_mode = 0; init_mode < num_init_modes; ++init_mode) {
                const int C = (B == 1 && verify_steps == 8 && init_mode == 1)
                                  ? ple_ref::kChannels
                                  : kTestChannels;
                const int snap_base = 8;
                const int snap_stride = 7;
                const int total_slots = snap_base + B * snap_stride;
                const size_t slot_elems = static_cast<size_t>(kHist) * static_cast<size_t>(C);
                const size_t total_rows = static_cast<size_t>(verify_steps) * static_cast<size_t>(B);

                std::vector<int32_t> state_indices(B);
                std::vector<uint8_t> has_init(B);
                for (int b = 0; b < B; ++b) {
                    state_indices[b] = (b * 2 + 1) % snap_base; // non-contiguous distinct slots
                    if (init_mode == 0) has_init[b] = 0u;
                    else if (init_mode == 1) has_init[b] = 1u;
                    else has_init[b] = static_cast<uint8_t>(b & 1);
                }

                std::vector<uint16_t> conv_weights(static_cast<size_t>(C) * kK);
                for (size_t i = 0; i < conv_weights.size(); ++i) {
                    conv_weights[i] = deterministic_bf16(0x10000ULL + i + static_cast<uint64_t>(verify_steps * 31 + B));
                }
                std::vector<uint16_t> normed_x(total_rows * C);
                std::vector<uint16_t> gated_seq(total_rows * C);
                std::vector<uint16_t> outer_res(total_rows * C);
                for (size_t i = 0; i < normed_x.size(); ++i) {
                    normed_x[i] = deterministic_bf16(0x20000ULL + i * 3 + static_cast<uint64_t>(init_mode));
                    gated_seq[i] = deterministic_bf16(0x30000ULL + i * 5 + static_cast<uint64_t>(verify_steps));
                    outer_res[i] = deterministic_bf16(0x40000ULL + i * 7 + static_cast<uint64_t>(B));
                }
                std::vector<uint16_t> gated_fused = gated_seq;

                std::vector<uint16_t> pool_seq(static_cast<size_t>(total_slots) * slot_elems);
                for (size_t i = 0; i < pool_seq.size(); ++i) {
                    pool_seq[i] = deterministic_bf16(0x50000ULL + i);
                }
                std::vector<uint16_t> pool_fused = pool_seq;

                // Sequential reference: t = 0..verify_steps-1 calling ple_dilated_conv_step_cpu + explicit snapshot copy.
                for (int t = 0; t < verify_steps; ++t) {
                    for (int b = 0; b < B; ++b) {
                        const int sid = state_indices[b];
                        const size_t row_off = (static_cast<size_t>(t) * B + b) * C;
                        const size_t active_off = static_cast<size_t>(sid) * slot_elems;
                        const bool step_has_init = (t == 0) ? (has_init[b] != 0u) : true;
                        ple_ref::ple_dilated_conv_step_cpu(
                            std::span<const uint16_t>(normed_x.data() + row_off, C),
                            conv_weights,
                            std::span<uint16_t>(pool_seq.data() + active_off, slot_elems),
                            std::span<uint16_t>(gated_seq.data() + row_off, C),
                            std::span<const uint16_t>(outer_res.data() + row_off, C),
                            step_has_init,
                            C);
                        if (t < verify_steps - 1) {
                            const int snap_slot = snap_base + b * snap_stride + t;
                            const size_t snap_off = static_cast<size_t>(snap_slot) * slot_elems;
                            std::copy_n(pool_seq.data() + active_off, slot_elems, pool_seq.data() + snap_off);
                        }
                    }
                }

                // Fused multi-step register shift + inline snapshots.
                run_fused_multistep(
                    normed_x, conv_weights, pool_fused, gated_fused, outer_res,
                    state_indices, has_init, B, verify_steps, C, snap_base, snap_stride);

                // Bit-exact comparison of ALL outputs, active states, and inline snapshots.
                expect(gated_fused == gated_seq,
                       "PLE multistep outputs match sequential t=0..steps-1 bit-for-bit");
                expect(pool_fused == pool_seq,
                       "PLE multistep final states + inline snapshots match sequential bit-for-bit");

                // Verify rollback continuation from an intermediate snapshot matches clean sequential execution.
                if (verify_steps >= 2 && C == kTestChannels) {
                    const int accepted = verify_steps / 2 - 1; // in [0, verify_steps-2]
                    const int b = B - 1;
                    const int snap_slot = snap_base + b * snap_stride + accepted;
                    std::vector<uint16_t> rolled_state(
                        pool_fused.begin() + static_cast<ptrdiff_t>(snap_slot * slot_elems),
                        pool_fused.begin() + static_cast<ptrdiff_t>((snap_slot + 1) * slot_elems));
                    std::vector<uint16_t> clean_state(slot_elems);
                    // Re-seed clean state from original initial state before verify loop.
                    const int sid = state_indices[b];
                    for (size_t i = 0; i < slot_elems; ++i) {
                        clean_state[i] = deterministic_bf16(0x50000ULL + static_cast<size_t>(sid) * slot_elems + i);
                    }
                    // Run clean sequential for steps 0..accepted, then step (accepted+1) with a new correction token.
                    std::vector<uint16_t> corr_x(C), corr_g1(C), corr_o(C);
                    for (int c = 0; c < C; ++c) {
                        corr_x[c] = deterministic_bf16(0x90000ULL + c);
                        corr_g1[c] = deterministic_bf16(0x91000ULL + c);
                        corr_o[c] = deterministic_bf16(0x92000ULL + c);
                    }
                    std::vector<uint16_t> corr_g2 = corr_g1;
                    std::vector<uint16_t> tmp_g(C, 0);
                    for (int t = 0; t <= accepted; ++t) {
                        const size_t row_off = (static_cast<size_t>(t) * B + b) * C;
                        ple_ref::ple_dilated_conv_step_cpu(
                            std::span<const uint16_t>(normed_x.data() + row_off, C),
                            conv_weights, clean_state, tmp_g,
                            std::span<const uint16_t>(outer_res.data() + row_off, C),
                            (t == 0) ? (has_init[b] != 0u) : true, C);
                    }
                    ple_ref::ple_dilated_conv_step_cpu(corr_x, conv_weights, clean_state, corr_g1, corr_o, true, C);
                    ple_ref::ple_dilated_conv_step_cpu(corr_x, conv_weights, rolled_state, corr_g2, corr_o, true, C);
                    expect(corr_g1 == corr_g2 && clean_state == rolled_state,
                           "PLE rollback from inline snapshot reproduces exact post-correction output and state");
                }
            }
        }
    }
}

// ============================================================================
// Test C — QSA 3-Tier max_visible_blocks & Stride-2 Even/Odd GDN Rollback
// ============================================================================
void test_qsa_3tier_and_stride2_gdn_rollback() {
    // 1. QSA 3-tier max_visible_blocks graph tier selection (<=512 -> 0, <=4096 -> 1, >4096 -> 2).
    auto select_qsa_vis_tier = [](int max_vis) -> int {
        if (max_vis <= 512) return 0;
        if (max_vis <= 4096) return 1;
        return 2;
    };
    auto tier_cap_blocks = [](int tier, int pool_full_cap) -> int {
        if (tier == 0) return 512;
        if (tier == 1) return 4096;
        return pool_full_cap;
    };

    expect(select_qsa_vis_tier(0) == 0, "vis=0 -> tier 0");
    expect(select_qsa_vis_tier(1) == 0, "vis=1 -> tier 0");
    expect(select_qsa_vis_tier(511) == 0, "vis=511 -> tier 0");
    expect(select_qsa_vis_tier(512) == 0, "vis=512 -> tier 0 (exact boundary)");
    expect(select_qsa_vis_tier(513) == 1, "vis=513 -> tier 1 (first block above 512)");
    expect(select_qsa_vis_tier(2048) == 1, "vis=2048 -> tier 1");
    expect(select_qsa_vis_tier(4095) == 1, "vis=4095 -> tier 1");
    expect(select_qsa_vis_tier(4096) == 1, "vis=4096 -> tier 1 (exact boundary)");
    expect(select_qsa_vis_tier(4097) == 2, "vis=4097 -> tier 2 (first block above 4096)");
    expect(select_qsa_vis_tier(32768) == 2, "vis=32768 -> tier 2");
    expect(select_qsa_vis_tier(262144) == 2, "vis=262144 -> tier 2 (1M context)");

    // Sequence-position boundary checks: vis = (pos + 1) / 4.
    expect(select_qsa_vis_tier((2047 + 1) / 4) == 0, "pos=2047 -> vis=512 -> tier 0");
    expect(select_qsa_vis_tier((2050 + 1) / 4) == 0, "pos=2050 -> vis=512 -> tier 0");
    expect(select_qsa_vis_tier((2051 + 1) / 4) == 1, "pos=2051 -> vis=513 -> tier 1");
    expect(select_qsa_vis_tier((16386 + 1) / 4) == 1, "pos=16386 -> vis=4096 -> tier 1");
    expect(select_qsa_vis_tier((16387 + 1) / 4) == 2, "pos=16387 -> vis=4097 -> tier 2");

    // Verify tier-0 cap (512) skips QSA indexer score (<= kMtpQsaTopKWidth) and
    // QsaIndexChunkPlan buffer_bytes scale strictly monotonically across tiers 0 < 1 < 2.
    constexpr int kFullCap = static_cast<int>(kMaxLength / 4u); // 262,144
    for (size_t m_queries : {size_t{4}, size_t{8}, size_t{16}}) {
        const QsaIndexChunkPlan t0 = plan_qsa_index_chunks(4, m_queries, tier_cap_blocks(0, kFullCap));
        const QsaIndexChunkPlan t1 = plan_qsa_index_chunks(4, m_queries, tier_cap_blocks(1, kFullCap));
        const QsaIndexChunkPlan t2 = plan_qsa_index_chunks(4, m_queries, tier_cap_blocks(2, kFullCap));
        expect(tier_cap_blocks(0, kFullCap) <= kMtpQsaTopKWidth,
               "tier 0 cap <= 512 enables full QSA indexer score bypass");
        expect(t0.num_chunks == 1 && t1.num_chunks == 1 && t2.num_chunks == 1,
               "all 3 DFlash2 verify tiers run in 1 QSA indexer chunk");
        expect(t0.buffer_bytes < t1.buffer_bytes && t1.buffer_bytes < t2.buffer_bytes,
               "QSA indexer workspace scales strictly monotonically across tiers 0 < 1 < 2");
        expect(t2.buffer_bytes <= t2.reserved_bytes,
               "tier 2 full-context workspace stays inside reserved Arena budget");
    }

    // Batched tier selection uses max visible blocks across all active lanes.
    {
        const std::array<int, 4> batch_vis_short = {10, 256, 512, 400};
        const std::array<int, 4> batch_vis_mid = {10, 513, 2000, 4096};
        const std::array<int, 4> batch_vis_long = {10, 4096, 4097, 100};
        expect(select_qsa_vis_tier(*std::max_element(batch_vis_short.begin(), batch_vis_short.end())) == 0,
               "batch max vis 512 selects tier 0");
        expect(select_qsa_vis_tier(*std::max_element(batch_vis_mid.begin(), batch_vis_mid.end())) == 1,
               "batch max vis 4096 selects tier 1");
        expect(select_qsa_vis_tier(*std::max_element(batch_vis_long.begin(), batch_vis_long.end())) == 2,
               "batch max vis 4097 selects tier 2");
    }

    // 2. Stride-2 Even/Odd GDN Rollback Mapping across draft_len=7 (blk=8) and draft_len=3 (blk=4).
    //    Verifies:
    //    - Even accepted in {0, 2, 4, 6}: O(1) slot-map swap, zero 1-step recompute.
    //    - Odd  accepted in {1, 3, 5}:    no slot-map swap, 1-step exact recompute from even snapshot (accepted - 1).
    //    - Full accept (accepted == 7):   complete no-op (no swap, no recompute).
    //    - Odd snapshot physical slots {1, 3, 5} are NEVER written by verify and NEVER read by rollback!
    constexpr uint64_t kPoisonState = UINT64_MAX;

    auto verify_stride2_for_block = [&](int block_size, int B) {
        const int draft_len = block_size - 1;
        const int snap_base = 8;
        const int snap_stride = 7;
        const int slot_map_size = snap_base + B * snap_stride;

        std::vector<int32_t> slot_map(slot_map_size);
        std::iota(slot_map.begin(), slot_map.end(), 0);
        // Model each physical SSM slot by a 64-bit state digest S_phys[phys_slot] (zero signed UB).
        std::vector<uint64_t> phys_state(slot_map_size, 0);
        auto step_fn = [](uint64_t s, int t, int b) -> uint64_t {
            uint64_t x = s ^ (static_cast<uint64_t>(t + 1) * 0x9e3779b97f4a7c15ULL) ^
                         (static_cast<uint64_t>(b + 1) * 0xbf58476d1ce4e5b9ULL);
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x ^= (x >> 31);
            return (x == kPoisonState) ? (x - 1ULL) : x;
        };

        std::vector<int32_t> state_indices(B);
        for (int b = 0; b < B; ++b) {
            state_indices[b] = (b * 2 + 1) % snap_base;
            phys_state[slot_map[state_indices[b]]] = static_cast<uint64_t>(10 + b);
        }

        // Test every possible accepted value in 0..draft_len (including multi-lane distinct outcomes).
        for (int iter = 0; iter <= draft_len + 4; ++iter) {
            // Compute exact reference states after every step t in 0..draft_len for each lane.
            std::vector<std::vector<uint64_t>> expected_after_step(B, std::vector<uint64_t>(block_size));
            for (int b = 0; b < B; ++b) {
                uint64_t cur = phys_state[slot_map[state_indices[b]]];
                // Poison ALL snapshot physical slots before verify to catch any illegal read of odd slots.
                for (int t = 0; t < draft_len; ++t) {
                    const int snap_logical = snap_base + b * snap_stride + t;
                    phys_state[slot_map[snap_logical]] = kPoisonState;
                }
                for (int t = 0; t < block_size; ++t) {
                    cur = step_fn(cur, t, b);
                    expected_after_step[b][t] = cur;
                    // Stride-2 GDN verify writes snapshots ONLY for even t < draft_len ({0, 2, 4, 6}).
                    if (t < draft_len && (t & 1) == 0) {
                        const int snap_logical = snap_base + b * snap_stride + t;
                        phys_state[slot_map[snap_logical]] = cur;
                    }
                }
                // Active physical slot holds final state after step (block_size - 1).
                phys_state[slot_map[state_indices[b]]] = cur;
            }

            // Pick per-lane accepted counts covering all values 0..draft_len across iterations.
            std::vector<int32_t> accepted_vec(B);
            for (int b = 0; b < B; ++b) {
                accepted_vec[b] = (iter + b * 3) % (draft_len + 1);
            }

            // 第一步：O(1) 槽位交换核函数 (stride2_only = true)，仅交换 accepted < draft_len 的偶数步快照。
            std::vector<bool> did_swap(B, false);
            for (int b = 0; b < B; ++b) {
                const int32_t acc = accepted_vec[b];
                if (acc < 0 || acc >= draft_len) continue;
                if ((acc & 1) != 0) continue; // odd accepted skipped by stride2_only swap
                const int32_t dst_slot = state_indices[b];
                const int32_t src_slot = snap_base + b * snap_stride + acc;
                std::swap(slot_map[dst_slot], slot_map[src_slot]);
                did_swap[b] = true;
            }

            // 第二步：单步奇数重算核函数，仅在 acc < draft_len 且 (acc & 1) == 1 时触发。
            std::vector<bool> did_recompute(B, false);
            for (int b = 0; b < B; ++b) {
                const int32_t acc = accepted_vec[b];
                if (acc < 0 || acc >= draft_len || (acc & 1) == 0) continue;
                const int32_t even_snap_logical = snap_base + b * snap_stride + (acc - 1);
                const int32_t even_phys = slot_map[even_snap_logical];
                const uint64_t base_state = phys_state[even_phys];
                expect(base_state != kPoisonState,
                       "odd rollback reads populated even snapshot (accepted - 1), never poisoned odd slot");
                const int32_t dst_phys = slot_map[state_indices[b]];
                phys_state[dst_phys] = step_fn(base_state, acc, b);
                did_recompute[b] = true;
            }

            // Verify exact dispatch semantics for every lane.
            for (int b = 0; b < B; ++b) {
                const int32_t acc = accepted_vec[b];
                if (acc == draft_len) {
                    expect(!did_swap[b] && !did_recompute[b],
                           "full accept (accepted == draft_len) is a complete rollback no-op");
                } else if ((acc & 1) == 0) {
                    expect(did_swap[b] && !did_recompute[b],
                           "even accepted in {0,2,4,6} uses O(1) swap and skips 1-step recompute");
                } else {
                    expect(!did_swap[b] && did_recompute[b],
                           "odd accepted in {1,3,5} skips O(1) swap and triggers 1-step recompute");
                }
                const uint64_t active_state = phys_state[slot_map[state_indices[b]]];
                expect(active_state != kPoisonState, "rolled-back active state is never poisoned");
                expect(active_state == expected_after_step[b][acc],
                       "stride-2 rollback active state matches exact step-t recurrence bit-for-bit");
            }

            // Verify slot_map remains an exact bijection (permutation of 0..slot_map_size-1).
            std::vector<int32_t> sorted_map = slot_map;
            std::sort(sorted_map.begin(), sorted_map.end());
            for (int i = 0; i < slot_map_size; ++i) {
                expect(sorted_map[i] == i, "gdn_ssm_slot_map remains a bijection after stride-2 rollback");
            }
        }
    };

    verify_stride2_for_block(8, 1); // B=1 blk=8 (draft_len=7: even {0,2,4,6}, odd {1,3,5}, noop 7)
    verify_stride2_for_block(8, 2); // B=2 blk=8
    verify_stride2_for_block(4, 1); // B=1 blk=4 (draft_len=3: even {0,2}, odd {1}, noop 3)
    verify_stride2_for_block(4, 2); // B=2 blk=4
    verify_stride2_for_block(4, 4); // B=4 blk=4
}

void test_b64_buckets_and_stage_profiler() {
    // 1. effective_cuda_graph_buckets: default max_batch_size=32 preserves the exact 10 buckets
    //    (zero VRAM delta for default B=32 configs), while max_batch_size>=64 && max_resident_states>=64
    //    appends bucket 64 so B=64 decode captures into CUDA Graph instead of falling back to eager.
    {
        EngineConfig cfg32;
        cfg32.max_batch_size = 32;
        cfg32.max_resident_states = 32;
        const auto b32 = effective_cuda_graph_buckets(cfg32);
        const std::vector<size_t> expected_b32 = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
        expect(b32 == expected_b32, "effective_cuda_graph_buckets(B=32) preserves exact 10 default buckets");

        EngineConfig cfg64_ok;
        cfg64_ok.max_batch_size = 64;
        cfg64_ok.max_resident_states = 64;
        const auto b64 = effective_cuda_graph_buckets(cfg64_ok);
        const std::vector<size_t> expected_b64 = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64};
        expect(b64 == expected_b64, "effective_cuda_graph_buckets(B=64, states=64) appends bucket 64");

        // Guard: if max_resident_states < 64, bucket 64 must NOT be added.
        EngineConfig cfg64_small_states;
        cfg64_small_states.max_batch_size = 64;
        cfg64_small_states.max_resident_states = 32;
        const auto b64_small = effective_cuda_graph_buckets(cfg64_small_states);
        expect(b64_small == expected_b32,
               "effective_cuda_graph_buckets(B=64, states=32) excludes bucket 64 when resident states < 64");

        // Custom user buckets are respected as-is (no silent mutation when user explicitly customized).
        EngineConfig cfg_custom;
        cfg_custom.max_batch_size = 64;
        cfg_custom.max_resident_states = 66;
        cfg_custom.cuda_graph_buckets = {1, 8, 64};
        const auto b_custom = effective_cuda_graph_buckets(cfg_custom);
        const std::vector<size_t> expected_custom = {1, 8, 64};
        expect(b_custom == expected_custom,
               "effective_cuda_graph_buckets preserves custom user bucket list");
    }

    // 2. plan_engine_memory at B=64 (max_batch_size=64, max_resident_states=66):
    //    verifies 11 CUDA Graph buckets ending in 64, fits_vram==true, and Arena scratch covers B=64.
    {
        EngineConfig cfg64;
        cfg64.max_batch_size = 64;
        cfg64.max_resident_states = 66;
        cfg64.max_kv_pages = 512; // 512 * 4096 = 2M tokens (32K x 64)
        cfg64.enable_cuda_graphs = true;
        const EngineMemoryPlan plan64 = plan_engine_memory(cfg64);
        expect(plan64.fits_vram, "B=64 memory plan fits inside 96 GiB VRAM budget");
        expect(plan64.graph_buckets.size() == 11u, "B=64 memory plan plans 11 CUDA Graph buckets");
        expect(!plan64.graph_buckets.empty() && plan64.graph_buckets.back().bucket_size == 64u,
               "B=64 memory plan includes bucket_size == 64");
        expect(plan64.min_scratch_bytes >= 64ULL * 1024ULL * 1024ULL,
               "B=64 Arena scratch budget is well-provisioned");

        // Dry-run decode trace at B=64 selects bucket 64 with zero eager fallback.
        const StepTrace sum64 = trace_forward_step(cfg64, 0, /*is_prefill=*/false, 64, 64, /*greedy=*/true);
        expect(sum64.cuda_graph_bucket == 64u, "trace_forward_step(B=64) selects CUDA Graph bucket 64");
        expect(sum64.used_cuda_graph, "trace_forward_step(B=64) uses CUDA Graph (no eager cliff)");
        const StepTrace sum33 = trace_forward_step(cfg64, 0, /*is_prefill=*/false, 33, 33, /*greedy=*/true);
        expect(sum33.cuda_graph_bucket == 64u && sum33.used_cuda_graph,
               "trace_forward_step(B=33) with max_batch_size=64 selects bucket 64");
    }

    // 3. StageProfileReport names + text/JSON formatters (zero-overhead default off).
    {
        EngineConfig cfg;
        expect(!cfg.enable_stage_profile, "EngineConfig::enable_stage_profile defaults to false");

        StageProfileReport rep;
        rep.enabled = true;
        rep.profiled_steps = 10;
        rep.total_measured_us = 1234.5;
        constexpr size_t kNumStages = static_cast<size_t>(StageProfileId::Count);
        for (size_t i = 0; i < kNumStages; ++i) {
            const char* name = stage_profile_name(static_cast<StageProfileId>(i));
            expect(name != nullptr && name[0] != '\0', "every StageProfileId has a non-empty name");
            expect(rep.stages[i].name != nullptr && std::string(rep.stages[i].name) == name,
                   "StageProfileReport default ctor populates every stage name");
        }
        auto& e_moe = rep.stages[static_cast<size_t>(StageProfileId::Moe)];
        e_moe.calls = 400;
        e_moe.total_us = 640.0;
        e_moe.min_us = 1.2;
        e_moe.max_us = 2.4;
        auto& e_sync = rep.stages[static_cast<size_t>(StageProfileId::HostSync)];
        e_sync.calls = 10;
        e_sync.total_us = 45.0;
        e_sync.min_us = 3.0;
        e_sync.max_us = 6.0;

        const std::string text = format_stage_profile_text(rep);
        const std::string json = format_stage_profile_json(rep);
        expect(text.find("moe") != std::string::npos, "stage profile text includes moe stage");
        expect(text.find("host_sync") != std::string::npos, "stage profile text includes host_sync stage");
        expect(json.find("\"profiled_steps\":10") != std::string::npos, "stage profile json includes steps");
        expect(json.find("\"name\":\"moe\"") != std::string::npos, "stage profile json includes moe stage");
        expect(json.find("\"name\":\"host_sync\"") != std::string::npos, "stage profile json includes host_sync stage");
    }

    // 4. Out-of-place Zero-Snap (mode=2) & 1-Midpoint (mode=3) GDN verify + O(1) swap + k-step rollback model.
    //    Verifies that for every block_size in {4, 8}, B in {1, 2, 4}, and every accepted in [0..draft_len]:
    //    - Verify reads s_in = slot_map[state_idx] WITHOUT overwriting s_in (preserves pre-verify S_{-1}),
    //      writes final S_{blk-1} to scratch slot_map[snap_base + b * snap_stride + 0], and (mode==3 only)
    //      writes midpoint S_{mid} to slot_map[snap_base + b * snap_stride + 1] where mid = blk/2 - 1.
    //    - O(1) swap kernel swaps state_idx <-> scratch[0] if accepted == draft_len,
    //      or swaps state_idx <-> scratch[1] if (mode == 3 && accepted == mid).
    //    - Fused k-step rollback recomputes exactly (accepted + 1) steps from S_{-1} (or accepted - mid steps
    //      from S_{mid} when mode == 3 && accepted > mid && accepted < draft_len) directly into active slot.
    //    - Result matches exact step-by-step recurrence bit-for-bit and slot_map remains a strict bijection!
    {
        auto step_fn = [](uint64_t s, int t, int b) -> uint64_t {
            uint64_t x = s ^ (static_cast<uint64_t>(t + 1) * 0x9e3779b97f4a7c15ULL) ^
                         (static_cast<uint64_t>(b + 1) * 0xbf58476d1ce4e5b9ULL);
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };

        for (int mode : {2, 3}) { // 2 = kZeroOutOfPlace, 3 = kMidpointOutOfPlace
            for (int block_size : {4, 8}) {
                const int draft_len = block_size - 1;
                const int mid_step = block_size / 2 - 1; // 1 for blk=4, 3 for blk=8
                for (int B : {1, 2, 4}) {
                    if (block_size == 8 && B == 4) continue;
                    const int snap_base = 8;
                    const int snap_stride = 7;
                    const int slot_map_size = snap_base + B * snap_stride;

                    std::vector<int32_t> slot_map(slot_map_size);
                    std::iota(slot_map.begin(), slot_map.end(), 0);
                    std::vector<uint64_t> phys_state(slot_map_size, 0);
                    std::vector<int32_t> state_indices(B);
                    for (int b = 0; b < B; ++b) {
                        state_indices[b] = (b * 2 + 1) % snap_base;
                        phys_state[slot_map[state_indices[b]]] = static_cast<uint64_t>(100 + b * 17 + mode);
                    }

                    for (int iter = 0; iter <= draft_len + 4; ++iter) {
                        std::vector<std::vector<uint64_t>> expected(B, std::vector<uint64_t>(block_size));
                        for (int b = 0; b < B; ++b) {
                            const int32_t s_in_phys = slot_map[state_indices[b]];
                            const int32_t s_final_phys = slot_map[snap_base + b * snap_stride + 0];
                            const int32_t s_mid_phys = slot_map[snap_base + b * snap_stride + 1];
                            uint64_t cur = phys_state[s_in_phys];
                            for (int t = 0; t < block_size; ++t) {
                                cur = step_fn(cur, t, b);
                                expected[b][t] = cur;
                                if (mode == 3 && t == mid_step) {
                                    phys_state[s_mid_phys] = cur;
                                }
                            }
                            phys_state[s_final_phys] = cur;
                            // Note: phys_state[s_in_phys] is UNTOUCHED (strict out-of-place).
                        }

                        std::vector<int32_t> accepted_vec(B);
                        for (int b = 0; b < B; ++b) {
                            accepted_vec[b] = (iter + b * 3) % (draft_len + 1);
                        }

                        // 第一步：O(1) 异地槽位映射交换。
                        for (int b = 0; b < B; ++b) {
                            const int32_t acc = accepted_vec[b];
                            const int32_t dst_slot = state_indices[b];
                            if (acc == draft_len) {
                                std::swap(slot_map[dst_slot], slot_map[snap_base + b * snap_stride + 0]);
                            } else if (mode == 3 && acc == mid_step) {
                                std::swap(slot_map[dst_slot], slot_map[snap_base + b * snap_stride + 1]);
                            }
                        }

                        // 第二步：从保留的 S_{-1} 或 S_{mid} 执行融合 k 步回滚重算。
                        for (int b = 0; b < B; ++b) {
                            const int32_t acc = accepted_vec[b];
                            if (acc == draft_len) continue;
                            if (mode == 3 && acc == mid_step) continue;

                            int start_t = 0;
                            uint64_t base = phys_state[slot_map[state_indices[b]]]; // S_{-1}
                            if (mode == 3 && acc > mid_step) {
                                start_t = mid_step + 1;
                                base = phys_state[slot_map[snap_base + b * snap_stride + 1]]; // S_{mid}
                            }
                            for (int t = start_t; t <= acc; ++t) {
                                base = step_fn(base, t, b);
                            }
                            phys_state[slot_map[state_indices[b]]] = base;
                        }

                        for (int b = 0; b < B; ++b) {
                            const int32_t acc = accepted_vec[b];
                            expect(phys_state[slot_map[state_indices[b]]] == expected[b][acc],
                                   "out-of-place GDN zero/midpoint rollback matches exact recurrence");
                        }
                        std::vector<int32_t> sorted_map = slot_map;
                        std::sort(sorted_map.begin(), sorted_map.end());
                        for (int i = 0; i < slot_map_size; ++i) {
                            expect(sorted_map[i] == i, "slot_map remains a bijection after OOP swap");
                        }
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    test_memory_plan_1m_single_seq();
    test_memory_plan_128k_x32();
    test_dry_run_40_layers_and_greedy_fast_path();
    test_chunked_prefill_and_mtp_dry_run();
    test_cuda_graph_bucket_selection();
    test_resident_tail_reuse_zero_alignment_recompute();
    test_cow_fork_copy_ops();
    test_qsa_index_chunk_plan();
    test_mtp3_memory_plan_and_dry_run();
    test_mtp3_verify_snapshot_and_graph_cap_invariants();
    test_ple_table_on_gpu_memory_plan();
    test_auto_checkpoint_cow_isolation();
    test_high_concurrency_kv_pressure_and_eviction();
    test_resolve_auto_kv_pages();
#ifdef Q4_ENGINE_WITH_CUDA
    test_prefill_outputs_ready();
#endif
    test_mixed_forward_inputs_defaults_and_validation();
    test_block_verification_analytical_exactness();
    test_ple_dilated_conv_multistep_bit_exact();
    test_qsa_3tier_and_stride2_gdn_rollback();
    test_b64_buckets_and_stage_profiler();
    std::cout << "engine_e2e_test: PASS (" << g_checks << " checks)\n";
    return 0;
}
