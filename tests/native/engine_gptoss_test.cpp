#include "engine/models/gptoss/engine.hpp"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void test_geometry_and_layer_mapping() {
    using namespace q4::engine;

    check(kGptOssNumLayers == 36u, "gpt-oss-120b has 36 layers");
    check(kGptOssNumSwaLayers == 18u, "gpt-oss-120b has 18 SWA layers");
    check(kGptOssNumGlobalLayers == 18u, "gpt-oss-120b has 18 global layers");
    check(kGptOssQkvDim == 5120u, "fused QKV dim == 5120");
    check(kGptOssGateUpDim == 5760u, "interleaved gate+up dim == 5760");
    check(kGptOssSwaRingCapacity == 256u, "physical SWA ring capacity == 256");
    check(kGptOssGlobalKvPageBytes == 9437184ULL, "global KV page bytes == 9,437,184 B");
    check(kGptOssSwaSlotBytes == 9437184ULL, "SWA slot bytes == 9,437,184 B");

    size_t swa_cnt = 0;
    size_t global_cnt = 0;
    for (size_t l = 0; l < kGptOssNumLayers; ++l) {
        if (gptoss_is_swa_layer(l)) {
            check(!gptoss_is_global_layer(l), "even layer is SWA only");
            check(gptoss_swa_layer_index(l) == swa_cnt, "SWA layer index monotonic");
            ++swa_cnt;
        } else {
            check(gptoss_is_global_layer(l), "odd layer is global");
            check(gptoss_global_layer_index(l) == global_cnt, "global layer index monotonic");
            ++global_cnt;
        }
    }
    check(swa_cnt == kGptOssNumSwaLayers, "18 SWA layers counted");
    check(global_cnt == kGptOssNumGlobalLayers, "18 global layers counted");

    // 20B runtime shape geometry check.
    const auto s20 = GptOssRuntimeShape::gptoss_20b();
    check(gptoss_num_swa_layers(s20) == 12u, "gpt-oss-20b has 12 SWA layers");
    check(gptoss_num_global_layers(s20) == 12u, "gpt-oss-20b has 12 global layers");
    check(gptoss_global_kv_page_bytes(s20) == 6291456ULL, "20b global KV page == 6 MiB");
    check(gptoss_swa_slot_bytes(s20) == 6291456ULL, "20b SWA slot == 6 MiB");

    // Host serialization byte helpers.
    check(gptoss_serialized_kv_page_bytes(0u) == 0u, "0 valid tokens serializes 0 bytes");
    check(gptoss_serialized_kv_page_bytes(256u) == kGptOssGlobalKvPageBytes,
          "full page serialization matches page size");
    check(gptoss_serialized_kv_page_bytes(128u) == kGptOssGlobalKvPageBytes / 2u,
          "half page serialization matches half size");
    check(gptoss_serialized_swa_slot_bytes(0u) == 0u, "0 committed pos SWA serializes 0 bytes");
    check(gptoss_serialized_swa_slot_bytes(128u) == kGptOssSwaSlotBytes / 2u,
          "full 128-token SWA window is half of 256-entry ring");
    check(gptoss_serialized_swa_slot_bytes(500u) == kGptOssSwaSlotBytes / 2u,
          "SWA serialization clamps at 128-token window");
}

void test_memory_planning_and_auto_kv_sizing() {
    using namespace q4::engine;

    GptOssEngineConfig cfg{};
    cfg.max_batch_size = 64;
    cfg.max_batched_tokens = 8192;
    cfg.max_kv_pages = 512; // 128K tokens
    cfg.max_swa_slots = 66;

    const auto plan = plan_gptoss_engine_memory(cfg);
    check(plan.fits_vram, "gpt-oss-120b with 128K KV fits 96 GiB");
    check(plan.supports_128k_single_seq, "512 pages supports 128K context");
    check(plan.weight_vram_bytes == GptOssConfig::kExpectedRawWeightBytes,
          "raw checkpoint bytes == 65,248,815,744 B");
    check(plan.weights_total_vram_bytes >= plan.weight_vram_bytes,
          "aligned weights >= raw weights");
    check(plan.global_kv_pool_bytes == 512ULL * kGptOssGlobalKvPageBytes,
          "512-page global KV pool exact (4.5 GiB)");
    check(plan.swa_ring_pool_bytes == 66ULL * kGptOssSwaSlotBytes,
          "66-slot SWA ring pool exact (594 MiB)");
    check(plan.headroom_bytes > static_cast<int64_t>(25ULL << 30),
          "128K config leaves >25 GiB headroom on 96 GiB");

    // Auto KV sizing on 96 GiB RTX PRO 6000 Blackwell (util=0.95 -> ~3000+ pages).
    const auto auto_95 = resolve_gptoss_auto_kv_pages(
        cfg, kGptOssSm120VramBytes, kGptOssSm120VramBytes, 0.95, /*explicit_kv_cap=*/false);
    check(auto_95.ok, "auto KV sizing at 0.95 utilization succeeds");
    check(auto_95.resolved_max_kv_pages >= 3000u,
          "96 GiB at 0.95 utilization yields >= 3000 KV pages (~768K+ tokens)");
    check(!auto_95.capped_by_explicit, "uncapped auto sizing sets capped_by_explicit=false");

    // Explicit KV cap honored when smaller than auto-sized capacity.
    const auto auto_capped = resolve_gptoss_auto_kv_pages(
        cfg, kGptOssSm120VramBytes, kGptOssSm120VramBytes, 0.95, /*explicit_kv_cap=*/true);
    check(auto_capped.ok && auto_capped.capped_by_explicit &&
              auto_capped.resolved_max_kv_pages == 512u,
          "explicit KV cap bounds auto sizing");

    // Out-of-range utilization rejected.
    const auto bad_util = resolve_gptoss_auto_kv_pages(
        cfg, kGptOssSm120VramBytes, kGptOssSm120VramBytes, 0.99, false);
    check(!bad_util.ok && !bad_util.error.empty(), "util > 0.98 rejected");

    // 20B shape memory planning check.
    GptOssEngineConfig cfg20 = cfg;
    cfg20.shape = GptOssRuntimeShape::gptoss_20b();
    const auto plan20 = plan_gptoss_engine_memory(cfg20);
    check(plan20.fits_vram, "gpt-oss-20b fits 96 GiB");
    check(plan20.weights_total_vram_bytes < plan.weights_total_vram_bytes / 3u,
          "20b weights are much smaller than 120b");
}

void test_bucket_selection_and_stage_profile() {
    using namespace q4::engine;

    GptOssEngineConfig cfg{};
    cfg.max_batch_size = 64;
    const auto buckets64 = effective_gptoss_cuda_graph_buckets(cfg);
    check(buckets64.size() == 12u, "default 12 buckets up to 64");
    check(buckets64.front() == 1u && buckets64.back() == 64u, "buckets span 1..64");
    check(select_gptoss_decode_graph_bucket(0u, buckets64) == 0u, "batch 0 selects 0");
    check(select_gptoss_decode_graph_bucket(1u, buckets64) == 1u, "batch 1 selects 1");
    check(select_gptoss_decode_graph_bucket(5u, buckets64) == 6u, "batch 5 selects 6");
    check(select_gptoss_decode_graph_bucket(17u, buckets64) == 24u, "batch 17 selects 24");
    check(select_gptoss_decode_graph_bucket(49u, buckets64) == 64u, "batch 49 selects 64");
    check(select_gptoss_decode_graph_bucket(65u, buckets64) == 0u, "batch > 64 selects 0");

    cfg.max_batch_size = 16;
    const auto buckets16 = effective_gptoss_cuda_graph_buckets(cfg);
    check(!buckets16.empty() && buckets16.back() == 16u, "buckets filtered to max_batch_size=16");

    cfg.enable_cuda_graphs = false;
    check(effective_gptoss_cuda_graph_buckets(cfg).empty(),
          "disabling CUDA graphs yields empty bucket list");

    // Stage profile formatting check.
    GptOssStageProfileReport rep{};
    rep.enabled = true;
    rep.profiled_steps = 4;
    rep.stages[static_cast<size_t>(GptOssStageProfileId::MoeMxfp4)].calls = 144;
    rep.stages[static_cast<size_t>(GptOssStageProfileId::MoeMxfp4)].total_us = 9600.0;
    rep.stages[static_cast<size_t>(GptOssStageProfileId::MoeMxfp4)].min_us = 60.0;
    rep.stages[static_cast<size_t>(GptOssStageProfileId::MoeMxfp4)].max_us = 75.0;
    rep.total_measured_us = 9600.0;

    const std::string txt = format_gptoss_stage_profile_text(rep);
    const std::string js = format_gptoss_stage_profile_json(rep);
    check(txt.find("MoeMxfp4") != std::string::npos, "stage profile text contains MoeMxfp4");
    check(js.find("\"MoeMxfp4\"") != std::string::npos, "stage profile JSON contains MoeMxfp4");
    check(js.find("\"profiled_steps\":4") != std::string::npos, "stage profile JSON has steps");
}

void test_dry_run_and_validation() {
    using namespace q4::engine;

    GptOssEngineConfig cfg{};
    cfg.max_batched_tokens = 4096;
    std::vector<int32_t> prompt(5000, 123);
    const auto st = dry_run_gptoss_step(cfg, prompt, 16);
    check(st.prompt_tokens == 5000u, "dry run prompt token count");
    check(st.gen_tokens == 16u, "dry run generated token count");
    check(st.prefill_steps == 2u, "5000 prompt tokens at chunk 4096 takes 2 prefill steps");
    check(st.decode_steps == 16u, "16 decode steps");
    check(st.cuda_graph_launches == 16u, "CUDA graphs enabled counts 16 graph launches");
    check(st.eager_launches == 2u, "2 eager prefill launches");

    cfg.enable_cuda_graphs = false;
    const auto st_eager = dry_run_gptoss_step(cfg, prompt, 16);
    check(st_eager.cuda_graph_launches == 0u && st_eager.eager_launches == 18u,
          "disabling CUDA graphs runs all steps eagerly");

    // Forward input validation checks (host placeholder pointers).
    GptOssForwardInputs bad{};
    std::string err;
    check(!validate_gptoss_forward_inputs(bad, &err) && !err.empty(),
          "empty forward inputs rejected");

    const int32_t dummy[] = {0, 10, 40, 100};
    GptOssForwardInputs in{};
    in.token_ids = in.positions = in.seq_ids = in.swa_slot_ids = dummy;
    in.seq_lens = in.block_table = in.cu_seqlens_q = dummy;
    in.max_pages = 4;
    in.num_seqs = 3;
    in.total_tokens = 100;
    check(validate_gptoss_forward_inputs(in), "valid prefill inputs accepted");

    in.max_prefill_q_len = 60;
    check(validate_gptoss_forward_inputs(in), "valid max_prefill_q_len accepted");
    in.max_prefill_q_len = 30;
    check(!validate_gptoss_forward_inputs(in), "inconsistent small max_prefill_q_len rejected");

    in.num_decode_seqs = 2;
    in.num_prefill_seqs = 3;
    in.num_seqs = 5;
    in.total_tokens = 102;
    in.prefill_cu_seqlens_q = dummy;
    in.max_prefill_q_len = 60;
    check(validate_gptoss_forward_inputs(in), "valid mixed inputs accepted");
    in.prefill_cu_seqlens_q = nullptr;
    check(!validate_gptoss_forward_inputs(in), "mixed batch without prefill_cu_seqlens_q rejected");
}

} // namespace

int main() {
    test_geometry_and_layer_mapping();
    test_memory_planning_and_auto_kv_sizing();
    test_bucket_selection_and_stage_profile();
    test_dry_run_and_validation();

    if (g_failures > 0) {
        std::cerr << "engine_gptoss_test: " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "engine_gptoss_test: ALL PASSED\n";
    return 0;
}
