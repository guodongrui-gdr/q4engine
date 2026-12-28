#include "engine/models/muse/engine.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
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

    check(kMuseNumLayers == 52u, "Muse has 52 layers");
    check(kMuseNumLocalLayers == 39u, "Muse has 39 local SWA layers");
    check(kMuseNumGlobalLayers == 13u, "Muse has 13 global NoPE layers");
    check(kMuseQkvGateDim == 8704u, "Fused QKV+Gate dim is 8704");
    check(kMuseGateUpDim == 39936u, "Fused Gate+Up dim is 39936");
    check(kMuseSwaRingCapacity == 4096u, "SWA physical ring capacity == 4096");
    check(kMuseSwaSlotBytes == 163577856ULL, "SWA slot bytes == 163,577,856 B");
    check(kMuseGlobalKvBf16PageBytes == 3407872ULL, "BF16 global KV page bytes == 3,407,872 B");
    check(kMuseGlobalKvNvfp4PageBytes == 958464ULL, "NVFP4 global KV page bytes == 958,464 B");

    size_t local_cnt = 0;
    size_t global_cnt = 0;
    size_t capture_cnt = 0;
    for (size_t l = 0; l < kMuseNumLayers; ++l) {
        if (muse_is_global_layer(l)) {
            check(muse_global_layer_index(l) == global_cnt, "global layer index monotonic");
            ++global_cnt;
        } else {
            check(muse_local_layer_index(l) == local_cnt, "local layer index monotonic");
            ++local_cnt;
        }
        const int slot = muse_dflash_target_slot(l);
        if (slot >= 0) {
            check(static_cast<size_t>(slot) == capture_cnt, "dflash target layer slot monotonic");
            ++capture_cnt;
        }
    }
    check(local_cnt == kMuseNumLocalLayers, "39 local layers counted");
    check(global_cnt == kMuseNumGlobalLayers, "13 global layers counted");
    check(capture_cnt == kMuseDFlashNumTargetLayers, "5 DFlash target layers counted");
}

void test_memory_planning_bf16_and_nvfp4() {
    using namespace q4::engine;

    MuseEngineConfig cfg{};
    cfg.max_batch_size = 32;
    cfg.max_batched_tokens = 8192;
    cfg.max_kv_pages = 512; // 128K context
    cfg.max_swa_slots = 34;
    cfg.global_kv_dtype = MuseGlobalKvDtype::Bf16;

    const auto plan_bf16 = plan_muse_engine_memory(cfg);
    check(plan_bf16.fits_vram, "128K BF16 Muse fits 96 GiB");
    check(plan_bf16.supports_128k_single_seq, "512 pages supports 128K");
    check(!plan_bf16.supports_1m_single_seq, "512 pages < 1M");
    check(plan_bf16.global_kv_pool_bytes == 512ULL * kMuseGlobalKvBf16PageBytes,
          "BF16 KV pool size exact");
    check(plan_bf16.swa_ring_pool_bytes == 34ULL * kMuseSwaSlotBytes,
          "SWA ring pool size exact");
    check(plan_bf16.headroom_bytes > static_cast<int64_t>(60ULL << 30),
          "BF16 128K leaves >60 GiB headroom on 96 GiB");

    // 1M context with QAT-native NVFP4 Global KV + DFlash2-16 enabled.
    cfg.max_kv_pages = kMuseMaxPagesPerSeq; // 4096 pages = 1M tokens
    cfg.global_kv_dtype = MuseGlobalKvDtype::Nvfp4;
    cfg.dflash_model_dir = "/models/mock-muse-dflash2";
    cfg.dflash_block_size = 16;

    const auto plan_1m = plan_muse_engine_memory(cfg);
    check(plan_1m.fits_vram, "1M NVFP4 + DFlash2-16 fits 96 GiB easily");
    check(plan_1m.supports_1m_single_seq, "4096 pages supports 1M context");
    check(plan_1m.dflash_total_vram_bytes > kMuseDFlashWeightBytes, "DFlash VRAM accounted");
    check(plan_1m.global_kv_pool_bytes == 4096ULL * kMuseGlobalKvNvfp4PageBytes,
          "NVFP4 1M KV pool exact (~3.66 GiB)");

    // Auto KV sizing test.
    const auto auto_res = resolve_muse_auto_kv_pages(
        cfg, kMuseSm120VramBytes, size_t{92} << 30, 0.90, /*explicit_kv_cap=*/false);
    check(auto_res.ok, "auto KV sizing succeeds");
    check(auto_res.resolved_max_kv_pages > kMuseMaxPagesPerSeq,
          "90% of 96 GiB with NVFP4 KV fits > 1M tokens");
}

void test_stage_profile_formatting() {
    using namespace q4::engine;

    MuseStageProfileReport rep{};
    rep.enabled = true;
    rep.profiled_steps = 10;
    rep.stages[static_cast<size_t>(MuseStageProfileId::QKVGate)].calls = 520;
    rep.stages[static_cast<size_t>(MuseStageProfileId::QKVGate)].total_us = 12000.0;
    rep.stages[static_cast<size_t>(MuseStageProfileId::QKVGate)].min_us = 20.0;
    rep.stages[static_cast<size_t>(MuseStageProfileId::QKVGate)].max_us = 30.0;
    rep.total_measured_us = 12000.0;

    const std::string txt = format_muse_stage_profile_text(rep);
    const std::string js = format_muse_stage_profile_json(rep);
    check(txt.find("QKVGate") != std::string::npos, "stage profile text has QKVGate");
    check(js.find("\"QKVGate\"") != std::string::npos, "stage profile json has QKVGate");
    check(js.find("\"profiled_steps\":10") != std::string::npos, "stage profile json has steps");
}

void test_dry_run_and_validation() {
    using namespace q4::engine;

    MuseEngineConfig cfg{};
    std::vector<int32_t> prompt(300, 42);
    const auto st = dry_run_muse_step(cfg, prompt, 8);
    check(st.prompt_tokens == 300u, "dry run prompt count");
    check(st.gen_tokens == 8u, "dry run gen count");
    check(st.prefill_steps == 1u, "dry run single chunk prefill");
    check(st.decode_steps == 8u, "dry run 8 decode steps");
    check(st.cuda_graph_launches == 8u, "dry run uses CUDA Graph on decode");

    MuseForwardInputs bad{};
    std::string err;
    check(!validate_muse_forward_inputs(bad, &err), "empty forward inputs rejected");
    check(!err.empty(), "error message populated");

    // Validation uses host metadata only. The pointers stand in for device arrays.
    const int32_t offsets[] = {0, 17, 146, 446};
    MuseForwardInputs in{};
    in.token_ids = in.positions = in.seq_ids = in.swa_slot_ids = offsets;
    in.seq_lens = in.block_table = in.cu_seqlens_q = offsets;
    in.max_pages = 2;
    in.num_seqs = 3;
    in.total_tokens = 446;
    check(validate_muse_forward_inputs(in), "missing grid hint keeps the packed bound");
    in.max_prefill_q_len = 300;
    check(validate_muse_forward_inputs(in), "ragged prefill accepts longest chunk");
    in.max_prefill_q_len = 148;
    check(!validate_muse_forward_inputs(in), "grid too small for packed prefill rejected");
    in.num_decode_seqs = 2;
    in.num_prefill_seqs = 3;
    in.num_seqs = 5;
    in.total_tokens = 448;
    in.prefill_cu_seqlens_q = offsets;
    check(!validate_muse_forward_inputs(in), "mixed grid capacity excludes decode lanes");
    in.max_prefill_q_len = 300;
    check(validate_muse_forward_inputs(in), "mixed grid accepts ragged prefill");
    in.max_prefill_q_len = 447;
    check(!validate_muse_forward_inputs(in), "mixed grid upper bound excludes decode tokens");
}

void test_dflash_verify_greedy_and_stochastic() {
    using namespace q4::engine;

    // Greedy partial accept (accept 3 of 15, reject at idx 3 -> emit target[3]).
    std::vector<int32_t> drafts(15);
    std::vector<int32_t> targets(16);
    for (int i = 0; i < 15; ++i) {
        drafts[static_cast<size_t>(i)] = 100 + i;
        targets[static_cast<size_t>(i)] = 100 + i;
    }
    targets[3] = 999;
    targets[15] = 777;
    const auto gr = muse_dflash_verify_greedy_cpu(drafts, targets);
    check(gr.drafted == 15, "greedy drafted == 15");
    check(gr.accepted == 3, "greedy accepted == 3");
    check(gr.rejected == 12, "greedy rejected == 12");
    check(gr.needs_rollback == 1, "greedy partial accept needs rollback");
    check(gr.emitted_token == 999, "greedy emits target[3]");
    check(gr.committed_tokens[0] == 100 && gr.committed_tokens[3] == 999,
          "greedy committed tokens exact");

    // Greedy full accept (all 15 match -> emit bonus targets[15]).
    targets[3] = 103;
    const auto full = muse_dflash_verify_greedy_cpu(drafts, targets);
    check(full.accepted == 15 && full.needs_rollback == 0 && full.emitted_token == 777,
          "greedy full accept emits bonus token");

    // Stochastic Block Verification: identical deterministic peak distribution -> 100% accept.
    constexpr int K = 4;
    constexpr int kMax = 4;
    std::vector<float> topk_vals((K + 1) * kMax, -100.0f);
    std::vector<int32_t> topk_ids((K + 1) * kMax, 0);
    std::vector<int32_t> sdrafts = {10, 20, 30, 40};
    for (int r = 0; r <= K; ++r) {
        topk_vals[static_cast<size_t>(r * kMax)] = 20.0f;
        topk_ids[static_cast<size_t>(r * kMax)] = (r < K) ? sdrafts[static_cast<size_t>(r)] : 50;
    }
    std::vector<double> u_acc(K, 0.25);
    std::vector<double> u_smp(K + 1, 0.25);
    const auto sr = muse_dflash_verify_stochastic_cpu(
        topk_vals, topk_ids, sdrafts, {}, {}, /*temp=*/1.0f, /*top_k=*/4, /*top_p=*/1.0f,
        u_acc, u_smp, kMax);
    check(sr.accepted == K && sr.emitted_token == 50 && sr.needs_rollback == 0,
          "stochastic Block Verification accepts sharp target match + bonus");
}

} // namespace

int main() {
    test_geometry_and_layer_mapping();
    test_memory_planning_bf16_and_nvfp4();
    test_stage_profile_formatting();
    test_dry_run_and_validation();
    test_dflash_verify_greedy_and_stochastic();

    if (g_failures > 0) {
        std::cerr << "engine_muse_test: " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "engine_muse_test: ALL PASSED\n";
    return 0;
}
