#include "engine/models/qwen4/mtp.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace q4::engine;

void require(bool ok, const std::string& msg) {
    if (!ok) throw q4::test::TestFailure("TEST FAILED: " + msg);
}

void require_near(double got, double expected, double tol, const std::string& msg) {
    if (std::fabs(got - expected) > tol) {
        throw q4::test::TestFailure("TEST FAILED: " + msg +
                                    " (got=" + std::to_string(got) +
                                    ", expected=" + std::to_string(expected) + ")");
    }
}

void test_specs_layout_and_budget() {
    const auto dense_specs = expected_mtp_specs(/*include_experts=*/false);
    require(dense_specs.size() == 29, "expected exactly 29 dense MTP BF16 tensors");
    std::set<std::string> seen;
    for (const auto& s : dense_specs) {
        require(s.dtype == "BF16", "dense MTP tensor must be BF16: " + s.name);
        require(seen.insert(s.name).second, "duplicate dense MTP spec: " + s.name);
    }

    const auto all_specs = expected_mtp_specs(/*include_experts=*/true);
    require(all_specs.size() == 1565, "expected 1565 total MTP tensors (29 + 1536)");
    seen.clear();
    size_t n_bf16 = 0, n_fp8 = 0, n_f32 = 0;
    for (const auto& s : all_specs) {
        require(seen.insert(s.name).second, "duplicate MTP spec: " + s.name);
        require(s.dtype != "F8_E8M0" && s.dtype != "E8M0" && s.dtype != "UE8M0",
                "forbidden E8M0 dtype in spec: " + s.name);
        if (s.dtype == "BF16") ++n_bf16;
        else if (s.dtype == "F8_E4M3") ++n_fp8;
        else if (s.dtype == "F32") ++n_f32;
        else require(false, "unexpected dtype in MTP spec: " + s.dtype);
    }
    require(n_bf16 == 29 && n_fp8 == 768 && n_f32 == 768, "MTP dtype counts mismatch");

    // Verify 256B-aligned pool layout and non-overlapping ranges.
    const auto layout = plan_mtp_weight_pools(/*include_experts=*/true, kArenaAlignment);
    auto chk256 = [](size_t off, const std::string& label) {
        require((off % 256u) == 0, label + " not 256B aligned");
    };
    chk256(layout.fc_embedding, "fc_embedding");
    chk256(layout.fc_hidden, "fc_hidden");
    chk256(layout.pre_fc_norm_embedding, "pre_fc_norm_embedding");
    chk256(layout.pre_fc_norm_hidden, "pre_fc_norm_hidden");
    chk256(layout.final_mixer.norm, "final_mixer.norm");
    chk256(layout.final_mixer.down, "final_mixer.down");
    chk256(layout.final_mixer.up, "final_mixer.up");
    chk256(layout.attn_hc.packed_down_inject, "attn_hc.packed_down_inject");
    chk256(layout.mlp_hc.packed_down_inject, "mlp_hc.packed_down_inject");
    chk256(layout.qsa.qkv_idx_proj, "qsa.qkv_idx_proj");
    chk256(layout.qsa.o_proj, "qsa.o_proj");
    chk256(layout.mlp.router, "mlp.router");
    chk256(layout.mlp.w13, "mlp.w13");
    chk256(layout.mlp.w2, "mlp.w2");
    chk256(layout.mlp.w13_scale_inv, "mlp.w13_scale_inv");
    chk256(layout.mlp.w2_scale_inv, "mlp.w2_scale_inv");
    chk256(layout.dense_bf16_bytes, "dense_bf16_bytes");
    chk256(layout.fp8_expert_bytes, "fp8_expert_bytes");
    chk256(layout.fp32_scale_bytes, "fp32_scale_bytes");

    // Verify exact budget math.
    const auto budget = calculate_mtp_budget();
    require(budget.dense_bf16_unaligned_bytes == 53318400u * 2u,
            "unexpected MTP dense BF16 unaligned byte count");
    require(budget.hc_padding_bytes == 2u * kHcPadRows * kHcDim * 2u,
            "unexpected MTP HC padding bytes");
    require(budget.fp8_expert_weights_bytes == 256u * (2u + 1u) * (1024u * 1024u),
            "MTP FP8 experts must be exactly 768 MiB");
    require(budget.fp32_expert_scales_bytes == 256u * (128u + 64u) * 4u,
            "MTP FP32 scale_inv must be exactly 196608 bytes");
    require(budget.dense_bf16_aligned_bytes == layout.dense_bf16_bytes,
            "budget vs layout dense mismatch");
    require(budget.fp8_expert_weights_aligned_bytes == layout.fp8_expert_bytes,
            "budget vs layout fp8 mismatch");
    require(budget.fp32_expert_scales_aligned_bytes == layout.fp32_scale_bytes,
            "budget vs layout scale mismatch");
    require(budget.total_vram_weights_bytes() < (size_t{1} << 30),
            "MTP weights must fit comfortably under 1 GiB VRAM");

    // Verify load_experts=false budget omits expert pools.
    LoadOptions no_exp{};
    no_exp.load_experts = false;
    const auto b_dense = calculate_mtp_budget(no_exp);
    require(b_dense.fp8_expert_weights_bytes == 0 && b_dense.fp32_expert_scales_bytes == 0,
            "no-expert budget must have zero expert bytes");

    std::cout << "[PASS] specs_layout_and_budget "
              << "(dense=" << budget.dense_bf16_aligned_bytes
              << " fp8_experts=" << budget.fp8_expert_weights_bytes
              << " fp32_scales=" << budget.fp32_expert_scales_bytes
              << " total=" << budget.total_vram_weights_bytes() << ")\n";
}

void test_checkpoint_validation(const std::filesystem::path& model_dir,
                                const std::filesystem::path& index_path) {
    if (model_dir.empty() || !std::filesystem::exists(model_dir / "model.safetensors.index.json")) {
        throw q4::test::TestSkip("Set Q4_MODEL_DIR to a Qwen4 checkpoint for layout validation");
    }

    q4::Model model(model_dir, index_path);
    const auto report = validate_mtp_checkpoint_layout(model, /*check_experts=*/true);
    const auto budget = calculate_mtp_budget();
    require(report.checked_tensors == 1565, "expected 1565 verified MTP tensors");
    require(report.bf16_bytes == budget.dense_bf16_unaligned_bytes,
            "real checkpoint BF16 bytes mismatch vs budget");
    require(report.fp8_expert_bytes == budget.fp8_expert_weights_bytes,
            "real checkpoint FP8 expert bytes mismatch vs budget");
    require(report.fp32_scale_bytes == budget.fp32_expert_scales_bytes,
            "real checkpoint FP32 scale_inv bytes mismatch vs budget");
    require(report.other_bytes == 0, "unexpected non-BF16/FP8/F32 MTP tensors");

    // Spot-check raw read-only MTP expert weights & FP32 scale_inv finiteness/positivity.
    for (size_t e : {size_t{0}, size_t{17}, size_t{127}, size_t{255}}) {
        const std::string pfx = "mtp.layers.0.mlp.experts." + std::to_string(e) + ".";
        for (const char* op : {"gate_proj", "up_proj", "down_proj"}) {
            const std::string sname = pfx + op + ".weight_scale_inv";
            const auto& view = model.at(sname);
            require(view.dtype == "F32", "MTP expert scale must be F32");
            std::vector<std::byte> buf(view.bytes);
            model.read(sname, 0, buf);
            const auto* f = reinterpret_cast<const float*>(buf.data());
            for (size_t i = 0; i < view.bytes / sizeof(float); ++i) {
                require(std::isfinite(f[i]) && f[i] > 0.0f,
                        "non-finite or non-positive MTP scale_inv in " + sname);
            }
        }
    }

    std::cout << "[PASS] checkpoint_validation "
              << "(tensors=" << report.checked_tensors
              << " bf16=" << report.bf16_bytes
              << " fp8_experts=" << report.fp8_expert_bytes
              << " fp32_scales=" << report.fp32_scale_bytes << ")\n";
}

void test_fuse_hidden_embed_cpu() {
    constexpr size_t T = 3;
    constexpr size_t H = 8;
    constexpr size_t HC = 4;
    constexpr size_t D = H * HC;
    constexpr float eps = 1.0e-6f;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    auto gen = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = mtp_f32_to_bf16_bits(dist(rng));
        return v;
    };

    const auto embeds = gen(T * H);
    const auto hidden = gen(T * D);
    const auto norm_e_w = gen(H);
    const auto norm_h_w = gen(D);
    const auto fc_e_w = gen(H * H);
    const auto fc_h_w = gen(H * H);

    // 1. Verify pre_fc_norm_hidden reduces across FULL width D = HC * H (NOT per-stream H).
    std::vector<uint16_t> ne(T * H), nh(T * D);
    mtp_pre_fc_norms_split_cpu(embeds, hidden, norm_e_w, norm_h_w, ne, nh, T, H, HC, eps);
    for (size_t t = 0; t < T; ++t) {
        float esq = 0.0f;
        for (size_t i = 0; i < H; ++i) {
            const float x = mtp_bf16_bits_to_f32(embeds[t * H + i]);
            esq += x * x;
        }
        const float errms = 1.0f / std::sqrt(esq / static_cast<float>(H) + eps);
        for (size_t i = 0; i < H; ++i) {
            const float x = mtp_bf16_bits_to_f32(embeds[t * H + i]);
            const float w = mtp_bf16_bits_to_f32(norm_e_w[i]) + 1.0f;
            require(ne[t * H + i] == mtp_f32_to_bf16_bits((x * errms) * w),
                    "pre_fc_norm_embedding mismatch");
        }

        float hsq = 0.0f;
        for (size_t i = 0; i < D; ++i) {
            const float x = mtp_bf16_bits_to_f32(hidden[t * D + i]);
            hsq += x * x;
        }
        const float hrrms = 1.0f / std::sqrt(hsq / static_cast<float>(D) + eps);
        for (size_t i = 0; i < D; ++i) {
            const float x = mtp_bf16_bits_to_f32(hidden[t * D + i]);
            const float w = mtp_bf16_bits_to_f32(norm_h_w[i]) + 1.0f;
            require(nh[t * D + i] == mtp_f32_to_bf16_bits((x * hrrms) * w),
                    "pre_fc_norm_hidden full-width mismatch");
        }
    }

    // 2. Verify full fuse_hidden_embed_cpu shares fc_hidden across all HC branches.
    std::vector<uint16_t> out_emb(T * H), out_hid(T * D);
    mtp_fuse_hidden_embed_cpu(embeds, hidden, norm_e_w, norm_h_w, fc_e_w, fc_h_w,
                              out_emb, out_hid, T, H, HC, eps);

    // Check identical input branch yields identical fc_hidden output across streams.
    std::vector<uint16_t> same_hid(D);
    std::vector<uint16_t> zero_w(D, mtp_f32_to_bf16_bits(0.0f));
    std::vector<uint16_t> one_e(H, mtp_f32_to_bf16_bits(1.0f));
    for (size_t s = 0; s < HC; ++s) {
        for (size_t i = 0; i < H; ++i) {
            same_hid[s * H + i] = embeds[i];
        }
    }
    std::vector<uint16_t> same_out_e(H), same_out_h(D);
    mtp_fuse_hidden_embed_cpu(one_e, same_hid, std::span<const uint16_t>(zero_w.data(), H),
                              zero_w, fc_e_w, fc_h_w, same_out_e, same_out_h, 1, H, HC, eps);
    for (size_t s = 1; s < HC; ++s) {
        for (size_t i = 0; i < H; ++i) {
            require(same_out_h[s * H + i] == same_out_h[i],
                    "fc_hidden must be shared identically across HC branches");
        }
    }

    // 3. Verify FP32 accumulation precision (small signal after large cancellation).
    std::vector<uint16_t> x_cancel(H, mtp_f32_to_bf16_bits(0.0f));
    std::vector<uint16_t> w_cancel(H * H, mtp_f32_to_bf16_bits(0.0f));
    x_cancel[0] = mtp_f32_to_bf16_bits(1.0f);
    x_cancel[1] = mtp_f32_to_bf16_bits(1.0f);
    x_cancel[2] = mtp_f32_to_bf16_bits(1.0f);
    // Row 0 weights: large +1024, -1024 (cancel to 0), plus 0.125 (preserved by FP32 accum).
    w_cancel[0] = mtp_f32_to_bf16_bits(1024.0f);
    w_cancel[1] = mtp_f32_to_bf16_bits(-1024.0f);
    w_cancel[2] = mtp_f32_to_bf16_bits(0.125f);
    std::vector<uint16_t> dummy_h(D, mtp_f32_to_bf16_bits(1.0f));
    std::vector<uint16_t> out_ce(H), out_ch(D);
    mtp_fuse_hidden_embed_cpu(x_cancel, dummy_h,
                              std::span<const uint16_t>(zero_w.data(), H), zero_w,
                              w_cancel, w_cancel, out_ce, out_ch, 1, H, HC, 0.0f);
    const float expected_ce = 0.125f * std::sqrt(static_cast<float>(H) / 3.0f);
    require_near(mtp_bf16_bits_to_f32(out_ce[0]), expected_ce, 1e-2,
                 "FP32 accumulation across cancellation failed");

    std::cout << "[PASS] fuse_hidden_embed_cpu\n";
}

void test_verify_greedy_and_rollback() {
    const std::vector<int32_t> draft = {10, 20, 30};
    const std::vector<StateSlotId> slots = {101, 102, 103};
    const size_t base_pos = 40;
    const int32_t bonus = 99;

    // 0-accept.
    {
        const std::vector<int32_t> target = {11, 20, 30};
        const auto r = mtp_verify_drafts_cpu(draft, target, bonus, base_pos, slots);
        require(r.drafted == 3 && r.accepted == 0 && r.rejected == 3, "0-accept counts");
        require(r.needs_rollback && r.phase == MtpPhase::RolledBack, "0-accept rollback flag");
        require(r.rollback_to_pos == 40 && r.new_committed_pos == 41, "0-accept positions");
        require((r.committed_tokens == std::vector<int32_t>{11}), "0-accept committed tokens");
        require(r.accepted_state_slots.empty(), "0-accept accepted slots");
        require((r.discarded_state_slots == std::vector<StateSlotId>{101, 102, 103}), "0-accept discarded");
    }
    // 1-accept.
    {
        const std::vector<int32_t> target = {10, 22, 30};
        const auto r = mtp_verify_drafts_cpu(draft, target, bonus, base_pos, slots);
        require(r.drafted == 3 && r.accepted == 1 && r.rejected == 2, "1-accept counts");
        require(r.needs_rollback && r.phase == MtpPhase::RolledBack, "1-accept rollback flag");
        require(r.rollback_to_pos == 41 && r.new_committed_pos == 42, "1-accept positions");
        require((r.committed_tokens == std::vector<int32_t>{10, 22}), "1-accept committed tokens");
        require((r.accepted_state_slots == std::vector<StateSlotId>{101}), "1-accept accepted slots");
        require((r.discarded_state_slots == std::vector<StateSlotId>{102, 103}), "1-accept discarded");
    }
    // 2-accept.
    {
        const std::vector<int32_t> target = {10, 20, 33};
        const auto r = mtp_verify_drafts_cpu(draft, target, bonus, base_pos, slots);
        require(r.drafted == 3 && r.accepted == 2 && r.rejected == 1, "2-accept counts");
        require(r.needs_rollback && r.phase == MtpPhase::RolledBack, "2-accept rollback flag");
        require(r.rollback_to_pos == 42 && r.new_committed_pos == 43, "2-accept positions");
        require((r.committed_tokens == std::vector<int32_t>{10, 20, 33}), "2-accept committed tokens");
        require((r.accepted_state_slots == std::vector<StateSlotId>{101, 102}), "2-accept accepted slots");
        require((r.discarded_state_slots == std::vector<StateSlotId>{103}), "2-accept discarded");
    }
    // 3-accept (all match -> bonus token, zero rollback).
    {
        const std::vector<int32_t> target = {10, 20, 30};
        const auto r = mtp_verify_drafts_cpu(draft, target, bonus, base_pos, slots);
        require(r.drafted == 3 && r.accepted == 3 && r.rejected == 0, "3-accept counts");
        require(!r.needs_rollback && r.phase == MtpPhase::Committed, "3-accept no rollback");
        require(r.rollback_to_pos == 43 && r.new_committed_pos == 44, "3-accept positions");
        require((r.committed_tokens == std::vector<int32_t>{10, 20, 30, 99}), "3-accept committed tokens");
        require((r.accepted_state_slots == std::vector<StateSlotId>{101, 102, 103}), "3-accept accepted slots");
        require(r.discarded_state_slots.empty(), "3-accept discarded empty");
    }

    // Cross-check exact agreement with MtpController state machine.
    for (const auto& target : std::vector<std::vector<int32_t>>{
             {11, 20, 30}, {10, 22, 30}, {10, 20, 33}, {10, 20, 30}}) {
        MtpController ctrl(3);
        ctrl.reset(base_pos);
        require(ctrl.begin_draft(), "begin_draft");
        for (size_t i = 0; i < draft.size(); ++i) {
            require(ctrl.push_draft_token(draft[i], slots[i]), "push_draft_token");
        }
        require(ctrl.begin_verify(), "begin_verify");
        const auto cr = ctrl.resolve_verify(target, bonus);
        const auto mr = mtp_verify_drafts_cpu(draft, target, bonus, base_pos, slots);
        require(cr.has_value(), "controller verify result");
        require(cr->accepted == mr.accepted &&
                cr->rejected == mr.rejected &&
                cr->needs_rollback == mr.needs_rollback &&
                cr->rollback_to_pos == mr.rollback_to_pos &&
                cr->new_committed_pos == mr.new_committed_pos &&
                cr->committed_tokens == mr.committed_tokens &&
                cr->accepted_state_slots == mr.accepted_state_slots &&
                cr->discarded_state_slots == mr.discarded_state_slots &&
                cr->phase == mr.phase,
                "mtp_verify_drafts_cpu must match MtpController exactly");
    }

    std::cout << "[PASS] verify_greedy_and_rollback\n";
}

void test_verify_stochastic_exact_marginal() {
    // 1. Direct residual distribution clamp/renormalization check.
    const std::vector<double> p = {0.10, 0.50, 0.25, 0.15};
    const std::vector<double> q = {0.40, 0.20, 0.25, 0.15};
    std::vector<double> res(4, 0.0);
    const double z = mtp_residual_probs_cpu(p, q, res);
    require_near(z, 0.30, 1e-12, "residual mass Z");
    require_near(res[0], 0.0, 1e-12, "clamped residual[0]");
    require_near(res[1], 1.0, 1e-12, "renormalized residual[1]");
    require_near(res[2], 0.0, 1e-12, "residual[2]");
    require_near(res[3], 0.0, 1e-12, "residual[3]");

    // 2. Exact analytical marginal preservation proof for K=1:
    //    P(emit == v) = q(v) * min(1, p(v)/q(v)) + (1 - sum_u min(p(u), q(u))) * r(v)
    //                 == p(v) for EVERY token v.
    const std::vector<double> p2 = {0.05, 0.35, 0.45, 0.15};
    const std::vector<double> q2 = {0.30, 0.40, 0.20, 0.10};
    std::vector<double> r2(4, 0.0);
    const double z2 = mtp_residual_probs_cpu(p2, q2, r2);
    double accept_mass = 0.0;
    for (size_t d = 0; d < 4; ++d) {
        accept_mass += std::min(p2[d], q2[d]);
    }
    require_near(accept_mass + z2, 1.0, 1e-12, "accept_mass + Z must equal 1");
    for (size_t v = 0; v < 4; ++v) {
        const double p_emit = std::min(p2[v], q2[v]) + (1.0 - accept_mass) * r2[v];
        require_near(p_emit, p2[v], 1e-12, "exact marginal preservation");
    }

    // 3. Deterministic 0/1/2/3-accept stochastic verification tests + rollback invariants.
    constexpr size_t V = 4;
    const std::vector<int32_t> draft = {0, 1, 2};
    const std::vector<StateSlotId> slots = {10, 11, 12};
    std::vector<double> target_probs(3 * V), draft_probs(3 * V);
    const std::vector<double> bonus_probs = {0.0, 0.0, 0.0, 1.0};
    for (size_t i = 0; i < 3; ++i) {
        for (size_t v = 0; v < V; ++v) {
            target_probs[i * V + v] = p[v];
            draft_probs[i * V + v] = q[v];
        }
    }
    // Step 0: p[0]/q[0] = 0.10/0.40 = 0.25 -> accept iff u <= 0.25
    // Step 1: p[1]/q[1] = 0.50/0.20 = 2.50 -> always accept
    // Step 2: p[2]/q[2] = 0.25/0.25 = 1.00 -> always accept
    {
        // Reject step 0 (u=0.5 > 0.25), residual puts 100% mass on token 1.
        const auto r = mtp_verify_drafts_cpu(
            draft, target_probs, draft_probs, bonus_probs, V,
            std::vector<double>{0.5, 0.1, 0.1}, 0.2, 0.2, 100, slots);
        require(r.accepted == 0 && r.rejected == 3 && r.needs_rollback, "stochastic 0-accept");
        require(r.rollback_to_pos == 100 && r.new_committed_pos == 101, "stochastic 0-accept pos");
        require((r.committed_tokens == std::vector<int32_t>{1}), "stochastic residual token");
        require(r.discarded_state_slots.size() == 3, "stochastic 0-accept discards");
    }
    {
        // Accept all 3 drafts (u=0.1 <= 0.25), bonus token must be 3.
        const auto r = mtp_verify_drafts_cpu(
            draft, target_probs, draft_probs, bonus_probs, V,
            std::vector<double>{0.1, 0.5, 0.9}, 0.2, 0.5, 100, slots);
        require(r.accepted == 3 && r.rejected == 0 && !r.needs_rollback, "stochastic 3-accept");
        require(r.rollback_to_pos == 103 && r.new_committed_pos == 104, "stochastic 3-accept pos");
        require((r.committed_tokens == std::vector<int32_t>{0, 1, 2, 3}), "stochastic bonus token");
        require(r.accepted_state_slots.size() == 3 && r.discarded_state_slots.empty(),
                "stochastic 3-accept slots");
    }
    {
        // Force 1-accept via step 1 p[1] < q[1] (target={0,0.1,0.7,0.2}, draft={0,0.5,0.2,0.3}).
        std::vector<double> t1 = target_probs;
        std::vector<double> d1 = draft_probs;
        t1[1 * V + 0] = 0.0; t1[1 * V + 1] = 0.1; t1[1 * V + 2] = 0.7; t1[1 * V + 3] = 0.2;
        d1[1 * V + 0] = 0.0; d1[1 * V + 1] = 0.5; d1[1 * V + 2] = 0.2; d1[1 * V + 3] = 0.3;
        const auto r = mtp_verify_drafts_cpu(
            draft, t1, d1, bonus_probs, V,
            std::vector<double>{0.1, 0.5, 0.1}, 0.5, 0.5, 50, slots);
        require(r.accepted == 1 && r.rejected == 2 && r.needs_rollback, "stochastic 1-accept");
        require(r.rollback_to_pos == 51 && r.new_committed_pos == 52, "stochastic 1-accept pos");
        require((r.committed_tokens == std::vector<int32_t>{0, 2}), "stochastic 1-accept residual");
        require((r.accepted_state_slots == std::vector<StateSlotId>{10}), "stochastic 1-accept kept");
        require((r.discarded_state_slots == std::vector<StateSlotId>{11, 12}), "stochastic 1-accept dropped");
    }
    {
        // Force 2-accept via step 2 p[2] < q[2] (target={0,0,0.2,0.8}, draft={0,0,0.8,0.2}).
        std::vector<double> t3 = target_probs;
        std::vector<double> d3 = draft_probs;
        t3[2 * V + 0] = 0.0; t3[2 * V + 1] = 0.0; t3[2 * V + 2] = 0.2; t3[2 * V + 3] = 0.8;
        d3[2 * V + 0] = 0.0; d3[2 * V + 1] = 0.0; d3[2 * V + 2] = 0.8; d3[2 * V + 3] = 0.2;
        const auto r = mtp_verify_drafts_cpu(
            draft, t3, d3, bonus_probs, V,
            std::vector<double>{0.1, 0.1, 0.5}, 0.5, 0.5, 50, slots);
        require(r.accepted == 2 && r.rejected == 1 && r.needs_rollback, "stochastic 2-accept");
        require(r.rollback_to_pos == 52 && r.new_committed_pos == 53, "stochastic 2-accept pos");
        require((r.committed_tokens == std::vector<int32_t>{0, 1, 3}), "stochastic 2-accept residual");
        require((r.accepted_state_slots == std::vector<StateSlotId>{10, 11}), "stochastic 2-accept kept");
        require((r.discarded_state_slots == std::vector<StateSlotId>{12}), "stochastic 2-accept dropped");
    }
    {
        // Empirical Monte Carlo check verifying exact marginal distribution matches p2.
        std::mt19937_64 rng(12345);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        constexpr int N = 40000;
        std::array<int, 4> counts{};
        for (int i = 0; i < N; ++i) {
            const int32_t d0 = mtp_draw_from_probs_cpu(q2, std::min(uni(rng), std::nextafter(1.0, 0.0)));
            const double ua = std::min(uni(rng), std::nextafter(1.0, 0.0));
            const double ur = std::min(uni(rng), std::nextafter(1.0, 0.0));
            const auto r = mtp_verify_drafts_cpu(
                std::span<const int32_t>(&d0, 1), p2, q2, bonus_probs, 4,
                std::span<const double>(&ua, 1), ur, 0.0, 0);
            ++counts[r.committed_tokens[0]];
        }
        for (size_t v = 0; v < 4; ++v) {
            const double emp = static_cast<double>(counts[v]) / static_cast<double>(N);
            require_near(emp, p2[v], 0.015, "empirical stochastic marginal mismatch");
        }
    }

    // 4. Degenerate zero-residual edge case (p == q, reject cannot happen unless q==0, check fallback).
    {
        const std::vector<double> p_deg = {0.0, 1.0, 0.0, 0.0};
        const std::vector<double> q_deg = {1.0, 0.0, 0.0, 0.0};
        const std::vector<int32_t> d_deg = {0};
        const auto r = mtp_verify_drafts_cpu(
            d_deg, p_deg, q_deg, bonus_probs, 4,
            std::vector<double>{0.0}, 0.5, 0.0, 7);
        require(r.accepted == 0 && (r.committed_tokens == std::vector<int32_t>{1}),
                "q>0, p==0 must reject and sample from p");
    }

    std::cout << "[PASS] verify_stochastic_exact_marginal\n";
}

void test_batched_verify_and_snapshot_slots() {
    // 1. Slot cap and count formulas (four slots for B=1).
    require(mtp_max_verify_batch(0) == 0, "mtp_max_verify_batch(0)");
    require(mtp_max_verify_batch(1) == 1, "mtp_max_verify_batch(1)");
    require(mtp_max_verify_batch(4) == 4, "mtp_max_verify_batch(4)");
    require(mtp_max_verify_batch(16) == 16, "mtp_max_verify_batch(16)");
    require(mtp_max_verify_batch(32) == 16, "mtp_max_verify_batch(32) clamped to 16");

    require(mtp_verify_snapshot_slot_count(16, 0) == 0, "mtp_depth=0 uses 0 snapshots");
    require(mtp_verify_snapshot_slot_count(1, 3) == 4, "B=1 K=3 uses 4 snapshots (3 + 1 dummy)");
    require(mtp_verify_snapshot_slot_count(4, 3) == 13, "B=4 K=3 uses 13 snapshots (4*3 + 1)");
    require(mtp_verify_snapshot_slot_count(16, 3) == 49, "B=16 K=3 uses 49 snapshots (16*3 + 1)");
    require(mtp_verify_snapshot_slot_count(32, 3) == 49, "B=32 K=3 clamped to 49 snapshots (zero extra VRAM)");
    require(mtp_verify_snapshot_slot_count(1, 4) == 5, "B=1 K=4 uses 5 snapshots");
    require(mtp_verify_snapshot_slot_count(1, 5) == 6, "B=1 K=5 uses 6 snapshots");
    require(mtp_verify_snapshot_slot_count(32, 4) == 65, "B=32 K=4 uses 65 snapshots (16*4 + 1)");
    require(mtp_verify_snapshot_slot_count(32, 5) == 81, "B=32 K=5 uses 81 snapshots (16*5 + 1)");
    require(mtp_verify_snapshot_slot_count(32, 9) == 81, "mtp_depth > kMtpMaxDraftSteps clamped to 5");

    // 2. Disjointness and strict bounds of all snapshot slots across B=16 for K in {3, 4, 5}.
    constexpr size_t kRes = 32;
    for (size_t depth : {size_t{3}, size_t{4}, size_t{5}}) {
        const size_t total_slots = mtp_verify_snapshot_slot_count(32, depth);
        const size_t dummy = mtp_verify_dummy_slot(kRes, 32, depth);
        std::set<size_t> seen;
        for (size_t b = 0; b < kMtpMaxBatchSize; ++b) {
            for (size_t t = 0; t < depth; ++t) {
                const size_t s = mtp_verify_snapshot_slot(kRes, b, t, depth);
                require(s >= kRes && s < kRes + total_slots, "snapshot slot within pool bounds");
                require(s != dummy, "snapshot slot must not collide with dummy capture slot");
                require(seen.insert(s).second, "snapshot slots must be unique across (lane, step)");
            }
        }
        require(dummy >= kRes && dummy < kRes + total_slots, "dummy slot within pool bounds");
        require(seen.size() == kMtpMaxBatchSize * depth, "expected exact unique snapshot slots");
    }

    // 3. Mixed 0/1/2/3 accepts across B=4 lanes in both seq-major and step-major layouts.
    constexpr size_t B = 4;
    constexpr size_t K = 3;
    const std::vector<int32_t> drafts = {
        10, 11, 12, // lane 0: accept 0 (mismatch at 0)
        20, 21, 22, // lane 1: accept 1 (mismatch at 1)
        30, 31, 32, // lane 2: accept 2 (mismatch at 2)
        40, 41, 42, // lane 3: accept 3 (all match -> bonus)
    };
    const std::vector<int32_t> targets_seq = {
        99, 11, 12, // lane 0 -> emit 99
        20, 88, 22, // lane 1 -> emit 88
        30, 31, 77, // lane 2 -> emit 77
        40, 41, 42, // lane 3 -> emit bonus 400
    };
    std::vector<int32_t> targets_step(K * B);
    for (size_t b = 0; b < B; ++b) {
        for (size_t t = 0; t < K; ++t) {
            targets_step[t * B + b] = targets_seq[b * K + t];
        }
    }
    const std::vector<int32_t> bonus = {100, 200, 300, 400};
    const std::vector<size_t> pos = {5, 10, 15, 20};

    const auto r_seq = mtp_verify_drafts_batch_cpu(
        B, K, drafts, targets_seq, bonus, pos, /*target_stride=*/0, kRes, true);
    const auto r_step = mtp_verify_drafts_batch_cpu(
        B, K, drafts, targets_step, bonus, pos, /*target_stride=*/B, kRes, true);

    const std::array<size_t, B> expected_acc = {0, 1, 2, 3};
    const std::array<std::vector<int32_t>, B> expected_toks = {{
        {99},
        {20, 88},
        {30, 31, 77},
        {40, 41, 42, 400},
    }};
    for (size_t b = 0; b < B; ++b) {
        require(r_seq[b].accepted == expected_acc[b], "seq-major accepted count");
        require(r_step[b].accepted == expected_acc[b], "step-major accepted count");
        require(r_seq[b].needs_rollback == (expected_acc[b] < K), "selective rollback flag");
        require(r_step[b].needs_rollback == (expected_acc[b] < K), "step-major selective rollback");
        require(r_seq[b].committed_tokens == expected_toks[b], "seq-major committed tokens");
        require(r_step[b].committed_tokens == expected_toks[b], "step-major committed tokens");
        require(r_step[b].rollback_to_pos == pos[b] + expected_acc[b], "rollback_to_pos");
        require(r_step[b].new_committed_pos == pos[b] + expected_acc[b] + 1u, "new_committed_pos");
        require(r_step[b].accepted_state_slots.size() == expected_acc[b], "accepted slot count");
        require(r_step[b].discarded_state_slots.size() == K - expected_acc[b], "discarded slot count");
        if (r_step[b].needs_rollback) {
            const auto expected_restore =
                static_cast<StateSlotId>(mtp_verify_snapshot_slot(kRes, b, expected_acc[b]));
            require(r_step[b].discarded_state_slots[0] == expected_restore,
                    "restore slot must equal snapshot_slot(b, accepted)");
        }
    }

    // 4. Full B=16 step-major batch.
    constexpr size_t B16 = kMtpMaxBatchSize;
    std::vector<int32_t> d16(B16 * K), t16(K * B16), bonus16(B16);
    for (size_t b = 0; b < B16; ++b) {
        const size_t target_acc = b % (K + 1u);
        bonus16[b] = static_cast<int32_t>(5000 + b);
        for (size_t t = 0; t < K; ++t) {
            const int32_t dv = static_cast<int32_t>(100 + b * 10 + t);
            d16[b * K + t] = dv;
            t16[t * B16 + b] = (t < target_acc) ? dv : (dv + 1000);
        }
    }
    const auto r16 = mtp_verify_drafts_batch_cpu(
        B16, K, d16, t16, bonus16, {}, B16, kRes, true);
    for (size_t b = 0; b < B16; ++b) {
        const size_t exp = b % (K + 1u);
        require(r16[b].accepted == exp && r16[b].needs_rollback == (exp < K),
                "B=16 step-major verify mismatch");
    }

    // 5. Validation guards.
    auto throws_invalid = [](auto fn, const std::string& label) {
        bool caught = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        require(caught, label);
    };
    throws_invalid([&]() {
        std::vector<int32_t> d17(17 * K, 0), t17(K * 17, 0), b17(17, 0);
        (void)mtp_verify_drafts_batch_cpu(17, K, d17, t17, b17, {}, 17);
    }, "batch_size > 16 must throw");
    throws_invalid([&]() {
        (void)mtp_verify_drafts_batch_cpu(B, K, drafts, targets_step, bonus, pos, B - 1u);
    }, "target_stride < B must throw");

    std::cout << "[PASS] batched_verify_and_snapshot_slots\n";
}

void test_mtp_graph_buckets_and_io_bytes() {
    // B=0 or >cap => 0; B=1 => 1 (single-request fast path unchanged); B=2..16 => {2,4,8,16}.
    require(select_mtp_graph_bucket(0, 32) == 0u, "B=0 => bucket 0");
    require(select_mtp_graph_bucket(1, 1) == 1u, "B=1, max=1 => bucket 1");
    require(select_mtp_graph_bucket(1, 32) == 1u, "B=1, max=32 => bucket 1");
    require(select_mtp_graph_bucket(2, 32) == 2u, "B=2 => bucket 2");
    require(select_mtp_graph_bucket(3, 32) == 4u, "B=3 => bucket 4");
    require(select_mtp_graph_bucket(4, 32) == 4u, "B=4 => bucket 4");
    require(select_mtp_graph_bucket(5, 32) == 8u, "B=5 => bucket 8");
    require(select_mtp_graph_bucket(8, 32) == 8u, "B=8 => bucket 8");
    require(select_mtp_graph_bucket(9, 32) == 16u, "B=9 => bucket 16");
    require(select_mtp_graph_bucket(16, 32) == 16u, "B=16 => bucket 16");
    require(select_mtp_graph_bucket(17, 32) == 0u, "B=17 => bucket 0 (cap 16)");
    // Respect smaller max_batch_size (never pick bucket > max_batch_size).
    require(select_mtp_graph_bucket(3, 4) == 4u, "B=3, max=4 => bucket 4");
    require(select_mtp_graph_bucket(3, 3) == 0u, "B=3, max=3 => bucket 0");
    require(select_mtp_graph_bucket(5, 6) == 0u, "B=5, max=6 => bucket 0");
    require(select_mtp_graph_bucket(8, 8) == 8u, "B=8, max=8 => bucket 8");

    // Bucket index mapping.
    require(mtp_graph_bucket_index(2) == 0, "bucket 2 idx 0");
    require(mtp_graph_bucket_index(4) == 1, "bucket 4 idx 1");
    require(mtp_graph_bucket_index(8) == 2, "bucket 8 idx 2");
    require(mtp_graph_bucket_index(16) == 3, "bucket 16 idx 3");
    require(mtp_graph_bucket_index(1) == -1, "bucket 1 idx -1");
    require(mtp_graph_bucket_index(3) == -1, "bucket 3 idx -1");
    require(mtp_graph_bucket_index(32) == -1, "bucket 32 idx -1");

    // Exact device I/O buffer accounting: tiny (< 256 KiB total across all 4 buckets).
    size_t verify_sum = 0;
    size_t draft_sum = 0;
    for (size_t b : kMtpGraphBuckets) {
        const size_t vb = mtp_verify_batch_graph_io_bytes(b);
        const size_t db = mtp_draft_tail_batch_graph_io_bytes(b);
        require(vb > 0 && db > 0, "bucket IO bytes must be > 0");
        verify_sum += vb;
        draft_sum += db;
    }
    require(mtp_verify_batch_graph_io_bytes(1) == 0u, "B=1 excluded from batched verify IO");
    require(mtp_draft_tail_batch_graph_io_bytes(17) == 0u, "B=17 excluded from batched draft IO");
    require(mtp_total_batch_graph_io_bytes(1) == 0u, "max_b=1 allocates zero batched MTP graph IO");
    require(mtp_total_batch_graph_io_bytes(32) == verify_sum + draft_sum,
            "max_b=32 total matches sum of {2,4,8,16}");
    require(mtp_total_batch_graph_io_bytes(32) < (size_t{256} << 10),
            "batched MTP graph IO buffers stay < 256 KiB total");

    // Verify snapshot pool isolates padded lanes cleanly across depths 3, 4, 5.
    const size_t kRes = 32;
    for (size_t depth : {size_t{3}, size_t{4}, size_t{5}}) {
        const size_t total_slots = mtp_verify_snapshot_slot_count(32, depth);
        const size_t dummy = mtp_verify_dummy_slot(kRes, 32, depth);
        for (size_t b : kMtpGraphBuckets) {
            for (size_t lane = 0; lane < b; ++lane) {
                for (size_t step = 0; step < depth; ++step) {
                    const size_t slot = mtp_verify_snapshot_slot(kRes, lane, step, depth);
                    require(slot >= kRes && slot < kRes + total_slots && slot != dummy,
                            "padded bucket snapshot slot stays isolated from dummy & resident slots");
                }
            }
        }
    }
    std::cout << "[PASS] mtp_graph_buckets_and_io_bytes (verify=" << verify_sum
              << " B, draft_tail=" << draft_sum << " B, total="
              << (verify_sum + draft_sum) << " B)\n";
}

void test_mtp5_verify_and_int4_cpu_ref() {
    // 1. MtpController & mtp_verify_drafts_cpu for K=4 and K=5.
    require(kMaxMtpDepth == 5 && kMtpMaxDraftSteps == 5, "kMaxMtpDepth must be 5");
    static_assert(sizeof(MtpVerifyDeviceOutput) == 44, "MtpVerifyDeviceOutput must be 44 bytes");

    for (size_t K : {size_t{4}, size_t{5}}) {
        std::vector<int32_t> draft(K);
        std::vector<StateSlotId> slots(K);
        for (size_t i = 0; i < K; ++i) {
            draft[i] = static_cast<int32_t>(100 + i * 10);
            slots[i] = static_cast<StateSlotId>(50 + i);
        }
        const int32_t bonus = 999;
        for (size_t want_acc = 0; want_acc <= K; ++want_acc) {
            std::vector<int32_t> target = draft;
            if (want_acc < K) target[want_acc] += 7;
            MtpController ctrl(K);
            ctrl.reset(20);
            require(ctrl.begin_draft(), "K=4/5 begin_draft");
            for (size_t i = 0; i < K; ++i) {
                require(ctrl.push_draft_token(draft[i], slots[i]), "K=4/5 push_draft_token");
            }
            require(ctrl.begin_verify(), "K=4/5 begin_verify");
            const auto cr = ctrl.resolve_verify(target, bonus);
            const auto mr = mtp_verify_drafts_cpu(draft, target, bonus, 20, slots);
            require(cr.has_value(), "K=4/5 controller verify");
            require(cr->accepted == want_acc && mr.accepted == want_acc, "K=4/5 accepted count");
            require(cr->committed_tokens.size() == want_acc + 1u &&
                    cr->committed_tokens == mr.committed_tokens, "K=4/5 committed tokens match");
            require(cr->needs_rollback == (want_acc < K), "K=4/5 rollback flag");
        }
    }

    // 2. Pure-CPU draft-only symmetric INT4 W4A16 lm_head quantize + argmax invariants.
    require(kMtpDraftLmHeadInt4Bytes == 248320u * 256u * 4u, "INT4 packed bytes == 254,279,680");
    require(kMtpDraftLmHeadScalesBytes == 248320u * 16u * 4u, "FP32 scale bytes == 15,892,480");
    require(kMtpDraftLmHeadTotalBytes == 270172160u, "Total INT4 draft lm_head bytes == 270,172,160");

    constexpr size_t N = 64;
    constexpr size_t K = 256; // 2 groups of 128
    std::mt19937 rng(0x14740001u);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<uint16_t> w_bf16(N * K);
    for (auto& v : w_bf16) v = mtp_f32_to_bf16_bits(dist(rng));
    // Row 0 all zeros to exercise amax == 0 edge case.
    std::fill(w_bf16.begin(), w_bf16.begin() + K, mtp_f32_to_bf16_bits(0.0f));

    std::vector<uint32_t> packed(N * (K / 8u));
    std::vector<float> scales(N * (K / kMtpDraftLmHeadGroupSize));
    mtp_quantize_lm_head_int4_cpu(w_bf16, packed, scales, N, K);

    // Verify zero row has scale 0 and all offset-by-8 nibbles equal 8.
    require(scales[0] == 0.0f && scales[1] == 0.0f, "zero row must have zero FP32 scales");
    for (size_t w = 0; w < K / 8u; ++w) {
        require(packed[w] == 0x88888888u, "zero row nibbles must all be 8 (q=0)");
    }
    // Verify all nibbles strictly in [1..15] (q in [-7..+7]) and scales finite >= 0.
    for (float sc : scales) {
        require(std::isfinite(sc) && sc >= 0.0f, "FP32 scales must be finite non-negative");
    }
    for (uint32_t word : packed) {
        for (int nib = 0; nib < 8; ++nib) {
            const uint32_t u = (word >> (nib * 4)) & 0xFu;
            require(u >= 1u && u <= 15u, "INT4 stored nibble must be in [1..15]");
        }
    }

    // Verify exact tie-breaking (rows 10 and 20 identical -> lower ID 10 wins) and argmax accuracy.
    std::copy_n(packed.data() + 10 * (K / 8u), K / 8u, packed.data() + 20 * (K / 8u));
    std::copy_n(scales.data() + 10 * (K / 128u), K / 128u, scales.data() + 20 * (K / 128u));
    std::vector<uint16_t> x_bf16(K);
    // Construct x aligned with row 10 so row 10 and row 20 tie for the unique maximum.
    for (size_t j = 0; j < K; ++j) {
        const uint32_t word = packed[10 * (K / 8u) + (j / 8u)];
        const int q = static_cast<int>((word >> ((j % 8u) * 4u)) & 0xFu) - 8;
        x_bf16[j] = mtp_f32_to_bf16_bits(static_cast<float>(q) * 2.0f);
    }
    std::vector<int32_t> out_id(1, -1);
    mtp_draft_lm_head_int4_argmax_cpu(x_bf16, packed, scales, out_id, 1, N, K);
    require(out_id[0] == 10, "INT4 argmax tie-break must pick lower token ID 10 over 20");

    std::cout << "[PASS] mtp5_verify_and_int4_cpu_ref\n";
}

void test_tree_2branch_cpu_and_int4_top2() {
    static_assert(sizeof(MtpTree2BranchVerifyDeviceOutput) == 48,
                  "MtpTree2BranchVerifyDeviceOutput must be 48 bytes");

    // 1. Pure-CPU INT4 Top-2 brute-force + 3-way tie-breaking + N=1 edge case.
    {
        constexpr size_t N = 64;
        constexpr size_t K = 256;
        std::mt19937 rng(0x70920001u);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<uint16_t> w_bf16(N * K);
        for (auto& v : w_bf16) v = mtp_f32_to_bf16_bits(dist(rng));
        std::vector<uint32_t> packed(N * (K / 8u));
        std::vector<float> scales(N * (K / kMtpDraftLmHeadGroupSize));
        mtp_quantize_lm_head_int4_cpu(w_bf16, packed, scales, N, K);

        // Create a 3-way tie on rows 9, 21, 37.
        std::copy_n(packed.data() + 9 * (K / 8u), K / 8u, packed.data() + 21 * (K / 8u));
        std::copy_n(scales.data() + 9 * (K / 128u), K / 128u, scales.data() + 21 * (K / 128u));
        std::copy_n(packed.data() + 9 * (K / 8u), K / 8u, packed.data() + 37 * (K / 8u));
        std::copy_n(scales.data() + 9 * (K / 128u), K / 128u, scales.data() + 37 * (K / 128u));

        std::vector<uint16_t> x_bf16(K);
        for (size_t j = 0; j < K; ++j) {
            const uint32_t word = packed[9 * (K / 8u) + (j / 8u)];
            const int q = static_cast<int>((word >> ((j % 8u) * 4u)) & 0xFu) - 8;
            x_bf16[j] = mtp_f32_to_bf16_bits(static_cast<float>(q) * 2.5f);
        }
        std::vector<int32_t> top2_ids(2, -1);
        std::vector<float> top2_logits(2, 0.0f);
        mtp_draft_lm_head_int4_top2_cpu(x_bf16, packed, scales, top2_ids, top2_logits, 1, N, K);
        require(top2_ids[0] == 9 && top2_ids[1] == 21,
                "INT4 Top-2 3-way tie must select (9, 21) in ascending ID order");
        require(top2_logits[0] == top2_logits[1] && top2_logits[0] > 0.0f,
                "INT4 Top-2 tied rows must have identical positive logits");

        // N=1 edge case: id0=0, id1=-1, logit1=-inf.
        std::vector<int32_t> n1_ids(2, 99);
        std::vector<float> n1_logits(2, 0.0f);
        mtp_draft_lm_head_int4_top2_cpu(x_bf16, packed, scales, n1_ids, n1_logits, 1, 1, K);
        require(n1_ids[0] == 0 && n1_ids[1] == -1 && std::isinf(n1_logits[1]) && n1_logits[1] < 0.0f,
                "INT4 Top-2 N=1 edge case");
    }

    // 2. Greedy 2-branch tree verification across K in {0, 1, 3, 5}.
    {
        // K=0 edge case.
        const std::vector<int32_t> empty_d;
        const std::vector<int32_t> t0_a = {77}, t0_b = {77};
        const auto r0 = mtp_verify_tree_2branch_greedy_cpu(empty_d, empty_d, t0_a, t0_b);
        require(r0.winning_branch == 0 && r0.accepted_len == 0 && r0.needs_rollback == 0 &&
                r0.bonus_or_corrected_token == 77 && r0.emitted_tokens[0] == 77,
                "tree greedy K=0");

        for (size_t K : {size_t{1}, size_t{3}, size_t{5}}) {
            std::vector<int32_t> da(K), db(K);
            for (size_t i = 0; i < K; ++i) {
                da[i] = static_cast<int32_t>(100 + i);
                db[i] = static_cast<int32_t>(200 + i);
            }

            // Both miss (acc=0, winning_branch=0, emit y0).
            {
                std::vector<int32_t> ta(K + 1, 999), tb(K + 1, 888);
                ta[0] = 555;
                tb[0] = 555;
                const auto r = mtp_verify_tree_2branch_greedy_cpu(da, db, ta, tb);
                require(r.winning_branch == 0 && r.accepted_len == 0 && r.rejected == static_cast<int32_t>(K) &&
                        r.needs_rollback == 1 && r.bonus_or_corrected_token == 555 &&
                        r.emitted_tokens[0] == 555,
                        "tree greedy both-miss");
            }

            // Branch A wins for every accepted_len in [1..K].
            for (size_t want_acc = 1; want_acc <= K; ++want_acc) {
                std::vector<int32_t> ta(K + 1), tb(K + 1, 777);
                for (size_t i = 0; i < want_acc; ++i) ta[i] = da[i];
                ta[want_acc] = static_cast<int32_t>(3000 + want_acc);
                for (size_t i = want_acc + 1; i <= K; ++i) ta[i] = 4444;
                tb[0] = ta[0];
                const auto r = mtp_verify_tree_2branch_greedy_cpu(da, db, ta, tb);
                require(r.winning_branch == 0 &&
                        r.accepted_len == static_cast<int32_t>(want_acc) &&
                        r.rejected == static_cast<int32_t>(K - want_acc) &&
                        r.needs_rollback == (want_acc < K ? 1 : 0) &&
                        r.bonus_or_corrected_token == ta[want_acc] &&
                        r.emitted_tokens[want_acc] == ta[want_acc],
                        "tree greedy Branch A win");
                for (size_t i = 0; i < want_acc; ++i) {
                    require(r.emitted_tokens[i] == da[i], "tree greedy Branch A emitted token");
                }
            }

            // Branch B wins for every accepted_len in [1..K] after a[0] miss!
            for (size_t want_acc = 1; want_acc <= K; ++want_acc) {
                std::vector<int32_t> ta(K + 1, 8888), tb(K + 1);
                ta[0] = db[0]; // root target matches b[0], misses a[0]
                tb[0] = db[0];
                for (size_t i = 1; i < want_acc; ++i) tb[i] = db[i];
                tb[want_acc] = static_cast<int32_t>(5000 + want_acc);
                for (size_t i = want_acc + 1; i <= K; ++i) tb[i] = 6666;
                const auto r = mtp_verify_tree_2branch_greedy_cpu(da, db, ta, tb);
                require(r.winning_branch == 1 &&
                        r.accepted_len == static_cast<int32_t>(want_acc) &&
                        r.rejected == static_cast<int32_t>(K - want_acc) &&
                        r.needs_rollback == (want_acc < K ? 1 : 0) &&
                        r.bonus_or_corrected_token == tb[want_acc] &&
                        r.emitted_tokens[want_acc] == tb[want_acc],
                        "tree greedy Branch B win");
                for (size_t i = 0; i < want_acc; ++i) {
                    require(r.emitted_tokens[i] == db[i], "tree greedy Branch B emitted token");
                }
            }
        }
    }

    // 3. Exact SpecInfer lossless 2-branch stochastic tree verification (one-hot AND general q_A, q_B).
    {
        constexpr int kV = 6;
        const std::array<double, kV> target_p = {0.30, 0.25, 0.18, 0.12, 0.09, 0.06};
        std::vector<float> logits0(kV);
        std::vector<int32_t> ids0(kV);
        for (int i = 0; i < kV; ++i) {
            logits0[i] = static_cast<float>(std::log(target_p[i]));
            ids0[i] = i;
        }
        // Recompute exact target probabilities after float logit round-trip.
        std::array<double, kV> exact_p{};
        double esum = 0.0;
        const double max_l = static_cast<double>(logits0[0]);
        for (int i = 0; i < kV; ++i) {
            exact_p[i] = std::exp(static_cast<double>(logits0[i]) - max_l);
            esum += exact_p[i];
        }
        for (int i = 0; i < kV; ++i) exact_p[i] /= esum;

        // Build K=1 target rows (step 0 + bonus step 1).
        std::vector<float> vals_a(2 * kV), vals_b(2 * kV);
        std::vector<int32_t> ids_a(2 * kV), ids_b(2 * kV);
        for (int s = 0; s < 2; ++s) {
            std::copy(logits0.begin(), logits0.end(), vals_a.begin() + s * kV);
            std::copy(logits0.begin(), logits0.end(), vals_b.begin() + s * kV);
            std::copy(ids0.begin(), ids0.end(), ids_a.begin() + s * kV);
            std::copy(ids0.begin(), ids0.end(), ids_b.begin() + s * kV);
        }

        // 3a. Deterministic Top-2 one-hot drafts (a0=0, b0=1): 60,000 draws -> TV < 0.01, chi2 < 25.
        {
            std::mt19937_64 rng(0x59EC1111ULL);
            std::uniform_real_distribution<double> uni(0.0, 1.0);
            constexpr int kDraws = 60000;
            std::array<int, kV> counts{};
            int win_a = 0, win_b = 0, miss_both = 0;
            const std::vector<int32_t> da = {0}, db = {1};
            for (int d = 0; d < kDraws; ++d) {
                const std::vector<double> ua = {uni(rng)};
                const std::vector<double> ub = {uni(rng)};
                const std::vector<double> us = {uni(rng), uni(rng)};
                const auto r = mtp_verify_tree_2branch_stochastic_cpu(
                    da, db, vals_a, ids_a, vals_b, ids_b, {}, {},
                    1.0f, kV, 1.0f, ua, ub, us, kV, kV);
                ++counts[static_cast<size_t>(r.emitted_tokens[0])];
                if (r.accepted_len == 1 && r.winning_branch == 0) ++win_a;
                else if (r.accepted_len == 1 && r.winning_branch == 1) ++win_b;
                else ++miss_both;
            }
            double tv = 0.0;
            double chi2 = 0.0;
            for (int i = 0; i < kV; ++i) {
                const double emp = static_cast<double>(counts[i]) / static_cast<double>(kDraws);
                tv += 0.5 * std::fabs(emp - exact_p[i]);
                const double exp_c = exact_p[i] * static_cast<double>(kDraws);
                const double diff = static_cast<double>(counts[i]) - exp_c;
                chi2 += (diff * diff) / exp_c;
            }
            require_near(static_cast<double>(win_a) / kDraws, exact_p[0], 0.01, "one-hot Branch A accept rate");
            require_near(static_cast<double>(win_b) / kDraws, exact_p[1], 0.01, "one-hot Branch B accept rate");
            require(tv < 0.01 && chi2 < 25.0,
                    "SpecInfer one-hot empirical distribution must match exact target p(x)");
        }

        // 3b. General SpecInfer stochastic draft distributions (q_A, q_B): 60,000 draws -> TV < 0.01, chi2 < 25.
        {
            const std::vector<double> qa_d = {0.45, 0.15, 0.15, 0.10, 0.10, 0.05};
            const std::vector<double> qb_d = {0.10, 0.45, 0.20, 0.10, 0.10, 0.05};
            std::vector<float> qa_f(kV), qb_f(kV);
            for (int i = 0; i < kV; ++i) {
                qa_f[i] = static_cast<float>(qa_d[i]);
                qb_f[i] = static_cast<float>(qb_d[i]);
            }
            std::mt19937_64 rng(0x59EC2222ULL);
            std::uniform_real_distribution<double> uni(0.0, 1.0);
            constexpr int kDraws = 60000;
            std::array<int, kV> counts{};
            for (int d = 0; d < kDraws; ++d) {
                const int32_t a0 = mtp_draw_from_probs_cpu(qa_d, std::min(uni(rng), std::nextafter(1.0, 0.0)));
                const int32_t b0 = mtp_draw_from_probs_cpu(qb_d, std::min(uni(rng), std::nextafter(1.0, 0.0)));
                const std::vector<int32_t> da = {a0}, db = {b0};
                const std::vector<double> ua = {uni(rng)};
                const std::vector<double> ub = {uni(rng)};
                const std::vector<double> us = {uni(rng), uni(rng)};
                const auto r = mtp_verify_tree_2branch_stochastic_cpu(
                    da, db, vals_a, ids_a, vals_b, ids_b, qa_f, qb_f,
                    1.0f, kV, 1.0f, ua, ub, us, kV, kV);
                ++counts[static_cast<size_t>(r.emitted_tokens[0])];
            }
            double tv = 0.0;
            double chi2 = 0.0;
            for (int i = 0; i < kV; ++i) {
                const double emp = static_cast<double>(counts[i]) / static_cast<double>(kDraws);
                tv += 0.5 * std::fabs(emp - exact_p[i]);
                const double exp_c = exact_p[i] * static_cast<double>(kDraws);
                const double diff = static_cast<double>(counts[i]) - exp_c;
                chi2 += (diff * diff) / exp_c;
            }
            require(tv < 0.01 && chi2 < 25.0,
                    "SpecInfer general (q_A, q_B) empirical distribution must match exact target p(x)");
        }

        // 3c. Greedy mode (temperature=0.0f) matches mtp_verify_tree_2branch_greedy_cpu identically.
        {
            const std::vector<int32_t> da = {3}, db = {0};
            const std::vector<double> ua = {0.99}, ub = {0.99}, us = {0.5, 0.5};
            const auto rs = mtp_verify_tree_2branch_stochastic_cpu(
                da, db, vals_a, ids_a, vals_b, ids_b, {}, {},
                0.0f, 0, 1.0f, ua, ub, us, kV, kV);
            const std::vector<int32_t> ta = {0, 0}, tb = {0, 0};
            const auto rg = mtp_verify_tree_2branch_greedy_cpu(da, db, ta, tb);
            require(rs.winning_branch == rg.winning_branch &&
                    rs.accepted_len == rg.accepted_len &&
                    rs.bonus_or_corrected_token == rg.bonus_or_corrected_token &&
                    rs.emitted_tokens[0] == rg.emitted_tokens[0] &&
                    rs.emitted_tokens[1] == rg.emitted_tokens[1],
                    "stochastic tree temp=0 must match greedy tree identically");
        }
    }

    std::cout << "[PASS] tree_2branch_cpu_and_int4_top2\n";
}

} // namespace

int main(int argc, char** argv) {
    const auto pos_args = q4::test::collect_positional_args(argc, argv);

    std::filesystem::path model_dir;
    if (!pos_args.empty() && !pos_args[0].empty()) {
        model_dir = pos_args[0];
    } else if (const char* env_model = std::getenv("Q4_MODEL_DIR");
               env_model != nullptr && env_model[0] != '\0') {
        model_dir = env_model;
    }

    std::filesystem::path index_path;
    if (pos_args.size() >= 2 && !pos_args[1].empty()) {
        index_path = pos_args[1];
    } else if (const char* env_index = std::getenv("Q4_WEIGHTS_INDEX");
               env_index != nullptr && env_index[0] != '\0') {
        index_path = env_index;
    }

    q4::test::TestRunner runner("engine_mtp_test", argc, argv);
    runner.add("specs_layout_and_budget", test_specs_layout_and_budget);
    runner.add("fuse_hidden_embed_cpu", test_fuse_hidden_embed_cpu);
    runner.add("verify_greedy_and_rollback", test_verify_greedy_and_rollback);
    runner.add("verify_stochastic_exact_marginal", test_verify_stochastic_exact_marginal);
    runner.add("batched_verify_and_snapshot_slots", test_batched_verify_and_snapshot_slots);
    runner.add("mtp_graph_buckets_and_io_bytes", test_mtp_graph_buckets_and_io_bytes);
    runner.add("mtp5_verify_and_int4_cpu_ref", test_mtp5_verify_and_int4_cpu_ref);
    runner.add("tree_2branch_cpu_and_int4_top2", test_tree_2branch_cpu_and_int4_top2);
    runner.add("checkpoint_validation", [&]() {
        test_checkpoint_validation(model_dir, index_path);
    });
    return runner.run_all();
}
