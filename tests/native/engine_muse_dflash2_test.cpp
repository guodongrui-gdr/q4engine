#include "engine/models/muse/dflash2.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace q4::engine;

void require(bool ok, const std::string& msg) {
    if (!ok) {
        throw q4::test::TestFailure("TEST FAILED: " + msg);
    }
}

void require_near(double got, double expected, double tol, const std::string& msg) {
    if (std::fabs(got - expected) > tol) {
        throw q4::test::TestFailure("TEST FAILED: " + msg +
                                    " (got=" + std::to_string(got) +
                                    ", expected=" + std::to_string(expected) + ")");
    }
}

template <typename Fn>
void require_throws(Fn&& fn, const std::string& msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, "expected exception: " + msg);
}

MuseDFlash2CpuNvfp4Weight make_synth_nvfp4(size_t rows,
                                           size_t cols,
                                           float scale_2,
                                           uint32_t seed) {
    require((cols % static_cast<size_t>(kNvfp4BlockSize)) == 0u, "synth cols % 16 == 0");
    MuseDFlash2CpuNvfp4Weight w{};
    w.rows = rows;
    w.cols = cols;
    w.scale_2 = scale_2;
    w.data.resize(rows * (cols / 2u));
    w.scale.resize(rows * (cols / static_cast<size_t>(kNvfp4BlockSize)));

    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> nibble_dist(0u, 15u);
    std::uniform_real_distribution<float> scale_dist(0.125f, 1.5f);

    for (size_t i = 0; i < w.data.size(); ++i) {
        const uint8_t lo = static_cast<uint8_t>(nibble_dist(rng));
        const uint8_t hi = static_cast<uint8_t>(nibble_dist(rng));
        w.data[i] = pack_fp4x2(lo, hi);
    }
    for (size_t i = 0; i < w.scale.size(); ++i) {
        const uint8_t s = f32_to_fp8_e4m3fn_bits(scale_dist(rng));
        w.scale[i] = (s == 0x7Fu || s == 0xFFu || s == 0x00u || s == 0x80u) ? uint8_t{0x38u} : s;
    }
    return w;
}

std::vector<uint16_t> make_synth_bf16(size_t count, float amp, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-amp, amp);
    std::vector<uint16_t> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = muse_df_f32_to_bf16_bits(dist(rng));
    }
    return out;
}

MuseDFlash2CpuWeights make_small_cpu_model(size_t num_layers,
                                           size_t hidden,
                                           size_t inter,
                                           size_t q_heads,
                                           size_t kv_heads,
                                           size_t head_dim,
                                           size_t window,
                                           size_t vocab,
                                           size_t rank,
                                           size_t top_k,
                                           bool is_causal) {
    MuseDFlash2CpuWeights w{};
    w.cfg.num_layers = num_layers;
    w.cfg.hidden_size = hidden;
    w.cfg.intermediate_size = inter;
    w.cfg.target_feature_dim = kMuseDFlash2TargetLayerCount * hidden;
    w.cfg.num_q_heads = q_heads;
    w.cfg.num_kv_heads = kv_heads;
    w.cfg.head_dim = head_dim;
    w.cfg.sliding_window = window;
    w.cfg.conv_group_size = 16u;
    w.cfg.selector_rank = rank;
    w.cfg.selector_top_k = top_k;
    w.cfg.vocab_size = vocab;
    w.cfg.mask_token_id = static_cast<int32_t>(vocab - 1u);
    w.cfg.is_causal = is_causal;
    w.cfg.rms_eps = 1.0e-5f;
    w.cfg.rope_theta = 500000.0f;
    w.cfg.embed_scale = 1.0f;
    w.cfg.lm_head_epilogue.output_multiplier = kMuseOutputMultiplier;
    w.cfg.lm_head_epilogue.logit_softcap = kMuseFinalLogitSoftcap;

    const size_t conv_groups = hidden / w.cfg.conv_group_size;
    const size_t conv_proj_rows = 2u * 2u * conv_groups;
    const size_t q_rows = q_heads * head_dim;
    const size_t kv_rows = kv_heads * head_dim;

    w.fc = make_synth_nvfp4(hidden, w.cfg.target_feature_dim, 0.03f, 1001u);
    w.hidden_norm = make_synth_bf16(hidden, 1.0f, 1002u);
    w.norm = make_synth_bf16(hidden, 1.0f, 1003u);
    w.selector_hidden_proj = make_synth_bf16(rank * hidden, 0.15f, 1004u);
    w.selector_pred_codebook = make_synth_bf16(vocab * rank, 0.2f, 1005u);
    w.selector_succ_codebook = make_synth_bf16(vocab * rank, 0.2f, 1006u);

    w.layers.resize(num_layers);
    for (size_t l = 0; l < num_layers; ++l) {
        const uint32_t base = static_cast<uint32_t>(2000u + l * 100u);
        auto& lw = w.layers[l];
        lw.input_layernorm = make_synth_bf16(hidden, 1.0f, base + 1u);
        lw.post_attention_layernorm = make_synth_bf16(hidden, 1.0f, base + 2u);
        lw.q_proj = make_synth_nvfp4(q_rows, hidden, 0.04f, base + 3u);
        lw.k_proj = make_synth_nvfp4(kv_rows, hidden, 0.04f, base + 4u);
        lw.v_proj = make_synth_nvfp4(kv_rows, hidden, 0.04f, base + 5u);
        lw.o_proj = make_synth_nvfp4(hidden, q_rows, 0.04f, base + 6u);
        lw.q_norm = make_synth_bf16(head_dim, 1.0f, base + 7u);
        lw.k_norm = make_synth_bf16(head_dim, 1.0f, base + 8u);
        lw.attn_conv_base = make_synth_bf16(2u * 2u * hidden, 0.25f, base + 9u);
        lw.attn_conv_proj = make_synth_bf16(conv_proj_rows * hidden, 0.08f, base + 10u);
        lw.mlp_conv_base = make_synth_bf16(2u * 2u * hidden, 0.25f, base + 11u);
        lw.mlp_conv_proj = make_synth_bf16(conv_proj_rows * hidden, 0.08f, base + 12u);
        lw.mlp_gate_proj = make_synth_nvfp4(inter, hidden, 0.04f, base + 13u);
        lw.mlp_up_proj = make_synth_nvfp4(inter, hidden, 0.04f, base + 14u);
        lw.mlp_down_proj = make_synth_nvfp4(hidden, inter, 0.03f, base + 15u);
    }
    return w;
}

void test_constants_and_budgets() {
    require(kMuseDFlash2Layers == 5u, "kMuseDFlash2Layers == 5");
    require(kMuseDFlash2TargetLayerCount == 5u, "kMuseDFlash2TargetLayerCount == 5");
    require(kMuseDFlash2TargetLayerIds == std::array<size_t, 5>{1u, 13u, 25u, 37u, 49u},
            "kMuseDFlash2TargetLayerIds");
    require(kMuseDFlash2Hidden == 6656u, "kMuseDFlash2Hidden == 6656");
    require(kMuseDFlash2FcInDim == 33280u, "kMuseDFlash2FcInDim == 33280");
    require(kMuseDFlash2FcPackedCols == 16640u, "kMuseDFlash2FcPackedCols == 16640");
    require(kMuseDFlash2FcScaleCols == 2080u, "kMuseDFlash2FcScaleCols == 2080");
    require(kMuseDFlash2Intermediate == 19968u, "kMuseDFlash2Intermediate == 19968");
    require(kMuseDFlash2Vocab == 202048u, "kMuseDFlash2Vocab == 202048");
    require(kMuseDFlash2QHeads == 32u, "kMuseDFlash2QHeads == 32");
    require(kMuseDFlash2KvHeads == 8u, "kMuseDFlash2KvHeads == 8");
    require(kMuseDFlash2GqaGroup == 4u, "kMuseDFlash2GqaGroup == 4");
    require(kMuseDFlash2HeadDim == 128u, "kMuseDFlash2HeadDim == 128");
    require(kMuseDFlash2QRows == 4096u, "kMuseDFlash2QRows == 4096");
    require(kMuseDFlash2KvRows == 1024u, "kMuseDFlash2KvRows == 1024");
    require(kMuseDFlash2KvFusedRows == 2048u, "kMuseDFlash2KvFusedRows == 2048");
    require(kMuseDFlash2QkvRows == 6144u, "kMuseDFlash2QkvRows == 6144");
    require(kMuseDFlash2GateUpRows == 39936u, "kMuseDFlash2GateUpRows == 39936");
    require(kMuseDFlash2BlockSize == 16u, "kMuseDFlash2BlockSize == 16");
    require(kMuseDFlash2MaxDraftLen == 15u, "kMuseDFlash2MaxDraftLen == 15");
    require(kMuseDFlash2MaskTokenId == 201818, "kMuseDFlash2MaskTokenId == 201818");
    require(kMuseDFlash2SlidingWindow == 2048u, "kMuseDFlash2SlidingWindow == 2048");
    require(kMuseDFlash2WindowLeft == 2047u, "kMuseDFlash2WindowLeft == 2047");
    require(!kMuseDFlash2IsCausal, "kMuseDFlash2IsCausal must be false");
    require_near(kMuseDFlash2AttnScale, 1.0 / std::sqrt(128.0), 1.0e-7, "kMuseDFlash2AttnScale");
    require(kMuseDFlash2ConvKernelSize == 2u, "kMuseDFlash2ConvKernelSize == 2");
    require(kMuseDFlash2ConvGroupSize == 16u, "kMuseDFlash2ConvGroupSize == 16");
    require(kMuseDFlash2ConvGroups == 416u, "kMuseDFlash2ConvGroups == 416");
    require(kMuseDFlash2ConvProjRows == 1664u, "kMuseDFlash2ConvProjRows == 1664");
    require(kMuseDFlash2ConvBaseElems == 26624u, "kMuseDFlash2ConvBaseElems == 26624");
    require(kMuseDFlash2SelectorRank == 256u, "kMuseDFlash2SelectorRank == 256");
    require(kMuseDFlash2SelectorTopK == 16u, "kMuseDFlash2SelectorTopK == 16");
    require_near(kMuseDFlash2RmsEps, 1.0e-5, 1.0e-9, "kMuseDFlash2RmsEps");
    require_near(kMuseDFlash2RopeTheta, 500000.0, 1.0e-3, "kMuseDFlash2RopeTheta");
    require(kMuseDFlash2ExpectedTensorCount == 153u, "kMuseDFlash2ExpectedTensorCount == 153");

    require(kMuseDFlash2KvSlotBytes == 41943040u, "kMuseDFlash2KvSlotBytes == 41943040");
    require(kMuseDFlash2KvHalfSlotElems == 10485760u, "kMuseDFlash2KvHalfSlotElems == 10485760");
    require(kMuseDFlash2PrecommitKvPerTokenElems == 10240u,
            "kMuseDFlash2PrecommitKvPerTokenElems == 10240");

    // Portable BF16 scalar helpers sanity.
    require(muse_df_bf16_bits_to_f32(muse_df_f32_to_bf16_bits(1.5f)) == 1.5f, "bf16 exact 1.5");
    require(muse_df_round_bf16_f32(-3.25f) == -3.25f, "bf16 exact -3.25");
    require(std::isnan(muse_df_bf16_bits_to_f32(
                muse_df_f32_to_bf16_bits(std::numeric_limits<float>::quiet_NaN()))),
            "bf16 preserves NaN");

    // Budget alignment, monotonicity, and reasonable VRAM size across B=1,2,4,8 and slots=1..32.
    constexpr std::array<size_t, 4> kBatches = {1u, 2u, 4u, 8u};
    size_t prev_pc = 0u;
    size_t prev_ws = 0u;
    for (const size_t bs : kBatches) {
        const size_t pc = calculate_muse_dflash2_precommit_bytes(bs);
        const size_t ws = calculate_muse_dflash2_workspace_bytes(bs);
        require(pc > 0u && (pc % 256u) == 0u, "precommit bytes 256B aligned");
        require(ws > 0u && (ws % 256u) == 0u, "workspace bytes 256B aligned");
        require(pc >= prev_pc, "precommit bytes monotonic in batch size");
        require(ws >= prev_ws, "workspace bytes monotonic in batch size");
        require(ws >= pc, "workspace bytes covers precommit bytes");
        require(ws < (size_t{2} << 30), "workspace bytes reasonable (<2 GiB)");
        prev_pc = pc;
        prev_ws = ws;

        size_t prev_total = 0u;
        for (size_t slots = 1u; slots <= 32u; ++slots) {
            const MuseDFlash2Budget b = calculate_muse_dflash2_budget(slots, bs);
            require(b.weights_bytes > 0u && (b.weights_bytes % 256u) == 0u,
                    "weights bytes 256B aligned");
            require(b.kv_cache_bytes == slots * kMuseDFlash2KvSlotBytes,
                    "kv_cache_bytes exact multiple of 40 MiB");
            require(b.workspace_bytes == ws, "budget workspace matches planner");
            require(b.total_vram_bytes() == b.weights_bytes + b.kv_cache_bytes + b.workspace_bytes,
                    "total_vram_bytes sum exact");
            require(b.total_vram_bytes() > prev_total,
                    "total_vram_bytes strictly monotonic in max_kv_slots");
            require(b.weights_bytes < (size_t{4} << 30), "weights bytes < 4 GiB");
            require(b.total_vram_bytes() < (size_t{8} << 30), "total VRAM < 8 GiB");
            prev_total = b.total_vram_bytes();
        }
    }

    // Swizzle modes monotonicity.
    MuseLoadOptions o_none{};
    o_none.swizzle_mode = MuseScaleSwizzleMode::None;
    MuseLoadOptions o_mlp{};
    o_mlp.swizzle_mode = MuseScaleSwizzleMode::MlpOnly;
    MuseLoadOptions o_all{};
    o_all.swizzle_mode = MuseScaleSwizzleMode::AllLinear;
    const auto b_none = calculate_muse_dflash2_budget(1u, 1u, o_none);
    const auto b_mlp = calculate_muse_dflash2_budget(1u, 1u, o_mlp);
    const auto b_all = calculate_muse_dflash2_budget(1u, 1u, o_all);
    require(b_none.weights_bytes <= b_mlp.weights_bytes &&
                b_mlp.weights_bytes <= b_all.weights_bytes,
            "swizzle mode weight bytes monotonic");

    std::cout << "[PASS] constants_and_budgets"
              << " (weights=" << b_all.weights_bytes
              << " kv1=" << kMuseDFlash2KvSlotBytes
              << " pc1=" << calculate_muse_dflash2_precommit_bytes(1u)
              << " ws1=" << calculate_muse_dflash2_workspace_bytes(1u)
              << " ws8=" << calculate_muse_dflash2_workspace_bytes(8u) << ")\n";
}

void test_nvfp4_ops_cpu() {
    // 1. Dequant row test (extra_scale = 1.0 and 0.25).
    const auto w = make_synth_nvfp4(16u, 64u, 0.05f, 11u);
    std::vector<uint16_t> row_bf16(64u);
    for (const float extra : {1.0f, 0.25f}) {
        muse_dflash2_dequant_nvfp4_row_cpu(w, 7u, row_bf16, extra);
        const uint8_t* p_row = w.data.data() + 7u * 32u;
        const uint8_t* s_row = w.scale.data() + 7u * 4u;
        for (size_t c = 0u; c < 64u; ++c) {
            const float gs = fp8_e4m3fn_to_f32(s_row[c / 16u]) * w.scale_2 * extra;
            const uint8_t packed = p_row[c / 2u];
            const uint8_t nib = ((c & 1u) == 0u) ? (packed & 0xFu) : (packed >> 4u);
            const uint16_t exp_bf16 = muse_df_f32_to_bf16_bits(fp4_e2m1_nibble_to_f32(nib) * gs);
            require(row_bf16[c] == exp_bf16, "dequant row bit-exact mismatch");
        }
    }
    require_throws([&]() { muse_dflash2_dequant_nvfp4_row_cpu(w, 16u, row_bf16); },
                   "dequant OOB row");

    // 2. Linear NVFP4 test for M = 1, 3, 5.
    for (const size_t m : {size_t{1}, size_t{3}, size_t{5}}) {
        const auto x = make_synth_bf16(m * 64u, 1.5f, static_cast<uint32_t>(20u + m));
        std::vector<uint16_t> y(m * 16u, 0u);
        muse_dflash2_linear_nvfp4_cpu(x, w, y, m);

        for (size_t r = 0u; r < m; ++r) {
            for (size_t n = 0u; n < 16u; ++n) {
                std::vector<float> wf(64u);
                nvfp4_dequant_row_ref_cpu(w.data.data() + n * 32u,
                                          w.scale.data() + n * 4u,
                                          w.scale_2,
                                          64u,
                                          wf.data());
                double dot = 0.0;
                for (size_t k = 0u; k < 64u; ++k) {
                    dot += static_cast<double>(muse_df_bf16_bits_to_f32(x[r * 64u + k])) *
                           static_cast<double>(wf[k]);
                }
                const float got = muse_df_bf16_bits_to_f32(y[r * 16u + n]);
                const float exp_f = muse_df_round_bf16_f32(static_cast<float>(dot));
                require_near(got, exp_f, 1.0e-2, "linear_nvfp4 mismatch");
            }
        }
    }

    // 3. LM head Top-K: output_multiplier, softcap=0 vs 20.0, exact order.
    const auto lm = make_synth_nvfp4(32u, 64u, 2.5f, 33u); // large scale_2 to exercise softcap
    const auto x_lm = make_synth_bf16(2u * 64u, 2.0f, 34u);
    std::vector<float> raw_logits(2u * 32u, 0.0f);
    for (size_t r = 0u; r < 2u; ++r) {
        for (size_t n = 0u; n < 32u; ++n) {
            std::vector<float> wf(64u);
            nvfp4_dequant_row_ref_cpu(lm.data.data() + n * 32u,
                                      lm.scale.data() + n * 4u,
                                      lm.scale_2,
                                      64u,
                                      wf.data());
            float acc = 0.0f;
            for (size_t k = 0u; k < 64u; ++k) {
                acc += muse_df_bf16_bits_to_f32(x_lm[r * 64u + k]) * wf[k];
            }
            raw_logits[r * 32u + n] = acc;
        }
    }

    for (const float softcap : {0.0f, 20.0f}) {
        Nvfp4LmHeadEpilogue ep{};
        ep.output_multiplier = kMuseOutputMultiplier;
        ep.logit_softcap = softcap;
        std::vector<float> vals(2u * 8u);
        std::vector<int32_t> ids(2u * 8u);
        muse_dflash2_lm_head_nvfp4_topk_cpu(x_lm, lm, vals, ids, 2u, 8u, ep);

        for (size_t r = 0u; r < 2u; ++r) {
            std::vector<std::pair<float, int32_t>> ref;
            ref.reserve(32u);
            for (size_t n = 0u; n < 32u; ++n) {
                float v = raw_logits[r * 32u + n] * ep.output_multiplier;
                if (softcap > 0.0f) {
                    v = softcap * std::tanh(v / softcap);
                }
                ref.emplace_back(v, static_cast<int32_t>(n));
            }
            std::sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            });
            for (size_t k = 0u; k < 8u; ++k) {
                require(ids[r * 8u + k] == ref[k].second, "lm_head topk id mismatch");
                require_near(vals[r * 8u + k], ref[k].first, 1.0e-4, "lm_head topk val mismatch");
                if (softcap > 0.0f) {
                    require(std::fabs(vals[r * 8u + k]) < softcap + 1.0e-6f,
                            "softcap must strictly bound logits");
                }
            }
        }
    }

    // 4. Tie-breaking by lower token ID (all identical rows).
    MuseDFlash2CpuNvfp4Weight tie_w{};
    tie_w.rows = 12u;
    tie_w.cols = 32u;
    tie_w.scale_2 = 1.0f;
    tie_w.data.assign(12u * 16u, pack_fp4x2(2u, 2u)); // all +1.0
    tie_w.scale.assign(12u * 2u, 0x38u);              // all 1.0
    std::vector<uint16_t> x_tie(32u, muse_df_f32_to_bf16_bits(1.0f));
    std::vector<float> tie_vals(6u);
    std::vector<int32_t> tie_ids(6u);
    Nvfp4LmHeadEpilogue ep_id{};
    ep_id.output_multiplier = 1.0f;
    ep_id.logit_softcap = 0.0f;
    muse_dflash2_lm_head_nvfp4_topk_cpu(x_tie, tie_w, tie_vals, tie_ids, 1u, 6u, ep_id);
    for (size_t k = 0u; k < 6u; ++k) {
        require(tie_ids[k] == static_cast<int32_t>(k),
                "lm_head tie-break must prefer lower token ID");
        require_near(tie_vals[k], 32.0, 1.0e-4, "tie logit value");
    }

    std::cout << "[PASS] nvfp4_ops_cpu\n";
}

void test_rms_norm_rope_and_conv_cpu() {
    // 1. RMSNorm (eps = 1e-5).
    constexpr size_t R = 3u;
    constexpr size_t D = 64u;
    auto x = make_synth_bf16(R * D, 2.0f, 41u);
    std::fill_n(x.data() + 2u * D, D, uint16_t{0u}); // zero row
    const auto w = make_synth_bf16(D, 1.5f, 42u);
    std::vector<uint16_t> y(R * D, 0u);
    muse_dflash2_rms_norm_cpu(x, w, y, R, D, 1.0e-5f);

    for (size_t r = 0u; r < R; ++r) {
        double ss = 0.0;
        for (size_t i = 0u; i < D; ++i) {
            const double v = muse_df_bf16_bits_to_f32(x[r * D + i]);
            ss += v * v;
        }
        const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(D) + 1.0e-5);
        for (size_t i = 0u; i < D; ++i) {
            const float exp_v = muse_df_round_bf16_f32(static_cast<float>(
                muse_df_bf16_bits_to_f32(x[r * D + i]) * inv_rms *
                muse_df_bf16_bits_to_f32(w[i])));
            require_near(muse_df_bf16_bits_to_f32(y[r * D + i]), exp_v, 1.0e-3,
                         "rms_norm mismatch");
        }
    }
    for (size_t i = 0u; i < D; ++i) {
        require(muse_df_bf16_bits_to_f32(y[2u * D + i]) == 0.0f,
                "zero row RMSNorm must stay zero");
    }

    // 2. NeoX RoPE (theta = 500000): pos=0 identity, norm preservation, explicit pair check.
    constexpr size_t T = 4u;
    constexpr size_t H = 3u;
    constexpr size_t HD = 128u;
    const auto rx = make_synth_bf16(T * H * HD, 1.5f, 43u);
    const std::array<int32_t, T> pos = {0, 5, 17, 2048};
    std::vector<uint16_t> ry(T * H * HD, 0u);
    muse_dflash2_rope_neox_cpu(rx, pos, ry, T, H, HD, 500000.0f);

    for (size_t i = 0u; i < H * HD; ++i) {
        require(ry[i] == rx[i], "RoPE pos=0 must be exact identity");
    }
    for (size_t t = 0u; t < T; ++t) {
        for (size_t h = 0u; h < H; ++h) {
            const size_t base = (t * H + h) * HD;
            double n_in = 0.0;
            double n_out = 0.0;
            for (size_t d = 0u; d < HD; ++d) {
                const double vi = muse_df_bf16_bits_to_f32(rx[base + d]);
                const double vo = muse_df_bf16_bits_to_f32(ry[base + d]);
                n_in += vi * vi;
                n_out += vo * vo;
            }
            require_near(std::sqrt(n_out), std::sqrt(n_in), 0.15,
                         "RoPE must preserve L2 norm");
        }
    }
    // Spot-check explicit NeoX pair (i, i + HD/2) at pos = 5.
    const size_t half = HD / 2u;
    for (size_t i = 0u; i < half; ++i) {
        const float freq = 1.0f / std::pow(500000.0f, static_cast<float>(2u * i) / static_cast<float>(HD));
        const float ang = 5.0f * freq;
        const float x1 = muse_df_bf16_bits_to_f32(rx[1u * H * HD + i]);
        const float x2 = muse_df_bf16_bits_to_f32(rx[1u * H * HD + half + i]);
        const float ey1 = x1 * std::cos(ang) - x2 * std::sin(ang);
        const float ey2 = x2 * std::cos(ang) + x1 * std::sin(ang);
        require_near(muse_df_bf16_bits_to_f32(ry[1u * H * HD + i]), ey1, 0.03,
                     "RoPE NeoX pair y1");
        require_near(muse_df_bf16_bits_to_f32(ry[1u * H * HD + half + i]), ey2, 0.03,
                     "RoPE NeoX pair y2");
    }

    // 3. Grouped Dynamic Conv: side 0 & side 1, exact formula, block boundary isolation (m=0).
    constexpr size_t BS = 4u;
    constexpr size_t NT = 8u; // 2 blocks of 4
    constexpr size_t CH = 64u;
    constexpr size_t GS = 16u;
    constexpr size_t GR = CH / GS; // 4
    auto cx = make_synth_bf16(NT * CH, 1.0f, 44u);
    // Inject huge spike at end of block 0 (t = 3) to verify ZERO bleed into block 1 m=0 (t = 4).
    for (size_t c = 0u; c < CH; ++c) {
        cx[3u * CH + c] = muse_df_f32_to_bf16_bits(100.0f);
    }
    const auto delta = make_synth_bf16(NT * 2u * 2u * GR, 0.5f, 45u);
    const auto base = make_synth_bf16(2u * 2u * CH, 0.5f, 46u);

    std::vector<uint16_t> out0(NT * CH, 0u);
    std::vector<uint16_t> out1(NT * CH, 0u);
    muse_dflash2_grouped_dynamic_conv_cpu(cx, delta, base, out0, NT, BS, 0, CH, GS);
    muse_dflash2_grouped_dynamic_conv_cpu(cx, delta, base, out1, NT, BS, 1, CH, GS);

    // Side 0 and side 1 must differ.
    bool sides_differ = false;
    for (size_t i = 0u; i < out0.size(); ++i) {
        if (out0[i] != out1[i]) {
            sides_differ = true;
            break;
        }
    }
    require(sides_differ, "conv side 0 and side 1 must differ");

    for (const int side : {0, 1}) {
        const auto& out_ref = (side == 0) ? out0 : out1;
        const size_t base_s = static_cast<size_t>(side) * 2u * CH;
        const size_t delta_s = static_cast<size_t>(side) * 2u * GR;
        for (size_t t = 0u; t < NT; ++t) {
            const size_t m = t % BS;
            for (size_t c = 0u; c < CH; ++c) {
                const size_t g = c / GS;
                const float c0 = muse_df_bf16_bits_to_f32(base[base_s + c]) +
                                 muse_df_bf16_bits_to_f32(delta[t * 4u * GR + delta_s + g]);
                float acc = c0 * muse_df_bf16_bits_to_f32(cx[t * CH + c]);
                if (m >= 1u) {
                    const float c1 =
                        muse_df_bf16_bits_to_f32(base[base_s + CH + c]) +
                        muse_df_bf16_bits_to_f32(delta[t * 4u * GR + delta_s + GR + g]);
                    acc += c1 * muse_df_bf16_bits_to_f32(cx[(t - 1u) * CH + c]);
                }
                require(out_ref[t * CH + c] == muse_df_f32_to_bf16_bits(acc),
                        "grouped_dynamic_conv mismatch");
            }
        }
    }

    // Explicitly re-run with t=3 changed from 100.0 -> -100.0 and assert t=4 (m=0) is bit-identical!
    auto cx_alt = cx;
    for (size_t c = 0u; c < CH; ++c) {
        cx_alt[3u * CH + c] = muse_df_f32_to_bf16_bits(-100.0f);
    }
    std::vector<uint16_t> out0_alt(NT * CH, 0u);
    muse_dflash2_grouped_dynamic_conv_cpu(cx_alt, delta, base, out0_alt, NT, BS, 0, CH, GS);
    for (size_t c = 0u; c < CH; ++c) {
        require(out0_alt[4u * CH + c] == out0[4u * CH + c],
                "block boundary isolation violated at m=0 (t=4)");
    }

    std::cout << "[PASS] rms_norm_rope_and_conv_cpu\n";
}

void test_sliding_gqa_cpu() {
    constexpr size_t BS = 16u;
    constexpr size_t QH = 8u;
    constexpr size_t KVH = 2u;
    constexpr size_t HD = 16u;

    // 1. Bidirectional (is_causal=false) vs Causal (is_causal=true) within block of 16.
    const size_t W_small = 32u;
    auto q = make_synth_bf16(BS * QH * HD, 0.2f, 51u);
    auto k_self = make_synth_bf16(BS * KVH * HD, 0.2f, 52u);
    auto v_self = make_synth_bf16(BS * KVH * HD, 0.2f, 53u);
    auto k_ring = make_synth_bf16(KVH * W_small * HD, 0.2f, 54u);
    auto v_ring = make_synth_bf16(KVH * W_small * HD, 0.2f, 55u);

    // Make token 0 strongly match token 15's key, and set token 15's value to +10.0 on dim 0.
    for (size_t d = 0u; d < HD; ++d) {
        q[d] = muse_df_f32_to_bf16_bits(2.0f);
        k_self[15u * KVH * HD + d] = muse_df_f32_to_bf16_bits(2.0f);
        v_self[15u * KVH * HD + d] = (d == 0u) ? muse_df_f32_to_bf16_bits(10.0f) : uint16_t{0u};
    }

    std::vector<uint16_t> out_bi(BS * QH * HD, 0u);
    std::vector<uint16_t> out_ca(BS * QH * HD, 0u);
    muse_dflash2_sliding_gqa_cpu(q, k_self, v_self, k_ring, v_ring, out_bi,
                                 BS, /*prefix_len=*/8, /*kv_valid_start=*/0,
                                 /*is_causal=*/false, QH, KVH, HD, W_small);
    muse_dflash2_sliding_gqa_cpu(q, k_self, v_self, k_ring, v_ring, out_ca,
                                 BS, /*prefix_len=*/8, /*kv_valid_start=*/0,
                                 /*is_causal=*/true, QH, KVH, HD, W_small);

    const float bi_tok0_d0 = muse_df_bf16_bits_to_f32(out_bi[0u]);
    const float ca_tok0_d0 = muse_df_bf16_bits_to_f32(out_ca[0u]);
    require(bi_tok0_d0 > 9.0f,
            "bidirectional token 0 must attend strongly to token 15 (got " +
                std::to_string(bi_tok0_d0) + ")");
    require(std::fabs(ca_tok0_d0) < 1.0f,
            "causal token 0 must NOT attend to token 15 (got " +
                std::to_string(ca_tok0_d0) + ")");

    // Perturbing future tokens 1..15 must NOT change causal out[0] bit-for-bit.
    auto k_self_alt = k_self;
    auto v_self_alt = v_self;
    for (size_t i = KVH * HD; i < k_self_alt.size(); ++i) {
        k_self_alt[i] = muse_df_f32_to_bf16_bits(5.0f);
        v_self_alt[i] = muse_df_f32_to_bf16_bits(-50.0f);
    }
    std::vector<uint16_t> out_ca_alt(BS * QH * HD, 0u);
    muse_dflash2_sliding_gqa_cpu(q, k_self_alt, v_self_alt, k_ring, v_ring, out_ca_alt,
                                 BS, /*prefix_len=*/8, /*kv_valid_start=*/0,
                                 /*is_causal=*/true, QH, KVH, HD, W_small);
    for (size_t i = 0u; i < QH * HD; ++i) {
        require(out_ca_alt[i] == out_ca[i],
                "causal token 0 must be bit-invariant to future block tokens");
    }

    // 2. Sliding window wrap-around & kv_valid_start clamping at W=2048, prefix_len=2048 and 2060.
    constexpr size_t W = 2048u;
    auto k_ring_full = make_synth_bf16(KVH * W * HD, 0.1f, 56u);
    auto v_ring_full = make_synth_bf16(KVH * W * HD, 0.1f, 57u);
    auto q_w = make_synth_bf16(BS * QH * HD, 0.1f, 58u);
    auto k_self_w = make_synth_bf16(BS * KVH * HD, 0.1f, 59u);
    auto v_self_w = make_synth_bf16(BS * KVH * HD, 0.1f, 60u);

    // At prefix_len = 2048, m = 0 => q_pos = 2048, ctx_start = 1, ctx_end = 2048.
    // Ring slot 0 (kp = 2048 - 2048 = 0) is strictly evicted for m = 0!
    // Inject huge spike into ring slot 0 for kv_head 0; verify out[m=0, qh=0] is invariant.
    std::vector<uint16_t> out_2048_a(BS * QH * HD, 0u);
    std::vector<uint16_t> out_2048_b(BS * QH * HD, 0u);
    muse_dflash2_sliding_gqa_cpu(q_w, k_self_w, v_self_w, k_ring_full, v_ring_full, out_2048_a,
                                 BS, /*prefix_len=*/2048, /*kv_valid_start=*/0,
                                 /*is_causal=*/false, QH, KVH, HD, W);
    for (size_t d = 0u; d < HD; ++d) {
        k_ring_full[d] = muse_df_f32_to_bf16_bits(4.0f);
        v_ring_full[d] = muse_df_f32_to_bf16_bits(100.0f);
    }
    muse_dflash2_sliding_gqa_cpu(q_w, k_self_w, v_self_w, k_ring_full, v_ring_full, out_2048_b,
                                 BS, /*prefix_len=*/2048, /*kv_valid_start=*/0,
                                 /*is_causal=*/false, QH, KVH, HD, W);
    for (size_t d = 0u; d < HD; ++d) {
        require(out_2048_a[d] == out_2048_b[d],
                "prefix_len=2048 ring slot 0 must be evicted for m=0");
    }

    // At prefix_len = 2060, m = 0 => q_pos = 2060, ctx_start = 13, ctx_end = 2060.
    // Ring slot 12 is evicted; ring slot 13 (kp=13) is oldest valid; ring slot 11 (kp=2059) is newest.
    std::vector<uint16_t> out_2060_a(BS * QH * HD, 0u);
    std::vector<uint16_t> out_2060_b(BS * QH * HD, 0u);
    muse_dflash2_sliding_gqa_cpu(q_w, k_self_w, v_self_w, k_ring_full, v_ring_full, out_2060_a,
                                 BS, /*prefix_len=*/2060, /*kv_valid_start=*/0,
                                 /*is_causal=*/false, QH, KVH, HD, W);
    for (size_t d = 0u; d < HD; ++d) {
        k_ring_full[12u * HD + d] = muse_df_f32_to_bf16_bits(4.0f);
        v_ring_full[12u * HD + d] = muse_df_f32_to_bf16_bits(-100.0f);
    }
    muse_dflash2_sliding_gqa_cpu(q_w, k_self_w, v_self_w, k_ring_full, v_ring_full, out_2060_b,
                                 BS, /*prefix_len=*/2060, /*kv_valid_start=*/0,
                                 /*is_causal=*/false, QH, KVH, HD, W);
    for (size_t d = 0u; d < HD; ++d) {
        require(out_2060_a[d] == out_2060_b[d],
                "prefix_len=2060 ring slot 12 must be evicted for m=0");
    }

    // Verify kv_valid_start clamping excludes positions < kv_valid_start (e.g., 2050).
    // Perturb ring slot 2000 (kp = 2000 < 2050) and verify output with kv_valid_start=2050 is bit-identical.
    std::vector<uint16_t> out_clamp_a(BS * QH * HD, 0u);
    std::vector<uint16_t> out_clamp_b(BS * QH * HD, 0u);
    muse_dflash2_sliding_gqa_cpu(q_w, k_self_w, v_self_w, k_ring_full, v_ring_full, out_clamp_a,
                                 BS, /*prefix_len=*/2060, /*kv_valid_start=*/2050,
                                 /*is_causal=*/false, QH, KVH, HD, W);
    for (size_t d = 0u; d < HD; ++d) {
        k_ring_full[2000u * HD + d] = muse_df_f32_to_bf16_bits(4.0f);
        v_ring_full[2000u * HD + d] = muse_df_f32_to_bf16_bits(200.0f);
    }
    muse_dflash2_sliding_gqa_cpu(q_w, k_self_w, v_self_w, k_ring_full, v_ring_full, out_clamp_b,
                                 BS, /*prefix_len=*/2060, /*kv_valid_start=*/2050,
                                 /*is_causal=*/false, QH, KVH, HD, W);
    for (size_t i = 0u; i < out_clamp_a.size(); ++i) {
        require(out_clamp_a[i] == out_clamp_b[i],
                "kv_valid_start=2050 must strictly mask out kp=2000");
    }

    // Verify GQA sharing: qh=0..3 attend to kvh=0, and identical q yields identical out.
    for (size_t d = 0u; d < HD; ++d) {
        q_w[1u * HD + d] = q_w[0u * HD + d];
    }
    std::vector<uint16_t> out_gqa(BS * QH * HD, 0u);
    muse_dflash2_sliding_gqa_cpu(q_w, k_self_w, v_self_w, k_ring_full, v_ring_full, out_gqa,
                                 BS, /*prefix_len=*/2060, /*kv_valid_start=*/2050,
                                 /*is_causal=*/false, QH, KVH, HD, W);
    for (size_t d = 0u; d < HD; ++d) {
        require(out_gqa[1u * HD + d] == out_gqa[0u * HD + d],
                "GQA heads in same group must match for identical Q");
    }

    std::cout << "[PASS] sliding_gqa_cpu\n";
}

void test_candidate_selector_cpu() {
    constexpr size_t V = 64u;
    constexpr size_t R = 16u;
    constexpr size_t K = 16u;
    constexpr size_t G = 15u; // block_size = 16

    const auto hp = make_synth_bf16(G * R, 0.5f, 61u);
    const auto pred = make_synth_bf16(V * R, 0.4f, 62u);
    const auto succ = make_synth_bf16(V * R, 0.4f, 63u);

    std::vector<int32_t> cand_ids(G * K);
    std::vector<float> unary(G * K);
    std::mt19937 rng(64u);
    std::uniform_real_distribution<float> u_dist(-2.0f, 3.0f);
    for (size_t e = 0u; e < G; ++e) {
        for (size_t c = 0u; c < K; ++c) {
            cand_ids[e * K + c] = static_cast<int32_t>((e * 7u + c * 3u + 1u) % V);
            unary[e * K + c] = u_dist(rng);
        }
    }

    // 1. Greedy argmax + tie-break test.
    std::vector<int32_t> draft_g(G, -1);
    std::vector<float> probs_g(G * K, -1.0f);
    float exp_acc_g = -1.0f;
    muse_dflash2_candidate_selector_cpu(hp, cand_ids, unary, pred, succ,
                                        /*anchor_id=*/5, G, /*greedy=*/true, 0.0f,
                                        {}, draft_g, probs_g, V, R, K, 1.0f, &exp_acc_g);
    require(exp_acc_g >= 0.0f && exp_acc_g <= static_cast<float>(G),
            "greedy expected_accept in [0, gamma]");
    for (size_t e = 0u; e < G; ++e) {
        float sum = 0.0f;
        int nz = 0;
        bool found = false;
        for (size_t c = 0u; c < K; ++c) {
            const float p = probs_g[e * K + c];
            require(p == 0.0f || p == 1.0f, "greedy prob must be one-hot");
            sum += p;
            if (p > 0.5f) {
                ++nz;
                if (cand_ids[e * K + c] == draft_g[e]) {
                    found = true;
                }
            }
        }
        require_near(sum, 1.0, 1.0e-6, "greedy prob sum == 1");
        require(nz == 1 && found, "greedy draft must match one-hot cand_id");
    }

    // Tie-break: zero codebooks & equal unary -> must pick index 0 (cand_ids[0]).
    std::vector<uint16_t> zero_cb(V * R, 0u);
    std::vector<float> flat_unary(G * K, 1.25f);
    std::vector<int32_t> tie_draft(G, -1);
    muse_dflash2_candidate_selector_cpu(hp, cand_ids, flat_unary, zero_cb, zero_cb,
                                        0, G, true, 0.0f, {}, tie_draft, {}, V, R, K, 1.0f, nullptr);
    for (size_t e = 0u; e < G; ++e) {
        require(tie_draft[e] == cand_ids[e * K + 0u],
                "selector greedy tie-break must pick lower candidate index");
    }

    // 2. Stochastic sampling with temperature + top_p nucleus truncation + uniform draw.
    std::vector<double> u_lo(G, 0.0);
    std::vector<double> u_hi(G, 0.999999);
    std::vector<int32_t> d_lo(G), d_hi(G);
    std::vector<float> p_lo(G * K), p_hi(G * K);
    float ea_lo = -1.0f;
    float ea_hi = -1.0f;
    muse_dflash2_candidate_selector_cpu(hp, cand_ids, unary, pred, succ,
                                        /*anchor_id=*/5, G, /*greedy=*/false, 0.8f,
                                        u_lo, d_lo, p_lo, V, R, K, /*top_p=*/0.55f, &ea_lo);
    muse_dflash2_candidate_selector_cpu(hp, cand_ids, unary, pred, succ,
                                        /*anchor_id=*/5, G, /*greedy=*/false, 0.8f,
                                        u_hi, d_hi, p_hi, V, R, K, /*top_p=*/0.55f, &ea_hi);
    require(ea_lo >= 0.0f && ea_lo <= static_cast<float>(G),
            "stochastic lo expected_accept in [0, gamma]");
    require(ea_hi >= 0.0f && ea_hi <= static_cast<float>(G),
            "stochastic hi expected_accept in [0, gamma]");

    bool any_truncated = false;
    bool any_draw_diff = false;
    for (size_t e = 0u; e < G; ++e) {
        float sum = 0.0f;
        size_t first_nz = K;
        size_t last_nz = 0u;
        size_t zero_cnt = 0u;
        for (size_t c = 0u; c < K; ++c) {
            const float p = p_lo[e * K + c];
            require(p >= 0.0f, "stochastic prob >= 0");
            sum += p;
            if (p > 0.0f) {
                if (first_nz == K) {
                    first_nz = c;
                }
                last_nz = c;
            } else {
                ++zero_cnt;
            }
        }
        require_near(sum, 1.0, 1.0e-5, "stochastic top_p prob sum == 1");
        if (zero_cnt > 0u) {
            any_truncated = true;
        }
        if (e == 0u) {
            require(d_lo[0] == cand_ids[first_nz], "u=0.0 must draw first non-zero candidate");
            require(d_hi[0] == cand_ids[last_nz], "u~1.0 must draw last non-zero candidate");
            if (first_nz != last_nz) {
                any_draw_diff = true;
            }
        }
    }
    require(any_truncated, "top_p=0.55 must truncate at least one tail candidate");
    require(any_draw_diff || d_lo != d_hi, "uniform draw extremes should differ on multi-cand step");

    // Verify expected_accept matches step-0..G-1 running product definition for u_lo.
    double running = 1.0;
    double ref_ea = 0.0;
    for (size_t e = 0u; e < G; ++e) {
        double chosen_p = 0.0;
        for (size_t c = 0u; c < K; ++c) {
            if (cand_ids[e * K + c] == d_lo[e]) {
                chosen_p = static_cast<double>(p_lo[e * K + c]);
                break;
            }
        }
        running *= chosen_p;
        ref_ea += running;
    }
    require_near(ea_lo, ref_ea, 1.0e-5, "expected_accept formula match");

    std::cout << "[PASS] candidate_selector_cpu (ea_g=" << exp_acc_g
              << " ea_s=" << ea_lo << ")\n";
}

void test_synthetic_full_model_cpu() {
    constexpr size_t L = 2u;
    constexpr size_t H = 64u;
    constexpr size_t I = 128u;
    constexpr size_t Q = 8u;
    constexpr size_t KV = 2u;
    constexpr size_t HD = 16u;
    constexpr size_t W = 32u;
    constexpr size_t V = 64u;
    constexpr size_t R = 16u;
    constexpr size_t K = 8u;
    constexpr size_t B = 4u;
    constexpr size_t BS = 8u;

    const auto model = make_small_cpu_model(L, H, I, Q, KV, HD, W, V, R, K, /*is_causal=*/false);
    const size_t feat = model.cfg.target_feature_dim;

    // 1. Two-phase precompute + scatter vs single-seq commit_context_kv_cpu (bit-for-bit!).
    const auto aux_step_major = make_synth_bf16(BS * B * feat, 0.5f, 701u);
    const std::array<int32_t, B> starts = {0, 29, 32, 45}; // includes wrap-around at 29..36, 32..39, 45..52
    const std::array<int32_t, B> ntoks = {5, 0, 8, 3};     // partial, empty, full, partial
    const std::array<int32_t, B> slots = {0, 1, -1, 2};    // lane 2 skipped!

    const auto pre = muse_dflash2_precompute_context_cpu(model, aux_step_major, B, BS, starts);
    std::vector<MuseDFlash2CpuKvCache> two_phase_kvs(3u);
    for (auto& kv : two_phase_kvs) {
        kv.init(model.cfg);
    }
    muse_dflash2_scatter_precomputed_kv_cpu(pre, two_phase_kvs, ntoks, slots, starts);

    // Reference single-sequence commits for active lanes (0 and 3).
    auto extract_lane_aux = [&](size_t b, size_t n_tok) {
        std::vector<uint16_t> seq(n_tok * feat);
        for (size_t t = 0u; t < n_tok; ++t) {
            const uint16_t* src = aux_step_major.data() + (t * B + b) * feat;
            std::copy_n(src, feat, seq.data() + t * feat);
        }
        return seq;
    };

    MuseDFlash2CpuKvCache ref0{};
    ref0.init(model.cfg);
    const auto aux0 = extract_lane_aux(0u, 5u);
    muse_dflash2_commit_context_cpu(model, ref0, aux0, 5u, starts[0]);
    require(two_phase_kvs[0].k_ring == ref0.k_ring, "lane 0 k_ring bit-exact");
    require(two_phase_kvs[0].v_ring == ref0.v_ring, "lane 0 v_ring bit-exact");

    // Lane 1 has num_tokens = 0 => slot 1 must remain all zeros!
    for (const uint16_t v : two_phase_kvs[1].k_ring) {
        require(v == 0u, "slot 1 k_ring must stay untouched");
    }
    for (const uint16_t v : two_phase_kvs[1].v_ring) {
        require(v == 0u, "slot 1 v_ring must stay untouched");
    }

    // Lane 3 has num_tokens = 3, start_pos = 45 (ring slots 13, 14, 15).
    MuseDFlash2CpuKvCache ref3{};
    ref3.init(model.cfg);
    const auto aux3 = extract_lane_aux(3u, 3u);
    muse_dflash2_commit_context_cpu(model, ref3, aux3, 3u, starts[3]);
    require(two_phase_kvs[2].k_ring == ref3.k_ring, "lane 3 (wrap) k_ring bit-exact");
    require(two_phase_kvs[2].v_ring == ref3.v_ring, "lane 3 (wrap) v_ring bit-exact");

    // 2. End-to-end draft_block_cpu greedy & stochastic for block_size = 8 and 16.
    const auto embed = make_synth_nvfp4(V, H, 0.05f, 801u);
    const auto lm_head = make_synth_nvfp4(V, H, 0.05f, 802u);

    for (const size_t blk : {size_t{8}, size_t{16}}) {
        const size_t gamma = blk - 1u;
        const auto res_g = muse_dflash2_draft_block_cpu(
            model, two_phase_kvs[0], embed, &lm_head, /*anchor=*/7, /*prefix_len=*/5, blk,
            /*kv_valid_start=*/0, /*greedy=*/true);
        require(res_g.final_hidden.size() == blk * H, "final_hidden size");
        require(res_g.draft_tokens.size() == gamma, "draft_tokens size");
        require(res_g.cand_ids.size() == gamma * K, "cand_ids size");
        require(res_g.draft_probs.size() == gamma * K, "draft_probs size");

        for (const uint16_t hbits : res_g.final_hidden) {
            require(std::isfinite(muse_df_bf16_bits_to_f32(hbits)), "final_hidden finite");
        }
        for (size_t e = 0u; e < gamma; ++e) {
            const int32_t tok = res_g.draft_tokens[e];
            require(tok >= 0 && static_cast<size_t>(tok) < V, "draft token in [0, V)");
            bool in_cands = false;
            float psum = 0.0f;
            for (size_t c = 0u; c < K; ++c) {
                if (res_g.cand_ids[e * K + c] == tok) {
                    in_cands = true;
                }
                psum += res_g.draft_probs[e * K + c];
            }
            require(in_cands, "draft token must be in cand_ids");
            require_near(psum, 1.0, 1.0e-5, "draft_probs sum == 1 (greedy)");
        }

        // Nullable lm_head skips lm_head/selector but produces bit-identical final_hidden.
        const auto res_no_lm = muse_dflash2_draft_block_cpu(
            model, two_phase_kvs[0], embed, nullptr, /*anchor=*/7, /*prefix_len=*/5, blk);
        require(res_no_lm.final_hidden == res_g.final_hidden,
                "null lm_head must produce identical final_hidden");
        require(res_no_lm.draft_tokens.empty(), "null lm_head must skip draft_tokens");

        // Stochastic end-to-end.
        std::vector<double> uniforms(gamma, 0.37);
        const auto res_s = muse_dflash2_draft_block_cpu(
            model, two_phase_kvs[2], embed, &lm_head, /*anchor=*/11, /*prefix_len=*/48, blk,
            /*kv_valid_start=*/20, /*greedy=*/false, /*temperature=*/0.9f, uniforms, /*top_p=*/0.9f);
        for (size_t e = 0u; e < gamma; ++e) {
            const int32_t tok = res_s.draft_tokens[e];
            require(tok >= 0 && static_cast<size_t>(tok) < V, "stochastic draft token in [0, V)");
            bool in_cands = false;
            float psum = 0.0f;
            for (size_t c = 0u; c < K; ++c) {
                if (res_s.cand_ids[e * K + c] == tok) {
                    in_cands = true;
                }
                require(res_s.draft_probs[e * K + c] >= 0.0f, "stochastic prob >= 0");
                psum += res_s.draft_probs[e * K + c];
            }
            require(in_cands, "stochastic draft token in cand_ids");
            require_near(psum, 1.0, 1.0e-5, "draft_probs sum == 1 (stochastic)");
        }
    }

    // Causal vs bidirectional model produces distinct final_hidden.
    auto model_causal = model;
    model_causal.cfg.is_causal = true;
    const auto res_bi = muse_dflash2_draft_block_cpu(
        model, two_phase_kvs[0], embed, nullptr, 7, 5, 16u);
    const auto res_ca = muse_dflash2_draft_block_cpu(
        model_causal, two_phase_kvs[0], embed, nullptr, 7, 5, 16u);
    require(res_bi.final_hidden != res_ca.final_hidden,
            "is_causal=false and true must produce distinct final_hidden");

    std::cout << "[PASS] synthetic_full_model_cpu\n";
}

bool has_safetensors_checkpoint(const std::filesystem::path& model_dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(model_dir, ec)) {
        return false;
    }
    if (std::filesystem::is_regular_file(model_dir / "model.safetensors.index.json", ec) ||
        std::filesystem::is_regular_file(model_dir / "model.safetensors", ec)) {
        return true;
    }
    for (const auto& entry : std::filesystem::directory_iterator(model_dir, ec)) {
        if (ec) {
            break;
        }
        if (entry.is_regular_file(ec) && entry.path().extension() == ".safetensors") {
            return true;
        }
    }
    return false;
}

void test_live_checkpoint_validation(const std::filesystem::path& model_dir) {
    if (model_dir.empty() || !has_safetensors_checkpoint(model_dir)) {
        throw q4::test::TestSkip(
            model_dir.empty() ? "Q4_MUSE_DFLASH2_MODEL_DIR unset"
                              : "model directory or safetensors absent: " + model_dir.string());
    }
    const auto dir = SafetensorsDirectory::open(model_dir);
    const auto rep = validate_muse_dflash2_checkpoint(dir);
    require(rep.checked_tensors == 153u,
            "expected 153 checked tensors, got " + std::to_string(rep.checked_tensors));
    require(rep.total_text_bytes() > 0u, "total_text_bytes must be > 0");
    std::cout << "[PASS] live_checkpoint_validation"
              << " (checked_tensors=" << rep.checked_tensors
              << " nvfp4_bytes=" << rep.nvfp4_data_bytes
              << " fp8_scale_bytes=" << rep.fp8_scale_bytes
              << " bf16_bytes=" << rep.bf16_bytes
              << " fp32_meta_bytes=" << rep.fp32_meta_bytes << ")\n";
}

} // namespace

int main(int argc, char** argv) {
    const auto pos_args = q4::test::collect_positional_args(argc, argv);
    std::filesystem::path model_dir;
    if (!pos_args.empty() && !pos_args[0].empty()) {
        model_dir = pos_args[0];
    } else if (const char* env_dir = std::getenv("Q4_MUSE_DFLASH2_MODEL_DIR");
               env_dir != nullptr && env_dir[0] != '\0') {
        model_dir = env_dir;
    }

    q4::test::TestRunner runner("engine_muse_dflash2_test", argc, argv);
    runner.add("constants_and_budgets", test_constants_and_budgets);
    runner.add("nvfp4_ops_cpu", test_nvfp4_ops_cpu);
    runner.add("rms_norm_rope_and_conv_cpu", test_rms_norm_rope_and_conv_cpu);
    runner.add("sliding_gqa_cpu", test_sliding_gqa_cpu);
    runner.add("candidate_selector_cpu", test_candidate_selector_cpu);
    runner.add("synthetic_full_model_cpu", test_synthetic_full_model_cpu);
    runner.add("live_checkpoint_validation", [&]() {
        test_live_checkpoint_validation(model_dir);
    });
    return runner.run_all();
}
