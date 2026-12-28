// CPU-only unit tests for q4::engine MoE math, quantization, bucketing, and layout.
// Run with CUDA_VISIBLE_DEVICES='' (never touches GPU).
#include "engine/models/qwen4/moe.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <set>
#include <vector>

namespace {

using namespace q4::engine;

int g_checks = 0;

void require(bool cond, const char* msg, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
        std::exit(1);
    }
}

#define CHECK(cond) require((cond), #cond, __LINE__)

void test_config_and_layout() {
    CHECK(MoeConfig::kNumLayers == 40);
    CHECK(MoeConfig::kNumExperts == 256);
    CHECK(MoeConfig::kTopK == 8);
    CHECK(MoeConfig::kHiddenSize == 2048);
    CHECK(MoeConfig::kIntermediateSize == 512);
    CHECK(MoeConfig::kBlockSize == 128);

    CHECK(MoeConfig::kDecodeThreshold == 16);
    CHECK(MoeConfig::kSmallMTile8 == 8);
    CHECK(MoeConfig::kSmallMTile8Threshold == 16);
    CHECK(moe_choose_path(1) == MoePath::Decode);
    CHECK(moe_choose_path(2) == MoePath::Decode);
    CHECK(moe_choose_path(4) == MoePath::Decode);
    CHECK(moe_choose_path(6) == MoePath::Decode);
    CHECK(moe_choose_path(8) == MoePath::Decode);
    CHECK(moe_choose_path(9) == MoePath::Decode);
    CHECK(moe_choose_path(12) == MoePath::Decode);
    CHECK(moe_choose_path(16) == MoePath::Decode);
    CHECK(moe_choose_path(17) == MoePath::Prefill);
    CHECK(moe_choose_path(32) == MoePath::Prefill);
    CHECK(moe_choose_path(8192) == MoePath::Prefill);
    for (int m : {1, 4, 8, 9, 12, 16, 32}) {
        CHECK(moe_max_tiles(m, MoeConfig::kSmallMTile8) == moe_max_tiles(m, MoeConfig::kDefaultTileM));
    }

    for (int max_m : {1, 8, 9, 12, 16, 17, 32, 64, 512, 8192}) {
        const auto l = moe_workspace_plan(max_m);
        CHECK(l.max_m == max_m);
        CHECK(l.max_assignments == max_m * 8);
        CHECK(l.max_tiles == moe_max_tiles(max_m));
        CHECK((l.router_scores_off % 256) == 0);
        CHECK((l.top_ids_off % 256) == 0);
        CHECK((l.top_weights_off % 256) == 0);
        CHECK((l.a1_q_off % 256) == 0);
        CHECK((l.a1_scales_off % 256) == 0);
        CHECK((l.a2_q_off % 256) == 0);
        CHECK((l.a2_scales_off % 256) == 0);
        CHECK((l.tiles_off % 256) == 0);
        CHECK((l.down_sorted_off % 256) == 0);
        CHECK((l.total_bytes % 256) == 0);
        CHECK(l.total_bytes > l.shared_act_off);
        // MoeDedupEntry[128] fits in ws.expert_counts + ws.expert_offsets.
        const size_t dedup_region_bytes =
            (l.expert_cursors_off - l.expert_counts_off);
        CHECK(dedup_region_bytes >=
              size_t(MoeConfig::kDecodeThreshold) * MoeConfig::kTopK * sizeof(MoeDedupEntry));
        // Verification uses two 16-row router tables and FP32 down projections.
        CHECK(l.tiles_off - l.num_tiles_off >= 2 * sizeof(int32_t));
        CHECK(l.top_ids_off - l.router_scores_off >= size_t(std::min(max_m, MoeConfig::kVerifyRows)) *
              MoeConfig::kTopK * sizeof(MoeDedupEntry));
        const size_t down_bytes = l.shared_up_off - l.down_sorted_off;
        const size_t need_fp32 =
            size_t(std::min(max_m, MoeConfig::kVerifyRows)) * MoeConfig::kTopK *
            MoeConfig::kHiddenSize * sizeof(float);
        CHECK(down_bytes >= need_fp32);
    }

    bool threw = false;
    try { (void)moe_workspace_plan(0); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { (void)moe_workspace_plan(8193); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

void test_e4m3fn_codec() {
    // Special points.
    CHECK(e4m3fn_decode_host(0x00) == 0.0f);
    CHECK(std::signbit(e4m3fn_decode_host(0x80)));
    CHECK(e4m3fn_decode_host(0x7E) == 448.0f);
    CHECK(e4m3fn_decode_host(0xFE) == -448.0f);
    CHECK(std::isnan(e4m3fn_decode_host(0x7F)));
    CHECK(std::isnan(e4m3fn_decode_host(0xFF)));
    CHECK(e4m3fn_decode_host(0x01) == std::ldexp(1.0f, -9));
    CHECK(e4m3fn_decode_host(0x08) == std::ldexp(1.0f, -6));
    CHECK(e4m3fn_decode_host(0x38) == 1.0f);  // 2^(7-7)

    // Round-trip every finite E4M3FN code (0..126 and 128..254).
    for (int code = 0; code < 256; ++code) {
        if ((code & 0x7F) == 0x7F) continue;  // skip NaN
        const float v = e4m3fn_decode_host(static_cast<uint8_t>(code));
        const uint8_t re = e4m3fn_encode_host(v);
        CHECK(re == static_cast<uint8_t>(code));
    }

    // Saturation: never emits NaN (0x7F / 0xFF).
    CHECK(e4m3fn_encode_host(1000.0f) == 0x7E);
    CHECK(e4m3fn_encode_host(-1000.0f) == 0xFE);
    CHECK(e4m3fn_encode_host(std::numeric_limits<float>::infinity()) == 0x7E);
    CHECK(e4m3fn_encode_host(-std::numeric_limits<float>::infinity()) == 0xFE);

    // Ties-to-even midpoint check: between 1.0 (0x38, even) and 1.125 (0x39, odd) -> 1.0.
    CHECK(e4m3fn_encode_host(1.0625f) == 0x38);
    // Between 1.125 (0x39, odd) and 1.25 (0x3A, even) -> 1.25.
    CHECK(e4m3fn_encode_host(1.1875f) == 0x3A);
}

void test_router_topk_renorm() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    constexpr int M = 16;
    std::vector<float> scores(M * 256);
    for (auto& v : scores) v = dist(rng);

    // Row 0: force an exact tie across 12 experts; lower IDs must win deterministically.
    std::fill(scores.begin(), scores.begin() + 256, -10.0f);
    for (int e : {5, 2, 100, 7, 1, 200, 3, 9, 4, 8, 6, 0}) {
        scores[e] = 4.25f;
    }

    // Row 1: large magnitude shift to test softmax numerical stability.
    for (int e = 0; e < 256; ++e) scores[256 + e] = 1000.0f + float(e) * 0.1f;

    std::vector<int32_t> ids(M * 8);
    std::vector<float> weights(M * 8);
    std::vector<float> margins(M);
    router_topk_host(scores.data(), M, ids.data(), weights.data(), margins.data());

    // Check row 0 exact tie-breaking (experts 0..7 in order, equal weights 1/8, margin 0).
    for (int r = 0; r < 8; ++r) {
        CHECK(ids[r] == r);
        CHECK(std::fabs(weights[r] - 0.125f) < 1e-6f);
    }
    CHECK(margins[0] == 0.0f);

    // Check row 1 picks 255..248 and stays finite & normalized.
    for (int r = 0; r < 8; ++r) {
        CHECK(ids[8 + r] == 255 - r);
        CHECK(std::isfinite(weights[8 + r]) && weights[8 + r] > 0.0f);
    }
    CHECK(std::fabs(margins[1] - 0.1f) < 1e-3f);

    // All rows: distinct valid IDs, descending score order, weights sum to 1.
    for (int m = 0; m < M; ++m) {
        std::set<int32_t> seen;
        float sum = 0.0f;
        for (int r = 0; r < 8; ++r) {
            const int32_t id = ids[m * 8 + r];
            CHECK(id >= 0 && id < 256);
            CHECK(seen.insert(id).second);
            CHECK(weights[m * 8 + r] >= 0.0f && std::isfinite(weights[m * 8 + r]));
            if (r > 0) {
                CHECK(scores[m * 256 + ids[m * 8 + r - 1]] >= scores[m * 256 + id]);
            }
            sum += weights[m * 8 + r];
        }
        CHECK(std::fabs(sum - 1.0f) < 1e-6f);
        CHECK(margins[m] >= 0.0f);
    }
}

void test_quant_dequant_fp8_128() {
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 1.5f);
    constexpr int M = 6;
    constexpr int K = 2048;
    std::vector<float> x(M * K);
    for (auto& v : x) v = dist(rng);
    // Zero block to verify floor handling (never div-by-zero / NaN).
    std::fill(x.begin(), x.begin() + 128, 0.0f);
    // Extreme outlier block to verify saturation stays finite.
    x[128] = 1e4f;
    x[129] = -1e4f;

    for (QuantMode mode : {QuantMode::Fused, QuantMode::Separate}) {
        std::vector<uint8_t> q(M * K);
        std::vector<float> s(M * (K / 128));
        std::vector<float> dq(M * K);
        quantize_fp8_128_host(x.data(), M, K, q.data(), s.data(), mode);
        dequantize_fp8_128_host(q.data(), s.data(), M, K, dq.data());

        for (float sc : s) CHECK(std::isfinite(sc) && sc > 0.0f);
        for (uint8_t code : q) CHECK((code & 0x7F) != 0x7F);  // no NaN codes
        CHECK(s[0] == MoeConfig::kQuantFloorInput / MoeConfig::kE4M3Max ||
              std::fabs(s[0] - MoeConfig::kQuantFloorInput / MoeConfig::kE4M3Max) < 1e-18f);

        // Outlier block decodes back close to +/- 1e4.
        CHECK(std::fabs(dq[128] - 1e4f) < 1e-2f);
        CHECK(std::fabs(dq[129] + 1e4f) < 1e-2f);

        // Check relative accuracy on random blocks (E4M3FN has 3 mantissa bits -> max ~6.25% step).
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (size_t i = 256; i < x.size(); ++i) {
            const double err = dq[i] - x[i];
            sum_sq_err += err * err;
            sum_sq_ref += double(x[i]) * double(x[i]);
        }
        const double rel_l2 = std::sqrt(sum_sq_err / sum_sq_ref);
        CHECK(rel_l2 < 0.05);
    }
}

void test_silu_mul_and_fused_quant() {
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    constexpr int M = 4;
    constexpr int I = 512;
    std::vector<float> gu_f32(M * 2 * I);
    std::vector<uint16_t> gu_bf16(M * 2 * I);
    for (size_t i = 0; i < gu_f32.size(); ++i) {
        gu_f32[i] = round_bf16_host(dist(rng));
        gu_bf16[i] = f32_to_bf16_rn_host(gu_f32[i]);
    }
    // Zero row to verify hidden floor = 1 / (448 * 512).
    std::fill(gu_f32.begin(), gu_f32.begin() + 2 * I, 0.0f);
    std::fill(gu_bf16.begin(), gu_bf16.begin() + 2 * I, uint16_t(0));

    std::vector<uint16_t> out_bf16(M * I);
    silu_and_mul_bf16_host(gu_bf16.data(), M, I, out_bf16.data());
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < I; ++i) {
            const float g = gu_f32[m * 2 * I + i];
            const float u = gu_f32[m * 2 * I + I + i];
            const float exp_v = round_bf16_host(round_bf16_host(g / (1.0f + std::exp(-g))) * u);
            CHECK(bf16_to_f32_host(out_bf16[m * I + i]) == exp_v);
        }
    }

    std::vector<uint8_t> q(M * I);
    std::vector<float> s(M * (I / 128));
    silu_and_mul_quant_fp8_128_host(gu_f32.data(), M, I, q.data(), s.data(), QuantMode::Fused);
    for (int g = 0; g < 4; ++g) {
        CHECK(s[g] == MoeConfig::kQuantFloorHidden);
    }
    for (uint8_t code : q) CHECK((code & 0x7F) != 0x7F);
    std::vector<float> dq(M * I);
    dequantize_fp8_128_host(q.data(), s.data(), M, I, dq.data());
    double err2 = 0.0, ref2 = 0.0;
    for (int m = 1; m < M; ++m) {
        for (int i = 0; i < I; ++i) {
            const float ref = bf16_to_f32_host(out_bf16[m * I + i]);
            const double d = dq[m * I + i] - ref;
            err2 += d * d;
            ref2 += double(ref) * double(ref);
        }
    }
    CHECK(std::sqrt(err2 / ref2) < 0.05);
}

void test_bucketing_and_weighted_reduce() {
    std::mt19937 rng(99);
    std::uniform_int_distribution<int> exp_dist(0, 255);
    std::uniform_real_distribution<float> w_dist(0.0f, 1.0f);

    for (int M : {1, 8, 9, 37, 256}) {
        std::vector<int32_t> top_ids(M * 8);
        std::vector<float> top_weights(M * 8);
        for (int m = 0; m < M; ++m) {
            std::set<int32_t> used;
            float sum = 0.0f;
            for (int r = 0; r < 8; ++r) {
                int e;
                do { e = exp_dist(rng); } while (!used.insert(e).second);
                top_ids[m * 8 + r] = e;
                const float w = w_dist(rng);
                top_weights[m * 8 + r] = w;
                sum += w;
            }
            for (int r = 0; r < 8; ++r) top_weights[m * 8 + r] /= sum;
        }

        std::vector<int32_t> counts, offsets, sorted_tok, inv_map;
        std::vector<MoeTile> tiles;
        bucket_experts_host(top_ids.data(), M, MoeConfig::kDefaultTileM,
                            counts, offsets, sorted_tok, inv_map, tiles);

        // Invariant checks: exact partition, tile bound, bijection.
        CHECK(offsets.back() == M * 8);
        CHECK(int(tiles.size()) <= moe_max_tiles(M, MoeConfig::kDefaultTileM));
        int tile_sum = 0;
        for (const auto& t : tiles) {
            CHECK(t.expert_id >= 0 && t.expert_id < 256);
            CHECK(t.count >= 1 && t.count <= MoeConfig::kDefaultTileM);
            CHECK(t.start >= offsets[t.expert_id]);
            CHECK(t.start + t.count <= offsets[t.expert_id + 1]);
            tile_sum += t.count;
        }
        CHECK(tile_sum == M * 8);

        std::vector<int> seen(M * 8, 0);
        for (int p = 0; p < M * 8; ++p) {
            const int dst = inv_map[p];
            CHECK(dst >= 0 && dst < M * 8);
            CHECK(++seen[dst] == 1);
            CHECK(sorted_tok[dst] == p / 8);
            const int e = top_ids[p];
            CHECK(dst >= offsets[e] && dst < offsets[e + 1]);
        }

        // Weighted unpermute-reduce exactness vs direct unsorted reduction.
        constexpr int H = 64;
        std::vector<float> expert_out_unsorted(M * 8 * H);
        std::vector<float> expert_out_sorted(M * 8 * H);
        std::normal_distribution<float> val_dist(0.0f, 1.0f);
        for (int p = 0; p < M * 8; ++p) {
            for (int c = 0; c < H; ++c) {
                const float v = val_dist(rng);
                expert_out_unsorted[p * H + c] = v;
                expert_out_sorted[inv_map[p] * H + c] = v * top_weights[p];
            }
        }
        std::vector<uint16_t> out_bf16(M * H);
        std::vector<float> out_f32(M * H);
        weighted_unpermute_reduce_host(expert_out_sorted.data(), inv_map.data(), top_weights.data(),
                                       M, H, /*pre_weighted=*/true, out_bf16.data(), out_f32.data());
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < H; ++c) {
                float ref = 0.0f;
                for (int r = 0; r < 8; ++r) {
                    const int p = m * 8 + r;
                    ref += expert_out_unsorted[p * H + c] * top_weights[p];
                }
                CHECK(std::fabs(out_f32[m * H + c] - ref) < 1e-6f);
                CHECK(out_bf16[m * H + c] == f32_to_bf16_rn_host(ref));
            }
        }
    }
}

void test_quad_weight_transpose_math() {
    // Verify the exact 4-lane xor-butterfly transpose used by load_quad_weight_cs:
    // Input:  lane q owns words [4q+0, 4q+1, 4q+2, 4q+3] (16B uint4 load).
    // Output: lane q owns words [q+0, q+4, q+8, q+12] (m16n8k32 A layout for 2 MMA steps).
    uint32_t lane[4][4];
    for (int q = 0; q < 4; ++q) {
        for (int c = 0; c < 4; ++c) {
            lane[q][c] = uint32_t(q * 4 + c);
        }
    }
    // Step 1: xor 1 butterfly.
    uint32_t next[4][4];
    for (int q = 0; q < 4; ++q) {
        const bool odd = (q & 1) != 0;
        const int peer = q ^ 1;
        next[q][0] = odd ? lane[peer][1] : lane[q][0];
        next[q][1] = odd ? lane[q][1] : lane[peer][0];
        next[q][2] = odd ? lane[peer][3] : lane[q][2];
        next[q][3] = odd ? lane[q][3] : lane[peer][2];
    }
    // Step 2: xor 2 butterfly.
    uint32_t out[4][4];
    for (int q = 0; q < 4; ++q) {
        const bool hi = (q & 2) != 0;
        const int peer = q ^ 2;
        out[q][0] = hi ? next[peer][2] : next[q][0];
        out[q][2] = hi ? next[q][2] : next[peer][0];
        out[q][1] = hi ? next[peer][3] : next[q][1];
        out[q][3] = hi ? next[q][3] : next[peer][1];
    }
    for (int q = 0; q < 4; ++q) {
        CHECK(out[q][0] == uint32_t(q + 0));
        CHECK(out[q][1] == uint32_t(q + 4));
        CHECK(out[q][2] == uint32_t(q + 8));
        CHECK(out[q][3] == uint32_t(q + 12));
    }
}

void test_soa_expert_layout() {
    // Verify exact alignment and sizes matching EngineWeights::layer_experts():
    //   w13:           [256, 1024, 2048] F8_E4M3 (536,870,912 B/layer)
    //   w13_scale_inv: [256, 8, 16]      F32     (131,072 B/layer)
    //   w2:            [256, 2048, 512]  F8_E4M3 (268,435,456 B/layer)
    //   w2_scale_inv:  [256, 16, 4]      F32     (65,536 B/layer)
    CHECK(MoeExpertSoaLayout::kW13ExpertBytes == size_t(1024) * 2048);
    CHECK(MoeExpertSoaLayout::kW13GateOffsetBytes == 0);
    CHECK(MoeExpertSoaLayout::kW13UpOffsetBytes == size_t(512) * 2048);
    CHECK(MoeExpertSoaLayout::kW13ScaleExpertElems == size_t(8) * 16);
    CHECK(MoeExpertSoaLayout::kW13GateScaleOffsetElems == 0);
    CHECK(MoeExpertSoaLayout::kW13UpScaleOffsetElems == size_t(4) * 16);
    CHECK(MoeExpertSoaLayout::kW2ExpertBytes == size_t(2048) * 512);
    CHECK(MoeExpertSoaLayout::kW2ScaleExpertElems == size_t(16) * 4);

    // 256B alignment guarantees 16B uint4 alignment for every expert, gate/up, and scale block.
    CHECK((MoeExpertSoaLayout::kW13ExpertBytes % 256) == 0);
    CHECK((MoeExpertSoaLayout::kW13UpOffsetBytes % 256) == 0);
    CHECK(((MoeExpertSoaLayout::kW13ScaleExpertElems * sizeof(float)) % 256) == 0);
    CHECK(((MoeExpertSoaLayout::kW13UpScaleOffsetElems * sizeof(float)) % 256) == 0);
    CHECK((MoeExpertSoaLayout::kW2ExpertBytes % 256) == 0);
    CHECK(((MoeExpertSoaLayout::kW2ScaleExpertElems * sizeof(float)) % 256) == 0);

    // Total layer routed expert bytes across 40 layers match EngineWeights budget.
    const size_t w_per_layer = size_t(MoeConfig::kNumExperts) *
                               (MoeExpertSoaLayout::kW13ExpertBytes + MoeExpertSoaLayout::kW2ExpertBytes);
    const size_t s_per_layer = size_t(MoeConfig::kNumExperts) *
                               (MoeExpertSoaLayout::kW13ScaleExpertElems + MoeExpertSoaLayout::kW2ScaleExpertElems) *
                               sizeof(float);
    CHECK(w_per_layer * MoeConfig::kNumLayers == 32212254720ULL);
    CHECK(s_per_layer * MoeConfig::kNumLayers == 7864320ULL);
}

void test_block_linear_fp8() {
    // Exact synthetic check matching fp8_roof.cu convention:
    // E4M3 0x38 = 1.0, a_scale = 0.25, w_scale = 0.5 -> dot = 128, per block = 16.0.
    constexpr int M = 2, K = 512, N = 256;
    std::vector<uint8_t> a_q(M * K, 0x38);
    std::vector<uint8_t> w_q(N * K, 0x38);
    std::vector<float> a_s(M * (K / 128), 0.25f);
    std::vector<float> w_s((N / 128) * (K / 128), 0.5f);
    // Give second K block distinct scale so skipped scaling is caught.
    for (int m = 0; m < M; ++m) a_s[m * 4 + 1] = 1.0f;
    w_s[1 * 4 + 0] = 0.25f;

    std::vector<float> out(M * N);
    block_linear_fp8_host(a_q.data(), a_s.data(), M, K, w_q.data(), w_s.data(), N, out.data());

    for (int m = 0; m < M; ++m) {
        // Output cols [0..127]: block0=128*0.25*0.5=16, block1=128*1*0.5=64, block2=16, block3=16 -> 112.
        CHECK(out[m * N + 0] == 112.0f);
        CHECK(out[m * N + 127] == 112.0f);
        // Output cols [128..255]: block0=128*0.25*0.25=8, block1=64, block2=16, block3=16 -> 104.
        CHECK(out[m * N + 128] == 104.0f);
        CHECK(out[m * N + 255] == 104.0f);
    }
}

void test_low_occupancy_tile_split() {
    // 1. Exact moe_max_tiles bounds (crossover between assignments and worst-case padded tiles).
    CHECK(moe_max_tiles(1) == 8);
    CHECK(moe_max_tiles(16) == 128);
    CHECK(moe_max_tiles(32) == 256);
    CHECK(moe_max_tiles(34) == 257);   // (34*8 + 256*15) / 16 = 4112 / 16 = 257 < 272
    CHECK(moe_max_tiles(64) == 272);   // (64*8 + 256*15) / 16 = 4352 / 16 = 272
    CHECK(moe_max_tiles(256) == 368);  // (256*8 + 256*15) / 16 = 5888 / 16 = 368
    CHECK(moe_max_tiles(512) == 496);  // (512*8 + 256*15) / 16 = 7936 / 16 = 496
    CHECK(moe_max_tiles(8192) == 4336);

    // 2. Construct deterministic routing hitting exact tile.count boundary values:
    //    expert 0 ->  1 (half)
    //    expert 1 ->  7 (half)
    //    expert 2 ->  8 (half upper boundary)
    //    expert 3 ->  9 (full lower boundary)
    //    expert 4 -> 16 (full)
    //    expert 5 -> 24 (tiles: 16 full + 8 half)
    //    expert 6 -> 25 (tiles: 16 full + 9 full)
    //    Total = 90 assignments; pad with experts 7..12 to reach M*8 = 128 (M = 16).
    constexpr int M = 16;
    constexpr int kTotal = M * MoeConfig::kTopK;
    const std::vector<std::pair<int, int>> spec = {
        {0, 1}, {1, 7}, {2, 8}, {3, 9}, {4, 16}, {5, 24}, {6, 25},
        {7, 8}, {8, 8}, {9, 8}, {10, 6}, {11, 5}, {12, 3},
    };
    int assigned = 0;
    std::vector<int32_t> top_ids(kTotal);
    for (const auto& [e, cnt] : spec) {
        for (int i = 0; i < cnt; ++i) {
            top_ids[assigned++] = e;
        }
    }
    CHECK(assigned == kTotal);

    std::vector<int32_t> counts, offsets, sorted_tok, inv_map;
    std::vector<MoeTile> tiles;
    bucket_experts_host(top_ids.data(), M, MoeConfig::kDefaultTileM,
                        counts, offsets, sorted_tok, inv_map, tiles);
    CHECK(int(tiles.size()) <= moe_max_tiles(M, MoeConfig::kDefaultTileM));

    int half_tiles = 0;
    int full_tiles = 0;
    bool saw_1 = false, saw_7 = false, saw_8 = false, saw_9 = false, saw_16 = false;
    for (const auto& t : tiles) {
        if (t.count <= 8) {
            ++half_tiles;
        } else {
            ++full_tiles;
        }
        saw_1 |= (t.count == 1);
        saw_7 |= (t.count == 7);
        saw_8 |= (t.count == 8);
        saw_9 |= (t.count == 9);
        saw_16 |= (t.count == 16);
    }
    CHECK(saw_1 && saw_7 && saw_8 && saw_9 && saw_16);
    CHECK(half_tiles == 10);  // e0(1), e1(7), e2(8), e5_t1(8), e7..e12(8,8,8,6,5,3)
    CHECK(full_tiles == 5);   // e3(9), e4(16), e5_t0(16), e6_t0(16), e6_t1(9)

    // 3. Verify tile-by-tile h=0 (count <= 8) vs h={0,1} (count > 8) grouped FP8 math
    //    matches the unbucketed direct reference bit-for-bit on a reduced hidden size.
    constexpr int K = 256;
    constexpr int N = 128;
    constexpr int kBlocks = K / MoeConfig::kBlockSize;
    std::mt19937 rng(2026);
    std::normal_distribution<float> val_dist(0.0f, 1.0f);
    std::vector<float> a1_f32(M * K);
    for (auto& v : a1_f32) v = val_dist(rng);
    std::vector<uint8_t> a1_q(M * K);
    std::vector<float> a1_scales(M * kBlocks);
    quantize_fp8_128_host(a1_f32.data(), M, K, a1_q.data(), a1_scales.data(), QuantMode::Fused);

    constexpr int kUsedExperts = 13;
    std::vector<uint8_t> w_q(kUsedExperts * N * K);
    std::vector<float> w_s(kUsedExperts * (N / MoeConfig::kBlockSize) * kBlocks);
    std::uniform_real_distribution<float> w_dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> s_dist(0.01f, 0.25f);
    for (auto& q : w_q) q = e4m3fn_encode_host(w_dist(rng));
    for (auto& s : w_s) s = s_dist(rng);

    std::vector<float> ref_sorted(kTotal * N, 0.0f);
    for (int dst = 0; dst < kTotal; ++dst) {
        const int tok = sorted_tok[dst];
        int e = -1;
        for (int cand = 0; cand < kUsedExperts; ++cand) {
            if (dst >= offsets[cand] && dst < offsets[cand + 1]) {
                e = cand;
                break;
            }
        }
        CHECK(e >= 0);
        block_linear_fp8_host(
            a1_q.data() + size_t(tok) * K,
            a1_scales.data() + size_t(tok) * kBlocks,
            1, K,
            w_q.data() + size_t(e) * N * K,
            w_s.data() + size_t(e) * (N / MoeConfig::kBlockSize) * kBlocks,
            N,
            ref_sorted.data() + size_t(dst) * N);
    }

    // Simulate kernel split: half-tile processes cols 0..7 only (h=0); full-tile processes 0..15 (h=0,1).
    std::vector<float> tile_sorted(kTotal * N, -12345.0f);
    for (const auto& t : tiles) {
        const int max_h = (t.count <= 8) ? 1 : 2;
        int covered = 0;
        for (int h = 0; h < max_h; ++h) {
            for (int c = 0; c < 8; ++c) {
                const int col = h * 8 + c;
                if (col < t.count) {
                    const int dst = t.start + col;
                    const int tok = sorted_tok[dst];
                    block_linear_fp8_host(
                        a1_q.data() + size_t(tok) * K,
                        a1_scales.data() + size_t(tok) * kBlocks,
                        1, K,
                        w_q.data() + size_t(t.expert_id) * N * K,
                        w_s.data() + size_t(t.expert_id) * (N / MoeConfig::kBlockSize) * kBlocks,
                        N,
                        tile_sorted.data() + size_t(dst) * N);
                    ++covered;
                }
            }
        }
        CHECK(covered == t.count);
    }

    for (size_t i = 0; i < ref_sorted.size(); ++i) {
        CHECK(tile_sorted[i] == ref_sorted[i]);
    }
}

void test_prefill_tile32_compat_and_bucketing() {
    CHECK(MoeConfig::kPrefillTileM == 32);
    CHECK(MoeConfig::kPrefillTile32Threshold == 256);

    // moe_max_tiles(m, 32) <= moe_max_tiles(m, 16) for all tested sizes.
    for (int m : {1, 8, 9, 16, 31, 32, 33, 64, 128, 255, 256, 512, 1024, 2048, 4096, 8192}) {
        const int t16 = moe_max_tiles(m, MoeConfig::kDefaultTileM);
        const int t32 = moe_max_tiles(m, MoeConfig::kPrefillTileM);
        CHECK(t32 >= 1);
        CHECK(t32 <= t16);

        // Workspace planned with default tile_m=16 always accommodates tile_m=32.
        const auto ws16 = moe_workspace_plan(m);
        CHECK(ws16.tile_m == MoeConfig::kDefaultTileM);
        CHECK(t32 <= ws16.max_tiles);

        // Explicit tile_m=32 workspace plan is valid and 256B aligned.
        const auto ws32 = moe_workspace_plan(m, MoeConfig::kPrefillTileM);
        CHECK(ws32.tile_m == MoeConfig::kPrefillTileM);
        CHECK(ws32.max_tiles == t32);
        CHECK(ws32.max_tiles <= ws16.max_tiles);
        CHECK((ws32.tiles_off % 256) == 0);
        CHECK((ws32.total_bytes % 256) == 0);
        CHECK(ws32.total_bytes <= ws16.total_bytes);
    }

    // Exact tile-32 boundary check values.
    CHECK(moe_max_tiles(256, 32) == 312);   // (256*8 + 256*31) / 32 = 9984 / 32 = 312
    CHECK(moe_max_tiles(512, 32) == 376);   // (512*8 + 256*31) / 32 = 12032 / 32 = 376
    CHECK(moe_max_tiles(4096, 32) == 1272); // (4096*8 + 256*31) / 32 = 40704 / 32 = 1272
    CHECK(moe_max_tiles(8192, 32) == 2296); // (8192*8 + 256*31) / 32 = 73472 / 32 = 2296

    // Exact tile-32 bucketing coverage across boundary counts:
    // 1, 15, 16, 17, 31, 32, 33 (32+1), 48 (32+16), 49 (32+17), 64 (32+32), 65 (32+32+1).
    // Plus synthetic padding so total assignments is a multiple of 8 (M * 8).
    const std::vector<std::pair<int, int>> spec = {
        {0, 1}, {1, 15}, {2, 16}, {3, 17}, {4, 31}, {5, 32},
        {6, 33}, {7, 48}, {8, 49}, {9, 64}, {10, 65},
    };
    int assigned = 0;
    for (const auto& [e, cnt] : spec) assigned += cnt;
    const int pad = (8 - (assigned % 8)) % 8;  // assigned=371 -> pad=5 -> 376 (M=47)
    const int M = (assigned + pad) / MoeConfig::kTopK;
    const int kTotal = M * MoeConfig::kTopK;

    std::vector<int32_t> top_ids(kTotal);
    int idx = 0;
    for (const auto& [e, cnt] : spec) {
        for (int i = 0; i < cnt; ++i) top_ids[idx++] = e;
    }
    for (int i = 0; i < pad; ++i) top_ids[idx++] = 11;
    CHECK(idx == kTotal);

    std::vector<int32_t> counts, offsets, sorted_tok, inv_map;
    std::vector<MoeTile> tiles;
    bucket_experts_host(top_ids.data(), M, MoeConfig::kPrefillTileM,
                        counts, offsets, sorted_tok, inv_map, tiles);
    CHECK(int(tiles.size()) <= moe_max_tiles(M, MoeConfig::kPrefillTileM));
    CHECK(int(tiles.size()) <= moe_workspace_plan(M).max_tiles);

    // Every tile count in 1..32, exact partition, pass-0 (0..15) / pass-1 (16..31) coverage.
    int tile_sum = 0;
    std::vector<int> covered(kTotal, 0);
    bool saw_1 = false, saw_16 = false, saw_17 = false, saw_31 = false, saw_32 = false;
    for (const auto& t : tiles) {
        CHECK(t.expert_id >= 0 && t.expert_id < MoeConfig::kNumExperts);
        CHECK(t.count >= 1 && t.count <= MoeConfig::kPrefillTileM);
        CHECK(t.start >= offsets[t.expert_id]);
        CHECK(t.start + t.count <= offsets[t.expert_id + 1]);
        saw_1 |= (t.count == 1);
        saw_16 |= (t.count == 16);
        saw_17 |= (t.count == 17);
        saw_31 |= (t.count == 31);
        saw_32 |= (t.count == 32);

        // Simulate exact pass-0 (h=0,1: cols 0..15) + pass-1 (tile.count > 16, h=2,3: cols 16..31).
        int pass_covered = 0;
        for (int h = 0; h < 2; ++h) {
            for (int c = 0; c < 8; ++c) {
                const int col = h * 8 + c;
                if (col < t.count) {
                    ++covered[t.start + col];
                    ++pass_covered;
                }
            }
        }
        if (t.count > 16) {
            for (int h = 2; h < 4; ++h) {
                for (int c = 0; c < 8; ++c) {
                    const int col = h * 8 + c;
                    if (col < t.count) {
                        ++covered[t.start + col];
                        ++pass_covered;
                    }
                }
            }
        }
        CHECK(pass_covered == t.count);
        tile_sum += t.count;
    }
    CHECK(saw_1 && saw_16 && saw_17 && saw_31 && saw_32);
    CHECK(tile_sum == kTotal);
    for (int c : covered) CHECK(c == 1);

    // Randomized large prefill bucketing check (M = 256, 512, 4096).
    std::mt19937 rng(3232);
    std::uniform_int_distribution<int> exp_dist(0, MoeConfig::kNumExperts - 1);
    for (int big_m : {256, 512, 4096}) {
        std::vector<int32_t> big_ids(big_m * MoeConfig::kTopK);
        for (auto& id : big_ids) id = exp_dist(rng);
        bucket_experts_host(big_ids.data(), big_m, MoeConfig::kPrefillTileM,
                            counts, offsets, sorted_tok, inv_map, tiles);
        CHECK(offsets.back() == big_m * MoeConfig::kTopK);
        CHECK(int(tiles.size()) <= moe_max_tiles(big_m, MoeConfig::kPrefillTileM));
        CHECK(int(tiles.size()) <= moe_workspace_plan(big_m).max_tiles);
        int sum = 0;
        for (const auto& t : tiles) {
            CHECK(t.count >= 1 && t.count <= MoeConfig::kPrefillTileM);
            CHECK(t.start >= offsets[t.expert_id]);
            CHECK(t.start + t.count <= offsets[t.expert_id + 1]);
            sum += t.count;
        }
        CHECK(sum == big_m * MoeConfig::kTopK);
    }

    // Verify tile-32 grouped FP8 math matches unbucketed direct reference bit-for-bit.
    constexpr int K = 256;
    constexpr int N = 128;
    constexpr int kBlocks = K / MoeConfig::kBlockSize;
    std::normal_distribution<float> val_dist(0.0f, 1.0f);
    std::vector<float> a1_f32(M * K);
    for (auto& v : a1_f32) v = val_dist(rng);
    std::vector<uint8_t> a1_q(M * K);
    std::vector<float> a1_scales(M * kBlocks);
    quantize_fp8_128_host(a1_f32.data(), M, K, a1_q.data(), a1_scales.data(), QuantMode::Fused);

    constexpr int kUsedExperts = 12;
    std::vector<uint8_t> w_q(kUsedExperts * N * K);
    std::vector<float> w_s(kUsedExperts * (N / MoeConfig::kBlockSize) * kBlocks);
    std::uniform_real_distribution<float> w_dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> s_dist(0.01f, 0.25f);
    for (auto& q : w_q) q = e4m3fn_encode_host(w_dist(rng));
    for (auto& s : w_s) s = s_dist(rng);

    bucket_experts_host(top_ids.data(), M, MoeConfig::kPrefillTileM,
                        counts, offsets, sorted_tok, inv_map, tiles);
    std::vector<float> ref_sorted(kTotal * N, 0.0f);
    for (int dst = 0; dst < kTotal; ++dst) {
        const int tok = sorted_tok[dst];
        int e = -1;
        for (int cand = 0; cand < kUsedExperts; ++cand) {
            if (dst >= offsets[cand] && dst < offsets[cand + 1]) {
                e = cand;
                break;
            }
        }
        CHECK(e >= 0);
        block_linear_fp8_host(
            a1_q.data() + size_t(tok) * K,
            a1_scales.data() + size_t(tok) * kBlocks,
            1, K,
            w_q.data() + size_t(e) * N * K,
            w_s.data() + size_t(e) * (N / MoeConfig::kBlockSize) * kBlocks,
            N,
            ref_sorted.data() + size_t(dst) * N);
    }

    std::vector<float> tile32_sorted(kTotal * N, -12345.0f);
    for (const auto& t : tiles) {
        for (int h = 0; h < 4; ++h) {
            for (int c = 0; c < 8; ++c) {
                const int col = h * 8 + c;
                if (col < t.count) {
                    const int dst = t.start + col;
                    const int tok = sorted_tok[dst];
                    block_linear_fp8_host(
                        a1_q.data() + size_t(tok) * K,
                        a1_scales.data() + size_t(tok) * kBlocks,
                        1, K,
                        w_q.data() + size_t(t.expert_id) * N * K,
                        w_s.data() + size_t(t.expert_id) * (N / MoeConfig::kBlockSize) * kBlocks,
                        N,
                        tile32_sorted.data() + size_t(dst) * N);
                }
            }
        }
    }
    for (size_t i = 0; i < ref_sorted.size(); ++i) {
        CHECK(tile32_sorted[i] == ref_sorted[i]);
    }
}

void test_prefill_tile64_compat_and_bucketing() {
    CHECK(MoeConfig::kPrefillTile64 == 64);
    CHECK(MoeConfig::kPrefillTile64Threshold == 1024);

    // moe_max_tiles(m, 64) <= moe_max_tiles(m, 32) <= moe_max_tiles(m, 16) for all tested sizes.
    for (int m : {1, 8, 9, 16, 31, 32, 33, 64, 128, 255, 256, 512, 1023, 1024, 2048, 4096, 8192}) {
        const int t16 = moe_max_tiles(m, MoeConfig::kDefaultTileM);
        const int t32 = moe_max_tiles(m, MoeConfig::kPrefillTileM);
        const int t64 = moe_max_tiles(m, MoeConfig::kPrefillTile64);
        CHECK(t64 >= 1);
        CHECK(t64 <= t32);
        CHECK(t32 <= t16);

        // Workspace planned with default tile_m=16 always accommodates tile_m=64.
        const auto ws16 = moe_workspace_plan(m);
        CHECK(t64 <= ws16.max_tiles);

        // Explicit tile_m=64 workspace plan is valid and 256B aligned.
        const auto ws64 = moe_workspace_plan(m, MoeConfig::kPrefillTile64);
        CHECK(ws64.tile_m == MoeConfig::kPrefillTile64);
        CHECK(ws64.max_tiles == t64);
        CHECK(ws64.max_tiles <= ws16.max_tiles);
        CHECK((ws64.tiles_off % 256) == 0);
        CHECK((ws64.total_bytes % 256) == 0);
        CHECK(ws64.total_bytes <= ws16.total_bytes);
    }

    // Exact tile-64 boundary check values.
    CHECK(moe_max_tiles(1024, 64) == 380);   // (1024*8 + 256*63) / 64 = 24320 / 64 = 380
    CHECK(moe_max_tiles(2048, 64) == 508);   // (2048*8 + 256*63) / 64 = 32512 / 64 = 508
    CHECK(moe_max_tiles(4096, 64) == 764);   // (4096*8 + 256*63) / 64 = 48896 / 64 = 764
    CHECK(moe_max_tiles(8192, 64) == 1276);  // (8192*8 + 256*63) / 64 = 81664 / 64 = 1276

    // Exact tile-64 bucketing coverage across 16-row quant pass boundaries:
    // 1, 16, 17, 32, 33, 48, 49, 63, 64, 65 (64+1), 80 (64+16), 96 (64+32), 128 (64+64), 129 (64+64+1).
    const std::vector<std::pair<int, int>> spec = {
        {0, 1}, {1, 16}, {2, 17}, {3, 32}, {4, 33}, {5, 48}, {6, 49},
        {7, 63}, {8, 64}, {9, 65}, {10, 80}, {11, 96}, {12, 128}, {13, 129},
    };
    int assigned = 0;
    for (const auto& [e, cnt] : spec) assigned += cnt;
    const int pad = (8 - (assigned % 8)) % 8;
    const int M = (assigned + pad) / MoeConfig::kTopK;
    const int kTotal = M * MoeConfig::kTopK;

    std::vector<int32_t> top_ids(kTotal);
    int idx = 0;
    for (const auto& [e, cnt] : spec) {
        for (int i = 0; i < cnt; ++i) top_ids[idx++] = e;
    }
    for (int i = 0; i < pad; ++i) top_ids[idx++] = 14;
    CHECK(idx == kTotal);

    std::vector<int32_t> counts, offsets, sorted_tok, inv_map;
    std::vector<MoeTile> tiles;
    bucket_experts_host(top_ids.data(), M, MoeConfig::kPrefillTile64,
                        counts, offsets, sorted_tok, inv_map, tiles);
    CHECK(int(tiles.size()) <= moe_max_tiles(M, MoeConfig::kPrefillTile64));
    CHECK(int(tiles.size()) <= moe_workspace_plan(M).max_tiles);

    int tile_sum = 0;
    std::vector<int> covered(kTotal, 0);
    bool saw_1 = false, saw_16 = false, saw_17 = false, saw_32 = false;
    bool saw_33 = false, saw_48 = false, saw_49 = false, saw_63 = false, saw_64 = false;
    for (const auto& t : tiles) {
        CHECK(t.expert_id >= 0 && t.expert_id < MoeConfig::kNumExperts);
        CHECK(t.count >= 1 && t.count <= MoeConfig::kPrefillTile64);
        CHECK(t.start >= offsets[t.expert_id]);
        CHECK(t.start + t.count <= offsets[t.expert_id + 1]);
        saw_1 |= (t.count == 1);
        saw_16 |= (t.count == 16);
        saw_17 |= (t.count == 17);
        saw_32 |= (t.count == 32);
        saw_33 |= (t.count == 33);
        saw_48 |= (t.count == 48);
        saw_49 |= (t.count == 49);
        saw_63 |= (t.count == 63);
        saw_64 |= (t.count == 64);

        // Simulate exact 4 uniform 16-row quant passes (break when t.count <= pass * 16).
        int pass_covered = 0;
        for (int pass = 0; pass < 4; ++pass) {
            const int col_base = pass * 16;
            if (pass > 0 && t.count <= col_base) break;
            for (int c = 0; c < 16; ++c) {
                const int col = col_base + c;
                if (col < t.count) {
                    ++covered[t.start + col];
                    ++pass_covered;
                }
            }
        }
        CHECK(pass_covered == t.count);
        tile_sum += t.count;
    }
    CHECK(saw_1 && saw_16 && saw_17 && saw_32 && saw_33 && saw_48 && saw_49 && saw_63 && saw_64);
    CHECK(tile_sum == kTotal);
    for (int c : covered) CHECK(c == 1);

    // Randomized large prefill bucketing check (M = 1024, 2048, 4096, 8192).
    std::mt19937 rng(6464);
    std::uniform_int_distribution<int> exp_dist(0, MoeConfig::kNumExperts - 1);
    for (int big_m : {1024, 2048, 4096, 8192}) {
        std::vector<int32_t> big_ids(big_m * MoeConfig::kTopK);
        for (auto& id : big_ids) id = exp_dist(rng);
        bucket_experts_host(big_ids.data(), big_m, MoeConfig::kPrefillTile64,
                            counts, offsets, sorted_tok, inv_map, tiles);
        CHECK(offsets.back() == big_m * MoeConfig::kTopK);
        CHECK(int(tiles.size()) <= moe_max_tiles(big_m, MoeConfig::kPrefillTile64));
        CHECK(int(tiles.size()) <= moe_workspace_plan(big_m).max_tiles);
        int sum = 0;
        for (const auto& t : tiles) {
            CHECK(t.count >= 1 && t.count <= MoeConfig::kPrefillTile64);
            CHECK(t.start >= offsets[t.expert_id]);
            CHECK(t.start + t.count <= offsets[t.expert_id + 1]);
            sum += t.count;
        }
        CHECK(sum == big_m * MoeConfig::kTopK);
    }

    // Verify tile-64 grouped FP8 math matches unbucketed direct reference bit-for-bit.
    constexpr int K = 256;
    constexpr int N = 128;
    constexpr int kBlocks = K / MoeConfig::kBlockSize;
    std::normal_distribution<float> val_dist(0.0f, 1.0f);
    std::vector<float> a1_f32(M * K);
    for (auto& v : a1_f32) v = val_dist(rng);
    std::vector<uint8_t> a1_q(M * K);
    std::vector<float> a1_scales(M * kBlocks);
    quantize_fp8_128_host(a1_f32.data(), M, K, a1_q.data(), a1_scales.data(), QuantMode::Fused);

    constexpr int kUsedExperts = 15;
    std::vector<uint8_t> w_q(kUsedExperts * N * K);
    std::vector<float> w_s(kUsedExperts * (N / MoeConfig::kBlockSize) * kBlocks);
    std::uniform_real_distribution<float> w_dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> s_dist(0.01f, 0.25f);
    for (auto& q : w_q) q = e4m3fn_encode_host(w_dist(rng));
    for (auto& s : w_s) s = s_dist(rng);

    bucket_experts_host(top_ids.data(), M, MoeConfig::kPrefillTile64,
                        counts, offsets, sorted_tok, inv_map, tiles);
    std::vector<float> ref_sorted(kTotal * N, 0.0f);
    for (int dst = 0; dst < kTotal; ++dst) {
        const int tok = sorted_tok[dst];
        int e = -1;
        for (int cand = 0; cand < kUsedExperts; ++cand) {
            if (dst >= offsets[cand] && dst < offsets[cand + 1]) {
                e = cand;
                break;
            }
        }
        CHECK(e >= 0);
        block_linear_fp8_host(
            a1_q.data() + size_t(tok) * K,
            a1_scales.data() + size_t(tok) * kBlocks,
            1, K,
            w_q.data() + size_t(e) * N * K,
            w_s.data() + size_t(e) * (N / MoeConfig::kBlockSize) * kBlocks,
            N,
            ref_sorted.data() + size_t(dst) * N);
    }

    std::vector<float> tile64_sorted(kTotal * N, -12345.0f);
    for (const auto& t : tiles) {
        for (int h = 0; h < 8; ++h) {
            for (int c = 0; c < 8; ++c) {
                const int col = h * 8 + c;
                if (col < t.count) {
                    const int dst = t.start + col;
                    const int tok = sorted_tok[dst];
                    block_linear_fp8_host(
                        a1_q.data() + size_t(tok) * K,
                        a1_scales.data() + size_t(tok) * kBlocks,
                        1, K,
                        w_q.data() + size_t(t.expert_id) * N * K,
                        w_s.data() + size_t(t.expert_id) * (N / MoeConfig::kBlockSize) * kBlocks,
                        N,
                        tile64_sorted.data() + size_t(dst) * N);
                }
            }
        }
    }
    for (size_t i = 0; i < ref_sorted.size(); ++i) {
        CHECK(tile64_sorted[i] == ref_sorted[i]);
    }
}

void test_tile64_swizzle_and_epilogue_layout() {
    // 1. Verify s_x[2][64][32] XOR swizzle su4 = u4 ^ (col & 7):
    //    - Bijection on [0..7] for every row.
    //    - Zero bank conflicts for cp.async.cg / STS.128 writes (8 threads/row x 4 banks).
    //    - Zero bank conflicts for MMA b0/b1 LDS.32 reads across all 32 lanes (group_id, tid).
    for (int col = 0; col < 64; ++col) {
        uint8_t seen = 0;
        for (int u4 = 0; u4 < 8; ++u4) {
            const int su4 = u4 ^ (col & 7);
            CHECK(su4 >= 0 && su4 < 8);
            CHECK((seen & (1u << su4)) == 0);
            seen |= uint8_t(1u << su4);
        }
        CHECK(seen == 0xFFu);
    }
    for (int pass = 0; pass < 2; ++pass) {
        // Each warp covers 4 consecutive rows x 8 uint4 slots (4 wavefronts of 8 threads).
        for (int w = 0; w < 8; ++w) {
            for (int wf = 0; wf < 4; ++wf) {
                const int col = (w * 4 + wf) + pass * 32;
                uint32_t bank_mask = 0;
                for (int u4 = 0; u4 < 8; ++u4) {
                    const int su4 = u4 ^ (col & 7);
                    const int wbase = (col * 32 + su4 * 4) % 32;
                    for (int b = 0; b < 4; ++b) {
                        const int bank = (wbase + b) & 31;
                        CHECK((bank_mask & (1u << bank)) == 0);
                        bank_mask |= (1u << bank);
                    }
                }
                CHECK(bank_mask == 0xFFFFFFFFu);
            }
        }
    }
    // MMA LDS.32 reads: for every (half, k_step, h), all 32 lanes hit 32 distinct banks.
    for (int h = 0; h < 8; ++h) {
        for (int u4 = 0; u4 < 8; ++u4) {
            uint32_t bank_mask = 0;
            for (int lane = 0; lane < 32; ++lane) {
                const int group_id = lane >> 2;
                const int tid = lane & 3;
                const int row = h * 8 + group_id;
                const int word_off = row * 32 + ((u4 ^ (row & 7)) << 2) + tid;
                const int bank = word_off & 31;
                CHECK((bank_mask & (1u << bank)) == 0);
                bank_mask |= (1u << bank);
            }
            CHECK(bank_mask == 0xFFFFFFFFu);
        }
    }

    // 2. Verify s_sx padded strides eliminate 4-way bank conflicts across tid = 0..3.
    for (int pad_stride : {17, 5}) {
        const int kGroups = pad_stride - 1;
        for (int h = 0; h < 8; ++h) {
            for (int grp = 0; grp < kGroups; ++grp) {
                uint32_t bank_mask = 0;
                for (int tid = 0; tid < 4; ++tid) {
                    const int bank_even = ((h * 8 + 2 * tid) * pad_stride + grp) & 31;
                    CHECK((bank_mask & (1u << bank_even)) == 0);
                    bank_mask |= (1u << bank_even);
                }
                bank_mask = 0;
                for (int tid = 0; tid < 4; ++tid) {
                    const int bank_odd = ((h * 8 + 2 * tid + 1) * pad_stride + grp) & 31;
                    CHECK((bank_mask & (1u << bank_odd)) == 0);
                    bank_mask |= (1u << bank_odd);
                }
            }
        }
    }

    // 3. Verify s_hidden[32][132] alignment, bank-free STS, and 2-pass 64-row coverage.
    CHECK((132 % 4) == 0);  // 16B aligned for float4 LDS.128
    CHECK(sizeof(float) * 32 * 132 == 16896);
    for (int w = 0; w < 8; ++w) {
        for (int hh = 0; hh < 4; ++hh) {
            uint32_t bank_mask = 0;
            for (int lane = 0; lane < 32; ++lane) {
                const int group_id = lane >> 2;
                const int tid = lane & 3;
                const int local_r = w * 16 + group_id;
                const int row = hh * 8 + 2 * tid;
                const int bank = (row * 132 + local_r) & 31;
                CHECK((bank_mask & (1u << bank)) == 0);
                bank_mask |= (1u << bank);
            }
            CHECK(bank_mask == 0xFFFFFFFFu);
        }
    }

    // 4. Verify s_out[32][136] alignment, bank-free BF16x2 STS.32, and uint4 round-trip.
    CHECK((136 % 8) == 0);  // 16B aligned for uint4 LDS.128
    CHECK(sizeof(uint16_t) * 32 * 136 == 8704);
    for (int w = 0; w < 8; ++w) {
        for (int hh = 0; hh < 4; ++hh) {
            uint32_t bank_mask = 0;
            for (int lane = 0; lane < 32; ++lane) {
                const int group_id = lane >> 2;
                if ((group_id & 1) != 0) continue;  // only even group_id stores BF16x2
                const int tid = lane & 3;
                const int local_r = w * 16 + group_id;
                const int row = hh * 8 + 2 * tid;
                const int bank = (row * 68 + (local_r >> 1)) & 31;
                CHECK((bank_mask & (1u << bank)) == 0);
                bank_mask |= (1u << bank);
            }
            CHECK(std::popcount(bank_mask) == 16);
        }
    }
    // Simulate exact lane^4 BF16x2 pack + 2-pass uint4 coalesced extract for boundary counts.
    for (int tile_count : {1, 7, 16, 31, 32, 33, 48, 63, 64}) {
        std::vector<uint16_t> ref_out(size_t(tile_count) * 128, 0xDEADu);
        std::vector<uint16_t> sim_out(size_t(tile_count) * 128, 0xBEEFu);
        for (int c = 0; c < tile_count; ++c) {
            for (int col = 0; col < 128; ++col) {
                ref_out[size_t(c) * 128 + col] = uint16_t((c << 8) | col);
            }
        }
        uint16_t s_out[32][136];
        for (int pass = 0; pass < 2; ++pass) {
            const int h_base = pass * 4;
            const int col_base = pass * 32;
            if (pass > 0 && tile_count <= col_base) break;
            // Write via simulated even-group_id BF16x2 lane^4 packing.
            for (int hh = 0; hh < 4; ++hh) {
                const int h = h_base + hh;
                for (int t = 0; t < 256; ++t) {
                    const int w = t / 32;
                    const int lane = t & 31;
                    const int group_id = lane >> 2;
                    if ((group_id & 1) != 0) continue;
                    const int tid = lane & 3;
                    const int local_r = w * 16 + group_id;
                    for (int odd = 0; odd < 2; ++odd) {
                        const int c = h * 8 + 2 * tid + odd;
                        if (c < tile_count) {
                            s_out[c - col_base][local_r] = ref_out[size_t(c) * 128 + local_r];
                            s_out[c - col_base][local_r + 1] = ref_out[size_t(c) * 128 + local_r + 1];
                            s_out[c - col_base][local_r + 8] = ref_out[size_t(c) * 128 + local_r + 8];
                            s_out[c - col_base][local_r + 9] = ref_out[size_t(c) * 128 + local_r + 9];
                        }
                    }
                }
            }
            // Read back via 2 sub-passes x 16 rows x 16 uint4 (8 BF16).
            for (int sub = 0; sub < 2; ++sub) {
                for (int t = 0; t < 256; ++t) {
                    const int out_r = t >> 4;
                    const int out_u4 = t & 15;
                    const int local_row = out_r + sub * 16;
                    const int c = col_base + local_row;
                    if (c < tile_count) {
                        for (int k = 0; k < 8; ++k) {
                            sim_out[size_t(c) * 128 + out_u4 * 8 + k] =
                                s_out[local_row][out_u4 * 8 + k];
                        }
                    }
                }
            }
        }
        CHECK(sim_out == ref_out);
    }

    // 5. Verify fast reciprocal scale quantization matches exact division within E4M3FN precision.
    const float inv_e4m3_max = 1.0f / MoeConfig::kE4M3Max;
    std::mt19937 rng(6401);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    int mismatches = 0;
    for (int i = 0; i < 4096; ++i) {
        const float amax = std::max(std::fabs(dist(rng)), 1e-4f);
        const float s_div = std::max(amax / MoeConfig::kE4M3Max, MoeConfig::kQuantFloorHidden);
        const float s_mul = std::max(amax * inv_e4m3_max, MoeConfig::kQuantFloorHidden);
        CHECK(std::fabs(s_div - s_mul) <= 1e-6f * s_div);
        const float x = dist(rng);
        const float inv_s = 1.0f / s_mul;
        const uint8_t q_div = e4m3fn_encode_host(x / s_div);
        const uint8_t q_mul = e4m3fn_encode_host(x * inv_s);
        CHECK((q_div & 0x7F) != 0x7F && (q_mul & 0x7F) != 0x7F);
        if (q_div != q_mul) ++mismatches;
    }
    CHECK(mismatches <= 2);  // at most rare midpoint boundary ties
}

void test_tile16_swizzle_and_epilogue_layout() {
    // 1. Verify s_x[2][16][32] XOR swizzle su4 = u4 ^ (col & 7) is a bijection
    //    and bank-conflict-free for both cp.async.cg writes and MMA LDS.32 reads.
    for (int col = 0; col < 16; ++col) {
        uint8_t seen = 0;
        for (int u4 = 0; u4 < 8; ++u4) {
            const int su4 = u4 ^ (col & 7);
            CHECK((seen & (1u << su4)) == 0);
            seen |= uint8_t(1u << su4);
        }
        CHECK(seen == 0xFFu);
    }
    for (int h = 0; h < 2; ++h) {
        for (int u4 = 0; u4 < 8; ++u4) {
            uint32_t bank_mask = 0;
            for (int lane = 0; lane < 32; ++lane) {
                const int group_id = lane >> 2;
                const int tid = lane & 3;
                const int row = h * 8 + group_id;
                const int word_off = row * 32 + ((u4 ^ (row & 7)) << 2) + tid;
                const int bank = word_off & 31;
                CHECK((bank_mask & (1u << bank)) == 0);
                bank_mask |= (1u << bank);
            }
            CHECK(bank_mask == 0xFFFFFFFFu);
        }
    }

    // 2. Verify tile16 unioned s_hidden[16][132] (8,448 B) & s_out[16][136] (4,352 B)
    //    alignment, 128B-aligned shared-memory base invariants, and single-pass coverage.
    CHECK((132 % 4) == 0);
    CHECK(sizeof(float) * 16 * 132 == 8448);
    CHECK(sizeof(uint16_t) * 16 * 136 == 4352);
    CHECK((136 % 8) == 0);
    CHECK((sizeof(uint32_t) * 2 * 16 * 32) == 4096);
    CHECK(((sizeof(uint32_t) * 4 * 2 * 2 * 256) % 128) == 0);  // s_w[2][2][256] = 16,384 B

    // Bank-free STS into s_hidden[c0][local_r] across all 32 lanes.
    for (int w = 0; w < 8; ++w) {
        for (int h = 0; h < 2; ++h) {
            uint32_t bank_mask = 0;
            for (int lane = 0; lane < 32; ++lane) {
                const int group_id = lane >> 2;
                const int tid = lane & 3;
                const int local_r = w * 16 + group_id;
                const int row = h * 8 + 2 * tid;
                const int bank = (row * 132 + local_r) & 31;
                CHECK((bank_mask & (1u << bank)) == 0);
                bank_mask |= (1u << bank);
            }
            CHECK(bank_mask == 0xFFFFFFFFu);
        }
    }

    // Simulate single-pass lane^4 BF16x2 pack + uint4 coalesced extract for tile16 counts.
    for (int tile_count : {1, 4, 7, 8, 9, 12, 15, 16}) {
        std::vector<uint16_t> ref_out(size_t(tile_count) * 128, 0xDEADu);
        std::vector<uint16_t> sim_out(size_t(tile_count) * 128, 0xBEEFu);
        for (int c = 0; c < tile_count; ++c) {
            for (int col = 0; col < 128; ++col) {
                ref_out[size_t(c) * 128 + col] = uint16_t((c << 8) | col);
            }
        }
        uint16_t s_out[16][136];
        const int max_h = (tile_count <= 8) ? 1 : 2;
        for (int h = 0; h < max_h; ++h) {
            for (int t = 0; t < 256; ++t) {
                const int w = t / 32;
                const int lane = t & 31;
                const int group_id = lane >> 2;
                if ((group_id & 1) != 0) continue;
                const int tid = lane & 3;
                const int local_r = w * 16 + group_id;
                for (int odd = 0; odd < 2; ++odd) {
                    const int c = h * 8 + 2 * tid + odd;
                    if (c < tile_count) {
                        s_out[c][local_r] = ref_out[size_t(c) * 128 + local_r];
                        s_out[c][local_r + 1] = ref_out[size_t(c) * 128 + local_r + 1];
                        s_out[c][local_r + 8] = ref_out[size_t(c) * 128 + local_r + 8];
                        s_out[c][local_r + 9] = ref_out[size_t(c) * 128 + local_r + 9];
                    }
                }
            }
        }
        for (int t = 0; t < 256; ++t) {
            const int out_r = t >> 4;
            const int out_u4 = t & 15;
            if (out_r < tile_count) {
                for (int k = 0; k < 8; ++k) {
                    sim_out[size_t(out_r) * 128 + out_u4 * 8 + k] = s_out[out_r][out_u4 * 8 + k];
                }
            }
        }
        CHECK(sim_out == ref_out);
    }

    // 3. Verify multi-slice unpermute_reduce covers all cols exactly once (v4: 256 u4, v8: 128 u32x8).
    for (int m : {1, 8, 16, 32, 64, 65, 128, 256, 257, 512, 1024, 4096, 8192}) {
        const int slices = (m <= 64) ? 8 : ((m <= 256) ? 4 : 2);
        const int threads = 256 / slices;
        CHECK(slices * threads == 256);
        CHECK((threads % 32) == 0);  // whole warps, >= 512B coalesced per row

        const int slices_v8 = (m <= 64) ? 4 : 2;
        const int threads_v8 = 128 / slices_v8;
        CHECK(slices_v8 * threads_v8 == 128);
        CHECK((threads_v8 % 32) == 0);  // whole warps, >= 1024B coalesced per row
    }
}

void test_dedup_m2_16_host() {
    CHECK(sizeof(MoeDedupEntry) == 16);
    CHECK(alignof(MoeDedupEntry) == 16);
    CHECK(size_t(MoeConfig::kDecodeThreshold) * MoeConfig::kTopK * sizeof(MoeDedupEntry) <=
          size_t(MoeConfig::kNumExperts) * sizeof(int32_t) +
              moe_align_up(size_t(MoeConfig::kNumExperts + 1) * sizeof(int32_t)));

    auto verify_entries = [&](const std::vector<int32_t>& top_ids, int m,
                              const std::vector<MoeDedupEntry>& entries) {
        const int total = m * MoeConfig::kTopK;
        CHECK(!entries.empty());
        CHECK(int(entries.size()) <= total);
        CHECK(int(entries.size()) <= MoeConfig::kDecodeThreshold * MoeConfig::kTopK);
        std::vector<int> seen(total, 0);
        int sum_cnt = 0;
        for (const auto& ent : entries) {
            const int e = int(ent.expert_and_count & 0xFFFFu);
            const int cnt = int(ent.expert_and_count >> 16);
            CHECK(e >= 0 && e < MoeConfig::kNumExperts);
            CHECK(cnt >= 1 && cnt <= MoeConfig::kDecodeThreshold);
            CHECK((ent.tok_mask & ~0xFFFFu) == 0u);
            CHECK(std::popcount(ent.tok_mask) == cnt);

            int paths[MoeConfig::kDecodeThreshold] = {};
            const int decoded = dedup_entry_decode_paths_host(ent, paths);
            CHECK(decoded == cnt);

            int prev_tok = -1;
            for (int i = 0; i < cnt; ++i) {
                const int p = paths[i];
                const int tok = p >> 3;
                const int slot = p & 7;
                CHECK(p >= 0 && p < total);
                CHECK(tok > prev_tok && tok < m);
                CHECK(((ent.tok_mask >> tok) & 1u) == 1u);
                const uint32_t sw = (tok < 8) ? ent.slots_lo : ent.slots_hi;
                CHECK(int((sw >> ((tok & 7) * 4)) & 0xFu) == slot);
                CHECK(top_ids[p] == e);
                CHECK(++seen[p] == 1);
                prev_tok = tok;
            }
            // Inactive token nibbles remain zero.
            for (int tok = 0; tok < MoeConfig::kDecodeThreshold; ++tok) {
                if (((ent.tok_mask >> tok) & 1u) == 0u) {
                    const uint32_t sw = (tok < 8) ? ent.slots_lo : ent.slots_hi;
                    CHECK(((sw >> ((tok & 7) * 4)) & 0xFu) == 0u);
                }
            }
            sum_cnt += cnt;
        }
        CHECK(sum_cnt == total);
        for (int s : seen) CHECK(s == 1);
    };

    std::mt19937 rng(202612);
    std::uniform_int_distribution<int> ed(0, MoeConfig::kNumExperts - 1);

    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16}) {
        const int total = m * MoeConfig::kTopK;
        std::vector<MoeDedupEntry> entries;

        // 1. All unique experts (every entry has count == 1).
        std::vector<int32_t> uniq_ids(total);
        std::iota(uniq_ids.begin(), uniq_ids.end(), 0);
        dedup_experts_m2_16_host(uniq_ids.data(), m, entries);
        CHECK(int(entries.size()) == total);
        for (const auto& ent : entries) CHECK(int(ent.expert_and_count >> 16) == 1);
        verify_entries(uniq_ids, m, entries);

        // 2. Hyper-coalesced (all M tokens route to same 8 experts -> U == 8, count == M).
        std::vector<int32_t> coal_ids(total);
        for (int t = 0; t < m; ++t) {
            for (int r = 0; r < MoeConfig::kTopK; ++r) {
                coal_ids[t * MoeConfig::kTopK + r] = (r * 17 + 3) % MoeConfig::kNumExperts;
            }
        }
        dedup_experts_m2_16_host(coal_ids.data(), m, entries);
        CHECK(int(entries.size()) == MoeConfig::kTopK);
        for (const auto& ent : entries) {
            CHECK(int(ent.expert_and_count >> 16) == m);
            CHECK(ent.tok_mask == ((1u << m) - 1u));
        }
        verify_entries(coal_ids, m, entries);

        // 3. Random routing (8 distinct experts per token).
        std::vector<int32_t> rand_ids(total);
        for (int t = 0; t < m; ++t) {
            std::set<int> used;
            for (int r = 0; r < MoeConfig::kTopK; ++r) {
                int e;
                do { e = ed(rng); } while (!used.insert(e).second);
                rand_ids[t * MoeConfig::kTopK + r] = e;
            }
        }
        dedup_experts_m2_16_host(rand_ids.data(), m, entries);
        verify_entries(rand_ids, m, entries);

        // Verify the alias produces bit-identical entries.
        std::vector<MoeDedupEntry> alias_entries;
        dedup_experts_m2_8_host(rand_ids.data(), m, alias_entries);
        CHECK(alias_entries.size() == entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            CHECK(alias_entries[i].expert_and_count == entries[i].expert_and_count);
            CHECK(alias_entries[i].tok_mask == entries[i].tok_mask);
            CHECK(alias_entries[i].slots_lo == entries[i].slots_lo);
            CHECK(alias_entries[i].slots_hi == entries[i].slots_hi);
        }

        // 4. Synthetic duplicate-expert-in-token splitting (dup_rank 0..7):
        //    only 2 experts; all 1s except one 0 at total/2.
        std::vector<int32_t> skew_ids(total, 1);
        skew_ids[total / 2] = 0;
        dedup_experts_m2_16_host(skew_ids.data(), m, entries);
        CHECK(int(entries.size()) == (m == 1 ? MoeConfig::kTopK : MoeConfig::kTopK + 1));
        verify_entries(skew_ids, m, entries);

        // 5. All identical expert within every token (pure dup_rank 0..7 x M tokens -> U == 8, count == M).
        std::vector<int32_t> dup_ids(total, 7);
        dedup_experts_m2_16_host(dup_ids.data(), m, entries);
        CHECK(int(entries.size()) == MoeConfig::kTopK);
        for (const auto& ent : entries) {
            CHECK(int(ent.expert_and_count & 0xFFFFu) == 7);
            CHECK(int(ent.expert_and_count >> 16) == m);
        }
        verify_entries(dup_ids, m, entries);
    }

    // Invalid argument checks.
    std::vector<MoeDedupEntry> bad;
    std::vector<int32_t> dummy(17 * MoeConfig::kTopK, 0);
    bool threw = false;
    try { dedup_experts_m2_16_host(dummy.data(), 0, bad); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { dedup_experts_m2_16_host(dummy.data(), 17, bad); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    dummy[3] = 256;
    threw = false;
    try { dedup_experts_m2_16_host(dummy.data(), 2, bad); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

void test_dedup_m9_16_and_router_tile16_geometry() {
    // 1. M=9..16 dedup full-tile s_x_full16[16][32] staging bijection (XOR swizzle su4 = u4 ^ (col & 7)).
    constexpr int kU4PerRow = 8;
    for (int tc = 9; tc <= 16; ++tc) {
        std::vector<int> seen(16 * kU4PerRow, 0);
        int active_u4 = 0;
        int pad_u4 = 0;
        for (int col = 0; col < 16; ++col) {
            uint8_t su4_mask = 0;
            for (int u4 = 0; u4 < kU4PerRow; ++u4) {
                const int su4 = u4 ^ (col & 7);
                CHECK(su4 >= 0 && su4 < kU4PerRow);
                CHECK((su4_mask & (1u << su4)) == 0u);
                su4_mask |= uint8_t(1u << su4);
                CHECK(++seen[col * kU4PerRow + su4] == 1);
                if (col < tc) ++active_u4;
                else ++pad_u4;
            }
            CHECK(su4_mask == 0xFFu);
        }
        CHECK(active_u4 == tc * kU4PerRow);
        CHECK(pad_u4 == (16 - tc) * kU4PerRow);
        for (int v : seen) CHECK(v == 1);
    }

    // 2. Exact ldmatrix_sx_lane_off_s0(lane) swizzle mapping & 4 k-step XOR traversal.
    auto ldmatrix_off_s0 = [](int lane) -> uint32_t {
        const int mat = lane >> 3;   // 0..3: (h_pair_bit << 1) | u4_lo_bit
        const int row8 = lane & 7;   // 0..7
        const int col = ((mat >> 1) << 3) + row8;
        const int su4 = (mat & 1) ^ row8;
        return uint32_t(col * 128 + su4 * 16);
    };
    // Verify for all 4 k-steps (base ^ 0, 32, 64, 96) that every (col, u4) in s_x_full16 is read once.
    std::vector<int> read_cnt(16 * kU4PerRow, 0);
    for (int k_step = 0; k_step < 4; ++k_step) {
        const uint32_t xor_off = uint32_t(k_step * 32);
        std::vector<int> step_lines(16 * kU4PerRow, 0);
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t off = ldmatrix_off_s0(lane) ^ xor_off;
            CHECK((off % 16) == 0);
            CHECK(off < 16u * 128u);
            const int col = int(off / 128u);
            const int su4 = int((off % 128u) / 16u);
            const int expected_col = ((lane >> 4) << 3) + (lane & 7);
            const int expected_u4 = (k_step * 2) + ((lane >> 3) & 1);
            CHECK(col == expected_col);
            CHECK(su4 == (expected_u4 ^ (col & 7)));
            CHECK(++step_lines[col * kU4PerRow + su4] == 1);
            CHECK(++read_cnt[col * kU4PerRow + su4] == 1);
        }
        int step_sum = 0;
        for (int v : step_lines) step_sum += v;
        CHECK(step_sum == 32);
    }
    for (int v : read_cnt) CHECK(v == 1);

    // 3. 2-pass epilogue bijection for count = 9..16 (pass 0: cols 0..7, pass 1: cols 8..15).
    for (int tc = 9; tc <= 16; ++tc) {
        std::vector<int> covered(tc, 0);
        int writes = 0;
        for (int h = 0; h < 2; ++h) {
            for (int c = 0; c < 8; ++c) {
                const int col = h * 8 + c;
                if (col < tc) {
                    CHECK(++covered[col] == 1);
                    ++writes;
                }
            }
        }
        CHECK(writes == tc);
        for (int v : covered) CHECK(v == 1);
    }

    // 4. M=1..64 kMTile=16 router cluster partitioning ((m + 15) / 16).
    for (int m : {1, 2, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64}) {
        const int m_clusters = (m + 15) / 16;
        CHECK(m_clusters >= 1 && m_clusters <= 4);
        std::vector<int> tok_seen(m, 0);
        for (int cy = 0; cy < m_clusters; ++cy) {
            const int m_base = cy * 16;
            const int m_rem = std::min(16, m - m_base);
            CHECK(m_rem >= 1 && m_rem <= 16);
            for (int g = 0; g < 8; ++g) {
                if (g < m_rem) CHECK(++tok_seen[m_base + g] == 1);
                if (g + 8 < m_rem) CHECK(++tok_seen[m_base + g + 8] == 1);
            }
        }
        for (int v : tok_seen) CHECK(v == 1);
    }
}

void test_cluster_splitk_m1_and_m2_8_geometry() {
    // 1. M=1 Cluster-4 Split-K geometry: 16 K-groups partitioned into 4 ranks x 4 K-groups.
    constexpr int kGroups = MoeConfig::kHiddenBlocks;      // 16
    constexpr int kU4PerRow = MoeConfig::kHiddenSize / 16; // 128
    constexpr int kQuarterGroups = kGroups / 4;            // 4
    constexpr int kQuarterU4 = kQuarterGroups * 8;         // 32
    CHECK(kQuarterGroups * 4 == kGroups);
    CHECK(kQuarterU4 * 4 == kU4PerRow);
    // Verify 128 CTAs = 4 inter blocks x 4 cluster ranks x 8 top-K experts.
    CHECK(MoeConfig::kInterBlocks * 4 * MoeConfig::kTopK == 128);

    // Verify pairwise Cluster-4 sum ((q0+q1)+(q2+q3)) matches 16-group FP8 block linear accurately.
    std::mt19937 rng(20261225);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> a_f(MoeConfig::kHiddenSize), w_f(MoeConfig::kHiddenSize);
    for (int i = 0; i < MoeConfig::kHiddenSize; ++i) {
        a_f[i] = dist(rng);
        w_f[i] = dist(rng) * 0.25f;
    }
    std::vector<uint8_t> a_q(MoeConfig::kHiddenSize), w_q(MoeConfig::kHiddenSize);
    std::vector<float> a_s(kGroups), w_s(kGroups);
    quantize_fp8_128_host(a_f.data(), 1, MoeConfig::kHiddenSize, a_q.data(), a_s.data(), QuantMode::Fused);
    quantize_fp8_128_host(w_f.data(), 1, MoeConfig::kHiddenSize, w_q.data(), w_s.data(), QuantMode::Fused);

    float ref = 0.0f;
    block_linear_fp8_host(a_q.data(), a_s.data(), 1, MoeConfig::kHiddenSize,
                          w_q.data(), w_s.data(), 1, &ref);
    float q_part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = 0; r < 4; ++r) {
        for (int ig = 0; ig < kQuarterGroups; ++ig) {
            const int g = r * kQuarterGroups + ig;
            float dot = 0.0f;
            for (int i = 0; i < 128; ++i) {
                dot += e4m3fn_decode_host(a_q[g * 128 + i]) * e4m3fn_decode_host(w_q[g * 128 + i]);
            }
            q_part[r] += (dot * a_s[g]) * w_s[g];
        }
    }
    const float c4 = (q_part[0] + q_part[1]) + (q_part[2] + q_part[3]);
    CHECK(std::fabs(c4 - ref) <= 1e-4f * (1.0f + std::fabs(ref)));

    // 2. M=2..8 Cluster-2 Split-K geometry: 16 K-groups partitioned into 2 ranks x 8 K-groups.
    constexpr int kHalfGroups = kGroups / 2;
    constexpr int kHalfU4 = kHalfGroups * 8;
    CHECK(kHalfGroups * 2 == kGroups);
    CHECK(kHalfU4 * 2 == kU4PerRow);
    // Verify XOR-swizzled s_x_full[8][8][32] indexing covers every (ig, col, u4) bijectively.
    for (int tc = 2; tc <= 8; ++tc) {
        std::vector<int> seen(size_t(tc) * kHalfU4, 0);
        for (int tid = 0; tid < tc * kHalfU4; ++tid) {
            const int col = tid >> 6;
            const int ig = (tid >> 3) & 7;
            const int u4_idx = tid & 7;
            const int su4 = u4_idx ^ col;
            CHECK(col >= 0 && col < tc);
            CHECK(ig >= 0 && ig < kHalfGroups);
            CHECK(su4 >= 0 && su4 < 8);
            const int key = (col * kHalfGroups + ig) * 8 + u4_idx;
            CHECK(++seen[key] == 1);
        }
        for (int v : seen) CHECK(v == 1);
    }

    // 3. M=1..64 multi-cluster router_topk_and_quant_fused partitioning check.
    for (int m : {1, 8, 9, 16, 17, 32, 48, 64}) {
        const int m_clusters = (m + 7) / 8;
        int covered = 0;
        for (int cy = 0; cy < m_clusters; ++cy) {
            const int m_base = cy * 8;
            const int m_rem = std::min(8, m - m_base);
            CHECK(m_rem >= 1 && m_rem <= 8);
            covered += m_rem;
        }
        CHECK(covered == m);
    }
}

void test_tile64_1024t_msplit_geometry() {
    // 1. stage_2kgroups_cpasync_tile64_1024t: 1024 threads -> exact bijection over (sg[2], col[64], u4[8]).
    {
        std::vector<int> seen(2 * 64 * 8, 0);
        for (int tx = 0; tx < 1024; ++tx) {
            const int sg = tx >> 9;
            const int col = (tx >> 3) & 63;
            const int u4 = tx & 7;
            const int su4 = u4 ^ (col & 7);
            CHECK(sg >= 0 && sg < 2);
            CHECK(col >= 0 && col < 64);
            CHECK(su4 >= 0 && su4 < 8);
            CHECK(++seen[(sg * 64 + col) * 8 + u4] == 1);
        }
        for (int v : seen) CHECK(v == 1);
    }

    // 2. stage_4kgroups_cpasync_tile32_1024t: 1024 threads -> exact bijection over (sg[4], col[32], u4[8]).
    {
        std::vector<int> seen(4 * 32 * 8, 0);
        for (int tx = 0; tx < 1024; ++tx) {
            const int sg = tx >> 8;
            const int col = (tx >> 3) & 31;
            const int u4 = tx & 7;
            const int su4 = u4 ^ (col & 7);
            CHECK(sg >= 0 && sg < 4);
            CHECK(col >= 0 && col < 32);
            CHECK(su4 >= 0 && su4 < 8);
            CHECK(++seen[(sg * 32 + col) * 8 + u4] == 1);
        }
        for (int v : seen) CHECK(v == 1);
    }

    // 3. w13 sharing: m_half=0 (tx) and m_half=1 (tx+512) compute identical (is_up, sub_warp, group_id, tid).
    for (int tx = 0; tx < 512; ++tx) {
        const int tx1 = tx + 512;
        CHECK(((tx >> 8) & 1) == ((tx1 >> 8) & 1));
        CHECK(((tx >> 5) & 7) == ((tx1 >> 5) & 7));
        CHECK(((tx >> 2) & 7) == ((tx1 >> 2) & 7));
        CHECK((tx & 3) == (tx1 & 3));
    }

    // 4. Full & half-tile epilogue scatter/gather bijection across boundary counts.
    for (int tile_count : {1, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64}) {
        const bool half_tile = (tile_count <= 32);
        std::vector<int> gate_writes(size_t(tile_count) * 128, 0);
        std::vector<int> up_writes(size_t(tile_count) * 128, 0);
        std::vector<int> out_writes(size_t(tile_count) * 128, 0);

        if (half_tile) {
            for (int tx = 0; tx < 1024; ++tx) {
                const int warp = tx >> 5;
                const int m_half = warp >> 4;
                const int is_up = (warp >> 3) & 1;
                const int sub_warp = warp & 7;
                const int lane = tx & 31;
                const int group_id = lane >> 2;
                const int tid = lane & 3;
                const int local_r = sub_warp * 16 + group_id;
                const int col_base = m_half * 16;
                for (int h = 0; h < 2; ++h) {
                    const int c0 = col_base + h * 8 + 2 * tid;
                    const int c1 = c0 + 1;
                    auto& dst = is_up ? up_writes : gate_writes;
                    if (c0 < tile_count) {
                        ++dst[size_t(c0) * 128 + local_r];
                        ++dst[size_t(c0) * 128 + local_r + 8];
                    }
                    if (c1 < tile_count) {
                        ++dst[size_t(c1) * 128 + local_r];
                        ++dst[size_t(c1) * 128 + local_r + 8];
                    }
                }
            }
            for (int warp = 0; warp < 32; ++warp) {
                if (warp < tile_count) {
                    for (int lane = 0; lane < 32; ++lane) {
                        for (int k = 0; k < 4; ++k) {
                            ++out_writes[size_t(warp) * 128 + lane * 4 + k];
                        }
                    }
                }
            }
        } else {
            for (int pass = 0; pass < 2; ++pass) {
                const int col_base = pass * 32;
                for (int tx = 0; tx < 1024; ++tx) {
                    const int warp = tx >> 5;
                    const int m_half = warp >> 4;
                    if (m_half != pass) continue;
                    const int is_up = (warp >> 3) & 1;
                    const int sub_warp = warp & 7;
                    const int lane = tx & 31;
                    const int group_id = lane >> 2;
                    const int tid = lane & 3;
                    const int local_r = sub_warp * 16 + group_id;
                    for (int h = 0; h < 4; ++h) {
                        const int c0 = col_base + h * 8 + 2 * tid;
                        const int c1 = c0 + 1;
                        auto& dst = is_up ? up_writes : gate_writes;
                        if (c0 < tile_count) {
                            ++dst[size_t(c0) * 128 + local_r];
                            ++dst[size_t(c0) * 128 + local_r + 8];
                        }
                        if (c1 < tile_count) {
                            ++dst[size_t(c1) * 128 + local_r];
                            ++dst[size_t(c1) * 128 + local_r + 8];
                        }
                    }
                }
                for (int warp = 0; warp < 32; ++warp) {
                    const int col = col_base + warp;
                    if (col < tile_count) {
                        for (int lane = 0; lane < 32; ++lane) {
                            for (int k = 0; k < 4; ++k) {
                                ++out_writes[size_t(col) * 128 + lane * 4 + k];
                            }
                        }
                    }
                }
            }
        }
        for (size_t i = 0; i < gate_writes.size(); ++i) {
            CHECK(gate_writes[i] == 1);
            CHECK(up_writes[i] == 1);
            CHECK(out_writes[i] == 1);
        }
    }

    // 5. down_tile64 512T M-Split: 1 cp.async/thread staging bijection + single-pass epilogue coverage.
    {
        std::vector<int> seen(64 * 8, 0);
        for (int tx = 0; tx < 512; ++tx) {
            const int col = tx >> 3;
            const int u4 = tx & 7;
            const int su4 = u4 ^ (col & 7);
            CHECK(col >= 0 && col < 64);
            CHECK(su4 >= 0 && su4 < 8);
            CHECK(++seen[col * 8 + u4] == 1);
        }
        for (int v : seen) CHECK(v == 1);
    }
    for (int tx = 0; tx < 256; ++tx) {
        const int tx1 = tx + 256;
        // m_half=0 and m_half=1 share identical w2 row/quad coordinates.
        CHECK(((tx >> 5) & 7) == ((tx1 >> 5) & 7));
        CHECK(((tx >> 2) & 7) == ((tx1 >> 2) & 7));
        CHECK((tx & 3) == (tx1 & 3));
    }
    for (int tile_count : {1, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64}) {
        const bool half_tile = (tile_count <= 32);
        const int kH = half_tile ? 2 : 4;
        const int kSubs = half_tile ? 1 : 2;
        std::vector<int> scatter(size_t(tile_count) * 128, 0);
        std::vector<int> store(size_t(tile_count) * 128, 0);
        for (int tx = 0; tx < 512; ++tx) {
            const int warp = tx >> 5;
            const int m_half = warp >> 3;
            const int sub_warp = warp & 7;
            const int lane = tx & 31;
            const int group_id = (lane >> 2) & 7;
            const int tid = lane & 3;
            const int local_r = sub_warp * 16 + group_id;
            const int row_half_base = m_half * (half_tile ? 16 : 32);
            if ((group_id & 1) == 0) {
                for (int h = 0; h < kH; ++h) {
                    const int c0 = row_half_base + h * 8 + 2 * tid;
                    const int c1 = c0 + 1;
                    if (c0 < tile_count) {
                        ++scatter[size_t(c0) * 128 + local_r];
                        ++scatter[size_t(c0) * 128 + local_r + 1];
                        ++scatter[size_t(c0) * 128 + local_r + 8];
                        ++scatter[size_t(c0) * 128 + local_r + 9];
                    }
                    if (c1 < tile_count) {
                        ++scatter[size_t(c1) * 128 + local_r];
                        ++scatter[size_t(c1) * 128 + local_r + 1];
                        ++scatter[size_t(c1) * 128 + local_r + 8];
                        ++scatter[size_t(c1) * 128 + local_r + 9];
                    }
                }
            }
            const int out_r = tx >> 4;
            const int out_u4 = tx & 15;
            for (int sub = 0; sub < kSubs; ++sub) {
                const int c = out_r + sub * 32;
                if (c < tile_count) {
                    for (int k = 0; k < 8; ++k) {
                        ++store[size_t(c) * 128 + out_u4 * 8 + k];
                    }
                }
            }
        }
        for (size_t i = 0; i < scatter.size(); ++i) {
            CHECK(scatter[i] == 1);
            CHECK(store[i] == 1);
        }
    }

    // 6. Verify decode_down_reduce_32col (M=6..8) + shared_gate_up Cluster-4 (M=1..16) geometry.
    {
        std::vector<int> cols_seen(MoeConfig::kHiddenSize, 0);
        for (int by = 0; by < MoeConfig::kHiddenSize / 32; ++by) {
            const int col_base = by * 32;
            const int scale_blk = col_base >> 7;
            // All 32 columns in a CTA must share the exact same 128-row scale block.
            for (int c = 0; c < 32; ++c) {
                CHECK(((col_base + c) >> 7) == scale_blk);
                CHECK(++cols_seen[col_base + c] == 1);
            }
            // Verify Tile 0 (0..15) + Tile 1 (16..31) lane scatter covers all 32 cols bijectively.
            std::vector<int> contrib_seen(32, 0);
            for (int lane = 0; lane < 32; ++lane) {
                const int gid = lane >> 2;
                const int tid = lane & 3;
                if (tid == 0) {
                    ++contrib_seen[gid];
                    ++contrib_seen[gid + 8];
                    ++contrib_seen[16 + gid];
                    ++contrib_seen[24 + gid];
                }
            }
            for (int v : contrib_seen) CHECK(v == 1);
        }
        for (int v : cols_seen) CHECK(v == 1);
    }
    {
        // Shared gate+up Cluster-4 K-partition (kVecK=256, C=4, kWarpsK=8): exact bijection over [0..255].
        constexpr int kVecK = MoeConfig::kHiddenSize / 8;
        constexpr int kClusterSize = 4;
        constexpr int kWarpsK = 8;
        constexpr int kVecPerCta = kVecK / kClusterSize;
        std::vector<int> kv_seen(kVecK, 0);
        for (int rank = 0; rank < kClusterSize; ++rank) {
            const int kv_begin = rank * kVecPerCta;
            const int kv_end = kv_begin + kVecPerCta;
            for (int kw = 0; kw < kWarpsK; ++kw) {
                for (int t = 0; t < 4; ++t) {
                    for (int kv = kv_begin + kw * 8 + t * 2; kv < kv_end; kv += kWarpsK * 8) {
                        CHECK(++kv_seen[kv] == 1);
                        CHECK(++kv_seen[kv + 1] == 1);
                    }
                }
            }
        }
        for (int v : kv_seen) CHECK(v == 1);
    }
}

void test_dedup_c4_256t_geometry_and_amax_parity() {
    // 1. 256T Cluster-4 (Split-N=2 x Split-K=2) geometry verification.
    constexpr int kClusterSize = 4;
    constexpr int kWarpsPerCta = 8;
    constexpr int kGroups = MoeConfig::kHiddenBlocks;      // 16
    constexpr int kHalfGroups = kGroups / 2;               // 8
    constexpr int kHalfU4 = kHalfGroups * 8;               // 64 uint4/row
    constexpr int kChan = MoeConfig::kBlockSize;           // 128

    CHECK(MoeConfig::kInterBlocks * kClusterSize == 16);
    CHECK(kHalfGroups * 2 == kGroups);
    CHECK(kHalfU4 * 2 == MoeConfig::kHiddenSize / 16);

    // Every (kh, tid) slice must bijectively cover [0..127] for both gate and up,
    // and every rank's target_rank / peer_rank pair must route cleanly within [0..3].
    std::vector<int> k_grp_seen(kGroups, 0);
    for (int kh = 0; kh < 2; ++kh) {
        for (int ig = 0; ig < kHalfGroups; ++ig) {
            const int grp = kh * kHalfGroups + ig;
            CHECK(grp >= 0 && grp < kGroups);
            CHECK(++k_grp_seen[grp] == 1);
        }
        for (int tid = 0; tid < 4; ++tid) {
            std::vector<int> gate_seen(kChan, 0);
            std::vector<int> up_seen(kChan, 0);
            for (int rank = 0; rank < kClusterSize; ++rank) {
                const int n_half = rank >> 1;
                const int rank_kh = rank & 1;
                if (rank_kh != kh) continue;
                const int target_rank = n_half * 2;
                const int peer_rank = target_rank ^ 2;
                CHECK(target_rank == 0 || target_rank == 2);
                CHECK((peer_rank == 2 && target_rank == 0) ||
                      (peer_rank == 0 && target_rank == 2));
                for (int warp = 0; warp < kWarpsPerCta; ++warp) {
                    const int is_up = warp >> 2;
                    const int sub_warp = warp & 3;
                    for (int lane = 0; lane < 32; ++lane) {
                        if ((lane & 3) != tid) continue;
                        const int group_id = (lane >> 2) & 7;
                        const int r0 = n_half * 64 + sub_warp * 16 + group_id;
                        const int r1 = r0 + 8;
                        CHECK(r0 >= n_half * 64 && r0 < (n_half + 1) * 64);
                        CHECK(r1 >= n_half * 64 && r1 < (n_half + 1) * 64);
                        auto& dst = is_up ? up_seen : gate_seen;
                        CHECK(++dst[r0] == 1);
                        CHECK(++dst[r1] == 1);
                    }
                }
            }
            for (int c = 0; c < kChan; ++c) {
                CHECK(gate_seen[c] == 1);
                CHECK(up_seen[c] == 1);
            }
        }
    }
    for (int v : k_grp_seen) CHECK(v == 1);

    // Epilogue writeback bijection: Rank 0 lanes 0..15 + Rank 2 lanes 0..15 cover [0..127],
    // and exactly one thread (Rank 0, warp 0, lane 0) writes the shared 128-channel scale.
    {
        std::vector<int> out_seen(kChan, 0);
        int scale_writers = 0;
        for (int rank = 0; rank < kClusterSize; ++rank) {
            const int n_half = rank >> 1;
            const int kh = rank & 1;
            for (int warp = 0; warp < kWarpsPerCta; ++warp) {
                for (int lane = 0; lane < 32; ++lane) {
                    if (kh == 0 && warp == 0 && lane < 16) {
                        if (n_half == 0 && lane == 0) ++scale_writers;
                        const int base = n_half * 64 + lane * 4;
                        for (int k = 0; k < 4; ++k) {
                            CHECK(++out_seen[base + k] == 1);
                        }
                    }
                }
            }
        }
        CHECK(scale_writers == 1);
        for (int v : out_seen) CHECK(v == 1);
    }

    // 2. 256T staging bijection (it = 0..1, idx = tx + it * 256 for tc * 64 uint4s, tc = 2..8).
    for (int tc = 2; tc <= 8; ++tc) {
        const int total_u4 = tc * kHalfU4;
        std::vector<int> seen(size_t(total_u4), 0);
        std::vector<int> swiz_seen(size_t(tc) * kHalfGroups * 8, 0);
        for (int it = 0; it < 2; ++it) {
            for (int tx = 0; tx < 256; ++tx) {
                const int idx = tx + it * 256;
                if (idx >= total_u4) continue;
                const int col = idx >> 6;
                const int ig = (idx >> 3) & 7;
                const int u4 = idx & 7;
                const int su4 = u4 ^ col;
                CHECK(col >= 0 && col < tc);
                CHECK(ig >= 0 && ig < kHalfGroups);
                CHECK(su4 >= 0 && su4 < 8);
                CHECK(++seen[size_t(idx)] == 1);
                CHECK(++swiz_seen[(size_t(col) * kHalfGroups + size_t(ig)) * 8 + size_t(su4)] == 1);
            }
        }
        for (int v : seen) CHECK(v == 1);
        for (int v : swiz_seen) CHECK(v == 1);
    }

    // 3. Bit-exact 0-ULP 128-channel FP8 requant equivalence:
    //    2-half (Rank 0 lanes 0..15 + Rank 2 lanes 0..15) vs full 32-lane c2 butterfly reduction.
    auto requant_c2_and_c4_check = [](const std::array<float, kChan>& h) {
        float lane_amax[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int base = lane * 4;
            const float a01 = std::fmax(std::fabs(h[base + 0]), std::fabs(h[base + 1]));
            const float a23 = std::fmax(std::fabs(h[base + 2]), std::fabs(h[base + 3]));
            lane_amax[lane] = std::fmax(a01, a23);
        }

        // c2: full 32-lane __shfl_xor_sync butterfly (offsets 16, 8, 4, 2, 1).
        float c2_lanes[32];
        for (int i = 0; i < 32; ++i) c2_lanes[i] = lane_amax[i];
        for (int off = 16; off > 0; off >>= 1) {
            float nxt[32];
            for (int i = 0; i < 32; ++i) nxt[i] = std::fmax(c2_lanes[i], c2_lanes[i ^ off]);
            for (int i = 0; i < 32; ++i) c2_lanes[i] = nxt[i];
        }

        // c4_256t: two independent 16-lane __shfl_xor_sync(0xFFFFu, amax, off) (offsets 8, 4, 2, 1),
        // followed by full_amax = fmaxf(s_amax[0], s_amax[1]).
        float half_lanes[2][16];
        for (int nh = 0; nh < 2; ++nh) {
            for (int i = 0; i < 16; ++i) half_lanes[nh][i] = lane_amax[nh * 16 + i];
            for (int off = 8; off > 0; off >>= 1) {
                float nxt[16];
                for (int i = 0; i < 16; ++i) nxt[i] = std::fmax(half_lanes[nh][i], half_lanes[nh][i ^ off]);
                for (int i = 0; i < 16; ++i) half_lanes[nh][i] = nxt[i];
            }
        }
        const float c4_amax = std::fmax(half_lanes[0][0], half_lanes[1][0]);

        // Every lane in c2 and both halves in c4 must hold bit-identical amax.
        const uint32_t c4_bits = std::bit_cast<uint32_t>(c4_amax);
        for (int i = 0; i < 16; ++i) {
            CHECK(std::bit_cast<uint32_t>(half_lanes[0][i]) == std::bit_cast<uint32_t>(half_lanes[0][0]));
            CHECK(std::bit_cast<uint32_t>(half_lanes[1][i]) == std::bit_cast<uint32_t>(half_lanes[1][0]));
        }
        for (int i = 0; i < 32; ++i) {
            CHECK(std::bit_cast<uint32_t>(c2_lanes[i]) == c4_bits);
        }

        const float inv_e4m3_max = 1.0f / MoeConfig::kE4M3Max;
        const float c2_scale = std::fmax(c2_lanes[0] * inv_e4m3_max, MoeConfig::kQuantFloorHidden);
        const float c4_scale = std::fmax(c4_amax * inv_e4m3_max, MoeConfig::kQuantFloorHidden);
        CHECK(std::bit_cast<uint32_t>(c2_scale) == std::bit_cast<uint32_t>(c4_scale));

        const float c2_inv_scale = 1.0f / c2_scale;
        const float c4_inv_scale = 1.0f / c4_scale;
        CHECK(std::bit_cast<uint32_t>(c2_inv_scale) == std::bit_cast<uint32_t>(c4_inv_scale));

        for (int i = 0; i < kChan; ++i) {
            const uint8_t q_c2 = e4m3fn_encode_host(h[i] * c2_inv_scale);
            const uint8_t q_c4 = e4m3fn_encode_host(h[i] * c4_inv_scale);
            CHECK(q_c2 == q_c4);
            CHECK((q_c4 & 0x7Fu) != 0x7Fu);  // never NaN
        }
    };

    // Adversarial vectors.
    std::array<float, kChan> adv{};
    // All +0.0f
    adv.fill(0.0f);
    requant_c2_and_c4_check(adv);
    // All -0.0f
    adv.fill(-0.0f);
    requant_c2_and_c4_check(adv);
    // All negative
    for (int i = 0; i < kChan; ++i) adv[i] = -0.25f * float(i + 1);
    requant_c2_and_c4_check(adv);
    // Exact global tie across all 128 lanes (alternating signs)
    for (int i = 0; i < kChan; ++i) adv[i] = (i & 1) ? -7.5f : 7.5f;
    requant_c2_and_c4_check(adv);
    // Max strictly in half 0 (first and last indices)
    for (int idx : {0, 63}) {
        adv.fill(0.125f);
        adv[idx] = -1024.0f;
        requant_c2_and_c4_check(adv);
    }
    // Max strictly in half 1 (first and last indices)
    for (int idx : {64, 127}) {
        adv.fill(-0.125f);
        adv[idx] = 1024.0f;
        requant_c2_and_c4_check(adv);
    }
    // Opposite-sign equal-magnitude tie between half 0 and half 1
    adv.fill(0.0f);
    adv[19] = -448.0f;
    adv[91] = 448.0f;
    requant_c2_and_c4_check(adv);
    // Sub-floor values (exercises kQuantFloorHidden clamp)
    for (int i = 0; i < kChan; ++i) adv[i] = ((i & 1) ? -1.0f : 1.0f) * 1e-12f;
    requant_c2_and_c4_check(adv);
    // Exact floor boundary
    adv.fill(0.0f);
    adv[64] = MoeConfig::kQuantFloorHidden * MoeConfig::kE4M3Max;
    requant_c2_and_c4_check(adv);

    // Random vectors across multiple magnitudes.
    std::mt19937 rng(20261226);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    for (float scale_mag : {1e-5f, 1.0f, 50.0f, 1e4f}) {
        for (int trial = 0; trial < 50; ++trial) {
            for (int i = 0; i < kChan; ++i) adv[i] = norm(rng) * scale_mag;
            requant_c2_and_c4_check(adv);
        }
    }
}

}  // namespace

int main() {
    test_config_and_layout();
    test_e4m3fn_codec();
    test_router_topk_renorm();
    test_quant_dequant_fp8_128();
    test_silu_mul_and_fused_quant();
    test_bucketing_and_weighted_reduce();
    test_quad_weight_transpose_math();
    test_soa_expert_layout();
    test_block_linear_fp8();
    test_low_occupancy_tile_split();
    test_prefill_tile32_compat_and_bucketing();
    test_prefill_tile64_compat_and_bucketing();
    test_tile64_swizzle_and_epilogue_layout();
    test_tile16_swizzle_and_epilogue_layout();
    test_dedup_m2_16_host();
    test_dedup_m9_16_and_router_tile16_geometry();
    test_cluster_splitk_m1_and_m2_8_geometry();
    test_tile64_1024t_msplit_geometry();
    test_dedup_c4_256t_geometry_and_amax_parity();
    std::printf("engine_moe_test: PASS (%d checks)\n", g_checks);
    return 0;
}
