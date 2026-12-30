// Pure CPU unit tests for paged_gqa_attn.hpp (Muse Glimmer 1.5 30B NVFP4 & DFlash2-16).
// Zero CUDA dependency; compiles cleanly under -Wall -Wextra -Wpedantic for Q4_CUDA=ON and OFF.

#include "engine/ops/paged_gqa_attn.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace q4::engine;

namespace {

int g_failures = 0;

void expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void expect_near(float a, float b, float tol, const std::string& msg) {
    if (!(std::fabs(a - b) <= tol)) {
        std::cerr << "[FAIL] " << msg << " (got=" << a << ", expected=" << b
                  << ", diff=" << std::fabs(a - b) << " > " << tol << ")\n";
        ++g_failures;
    }
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double denom = std::sqrt(na * nb);
    return (denom > 0.0) ? (dot / denom) : 0.0;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

// ============================================================================
// 1. Constants & Layer Topology Bijection
// ============================================================================
void test_constants_and_layers() {
    expect(kGqaSm120DefaultSms == 188, "kGqaSm120DefaultSms == 188");

    expect(kGqaMuseNumLayers == 52, "kGqaMuseNumLayers == 52");
    expect(kGqaMuseNumLocalLayers == 39, "kGqaMuseNumLocalLayers == 39");
    expect(kGqaMuseNumGlobalLayers == 13, "kGqaMuseNumGlobalLayers == 13");
    expect(kGqaMuseNumLocalLayers + kGqaMuseNumGlobalLayers == kGqaMuseNumLayers, "local + global == 52");
    expect(kGqaMuseHiddenSize == 6656, "kGqaMuseHiddenSize == 6656");
    expect(kGqaMuseIntermediateSize == 19968, "kGqaMuseIntermediateSize == 19968");
    expect(kGqaMuseNumQHeads == 32, "kGqaMuseNumQHeads == 32");
    expect(kGqaMuseNumKVHeads == 2, "kGqaMuseNumKVHeads == 2");
    expect(kGqaMuseGqaGroup == 16, "kGqaMuseGqaGroup == 16");
    expect(kGqaMuseHeadDim == 128, "kGqaMuseHeadDim == 128");
    expect(kGqaMuseQWidth == 4096, "kGqaMuseQWidth == 4096");
    expect(kGqaMuseKVWidth == 256, "kGqaMuseKVWidth == 256");
    expect(kGqaMuseQkvGateWidth == 8704, "kGqaMuseQkvGateWidth == 8704");
    expect(kGqaMuseGateOffsetInQkv == 4608, "kGqaMuseGateOffsetInQkv == 4608");
    expect(kGqaMuseGateOffsetInQkv + kGqaMuseQWidth == kGqaMuseQkvGateWidth, "gate offset + Q width == 8704");
    expect(kGqaMuseSlidingWindow == 2048, "kGqaMuseSlidingWindow == 2048");
    expect(kGqaMuseDefaultPageTokens == 256, "kGqaMuseDefaultPageTokens == 256");
    expect(kGqaMuseMaxContext == 1048576, "kGqaMuseMaxContext == 1048576");
    expect_near(kGqaMuseRopeTheta, 500000.0f, 1e-3f, "kGqaMuseRopeTheta == 500000");
    expect_near(kGqaMuseRmsNormEps, 1.0e-5f, 1e-9f, "kGqaMuseRmsNormEps == 1e-5");
    expect_near(kGqaMusePostNormEps, 1.0e-8f, 1e-12f, "kGqaMusePostNormEps == 1e-8");
    expect_near(kGqaMuseQkScaleFactor, 3.87f, 1e-5f, "kGqaMuseQkScaleFactor == 3.87");
    expect_near(kGqaMuseAttnScale, 3.87f / std::sqrt(128.0f), 1e-6f,
                "kGqaMuseAttnScale == 3.87 / sqrt(128)");

    // DFlash2-16 constants
    expect(kGqaMuseDFlashNumLayers == 5, "kGqaMuseDFlashNumLayers == 5");
    expect(kGqaMuseDFlashNumQHeads == 32, "kGqaMuseDFlashNumQHeads == 32");
    expect(kGqaMuseDFlashNumKVHeads == 8, "kGqaMuseDFlashNumKVHeads == 8");
    expect(kGqaMuseDFlashGqaGroup == 4, "kGqaMuseDFlashGqaGroup == 4");
    expect(kGqaMuseDFlashHeadDim == 128, "kGqaMuseDFlashHeadDim == 128");
    expect(kGqaMuseDFlashBlockSize == 16, "kGqaMuseDFlashBlockSize == 16");
    expect(kGqaMuseDFlashSlidingWindow == 2048, "kGqaMuseDFlashSlidingWindow == 2048");

    // NVFP4 layout constants
    expect(kGqaNvfp4GroupSize == 16, "kGqaNvfp4GroupSize == 16");
    expect(kGqaNvfp4HeadDim == 128, "kGqaNvfp4HeadDim == 128");
    expect(kGqaNvfp4DataBytesPerHead == 64, "kGqaNvfp4DataBytesPerHead == 64");
    expect(kGqaNvfp4ScaleBytesPerHead == 8, "kGqaNvfp4ScaleBytesPerHead == 8");
    expect(kGqaNvfp4HalfBytes == 72, "kGqaNvfp4HalfBytes == 72");
    expect(kGqaNvfp4EntryBytes == 144, "kGqaNvfp4EntryBytes == 144");
    expect((kGqaNvfp4EntryBytes % 16) == 0, "NVFP4 entry 16B aligned");
    expect(kGqaNvfp4KDataOffset == 0, "kGqaNvfp4KDataOffset == 0");
    expect(kGqaNvfp4VDataOffset == 64, "kGqaNvfp4VDataOffset == 64");
    expect(kGqaNvfp4KScaleOffset == 128, "kGqaNvfp4KScaleOffset == 128");
    expect(kGqaNvfp4VScaleOffset == 136, "kGqaNvfp4VScaleOffset == 136");

    // Layer bijection across all 52 layers
    std::array<bool, kGqaMuseNumLocalLayers> local_seen{};
    std::array<bool, kGqaMuseNumGlobalLayers> global_seen{};
    int local_count = 0;
    int global_count = 0;
    for (int l = 0; l < kGqaMuseNumLayers; ++l) {
        const bool is_g = gqa_is_muse_global_layer(l);
        const bool is_l = gqa_is_muse_local_layer(l);
        expect(is_g != is_l, "layer " + std::to_string(l) + " must be exclusively local or global");
        expect(is_g == ((l % 4) == 3), "layer " + std::to_string(l) + " 3-local/1-global cadence");
        if (is_g) {
            const int gi = gqa_muse_global_layer_index(l);
            expect(gi == global_count, "global index monotonic at layer " + std::to_string(l));
            expect(gi >= 0 && gi < kGqaMuseNumGlobalLayers, "global index in range");
            expect(!global_seen[static_cast<size_t>(gi)], "global index unique");
            global_seen[static_cast<size_t>(gi)] = true;
            ++global_count;
        } else {
            const int li = gqa_muse_local_layer_index(l);
            expect(li == local_count, "local index monotonic at layer " + std::to_string(l));
            expect(li >= 0 && li < kGqaMuseNumLocalLayers, "local index in range");
            expect(!local_seen[static_cast<size_t>(li)], "local index unique");
            local_seen[static_cast<size_t>(li)] = true;
            ++local_count;
        }
    }
    expect(local_count == 39, "exactly 39 local layers");
    expect(global_count == 13, "exactly 13 global layers");
    for (bool seen : local_seen) expect(seen, "all 39 local indices covered");
    for (bool seen : global_seen) expect(seen, "all 13 global indices covered");

    // Out-of-range layer guards
    expect(!gqa_is_muse_global_layer(-1) && !gqa_is_muse_local_layer(-1), "layer -1 invalid");
    expect(!gqa_is_muse_global_layer(52) && !gqa_is_muse_local_layer(52), "layer 52 invalid");
}

// ============================================================================
// 2. KV View Strides & Page Byte Sizes
// ============================================================================
void test_kv_views_and_byte_sizes() {
    uint16_t dummy_k = 0;
    uint16_t dummy_v = 0;
    std::array<uint16_t, 8> dummy_pool{};
    std::array<uint8_t, 8> dummy_nvfp4{};
    std::array<int32_t, 16> dummy_pt{};

    // SwaRingKvView::make_separate (Muse Glimmer defaults)
    const SwaRingKvView swa_sep = SwaRingKvView::make_separate(
        &dummy_k, &dummy_v, kGqaMuseNumLocalLayers, 7);
    expect(swa_sep.k_base == &dummy_k && swa_sep.v_base == &dummy_v, "swa_sep bases");
    expect(swa_sep.num_kv_heads == 2 && swa_sep.head_dim == 128 && swa_sep.window_size == 2048,
           "swa_sep dims");
    expect(swa_sep.layer_idx == 7, "swa_sep layer_idx");
    expect(swa_sep.head_stride_elems == 128, "swa_sep head_stride");
    expect(swa_sep.token_stride_elems == 256, "swa_sep token_stride");
    expect(swa_sep.layer_stride_elems == 2048LL * 256LL, "swa_sep layer_stride");
    expect(swa_sep.slot_stride_elems == 39LL * 2048LL * 256LL, "swa_sep slot_stride");

    // SwaRingKvView::make_combined
    const SwaRingKvView swa_comb = SwaRingKvView::make_combined(
        dummy_pool.data(), kGqaMuseNumLocalLayers, 5);
    const int64_t swa_half = 2048LL * 2LL * 128LL;
    expect(swa_comb.k_base == dummy_pool.data(), "swa_comb k_base");
    expect(static_cast<uint16_t*>(swa_comb.v_base) - static_cast<uint16_t*>(swa_comb.k_base) ==
               swa_half,
           "swa_comb v_base offset == half_layer_elems");
    expect(swa_comb.layer_idx == 5, "swa_comb layer_idx");
    expect(swa_comb.layer_stride_elems == 2LL * swa_half, "swa_comb layer_stride");
    expect(swa_comb.slot_stride_elems == 39LL * 2LL * swa_half, "swa_comb slot_stride");

    // SwaRingKvView for DFlash2 (5 layers, 8 KV heads)
    const SwaRingKvView df_swa = SwaRingKvView::make_combined(
        dummy_pool.data(),
        kGqaMuseDFlashNumLayers,
        3,
        kGqaMuseDFlashSlidingWindow,
        kGqaMuseDFlashNumKVHeads,
        kGqaMuseDFlashHeadDim);
    const int64_t df_half = 2048LL * 8LL * 128LL;
    expect(df_swa.num_kv_heads == 8 && df_swa.head_dim == 128 && df_swa.window_size == 2048,
           "df_swa dims");
    expect(df_swa.token_stride_elems == 1024LL, "df_swa token_stride");
    expect(df_swa.layer_stride_elems == 2LL * df_half, "df_swa layer_stride");
    expect(df_swa.slot_stride_elems == 5LL * 2LL * df_half, "df_swa slot_stride");

    // PagedBf16KvView::make_combined == 3,407,872 B/page
    const PagedBf16KvView pg_bf16 = PagedBf16KvView::make_combined(
        dummy_pool.data(), dummy_pt.data(), 16, kGqaMuseNumGlobalLayers, 4);
    const int64_t pg_half = 256LL * 2LL * 128LL;
    expect(pg_bf16.page_table == dummy_pt.data() && pg_bf16.max_pages_per_seq == 16,
           "pg_bf16 page_table");
    expect(pg_bf16.layer_idx == 4, "pg_bf16 layer_idx");
    expect(static_cast<uint16_t*>(pg_bf16.v_base) - static_cast<uint16_t*>(pg_bf16.k_base) ==
               pg_half,
           "pg_bf16 v_base offset");
    expect(pg_bf16.layer_stride_elems == 2LL * pg_half, "pg_bf16 layer_stride");
    const size_t bf16_bytes_per_page =
        static_cast<size_t>(pg_bf16.page_stride_elems) * sizeof(uint16_t);
    expect(bf16_bytes_per_page == 3407872u,
           "PagedBf16KvView::make_combined == 3,407,872 B/page");

    // PagedBf16KvView::make_separate
    const PagedBf16KvView pg_sep = PagedBf16KvView::make_separate(
        &dummy_k, &dummy_v, dummy_pt.data(), 8, kGqaMuseNumGlobalLayers, 2);
    expect(pg_sep.k_base == &dummy_k && pg_sep.v_base == &dummy_v, "pg_sep bases");
    expect(static_cast<size_t>(pg_sep.page_stride_elems) * sizeof(uint16_t) == 1703936u,
           "pg_sep single pool == 1,703,936 B/page");

    // PagedNvfp4KvView::bytes_per_page == 958,464 B/page (3.556x smaller than BF16)
    const size_t nvfp4_bytes_per_page = PagedNvfp4KvView::bytes_per_page();
    expect(nvfp4_bytes_per_page == 958464u, "PagedNvfp4KvView::bytes_per_page == 958,464");
    const PagedNvfp4KvView pg_nv = PagedNvfp4KvView::make_default(
        dummy_nvfp4.data(), dummy_pt.data(), 16, kGqaMuseNumGlobalLayers, 12);
    expect(static_cast<size_t>(pg_nv.page_stride_bytes) == nvfp4_bytes_per_page,
           "pg_nv page_stride_bytes matches bytes_per_page()");
    expect(pg_nv.head_stride_bytes == 144, "pg_nv head_stride_bytes == 144");
    expect(pg_nv.token_stride_bytes == 288, "pg_nv token_stride_bytes == 288");
    expect(pg_nv.layer_stride_bytes == 256LL * 288LL, "pg_nv layer_stride_bytes");
    expect((pg_nv.head_stride_bytes % 16) == 0 && (pg_nv.token_stride_bytes % 16) == 0 &&
               (pg_nv.layer_stride_bytes % 16) == 0 && (pg_nv.page_stride_bytes % 16) == 0,
           "all NVFP4 strides are 16B aligned");
    const double ratio =
        static_cast<double>(bf16_bytes_per_page) / static_cast<double>(nvfp4_bytes_per_page);
    expect(std::fabs(ratio - (256.0 / 72.0)) < 1e-12, "BF16 / NVFP4 ratio == 256/72 (~3.556x)");
}

// ============================================================================
// 3. Split-K Planner & Workspace Sizing / 256B Alignment
// ============================================================================
void test_split_k_and_workspace() {
    expect(gqa_align_up(0) == 0, "align_up(0)");
    expect(gqa_align_up(1) == 256, "align_up(1)");
    expect(gqa_align_up(255) == 256, "align_up(255)");
    expect(gqa_align_up(256) == 256, "align_up(256)");
    expect(gqa_align_up(257) == 512, "align_up(257)");

    // Edge cases
    expect(plan_gqa_split_k(0, 2, 2048) == 1, "split_k zero tokens -> 1");
    expect(plan_gqa_split_k(1, 0, 2048) == 1, "split_k zero kv_heads -> 1");
    expect(plan_gqa_split_k(1, 2, 2048, 1) == 1, "split_k max_split_k=1 -> 1");

    const std::array<int, 6> batches = {1, 2, 4, 8, 16, 32};
    const std::array<int, 2> ks = {1, 16};
    const std::array<int, 5> kv_lens = {16, 128, 2048, 8192, 131072};

    for (int B : batches) {
        for (int K : ks) {
            int prev_sk = 0;
            for (int kv_len : kv_lens) {
                const int total_q = B * K;
                const int sk = plan_gqa_split_k(total_q, kGqaMuseNumKVHeads, kv_len, 64);
                const std::string tag = "B=" + std::to_string(B) + " K=" + std::to_string(K) +
                                        " kv=" + std::to_string(kv_len);
                expect(sk >= 1 && sk <= 64, tag + " in [1, 64]");
                expect(sk >= prev_sk, tag + " monotone non-decreasing in kv_len");
                const int max_useful = (kv_len + 63) / 64;
                expect(sk <= max_useful, tag + " respects min_tokens_per_split=64");
                prev_sk = sk;
            }
        }
    }

    // Spot-check exact SM120 wave math (188 SMs, KV=2)
    expect(plan_gqa_split_k(1, 2, 16, 64) == 1, "B=1,K=1,kv=16 -> 1");
    expect(plan_gqa_split_k(1, 2, 128, 64) == 2, "B=1,K=1,kv=128 -> 2");
    expect(plan_gqa_split_k(1, 2, 2048, 64) == 32, "B=1,K=1,kv=2048 -> 32");
    expect(plan_gqa_split_k(1, 2, 8192, 64) == 64, "B=1,K=1,kv=8192 -> capped 64");
    expect(plan_gqa_split_k(1, 2, 131072, 64) == 64, "B=1,K=1,kv=131072 -> capped 64");
    expect(plan_gqa_split_k(16, 2, 2048, 64) == 5, "B=16,K=1,kv=2048 -> 188/32=5");
    expect(plan_gqa_split_k(32, 2, 2048, 64) == 2, "B=32,K=1,kv=2048 -> 188/64=2");
    expect(plan_gqa_split_k(32, 2, 8192, 64) == 5, "B=32,K=1,kv=8192 -> 376/64=5");
    expect(plan_gqa_split_k(16, 2, 2048, 64) < plan_gqa_split_k(16, 2, 8192, 64),
           "B=16,K=1 jumps from 1-wave to 2-wave past 4096");
    // Saturates with B=16, K=16 (base_ctas = 512 >= 376)
    expect(plan_gqa_split_k(256, 2, 131072, 64) == 1, "B=16,K=16 saturates -> 1");
    // DFlash2: B=1, K=16, KV=8, ctx=2048 -> base_ctas=128, target=188 -> sk=1
    expect(plan_gqa_split_k(16, 8, 2048, 16) == 1, "DFlash2 B=1,K=16,KV=8 -> 1");

    // Workspace layout & 256B alignment
    expect(gqa_decode_workspace_bytes(0, 32, 128, 64) == 0, "ws zero max_m");
    expect(gqa_decode_workspace_bytes(16, 32, 128, 1) == 0, "ws max_split_k=1 -> 0");
    for (int max_m : {1, 7, 16, 64}) {
        for (int max_sk : {2, 16, 64}) {
            const GqaDecodeWorkspaceLayout l =
                compute_gqa_decode_workspace_layout(max_m, 32, 128, max_sk);
            const size_t q_splits =
                static_cast<size_t>(max_m) * 32u * static_cast<size_t>(max_sk);
            const size_t o_bytes = q_splits * 128u * sizeof(float);
            const size_t ml_bytes = q_splits * sizeof(float);
            expect(l.partial_o_offset == 0, "partial_o_offset == 0");
            expect((l.partial_o_offset % 256) == 0, "partial_o aligned 256B");
            expect((l.partial_m_offset % 256) == 0, "partial_m aligned 256B");
            expect((l.partial_l_offset % 256) == 0, "partial_l aligned 256B");
            expect((l.total_bytes % 256) == 0, "total_bytes aligned 256B");
            expect(l.partial_m_offset >= o_bytes, "partial_m does not overlap partial_o");
            expect(l.partial_l_offset >= l.partial_m_offset + ml_bytes,
                   "partial_l does not overlap partial_m");
            expect(l.total_bytes >= l.partial_l_offset + ml_bytes, "total covers partial_l");
            expect(gqa_decode_workspace_bytes(max_m, 32, 128, max_sk) == l.total_bytes,
                   "helper matches layout.total_bytes");
        }
    }
}

// ============================================================================
// 4. E4M3FN & NVFP4 Pack / Unpack CPU Tests
// ============================================================================
void test_nvfp4_pack_unpack() {
    // E4M3FN exhaustive round-trip
    for (int b = 0; b < 256; ++b) {
        const uint8_t ub = static_cast<uint8_t>(b);
        if ((ub & 0x7Fu) == 0x7Fu) {
            expect(std::isnan(gqa_e4m3fn_to_f32(ub)), "e4m3 NaN decode");
            expect((gqa_f32_to_e4m3fn(std::numeric_limits<float>::quiet_NaN()) & 0x7Fu) == 0x7Fu,
                   "e4m3 NaN encode");
            continue;
        }
        const float v = gqa_e4m3fn_to_f32(ub);
        expect(gqa_f32_to_e4m3fn(v) == ub, "e4m3 roundtrip byte=" + std::to_string(b));
    }

    std::array<float, 128> src{};
    std::array<float, 128> dst{};
    std::array<uint8_t, 64> data{};
    std::array<uint8_t, 8> scales{};

    // 4a. Exact round-trip on all 16 E2M1 representable values (scale = 1.0 -> 0x38)
    for (int g = 0; g < 8; ++g) {
        for (int i = 0; i < 16; ++i) {
            src[static_cast<size_t>(g * 16 + i)] = kGqaE2m1Lut[static_cast<size_t>(i)];
        }
    }
    gqa_nvfp4_pack_head_cpu(src.data(), data.data(), scales.data());
    gqa_nvfp4_unpack_head_cpu(data.data(), scales.data(), dst.data());
    for (int g = 0; g < 8; ++g) {
        expect(scales[static_cast<size_t>(g)] == 0x38u, "exact E2M1 scale == 1.0 (0x38)");
    }
    for (size_t i = 0; i < 128; ++i) {
        expect(dst[i] == src[i], "exact E2M1 round-trip elem=" + std::to_string(i));
        expect(std::signbit(dst[i]) == std::signbit(src[i]), "exact E2M1 sign bit preserved");
    }
    // Check nibble ordering (even in low nibble, odd in high nibble)
    expect((data[0] & 0x0Fu) == 0u && (data[0] >> 4) == 1u, "nibble layout byte 0");
    expect((data[3] & 0x0Fu) == 6u && (data[3] >> 4) == 7u, "nibble layout byte 3");
    expect((data[4] & 0x0Fu) == 8u && (data[4] >> 4) == 9u, "nibble layout byte 4 (-0,-0.5)");

    // 4b. RNE midpoint tie-breaking for scale = 1.0
    const std::array<float, 16> mids = {
        6.0f, 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f,
        -6.0f, -0.25f, -0.75f, -1.25f, -1.75f, -2.5f, -3.5f, -5.0f
    };
    const std::array<float, 16> mids_exp = {
        6.0f, 0.0f, 1.0f, 1.0f, 2.0f, 2.0f, 4.0f, 4.0f,
        -6.0f, -0.0f, -1.0f, -1.0f, -2.0f, -2.0f, -4.0f, -4.0f
    };
    src.fill(0.0f);
    for (size_t i = 0; i < 16; ++i) src[i] = mids[i];
    gqa_nvfp4_pack_head_cpu(src.data(), data.data(), scales.data());
    gqa_nvfp4_unpack_head_cpu(data.data(), scales.data(), dst.data());
    for (size_t i = 0; i < 16; ++i) {
        expect(dst[i] == mids_exp[i], "RNE midpoint tie elem=" + std::to_string(i));
    }

    // 4c. All zeros -> scale clamps to 0x01 (2^-9), unpacked values all zero
    src.fill(0.0f);
    gqa_nvfp4_pack_head_cpu(src.data(), data.data(), scales.data());
    gqa_nvfp4_unpack_head_cpu(data.data(), scales.data(), dst.data());
    for (int g = 0; g < 8; ++g) {
        expect(scales[static_cast<size_t>(g)] == 0x01u, "zero group clamps scale to 2^-9");
    }
    for (size_t i = 0; i < 128; ++i) {
        expect(dst[i] == 0.0f, "zero group unpacks to 0");
    }

    // 4d. NaN propagation (only affected group gets 0x7F and unpacks to NaN)
    src[21] = std::numeric_limits<float>::quiet_NaN();
    gqa_nvfp4_pack_head_cpu(src.data(), data.data(), scales.data());
    gqa_nvfp4_unpack_head_cpu(data.data(), scales.data(), dst.data());
    expect(scales[1] == 0x7Fu, "NaN group scale byte == 0x7F");
    expect(std::isnan(dst[16]) && std::isnan(dst[31]), "NaN group unpacks to NaN");
    expect(scales[0] == 0x01u && scales[2] == 0x01u, "clean neighbor groups unaffected");
    expect(dst[0] == 0.0f && dst[32] == 0.0f, "clean neighbor values unaffected");

    // 4e. Subnormals (tiny values without overflow/NaN)
    src.fill(1.0e-5f);
    gqa_nvfp4_pack_head_cpu(src.data(), data.data(), scales.data());
    gqa_nvfp4_unpack_head_cpu(data.data(), scales.data(), dst.data());
    for (int g = 0; g < 8; ++g) {
        expect(scales[static_cast<size_t>(g)] == 0x01u, "subnormal group scale == 0x01");
    }
    for (size_t i = 0; i < 128; ++i) {
        expect(std::isfinite(dst[i]) && dst[i] == 0.0f, "subnormal below 0.25*2^-9 rounds to 0");
    }
    // Just above half-step of min scale (0.5 * 2^-9 = 2^-10)
    src.fill(0.0012f);
    gqa_nvfp4_pack_head_cpu(src.data(), data.data(), scales.data());
    gqa_nvfp4_unpack_head_cpu(data.data(), scales.data(), dst.data());
    expect(scales[0] == 0x01u, "tiny representable group scale == 0x01");
    expect(std::fabs(dst[0] - std::ldexp(1.0f, -10)) < 1e-6f,
           "tiny representable value unpacks to 0.5 * 2^-9");

    // 4f. Large dynamic range across groups (isolation + saturation at 448.0 = 0x7E)
    src.fill(0.0f);
    for (int i = 0; i < 16; ++i) src[static_cast<size_t>(i)] = 0.05f * static_cast<float>(i - 8);
    for (int i = 0; i < 16; ++i) src[static_cast<size_t>(16 + i)] = 100.0f * (i % 2 ? 1.0f : -1.0f);
    for (int i = 0; i < 16; ++i) src[static_cast<size_t>(32 + i)] = 10000.0f;
    gqa_nvfp4_pack_head_cpu(src.data(), data.data(), scales.data());
    gqa_nvfp4_unpack_head_cpu(data.data(), scales.data(), dst.data());
    expect(scales[2] == 0x7Eu, "large group saturates scale to 448.0 (0x7E)");
    expect(dst[32] == 6.0f * 448.0f, "saturated group unpacks to 6 * 448 = 2688");
    // Group 0 still accurate despite group 2 having 10000.0
    const float g0_scale = gqa_e4m3fn_to_f32(scales[0]);
    for (int i = 0; i < 16; ++i) {
        expect(std::fabs(src[static_cast<size_t>(i)] - dst[static_cast<size_t>(i)]) <=
                   1.05f * g0_scale,
               "dynamic range isolation group 0");
    }

    // 4g. Random Gaussian vectors: cosine similarity > 0.99
    std::mt19937 rng(20261226u);
    std::normal_distribution<float> dist(0.0f, 1.5f);
    std::vector<float> all_src;
    std::vector<float> all_dst;
    for (int trial = 0; trial < 32; ++trial) {
        for (size_t i = 0; i < 128; ++i) src[i] = gqa_bf16_round(dist(rng));
        gqa_nvfp4_pack_head_cpu(src.data(), data.data(), scales.data());
        gqa_nvfp4_unpack_head_cpu(data.data(), scales.data(), dst.data());
        std::vector<float> vs(src.begin(), src.end());
        std::vector<float> vd(dst.begin(), dst.end());
        expect(cosine_sim(vs, vd) > 0.99,
               "NVFP4 Gaussian trial cosine > 0.99 (trial=" + std::to_string(trial) + ")");
        all_src.insert(all_src.end(), src.begin(), src.end());
        all_dst.insert(all_dst.end(), dst.begin(), dst.end());
        for (int g = 0; g < 8; ++g) {
            const uint8_t sf = scales[static_cast<size_t>(g)];
            expect(sf >= 1 && sf <= 0x7Eu, "finite positive scale on Gaussian");
            const float s = gqa_e4m3fn_to_f32(sf);
            for (int i = 0; i < 16; ++i) {
                const size_t idx = static_cast<size_t>(g * 16 + i);
                expect(std::fabs(src[idx] - dst[idx]) <= 1.05f * s,
                       "NVFP4 quant error <= 1.05 * scale");
            }
        }
    }
    expect(cosine_sim(all_src, all_dst) > 0.99, "NVFP4 aggregate Gaussian cosine > 0.99");
}

// ============================================================================
// 5. RMSNorm & Fused Post-Norm + Residual + Pre-Norm
// ============================================================================
void test_rmsnorm_and_fusion() {
    std::mt19937 rng(1337u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    const int M = 4;
    const int H = 128;
    std::vector<float> x(static_cast<size_t>(M * H));
    std::vector<float> y(static_cast<size_t>(M * H));
    std::vector<float> w_post(static_cast<size_t>(H));
    std::vector<float> w_pre(static_cast<size_t>(H));
    for (auto& v : x) v = dist(rng);
    for (auto& v : y) v = dist(rng) * 2.0f;
    for (auto& v : w_post) v = dist(rng) * 0.25f;
    for (auto& v : w_pre) v = dist(rng) * 0.25f;

    // 5a. RMSNorm: unit_offset=false vs true, eps=1e-5 vs 1e-8
    for (bool unit_off : {false, true}) {
        for (float eps : {1.0e-5f, 1.0e-8f}) {
            std::vector<float> out(static_cast<size_t>(M * H));
            gqa_rmsnorm_cpu(x.data(), w_post.data(), out.data(), M, H, eps, unit_off);

            // Cross-check weightless + manual formula
            std::vector<float> out_nw(static_cast<size_t>(M * H));
            gqa_rmsnorm_cpu(x.data(), nullptr, out_nw.data(), M, H, eps, unit_off);
            for (int t = 0; t < M; ++t) {
                double sq = 0.0;
                for (int h = 0; h < H; ++h) {
                    const float xv = x[static_cast<size_t>(t * H + h)];
                    sq += static_cast<double>(xv) * static_cast<double>(xv);
                }
                const float rms = std::sqrt(static_cast<float>(sq / H) + eps);
                double out_nw_sq = 0.0;
                for (int h = 0; h < H; ++h) {
                    const size_t idx = static_cast<size_t>(t * H + h);
                    const float w = unit_off ? (1.0f + w_post[static_cast<size_t>(h)])
                                             : w_post[static_cast<size_t>(h)];
                    expect_near(out[idx], (x[idx] / rms) * w, 1e-5f, "rmsnorm manual match");
                    out_nw_sq += static_cast<double>(out_nw[idx]) * static_cast<double>(out_nw[idx]);
                }
                expect_near(static_cast<float>(out_nw_sq / H), 1.0f, 1e-4f,
                            "weightless rmsnorm unit RMS");
            }
        }
    }

    // 5b. Fused post-norm + residual + optional pre-norm
    for (bool post_uo : {false, true}) {
        for (bool pre_uo : {false, true}) {
            for (bool with_norm_out : {false, true}) {
                for (bool round_bf16 : {false, true}) {
                    std::vector<float> x_fused = x;
                    std::vector<float> norm_out(static_cast<size_t>(M * H), 0.0f);
                    gqa_fused_post_norm_residual_pre_norm_cpu(
                        x_fused.data(),
                        y.data(),
                        w_post.data(),
                        w_pre.data(),
                        with_norm_out ? norm_out.data() : nullptr,
                        M,
                        H,
                        1.0e-8f,
                        1.0e-5f,
                        post_uo,
                        pre_uo,
                        round_bf16);

                    // Unfused reference
                    std::vector<float> y_norm(static_cast<size_t>(M * H));
                    gqa_rmsnorm_cpu(y.data(), w_post.data(), y_norm.data(), M, H, 1.0e-8f, post_uo);
                    std::vector<float> x_ref(static_cast<size_t>(M * H));
                    for (size_t i = 0; i < x_ref.size(); ++i) {
                        const float sum = x[i] + y_norm[i];
                        x_ref[i] = round_bf16 ? gqa_bf16_round(sum) : sum;
                    }
                    expect(max_abs_diff(x_fused, x_ref) <= 1e-5f, "fused residual matches unfused");
                    if (round_bf16) {
                        for (float v : x_fused) {
                            expect(v == gqa_bf16_round(v), "round_residual_bf16 exact BF16");
                        }
                    }
                    if (with_norm_out) {
                        std::vector<float> norm_ref(static_cast<size_t>(M * H));
                        gqa_rmsnorm_cpu(
                            x_ref.data(), w_pre.data(), norm_ref.data(), M, H, 1.0e-5f, pre_uo);
                        expect(max_abs_diff(norm_out, norm_ref) <= 1e-5f,
                               "fused norm_out matches standalone pre-norm");
                    }
                }
            }
        }
    }
}

// ============================================================================
// 6. QK Norm (None / RmsNorm / L2Norm) & RoPE (HalfSplit / Interleaved / NoPE)
// ============================================================================
void test_qk_norm_and_rope() {
    std::mt19937 rng(4242u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const int D = 128;

    std::vector<float> base(static_cast<size_t>(D));
    std::vector<float> w(static_cast<size_t>(D));
    for (auto& v : base) v = dist(rng);
    for (auto& v : w) v = 0.5f + dist(rng) * 0.2f;

    auto l2_norm = [](const std::vector<float>& v) -> double {
        double s = 0.0;
        for (float x : v) s += static_cast<double>(x) * static_cast<double>(x);
        return std::sqrt(s);
    };
    auto dot_vec = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        return s;
    };

    // 6a. Norm kinds without RoPE
    {
        std::vector<float> h_none = base;
        gqa_apply_qk_norm_rope_head_cpu(
            h_none.data(), D, GqaQkNormKind::None, kGqaMuseRmsNormEps, nullptr, false, 1.0f,
            false, 123, kGqaMuseRopeTheta, GqaRopeLayout::HalfSplit);
        expect(max_abs_diff(h_none, base) == 0.0f, "None norm + NoPE is exact identity");

        std::vector<float> h_scale = base;
        gqa_apply_qk_norm_rope_head_cpu(
            h_scale.data(), D, GqaQkNormKind::None, kGqaMuseRmsNormEps, nullptr, false,
            kGqaMuseQkScaleFactor, false, 123, kGqaMuseRopeTheta, GqaRopeLayout::HalfSplit);
        for (size_t i = 0; i < static_cast<size_t>(D); ++i) {
            expect_near(h_scale[i], base[i] * kGqaMuseQkScaleFactor, 1e-5f, "None norm scale");
        }

        std::vector<float> h_rms = base;
        gqa_apply_qk_norm_rope_head_cpu(
            h_rms.data(), D, GqaQkNormKind::RmsNorm, 1e-8f, nullptr, false, 1.0f,
            false, 999, kGqaMuseRopeTheta, GqaRopeLayout::HalfSplit);
        expect_near(static_cast<float>(l2_norm(h_rms)), std::sqrt(static_cast<float>(D)), 1e-3f,
                    "weightless RmsNorm has L2 norm sqrt(D)");

        std::vector<float> h_l2 = base;
        gqa_apply_qk_norm_rope_head_cpu(
            h_l2.data(), D, GqaQkNormKind::L2Norm, 1e-8f, nullptr, false, kGqaMuseQkScaleFactor,
            false, 999, kGqaMuseRopeTheta, GqaRopeLayout::HalfSplit);
        expect_near(static_cast<float>(l2_norm(h_l2)), kGqaMuseQkScaleFactor, 1e-4f,
                    "weightless L2Norm * 3.87 has L2 norm 3.87");
    }

    // 6b. NoPE invariance across positions and layouts
    for (GqaRopeLayout layout : {GqaRopeLayout::HalfSplit, GqaRopeLayout::Interleaved}) {
        std::vector<float> a = base;
        std::vector<float> b = base;
        gqa_apply_qk_norm_rope_head_cpu(
            a.data(), D, GqaQkNormKind::RmsNorm, kGqaMuseRmsNormEps, w.data(), true, 1.0f,
            false, 0, kGqaMuseRopeTheta, layout);
        gqa_apply_qk_norm_rope_head_cpu(
            b.data(), D, GqaQkNormKind::RmsNorm, kGqaMuseRmsNormEps, w.data(), true, 1.0f,
            false, 4097, kGqaMuseRopeTheta, layout);
        expect(max_abs_diff(a, b) == 0.0f, "NoPE invariant to position");
    }

    // 6c. RoPE position=0 identity, orthogonality (norm preservation), & relative shift invariance
    std::vector<float> other(static_cast<size_t>(D));
    for (auto& v : other) v = dist(rng);

    for (GqaRopeLayout layout : {GqaRopeLayout::HalfSplit, GqaRopeLayout::Interleaved}) {
        std::vector<float> h0 = base;
        gqa_apply_qk_norm_rope_head_cpu(
            h0.data(), D, GqaQkNormKind::None, kGqaMuseRmsNormEps, nullptr, false, 1.0f,
            true, 0, kGqaMuseRopeTheta, layout);
        expect(max_abs_diff(h0, base) == 0.0f, "RoPE position=0 exact identity");

        const double base_norm = l2_norm(base);
        for (int pos : {1, 7, 2047, 2048, 4097, 131072}) {
            std::vector<float> hr = base;
            gqa_apply_qk_norm_rope_head_cpu(
                hr.data(), D, GqaQkNormKind::None, kGqaMuseRmsNormEps, nullptr, false, 1.0f,
                true, pos, kGqaMuseRopeTheta, layout);
            expect_near(static_cast<float>(l2_norm(hr)), static_cast<float>(base_norm), 1e-4f,
                        "RoPE preserves L2 norm at pos=" + std::to_string(pos));
        }

        // Relative position invariance: <R(p+delta) q, R(p) k> == <R(delta) q, k>
        const int p = 317;
        const int delta = 19;
        std::vector<float> q_p = base;
        std::vector<float> k_p = other;
        std::vector<float> q_d = base;
        gqa_apply_qk_norm_rope_head_cpu(
            q_p.data(), D, GqaQkNormKind::None, kGqaMuseRmsNormEps, nullptr, false, 1.0f,
            true, p + delta, kGqaMuseRopeTheta, layout);
        gqa_apply_qk_norm_rope_head_cpu(
            k_p.data(), D, GqaQkNormKind::None, kGqaMuseRmsNormEps, nullptr, false, 1.0f,
            true, p, kGqaMuseRopeTheta, layout);
        gqa_apply_qk_norm_rope_head_cpu(
            q_d.data(), D, GqaQkNormKind::None, kGqaMuseRmsNormEps, nullptr, false, 1.0f,
            true, delta, kGqaMuseRopeTheta, layout);
        expect_near(static_cast<float>(dot_vec(q_p, k_p)),
                    static_cast<float>(dot_vec(q_d, other)),
                    1e-3f,
                    "RoPE relative position dot-product invariance");
    }
}

// ============================================================================
// 7. gqa_attention_seq_cpu (Causal, SWA Boundary, Incremental, Gated, Bidir)
// ============================================================================
void test_attention_seq_cpu() {
    std::mt19937 rng(98765u);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    const float scale = 0.08838834764831845f;

    // 7a. Single-token attention returns V[0] (and gated variants)
    {
        const int Q = 32, KV = 2, D = 128;
        std::vector<float> q(static_cast<size_t>(Q * D));
        std::vector<float> k(static_cast<size_t>(KV * D));
        std::vector<float> v(static_cast<size_t>(KV * D));
        std::vector<float> g(static_cast<size_t>(Q * D));
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        for (auto& x : g) x = dist(rng) * 2.0f;

        std::vector<float> o_none(static_cast<size_t>(Q * D));
        std::vector<float> o_sig(static_cast<size_t>(Q * D));
        std::vector<float> o_silu(static_cast<size_t>(Q * D));
        gqa_attention_seq_cpu(q.data(), k.data(), v.data(), nullptr, o_none.data(),
                              1, 1, Q, KV, D, scale, 0, GqaGateActivation::None, true);
        gqa_attention_seq_cpu(q.data(), k.data(), v.data(), g.data(), o_sig.data(),
                              1, 1, Q, KV, D, scale, 0, GqaGateActivation::Sigmoid, true);
        gqa_attention_seq_cpu(q.data(), k.data(), v.data(), g.data(), o_silu.data(),
                              1, 1, Q, KV, D, scale, 0, GqaGateActivation::SiLU, true);

        const int group = Q / KV;
        for (int qh = 0; qh < Q; ++qh) {
            const int kvh = qh / group;
            for (int d = 0; d < D; ++d) {
                const size_t oi = static_cast<size_t>(qh * D + d);
                const float vv = v[static_cast<size_t>(kvh * D + d)];
                expect_near(o_none[oi], vv, 1e-6f, "single token returns V");
                expect_near(o_sig[oi], vv * gqa_gate_act_cpu(g[oi], GqaGateActivation::Sigmoid),
                            1e-6f, "single token Sigmoid gate");
                expect_near(o_silu[oi], vv * gqa_gate_act_cpu(g[oi], GqaGateActivation::SiLU),
                            1e-6f, "single token SiLU gate");
            }
        }
    }

    // 7b. Causal mask & incremental prefill (kv_len > q_len)
    {
        const int Q = 8, KV = 2, D = 32;
        const int q_len = 5, kv_len = 12;
        std::vector<float> q(static_cast<size_t>(q_len * Q * D));
        std::vector<float> k(static_cast<size_t>(kv_len * KV * D));
        std::vector<float> v(static_cast<size_t>(kv_len * KV * D));
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);

        std::vector<float> o_ref(static_cast<size_t>(q_len * Q * D));
        gqa_attention_seq_cpu(q.data(), k.data(), v.data(), nullptr, o_ref.data(),
                              q_len, kv_len, Q, KV, D, scale, 0, GqaGateActivation::None, true);

        // Perturb token 9 (q_pos of qi=0 is 7, qi=1 is 8, qi=2 is 9).
        std::vector<float> k_pert = k;
        std::vector<float> v_pert = v;
        for (int i = 0; i < KV * D; ++i) {
            k_pert[static_cast<size_t>(9 * KV * D + i)] += 3.0f;
            v_pert[static_cast<size_t>(9 * KV * D + i)] += 5.0f;
        }
        std::vector<float> o_pert(static_cast<size_t>(q_len * Q * D));
        gqa_attention_seq_cpu(q.data(), k_pert.data(), v_pert.data(), nullptr, o_pert.data(),
                              q_len, kv_len, Q, KV, D, scale, 0, GqaGateActivation::None, true);
        for (int qi = 0; qi < q_len; ++qi) {
            const size_t beg = static_cast<size_t>(qi * Q * D);
            const size_t end = static_cast<size_t>((qi + 1) * Q * D);
            std::vector<float> a(o_ref.begin() + static_cast<std::ptrdiff_t>(beg),
                                 o_ref.begin() + static_cast<std::ptrdiff_t>(end));
            std::vector<float> b(o_pert.begin() + static_cast<std::ptrdiff_t>(beg),
                                 o_pert.begin() + static_cast<std::ptrdiff_t>(end));
            const float diff = max_abs_diff(a, b);
            if (qi < 2) {
                expect(diff == 0.0f, "causal mask blocks future token 9 for qi=" + std::to_string(qi));
            } else {
                expect(diff > 1e-3f, "token 9 visible for qi=" + std::to_string(qi));
            }
        }

        // Bidirectional (causal=false) makes token 9 visible to ALL queries including qi=0!
        std::vector<float> bi_ref(static_cast<size_t>(q_len * Q * D));
        std::vector<float> bi_pert(static_cast<size_t>(q_len * Q * D));
        gqa_attention_seq_cpu(q.data(), k.data(), v.data(), nullptr, bi_ref.data(),
                              q_len, kv_len, Q, KV, D, scale, 0, GqaGateActivation::None, false);
        gqa_attention_seq_cpu(q.data(), k_pert.data(), v_pert.data(), nullptr, bi_pert.data(),
                              q_len, kv_len, Q, KV, D, scale, 0, GqaGateActivation::None, false);
        expect(max_abs_diff(std::vector<float>(bi_ref.begin(), bi_ref.begin() + Q * D),
                            std::vector<float>(bi_pert.begin(), bi_pert.begin() + Q * D)) > 1e-3f,
               "bidirectional causal=false sees future tokens");
    }

    // 7c. Exact SWA-2048 window boundary: q_pos = 2047, 2048, 2049
    {
        const int Q = 4, KV = 2, D = 16;
        const int q_len = 3, kv_len = 2050; // q_pos = {2047, 2048, 2049}
        std::vector<float> q(static_cast<size_t>(q_len * Q * D));
        std::vector<float> k(static_cast<size_t>(kv_len * KV * D));
        std::vector<float> v(static_cast<size_t>(kv_len * KV * D));
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);

        std::vector<float> o_ref(static_cast<size_t>(q_len * Q * D));
        gqa_attention_seq_cpu(q.data(), k.data(), v.data(), nullptr, o_ref.data(),
                              q_len, kv_len, Q, KV, D, scale, kGqaMuseSlidingWindow,
                              GqaGateActivation::None, true);

        // Perturb token 0: visible ONLY to q_pos=2047 (qi=0), evicted for 2048 & 2049!
        {
            std::vector<float> v_p0 = v;
            for (int i = 0; i < KV * D; ++i) v_p0[static_cast<size_t>(i)] += 100.0f;
            std::vector<float> o_p0(static_cast<size_t>(q_len * Q * D));
            gqa_attention_seq_cpu(q.data(), k.data(), v_p0.data(), nullptr, o_p0.data(),
                                  q_len, kv_len, Q, KV, D, scale, kGqaMuseSlidingWindow,
                                  GqaGateActivation::None, true);
            auto slice_diff = [&](int qi) {
                const std::ptrdiff_t beg = static_cast<std::ptrdiff_t>(qi * Q * D);
                return max_abs_diff(
                    std::vector<float>(o_ref.begin() + beg, o_ref.begin() + beg + Q * D),
                    std::vector<float>(o_p0.begin() + beg, o_p0.begin() + beg + Q * D));
            };
            expect(slice_diff(0) > 1e-3f, "SWA q_pos=2047 sees token 0");
            expect(slice_diff(1) == 0.0f, "SWA q_pos=2048 evicts token 0");
            expect(slice_diff(2) == 0.0f, "SWA q_pos=2049 evicts token 0");
        }

        // Perturb token 1: visible to q_pos=2047 & 2048, evicted for q_pos=2049!
        {
            std::vector<float> v_p1 = v;
            for (int i = 0; i < KV * D; ++i) v_p1[static_cast<size_t>(KV * D + i)] += 100.0f;
            std::vector<float> o_p1(static_cast<size_t>(q_len * Q * D));
            gqa_attention_seq_cpu(q.data(), k.data(), v_p1.data(), nullptr, o_p1.data(),
                                  q_len, kv_len, Q, KV, D, scale, kGqaMuseSlidingWindow,
                                  GqaGateActivation::None, true);
            auto slice_diff = [&](int qi) {
                const std::ptrdiff_t beg = static_cast<std::ptrdiff_t>(qi * Q * D);
                return max_abs_diff(
                    std::vector<float>(o_ref.begin() + beg, o_ref.begin() + beg + Q * D),
                    std::vector<float>(o_p1.begin() + beg, o_p1.begin() + beg + Q * D));
            };
            expect(slice_diff(0) > 1e-3f, "SWA q_pos=2047 sees token 1");
            expect(slice_diff(1) > 1e-3f, "SWA q_pos=2048 sees token 1");
            expect(slice_diff(2) == 0.0f, "SWA q_pos=2049 evicts token 1");
        }
    }

    // 7d. Gated attention matches out_nogate * act(gate)
    {
        const int Q = 32, KV = 2, D = 128;
        const int q_len = 4, kv_len = 16;
        std::vector<float> q(static_cast<size_t>(q_len * Q * D));
        std::vector<float> k(static_cast<size_t>(kv_len * KV * D));
        std::vector<float> v(static_cast<size_t>(kv_len * KV * D));
        std::vector<float> g(static_cast<size_t>(q_len * Q * D));
        for (auto& x : q) x = dist(rng);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        for (auto& x : g) x = dist(rng) * 2.0f;

        std::vector<float> o_none(static_cast<size_t>(q_len * Q * D));
        std::vector<float> o_sig(static_cast<size_t>(q_len * Q * D));
        std::vector<float> o_silu(static_cast<size_t>(q_len * Q * D));
        gqa_attention_seq_cpu(q.data(), k.data(), v.data(), nullptr, o_none.data(),
                              q_len, kv_len, Q, KV, D, scale, 0, GqaGateActivation::None, true);
        gqa_attention_seq_cpu(q.data(), k.data(), v.data(), g.data(), o_sig.data(),
                              q_len, kv_len, Q, KV, D, scale, 0, GqaGateActivation::Sigmoid, true);
        gqa_attention_seq_cpu(q.data(), k.data(), v.data(), g.data(), o_silu.data(),
                              q_len, kv_len, Q, KV, D, scale, 0, GqaGateActivation::SiLU, true);
        for (size_t i = 0; i < o_none.size(); ++i) {
            expect_near(o_sig[i], o_none[i] * gqa_gate_act_cpu(g[i], GqaGateActivation::Sigmoid),
                        1e-6f, "gated seq Sigmoid");
            expect_near(o_silu[i], o_none[i] * gqa_gate_act_cpu(g[i], GqaGateActivation::SiLU),
                        1e-6f, "gated seq SiLU");
        }
    }
}

// ============================================================================
// 8. gqa_residual_add_rmsnorm_cpu (bias, optional norm_out, unit_offset)
// ============================================================================
void test_residual_add_rmsnorm_cpu() {
    std::mt19937 rng(20261229u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // Exercise both a compact hidden size and the gpt-oss hidden size (2880).
    struct ShapeCase {
        int M;
        int H;
    };
    const std::array<ShapeCase, 2> shapes = {{{4, 128}, {3, 2880}}};
    for (const ShapeCase& sc : shapes) {
        const int M = sc.M;
        const int H = sc.H;
        const size_t total = static_cast<size_t>(M) * static_cast<size_t>(H);
        std::vector<float> x0(total);
        std::vector<float> y(total);
        std::vector<float> bias(static_cast<size_t>(H));
        std::vector<float> weight(static_cast<size_t>(H));
        for (float& v : x0) v = dist(rng);
        for (float& v : y) v = dist(rng) * 1.5f;
        for (float& v : bias) v = dist(rng) * 0.5f;
        for (float& v : weight) v = 0.8f + dist(rng) * 0.2f;

        for (bool with_bias : {false, true}) {
            for (bool with_norm_out : {false, true}) {
                for (bool unit_offset : {false, true}) {
                    for (bool round_bf16 : {false, true}) {
                        std::vector<float> x_got = x0;
                        std::vector<float> norm_got(total, -123.0f);
                        gqa_residual_add_rmsnorm_cpu(
                            x_got.data(),
                            y.data(),
                            with_bias ? bias.data() : nullptr,
                            weight.data(),
                            with_norm_out ? norm_got.data() : nullptr,
                            M,
                            H,
                            kGqaDefaultRmsNormEps,
                            unit_offset,
                            round_bf16);

                        std::vector<float> x_ref(total);
                        for (int t = 0; t < M; ++t) {
                            for (int h = 0; h < H; ++h) {
                                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(H) +
                                                   static_cast<size_t>(h);
                                float sum = x0[idx] + y[idx] +
                                            (with_bias ? bias[static_cast<size_t>(h)] : 0.0f);
                                if (round_bf16) {
                                    sum = gqa_bf16_round(sum);
                                }
                                x_ref[idx] = sum;
                            }
                        }

                        expect(max_abs_diff(x_got, x_ref) <= 1e-6f,
                               "residual_add_rmsnorm residual matches reference (H=" +
                                   std::to_string(H) + ")");
                        if (round_bf16) {
                            for (float v : x_got) {
                                expect(v == gqa_bf16_round(v),
                                       "residual_add_rmsnorm BF16 rounding preserved");
                            }
                        }

                        if (with_norm_out) {
                            std::vector<float> norm_ref(total);
                            gqa_rmsnorm_cpu(
                                x_ref.data(),
                                weight.data(),
                                norm_ref.data(),
                                M,
                                H,
                                kGqaDefaultRmsNormEps,
                                unit_offset);
                            expect(max_abs_diff(norm_got, norm_ref) <= 1e-5f,
                                   "residual_add_rmsnorm norm_out matches standalone RMSNorm");
                        } else {
                            // Caller-provided buffer was not passed; sentinel remains untouched.
                            expect(norm_got[0] == -123.0f,
                                   "residual_add_rmsnorm skips norm_out when null");
                        }
                    }
                }
            }
        }

        // Verify weightless RMSNorm (weight == nullptr) uses unit scale.
        std::vector<float> x_nw = x0;
        std::vector<float> norm_nw(total, 0.0f);
        gqa_residual_add_rmsnorm_cpu(
            x_nw.data(),
            y.data(),
            bias.data(),
            nullptr,
            norm_nw.data(),
            M,
            H,
            kGqaDefaultRmsNormEps,
            false,
            false);
        std::vector<float> norm_nw_ref(total, 0.0f);
        gqa_rmsnorm_cpu(x_nw.data(), nullptr, norm_nw_ref.data(), M, H, kGqaDefaultRmsNormEps, false);
        expect(max_abs_diff(norm_nw, norm_nw_ref) <= 1e-5f,
               "residual_add_rmsnorm weightless matches standalone RMSNorm");
    }
}

// ============================================================================
// 9. gqa_attention_seq_cpu with learnable attn_sinks & SWA-128 boundaries
// ============================================================================
void test_attention_sinks_and_swa128_cpu() {
    std::mt19937 rng(77777u);
    std::normal_distribution<float> dist(0.0f, 0.6f);

    const int Q = 16;
    const int KV = 2; // GQA 8:1 matching gpt-oss
    const int D = 64;
    const float scale = 0.125f; // 1 / sqrt(64)

    // 9a. Single-token analytical sink attenuation: out = V[0] * sigmoid(score - sink).
    {
        std::vector<float> q(static_cast<size_t>(Q * D));
        std::vector<float> k(static_cast<size_t>(KV * D));
        std::vector<float> v(static_cast<size_t>(KV * D));
        std::vector<float> sinks(static_cast<size_t>(Q));
        for (float& x : q) x = dist(rng);
        for (float& x : k) x = dist(rng);
        for (float& x : v) x = dist(rng) + 0.5f;
        for (int h = 0; h < Q; ++h) {
            sinks[static_cast<size_t>(h)] = -4.0f + 0.6f * static_cast<float>(h);
        }

        std::vector<float> out(static_cast<size_t>(Q * D));
        gqa_attention_seq_cpu(
            q.data(), k.data(), v.data(), nullptr, out.data(),
            1, 1, Q, KV, D, scale, 0, GqaGateActivation::None, true, sinks.data());

        const int group = Q / KV;
        for (int qh = 0; qh < Q; ++qh) {
            const int kvh = qh / group;
            double dot = 0.0;
            for (int d = 0; d < D; ++d) {
                dot += static_cast<double>(q[static_cast<size_t>(qh * D + d)]) *
                       static_cast<double>(k[static_cast<size_t>(kvh * D + d)]);
            }
            const double score = dot * static_cast<double>(scale);
            const double diff = score - static_cast<double>(sinks[static_cast<size_t>(qh)]);
            const float expected_weight = static_cast<float>(1.0 / (1.0 + std::exp(-diff)));
            for (int d = 0; d < D; ++d) {
                const float expected = v[static_cast<size_t>(kvh * D + d)] * expected_weight;
                expect_near(out[static_cast<size_t>(qh * D + d)], expected, 1e-5f,
                            "single-token sink weight matches analytical sigmoid");
            }
        }
    }

    // 9b. Multi-token smooth suppression with increasing sink & negative sink baseline parity.
    {
        const int q_len = 4;
        const int kv_len = 16;
        std::vector<float> q(static_cast<size_t>(q_len * Q * D));
        std::vector<float> k(static_cast<size_t>(kv_len * KV * D));
        std::vector<float> v(static_cast<size_t>(kv_len * KV * D));
        for (float& x : q) x = dist(rng);
        for (float& x : k) x = dist(rng);
        for (float& x : v) x = dist(rng) + 0.3f;

        std::vector<float> o_nosink(static_cast<size_t>(q_len * Q * D));
        gqa_attention_seq_cpu(
            q.data(), k.data(), v.data(), nullptr, o_nosink.data(),
            q_len, kv_len, Q, KV, D, scale, 0, GqaGateActivation::None, true, nullptr);

        // Strongly negative sink must match the no-sink baseline closely.
        std::vector<float> neg_sinks(static_cast<size_t>(Q), -100.0f);
        std::vector<float> o_neg(static_cast<size_t>(q_len * Q * D));
        gqa_attention_seq_cpu(
            q.data(), k.data(), v.data(), nullptr, o_neg.data(),
            q_len, kv_len, Q, KV, D, scale, 0, GqaGateActivation::None, true, neg_sinks.data());
        expect(max_abs_diff(o_neg, o_nosink) <= 1e-6f,
               "large negative attn_sinks matches no-sink baseline");

        // Large positive sink must suppress all attention outputs smoothly toward zero.
        std::vector<float> pos_sinks(static_cast<size_t>(Q), 100.0f);
        std::vector<float> o_pos(static_cast<size_t>(q_len * Q * D));
        gqa_attention_seq_cpu(
            q.data(), k.data(), v.data(), nullptr, o_pos.data(),
            q_len, kv_len, Q, KV, D, scale, 0, GqaGateActivation::None, true, pos_sinks.data());
        float max_pos_out = 0.0f;
        for (float x : o_pos) max_pos_out = std::max(max_pos_out, std::fabs(x));
        expect(max_pos_out < 1e-6f, "large positive attn_sinks suppresses output near zero");

        // Monotonic smooth suppression across intermediate sink logits.
        const std::array<float, 5> sink_levels = {-10.0f, 0.0f, 2.0f, 5.0f, 15.0f};
        double prev_norm = std::numeric_limits<double>::infinity();
        for (float s_val : sink_levels) {
            std::vector<float> sinks(static_cast<size_t>(Q), s_val);
            std::vector<float> o_lvl(static_cast<size_t>(q_len * Q * D));
            gqa_attention_seq_cpu(
                q.data(), k.data(), v.data(), nullptr, o_lvl.data(),
                q_len, kv_len, Q, KV, D, scale, 0, GqaGateActivation::None, true, sinks.data());
            double sq = 0.0;
            for (float x : o_lvl) sq += static_cast<double>(x) * static_cast<double>(x);
            const double norm = std::sqrt(sq);
            expect(norm < prev_norm, "increasing attn_sinks monotonically reduces output norm");
            prev_norm = norm;
        }

        // Mixed per-head sinks: even heads suppressed (+100), odd heads match no-sink (-100).
        std::vector<float> mixed_sinks(static_cast<size_t>(Q));
        for (int h = 0; h < Q; ++h) {
            mixed_sinks[static_cast<size_t>(h)] = (h % 2 == 0) ? 100.0f : -100.0f;
        }
        std::vector<float> o_mixed(static_cast<size_t>(q_len * Q * D));
        gqa_attention_seq_cpu(
            q.data(), k.data(), v.data(), nullptr, o_mixed.data(),
            q_len, kv_len, Q, KV, D, scale, 0, GqaGateActivation::None, true, mixed_sinks.data());
        for (int qi = 0; qi < q_len; ++qi) {
            for (int qh = 0; qh < Q; ++qh) {
                const size_t base = (static_cast<size_t>(qi) * static_cast<size_t>(Q) +
                                     static_cast<size_t>(qh)) *
                                    static_cast<size_t>(D);
                for (int d = 0; d < D; ++d) {
                    if (qh % 2 == 0) {
                        expect(std::fabs(o_mixed[base + static_cast<size_t>(d)]) < 1e-6f,
                               "mixed sink even head suppressed");
                    } else {
                        expect_near(o_mixed[base + static_cast<size_t>(d)],
                                    o_nosink[base + static_cast<size_t>(d)], 1e-6f,
                                    "mixed sink odd head matches no-sink");
                    }
                }
            }
        }
    }

    // 9c. SWA-128 window boundary at pos = 127, 128, 129 with non-null attn_sinks.
    {
        constexpr int kSwa128 = 128;
        const int q_len = 3;
        const int kv_len = 130; // q_pos = {127, 128, 129}
        std::vector<float> q(static_cast<size_t>(q_len * Q * D));
        std::vector<float> k(static_cast<size_t>(kv_len * KV * D));
        std::vector<float> v(static_cast<size_t>(kv_len * KV * D));
        std::vector<float> sinks(static_cast<size_t>(Q));
        for (float& x : q) x = dist(rng);
        for (float& x : k) x = dist(rng);
        for (float& x : v) x = dist(rng);
        for (int h = 0; h < Q; ++h) {
            sinks[static_cast<size_t>(h)] = 0.5f + 0.1f * static_cast<float>(h);
        }

        std::vector<float> o_ref(static_cast<size_t>(q_len * Q * D));
        gqa_attention_seq_cpu(
            q.data(), k.data(), v.data(), nullptr, o_ref.data(),
            q_len, kv_len, Q, KV, D, scale, kSwa128, GqaGateActivation::None, true, sinks.data());

        auto perturb_v_and_diff = [&](int k_pos) {
            std::vector<float> v_pert = v;
            const size_t k_off = static_cast<size_t>(k_pos) * static_cast<size_t>(KV * D);
            for (int i = 0; i < KV * D; ++i) {
                v_pert[k_off + static_cast<size_t>(i)] += 50.0f;
            }
            std::vector<float> o_pert(static_cast<size_t>(q_len * Q * D));
            gqa_attention_seq_cpu(
                q.data(), k.data(), v_pert.data(), nullptr, o_pert.data(),
                q_len, kv_len, Q, KV, D, scale, kSwa128, GqaGateActivation::None, true, sinks.data());
            std::array<float, 3> diffs{};
            for (int qi = 0; qi < 3; ++qi) {
                const std::ptrdiff_t beg = static_cast<std::ptrdiff_t>(qi * Q * D);
                diffs[static_cast<size_t>(qi)] = max_abs_diff(
                    std::vector<float>(o_ref.begin() + beg, o_ref.begin() + beg + Q * D),
                    std::vector<float>(o_pert.begin() + beg, o_pert.begin() + beg + Q * D));
            }
            return diffs;
        };

        // Token 0: inside [0..127] for pos=127, outside [1..128] for pos=128 and [2..129] for pos=129.
        const auto d0 = perturb_v_and_diff(0);
        expect(d0[0] > 1e-3f, "SWA-128 pos=127 attends to token 0");
        expect(d0[1] == 0.0f, "SWA-128 pos=128 evicts token 0");
        expect(d0[2] == 0.0f, "SWA-128 pos=129 evicts token 0");

        // Token 1: visible to pos=127 and pos=128, evicted at pos=129.
        const auto d1 = perturb_v_and_diff(1);
        expect(d1[0] > 1e-3f, "SWA-128 pos=127 attends to token 1");
        expect(d1[1] > 1e-3f, "SWA-128 pos=128 attends to token 1");
        expect(d1[2] == 0.0f, "SWA-128 pos=129 evicts token 1");

        // Token 2: visible to all three positions (127, 128, 129).
        const auto d2 = perturb_v_and_diff(2);
        expect(d2[0] > 1e-3f, "SWA-128 pos=127 attends to token 2");
        expect(d2[1] > 1e-3f, "SWA-128 pos=128 attends to token 2");
        expect(d2[2] > 1e-3f, "SWA-128 pos=129 attends to token 2");

        // Token 129: future for pos=127 and pos=128, visible only to pos=129.
        const auto d129 = perturb_v_and_diff(129);
        expect(d129[0] == 0.0f, "SWA-128 pos=127 masks future token 129");
        expect(d129[1] == 0.0f, "SWA-128 pos=128 masks future token 129");
        expect(d129[2] > 1e-3f, "SWA-128 pos=129 attends to token 129");
    }
}

} // namespace

int main() {
    test_constants_and_layers();
    test_kv_views_and_byte_sizes();
    test_split_k_and_workspace();
    test_nvfp4_pack_unpack();
    test_rmsnorm_and_fusion();
    test_qk_norm_and_rope();
    test_attention_seq_cpu();
    test_residual_add_rmsnorm_cpu();
    test_attention_sinks_and_swa128_cpu();

    if (g_failures != 0) {
        std::cerr << "[engine_gqa_test] FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "[engine_gqa_test] ALL TESTS PASSED.\n";
    return 0;
}
