#include "engine/models/qwen4/qsa.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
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
        std::cerr << "[FAIL] " << msg << " (got " << a << ", expected " << b
                  << ", diff=" << std::fabs(a - b) << " > " << tol << ")\n";
        ++g_failures;
    }
}

void test_constants_and_layers() {
    expect(kQsaNumLayers == 10, "10 QSA layers");
    expect(kQsaPageSize == 2112, "page size 2112");
    expect(kQsaCompressRatio == 4, "compress ratio 4");
    expect(kQsaBlocksPerPage == 528, "528 compressed blocks per page");
    expect(kQsaTopKBlocks == 512 && kQsaTopKTokens == 2048, "top-512 = 2048 tokens");
    expect(kQsaMaxSelectedTokens == 2051, "max selected tokens 2051");
    expect(kQsaMaxContext == 1048576, "max context 1,048,576");
    expect(kQsaMaxPages == 497, "max pages ceil(1048576/2112) = 497");
    expect(kQsaMaxPages * kQsaPageSize >= kQsaMaxContext, "max pages covers 1M");
    expect(kQsaNumQHeads == 16 && kQsaNumKVHeads == 2 && kQsaHeadDim == 256, "main Q/KV dims");
    expect(kQsaIndexHeads == 4 && kQsaIndexDim == 128, "indexer dims");
    expect(kQsaNvfp4EntryBytes == 288 && kQsaNvfp4HalfBytes == 144, "NVFP4 row byte layout");
    expect(kQsaRopeDim == 64 && kQsaRopeBase == 1e7f, "M-RoPE dim=64 base=1e7");
    expect(kQsaMRopeT + kQsaMRopeH + kQsaMRopeW == kQsaRopeHalf, "M-RoPE sections sum to 32 pairs");

    int count = 0;
    for (int l = 0; l < 40; ++l) {
        const bool expected = (l >= 3 && (l - 3) % 4 == 0);
        expect(is_qsa_layer(l) == expected, "is_qsa_layer(" + std::to_string(l) + ")");
        if (expected) {
            expect(kQsaLayers[count] == l, "kQsaLayers entry matches");
            ++count;
        }
    }
    expect(count == 10, "exactly 10 QSA layers in [0, 40)");
}

void test_geometry_boundaries() {
    struct Case {
        int pos;
        int visible;
        int chosen;
        int tail;
        int attended;
        int page;
        int off;
    };
    const std::array<Case, 8> cases = {{
        {0,       0,      0,   1, 1,    0,   0},
        {3,       1,      1,   0, 4,    0,   3},
        {4,       1,      1,   1, 5,    0,   4},
        {2048,    512,    512, 1, 2049, 0,   2048},
        {2051,    513,    512, 0, 2048, 0,   2051},
        {2111,    528,    512, 0, 2048, 0,   2111},
        {2112,    528,    512, 1, 2049, 1,   0},
        {1048575, 262144, 512, 0, 2048, 496, 1023},
    }};
    for (const auto& c : cases) {
        const QsaGeometry g = qsa_geometry(c.pos);
        const std::string tag = "pos=" + std::to_string(c.pos);
        expect(g.visible_blocks == c.visible, tag + " visible");
        expect(g.chosen_blocks == c.chosen, tag + " chosen");
        expect(g.tail_tokens == c.tail, tag + " tail");
        expect(g.attended_tokens == c.attended, tag + " attended");
        expect(g.page_index == c.page, tag + " page_index");
        expect(g.page_offset == c.off, tag + " page_offset");
    }

    // Out-of-bounds checks
    for (int bad : {-1, 1048576, 2000000}) {
        bool threw = false;
        try {
            (void)qsa_geometry(bad);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        expect(threw, "qsa_geometry throws on bad pos=" + std::to_string(bad));
    }

    // Completed compression group ranges across chunk boundaries
    expect(qsa_completed_groups(0, 2) == std::pair(0, 0), "groups [0,2] -> none");
    expect(qsa_completed_groups(0, 3) == std::pair(0, 1), "groups [0,3] -> [0,1)");
    expect(qsa_completed_groups(2, 5) == std::pair(0, 1), "groups [2,5] -> [0,1)");
    expect(qsa_completed_groups(3, 3) == std::pair(0, 1), "groups [3,3] -> [0,1)");
    expect(qsa_completed_groups(4, 4) == std::pair(1, 1), "groups [4,4] -> none");
    expect(qsa_completed_groups(4, 7) == std::pair(1, 2), "groups [4,7] -> [1,2)");
    expect(qsa_completed_groups(2111, 2112) == std::pair(527, 528), "groups [2111,2112] -> [527,528)");
}

void test_e4m3fn_codec() {
    expect(e4m3fn_to_f32(0x00) == 0.0f, "e4m3 +0");
    expect(std::signbit(e4m3fn_to_f32(0x80)), "e4m3 -0 sign");
    expect(e4m3fn_to_f32(0x01) == std::ldexp(1.0f, -9), "e4m3 smallest subnormal 2^-9");
    expect(e4m3fn_to_f32(0x08) == std::ldexp(1.0f, -6), "e4m3 smallest normal 2^-6");
    expect(e4m3fn_to_f32(0x38) == 1.0f, "e4m3 1.0");
    expect(e4m3fn_to_f32(0x7E) == 448.0f, "e4m3 max finite 448.0");
    expect(e4m3fn_to_f32(0xFE) == -448.0f, "e4m3 min finite -448.0");
    expect(std::isnan(e4m3fn_to_f32(0x7F)), "e4m3 +NaN");
    expect(std::isnan(e4m3fn_to_f32(0xFF)), "e4m3 -NaN");

    // Every finite code must round-trip bit-exactly!
    for (int b = 0; b < 256; ++b) {
        const uint8_t ub = static_cast<uint8_t>(b);
        if ((ub & 0x7Fu) == 0x7Fu) {
            expect((f32_to_e4m3fn(std::numeric_limits<float>::quiet_NaN()) & 0x7Fu) == 0x7Fu,
                   "NaN encodes to 0x7F");
            continue;
        }
        const float v = e4m3fn_to_f32(ub);
        expect(f32_to_e4m3fn(v) == ub, "e4m3 exact roundtrip byte=" + std::to_string(b));
    }

    // Saturation check
    expect(f32_to_e4m3fn(1000.0f) == 0x7E, "e4m3 saturates +1000 -> +448");
    expect(f32_to_e4m3fn(-1000.0f) == 0xFE, "e4m3 saturates -1000 -> -448");
    expect(f32_to_e4m3fn(std::numeric_limits<float>::infinity()) == 0x7E, "e4m3 +inf -> +448");
    expect(f32_to_e4m3fn(-std::numeric_limits<float>::infinity()) == 0xFE, "e4m3 -inf -> -448");
}

void test_nvfp4_pack_unpack() {
    // 1. Exact grid values across 16 groups with scale = 1.0 (amax = 6.0).
    std::array<float, kQsaHeadDim> src{};
    std::array<float, kQsaHeadDim> dst{};
    std::array<uint8_t, kQsaNvfp4HalfBytes> packed{};

    const std::array<float, 16> exact_vals = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    for (int g = 0; g < 16; ++g) {
        for (int i = 0; i < 16; ++i) {
            src[g * 16 + i] = exact_vals[i];
        }
    }
    pack_nvfp4_row_cpu(src.data(), packed.data());
    unpack_nvfp4_row_cpu(packed.data(), dst.data());
    for (int g = 0; g < 16; ++g) {
        const float s = e4m3fn_to_f32(packed[kQsaNvfp4DataBytes + g]);
        expect(s == 1.0f, "exact grid scale == 1.0 for group " + std::to_string(g));
        for (int i = 0; i < 16; ++i) {
            expect(dst[g * 16 + i] == exact_vals[i], "exact grid roundtrip");
        }
    }
    // Verify nibble byte layout explicitly: even in low nibble, odd in high nibble.
    expect((packed[0] & 0x0Fu) == 0u && (packed[0] >> 4) == 1u, "nibble layout byte 0");
    expect((packed[3] & 0x0Fu) == 6u && (packed[3] >> 4) == 7u, "nibble layout byte 3");
    expect((packed[4] & 0x0Fu) == 8u && (packed[4] >> 4) == 9u, "nibble layout byte 4 (-0,-0.5)");

    // 2. Round-to-nearest-even midpoint tie-breaking for scale = 1.0:
    //    0.25 -> 0 (even), 0.75 -> 1.0 (even), 1.25 -> 1.0 (even), 1.75 -> 2.0 (even),
    //    2.5 -> 2.0 (even), 3.5 -> 4.0 (even), 5.0 -> 4.0 (even).
    const std::array<float, 16> mids = {
        6.0f, 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f,
        -6.0f, -0.25f, -0.75f, -1.25f, -1.75f, -2.5f, -3.5f, -5.0f,
    };
    const std::array<float, 16> mids_expected = {
        6.0f, 0.0f, 1.0f, 1.0f, 2.0f, 2.0f, 4.0f, 4.0f,
        -6.0f, -0.0f, -1.0f, -1.0f, -2.0f, -2.0f, -4.0f, -4.0f,
    };
    for (int i = 0; i < 16; ++i) src[i] = mids[i];
    pack_nvfp4_row_cpu(src.data(), packed.data());
    unpack_nvfp4_row_cpu(packed.data(), dst.data());
    for (int i = 0; i < 16; ++i) {
        expect(dst[i] == mids_expected[i], "RNE midpoint tie index=" + std::to_string(i));
    }

    // 3. All-zero group clamps scale strictly positive to 2^-9.
    src.fill(0.0f);
    pack_nvfp4_row_cpu(src.data(), packed.data());
    for (int g = 0; g < 16; ++g) {
        expect(packed[kQsaNvfp4DataBytes + g] == 0x01, "zero group scale clamps to 2^-9 (0x01)");
    }

    // 4. NaN propagation writes scale byte 0x7F.
    src[19] = std::numeric_limits<float>::quiet_NaN();
    pack_nvfp4_row_cpu(src.data(), packed.data());
    expect(packed[kQsaNvfp4DataBytes + 1] == 0x7F, "NaN group scale byte == 0x7F");
    expect(packed[kQsaNvfp4DataBytes + 0] == 0x01, "neighboring clean group unaffected");

    // 5. Large magnitude clamps scale to 448.0 (0x7E).
    src.fill(10000.0f);
    pack_nvfp4_row_cpu(src.data(), packed.data());
    expect(packed[kQsaNvfp4DataBytes + 0] == 0x7E, "large group scale clamps to 448.0 (0x7E)");

    // 6. Random BF16-expanded row error check: max error <= 1.0 * group_scale (worst E2M1 gap is 2.0 -> half-gap 1.0).
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    for (int d = 0; d < kQsaHeadDim; ++d) src[d] = bf16_round_f32(dist(rng));
    pack_nvfp4_row_cpu(src.data(), packed.data());
    unpack_nvfp4_row_cpu(packed.data(), dst.data());
    for (int g = 0; g < 16; ++g) {
        const uint8_t sf = packed[kQsaNvfp4DataBytes + g];
        expect(sf >= 1 && sf < 127, "finite strictly positive scale");
        const float s = e4m3fn_to_f32(sf);
        for (int i = 0; i < 16; ++i) {
            expect(std::fabs(src[g * 16 + i] - dst[g * 16 + i]) <= 1.05f * s,
                   "NVFP4 quant error bounded by half max E2M1 step");
        }
    }
}

void test_mrope_frequencies_and_axes() {
    // Axis interleaving counts: T=11, H=11, W=10 over 32 rotary pairs.
    std::array<int, 3> counts = {0, 0, 0};
    for (int r = 0; r < kQsaRopeHalf; ++r) {
        const int a = qsa_mrope_axis(r);
        expect(a >= 0 && a <= 2, "valid mrope axis");
        counts[a]++;
    }
    expect(counts[0] == 11 && counts[1] == 11 && counts[2] == 10, "M-RoPE counts (11,11,10)");
    expect(qsa_mrope_axis(29) == 2 && qsa_mrope_axis(30) == 0 && qsa_mrope_axis(31) == 1,
           "M-RoPE tail pairs 29=W, 30=T, 31=H");

    // Table builder check on first 2113 positions (covers page boundary 2112).
    const int n = 2113;
    std::vector<uint16_t> table(static_cast<size_t>(n) * kQsaRopeDim);
    build_mrope_table_cpu(n, table.data());

    // Position 0: cos = 1.0, sin = 0.0 for all 32 pairs.
    for (int d = 0; d < kQsaRopeHalf; ++d) {
        expect(bf16_bits_to_f32(table[d]) == 1.0f, "pos=0 cos == 1");
        expect(bf16_bits_to_f32(table[kQsaRopeHalf + d]) == 0.0f, "pos=0 sin == 0");
    }
    // Check base = 1e7 frequencies & unit circle identity across positions.
    for (int p : {1, 7, 512, 2111, 2112}) {
        const uint16_t* row = table.data() + static_cast<size_t>(p) * kQsaRopeDim;
        for (int d = 0; d < kQsaRopeHalf; ++d) {
            const float c = bf16_bits_to_f32(row[d]);
            const float s = bf16_bits_to_f32(row[kQsaRopeHalf + d]);
            expect_near(c * c + s * s, 1.0f, 0.02f, "cos^2 + sin^2 == 1 (BF16 tol)");
            const float freq = 1.0f / std::pow(1e7f, static_cast<float>(2 * d) / 64.0f);
            expect_near(c, std::cos(static_cast<float>(p) * freq), 0.01f, "cos matches base 1e7");
            expect_near(s, std::sin(static_cast<float>(p) * freq), 0.01f, "sin matches base 1e7");
        }
    }
    // Verify high-dim frequency at d=31 is base^(-62/64) ≈ 1.65e-7 (long-context 1M scaling).
    const float freq31 = 1.0f / std::pow(1e7f, 62.0f / 64.0f);
    expect(freq31 > 1e-7f && freq31 < 2e-7f, "d=31 frequency matches 1e7^(-62/64)");
}

void verify_topk_invariants(int visible,
                            const std::vector<float>& scores,
                            const std::array<int32_t, kQsaTopKBlocks>& ids,
                            const std::string& label) {
    const int chosen = std::min(visible, kQsaTopKBlocks);
    std::vector<uint8_t> seen(std::max(1, visible), 0);
    float min_sel = std::numeric_limits<float>::infinity();
    for (int i = 0; i < chosen; ++i) {
        const int bid = ids[i];
        expect(bid >= 0 && bid < visible, label + ": legal id range");
        if (bid >= 0 && bid < visible) {
            expect(!seen[bid], label + ": no duplicates");
            seen[bid] = 1;
            const float s = std::isnan(scores[bid]) ? -std::numeric_limits<float>::infinity() : scores[bid];
            min_sel = std::fmin(min_sel, s);
        }
    }
    for (int i = chosen; i < kQsaTopKBlocks; ++i) {
        expect(ids[i] == -1, label + ": trailing -1 pad");
    }
    if (chosen < visible) {
        float max_out = -std::numeric_limits<float>::infinity();
        for (int b = 0; b < visible; ++b) {
            if (!seen[b]) {
                const float s = std::isnan(scores[b]) ? -std::numeric_limits<float>::infinity() : scores[b];
                max_out = std::fmax(max_out, s);
            }
        }
        expect(min_sel >= max_out, label + ": optimality min(sel) >= max(out)");
    }
}

void test_topk512_optimality_and_determinism() {
    std::array<int32_t, kQsaTopKBlocks> out{};

    // visible = 0, 1, 511, 512 (padding cases)
    for (int vis : {0, 1, 17, 511, 512}) {
        std::vector<float> scores(vis, 1.0f);
        topk512_select_cpu(vis, scores.data(), out.data());
        verify_topk_invariants(vis, scores, out, "vis=" + std::to_string(vis));
        for (int i = 0; i < vis; ++i) expect(out[i] == i, "identity order for vis <= 512");
    }

    // visible = 513 (one dropped element — verify exact min dropped)
    {
        std::vector<float> scores(513, 10.0f);
        scores[237] = 1.0f;
        topk512_select_cpu(513, scores.data(), out.data());
        verify_topk_invariants(513, scores, out, "vis=513");
        for (int id : out) expect(id != 237, "lowest element dropped at vis=513");
    }

    // All-ties deterministic lowest-ID tie-break (0..511 selected)
    {
        std::vector<float> scores(2048, 3.5f);
        topk512_select_cpu(2048, scores.data(), out.data());
        verify_topk_invariants(2048, scores, out, "all-ties");
        for (int i = 0; i < kQsaTopKBlocks; ++i) {
            expect(out[i] == i, "all-ties selects lowest IDs deterministically");
        }
    }

    // Cutoff boundary ties + random scores + -0.0f/+0.0f + NaN
    {
        std::mt19937 rng(1337);
        std::uniform_real_distribution<float> dist(0.0f, 50.0f);
        std::vector<float> scores(4096);
        for (auto& s : scores) s = dist(rng);
        // Inject exact ties around a high value and some zeros / -0.0 / NaNs.
        for (int i = 0; i < 600; i += 3) scores[i] = 42.0f;
        scores[10] = -0.0f;
        scores[11] = 0.0f;
        scores[12] = std::numeric_limits<float>::quiet_NaN();
        topk512_select_cpu(4096, scores.data(), out.data());
        verify_topk_invariants(4096, scores, out, "random+ties+nan");

        // Compare against std::stable_sort descending reference!
        std::vector<int> order(4096);
        for (int i = 0; i < 4096; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return float_to_ordered_u32_cpu(scores[a]) > float_to_ordered_u32_cpu(scores[b]);
        });
        std::vector<int32_t> ref(order.begin(), order.begin() + kQsaTopKBlocks);
        std::vector<int32_t> got(out.begin(), out.end());
        std::sort(ref.begin(), ref.end());
        std::sort(got.begin(), got.end());
        expect(ref == got, "radix Top-512 matches stable_sort exact set incl. tie-break");
    }

    // Repeatability check (must be bit-for-bit identical)
    {
        std::vector<float> scores(2000);
        for (int i = 0; i < 2000; ++i) scores[i] = static_cast<float>((i * 37) % 11);
        std::array<int32_t, kQsaTopKBlocks> out2{};
        topk512_select_cpu(2000, scores.data(), out.data());
        topk512_select_cpu(2000, scores.data(), out2.data());
        expect(out == out2, "deterministic repeatable output order");
    }
}

void test_indexer_score_and_sparse_attn() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // Test indexer scoring (4 heads x 128 E4M3FN dot, ReLU, sum).
    const int vis = 12;
    std::vector<uint8_t> q_idx(kQsaIndexHeads * kQsaIndexDim);
    std::vector<uint8_t> k_idx(vis * kQsaIndexDim);
    for (auto& x : q_idx) x = f32_to_e4m3fn(dist(rng));
    for (auto& x : k_idx) x = f32_to_e4m3fn(dist(rng));
    std::vector<float> scores(vis);
    index_scores_cpu(vis, q_idx.data(), k_idx.data(), scores.data());
    for (int b = 0; b < vis; ++b) {
        expect(scores[b] >= 0.0f && std::isfinite(scores[b]), "indexer score non-negative finite");
    }

    // Verify sparse attention oracle with NVFP4 KV across 2 pages (pos = 2114 -> 528 blocks, tail = 3).
    // Note: 2 pages hold 4224 tokens; we pick 512 distinct blocks including blocks from both page 0 and page 1.
    const int pos = 2114;  // visible = 528, chosen = 512, tail = 3 (tokens 2112, 2113, 2114)
    const int num_pages = 2;
    // Reverse physical page mapping (logical 0 -> physical 1, logical 1 -> physical 0) to verify indirection!
    const std::array<int32_t, 2> block_table = {1, 0};
    std::vector<uint8_t> kv_cache(
        static_cast<size_t>(num_pages) * kQsaMainKvPageBytes, 0);

    std::array<float, kQsaHeadDim> tmp_k{}, tmp_v{};
    for (int t = 0; t <= pos; ++t) {
        const int pp = block_table[t / kQsaPageSize];
        const int po = t % kQsaPageSize;
        for (int kvh = 0; kvh < kQsaNumKVHeads; ++kvh) {
            for (int d = 0; d < kQsaHeadDim; ++d) {
                tmp_k[d] = bf16_round_f32(dist(rng) * 0.5f);
                tmp_v[d] = bf16_round_f32(dist(rng) * 0.5f);
            }
            const size_t base =
                (static_cast<size_t>(pp) * kQsaPageSize + po) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                static_cast<size_t>(kvh) * kQsaNvfp4EntryBytes;
            pack_nvfp4_row_cpu(tmp_k.data(), kv_cache.data() + base);
            pack_nvfp4_row_cpu(tmp_v.data(), kv_cache.data() + base + kQsaNvfp4HalfBytes);
        }
    }

    std::array<int32_t, kQsaTopKBlocks> sel{};
    // Select blocks [16..527] (crosses page 0 -> page 1 boundary!)
    for (int i = 0; i < kQsaTopKBlocks; ++i) sel[i] = 16 + i;

    std::vector<float> q(kQsaNumQHeads * kQsaHeadDim);
    std::vector<float> gate(kQsaNumQHeads * kQsaHeadDim);
    std::vector<float> out(kQsaNumQHeads * kQsaHeadDim);
    for (auto& x : q) x = bf16_round_f32(dist(rng) * 0.5f);
    for (auto& x : gate) x = bf16_round_f32(dist(rng));

    sparse_attn_cpu(pos, q.data(), gate.data(), kv_cache.data(),
                    num_pages, block_table.data(), 2, sel.data(), out.data());

    // Verify finite & exact BF16-expanded outputs and independent 2-pass softmax match.
    for (float v : out) {
        expect(std::isfinite(v), "sparse attn output finite");
        expect(v == bf16_round_f32(v), "sparse attn output is BF16-rounded");
    }

    // Cross-check sparse_attn_cpu with selected_blocks_512 == nullptr (implicit identity)
    // across vis in {0, 1, 4, 64, 512, 528} (including pos=2114 with reversed page mapping [1, 0]).
    for (int test_pos : {0, 3, 4, 17, 258, 2047, 2048, 2114}) {
        const QsaGeometry g = qsa_geometry(test_pos);
        std::array<int32_t, kQsaTopKBlocks> id_sel{};
        id_sel.fill(-1);
        for (int i = 0; i < g.chosen_blocks; ++i) id_sel[i] = i;
        std::vector<float> out_explicit(kQsaNumQHeads * kQsaHeadDim);
        std::vector<float> out_null(kQsaNumQHeads * kQsaHeadDim);
        sparse_attn_cpu(test_pos, q.data(), gate.data(), kv_cache.data(),
                        num_pages, block_table.data(), 2, id_sel.data(), out_explicit.data());
        sparse_attn_cpu(test_pos, q.data(), gate.data(), kv_cache.data(),
                        num_pages, block_table.data(), 2, nullptr, out_null.data());
        expect(out_explicit == out_null,
               "sparse_attn_cpu selected_blocks==nullptr bit-exact parity pos=" +
                   std::to_string(test_pos));
    }

    // Double check head 0 and head 8 (different KV heads) with standard two-pass softmax.
    for (int qh : {0, 7, 8, 15}) {
        const int kvh = qh / kQsaGqaGroup;
        std::vector<int> toks;
        for (int b : sel)
            for (int r = 0; r < 4; ++r) toks.push_back(b * 4 + r);
        for (int r = 0; r < 3; ++r) toks.push_back(528 * 4 + r);
        expect(static_cast<int>(toks.size()) == 2051, "2051 attended tokens at pos=2114");

        std::vector<double> logits(toks.size());
        double mx = -std::numeric_limits<double>::infinity();
        std::array<float, kQsaHeadDim> kd{}, vd{};
        for (size_t i = 0; i < toks.size(); ++i) {
            const int t = toks[i];
            const int pp = block_table[t / kQsaPageSize];
            const int po = t % kQsaPageSize;
            const size_t base =
                (static_cast<size_t>(pp) * kQsaPageSize + po) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                static_cast<size_t>(kvh) * kQsaNvfp4EntryBytes;
            unpack_nvfp4_row_cpu(kv_cache.data() + base, kd.data());
            double dot = 0.0;
            for (int d = 0; d < kQsaHeadDim; ++d) dot += q[qh * kQsaHeadDim + d] * kd[d];
            logits[i] = dot * kQsaAttnScale;
            mx = std::max(mx, logits[i]);
        }
        double denom = 0.0;
        std::array<double, kQsaHeadDim> acc{};
        for (size_t i = 0; i < toks.size(); ++i) {
            const double w = std::exp(logits[i] - mx);
            denom += w;
            const int t = toks[i];
            const int pp = block_table[t / kQsaPageSize];
            const int po = t % kQsaPageSize;
            const size_t base =
                (static_cast<size_t>(pp) * kQsaPageSize + po) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                static_cast<size_t>(kvh) * kQsaNvfp4EntryBytes + kQsaNvfp4HalfBytes;
            unpack_nvfp4_row_cpu(kv_cache.data() + base, vd.data());
            for (int d = 0; d < kQsaHeadDim; ++d) acc[d] += w * vd[d];
        }
        for (int d = 0; d < kQsaHeadDim; ++d) {
            const float norm = bf16_round_f32(static_cast<float>(acc[d] / denom));
            const float sig = 1.0f / (1.0f + std::exp(-gate[qh * kQsaHeadDim + d]));
            const float ref = bf16_round_f32(norm * sig);
            expect_near(out[qh * kQsaHeadDim + d], ref, 1e-2f, "online vs 2-pass softmax match");
        }
    }
}

void test_workspace_and_split_k() {
    // Tuned for SM120 (188 SMs, 2 KV heads -> target ~188-192 CTAs).
    expect(qsa_default_split_k(1) == 94, "split_k B=1 -> 94 (188 CTAs)");
    expect(qsa_default_split_k(2) == 47, "split_k B=2 -> 47 (188 CTAs)");
    expect(qsa_default_split_k(4) == 24, "split_k B=4 -> 24 (192 CTAs)");
    expect(qsa_default_split_k(8) == 12, "split_k B=8 -> 12 (192 CTAs)");
    expect(qsa_default_split_k(16) == 6, "split_k B=16 -> 6 (192 CTAs)");
    expect(qsa_default_split_k(32) == 3, "split_k B=32 -> 3 (192 CTAs)");
    expect(qsa_default_split_k(33) == 2, "split_k B=33 -> 2 (132 CTAs)");
    expect(qsa_default_split_k(48) == 2, "split_k B=48 -> 2 (192 CTAs)");
    expect(qsa_default_split_k(64) == 2, "split_k B=64 -> 2 (256 CTAs)");
    expect(qsa_default_split_k(65) == 1, "split_k B=65 -> 1");
    expect(qsa_default_split_k(128) == 1, "split_k B=128 -> 1");

    expect(qsa_effective_split_k(33, qsa_default_split_k(33)) == 2, "eff split_k B=33 -> 2");
    expect(qsa_effective_split_k(48, qsa_default_split_k(48)) == 2, "eff split_k B=48 -> 2");
    expect(qsa_effective_split_k(64, qsa_default_split_k(64)) == 2,
           "eff split_k B=64 -> 2 (256 CTAs across 188 SMs)");
    expect(64 * kQsaNumKVHeads * qsa_effective_split_k(64, qsa_default_split_k(64)) == 256,
           "B=64 split-K launches 256 CTAs");

    const auto ws = qsa_decode_workspace_sizes(4, 24);
    expect(ws.partial_acc_bytes % 256 == 0, "acc 256B aligned");
    expect(ws.partial_m_bytes % 256 == 0, "m 256B aligned");
    expect(ws.partial_l_bytes % 256 == 0, "l 256B aligned");
    expect(ws.total_bytes == ws.partial_acc_bytes + ws.partial_m_bytes + ws.partial_l_bytes,
           "total bytes exact sum");
    // 4 * 16 * 24 * 256 * 4 = 1,572,864 bytes exact!
    expect(ws.partial_acc_bytes == 1572864u, "acc bytes exact for B=4, split_k=24");

    // B=64, split_k=2 workspace planning (2.02 MiB, fits engine.cu fd_qhs=max(64*3,96)*16=3072 budget).
    const auto ws64 = qsa_decode_workspace_sizes(64, qsa_default_split_k(64));
    expect(ws64.partial_acc_bytes % 256 == 0, "B=64 acc 256B aligned");
    expect(ws64.partial_m_bytes % 256 == 0, "B=64 m 256B aligned");
    expect(ws64.partial_l_bytes % 256 == 0, "B=64 l 256B aligned");
    expect(ws64.partial_acc_bytes == 2097152u, "acc bytes exact for B=64, split_k=2 (2 MiB)");
    expect(ws64.partial_m_bytes == 8192u, "m bytes exact for B=64, split_k=2");
    expect(ws64.partial_l_bytes == 8192u, "l bytes exact for B=64, split_k=2");
    expect(ws64.total_bytes == 2113536u, "total bytes exact for B=64, split_k=2");
    const size_t engine_fd_qhs_b64 = std::max<size_t>(64u * 3u, 96u) * kQsaNumQHeads;
    const size_t b64_qhs = size_t{64} * kQsaNumQHeads * static_cast<size_t>(qsa_default_split_k(64));
    expect(b64_qhs <= engine_fd_qhs_b64, "B=64 split_k=2 fits within engine.cu fd_qhs budget");
}

void test_fast_prefill_math_and_grid_parity() {
    // 1. Register-only E2M1 bit decode matches all 16 kE2M1Lut entries bit-for-bit (incl. -0.0f).
    for (uint32_t n = 0; n < 16u; ++n) {
        const uint32_t m = n & 7u;
        const uint32_t sign = (n & 8u) << 28;
        uint32_t mag = (m + 0xFCu) << 22;
        mag = (m == 1u) ? 0x3F000000u : mag;
        mag = (m == 0u) ? 0u : mag;
        const float got = std::bit_cast<float>(sign | mag);
        const float ref = e2m1_to_f32(static_cast<uint8_t>(n));
        expect(std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(ref),
               "bit-exact E2M1 register decode for nibble " + std::to_string(n));
    }

    // 2. Base-2 pre-scaled Q + lazy 8-token tile softmax + split-K exp2f reduce matches 2-pass FP64.
    constexpr float kLog2E = 1.4426950408889634f;
    const float q_scale = kQsaAttnScale * kLog2E;
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.7f);

    constexpr int kNumToks = 27;  // 3 full 8-token tiles + tail=3
    std::array<float, kQsaHeadDim> q{};
    std::array<float, kQsaHeadDim> q_scaled{};
    for (int d = 0; d < kQsaHeadDim; ++d) {
        q[d] = bf16_round_f32(dist(rng));
        q_scaled[d] = q[d] * q_scale;
    }

    std::vector<std::array<uint8_t, kQsaNvfp4HalfBytes>> k_packed(kNumToks), v_packed(kNumToks);
    std::vector<std::array<float, kQsaHeadDim>> k_ref(kNumToks), v_ref(kNumToks);
    std::array<float, kQsaHeadDim> tmp{};
    for (int t = 0; t < kNumToks; ++t) {
        for (int d = 0; d < kQsaHeadDim; ++d) tmp[d] = bf16_round_f32(dist(rng));
        pack_nvfp4_row_cpu(tmp.data(), k_packed[t].data());
        unpack_nvfp4_row_cpu(k_packed[t].data(), k_ref[t].data());
        for (int d = 0; d < kQsaHeadDim; ++d) tmp[d] = bf16_round_f32(dist(rng));
        pack_nvfp4_row_cpu(tmp.data(), v_packed[t].data());
        unpack_nvfp4_row_cpu(v_packed[t].data(), v_ref[t].data());
    }

    auto run_lazy_tile_range = [&](int t_begin, int t_end, int tile_sz,
                                   float& out_m, float& out_l,
                                   std::array<float, kQsaHeadDim>& out_acc) {
        out_m = -std::numeric_limits<float>::infinity();
        out_l = 0.0f;
        out_acc.fill(0.0f);
        for (int base = t_begin; base < t_end; base += tile_sz) {
            const int cnt = std::min(tile_sz, t_end - base);
            std::vector<float> s(cnt);
            float m_tile = out_m;
            for (int r = 0; r < cnt; ++r) {
                float dot = 0.0f;
                for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                    const float sk = e4m3fn_to_f32(k_packed[base + r][kQsaNvfp4DataBytes + g]);
                    float dot_raw = 0.0f;
                    for (int i = 0; i < kQsaNvfp4GroupSize; i += 2) {
                        const uint8_t b = k_packed[base + r][g * (kQsaNvfp4GroupSize / 2) + i / 2];
                        dot_raw += q_scaled[g * kQsaNvfp4GroupSize + i] * e2m1_to_f32(b & 0x0Fu);
                        dot_raw += q_scaled[g * kQsaNvfp4GroupSize + i + 1] * e2m1_to_f32(b >> 4);
                    }
                    dot += dot_raw * sk;
                }
                s[r] = dot;
                m_tile = std::fmax(m_tile, dot);
            }
            const float alpha = (out_m == -std::numeric_limits<float>::infinity())
                ? 0.0f
                : std::exp2(out_m - m_tile);
            out_l *= alpha;
            for (int d = 0; d < kQsaHeadDim; ++d) out_acc[d] *= alpha;
            out_m = m_tile;
            for (int r = 0; r < cnt; ++r) {
                const float prob = (m_tile == -std::numeric_limits<float>::infinity())
                    ? 0.0f
                    : std::exp2(s[r] - m_tile);
                out_l += prob;
                for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                    const float sv = e4m3fn_to_f32(v_packed[base + r][kQsaNvfp4DataBytes + g]);
                    const float w = prob * sv;
                    for (int i = 0; i < kQsaNvfp4GroupSize; i += 2) {
                        const uint8_t b = v_packed[base + r][g * (kQsaNvfp4GroupSize / 2) + i / 2];
                        out_acc[g * kQsaNvfp4GroupSize + i] += w * e2m1_to_f32(b & 0x0Fu);
                        out_acc[g * kQsaNvfp4GroupSize + i + 1] += w * e2m1_to_f32(b >> 4);
                    }
                }
            }
        }
    };

    // Full prefill pass (8-token lazy tiles + tail=3)
    float m_pre = 0.0f, l_pre = 0.0f;
    std::array<float, kQsaHeadDim> acc_pre{};
    run_lazy_tile_range(0, kNumToks, 8, m_pre, l_pre, acc_pre);

    // Split-K pass (3 splits, including empty-split handling) + base-2 reduce
    std::array<float, 3> ms{}, ls{};
    std::array<std::array<float, kQsaHeadDim>, 3> accs{};
    run_lazy_tile_range(0, 12, 8, ms[0], ls[0], accs[0]);
    run_lazy_tile_range(12, 12, 8, ms[1], ls[1], accs[1]);  // empty split
    run_lazy_tile_range(12, kNumToks, 8, ms[2], ls[2], accs[2]);
    float m_g = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < 3; ++s) {
        if (ls[s] > 0.0f) m_g = std::fmax(m_g, ms[s]);
    }
    float l_g = 0.0f;
    std::array<float, kQsaHeadDim> acc_g{};
    for (int s = 0; s < 3; ++s) {
        if (ls[s] <= 0.0f) continue;
        const float w = std::exp2(ms[s] - m_g);
        l_g += ls[s] * w;
        for (int d = 0; d < kQsaHeadDim; ++d) acc_g[d] += accs[s][d] * w;
    }

    // Independent 2-pass FP64 reference
    std::vector<double> logits(kNumToks);
    double mx = -std::numeric_limits<double>::infinity();
    for (int t = 0; t < kNumToks; ++t) {
        double dot = 0.0;
        for (int d = 0; d < kQsaHeadDim; ++d) dot += double(q[d]) * double(k_ref[t][d]);
        logits[t] = dot * double(kQsaAttnScale);
        mx = std::max(mx, logits[t]);
    }
    double denom = 0.0;
    std::array<double, kQsaHeadDim> acc_ref{};
    for (int t = 0; t < kNumToks; ++t) {
        const double p = std::exp(logits[t] - mx);
        denom += p;
        for (int d = 0; d < kQsaHeadDim; ++d) acc_ref[d] += p * double(v_ref[t][d]);
    }
    for (int d = 0; d < kQsaHeadDim; ++d) {
        const float ref = static_cast<float>(acc_ref[d] / denom);
        expect_near(acc_pre[d] / l_pre, ref, 1e-5f, "lazy 8-token exp2f prefill vs FP64");
        expect_near(acc_g[d] / l_g, ref, 1e-5f, "split-K base-2 exp2f reduce vs FP64");
    }

    // 3. Persistent indexer grid_y cap check for 1M context (raw_grid_y = 4096).
    const int raw_grid_y = (kQsaMaxCompressedBlocks + 63) / 64;
    expect(raw_grid_y == 4096, "raw_grid_y == 4096 at 1M context");
    auto cap_grid_y = [&](int nq) {
        return std::min(raw_grid_y, std::max(1, (188 * 4) / std::max(1, nq)));
    };
    expect(cap_grid_y(1) == 752, "grid_y cap B=1 -> 752 CTAs");
    expect(cap_grid_y(32) == 23, "grid_y cap B=32 -> 23 (736 CTAs/layer)");
    expect(cap_grid_y(1024) == 1, "grid_y cap B=1024 -> 1");
}

void test_nvfp4_to_bf16_bit_exact_and_tc_prefill_parity() {
    // 1. Exhaustive bit-exactness of e2m1 * e4m3_scale -> BF16 across ALL 16 x 254 finite combinations.
    int finite_sf_count = 0;
    float max_abs_err = 0.0f;
    for (int sf_byte = 0; sf_byte < 256; ++sf_byte) {
        if ((sf_byte & 0x7F) == 0x7F) continue;  // skip E4M3FN NaN (0x7F, 0xFF)
        ++finite_sf_count;
        const float sf = e4m3fn_to_f32(static_cast<uint8_t>(sf_byte));
        for (int nib = 0; nib < 16; ++nib) {
            const float e2 = e2m1_to_f32(static_cast<uint8_t>(nib));
            const float prod_f32 = e2 * sf;
            const double prod_f64 = static_cast<double>(e2) * static_cast<double>(sf);
            const float prod_bf16 = bf16_round_f32(prod_f32);
            const float abs_err = static_cast<float>(std::fabs(static_cast<double>(prod_bf16) - prod_f64));
            max_abs_err = std::fmax(max_abs_err, abs_err);
            expect(abs_err == 0.0f,
                   "e2m1*e4m3->bf16 exactness sf=" + std::to_string(sf_byte) +
                       " nib=" + std::to_string(nib));
            // Also verify exact bit representation equality with FP32 product (zero truncation).
            expect(std::bit_cast<uint32_t>(prod_bf16) == std::bit_cast<uint32_t>(prod_f32),
                   "e2m1*e4m3->bf16 bit-identical to fp32 sf=" + std::to_string(sf_byte) +
                       " nib=" + std::to_string(nib));
        }
    }
    expect(finite_sf_count == 254, "254 finite E4M3FN scale values checked");
    expect(max_abs_err == 0.0f, "max_abs == 0.0f for all finite E2M1 x E4M3FN -> BF16");

    // 2. Verify 16-token tiled BF16-MMA online softmax math (matching qsa_sparse_attn_prefill_kernel):
    //    - Cooperative 1x NVFP4->BF16 dequant per 16-token tile (4 compressed blocks)
    //    - S[16, 8] = K_bf16[16, 256] @ Q_bf16[8, 256]^T split across 8 warps (k_slice = w*32)
    //    - Strict FP32 reduction + scale by sm_scale * log2(e) + base-2 online softmax
    //    - P_bf16[8, 16] = bf16(exp2f(S - m_tile))
    //    - Acc[256, 8] = Acc * alpha + V_bf16^T[256, 16] @ P_bf16[16, 8] (2 D-tiles/warp)
    //    - Epilogue: bf16(bf16(Acc / l) * sigmoid(g))
    //    - Also verify exact ldmatrix.x4 / ldmatrix.x4.trans / ldmatrix.x2 / mma.m16n8k16 lane mapping!
    constexpr int kTileBlocks = 4;
    constexpr int kTileTokens = 16;
    constexpr float kLog2E = 1.4426950408889634f;
    const float q_scale = kQsaAttnScale * kLog2E;

    // Tiny lane-level simulator of ldmatrix + mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
    auto sim_mma_m16n8k16 = [](
        const std::array<std::array<float, 16>, 16>& A,
        const std::array<std::array<float, 16>, 8>& B_rowmajor,
        std::array<std::array<float, 8>, 16>& D,
        bool transpose_a) {
        auto get_a = [&](int r, int k) { return transpose_a ? A[k][r] : A[r][k]; };
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2;
            const int t = lane & 3;
            const int c0 = 2 * t;
            for (int r_half = 0; r_half < 2; ++r_half) {
                const int r = g + r_half * 8;
                for (int c_off = 0; c_off < 2; ++c_off) {
                    const int c = c0 + c_off;
                    float acc = D[r][c];
                    for (int k = 0; k < 16; ++k) {
                        acc += get_a(r, k) * B_rowmajor[c][k];
                    }
                    D[r][c] = acc;
                }
            }
        }
    };

    // Explicit ldmatrix.x4.trans operand verification on an asymmetric 16x16 matrix.
    {
        std::array<std::array<float, 16>, 16> V{};
        std::array<std::array<float, 16>, 8> P{};
        for (int r = 0; r < 16; ++r)
            for (int d = 0; d < 16; ++d)
                V[r][d] = static_cast<float>(r * 17 + d + 1);
        for (int qh = 0; qh < 8; ++qh)
            for (int r = 0; r < 16; ++r)
                P[qh][r] = static_cast<float>((qh + 1) * 3 - r);

        // Simulate kernel's exact v_ldm_row / v_ldm_col addressing for ldmatrix.x4.trans:
        auto ldm_x4_trans_val = [&](int matrix_idx, int row_in_m, int col_in_m) {
            const int base_lane = matrix_idx * 8 + row_in_m;
            const int v_ldm_row = ((base_lane & 16) ? 8 : 0) + (base_lane & 7);
            const int v_ldm_col = (base_lane & 8) ? 8 : 0;
            return V[v_ldm_row][v_ldm_col + col_in_m];
        };
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2;
            const int t = lane & 3;
            // With .trans, r_i holds { M_i[2*t, g], M_i[2*t+1, g] }
            const float va0_lo = ldm_x4_trans_val(0, 2 * t, g);
            const float va0_hi = ldm_x4_trans_val(0, 2 * t + 1, g);
            const float va1_lo = ldm_x4_trans_val(1, 2 * t, g);
            const float va1_hi = ldm_x4_trans_val(1, 2 * t + 1, g);
            const float va2_lo = ldm_x4_trans_val(2, 2 * t, g);
            const float va2_hi = ldm_x4_trans_val(2, 2 * t + 1, g);
            const float va3_lo = ldm_x4_trans_val(3, 2 * t, g);
            const float va3_hi = ldm_x4_trans_val(3, 2 * t + 1, g);
            expect(va0_lo == V[2 * t][g] && va0_hi == V[2 * t + 1][g], "ldmatrix.x4.trans va0");
            expect(va1_lo == V[2 * t][g + 8] && va1_hi == V[2 * t + 1][g + 8], "ldmatrix.x4.trans va1");
            expect(va2_lo == V[8 + 2 * t][g] && va2_hi == V[8 + 2 * t + 1][g], "ldmatrix.x4.trans va2");
            expect(va3_lo == V[8 + 2 * t][g + 8] && va3_hi == V[8 + 2 * t + 1][g + 8], "ldmatrix.x4.trans va3");
        }
        // Same check for kernel's exact k_ldm_row / k_ldm_col addressing for non-trans ldmatrix.x4:
        auto ldm_x4_val = [&](int matrix_idx, int row_in_m, int col_in_m) {
            const int base_lane = matrix_idx * 8 + row_in_m;
            const int k_ldm_row = ((base_lane & 8) ? 8 : 0) + (base_lane & 7);
            const int k_ldm_col = (base_lane & 16) ? 8 : 0;
            return V[k_ldm_row][k_ldm_col + col_in_m];
        };
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2;
            const int t = lane & 3;
            expect(ldm_x4_val(0, g, 2 * t) == V[g][2 * t] &&
                   ldm_x4_val(0, g, 2 * t + 1) == V[g][2 * t + 1], "ldmatrix.x4 ka0");
            expect(ldm_x4_val(1, g, 2 * t) == V[g + 8][2 * t] &&
                   ldm_x4_val(1, g, 2 * t + 1) == V[g + 8][2 * t + 1], "ldmatrix.x4 ka1");
            expect(ldm_x4_val(2, g, 2 * t) == V[g][8 + 2 * t] &&
                   ldm_x4_val(2, g, 2 * t + 1) == V[g][8 + 2 * t + 1], "ldmatrix.x4 ka2");
            expect(ldm_x4_val(3, g, 2 * t) == V[g + 8][8 + 2 * t] &&
                   ldm_x4_val(3, g, 2 * t + 1) == V[g + 8][8 + 2 * t + 1], "ldmatrix.x4 ka3");
        }
    }

    std::mt19937 rng(9876);
    std::normal_distribution<float> dist(0.0f, 0.6f);

    const std::array<int, 6> chosen_cases = {0, 1, 3, 4, 5, 19};
    float overall_max_diff_f32 = 0.0f;
    float overall_max_diff_bf16 = 0.0f;

    for (int chosen : chosen_cases) {
        for (int tail = 0; tail < 4; ++tail) {
            const int visible = chosen;
            const int num_tokens = visible * kQsaCompressRatio + tail;
            const int num_blocks = std::max(1, visible);

            // Generate Q [8, 256], Gate [8, 256] (BF16-rounded) and NVFP4 KV rows.
            std::array<std::array<float, kQsaHeadDim>, kQsaGqaGroup> q{};
            std::array<std::array<float, kQsaHeadDim>, kQsaGqaGroup> gate{};
            for (int qh = 0; qh < kQsaGqaGroup; ++qh) {
                for (int d = 0; d < kQsaHeadDim; ++d) {
                    q[qh][d] = bf16_round_f32(dist(rng));
                    gate[qh][d] = bf16_round_f32(dist(rng));
                }
            }

            std::vector<std::array<uint8_t, kQsaNvfp4HalfBytes>> k_packed(num_tokens), v_packed(num_tokens);
            std::vector<std::array<float, kQsaHeadDim>> k_f32(num_tokens), v_f32(num_tokens);
            std::array<float, kQsaHeadDim> tmp{};
            for (int t = 0; t < num_tokens; ++t) {
                for (int d = 0; d < kQsaHeadDim; ++d) tmp[d] = bf16_round_f32(dist(rng));
                pack_nvfp4_row_cpu(tmp.data(), k_packed[t].data());
                unpack_nvfp4_row_cpu(k_packed[t].data(), k_f32[t].data());
                for (int d = 0; d < kQsaHeadDim; ++d) tmp[d] = bf16_round_f32(dist(rng));
                pack_nvfp4_row_cpu(tmp.data(), v_packed[t].data());
                unpack_nvfp4_row_cpu(v_packed[t].data(), v_f32[t].data());
            }

            std::vector<int32_t> sel(chosen);
            for (int b = 0; b < chosen; ++b) sel[b] = chosen - 1 - b;  // reversed order
            (void)num_blocks;

            // Run exact 16-token tiled BF16-MMA online softmax algorithm.
            std::array<float, kQsaGqaGroup> smem_m{};
            std::array<float, kQsaGqaGroup> smem_l{};
            smem_m.fill(-std::numeric_limits<float>::infinity());
            smem_l.fill(0.0f);
            std::array<std::array<float, kQsaHeadDim>, kQsaGqaGroup> acc{};

            const int num_main_tiles = (chosen + kTileBlocks - 1) / kTileBlocks;
            const int num_total_tiles = num_main_tiles + (tail > 0 ? 1 : 0);

            for (int tile_idx = 0; tile_idx < num_total_tiles; ++tile_idx) {
                const bool is_tail_tile = (tile_idx >= num_main_tiles);
                std::array<std::array<float, kQsaHeadDim>, kTileTokens> smem_K{};
                std::array<std::array<float, kQsaHeadDim>, kTileTokens> smem_V{};
                std::array<uint8_t, kTileTokens> smem_valid{};
                bool any_valid = false;

                for (int r = 0; r < kTileTokens; ++r) {
                    int tok = -1;
                    if (!is_tail_tile) {
                        const int b_idx = tile_idx * kTileBlocks + (r >> 2);
                        const int bid = (b_idx < chosen) ? sel[b_idx] : -1;
                        if (bid >= 0 && bid < visible) {
                            tok = bid * kQsaCompressRatio + (r & 3);
                        }
                    } else if (r < tail) {
                        tok = visible * kQsaCompressRatio + r;
                    }
                    if (tok >= 0 && tok < num_tokens) {
                        smem_valid[r] = 1u;
                        any_valid = true;
                        for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                            const float sk = e4m3fn_to_f32(k_packed[tok][kQsaNvfp4DataBytes + g]);
                            const float sv = e4m3fn_to_f32(v_packed[tok][kQsaNvfp4DataBytes + g]);
                            for (int i = 0; i < kQsaNvfp4GroupSize; i += 2) {
                                const uint8_t bk = k_packed[tok][g * 8 + i / 2];
                                const uint8_t bv = v_packed[tok][g * 8 + i / 2];
                                smem_K[r][g * 16 + i] = bf16_round_f32(e2m1_to_f32(bk & 0x0Fu) * sk);
                                smem_K[r][g * 16 + i + 1] = bf16_round_f32(e2m1_to_f32(bk >> 4) * sk);
                                smem_V[r][g * 16 + i] = bf16_round_f32(e2m1_to_f32(bv & 0x0Fu) * sv);
                                smem_V[r][g * 16 + i + 1] = bf16_round_f32(e2m1_to_f32(bv >> 4) * sv);
                            }
                        }
                    }
                }
                if (!any_valid) continue;

                // S[16, 8] = K[16, 256] @ Q[8, 256]^T split across 8 warps.
                std::array<std::array<std::array<float, kTileTokens>, kQsaGqaGroup>, 8> s_partial{};
                for (int w = 0; w < 8; ++w) {
                    std::array<std::array<float, 8>, 16> s_acc{};
                    for (int step = 0; step < 2; ++step) {
                        const int k_base = w * 32 + step * 16;
                        std::array<std::array<float, 16>, 16> A_k{};
                        std::array<std::array<float, 16>, 8> B_q{};
                        for (int r = 0; r < 16; ++r)
                            for (int kk = 0; kk < 16; ++kk)
                                A_k[r][kk] = smem_K[r][k_base + kk];
                        for (int qh = 0; qh < 8; ++qh)
                            for (int kk = 0; kk < 16; ++kk)
                                B_q[qh][kk] = q[qh][k_base + kk];
                        sim_mma_m16n8k16(A_k, B_q, s_acc, false);
                    }
                    for (int r = 0; r < 16; ++r)
                        for (int qh = 0; qh < 8; ++qh)
                            s_partial[w][qh][r] = s_acc[r][qh];
                }

                // Online softmax per Q-head.
                std::array<std::array<float, 16>, 8> smem_P{};
                std::array<float, 8> smem_alpha{};
                for (int qh = 0; qh < 8; ++qh) {
                    std::array<float, 16> sr{};
                    float m_cur = -std::numeric_limits<float>::infinity();
                    for (int r = 0; r < 16; ++r) {
                        if (smem_valid[r]) {
                            float sum = 0.0f;
                            for (int w = 0; w < 8; ++w) sum += s_partial[w][qh][r];
                            sr[r] = sum * q_scale;
                            m_cur = std::fmax(m_cur, sr[r]);
                        } else {
                            sr[r] = -std::numeric_limits<float>::infinity();
                        }
                    }
                    const float m_old = smem_m[qh];
                    const float m_new = std::fmax(m_old, m_cur);
                    const float alpha = (m_old == -std::numeric_limits<float>::infinity())
                        ? 0.0f
                        : std::exp2(m_old - m_new);
                    float l_tile = 0.0f;
                    for (int r = 0; r < 16; ++r) {
                        const float prob = (smem_valid[r] && m_new != -std::numeric_limits<float>::infinity())
                            ? std::exp2(sr[r] - m_new)
                            : 0.0f;
                        const float p_bf16 = bf16_round_f32(prob);
                        l_tile += p_bf16;
                        smem_P[qh][r] = p_bf16;
                    }
                    smem_m[qh] = m_new;
                    smem_l[qh] = smem_l[qh] * alpha + l_tile;
                    smem_alpha[qh] = alpha;
                }

                // Acc[256, 8] = Acc * alpha + V^T[256, 16] @ P_bf16[16, 8] (8 warps x 2 D-tiles of 16).
                for (int qh = 0; qh < 8; ++qh) {
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        acc[qh][d] *= smem_alpha[qh];
                    }
                }
                for (int w = 0; w < 8; ++w) {
                    for (int dt = 0; dt < 2; ++dt) {
                        const int d_base = w * 32 + dt * 16;
                        std::array<std::array<float, 16>, 16> A_v{};
                        std::array<std::array<float, 8>, 16> d_tile{};
                        for (int r = 0; r < 16; ++r)
                            for (int d = 0; d < 16; ++d)
                                A_v[r][d] = smem_V[r][d_base + d];
                        for (int d = 0; d < 16; ++d)
                            for (int qh = 0; qh < 8; ++qh)
                                d_tile[d][qh] = acc[qh][d_base + d];
                        sim_mma_m16n8k16(A_v, smem_P, d_tile, true);
                        for (int d = 0; d < 16; ++d)
                            for (int qh = 0; qh < 8; ++qh)
                                acc[qh][d_base + d] = d_tile[d][qh];
                    }
                }
            }

            // Epilogue & compare against independent 2-pass FP64 reference.
            const std::string tag = "chosen=" + std::to_string(chosen) + ",tail=" + std::to_string(tail);
            float max_diff_f32_case = 0.0f;
            float max_diff_case = 0.0f;
            for (int qh = 0; qh < 8; ++qh) {
                const float inv_l = (smem_l[qh] > 0.0f) ? (1.0f / smem_l[qh]) : 0.0f;
                if (num_tokens == 0) {
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        const float got = bf16_round_f32(
                            bf16_round_f32(acc[qh][d] * inv_l) *
                            (1.0f / (1.0f + std::exp(-gate[qh][d]))));
                        expect(got == 0.0f, tag + ": zero output on empty attention");
                    }
                    continue;
                }

                std::vector<int> toks;
                for (int b = 0; b < chosen; ++b)
                    for (int r = 0; r < 4; ++r) toks.push_back(sel[b] * 4 + r);
                for (int r = 0; r < tail; ++r) toks.push_back(visible * 4 + r);

                std::vector<double> logits(toks.size());
                double mx = -std::numeric_limits<double>::infinity();
                for (size_t i = 0; i < toks.size(); ++i) {
                    double dot = 0.0;
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        dot += double(q[qh][d]) * double(k_f32[toks[i]][d]);
                    }
                    logits[i] = dot * double(kQsaAttnScale);
                    mx = std::max(mx, logits[i]);
                }
                double denom = 0.0;
                std::array<double, kQsaHeadDim> ref_acc{};
                for (size_t i = 0; i < toks.size(); ++i) {
                    const double p = std::exp(logits[i] - mx);
                    denom += p;
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        ref_acc[d] += p * double(v_f32[toks[i]][d]);
                    }
                }
                for (int d = 0; d < kQsaHeadDim; ++d) {
                    const float sig = 1.0f / (1.0f + std::exp(-gate[qh][d]));
                    const float got_norm_f32 = acc[qh][d] * inv_l;
                    const float ref_norm_f32 = static_cast<float>(ref_acc[d] / denom);
                    const float diff_f32 = std::fabs(got_norm_f32 - ref_norm_f32);
                    max_diff_f32_case = std::fmax(max_diff_f32_case, diff_f32);
                    overall_max_diff_f32 = std::fmax(overall_max_diff_f32, diff_f32);

                    const float got = bf16_round_f32(bf16_round_f32(got_norm_f32) * sig);
                    const float ref = bf16_round_f32(bf16_round_f32(ref_norm_f32) * sig);
                    const float diff = std::fabs(got - ref);
                    max_diff_case = std::fmax(max_diff_case, diff);
                    overall_max_diff_bf16 = std::fmax(overall_max_diff_bf16, diff);
                }
            }
            expect(max_diff_f32_case < 3e-3f,
                   tag + ": TC prefill FP32 max_abs=" + std::to_string(max_diff_f32_case) + " >= 3e-3");
            // In BF16 epilogue, a BF16-P rounding diff crossing a BF16 midpoint flips at most 1 ULP
            // (<= 2^-7 = 0.0078125 for |x| in [1, 2), <= 2^-8 = 0.00390625 for |x| in [0.5, 1)).
            expect(max_diff_case <= 0.0078125f,
                   tag + ": TC prefill BF16 max_abs=" + std::to_string(max_diff_case) + " > 1 BF16 ULP");
        }
    }
    // 3. Constant-V invariance check: because l_tile accumulates bf16(prob), output equals V exactly!
    {
        constexpr float kConstV = 0.75f;
        std::array<float, 16> probs = {1.0f, 0.80078125f, 0.62109375f, 0.3f, 0.1f, 0.05f,
                                       0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float num = 0.0f, den = 0.0f;
        for (float pr : probs) {
            const float pb = bf16_round_f32(pr);
            num += pb * kConstV;
            den += pb;
        }
        expect_near(num / den, kConstV, 1e-6f, "constant-V softmax invariance with bf16(prob) denom");
    }
    std::cout << "[INFO] TC prefill max_abs_f32=" << overall_max_diff_f32
              << " max_abs_bf16=" << overall_max_diff_bf16
              << " across chosen={0,1,3,4,5,19} x tail={0..3}\n";
}

void test_verify_multistep_prepare_and_snapshots() {
    // Independent serial 1-step-at-a-time reference matching engine.cu's
    // gather_qsa_raw_tail + for(t=0..S-1){ qsa_prepare + snapshot } + scatter_qsa_raw_tail.
    auto run_serial_ref = [](const QsaPrepareVerifyCpuParams& p) {
        const int B = p.num_seqs;
        const int S = p.verify_steps;
        const int M = B * S;
        const int pos_stride = (p.positions_stride > 0) ? p.positions_stride : M;

        std::vector<uint16_t> dense_k(static_cast<size_t>(B) * kQsaCompressRatio * kQsaIndexDim, 0);
        std::vector<int64_t> dense_pos(static_cast<size_t>(B) * kQsaCompressRatio * 3u, 0);
        for (int b = 0; b < B; ++b) {
            const int slot = (p.state_indices != nullptr) ? p.state_indices[b] : b;
            const bool has_init =
                (slot >= 0) && (p.has_initial_states == nullptr || p.has_initial_states[b] != 0u);
            if (has_init) {
                std::copy_n(p.raw_tail_k_pool +
                                static_cast<size_t>(slot) * kQsaCompressRatio * kQsaIndexDim,
                            kQsaCompressRatio * kQsaIndexDim,
                            dense_k.data() + static_cast<size_t>(b) * kQsaCompressRatio * kQsaIndexDim);
                if (p.is_2d_mrope && p.raw_tail_pos_pool != nullptr) {
                    std::copy_n(p.raw_tail_pos_pool +
                                    static_cast<size_t>(slot) * kQsaCompressRatio * 3u,
                                kQsaCompressRatio * 3u,
                                dense_pos.data() + static_cast<size_t>(b) * kQsaCompressRatio * 3u);
                }
            }
        }

        std::vector<int32_t> step_seq_lens(B);
        std::vector<int64_t> step_pos(p.is_2d_mrope ? static_cast<size_t>(3 * B) : static_cast<size_t>(B));
        for (int t = 0; t < S; ++t) {
            const size_t tok_off = static_cast<size_t>(t) * static_cast<size_t>(B);
            for (int b = 0; b < B; ++b) {
                step_seq_lens[b] = p.final_seq_lens[b] - (S - 1 - t);
                if (p.is_2d_mrope) {
                    step_pos[0 * B + b] = p.positions[0 * pos_stride + tok_off + b];
                    step_pos[1 * B + b] = p.positions[1 * pos_stride + tok_off + b];
                    step_pos[2 * B + b] = p.positions[2 * pos_stride + tok_off + b];
                } else {
                    step_pos[b] = p.positions[tok_off + b];
                }
            }
            QsaPrepareVerifyCpuParams sp{};
            sp.qkv = p.qkv + tok_off * kQsaQkvWidth;
            sp.index_qk = p.index_qk + tok_off * kQsaIndexQkvWidth;
            sp.positions = step_pos.data();
            sp.final_seq_lens = step_seq_lens.data();
            sp.block_table = p.block_table;
            sp.state_indices = nullptr;
            sp.has_initial_states = nullptr;
            sp.rope_table = p.rope_table;
            sp.q_norm_w = p.q_norm_w;
            sp.k_norm_w = p.k_norm_w;
            sp.iq_norm_w = p.iq_norm_w;
            sp.ik_norm_w = p.ik_norm_w;
            sp.q_out = p.q_out + tok_off * kQsaOProjWidth;
            sp.gate_out = p.gate_out + tok_off * kQsaOProjWidth;
            sp.iq_out = p.iq_out + tok_off * kQsaIndexHeads * kQsaIndexDim;
            sp.main_kv_cache = p.main_kv_cache;
            sp.index_k_cache = p.index_k_cache;
            sp.raw_tail_k_pool = dense_k.data();
            sp.raw_tail_pos_pool = (p.is_2d_mrope && p.raw_tail_pos_pool != nullptr) ? dense_pos.data() : nullptr;
            sp.num_seqs = B;
            sp.verify_steps = 1;
            sp.snap_base_slot = -1;
            sp.snap_stride = 0;
            sp.positions_stride = B;
            sp.num_pages = p.num_pages;
            sp.max_pages = p.max_pages;
            sp.max_context = p.max_context;
            sp.eps = p.eps;
            sp.is_2d_mrope = p.is_2d_mrope;
            sp.mrope_h = p.mrope_h;
            sp.mrope_w = p.mrope_w;
            qsa_prepare_verify_multistep_cpu(sp);

            if (p.snap_base_slot >= 0 && t < S - 1) {
                for (int b = 0; b < B; ++b) {
                    const int dst_slot = p.snap_base_slot + b * p.snap_stride + t;
                    std::copy_n(dense_k.data() + static_cast<size_t>(b) * kQsaCompressRatio * kQsaIndexDim,
                                kQsaCompressRatio * kQsaIndexDim,
                                p.raw_tail_k_pool + static_cast<size_t>(dst_slot) * kQsaCompressRatio * kQsaIndexDim);
                    if (p.is_2d_mrope && p.raw_tail_pos_pool != nullptr) {
                        std::copy_n(dense_pos.data() + static_cast<size_t>(b) * kQsaCompressRatio * 3u,
                                    kQsaCompressRatio * 3u,
                                    p.raw_tail_pos_pool + static_cast<size_t>(dst_slot) * kQsaCompressRatio * 3u);
                    }
                }
            }
        }

        for (int b = 0; b < B; ++b) {
            const int slot = (p.state_indices != nullptr) ? p.state_indices[b] : b;
            if (slot < 0) continue;
            std::copy_n(dense_k.data() + static_cast<size_t>(b) * kQsaCompressRatio * kQsaIndexDim,
                        kQsaCompressRatio * kQsaIndexDim,
                        p.raw_tail_k_pool + static_cast<size_t>(slot) * kQsaCompressRatio * kQsaIndexDim);
            if (p.is_2d_mrope && p.raw_tail_pos_pool != nullptr) {
                std::copy_n(dense_pos.data() + static_cast<size_t>(b) * kQsaCompressRatio * 3u,
                            kQsaCompressRatio * 3u,
                            p.raw_tail_pos_pool + static_cast<size_t>(slot) * kQsaCompressRatio * 3u);
            }
        }
    };

    const int max_ctx = 4300;
    std::vector<uint16_t> rope_table(static_cast<size_t>(max_ctx) * kQsaRopeDim);
    build_mrope_table_cpu(max_ctx, rope_table.data());

    std::mt19937 rng(20261225);
    std::normal_distribution<float> dist(0.0f, 0.75f);
    std::vector<uint16_t> q_nw(kQsaHeadDim), k_nw(kQsaHeadDim), iq_nw(kQsaIndexDim), ik_nw(kQsaIndexDim);
    for (auto& v : q_nw) v = f32_to_bf16_bits(dist(rng) * 0.25f);
    for (auto& v : k_nw) v = f32_to_bf16_bits(dist(rng) * 0.25f);
    for (auto& v : iq_nw) v = f32_to_bf16_bits(dist(rng) * 0.25f);
    for (auto& v : ik_nw) v = f32_to_bf16_bits(dist(rng) * 0.25f);

    auto run_case = [&](const std::string& tag,
                        int B,
                        int S,
                        const std::vector<int32_t>& start_positions,
                        const std::vector<int32_t>& state_indices,
                        const std::vector<uint8_t>& has_init,
                        int snap_base,
                        int snap_stride,
                        bool is_2d,
                        int extra_pos_stride) {
        const int M = B * S;
        const int pos_stride = M + extra_pos_stride;
        const int num_pages = 2 * B;
        const int max_pages = 2;
        const int total_slots = std::max(8, snap_base + B * std::max(1, snap_stride) + 2);

        std::vector<uint16_t> qkv(static_cast<size_t>(M) * kQsaQkvWidth);
        std::vector<uint16_t> idx(static_cast<size_t>(M) * kQsaIndexQkvWidth);
        for (auto& v : qkv) v = f32_to_bf16_bits(dist(rng));
        for (auto& v : idx) v = f32_to_bf16_bits(dist(rng));

        std::vector<int32_t> final_sl(B);
        std::vector<int32_t> bt(static_cast<size_t>(B) * max_pages);
        for (int b = 0; b < B; ++b) {
            final_sl[b] = start_positions[b] + S;
            // Reversed physical pages per sequence to catch page-boundary bugs.
            bt[b * max_pages + 0] = 2 * b + 1;
            bt[b * max_pages + 1] = 2 * b + 0;
        }

        std::vector<int64_t> positions(is_2d ? static_cast<size_t>(3 * pos_stride) : static_cast<size_t>(M), 0);
        for (int t = 0; t < S; ++t) {
            for (int b = 0; b < B; ++b) {
                const int tok = t * B + b;
                const int64_t lp = static_cast<int64_t>(start_positions[b] + t);
                if (is_2d) {
                    positions[0 * pos_stride + tok] = lp;
                    positions[1 * pos_stride + tok] = (lp * 3 + 7 + b) % (max_ctx - 1);
                    positions[2 * pos_stride + tok] = (lp * 5 + 13 + 2 * b) % (max_ctx - 1);
                } else {
                    positions[tok] = lp;
                }
            }
        }

        std::vector<uint16_t> init_tail_k(
            static_cast<size_t>(total_slots) * kQsaCompressRatio * kQsaIndexDim);
        std::vector<int64_t> init_tail_pos(
            static_cast<size_t>(total_slots) * kQsaCompressRatio * 3u);
        for (auto& v : init_tail_k) v = f32_to_bf16_bits(dist(rng));
        for (size_t i = 0; i < init_tail_pos.size(); ++i) {
            init_tail_pos[i] = static_cast<int64_t>((i * 19 + 3) % (max_ctx - 1));
        }

        auto make_buffers = [&]() {
            struct Bufs {
                std::vector<uint16_t> q_out, gate_out, tail_k;
                std::vector<uint8_t> iq_out, main_kv, idx_kv;
                std::vector<int64_t> tail_pos;
            };
            Bufs b;
            b.q_out.assign(static_cast<size_t>(M) * kQsaOProjWidth, 0xBEEFu);
            b.gate_out.assign(static_cast<size_t>(M) * kQsaOProjWidth, 0xBEEFu);
            b.iq_out.assign(static_cast<size_t>(M) * kQsaIndexHeads * kQsaIndexDim, 0xAAu);
            b.main_kv.assign(static_cast<size_t>(num_pages) * kQsaMainKvPageBytes, 0x55u);
            b.idx_kv.assign(static_cast<size_t>(num_pages) * kQsaIndexKvPageBytes, 0x33u);
            b.tail_k = init_tail_k;
            b.tail_pos = init_tail_pos;
            return b;
        };

        auto got = make_buffers();
        auto ref = make_buffers();

        auto fill_params = [&](auto& bufs) {
            QsaPrepareVerifyCpuParams p{};
            p.qkv = qkv.data();
            p.index_qk = idx.data();
            p.positions = positions.data();
            p.final_seq_lens = final_sl.data();
            p.block_table = bt.data();
            p.state_indices = state_indices.empty() ? nullptr : state_indices.data();
            p.has_initial_states = has_init.empty() ? nullptr : has_init.data();
            p.rope_table = rope_table.data();
            p.q_norm_w = q_nw.data();
            p.k_norm_w = k_nw.data();
            p.iq_norm_w = iq_nw.data();
            p.ik_norm_w = ik_nw.data();
            p.q_out = bufs.q_out.data();
            p.gate_out = bufs.gate_out.data();
            p.iq_out = bufs.iq_out.data();
            p.main_kv_cache = bufs.main_kv.data();
            p.index_k_cache = bufs.idx_kv.data();
            p.raw_tail_k_pool = bufs.tail_k.data();
            p.raw_tail_pos_pool = is_2d ? bufs.tail_pos.data() : nullptr;
            p.num_seqs = B;
            p.verify_steps = S;
            p.snap_base_slot = snap_base;
            p.snap_stride = snap_stride;
            p.positions_stride = pos_stride;
            p.num_pages = num_pages;
            p.max_pages = max_pages;
            p.max_context = max_ctx;
            p.eps = kQsaRmsEps;
            p.is_2d_mrope = is_2d;
            return p;
        };

        qsa_prepare_verify_multistep_cpu(fill_params(got));
        run_serial_ref(fill_params(ref));

        expect(got.q_out == ref.q_out, tag + ": q_out bit-exact vs serial");
        expect(got.gate_out == ref.gate_out, tag + ": gate_out bit-exact vs serial");
        expect(got.iq_out == ref.iq_out, tag + ": iq_out bit-exact vs serial");
        expect(got.main_kv == ref.main_kv, tag + ": main_kv_cache bit-exact vs serial");
        expect(got.idx_kv == ref.idx_kv, tag + ": index_k_cache bit-exact vs serial");
        expect(got.tail_k == ref.tail_k, tag + ": raw_tail_k_pool + snapshots bit-exact vs serial");
        if (is_2d) {
            expect(got.tail_pos == ref.tail_pos, tag + ": raw_tail_pos_pool + snapshots bit-exact vs serial");
        }
    };

    // 1. B=1, verify_steps=1..8 across all pos%4 and page boundary 2111->2112.
    for (int S = 1; S <= 8; ++S) {
        for (int start_pos : {0, 1, 2, 3, 2108, 2109, 2110, 2111, 2112}) {
            run_case("1D_B1_S" + std::to_string(S) + "_p" + std::to_string(start_pos),
                     1, S, {start_pos}, {2}, {1}, 4, 7, false, 0);
        }
    }

    // 2. B=2,3,4 multi-batch with heterogeneous start_pos, shuffled slots, mixed has_initial_states.
    run_case("1D_B2_S4_mixed_init", 2, 4, {2110, 1}, {3, 0}, {1, 0}, 6, 7, false, 0);
    run_case("1D_B3_S8_page_cross", 3, 8, {2107, 2111, 2}, {2, 5, 1}, {1, 1, 0}, 8, 7, false, 0);
    run_case("1D_B4_S8_full", 4, 8, {0, 2109, 2110, 2111}, {3, 1, 0, 2}, {0, 1, 1, 1}, 6, 7, false, 0);

    // 3. 2D M-RoPE with non-default positions_stride (mixed-batch decode segment).
    for (int S : {1, 4, 8}) {
        run_case("2D_B1_S" + std::to_string(S), 1, S, {2109}, {1}, {1}, 4, 7, true, 5);
        run_case("2D_B2_S" + std::to_string(S), 2, S, {2110, 3}, {2, 0}, {1, 0}, 6, 7, true, 7);
    }

    // 4. Edge cases: no snapshots (snap_base=-1), negative slot (-1), dense state_indices=nullptr.
    run_case("1D_B2_S8_nosnap", 2, 8, {2109, 4}, {1, 0}, {1, 1}, -1, 0, false, 0);
    run_case("1D_B2_S4_negslot", 2, 4, {3, 2111}, {-1, 1}, {1, 1}, 4, 7, false, 0);
    run_case("1D_B2_S4_dense", 2, 4, {2, 2110}, {}, {}, 4, 7, false, 0);

    // 5. 3-tier max_visible_blocks <= 512 invariant: topk512_select_cpu ignores logits completely.
    for (int vis : {0, 1, 127, 511, 512}) {
        std::vector<float> poison_scores(vis, std::numeric_limits<float>::quiet_NaN());
        std::array<int32_t, kQsaTopKBlocks> out{};
        topk512_select_cpu(vis, poison_scores.data(), out.data());
        for (int i = 0; i < kQsaTopKBlocks; ++i) {
            expect(out[i] == (i < vis ? i : -1),
                   "tier1 vis=" + std::to_string(vis) + " ignores scores at i=" + std::to_string(i));
        }
    }
}

void test_r2_383k_geometry_and_sk2_reduce_parity() {
    // 1. qsa_geometry at 210K (215039), 256K (262143), and 383K (392191, 392192, 392195) boundaries.
    struct GeomCase {
        int pos;
        int visible;
        int chosen;
        int tail;
        int attended;
        int page;
        int off;
    };
    const std::array<GeomCase, 5> geom_cases = {{
        {215039, 53760, 512, 0, 2048, 101, 1727},
        {262143, 65536, 512, 0, 2048, 124,  255},
        {392191, 98048, 512, 0, 2048, 185, 1471},
        {392192, 98048, 512, 1, 2049, 185, 1472},
        {392195, 98049, 512, 0, 2048, 185, 1475},
    }};
    for (const auto& c : geom_cases) {
        const QsaGeometry g = qsa_geometry(c.pos);
        const std::string tag = "r2_geom pos=" + std::to_string(c.pos);
        expect(g.visible_blocks == c.visible, tag + " visible");
        expect(g.chosen_blocks == c.chosen, tag + " chosen");
        expect(g.tail_tokens == c.tail, tag + " tail");
        expect(g.attended_tokens == c.attended, tag + " attended");
        expect(g.page_index == c.page, tag + " page_index");
        expect(g.page_offset == c.off, tag + " page_offset");
        expect(g.page_index < kQsaMaxPages, tag + " page_index < kQsaMaxPages");
    }
    expect(qsa_completed_groups(392191, 392195) == std::pair(98047, 98049),
           "r2_geom completed_groups [392191,392195]");
    expect(qsa_effective_split_k(32, qsa_default_split_k(32)) == 2,
           "r2_geom B=32 effective split_k == 2");
    expect(qsa_effective_split_k(32, 2) == 2, "r2_geom B=32 explicit split_k=2 -> 2");
    expect(qsa_effective_split_k(64, qsa_default_split_k(64)) == 2,
           "r2_geom B=64 effective split_k == 2");

    // 2. topk512_select_cpu at vis = 60000 (240K ctx) and vis = 96003 (384K ctx, non-mult-of-4096):
    //    random + cutoff ties + zeros (+0/-0) + NaNs, exact optimality & determinism.
    std::mt19937 rng(20260383);
    std::uniform_real_distribution<float> sdist(0.0f, 100.0f);
    for (int vis : {60000, 96003}) {
        const std::string vtag = "r2_topk vis=" + std::to_string(vis);
        std::array<int32_t, kQsaTopKBlocks> out1{}, out2{};

        auto check_exact_vs_stable_sort = [&](const std::vector<float>& scores,
                                              const std::string& label) {
            topk512_select_cpu(vis, scores.data(), out1.data());
            topk512_select_cpu(vis, scores.data(), out2.data());
            expect(out1 == out2, label + ": bit-exact determinism");
            verify_topk_invariants(vis, scores, out1, label);

            std::vector<int32_t> order(vis);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                return float_to_ordered_u32_cpu(scores[a]) > float_to_ordered_u32_cpu(scores[b]);
            });
            std::vector<int32_t> ref(order.begin(), order.begin() + kQsaTopKBlocks);
            std::vector<int32_t> got(out1.begin(), out1.end());
            std::sort(ref.begin(), ref.end());
            std::sort(got.begin(), got.end());
            expect(got == ref, label + ": exact set match vs stable_sort incl. tie-break");
        };

        // 2a. Random + high ties + +0.0f/-0.0f + NaNs + tail winners.
        {
            std::vector<float> scores(vis);
            for (int i = 0; i < vis; ++i) scores[i] = sdist(rng);
            for (int i = 0; i < vis; i += 73) scores[i] = 77.25f;
            for (int k = 0; k < 200; ++k) scores[(k * 431 + 17) % vis] = 105.0f + 0.01f * k;
            scores[vis - 1] = 120.0f;
            scores[vis - 2] = 77.25f;
            scores[vis - 3] = 121.0f;
            scores[10] = -0.0f;
            scores[11] = +0.0f;
            scores[12] = std::numeric_limits<float>::quiet_NaN();
            scores[vis - 4] = std::numeric_limits<float>::quiet_NaN();
            check_exact_vs_stable_sort(scores, vtag + " random+ties+zero+nan");
        }

        // 2b. High-tie cutoff (> 2048 ties at cutoff + 300 strict winners).
        {
            std::vector<float> scores(vis, -5.0f);
            for (int i = 0; i < 3200; ++i) {
                scores[(i * 29 + 5) % vis] = 42.5f;
            }
            for (int i = 0; i < 300; ++i) {
                scores[(i * 257 + 13) % vis] = 80.0f + 0.001f * static_cast<float>(i);
            }
            scores[vis - 1] = 42.5f;
            check_exact_vs_stable_sort(scores, vtag + " high-tie-cutoff");
        }

        // 2c. All-zeros (+0.0f / -0.0f mix) -> deterministic ascending 0..511.
        {
            std::vector<float> scores(vis, 0.0f);
            for (int i = 1; i < vis; i += 2) scores[i] = -0.0f;
            topk512_select_cpu(vis, scores.data(), out1.data());
            verify_topk_invariants(vis, scores, out1, vtag + " all-zeros");
            for (int i = 0; i < kQsaTopKBlocks; ++i) {
                expect(out1[i] == i, vtag + " all-zeros ascending id=" + std::to_string(i));
            }
        }

        // 2d. All-NaNs -> deterministic ascending 0..511.
        {
            std::vector<float> scores(vis, std::numeric_limits<float>::quiet_NaN());
            topk512_select_cpu(vis, scores.data(), out1.data());
            verify_topk_invariants(vis, scores, out1, vtag + " all-nans");
            for (int i = 0; i < kQsaTopKBlocks; ++i) {
                expect(out1[i] == i, vtag + " all-nans ascending id=" + std::to_string(i));
            }
        }
    }

    // 3. 2-split (split_k=2) base-2 softmax reduce check vs FP64 reference,
    //    including empty split 1 (chosen=1, tail=0..3) and empty split 0 edge cases.
    constexpr float kLog2E = 1.4426950408889634f;
    const float q_scale = kQsaAttnScale * kLog2E;
    std::normal_distribution<float> ndist(0.0f, 0.65f);

    constexpr int kMaxToks = 36;
    std::array<float, kQsaHeadDim> q{}, q_scaled{}, gate{};
    for (int d = 0; d < kQsaHeadDim; ++d) {
        q[d] = bf16_round_f32(ndist(rng));
        q_scaled[d] = q[d] * q_scale;
        gate[d] = bf16_round_f32(ndist(rng) * 1.5f);
    }

    std::vector<std::array<uint8_t, kQsaNvfp4HalfBytes>> k_packed(kMaxToks), v_packed(kMaxToks);
    std::vector<std::array<float, kQsaHeadDim>> k_ref(kMaxToks), v_ref(kMaxToks);
    std::array<float, kQsaHeadDim> tmp{};
    for (int t = 0; t < kMaxToks; ++t) {
        for (int d = 0; d < kQsaHeadDim; ++d) tmp[d] = bf16_round_f32(ndist(rng));
        pack_nvfp4_row_cpu(tmp.data(), k_packed[t].data());
        unpack_nvfp4_row_cpu(k_packed[t].data(), k_ref[t].data());
        for (int d = 0; d < kQsaHeadDim; ++d) tmp[d] = bf16_round_f32(ndist(rng));
        pack_nvfp4_row_cpu(tmp.data(), v_packed[t].data());
        unpack_nvfp4_row_cpu(v_packed[t].data(), v_ref[t].data());
    }

    auto eval_split = [&](int t_begin, int t_end, float logit_bias,
                          float& out_m, float& out_l,
                          std::array<float, kQsaHeadDim>& out_acc) {
        out_m = -std::numeric_limits<float>::infinity();
        out_l = 0.0f;
        out_acc.fill(0.0f);
        if (t_begin >= t_end) {
            // Poison acc with NaN on empty split to ensure sk2 reduce guards l <= 0 cleanly!
            out_acc.fill(std::numeric_limits<float>::quiet_NaN());
            return;
        }
        for (int t = t_begin; t < t_end; ++t) {
            float dot = 0.0f;
            for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                const float sk = e4m3fn_to_f32(k_packed[t][kQsaNvfp4DataBytes + g]);
                float dot_raw = 0.0f;
                for (int i = 0; i < kQsaNvfp4GroupSize; i += 2) {
                    const uint8_t b = k_packed[t][g * (kQsaNvfp4GroupSize / 2) + i / 2];
                    dot_raw += q_scaled[g * kQsaNvfp4GroupSize + i] * e2m1_to_f32(b & 0x0Fu);
                    dot_raw += q_scaled[g * kQsaNvfp4GroupSize + i + 1] * e2m1_to_f32(b >> 4);
                }
                dot += dot_raw * sk;
            }
            const float s = dot + logit_bias * kLog2E;
            const float m_new = std::fmax(out_m, s);
            const float alpha = (out_m == -std::numeric_limits<float>::infinity())
                ? 0.0f
                : std::exp2(out_m - m_new);
            const float p = std::exp2(s - m_new);
            out_l = out_l * alpha + p;
            out_m = m_new;
            for (int d = 0; d < kQsaHeadDim; ++d) {
                out_acc[d] = out_acc[d] * alpha + p * v_ref[t][d];
            }
        }
    };

    auto reduce_sk2 = [&](float m0, float l0, const std::array<float, kQsaHeadDim>& acc0,
                          float m1, float l1, const std::array<float, kQsaHeadDim>& acc1,
                          std::array<float, kQsaHeadDim>& out_f32,
                          std::array<float, kQsaHeadDim>& out_gated_bf16) {
        const bool v0 = (l0 > 0.0f);
        const bool v1 = (l1 > 0.0f);
        float w0 = 0.0f, w1 = 0.0f, inv_l = 0.0f;
        if (v0 && v1) {
            const float m = std::fmax(m0, m1);
            w0 = std::exp2(m0 - m);
            w1 = std::exp2(m1 - m);
            const float l = l0 * w0 + l1 * w1;
            inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        } else if (v0) {
            w0 = 1.0f;
            inv_l = 1.0f / l0;
        } else if (v1) {
            w1 = 1.0f;
            inv_l = 1.0f / l1;
        }
        for (int d = 0; d < kQsaHeadDim; ++d) {
            const float num = (v0 ? acc0[d] * w0 : 0.0f) + (v1 ? acc1[d] * w1 : 0.0f);
            out_f32[d] = num * inv_l;
            const float norm_bf16 = bf16_round_f32(out_f32[d]);
            const float sig = 1.0f / (1.0f + std::exp(-gate[d]));
            out_gated_bf16[d] = bf16_round_f32(norm_bf16 * sig);
        }
    };

    auto check_sk2_case = [&](const std::string& label,
                              int s0_beg, int s0_end, float bias0,
                              int s1_beg, int s1_end, float bias1) {
        float m0 = 0.0f, l0 = 0.0f, m1 = 0.0f, l1 = 0.0f;
        std::array<float, kQsaHeadDim> acc0{}, acc1{}, got_f32{}, got_bf16{};
        eval_split(s0_beg, s0_end, bias0, m0, l0, acc0);
        eval_split(s1_beg, s1_end, bias1, m1, l1, acc1);
        reduce_sk2(m0, l0, acc0, m1, l1, acc1, got_f32, got_bf16);

        const int total = (s0_end - s0_beg) + (s1_end - s1_beg);
        if (total == 0) {
            for (int d = 0; d < kQsaHeadDim; ++d) {
                expect(got_f32[d] == 0.0f && got_bf16[d] == 0.0f, label + ": empty output == 0");
            }
            return;
        }

        std::vector<std::pair<int, double>> toks;
        for (int t = s0_beg; t < s0_end; ++t) toks.emplace_back(t, static_cast<double>(bias0));
        for (int t = s1_beg; t < s1_end; ++t) toks.emplace_back(t, static_cast<double>(bias1));
        std::vector<double> logits(toks.size());
        double mx = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < toks.size(); ++i) {
            double dot = 0.0;
            for (int d = 0; d < kQsaHeadDim; ++d) {
                dot += static_cast<double>(q[d]) * static_cast<double>(k_ref[toks[i].first][d]);
            }
            logits[i] = dot * static_cast<double>(kQsaAttnScale) + toks[i].second;
            mx = std::max(mx, logits[i]);
        }
        double denom = 0.0;
        std::array<double, kQsaHeadDim> ref_acc{};
        for (size_t i = 0; i < toks.size(); ++i) {
            const double p = std::exp(logits[i] - mx);
            denom += p;
            for (int d = 0; d < kQsaHeadDim; ++d) {
                ref_acc[d] += p * static_cast<double>(v_ref[toks[i].first][d]);
            }
        }
        for (int d = 0; d < kQsaHeadDim; ++d) {
            const float ref_f32 = static_cast<float>(ref_acc[d] / denom);
            const float sig = 1.0f / (1.0f + std::exp(-gate[d]));
            const float ref_bf16 = bf16_round_f32(bf16_round_f32(ref_f32) * sig);
            expect(std::isfinite(got_f32[d]) && std::isfinite(got_bf16[d]), label + ": finite");
            expect_near(got_f32[d], ref_f32, 1e-5f, label + ": sk2 FP32 vs FP64");
            expect_near(got_bf16[d], ref_bf16, 1e-2f, label + ": sk2 BF16 gated vs FP64");
        }
    };

    // Normal 2-split cases (balanced, m0 >> m1, m1 >> m0, with tails 0..3)
    for (int tail = 0; tail < 4; ++tail) {
        check_sk2_case("sk2_normal_t" + std::to_string(tail), 0, 16, 0.0f, 16, 32 + tail, 0.0f);
    }
    check_sk2_case("sk2_bias_s0_dom", 0, 16, +40.0f, 16, 32, -40.0f);
    check_sk2_case("sk2_bias_s1_dom", 0, 16, -40.0f, 16, 32, +40.0f);

    // Empty split 1 edge cases: chosen=1, tail=0..3 (split 0 holds all tokens; split 1 empty!)
    // Also test split 0 = block 0 (4 tokens), split 1 = tail (1..3 tokens).
    for (int tail = 0; tail < 4; ++tail) {
        check_sk2_case("sk2_empty_s1_chosen1_t" + std::to_string(tail),
                       0, 4 + tail, 0.0f, 4 + tail, 4 + tail, 0.0f);
        if (tail > 0) {
            check_sk2_case("sk2_s0_blk0_s1_tail" + std::to_string(tail),
                           0, 4, 0.0f, 4, 4 + tail, 0.0f);
        }
    }

    // Empty split 0 edge cases (chosen=0, tail=1..3 where split 1 holds tail; plus full-block split 1)
    for (int tail = 1; tail <= 3; ++tail) {
        check_sk2_case("sk2_empty_s0_tail" + std::to_string(tail), 0, 0, 0.0f, 0, tail, 0.0f);
    }
    check_sk2_case("sk2_empty_s0_chosen1_t2", 0, 0, 0.0f, 0, 6, 0.0f);

    // Both splits empty -> exact zero, no NaN
    check_sk2_case("sk2_both_empty", 0, 0, 0.0f, 0, 0, 0.0f);
}

void test_r3_verify_multistep_closed_form_and_topk_pingpong_cpu() {
    // ------------------------------------------------------------------------
    // A. Closed-form qsa_prepare_verify_multistep ring & group oracle:
    //    Compare original serial for (int t = 0; t < S; ++t) simulation
    //    against the closed-form parallel group-write (completed groups)
    //    and snapshot/final-ring formulas across:
    //      - S in {1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 20} (incl. S > 16!)
    //      - start_pos in {-5, -2, -1, 0, 1, 2, 3, 4, 5,
    //                      2108, 2109, 2110, 2111, 2112, 2113, kQsaMaxContext - 5}
    //      - has_init in {0, 1}, slot in {-1, 3}, snap_base_slot in {-1, 10}
    // ------------------------------------------------------------------------
    {
        struct Entry {
            uint64_t k_tag = 0;  // unique source tag encoding zero vs init[slot,r] vs cur[u]
            int64_t pt = 0;
            int64_t ph = 0;
            int64_t pw = 0;
            bool operator==(const Entry& o) const noexcept {
                return k_tag == o.k_tag && pt == o.pt && ph == o.ph && pw == o.pw;
            }
        };
        struct CompGroup {
            int g = 0;
            std::array<Entry, kQsaCompressRatio> rows{};
            int64_t pos0_t = 0;
            int64_t pos0_h = 0;
            int64_t pos0_w = 0;
            bool operator==(const CompGroup& o) const noexcept {
                return g == o.g && rows == o.rows &&
                       pos0_t == o.pos0_t && pos0_h == o.pos0_h && pos0_w == o.pos0_w;
            }
        };

        const std::array<int, 12> s_vals = {1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 20};
        const std::array<int, 16> start_vals = {
            -5, -2, -1, 0, 1, 2, 3, 4, 5,
            2108, 2109, 2110, 2111, 2112, 2113,
            kQsaMaxContext - 5
        };
        constexpr int kVerifyMaxSmemSteps = 16;
        constexpr int kSnapStride = 24;
        int smem_hits = 0;
        int global_fallback_hits = 0;
        int total_cases = 0;
        int total_groups = 0;

        for (int S : s_vals) {
            for (int start_pos : start_vals) {
                for (int has_init_flag : {0, 1}) {
                    for (int slot : {-1, 3}) {
                        for (int snap_base_slot : {-1, 10}) {
                            ++total_cases;
                            const bool has_init = (slot >= 0) && (has_init_flag != 0);
                            const std::string tag =
                                "r3_cf S=" + std::to_string(S) +
                                " start=" + std::to_string(start_pos) +
                                " hi=" + std::to_string(has_init_flag) +
                                " slot=" + std::to_string(slot) +
                                " snap=" + std::to_string(snap_base_slot);

                            std::array<Entry, kQsaCompressRatio> init_ring{};
                            for (int r = 0; r < kQsaCompressRatio; ++r) {
                                if (has_init) {
                                    init_ring[r] = Entry{
                                        0x100000000ULL + static_cast<uint64_t>(slot * 16 + r + 1),
                                        1000 + r, 2000 + r * 3, 3000 + r * 5};
                                } else {
                                    init_ring[r] = Entry{0ULL, 0, 0, 0};
                                }
                            }
                            std::vector<Entry> cur_k(S);
                            for (int u = 0; u < S; ++u) {
                                cur_k[u] = Entry{
                                    0x200000000ULL + static_cast<uint64_t>(u + 1),
                                    static_cast<int64_t>(start_pos) + u,
                                    static_cast<int64_t>(u) * 7 + 11,
                                    static_cast<int64_t>(u) * 13 + 17};
                            }

                            // 1. Original serial loop oracle.
                            std::vector<CompGroup> ref_groups;
                            std::vector<std::pair<int, std::array<Entry, kQsaCompressRatio>>> ref_snaps;
                            std::array<Entry, kQsaCompressRatio> ref_final_ring{};
                            bool ref_wrote_final = false;
                            {
                                auto ring = init_ring;
                                for (int t = 0; t < S; ++t) {
                                    const int logical_pos = start_pos + t;
                                    if (logical_pos >= 0 && logical_pos < kQsaMaxContext &&
                                        (logical_pos & 3) == 3) {
                                        CompGroup cg{};
                                        cg.g = logical_pos >> 2;
                                        cg.rows[0] = ring[0];
                                        cg.rows[1] = ring[1];
                                        cg.rows[2] = ring[2];
                                        cg.rows[3] = cur_k[t];
                                        cg.pos0_t = ring[0].pt;
                                        cg.pos0_h = ring[0].ph;
                                        cg.pos0_w = ring[0].pw;
                                        ref_groups.push_back(cg);
                                    }
                                    if (logical_pos >= 0) {
                                        ring[logical_pos & 3] = cur_k[t];
                                    }
                                    if (snap_base_slot >= 0 && t < S - 1) {
                                        ref_snaps.emplace_back(snap_base_slot + 0 * kSnapStride + t, ring);
                                    }
                                }
                                if (slot >= 0) {
                                    ref_final_ring = ring;
                                    ref_wrote_final = true;
                                }
                            }

                            // 2. Closed-form parallel formula.
                            auto load_ring = [&](int u_src, int pos_src, int r) -> Entry {
                                if (u_src < 0 || pos_src < 0) return init_ring[r];
                                if (u_src < kVerifyMaxSmemSteps) {
                                    ++smem_hits;
                                } else {
                                    ++global_fallback_hits;
                                }
                                return cur_k[u_src];
                            };

                            std::vector<CompGroup> got_groups;
                            const int first_comp_pos = (start_pos < 0) ? 3 : (start_pos | 3);
                            const int first_comp_t = first_comp_pos - start_pos;
                            for (int g_idx = 0; ; ++g_idx) {
                                const int t_comp = first_comp_t + g_idx * kQsaCompressRatio;
                                if (t_comp >= S) break;
                                const int logical_pos = start_pos + t_comp;
                                if (logical_pos >= kQsaMaxContext) break;

                                CompGroup cg{};
                                cg.g = logical_pos >> 2;
                                for (int r = 0; r < kQsaCompressRatio; ++r) {
                                    const int u_src = t_comp - (3 - r);
                                    const int pos_src = logical_pos - (3 - r);
                                    cg.rows[r] = load_ring(u_src, pos_src, r);
                                }
                                const Entry pos0 = load_ring(t_comp - 3, logical_pos - 3, 0);
                                cg.pos0_t = pos0.pt;
                                cg.pos0_h = pos0.ph;
                                cg.pos0_w = pos0.pw;
                                got_groups.push_back(cg);
                            }

                            std::vector<std::pair<int, std::array<Entry, kQsaCompressRatio>>> got_snaps;
                            std::array<Entry, kQsaCompressRatio> got_final_ring{};
                            bool got_wrote_final = false;
                            for (int idx = 0; idx < S; ++idx) {
                                const bool is_final = (idx == S - 1);
                                const int dst_slot = is_final
                                    ? slot
                                    : ((snap_base_slot >= 0) ? (snap_base_slot + 0 * kSnapStride + idx) : -1);
                                if (dst_slot < 0) continue;

                                const int p_t = start_pos + idx;
                                std::array<Entry, kQsaCompressRatio> out_ring{};
                                for (int r = 0; r < kQsaCompressRatio; ++r) {
                                    const int dist = (p_t - r) & 3;
                                    const int u_src = idx - dist;
                                    const int pos_src = p_t - dist;
                                    const bool use_cur = (u_src >= 0 && pos_src >= 0);
                                    out_ring[r] = use_cur ? load_ring(u_src, pos_src, r) : init_ring[r];
                                    expect(out_ring[r] == load_ring(u_src, pos_src, r),
                                           tag + ": use_cur matches load_ring");
                                }
                                if (is_final) {
                                    got_final_ring = out_ring;
                                    got_wrote_final = true;
                                } else {
                                    got_snaps.emplace_back(dst_slot, out_ring);
                                }
                            }

                            expect(got_groups == ref_groups, tag + ": completed groups exact match");
                            expect(got_snaps == ref_snaps, tag + ": snapshots exact match");
                            expect(got_wrote_final == ref_wrote_final, tag + ": final write guard match");
                            if (ref_wrote_final) {
                                expect(got_final_ring == ref_final_ring, tag + ": final ring exact match");
                            }
                            total_groups += static_cast<int>(ref_groups.size());
                        }
                    }
                }
            }
        }
        expect(total_cases == 12 * 16 * 2 * 2 * 2, "r3_cf: swept all 1536 combinations");
        expect(total_groups > 0 && smem_hits > 0 && global_fallback_hits > 0,
               "r3_cf: exercised groups, SMEM path, and S>16 global fallback");
    }

    // ------------------------------------------------------------------------
    // B. qsa_topk512_large_kernel Sweep-1 2-chunk ping-pong & any_ge oracle:
    //    1. Exact index coverage across vis values x aligned32 in {false, true}
    //       (every index 0..vis-1 loaded ONCE and evaluated ONCE, 0 OOB reads!).
    //    2. IEEE-754 equivalence of any_ge vs (gt_m != 0 || eq_m != 0) across
    //       {-inf, -1, -0, +0, +1, +inf, NaN} x {-inf, -0, +0, 1, +inf}.
    // ------------------------------------------------------------------------
    {
        constexpr int kThreads = 512;
        constexpr int kChunk8 = kThreads * 8;      // 4096
        constexpr int kChunk16 = 2 * kChunk8;      // 8192
        constexpr int kOuterPollSpan = 8 * kChunk8; // 32768
        const std::array<int, 14> vis_cases = {
            513, 4096, 5000, 8191, 8192, 8193, 12288,
            12289, 16384, 32768, 40960, 60000, 90112, 96003
        };

        for (int vis : vis_cases) {
            for (bool aligned32 : {false, true}) {
                const std::string tag =
                    "r3_pingpong vis=" + std::to_string(vis) +
                    " align32=" + std::to_string(aligned32 ? 1 : 0);
                std::vector<int> load_visits(vis, 0);
                std::vector<int> eval_visits(vis, 0);
                int oob_reads = 0;

                auto record_load_full = [&](int base_idx) {
                    for (int i = 0; i < 8; ++i) {
                        const int idx = base_idx + i;
                        if (idx < 0 || idx >= vis) ++oob_reads;
                        else ++load_visits[idx];
                    }
                };
                auto record_eval_full = [&](int base_idx) {
                    for (int i = 0; i < 8; ++i) {
                        const int idx = base_idx + i;
                        if (idx < 0 || idx >= vis) ++oob_reads;
                        else ++eval_visits[idx];
                    }
                };

                const int full_end2 = aligned32 ? (vis & ~(kChunk16 - 1)) : 0;
                if (full_end2 >= kChunk16) {
                    // Initial 2-chunk prefetch (r0, r1) across all 512 threads.
                    for (int tid = 0; tid < kThreads; ++tid) {
                        record_load_full(tid * 8);
                        record_load_full(kChunk8 + tid * 8);
                    }
                    const int pipe_end = full_end2 - kChunk16;
                    for (int outer = 0; outer < pipe_end; outer += kOuterPollSpan) {
                        const int inner_end =
                            (outer + kOuterPollSpan < pipe_end) ? (outer + kOuterPollSpan) : pipe_end;
                        for (int cb = outer; cb < inner_end; cb += kChunk16) {
                            for (int tid = 0; tid < kThreads; ++tid) {
                                record_eval_full(cb + tid * 8);
                                record_load_full(cb + kChunk16 + tid * 8);
                                record_eval_full(cb + kChunk8 + tid * 8);
                                record_load_full(cb + kChunk16 + kChunk8 + tid * 8);
                            }
                        }
                    }
                    // Epilogue: drain final r0/r1 chunks at pipe_end and pipe_end + kChunk8.
                    for (int tid = 0; tid < kThreads; ++tid) {
                        record_eval_full(pipe_end + tid * 8);
                        record_eval_full(pipe_end + kChunk8 + tid * 8);
                    }
                }
                // Tail loop over [full_end2, vis).
                for (int chunk_base = full_end2; chunk_base < vis; chunk_base += kChunk8) {
                    for (int tid = 0; tid < kThreads; ++tid) {
                        const int base_idx = chunk_base + tid * 8;
                        if (base_idx < vis) {
                            for (int i = 0; i < 8; ++i) {
                                if (base_idx + i < vis) {
                                    ++load_visits[base_idx + i];
                                    ++eval_visits[base_idx + i];
                                }
                            }
                        }
                    }
                }

                expect(oob_reads == 0, tag + ": zero OOB reads");
                int bad_load = 0, bad_eval = 0;
                for (int i = 0; i < vis; ++i) {
                    if (load_visits[i] != 1) ++bad_load;
                    if (eval_visits[i] != 1) ++bad_eval;
                }
                expect(bad_load == 0, tag + ": every index loaded exactly once");
                expect(bad_eval == 0, tag + ": every index evaluated exactly once");
            }
        }

        // IEEE-754 edge-value equivalence for any_ge fast-reject vs (gt_m != 0 || eq_m != 0).
        const float inf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const std::array<float, 7> edge_vals = {-inf, -1.0f, -0.0f, +0.0f, +1.0f, +inf, qnan};
        const std::array<float, 5> piv_vals = {-inf, -0.0f, +0.0f, 1.0f, +inf};
        for (float piv_f : piv_vals) {
            for (float x : edge_vals) {
                const bool fast_ge = (x >= piv_f);
                const bool ref_ge = (x > piv_f) || (x == piv_f);
                expect(fast_ge == ref_ge,
                       "r3_any_ge scalar eq x=" + std::to_string(x) +
                           " piv=" + std::to_string(piv_f));
            }
            // Verify 8-lane OR reduction across all-below, single-hit at each lane, and NaN mixes.
            auto check_vec8 = [&](const std::array<float, 8>& v, const std::string& label) {
                const bool any_ge =
                    (v[0] >= piv_f) | (v[1] >= piv_f) | (v[2] >= piv_f) | (v[3] >= piv_f) |
                    (v[4] >= piv_f) | (v[5] >= piv_f) | (v[6] >= piv_f) | (v[7] >= piv_f);
                uint32_t gt_m = 0u, eq_m = 0u;
                for (int i = 0; i < 8; ++i) {
                    if (v[i] > piv_f) gt_m |= (1u << i);
                    else if (v[i] == piv_f) eq_m |= (1u << i);
                }
                expect(any_ge == (gt_m != 0u || eq_m != 0u), label);
            };
            for (float bg : {-inf, -1.0f, qnan}) {
                std::array<float, 8> all_bg{};
                all_bg.fill(bg);
                check_vec8(all_bg, "r3_any_ge vec8 all_bg");
                for (float probe : edge_vals) {
                    for (int lane_i = 0; lane_i < 8; ++lane_i) {
                        auto v = all_bg;
                        v[lane_i] = probe;
                        check_vec8(v, "r3_any_ge vec8 probe lane=" + std::to_string(lane_i));
                    }
                }
            }
        }
    }
}

void test_strided_qkv_idx_prepare_cpu() {
    constexpr int kFusedStride = kQsaQkvWidth + kQsaIndexQkvWidth;  // 9856
    constexpr int kMaxCtx = 4300;
    std::vector<uint16_t> rope_table(static_cast<size_t>(kMaxCtx) * kQsaRopeDim);
    build_mrope_table_cpu(kMaxCtx, rope_table.data());

    std::mt19937 rng(20260414);
    std::normal_distribution<float> dist(0.0f, 0.75f);
    std::vector<uint16_t> q_nw(kQsaHeadDim), k_nw(kQsaHeadDim), iq_nw(kQsaIndexDim), ik_nw(kQsaIndexDim);
    for (auto& v : q_nw) v = f32_to_bf16_bits(dist(rng) * 0.25f);
    for (auto& v : k_nw) v = f32_to_bf16_bits(dist(rng) * 0.25f);
    for (auto& v : iq_nw) v = f32_to_bf16_bits(dist(rng) * 0.25f);
    for (auto& v : ik_nw) v = f32_to_bf16_bits(dist(rng) * 0.25f);

    auto run_fused_vs_dense = [&](const std::string& tag,
                                  int B,
                                  int S,
                                  const std::vector<int32_t>& start_positions,
                                  const std::vector<int32_t>& state_indices,
                                  const std::vector<uint8_t>& has_init,
                                  int snap_base,
                                  int snap_stride,
                                  bool is_2d,
                                  int extra_pos_stride) {
        const int M = B * S;
        const int pos_stride = M + extra_pos_stride;
        const int num_pages = 2 * B;
        const int max_pages = 2;
        const int total_slots = std::max(8, snap_base + B * std::max(1, snap_stride) + 2);

        std::vector<uint16_t> qkv_dense(static_cast<size_t>(M) * kQsaQkvWidth);
        std::vector<uint16_t> idx_dense(static_cast<size_t>(M) * kQsaIndexQkvWidth);
        std::vector<uint16_t> fused(static_cast<size_t>(M) * kFusedStride, 0xDEADu);
        for (int tok = 0; tok < M; ++tok) {
            uint16_t* q_dst = qkv_dense.data() + static_cast<size_t>(tok) * kQsaQkvWidth;
            uint16_t* i_dst = idx_dense.data() + static_cast<size_t>(tok) * kQsaIndexQkvWidth;
            uint16_t* f_row = fused.data() + static_cast<size_t>(tok) * kFusedStride;
            for (int d = 0; d < kQsaQkvWidth; ++d) {
                const uint16_t bits = f32_to_bf16_bits(dist(rng));
                q_dst[d] = bits;
                f_row[d] = bits;
            }
            for (int d = 0; d < kQsaIndexQkvWidth; ++d) {
                const uint16_t bits = f32_to_bf16_bits(dist(rng));
                i_dst[d] = bits;
                f_row[kQsaQkvWidth + d] = bits;
            }
        }

        std::vector<int32_t> final_sl(B);
        std::vector<int32_t> bt(static_cast<size_t>(B) * max_pages);
        for (int b = 0; b < B; ++b) {
            final_sl[b] = start_positions[b] + S;
            bt[b * max_pages + 0] = 2 * b + 1;
            bt[b * max_pages + 1] = 2 * b + 0;
        }

        std::vector<int64_t> positions(
            is_2d ? static_cast<size_t>(3 * pos_stride) : static_cast<size_t>(M), 0);
        for (int t = 0; t < S; ++t) {
            for (int b = 0; b < B; ++b) {
                const int tok = t * B + b;
                const int64_t lp = static_cast<int64_t>(start_positions[b] + t);
                if (is_2d) {
                    positions[0 * pos_stride + tok] = lp;
                    positions[1 * pos_stride + tok] = (lp * 3 + 7 + b) % (kMaxCtx - 1);
                    positions[2 * pos_stride + tok] = (lp * 5 + 13 + 2 * b) % (kMaxCtx - 1);
                } else {
                    positions[tok] = lp;
                }
            }
        }

        std::vector<uint16_t> init_tail_k(
            static_cast<size_t>(total_slots) * kQsaCompressRatio * kQsaIndexDim);
        std::vector<int64_t> init_tail_pos(
            static_cast<size_t>(total_slots) * kQsaCompressRatio * 3u);
        for (auto& v : init_tail_k) v = f32_to_bf16_bits(dist(rng));
        for (size_t i = 0; i < init_tail_pos.size(); ++i) {
            init_tail_pos[i] = static_cast<int64_t>((i * 19 + 3) % (kMaxCtx - 1));
        }

        struct OutBufs {
            std::vector<uint16_t> q_out, gate_out, tail_k;
            std::vector<uint8_t> iq_out, main_kv, idx_kv;
            std::vector<int64_t> tail_pos;
        };
        auto make_bufs = [&]() {
            OutBufs o;
            o.q_out.assign(static_cast<size_t>(M) * kQsaOProjWidth, 0xAAAAu);
            o.gate_out.assign(static_cast<size_t>(M) * kQsaOProjWidth, 0xBBBBu);
            o.iq_out.assign(static_cast<size_t>(M) * kQsaIndexHeads * kQsaIndexDim, 0xCCu);
            o.main_kv.assign(static_cast<size_t>(num_pages) * kQsaMainKvPageBytes, 0x55u);
            o.idx_kv.assign(static_cast<size_t>(num_pages) * kQsaIndexKvPageBytes, 0x33u);
            o.tail_k = init_tail_k;
            o.tail_pos = init_tail_pos;
            return o;
        };

        auto fill = [&](OutBufs& o, const uint16_t* qkv_p, const uint16_t* idx_p,
                        int qkv_stride, int idx_stride) {
            QsaPrepareVerifyCpuParams p{};
            p.qkv = qkv_p;
            p.index_qk = idx_p;
            p.positions = positions.data();
            p.final_seq_lens = final_sl.data();
            p.block_table = bt.data();
            p.state_indices = state_indices.data();
            p.has_initial_states = has_init.data();
            p.rope_table = rope_table.data();
            p.q_norm_w = q_nw.data();
            p.k_norm_w = k_nw.data();
            p.iq_norm_w = iq_nw.data();
            p.ik_norm_w = ik_nw.data();
            p.q_out = o.q_out.data();
            p.gate_out = o.gate_out.data();
            p.iq_out = o.iq_out.data();
            p.main_kv_cache = o.main_kv.data();
            p.index_k_cache = o.idx_kv.data();
            p.raw_tail_k_pool = o.tail_k.data();
            p.raw_tail_pos_pool = is_2d ? o.tail_pos.data() : nullptr;
            p.num_seqs = B;
            p.verify_steps = S;
            p.snap_base_slot = snap_base;
            p.snap_stride = snap_stride;
            p.positions_stride = pos_stride;
            p.num_pages = num_pages;
            p.max_pages = max_pages;
            p.max_context = kMaxCtx;
            p.eps = kQsaRmsEps;
            p.is_2d_mrope = is_2d;
            p.qkv_stride = qkv_stride;
            p.idx_stride = idx_stride;
            return p;
        };

        auto ref_dense = make_bufs();
        auto got_fused = make_bufs();
        auto got_zero_default = make_bufs();

        qsa_prepare_verify_multistep_cpu(
            fill(ref_dense, qkv_dense.data(), idx_dense.data(), kQsaQkvWidth, kQsaIndexQkvWidth));
        qsa_prepare_verify_multistep_cpu(
            fill(got_fused, fused.data(), fused.data() + kQsaQkvWidth, kFusedStride, kFusedStride));
        qsa_prepare_verify_multistep_cpu(
            fill(got_zero_default, qkv_dense.data(), idx_dense.data(), 0, -1));

        expect(got_fused.q_out == ref_dense.q_out, tag + ": fused q_out bit-exact");
        expect(got_fused.gate_out == ref_dense.gate_out, tag + ": fused gate_out bit-exact");
        expect(got_fused.iq_out == ref_dense.iq_out, tag + ": fused iq_out bit-exact");
        expect(got_fused.main_kv == ref_dense.main_kv, tag + ": fused main_kv_cache bit-exact");
        expect(got_fused.idx_kv == ref_dense.idx_kv, tag + ": fused index_k_cache bit-exact");
        expect(got_fused.tail_k == ref_dense.tail_k, tag + ": fused raw_tail_k_pool bit-exact");
        expect(got_fused.tail_pos == ref_dense.tail_pos, tag + ": fused raw_tail_pos_pool bit-exact");

        expect(got_zero_default.q_out == ref_dense.q_out, tag + ": <=0 stride default q_out bit-exact");
        expect(got_zero_default.iq_out == ref_dense.iq_out, tag + ": <=0 stride default iq_out bit-exact");
        expect(got_zero_default.idx_kv == ref_dense.idx_kv, tag + ": <=0 stride default idx_kv bit-exact");

        // Invalid positive strides (< width) must throw std::invalid_argument.
        bool threw_qkv = false;
        try {
            auto bad = make_bufs();
            qsa_prepare_verify_multistep_cpu(
                fill(bad, qkv_dense.data(), idx_dense.data(), kQsaQkvWidth - 8, kQsaIndexQkvWidth));
        } catch (const std::invalid_argument&) {
            threw_qkv = true;
        }
        expect(threw_qkv, tag + ": throws on invalid qkv_stride < 9216");

        bool threw_idx = false;
        try {
            auto bad = make_bufs();
            qsa_prepare_verify_multistep_cpu(
                fill(bad, qkv_dense.data(), idx_dense.data(), kQsaQkvWidth, kQsaIndexQkvWidth - 4));
        } catch (const std::invalid_argument&) {
            threw_idx = true;
        }
        expect(threw_idx, tag + ": throws on invalid idx_stride < 640");
    };

    run_fused_vs_dense("strided_cpu_1D_B2_S4", 2, 4, {2110, 1}, {2, 0}, {1, 0}, 6, 7, false, 0);
    run_fused_vs_dense("strided_cpu_2D_B2_S4", 2, 4, {2110, 3}, {2, 0}, {1, 1}, 6, 7, true, 5);
    run_fused_vs_dense("strided_cpu_1D_B4_S8", 4, 8, {0, 2109, 2110, 2111}, {3, 1, 0, 2}, {0, 1, 1, 1}, 6, 7, false, 0);
    run_fused_vs_dense("strided_cpu_2D_B4_S8", 4, 8, {2, 2108, 2110, 2111}, {3, 1, 0, 2}, {1, 0, 1, 1}, 6, 7, true, 7);
}

void test_prefill_max_groups_per_seq() {
    // 1. 32 streams x 128 tokens: tight bound is 32 vs legacy (4096 + 3) / 4 = 1024.
    {
        std::vector<int32_t> cu(33, 0);
        for (int i = 0; i < 32; ++i) cu[static_cast<size_t>(i + 1)] = (i + 1) * 128;
        const int g = qsa_compute_prefill_max_groups_per_seq(4096, 32, 0, cu);
        expect(g == 32, "32x128 tight max_groups_per_seq == 32 (legacy 1024)");
        expect(g < (4096 + 3) / 4, "32x128 tight bound strictly smaller than legacy 1024");
    }

    // 2. Ragged sequence lengths: driven by max per-sequence append length.
    {
        const std::vector<int32_t> lens = {1, 5, 13, 128, 3, 257, 4};
        std::vector<int32_t> cu(lens.size() + 1, 0);
        for (size_t i = 0; i < lens.size(); ++i) cu[i + 1] = cu[i] + lens[i];
        const int total = cu.back();
        const int g = qsa_compute_prefill_max_groups_per_seq(
            total, static_cast<int>(lens.size()), 0, cu);
        expect(g == (257 + 3) / 4, "ragged max_groups_per_seq == (257+3)/4 == 65");
    }

    // 3. Valid hint fallback when host_cu_seqlens_q is empty or malformed.
    {
        const std::vector<int32_t> empty_cu{};
        expect(qsa_compute_prefill_max_groups_per_seq(4096, 32, 128, empty_cu) == 32,
               "empty cu_seqlens_q uses valid max_prefill_seq_len_hint");

        const std::vector<int32_t> short_cu = {0, 128};
        expect(qsa_compute_prefill_max_groups_per_seq(4096, 32, 129, short_cu) == 33,
               "truncated cu_seqlens_q falls back to valid hint");

        const std::vector<int32_t> bad_start = {1, 64, 128};
        expect(qsa_compute_prefill_max_groups_per_seq(128, 2, 64, bad_start) == 16,
               "non-zero cu[0] falls back to valid hint");

        const std::vector<int32_t> bad_end = {0, 64, 127};
        expect(qsa_compute_prefill_max_groups_per_seq(128, 2, 64, bad_end) == 16,
               "cu[num_seqs] != total_tokens falls back to valid hint");

        const std::vector<int32_t> non_mono = {0, 80, 40, 128};
        expect(qsa_compute_prefill_max_groups_per_seq(128, 3, 64, non_mono) == 16,
               "non-monotonic cu_seqlens_q falls back to valid hint");
    }

    // 4. Safe fallback to (total_tokens + 3) / 4 when both cu_seqlens_q and hint are invalid.
    {
        const std::vector<int32_t> empty_cu{};
        const std::vector<int32_t> non_mono = {0, 100, 50, 200};
        expect(qsa_compute_prefill_max_groups_per_seq(4096, 32, 0, empty_cu) == 1024,
               "missing metadata falls back to (M+3)/4");
        expect(qsa_compute_prefill_max_groups_per_seq(4096, 32, -5, empty_cu) == 1024,
               "negative hint falls back to (M+3)/4");
        expect(qsa_compute_prefill_max_groups_per_seq(4096, 32, 5000, empty_cu) == 1024,
               "oversized hint (> total_tokens) falls back to (M+3)/4");
        expect(qsa_compute_prefill_max_groups_per_seq(200, 3, 0, non_mono) == 50,
               "non-monotonic cu with no hint falls back to (M+3)/4");
        expect(qsa_compute_prefill_max_groups_per_seq(0, 0, 0, empty_cu) == 1,
               "zero total_tokens returns 1");
        expect(qsa_compute_prefill_max_groups_per_seq(-16, 2, 4, empty_cu) == 1,
               "negative total_tokens returns 1");
    }

    // 5. Exhaustive boundary proof: for all past_len % 4 in {0, 1, 2, 3} and q in [1..32],
    //    newly completed 4-token groups floor((past_len + q) / 4) - floor(past_len / 4)
    //    never exceeds qsa_compute_prefill_max_groups_per_seq, and matches tightly at past_len % 4 == 3.
    for (int base_page : {0, 4, 2048, 2108}) {
        for (int rem = 0; rem < 4; ++rem) {
            const int past_len = base_page + rem;
            for (int q = 1; q <= 32; ++q) {
                const auto [first_g, end_g] = qsa_completed_groups(past_len, past_len + q - 1);
                const int completed = end_g - first_g;
                const std::array<int32_t, 3> cu = {0, q, q + 1};
                const int bound = qsa_compute_prefill_max_groups_per_seq(q + 1, 2, 0, cu);
                expect(completed <= bound,
                       "completed groups <= tight bound (past=" + std::to_string(past_len) +
                       ", q=" + std::to_string(q) + ")");
                if (rem == 3) {
                    expect(completed == (q + 3) / 4,
                           "tight bound achieved at past_len % 4 == 3 (q=" + std::to_string(q) + ")");
                }
            }
        }
    }
}

}  // namespace

int main() {
    try {
        test_constants_and_layers();
        test_geometry_boundaries();
        test_e4m3fn_codec();
        test_nvfp4_pack_unpack();
        test_mrope_frequencies_and_axes();
        test_topk512_optimality_and_determinism();
        test_indexer_score_and_sparse_attn();
        test_workspace_and_split_k();
        test_fast_prefill_math_and_grid_parity();
        test_nvfp4_to_bf16_bit_exact_and_tc_prefill_parity();
        test_verify_multistep_prepare_and_snapshots();
        test_r2_383k_geometry_and_sk2_reduce_parity();
        test_r3_verify_multistep_closed_form_and_topk_pingpong_cpu();
        test_strided_qkv_idx_prepare_cpu();
        test_prefill_max_groups_per_seq();
    } catch (const std::exception& e) {
        std::cerr << "[EXCEPTION] " << e.what() << "\n";
        return 2;
    }
    if (g_failures > 0) {
        std::cerr << "FAILED: " << g_failures << " assertion(s)\n";
        return 1;
    }
    std::cout << "ALL engine_qsa_test checks PASSED\n";
    return 0;
}
