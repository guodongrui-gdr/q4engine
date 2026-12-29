// GPU overwrite-coherence and differential unit test for QSA prefill sparse attention.
// Reproduces page-0 in-place overwrite inside a CUDA Graph across 20 alternating patterns
// to catch any non-coherent constant-cache stale reads or non-determinism.
// Uses < 16 MiB VRAM so it runs safely alongside a live q4_serve process.

#include "engine/models/qwen4/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace q4::engine;

namespace {

int g_failures = 0;

void cuda_check(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        std::cerr << "[FAIL] CUDA error at line " << line << " (" << expr
                  << "): " << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }
}

#define CUDA_OK(expr) cuda_check((expr), #expr, __LINE__)

void expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

int bf16_ulp_diff(uint16_t a, uint16_t b) {
    const float fa = bf16_bits_to_f32(a);
    const float fb = bf16_bits_to_f32(b);
    if (fa == 0.0f && fb == 0.0f) return 0;
    auto to_ord = [](uint16_t h) -> int32_t {
        return (h & 0x8000u) ? (0x8000 - static_cast<int32_t>(h & 0x7FFFu))
                             : (0x8000 + static_cast<int32_t>(h));
    };
    return std::abs(to_ord(a) - to_ord(b));
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) CUDA_OK(cudaMalloc(&ptr, n * sizeof(T)));
    }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& h, cudaStream_t s = nullptr) {
        if (count > 0) {
            CUDA_OK(cudaMemcpyAsync(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice, s));
        }
    }
    std::vector<T> download(cudaStream_t s = nullptr) const {
        std::vector<T> h(count);
        if (count > 0) {
            CUDA_OK(cudaMemcpyAsync(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, s));
            CUDA_OK(cudaStreamSynchronize(s));
        }
        return h;
    }
};

void check_bf16_match(const std::vector<uint16_t>& got,
                      const std::vector<uint16_t>& ref,
                      const std::string& tag,
                      int max_allowed_ulp,
                      float max_allowed_abs) {
    expect(got.size() == ref.size(), tag + ": size mismatch");
    int max_ulp = 0;
    int mismatch_cnt = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != ref[i]) {
            const int u = bf16_ulp_diff(got[i], ref[i]);
            const float d = std::fabs(bf16_bits_to_f32(got[i]) - bf16_bits_to_f32(ref[i]));
            max_ulp = std::max(max_ulp, u);
            max_abs = std::max(max_abs, d);
            if (u > max_allowed_ulp && d > max_allowed_abs) {
                if (mismatch_cnt < 5) {
                    std::cerr << "  [" << tag << "] idx=" << i
                              << " got=" << bf16_bits_to_f32(got[i]) << " (0x" << std::hex << got[i]
                              << ") ref=" << bf16_bits_to_f32(ref[i]) << " (0x" << ref[i]
                              << std::dec << ") ulp=" << u << " abs=" << d << "\n";
                }
                ++mismatch_cnt;
            }
        }
    }
    expect(mismatch_cnt == 0,
           tag + ": " + std::to_string(mismatch_cnt) + " elements exceeded tol (max_ulp=" +
               std::to_string(max_ulp) + ", max_abs=" + std::to_string(max_abs) + ")");
}

void test_qsa_prefill_overwrite_coherence_graph(cudaStream_t stream) {
    constexpr int kNumPages = 1;
    constexpr int kMaxPages = 1;
    const int max_pos = 128;

    DevBuf<uint16_t> d_rope(static_cast<size_t>(max_pos) * kQsaRopeDim);
    qsa_build_rope_table(d_rope.ptr, max_pos, stream);
    CUDA_OK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> h_zero_256(kQsaHeadDim, 0);
    std::vector<uint16_t> h_zero_128(kQsaIndexDim, 0);
    DevBuf<uint16_t> d_qn(kQsaHeadDim), d_kn(kQsaHeadDim), d_iqn(kQsaIndexDim), d_ikn(kQsaIndexDim);
    d_qn.upload(h_zero_256, stream);
    d_kn.upload(h_zero_256, stream);
    d_iqn.upload(h_zero_128, stream);
    d_ikn.upload(h_zero_128, stream);

    DevBuf<uint8_t> d_main_kv(static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes);
    DevBuf<uint8_t> d_idx_kv(static_cast<size_t>(kNumPages) * kQsaIndexKvPageBytes);
    DevBuf<uint16_t> d_raw_tail(kQsaCompressRatio * kQsaIndexDim);

    for (int M : {4, 32}) {
        std::mt19937 rng(1000 + M);
        std::normal_distribution<float> dist(0.0f, 0.8f);
        auto make_pattern = [&](float shift) {
            std::vector<uint16_t> qkv(static_cast<size_t>(M) * kQsaQkvWidth);
            std::vector<uint16_t> idx(static_cast<size_t>(M) * kQsaIndexQkvWidth);
            for (auto& v : qkv) v = f32_to_bf16_bits(dist(rng) + shift);
            for (auto& v : idx) v = f32_to_bf16_bits(dist(rng) * 0.5f);
            return std::make_pair(std::move(qkv), std::move(idx));
        };
        const auto [qkv_a, idx_a] = make_pattern(+1.5f);
        const auto [qkv_b, idx_b] = make_pattern(-1.5f);

        std::vector<int64_t> h_pos64(M);
        std::vector<int32_t> h_pos32(M), h_seq(M, 0), h_vis(M);
        for (int t = 0; t < M; ++t) {
            h_pos64[t] = t;
            h_pos32[t] = t;
            h_vis[t] = (t + 1) / kQsaCompressRatio;
        }
        const std::vector<int32_t> h_cu = {0, M};
        const std::vector<int32_t> h_sl = {M};
        const std::vector<int32_t> h_bt = {0};

        DevBuf<uint16_t> d_qkv(static_cast<size_t>(M) * kQsaQkvWidth);
        DevBuf<uint16_t> d_idx(static_cast<size_t>(M) * kQsaIndexQkvWidth);
        DevBuf<int64_t> d_pos64(M);
        DevBuf<int32_t> d_pos32(M), d_seq(M), d_vis(M), d_cu(2), d_sl(1), d_bt(1);
        DevBuf<uint16_t> d_q(static_cast<size_t>(M) * kQsaOProjWidth);
        DevBuf<uint16_t> d_gate(static_cast<size_t>(M) * kQsaOProjWidth);
        DevBuf<uint8_t> d_iq(static_cast<size_t>(M) * kQsaIndexHeads * kQsaIndexDim);
        DevBuf<float> d_logits(static_cast<size_t>(M) * kQsaTopKBlocks);
        DevBuf<int32_t> d_sel(static_cast<size_t>(M) * kQsaTopKBlocks);
        DevBuf<uint16_t> d_out(static_cast<size_t>(M) * kQsaOProjWidth);

        d_pos64.upload(h_pos64, stream);
        d_pos32.upload(h_pos32, stream);
        d_seq.upload(h_seq, stream);
        d_vis.upload(h_vis, stream);
        d_cu.upload(h_cu, stream);
        d_sl.upload(h_sl, stream);
        d_bt.upload(h_bt, stream);

        QsaPrepareParams pp{};
        pp.qkv = d_qkv.ptr;
        pp.index_qk = d_idx.ptr;
        pp.positions = d_pos64.ptr;
        pp.seq_ids = d_seq.ptr;
        pp.cu_seqlens_q = d_cu.ptr;
        pp.seq_lens = d_sl.ptr;
        pp.block_table = d_bt.ptr;
        pp.rope_table = d_rope.ptr;
        pp.q_norm_w = d_qn.ptr;
        pp.k_norm_w = d_kn.ptr;
        pp.iq_norm_w = d_iqn.ptr;
        pp.ik_norm_w = d_ikn.ptr;
        pp.q_out = d_q.ptr;
        pp.gate_out = d_gate.ptr;
        pp.iq_out = d_iq.ptr;
        pp.main_kv_cache = d_main_kv.ptr;
        pp.index_k_cache = d_idx_kv.ptr;
        pp.raw_tail_k = d_raw_tail.ptr;
        pp.num_tokens = M;
        pp.num_seqs = 1;
        pp.num_pages = kNumPages;
        pp.max_pages = kMaxPages;
        pp.max_context = max_pos;
        pp.max_groups_per_seq = std::max(1, (M + 3) / 4);
        pp.eps = kQsaRmsEps;

        QsaIndexParams ip{};
        ip.iq = d_iq.ptr;
        ip.index_k_cache = d_idx_kv.ptr;
        ip.block_table = d_bt.ptr;
        ip.seq_ids = d_seq.ptr;
        ip.visible_blocks = d_vis.ptr;
        ip.logits_workspace = d_logits.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = M;
        ip.num_seqs = 1;
        ip.num_pages = kNumPages;
        ip.max_pages = kMaxPages;
        ip.max_visible_blocks = std::max(1, M / kQsaCompressRatio);
        ip.logits_stride = kQsaTopKBlocks;

        QsaAttnParams ap{};
        ap.q = d_q.ptr;
        ap.gate = d_gate.ptr;
        ap.main_kv_cache = d_main_kv.ptr;
        ap.selected_blocks = d_sel.ptr;
        ap.block_table = d_bt.ptr;
        ap.seq_ids = d_seq.ptr;
        ap.positions = d_pos32.ptr;
        ap.out = d_out.ptr;
        ap.num_queries = M;
        ap.num_seqs = 1;
        ap.num_pages = kNumPages;
        ap.max_pages = kMaxPages;
        ap.split_k = 1;
        ap.sm_scale = kQsaAttnScale;

        auto run_fresh = [&](const std::vector<uint16_t>& qkv, const std::vector<uint16_t>& idx) {
            CUDA_OK(cudaMemsetAsync(d_main_kv.ptr, 0, d_main_kv.count, stream));
            CUDA_OK(cudaMemsetAsync(d_idx_kv.ptr, 0, d_idx_kv.count, stream));
            CUDA_OK(cudaMemsetAsync(d_raw_tail.ptr, 0, d_raw_tail.count * sizeof(uint16_t), stream));
            d_qkv.upload(qkv, stream);
            d_idx.upload(idx, stream);
            qsa_prepare(pp, stream);
            qsa_topk512(ip, stream);
            qsa_sparse_attn_prefill(ap, stream);
            return d_out.download(stream);
        };
        const auto ref_a = run_fresh(qkv_a, idx_a);
        const auto ref_b = run_fresh(qkv_b, idx_b);
        expect(ref_a != ref_b, "qsa overwrite test M=" + std::to_string(M) + ": patterns must differ");

        // Cross-check last query of Pattern B against sparse_attn_cpu using device KV snapshot.
        {
            const auto kv_host = d_main_kv.download(stream);
            const auto q_host = d_q.download(stream);
            const auto g_host = d_gate.download(stream);
            const auto sel_host = d_sel.download(stream);
            const int q_last = M - 1;
            std::vector<float> qf(kQsaOProjWidth), gf(kQsaOProjWidth), of(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) {
                qf[i] = bf16_bits_to_f32(q_host[static_cast<size_t>(q_last) * kQsaOProjWidth + i]);
                gf[i] = bf16_bits_to_f32(g_host[static_cast<size_t>(q_last) * kQsaOProjWidth + i]);
            }
            sparse_attn_cpu(q_last, qf.data(), gf.data(), kv_host.data(), kNumPages,
                            h_bt.data(), kMaxPages,
                            sel_host.data() + static_cast<size_t>(q_last) * kQsaTopKBlocks,
                            of.data());
            std::vector<uint16_t> cpu_last(kQsaOProjWidth);
            std::vector<uint16_t> gpu_last(
                ref_b.begin() + static_cast<ptrdiff_t>(q_last) * kQsaOProjWidth, ref_b.end());
            for (int i = 0; i < kQsaOProjWidth; ++i) cpu_last[i] = f32_to_bf16_bits(of[i]);
            check_bf16_match(gpu_last, cpu_last,
                             "qsa_prefill vs cpu M=" + std::to_string(M), 2, 0.05f);
        }

        // Capture a single CUDA Graph that overwrites page 0 and immediately reads it back.
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_prepare(pp, stream);
        qsa_topk512(ip, stream);
        qsa_sparse_attn_prefill(ap, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int mismatches = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_qkv.upload(is_a ? qkv_a : qkv_b, stream);
            d_idx.upload(is_a ? idx_a : idx_b, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            const auto got = d_out.download(stream);
            const auto& expected = is_a ? ref_a : ref_b;
            if (got != expected) {
                ++mismatches;
                if (mismatches <= 2) {
                    std::cerr << "  [FAIL] qsa overwrite graph M=" << M
                              << " iter=" << iter << " pattern=" << (is_a ? "A" : "B")
                              << " differed from fresh baseline!\n";
                }
            }
        }
        expect(mismatches == 0,
               "qsa overwrite graph M=" + std::to_string(M) +
                   ": expected 0 mismatches across 20 alternating overwrites, got " +
                   std::to_string(mismatches));

        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_prefill_overwrite_coherence_graph (M=" << M
                  << ", 20x alternating page-0 overwrites)\n";
    }
}

void test_qsa_prefill_nvfp4_subnormal_and_indexer_parity(cudaStream_t stream) {
    // 1. Exhaustive edge-code test for fast BF16x2 bias-shift NVFP4 dequant in qsa_sparse_attn_prefill:
    //    All 16 E2M1 nibbles (incl. +-0.0, +-0.5 subnormal) across subnormal/normal/negative E4M3FN scales.
    constexpr int kNumPages = 1;
    constexpr int kMaxPages = 1;
    constexpr int kChosen = 4;  // 16 tokens = 1 full tile
    const std::vector<uint8_t> scale_bytes = {
        0x00, 0x80,  // +0.0, -0.0
        0x01, 0x03, 0x07,  // positive subnormals (2^-9 .. 7*2^-9)
        0x81, 0x87,        // negative subnormals
        0x08, 0x38, 0x40,  // 2^-6, 1.0, 2.0
        0xB8, 0x7E, 0xFE,  // -1.0, +448.0, -448.0
    };

    DevBuf<uint8_t> d_kv(kQsaMainKvPageBytes);
    DevBuf<uint16_t> d_q(kQsaOProjWidth), d_g(kQsaOProjWidth), d_o(kQsaOProjWidth);
    DevBuf<int32_t> d_sel(kQsaTopKBlocks), d_bt(1), d_seq(1), d_pos(1);

    std::vector<int32_t> h_bt = {0}, h_seq = {0}, h_pos = {kChosen * kQsaCompressRatio - 1};
    std::vector<int32_t> h_sel(kQsaTopKBlocks, -1);
    for (int b = 0; b < kChosen; ++b) h_sel[b] = b;
    d_bt.upload(h_bt, stream);
    d_seq.upload(h_seq, stream);
    d_pos.upload(h_pos, stream);
    d_sel.upload(h_sel, stream);

    // Non-trivial Q and gate=0 (sigmoid=0.5) so every dimension contributes visibly.
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<uint16_t> h_q(kQsaOProjWidth), h_g(kQsaOProjWidth, 0);
    std::vector<float> qf(kQsaOProjWidth), gf(kQsaOProjWidth, 0.0f);
    for (int i = 0; i < kQsaOProjWidth; ++i) {
        qf[i] = bf16_round_f32(dist(rng));
        h_q[i] = f32_to_bf16_bits(qf[i]);
    }
    d_q.upload(h_q, stream);
    d_g.upload(h_g, stream);

    std::vector<uint8_t> h_kv(kQsaMainKvPageBytes, 0);
    for (int t = 0; t < kChosen * kQsaCompressRatio; ++t) {
        for (int kvh = 0; kvh < kQsaNumKVHeads; ++kvh) {
            uint8_t* entry = h_kv.data() +
                static_cast<size_t>(t) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                static_cast<size_t>(kvh) * kQsaNvfp4EntryBytes;
            for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                const uint8_t sf = scale_bytes[(t * 5 + g + kvh) % scale_bytes.size()];
                // Normalize huge scales down via scale selection? Keep exact scale bytes and check V only
                // by keeping K moderate (scale=1.0) so softmax weights stay well-conditioned across rows!
                entry[kQsaNvfp4DataBytes + g] = 0x38;  // K scale = 1.0
                entry[kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + g] = (sf == 0x7E || sf == 0xFE) ? 0x38 : sf;
                for (int b = 0; b < 8; ++b) {
                    const uint8_t n_lo = static_cast<uint8_t>((2 * b + g) & 0x0F);
                    const uint8_t n_hi = static_cast<uint8_t>((2 * b + g + 1) & 0x0F);
                    entry[g * 8 + b] = static_cast<uint8_t>(n_lo | (n_hi << 4));
                    entry[kQsaNvfp4HalfBytes + g * 8 + b] = static_cast<uint8_t>(n_lo | (n_hi << 4));
                }
            }
        }
    }
    // Specifically test subnormal E2M1 = 0x1 (0.5) & 0x9 (-0.5) with subnormal E4M3FN = 0x01 (2^-9) on row 0!
    // Put a uniform row with K=0, V=0.5*2^-9 (Wait: keep all 16 tokens with exact same V to avoid sum cancel!)
    d_kv.upload(h_kv, stream);

    QsaAttnParams ap{};
    ap.q = d_q.ptr; ap.gate = d_g.ptr; ap.main_kv_cache = d_kv.ptr;
    ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
    ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_o.ptr;
    ap.num_queries = 1; ap.num_seqs = 1; ap.num_pages = kNumPages;
    ap.max_pages = kMaxPages; ap.split_k = 1; ap.sm_scale = kQsaAttnScale;
    qsa_sparse_attn_prefill(ap, stream);
    const auto got = d_o.download(stream);

    std::vector<float> of(kQsaOProjWidth);
    sparse_attn_cpu(h_pos[0], qf.data(), gf.data(), h_kv.data(), kNumPages,
                    h_bt.data(), kMaxPages, h_sel.data(), of.data());
    std::vector<uint16_t> ref(kQsaOProjWidth);
    for (int i = 0; i < kQsaOProjWidth; ++i) ref[i] = f32_to_bf16_bits(of[i]);
    check_bf16_match(got, ref, "qsa_prefill nvfp4 subnormal/sign/edge codes", 2, 0.02f);

    // 2. Specifically isolate subnormal E2M1 (0.5) * smallest subnormal E4M3FN (2^-9 = 0x01) = 2^-10.
    //    If BF16 subnormal multiply were flushed to zero, ALL outputs would be 0.0 instead of 2^-11 (with gate=0).
    std::fill(h_kv.begin(), h_kv.end(), 0);
    for (int t = 0; t < kChosen * kQsaCompressRatio; ++t) {
        for (int kvh = 0; kvh < kQsaNumKVHeads; ++kvh) {
            uint8_t* entry = h_kv.data() +
                static_cast<size_t>(t) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                static_cast<size_t>(kvh) * kQsaNvfp4EntryBytes;
            for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                entry[kQsaNvfp4DataBytes + g] = 0x00;  // K = 0
                entry[kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + g] = 0x01;  // V scale = 2^-9
                for (int b = 0; b < 8; ++b) {
                    entry[kQsaNvfp4HalfBytes + g * 8 + b] = 0x11;  // both nibbles = +0.5 (subnormal in shift!)
                }
            }
        }
    }
    d_kv.upload(h_kv, stream);
    qsa_sparse_attn_prefill(ap, stream);
    const auto got_sub = d_o.download(stream);
    const float expected_sub = bf16_round_f32(0.5f * std::ldexp(1.0f, -9) * 0.5f);  // 2^-11
    const uint16_t expected_bits = f32_to_bf16_bits(expected_sub);
    int sub_bad = 0;
    for (uint16_t v : got_sub) {
        if (v != expected_bits) ++sub_bad;
    }
    expect(sub_bad == 0,
           "qsa_prefill subnormal E2M1(0.5)*E4M3FN(2^-9) exact match (bad=" +
               std::to_string(sub_bad) + ", expected=" + std::to_string(expected_sub) + ")");
    // Also verify decode_kernel non-FTZ E2M1(0.5)*E4M3FN(2^-9) exactness.
    ap.split_k = 1;
    qsa_sparse_attn_decode(ap, stream);
    const auto got_dec_sub = d_o.download(stream);
    int dec_sub_bad = 0;
    for (uint16_t v : got_dec_sub) {
        if (v != expected_bits) ++dec_sub_bad;
    }
    expect(dec_sub_bad == 0,
           "qsa_decode subnormal E2M1(0.5)*E4M3FN(2^-9) exact match (bad=" +
               std::to_string(dec_sub_bad) + ", expected=" + std::to_string(expected_sub) + ")");
    std::cout << "[PASS] gpu_qsa_prefill_and_decode_nvfp4_subnormal_and_edge_codes\n";

    // 3. Indexer scoring check across 2 pages (reversed block table [1, 0]) crossing boundary 528.
    constexpr int kIdxPages = 2;
    constexpr int kVis = kQsaBlocksPerPage + 19;  // 547 (34 full warp tiles + 1 partial tile across page 0->1)
    DevBuf<uint8_t> d_ik(static_cast<size_t>(kIdxPages) * kQsaIndexKvPageBytes);
    DevBuf<uint8_t> d_iq(kQsaIndexHeads * kQsaIndexDim);
    DevBuf<float> d_lg(kVis);
    DevBuf<int32_t> d_bt2(2), d_vis2(1);
    const std::vector<int32_t> h_bt2 = {1, 0}, h_vis2 = {kVis};
    d_bt2.upload(h_bt2, stream);
    d_vis2.upload(h_vis2, stream);

    std::vector<uint8_t> h_iq(kQsaIndexHeads * kQsaIndexDim);
    std::vector<uint8_t> h_ik(static_cast<size_t>(kIdxPages) * kQsaIndexKvPageBytes, 0);
    std::vector<uint8_t> h_ik_logical(static_cast<size_t>(kVis) * kQsaIndexDim);
    std::uniform_real_distribution<float> idist(-2.0f, 2.0f);
    for (auto& x : h_iq) x = f32_to_e4m3fn(idist(rng));
    for (int b = 0; b < kVis; ++b) {
        const int pp = h_bt2[b / kQsaBlocksPerPage];
        const int po = b % kQsaBlocksPerPage;
        uint8_t* dst = h_ik.data() +
            (static_cast<size_t>(pp) * kQsaBlocksPerPage + po) * kQsaIndexDim;
        for (int d = 0; d < kQsaIndexDim; ++d) {
            const uint8_t code = f32_to_e4m3fn(idist(rng));
            dst[d] = code;
            h_ik_logical[static_cast<size_t>(b) * kQsaIndexDim + d] = code;
        }
    }
    d_iq.upload(h_iq, stream);
    d_ik.upload(h_ik, stream);

    QsaIndexParams ip{};
    ip.iq = d_iq.ptr; ip.index_k_cache = d_ik.ptr; ip.block_table = d_bt2.ptr;
    ip.seq_ids = d_seq.ptr; ip.visible_blocks = d_vis2.ptr;
    ip.logits_workspace = d_lg.ptr; ip.selected_blocks = d_sel.ptr;
    ip.num_queries = 1; ip.num_seqs = 1; ip.num_pages = kIdxPages;
    ip.max_pages = kIdxPages; ip.max_visible_blocks = kVis; ip.logits_stride = kVis;
    qsa_index_score(ip, stream);
    const auto got_lg = d_lg.download(stream);

    std::vector<float> ref_lg(kVis);
    index_scores_cpu(kVis, h_iq.data(), h_ik_logical.data(), ref_lg.data());
    int idx_bad = 0;
    float max_idx_diff = 0.0f;
    for (int b = 0; b < kVis; ++b) {
        const float d = std::fabs(got_lg[b] - ref_lg[b]);
        max_idx_diff = std::max(max_idx_diff, d);
        if (d > 0.5f && d > 0.02f * std::fabs(ref_lg[b])) {
            if (idx_bad < 5) {
                std::cerr << "  [qsa_index_score] b=" << b << " got=" << got_lg[b]
                          << " ref=" << ref_lg[b] << " diff=" << d << "\n";
            }
            ++idx_bad;
        }
    }
    expect(idx_bad == 0,
           "qsa_index_score 2-page reversed BT parity (bad=" + std::to_string(idx_bad) +
               ", max_diff=" + std::to_string(max_idx_diff) + ")");
    std::cout << "[PASS] gpu_qsa_index_score_2page_parity (vis=" << kVis
              << ", max_diff=" << max_idx_diff << ")\n";
}

void test_qsa_prefill_multitile_and_coherence_graphs(cudaStream_t stream) {
    // 1. Multi-tile 2-page reversed block table test for 32-token (8-block) prefill kernel:
    //    Covers chosen={0, 1, 7, 8, 9, 17} x tail={0, 1, 2, 3} with sparse block indices
    //    crossing page boundary 528 (logical [0,1] -> physical [1,0]).
    constexpr int kNumPages = 2;
    constexpr int kMaxPages = 2;
    DevBuf<uint8_t> d_kv(static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes);
    DevBuf<uint16_t> d_q(kQsaOProjWidth), d_g(kQsaOProjWidth), d_o(kQsaOProjWidth);
    DevBuf<int32_t> d_sel(kQsaTopKBlocks), d_bt(kMaxPages), d_seq(1), d_pos(1);

    const std::vector<int32_t> h_bt = {1, 0};
    const std::vector<int32_t> h_seq = {0};
    d_bt.upload(h_bt, stream);
    d_seq.upload(h_seq, stream);

    std::mt19937 rng(9991);
    std::normal_distribution<float> dist(0.0f, 0.4f);
    std::vector<uint8_t> h_kv(static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes, 0);
    // Populate blocks 0..20 (page 0) and blocks 528..536 (page 1) with valid NVFP4 KV.
    auto fill_block = [&](int logical_blk) {
        const int pp = h_bt[logical_blk / kQsaBlocksPerPage];
        const int po = logical_blk % kQsaBlocksPerPage;
        for (int r = 0; r < kQsaCompressRatio; ++r) {
            for (int kvh = 0; kvh < kQsaNumKVHeads; ++kvh) {
                uint8_t* entry = h_kv.data() +
                    (static_cast<size_t>(pp) * kQsaPageSize + po * kQsaCompressRatio + r) *
                        kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                    static_cast<size_t>(kvh) * kQsaNvfp4EntryBytes;
                for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                    entry[kQsaNvfp4DataBytes + g] = f32_to_e4m3fn(0.25f + 0.125f * ((logical_blk + g) & 3));
                    entry[kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + g] =
                        f32_to_e4m3fn(0.25f + 0.125f * ((logical_blk + r + g) & 3));
                    for (int b = 0; b < 8; ++b) {
                        const uint8_t lo = static_cast<uint8_t>((logical_blk * 3 + r * 5 + g * 7 + b) & 0x0F);
                        const uint8_t hi = static_cast<uint8_t>((logical_blk * 5 + r * 3 + g * 11 + b) & 0x0F);
                        entry[g * 8 + b] = static_cast<uint8_t>(lo | (hi << 4));
                        entry[kQsaNvfp4HalfBytes + g * 8 + b] = static_cast<uint8_t>(hi | (lo << 4));
                    }
                }
            }
        }
    };
    for (int b = 0; b < 24; ++b) fill_block(b);
    for (int b = kQsaBlocksPerPage; b < kQsaBlocksPerPage + 12; ++b) fill_block(b);
    d_kv.upload(h_kv, stream);

    std::vector<uint16_t> h_q(kQsaOProjWidth), h_g(kQsaOProjWidth);
    std::vector<float> qf(kQsaOProjWidth), gf(kQsaOProjWidth);
    for (int i = 0; i < kQsaOProjWidth; ++i) {
        qf[i] = bf16_round_f32(dist(rng));
        gf[i] = bf16_round_f32(dist(rng) * 2.0f);
        h_q[i] = f32_to_bf16_bits(qf[i]);
        h_g[i] = f32_to_bf16_bits(gf[i]);
    }
    d_q.upload(h_q, stream);
    d_g.upload(h_g, stream);

    QsaAttnParams ap{};
    ap.q = d_q.ptr; ap.gate = d_g.ptr; ap.main_kv_cache = d_kv.ptr;
    ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
    ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_o.ptr;
    ap.num_queries = 1; ap.num_seqs = 1; ap.num_pages = kNumPages;
    ap.max_pages = kMaxPages; ap.split_k = 1; ap.sm_scale = kQsaAttnScale;

    for (int chosen : {0, 1, 7, 8, 9, 17}) {
        for (int tail : {0, 1, 2, 3}) {
            const int pos = chosen * kQsaCompressRatio + tail - 1;
            if (pos < 0) continue;
            std::vector<int32_t> h_sel(kQsaTopKBlocks, -1);
            for (int i = 0; i < chosen; ++i) {
                h_sel[i] = i;
            }
            const std::vector<int32_t> h_pos = {pos};
            d_sel.upload(h_sel, stream);
            d_pos.upload(h_pos, stream);
            qsa_sparse_attn_prefill(ap, stream);
            const auto got = d_o.download(stream);

            std::vector<float> of(kQsaOProjWidth);
            sparse_attn_cpu(pos, qf.data(), gf.data(), h_kv.data(), kNumPages,
                            h_bt.data(), kMaxPages, h_sel.data(), of.data());
            std::vector<uint16_t> ref(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) ref[i] = f32_to_bf16_bits(of[i]);
            check_bf16_match(got, ref,
                             "qsa_prefill multitile c=" + std::to_string(chosen) +
                                 " t=" + std::to_string(tail), 2, 0.05f);
        }
    }
    // Full 512-block (64 x 32-token tiles) 2-page reversed block-table check crossing block 528.
    {
        const int vis = kQsaBlocksPerPage + 8;  // 536 (tail = 3 -> pos = 2146)
        const int pos = vis * kQsaCompressRatio + 2;
        std::vector<int32_t> h_sel(kQsaTopKBlocks);
        for (int i = 0; i < kQsaTopKBlocks; ++i) {
            h_sel[i] = (i < 504) ? (i % 20) : (kQsaBlocksPerPage + (i - 504));
        }
        d_sel.upload(h_sel, stream);
        d_pos.upload({pos}, stream);
        qsa_sparse_attn_prefill(ap, stream);
        const auto got = d_o.download(stream);

        std::vector<float> of(kQsaOProjWidth);
        sparse_attn_cpu(pos, qf.data(), gf.data(), h_kv.data(), kNumPages,
                        h_bt.data(), kMaxPages, h_sel.data(), of.data());
        std::vector<uint16_t> ref(kQsaOProjWidth);
        for (int i = 0; i < kQsaOProjWidth; ++i) ref[i] = f32_to_bf16_bits(of[i]);
        check_bf16_match(got, ref, "qsa_prefill 512-block 2-page cross-528", 2, 0.05f);
    }
    std::cout << "[PASS] gpu_qsa_prefill_multitile_2page (chosen={0,1,7,8,9,17} x tail={0..3} + 512-block cross-528)\n";

    // 2. 20x alternating overwrite CUDA Graph check for qsa_topk512 (verifies 0 .CONSTANT on scores).
    {
        constexpr int kVis = 600;
        std::vector<float> scores_a(kVis), scores_b(kVis);
        for (int i = 0; i < kVis; ++i) {
            scores_a[i] = static_cast<float>(i);
            scores_b[i] = static_cast<float>(kVis - 1 - i);
        }
        DevBuf<float> d_lg(kVis);
        DevBuf<int32_t> d_vis(1), d_out_sel(kQsaTopKBlocks);
        d_vis.upload({kVis}, stream);

        QsaIndexParams ip{};
        ip.visible_blocks = d_vis.ptr;
        ip.logits_workspace = d_lg.ptr;
        ip.selected_blocks = d_out_sel.ptr;
        ip.num_queries = 1;
        ip.logits_stride = kVis;

        d_lg.upload(scores_a, stream);
        qsa_topk512(ip, stream);
        const auto ref_a = d_out_sel.download(stream);
        d_lg.upload(scores_b, stream);
        qsa_topk512(ip, stream);
        const auto ref_b = d_out_sel.download(stream);
        expect(ref_a != ref_b, "qsa_topk512 overwrite graph: patterns must differ");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_topk512(ip, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int bad = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_lg.upload(is_a ? scores_a : scores_b, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_out_sel.download(stream) != (is_a ? ref_a : ref_b)) ++bad;
        }
        expect(bad == 0, "qsa_topk512 overwrite graph: bad=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_topk512_overwrite_graph (vis=600, 20x alternating)\n";
    }

    // 3. 20x alternating overwrite CUDA Graph check for qsa_sparse_attn_decode (split_k=1 and 4).
    for (int split_k : {1, 4}) {
        std::vector<int32_t> h_sel(kQsaTopKBlocks, -1);
        for (int i = 0; i < 8; ++i) h_sel[i] = i;
        d_sel.upload(h_sel, stream);
        d_pos.upload({35}, stream);

        std::vector<uint16_t> qa(kQsaOProjWidth), qb(kQsaOProjWidth);
        std::vector<uint16_t> ga(kQsaOProjWidth), gb(kQsaOProjWidth);
        for (int i = 0; i < kQsaOProjWidth; ++i) {
            qa[i] = f32_to_bf16_bits(dist(rng) + 0.5f);
            qb[i] = f32_to_bf16_bits(dist(rng) - 0.5f);
            ga[i] = f32_to_bf16_bits(1.5f + dist(rng));
            gb[i] = f32_to_bf16_bits(-1.5f + dist(rng));
        }

        DevBuf<float> d_pacc(static_cast<size_t>(kQsaNumQHeads) * split_k * kQsaHeadDim);
        DevBuf<float> d_pm(static_cast<size_t>(kQsaNumQHeads) * split_k);
        DevBuf<float> d_pl(static_cast<size_t>(kQsaNumQHeads) * split_k);
        QsaAttnParams dp = ap;
        dp.split_k = split_k;
        dp.partial_acc = (split_k > 1) ? d_pacc.ptr : nullptr;
        dp.partial_m = (split_k > 1) ? d_pm.ptr : nullptr;
        dp.partial_l = (split_k > 1) ? d_pl.ptr : nullptr;

        d_q.upload(qa, stream); d_g.upload(ga, stream);
        qsa_sparse_attn_decode(dp, stream);
        const auto ref_a = d_o.download(stream);
        d_q.upload(qb, stream); d_g.upload(gb, stream);
        qsa_sparse_attn_decode(dp, stream);
        const auto ref_b = d_o.download(stream);
        expect(ref_a != ref_b, "qsa_decode overwrite graph: patterns must differ");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_sparse_attn_decode(dp, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int bad = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_q.upload(is_a ? qa : qb, stream);
            d_g.upload(is_a ? ga : gb, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_o.download(stream) != (is_a ? ref_a : ref_b)) ++bad;
        }
        expect(bad == 0,
               "qsa_decode overwrite graph split_k=" + std::to_string(split_k) +
                   ": bad=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_decode_overwrite_graph (split_k=" << split_k
                  << ", 20x alternating)\n";
    }
}

void test_qsa_paired_index_topk_and_reduce(cudaStream_t stream) {
    std::mt19937 rng(202613);
    std::uniform_real_distribution<float> idist(-2.0f, 2.0f);

    // 1. qsa_index_score: paired same-seq (different vis crossing 528), boundary (512 vs 513),
    //    ragged mismatched-seq (seq 0 BT=[1,0], seq 1 BT=[0,1]), and 20x overwrite CUDA Graph.
    {
        constexpr int kPages = 2;
        constexpr int kMaxVis = kQsaBlocksPerPage + 23;  // 551
        constexpr int kQ = 5;  // (0,1)=same-seq paired, (2,3)=diff-seq ragged, (4)=single tail
        const std::vector<int32_t> h_bt = {1, 0, 0, 1};
        const std::vector<int32_t> h_seq = {0, 0, 0, 1, 1};
        const std::vector<int32_t> h_vis = {513, kMaxVis, 530, 545, 529};

        DevBuf<uint8_t> d_ik(static_cast<size_t>(kPages) * kQsaIndexKvPageBytes);
        DevBuf<uint8_t> d_iq(static_cast<size_t>(kQ) * kQsaIndexHeads * kQsaIndexDim);
        DevBuf<float> d_lg(static_cast<size_t>(kQ) * kMaxVis);
        DevBuf<int32_t> d_bt(4), d_seq(kQ), d_vis(kQ), d_sel(static_cast<size_t>(kQ) * kQsaTopKBlocks);
        d_bt.upload(h_bt, stream);
        d_seq.upload(h_seq, stream);
        d_vis.upload(h_vis, stream);

        std::vector<uint8_t> h_ik_a(static_cast<size_t>(kPages) * kQsaIndexKvPageBytes);
        std::vector<uint8_t> h_ik_b(static_cast<size_t>(kPages) * kQsaIndexKvPageBytes);
        for (size_t i = 0; i < h_ik_a.size(); ++i) {
            h_ik_a[i] = f32_to_e4m3fn(idist(rng));
            h_ik_b[i] = f32_to_e4m3fn(idist(rng) + 0.5f);
        }
        std::vector<uint8_t> h_iq_a(static_cast<size_t>(kQ) * kQsaIndexHeads * kQsaIndexDim);
        std::vector<uint8_t> h_iq_b(static_cast<size_t>(kQ) * kQsaIndexHeads * kQsaIndexDim);
        for (size_t i = 0; i < h_iq_a.size(); ++i) {
            h_iq_a[i] = f32_to_e4m3fn(idist(rng));
            h_iq_b[i] = f32_to_e4m3fn(idist(rng) - 0.5f);
        }

        d_ik.upload(h_ik_a, stream);
        d_iq.upload(h_iq_a, stream);

        QsaIndexParams ip{};
        ip.iq = d_iq.ptr;
        ip.index_k_cache = d_ik.ptr;
        ip.block_table = d_bt.ptr;
        ip.seq_ids = d_seq.ptr;
        ip.visible_blocks = d_vis.ptr;
        ip.logits_workspace = d_lg.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = kQ;
        ip.num_seqs = 2;
        ip.num_pages = kPages;
        ip.max_pages = kPages;
        ip.max_visible_blocks = kMaxVis;
        ip.logits_stride = kMaxVis;

        qsa_index_score(ip, stream);
        const auto got_a = d_lg.download(stream);

        // Verify exact CPU match for all 5 queries (paired, ragged, unpaired tail).
        int bad = 0;
        float max_diff = 0.0f;
        std::vector<uint8_t> k_logical(static_cast<size_t>(kMaxVis) * kQsaIndexDim);
        for (int q = 0; q < kQ; ++q) {
            const int s = h_seq[q];
            const int vis = h_vis[q];
            for (int b = 0; b < vis; ++b) {
                const int pp = h_bt[s * kPages + b / kQsaBlocksPerPage];
                const int po = b % kQsaBlocksPerPage;
                const uint8_t* src = h_ik_a.data() +
                    (static_cast<size_t>(pp) * kQsaBlocksPerPage + po) * kQsaIndexDim;
                std::copy_n(src, kQsaIndexDim, k_logical.data() + static_cast<size_t>(b) * kQsaIndexDim);
            }
            std::vector<float> ref(vis);
            index_scores_cpu(vis,
                             h_iq_a.data() + static_cast<size_t>(q) * kQsaIndexHeads * kQsaIndexDim,
                             k_logical.data(),
                             ref.data());
            for (int b = 0; b < vis; ++b) {
                const float g = got_a[static_cast<size_t>(q) * kMaxVis + b];
                const float d = std::fabs(g - ref[b]);
                max_diff = std::max(max_diff, d);
                if (d > 0.5f && d > 0.02f * std::fabs(ref[b])) ++bad;
            }
        }
        expect(bad == 0,
               "qsa_index_score paired/ragged/tail parity (bad=" + std::to_string(bad) +
                   ", max_diff=" + std::to_string(max_diff) + ")");

        // Boundary transition test: vis0=512 (skipped), vis1=513 (scored).
        d_vis.upload({512, 513, 513, 512, 512}, stream);
        CUDA_OK(cudaMemsetAsync(d_lg.ptr, 0, d_lg.count * sizeof(float), stream));
        qsa_index_score(ip, stream);
        const auto got_edge = d_lg.download(stream);
        for (int q : {1, 2}) {
            const int s = h_seq[q];
            for (int b = 0; b < 513; ++b) {
                const int pp = h_bt[s * kPages + b / kQsaBlocksPerPage];
                const int po = b % kQsaBlocksPerPage;
                const uint8_t* src = h_ik_a.data() +
                    (static_cast<size_t>(pp) * kQsaBlocksPerPage + po) * kQsaIndexDim;
                std::copy_n(src, kQsaIndexDim, k_logical.data() + static_cast<size_t>(b) * kQsaIndexDim);
            }
            std::vector<float> ref(513);
            index_scores_cpu(513,
                             h_iq_a.data() + static_cast<size_t>(q) * kQsaIndexHeads * kQsaIndexDim,
                             k_logical.data(), ref.data());
            for (int b = 0; b < 513; ++b) {
                const float d = std::fabs(got_edge[static_cast<size_t>(q) * kMaxVis + b] - ref[b]);
                if (d > 0.5f && d > 0.02f * std::fabs(ref[b])) ++bad;
            }
        }
        expect(bad == 0, "qsa_index_score vis=512/513 boundary transition");

        // 20x alternating overwrite CUDA Graph check (verifies 0 .CONSTANT on iq & index_k_cache).
        d_vis.upload(h_vis, stream);
        d_ik.upload(h_ik_b, stream);
        d_iq.upload(h_iq_b, stream);
        qsa_index_score(ip, stream);
        const auto got_b = d_lg.download(stream);
        expect(got_a != got_b, "qsa_index_score overwrite graph: patterns must differ");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_index_score(ip, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int graph_bad = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_ik.upload(is_a ? h_ik_a : h_ik_b, stream);
            d_iq.upload(is_a ? h_iq_a : h_iq_b, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_lg.download(stream) != (is_a ? got_a : got_b)) ++graph_bad;
        }
        expect(graph_bad == 0, "qsa_index_score overwrite graph bad=" + std::to_string(graph_bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_index_score_paired_ragged_and_graph (max_diff="
                  << max_diff << ", 20x alternating)\n";
    }

    // 2. qsa_topk512: register-resident (<=4096) & streaming (>4096) paths, non-mult-of-4 tails,
    //    ReLU exact 0.0f ties, -0.0f, NaN, cutoff ties, and early-exit distinct scores.
    {
        constexpr int kMaxVis = 6003;
        DevBuf<float> d_lg(kMaxVis);
        DevBuf<int32_t> d_vis(1), d_sel(kQsaTopKBlocks);
        QsaIndexParams ip{};
        ip.visible_blocks = d_vis.ptr;
        ip.logits_workspace = d_lg.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = 1;
        ip.logits_stride = kMaxVis;

        for (int vis : {513, 2048, 2049, 4095, 4096, 4097, 6003}) {
            // Case A: heavy ReLU zeros + cutoff ties + NaN + -0.0f/+0.0f
            std::vector<float> scores(kMaxVis, 0.0f);
            std::uniform_real_distribution<float> sdist(0.0f, 100.0f);
            for (int i = 0; i < vis; ++i) {
                scores[i] = (i % 3 == 0) ? 0.0f : sdist(rng);
            }
            for (int i = 0; i < vis; i += 7) scores[i] = 55.5f;  // ties
            scores[std::min(10, vis - 1)] = -0.0f;
            scores[std::min(11, vis - 1)] = 0.0f;
            scores[std::min(12, vis - 1)] = std::numeric_limits<float>::quiet_NaN();

            d_lg.upload(scores, stream);
            d_vis.upload({vis}, stream);
            qsa_topk512(ip, stream);
            const auto got1 = d_sel.download(stream);
            qsa_topk512(ip, stream);
            const auto got2 = d_sel.download(stream);
            expect(got1 == got2, "qsa_topk512 determinism vis=" + std::to_string(vis));

            std::vector<int32_t> ref(kQsaTopKBlocks);
            topk512_select_cpu(vis, scores.data(), ref.data());
            auto sgot = got1, sref = ref;
            std::sort(sgot.begin(), sgot.end());
            std::sort(sref.begin(), sref.end());
            expect(sgot == sref, "qsa_topk512 exact set parity (ties+zero+NaN) vis=" + std::to_string(vis));

            // Case B: strictly distinct scores (triggers radix early-exit hit_cnt == new_rem)
            for (int i = 0; i < vis; ++i) scores[i] = static_cast<float>(vis - i);
            d_lg.upload(scores, stream);
            qsa_topk512(ip, stream);
            const auto got_ee = d_sel.download(stream);
            topk512_select_cpu(vis, scores.data(), ref.data());
            sgot = got_ee;
            sref = ref;
            std::sort(sgot.begin(), sgot.end());
            std::sort(sref.begin(), sref.end());
            expect(sgot == sref, "qsa_topk512 early-exit distinct parity vis=" + std::to_string(vis));
        }
        std::cout << "[PASS] gpu_qsa_topk512_reg_and_streaming_paths (vis={513..6003}, ties+ReLU0+NaN+early-exit)\n";
    }

    // 2b. 100x bit-exact determinism test for qsa_topk512 across vis={9,34,512,600,4096,8192,32768}
    //     with heavy ReLU 0.0f ties, cutoff ties, -0.0f/+0.0f, NaN, and 20x overwrite CUDA Graph at vis=8192.
    {
        constexpr int kMaxVis = 32768;
        DevBuf<float> d_lg(kMaxVis);
        DevBuf<int32_t> d_vis(1), d_sel(kQsaTopKBlocks);
        QsaIndexParams ip{};
        ip.visible_blocks = d_vis.ptr;
        ip.logits_workspace = d_lg.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = 1;
        ip.logits_stride = kMaxVis;

        std::uniform_real_distribution<float> sdist(0.0f, 100.0f);
        for (int vis : {9, 34, 512, 600, 4096, 8192, 32768}) {
            d_vis.upload({vis}, stream);
            for (int pat = 0; pat < 2; ++pat) {
                std::vector<float> scores(kMaxVis, 0.0f);
                if (pat == 1) {
                    // Heavy ReLU 0.0f ties + cutoff tie (42.0f) + random + -0.0f/+0.0f + NaN
                    for (int i = 0; i < vis; ++i) {
                        if ((i & 1) == 0) scores[i] = 0.0f;
                        else if ((i & 3) == 1) scores[i] = 42.0f;
                        else scores[i] = sdist(rng);
                    }
                    if (vis > 12) {
                        scores[5] = -0.0f;
                        scores[6] = 0.0f;
                        scores[7] = std::numeric_limits<float>::quiet_NaN();
                    }
                }
                d_lg.upload(scores, stream);

                std::vector<int32_t> ref(kQsaTopKBlocks);
                topk512_select_cpu(vis, scores.data(), ref.data());
                std::vector<int32_t> ref_sorted = ref;
                std::sort(ref_sorted.begin(), ref_sorted.end());

                qsa_topk512(ip, stream);
                const auto first = d_sel.download(stream);
                auto first_sorted = first;
                std::sort(first_sorted.begin(), first_sorted.end());
                expect(first_sorted == ref_sorted,
                       "qsa_topk512 100x det set parity vis=" + std::to_string(vis) +
                           " pat=" + std::to_string(pat));

                int det_bad = 0;
                for (int r = 1; r < 100; ++r) {
                    // Overwrite output with garbage pattern before each run so stale writes are caught.
                    CUDA_OK(cudaMemsetAsync(d_sel.ptr, 0x5A, kQsaTopKBlocks * sizeof(int32_t), stream));
                    qsa_topk512(ip, stream);
                    const auto cur = d_sel.download(stream);
                    if (cur != first) ++det_bad;
                }
                expect(det_bad == 0,
                       "qsa_topk512 100x bit-exact determinism vis=" + std::to_string(vis) +
                           " pat=" + std::to_string(pat) + " bad=" + std::to_string(det_bad));
            }
        }

        // 20x alternating overwrite CUDA Graph check on SMEM-compact path (vis=8192)
        // with tied 0.0f vs random/cutoff-tie scores.
        constexpr int kGVis = 8192;
        std::vector<float> ga(kMaxVis, 0.0f), gb(kMaxVis, 0.0f);
        for (int i = 0; i < kGVis; ++i) {
            gb[i] = (i % 5 == 0) ? 77.0f : ((i % 2 == 0) ? 0.0f : sdist(rng));
        }
        d_vis.upload({kGVis}, stream);
        d_lg.upload(ga, stream); qsa_topk512(ip, stream); const auto ra = d_sel.download(stream);
        d_lg.upload(gb, stream); qsa_topk512(ip, stream); const auto rb = d_sel.download(stream);
        expect(ra != rb, "qsa_topk512 vis=8192 graph patterns must differ");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_topk512(ip, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int gbad = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_lg.upload(is_a ? ga : gb, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_sel.download(stream) != (is_a ? ra : rb)) ++gbad;
        }
        expect(gbad == 0, "qsa_topk512 vis=8192 overwrite graph bad=" + std::to_string(gbad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_topk512_100x_bit_exact_determinism (vis={9,34,512,600,4096,8192,32768}, all_zero + ties + 20x graph)\n";
    }

    // 3. qsa_sparse_attn_decode_reduce_kernel at split_k=94 (B=1 SM120 default, 3 warp-32 iters)
    //    vs sparse_attn_cpu + 20x alternating overwrite CUDA Graph.
    {
        constexpr int kNumPages = 1;
        constexpr int kSplitK = 94;
        constexpr int kChosen = 128;
        const int pos = kChosen * kQsaCompressRatio + 2;  // tail = 3

        std::vector<uint8_t> h_kv(kQsaMainKvPageBytes, 0);
        std::normal_distribution<float> dist(0.0f, 0.35f);
        for (int t = 0; t <= pos; ++t) {
            for (int kvh = 0; kvh < kQsaNumKVHeads; ++kvh) {
                uint8_t* entry = h_kv.data() +
                    static_cast<size_t>(t) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                    static_cast<size_t>(kvh) * kQsaNvfp4EntryBytes;
                for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                    entry[kQsaNvfp4DataBytes + g] = f32_to_e4m3fn(0.25f + 0.125f * ((t + g) & 3));
                    entry[kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + g] = f32_to_e4m3fn(0.5f);
                    for (int b = 0; b < 8; ++b) {
                        entry[g * 8 + b] = static_cast<uint8_t>(((t * 3 + g + b) & 0x0F) | (((t + g * 2 + b) & 0x0F) << 4));
                        entry[kQsaNvfp4HalfBytes + g * 8 + b] = static_cast<uint8_t>(((t + g + b * 3) & 0x0F) | (((t * 5 + g + b) & 0x0F) << 4));
                    }
                }
            }
        }
        std::vector<int32_t> h_sel(kQsaTopKBlocks, -1);
        for (int i = 0; i < kChosen; ++i) h_sel[i] = i;

        std::vector<uint16_t> qa(kQsaOProjWidth), qb(kQsaOProjWidth), ga(kQsaOProjWidth), gb(kQsaOProjWidth);
        std::vector<float> qaf(kQsaOProjWidth), gaf(kQsaOProjWidth);
        for (int i = 0; i < kQsaOProjWidth; ++i) {
            qaf[i] = bf16_round_f32(dist(rng));
            gaf[i] = bf16_round_f32(dist(rng) * 2.0f);
            qa[i] = f32_to_bf16_bits(qaf[i]);
            ga[i] = f32_to_bf16_bits(gaf[i]);
            qb[i] = f32_to_bf16_bits(dist(rng) + 0.6f);
            gb[i] = f32_to_bf16_bits(dist(rng) - 0.8f);
        }

        DevBuf<uint8_t> d_kv(kQsaMainKvPageBytes);
        DevBuf<uint16_t> d_q(kQsaOProjWidth), d_g(kQsaOProjWidth), d_o(kQsaOProjWidth);
        DevBuf<int32_t> d_sel(kQsaTopKBlocks), d_bt(1), d_seq(1), d_pos(1);
        DevBuf<float> d_pacc(static_cast<size_t>(kQsaNumQHeads) * kSplitK * kQsaHeadDim);
        DevBuf<float> d_pm(static_cast<size_t>(kQsaNumQHeads) * kSplitK);
        DevBuf<float> d_pl(static_cast<size_t>(kQsaNumQHeads) * kSplitK);

        d_kv.upload(h_kv, stream);
        d_sel.upload(h_sel, stream);
        d_bt.upload({0}, stream);
        d_seq.upload({0}, stream);
        d_pos.upload({pos}, stream);

        QsaAttnParams dp{};
        dp.q = d_q.ptr; dp.gate = d_g.ptr; dp.main_kv_cache = d_kv.ptr;
        dp.selected_blocks = d_sel.ptr; dp.block_table = d_bt.ptr;
        dp.seq_ids = d_seq.ptr; dp.positions = d_pos.ptr; dp.out = d_o.ptr;
        dp.partial_acc = d_pacc.ptr; dp.partial_m = d_pm.ptr; dp.partial_l = d_pl.ptr;
        dp.num_queries = 1; dp.num_seqs = 1; dp.num_pages = kNumPages;
        dp.max_pages = 1; dp.split_k = kSplitK; dp.sm_scale = kQsaAttnScale;

        d_q.upload(qa, stream); d_g.upload(ga, stream);
        qsa_sparse_attn_decode(dp, stream);
        const auto ref_a = d_o.download(stream);

        std::vector<float> of(kQsaOProjWidth);
        sparse_attn_cpu(pos, qaf.data(), gaf.data(), h_kv.data(), kNumPages,
                        std::array<int32_t, 1>{0}.data(), 1, h_sel.data(), of.data());
        std::vector<uint16_t> cpu_ref(kQsaOProjWidth);
        for (int i = 0; i < kQsaOProjWidth; ++i) cpu_ref[i] = f32_to_bf16_bits(of[i]);
        check_bf16_match(ref_a, cpu_ref, "qsa_decode split_k=94 vs cpu", 2, 0.02f);

        d_q.upload(qb, stream); d_g.upload(gb, stream);
        qsa_sparse_attn_decode(dp, stream);
        const auto ref_b = d_o.download(stream);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_sparse_attn_decode(dp, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int bad = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_q.upload(is_a ? qa : qb, stream);
            d_g.upload(is_a ? ga : gb, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_o.download(stream) != (is_a ? ref_a : ref_b)) ++bad;
        }
        expect(bad == 0, "qsa_decode split_k=94 overwrite graph bad=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_decode_splitk94_parity_and_graph (20x alternating)\n";

        // Verify B=16, split_k=6 high-batch decode TC dispatch matches sparse_attn_cpu.
        constexpr int kB16 = 16;
        DevBuf<uint16_t> d_q16(static_cast<size_t>(kB16) * kQsaOProjWidth);
        DevBuf<uint16_t> d_g16(static_cast<size_t>(kB16) * kQsaOProjWidth);
        DevBuf<uint16_t> d_o16(static_cast<size_t>(kB16) * kQsaOProjWidth);
        DevBuf<int32_t> d_sel16(static_cast<size_t>(kB16) * kQsaTopKBlocks);
        DevBuf<int32_t> d_seq16(kB16), d_pos16(kB16);
        std::vector<uint16_t> hq16(static_cast<size_t>(kB16) * kQsaOProjWidth);
        std::vector<uint16_t> hg16(static_cast<size_t>(kB16) * kQsaOProjWidth);
        std::vector<int32_t> hs16(static_cast<size_t>(kB16) * kQsaTopKBlocks, -1);
        for (int b = 0; b < kB16; ++b) {
            std::copy_n(qa.data(), kQsaOProjWidth, hq16.data() + static_cast<size_t>(b) * kQsaOProjWidth);
            std::copy_n(ga.data(), kQsaOProjWidth, hg16.data() + static_cast<size_t>(b) * kQsaOProjWidth);
            std::copy_n(h_sel.data(), kQsaTopKBlocks, hs16.data() + static_cast<size_t>(b) * kQsaTopKBlocks);
        }
        d_q16.upload(hq16, stream);
        d_g16.upload(hg16, stream);
        d_sel16.upload(hs16, stream);
        d_seq16.upload(std::vector<int32_t>(kB16, 0), stream);
        d_pos16.upload(std::vector<int32_t>(kB16, pos), stream);
        DevBuf<float> d_pacc16(static_cast<size_t>(kB16) * kQsaNumQHeads * 6 * kQsaHeadDim);
        DevBuf<float> d_pm16(static_cast<size_t>(kB16) * kQsaNumQHeads * 6);
        DevBuf<float> d_pl16(static_cast<size_t>(kB16) * kQsaNumQHeads * 6);
        QsaAttnParams dp16{};
        dp16.q = d_q16.ptr; dp16.gate = d_g16.ptr; dp16.main_kv_cache = d_kv.ptr;
        dp16.selected_blocks = d_sel16.ptr; dp16.block_table = d_bt.ptr;
        dp16.seq_ids = d_seq16.ptr; dp16.positions = d_pos16.ptr; dp16.out = d_o16.ptr;
        dp16.partial_acc = d_pacc16.ptr; dp16.partial_m = d_pm16.ptr; dp16.partial_l = d_pl16.ptr;
        dp16.num_queries = kB16; dp16.num_seqs = 1; dp16.num_pages = kNumPages;
        dp16.max_pages = 1; dp16.split_k = 6; dp16.sm_scale = kQsaAttnScale;
        qsa_sparse_attn_decode(dp16, stream);
        const auto got16 = d_o16.download(stream);
        std::vector<uint16_t> first16(got16.begin(), got16.begin() + kQsaOProjWidth);
        std::vector<uint16_t> last16(got16.end() - kQsaOProjWidth, got16.end());
        check_bf16_match(first16, cpu_ref, "qsa_decode B=16 split_k=6 q0 vs cpu", 2, 0.05f);
        check_bf16_match(last16, cpu_ref, "qsa_decode B=16 split_k=6 q15 vs cpu", 2, 0.05f);
        std::cout << "[PASS] gpu_qsa_decode_b16_splitk6_tc_parity\n";
    }
}

void test_qsa_2q_4q_prefill_and_decode_parity(cudaStream_t stream) {
    std::mt19937 rng(202619);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    // Populate 2 physical pages of NVFP4 KV cache (< 2.5 MiB) with distinct per-block data.
    constexpr int kNumPages = 2;
    constexpr int kMaxPages = 2;
    std::vector<uint8_t> h_kv(static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes, 0);
    for (int pp = 0; pp < kNumPages; ++pp) {
        for (int blk = 0; blk < kQsaBlocksPerPage; ++blk) {
            // Populate low [0..47], mid [256..319], and high [512..527] blocks so both halves
            // of 512-block sorted unions have distinct non-zero KV data.
            const bool keep = (blk < 48) || (blk >= 256 && blk < 320) || (blk >= kQsaBlocksPerPage - 16);
            if (!keep) continue;
            for (int r = 0; r < kQsaCompressRatio; ++r) {
                for (int kvh = 0; kvh < kQsaNumKVHeads; ++kvh) {
                    uint8_t* entry = h_kv.data() +
                        (static_cast<size_t>(pp) * kQsaPageSize + blk * kQsaCompressRatio + r) *
                            kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                        static_cast<size_t>(kvh) * kQsaNvfp4EntryBytes;
                    for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                        entry[kQsaNvfp4DataBytes + g] =
                            f32_to_e4m3fn(0.25f + 0.125f * ((pp * 7 + blk + g) & 3));
                        entry[kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + g] =
                            f32_to_e4m3fn(0.25f + 0.125f * ((pp * 5 + blk + r + g) & 3));
                        for (int b = 0; b < 8; ++b) {
                            const uint8_t lo = static_cast<uint8_t>((pp * 7 + blk * 3 + r * 5 + g + b) & 0x0F);
                            const uint8_t hi = static_cast<uint8_t>((pp * 3 + blk * 5 + r * 3 + g * 3 + b) & 0x0F);
                            entry[g * 8 + b] = static_cast<uint8_t>(lo | (hi << 4));
                            entry[kQsaNvfp4HalfBytes + g * 8 + b] = static_cast<uint8_t>(hi | (lo << 4));
                        }
                    }
                }
            }
        }
    }
    // Also populate blocks 512..527 on physical page 0 & 1 (already covered by blk >= kQsaBlocksPerPage-16).
    DevBuf<uint8_t> d_kv(h_kv.size());
    d_kv.upload(h_kv, stream);

    // 2 sequences with opposite block tables: seq 0 -> [1, 0], seq 1 -> [0, 1].
    const std::vector<int32_t> h_bt = {1, 0, 0, 1};
    DevBuf<int32_t> d_bt(h_bt.size());
    d_bt.upload(h_bt, stream);

    // 1. 2Q Prefill correctness + determinism + 20x overwrite CUDA Graph (M = 9):
    //    (0,1)=identical sorted + tails(1,2), (2,3)=75% overlap sorted cross-528,
    //    (4,5)=ragged diff seqs (0 vs 1), (6,7)=unsorted differing blocks, (8)=odd unpaired tail.
    {
        constexpr int kM = 9;
        std::vector<uint16_t> h_qa(static_cast<size_t>(kM) * kQsaOProjWidth);
        std::vector<uint16_t> h_qb(static_cast<size_t>(kM) * kQsaOProjWidth);
        std::vector<uint16_t> h_g(static_cast<size_t>(kM) * kQsaOProjWidth);
        for (size_t i = 0; i < h_qa.size(); ++i) {
            h_qa[i] = f32_to_bf16_bits(dist(rng));
            h_qb[i] = f32_to_bf16_bits(dist(rng) + 0.4f);
            h_g[i] = f32_to_bf16_bits(dist(rng) * 1.5f);
        }
        const std::vector<int32_t> h_seq = {0, 0, 0, 0, 0, 1, 0, 0, 1};
        const std::vector<int32_t> h_pos = {
            16 * 4 + 0,                 // q0: vis=16, tail=1
            16 * 4 + 1,                 // q1: vis=16, tail=2
            (kQsaBlocksPerPage + 12) * 4 + 2,  // q2: vis=540, tail=3 (cross-528)
            (kQsaBlocksPerPage + 12) * 4 + 3,  // q3: vis=541, tail=0 (cross-528)
            20 * 4 + 2,                 // q4: seq 0, vis=20, tail=3
            24 * 4 + 1,                 // q5: seq 1, vis=24, tail=2
            28 * 4 + 0,                 // q6: unsorted
            28 * 4 + 2,                 // q7: unsorted
            (kQsaBlocksPerPage + 10) * 4 + 1,  // q8: unpaired odd tail, seq 1
        };
        std::vector<int32_t> h_sel(static_cast<size_t>(kM) * kQsaTopKBlocks, -1);
        auto set_sel = [&](int q, const std::vector<int32_t>& blks) {
            for (size_t i = 0; i < blks.size(); ++i)
                h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = blks[i];
        };
        std::vector<int32_t> b01(16);
        std::iota(b01.begin(), b01.end(), 0);
        set_sel(0, b01);
        set_sel(1, b01);
        std::vector<int32_t> b2(kQsaTopKBlocks), b3(kQsaTopKBlocks);
        for (int i = 0; i < 400; ++i) { b2[i] = i; b3[i] = i; }
        for (int i = 400; i < 512; ++i) {
            b2[i] = (i < 500) ? (400 + (i - 400)) : (kQsaBlocksPerPage + (i - 500));
            b3[i] = (i < 500) ? (412 + (i - 400)) : (kQsaBlocksPerPage + (i - 500));
        }
        set_sel(2, b2);
        set_sel(3, b3);
        std::vector<int32_t> b4(20), b5(24);
        std::iota(b4.begin(), b4.end(), 0);
        std::iota(b5.begin(), b5.end(), 0);
        set_sel(4, b4);
        set_sel(5, b5);
        std::vector<int32_t> b6(28), b7(28);
        for (int i = 0; i < 28; ++i) { b6[i] = 27 - i; b7[i] = (i * 5) % 28; }
        set_sel(6, b6);
        set_sel(7, b7);
        std::vector<int32_t> b8(kQsaTopKBlocks);
        for (int i = 0; i < 504; ++i) b8[i] = i;
        for (int i = 504; i < 512; ++i) b8[i] = kQsaBlocksPerPage + (i - 504);
        set_sel(8, b8);

        DevBuf<uint16_t> d_q(h_qa.size()), d_g(h_g.size()), d_o(h_qa.size());
        DevBuf<int32_t> d_sel(h_sel.size()), d_seq(kM), d_pos(kM);
        d_q.upload(h_qa, stream);
        d_g.upload(h_g, stream);
        d_sel.upload(h_sel, stream);
        d_seq.upload(h_seq, stream);
        d_pos.upload(h_pos, stream);

        QsaAttnParams ap{};
        ap.q = d_q.ptr; ap.gate = d_g.ptr; ap.main_kv_cache = d_kv.ptr;
        ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
        ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_o.ptr;
        ap.num_queries = kM; ap.num_seqs = 2; ap.num_pages = kNumPages;
        ap.max_pages = kMaxPages; ap.split_k = 1; ap.sm_scale = kQsaAttnScale;

        qsa_sparse_attn_prefill(ap, stream);
        const auto got_a = d_o.download(stream);

        // Determinism check (5 repeats).
        for (int r = 0; r < 5; ++r) {
            CUDA_OK(cudaMemsetAsync(d_o.ptr, 0x5A, d_o.count * sizeof(uint16_t), stream));
            qsa_sparse_attn_prefill(ap, stream);
            expect(d_o.download(stream) == got_a, "2Q prefill determinism rep=" + std::to_string(r));
        }

        // Exact CPU match for all 9 queries.
        for (int q = 0; q < kM; ++q) {
            std::vector<float> qf(kQsaOProjWidth), gf(kQsaOProjWidth), of(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) {
                qf[i] = bf16_bits_to_f32(h_qa[static_cast<size_t>(q) * kQsaOProjWidth + i]);
                gf[i] = bf16_bits_to_f32(h_g[static_cast<size_t>(q) * kQsaOProjWidth + i]);
            }
            sparse_attn_cpu(h_pos[q], qf.data(), gf.data(), h_kv.data(), kNumPages,
                            h_bt.data() + static_cast<size_t>(h_seq[q]) * kMaxPages, kMaxPages,
                            h_sel.data() + static_cast<size_t>(q) * kQsaTopKBlocks, of.data());
            std::vector<uint16_t> ref(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) ref[i] = f32_to_bf16_bits(of[i]);
            std::vector<uint16_t> got_q(
                got_a.begin() + static_cast<ptrdiff_t>(q) * kQsaOProjWidth,
                got_a.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaOProjWidth);
            check_bf16_match(got_q, ref, "qsa_prefill_2q q=" + std::to_string(q) + " vs cpu", 2, 0.05f);
        }

        // 20x alternating overwrite CUDA Graph check.
        d_q.upload(h_qb, stream);
        qsa_sparse_attn_prefill(ap, stream);
        const auto got_b = d_o.download(stream);
        expect(got_a != got_b, "2Q prefill graph patterns must differ");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_sparse_attn_prefill(ap, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        int bad = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_q.upload(is_a ? h_qa : h_qb, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_o.download(stream) != (is_a ? got_a : got_b)) ++bad;
        }
        expect(bad == 0, "2Q prefill overwrite graph bad=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_prefill_2q_all_paths_parity_det_and_graph (M=9, 20x alternating)\n";
    }

    // 2. 4Q Prefill correctness + determinism + 10x overwrite CUDA Graph (M = 605 >= 600, VRAM ~13.0 MiB < 16 MiB):
    //    CTA 0 (q=0..3): identical sorted + tails(0,1,2,3)
    //    CTA 1 (q=4..7): 4-way partial-overlap sorted merge cross-528 (union_len ~ 560 <= 1024)
    //    CTA 2 (q=8..11): ragged multi-seq [0, 0, 1, 1] fallback
    //    CTA 3 (q=12..15): unsorted/disjoint fallback
    //    CTA 4 (q=16..19): 4-way sorted merge with shared new blocks in BOTH [0..255] and [256..511]
    //    CTA 5 (q=20..23): 4-way sorted union overflow (u_len=1056 > 1024 -> fits=false fallback)
    //    CTA 151 (q=604): non-multiple-of-4 tail (605 % 4 = 1)
    {
        constexpr int kM = 605;
        std::vector<uint16_t> h_qa(static_cast<size_t>(kM) * kQsaOProjWidth);
        std::vector<uint16_t> h_qb(static_cast<size_t>(kM) * kQsaOProjWidth);
        for (size_t i = 0; i < h_qa.size(); ++i) {
            const float v = dist(rng);
            h_qa[i] = f32_to_bf16_bits(v);
            h_qb[i] = f32_to_bf16_bits(-v + 0.3f);
        }
        std::vector<int32_t> h_seq(kM, 0), h_pos(kM, 16 * 4 + 1);
        std::vector<int32_t> h_sel(static_cast<size_t>(kM) * kQsaTopKBlocks, -1);
        for (int q = 0; q < kM; ++q) {
            for (int i = 0; i < 16; ++i) h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = i;
        }
        // CTA 0: identical sorted with tails 0, 1, 2, 3
        h_pos[0] = 16 * 4 - 1; h_pos[1] = 16 * 4 + 0; h_pos[2] = 16 * 4 + 1; h_pos[3] = 16 * 4 + 2;
        // CTA 1: 4-way partial overlap sorted merge crossing block 528 (union <= 1024)
        for (int k = 0; k < 4; ++k) {
            const int q = 4 + k;
            h_pos[q] = (kQsaBlocksPerPage + 12) * 4 - 1 + k;  // vis=540, tails={0,1,2,3}
            for (int i = 0; i < 480; ++i) h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = i;
            for (int i = 480; i < 504; ++i)
                h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = 480 + (i - 480) + k * 6;
            for (int i = 504; i < 512; ++i)
                h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = kQsaBlocksPerPage + (i - 504) + k;
        }
        // CTA 2: ragged multi-seq [0, 0, 1, 1]
        h_seq[8] = 0; h_seq[9] = 0; h_seq[10] = 1; h_seq[11] = 1;
        h_pos[8] = 20 * 4 + 2; h_pos[9] = 20 * 4 - 1; h_pos[10] = 24 * 4 + 0; h_pos[11] = 24 * 4 + 1;
        for (int q : {8, 9}) for (int i = 0; i < 20; ++i) h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = i;
        for (int q : {10, 11}) for (int i = 0; i < 24; ++i) h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = i;
        // CTA 3: unsorted fallback
        for (int k = 0; k < 4; ++k) {
            const int q = 12 + k;
            h_pos[q] = 24 * 4 - 1 + k;  // vis=24, tails={0,1,2,3}
            for (int i = 0; i < 24; ++i)
                h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = (23 - i + k * 3) % 24;
        }
        // CTA 4 (q=16..19): 4-way sorted merge where q1/q2/q3 introduce & share new blocks in BOTH
        // [0..255] and [256..511] (vis=552, chosen=512, union_len=552 <= 1024).
        {
            auto fill_excluding = [&](int q, auto skip_fn) {
                int out = 0;
                for (int b = 0; b < 552; ++b) {
                    if (!skip_fn(b)) h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + (out++)] = b;
                }
                expect(out == kQsaTopKBlocks, "CTA 4 fill_excluding count mismatch");
            };
            for (int k = 0; k < 4; ++k) h_pos[16 + k] = 552 * 4 - 1 + k;  // vis=552, tails={0,1,2,3}
            fill_excluding(16, [](int b) {
                return (b >= 8 && b < 28) || (b >= 260 && b < 280);
            });
            fill_excluding(17, [](int b) {
                return (b >= 20 && b < 28) || (b >= 272 && b < 280) ||
                       (b >= 40 && b < 52) || (b >= 300 && b < 312);
            });
            fill_excluding(18, [](int b) {
                return (b >= 40 && b < 60) || (b >= 300 && b < 320);
            });
            fill_excluding(19, [](int b) {
                return (b >= 60 && b < 80) || (b >= 320 && b < 340);
            });
        }
        // CTA 5 (q=20..23): 4-way sorted union > 1024 (u_len=1056) -> fits=false fallback.
        for (int k = 0; k < 4; ++k) {
            const int q = 20 + k;
            const int starts[4] = {0, 256, 512, 544};
            h_pos[q] = 1056 * 4 - 1;  // vis=1056 (2 full pages), tail=0
            for (int i = 0; i < kQsaTopKBlocks; ++i)
                h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = starts[k] + i;
        }
        // CTA 151 (q=604): single tail query in seq 1 crossing 528
        h_seq[604] = 1;
        h_pos[604] = (kQsaBlocksPerPage + 10) * 4 + 2;
        for (int i = 0; i < 504; ++i) h_sel[static_cast<size_t>(604) * kQsaTopKBlocks + i] = i;
        for (int i = 504; i < 512; ++i)
            h_sel[static_cast<size_t>(604) * kQsaTopKBlocks + i] = kQsaBlocksPerPage + (i - 504);

        // Reuse d_q as gate to keep total VRAM strictly < 14 MiB.
        DevBuf<uint16_t> d_q(h_qa.size()), d_o(h_qa.size());
        DevBuf<int32_t> d_sel(h_sel.size()), d_seq(kM), d_pos(kM);
        d_q.upload(h_qa, stream);
        d_sel.upload(h_sel, stream);
        d_seq.upload(h_seq, stream);
        d_pos.upload(h_pos, stream);

        QsaAttnParams ap{};
        ap.q = d_q.ptr; ap.gate = d_q.ptr; ap.main_kv_cache = d_kv.ptr;
        ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
        ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_o.ptr;
        ap.num_queries = kM; ap.num_seqs = 2; ap.num_pages = kNumPages;
        ap.max_pages = kMaxPages; ap.split_k = 1; ap.sm_scale = kQsaAttnScale;

        qsa_sparse_attn_prefill(ap, stream);
        const auto got_a = d_o.download(stream);

        for (int r = 0; r < 3; ++r) {
            CUDA_OK(cudaMemsetAsync(d_o.ptr, 0x5A, d_o.count * sizeof(uint16_t), stream));
            qsa_sparse_attn_prefill(ap, stream);
            expect(d_o.download(stream) == got_a, "4Q prefill determinism rep=" + std::to_string(r));
        }

        const std::vector<int> check_qs = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 604
        };
        for (int q : check_qs) {
            std::vector<float> qf(kQsaOProjWidth), of(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) {
                qf[i] = bf16_bits_to_f32(h_qa[static_cast<size_t>(q) * kQsaOProjWidth + i]);
            }
            sparse_attn_cpu(h_pos[q], qf.data(), qf.data(), h_kv.data(), kNumPages,
                            h_bt.data() + static_cast<size_t>(h_seq[q]) * kMaxPages, kMaxPages,
                            h_sel.data() + static_cast<size_t>(q) * kQsaTopKBlocks, of.data());
            std::vector<uint16_t> ref(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) ref[i] = f32_to_bf16_bits(of[i]);
            std::vector<uint16_t> got_q(
                got_a.begin() + static_cast<ptrdiff_t>(q) * kQsaOProjWidth,
                got_a.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaOProjWidth);
            check_bf16_match(got_q, ref, "qsa_prefill_4q q=" + std::to_string(q) + " vs cpu", 2, 0.05f);
        }

        d_q.upload(h_qb, stream);
        qsa_sparse_attn_prefill(ap, stream);
        const auto got_b = d_o.download(stream);
        expect(got_a != got_b, "4Q prefill graph patterns must differ");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_sparse_attn_prefill(ap, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        int bad = 0;
        for (int iter = 0; iter < 10; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_q.upload(is_a ? h_qa : h_qb, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_o.download(stream) != (is_a ? got_a : got_b)) ++bad;
        }
        expect(bad == 0, "4Q prefill overwrite graph bad=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_prefill_4q_all_paths_parity_det_and_graph (M=605, 4-way merge+ragged+unsorted+tail, 10x graph)\n";
    }

    // 3. Decode Split-K TC + Multi-Warp Reduce (reduce<8>, reduce<4>, reduce<1>) check across M={1,4,6,8,16,32}.
    {
        constexpr int kMaxM = 32;
        const size_t max_slots = 192 * kQsaNumQHeads;
        DevBuf<uint16_t> d_q(static_cast<size_t>(kMaxM) * kQsaOProjWidth);
        DevBuf<uint16_t> d_g(static_cast<size_t>(kMaxM) * kQsaOProjWidth);
        DevBuf<uint16_t> d_o(static_cast<size_t>(kMaxM) * kQsaOProjWidth);
        DevBuf<int32_t> d_sel(static_cast<size_t>(kMaxM) * kQsaTopKBlocks);
        DevBuf<int32_t> d_seq(kMaxM), d_pos(kMaxM);
        DevBuf<float> d_pacc(max_slots * kQsaHeadDim);
        DevBuf<float> d_pm(max_slots), d_pl(max_slots);

        std::vector<uint16_t> h_q(d_q.count), h_g(d_g.count);
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = f32_to_bf16_bits(dist(rng));
            h_g[i] = f32_to_bf16_bits(dist(rng) * 1.5f);
        }
        std::vector<int32_t> h_seq(kMaxM), h_pos(kMaxM);
        std::vector<int32_t> h_sel(d_sel.count, -1);
        for (int q = 0; q < kMaxM; ++q) {
            h_seq[q] = q & 1;
            h_pos[q] = (kQsaBlocksPerPage + 10) * 4 + (q & 3);
            for (int i = 0; i < 504; ++i) h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = i;
            for (int i = 504; i < 512; ++i)
                h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = kQsaBlocksPerPage + (i - 504);
        }
        d_q.upload(h_q, stream);
        d_g.upload(h_g, stream);
        d_sel.upload(h_sel, stream);
        d_seq.upload(h_seq, stream);
        d_pos.upload(h_pos, stream);

        for (int M : {1, 4, 6, 8, 16, 32}) {
            QsaAttnParams dp{};
            dp.q = d_q.ptr; dp.gate = d_g.ptr; dp.main_kv_cache = d_kv.ptr;
            dp.selected_blocks = d_sel.ptr; dp.block_table = d_bt.ptr;
            dp.seq_ids = d_seq.ptr; dp.positions = d_pos.ptr; dp.out = d_o.ptr;
            dp.partial_acc = d_pacc.ptr; dp.partial_m = d_pm.ptr; dp.partial_l = d_pl.ptr;
            dp.num_queries = M; dp.num_seqs = 2; dp.num_pages = kNumPages;
            dp.max_pages = kMaxPages; dp.split_k = qsa_default_split_k(M); dp.sm_scale = kQsaAttnScale;

            qsa_sparse_attn_decode(dp, stream);
            const auto got1 = d_o.download(stream);
            CUDA_OK(cudaMemsetAsync(d_o.ptr, 0x5A, static_cast<size_t>(M) * kQsaOProjWidth * 2, stream));
            qsa_sparse_attn_decode(dp, stream);
            const auto got2 = d_o.download(stream);
            expect(std::equal(got1.begin(), got1.begin() + static_cast<ptrdiff_t>(M) * kQsaOProjWidth, got2.begin()),
                   "decode determinism M=" + std::to_string(M));

            for (int q : {0, M - 1}) {
                std::vector<float> qf(kQsaOProjWidth), gf(kQsaOProjWidth), of(kQsaOProjWidth);
                for (int i = 0; i < kQsaOProjWidth; ++i) {
                    qf[i] = bf16_bits_to_f32(h_q[static_cast<size_t>(q) * kQsaOProjWidth + i]);
                    gf[i] = bf16_bits_to_f32(h_g[static_cast<size_t>(q) * kQsaOProjWidth + i]);
                }
                sparse_attn_cpu(h_pos[q], qf.data(), gf.data(), h_kv.data(), kNumPages,
                                h_bt.data() + static_cast<size_t>(h_seq[q]) * kMaxPages, kMaxPages,
                                h_sel.data() + static_cast<size_t>(q) * kQsaTopKBlocks, of.data());
                std::vector<uint16_t> ref(kQsaOProjWidth);
                for (int i = 0; i < kQsaOProjWidth; ++i) ref[i] = f32_to_bf16_bits(of[i]);
                std::vector<uint16_t> got_q(
                    got1.begin() + static_cast<ptrdiff_t>(q) * kQsaOProjWidth,
                    got1.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaOProjWidth);
                check_bf16_match(got_q, ref,
                                 "qsa_decode M=" + std::to_string(M) + " sk=" + std::to_string(dp.split_k) +
                                     " q=" + std::to_string(q), 2, 0.05f);
            }
        }
        std::cout << "[PASS] gpu_qsa_decode_all_M_1_4_6_8_16_32_splitk_tc_and_multiwarp_reduce_parity\n";
    }
}

void test_qsa_indexer_topk_prepare_parity(cudaStream_t stream) {
    std::mt19937 rng(202620);
    std::uniform_real_distribution<float> idist(-2.0f, 2.0f);

    // 1. qsa_index_score 32Q (same-seq + ragged multi-seq + partial-active vis<=512 + tail M=37)
    //    and 8Q (M=9) and 1Q (M=1, M=4 distinct seqs) check + 20x overwrite CUDA Graph.
    {
        constexpr int kPages = 2;
        constexpr int kMaxVis = kQsaBlocksPerPage + 25;  // 553 (crosses page boundary 528)
        constexpr int kQ = 37;  // CTA 0 (0..31): same-seq + partial vis<=512; CTA 1 (32..36): ragged multi-seq
        const std::vector<int32_t> h_bt = {1, 0, 0, 1};
        std::vector<int32_t> h_seq(kQ, 0), h_vis(kQ, kMaxVis);
        for (int q = 0; q < 32; ++q) {
            h_seq[q] = 0;
            h_vis[q] = (q % 7 == 0) ? 512 : (513 + (q * 13) % (kMaxVis - 512));
        }
        // CTA 1 (q=32..36): ragged mix of seq 0 and seq 1 + one inactive vis=512
        h_seq[32] = 0; h_vis[32] = kMaxVis;
        h_seq[33] = 1; h_vis[33] = 535;
        h_seq[34] = 1; h_vis[34] = 512;
        h_seq[35] = 0; h_vis[35] = 541;
        h_seq[36] = 1; h_vis[36] = 550;

        DevBuf<uint8_t> d_ik(static_cast<size_t>(kPages) * kQsaIndexKvPageBytes);
        DevBuf<uint8_t> d_iq(static_cast<size_t>(kQ) * kQsaIndexHeads * kQsaIndexDim);
        DevBuf<float> d_lg(static_cast<size_t>(kQ) * kMaxVis);
        DevBuf<int32_t> d_bt(4), d_seq(kQ), d_vis(kQ);
        d_bt.upload(h_bt, stream);
        d_seq.upload(h_seq, stream);
        d_vis.upload(h_vis, stream);

        std::vector<uint8_t> h_ik_a(d_ik.count), h_ik_b(d_ik.count);
        std::vector<uint8_t> h_iq_a(d_iq.count), h_iq_b(d_iq.count);
        for (size_t i = 0; i < h_ik_a.size(); ++i) {
            h_ik_a[i] = f32_to_e4m3fn(idist(rng));
            h_ik_b[i] = f32_to_e4m3fn(idist(rng) + 0.4f);
        }
        for (size_t i = 0; i < h_iq_a.size(); ++i) {
            h_iq_a[i] = f32_to_e4m3fn(idist(rng));
            h_iq_b[i] = f32_to_e4m3fn(idist(rng) - 0.4f);
        }
        d_ik.upload(h_ik_a, stream);
        d_iq.upload(h_iq_a, stream);
        CUDA_OK(cudaMemsetAsync(d_lg.ptr, 0, d_lg.count * sizeof(float), stream));

        QsaIndexParams ip{};
        ip.iq = d_iq.ptr; ip.index_k_cache = d_ik.ptr; ip.block_table = d_bt.ptr;
        ip.seq_ids = d_seq.ptr; ip.visible_blocks = d_vis.ptr;
        ip.logits_workspace = d_lg.ptr;
        ip.num_queries = kQ; ip.num_seqs = 2; ip.num_pages = kPages;
        ip.max_pages = kPages; ip.max_visible_blocks = kMaxVis; ip.logits_stride = kMaxVis;

        qsa_index_score(ip, stream);
        const auto got_a = d_lg.download(stream);

        int bad = 0;
        float max_diff = 0.0f;
        std::vector<uint8_t> k_logical(static_cast<size_t>(kMaxVis) * kQsaIndexDim);
        for (int q = 0; q < kQ; ++q) {
            const int vis = h_vis[q];
            if (vis <= kQsaTopKBlocks) continue;
            const int s = h_seq[q];
            for (int b = 0; b < vis; ++b) {
                const int pp = h_bt[s * kPages + b / kQsaBlocksPerPage];
                const int po = b % kQsaBlocksPerPage;
                std::copy_n(h_ik_a.data() + (static_cast<size_t>(pp) * kQsaBlocksPerPage + po) * kQsaIndexDim,
                            kQsaIndexDim, k_logical.data() + static_cast<size_t>(b) * kQsaIndexDim);
            }
            std::vector<float> ref(vis);
            index_scores_cpu(vis, h_iq_a.data() + static_cast<size_t>(q) * kQsaIndexHeads * kQsaIndexDim,
                             k_logical.data(), ref.data());
            for (int b = 0; b < vis; ++b) {
                const float d = std::fabs(got_a[static_cast<size_t>(q) * kMaxVis + b] - ref[b]);
                max_diff = std::max(max_diff, d);
                if (d > 0.5f && d > 0.02f * std::fabs(ref[b])) ++bad;
            }
        }
        expect(bad == 0, "qsa_index_score 32Q same-seq+ragged+partial parity bad=" +
                             std::to_string(bad) + " max_diff=" + std::to_string(max_diff));

        // 20x overwrite CUDA Graph check on 32Q path.
        d_ik.upload(h_ik_b, stream);
        d_iq.upload(h_iq_b, stream);
        qsa_index_score(ip, stream);
        const auto got_b = d_lg.download(stream);
        expect(got_a != got_b, "qsa_index_score 32Q graph patterns must differ");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_index_score(ip, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        int gbad = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_ik.upload(is_a ? h_ik_a : h_ik_b, stream);
            d_iq.upload(is_a ? h_iq_a : h_iq_b, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_lg.download(stream) != (is_a ? got_a : got_b)) ++gbad;
        }
        expect(gbad == 0, "qsa_index_score 32Q overwrite graph bad=" + std::to_string(gbad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_index_score_32q_parity_and_graph (M=37, max_diff="
                  << max_diff << ", 20x alternating)\n";
    }

    // 2. qsa_topk512 strict canonical ascending order + exact CPU match across ALL 5 dispatch tiers:
    //    reg<256,1,1> (<=2048), reg<512,1,2> (<=4096), reg<512,2,2> (<=8192 & M>188),
    //    reg<1024,4,4> (<=32768), and large_kernel (>32768, incl. exact boundary, ties, & >1024 ties),
    //    plus unaligned logits_stride (non-mult-of-8) multi-query test!
    {
        constexpr int kMaxVis = 33003;  // > 32768 to exercise large_kernel!
        DevBuf<float> d_lg(static_cast<size_t>(3) * 2051 > kMaxVis ? static_cast<size_t>(3) * 2051 : kMaxVis);
        DevBuf<int32_t> d_vis(3), d_sel(3 * kQsaTopKBlocks);
        std::uniform_real_distribution<float> sdist(-20.0f, 100.0f);

        for (int vis : {17, 512, 513, 2048, 2049, 4096, 4097, 8192, 16384, 32768, 33003}) {
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<float> scores(vis, 0.0f);
                if (mode == 0) {
                    // Realistic ReLU zeros + smooth scores + -0.0f + NaN
                    for (int i = 0; i < vis; ++i) scores[i] = (i % 3 == 0) ? 0.0f : std::max(0.0f, sdist(rng));
                    if (vis > 10) { scores[2] = -0.0f; scores[3] = std::numeric_limits<float>::quiet_NaN(); }
                } else if (mode == 1) {
                    // Cutoff ties (600 elements tied at 50.0f, >512) + negatives
                    for (int i = 0; i < vis; ++i) scores[i] = (i % 5 == 0) ? 50.0f : sdist(rng);
                    if (vis > 20) scores[7] = -0.0f;
                } else {
                    // Massive ties (> 1500 equal elements at cutoff to force large_kernel streaming fallback)
                    for (int i = 0; i < vis; ++i) scores[i] = (i < 200) ? (100.0f + i) : ((i & 1) ? 10.0f : 0.0f);
                }

                CUDA_OK(cudaMemcpyAsync(d_lg.ptr, scores.data(), vis * sizeof(float), cudaMemcpyHostToDevice, stream));
                d_vis.upload({vis, 0, 0}, stream);

                QsaIndexParams ip{};
                ip.visible_blocks = d_vis.ptr;
                ip.logits_workspace = d_lg.ptr;
                ip.selected_blocks = d_sel.ptr;
                ip.num_queries = 1;
                ip.max_visible_blocks = vis;
                ip.logits_stride = vis;

                qsa_topk512(ip, stream);
                auto got_all = d_sel.download(stream);
                std::vector<int32_t> got(got_all.begin(), got_all.begin() + kQsaTopKBlocks);

                std::vector<int32_t> ref(kQsaTopKBlocks);
                topk512_select_cpu(vis, scores.data(), ref.data());
                std::sort(ref.begin(), ref.begin() + std::min(vis, kQsaTopKBlocks));

                // Verify strict canonical ascending order AND bit-exact match with sorted CPU reference!
                const int valid = std::min(vis, kQsaTopKBlocks);
                bool strict_asc = true;
                for (int i = 1; i < valid; ++i) {
                    if (got[i] <= got[i - 1]) strict_asc = false;
                }
                for (int i = valid; i < kQsaTopKBlocks; ++i) {
                    if (got[i] != -1) strict_asc = false;
                }
                expect(strict_asc, "qsa_topk512 strict canonical ascending vis=" +
                                       std::to_string(vis) + " mode=" + std::to_string(mode));
                expect(got == ref, "qsa_topk512 bit-exact canonical match vis=" +
                                       std::to_string(vis) + " mode=" + std::to_string(mode));
            }
        }

        // Unaligned logits_stride (2051 = odd, non-mult-of-4/8) across 3 queries:
        {
            constexpr int kS = 2051;
            std::vector<float> h_lg(3 * kS);
            for (float& x : h_lg) x = sdist(rng);
            CUDA_OK(cudaMemcpyAsync(d_lg.ptr, h_lg.data(), h_lg.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            d_vis.upload({2048, 2051, 1777}, stream);
            QsaIndexParams ip{};
            ip.visible_blocks = d_vis.ptr; ip.logits_workspace = d_lg.ptr; ip.selected_blocks = d_sel.ptr;
            ip.num_queries = 3; ip.max_visible_blocks = kS; ip.logits_stride = kS;
            qsa_topk512(ip, stream);
            const auto got = d_sel.download(stream);
            const int vs[3] = {2048, 2051, 1777};
            for (int q = 0; q < 3; ++q) {
                std::vector<int32_t> ref(kQsaTopKBlocks);
                topk512_select_cpu(vs[q], h_lg.data() + q * kS, ref.data());
                std::sort(ref.begin(), ref.end());
                std::vector<int32_t> gq(got.begin() + q * kQsaTopKBlocks, got.begin() + (q + 1) * kQsaTopKBlocks);
                expect(gq == ref, "qsa_topk512 unaligned stride=2051 q=" + std::to_string(q));
            }
        }
        std::cout << "[PASS] gpu_qsa_topk512_all_tiers_canonical_ascending_and_unaligned_stride (vis=17..33003)\n";
    }

    // 3. Fused qsa_prepare (main_and_iq + compress_and_tail) multi-step incremental 1D & 2D M-RoPE
    //    test crossing 4-token compression boundary + multi-warp (>4 groups) + max_groups=0 edge case.
    {
        constexpr int kMaxPos = 128;
        DevBuf<uint16_t> d_rope(static_cast<size_t>(kMaxPos) * kQsaRopeDim);
        qsa_build_rope_table(d_rope.ptr, kMaxPos, stream);

        std::vector<uint16_t> h_zero_256(kQsaHeadDim, 0), h_zero_128(kQsaIndexDim, 0);
        DevBuf<uint16_t> d_qn(kQsaHeadDim), d_kn(kQsaHeadDim), d_iqn(kQsaIndexDim), d_ikn(kQsaIndexDim);
        d_qn.upload(h_zero_256, stream); d_kn.upload(h_zero_256, stream);
        d_iqn.upload(h_zero_128, stream); d_ikn.upload(h_zero_128, stream);

        constexpr int kM = 25;  // 6 completed groups (> 4 warps!) + 1 open tail token
        std::vector<uint16_t> h_qkv(static_cast<size_t>(kM) * kQsaQkvWidth);
        std::vector<uint16_t> h_idx(static_cast<size_t>(kM) * kQsaIndexQkvWidth);
        for (auto& v : h_qkv) v = f32_to_bf16_bits(idist(rng) * 0.5f);
        for (auto& v : h_idx) v = f32_to_bf16_bits(idist(rng) * 0.5f);

        DevBuf<uint16_t> d_qkv(h_qkv.size()), d_idx(h_idx.size());
        DevBuf<uint16_t> d_q(static_cast<size_t>(kM) * kQsaOProjWidth);
        DevBuf<uint16_t> d_g(static_cast<size_t>(kM) * kQsaOProjWidth);
        DevBuf<uint8_t> d_iq(static_cast<size_t>(kM) * kQsaIndexHeads * kQsaIndexDim);
        DevBuf<uint8_t> d_mkv_full(kQsaMainKvPageBytes), d_ikv_full(kQsaIndexKvPageBytes);
        DevBuf<uint8_t> d_mkv_inc(kQsaMainKvPageBytes), d_ikv_inc(kQsaIndexKvPageBytes);
        DevBuf<uint16_t> d_rt_full(kQsaCompressRatio * kQsaIndexDim), d_rt_inc(kQsaCompressRatio * kQsaIndexDim);
        DevBuf<int64_t> d_rt_pos_full(kQsaCompressRatio * 3), d_rt_pos_inc(kQsaCompressRatio * 3);
        DevBuf<int64_t> d_pos(3 * kM);
        DevBuf<int32_t> d_seq(kM), d_cu(2), d_sl(1), d_bt(1);
        d_bt.upload({0}, stream);

        for (bool is_2d : {false, true}) {
            CUDA_OK(cudaMemsetAsync(d_mkv_full.ptr, 0, d_mkv_full.count, stream));
            CUDA_OK(cudaMemsetAsync(d_ikv_full.ptr, 0, d_ikv_full.count, stream));
            CUDA_OK(cudaMemsetAsync(d_rt_full.ptr, 0, d_rt_full.count * 2, stream));
            CUDA_OK(cudaMemsetAsync(d_rt_pos_full.ptr, 0, d_rt_pos_full.count * 8, stream));
            CUDA_OK(cudaMemsetAsync(d_mkv_inc.ptr, 0, d_mkv_inc.count, stream));
            CUDA_OK(cudaMemsetAsync(d_ikv_inc.ptr, 0, d_ikv_inc.count, stream));
            CUDA_OK(cudaMemsetAsync(d_rt_inc.ptr, 0, d_rt_inc.count * 2, stream));
            CUDA_OK(cudaMemsetAsync(d_rt_pos_inc.ptr, 0, d_rt_pos_inc.count * 8, stream));

            // Full 25-token chunk in one qsa_prepare call (6 groups across 2 CTAs of 4 warps).
            std::vector<int64_t> h_pos(3 * kM);
            for (int t = 0; t < kM; ++t) {
                h_pos[t] = t;
                h_pos[kM + t] = (t * 2) % 60;
                h_pos[2 * kM + t] = (t * 3) % 60;
            }
            d_qkv.upload(h_qkv, stream); d_idx.upload(h_idx, stream);
            d_pos.upload(h_pos, stream); d_seq.upload(std::vector<int32_t>(kM, 0), stream);
            d_cu.upload({0, kM}, stream); d_sl.upload({kM}, stream);

            QsaPrepareParams pp{};
            pp.qkv = d_qkv.ptr; pp.index_qk = d_idx.ptr; pp.positions = d_pos.ptr;
            pp.seq_ids = d_seq.ptr; pp.cu_seqlens_q = d_cu.ptr; pp.seq_lens = d_sl.ptr;
            pp.block_table = d_bt.ptr; pp.rope_table = d_rope.ptr;
            pp.q_norm_w = d_qn.ptr; pp.k_norm_w = d_kn.ptr;
            pp.iq_norm_w = d_iqn.ptr; pp.ik_norm_w = d_ikn.ptr;
            pp.q_out = d_q.ptr; pp.gate_out = d_g.ptr; pp.iq_out = d_iq.ptr;
            pp.main_kv_cache = d_mkv_full.ptr; pp.index_k_cache = d_ikv_full.ptr;
            pp.raw_tail_k = d_rt_full.ptr; pp.raw_tail_pos = d_rt_pos_full.ptr;
            pp.num_tokens = kM; pp.num_seqs = 1; pp.num_pages = 1; pp.max_pages = 1;
            pp.max_context = kMaxPos; pp.max_groups_per_seq = 7; pp.eps = kQsaRmsEps;
            pp.is_2d_mrope = is_2d;
            qsa_prepare(pp, stream);

            // Same 25 tokens fed incrementally as chunks [0..2) (max_groups=0!), [2..19), [19..25)
            // testing raw_tail ring carry-over across boundaries!
            const std::pair<int, int> splits[3] = {{0, 2}, {2, 19}, {19, 25}};
            const int max_gs[3] = {0, 5, 2};
            for (int si = 0; si < 3; ++si) {
                const int s0 = splits[si].first, s1 = splits[si].second, len = s1 - s0;
                std::vector<uint16_t> sqkv(h_qkv.begin() + static_cast<ptrdiff_t>(s0) * kQsaQkvWidth,
                                           h_qkv.begin() + static_cast<ptrdiff_t>(s1) * kQsaQkvWidth);
                std::vector<uint16_t> sidx(h_idx.begin() + static_cast<ptrdiff_t>(s0) * kQsaIndexQkvWidth,
                                           h_idx.begin() + static_cast<ptrdiff_t>(s1) * kQsaIndexQkvWidth);
                std::vector<int64_t> spos(3 * len);
                for (int t = 0; t < len; ++t) {
                    spos[t] = h_pos[s0 + t];
                    spos[len + t] = h_pos[kM + s0 + t];
                    spos[2 * len + t] = h_pos[2 * kM + s0 + t];
                }
                CUDA_OK(cudaMemcpyAsync(d_qkv.ptr, sqkv.data(), sqkv.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_OK(cudaMemcpyAsync(d_idx.ptr, sidx.data(), sidx.size() * 2, cudaMemcpyHostToDevice, stream));
                CUDA_OK(cudaMemcpyAsync(d_pos.ptr, spos.data(), spos.size() * 8, cudaMemcpyHostToDevice, stream));
                d_cu.upload({0, len}, stream);
                d_sl.upload({s1}, stream);
                pp.main_kv_cache = d_mkv_inc.ptr; pp.index_k_cache = d_ikv_inc.ptr;
                pp.raw_tail_k = d_rt_inc.ptr; pp.raw_tail_pos = d_rt_pos_inc.ptr;
                pp.num_tokens = len; pp.max_groups_per_seq = max_gs[si];
                qsa_prepare(pp, stream);
            }

            expect(d_mkv_full.download(stream) == d_mkv_inc.download(stream),
                   std::string("qsa_prepare fused main_kv full vs incremental is_2d=") + (is_2d ? "1" : "0"));
            expect(d_ikv_full.download(stream) == d_ikv_inc.download(stream),
                   std::string("qsa_prepare fused index_k full vs incremental is_2d=") + (is_2d ? "1" : "0"));
            expect(d_rt_full.download(stream) == d_rt_inc.download(stream),
                   std::string("qsa_prepare fused raw_tail_k full vs incremental is_2d=") + (is_2d ? "1" : "0"));
        }
        std::cout << "[PASS] gpu_qsa_prepare_fused_compress_tail_1d_and_2d_incremental_parity\n";
    }

    // 4. Verify 4Q prefill kMaxUnion=2048 single-pass sorted union > 1024 blocks (M=604, 3 pages = 1584 blks, ~12 MiB).
    {
        constexpr int kM = 604;
        constexpr int kNumPages = 3;  // 3 * 528 = 1584 blocks
        constexpr int kVis = 1500;
        constexpr int kPos = kVis * kQsaCompressRatio + 2;  // 6002 (tail = 3)
        std::vector<uint8_t> h_kv(static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes);
        for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = static_cast<uint8_t>(rng() & 0x3Fu);
        std::vector<uint16_t> h_q(static_cast<size_t>(kM) * kQsaOProjWidth);
        std::vector<uint16_t> h_g(static_cast<size_t>(kM) * kQsaOProjWidth);
        for (auto& x : h_q) x = f32_to_bf16_bits(idist(rng) * 0.4f);
        for (auto& x : h_g) x = f32_to_bf16_bits(idist(rng) * 0.5f);

        std::vector<int32_t> h_seq(kM, 0), h_pos(kM, kPos), h_bt = {0, 1, 2};
        std::vector<int32_t> h_sel(static_cast<size_t>(kM) * kQsaTopKBlocks, -1);
        for (int q = 0; q < kM; ++q) {
            const int sub = q & 3;
            // Disjoint-shifted sorted 512-block slices so 4-way union = 512 + 3*260 = 1292 (> 1024, <= 2048)!
            const int start = sub * 260;
            for (int i = 0; i < kQsaTopKBlocks; ++i) {
                h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = start + i;
            }
        }
        DevBuf<uint8_t> d_kv(h_kv.size());
        DevBuf<uint16_t> d_q(h_q.size()), d_g(h_g.size()), d_o(h_q.size());
        DevBuf<int32_t> d_seq(kM), d_pos(kM), d_bt(kNumPages), d_sel(h_sel.size());
        d_kv.upload(h_kv, stream); d_q.upload(h_q, stream); d_g.upload(h_g, stream);
        d_seq.upload(h_seq, stream); d_pos.upload(h_pos, stream);
        d_bt.upload(h_bt, stream); d_sel.upload(h_sel, stream);

        QsaAttnParams ap{};
        ap.q = d_q.ptr; ap.gate = d_g.ptr; ap.main_kv_cache = d_kv.ptr;
        ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
        ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_o.ptr;
        ap.num_queries = kM; ap.num_seqs = 1; ap.num_pages = kNumPages;
        ap.max_pages = kNumPages; ap.split_k = 1; ap.sm_scale = kQsaAttnScale;
        qsa_sparse_attn_prefill(ap, stream);
        const auto got = d_o.download(stream);

        // Verify all 4 queries in group 0 (union_len = 1292 > 1024) against CPU reference!
        for (int qi = 0; qi < 4; ++qi) {
            std::vector<float> qf(kQsaOProjWidth), gf(kQsaOProjWidth), of(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) {
                qf[i] = bf16_bits_to_f32(h_q[static_cast<size_t>(qi) * kQsaOProjWidth + i]);
                gf[i] = bf16_bits_to_f32(h_g[static_cast<size_t>(qi) * kQsaOProjWidth + i]);
            }
            sparse_attn_cpu(kPos, qf.data(), gf.data(), h_kv.data(), kNumPages,
                            h_bt.data(), kNumPages,
                            h_sel.data() + static_cast<size_t>(qi) * kQsaTopKBlocks, of.data());
            std::vector<uint16_t> ref_q(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) ref_q[i] = f32_to_bf16_bits(of[i]);
            std::vector<uint16_t> got_q(got.begin() + static_cast<ptrdiff_t>(qi) * kQsaOProjWidth,
                                        got.begin() + static_cast<ptrdiff_t>(qi + 1) * kQsaOProjWidth);
            check_bf16_match(got_q, ref_q,
                             "qsa_prefill_4q union>1024 q=" + std::to_string(qi), 2, 0.05f);
        }
        std::cout << "[PASS] gpu_qsa_prefill_4q_union_gt1024_lds64_parity (M=604, u_len=1292, 3-page)\n";
    }
}

void test_qsa_w19_fused_prepare_dsplit_and_nvfp4_fast_dequant(cudaStream_t stream) {
    std::mt19937 rng(20261909);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. NVFP4 1-HMUL2 (<4.0) vs 2-HMUL2 (>=4.0) exact scale boundary + mixed-warp + all 16 E2M1 nibbles
    //    across 2Q prefill (M=8), 4Q prefill (M=604), and decode D-split (M=1, M=4).
    {
        constexpr int kNumPages = 1;
        constexpr int kVis = 16;  // 16 compressed blocks (4 tiles of 4 blocks) + 2 tail tokens
        constexpr int kPos = kVis * kQsaCompressRatio + 1;
        std::vector<uint8_t> h_kv(kQsaMainKvPageBytes, 0);
        // Scale patterns covering:
        // Tile 0 (blocks 0..3): all |sf| < 4.0 (0x00, 0x80, 0x01, 0x07, 0x38, 0x47, 0xC7) -> fast 1-HMUL2 path
        // Tile 1 (blocks 4..7): mixed <4.0 and >=4.0 in same warp (0x47, 0x48, 0xC7, 0xC8) -> slow 2-HMUL2 path
        // Tile 2 (blocks 8..11): all |sf| >= 4.0 (0x48, 0x52, 0x5F, 0xC8) -> slow 2-HMUL2 path
        // Tile 3 (blocks 12..15): near-zero + subnormal + negative boundary (0x01, 0x81, 0x47, 0xC7) -> fast path
        const uint8_t tile_scales[4][4] = {
            {0x38, 0x47, 0xC7, 0x07},
            {0x47, 0x48, 0xC7, 0xC8},
            {0x48, 0x52, 0x58, 0xC8},
            {0x01, 0x81, 0x47, 0xC7},
        };
        for (int tok = 0; tok < kPos + 1; ++tok) {
            const int blk = tok / 4;
            const int t_idx = std::min(blk / 4, 3);
            for (int kvh = 0; kvh < kQsaNumKVHeads; ++kvh) {
                for (int is_v = 0; is_v < 2; ++is_v) {
                    const size_t base =
                        (static_cast<size_t>(tok) * kQsaNumKVHeads + kvh) * kQsaNvfp4EntryBytes +
                        static_cast<size_t>(is_v) * kQsaNvfp4HalfBytes;
                    // Cover all 16 E2M1 nibbles deterministically across bytes 0..127.
                    for (int b = 0; b < 128; ++b) {
                        const uint8_t lo = static_cast<uint8_t>((b * 2 + tok + kvh) & 0xF);
                        const uint8_t hi = static_cast<uint8_t>((b * 2 + 1 + tok + is_v) & 0xF);
                        h_kv[base + b] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                    for (int g = 0; g < 16; ++g) {
                        h_kv[base + 128 + g] = tile_scales[t_idx][(g + blk) & 3];
                    }
                }
            }
        }

        constexpr int kM4q = 604;
        std::vector<uint16_t> h_q(static_cast<size_t>(kM4q) * kQsaOProjWidth);
        std::vector<uint16_t> h_g(static_cast<size_t>(kM4q) * kQsaOProjWidth);
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = f32_to_bf16_bits(dist(rng) * 0.25f);
            h_g[i] = f32_to_bf16_bits(dist(rng) * 0.5f);
        }
        std::vector<int32_t> h_seq(kM4q, 0), h_pos(kM4q, kPos), h_bt = {0};
        std::vector<int32_t> h_sel(static_cast<size_t>(kM4q) * kQsaTopKBlocks, -1);
        for (int q = 0; q < kM4q; ++q) {
            for (int b = 0; b < kVis; ++b) h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + b] = b;
        }

        DevBuf<uint8_t> d_kv(h_kv.size());
        DevBuf<uint16_t> d_q(h_q.size()), d_g(h_g.size()), d_o(h_q.size());
        DevBuf<int32_t> d_seq(kM4q), d_pos(kM4q), d_bt(1), d_sel(h_sel.size());
        d_kv.upload(h_kv, stream); d_q.upload(h_q, stream); d_g.upload(h_g, stream);
        d_seq.upload(h_seq, stream); d_pos.upload(h_pos, stream);
        d_bt.upload(h_bt, stream); d_sel.upload(h_sel, stream);

        // Precompute CPU ref for q=0 and q=3.
        std::vector<std::vector<uint16_t>> refs(4, std::vector<uint16_t>(kQsaOProjWidth));
        for (int q = 0; q < 4; ++q) {
            std::vector<float> qf(kQsaOProjWidth), gf(kQsaOProjWidth), of(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) {
                qf[i] = bf16_bits_to_f32(h_q[static_cast<size_t>(q) * kQsaOProjWidth + i]);
                gf[i] = bf16_bits_to_f32(h_g[static_cast<size_t>(q) * kQsaOProjWidth + i]);
            }
            sparse_attn_cpu(kPos, qf.data(), gf.data(), h_kv.data(), kNumPages,
                            h_bt.data(), 1, h_sel.data() + static_cast<size_t>(q) * kQsaTopKBlocks, of.data());
            for (int i = 0; i < kQsaOProjWidth; ++i) refs[q][i] = f32_to_bf16_bits(of[i]);
        }

        // Check 2Q prefill (M=8) and 4Q prefill (M=604).
        for (int M : {8, kM4q}) {
            QsaAttnParams ap{};
            ap.q = d_q.ptr; ap.gate = d_g.ptr; ap.main_kv_cache = d_kv.ptr;
            ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
            ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_o.ptr;
            ap.num_queries = M; ap.num_seqs = 1; ap.num_pages = kNumPages;
            ap.max_pages = 1; ap.split_k = 1; ap.sm_scale = kQsaAttnScale;
            CUDA_OK(cudaMemsetAsync(d_o.ptr, 0x5A, static_cast<size_t>(M) * kQsaOProjWidth * 2, stream));
            qsa_sparse_attn_prefill(ap, stream);
            const auto got = d_o.download(stream);
            for (int q : {0, 3}) {
                std::vector<uint16_t> gq(got.begin() + static_cast<ptrdiff_t>(q) * kQsaOProjWidth,
                                         got.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaOProjWidth);
                check_bf16_match(gq, refs[q],
                                 "nvfp4_fast_dequant prefill M=" + std::to_string(M) + " q=" + std::to_string(q),
                                 2, 0.05f);
            }
        }

        // Check decode with short context (exercises tc_1q early-exit empty splits + decode_reduce_dsplit!).
        const size_t max_slots = 192 * kQsaNumQHeads;
        DevBuf<float> d_pacc(max_slots * kQsaHeadDim), d_pm(max_slots), d_pl(max_slots);
        for (int M : {1, 2, 4}) {
            QsaAttnParams dp{};
            dp.q = d_q.ptr; dp.gate = d_g.ptr; dp.main_kv_cache = d_kv.ptr;
            dp.selected_blocks = d_sel.ptr; dp.block_table = d_bt.ptr;
            dp.seq_ids = d_seq.ptr; dp.positions = d_pos.ptr; dp.out = d_o.ptr;
            dp.partial_acc = d_pacc.ptr; dp.partial_m = d_pm.ptr; dp.partial_l = d_pl.ptr;
            dp.num_queries = M; dp.num_seqs = 1; dp.num_pages = kNumPages;
            dp.max_pages = 1; dp.split_k = qsa_default_split_k(M); dp.sm_scale = kQsaAttnScale;
            CUDA_OK(cudaMemsetAsync(d_o.ptr, 0x5A, static_cast<size_t>(M) * kQsaOProjWidth * 2, stream));
            qsa_sparse_attn_decode(dp, stream);
            const auto got = d_o.download(stream);
            for (int q = 0; q < M; ++q) {
                std::vector<uint16_t> gq(got.begin() + static_cast<ptrdiff_t>(q) * kQsaOProjWidth,
                                         got.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaOProjWidth);
                check_bf16_match(gq, refs[q],
                                 "nvfp4_fast_dequant decode empty_splits M=" + std::to_string(M) +
                                     " q=" + std::to_string(q),
                                 2, 0.05f);
            }
        }

        // 20x alternating overwrite CUDA Graph test on M=1 and M=4 decode (D-split reduce).
        std::vector<uint16_t> h_qb = h_q;
        for (auto& v : h_qb) v = f32_to_bf16_bits(dist(rng) * 0.25f);
        for (int M : {1, 4}) {
            QsaAttnParams dp{};
            dp.q = d_q.ptr; dp.gate = d_g.ptr; dp.main_kv_cache = d_kv.ptr;
            dp.selected_blocks = d_sel.ptr; dp.block_table = d_bt.ptr;
            dp.seq_ids = d_seq.ptr; dp.positions = d_pos.ptr; dp.out = d_o.ptr;
            dp.partial_acc = d_pacc.ptr; dp.partial_m = d_pm.ptr; dp.partial_l = d_pl.ptr;
            dp.num_queries = M; dp.num_seqs = 1; dp.num_pages = kNumPages;
            dp.max_pages = 1; dp.split_k = qsa_default_split_k(M); dp.sm_scale = kQsaAttnScale;

            d_q.upload(h_q, stream);
            qsa_sparse_attn_decode(dp, stream);
            auto out_a = d_o.download(stream);
            out_a.resize(static_cast<size_t>(M) * kQsaOProjWidth);
            d_q.upload(h_qb, stream);
            qsa_sparse_attn_decode(dp, stream);
            auto out_b = d_o.download(stream);
            out_b.resize(static_cast<size_t>(M) * kQsaOProjWidth);
            expect(out_a != out_b, "decode dsplit graph patterns differ M=" + std::to_string(M));

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_OK(cudaStreamSynchronize(stream));
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            qsa_sparse_attn_decode(dp, stream);
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            int bad = 0;
            for (int it = 0; it < 20; ++it) {
                const bool is_a = (it & 1) == 0;
                d_q.upload(is_a ? h_q : h_qb, stream);
                CUDA_OK(cudaGraphLaunch(exec, stream));
                auto cur = d_o.download(stream);
                cur.resize(static_cast<size_t>(M) * kQsaOProjWidth);
                if (cur != (is_a ? out_a : out_b)) ++bad;
            }
            expect(bad == 0, "decode dsplit graph bad=" + std::to_string(bad) + " M=" + std::to_string(M));
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
        std::cout << "[PASS] gpu_qsa_w19_nvfp4_1hmul2_boundary_and_decode_dsplit_empty_splits_graph\n";
    }

    // 2. Fused 1-launch qsa_prepare (num_tokens <= 2048) vs 2-launch path (num_tokens > 2048)
    //    exact bit-for-bit match (main_kv, index_k, raw_tail, q_out, gate_out, iq_out) + 10x graph.
    {
        constexpr int kM = 2052;  // > 2048 triggers 2-kernel path; incremental 4-token chunks trigger fused path!
        constexpr int kPages = 2; // 2 * 2112 = 4224 tokens > 2052
        DevBuf<uint16_t> d_rope(static_cast<size_t>(kM + 8) * kQsaRopeDim);
        qsa_build_rope_table(d_rope.ptr, kM + 8, stream);

        std::vector<uint16_t> h_qn(kQsaHeadDim), h_kn(kQsaHeadDim), h_iqn(kQsaIndexDim), h_ikn(kQsaIndexDim);
        for (auto& v : h_qn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
        for (auto& v : h_kn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
        for (auto& v : h_iqn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
        for (auto& v : h_ikn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
        DevBuf<uint16_t> d_qn(kQsaHeadDim), d_kn(kQsaHeadDim), d_iqn(kQsaIndexDim), d_ikn(kQsaIndexDim);
        d_qn.upload(h_qn, stream); d_kn.upload(h_kn, stream);
        d_iqn.upload(h_iqn, stream); d_ikn.upload(h_ikn, stream);

        std::vector<uint16_t> h_qkv(static_cast<size_t>(kM) * kQsaQkvWidth);
        std::vector<uint16_t> h_idx(static_cast<size_t>(kM) * kQsaIndexQkvWidth);
        for (auto& v : h_qkv) v = f32_to_bf16_bits(dist(rng) * 0.6f);
        for (auto& v : h_idx) v = f32_to_bf16_bits(dist(rng) * 0.6f);
        std::vector<int64_t> h_pos(kM);
        for (int t = 0; t < kM; ++t) h_pos[t] = t;

        DevBuf<uint16_t> d_qkv(h_qkv.size()), d_idx(h_idx.size());
        DevBuf<uint16_t> d_q_2k(static_cast<size_t>(kM) * kQsaOProjWidth), d_g_2k(static_cast<size_t>(kM) * kQsaOProjWidth);
        DevBuf<uint16_t> d_q_1k(static_cast<size_t>(kM) * kQsaOProjWidth), d_g_1k(static_cast<size_t>(kM) * kQsaOProjWidth);
        DevBuf<uint8_t> d_iq_2k(static_cast<size_t>(kM) * kQsaIndexHeads * kQsaIndexDim);
        DevBuf<uint8_t> d_iq_1k(static_cast<size_t>(kM) * kQsaIndexHeads * kQsaIndexDim);
        DevBuf<uint8_t> d_mkv_2k(static_cast<size_t>(kPages) * kQsaMainKvPageBytes);
        DevBuf<uint8_t> d_mkv_1k(static_cast<size_t>(kPages) * kQsaMainKvPageBytes);
        DevBuf<uint8_t> d_ikv_2k(static_cast<size_t>(kPages) * kQsaIndexKvPageBytes);
        DevBuf<uint8_t> d_ikv_1k(static_cast<size_t>(kPages) * kQsaIndexKvPageBytes);
        DevBuf<uint16_t> d_rt_2k(kQsaCompressRatio * kQsaIndexDim), d_rt_1k(kQsaCompressRatio * kQsaIndexDim);
        DevBuf<int64_t> d_rtp_2k(kQsaCompressRatio * 3), d_rtp_1k(kQsaCompressRatio * 3);
        DevBuf<int64_t> d_pos(kM);
        DevBuf<int32_t> d_seq(kM), d_cu(2), d_sl(1), d_bt(kPages);

        d_qkv.upload(h_qkv, stream); d_idx.upload(h_idx, stream); d_pos.upload(h_pos, stream);
        d_seq.upload(std::vector<int32_t>(kM, 0), stream);
        d_bt.upload({0, 1}, stream);
        CUDA_OK(cudaMemsetAsync(d_mkv_2k.ptr, 0, d_mkv_2k.count, stream));
        CUDA_OK(cudaMemsetAsync(d_mkv_1k.ptr, 0, d_mkv_1k.count, stream));
        CUDA_OK(cudaMemsetAsync(d_ikv_2k.ptr, 0, d_ikv_2k.count, stream));
        CUDA_OK(cudaMemsetAsync(d_ikv_1k.ptr, 0, d_ikv_1k.count, stream));
        CUDA_OK(cudaMemsetAsync(d_rt_2k.ptr, 0, d_rt_2k.count * 2, stream));
        CUDA_OK(cudaMemsetAsync(d_rt_1k.ptr, 0, d_rt_1k.count * 2, stream));
        CUDA_OK(cudaMemsetAsync(d_rtp_2k.ptr, 0, d_rtp_2k.count * 8, stream));
        CUDA_OK(cudaMemsetAsync(d_rtp_1k.ptr, 0, d_rtp_1k.count * 8, stream));

        // 2-kernel path: single call with num_tokens = 2052 (> 2048).
        d_cu.upload({0, kM}, stream); d_sl.upload({kM}, stream);
        QsaPrepareParams pp{};
        pp.qkv = d_qkv.ptr; pp.index_qk = d_idx.ptr; pp.positions = d_pos.ptr;
        pp.seq_ids = d_seq.ptr; pp.cu_seqlens_q = d_cu.ptr; pp.seq_lens = d_sl.ptr;
        pp.block_table = d_bt.ptr; pp.rope_table = d_rope.ptr;
        pp.q_norm_w = d_qn.ptr; pp.k_norm_w = d_kn.ptr;
        pp.iq_norm_w = d_iqn.ptr; pp.ik_norm_w = d_ikn.ptr;
        pp.q_out = d_q_2k.ptr; pp.gate_out = d_g_2k.ptr; pp.iq_out = d_iq_2k.ptr;
        pp.main_kv_cache = d_mkv_2k.ptr; pp.index_k_cache = d_ikv_2k.ptr;
        pp.raw_tail_k = d_rt_2k.ptr; pp.raw_tail_pos = d_rtp_2k.ptr;
        pp.num_tokens = kM; pp.num_seqs = 1; pp.num_pages = kPages; pp.max_pages = kPages;
        pp.max_context = kM + 8; pp.max_groups_per_seq = kM / 4; pp.eps = kQsaRmsEps;
        pp.is_2d_mrope = false;
        qsa_prepare(pp, stream);

        // Fused 1-kernel path: two chunks (2048 + 4), both <= 2048!
        const int lens[2] = {2048, 4};
        int off = 0;
        for (int c = 0; c < 2; ++c) {
            const int len = lens[c];
            d_cu.upload({0, len}, stream);
            d_sl.upload({off + len}, stream);
            pp.qkv = d_qkv.ptr + static_cast<size_t>(off) * kQsaQkvWidth;
            pp.index_qk = d_idx.ptr + static_cast<size_t>(off) * kQsaIndexQkvWidth;
            pp.positions = d_pos.ptr + off;
            pp.seq_ids = d_seq.ptr + off;
            pp.q_out = d_q_1k.ptr + static_cast<size_t>(off) * kQsaOProjWidth;
            pp.gate_out = d_g_1k.ptr + static_cast<size_t>(off) * kQsaOProjWidth;
            pp.iq_out = d_iq_1k.ptr + static_cast<size_t>(off) * kQsaIndexHeads * kQsaIndexDim;
            pp.main_kv_cache = d_mkv_1k.ptr; pp.index_k_cache = d_ikv_1k.ptr;
            pp.raw_tail_k = d_rt_1k.ptr; pp.raw_tail_pos = d_rtp_1k.ptr;
            pp.num_tokens = len; pp.max_groups_per_seq = len / 4;
            qsa_prepare(pp, stream);
            off += len;
        }

        expect(d_q_2k.download(stream) == d_q_1k.download(stream), "fused vs 2-kernel q_out exact match");
        expect(d_g_2k.download(stream) == d_g_1k.download(stream), "fused vs 2-kernel gate_out exact match");
        expect(d_iq_2k.download(stream) == d_iq_1k.download(stream), "fused vs 2-kernel iq_out exact match");
        expect(d_mkv_2k.download(stream) == d_mkv_1k.download(stream), "fused vs 2-kernel main_kv exact match");
        expect(d_ikv_2k.download(stream) == d_ikv_1k.download(stream), "fused vs 2-kernel index_k exact match");
        std::cout << "[PASS] gpu_qsa_w19_fused_1launch_vs_2launch_prepare_bitexact_parity (M=2052 vs 2048+4)\n";
    }
}

void test_qsa_topk512_sampled_pivot_and_128k_parity(cudaStream_t stream) {
    // Verify 1-pass deterministic sampled-pivot qsa_topk512_large_kernel across:
    //   - vis = 32768 (128K+512) and vis = 131072 (512K+512)
    //   - Case 1 (dense random & ReLU-sparse -> 100% in-SMEM radix select)
    //   - Case 2 (all-zeros & heavy ties at pivot -> canonical ascending tie-break)
    //   - Case 3 (adversarial unsampled cluster & gt_cnt > 2048 -> exact 3-pass fallback)
    //   - NaN / -0.0f / +0.0f / +-inf mix, ascending, descending, unaligned stride
    //   - 20x alternating overwrite CUDA Graph determinism
    std::mt19937 rng(250512);
    std::uniform_real_distribution<float> udist(-10.0f, 10.0f);

    for (const int vis : {32768, 131072}) {
        constexpr int kQ = 9;
        // Use unaligned stride (vis + 3) for vis=32768 and aligned (vis) for vis=131072.
        const int stride = (vis == 32768) ? (vis + 3) : vis;
        std::vector<float> h_logits(static_cast<size_t>(kQ) * stride, 0.0f);
        auto row = [&](int q) -> float* { return h_logits.data() + static_cast<size_t>(q) * stride; };

        // q=0: dense random (Case 1 normal hit)
        for (int i = 0; i < vis; ++i) row(0)[i] = udist(rng);
        // q=1: realistic ReLU-sparse (~85% zero, ~15% positive -> Case 1)
        for (int i = 0; i < vis; ++i) row(1)[i] = ((i * 7 + 3) % 20 < 3) ? (0.1f + std::fabs(udist(rng))) : 0.0f;
        // q=2: all zeros (Case 2 tie at pivot = 0)
        for (int i = 0; i < vis; ++i) row(2)[i] = 0.0f;
        // q=3: heavy ties at 512th threshold (200 distinct high + 2000 tied at 3.5f -> Case 2)
        for (int i = 0; i < vis; ++i) row(3)[i] = -1.0f;
        for (int i = 0; i < 2000; ++i) row(3)[(i * 17 + 5) % vis] = 3.5f;
        for (int i = 0; i < 200; ++i) row(3)[(i * 53 + 11) % vis] = 5.0f + 0.01f * static_cast<float>(i);
        // q=4: adversarial unsampled peak cluster (700 huge distinct values tucked in [17..716] -> Case 3 fallback)
        for (int i = 0; i < vis; ++i) row(4)[i] = -5.0f + 1e-4f * static_cast<float>(i & 1023);
        for (int i = 0; i < 700; ++i) row(4)[17 + i] = 100.0f + 0.001f * static_cast<float>(i);
        // q=5: adversarial gt_cnt > 2048 (3500 huge distinct values -> Case 3 fallback)
        for (int i = 0; i < vis; ++i) row(5)[i] = -2.0f;
        for (int i = 0; i < 3500; ++i) row(5)[i * 7] = 50.0f + 0.001f * static_cast<float>(i);
        // q=6: NaN + -0.0f + +0.0f + -inf + +inf mix
        for (int i = 0; i < vis; ++i) {
            const int r = i & 7;
            if (r == 0) row(6)[i] = std::numeric_limits<float>::quiet_NaN();
            else if (r == 1) row(6)[i] = -0.0f;
            else if (r == 2) row(6)[i] = 0.0f;
            else if (r == 3) row(6)[i] = -std::numeric_limits<float>::infinity();
            else row(6)[i] = udist(rng) * 0.5f;
        }
        row(6)[13] = std::numeric_limits<float>::infinity();
        row(6)[vis - 17] = std::numeric_limits<float>::infinity();
        // q=7: strictly ascending
        for (int i = 0; i < vis; ++i) row(7)[i] = static_cast<float>(i);
        // q=8: strictly descending
        for (int i = 0; i < vis; ++i) row(8)[i] = static_cast<float>(vis - 1 - i);

        DevBuf<float> d_lg(h_logits.size());
        DevBuf<int32_t> d_vis(kQ), d_sel(static_cast<size_t>(kQ) * kQsaTopKBlocks);
        d_lg.upload(h_logits, stream);
        d_vis.upload(std::vector<int32_t>(kQ, vis), stream);

        QsaIndexParams ip{};
        ip.logits_workspace = d_lg.ptr;
        ip.visible_blocks = d_vis.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = kQ;
        ip.logits_stride = stride;
        ip.max_visible_blocks = vis;

        qsa_topk512(ip, stream);
        const auto got = d_sel.download(stream);

        for (int q = 0; q < kQ; ++q) {
            std::vector<int32_t> ref(kQsaTopKBlocks);
            topk512_select_cpu(vis, row(q), ref.data());
            std::sort(ref.begin(), ref.end());
            std::vector<int32_t> gq(got.begin() + q * kQsaTopKBlocks,
                                    got.begin() + (q + 1) * kQsaTopKBlocks);
            expect(gq == ref, "topk512_large canonical ascending exact match vis=" +
                                  std::to_string(vis) + " q=" + std::to_string(q));
        }

        // 20x alternating overwrite CUDA Graph test on vis=131072 (verifies 0 .CONSTANT & 100% det).
        if (vis == 131072) {
            std::vector<float> h_alt(h_logits.size());
            for (int q = 0; q < kQ; ++q) {
                for (int i = 0; i < vis; ++i) {
                    h_alt[static_cast<size_t>(q) * stride + i] =
                        row(q)[vis - 1 - i] + 0.125f * static_cast<float>((q + 1));
                }
            }
            d_lg.upload(h_alt, stream);
            qsa_topk512(ip, stream);
            const auto got_alt = d_sel.download(stream);
            expect(got != got_alt, "topk512 vis=131072 alt patterns must differ");

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_OK(cudaStreamSynchronize(stream));
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            qsa_topk512(ip, stream);
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            int bad = 0;
            for (int it = 0; it < 20; ++it) {
                const bool is_a = (it & 1) == 0;
                d_lg.upload(is_a ? h_logits : h_alt, stream);
                CUDA_OK(cudaGraphLaunch(exec, stream));
                if (d_sel.download(stream) != (is_a ? got : got_alt)) ++bad;
            }
            expect(bad == 0, "topk512 vis=131072 20x overwrite graph bad=" + std::to_string(bad));
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
    }
    std::cout << "[PASS] gpu_qsa_topk512_sampled_pivot_32k_128k_adversarial_and_graph\n";
}

void test_qsa_topk512_periodic_hightie_and_edge_parity(cudaStream_t stream) {
    // Regression tests for anti-aliased 32-bit exact sampled-pivot Top-512:
    // Covers periodic 16/64/256/1024-level distributions with non-zero low-10 mantissa bits,
    // constant non-zero (3.1415927f), narrow Gaussian (low-12-bit variance), late sparse/dense
    // ties (Case 2 SMEM eq_idx capture + eq_first_chunk scan), subnormal near-zero non-FTZ
    // comparisons, 99.5% NaN (piv == 0u fallback), and unsampled gt_cnt > 2048 mid-sweep bailout.
    std::mt19937 rng(25051202);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    for (const int vis : {32768, 131072}) {
        constexpr int kQ = 12;
        const int stride = vis;
        std::vector<float> h_logits(static_cast<size_t>(kQ) * stride, 0.0f);
        auto row = [&](int q) -> float* { return h_logits.data() + static_cast<size_t>(q) * stride; };

        // q=0: 16 repeated levels with non-zero low 10 mantissa bits
        for (int i = 0; i < vis; ++i) row(0)[i] = 1.1234567f + 0.31415926f * static_cast<float>(i & 15);
        // q=1: 64 repeated levels (vis=131072 -> eq_cnt=2048 -> Case 2 SMEM 2048-sort)
        for (int i = 0; i < vis; ++i) row(1)[i] = 0.7777777f + 0.1357913f * static_cast<float>(i & 63);
        // q=2: 256 repeated levels
        for (int i = 0; i < vis; ++i) row(2)[i] = 0.3333333f + 0.0713171f * static_cast<float>(i & 255);
        // q=3: 1024-block periodic (matches q4_bench --mode incremental synthetic prompt)
        for (int i = 0; i < vis; ++i) {
            row(3)[i] = 0.5f + 0.0137f * static_cast<float>(((i & 1023) * 131) & 1023);
        }
        // q=4: constant non-zero with non-zero low 10 mantissa bits (pi)
        for (int i = 0; i < vis; ++i) row(4)[i] = 3.1415927f;
        // q=5: narrow Gaussian around 1.0f (all values differ only in bottom ~12 mantissa bits)
        for (int i = 0; i < vis; ++i) row(5)[i] = 1.0f + 1e-4f * ndist(rng);
        // q=6: plateau 20% at 3.1415927f + 200 distinct high spikes
        for (int i = 0; i < vis; ++i) {
            row(6)[i] = (i % 5 == 0) ? 3.1415927f : (-1.0f + 0.001f * static_cast<float>(i & 1023));
        }
        for (int k = 0; k < 200; ++k) row(6)[(k * 53 + 11) % vis] = 5.0f + 0.01f * static_cast<float>(k);
        // q=7: late sparse ties (300 high + 600 tied at 2.7182818f ALL in last 2000 elements)
        for (int i = 0; i < vis; ++i) row(7)[i] = -5.0f;
        for (int i = 0; i < 600; ++i) row(7)[vis - 2000 + i * 3] = 2.7182818f;
        for (int i = 0; i < 300; ++i) row(7)[i * 19 + 3] = 9.0f + 0.001f * static_cast<float>(i);
        // q=8: late dense ties (250 high + 4500 tied at 2.7182818f ALL in last 5000 elements -> eq_first_chunk)
        for (int i = 0; i < vis; ++i) row(8)[i] = -5.0f;
        for (int i = 0; i < 4500; ++i) row(8)[vis - 4500 + i] = 2.7182818f;
        for (int i = 0; i < 250; ++i) row(8)[i * 23 + 7] = 9.0f + 0.001f * static_cast<float>(i);
        // q=9: subnormal near-zero non-FTZ check (-1e-40f, -0.0f, +0.0f, +1e-40f, +2e-40f)
        for (int i = 0; i < vis; ++i) {
            const int r = i & 7;
            if (r == 0) row(9)[i] = -1e-40f;
            else if (r == 1) row(9)[i] = -0.0f;
            else if (r == 2) row(9)[i] = +0.0f;
            else row(9)[i] = -1.0f;
        }
        for (int k = 0; k < 300; ++k) row(9)[k * 37 + 5] = +1e-40f;
        for (int k = 0; k < 100; ++k) row(9)[k * 71 + 9] = +2e-40f;
        // q=10: 99.5% NaN + 600 finite values (exercises piv == 0u -> Case 3 fallback)
        for (int i = 0; i < vis; ++i) {
            row(10)[i] = (i % (vis / 600) == 5)
                ? (1.0f + 0.01f * static_cast<float>(i & 255))
                : std::numeric_limits<float>::quiet_NaN();
        }
        // q=11: adversarial unsampled gt_cnt > 2048 overflow (2600 high spikes placed OUTSIDE sample_base)
        for (int i = 0; i < vis; ++i) row(11)[i] = -10.0f + 1e-5f * static_cast<float>(i & 1023);
        {
            const bool half_sample = (vis <= 65536);
            const int n8 = vis >> 3;
            const int n_thr = half_sample ? 256 : 512;
            std::vector<uint8_t> sampled(static_cast<size_t>(vis), 0);
            for (int t = 0; t < n_thr; ++t) {
                const int b_lo = half_sample ? static_cast<int>((static_cast<int64_t>(t) * n8) >> 8)
                                             : static_cast<int>((static_cast<int64_t>(t) * n8) >> 9);
                const int b_hi = half_sample ? static_cast<int>((static_cast<int64_t>(t + 1) * n8) >> 8)
                                             : static_cast<int>((static_cast<int64_t>(t + 1) * n8) >> 9);
                const int span = b_hi - b_lo;
                const uint32_t h = static_cast<uint32_t>(t) * 2654435761u;
                const int off = (span > 1)
                    ? static_cast<int>((static_cast<uint64_t>(h) * static_cast<uint32_t>(span)) >> 32)
                    : 0;
                const int sb = (b_lo + off) * 8;
                for (int k = 0; k < 8 && sb + k < vis; ++k) sampled[sb + k] = 1;
            }
            int placed = 0;
            for (int i = 0; i < vis && placed < 2600; i += 9) {
                if (!sampled[i]) {
                    row(11)[i] = 100.0f + 0.001f * static_cast<float>(placed);
                    ++placed;
                }
            }
        }

        DevBuf<float> d_lg(h_logits.size());
        DevBuf<int32_t> d_vis(kQ), d_sel(static_cast<size_t>(kQ) * kQsaTopKBlocks);
        d_lg.upload(h_logits, stream);
        d_vis.upload(std::vector<int32_t>(kQ, vis), stream);

        QsaIndexParams ip{};
        ip.logits_workspace = d_lg.ptr;
        ip.visible_blocks = d_vis.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = kQ;
        ip.logits_stride = stride;
        ip.max_visible_blocks = vis;

        qsa_topk512(ip, stream);
        const auto got = d_sel.download(stream);

        for (int q = 0; q < kQ; ++q) {
            std::vector<int32_t> ref(kQsaTopKBlocks);
            topk512_select_cpu(vis, row(q), ref.data());
            std::sort(ref.begin(), ref.end());
            std::vector<int32_t> gq(got.begin() + q * kQsaTopKBlocks,
                                    got.begin() + (q + 1) * kQsaTopKBlocks);
            expect(gq == ref, "topk512_large periodic/hightie/edge exact match vis=" +
                                  std::to_string(vis) + " q=" + std::to_string(q));
        }
    }
    std::cout << "[PASS] gpu_qsa_topk512_periodic_hightie_subnormal_nan_and_overflow_32k_128k\n";
}

// 2Q-B, adaptive 4Q, and 32Q index scorer coverage:
//  1) 128T 2Q-B 3-bucket [3|1|2] partition, warp-uniform tile_qmask skip, |sf|>=4.0 slow scale,
//     unaligned selected_blocks pointer, 0-block tail-only query, determinism, and 10x CUDA Graph.
//  2) Adaptive 4Q concurrent s_all4_same==1 (4Q-shared) + s_all4_same==0 (Dual-2Q bar.sync 1/2, 128)
//     with asymmetric half-CTA tile counts (diff=0 vs 100% disjoint u=1024), s_preloaded==0, and 10x Graph.
//  3) qsa_index_score_32q_kernel QMMA-aligned SMEM (SHFL.BFLY 16) across 2 page boundaries (vis=1100)
//     with M=67 non-multiple-of-32 + varying warp visibilities (max_diff == 0).
void test_qsa_w2_prefill_2qb_adaptive4q_and_index32q(cudaStream_t stream) {
    std::mt19937 rng(20260202);
    std::normal_distribution<float> dist(0.0f, 0.30f);

    // 2 physical pages of NVFP4 KV cache (< 2.5 MiB) mixing |sf| < 4.0 fast path & |sf| >= 4.0 slow path.
    constexpr int kNumPages = 2;
    constexpr int kMaxPages = 2;
    std::vector<uint8_t> h_kv(static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes, 0);
    for (int pp = 0; pp < kNumPages; ++pp) {
        for (int blk = 0; blk < kQsaBlocksPerPage; ++blk) {
            const bool keep = (blk < 64) || (blk >= 256 && blk < 288) ||
                              (blk >= 500 && blk < kQsaBlocksPerPage);
            if (!keep) continue;
            for (int r = 0; r < kQsaCompressRatio; ++r) {
                for (int kvh = 0; kvh < kQsaNumKVHeads; ++kvh) {
                    uint8_t* entry = h_kv.data() +
                        (static_cast<size_t>(pp) * kQsaPageSize + blk * kQsaCompressRatio + r) *
                            kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                        static_cast<size_t>(kvh) * kQsaNvfp4EntryBytes;
                    // Mix small scales (<4.0) and large scales (>=4.0) to hit BOTH fast & slow NVFP4 dequant!
                    const bool big_scale = ((blk + r + kvh) % 5 == 0);
                    const float base_s = big_scale ? 6.0f : 0.25f;
                    for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                        const float ks = base_s + (big_scale ? 2.0f : 0.125f) * static_cast<float>((pp + blk + g) & 3);
                        const float vs = (big_scale ? -5.0f : 0.25f) + 0.125f * static_cast<float>((pp + blk + r + g) & 3);
                        entry[kQsaNvfp4DataBytes + g] = f32_to_e4m3fn(ks);
                        entry[kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + g] = f32_to_e4m3fn(vs);
                        for (int b = 0; b < 8; ++b) {
                            const uint8_t lo = static_cast<uint8_t>((pp * 5 + blk * 7 + r * 3 + g + b) & 0x0F);
                            const uint8_t hi = static_cast<uint8_t>((pp * 3 + blk * 5 + r * 7 + g * 3 + b) & 0x0F);
                            entry[g * 8 + b] = static_cast<uint8_t>(lo | (hi << 4));
                            entry[kQsaNvfp4HalfBytes + g * 8 + b] = static_cast<uint8_t>(hi | (lo << 4));
                        }
                    }
                }
            }
        }
    }
    DevBuf<uint8_t> d_kv(h_kv.size());
    d_kv.upload(h_kv, stream);
    const std::vector<int32_t> h_bt = {1, 0, 0, 1};
    DevBuf<int32_t> d_bt(h_bt.size());
    d_bt.upload(h_bt, stream);

    // 1. 2Q-B (128T) 3-bucket [3|1|2] + warp-skip + slow-scale + unaligned sel + 0-block tail + graph.
    {
        constexpr int kM = 9;
        std::vector<uint16_t> h_qa(static_cast<size_t>(kM) * kQsaOProjWidth);
        std::vector<uint16_t> h_qb(static_cast<size_t>(kM) * kQsaOProjWidth);
        std::vector<uint16_t> h_g(static_cast<size_t>(kM) * kQsaOProjWidth);
        for (size_t i = 0; i < h_qa.size(); ++i) {
            h_qa[i] = f32_to_bf16_bits(dist(rng));
            h_qb[i] = f32_to_bf16_bits(dist(rng) - 0.35f);
            h_g[i] = f32_to_bf16_bits(dist(rng) * 1.25f);
        }
        const std::vector<int32_t> h_seq = {0, 0, 0, 0, 0, 0, 1, 1, 1};
        std::vector<int32_t> h_pos = {
            1024 * 4 + 1,                      // q0: 100% disjoint sorted blocks {0..511}, tail=2
            1024 * 4 + 2,                      // q1: 100% disjoint sorted blocks {512..1023}, tail=3
            517 * 4 + 0,                       // q2: mixed 3-bucket non-mult-of-4 (b3=507, b1=5, b2=5)
            517 * 4 + 3,                       // q3: mixed 3-bucket non-mult-of-4
            2,                                 // q4: chosen=0, tail=3 (0 compressed blocks!)
            (kQsaBlocksPerPage + 8) * 4 + 0,   // q5: chosen=512 cross-528, tail=1
            24 * 4 + 1,                        // q6: unaligned sel ptr test
            24 * 4 + 2,                        // q7: unaligned sel ptr test
            18 * 4 + 3                         // q8: unpaired odd CTA tail
        };
        // +1 leading int32 padding so d_sel.ptr + 1 is intentionally NOT 32B-aligned!
        std::vector<int32_t> h_sel_pad(1 + static_cast<size_t>(kM) * kQsaTopKBlocks, 0);
        int32_t* h_sel = h_sel_pad.data() + 1;
        // Pair 0 (q0, q1): 100% disjoint sorted blocks -> 0 shared, pure warp-skip on BOTH warps!
        for (int i = 0; i < kQsaTopKBlocks; ++i) {
            h_sel[0 * kQsaTopKBlocks + i] = i;
            h_sel[1 * kQsaTopKBlocks + i] = kQsaTopKBlocks + i;
        }
        // Pair 1 (q2, q3): 3-bucket sizes: bucket3=507 (not mult of 4!), bucket1=5, bucket2=5.
        for (int i = 0; i < 507; ++i) {
            h_sel[2 * kQsaTopKBlocks + i] = i;
            h_sel[3 * kQsaTopKBlocks + i] = i;
        }
        for (int i = 0; i < 5; ++i) {
            h_sel[2 * kQsaTopKBlocks + 507 + i] = 507 + i;
            h_sel[3 * kQsaTopKBlocks + 507 + i] = 512 + i;
        }
        // Pair 2 (q4=0 blocks tail=3, q5=512 cross-528)
        for (int i = 0; i < 504; ++i) h_sel[5 * kQsaTopKBlocks + i] = i;
        for (int i = 504; i < 512; ++i) h_sel[5 * kQsaTopKBlocks + i] = kQsaBlocksPerPage + (i - 504);
        // Pair 3 (q6, q7): 24 blocks, unaligned sel pointer
        for (int i = 0; i < 24; ++i) {
            h_sel[6 * kQsaTopKBlocks + i] = i;
            h_sel[7 * kQsaTopKBlocks + i] = i;
        }
        // Pair 4 (q8): 18 blocks unpaired tail
        for (int i = 0; i < 18; ++i) h_sel[8 * kQsaTopKBlocks + i] = i;

        DevBuf<uint16_t> d_q(h_qa.size()), d_g(h_g.size()), d_o(h_qa.size());
        DevBuf<int32_t> d_sel_pad(h_sel_pad.size()), d_seq(kM), d_pos(kM);
        d_q.upload(h_qa, stream);
        d_g.upload(h_g, stream);
        d_sel_pad.upload(h_sel_pad, stream);
        d_seq.upload(h_seq, stream);
        d_pos.upload(h_pos, stream);

        QsaAttnParams ap{};
        ap.q = d_q.ptr; ap.gate = d_g.ptr; ap.main_kv_cache = d_kv.ptr;
        ap.selected_blocks = d_sel_pad.ptr + 1;  // intentionally unaligned (mod 32 == 4)
        ap.block_table = d_bt.ptr; ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_o.ptr;
        ap.num_queries = kM; ap.num_seqs = 2; ap.num_pages = kNumPages;
        ap.max_pages = kMaxPages; ap.split_k = 1; ap.sm_scale = kQsaAttnScale;

        qsa_sparse_attn_prefill(ap, stream);
        const auto got_a = d_o.download(stream);
        for (int r = 0; r < 3; ++r) {
            CUDA_OK(cudaMemsetAsync(d_o.ptr, 0xA5, d_o.count * sizeof(uint16_t), stream));
            qsa_sparse_attn_prefill(ap, stream);
            expect(d_o.download(stream) == got_a, "w2 2Q-B determinism rep=" + std::to_string(r));
        }
        for (int q = 0; q < kM; ++q) {
            std::vector<float> qf(kQsaOProjWidth), gf(kQsaOProjWidth), of(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) {
                qf[i] = bf16_bits_to_f32(h_qa[static_cast<size_t>(q) * kQsaOProjWidth + i]);
                gf[i] = bf16_bits_to_f32(h_g[static_cast<size_t>(q) * kQsaOProjWidth + i]);
            }
            sparse_attn_cpu(h_pos[q], qf.data(), gf.data(), h_kv.data(), kNumPages,
                            h_bt.data() + static_cast<size_t>(h_seq[q]) * kMaxPages, kMaxPages,
                            h_sel + static_cast<size_t>(q) * kQsaTopKBlocks, of.data());
            std::vector<uint16_t> ref(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) ref[i] = f32_to_bf16_bits(of[i]);
            std::vector<uint16_t> got_q(
                got_a.begin() + static_cast<ptrdiff_t>(q) * kQsaOProjWidth,
                got_a.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaOProjWidth);
            check_bf16_match(got_q, ref, "w2_2qb q=" + std::to_string(q) + " vs cpu", 2, 0.05f);
        }

        // 10x alternating overwrite CUDA Graph check.
        d_q.upload(h_qb, stream);
        qsa_sparse_attn_prefill(ap, stream);
        const auto got_b = d_o.download(stream);
        expect(got_a != got_b, "w2 2Q-B graph patterns must differ");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_sparse_attn_prefill(ap, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        int bad = 0;
        for (int iter = 0; iter < 10; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_q.upload(is_a ? h_qa : h_qb, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_o.download(stream) != (is_a ? got_a : got_b)) ++bad;
        }
        expect(bad == 0, "w2 2Q-B overwrite graph bad=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_w2_2qb_3bucket_warpskip_slowscale_unaligned_and_graph (M=9, 10x graph)\n";
    }

    // 2. Adaptive 4Q concurrent s_all4_same==1 (4Q-shared) + s_all4_same==0 (Dual-2Q bar.sync 1/2, 128).
    {
        constexpr int kM = 608;
        std::vector<uint16_t> h_qa(static_cast<size_t>(kM) * kQsaOProjWidth);
        std::vector<uint16_t> h_qb(static_cast<size_t>(kM) * kQsaOProjWidth);
        for (size_t i = 0; i < h_qa.size(); ++i) {
            h_qa[i] = f32_to_bf16_bits(dist(rng));
            h_qb[i] = f32_to_bf16_bits(dist(rng) + 0.3f);
        }
        std::vector<int32_t> h_seq(kM, 0);
        std::vector<int32_t> h_pos(kM, 12 * 4 + 1);
        std::vector<int32_t> h_sel(static_cast<size_t>(kM) * kQsaTopKBlocks, 0);
        for (int q = 0; q < kM; ++q) {
            for (int i = 0; i < 12; ++i) h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = i;
        }
        // CTA 0 (q=0..3): s_all4_same == 1, chosen=512 cross-528, tails={0,1,2,3} (4Q-shared fast path!).
        for (int k = 0; k < 4; ++k) {
            h_pos[k] = (kQsaBlocksPerPage + 8) * 4 - 1 + k;
            for (int i = 0; i < 504; ++i) h_sel[static_cast<size_t>(k) * kQsaTopKBlocks + i] = i;
            for (int i = 504; i < 512; ++i)
                h_sel[static_cast<size_t>(k) * kQsaTopKBlocks + i] = kQsaBlocksPerPage + (i - 504);
        }
        // CTA 1 (q=4..7): s_all4_same == 0 with s_preloaded == 1:
        //   Half 0 (q4, q5): identical 512 blocks (u=512 -> 128 tiles, exits early!)
        //   Half 1 (q6, q7): 100% disjoint 512 blocks each (u=1024 -> 256 tiles, runs 2x longer!)
        for (int k = 0; k < 4; ++k) h_pos[4 + k] = 1024 * 4 - 1 + k;
        for (int i = 0; i < kQsaTopKBlocks; ++i) {
            h_sel[4 * kQsaTopKBlocks + i] = i;
            h_sel[5 * kQsaTopKBlocks + i] = i;
            h_sel[6 * kQsaTopKBlocks + i] = i;
            h_sel[7 * kQsaTopKBlocks + i] = kQsaTopKBlocks + i;
        }
        // CTA 2 (q=8..11): s_all4_same == 0 with s_preloaded == 0 (distinct chosens {12, 20, 32, 48}).
        const int c2_vis[4] = {12, 20, 32, 48};
        for (int k = 0; k < 4; ++k) {
            h_pos[8 + k] = c2_vis[k] * 4 + k;
            for (int i = 0; i < c2_vis[k]; ++i) h_sel[static_cast<size_t>(8 + k) * kQsaTopKBlocks + i] = i;
        }

        DevBuf<uint16_t> d_q(h_qa.size()), d_o(h_qa.size());
        DevBuf<int32_t> d_sel(h_sel.size()), d_seq(kM), d_pos(kM);
        d_q.upload(h_qa, stream);
        d_sel.upload(h_sel, stream);
        d_seq.upload(h_seq, stream);
        d_pos.upload(h_pos, stream);

        QsaAttnParams ap{};
        ap.q = d_q.ptr; ap.gate = d_q.ptr; ap.main_kv_cache = d_kv.ptr;
        ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
        ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_o.ptr;
        ap.num_queries = kM; ap.num_seqs = 2; ap.num_pages = kNumPages;
        ap.max_pages = kMaxPages; ap.split_k = 1; ap.sm_scale = kQsaAttnScale;

        qsa_sparse_attn_prefill(ap, stream);
        const auto got_a = d_o.download(stream);
        for (int r = 0; r < 3; ++r) {
            CUDA_OK(cudaMemsetAsync(d_o.ptr, 0x5A, d_o.count * sizeof(uint16_t), stream));
            qsa_sparse_attn_prefill(ap, stream);
            expect(d_o.download(stream) == got_a, "w2 adaptive 4Q determinism rep=" + std::to_string(r));
        }
        for (int q = 0; q < 12; ++q) {
            std::vector<float> qf(kQsaOProjWidth), of(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) {
                qf[i] = bf16_bits_to_f32(h_qa[static_cast<size_t>(q) * kQsaOProjWidth + i]);
            }
            sparse_attn_cpu(h_pos[q], qf.data(), qf.data(), h_kv.data(), kNumPages,
                            h_bt.data() + static_cast<size_t>(h_seq[q]) * kMaxPages, kMaxPages,
                            h_sel.data() + static_cast<size_t>(q) * kQsaTopKBlocks, of.data());
            std::vector<uint16_t> ref(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) ref[i] = f32_to_bf16_bits(of[i]);
            std::vector<uint16_t> got_q(
                got_a.begin() + static_cast<ptrdiff_t>(q) * kQsaOProjWidth,
                got_a.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaOProjWidth);
            check_bf16_match(got_q, ref, "w2_adaptive_4q q=" + std::to_string(q) + " vs cpu", 2, 0.05f);
        }

        d_q.upload(h_qb, stream);
        qsa_sparse_attn_prefill(ap, stream);
        const auto got_b = d_o.download(stream);
        expect(got_a != got_b, "w2 adaptive 4Q graph patterns must differ");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_sparse_attn_prefill(ap, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        int bad = 0;
        for (int iter = 0; iter < 10; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_q.upload(is_a ? h_qa : h_qb, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_o.download(stream) != (is_a ? got_a : got_b)) ++bad;
        }
        expect(bad == 0, "w2 adaptive 4Q overwrite graph bad=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_w2_adaptive4q_shared_and_dual2q_barsync_asymmetric_graph (M=608, 10x graph)\n";
    }

    // 3. qsa_index_score_32q_kernel QMMA-aligned SMEM (SHFL.BFLY 16) across 2 page boundaries (vis=1100).
    {
        constexpr int kQ = 67;  // 3 X-CTAs (non-mult-of-32)
        constexpr int kPages = 3;
        constexpr int kMaxVis = 1100;  // > 2 * 528 = 1056 -> crosses TWO 528-block page boundaries!
        std::vector<uint8_t> h_ik(static_cast<size_t>(kPages) * kQsaBlocksPerPage * kQsaIndexDim);
        std::vector<uint8_t> h_iq(static_cast<size_t>(kQ) * kQsaIndexHeads * kQsaIndexDim);
        std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
        for (auto& b : h_ik) b = f32_to_e4m3fn(fdist(rng));
        for (auto& b : h_iq) b = f32_to_e4m3fn(fdist(rng));
        const std::vector<int32_t> h_bt3 = {2, 0, 1};
        const std::vector<int32_t> h_seq3(kQ, 0);
        const int vis_cycle[8] = {513, 528, 529, 544, 1055, 1056, 1057, 1100};
        std::vector<int32_t> h_vis3(kQ);
        for (int q = 0; q < kQ; ++q) h_vis3[q] = vis_cycle[q & 7];

        DevBuf<uint8_t> d_ik(h_ik.size()), d_iq(h_iq.size());
        DevBuf<int32_t> d_bt3(h_bt3.size()), d_seq3(kQ), d_vis3(kQ);
        DevBuf<float> d_lg(static_cast<size_t>(kQ) * kMaxVis);
        d_ik.upload(h_ik, stream);
        d_iq.upload(h_iq, stream);
        d_bt3.upload(h_bt3, stream);
        d_seq3.upload(h_seq3, stream);
        d_vis3.upload(h_vis3, stream);
        CUDA_OK(cudaMemsetAsync(d_lg.ptr, 0, d_lg.count * sizeof(float), stream));

        QsaIndexParams ip{};
        ip.iq = d_iq.ptr; ip.index_k_cache = d_ik.ptr;
        ip.block_table = d_bt3.ptr; ip.seq_ids = d_seq3.ptr; ip.visible_blocks = d_vis3.ptr;
        ip.logits_workspace = d_lg.ptr;
        ip.num_queries = kQ; ip.num_seqs = 1; ip.num_pages = kPages;
        ip.max_pages = kPages; ip.max_visible_blocks = kMaxVis; ip.logits_stride = kMaxVis;

        qsa_index_score(ip, stream);
        const auto got = d_lg.download(stream);

        std::vector<uint8_t> k_logical(static_cast<size_t>(kMaxVis) * kQsaIndexDim);
        for (int b = 0; b < kMaxVis; ++b) {
            const int pp = h_bt3[b / kQsaBlocksPerPage];
            const int po = b % kQsaBlocksPerPage;
            std::copy_n(h_ik.data() + (static_cast<size_t>(pp) * kQsaBlocksPerPage + po) * kQsaIndexDim,
                        kQsaIndexDim, k_logical.data() + static_cast<size_t>(b) * kQsaIndexDim);
        }
        int bad = 0;
        float max_diff = 0.0f;
        for (int q = 0; q < kQ; ++q) {
            const int vis = h_vis3[q];
            std::vector<float> ref(vis);
            index_scores_cpu(vis, h_iq.data() + static_cast<size_t>(q) * kQsaIndexHeads * kQsaIndexDim,
                             k_logical.data(), ref.data());
            for (int b = 0; b < vis; ++b) {
                const float d = std::fabs(got[static_cast<size_t>(q) * kMaxVis + b] - ref[b]);
                max_diff = std::max(max_diff, d);
                if (d > 0.5f && d > 0.02f * std::fabs(ref[b])) ++bad;
            }
        }
        expect(bad == 0, "w2 index_score_32q 3-page QMMA-SMEM parity bad=" +
                             std::to_string(bad) + " max_diff=" + std::to_string(max_diff));
        std::cout << "[PASS] gpu_qsa_w2_index_score_32q_qmma_smem_3page_parity (M=67, vis=1100, max_diff="
                  << max_diff << ")\n";
    }
}

void test_qsa_p29_4q_union_and_topk512_512k_parity(cudaStream_t stream) {
    std::mt19937 rng(20261229);

    // 1. Adaptive 3-way 4Q prefill (diff=0 shared, diff=8/64/128 8-bucket 4Q-Union with all 15 masks,
    //    diff=160 1-warp fast-reject -> Dual-2Q, and exact running>kMax4QUnion fallback -> Dual-2Q)
    //    + CPU differential check + 3x determinism + 10x overwrite CUDA Graph.
    {
        constexpr int kM = 608;
        constexpr int kNumPages = 3;  // 3 * 528 = 1584 blocks
        constexpr int kMaxPages = 3;
        constexpr int kTotalBlocks = kNumPages * kQsaBlocksPerPage;
        std::vector<uint8_t> h_kv(static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = static_cast<uint8_t>(byte_dist(rng));
        // Keep scales realistic normal values (< 4.0) while sprinkling edge scales every 16th token.
        for (int p = 0; p < kNumPages; ++p) {
            for (int t = 0; t < kQsaBlocksPerPage * kQsaCompressRatio; ++t) {
                for (int h = 0; h < kQsaNumKVHeads; ++h) {
                    const size_t base = static_cast<size_t>(p) * kQsaMainKvPageBytes +
                        (static_cast<size_t>(t) * kQsaNumKVHeads + h) * kQsaNvfp4EntryBytes;
                    const uint8_t sc = ((t & 15) == 0) ? 0x50 : 0x34;
                    for (int g = 0; g < 16; ++g) {
                        h_kv[base + kQsaNvfp4DataBytes + g] = sc;
                        h_kv[base + kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + g] = sc;
                    }
                }
            }
        }
        const std::vector<int32_t> h_bt = {2, 0, 1};  // Reversed 3-page table
        DevBuf<uint8_t> d_kv(h_kv.size());
        DevBuf<int32_t> d_bt(h_bt.size());
        d_kv.upload(h_kv, stream);
        d_bt.upload(h_bt, stream);

        std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);
        std::vector<uint16_t> h_qa(static_cast<size_t>(kM) * kQsaOProjWidth);
        std::vector<uint16_t> h_qb(static_cast<size_t>(kM) * kQsaOProjWidth);
        for (size_t i = 0; i < h_qa.size(); ++i) {
            h_qa[i] = f32_to_bf16_bits(qdist(rng));
            h_qb[i] = f32_to_bf16_bits(qdist(rng));
        }

        std::vector<int32_t> h_seq(kM, 0);
        std::vector<int32_t> h_pos(kM, 64 * 4 + 1);
        std::vector<int32_t> h_sel(static_cast<size_t>(kM) * kQsaTopKBlocks, 0);
        for (int q = 0; q < kM; ++q) {
            for (int i = 0; i < 64; ++i) h_sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] = i;
        }
        auto set_row = [&](int q, int pos, const std::vector<int32_t>& blks) {
            h_pos[q] = pos;
            std::copy_n(blks.begin(), kQsaTopKBlocks, h_sel.data() + static_cast<size_t>(q) * kQsaTopKBlocks);
        };
        const int full_vis_pos = (kTotalBlocks - 1) * 4;  // vis = 1583, tail = 0..3

        // CTA 0 (q=0..3): diff=0 (s_all4_same == 1, kCheckActive=false 4Q-shared path, cross-528)
        {
            std::vector<int32_t> b(kQsaTopKBlocks);
            for (int i = 0; i < kQsaTopKBlocks; ++i) b[i] = i * 2 + (i >= 256 ? 40 : 0);
            for (int k = 0; k < 4; ++k) set_row(0 + k, full_vis_pos + k, b);
        }
        // CTA 1 (q=4..7): diff=8 (u4=536, 4Q-Union with exact-index prefix hits + masks 15,1,2,4,8)
        {
            for (int k = 0; k < 4; ++k) {
                std::vector<int32_t> b(kQsaTopKBlocks);
                for (int i = 0; i < 504; ++i) b[i] = i * 2;
                for (int i = 504; i < 512; ++i) b[i] = 1020 + k * 10 + (i - 504);
                set_row(4 + k, full_vis_pos + ((k + 1) & 3), b);
            }
        }
        // CTA 2 (q=8..11): diff=64 with ALL 15 non-zero 4-bit masks (1..15) + shifted indices!
        {
            std::vector<int32_t> lists[4];
            // 460 shared (mask=15), plus 14 distinct blocks per non-15 mask (1..14) -> 512 each?
            // Construct exact 512 sorted unique blocks per query covering all 15 non-zero masks.
            int nxt = 0;
            for (int m = 1; m <= 14; ++m) {
                for (int rep = 0; rep < 8; ++rep) {
                    const int bid = nxt++;
                    for (int k = 0; k < 4; ++k) {
                        if ((m >> k) & 1) lists[k].push_back(bid);
                    }
                }
            }
            // Each query has 7 * 8 = 56 blocks so far; add 456 common blocks (mask=15) to reach 512!
            for (int i = 0; i < 456; ++i) {
                const int bid = 200 + i * 2;
                for (int k = 0; k < 4; ++k) lists[k].push_back(bid);
            }
            for (int k = 0; k < 4; ++k) {
                expect(static_cast<int>(lists[k].size()) == kQsaTopKBlocks, "cta2 size");
                set_row(8 + k, full_vis_pos + k, lists[k]);
            }
        }
        // CTA 3 (q=12..15): diff=128 (u4=896 <= 928, 4Q-Union near upper bound)
        {
            for (int k = 0; k < 4; ++k) {
                std::vector<int32_t> b(kQsaTopKBlocks);
                for (int i = 0; i < 384; ++i) b[i] = i;
                for (int i = 384; i < 512; ++i) b[i] = 400 + (i - 384) * 4 + k;
                set_row(12 + k, full_vis_pos + k, b);
            }
        }
        // CTA 4 (q=16..19): diff=160 (u4=992 > 928, 1-warp 32-sample fast-reject -> Dual-2Q)
        {
            for (int k = 0; k < 4; ++k) {
                std::vector<int32_t> b(kQsaTopKBlocks);
                for (int i = 0; i < 352; ++i) b[i] = i;
                for (int i = 352; i < 512; ++i) b[i] = 400 + (i - 352) * 4 + k;
                set_row(16 + k, full_vis_pos + k, b);
            }
        }
        // CTA 5 (q=20..23): u4 > 928 where j%16==0 matches across all 4 queries (su=32 <= 59),
        //                   so 1-warp screen passes and exact `running > kMax4QUnion` triggers Dual-2Q!
        {
            for (int k = 0; k < 4; ++k) {
                std::vector<int32_t> b2(kQsaTopKBlocks);
                // 17 chunks of 11 distinct * 3 = 561 extra -> u4 = 1073 > 928, strictly ascending!
                for (int i = 0; i < kQsaTopKBlocks; ++i) {
                    const int blk16 = i >> 4;
                    const int r = i & 15;
                    const int base = blk16 * 48;
                    if (r == 0 || i < 240) {
                        b2[i] = base + r * 3;
                    } else if (r <= 11) {
                        b2[i] = base + 1 + (r - 1) * 4 + k;
                    } else {
                        b2[i] = base + 44 + (r - 12);
                    }
                }
                set_row(20 + k, full_vis_pos + k, b2);
            }
        }

        DevBuf<uint16_t> d_q(h_qa.size()), d_o(h_qa.size());
        DevBuf<int32_t> d_sel(h_sel.size()), d_seq(kM), d_pos(kM);
        d_q.upload(h_qa, stream);
        d_sel.upload(h_sel, stream);
        d_seq.upload(h_seq, stream);
        d_pos.upload(h_pos, stream);

        QsaAttnParams ap{};
        ap.q = d_q.ptr; ap.gate = d_q.ptr; ap.main_kv_cache = d_kv.ptr;
        ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
        ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_o.ptr;
        ap.num_queries = kM; ap.num_seqs = 1; ap.num_pages = kNumPages;
        ap.max_pages = kMaxPages; ap.split_k = 1; ap.sm_scale = kQsaAttnScale;

        qsa_sparse_attn_prefill(ap, stream);
        const auto got_a = d_o.download(stream);
        for (int r = 0; r < 3; ++r) {
            CUDA_OK(cudaMemsetAsync(d_o.ptr, 0xA5, d_o.count * sizeof(uint16_t), stream));
            qsa_sparse_attn_prefill(ap, stream);
            expect(d_o.download(stream) == got_a, "p29 4q-union det rep=" + std::to_string(r));
        }
        for (int q = 0; q < 24; ++q) {
            std::vector<float> qf(kQsaOProjWidth), of(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) {
                qf[i] = bf16_bits_to_f32(h_qa[static_cast<size_t>(q) * kQsaOProjWidth + i]);
            }
            sparse_attn_cpu(h_pos[q], qf.data(), qf.data(), h_kv.data(), kNumPages,
                            h_bt.data(), kMaxPages,
                            h_sel.data() + static_cast<size_t>(q) * kQsaTopKBlocks, of.data());
            std::vector<uint16_t> ref(kQsaOProjWidth);
            for (int i = 0; i < kQsaOProjWidth; ++i) ref[i] = f32_to_bf16_bits(of[i]);
            std::vector<uint16_t> got_q(
                got_a.begin() + static_cast<ptrdiff_t>(q) * kQsaOProjWidth,
                got_a.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaOProjWidth);
            check_bf16_match(got_q, ref, "p29_4q_union q=" + std::to_string(q) + " vs cpu", 2, 0.05f);
        }

        d_q.upload(h_qb, stream);
        qsa_sparse_attn_prefill(ap, stream);
        const auto got_b = d_o.download(stream);
        expect(got_a != got_b, "p29 4q-union graph patterns must differ");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_sparse_attn_prefill(ap, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        int bad = 0;
        for (int iter = 0; iter < 10; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_q.upload(is_a ? h_qa : h_qb, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_o.download(stream) != (is_a ? got_a : got_b)) ++bad;
        }
        expect(bad == 0, "p29 4q-union overwrite graph bad=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_p29_4q_union_8bucket_all15masks_screen_and_fallback_graph (M=608, q0..23 vs cpu, 10x graph)\n";
    }

    // 2. qsa_topk512_large_kernel at vis=524288 (16K-sample path, kCompCap=2560, Case1/Case3 >2048 tie fallthrough,
    //    and unaligned tail vis=524283; 4 rows = only 8 MiB VRAM!).
    {
        constexpr int kQ = 4;
        constexpr int kStride = 524288;
        const int vis_arr[kQ] = {524288, 524288, 524288, 524283};
        std::vector<float> h_lg(static_cast<size_t>(kQ) * kStride, 0.0f);
        std::uniform_real_distribution<float> ud(-5.0f, 5.0f);
        auto row_ptr = [&](int q) { return h_lg.data() + static_cast<size_t>(q) * kStride; };
        // Row 0: dense uniform [-5, 5]
        for (int i = 0; i < vis_arr[0]; ++i) row_ptr(0)[i] = ud(rng);
        // Row 1: ReLU-sparse (85% zero)
        for (int i = 0; i < vis_arr[1]; ++i) {
            row_ptr(1)[i] = ((i * 7 + 3) % 20 < 3) ? (0.1f + std::fabs(ud(rng))) : 0.0f;
        }
        // Row 2: heavy plateau ties (> kEqBufCap=2048) above pivot + 100 strict top elements
        for (int i = 0; i < vis_arr[2]; ++i) row_ptr(2)[i] = -1.0f - 1e-6f * static_cast<float>(i & 1023);
        for (int i = 0; i < 2400; ++i) row_ptr(2)[i * 211 + 17] = 3.5f;  // 2400 ties at 3.5f (> 2048!)
        for (int i = 0; i < 100; ++i) row_ptr(2)[i * 5003 + 9] = 4.0f + 0.001f * static_cast<float>(i);
        // Row 3: unaligned tail vis=524283 with top elements placed inside the final partial chunk!
        for (int i = 0; i < vis_arr[3]; ++i) row_ptr(3)[i] = ud(rng);
        for (int i = 0; i < 11; ++i) row_ptr(3)[vis_arr[3] - 1 - i] = 9.0f + 0.01f * static_cast<float>(i);

        DevBuf<float> d_lg(h_lg.size());
        DevBuf<int32_t> d_vis(kQ), d_sel(static_cast<size_t>(kQ) * kQsaTopKBlocks);
        d_lg.upload(h_lg, stream);
        d_vis.upload(std::vector<int32_t>(vis_arr, vis_arr + kQ), stream);

        QsaIndexParams ip{};
        ip.logits_workspace = d_lg.ptr;
        ip.visible_blocks = d_vis.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = kQ;
        ip.logits_stride = kStride;
        ip.max_visible_blocks = kStride;

        qsa_topk512(ip, stream);
        const auto got0 = d_sel.download(stream);
        CUDA_OK(cudaMemsetAsync(d_sel.ptr, 0xFF, d_sel.count * sizeof(int32_t), stream));
        qsa_topk512(ip, stream);
        const auto got1 = d_sel.download(stream);
        expect(got0 == got1, "p29 topk512 512k determinism");

        for (int q = 0; q < kQ; ++q) {
            std::vector<int32_t> ref(kQsaTopKBlocks);
            topk512_select_cpu(vis_arr[q], row_ptr(q), ref.data());
            std::sort(ref.begin(), ref.end());
            std::vector<int32_t> got_q(
                got0.begin() + static_cast<ptrdiff_t>(q) * kQsaTopKBlocks,
                got0.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaTopKBlocks);
            expect(got_q == ref, "p29 topk512 512k exact canonical match q=" + std::to_string(q));
        }
        std::cout << "[PASS] gpu_qsa_p29_topk512_512k_16ksample_heavy_ties_and_unaligned_tail (Q=4, vis=524288/524283)\n";
    }
}

void test_qsa_pdl_decode_mtp_chain_and_4q_indexer_coherence(cudaStream_t stream) {
    // Full SM120 overlapped kernel launch (PDL) chained pipeline check + 20x alternating overwrite CUDA Graph coherence:
    //   qsa_prepare -> qsa_index_score -> qsa_topk512 -> qsa_sparse_attn_decode (tc_1q -> reduce)
    // Covers:
    //   - B=1 decode (sk=94->65, dsplit<4,8>)
    //   - B=3 decode (sk=31->26, dsplit<4,2>)
    //   - B=6 decode (sk=15->15, reduce<4>)
    //   - B=2, K+1=2 (M=4, ragged 2+2 in 4q_kernel, dsplit<4,2>)
    //   - B=2, K+1=4 (M=8, same-seq 4Q in 4q_kernel, reduce<4>)
    //   - B=8, K+1=4 (M=32, 8x same-seq 4Q in 4q_kernel, sk=3->2 single-round parallel blocks, reduce<1>)
    // Uses 16 physical pages (2 disjoint reversed pages per seq, ~20 MiB VRAM) with vis=540 > 528.
    constexpr int kMaxB = 8;
    constexpr int kMaxPages = 2;
    constexpr int kNumPages = kMaxB * kMaxPages;
    constexpr int kMaxM = 32;
    constexpr int kBasePos = 2160;  // vis = 540 > 528 (crosses page boundary 0->1!)
    constexpr int kMaxPos = kBasePos + 16;
    constexpr int kLogitsStride = 560;  // 32B aligned (>= 544)

    std::mt19937 rng(20261225);
    std::normal_distribution<float> fdist(0.0f, 0.4f);

    DevBuf<uint16_t> d_rope(static_cast<size_t>(kMaxPos) * kQsaRopeDim);
    qsa_build_rope_table(d_rope.ptr, kMaxPos, stream);

    std::vector<uint16_t> h_zero_256(kQsaHeadDim, 0), h_zero_128(kQsaIndexDim, 0);
    DevBuf<uint16_t> d_qn(kQsaHeadDim), d_kn(kQsaHeadDim), d_iqn(kQsaIndexDim), d_ikn(kQsaIndexDim);
    d_qn.upload(h_zero_256, stream);
    d_kn.upload(h_zero_256, stream);
    d_iqn.upload(h_zero_128, stream);
    d_ikn.upload(h_zero_128, stream);

    // Initialize 2 pages of NVFP4 main KV (mixing fast <4.0 and slow >=4.0 scales) & FP8 index K.
    std::vector<uint8_t> h_main_kv(static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes, 0);
    for (int pp = 0; pp < kNumPages; ++pp) {
        for (int t = 0; t < kQsaPageSize; ++t) {
            for (int h = 0; h < kQsaNumKVHeads; ++h) {
                uint8_t* entry = h_main_kv.data() +
                    (static_cast<size_t>(pp) * kQsaPageSize + t) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                    static_cast<size_t>(h) * kQsaNvfp4EntryBytes;
                const bool big = ((pp + t + h) % 17 == 0);
                for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                    entry[kQsaNvfp4DataBytes + g] = f32_to_e4m3fn(big ? 5.0f : (0.25f + 0.125f * ((t + g) & 3)));
                    entry[kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + g] =
                        f32_to_e4m3fn(big ? -4.5f : (0.25f + 0.125f * ((t + g + h) & 3)));
                    for (int b = 0; b < 8; ++b) {
                        const uint8_t lo = static_cast<uint8_t>((pp * 3 + t * 5 + g * 7 + b) & 0x0F);
                        const uint8_t hi = static_cast<uint8_t>((pp * 5 + t * 3 + g * 11 + b) & 0x0F);
                        entry[g * 8 + b] = static_cast<uint8_t>(lo | (hi << 4));
                        entry[kQsaNvfp4HalfBytes + g * 8 + b] = static_cast<uint8_t>(hi | (lo << 4));
                    }
                }
            }
        }
    }
    std::vector<uint8_t> h_idx_kv(static_cast<size_t>(kNumPages) * kQsaIndexKvPageBytes);
    for (auto& b : h_idx_kv) b = f32_to_e4m3fn(fdist(rng));

    DevBuf<uint8_t> d_main_kv(h_main_kv.size());
    DevBuf<uint8_t> d_idx_kv(h_idx_kv.size());
    DevBuf<uint16_t> d_raw_tail(static_cast<size_t>(kMaxB) * kQsaCompressRatio * kQsaIndexDim);
    DevBuf<uint16_t> d_qkv(static_cast<size_t>(kMaxM) * kQsaQkvWidth);
    DevBuf<uint16_t> d_idx_qk(static_cast<size_t>(kMaxM) * kQsaIndexQkvWidth);
    DevBuf<uint16_t> d_q(static_cast<size_t>(kMaxM) * kQsaOProjWidth);
    DevBuf<uint16_t> d_gate(static_cast<size_t>(kMaxM) * kQsaOProjWidth);
    DevBuf<uint8_t> d_iq(static_cast<size_t>(kMaxM) * kQsaIndexHeads * kQsaIndexDim);
    DevBuf<float> d_logits(static_cast<size_t>(kMaxM) * kLogitsStride);
    DevBuf<int32_t> d_sel(static_cast<size_t>(kMaxM) * kQsaTopKBlocks);
    DevBuf<uint16_t> d_out(static_cast<size_t>(kMaxM) * kQsaOProjWidth);

    size_t max_qhs = 0;
    for (int m = 1; m <= kMaxM; ++m) {
        max_qhs = std::max(max_qhs, static_cast<size_t>(m) * kQsaNumQHeads * qsa_default_split_k(m));
    }
    DevBuf<float> d_pacc(max_qhs * kQsaHeadDim);
    DevBuf<float> d_pm(max_qhs);
    DevBuf<float> d_pl(max_qhs);

    DevBuf<int32_t> d_bt(static_cast<size_t>(kMaxB) * kMaxPages);
    DevBuf<int64_t> d_pos64(kMaxM);
    DevBuf<int32_t> d_pos32(kMaxM), d_seq(kMaxM), d_vis(kMaxM), d_cu(kMaxB + 1), d_sl(kMaxB);

    struct ChainCfg { int B; int kp1; };
    const ChainCfg cfgs[] = {{1, 1}, {3, 1}, {6, 1}, {2, 2}, {2, 4}, {8, 4}};

    for (const auto& cfg : cfgs) {
        const int B = cfg.B;
        const int M = cfg.B * cfg.kp1;
        const int sk = qsa_default_split_k(M);
        expect(qsa_effective_split_k(M, sk) <= sk, "qsa_effective_split_k <= sk");
        expect(M * kQsaNumKVHeads * qsa_effective_split_k(M, sk) <= 188,
               "qsa_effective_split_k fits 188-SM wave for M=" + std::to_string(M));

        std::vector<int32_t> h_bt(static_cast<size_t>(B) * kMaxPages);
        for (int b = 0; b < B; ++b) {
            // Disjoint reversed [2*b+1, 2*b] pages per sequence (crosses page boundary 528).
            h_bt[b * 2 + 0] = 2 * b + 1;
            h_bt[b * 2 + 1] = 2 * b;
        }
        std::vector<int64_t> h_pos64(M);
        std::vector<int32_t> h_pos32(M), h_seq(M), h_vis(M), h_cu(B + 1), h_sl(B);
        for (int b = 0; b < B; ++b) {
            h_cu[b] = b * cfg.kp1;
            const int base_p = kBasePos + (b % 3);  // staggered tails across seqs
            h_sl[b] = base_p + cfg.kp1;
            for (int t = 0; t < cfg.kp1; ++t) {
                const int q = b * cfg.kp1 + t;
                const int pos = base_p + t;
                h_pos64[q] = pos;
                h_pos32[q] = pos;
                h_seq[q] = b;
                h_vis[q] = (pos + 1) / kQsaCompressRatio;
            }
        }
        h_cu[B] = M;

        CUDA_OK(cudaMemcpyAsync(d_bt.ptr, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_pos64.ptr, h_pos64.data(), M * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_pos32.ptr, h_pos32.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_seq.ptr, h_seq.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_vis.ptr, h_vis.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_cu.ptr, h_cu.data(), (B + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_sl.ptr, h_sl.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        auto make_inputs = [&](float shift) {
            std::vector<uint16_t> qkv(static_cast<size_t>(M) * kQsaQkvWidth);
            std::vector<uint16_t> iqk(static_cast<size_t>(M) * kQsaIndexQkvWidth);
            for (auto& v : qkv) v = f32_to_bf16_bits(fdist(rng) + shift);
            for (auto& v : iqk) v = f32_to_bf16_bits(fdist(rng) - shift * 0.5f);
            return std::make_pair(std::move(qkv), std::move(iqk));
        };
        const auto [qkv_a, iqk_a] = make_inputs(+0.75f);
        const auto [qkv_b, iqk_b] = make_inputs(-0.75f);

        QsaPrepareParams pp{};
        pp.qkv = d_qkv.ptr; pp.index_qk = d_idx_qk.ptr;
        pp.positions = d_pos64.ptr; pp.seq_ids = d_seq.ptr;
        pp.cu_seqlens_q = d_cu.ptr; pp.seq_lens = d_sl.ptr;
        pp.block_table = d_bt.ptr; pp.rope_table = d_rope.ptr;
        pp.q_norm_w = d_qn.ptr; pp.k_norm_w = d_kn.ptr;
        pp.iq_norm_w = d_iqn.ptr; pp.ik_norm_w = d_ikn.ptr;
        pp.q_out = d_q.ptr; pp.gate_out = d_gate.ptr; pp.iq_out = d_iq.ptr;
        pp.main_kv_cache = d_main_kv.ptr; pp.index_k_cache = d_idx_kv.ptr;
        pp.raw_tail_k = d_raw_tail.ptr;
        pp.num_tokens = M; pp.num_seqs = B;
        pp.num_pages = kNumPages; pp.max_pages = kMaxPages;
        pp.max_context = kMaxPos;
        pp.max_groups_per_seq = std::max(1, (cfg.kp1 + 3) / 4);
        pp.eps = kQsaRmsEps;

        QsaIndexParams ip{};
        ip.iq = d_iq.ptr; ip.index_k_cache = d_idx_kv.ptr;
        ip.block_table = d_bt.ptr; ip.seq_ids = d_seq.ptr;
        ip.visible_blocks = d_vis.ptr; ip.logits_workspace = d_logits.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = M; ip.num_seqs = B;
        ip.num_pages = kNumPages; ip.max_pages = kMaxPages;
        ip.max_visible_blocks = kBasePos / 4 + 4;
        ip.logits_stride = kLogitsStride;

        QsaAttnParams ap{};
        ap.q = d_q.ptr; ap.gate = d_gate.ptr; ap.main_kv_cache = d_main_kv.ptr;
        ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
        ap.seq_ids = d_seq.ptr; ap.positions = d_pos32.ptr; ap.out = d_out.ptr;
        ap.partial_acc = d_pacc.ptr; ap.partial_m = d_pm.ptr; ap.partial_l = d_pl.ptr;
        ap.num_queries = M; ap.num_seqs = B;
        ap.num_pages = kNumPages; ap.max_pages = kMaxPages;
        ap.split_k = sk; ap.sm_scale = kQsaAttnScale;

        auto reset_kv = [&]() {
            d_main_kv.upload(h_main_kv, stream);
            d_idx_kv.upload(h_idx_kv, stream);
            CUDA_OK(cudaMemsetAsync(d_raw_tail.ptr, 0, d_raw_tail.count * sizeof(uint16_t), stream));
        };
        auto run_eager_synced = [&](const std::vector<uint16_t>& qkv, const std::vector<uint16_t>& iqk) {
            reset_kv();
            CUDA_OK(cudaMemcpyAsync(d_qkv.ptr, qkv.data(), qkv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_idx_qk.ptr, iqk.data(), iqk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            qsa_prepare(pp, stream);
            CUDA_OK(cudaStreamSynchronize(stream));
            qsa_index_score(ip, stream);
            CUDA_OK(cudaStreamSynchronize(stream));
            qsa_topk512(ip, stream);
            CUDA_OK(cudaStreamSynchronize(stream));
            qsa_sparse_attn_decode(ap, stream);
            CUDA_OK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> out(static_cast<size_t>(M) * kQsaOProjWidth);
            CUDA_OK(cudaMemcpyAsync(out.data(), d_out.ptr, out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            return out;
        };

        const auto ref_a = run_eager_synced(qkv_a, iqk_a);
        const auto ref_b = run_eager_synced(qkv_b, iqk_b);
        expect(ref_a != ref_b, "pdl chain B=" + std::to_string(B) + " M=" + std::to_string(M) + " patterns differ");

        // CPU reference check on pattern B (first & last query) verifying index_score + topk512 + decode!
        {
            const auto kv_snap = d_main_kv.download(stream);
            const auto ik_snap = d_idx_kv.download(stream);
            const auto q_snap = d_q.download(stream);
            const auto g_snap = d_gate.download(stream);
            const auto iq_snap = d_iq.download(stream);
            const auto sel_snap = d_sel.download(stream);
            for (int q : {0, M - 1}) {
                const int s = h_seq[q];
                const int vis = h_vis[q];
                std::vector<uint8_t> k_log(static_cast<size_t>(vis) * kQsaIndexDim);
                for (int blk = 0; blk < vis; ++blk) {
                    const int pp_id = h_bt[s * kMaxPages + blk / kQsaBlocksPerPage];
                    const int po = blk % kQsaBlocksPerPage;
                    std::copy_n(ik_snap.data() + (static_cast<size_t>(pp_id) * kQsaBlocksPerPage + po) * kQsaIndexDim,
                                kQsaIndexDim, k_log.data() + static_cast<size_t>(blk) * kQsaIndexDim);
                }
                std::vector<float> ref_sc(vis);
                index_scores_cpu(vis, iq_snap.data() + static_cast<size_t>(q) * kQsaIndexHeads * kQsaIndexDim,
                                 k_log.data(), ref_sc.data());
                std::vector<int32_t> ref_sel(kQsaTopKBlocks);
                topk512_select_cpu(vis, ref_sc.data(), ref_sel.data());
                std::sort(ref_sel.begin(), ref_sel.end());
                std::vector<int32_t> got_sel(
                    sel_snap.begin() + static_cast<ptrdiff_t>(q) * kQsaTopKBlocks,
                    sel_snap.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaTopKBlocks);
                expect(got_sel == ref_sel,
                       "pdl chain index+topk cpu match B=" + std::to_string(B) + " M=" + std::to_string(M) +
                           " q=" + std::to_string(q));

                std::vector<float> qf(kQsaOProjWidth), gf(kQsaOProjWidth), of(kQsaOProjWidth);
                for (int i = 0; i < kQsaOProjWidth; ++i) {
                    qf[i] = bf16_bits_to_f32(q_snap[static_cast<size_t>(q) * kQsaOProjWidth + i]);
                    gf[i] = bf16_bits_to_f32(g_snap[static_cast<size_t>(q) * kQsaOProjWidth + i]);
                }
                sparse_attn_cpu(h_pos32[q], qf.data(), gf.data(), kv_snap.data(), kNumPages,
                                h_bt.data() + static_cast<size_t>(s) * kMaxPages, kMaxPages,
                                got_sel.data(), of.data());
                std::vector<uint16_t> cpu_q(kQsaOProjWidth);
                for (int i = 0; i < kQsaOProjWidth; ++i) cpu_q[i] = f32_to_bf16_bits(of[i]);
                std::vector<uint16_t> gpu_q(
                    ref_b.begin() + static_cast<ptrdiff_t>(q) * kQsaOProjWidth,
                    ref_b.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaOProjWidth);
                check_bf16_match(gpu_q, cpu_q,
                                 "pdl_chain vs cpu B=" + std::to_string(B) + " M=" + std::to_string(M) +
                                     " q=" + std::to_string(q), 2, 0.05f);
            }
        }

        // Capture ALL 5 overlapped (PDL) chained kernels in ONE CUDA Graph and replay 20x alternating A/B!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_prepare(pp, stream);
        qsa_index_score(ip, stream);
        qsa_topk512(ip, stream);
        qsa_sparse_attn_decode(ap, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int bad = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            reset_kv();
            const auto& qkv = is_a ? qkv_a : qkv_b;
            const auto& iqk = is_a ? iqk_a : iqk_b;
            CUDA_OK(cudaMemcpyAsync(d_qkv.ptr, qkv.data(), qkv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_idx_qk.ptr, iqk.data(), iqk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaGraphLaunch(exec, stream));
            std::vector<uint16_t> got(static_cast<size_t>(M) * kQsaOProjWidth);
            CUDA_OK(cudaMemcpyAsync(got.data(), d_out.ptr, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            if (got != (is_a ? ref_a : ref_b)) ++bad;
        }
        expect(bad == 0,
               "pdl chain 20x alternating graph coherence B=" + std::to_string(B) +
                   " M=" + std::to_string(M) + " bad=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }
    std::cout << "[PASS] gpu_qsa_pdl_decode_mtp_chain_and_4q_indexer_coherence (B=1,3,6 decode + M=4,8,32 MTP, 20x graph)\n";
}

void bench_qsa_decode_and_mtp_128k(cudaStream_t stream) {
    // Realistic 128K-KV microbenchmark for B={1,2,3,4,6,8} decode (K+1=1) and
    // MTP K+1 verify (K+1=4 -> M=4,8,12,16,24,32; plus B=1 K+1=2,3,5).
    // Uses 8 distinct sequences x 63 pages = 504 pages (~625 MiB VRAM).
    constexpr int kMaxB = 8;
    constexpr int kMaxM = kMaxB * 4;  // 32 (max of 8*4 and 1*5)
    constexpr int kPagesPerSeq = 63;  // 63 * 2112 = 133056 > 131072
    constexpr int kNumPages = kMaxB * kPagesPerSeq;
    constexpr int kPosBase = 131070;  // 128K ctx, vis=32767, tail=3
    constexpr int kMaxVis = 32768;
    constexpr int kLogitsStride = 32768;
    constexpr int kWarmup = 5;
    constexpr int kTrials = 25;
    constexpr int kLayersInGraph = 10;

    std::mt19937 rng(424242);
    std::normal_distribution<float> fdist(0.0f, 0.35f);

    // Build 1 page of realistic NVFP4 main KV and 1 page of realistic FP8 index K, then replicate
    // across all 504 physical pages on GPU (fast host setup, distinct DRAM addresses per seq!).
    std::vector<uint8_t> h_main_page(kQsaMainKvPageBytes);
    for (int t = 0; t < kQsaPageSize; ++t) {
        for (int h = 0; h < kQsaNumKVHeads; ++h) {
            uint8_t* entry = h_main_page.data() +
                (static_cast<size_t>(t) * kQsaNumKVHeads + h) * kQsaNvfp4EntryBytes;
            for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                entry[kQsaNvfp4DataBytes + g] = f32_to_e4m3fn(0.25f + 0.125f * ((t + g) & 3));
                entry[kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + g] =
                    f32_to_e4m3fn(0.25f + 0.125f * ((t + g + h) & 3));
                for (int b = 0; b < 8; ++b) {
                    const uint8_t lo = static_cast<uint8_t>((t * 3 + g * 5 + b) & 0x0F);
                    const uint8_t hi = static_cast<uint8_t>((t * 5 + g * 3 + b + 1) & 0x0F);
                    entry[g * 8 + b] = static_cast<uint8_t>(lo | (hi << 4));
                    entry[kQsaNvfp4HalfBytes + g * 8 + b] = static_cast<uint8_t>(hi | (lo << 4));
                }
            }
        }
    }
    std::vector<uint8_t> h_idx_seq(static_cast<size_t>(kPagesPerSeq) * kQsaIndexKvPageBytes);
    for (size_t i = 0; i < h_idx_seq.size(); ++i) {
        h_idx_seq[i] = f32_to_e4m3fn(fdist(rng));
    }

    DevBuf<uint8_t> d_main_kv(static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes);
    DevBuf<uint8_t> d_idx_kv(static_cast<size_t>(kNumPages) * kQsaIndexKvPageBytes);
    for (int p = 0; p < kNumPages; ++p) {
        CUDA_OK(cudaMemcpyAsync(
            d_main_kv.ptr + static_cast<size_t>(p) * kQsaMainKvPageBytes,
            h_main_page.data(), kQsaMainKvPageBytes, cudaMemcpyHostToDevice, stream));
    }
    for (int b = 0; b < kMaxB; ++b) {
        CUDA_OK(cudaMemcpyAsync(
            d_idx_kv.ptr + static_cast<size_t>(b) * kPagesPerSeq * kQsaIndexKvPageBytes,
            h_idx_seq.data(), h_idx_seq.size(), cudaMemcpyHostToDevice, stream));
    }

    DevBuf<uint16_t> d_rope(static_cast<size_t>(kPosBase + 32) * kQsaRopeDim);
    qsa_build_rope_table(d_rope.ptr, kPosBase + 32, stream);

    std::vector<uint16_t> h_zero_256(kQsaHeadDim, 0), h_zero_128(kQsaIndexDim, 0);
    DevBuf<uint16_t> d_qn(kQsaHeadDim), d_kn(kQsaHeadDim), d_iqn(kQsaIndexDim), d_ikn(kQsaIndexDim);
    d_qn.upload(h_zero_256, stream);
    d_kn.upload(h_zero_256, stream);
    d_iqn.upload(h_zero_128, stream);
    d_ikn.upload(h_zero_128, stream);

    std::vector<uint16_t> h_qkv(static_cast<size_t>(kMaxM) * kQsaQkvWidth);
    std::vector<uint16_t> h_idx_qk(static_cast<size_t>(kMaxM) * kQsaIndexQkvWidth);
    for (auto& v : h_qkv) v = f32_to_bf16_bits(fdist(rng));
    for (auto& v : h_idx_qk) v = f32_to_bf16_bits(fdist(rng));

    DevBuf<uint16_t> d_qkv(h_qkv.size()), d_idx_qk(h_idx_qk.size());
    d_qkv.upload(h_qkv, stream);
    d_idx_qk.upload(h_idx_qk, stream);

    DevBuf<uint16_t> d_q(static_cast<size_t>(kMaxM) * kQsaOProjWidth);
    DevBuf<uint16_t> d_gate(static_cast<size_t>(kMaxM) * kQsaOProjWidth);
    DevBuf<uint8_t> d_iq(static_cast<size_t>(kMaxM) * kQsaIndexHeads * kQsaIndexDim);
    DevBuf<uint16_t> d_raw_tail(static_cast<size_t>(kMaxB) * kQsaCompressRatio * kQsaIndexDim);
    CUDA_OK(cudaMemsetAsync(d_raw_tail.ptr, 0, d_raw_tail.count * sizeof(uint16_t), stream));
    DevBuf<float> d_logits(static_cast<size_t>(kMaxM) * kLogitsStride);
    DevBuf<int32_t> d_sel(static_cast<size_t>(kMaxM) * kQsaTopKBlocks);
    DevBuf<uint16_t> d_out(static_cast<size_t>(kMaxM) * kQsaOProjWidth);

    // Pre-allocate split-K workspace for max(M * split_k) across all tested M.
    size_t max_qhs = 0;
    for (int m = 1; m <= kMaxM; ++m) {
        max_qhs = std::max(max_qhs, static_cast<size_t>(m) * kQsaNumQHeads * qsa_default_split_k(m));
    }
    DevBuf<float> d_pacc(max_qhs * kQsaHeadDim);
    DevBuf<float> d_pm(max_qhs);
    DevBuf<float> d_pl(max_qhs);

    std::vector<int32_t> h_bt(static_cast<size_t>(kMaxB) * kPagesPerSeq);
    for (int b = 0; b < kMaxB; ++b) {
        for (int p = 0; p < kPagesPerSeq; ++p) {
            h_bt[static_cast<size_t>(b) * kPagesPerSeq + p] = b * kPagesPerSeq + p;
        }
    }
    DevBuf<int32_t> d_bt(h_bt.size());
    d_bt.upload(h_bt, stream);

    DevBuf<int64_t> d_pos64(kMaxM);
    DevBuf<int32_t> d_pos32(kMaxM), d_seq(kMaxM), d_vis(kMaxM), d_cu(kMaxB + 1), d_sl(kMaxB);

    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));

    // Returns p10 (uninterrupted GPU time, immune to co-resident context-switch spikes) in us / 1 layer.
    auto time_graph = [&](auto&& fn) -> float {
        CUDA_OK(cudaStreamSynchronize(stream));
        cudaGraph_t g = nullptr;
        cudaGraphExec_t e = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < kLayersInGraph; ++l) fn();
        CUDA_OK(cudaStreamEndCapture(stream, &g));
        CUDA_OK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
        for (int i = 0; i < kWarmup; ++i) CUDA_OK(cudaGraphLaunch(e, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<float> samples;
        samples.reserve(kTrials);
        for (int i = 0; i < kTrials; ++i) {
            CUDA_OK(cudaEventRecord(ev0, stream));
            CUDA_OK(cudaGraphLaunch(e, stream));
            CUDA_OK(cudaEventRecord(ev1, stream));
            CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back((ms * 1000.0f) / static_cast<float>(kLayersInGraph));
        }
        CUDA_OK(cudaGraphExecDestroy(e));
        CUDA_OK(cudaGraphDestroy(g));
        std::sort(samples.begin(), samples.end());
        return samples[kTrials / 10];  // p10: clean, noise-free GPU execution time
    };

    struct BenchCase {
        const char* label;
        int B;
        int kp1;  // K+1 queries per seq (1 = decode, >1 = MTP verify)
    };
    const BenchCase cases[] = {
        {"decode_B1",     1, 1},
        {"decode_B2",     2, 1},
        {"decode_B3",     3, 1},
        {"decode_B4",     4, 1},
        {"decode_B6",     6, 1},
        {"decode_B8",     8, 1},
        {"mtp_B1_K1(M2)", 1, 2},
        {"mtp_B1_K2(M3)", 1, 3},
        {"mtp_B1_K3(M4)", 1, 4},
        {"mtp_B1_K4(M5)", 1, 5},
        {"mtp_B2_K3(M8)", 2, 4},
        {"mtp_B3_K3(M12)",3, 4},
        {"mtp_B4_K3(M16)",4, 4},
        {"mtp_B6_K3(M24)",6, 4},
        {"mtp_B8_K3(M32)",8, 4},
    };

    std::cout << "\n=== QSA 128K-KV Microbench (us / 1 layer, CUDA Graph replay; 10-layer = x10) ===\n";
    std::cout << "case             B  M  sk_in |  prep   idx   topk   attn | sum_solo  chain   10L_ms\n";
    for (const auto& c : cases) {
        const int B = c.B;
        const int M = c.B * c.kp1;
        const int sk = qsa_default_split_k(M);
        std::vector<int64_t> h_pos64(M);
        std::vector<int32_t> h_pos32(M), h_seq(M), h_vis(M), h_cu(B + 1), h_sl(B);
        for (int b = 0; b < B; ++b) {
            h_cu[b] = b * c.kp1;
            h_sl[b] = kPosBase + c.kp1;
            for (int t = 0; t < c.kp1; ++t) {
                const int q = b * c.kp1 + t;
                const int pos = kPosBase + t;
                h_pos64[q] = pos;
                h_pos32[q] = pos;
                h_seq[q] = b;
                h_vis[q] = (pos + 1) / kQsaCompressRatio;
            }
        }
        h_cu[B] = M;
        CUDA_OK(cudaMemcpyAsync(d_pos64.ptr, h_pos64.data(), M * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_pos32.ptr, h_pos32.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_seq.ptr, h_seq.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_vis.ptr, h_vis.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_cu.ptr, h_cu.data(), (B + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_sl.ptr, h_sl.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        QsaPrepareParams pp{};
        pp.qkv = d_qkv.ptr; pp.index_qk = d_idx_qk.ptr;
        pp.positions = d_pos64.ptr; pp.seq_ids = d_seq.ptr;
        pp.cu_seqlens_q = d_cu.ptr; pp.seq_lens = d_sl.ptr;
        pp.block_table = d_bt.ptr; pp.rope_table = d_rope.ptr;
        pp.q_norm_w = d_qn.ptr; pp.k_norm_w = d_kn.ptr;
        pp.iq_norm_w = d_iqn.ptr; pp.ik_norm_w = d_ikn.ptr;
        pp.q_out = d_q.ptr; pp.gate_out = d_gate.ptr; pp.iq_out = d_iq.ptr;
        pp.main_kv_cache = d_main_kv.ptr; pp.index_k_cache = d_idx_kv.ptr;
        pp.raw_tail_k = d_raw_tail.ptr;
        pp.num_tokens = M; pp.num_seqs = B;
        pp.num_pages = kNumPages; pp.max_pages = kPagesPerSeq;
        pp.max_context = kPosBase + 32;
        pp.max_groups_per_seq = std::max(1, (c.kp1 + 3) / 4);
        pp.eps = kQsaRmsEps;

        QsaIndexParams ip{};
        ip.iq = d_iq.ptr; ip.index_k_cache = d_idx_kv.ptr;
        ip.block_table = d_bt.ptr; ip.seq_ids = d_seq.ptr;
        ip.visible_blocks = d_vis.ptr; ip.logits_workspace = d_logits.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = M; ip.num_seqs = B;
        ip.num_pages = kNumPages; ip.max_pages = kPagesPerSeq;
        ip.max_visible_blocks = kMaxVis; ip.logits_stride = kLogitsStride;

        QsaAttnParams ap{};
        ap.q = d_q.ptr; ap.gate = d_gate.ptr; ap.main_kv_cache = d_main_kv.ptr;
        ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
        ap.seq_ids = d_seq.ptr; ap.positions = d_pos32.ptr; ap.out = d_out.ptr;
        ap.partial_acc = (sk > 1) ? d_pacc.ptr : nullptr;
        ap.partial_m = (sk > 1) ? d_pm.ptr : nullptr;
        ap.partial_l = (sk > 1) ? d_pl.ptr : nullptr;
        ap.num_queries = M; ap.num_seqs = B;
        ap.num_pages = kNumPages; ap.max_pages = kPagesPerSeq;
        ap.split_k = sk; ap.sm_scale = kQsaAttnScale;

        // Populate intermediate buffers before solo timings.
        qsa_prepare(pp, stream);
        qsa_index_score(ip, stream);
        qsa_topk512(ip, stream);
        qsa_sparse_attn_decode(ap, stream);

        const float t_prep = time_graph([&]() { qsa_prepare(pp, stream); });
        const float t_idx  = time_graph([&]() { qsa_index_score(ip, stream); });
        const float t_topk = time_graph([&]() { qsa_topk512(ip, stream); });
        const float t_attn = time_graph([&]() { qsa_sparse_attn_decode(ap, stream); });
        const float t_chain = time_graph([&]() {
            qsa_prepare(pp, stream);
            qsa_index_score(ip, stream);
            qsa_topk512(ip, stream);
            qsa_sparse_attn_decode(ap, stream);
        });
        const float sum_solo = t_prep + t_idx + t_topk + t_attn;
        std::printf("%-15s %2d %2d %5d | %5.1f %5.1f %6.1f %6.1f | %8.1f %6.1f  %6.3f\n",
                    c.label, B, M, sk, t_prep, t_idx, t_topk, t_attn, sum_solo, t_chain,
                    t_chain * 10.0f / 1000.0f);
    }
    CUDA_OK(cudaEventDestroy(ev0));
    CUDA_OK(cudaEventDestroy(ev1));
}

void test_qsa_verify_multistep_and_3tier_index_parity(cudaStream_t stream) {
    // 1. Differential GPU check: launch_qsa_prepare_verify_multistep vs CPU reference
    //    across B={1,2,4}, verify_steps={1,4,8}, 1D & 2D M-RoPE, page boundary 2111->2112,
    //    has_initial_states={0,1}, shuffled state_indices, inline snapshots, and CUDA Graph replay.
    constexpr int kMaxCtx = 4300;
    std::vector<uint16_t> h_rope(static_cast<size_t>(kMaxCtx) * kQsaRopeDim);
    build_mrope_table_cpu(kMaxCtx, h_rope.data());
    DevBuf<uint16_t> d_rope(h_rope.size());
    d_rope.upload(h_rope, stream);

    std::mt19937 rng(20260409);
    std::normal_distribution<float> dist(0.0f, 0.7f);
    std::vector<uint16_t> h_qn(kQsaHeadDim), h_kn(kQsaHeadDim), h_iqn(kQsaIndexDim), h_ikn(kQsaIndexDim);
    for (auto& v : h_qn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    for (auto& v : h_kn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    for (auto& v : h_iqn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    for (auto& v : h_ikn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    DevBuf<uint16_t> d_qn(kQsaHeadDim), d_kn(kQsaHeadDim), d_iqn(kQsaIndexDim), d_ikn(kQsaIndexDim);
    d_qn.upload(h_qn, stream);
    d_kn.upload(h_kn, stream);
    d_iqn.upload(h_iqn, stream);
    d_ikn.upload(h_ikn, stream);

    auto run_verify_case = [&](const std::string& tag,
                               int B,
                               int S,
                               const std::vector<int32_t>& start_pos,
                               const std::vector<int32_t>& state_idx,
                               const std::vector<uint8_t>& has_init,
                               int snap_base,
                               int snap_stride,
                               bool is_2d,
                               int extra_pos_stride,
                               bool test_graph) {
        const int M = B * S;
        const int pos_stride = M + extra_pos_stride;
        const int num_pages = 2 * B;
        const int max_pages = 2;
        const int total_slots = std::max(8, snap_base + B * std::max(1, snap_stride) + 2);

        auto gen_inputs = [&](float shift) {
            std::vector<uint16_t> qkv(static_cast<size_t>(M) * kQsaQkvWidth);
            std::vector<uint16_t> idx(static_cast<size_t>(M) * kQsaIndexQkvWidth);
            for (auto& v : qkv) v = f32_to_bf16_bits(dist(rng) + shift);
            for (auto& v : idx) v = f32_to_bf16_bits(dist(rng) + shift * 0.5f);
            return std::make_pair(std::move(qkv), std::move(idx));
        };
        const auto [h_qkv_a, h_idx_a] = gen_inputs(+0.4f);
        const auto [h_qkv_b, h_idx_b] = gen_inputs(-0.4f);

        std::vector<int32_t> h_final_sl(B);
        std::vector<int32_t> h_bt(static_cast<size_t>(B) * max_pages);
        for (int b = 0; b < B; ++b) {
            h_final_sl[b] = start_pos[b] + S;
            h_bt[b * max_pages + 0] = 2 * b + 1;
            h_bt[b * max_pages + 1] = 2 * b + 0;
        }
        std::vector<int64_t> h_pos(is_2d ? static_cast<size_t>(3 * pos_stride) : static_cast<size_t>(M), 0);
        for (int t = 0; t < S; ++t) {
            for (int b = 0; b < B; ++b) {
                const int tok = t * B + b;
                const int64_t lp = static_cast<int64_t>(start_pos[b] + t);
                if (is_2d) {
                    h_pos[0 * pos_stride + tok] = lp;
                    h_pos[1 * pos_stride + tok] = (lp * 3 + 5 + b) % (kMaxCtx - 1);
                    h_pos[2 * pos_stride + tok] = (lp * 7 + 11 + b) % (kMaxCtx - 1);
                } else {
                    h_pos[tok] = lp;
                }
            }
        }
        std::vector<uint16_t> h_init_tail_k(
            static_cast<size_t>(total_slots) * kQsaCompressRatio * kQsaIndexDim);
        std::vector<int64_t> h_init_tail_pos(
            static_cast<size_t>(total_slots) * kQsaCompressRatio * 3u);
        for (auto& v : h_init_tail_k) v = f32_to_bf16_bits(dist(rng));
        for (size_t i = 0; i < h_init_tail_pos.size(); ++i) {
            h_init_tail_pos[i] = static_cast<int64_t>((i * 17 + 1) % (kMaxCtx - 1));
        }

        // CPU reference for pattern A
        std::vector<uint16_t> ref_q(static_cast<size_t>(M) * kQsaOProjWidth, 0);
        std::vector<uint16_t> ref_g(static_cast<size_t>(M) * kQsaOProjWidth, 0);
        std::vector<uint8_t> ref_iq(static_cast<size_t>(M) * kQsaIndexHeads * kQsaIndexDim, 0);
        std::vector<uint8_t> ref_mkv(static_cast<size_t>(num_pages) * kQsaMainKvPageBytes, 0);
        std::vector<uint8_t> ref_ikv(static_cast<size_t>(num_pages) * kQsaIndexKvPageBytes, 0);
        std::vector<uint16_t> ref_tk = h_init_tail_k;
        std::vector<int64_t> ref_tp = h_init_tail_pos;
        {
            QsaPrepareVerifyCpuParams cp{};
            cp.qkv = h_qkv_a.data();
            cp.index_qk = h_idx_a.data();
            cp.positions = h_pos.data();
            cp.final_seq_lens = h_final_sl.data();
            cp.block_table = h_bt.data();
            cp.state_indices = state_idx.data();
            cp.has_initial_states = has_init.data();
            cp.rope_table = h_rope.data();
            cp.q_norm_w = h_qn.data();
            cp.k_norm_w = h_kn.data();
            cp.iq_norm_w = h_iqn.data();
            cp.ik_norm_w = h_ikn.data();
            cp.q_out = ref_q.data();
            cp.gate_out = ref_g.data();
            cp.iq_out = ref_iq.data();
            cp.main_kv_cache = ref_mkv.data();
            cp.index_k_cache = ref_ikv.data();
            cp.raw_tail_k_pool = ref_tk.data();
            cp.raw_tail_pos_pool = is_2d ? ref_tp.data() : nullptr;
            cp.num_seqs = B;
            cp.verify_steps = S;
            cp.snap_base_slot = snap_base;
            cp.snap_stride = snap_stride;
            cp.positions_stride = pos_stride;
            cp.num_pages = num_pages;
            cp.max_pages = max_pages;
            cp.max_context = kMaxCtx;
            cp.eps = kQsaRmsEps;
            cp.is_2d_mrope = is_2d;
            qsa_prepare_verify_multistep_cpu(cp);
        }

        DevBuf<uint16_t> d_qkv(h_qkv_a.size()), d_idx(h_idx_a.size());
        DevBuf<int64_t> d_pos(h_pos.size()), d_tp(h_init_tail_pos.size());
        DevBuf<int32_t> d_fsl(B), d_bt(h_bt.size()), d_si(B);
        DevBuf<uint8_t> d_hi(B), d_iq(ref_iq.size()), d_mkv(ref_mkv.size()), d_ikv(ref_ikv.size());
        DevBuf<uint16_t> d_q(ref_q.size()), d_g(ref_g.size()), d_tk(h_init_tail_k.size());

        d_qkv.upload(h_qkv_a, stream);
        d_idx.upload(h_idx_a, stream);
        d_pos.upload(h_pos, stream);
        d_fsl.upload(h_final_sl, stream);
        d_bt.upload(h_bt, stream);
        d_si.upload(state_idx, stream);
        d_hi.upload(has_init, stream);
        d_tk.upload(h_init_tail_k, stream);
        d_tp.upload(h_init_tail_pos, stream);
        CUDA_OK(cudaMemsetAsync(d_mkv.ptr, 0, d_mkv.count, stream));
        CUDA_OK(cudaMemsetAsync(d_ikv.ptr, 0, d_ikv.count, stream));

        QsaPrepareVerifyMultistepParams gp{};
        gp.qkv = d_qkv.ptr;
        gp.index_qk = d_idx.ptr;
        gp.positions = d_pos.ptr;
        gp.final_seq_lens = d_fsl.ptr;
        gp.block_table = d_bt.ptr;
        gp.state_indices = d_si.ptr;
        gp.has_initial_states = d_hi.ptr;
        gp.rope_table = d_rope.ptr;
        gp.q_norm_w = d_qn.ptr;
        gp.k_norm_w = d_kn.ptr;
        gp.iq_norm_w = d_iqn.ptr;
        gp.ik_norm_w = d_ikn.ptr;
        gp.q_out = d_q.ptr;
        gp.gate_out = d_g.ptr;
        gp.iq_out = d_iq.ptr;
        gp.main_kv_cache = d_mkv.ptr;
        gp.index_k_cache = d_ikv.ptr;
        gp.raw_tail_k_pool = d_tk.ptr;
        gp.raw_tail_pos_pool = is_2d ? d_tp.ptr : nullptr;
        gp.num_seqs = B;
        gp.verify_steps = S;
        gp.snap_base_slot = snap_base;
        gp.snap_stride = snap_stride;
        gp.positions_stride = pos_stride;
        gp.num_pages = num_pages;
        gp.max_pages = max_pages;
        gp.max_context = kMaxCtx;
        gp.eps = kQsaRmsEps;
        gp.is_2d_mrope = is_2d;

        launch_qsa_prepare_verify_multistep(gp, stream);
        const auto got_q = d_q.download(stream);
        const auto got_g = d_g.download(stream);
        const auto got_iq = d_iq.download(stream);
        const auto got_mkv = d_mkv.download(stream);
        const auto got_ikv = d_ikv.download(stream);
        const auto got_tk = d_tk.download(stream);
        const auto got_tp = d_tp.download(stream);

        check_bf16_match(got_q, ref_q, tag + " q_out", 1, 1e-3f);
        expect(got_g == ref_g, tag + ": gate_out bit-exact");
        expect(got_tk == ref_tk, tag + ": raw_tail_k_pool + snapshots bit-exact");
        if (is_2d) {
            expect(got_tp == ref_tp, tag + ": raw_tail_pos_pool + snapshots bit-exact");
        }
        int iq_bad = 0;
        for (size_t i = 0; i < got_iq.size(); ++i) {
            if (std::fabs(e4m3fn_to_f32(got_iq[i]) - e4m3fn_to_f32(ref_iq[i])) > 0.25f) ++iq_bad;
        }
        expect(iq_bad == 0, tag + ": iq_out parity bad=" + std::to_string(iq_bad));
        int ikv_bad = 0;
        for (size_t i = 0; i < got_ikv.size(); ++i) {
            if (std::fabs(e4m3fn_to_f32(got_ikv[i]) - e4m3fn_to_f32(ref_ikv[i])) > 0.25f) ++ikv_bad;
        }
        expect(ikv_bad == 0, tag + ": index_k_cache parity bad=" + std::to_string(ikv_bad));
        expect(got_mkv.size() == ref_mkv.size(), tag + ": main_kv_cache size");

        if (test_graph) {
            // Capture CUDA Graph and replay 10x alternating A/B patterns.
            d_qkv.upload(h_qkv_b, stream);
            d_idx.upload(h_idx_b, stream);
            d_tk.upload(h_init_tail_k, stream);
            d_tp.upload(h_init_tail_pos, stream);
            launch_qsa_prepare_verify_multistep(gp, stream);
            const auto ref_qb = d_q.download(stream);
            const auto ref_tkb = d_tk.download(stream);
            expect(ref_qb != got_q, tag + ": graph patterns A/B must differ");

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_OK(cudaStreamSynchronize(stream));
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch_qsa_prepare_verify_multistep(gp, stream);
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            for (int iter = 0; iter < 10; ++iter) {
                const bool is_a = (iter & 1) == 0;
                d_qkv.upload(is_a ? h_qkv_a : h_qkv_b, stream);
                d_idx.upload(is_a ? h_idx_a : h_idx_b, stream);
                d_tk.upload(h_init_tail_k, stream);
                d_tp.upload(h_init_tail_pos, stream);
                CUDA_OK(cudaGraphLaunch(exec, stream));
                expect(d_q.download(stream) == (is_a ? got_q : ref_qb),
                       tag + ": graph replay q_out iter=" + std::to_string(iter));
                expect(d_tk.download(stream) == (is_a ? got_tk : ref_tkb),
                       tag + ": graph replay raw_tail_k_pool iter=" + std::to_string(iter));
            }
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
    };

    run_verify_case("verify_1D_B1_S8_page_cross", 1, 8, {2109}, {2}, {1}, 4, 7, false, 0, true);
    run_verify_case("verify_1D_B4_S4_mixed_init", 4, 4, {2110, 1, 2111, 0}, {3, 0, 2, 1}, {1, 0, 1, 0}, 6, 7, false, 0, true);
    run_verify_case("verify_2D_B2_S8_stride", 2, 8, {2109, 2}, {1, 3}, {1, 0}, 6, 7, true, 4, false);

    // 2. 3-tier max_visible_blocks Tier-1 (<= 512) check: qsa_index_score skips launch and
    //    qsa_topk512 works even with logits_workspace == nullptr!
    {
        constexpr int kM = 8;
        std::vector<int32_t> h_vis = {0, 1, 17, 128, 255, 510, 511, 512};
        DevBuf<int32_t> d_vis(kM), d_sel(static_cast<size_t>(kM) * kQsaTopKBlocks);
        d_vis.upload(h_vis, stream);

        QsaIndexParams ip{};
        ip.visible_blocks = d_vis.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.logits_workspace = nullptr;
        ip.num_queries = kM;
        ip.num_seqs = 1;
        ip.num_pages = 1;
        ip.max_pages = 1;
        ip.max_visible_blocks = kQsaTopKBlocks;
        ip.logits_stride = kQsaTopKBlocks;

        qsa_index_score(ip, stream);  // no-op skip for <= 512
        qsa_topk512(ip, stream);      // reg_kernel<256,1,1> writes 0..vis-1 without reading logits
        const auto sel = d_sel.download(stream);
        for (int q = 0; q < kM; ++q) {
            for (int i = 0; i < kQsaTopKBlocks; ++i) {
                const int32_t exp = (i < h_vis[q]) ? i : -1;
                expect(sel[static_cast<size_t>(q) * kQsaTopKBlocks + i] == exp,
                       "tier1 topk512 q=" + std::to_string(q) + " i=" + std::to_string(i));
            }
        }
    }
    std::cout << "[PASS] gpu_qsa_verify_multistep_and_3tier_index_parity\n";
}

void test_qsa_b64_decode_splitk2_and_prefill_pdl_parity(cudaStream_t stream) {
    // 1. B=64 Decode Split-K=2 (256 CTAs tc_1q_kernel<true> -> 1024 CTAs decode_reduce_kernel<1>)
    //    + split_k=1 1Q fast path (128 CTAs tc_1q_kernel<false>) check + 10x CUDA Graph coherence.
    constexpr int kB = 64;
    constexpr int kNumPages = 2;
    constexpr int kMaxPages = 2;
    const int sk = qsa_default_split_k(kB);
    expect(sk == 2, "B=64 qsa_default_split_k == 2");
    expect(qsa_effective_split_k(kB, sk) == 2, "B=64 qsa_effective_split_k == 2");
    const auto ws_sizes = qsa_decode_workspace_sizes(kB, sk);
    expect(ws_sizes.total_bytes == 2113536u, "B=64 workspace size == 2,113,536 B");

    std::mt19937 rng(64642026);
    std::normal_distribution<float> dist(0.0f, 0.4f);

    std::vector<uint8_t> h_kv(static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes, 0);
    for (int pp = 0; pp < kNumPages; ++pp) {
        for (int t = 0; t < kQsaPageSize; ++t) {
            for (int h = 0; h < kQsaNumKVHeads; ++h) {
                uint8_t* entry = h_kv.data() +
                    (static_cast<size_t>(pp) * kQsaPageSize + t) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                    static_cast<size_t>(h) * kQsaNvfp4EntryBytes;
                for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                    entry[kQsaNvfp4DataBytes + g] =
                        f32_to_e4m3fn(0.25f + 0.125f * ((pp + t + g) & 3));
                    entry[kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + g] =
                        f32_to_e4m3fn(0.25f + 0.125f * ((pp + t + g + h) & 3));
                    for (int b = 0; b < 8; ++b) {
                        const uint8_t lo = static_cast<uint8_t>((pp * 7 + t * 3 + g * 5 + b) & 0x0F);
                        const uint8_t hi = static_cast<uint8_t>((pp * 5 + t * 7 + g * 3 + b + 1) & 0x0F);
                        entry[g * 8 + b] = static_cast<uint8_t>(lo | (hi << 4));
                        entry[kQsaNvfp4HalfBytes + g * 8 + b] = static_cast<uint8_t>(hi | (lo << 4));
                    }
                }
            }
        }
    }

    std::vector<int32_t> h_bt(static_cast<size_t>(kB) * kMaxPages);
    std::vector<int32_t> h_seq(kB), h_pos(kB);
    std::vector<int32_t> h_sel(static_cast<size_t>(kB) * kQsaTopKBlocks, -1);
    for (int b = 0; b < kB; ++b) {
        // Alternate normal [0,1] and reversed [1,0] page mappings across the 64 sequences.
        h_bt[b * 2 + 0] = (b & 1) ? 1 : 0;
        h_bt[b * 2 + 1] = (b & 1) ? 0 : 1;
        h_seq[b] = b;
        // Cross page boundary 2112 (visible >= 528) with staggered tails 0..3.
        h_pos[b] = kQsaPageSize + 20 + (b % 16);
        const int vis = (h_pos[b] + 1) / kQsaCompressRatio;
        for (int i = 0; i < kQsaTopKBlocks; ++i) {
            h_sel[static_cast<size_t>(b) * kQsaTopKBlocks + i] =
                (i < 500) ? i : (vis - 12 + (i - 500));
        }
    }

    auto make_qg = [&](float shift) {
        std::vector<uint16_t> q(static_cast<size_t>(kB) * kQsaOProjWidth);
        std::vector<uint16_t> g(static_cast<size_t>(kB) * kQsaOProjWidth);
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] = f32_to_bf16_bits(dist(rng) + shift);
            g[i] = f32_to_bf16_bits(dist(rng) * 1.5f - shift);
        }
        return std::make_pair(std::move(q), std::move(g));
    };
    const auto [h_qa, h_ga] = make_qg(+0.35f);
    const auto [h_qb, h_gb] = make_qg(-0.35f);

    DevBuf<uint8_t> d_kv(h_kv.size());
    DevBuf<uint16_t> d_q(h_qa.size()), d_g(h_ga.size()), d_out(h_qa.size());
    DevBuf<int32_t> d_sel(h_sel.size()), d_bt(h_bt.size()), d_seq(kB), d_pos(kB);
    const size_t qhs = static_cast<size_t>(kB) * kQsaNumQHeads * static_cast<size_t>(sk);
    DevBuf<float> d_pacc(qhs * kQsaHeadDim), d_pm(qhs), d_pl(qhs);

    d_kv.upload(h_kv, stream);
    d_sel.upload(h_sel, stream);
    d_bt.upload(h_bt, stream);
    d_seq.upload(h_seq, stream);
    d_pos.upload(h_pos, stream);

    QsaAttnParams ap{};
    ap.q = d_q.ptr; ap.gate = d_g.ptr; ap.main_kv_cache = d_kv.ptr;
    ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
    ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_out.ptr;
    ap.partial_acc = d_pacc.ptr; ap.partial_m = d_pm.ptr; ap.partial_l = d_pl.ptr;
    ap.num_queries = kB; ap.num_seqs = kB;
    ap.num_pages = kNumPages; ap.max_pages = kMaxPages;
    ap.split_k = sk; ap.sm_scale = kQsaAttnScale;

    d_q.upload(h_qa, stream);
    d_g.upload(h_ga, stream);
    qsa_sparse_attn_decode(ap, stream);
    const auto got_a = d_out.download(stream);

    // Cross-check sampled sequences against sparse_attn_cpu.
    for (int b : {0, 17, 31, 32, 47, 63}) {
        std::vector<float> qf(kQsaOProjWidth), gf(kQsaOProjWidth), of(kQsaOProjWidth);
        for (int i = 0; i < kQsaOProjWidth; ++i) {
            qf[i] = bf16_bits_to_f32(h_qa[static_cast<size_t>(b) * kQsaOProjWidth + i]);
            gf[i] = bf16_bits_to_f32(h_ga[static_cast<size_t>(b) * kQsaOProjWidth + i]);
        }
        sparse_attn_cpu(h_pos[b], qf.data(), gf.data(), h_kv.data(), kNumPages,
                        h_bt.data() + static_cast<size_t>(b) * kMaxPages, kMaxPages,
                        h_sel.data() + static_cast<size_t>(b) * kQsaTopKBlocks, of.data());
        std::vector<uint16_t> cpu_b(kQsaOProjWidth);
        for (int i = 0; i < kQsaOProjWidth; ++i) cpu_b[i] = f32_to_bf16_bits(of[i]);
        std::vector<uint16_t> gpu_b(
            got_a.begin() + static_cast<ptrdiff_t>(b) * kQsaOProjWidth,
            got_a.begin() + static_cast<ptrdiff_t>(b + 1) * kQsaOProjWidth);
        check_bf16_match(gpu_b, cpu_b, "b64_decode_splitk2 b=" + std::to_string(b), 2, 0.05f);
    }

    // Verify B=64 split_k=1 1Q fast path (tc_1q_kernel<false>) matches split_k=2.
    QsaAttnParams ap_sk1 = ap;
    ap_sk1.split_k = 1;
    ap_sk1.partial_acc = nullptr;
    ap_sk1.partial_m = nullptr;
    ap_sk1.partial_l = nullptr;
    qsa_sparse_attn_decode(ap_sk1, stream);
    const auto got_sk1 = d_out.download(stream);
    check_bf16_match(got_sk1, got_a, "b64_decode_splitk1_vs_splitk2", 1, 1e-2f);

    // 10x alternating A/B CUDA Graph coherence check for B=64 split_k=2.
    d_q.upload(h_qb, stream);
    d_g.upload(h_gb, stream);
    qsa_sparse_attn_decode(ap, stream);
    const auto got_b = d_out.download(stream);
    expect(got_a != got_b, "b64 decode graph: patterns A/B must differ");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    qsa_sparse_attn_decode(ap, stream);
    CUDA_OK(cudaStreamEndCapture(stream, &graph));
    CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    int bad = 0;
    for (int iter = 0; iter < 10; ++iter) {
        const bool is_a = (iter & 1) == 0;
        d_q.upload(is_a ? h_qa : h_qb, stream);
        d_g.upload(is_a ? h_ga : h_gb, stream);
        CUDA_OK(cudaGraphLaunch(exec, stream));
        if (d_out.download(stream) != (is_a ? got_a : got_b)) ++bad;
    }
    expect(bad == 0, "b64 decode splitk=2 graph coherence bad=" + std::to_string(bad));
    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));

    // 2. Overlapped launch (PDL) prefill 4Q test (M=608 >= 600 -> qsa_sparse_attn_prefill_4q_kernel):
    //    Verifies NA+LTC128B KV loads, 100 KiB SMEM carveout, and topk512 -> prefill_4q overlapped chain.
    constexpr int kM4q = 608;
    std::vector<int32_t> h_seq4(kM4q, 0), h_pos4(kM4q), h_vis4(kM4q);
    for (int t = 0; t < kM4q; ++t) {
        h_pos4[t] = t;
        h_vis4[t] = (t + 1) / kQsaCompressRatio;
    }
    std::vector<uint16_t> h_q4a(static_cast<size_t>(kM4q) * kQsaOProjWidth);
    std::vector<uint16_t> h_g4a(static_cast<size_t>(kM4q) * kQsaOProjWidth);
    std::vector<uint16_t> h_q4b(static_cast<size_t>(kM4q) * kQsaOProjWidth);
    std::vector<uint16_t> h_g4b(static_cast<size_t>(kM4q) * kQsaOProjWidth);
    for (size_t i = 0; i < h_q4a.size(); ++i) {
        const float v = dist(rng);
        h_q4a[i] = f32_to_bf16_bits(v + 0.3f);
        h_g4a[i] = f32_to_bf16_bits(v - 0.2f);
        h_q4b[i] = f32_to_bf16_bits(-v - 0.3f);
        h_g4b[i] = f32_to_bf16_bits(-v + 0.2f);
    }

    DevBuf<uint16_t> d_q4(h_q4a.size()), d_g4(h_g4a.size()), d_o4(h_q4a.size());
    DevBuf<int32_t> d_seq4(kM4q), d_pos4(kM4q), d_vis4(kM4q), d_bt4(1);
    DevBuf<int32_t> d_sel4(static_cast<size_t>(kM4q) * kQsaTopKBlocks);
    d_seq4.upload(h_seq4, stream);
    d_pos4.upload(h_pos4, stream);
    d_vis4.upload(h_vis4, stream);
    d_bt4.upload({0}, stream);

    QsaIndexParams ip4{};
    ip4.visible_blocks = d_vis4.ptr;
    ip4.selected_blocks = d_sel4.ptr;
    ip4.num_queries = kM4q;
    ip4.num_seqs = 1;
    ip4.num_pages = kNumPages;
    ip4.max_pages = 1;
    ip4.max_visible_blocks = kM4q / kQsaCompressRatio;
    ip4.logits_stride = kQsaTopKBlocks;

    QsaAttnParams ap4{};
    ap4.q = d_q4.ptr; ap4.gate = d_g4.ptr; ap4.main_kv_cache = d_kv.ptr;
    ap4.selected_blocks = d_sel4.ptr; ap4.block_table = d_bt4.ptr;
    ap4.seq_ids = d_seq4.ptr; ap4.positions = d_pos4.ptr; ap4.out = d_o4.ptr;
    ap4.num_queries = kM4q; ap4.num_seqs = 1;
    ap4.num_pages = kNumPages; ap4.max_pages = 1;
    ap4.split_k = 1; ap4.sm_scale = kQsaAttnScale;

    d_q4.upload(h_q4a, stream);
    d_g4.upload(h_g4a, stream);
    qsa_topk512(ip4, stream);
    qsa_sparse_attn_prefill(ap4, stream);
    const auto ref4_a = d_o4.download(stream);

    // Check CPU match on q = 0, 303, 607.
    const auto sel4_h = d_sel4.download(stream);
    const int32_t bt0 = 0;
    for (int q : {0, 303, 607}) {
        std::vector<float> qf(kQsaOProjWidth), gf(kQsaOProjWidth), of(kQsaOProjWidth);
        for (int i = 0; i < kQsaOProjWidth; ++i) {
            qf[i] = bf16_bits_to_f32(h_q4a[static_cast<size_t>(q) * kQsaOProjWidth + i]);
            gf[i] = bf16_bits_to_f32(h_g4a[static_cast<size_t>(q) * kQsaOProjWidth + i]);
        }
        sparse_attn_cpu(h_pos4[q], qf.data(), gf.data(), h_kv.data(), kNumPages,
                        &bt0, 1, sel4_h.data() + static_cast<size_t>(q) * kQsaTopKBlocks, of.data());
        std::vector<uint16_t> cpu_q(kQsaOProjWidth);
        for (int i = 0; i < kQsaOProjWidth; ++i) cpu_q[i] = f32_to_bf16_bits(of[i]);
        std::vector<uint16_t> gpu_q(
            ref4_a.begin() + static_cast<ptrdiff_t>(q) * kQsaOProjWidth,
            ref4_a.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaOProjWidth);
        check_bf16_match(gpu_q, cpu_q, "prefill_4q_pdl q=" + std::to_string(q), 2, 0.05f);
    }

    d_q4.upload(h_q4b, stream);
    d_g4.upload(h_g4b, stream);
    qsa_topk512(ip4, stream);
    qsa_sparse_attn_prefill(ap4, stream);
    const auto ref4_b = d_o4.download(stream);
    expect(ref4_a != ref4_b, "prefill_4q_pdl graph: patterns A/B must differ");

    cudaGraph_t g4 = nullptr;
    cudaGraphExec_t e4 = nullptr;
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    qsa_topk512(ip4, stream);
    qsa_sparse_attn_prefill(ap4, stream);
    CUDA_OK(cudaStreamEndCapture(stream, &g4));
    CUDA_OK(cudaGraphInstantiate(&e4, g4, nullptr, nullptr, 0));

    int bad4 = 0;
    for (int iter = 0; iter < 6; ++iter) {
        const bool is_a = (iter & 1) == 0;
        d_q4.upload(is_a ? h_q4a : h_q4b, stream);
        d_g4.upload(is_a ? h_g4a : h_g4b, stream);
        CUDA_OK(cudaGraphLaunch(e4, stream));
        if (d_o4.download(stream) != (is_a ? ref4_a : ref4_b)) ++bad4;
    }
    expect(bad4 == 0, "prefill_4q_pdl 6x graph coherence bad=" + std::to_string(bad4));
    CUDA_OK(cudaGraphExecDestroy(e4));
    CUDA_OK(cudaGraphDestroy(g4));
    std::cout << "[PASS] gpu_qsa_b64_decode_splitk2_and_prefill_pdl_parity\n";
}

void test_qsa_r2_stepmajor_indexer_383k_and_sk2_reduce_parity(cudaStream_t stream) {
    std::mt19937 rng(20260412);

    // 1. Step-major qsa_index_score check vs index_scores_cpu (peak VRAM < 1 MiB):
    //    - B=1 M=8 (same-seq 8Q)
    //    - B=2 M=8 (seq_ids=[0,1,0,1,0,1,0,1], reversed 2-page BT crossing 528, staggered vis>512 + vis==512 skipped, 10x graph)
    //    - B=4 M=16 (seq_ids=[0,1,2,3,...], 10x graph)
    //    - B=2 M=16 (seq_ids=[0,1,0,1,...], 8 queries/seq)
    //    - Ragged B=2 M=13 (seq 0 has 10 active queries > 8 multi-pass!, seq 1 has 3 queries)
    {
        std::uniform_real_distribution<float> idist(-2.0f, 2.0f);

        auto run_stepmajor_index_case = [&](const std::string& tag,
                                            int B,
                                            const std::vector<int32_t>& h_seq,
                                            const std::vector<int32_t>& h_vis,
                                            bool check_topk_after,
                                            bool test_graph_10x) {
            const int M = static_cast<int>(h_seq.size());
            constexpr int kMaxPages = 2;
            const int num_pages = B * kMaxPages;
            int max_vis = 0;
            for (int v : h_vis) max_vis = std::max(max_vis, v);
            const int stride = (max_vis + 7) & ~7;  // 32-byte aligned for LDG.256 / vector loads

            // Disjoint reversed 2-page block tables per sequence ([2*b+1, 2*b]) crossing block 528.
            std::vector<int32_t> h_bt(static_cast<size_t>(B) * kMaxPages);
            for (int b = 0; b < B; ++b) {
                h_bt[b * 2 + 0] = 2 * b + 1;
                h_bt[b * 2 + 1] = 2 * b + 0;
            }

            std::vector<uint8_t> h_ik_a(static_cast<size_t>(num_pages) * kQsaIndexKvPageBytes);
            std::vector<uint8_t> h_ik_b(static_cast<size_t>(num_pages) * kQsaIndexKvPageBytes);
            for (size_t i = 0; i < h_ik_a.size(); ++i) {
                h_ik_a[i] = f32_to_e4m3fn(idist(rng));
                h_ik_b[i] = f32_to_e4m3fn(idist(rng) + 0.45f);
            }
            std::vector<uint8_t> h_iq_a(static_cast<size_t>(M) * kQsaIndexHeads * kQsaIndexDim);
            std::vector<uint8_t> h_iq_b(static_cast<size_t>(M) * kQsaIndexHeads * kQsaIndexDim);
            for (size_t i = 0; i < h_iq_a.size(); ++i) {
                h_iq_a[i] = f32_to_e4m3fn(idist(rng));
                h_iq_b[i] = f32_to_e4m3fn(idist(rng) - 0.45f);
            }

            DevBuf<uint8_t> d_ik(h_ik_a.size());
            DevBuf<uint8_t> d_iq(h_iq_a.size());
            DevBuf<float> d_lg(static_cast<size_t>(M) * stride);
            DevBuf<int32_t> d_bt(h_bt.size()), d_seq(M), d_vis(M);
            DevBuf<int32_t> d_sel(static_cast<size_t>(M) * kQsaTopKBlocks);

            d_bt.upload(h_bt, stream);
            d_seq.upload(h_seq, stream);
            d_vis.upload(h_vis, stream);
            d_ik.upload(h_ik_a, stream);
            d_iq.upload(h_iq_a, stream);
            CUDA_OK(cudaMemsetAsync(d_lg.ptr, 0, d_lg.count * sizeof(float), stream));

            QsaIndexParams ip{};
            ip.iq = d_iq.ptr;
            ip.index_k_cache = d_ik.ptr;
            ip.block_table = d_bt.ptr;
            ip.seq_ids = d_seq.ptr;
            ip.visible_blocks = d_vis.ptr;
            ip.logits_workspace = d_lg.ptr;
            ip.selected_blocks = d_sel.ptr;
            ip.num_queries = M;
            ip.num_seqs = B;
            ip.num_pages = num_pages;
            ip.max_pages = kMaxPages;
            ip.max_visible_blocks = max_vis;
            ip.logits_stride = stride;

            qsa_index_score(ip, stream);
            const auto got_a = d_lg.download(stream);

            int bad = 0;
            float max_diff = 0.0f;
            std::vector<uint8_t> k_logical(static_cast<size_t>(max_vis) * kQsaIndexDim);
            for (int q = 0; q < M; ++q) {
                const int vis = h_vis[q];
                if (vis <= kQsaTopKBlocks) continue;  // skipped by qsa_index_score
                const int s = h_seq[q];
                for (int b = 0; b < vis; ++b) {
                    const int pp = h_bt[s * kMaxPages + b / kQsaBlocksPerPage];
                    const int po = b % kQsaBlocksPerPage;
                    const uint8_t* src = h_ik_a.data() +
                        (static_cast<size_t>(pp) * kQsaBlocksPerPage + po) * kQsaIndexDim;
                    std::copy_n(src, kQsaIndexDim,
                                k_logical.data() + static_cast<size_t>(b) * kQsaIndexDim);
                }
                std::vector<float> ref(vis);
                index_scores_cpu(vis,
                                 h_iq_a.data() + static_cast<size_t>(q) * kQsaIndexHeads * kQsaIndexDim,
                                 k_logical.data(),
                                 ref.data());
                for (int b = 0; b < vis; ++b) {
                    const float g = got_a[static_cast<size_t>(q) * stride + b];
                    const float d = std::fabs(g - ref[b]);
                    max_diff = std::max(max_diff, d);
                    if (d > 0.5f && d > 0.02f * std::fabs(ref[b])) {
                        if (bad < 5) {
                            std::cerr << "  [" << tag << "] q=" << q << " b=" << b
                                      << " got=" << g << " ref=" << ref[b] << " diff=" << d << "\n";
                        }
                        ++bad;
                    }
                }
            }
            expect(bad == 0,
                   tag + ": index_score parity bad=" + std::to_string(bad) +
                       " max_diff=" + std::to_string(max_diff));

            if (check_topk_after) {
                qsa_topk512(ip, stream);
                const auto sel_got = d_sel.download(stream);
                for (int q = 0; q < M; ++q) {
                    const int vis = h_vis[q];
                    std::vector<int32_t> ref_sel(kQsaTopKBlocks);
                    topk512_select_cpu(vis, got_a.data() + static_cast<size_t>(q) * stride,
                                       ref_sel.data());
                    std::sort(ref_sel.begin(), ref_sel.end());
                    std::vector<int32_t> got_q(
                        sel_got.begin() + static_cast<ptrdiff_t>(q) * kQsaTopKBlocks,
                        sel_got.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaTopKBlocks);
                    std::sort(got_q.begin(), got_q.end());
                    expect(got_q == ref_sel,
                           tag + ": topk512 after index_score q=" + std::to_string(q) +
                               " vis=" + std::to_string(vis));
                }
            }

            if (test_graph_10x) {
                d_ik.upload(h_ik_b, stream);
                d_iq.upload(h_iq_b, stream);
                CUDA_OK(cudaMemsetAsync(d_lg.ptr, 0, d_lg.count * sizeof(float), stream));
                qsa_index_score(ip, stream);
                const auto got_b = d_lg.download(stream);

                bool any_diff = false;
                for (int q = 0; q < M && !any_diff; ++q) {
                    if (h_vis[q] <= kQsaTopKBlocks) continue;
                    for (int b = 0; b < h_vis[q]; ++b) {
                        const size_t idx = static_cast<size_t>(q) * stride + b;
                        if (got_a[idx] != got_b[idx]) { any_diff = true; break; }
                    }
                }
                expect(any_diff, tag + ": graph patterns A/B must differ");

                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CUDA_OK(cudaStreamSynchronize(stream));
                CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                qsa_index_score(ip, stream);
                CUDA_OK(cudaStreamEndCapture(stream, &graph));
                CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                int gbad = 0;
                for (int iter = 0; iter < 10; ++iter) {
                    const bool is_a = (iter & 1) == 0;
                    d_ik.upload(is_a ? h_ik_a : h_ik_b, stream);
                    d_iq.upload(is_a ? h_iq_a : h_iq_b, stream);
                    CUDA_OK(cudaGraphLaunch(exec, stream));
                    const auto cur = d_lg.download(stream);
                    const auto& exp_v = is_a ? got_a : got_b;
                    for (int q = 0; q < M; ++q) {
                        if (h_vis[q] <= kQsaTopKBlocks) continue;
                        for (int b = 0; b < h_vis[q]; ++b) {
                            const size_t idx = static_cast<size_t>(q) * stride + b;
                            if (cur[idx] != exp_v[idx]) { ++gbad; break; }
                        }
                    }
                }
                expect(gbad == 0, tag + ": 10x graph coherence bad=" + std::to_string(gbad));
                CUDA_OK(cudaGraphExecDestroy(exec));
                CUDA_OK(cudaGraphDestroy(graph));
            }
        };

        // B=1 M=8 (same-seq 8Q)
        run_stepmajor_index_case("r2_idx_B1_M8", 1,
                                 {0, 0, 0, 0, 0, 0, 0, 0},
                                 {531, 533, 536, 540, 543, 547, 551, 555},
                                 false, false);

        // B=2 M=8 (step-major, reversed 2-page BT crossing 528, staggered vis>512 + q0 vis==512 skipped, 10x graph)
        run_stepmajor_index_case("r2_idx_B2_M8_stepmajor", 2,
                                 {0, 1, 0, 1, 0, 1, 0, 1},
                                 {512, 533, 535, 540, 541, 548, 553, 557},
                                 true, true);

        // B=4 M=16 (step-major, 4 queries/seq, 10x graph)
        run_stepmajor_index_case("r2_idx_B4_M16_stepmajor", 4,
                                 {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
                                 {530, 531, 532, 533, 536, 537, 538, 539,
                                  542, 543, 544, 545, 550, 551, 552, 553},
                                 false, true);

        // B=2 M=16 (step-major, 8 queries/seq)
        run_stepmajor_index_case("r2_idx_B2_M16_stepmajor", 2,
                                 {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
                                 {529, 530, 533, 534, 537, 538, 541, 542,
                                  545, 546, 549, 550, 553, 554, 557, 558},
                                 false, false);

        // Ragged B=2 M=13 (seq 0 has 10 active queries > 8 -> multi-pass!, seq 1 has 3 queries)
        run_stepmajor_index_case("r2_idx_B2_M13_ragged_multipass", 2,
                                 {0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0},
                                 {530, 532, 535, 537, 540, 542, 545, 547, 549, 551, 553, 555, 557},
                                 false, false);

        std::cout << "[PASS] gpu_qsa_r2_stepmajor_index_score_parity_and_10x_graphs\n";
    }

    // 2. qsa_topk512 at vis = 60000 (240K ctx) and vis = 96003 (384K ctx, non-mult-of-4096!):
    //    random scores, high-tie cutoff, all-zeros, mixed ReLU/NaN + 6x alternating CUDA Graph (< 2 MiB VRAM).
    for (int vis : {60000, 96003}) {
        constexpr int kQ = 4;
        const int stride = (vis + 7) & ~7;  // 32-byte aligned row stride
        std::vector<float> h_lg_a(static_cast<size_t>(kQ) * stride, 0.0f);
        std::vector<float> h_lg_b(static_cast<size_t>(kQ) * stride, 0.0f);
        auto row_a = [&](int q) { return h_lg_a.data() + static_cast<size_t>(q) * stride; };
        auto row_b = [&](int q) { return h_lg_b.data() + static_cast<size_t>(q) * stride; };

        std::uniform_real_distribution<float> ud(-5.0f, 15.0f);
        // q=0: random scores with winners placed inside the unaligned final tail.
        for (int i = 0; i < vis; ++i) row_a(0)[i] = ud(rng);
        for (int k = 0; k < 7; ++k) row_a(0)[vis - 1 - k] = 25.0f + 0.05f * static_cast<float>(k);

        // q=1: high-tie cutoff (250 strict winners + 3500 exact ties at 50.0f spanning end of array).
        for (int i = 0; i < vis; ++i) row_a(1)[i] = -2.0f - 1e-5f * static_cast<float>(i & 1023);
        for (int i = 0; i < 3500; ++i) row_a(1)[(i * 27 + 5) % vis] = 50.0f;
        for (int i = 0; i < 250; ++i) row_a(1)[(i * 383 + 11) % vis] = 75.0f + 0.01f * static_cast<float>(i);
        row_a(1)[vis - 1] = 50.0f;

        // q=2: all-zeros (deterministic ascending 0..511).
        for (int i = 0; i < vis; ++i) row_a(2)[i] = 0.0f;

        // q=3: ReLU-sparse zeros + cutoff ties + -0.0f + NaN + random.
        for (int i = 0; i < vis; ++i) {
            row_a(3)[i] = ((i % 5) == 0) ? 0.0f : std::fmax(0.0f, ud(rng));
        }
        for (int i = 0; i < 1500; ++i) row_a(3)[(i * 61 + 3) % vis] = 12.25f;
        row_a(3)[7] = -0.0f;
        row_a(3)[9] = std::numeric_limits<float>::quiet_NaN();
        row_a(3)[vis - 2] = std::numeric_limits<float>::quiet_NaN();

        // Pattern B: reversed + offset scores for CUDA Graph overwrite coherence.
        for (int q = 0; q < kQ; ++q) {
            for (int i = 0; i < vis; ++i) {
                row_b(q)[i] = (q == 2)
                    ? static_cast<float>(i % 97)
                    : (row_a(q)[vis - 1 - i] + 0.25f * static_cast<float>(q + 1));
            }
        }

        DevBuf<float> d_lg(h_lg_a.size());
        DevBuf<int32_t> d_vis(kQ), d_sel(static_cast<size_t>(kQ) * kQsaTopKBlocks);
        d_vis.upload(std::vector<int32_t>(kQ, vis), stream);

        QsaIndexParams ip{};
        ip.logits_workspace = d_lg.ptr;
        ip.visible_blocks = d_vis.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = kQ;
        ip.logits_stride = stride;
        ip.max_visible_blocks = vis;

        d_lg.upload(h_lg_a, stream);
        qsa_topk512(ip, stream);
        const auto got_a = d_sel.download(stream);

        for (int q = 0; q < kQ; ++q) {
            std::vector<int32_t> ref(kQsaTopKBlocks);
            topk512_select_cpu(vis, row_a(q), ref.data());
            std::sort(ref.begin(), ref.end());
            std::vector<int32_t> got_q(
                got_a.begin() + static_cast<ptrdiff_t>(q) * kQsaTopKBlocks,
                got_a.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaTopKBlocks);
            expect(got_q == ref,
                   "r2_topk512 vis=" + std::to_string(vis) + " q=" + std::to_string(q) +
                       " exact canonical match");
        }

        d_lg.upload(h_lg_b, stream);
        qsa_topk512(ip, stream);
        const auto got_b = d_sel.download(stream);
        expect(got_a != got_b, "r2_topk512 vis=" + std::to_string(vis) + " graph patterns must differ");
        for (int q = 0; q < kQ; ++q) {
            std::vector<int32_t> ref(kQsaTopKBlocks);
            topk512_select_cpu(vis, row_b(q), ref.data());
            std::sort(ref.begin(), ref.end());
            std::vector<int32_t> got_q(
                got_b.begin() + static_cast<ptrdiff_t>(q) * kQsaTopKBlocks,
                got_b.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaTopKBlocks);
            expect(got_q == ref,
                   "r2_topk512 pattern B vis=" + std::to_string(vis) + " q=" + std::to_string(q));
        }

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        qsa_topk512(ip, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int bad = 0;
        for (int iter = 0; iter < 6; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_lg.upload(is_a ? h_lg_a : h_lg_b, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_sel.download(stream) != (is_a ? got_a : got_b)) ++bad;
        }
        expect(bad == 0,
               "r2_topk512 vis=" + std::to_string(vis) + " 6x graph coherence bad=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::cout << "[PASS] gpu_qsa_r2_topk512_large (vis=" << vis << ", 6x alternating graph)\n";
    }

    // 3. qsa_sparse_attn_decode at B=32 & B=64 (split_k=2 -> reduce_sk2_kernel) with mixed pos
    //    including pos=0,1,2,3,4 (empty split 1 / empty split 0!) and pos=2115 (crossing page 0->1),
    //    verified vs sparse_attn_cpu and split_k=1 (~6 MiB VRAM).
    {
        constexpr int kNumPages = 2;
        constexpr int kMaxPages = 2;
        std::normal_distribution<float> fdist(0.0f, 0.35f);

        std::vector<uint8_t> h_kv(static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes, 0);
        for (int pp = 0; pp < kNumPages; ++pp) {
            for (int t = 0; t < kQsaPageSize; ++t) {
                for (int h = 0; h < kQsaNumKVHeads; ++h) {
                    uint8_t* entry = h_kv.data() +
                        (static_cast<size_t>(pp) * kQsaPageSize + t) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                        static_cast<size_t>(h) * kQsaNvfp4EntryBytes;
                    for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                        entry[kQsaNvfp4DataBytes + g] =
                            f32_to_e4m3fn(0.25f + 0.125f * ((pp * 3 + t + g) & 3));
                        entry[kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + g] =
                            f32_to_e4m3fn(0.25f + 0.125f * ((pp * 5 + t + g + h) & 3));
                        for (int b = 0; b < 8; ++b) {
                            const uint8_t lo = static_cast<uint8_t>((pp * 7 + t * 3 + g * 5 + b) & 0x0F);
                            const uint8_t hi = static_cast<uint8_t>((pp * 5 + t * 7 + g * 3 + b + 1) & 0x0F);
                            entry[g * 8 + b] = static_cast<uint8_t>(lo | (hi << 4));
                            entry[kQsaNvfp4HalfBytes + g * 8 + b] = static_cast<uint8_t>(hi | (lo << 4));
                        }
                    }
                }
            }
        }
        DevBuf<uint8_t> d_kv(h_kv.size());
        d_kv.upload(h_kv, stream);

        for (int B : {32, 64}) {
            constexpr int kSk = 2;
            expect(qsa_effective_split_k(B, kSk) == 2,
                   "r2_sk2 B=" + std::to_string(B) + " eff_sk == 2");
            if (B == 32) {
                expect(qsa_effective_split_k(32, qsa_default_split_k(32)) == 2,
                       "r2_sk2 B=32 default eff_sk == 2");
            }

            std::vector<int32_t> h_bt(static_cast<size_t>(B) * kMaxPages);
            std::vector<int32_t> h_seq(B), h_pos(B);
            std::vector<int32_t> h_sel(static_cast<size_t>(B) * kQsaTopKBlocks, -1);

            const std::array<int, 13> edge_pos = {
                0, 1, 2, 3, 4, 5, 6, 7, 2114, 2115, 2116, 2117, 2118};
            const std::array<int, 10> extra_pos = {
                0, 1, 2, 3, 4, 15, 35, 2048, 2115, 2125};

            for (int b = 0; b < B; ++b) {
                h_bt[b * 2 + 0] = (b & 1) ? 1 : 0;
                h_bt[b * 2 + 1] = (b & 1) ? 0 : 1;
                h_seq[b] = b;
                h_pos[b] = (b < static_cast<int>(edge_pos.size()))
                    ? edge_pos[b]
                    : extra_pos[(b - static_cast<int>(edge_pos.size())) % extra_pos.size()];
                const int vis = (h_pos[b] + 1) / kQsaCompressRatio;
                const int chosen = std::min(vis, kQsaTopKBlocks);
                for (int i = 0; i < chosen; ++i) {
                    if (vis <= kQsaTopKBlocks) {
                        h_sel[static_cast<size_t>(b) * kQsaTopKBlocks + i] = i;
                    } else {
                        // Ensure logical block 528+ on page 1 is always selected for pos >= 2115!
                        h_sel[static_cast<size_t>(b) * kQsaTopKBlocks + i] =
                            (i < 500) ? i : (vis - 12 + (i - 500));
                    }
                }
            }

            std::vector<uint16_t> h_qa(static_cast<size_t>(B) * kQsaOProjWidth);
            std::vector<uint16_t> h_ga(static_cast<size_t>(B) * kQsaOProjWidth);
            std::vector<uint16_t> h_qb(static_cast<size_t>(B) * kQsaOProjWidth);
            std::vector<uint16_t> h_gb(static_cast<size_t>(B) * kQsaOProjWidth);
            for (size_t i = 0; i < h_qa.size(); ++i) {
                h_qa[i] = f32_to_bf16_bits(fdist(rng) + 0.3f);
                h_ga[i] = f32_to_bf16_bits(fdist(rng) * 1.5f);
                h_qb[i] = f32_to_bf16_bits(fdist(rng) - 0.3f);
                h_gb[i] = f32_to_bf16_bits(-fdist(rng) * 1.5f);
            }

            DevBuf<uint16_t> d_q(h_qa.size()), d_g(h_ga.size()), d_out(h_qa.size());
            DevBuf<int32_t> d_sel(h_sel.size()), d_bt(h_bt.size()), d_seq(B), d_pos(B);
            const size_t qhs = static_cast<size_t>(B) * kQsaNumQHeads * static_cast<size_t>(kSk);
            DevBuf<float> d_pacc(qhs * kQsaHeadDim), d_pm(qhs), d_pl(qhs);

            d_sel.upload(h_sel, stream);
            d_bt.upload(h_bt, stream);
            d_seq.upload(h_seq, stream);
            d_pos.upload(h_pos, stream);
            d_q.upload(h_qa, stream);
            d_g.upload(h_ga, stream);

            QsaAttnParams ap{};
            ap.q = d_q.ptr; ap.gate = d_g.ptr; ap.main_kv_cache = d_kv.ptr;
            ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
            ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_out.ptr;
            ap.partial_acc = d_pacc.ptr; ap.partial_m = d_pm.ptr; ap.partial_l = d_pl.ptr;
            ap.num_queries = B; ap.num_seqs = B;
            ap.num_pages = kNumPages; ap.max_pages = kMaxPages;
            ap.split_k = kSk; ap.sm_scale = kQsaAttnScale;

            qsa_sparse_attn_decode(ap, stream);
            const auto got_sk2 = d_out.download(stream);

            // Cross-check ALL B queries against split_k=1 fast path.
            QsaAttnParams ap_sk1 = ap;
            ap_sk1.split_k = 1;
            ap_sk1.partial_acc = nullptr;
            ap_sk1.partial_m = nullptr;
            ap_sk1.partial_l = nullptr;
            qsa_sparse_attn_decode(ap_sk1, stream);
            const auto got_sk1 = d_out.download(stream);
            check_bf16_match(got_sk2, got_sk1,
                             "r2_sk2 B=" + std::to_string(B) + " sk2_vs_sk1", 1, 1e-2f);

            // Cross-check all edge positions (0..7, 2114..2118) + upper-half / tail queries vs sparse_attn_cpu.
            std::vector<int> check_bs = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, B / 2, B - 2, B - 1};
            for (int b : check_bs) {
                std::vector<float> qf(kQsaOProjWidth), gf(kQsaOProjWidth), of(kQsaOProjWidth);
                for (int i = 0; i < kQsaOProjWidth; ++i) {
                    qf[i] = bf16_bits_to_f32(h_qa[static_cast<size_t>(b) * kQsaOProjWidth + i]);
                    gf[i] = bf16_bits_to_f32(h_ga[static_cast<size_t>(b) * kQsaOProjWidth + i]);
                }
                sparse_attn_cpu(h_pos[b], qf.data(), gf.data(), h_kv.data(), kNumPages,
                                h_bt.data() + static_cast<size_t>(b) * kMaxPages, kMaxPages,
                                h_sel.data() + static_cast<size_t>(b) * kQsaTopKBlocks, of.data());
                std::vector<uint16_t> cpu_b(kQsaOProjWidth);
                for (int i = 0; i < kQsaOProjWidth; ++i) cpu_b[i] = f32_to_bf16_bits(of[i]);
                std::vector<uint16_t> gpu_b(
                    got_sk2.begin() + static_cast<ptrdiff_t>(b) * kQsaOProjWidth,
                    got_sk2.begin() + static_cast<ptrdiff_t>(b + 1) * kQsaOProjWidth);
                check_bf16_match(gpu_b, cpu_b,
                                 "r2_sk2 B=" + std::to_string(B) + " b=" + std::to_string(b) +
                                     " pos=" + std::to_string(h_pos[b]),
                                 2, 0.05f);
            }

            // 6x alternating Pattern A/B CUDA Graph coherence for B=64 mixed-pos sk2.
            if (B == 64) {
                d_q.upload(h_qb, stream);
                d_g.upload(h_gb, stream);
                qsa_sparse_attn_decode(ap, stream);
                const auto got_b = d_out.download(stream);
                expect(got_sk2 != got_b, "r2_sk2 B=64 graph patterns A/B must differ");

                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CUDA_OK(cudaStreamSynchronize(stream));
                CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                qsa_sparse_attn_decode(ap, stream);
                CUDA_OK(cudaStreamEndCapture(stream, &graph));
                CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                int bad = 0;
                for (int iter = 0; iter < 6; ++iter) {
                    const bool is_a = (iter & 1) == 0;
                    d_q.upload(is_a ? h_qa : h_qb, stream);
                    d_g.upload(is_a ? h_ga : h_gb, stream);
                    CUDA_OK(cudaGraphLaunch(exec, stream));
                    if (d_out.download(stream) != (is_a ? got_sk2 : got_b)) ++bad;
                }
                expect(bad == 0, "r2_sk2 B=64 mixed-pos 6x graph coherence bad=" + std::to_string(bad));
                CUDA_OK(cudaGraphExecDestroy(exec));
                CUDA_OK(cudaGraphDestroy(graph));
            }
            std::cout << "[PASS] gpu_qsa_r2_decode_sk2_mixed_pos (B=" << B
                      << ", split_k=2, pos={0..7,2114..2118})\n";
        }
    }
}

void test_qsa_r3_parallel_verify_multistep_and_topk_pingpong(cudaStream_t stream) {
    std::mt19937 rng(20260413);

    // ------------------------------------------------------------------------
    // A. Parallel 256T launch_qsa_prepare_verify_multistep GPU correctness check:
    //    Verified bit-exact (std::memcmp == 0) vs step-by-step serial GPU
    //    reference (verify_steps=1 loop with gather/snapshot/scatter) on:
    //      q_out, gate_out, iq_out, main_kv_cache, index_k_cache,
    //      ALL S-1 snapshots in raw_tail_{k,pos}_pool, AND final ring!
    //    Also cross-checked against qsa_prepare_verify_multistep_cpu.
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxCtx = 4300;
        std::vector<uint16_t> h_rope(static_cast<size_t>(kMaxCtx) * kQsaRopeDim);
        build_mrope_table_cpu(kMaxCtx, h_rope.data());
        DevBuf<uint16_t> d_rope(h_rope.size());
        d_rope.upload(h_rope, stream);

        std::normal_distribution<float> dist(0.0f, 0.7f);
        std::vector<uint16_t> h_qn(kQsaHeadDim), h_kn(kQsaHeadDim);
        std::vector<uint16_t> h_iqn(kQsaIndexDim), h_ikn(kQsaIndexDim);
        for (auto& v : h_qn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
        for (auto& v : h_kn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
        for (auto& v : h_iqn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
        for (auto& v : h_ikn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
        DevBuf<uint16_t> d_qn(kQsaHeadDim), d_kn(kQsaHeadDim);
        DevBuf<uint16_t> d_iqn(kQsaIndexDim), d_ikn(kQsaIndexDim);
        d_qn.upload(h_qn, stream);
        d_kn.upload(h_kn, stream);
        d_iqn.upload(h_iqn, stream);
        d_ikn.upload(h_ikn, stream);

        auto expect_memcmp_eq = [&](const void* got, const void* ref, size_t nbytes,
                                    const std::string& label) {
            expect(std::memcmp(got, ref, nbytes) == 0, label + " (memcmp != 0)");
        };

        auto run_r3_verify_case = [&](const std::string& tag,
                                      int B,
                                      int S,
                                      const std::vector<int32_t>& start_pos,
                                      const std::vector<int32_t>& state_idx,
                                      const std::vector<uint8_t>& has_init,
                                      int snap_base,
                                      int snap_stride,
                                      bool is_2d,
                                      bool use_tail_pos_pool,
                                      int extra_pos_stride) {
            const int M = B * S;
            const int pos_stride = M + extra_pos_stride;
            const int num_pages = 2 * B;
            const int max_pages = 2;
            const int total_slots =
                std::max(10, std::max(0, snap_base) + B * std::max(1, snap_stride) + 2);
            const size_t k_ring_elems = static_cast<size_t>(kQsaCompressRatio) * kQsaIndexDim;
            const size_t pos_ring_elems = static_cast<size_t>(kQsaCompressRatio) * 3u;

            std::vector<uint16_t> h_qkv(static_cast<size_t>(M) * kQsaQkvWidth);
            std::vector<uint16_t> h_idx(static_cast<size_t>(M) * kQsaIndexQkvWidth);
            for (auto& v : h_qkv) v = f32_to_bf16_bits(dist(rng));
            for (auto& v : h_idx) v = f32_to_bf16_bits(dist(rng));

            std::vector<int32_t> h_final_sl(B);
            std::vector<int32_t> h_bt(static_cast<size_t>(B) * max_pages);
            for (int b = 0; b < B; ++b) {
                h_final_sl[b] = start_pos[b] + S;
                h_bt[b * max_pages + 0] = 2 * b + 1;
                h_bt[b * max_pages + 1] = 2 * b + 0;
            }
            std::vector<int64_t> h_pos(
                is_2d ? static_cast<size_t>(3 * pos_stride) : static_cast<size_t>(M), 0);
            for (int t = 0; t < S; ++t) {
                for (int b = 0; b < B; ++b) {
                    const int tok = t * B + b;
                    const int64_t lp = static_cast<int64_t>(start_pos[b] + t);
                    if (is_2d) {
                        h_pos[0 * pos_stride + tok] = lp;
                        h_pos[1 * pos_stride + tok] = (lp * 3 + 5 + b) % (kMaxCtx - 1);
                        h_pos[2 * pos_stride + tok] = (lp * 7 + 11 + b) % (kMaxCtx - 1);
                    } else {
                        h_pos[tok] = lp;
                    }
                }
            }
            std::vector<uint16_t> h_init_tk(static_cast<size_t>(total_slots) * k_ring_elems);
            std::vector<int64_t> h_init_tp(static_cast<size_t>(total_slots) * pos_ring_elems);
            for (auto& v : h_init_tk) v = f32_to_bf16_bits(dist(rng));
            for (size_t i = 0; i < h_init_tp.size(); ++i) {
                h_init_tp[i] = static_cast<int64_t>((i * 19 + 3) % (kMaxCtx - 1));
            }

            // 1. Parallel multi-step GPU launch.
            const size_t q_elems = static_cast<size_t>(M) * kQsaOProjWidth;
            const size_t iq_elems = static_cast<size_t>(M) * kQsaIndexHeads * kQsaIndexDim;
            const size_t mkv_bytes = static_cast<size_t>(num_pages) * kQsaMainKvPageBytes;
            const size_t ikv_bytes = static_cast<size_t>(num_pages) * kQsaIndexKvPageBytes;

            DevBuf<uint16_t> d_qkv(h_qkv.size()), d_idx(h_idx.size());
            DevBuf<int64_t> d_pos(h_pos.size()), d_tp(h_init_tp.size());
            DevBuf<int32_t> d_fsl(B), d_bt(h_bt.size()), d_si(B);
            DevBuf<uint8_t> d_hi(B), d_iq(iq_elems), d_mkv(mkv_bytes), d_ikv(ikv_bytes);
            DevBuf<uint16_t> d_q(q_elems), d_g(q_elems), d_tk(h_init_tk.size());

            d_qkv.upload(h_qkv, stream);
            d_idx.upload(h_idx, stream);
            d_pos.upload(h_pos, stream);
            d_fsl.upload(h_final_sl, stream);
            d_bt.upload(h_bt, stream);
            d_si.upload(state_idx, stream);
            d_hi.upload(has_init, stream);
            d_tk.upload(h_init_tk, stream);
            d_tp.upload(h_init_tp, stream);
            CUDA_OK(cudaMemsetAsync(d_q.ptr, 0xAA, q_elems * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_g.ptr, 0xBB, q_elems * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_iq.ptr, 0xCC, iq_elems, stream));
            CUDA_OK(cudaMemsetAsync(d_mkv.ptr, 0x55, mkv_bytes, stream));
            CUDA_OK(cudaMemsetAsync(d_ikv.ptr, 0x33, ikv_bytes, stream));

            const bool pass_tp = is_2d && use_tail_pos_pool;
            QsaPrepareVerifyMultistepParams gp{};
            gp.qkv = d_qkv.ptr;
            gp.index_qk = d_idx.ptr;
            gp.positions = d_pos.ptr;
            gp.final_seq_lens = d_fsl.ptr;
            gp.block_table = d_bt.ptr;
            gp.state_indices = d_si.ptr;
            gp.has_initial_states = d_hi.ptr;
            gp.rope_table = d_rope.ptr;
            gp.q_norm_w = d_qn.ptr;
            gp.k_norm_w = d_kn.ptr;
            gp.iq_norm_w = d_iqn.ptr;
            gp.ik_norm_w = d_ikn.ptr;
            gp.q_out = d_q.ptr;
            gp.gate_out = d_g.ptr;
            gp.iq_out = d_iq.ptr;
            gp.main_kv_cache = d_mkv.ptr;
            gp.index_k_cache = d_ikv.ptr;
            gp.raw_tail_k_pool = d_tk.ptr;
            gp.raw_tail_pos_pool = pass_tp ? d_tp.ptr : nullptr;
            gp.num_seqs = B;
            gp.verify_steps = S;
            gp.snap_base_slot = snap_base;
            gp.snap_stride = snap_stride;
            gp.positions_stride = pos_stride;
            gp.num_pages = num_pages;
            gp.max_pages = max_pages;
            gp.max_context = kMaxCtx;
            gp.eps = kQsaRmsEps;
            gp.is_2d_mrope = is_2d;

            launch_qsa_prepare_verify_multistep(gp, stream);
            const auto got_q = d_q.download(stream);
            const auto got_g = d_g.download(stream);
            const auto got_iq = d_iq.download(stream);
            const auto got_mkv = d_mkv.download(stream);
            const auto got_ikv = d_ikv.download(stream);
            const auto got_tk = d_tk.download(stream);
            const auto got_tp = d_tp.download(stream);

            // 2. Serial step-by-step GPU reference (verify_steps=1 loop with gather/snapshot/scatter).
            std::vector<uint16_t> ser_tk_pool = h_init_tk;
            std::vector<int64_t> ser_tp_pool = h_init_tp;
            std::vector<uint16_t> dense_k(static_cast<size_t>(B) * k_ring_elems, 0);
            std::vector<int64_t> dense_p(static_cast<size_t>(B) * pos_ring_elems, 0);
            for (int b = 0; b < B; ++b) {
                const int slot = state_idx[b];
                if (slot >= 0 && has_init[b] != 0u) {
                    std::copy_n(h_init_tk.data() + static_cast<size_t>(slot) * k_ring_elems,
                                k_ring_elems, dense_k.data() + static_cast<size_t>(b) * k_ring_elems);
                    if (pass_tp) {
                        std::copy_n(h_init_tp.data() + static_cast<size_t>(slot) * pos_ring_elems,
                                    pos_ring_elems,
                                    dense_p.data() + static_cast<size_t>(b) * pos_ring_elems);
                    }
                }
            }
            DevBuf<uint16_t> ds_tk(dense_k.size());
            DevBuf<int64_t> ds_tp(dense_p.size());
            DevBuf<int32_t> ds_sl(B);
            DevBuf<int64_t> ds_pos(is_2d ? static_cast<size_t>(3 * B) : static_cast<size_t>(B));
            ds_tk.upload(dense_k, stream);
            ds_tp.upload(dense_p, stream);
            CUDA_OK(cudaMemsetAsync(d_q.ptr, 0xAA, q_elems * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_g.ptr, 0xBB, q_elems * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_iq.ptr, 0xCC, iq_elems, stream));
            CUDA_OK(cudaMemsetAsync(d_mkv.ptr, 0x55, mkv_bytes, stream));
            CUDA_OK(cudaMemsetAsync(d_ikv.ptr, 0x33, ikv_bytes, stream));

            std::vector<int32_t> step_sl(B);
            std::vector<int64_t> step_pos(ds_pos.count);
            for (int t = 0; t < S; ++t) {
                const size_t tok_off = static_cast<size_t>(t) * static_cast<size_t>(B);
                for (int b = 0; b < B; ++b) {
                    step_sl[b] = h_final_sl[b] - (S - 1 - t);
                    if (is_2d) {
                        step_pos[0 * B + b] = h_pos[0 * pos_stride + tok_off + b];
                        step_pos[1 * B + b] = h_pos[1 * pos_stride + tok_off + b];
                        step_pos[2 * B + b] = h_pos[2 * pos_stride + tok_off + b];
                    } else {
                        step_pos[b] = h_pos[tok_off + b];
                    }
                }
                ds_sl.upload(step_sl, stream);
                ds_pos.upload(step_pos, stream);

                QsaPrepareVerifyMultistepParams sp = gp;
                sp.qkv = d_qkv.ptr + tok_off * kQsaQkvWidth;
                sp.index_qk = d_idx.ptr + tok_off * kQsaIndexQkvWidth;
                sp.positions = ds_pos.ptr;
                sp.final_seq_lens = ds_sl.ptr;
                sp.state_indices = nullptr;
                sp.has_initial_states = nullptr;
                sp.q_out = d_q.ptr + tok_off * kQsaOProjWidth;
                sp.gate_out = d_g.ptr + tok_off * kQsaOProjWidth;
                sp.iq_out = d_iq.ptr + tok_off * kQsaIndexHeads * kQsaIndexDim;
                sp.raw_tail_k_pool = ds_tk.ptr;
                sp.raw_tail_pos_pool = pass_tp ? ds_tp.ptr : nullptr;
                sp.verify_steps = 1;
                sp.snap_base_slot = -1;
                sp.snap_stride = 0;
                sp.positions_stride = B;

                launch_qsa_prepare_verify_multistep(sp, stream);
                if (snap_base >= 0 && t < S - 1) {
                    const auto cur_tk = ds_tk.download(stream);
                    const auto cur_tp = pass_tp ? ds_tp.download(stream) : std::vector<int64_t>{};
                    for (int b = 0; b < B; ++b) {
                        const int dst_slot = snap_base + b * snap_stride + t;
                        std::copy_n(cur_tk.data() + static_cast<size_t>(b) * k_ring_elems,
                                    k_ring_elems,
                                    ser_tk_pool.data() + static_cast<size_t>(dst_slot) * k_ring_elems);
                        if (pass_tp) {
                            std::copy_n(cur_tp.data() + static_cast<size_t>(b) * pos_ring_elems,
                                        pos_ring_elems,
                                        ser_tp_pool.data() + static_cast<size_t>(dst_slot) * pos_ring_elems);
                        }
                    }
                }
            }
            {
                const auto cur_tk = ds_tk.download(stream);
                const auto cur_tp = pass_tp ? ds_tp.download(stream) : std::vector<int64_t>{};
                for (int b = 0; b < B; ++b) {
                    const int slot = state_idx[b];
                    if (slot < 0) continue;
                    std::copy_n(cur_tk.data() + static_cast<size_t>(b) * k_ring_elems,
                                k_ring_elems,
                                ser_tk_pool.data() + static_cast<size_t>(slot) * k_ring_elems);
                    if (pass_tp) {
                        std::copy_n(cur_tp.data() + static_cast<size_t>(b) * pos_ring_elems,
                                    pos_ring_elems,
                                    ser_tp_pool.data() + static_cast<size_t>(slot) * pos_ring_elems);
                    }
                }
            }

            const auto ser_q = d_q.download(stream);
            const auto ser_g = d_g.download(stream);
            const auto ser_iq = d_iq.download(stream);
            const auto ser_mkv = d_mkv.download(stream);
            const auto ser_ikv = d_ikv.download(stream);

            expect_memcmp_eq(got_q.data(), ser_q.data(), got_q.size() * sizeof(uint16_t), tag + " q_out");
            expect_memcmp_eq(got_g.data(), ser_g.data(), got_g.size() * sizeof(uint16_t), tag + " gate_out");
            expect_memcmp_eq(got_iq.data(), ser_iq.data(), got_iq.size(), tag + " iq_out");
            expect_memcmp_eq(got_mkv.data(), ser_mkv.data(), got_mkv.size(), tag + " main_kv_cache");
            expect_memcmp_eq(got_ikv.data(), ser_ikv.data(), got_ikv.size(), tag + " index_k_cache");
            expect_memcmp_eq(got_tk.data(), ser_tk_pool.data(),
                             got_tk.size() * sizeof(uint16_t), tag + " raw_tail_k_pool");
            expect_memcmp_eq(got_tp.data(), ser_tp_pool.data(),
                             got_tp.size() * sizeof(int64_t), tag + " raw_tail_pos_pool");

            // 3. Cross-check against CPU reference.
            std::vector<uint16_t> cpu_q(q_elems, 0xAAAAu), cpu_g(q_elems, 0xBBBBu);
            std::vector<uint8_t> cpu_iq(iq_elems, 0xCCu);
            std::vector<uint8_t> cpu_mkv(mkv_bytes, 0x55u), cpu_ikv(ikv_bytes, 0x33u);
            std::vector<uint16_t> cpu_tk = h_init_tk;
            std::vector<int64_t> cpu_tp = h_init_tp;
            QsaPrepareVerifyCpuParams cp{};
            cp.qkv = h_qkv.data();
            cp.index_qk = h_idx.data();
            cp.positions = h_pos.data();
            cp.final_seq_lens = h_final_sl.data();
            cp.block_table = h_bt.data();
            cp.state_indices = state_idx.data();
            cp.has_initial_states = has_init.data();
            cp.rope_table = h_rope.data();
            cp.q_norm_w = h_qn.data();
            cp.k_norm_w = h_kn.data();
            cp.iq_norm_w = h_iqn.data();
            cp.ik_norm_w = h_ikn.data();
            cp.q_out = cpu_q.data();
            cp.gate_out = cpu_g.data();
            cp.iq_out = cpu_iq.data();
            cp.main_kv_cache = cpu_mkv.data();
            cp.index_k_cache = cpu_ikv.data();
            cp.raw_tail_k_pool = cpu_tk.data();
            cp.raw_tail_pos_pool = pass_tp ? cpu_tp.data() : nullptr;
            cp.num_seqs = B;
            cp.verify_steps = S;
            cp.snap_base_slot = snap_base;
            cp.snap_stride = snap_stride;
            cp.positions_stride = pos_stride;
            cp.num_pages = num_pages;
            cp.max_pages = max_pages;
            cp.max_context = kMaxCtx;
            cp.eps = kQsaRmsEps;
            cp.is_2d_mrope = is_2d;
            qsa_prepare_verify_multistep_cpu(cp);

            // GPU-vs-GPU (parallel vs step-by-step serial) already verified 0-ULP bit-exact above;
            // GPU-vs-CPU allows 2 BF16 ULP for rsqrtf/fmaf + RoPE cancellation rounding.
            check_bf16_match(got_q, cpu_q, tag + " q_out vs cpu", 2, 5e-3f);
            expect_memcmp_eq(got_g.data(), cpu_g.data(), got_g.size() * sizeof(uint16_t), tag + " gate_out vs cpu");
            expect_memcmp_eq(got_tk.data(), cpu_tk.data(),
                             got_tk.size() * sizeof(uint16_t), tag + " raw_tail_k_pool vs cpu");
            expect_memcmp_eq(got_tp.data(), cpu_tp.data(),
                             got_tp.size() * sizeof(int64_t), tag + " raw_tail_pos_pool vs cpu");
            int iq_bad = 0;
            for (size_t i = 0; i < got_iq.size(); ++i) {
                if (std::fabs(e4m3fn_to_f32(got_iq[i]) - e4m3fn_to_f32(cpu_iq[i])) > 0.25f) ++iq_bad;
            }
            expect(iq_bad == 0, tag + ": iq_out vs cpu bad=" + std::to_string(iq_bad));
            int ikv_bad = 0;
            for (size_t i = 0; i < got_ikv.size(); ++i) {
                if (std::fabs(e4m3fn_to_f32(got_ikv[i]) - e4m3fn_to_f32(cpu_ikv[i])) > 0.25f) ++ikv_bad;
            }
            expect(ikv_bad == 0, tag + ": index_k_cache vs cpu bad=" + std::to_string(ikv_bad));
        };

        // (B=1, S=8) DFlash2 verify hot path (1D, 2D w/ tail_pos, 2D w/o tail_pos)
        run_r3_verify_case("r3_1D_B1_S8", 1, 8, {2109}, {2}, {1}, 4, 7, false, false, 0);
        run_r3_verify_case("r3_2D_B1_S8_tp", 1, 8, {2110}, {1}, {1}, 4, 7, true, true, 5);
        run_r3_verify_case("r3_2D_B1_S8_notp", 1, 8, {2110}, {1}, {1}, 4, 7, true, false, 3);

        // (B=4, S=8) multi-batch w/ mixed has_init, state_indices incl. -1, page cross 2111->2112
        run_r3_verify_case("r3_1D_B4_S8_negslot", 4, 8,
                           {2110, 2111, 2108, 0}, {3, -1, 1, 2}, {1, 1, 0, 1},
                           6, 7, false, false, 0);
        run_r3_verify_case("r3_2D_B4_S8_tp_negslot", 4, 8,
                           {2110, 2109, 2111, 2}, {3, 0, -1, 2}, {1, 0, 1, 1},
                           6, 7, true, true, 4);

        // (B=2, S=17) S > 16 SMEM->global fallback boundary!
        run_r3_verify_case("r3_1D_B2_S17_fallback", 2, 17,
                           {2104, 1}, {2, 0}, {1, 0},
                           4, 16, false, false, 0);
        run_r3_verify_case("r3_2D_B2_S17_tp_fallback", 2, 17,
                           {2103, 2110}, {1, 2}, {1, 1},
                           4, 16, true, true, 6);
        run_r3_verify_case("r3_2D_B2_S17_notp_nosnap", 2, 17,
                           {2105, 0}, {-1, 1}, {1, 1},
                           -1, 0, true, false, 2);

        // (B=2, S=1) single-step boundary & snap_base_slot == -1
        run_r3_verify_case("r3_1D_B2_S1", 2, 1,
                           {2111, 2110}, {1, -1}, {1, 0},
                           4, 1, false, false, 0);
        run_r3_verify_case("r3_2D_B2_S1_tp_nosnap", 2, 1,
                           {2111, 2}, {0, 1}, {1, 1},
                           -1, 0, true, true, 3);
        run_r3_verify_case("r3_1D_B2_S8_nosnap", 2, 8,
                           {2110, 2111}, {1, 0}, {1, 1},
                           -1, 0, false, false, 0);

        std::cout << "[PASS] gpu_qsa_r3_parallel_verify_multistep_bitexact\n";
    }

    // ------------------------------------------------------------------------
    // B. qsa_topk512_large_kernel Sweep-1 ping-pong GPU correctness check across
    //    vis in {8192, 12288, 12289, 16384, 40960, 96003}, including dense ties
    //    at exact piv_f, -0.0f/+0.0f ties, NaNs, and vis=96003 (384K ctx).
    // ------------------------------------------------------------------------
    for (int vis : {8192, 12288, 12289, 16384, 40960, 96003}) {
        constexpr int kQ = 4;
        const int stride = (vis + 7) & ~7;  // 32-byte aligned row stride
        std::vector<float> h_lg(static_cast<size_t>(kQ) * stride, 0.0f);
        auto row = [&](int q) { return h_lg.data() + static_cast<size_t>(q) * stride; };
        std::uniform_real_distribution<float> ud(-5.0f, 15.0f);

        // q=0: random scores with winners placed at the tail [vis-7..vis-1].
        for (int i = 0; i < vis; ++i) row(0)[i] = ud(rng);
        for (int k = 0; k < 7; ++k) row(0)[vis - 1 - k] = 25.0f + 0.05f * static_cast<float>(k);

        // q=1: dense ties at exact piv_f = 50.0f (200 strict winners + 4000 exact ties).
        for (int i = 0; i < vis; ++i) row(1)[i] = -2.0f - 1e-5f * static_cast<float>(i & 1023);
        for (int i = 0; i < 4000; ++i) row(1)[(i * 19 + 5) % vis] = 50.0f;
        for (int i = 0; i < 200; ++i) row(1)[(i * 383 + 11) % vis] = 75.0f + 0.01f * static_cast<float>(i);
        row(1)[vis - 1] = 50.0f;

        // q=2: alternating +0.0f / -0.0f ties across entire array -> deterministic 0..511.
        for (int i = 0; i < vis; ++i) row(2)[i] = (i & 1) ? -0.0f : +0.0f;

        // q=3: ReLU-sparse +0.0f/-0.0f, NaNs, and cutoff ties at 12.25f.
        for (int i = 0; i < vis; ++i) {
            row(3)[i] = ((i % 5) == 0) ? ((i & 1) ? -0.0f : +0.0f) : std::fmax(0.0f, ud(rng));
        }
        for (int i = 0; i < 2000; ++i) row(3)[(i * 61 + 3) % vis] = 12.25f;
        row(3)[7] = -0.0f;
        row(3)[9] = std::numeric_limits<float>::quiet_NaN();
        row(3)[vis - 2] = std::numeric_limits<float>::quiet_NaN();

        DevBuf<float> d_lg(h_lg.size());
        DevBuf<int32_t> d_vis(kQ), d_sel(static_cast<size_t>(kQ) * kQsaTopKBlocks);
        d_lg.upload(h_lg, stream);
        d_vis.upload(std::vector<int32_t>(kQ, vis), stream);

        // Force qsa_topk512_large_kernel even for vis <= 16384 via max_visible_blocks hint.
        QsaIndexParams ip{};
        ip.logits_workspace = d_lg.ptr;
        ip.visible_blocks = d_vis.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = kQ;
        ip.logits_stride = stride;
        ip.max_visible_blocks = std::max(vis, 32769);

        qsa_topk512(ip, stream);
        const auto got = d_sel.download(stream);

        for (int q = 0; q < kQ; ++q) {
            std::vector<int32_t> ref(kQsaTopKBlocks);
            topk512_select_cpu(vis, row(q), ref.data());
            std::sort(ref.begin(), ref.end());
            std::vector<int32_t> got_q(
                got.begin() + static_cast<ptrdiff_t>(q) * kQsaTopKBlocks,
                got.begin() + static_cast<ptrdiff_t>(q + 1) * kQsaTopKBlocks);
            std::sort(got_q.begin(), got_q.end());
            expect(got_q == ref,
                   "r3_topk512_pingpong vis=" + std::to_string(vis) +
                       " q=" + std::to_string(q) + " exact canonical match");
        }
        std::cout << "[PASS] gpu_qsa_r3_topk512_pingpong (vis=" << vis << ")\n";
    }
}

void test_qsa_strided_qkv_idx_prepare_bitexact(cudaStream_t stream) {
    constexpr int kFusedStride = kQsaQkvWidth + kQsaIndexQkvWidth;  // 9856
    constexpr int kMaxCtx = 4300;
    std::mt19937 rng(20260415);
    std::normal_distribution<float> dist(0.0f, 0.7f);

    std::vector<uint16_t> h_rope(static_cast<size_t>(kMaxCtx) * kQsaRopeDim);
    build_mrope_table_cpu(kMaxCtx, h_rope.data());
    DevBuf<uint16_t> d_rope(h_rope.size());
    d_rope.upload(h_rope, stream);

    std::vector<uint16_t> h_qn(kQsaHeadDim), h_kn(kQsaHeadDim);
    std::vector<uint16_t> h_iqn(kQsaIndexDim), h_ikn(kQsaIndexDim);
    for (auto& v : h_qn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    for (auto& v : h_kn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    for (auto& v : h_iqn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    for (auto& v : h_ikn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    DevBuf<uint16_t> d_qn(kQsaHeadDim), d_kn(kQsaHeadDim);
    DevBuf<uint16_t> d_iqn(kQsaIndexDim), d_ikn(kQsaIndexDim);
    d_qn.upload(h_qn, stream);
    d_kn.upload(h_kn, stream);
    d_iqn.upload(h_iqn, stream);
    d_ikn.upload(h_ikn, stream);

    auto expect_memcmp_eq = [&](const void* got, const void* ref, size_t nbytes,
                                const std::string& label) {
        expect(std::memcmp(got, ref, nbytes) == 0, label + " (memcmp != 0)");
    };

    // 1. qsa_prepare: fused path (M=2, 8, 32) AND 2-kernel path (M=2052 > 2048), 1D & 2D M-RoPE.
    auto run_prepare_case = [&](const std::string& tag,
                                const std::vector<int32_t>& q_lens,
                                const std::vector<int32_t>& start_pos,
                                bool is_2d) {
        const int num_seqs = static_cast<int>(q_lens.size());
        std::vector<int32_t> h_cu(num_seqs + 1, 0);
        std::vector<int32_t> h_sl(num_seqs);
        std::vector<int32_t> h_seq_ids;
        int max_groups = 1;
        for (int s = 0; s < num_seqs; ++s) {
            h_cu[s + 1] = h_cu[s] + q_lens[s];
            h_sl[s] = start_pos[s] + q_lens[s];
            for (int r = 0; r < q_lens[s]; ++r) h_seq_ids.push_back(s);
            const auto [g0, g1] = qsa_completed_groups(start_pos[s], h_sl[s] - 1);
            max_groups = std::max(max_groups, g1 - g0);
        }
        const int M = h_cu.back();
        const int num_pages = 2 * num_seqs;
        const int max_pages = 2;

        std::vector<int32_t> h_bt(static_cast<size_t>(num_seqs) * max_pages);
        for (int s = 0; s < num_seqs; ++s) {
            h_bt[s * max_pages + 0] = 2 * s + 1;
            h_bt[s * max_pages + 1] = 2 * s + 0;
        }
        std::vector<int64_t> h_pos(is_2d ? static_cast<size_t>(3 * M) : static_cast<size_t>(M), 0);
        for (int s = 0; s < num_seqs; ++s) {
            for (int r = 0; r < q_lens[s]; ++r) {
                const int tok = h_cu[s] + r;
                const int64_t lp = static_cast<int64_t>(start_pos[s] + r);
                if (is_2d) {
                    h_pos[0 * M + tok] = lp;
                    h_pos[1 * M + tok] = (lp * 3 + 5 + s) % (kMaxCtx - 1);
                    h_pos[2 * M + tok] = (lp * 7 + 11 + s) % (kMaxCtx - 1);
                } else {
                    h_pos[tok] = lp;
                }
            }
        }

        std::vector<uint16_t> h_qkv(static_cast<size_t>(M) * kQsaQkvWidth);
        std::vector<uint16_t> h_idx(static_cast<size_t>(M) * kQsaIndexQkvWidth);
        std::vector<uint16_t> h_fused(static_cast<size_t>(M) * kFusedStride);
        for (int tok = 0; tok < M; ++tok) {
            uint16_t* q_row = h_qkv.data() + static_cast<size_t>(tok) * kQsaQkvWidth;
            uint16_t* i_row = h_idx.data() + static_cast<size_t>(tok) * kQsaIndexQkvWidth;
            uint16_t* f_row = h_fused.data() + static_cast<size_t>(tok) * kFusedStride;
            for (int d = 0; d < kQsaQkvWidth; ++d) {
                const uint16_t bits = f32_to_bf16_bits(dist(rng));
                q_row[d] = bits;
                f_row[d] = bits;
            }
            for (int d = 0; d < kQsaIndexQkvWidth; ++d) {
                const uint16_t bits = f32_to_bf16_bits(dist(rng));
                i_row[d] = bits;
                f_row[kQsaQkvWidth + d] = bits;
            }
        }

        const size_t tk_elems = static_cast<size_t>(num_seqs) * kQsaCompressRatio * kQsaIndexDim;
        const size_t tp_elems = static_cast<size_t>(num_seqs) * kQsaCompressRatio * 3u;
        std::vector<uint16_t> h_init_tk(tk_elems);
        std::vector<int64_t> h_init_tp(tp_elems);
        for (auto& v : h_init_tk) v = f32_to_bf16_bits(dist(rng));
        for (size_t i = 0; i < tp_elems; ++i) {
            h_init_tp[i] = static_cast<int64_t>((i * 17 + 3) % (kMaxCtx - 1));
        }

        const size_t q_elems = static_cast<size_t>(M) * kQsaOProjWidth;
        const size_t iq_elems = static_cast<size_t>(M) * kQsaIndexHeads * kQsaIndexDim;
        const size_t mkv_bytes = static_cast<size_t>(num_pages) * kQsaMainKvPageBytes;
        const size_t ikv_bytes = static_cast<size_t>(num_pages) * kQsaIndexKvPageBytes;

        DevBuf<int64_t> d_pos(h_pos.size()), d_tp(tp_elems);
        DevBuf<int32_t> d_seq(h_seq_ids.size()), d_cu(h_cu.size()), d_sl(num_seqs), d_bt(h_bt.size());
        DevBuf<uint16_t> d_q(q_elems), d_g(q_elems), d_tk(tk_elems);
        DevBuf<uint8_t> d_iq(iq_elems), d_mkv(mkv_bytes), d_ikv(ikv_bytes);
        d_pos.upload(h_pos, stream);
        d_seq.upload(h_seq_ids, stream);
        d_cu.upload(h_cu, stream);
        d_sl.upload(h_sl, stream);
        d_bt.upload(h_bt, stream);

        auto reset_outputs = [&]() {
            d_tk.upload(h_init_tk, stream);
            d_tp.upload(h_init_tp, stream);
            CUDA_OK(cudaMemsetAsync(d_q.ptr, 0xAA, q_elems * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_g.ptr, 0xBB, q_elems * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_iq.ptr, 0xCC, iq_elems, stream));
            CUDA_OK(cudaMemsetAsync(d_mkv.ptr, 0x55, mkv_bytes, stream));
            CUDA_OK(cudaMemsetAsync(d_ikv.ptr, 0x33, ikv_bytes, stream));
        };

        auto make_params = [&](const void* qkv_p, const void* idx_p, int qkv_stride, int idx_stride) {
            QsaPrepareParams p{};
            p.qkv = qkv_p;
            p.index_qk = idx_p;
            p.positions = d_pos.ptr;
            p.seq_ids = d_seq.ptr;
            p.cu_seqlens_q = d_cu.ptr;
            p.seq_lens = d_sl.ptr;
            p.block_table = d_bt.ptr;
            p.rope_table = d_rope.ptr;
            p.q_norm_w = d_qn.ptr;
            p.k_norm_w = d_kn.ptr;
            p.iq_norm_w = d_iqn.ptr;
            p.ik_norm_w = d_ikn.ptr;
            p.q_out = d_q.ptr;
            p.gate_out = d_g.ptr;
            p.iq_out = d_iq.ptr;
            p.main_kv_cache = d_mkv.ptr;
            p.index_k_cache = d_ikv.ptr;
            p.raw_tail_k = d_tk.ptr;
            p.raw_tail_pos = is_2d ? d_tp.ptr : nullptr;
            p.num_tokens = M;
            p.num_seqs = num_seqs;
            p.num_pages = num_pages;
            p.max_pages = max_pages;
            p.max_context = kMaxCtx;
            p.max_groups_per_seq = max_groups;
            p.eps = kQsaRmsEps;
            p.is_2d_mrope = is_2d;
            p.qkv_stride = qkv_stride;
            p.idx_stride = idx_stride;
            return p;
        };

        // Run separate dense baseline (also verifies <= 0 default strides on M=2).
        std::vector<uint16_t> ref_q, ref_g, ref_tk;
        std::vector<uint8_t> ref_iq, ref_mkv, ref_ikv;
        std::vector<int64_t> ref_tp;
        {
            DevBuf<uint16_t> d_qkv(h_qkv.size()), d_idx(h_idx.size());
            d_qkv.upload(h_qkv, stream);
            d_idx.upload(h_idx, stream);
            reset_outputs();
            const int s_qkv = (M == 2) ? 0 : kQsaQkvWidth;
            const int s_idx = (M == 2) ? -1 : kQsaIndexQkvWidth;
            qsa_prepare(make_params(d_qkv.ptr, d_idx.ptr, s_qkv, s_idx), stream);
            ref_q = d_q.download(stream);
            ref_g = d_g.download(stream);
            ref_iq = d_iq.download(stream);
            ref_mkv = d_mkv.download(stream);
            ref_ikv = d_ikv.download(stream);
            ref_tk = d_tk.download(stream);
            ref_tp = d_tp.download(stream);
        }

        // Run fused strided [M, 9856] path (qkv = buf, index_qk = buf + 9216, stride = 9856).
        {
            DevBuf<uint16_t> d_fused(h_fused.size());
            d_fused.upload(h_fused, stream);
            reset_outputs();
            qsa_prepare(make_params(d_fused.ptr, d_fused.ptr + kQsaQkvWidth,
                                    kFusedStride, kFusedStride),
                        stream);
            const auto got_q = d_q.download(stream);
            const auto got_g = d_g.download(stream);
            const auto got_iq = d_iq.download(stream);
            const auto got_mkv = d_mkv.download(stream);
            const auto got_ikv = d_ikv.download(stream);
            const auto got_tk = d_tk.download(stream);
            const auto got_tp = d_tp.download(stream);

            expect_memcmp_eq(got_q.data(), ref_q.data(), got_q.size() * sizeof(uint16_t), tag + " q_out");
            expect_memcmp_eq(got_g.data(), ref_g.data(), got_g.size() * sizeof(uint16_t), tag + " gate_out");
            expect_memcmp_eq(got_iq.data(), ref_iq.data(), got_iq.size(), tag + " iq_out");
            expect_memcmp_eq(got_mkv.data(), ref_mkv.data(), got_mkv.size(), tag + " main_kv_cache");
            expect_memcmp_eq(got_ikv.data(), ref_ikv.data(), got_ikv.size(), tag + " index_k_cache");
            expect_memcmp_eq(got_tk.data(), ref_tk.data(), got_tk.size() * sizeof(uint16_t), tag + " raw_tail_k");
            expect_memcmp_eq(got_tp.data(), ref_tp.data(), got_tp.size() * sizeof(int64_t), tag + " raw_tail_pos");

            if (M == 2 && !is_2d) {
                bool threw_qkv = false;
                try {
                    qsa_prepare(make_params(d_fused.ptr, d_fused.ptr + kQsaQkvWidth,
                                            kQsaQkvWidth - 8, kFusedStride),
                                stream);
                } catch (const std::invalid_argument&) {
                    threw_qkv = true;
                }
                expect(threw_qkv, tag + ": invalid qkv_stride throws std::invalid_argument");

                bool threw_idx = false;
                try {
                    qsa_prepare(make_params(d_fused.ptr, d_fused.ptr + kQsaQkvWidth,
                                            kFusedStride, kQsaIndexQkvWidth - 4),
                                stream);
                } catch (const std::invalid_argument&) {
                    threw_idx = true;
                }
                expect(threw_idx, tag + ": invalid idx_stride throws std::invalid_argument");
            }
        }
    };

    // Fused qsa_prepare_fused_kernel path (M <= 2048): M = 2, 8, 32 (1D & 2D M-RoPE, page crossing).
    run_prepare_case("strided_prep_fused_1D_M2", {2}, {2111}, false);
    run_prepare_case("strided_prep_fused_2D_M2", {1, 1}, {2111, 3}, true);
    run_prepare_case("strided_prep_fused_1D_M8", {3, 5}, {2109, 1}, false);
    run_prepare_case("strided_prep_fused_2D_M8", {4, 4}, {2110, 2}, true);
    run_prepare_case("strided_prep_fused_1D_M32", {17, 15}, {2102, 5}, false);
    run_prepare_case("strided_prep_fused_2D_M32", {16, 16}, {2105, 0}, true);

    // 2-kernel path (M = 2052 > 2048): qsa_prepare_main_and_iq_kernel + qsa_compress_and_tail_kernel.
    run_prepare_case("strided_prep_2kern_1D_M2052", {1026, 1026}, {1100, 3}, false);
    run_prepare_case("strided_prep_2kern_2D_M2052", {2052}, {100}, true);

    // 2. launch_qsa_prepare_verify_multistep: (B=2, steps=4), (B=4, steps=8), and (B=2, steps=17) overflow,
    //    both 1D & 2D M-RoPE, verifying 100% bit-exactness vs separate dense buffers.
    auto run_verify_case = [&](const std::string& tag,
                               int B,
                               int S,
                               const std::vector<int32_t>& start_pos,
                               const std::vector<int32_t>& state_idx,
                               const std::vector<uint8_t>& has_init,
                               int snap_base,
                               int snap_stride,
                               bool is_2d,
                               int extra_pos_stride) {
        const int M = B * S;
        const int pos_stride = M + extra_pos_stride;
        const int num_pages = 2 * B;
        const int max_pages = 2;
        const int total_slots =
            std::max(10, std::max(0, snap_base) + B * std::max(1, snap_stride) + 2);
        const size_t k_ring_elems = static_cast<size_t>(kQsaCompressRatio) * kQsaIndexDim;
        const size_t pos_ring_elems = static_cast<size_t>(kQsaCompressRatio) * 3u;

        std::vector<uint16_t> h_qkv(static_cast<size_t>(M) * kQsaQkvWidth);
        std::vector<uint16_t> h_idx(static_cast<size_t>(M) * kQsaIndexQkvWidth);
        std::vector<uint16_t> h_fused(static_cast<size_t>(M) * kFusedStride);
        for (int tok = 0; tok < M; ++tok) {
            uint16_t* q_row = h_qkv.data() + static_cast<size_t>(tok) * kQsaQkvWidth;
            uint16_t* i_row = h_idx.data() + static_cast<size_t>(tok) * kQsaIndexQkvWidth;
            uint16_t* f_row = h_fused.data() + static_cast<size_t>(tok) * kFusedStride;
            for (int d = 0; d < kQsaQkvWidth; ++d) {
                const uint16_t bits = f32_to_bf16_bits(dist(rng));
                q_row[d] = bits;
                f_row[d] = bits;
            }
            for (int d = 0; d < kQsaIndexQkvWidth; ++d) {
                const uint16_t bits = f32_to_bf16_bits(dist(rng));
                i_row[d] = bits;
                f_row[kQsaQkvWidth + d] = bits;
            }
        }

        std::vector<int32_t> h_final_sl(B);
        std::vector<int32_t> h_bt(static_cast<size_t>(B) * max_pages);
        for (int b = 0; b < B; ++b) {
            h_final_sl[b] = start_pos[b] + S;
            h_bt[b * max_pages + 0] = 2 * b + 1;
            h_bt[b * max_pages + 1] = 2 * b + 0;
        }
        std::vector<int64_t> h_pos(
            is_2d ? static_cast<size_t>(3 * pos_stride) : static_cast<size_t>(M), 0);
        for (int t = 0; t < S; ++t) {
            for (int b = 0; b < B; ++b) {
                const int tok = t * B + b;
                const int64_t lp = static_cast<int64_t>(start_pos[b] + t);
                if (is_2d) {
                    h_pos[0 * pos_stride + tok] = lp;
                    h_pos[1 * pos_stride + tok] = (lp * 3 + 5 + b) % (kMaxCtx - 1);
                    h_pos[2 * pos_stride + tok] = (lp * 7 + 11 + b) % (kMaxCtx - 1);
                } else {
                    h_pos[tok] = lp;
                }
            }
        }
        std::vector<uint16_t> h_init_tk(static_cast<size_t>(total_slots) * k_ring_elems);
        std::vector<int64_t> h_init_tp(static_cast<size_t>(total_slots) * pos_ring_elems);
        for (auto& v : h_init_tk) v = f32_to_bf16_bits(dist(rng));
        for (size_t i = 0; i < h_init_tp.size(); ++i) {
            h_init_tp[i] = static_cast<int64_t>((i * 19 + 3) % (kMaxCtx - 1));
        }

        const size_t q_elems = static_cast<size_t>(M) * kQsaOProjWidth;
        const size_t iq_elems = static_cast<size_t>(M) * kQsaIndexHeads * kQsaIndexDim;
        const size_t mkv_bytes = static_cast<size_t>(num_pages) * kQsaMainKvPageBytes;
        const size_t ikv_bytes = static_cast<size_t>(num_pages) * kQsaIndexKvPageBytes;

        DevBuf<uint16_t> d_qkv(h_qkv.size()), d_idx(h_idx.size()), d_fused(h_fused.size());
        DevBuf<int64_t> d_pos(h_pos.size()), d_tp(h_init_tp.size());
        DevBuf<int32_t> d_fsl(B), d_bt(h_bt.size()), d_si(B);
        DevBuf<uint8_t> d_hi(B), d_iq(iq_elems), d_mkv(mkv_bytes), d_ikv(ikv_bytes);
        DevBuf<uint16_t> d_q(q_elems), d_g(q_elems), d_tk(h_init_tk.size());

        d_qkv.upload(h_qkv, stream);
        d_idx.upload(h_idx, stream);
        d_fused.upload(h_fused, stream);
        d_pos.upload(h_pos, stream);
        d_fsl.upload(h_final_sl, stream);
        d_bt.upload(h_bt, stream);
        d_si.upload(state_idx, stream);
        d_hi.upload(has_init, stream);

        auto reset_outputs = [&]() {
            d_tk.upload(h_init_tk, stream);
            d_tp.upload(h_init_tp, stream);
            CUDA_OK(cudaMemsetAsync(d_q.ptr, 0xAA, q_elems * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_g.ptr, 0xBB, q_elems * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_iq.ptr, 0xCC, iq_elems, stream));
            CUDA_OK(cudaMemsetAsync(d_mkv.ptr, 0x55, mkv_bytes, stream));
            CUDA_OK(cudaMemsetAsync(d_ikv.ptr, 0x33, ikv_bytes, stream));
        };

        auto make_params = [&](const void* qkv_p, const void* idx_p, int qkv_stride, int idx_stride) {
            QsaPrepareVerifyMultistepParams gp{};
            gp.qkv = qkv_p;
            gp.index_qk = idx_p;
            gp.positions = d_pos.ptr;
            gp.final_seq_lens = d_fsl.ptr;
            gp.block_table = d_bt.ptr;
            gp.state_indices = d_si.ptr;
            gp.has_initial_states = d_hi.ptr;
            gp.rope_table = d_rope.ptr;
            gp.q_norm_w = d_qn.ptr;
            gp.k_norm_w = d_kn.ptr;
            gp.iq_norm_w = d_iqn.ptr;
            gp.ik_norm_w = d_ikn.ptr;
            gp.q_out = d_q.ptr;
            gp.gate_out = d_g.ptr;
            gp.iq_out = d_iq.ptr;
            gp.main_kv_cache = d_mkv.ptr;
            gp.index_k_cache = d_ikv.ptr;
            gp.raw_tail_k_pool = d_tk.ptr;
            gp.raw_tail_pos_pool = is_2d ? d_tp.ptr : nullptr;
            gp.num_seqs = B;
            gp.verify_steps = S;
            gp.snap_base_slot = snap_base;
            gp.snap_stride = snap_stride;
            gp.positions_stride = pos_stride;
            gp.num_pages = num_pages;
            gp.max_pages = max_pages;
            gp.max_context = kMaxCtx;
            gp.eps = kQsaRmsEps;
            gp.is_2d_mrope = is_2d;
            gp.qkv_stride = qkv_stride;
            gp.idx_stride = idx_stride;
            return gp;
        };

        reset_outputs();
        const int dense_qkv_stride = (B == 2 && S == 4 && !is_2d) ? 0 : kQsaQkvWidth;
        const int dense_idx_stride = (B == 2 && S == 4 && !is_2d) ? -1 : kQsaIndexQkvWidth;
        launch_qsa_prepare_verify_multistep(
            make_params(d_qkv.ptr, d_idx.ptr, dense_qkv_stride, dense_idx_stride), stream);
        const auto ref_q = d_q.download(stream);
        const auto ref_g = d_g.download(stream);
        const auto ref_iq = d_iq.download(stream);
        const auto ref_mkv = d_mkv.download(stream);
        const auto ref_ikv = d_ikv.download(stream);
        const auto ref_tk = d_tk.download(stream);
        const auto ref_tp = d_tp.download(stream);

        reset_outputs();
        launch_qsa_prepare_verify_multistep(
            make_params(d_fused.ptr, d_fused.ptr + kQsaQkvWidth, kFusedStride, kFusedStride), stream);
        const auto got_q = d_q.download(stream);
        const auto got_g = d_g.download(stream);
        const auto got_iq = d_iq.download(stream);
        const auto got_mkv = d_mkv.download(stream);
        const auto got_ikv = d_ikv.download(stream);
        const auto got_tk = d_tk.download(stream);
        const auto got_tp = d_tp.download(stream);

        expect_memcmp_eq(got_q.data(), ref_q.data(), got_q.size() * sizeof(uint16_t), tag + " q_out");
        expect_memcmp_eq(got_g.data(), ref_g.data(), got_g.size() * sizeof(uint16_t), tag + " gate_out");
        expect_memcmp_eq(got_iq.data(), ref_iq.data(), got_iq.size(), tag + " iq_out");
        expect_memcmp_eq(got_mkv.data(), ref_mkv.data(), got_mkv.size(), tag + " main_kv_cache");
        expect_memcmp_eq(got_ikv.data(), ref_ikv.data(), got_ikv.size(), tag + " index_k_cache");
        expect_memcmp_eq(got_tk.data(), ref_tk.data(),
                         got_tk.size() * sizeof(uint16_t), tag + " raw_tail_k_pool");
        expect_memcmp_eq(got_tp.data(), ref_tp.data(),
                         got_tp.size() * sizeof(int64_t), tag + " raw_tail_pos_pool");

        if (B == 2 && S == 4 && !is_2d) {
            bool threw_qkv = false;
            try {
                launch_qsa_prepare_verify_multistep(
                    make_params(d_fused.ptr, d_fused.ptr + kQsaQkvWidth,
                                kQsaQkvWidth - 8, kFusedStride),
                    stream);
            } catch (const std::invalid_argument&) {
                threw_qkv = true;
            }
            expect(threw_qkv, tag + ": invalid qkv_stride throws std::invalid_argument");

            bool threw_idx = false;
            try {
                launch_qsa_prepare_verify_multistep(
                    make_params(d_fused.ptr, d_fused.ptr + kQsaQkvWidth,
                                kFusedStride, kQsaIndexQkvWidth - 4),
                    stream);
            } catch (const std::invalid_argument&) {
                threw_idx = true;
            }
            expect(threw_idx, tag + ": invalid idx_stride throws std::invalid_argument");
        }
    };

    run_verify_case("strided_verify_1D_B2_S4", 2, 4, {2110, 1}, {2, 0}, {1, 0}, 4, 7, false, 0);
    run_verify_case("strided_verify_2D_B2_S4", 2, 4, {2110, 3}, {2, 0}, {1, 1}, 4, 7, true, 5);
    run_verify_case("strided_verify_1D_B4_S8", 4, 8, {0, 2109, 2110, 2111}, {3, 1, 0, 2}, {0, 1, 1, 1}, 6, 7, false, 0);
    run_verify_case("strided_verify_2D_B4_S8", 4, 8, {2, 2108, 2110, 2111}, {3, 1, 0, 2}, {1, 0, 1, 1}, 6, 7, true, 6);
    run_verify_case("strided_verify_1D_B2_S17_overflow", 2, 17, {2104, 1}, {2, 0}, {1, 0}, 4, 16, false, 0);
    run_verify_case("strided_verify_2D_B2_S17_overflow", 2, 17, {2103, 2110}, {1, 2}, {1, 1}, 4, 16, true, 4);

    std::cout << "[PASS] gpu_qsa_strided_qkv_idx_prepare_bitexact\n";
}

void test_qsa_lowb_prepare_state_indices_and_has_init(cudaStream_t stream) {
    std::mt19937 rng(20260417);
    std::normal_distribution<float> dist(0.0f, 0.75f);

    constexpr int kMaxCtx = 4096;
    constexpr int kNumPages = 8;
    constexpr int kMaxPages = 2;
    constexpr int kTotalSlots = 12;
    constexpr size_t kRingElems = kQsaCompressRatio * kQsaIndexDim;  // 512 BF16
    constexpr size_t kPosRingElems = kQsaCompressRatio * 3;          // 12 int64

    DevBuf<uint16_t> d_rope(static_cast<size_t>(kMaxCtx) * kQsaRopeDim);
    qsa_build_rope_table(d_rope.ptr, kMaxCtx, stream);
    CUDA_OK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> h_qn(kQsaHeadDim), h_kn(kQsaHeadDim),
        h_iqn(kQsaIndexDim), h_ikn(kQsaIndexDim);
    for (auto& v : h_qn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    for (auto& v : h_kn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    for (auto& v : h_iqn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    for (auto& v : h_ikn) v = f32_to_bf16_bits(dist(rng) * 0.2f);

    DevBuf<uint16_t> d_qn(kQsaHeadDim), d_kn(kQsaHeadDim), d_iqn(kQsaIndexDim), d_ikn(kQsaIndexDim);
    d_qn.upload(h_qn, stream);
    d_kn.upload(h_kn, stream);
    d_iqn.upload(h_iqn, stream);
    d_ikn.upload(h_ikn, stream);

    auto expect_memcmp_eq = [&](const void* a, const void* b, size_t bytes, const std::string& label) {
        if (bytes == 0) return;
        const int cmp = std::memcmp(a, b, bytes);
        if (cmp != 0) {
            const auto* pa = static_cast<const uint8_t*>(a);
            const auto* pb = static_cast<const uint8_t*>(b);
            size_t first = 0;
            while (first < bytes && pa[first] == pb[first]) ++first;
            std::cerr << "  [FAIL] " << label << ": first byte diff at offset " << first
                      << " got=0x" << std::hex << int(pa[first])
                      << " ref=0x" << int(pb[first]) << std::dec << "\n";
        }
        expect(cmp == 0, label + ": bit-exact memcmp");
    };

    auto run_case = [&](const std::string& tag,
                        const std::vector<int32_t>& q_lens,
                        const std::vector<int32_t>& seq_lens,
                        const std::vector<int32_t>& state_indices,
                        const std::vector<uint8_t>& has_init,
                        bool is_2d,
                        bool pass_tail_pos,
                        bool test_graph) {
        const int B = static_cast<int>(q_lens.size());
        std::vector<int32_t> h_cu(B + 1, 0);
        int max_groups = 1;
        for (int s = 0; s < B; ++s) {
            h_cu[s + 1] = h_cu[s] + q_lens[s];
            const int chunk_end = seq_lens[s] - 1;
            const int chunk_start = chunk_end - q_lens[s] + 1;
            if (q_lens[s] > 0 && chunk_start >= 0) {
                const int g_cnt = (chunk_end + 1) / kQsaCompressRatio - chunk_start / kQsaCompressRatio;
                max_groups = std::max(max_groups, g_cnt);
            }
        }
        const int M = h_cu[B];

        std::vector<int32_t> h_seq_ids(M);
        std::vector<int64_t> h_pos(static_cast<size_t>(is_2d ? 3 : 1) * M, 0);
        for (int s = 0; s < B; ++s) {
            const int chunk_start = seq_lens[s] - q_lens[s];
            for (int j = 0; j < q_lens[s]; ++j) {
                const int tok = h_cu[s] + j;
                h_seq_ids[tok] = s;
                const int p = std::max(0, chunk_start + j);
                h_pos[tok] = p;
                if (is_2d) {
                    h_pos[M + tok] = (p * 3 + s * 7 + 5) % 1024;
                    h_pos[2 * M + tok] = (p * 5 + s * 11 + 13) % 1024;
                }
            }
        }

        // Distinct physical pages per seq (modulo kNumPages)
        std::vector<int32_t> h_bt(static_cast<size_t>(B) * kMaxPages);
        for (int s = 0; s < B; ++s) {
            h_bt[s * kMaxPages + 0] = (s * 2 + 1) % kNumPages;
            h_bt[s * kMaxPages + 1] = (s * 2 + 0) % kNumPages;
        }

        std::vector<uint16_t> h_qkv(static_cast<size_t>(M) * kQsaQkvWidth);
        std::vector<uint16_t> h_idx(static_cast<size_t>(M) * kQsaIndexQkvWidth);
        for (auto& v : h_qkv) v = f32_to_bf16_bits(dist(rng));
        for (auto& v : h_idx) v = f32_to_bf16_bits(dist(rng));

        // Populate entire resident pool with non-zero deterministic data (acts as poison for has_init==0
        // and as canary for untouched slots).
        std::vector<uint16_t> h_pool_k(static_cast<size_t>(kTotalSlots) * kRingElems);
        std::vector<int64_t> h_pool_pos(static_cast<size_t>(kTotalSlots) * kPosRingElems);
        for (size_t i = 0; i < h_pool_k.size(); ++i) {
            h_pool_k[i] = f32_to_bf16_bits(dist(rng) + 0.35f);
        }
        for (size_t i = 0; i < h_pool_pos.size(); ++i) {
            h_pool_pos[i] = 17 + static_cast<int64_t>((i * 29) % 700);
        }

        DevBuf<uint16_t> d_qkv(h_qkv.size()), d_idx(h_idx.size());
        DevBuf<int64_t> d_pos(h_pos.size());
        DevBuf<int32_t> d_seq(M), d_cu(B + 1), d_sl(B), d_bt(h_bt.size()), d_si(B);
        DevBuf<uint8_t> d_hi(B);
        d_qkv.upload(h_qkv, stream);
        d_idx.upload(h_idx, stream);
        d_pos.upload(h_pos, stream);
        d_seq.upload(h_seq_ids, stream);
        d_cu.upload(h_cu, stream);
        d_sl.upload(seq_lens, stream);
        d_bt.upload(h_bt, stream);
        d_si.upload(state_indices, stream);
        d_hi.upload(has_init, stream);

        const size_t q_elems = static_cast<size_t>(M) * kQsaOProjWidth;
        const size_t iq_elems = static_cast<size_t>(M) * kQsaIndexHeads * kQsaIndexDim;
        const size_t mkv_bytes = static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes;
        const size_t ikv_bytes = static_cast<size_t>(kNumPages) * kQsaIndexKvPageBytes;

        DevBuf<uint16_t> d_q(q_elems), d_g(q_elems);
        DevBuf<uint8_t> d_iq(iq_elems), d_mkv(mkv_bytes), d_ikv(ikv_bytes);
        DevBuf<uint16_t> d_tk_pool(h_pool_k.size());
        DevBuf<int64_t> d_tp_pool(h_pool_pos.size());

        // 1. Direct resident-pool qsa_prepare (state_indices + has_initial_states).
        CUDA_OK(cudaMemsetAsync(d_q.ptr, 0xAA, q_elems * sizeof(uint16_t), stream));
        CUDA_OK(cudaMemsetAsync(d_g.ptr, 0xBB, q_elems * sizeof(uint16_t), stream));
        CUDA_OK(cudaMemsetAsync(d_iq.ptr, 0xCC, iq_elems, stream));
        CUDA_OK(cudaMemsetAsync(d_mkv.ptr, 0x55, mkv_bytes, stream));
        CUDA_OK(cudaMemsetAsync(d_ikv.ptr, 0x33, ikv_bytes, stream));
        d_tk_pool.upload(h_pool_k, stream);
        d_tp_pool.upload(h_pool_pos, stream);

        QsaPrepareParams pp{};
        pp.qkv = d_qkv.ptr;
        pp.index_qk = d_idx.ptr;
        pp.positions = d_pos.ptr;
        pp.seq_ids = d_seq.ptr;
        pp.cu_seqlens_q = d_cu.ptr;
        pp.seq_lens = d_sl.ptr;
        pp.block_table = d_bt.ptr;
        pp.rope_table = d_rope.ptr;
        pp.q_norm_w = d_qn.ptr;
        pp.k_norm_w = d_kn.ptr;
        pp.iq_norm_w = d_iqn.ptr;
        pp.ik_norm_w = d_ikn.ptr;
        pp.q_out = d_q.ptr;
        pp.gate_out = d_g.ptr;
        pp.iq_out = d_iq.ptr;
        pp.main_kv_cache = d_mkv.ptr;
        pp.index_k_cache = d_ikv.ptr;
        pp.raw_tail_k = d_tk_pool.ptr;
        pp.raw_tail_pos = pass_tail_pos ? d_tp_pool.ptr : nullptr;
        pp.num_tokens = M;
        pp.num_seqs = B;
        pp.num_pages = kNumPages;
        pp.max_pages = kMaxPages;
        pp.max_context = kMaxCtx;
        pp.max_groups_per_seq = max_groups;
        pp.eps = kQsaRmsEps;
        pp.is_2d_mrope = is_2d;
        pp.state_indices = d_si.ptr;
        pp.has_initial_states = d_hi.ptr;

        qsa_prepare(pp, stream);
        const auto got_q = d_q.download(stream);
        const auto got_g = d_g.download(stream);
        const auto got_iq = d_iq.download(stream);
        const auto got_mkv = d_mkv.download(stream);
        const auto got_ikv = d_ikv.download(stream);
        const auto got_tk = d_tk_pool.download(stream);
        const auto got_tp = d_tp_pool.download(stream);

        // 2. Reference: host-simulated gather_qsa_raw_tail + qsa_prepare(nullptr, nullptr) + scatter_qsa_raw_tail.
        std::vector<uint16_t> dense_k(static_cast<size_t>(B) * kRingElems, 0u);
        std::vector<int64_t> dense_pos(static_cast<size_t>(B) * kPosRingElems, 0);
        for (int s = 0; s < B; ++s) {
            const int slot = state_indices[s];
            const bool hi = (slot >= 0) && (has_init[s] != 0u);
            if (hi) {
                std::copy_n(h_pool_k.data() + static_cast<size_t>(slot) * kRingElems,
                            kRingElems,
                            dense_k.data() + static_cast<size_t>(s) * kRingElems);
                if (pass_tail_pos) {
                    std::copy_n(h_pool_pos.data() + static_cast<size_t>(slot) * kPosRingElems,
                                kPosRingElems,
                                dense_pos.data() + static_cast<size_t>(s) * kPosRingElems);
                }
            }
        }
        DevBuf<uint16_t> d_dense_k(dense_k.size());
        DevBuf<int64_t> d_dense_pos(dense_pos.size());
        d_dense_k.upload(dense_k, stream);
        d_dense_pos.upload(dense_pos, stream);

        CUDA_OK(cudaMemsetAsync(d_q.ptr, 0xAA, q_elems * sizeof(uint16_t), stream));
        CUDA_OK(cudaMemsetAsync(d_g.ptr, 0xBB, q_elems * sizeof(uint16_t), stream));
        CUDA_OK(cudaMemsetAsync(d_iq.ptr, 0xCC, iq_elems, stream));
        CUDA_OK(cudaMemsetAsync(d_mkv.ptr, 0x55, mkv_bytes, stream));
        CUDA_OK(cudaMemsetAsync(d_ikv.ptr, 0x33, ikv_bytes, stream));

        QsaPrepareParams ref_pp = pp;
        ref_pp.raw_tail_k = d_dense_k.ptr;
        ref_pp.raw_tail_pos = pass_tail_pos ? d_dense_pos.ptr : nullptr;
        ref_pp.state_indices = nullptr;
        ref_pp.has_initial_states = nullptr;
        qsa_prepare(ref_pp, stream);

        const auto ref_q = d_q.download(stream);
        const auto ref_g = d_g.download(stream);
        const auto ref_iq = d_iq.download(stream);
        const auto ref_mkv = d_mkv.download(stream);
        const auto ref_ikv = d_ikv.download(stream);
        const auto ref_dense_k = d_dense_k.download(stream);
        const auto ref_dense_pos = d_dense_pos.download(stream);

        // Scatter dense back into copy of h_pool_k/h_pool_pos (only for slot >= 0 && q_len > 0).
        std::vector<uint16_t> ref_tk_pool = h_pool_k;
        std::vector<int64_t> ref_tp_pool = h_pool_pos;
        for (int s = 0; s < B; ++s) {
            const int slot = state_indices[s];
            if (slot < 0 || q_lens[s] <= 0) continue;
            std::copy_n(ref_dense_k.data() + static_cast<size_t>(s) * kRingElems,
                        kRingElems,
                        ref_tk_pool.data() + static_cast<size_t>(slot) * kRingElems);
            if (pass_tail_pos) {
                std::copy_n(ref_dense_pos.data() + static_cast<size_t>(s) * kPosRingElems,
                            kPosRingElems,
                            ref_tp_pool.data() + static_cast<size_t>(slot) * kPosRingElems);
            }
        }

        expect_memcmp_eq(got_q.data(), ref_q.data(), got_q.size() * sizeof(uint16_t), tag + " q_out");
        expect_memcmp_eq(got_g.data(), ref_g.data(), got_g.size() * sizeof(uint16_t), tag + " gate_out");
        expect_memcmp_eq(got_iq.data(), ref_iq.data(), got_iq.size(), tag + " iq_out");
        expect_memcmp_eq(got_mkv.data(), ref_mkv.data(), got_mkv.size(), tag + " main_kv_cache");
        expect_memcmp_eq(got_ikv.data(), ref_ikv.data(), got_ikv.size(), tag + " index_k_cache");
        expect_memcmp_eq(got_tk.data(), ref_tk_pool.data(), got_tk.size() * sizeof(uint16_t), tag + " raw_tail_k_pool");
        expect_memcmp_eq(got_tp.data(), ref_tp_pool.data(), got_tp.size() * sizeof(int64_t), tag + " raw_tail_pos_pool");

        // 3. Optional CUDA Graph capture verification.
        if (test_graph) {
            CUDA_OK(cudaMemsetAsync(d_mkv.ptr, 0x55, mkv_bytes, stream));
            CUDA_OK(cudaMemsetAsync(d_ikv.ptr, 0x33, ikv_bytes, stream));
            d_tk_pool.upload(h_pool_k, stream);
            d_tp_pool.upload(h_pool_pos, stream);
            CUDA_OK(cudaStreamSynchronize(stream));

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            qsa_prepare(pp, stream);
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_OK(cudaGraphLaunch(exec, stream));
            const auto gr_ikv = d_ikv.download(stream);
            const auto gr_tk = d_tk_pool.download(stream);
            const auto gr_tp = d_tp_pool.download(stream);
            expect_memcmp_eq(gr_ikv.data(), ref_ikv.data(), gr_ikv.size(), tag + " graph index_k_cache");
            expect_memcmp_eq(gr_tk.data(), ref_tk_pool.data(), gr_tk.size() * sizeof(uint16_t), tag + " graph raw_tail_k");
            expect_memcmp_eq(gr_tp.data(), ref_tp_pool.data(), gr_tp.size() * sizeof(int64_t), tag + " graph raw_tail_pos");
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
    };

    // Decode (M == B, max_groups == 1, fused path):
    // seq_lens cover: pos=3 (completes g0 w/ has_init=1), pos=3 (completes g0 w/ has_init=0!),
    // pos=2111 (crosses page boundary with slot=-1), pos=0 (fresh seq q_len=1 has_init=0 -> zeroes slots 1..3),
    // pos=2112 (first token on page 1 w/ has_init=1).
    run_case("lowb_prep_decode_1D",
             {1, 1, 1, 1, 1}, {4, 4, 2112, 1, 2113}, {5, 2, -1, 7, 0}, {1, 0, 1, 0, 1},
             false, false, true);
    run_case("lowb_prep_decode_2D_tp",
             {1, 1, 1, 1, 1}, {4, 4, 2112, 1, 2113}, {9, 3, -1, 11, 1}, {1, 0, 1, 0, 1},
             true, true, true);
    run_case("lowb_prep_decode_2D_notp",
             {1, 1, 1, 1}, {4, 8, 2112, 2}, {4, 6, -1, 2}, {1, 0, 1, 0},
             true, false, false);

    // Prefill fused path (M > B, M <= 2048): ragged q_lens incl. <4, ==4, >4, page cross, slot=-1, has_init=0/1.
    run_case("lowb_prep_prefill_fused_1D",
             {1, 3, 7, 16, 5}, {1, 4, 2114, 20, 9}, {8, 3, 1, -1, 10}, {0, 0, 1, 1, 0},
             false, false, true);
    run_case("lowb_prep_prefill_fused_2D_tp",
             {2, 3, 7, 12, 4}, {3, 4, 2115, 16, 8}, {6, 2, 11, -1, 4}, {0, 1, 1, 1, 0},
             true, true, false);

    // Prefill large 2-kernel path (M > 2048 -> qsa_prepare_main_and_iq_kernel + qsa_compress_and_tail_kernel!):
    run_case("lowb_prep_prefill_large_1D",
             {2050, 2, 5, 3}, {2052, 4, 2114, 3}, {7, 2, -1, 11}, {1, 0, 1, 0},
             false, false, false);
    run_case("lowb_prep_prefill_large_2D_tp",
             {2050, 2, 5, 3}, {2052, 4, 2114, 3}, {5, 9, -1, 3}, {0, 1, 1, 0},
             true, true, false);

    std::cout << "[PASS] gpu_qsa_lowb_prepare_state_indices_and_has_init (decode/prefill-fused/prefill-large x 1D/2D/neg-slot/has_init=0,1/graph)\n";
}

void test_qsa_lowb_identity_selected_blocks(cudaStream_t stream) {
    std::mt19937 rng(20260418);
    std::normal_distribution<float> dist(0.0f, 0.45f);

    constexpr int kNumPages = 2;
    constexpr int kMaxPages = 2;
    const std::vector<int32_t> h_bt_single = {1, 0};  // reversed logical->physical pages!

    // Populate 2 pages of NVFP4 KV cache cleanly.
    std::vector<uint8_t> h_kv(static_cast<size_t>(kNumPages) * kQsaMainKvPageBytes, 0);
    for (int t = 0; t < kQsaPageSize + 16; ++t) {
        const int pp = h_bt_single[t / kQsaPageSize];
        const int po = t % kQsaPageSize;
        for (int kvh = 0; kvh < kQsaNumKVHeads; ++kvh) {
            uint8_t* entry = h_kv.data() +
                (static_cast<size_t>(pp) * kQsaPageSize + po) * kQsaNumKVHeads * kQsaNvfp4EntryBytes +
                static_cast<size_t>(kvh) * kQsaNvfp4EntryBytes;
            for (int g = 0; g < kQsaNvfp4ScaleBytes; ++g) {
                entry[kQsaNvfp4DataBytes + g] = f32_to_e4m3fn(0.25f + 0.125f * ((t + g) & 3));
                entry[kQsaNvfp4HalfBytes + kQsaNvfp4DataBytes + g] =
                    f32_to_e4m3fn(0.25f + 0.125f * ((t * 3 + g + kvh) & 3));
                for (int b = 0; b < 8; ++b) {
                    const uint8_t lo = static_cast<uint8_t>((t * 5 + g * 7 + b * 3 + kvh) & 0x0F);
                    const uint8_t hi = static_cast<uint8_t>((t * 3 + g * 11 + b * 5 + kvh) & 0x0F);
                    entry[g * 8 + b] = static_cast<uint8_t>(lo | (hi << 4));
                    entry[kQsaNvfp4HalfBytes + g * 8 + b] = static_cast<uint8_t>(hi | (lo << 4));
                }
            }
        }
    }
    DevBuf<uint8_t> d_kv(h_kv.size());
    d_kv.upload(h_kv, stream);

    auto make_identity_sel = [](const std::vector<int32_t>& positions) {
        const int M = static_cast<int>(positions.size());
        std::vector<int32_t> sel(static_cast<size_t>(M) * kQsaTopKBlocks, -1);
        for (int q = 0; q < M; ++q) {
            const int vis = (positions[q] + 1) / kQsaCompressRatio;
            const int chosen = std::min(vis, kQsaTopKBlocks);
            for (int k = 0; k < chosen; ++k) {
                sel[static_cast<size_t>(q) * kQsaTopKBlocks + k] = k;
            }
        }
        return sel;
    };

    auto verify_bit_exact = [&](const std::vector<uint16_t>& a,
                                const std::vector<uint16_t>& b,
                                const std::string& tag) {
        expect(a.size() == b.size(), tag + ": size mismatch");
        int diffs = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) {
                if (diffs < 3) {
                    std::cerr << "  [FAIL] " << tag << " idx=" << i
                              << " null=0x" << std::hex << a[i]
                              << " expl=0x" << b[i] << std::dec << "\n";
                }
                ++diffs;
            }
        }
        expect(diffs == 0, tag + ": expected 0 bit diffs, got " + std::to_string(diffs));
    };

    // Verify all step-major rows against independent B-row AR launches. Reuse the
    // two synthetic pages above and one partial workspace (< 7 MiB at four steps).
    static_assert(qsa_effective_split_k(1, qsa_default_split_k(1)) == 65);
    static_assert(qsa_effective_split_k(2, qsa_default_split_k(2)) == 43);
    for (const auto& [B, steps] : {std::pair{1, 4}, {1, 8}, {2, 4}, {3, 4}, {4, 4}, {6, 4}, {8, 4}}) {
        const int M = steps * B;
        const int sk = qsa_default_split_k(B);
        const int eff = qsa_effective_split_k(B, sk);
        const size_t partials = static_cast<size_t>(M) * kQsaNumQHeads * sk;
        DevBuf<float> acc(partials * kQsaHeadDim), maxes(partials), sums(partials);
        std::vector<int32_t> bt(B * kMaxPages), seq(M), pos(M);
        for (int b = 0; b < B; ++b) {
            bt[b * kMaxPages] = 1;
            bt[b * kMaxPages + 1] = 0;
        }
        for (int i = 0; i < M; ++i) seq[i] = i % B;
        std::vector<uint16_t> q(M * kQsaOProjWidth), gate(q.size());
        auto verify_rng = rng;
        for (auto& v : q) v = f32_to_bf16_bits(dist(verify_rng));
        for (auto& v : gate) v = f32_to_bf16_bits(dist(verify_rng));
        DevBuf<uint16_t> dq(q.size()), dg(q.size()), ar(q.size()), verify(q.size());
        DevBuf<int32_t> dbt(bt.size()), ds(M), dp(M), di(M * kQsaTopKBlocks);
        dq.upload(q, stream);
        dg.upload(gate, stream);
        dbt.upload(bt, stream);
        ds.upload(seq, stream);

        // Start with zero complete blocks, a short prefix, then cross a page.
        for (int start : {0, 63, kQsaPageSize - 2}) {
            for (int i = 0; i < M; ++i) pos[i] = start + i / B + seq[i] % 3;
            auto sel = make_identity_sel(pos);
            for (int i = 0; i < M; ++i) {
                const int visible = (pos[i] + 1) / kQsaCompressRatio;
                // Explicit selection includes the newest blocks on page two.
                const int skip = std::max(0, visible - kQsaTopKBlocks);
                if (skip > 0) {
                    for (int j = 0; j < kQsaTopKBlocks; ++j) sel[i * kQsaTopKBlocks + j] += skip;
                }
            }
            dp.upload(pos, stream);
            di.upload(sel, stream);
            for (bool indexed : {false, true}) {
                QsaAttnParams ap{};
                ap.q = dq.ptr;
                ap.gate = dg.ptr;
                ap.main_kv_cache = d_kv.ptr;
                ap.selected_blocks = indexed ? di.ptr : nullptr;
                ap.block_table = dbt.ptr;
                ap.seq_ids = ds.ptr;
                ap.positions = dp.ptr;
                ap.out = verify.ptr;
                ap.partial_acc = acc.ptr;
                ap.partial_m = maxes.ptr;
                ap.partial_l = sums.ptr;
                ap.num_queries = M;
                ap.num_seqs = B;
                ap.num_pages = kNumPages;
                ap.max_pages = kMaxPages;
                ap.sm_scale = kQsaAttnScale;
                ap.split_k = eff;
                CUDA_OK(cudaMemsetAsync(ar.ptr, 0xff, ar.count * sizeof(uint16_t), stream));
                for (int step = 0; step < steps; ++step) {
                    const int row = step * B;
                    auto one = ap;
                    one.num_queries = B;
                    one.q = dq.ptr + row * kQsaOProjWidth;
                    one.gate = dg.ptr + row * kQsaOProjWidth;
                    one.positions += row;
                    one.seq_ids += row;
                    if (indexed) one.selected_blocks += row * kQsaTopKBlocks;
                    one.out = ar.ptr + row * kQsaOProjWidth;
                    qsa_sparse_attn_decode(one, stream);
                }
                const auto expected = ar.download(stream);
                // Cover both the engine's pre-clamped split and launcher clamping.
                for (int requested : {eff, sk}) {
                    ap.split_k = requested;
                    CUDA_OK(cudaMemsetAsync(verify.ptr, 0, verify.count * sizeof(uint16_t), stream));
                    qsa_sparse_attn_decode(ap, stream, B);
                    const auto got = verify.download(stream);
                    const auto mismatch = std::mismatch(got.begin(), got.end(), expected.begin());
                    if (mismatch.first != got.end()) {
                        const size_t idx = mismatch.first - got.begin();
                        expect(false, "QSA verify vs AR B=" + std::to_string(B) +
                            " start=" + std::to_string(start) + " indexed=" + std::to_string(indexed) +
                            " split=" + std::to_string(requested) + " row=" +
                            std::to_string(idx / kQsaOProjWidth) + " idx=" + std::to_string(idx) +
                            " got=" + std::to_string(*mismatch.first) +
                            " expected=" + std::to_string(*mismatch.second));
                    }
                    if (sk == eff) break;
                }
            }
        }
    }

    // 1. Decode check across B in {1, 4, 8, 32} x vis in {0, 1, 4, 64, 512, 528} x split_k={1, default}.
    for (int B : {1, 4, 8, 32}) {
        std::vector<int32_t> h_bt(static_cast<size_t>(B) * kMaxPages);
        std::vector<int32_t> h_seq(B);
        for (int b = 0; b < B; ++b) {
            h_seq[b] = b;
            h_bt[b * kMaxPages + 0] = (b & 1) ? 0 : 1;
            h_bt[b * kMaxPages + 1] = (b & 1) ? 1 : 0;
        }
        std::vector<uint16_t> h_q(static_cast<size_t>(B) * kQsaOProjWidth);
        std::vector<uint16_t> h_g(static_cast<size_t>(B) * kQsaOProjWidth);
        for (auto& v : h_q) v = f32_to_bf16_bits(dist(rng));
        for (auto& v : h_g) v = f32_to_bf16_bits(dist(rng) * 2.0f);

        DevBuf<int32_t> d_bt(h_bt.size()), d_seq(B), d_pos(B), d_sel(static_cast<size_t>(B) * kQsaTopKBlocks);
        DevBuf<uint16_t> d_q(h_q.size()), d_g(h_g.size()), d_out_expl(h_q.size()), d_out_null(h_q.size());
        d_bt.upload(h_bt, stream);
        d_seq.upload(h_seq, stream);
        d_q.upload(h_q, stream);
        d_g.upload(h_g, stream);

        const int def_sk = qsa_default_split_k(B);
        const int eff_sk = qsa_effective_split_k(B, def_sk);
        DevBuf<float> d_pacc(static_cast<size_t>(B) * kQsaNumQHeads * eff_sk * kQsaHeadDim);
        DevBuf<float> d_pm(static_cast<size_t>(B) * kQsaNumQHeads * eff_sk);
        DevBuf<float> d_pl(static_cast<size_t>(B) * kQsaNumQHeads * eff_sk);

        for (int vis : {0, 1, 4, 64, 512, 528}) {
            std::vector<int32_t> h_pos(B);
            for (int b = 0; b < B; ++b) {
                const int tail = (vis == 0) ? (1 + (b % 3)) : (b % 4);
                h_pos[b] = vis * kQsaCompressRatio + tail - 1;
            }
            const auto h_sel = make_identity_sel(h_pos);
            d_pos.upload(h_pos, stream);
            d_sel.upload(h_sel, stream);

            for (int sk : {1, def_sk}) {
                QsaAttnParams ap{};
                ap.q = d_q.ptr;
                ap.gate = d_g.ptr;
                ap.main_kv_cache = d_kv.ptr;
                ap.selected_blocks = d_sel.ptr;
                ap.block_table = d_bt.ptr;
                ap.seq_ids = d_seq.ptr;
                ap.positions = d_pos.ptr;
                ap.out = d_out_expl.ptr;
                ap.partial_acc = (sk > 1) ? d_pacc.ptr : nullptr;
                ap.partial_m = (sk > 1) ? d_pm.ptr : nullptr;
                ap.partial_l = (sk > 1) ? d_pl.ptr : nullptr;
                ap.num_queries = B;
                ap.num_seqs = B;
                ap.num_pages = kNumPages;
                ap.max_pages = kMaxPages;
                ap.split_k = sk;
                ap.sm_scale = kQsaAttnScale;
                qsa_sparse_attn_decode(ap, stream);
                const auto expl = d_out_expl.download(stream);

                QsaAttnParams ap_null = ap;
                ap_null.selected_blocks = nullptr;
                ap_null.out = d_out_null.ptr;
                qsa_sparse_attn_decode(ap_null, stream);
                const auto got = d_out_null.download(stream);

                verify_bit_exact(got, expl,
                                 "lowb_id_decode B=" + std::to_string(B) +
                                     " vis=" + std::to_string(vis) +
                                     " sk=" + std::to_string(sk));
            }
        }
    }

    // 2. Prefill check across M in {1, 4, 8, 32, 608} (covering 1q, 2q, 4q-same-seq, and 4q-dual-2q ragged)
    //    plus decode(split_k=1, num_queries > num_seqs) multi-q path.
    auto run_prefill_case = [&](const std::string& tag,
                                int M,
                                int num_seqs,
                                const std::vector<int32_t>& h_seq,
                                const std::vector<int32_t>& h_pos,
                                bool call_via_decode_sk1) {
        std::vector<int32_t> h_bt(static_cast<size_t>(num_seqs) * kMaxPages);
        for (int s = 0; s < num_seqs; ++s) {
            h_bt[s * kMaxPages + 0] = (s & 1) ? 0 : 1;
            h_bt[s * kMaxPages + 1] = (s & 1) ? 1 : 0;
        }
        std::vector<uint16_t> h_q(static_cast<size_t>(M) * kQsaOProjWidth);
        std::vector<uint16_t> h_g(static_cast<size_t>(M) * kQsaOProjWidth);
        for (auto& v : h_q) v = f32_to_bf16_bits(dist(rng));
        for (auto& v : h_g) v = f32_to_bf16_bits(dist(rng) * 1.5f);
        const auto h_sel = make_identity_sel(h_pos);

        DevBuf<int32_t> d_bt(h_bt.size()), d_seq(M), d_pos(M), d_sel(h_sel.size());
        DevBuf<uint16_t> d_q(h_q.size()), d_g(h_g.size()), d_out_expl(h_q.size()), d_out_null(h_q.size());
        d_bt.upload(h_bt, stream);
        d_seq.upload(h_seq, stream);
        d_pos.upload(h_pos, stream);
        d_sel.upload(h_sel, stream);
        d_q.upload(h_q, stream);
        d_g.upload(h_g, stream);

        QsaAttnParams ap{};
        ap.q = d_q.ptr;
        ap.gate = d_g.ptr;
        ap.main_kv_cache = d_kv.ptr;
        ap.selected_blocks = d_sel.ptr;
        ap.block_table = d_bt.ptr;
        ap.seq_ids = d_seq.ptr;
        ap.positions = d_pos.ptr;
        ap.out = d_out_expl.ptr;
        ap.num_queries = M;
        ap.num_seqs = num_seqs;
        ap.num_pages = kNumPages;
        ap.max_pages = kMaxPages;
        ap.split_k = 1;
        ap.sm_scale = kQsaAttnScale;

        if (call_via_decode_sk1) qsa_sparse_attn_decode(ap, stream);
        else qsa_sparse_attn_prefill(ap, stream);
        const auto expl = d_out_expl.download(stream);

        QsaAttnParams ap_null = ap;
        ap_null.selected_blocks = nullptr;
        ap_null.out = d_out_null.ptr;
        if (call_via_decode_sk1) qsa_sparse_attn_decode(ap_null, stream);
        else qsa_sparse_attn_prefill(ap_null, stream);
        const auto got = d_out_null.download(stream);

        verify_bit_exact(got, expl, tag);
    };

    // Prefill M=1 (1q kernel) across vis={0, 1, 4, 64, 512}
    for (int vis : {0, 1, 4, 64, 512}) {
        const int pos = (vis == 0) ? 0 : (vis * kQsaCompressRatio + 2);
        run_prefill_case("lowb_id_prefill_M1_vis" + std::to_string(vis),
                         1, 1, {0}, {pos}, false);
    }
    // Prefill M=4, 8, 32 (2q kernel): consecutive causal positions across vis={0,1,4,64,512} & multi-seq ragged
    for (int vis : {0, 1, 4, 64, 512}) {
        const int base_pos = vis * kQsaCompressRatio;
        for (int M : {4, 8, 32}) {
            std::vector<int32_t> seq(M, 0), pos(M);
            for (int q = 0; q < M; ++q) {
                pos[q] = std::min(base_pos + q, 2114);
            }
            run_prefill_case("lowb_id_prefill_M" + std::to_string(M) + "_vis" + std::to_string(vis),
                             M, 1, seq, pos, false);
        }
    }
    // Multi-seq ragged prefill (M=9, num_seqs=3 -> triggers both paired and unpaired/2-pass in 2q kernel)
    run_prefill_case("lowb_id_prefill_ragged_M9",
                     9, 3, {0, 0, 0, 1, 1, 2, 2, 2, 2}, {0, 1, 2, 15, 16, 255, 256, 2047, 2048}, false);
    // Multi-q decode(split_k=1, num_queries > num_seqs) -> routes to prefill(selected_blocks==nullptr)
    run_prefill_case("lowb_id_decode_sk1_multiq_M8_B2",
                     8, 2, {0, 0, 0, 0, 1, 1, 1, 1}, {15, 16, 17, 18, 255, 256, 257, 258}, true);
    // Prefill M=608 (>= 600 -> 4q kernel): mix of same-seq consecutive blocks (4Q fast path) AND
    // multi-seq boundary CTAs (dual-2Q fallback inside 4q_kernel<true>)!
    {
        constexpr int M = 608;
        std::vector<int32_t> seq(M), pos(M);
        for (int q = 0; q < 302; ++q) { seq[q] = 0; pos[q] = q; }                 // vis 0..75
        for (int q = 302; q < 454; ++q) { seq[q] = 1; pos[q] = 256 + (q - 302); } // vis 64..102 (CTA at 300..303 straddles seq 0/1!)
        for (int q = 454; q < M; ++q) { seq[q] = 2; pos[q] = 1900 + (q - 454); }  // vis 475..513 (hits 512 cap!)
        run_prefill_case("lowb_id_prefill_4q_M608_mixed", M, 3, seq, pos, false);
    }

    std::cout << "[PASS] gpu_qsa_lowb_identity_selected_blocks (decode B={1,4,8,32} x vis={0,1,4,64,512,528} x sk={1,def} + prefill M={1,4,8,9,32,608} bit-exact)\n";

    // 3. Microbench: measure timing savings of selected_blocks == nullptr vs explicit selected_blocks
    //    for low-batch decode (B=1,4,8,32 at vis=64,512) and prefill (M=32,608 at vis=64,512).
    auto time_us = [&](auto fn, int warmup, int iters) {
        for (int i = 0; i < warmup; ++i) fn();
        CUDA_OK(cudaStreamSynchronize(stream));
        cudaEvent_t ev0, ev1;
        CUDA_OK(cudaEventCreate(&ev0));
        CUDA_OK(cudaEventCreate(&ev1));
        CUDA_OK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_OK(cudaEventRecord(ev1, stream));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
        CUDA_OK(cudaEventDestroy(ev0));
        CUDA_OK(cudaEventDestroy(ev1));
        return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
    };

    std::cout << "[BENCH] QSA selected_blocks==nullptr vs explicit identity:\n";
    for (int vis : {64, 512}) {
        for (int B : {1, 4, 8, 32}) {
            std::vector<int32_t> h_bt(static_cast<size_t>(B) * kMaxPages, 0);
            std::vector<int32_t> h_seq(B), h_pos(B, vis * kQsaCompressRatio + 2);
            for (int b = 0; b < B; ++b) {
                h_seq[b] = b;
                h_bt[b * kMaxPages + 0] = 0;
                h_bt[b * kMaxPages + 1] = 1;
            }
            const auto h_sel = make_identity_sel(h_pos);
            DevBuf<int32_t> d_bt(h_bt.size()), d_seq(B), d_pos(B), d_sel(h_sel.size());
            DevBuf<uint16_t> d_q(static_cast<size_t>(B) * kQsaOProjWidth),
                d_g(static_cast<size_t>(B) * kQsaOProjWidth),
                d_o(static_cast<size_t>(B) * kQsaOProjWidth);
            d_bt.upload(h_bt, stream);
            d_seq.upload(h_seq, stream);
            d_pos.upload(h_pos, stream);
            d_sel.upload(h_sel, stream);
            CUDA_OK(cudaMemsetAsync(d_q.ptr, 0, d_q.count * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_g.ptr, 0, d_g.count * sizeof(uint16_t), stream));

            const int def_sk = qsa_default_split_k(B);
            const int eff_sk = qsa_effective_split_k(B, def_sk);
            DevBuf<float> d_pacc(static_cast<size_t>(B) * kQsaNumQHeads * eff_sk * kQsaHeadDim);
            DevBuf<float> d_pm(static_cast<size_t>(B) * kQsaNumQHeads * eff_sk);
            DevBuf<float> d_pl(static_cast<size_t>(B) * kQsaNumQHeads * eff_sk);

            QsaAttnParams ap{};
            ap.q = d_q.ptr; ap.gate = d_g.ptr; ap.main_kv_cache = d_kv.ptr;
            ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
            ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_o.ptr;
            ap.partial_acc = d_pacc.ptr; ap.partial_m = d_pm.ptr; ap.partial_l = d_pl.ptr;
            ap.num_queries = B; ap.num_seqs = B; ap.num_pages = kNumPages;
            ap.max_pages = kMaxPages; ap.split_k = def_sk; ap.sm_scale = kQsaAttnScale;
            QsaAttnParams ap_null = ap;
            ap_null.selected_blocks = nullptr;

            const double us_expl = time_us([&]() { qsa_sparse_attn_decode(ap, stream); }, 10, 100);
            const double us_null = time_us([&]() { qsa_sparse_attn_decode(ap_null, stream); }, 10, 100);
            std::printf("  decode  vis=%3d B=%2d sk=%2d: explicit=%6.2f us  null=%6.2f us  delta=%+6.2f us (%.2fx)\n",
                        vis, B, eff_sk, us_expl, us_null, us_null - us_expl, us_expl / std::max(0.01, us_null));
        }
        for (int M : {32, 608}) {
            std::vector<int32_t> h_bt = {0, 1};
            std::vector<int32_t> h_seq(M, 0), h_pos(M);
            for (int q = 0; q < M; ++q) {
                h_pos[q] = std::min(vis * kQsaCompressRatio + (q & 3), 2048);
            }
            const auto h_sel = make_identity_sel(h_pos);
            DevBuf<int32_t> d_bt(h_bt.size()), d_seq(M), d_pos(M), d_sel(h_sel.size());
            DevBuf<uint16_t> d_q(static_cast<size_t>(M) * kQsaOProjWidth),
                d_g(static_cast<size_t>(M) * kQsaOProjWidth),
                d_o(static_cast<size_t>(M) * kQsaOProjWidth);
            d_bt.upload(h_bt, stream);
            d_seq.upload(h_seq, stream);
            d_pos.upload(h_pos, stream);
            d_sel.upload(h_sel, stream);
            CUDA_OK(cudaMemsetAsync(d_q.ptr, 0, d_q.count * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_g.ptr, 0, d_g.count * sizeof(uint16_t), stream));

            QsaAttnParams ap{};
            ap.q = d_q.ptr; ap.gate = d_g.ptr; ap.main_kv_cache = d_kv.ptr;
            ap.selected_blocks = d_sel.ptr; ap.block_table = d_bt.ptr;
            ap.seq_ids = d_seq.ptr; ap.positions = d_pos.ptr; ap.out = d_o.ptr;
            ap.num_queries = M; ap.num_seqs = 1; ap.num_pages = kNumPages;
            ap.max_pages = kMaxPages; ap.split_k = 1; ap.sm_scale = kQsaAttnScale;
            QsaAttnParams ap_null = ap;
            ap_null.selected_blocks = nullptr;

            const double us_expl = time_us([&]() { qsa_sparse_attn_prefill(ap, stream); }, 10, 60);
            const double us_null = time_us([&]() { qsa_sparse_attn_prefill(ap_null, stream); }, 10, 60);
            std::printf("  prefill vis=%3d M=%3d      : explicit=%6.2f us  null=%6.2f us  delta=%+6.2f us (%.2fx)\n",
                        vis, M, us_expl, us_null, us_null - us_expl, us_expl / std::max(0.01, us_null));
        }
    }
}

// Verify bit-exact parity and measure qsa_prepare speedup when setting
// max_groups_per_seq tightly from per-sequence append lengths instead of legacy (M + 3) / 4.
void test_qsa_batched_prefill_tight_max_groups_parity_and_bench(cudaStream_t stream) {
    std::mt19937 rng(20261228);
    std::normal_distribution<float> dist(0.0f, 0.7f);

    constexpr int kMaxCtx = 4224;
    constexpr int kMaxPages = 2;
    constexpr size_t kRingElems = kQsaCompressRatio * kQsaIndexDim;
    constexpr size_t kPosRingElems = kQsaCompressRatio * 3u;

    DevBuf<uint16_t> d_rope(static_cast<size_t>(kMaxCtx) * kQsaRopeDim);
    qsa_build_rope_table(d_rope.ptr, kMaxCtx, stream);
    CUDA_OK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> h_qn(kQsaHeadDim), h_kn(kQsaHeadDim),
        h_iqn(kQsaIndexDim), h_ikn(kQsaIndexDim);
    for (auto& v : h_qn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    for (auto& v : h_kn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    for (auto& v : h_iqn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    for (auto& v : h_ikn) v = f32_to_bf16_bits(dist(rng) * 0.2f);
    DevBuf<uint16_t> d_qn(kQsaHeadDim), d_kn(kQsaHeadDim),
        d_iqn(kQsaIndexDim), d_ikn(kQsaIndexDim);
    d_qn.upload(h_qn, stream);
    d_kn.upload(h_kn, stream);
    d_iqn.upload(h_iqn, stream);
    d_ikn.upload(h_ikn, stream);

    auto expect_memcmp_eq = [&](const void* a, const void* b, size_t bytes, const std::string& label) {
        if (bytes == 0) return;
        const int cmp = std::memcmp(a, b, bytes);
        if (cmp != 0) {
            const auto* pa = static_cast<const uint8_t*>(a);
            const auto* pb = static_cast<const uint8_t*>(b);
            size_t first = 0;
            while (first < bytes && pa[first] == pb[first]) ++first;
            std::cerr << "  [FAIL] " << label << ": first byte diff at offset " << first
                      << " got=0x" << std::hex << int(pa[first])
                      << " ref=0x" << int(pb[first]) << std::dec << "\n";
        }
        expect(cmp == 0, label + ": bit-exact memcmp");
    };

    auto time_us = [&](auto fn, int warmup, int iters) {
        for (int i = 0; i < warmup; ++i) fn();
        CUDA_OK(cudaStreamSynchronize(stream));
        cudaEvent_t ev0, ev1;
        CUDA_OK(cudaEventCreate(&ev0));
        CUDA_OK(cudaEventCreate(&ev1));
        CUDA_OK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_OK(cudaEventRecord(ev1, stream));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
        CUDA_OK(cudaEventDestroy(ev0));
        CUDA_OK(cudaEventDestroy(ev1));
        return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
    };

    auto run_case = [&](const std::string& tag,
                        const std::vector<int32_t>& q_lens,
                        const std::vector<int32_t>& past_lens,
                        bool is_2d,
                        bool run_bench) {
        const int B = static_cast<int>(q_lens.size());
        std::vector<int32_t> h_cu(static_cast<size_t>(B) + 1u, 0);
        std::vector<int32_t> h_seq_lens(static_cast<size_t>(B), 0);
        std::vector<int32_t> h_state_idx(static_cast<size_t>(B), 0);
        std::vector<uint8_t> h_has_init(static_cast<size_t>(B), 0);
        for (int s = 0; s < B; ++s) {
            h_cu[static_cast<size_t>(s) + 1u] = h_cu[static_cast<size_t>(s)] + q_lens[static_cast<size_t>(s)];
            h_seq_lens[static_cast<size_t>(s)] = past_lens[static_cast<size_t>(s)] + q_lens[static_cast<size_t>(s)];
            // Permute resident slots to exercise state_indices indirection as well.
            h_state_idx[static_cast<size_t>(s)] = (s * 7 + 3) % (B + 4);
            h_has_init[static_cast<size_t>(s)] = (past_lens[static_cast<size_t>(s)] > 0) ? 1u : 0u;
        }
        const int M = h_cu[static_cast<size_t>(B)];
        const int total_slots = B + 4;
        const int num_pages = B * kMaxPages;
        const int tight_groups = qsa_compute_prefill_max_groups_per_seq(M, B, 0, h_cu);
        const int legacy_groups = std::max(1, (M + 3) / 4);
        expect(tight_groups <= legacy_groups, tag + ": tight_groups <= legacy_groups");

        std::vector<int32_t> h_seq_ids(static_cast<size_t>(M));
        std::vector<int32_t> h_pos_i32(static_cast<size_t>(M));
        std::vector<int32_t> h_vis(static_cast<size_t>(M));
        std::vector<int64_t> h_pos(static_cast<size_t>(is_2d ? 3 : 1) * static_cast<size_t>(M), 0);
        int max_vis = 1;
        for (int s = 0; s < B; ++s) {
            for (int j = 0; j < q_lens[static_cast<size_t>(s)]; ++j) {
                const int tok = h_cu[static_cast<size_t>(s)] + j;
                const int p = past_lens[static_cast<size_t>(s)] + j;
                h_seq_ids[static_cast<size_t>(tok)] = s;
                h_pos_i32[static_cast<size_t>(tok)] = p;
                const int vis = (p + 1) / kQsaCompressRatio;
                h_vis[static_cast<size_t>(tok)] = vis;
                max_vis = std::max(max_vis, vis);
                h_pos[static_cast<size_t>(tok)] = p;
                if (is_2d) {
                    h_pos[static_cast<size_t>(M + tok)] = (p * 3 + s * 5 + 7) % (kMaxCtx - 1);
                    h_pos[static_cast<size_t>(2 * M + tok)] = (p * 7 + s * 11 + 13) % (kMaxCtx - 1);
                }
            }
        }

        std::vector<int32_t> h_bt(static_cast<size_t>(B) * kMaxPages);
        for (int s = 0; s < B; ++s) {
            h_bt[static_cast<size_t>(s * kMaxPages + 0)] = s * 2 + 1;
            h_bt[static_cast<size_t>(s * kMaxPages + 1)] = s * 2 + 0;
        }

        std::vector<uint16_t> h_qkv(static_cast<size_t>(M) * kQsaQkvWidth);
        std::vector<uint16_t> h_idx(static_cast<size_t>(M) * kQsaIndexQkvWidth);
        for (auto& v : h_qkv) v = f32_to_bf16_bits(dist(rng));
        for (auto& v : h_idx) v = f32_to_bf16_bits(dist(rng));

        // Seed resident caches and tail rings with valid finite values so historical KV blocks
        // and pre-existing 1..3 token tails contribute non-trivially to compression and Top-512.
        const size_t mkv_bytes = static_cast<size_t>(num_pages) * kQsaMainKvPageBytes;
        const size_t ikv_bytes = static_cast<size_t>(num_pages) * kQsaIndexKvPageBytes;
        std::vector<uint8_t> h_init_mkv(mkv_bytes, 0x38u);
        for (size_t i = 0; i < mkv_bytes; i += 288u) {
            const uint8_t pat = static_cast<uint8_t>(0x21u + ((i / 288u) % 23u));
            h_init_mkv[i] = pat;
            h_init_mkv[i + 144u] = static_cast<uint8_t>(pat ^ 0x15u);
        }
        std::vector<uint8_t> h_init_ikv(ikv_bytes);
        for (size_t i = 0; i < ikv_bytes; ++i) {
            h_init_ikv[i] = f32_to_e4m3fn(dist(rng) * 0.5f);
        }
        std::vector<uint16_t> h_init_tk(static_cast<size_t>(total_slots) * kRingElems);
        std::vector<int64_t> h_init_tp(static_cast<size_t>(total_slots) * kPosRingElems);
        for (auto& v : h_init_tk) v = f32_to_bf16_bits(dist(rng) + 0.25f);
        for (size_t i = 0; i < h_init_tp.size(); ++i) {
            h_init_tp[i] = static_cast<int64_t>((i * 23 + 11) % (kMaxCtx - 1));
        }

        const size_t q_elems = static_cast<size_t>(M) * kQsaOProjWidth;
        const size_t iq_elems = static_cast<size_t>(M) * kQsaIndexHeads * kQsaIndexDim;
        const int logits_stride = ((max_vis + 63) / 64) * 64;

        DevBuf<uint16_t> d_qkv(h_qkv.size()), d_idx(h_idx.size());
        DevBuf<int64_t> d_pos(h_pos.size()), d_tp(h_init_tp.size());
        DevBuf<int32_t> d_seq(M), d_pos_i32(M), d_vis(M), d_cu(B + 1), d_sl(B), d_bt(h_bt.size()), d_si(B);
        DevBuf<uint8_t> d_hi(B), d_iq(iq_elems), d_mkv(mkv_bytes), d_ikv(ikv_bytes);
        DevBuf<uint16_t> d_q(q_elems), d_g(q_elems), d_attn(q_elems), d_tk(h_init_tk.size());
        DevBuf<float> d_logits(static_cast<size_t>(M) * static_cast<size_t>(logits_stride));
        DevBuf<int32_t> d_sel(static_cast<size_t>(M) * kQsaTopKBlocks);

        d_qkv.upload(h_qkv, stream);
        d_idx.upload(h_idx, stream);
        d_pos.upload(h_pos, stream);
        d_seq.upload(h_seq_ids, stream);
        d_pos_i32.upload(h_pos_i32, stream);
        d_vis.upload(h_vis, stream);
        d_cu.upload(h_cu, stream);
        d_sl.upload(h_seq_lens, stream);
        d_bt.upload(h_bt, stream);
        d_si.upload(h_state_idx, stream);
        d_hi.upload(h_has_init, stream);

        auto reset_mutable = [&]() {
            d_mkv.upload(h_init_mkv, stream);
            d_ikv.upload(h_init_ikv, stream);
            d_tk.upload(h_init_tk, stream);
            d_tp.upload(h_init_tp, stream);
            CUDA_OK(cudaMemsetAsync(d_q.ptr, 0xAA, q_elems * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_g.ptr, 0xBB, q_elems * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_iq.ptr, 0xCC, iq_elems, stream));
            CUDA_OK(cudaMemsetAsync(d_sel.ptr, 0x77, d_sel.count * sizeof(int32_t), stream));
            CUDA_OK(cudaMemsetAsync(d_attn.ptr, 0xDD, q_elems * sizeof(uint16_t), stream));
        };

        auto make_pp = [&](int max_groups) {
            QsaPrepareParams pp{};
            pp.qkv = d_qkv.ptr;
            pp.index_qk = d_idx.ptr;
            pp.positions = d_pos.ptr;
            pp.seq_ids = d_seq.ptr;
            pp.cu_seqlens_q = d_cu.ptr;
            pp.seq_lens = d_sl.ptr;
            pp.block_table = d_bt.ptr;
            pp.rope_table = d_rope.ptr;
            pp.q_norm_w = d_qn.ptr;
            pp.k_norm_w = d_kn.ptr;
            pp.iq_norm_w = d_iqn.ptr;
            pp.ik_norm_w = d_ikn.ptr;
            pp.q_out = d_q.ptr;
            pp.gate_out = d_g.ptr;
            pp.iq_out = d_iq.ptr;
            pp.main_kv_cache = d_mkv.ptr;
            pp.index_k_cache = d_ikv.ptr;
            pp.raw_tail_k = d_tk.ptr;
            pp.raw_tail_pos = is_2d ? d_tp.ptr : nullptr;
            pp.num_tokens = M;
            pp.num_seqs = B;
            pp.num_pages = num_pages;
            pp.max_pages = kMaxPages;
            pp.max_context = kMaxCtx;
            pp.max_groups_per_seq = max_groups;
            pp.eps = kQsaRmsEps;
            pp.is_2d_mrope = is_2d;
            pp.state_indices = d_si.ptr;
            pp.has_initial_states = d_hi.ptr;
            return pp;
        };

        auto run_pipeline = [&](int max_groups) {
            reset_mutable();
            qsa_prepare(make_pp(max_groups), stream);
            QsaIndexParams ip{};
            ip.iq = d_iq.ptr;
            ip.index_k_cache = d_ikv.ptr;
            ip.block_table = d_bt.ptr;
            ip.seq_ids = d_seq.ptr;
            ip.visible_blocks = d_vis.ptr;
            ip.logits_workspace = d_logits.ptr;
            ip.selected_blocks = d_sel.ptr;
            ip.num_queries = M;
            ip.num_seqs = B;
            ip.num_pages = num_pages;
            ip.max_pages = kMaxPages;
            ip.max_visible_blocks = max_vis;
            ip.logits_stride = logits_stride;
            qsa_index_select(ip, stream);

            QsaAttnParams ap{};
            ap.q = d_q.ptr;
            ap.gate = d_g.ptr;
            ap.main_kv_cache = d_mkv.ptr;
            ap.selected_blocks = d_sel.ptr;
            ap.block_table = d_bt.ptr;
            ap.seq_ids = d_seq.ptr;
            ap.positions = d_pos_i32.ptr;
            ap.out = d_attn.ptr;
            ap.num_queries = M;
            ap.num_seqs = B;
            ap.num_pages = num_pages;
            ap.max_pages = kMaxPages;
            ap.split_k = 1;
            ap.sm_scale = kQsaAttnScale;
            qsa_sparse_attn_prefill(ap, stream);
        };

        run_pipeline(legacy_groups);
        const auto ref_q = d_q.download(stream);
        const auto ref_g = d_g.download(stream);
        const auto ref_iq = d_iq.download(stream);
        const auto ref_mkv = d_mkv.download(stream);
        const auto ref_ikv = d_ikv.download(stream);
        const auto ref_tk = d_tk.download(stream);
        const auto ref_tp = d_tp.download(stream);
        const auto ref_sel = d_sel.download(stream);
        const auto ref_attn = d_attn.download(stream);

        run_pipeline(tight_groups);
        const auto got_q = d_q.download(stream);
        const auto got_g = d_g.download(stream);
        const auto got_iq = d_iq.download(stream);
        const auto got_mkv = d_mkv.download(stream);
        const auto got_ikv = d_ikv.download(stream);
        const auto got_tk = d_tk.download(stream);
        const auto got_tp = d_tp.download(stream);
        const auto got_sel = d_sel.download(stream);
        const auto got_attn = d_attn.download(stream);

        expect_memcmp_eq(got_q.data(), ref_q.data(), got_q.size() * sizeof(uint16_t), tag + " q_out");
        expect_memcmp_eq(got_g.data(), ref_g.data(), got_g.size() * sizeof(uint16_t), tag + " gate_out");
        expect_memcmp_eq(got_iq.data(), ref_iq.data(), got_iq.size(), tag + " iq_out");
        expect_memcmp_eq(got_mkv.data(), ref_mkv.data(), got_mkv.size(), tag + " main_kv_cache");
        expect_memcmp_eq(got_ikv.data(), ref_ikv.data(), got_ikv.size(), tag + " index_k_cache");
        expect_memcmp_eq(got_tk.data(), ref_tk.data(), got_tk.size() * sizeof(uint16_t), tag + " raw_tail_k");
        if (is_2d) {
            expect_memcmp_eq(got_tp.data(), ref_tp.data(), got_tp.size() * sizeof(int64_t), tag + " raw_tail_pos");
        }
        expect_memcmp_eq(got_sel.data(), ref_sel.data(), got_sel.size() * sizeof(int32_t), tag + " top512_indices");
        expect_memcmp_eq(got_attn.data(), ref_attn.data(), got_attn.size() * sizeof(uint16_t), tag + " attn_out");

        if (run_bench) {
            const QsaPrepareParams pp_leg = make_pp(legacy_groups);
            const QsaPrepareParams pp_tight = make_pp(tight_groups);
            const double us_leg = time_us([&]() { qsa_prepare(pp_leg, stream); }, 10, 50);
            const double us_tight = time_us([&]() { qsa_prepare(pp_tight, stream); }, 10, 50);
            std::printf("[BENCH] %s (B=%d M=%d groups %d->%d): legacy=%7.2f us  tight=%7.2f us  speedup=%.2fx\n",
                        tag.c_str(), B, M, legacy_groups, tight_groups,
                        us_leg, us_tight, us_leg / std::max(0.01, us_tight));
        }
    };

    // 1. 32 streams x 128 tokens (M = 4096): tight max_groups=32 vs legacy 1024, 1D & 2D M-RoPE,
    //    with past_len % 4 in {0, 1, 2, 3}, visible_blocks > 512, and page-boundary crossings.
    {
        std::vector<int32_t> q32(32, 128);
        std::vector<int32_t> past32(32);
        for (int s = 0; s < 32; ++s) {
            past32[static_cast<size_t>(s)] = 2048 + (s % 4) + ((s & 1) ? 63 : 0);
        }
        run_case("tight_groups_32x128_1D", q32, past32, false, true);
        run_case("tight_groups_32x128_2D", q32, past32, true, false);
    }

    // 2. Total lengths 2047, 2048, 2049 crossing the fused (<= 2048) vs 2-kernel (> 2048) threshold.
    {
        std::vector<int32_t> past16(16);
        for (int s = 0; s < 16; ++s) {
            past16[static_cast<size_t>(s)] = (s < 4) ? s : (2049 + (s % 4) + ((s & 1) ? 61 : 0));
        }
        std::vector<int32_t> q2047(16, 128);
        q2047[0] = 127;
        run_case("tight_groups_M2047_fused_1D", q2047, past16, false, false);

        std::vector<int32_t> q2048(16, 128);
        run_case("tight_groups_M2048_fused_1D", q2048, past16, false, true);

        std::vector<int32_t> q2048_ragged = {100, 156, 127, 129, 128, 128, 128, 128,
                                             128, 128, 128, 128, 128, 128, 128, 128};
        run_case("tight_groups_M2048_fused_2D", q2048_ragged, past16, true, false);

        std::vector<int32_t> q2049(16, 128);
        q2049[0] = 129;
        run_case("tight_groups_M2049_split_1D", q2049, past16, false, false);
        run_case("tight_groups_M2049_split_2D", q2049, past16, true, false);
    }

    // 3. Ragged sequence lengths crossing 4-token boundaries with existing non-zero tail states
    //    (past_len % 4 in {1, 2, 3}) across both small positions and page boundaries.
    {
        const std::vector<int32_t> q_rag = {1, 2, 3, 4, 5, 7, 8, 9, 13, 64, 129, 1, 2, 3, 4, 5};
        const std::vector<int32_t> past_rag = {
            1, 2, 3, 2049, 2050, 2051, 2109, 2110, 2111, 2113, 2114, 2115, 5, 6, 7, 2053};
        run_case("tight_groups_ragged_tails_1D", q_rag, past_rag, false, false);
        run_case("tight_groups_ragged_tails_2D", q_rag, past_rag, true, false);
    }

    std::cout << "[PASS] gpu_qsa_batched_prefill_tight_max_groups_parity_and_bench\n";
}

struct ScopedEnvOverride {
    std::string name;
    bool had_prev = false;
    std::string prev;
    ScopedEnvOverride(const char* key, const char* value) : name(key) {
        if (const char* old = std::getenv(key)) {
            had_prev = true;
            prev = old;
        }
        if (value != nullptr) {
            setenv(key, value, 1);
        } else {
            unsetenv(key);
        }
    }
    ~ScopedEnvOverride() {
        if (had_prev) {
            setenv(name.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
    ScopedEnvOverride(const ScopedEnvOverride&) = delete;
    ScopedEnvOverride& operator=(const ScopedEnvOverride&) = delete;
};

template <typename Fn>
double qsa_bench_time_us(cudaStream_t stream, Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_OK(cudaStreamSynchronize(stream));
    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));
    CUDA_OK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_OK(cudaEventRecord(ev1, stream));
    CUDA_OK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_OK(cudaEventDestroy(ev0));
    CUDA_OK(cudaEventDestroy(ev1));
    return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
}

// Verify bit-exact canonical ascending Top-512 parity and benchmark qsa_topk512_large_kernel
// across vis={65536, 131072, 262144} for B=1 and B=4 (including ties, dense plateaus, and NaN/zero).
void test_qsa_topk512_large_128k_1m_parity_and_bench(cudaStream_t stream) {
    std::mt19937 rng(20261231);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (int vis : {65536, 131072, 262144}) {
        const int stride = vis;
        for (int B : {1, 4}) {
            std::vector<float> h_scores(static_cast<size_t>(B) * stride, 0.0f);
            std::vector<int32_t> h_vis(B, vis);
            auto row = [&](int q) -> float* {
                return h_scores.data() + static_cast<size_t>(q) * stride;
            };

            // q=0: realistic sparse positive ReLU-like scores (common Case 1).
            for (int i = 0; i < vis; ++i) {
                const float x = dist(rng);
                row(0)[i] = (x > 0.0f) ? x : 0.0f;
            }
            if (B >= 4) {
                // q=1: exact cutoff ties (300 strictly above + 900 tied at 12.5f -> smallest-index tie-breaking).
                for (int i = 0; i < vis; ++i) row(1)[i] = std::max(0.0f, dist(rng));
                for (int i = 0; i < 300; ++i) row(1)[(i * 197 + 13) % vis] = 20.0f + static_cast<float>(i) * 0.01f;
                for (int i = 0; i < 900; ++i) {
                    const int pos = (i * 71 + 5) % vis;
                    if (row(1)[pos] < 15.0f) row(1)[pos] = 12.5f;
                }
                // q=2: dense plateau (> 4096 elements tied at 9.25f, 200 strictly above -> dense Case 2).
                for (int i = 0; i < vis; ++i) {
                    row(2)[i] = ((i & 7) == 3) ? 9.25f : ((i & 1) ? 0.0f : -1.0f);
                }
                for (int i = 0; i < 200; ++i) row(2)[vis - 1 - i * 19] = 15.0f + static_cast<float>(i);
                // q=3: NaN + -0.0f/+0.0f + negative scores + sparse late spikes (verifies NaN-exact fmaxf tree).
                const float qnan = std::numeric_limits<float>::quiet_NaN();
                for (int i = 0; i < vis; ++i) {
                    if ((i % 13) == 0) row(3)[i] = qnan;
                    else if ((i % 7) == 0) row(3)[i] = -0.0f;
                    else row(3)[i] = dist(rng) - 2.0f;
                }
                for (int i = 0; i < 600; ++i) {
                    row(3)[vis - 600 + i] = 5.0f + static_cast<float>(i & 63) * 0.125f;
                }
            }

            DevBuf<float> d_scores(h_scores.size());
            DevBuf<int32_t> d_vis(B);
            DevBuf<int32_t> d_sel_512(static_cast<size_t>(B) * kQsaTopKBlocks);
            DevBuf<int32_t> d_sel_1024(static_cast<size_t>(B) * kQsaTopKBlocks);
            DevBuf<int32_t> d_sel_split(static_cast<size_t>(B) * kQsaTopKBlocks);
            d_scores.upload(h_scores, stream);
            d_vis.upload(h_vis, stream);

            QsaIndexParams ip{};
            ip.visible_blocks = d_vis.ptr;
            ip.logits_workspace = d_scores.ptr;
            ip.num_queries = B;
            ip.max_visible_blocks = vis;
            ip.logits_stride = stride;

            std::vector<int32_t> out_512, out_1024, out_split;
            {
                ScopedEnvOverride env_no_split("Q4_QSA_TOPK_SPLIT_CTA", "0");
                ScopedEnvOverride env_512("Q4_QSA_TOPK_LARGE_1024", "0");
                ip.selected_blocks = d_sel_512.ptr;
                qsa_topk512(ip, stream);
                out_512 = d_sel_512.download(stream);
            }
            {
                ScopedEnvOverride env_no_split("Q4_QSA_TOPK_SPLIT_CTA", "0");
                ScopedEnvOverride env_1024("Q4_QSA_TOPK_LARGE_1024", "1");
                ip.selected_blocks = d_sel_1024.ptr;
                qsa_topk512(ip, stream);
                out_1024 = d_sel_1024.download(stream);
            }
            {
                ScopedEnvOverride env_split("Q4_QSA_TOPK_SPLIT_CTA", "1");
                ip.selected_blocks = d_sel_split.ptr;
                qsa_topk512(ip, stream);
                out_split = d_sel_split.download(stream);
            }

            expect(out_1024 == out_512,
                   "topk512_large 1024t vs 512t bit-exact vis=" + std::to_string(vis) +
                       " B=" + std::to_string(B));
            expect(out_split == out_1024,
                   "topk512_split_cta vs 1024t bit-exact vis=" + std::to_string(vis) +
                       " B=" + std::to_string(B));

            for (int q = 0; q < B; ++q) {
                std::vector<int32_t> cpu_ref(kQsaTopKBlocks);
                topk512_select_cpu(vis, row(q), cpu_ref.data());
                std::sort(cpu_ref.begin(), cpu_ref.end());
                const int32_t* g = out_split.data() + static_cast<size_t>(q) * kQsaTopKBlocks;
                bool asc = true;
                for (int i = 1; i < kQsaTopKBlocks; ++i) {
                    if (g[i] <= g[i - 1]) asc = false;
                }
                expect(asc, "topk512_large canonical ascending vis=" + std::to_string(vis) +
                                " B=" + std::to_string(B) + " q=" + std::to_string(q));
                expect(std::memcmp(g, cpu_ref.data(), kQsaTopKBlocks * sizeof(int32_t)) == 0,
                       "topk512_large vs cpu vis=" + std::to_string(vis) +
                           " B=" + std::to_string(B) + " q=" + std::to_string(q));
            }

            // Benchmark on clean realistic ReLU scores across all B queries.
            if (B > 1) {
                for (int q = 1; q < B; ++q) {
                    std::copy_n(row(0), vis, row(q));
                }
                d_scores.upload(h_scores, stream);
            }
            ip.selected_blocks = d_sel_split.ptr;
            double us_512 = 0.0, us_1024 = 0.0, us_split = 0.0;
            {
                ScopedEnvOverride env_no_split("Q4_QSA_TOPK_SPLIT_CTA", "0");
                ScopedEnvOverride env_512("Q4_QSA_TOPK_LARGE_1024", "0");
                us_512 = qsa_bench_time_us(stream, [&]() { qsa_topk512(ip, stream); }, 10, 60);
            }
            {
                ScopedEnvOverride env_no_split("Q4_QSA_TOPK_SPLIT_CTA", "0");
                ScopedEnvOverride env_1024("Q4_QSA_TOPK_LARGE_1024", "1");
                us_1024 = qsa_bench_time_us(stream, [&]() { qsa_topk512(ip, stream); }, 10, 60);
            }
            {
                ScopedEnvOverride env_split("Q4_QSA_TOPK_SPLIT_CTA", "1");
                us_split = qsa_bench_time_us(stream, [&]() { qsa_topk512(ip, stream); }, 10, 60);
            }
            std::printf(
                "[BENCH] qsa_topk512_large vis=%6d B=%d: 512t=%6.2f us  1024t=%6.2f us  split_cta=%6.2f us  (vs 1024t=%.2fx, vs 512t=%.2fx)\n",
                vis, B, us_512, us_1024, us_split,
                us_1024 / std::max(0.01, us_split), us_512 / std::max(0.01, us_split));
        }
    }

    // Odd / unaligned tail visibility check (vis = 65539, 131077).
    for (int vis : {65539, 131077}) {
        std::vector<float> h_scores(vis);
        for (int i = 0; i < vis; ++i) h_scores[i] = std::max(0.0f, dist(rng));
        DevBuf<float> d_scores(vis);
        DevBuf<int32_t> d_vis(1), d_sel(kQsaTopKBlocks);
        d_scores.upload(h_scores, stream);
        d_vis.upload({vis}, stream);
        QsaIndexParams ip{};
        ip.visible_blocks = d_vis.ptr;
        ip.logits_workspace = d_scores.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = 1;
        ip.max_visible_blocks = vis;
        ip.logits_stride = vis;
        qsa_topk512(ip, stream);
        const auto got = d_sel.download(stream);
        std::vector<int32_t> cpu_ref(kQsaTopKBlocks);
        topk512_select_cpu(vis, h_scores.data(), cpu_ref.data());
        std::sort(cpu_ref.begin(), cpu_ref.end());
        expect(got == cpu_ref, "topk512_large odd tail vs cpu vis=" + std::to_string(vis));
    }

    std::cout << "[PASS] gpu_qsa_topk512_large_128k_1m_parity_and_bench (vis={65536,131072,262144}, B={1,4}, ties+NaN+odd)\n";
}

// Comprehensive parity, adversarial edge-case, and 20x alternating CUDA Graph coherence test
// for the 3-stage PDL-chained Split-CTA Top-512 kernel across vis={65536,131072,262144,262147}
// and B={1,4,8}.
void test_qsa_topk512_split_cta_parity_and_graph(cudaStream_t stream) {
    qsa_ensure_topk_split_workspace();

    std::mt19937 rng(20261228);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pos_sub = std::ldexp(1.0f, -140);
    const float neg_sub = -std::ldexp(1.0f, -140);
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float neg_inf = -std::numeric_limits<float>::infinity();

    auto mark_sampled_slots = [](int vis, std::vector<uint8_t>& sampled) {
        sampled.assign(static_cast<size_t>(vis), 0u);
        const int n8 = vis >> 3;
        for (int tid = 0; tid < 1024; ++tid) {
            const int b_lo = static_cast<int>((static_cast<int64_t>(tid) * n8) >> 10);
            const int b_hi = static_cast<int>((static_cast<int64_t>(tid + 1) * n8) >> 10);
            const int span = b_hi - b_lo;
            const uint32_t hash = static_cast<uint32_t>(tid) * 2654435761u;
            const int off = (span > 1)
                ? static_cast<int>((static_cast<uint64_t>(hash) * static_cast<uint64_t>(span)) >> 32)
                : 0;
            const int base = (b_lo + off) * 8;
            for (int i = 0; i < 8 && base + i < vis; ++i) {
                sampled[static_cast<size_t>(base + i)] = 1u;
            }
        }
    };

    auto verify_batch = [&](int vis, int stride, int B,
                            const std::vector<int32_t>& h_vis,
                            const std::vector<float>& h_scores,
                            const std::string& tag) {
        DevBuf<float> d_scores(h_scores.size());
        DevBuf<int32_t> d_vis(B);
        DevBuf<int32_t> d_sel_1024(static_cast<size_t>(B) * kQsaTopKBlocks);
        DevBuf<int32_t> d_sel_split(static_cast<size_t>(B) * kQsaTopKBlocks);
        d_scores.upload(h_scores, stream);
        d_vis.upload(h_vis, stream);

        QsaIndexParams ip{};
        ip.visible_blocks = d_vis.ptr;
        ip.logits_workspace = d_scores.ptr;
        ip.num_queries = B;
        ip.max_visible_blocks = vis;
        ip.logits_stride = stride;

        std::vector<int32_t> out_1024, out_split;
        {
            ScopedEnvOverride env_no_split("Q4_QSA_TOPK_SPLIT_CTA", "0");
            ScopedEnvOverride env_1024("Q4_QSA_TOPK_LARGE_1024", "1");
            ip.selected_blocks = d_sel_1024.ptr;
            qsa_topk512(ip, stream);
            out_1024 = d_sel_1024.download(stream);
        }
        {
            ScopedEnvOverride env_split("Q4_QSA_TOPK_SPLIT_CTA", "1");
            ip.selected_blocks = d_sel_split.ptr;
            qsa_topk512(ip, stream);
            out_split = d_sel_split.download(stream);
        }

        expect(out_split == out_1024, tag + ": split_cta vs 1024t bit-exact");
        for (int q = 0; q < B; ++q) {
            const int qvis = h_vis[q];
            std::vector<int32_t> cpu_ref(kQsaTopKBlocks);
            topk512_select_cpu(qvis, h_scores.data() + static_cast<size_t>(q) * stride, cpu_ref.data());
            if (qvis > kQsaTopKBlocks) {
                std::sort(cpu_ref.begin(), cpu_ref.end());
            }
            const int32_t* g = out_split.data() + static_cast<size_t>(q) * kQsaTopKBlocks;
            if (qvis > kQsaTopKBlocks) {
                bool asc = true;
                for (int i = 1; i < kQsaTopKBlocks; ++i) {
                    if (g[i] <= g[i - 1]) asc = false;
                }
                expect(asc, tag + " q=" + std::to_string(q) + ": canonical strictly ascending");
            }
            expect(std::memcmp(g, cpu_ref.data(), kQsaTopKBlocks * sizeof(int32_t)) == 0,
                   tag + " q=" + std::to_string(q) + ": split_cta vs cpu");
        }
    };

    // 1. Parity across vis={65536, 131072, 262144, 262147} and B={1, 4, 8}.
    //    For B=8, populate all 8 adversarial regimes simultaneously in one batch.
    for (int vis : {65536, 131072, 262144, 262147}) {
        const int stride = vis;  // 262147 intentionally exercises odd unaligned strides for B > 1
        std::vector<uint8_t> sampled;
        mark_sampled_slots(vis, sampled);

        for (int B : {1, 4, 8}) {
            std::vector<int32_t> h_vis(B, vis);
            std::vector<float> h_scores(static_cast<size_t>(B) * stride, 0.0f);
            auto row = [&](int q) -> float* {
                return h_scores.data() + static_cast<size_t>(q) * stride;
            };

            // q=0: realistic sparse ReLU distribution (common Case 1).
            for (int i = 0; i < vis; ++i) row(0)[i] = std::max(0.0f, dist(rng));
            if (B >= 4) {
                // q=1: all-zeros (dense tie at +0.0f -> [0..511]).
                std::fill_n(row(1), vis, 0.0f);
                // q=2: massive tie plateau (>4096 tied at 7.5f + 220 strictly above -> dense Case 2b).
                for (int i = 0; i < vis; ++i) {
                    row(2)[i] = ((i % 11) == 4) ? 7.5f : ((i & 1) ? -0.0f : -2.0f);
                }
                for (int i = 0; i < 220; ++i) {
                    row(2)[vis - 1 - i * 17] = 10.0f + static_cast<float>(i) * 0.25f;
                }
                // q=3: NaNs + subnormals + signed zeros + infinities + late spikes.
                for (int i = 0; i < vis; ++i) {
                    const int r = i % 17;
                    if (r == 0 || r == 5) row(3)[i] = qnan;
                    else if (r == 1) row(3)[i] = -0.0f;
                    else if (r == 2) row(3)[i] = +0.0f;
                    else if (r == 3) row(3)[i] = pos_sub;
                    else if (r == 4) row(3)[i] = neg_sub;
                    else if (r == 6) row(3)[i] = neg_inf;
                    else row(3)[i] = dist(rng) - 3.0f;
                }
                for (int i = 0; i < 64; ++i) row(3)[vis - 64 + i] = pos_inf;
                for (int i = 0; i < 600; ++i) {
                    row(3)[vis - 700 + i] = pos_sub * static_cast<float>((i & 15) + 1);
                }
            }
            if (B >= 8) {
                // q=4: exact pivot ties captured across multiple CTAs (<=2048 tied -> Case 2a sort).
                for (int i = 0; i < vis; ++i) row(4)[i] = -1.0f;
                for (int i = 0; i < 310; ++i) {
                    row(4)[(i * 193 + 17) % vis] = 25.0f + static_cast<float>(i) * 0.01f;
                }
                for (int i = 0; i < 1100; ++i) {
                    const int pos = (i * 53 + 9) % vis;
                    if (row(4)[pos] < 10.0f) row(4)[pos] = 12.25f;
                }
                // q=5: forced Stage 1 candidate overflow (>4096 unsampled elements > piv -> Case 3).
                std::fill_n(row(5), vis, 0.0f);
                int placed = 0;
                for (int i = 0; i < vis && placed < 6000; ++i) {
                    if (!sampled[static_cast<size_t>(i)]) {
                        row(5)[i] = 10.0f + static_cast<float>(placed & 255) * 0.0625f;
                        ++placed;
                    }
                }
                // q=6: all-NaN input (piv == 0u -> Stage 0 fallback -> [0..511]).
                std::fill_n(row(6), vis, qnan);
                // q=7: subnormal-only positive/negative ordering near zero (no FTZ flushing).
                for (int i = 0; i < vis; ++i) {
                    row(7)[i] = ((i & 3) == 0) ? neg_sub : -0.0f;
                }
                for (int i = 0; i < 700; ++i) {
                    const int pos = (i * 89 + 3) % vis;
                    row(7)[pos] = std::ldexp(1.0f, -149 + (i % 16));
                }
            }

            verify_batch(vis, stride, B, h_vis, h_scores,
                         "split_cta vis=" + std::to_string(vis) + " B=" + std::to_string(B));
        }
    }

    // 2. Mixed runtime visible_blocks inside a single 1M-bucket batch (vis={0, 300, 4000, 262144}).
    {
        constexpr int kMaxVis = 262144;
        constexpr int kB = 4;
        const std::vector<int32_t> h_vis = {0, 300, 4000, kMaxVis};
        std::vector<float> h_scores(static_cast<size_t>(kB) * kMaxVis, 0.0f);
        for (int q = 0; q < kB; ++q) {
            float* r = h_scores.data() + static_cast<size_t>(q) * kMaxVis;
            for (int i = 0; i < h_vis[q]; ++i) r[i] = std::max(0.0f, dist(rng));
        }
        verify_batch(kMaxVis, kMaxVis, kB, h_vis, h_scores, "split_cta mixed_vis_1m_bucket");
    }

    // 3. 20x alternating CUDA Graph replay coherence test (vis=262144, B=4):
    //    Pattern A and Pattern B mix normal Case 1, Case 2 ties, NaN/subnormals, and overflow
    //    to prove Stage 0 header init + Stage 2 header reset leave zero stale state across replays.
    {
        constexpr int kVis = 262144;
        constexpr int kB = 4;
        std::vector<uint8_t> sampled;
        mark_sampled_slots(kVis, sampled);

        std::vector<float> scores_a(static_cast<size_t>(kB) * kVis, 0.0f);
        std::vector<float> scores_b(static_cast<size_t>(kB) * kVis, 0.0f);
        auto fill_pattern = [&](std::vector<float>& buf, float bias, int seed_shift) {
            auto r = [&](int q) { return buf.data() + static_cast<size_t>(q) * kVis; };
            for (int i = 0; i < kVis; ++i) {
                r(0)[i] = std::max(0.0f, dist(rng) + bias);
                r(1)[i] = ((i + seed_shift) % 13 == 0) ? (8.0f + bias) : 0.0f;
                r(2)[i] = ((i + seed_shift) % 7 == 0) ? qnan : (dist(rng) - 1.0f + bias);
                r(3)[i] = 0.0f;
            }
            for (int i = 0; i < 300; ++i) {
                r(1)[((i * 191 + seed_shift * 37) % kVis)] = 20.0f + static_cast<float>(i) * 0.1f;
            }
            int placed = 0;
            for (int i = seed_shift; i < kVis && placed < 5500; ++i) {
                if (!sampled[static_cast<size_t>(i)]) {
                    r(3)[i] = 12.0f + bias + static_cast<float>((placed + seed_shift) & 127) * 0.125f;
                    ++placed;
                }
            }
        };
        fill_pattern(scores_a, +0.5f, 1);
        fill_pattern(scores_b, -0.25f, 5);

        DevBuf<float> d_scores(static_cast<size_t>(kB) * kVis);
        DevBuf<int32_t> d_vis(kB);
        DevBuf<int32_t> d_sel(static_cast<size_t>(kB) * kQsaTopKBlocks);
        d_vis.upload({kVis, kVis, kVis, kVis}, stream);

        QsaIndexParams ip{};
        ip.visible_blocks = d_vis.ptr;
        ip.logits_workspace = d_scores.ptr;
        ip.selected_blocks = d_sel.ptr;
        ip.num_queries = kB;
        ip.max_visible_blocks = kVis;
        ip.logits_stride = kVis;

        std::vector<int32_t> ref_a, ref_b;
        {
            ScopedEnvOverride env_no_split("Q4_QSA_TOPK_SPLIT_CTA", "0");
            ScopedEnvOverride env_1024("Q4_QSA_TOPK_LARGE_1024", "1");
            d_scores.upload(scores_a, stream);
            qsa_topk512(ip, stream);
            ref_a = d_sel.download(stream);
            d_scores.upload(scores_b, stream);
            qsa_topk512(ip, stream);
            ref_b = d_sel.download(stream);
        }
        expect(ref_a != ref_b, "split_cta graph: patterns A and B must differ");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        {
            ScopedEnvOverride env_split("Q4_QSA_TOPK_SPLIT_CTA", "1");
            CUDA_OK(cudaStreamSynchronize(stream));
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            qsa_topk512(ip, stream);
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        }

        int bad = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_scores.upload(is_a ? scores_a : scores_b, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            const auto got = d_sel.download(stream);
            if (got != (is_a ? ref_a : ref_b)) {
                ++bad;
            }
        }
        expect(bad == 0,
               "split_cta 20x alternating CUDA Graph replay bad=" + std::to_string(bad));

        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }

    std::cout << "[PASS] gpu_qsa_topk512_split_cta_parity_and_graph "
              << "(vis={65536,131072,262144,262147}, B={1,4,8}, zeros/ties/NaN/subnormals/overflow/mixed/20x graph)\n";
}
}  // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") run_bench = true;
        if (std::string(argv[i]) == "--bench-only") { run_bench = true; bench_only = true; }
    }
    int dev_count = 0;
    const cudaError_t probe = cudaGetDeviceCount(&dev_count);
    if (probe == cudaErrorNoDevice || (probe == cudaSuccess && dev_count == 0)) {
        std::cout << "[SKIP] engine_qsa_gpu_test: no CUDA device available\n";
        return 77;
    }
    CUDA_OK(probe);
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    if (!bench_only) {
        test_qsa_prefill_overwrite_coherence_graph(stream);
        test_qsa_prefill_nvfp4_subnormal_and_indexer_parity(stream);
        test_qsa_prefill_multitile_and_coherence_graphs(stream);
        test_qsa_paired_index_topk_and_reduce(stream);
        test_qsa_2q_4q_prefill_and_decode_parity(stream);
        test_qsa_indexer_topk_prepare_parity(stream);
        test_qsa_w19_fused_prepare_dsplit_and_nvfp4_fast_dequant(stream);
        test_qsa_topk512_sampled_pivot_and_128k_parity(stream);
        test_qsa_topk512_periodic_hightie_and_edge_parity(stream);
        test_qsa_w2_prefill_2qb_adaptive4q_and_index32q(stream);
        test_qsa_p29_4q_union_and_topk512_512k_parity(stream);
        test_qsa_pdl_decode_mtp_chain_and_4q_indexer_coherence(stream);
        test_qsa_verify_multistep_and_3tier_index_parity(stream);
        test_qsa_b64_decode_splitk2_and_prefill_pdl_parity(stream);
        test_qsa_r2_stepmajor_indexer_383k_and_sk2_reduce_parity(stream);
        test_qsa_r3_parallel_verify_multistep_and_topk_pingpong(stream);
        test_qsa_strided_qkv_idx_prepare_bitexact(stream);
        test_qsa_lowb_prepare_state_indices_and_has_init(stream);
        test_qsa_lowb_identity_selected_blocks(stream);
        test_qsa_batched_prefill_tight_max_groups_parity_and_bench(stream);
        test_qsa_topk512_large_128k_1m_parity_and_bench(stream);
        test_qsa_topk512_split_cta_parity_and_graph(stream);
    }
    if (run_bench) {
        bench_qsa_decode_and_mtp_128k(stream);
    }

    CUDA_OK(cudaStreamDestroy(stream));
    if (g_failures > 0) {
        std::cerr << "engine_qsa_gpu_test FAILED with " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "ALL engine_qsa_gpu_test checks PASSED\n";
    return 0;
}
