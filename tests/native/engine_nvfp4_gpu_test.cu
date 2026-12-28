// GPU numerical consistency checks & SM120 cold-L2 bandwidth benchmark suite for q4::engine NVFP4 ops.
// Verifies swizzle, W4A16 GEMV/GEMM + PDL（核函数提前启动重叠）, BF16->NVFP4 quantizers, fused SwiGLU + quantize,
// native W4A4 Tensor Core GEMM + CUDA Graph capture/replay, embed_tokens gather, and fused
// lm_head (full logits, greedy argmax, top-k) against portable CPU references.
//
// CLI flags:
//   --bench       Run correctness suite + SM120 cold-L2 bandwidth/latency microbenchmarks.
//   --bench-only  Run ONLY SM120 cold-L2 bandwidth/latency microbenchmarks.

#include "engine/ops/nvfp4_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace q4::engine;

constexpr double kSm120BwRoofGBps = 1645.0;
constexpr float kMuseOutputMultiplier = 0.19611613513818404f;
constexpr float kMuseLogitSoftcap = 20.0f;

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

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n = 0) : count(n) {
        if (n > 0) {
            CUDA_OK(cudaMalloc(&ptr, n * sizeof(T)));
        }
    }
    ~DevBuf() {
        if (ptr) {
            cudaFree(ptr);
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& h, cudaStream_t s = nullptr) const {
        if (count > 0) {
            CUDA_OK(cudaMemcpyAsync(ptr, h.data(), std::min(count, h.size()) * sizeof(T),
                                    cudaMemcpyHostToDevice, s));
        }
    }
    void fill(uint8_t byte_val, cudaStream_t s = nullptr) const {
        if (count > 0) {
            CUDA_OK(cudaMemsetAsync(ptr, byte_val, count * sizeof(T), s));
        }
    }
    std::vector<T> download(cudaStream_t s = nullptr) const {
        std::vector<T> h(count);
        if (count > 0) {
            CUDA_OK(cudaMemcpyAsync(h.data(), ptr, count * sizeof(T),
                                    cudaMemcpyDeviceToHost, s));
            CUDA_OK(cudaStreamSynchronize(s));
        }
        return h;
    }
};

// Minimal zero-spill L2 flush kernel (STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0).
__global__ void flush_l2_kernel(uint4* __restrict__ buf, size_t n_vec4, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_vec4; i += stride) {
        buf[i] = make_uint4(seed, seed ^ static_cast<uint32_t>(i),
                            seed + 1u, static_cast<uint32_t>(i >> 32));
    }
}

struct L2Flusher {
    DevBuf<uint4> buf;
    uint32_t seq = 1u;
    explicit L2Flusher(size_t bytes = size_t{256} << 20)
        : buf(bytes / sizeof(uint4)) {}
    void flush(cudaStream_t s) {
        const size_t n = buf.count;
        const int blocks = static_cast<int>(std::min<size_t>((n + 255u) / 256u, 188u * 8u));
        flush_l2_kernel<<<blocks, 256, 0, s>>>(buf.ptr, n, seq++);
    }
};

struct HostNvfp4Weight {
    int rows = 0;
    int cols = 0;
    float weight_scale_2 = 1.0f;
    float input_scale = 0.0f;
    std::vector<uint8_t> data;           // [rows, cols/2]
    std::vector<uint8_t> scale;          // [rows, cols/16]
    std::vector<uint8_t> scale_swizzled; // [pad128(rows), pad4(cols/16)]
};

struct DevNvfp4Weight {
    DevBuf<uint8_t> data;
    DevBuf<uint8_t> scale;
    DevBuf<uint8_t> scale_swizzled;
    DevBuf<float> weight_scale_2_dev;
    DevBuf<float> input_scale_dev;
    Nvfp4WeightView view{};

    DevNvfp4Weight(const HostNvfp4Weight& h, bool with_swizzle, cudaStream_t s)
        : data(h.data.size()),
          scale(h.scale.size()),
          scale_swizzled(with_swizzle ? h.scale_swizzled.size() : 0u),
          weight_scale_2_dev(1u),
          input_scale_dev(h.input_scale > 0.0f ? 1u : 0u) {
        data.upload(h.data, s);
        scale.upload(h.scale, s);
        if (with_swizzle) {
            scale_swizzled.upload(h.scale_swizzled, s);
        }
        weight_scale_2_dev.upload({h.weight_scale_2}, s);
        if (h.input_scale > 0.0f) {
            input_scale_dev.upload({h.input_scale}, s);
        }
        view.data = data.ptr;
        view.scale = scale.ptr;
        view.scale_swizzled = with_swizzle ? scale_swizzled.ptr : nullptr;
        view.weight_scale_2_dev = weight_scale_2_dev.ptr;
        view.input_scale_dev = (h.input_scale > 0.0f) ? input_scale_dev.ptr : nullptr;
        view.weight_scale_2 = h.weight_scale_2;
        view.input_scale = h.input_scale;
        view.rows = static_cast<size_t>(h.rows);
        view.cols = static_cast<size_t>(h.cols);
    }
};

// Generates realistic NVFP4 weights (packed E2M1 + finite positive E4M3FN block scales).
HostNvfp4Weight make_random_nvfp4_weight(int rows, int cols, uint32_t seed,
                                         bool build_swizzle = true,
                                         float weight_scale_2 = 0.0023f,
                                         float input_scale = 0.0f) {
    HostNvfp4Weight w;
    w.rows = rows;
    w.cols = cols;
    w.weight_scale_2 = weight_scale_2;
    w.input_scale = input_scale;
    const size_t data_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols / 2);
    const size_t k_blocks = static_cast<size_t>(cols / kNvfp4BlockSize);
    const size_t scale_bytes = static_cast<size_t>(rows) * k_blocks;
    w.data.resize(data_bytes);
    w.scale.resize(scale_bytes);

    std::mt19937 rng(seed);
    for (size_t i = 0; i < data_bytes; ++i) {
        w.data[i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    // Realistic positive FP8 E4M3FN block scales in [0.125 .. 16.0] (exp=4..11, mant=0..7).
    for (size_t i = 0; i < scale_bytes; ++i) {
        const uint32_t exp = 4u + (rng() % 8u);
        const uint32_t mant = rng() & 0x7u;
        w.scale[i] = static_cast<uint8_t>((exp << 3) | mant);
    }
    if (build_swizzle) {
        w.scale_swizzled.resize(nvfp4_swizzled_sf_size(static_cast<size_t>(rows),
                                                       static_cast<size_t>(cols)));
        nvfp4_swizzle_scales_ref_cpu(w.scale.data(), w.scale_swizzled.data(),
                                     static_cast<size_t>(rows), static_cast<size_t>(cols));
    }
    return w;
}

// Fast weight generator for huge shapes (microbench / full-vocab tests).
HostNvfp4Weight make_fast_nvfp4_weight(int rows, int cols, uint32_t seed,
                                       bool build_swizzle = false,
                                       float weight_scale_2 = 0.0021f,
                                       float input_scale = 0.0f) {
    HostNvfp4Weight w;
    w.rows = rows;
    w.cols = cols;
    w.weight_scale_2 = weight_scale_2;
    w.input_scale = input_scale;
    const size_t data_bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols / 2);
    const size_t k_blocks = static_cast<size_t>(cols / kNvfp4BlockSize);
    const size_t scale_bytes = static_cast<size_t>(rows) * k_blocks;
    w.data.resize(data_bytes);
    w.scale.resize(scale_bytes);

    // SplitMix-style fast PRNG.
    uint64_t st = static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL + 1ULL;
    auto next_u64 = [&]() -> uint64_t {
        st += 0x9E3779B97F4A7C15ULL;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    uint64_t* dp = reinterpret_cast<uint64_t*>(w.data.data());
    const size_t d64 = data_bytes / 8u;
    for (size_t i = 0; i < d64; ++i) {
        dp[i] = next_u64();
    }
    for (size_t i = d64 * 8u; i < data_bytes; ++i) {
        w.data[i] = static_cast<uint8_t>(next_u64() & 0xFFu);
    }
    for (size_t i = 0; i < scale_bytes; ++i) {
        const uint32_t r = static_cast<uint32_t>(next_u64());
        w.scale[i] = static_cast<uint8_t>(((4u + (r & 7u)) << 3) | ((r >> 3) & 7u));
    }
    if (build_swizzle) {
        w.scale_swizzled.resize(nvfp4_swizzled_sf_size(static_cast<size_t>(rows),
                                                       static_cast<size_t>(cols)));
        nvfp4_swizzle_scales_ref_cpu(w.scale.data(), w.scale_swizzled.data(),
                                     static_cast<size_t>(rows), static_cast<size_t>(cols));
    }
    return w;
}

std::vector<uint16_t> make_random_bf16(size_t count, uint32_t seed, float stddev = 0.8f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<uint16_t> out(count);
    for (auto& v : out) {
        v = f32_to_bf16_bits(dist(rng));
    }
    return out;
}

float max_abs_bf16(const std::vector<uint16_t>& v) {
    float amax = 0.0f;
    for (uint16_t h : v) {
        amax = std::max(amax, std::fabs(bf16_bits_to_f32(h)));
    }
    return amax;
}

std::vector<int> sample_cols(int n, int max_samples, uint32_t seed) {
    if (n <= max_samples) {
        std::vector<int> all(static_cast<size_t>(n));
        std::iota(all.begin(), all.end(), 0);
        return all;
    }
    std::vector<int> cols;
    cols.reserve(static_cast<size_t>(max_samples));
    for (int c : {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, n - 2, n - 1}) {
        if (c >= 0 && c < n) {
            cols.push_back(c);
        }
    }
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, n - 1);
    while (static_cast<int>(cols.size()) < max_samples) {
        cols.push_back(dist(rng));
    }
    std::sort(cols.begin(), cols.end());
    cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
    return cols;
}

struct ErrStats {
    double cosine = 1.0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double ref_amax = 0.0;
    bool all_finite = true;
};

ErrStats compare_f32_vecs(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats st{};
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            st.all_finite = false;
            continue;
        }
        dot += g * r;
        ng += g * g;
        nr += r * r;
        const double d = std::fabs(g - r);
        st.max_abs = std::max(st.max_abs, d);
        st.ref_amax = std::max(st.ref_amax, std::fabs(r));
        if (std::fabs(r) > 1e-2 * std::max(st.ref_amax, 1.0)) {
            st.max_rel = std::max(st.max_rel, d / std::fabs(r));
        }
    }
    if (ng == 0.0 && nr == 0.0) {
        st.cosine = 1.0;
    } else if (ng == 0.0 || nr == 0.0) {
        st.cosine = 0.0;
    } else {
        st.cosine = dot / (std::sqrt(ng) * std::sqrt(nr));
    }
    return st;
}

void nvfp4_dequant_swizzled_row_cpu(const uint8_t* packed_row,
                                    const uint8_t* sf_swizzled,
                                    int row,
                                    int k,
                                    float global_scale,
                                    float* out_f32) {
    const size_t k_blocks = static_cast<size_t>(k / kNvfp4BlockSize);
    const size_t k_blocks_pad = nvfp4_swizzled_sf_k_blocks(static_cast<size_t>(k));
    for (size_t b = 0; b < k_blocks; ++b) {
        const size_t off = nvfp4_swizzled_sf_offset(static_cast<size_t>(row), b, k_blocks_pad);
        const float s = fp8_e4m3fn_to_f32(sf_swizzled[off]) * global_scale;
        const size_t col0 = b * static_cast<size_t>(kNvfp4BlockSize);
        for (size_t i = 0; i < 8; ++i) {
            const uint8_t byte = packed_row[b * 8 + i];
            out_f32[col0 + i * 2 + 0] = fp4_e2m1_nibble_to_f32(byte & 0xFu) * s;
            out_f32[col0 + i * 2 + 1] = fp4_e2m1_nibble_to_f32((byte >> 4) & 0xFu) * s;
        }
    }
}

void check_swizzled_quant_vs_cpu(const std::vector<float>& ref_rows_f32,
                                 const std::vector<uint8_t>& got_fp4,
                                 const std::vector<uint8_t>& got_sf,
                                 const std::vector<float>& got_gscale,
                                 int m,
                                 int k,
                                 float static_input_scale,
                                 Nvfp4ActScaleMode mode,
                                 const std::string& tag) {
    const size_t k_blocks = static_cast<size_t>(k / kNvfp4BlockSize);
    const size_t k_blocks_pad = nvfp4_swizzled_sf_k_blocks(static_cast<size_t>(k));
    const size_t row_bytes = static_cast<size_t>(k / 2);

    float batch_amax = 0.0f;
    for (float v : ref_rows_f32) {
        batch_amax = std::max(batch_amax, std::fabs(v));
    }

    float expected_batch_g2 = static_input_scale;
    if (mode == Nvfp4ActScaleMode::DynamicPerTensor) {
        expected_batch_g2 = batch_amax / kNvfp4GlobalScaleNum;
        expect(got_gscale.size() >= 1u, tag + ": missing gscale[0]");
        if (!got_gscale.empty()) {
            const double rel = std::fabs(got_gscale[0] - expected_batch_g2) /
                               std::max(static_cast<double>(expected_batch_g2), 1e-12);
            expect(rel < 1e-4, tag + ": DynamicPerTensor gscale rel_err=" + std::to_string(rel));
        }
    } else if (mode == Nvfp4ActScaleMode::StaticPerTensor && !got_gscale.empty()) {
        const double rel = std::fabs(got_gscale[0] - static_input_scale) /
                           std::max(static_cast<double>(static_input_scale), 1e-12);
        expect(rel < 1e-5, tag + ": StaticPerTensor gscale rel_err=" + std::to_string(rel));
    }

    std::vector<uint8_t> ref_fp4_row(row_bytes);
    std::vector<uint8_t> ref_sf_row(k_blocks);
    std::vector<float> got_deq(static_cast<size_t>(m) * static_cast<size_t>(k));
    std::vector<float> ref_deq(static_cast<size_t>(m) * static_cast<size_t>(k));
    size_t exact_sf = 0;
    size_t total_sf = 0;
    size_t sentinel_hits = 0;

    for (int r = 0; r < m; ++r) {
        const float* xrow = ref_rows_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(k);
        float row_g2 = expected_batch_g2;
        if (mode == Nvfp4ActScaleMode::DynamicPerToken) {
            float row_amax = 0.0f;
            for (int c = 0; c < k; ++c) {
                row_amax = std::max(row_amax, std::fabs(xrow[c]));
            }
            row_g2 = row_amax / kNvfp4GlobalScaleNum;
            const double rel = std::fabs(got_gscale[static_cast<size_t>(r)] - row_g2) /
                               std::max(static_cast<double>(row_g2), 1e-12);
            expect(rel < 1e-4, tag + ": DynamicPerToken gscale row=" + std::to_string(r) +
                                   " rel_err=" + std::to_string(rel));
        }

        nvfp4_quantize_row_ref_cpu(xrow, static_cast<size_t>(k), row_g2,
                                   ref_fp4_row.data(), ref_sf_row.data());
        nvfp4_dequant_row_ref_cpu(ref_fp4_row.data(), ref_sf_row.data(), row_g2,
                                  static_cast<size_t>(k),
                                  ref_deq.data() + static_cast<size_t>(r) * static_cast<size_t>(k));
        const float use_g2 = (mode == Nvfp4ActScaleMode::DynamicPerToken)
                                 ? got_gscale[static_cast<size_t>(r)]
                                 : (got_gscale.empty() ? static_input_scale : got_gscale[0]);
        nvfp4_dequant_swizzled_row_cpu(got_fp4.data() + static_cast<size_t>(r) * row_bytes,
                                       got_sf.data(), r, k, use_g2,
                                       got_deq.data() + static_cast<size_t>(r) * static_cast<size_t>(k));

        for (size_t b = 0; b < k_blocks; ++b) {
            const size_t off = nvfp4_swizzled_sf_offset(static_cast<size_t>(r), b, k_blocks_pad);
            if (got_sf[off] == 0xA5u) {
                ++sentinel_hits;
            }
            if (got_sf[off] == ref_sf_row[b]) {
                ++exact_sf;
            }
            ++total_sf;
        }
    }

    const ErrStats st = compare_f32_vecs(got_deq, ref_deq);
    expect(st.all_finite, tag + ": non-finite dequantized value");
    expect(sentinel_hits == 0u, tag + ": untouched 0xA5 sentinel at valid SF offset");
    expect(st.cosine > 0.9999,
           tag + ": cosine=" + std::to_string(st.cosine) +
               " max_abs=" + std::to_string(st.max_abs));
    const double sf_match = total_sf > 0 ? static_cast<double>(exact_sf) / total_sf : 1.0;
    expect(sf_match >= 0.98, tag + ": sf_match=" + std::to_string(sf_match));
}

// -----------------------------------------------------------------------------
// a) swizzle_nvfp4_scales_128x4 bit-exact match vs CPU reference
// -----------------------------------------------------------------------------
void test_swizzle_gpu(cudaStream_t stream) {
    for (int n : {1, 17, 128, 256, 6656, 8704}) {
        for (int k : {64, 4096, 6656}) {
            const size_t k_blocks = static_cast<size_t>(k / kNvfp4BlockSize);
            const size_t lin_bytes = static_cast<size_t>(n) * k_blocks;
            const size_t sw_bytes = nvfp4_swizzled_sf_size(static_cast<size_t>(n),
                                                           static_cast<size_t>(k));
            std::vector<uint8_t> h_lin(lin_bytes);
            for (size_t i = 0; i < lin_bytes; ++i) {
                h_lin[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
            }
            std::vector<uint8_t> h_ref(sw_bytes, 0xCCu);
            nvfp4_swizzle_scales_ref_cpu(h_lin.data(), h_ref.data(),
                                         static_cast<size_t>(n), static_cast<size_t>(k));

            DevBuf<uint8_t> d_lin(lin_bytes), d_sw(sw_bytes);
            d_lin.upload(h_lin, stream);
            d_sw.fill(0xA5u, stream); // verify padding cells are zeroed too
            swizzle_nvfp4_scales_128x4(d_lin.ptr, d_sw.ptr, n, k, stream);
            CUDA_OK(cudaGetLastError());

            const auto h_got = d_sw.download(stream);
            expect(h_got == h_ref,
                   "swizzle_128x4 N=" + std::to_string(n) + " K=" + std::to_string(k));
        }
    }
    std::cout << "[PASS] gpu_swizzle_nvfp4_scales_128x4\n";
}

// -----------------------------------------------------------------------------
// b) nvfp4_gemm_w4a16 numerical match + PDL（核函数提前启动重叠） chaining
// -----------------------------------------------------------------------------
void test_w4a16_gpu(cudaStream_t stream) {
    const std::pair<int, int> shapes[] = {
        {256, 6656},
        {8704, 6656},
        {6656, 4096},
        {6656, 19968},
        {39936, 6656},
        {6656, 33280},
    };
    const int ms[] = {1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128};

    for (size_t si = 0; si < std::size(shapes); ++si) {
        const int n = shapes[si].first;
        const int k = shapes[si].second;
        const HostNvfp4Weight hw = make_fast_nvfp4_weight(n, k, 1000u + static_cast<uint32_t>(si),
                                                          false, 0.0023f, 0.0f);
        DevNvfp4Weight dw(hw, false, stream);

        const int n_samples = (n <= 512) ? n : 64;
        const auto cols = sample_cols(n, n_samples, 5000u + static_cast<uint32_t>(si));
        const size_t k_blocks = static_cast<size_t>(k / kNvfp4BlockSize);

        // Pre-dequantize sampled weight rows on CPU once per shape.
        std::vector<std::vector<float>> w_deq(cols.size(), std::vector<float>(static_cast<size_t>(k)));
        for (size_t ci = 0; ci < cols.size(); ++ci) {
            const int c = cols[ci];
            nvfp4_dequant_row_ref_cpu(hw.data.data() + static_cast<size_t>(c) * (k / 2),
                                      hw.scale.data() + static_cast<size_t>(c) * k_blocks,
                                      hw.weight_scale_2, static_cast<size_t>(k), w_deq[ci].data());
        }

        const int max_m = 128;
        const auto hx = make_random_bf16(static_cast<size_t>(max_m) * static_cast<size_t>(k),
                                         9000u + static_cast<uint32_t>(si), 0.75f);
        DevBuf<uint16_t> dx(hx.size()), dy(static_cast<size_t>(max_m) * static_cast<size_t>(n));
        dx.upload(hx, stream);

        // Small scratch workspace for optional split-K paths.
        DevBuf<uint8_t> dws(size_t{16} << 20);

        for (int m : ms) {
            dy.fill(0x55u, stream);
            nvfp4_gemm_w4a16(reinterpret_cast<const __nv_bfloat16*>(dx.ptr),
                             dw.view,
                             reinterpret_cast<__nv_bfloat16*>(dy.ptr),
                             m, dws.ptr, dws.count, stream, false, false);
            CUDA_OK(cudaGetLastError());

            const auto hy = dy.download(stream);
            std::vector<float> got_s, ref_s;
            got_s.reserve(static_cast<size_t>(m) * cols.size());
            ref_s.reserve(static_cast<size_t>(m) * cols.size());

            for (int r = 0; r < m; ++r) {
                const uint16_t* xrow = hx.data() + static_cast<size_t>(r) * static_cast<size_t>(k);
                for (size_t ci = 0; ci < cols.size(); ++ci) {
                    double acc = 0.0;
                    const float* wrow = w_deq[ci].data();
                    for (int j = 0; j < k; ++j) {
                        acc += static_cast<double>(bf16_bits_to_f32(xrow[j])) *
                               static_cast<double>(wrow[j]);
                    }
                    ref_s.push_back(static_cast<float>(acc));
                    got_s.push_back(
                        bf16_bits_to_f32(hy[static_cast<size_t>(r) * static_cast<size_t>(n) +
                                            static_cast<size_t>(cols[ci])]));
                }
            }
            const ErrStats st = compare_f32_vecs(got_s, ref_s);
            const std::string tag = "w4a16 M=" + std::to_string(m) + " N=" + std::to_string(n) +
                                    " K=" + std::to_string(k);
            expect(st.all_finite, tag + ": non-finite output");
            const double abs_tol = 0.025 * std::max(st.ref_amax, 1.0);
            expect(st.cosine > 0.9999, tag + ": cosine=" + std::to_string(st.cosine));
            expect(st.max_abs <= abs_tol,
                   tag + ": max_abs=" + std::to_string(st.max_abs) +
                       " tol=" + std::to_string(abs_tol));
        }
    }

    // PDL（核函数提前启动重叠） chaining test: gemm1(pdl_trigger=true) -> gemm2(pdl_wait=true, pdl_trigger=true)
    {
        const int k1 = 6656, n1 = 256, n2 = 256;
        const auto hw1 = make_random_nvfp4_weight(n1, k1, 7101u, false, 0.0025f);
        const auto hw2 = make_random_nvfp4_weight(n2, n1, 7102u, false, 0.0031f);
        DevNvfp4Weight dw1(hw1, false, stream), dw2(hw2, false, stream);
        DevBuf<uint8_t> dws(size_t{8} << 20);

        for (int m : {1, 4, 8, 16}) {
            const auto hx = make_random_bf16(static_cast<size_t>(m) * k1, 7200u + m, 0.8f);
            DevBuf<uint16_t> dx(hx.size()), dmid_ref(m * n1), dout_ref(m * n2),
                dmid_pdl(m * n1), dout_pdl(m * n2);
            dx.upload(hx, stream);

            nvfp4_gemm_w4a16(reinterpret_cast<const __nv_bfloat16*>(dx.ptr), dw1.view,
                             reinterpret_cast<__nv_bfloat16*>(dmid_ref.ptr), m,
                             dws.ptr, dws.count, stream, false, false);
            nvfp4_gemm_w4a16(reinterpret_cast<const __nv_bfloat16*>(dmid_ref.ptr), dw2.view,
                             reinterpret_cast<__nv_bfloat16*>(dout_ref.ptr), m,
                             dws.ptr, dws.count, stream, false, false);

            nvfp4_gemm_w4a16(reinterpret_cast<const __nv_bfloat16*>(dx.ptr), dw1.view,
                             reinterpret_cast<__nv_bfloat16*>(dmid_pdl.ptr), m,
                             dws.ptr, dws.count, stream, false, true);
            nvfp4_gemm_w4a16(reinterpret_cast<const __nv_bfloat16*>(dmid_pdl.ptr), dw2.view,
                             reinterpret_cast<__nv_bfloat16*>(dout_pdl.ptr), m,
                             dws.ptr, dws.count, stream, true, true);
            CUDA_OK(cudaGetLastError());

            expect(dmid_pdl.download(stream) == dmid_ref.download(stream),
                   "w4a16 PDL mid mismatch M=" + std::to_string(m));
            expect(dout_pdl.download(stream) == dout_ref.download(stream),
                   "w4a16 PDL out mismatch M=" + std::to_string(m));
        }
    }
    std::cout << "[PASS] gpu_nvfp4_gemm_w4a16 (+ PDL chaining)\n";
}

// -----------------------------------------------------------------------------
// c) quantize_bf16_to_nvfp4_swizzled (all 3 scale modes)
// -----------------------------------------------------------------------------
void test_quantize_bf16_gpu(cudaStream_t stream) {
    const Nvfp4ActScaleMode modes[] = {
        Nvfp4ActScaleMode::StaticPerTensor,
        Nvfp4ActScaleMode::DynamicPerTensor,
        Nvfp4ActScaleMode::DynamicPerToken,
    };
    const char* mode_names[] = {"StaticPerTensor", "DynamicPerTensor", "DynamicPerToken"};

    for (int k : {256, 6656}) {
        for (int m : {1, 7, 16, 128, 129}) {
            const auto hx = make_random_bf16(static_cast<size_t>(m) * static_cast<size_t>(k),
                                             3000u + static_cast<uint32_t>(m * 17 + k), 1.2f);
            std::vector<float> hx_f32(hx.size());
            float amax = 0.0f;
            for (size_t i = 0; i < hx.size(); ++i) {
                hx_f32[i] = bf16_bits_to_f32(hx[i]);
                amax = std::max(amax, std::fabs(hx_f32[i]));
            }
            const float static_s = std::max(amax / kNvfp4GlobalScaleNum, 1e-6f);
            const size_t fp4_bytes = static_cast<size_t>(m) * static_cast<size_t>(k / 2);
            const size_t sf_bytes = nvfp4_swizzled_sf_size(static_cast<size_t>(m),
                                                           static_cast<size_t>(k));

            DevBuf<uint16_t> dx(hx.size());
            dx.upload(hx, stream);
            DevBuf<uint8_t> d_fp4(fp4_bytes), d_sf(sf_bytes);
            DevBuf<float> d_gs(static_cast<size_t>(m));

            for (int mi = 0; mi < 3; ++mi) {
                d_fp4.fill(0x55u, stream);
                d_sf.fill(0xA5u, stream);
                d_gs.fill(0x00u, stream);
                quantize_bf16_to_nvfp4_swizzled(
                    reinterpret_cast<const __nv_bfloat16*>(dx.ptr),
                    d_fp4.ptr, d_sf.ptr, d_gs.ptr,
                    m, k, static_s, modes[mi], stream);
                CUDA_OK(cudaGetLastError());

                const auto h_fp4 = d_fp4.download(stream);
                const auto h_sf = d_sf.download(stream);
                auto h_gs = d_gs.download(stream);
                if (modes[mi] != Nvfp4ActScaleMode::DynamicPerToken) {
                    h_gs.resize(1);
                }
                check_swizzled_quant_vs_cpu(
                    hx_f32, h_fp4, h_sf, h_gs, m, k, static_s, modes[mi],
                    std::string("quant_bf16_") + mode_names[mi] +
                        " M=" + std::to_string(m) + " K=" + std::to_string(k));
            }
        }
    }
    std::cout << "[PASS] gpu_quantize_bf16_to_nvfp4_swizzled\n";
}

// -----------------------------------------------------------------------------
// d) fused_swiglu_bf16 & fused_swiglu_quantize_nvfp4_swizzled
// -----------------------------------------------------------------------------
void test_fused_swiglu_gpu(cudaStream_t stream) {
    const Nvfp4ActScaleMode modes[] = {
        Nvfp4ActScaleMode::StaticPerTensor,
        Nvfp4ActScaleMode::DynamicPerTensor,
        Nvfp4ActScaleMode::DynamicPerToken,
    };
    const char* mode_names[] = {"StaticPerTensor", "DynamicPerTensor", "DynamicPerToken"};

    for (int inter : {256, 19968}) {
        for (int m : {1, 8, 16, 64}) {
            const size_t gu_elems = static_cast<size_t>(m) * static_cast<size_t>(inter) * 2u;
            const auto h_gu = make_random_bf16(gu_elems,
                                               4000u + static_cast<uint32_t>(m * 31 + inter), 0.9f);

            std::vector<float> ref_f32(static_cast<size_t>(m) * static_cast<size_t>(inter));
            float amax = 0.0f;
            for (int r = 0; r < m; ++r) {
                const size_t base = static_cast<size_t>(r) * static_cast<size_t>(inter) * 2u;
                for (int c = 0; c < inter; ++c) {
                    const float g = bf16_bits_to_f32(h_gu[base + static_cast<size_t>(c)]);
                    const float u = bf16_bits_to_f32(h_gu[base + static_cast<size_t>(inter + c)]);
                    const float v = (g * sigmoid_f32(g)) * u;
                    ref_f32[static_cast<size_t>(r) * static_cast<size_t>(inter) +
                            static_cast<size_t>(c)] = v;
                    amax = std::max(amax, std::fabs(v));
                }
            }
            const float static_s = std::max(amax / kNvfp4GlobalScaleNum, 1e-6f);

            DevBuf<uint16_t> d_gu(gu_elems), d_bf16(ref_f32.size());
            d_gu.upload(h_gu, stream);

            // 1. fused_swiglu_bf16
            fused_swiglu_bf16(reinterpret_cast<const __nv_bfloat16*>(d_gu.ptr),
                              reinterpret_cast<__nv_bfloat16*>(d_bf16.ptr),
                              m, inter, stream, false, false);
            CUDA_OK(cudaGetLastError());
            const auto h_bf16 = d_bf16.download(stream);
            std::vector<float> got_bf16_f32(h_bf16.size());
            for (size_t i = 0; i < h_bf16.size(); ++i) {
                got_bf16_f32[i] = bf16_bits_to_f32(h_bf16[i]);
            }
            const ErrStats st = compare_f32_vecs(got_bf16_f32, ref_f32);
            expect(st.all_finite && st.cosine > 0.99999 &&
                       st.max_abs <= 0.02 * std::max(st.ref_amax, 1.0),
                   "fused_swiglu_bf16 M=" + std::to_string(m) +
                       " inter=" + std::to_string(inter) +
                       " cos=" + std::to_string(st.cosine) +
                       " max_abs=" + std::to_string(st.max_abs));

            // 2. fused_swiglu_quantize_nvfp4_swizzled (all 3 modes)
            const size_t fp4_bytes = static_cast<size_t>(m) * static_cast<size_t>(inter / 2);
            const size_t sf_bytes = nvfp4_swizzled_sf_size(static_cast<size_t>(m),
                                                           static_cast<size_t>(inter));
            DevBuf<uint8_t> d_fp4(fp4_bytes), d_sf(sf_bytes);
            DevBuf<float> d_gs(static_cast<size_t>(m));

            for (int mi = 0; mi < 3; ++mi) {
                d_fp4.fill(0x55u, stream);
                d_sf.fill(0xA5u, stream);
                d_gs.fill(0x00u, stream);
                fused_swiglu_quantize_nvfp4_swizzled(
                    reinterpret_cast<const __nv_bfloat16*>(d_gu.ptr),
                    d_fp4.ptr, d_sf.ptr, d_gs.ptr,
                    m, inter, static_s, modes[mi], stream);
                CUDA_OK(cudaGetLastError());

                const auto h_fp4 = d_fp4.download(stream);
                const auto h_sf = d_sf.download(stream);
                auto h_gs = d_gs.download(stream);
                if (modes[mi] != Nvfp4ActScaleMode::DynamicPerToken) {
                    h_gs.resize(1);
                }
                check_swizzled_quant_vs_cpu(
                    ref_f32, h_fp4, h_sf, h_gs, m, inter, static_s, modes[mi],
                    std::string("swiglu_quant_") + mode_names[mi] +
                        " M=" + std::to_string(m) + " inter=" + std::to_string(inter));
            }
        }
    }
    std::cout << "[PASS] gpu_fused_swiglu_bf16 & gpu_fused_swiglu_quantize_nvfp4_swizzled\n";
}

// -----------------------------------------------------------------------------
// e) nvfp4_gemm_w4a4 & nvfp4_gemm_w4a4_prequant + warmup + CUDA Graph
// -----------------------------------------------------------------------------
void test_w4a4_gpu(cudaStream_t stream) {
    const Nvfp4ActScaleMode modes[] = {
        Nvfp4ActScaleMode::StaticPerTensor,
        Nvfp4ActScaleMode::DynamicPerTensor,
        Nvfp4ActScaleMode::DynamicPerToken,
    };
    const char* mode_names[] = {"StaticPerTensor", "DynamicPerTensor", "DynamicPerToken"};

    const int n = 8704;
    const int k = 6656;
    const int max_m = 512;
    const int ms[] = {1, 4, 8, 16, 32, 64, 128, 512};

    const auto hx_all = make_random_bf16(static_cast<size_t>(max_m) * static_cast<size_t>(k),
                                         6100u, 0.8f);
    const float amax = max_abs_bf16(hx_all);
    const float static_input_scale = std::max(amax / kNvfp4GlobalScaleNum, 1e-6f);

    const auto hw = make_fast_nvfp4_weight(n, k, 6200u, true, 0.0022f, static_input_scale);
    DevNvfp4Weight dw(hw, true, stream);

    const size_t ws_bytes = nvfp4_w4a4_workspace_bytes(max_m, k, kNvfp4LtDefaultWorkspaceBytes);
    DevBuf<uint8_t> d_ws(ws_bytes);
    DevBuf<uint8_t> d_lt_ws(kNvfp4LtDefaultWorkspaceBytes);
    DevBuf<uint16_t> d_x(hx_all.size()), d_y(static_cast<size_t>(max_m) * static_cast<size_t>(n));
    d_x.upload(hx_all, stream);

    const size_t k_blocks = static_cast<size_t>(k / kNvfp4BlockSize);
    const auto cols = sample_cols(n, 48, 6300u);
    std::vector<std::vector<float>> w_deq(cols.size(), std::vector<float>(static_cast<size_t>(k)));
    for (size_t ci = 0; ci < cols.size(); ++ci) {
        const int c = cols[ci];
        nvfp4_dequant_row_ref_cpu(hw.data.data() + static_cast<size_t>(c) * (k / 2),
                                  hw.scale.data() + static_cast<size_t>(c) * k_blocks,
                                  hw.weight_scale_2, static_cast<size_t>(k), w_deq[ci].data());
    }

    for (int m : ms) {
        const bool warmed = warmup_nvfp4_w4a4_lt(m, n, k, kNvfp4LtDefaultWorkspaceBytes, stream);
        expect(warmed, "warmup_nvfp4_w4a4_lt failed M=" + std::to_string(m));

        const size_t a_fp4_bytes = static_cast<size_t>(m) * static_cast<size_t>(k / 2);
        const size_t a_sf_bytes = nvfp4_swizzled_sf_size(static_cast<size_t>(m),
                                                         static_cast<size_t>(k));
        DevBuf<uint8_t> d_a_fp4(a_fp4_bytes), d_a_sf(a_sf_bytes);
        DevBuf<float> d_a_gs(static_cast<size_t>(m));

        for (int mi = 0; mi < 3; ++mi) {
            // 1. Pre-quantize on GPU, run prequant TC GEMM, compare against CPU matmul of EXACT
            //    downloaded quantized A and W (isolates TC matmul accuracy!).
            quantize_bf16_to_nvfp4_swizzled(
                reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                d_a_fp4.ptr, d_a_sf.ptr, d_a_gs.ptr,
                m, k, static_input_scale, modes[mi], stream);
            CUDA_OK(cudaGetLastError());

            d_y.fill(0x55u, stream);
            nvfp4_gemm_w4a4_prequant(
                d_a_fp4.ptr, d_a_sf.ptr, d_a_gs.ptr, static_input_scale, modes[mi],
                dw.view, reinterpret_cast<__nv_bfloat16*>(d_y.ptr),
                m, d_lt_ws.ptr, d_lt_ws.count, stream);
            CUDA_OK(cudaGetLastError());

            const auto h_y_pre = d_y.download(stream);
            const auto h_a_fp4 = d_a_fp4.download(stream);
            const auto h_a_sf = d_a_sf.download(stream);
            const auto h_a_gs = d_a_gs.download(stream);

            std::vector<float> got_s, ref_s;
            got_s.reserve(static_cast<size_t>(m) * cols.size());
            ref_s.reserve(static_cast<size_t>(m) * cols.size());
            std::vector<float> a_row_deq(static_cast<size_t>(k));

            for (int r = 0; r < m; ++r) {
                const float g2 = (modes[mi] == Nvfp4ActScaleMode::DynamicPerToken)
                                     ? h_a_gs[static_cast<size_t>(r)]
                                     : h_a_gs[0];
                nvfp4_dequant_swizzled_row_cpu(
                    h_a_fp4.data() + static_cast<size_t>(r) * static_cast<size_t>(k / 2),
                    h_a_sf.data(), r, k, g2, a_row_deq.data());
                for (size_t ci = 0; ci < cols.size(); ++ci) {
                    double acc = 0.0;
                    const float* wrow = w_deq[ci].data();
                    for (int j = 0; j < k; ++j) {
                        acc += static_cast<double>(a_row_deq[static_cast<size_t>(j)]) *
                               static_cast<double>(wrow[j]);
                    }
                    ref_s.push_back(static_cast<float>(acc));
                    got_s.push_back(
                        bf16_bits_to_f32(h_y_pre[static_cast<size_t>(r) * static_cast<size_t>(n) +
                                                 static_cast<size_t>(cols[ci])]));
                }
            }

            const ErrStats st = compare_f32_vecs(got_s, ref_s);
            const std::string tag = std::string("w4a4_prequant ") + mode_names[mi] +
                                    " M=" + std::to_string(m);
            expect(st.all_finite, tag + ": non-finite");
            expect(st.cosine > 0.9999, tag + ": cos=" + std::to_string(st.cosine));
            expect(st.max_abs <= 0.03 * std::max(st.ref_amax, 1.0),
                   tag + ": max_abs=" + std::to_string(st.max_abs) +
                       " ref_amax=" + std::to_string(st.ref_amax));

            // 2. End-to-end nvfp4_gemm_w4a4 matches prequant exactly.
            d_y.fill(0xAAu, stream);
            nvfp4_gemm_w4a4(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                            dw.view, reinterpret_cast<__nv_bfloat16*>(d_y.ptr),
                            m, modes[mi], d_ws.ptr, d_ws.count, stream);
            CUDA_OK(cudaGetLastError());
            const auto h_y_e2e = d_y.download(stream);
            const size_t out_elems = static_cast<size_t>(m) * static_cast<size_t>(n);
            bool exact = std::equal(h_y_e2e.begin(),
                                    h_y_e2e.begin() + static_cast<std::ptrdiff_t>(out_elems),
                                    h_y_pre.begin());
            expect(exact, std::string("w4a4 e2e vs prequant mismatch ") + mode_names[mi] +
                              " M=" + std::to_string(m));
        }
    }

    // 3. CUDA Graph capture/replay test (M=64, alternating inputs A/B).
    {
        const int gm = 64;
        const auto hx_a = make_random_bf16(static_cast<size_t>(gm) * k, 6401u, 0.7f);
        const auto hx_b = make_random_bf16(static_cast<size_t>(gm) * k, 6402u, 1.1f);
        DevBuf<uint16_t> d_gx(hx_a.size()), d_gy(static_cast<size_t>(gm) * n);

        auto launch = [&]() {
            nvfp4_gemm_w4a4(reinterpret_cast<const __nv_bfloat16*>(d_gx.ptr),
                            dw.view, reinterpret_cast<__nv_bfloat16*>(d_gy.ptr),
                            gm, Nvfp4ActScaleMode::DynamicPerTensor,
                            d_ws.ptr, d_ws.count, stream);
        };

        d_gx.upload(hx_a, stream);
        launch();
        const auto ref_a = d_gy.download(stream);
        d_gx.upload(hx_b, stream);
        launch();
        const auto ref_b = d_gy.download(stream);
        expect(ref_a != ref_b, "w4a4 graph: A and B outputs must differ");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int bad = 0;
        for (int iter = 0; iter < 10; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_gx.upload(is_a ? hx_a : hx_b, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_gy.download(stream) != (is_a ? ref_a : ref_b)) {
                ++bad;
            }
        }
        expect(bad == 0, "w4a4 CUDA Graph replay mismatches=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }
    std::cout << "[PASS] gpu_nvfp4_gemm_w4a4 (+ prequant + warmup + CUDA Graph)\n";
}

// -----------------------------------------------------------------------------
// e2) nvfp4_mlp_w4a4_fused
//     (StaticPerTensor 2-kernel PDL（核函数提前启动重叠） fused + DynamicPerToken DFlash2 + M=64 fallback + Graph)
// -----------------------------------------------------------------------------
void test_mlp_w4a4_fused_gpu(cudaStream_t stream) {
    const int hidden = 512;
    const int inter = 1024;
    const int max_m = 64;
    const float s_gu = 0.0014f;
    const float s_dn = 0.0018f;

    const auto hw_gu = make_random_nvfp4_weight(inter * 2, hidden, 7101u, true, 0.0031f, s_gu);
    const auto hw_dn = make_random_nvfp4_weight(hidden, inter, 7102u, true, 0.0029f, s_dn);
    DevNvfp4Weight dw_gu(hw_gu, true, stream);
    DevNvfp4Weight dw_dn(hw_dn, true, stream);

    const auto hx = make_random_bf16(static_cast<size_t>(max_m) * hidden, 7103u, 0.8f);
    DevBuf<uint16_t> d_x(hx.size());
    d_x.upload(hx, stream);

    const size_t mlp_ws_bytes =
        nvfp4_mlp_w4a4_workspace_bytes(max_m, hidden, inter, kNvfp4LtDefaultWorkspaceBytes);
    DevBuf<uint8_t> d_ws(mlp_ws_bytes);
    DevBuf<uint8_t> d_ref_ws(nvfp4_w4a4_workspace_bytes(max_m, inter, kNvfp4LtDefaultWorkspaceBytes));
    DevBuf<uint8_t> d_lt_ws(kNvfp4LtDefaultWorkspaceBytes);
    DevBuf<uint16_t> d_gu_ref(static_cast<size_t>(max_m) * inter * 2);
    DevBuf<uint16_t> d_sw_ref(static_cast<size_t>(max_m) * inter);
    DevBuf<uint8_t> d_dn_fp4(static_cast<size_t>(max_m) * (inter / 2));
    DevBuf<uint8_t> d_dn_sf(nvfp4_swizzled_sf_size(max_m, inter));
    DevBuf<float> d_dn_gs(max_m);
    DevBuf<uint16_t> d_y_fused(static_cast<size_t>(max_m) * hidden);
    DevBuf<uint16_t> d_y_ref(static_cast<size_t>(max_m) * hidden);

    for (int m : {1, 4, 8, 16, 32, 64}) {
        warmup_nvfp4_w4a4_lt(m, inter * 2, hidden, kNvfp4LtDefaultWorkspaceBytes, stream);
        warmup_nvfp4_w4a4_lt(m, hidden, inter, kNvfp4LtDefaultWorkspaceBytes, stream);

        for (Nvfp4ActScaleMode mode :
             {Nvfp4ActScaleMode::StaticPerTensor, Nvfp4ActScaleMode::DynamicPerToken}) {
            d_y_fused.fill(0x55u, stream);
            nvfp4_mlp_w4a4_fused(
                reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                dw_gu.view, dw_dn.view,
                reinterpret_cast<__nv_bfloat16*>(d_y_fused.ptr),
                m, mode, mode, d_ws.ptr, d_ws.count, stream, true, false, false);
            CUDA_OK(cudaGetLastError());

            // Exact unfused production reference matching the intermediate quantization precision:
            //   - Static (all M) & DynTok (M>32): GateUp -> fused_swiglu_quantize -> Down
            //   - DynTok (M<=32): GateUp -> fused_swiglu_bf16 -> Down (quantizes BF16 mid)
            nvfp4_gemm_w4a4(
                reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                dw_gu.view, reinterpret_cast<__nv_bfloat16*>(d_gu_ref.ptr),
                m, mode, d_ref_ws.ptr, d_ref_ws.count, stream);
            if (mode == Nvfp4ActScaleMode::DynamicPerToken && m <= 32) {
                fused_swiglu_bf16(
                    reinterpret_cast<const __nv_bfloat16*>(d_gu_ref.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_sw_ref.ptr),
                    m, inter, stream);
                nvfp4_gemm_w4a4(
                    reinterpret_cast<const __nv_bfloat16*>(d_sw_ref.ptr),
                    dw_dn.view, reinterpret_cast<__nv_bfloat16*>(d_y_ref.ptr),
                    m, mode, d_ref_ws.ptr, d_ref_ws.count, stream);
            } else {
                const bool is_static = (mode == Nvfp4ActScaleMode::StaticPerTensor);
                fused_swiglu_quantize_nvfp4_swizzled(
                    reinterpret_cast<const __nv_bfloat16*>(d_gu_ref.ptr),
                    d_dn_fp4.ptr, d_dn_sf.ptr, is_static ? nullptr : d_dn_gs.ptr,
                    m, inter, is_static ? s_dn : 0.0f, mode, stream);
                nvfp4_gemm_w4a4_prequant(
                    d_dn_fp4.ptr, d_dn_sf.ptr, is_static ? nullptr : d_dn_gs.ptr,
                    is_static ? s_dn : 0.0f, mode, dw_dn.view,
                    reinterpret_cast<__nv_bfloat16*>(d_y_ref.ptr),
                    m, d_lt_ws.ptr, d_lt_ws.count, stream);
            }
            CUDA_OK(cudaGetLastError());

            const auto h_got = d_y_fused.download(stream);
            const auto h_ref = d_y_ref.download(stream);
            const size_t cnt = static_cast<size_t>(m) * hidden;
            std::vector<float> vg(cnt), vr(cnt);
            for (size_t i = 0; i < cnt; ++i) {
                vg[i] = bf16_bits_to_f32(h_got[i]);
                vr[i] = bf16_bits_to_f32(h_ref[i]);
            }
            const ErrStats st = compare_f32_vecs(vg, vr);
            const std::string tag =
                std::string("mlp_w4a4_fused ") +
                (mode == Nvfp4ActScaleMode::StaticPerTensor ? "Static" : "DynTok") +
                " M=" + std::to_string(m);
            expect(st.all_finite && st.cosine > 0.99999,
                   tag + ": cos=" + std::to_string(st.cosine) +
                       " max_abs=" + std::to_string(st.max_abs));

            // Also verify nvfp4_mlp_w4a4_fused_prequant (swizzled SF, bit-exact to nvfp4_mlp_w4a4_fused!)
            if (mode == Nvfp4ActScaleMode::StaticPerTensor) {
                DevBuf<uint8_t> d_afp4(static_cast<size_t>(m) * (hidden / 2));
                DevBuf<uint8_t> d_asf(nvfp4_swizzled_sf_size(m, hidden));
                quantize_bf16_to_nvfp4_swizzled(
                    reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                    d_afp4.ptr, d_asf.ptr, nullptr, m, hidden, s_gu, mode, stream);
                DevBuf<uint16_t> d_y_pre(static_cast<size_t>(m) * hidden);
                d_y_pre.fill(0xAAu, stream);
                nvfp4_mlp_w4a4_fused_prequant(
                    d_afp4.ptr, d_asf.ptr, /*a_sf_swizzled=*/true,
                    nullptr, s_gu, mode, mode, dw_gu.view, dw_dn.view,
                    reinterpret_cast<__nv_bfloat16*>(d_y_pre.ptr),
                    m, d_ws.ptr, d_ws.count, stream, true, false, false);
                CUDA_OK(cudaGetLastError());
                const auto h_pre = d_y_pre.download(stream);
                const bool exact_pre = std::equal(
                    h_pre.begin(), h_pre.end(), h_got.begin());
                expect(exact_pre, "mlp_w4a4_fused_prequant vs fused mismatch M=" + std::to_string(m));
            }
        }
    }

    // CUDA Graph capture/replay on M=1 and M=16 StaticPerTensor fused MLP.
    for (int gm : {1, 16}) {
        const auto hx_a = make_random_bf16(static_cast<size_t>(gm) * hidden, 7201u + gm, 0.7f);
        const auto hx_b = make_random_bf16(static_cast<size_t>(gm) * hidden, 7251u + gm, 1.1f);
        DevBuf<uint16_t> d_gx(hx_a.size()), d_gy(static_cast<size_t>(gm) * hidden);
        auto launch = [&]() {
            nvfp4_mlp_w4a4_fused(
                reinterpret_cast<const __nv_bfloat16*>(d_gx.ptr),
                dw_gu.view, dw_dn.view,
                reinterpret_cast<__nv_bfloat16*>(d_gy.ptr),
                gm, Nvfp4ActScaleMode::StaticPerTensor, Nvfp4ActScaleMode::StaticPerTensor,
                d_ws.ptr, d_ws.count, stream, true, false, false);
        };
        d_gx.upload(hx_a, stream);
        launch();
        const auto ref_a = d_gy.download(stream);
        d_gx.upload(hx_b, stream);
        launch();
        const auto ref_b = d_gy.download(stream);
        expect(ref_a != ref_b, "mlp_w4a4_fused graph A/B must differ");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int bad = 0;
        for (int iter = 0; iter < 8; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_gx.upload(is_a ? hx_a : hx_b, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_gy.download(stream) != (is_a ? ref_a : ref_b)) ++bad;
        }
        expect(bad == 0, "mlp_w4a4_fused graph replay mismatches M=" + std::to_string(gm));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }
    std::cout << "[PASS] gpu_nvfp4_mlp_w4a4_fused (Static + DynTok + M=1..64 + CUDA Graph)\n";
}

// Run the single-row path with the actual Muse shape. The reference
// keeps the same 3/6 K partitions and disables the outer PDL（核函数提前启动重叠） link, which
// forces the generic MLP. Check the exact intermediate bytes as well as Y.
void test_muse_single_mlp_gpu(cudaStream_t stream) {
    constexpr int H = 6656, I = 19968;
    constexpr size_t Mid = I/2 + I/16;
    constexpr auto Mode = Nvfp4ActScaleMode::StaticPerTensor;
    const auto gu = make_fast_nvfp4_weight(2*I, H, 7951u, true, 0.0031f, 0.0014f);
    const auto dn = make_fast_nvfp4_weight(H, I, 7952u, true, 0.0029f, 0.0018f);
    DevNvfp4Weight wgu(gu, true, stream), wdn(dn, true, stream);
    DevBuf<uint8_t> x(H/2), xs(H/16), mid(Mid + 32);
    DevBuf<uint16_t> y(H);
    auto run = [&](bool use_pdl) {
        nvfp4_mlp_w4a4_fused_prequant(
            x.ptr, xs.ptr, false, nullptr, gu.input_scale, Mode, Mode,
            wgu.view, wdn.view, reinterpret_cast<__nv_bfloat16*>(y.ptr),
            1, mid.ptr, mid.count, stream, true, use_pdl, use_pdl);
    };
    CUDA_OK(cudaStreamSynchronize(stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    run(true);
    CUDA_OK(cudaStreamEndCapture(stream, &graph));
    CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (unsigned i = 0; i < 8; ++i) {
        auto a = make_random_nvfp4_weight(1, H, 7960u + i, false);
        if (!i) std::fill(a.data.begin(), a.data.end(), 0u);
        x.upload(a.data, stream);
        xs.upload(a.scale, stream);
        mid.fill(0x5a, stream);
        y.fill(0x5a, stream);
        run(false);
        const auto ref_y = y.download(stream);
        const auto ref_mid = mid.download(stream);
        mid.fill(0xa5, stream);
        y.fill(0xa5, stream);
        CUDA_OK(cudaGraphLaunch(exec, stream));
        const auto got_y = y.download(stream);
        const auto got_mid = mid.download(stream);
        expect(std::equal(ref_mid.begin(), ref_mid.begin() + Mid, got_mid.begin()),
               "Muse M=1 SwiGLU packed values/SF mismatch at " + std::to_string(i));
        expect(ref_y == got_y, "Muse M=1 down BF16 mismatch at " + std::to_string(i));
    }
    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));
}

// -----------------------------------------------------------------------------
// f) nvfp4_embed_tokens_gather (bit-exact BF16 + OOB safety)
// -----------------------------------------------------------------------------
void test_embed_tokens_gather_gpu(cudaStream_t stream) {
    const int vocab = 2048;
    const int hidden = 6656;
    const auto hw = make_random_nvfp4_weight(vocab, hidden, 8100u, false, 0.0041f);
    DevNvfp4Weight dw(hw, false, stream);

    const std::vector<int32_t> token_ids = {
        0, 1, 17, 1024, 2047, -1, vocab, vocab + 99,
        std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(),
    };
    const int m = static_cast<int>(token_ids.size());
    DevBuf<int32_t> d_ids(token_ids.size());
    d_ids.upload(token_ids, stream);
    DevBuf<uint16_t> d_out(static_cast<size_t>(m) * static_cast<size_t>(hidden));
    const size_t k_blocks = static_cast<size_t>(hidden / kNvfp4BlockSize);

    for (float scale : {1.0f, 1.41421356f}) {
        d_out.fill(0x55u, stream);
        nvfp4_embed_tokens_gather(d_ids.ptr, dw.view,
                                  reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
                                  m, scale, stream, scale > 1.0f);
        CUDA_OK(cudaGetLastError());
        const auto h_out = d_out.download(stream);
        std::vector<float> ref_row(static_cast<size_t>(hidden));
        int valid_mismatches = 0;
        int oob_nonzero = 0;

        for (int r = 0; r < m; ++r) {
            const int32_t id = token_ids[static_cast<size_t>(r)];
            const size_t base = static_cast<size_t>(r) * static_cast<size_t>(hidden);
            if (id >= 0 && id < vocab) {
                nvfp4_dequant_row_ref_cpu(
                    hw.data.data() + static_cast<size_t>(id) * static_cast<size_t>(hidden / 2),
                    hw.scale.data() + static_cast<size_t>(id) * k_blocks,
                    hw.weight_scale_2 * scale, static_cast<size_t>(hidden), ref_row.data());
                for (int c = 0; c < hidden; ++c) {
                    const uint16_t exp = f32_to_bf16_bits(ref_row[static_cast<size_t>(c)]);
                    if (h_out[base + static_cast<size_t>(c)] != exp) {
                        ++valid_mismatches;
                    }
                }
            } else {
                for (int c = 0; c < hidden; ++c) {
                    if (h_out[base + static_cast<size_t>(c)] != 0u) {
                        ++oob_nonzero;
                    }
                }
            }
        }
        expect(valid_mismatches == 0,
               "embed_tokens_gather scale=" + std::to_string(scale) +
                   " valid_mismatches=" + std::to_string(valid_mismatches));
        expect(oob_nonzero == 0,
               "embed_tokens_gather scale=" + std::to_string(scale) +
                   " oob_nonzero=" + std::to_string(oob_nonzero));
    }
    std::cout << "[PASS] gpu_nvfp4_embed_tokens_gather (bit-exact + OOB safety)\n";
}

// -----------------------------------------------------------------------------
// g) nvfp4_lm_head_logits, greedy_argmax, topk (small + tie-breaking + 202048x6656)
// -----------------------------------------------------------------------------
struct Cand {
    float val;
    int32_t id;
};

std::vector<Cand> cpu_topk_row(const float* logits, int n, int top_k) {
    std::vector<Cand> all(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        all[static_cast<size_t>(i)] = {logits[i], i};
    }
    std::partial_sort(all.begin(), all.begin() + top_k, all.end(),
                      [](const Cand& a, const Cand& b) {
                          if (a.val != b.val) {
                              return a.val > b.val;
                          }
                          return a.id < b.id;
                      });
    all.resize(static_cast<size_t>(top_k));
    return all;
}

void test_lm_head_gpu(cudaStream_t stream) {
    const Nvfp4LmHeadEpilogue ep{.output_multiplier = kMuseOutputMultiplier,
                                 .logit_softcap = kMuseLogitSoftcap};

    // 1. Small shape with exact CPU logits check + deliberate tie-breaking test!
    {
        const int n = 2112; // 2112 % 128 == 64 (mirrors 202048 % 128 == 64)
        const int k = 256;
        HostNvfp4Weight hw = make_random_nvfp4_weight(n, k, 9100u, false, 0.015f);
        const size_t k_blocks = static_cast<size_t>(k / kNvfp4BlockSize);
        // Copy row 500 into rows 100, 900, 2111 to force exact ties across blocks!
        for (int dst : {100, 900, 2111}) {
            std::copy_n(hw.data.data() + static_cast<size_t>(500) * (k / 2), k / 2,
                        hw.data.data() + static_cast<size_t>(dst) * (k / 2));
            std::copy_n(hw.scale.data() + static_cast<size_t>(500) * k_blocks, k_blocks,
                        hw.scale.data() + static_cast<size_t>(dst) * k_blocks);
        }
        DevNvfp4Weight dw(hw, false, stream);

        const int max_m = 64;
        const auto hx = make_random_bf16(static_cast<size_t>(max_m) * k, 9101u, 1.1f);
        DevBuf<uint16_t> dx(hx.size());
        dx.upload(hx, stream);

        const size_t ws_bytes = nvfp4_lm_head_workspace_bytes(max_m, n, kNvfp4LmHeadMaxTopK);
        DevBuf<uint8_t> d_ws(ws_bytes);
        DevBuf<float> d_logits_f32(static_cast<size_t>(max_m) * n);
        DevBuf<uint16_t> d_logits_bf16(static_cast<size_t>(max_m) * n);
        DevBuf<int32_t> d_argmax(max_m);
        DevBuf<float> d_vals(static_cast<size_t>(max_m) * kNvfp4LmHeadMaxTopK);
        DevBuf<int32_t> d_ids(static_cast<size_t>(max_m) * kNvfp4LmHeadMaxTopK);

        // Full logits vs CPU FP32 reference (with softcap & without softcap).
        for (float cap : {kMuseLogitSoftcap, 0.0f}) {
            const Nvfp4LmHeadEpilogue e_test{.output_multiplier = kMuseOutputMultiplier,
                                             .logit_softcap = cap};
            nvfp4_lm_head_logits(reinterpret_cast<const __nv_bfloat16*>(dx.ptr), dw.view,
                                 d_logits_f32.ptr,
                                 reinterpret_cast<__nv_bfloat16*>(d_logits_bf16.ptr),
                                 4, e_test, d_ws.ptr, d_ws.count, stream, false);
            CUDA_OK(cudaGetLastError());
            const auto h_f32 = d_logits_f32.download(stream);
            const auto h_bf16 = d_logits_bf16.download(stream);

            std::vector<float> ref_f32(static_cast<size_t>(4) * n);
            std::vector<float> wrow(static_cast<size_t>(k));
            for (int c = 0; c < n; ++c) {
                nvfp4_dequant_row_ref_cpu(hw.data.data() + static_cast<size_t>(c) * (k / 2),
                                          hw.scale.data() + static_cast<size_t>(c) * k_blocks,
                                          hw.weight_scale_2, static_cast<size_t>(k), wrow.data());
                for (int r = 0; r < 4; ++r) {
                    double acc = 0.0;
                    for (int j = 0; j < k; ++j) {
                        acc += static_cast<double>(
                                   bf16_bits_to_f32(hx[static_cast<size_t>(r) * k + j])) *
                               static_cast<double>(wrow[static_cast<size_t>(j)]);
                    }
                    ref_f32[static_cast<size_t>(r) * n + c] =
                        nvfp4_apply_lm_head_epilogue(static_cast<float>(acc), e_test);
                }
            }
            std::vector<float> got_f32(h_f32.begin(), h_f32.begin() + 4 * n);
            const ErrStats st = compare_f32_vecs(got_f32, ref_f32);
            expect(st.all_finite && st.max_abs < 2e-4,
                   "lm_head_logits small cap=" + std::to_string(cap) +
                       " max_abs=" + std::to_string(st.max_abs));
            // BF16 output matches rounded FP32 output.
            int bf16_bad = 0;
            for (size_t i = 0; i < ref_f32.size(); ++i) {
                if (std::fabs(bf16_bits_to_f32(h_bf16[i]) - got_f32[i]) > 0.2f) {
                    ++bf16_bad;
                }
            }
            expect(bf16_bad == 0, "lm_head_logits bf16 mismatch cnt=" + std::to_string(bf16_bad));
        }

        // Exact lower-ID tie-breaking test: make row 100/500/900/2111 strictly dominant!
        {
            std::vector<uint16_t> h_tie_x(static_cast<size_t>(k));
            std::vector<float> w500(static_cast<size_t>(k));
            nvfp4_dequant_row_ref_cpu(hw.data.data() + static_cast<size_t>(500) * (k / 2),
                                      hw.scale.data() + static_cast<size_t>(500) * k_blocks,
                                      hw.weight_scale_2, static_cast<size_t>(k), w500.data());
            for (int j = 0; j < k; ++j) {
                h_tie_x[static_cast<size_t>(j)] = f32_to_bf16_bits(w500[static_cast<size_t>(j)] * 4.0f);
            }
            DevBuf<uint16_t> d_tx(h_tie_x.size());
            d_tx.upload(h_tie_x, stream);
            nvfp4_lm_head_greedy_argmax(reinterpret_cast<const __nv_bfloat16*>(d_tx.ptr), dw.view,
                                        d_argmax.ptr, 1, ep, d_ws.ptr, d_ws.count, stream, false);
            nvfp4_lm_head_topk(reinterpret_cast<const __nv_bfloat16*>(d_tx.ptr), dw.view,
                               d_vals.ptr, d_ids.ptr, 1, 16, ep, d_ws.ptr, d_ws.count, stream, false);
            CUDA_OK(cudaGetLastError());
            expect(d_argmax.download(stream)[0] == 100,
                   "lm_head greedy tie-break must pick lowest ID 100");
            const auto tid = d_ids.download(stream);
            expect(tid[0] == 100 && tid[1] == 500 && tid[2] == 900 && tid[3] == 2111,
                   "lm_head topk tie-break must emit [100, 500, 900, 2111]");
        }

        // Greedy & Top-K across M={1, 4, 16, 32, 64} vs full logits.
        for (int m : {1, 4, 16, 32, 64}) {
            nvfp4_lm_head_logits(reinterpret_cast<const __nv_bfloat16*>(dx.ptr), dw.view,
                                 d_logits_f32.ptr, nullptr, m, ep, d_ws.ptr, d_ws.count, stream);
            const auto h_logits = d_logits_f32.download(stream);

            nvfp4_lm_head_greedy_argmax(reinterpret_cast<const __nv_bfloat16*>(dx.ptr), dw.view,
                                        d_argmax.ptr, m, ep, d_ws.ptr, d_ws.count, stream);
            const auto h_arg = d_argmax.download(stream);
            for (int r = 0; r < m; ++r) {
                const auto top1 = cpu_topk_row(h_logits.data() + static_cast<size_t>(r) * n, n, 1);
                expect(h_arg[static_cast<size_t>(r)] == top1[0].id,
                       "lm_head small argmax M=" + std::to_string(m) +
                           " r=" + std::to_string(r));
            }
            for (int tk : {1, 16, 64}) {
                nvfp4_lm_head_topk(reinterpret_cast<const __nv_bfloat16*>(dx.ptr), dw.view,
                                   d_vals.ptr, d_ids.ptr, m, tk, ep, d_ws.ptr, d_ws.count, stream);
                const auto hv = d_vals.download(stream);
                const auto hi = d_ids.download(stream);
                for (int r = 0; r < m; ++r) {
                    const auto ref = cpu_topk_row(h_logits.data() + static_cast<size_t>(r) * n, n, tk);
                    for (int t = 0; t < tk; ++t) {
                        const size_t idx = static_cast<size_t>(r) * tk + t;
                        expect(hi[idx] == ref[static_cast<size_t>(t)].id &&
                                   std::fabs(hv[idx] - ref[static_cast<size_t>(t)].val) < 1e-4f,
                               "lm_head small topk=" + std::to_string(tk) +
                                   " M=" + std::to_string(m) + " r=" + std::to_string(r) +
                                   " t=" + std::to_string(t));
                    }
                }
            }
        }
    }

    // 2. Full Muse Glimmer shape: N=202048, K=6656 (note 202048 % 128 == 64).
    {
        constexpr int kVocab = 202048;
        constexpr int kK = 6656;
        constexpr int kMaxM = 64;
        const auto hw = make_fast_nvfp4_weight(kVocab, kK, 9500u, false, 0.0021f);
        DevNvfp4Weight dw(hw, false, stream);

        const auto hx = make_random_bf16(static_cast<size_t>(kMaxM) * kK, 9501u, 0.9f);
        DevBuf<uint16_t> dx(hx.size());
        dx.upload(hx, stream);

        const size_t ws_bytes = nvfp4_lm_head_workspace_bytes(kMaxM, kVocab, kNvfp4LmHeadMaxTopK);
        DevBuf<uint8_t> d_ws(ws_bytes);
        DevBuf<float> d_logits(static_cast<size_t>(kMaxM) * kVocab);
        DevBuf<int32_t> d_argmax(kMaxM);
        DevBuf<float> d_vals(static_cast<size_t>(kMaxM) * kNvfp4LmHeadMaxTopK);
        DevBuf<int32_t> d_ids(static_cast<size_t>(kMaxM) * kNvfp4LmHeadMaxTopK);

        // Compute full FP32 logits once for M=64 and spot-check against CPU FP32 reference.
        nvfp4_lm_head_logits(reinterpret_cast<const __nv_bfloat16*>(dx.ptr), dw.view,
                             d_logits.ptr, nullptr, kMaxM, ep, d_ws.ptr, d_ws.count, stream);
        CUDA_OK(cudaGetLastError());
        const auto h_logits = d_logits.download(stream);

        const size_t k_blocks = static_cast<size_t>(kK / kNvfp4BlockSize);
        std::vector<float> wrow(static_cast<size_t>(kK));
        for (int c : {0, 1, 127, 128, 65536, 202047}) {
            nvfp4_dequant_row_ref_cpu(hw.data.data() + static_cast<size_t>(c) * (kK / 2),
                                      hw.scale.data() + static_cast<size_t>(c) * k_blocks,
                                      hw.weight_scale_2, static_cast<size_t>(kK), wrow.data());
            for (int r : {0, 3, 15, 63}) {
                double acc = 0.0;
                for (int j = 0; j < kK; ++j) {
                    acc += static_cast<double>(
                               bf16_bits_to_f32(hx[static_cast<size_t>(r) * kK + j])) *
                           static_cast<double>(wrow[static_cast<size_t>(j)]);
                }
                const float ref_v = nvfp4_apply_lm_head_epilogue(static_cast<float>(acc), ep);
                const float got_v = h_logits[static_cast<size_t>(r) * kVocab + c];
                expect(std::fabs(got_v - ref_v) < 5e-4f,
                       "lm_head_full logit spotcheck r=" + std::to_string(r) +
                           " c=" + std::to_string(c) + " got=" + std::to_string(got_v) +
                           " ref=" + std::to_string(ref_v));
            }
        }

        // Greedy argmax exact match for M = {1, 4, 16, 32, 64}.
        for (int m : {1, 4, 16, 32, 64}) {
            nvfp4_lm_head_greedy_argmax(reinterpret_cast<const __nv_bfloat16*>(dx.ptr), dw.view,
                                        d_argmax.ptr, m, ep, d_ws.ptr, d_ws.count, stream,
                                        m == 1);
            CUDA_OK(cudaGetLastError());
            const auto h_arg = d_argmax.download(stream);
            for (int r = 0; r < m; ++r) {
                const auto top1 = cpu_topk_row(h_logits.data() + static_cast<size_t>(r) * kVocab,
                                               kVocab, 1);
                expect(h_arg[static_cast<size_t>(r)] == top1[0].id,
                       "lm_head_full argmax M=" + std::to_string(m) + " r=" + std::to_string(r));
            }
        }

        // Exact Top-K match for M = {1, 4, 16, 64}, top_k = {1, 16, 64}.
        for (int m : {1, 4, 16, 64}) {
            for (int tk : {1, 16, 64}) {
                nvfp4_lm_head_topk(reinterpret_cast<const __nv_bfloat16*>(dx.ptr), dw.view,
                                   d_vals.ptr, d_ids.ptr, m, tk, ep, d_ws.ptr, d_ws.count, stream,
                                   (m == 1 && tk == 16));
                CUDA_OK(cudaGetLastError());
                const auto hv = d_vals.download(stream);
                const auto hi = d_ids.download(stream);
                for (int r = 0; r < m; ++r) {
                    const auto ref = cpu_topk_row(h_logits.data() + static_cast<size_t>(r) * kVocab,
                                                  kVocab, tk);
                    for (int t = 0; t < tk; ++t) {
                        const size_t idx = static_cast<size_t>(r) * tk + t;
                        expect(hi[idx] == ref[static_cast<size_t>(t)].id &&
                                   std::fabs(hv[idx] - ref[static_cast<size_t>(t)].val) < 1e-4f,
                               "lm_head_full topk=" + std::to_string(tk) +
                                   " M=" + std::to_string(m) + " r=" + std::to_string(r) +
                                   " t=" + std::to_string(t));
                    }
                }
            }
        }
    }
    std::cout << "[PASS] gpu_nvfp4_lm_head (logits, greedy_argmax, topk + ties + 202048x6656)\n";
}

// -----------------------------------------------------------------------------
// SM120 Cold-L2 Bandwidth/Latency Microbenchmark Suite
// -----------------------------------------------------------------------------
template <typename Fn>
float bench_cold_l2_us(L2Flusher& flusher, cudaStream_t stream, Fn&& fn,
                       int warmup = 5, int iters = 30) {
    for (int i = 0; i < warmup; ++i) {
        flusher.flush(stream);
        fn();
    }
    CUDA_OK(cudaStreamSynchronize(stream));

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CUDA_OK(cudaEventCreate(&ev_start));
    CUDA_OK(cudaEventCreate(&ev_stop));

    std::vector<float> samples_ms(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        flusher.flush(stream);
        CUDA_OK(cudaEventRecord(ev_start, stream));
        fn();
        CUDA_OK(cudaEventRecord(ev_stop, stream));
        CUDA_OK(cudaEventSynchronize(ev_stop));
        CUDA_OK(cudaEventElapsedTime(&samples_ms[static_cast<size_t>(i)], ev_start, ev_stop));
    }
    CUDA_OK(cudaEventDestroy(ev_start));
    CUDA_OK(cudaEventDestroy(ev_stop));

    std::sort(samples_ms.begin(), samples_ms.end());
    return samples_ms[static_cast<size_t>(iters / 2)] * 1000.0f; // median us
}

void print_bench_row(const char* label, int m, int n, int k, float us, double bytes) {
    const double gbps = (bytes / (static_cast<double>(us) * 1e-6)) / 1e9;
    const double pct = (gbps / kSm120BwRoofGBps) * 100.0;
    const double tflops = (2.0 * static_cast<double>(m) * n * k / (static_cast<double>(us) * 1e-6)) / 1e12;
    std::printf("%-26s M=%-4d | %8.2f us | %8.1f GB/s (%5.1f%%) | %7.2f TFLOPS\n",
                label, m, us, gbps, pct, tflops);
}

void run_microbench(cudaStream_t stream) {
    L2Flusher flusher(size_t{256} << 20);
    std::printf("\n=== SM120 NVFP4 Cold-L2 Roofline Microbenchmark (Roof = %.0f GB/s) ===\n",
                kSm120BwRoofGBps);

    // 1. W4A16 GEMV/GEMM (M = 1, 2, 4, 8, 16, 32)
    struct BenchShape {
        const char* name;
        int n;
        int k;
    };
    const BenchShape w4a16_shapes[] = {
        {"W4A16 QKV+Gate", 8704, 6656},
        {"W4A16 O-proj",   6656, 4096},
        {"W4A16 GateUp",   39936, 6656},
        {"W4A16 Down",     6656, 19968},
        {"W4A16 DF2 fc",   6656, 33280},
        {"W4A16 DF2 QKV",  6144, 6656},
    };
    DevBuf<uint8_t> d_ws(size_t{64} << 20);
    std::printf("\n--- W4A16 GEMV/GEMM ---\n");
    for (const auto& s : w4a16_shapes) {
        const auto hw = make_fast_nvfp4_weight(s.n, s.k, 12345u, false, 0.0022f);
        DevNvfp4Weight dw(hw, false, stream);
        const bool bench_prefill = (s.k <= 6656 && s.n <= 8704);
        const int max_m = bench_prefill ? 2048 : 64;
        DevBuf<uint16_t> d_x(static_cast<size_t>(max_m) * s.k);
        DevBuf<uint16_t> d_y(static_cast<size_t>(max_m) * s.n);
        d_x.fill(0x3Cu, stream);
        const std::vector<int> ms = bench_prefill
            ? std::vector<int>{1, 2, 4, 8, 16, 32, 64, 512, 2048}
            : std::vector<int>{1, 2, 4, 8, 16, 32, 64};
        for (int m : ms) {
            const float us = bench_cold_l2_us(flusher, stream, [&]() {
                nvfp4_gemm_w4a16(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                 dw.view, reinterpret_cast<__nv_bfloat16*>(d_y.ptr),
                                 m, d_ws.ptr, d_ws.count, stream, false, false);
            });
            const double bytes =
                static_cast<double>(s.n) * (s.k / 2.0 + s.k / 16.0) +
                static_cast<double>(m) * (s.k + s.n) * 2.0;
            print_bench_row(s.name, m, s.n, s.k, us, bytes);
        }
    }

    // 2. W4A4 TC GEMM (M = 1, 4, 8, 16, 32, 64, 128, 512, 2048, 4096)
    std::printf("\n--- W4A4 Tensor Core GEMM (StaticPerTensor, SM120a mxf4nvf4 M<=32 + Lt M>32) ---\n");
    const int w4a4_ms[] = {1, 4, 8, 16, 32, 64, 128, 512, 2048, 4096};
    const int w4a4_max_m = 4096;
    DevBuf<uint8_t> d_lt_ws(kNvfp4LtDefaultWorkspaceBytes);

    // GateUp [39936, 6656] prequant TC only + Down [6656, 19968] + Fused MLP e2e
    const auto hw_gu = make_fast_nvfp4_weight(39936, 6656, 22345u, true, 0.0022f, 0.001f);
    DevNvfp4Weight dw_gu(hw_gu, true, stream);
    {
        constexpr int n = 39936, k = 6656;
        DevBuf<uint8_t> d_afp4(static_cast<size_t>(w4a4_max_m) * (k / 2));
        DevBuf<uint8_t> d_asf(nvfp4_swizzled_sf_size(w4a4_max_m, k));
        DevBuf<float> d_ags(1);
        DevBuf<uint16_t> d_y(static_cast<size_t>(w4a4_max_m) * n);
        d_afp4.fill(0x22u, stream);
        d_asf.fill(0x38u, stream);
        d_ags.upload({0.001f}, stream);

        for (int m : w4a4_ms) {
            warmup_nvfp4_w4a4_lt(m, n, k, kNvfp4LtDefaultWorkspaceBytes, stream);
            const float us = bench_cold_l2_us(flusher, stream, [&]() {
                nvfp4_gemm_w4a4_prequant(
                    d_afp4.ptr, d_asf.ptr, d_ags.ptr, 0.001f, Nvfp4ActScaleMode::StaticPerTensor,
                    dw_gu.view, reinterpret_cast<__nv_bfloat16*>(d_y.ptr),
                    m, d_lt_ws.ptr, d_lt_ws.count, stream);
            }, 5, 25);
            const double bytes =
                static_cast<double>(n) * (k / 2.0) +
                static_cast<double>(nvfp4_swizzled_sf_size(n, k)) +
                static_cast<double>(m) * (k / 2.0) +
                static_cast<double>(nvfp4_swizzled_sf_size(static_cast<size_t>(m), k)) +
                static_cast<double>(m) * n * 2.0;
            print_bench_row("W4A4 GateUp (prequant)", m, n, k, us, bytes);
        }
    }

    // Down [6656, 19968] prequant TC only + end-to-end with fused_swiglu_quantize_nvfp4_swizzled
    // + Full Fused MLP (nvfp4_mlp_w4a4_fused, M=1..128)
    {
        constexpr int n = 6656, k = 19968;
        const auto hw = make_fast_nvfp4_weight(n, k, 22346u, true, 0.0022f, 0.001f);
        DevNvfp4Weight dw(hw, true, stream);
        DevBuf<uint16_t> d_gu(static_cast<size_t>(w4a4_max_m) * (k * 2));
        DevBuf<uint8_t> d_afp4(static_cast<size_t>(w4a4_max_m) * (k / 2));
        DevBuf<uint8_t> d_asf(nvfp4_swizzled_sf_size(w4a4_max_m, k));
        DevBuf<float> d_ags(1);
        DevBuf<uint16_t> d_y(static_cast<size_t>(w4a4_max_m) * n);
        d_gu.fill(0x3Cu, stream);
        d_afp4.fill(0x22u, stream);
        d_asf.fill(0x38u, stream);
        d_ags.upload({0.001f}, stream);

        for (int m : w4a4_ms) {
            warmup_nvfp4_w4a4_lt(m, n, k, kNvfp4LtDefaultWorkspaceBytes, stream);
            const float us_pre = bench_cold_l2_us(flusher, stream, [&]() {
                nvfp4_gemm_w4a4_prequant(
                    d_afp4.ptr, d_asf.ptr, d_ags.ptr, 0.001f, Nvfp4ActScaleMode::StaticPerTensor,
                    dw.view, reinterpret_cast<__nv_bfloat16*>(d_y.ptr),
                    m, d_lt_ws.ptr, d_lt_ws.count, stream);
            }, 5, 25);
            const double bytes_pre =
                static_cast<double>(n) * (k / 2.0) +
                static_cast<double>(nvfp4_swizzled_sf_size(n, k)) +
                static_cast<double>(m) * (k / 2.0) +
                static_cast<double>(nvfp4_swizzled_sf_size(static_cast<size_t>(m), k)) +
                static_cast<double>(m) * n * 2.0;
            print_bench_row("W4A4 Down (prequant)", m, n, k, us_pre, bytes_pre);

            const float us_e2e = bench_cold_l2_us(flusher, stream, [&]() {
                fused_swiglu_quantize_nvfp4_swizzled(
                    reinterpret_cast<const __nv_bfloat16*>(d_gu.ptr),
                    d_afp4.ptr, d_asf.ptr, d_ags.ptr,
                    m, k, 0.001f, Nvfp4ActScaleMode::StaticPerTensor, stream);
                nvfp4_gemm_w4a4_prequant(
                    d_afp4.ptr, d_asf.ptr, d_ags.ptr, 0.001f, Nvfp4ActScaleMode::StaticPerTensor,
                    dw.view, reinterpret_cast<__nv_bfloat16*>(d_y.ptr),
                    m, d_lt_ws.ptr, d_lt_ws.count, stream);
            }, 5, 25);
            const double bytes_e2e =
                static_cast<double>(n) * (k / 2.0) +
                static_cast<double>(nvfp4_swizzled_sf_size(n, k)) +
                static_cast<double>(m) * (k * 2.0) * 2.0 +
                static_cast<double>(m) * n * 2.0;
            print_bench_row("W4A4 SwiGLU+Down (e2e)", m, n, k, us_e2e, bytes_e2e);
        }

        // Full Fused MLP (GateUp + SwiGLU + Down e2e) via nvfp4_mlp_w4a4_fused
        std::printf("\n--- W4A4 Full Fused MLP (nvfp4_mlp_w4a4_fused, H=6656, I=19968) ---\n");
        DevBuf<uint16_t> d_mx(static_cast<size_t>(128) * 6656);
        d_mx.fill(0x3Cu, stream);
        for (int m : {1, 4, 8, 16, 32, 64, 128}) {
            const float us_mlp = bench_cold_l2_us(flusher, stream, [&]() {
                nvfp4_mlp_w4a4_fused(
                    reinterpret_cast<const __nv_bfloat16*>(d_mx.ptr),
                    dw_gu.view, dw.view, reinterpret_cast<__nv_bfloat16*>(d_y.ptr),
                    m, Nvfp4ActScaleMode::StaticPerTensor, Nvfp4ActScaleMode::StaticPerTensor,
                    d_ws.ptr, d_ws.count, stream, true, false, false);
            }, 5, 25);
            const double bytes_mlp =
                (39936.0 * 6656.0 + 6656.0 * 19968.0) * (0.5 + 1.0 / 16.0) +
                static_cast<double>(m) * 6656.0 * 4.0;
            print_bench_row("W4A4 Fused MLP (e2e)", m, 39936 + 6656, 6656, us_mlp, bytes_mlp);
        }
    }

    // 3. Fused lm_head greedy argmax & top-16/64 (N=202048, K=6656, M=1,4,8,16,32,60,64,120,128)
    std::printf("\n--- Fused NVFP4 LM Head (N=202048, K=6656) ---\n");
    {
        constexpr int n = 202048, k = 6656, max_m = 128;
        const auto hw = make_fast_nvfp4_weight(n, k, 32345u, false, 0.0021f);
        DevNvfp4Weight dw(hw, false, stream);
        const Nvfp4LmHeadEpilogue ep{.output_multiplier = kMuseOutputMultiplier,
                                     .logit_softcap = kMuseLogitSoftcap};
        DevBuf<uint16_t> d_x(static_cast<size_t>(max_m) * k);
        d_x.fill(0x3Cu, stream);
        DevBuf<uint8_t> d_lws(nvfp4_lm_head_workspace_bytes(max_m, n, 64));
        DevBuf<int32_t> d_arg(max_m);
        DevBuf<float> d_vals(static_cast<size_t>(max_m) * 64);
        DevBuf<int32_t> d_ids(static_cast<size_t>(max_m) * 64);

        for (int m : {1, 4, 8, 16, 32, 60, 64, 120, 128}) {
            const double bytes =
                static_cast<double>(n) * (k / 2.0 + k / 16.0) +
                static_cast<double>(m) * k * 2.0;
            const float us_arg = bench_cold_l2_us(flusher, stream, [&]() {
                nvfp4_lm_head_greedy_argmax(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                            dw.view, d_arg.ptr, m, ep, d_lws.ptr, d_lws.count,
                                            stream);
            }, 4, 20);
            print_bench_row("LMHead greedy argmax", m, n, k, us_arg, bytes + m * 4.0);

            const float us_tk = bench_cold_l2_us(flusher, stream, [&]() {
                nvfp4_lm_head_topk(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                   dw.view, d_vals.ptr, d_ids.ptr, m, 16, ep,
                                   d_lws.ptr, d_lws.count, stream);
            }, 4, 20);
            print_bench_row("LMHead top-16", m, n, k, us_tk, bytes + m * 16.0 * 8.0);

            if (m >= 60) {
                const float us_tk64 = bench_cold_l2_us(flusher, stream, [&]() {
                    nvfp4_lm_head_topk(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                       dw.view, d_vals.ptr, d_ids.ptr, m, 64, ep,
                                       d_lws.ptr, d_lws.count, stream);
                }, 4, 20);
                print_bench_row("LMHead top-64", m, n, k, us_tk64, bytes + m * 64.0 * 8.0);
            }
        }
    }
    std::printf("===================================================================\n");
}

} // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--bench") {
            run_bench = true;
        } else if (arg == "--bench-only") {
            run_bench = true;
            bench_only = true;
        }
    }

    int dev_count = 0;
    const cudaError_t probe = cudaGetDeviceCount(&dev_count);
    if (probe == cudaErrorNoDevice || (probe == cudaSuccess && dev_count == 0)) {
        std::cout << "[SKIP] engine_nvfp4_gpu_test: no CUDA device available\n";
        return 77;
    }
    CUDA_OK(probe);

    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    if (!bench_only) {
        test_swizzle_gpu(stream);
        test_w4a16_gpu(stream);
        test_quantize_bf16_gpu(stream);
        test_fused_swiglu_gpu(stream);
        test_w4a4_gpu(stream);
        test_mlp_w4a4_fused_gpu(stream);
        test_muse_single_mlp_gpu(stream);
        test_embed_tokens_gather_gpu(stream);
        test_lm_head_gpu(stream);
    }
    if (run_bench) {
        run_microbench(stream);
    }

    CUDA_OK(cudaStreamDestroy(stream));
    if (g_failures > 0) {
        std::cerr << "engine_nvfp4_gpu_test FAILED with " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "ALL engine_nvfp4_gpu_test checks PASSED\n";
    return 0;
}
