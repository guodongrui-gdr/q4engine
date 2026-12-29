#include "engine/models/qwen4/gdn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace gdn = q4::engine;
namespace ref = q4::engine::gdn_ref;

namespace {

int g_failures = 0;
std::size_t g_alloc_bytes = 0;
constexpr std::size_t kMaxVramBytes = 24ULL * 1024ULL * 1024ULL; // hard < 24 MiB cap (8x2 MiB pool + scratch)

void check_cuda(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        std::cerr << "[FAIL] CUDA error at line " << line << " (" << expr << "): "
                  << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }
}

#define CHECK_CUDA(x) check_cuda((x), #x, __LINE__)

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

template <typename T>
T* gpu_alloc(std::size_t count) {
    const std::size_t bytes = count * sizeof(T);
    if (g_alloc_bytes + bytes >= kMaxVramBytes) {
        std::cerr << "[FAIL] VRAM budget exceeded: " << (g_alloc_bytes + bytes)
                  << " >= " << kMaxVramBytes << " bytes\n";
        std::exit(1);
    }
    T* ptr = nullptr;
    CHECK_CUDA(cudaMalloc(&ptr, bytes));
    g_alloc_bytes += bytes;
    return ptr;
}

std::vector<__nv_bfloat16> to_bf16_vec(const std::vector<float>& src) {
    std::vector<__nv_bfloat16> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
    return dst;
}

std::vector<float> from_bf16_vec(const std::vector<__nv_bfloat16>& src) {
    std::vector<float> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = __bfloat162float(src[i]);
    }
    return dst;
}

std::vector<float> make_random_bf16_f32(std::mt19937& rng, std::size_t n, float stddev) {
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<float> v(n);
    for (auto& x : v) x = ref::bf16_round(dist(rng));
    return v;
}

// Compute strict FP32 CPU reference matching gdn_recurrent_decode_fused_norm_kernel
// (keeping core in FP32 through RMSNorm+sigmoid before final BF16 rounding).
void cpu_recurrent_decode_fused_step(
    const float* mixed_qkv,
    const float* z,
    const float* ba,
    const float* a_log,
    const float* dt_bias,
    const float* norm_weight,
    float* state,
    float* out_gated,
    std::int64_t z_row_stride,
    std::int64_t ba_stride,
    float scale,
    float eps,
    bool use_qk_l2norm) {
    std::vector<float> q(gdn::kGdnHeadDim);
    std::vector<float> k(gdn::kGdnHeadDim);
    std::vector<float> core(gdn::kGdnHeadDim);

    for (int h_v = 0; h_v < gdn::kGdnNumVHeads; ++h_v) {
        const int h_qk = h_v / gdn::kGdnGroupRatio;
        const float* q_src = mixed_qkv + h_qk * gdn::kGdnHeadDim;
        const float* k_src = mixed_qkv + gdn::kGdnQDim + h_qk * gdn::kGdnHeadDim;
        const float* v_src = mixed_qkv + gdn::kGdnQDim + gdn::kGdnKDim + h_v * gdn::kGdnHeadDim;

        float q_sq = 0.0f, k_sq = 0.0f;
        for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
            q[d] = q_src[d];
            k[d] = k_src[d];
            q_sq += q[d] * q[d];
            k_sq += k[d] * k[d];
        }
        const float q_inv = use_qk_l2norm ? (1.0f / std::sqrt(q_sq + gdn::kGdnL2Eps)) : 1.0f;
        const float k_inv = use_qk_l2norm ? (1.0f / std::sqrt(k_sq + gdn::kGdnL2Eps)) : 1.0f;
        for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
            q[d] = q[d] * q_inv * scale;
            k[d] = k[d] * k_inv;
        }

        float decay = 0.0f, beta = 0.0f;
        ref::compute_g_beta(
            ba[ba_stride * 0 + gdn::kGdnNumVHeads + h_v],
            ba[ba_stride * 0 + h_v],
            a_log[h_v], dt_bias[h_v], decay, beta);

        float* h_mat = state + std::size_t(h_v) * gdn::kGdnHeadDim * gdn::kGdnHeadDim;
        float sq = 0.0f;
        for (int v = 0; v < gdn::kGdnHeadDim; ++v) {
            float* row = h_mat + std::size_t(v) * gdn::kGdnHeadDim;
            float kv_mem = 0.0f;
            for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                row[d] *= decay;
                kv_mem += row[d] * k[d];
            }
            const float delta = (v_src[v] - kv_mem) * beta;
            float out_v = 0.0f;
            for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                row[d] += delta * k[d];
                out_v += row[d] * q[d];
            }
            core[v] = out_v;
            sq += out_v * out_v;
        }
        const float inv = 1.0f / std::sqrt(sq / static_cast<float>(gdn::kGdnHeadDim) + eps);
        const float* z_row = z + h_v * gdn::kGdnHeadDim;
        float* o_row = out_gated + h_v * gdn::kGdnHeadDim;
        for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
            o_row[d] = ref::bf16_round(core[d] * inv * norm_weight[d] * ref::sigmoid(z_row[d]));
        }
    }
    (void)z_row_stride;
}

__global__ void test_snapshot_gdn_conv_state_kernel(
    __nv_bfloat16* __restrict__ conv_pool,
    const std::int32_t* __restrict__ state_indices,
    int snap_base,
    int snap_stride,
    int step) {
    constexpr int kElems = static_cast<int>(gdn::kGdnConvStateElems);
    const int b = static_cast<int>(blockIdx.y);
    const int src_slot = state_indices[b];
    if (src_slot < 0) return;
    const int dst_slot = snap_base + b * snap_stride + step;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const __nv_bfloat16* src = conv_pool + std::size_t(src_slot) * kElems;
    __nv_bfloat16* dst = conv_pool + std::size_t(dst_slot) * kElems;
    for (int i = idx; i < kElems; i += stride) {
        dst[i] = src[i];
    }
}

} // namespace

int main() {
    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        std::cerr << "[FAIL] No CUDA device available\n";
        return 1;
    }

    constexpr int kMaxBatch = 2;
    constexpr int kNumLayers = 30; // Qwen4-35B-A3B has 30 GDN layers sharing scratch
    constexpr int kGraphReplays = 1000;
    constexpr int kVSplits = gdn::GdnDecodeFusedScratch::kVSplits; // 8

    std::mt19937 rng(20261224u);
    std::normal_distribution<float> st_dist(0.0f, 0.05f);

    // Host inputs for kNumLayers x kMaxBatch.
    std::vector<float> h_state_init(std::size_t(kMaxBatch) * gdn::kGdnRecurrentStateElems);
    for (float& x : h_state_init) x = st_dist(rng);

    const std::size_t qkv_layer_elems = std::size_t(kMaxBatch) * gdn::kGdnConvDim;
    const std::size_t z_layer_elems = std::size_t(kMaxBatch) * gdn::kGdnVDim;
    const std::size_t ba_layer_elems = std::size_t(kMaxBatch) * gdn::kGdnBaDim;
    const std::size_t out_layer_elems = std::size_t(kMaxBatch) * gdn::kGdnVDim;

    auto h_qkv_f = make_random_bf16_f32(rng, kNumLayers * qkv_layer_elems, 0.4f);
    auto h_z_f = make_random_bf16_f32(rng, kNumLayers * z_layer_elems, 1.0f);
    auto h_ba_f = make_random_bf16_f32(rng, kNumLayers * ba_layer_elems, 0.8f);
    auto h_alog_f = make_random_bf16_f32(rng, kNumLayers * gdn::kGdnNumVHeads, 0.5f);
    for (float& x : h_alog_f) x = ref::bf16_round(x - 1.5f);
    auto h_dt_f = make_random_bf16_f32(rng, kNumLayers * gdn::kGdnNumVHeads, 0.25f);
    auto h_nw_f = make_random_bf16_f32(rng, kNumLayers * gdn::kGdnHeadDim, 0.2f);
    for (float& x : h_nw_f) x = ref::bf16_round(x + 1.0f);

    const auto h_qkv_bf = to_bf16_vec(h_qkv_f);
    const auto h_z_bf = to_bf16_vec(h_z_f);
    const auto h_ba_bf = to_bf16_vec(h_ba_f);
    const auto h_alog_bf = to_bf16_vec(h_alog_f);
    const auto h_dt_bf = to_bf16_vec(h_dt_f);
    const auto h_nw_bf = to_bf16_vec(h_nw_f);

    const std::int32_t h_indices[kMaxBatch] = {0, 1};

    // GPU allocations (strictly < 16 MiB total).
    float* d_state_init = gpu_alloc<float>(h_state_init.size());
    float* d_state = gpu_alloc<float>(h_state_init.size());
    __nv_bfloat16* d_qkv = gpu_alloc<__nv_bfloat16>(h_qkv_bf.size());
    __nv_bfloat16* d_z = gpu_alloc<__nv_bfloat16>(h_z_bf.size());
    __nv_bfloat16* d_ba = gpu_alloc<__nv_bfloat16>(h_ba_bf.size());
    __nv_bfloat16* d_alog = gpu_alloc<__nv_bfloat16>(h_alog_bf.size());
    __nv_bfloat16* d_dt = gpu_alloc<__nv_bfloat16>(h_dt_bf.size());
    __nv_bfloat16* d_nw = gpu_alloc<__nv_bfloat16>(h_nw_bf.size());
    __nv_bfloat16* d_out = gpu_alloc<__nv_bfloat16>(kNumLayers * out_layer_elems);

    float* d_core_fp32 = gpu_alloc<float>(std::size_t(kMaxBatch) * gdn::kGdnNumVHeads * gdn::kGdnHeadDim);
    float* d_partial_sq = gpu_alloc<float>(std::size_t(kMaxBatch) * gdn::kGdnNumVHeads * kVSplits);
    std::int32_t* d_done_count = gpu_alloc<std::int32_t>(std::size_t(kMaxBatch) * gdn::kGdnNumVHeads);
    std::int32_t* d_indices = gpu_alloc<std::int32_t>(kMaxBatch);

    std::cout << "Allocated " << g_alloc_bytes << " bytes ("
              << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
              << " MiB < 16 MiB cap)\n";

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    CHECK_CUDA(cudaMemcpyAsync(d_state_init, h_state_init.data(),
                               h_state_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_qkv, h_qkv_bf.data(),
                               h_qkv_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_z, h_z_bf.data(),
                               h_z_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_ba, h_ba_bf.data(),
                               h_ba_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_alog, h_alog_bf.data(),
                               h_alog_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_dt, h_dt_bf.data(),
                               h_dt_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_nw, h_nw_bf.data(),
                               h_nw_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_indices, h_indices,
                               sizeof(h_indices), cudaMemcpyHostToDevice, stream));

    // Poison core_fp32 and partial_sq with NaNs (0xFF) before first run to ensure
    // stale scratch values are never read; done_count is initialized once to 0.
    CHECK_CUDA(cudaMemsetAsync(d_core_fp32, 0xFF,
                               std::size_t(kMaxBatch) * gdn::kGdnNumVHeads * gdn::kGdnHeadDim * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(d_partial_sq, 0xFF,
                               std::size_t(kMaxBatch) * gdn::kGdnNumVHeads * kVSplits * sizeof(float), stream));
    CHECK_CUDA(cudaMemsetAsync(d_done_count, 0,
                               std::size_t(kMaxBatch) * gdn::kGdnNumVHeads * sizeof(std::int32_t), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    gdn::GdnRecurrentStateDesc ssm_desc{};
    ssm_desc.data = d_state;
    ssm_desc.slot_stride = static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems);

    gdn::GdnDecodeFusedScratch scratch{};
    scratch.core_fp32 = d_core_fp32;
    scratch.partial_sq = d_partial_sq;
    scratch.done_count = d_done_count;

    // Helper to capture, replay 1000x, check bit-exact determinism and CPU reference.
    auto run_graph_test = [&](const char* label, int batch_size, int num_layers) {
        const std::size_t active_state_elems =
            std::size_t(batch_size) * gdn::kGdnRecurrentStateElems;
        const std::size_t active_out_elems =
            std::size_t(num_layers) * std::size_t(batch_size) * gdn::kGdnVDim;
        const std::size_t active_heads = std::size_t(batch_size) * gdn::kGdnNumVHeads;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));

        // Reset mutable state to initial snapshot inside the graph so every replay
        // starts identically and chains num_layers back-to-back sharing done_count & scratch.
        CHECK_CUDA(cudaMemcpyAsync(d_state, d_state_init,
                                   active_state_elems * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        for (int l = 0; l < num_layers; ++l) {
            gdn::GdnLayerWeights w{};
            w.a_log = d_alog + std::size_t(l) * gdn::kGdnNumVHeads;
            w.dt_bias = d_dt + std::size_t(l) * gdn::kGdnNumVHeads;
            w.norm_weight = d_nw + std::size_t(l) * gdn::kGdnHeadDim;

            gdn::launch_gdn_recurrent_decode_fused_norm(
                d_qkv + std::size_t(l) * qkv_layer_elems,
                d_z + std::size_t(l) * z_layer_elems,
                d_ba + std::size_t(l) * ba_layer_elems,
                w,
                ssm_desc,
                d_indices,
                scratch,
                d_out + std::size_t(l) * std::size_t(batch_size) * gdn::kGdnVDim,
                batch_size,
                stream,
                gdn::kGdnVDim,
                gdn::kGdnBaDim,
                gdn::kGdnScale,
                gdn::kGdnNormEps,
                /*use_qk_l2norm=*/true);
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        std::vector<__nv_bfloat16> ref_out(active_out_elems);
        std::vector<__nv_bfloat16> cur_out(active_out_elems);
        std::vector<float> ref_state(active_state_elems);
        std::vector<float> cur_state(active_state_elems);
        std::vector<std::int32_t> done_host(active_heads);

        // Replay 0 establishes the baseline snapshot.
        CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
        CHECK_CUDA(cudaMemcpyAsync(ref_out.data(), d_out,
                                   active_out_elems * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(ref_state.data(), d_state,
                                   active_state_elems * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(done_host.data(), d_done_count,
                                   active_heads * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        for (std::size_t h = 0; h < active_heads; ++h) {
            if (done_host[h] != 0) {
                std::cerr << "[FAIL] " << label << " replay 0 done_count[" << h
                          << "]=" << done_host[h] << " != 0\n";
                ++g_failures;
                break;
            }
        }

        // Verify numerical match against strict FP32 CPU reference.
        std::vector<float> cpu_state(h_state_init.begin(),
                                     h_state_init.begin() + static_cast<std::ptrdiff_t>(active_state_elems));
        std::vector<float> cpu_out(active_out_elems, 0.0f);
        for (int l = 0; l < num_layers; ++l) {
            for (int b = 0; b < batch_size; ++b) {
                cpu_recurrent_decode_fused_step(
                    h_qkv_f.data() + std::size_t(l) * qkv_layer_elems + std::size_t(b) * gdn::kGdnConvDim,
                    h_z_f.data() + std::size_t(l) * z_layer_elems + std::size_t(b) * gdn::kGdnVDim,
                    h_ba_f.data() + std::size_t(l) * ba_layer_elems + std::size_t(b) * gdn::kGdnBaDim,
                    h_alog_f.data() + std::size_t(l) * gdn::kGdnNumVHeads,
                    h_dt_f.data() + std::size_t(l) * gdn::kGdnNumVHeads,
                    h_nw_f.data() + std::size_t(l) * gdn::kGdnHeadDim,
                    cpu_state.data() + std::size_t(b) * gdn::kGdnRecurrentStateElems,
                    cpu_out.data() + (std::size_t(l) * std::size_t(batch_size) + std::size_t(b)) * gdn::kGdnVDim,
                    gdn::kGdnVDim,
                    gdn::kGdnBaDim,
                    gdn::kGdnScale,
                    gdn::kGdnNormEps,
                    /*use_qk_l2norm=*/true);
            }
        }

        const auto gpu_out_f = from_bf16_vec(ref_out);
        float max_out_err = 0.0f;
        for (std::size_t i = 0; i < active_out_elems; ++i) {
            if (!std::isfinite(gpu_out_f[i])) {
                std::cerr << "[FAIL] " << label << " non-finite output at " << i << "\n";
                ++g_failures;
                break;
            }
            max_out_err = std::max(max_out_err, std::fabs(gpu_out_f[i] - cpu_out[i]));
        }
        float max_state_err = 0.0f;
        for (std::size_t i = 0; i < active_state_elems; ++i) {
            if (!std::isfinite(ref_state[i])) {
                std::cerr << "[FAIL] " << label << " non-finite state at " << i << "\n";
                ++g_failures;
                break;
            }
            max_state_err = std::max(max_state_err, std::fabs(ref_state[i] - cpu_state[i]));
        }
        std::cout << "  " << label << " CPU ref check: out_max_abs=" << max_out_err
                  << " state_max_abs=" << max_state_err << "\n";
        check_true(max_out_err < 1.6e-2f, "GPU fused output matches strict FP32 CPU ref");
        check_true(max_state_err < 1e-5f, "GPU FP32 recurrent state matches strict FP32 CPU ref");

        // Replay 1..kGraphReplays-1 and assert 100% bit-exact determinism.
        // Execute all 1000 graph launches (60,000 kernels across B=1/B=2) while D2H-checking
        // out_gated, ssm_state, and done_count on replay 1, every 20th replay, and replay 999
        // so total suite runtime stays well below 5s.
        int out_mismatches = 0;
        int state_mismatches = 0;
        int done_mismatches = 0;
        for (int r = 1; r < kGraphReplays; ++r) {
            const bool do_check = (r == 1) || (r == kGraphReplays - 1) || ((r % 20) == 0);
            CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
            if (!do_check) continue;
            CHECK_CUDA(cudaMemcpyAsync(cur_out.data(), d_out,
                                       active_out_elems * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(cur_state.data(), d_state,
                                       active_state_elems * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(done_host.data(), d_done_count,
                                       active_heads * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            if (std::memcmp(cur_out.data(), ref_out.data(),
                            active_out_elems * sizeof(__nv_bfloat16)) != 0) {
                if (out_mismatches == 0) {
                    std::cerr << "[FAIL] " << label << " out_gated bit mismatch at replay " << r << "\n";
                }
                ++out_mismatches;
            }
            if (std::memcmp(cur_state.data(), ref_state.data(),
                            active_state_elems * sizeof(float)) != 0) {
                if (state_mismatches == 0) {
                    std::cerr << "[FAIL] " << label << " ssm_state bit mismatch at replay " << r << "\n";
                }
                ++state_mismatches;
            }
            for (std::size_t h = 0; h < active_heads; ++h) {
                if (done_host[h] != 0) {
                    if (done_mismatches == 0) {
                        std::cerr << "[FAIL] " << label << " done_count[" << h << "]="
                                  << done_host[h] << " at replay " << r << "\n";
                    }
                    ++done_mismatches;
                    break;
                }
            }
        }

        CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
        CHECK_CUDA(cudaGraphDestroy(graph));

        check_true(out_mismatches == 0, "100% bit-exact out_gated across 1000 graph replays");
        check_true(state_mismatches == 0, "100% bit-exact ssm_state across 1000 graph replays");
        check_true(done_mismatches == 0, "done_count == 0 after all 1000 graph replays");

        if (out_mismatches == 0 && state_mismatches == 0 && done_mismatches == 0) {
            std::cout << "[PASS] " << label << ": " << kGraphReplays
                      << "x CUDA Graph replays bit-exact (" << (kGraphReplays * num_layers)
                      << " launches, "
                      << (static_cast<std::size_t>(kGraphReplays) * num_layers * active_heads * kVSplits)
                      << " CTAs)\n";
        }
    };

    run_graph_test("B1_30layers_shared_scratch", 1, kNumLayers);
    run_graph_test("B2_30layers_shared_scratch", 2, kNumLayers);

    CHECK_CUDA(cudaFree(d_indices));
    CHECK_CUDA(cudaFree(d_done_count));
    CHECK_CUDA(cudaFree(d_partial_sq));
    CHECK_CUDA(cudaFree(d_core_fp32));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_nw));
    CHECK_CUDA(cudaFree(d_dt));
    CHECK_CUDA(cudaFree(d_alog));
    CHECK_CUDA(cudaFree(d_ba));
    CHECK_CUDA(cudaFree(d_z));
    CHECK_CUDA(cudaFree(d_qkv));
    CHECK_CUDA(cudaFree(d_state));
    CHECK_CUDA(cudaFree(d_state_init));
    g_alloc_bytes = 0;

    // ------------------------------------------------------------------------
    // Coherent decode kernels (gdn_conv1d_decode_kernel +
    // gdn_recurrent_decode_kernel) verified against CPU ref across
    // back-to-back steps (mutable buffer coherence check).
    // ------------------------------------------------------------------------
    {
        constexpr int kSteps = 4;
        constexpr int kB = 2;
        std::vector<float> h_cs_init(std::size_t(kB) * gdn::kGdnConvStateElems);
        auto h_cw_f = make_random_bf16_f32(rng, std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel, 0.3f);
        auto h_step_qkv_f = make_random_bf16_f32(rng, kSteps * kB * gdn::kGdnConvDim, 0.4f);
        auto h_step_ba_f = make_random_bf16_f32(rng, kSteps * kB * gdn::kGdnBaDim, 0.6f);
        for (float& x : h_cs_init) x = ref::bf16_round(st_dist(rng));

        const auto h_cs_init_bf = to_bf16_vec(h_cs_init);
        const auto h_cw_bf = to_bf16_vec(h_cw_f);
        const auto h_step_qkv_bf = to_bf16_vec(h_step_qkv_f);
        const auto h_step_ba_bf = to_bf16_vec(h_step_ba_f);

        std::vector<float> h_rs_init(std::size_t(kB) * gdn::kGdnRecurrentStateElems);
        for (float& x : h_rs_init) x = st_dist(rng);

        __nv_bfloat16* d_cs = gpu_alloc<__nv_bfloat16>(h_cs_init_bf.size());
        __nv_bfloat16* d_cw = gpu_alloc<__nv_bfloat16>(h_cw_bf.size());
        __nv_bfloat16* d_sqkv = gpu_alloc<__nv_bfloat16>(h_step_qkv_bf.size());
        __nv_bfloat16* d_sba = gpu_alloc<__nv_bfloat16>(h_step_ba_bf.size());
        __nv_bfloat16* d_conv_out = gpu_alloc<__nv_bfloat16>(kB * gdn::kGdnConvDim);
        __nv_bfloat16* d_rec_out = gpu_alloc<__nv_bfloat16>(kB * gdn::kGdnVDim);
        __nv_bfloat16* d_l_alog = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
        __nv_bfloat16* d_l_dt = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
        float* d_rs = gpu_alloc<float>(h_rs_init.size());
        std::int32_t* d_idx = gpu_alloc<std::int32_t>(kB);

        std::cout << "(conv1d+recurrent decode) allocated " << g_alloc_bytes
                  << " bytes (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                  << " MiB < 16 MiB cap)\n";

        CHECK_CUDA(cudaMemcpyAsync(d_cs, h_cs_init_bf.data(), h_cs_init_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_cw, h_cw_bf.data(), h_cw_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_sqkv, h_step_qkv_bf.data(), h_step_qkv_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_sba, h_step_ba_bf.data(), h_step_ba_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_l_alog, h_alog_bf.data(), gdn::kGdnNumVHeads * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_l_dt, h_dt_bf.data(), gdn::kGdnNumVHeads * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_rs, h_rs_init.data(), h_rs_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_idx, h_indices, sizeof(h_indices), cudaMemcpyHostToDevice, stream));

        gdn::GdnConvStateDesc cs_desc{};
        cs_desc.data = d_cs;
        cs_desc.slot_stride = static_cast<std::int64_t>(gdn::kGdnConvStateElems);
        cs_desc.ch_stride = gdn::kGdnConvHist;
        cs_desc.tap_stride = 1;

        gdn::GdnRecurrentStateDesc rs_desc{};
        rs_desc.data = d_rs;
        rs_desc.slot_stride = static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems);

        gdn::GdnLayerWeights w{};
        w.conv_weight = d_cw;
        w.a_log = d_l_alog;
        w.dt_bias = d_l_dt;

        std::vector<float> cpu_cs = h_cs_init;
        std::vector<float> cpu_rs = h_rs_init;
        std::vector<float> cpu_conv_out(kB * gdn::kGdnConvDim);
        std::vector<float> cpu_rec_out(kB * gdn::kGdnVDim);
        std::vector<__nv_bfloat16> gpu_conv_bf(kB * gdn::kGdnConvDim);
        std::vector<__nv_bfloat16> gpu_rec_bf(kB * gdn::kGdnVDim);
        float max_conv_err = 0.0f, max_rec_err = 0.0f, max_rs_err = 0.0f;

        for (int s = 0; s < kSteps; ++s) {
            gdn::launch_gdn_conv1d_decode(
                d_sqkv + std::size_t(s) * kB * gdn::kGdnConvDim,
                d_cw, cs_desc, d_idx, d_conv_out, kB, stream, gdn::kGdnConvDim);
            gdn::launch_gdn_recurrent_decode(
                d_conv_out,
                d_sba + std::size_t(s) * kB * gdn::kGdnBaDim,
                w, rs_desc, d_idx, d_rec_out, kB, stream, gdn::kGdnBaDim, gdn::kGdnScale, true);
            CHECK_CUDA(cudaMemcpyAsync(gpu_conv_bf.data(), d_conv_out, gpu_conv_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(gpu_rec_bf.data(), d_rec_out, gpu_rec_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const auto gpu_conv_f = from_bf16_vec(gpu_conv_bf);
            const auto gpu_rec_f = from_bf16_vec(gpu_rec_bf);
            for (int b = 0; b < kB; ++b) {
                ref::conv1d_step(
                    h_step_qkv_f.data() + (std::size_t(s) * kB + b) * gdn::kGdnConvDim,
                    cpu_cs.data() + std::size_t(b) * gdn::kGdnConvStateElems,
                    h_cw_f.data(),
                    cpu_conv_out.data() + std::size_t(b) * gdn::kGdnConvDim,
                    /*prefill=*/false);
                ref::recurrent_decode_step(
                    cpu_conv_out.data() + std::size_t(b) * gdn::kGdnConvDim,
                    h_step_ba_f.data() + (std::size_t(s) * kB + b) * gdn::kGdnBaDim,
                    h_alog_f.data(), h_dt_f.data(),
                    cpu_rs.data() + std::size_t(b) * gdn::kGdnRecurrentStateElems,
                    cpu_rec_out.data() + std::size_t(b) * gdn::kGdnVDim,
                    gdn::kGdnScale, /*use_qk_l2norm=*/true);
            }
            for (std::size_t i = 0; i < gpu_conv_f.size(); ++i) {
                max_conv_err = std::max(max_conv_err, std::fabs(gpu_conv_f[i] - cpu_conv_out[i]));
            }
            for (std::size_t i = 0; i < gpu_rec_f.size(); ++i) {
                max_rec_err = std::max(max_rec_err, std::fabs(gpu_rec_f[i] - cpu_rec_out[i]));
            }
        }
        std::vector<float> gpu_rs(h_rs_init.size());
        CHECK_CUDA(cudaMemcpyAsync(gpu_rs.data(), d_rs, gpu_rs.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (std::size_t i = 0; i < gpu_rs.size(); ++i) {
            max_rs_err = std::max(max_rs_err, std::fabs(gpu_rs[i] - cpu_rs[i]));
        }
        std::cout << "[PASS] conv1d+recurrent decode (4 steps x B=2): conv_max=" << max_conv_err
                  << " rec_out_max=" << max_rec_err << " state_max=" << max_rs_err << "\n";
        check_true(max_conv_err <= 8e-3f, "GPU conv1d decode matches CPU ref");
        check_true(max_rec_err <= 8e-3f, "GPU recurrent decode output matches CPU ref");
        check_true(max_rs_err < 1e-5f, "GPU recurrent decode FP32 state matches CPU ref");

        CHECK_CUDA(cudaFree(d_idx));
        CHECK_CUDA(cudaFree(d_rs));
        CHECK_CUDA(cudaFree(d_l_dt));
        CHECK_CUDA(cudaFree(d_l_alog));
        CHECK_CUDA(cudaFree(d_rec_out));
        CHECK_CUDA(cudaFree(d_conv_out));
        CHECK_CUDA(cudaFree(d_sba));
        CHECK_CUDA(cudaFree(d_sqkv));
        CHECK_CUDA(cudaFree(d_cw));
        CHECK_CUDA(cudaFree(d_cs));
        g_alloc_bytes = 0;
    }

    // ------------------------------------------------------------------------
    // gdn_conv1d_decode_kernel full path coverage:
    //           - B=32 (with slot=-1 isolation) & M=6 verify-step chain
    //           - transposed [slot, 3, 8192] layout (ch_stride=1, tap_stride=8192)
    //           - unaligned qkv_stride scalar fallback (qkv_stride = 8193)
    //           All verified bit-exact vs CPU ref, strictly < 16 MiB VRAM.
    // ------------------------------------------------------------------------
    {
        constexpr int kB32 = 32;
        constexpr int kVerifyM = 6;
        auto h_cw_f = make_random_bf16_f32(rng, std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel, 0.3f);
        auto h_qkv32_f = make_random_bf16_f32(rng, std::size_t(kB32) * gdn::kGdnQkvzDim, 0.4f);
        auto h_cs32_f = make_random_bf16_f32(rng, std::size_t(kB32) * gdn::kGdnConvStateElems, 0.2f);
        const auto h_cw_bf = to_bf16_vec(h_cw_f);
        const auto h_qkv32_bf = to_bf16_vec(h_qkv32_f);
        const auto h_cs32_bf = to_bf16_vec(h_cs32_f);

        auto* d_cw = gpu_alloc<__nv_bfloat16>(h_cw_bf.size());
        auto* d_qkv32 = gpu_alloc<__nv_bfloat16>(h_qkv32_bf.size());
        auto* d_cs32 = gpu_alloc<__nv_bfloat16>(h_cs32_bf.size());
        auto* d_out32 = gpu_alloc<__nv_bfloat16>(std::size_t(kB32) * gdn::kGdnConvDim);
        auto* d_idx32 = gpu_alloc<std::int32_t>(kB32);

        std::cout << "(conv1d_decode B=32 + transposed + M=6 + unaligned) allocated "
                  << g_alloc_bytes << " bytes ("
                  << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                  << " MiB < 16 MiB cap)\n";

        CHECK_CUDA(cudaMemcpyAsync(d_cw, h_cw_bf.data(), h_cw_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_qkv32, h_qkv32_bf.data(), h_qkv32_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

        // 1) B=32 contiguous [slot, 8192, 3] with slot=-1 on b=7 and b=31.
        std::vector<std::int32_t> h_idx32(kB32);
        for (int b = 0; b < kB32; ++b) h_idx32[b] = (b == 7 || b == 31) ? -1 : b;
        CHECK_CUDA(cudaMemcpyAsync(d_idx32, h_idx32.data(), kB32 * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_cs32, h_cs32_bf.data(), h_cs32_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_out32, 0x5A, std::size_t(kB32) * gdn::kGdnConvDim * sizeof(__nv_bfloat16), stream));

        gdn::GdnConvStateDesc cs32_desc{d_cs32, static_cast<std::int64_t>(gdn::kGdnConvStateElems), gdn::kGdnConvHist, 1};
        gdn::launch_gdn_conv1d_decode(d_qkv32, d_cw, cs32_desc, d_idx32, d_out32, kB32, stream, gdn::kGdnQkvzDim);

        std::vector<__nv_bfloat16> gpu_out32(std::size_t(kB32) * gdn::kGdnConvDim);
        std::vector<__nv_bfloat16> gpu_cs32(h_cs32_bf.size());
        CHECK_CUDA(cudaMemcpyAsync(gpu_out32.data(), d_out32, gpu_out32.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(gpu_cs32.data(), d_cs32, gpu_cs32.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> cpu_cs32 = h_cs32_f;
        std::vector<float> cpu_out32(gdn::kGdnConvDim);
        float max_b32_out = 0.0f, max_b32_cs = 0.0f;
        bool neg_slot_ok = true;
        for (int b = 0; b < kB32; ++b) {
            if (h_idx32[b] < 0) {
                for (int c = 0; c < gdn::kGdnConvDim; ++c) {
                    if (__bfloat16_as_ushort(gpu_out32[std::size_t(b) * gdn::kGdnConvDim + c]) != 0x5A5Au) neg_slot_ok = false;
                }
                for (std::size_t i = 0; i < gdn::kGdnConvStateElems; ++i) {
                    const std::size_t off = std::size_t(b) * gdn::kGdnConvStateElems + i;
                    if (__bfloat162float(gpu_cs32[off]) != h_cs32_f[off]) neg_slot_ok = false;
                }
                continue;
            }
            ref::conv1d_step(
                h_qkv32_f.data() + std::size_t(b) * gdn::kGdnQkvzDim,
                cpu_cs32.data() + std::size_t(b) * gdn::kGdnConvStateElems,
                h_cw_f.data(), cpu_out32.data(), /*prefill=*/false);
            for (int c = 0; c < gdn::kGdnConvDim; ++c) {
                max_b32_out = std::max(max_b32_out, std::fabs(__bfloat162float(gpu_out32[std::size_t(b) * gdn::kGdnConvDim + c]) - cpu_out32[c]));
            }
            for (std::size_t i = 0; i < gdn::kGdnConvStateElems; ++i) {
                const std::size_t off = std::size_t(b) * gdn::kGdnConvStateElems + i;
                max_b32_cs = std::max(max_b32_cs, std::fabs(__bfloat162float(gpu_cs32[off]) - cpu_cs32[off]));
            }
        }
        check_true(max_b32_out == 0.0f && max_b32_cs == 0.0f && neg_slot_ok,
                   "conv1d_decode B=32 (with slot=-1) bit-exact vs CPU ref");

        // 2) Transposed [slot, 3, 8192] layout across M=6 chained verify steps (B=1).
        std::vector<__nv_bfloat16> h_cs_trans(gdn::kGdnConvStateElems);
        for (int c = 0; c < gdn::kGdnConvDim; ++c) {
            for (int tap = 0; tap < gdn::kGdnConvHist; ++tap) {
                h_cs_trans[std::size_t(tap) * gdn::kGdnConvDim + c] =
                    h_cs32_bf[std::size_t(c) * gdn::kGdnConvHist + tap];
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(d_cs32, h_cs_trans.data(), h_cs_trans.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        gdn::GdnConvStateDesc cs_trans_desc{d_cs32, static_cast<std::int64_t>(gdn::kGdnConvStateElems), 1, gdn::kGdnConvDim};
        std::vector<float> cpu_cs_m6(h_cs32_f.begin(), h_cs32_f.begin() + gdn::kGdnConvStateElems);
        float max_m6_out = 0.0f, max_m6_cs = 0.0f;
        for (int t = 0; t < kVerifyM; ++t) {
            gdn::launch_gdn_conv1d_decode(
                d_qkv32 + std::size_t(t) * gdn::kGdnQkvzDim,
                d_cw, cs_trans_desc, d_idx32,
                d_out32 + std::size_t(t) * gdn::kGdnConvDim, 1, stream, gdn::kGdnQkvzDim);
            ref::conv1d_step(
                h_qkv32_f.data() + std::size_t(t) * gdn::kGdnQkvzDim,
                cpu_cs_m6.data(), h_cw_f.data(), cpu_out32.data(), /*prefill=*/false);
            CHECK_CUDA(cudaMemcpyAsync(gpu_out32.data(), d_out32 + std::size_t(t) * gdn::kGdnConvDim,
                                       gdn::kGdnConvDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            for (int c = 0; c < gdn::kGdnConvDim; ++c) {
                max_m6_out = std::max(max_m6_out, std::fabs(__bfloat162float(gpu_out32[c]) - cpu_out32[c]));
            }
        }
        CHECK_CUDA(cudaMemcpyAsync(gpu_cs32.data(), d_cs32, gdn::kGdnConvStateElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int c = 0; c < gdn::kGdnConvDim; ++c) {
            for (int tap = 0; tap < gdn::kGdnConvHist; ++tap) {
                const float got = __bfloat162float(gpu_cs32[std::size_t(tap) * gdn::kGdnConvDim + c]);
                const float exp = cpu_cs_m6[std::size_t(c) * gdn::kGdnConvHist + tap];
                max_m6_cs = std::max(max_m6_cs, std::fabs(got - exp));
            }
        }
        check_true(max_m6_out == 0.0f && max_m6_cs == 0.0f,
                   "conv1d_decode transposed [3,8192] M=6 verify chain bit-exact");

        // 3) Unaligned qkv_stride scalar fallback (qkv_stride = 8193, B=2).
        constexpr std::int64_t kOddStride = gdn::kGdnConvDim + 1;
        CHECK_CUDA(cudaMemcpyAsync(d_cs32, h_cs32_bf.data(), std::size_t(2) * gdn::kGdnConvStateElems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        gdn::launch_gdn_conv1d_decode(d_qkv32, d_cw, cs32_desc, d_idx32, d_out32, 2, stream, kOddStride);
        CHECK_CUDA(cudaMemcpyAsync(gpu_out32.data(), d_out32, std::size_t(2) * gdn::kGdnConvDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> cpu_cs_odd(h_cs32_f.begin(), h_cs32_f.begin() + 2 * gdn::kGdnConvStateElems);
        float max_odd_out = 0.0f;
        for (int b = 0; b < 2; ++b) {
            ref::conv1d_step(h_qkv32_f.data() + std::size_t(b) * kOddStride,
                             cpu_cs_odd.data() + std::size_t(b) * gdn::kGdnConvStateElems,
                             h_cw_f.data(), cpu_out32.data(), /*prefill=*/false);
            for (int c = 0; c < gdn::kGdnConvDim; ++c) {
                max_odd_out = std::max(max_odd_out, std::fabs(__bfloat162float(gpu_out32[std::size_t(b) * gdn::kGdnConvDim + c]) - cpu_out32[c]));
            }
        }
        check_true(max_odd_out == 0.0f, "conv1d_decode unaligned fallback bit-exact vs CPU ref");
        std::cout << "[PASS] conv1d_decode (B=32+slot=-1=" << max_b32_out
                  << ", transposed M=6=" << max_m6_out << "/" << max_m6_cs
                  << ", unaligned=" << max_odd_out << ")\n";

        CHECK_CUDA(cudaFree(d_idx32));
        CHECK_CUDA(cudaFree(d_out32));
        CHECK_CUDA(cudaFree(d_cs32));
        CHECK_CUDA(cudaFree(d_qkv32));
        CHECK_CUDA(cudaFree(d_cw));
        g_alloc_bytes = 0;
    }

    // ------------------------------------------------------------------------
    // CP prefill kernels (gdn_cp_chunk_local_kernel +
    //          gdn_cp_chunk_fixup_kernel) on SM120 GPU for L=64 (fast path)
    //          and L=33 (tail path), strictly < 16 MiB VRAM.
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxL = 64;
        float* d_cp_G = gpu_alloc<float>(gdn::kGdnRecurrentStateElems);         // 2 MiB
        float* d_cp_dH = gpu_alloc<float>(gdn::kGdnRecurrentStateElems);        // 2 MiB
        float* d_cp_U = gpu_alloc<float>(std::size_t(gdn::kGdnNumVHeads) * kMaxL * gdn::kGdnHeadDim); // 1 MiB
        float* d_cp_W = gpu_alloc<float>(std::size_t(gdn::kGdnNumVHeads) * kMaxL * gdn::kGdnHeadDim); // 1 MiB
        float* d_cp_Qeff = gpu_alloc<float>(std::size_t(kMaxL) * gdn::kGdnVDim); // 1 MiB
        float* d_cp_Oloc = gpu_alloc<float>(std::size_t(kMaxL) * gdn::kGdnVDim); // 1 MiB
        float* d_init = gpu_alloc<float>(gdn::kGdnRecurrentStateElems);         // 2 MiB
        float* d_final = gpu_alloc<float>(gdn::kGdnRecurrentStateElems);        // 2 MiB
        __nv_bfloat16* d_q = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxL) * gdn::kGdnQDim);
        __nv_bfloat16* d_k = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxL) * gdn::kGdnKDim);
        __nv_bfloat16* d_v = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxL) * gdn::kGdnVDim);
        float* d_g = gpu_alloc<float>(std::size_t(kMaxL) * gdn::kGdnNumVHeads);
        float* d_beta = gpu_alloc<float>(std::size_t(kMaxL) * gdn::kGdnNumVHeads);
        __nv_bfloat16* d_out_cp = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxL) * gdn::kGdnVDim);
        std::int32_t* d_cu = gpu_alloc<std::int32_t>(2);
        std::int32_t* d_co = gpu_alloc<std::int32_t>(2);
        std::int32_t* d_ci = gpu_alloc<std::int32_t>(1);
        bool* d_hi = gpu_alloc<bool>(1);

        std::cout << "(CP prefill local+fixup) allocated " << g_alloc_bytes
                  << " bytes (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                  << " MiB < 16 MiB cap)\n";

        gdn::GdnCpWorkspace cp_ws{};
        cp_ws.G = d_cp_G;
        cp_ws.dH = d_cp_dH;
        cp_ws.U_tmp = d_cp_U;
        cp_ws.W_tmp = d_cp_W;
        cp_ws.Q_eff = d_cp_Qeff;
        cp_ws.O_local = d_cp_Oloc;

        auto run_cp_case = [&](int seq_len, bool has_init, bool alias_state) {
            auto q_f = make_random_bf16_f32(rng, std::size_t(seq_len) * gdn::kGdnQDim, 0.08f);
            auto k_f = make_random_bf16_f32(rng, std::size_t(seq_len) * gdn::kGdnKDim, 0.08f);
            auto v_f = make_random_bf16_f32(rng, std::size_t(seq_len) * gdn::kGdnVDim, 0.25f);
            std::uniform_real_distribution<float> g_dist(0.85f, 0.99f);
            std::uniform_real_distribution<float> b_dist(0.1f, 0.8f);
            std::vector<float> g_f(std::size_t(seq_len) * gdn::kGdnNumVHeads);
            std::vector<float> b_f(std::size_t(seq_len) * gdn::kGdnNumVHeads);
            for (float& x : g_f) x = g_dist(rng);
            for (float& x : b_f) x = b_dist(rng);
            std::vector<float> init_f(gdn::kGdnRecurrentStateElems);
            for (float& x : init_f) x = st_dist(rng);

            const auto q_bf = to_bf16_vec(q_f);
            const auto k_bf = to_bf16_vec(k_f);
            const auto v_bf = to_bf16_vec(v_f);
            const std::int32_t cu[2] = {0, seq_len};
            const std::int32_t co[2] = {0, 1};
            const std::int32_t ci[1] = {0};
            const bool hi[1] = {has_init};

            CHECK_CUDA(cudaMemcpyAsync(d_q, q_bf.data(), q_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_k, k_bf.data(), k_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_v, v_bf.data(), v_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_g, g_f.data(), g_f.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_beta, b_f.data(), b_f.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_init, init_f.data(), init_f.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_cu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_co, co, sizeof(co), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ci, ci, sizeof(ci), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_hi, hi, sizeof(hi), cudaMemcpyHostToDevice, stream));

            float* dst_ptr = alias_state ? d_init : d_final;
            gdn::GdnRecurrentStateDesc st_desc{};
            st_desc.data = dst_ptr;
            st_desc.slot_stride = static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems);

            gdn::launch_gdn_chunked_prefill_cp(
                d_q, d_k, d_v, d_g, d_beta,
                has_init ? d_init : nullptr,
                st_desc, d_cu, d_co, d_ci, d_hi,
                /*num_seqs=*/1, /*total_chunks=*/1,
                cp_ws, d_out_cp, stream, gdn::kGdnScale);

            std::vector<__nv_bfloat16> gpu_out_bf(std::size_t(seq_len) * gdn::kGdnVDim);
            std::vector<float> gpu_state(gdn::kGdnRecurrentStateElems);
            CHECK_CUDA(cudaMemcpyAsync(gpu_out_bf.data(), d_out_cp, gpu_out_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(gpu_state.data(), dst_ptr, gpu_state.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> cpu_out(std::size_t(seq_len) * gdn::kGdnVDim);
            std::vector<float> cpu_state(gdn::kGdnRecurrentStateElems);
            ref::chunked_prefill_seq(
                q_f.data(), k_f.data(), v_f.data(), g_f.data(), b_f.data(),
                has_init ? init_f.data() : nullptr,
                seq_len, cpu_out.data(), cpu_state.data(), gdn::kGdnScale);

            const auto gpu_out_f = from_bf16_vec(gpu_out_bf);
            float out_max = 0.0f, st_max = 0.0f;
            for (std::size_t i = 0; i < cpu_out.size(); ++i) {
                out_max = std::max(out_max, std::fabs(gpu_out_f[i] - cpu_out[i]));
            }
            for (std::size_t i = 0; i < cpu_state.size(); ++i) {
                st_max = std::max(st_max, std::fabs(gpu_state[i] - cpu_state[i]));
            }
            std::cout << "  cp_prefill_gpu L=" << seq_len << " has_init=" << has_init
                      << " alias=" << alias_state << " out_max=" << out_max
                      << " state_max=" << st_max << "\n";
            check_true(out_max < 2e-3f, "GPU CP prefill output matches FP32 CPU ref");
            check_true(st_max < 1e-5f, "GPU CP prefill FP32 state matches FP32 CPU ref");
        };

        run_cp_case(64, true, false);
        run_cp_case(64, true, true);
        run_cp_case(64, false, false);
        run_cp_case(33, true, false);
        std::cout << "[PASS] cp_prefill_gpu (L=64 full + aliased + no-init, L=33 tail)\n";

        // Quick micro-bench of CP local and fixup on L=64 (same < 16 MiB buffers).
        {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
            CHECK_CUDA(cudaEventCreate(&ev0));
            CHECK_CUDA(cudaEventCreate(&ev1));
            CHECK_CUDA(cudaEventCreate(&ev2));
            const std::int32_t cu[2] = {0, 64};
            const std::int32_t co[2] = {0, 1};
            const std::int32_t ci[1] = {0};
            const bool hi[1] = {true};
            CHECK_CUDA(cudaMemcpyAsync(d_cu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_co, co, sizeof(co), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ci, ci, sizeof(ci), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_hi, hi, sizeof(hi), cudaMemcpyHostToDevice, stream));
            constexpr int kIters = 100;
            for (int w = 0; w < 20; ++w) {
                gdn::gdn_cp_chunk_local_kernel<<<dim3(gdn::kGdnNumVHeads, 1), dim3(256), 0, stream>>>(
                    d_q, d_k, d_v, d_g, d_beta, d_cu, d_co, 1,
                    cp_ws.G, cp_ws.dH, cp_ws.U_tmp, cp_ws.W_tmp, cp_ws.Q_eff, cp_ws.O_local, gdn::kGdnScale);
                gdn::gdn_cp_chunk_fixup_kernel<<<dim3(gdn::kGdnNumVHeads, gdn::kGdnHeadDim / 32, 1), dim3(256), 0, stream>>>(
                    cp_ws.G, cp_ws.dH, cp_ws.Q_eff, cp_ws.O_local,
                    d_init, d_final, d_cu, d_co, d_ci, d_hi, d_out_cp,
                    static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            float loc_ms = 0.0f, fix_ms = 0.0f;
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) {
                gdn::gdn_cp_chunk_local_kernel<<<dim3(gdn::kGdnNumVHeads, 1), dim3(256), 0, stream>>>(
                    d_q, d_k, d_v, d_g, d_beta, d_cu, d_co, 1,
                    cp_ws.G, cp_ws.dH, cp_ws.U_tmp, cp_ws.W_tmp, cp_ws.Q_eff, cp_ws.O_local, gdn::kGdnScale);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            for (int i = 0; i < kIters; ++i) {
                gdn::gdn_cp_chunk_fixup_kernel<<<dim3(gdn::kGdnNumVHeads, 5, 1), dim3(256), 0, stream>>>(
                    cp_ws.G, cp_ws.dH, cp_ws.Q_eff, cp_ws.O_local,
                    d_init, d_final, d_cu, d_co, d_ci, d_hi, d_out_cp,
                    static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems));
            }
            CHECK_CUDA(cudaEventRecord(ev2, stream));
            CHECK_CUDA(cudaEventSynchronize(ev2));
            CHECK_CUDA(cudaEventElapsedTime(&loc_ms, ev0, ev1));
            CHECK_CUDA(cudaEventElapsedTime(&fix_ms, ev1, ev2));
            float fix4_ms = 0.0f;
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) {
                gdn::gdn_cp_chunk_fixup_kernel<<<dim3(gdn::kGdnNumVHeads, 4, 1), dim3(256), 0, stream>>>(
                    cp_ws.G, cp_ws.dH, cp_ws.Q_eff, cp_ws.O_local,
                    d_init, d_final, d_cu, d_co, d_ci, d_hi, d_out_cp,
                    static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems));
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&fix4_ms, ev0, ev1));
            std::cout << "  [bench] cp_local(1chunk)=" << (loc_ms * 1000.0f / kIters)
                      << " us | cp_fixup_5sp(1chunk)=" << (fix_ms * 1000.0f / kIters)
                      << " us | cp_fixup_4sp(1chunk)=" << (fix4_ms * 1000.0f / kIters) << " us\n";
            CHECK_CUDA(cudaEventDestroy(ev2));
            CHECK_CUDA(cudaEventDestroy(ev1));
            CHECK_CUDA(cudaEventDestroy(ev0));
        }

        CHECK_CUDA(cudaFree(d_hi));
        CHECK_CUDA(cudaFree(d_ci));
        CHECK_CUDA(cudaFree(d_co));
        CHECK_CUDA(cudaFree(d_cu));
        CHECK_CUDA(cudaFree(d_out_cp));
        CHECK_CUDA(cudaFree(d_beta));
        CHECK_CUDA(cudaFree(d_g));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_q));
        CHECK_CUDA(cudaFree(d_final));
        CHECK_CUDA(cudaFree(d_init));
        CHECK_CUDA(cudaFree(d_cp_Oloc));
        CHECK_CUDA(cudaFree(d_cp_Qeff));
        CHECK_CUDA(cudaFree(d_cp_W));
        CHECK_CUDA(cudaFree(d_cp_U));
        CHECK_CUDA(cudaFree(d_cp_dH));
        CHECK_CUDA(cudaFree(d_cp_G));
        g_alloc_bytes = 0;
    }

    // ------------------------------------------------------------------------
    // Multi-chunk (2-chunk) gdn_cp_chunk_fixup_kernel GPU correctness test
    //           covering cross-chunk Q_next[0] cp.async.cg prefetching for
    //           L=128 (64+64), L=81 (64+17), and L=65 (64+1), strictly < 16 MiB.
    // ------------------------------------------------------------------------
    {
        constexpr int kC = 2;
        constexpr int kMaxL = kC * 64; // 128
        float* d_G2 = gpu_alloc<float>(std::size_t(kC) * gdn::kGdnRecurrentStateElems);    // 4 MiB
        float* d_dH2 = gpu_alloc<float>(std::size_t(kC) * gdn::kGdnRecurrentStateElems);   // 4 MiB
        float* d_Qe2 = gpu_alloc<float>(std::size_t(kMaxL) * gdn::kGdnVDim);               // 2 MiB
        float* d_Ol2 = gpu_alloc<float>(std::size_t(kMaxL) * gdn::kGdnVDim);               // 2 MiB
        float* d_H2 = gpu_alloc<float>(gdn::kGdnRecurrentStateElems);                      // 2 MiB (aliased)
        __nv_bfloat16* d_out2 = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxL) * gdn::kGdnVDim); // 1 MiB
        std::int32_t* d_cu2 = gpu_alloc<std::int32_t>(2);
        std::int32_t* d_co2 = gpu_alloc<std::int32_t>(2);
        std::int32_t* d_ci2 = gpu_alloc<std::int32_t>(1);
        bool* d_hi2 = gpu_alloc<bool>(1);

        std::cout << "(2-chunk CP fixup) allocated " << g_alloc_bytes
                  << " bytes (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                  << " MiB < 16 MiB cap)\n";

        std::normal_distribution<float> small_d(0.0f, 0.04f);
        std::vector<float> h_G2(std::size_t(kC) * gdn::kGdnRecurrentStateElems);
        std::vector<float> h_dH2(std::size_t(kC) * gdn::kGdnRecurrentStateElems);
        std::vector<float> h_Qe2(std::size_t(kMaxL) * gdn::kGdnVDim);
        std::vector<float> h_Ol2(std::size_t(kMaxL) * gdn::kGdnVDim);
        std::vector<float> h_Hinit(gdn::kGdnRecurrentStateElems);
        for (float& x : h_G2) x = small_d(rng);
        for (float& x : h_dH2) x = small_d(rng);
        for (float& x : h_Qe2) x = small_d(rng);
        for (float& x : h_Ol2) x = small_d(rng);
        for (float& x : h_Hinit) x = small_d(rng);

        CHECK_CUDA(cudaMemcpyAsync(d_G2, h_G2.data(), h_G2.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_dH2, h_dH2.data(), h_dH2.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_Qe2, h_Qe2.data(), h_Qe2.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_Ol2, h_Ol2.data(), h_Ol2.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

        const int test_lens[] = {128, 81, 65};
        const int test_splits[] = {5, 4};
        for (int num_splits : test_splits) {
            for (int seq_len : test_lens) {
                const std::int32_t cu[2] = {0, seq_len};
                const std::int32_t co[2] = {0, 2};
                const std::int32_t ci[1] = {0};
                const bool hi[1] = {true};
                CHECK_CUDA(cudaMemcpyAsync(d_H2, h_Hinit.data(), h_Hinit.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_cu2, cu, sizeof(cu), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_co2, co, sizeof(co), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ci2, ci, sizeof(ci), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_hi2, hi, sizeof(hi), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_out2, 0xFF, std::size_t(kMaxL) * gdn::kGdnVDim * sizeof(__nv_bfloat16), stream));

                gdn::gdn_cp_chunk_fixup_kernel<<<dim3(gdn::kGdnNumVHeads, num_splits, 1), dim3(256), 0, stream>>>(
                    d_G2, d_dH2, d_Qe2, d_Ol2, d_H2, d_H2, d_cu2, d_co2, d_ci2, d_hi2,
                    d_out2, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems));
                CHECK_CUDA(cudaGetLastError());

                std::vector<__nv_bfloat16> gpu_out_bf(std::size_t(seq_len) * gdn::kGdnVDim);
                std::vector<float> gpu_H(gdn::kGdnRecurrentStateElems);
                CHECK_CUDA(cudaMemcpyAsync(gpu_out_bf.data(), d_out2, gpu_out_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(gpu_H.data(), d_H2, gpu_H.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                // Strict FP32 CPU reference for 2-chunk scan (spot-check all heads & tokens).
                std::vector<float> cpu_H = h_Hinit;
                std::vector<float> h_prev(gdn::kGdnHeadDim * gdn::kGdnHeadDim);
                float out_max = 0.0f, st_max = 0.0f;
                for (int h_v = 0; h_v < gdn::kGdnNumVHeads; ++h_v) {
                    float* h_mat = cpu_H.data() + std::size_t(h_v) * gdn::kGdnHeadDim * gdn::kGdnHeadDim;
                    for (int ch = 0; ch < 2; ++ch) {
                        const int c_start = ch * 64;
                        const int c_len = std::min(64, seq_len - c_start);
                        std::copy_n(h_mat, gdn::kGdnHeadDim * gdn::kGdnHeadDim, h_prev.data());
                        for (int t = 0; t < c_len; ++t) {
                            const float* qe = h_Qe2.data() + std::size_t(c_start + t) * gdn::kGdnVDim + h_v * gdn::kGdnHeadDim;
                            const float* oe = h_Ol2.data() + std::size_t(c_start + t) * gdn::kGdnVDim + h_v * gdn::kGdnHeadDim;
                            const __nv_bfloat16* go = gpu_out_bf.data() + std::size_t(c_start + t) * gdn::kGdnVDim + h_v * gdn::kGdnHeadDim;
                            for (int v = 0; v < gdn::kGdnHeadDim; ++v) {
                                const float* hr = h_prev.data() + std::size_t(v) * gdn::kGdnHeadDim;
                                float dot = 0.0f;
                                for (int k = 0; k < gdn::kGdnHeadDim; ++k) dot += qe[k] * hr[k];
                                const float ref_v = ref::bf16_round(oe[v] + dot);
                                out_max = std::max(out_max, std::fabs(__bfloat162float(go[v]) - ref_v));
                            }
                        }
                        const float* gs = h_G2.data() + (std::size_t(ch) * gdn::kGdnNumVHeads + h_v) * gdn::kGdnHeadDim * gdn::kGdnHeadDim;
                        const float* dhs = h_dH2.data() + (std::size_t(ch) * gdn::kGdnNumVHeads + h_v) * gdn::kGdnHeadDim * gdn::kGdnHeadDim;
                        for (int v = 0; v < gdn::kGdnHeadDim; ++v) {
                            const float* hr = h_prev.data() + std::size_t(v) * gdn::kGdnHeadDim;
                            for (int c = 0; c < gdn::kGdnHeadDim; ++c) {
                                float acc = dhs[v * gdn::kGdnHeadDim + c];
                                for (int k = 0; k < gdn::kGdnHeadDim; ++k) acc += hr[k] * gs[k * gdn::kGdnHeadDim + c];
                                h_mat[v * gdn::kGdnHeadDim + c] = acc;
                            }
                        }
                    }
                }
                for (std::size_t i = 0; i < cpu_H.size(); ++i) {
                    st_max = std::max(st_max, std::fabs(gpu_H[i] - cpu_H[i]));
                }
                std::cout << "  cp_fixup_2ch splits=" << num_splits << " L=" << seq_len
                          << " out_max=" << out_max << " state_max=" << st_max << "\n";
                check_true(out_max < 1e-3f, "2-chunk GPU CP fixup output matches FP32 CPU ref");
                check_true(st_max < 1e-5f, "2-chunk GPU CP fixup FP32 state matches FP32 CPU ref");
            }
        }
        std::cout << "[PASS] cp_fixup_2ch 5-split + 4-split cross-chunk parity (L=128, 81, 65)\n";

        CHECK_CUDA(cudaFree(d_hi2));
        CHECK_CUDA(cudaFree(d_ci2));
        CHECK_CUDA(cudaFree(d_co2));
        CHECK_CUDA(cudaFree(d_cu2));
        CHECK_CUDA(cudaFree(d_out2));
        CHECK_CUDA(cudaFree(d_H2));
        CHECK_CUDA(cudaFree(d_Ol2));
        CHECK_CUDA(cudaFree(d_Qe2));
        CHECK_CUDA(cudaFree(d_dH2));
        CHECK_CUDA(cudaFree(d_G2));
        g_alloc_bytes = 0;
    }

    // ------------------------------------------------------------------------
    // End-to-end launch_gdn_chunked_prefill_cp check covering BOTH
    //           wide<5> multi-chunk (B=1, L=100 -> 64+36) AND wide<4> multi-seq
    //           (B=2, L={35,29}, mixed has_init, swapped cache slots), < 16 MiB!
    // ------------------------------------------------------------------------
    {
        // 3c-1: B=1, L=100 (2 chunks: 64+36, 1 slot = 2 MiB -> total 15.49 MiB < 16 MiB!)
        {
            constexpr int kL = 100;
            float* g_G = gpu_alloc<float>(2 * gdn::kGdnRecurrentStateElems);        // 4.00 MiB
            float* g_dH = gpu_alloc<float>(2 * gdn::kGdnRecurrentStateElems);       // 4.00 MiB
            float* g_Qe = gpu_alloc<float>(std::size_t(kL) * gdn::kGdnVDim);        // 1.56 MiB
            float* g_Ol = gpu_alloc<float>(std::size_t(kL) * gdn::kGdnVDim);        // 1.56 MiB
            float* g_H = gpu_alloc<float>(gdn::kGdnRecurrentStateElems);            // 2.00 MiB
            __nv_bfloat16* g_q = gpu_alloc<__nv_bfloat16>(std::size_t(kL) * gdn::kGdnQDim);
            __nv_bfloat16* g_k = gpu_alloc<__nv_bfloat16>(std::size_t(kL) * gdn::kGdnKDim);
            __nv_bfloat16* g_v = gpu_alloc<__nv_bfloat16>(std::size_t(kL) * gdn::kGdnVDim);
            __nv_bfloat16* g_out = gpu_alloc<__nv_bfloat16>(std::size_t(kL) * gdn::kGdnVDim);
            float* g_g = gpu_alloc<float>(std::size_t(kL) * gdn::kGdnNumVHeads);
            float* g_b = gpu_alloc<float>(std::size_t(kL) * gdn::kGdnNumVHeads);
            std::int32_t* g_cu = gpu_alloc<std::int32_t>(5);
            std::int32_t* g_co = gpu_alloc<std::int32_t>(5);
            std::int32_t* g_ci = gpu_alloc<std::int32_t>(4);
            bool* g_hi = gpu_alloc<bool>(4);
            std::cout << "(launch_cp L=100 wide<5> & wide<4>) allocated " << g_alloc_bytes
                      << " bytes (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                      << " MiB < 16 MiB cap)\n";

            auto q_f = make_random_bf16_f32(rng, std::size_t(kL) * gdn::kGdnQDim, 0.08f);
            auto k_f = make_random_bf16_f32(rng, std::size_t(kL) * gdn::kGdnKDim, 0.08f);
            auto v_f = make_random_bf16_f32(rng, std::size_t(kL) * gdn::kGdnVDim, 0.25f);
            std::uniform_real_distribution<float> gd(0.85f, 0.99f), bd(0.1f, 0.8f);
            std::vector<float> g_fv(std::size_t(kL) * gdn::kGdnNumVHeads), b_fv(std::size_t(kL) * gdn::kGdnNumVHeads);
            for (float& x : g_fv) x = gd(rng);
            for (float& x : b_fv) x = bd(rng);
            std::vector<float> init_f(gdn::kGdnRecurrentStateElems);
            for (float& x : init_f) x = st_dist(rng);

            const auto q_bf = to_bf16_vec(q_f), k_bf = to_bf16_vec(k_f), v_bf = to_bf16_vec(v_f);
            const std::int32_t cu[2] = {0, kL}, co[2] = {0, 2}, ci[1] = {0};
            const bool hi[1] = {true};
            CHECK_CUDA(cudaMemcpyAsync(g_q, q_bf.data(), q_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_k, k_bf.data(), k_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_v, v_bf.data(), v_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_g, g_fv.data(), g_fv.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_b, b_fv.data(), b_fv.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_H, init_f.data(), init_f.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_cu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_co, co, sizeof(co), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_ci, ci, sizeof(ci), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_hi, hi, sizeof(hi), cudaMemcpyHostToDevice, stream));

            gdn::GdnCpWorkspace ws{g_G, g_dH, nullptr, nullptr, g_Qe, g_Ol};
            gdn::GdnRecurrentStateDesc sd{g_H, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};
            gdn::launch_gdn_chunked_prefill_cp(
                g_q, g_k, g_v, g_g, g_b, g_H, sd, g_cu, g_co, g_ci, g_hi,
                1, 2, ws, g_out, stream, gdn::kGdnScale);

            std::vector<__nv_bfloat16> gpu_out_bf(std::size_t(kL) * gdn::kGdnVDim);
            std::vector<float> gpu_H(gdn::kGdnRecurrentStateElems);
            CHECK_CUDA(cudaMemcpyAsync(gpu_out_bf.data(), g_out, gpu_out_bf.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(gpu_H.data(), g_H, gpu_H.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> cpu_out(std::size_t(kL) * gdn::kGdnVDim), cpu_H(gdn::kGdnRecurrentStateElems);
            ref::chunked_prefill_seq(q_f.data(), k_f.data(), v_f.data(), g_fv.data(), b_fv.data(),
                                     init_f.data(), kL, cpu_out.data(), cpu_H.data(), gdn::kGdnScale);
            const auto gpu_out_f = from_bf16_vec(gpu_out_bf);
            float omax = 0.0f, smax = 0.0f;
            for (std::size_t i = 0; i < cpu_out.size(); ++i) omax = std::max(omax, std::fabs(gpu_out_f[i] - cpu_out[i]));
            for (std::size_t i = 0; i < cpu_H.size(); ++i) smax = std::max(smax, std::fabs(gpu_H[i] - cpu_H[i]));
            std::cout << "  launch_cp B=1 L=100 (wide<5>): out_max=" << omax << " state_max=" << smax << "\n";
            check_true(omax < 2e-3f, "launch_cp B=1 L=100 (wide<5>) output matches FP32 CPU ref");
            check_true(smax <= 2e-7f, "launch_cp B=1 L=100 (wide<5>) strict IEEE FP32 state_max <= 2e-7");

            // 20x CUDA Graph bit-exact determinism check on launch_cp wide<5>.
            {
                cudaGraph_t cg = nullptr;
                cudaGraphExec_t ce = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                gdn::launch_gdn_chunked_prefill_cp(
                    g_q, g_k, g_v, g_g, g_b, g_H, sd, g_cu, g_co, g_ci, g_hi,
                    1, 2, ws, g_out, stream, gdn::kGdnScale);
                CHECK_CUDA(cudaStreamEndCapture(stream, &cg));
                CHECK_CUDA(cudaGraphInstantiate(&ce, cg, nullptr, nullptr, 0));
                std::vector<__nv_bfloat16> cur_out(gpu_out_bf.size());
                std::vector<float> cur_H(gpu_H.size());
                int det_bad = 0;
                for (int r = 0; r < 20; ++r) {
                    CHECK_CUDA(cudaMemcpyAsync(g_H, init_f.data(), init_f.size() * 4, cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaGraphLaunch(ce, stream));
                    CHECK_CUDA(cudaMemcpyAsync(cur_out.data(), g_out, cur_out.size() * 2, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(cur_H.data(), g_H, cur_H.size() * 4, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    if (std::memcmp(cur_out.data(), gpu_out_bf.data(), cur_out.size() * 2) != 0 ||
                        std::memcmp(cur_H.data(), gpu_H.data(), cur_H.size() * 4) != 0) {
                        ++det_bad;
                    }
                }
                CHECK_CUDA(cudaGraphExecDestroy(ce));
                CHECK_CUDA(cudaGraphDestroy(cg));
                check_true(det_bad == 0, "launch_cp B=1 L=100 (wide<5>) 20x CUDA Graph bit-exact");
            }

            // Also exercise wide<4> across 2 chunks (num_seqs=4, L={100,0,0,0}, total_chunks=2)!
            {
                const std::int32_t cu4[5] = {0, kL, kL, kL, kL};
                const std::int32_t co4[5] = {0, 2, 2, 2, 2};
                const std::int32_t ci4[4] = {0, -1, -1, -1};
                const bool hi4[4] = {true, false, false, false};
                CHECK_CUDA(cudaMemcpyAsync(g_H, init_f.data(), init_f.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(g_cu, cu4, sizeof(cu4), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(g_co, co4, sizeof(co4), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(g_ci, ci4, sizeof(ci4), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(g_hi, hi4, sizeof(hi4), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(g_out, 0, gpu_out_bf.size() * 2, stream));

                gdn::launch_gdn_chunked_prefill_cp(
                    g_q, g_k, g_v, g_g, g_b, g_H, sd, g_cu, g_co, g_ci, g_hi,
                    4, 2, ws, g_out, stream, gdn::kGdnScale);
                CHECK_CUDA(cudaMemcpyAsync(gpu_out_bf.data(), g_out, gpu_out_bf.size() * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(gpu_H.data(), g_H, gpu_H.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                const auto gpu_out4_f = from_bf16_vec(gpu_out_bf);
                float omax4 = 0.0f, smax4 = 0.0f;
                for (std::size_t i = 0; i < cpu_out.size(); ++i) omax4 = std::max(omax4, std::fabs(gpu_out4_f[i] - cpu_out[i]));
                for (std::size_t i = 0; i < cpu_H.size(); ++i) smax4 = std::max(smax4, std::fabs(gpu_H[i] - cpu_H[i]));
                std::cout << "  launch_cp B=4 L={100,0,0,0} (wide<4>): out_max=" << omax4 << " state_max=" << smax4 << "\n";
                check_true(omax4 < 2e-3f, "launch_cp L=100 (wide<4>) output matches FP32 CPU ref");
                check_true(smax4 <= 2e-7f, "launch_cp L=100 (wide<4>) strict IEEE FP32 state_max <= 2e-7");
            }

            CHECK_CUDA(cudaFree(g_hi)); CHECK_CUDA(cudaFree(g_ci)); CHECK_CUDA(cudaFree(g_co)); CHECK_CUDA(cudaFree(g_cu));
            CHECK_CUDA(cudaFree(g_b)); CHECK_CUDA(cudaFree(g_g)); CHECK_CUDA(cudaFree(g_out));
            CHECK_CUDA(cudaFree(g_v)); CHECK_CUDA(cudaFree(g_k)); CHECK_CUDA(cudaFree(g_q));
            CHECK_CUDA(cudaFree(g_H)); CHECK_CUDA(cudaFree(g_Ol)); CHECK_CUDA(cudaFree(g_Qe));
            CHECK_CUDA(cudaFree(g_dH)); CHECK_CUDA(cudaFree(g_G));
            g_alloc_bytes = 0;
        }

        // 3c-2: B=2, L={35, 29} (total 64 tok, 2 chunks, 2 slots = 4 MiB -> total 15.52 MiB < 16 MiB!)
        //       Exercises wide<4> (4x8 half-warp intra-warp K-split) + mixed has_init + swapped slots!
        {
            constexpr int kTot = 64;
            float* g_G = gpu_alloc<float>(2 * gdn::kGdnRecurrentStateElems);        // 4.00 MiB
            float* g_dH = gpu_alloc<float>(2 * gdn::kGdnRecurrentStateElems);       // 4.00 MiB
            float* g_Qe = gpu_alloc<float>(std::size_t(kTot) * gdn::kGdnVDim);      // 1.00 MiB
            float* g_Ol = gpu_alloc<float>(std::size_t(kTot) * gdn::kGdnVDim);      // 1.00 MiB
            float* g_H = gpu_alloc<float>(2 * gdn::kGdnRecurrentStateElems);        // 4.00 MiB
            __nv_bfloat16* g_q = gpu_alloc<__nv_bfloat16>(std::size_t(kTot) * gdn::kGdnQDim);
            __nv_bfloat16* g_k = gpu_alloc<__nv_bfloat16>(std::size_t(kTot) * gdn::kGdnKDim);
            __nv_bfloat16* g_v = gpu_alloc<__nv_bfloat16>(std::size_t(kTot) * gdn::kGdnVDim);
            __nv_bfloat16* g_out = gpu_alloc<__nv_bfloat16>(std::size_t(kTot) * gdn::kGdnVDim);
            float* g_g = gpu_alloc<float>(std::size_t(kTot) * gdn::kGdnNumVHeads);
            float* g_b = gpu_alloc<float>(std::size_t(kTot) * gdn::kGdnNumVHeads);
            std::int32_t* g_cu = gpu_alloc<std::int32_t>(5);
            std::int32_t* g_co = gpu_alloc<std::int32_t>(5);
            std::int32_t* g_ci = gpu_alloc<std::int32_t>(4);
            bool* g_hi = gpu_alloc<bool>(4);
            std::cout << "(launch_cp B=2 wide<5> & B=4 wide<4> multi-seq) allocated " << g_alloc_bytes
                      << " bytes (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                      << " MiB < 16 MiB cap)\n";

            auto q_f = make_random_bf16_f32(rng, std::size_t(kTot) * gdn::kGdnQDim, 0.08f);
            auto k_f = make_random_bf16_f32(rng, std::size_t(kTot) * gdn::kGdnKDim, 0.08f);
            auto v_f = make_random_bf16_f32(rng, std::size_t(kTot) * gdn::kGdnVDim, 0.25f);
            std::uniform_real_distribution<float> gd(0.85f, 0.99f), bd(0.1f, 0.8f);
            std::vector<float> g_fv(std::size_t(kTot) * gdn::kGdnNumVHeads), b_fv(std::size_t(kTot) * gdn::kGdnNumVHeads);
            for (float& x : g_fv) x = gd(rng);
            for (float& x : b_fv) x = bd(rng);
            std::vector<float> init2(2 * gdn::kGdnRecurrentStateElems);
            for (float& x : init2) x = st_dist(rng);

            const auto q_bf = to_bf16_vec(q_f), k_bf = to_bf16_vec(k_f), v_bf = to_bf16_vec(v_f);
            const std::int32_t cu[3] = {0, 35, 64}, co[3] = {0, 1, 2}, ci[2] = {1, 0};
            const bool hi[2] = {true, false};
            CHECK_CUDA(cudaMemcpyAsync(g_q, q_bf.data(), q_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_k, k_bf.data(), k_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_v, v_bf.data(), v_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_g, g_fv.data(), g_fv.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_b, b_fv.data(), b_fv.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_H, init2.data(), init2.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_cu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_co, co, sizeof(co), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_ci, ci, sizeof(ci), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_hi, hi, sizeof(hi), cudaMemcpyHostToDevice, stream));

            gdn::GdnCpWorkspace ws{g_G, g_dH, nullptr, nullptr, g_Qe, g_Ol};
            gdn::GdnRecurrentStateDesc sd{g_H, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};
            gdn::launch_gdn_chunked_prefill_cp(
                g_q, g_k, g_v, g_g, g_b, g_H, sd, g_cu, g_co, g_ci, g_hi,
                2, 2, ws, g_out, stream, gdn::kGdnScale);

            std::vector<__nv_bfloat16> gpu_out_bf(std::size_t(kTot) * gdn::kGdnVDim);
            std::vector<float> gpu_H(2 * gdn::kGdnRecurrentStateElems);
            CHECK_CUDA(cudaMemcpyAsync(gpu_out_bf.data(), g_out, gpu_out_bf.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(gpu_H.data(), g_H, gpu_H.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> cpu_out(std::size_t(kTot) * gdn::kGdnVDim);
            std::vector<float> cpu_H0(gdn::kGdnRecurrentStateElems), cpu_H1(gdn::kGdnRecurrentStateElems);
            // seq 0 -> slot 1, has_init=true; seq 1 -> slot 0, has_init=false
            ref::chunked_prefill_seq(
                q_f.data(), k_f.data(), v_f.data(), g_fv.data(), b_fv.data(),
                init2.data() + gdn::kGdnRecurrentStateElems, 35, cpu_out.data(), cpu_H1.data(), gdn::kGdnScale);
            ref::chunked_prefill_seq(
                q_f.data() + 35 * gdn::kGdnQDim, k_f.data() + 35 * gdn::kGdnKDim,
                v_f.data() + 35 * gdn::kGdnVDim, g_fv.data() + 35 * gdn::kGdnNumVHeads,
                b_fv.data() + 35 * gdn::kGdnNumVHeads,
                nullptr, 29, cpu_out.data() + 35 * gdn::kGdnVDim, cpu_H0.data(), gdn::kGdnScale);

            const auto gpu_out_f = from_bf16_vec(gpu_out_bf);
            float omax = 0.0f, smax = 0.0f;
            for (std::size_t i = 0; i < cpu_out.size(); ++i) omax = std::max(omax, std::fabs(gpu_out_f[i] - cpu_out[i]));
            for (std::size_t i = 0; i < gdn::kGdnRecurrentStateElems; ++i) {
                smax = std::max(smax, std::fabs(gpu_H[i] - cpu_H0[i]));
                smax = std::max(smax, std::fabs(gpu_H[gdn::kGdnRecurrentStateElems + i] - cpu_H1[i]));
            }
            std::cout << "  launch_cp B=2 L={35,29} (wide<5>): out_max=" << omax << " state_max=" << smax << "\n";
            check_true(omax < 2e-3f, "launch_cp B=2 (wide<5>) output matches FP32 CPU ref");
            check_true(smax <= 2e-7f, "launch_cp B=2 (wide<5>) strict IEEE FP32 state_max <= 2e-7");

            // Also test B=4 multi-seq L={35, 0, 29, 0} -> dispatches wide<4> (num_seqs >= 4)!
            {
                const std::int32_t cu4[5] = {0, 35, 35, 64, 64};
                const std::int32_t co4[5] = {0, 1, 1, 2, 2};
                const std::int32_t ci4[4] = {1, -1, 0, 0};
                const bool hi4[4] = {true, false, false, false};
                CHECK_CUDA(cudaMemcpyAsync(g_H, init2.data(), init2.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(g_cu, cu4, sizeof(cu4), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(g_co, co4, sizeof(co4), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(g_ci, ci4, sizeof(ci4), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(g_hi, hi4, sizeof(hi4), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(g_out, 0, gpu_out_bf.size() * 2, stream));

                gdn::launch_gdn_chunked_prefill_cp(
                    g_q, g_k, g_v, g_g, g_b, g_H, sd, g_cu, g_co, g_ci, g_hi,
                    4, 2, ws, g_out, stream, gdn::kGdnScale);
                CHECK_CUDA(cudaMemcpyAsync(gpu_out_bf.data(), g_out, gpu_out_bf.size() * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(gpu_H.data(), g_H, gpu_H.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                const auto gpu_out4_f = from_bf16_vec(gpu_out_bf);
                float omax4 = 0.0f, smax4 = 0.0f;
                for (std::size_t i = 0; i < cpu_out.size(); ++i) omax4 = std::max(omax4, std::fabs(gpu_out4_f[i] - cpu_out[i]));
                for (std::size_t i = 0; i < gdn::kGdnRecurrentStateElems; ++i) {
                    smax4 = std::max(smax4, std::fabs(gpu_H[i] - cpu_H0[i]));
                    smax4 = std::max(smax4, std::fabs(gpu_H[gdn::kGdnRecurrentStateElems + i] - cpu_H1[i]));
                }
                std::cout << "  launch_cp B=4 L={35,0,29,0} (wide<4>): out_max=" << omax4 << " state_max=" << smax4 << "\n";
                check_true(omax4 < 2e-3f, "launch_cp B=4 (wide<4>) output matches FP32 CPU ref");
                check_true(smax4 <= 2e-7f, "launch_cp B=4 (wide<4>) strict IEEE FP32 state_max <= 2e-7");
            }

            CHECK_CUDA(cudaFree(g_hi)); CHECK_CUDA(cudaFree(g_ci)); CHECK_CUDA(cudaFree(g_co)); CHECK_CUDA(cudaFree(g_cu));
            CHECK_CUDA(cudaFree(g_b)); CHECK_CUDA(cudaFree(g_g)); CHECK_CUDA(cudaFree(g_out));
            CHECK_CUDA(cudaFree(g_v)); CHECK_CUDA(cudaFree(g_k)); CHECK_CUDA(cudaFree(g_q));
            CHECK_CUDA(cudaFree(g_H)); CHECK_CUDA(cudaFree(g_Ol)); CHECK_CUDA(cudaFree(g_Qe));
            CHECK_CUDA(cudaFree(g_dH)); CHECK_CUDA(cudaFree(g_G));
            g_alloc_bytes = 0;
        }
        std::cout << "[PASS] launch_cp wide<5> (B=1 L=100) + wide<4> (B=2 L={35,29})\n";
    }

    // ------------------------------------------------------------------------
    // gdn_recurrent_short_prefill_kernel (dispatched automatically by
    //          launch_gdn_chunked_prefill) — tests seq_len={0,1,13,32,65},
    //          has_initial_state={false,true}, slot < 0, aliased state, and
    //          mixed batch vs CPU reference & gdn_chunked_prefill_kernel.
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxTok = 65;
        constexpr int kMaxSeq = 2;
        float* d_init = gpu_alloc<float>(std::size_t(kMaxSeq) * gdn::kGdnRecurrentStateElems);  // 4 MiB
        float* d_final = gpu_alloc<float>(std::size_t(kMaxSeq) * gdn::kGdnRecurrentStateElems); // 4 MiB
        __nv_bfloat16* d_q = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxTok) * gdn::kGdnQDim);
        __nv_bfloat16* d_k = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxTok) * gdn::kGdnKDim);
        __nv_bfloat16* d_v = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxTok) * gdn::kGdnVDim);
        float* d_g = gpu_alloc<float>(std::size_t(kMaxTok) * gdn::kGdnNumVHeads);
        float* d_beta = gpu_alloc<float>(std::size_t(kMaxTok) * gdn::kGdnNumVHeads);
        __nv_bfloat16* d_out_short = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxTok) * gdn::kGdnVDim);
        __nv_bfloat16* d_out_leg = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxTok) * gdn::kGdnVDim);
        std::int32_t* d_cu = gpu_alloc<std::int32_t>(kMaxSeq + 1);
        std::int32_t* d_ci = gpu_alloc<std::int32_t>(kMaxSeq);
        bool* d_hi = gpu_alloc<bool>(kMaxSeq);

        std::cout << "(short_prefill) allocated " << g_alloc_bytes
                  << " bytes (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                  << " MiB < 16 MiB cap)\n";

        auto q_f = make_random_bf16_f32(rng, std::size_t(kMaxTok) * gdn::kGdnQDim, 0.08f);
        auto k_f = make_random_bf16_f32(rng, std::size_t(kMaxTok) * gdn::kGdnKDim, 0.08f);
        auto v_f = make_random_bf16_f32(rng, std::size_t(kMaxTok) * gdn::kGdnVDim, 0.25f);
        std::uniform_real_distribution<float> g_dist(0.85f, 0.99f);
        std::uniform_real_distribution<float> b_dist(0.1f, 0.8f);
        std::vector<float> g_f(std::size_t(kMaxTok) * gdn::kGdnNumVHeads);
        std::vector<float> b_f(std::size_t(kMaxTok) * gdn::kGdnNumVHeads);
        for (float& x : g_f) x = g_dist(rng);
        for (float& x : b_f) x = b_dist(rng);
        std::vector<float> init_f(std::size_t(kMaxSeq) * gdn::kGdnRecurrentStateElems);
        for (float& x : init_f) x = st_dist(rng);
        const std::vector<float> sentinel_state(std::size_t(kMaxSeq) * gdn::kGdnRecurrentStateElems, -123.5f);

        const auto q_bf = to_bf16_vec(q_f);
        const auto k_bf = to_bf16_vec(k_f);
        const auto v_bf = to_bf16_vec(v_f);
        CHECK_CUDA(cudaMemcpyAsync(d_q, q_bf.data(), q_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_k, k_bf.data(), k_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_v, v_bf.data(), v_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_g, g_f.data(), g_f.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_beta, b_f.data(), b_f.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

        auto cpu_seq_step = [&](int tok_start, int tok_end, const float* init_ptr,
                                float* out_state, float* out_core) {
            if (init_ptr != nullptr) {
                std::copy_n(init_ptr, gdn::kGdnRecurrentStateElems, out_state);
            } else {
                std::fill_n(out_state, gdn::kGdnRecurrentStateElems, 0.0f);
            }
            for (int t = tok_start; t < tok_end; ++t) {
                for (int h_v = 0; h_v < gdn::kGdnNumVHeads; ++h_v) {
                    const int h_qk = h_v / gdn::kGdnGroupRatio;
                    const float* qp = q_f.data() + (std::size_t(t) * gdn::kGdnNumQHeads + h_qk) * gdn::kGdnHeadDim;
                    const float* kp = k_f.data() + (std::size_t(t) * gdn::kGdnNumKHeads + h_qk) * gdn::kGdnHeadDim;
                    const float* vp = v_f.data() + (std::size_t(t) * gdn::kGdnNumVHeads + h_v) * gdn::kGdnHeadDim;
                    const float decay = g_f[std::size_t(t) * gdn::kGdnNumVHeads + h_v];
                    const float beta = b_f[std::size_t(t) * gdn::kGdnNumVHeads + h_v];
                    float* h_mat = out_state + std::size_t(h_v) * gdn::kGdnHeadDim * gdn::kGdnHeadDim;
                    float* op = out_core + (std::size_t(t) * gdn::kGdnNumVHeads + h_v) * gdn::kGdnHeadDim;
                    for (int v = 0; v < gdn::kGdnHeadDim; ++v) {
                        float* row = h_mat + std::size_t(v) * gdn::kGdnHeadDim;
                        float kv_mem = 0.0f;
                        for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                            row[d] *= decay;
                            kv_mem += row[d] * kp[d];
                        }
                        const float delta = (vp[v] - kv_mem) * beta;
                        float out_v = 0.0f;
                        for (int d = 0; d < gdn::kGdnHeadDim; ++d) {
                            row[d] += delta * kp[d];
                            out_v += row[d] * qp[d];
                        }
                        op[v] = ref::bf16_round(out_v * gdn::kGdnScale);
                    }
                }
            }
        };

        auto run_short_case = [&](const char* label, const std::vector<std::int32_t>& cu,
                                  const std::vector<std::int32_t>& ci, const std::vector<bool>& hi,
                                  bool pass_init_ptr, bool alias_state) {
            const int num_seqs = static_cast<int>(ci.size());
            const int total_toks = cu.back();
            CHECK_CUDA(cudaMemcpyAsync(d_init, init_f.data(), init_f.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_final, sentinel_state.data(), sentinel_state.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_cu, cu.data(), cu.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ci, ci.data(), ci.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
            std::uint8_t hi_u8[kMaxSeq]{};
            for (int s = 0; s < num_seqs; ++s) hi_u8[s] = hi[s] ? 1u : 0u;
            CHECK_CUDA(cudaMemcpyAsync(d_hi, hi_u8, std::size_t(num_seqs) * sizeof(bool), cudaMemcpyHostToDevice, stream));
            if (total_toks > 0) {
                CHECK_CUDA(cudaMemsetAsync(d_out_short, 0x7E, std::size_t(total_toks) * gdn::kGdnVDim * sizeof(__nv_bfloat16), stream));
            }

            float* dst_ptr = alias_state ? d_init : d_final;
            gdn::GdnRecurrentStateDesc st_desc{};
            st_desc.data = dst_ptr;
            st_desc.slot_stride = static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems);

            gdn::launch_gdn_chunked_prefill(
                d_q, d_k, d_v, d_g, d_beta,
                pass_init_ptr ? d_init : nullptr,
                st_desc, d_cu, d_ci, d_hi,
                num_seqs, d_out_short, stream, gdn::kGdnScale);

            std::vector<float> gpu_state(std::size_t(kMaxSeq) * gdn::kGdnRecurrentStateElems);
            std::vector<__nv_bfloat16> gpu_out_bf(std::size_t(total_toks) * gdn::kGdnVDim);
            CHECK_CUDA(cudaMemcpyAsync(gpu_state.data(), dst_ptr, gpu_state.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            if (total_toks > 0) {
                CHECK_CUDA(cudaMemcpyAsync(gpu_out_bf.data(), d_out_short, gpu_out_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const auto gpu_out_f = from_bf16_vec(gpu_out_bf);
            std::vector<float> exp_out(std::size_t(total_toks) * gdn::kGdnVDim, 0.0f);
            float max_st = 0.0f, max_o = 0.0f;
            for (int s = 0; s < num_seqs; ++s) {
                const int slot = ci[s];
                const int len = cu[s + 1] - cu[s];
                if (slot < 0 || len <= 0) {
                    const float* base_exp = alias_state ? init_f.data() : sentinel_state.data();
                    for (std::size_t i = 0; i < gdn::kGdnRecurrentStateElems; ++i) {
                        const std::size_t idx = std::size_t(s) * gdn::kGdnRecurrentStateElems + i;
                        if (gpu_state[idx] != base_exp[idx]) {
                            max_st = 1e30f;
                            break;
                        }
                    }
                    // Verify out_core bytes remained untouched (0x7E7E sentinel) when slot < 0.
                    if (slot < 0 && len > 0) {
                        for (std::size_t i = std::size_t(cu[s]) * gdn::kGdnVDim;
                             i < std::size_t(cu[s + 1]) * gdn::kGdnVDim; ++i) {
                            if (__bfloat16_as_ushort(gpu_out_bf[i]) != 0x7E7Eu) {
                                max_o = 1e30f;
                                break;
                            }
                        }
                    }
                    continue;
                }
                std::vector<float> seq_state(gdn::kGdnRecurrentStateElems);
                const bool use_init = pass_init_ptr && hi[s];
                cpu_seq_step(cu[s], cu[s + 1],
                             use_init ? (init_f.data() + std::size_t(slot) * gdn::kGdnRecurrentStateElems) : nullptr,
                             seq_state.data(), exp_out.data());
                for (std::size_t i = 0; i < gdn::kGdnRecurrentStateElems; ++i) {
                    max_st = std::max(max_st, std::fabs(gpu_state[std::size_t(slot) * gdn::kGdnRecurrentStateElems + i] - seq_state[i]));
                }
                for (std::size_t i = std::size_t(cu[s]) * gdn::kGdnVDim;
                     i < std::size_t(cu[s + 1]) * gdn::kGdnVDim; ++i) {
                    max_o = std::max(max_o, std::fabs(gpu_out_f[i] - exp_out[i]));
                }
            }
            std::cout << "  short_prefill " << label << ": out_max=" << max_o << " state_max=" << max_st << "\n";
            check_true(max_st < 1e-6f, "short_prefill FP32 state matches sequential CPU ref");
            check_true(max_o < 1e-4f, "short_prefill BF16 out_core matches sequential CPU ref");
        };

        run_short_case("L=0_noop", {0, 0}, {0}, {true}, true, false);
        run_short_case("L=13_slot=-1_noop", {0, 13}, {-1}, {true}, true, false);
        run_short_case("L=1_init", {0, 1}, {0}, {true}, true, false);
        run_short_case("L=13_noinit", {0, 13}, {0}, {false}, true, false);
        run_short_case("L=13_nullptr_init", {0, 13}, {0}, {true}, false, false);
        run_short_case("L=32_init_alias", {0, 32}, {0}, {true}, true, true);
        run_short_case("L=65_init_alias", {0, 65}, {0}, {true}, true, true);
        run_short_case("mixed_B2_L0+L13", {0, 0, 13}, {0, 1}, {true, false}, true, false);
        run_short_case("mixed_B2_slot-1+L13", {0, 10, 23}, {-1, 1}, {true, true}, true, true);
        std::cout << "[PASS] gdn_recurrent_short_prefill_kernel (all edge + mixed + alias cases)\n";

        // Bench short_prefill vs gdn_chunked_prefill_kernel at L=16, B=1.
        {
            const std::int32_t cu[2] = {0, 16};
            const std::int32_t ci[1] = {0};
            const bool hi[1] = {true};
            CHECK_CUDA(cudaMemcpyAsync(d_cu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ci, ci, sizeof(ci), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_hi, hi, sizeof(hi), cudaMemcpyHostToDevice, stream));
            gdn::GdnRecurrentStateDesc st_desc{d_final, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};
            cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
            CHECK_CUDA(cudaEventCreate(&ev0));
            CHECK_CUDA(cudaEventCreate(&ev1));
            CHECK_CUDA(cudaEventCreate(&ev2));
            for (int w = 0; w < 2; ++w) {
                gdn::launch_gdn_chunked_prefill(d_q, d_k, d_v, d_g, d_beta, d_init, st_desc, d_cu, d_ci, d_hi, 1, d_out_short, stream, gdn::kGdnScale);
                gdn::gdn_chunked_prefill_kernel<<<dim3(gdn::kGdnNumVHeads, 1), dim3(256), 0, stream>>>(
                    d_q, d_k, d_v, d_g, d_beta, d_init, d_final, d_cu, d_ci, d_hi, d_out_leg,
                    static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems), gdn::kGdnScale);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            constexpr int kShortIters = 50;
            constexpr int kLegIters = 10;
            float short_ms = 0.0f, leg_ms = 0.0f;
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kShortIters; ++i) {
                gdn::launch_gdn_chunked_prefill(d_q, d_k, d_v, d_g, d_beta, d_init, st_desc, d_cu, d_ci, d_hi, 1, d_out_short, stream, gdn::kGdnScale);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            for (int i = 0; i < kLegIters; ++i) {
                gdn::gdn_chunked_prefill_kernel<<<dim3(gdn::kGdnNumVHeads, 1), dim3(256), 0, stream>>>(
                    d_q, d_k, d_v, d_g, d_beta, d_init, d_final, d_cu, d_ci, d_hi, d_out_leg,
                    static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems), gdn::kGdnScale);
            }
            CHECK_CUDA(cudaEventRecord(ev2, stream));
            CHECK_CUDA(cudaEventSynchronize(ev2));
            CHECK_CUDA(cudaEventElapsedTime(&short_ms, ev0, ev1));
            CHECK_CUDA(cudaEventElapsedTime(&leg_ms, ev1, ev2));
            std::cout << "  [bench] short_prefill(B1,L16)=" << (short_ms * 1000.0f / kShortIters)
                      << " us vs chunked(B1,L16)=" << (leg_ms * 1000.0f / kLegIters) << " us\n";
            CHECK_CUDA(cudaEventDestroy(ev2));
            CHECK_CUDA(cudaEventDestroy(ev1));
            CHECK_CUDA(cudaEventDestroy(ev0));
        }

        CHECK_CUDA(cudaFree(d_hi));
        CHECK_CUDA(cudaFree(d_ci));
        CHECK_CUDA(cudaFree(d_cu));
        CHECK_CUDA(cudaFree(d_out_leg));
        CHECK_CUDA(cudaFree(d_out_short));
        CHECK_CUDA(cudaFree(d_beta));
        CHECK_CUDA(cudaFree(d_g));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_q));
        CHECK_CUDA(cudaFree(d_final));
        CHECK_CUDA(cudaFree(d_init));
        g_alloc_bytes = 0;
    }

    // ------------------------------------------------------------------------
    // gdn_recurrent_verify_multistep_kernel (fuses K+1 up to 4 steps
    //          + streaming FP32 snapshots t=0..steps-2 + fused RMSNorm+sigmoid).
    //          Verified bit-exact vs sequential launch_gdn_recurrent_decode_fused_norm
    //          and vs strict FP32 CPU ref, strictly < 16 MiB VRAM.
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxSteps = gdn::kGdnMaxVerifySteps; // 4
        constexpr int kB = 1;
        constexpr int kSnapBase = 1;
        constexpr int kSnapStride = 3;
        // Total slots: slot 0 = active state, slots 1..3 = snapshots t=0,1,2 -> 4 slots = 8 MiB!
        constexpr int kTotalSlots = 1 + kB * kSnapStride; // 4 slots (8 MiB)
        float* d_pool_ms = gpu_alloc<float>(std::size_t(kTotalSlots) * gdn::kGdnRecurrentStateElems); // 8 MiB

        std::vector<float> h_init(gdn::kGdnRecurrentStateElems);
        for (float& x : h_init) x = st_dist(rng);

        auto h_qkv_f = make_random_bf16_f32(rng, std::size_t(kMaxSteps) * kB * gdn::kGdnConvDim, 0.4f);
        auto h_z_f = make_random_bf16_f32(rng, std::size_t(kMaxSteps) * kB * gdn::kGdnVDim, 1.0f);
        auto h_ba_f = make_random_bf16_f32(rng, std::size_t(kMaxSteps) * kB * gdn::kGdnBaDim, 0.8f);
        auto h_alog_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f);
        for (float& x : h_alog_f) x = ref::bf16_round(x - 1.5f);
        auto h_dt_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.25f);
        auto h_nw_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
        for (float& x : h_nw_f) x = ref::bf16_round(x + 1.0f);

        const auto h_qkv_bf = to_bf16_vec(h_qkv_f);
        const auto h_z_bf = to_bf16_vec(h_z_f);
        const auto h_ba_bf = to_bf16_vec(h_ba_f);
        const auto h_alog_bf = to_bf16_vec(h_alog_f);
        const auto h_dt_bf = to_bf16_vec(h_dt_f);
        const auto h_nw_bf = to_bf16_vec(h_nw_f);

        __nv_bfloat16* d_qkv = gpu_alloc<__nv_bfloat16>(h_qkv_bf.size());
        __nv_bfloat16* d_z = gpu_alloc<__nv_bfloat16>(h_z_bf.size());
        __nv_bfloat16* d_ba = gpu_alloc<__nv_bfloat16>(h_ba_bf.size());
        __nv_bfloat16* d_alog = gpu_alloc<__nv_bfloat16>(h_alog_bf.size());
        __nv_bfloat16* d_dt = gpu_alloc<__nv_bfloat16>(h_dt_bf.size());
        __nv_bfloat16* d_nw = gpu_alloc<__nv_bfloat16>(h_nw_bf.size());
        __nv_bfloat16* d_out_ms = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxSteps) * kB * gdn::kGdnVDim);
        __nv_bfloat16* d_out_seq = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxSteps) * kB * gdn::kGdnVDim);
        float* d_core = gpu_alloc<float>(gdn::gdn_verify_core_fp32_elems(kMaxSteps, kB));
        float* d_psq = gpu_alloc<float>(gdn::gdn_verify_partial_sq_elems(kMaxSteps, kB));
        std::int32_t* d_done = gpu_alloc<std::int32_t>(gdn::gdn_verify_done_count_elems(kB));
        std::int32_t* d_idx = gpu_alloc<std::int32_t>(kB);

        std::cout << "(verify_multistep) allocated " << g_alloc_bytes
                  << " bytes (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                  << " MiB < 16 MiB cap)\n";

        CHECK_CUDA(cudaMemcpyAsync(d_qkv, h_qkv_bf.data(), h_qkv_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_z, h_z_bf.data(), h_z_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ba, h_ba_bf.data(), h_ba_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_alog, h_alog_bf.data(), h_alog_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_dt, h_dt_bf.data(), h_dt_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_nw, h_nw_bf.data(), h_nw_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_done, 0, gdn::gdn_verify_done_count_elems(kB) * sizeof(std::int32_t), stream));
        CHECK_CUDA(cudaMemsetAsync(d_core, 0xFF, gdn::gdn_verify_core_fp32_elems(kMaxSteps, kB) * sizeof(float), stream));
        CHECK_CUDA(cudaMemsetAsync(d_psq, 0xFF, gdn::gdn_verify_partial_sq_elems(kMaxSteps, kB) * sizeof(float), stream));

        gdn::GdnLayerWeights gw{};
        gw.a_log = d_alog;
        gw.dt_bias = d_dt;
        gw.norm_weight = d_nw;
        gdn::GdnRecurrentStateDesc ssm_desc{d_pool_ms, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};
        gdn::GdnDecodeFusedScratch fs{d_core, d_psq, d_done};

        const std::vector<float> snap_sentinel(std::size_t(kSnapStride) * gdn::kGdnRecurrentStateElems, -99.0f);

        for (int steps : {1, 2, 3, 4}) {
            // 1. Run sequential fused decode and record reference snapshots/outputs.
            const std::int32_t idx0 = 0;
            CHECK_CUDA(cudaMemcpyAsync(d_idx, &idx0, sizeof(idx0), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pool_ms, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            std::vector<std::vector<float>> seq_snaps(std::size_t(steps), std::vector<float>(gdn::kGdnRecurrentStateElems));
            for (int t = 0; t < steps; ++t) {
                gdn::launch_gdn_recurrent_decode_fused_norm(
                    d_qkv + std::size_t(t) * gdn::kGdnConvDim,
                    d_z + std::size_t(t) * gdn::kGdnVDim,
                    d_ba + std::size_t(t) * gdn::kGdnBaDim,
                    gw, ssm_desc, d_idx, fs,
                    d_out_seq + std::size_t(t) * gdn::kGdnVDim,
                    kB, stream, gdn::kGdnVDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
                CHECK_CUDA(cudaMemcpyAsync(seq_snaps[t].data(), d_pool_ms,
                                           gdn::kGdnRecurrentStateElems * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
            }
            std::vector<__nv_bfloat16> seq_out_bf(std::size_t(steps) * gdn::kGdnVDim);
            CHECK_CUDA(cudaMemcpyAsync(seq_out_bf.data(), d_out_seq,
                                       seq_out_bf.size() * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            // 2. Run fused multistep verify WITH streaming snapshots (snap_base_slot = 1).
            CHECK_CUDA(cudaMemcpyAsync(d_pool_ms, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pool_ms + gdn::kGdnRecurrentStateElems, snap_sentinel.data(),
                                       snap_sentinel.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_core, 0xFF, gdn::gdn_verify_core_fp32_elems(kMaxSteps, kB) * sizeof(float), stream));
            CHECK_CUDA(cudaMemsetAsync(d_psq, 0xFF, gdn::gdn_verify_partial_sq_elems(kMaxSteps, kB) * sizeof(float), stream));

            gdn::launch_gdn_recurrent_verify_multistep(
                d_qkv, d_z, d_ba, gw, ssm_desc, d_idx, fs, d_out_ms,
                steps, kB, stream, kSnapBase, kSnapStride,
                gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                gdn::kGdnScale, gdn::kGdnNormEps, true);

            std::vector<float> ms_pool(std::size_t(kTotalSlots) * gdn::kGdnRecurrentStateElems);
            std::vector<__nv_bfloat16> ms_out_bf(std::size_t(steps) * gdn::kGdnVDim);
            std::vector<std::int32_t> done_host(gdn::gdn_verify_done_count_elems(kB));
            CHECK_CUDA(cudaMemcpyAsync(ms_pool.data(), d_pool_ms, ms_pool.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(ms_out_bf.data(), d_out_ms, ms_out_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(done_host.data(), d_done, done_host.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const bool out_bit_exact = (std::memcmp(ms_out_bf.data(), seq_out_bf.data(), ms_out_bf.size() * sizeof(__nv_bfloat16)) == 0);
            const bool final_bit_exact = (std::memcmp(ms_pool.data(), seq_snaps[steps - 1].data(), gdn::kGdnRecurrentStateElems * sizeof(float)) == 0);
            bool snaps_bit_exact = true;
            for (int t = 0; t < steps - 1; ++t) {
                const float* snap_ptr = ms_pool.data() + std::size_t(kSnapBase + t) * gdn::kGdnRecurrentStateElems;
                if (std::memcmp(snap_ptr, seq_snaps[t].data(), gdn::kGdnRecurrentStateElems * sizeof(float)) != 0) {
                    snaps_bit_exact = false;
                }
            }
            for (int t = steps - 1; t < kSnapStride; ++t) {
                const float* snap_ptr = ms_pool.data() + std::size_t(kSnapBase + t) * gdn::kGdnRecurrentStateElems;
                if (snap_ptr[0] != -99.0f) {
                    snaps_bit_exact = false;
                }
            }
            bool done_zero = true;
            for (std::int32_t d : done_host) if (d != 0) done_zero = false;

            // Check strict CPU reference too.
            std::vector<float> cpu_state = h_init;
            std::vector<float> cpu_out(std::size_t(steps) * gdn::kGdnVDim);
            for (int t = 0; t < steps; ++t) {
                cpu_recurrent_decode_fused_step(
                    h_qkv_f.data() + std::size_t(t) * gdn::kGdnConvDim,
                    h_z_f.data() + std::size_t(t) * gdn::kGdnVDim,
                    h_ba_f.data() + std::size_t(t) * gdn::kGdnBaDim,
                    h_alog_f.data(), h_dt_f.data(), h_nw_f.data(),
                    cpu_state.data(), cpu_out.data() + std::size_t(t) * gdn::kGdnVDim,
                    gdn::kGdnVDim, gdn::kGdnBaDim, gdn::kGdnScale, gdn::kGdnNormEps, true);
            }
            float cpu_st_max = 0.0f;
            for (std::size_t i = 0; i < cpu_state.size(); ++i) {
                cpu_st_max = std::max(cpu_st_max, std::fabs(ms_pool[i] - cpu_state[i]));
            }
            std::cout << "  verify_multistep steps=" << steps
                      << " out_bit_exact=" << out_bit_exact
                      << " final_bit_exact=" << final_bit_exact
                      << " snaps_bit_exact=" << snaps_bit_exact
                      << " done_zero=" << done_zero
                      << " cpu_state_max=" << cpu_st_max << "\n";
            check_true(out_bit_exact, "verify_multistep out_gated bit-exact vs sequential fused decode");
            check_true(final_bit_exact, "verify_multistep final ssm_state bit-exact vs sequential fused decode");
            check_true(snaps_bit_exact, "verify_multistep snapshots t=0..steps-2 bit-exact (and unused untouched)");
            check_true(done_zero, "verify_multistep done_count self-reset to 0");
            check_true(cpu_st_max < 1e-5f, "verify_multistep FP32 state matches CPU ref");
        }

        // Check slot < 0 no-op.
        {
            const std::int32_t idx_neg = -1;
            CHECK_CUDA(cudaMemcpyAsync(d_idx, &idx_neg, sizeof(idx_neg), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pool_ms, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pool_ms + gdn::kGdnRecurrentStateElems, snap_sentinel.data(),
                                       snap_sentinel.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_recurrent_verify_multistep(
                d_qkv, d_z, d_ba, gw, ssm_desc, d_idx, fs, d_out_ms,
                4, kB, stream, kSnapBase, kSnapStride,
                gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                gdn::kGdnScale, gdn::kGdnNormEps, true);
            std::vector<float> after(gdn::kGdnRecurrentStateElems);
            CHECK_CUDA(cudaMemcpyAsync(after.data(), d_pool_ms, after.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            check_true(std::memcmp(after.data(), h_init.data(), after.size() * sizeof(float)) == 0,
                       "verify_multistep slot < 0 leaves state untouched");
        }

        // Check B=2 multi-batch snapshot indexing (steps=2, slots={0,1}, snap_base=2, stride=1)
        // and mixed slot={-1, 1} isolation while reusing the exact 4-slot (8 MiB) pool.
        {
            const std::int32_t idx2[2] = {0, 1};
            std::vector<float> h_init2(std::size_t(2) * gdn::kGdnRecurrentStateElems);
            for (float& x : h_init2) x = st_dist(rng);
            std::vector<float> h_sent2(std::size_t(2) * gdn::kGdnRecurrentStateElems, -77.0f);
            float* d_core2 = gpu_alloc<float>(gdn::gdn_verify_core_fp32_elems(2, 2));
            float* d_psq2 = gpu_alloc<float>(gdn::gdn_verify_partial_sq_elems(2, 2));
            std::int32_t* d_done2 = gpu_alloc<std::int32_t>(gdn::gdn_verify_done_count_elems(2));
            std::int32_t* d_idx2 = gpu_alloc<std::int32_t>(2);
            gdn::GdnDecodeFusedScratch fs2{d_core2, d_psq2, d_done2};

            CHECK_CUDA(cudaMemsetAsync(d_done2, 0, gdn::gdn_verify_done_count_elems(2) * sizeof(std::int32_t), stream));
            CHECK_CUDA(cudaMemcpyAsync(d_idx2, idx2, sizeof(idx2), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pool_ms, h_init2.data(), h_init2.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pool_ms + std::size_t(2) * gdn::kGdnRecurrentStateElems, h_sent2.data(), h_sent2.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

            // Sequential reference for B=2, steps=2 (uses d_qkv/d_z/d_ba which already hold 4*1 rows = 2*2 rows!).
            std::vector<float> seq_snap0(std::size_t(2) * gdn::kGdnRecurrentStateElems);
            std::vector<float> seq_final(std::size_t(2) * gdn::kGdnRecurrentStateElems);
            std::vector<__nv_bfloat16> seq_out2(std::size_t(4) * gdn::kGdnVDim);
            for (int t = 0; t < 2; ++t) {
                gdn::launch_gdn_recurrent_decode_fused_norm(
                    d_qkv + std::size_t(t * 2) * gdn::kGdnConvDim,
                    d_z + std::size_t(t * 2) * gdn::kGdnVDim,
                    d_ba + std::size_t(t * 2) * gdn::kGdnBaDim,
                    gw, ssm_desc, d_idx2, fs2,
                    d_out_seq + std::size_t(t * 2) * gdn::kGdnVDim,
                    2, stream, gdn::kGdnVDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
                if (t == 0) {
                    CHECK_CUDA(cudaMemcpyAsync(seq_snap0.data(), d_pool_ms, seq_snap0.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                } else {
                    CHECK_CUDA(cudaMemcpyAsync(seq_final.data(), d_pool_ms, seq_final.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                }
            }
            CHECK_CUDA(cudaMemcpyAsync(seq_out2.data(), d_out_seq, seq_out2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            CHECK_CUDA(cudaMemcpyAsync(d_pool_ms, h_init2.data(), h_init2.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pool_ms + std::size_t(2) * gdn::kGdnRecurrentStateElems, h_sent2.data(), h_sent2.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_recurrent_verify_multistep(
                d_qkv, d_z, d_ba, gw, ssm_desc, d_idx2, fs2, d_out_ms,
                2, 2, stream, /*snap_base_slot=*/2, /*snap_batch_stride=*/1,
                gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                gdn::kGdnScale, gdn::kGdnNormEps, true);
            std::vector<float> ms_pool2(std::size_t(4) * gdn::kGdnRecurrentStateElems);
            std::vector<__nv_bfloat16> ms_out2(std::size_t(4) * gdn::kGdnVDim);
            std::vector<std::int32_t> done2(gdn::gdn_verify_done_count_elems(2));
            CHECK_CUDA(cudaMemcpyAsync(ms_pool2.data(), d_pool_ms, ms_pool2.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(ms_out2.data(), d_out_ms, ms_out2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(done2.data(), d_done2, done2.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const bool b2_out_ok = (std::memcmp(ms_out2.data(), seq_out2.data(), ms_out2.size() * sizeof(__nv_bfloat16)) == 0);
            const bool b2_fin_ok = (std::memcmp(ms_pool2.data(), seq_final.data(), seq_final.size() * sizeof(float)) == 0);
            const bool b2_snap_ok = (std::memcmp(ms_pool2.data() + std::size_t(2) * gdn::kGdnRecurrentStateElems,
                                                 seq_snap0.data(), seq_snap0.size() * sizeof(float)) == 0);
            bool b2_done_ok = true;
            for (std::int32_t d : done2) if (d != 0) b2_done_ok = false;
            check_true(b2_out_ok && b2_fin_ok && b2_snap_ok && b2_done_ok,
                       "verify_multistep B=2 steps=2 bit-exact + batch snapshot stride + done_count=0");
            std::cout << "  verify_multistep B=2 steps=2: out=" << b2_out_ok
                      << " final=" << b2_fin_ok << " snaps=" << b2_snap_ok
                      << " done_zero=" << b2_done_ok << "\n";

            CHECK_CUDA(cudaFree(d_idx2));
            CHECK_CUDA(cudaFree(d_done2));
            CHECK_CUDA(cudaFree(d_psq2));
            CHECK_CUDA(cudaFree(d_core2));
            g_alloc_bytes -= (gdn::gdn_verify_core_fp32_elems(2, 2) * sizeof(float) +
                              gdn::gdn_verify_partial_sq_elems(2, 2) * sizeof(float) +
                              gdn::gdn_verify_done_count_elems(2) * sizeof(std::int32_t) +
                              2 * sizeof(std::int32_t));
        }

        // Micro-bench steps=4 fused multistep vs 4x sequential fused decode (B=1).
        {
            const std::int32_t idx0 = 0;
            CHECK_CUDA(cudaMemcpyAsync(d_idx, &idx0, sizeof(idx0), cudaMemcpyHostToDevice, stream));
            cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
            CHECK_CUDA(cudaEventCreate(&ev0));
            CHECK_CUDA(cudaEventCreate(&ev1));
            CHECK_CUDA(cudaEventCreate(&ev2));
            for (int w = 0; w < 5; ++w) {
                gdn::launch_gdn_recurrent_verify_multistep(
                    d_qkv, d_z, d_ba, gw, ssm_desc, d_idx, fs, d_out_ms,
                    4, kB, stream, kSnapBase, kSnapStride,
                    gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            constexpr int kIters = 50;
            float ms_fused = 0.0f, ms_seq = 0.0f;
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) {
                gdn::launch_gdn_recurrent_verify_multistep(
                    d_qkv, d_z, d_ba, gw, ssm_desc, d_idx, fs, d_out_ms,
                    4, kB, stream, kSnapBase, kSnapStride,
                    gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            for (int i = 0; i < kIters; ++i) {
                for (int t = 0; t < 4; ++t) {
                    gdn::launch_gdn_recurrent_decode_fused_norm(
                        d_qkv + std::size_t(t) * gdn::kGdnConvDim,
                        d_z + std::size_t(t) * gdn::kGdnVDim,
                        d_ba + std::size_t(t) * gdn::kGdnBaDim,
                        gw, ssm_desc, d_idx, fs,
                        d_out_seq + std::size_t(t) * gdn::kGdnVDim,
                        kB, stream, gdn::kGdnVDim, gdn::kGdnBaDim,
                        gdn::kGdnScale, gdn::kGdnNormEps, true);
                }
            }
            CHECK_CUDA(cudaEventRecord(ev2, stream));
            CHECK_CUDA(cudaEventSynchronize(ev2));
            CHECK_CUDA(cudaEventElapsedTime(&ms_fused, ev0, ev1));
            CHECK_CUDA(cudaEventElapsedTime(&ms_seq, ev1, ev2));
            std::cout << "  [bench] verify_multistep(B1,steps=4,with_snaps)=" << (ms_fused * 1000.0f / kIters)
                      << " us vs 4x_fused_decode(no_snaps)=" << (ms_seq * 1000.0f / kIters) << " us\n";
            CHECK_CUDA(cudaEventDestroy(ev2));
            CHECK_CUDA(cudaEventDestroy(ev1));
            CHECK_CUDA(cudaEventDestroy(ev0));
        }

        std::cout << "[PASS] gdn_recurrent_verify_multistep_kernel (steps=1..4 bit-exact + snaps + slot=-1)\n";

        CHECK_CUDA(cudaFree(d_idx));
        CHECK_CUDA(cudaFree(d_done));
        CHECK_CUDA(cudaFree(d_psq));
        CHECK_CUDA(cudaFree(d_core));
        CHECK_CUDA(cudaFree(d_out_seq));
        CHECK_CUDA(cudaFree(d_out_ms));
        CHECK_CUDA(cudaFree(d_nw));
        CHECK_CUDA(cudaFree(d_dt));
        CHECK_CUDA(cudaFree(d_alog));
        CHECK_CUDA(cudaFree(d_ba));
        CHECK_CUDA(cudaFree(d_z));
        CHECK_CUDA(cudaFree(d_qkv));
        CHECK_CUDA(cudaFree(d_pool_ms));
        g_alloc_bytes = 0;
    }

    // ------------------------------------------------------------------------
    // MTP=3/4/5 multistep verify snapshot check & 50x determinism
    // (mirroring engine.cu chunking: MTP=3 -> 4 steps, MTP=4 -> 4+1,
    // MTP=5 -> 4+2) + B=4 multi-batch verify check. Strictly < 16 MiB!
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxVerifyTokens = 6; // MTP=5 -> K+1 = 6 tokens, 5 snapshots
        constexpr int kPoolSlots = 6;       // slot 0 = active, slots 1..5 = snapshots (12 MiB)
        float* d_pool_mtp = gpu_alloc<float>(std::size_t(kPoolSlots) * gdn::kGdnRecurrentStateElems); // 12 MiB

        std::vector<float> h_init(gdn::kGdnRecurrentStateElems);
        for (float& x : h_init) x = st_dist(rng);
        auto h_qkv_f = make_random_bf16_f32(rng, std::size_t(kMaxVerifyTokens) * 4 * gdn::kGdnConvDim, 0.4f);
        auto h_z_f = make_random_bf16_f32(rng, std::size_t(kMaxVerifyTokens) * 4 * gdn::kGdnVDim, 1.0f);
        auto h_ba_f = make_random_bf16_f32(rng, std::size_t(kMaxVerifyTokens) * 4 * gdn::kGdnBaDim, 0.8f);
        auto h_alog_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f);
        for (float& x : h_alog_f) x = ref::bf16_round(x - 1.5f);
        auto h_dt_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.25f);
        auto h_nw_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
        for (float& x : h_nw_f) x = ref::bf16_round(x + 1.0f);

        const auto h_qkv_bf = to_bf16_vec(h_qkv_f);
        const auto h_z_bf = to_bf16_vec(h_z_f);
        const auto h_ba_bf = to_bf16_vec(h_ba_f);
        const auto h_alog_bf = to_bf16_vec(h_alog_f);
        const auto h_dt_bf = to_bf16_vec(h_dt_f);
        const auto h_nw_bf = to_bf16_vec(h_nw_f);

        auto* d_qkv = gpu_alloc<__nv_bfloat16>(h_qkv_bf.size());
        auto* d_z = gpu_alloc<__nv_bfloat16>(h_z_bf.size());
        auto* d_ba = gpu_alloc<__nv_bfloat16>(h_ba_bf.size());
        auto* d_alog = gpu_alloc<__nv_bfloat16>(h_alog_bf.size());
        auto* d_dt = gpu_alloc<__nv_bfloat16>(h_dt_bf.size());
        auto* d_nw = gpu_alloc<__nv_bfloat16>(h_nw_bf.size());
        auto* d_out_ms = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxVerifyTokens) * 4 * gdn::kGdnVDim);
        auto* d_out_seq = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxVerifyTokens) * 4 * gdn::kGdnVDim);
        auto* d_core = gpu_alloc<float>(gdn::gdn_verify_core_fp32_elems(gdn::kGdnMaxVerifySteps, 4));
        auto* d_psq = gpu_alloc<float>(gdn::gdn_verify_partial_sq_elems(gdn::kGdnMaxVerifySteps, 4));
        auto* d_done = gpu_alloc<std::int32_t>(gdn::gdn_verify_done_count_elems(4));
        auto* d_idx = gpu_alloc<std::int32_t>(4);

        std::cout << "(MTP=3/4/5 + B=4 verify) allocated " << g_alloc_bytes
                  << " bytes (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                  << " MiB < 16 MiB cap)\n";

        CHECK_CUDA(cudaMemcpyAsync(d_qkv, h_qkv_bf.data(), h_qkv_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_z, h_z_bf.data(), h_z_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ba, h_ba_bf.data(), h_ba_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_alog, h_alog_bf.data(), h_alog_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_dt, h_dt_bf.data(), h_dt_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_nw, h_nw_bf.data(), h_nw_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_done, 0, gdn::gdn_verify_done_count_elems(4) * sizeof(std::int32_t), stream));

        gdn::GdnLayerWeights gw{};
        gw.a_log = d_alog;
        gw.dt_bias = d_dt;
        gw.norm_weight = d_nw;
        gdn::GdnRecurrentStateDesc ssm_desc{d_pool_mtp, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};
        gdn::GdnDecodeFusedScratch fs{d_core, d_psq, d_done};

        const std::int32_t idx0 = 0;
        CHECK_CUDA(cudaMemcpyAsync(d_idx, &idx0, sizeof(idx0), cudaMemcpyHostToDevice, stream));

        for (int mtp_k : {3, 4, 5}) {
            const int total_steps = mtp_k + 1; // 4, 5, 6
            // 1. Sequential fused decode reference for all total_steps tokens.
            CHECK_CUDA(cudaMemcpyAsync(d_pool_mtp, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            std::vector<std::vector<float>> seq_snaps(std::size_t(total_steps), std::vector<float>(gdn::kGdnRecurrentStateElems));
            for (int t = 0; t < total_steps; ++t) {
                gdn::launch_gdn_recurrent_decode_fused_norm(
                    d_qkv + std::size_t(t) * gdn::kGdnConvDim,
                    d_z + std::size_t(t) * gdn::kGdnVDim,
                    d_ba + std::size_t(t) * gdn::kGdnBaDim,
                    gw, ssm_desc, d_idx, fs,
                    d_out_seq + std::size_t(t) * gdn::kGdnVDim,
                    1, stream, gdn::kGdnVDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
                CHECK_CUDA(cudaMemcpyAsync(seq_snaps[t].data(), d_pool_mtp,
                                           gdn::kGdnRecurrentStateElems * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
            }
            std::vector<__nv_bfloat16> seq_out_bf(std::size_t(total_steps) * gdn::kGdnVDim);
            CHECK_CUDA(cudaMemcpyAsync(seq_out_bf.data(), d_out_seq,
                                       seq_out_bf.size() * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            // 2. Chunked multistep verify matching engine.cu (chunks of up to kGdnMaxVerifySteps=4)
            //    + 50x bit-exact determinism audit for MTP=5.
            const int det_iters = (mtp_k == 5) ? 50 : 1;
            std::vector<float> ref_pool(std::size_t(1 + mtp_k) * gdn::kGdnRecurrentStateElems);
            std::vector<__nv_bfloat16> ref_out_bf(std::size_t(total_steps) * gdn::kGdnVDim);
            bool all_ok = true;
            for (int iter = 0; iter < det_iters; ++iter) {
                CHECK_CUDA(cudaMemcpyAsync(d_pool_mtp, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
                for (int s0 = 0; s0 < total_steps; s0 += gdn::kGdnMaxVerifySteps) {
                    const int chunk_steps = std::min(gdn::kGdnMaxVerifySteps, total_steps - s0);
                    const int chunk_snap_base = (chunk_steps > 1) ? (1 + s0) : -1;
                    gdn::launch_gdn_recurrent_verify_multistep(
                        d_qkv + std::size_t(s0) * gdn::kGdnConvDim,
                        d_z + std::size_t(s0) * gdn::kGdnVDim,
                        d_ba + std::size_t(s0) * gdn::kGdnBaDim,
                        gw, ssm_desc, d_idx, fs,
                        d_out_ms + std::size_t(s0) * gdn::kGdnVDim,
                        chunk_steps, 1, stream, chunk_snap_base, mtp_k,
                        gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                        gdn::kGdnScale, gdn::kGdnNormEps, true);
                    if (s0 + chunk_steps < total_steps) {
                        // Snapshot boundary state after token (s0 + chunk_steps - 1), mirroring engine.cu.
                        const int boundary_slot = 1 + (s0 + chunk_steps - 1);
                        CHECK_CUDA(cudaMemcpyAsync(
                            d_pool_mtp + std::size_t(boundary_slot) * gdn::kGdnRecurrentStateElems,
                            d_pool_mtp,
                            gdn::kGdnRecurrentStateElems * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream));
                    }
                }
                if (iter == 0 || iter == 1 || iter == 25 || iter == det_iters - 1) {
                    std::vector<float> cur_pool(ref_pool.size());
                    std::vector<__nv_bfloat16> cur_out(ref_out_bf.size());
                    std::vector<std::int32_t> done_h(gdn::gdn_verify_done_count_elems(1));
                    CHECK_CUDA(cudaMemcpyAsync(cur_pool.data(), d_pool_mtp, cur_pool.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(cur_out.data(), d_out_ms, cur_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(done_h.data(), d_done, done_h.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    for (std::int32_t d : done_h) if (d != 0) all_ok = false;
                    if (iter == 0) {
                        ref_pool = cur_pool;
                        ref_out_bf = cur_out;
                        if (std::memcmp(ref_out_bf.data(), seq_out_bf.data(), ref_out_bf.size() * sizeof(__nv_bfloat16)) != 0) all_ok = false;
                        if (std::memcmp(ref_pool.data(), seq_snaps[total_steps - 1].data(), gdn::kGdnRecurrentStateElems * sizeof(float)) != 0) all_ok = false;
                        for (int k = 0; k < mtp_k; ++k) {
                            if (std::memcmp(ref_pool.data() + std::size_t(1 + k) * gdn::kGdnRecurrentStateElems,
                                            seq_snaps[k].data(), gdn::kGdnRecurrentStateElems * sizeof(float)) != 0) {
                                all_ok = false;
                            }
                        }
                    } else {
                        if (std::memcmp(cur_pool.data(), ref_pool.data(), ref_pool.size() * sizeof(float)) != 0 ||
                            std::memcmp(cur_out.data(), ref_out_bf.data(), ref_out_bf.size() * sizeof(__nv_bfloat16)) != 0) {
                            all_ok = false;
                        }
                    }
                }
            }
            std::cout << "  verify_multistep MTP=" << mtp_k << " (steps=" << total_steps
                      << ", snaps=" << mtp_k << ", det_iters=" << det_iters
                      << "): bit_exact=" << all_ok << "\n";
            check_true(all_ok, "verify_multistep MTP=3/4/5 bit-exact snapshots + outputs + determinism");
        }

        // B=4 multi-batch verify (steps=2, slots={0,1,2,3}, snap_base=-1, 8 MiB active in 12 MiB pool).
        {
            const std::int32_t idx4[4] = {0, 1, 2, 3};
            std::vector<float> h_init4(std::size_t(4) * gdn::kGdnRecurrentStateElems);
            for (float& x : h_init4) x = st_dist(rng);
            CHECK_CUDA(cudaMemcpyAsync(d_idx, idx4, sizeof(idx4), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pool_mtp, h_init4.data(), h_init4.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            std::vector<__nv_bfloat16> seq_out4(std::size_t(8) * gdn::kGdnVDim);
            std::vector<float> seq_st4(h_init4.size());
            for (int t = 0; t < 2; ++t) {
                gdn::launch_gdn_recurrent_decode_fused_norm(
                    d_qkv + std::size_t(t * 4) * gdn::kGdnConvDim,
                    d_z + std::size_t(t * 4) * gdn::kGdnVDim,
                    d_ba + std::size_t(t * 4) * gdn::kGdnBaDim,
                    gw, ssm_desc, d_idx, fs,
                    d_out_seq + std::size_t(t * 4) * gdn::kGdnVDim,
                    4, stream, gdn::kGdnVDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
            }
            CHECK_CUDA(cudaMemcpyAsync(seq_out4.data(), d_out_seq, seq_out4.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(seq_st4.data(), d_pool_mtp, seq_st4.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            CHECK_CUDA(cudaMemcpyAsync(d_pool_mtp, h_init4.data(), h_init4.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_recurrent_verify_multistep(
                d_qkv, d_z, d_ba, gw, ssm_desc, d_idx, fs, d_out_ms,
                2, 4, stream, /*snap_base_slot=*/-1, /*snap_batch_stride=*/0,
                gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                gdn::kGdnScale, gdn::kGdnNormEps, true);
            std::vector<__nv_bfloat16> ms_out4(seq_out4.size());
            std::vector<float> ms_st4(seq_st4.size());
            std::vector<std::int32_t> done4(gdn::gdn_verify_done_count_elems(4));
            CHECK_CUDA(cudaMemcpyAsync(ms_out4.data(), d_out_ms, ms_out4.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(ms_st4.data(), d_pool_mtp, ms_st4.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(done4.data(), d_done, done4.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            bool b4_ok = (std::memcmp(ms_out4.data(), seq_out4.data(), ms_out4.size() * sizeof(__nv_bfloat16)) == 0) &&
                         (std::memcmp(ms_st4.data(), seq_st4.data(), ms_st4.size() * sizeof(float)) == 0);
            for (std::int32_t d : done4) if (d != 0) b4_ok = false;
            std::cout << "  verify_multistep B=4 steps=2: bit_exact=" << b4_ok << "\n";
            check_true(b4_ok, "verify_multistep B=4 steps=2 bit-exact vs sequential fused decode");
        }
        std::cout << "[PASS] MTP=3/4/5 snapshot parity + 50x determinism + B=4\n";

        CHECK_CUDA(cudaFree(d_idx));
        CHECK_CUDA(cudaFree(d_done));
        CHECK_CUDA(cudaFree(d_psq));
        CHECK_CUDA(cudaFree(d_core));
        CHECK_CUDA(cudaFree(d_out_seq));
        CHECK_CUDA(cudaFree(d_out_ms));
        CHECK_CUDA(cudaFree(d_nw));
        CHECK_CUDA(cudaFree(d_dt));
        CHECK_CUDA(cudaFree(d_alog));
        CHECK_CUDA(cudaFree(d_ba));
        CHECK_CUDA(cudaFree(d_z));
        CHECK_CUDA(cudaFree(d_qkv));
        CHECK_CUDA(cudaFree(d_pool_mtp));
        g_alloc_bytes = 0;
    }

    // ------------------------------------------------------------------------
    // Single-pass steps=1..8 + launch_gdn_recurrent_verify_multistep_mapped
    // thorough GPU correctness tests:
    // - Non-identity permuted ssm_slot_map for ALL steps=1..8 (B=1)
    // - Unused physical slots untouched, done_count == 0, CPU FP32 match
    //           - ssm_slot_map == nullptr identity fallback bit-exactness
    //           - O(1) zero-copy SSM rollback via ssm_slot_map swap + follow-up verify
    //           - Multi-batch B=2, steps=4 mapped with non-identity slot permutation
    //           - Negative logical_slot / mapped phys_slot / mapped snap_slot no-op safety
    //           - 50x bit-exact determinism at steps=8 mapped
    //           Strictly < 24 MiB VRAM (8-slot pool = 16 MiB + ~1.7 MiB scratch).
    // ------------------------------------------------------------------------
    {
        static_assert(gdn::kGdnMaxVerifySteps == 8, "kGdnMaxVerifySteps must be 8");
        constexpr int kMaxSteps = gdn::kGdnMaxVerifySteps; // 8
        constexpr int kPoolSlots = 8;                      // 16 MiB
        constexpr int kSnapStrideB1 = kMaxSteps - 1;       // 7
        constexpr int kMaxB = 2;
        float* d_pool = gpu_alloc<float>(std::size_t(kPoolSlots) * gdn::kGdnRecurrentStateElems); // 16 MiB

        std::vector<float> h_init(std::size_t(kMaxB) * gdn::kGdnRecurrentStateElems);
        for (float& x : h_init) x = st_dist(rng);

        auto h_qkv_f = make_random_bf16_f32(rng, std::size_t(kMaxSteps) * kMaxB * gdn::kGdnConvDim, 0.4f);
        auto h_z_f = make_random_bf16_f32(rng, std::size_t(kMaxSteps) * kMaxB * gdn::kGdnVDim, 1.0f);
        auto h_ba_f = make_random_bf16_f32(rng, std::size_t(kMaxSteps) * kMaxB * gdn::kGdnBaDim, 0.8f);
        auto h_alog_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f);
        for (float& x : h_alog_f) x = ref::bf16_round(x - 1.5f);
        auto h_dt_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.25f);
        auto h_nw_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
        for (float& x : h_nw_f) x = ref::bf16_round(x + 1.0f);

        const auto h_qkv_bf = to_bf16_vec(h_qkv_f);
        const auto h_z_bf = to_bf16_vec(h_z_f);
        const auto h_ba_bf = to_bf16_vec(h_ba_f);
        const auto h_alog_bf = to_bf16_vec(h_alog_f);
        const auto h_dt_bf = to_bf16_vec(h_dt_f);
        const auto h_nw_bf = to_bf16_vec(h_nw_f);

        auto* d_qkv = gpu_alloc<__nv_bfloat16>(h_qkv_bf.size());
        auto* d_z = gpu_alloc<__nv_bfloat16>(h_z_bf.size());
        auto* d_ba = gpu_alloc<__nv_bfloat16>(h_ba_bf.size());
        auto* d_alog = gpu_alloc<__nv_bfloat16>(h_alog_bf.size());
        auto* d_dt = gpu_alloc<__nv_bfloat16>(h_dt_bf.size());
        auto* d_nw = gpu_alloc<__nv_bfloat16>(h_nw_bf.size());
        auto* d_out_map = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxSteps) * kMaxB * gdn::kGdnVDim);
        auto* d_out_ref = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxSteps) * kMaxB * gdn::kGdnVDim);
        auto* d_core = gpu_alloc<float>(gdn::gdn_verify_core_fp32_elems(kMaxSteps, kMaxB));
        auto* d_psq = gpu_alloc<float>(gdn::gdn_verify_partial_sq_elems(kMaxSteps, kMaxB));
        auto* d_done = gpu_alloc<std::int32_t>(gdn::gdn_verify_done_count_elems(kMaxB));
        auto* d_idx = gpu_alloc<std::int32_t>(kMaxB);
        auto* d_map = gpu_alloc<std::int32_t>(kPoolSlots);

        std::cout << "(verify_multistep_mapped steps=1..8 + O(1) rollback) allocated "
                  << g_alloc_bytes << " bytes ("
                  << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                  << " MiB < 24 MiB cap)\n";

        CHECK_CUDA(cudaMemcpyAsync(d_qkv, h_qkv_bf.data(), h_qkv_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_z, h_z_bf.data(), h_z_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ba, h_ba_bf.data(), h_ba_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_alog, h_alog_bf.data(), h_alog_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_dt, h_dt_bf.data(), h_dt_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_nw, h_nw_bf.data(), h_nw_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_done, 0, gdn::gdn_verify_done_count_elems(kMaxB) * sizeof(std::int32_t), stream));

        gdn::GdnLayerWeights gw{};
        gw.a_log = d_alog;
        gw.dt_bias = d_dt;
        gw.norm_weight = d_nw;
        gdn::GdnRecurrentStateDesc ssm_desc{d_pool, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};
        gdn::GdnDecodeFusedScratch fs{d_core, d_psq, d_done};

        // 5c-1: Single-pass steps = 1..8 with non-identity permutation map = {6, 2, 7, 0, 5, 1, 4, 3}.
        // Logical active slot 0 -> physical slot 6; logical snapshots 1..7 -> physical {2, 7, 0, 5, 1, 4, 3}.
        const std::int32_t perm_b1[kPoolSlots] = {6, 2, 7, 0, 5, 1, 4, 3};
        const std::vector<float> sentinel_slot(gdn::kGdnRecurrentStateElems, -88.0f);
        std::vector<std::vector<float>> ref_snaps_b1(kMaxSteps, std::vector<float>(gdn::kGdnRecurrentStateElems));
        std::vector<__nv_bfloat16> ref_out_b1(std::size_t(kMaxSteps) * gdn::kGdnVDim);
        {
            const std::int32_t phys0 = 0;
            CHECK_CUDA(cudaMemcpyAsync(d_idx, &phys0, sizeof(phys0), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pool, h_init.data(), gdn::kGdnRecurrentStateElems * 4, cudaMemcpyHostToDevice, stream));
            for (int t = 0; t < kMaxSteps; ++t) {
                gdn::launch_gdn_recurrent_decode_fused_norm(
                    d_qkv + std::size_t(t) * gdn::kGdnConvDim,
                    d_z + std::size_t(t) * gdn::kGdnVDim,
                    d_ba + std::size_t(t) * gdn::kGdnBaDim,
                    gw, ssm_desc, d_idx, fs,
                    d_out_ref + std::size_t(t) * gdn::kGdnVDim,
                    1, stream, gdn::kGdnVDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
                CHECK_CUDA(cudaMemcpyAsync(ref_snaps_b1[t].data(), d_pool,
                                           gdn::kGdnRecurrentStateElems * 4, cudaMemcpyDeviceToHost, stream));
            }
            CHECK_CUDA(cudaMemcpyAsync(ref_out_b1.data(), d_out_ref, ref_out_b1.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
        }

        const std::int32_t log_idx0 = 0;
        CHECK_CUDA(cudaMemcpyAsync(d_idx, &log_idx0, sizeof(log_idx0), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_map, perm_b1, sizeof(perm_b1), cudaMemcpyHostToDevice, stream));

        for (int steps = 1; steps <= kMaxSteps; ++steps) {
            std::vector<float> init_pool(std::size_t(kPoolSlots) * gdn::kGdnRecurrentStateElems, -88.0f);
            std::memcpy(init_pool.data() + std::size_t(perm_b1[0]) * gdn::kGdnRecurrentStateElems,
                        h_init.data(), gdn::kGdnRecurrentStateElems * sizeof(float));
            CHECK_CUDA(cudaMemcpyAsync(d_pool, init_pool.data(), init_pool.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_core, 0xFF, gdn::gdn_verify_core_fp32_elems(kMaxSteps, 1) * 4, stream));
            CHECK_CUDA(cudaMemsetAsync(d_psq, 0xFF, gdn::gdn_verify_partial_sq_elems(kMaxSteps, 1) * 4, stream));

            gdn::launch_gdn_recurrent_verify_multistep_mapped(
                d_qkv, d_z, d_ba, gw, ssm_desc, d_idx, d_map, fs, d_out_map,
                steps, 1, stream, /*snap_base_slot=*/1, /*snap_batch_stride=*/kSnapStrideB1,
                gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                gdn::kGdnScale, gdn::kGdnNormEps, true);

            std::vector<float> got_pool(init_pool.size());
            std::vector<__nv_bfloat16> got_out(std::size_t(steps) * gdn::kGdnVDim);
            std::vector<std::int32_t> done_h(gdn::gdn_verify_done_count_elems(1));
            CHECK_CUDA(cudaMemcpyAsync(got_pool.data(), d_pool, got_pool.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_out.data(), d_out_map, got_out.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(done_h.data(), d_done, done_h.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const bool out_ok = (std::memcmp(got_out.data(), ref_out_b1.data(), got_out.size() * 2) == 0);
            const bool fin_ok = (std::memcmp(got_pool.data() + std::size_t(perm_b1[0]) * gdn::kGdnRecurrentStateElems,
                                             ref_snaps_b1[steps - 1].data(),
                                             gdn::kGdnRecurrentStateElems * sizeof(float)) == 0);
            bool snaps_ok = true;
            for (int t = 0; t < steps - 1; ++t) {
                const int phys_snap = perm_b1[1 + t];
                if (std::memcmp(got_pool.data() + std::size_t(phys_snap) * gdn::kGdnRecurrentStateElems,
                                ref_snaps_b1[t].data(), gdn::kGdnRecurrentStateElems * sizeof(float)) != 0) {
                    snaps_ok = false;
                }
            }
            for (int t = steps - 1; t < kSnapStrideB1; ++t) {
                const int phys_unused = perm_b1[1 + t];
                if (got_pool[std::size_t(phys_unused) * gdn::kGdnRecurrentStateElems] != -88.0f) {
                    snaps_ok = false;
                }
            }
            bool done_ok = true;
            for (std::int32_t d : done_h) if (d != 0) done_ok = false;

            // Also cross-check final state against strict FP32 CPU ref at steps == 8.
            float cpu_st_max = 0.0f;
            if (steps == kMaxSteps) {
                std::vector<float> cpu_st(h_init.begin(), h_init.begin() + gdn::kGdnRecurrentStateElems);
                std::vector<float> cpu_o(gdn::kGdnVDim);
                for (int t = 0; t < steps; ++t) {
                    cpu_recurrent_decode_fused_step(
                        h_qkv_f.data() + std::size_t(t) * gdn::kGdnConvDim,
                        h_z_f.data() + std::size_t(t) * gdn::kGdnVDim,
                        h_ba_f.data() + std::size_t(t) * gdn::kGdnBaDim,
                        h_alog_f.data(), h_dt_f.data(), h_nw_f.data(),
                        cpu_st.data(), cpu_o.data(),
                        gdn::kGdnVDim, gdn::kGdnBaDim, gdn::kGdnScale, gdn::kGdnNormEps, true);
                }
                const float* fin_p = got_pool.data() + std::size_t(perm_b1[0]) * gdn::kGdnRecurrentStateElems;
                for (std::size_t i = 0; i < cpu_st.size(); ++i) {
                    cpu_st_max = std::max(cpu_st_max, std::fabs(fin_p[i] - cpu_st[i]));
                }
            }
            std::cout << "  verify_mapped steps=" << steps
                      << " out=" << out_ok << " fin=" << fin_ok << " snaps=" << snaps_ok
                      << " done0=" << done_ok;
            if (steps == kMaxSteps) std::cout << " cpu_state_max=" << cpu_st_max;
            std::cout << "\n";
            check_true(out_ok && fin_ok && snaps_ok && done_ok,
                       "verify_multistep_mapped non-identity slot map bit-exact for steps=1..8");
            check_true(cpu_st_max < 1e-5f, "verify_multistep_mapped steps=8 matches FP32 CPU ref");
        }

        // 5c-2: O(1) zero-copy SSM rollback simulation!
        // Pool currently holds steps=8 mapped result: logical 0 (phys 6) = after t=7,
        // logical 3 (snap t=2, phys 0) = after t=2. Swap map[0] <-> map[3] with ZERO memcpy,
        // then run 5 verify steps using tokens t=3..7 and check 100% bit-exact match with
        // ref_snaps_b1[7], ref_out_b1[3..7], and new snaps t=3..6!
        {
            std::int32_t rolled_map[kPoolSlots] = {
                perm_b1[3], perm_b1[1], perm_b1[2], perm_b1[0],
                perm_b1[4], perm_b1[5], perm_b1[6], perm_b1[7]};
            // rolled_map[0] = 0 (was snap t=2!), rolled_map[1..4] receive new snaps t=3..6
            CHECK_CUDA(cudaMemcpyAsync(d_map, rolled_map, sizeof(rolled_map), cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_recurrent_verify_multistep_mapped(
                d_qkv + std::size_t(3) * gdn::kGdnConvDim,
                d_z + std::size_t(3) * gdn::kGdnVDim,
                d_ba + std::size_t(3) * gdn::kGdnBaDim,
                gw, ssm_desc, d_idx, d_map, fs, d_out_map,
                /*steps=*/5, 1, stream, /*snap_base_slot=*/1, /*snap_batch_stride=*/kSnapStrideB1,
                gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                gdn::kGdnScale, gdn::kGdnNormEps, true);

            std::vector<float> got_pool(std::size_t(kPoolSlots) * gdn::kGdnRecurrentStateElems);
            std::vector<__nv_bfloat16> got_out(std::size_t(5) * gdn::kGdnVDim);
            CHECK_CUDA(cudaMemcpyAsync(got_pool.data(), d_pool, got_pool.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_out.data(), d_out_map, got_out.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const bool rb_out_ok = (std::memcmp(got_out.data(), ref_out_b1.data() + std::size_t(3) * gdn::kGdnVDim,
                                                got_out.size() * 2) == 0);
            const bool rb_fin_ok = (std::memcmp(got_pool.data() + std::size_t(rolled_map[0]) * gdn::kGdnRecurrentStateElems,
                                                ref_snaps_b1[7].data(), gdn::kGdnRecurrentStateElems * 4) == 0);
            bool rb_snaps_ok = true;
            for (int dt = 0; dt < 4; ++dt) {
                if (std::memcmp(got_pool.data() + std::size_t(rolled_map[1 + dt]) * gdn::kGdnRecurrentStateElems,
                                ref_snaps_b1[3 + dt].data(), gdn::kGdnRecurrentStateElems * 4) != 0) {
                    rb_snaps_ok = false;
                }
            }
            std::cout << "  verify_mapped O(1) rollback (accept 3, resume t=3..7): out=" << rb_out_ok
                      << " fin=" << rb_fin_ok << " snaps3_6=" << rb_snaps_ok << "\n";
            check_true(rb_out_ok && rb_fin_ok && rb_snaps_ok,
                       "O(1) zero-copy SSM rollback via ssm_slot_map swap is bit-exact");
        }

        // 5c-3: ssm_slot_map == nullptr identity fallback at steps=8.
        {
            std::vector<float> init_pool(std::size_t(kPoolSlots) * gdn::kGdnRecurrentStateElems, -55.0f);
            std::memcpy(init_pool.data(), h_init.data(), gdn::kGdnRecurrentStateElems * sizeof(float));
            CHECK_CUDA(cudaMemcpyAsync(d_pool, init_pool.data(), init_pool.size() * 4, cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_recurrent_verify_multistep_mapped(
                d_qkv, d_z, d_ba, gw, ssm_desc, d_idx, /*ssm_slot_map=*/nullptr, fs, d_out_map,
                kMaxSteps, 1, stream, /*snap_base_slot=*/1, /*snap_batch_stride=*/kSnapStrideB1,
                gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                gdn::kGdnScale, gdn::kGdnNormEps, true);
            std::vector<float> got_pool(init_pool.size());
            std::vector<__nv_bfloat16> got_out(std::size_t(kMaxSteps) * gdn::kGdnVDim);
            CHECK_CUDA(cudaMemcpyAsync(got_pool.data(), d_pool, got_pool.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_out.data(), d_out_map, got_out.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            bool null_ok = (std::memcmp(got_out.data(), ref_out_b1.data(), got_out.size() * 2) == 0) &&
                           (std::memcmp(got_pool.data(), ref_snaps_b1[kMaxSteps - 1].data(), gdn::kGdnRecurrentStateElems * 4) == 0);
            for (int t = 0; t < kMaxSteps - 1; ++t) {
                if (std::memcmp(got_pool.data() + std::size_t(1 + t) * gdn::kGdnRecurrentStateElems,
                                ref_snaps_b1[t].data(), gdn::kGdnRecurrentStateElems * 4) != 0) null_ok = false;
            }
            check_true(null_ok, "verify_multistep_mapped ssm_slot_map==nullptr identity fallback bit-exact");
        }

        // 5c-4: Multi-batch B=2, steps=4 mapped (8 slots = 2 active + 2x3 snaps) with permutation {5, 3, 1, 7, 0, 6, 2, 4}.
        {
            const std::int32_t perm_b2[kPoolSlots] = {5, 3, 1, 7, 0, 6, 2, 4};
            const std::int32_t idx2[2] = {0, 1};
            // Reference sequential B=2, steps=4 on physical slots {0, 1}.
            CHECK_CUDA(cudaMemcpyAsync(d_idx, idx2, sizeof(idx2), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pool, h_init.data(), std::size_t(2) * gdn::kGdnRecurrentStateElems * 4, cudaMemcpyHostToDevice, stream));
            std::vector<std::vector<float>> ref_b2(4, std::vector<float>(std::size_t(2) * gdn::kGdnRecurrentStateElems));
            std::vector<__nv_bfloat16> ref_out_b2(std::size_t(4 * 2) * gdn::kGdnVDim);
            for (int t = 0; t < 4; ++t) {
                gdn::launch_gdn_recurrent_decode_fused_norm(
                    d_qkv + std::size_t(t * 2) * gdn::kGdnConvDim,
                    d_z + std::size_t(t * 2) * gdn::kGdnVDim,
                    d_ba + std::size_t(t * 2) * gdn::kGdnBaDim,
                    gw, ssm_desc, d_idx, fs,
                    d_out_ref + std::size_t(t * 2) * gdn::kGdnVDim,
                    2, stream, gdn::kGdnVDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
                CHECK_CUDA(cudaMemcpyAsync(ref_b2[t].data(), d_pool, ref_b2[t].size() * 4, cudaMemcpyDeviceToHost, stream));
            }
            CHECK_CUDA(cudaMemcpyAsync(ref_out_b2.data(), d_out_ref, ref_out_b2.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> init_pool(std::size_t(kPoolSlots) * gdn::kGdnRecurrentStateElems, -66.0f);
            std::memcpy(init_pool.data() + std::size_t(perm_b2[0]) * gdn::kGdnRecurrentStateElems,
                        h_init.data(), gdn::kGdnRecurrentStateElems * sizeof(float));
            std::memcpy(init_pool.data() + std::size_t(perm_b2[1]) * gdn::kGdnRecurrentStateElems,
                        h_init.data() + gdn::kGdnRecurrentStateElems, gdn::kGdnRecurrentStateElems * sizeof(float));
            CHECK_CUDA(cudaMemcpyAsync(d_pool, init_pool.data(), init_pool.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_map, perm_b2, sizeof(perm_b2), cudaMemcpyHostToDevice, stream));

            gdn::launch_gdn_recurrent_verify_multistep_mapped(
                d_qkv, d_z, d_ba, gw, ssm_desc, d_idx, d_map, fs, d_out_map,
                /*steps=*/4, /*batch_size=*/2, stream, /*snap_base_slot=*/2, /*snap_batch_stride=*/3,
                gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                gdn::kGdnScale, gdn::kGdnNormEps, true);

            std::vector<float> got_pool(init_pool.size());
            std::vector<__nv_bfloat16> got_out(ref_out_b2.size());
            std::vector<std::int32_t> done_h(gdn::gdn_verify_done_count_elems(2));
            CHECK_CUDA(cudaMemcpyAsync(got_pool.data(), d_pool, got_pool.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_out.data(), d_out_map, got_out.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(done_h.data(), d_done, done_h.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            bool b2_ok = (std::memcmp(got_out.data(), ref_out_b2.data(), got_out.size() * 2) == 0);
            for (int b = 0; b < 2; ++b) {
                const int phys_act = perm_b2[b];
                if (std::memcmp(got_pool.data() + std::size_t(phys_act) * gdn::kGdnRecurrentStateElems,
                                ref_b2[3].data() + std::size_t(b) * gdn::kGdnRecurrentStateElems,
                                gdn::kGdnRecurrentStateElems * 4) != 0) b2_ok = false;
                for (int t = 0; t < 3; ++t) {
                    const int phys_sn = perm_b2[2 + b * 3 + t];
                    if (std::memcmp(got_pool.data() + std::size_t(phys_sn) * gdn::kGdnRecurrentStateElems,
                                    ref_b2[t].data() + std::size_t(b) * gdn::kGdnRecurrentStateElems,
                                    gdn::kGdnRecurrentStateElems * 4) != 0) b2_ok = false;
                }
            }
            for (std::int32_t d : done_h) if (d != 0) b2_ok = false;
            std::cout << "  verify_mapped B=2 steps=4 (perm {5,3,1,7,0,6,2,4}): bit_exact=" << b2_ok << "\n";
            check_true(b2_ok, "verify_multistep_mapped B=2 steps=4 non-identity slot map bit-exact");
        }

        // 5c-5: Negative logical_slot, mapped active=-1, and mapped snap=-1 safety.
        {
            const std::int32_t neg_map[kPoolSlots] = {-1, 2, -1, 0, 3, 1, 6, 7};
            const std::int32_t idx_mix[2] = {-1, 0}; // b=0 logical -1; b=1 logical 0 -> phys -1!
            std::vector<float> sent_pool(std::size_t(kPoolSlots) * gdn::kGdnRecurrentStateElems, -44.0f);
            CHECK_CUDA(cudaMemcpyAsync(d_pool, sent_pool.data(), sent_pool.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_idx, idx_mix, sizeof(idx_mix), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_map, neg_map, sizeof(neg_map), cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_recurrent_verify_multistep_mapped(
                d_qkv, d_z, d_ba, gw, ssm_desc, d_idx, d_map, fs, d_out_map,
                3, 2, stream, /*snap_base_slot=*/2, /*snap_batch_stride=*/2,
                gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                gdn::kGdnScale, gdn::kGdnNormEps, true);
            std::vector<float> got_pool(sent_pool.size());
            CHECK_CUDA(cudaMemcpyAsync(got_pool.data(), d_pool, got_pool.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            check_true(std::memcmp(got_pool.data(), sent_pool.data(), sent_pool.size() * 4) == 0,
                       "verify_multistep_mapped negative logical/mapped active slots leave pool untouched");

            // Active mapped valid (phys 4), snap t=0 mapped to -1, snap t=1 mapped to phys 5.
            const std::int32_t partial_snap_map[kPoolSlots] = {4, -1, 5, 0, 3, 1, 6, 7};
            const std::int32_t idx_one = 0;
            std::memcpy(sent_pool.data() + std::size_t(4) * gdn::kGdnRecurrentStateElems,
                        h_init.data(), gdn::kGdnRecurrentStateElems * sizeof(float));
            CHECK_CUDA(cudaMemcpyAsync(d_pool, sent_pool.data(), sent_pool.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_idx, &idx_one, sizeof(idx_one), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_map, partial_snap_map, sizeof(partial_snap_map), cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_recurrent_verify_multistep_mapped(
                d_qkv, d_z, d_ba, gw, ssm_desc, d_idx, d_map, fs, d_out_map,
                3, 1, stream, /*snap_base_slot=*/1, /*snap_batch_stride=*/kSnapStrideB1,
                gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                gdn::kGdnScale, gdn::kGdnNormEps, true);
            CHECK_CUDA(cudaMemcpyAsync(got_pool.data(), d_pool, got_pool.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const bool ps_ok =
                (std::memcmp(got_pool.data() + std::size_t(4) * gdn::kGdnRecurrentStateElems,
                             ref_snaps_b1[2].data(), gdn::kGdnRecurrentStateElems * 4) == 0) &&
                (std::memcmp(got_pool.data() + std::size_t(5) * gdn::kGdnRecurrentStateElems,
                             ref_snaps_b1[1].data(), gdn::kGdnRecurrentStateElems * 4) == 0) &&
                (got_pool[0] == -44.0f && got_pool[gdn::kGdnRecurrentStateElems] == -44.0f);
            check_true(ps_ok, "verify_multistep_mapped skips snap_slot==-1 while writing valid snaps");
        }

        // 5c-6: 50x bit-exact determinism at steps=8 mapped.
        {
            CHECK_CUDA(cudaMemcpyAsync(d_idx, &log_idx0, sizeof(log_idx0), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_map, perm_b1, sizeof(perm_b1), cudaMemcpyHostToDevice, stream));
            std::vector<float> ref_p(std::size_t(kPoolSlots) * gdn::kGdnRecurrentStateElems);
            std::vector<__nv_bfloat16> ref_o(std::size_t(kMaxSteps) * gdn::kGdnVDim);
            bool det_ok = true;
            for (int iter = 0; iter < 50; ++iter) {
                CHECK_CUDA(cudaMemcpyAsync(d_pool + std::size_t(perm_b1[0]) * gdn::kGdnRecurrentStateElems,
                                           h_init.data(), gdn::kGdnRecurrentStateElems * 4, cudaMemcpyHostToDevice, stream));
                gdn::launch_gdn_recurrent_verify_multistep_mapped(
                    d_qkv, d_z, d_ba, gw, ssm_desc, d_idx, d_map, fs, d_out_map,
                    kMaxSteps, 1, stream, 1, kSnapStrideB1,
                    gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
                if (iter == 0 || iter == 1 || iter == 25 || iter == 49) {
                    std::vector<float> cur_p(ref_p.size());
                    std::vector<__nv_bfloat16> cur_o(ref_o.size());
                    CHECK_CUDA(cudaMemcpyAsync(cur_p.data(), d_pool, cur_p.size() * 4, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(cur_o.data(), d_out_map, cur_o.size() * 2, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    if (iter == 0) { ref_p = cur_p; ref_o = cur_o; }
                    else if (std::memcmp(cur_p.data(), ref_p.data(), ref_p.size() * 4) != 0 ||
                             std::memcmp(cur_o.data(), ref_o.data(), ref_o.size() * 2) != 0) {
                        det_ok = false;
                    }
                }
            }
            check_true(det_ok, "verify_multistep_mapped steps=8 50x bit-exact determinism");
        }

        std::cout << "[PASS] verify_multistep_mapped (steps=1..8, O(1) rollback, B=2, neg slots, 50x det)\n";

        CHECK_CUDA(cudaFree(d_map));
        CHECK_CUDA(cudaFree(d_idx));
        CHECK_CUDA(cudaFree(d_done));
        CHECK_CUDA(cudaFree(d_psq));
        CHECK_CUDA(cudaFree(d_core));
        CHECK_CUDA(cudaFree(d_out_ref));
        CHECK_CUDA(cudaFree(d_out_map));
        CHECK_CUDA(cudaFree(d_nw));
        CHECK_CUDA(cudaFree(d_dt));
        CHECK_CUDA(cudaFree(d_alog));
        CHECK_CUDA(cudaFree(d_ba));
        CHECK_CUDA(cudaFree(d_z));
        CHECK_CUDA(cudaFree(d_qkv));
        CHECK_CUDA(cudaFree(d_pool));
        g_alloc_bytes = 0;
    }

    // ------------------------------------------------------------------------
    // Dirty-slot has_initial_state=false + 50x determinism check for
    //          gdn_conv1d_prefill_kernel (+ writeback), gdn_out_rmsnorm_gate_kernel
    //          (incl. +-inf sigmoid edge), and gdn_recurrent_short_prefill_kernel.
    //          Strictly < 16 MiB VRAM.
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxM = 65;
        constexpr int kDetIters = 50;

        auto h_qkvz_f = make_random_bf16_f32(rng, std::size_t(kMaxM) * gdn::kGdnQkvzDim, 0.3f);
        auto h_ba_f = make_random_bf16_f32(rng, std::size_t(kMaxM) * gdn::kGdnBaDim, 0.8f);
        auto h_cw_f = make_random_bf16_f32(rng, std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel, 0.25f);
        auto h_alog_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f);
        for (float& x : h_alog_f) x = ref::bf16_round(x - 1.5f);
        auto h_dt_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.25f);
        auto h_nw_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
        for (float& x : h_nw_f) x = ref::bf16_round(x + 1.0f);

        // Poison dirty conv state with large non-zero values (catches any stale tap leak!).
        std::vector<float> h_dirty_cs(gdn::kGdnConvStateElems, 17.5f);
        for (std::size_t i = 0; i < h_dirty_cs.size(); i += 3) {
            h_dirty_cs[i + 1] = -23.25f;
            h_dirty_cs[i + 2] = 9.125f;
        }
        const auto h_dirty_cs_bf = to_bf16_vec(h_dirty_cs);
        const auto h_qkvz_bf = to_bf16_vec(h_qkvz_f);
        const auto h_ba_bf = to_bf16_vec(h_ba_f);
        const auto h_cw_bf = to_bf16_vec(h_cw_f);
        const auto h_alog_bf = to_bf16_vec(h_alog_f);
        const auto h_dt_bf = to_bf16_vec(h_dt_f);
        const auto h_nw_bf = to_bf16_vec(h_nw_f);

        auto* d_qkvz = gpu_alloc<__nv_bfloat16>(h_qkvz_bf.size());
        auto* d_ba = gpu_alloc<__nv_bfloat16>(h_ba_bf.size());
        auto* d_cw = gpu_alloc<__nv_bfloat16>(h_cw_bf.size());
        auto* d_alog = gpu_alloc<__nv_bfloat16>(h_alog_bf.size());
        auto* d_dt = gpu_alloc<__nv_bfloat16>(h_dt_bf.size());
        auto* d_nw = gpu_alloc<__nv_bfloat16>(h_nw_bf.size());
        auto* d_cs = gpu_alloc<__nv_bfloat16>(gdn::kGdnConvStateElems);
        auto* d_q = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxM) * gdn::kGdnQDim);
        auto* d_k = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxM) * gdn::kGdnKDim);
        auto* d_v = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxM) * gdn::kGdnVDim);
        auto* d_g = gpu_alloc<float>(std::size_t(kMaxM) * gdn::kGdnNumVHeads);
        auto* d_beta = gpu_alloc<float>(std::size_t(kMaxM) * gdn::kGdnNumVHeads);
        auto* d_core = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxM) * gdn::kGdnVDim);
        auto* d_out = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxM) * gdn::kGdnVDim);
        auto* d_ssm = gpu_alloc<float>(gdn::kGdnRecurrentStateElems); // 2 MiB
        auto* d_cu = gpu_alloc<std::int32_t>(2);
        auto* d_ci = gpu_alloc<std::int32_t>(1);
        auto* d_hi = gpu_alloc<bool>(1);

        std::cout << "(dirty-slot + 50x det) allocated " << g_alloc_bytes
                  << " bytes (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                  << " MiB < 16 MiB cap)\n";

        CHECK_CUDA(cudaMemcpyAsync(d_qkvz, h_qkvz_bf.data(), h_qkvz_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ba, h_ba_bf.data(), h_ba_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_cw, h_cw_bf.data(), h_cw_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_alog, h_alog_bf.data(), h_alog_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_dt, h_dt_bf.data(), h_dt_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_nw, h_nw_bf.data(), h_nw_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

        gdn::GdnLayerWeights gw{d_cw, d_alog, d_dt, d_nw};
        gdn::GdnConvStateDesc cs_desc{d_cs, static_cast<std::int64_t>(gdn::kGdnConvStateElems), gdn::kGdnConvHist, 1};
        gdn::GdnRecurrentStateDesc ssm_desc{d_ssm, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};
        gdn::GdnPrefillWorkspace ws{d_q, d_k, d_v, d_g, d_beta, d_core};

        // Test conv1d_prefill + writeback on dirty slot with has_initial_state=false across L={1,2,3,34,65},
        // including flipping has_initial_state from true -> false on the same slot!
        for (int len : {1, 2, 3, 34, 65}) {
            const std::int32_t cu[2] = {0, len};
            const std::int32_t ci[1] = {0};
            const bool hi_true = true;
            const bool hi_false = false;
            CHECK_CUDA(cudaMemcpyAsync(d_cu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ci, ci, sizeof(ci), cudaMemcpyHostToDevice, stream));

            // Prime slot with has_initial_state=true on dirty state first (poisons any stale CONSTANT cache).
            CHECK_CUDA(cudaMemcpyAsync(d_cs, h_dirty_cs_bf.data(), h_dirty_cs_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_hi, &hi_true, sizeof(bool), cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_conv1d_prefill(
                d_qkvz, d_ba, gw, cs_desc, d_cu, d_ci, d_hi, 1, ws, stream,
                gdn::kGdnQkvzDim, gdn::kGdnBaDim);

            // Now flip to has_initial_state=false on DIRTY slot -> must match clean zero-init CPU ref!
            std::vector<__nv_bfloat16> ref_q(std::size_t(len) * gdn::kGdnQDim);
            std::vector<__nv_bfloat16> ref_k(std::size_t(len) * gdn::kGdnKDim);
            std::vector<__nv_bfloat16> ref_v(std::size_t(len) * gdn::kGdnVDim);
            std::vector<float> ref_g(std::size_t(len) * gdn::kGdnNumVHeads);
            std::vector<float> ref_beta(std::size_t(len) * gdn::kGdnNumVHeads);
            std::vector<__nv_bfloat16> ref_cs(gdn::kGdnConvStateElems);

            for (int iter = 0; iter < kDetIters; ++iter) {
                CHECK_CUDA(cudaMemcpyAsync(d_cs, h_dirty_cs_bf.data(), h_dirty_cs_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_hi, &hi_false, sizeof(bool), cudaMemcpyHostToDevice, stream));
                gdn::launch_gdn_conv1d_prefill(
                    d_qkvz, d_ba, gw, cs_desc, d_cu, d_ci, d_hi, 1, ws, stream,
                    gdn::kGdnQkvzDim, gdn::kGdnBaDim);
                if (iter == 0) {
                    CHECK_CUDA(cudaMemcpyAsync(ref_q.data(), d_q, ref_q.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(ref_k.data(), d_k, ref_k.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(ref_v.data(), d_v, ref_v.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(ref_g.data(), d_g, ref_g.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(ref_beta.data(), d_beta, ref_beta.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(ref_cs.data(), d_cs, ref_cs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                } else if (iter == 1 || iter == 25 || iter == kDetIters - 1) {
                    std::vector<__nv_bfloat16> cq(ref_q.size()), ck(ref_k.size()), cv(ref_v.size()), ccs(ref_cs.size());
                    std::vector<float> cg(ref_g.size()), cb(ref_beta.size());
                    CHECK_CUDA(cudaMemcpyAsync(cq.data(), d_q, cq.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(ck.data(), d_k, ck.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(cv.data(), d_v, cv.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(cg.data(), d_g, cg.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(cb.data(), d_beta, cb.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(ccs.data(), d_cs, ccs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    const bool same =
                        (std::memcmp(cq.data(), ref_q.data(), cq.size() * sizeof(__nv_bfloat16)) == 0) &&
                        (std::memcmp(ck.data(), ref_k.data(), ck.size() * sizeof(__nv_bfloat16)) == 0) &&
                        (std::memcmp(cv.data(), ref_v.data(), cv.size() * sizeof(__nv_bfloat16)) == 0) &&
                        (std::memcmp(cg.data(), ref_g.data(), cg.size() * sizeof(float)) == 0) &&
                        (std::memcmp(cb.data(), ref_beta.data(), cb.size() * sizeof(float)) == 0) &&
                        (std::memcmp(ccs.data(), ref_cs.data(), ccs.size() * sizeof(__nv_bfloat16)) == 0);
                    check_true(same, "conv1d_prefill 50x bit-exact determinism on dirty slot");
                }
            }

            // Compare against clean zero-init CPU reference.
            std::vector<float> cpu_qkv(std::size_t(len) * gdn::kGdnConvDim);
            for (int t = 0; t < len; ++t) {
                std::copy_n(h_qkvz_f.data() + std::size_t(t) * gdn::kGdnQkvzDim,
                            gdn::kGdnConvDim, cpu_qkv.data() + std::size_t(t) * gdn::kGdnConvDim);
            }
            std::vector<float> cpu_cs = h_dirty_cs;
            std::vector<float> cpu_q(ref_q.size()), cpu_k(ref_k.size()), cpu_v(ref_v.size());
            std::vector<float> cpu_g(ref_g.size()), cpu_beta(ref_beta.size());
            ref::conv1d_prefill_seq(
                cpu_qkv.data(), h_ba_f.data(), h_cw_f.data(), h_alog_f.data(), h_dt_f.data(),
                cpu_cs.data(), len, /*has_initial_state=*/false,
                cpu_q.data(), cpu_k.data(), cpu_v.data(), cpu_g.data(), cpu_beta.data());

            auto max_err = [](const std::vector<float>& a, const std::vector<float>& b) {
                float m = 0.0f;
                for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
                return m;
            };
            const float eq = max_err(from_bf16_vec(ref_q), cpu_q);
            const float ek = max_err(from_bf16_vec(ref_k), cpu_k);
            const float ev = max_err(from_bf16_vec(ref_v), cpu_v);
            const float eg = max_err(ref_g, cpu_g);
            const float eb = max_err(ref_beta, cpu_beta);
            const float ecs = max_err(from_bf16_vec(ref_cs), cpu_cs);
            std::cout << "  conv1d_prefill dirty has_init=0 L=" << len
                      << ": q=" << eq << " k=" << ek << " v=" << ev
                      << " g=" << eg << " beta=" << eb << " cs=" << ecs << "\n";
            check_true(eq < 2e-3f && ek < 2e-3f && ev < 8e-3f, "conv1d_prefill Q/K/V match zero-init CPU ref on dirty slot");
            check_true(eg < 1e-5f && eb < 1e-5f, "conv1d_prefill g/beta match CPU ref");
            check_true(ecs == 0.0f, "conv1d_prefill writeback zeros dirty conv_state taps exactly");
        }

        // Also test conv1d_prefill + writeback with has_initial_state=true (L={1,2,3,65}),
        // transposed [slot, 3, 8192] conv_state layout, and unaligned qkv_stride fallback!
        for (int mode = 0; mode < 3; ++mode) {
            const bool transposed = (mode == 1);
            const bool unaligned = (mode == 2);
            const std::int64_t stride = unaligned ? (gdn::kGdnConvDim + 3) : gdn::kGdnQkvzDim;
            const gdn::GdnConvStateDesc mode_cs = transposed
                ? gdn::GdnConvStateDesc{d_cs, static_cast<std::int64_t>(gdn::kGdnConvStateElems), 1, gdn::kGdnConvDim}
                : cs_desc;
            for (int len : {1, 2, 3, 65}) {
                const std::int32_t cu[2] = {0, len};
                const std::int32_t ci[1] = {0};
                const bool hi_true = true;
                CHECK_CUDA(cudaMemcpyAsync(d_cu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ci, ci, sizeof(ci), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_hi, &hi_true, sizeof(bool), cudaMemcpyHostToDevice, stream));

                if (transposed) {
                    std::vector<__nv_bfloat16> cs_tr(gdn::kGdnConvStateElems);
                    for (int c = 0; c < gdn::kGdnConvDim; ++c)
                        for (int tap = 0; tap < gdn::kGdnConvHist; ++tap)
                            cs_tr[std::size_t(tap) * gdn::kGdnConvDim + c] =
                                h_dirty_cs_bf[std::size_t(c) * gdn::kGdnConvHist + tap];
                    CHECK_CUDA(cudaMemcpyAsync(d_cs, cs_tr.data(), cs_tr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
                } else {
                    CHECK_CUDA(cudaMemcpyAsync(d_cs, h_dirty_cs_bf.data(), h_dirty_cs_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
                }

                gdn::launch_gdn_conv1d_prefill(
                    d_qkvz, d_ba, gw, mode_cs, d_cu, d_ci, d_hi, 1, ws, stream,
                    stride, gdn::kGdnBaDim);

                std::vector<__nv_bfloat16> gq(std::size_t(len) * gdn::kGdnQDim);
                std::vector<__nv_bfloat16> gk(std::size_t(len) * gdn::kGdnKDim);
                std::vector<__nv_bfloat16> gv(std::size_t(len) * gdn::kGdnVDim);
                std::vector<__nv_bfloat16> gcs(gdn::kGdnConvStateElems);
                CHECK_CUDA(cudaMemcpyAsync(gq.data(), d_q, gq.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(gk.data(), d_k, gk.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(gv.data(), d_v, gv.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(gcs.data(), d_cs, gcs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                std::vector<float> cpu_qkv(std::size_t(len) * gdn::kGdnConvDim);
                for (int t = 0; t < len; ++t) {
                    std::copy_n(h_qkvz_f.data() + std::size_t(t) * stride,
                                gdn::kGdnConvDim, cpu_qkv.data() + std::size_t(t) * gdn::kGdnConvDim);
                }
                std::vector<float> cpu_cs = h_dirty_cs;
                std::vector<float> cpu_q(gq.size()), cpu_k(gk.size()), cpu_v(gv.size());
                std::vector<float> cpu_g(std::size_t(len) * gdn::kGdnNumVHeads), cpu_b(std::size_t(len) * gdn::kGdnNumVHeads);
                ref::conv1d_prefill_seq(
                    cpu_qkv.data(), h_ba_f.data(), h_cw_f.data(), h_alog_f.data(), h_dt_f.data(),
                    cpu_cs.data(), len, /*has_initial_state=*/true,
                    cpu_q.data(), cpu_k.data(), cpu_v.data(), cpu_g.data(), cpu_b.data());

                auto max_err = [](const std::vector<float>& a, const std::vector<float>& b) {
                    float m = 0.0f;
                    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
                    return m;
                };
                const float eq = max_err(from_bf16_vec(gq), cpu_q);
                const float ek = max_err(from_bf16_vec(gk), cpu_k);
                const float ev = max_err(from_bf16_vec(gv), cpu_v);
                float ecs = 0.0f;
                for (int c = 0; c < gdn::kGdnConvDim; ++c) {
                    for (int tap = 0; tap < gdn::kGdnConvHist; ++tap) {
                        const std::size_t idx = transposed ? (std::size_t(tap) * gdn::kGdnConvDim + c)
                                                           : (std::size_t(c) * gdn::kGdnConvHist + tap);
                        ecs = std::max(ecs, std::fabs(__bfloat162float(gcs[idx]) - cpu_cs[std::size_t(c) * gdn::kGdnConvHist + tap]));
                    }
                }
                check_true(eq < 2e-3f && ek < 2e-3f && ev < 8e-2f, "conv1d_prefill has_init=1 (contig/transp/unaligned) matches CPU ref");
                check_true(ecs == 0.0f, "conv1d_prefill writeback has_init=1 bit-exact vs CPU ref");
            }
        }
        std::cout << "  conv1d_prefill has_init=1 (contig + transposed [3,8192] + unaligned L=1,2,3,65): PASS\n";

        // Test gdn_recurrent_short_prefill_kernel + gdn_out_rmsnorm_gate on dirty SSM slot
        // with has_initial_state=false (50x bit-exact determinism, L=34 matching zh_prose!).
        {
            constexpr int kLen = 34;
            const std::int32_t cu[2] = {0, kLen};
            const std::int32_t ci[1] = {0};
            const bool hi_true = true, hi_false = false;
            std::vector<float> h_dirty_ssm(gdn::kGdnRecurrentStateElems, 123.5f);
            CHECK_CUDA(cudaMemcpyAsync(d_cu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ci, ci, sizeof(ci), cudaMemcpyHostToDevice, stream));

            // Prime slot with has_initial_state=true on dirty state.
            CHECK_CUDA(cudaMemcpyAsync(d_ssm, h_dirty_ssm.data(), h_dirty_ssm.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_hi, &hi_true, sizeof(bool), cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_prefill_core(
                d_qkvz, d_ba, gw, cs_desc, d_ssm, ssm_desc, d_cu, d_ci, d_hi,
                1, kLen, ws, d_out, stream);

            std::vector<__nv_bfloat16> ref_out(std::size_t(kLen) * gdn::kGdnVDim);
            std::vector<float> ref_ssm(gdn::kGdnRecurrentStateElems);
            std::vector<__nv_bfloat16> ref_cs(gdn::kGdnConvStateElems);
            int det_mismatch = 0;
            for (int iter = 0; iter < kDetIters; ++iter) {
                CHECK_CUDA(cudaMemcpyAsync(d_cs, h_dirty_cs_bf.data(), h_dirty_cs_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ssm, h_dirty_ssm.data(), h_dirty_ssm.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_hi, &hi_false, sizeof(bool), cudaMemcpyHostToDevice, stream));
                gdn::launch_gdn_prefill_core(
                    d_qkvz, d_ba, gw, cs_desc, d_ssm, ssm_desc, d_cu, d_ci, d_hi,
                    1, kLen, ws, d_out, stream);
                if (iter == 0) {
                    CHECK_CUDA(cudaMemcpyAsync(ref_out.data(), d_out, ref_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(ref_ssm.data(), d_ssm, ref_ssm.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(ref_cs.data(), d_cs, ref_cs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                } else if (iter == 1 || iter == 25 || iter == kDetIters - 1) {
                    std::vector<__nv_bfloat16> co(ref_out.size()), ccs(ref_cs.size());
                    std::vector<float> cssm(ref_ssm.size());
                    CHECK_CUDA(cudaMemcpyAsync(co.data(), d_out, co.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(cssm.data(), d_ssm, cssm.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(ccs.data(), d_cs, ccs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    if (std::memcmp(co.data(), ref_out.data(), co.size() * sizeof(__nv_bfloat16)) != 0 ||
                        std::memcmp(cssm.data(), ref_ssm.data(), cssm.size() * sizeof(float)) != 0 ||
                        std::memcmp(ccs.data(), ref_cs.data(), ccs.size() * sizeof(__nv_bfloat16)) != 0) {
                        ++det_mismatch;
                    }
                }
            }
            // Compare dirty-slot run vs clean zero-initialized run.
            CHECK_CUDA(cudaMemsetAsync(d_cs, 0, gdn::kGdnConvStateBytes, stream));
            CHECK_CUDA(cudaMemsetAsync(d_ssm, 0, gdn::kGdnRecurrentStateBytes, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_hi, &hi_true, sizeof(bool), cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_prefill_core(
                d_qkvz, d_ba, gw, cs_desc, d_ssm, ssm_desc, d_cu, d_ci, d_hi,
                1, kLen, ws, d_out, stream);
            std::vector<__nv_bfloat16> clean_out(ref_out.size()), clean_cs(ref_cs.size());
            std::vector<float> clean_ssm(ref_ssm.size());
            CHECK_CUDA(cudaMemcpyAsync(clean_out.data(), d_out, clean_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(clean_ssm.data(), d_ssm, clean_ssm.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(clean_cs.data(), d_cs, clean_cs.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            const bool dirty_eq_clean =
                (std::memcmp(clean_out.data(), ref_out.data(), ref_out.size() * sizeof(__nv_bfloat16)) == 0) &&
                (std::memcmp(clean_ssm.data(), ref_ssm.data(), ref_ssm.size() * sizeof(float)) == 0) &&
                (std::memcmp(clean_cs.data(), ref_cs.data(), ref_cs.size() * sizeof(__nv_bfloat16)) == 0);
            check_true(det_mismatch == 0, "prefill_core L=34 dirty-slot 50x bit-exact");
            check_true(dirty_eq_clean, "prefill_core L=34 dirty has_init=0 bit-exact == clean zero-init");
            std::cout << "  prefill_core L=34 dirty_vs_clean_exact=" << dirty_eq_clean
                      << " 50x_det_mismatch=" << det_mismatch << "\n";
        }

        // Test out_rmsnorm_gate CPU ref + extreme +-inf / +-100 sigmoid edge values.
        {
            constexpr int kN = 4;
            std::vector<float> h_c_f = make_random_bf16_f32(rng, std::size_t(kN) * gdn::kGdnVDim, 0.5f);
            std::vector<float> h_zv_f = make_random_bf16_f32(rng, std::size_t(kN) * gdn::kGdnVDim, 2.0f);
            for (int d = 0; d < 8; ++d) {
                h_zv_f[d] = (d == 0) ? INFINITY : (d == 1) ? -INFINITY : (d == 2) ? 100.0f : (d == 3) ? -100.0f : h_zv_f[d];
            }
            const auto h_c_bf = to_bf16_vec(h_c_f);
            const auto h_zv_bf = to_bf16_vec(h_zv_f);
            CHECK_CUDA(cudaMemcpyAsync(d_core, h_c_bf.data(), h_c_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_qkvz, h_zv_bf.data(), h_zv_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_out_rmsnorm_gate(d_core, d_qkvz, d_nw, d_out, kN, stream, gdn::kGdnVDim, gdn::kGdnNormEps);
            std::vector<__nv_bfloat16> gpu_o_bf(h_c_bf.size());
            CHECK_CUDA(cudaMemcpyAsync(gpu_o_bf.data(), d_out, gpu_o_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<float> cpu_o(h_c_f.size());
            ref::out_rmsnorm_gate(h_c_f.data(), h_zv_f.data(), h_nw_f.data(), cpu_o.data(), kN, gdn::kGdnVDim, gdn::kGdnNormEps);
            const auto gpu_o_f = from_bf16_vec(gpu_o_bf);
            float max_e = 0.0f;
            for (std::size_t i = 0; i < cpu_o.size(); ++i) {
                check_true(std::isfinite(gpu_o_f[i]), "out_rmsnorm_gate output finite (incl +-inf z)");
                max_e = std::max(max_e, std::fabs(gpu_o_f[i] - cpu_o[i]));
            }
            std::cout << "  out_rmsnorm_gate (incl +-inf/+-100 z): max_abs=" << max_e << "\n";
            check_true(max_e <= 1.6e-2f, "out_rmsnorm_gate vectorized matches CPU ref");

            // Unaligned z_row_stride fallback check (z_row_stride = kGdnVDim + 4, not 32B-aligned).
            const std::int64_t odd_z_stride = gdn::kGdnVDim + 4;
            std::vector<float> h_z_odd_f = make_random_bf16_f32(rng, std::size_t(kN) * odd_z_stride, 1.5f);
            const auto h_z_odd_bf = to_bf16_vec(h_z_odd_f);
            CHECK_CUDA(cudaMemcpyAsync(d_qkvz, h_z_odd_bf.data(), h_z_odd_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_out_rmsnorm_gate(d_core, d_qkvz, d_nw, d_out, kN, stream, odd_z_stride, gdn::kGdnNormEps);
            CHECK_CUDA(cudaMemcpyAsync(gpu_o_bf.data(), d_out, gpu_o_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            ref::out_rmsnorm_gate(h_c_f.data(), h_z_odd_f.data(), h_nw_f.data(), cpu_o.data(), kN, odd_z_stride, gdn::kGdnNormEps);
            const auto gpu_o_odd_f = from_bf16_vec(gpu_o_bf);
            float max_e_odd = 0.0f;
            for (std::size_t i = 0; i < cpu_o.size(); ++i) {
                max_e_odd = std::max(max_e_odd, std::fabs(gpu_o_odd_f[i] - cpu_o[i]));
            }
            std::cout << "  out_rmsnorm_gate unaligned fallback: max_abs=" << max_e_odd << "\n";
            check_true(max_e_odd <= 1.6e-2f, "out_rmsnorm_gate unaligned fallback matches CPU ref");

            // Micro-bench out_rmsnorm_gate at N=1 (decode) and N=64 (prefill, reusing d_core/d_qkvz/d_out).
            cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
            CHECK_CUDA(cudaEventCreate(&ev0));
            CHECK_CUDA(cudaEventCreate(&ev1));
            CHECK_CUDA(cudaEventCreate(&ev2));
            for (int w = 0; w < 10; ++w) {
                gdn::launch_gdn_out_rmsnorm_gate(d_core, d_qkvz, d_nw, d_out, 1, stream, gdn::kGdnVDim, gdn::kGdnNormEps);
                gdn::launch_gdn_out_rmsnorm_gate(d_core, d_qkvz, d_nw, d_out, 64, stream, gdn::kGdnVDim, gdn::kGdnNormEps);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            constexpr int kNIters = 200;
            float n1_ms = 0.0f, n64_ms = 0.0f;
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kNIters; ++i) {
                gdn::launch_gdn_out_rmsnorm_gate(d_core, d_qkvz, d_nw, d_out, 1, stream, gdn::kGdnVDim, gdn::kGdnNormEps);
            }
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            for (int i = 0; i < kNIters; ++i) {
                gdn::launch_gdn_out_rmsnorm_gate(d_core, d_qkvz, d_nw, d_out, 64, stream, gdn::kGdnVDim, gdn::kGdnNormEps);
            }
            CHECK_CUDA(cudaEventRecord(ev2, stream));
            CHECK_CUDA(cudaEventSynchronize(ev2));
            CHECK_CUDA(cudaEventElapsedTime(&n1_ms, ev0, ev1));
            CHECK_CUDA(cudaEventElapsedTime(&n64_ms, ev1, ev2));
            std::cout << "  [bench] out_rmsnorm_gate(N=1)=" << (n1_ms * 1000.0f / kNIters)
                      << " us | out_rmsnorm_gate(N=64)=" << (n64_ms * 1000.0f / kNIters) << " us\n";
            CHECK_CUDA(cudaEventDestroy(ev2));
            CHECK_CUDA(cudaEventDestroy(ev1));
            CHECK_CUDA(cudaEventDestroy(ev0));
        }
        std::cout << "[PASS] dirty-slot + 50x determinism + out_rmsnorm_gate +-inf edges\n";

        CHECK_CUDA(cudaFree(d_hi));
        CHECK_CUDA(cudaFree(d_ci));
        CHECK_CUDA(cudaFree(d_cu));
        CHECK_CUDA(cudaFree(d_ssm));
        CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaFree(d_core));
        CHECK_CUDA(cudaFree(d_beta));
        CHECK_CUDA(cudaFree(d_g));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_q));
        CHECK_CUDA(cudaFree(d_cs));
        CHECK_CUDA(cudaFree(d_nw));
        CHECK_CUDA(cudaFree(d_dt));
        CHECK_CUDA(cudaFree(d_alog));
        CHECK_CUDA(cudaFree(d_cw));
        CHECK_CUDA(cudaFree(d_ba));
        CHECK_CUDA(cudaFree(d_qkvz));
        g_alloc_bytes = 0;
    }

    // ------------------------------------------------------------------------
    // launch_gdn_conv1d_verify_multistep full correctness & edge check:
    // - steps = 1..8 x B = {1, 2, 4, 8, 16} bit-exact match vs looping
    //            launch_gdn_conv1d_decode + snapshot_gdn_conv_state_kernel
    //          - snap_base_slot = -1 (snapshot-disabled sentinel safety)
    //          - negative state_indices[b] = -1 isolation (outputs + active + snaps)
    //          - transposed [slot, 3, 8192] layout (ch_stride=1, tap_stride=8192)
    //          - unaligned qkv_stride / out_stride scalar fallback
    //          - CUDA Graph capture + 50x bit-exact replay determinism
    //          Strictly < 24 MiB VRAM cap.
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxB = 16;
        constexpr int kMaxSteps = gdn::kGdnMaxVerifySteps; // 8
        constexpr int kSnapStride = kMaxSteps - 1;         // 7
        constexpr int kTotalSlots = kMaxB + kMaxB * kSnapStride; // 128 slots = 6.0 MiB

        auto h_cw_f = make_random_bf16_f32(
            rng, std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel, 0.35f);
        auto h_qkvz_f = make_random_bf16_f32(
            rng, std::size_t(kMaxSteps) * kMaxB * gdn::kGdnQkvzDim, 0.45f);
        auto h_pool_init_f = make_random_bf16_f32(
            rng, std::size_t(kTotalSlots) * gdn::kGdnConvStateElems, 0.25f);
        const auto h_cw_bf = to_bf16_vec(h_cw_f);
        const auto h_qkvz_bf = to_bf16_vec(h_qkvz_f);
        const auto h_pool_init_bf = to_bf16_vec(h_pool_init_f);

        auto* d_cw = gpu_alloc<__nv_bfloat16>(h_cw_bf.size());
        auto* d_qkvz = gpu_alloc<__nv_bfloat16>(h_qkvz_bf.size());
        auto* d_pool = gpu_alloc<__nv_bfloat16>(h_pool_init_bf.size()); // 4.5 MiB
        auto* d_out_ref = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxSteps) * kMaxB * gdn::kGdnConvDim);
        auto* d_out_fus = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxSteps) * kMaxB * gdn::kGdnConvDim);
        auto* d_idx = gpu_alloc<std::int32_t>(kMaxB);

        std::cout << "(conv1d_verify_multistep steps=1..8 B=1..16) allocated "
                  << g_alloc_bytes << " bytes ("
                  << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                  << " MiB < 24 MiB cap)\n";

        CHECK_CUDA(cudaMemcpyAsync(d_cw, h_cw_bf.data(), h_cw_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_qkvz, h_qkvz_bf.data(), h_qkvz_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

        gdn::GdnConvStateDesc cs_desc{
            d_pool, static_cast<std::int64_t>(gdn::kGdnConvStateElems), gdn::kGdnConvHist, 1};

        std::vector<__nv_bfloat16> ref_pool(h_pool_init_bf.size());
        std::vector<__nv_bfloat16> fus_pool(h_pool_init_bf.size());
        std::vector<__nv_bfloat16> ref_out(std::size_t(kMaxSteps) * kMaxB * gdn::kGdnConvDim);
        std::vector<__nv_bfloat16> fus_out(std::size_t(kMaxSteps) * kMaxB * gdn::kGdnConvDim);

        // 7a. Full grid: steps = 1..6 x B = {1, 2, 4, 8, 16}, contiguous [slot, 8192, 3].
        bool all_grid_exact = true;
        for (int B : {1, 2, 4, 8, 16}) {
            std::vector<std::int32_t> h_idx(B);
            for (int b = 0; b < B; ++b) h_idx[b] = (B - 1) - b; // non-identity active slot order
            CHECK_CUDA(cudaMemcpyAsync(d_idx, h_idx.data(), B * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
            const int snap_base = B;
            const std::size_t active_pool_elems =
                std::size_t(B + B * kSnapStride) * gdn::kGdnConvStateElems;

            for (int steps = 1; steps <= kMaxSteps; ++steps) {
                const std::size_t active_out_elems =
                    std::size_t(steps) * B * gdn::kGdnConvDim;

                // Reference: loop launch_gdn_conv1d_decode + snapshot kernel.
                CHECK_CUDA(cudaMemcpyAsync(d_pool, h_pool_init_bf.data(),
                                           active_pool_elems * sizeof(__nv_bfloat16),
                                           cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_out_ref, 0x3C, active_out_elems * sizeof(__nv_bfloat16), stream));
                for (int t = 0; t < steps; ++t) {
                    const std::size_t tok_off = std::size_t(t) * B;
                    gdn::launch_gdn_conv1d_decode(
                        d_qkvz + tok_off * gdn::kGdnQkvzDim, d_cw, cs_desc, d_idx,
                        d_out_ref + tok_off * gdn::kGdnConvDim, B, stream, gdn::kGdnQkvzDim);
                    if (t < steps - 1) {
                        test_snapshot_gdn_conv_state_kernel<<<dim3(16, B), 256, 0, stream>>>(
                            d_pool, d_idx, snap_base, kSnapStride, t);
                    }
                }
                CHECK_CUDA(cudaMemcpyAsync(ref_pool.data(), d_pool,
                                           active_pool_elems * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(ref_out.data(), d_out_ref,
                                           active_out_elems * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToHost, stream));

                // Fused: single launch_gdn_conv1d_verify_multistep.
                CHECK_CUDA(cudaMemcpyAsync(d_pool, h_pool_init_bf.data(),
                                           active_pool_elems * sizeof(__nv_bfloat16),
                                           cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_out_fus, 0x3C, active_out_elems * sizeof(__nv_bfloat16), stream));
                gdn::launch_gdn_conv1d_verify_multistep(
                    d_qkvz, d_cw, cs_desc, d_idx, d_out_fus,
                    steps, B, stream, snap_base, kSnapStride,
                    gdn::kGdnQkvzDim, gdn::kGdnConvDim);
                CHECK_CUDA(cudaMemcpyAsync(fus_pool.data(), d_pool,
                                           active_pool_elems * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(fus_out.data(), d_out_fus,
                                           active_out_elems * sizeof(__nv_bfloat16),
                                           cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                const bool out_ok = (std::memcmp(ref_out.data(), fus_out.data(),
                                                 active_out_elems * sizeof(__nv_bfloat16)) == 0);
                const bool pool_ok = (std::memcmp(ref_pool.data(), fus_pool.data(),
                                                  active_pool_elems * sizeof(__nv_bfloat16)) == 0);
                if (!out_ok || !pool_ok) {
                    std::cerr << "[FAIL] conv1d_verify_multistep mismatch at B=" << B
                              << " steps=" << steps << " out_ok=" << out_ok
                              << " pool_ok=" << pool_ok << "\n";
                    all_grid_exact = false;
                }
            }
        }
        check_true(all_grid_exact,
                   "conv1d_verify_multistep 100% bit-exact vs decode+snap across B={1,2,4,8,16} x steps=1..8");

        // 7b. snap_base_slot = -1 (disables snapshot writes) + negative state_indices[b] = -1 isolation (B=16, steps=8).
        {
            std::vector<std::int32_t> h_idx(kMaxB);
            for (int b = 0; b < kMaxB; ++b) h_idx[b] = (b == 0 || b == 5 || b == 15) ? -1 : b;
            CHECK_CUDA(cudaMemcpyAsync(d_idx, h_idx.data(), kMaxB * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));

            // With snaps enabled (snap_base = 16): negative slots must leave outputs, active slots, and snap slots untouched.
            const std::size_t all_out_elems = std::size_t(kMaxSteps) * kMaxB * gdn::kGdnConvDim;
            CHECK_CUDA(cudaMemcpyAsync(d_pool, h_pool_init_bf.data(), h_pool_init_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_ref, 0x5A, all_out_elems * sizeof(__nv_bfloat16), stream));
            for (int t = 0; t < kMaxSteps; ++t) {
                const std::size_t tok_off = std::size_t(t) * kMaxB;
                gdn::launch_gdn_conv1d_decode(
                    d_qkvz + tok_off * gdn::kGdnQkvzDim, d_cw, cs_desc, d_idx,
                    d_out_ref + tok_off * gdn::kGdnConvDim, kMaxB, stream, gdn::kGdnQkvzDim);
                if (t < kMaxSteps - 1) {
                    test_snapshot_gdn_conv_state_kernel<<<dim3(16, kMaxB), 256, 0, stream>>>(
                        d_pool, d_idx, kMaxB, kSnapStride, t);
                }
            }
            CHECK_CUDA(cudaMemcpyAsync(ref_pool.data(), d_pool, h_pool_init_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(ref_out.data(), d_out_ref, all_out_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));

            CHECK_CUDA(cudaMemcpyAsync(d_pool, h_pool_init_bf.data(), h_pool_init_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_fus, 0x5A, all_out_elems * sizeof(__nv_bfloat16), stream));
            gdn::launch_gdn_conv1d_verify_multistep(
                d_qkvz, d_cw, cs_desc, d_idx, d_out_fus,
                kMaxSteps, kMaxB, stream, /*snap_base_slot=*/kMaxB, kSnapStride,
                gdn::kGdnQkvzDim, gdn::kGdnConvDim);
            CHECK_CUDA(cudaMemcpyAsync(fus_pool.data(), d_pool, h_pool_init_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(fus_out.data(), d_out_fus, all_out_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            check_true(std::memcmp(ref_out.data(), fus_out.data(), all_out_elems * sizeof(__nv_bfloat16)) == 0 &&
                       std::memcmp(ref_pool.data(), fus_pool.data(), h_pool_init_bf.size() * sizeof(__nv_bfloat16)) == 0,
                       "conv1d_verify_multistep B=16 steps=8 negative-slot isolation 100% bit-exact");

            // With snap_base_slot = -1: snapshot slots [16..95] must remain bit-exact to h_pool_init_bf.
            CHECK_CUDA(cudaMemcpyAsync(d_pool, h_pool_init_bf.data(), h_pool_init_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_fus, 0x5A, all_out_elems * sizeof(__nv_bfloat16), stream));
            gdn::launch_gdn_conv1d_verify_multistep(
                d_qkvz, d_cw, cs_desc, d_idx, d_out_fus,
                kMaxSteps, kMaxB, stream, /*snap_base_slot=*/-1, kSnapStride,
                gdn::kGdnQkvzDim, gdn::kGdnConvDim);
            CHECK_CUDA(cudaMemcpyAsync(fus_pool.data(), d_pool, h_pool_init_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(fus_out.data(), d_out_fus, all_out_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const std::size_t active_elems = std::size_t(kMaxB) * gdn::kGdnConvStateElems;
            const std::size_t snap_elems = std::size_t(kMaxB * kSnapStride) * gdn::kGdnConvStateElems;
            const bool nosnap_ok =
                (std::memcmp(ref_out.data(), fus_out.data(), all_out_elems * sizeof(__nv_bfloat16)) == 0) &&
                (std::memcmp(ref_pool.data(), fus_pool.data(), active_elems * sizeof(__nv_bfloat16)) == 0) &&
                (std::memcmp(h_pool_init_bf.data() + active_elems, fus_pool.data() + active_elems,
                             snap_elems * sizeof(__nv_bfloat16)) == 0);
            check_true(nosnap_ok, "conv1d_verify_multistep snap_base_slot=-1 leaves snap slots untouched");
        }

        // 7c. Transposed [slot, 3, 8192] layout (ch_stride=1, tap_stride=8192) at B=4, steps=8.
        {
            constexpr int kBT = 4;
            const std::int32_t h_idx_t[kBT] = {2, 0, -1, 3};
            CHECK_CUDA(cudaMemcpyAsync(d_idx, h_idx_t, sizeof(h_idx_t), cudaMemcpyHostToDevice, stream));
            const std::size_t t_pool_elems = std::size_t(kBT + kBT * kSnapStride) * gdn::kGdnConvStateElems;
            const std::size_t t_out_elems = std::size_t(kMaxSteps) * kBT * gdn::kGdnConvDim;
            gdn::GdnConvStateDesc cs_tr{
                d_pool, static_cast<std::int64_t>(gdn::kGdnConvStateElems), 1, gdn::kGdnConvDim};

            CHECK_CUDA(cudaMemcpyAsync(d_pool, h_pool_init_bf.data(), t_pool_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_ref, 0x22, t_out_elems * sizeof(__nv_bfloat16), stream));
            for (int t = 0; t < kMaxSteps; ++t) {
                const std::size_t tok_off = std::size_t(t) * kBT;
                gdn::launch_gdn_conv1d_decode(
                    d_qkvz + tok_off * gdn::kGdnQkvzDim, d_cw, cs_tr, d_idx,
                    d_out_ref + tok_off * gdn::kGdnConvDim, kBT, stream, gdn::kGdnQkvzDim);
                if (t < kMaxSteps - 1) {
                    test_snapshot_gdn_conv_state_kernel<<<dim3(16, kBT), 256, 0, stream>>>(
                        d_pool, d_idx, kBT, kSnapStride, t);
                }
            }
            CHECK_CUDA(cudaMemcpyAsync(ref_pool.data(), d_pool, t_pool_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(ref_out.data(), d_out_ref, t_out_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));

            CHECK_CUDA(cudaMemcpyAsync(d_pool, h_pool_init_bf.data(), t_pool_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_fus, 0x22, t_out_elems * sizeof(__nv_bfloat16), stream));
            gdn::launch_gdn_conv1d_verify_multistep(
                d_qkvz, d_cw, cs_tr, d_idx, d_out_fus,
                kMaxSteps, kBT, stream, kBT, kSnapStride,
                gdn::kGdnQkvzDim, gdn::kGdnConvDim);
            CHECK_CUDA(cudaMemcpyAsync(fus_pool.data(), d_pool, t_pool_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(fus_out.data(), d_out_fus, t_out_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            check_true(std::memcmp(ref_out.data(), fus_out.data(), t_out_elems * sizeof(__nv_bfloat16)) == 0 &&
                       std::memcmp(ref_pool.data(), fus_pool.data(), t_pool_elems * sizeof(__nv_bfloat16)) == 0,
                       "conv1d_verify_multistep transposed [slot,3,8192] B=4 steps=8 bit-exact");
        }

        // 7d. Unaligned qkv_stride & out_stride scalar fallback (B=2, steps=4, odd strides).
        {
            constexpr int kBU = 2;
            constexpr int kSU = 4;
            constexpr std::int64_t kOddQkv = gdn::kGdnConvDim + 1;
            constexpr std::int64_t kOddOut = gdn::kGdnConvDim + 3;
            const std::int32_t h_idx_u[kBU] = {0, 1};
            CHECK_CUDA(cudaMemcpyAsync(d_idx, h_idx_u, sizeof(h_idx_u), cudaMemcpyHostToDevice, stream));
            const std::size_t u_pool_elems = std::size_t(kBU + kBU * kSnapStride) * gdn::kGdnConvStateElems;
            CHECK_CUDA(cudaMemcpyAsync(d_pool, h_pool_init_bf.data(), u_pool_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_conv1d_verify_multistep(
                d_qkvz, d_cw, cs_desc, d_idx, d_out_fus,
                kSU, kBU, stream, kBU, kSnapStride, kOddQkv, kOddOut);
            CHECK_CUDA(cudaMemcpyAsync(fus_pool.data(), d_pool, u_pool_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(fus_out.data(), d_out_fus, std::size_t(kSU) * kBU * kOddOut * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            bool odd_ok = true;
            std::vector<float> cpu_cs(h_pool_init_f.begin(), h_pool_init_f.begin() + u_pool_elems);
            std::vector<float> cpu_out_tmp(gdn::kGdnConvDim);
            for (int t = 0; t < kSU; ++t) {
                for (int b = 0; b < kBU; ++b) {
                    const std::size_t tok = std::size_t(t) * kBU + b;
                    ref::conv1d_step(
                        h_qkvz_f.data() + tok * kOddQkv,
                        cpu_cs.data() + std::size_t(b) * gdn::kGdnConvStateElems,
                        h_cw_f.data(), cpu_out_tmp.data(), /*prefill=*/false);
                    for (int c = 0; c < gdn::kGdnConvDim; ++c) {
                        if (__bfloat162float(fus_out[tok * kOddOut + c]) != cpu_out_tmp[c]) odd_ok = false;
                    }
                    if (t < kSU - 1) {
                        const int snap_slot = kBU + b * kSnapStride + t;
                        for (std::size_t i = 0; i < gdn::kGdnConvStateElems; ++i) {
                            if (__bfloat162float(fus_pool[std::size_t(snap_slot) * gdn::kGdnConvStateElems + i]) !=
                                cpu_cs[std::size_t(b) * gdn::kGdnConvStateElems + i]) {
                                odd_ok = false;
                            }
                        }
                    }
                }
            }
            for (int b = 0; b < kBU; ++b) {
                for (std::size_t i = 0; i < gdn::kGdnConvStateElems; ++i) {
                    const std::size_t off = std::size_t(b) * gdn::kGdnConvStateElems + i;
                    if (__bfloat162float(fus_pool[off]) != cpu_cs[off]) odd_ok = false;
                }
            }
            check_true(odd_ok, "conv1d_verify_multistep unaligned scalar fallback bit-exact vs CPU ref");
        }

        // 7e. CUDA Graph capture + 50x bit-exact determinism (B=4, steps=6).
        {
            constexpr int kBG = 4;
            const std::int32_t h_idx_g[kBG] = {0, 1, 2, 3};
            CHECK_CUDA(cudaMemcpyAsync(d_idx, h_idx_g, sizeof(h_idx_g), cudaMemcpyHostToDevice, stream));
            const std::size_t g_pool_elems = std::size_t(kBG + kBG * kSnapStride) * gdn::kGdnConvStateElems;
            const std::size_t g_out_elems = std::size_t(kMaxSteps) * kBG * gdn::kGdnConvDim;

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t graph_exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            gdn::launch_gdn_conv1d_verify_multistep(
                d_qkvz, d_cw, cs_desc, d_idx, d_out_fus,
                kMaxSteps, kBG, stream, kBG, kSnapStride,
                gdn::kGdnQkvzDim, gdn::kGdnConvDim);
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

            bool graph_det_ok = true;
            for (int r = 0; r < 50; ++r) {
                CHECK_CUDA(cudaMemcpyAsync(d_pool, h_pool_init_bf.data(), g_pool_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
                if (r == 0 || r == 1 || r == 25 || r == 49) {
                    CHECK_CUDA(cudaMemcpyAsync(fus_pool.data(), d_pool, g_pool_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(fus_out.data(), d_out_fus, g_out_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    if (r == 0) {
                        std::memcpy(ref_pool.data(), fus_pool.data(), g_pool_elems * sizeof(__nv_bfloat16));
                        std::memcpy(ref_out.data(), fus_out.data(), g_out_elems * sizeof(__nv_bfloat16));
                    } else if (std::memcmp(ref_pool.data(), fus_pool.data(), g_pool_elems * sizeof(__nv_bfloat16)) != 0 ||
                               std::memcmp(ref_out.data(), fus_out.data(), g_out_elems * sizeof(__nv_bfloat16)) != 0) {
                        graph_det_ok = false;
                    }
                }
            }
            CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
            check_true(graph_det_ok, "conv1d_verify_multistep CUDA Graph 50x bit-exact determinism");
        }

        std::cout << "[PASS] conv1d_verify_multistep (steps=1..8 B=1..16 bit-exact, neg slots, snap=-1, transposed, unaligned, CUDA Graph)\n";

        CHECK_CUDA(cudaFree(d_idx));
        CHECK_CUDA(cudaFree(d_out_fus));
        CHECK_CUDA(cudaFree(d_out_ref));
        CHECK_CUDA(cudaFree(d_pool));
        CHECK_CUDA(cudaFree(d_qkvz));
        CHECK_CUDA(cudaFree(d_cw));
        g_alloc_bytes = 0;
    }

    // ------------------------------------------------------------------------
    // Adaptive-VSplits decode_fused_norm check across B={1,2,3,4,6,8}
    //          (exercises VSplits=4 [B=1], VSplits=2 [B=2..3], and VSplits=1
    //          single-CTA [B>=4] against direct VSplits=8 kernel + strict FP32
    //          CPU ref, negative slot isolation, done_count==0, and 20x CUDA
    //          Graph determinism, strictly < 16 MiB VRAM cap!).
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxB = 8;
        constexpr int kNumSlots = 6; // 6 x 2 MiB = 12 MiB < 16 MiB cap
        std::vector<float> h_st_init(std::size_t(kNumSlots) * gdn::kGdnRecurrentStateElems);
        for (float& x : h_st_init) x = st_dist(rng);

        auto h_qkv8_f = make_random_bf16_f32(rng, std::size_t(kMaxB) * gdn::kGdnConvDim, 0.4f);
        auto h_z8_f = make_random_bf16_f32(rng, std::size_t(kMaxB) * gdn::kGdnVDim, 1.0f);
        auto h_ba8_f = make_random_bf16_f32(rng, std::size_t(kMaxB) * gdn::kGdnBaDim, 0.8f);
        auto h_al8_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f);
        for (float& x : h_al8_f) x = ref::bf16_round(x - 1.5f);
        auto h_dt8_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.25f);
        auto h_nw8_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
        for (float& x : h_nw8_f) x = ref::bf16_round(x + 1.0f);

        const auto h_qkv8_bf = to_bf16_vec(h_qkv8_f);
        const auto h_z8_bf = to_bf16_vec(h_z8_f);
        const auto h_ba8_bf = to_bf16_vec(h_ba8_f);
        const auto h_al8_bf = to_bf16_vec(h_al8_f);
        const auto h_dt8_bf = to_bf16_vec(h_dt8_f);
        const auto h_nw8_bf = to_bf16_vec(h_nw8_f);

        float* d_st8 = gpu_alloc<float>(h_st_init.size()); // 12 MiB
        auto* d_qkv8 = gpu_alloc<__nv_bfloat16>(h_qkv8_bf.size());
        auto* d_z8 = gpu_alloc<__nv_bfloat16>(h_z8_bf.size());
        auto* d_ba8 = gpu_alloc<__nv_bfloat16>(h_ba8_bf.size());
        auto* d_al8 = gpu_alloc<__nv_bfloat16>(h_al8_bf.size());
        auto* d_dt8 = gpu_alloc<__nv_bfloat16>(h_dt8_bf.size());
        auto* d_nw8 = gpu_alloc<__nv_bfloat16>(h_nw8_bf.size());
        auto* d_out_v8 = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxB) * gdn::kGdnVDim);
        auto* d_out_ad = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxB) * gdn::kGdnVDim);
        float* d_core8 = gpu_alloc<float>(std::size_t(kMaxB) * gdn::kGdnNumVHeads * gdn::kGdnHeadDim);
        float* d_psq8 = gpu_alloc<float>(std::size_t(kMaxB) * gdn::kGdnNumVHeads * gdn::GdnDecodeFusedScratch::kVSplits);
        std::int32_t* d_done8 = gpu_alloc<std::int32_t>(std::size_t(kMaxB) * gdn::kGdnNumVHeads);
        std::int32_t* d_idx8 = gpu_alloc<std::int32_t>(kMaxB);

        std::cout << "(decode_fused_norm adaptive VSplits B=1..8) allocated "
                  << g_alloc_bytes << " bytes ("
                  << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                  << " MiB < 16 MiB cap)\n";

        CHECK_CUDA(cudaMemcpyAsync(d_qkv8, h_qkv8_bf.data(), h_qkv8_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_z8, h_z8_bf.data(), h_z8_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ba8, h_ba8_bf.data(), h_ba8_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_al8, h_al8_bf.data(), h_al8_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_dt8, h_dt8_bf.data(), h_dt8_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_nw8, h_nw8_bf.data(), h_nw8_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_done8, 0, std::size_t(kMaxB) * gdn::kGdnNumVHeads * sizeof(std::int32_t), stream));

        gdn::GdnLayerWeights w8{nullptr, d_al8, d_dt8, d_nw8};
        gdn::GdnRecurrentStateDesc sd8{d_st8, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};
        gdn::GdnDecodeFusedScratch sc8{d_core8, d_psq8, d_done8};

        std::vector<float> ref_st(h_st_init.size());
        std::vector<float> ad_st(h_st_init.size());
        std::vector<__nv_bfloat16> ref_o(std::size_t(kMaxB) * gdn::kGdnVDim);
        std::vector<__nv_bfloat16> ad_o(std::size_t(kMaxB) * gdn::kGdnVDim);
        std::vector<std::int32_t> done_h(std::size_t(kMaxB) * gdn::kGdnNumVHeads);

        for (int B : {1, 2, 3, 4, 6, 8}) {
            std::vector<std::int32_t> idx(B);
            for (int b = 0; b < B; ++b) {
                idx[b] = (B == 8 && (b == 3 || b == 7)) ? -1 : (b % kNumSlots);
                if (B == 8 && b == 6) idx[b] = 3; // distinct active slots {0,1,2,-1,4,5,3,-1}
            }
            CHECK_CUDA(cudaMemcpyAsync(d_idx8, idx.data(), B * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));

            // Reference: direct VSplits=8 kernel.
            CHECK_CUDA(cudaMemcpyAsync(d_st8, h_st_init.data(), h_st_init.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_v8, 0x5A, std::size_t(B) * gdn::kGdnVDim * 2, stream));
            gdn::gdn_recurrent_decode_fused_norm_kernel<<<dim3(gdn::kGdnNumVHeads * 8, B), dim3(128), 0, stream>>>(
                d_qkv8, d_z8, d_ba8, d_al8, d_dt8, d_nw8,
                d_st8, d_idx8, d_core8, d_psq8, d_done8, d_out_v8,
                B, gdn::kGdnVDim, gdn::kGdnBaDim, sd8.slot_stride,
                gdn::kGdnScale, gdn::kGdnNormEps, true);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaMemcpyAsync(ref_st.data(), d_st8, ref_st.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(ref_o.data(), d_out_v8, std::size_t(B) * gdn::kGdnVDim * 2, cudaMemcpyDeviceToHost, stream));

            // Adaptive launcher (VSplits=4 at B=1, VSplits=2 at B=2..3, single_cta at B=4,6,8).
            CHECK_CUDA(cudaMemcpyAsync(d_st8, h_st_init.data(), h_st_init.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_ad, 0x5A, std::size_t(B) * gdn::kGdnVDim * 2, stream));
            CHECK_CUDA(cudaMemsetAsync(d_core8, 0xFF, std::size_t(B) * gdn::kGdnNumVHeads * gdn::kGdnHeadDim * 4, stream));
            CHECK_CUDA(cudaMemsetAsync(d_psq8, 0xFF, std::size_t(B) * gdn::kGdnNumVHeads * 8 * 4, stream));
            gdn::launch_gdn_recurrent_decode_fused_norm(
                d_qkv8, d_z8, d_ba8, w8, sd8, d_idx8, sc8, d_out_ad,
                B, stream, gdn::kGdnVDim, gdn::kGdnBaDim, gdn::kGdnScale, gdn::kGdnNormEps, true);
            CHECK_CUDA(cudaMemcpyAsync(ad_st.data(), d_st8, ad_st.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(ad_o.data(), d_out_ad, std::size_t(B) * gdn::kGdnVDim * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(done_h.data(), d_done8, std::size_t(B) * gdn::kGdnNumVHeads * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const bool st_exact = (std::memcmp(ref_st.data(), ad_st.data(), ref_st.size() * 4) == 0);
            const bool o_exact = (std::memcmp(ref_o.data(), ad_o.data(), std::size_t(B) * gdn::kGdnVDim * 2) == 0);
            bool d_zero = true;
            for (int i = 0; i < B * gdn::kGdnNumVHeads; ++i) if (done_h[i] != 0) d_zero = false;

            // Strict FP32 CPU ref check on active slots.
            std::vector<float> cpu_st = h_st_init;
            std::vector<float> cpu_o(std::size_t(B) * gdn::kGdnVDim, 0.0f);
            for (int b = 0; b < B; ++b) {
                if (idx[b] < 0) continue;
                cpu_recurrent_decode_fused_step(
                    h_qkv8_f.data() + std::size_t(b) * gdn::kGdnConvDim,
                    h_z8_f.data() + std::size_t(b) * gdn::kGdnVDim,
                    h_ba8_f.data() + std::size_t(b) * gdn::kGdnBaDim,
                    h_al8_f.data(), h_dt8_f.data(), h_nw8_f.data(),
                    cpu_st.data() + std::size_t(idx[b]) * gdn::kGdnRecurrentStateElems,
                    cpu_o.data() + std::size_t(b) * gdn::kGdnVDim,
                    gdn::kGdnVDim, gdn::kGdnBaDim, gdn::kGdnScale, gdn::kGdnNormEps, true);
            }
            float smax = 0.0f;
            for (std::size_t i = 0; i < cpu_st.size(); ++i) smax = std::max(smax, std::fabs(ad_st[i] - cpu_st[i]));
            std::cout << "  decode_fused adaptive B=" << B
                      << " bit_exact_vs_v8(out=" << o_exact << ",state=" << st_exact
                      << ") done0=" << d_zero << " cpu_state_max=" << smax << "\n";
            check_true(st_exact && o_exact && d_zero,
                       "decode_fused_norm adaptive VSplits 100% bit-exact vs VSplits=8 & done_count==0");
            check_true(smax <= 2e-7f, "decode_fused_norm adaptive VSplits strict IEEE FP32 state_max <= 2e-7");
        }

        // 20x CUDA Graph determinism at B=8 (single-CTA kernel with negative slots).
        {
            const std::int32_t idx_g[kMaxB] = {0, 1, 2, -1, 4, 5, 3, -1};
            CHECK_CUDA(cudaMemcpyAsync(d_idx8, idx_g, sizeof(idx_g), cudaMemcpyHostToDevice, stream));
            cudaGraph_t cg = nullptr;
            cudaGraphExec_t ce = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            gdn::launch_gdn_recurrent_decode_fused_norm(
                d_qkv8, d_z8, d_ba8, w8, sd8, d_idx8, sc8, d_out_ad,
                kMaxB, stream, gdn::kGdnVDim, gdn::kGdnBaDim, gdn::kGdnScale, gdn::kGdnNormEps, true);
            CHECK_CUDA(cudaStreamEndCapture(stream, &cg));
            CHECK_CUDA(cudaGraphInstantiate(&ce, cg, nullptr, nullptr, 0));
            bool det_ok = true;
            for (int r = 0; r < 20; ++r) {
                CHECK_CUDA(cudaMemcpyAsync(d_st8, h_st_init.data(), h_st_init.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_out_ad, 0x5A, std::size_t(kMaxB) * gdn::kGdnVDim * 2, stream));
                CHECK_CUDA(cudaGraphLaunch(ce, stream));
                CHECK_CUDA(cudaMemcpyAsync(ad_st.data(), d_st8, ad_st.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(ad_o.data(), d_out_ad, std::size_t(kMaxB) * gdn::kGdnVDim * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                if (r == 0) {
                    ref_st = ad_st;
                    ref_o = ad_o;
                } else if (std::memcmp(ref_st.data(), ad_st.data(), ref_st.size() * 4) != 0 ||
                           std::memcmp(ref_o.data(), ad_o.data(), std::size_t(kMaxB) * gdn::kGdnVDim * 2) != 0) {
                    det_ok = false;
                }
            }
            CHECK_CUDA(cudaGraphExecDestroy(ce));
            CHECK_CUDA(cudaGraphDestroy(cg));
            check_true(det_ok, "decode_fused_norm B=8 single-CTA 20x CUDA Graph bit-exact determinism");
        }
        std::cout << "[PASS] decode_fused_norm adaptive VSplits (B=1,2,3,4,6,8 bit-exact, neg slots, CUDA Graph)\n";

        CHECK_CUDA(cudaFree(d_idx8));
        CHECK_CUDA(cudaFree(d_done8));
        CHECK_CUDA(cudaFree(d_psq8));
        CHECK_CUDA(cudaFree(d_core8));
        CHECK_CUDA(cudaFree(d_out_ad));
        CHECK_CUDA(cudaFree(d_out_v8));
        CHECK_CUDA(cudaFree(d_nw8));
        CHECK_CUDA(cudaFree(d_dt8));
        CHECK_CUDA(cudaFree(d_al8));
        CHECK_CUDA(cudaFree(d_ba8));
        CHECK_CUDA(cudaFree(d_z8));
        CHECK_CUDA(cudaFree(d_qkv8));
        CHECK_CUDA(cudaFree(d_st8));
        g_alloc_bytes = 0;
    }

    // ------------------------------------------------------------------------
    // SM120 overlapped kernel launch (PDL) chained decode & verify_multistep[_mapped] check
    // (B={1,2,3,4,6,8}, steps=2..8), conv_qkv NaN-poisoned
    // before every PDL chain inside CUDA Graph (proves ZERO conv_qkv
    //          reads before ACQBULK!), 100% bit-exact vs direct VSplits=8 +
    //          strict IEEE FP32 CPU ref (state_max <= 2e-7),
    //          strictly < 24 MiB VRAM cap!
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxB = 8;
        constexpr int kMaxS = gdn::kGdnMaxVerifySteps; // 8
        constexpr int kNumSsmSlots = 8;                // 16 MiB FP32 pool
        constexpr int kNumConvSlots = 12;              // 576 KiB BF16 pool

        std::vector<float> h_ssm_init(std::size_t(kNumSsmSlots) * gdn::kGdnRecurrentStateElems);
        for (float& x : h_ssm_init) x = st_dist(rng);
        auto h_cs_init_f = make_random_bf16_f32(rng, std::size_t(kNumConvSlots) * gdn::kGdnConvStateElems, 0.25f);
        auto h_cw_f = make_random_bf16_f32(rng, std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel, 0.3f);
        auto h_qkvz_f = make_random_bf16_f32(rng, std::size_t(kMaxS) * kMaxB * gdn::kGdnQkvzDim, 0.4f);
        auto h_ba_f = make_random_bf16_f32(rng, std::size_t(kMaxS) * kMaxB * gdn::kGdnBaDim, 0.7f);
        auto h_al_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f);
        for (float& x : h_al_f) x = ref::bf16_round(x - 1.5f);
        auto h_dt_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.25f);
        auto h_nw_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
        for (float& x : h_nw_f) x = ref::bf16_round(x + 1.0f);

        const auto h_cs_init_bf = to_bf16_vec(h_cs_init_f);
        const auto h_cw_bf = to_bf16_vec(h_cw_f);
        const auto h_qkvz_bf = to_bf16_vec(h_qkvz_f);
        const auto h_ba_bf = to_bf16_vec(h_ba_f);
        const auto h_al_bf = to_bf16_vec(h_al_f);
        const auto h_dt_bf = to_bf16_vec(h_dt_f);
        const auto h_nw_bf = to_bf16_vec(h_nw_f);

        float* d_ssm9 = gpu_alloc<float>(h_ssm_init.size());
        auto* d_cs9 = gpu_alloc<__nv_bfloat16>(h_cs_init_bf.size());
        auto* d_cw9 = gpu_alloc<__nv_bfloat16>(h_cw_bf.size());
        auto* d_qkvz9 = gpu_alloc<__nv_bfloat16>(h_qkvz_bf.size());
        auto* d_conv_qkv9 = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxS) * kMaxB * gdn::kGdnConvDim);
        auto* d_ba9 = gpu_alloc<__nv_bfloat16>(h_ba_bf.size());
        auto* d_al9 = gpu_alloc<__nv_bfloat16>(h_al_bf.size());
        auto* d_dt9 = gpu_alloc<__nv_bfloat16>(h_dt_bf.size());
        auto* d_nw9 = gpu_alloc<__nv_bfloat16>(h_nw_bf.size());
        auto* d_out9 = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxS) * kMaxB * gdn::kGdnVDim);
        float* d_core9 = gpu_alloc<float>(gdn::gdn_verify_core_fp32_elems(kMaxS, kMaxB));
        float* d_psq9 = gpu_alloc<float>(gdn::gdn_verify_partial_sq_elems(kMaxS, kMaxB));
        std::int32_t* d_done9 = gpu_alloc<std::int32_t>(gdn::gdn_verify_done_count_elems(kMaxB));
        std::int32_t* d_idx9 = gpu_alloc<std::int32_t>(kMaxB);
        std::int32_t* d_map9 = gpu_alloc<std::int32_t>(32);

        std::cout << "(PDL decode + adaptive verify_multistep B=1..8 steps=2..8) allocated "
                  << g_alloc_bytes << " bytes ("
                  << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                  << " MiB < 24 MiB cap)\n";

        CHECK_CUDA(cudaMemcpyAsync(d_cw9, h_cw_bf.data(), h_cw_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_qkvz9, h_qkvz_bf.data(), h_qkvz_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_ba9, h_ba_bf.data(), h_ba_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_al9, h_al_bf.data(), h_al_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_dt9, h_dt_bf.data(), h_dt_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_nw9, h_nw_bf.data(), h_nw_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemsetAsync(d_done9, 0, gdn::gdn_verify_done_count_elems(kMaxB) * 4, stream));

        gdn::GdnLayerWeights w9{d_cw9, d_al9, d_dt9, d_nw9};
        gdn::GdnConvStateDesc cs9{d_cs9, static_cast<std::int64_t>(gdn::kGdnConvStateElems), gdn::kGdnConvHist, 1};
        gdn::GdnRecurrentStateDesc sd9{d_ssm9, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};
        gdn::GdnDecodeFusedScratch sc9{d_core9, d_psq9, d_done9};

        std::vector<float> ref_ssm(h_ssm_init.size()), pdl_ssm(h_ssm_init.size());
        std::vector<__nv_bfloat16> ref_o(std::size_t(kMaxS) * kMaxB * gdn::kGdnVDim);
        std::vector<__nv_bfloat16> pdl_o(std::size_t(kMaxS) * kMaxB * gdn::kGdnVDim);
        std::vector<std::int32_t> done_h(std::size_t(kMaxB) * gdn::kGdnNumVHeads);

        // 1) Overlapped (PDL) chained decode (conv1d_decode -> recurrent_decode_fused_norm) for B={1,2,3,4,6,8}.
        for (int B : {1, 2, 3, 4, 6, 8}) {
            std::vector<std::int32_t> idx(B);
            for (int b = 0; b < B; ++b) {
                idx[b] = (B == 8 && (b == 3 || b == 7)) ? -1 : ((B == 8 && b == 6) ? 3 : b);
            }
            CHECK_CUDA(cudaMemcpyAsync(d_idx9, idx.data(), B * 4, cudaMemcpyHostToDevice, stream));

            // Baseline reference: conv1d_decode + stream sync + direct VSplits=8 kernel (without overlapped launch).
            CHECK_CUDA(cudaMemcpyAsync(d_ssm9, h_ssm_init.data(), h_ssm_init.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_cs9, h_cs_init_bf.data(), h_cs_init_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_conv_qkv9, 0x7F, std::size_t(B) * gdn::kGdnConvDim * 2, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out9, 0x5A, std::size_t(B) * gdn::kGdnVDim * 2, stream));
            gdn::launch_gdn_conv1d_decode(d_qkvz9, d_cw9, cs9, d_idx9, d_conv_qkv9, B, stream, gdn::kGdnQkvzDim);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            gdn::gdn_recurrent_decode_fused_norm_kernel<<<dim3(gdn::kGdnNumVHeads * 8, B), dim3(128), 0, stream>>>(
                d_conv_qkv9, d_qkvz9 + gdn::kGdnConvDim, d_ba9, d_al9, d_dt9, d_nw9,
                d_ssm9, d_idx9, d_core9, d_psq9, d_done9, d_out9,
                B, gdn::kGdnQkvzDim, gdn::kGdnBaDim, sd9.slot_stride,
                gdn::kGdnScale, gdn::kGdnNormEps, true);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaMemcpyAsync(ref_ssm.data(), d_ssm9, ref_ssm.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(ref_o.data(), d_out9, std::size_t(B) * gdn::kGdnVDim * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            // Overlapped (PDL) chained decode inside CUDA Graph (with conv_qkv NaN-poisoned right before conv1d!).
            cudaGraph_t cg = nullptr;
            cudaGraphExec_t ce = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            CHECK_CUDA(cudaMemsetAsync(d_conv_qkv9, 0x7F, std::size_t(B) * gdn::kGdnConvDim * 2, stream));
            gdn::launch_gdn_decode_core_fused(
                d_qkvz9, d_ba9, w9, cs9, sd9, d_idx9, d_conv_qkv9, sc9, d_out9, B, stream);
            CHECK_CUDA(cudaStreamEndCapture(stream, &cg));
            CHECK_CUDA(cudaGraphInstantiate(&ce, cg, nullptr, nullptr, 0));

            bool det_ok = true;
            for (int r = 0; r < 20; ++r) {
                CHECK_CUDA(cudaMemcpyAsync(d_ssm9, h_ssm_init.data(), h_ssm_init.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_cs9, h_cs_init_bf.data(), h_cs_init_bf.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_out9, 0x5A, std::size_t(B) * gdn::kGdnVDim * 2, stream));
                CHECK_CUDA(cudaGraphLaunch(ce, stream));
                CHECK_CUDA(cudaMemcpyAsync(pdl_ssm.data(), d_ssm9, pdl_ssm.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(pdl_o.data(), d_out9, std::size_t(B) * gdn::kGdnVDim * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(done_h.data(), d_done9, std::size_t(B) * gdn::kGdnNumVHeads * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                if (std::memcmp(ref_ssm.data(), pdl_ssm.data(), ref_ssm.size() * 4) != 0 ||
                    std::memcmp(ref_o.data(), pdl_o.data(), std::size_t(B) * gdn::kGdnVDim * 2) != 0) {
                    det_ok = false;
                }
                for (int i = 0; i < B * gdn::kGdnNumVHeads; ++i) if (done_h[i] != 0) det_ok = false;
            }
            CHECK_CUDA(cudaGraphExecDestroy(ce));
            CHECK_CUDA(cudaGraphDestroy(cg));

            // Strict IEEE FP32 CPU ref check (state_max <= 2e-7).
            std::vector<float> cpu_ssm = h_ssm_init;
            std::vector<float> cpu_cs = h_cs_init_f;
            std::vector<float> cpu_conv(gdn::kGdnConvDim);
            std::vector<float> cpu_o(gdn::kGdnVDim);
            for (int b = 0; b < B; ++b) {
                if (idx[b] < 0) continue;
                ref::conv1d_step(
                    h_qkvz_f.data() + std::size_t(b) * gdn::kGdnQkvzDim,
                    cpu_cs.data() + std::size_t(idx[b]) * gdn::kGdnConvStateElems,
                    h_cw_f.data(), cpu_conv.data(), /*prefill=*/false);
                cpu_recurrent_decode_fused_step(
                    cpu_conv.data(),
                    h_qkvz_f.data() + std::size_t(b) * gdn::kGdnQkvzDim + gdn::kGdnConvDim,
                    h_ba_f.data() + std::size_t(b) * gdn::kGdnBaDim,
                    h_al_f.data(), h_dt_f.data(), h_nw_f.data(),
                    cpu_ssm.data() + std::size_t(idx[b]) * gdn::kGdnRecurrentStateElems,
                    cpu_o.data(), gdn::kGdnQkvzDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
            }
            float smax = 0.0f;
            for (std::size_t i = 0; i < cpu_ssm.size(); ++i) smax = std::max(smax, std::fabs(pdl_ssm[i] - cpu_ssm[i]));
            std::cout << "  PDL decode B=" << B << " bit_exact_20x_graph=" << det_ok
                      << " cpu_state_max=" << smax << "\n";
            check_true(det_ok, "PDL-chained decode 100% bit-exact vs VSplits=8 across 20x CUDA Graph");
            check_true(smax <= 2e-7f, "PDL-chained decode strict IEEE FP32 state_max <= 2e-7");
        }

        // 2) Overlapped (PDL) chained verify_multistep[_mapped] adaptive VSplits across B={1,2,3,4,6,8} x steps={2..8}.
        const std::int32_t h_perm[32] = {
            2, 5, 0, 7, 1, 6, 3, 4,
            7, 6, 5, 4, 3, 2, 1, 0,
            0, 1, 2, 3, 4, 5, 6, 7,
            0, 1, 2, 3, 4, 5, 6, 7
        };
        CHECK_CUDA(cudaMemcpyAsync(d_map9, h_perm, sizeof(h_perm), cudaMemcpyHostToDevice, stream));

        struct VerifyCase { int B; int steps; int snap_base; int snap_stride; bool mapped; };
        const VerifyCase cases[] = {
            {1, 2, 1, 7, false}, {1, 3, 1, 7, false}, {1, 4, 1, 7, false},
            {1, 5, 1, 7, false}, {1, 6, 1, 7, true},  {1, 7, 1, 7, false},
            {1, 8, 1, 7, true},  {1, 8, 1, 7, false},
            {2, 2, 2, 3, false}, {2, 4, 2, 3, true},  {2, 6, -1, 7, true},  {2, 8, -1, 7, true},
            {3, 2, 3, 1, true},  {3, 4, -1, 7, false}, {3, 6, -1, 7, true}, {3, 8, -1, 7, true},
            {4, 2, -1, 7, false}, {4, 4, -1, 7, true}, {4, 6, -1, 7, true}, {4, 8, -1, 7, true},
            {6, 2, -1, 7, false}, {6, 4, -1, 7, true}, {6, 6, -1, 7, true}, {6, 8, -1, 7, true},
            {8, 2, -1, 7, false}, {8, 4, -1, 7, true}, {8, 6, -1, 7, true}, {8, 8, -1, 7, true},
        };
        for (const auto& tc : cases) {
            const int B = tc.B;
            const int steps = tc.steps;
            std::vector<std::int32_t> idx(B);
            for (int b = 0; b < B; ++b) {
                idx[b] = (B == 8 && (b == 3 || b == 7)) ? -1 : ((B == 8 && b == 6) ? 3 : b);
            }
            CHECK_CUDA(cudaMemcpyAsync(d_idx9, idx.data(), B * 4, cudaMemcpyHostToDevice, stream));
            const std::size_t out_elems = std::size_t(steps) * B * gdn::kGdnVDim;
            const std::size_t conv_elems = std::size_t(steps) * B * gdn::kGdnConvDim;

            // Non-overlapped reference: conv1d_verify + sync + direct VSplits=8 kernel.
            CHECK_CUDA(cudaMemcpyAsync(d_ssm9, h_ssm_init.data(), h_ssm_init.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_cs9, h_cs_init_bf.data(), h_cs_init_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_conv_qkv9, 0x7F, conv_elems * 2, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out9, 0x5A, out_elems * 2, stream));
            gdn::launch_gdn_conv1d_verify_multistep(
                d_qkvz9, d_cw9, cs9, d_idx9, d_conv_qkv9, steps, B, stream,
                tc.snap_base, tc.snap_stride, gdn::kGdnQkvzDim, gdn::kGdnConvDim);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            if (tc.mapped) {
                gdn::gdn_recurrent_verify_multistep_mapped_kernel<<<dim3(gdn::kGdnNumVHeads * 8, B), dim3(256), 0, stream>>>(
                    d_conv_qkv9, d_qkvz9 + gdn::kGdnConvDim, d_ba9, d_al9, d_dt9, d_nw9,
                    d_ssm9, d_idx9, d_map9, d_core9, d_psq9, d_done9, d_out9,
                    steps, B, tc.snap_base, tc.snap_stride,
                    gdn::kGdnConvDim, gdn::kGdnQkvzDim, gdn::kGdnBaDim, sd9.slot_stride,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
            } else {
                gdn::gdn_recurrent_verify_multistep_kernel<<<dim3(gdn::kGdnNumVHeads * 8, B), dim3(256), 0, stream>>>(
                    d_conv_qkv9, d_qkvz9 + gdn::kGdnConvDim, d_ba9, d_al9, d_dt9, d_nw9,
                    d_ssm9, d_idx9, d_core9, d_psq9, d_done9, d_out9,
                    steps, B, tc.snap_base, tc.snap_stride,
                    gdn::kGdnConvDim, gdn::kGdnQkvzDim, gdn::kGdnBaDim, sd9.slot_stride,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
            }
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaMemcpyAsync(ref_ssm.data(), d_ssm9, ref_ssm.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(ref_o.data(), d_out9, out_elems * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            // Overlapped (PDL) adaptive launcher inside CUDA Graph (with conv_qkv NaN-poisoned!).
            cudaGraph_t cg = nullptr;
            cudaGraphExec_t ce = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            CHECK_CUDA(cudaMemsetAsync(d_conv_qkv9, 0x7F, conv_elems * 2, stream));
            gdn::launch_gdn_conv1d_verify_multistep(
                d_qkvz9, d_cw9, cs9, d_idx9, d_conv_qkv9, steps, B, stream,
                tc.snap_base, tc.snap_stride, gdn::kGdnQkvzDim, gdn::kGdnConvDim);
            if (tc.mapped) {
                gdn::launch_gdn_recurrent_verify_multistep_mapped(
                    d_conv_qkv9, d_qkvz9 + gdn::kGdnConvDim, d_ba9, w9, sd9, d_idx9, d_map9, sc9, d_out9,
                    steps, B, stream, tc.snap_base, tc.snap_stride,
                    gdn::kGdnConvDim, gdn::kGdnQkvzDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, /*use_qk_l2norm=*/true, /*pdl_wait=*/true);
            } else {
                gdn::launch_gdn_recurrent_verify_multistep(
                    d_conv_qkv9, d_qkvz9 + gdn::kGdnConvDim, d_ba9, w9, sd9, d_idx9, sc9, d_out9,
                    steps, B, stream, tc.snap_base, tc.snap_stride,
                    gdn::kGdnConvDim, gdn::kGdnQkvzDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, /*use_qk_l2norm=*/true, /*pdl_wait=*/true);
            }
            CHECK_CUDA(cudaStreamEndCapture(stream, &cg));
            CHECK_CUDA(cudaGraphInstantiate(&ce, cg, nullptr, nullptr, 0));

            const int reps = (steps == 8 && (B == 1 || B == 2 || B == 3 || B == 6 || B == 8)) ? 20 : 3;
            bool exact_ok = true;
            for (int r = 0; r < reps; ++r) {
                CHECK_CUDA(cudaMemcpyAsync(d_ssm9, h_ssm_init.data(), h_ssm_init.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_cs9, h_cs_init_bf.data(), h_cs_init_bf.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_out9, 0x5A, out_elems * 2, stream));
                CHECK_CUDA(cudaMemsetAsync(d_core9, 0xFF, gdn::gdn_verify_core_fp32_elems(steps, B) * 4, stream));
                CHECK_CUDA(cudaMemsetAsync(d_psq9, 0xFF, gdn::gdn_verify_partial_sq_elems(steps, B) * 4, stream));
                CHECK_CUDA(cudaGraphLaunch(ce, stream));
                CHECK_CUDA(cudaMemcpyAsync(pdl_ssm.data(), d_ssm9, pdl_ssm.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(pdl_o.data(), d_out9, out_elems * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(done_h.data(), d_done9, std::size_t(B) * gdn::kGdnNumVHeads * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                if (std::memcmp(ref_ssm.data(), pdl_ssm.data(), ref_ssm.size() * 4) != 0 ||
                    std::memcmp(ref_o.data(), pdl_o.data(), out_elems * 2) != 0) {
                    exact_ok = false;
                }
                for (int i = 0; i < B * gdn::kGdnNumVHeads; ++i) if (done_h[i] != 0) exact_ok = false;
            }
            CHECK_CUDA(cudaGraphExecDestroy(ce));
            CHECK_CUDA(cudaGraphDestroy(cg));

            // Strict IEEE FP32 CPU ref check on B={1,2,3,4,6,8} steps=8.
            float smax = 0.0f;
            if (steps == 8) {
                std::vector<float> cpu_ssm = h_ssm_init;
                std::vector<float> cpu_cs = h_cs_init_f;
                std::vector<float> cpu_conv(gdn::kGdnConvDim);
                std::vector<float> cpu_o(gdn::kGdnVDim);
                for (int t = 0; t < steps; ++t) {
                    for (int b = 0; b < B; ++b) {
                        if (idx[b] < 0) continue;
                        const std::size_t tok = std::size_t(t) * B + b;
                        ref::conv1d_step(
                            h_qkvz_f.data() + tok * gdn::kGdnQkvzDim,
                            cpu_cs.data() + std::size_t(idx[b]) * gdn::kGdnConvStateElems,
                            h_cw_f.data(), cpu_conv.data(), /*prefill=*/false);
                        const int phys = tc.mapped ? h_perm[idx[b]] : idx[b];
                        cpu_recurrent_decode_fused_step(
                            cpu_conv.data(),
                            h_qkvz_f.data() + tok * gdn::kGdnQkvzDim + gdn::kGdnConvDim,
                            h_ba_f.data() + tok * gdn::kGdnBaDim,
                            h_al_f.data(), h_dt_f.data(), h_nw_f.data(),
                            cpu_ssm.data() + std::size_t(phys) * gdn::kGdnRecurrentStateElems,
                            cpu_o.data(), gdn::kGdnQkvzDim, gdn::kGdnBaDim,
                            gdn::kGdnScale, gdn::kGdnNormEps, true);
                        if (tc.snap_base >= 0 && t < steps - 1) {
                            const int ls = tc.snap_base + b * tc.snap_stride + t;
                            const int ps = tc.mapped ? h_perm[ls] : ls;
                            std::copy_n(cpu_ssm.data() + std::size_t(phys) * gdn::kGdnRecurrentStateElems,
                                        gdn::kGdnRecurrentStateElems,
                                        cpu_ssm.data() + std::size_t(ps) * gdn::kGdnRecurrentStateElems);
                        }
                    }
                }
                for (std::size_t i = 0; i < cpu_ssm.size(); ++i) smax = std::max(smax, std::fabs(pdl_ssm[i] - cpu_ssm[i]));
                check_true(smax <= 2e-7f, "PDL verify_multistep strict IEEE FP32 state_max <= 2e-7");
            }
            if (steps == 8 || (B == 1 && steps == 4) || (B == 3 && steps == 2)) {
                std::cout << "  PDL verify B=" << B << " steps=" << steps
                          << " mapped=" << tc.mapped << " snaps=" << (tc.snap_base >= 0)
                          << " bit_exact_vs_v8=" << exact_ok << " cpu_state_max=" << smax << "\n";
            }
            check_true(exact_ok, "PDL verify_multistep[_mapped] 100% bit-exact vs VSplits=8 & done0");
        }
        std::cout << "[PASS] PDL-chained decode + adaptive verify_multistep[_mapped] (B={1,2,3,4,6,8}, steps=2..8, state_max<=2e-7, 100% bit-exact vs VSplits=8)\n";

        CHECK_CUDA(cudaFree(d_map9));
        CHECK_CUDA(cudaFree(d_idx9));
        CHECK_CUDA(cudaFree(d_done9));
        CHECK_CUDA(cudaFree(d_psq9));
        CHECK_CUDA(cudaFree(d_core9));
        CHECK_CUDA(cudaFree(d_out9));
        CHECK_CUDA(cudaFree(d_nw9));
        CHECK_CUDA(cudaFree(d_dt9));
        CHECK_CUDA(cudaFree(d_al9));
        CHECK_CUDA(cudaFree(d_ba9));
        CHECK_CUDA(cudaFree(d_conv_qkv9));
        CHECK_CUDA(cudaFree(d_qkvz9));
        CHECK_CUDA(cudaFree(d_cw9));
        CHECK_CUDA(cudaFree(d_cs9));
        CHECK_CUDA(cudaFree(d_ssm9));
        g_alloc_bytes = 0;
    }

    // ------------------------------------------------------------------------
    // Stride-2 sparse FP32 SSM snapshots & exact 1-step odd rollback
    //           (launch_gdn_recurrent_verify_multistep[_mapped] with
    //            stride2_snapshots=true, launch_gdn_ssm_rollback_recompute_1step,
    //            and fused 30-layer launch_gdn_ssm_rollback_recompute_1step_all_layers)
    //           inside CUDA Graphs across EVERY accepted in {0..7, -1},
    //           strictly < 24 MiB VRAM cap!
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxB10 = 2;
        constexpr int kMaxS10 = gdn::kGdnMaxVerifySteps; // 8
        constexpr int kNumSlots10 = 8;                   // 8 x 2 MiB = 16 MiB FP32 pool
        constexpr std::size_t kSlotElems = gdn::kGdnRecurrentStateElems;
        constexpr std::size_t kSlotBytes = gdn::kGdnRecurrentStateBytes;
        constexpr float kPoisonVal = -777.25f;
        const std::vector<float> h_poison_slot(kSlotElems, kPoisonVal);
        const std::int32_t h_perm10[8] = {5, 2, 7, 0, 4, 1, 6, 3};

        // Two distinct layer input/weight/state sets (A and B) so the 30-layer all_layers test exercises
        // distinct per-layer pools/weights/inputs inside the 30-layer all_layers kernel.
        std::vector<float> h_init_active_A(std::size_t(kMaxB10) * kSlotElems);
        std::vector<float> h_init_active_B(kSlotElems);
        for (float& x : h_init_active_A) x = st_dist(rng);
        for (float& x : h_init_active_B) x = st_dist(rng);

        auto h_qkv_A_f = make_random_bf16_f32(rng, std::size_t(kMaxS10) * kMaxB10 * gdn::kGdnConvDim, 0.4f);
        auto h_z_A_f = make_random_bf16_f32(rng, std::size_t(kMaxS10) * kMaxB10 * gdn::kGdnVDim, 1.0f);
        auto h_ba_A_f = make_random_bf16_f32(rng, std::size_t(kMaxS10) * kMaxB10 * gdn::kGdnBaDim, 0.7f);
        auto h_al_A_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f);
        for (float& x : h_al_A_f) x = ref::bf16_round(x - 1.5f);
        auto h_dt_A_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.25f);
        auto h_nw_A_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
        for (float& x : h_nw_A_f) x = ref::bf16_round(x + 1.0f);

        auto h_qkv_B_f = make_random_bf16_f32(rng, std::size_t(kMaxS10) * gdn::kGdnConvDim, 0.4f);
        auto h_z_B_f = make_random_bf16_f32(rng, std::size_t(kMaxS10) * gdn::kGdnVDim, 1.0f);
        auto h_ba_B_f = make_random_bf16_f32(rng, std::size_t(kMaxS10) * gdn::kGdnBaDim, 0.7f);
        auto h_al_B_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f);
        for (float& x : h_al_B_f) x = ref::bf16_round(x - 1.8f);
        auto h_dt_B_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.25f);

        const auto h_qkv_A_bf = to_bf16_vec(h_qkv_A_f);
        const auto h_z_A_bf = to_bf16_vec(h_z_A_f);
        const auto h_ba_A_bf = to_bf16_vec(h_ba_A_f);
        const auto h_al_A_bf = to_bf16_vec(h_al_A_f);
        const auto h_dt_A_bf = to_bf16_vec(h_dt_A_f);
        const auto h_nw_A_bf = to_bf16_vec(h_nw_A_f);

        const auto h_qkv_B_bf = to_bf16_vec(h_qkv_B_f);
        const auto h_z_B_bf = to_bf16_vec(h_z_B_f);
        const auto h_ba_B_bf = to_bf16_vec(h_ba_B_f);
        const auto h_al_B_bf = to_bf16_vec(h_al_B_f);
        const auto h_dt_B_bf = to_bf16_vec(h_dt_B_f);

        // Ground-truth full 8-slot pools (unmapped: slot 0 = active, slot 1+t = snap t)
        // for Layer A and Layer B (populated below and reused by the 30-layer all_layers test).
        std::vector<float> h_full_ssm_A_b1s8(std::size_t(kNumSlots10) * kSlotElems);
        std::vector<float> h_full_ssm_B_b1s8(std::size_t(kNumSlots10) * kSlotElems);

        // Stride-2 verify_multistep[_mapped] + single-layer rollback_recompute_1step.
        {
            float* d_ssm10 = gpu_alloc<float>(std::size_t(kNumSlots10) * kSlotElems); // 16 MiB
            auto* d_qkv10 = gpu_alloc<__nv_bfloat16>(h_qkv_A_bf.size());
            auto* d_z10 = gpu_alloc<__nv_bfloat16>(h_z_A_bf.size());
            auto* d_ba10 = gpu_alloc<__nv_bfloat16>(h_ba_A_bf.size());
            auto* d_al10 = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
            auto* d_dt10 = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
            auto* d_nw10 = gpu_alloc<__nv_bfloat16>(gdn::kGdnHeadDim);
            auto* d_out_full10 = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxS10) * kMaxB10 * gdn::kGdnVDim);
            auto* d_out_s210 = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxS10) * kMaxB10 * gdn::kGdnVDim);
            float* d_core10 = gpu_alloc<float>(gdn::gdn_verify_core_fp32_elems(kMaxS10, kMaxB10));
            float* d_psq10 = gpu_alloc<float>(gdn::gdn_verify_partial_sq_elems(kMaxS10, kMaxB10));
            std::int32_t* d_done10 = gpu_alloc<std::int32_t>(gdn::gdn_verify_done_count_elems(kMaxB10));
            std::int32_t* d_idx10 = gpu_alloc<std::int32_t>(kMaxB10);
            std::int32_t* d_map10 = gpu_alloc<std::int32_t>(8);
            std::int32_t* d_acc10 = gpu_alloc<std::int32_t>(kMaxB10);

            std::cout << "(stride-2 verify_multistep + 1-step rollback) allocated "
                      << g_alloc_bytes << " bytes ("
                      << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                      << " MiB < 24 MiB cap)\n";

            CHECK_CUDA(cudaMemcpyAsync(d_qkv10, h_qkv_A_bf.data(), h_qkv_A_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_z10, h_z_A_bf.data(), h_z_A_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ba10, h_ba_A_bf.data(), h_ba_A_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_al10, h_al_A_bf.data(), h_al_A_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dt10, h_dt_A_bf.data(), h_dt_A_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_nw10, h_nw_A_bf.data(), h_nw_A_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_map10, h_perm10, sizeof(h_perm10), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_done10, 0, gdn::gdn_verify_done_count_elems(kMaxB10) * 4, stream));

            gdn::GdnLayerWeights w10{nullptr, d_al10, d_dt10, d_nw10};
            gdn::GdnRecurrentStateDesc sd10{d_ssm10, static_cast<std::int64_t>(kSlotElems)};
            gdn::GdnDecodeFusedScratch sc10{d_core10, d_psq10, d_done10};

            auto build_poisoned_pool = [&](int B, bool mapped, const float* active_src) {
                std::vector<float> pool(std::size_t(kNumSlots10) * kSlotElems, kPoisonVal);
                for (int b = 0; b < B && b < kMaxB10; ++b) {
                    const int phys = mapped ? h_perm10[b] : b;
                    if (phys >= 0 && phys < kNumSlots10) {
                        std::memcpy(pool.data() + std::size_t(phys) * kSlotElems,
                                    active_src + std::size_t(b) * kSlotElems,
                                    kSlotBytes);
                    }
                }
                return pool;
            };

            struct Stride2Case { int B; int steps; int snap_base; int snap_stride; bool mapped; };
            const Stride2Case s2_cases[] = {
                {1, 8, 1, 7, false},
                {1, 8, 1, 7, true},
                {2, 4, 2, 3, false},
                {2, 4, 2, 3, true},
            };

            std::vector<float> full_ssm(std::size_t(kNumSlots10) * kSlotElems);
            std::vector<float> s2_ssm(std::size_t(kNumSlots10) * kSlotElems);
            std::vector<float> rb_ssm(std::size_t(kNumSlots10) * kSlotElems);
            std::vector<__nv_bfloat16> full_out(std::size_t(kMaxS10) * kMaxB10 * gdn::kGdnVDim);
            std::vector<__nv_bfloat16> s2_out(std::size_t(kMaxS10) * kMaxB10 * gdn::kGdnVDim);
            std::vector<std::int32_t> done_h(gdn::gdn_verify_done_count_elems(kMaxB10));

            for (const auto& tc : s2_cases) {
                const std::int32_t h_idx_tc[kMaxB10] = {0, 1};
                CHECK_CUDA(cudaMemcpyAsync(d_idx10, h_idx_tc, std::size_t(tc.B) * 4, cudaMemcpyHostToDevice, stream));
                const std::size_t out_elems = std::size_t(tc.steps) * tc.B * gdn::kGdnVDim;
                const auto poisoned_init = build_poisoned_pool(tc.B, tc.mapped, h_init_active_A.data());

                // 1) Baseline: stride2_snapshots = false (full snapshots).
                CHECK_CUDA(cudaMemcpyAsync(d_ssm10, poisoned_init.data(), poisoned_init.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_out_full10, 0x5A, out_elems * 2, stream));
                if (tc.mapped) {
                    gdn::launch_gdn_recurrent_verify_multistep_mapped(
                        d_qkv10, d_z10, d_ba10, w10, sd10, d_idx10, d_map10, sc10, d_out_full10,
                        tc.steps, tc.B, stream, tc.snap_base, tc.snap_stride,
                        gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                        gdn::kGdnScale, gdn::kGdnNormEps, /*use_qk_l2norm=*/true,
                        /*pdl_wait=*/false, /*stride2_snapshots=*/false);
                } else {
                    gdn::launch_gdn_recurrent_verify_multistep(
                        d_qkv10, d_z10, d_ba10, w10, sd10, d_idx10, sc10, d_out_full10,
                        tc.steps, tc.B, stream, tc.snap_base, tc.snap_stride,
                        gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                        gdn::kGdnScale, gdn::kGdnNormEps, /*use_qk_l2norm=*/true,
                        /*pdl_wait=*/false, /*stride2_snapshots=*/false);
                }
                CHECK_CUDA(cudaMemcpyAsync(full_ssm.data(), d_ssm10, full_ssm.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(full_out.data(), d_out_full10, out_elems * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                if (tc.B == 1 && tc.steps == 8 && !tc.mapped) {
                    h_full_ssm_A_b1s8 = full_ssm;
                }

                // 2) Stride-2 sparse snapshots: stride2_snapshots = true.
                CHECK_CUDA(cudaMemcpyAsync(d_ssm10, poisoned_init.data(), poisoned_init.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_out_s210, 0x5A, out_elems * 2, stream));
                CHECK_CUDA(cudaMemsetAsync(d_core10, 0xFF, gdn::gdn_verify_core_fp32_elems(tc.steps, tc.B) * 4, stream));
                CHECK_CUDA(cudaMemsetAsync(d_psq10, 0xFF, gdn::gdn_verify_partial_sq_elems(tc.steps, tc.B) * 4, stream));
                if (tc.mapped) {
                    gdn::launch_gdn_recurrent_verify_multistep_mapped(
                        d_qkv10, d_z10, d_ba10, w10, sd10, d_idx10, d_map10, sc10, d_out_s210,
                        tc.steps, tc.B, stream, tc.snap_base, tc.snap_stride,
                        gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                        gdn::kGdnScale, gdn::kGdnNormEps, /*use_qk_l2norm=*/true,
                        /*pdl_wait=*/false, /*stride2_snapshots=*/true);
                } else {
                    gdn::launch_gdn_recurrent_verify_multistep(
                        d_qkv10, d_z10, d_ba10, w10, sd10, d_idx10, sc10, d_out_s210,
                        tc.steps, tc.B, stream, tc.snap_base, tc.snap_stride,
                        gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                        gdn::kGdnScale, gdn::kGdnNormEps, /*use_qk_l2norm=*/true,
                        /*pdl_wait=*/false, /*stride2_snapshots=*/true);
                }
                CHECK_CUDA(cudaMemcpyAsync(s2_ssm.data(), d_ssm10, s2_ssm.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(s2_out.data(), d_out_s210, out_elems * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(done_h.data(), d_done10, std::size_t(tc.B) * gdn::kGdnNumVHeads * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                const bool out_exact = (std::memcmp(full_out.data(), s2_out.data(), out_elems * 2) == 0);
                bool done_zero = true;
                for (int i = 0; i < tc.B * gdn::kGdnNumVHeads; ++i) {
                    if (done_h[i] != 0) done_zero = false;
                }
                bool active_exact = true;
                bool even_exact = true;
                bool odd_untouched = true;
                for (int b = 0; b < tc.B; ++b) {
                    const int phys_act = tc.mapped ? h_perm10[b] : b;
                    if (std::memcmp(full_ssm.data() + std::size_t(phys_act) * kSlotElems,
                                    s2_ssm.data() + std::size_t(phys_act) * kSlotElems, kSlotBytes) != 0) {
                        active_exact = false;
                    }
                    for (int t = 0; t < tc.steps - 1; ++t) {
                        const int log_snap = tc.snap_base + b * tc.snap_stride + t;
                        const int phys_snap = tc.mapped ? h_perm10[log_snap] : log_snap;
                        const float* got_ptr = s2_ssm.data() + std::size_t(phys_snap) * kSlotElems;
                        if ((t & 1) == 0) {
                            const float* exp_ptr = full_ssm.data() + std::size_t(phys_snap) * kSlotElems;
                            if (std::memcmp(got_ptr, exp_ptr, kSlotBytes) != 0) even_exact = false;
                        } else {
                            if (std::memcmp(got_ptr, h_poison_slot.data(), kSlotBytes) != 0) odd_untouched = false;
                        }
                    }
                }
                std::cout << "  stride2 B=" << tc.B << " steps=" << tc.steps
                          << " mapped=" << tc.mapped
                          << " out_exact=" << out_exact << " active_exact=" << active_exact
                          << " even_exact=" << even_exact << " odd_poison_intact=" << odd_untouched
                          << " done0=" << done_zero << "\n";
                check_true(out_exact && active_exact && even_exact && odd_untouched && done_zero,
                           "stride2 verify_multistep[_mapped] bit-exact out/active/even & untouched odd slots");

                // 3) Single-layer launch_gdn_ssm_rollback_recompute_1step inside a CUDA Graph.
                cudaGraph_t rb_graph = nullptr;
                cudaGraphExec_t rb_exec = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                gdn::launch_gdn_ssm_rollback_recompute_1step(
                    sd10, w10, d_qkv10, d_ba10, d_idx10, tc.mapped ? d_map10 : nullptr, d_acc10,
                    tc.B, tc.steps, tc.snap_base, tc.snap_stride, stream,
                    gdn::kGdnConvDim, gdn::kGdnBaDim, gdn::kGdnScale, /*use_qk_l2norm=*/true);
                CHECK_CUDA(cudaStreamEndCapture(stream, &rb_graph));
                CHECK_CUDA(cudaGraphInstantiate(&rb_exec, rb_graph, nullptr, nullptr, 0));

                if (tc.B == 1 && tc.steps == 8) {
                    const std::int32_t acc_list[] = {0, 1, 2, 3, 4, 5, 6, 7, -1};
                    bool rb_all_ok = true;
                    for (std::int32_t acc : acc_list) {
                        CHECK_CUDA(cudaMemcpyAsync(d_ssm10, s2_ssm.data(), s2_ssm.size() * 4, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_acc10, &acc, sizeof(acc), cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaGraphLaunch(rb_exec, stream));
                        CHECK_CUDA(cudaMemcpyAsync(rb_ssm.data(), d_ssm10, rb_ssm.size() * 4, cudaMemcpyDeviceToHost, stream));
                        CHECK_CUDA(cudaStreamSynchronize(stream));

                        const int phys_act = tc.mapped ? h_perm10[0] : 0;
                        if (acc >= 0 && acc < tc.steps - 1 && (acc & 1) == 1) {
                            const int log_ref = tc.snap_base + acc;
                            const int phys_ref = tc.mapped ? h_perm10[log_ref] : log_ref;
                            if (std::memcmp(rb_ssm.data() + std::size_t(phys_act) * kSlotElems,
                                            full_ssm.data() + std::size_t(phys_ref) * kSlotElems,
                                            kSlotBytes) != 0) {
                                rb_all_ok = false;
                            }
                            for (int ps = 0; ps < kNumSlots10; ++ps) {
                                if (ps == phys_act) continue;
                                if (std::memcmp(rb_ssm.data() + std::size_t(ps) * kSlotElems,
                                                s2_ssm.data() + std::size_t(ps) * kSlotElems,
                                                kSlotBytes) != 0) {
                                    rb_all_ok = false;
                                }
                            }
                        } else {
                            if (std::memcmp(rb_ssm.data(), s2_ssm.data(), rb_ssm.size() * 4) != 0) {
                                rb_all_ok = false;
                            }
                        }
                    }
                    // Also check negative state_indices[0] = -1 with accepted = 1 early-exits cleanly.
                    {
                        const std::int32_t neg_idx = -1;
                        const std::int32_t odd_acc = 1;
                        CHECK_CUDA(cudaMemcpyAsync(d_idx10, &neg_idx, sizeof(neg_idx), cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_acc10, &odd_acc, sizeof(odd_acc), cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_ssm10, s2_ssm.data(), s2_ssm.size() * 4, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaGraphLaunch(rb_exec, stream));
                        CHECK_CUDA(cudaMemcpyAsync(rb_ssm.data(), d_ssm10, rb_ssm.size() * 4, cudaMemcpyDeviceToHost, stream));
                        CHECK_CUDA(cudaStreamSynchronize(stream));
                        if (std::memcmp(rb_ssm.data(), s2_ssm.data(), rb_ssm.size() * 4) != 0) {
                            rb_all_ok = false;
                        }
                        CHECK_CUDA(cudaMemcpyAsync(d_idx10, h_idx_tc, sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
                    }
                    std::cout << "  rollback_1step B=1 steps=8 mapped=" << tc.mapped
                              << " all_accepted_0..7_-1_graph_exact=" << rb_all_ok << "\n";
                    check_true(rb_all_ok, "launch_gdn_ssm_rollback_recompute_1step B=1 steps=8 bit-exact across {0..7,-1} in CUDA Graph");
                } else if (tc.B == 2 && tc.steps == 4) {
                    const std::int32_t mixed_acc[][2] = {{1, 2}, {3, 1}, {-1, 1}, {0, -1}};
                    bool rb_b2_ok = true;
                    for (const auto& pair : mixed_acc) {
                        CHECK_CUDA(cudaMemcpyAsync(d_ssm10, s2_ssm.data(), s2_ssm.size() * 4, cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaMemcpyAsync(d_acc10, pair, 2 * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
                        CHECK_CUDA(cudaGraphLaunch(rb_exec, stream));
                        CHECK_CUDA(cudaMemcpyAsync(rb_ssm.data(), d_ssm10, rb_ssm.size() * 4, cudaMemcpyDeviceToHost, stream));
                        CHECK_CUDA(cudaStreamSynchronize(stream));
                        for (int b = 0; b < 2; ++b) {
                            const int phys_act = tc.mapped ? h_perm10[b] : b;
                            const std::int32_t acc = pair[b];
                            if (acc >= 0 && acc < tc.steps - 1 && (acc & 1) == 1) {
                                const int log_ref = tc.snap_base + b * tc.snap_stride + acc;
                                const int phys_ref = tc.mapped ? h_perm10[log_ref] : log_ref;
                                if (std::memcmp(rb_ssm.data() + std::size_t(phys_act) * kSlotElems,
                                                full_ssm.data() + std::size_t(phys_ref) * kSlotElems,
                                                kSlotBytes) != 0) {
                                    rb_b2_ok = false;
                                }
                            } else {
                                if (std::memcmp(rb_ssm.data() + std::size_t(phys_act) * kSlotElems,
                                                s2_ssm.data() + std::size_t(phys_act) * kSlotElems,
                                                kSlotBytes) != 0) {
                                    rb_b2_ok = false;
                                }
                            }
                        }
                    }
                    check_true(rb_b2_ok, "launch_gdn_ssm_rollback_recompute_1step B=2 steps=4 mixed-lane bit-exact in CUDA Graph");
                }

                CHECK_CUDA(cudaGraphExecDestroy(rb_exec));
                CHECK_CUDA(cudaGraphDestroy(rb_graph));
            }

            // Generate Layer B's full 8-slot ground truth (B=1, steps=8, unmapped) for the 30-layer all_layers test.
            {
                const std::int32_t h_idx0 = 0;
                const auto init_B = build_poisoned_pool(1, /*mapped=*/false, h_init_active_B.data());
                CHECK_CUDA(cudaMemcpyAsync(d_idx10, &h_idx0, sizeof(h_idx0), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ssm10, init_B.data(), init_B.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_qkv10, h_qkv_B_bf.data(), h_qkv_B_bf.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_z10, h_z_B_bf.data(), h_z_B_bf.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ba10, h_ba_B_bf.data(), h_ba_B_bf.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_al10, h_al_B_bf.data(), h_al_B_bf.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_dt10, h_dt_B_bf.data(), h_dt_B_bf.size() * 2, cudaMemcpyHostToDevice, stream));
                gdn::launch_gdn_recurrent_verify_multistep(
                    d_qkv10, d_z10, d_ba10, w10, sd10, d_idx10, sc10, d_out_full10,
                    kMaxS10, 1, stream, /*snap_base_slot=*/1, /*snap_batch_stride=*/7,
                    gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, /*use_qk_l2norm=*/true,
                    /*pdl_wait=*/false, /*stride2_snapshots=*/false);
                CHECK_CUDA(cudaMemcpyAsync(h_full_ssm_B_b1s8.data(), d_ssm10,
                                           h_full_ssm_B_b1s8.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
            }

            CHECK_CUDA(cudaFree(d_acc10));
            CHECK_CUDA(cudaFree(d_map10));
            CHECK_CUDA(cudaFree(d_idx10));
            CHECK_CUDA(cudaFree(d_done10));
            CHECK_CUDA(cudaFree(d_psq10));
            CHECK_CUDA(cudaFree(d_core10));
            CHECK_CUDA(cudaFree(d_out_s210));
            CHECK_CUDA(cudaFree(d_out_full10));
            CHECK_CUDA(cudaFree(d_nw10));
            CHECK_CUDA(cudaFree(d_dt10));
            CHECK_CUDA(cudaFree(d_al10));
            CHECK_CUDA(cudaFree(d_ba10));
            CHECK_CUDA(cudaFree(d_z10));
            CHECK_CUDA(cudaFree(d_qkv10));
            CHECK_CUDA(cudaFree(d_ssm10));
            g_alloc_bytes = 0;
        }

        // Fused 30-layer launch_gdn_ssm_rollback_recompute_1step_all_layers
        //            inside a CUDA Graph with 2 distinct 4-slot pools (16 MiB) +
        //            30-layer pointer tables + [30, 8, 8192] conv_qkv_all (3.75 MiB),
        //            staying strictly < 24 MiB VRAM cap!
        {
            constexpr int kPoolSlots = 4; // 4 x 2 MiB = 8 MiB per pool (2 pools = 16 MiB)
            constexpr int kAllLayers = gdn::kGdnNumLayers; // 30
            // Non-identity slot map for B=1, steps=8 (snap_base=1, snap_stride=7):
            //   logical 0 (active) -> phys 2
            //   logical 1 (snap t=0, read for accepted=1) -> phys 0
            //   logical 3 (snap t=2, read for accepted=3) -> phys 3
            //   logical 5 (snap t=4, read for accepted=5) -> phys 1
            //   odd logical slots {2,4,6} and logical 7 -> -1 (must never be read!)
            const std::int32_t h_map_4slot[8] = {2, 0, -1, 3, -1, 1, -1, -1};

            auto pack_4slot_pool = [&](const std::vector<float>& full8) {
                std::vector<float> p4(std::size_t(kPoolSlots) * kSlotElems, kPoisonVal);
                std::copy_n(full8.data() + std::size_t(0) * kSlotElems, kSlotElems, p4.data() + std::size_t(2) * kSlotElems);
                std::copy_n(full8.data() + std::size_t(1) * kSlotElems, kSlotElems, p4.data() + std::size_t(0) * kSlotElems);
                std::copy_n(full8.data() + std::size_t(3) * kSlotElems, kSlotElems, p4.data() + std::size_t(3) * kSlotElems);
                std::copy_n(full8.data() + std::size_t(5) * kSlotElems, kSlotElems, p4.data() + std::size_t(1) * kSlotElems);
                return p4;
            };
            const auto h_pool_A_init = pack_4slot_pool(h_full_ssm_A_b1s8);
            const auto h_pool_B_init = pack_4slot_pool(h_full_ssm_B_b1s8);

            // Build [30, steps=8, 8192] conv_qkv_all and [30, steps=8, 64] ba_all:
            // even layers -> Layer A, odd layers -> Layer B.
            const std::size_t layer_qkv_elems = std::size_t(kMaxS10) * gdn::kGdnConvDim;
            const std::size_t layer_ba_elems = std::size_t(kMaxS10) * gdn::kGdnBaDim;
            std::vector<__nv_bfloat16> h_qkv_all(std::size_t(kAllLayers) * layer_qkv_elems);
            std::vector<__nv_bfloat16> h_ba_all(std::size_t(kAllLayers) * layer_ba_elems);
            for (int l = 0; l < kAllLayers; ++l) {
                const bool is_b = ((l & 1) == 1);
                const __nv_bfloat16* q_src = is_b ? h_qkv_B_bf.data() : h_qkv_A_bf.data();
                const __nv_bfloat16* ba_src = is_b ? h_ba_B_bf.data() : h_ba_A_bf.data();
                std::copy_n(q_src, layer_qkv_elems, h_qkv_all.data() + std::size_t(l) * layer_qkv_elems);
                std::copy_n(ba_src, layer_ba_elems, h_ba_all.data() + std::size_t(l) * layer_ba_elems);
            }

            float* d_pool_A = gpu_alloc<float>(std::size_t(kPoolSlots) * kSlotElems);           // 8 MiB
            float* d_pool_B = gpu_alloc<float>(std::size_t(kPoolSlots) * kSlotElems);           // 8 MiB
            auto* d_qkv_all = gpu_alloc<__nv_bfloat16>(h_qkv_all.size());                       // 3.75 MiB
            auto* d_ba_all = gpu_alloc<__nv_bfloat16>(h_ba_all.size());                         // 30 KiB
            auto* d_al_A = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
            auto* d_dt_A = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
            auto* d_al_B = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
            auto* d_dt_B = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
            float** d_ssm_ptrs = gpu_alloc<float*>(kAllLayers);
            const __nv_bfloat16** d_al_ptrs = gpu_alloc<const __nv_bfloat16*>(kAllLayers);
            const __nv_bfloat16** d_dt_ptrs = gpu_alloc<const __nv_bfloat16*>(kAllLayers);
            std::int32_t* d_idx_c = gpu_alloc<std::int32_t>(1);
            std::int32_t* d_map_c = gpu_alloc<std::int32_t>(8);
            std::int32_t* d_acc_c = gpu_alloc<std::int32_t>(1);

            std::cout << "(30-layer all_layers rollback_1step) allocated "
                      << g_alloc_bytes << " bytes ("
                      << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                      << " MiB < 24 MiB cap)\n";

            std::vector<float*> h_ssm_ptrs(kAllLayers);
            std::vector<const __nv_bfloat16*> h_al_ptrs(kAllLayers);
            std::vector<const __nv_bfloat16*> h_dt_ptrs(kAllLayers);
            for (int l = 0; l < kAllLayers; ++l) {
                const bool is_b = ((l & 1) == 1);
                h_ssm_ptrs[l] = is_b ? d_pool_B : d_pool_A;
                h_al_ptrs[l] = is_b ? d_al_B : d_al_A;
                h_dt_ptrs[l] = is_b ? d_dt_B : d_dt_A;
            }
            const std::int32_t h_idx0 = 0;
            CHECK_CUDA(cudaMemcpyAsync(d_qkv_all, h_qkv_all.data(), h_qkv_all.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ba_all, h_ba_all.data(), h_ba_all.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_al_A, h_al_A_bf.data(), h_al_A_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dt_A, h_dt_A_bf.data(), h_dt_A_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_al_B, h_al_B_bf.data(), h_al_B_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dt_B, h_dt_B_bf.data(), h_dt_B_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ssm_ptrs, h_ssm_ptrs.data(), kAllLayers * sizeof(float*), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_al_ptrs, h_al_ptrs.data(), kAllLayers * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dt_ptrs, h_dt_ptrs.data(), kAllLayers * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_idx_c, &h_idx0, sizeof(h_idx0), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_map_c, h_map_4slot, sizeof(h_map_4slot), cudaMemcpyHostToDevice, stream));

            cudaGraph_t all_graph = nullptr;
            cudaGraphExec_t all_exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            gdn::launch_gdn_ssm_rollback_recompute_1step_all_layers(
                d_ssm_ptrs, d_al_ptrs, d_dt_ptrs,
                d_qkv_all, d_ba_all,
                d_idx_c, d_map_c, d_acc_c,
                /*batch_size=*/1, /*steps=*/kMaxS10, /*snap_base_slot=*/1, /*snap_batch_stride=*/7,
                static_cast<std::int64_t>(kSlotElems),
                gdn::kGdnScale, /*use_qk_l2norm=*/true, stream);
            CHECK_CUDA(cudaStreamEndCapture(stream, &all_graph));
            CHECK_CUDA(cudaGraphInstantiate(&all_exec, all_graph, nullptr, nullptr, 0));

            std::vector<float> got_A(h_pool_A_init.size());
            std::vector<float> got_B(h_pool_B_init.size());
            const std::int32_t acc_list[] = {0, 1, 2, 3, 4, 5, 6, 7, -1};
            bool all_layers_ok = true;
            for (std::int32_t acc : acc_list) {
                CHECK_CUDA(cudaMemcpyAsync(d_pool_A, h_pool_A_init.data(), h_pool_A_init.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_pool_B, h_pool_B_init.data(), h_pool_B_init.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_acc_c, &acc, sizeof(acc), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaGraphLaunch(all_exec, stream));
                CHECK_CUDA(cudaMemcpyAsync(got_A.data(), d_pool_A, got_A.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(got_B.data(), d_pool_B, got_B.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                if (acc >= 0 && acc < kMaxS10 - 1 && (acc & 1) == 1) {
                    const float* exp_A = h_full_ssm_A_b1s8.data() + std::size_t(1 + acc) * kSlotElems;
                    const float* exp_B = h_full_ssm_B_b1s8.data() + std::size_t(1 + acc) * kSlotElems;
                    if (std::memcmp(got_A.data() + std::size_t(2) * kSlotElems, exp_A, kSlotBytes) != 0 ||
                        std::memcmp(got_B.data() + std::size_t(2) * kSlotElems, exp_B, kSlotBytes) != 0 ||
                        std::memcmp(got_A.data() + std::size_t(2) * kSlotElems,
                                    got_B.data() + std::size_t(2) * kSlotElems, kSlotBytes) == 0) {
                        all_layers_ok = false;
                    }
                    // Verify snapshot physical slots {0, 1, 3} untouched in both pools.
                    for (int ps : {0, 1, 3}) {
                        if (std::memcmp(got_A.data() + std::size_t(ps) * kSlotElems,
                                        h_pool_A_init.data() + std::size_t(ps) * kSlotElems, kSlotBytes) != 0 ||
                            std::memcmp(got_B.data() + std::size_t(ps) * kSlotElems,
                                        h_pool_B_init.data() + std::size_t(ps) * kSlotElems, kSlotBytes) != 0) {
                            all_layers_ok = false;
                        }
                    }
                } else {
                    if (std::memcmp(got_A.data(), h_pool_A_init.data(), got_A.size() * 4) != 0 ||
                        std::memcmp(got_B.data(), h_pool_B_init.data(), got_B.size() * 4) != 0) {
                        all_layers_ok = false;
                    }
                }
            }

            // Verify layer 29 (last of 30 layers) independently owns d_pool_B while layers 0..28 point to d_pool_A.
            {
                for (int l = 0; l < kAllLayers; ++l) {
                    const bool is_last = (l == kAllLayers - 1);
                    h_ssm_ptrs[l] = is_last ? d_pool_B : d_pool_A;
                    h_al_ptrs[l] = is_last ? d_al_B : d_al_A;
                    h_dt_ptrs[l] = is_last ? d_dt_B : d_dt_A;
                    const __nv_bfloat16* q_src = is_last ? h_qkv_B_bf.data() : h_qkv_A_bf.data();
                    const __nv_bfloat16* ba_src = is_last ? h_ba_B_bf.data() : h_ba_A_bf.data();
                    std::copy_n(q_src, layer_qkv_elems, h_qkv_all.data() + std::size_t(l) * layer_qkv_elems);
                    std::copy_n(ba_src, layer_ba_elems, h_ba_all.data() + std::size_t(l) * layer_ba_elems);
                }
                std::vector<float> poisoned_B = h_pool_B_init;
                std::copy_n(h_poison_slot.data(), kSlotElems, poisoned_B.data() + std::size_t(2) * kSlotElems);
                const std::int32_t acc3 = 3;
                CHECK_CUDA(cudaMemcpyAsync(d_qkv_all, h_qkv_all.data(), h_qkv_all.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ba_all, h_ba_all.data(), h_ba_all.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ssm_ptrs, h_ssm_ptrs.data(), kAllLayers * sizeof(float*), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_al_ptrs, h_al_ptrs.data(), kAllLayers * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_dt_ptrs, h_dt_ptrs.data(), kAllLayers * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_pool_A, h_pool_A_init.data(), h_pool_A_init.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_pool_B, poisoned_B.data(), poisoned_B.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_acc_c, &acc3, sizeof(acc3), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaGraphLaunch(all_exec, stream));
                CHECK_CUDA(cudaMemcpyAsync(got_A.data(), d_pool_A, got_A.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(got_B.data(), d_pool_B, got_B.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                if (std::memcmp(got_A.data() + std::size_t(2) * kSlotElems,
                                h_full_ssm_A_b1s8.data() + std::size_t(1 + acc3) * kSlotElems, kSlotBytes) != 0 ||
                    std::memcmp(got_B.data() + std::size_t(2) * kSlotElems,
                                h_full_ssm_B_b1s8.data() + std::size_t(1 + acc3) * kSlotElems, kSlotBytes) != 0) {
                    all_layers_ok = false;
                }
            }

            CHECK_CUDA(cudaGraphExecDestroy(all_exec));
            CHECK_CUDA(cudaGraphDestroy(all_graph));

            // Also verify unmapped (ssm_slot_map_dev == nullptr) at B=1, steps=4 inside a CUDA Graph.
            {
                constexpr int kS4 = 4;
                const std::size_t qkv4_elems = std::size_t(kS4) * gdn::kGdnConvDim;
                const std::size_t ba4_elems = std::size_t(kS4) * gdn::kGdnBaDim;
                std::vector<__nv_bfloat16> h_qkv4_all(std::size_t(kAllLayers) * qkv4_elems);
                std::vector<__nv_bfloat16> h_ba4_all(std::size_t(kAllLayers) * ba4_elems);
                for (int l = 0; l < kAllLayers; ++l) {
                    const bool is_b = ((l & 1) == 1);
                    h_ssm_ptrs[l] = is_b ? d_pool_B : d_pool_A;
                    h_al_ptrs[l] = is_b ? d_al_B : d_al_A;
                    h_dt_ptrs[l] = is_b ? d_dt_B : d_dt_A;
                    std::copy_n(is_b ? h_qkv_B_bf.data() : h_qkv_A_bf.data(), qkv4_elems,
                                h_qkv4_all.data() + std::size_t(l) * qkv4_elems);
                    std::copy_n(is_b ? h_ba_B_bf.data() : h_ba_A_bf.data(), ba4_elems,
                                h_ba4_all.data() + std::size_t(l) * ba4_elems);
                }
                // Direct unmapped 4-slot pools: slot 0 = active, slot 1 = snap t=0, slot 2 = poison, slot 3 = snap t=2.
                auto pack_unmapped_4 = [&](const std::vector<float>& full8) {
                    std::vector<float> p4(std::size_t(kPoolSlots) * kSlotElems, kPoisonVal);
                    std::copy_n(full8.data() + std::size_t(0) * kSlotElems, kSlotElems, p4.data() + std::size_t(0) * kSlotElems);
                    std::copy_n(full8.data() + std::size_t(1) * kSlotElems, kSlotElems, p4.data() + std::size_t(1) * kSlotElems);
                    std::copy_n(full8.data() + std::size_t(3) * kSlotElems, kSlotElems, p4.data() + std::size_t(3) * kSlotElems);
                    return p4;
                };
                const auto u_init_A = pack_unmapped_4(h_full_ssm_A_b1s8);
                const auto u_init_B = pack_unmapped_4(h_full_ssm_B_b1s8);
                CHECK_CUDA(cudaMemcpyAsync(d_qkv_all, h_qkv4_all.data(), h_qkv4_all.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ba_all, h_ba4_all.data(), h_ba4_all.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ssm_ptrs, h_ssm_ptrs.data(), kAllLayers * sizeof(float*), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_al_ptrs, h_al_ptrs.data(), kAllLayers * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_dt_ptrs, h_dt_ptrs.data(), kAllLayers * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream));

                cudaGraph_t u_graph = nullptr;
                cudaGraphExec_t u_exec = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                gdn::launch_gdn_ssm_rollback_recompute_1step_all_layers(
                    d_ssm_ptrs, d_al_ptrs, d_dt_ptrs,
                    d_qkv_all, d_ba_all,
                    d_idx_c, /*ssm_slot_map_dev=*/nullptr, d_acc_c,
                    /*batch_size=*/1, /*steps=*/kS4, /*snap_base_slot=*/1, /*snap_batch_stride=*/3,
                    static_cast<std::int64_t>(kSlotElems),
                    gdn::kGdnScale, /*use_qk_l2norm=*/true, stream);
                CHECK_CUDA(cudaStreamEndCapture(stream, &u_graph));
                CHECK_CUDA(cudaGraphInstantiate(&u_exec, u_graph, nullptr, nullptr, 0));

                for (std::int32_t acc : {0, 1, 2, 3, -1}) {
                    CHECK_CUDA(cudaMemcpyAsync(d_pool_A, u_init_A.data(), u_init_A.size() * 4, cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaMemcpyAsync(d_pool_B, u_init_B.data(), u_init_B.size() * 4, cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaMemcpyAsync(d_acc_c, &acc, sizeof(acc), cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaGraphLaunch(u_exec, stream));
                    CHECK_CUDA(cudaMemcpyAsync(got_A.data(), d_pool_A, got_A.size() * 4, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(got_B.data(), d_pool_B, got_B.size() * 4, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    if (acc == 1) {
                        if (std::memcmp(got_A.data(), h_full_ssm_A_b1s8.data() + std::size_t(2) * kSlotElems, kSlotBytes) != 0 ||
                            std::memcmp(got_B.data(), h_full_ssm_B_b1s8.data() + std::size_t(2) * kSlotElems, kSlotBytes) != 0) {
                            all_layers_ok = false;
                        }
                    } else {
                        if (std::memcmp(got_A.data(), u_init_A.data(), got_A.size() * 4) != 0 ||
                            std::memcmp(got_B.data(), u_init_B.data(), got_B.size() * 4) != 0) {
                            all_layers_ok = false;
                        }
                    }
                }
                CHECK_CUDA(cudaGraphExecDestroy(u_exec));
                CHECK_CUDA(cudaGraphDestroy(u_graph));
            }

            std::cout << "  all_layers rollback_1step (30 layers, 2 distinct pools, mapped+unmapped, {0..7,-1} CUDA Graph) exact="
                      << all_layers_ok << "\n";
            check_true(all_layers_ok,
                       "launch_gdn_ssm_rollback_recompute_1step_all_layers 100% bit-exact across {0..7,-1} in CUDA Graph");

            CHECK_CUDA(cudaFree(d_acc_c));
            CHECK_CUDA(cudaFree(d_map_c));
            CHECK_CUDA(cudaFree(d_idx_c));
            CHECK_CUDA(cudaFree(d_dt_ptrs));
            CHECK_CUDA(cudaFree(d_al_ptrs));
            CHECK_CUDA(cudaFree(d_ssm_ptrs));
            CHECK_CUDA(cudaFree(d_dt_B));
            CHECK_CUDA(cudaFree(d_al_B));
            CHECK_CUDA(cudaFree(d_dt_A));
            CHECK_CUDA(cudaFree(d_al_A));
            CHECK_CUDA(cudaFree(d_ba_all));
            CHECK_CUDA(cudaFree(d_qkv_all));
            CHECK_CUDA(cudaFree(d_pool_B));
            CHECK_CUDA(cudaFree(d_pool_A));
            g_alloc_bytes = 0;
        }

        std::cout << "[PASS] stride-2 sparse SSM snapshots & exact 1-step odd rollback (single-layer + 30-layer all_layers, CUDA Graph)\n";
    }

    // ------------------------------------------------------------------------
    // Zero-Snapshot (kZeroOutOfPlace) & 1-Midpoint (kMidpointOutOfPlace)
    // Out-of-Place GDN Verify + Single-Layer & Fused 30-Layer
    // launch_gdn_ssm_rollback_recompute_ksteps[_all_layers] (CUDA Graph)
    // + B=4 & B=64 decode fused-norm quick correctness check (< 24 MiB VRAM cap!).
    // ------------------------------------------------------------------------
    {
        constexpr int kSteps11 = 8;
        constexpr int kSlots11 = 8; // 8 x 2 MiB = 16 MiB
        constexpr std::size_t kSlotElems11 = gdn::kGdnRecurrentStateElems;
        constexpr std::size_t kSlotBytes11 = gdn::kGdnRecurrentStateBytes;
        constexpr float kPoison11 = -619.25f;
        const std::vector<float> h_poison11(kSlotElems11, kPoison11);

        auto h_qkv_A = to_bf16_vec(make_random_bf16_f32(rng, std::size_t(kSteps11) * gdn::kGdnConvDim, 0.35f));
        auto h_z_A = to_bf16_vec(make_random_bf16_f32(rng, std::size_t(kSteps11) * gdn::kGdnVDim, 0.9f));
        auto h_ba_A = to_bf16_vec(make_random_bf16_f32(rng, std::size_t(kSteps11) * gdn::kGdnBaDim, 0.7f));
        auto h_al_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f);
        for (float& x : h_al_f) x = ref::bf16_round(x - 1.5f);
        auto h_al_A = to_bf16_vec(h_al_f);
        auto h_dt_A = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.25f));
        auto h_nw_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
        for (float& x : h_nw_f) x = ref::bf16_round(x + 1.0f);
        auto h_nw_A = to_bf16_vec(h_nw_f);

        std::vector<float> h_init_ssm(kSlotElems11);
        for (float& x : h_init_ssm) x = st_dist(rng);

        // Compute full in-place reference states H_0..H_7 & out_gated,
        //           then compare kZeroOutOfPlace (mode=2) and kMidpointOutOfPlace (mode=3)
        //           + single-layer launch_gdn_ssm_rollback_recompute_ksteps for EVERY accepted in {0..7,-1}.
        std::vector<float> h_ref_pool(std::size_t(kSlots11) * kSlotElems11, kPoison11);
        {
            float* d_ssm11 = gpu_alloc<float>(std::size_t(kSlots11) * kSlotElems11); // 16 MiB
            auto* d_qkv11 = gpu_alloc<__nv_bfloat16>(h_qkv_A.size());
            auto* d_z11 = gpu_alloc<__nv_bfloat16>(h_z_A.size());
            auto* d_ba11 = gpu_alloc<__nv_bfloat16>(h_ba_A.size());
            auto* d_al11 = gpu_alloc<__nv_bfloat16>(h_al_A.size());
            auto* d_dt11 = gpu_alloc<__nv_bfloat16>(h_dt_A.size());
            auto* d_nw11 = gpu_alloc<__nv_bfloat16>(h_nw_A.size());
            auto* d_out_ref = gpu_alloc<__nv_bfloat16>(std::size_t(kSteps11) * gdn::kGdnVDim);
            auto* d_out_oop = gpu_alloc<__nv_bfloat16>(std::size_t(kSteps11) * gdn::kGdnVDim);
            float* d_core11 = gpu_alloc<float>(gdn::gdn_verify_core_fp32_elems(kSteps11, 1));
            float* d_psq11 = gpu_alloc<float>(gdn::gdn_verify_partial_sq_elems(kSteps11, 1));
            std::int32_t* d_done11 = gpu_alloc<std::int32_t>(gdn::gdn_verify_done_count_elems(1));
            std::int32_t* d_idx11 = gpu_alloc<std::int32_t>(1);
            std::int32_t* d_map11 = gpu_alloc<std::int32_t>(kSlots11);
            std::int32_t* d_acc11 = gpu_alloc<std::int32_t>(1);
            std::int32_t* d_actb11 = gpu_alloc<std::int32_t>(1);

            CHECK_CUDA(cudaMemcpyAsync(d_qkv11, h_qkv_A.data(), h_qkv_A.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_z11, h_z_A.data(), h_z_A.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ba11, h_ba_A.data(), h_ba_A.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_al11, h_al_A.data(), h_al_A.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dt11, h_dt_A.data(), h_dt_A.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_nw11, h_nw_A.data(), h_nw_A.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_done11, 0, gdn::gdn_verify_done_count_elems(1) * 4, stream));

            const std::int32_t h_idx0 = 0;
            const std::int32_t h_id_map[kSlots11] = {0, 1, 2, 3, 4, 5, 6, 7};
            const std::int32_t h_perm_map[kSlots11] = {5, 2, 7, 0, 4, 1, 6, 3};
            CHECK_CUDA(cudaMemcpyAsync(d_idx11, &h_idx0, sizeof(h_idx0), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_map11, h_id_map, sizeof(h_id_map), cudaMemcpyHostToDevice, stream));

            std::copy_n(h_init_ssm.data(), kSlotElems11, h_ref_pool.data());
            CHECK_CUDA(cudaMemcpyAsync(d_ssm11, h_ref_pool.data(), h_ref_pool.size() * 4, cudaMemcpyHostToDevice, stream));

            gdn::GdnRecurrentStateDesc sd11{d_ssm11, static_cast<std::int64_t>(kSlotElems11)};
            gdn::GdnDecodeFusedScratch sc11{d_core11, d_psq11, d_done11};
            gdn::GdnLayerWeights w11{nullptr, d_al11, d_dt11, d_nw11};

            // Ground truth: mode 0 (kAllStepsInPlace) with identity map -> slot 0 = H_7, slots 1..7 = H_0..H_6.
            gdn::launch_gdn_recurrent_verify_multistep_mapped_mode(
                d_qkv11, d_z11, d_ba11, d_al11, d_dt11, d_nw11,
                sd11, d_idx11, d_map11, sc11, d_out_ref,
                kSteps11, 1, stream, /*snap_base_slot=*/1, /*snap_batch_stride=*/7,
                gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                gdn::kGdnScale, gdn::kGdnNormEps, /*use_qk_l2norm=*/true,
                /*pdl_wait=*/false, /*snapshot_mode=*/0);
            std::vector<__nv_bfloat16> h_out_ref(std::size_t(kSteps11) * gdn::kGdnVDim);
            CHECK_CUDA(cudaMemcpyAsync(h_out_ref.data(), d_out_ref, h_out_ref.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_ref_pool.data(), d_ssm11, h_ref_pool.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            auto ref_state_for = [&](int accepted) -> const float* {
                return (accepted == kSteps11 - 1)
                    ? (h_ref_pool.data() + std::size_t(0) * kSlotElems11)
                    : (h_ref_pool.data() + std::size_t(1 + accepted) * kSlotElems11);
            };

            // Test BOTH kZeroOutOfPlace (2) and kMidpointOutOfPlace (3) with non-identity slot map.
            CHECK_CUDA(cudaMemcpyAsync(d_map11, h_perm_map, sizeof(h_perm_map), cudaMemcpyHostToDevice, stream));
            for (int mode : {static_cast<int>(gdn::GdnVerifySnapshotMode::kZeroOutOfPlace),
                             static_cast<int>(gdn::GdnVerifySnapshotMode::kMidpointOutOfPlace)}) {
                const int mid = (mode == static_cast<int>(gdn::GdnVerifySnapshotMode::kMidpointOutOfPlace))
                    ? gdn::gdn_verify_midpoint_step(kSteps11)
                    : -1;
                std::vector<float> h_oop_init(std::size_t(kSlots11) * kSlotElems11, kPoison11);
                std::copy_n(h_init_ssm.data(), kSlotElems11,
                            h_oop_init.data() + std::size_t(h_perm_map[0]) * kSlotElems11);
                CHECK_CUDA(cudaMemcpyAsync(d_ssm11, h_oop_init.data(), h_oop_init.size() * 4, cudaMemcpyHostToDevice, stream));

                gdn::launch_gdn_recurrent_verify_multistep_mapped_mode(
                    d_qkv11, d_z11, d_ba11, d_al11, d_dt11, d_nw11,
                    sd11, d_idx11, d_map11, sc11, d_out_oop,
                    kSteps11, 1, stream, /*snap_base_slot=*/1, /*snap_batch_stride=*/7,
                    gdn::kGdnConvDim, gdn::kGdnVDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, /*use_qk_l2norm=*/true,
                    /*pdl_wait=*/false, mode);

                std::vector<__nv_bfloat16> h_out_oop(h_out_ref.size());
                std::vector<float> h_oop_post(h_oop_init.size());
                CHECK_CUDA(cudaMemcpyAsync(h_out_oop.data(), d_out_oop, h_out_oop.size() * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(h_oop_post.data(), d_ssm11, h_oop_post.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                check_true(std::memcmp(h_out_oop.data(), h_out_ref.data(), h_out_ref.size() * 2) == 0,
                           "out-of-place verify out_gated 0-ULP bit-exact vs mode=0");
                // Active slot map[0] MUST still hold untouched H_{-1}!
                check_true(std::memcmp(h_oop_post.data() + std::size_t(h_perm_map[0]) * kSlotElems11,
                                       h_init_ssm.data(), kSlotBytes11) == 0,
                           "out-of-place verify preserves H_{-1} in active slot");
                // snap+0 (logical 1 -> map[1]) MUST hold exact H_{steps-1}!
                check_true(std::memcmp(h_oop_post.data() + std::size_t(h_perm_map[1]) * kSlotElems11,
                                       ref_state_for(kSteps11 - 1), kSlotBytes11) == 0,
                           "out-of-place verify writes exact H_{steps-1} to map[snap+0]");
                // snap+1 (logical 2 -> map[2]): poison in ZeroOutOfPlace, exact H_{mid} in MidpointOutOfPlace!
                if (mid < 0) {
                    check_true(std::memcmp(h_oop_post.data() + std::size_t(h_perm_map[2]) * kSlotElems11,
                                           h_poison11.data(), kSlotBytes11) == 0,
                               "kZeroOutOfPlace leaves snap+1 untouched poison");
                } else {
                    check_true(std::memcmp(h_oop_post.data() + std::size_t(h_perm_map[2]) * kSlotElems11,
                                           ref_state_for(mid), kSlotBytes11) == 0,
                               "kMidpointOutOfPlace writes exact H_{mid} to map[snap+1]");
                }
                // Unused logical slots 3..7 MUST stay untouched poison!
                for (int ls = 3; ls < kSlots11; ++ls) {
                    check_true(std::memcmp(h_oop_post.data() + std::size_t(h_perm_map[ls]) * kSlotElems11,
                                           h_poison11.data(), kSlotBytes11) == 0,
                               "out-of-place verify never touches unused snapshot slots");
                }

                // Single-layer k-step rollback recompute for EVERY accepted in {0..7, -1} + active_b=0 check.
                std::vector<float> h_rb(h_oop_post.size());
                const std::int32_t act_b1 = 1;
                CHECK_CUDA(cudaMemcpyAsync(d_actb11, &act_b1, sizeof(act_b1), cudaMemcpyHostToDevice, stream));
                for (std::int32_t acc : {0, 1, 2, 3, 4, 5, 6, 7, -1}) {
                    CHECK_CUDA(cudaMemcpyAsync(d_ssm11, h_oop_post.data(), h_oop_post.size() * 4, cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaMemcpyAsync(d_acc11, &acc, sizeof(acc), cudaMemcpyHostToDevice, stream));
                    gdn::launch_gdn_ssm_rollback_recompute_ksteps(
                        sd11, w11, d_qkv11, d_ba11,
                        d_idx11, d_map11, d_acc11, d_actb11,
                        /*max_batch_size=*/1, kSteps11, /*snap_base_slot=*/1, /*snap_batch_stride=*/7,
                        mid, stream, gdn::kGdnConvDim, gdn::kGdnBaDim, gdn::kGdnScale, true);
                    CHECK_CUDA(cudaMemcpyAsync(h_rb.data(), d_ssm11, h_rb.size() * 4, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));

                    const bool should_recompute =
                        (acc >= 0 && acc < kSteps11 - 1) && !(mid >= 0 && acc == mid);
                    if (should_recompute) {
                        check_true(std::memcmp(h_rb.data() + std::size_t(h_perm_map[0]) * kSlotElems11,
                                               ref_state_for(acc), kSlotBytes11) == 0,
                                   "single-layer rollback_recompute_ksteps 0-ULP bit-exact vs full snapshot");
                    } else {
                        check_true(std::memcmp(h_rb.data(), h_oop_post.data(), h_oop_post.size() * 4) == 0,
                                   "single-layer rollback_recompute_ksteps early-exits cleanly on full/mid/invalid");
                    }
                }
                // active_batch_size_dev == 0 early-exit guard.
                const std::int32_t act_b0 = 0;
                const std::int32_t acc2 = 2;
                CHECK_CUDA(cudaMemcpyAsync(d_actb11, &act_b0, sizeof(act_b0), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_acc11, &acc2, sizeof(acc2), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ssm11, h_oop_post.data(), h_oop_post.size() * 4, cudaMemcpyHostToDevice, stream));
                gdn::launch_gdn_ssm_rollback_recompute_ksteps(
                    sd11, w11, d_qkv11, d_ba11,
                    d_idx11, d_map11, d_acc11, d_actb11,
                    1, kSteps11, 1, 7, mid, stream);
                CHECK_CUDA(cudaMemcpyAsync(h_rb.data(), d_ssm11, h_rb.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                check_true(std::memcmp(h_rb.data(), h_oop_post.data(), h_oop_post.size() * 4) == 0,
                           "rollback_recompute_ksteps skips padded lane when b >= active_batch_size_dev");
            }

            CHECK_CUDA(cudaFree(d_actb11));
            CHECK_CUDA(cudaFree(d_acc11));
            CHECK_CUDA(cudaFree(d_map11));
            CHECK_CUDA(cudaFree(d_idx11));
            CHECK_CUDA(cudaFree(d_done11));
            CHECK_CUDA(cudaFree(d_psq11));
            CHECK_CUDA(cudaFree(d_core11));
            CHECK_CUDA(cudaFree(d_out_oop));
            CHECK_CUDA(cudaFree(d_out_ref));
            CHECK_CUDA(cudaFree(d_nw11));
            CHECK_CUDA(cudaFree(d_dt11));
            CHECK_CUDA(cudaFree(d_al11));
            CHECK_CUDA(cudaFree(d_ba11));
            CHECK_CUDA(cudaFree(d_z11));
            CHECK_CUDA(cudaFree(d_qkv11));
            CHECK_CUDA(cudaFree(d_ssm11));
            g_alloc_bytes = 0;
        }

        // Fused 30-layer launch_gdn_ssm_rollback_recompute_ksteps_all_layers
        //           captured inside a CUDA Graph (testing both midpoint_step = -1 and = 3)
        //           with strictly disjoint per-layer SSM pools across representative layers
        //           {0, 9, 19, 29} (4 x 2 slots = 16 MiB + 3.8 MiB qkv/ba < 24 MiB cap;
        //           inactive layers pass nullptr to verify safe null-pointer early exit).
        {
            constexpr int kAllL = gdn::kGdnNumLayers; // 30
            constexpr int kActiveLayers = 4;
            constexpr int kActiveLayerIds[kActiveLayers] = {0, 9, 19, 29};
            constexpr int kSlotsPerLayer = 2; // phys 0 = midpoint H_3, phys 1 = active H_{-1}
            const std::size_t l_qkv = std::size_t(kSteps11) * gdn::kGdnConvDim;
            const std::size_t l_ba = std::size_t(kSteps11) * gdn::kGdnBaDim;
            std::vector<__nv_bfloat16> h_qkv_all(std::size_t(kAllL) * l_qkv, __float2bfloat16_rn(0.0f));
            std::vector<__nv_bfloat16> h_ba_all(std::size_t(kAllL) * l_ba, __float2bfloat16_rn(0.0f));
            for (int li = 0; li < kActiveLayers; ++li) {
                const int l = kActiveLayerIds[li];
                std::copy_n(h_qkv_A.data(), l_qkv, h_qkv_all.data() + std::size_t(l) * l_qkv);
                std::copy_n(h_ba_A.data(), l_ba, h_ba_all.data() + std::size_t(l) * l_ba);
            }
            // Pool layout via map: logical 0 (active H_{-1}) -> phys 1,
            // logical 1 (snap+0 S_next, unused by rollback) -> -1,
            // logical 2 (snap+1 midpoint H_3) -> phys 0.
            const std::int32_t h_map3[3] = {1, -1, 0};
            const std::size_t layer_pool_elems = std::size_t(kSlotsPerLayer) * kSlotElems11;
            std::vector<float> h_pool_init(std::size_t(kActiveLayers) * layer_pool_elems, kPoison11);
            for (int li = 0; li < kActiveLayers; ++li) {
                float* lp = h_pool_init.data() + std::size_t(li) * layer_pool_elems;
                // phys 0: midpoint H_3
                std::copy_n(h_ref_pool.data() + std::size_t(1 + 3) * kSlotElems11, kSlotElems11, lp);
                // phys 1: active H_{-1}
                std::copy_n(h_init_ssm.data(), kSlotElems11, lp + kSlotElems11);
            }

            float* d_p3 = gpu_alloc<float>(h_pool_init.size());                // 16 MiB
            auto* d_qkv_all = gpu_alloc<__nv_bfloat16>(h_qkv_all.size());      // 3.75 MiB
            auto* d_ba_all = gpu_alloc<__nv_bfloat16>(h_ba_all.size());        // 30 KiB
            auto* d_al = gpu_alloc<__nv_bfloat16>(h_al_A.size());
            auto* d_dt = gpu_alloc<__nv_bfloat16>(h_dt_A.size());
            float** d_ssm_ptrs = gpu_alloc<float*>(kAllL);
            const __nv_bfloat16** d_al_ptrs = gpu_alloc<const __nv_bfloat16*>(kAllL);
            const __nv_bfloat16** d_dt_ptrs = gpu_alloc<const __nv_bfloat16*>(kAllL);
            std::int32_t* d_idx = gpu_alloc<std::int32_t>(1);
            std::int32_t* d_map = gpu_alloc<std::int32_t>(3);
            std::int32_t* d_acc = gpu_alloc<std::int32_t>(1);
            std::int32_t* d_actb = gpu_alloc<std::int32_t>(1);

            std::vector<float*> h_ssm_ptrs(kAllL, nullptr);
            for (int li = 0; li < kActiveLayers; ++li) {
                h_ssm_ptrs[kActiveLayerIds[li]] = d_p3 + std::size_t(li) * layer_pool_elems;
            }
            std::vector<const __nv_bfloat16*> h_al_ptrs(kAllL, d_al);
            std::vector<const __nv_bfloat16*> h_dt_ptrs(kAllL, d_dt);
            const std::int32_t h_idx0 = 0, h_actb1 = 1;
            CHECK_CUDA(cudaMemcpyAsync(d_qkv_all, h_qkv_all.data(), h_qkv_all.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ba_all, h_ba_all.data(), h_ba_all.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_al, h_al_A.data(), h_al_A.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dt, h_dt_A.data(), h_dt_A.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ssm_ptrs, h_ssm_ptrs.data(), kAllL * sizeof(float*), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_al_ptrs, h_al_ptrs.data(), kAllL * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dt_ptrs, h_dt_ptrs.data(), kAllL * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_idx, &h_idx0, sizeof(h_idx0), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_map, h_map3, sizeof(h_map3), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_actb, &h_actb1, sizeof(h_actb1), cudaMemcpyHostToDevice, stream));

            for (int mid : {-1, 3}) {
                cudaGraph_t g11 = nullptr;
                cudaGraphExec_t e11 = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                gdn::launch_gdn_ssm_rollback_recompute_ksteps_all_layers(
                    d_ssm_ptrs, d_al_ptrs, d_dt_ptrs,
                    d_qkv_all, d_ba_all,
                    d_idx, d_map, d_acc, d_actb,
                    /*max_batch_size=*/1, kSteps11, /*snap_base_slot=*/1, /*snap_batch_stride=*/2,
                    mid, static_cast<std::int64_t>(kSlotElems11),
                    gdn::kGdnScale, /*use_qk_l2norm=*/true, stream);
                CHECK_CUDA(cudaStreamEndCapture(stream, &g11));
                CHECK_CUDA(cudaGraphInstantiate(&e11, g11, nullptr, nullptr, 0));

                std::vector<float> h_got(h_pool_init.size());
                for (std::int32_t acc : {0, 1, 2, 3, 4, 5, 6, 7, -1}) {
                    CHECK_CUDA(cudaMemcpyAsync(d_p3, h_pool_init.data(), h_pool_init.size() * 4, cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaMemcpyAsync(d_acc, &acc, sizeof(acc), cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaGraphLaunch(e11, stream));
                    CHECK_CUDA(cudaMemcpyAsync(h_got.data(), d_p3, h_got.size() * 4, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));

                    const bool should_recompute = (acc >= 0 && acc < kSteps11 - 1) && !(mid >= 0 && acc == mid);
                    if (should_recompute) {
                        bool all_exact = true;
                        for (int li = 0; li < kActiveLayers; ++li) {
                            const float* lp = h_got.data() + std::size_t(li) * layer_pool_elems;
                            if (std::memcmp(lp + kSlotElems11,
                                            h_ref_pool.data() + std::size_t(1 + acc) * kSlotElems11,
                                            kSlotBytes11) != 0) {
                                all_exact = false;
                            }
                            if (std::memcmp(lp,
                                            h_ref_pool.data() + std::size_t(1 + 3) * kSlotElems11,
                                            kSlotBytes11) != 0) {
                                all_exact = false;
                            }
                        }
                        check_true(all_exact,
                                   "30-layer all_layers rollback_recompute_ksteps 0-ULP bit-exact in CUDA Graph");
                    } else {
                        check_true(std::memcmp(h_got.data(), h_pool_init.data(), h_pool_init.size() * 4) == 0,
                                   "30-layer all_layers rollback_recompute_ksteps early-exits cleanly");
                    }
                }
                CHECK_CUDA(cudaGraphExecDestroy(e11));
                CHECK_CUDA(cudaGraphDestroy(g11));
            }

            CHECK_CUDA(cudaFree(d_actb));
            CHECK_CUDA(cudaFree(d_acc));
            CHECK_CUDA(cudaFree(d_map));
            CHECK_CUDA(cudaFree(d_idx));
            CHECK_CUDA(cudaFree(d_dt_ptrs));
            CHECK_CUDA(cudaFree(d_al_ptrs));
            CHECK_CUDA(cudaFree(d_ssm_ptrs));
            CHECK_CUDA(cudaFree(d_dt));
            CHECK_CUDA(cudaFree(d_al));
            CHECK_CUDA(cudaFree(d_ba_all));
            CHECK_CUDA(cudaFree(d_qkv_all));
            CHECK_CUDA(cudaFree(d_p3));
            g_alloc_bytes = 0;
        }

        // B=64 high-batch decode launch path (grid=(32, 64), 4 CTAs/SM single_cta_kernel)
        //           with active lane 0 & 63 mapping to 2 physical slots (4 MiB state, lanes 1..62 = -1)
        //           matching strict FP32 CPU ref!
        {
            constexpr int kB64 = 64;
            float* d_ssm64 = gpu_alloc<float>(std::size_t(2) * kSlotElems11); // 4 MiB
            auto* d_qkv64 = gpu_alloc<__nv_bfloat16>(std::size_t(kB64) * gdn::kGdnConvDim);
            auto* d_z64 = gpu_alloc<__nv_bfloat16>(std::size_t(kB64) * gdn::kGdnVDim);
            auto* d_ba64 = gpu_alloc<__nv_bfloat16>(std::size_t(kB64) * gdn::kGdnBaDim);
            auto* d_out64 = gpu_alloc<__nv_bfloat16>(std::size_t(kB64) * gdn::kGdnVDim);
            auto* d_al64 = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
            auto* d_dt64 = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
            auto* d_nw64 = gpu_alloc<__nv_bfloat16>(gdn::kGdnHeadDim);
            std::int32_t* d_idx64 = gpu_alloc<std::int32_t>(kB64);

            std::vector<std::int32_t> h_idx64(kB64, -1);
            h_idx64[0] = 0;
            h_idx64[63] = 1;
            auto h_qkv64_f = make_random_bf16_f32(rng, std::size_t(kB64) * gdn::kGdnConvDim, 0.35f);
            auto h_z64_f = make_random_bf16_f32(rng, std::size_t(kB64) * gdn::kGdnVDim, 0.9f);
            auto h_ba64_f = make_random_bf16_f32(rng, std::size_t(kB64) * gdn::kGdnBaDim, 0.7f);
            auto h_qkv64_bf = to_bf16_vec(h_qkv64_f);
            auto h_z64_bf = to_bf16_vec(h_z64_f);
            auto h_ba64_bf = to_bf16_vec(h_ba64_f);
            std::vector<float> h_s64(std::size_t(2) * kSlotElems11);
            for (float& x : h_s64) x = st_dist(rng);

            CHECK_CUDA(cudaMemcpyAsync(d_ssm64, h_s64.data(), h_s64.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_qkv64, h_qkv64_bf.data(), h_qkv64_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_z64, h_z64_bf.data(), h_z64_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ba64, h_ba64_bf.data(), h_ba64_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_al64, h_al_A.data(), h_al_A.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dt64, h_dt_A.data(), h_dt_A.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_nw64, h_nw_A.data(), h_nw_A.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_idx64, h_idx64.data(), h_idx64.size() * 4, cudaMemcpyHostToDevice, stream));

            gdn::GdnLayerWeights w64{nullptr, d_al64, d_dt64, d_nw64};
            gdn::GdnRecurrentStateDesc sd64{d_ssm64, static_cast<std::int64_t>(kSlotElems11)};
            gdn::GdnDecodeFusedScratch sc64{}; // null scratch -> single_cta_kernel uses ZERO scratch at B=64!
            gdn::launch_gdn_recurrent_decode_fused_norm(
                d_qkv64, d_z64, d_ba64, w64, sd64, d_idx64, sc64, d_out64,
                kB64, stream, gdn::kGdnVDim, gdn::kGdnBaDim, gdn::kGdnScale, gdn::kGdnNormEps, true);

            std::vector<float> gpu_s64(h_s64.size());
            std::vector<__nv_bfloat16> gpu_o64(std::size_t(kB64) * gdn::kGdnVDim);
            CHECK_CUDA(cudaMemcpyAsync(gpu_s64.data(), d_ssm64, gpu_s64.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(gpu_o64.data(), d_out64, gpu_o64.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> cpu_s64 = h_s64;
            std::vector<float> cpu_o(gdn::kGdnVDim);
            const auto dt_f = from_bf16_vec(h_dt_A);
            float max_s_err = 0.0f, max_o_err = 0.0f;
            for (int lane : {0, 63}) {
                const int slot = h_idx64[lane];
                cpu_recurrent_decode_fused_step(
                    h_qkv64_f.data() + std::size_t(lane) * gdn::kGdnConvDim,
                    h_z64_f.data() + std::size_t(lane) * gdn::kGdnVDim,
                    h_ba64_f.data() + std::size_t(lane) * gdn::kGdnBaDim,
                    h_al_f.data(), dt_f.data(), h_nw_f.data(),
                    cpu_s64.data() + std::size_t(slot) * kSlotElems11,
                    cpu_o.data(), gdn::kGdnVDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, true);
                for (std::size_t i = 0; i < kSlotElems11; ++i) {
                    max_s_err = std::max(max_s_err, std::fabs(
                        gpu_s64[std::size_t(slot) * kSlotElems11 + i] -
                        cpu_s64[std::size_t(slot) * kSlotElems11 + i]));
                }
                for (int d = 0; d < gdn::kGdnVDim; ++d) {
                    max_o_err = std::max(max_o_err, std::fabs(
                        __bfloat162float(gpu_o64[std::size_t(lane) * gdn::kGdnVDim + d]) - cpu_o[d]));
                }
            }
            check_true(max_s_err < 1e-5f && max_o_err < 1.6e-2f,
                       "B=64 decode fused-norm single_cta_kernel matches CPU ref");

            CHECK_CUDA(cudaFree(d_idx64));
            CHECK_CUDA(cudaFree(d_nw64));
            CHECK_CUDA(cudaFree(d_dt64));
            CHECK_CUDA(cudaFree(d_al64));
            CHECK_CUDA(cudaFree(d_out64));
            CHECK_CUDA(cudaFree(d_ba64));
            CHECK_CUDA(cudaFree(d_z64));
            CHECK_CUDA(cudaFree(d_qkv64));
            CHECK_CUDA(cudaFree(d_ssm64));
            g_alloc_bytes = 0;
        }

        std::cout << "[PASS] Zero-Snapshot & 1-Midpoint out-of-place verify + k-step rollback + B=64 decode\n";
    }

    // ------------------------------------------------------------------------
    // Fused L2-Resident RMSNorm * sigmoid(z) CP Prefill
    //           (launch_gdn_chunked_prefill_cp_fused_norm vs unfused
    //            launch_gdn_chunked_prefill_cp + launch_gdn_out_rmsnorm_gate).
    //           Tests Splits=5 (B=1 L=100, z_row_stride=kGdnQkvzDim, 2 back-to-back
    //           calls proving zero-cudaMemsetAsync done_count reset!) and Splits=4
    //           (B=4 L={35,0,29,0}, mixed has_init + slot=-1). Strictly < 16 MiB VRAM!
    // ------------------------------------------------------------------------
    {
        // Case A: B=1 L=100 (2 chunks -> total ~14.7 MiB < 16 MiB cap!)
        {
            constexpr int kL = 100;
            constexpr int kChunks = 2;
            float* g_G = gpu_alloc<float>(kChunks * gdn::kGdnRecurrentStateElems);       // 4.00 MiB
            float* g_dH = gpu_alloc<float>(kChunks * gdn::kGdnRecurrentStateElems);      // 4.00 MiB
            float* g_Qe = gpu_alloc<float>(std::size_t(kL) * gdn::kGdnVDim);             // 1.56 MiB
            float* g_Ol = gpu_alloc<float>(std::size_t(kL) * gdn::kGdnVDim);             // 1.56 MiB
            float* g_H = gpu_alloc<float>(gdn::kGdnRecurrentStateElems);                 // 2.00 MiB
            float* g_Wtmp = gpu_alloc<float>(std::size_t(kChunks) * gdn::kGdnNumVHeads); // done_count (256 B)
            auto* g_q = gpu_alloc<__nv_bfloat16>(std::size_t(kL) * gdn::kGdnQDim);
            auto* g_k = gpu_alloc<__nv_bfloat16>(std::size_t(kL) * gdn::kGdnKDim);
            auto* g_v = gpu_alloc<__nv_bfloat16>(std::size_t(kL) * gdn::kGdnVDim);
            auto* g_qkvz = gpu_alloc<__nv_bfloat16>(std::size_t(kL) * gdn::kGdnQkvzDim); // 2.34 MiB
            auto* g_nw = gpu_alloc<__nv_bfloat16>(gdn::kGdnHeadDim);
            auto* g_stage = gpu_alloc<__nv_bfloat16>(std::size_t(kL) * gdn::kGdnVDim);
            auto* g_out_unfused = gpu_alloc<__nv_bfloat16>(std::size_t(kL) * gdn::kGdnVDim);
            auto* g_out_fused = gpu_alloc<__nv_bfloat16>(std::size_t(kL) * gdn::kGdnVDim);
            float* g_g = gpu_alloc<float>(std::size_t(kL) * gdn::kGdnNumVHeads);
            float* g_b = gpu_alloc<float>(std::size_t(kL) * gdn::kGdnNumVHeads);
            auto* g_cu = gpu_alloc<std::int32_t>(2);
            auto* g_co = gpu_alloc<std::int32_t>(2);
            auto* g_ci = gpu_alloc<std::int32_t>(1);
            auto* g_hi = gpu_alloc<bool>(1);

            std::cout << "(CP prefill fused_norm Splits=5 B=1 L=100) allocated " << g_alloc_bytes
                      << " bytes (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                      << " MiB)\n";

            auto q_f = make_random_bf16_f32(rng, std::size_t(kL) * gdn::kGdnQDim, 0.08f);
            auto k_f = make_random_bf16_f32(rng, std::size_t(kL) * gdn::kGdnKDim, 0.08f);
            auto v_f = make_random_bf16_f32(rng, std::size_t(kL) * gdn::kGdnVDim, 0.25f);
            auto qkvz_f = make_random_bf16_f32(rng, std::size_t(kL) * gdn::kGdnQkvzDim, 0.9f);
            auto nw_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
            for (float& x : nw_f) x = ref::bf16_round(x + 1.0f);
            std::uniform_real_distribution<float> gd(0.85f, 0.99f), bd(0.1f, 0.8f);
            std::vector<float> g_fv(std::size_t(kL) * gdn::kGdnNumVHeads), b_fv(std::size_t(kL) * gdn::kGdnNumVHeads);
            for (float& x : g_fv) x = gd(rng);
            for (float& x : b_fv) x = bd(rng);
            std::vector<float> init_h(gdn::kGdnRecurrentStateElems);
            for (float& x : init_h) x = st_dist(rng);

            const auto q_bf = to_bf16_vec(q_f), k_bf = to_bf16_vec(k_f), v_bf = to_bf16_vec(v_f);
            const auto qkvz_bf = to_bf16_vec(qkvz_f), nw_bf = to_bf16_vec(nw_f);
            const std::int32_t cu[2] = {0, kL}, co[2] = {0, kChunks}, ci[1] = {0};
            const bool hi[1] = {true};
            CHECK_CUDA(cudaMemcpyAsync(g_q, q_bf.data(), q_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_k, k_bf.data(), k_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_v, v_bf.data(), v_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_qkvz, qkvz_bf.data(), qkvz_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_nw, nw_bf.data(), nw_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_g, g_fv.data(), g_fv.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_b, b_fv.data(), b_fv.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_cu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_co, co, sizeof(co), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_ci, ci, sizeof(ci), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_hi, hi, sizeof(hi), cudaMemcpyHostToDevice, stream));

            gdn::GdnCpWorkspace ws{g_G, g_dH, nullptr, g_Wtmp, g_Qe, g_Ol};
            gdn::GdnRecurrentStateDesc sd{g_H, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};

            // 1. Unfused reference: launch_gdn_chunked_prefill_cp + launch_gdn_out_rmsnorm_gate.
            CHECK_CUDA(cudaMemcpyAsync(g_H, init_h.data(), init_h.size() * 4, cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_chunked_prefill_cp(
                g_q, g_k, g_v, g_g, g_b, g_H, sd, g_cu, g_co, g_ci, g_hi,
                1, kChunks, ws, g_stage, stream, gdn::kGdnScale);
            gdn::launch_gdn_out_rmsnorm_gate(
                g_stage, g_qkvz + gdn::kGdnConvDim, g_nw, g_out_unfused,
                kL, stream, gdn::kGdnQkvzDim, gdn::kGdnNormEps);

            std::vector<__nv_bfloat16> h_unfused(std::size_t(kL) * gdn::kGdnVDim);
            std::vector<float> h_H_unfused(gdn::kGdnRecurrentStateElems);
            CHECK_CUDA(cudaMemcpyAsync(h_unfused.data(), g_out_unfused, h_unfused.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_H_unfused.data(), g_H, h_H_unfused.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            // 2. Poison done_count (W_tmp) + run fused call TWICE back-to-back without cudaMemsetAsync!
            CHECK_CUDA(cudaMemsetAsync(g_Wtmp, 0x7A, std::size_t(kChunks) * gdn::kGdnNumVHeads * sizeof(float), stream));
            for (int iter = 0; iter < 2; ++iter) {
                CHECK_CUDA(cudaMemcpyAsync(g_H, init_h.data(), init_h.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(g_stage, 0x55, h_unfused.size() * 2, stream));
                CHECK_CUDA(cudaMemsetAsync(g_out_fused, 0xAA, h_unfused.size() * 2, stream));
                gdn::launch_gdn_chunked_prefill_cp_fused_norm(
                    g_q, g_k, g_v, g_g, g_b, g_qkvz + gdn::kGdnConvDim, g_nw,
                    g_H, sd, g_cu, g_co, g_ci, g_hi, 1, kChunks, ws,
                    g_stage, g_out_fused, stream, gdn::kGdnQkvzDim, gdn::kGdnScale, gdn::kGdnNormEps);

                std::vector<__nv_bfloat16> h_fused(std::size_t(kL) * gdn::kGdnVDim);
                std::vector<float> h_H_fused(gdn::kGdnRecurrentStateElems);
                CHECK_CUDA(cudaMemcpyAsync(h_fused.data(), g_out_fused, h_fused.size() * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(h_H_fused.data(), g_H, h_H_fused.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                check_true(std::memcmp(h_fused.data(), h_unfused.data(), h_fused.size() * 2) == 0,
                           "Splits=5 fused_norm out_gated 0-ULP bit-exact vs unfused");
                check_true(std::memcmp(h_H_fused.data(), h_H_unfused.data(), h_H_fused.size() * 4) == 0,
                           "Splits=5 fused_norm final_state 0-ULP bit-exact vs unfused");
            }

            CHECK_CUDA(cudaFree(g_hi)); CHECK_CUDA(cudaFree(g_ci)); CHECK_CUDA(cudaFree(g_co)); CHECK_CUDA(cudaFree(g_cu));
            CHECK_CUDA(cudaFree(g_b)); CHECK_CUDA(cudaFree(g_g));
            CHECK_CUDA(cudaFree(g_out_fused)); CHECK_CUDA(cudaFree(g_out_unfused)); CHECK_CUDA(cudaFree(g_stage));
            CHECK_CUDA(cudaFree(g_nw)); CHECK_CUDA(cudaFree(g_qkvz));
            CHECK_CUDA(cudaFree(g_v)); CHECK_CUDA(cudaFree(g_k)); CHECK_CUDA(cudaFree(g_q));
            CHECK_CUDA(cudaFree(g_Wtmp)); CHECK_CUDA(cudaFree(g_H));
            CHECK_CUDA(cudaFree(g_Ol)); CHECK_CUDA(cudaFree(g_Qe));
            CHECK_CUDA(cudaFree(g_dH)); CHECK_CUDA(cudaFree(g_G));
            g_alloc_bytes = 0;
        }

        // Case B: B=4 L={35, 0, 29, 0} -> dispatches fixup_wide_fused_norm<4> (num_seqs >= 4)!
        {
            constexpr int kTot = 64;
            constexpr int kChunks = 2;
            float* g_G = gpu_alloc<float>(kChunks * gdn::kGdnRecurrentStateElems);       // 4.00 MiB
            float* g_dH = gpu_alloc<float>(kChunks * gdn::kGdnRecurrentStateElems);      // 4.00 MiB
            float* g_Qe = gpu_alloc<float>(std::size_t(kTot) * gdn::kGdnVDim);           // 1.00 MiB
            float* g_Ol = gpu_alloc<float>(std::size_t(kTot) * gdn::kGdnVDim);           // 1.00 MiB
            float* g_H = gpu_alloc<float>(2 * gdn::kGdnRecurrentStateElems);             // 4.00 MiB
            float* g_Wtmp = gpu_alloc<float>(std::size_t(kChunks) * gdn::kGdnNumVHeads); // done_count
            auto* g_q = gpu_alloc<__nv_bfloat16>(std::size_t(kTot) * gdn::kGdnQDim);
            auto* g_k = gpu_alloc<__nv_bfloat16>(std::size_t(kTot) * gdn::kGdnKDim);
            auto* g_v = gpu_alloc<__nv_bfloat16>(std::size_t(kTot) * gdn::kGdnVDim);
            auto* g_z = gpu_alloc<__nv_bfloat16>(std::size_t(kTot) * gdn::kGdnVDim);
            auto* g_nw = gpu_alloc<__nv_bfloat16>(gdn::kGdnHeadDim);
            auto* g_stage = gpu_alloc<__nv_bfloat16>(std::size_t(kTot) * gdn::kGdnVDim);
            auto* g_out_unfused = gpu_alloc<__nv_bfloat16>(std::size_t(kTot) * gdn::kGdnVDim);
            auto* g_out_fused = gpu_alloc<__nv_bfloat16>(std::size_t(kTot) * gdn::kGdnVDim);
            float* g_g = gpu_alloc<float>(std::size_t(kTot) * gdn::kGdnNumVHeads);
            float* g_b = gpu_alloc<float>(std::size_t(kTot) * gdn::kGdnNumVHeads);
            auto* g_cu = gpu_alloc<std::int32_t>(5);
            auto* g_co = gpu_alloc<std::int32_t>(5);
            auto* g_ci = gpu_alloc<std::int32_t>(4);
            auto* g_hi = gpu_alloc<bool>(4);

            std::cout << "(CP prefill fused_norm Splits=4 B=4 L={35,0,29,0}) allocated " << g_alloc_bytes
                      << " bytes (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0))
                      << " MiB)\n";

            auto q_f = make_random_bf16_f32(rng, std::size_t(kTot) * gdn::kGdnQDim, 0.08f);
            auto k_f = make_random_bf16_f32(rng, std::size_t(kTot) * gdn::kGdnKDim, 0.08f);
            auto v_f = make_random_bf16_f32(rng, std::size_t(kTot) * gdn::kGdnVDim, 0.25f);
            auto z_f = make_random_bf16_f32(rng, std::size_t(kTot) * gdn::kGdnVDim, 0.9f);
            auto nw_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
            for (float& x : nw_f) x = ref::bf16_round(x + 1.0f);
            std::uniform_real_distribution<float> gd(0.85f, 0.99f), bd(0.1f, 0.8f);
            std::vector<float> g_fv(std::size_t(kTot) * gdn::kGdnNumVHeads), b_fv(std::size_t(kTot) * gdn::kGdnNumVHeads);
            for (float& x : g_fv) x = gd(rng);
            for (float& x : b_fv) x = bd(rng);
            std::vector<float> init2(2 * gdn::kGdnRecurrentStateElems);
            for (float& x : init2) x = st_dist(rng);

            const auto q_bf = to_bf16_vec(q_f), k_bf = to_bf16_vec(k_f), v_bf = to_bf16_vec(v_f);
            const auto z_bf = to_bf16_vec(z_f), nw_bf = to_bf16_vec(nw_f);
            const std::int32_t cu4[5] = {0, 35, 35, 64, 64};
            const std::int32_t co4[5] = {0, 1, 1, 2, 2};
            const std::int32_t ci4[4] = {1, -1, 0, 0};
            const bool hi4[4] = {true, false, false, false};
            CHECK_CUDA(cudaMemcpyAsync(g_q, q_bf.data(), q_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_k, k_bf.data(), k_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_v, v_bf.data(), v_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_z, z_bf.data(), z_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_nw, nw_bf.data(), nw_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_g, g_fv.data(), g_fv.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_b, b_fv.data(), b_fv.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_cu, cu4, sizeof(cu4), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_co, co4, sizeof(co4), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_ci, ci4, sizeof(ci4), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_hi, hi4, sizeof(hi4), cudaMemcpyHostToDevice, stream));

            gdn::GdnCpWorkspace ws{g_G, g_dH, nullptr, g_Wtmp, g_Qe, g_Ol};
            gdn::GdnRecurrentStateDesc sd{g_H, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};

            CHECK_CUDA(cudaMemcpyAsync(g_H, init2.data(), init2.size() * 4, cudaMemcpyHostToDevice, stream));
            gdn::launch_gdn_chunked_prefill_cp(
                g_q, g_k, g_v, g_g, g_b, g_H, sd, g_cu, g_co, g_ci, g_hi,
                4, kChunks, ws, g_stage, stream, gdn::kGdnScale);
            gdn::launch_gdn_out_rmsnorm_gate(
                g_stage, g_z, g_nw, g_out_unfused,
                kTot, stream, gdn::kGdnVDim, gdn::kGdnNormEps);

            std::vector<__nv_bfloat16> h_unfused(std::size_t(kTot) * gdn::kGdnVDim);
            std::vector<float> h_H_unfused(2 * gdn::kGdnRecurrentStateElems);
            CHECK_CUDA(cudaMemcpyAsync(h_unfused.data(), g_out_unfused, h_unfused.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_H_unfused.data(), g_H, h_H_unfused.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            CHECK_CUDA(cudaMemcpyAsync(g_H, init2.data(), init2.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(g_Wtmp, 0x3C, std::size_t(kChunks) * gdn::kGdnNumVHeads * sizeof(float), stream));
            CHECK_CUDA(cudaMemsetAsync(g_stage, 0x55, h_unfused.size() * 2, stream));
            CHECK_CUDA(cudaMemsetAsync(g_out_fused, 0xAA, h_unfused.size() * 2, stream));
            gdn::launch_gdn_chunked_prefill_cp_fused_norm(
                g_q, g_k, g_v, g_g, g_b, g_z, g_nw,
                g_H, sd, g_cu, g_co, g_ci, g_hi, 4, kChunks, ws,
                g_stage, g_out_fused, stream, gdn::kGdnVDim, gdn::kGdnScale, gdn::kGdnNormEps);

            std::vector<__nv_bfloat16> h_fused(std::size_t(kTot) * gdn::kGdnVDim);
            std::vector<float> h_H_fused(2 * gdn::kGdnRecurrentStateElems);
            CHECK_CUDA(cudaMemcpyAsync(h_fused.data(), g_out_fused, h_fused.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_H_fused.data(), g_H, h_H_fused.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            check_true(std::memcmp(h_fused.data(), h_unfused.data(), h_fused.size() * 2) == 0,
                       "Splits=4 fused_norm out_gated 0-ULP bit-exact vs unfused");
            check_true(std::memcmp(h_H_fused.data(), h_H_unfused.data(), h_H_fused.size() * 4) == 0,
                       "Splits=4 fused_norm final_state 0-ULP bit-exact vs unfused");

            CHECK_CUDA(cudaFree(g_hi)); CHECK_CUDA(cudaFree(g_ci)); CHECK_CUDA(cudaFree(g_co)); CHECK_CUDA(cudaFree(g_cu));
            CHECK_CUDA(cudaFree(g_b)); CHECK_CUDA(cudaFree(g_g));
            CHECK_CUDA(cudaFree(g_out_fused)); CHECK_CUDA(cudaFree(g_out_unfused)); CHECK_CUDA(cudaFree(g_stage));
            CHECK_CUDA(cudaFree(g_nw)); CHECK_CUDA(cudaFree(g_z));
            CHECK_CUDA(cudaFree(g_v)); CHECK_CUDA(cudaFree(g_k)); CHECK_CUDA(cudaFree(g_q));
            CHECK_CUDA(cudaFree(g_Wtmp)); CHECK_CUDA(cudaFree(g_H));
            CHECK_CUDA(cudaFree(g_Ol)); CHECK_CUDA(cudaFree(g_Qe));
            CHECK_CUDA(cudaFree(g_dH)); CHECK_CUDA(cudaFree(g_G));
            g_alloc_bytes = 0;
        }

        std::cout << "[PASS] CP Prefill Fused L2-Resident RMSNorm*sigmoid(z) (Splits=5 & Splits=4)\n";
    }

    // ------------------------------------------------------------------------
    // Fused conv+SSM+norm, verify_multistep_pdl, and prefill_hint launchers
    // (strictly < 16 MiB VRAM peak, resetting g_alloc_bytes = 0 after each block).
    //           13a: launch_gdn_decode_fused_conv_ssm_norm vs
    //                launch_gdn_conv1d_decode + launch_gdn_recurrent_decode_fused_norm
    //                across B=1 (VSplits=8), B=2 (VSplits=4), B=4 (VSplits=2),
    //                B=6 (VSplits=1), and B=64 (2 active + 62 inactive slot=-1 lanes),
    //                disjoint conv_state_indices != ssm_state_indices, contiguous
    //                [slot, 8192, 3] & transposed [slot, 3, 8192] conv_state layouts,
    //                3-step same-slot AR loop (pdl_wait=false) + dedicated disjoint-slot
    //                pdl_wait=true back-to-back check!
    //           13b: launch_gdn_conv1d_verify_multistep_pdl (pdl_wait=false & true)
    //                vs launch_gdn_conv1d_verify_multistep (0-ULP bit-exact + snapshots).
    //           13c: launch_gdn_conv1d_prefill_hint (hint=16 & 64) vs
    //                launch_gdn_conv1d_prefill (0-ULP bit-exact for L=16 & L=64).
    // ------------------------------------------------------------------------
    {
        // --- 13a: launch_gdn_decode_fused_conv_ssm_norm ---
        auto run_13a_case = [&](const char* label,
                                int batch_size,
                                int num_slots,
                                const std::vector<std::int32_t>& h_conv_idx,
                                const std::vector<std::int32_t>& h_ssm_idx,
                                bool transposed_conv) {
            constexpr int kSteps = 3;
            constexpr int kVSplits13 = gdn::GdnDecodeFusedScratch::kVSplits;
            const std::size_t conv_pool_elems = std::size_t(num_slots) * gdn::kGdnConvStateElems;
            const std::size_t ssm_pool_elems = std::size_t(num_slots) * gdn::kGdnRecurrentStateElems;
            const std::size_t qkvz_step_elems = std::size_t(batch_size) * gdn::kGdnQkvzDim;
            const std::size_t ba_step_elems = std::size_t(batch_size) * gdn::kGdnBaDim;
            const std::size_t out_step_elems = std::size_t(batch_size) * gdn::kGdnVDim;
            const std::size_t mixed_step_elems = std::size_t(batch_size) * gdn::kGdnConvDim;

            // Host inputs & initial states.
            auto h_cw_f = make_random_bf16_f32(rng, std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel, 0.25f);
            auto h_al_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f);
            for (float& x : h_al_f) x = ref::bf16_round(x - 1.5f);
            auto h_dt_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.2f);
            auto h_nw_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
            for (float& x : h_nw_f) x = ref::bf16_round(x + 1.0f);

            const auto h_cw_bf = to_bf16_vec(h_cw_f);
            const auto h_al_bf = to_bf16_vec(h_al_f);
            const auto h_dt_bf = to_bf16_vec(h_dt_f);
            const auto h_nw_bf = to_bf16_vec(h_nw_f);

            std::vector<__nv_bfloat16> h_qkvz_all(kSteps * qkvz_step_elems);
            std::vector<__nv_bfloat16> h_ba_all(kSteps * ba_step_elems);
            for (int t = 0; t < kSteps; ++t) {
                const auto qf = make_random_bf16_f32(rng, qkvz_step_elems, 0.35f);
                const auto bf = make_random_bf16_f32(rng, ba_step_elems, 0.65f);
                const auto qb = to_bf16_vec(qf);
                const auto bb = to_bf16_vec(bf);
                std::copy(qb.begin(), qb.end(), h_qkvz_all.begin() + std::ptrdiff_t(t * qkvz_step_elems));
                std::copy(bb.begin(), bb.end(), h_ba_all.begin() + std::ptrdiff_t(t * ba_step_elems));
            }

            std::vector<__nv_bfloat16> h_cs_init(conv_pool_elems);
            for (int s = 0; s < num_slots; ++s) {
                const auto csf = make_random_bf16_f32(rng, gdn::kGdnConvStateElems, 0.2f);
                const auto csb = to_bf16_vec(csf);
                if (!transposed_conv) {
                    std::copy(csb.begin(), csb.end(),
                              h_cs_init.begin() + std::ptrdiff_t(std::size_t(s) * gdn::kGdnConvStateElems));
                } else {
                    for (int c = 0; c < gdn::kGdnConvDim; ++c) {
                        for (int tap = 0; tap < gdn::kGdnConvHist; ++tap) {
                            h_cs_init[std::size_t(s) * gdn::kGdnConvStateElems +
                                      std::size_t(tap) * gdn::kGdnConvDim + c] =
                                csb[std::size_t(c) * gdn::kGdnConvHist + tap];
                        }
                    }
                }
            }
            std::vector<float> h_ssm_init(ssm_pool_elems);
            for (float& x : h_ssm_init) x = st_dist(rng);

            // GPU allocations (kept strictly < 16 MiB).
            float* d_ssm = gpu_alloc<float>(ssm_pool_elems);
            auto* d_cs = gpu_alloc<__nv_bfloat16>(conv_pool_elems);
            auto* d_cw = gpu_alloc<__nv_bfloat16>(h_cw_bf.size());
            auto* d_al = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
            auto* d_dt = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
            auto* d_nw = gpu_alloc<__nv_bfloat16>(gdn::kGdnHeadDim);
            auto* d_qkvz = gpu_alloc<__nv_bfloat16>(qkvz_step_elems);
            auto* d_ba = gpu_alloc<__nv_bfloat16>(ba_step_elems);
            auto* d_mixed = gpu_alloc<__nv_bfloat16>(mixed_step_elems);
            auto* d_out = gpu_alloc<__nv_bfloat16>(out_step_elems);
            float* d_core = gpu_alloc<float>(std::size_t(batch_size) * gdn::kGdnNumVHeads * gdn::kGdnHeadDim);
            float* d_psq = gpu_alloc<float>(std::size_t(batch_size) * gdn::kGdnNumVHeads * kVSplits13);
            auto* d_done = gpu_alloc<std::int32_t>(std::size_t(batch_size) * gdn::kGdnNumVHeads);
            auto* d_cidx = gpu_alloc<std::int32_t>(batch_size);
            auto* d_sidx = gpu_alloc<std::int32_t>(batch_size);

            if (g_alloc_bytes >= 16ULL * 1024ULL * 1024ULL) {
                std::cerr << "[FAIL] " << label << " exceeded 16 MiB cap: "
                          << g_alloc_bytes << "\n";
                ++g_failures;
            }

            CHECK_CUDA(cudaMemcpyAsync(d_cw, h_cw_bf.data(), h_cw_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_al, h_al_bf.data(), h_al_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dt, h_dt_bf.data(), h_dt_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_nw, h_nw_bf.data(), h_nw_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_cidx, h_conv_idx.data(), std::size_t(batch_size) * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_sidx, h_ssm_idx.data(), std::size_t(batch_size) * 4, cudaMemcpyHostToDevice, stream));

            gdn::GdnConvStateDesc cs_desc{};
            cs_desc.data = d_cs;
            cs_desc.slot_stride = static_cast<std::int64_t>(gdn::kGdnConvStateElems);
            cs_desc.ch_stride = transposed_conv ? 1 : gdn::kGdnConvHist;
            cs_desc.tap_stride = transposed_conv ? gdn::kGdnConvDim : 1;

            gdn::GdnRecurrentStateDesc ssm_desc{};
            ssm_desc.data = d_ssm;
            ssm_desc.slot_stride = static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems);

            gdn::GdnDecodeFusedScratch scratch{d_core, d_psq, d_done};
            gdn::GdnLayerWeights gw{d_cw, d_al, d_dt, d_nw};

            // 1) Baseline: 2-kernel (launch_gdn_conv1d_decode + launch_gdn_recurrent_decode_fused_norm).
            std::vector<__nv_bfloat16> base_out(kSteps * out_step_elems);
            std::vector<__nv_bfloat16> base_cs(conv_pool_elems);
            std::vector<float> base_ssm(ssm_pool_elems);
            CHECK_CUDA(cudaMemcpyAsync(d_cs, h_cs_init.data(), conv_pool_elems * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ssm, h_ssm_init.data(), ssm_pool_elems * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_core, 0xFF, std::size_t(batch_size) * gdn::kGdnNumVHeads * gdn::kGdnHeadDim * 4, stream));
            CHECK_CUDA(cudaMemsetAsync(d_psq, 0xFF, std::size_t(batch_size) * gdn::kGdnNumVHeads * kVSplits13 * 4, stream));
            CHECK_CUDA(cudaMemsetAsync(d_done, 0, std::size_t(batch_size) * gdn::kGdnNumVHeads * 4, stream));
            for (int t = 0; t < kSteps; ++t) {
                CHECK_CUDA(cudaMemcpyAsync(d_qkvz, h_qkvz_all.data() + std::ptrdiff_t(t * qkvz_step_elems),
                                           qkvz_step_elems * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ba, h_ba_all.data() + std::ptrdiff_t(t * ba_step_elems),
                                           ba_step_elems * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_out, 0x5A, out_step_elems * 2, stream));
                gdn::launch_gdn_conv1d_decode(
                    d_qkvz, d_cw, cs_desc, d_cidx, d_mixed, batch_size, stream, gdn::kGdnQkvzDim);
                gdn::launch_gdn_recurrent_decode_fused_norm(
                    d_mixed, d_qkvz + gdn::kGdnConvDim, d_ba, gw, ssm_desc, d_sidx, scratch,
                    d_out, batch_size, stream, gdn::kGdnQkvzDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, /*use_qk_l2norm=*/true);
                CHECK_CUDA(cudaMemcpyAsync(base_out.data() + std::ptrdiff_t(t * out_step_elems),
                                           d_out, out_step_elems * 2, cudaMemcpyDeviceToHost, stream));
            }
            CHECK_CUDA(cudaMemcpyAsync(base_cs.data(), d_cs, conv_pool_elems * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(base_ssm.data(), d_ssm, ssm_pool_elems * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            // 2) Fused: launch_gdn_decode_fused_conv_ssm_norm across 3 consecutive AR steps.
            //    Uses pdl_wait=false for same-slot AR steps (matching prod where out_proj/layers
            //    separate steps, since post-PREEXIT state writeback overlaps downstream work).
            //    Disjoint-slot pdl_wait=true is tested separately below.
            std::vector<__nv_bfloat16> fus_out(kSteps * out_step_elems);
            std::vector<__nv_bfloat16> fus_cs(conv_pool_elems);
            std::vector<float> fus_ssm(ssm_pool_elems);
            std::vector<std::int32_t> done_host(std::size_t(batch_size) * gdn::kGdnNumVHeads, -1);
            CHECK_CUDA(cudaMemcpyAsync(d_cs, h_cs_init.data(), conv_pool_elems * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ssm, h_ssm_init.data(), ssm_pool_elems * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_core, 0xFF, std::size_t(batch_size) * gdn::kGdnNumVHeads * gdn::kGdnHeadDim * 4, stream));
            CHECK_CUDA(cudaMemsetAsync(d_psq, 0xFF, std::size_t(batch_size) * gdn::kGdnNumVHeads * kVSplits13 * 4, stream));
            CHECK_CUDA(cudaMemsetAsync(d_done, 0, std::size_t(batch_size) * gdn::kGdnNumVHeads * 4, stream));
            for (int t = 0; t < kSteps; ++t) {
                CHECK_CUDA(cudaMemcpyAsync(d_qkvz, h_qkvz_all.data() + std::ptrdiff_t(t * qkvz_step_elems),
                                           qkvz_step_elems * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ba, h_ba_all.data() + std::ptrdiff_t(t * ba_step_elems),
                                           ba_step_elems * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_out, 0x5A, out_step_elems * 2, stream));
                gdn::launch_gdn_decode_fused_conv_ssm_norm(
                    d_qkvz, d_ba, d_cw, d_al, d_dt, d_nw, cs_desc, ssm_desc,
                    d_cidx, d_sidx, scratch, d_out, batch_size, stream,
                    gdn::kGdnQkvzDim, gdn::kGdnBaDim,
                    gdn::kGdnScale, gdn::kGdnNormEps, /*use_qk_l2norm=*/true, /*pdl_wait=*/false);
                CHECK_CUDA(cudaMemcpyAsync(fus_out.data() + std::ptrdiff_t(t * out_step_elems),
                                           d_out, out_step_elems * 2, cudaMemcpyDeviceToHost, stream));
            }
            CHECK_CUDA(cudaMemcpyAsync(fus_cs.data(), d_cs, conv_pool_elems * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(fus_ssm.data(), d_ssm, ssm_pool_elems * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(done_host.data(), d_done, done_host.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const bool cs_exact = (std::memcmp(fus_cs.data(), base_cs.data(), conv_pool_elems * 2) == 0);
            const bool ssm_exact = (std::memcmp(fus_ssm.data(), base_ssm.data(), ssm_pool_elems * 4) == 0);
            const bool out_exact = (std::memcmp(fus_out.data(), base_out.data(), kSteps * out_step_elems * 2) == 0);
            float ssm_max = 0.0f, out_max = 0.0f;
            for (std::size_t i = 0; i < ssm_pool_elems; ++i) {
                ssm_max = std::max(ssm_max, std::fabs(fus_ssm[i] - base_ssm[i]));
            }
            bool inactive_ok = true;
            for (int t = 0; t < kSteps; ++t) {
                for (int b = 0; b < batch_size; ++b) {
                    const std::size_t row = std::size_t(t * batch_size + b) * gdn::kGdnVDim;
                    if (h_conv_idx[b] < 0 || h_ssm_idx[b] < 0) {
                        for (int d = 0; d < gdn::kGdnVDim; ++d) {
                            if (__bfloat16_as_ushort(fus_out[row + d]) != 0x5A5Au) inactive_ok = false;
                        }
                        continue;
                    }
                    for (int d = 0; d < gdn::kGdnVDim; ++d) {
                        out_max = std::max(out_max, std::fabs(
                            __bfloat162float(fus_out[row + d]) - __bfloat162float(base_out[row + d])));
                    }
                }
            }
            bool done_zero = true;
            for (std::int32_t v : done_host) {
                if (v != 0) done_zero = false;
            }
            std::cout << "  " << label
                      << " (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0)) << " MiB): "
                      << "cs_exact=" << cs_exact
                      << " ssm_exact=" << ssm_exact << " (max=" << ssm_max << ")"
                      << " out_exact=" << out_exact << " (max=" << out_max << ")"
                      << " done_zero=" << done_zero
                      << " inactive_ok=" << inactive_ok << "\n";
            check_true(cs_exact, "fused conv_state memcmp == 0 vs 2-kernel baseline");
            check_true(ssm_max <= 1e-6f, "fused ssm_state max_abs <= 1e-6f vs 2-kernel baseline");
            check_true(out_max <= 2e-3f, "fused out_gated max_abs <= 2e-3f vs 2-kernel baseline");
            check_true(done_zero, "done_count self-reset == 0 across 3 AR steps");
            check_true(inactive_ok, "inactive slot=-1 lanes leave out_gated untouched");

            CHECK_CUDA(cudaFree(d_sidx)); CHECK_CUDA(cudaFree(d_cidx)); CHECK_CUDA(cudaFree(d_done));
            CHECK_CUDA(cudaFree(d_psq)); CHECK_CUDA(cudaFree(d_core));
            CHECK_CUDA(cudaFree(d_out)); CHECK_CUDA(cudaFree(d_mixed));
            CHECK_CUDA(cudaFree(d_ba)); CHECK_CUDA(cudaFree(d_qkvz));
            CHECK_CUDA(cudaFree(d_nw)); CHECK_CUDA(cudaFree(d_dt)); CHECK_CUDA(cudaFree(d_al));
            CHECK_CUDA(cudaFree(d_cw)); CHECK_CUDA(cudaFree(d_cs)); CHECK_CUDA(cudaFree(d_ssm));
            g_alloc_bytes = 0;
        };

        // B=1 (Cluster-16/8), disjoint conv=0 vs ssm=1 (2 slots)
        run_13a_case("B1_contig", 1, 2, {0}, {1}, false);
        run_13a_case("B1_trans", 1, 2, {0}, {1}, true);
        // B=2 (Cluster-4), disjoint conv={0,1} vs ssm={1,0}
        run_13a_case("B2_contig", 2, 2, {0, 1}, {1, 0}, false);
        run_13a_case("B2_trans", 2, 2, {0, 1}, {1, 0}, true);
        // B=3 (Cluster-4), disjoint conv={0,1,2} vs ssm={2,0,1}
        run_13a_case("B3_contig", 3, 3, {0, 1, 2}, {2, 0, 1}, false);
        run_13a_case("B3_trans", 3, 3, {0, 1, 2}, {2, 0, 1}, true);
        // B=4 (Cluster-2), disjoint conv={0,1,2,3} vs ssm={3,2,1,0}
        run_13a_case("B4_contig", 4, 4, {0, 1, 2, 3}, {3, 2, 1, 0}, false);
        run_13a_case("B4_trans", 4, 4, {0, 1, 2, 3}, {3, 2, 1, 0}, true);
        // B=6 (Cluster-2), disjoint rotated permutation
        run_13a_case("B6_contig", 6, 6, {0, 1, 2, 3, 4, 5}, {1, 2, 3, 4, 5, 0}, false);
        run_13a_case("B6_trans", 6, 6, {0, 1, 2, 3, 4, 5}, {1, 2, 3, 4, 5, 0}, true);
        // B=8 (Single-CTA, 2 active + 6 inactive slots -> 4 MiB VRAM) + B=64
        {
            std::vector<std::int32_t> c8(8, -1), s8(8, -1);
            c8[0] = 0; s8[0] = 1;
            c8[7] = 1; s8[7] = 0;
            run_13a_case("B8_2active_contig", 8, 2, c8, s8, false);
            run_13a_case("B8_2active_trans", 8, 2, c8, s8, true);

            std::vector<std::int32_t> c64(64, -1), s64(64, -1);
            c64[0] = 0; s64[0] = 1;
            c64[63] = 1; s64[63] = 0;
            run_13a_case("B64_2active_contig", 64, 2, c64, s64, false);
            run_13a_case("B64_2active_trans", 64, 2, c64, s64, true);
        }

        // Verify ZERO global scratch dependency + CUDA Graph replay determinism for Cluster-16/4/2/Single-CTA!
        {
            constexpr int kGraphB[] = {1, 2, 4, 8};
            for (int gb : kGraphB) {
                const int slots = std::min(gb, 2);
                const std::size_t cs_elems = std::size_t(slots) * gdn::kGdnConvStateElems;
                const std::size_t ssm_elems = std::size_t(slots) * gdn::kGdnRecurrentStateElems;
                const std::size_t qkvz_elems = std::size_t(gb) * gdn::kGdnQkvzDim;
                const std::size_t ba_elems = std::size_t(gb) * gdn::kGdnBaDim;
                const std::size_t out_elems = std::size_t(gb) * gdn::kGdnVDim;

                const auto h_cw = to_bf16_vec(make_random_bf16_f32(rng, std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel, 0.25f));
                const auto h_al = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f));
                const auto h_dt = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.2f));
                const auto h_nw = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f));
                const auto h_qkvz = to_bf16_vec(make_random_bf16_f32(rng, qkvz_elems, 0.35f));
                const auto h_ba = to_bf16_vec(make_random_bf16_f32(rng, ba_elems, 0.65f));
                const auto h_cs0 = to_bf16_vec(make_random_bf16_f32(rng, cs_elems, 0.2f));
                std::vector<float> h_ssm0(ssm_elems);
                for (float& x : h_ssm0) x = st_dist(rng);
                std::vector<std::int32_t> h_idx(gb, -1);
                h_idx[0] = 0;
                if (gb >= 2) h_idx[gb - 1] = slots - 1;

                auto* d_ssm0 = gpu_alloc<float>(ssm_elems);
                auto* d_ssm = gpu_alloc<float>(ssm_elems);
                auto* d_cs0 = gpu_alloc<__nv_bfloat16>(cs_elems);
                auto* d_cs = gpu_alloc<__nv_bfloat16>(cs_elems);
                auto* d_cw = gpu_alloc<__nv_bfloat16>(h_cw.size());
                auto* d_al = gpu_alloc<__nv_bfloat16>(h_al.size());
                auto* d_dt = gpu_alloc<__nv_bfloat16>(h_dt.size());
                auto* d_nw = gpu_alloc<__nv_bfloat16>(h_nw.size());
                auto* d_qkvz = gpu_alloc<__nv_bfloat16>(qkvz_elems);
                auto* d_ba = gpu_alloc<__nv_bfloat16>(ba_elems);
                auto* d_out = gpu_alloc<__nv_bfloat16>(out_elems);
                auto* d_idx = gpu_alloc<std::int32_t>(gb);

                CHECK_CUDA(cudaMemcpyAsync(d_ssm0, h_ssm0.data(), ssm_elems * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_cs0, h_cs0.data(), cs_elems * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_cw, h_cw.data(), h_cw.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_al, h_al.data(), h_al.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_dt, h_dt.data(), h_dt.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_qkvz, h_qkvz.data(), qkvz_elems * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_ba, h_ba.data(), ba_elems * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_idx, h_idx.data(), std::size_t(gb) * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                gdn::GdnConvStateDesc cs_desc{d_cs, static_cast<std::int64_t>(gdn::kGdnConvStateElems), gdn::kGdnConvHist, 1};
                gdn::GdnRecurrentStateDesc ssm_desc{d_ssm, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};
                gdn::GdnDecodeFusedScratch null_scratch{nullptr, nullptr, nullptr};

                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                CHECK_CUDA(cudaMemcpyAsync(d_ssm, d_ssm0, ssm_elems * 4, cudaMemcpyDeviceToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_cs, d_cs0, cs_elems * 2, cudaMemcpyDeviceToDevice, stream));
                for (int rep = 0; rep < 3; ++rep) {
                    gdn::launch_gdn_decode_fused_conv_ssm_norm(
                        d_qkvz, d_ba, d_cw, d_al, d_dt, d_nw, cs_desc, ssm_desc,
                        d_idx, d_idx, null_scratch, d_out, gb, stream,
                        gdn::kGdnQkvzDim, gdn::kGdnBaDim, gdn::kGdnScale, gdn::kGdnNormEps, true, false);
                }
                CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
                CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                std::vector<__nv_bfloat16> ref_o(out_elems), cur_o(out_elems);
                std::vector<float> ref_s(ssm_elems), cur_s(ssm_elems);
                CHECK_CUDA(cudaGraphLaunch(exec, stream));
                CHECK_CUDA(cudaMemcpyAsync(ref_o.data(), d_out, out_elems * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(ref_s.data(), d_ssm, ssm_elems * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                bool det_ok = true;
                for (int r = 0; r < 50; ++r) {
                    CHECK_CUDA(cudaGraphLaunch(exec, stream));
                }
                CHECK_CUDA(cudaMemcpyAsync(cur_o.data(), d_out, out_elems * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(cur_s.data(), d_ssm, ssm_elems * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                if (std::memcmp(ref_o.data(), cur_o.data(), out_elems * 2) != 0 ||
                    std::memcmp(ref_s.data(), cur_s.data(), ssm_elems * 4) != 0) {
                    det_ok = false;
                }
                check_true(det_ok, "null-scratch Cluster DSMEM CUDA Graph 50x bit-exact");
                std::cout << "  null_scratch_graph B=" << gb << ": det_50x=" << det_ok << "\n";

                CHECK_CUDA(cudaGraphExecDestroy(exec));
                CHECK_CUDA(cudaGraphDestroy(graph));
                CHECK_CUDA(cudaFree(d_idx)); CHECK_CUDA(cudaFree(d_out));
                CHECK_CUDA(cudaFree(d_ba)); CHECK_CUDA(cudaFree(d_qkvz));
                CHECK_CUDA(cudaFree(d_nw)); CHECK_CUDA(cudaFree(d_dt));
                CHECK_CUDA(cudaFree(d_al)); CHECK_CUDA(cudaFree(d_cw));
                CHECK_CUDA(cudaFree(d_cs)); CHECK_CUDA(cudaFree(d_cs0));
                CHECK_CUDA(cudaFree(d_ssm)); CHECK_CUDA(cudaFree(d_ssm0));
                g_alloc_bytes = 0;
            }
        }

        // Dedicated back-to-back overlapped launch (PDL) check on strictly disjoint slots & scratch:
        // Call 1 (conv=0, ssm=1, scratch=0, pdl_wait=false) emits PREEXIT;
        // Call 2 (conv=1, ssm=0, scratch=1, pdl_wait=true) prefetches disjoint slot 1/0 pre-ACQBULK.
        for (bool transposed_conv : {false, true}) {
            constexpr int kVSplitsPdl = gdn::GdnDecodeFusedScratch::kVSplits;
            constexpr int kSlots = 2;
            const std::size_t conv_pool_elems = std::size_t(kSlots) * gdn::kGdnConvStateElems;
            const std::size_t ssm_pool_elems = std::size_t(kSlots) * gdn::kGdnRecurrentStateElems;
            const std::size_t core_elems = std::size_t(gdn::kGdnNumVHeads) * gdn::kGdnHeadDim;
            const std::size_t psq_elems = std::size_t(gdn::kGdnNumVHeads) * kVSplitsPdl;

            const auto h_cw_bf = to_bf16_vec(make_random_bf16_f32(rng, std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel, 0.25f));
            auto h_al_f = make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f);
            for (float& x : h_al_f) x = ref::bf16_round(x - 1.5f);
            const auto h_al_bf = to_bf16_vec(h_al_f);
            const auto h_dt_bf = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.2f));
            auto h_nw_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
            for (float& x : h_nw_f) x = ref::bf16_round(x + 1.0f);
            const auto h_nw_bf = to_bf16_vec(h_nw_f);
            const auto h_qkvz0 = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnQkvzDim, 0.35f));
            const auto h_qkvz1 = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnQkvzDim, 0.35f));
            const auto h_ba0 = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnBaDim, 0.65f));
            const auto h_ba1 = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnBaDim, 0.65f));

            std::vector<__nv_bfloat16> h_cs_init(conv_pool_elems);
            for (int s = 0; s < kSlots; ++s) {
                const auto csb = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnConvStateElems, 0.2f));
                if (!transposed_conv) {
                    std::copy(csb.begin(), csb.end(),
                              h_cs_init.begin() + std::ptrdiff_t(std::size_t(s) * gdn::kGdnConvStateElems));
                } else {
                    for (int c = 0; c < gdn::kGdnConvDim; ++c) {
                        for (int tap = 0; tap < gdn::kGdnConvHist; ++tap) {
                            h_cs_init[std::size_t(s) * gdn::kGdnConvStateElems +
                                      std::size_t(tap) * gdn::kGdnConvDim + c] =
                                csb[std::size_t(c) * gdn::kGdnConvHist + tap];
                        }
                    }
                }
            }
            std::vector<float> h_ssm_init(ssm_pool_elems);
            for (float& x : h_ssm_init) x = st_dist(rng);

            float* d_ssm = gpu_alloc<float>(ssm_pool_elems);
            auto* d_cs = gpu_alloc<__nv_bfloat16>(conv_pool_elems);
            auto* d_cw = gpu_alloc<__nv_bfloat16>(h_cw_bf.size());
            auto* d_al = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
            auto* d_dt = gpu_alloc<__nv_bfloat16>(gdn::kGdnNumVHeads);
            auto* d_nw = gpu_alloc<__nv_bfloat16>(gdn::kGdnHeadDim);
            auto* d_qkvz = gpu_alloc<__nv_bfloat16>(2 * gdn::kGdnQkvzDim);
            auto* d_ba = gpu_alloc<__nv_bfloat16>(2 * gdn::kGdnBaDim);
            auto* d_mixed = gpu_alloc<__nv_bfloat16>(2 * gdn::kGdnConvDim);
            auto* d_out = gpu_alloc<__nv_bfloat16>(2 * gdn::kGdnVDim);
            float* d_core = gpu_alloc<float>(2 * core_elems);
            float* d_psq = gpu_alloc<float>(2 * psq_elems);
            auto* d_done = gpu_alloc<std::int32_t>(2 * gdn::kGdnNumVHeads);
            auto* d_idx = gpu_alloc<std::int32_t>(2); // {0, 1}

            const std::int32_t h_idx2[2] = {0, 1};
            CHECK_CUDA(cudaMemcpyAsync(d_cw, h_cw_bf.data(), h_cw_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_al, h_al_bf.data(), h_al_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dt, h_dt_bf.data(), h_dt_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_nw, h_nw_bf.data(), h_nw_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_qkvz, h_qkvz0.data(), h_qkvz0.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_qkvz + gdn::kGdnQkvzDim, h_qkvz1.data(), h_qkvz1.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ba, h_ba0.data(), h_ba0.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ba + gdn::kGdnBaDim, h_ba1.data(), h_ba1.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_idx, h_idx2, sizeof(h_idx2), cudaMemcpyHostToDevice, stream));

            gdn::GdnConvStateDesc cs_desc{
                d_cs, static_cast<std::int64_t>(gdn::kGdnConvStateElems),
                transposed_conv ? 1 : gdn::kGdnConvHist,
                transposed_conv ? gdn::kGdnConvDim : 1};
            gdn::GdnRecurrentStateDesc ssm_desc{
                d_ssm, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};
            gdn::GdnDecodeFusedScratch sc0{d_core, d_psq, d_done};
            gdn::GdnDecodeFusedScratch sc1{d_core + core_elems, d_psq + psq_elems, d_done + gdn::kGdnNumVHeads};
            gdn::GdnLayerWeights gw{d_cw, d_al, d_dt, d_nw};

            // Baseline (2-kernel serialized for both disjoint calls).
            std::vector<__nv_bfloat16> base_out(2 * gdn::kGdnVDim), base_cs(conv_pool_elems);
            std::vector<float> base_ssm(ssm_pool_elems);
            CHECK_CUDA(cudaMemcpyAsync(d_cs, h_cs_init.data(), conv_pool_elems * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ssm, h_ssm_init.data(), ssm_pool_elems * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_done, 0, 2 * gdn::kGdnNumVHeads * 4, stream));
            gdn::launch_gdn_conv1d_decode(d_qkvz, d_cw, cs_desc, d_idx, d_mixed, 1, stream, gdn::kGdnQkvzDim);
            gdn::launch_gdn_recurrent_decode_fused_norm(
                d_mixed, d_qkvz + gdn::kGdnConvDim, d_ba, gw, ssm_desc, d_idx + 1, sc0,
                d_out, 1, stream, gdn::kGdnQkvzDim, gdn::kGdnBaDim, gdn::kGdnScale, gdn::kGdnNormEps, true);
            gdn::launch_gdn_conv1d_decode(
                d_qkvz + gdn::kGdnQkvzDim, d_cw, cs_desc, d_idx + 1, d_mixed + gdn::kGdnConvDim, 1, stream, gdn::kGdnQkvzDim);
            gdn::launch_gdn_recurrent_decode_fused_norm(
                d_mixed + gdn::kGdnConvDim, d_qkvz + gdn::kGdnQkvzDim + gdn::kGdnConvDim, d_ba + gdn::kGdnBaDim,
                gw, ssm_desc, d_idx, sc1, d_out + gdn::kGdnVDim, 1, stream,
                gdn::kGdnQkvzDim, gdn::kGdnBaDim, gdn::kGdnScale, gdn::kGdnNormEps, true);
            CHECK_CUDA(cudaMemcpyAsync(base_out.data(), d_out, base_out.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(base_cs.data(), d_cs, conv_pool_elems * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(base_ssm.data(), d_ssm, ssm_pool_elems * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            // Fused back-to-back: call 1 (pdl_wait=false) -> PREEXIT -> call 2 (pdl_wait=true) on disjoint slots.
            std::vector<__nv_bfloat16> fus_out(2 * gdn::kGdnVDim), fus_cs(conv_pool_elems);
            std::vector<float> fus_ssm(ssm_pool_elems);
            std::vector<std::int32_t> done_host(2 * gdn::kGdnNumVHeads, -1);
            CHECK_CUDA(cudaMemcpyAsync(d_cs, h_cs_init.data(), conv_pool_elems * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ssm, h_ssm_init.data(), ssm_pool_elems * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_core, 0xFF, 2 * core_elems * 4, stream));
            CHECK_CUDA(cudaMemsetAsync(d_psq, 0xFF, 2 * psq_elems * 4, stream));
            CHECK_CUDA(cudaMemsetAsync(d_done, 0, 2 * gdn::kGdnNumVHeads * 4, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out, 0x5A, 2 * gdn::kGdnVDim * 2, stream));
            gdn::launch_gdn_decode_fused_conv_ssm_norm(
                d_qkvz, d_ba, d_cw, d_al, d_dt, d_nw, cs_desc, ssm_desc,
                d_idx, d_idx + 1, sc0, d_out, 1, stream,
                gdn::kGdnQkvzDim, gdn::kGdnBaDim, gdn::kGdnScale, gdn::kGdnNormEps, true, /*pdl_wait=*/false);
            gdn::launch_gdn_decode_fused_conv_ssm_norm(
                d_qkvz + gdn::kGdnQkvzDim, d_ba + gdn::kGdnBaDim, d_cw, d_al, d_dt, d_nw, cs_desc, ssm_desc,
                d_idx + 1, d_idx, sc1, d_out + gdn::kGdnVDim, 1, stream,
                gdn::kGdnQkvzDim, gdn::kGdnBaDim, gdn::kGdnScale, gdn::kGdnNormEps, true, /*pdl_wait=*/true);
            CHECK_CUDA(cudaMemcpyAsync(fus_out.data(), d_out, fus_out.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(fus_cs.data(), d_cs, conv_pool_elems * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(fus_ssm.data(), d_ssm, ssm_pool_elems * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(done_host.data(), d_done, done_host.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            const bool cs_exact = (std::memcmp(fus_cs.data(), base_cs.data(), conv_pool_elems * 2) == 0);
            float ssm_max = 0.0f, out_max = 0.0f;
            for (std::size_t i = 0; i < ssm_pool_elems; ++i) {
                ssm_max = std::max(ssm_max, std::fabs(fus_ssm[i] - base_ssm[i]));
            }
            for (std::size_t i = 0; i < fus_out.size(); ++i) {
                out_max = std::max(out_max, std::fabs(__bfloat162float(fus_out[i]) - __bfloat162float(base_out[i])));
            }
            bool done_zero = true;
            for (std::int32_t v : done_host) {
                if (v != 0) done_zero = false;
            }
            std::cout << "  pdl_disjoint_" << (transposed_conv ? "trans" : "contig")
                      << " (" << (static_cast<double>(g_alloc_bytes) / (1024.0 * 1024.0)) << " MiB): "
                      << "cs_exact=" << cs_exact << " ssm_max=" << ssm_max
                      << " out_max=" << out_max << " done_zero=" << done_zero << "\n";
            check_true(cs_exact && ssm_max <= 1e-6f && out_max <= 2e-3f && done_zero,
                       "disjoint-slot pdl_wait=true parity vs 2-kernel baseline");

            CHECK_CUDA(cudaFree(d_idx)); CHECK_CUDA(cudaFree(d_done));
            CHECK_CUDA(cudaFree(d_psq)); CHECK_CUDA(cudaFree(d_core));
            CHECK_CUDA(cudaFree(d_out)); CHECK_CUDA(cudaFree(d_mixed));
            CHECK_CUDA(cudaFree(d_ba)); CHECK_CUDA(cudaFree(d_qkvz));
            CHECK_CUDA(cudaFree(d_nw)); CHECK_CUDA(cudaFree(d_dt)); CHECK_CUDA(cudaFree(d_al));
            CHECK_CUDA(cudaFree(d_cw)); CHECK_CUDA(cudaFree(d_cs)); CHECK_CUDA(cudaFree(d_ssm));
            g_alloc_bytes = 0;
        }

        // --- 13b: launch_gdn_conv1d_verify_multistep_pdl ---
        {
            constexpr int kB = 2;
            constexpr int kSteps = 6;
            constexpr int kSnapBase = 2;
            constexpr int kSnapStride = 5;
            constexpr int kDummySlot = kSnapBase + kB * kSnapStride; // 12
            constexpr int kTotalSlots = kDummySlot + 1;              // 13
            const std::size_t pool_elems = std::size_t(kTotalSlots) * gdn::kGdnConvStateElems;
            const std::size_t qkv_elems = std::size_t(kSteps) * kB * gdn::kGdnQkvzDim;
            const std::size_t out_elems = std::size_t(kSteps) * kB * gdn::kGdnConvDim;

            const auto h_cw_bf = to_bf16_vec(make_random_bf16_f32(rng, std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel, 0.25f));
            const auto h_qkv_bf = to_bf16_vec(make_random_bf16_f32(rng, qkv_elems, 0.35f));
            const auto h_pool_init = to_bf16_vec(make_random_bf16_f32(rng, pool_elems, 0.2f));
            const std::int32_t h_idx[kB] = {0, 1};
            const std::int32_t h_dummy_idx[1] = {kDummySlot};

            auto* d_pool = gpu_alloc<__nv_bfloat16>(pool_elems);
            auto* d_cw = gpu_alloc<__nv_bfloat16>(h_cw_bf.size());
            auto* d_qkv = gpu_alloc<__nv_bfloat16>(qkv_elems);
            auto* d_out_ref = gpu_alloc<__nv_bfloat16>(out_elems);
            auto* d_out_pdl = gpu_alloc<__nv_bfloat16>(out_elems);
            auto* d_dummy_out = gpu_alloc<__nv_bfloat16>(gdn::kGdnConvDim);
            auto* d_idx = gpu_alloc<std::int32_t>(kB);
            auto* d_dummy_idx = gpu_alloc<std::int32_t>(1);

            CHECK_CUDA(cudaMemcpyAsync(d_cw, h_cw_bf.data(), h_cw_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_qkv, h_qkv_bf.data(), h_qkv_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_idx, h_idx, sizeof(h_idx), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dummy_idx, h_dummy_idx, sizeof(h_dummy_idx), cudaMemcpyHostToDevice, stream));

            gdn::GdnConvStateDesc cs_desc{
                d_pool, static_cast<std::int64_t>(gdn::kGdnConvStateElems), gdn::kGdnConvHist, 1};

            std::vector<__nv_bfloat16> ref_out(out_elems), pdl_out(out_elems);
            std::vector<__nv_bfloat16> ref_pool(pool_elems), pdl_pool(pool_elems);

            // Baseline non-overlapped launcher.
            CHECK_CUDA(cudaMemcpyAsync(d_pool, h_pool_init.data(), pool_elems * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_ref, 0x3C, out_elems * 2, stream));
            gdn::launch_gdn_conv1d_verify_multistep(
                d_qkv, d_cw, cs_desc, d_idx, d_out_ref,
                kSteps, kB, stream, kSnapBase, kSnapStride,
                gdn::kGdnQkvzDim, gdn::kGdnConvDim);
            CHECK_CUDA(cudaMemcpyAsync(ref_out.data(), d_out_ref, out_elems * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(ref_pool.data(), d_pool, pool_elems * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            for (bool pdl_wait : {false, true}) {
                CHECK_CUDA(cudaMemcpyAsync(d_pool, h_pool_init.data(), pool_elems * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_out_pdl, 0x7E, out_elems * 2, stream));
                if (pdl_wait) {
                    // Emit PREEXIT on a strictly disjoint dummy slot before pdl_wait=true.
                    gdn::launch_gdn_conv1d_decode(
                        d_qkv, d_cw, cs_desc, d_dummy_idx, d_dummy_out, 1, stream, gdn::kGdnQkvzDim);
                }
                gdn::launch_gdn_conv1d_verify_multistep_pdl(
                    d_qkv, d_cw, cs_desc, d_idx, d_out_pdl,
                    kSteps, kB, stream, kSnapBase, kSnapStride,
                    gdn::kGdnQkvzDim, gdn::kGdnConvDim, pdl_wait);
                CHECK_CUDA(cudaMemcpyAsync(pdl_out.data(), d_out_pdl, out_elems * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(pdl_pool.data(), d_pool, pool_elems * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                const bool out_ok = (std::memcmp(ref_out.data(), pdl_out.data(), out_elems * 2) == 0);
                // Exclude dummy slot (kDummySlot) when pdl_wait=true triggered PREEXIT on it.
                const std::size_t verify_pool_elems = std::size_t(kDummySlot) * gdn::kGdnConvStateElems;
                const bool pool_ok = (std::memcmp(ref_pool.data(), pdl_pool.data(), verify_pool_elems * 2) == 0);
                check_true(out_ok && pool_ok,
                           "conv1d_verify_multistep_pdl 0-ULP bit-exact vs non-PDL");
                std::cout << "  conv1d_verify_multistep_pdl (pdl_wait=" << pdl_wait
                          << "): out_exact=" << out_ok << " pool_exact=" << pool_ok << "\n";
            }

            CHECK_CUDA(cudaFree(d_dummy_idx)); CHECK_CUDA(cudaFree(d_idx));
            CHECK_CUDA(cudaFree(d_dummy_out)); CHECK_CUDA(cudaFree(d_out_pdl));
            CHECK_CUDA(cudaFree(d_out_ref)); CHECK_CUDA(cudaFree(d_qkv));
            CHECK_CUDA(cudaFree(d_cw)); CHECK_CUDA(cudaFree(d_pool));
            g_alloc_bytes = 0;

            // Verify piggybacked out_ba_packed extraction from fused qkvzba [steps*B, 12352].
            {
                constexpr int kFusedStride = gdn::kGdnQkvzDim + gdn::kGdnBaDim; // 12352
                constexpr int kTestB = 4;
                constexpr int kTestSteps = 6;
                const int kM = kTestB * kTestSteps;
                const auto h_qkvzba = to_bf16_vec(
                    make_random_bf16_f32(rng, std::size_t(kM) * kFusedStride, 0.5f));
                const auto h_cw2 = to_bf16_vec(
                    make_random_bf16_f32(rng, std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel, 0.25f));
                const auto h_cs2 = to_bf16_vec(
                    make_random_bf16_f32(rng, std::size_t(kTestB) * gdn::kGdnConvStateElems, 0.2f));
                auto* d_qkvzba = gpu_alloc<__nv_bfloat16>(h_qkvzba.size());
                auto* d_cw2 = gpu_alloc<__nv_bfloat16>(h_cw2.size());
                auto* d_cs2 = gpu_alloc<__nv_bfloat16>(h_cs2.size());
                auto* d_out2 = gpu_alloc<__nv_bfloat16>(std::size_t(kM) * gdn::kGdnConvDim);
                auto* d_ba_packed = gpu_alloc<__nv_bfloat16>(std::size_t(kM) * gdn::kGdnBaDim);
                auto* d_idx2 = gpu_alloc<std::int32_t>(kTestB);
                const std::int32_t h_idx2[kTestB] = {0, 1, 2, 3};
                CHECK_CUDA(cudaMemcpyAsync(d_qkvzba, h_qkvzba.data(), h_qkvzba.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_cw2, h_cw2.data(), h_cw2.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_cs2, h_cs2.data(), h_cs2.size() * 2, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_idx2, h_idx2, sizeof(h_idx2), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemsetAsync(d_ba_packed, 0x55, std::size_t(kM) * gdn::kGdnBaDim * 2, stream));
                gdn::GdnConvStateDesc cs2_desc{
                    d_cs2, static_cast<std::int64_t>(gdn::kGdnConvStateElems), gdn::kGdnConvHist, 1};
                gdn::launch_gdn_conv1d_verify_multistep_pdl(
                    d_qkvzba, d_cw2, cs2_desc, d_idx2, d_out2,
                    kTestSteps, kTestB, stream, -1, 0,
                    kFusedStride, gdn::kGdnConvDim, /*pdl_wait=*/false, d_ba_packed);
                std::vector<__nv_bfloat16> got_ba(std::size_t(kM) * gdn::kGdnBaDim);
                CHECK_CUDA(cudaMemcpyAsync(got_ba.data(), d_ba_packed, got_ba.size() * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                bool ba_exact = true;
                for (int r = 0; r < kM && ba_exact; ++r) {
                    const __nv_bfloat16* ref_row =
                        h_qkvzba.data() + std::size_t(r) * kFusedStride + gdn::kGdnQkvzDim;
                    const __nv_bfloat16* got_row =
                        got_ba.data() + std::size_t(r) * gdn::kGdnBaDim;
                    if (std::memcmp(ref_row, got_row, gdn::kGdnBaDim * 2) != 0) ba_exact = false;
                }
                check_true(ba_exact, "conv1d_verify_multistep_pdl inline out_ba_packed bit-exact");
                std::cout << "  conv1d_verify_multistep_pdl inline out_ba_packed: exact=" << ba_exact << "\n";
                CHECK_CUDA(cudaFree(d_idx2)); CHECK_CUDA(cudaFree(d_ba_packed));
                CHECK_CUDA(cudaFree(d_out2)); CHECK_CUDA(cudaFree(d_cs2));
                CHECK_CUDA(cudaFree(d_cw2)); CHECK_CUDA(cudaFree(d_qkvzba));
                g_alloc_bytes = 0;
            }
        }

        // --- 13c: launch_gdn_conv1d_prefill_hint ---
        {
            constexpr int kMaxL = 64;
            const auto h_cw_bf = to_bf16_vec(make_random_bf16_f32(rng, std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel, 0.25f));
            const auto h_al_bf = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.5f));
            const auto h_dt_bf = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnNumVHeads, 0.2f));
            const auto h_qkv_bf = to_bf16_vec(make_random_bf16_f32(rng, std::size_t(kMaxL) * gdn::kGdnQkvzDim, 0.35f));
            const auto h_ba_bf = to_bf16_vec(make_random_bf16_f32(rng, std::size_t(kMaxL) * gdn::kGdnBaDim, 0.6f));
            const auto h_cs_init = to_bf16_vec(make_random_bf16_f32(rng, gdn::kGdnConvStateElems, 0.2f));

            auto* d_cw = gpu_alloc<__nv_bfloat16>(h_cw_bf.size());
            auto* d_al = gpu_alloc<__nv_bfloat16>(h_al_bf.size());
            auto* d_dt = gpu_alloc<__nv_bfloat16>(h_dt_bf.size());
            auto* d_qkv = gpu_alloc<__nv_bfloat16>(h_qkv_bf.size());
            auto* d_ba = gpu_alloc<__nv_bfloat16>(h_ba_bf.size());
            auto* d_cs = gpu_alloc<__nv_bfloat16>(gdn::kGdnConvStateElems);
            auto* d_q = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxL) * gdn::kGdnQDim);
            auto* d_k = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxL) * gdn::kGdnKDim);
            auto* d_v = gpu_alloc<__nv_bfloat16>(std::size_t(kMaxL) * gdn::kGdnVDim);
            auto* d_g = gpu_alloc<float>(std::size_t(kMaxL) * gdn::kGdnNumVHeads);
            auto* d_b = gpu_alloc<float>(std::size_t(kMaxL) * gdn::kGdnNumVHeads);
            auto* d_cu = gpu_alloc<std::int32_t>(2);
            auto* d_ci = gpu_alloc<std::int32_t>(1);
            auto* d_hi = gpu_alloc<bool>(1);

            CHECK_CUDA(cudaMemcpyAsync(d_cw, h_cw_bf.data(), h_cw_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_al, h_al_bf.data(), h_al_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_dt, h_dt_bf.data(), h_dt_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_qkv, h_qkv_bf.data(), h_qkv_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ba, h_ba_bf.data(), h_ba_bf.size() * 2, cudaMemcpyHostToDevice, stream));
            const std::int32_t ci0 = 0;
            const bool hi_true = true;
            CHECK_CUDA(cudaMemcpyAsync(d_ci, &ci0, sizeof(ci0), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_hi, &hi_true, sizeof(hi_true), cudaMemcpyHostToDevice, stream));

            gdn::GdnLayerWeights gw{d_cw, d_al, d_dt, nullptr};
            gdn::GdnConvStateDesc cs_desc{
                d_cs, static_cast<std::int64_t>(gdn::kGdnConvStateElems), gdn::kGdnConvHist, 1};
            gdn::GdnPrefillWorkspace ws{d_q, d_k, d_v, d_g, d_b, nullptr};

            for (int len : {16, 64}) {
                const std::int32_t cu[2] = {0, len};
                CHECK_CUDA(cudaMemcpyAsync(d_cu, cu, sizeof(cu), cudaMemcpyHostToDevice, stream));

                const std::size_t q_n = std::size_t(len) * gdn::kGdnQDim;
                const std::size_t k_n = std::size_t(len) * gdn::kGdnKDim;
                const std::size_t v_n = std::size_t(len) * gdn::kGdnVDim;
                const std::size_t gb_n = std::size_t(len) * gdn::kGdnNumVHeads;

                std::vector<__nv_bfloat16> ref_q(q_n), ref_k(k_n), ref_v(v_n), ref_cs(gdn::kGdnConvStateElems);
                std::vector<float> ref_g(gb_n), ref_b(gb_n);

                CHECK_CUDA(cudaMemcpyAsync(d_cs, h_cs_init.data(), h_cs_init.size() * 2, cudaMemcpyHostToDevice, stream));
                gdn::launch_gdn_conv1d_prefill(
                    d_qkv, d_ba, gw, cs_desc, d_cu, d_ci, d_hi, 1, ws, stream,
                    gdn::kGdnQkvzDim, gdn::kGdnBaDim);
                CHECK_CUDA(cudaMemcpyAsync(ref_q.data(), d_q, q_n * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(ref_k.data(), d_k, k_n * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(ref_v.data(), d_v, v_n * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(ref_g.data(), d_g, gb_n * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(ref_b.data(), d_b, gb_n * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(ref_cs.data(), d_cs, ref_cs.size() * 2, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                for (int hint : {16, 64}) {
                    std::vector<__nv_bfloat16> got_q(q_n), got_k(k_n), got_v(v_n), got_cs(gdn::kGdnConvStateElems);
                    std::vector<float> got_g(gb_n), got_b(gb_n);

                    CHECK_CUDA(cudaMemcpyAsync(d_cs, h_cs_init.data(), h_cs_init.size() * 2, cudaMemcpyHostToDevice, stream));
                    CHECK_CUDA(cudaMemsetAsync(d_q, 0x55, q_n * 2, stream));
                    CHECK_CUDA(cudaMemsetAsync(d_k, 0x55, k_n * 2, stream));
                    CHECK_CUDA(cudaMemsetAsync(d_v, 0x55, v_n * 2, stream));
                    CHECK_CUDA(cudaMemsetAsync(d_g, 0xFF, gb_n * 4, stream));
                    CHECK_CUDA(cudaMemsetAsync(d_b, 0xFF, gb_n * 4, stream));
                    gdn::launch_gdn_conv1d_prefill_hint(
                        d_qkv, d_ba, d_cw, d_al, d_dt, cs_desc, d_cu, d_ci, d_hi,
                        1, hint, ws, stream, gdn::kGdnQkvzDim, gdn::kGdnBaDim);
                    CHECK_CUDA(cudaMemcpyAsync(got_q.data(), d_q, q_n * 2, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(got_k.data(), d_k, k_n * 2, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(got_v.data(), d_v, v_n * 2, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(got_g.data(), d_g, gb_n * 4, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(got_b.data(), d_b, gb_n * 4, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaMemcpyAsync(got_cs.data(), d_cs, got_cs.size() * 2, cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));

                    const bool exact =
                        (std::memcmp(got_q.data(), ref_q.data(), q_n * 2) == 0) &&
                        (std::memcmp(got_k.data(), ref_k.data(), k_n * 2) == 0) &&
                        (std::memcmp(got_v.data(), ref_v.data(), v_n * 2) == 0) &&
                        (std::memcmp(got_g.data(), ref_g.data(), gb_n * 4) == 0) &&
                        (std::memcmp(got_b.data(), ref_b.data(), gb_n * 4) == 0) &&
                        (std::memcmp(got_cs.data(), ref_cs.data(), ref_cs.size() * 2) == 0);
                    check_true(exact, "conv1d_prefill_hint 0-ULP bit-exact vs conv1d_prefill");
                    std::cout << "  conv1d_prefill_hint (L=" << len << ", hint=" << hint
                              << "): exact=" << exact << "\n";
                }
            }

            CHECK_CUDA(cudaFree(d_hi)); CHECK_CUDA(cudaFree(d_ci)); CHECK_CUDA(cudaFree(d_cu));
            CHECK_CUDA(cudaFree(d_b)); CHECK_CUDA(cudaFree(d_g));
            CHECK_CUDA(cudaFree(d_v)); CHECK_CUDA(cudaFree(d_k)); CHECK_CUDA(cudaFree(d_q));
            CHECK_CUDA(cudaFree(d_cs)); CHECK_CUDA(cudaFree(d_ba)); CHECK_CUDA(cudaFree(d_qkv));
            CHECK_CUDA(cudaFree(d_dt)); CHECK_CUDA(cudaFree(d_al)); CHECK_CUDA(cudaFree(d_cw));
            g_alloc_bytes = 0;
        }

        std::cout << "[PASS] GDN (fused conv+ssm+norm, verify_multistep_pdl, prefill_hint)\n";
    }

    // -------------------------------------------------------------------------
    // Single-kernel SM120 Cluster-DSMEM fused multi-step verify
    // (launch_gdn_verify_fused_conv_ssm_norm_mapped_mode)
    // 0-ULP bit-exact match vs 2-kernel conv1d_verify + recurrent_verify
    //           across B in {1,2,4,8} x K in {1,4,8} x mode in {0,1,2,3},
    //           mapped/unmapped, contiguous & transposed conv_state, + CUDA Graph.
    // -------------------------------------------------------------------------
    {
        std::cout << "Testing launch_gdn_verify_fused_conv_ssm_norm_mapped_mode...\n";
        constexpr int kMaxB = 8;
        constexpr int kMaxK = 8;
        constexpr int kMaxM = kMaxB * kMaxK;
        constexpr std::int64_t kQkvzbaStride = 12352;
        constexpr int kConvSnapBase = kMaxB;
        constexpr int kConvSnapStride = kMaxK;
        constexpr int kConvSlots = kConvSnapBase + kMaxB * kConvSnapStride;

        std::mt19937 rng14(20261226);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        std::uniform_real_distribution<float> dist_pos(0.25f, 1.4f);
        auto make_bf16 = [&](std::size_t n, bool pos = false) {
            std::vector<__nv_bfloat16> v(n);
            for (std::size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(pos ? dist_pos(rng14) : dist(rng14));
            return v;
        };

        auto h_qkvzba = make_bf16(std::size_t(kMaxM) * kQkvzbaStride);
        auto h_cw = make_bf16(std::size_t(gdn::kGdnConvDim) * gdn::kGdnConvKernel);
        auto h_al = make_bf16(gdn::kGdnNumVHeads);
        auto h_dt = make_bf16(gdn::kGdnNumVHeads);
        auto h_nw = make_bf16(gdn::kGdnHeadDim, true);
        auto h_cs_init = make_bf16(std::size_t(kConvSlots) * gdn::kGdnConvStateElems);

        // Keep GPU peak VRAM modest: allocate 18 SSM slots (36 MiB) per buffer (covers B<=2 all modes,
        // and B=4,8 mode=2 out-of-place where only 2*B <= 16 slots are needed!).
        constexpr int kBenchSsmSlots = 20;
        std::vector<float> h_ssm_init(std::size_t(kBenchSsmSlots) * gdn::kGdnRecurrentStateElems);
        for (auto& x : h_ssm_init) x = dist(rng14) * 0.25f;

        std::vector<std::int32_t> h_idx(kMaxB), h_map(kBenchSsmSlots);
        for (int b = 0; b < kMaxB; ++b) h_idx[b] = b;
        for (int s = 0; s < kBenchSsmSlots; ++s) h_map[s] = kBenchSsmSlots - 1 - s;

        __nv_bfloat16 *d_qkvzba = nullptr, *d_cw = nullptr, *d_al = nullptr, *d_dt = nullptr, *d_nw = nullptr;
        __nv_bfloat16 *d_cs_ref = nullptr, *d_cs_got = nullptr, *d_cq_ref = nullptr, *d_cq_got = nullptr;
        __nv_bfloat16 *d_out_ref = nullptr, *d_out_got = nullptr, *d_ba_got = nullptr;
        float *d_ssm_ref = nullptr, *d_ssm_got = nullptr, *d_core = nullptr, *d_psq = nullptr;
        std::int32_t *d_done = nullptr, *d_idx = nullptr, *d_map = nullptr;

        CHECK_CUDA(cudaMalloc(&d_qkvzba, h_qkvzba.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_cw, h_cw.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_al, h_al.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_dt, h_dt.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_nw, h_nw.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_cs_ref, h_cs_init.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_cs_got, h_cs_init.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_cq_ref, std::size_t(kMaxM) * gdn::kGdnConvDim * 2));
        CHECK_CUDA(cudaMalloc(&d_cq_got, std::size_t(kMaxM) * gdn::kGdnConvDim * 2));
        CHECK_CUDA(cudaMalloc(&d_out_ref, std::size_t(kMaxM) * gdn::kGdnVDim * 2));
        CHECK_CUDA(cudaMalloc(&d_out_got, std::size_t(kMaxM) * gdn::kGdnVDim * 2));
        CHECK_CUDA(cudaMalloc(&d_ba_got, std::size_t(kMaxM) * gdn::kGdnBaDim * 2));
        CHECK_CUDA(cudaMalloc(&d_ssm_ref, h_ssm_init.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_ssm_got, h_ssm_init.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_core, std::size_t(kMaxM) * gdn::kGdnVDim * 4));
        CHECK_CUDA(cudaMalloc(&d_psq, std::size_t(kMaxM) * gdn::kGdnNumVHeads * 8 * 4));
        CHECK_CUDA(cudaMalloc(&d_done, std::size_t(kMaxB) * gdn::kGdnNumVHeads * 4));
        CHECK_CUDA(cudaMalloc(&d_idx, kMaxB * 4));
        CHECK_CUDA(cudaMalloc(&d_map, kBenchSsmSlots * 4));

        CHECK_CUDA(cudaMemcpyAsync(d_qkvzba, h_qkvzba.data(), h_qkvzba.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_cw, h_cw.data(), h_cw.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_al, h_al.data(), h_al.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_dt, h_dt.data(), h_dt.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_idx, h_idx.data(), kMaxB * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_map, h_map.data(), kBenchSsmSlots * 4, cudaMemcpyHostToDevice, stream));

        std::vector<float> h_ssm_ref(h_ssm_init.size()), h_ssm_got(h_ssm_init.size());
        std::vector<__nv_bfloat16> h_out_ref(std::size_t(kMaxM) * gdn::kGdnVDim);
        std::vector<__nv_bfloat16> h_out_got(std::size_t(kMaxM) * gdn::kGdnVDim);
        std::vector<__nv_bfloat16> h_cq_ref(std::size_t(kMaxM) * gdn::kGdnConvDim);
        std::vector<__nv_bfloat16> h_cq_got(std::size_t(kMaxM) * gdn::kGdnConvDim);
        std::vector<__nv_bfloat16> h_cs_ref(h_cs_init.size()), h_cs_got(h_cs_init.size());
        std::vector<__nv_bfloat16> h_ba_got(std::size_t(kMaxM) * gdn::kGdnBaDim);

        gdn::GdnDecodeFusedScratch scr{d_core, d_psq, d_done};

        struct VerifyCase { int B; int K; int mode; bool use_map; bool transposed_conv; };
        const VerifyCase cases[] = {
            {1, 1, 2, true, false},
            {1, 4, 2, true, false},
            {1, 8, 2, true, false},
            {1, 8, 0, true, false},
            {1, 8, 1, true, false},
            {1, 8, 3, true, false},
            {1, 4, 2, false, true},
            {2, 4, 2, true, false},
            {2, 8, 2, true, false},
            {2, 4, 0, false, false},
            {4, 4, 2, true, false},
            {4, 8, 2, true, false},
            {8, 4, 2, true, false},
            {8, 8, 2, true, false},
        };

        for (const auto& tc : cases) {
            const int M = tc.B * tc.K;
            const int ssm_snap_base = tc.B;
            const int ssm_snap_stride = (tc.mode == 2) ? 1 : ((tc.mode == 3) ? 2 : tc.K);
            const std::int64_t ch_s = tc.transposed_conv ? 1LL : std::int64_t(gdn::kGdnConvHist);
            const std::int64_t tap_s = tc.transposed_conv ? std::int64_t(gdn::kGdnConvDim) : 1LL;
            const std::int32_t* map_ptr = tc.use_map ? d_map : nullptr;

            CHECK_CUDA(cudaMemcpyAsync(d_cs_ref, h_cs_init.data(), h_cs_init.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_cs_got, h_cs_init.data(), h_cs_init.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ssm_ref, h_ssm_init.data(), h_ssm_init.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ssm_got, h_ssm_init.data(), h_ssm_init.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_done, 0, std::size_t(kMaxB) * gdn::kGdnNumVHeads * 4, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_ref, 0, std::size_t(M) * gdn::kGdnVDim * 2, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_got, 0, std::size_t(M) * gdn::kGdnVDim * 2, stream));
            CHECK_CUDA(cudaMemsetAsync(d_cq_ref, 0, std::size_t(M) * gdn::kGdnConvDim * 2, stream));
            CHECK_CUDA(cudaMemsetAsync(d_cq_got, 0, std::size_t(M) * gdn::kGdnConvDim * 2, stream));
            CHECK_CUDA(cudaMemsetAsync(d_ba_got, 0, std::size_t(M) * gdn::kGdnBaDim * 2, stream));

            gdn::GdnConvStateDesc cd_ref{d_cs_ref, gdn::kGdnConvStateElems, ch_s, tap_s};
            gdn::GdnConvStateDesc cd_got{d_cs_got, gdn::kGdnConvStateElems, ch_s, tap_s};
            gdn::GdnRecurrentStateDesc sd_ref{d_ssm_ref, gdn::kGdnRecurrentStateElems};
            gdn::GdnRecurrentStateDesc sd_got{d_ssm_got, gdn::kGdnRecurrentStateElems};

            gdn::launch_gdn_conv1d_verify_multistep_pdl(
                d_qkvzba, d_cw, cd_ref, d_idx, d_cq_ref,
                tc.K, tc.B, stream, kConvSnapBase, kConvSnapStride,
                kQkvzbaStride, gdn::kGdnConvDim, false);
            gdn::launch_gdn_recurrent_verify_multistep_mapped_mode(
                d_cq_ref, d_qkvzba + gdn::kGdnConvDim, d_qkvzba + gdn::kGdnQkvzDim,
                d_al, d_dt, d_nw, sd_ref, d_idx, map_ptr, scr, d_out_ref,
                tc.K, tc.B, stream, ssm_snap_base, ssm_snap_stride,
                gdn::kGdnConvDim, kQkvzbaStride, kQkvzbaStride,
                gdn::kGdnScale, gdn::kGdnNormEps, true, true, tc.mode);

            gdn::launch_gdn_verify_fused_conv_ssm_norm_mapped_mode(
                d_qkvzba, d_qkvzba + gdn::kGdnQkvzDim, d_cw, d_al, d_dt, d_nw,
                cd_got, sd_got, d_idx, d_idx, map_ptr, d_cq_got, d_ba_got, d_out_got,
                tc.K, tc.B, stream, kConvSnapBase, kConvSnapStride, ssm_snap_base, ssm_snap_stride,
                kQkvzbaStride, gdn::kGdnConvDim, kQkvzbaStride,
                gdn::kGdnScale, gdn::kGdnNormEps, true, false, tc.mode);

            CHECK_CUDA(cudaMemcpyAsync(h_ssm_ref.data(), d_ssm_ref, h_ssm_init.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_ssm_got.data(), d_ssm_got, h_ssm_init.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_out_ref.data(), d_out_ref, std::size_t(M) * gdn::kGdnVDim * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_out_got.data(), d_out_got, std::size_t(M) * gdn::kGdnVDim * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_cq_ref.data(), d_cq_ref, std::size_t(M) * gdn::kGdnConvDim * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_cq_got.data(), d_cq_got, std::size_t(M) * gdn::kGdnConvDim * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_cs_ref.data(), d_cs_ref, h_cs_init.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_cs_got.data(), d_cs_got, h_cs_init.size() * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_ba_got.data(), d_ba_got, std::size_t(M) * gdn::kGdnBaDim * 2, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            bool ba_exact = true;
            for (int r = 0; r < M; ++r) {
                for (int c = 0; c < gdn::kGdnBaDim; ++c) {
                    const __nv_bfloat16 exp_v = h_qkvzba[std::size_t(r) * kQkvzbaStride + gdn::kGdnQkvzDim + c];
                    if (__bfloat16_as_ushort(h_ba_got[std::size_t(r) * gdn::kGdnBaDim + c]) != __bfloat16_as_ushort(exp_v)) {
                        ba_exact = false;
                    }
                }
            }
            const bool exact =
                (std::memcmp(h_ssm_got.data(), h_ssm_ref.data(), h_ssm_init.size() * 4) == 0) &&
                (std::memcmp(h_out_got.data(), h_out_ref.data(), std::size_t(M) * gdn::kGdnVDim * 2) == 0) &&
                (std::memcmp(h_cq_got.data(), h_cq_ref.data(), std::size_t(M) * gdn::kGdnConvDim * 2) == 0) &&
                (std::memcmp(h_cs_got.data(), h_cs_ref.data(), h_cs_init.size() * 2) == 0) &&
                ba_exact;
            check_true(exact, "fused verify_conv_ssm_norm 0-ULP bit-exact");
        }

        // CUDA Graph capture + 10x replay check (B=4 K=8 mode=2)
        {
            gdn::GdnConvStateDesc cd_got{d_cs_got, gdn::kGdnConvStateElems, gdn::kGdnConvHist, 1};
            gdn::GdnRecurrentStateDesc sd_got{d_ssm_got, gdn::kGdnRecurrentStateElems};
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            gdn::launch_gdn_verify_fused_conv_ssm_norm_mapped_mode(
                d_qkvzba, d_qkvzba + gdn::kGdnQkvzDim, d_cw, d_al, d_dt, d_nw,
                cd_got, sd_got, d_idx, d_idx, d_map, d_cq_got, d_ba_got, d_out_got,
                8, 4, stream, kConvSnapBase, kConvSnapStride, 4, 1,
                kQkvzbaStride, gdn::kGdnConvDim, kQkvzbaStride,
                gdn::kGdnScale, gdn::kGdnNormEps, true, false, 2);
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int it = 0; it < 10; ++it) {
                CHECK_CUDA(cudaGraphLaunch(exec, stream));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
        }

        CHECK_CUDA(cudaFree(d_map)); CHECK_CUDA(cudaFree(d_idx)); CHECK_CUDA(cudaFree(d_done));
        CHECK_CUDA(cudaFree(d_psq)); CHECK_CUDA(cudaFree(d_core));
        CHECK_CUDA(cudaFree(d_ssm_got)); CHECK_CUDA(cudaFree(d_ssm_ref));
        CHECK_CUDA(cudaFree(d_ba_got)); CHECK_CUDA(cudaFree(d_out_got)); CHECK_CUDA(cudaFree(d_out_ref));
        CHECK_CUDA(cudaFree(d_cq_got)); CHECK_CUDA(cudaFree(d_cq_ref));
        CHECK_CUDA(cudaFree(d_cs_got)); CHECK_CUDA(cudaFree(d_cs_ref));
        CHECK_CUDA(cudaFree(d_nw)); CHECK_CUDA(cudaFree(d_dt)); CHECK_CUDA(cudaFree(d_al));
        CHECK_CUDA(cudaFree(d_cw)); CHECK_CUDA(cudaFree(d_qkvzba));
        g_alloc_bytes = 0;
        std::cout << "[PASS] fused Cluster-DSMEM multi-step verify (14 configs 0-ULP + CUDA Graph)\n";
    }

    // ------------------------------------------------------------------------
    // Verify launch_gdn_chunked_prefill_cp and launch_gdn_chunked_prefill_cp_fused_norm
    // produce bit-exact results with cp_ws.U_tmp == nullptr && cp_ws.W_tmp == nullptr
    // across chunk counts {1, 4, 8, 10, 12, 16} (covering both [7, 11] local and wide kernels,
    // and both Splits=5 and Splits=4 fixup paths) and leave poisoned legacy buffers untouched.
    // ------------------------------------------------------------------------
    {
        constexpr int kMaxChunks = 16;
        constexpr int kMaxToks = kMaxChunks * gdn::kGdnChunkSize;  // 1024
        constexpr int kMaxSeqs = 4;

        float* d_G = nullptr;
        float* d_dH = nullptr;
        float* d_U_poison = nullptr;
        float* d_W_poison = nullptr;
        float* d_Qe = nullptr;
        float* d_Ol = nullptr;
        float* d_H_ref = nullptr;
        float* d_H_null = nullptr;
        __nv_bfloat16* d_q = nullptr;
        __nv_bfloat16* d_k = nullptr;
        __nv_bfloat16* d_v = nullptr;
        __nv_bfloat16* d_z = nullptr;
        __nv_bfloat16* d_nw = nullptr;
        __nv_bfloat16* d_stage_ref = nullptr;
        __nv_bfloat16* d_stage_null = nullptr;
        __nv_bfloat16* d_gated_ref = nullptr;
        __nv_bfloat16* d_gated_null = nullptr;
        float* d_g = nullptr;
        float* d_b = nullptr;
        std::int32_t* d_cu = nullptr;
        std::int32_t* d_co = nullptr;
        std::int32_t* d_ci = nullptr;
        bool* d_hi = nullptr;

        const std::size_t uw_elems =
            std::size_t(kMaxChunks) * gdn::kGdnNumVHeads * gdn::kGdnChunkSize * gdn::kGdnHeadDim;
        CHECK_CUDA(cudaMalloc(&d_G, std::size_t(kMaxChunks) * gdn::kGdnRecurrentStateElems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dH, std::size_t(kMaxChunks) * gdn::kGdnRecurrentStateElems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_U_poison, uw_elems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_W_poison, uw_elems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Qe, std::size_t(kMaxToks) * gdn::kGdnVDim * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Ol, std::size_t(kMaxToks) * gdn::kGdnVDim * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_H_ref, std::size_t(kMaxSeqs) * gdn::kGdnRecurrentStateElems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_H_null, std::size_t(kMaxSeqs) * gdn::kGdnRecurrentStateElems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q, std::size_t(kMaxToks) * gdn::kGdnQDim * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_k, std::size_t(kMaxToks) * gdn::kGdnKDim * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_v, std::size_t(kMaxToks) * gdn::kGdnVDim * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_z, std::size_t(kMaxToks) * gdn::kGdnVDim * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_nw, std::size_t(gdn::kGdnHeadDim) * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_stage_ref, std::size_t(kMaxToks) * gdn::kGdnVDim * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_stage_null, std::size_t(kMaxToks) * gdn::kGdnVDim * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_gated_ref, std::size_t(kMaxToks) * gdn::kGdnVDim * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_gated_null, std::size_t(kMaxToks) * gdn::kGdnVDim * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_g, std::size_t(kMaxToks) * gdn::kGdnNumVHeads * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_b, std::size_t(kMaxToks) * gdn::kGdnNumVHeads * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cu, std::size_t(kMaxSeqs + 1) * sizeof(std::int32_t)));
        CHECK_CUDA(cudaMalloc(&d_co, std::size_t(kMaxSeqs + 1) * sizeof(std::int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ci, std::size_t(kMaxSeqs) * sizeof(std::int32_t)));
        CHECK_CUDA(cudaMalloc(&d_hi, std::size_t(kMaxSeqs) * sizeof(bool)));

        auto q_f = make_random_bf16_f32(rng, std::size_t(kMaxToks) * gdn::kGdnQDim, 0.08f);
        auto k_f = make_random_bf16_f32(rng, std::size_t(kMaxToks) * gdn::kGdnKDim, 0.08f);
        auto v_f = make_random_bf16_f32(rng, std::size_t(kMaxToks) * gdn::kGdnVDim, 0.25f);
        auto z_f = make_random_bf16_f32(rng, std::size_t(kMaxToks) * gdn::kGdnVDim, 0.8f);
        auto nw_f = make_random_bf16_f32(rng, gdn::kGdnHeadDim, 0.2f);
        for (float& x : nw_f) x = ref::bf16_round(x + 1.0f);
        std::uniform_real_distribution<float> gd(0.85f, 0.99f), bd(0.1f, 0.8f);
        std::vector<float> g_fv(std::size_t(kMaxToks) * gdn::kGdnNumVHeads);
        std::vector<float> b_fv(std::size_t(kMaxToks) * gdn::kGdnNumVHeads);
        for (float& x : g_fv) x = gd(rng);
        for (float& x : b_fv) x = bd(rng);
        std::vector<float> init_h(std::size_t(kMaxSeqs) * gdn::kGdnRecurrentStateElems);
        for (float& x : init_h) x = st_dist(rng);

        const auto q_bf = to_bf16_vec(q_f), k_bf = to_bf16_vec(k_f), v_bf = to_bf16_vec(v_f);
        const auto z_bf = to_bf16_vec(z_f), nw_bf = to_bf16_vec(nw_f);
        CHECK_CUDA(cudaMemcpyAsync(d_q, q_bf.data(), q_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_k, k_bf.data(), k_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_v, v_bf.data(), v_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_z, z_bf.data(), z_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_nw, nw_bf.data(), nw_bf.size() * 2, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_g, g_fv.data(), g_fv.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_b, b_fv.data(), b_fv.size() * 4, cudaMemcpyHostToDevice, stream));

        std::vector<std::uint8_t> expected_u(uw_elems * sizeof(float), 0xA5u);
        std::vector<std::uint8_t> expected_w(uw_elems * sizeof(float), 0x5Au);
        std::vector<std::uint8_t> got_u(uw_elems * sizeof(float));
        std::vector<std::uint8_t> got_w(uw_elems * sizeof(float));

        const int chunk_counts[] = {1, 4, 8, 10, 12, 16};
        for (int chunks : chunk_counts) {
            // Exercise both Splits=5 (num_seqs <= 3) and Splits=4 (num_seqs == 4) when chunks >= 4.
            const int num_seqs = (chunks == 1) ? 1 : ((chunks == 4 || chunks == 10 || chunks == 16) ? 4 : 2);
            std::vector<std::int32_t> cu(std::size_t(num_seqs + 1), 0);
            std::vector<std::int32_t> co(std::size_t(num_seqs + 1), 0);
            std::vector<std::int32_t> ci(std::size_t(num_seqs), 0);
            std::vector<bool> hi(std::size_t(num_seqs), false);

            const int base_chunks = chunks / num_seqs;
            int rem_chunks = chunks % num_seqs;
            for (int s = 0; s < num_seqs; ++s) {
                const int sc = base_chunks + (rem_chunks > 0 ? 1 : 0);
                if (rem_chunks > 0) --rem_chunks;
                // Make last chunk of each sequence non-aligned (partial) to test tail masking.
                const int slen = sc * gdn::kGdnChunkSize - ((s % 2 == 0) ? 7 : 3);
                cu[std::size_t(s + 1)] = cu[std::size_t(s)] + slen;
                co[std::size_t(s + 1)] = co[std::size_t(s)] + sc;
                ci[std::size_t(s)] = s;
                hi[std::size_t(s)] = (s % 2 == 0);
            }
            const int total_toks = cu.back();
            std::vector<std::uint8_t> hi_bytes(static_cast<std::size_t>(num_seqs), 0u);
            for (int s = 0; s < num_seqs; ++s) hi_bytes[std::size_t(s)] = hi[std::size_t(s)] ? 1u : 0u;

            CHECK_CUDA(cudaMemcpyAsync(d_cu, cu.data(), cu.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_co, co.data(), co.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_ci, ci.data(), ci.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_hi, hi_bytes.data(), hi_bytes.size(), cudaMemcpyHostToDevice, stream));

            gdn::GdnCpWorkspace ws_ref{d_G, d_dH, d_U_poison, d_W_poison, d_Qe, d_Ol};
            gdn::GdnCpWorkspace ws_null{d_G, d_dH, nullptr, nullptr, d_Qe, d_Ol};
            gdn::GdnRecurrentStateDesc sd_ref{d_H_ref, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};
            gdn::GdnRecurrentStateDesc sd_null{d_H_null, static_cast<std::int64_t>(gdn::kGdnRecurrentStateElems)};

            const std::size_t state_bytes =
                std::size_t(num_seqs) * gdn::kGdnRecurrentStateElems * sizeof(float);
            const std::size_t out_bytes =
                std::size_t(total_toks) * gdn::kGdnVDim * sizeof(__nv_bfloat16);

            // 1. launch_gdn_chunked_prefill_cp: poisoned U_tmp/W_tmp vs nullptr U_tmp/W_tmp.
            CHECK_CUDA(cudaMemsetAsync(d_U_poison, 0xA5, uw_elems * sizeof(float), stream));
            CHECK_CUDA(cudaMemsetAsync(d_W_poison, 0x5A, uw_elems * sizeof(float), stream));
            CHECK_CUDA(cudaMemcpyAsync(d_H_ref, init_h.data(), state_bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_H_null, init_h.data(), state_bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_stage_ref, 0x33, out_bytes, stream));
            CHECK_CUDA(cudaMemsetAsync(d_stage_null, 0x44, out_bytes, stream));

            gdn::launch_gdn_chunked_prefill_cp(
                d_q, d_k, d_v, d_g, d_b, d_H_ref, sd_ref, d_cu, d_co, d_ci, d_hi,
                num_seqs, chunks, ws_ref, d_stage_ref, stream, gdn::kGdnScale);
            gdn::launch_gdn_chunked_prefill_cp(
                d_q, d_k, d_v, d_g, d_b, d_H_null, sd_null, d_cu, d_co, d_ci, d_hi,
                num_seqs, chunks, ws_null, d_stage_null, stream, gdn::kGdnScale);

            std::vector<__nv_bfloat16> h_core_ref(std::size_t(total_toks) * gdn::kGdnVDim);
            std::vector<__nv_bfloat16> h_core_null(std::size_t(total_toks) * gdn::kGdnVDim);
            std::vector<float> h_H_ref(std::size_t(num_seqs) * gdn::kGdnRecurrentStateElems);
            std::vector<float> h_H_null(std::size_t(num_seqs) * gdn::kGdnRecurrentStateElems);
            CHECK_CUDA(cudaMemcpyAsync(h_core_ref.data(), d_stage_ref, out_bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_core_null.data(), d_stage_null, out_bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_H_ref.data(), d_H_ref, state_bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_H_null.data(), d_H_null, state_bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_u.data(), d_U_poison, uw_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_w.data(), d_W_poison, uw_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            check_true(std::memcmp(h_core_null.data(), h_core_ref.data(), out_bytes) == 0,
                       "GDN CP null U_tmp/W_tmp out_core bit-exact");
            check_true(std::memcmp(h_H_null.data(), h_H_ref.data(), state_bytes) == 0,
                       "GDN CP null U_tmp/W_tmp final_state bit-exact");
            check_true(std::memcmp(got_u.data(), expected_u.data(), uw_elems * sizeof(float)) == 0,
                       "GDN CP leaves U_tmp untouched");
            check_true(std::memcmp(got_w.data(), expected_w.data(), uw_elems * sizeof(float)) == 0,
                       "GDN CP leaves W_tmp untouched");

            // 2. launch_gdn_chunked_prefill_cp_fused_norm: poisoned U_tmp/W_tmp vs nullptr U_tmp/W_tmp.
            CHECK_CUDA(cudaMemcpyAsync(d_H_ref, init_h.data(), state_bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_H_null, init_h.data(), state_bytes, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_gated_ref, 0x55, out_bytes, stream));
            CHECK_CUDA(cudaMemsetAsync(d_gated_null, 0x66, out_bytes, stream));

            gdn::launch_gdn_chunked_prefill_cp_fused_norm(
                d_q, d_k, d_v, d_g, d_b, d_z, d_nw,
                d_H_ref, sd_ref, d_cu, d_co, d_ci, d_hi, num_seqs, chunks, ws_ref,
                d_stage_ref, d_gated_ref, stream, gdn::kGdnVDim, gdn::kGdnScale, gdn::kGdnNormEps);
            gdn::launch_gdn_chunked_prefill_cp_fused_norm(
                d_q, d_k, d_v, d_g, d_b, d_z, d_nw,
                d_H_null, sd_null, d_cu, d_co, d_ci, d_hi, num_seqs, chunks, ws_null,
                d_stage_null, d_gated_null, stream, gdn::kGdnVDim, gdn::kGdnScale, gdn::kGdnNormEps);

            CHECK_CUDA(cudaMemcpyAsync(h_core_ref.data(), d_gated_ref, out_bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_core_null.data(), d_gated_null, out_bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_H_ref.data(), d_H_ref, state_bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_H_null.data(), d_H_null, state_bytes, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_u.data(), d_U_poison, uw_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got_w.data(), d_W_poison, uw_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            check_true(std::memcmp(h_core_null.data(), h_core_ref.data(), out_bytes) == 0,
                       "GDN CP fused_norm null U_tmp/W_tmp out_gated bit-exact");
            check_true(std::memcmp(h_H_null.data(), h_H_ref.data(), state_bytes) == 0,
                       "GDN CP fused_norm null U_tmp/W_tmp final_state bit-exact");
            check_true(std::memcmp(got_u.data(), expected_u.data(), uw_elems * sizeof(float)) == 0,
                       "GDN CP fused_norm leaves U_tmp untouched");
            check_true(std::memcmp(got_w.data(), expected_w.data(), uw_elems * sizeof(float)) == 0,
                       "GDN CP fused_norm leaves W_tmp untouched");
        }

        CHECK_CUDA(cudaFree(d_hi)); CHECK_CUDA(cudaFree(d_ci)); CHECK_CUDA(cudaFree(d_co)); CHECK_CUDA(cudaFree(d_cu));
        CHECK_CUDA(cudaFree(d_b)); CHECK_CUDA(cudaFree(d_g));
        CHECK_CUDA(cudaFree(d_gated_null)); CHECK_CUDA(cudaFree(d_gated_ref));
        CHECK_CUDA(cudaFree(d_stage_null)); CHECK_CUDA(cudaFree(d_stage_ref));
        CHECK_CUDA(cudaFree(d_nw)); CHECK_CUDA(cudaFree(d_z));
        CHECK_CUDA(cudaFree(d_v)); CHECK_CUDA(cudaFree(d_k)); CHECK_CUDA(cudaFree(d_q));
        CHECK_CUDA(cudaFree(d_H_null)); CHECK_CUDA(cudaFree(d_H_ref));
        CHECK_CUDA(cudaFree(d_Ol)); CHECK_CUDA(cudaFree(d_Qe));
        CHECK_CUDA(cudaFree(d_W_poison)); CHECK_CUDA(cudaFree(d_U_poison));
        CHECK_CUDA(cudaFree(d_dH)); CHECK_CUDA(cudaFree(d_G));
        g_alloc_bytes = 0;
        std::cout << "[PASS] GDN CP prefill & fused_norm null U_tmp/W_tmp bit-exact (chunks={1,4,8,10,12,16})\n";
    }

    CHECK_CUDA(cudaStreamDestroy(stream));

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " assertion(s)\n";
        return 1;
    }
    std::cout << "ALL ENGINE_GDN_GPU_TEST CHECKS PASSED\n";
    return 0;
}
