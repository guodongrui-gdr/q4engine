#include "engine/models/qwen4/engine_internal.cuh"

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

namespace q4::engine {

namespace detail {

__device__ __forceinline__ int32_t state_copy_ld_ca_s32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.ca.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint64_t state_copy_ld_ca_u64(const void* ptr) {
    uint64_t v;
    asm volatile("ld.global.ca.u64 %0, [%1];\n" : "=l"(v) : "l"(ptr));
    return v;
}

template <typename T>
__device__ __forceinline__ T* state_copy_ld_ca_ptr(T* const* ptr) {
    return reinterpret_cast<T*>(state_copy_ld_ca_u64(ptr));
}

__device__ __forceinline__ void copy_vec32_slice_256(
    const uint8_t* __restrict__ src_base,
    uint8_t* __restrict__ dst_base,
    int32_t total_vecs32,
    int32_t sub_cta,
    int32_t num_sub_ctas) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t stride = num_sub_ctas * static_cast<int32_t>(blockDim.x);
    int32_t i = sub_cta * static_cast<int32_t>(blockDim.x) + tid;

    // 双倍展开的 256 位宽读写循环，保证寄存器 <=48、零栈帧、零本地显存。
    for (; i + stride < total_vecs32; i += 2 * stride) {
        const size_t off0 = static_cast<size_t>(i) << 5;
        const size_t off1 = static_cast<size_t>(i + stride) << 5;
        uint4 a0, b0, a1, b1;
        state_copy_ld_na_ef_v8(src_base + off0, a0, b0);
        state_copy_ld_na_ef_v8(src_base + off1, a1, b1);
        state_copy_st_wb_v8(dst_base + off0, a0, b0);
        state_copy_st_wb_v8(dst_base + off1, a1, b1);
    }
    if (i < total_vecs32) {
        const size_t off0 = static_cast<size_t>(i) << 5;
        uint4 a0, b0;
        state_copy_ld_na_ef_v8(src_base + off0, a0, b0);
        state_copy_st_wb_v8(dst_base + off0, a0, b0);
    }
}

__device__ __forceinline__ void fused_state_copy_one_op_device(
    const StateCopyPoolTable& ptrs,
    const StateCopyLayout& layout,
    int32_t src_slot,
    int32_t dst_slot,
    bool copy_mtp_raw_tail,
    int32_t ctas_per_ssm,
    int32_t ctas_per_ple) {
    const int32_t bx = static_cast<int32_t>(blockIdx.x);
    const int32_t ssm_end = static_cast<int32_t>(kGdnLayers) * ctas_per_ssm;
    const int32_t conv_end = ssm_end + static_cast<int32_t>(kGdnLayers);
    const int32_t ple_end = conv_end + ctas_per_ple;

    if (bx < ple_end) {
        uint8_t* base = nullptr;
        int32_t vecs32 = 0;
        int32_t sub = 0;
        int32_t n_sub = 1;
        int32_t eff_src = src_slot;
        int32_t eff_dst = dst_slot;
        if (bx < ssm_end) {
            const int32_t g = bx / ctas_per_ssm;
            sub = bx - g * ctas_per_ssm;
            n_sub = ctas_per_ssm;
            vecs32 = layout.ssm_vecs32;
            if (ptrs.gdn_ssm_ptrs != nullptr && vecs32 > 0) {
                base = reinterpret_cast<uint8_t*>(state_copy_ld_ca_ptr(ptrs.gdn_ssm_ptrs + g));
                if (ptrs.gdn_ssm_slot_map != nullptr) {
                    eff_src = state_copy_ld_ca_s32(ptrs.gdn_ssm_slot_map + src_slot);
                    eff_dst = state_copy_ld_ca_s32(ptrs.gdn_ssm_slot_map + dst_slot);
                    if (eff_src < 0 || eff_dst < 0 || eff_src == eff_dst) return;
                }
            }
        } else if (bx < conv_end) {
            const int32_t g = bx - ssm_end;
            vecs32 = layout.conv_vecs32;
            if (ptrs.gdn_conv_ptrs != nullptr && vecs32 > 0) {
                base = reinterpret_cast<uint8_t*>(state_copy_ld_ca_ptr(ptrs.gdn_conv_ptrs + g));
            }
        } else {
            sub = bx - conv_end;
            n_sub = ctas_per_ple;
            vecs32 = layout.ple_vecs32;
            if (ptrs.ple_conv_state != nullptr && vecs32 > 0) {
                base = reinterpret_cast<uint8_t*>(ptrs.ple_conv_state);
            }
        }
        if (base != nullptr) {
            const size_t slot_bytes = static_cast<size_t>(vecs32) << 5;
            copy_vec32_slice_256(
                base + static_cast<size_t>(eff_src) * slot_bytes,
                base + static_cast<size_t>(eff_dst) * slot_bytes,
                vecs32, sub, n_sub);
        }
    } else {
        const size_t k_slot_bytes = static_cast<size_t>(layout.raw_k_vecs32) << 5;
        const size_t p_slot_bytes = static_cast<size_t>(layout.raw_pos_vecs32) << 5;
        const size_t src_k_off = static_cast<size_t>(src_slot) * k_slot_bytes;
        const size_t dst_k_off = static_cast<size_t>(dst_slot) * k_slot_bytes;
        const size_t src_p_off = static_cast<size_t>(src_slot) * p_slot_bytes;
        const size_t dst_p_off = static_cast<size_t>(dst_slot) * p_slot_bytes;
        #pragma unroll 1
        for (int32_t q = 0; q < static_cast<int32_t>(kQsaLayers); ++q) {
            if (ptrs.qsa_raw_k_ptrs != nullptr && layout.raw_k_vecs32 > 0) {
                uint8_t* base_k =
                    reinterpret_cast<uint8_t*>(state_copy_ld_ca_ptr(ptrs.qsa_raw_k_ptrs + q));
                if (base_k != nullptr) {
                    copy_vec32_slice_256(
                        base_k + src_k_off, base_k + dst_k_off, layout.raw_k_vecs32, 0, 1);
                }
            }
            if (ptrs.qsa_raw_pos_ptrs != nullptr && layout.raw_pos_vecs32 > 0) {
                uint8_t* base_p =
                    reinterpret_cast<uint8_t*>(state_copy_ld_ca_ptr(ptrs.qsa_raw_pos_ptrs + q));
                if (base_p != nullptr) {
                    copy_vec32_slice_256(
                        base_p + src_p_off, base_p + dst_p_off, layout.raw_pos_vecs32, 0, 1);
                }
            }
        }
        if (copy_mtp_raw_tail) {
            if (ptrs.mtp_raw_k != nullptr && layout.raw_k_vecs32 > 0) {
                uint8_t* base_mk = reinterpret_cast<uint8_t*>(ptrs.mtp_raw_k);
                copy_vec32_slice_256(
                    base_mk + src_k_off, base_mk + dst_k_off, layout.raw_k_vecs32, 0, 1);
            }
            if (ptrs.mtp_raw_pos != nullptr && layout.raw_pos_vecs32 > 0) {
                uint8_t* base_mp = reinterpret_cast<uint8_t*>(ptrs.mtp_raw_pos);
                copy_vec32_slice_256(
                    base_mp + src_p_off, base_mp + dst_p_off, layout.raw_pos_vecs32, 0, 1);
            }
        }
    }
}

inline int compute_state_copy_ctas_per_ssm(int32_t ssm_vecs32, int32_t batch_lanes) noexcept {
    if (ssm_vecs32 <= 0) return 1;
    const int max_useful = static_cast<int>((static_cast<int64_t>(ssm_vecs32) + 255) / 256);
    // 控制总网格大小匹配 SM120（跨 batch_lanes 约 752-1488 个线程块），避免在
    // B=16 时启动 8,208 个过短的线程块；每块更长的 256 位宽突发读写可提升 GDDR7 行命中率。
    int target = 24;
    if (batch_lanes > 8) {
        target = 2;
    } else if (batch_lanes > 4) {
        target = 4;
    } else if (batch_lanes > 2) {
        target = 8;
    } else if (batch_lanes > 1) {
        target = 12;
    }
    const int clamped = (max_useful < target) ? max_useful : target;
    return (clamped < 1) ? 1 : clamped;
}

inline int compute_state_copy_ctas_per_ple(int32_t ple_vecs32) noexcept {
    return (ple_vecs32 >= 1024) ? 2 : 1;
}

} // namespace detail

__global__ __launch_bounds__(256, 4) void fused_state_copy_kernel(
    StateCopyPoolTable ptrs,
    StateCopyLayout layout,
    const DeviceStateCopyOp* __restrict__ ops,
    int32_t inline_src_slot,
    int32_t inline_dst_slot,
    int32_t max_resident_states,
    int32_t ctas_per_ssm,
    int32_t ctas_per_ple) {
    const int32_t op_idx = static_cast<int32_t>(blockIdx.y);
    int32_t src_slot = inline_src_slot;
    int32_t dst_slot = inline_dst_slot;
    if (ops != nullptr) {
        src_slot = detail::state_copy_ld_ca_s32(&ops[op_idx].src_slot);
        dst_slot = detail::state_copy_ld_ca_s32(&ops[op_idx].dst_slot);
    }
    if (src_slot < 0 || dst_slot < 0 || src_slot == dst_slot) return;
    const bool copy_mtp_raw_tail =
        (src_slot < max_resident_states) && (dst_slot < max_resident_states);
    detail::fused_state_copy_one_op_device(
        ptrs, layout, src_slot, dst_slot, copy_mtp_raw_tail, ctas_per_ssm, ctas_per_ple);
}

__global__ __launch_bounds__(256, 4) void fused_mtp_verify_rollback_kernel(
    StateCopyPoolTable ptrs,
    StateCopyLayout layout,
    const MtpVerifyDeviceOutput* __restrict__ verify_results,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    int32_t ctas_per_ssm,
    int32_t ctas_per_ple) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t active_b = (active_batch_size_dev != nullptr)
                                 ? detail::state_copy_ld_ca_s32(active_batch_size_dev)
                                 : max_batch_size;
    if (b >= active_b) return;
    const int32_t accepted = detail::state_copy_ld_ca_s32(&verify_results[b].accepted);
    if (accepted < 0 || accepted >= draft_len) return;
    const int32_t dst_slot = detail::state_copy_ld_ca_s32(state_indices + b);
    if (dst_slot < 0) return;
    const int32_t src_slot = snap_base + b * snap_stride + accepted;
    if (src_slot == dst_slot) return;
    detail::fused_state_copy_one_op_device(
        ptrs, layout, src_slot, dst_slot, /*copy_mtp_raw_tail=*/false, ctas_per_ssm, ctas_per_ple);
}

void launch_fused_state_copy(
    const StateCopyPoolTable& ptrs,
    const StateCopyLayout& layout,
    const DeviceStateCopyOp* ops_dev,
    int32_t num_ops,
    int32_t inline_src_slot,
    int32_t inline_dst_slot,
    int32_t max_resident_states,
    cudaStream_t stream,
    bool skip_gdn_ssm) {
    if (num_ops <= 0) return;
    const int ctas_per_ssm = skip_gdn_ssm
        ? 0
        : detail::compute_state_copy_ctas_per_ssm(layout.ssm_vecs32, num_ops);
    const int ctas_per_ple = detail::compute_state_copy_ctas_per_ple(layout.ple_vecs32);
    const int grid_x = static_cast<int>(kGdnLayers) * ctas_per_ssm +
                       static_cast<int>(kGdnLayers) + ctas_per_ple + 1;
    const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(num_ops));
    fused_state_copy_kernel<<<grid, 256, 0, stream>>>(
        ptrs, layout, ops_dev, inline_src_slot, inline_dst_slot,
        max_resident_states, ctas_per_ssm, ctas_per_ple);
    Q4_CHECK(cudaGetLastError());
}

void launch_fused_mtp_verify_rollback(
    const StateCopyPoolTable& ptrs,
    const StateCopyLayout& layout,
    const MtpVerifyDeviceOutput* verify_results,
    const int32_t* state_indices,
    const int32_t* active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    cudaStream_t stream,
    bool skip_gdn_ssm) {
    if (max_batch_size <= 0 || draft_len <= 0) return;
    const int ctas_per_ssm = skip_gdn_ssm
        ? 0
        : detail::compute_state_copy_ctas_per_ssm(layout.ssm_vecs32, max_batch_size);
    const int ctas_per_ple = detail::compute_state_copy_ctas_per_ple(layout.ple_vecs32);
    const int grid_x = static_cast<int>(kGdnLayers) * ctas_per_ssm +
                       static_cast<int>(kGdnLayers) + ctas_per_ple + 1;
    const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(max_batch_size));
    fused_mtp_verify_rollback_kernel<<<grid, 256, 0, stream>>>(
        ptrs, layout, verify_results, state_indices, active_batch_size_dev,
        max_batch_size, draft_len, snap_base, snap_stride, ctas_per_ssm, ctas_per_ple);
    Q4_CHECK(cudaGetLastError());
}

__global__ void mtp_verify_swap_gdn_ssm_slots_kernel(
    int32_t* __restrict__ gdn_ssm_slot_map,
    const MtpVerifyDeviceOutput* __restrict__ verify_results,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    int32_t slot_map_size) {
    if (threadIdx.x != 0) return;
    const int32_t active_b = (active_batch_size_dev != nullptr)
                                 ? detail::state_copy_ld_ca_s32(active_batch_size_dev)
                                 : max_batch_size;
    const int32_t limit = (active_b < max_batch_size) ? active_b : max_batch_size;
    for (int32_t b = 0; b < limit; ++b) {
        const int32_t accepted = detail::state_copy_ld_ca_s32(&verify_results[b].accepted);
        if (accepted < 0 || accepted >= draft_len) continue;
        const int32_t dst_slot = detail::state_copy_ld_ca_s32(state_indices + b);
        const int32_t src_slot = snap_base + b * snap_stride + accepted;
        if (dst_slot < 0 || dst_slot >= slot_map_size ||
            src_slot < 0 || src_slot >= slot_map_size ||
            dst_slot == src_slot) {
            continue;
        }
        const int32_t phys_dst = detail::state_copy_ld_ca_s32(gdn_ssm_slot_map + dst_slot);
        const int32_t phys_src = detail::state_copy_ld_ca_s32(gdn_ssm_slot_map + src_slot);
        gdn_ssm_slot_map[dst_slot] = phys_src;
        gdn_ssm_slot_map[src_slot] = phys_dst;
    }
}

void launch_mtp_verify_swap_gdn_ssm_slots(
    int32_t* gdn_ssm_slot_map,
    const MtpVerifyDeviceOutput* verify_results,
    const int32_t* state_indices,
    const int32_t* active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    int32_t slot_map_size,
    cudaStream_t stream) {
    if (gdn_ssm_slot_map == nullptr || max_batch_size <= 0 || draft_len <= 0 || slot_map_size <= 0) {
        return;
    }
    mtp_verify_swap_gdn_ssm_slots_kernel<<<1, 32, 0, stream>>>(
        gdn_ssm_slot_map, verify_results, state_indices, active_batch_size_dev,
        max_batch_size, draft_len, snap_base, snap_stride, slot_map_size);
    Q4_CHECK(cudaGetLastError());
}

__global__ __launch_bounds__(256, 4) void fused_dflash2_verify_rollback_kernel(
    StateCopyPoolTable ptrs,
    StateCopyLayout layout,
    const DFlash2VerifyDeviceOutput* __restrict__ verify_results,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    int32_t ctas_per_ssm,
    int32_t ctas_per_ple) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t active_b = (active_batch_size_dev != nullptr)
                                 ? detail::state_copy_ld_ca_s32(active_batch_size_dev)
                                 : max_batch_size;
    if (b >= active_b) return;
    const int32_t accepted = detail::state_copy_ld_ca_s32(&verify_results[b].accepted);
    const int32_t lane_k = (draft_len < 0)
                               ? detail::state_copy_ld_ca_s32(&verify_results[b].drafted)
                               : draft_len;
    if (lane_k <= 0 || accepted < 0 || accepted >= lane_k) return;
    const int32_t dst_slot = detail::state_copy_ld_ca_s32(state_indices + b);
    if (dst_slot < 0) return;
    const int32_t src_slot = snap_base + b * snap_stride + accepted;
    if (src_slot == dst_slot) return;
    detail::fused_state_copy_one_op_device(
        ptrs, layout, src_slot, dst_slot, /*copy_mtp_raw_tail=*/false, ctas_per_ssm, ctas_per_ple);
}

void launch_fused_dflash2_verify_rollback(
    const StateCopyPoolTable& ptrs,
    const StateCopyLayout& layout,
    const DFlash2VerifyDeviceOutput* verify_results,
    const int32_t* state_indices,
    const int32_t* active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    cudaStream_t stream,
    bool skip_gdn_ssm) {
    if (max_batch_size <= 0 || draft_len == 0) return;
    const int ctas_per_ssm = skip_gdn_ssm
        ? 0
        : detail::compute_state_copy_ctas_per_ssm(layout.ssm_vecs32, max_batch_size);
    const int ctas_per_ple = detail::compute_state_copy_ctas_per_ple(layout.ple_vecs32);
    const int grid_x = static_cast<int>(kGdnLayers) * ctas_per_ssm +
                       static_cast<int>(kGdnLayers) + ctas_per_ple + 1;
    const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(max_batch_size));
    fused_dflash2_verify_rollback_kernel<<<grid, 256, 0, stream>>>(
        ptrs, layout, verify_results, state_indices, active_batch_size_dev,
        max_batch_size, draft_len, snap_base, snap_stride, ctas_per_ssm, ctas_per_ple);
    Q4_CHECK(cudaGetLastError());
}

__global__ void dflash2_verify_swap_gdn_ssm_slots_kernel(
    int32_t* __restrict__ gdn_ssm_slot_map,
    const DFlash2VerifyDeviceOutput* __restrict__ verify_results,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    int32_t slot_map_size,
    bool stride2_only) {
    if (threadIdx.x != 0) return;
    const int32_t active_b = (active_batch_size_dev != nullptr)
                                 ? detail::state_copy_ld_ca_s32(active_batch_size_dev)
                                 : max_batch_size;
    const int32_t limit = (active_b < max_batch_size) ? active_b : max_batch_size;
    for (int32_t b = 0; b < limit; ++b) {
        const int32_t accepted = detail::state_copy_ld_ca_s32(&verify_results[b].accepted);
        const int32_t lane_k = (draft_len < 0)
                                   ? detail::state_copy_ld_ca_s32(&verify_results[b].drafted)
                                   : draft_len;
        if (lane_k <= 0 || accepted < 0 || accepted >= lane_k) continue;
        if (stride2_only && (accepted & 1) != 0) continue; // odd accepted handled by 1-step exact recompute
        const int32_t dst_slot = detail::state_copy_ld_ca_s32(state_indices + b);
        const int32_t src_slot = snap_base + b * snap_stride + accepted;
        if (dst_slot < 0 || dst_slot >= slot_map_size ||
            src_slot < 0 || src_slot >= slot_map_size ||
            dst_slot == src_slot) {
            continue;
        }
        const int32_t phys_dst = detail::state_copy_ld_ca_s32(gdn_ssm_slot_map + dst_slot);
        const int32_t phys_src = detail::state_copy_ld_ca_s32(gdn_ssm_slot_map + src_slot);
        gdn_ssm_slot_map[dst_slot] = phys_src;
        gdn_ssm_slot_map[src_slot] = phys_dst;
    }
}

void launch_dflash2_verify_swap_gdn_ssm_slots(
    int32_t* gdn_ssm_slot_map,
    const DFlash2VerifyDeviceOutput* verify_results,
    const int32_t* state_indices,
    const int32_t* active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    int32_t slot_map_size,
    cudaStream_t stream,
    bool stride2_only) {
    if (gdn_ssm_slot_map == nullptr || max_batch_size <= 0 || draft_len == 0 || slot_map_size <= 0) {
        return;
    }
    dflash2_verify_swap_gdn_ssm_slots_kernel<<<1, 32, 0, stream>>>(
        gdn_ssm_slot_map, verify_results, state_indices, active_batch_size_dev,
        max_batch_size, draft_len, snap_base, snap_stride, slot_map_size, stride2_only);
    Q4_CHECK(cudaGetLastError());
}

__global__ void dflash2_verify_swap_gdn_ssm_slots_oop_kernel(
    int32_t* __restrict__ gdn_ssm_slot_map,
    const DFlash2VerifyDeviceOutput* __restrict__ verify_results,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    int32_t midpoint_step,
    int32_t slot_map_size) {
    if (threadIdx.x != 0) return;
    const int32_t active_b = (active_batch_size_dev != nullptr)
                                 ? detail::state_copy_ld_ca_s32(active_batch_size_dev)
                                 : max_batch_size;
    const int32_t limit = (active_b < max_batch_size) ? active_b : max_batch_size;
    for (int32_t b = 0; b < limit; ++b) {
        const int32_t accepted = detail::state_copy_ld_ca_s32(&verify_results[b].accepted);
        const int32_t lane_k = (draft_len < 0)
                                   ? detail::state_copy_ld_ca_s32(&verify_results[b].drafted)
                                   : draft_len;
        if (lane_k <= 0 || accepted < 0) continue;
        int32_t src_slot = -1;
        if (accepted == lane_k) {
            src_slot = snap_base + b * snap_stride + 0;
        } else if (midpoint_step >= 0 && accepted == midpoint_step && midpoint_step < lane_k) {
            src_slot = snap_base + b * snap_stride + 1;
        } else {
            continue;
        }
        const int32_t dst_slot = detail::state_copy_ld_ca_s32(state_indices + b);
        if (dst_slot < 0 || dst_slot >= slot_map_size ||
            src_slot < 0 || src_slot >= slot_map_size ||
            dst_slot == src_slot) {
            continue;
        }
        const int32_t phys_dst = detail::state_copy_ld_ca_s32(gdn_ssm_slot_map + dst_slot);
        const int32_t phys_src = detail::state_copy_ld_ca_s32(gdn_ssm_slot_map + src_slot);
        gdn_ssm_slot_map[dst_slot] = phys_src;
        gdn_ssm_slot_map[src_slot] = phys_dst;
    }
}

void launch_dflash2_verify_swap_gdn_ssm_slots_oop(
    int32_t* gdn_ssm_slot_map,
    const DFlash2VerifyDeviceOutput* verify_results,
    const int32_t* state_indices,
    const int32_t* active_batch_size_dev,
    int32_t max_batch_size,
    int32_t draft_len,
    int32_t snap_base,
    int32_t snap_stride,
    int32_t midpoint_step,
    int32_t slot_map_size,
    cudaStream_t stream) {
    if (gdn_ssm_slot_map == nullptr || max_batch_size <= 0 || draft_len == 0 || slot_map_size <= 0) {
        return;
    }
    dflash2_verify_swap_gdn_ssm_slots_oop_kernel<<<1, 32, 0, stream>>>(
        gdn_ssm_slot_map, verify_results, state_indices, active_batch_size_dev,
        max_batch_size, draft_len, snap_base, snap_stride, midpoint_step, slot_map_size);
    Q4_CHECK(cudaGetLastError());
}

__global__ void resolve_gdn_ssm_indices_kernel(
    const int32_t* __restrict__ logical_state_indices,
    const int32_t* __restrict__ gdn_ssm_slot_map,
    int32_t* __restrict__ out_physical_indices,
    int32_t batch_size,
    int32_t slot_map_size) {
    const int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batch_size) return;
    const int32_t logical = detail::state_copy_ld_ca_s32(logical_state_indices + b);
    if (logical >= 0 && logical < slot_map_size) {
        out_physical_indices[b] = detail::state_copy_ld_ca_s32(gdn_ssm_slot_map + logical);
    } else {
        out_physical_indices[b] = logical;
    }
}

void launch_resolve_gdn_ssm_indices(
    const int32_t* logical_state_indices,
    const int32_t* gdn_ssm_slot_map,
    int32_t* out_physical_indices,
    int32_t batch_size,
    int32_t slot_map_size,
    cudaStream_t stream) {
    if (logical_state_indices == nullptr || gdn_ssm_slot_map == nullptr ||
        out_physical_indices == nullptr || batch_size <= 0 || slot_map_size <= 0) {
        return;
    }
    const int blocks = (batch_size + 31) / 32;
    resolve_gdn_ssm_indices_kernel<<<blocks, 32, 0, stream>>>(
        logical_state_indices, gdn_ssm_slot_map, out_physical_indices, batch_size, slot_map_size);
    Q4_CHECK(cudaGetLastError());
}

} // namespace q4::engine

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
