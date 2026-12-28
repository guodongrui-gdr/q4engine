#pragma once

// =============================================================================
// Process-wide lock-free fast-path per-device cuBLASLt handle runtime.
//
// Shared across BF16 GEMM (gemm_bf16.cu), NVFP4 W4A16 prefill (nvfp4_w4a16.cu),
// and NVFP4 W4A4 matmul (nvfp4_w4a4.cu) so each CUDA device allocates at most
// ONE cublasLtHandle_t (eliminating duplicate cuBLASLt context VRAM and
// hot-path std::mutex contention).
// =============================================================================

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <unordered_map>

namespace q4::engine {

// RAII owner for a cublasLtHandle_t (used during exception/race-safe creation).
struct CublasLtHandle {
    cublasLtHandle_t handle = nullptr;

    CublasLtHandle() noexcept = default;
    explicit CublasLtHandle(cublasLtHandle_t h) noexcept : handle(h) {}
    ~CublasLtHandle() noexcept { reset(); }

    CublasLtHandle(const CublasLtHandle&) = delete;
    CublasLtHandle& operator=(const CublasLtHandle&) = delete;

    CublasLtHandle(CublasLtHandle&& other) noexcept : handle(other.release()) {}
    CublasLtHandle& operator=(CublasLtHandle&& other) noexcept {
        if (this != &other) {
            reset(other.release());
        }
        return *this;
    }

    [[nodiscard]] cublasLtHandle_t get() const noexcept { return handle; }

    [[nodiscard]] cublasLtHandle_t release() noexcept {
        cublasLtHandle_t h = handle;
        handle = nullptr;
        return h;
    }

    void reset(cublasLtHandle_t h = nullptr) noexcept {
        if (handle != nullptr) {
            (void)cublasLtDestroy(handle);
        }
        handle = h;
    }

    explicit operator bool() const noexcept { return handle != nullptr; }
};

class CublasLtRuntime {
public:
    static constexpr int kMaxFastDevices = 16;

    // Intentionally leaked on process exit so CUDA driver teardown never races
    // static destructors during unload.
    static CublasLtRuntime& instance() noexcept {
        static CublasLtRuntime* g_runtime = new CublasLtRuntime();
        return *g_runtime;
    }

    [[nodiscard]] cublasLtHandle_t get_handle(int device = -1,
                                              bool allow_create = true) noexcept {
        if (device < 0) {
            if (cudaGetDevice(&device) != cudaSuccess || device < 0) {
                (void)cudaGetLastError();
                return nullptr;
            }
        }

        // Lock-free fast path for devices 0..15.
        if (device < kMaxFastDevices) {
            const cublasLtHandle_t cached =
                fast_handles_[static_cast<size_t>(device)].load(std::memory_order_acquire);
            if (cached != nullptr) {
                return cached;
            }
            if (!allow_create) {
                return nullptr;
            }
        }

        std::lock_guard<std::mutex> lock(mu_);
        if (device < kMaxFastDevices) {
            auto& slot = fast_handles_[static_cast<size_t>(device)];
            const cublasLtHandle_t existing = slot.load(std::memory_order_relaxed);
            if (existing != nullptr) {
                return existing;
            }
            if (!allow_create) {
                return nullptr;
            }
            CublasLtHandle created = create_on_device(device);
            if (!created) {
                return nullptr;
            }
            const cublasLtHandle_t raw = created.release();
            slot.store(raw, std::memory_order_release);
            return raw;
        }

        const auto it = overflow_handles_.find(device);
        if (it != overflow_handles_.end()) {
            return it->second;
        }
        if (!allow_create) {
            return nullptr;
        }
        CublasLtHandle created = create_on_device(device);
        if (!created) {
            return nullptr;
        }
        try {
            const cublasLtHandle_t raw = created.get();
            overflow_handles_.emplace(device, raw);
            return created.release();
        } catch (...) {
            // `created` RAII destructor destroys the handle on allocation failure.
            return nullptr;
        }
    }

private:
    CublasLtRuntime() noexcept {
        for (auto& slot : fast_handles_) {
            slot.store(nullptr, std::memory_order_relaxed);
        }
    }

    static CublasLtHandle create_on_device(int target_device) noexcept {
        int prev_device = -1;
        const bool had_prev = (cudaGetDevice(&prev_device) == cudaSuccess);
        const bool need_switch = (!had_prev || prev_device != target_device);
        if (need_switch) {
            if (cudaSetDevice(target_device) != cudaSuccess) {
                (void)cudaGetLastError();
                return {};
            }
        }

        cublasLtHandle_t raw = nullptr;
        const cublasStatus_t st = cublasLtCreate(&raw);

        if (need_switch && had_prev) {
            (void)cudaSetDevice(prev_device);
        }
        if (st != CUBLAS_STATUS_SUCCESS || raw == nullptr) {
            return {};
        }
        return CublasLtHandle{raw};
    }

    std::array<std::atomic<cublasLtHandle_t>, kMaxFastDevices> fast_handles_{};
    std::mutex mu_;
    std::unordered_map<int, cublasLtHandle_t> overflow_handles_;
};

// Process-wide shared per-device cuBLASLt handle (lock-free fast path for devices 0..15).
// Pass allow_create = false during CUDA Graph capture to avoid handle creation side effects.
inline cublasLtHandle_t get_shared_cublas_lt_handle(int device = -1,
                                                    bool allow_create = true) noexcept {
    return CublasLtRuntime::instance().get_handle(device, allow_create);
}

} // namespace q4::engine

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
