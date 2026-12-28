#pragma once

#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

#if defined(Q4_ENGINE_WITH_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// Cached hardware profile for a single CUDA device.
// Safe to include and inspect in pure-CPU builds (valid == false).
struct DeviceProfile {
    int device_id = -1;
    int cc_major = 0;
    int cc_minor = 0;
    int sm_count = 0;
    size_t total_vram_bytes = 0;
    std::string device_name;
    bool valid = false;

    [[nodiscard]] bool is_blackwell_or_newer() const noexcept {
        return valid && cc_major >= 12;
    }

    [[nodiscard]] bool is_sm120() const noexcept {
        return valid && cc_major == 12 && cc_minor == 0;
    }
};

struct DeviceProbeResult {
    bool ok = false;
    DeviceProfile profile{};
    std::string warning; // Populated when cc_major >= 12 but not exact SM120 (12.0).
    std::string error;   // Populated when ok == false.
};

// Returns true when CUDA_VISIBLE_DEVICES is explicitly set to an empty/whitespace-only
// string (used in CPU-only unit test runs to avoid initializing any CUDA context).
inline bool is_cuda_visible_devices_empty() noexcept {
    const char* env = std::getenv("CUDA_VISIBLE_DEVICES");
    if (env == nullptr) {
        return false;
    }
    while (*env == ' ' || *env == '\t' || *env == '\r' || *env == '\n') {
        ++env;
    }
    return *env == '\0';
}

namespace detail {

struct DeviceProfileCache {
    std::mutex mu;
    std::unordered_map<int, DeviceProfile> entries;

    static DeviceProfileCache& instance() noexcept {
        static DeviceProfileCache cache;
        return cache;
    }
};

} // namespace detail

// Process-level cached query for CUDA device properties.
// Pass device < 0 to query the currently active CUDA device (defaulting to 0).
// In CPU-only builds or when CUDA_VISIBLE_DEVICES is empty, returns DeviceProfile{valid=false}
// without touching any CUDA runtime API.
inline DeviceProfile get_device_profile(int device = -1) noexcept {
    DeviceProfile empty{};
    if (is_cuda_visible_devices_empty()) {
        return empty;
    }
#if defined(Q4_ENGINE_WITH_CUDA) || defined(__CUDACC__)
    try {
        int resolved_device = device;
        if (resolved_device < 0) {
            if (cudaGetDevice(&resolved_device) != cudaSuccess || resolved_device < 0) {
                (void)cudaGetLastError();
                resolved_device = 0;
            }
        }

        auto& cache = detail::DeviceProfileCache::instance();
        {
            std::lock_guard<std::mutex> lock(cache.mu);
            const auto it = cache.entries.find(resolved_device);
            if (it != cache.entries.end()) {
                return it->second;
            }
        }

        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, resolved_device) != cudaSuccess) {
            (void)cudaGetLastError();
            return empty;
        }

        DeviceProfile prof{};
        prof.device_id = resolved_device;
        prof.cc_major = prop.major;
        prof.cc_minor = prop.minor;
        prof.sm_count = prop.multiProcessorCount;
        prof.total_vram_bytes = prop.totalGlobalMem;
        prof.device_name = prop.name;
        prof.valid = true;

        {
            std::lock_guard<std::mutex> lock(cache.mu);
            cache.entries[resolved_device] = prof;
        }
        return prof;
    } catch (...) {
        return empty;
    }
#else
    (void)device;
    return empty;
#endif
}

// Unified Blackwell / SM120+ device probe shared across model backends.
// Accepts compute capability >= 12.0 by default (populating `warning` on non-12.0
// Blackwell-class GPUs); set `require_exact_sm120 = true` to enforce strict 12.0.
inline DeviceProbeResult probe_blackwell_device(int device = 0,
                                                bool require_exact_sm120 = false) noexcept {
    DeviceProbeResult res{};
    try {
        if (is_cuda_visible_devices_empty()) {
            res.error = "no CUDA device visible (CUDA_VISIBLE_DEVICES is empty)";
            return res;
        }
#if defined(Q4_ENGINE_WITH_CUDA) || defined(__CUDACC__)
        int count = 0;
        const cudaError_t err = cudaGetDeviceCount(&count);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            res.error = std::string("no CUDA device available: ") + cudaGetErrorString(err);
            return res;
        }
        if (count <= 0) {
            res.error = "no CUDA device available (device count is 0)";
            return res;
        }

        int resolved_device = device;
        if (resolved_device < 0) {
            if (cudaGetDevice(&resolved_device) != cudaSuccess || resolved_device < 0) {
                (void)cudaGetLastError();
                resolved_device = 0;
            }
        }
        if (resolved_device >= count) {
            res.error = "requested CUDA device " + std::to_string(resolved_device) +
                        " out of range (device count=" + std::to_string(count) + ")";
            return res;
        }

        const DeviceProfile prof = get_device_profile(resolved_device);
        if (!prof.valid) {
            res.error = "failed to query CUDA device properties for device " +
                        std::to_string(resolved_device);
            return res;
        }
        res.profile = prof;

        if (prof.cc_major < 12) {
            res.error = "requires Blackwell or newer (SM120+, compute capability >= 12.0), found " +
                        std::to_string(prof.cc_major) + "." + std::to_string(prof.cc_minor);
            return res;
        }

        if (!prof.is_sm120()) {
            const std::string cc =
                std::to_string(prof.cc_major) + "." + std::to_string(prof.cc_minor);
            if (require_exact_sm120) {
                res.error = "requires exact SM120 (compute capability 12.0), found " + cc;
                return res;
            }
            res.warning = "detected compute capability " + cc +
                          " (expected SM120 / 12.0); SM120-tuned kernels running in compatibility mode";
        }

        res.ok = true;
        return res;
#else
        (void)device;
        (void)require_exact_sm120;
        res.error = "CUDA backend is not compiled in this CPU-only build";
        return res;
#endif
    } catch (...) {
        res.ok = false;
        res.error = "unexpected error probing CUDA device";
        return res;
    }
}

inline bool probe_blackwell_device(std::string* error,
                                   DeviceProfile* out_profile = nullptr,
                                   std::string* warning = nullptr,
                                   int device = 0,
                                   bool require_exact_sm120 = false) noexcept {
    DeviceProbeResult res = probe_blackwell_device(device, require_exact_sm120);
    try {
        if (out_profile != nullptr) {
            *out_profile = std::move(res.profile);
        }
        if (warning != nullptr) {
            *warning = std::move(res.warning);
        }
        if (!res.ok && error != nullptr) {
            *error = std::move(res.error);
        }
    } catch (...) {
        return false;
    }
    return res.ok;
}

} // namespace q4::engine
