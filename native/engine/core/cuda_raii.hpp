#pragma once

#if defined(Q4_ENGINE_WITH_CUDA) || defined(__CUDACC__)

#include "engine/core/cuda_error.hpp"
#include <cuda_runtime.h>

#if defined(__has_include)
#if __has_include(<cublas_v2.h>)
#include <cublas_v2.h>
#define Q4_ENGINE_RAII_HAS_CUBLAS 1
#endif
#if __has_include(<cublasLt.h>)
#include <cublasLt.h>
#define Q4_ENGINE_RAII_HAS_CUBLASLT 1
#endif
#endif

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace q4::engine {

namespace detail {

inline void check_cuda_raii(cudaError_t err, const char* expr) {
    if (err != cudaSuccess) {
        throw CudaError(err, std::string("CUDA error in ") + expr + ": " +
                                 cudaGetErrorString(err));
    }
}

#if defined(Q4_ENGINE_RAII_HAS_CUBLAS) || defined(Q4_ENGINE_RAII_HAS_CUBLASLT)
inline void check_cublas_raii(cublasStatus_t status, const char* expr) {
    if (status != CUBLAS_STATUS_SUCCESS) {
#if defined(Q4_ENGINE_RAII_HAS_CUBLAS)
        const char* name = cublasGetStatusName(status);
        const char* msg = cublasGetStatusString(status);
        throw std::runtime_error(
            std::string("cuBLAS error in ") + expr + " (" +
            (name ? name : "CUBLAS_STATUS_UNKNOWN") + "): " +
            (msg ? msg : "unknown cuBLAS error"));
#else
        throw std::runtime_error(
            std::string("cuBLAS error in ") + expr + " (status=" +
            std::to_string(static_cast<int>(status)) + ")");
#endif
    }
}
#endif

inline size_t checked_mul_bytes(size_t count, size_t elem_bytes, const char* what) {
    if (count > 0 && elem_bytes > std::numeric_limits<size_t>::max() / count) {
        throw std::overflow_error(std::string(what) + ": byte size overflow");
    }
    return count * elem_bytes;
}

} // namespace detail

// RAII owner for device memory allocated with cudaMalloc / freed with cudaFree.
template <typename T = std::byte>
class CudaDeviceBuffer {
public:
    static constexpr size_t kElemBytes = std::is_void_v<T> ? size_t{1} : sizeof(T);

    CudaDeviceBuffer() noexcept = default;

    explicit CudaDeviceBuffer(size_t count) {
        allocate(count);
    }

    static CudaDeviceBuffer adopt(T* ptr, size_t count = 0) noexcept {
        CudaDeviceBuffer buf;
        buf.ptr_ = ptr;
        buf.count_ = count;
        return buf;
    }

    ~CudaDeviceBuffer() noexcept {
        reset();
    }

    CudaDeviceBuffer(const CudaDeviceBuffer&) = delete;
    CudaDeviceBuffer& operator=(const CudaDeviceBuffer&) = delete;

    CudaDeviceBuffer(CudaDeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          count_(std::exchange(other.count_, 0)) {}

    CudaDeviceBuffer& operator=(CudaDeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    void allocate(size_t count) {
        if (count == 0) {
            reset();
            return;
        }
        const size_t nbytes = detail::checked_mul_bytes(count, kElemBytes, "CudaDeviceBuffer");
        void* raw = nullptr;
        detail::check_cuda_raii(cudaMalloc(&raw, nbytes), "cudaMalloc");
        reset(static_cast<T*>(raw), count);
    }

    // Non-throwing allocation helper; clears sticky CUDA error on failure and leaves buffer untouched.
    [[nodiscard]] bool try_allocate(size_t count) noexcept {
        if (count == 0) {
            reset();
            return true;
        }
        if (kElemBytes > std::numeric_limits<size_t>::max() / count) {
            return false;
        }
        const size_t nbytes = count * kElemBytes;
        void* raw = nullptr;
        if (cudaMalloc(&raw, nbytes) != cudaSuccess || raw == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        reset(static_cast<T*>(raw), count);
        return true;
    }

    void reset(T* ptr = nullptr, size_t count = 0) noexcept {
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
        }
        ptr_ = ptr;
        count_ = count;
    }

    [[nodiscard]] T* release() noexcept {
        count_ = 0;
        return std::exchange(ptr_, nullptr);
    }

    [[nodiscard]] T* get() noexcept { return ptr_; }
    [[nodiscard]] const T* get() const noexcept { return ptr_; }
    [[nodiscard]] T* data() noexcept { return ptr_; }
    [[nodiscard]] const T* data() const noexcept { return ptr_; }
    [[nodiscard]] size_t size() const noexcept { return count_; }
    [[nodiscard]] size_t bytes() const noexcept { return count_ * kElemBytes; }
    [[nodiscard]] bool empty() const noexcept { return ptr_ == nullptr || count_ == 0; }
    [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

// RAII owner for page-locked host memory allocated with cudaHostAlloc / freed with cudaFreeHost.
template <typename T = std::byte>
class CudaPinnedBuffer {
public:
    static constexpr size_t kElemBytes = std::is_void_v<T> ? size_t{1} : sizeof(T);

    CudaPinnedBuffer() noexcept = default;

    explicit CudaPinnedBuffer(size_t count, unsigned int flags = cudaHostAllocDefault) {
        allocate(count, flags);
    }

    static CudaPinnedBuffer adopt(T* ptr, size_t count = 0) noexcept {
        CudaPinnedBuffer buf;
        buf.ptr_ = ptr;
        buf.count_ = count;
        return buf;
    }

    ~CudaPinnedBuffer() noexcept {
        reset();
    }

    CudaPinnedBuffer(const CudaPinnedBuffer&) = delete;
    CudaPinnedBuffer& operator=(const CudaPinnedBuffer&) = delete;

    CudaPinnedBuffer(CudaPinnedBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          count_(std::exchange(other.count_, 0)) {}

    CudaPinnedBuffer& operator=(CudaPinnedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    void allocate(size_t count, unsigned int flags = cudaHostAllocDefault) {
        if (count == 0) {
            reset();
            return;
        }
        const size_t nbytes = detail::checked_mul_bytes(count, kElemBytes, "CudaPinnedBuffer");
        void* raw = nullptr;
        detail::check_cuda_raii(cudaHostAlloc(&raw, nbytes, flags), "cudaHostAlloc");
        reset(static_cast<T*>(raw), count);
    }

    // Non-throwing allocation helper; clears sticky CUDA error on failure and leaves buffer untouched.
    [[nodiscard]] bool try_allocate(size_t count,
                                    unsigned int flags = cudaHostAllocDefault) noexcept {
        if (count == 0) {
            reset();
            return true;
        }
        if (kElemBytes > std::numeric_limits<size_t>::max() / count) {
            return false;
        }
        const size_t nbytes = count * kElemBytes;
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, nbytes, flags) != cudaSuccess || raw == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        reset(static_cast<T*>(raw), count);
        return true;
    }

    void reset(T* ptr = nullptr, size_t count = 0) noexcept {
        if (ptr_ != nullptr) {
            (void)cudaFreeHost(ptr_);
        }
        ptr_ = ptr;
        count_ = count;
    }

    [[nodiscard]] T* release() noexcept {
        count_ = 0;
        return std::exchange(ptr_, nullptr);
    }

    [[nodiscard]] T* get() noexcept { return ptr_; }
    [[nodiscard]] const T* get() const noexcept { return ptr_; }
    [[nodiscard]] T* data() noexcept { return ptr_; }
    [[nodiscard]] const T* data() const noexcept { return ptr_; }
    [[nodiscard]] size_t size() const noexcept { return count_; }
    [[nodiscard]] size_t bytes() const noexcept { return count_ * kElemBytes; }
    [[nodiscard]] bool empty() const noexcept { return ptr_ == nullptr || count_ == 0; }
    [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

// RAII owner for cudaStream_t.
class CudaStream {
public:
    CudaStream() noexcept = default;

    static CudaStream create(unsigned int flags = cudaStreamNonBlocking) {
        cudaStream_t handle = nullptr;
        detail::check_cuda_raii(cudaStreamCreateWithFlags(&handle, flags),
                                "cudaStreamCreateWithFlags");
        return adopt(handle);
    }

    static CudaStream adopt(cudaStream_t handle) noexcept {
        CudaStream s;
        s.handle_ = handle;
        return s;
    }

    ~CudaStream() noexcept {
        reset();
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    CudaStream(CudaStream&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    CudaStream& operator=(CudaStream&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void reset(cudaStream_t handle = nullptr) noexcept {
        if (handle_ != nullptr) {
            (void)cudaStreamDestroy(handle_);
        }
        handle_ = handle;
    }

    [[nodiscard]] cudaStream_t release() noexcept {
        return std::exchange(handle_, nullptr);
    }

    [[nodiscard]] cudaStream_t get() const noexcept { return handle_; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }

    void synchronize() const {
        if (handle_ != nullptr) {
            detail::check_cuda_raii(cudaStreamSynchronize(handle_), "cudaStreamSynchronize");
        }
    }

private:
    cudaStream_t handle_ = nullptr;
};

// RAII owner for cudaEvent_t.
class CudaEvent {
public:
    CudaEvent() noexcept = default;

    static CudaEvent create(unsigned int flags = cudaEventDisableTiming) {
        cudaEvent_t handle = nullptr;
        detail::check_cuda_raii(cudaEventCreateWithFlags(&handle, flags),
                                "cudaEventCreateWithFlags");
        return adopt(handle);
    }

    static CudaEvent adopt(cudaEvent_t handle) noexcept {
        CudaEvent e;
        e.handle_ = handle;
        return e;
    }

    ~CudaEvent() noexcept {
        reset();
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    CudaEvent(CudaEvent&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    CudaEvent& operator=(CudaEvent&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void reset(cudaEvent_t handle = nullptr) noexcept {
        if (handle_ != nullptr) {
            (void)cudaEventDestroy(handle_);
        }
        handle_ = handle;
    }

    [[nodiscard]] cudaEvent_t release() noexcept {
        return std::exchange(handle_, nullptr);
    }

    [[nodiscard]] cudaEvent_t get() const noexcept { return handle_; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }

    void record(cudaStream_t stream = nullptr) const {
        detail::check_cuda_raii(cudaEventRecord(handle_, stream), "cudaEventRecord");
    }

    void synchronize() const {
        if (handle_ != nullptr) {
            detail::check_cuda_raii(cudaEventSynchronize(handle_), "cudaEventSynchronize");
        }
    }

    [[nodiscard]] float elapsed_ms(const CudaEvent& start) const {
        return elapsed_ms(start.handle_, handle_);
    }

    [[nodiscard]] static float elapsed_ms(cudaEvent_t start, cudaEvent_t end) {
        float ms = 0.0f;
        detail::check_cuda_raii(cudaEventElapsedTime(&ms, start, end), "cudaEventElapsedTime");
        return ms;
    }

private:
    cudaEvent_t handle_ = nullptr;
};

// RAII owner for cudaGraphExec_t.
class CudaGraphExec {
public:
    CudaGraphExec() noexcept = default;

    static CudaGraphExec adopt(cudaGraphExec_t handle) noexcept {
        CudaGraphExec g;
        g.handle_ = handle;
        return g;
    }

    static CudaGraphExec instantiate(cudaGraph_t graph, unsigned long long flags = 0) {
        cudaGraphExec_t exec = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
        detail::check_cuda_raii(cudaGraphInstantiate(&exec, graph, flags), "cudaGraphInstantiate");
#else
        detail::check_cuda_raii(cudaGraphInstantiateWithFlags(&exec, graph, flags),
                                "cudaGraphInstantiateWithFlags");
#endif
        return adopt(exec);
    }

    ~CudaGraphExec() noexcept {
        reset();
    }

    CudaGraphExec(const CudaGraphExec&) = delete;
    CudaGraphExec& operator=(const CudaGraphExec&) = delete;

    CudaGraphExec(CudaGraphExec&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    CudaGraphExec& operator=(CudaGraphExec&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void reset(cudaGraphExec_t handle = nullptr) noexcept {
        if (handle_ != nullptr) {
            (void)cudaGraphExecDestroy(handle_);
        }
        handle_ = handle;
    }

    [[nodiscard]] cudaGraphExec_t release() noexcept {
        return std::exchange(handle_, nullptr);
    }

    [[nodiscard]] cudaGraphExec_t get() const noexcept { return handle_; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }

    void launch(cudaStream_t stream) const {
        detail::check_cuda_raii(cudaGraphLaunch(handle_, stream), "cudaGraphLaunch");
    }

private:
    cudaGraphExec_t handle_ = nullptr;
};

// RAII owner for cudaGraph_t (freed with cudaGraphDestroy).
class CudaGraph {
public:
    CudaGraph() noexcept = default;

    static CudaGraph create(unsigned int flags = 0) {
        cudaGraph_t handle = nullptr;
        detail::check_cuda_raii(cudaGraphCreate(&handle, flags), "cudaGraphCreate");
        return adopt(handle);
    }

    static CudaGraph adopt(cudaGraph_t handle) noexcept {
        CudaGraph g;
        g.handle_ = handle;
        return g;
    }

    ~CudaGraph() noexcept {
        reset();
    }

    CudaGraph(const CudaGraph&) = delete;
    CudaGraph& operator=(const CudaGraph&) = delete;

    CudaGraph(CudaGraph&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    CudaGraph& operator=(CudaGraph&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void reset(cudaGraph_t handle = nullptr) noexcept {
        if (handle_ != nullptr) {
            (void)cudaGraphDestroy(handle_);
        }
        handle_ = handle;
    }

    [[nodiscard]] cudaGraph_t release() noexcept {
        return std::exchange(handle_, nullptr);
    }

    [[nodiscard]] cudaGraph_t get() const noexcept { return handle_; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }

    [[nodiscard]] CudaGraphExec instantiate(unsigned long long flags = 0) const {
        return CudaGraphExec::instantiate(handle_, flags);
    }

private:
    cudaGraph_t handle_ = nullptr;
};

#if defined(Q4_ENGINE_RAII_HAS_CUBLAS)
// Inline-only RAII owner for cublasHandle_t. Targets that do not instantiate
// CublasHandle (such as q4_engine_core) do not incur any link dependency on libcublas.
class CublasHandle {
public:
    CublasHandle() noexcept = default;

    static CublasHandle create() {
        cublasHandle_t handle = nullptr;
        detail::check_cublas_raii(cublasCreate(&handle), "cublasCreate");
        return adopt(handle);
    }

    static CublasHandle adopt(cublasHandle_t handle) noexcept {
        CublasHandle h;
        h.handle_ = handle;
        return h;
    }

    ~CublasHandle() noexcept {
        reset();
    }

    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    CublasHandle(CublasHandle&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    CublasHandle& operator=(CublasHandle&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void reset(cublasHandle_t handle = nullptr) noexcept {
        if (handle_ != nullptr) {
            (void)cublasDestroy(handle_);
        }
        handle_ = handle;
    }

    [[nodiscard]] cublasHandle_t release() noexcept {
        return std::exchange(handle_, nullptr);
    }

    [[nodiscard]] cublasHandle_t get() const noexcept { return handle_; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }

    void set_stream(cudaStream_t stream) const {
        detail::check_cublas_raii(cublasSetStream(handle_, stream), "cublasSetStream");
    }

    void set_math_mode(cublasMath_t mode) const {
        detail::check_cublas_raii(cublasSetMathMode(handle_, mode), "cublasSetMathMode");
    }

    // Bind stream and enforce strict FP32 accumulation (no TF32 / reduced-precision reduction).
    void bind(cudaStream_t stream,
              cublasMath_t mode = CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) const {
        set_stream(stream);
        set_math_mode(mode);
    }

private:
    cublasHandle_t handle_ = nullptr;
};
#endif // defined(Q4_ENGINE_RAII_HAS_CUBLAS)

#if defined(Q4_ENGINE_RAII_HAS_CUBLASLT)
// Inline-only RAII owner for cublasLtHandle_t. Targets that do not instantiate
// CublasLtHandle (such as q4_engine_core) do not incur any link dependency on libcublasLt.
class CublasLtHandle {
public:
    CublasLtHandle() noexcept = default;

    static CublasLtHandle create() {
        cublasLtHandle_t handle = nullptr;
        detail::check_cublas_raii(cublasLtCreate(&handle), "cublasLtCreate");
        return adopt(handle);
    }

    static CublasLtHandle adopt(cublasLtHandle_t handle) noexcept {
        CublasLtHandle h;
        h.handle_ = handle;
        return h;
    }

    ~CublasLtHandle() noexcept {
        reset();
    }

    CublasLtHandle(const CublasLtHandle&) = delete;
    CublasLtHandle& operator=(const CublasLtHandle&) = delete;

    CublasLtHandle(CublasLtHandle&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}

    CublasLtHandle& operator=(CublasLtHandle&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    void reset(cublasLtHandle_t handle = nullptr) noexcept {
        if (handle_ != nullptr) {
            (void)cublasLtDestroy(handle_);
        }
        handle_ = handle;
    }

    [[nodiscard]] cublasLtHandle_t release() noexcept {
        return std::exchange(handle_, nullptr);
    }

    [[nodiscard]] cublasLtHandle_t get() const noexcept { return handle_; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }

private:
    cublasLtHandle_t handle_ = nullptr;
};
#endif // defined(Q4_ENGINE_RAII_HAS_CUBLASLT)

} // namespace q4::engine

#endif // defined(Q4_ENGINE_WITH_CUDA) || defined(__CUDACC__)
