#pragma once
#include "engine/core/cuda_error.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace q4 {
using BF16 = __nv_bfloat16;
inline void check(cudaError_t status, const char* expr) {
    if (status != cudaSuccess) {
        const char* name = cudaGetErrorName(status);
        const char* msg = cudaGetErrorString(status);
        throw CudaError(status,
            std::string(expr) + " failed (" + (name ? name : "cudaErrorUnknown") + "): " +
            (msg ? msg : "unknown CUDA error"));
    }
}
inline void check(cublasStatus_t status, const char* expr) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        const char* name = cublasGetStatusName(status);
        const char* msg = cublasGetStatusString(status);
        throw std::runtime_error(
            std::string(expr) + " failed (" + (name ? name : "CUBLAS_STATUS_UNKNOWN") + "): " +
            (msg ? msg : "unknown cuBLAS error"));
    }
}
#ifndef Q4_CHECK
#define Q4_CHECK(expr) ::q4::check((expr), #expr)
#endif
#ifndef Q4_CHECK_CUDA_LAUNCH
#define Q4_CHECK_CUDA_LAUNCH() Q4_CHECK(cudaGetLastError())
#endif

struct Stream {
    cudaStream_t handle{};
    Stream() { Q4_CHECK(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() noexcept { if (handle) (void)cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    operator cudaStream_t() const { return handle; }
    void wait() const { Q4_CHECK(cudaStreamSynchronize(handle)); }
};

struct Event {
    cudaEvent_t handle{};
    Event() { Q4_CHECK(cudaEventCreate(&handle)); }
    ~Event() noexcept { if (handle) (void)cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record(cudaStream_t s) { Q4_CHECK(cudaEventRecord(handle, s)); }
    float elapsed_ms(const Event& start) const {
        Q4_CHECK(cudaEventSynchronize(handle));
        float ms;
        Q4_CHECK(cudaEventElapsedTime(&ms, start.handle, handle));
        return ms;
    }
};

struct Blas {
    cublasHandle_t handle{};
    Blas() { Q4_CHECK(cublasCreate(&handle)); }
    ~Blas() noexcept { if (handle) (void)cublasDestroy(handle); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
    void bind(cudaStream_t s) {
        Q4_CHECK(cublasSetStream(handle, s));
        Q4_CHECK(cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    }
};

template<class T> struct Buffer {
    T* ptr{};
    size_t count;
    explicit Buffer(size_t n) : count(n) {
        if (!n || n > std::numeric_limits<size_t>::max()/sizeof(T))
            throw std::invalid_argument("invalid allocation");
        Q4_CHECK(cudaMalloc(&ptr, n*sizeof(T)));
    }
    ~Buffer() noexcept { if (ptr) (void)cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    size_t bytes() const { return count*sizeof(T); }
};
} // namespace q4
