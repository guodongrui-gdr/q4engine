#pragma once

#include "engine/core/cuda_raii.hpp"

#if defined(Q4_ENGINE_WITH_CUDA) || defined(__CUDACC__)

#include <cstddef>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace q4::engine {

// RAII scope guard for cudaStreamBeginCapture / cudaStreamEndCapture.
// Automatically aborts and destroys any partial graph if an exception unwinds
// before end() / end_and_instantiate() is called, preventing stuck capture state.
class CudaGraphCaptureScope {
public:
    explicit CudaGraphCaptureScope(
        cudaStream_t stream,
        cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal)
        : stream_(stream) {
        if (stream_ == nullptr) {
            throw std::invalid_argument("CudaGraphCaptureScope requires a non-null CUDA stream");
        }
        detail::check_cuda_raii(cudaStreamBeginCapture(stream_, mode), "cudaStreamBeginCapture");
        active_ = true;
    }

    ~CudaGraphCaptureScope() noexcept {
        if (active_) {
            cudaGraph_t discarded = nullptr;
            (void)cudaStreamEndCapture(stream_, &discarded);
            if (discarded != nullptr) {
                (void)cudaGraphDestroy(discarded);
            }
            active_ = false;
        }
    }

    CudaGraphCaptureScope(const CudaGraphCaptureScope&) = delete;
    CudaGraphCaptureScope& operator=(const CudaGraphCaptureScope&) = delete;
    CudaGraphCaptureScope(CudaGraphCaptureScope&&) = delete;
    CudaGraphCaptureScope& operator=(CudaGraphCaptureScope&&) = delete;

    [[nodiscard]] bool active() const noexcept { return active_; }

    // End capture and return the captured cudaGraph_t wrapped in RAII CudaGraph.
    [[nodiscard]] CudaGraph end() {
        if (!active_) {
            throw std::logic_error("CudaGraphCaptureScope: capture already ended");
        }
        active_ = false;
        cudaGraph_t raw_graph = nullptr;
        const cudaError_t err = cudaStreamEndCapture(stream_, &raw_graph);
        CudaGraph graph = CudaGraph::adopt(raw_graph);
        detail::check_cuda_raii(err, "cudaStreamEndCapture");
        if (!graph) {
            throw std::runtime_error("cudaStreamEndCapture returned null cudaGraph_t");
        }
        return graph;
    }

    // End capture, instantiate into CudaGraphExec, and destroy the temporary cudaGraph_t.
    [[nodiscard]] CudaGraphExec end_and_instantiate(unsigned long long flags = 0) {
        CudaGraph graph = end();
        return graph.instantiate(flags);
    }

private:
    cudaStream_t stream_ = nullptr;
    bool active_ = false;
};

// Keyed cache of instantiated CUDA Graphs (CudaGraphExec) with strict cudaError_t
// checking across capture, instantiate, and launch, and automatic RAII cleanup.
template <typename Key,
          typename Hash = std::hash<Key>,
          typename KeyEqual = std::equal_to<Key>>
class CudaGraphCache {
public:
    CudaGraphCache() = default;
    ~CudaGraphCache() noexcept = default;

    CudaGraphCache(const CudaGraphCache&) = delete;
    CudaGraphCache& operator=(const CudaGraphCache&) = delete;
    CudaGraphCache(CudaGraphCache&&) noexcept = default;
    CudaGraphCache& operator=(CudaGraphCache&&) noexcept = default;

    [[nodiscard]] bool contains(const Key& key) const {
        return entries_.find(key) != entries_.end();
    }

    [[nodiscard]] size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }

    void clear() noexcept { entries_.clear(); }

    bool erase(const Key& key) { return entries_.erase(key) > 0; }

    [[nodiscard]] const CudaGraphExec* find(const Key& key) const noexcept {
        const auto it = entries_.find(key);
        return it == entries_.end() ? nullptr : &it->second;
    }

    [[nodiscard]] CudaGraphExec* find(const Key& key) noexcept {
        const auto it = entries_.find(key);
        return it == entries_.end() ? nullptr : &it->second;
    }

    const CudaGraphExec& insert(const Key& key, CudaGraphExec exec) {
        auto [it, inserted] = entries_.insert_or_assign(key, std::move(exec));
        (void)inserted;
        return it->second;
    }

    // Capture work executed by `fn` on `stream`, instantiate, and store under `key`.
    // `fn` may accept either `(cudaStream_t)` or `()`.
    template <typename CaptureFn>
    const CudaGraphExec& capture(
        const Key& key,
        cudaStream_t stream,
        CaptureFn&& fn,
        cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal,
        unsigned long long instantiate_flags = 0) {
        CudaGraphCaptureScope scope(stream, mode);
        if constexpr (std::is_invocable_v<CaptureFn&, cudaStream_t>) {
            std::forward<CaptureFn>(fn)(stream);
        } else {
            std::forward<CaptureFn>(fn)();
        }
        CudaGraphExec exec = scope.end_and_instantiate(instantiate_flags);
        return insert(key, std::move(exec));
    }

    // Launch a previously captured graph on `stream`. Returns false if `key` is absent.
    [[nodiscard]] bool launch(const Key& key, cudaStream_t stream) const {
        const auto it = entries_.find(key);
        if (it == entries_.end() || !it->second) {
            return false;
        }
        it->second.launch(stream);
        return true;
    }

private:
    std::unordered_map<Key, CudaGraphExec, Hash, KeyEqual> entries_;
};

} // namespace q4::engine

#endif // defined(Q4_ENGINE_WITH_CUDA) || defined(__CUDACC__)
