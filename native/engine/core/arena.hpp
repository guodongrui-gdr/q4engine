#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/core/cuda_raii.hpp"
#include <cuda_runtime.h>
#endif

namespace q4::engine {

inline constexpr size_t kArenaAlignment = 256;
inline constexpr size_t kMaxArenaScopeDepth = 64;

inline constexpr bool is_power_of_two(size_t x) noexcept {
    return x != 0 && (x & (x - 1)) == 0;
}

inline size_t align_up_checked(size_t value, size_t alignment) {
    if (!is_power_of_two(alignment)) {
        throw std::invalid_argument("arena alignment must be a power of two");
    }
    const size_t mask = alignment - 1;
    if (value > std::numeric_limits<size_t>::max() - mask) {
        throw std::overflow_error("arena alignment overflow");
    }
    return (value + mask) & ~mask;
}

// Integer-overflow-safe power-of-two round_up helper.
inline size_t round_up(size_t value, size_t alignment) {
    return align_up_checked(value, alignment);
}

// Host-testable bump-offset planner with 256-byte default alignment,
// LIFO-checked scoped mark/reset, zero-byte alloc safety, high-water-mark
// tracking, and strict overflow checks.
class ArenaPlanner {
public:
    class Scope {
    public:
        explicit Scope(ArenaPlanner& planner)
            : planner_(&planner),
              scope_id_(planner.push_scope(this)),
              saved_mark_(planner.mark()) {}

        ~Scope() noexcept {
            if (planner_ != nullptr) {
                planner_->pop_scope_dtor(scope_id_, saved_mark_);
                planner_ = nullptr;
                scope_id_ = 0;
            }
        }

        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

        Scope(Scope&& other) noexcept
            : planner_(other.planner_),
              scope_id_(other.scope_id_),
              saved_mark_(other.saved_mark_) {
            other.planner_ = nullptr;
            other.scope_id_ = 0;
            if (planner_ != nullptr) {
                planner_->rebind_scope_owner(scope_id_, this);
            }
        }

        Scope& operator=(Scope&& other) noexcept {
            if (this != &other) {
                if (planner_ != nullptr) {
                    planner_->pop_scope_dtor(scope_id_, saved_mark_);
                }
                planner_ = other.planner_;
                scope_id_ = other.scope_id_;
                saved_mark_ = other.saved_mark_;
                other.planner_ = nullptr;
                other.scope_id_ = 0;
                if (planner_ != nullptr) {
                    planner_->rebind_scope_owner(scope_id_, this);
                }
            }
            return *this;
        }

        size_t mark() const noexcept { return saved_mark_; }
        bool active() const noexcept { return planner_ != nullptr; }

        // Explicit checked release: enforces LIFO order and rejects double-close.
        void close() {
            if (planner_ == nullptr) {
                throw std::logic_error("arena scope already closed, dismissed, or moved-from");
            }
            planner_->pop_scope_checked(scope_id_);
            planner_ = nullptr;
            scope_id_ = 0;
        }

        // Detach scope without rolling back offset; removes scope entry cleanly (no leak).
        void dismiss() noexcept {
            if (planner_ != nullptr) {
                planner_->dismiss_scope(scope_id_);
                planner_ = nullptr;
                scope_id_ = 0;
            }
        }

    private:
        friend class ArenaPlanner;
        ArenaPlanner* planner_{nullptr};
        uint64_t scope_id_{0};
        size_t saved_mark_{0};
    };

    explicit ArenaPlanner(size_t capacity_bytes, size_t default_alignment = kArenaAlignment)
        : capacity_(capacity_bytes), default_alignment_(default_alignment) {
        if (!is_power_of_two(default_alignment_)) {
            throw std::invalid_argument("arena default alignment must be a power of two");
        }
    }

    ~ArenaPlanner() noexcept { detach_all_scopes(); }

    ArenaPlanner(const ArenaPlanner&) = delete;
    ArenaPlanner& operator=(const ArenaPlanner&) = delete;

    ArenaPlanner(ArenaPlanner&& other) noexcept
        : capacity_(other.capacity_),
          default_alignment_(other.default_alignment_),
          offset_(other.offset_),
          peak_(other.peak_),
          alloc_count_(other.alloc_count_),
          zero_byte_alloc_count_(other.zero_byte_alloc_count_),
          scope_stack_(other.scope_stack_),
          scope_depth_(other.scope_depth_),
          next_scope_id_(other.next_scope_id_),
          lifo_violations_(other.lifo_violations_) {
        rebind_all_scopes(this);
        other.reset_to_empty_unchecked();
    }

    ArenaPlanner& operator=(ArenaPlanner&& other) noexcept {
        if (this != &other) {
            detach_all_scopes();
            capacity_ = other.capacity_;
            default_alignment_ = other.default_alignment_;
            offset_ = other.offset_;
            peak_ = other.peak_;
            alloc_count_ = other.alloc_count_;
            zero_byte_alloc_count_ = other.zero_byte_alloc_count_;
            scope_stack_ = other.scope_stack_;
            scope_depth_ = other.scope_depth_;
            next_scope_id_ = other.next_scope_id_;
            lifo_violations_ = other.lifo_violations_;
            rebind_all_scopes(this);
            other.reset_to_empty_unchecked();
        }
        return *this;
    }

    size_t allocate(size_t bytes, size_t alignment = 0) {
        const size_t align = alignment == 0 ? default_alignment_ : alignment;
        if (!is_power_of_two(align)) {
            throw std::invalid_argument("arena alignment must be a power of two");
        }
        if (bytes == 0) {
            ++zero_byte_alloc_count_;
            const size_t mask = align - 1;
            if (offset_ <= std::numeric_limits<size_t>::max() - mask) {
                const size_t aligned = (offset_ + mask) & ~mask;
                if (aligned <= capacity_) {
                    return aligned;
                }
            }
            return 0;
        }
        const size_t aligned = align_up_checked(offset_, align);
        if (aligned > capacity_ || bytes > capacity_ - aligned) {
            throw std::overflow_error(
                "arena overflow: requested " + std::to_string(bytes) +
                " bytes (align " + std::to_string(align) +
                ") at offset " + std::to_string(aligned) +
                " of capacity " + std::to_string(capacity_));
        }
        offset_ = aligned + bytes;
        ++alloc_count_;
        if (offset_ > peak_) {
            peak_ = offset_;
        }
        return aligned;
    }

    template <class T>
    size_t allocate_array(size_t count, size_t alignment = 0) {
        static_assert(sizeof(T) > 0, "arena array element type must be complete");
        const size_t align = alignment == 0
            ? (default_alignment_ >= alignof(T) ? default_alignment_ : alignof(T))
            : alignment;
        if (!is_power_of_two(align)) {
            throw std::invalid_argument("arena alignment must be a power of two");
        }
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::overflow_error("arena array byte size overflow");
        }
        return allocate(count * sizeof(T), align);
    }

    size_t mark() const noexcept { return offset_; }

    void reset(size_t saved_mark) {
        if (saved_mark > offset_) {
            throw std::invalid_argument("arena reset mark exceeds current offset");
        }
        if (scope_depth_ > 0 && saved_mark < scope_stack_[scope_depth_ - 1].mark) {
            throw std::logic_error("arena reset mark precedes innermost active scope mark");
        }
        offset_ = saved_mark;
    }

    void reset_all() {
        if (scope_depth_ > 0) {
            throw std::logic_error("cannot reset_all while arena scopes are active");
        }
        offset_ = 0;
    }

    void reset_peak() noexcept { peak_ = offset_; }
    void reset_high_water_mark() noexcept { reset_peak(); }

    Scope scope() { return Scope(*this); }

    size_t capacity() const noexcept { return capacity_; }
    size_t used() const noexcept { return offset_; }
    size_t peak() const noexcept { return peak_; }
    size_t high_water_mark() const noexcept { return peak_; }
    size_t remaining() const noexcept { return capacity_ - offset_; }
    size_t default_alignment() const noexcept { return default_alignment_; }
    size_t allocation_count() const noexcept { return alloc_count_; }
    size_t zero_byte_alloc_count() const noexcept { return zero_byte_alloc_count_; }
    size_t scope_depth() const noexcept { return scope_depth_; }
    bool has_active_scopes() const noexcept { return scope_depth_ > 0; }
    size_t lifo_violations() const noexcept { return lifo_violations_; }

private:
    struct ScopeRecord {
        uint64_t id{0};
        size_t mark{0};
        Scope* owner{nullptr};
    };

    uint64_t push_scope(Scope* owner) {
        if (scope_depth_ >= kMaxArenaScopeDepth) {
            throw std::overflow_error("arena scope nesting depth exceeded");
        }
        const uint64_t id = next_scope_id_++;
        scope_stack_[scope_depth_++] = ScopeRecord{id, offset_, owner};
        return id;
    }

    void rebind_scope_owner(uint64_t id, Scope* new_owner) noexcept {
        for (size_t i = scope_depth_; i > 0; --i) {
            const size_t idx = i - 1;
            if (scope_stack_[idx].id == id) {
                scope_stack_[idx].owner = new_owner;
                return;
            }
        }
    }

    void rebind_all_scopes(ArenaPlanner* new_planner) noexcept {
        for (size_t i = 0; i < scope_depth_; ++i) {
            if (scope_stack_[i].owner != nullptr) {
                scope_stack_[i].owner->planner_ = new_planner;
            }
        }
    }

    void detach_all_scopes() noexcept {
        for (size_t i = 0; i < scope_depth_; ++i) {
            if (scope_stack_[i].owner != nullptr) {
                scope_stack_[i].owner->planner_ = nullptr;
                scope_stack_[i].owner->scope_id_ = 0;
            }
        }
        scope_depth_ = 0;
    }

    void reset_to_empty_unchecked() noexcept {
        capacity_ = 0;
        offset_ = 0;
        peak_ = 0;
        alloc_count_ = 0;
        zero_byte_alloc_count_ = 0;
        scope_depth_ = 0;
        next_scope_id_ = 1;
        lifo_violations_ = 0;
    }

    void pop_scope_checked(uint64_t id) {
        if (scope_depth_ == 0 || scope_stack_[scope_depth_ - 1].id != id) {
            ++lifo_violations_;
            throw std::logic_error("arena scope LIFO violation: inner scope is still active");
        }
        const size_t target_mark = scope_stack_[--scope_depth_].mark;
        if (target_mark <= offset_) {
            offset_ = target_mark;
        }
    }

    void pop_scope_dtor(uint64_t id, size_t saved_mark) noexcept {
        if (scope_depth_ > 0 && scope_stack_[scope_depth_ - 1].id == id) {
            const size_t target_mark = scope_stack_[--scope_depth_].mark;
            if (target_mark <= offset_) {
                offset_ = target_mark;
            }
            return;
        }
        // Out-of-order destructor unwinding: never terminate, never clobber inner live
        // allocations, record LIFO violation, and propagate outer mark upward so inner
        // scope unwind reclaims all bytes with zero leak.
        ++lifo_violations_;
        for (size_t i = 0; i < scope_depth_; ++i) {
            if (scope_stack_[i].id == id) {
                const size_t outer_mark = std::min(scope_stack_[i].mark, saved_mark);
                if (i + 1 < scope_depth_) {
                    scope_stack_[i + 1].mark = std::min(scope_stack_[i + 1].mark, outer_mark);
                } else if (outer_mark <= offset_) {
                    offset_ = outer_mark;
                }
                for (size_t j = i + 1; j < scope_depth_; ++j) {
                    scope_stack_[j - 1] = scope_stack_[j];
                }
                --scope_depth_;
                return;
            }
        }
    }

    void dismiss_scope(uint64_t id) noexcept {
        for (size_t i = scope_depth_; i > 0; --i) {
            const size_t idx = i - 1;
            if (scope_stack_[idx].id == id) {
                for (size_t j = idx + 1; j < scope_depth_; ++j) {
                    scope_stack_[j - 1] = scope_stack_[j];
                }
                --scope_depth_;
                return;
            }
        }
    }

    size_t capacity_{};
    size_t default_alignment_{kArenaAlignment};
    size_t offset_{};
    size_t peak_{};
    size_t alloc_count_{};
    size_t zero_byte_alloc_count_{};
    std::array<ScopeRecord, kMaxArenaScopeDepth> scope_stack_{};
    size_t scope_depth_{};
    uint64_t next_scope_id_{1};
    size_t lifo_violations_{};
};

using ArenaScope = ArenaPlanner::Scope;

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// Pre-allocated contiguous GPU temporary memory pool (临时显存池 / 预分配连续缓冲区).
// Zero cudaMalloc/cudaFree calls during inference; fixed device addresses
// make allocations safe for CUDA Graph capture and replay.
class Arena {
public:
    class Scope {
    public:
        explicit Scope(Arena& arena)
            : scope_(arena.planner_) {}
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
        Scope(Scope&&) noexcept = default;
        Scope& operator=(Scope&&) noexcept = default;

        size_t mark() const noexcept { return scope_.mark(); }
        bool active() const noexcept { return scope_.active(); }
        void close() { scope_.close(); }
        void dismiss() noexcept { scope_.dismiss(); }

    private:
        ArenaPlanner::Scope scope_;
    };

    explicit Arena(size_t capacity_bytes, size_t default_alignment = kArenaAlignment)
        : planner_(capacity_bytes, default_alignment) {
        if (capacity_bytes == 0) {
            throw std::invalid_argument("arena capacity must be positive");
        }
        // CUDA device allocations are >=256-byte aligned; over-allocate if a
        // larger custom alignment is requested.
        const size_t extra = default_alignment > kArenaAlignment ? (default_alignment - 1) : 0;
        if (capacity_bytes > std::numeric_limits<size_t>::max() - extra) {
            throw std::overflow_error("arena allocation size overflow");
        }
        raw_base_.allocate(capacity_bytes + extra);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(raw_base_.data());
        const uintptr_t mask = static_cast<uintptr_t>(default_alignment - 1);
        if (addr > std::numeric_limits<uintptr_t>::max() - mask) {
            raw_base_.reset();
            throw std::overflow_error("arena base address alignment overflow");
        }
        const uintptr_t aligned_addr = (addr + mask) & ~mask;
        base_ = reinterpret_cast<std::byte*>(aligned_addr);
    }

    ~Arena() noexcept = default;

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    Arena(Arena&& other) noexcept
        : raw_base_(std::move(other.raw_base_)),
          base_(std::exchange(other.base_, nullptr)),
          planner_(std::move(other.planner_)) {}

    Arena& operator=(Arena&& other) noexcept {
        if (this != &other) {
            // Overwriting a temporary memory pool with active scopes would free live device allocations;
            // fail fast in debug builds and safely detach stale scopes in release builds.
            assert(!planner_.has_active_scopes() &&
                   "cannot move-assign over an Arena with active scopes");
            raw_base_ = std::move(other.raw_base_);
            base_ = std::exchange(other.base_, nullptr);
            planner_ = std::move(other.planner_);
        }
        return *this;
    }

    void* alloc_bytes(size_t bytes, size_t alignment = 0) {
        if (bytes == 0) {
            (void)planner_.allocate(0, alignment);
            return nullptr;
        }
        if (base_ == nullptr) {
            throw std::logic_error("cannot allocate from empty or moved-from arena");
        }
        const size_t align = alignment == 0 ? planner_.default_alignment() : alignment;
        if (!is_power_of_two(align)) {
            throw std::invalid_argument("arena alignment must be a power of two");
        }
        if ((reinterpret_cast<uintptr_t>(base_) & (align - 1)) != 0) {
            throw std::invalid_argument("arena requested alignment exceeds base pointer alignment");
        }
        const size_t off = planner_.allocate(bytes, align);
        return base_ + off;
    }

    template <class T>
    T* alloc(size_t count, size_t alignment = 0) {
        static_assert(sizeof(T) > 0, "arena element type must be complete");
        const size_t align = alignment == 0
            ? (planner_.default_alignment() >= alignof(T) ? planner_.default_alignment() : alignof(T))
            : alignment;
        if (!is_power_of_two(align)) {
            throw std::invalid_argument("arena alignment must be a power of two");
        }
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::overflow_error("arena array byte size overflow");
        }
        if (count == 0) {
            (void)planner_.allocate_array<T>(0, align);
            return nullptr;
        }
        if (base_ == nullptr) {
            throw std::logic_error("cannot allocate from empty or moved-from arena");
        }
        if ((reinterpret_cast<uintptr_t>(base_) & (align - 1)) != 0) {
            throw std::invalid_argument("arena requested alignment exceeds base pointer alignment");
        }
        const size_t off = planner_.allocate_array<T>(count, align);
        return reinterpret_cast<T*>(base_ + off);
    }

    size_t mark() const noexcept { return planner_.mark(); }
    void reset(size_t saved_mark) { planner_.reset(saved_mark); }
    void reset_all() { planner_.reset_all(); }
    void reset_peak() noexcept { planner_.reset_peak(); }
    void reset_high_water_mark() noexcept { planner_.reset_high_water_mark(); }
    Scope scope() { return Scope(*this); }

    void* base() const noexcept { return base_; }
    size_t capacity() const noexcept { return planner_.capacity(); }
    size_t used() const noexcept { return planner_.used(); }
    size_t peak() const noexcept { return planner_.peak(); }
    size_t high_water_mark() const noexcept { return planner_.high_water_mark(); }
    size_t remaining() const noexcept { return planner_.remaining(); }
    size_t allocation_count() const noexcept { return planner_.allocation_count(); }
    size_t zero_byte_alloc_count() const noexcept { return planner_.zero_byte_alloc_count(); }
    size_t scope_depth() const noexcept { return planner_.scope_depth(); }
    bool has_active_scopes() const noexcept { return planner_.has_active_scopes(); }
    size_t lifo_violations() const noexcept { return planner_.lifo_violations(); }
    const ArenaPlanner& planner() const noexcept { return planner_; }

private:
    CudaDeviceBuffer<std::byte> raw_base_{};
    std::byte* base_{};
    ArenaPlanner planner_;
};

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
