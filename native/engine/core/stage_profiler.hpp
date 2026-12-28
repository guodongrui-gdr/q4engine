#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#if defined(Q4_ENGINE_WITH_CUDA) || defined(__CUDACC__)
#include "engine/core/cuda_raii.hpp"
#endif

namespace q4::engine {

// Per-stage accumulated timing statistics (microseconds) for CUDA-event micro-profiling.
struct StageTimingEntry {
    const char* name = "";
    uint64_t calls = 0;
    double total_us = 0.0;
    double min_us = 0.0;
    double max_us = 0.0;

    double mean_us() const noexcept {
        return calls > 0 ? (total_us / static_cast<double>(calls)) : 0.0;
    }

    void record(double us) noexcept {
        if (calls == 0 || us < min_us) min_us = us;
        if (calls == 0 || us > max_us) max_us = us;
        total_us += us;
        ++calls;
    }
};

// Model-parameterized stage profile report with default-populated stage names.
template <typename IdEnum, const char* (*NameFn)(IdEnum) noexcept>
struct BasicStageProfileReport {
    static constexpr size_t kStageCount = static_cast<size_t>(IdEnum::Count);

    bool enabled = false;
    uint64_t profiled_steps = 0;
    double total_measured_us = 0.0;
    std::array<StageTimingEntry, kStageCount> stages{};

    BasicStageProfileReport() {
        for (size_t i = 0; i < kStageCount; ++i) {
            stages[i].name = NameFn(static_cast<IdEnum>(i));
        }
    }
};

struct StageProfileTextOptions {
    const char* title = "Stage Profile";
    bool tabular = true;
    uint64_t sub_stage_mask = 0;
};

struct StageProfileJsonOptions {
    bool stages_as_object = false;
    bool include_per_step_us = true;
    bool skip_zero_calls = true;
};

inline std::string format_stage_profile_text(
    uint64_t profiled_steps,
    double total_measured_us,
    std::span<const StageTimingEntry> stages,
    const StageProfileTextOptions& opts = {}) {
    std::ostringstream os;
    const double steps = profiled_steps > 0 ? static_cast<double>(profiled_steps) : 1.0;
    if (opts.tabular) {
        os << std::fixed << std::setprecision(1);
        os << opts.title << " (steps=" << profiled_steps
           << ", total_gpu_us=" << total_measured_us
           << ", per_step_us=" << (total_measured_us / steps) << "):\n";
        os << "  " << std::left << std::setw(18) << "stage"
           << std::right << std::setw(8) << "calls"
           << std::setw(12) << "per_step_us"
           << std::setw(12) << "mean_us"
           << std::setw(10) << "min_us"
           << std::setw(10) << "max_us"
           << std::setw(8) << "pct%\n";
        const double denom = total_measured_us > 0.0 ? total_measured_us : 1.0;
        for (size_t i = 0; i < stages.size(); ++i) {
            const auto& e = stages[i];
            if (e.calls == 0) continue;
            const bool is_sub = (i < 64u) && ((opts.sub_stage_mask & (uint64_t{1} << i)) != 0u);
            const std::string label =
                (is_sub ? "  ." : "") + std::string(e.name ? e.name : "unknown");
            const double pct = (e.total_us / denom) * 100.0;
            os << "  " << std::left << std::setw(18) << label
               << std::right << std::setw(8) << e.calls
               << std::setw(12) << (e.total_us / steps)
               << std::setw(12) << e.mean_us()
               << std::setw(10) << e.min_us
               << std::setw(10) << e.max_us
               << std::setw(7) << pct << "%\n";
        }
    } else {
        os << std::fixed << std::setprecision(2);
        os << opts.title << " (steps=" << profiled_steps
           << ", total=" << total_measured_us << " us):\n";
        for (const auto& s : stages) {
            if (s.calls == 0) continue;
            const double pct =
                total_measured_us > 0.0 ? (100.0 * s.total_us / total_measured_us) : 0.0;
            const double per_step =
                profiled_steps > 0 ? (s.total_us / static_cast<double>(profiled_steps)) : 0.0;
            os << "  " << std::left << std::setw(14) << (s.name ? s.name : "Unknown") << std::right
               << " calls=" << std::setw(6) << s.calls
               << " total_us=" << std::setw(10) << s.total_us
               << " us/step=" << std::setw(8) << per_step
               << " mean_us=" << std::setw(7) << s.mean_us()
               << " pct=" << std::setw(5) << pct << "%\n";
        }
    }
    return os.str();
}

inline std::string format_stage_profile_json(
    bool enabled,
    uint64_t profiled_steps,
    double total_measured_us,
    std::span<const StageTimingEntry> stages,
    const StageProfileJsonOptions& opts = {}) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    const double steps = profiled_steps > 0 ? static_cast<double>(profiled_steps) : 1.0;
    os << "{\"enabled\":" << (enabled ? "true" : "false")
       << ",\"profiled_steps\":" << profiled_steps
       << ",\"total_measured_us\":" << total_measured_us;
    if (opts.include_per_step_us) {
        os << ",\"per_step_us\":" << (total_measured_us / steps);
    }
    if (opts.stages_as_object) {
        os << ",\"stages\":{";
        bool first = true;
        for (const auto& s : stages) {
            if (opts.skip_zero_calls && s.calls == 0) continue;
            if (!first) os << ",";
            first = false;
            os << "\"" << (s.name ? s.name : "Unknown") << "\":{"
               << "\"calls\":" << s.calls
               << ",\"total_us\":" << s.total_us
               << ",\"mean_us\":" << s.mean_us()
               << ",\"min_us\":" << s.min_us
               << ",\"max_us\":" << s.max_us
               << "}";
        }
        os << "}}";
    } else {
        os << ",\"stages\":[";
        bool first = true;
        for (const auto& e : stages) {
            if (opts.skip_zero_calls && e.calls == 0) continue;
            if (!first) os << ",";
            first = false;
            os << "{\"name\":\"" << (e.name ? e.name : "unknown") << "\""
               << ",\"calls\":" << e.calls
               << ",\"total_us\":" << e.total_us;
            if (opts.include_per_step_us) {
                os << ",\"per_step_us\":" << (e.total_us / steps);
            }
            os << ",\"mean_us\":" << e.mean_us()
               << ",\"min_us\":" << e.min_us
               << ",\"max_us\":" << e.max_us << "}";
        }
        os << "]}";
    }
    return os.str();
}

// Model-agnostic stage profile report returned polymorphically by IEngineBackend.
struct GenericStageProfileReport {
    bool enabled = false;
    uint64_t profiled_steps = 0;
    double total_measured_us = 0.0;
    std::vector<StageTimingEntry> stages;
    StageProfileTextOptions text_options{};
    StageProfileJsonOptions json_options{};

    template <typename IdEnum, const char* (*NameFn)(IdEnum) noexcept>
    static GenericStageProfileReport from_basic(
        const BasicStageProfileReport<IdEnum, NameFn>& rep,
        StageProfileTextOptions text_opts = {},
        StageProfileJsonOptions json_opts = {}) {
        GenericStageProfileReport out{};
        out.enabled = rep.enabled;
        out.profiled_steps = rep.profiled_steps;
        out.total_measured_us = rep.total_measured_us;
        out.stages.assign(rep.stages.begin(), rep.stages.end());
        out.text_options = text_opts;
        out.json_options = json_opts;
        return out;
    }

    [[nodiscard]] std::string format_text() const {
        return format_stage_profile_text(profiled_steps, total_measured_us, stages, text_options);
    }

    [[nodiscard]] std::string format_json() const {
        return format_stage_profile_json(enabled, profiled_steps, total_measured_us, stages,
                                         json_options);
    }
};

#if defined(Q4_ENGINE_WITH_CUDA) || defined(__CUDACC__)

// Reusable CUDA-event micro-profiler shared by Qwen4 and Muse engines.
// Uses CudaEvent RAII (zero manual cudaEventDestroy) and delegates statistics
// accumulation directly to StageTimingEntry::record().
template <typename IdEnum,
          const char* (*NameFn)(IdEnum) noexcept,
          size_t kMaxRecords = 640>
class CudaStageProfiler {
public:
    using Report = BasicStageProfileReport<IdEnum, NameFn>;
    static constexpr size_t kInvalidRecord = ~size_t{0};

    CudaStageProfiler() = default;
    ~CudaStageProfiler() noexcept = default;

    CudaStageProfiler(const CudaStageProfiler&) = delete;
    CudaStageProfiler& operator=(const CudaStageProfiler&) = delete;
    CudaStageProfiler(CudaStageProfiler&&) noexcept = default;
    CudaStageProfiler& operator=(CudaStageProfiler&&) noexcept = default;

    void set_enabled(bool enabled) {
        enabled_ = enabled;
        if (enabled && start_events_.empty()) {
            start_events_.reserve(kMaxRecords);
            end_events_.reserve(kMaxRecords);
            for (size_t i = 0; i < kMaxRecords; ++i) {
                start_events_.push_back(CudaEvent::create(cudaEventDefault));
                end_events_.push_back(CudaEvent::create(cudaEventDefault));
            }
        }
        report_.enabled = enabled;
    }

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    void reset() noexcept {
        pending_count_ = 0;
        report_ = Report{};
        report_.enabled = enabled_;
    }

    [[nodiscard]] size_t begin(IdEnum id, cudaStream_t stream) {
        if (!enabled_ || pending_count_ >= kMaxRecords) {
            return kInvalidRecord;
        }
        const size_t idx = pending_count_++;
        pending_ids_[idx] = id;
        start_events_[idx].record(stream);
        return idx;
    }

    void end(size_t idx, cudaStream_t stream) {
        if (idx == kInvalidRecord || idx >= pending_count_) {
            return;
        }
        end_events_[idx].record(stream);
    }

    // Synchronize `stream`, collect elapsed microsecond timings via StageTimingEntry::record(),
    // and advance `profiled_steps`. Stages whose bit is set in `sub_stage_mask` are recorded
    // in `report_.stages` without being added to `total_measured_us`.
    void flush_step(cudaStream_t stream, uint64_t sub_stage_mask = 0) {
        if (!enabled_ || pending_count_ == 0) {
            return;
        }
        detail::check_cuda_raii(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        for (size_t i = 0; i < pending_count_; ++i) {
            const float ms = end_events_[i].elapsed_ms(start_events_[i]);
            const double us = static_cast<double>(ms) * 1000.0;
            const size_t stage_idx = static_cast<size_t>(pending_ids_[i]);
            if (stage_idx < Report::kStageCount) {
                report_.stages[stage_idx].record(us);
                const bool is_sub =
                    (stage_idx < 64u) && ((sub_stage_mask & (uint64_t{1} << stage_idx)) != 0u);
                if (!is_sub) {
                    report_.total_measured_us += us;
                }
            }
        }
        report_.profiled_steps += 1;
        pending_count_ = 0;
    }

    [[nodiscard]] const Report& report() const noexcept { return report_; }

    class ScopedStage {
    public:
        ScopedStage(CudaStageProfiler& prof, IdEnum id, cudaStream_t stream)
            : prof_(&prof), stream_(stream), idx_(prof.begin(id, stream)) {}

        ~ScopedStage() noexcept {
            if (prof_ != nullptr && idx_ != kInvalidRecord) {
                try {
                    prof_->end(idx_, stream_);
                } catch (...) {
                }
            }
        }

        ScopedStage(const ScopedStage&) = delete;
        ScopedStage& operator=(const ScopedStage&) = delete;

    private:
        CudaStageProfiler* prof_;
        cudaStream_t stream_;
        size_t idx_;
    };

    [[nodiscard]] ScopedStage scope(IdEnum id, cudaStream_t stream) {
        return ScopedStage(*this, id, stream);
    }

private:
    bool enabled_ = false;
    size_t pending_count_ = 0;
    std::array<IdEnum, kMaxRecords> pending_ids_{};
    std::vector<CudaEvent> start_events_;
    std::vector<CudaEvent> end_events_;
    Report report_{};
};

#endif // defined(Q4_ENGINE_WITH_CUDA) || defined(__CUDACC__)

} // namespace q4::engine
