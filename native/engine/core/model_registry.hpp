#pragma once

#include "engine/core/model_spec.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace q4::engine {

class IEngineBackend;
struct BackendConfig;
struct BudgetSnapshot;

struct ModelBackendDescriptor {
    ModelArchitecture arch = ModelArchitecture::Unknown;
    std::string name;
    std::function<std::unique_ptr<IEngineBackend>(
        const BackendConfig& cfg,
        const ModelSpec& spec,
        std::string* error)> create_cuda;
    std::function<BudgetSnapshot(
        const BackendConfig& cfg,
        const ModelSpec& spec)> estimate_budget;
};

// Thread-safe Meyer's singleton registry mapping ModelArchitecture plugins to
// their CUDA backend factories and optional custom budget calculators.
class ModelBackendRegistry {
public:
    static ModelBackendRegistry& instance() noexcept {
        static ModelBackendRegistry reg;
        return reg;
    }

    void register_backend(ModelBackendDescriptor desc) {
        std::lock_guard<std::mutex> lock(mu_);
        if (desc.name.empty()) {
            desc.name = std::string(model_architecture_name(desc.arch));
        }
        backends_[desc.arch] = std::move(desc);
    }

    bool unregister_backend(ModelArchitecture arch) {
        std::lock_guard<std::mutex> lock(mu_);
        return backends_.erase(arch) > 0;
    }

    std::optional<ModelBackendDescriptor> find(ModelArchitecture arch) const {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = backends_.find(arch);
        if (it == backends_.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    std::optional<ModelBackendDescriptor> find_by_name(std::string_view name) const {
        const ModelArchitecture arch = parse_model_architecture(name);
        if (arch != ModelArchitecture::Unknown) {
            if (auto found = find(arch)) {
                return found;
            }
        }
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& [_, desc] : backends_) {
            if (desc.name == name) {
                return desc;
            }
        }
        return std::nullopt;
    }

    std::vector<std::string> registered_names() const {
        std::lock_guard<std::mutex> lock(mu_);
        std::vector<std::string> names;
        names.reserve(backends_.size());
        for (const auto& [_, desc] : backends_) {
            names.push_back(desc.name);
        }
        return names;
    }

private:
    ModelBackendRegistry() = default;

    mutable std::mutex mu_;
    std::unordered_map<ModelArchitecture, ModelBackendDescriptor> backends_;
};

} // namespace q4::engine
