#pragma once

namespace q4::engine {

// Lightweight registration hook for MuseEngineBackend (zero CUDA / engine.hpp dependencies).
void register_muse_cuda_backend() noexcept;

} // namespace q4::engine
