#pragma once

namespace q4::engine {

// Lightweight registration hook for Hy41EngineBackend (zero CUDA / engine.hpp dependencies).
void register_hy41_cuda_backend() noexcept;

} // namespace q4::engine
