#pragma once

namespace q4::engine {

// Lightweight registration hook for GptOssCudaBackend (zero CUDA / engine.hpp dependencies).
void register_gptoss_cuda_backend() noexcept;

} // namespace q4::engine
