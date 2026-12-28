#pragma once

namespace q4::engine {

void register_q4_cuda_backend() noexcept;
bool q4_cuda_backend_registered() noexcept;

} // namespace q4::engine
