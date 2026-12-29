#pragma once

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace q4 {

class CudaError final : public std::runtime_error {
public:
    CudaError(cudaError_t status, std::string message)
        : std::runtime_error(std::move(message)), status_(status) {}

    // These execution faults invalidate the CUDA context until process restart.
    bool context_lost() const noexcept {
        switch (status_) {
            case cudaErrorIllegalAddress:
            case cudaErrorMisalignedAddress:
            case cudaErrorLaunchFailure:
            case cudaErrorLaunchTimeout:
            case cudaErrorAssert:
            case cudaErrorHardwareStackError:
            case cudaErrorIllegalInstruction:
            case cudaErrorInvalidAddressSpace:
            case cudaErrorInvalidPc:
            case cudaErrorContextIsDestroyed:
            case cudaErrorECCUncorrectable:
                return true;
            default:
                return false;
        }
    }

private:
    cudaError_t status_;
};

} // namespace q4
