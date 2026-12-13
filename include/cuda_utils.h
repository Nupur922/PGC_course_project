#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace gpu_mgr {

/**
 * @brief Throws std::runtime_error with file, line, and CUDA error details when err != cudaSuccess.
 */
inline void throw_on_cuda_error(cudaError_t err, const char* expr, const char* file, int line) {
    if (err == cudaSuccess) {
        return;
    }
    std::ostringstream oss;
    oss << "CUDA error at " << file << ":" << line << " (" << expr << "): "
        << cudaGetErrorName(err) << " - " << cudaGetErrorString(err);
    throw std::runtime_error(oss.str());
}

/**
 * @brief Formats an encoded CUDA version integer (e.g. 13040) into "major.minor" (e.g. "13.4").
 */
inline std::string format_cuda_version(int encoded_version) {
    if (encoded_version <= 0) {
        return "unavailable";
    }
    const int major = encoded_version / 1000;
    const int minor = (encoded_version % 1000) / 10;
    return std::to_string(major) + "." + std::to_string(minor);
}

}  // namespace gpu_mgr

#define CUDA_CHECK(call) ::gpu_mgr::throw_on_cuda_error((call), #call, __FILE__, __LINE__)

#define CUDA_CHECK_LAST_KERNEL() \
    ::gpu_mgr::throw_on_cuda_error(cudaGetLastError(), "cudaGetLastError()", __FILE__, __LINE__)
