#pragma once

#include <cstddef>
#include <string>

namespace gpu_mgr {

/**
 * @brief Summary of detected CUDA device and runtime capabilities.
 */
struct CudaDeviceSummary {
    int device_index = 0;
    int device_count = 0;
    std::string name;
    int compute_major = 0;
    int compute_minor = 0;
    int sm_count = 0;
    int warp_size = 0;
    int max_threads_per_block = 0;
    int l2_cache_bytes = 0;
    bool concurrent_kernels = false;
    int async_engine_count = 0;
    std::string pci_bus_id;

    std::size_t vram_total_bytes = 0;
    std::size_t vram_free_bytes = 0;
    std::size_t vram_used_bytes = 0;

    int cuda_runtime_version = 0;
    int cuda_driver_version = 0;
};

/**
 * @brief Result of running the Phase 1 CUDA kernel correctness check against a CPU reference.
 */
struct FoundationKernelResult {
    std::size_t num_elements = 0;
    float alpha = 0.0f;
    float beta = 0.0f;
    float kernel_time_ms = 0.0f;
    double max_abs_error = 0.0;
    bool passed = false;
};

/**
 * @brief Queries CUDA device properties, VRAM, and runtime/driver versions.
 */
CudaDeviceSummary inspect_cuda_device(int device_index = 0);

/**
 * @brief Executes a simple CUDA affine-transform kernel (y = alpha * x + beta)
 *        and validates GPU output against a CPU reference implementation.
 */
FoundationKernelResult run_foundation_kernel_check(
    int device_index = 0,
    std::size_t num_elements = 1U << 20,
    float alpha = 2.5f,
    float beta = -1.25f,
    double tolerance = 1e-5);

}  // namespace gpu_mgr
