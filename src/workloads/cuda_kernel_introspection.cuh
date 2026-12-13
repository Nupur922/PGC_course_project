#pragma once

#include "cuda_utils.h"
#include "workload.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace gpu_mgr {

/**
 * @brief Queries CUDA Runtime kernel attributes and theoretical SM occupancy
 *        for a given __global__ kernel symbol without requiring elevated counter permissions.
 */
template <typename KernelFunc>
KernelResourceProfile query_cuda_kernel_resources(
    KernelFunc kernel_ptr,
    int block_threads,
    unsigned int grid_blocks,
    std::size_t dynamic_shared_mem_bytes,
    int device_index,
    double estimated_flops,
    double estimated_global_bytes) {
    CUDA_CHECK(cudaSetDevice(device_index));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));

    cudaFuncAttributes attrs{};
    CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel_ptr));

    int max_active_blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_active_blocks, kernel_ptr, block_threads, dynamic_shared_mem_bytes));

    const int active_threads_per_sm = max_active_blocks * block_threads;
    const double occupancy_pct =
        (prop.maxThreadsPerMultiProcessor > 0)
            ? (100.0 * static_cast<double>(active_threads_per_sm) /
               static_cast<double>(prop.maxThreadsPerMultiProcessor))
            : 0.0;

    KernelResourceProfile profile;
    profile.registers_per_thread = attrs.numRegs;
    profile.static_shared_mem_bytes = attrs.sharedSizeBytes;
    profile.dynamic_shared_mem_bytes = dynamic_shared_mem_bytes;
    profile.local_mem_per_thread_bytes = attrs.localSizeBytes;
    profile.block_threads = block_threads;
    profile.grid_blocks = grid_blocks;
    profile.max_active_blocks_per_sm = max_active_blocks;
    profile.theoretical_occupancy_pct = occupancy_pct;
    profile.estimated_flops = estimated_flops;
    profile.estimated_global_bytes = estimated_global_bytes;
    return profile;
}

}  // namespace gpu_mgr
