#include "foundation_check.h"

#include "cuda_utils.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace gpu_mgr {

namespace {

/**
 * @brief Simple Phase 1 verification kernel: y[i] = alpha * x[i] + beta.
 */
__global__ void affine_transform_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    float alpha,
    float beta,
    std::size_t num_elements) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < num_elements) {
        y[idx] = alpha * x[idx] + beta;
    }
}

struct ScopedDeviceMemory {
    float* ptr = nullptr;
    ~ScopedDeviceMemory() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    }
};

struct ScopedCudaEvent {
    cudaEvent_t event = nullptr;
    ~ScopedCudaEvent() {
        if (event != nullptr) {
            cudaEventDestroy(event);
            event = nullptr;
        }
    }
};

}  // namespace

CudaDeviceSummary inspect_cuda_device(int device_index) {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        throw std::runtime_error("No CUDA-capable GPU devices detected.");
    }
    if (device_index < 0 || device_index >= device_count) {
        throw std::runtime_error("Requested CUDA device index is out of range.");
    }

    CUDA_CHECK(cudaSetDevice(device_index));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    int runtime_ver = 0;
    int driver_ver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));

    std::array<char, 64> bus_id{};
    if (cudaDeviceGetPCIBusId(bus_id.data(), static_cast<int>(bus_id.size()), device_index) != cudaSuccess) {
        bus_id[0] = '\0';
    }

    CudaDeviceSummary summary;
    summary.device_index = device_index;
    summary.device_count = device_count;
    summary.name = prop.name;
    summary.compute_major = prop.major;
    summary.compute_minor = prop.minor;
    summary.sm_count = prop.multiProcessorCount;
    summary.warp_size = prop.warpSize;
    summary.max_threads_per_block = prop.maxThreadsPerBlock;
    summary.l2_cache_bytes = prop.l2CacheSize;
    summary.concurrent_kernels = (prop.concurrentKernels != 0);
    summary.async_engine_count = prop.asyncEngineCount;
    summary.pci_bus_id = bus_id.data();
    summary.vram_total_bytes = total_bytes;
    summary.vram_free_bytes = free_bytes;
    summary.vram_used_bytes = (total_bytes >= free_bytes) ? (total_bytes - free_bytes) : 0;
    summary.cuda_runtime_version = runtime_ver;
    summary.cuda_driver_version = driver_ver;
    return summary;
}

FoundationKernelResult run_foundation_kernel_check(
    int device_index,
    std::size_t num_elements,
    float alpha,
    float beta,
    double tolerance) {
    if (num_elements == 0) {
        throw std::invalid_argument("num_elements must be greater than zero.");
    }

    CUDA_CHECK(cudaSetDevice(device_index));

    std::vector<float> h_x(num_elements);
    std::vector<float> h_y_gpu(num_elements, 0.0f);
    std::vector<float> h_y_cpu(num_elements, 0.0f);

    // Deterministic input pattern and CPU reference.
    for (std::size_t i = 0; i < num_elements; ++i) {
        const float val = static_cast<float>(i % 1024) * 0.125f - 32.0f;
        h_x[i] = val;
        h_y_cpu[i] = alpha * val + beta;
    }

    const std::size_t bytes = num_elements * sizeof(float);
    ScopedDeviceMemory d_x;
    ScopedDeviceMemory d_y;
    CUDA_CHECK(cudaMalloc(&d_x.ptr, bytes));
    CUDA_CHECK(cudaMalloc(&d_y.ptr, bytes));

    CUDA_CHECK(cudaMemcpy(d_x.ptr, h_x.data(), bytes, cudaMemcpyHostToDevice));

    ScopedCudaEvent start_evt;
    ScopedCudaEvent stop_evt;
    CUDA_CHECK(cudaEventCreate(&start_evt.event));
    CUDA_CHECK(cudaEventCreate(&stop_evt.event));

    constexpr int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(
        (num_elements + static_cast<std::size_t>(kBlockSize) - 1U) / static_cast<std::size_t>(kBlockSize));

    CUDA_CHECK(cudaEventRecord(start_evt.event, 0));
    affine_transform_kernel<<<grid_size, kBlockSize>>>(d_x.ptr, d_y.ptr, alpha, beta, num_elements);
    CUDA_CHECK_LAST_KERNEL();
    CUDA_CHECK(cudaEventRecord(stop_evt.event, 0));
    CUDA_CHECK(cudaEventSynchronize(stop_evt.event));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_evt.event, stop_evt.event));

    CUDA_CHECK(cudaMemcpy(h_y_gpu.data(), d_y.ptr, bytes, cudaMemcpyDeviceToHost));

    double max_abs_error = 0.0;
    for (std::size_t i = 0; i < num_elements; ++i) {
        const double diff = std::abs(static_cast<double>(h_y_gpu[i]) - static_cast<double>(h_y_cpu[i]));
        max_abs_error = std::max(max_abs_error, diff);
    }

    FoundationKernelResult result;
    result.num_elements = num_elements;
    result.alpha = alpha;
    result.beta = beta;
    result.kernel_time_ms = elapsed_ms;
    result.max_abs_error = max_abs_error;
    result.passed = (max_abs_error <= tolerance);
    return result;
}

}  // namespace gpu_mgr
