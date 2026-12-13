#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace gpu_mgr {

/**
 * @brief Supported Phase 2+ GPU benchmark workload types.
 */
enum class WorkloadType {
    MatrixMultiplication,
    Convolution2D,
    VectorAddition,
    ParallelReduction
};

std::string workload_type_to_string(WorkloadType type);
WorkloadType parse_workload_type(const std::string& name);

/**
 * @brief Execution parameters for running a standalone workload benchmark.
 */
struct WorkloadRunConfig {
    int device_index = 0;
    int warmup_runs = 1;
    int repetitions = 5;
    bool validate = true;
    cudaStream_t stream = nullptr;
};

/**
 * @brief Averaged timing breakdown across timed repetitions.
 */
struct WorkloadTimingBreakdown {
    double alloc_time_ms = 0.0;
    double h2d_time_ms = 0.0;
    double kernel_time_ms = 0.0;
    double d2h_time_ms = 0.0;
    double free_time_ms = 0.0;
    double end_to_end_ms = 0.0;
};

/**
 * @brief Hardware resource attributes and algorithmic work bounds for a CUDA kernel launch.
 */
struct KernelResourceProfile {
    int registers_per_thread = 0;
    std::size_t static_shared_mem_bytes = 0;
    std::size_t dynamic_shared_mem_bytes = 0;
    std::size_t local_mem_per_thread_bytes = 0;
    int block_threads = 0;
    unsigned int grid_blocks = 0;
    int max_active_blocks_per_sm = 0;
    double theoretical_occupancy_pct = 0.0;
    double estimated_flops = 0.0;
    double estimated_global_bytes = 0.0;
};

/**
 * @brief Complete execution, timing variability, and validation summary for a workload run.
 */
struct WorkloadExecutionResult {
    std::string workload_id;
    WorkloadType type = WorkloadType::VectorAddition;
    std::string dimensions_summary;
    std::size_t estimated_vram_bytes = 0;
    std::size_t peak_vram_used_bytes = 0;

    int warmup_runs = 0;
    int repetitions = 0;

    WorkloadTimingBreakdown average_timing;
    double kernel_time_min_ms = 0.0;
    double kernel_time_max_ms = 0.0;
    double kernel_time_stddev_ms = 0.0;
    double end_to_end_stddev_ms = 0.0;

    KernelResourceProfile kernel_resources;

    bool validated = false;
    bool validation_passed = false;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
};

/**
 * @brief Validation metrics comparing GPU output against CPU reference output.
 */
struct ValidationMetrics {
    bool passed = false;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
};

/**
 * @brief Common abstract interface for all GPU workloads.
 */
class IWorkload {
public:
    virtual ~IWorkload() = default;

    virtual std::string id() const = 0;
    virtual WorkloadType type() const = 0;
    virtual std::string dimensions_description() const = 0;
    virtual std::size_t estimated_vram_bytes() const = 0;

    virtual void prepare_host_data() = 0;
    virtual void allocate_device() = 0;
    virtual void copy_h2d(cudaStream_t stream) = 0;
    virtual void launch_kernel(cudaStream_t stream) = 0;
    virtual void copy_d2h(cudaStream_t stream) = 0;
    virtual void release_device() noexcept = 0;
    virtual ValidationMetrics validate_against_cpu() = 0;
    virtual KernelResourceProfile query_kernel_resources(int device_index) const = 0;
    virtual bool export_output_binary(const std::string& path) const {
        (void)path;
        return false;
    }

    virtual WorkloadExecutionResult run_benchmark(const WorkloadRunConfig& config) = 0;
};

/**
 * @brief Configuration for Matrix Multiplication: C(M x N) = A(M x K) * B(K x N).
 */
struct MatrixMultiplicationConfig {
    int m = 512;
    int k = 512;
    int n = 512;
    std::string id = "matmul";
    std::vector<float> external_a;
    std::vector<float> external_b;
};

/**
 * @brief Configuration for 2D Convolution with zero-padded boundary handling.
 */
struct Convolution2DConfig {
    int height = 512;
    int width = 512;
    int kernel_height = 5;
    int kernel_width = 5;
    std::string id = "conv2d";
    std::vector<float> external_input;
    std::vector<float> external_filter;
};

/**
 * @brief Configuration for Vector Addition: C[i] = A[i] + B[i].
 */
struct VectorAdditionConfig {
    std::size_t num_elements = 1U << 22;  // 4,194,304 floats
    std::string id = "vecadd";
    std::vector<float> external_a;
    std::vector<float> external_b;
};

/**
 * @brief Configuration for Parallel Sum Reduction: sum_{i=0}^{N-1} A[i].
 */
struct ParallelReductionConfig {
    std::size_t num_elements = 1U << 22;  // 4,194,304 floats
    std::string id = "reduction";
    std::vector<float> external_input;
};

std::unique_ptr<IWorkload> create_matrix_multiplication_workload(const MatrixMultiplicationConfig& cfg);
std::unique_ptr<IWorkload> create_convolution_2d_workload(const Convolution2DConfig& cfg);
std::unique_ptr<IWorkload> create_vector_addition_workload(const VectorAdditionConfig& cfg);
std::unique_ptr<IWorkload> create_parallel_reduction_workload(const ParallelReductionConfig& cfg);

}  // namespace gpu_mgr
