#include "workload.h"
#include "workload_base.h"
#include "cuda_utils.h"
#include "cuda_kernel_introspection.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu_mgr {

namespace {

constexpr unsigned int kReductionBlockSize = 256;
constexpr std::size_t kReductionMaxBlocks = 1024;

/**
 * @brief Stage 1 parallel sum reduction kernel (grid-stride + shared-memory tree).
 *        Supports arbitrary non-power-of-two input sizes without out-of-bounds access.
 */
__global__ void reduce_sum_stage1_kernel(
    const float* __restrict__ input,
    double* __restrict__ block_partials,
    std::size_t num_elements) {
    __shared__ double sdata[kReductionBlockSize];

    const unsigned int tid = threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);

    double local_sum = 0.0;
    for (std::size_t idx =
             static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
             static_cast<std::size_t>(tid);
         idx < num_elements;
         idx += stride) {
        local_sum += static_cast<double>(input[idx]);
    }

    sdata[tid] = local_sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_partials[blockIdx.x] = sdata[0];
    }
}

/**
 * @brief Stage 2 single-block reduction kernel over block partial sums.
 */
__global__ void reduce_sum_stage2_kernel(
    const double* __restrict__ block_partials,
    double* __restrict__ final_output,
    std::size_t num_partials) {
    __shared__ double sdata[kReductionBlockSize];

    const unsigned int tid = threadIdx.x;
    double local_sum = 0.0;
    for (std::size_t idx = tid; idx < num_partials; idx += blockDim.x) {
        local_sum += block_partials[idx];
    }

    sdata[tid] = local_sum;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *final_output = sdata[0];
    }
}

class ParallelReductionWorkload final : public WorkloadBase {
public:
    explicit ParallelReductionWorkload(const ParallelReductionConfig& cfg)
        : cfg_(cfg) {
        if (cfg_.num_elements == 0) {
            throw std::invalid_argument("Parallel reduction num_elements must be > 0.");
        }
        if (cfg_.num_elements > (std::numeric_limits<std::size_t>::max)() / sizeof(float)) {
            throw std::overflow_error("Parallel reduction memory size overflow.");
        }
        const std::size_t blocks =
            (cfg_.num_elements + kReductionBlockSize - 1U) / kReductionBlockSize;
        stage1_blocks_ = (std::min)(blocks, kReductionMaxBlocks);

        if (!cfg_.external_input.empty()) {
            validate_external_float_buffer(
                cfg_.external_input, cfg_.num_elements, "ParallelReduction external_input");
        }
    }

    ~ParallelReductionWorkload() override { release_device(); }

    std::string id() const override { return cfg_.id; }
    WorkloadType type() const override { return WorkloadType::ParallelReduction; }

    std::string dimensions_description() const override {
        std::ostringstream oss;
        oss << cfg_.num_elements << " elements";
        return oss.str();
    }

    std::size_t estimated_vram_bytes() const override {
        return cfg_.num_elements * sizeof(float) + (stage1_blocks_ + 1U) * sizeof(double);
    }

    bool export_output_binary(const std::string& path) const override {
        if (!has_gpu_output_) {
            return false;
        }
        return write_binary_buffer(path, &h_output_gpu_, sizeof(double));
    }

protected:
    void prepare_host_data() override {
        has_gpu_output_ = false;
        if (!cfg_.external_input.empty()) {
            h_input_ = cfg_.external_input;
            h_output_gpu_ = 0.0;
            return;
        }

        h_input_.resize(cfg_.num_elements);
        for (std::size_t i = 0; i < cfg_.num_elements; ++i) {
            h_input_[i] = static_cast<float>(static_cast<int>(i % 41) - 15) * 0.0625f + 0.1f;
        }
        h_output_gpu_ = 0.0;
    }

    void allocate_device() override {
        CUDA_CHECK(cudaMalloc(&d_input_, cfg_.num_elements * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_partials_, stage1_blocks_ * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_output_, sizeof(double)));
    }

    void copy_h2d(cudaStream_t stream) override {
        CUDA_CHECK(cudaMemcpyAsync(
            d_input_, h_input_.data(), cfg_.num_elements * sizeof(float), cudaMemcpyHostToDevice, stream));
    }

    void launch_kernel(cudaStream_t stream) override {
        reduce_sum_stage1_kernel<<<
            static_cast<unsigned int>(stage1_blocks_), kReductionBlockSize, 0, stream>>>(
            d_input_, d_partials_, cfg_.num_elements);
        CUDA_CHECK_LAST_KERNEL();
        reduce_sum_stage2_kernel<<<1, kReductionBlockSize, 0, stream>>>(
            d_partials_, d_output_, stage1_blocks_);
    }

    void copy_d2h(cudaStream_t stream) override {
        CUDA_CHECK(cudaMemcpyAsync(&h_output_gpu_, d_output_, sizeof(double), cudaMemcpyDeviceToHost, stream));
        has_gpu_output_ = true;
    }

    void release_device() noexcept override {
        if (d_input_ != nullptr) {
            cudaFree(d_input_);
            d_input_ = nullptr;
        }
        if (d_partials_ != nullptr) {
            cudaFree(d_partials_);
            d_partials_ = nullptr;
        }
        if (d_output_ != nullptr) {
            cudaFree(d_output_);
            d_output_ = nullptr;
        }
    }

    ValidationMetrics validate_against_cpu() override {
        double cpu_sum = 0.0;
        for (std::size_t i = 0; i < cfg_.num_elements; ++i) {
            cpu_sum += static_cast<double>(h_input_[i]);
        }

        ValidationMetrics metrics;
        if (!std::isfinite(h_output_gpu_) || !std::isfinite(cpu_sum)) {
            metrics.passed = false;
            return metrics;
        }

        const double abs_err = std::abs(h_output_gpu_ - cpu_sum);
        const double rel_err = abs_err / (std::max)(1.0, std::abs(cpu_sum));
        const double tol = (std::max)(1e-6, std::abs(cpu_sum) * 1e-9);

        metrics.max_abs_error = abs_err;
        metrics.max_rel_error = rel_err;
        metrics.passed = (abs_err <= tol);
        return metrics;
    }

    KernelResourceProfile query_kernel_resources(int device_index) const override {
        const double flops = static_cast<double>(cfg_.num_elements);
        const double bytes = static_cast<double>(estimated_vram_bytes());
        return query_cuda_kernel_resources(
            reduce_sum_stage1_kernel,
            static_cast<int>(kReductionBlockSize),
            static_cast<unsigned int>(stage1_blocks_),
            0,
            device_index,
            flops,
            bytes);
    }

private:
    ParallelReductionConfig cfg_;
    std::size_t stage1_blocks_ = 1;

    std::vector<float> h_input_;
    double h_output_gpu_ = 0.0;
    bool has_gpu_output_ = false;

    float* d_input_ = nullptr;
    double* d_partials_ = nullptr;
    double* d_output_ = nullptr;
};

}  // namespace

std::unique_ptr<IWorkload> create_parallel_reduction_workload(const ParallelReductionConfig& cfg) {
    return std::make_unique<ParallelReductionWorkload>(cfg);
}

}  // namespace gpu_mgr
