#include "workload.h"
#include "workload_base.h"
#include "cuda_utils.h"
#include "cuda_kernel_introspection.cuh"
#include "validation_utils.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu_mgr {

namespace {

constexpr std::size_t kVecAddBlockSize = 256;
constexpr std::size_t kVecAddMaxBlocks = 65535;

/**
 * @brief Grid-stride parallel vector addition kernel: C[i] = A[i] + B[i].
 */
__global__ void vector_add_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    std::size_t num_elements) {
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
    for (std::size_t idx =
             static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
             static_cast<std::size_t>(threadIdx.x);
         idx < num_elements;
         idx += stride) {
        c[idx] = a[idx] + b[idx];
    }
}

class VectorAdditionWorkload final : public WorkloadBase {
public:
    explicit VectorAdditionWorkload(const VectorAdditionConfig& cfg)
        : cfg_(cfg) {
        if (cfg_.num_elements == 0) {
            throw std::invalid_argument("Vector addition num_elements must be > 0.");
        }
        if (cfg_.num_elements > (std::numeric_limits<std::size_t>::max)() / (3U * sizeof(float))) {
            throw std::overflow_error("Vector addition memory size overflow.");
        }

        const bool has_a = !cfg_.external_a.empty();
        const bool has_b = !cfg_.external_b.empty();
        if (has_a != has_b) {
            throw std::invalid_argument(
                "VectorAddition external_a and external_b must both be provided.");
        }
        if (has_a) {
            validate_external_float_buffer(cfg_.external_a, cfg_.num_elements, "VectorAddition external_a");
            validate_external_float_buffer(cfg_.external_b, cfg_.num_elements, "VectorAddition external_b");
        }
    }

    ~VectorAdditionWorkload() override { release_device(); }

    std::string id() const override { return cfg_.id; }
    WorkloadType type() const override { return WorkloadType::VectorAddition; }

    std::string dimensions_description() const override {
        std::ostringstream oss;
        oss << cfg_.num_elements << " elements";
        return oss.str();
    }

    std::size_t estimated_vram_bytes() const override {
        return cfg_.num_elements * 3U * sizeof(float);
    }

    bool export_output_binary(const std::string& path) const override {
        if (!has_gpu_output_ || h_c_gpu_.empty()) {
            return false;
        }
        return write_binary_buffer(path, h_c_gpu_.data(), h_c_gpu_.size() * sizeof(float));
    }

protected:
    void prepare_host_data() override {
        has_gpu_output_ = false;
        if (!cfg_.external_a.empty()) {
            h_a_ = cfg_.external_a;
            h_b_ = cfg_.external_b;
            h_c_gpu_.assign(cfg_.num_elements, 0.0f);
            return;
        }

        h_a_.resize(cfg_.num_elements);
        h_b_.resize(cfg_.num_elements);
        h_c_gpu_.assign(cfg_.num_elements, 0.0f);

        for (std::size_t i = 0; i < cfg_.num_elements; ++i) {
            h_a_[i] = static_cast<float>(i % 1009) * 0.25f - 100.0f;
            h_b_[i] = static_cast<float>((i * 3) % 997) * 0.125f + 25.0f;
        }
    }

    void allocate_device() override {
        const std::size_t bytes = cfg_.num_elements * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_a_, bytes));
        CUDA_CHECK(cudaMalloc(&d_b_, bytes));
        CUDA_CHECK(cudaMalloc(&d_c_, bytes));
    }

    void copy_h2d(cudaStream_t stream) override {
        const std::size_t bytes = cfg_.num_elements * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(d_a_, h_a_.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_b_, h_b_.data(), bytes, cudaMemcpyHostToDevice, stream));
    }

    void launch_kernel(cudaStream_t stream) override {
        const std::size_t needed_blocks =
            (cfg_.num_elements + kVecAddBlockSize - 1U) / kVecAddBlockSize;
        const unsigned int grid_size =
            static_cast<unsigned int>((std::min)(needed_blocks, kVecAddMaxBlocks));
        vector_add_kernel<<<grid_size, static_cast<unsigned int>(kVecAddBlockSize), 0, stream>>>(
            d_a_, d_b_, d_c_, cfg_.num_elements);
    }

    void copy_d2h(cudaStream_t stream) override {
        const std::size_t bytes = cfg_.num_elements * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(h_c_gpu_.data(), d_c_, bytes, cudaMemcpyDeviceToHost, stream));
        has_gpu_output_ = true;
    }

    void release_device() noexcept override {
        if (d_a_ != nullptr) {
            cudaFree(d_a_);
            d_a_ = nullptr;
        }
        if (d_b_ != nullptr) {
            cudaFree(d_b_);
            d_b_ = nullptr;
        }
        if (d_c_ != nullptr) {
            cudaFree(d_c_);
            d_c_ = nullptr;
        }
    }

    ValidationMetrics validate_against_cpu() override {
        std::vector<float> h_c_cpu(cfg_.num_elements, 0.0f);
        for (std::size_t i = 0; i < cfg_.num_elements; ++i) {
            h_c_cpu[i] = h_a_[i] + h_b_[i];
        }
        return compare_float_buffers(h_c_gpu_, h_c_cpu, 1e-6, 1e-6);
    }

    KernelResourceProfile query_kernel_resources(int device_index) const override {
        const std::size_t needed_blocks =
            (cfg_.num_elements + kVecAddBlockSize - 1U) / kVecAddBlockSize;
        const unsigned int grid_size =
            static_cast<unsigned int>((std::min)(needed_blocks, kVecAddMaxBlocks));
        const double flops = static_cast<double>(cfg_.num_elements);
        const double bytes = static_cast<double>(estimated_vram_bytes());
        return query_cuda_kernel_resources(
            vector_add_kernel,
            static_cast<int>(kVecAddBlockSize),
            grid_size,
            0,
            device_index,
            flops,
            bytes);
    }

private:
    VectorAdditionConfig cfg_;
    std::vector<float> h_a_;
    std::vector<float> h_b_;
    std::vector<float> h_c_gpu_;
    bool has_gpu_output_ = false;

    float* d_a_ = nullptr;
    float* d_b_ = nullptr;
    float* d_c_ = nullptr;
};

}  // namespace

std::unique_ptr<IWorkload> create_vector_addition_workload(const VectorAdditionConfig& cfg) {
    return std::make_unique<VectorAdditionWorkload>(cfg);
}

}  // namespace gpu_mgr
