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

constexpr int kMatMulTileSize = 16;

/**
 * @brief Shared-memory tiled SGEMM kernel: C(M x N) = A(M x K) * B(K x N).
 *        Zero-pads out-of-bounds tile elements to support arbitrary matrix dimensions.
 */
__global__ void matrix_multiply_tiled_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int k,
    int n) {
    __shared__ float tile_a[kMatMulTileSize][kMatMulTileSize];
    __shared__ float tile_b[kMatMulTileSize][kMatMulTileSize];

    const int row = static_cast<int>(blockIdx.y) * kMatMulTileSize + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kMatMulTileSize + static_cast<int>(threadIdx.x);

    float acc = 0.0f;
    const int num_tiles = (k + kMatMulTileSize - 1) / kMatMulTileSize;

    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * kMatMulTileSize + static_cast<int>(threadIdx.x);
        const int b_row = t * kMatMulTileSize + static_cast<int>(threadIdx.y);

        if (row < m && a_col < k) {
            tile_a[threadIdx.y][threadIdx.x] =
                a[static_cast<std::size_t>(row) * static_cast<std::size_t>(k) + static_cast<std::size_t>(a_col)];
        } else {
            tile_a[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (b_row < k && col < n) {
            tile_b[threadIdx.y][threadIdx.x] =
                b[static_cast<std::size_t>(b_row) * static_cast<std::size_t>(n) + static_cast<std::size_t>(col)];
        } else {
            tile_b[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        for (int i = 0; i < kMatMulTileSize; ++i) {
            acc += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        c[static_cast<std::size_t>(row) * static_cast<std::size_t>(n) + static_cast<std::size_t>(col)] = acc;
    }
}

std::size_t checked_mul_size(int a, int b) {
    const std::size_t ua = static_cast<std::size_t>(a);
    const std::size_t ub = static_cast<std::size_t>(b);
    if (ua > 0 && ub > (std::numeric_limits<std::size_t>::max)() / ua) {
        throw std::overflow_error("Matrix element count overflow.");
    }
    return ua * ub;
}

class MatrixMultiplicationWorkload final : public WorkloadBase {
public:
    explicit MatrixMultiplicationWorkload(const MatrixMultiplicationConfig& cfg)
        : cfg_(cfg) {
        if (cfg_.m <= 0 || cfg_.k <= 0 || cfg_.n <= 0) {
            throw std::invalid_argument("Matrix dimensions M, K, and N must all be > 0.");
        }
        elems_a_ = checked_mul_size(cfg_.m, cfg_.k);
        elems_b_ = checked_mul_size(cfg_.k, cfg_.n);
        elems_c_ = checked_mul_size(cfg_.m, cfg_.n);

        const bool has_a = !cfg_.external_a.empty();
        const bool has_b = !cfg_.external_b.empty();
        if (has_a != has_b) {
            throw std::invalid_argument(
                "MatrixMultiplication external_a and external_b must both be provided.");
        }
        if (has_a) {
            validate_external_float_buffer(cfg_.external_a, elems_a_, "MatrixMultiplication external_a");
            validate_external_float_buffer(cfg_.external_b, elems_b_, "MatrixMultiplication external_b");
        }
    }

    ~MatrixMultiplicationWorkload() override { release_device(); }

    std::string id() const override { return cfg_.id; }
    WorkloadType type() const override { return WorkloadType::MatrixMultiplication; }

    std::string dimensions_description() const override {
        std::ostringstream oss;
        oss << cfg_.m << "x" << cfg_.k << " * " << cfg_.k << "x" << cfg_.n;
        return oss.str();
    }

    std::size_t estimated_vram_bytes() const override {
        return (elems_a_ + elems_b_ + elems_c_) * sizeof(float);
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
            h_c_gpu_.assign(elems_c_, 0.0f);
            return;
        }

        h_a_.resize(elems_a_);
        h_b_.resize(elems_b_);
        h_c_gpu_.assign(elems_c_, 0.0f);

        for (std::size_t i = 0; i < elems_a_; ++i) {
            h_a_[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.125f;
        }
        for (std::size_t i = 0; i < elems_b_; ++i) {
            h_b_[i] = static_cast<float>(static_cast<int>((i * 7) % 17) - 8) * 0.125f;
        }
    }

    void allocate_device() override {
        CUDA_CHECK(cudaMalloc(&d_a_, elems_a_ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b_, elems_b_ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_c_, elems_c_ * sizeof(float)));
    }

    void copy_h2d(cudaStream_t stream) override {
        CUDA_CHECK(cudaMemcpyAsync(d_a_, h_a_.data(), elems_a_ * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_b_, h_b_.data(), elems_b_ * sizeof(float), cudaMemcpyHostToDevice, stream));
    }

    void launch_kernel(cudaStream_t stream) override {
        const dim3 block(kMatMulTileSize, kMatMulTileSize);
        const dim3 grid(
            static_cast<unsigned int>((cfg_.n + kMatMulTileSize - 1) / kMatMulTileSize),
            static_cast<unsigned int>((cfg_.m + kMatMulTileSize - 1) / kMatMulTileSize));
        matrix_multiply_tiled_kernel<<<grid, block, 0, stream>>>(d_a_, d_b_, d_c_, cfg_.m, cfg_.k, cfg_.n);
    }

    void copy_d2h(cudaStream_t stream) override {
        CUDA_CHECK(cudaMemcpyAsync(h_c_gpu_.data(), d_c_, elems_c_ * sizeof(float), cudaMemcpyDeviceToHost, stream));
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
        std::vector<float> h_c_cpu(elems_c_, 0.0f);
        const std::size_t m = static_cast<std::size_t>(cfg_.m);
        const std::size_t k = static_cast<std::size_t>(cfg_.k);
        const std::size_t n = static_cast<std::size_t>(cfg_.n);

        for (std::size_t row = 0; row < m; ++row) {
            for (std::size_t inner = 0; inner < k; ++inner) {
                const float a_val = h_a_[row * k + inner];
                for (std::size_t col = 0; col < n; ++col) {
                    h_c_cpu[row * n + col] += a_val * h_b_[inner * n + col];
                }
            }
        }

        const double abs_tol = std::max(1e-3, static_cast<double>(cfg_.k) * 1e-4);
        return compare_float_buffers(h_c_gpu_, h_c_cpu, abs_tol, 1e-4);
    }

    KernelResourceProfile query_kernel_resources(int device_index) const override {
        const unsigned int grid_x = static_cast<unsigned int>((cfg_.n + kMatMulTileSize - 1) / kMatMulTileSize);
        const unsigned int grid_y = static_cast<unsigned int>((cfg_.m + kMatMulTileSize - 1) / kMatMulTileSize);
        const double flops = 2.0 * static_cast<double>(cfg_.m) * static_cast<double>(cfg_.k) *
                             static_cast<double>(cfg_.n);
        const double bytes = static_cast<double>(estimated_vram_bytes());
        return query_cuda_kernel_resources(
            matrix_multiply_tiled_kernel,
            kMatMulTileSize * kMatMulTileSize,
            grid_x * grid_y,
            0,
            device_index,
            flops,
            bytes);
    }

private:
    MatrixMultiplicationConfig cfg_;
    std::size_t elems_a_ = 0;
    std::size_t elems_b_ = 0;
    std::size_t elems_c_ = 0;

    std::vector<float> h_a_;
    std::vector<float> h_b_;
    std::vector<float> h_c_gpu_;
    bool has_gpu_output_ = false;

    float* d_a_ = nullptr;
    float* d_b_ = nullptr;
    float* d_c_ = nullptr;
};

}  // namespace

std::unique_ptr<IWorkload> create_matrix_multiplication_workload(const MatrixMultiplicationConfig& cfg) {
    return std::make_unique<MatrixMultiplicationWorkload>(cfg);
}

}  // namespace gpu_mgr
