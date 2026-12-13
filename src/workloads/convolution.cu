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

/**
 * @brief 2D spatial convolution kernel with zero-padded boundary handling:
 *        O[r, c] = sum_{kr, kc} I_padded[r + kr - kh/2, c + kc - kw/2] * F[kr, kc].
 */
__global__ void conv2d_zero_pad_kernel(
    const float* __restrict__ input,
    const float* __restrict__ filter,
    float* __restrict__ output,
    int height,
    int width,
    int kernel_h,
    int kernel_w) {
    const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y);
    if (row >= height || col >= width) {
        return;
    }

    const int pad_h = kernel_h / 2;
    const int pad_w = kernel_w / 2;
    float acc = 0.0f;

    for (int kr = 0; kr < kernel_h; ++kr) {
        const int in_r = row + kr - pad_h;
        if (in_r >= 0 && in_r < height) {
            const std::size_t in_row_offset = static_cast<std::size_t>(in_r) * static_cast<std::size_t>(width);
            const std::size_t f_row_offset = static_cast<std::size_t>(kr) * static_cast<std::size_t>(kernel_w);
            for (int kc = 0; kc < kernel_w; ++kc) {
                const int in_c = col + kc - pad_w;
                if (in_c >= 0 && in_c < width) {
                    acc += input[in_row_offset + static_cast<std::size_t>(in_c)] *
                           filter[f_row_offset + static_cast<std::size_t>(kc)];
                }
            }
        }
    }

    output[static_cast<std::size_t>(row) * static_cast<std::size_t>(width) + static_cast<std::size_t>(col)] = acc;
}

std::size_t checked_mul_2d(int h, int w) {
    const std::size_t uh = static_cast<std::size_t>(h);
    const std::size_t uw = static_cast<std::size_t>(w);
    if (uh > 0 && uw > (std::numeric_limits<std::size_t>::max)() / uh) {
        throw std::overflow_error("2D buffer element count overflow.");
    }
    return uh * uw;
}

class Convolution2DWorkload final : public WorkloadBase {
public:
    explicit Convolution2DWorkload(const Convolution2DConfig& cfg)
        : cfg_(cfg) {
        if (cfg_.height <= 0 || cfg_.width <= 0) {
            throw std::invalid_argument("Convolution input height and width must be > 0.");
        }
        if (cfg_.kernel_height <= 0 || cfg_.kernel_width <= 0) {
            throw std::invalid_argument("Convolution filter dimensions must be > 0.");
        }
        image_elems_ = checked_mul_2d(cfg_.height, cfg_.width);
        filter_elems_ = checked_mul_2d(cfg_.kernel_height, cfg_.kernel_width);

        const bool has_in = !cfg_.external_input.empty();
        const bool has_flt = !cfg_.external_filter.empty();
        if (has_in != has_flt) {
            throw std::invalid_argument(
                "Convolution2D external_input and external_filter must both be provided.");
        }
        if (has_in) {
            validate_external_float_buffer(
                cfg_.external_input, image_elems_, "Convolution2D external_input");
            validate_external_float_buffer(
                cfg_.external_filter, filter_elems_, "Convolution2D external_filter");
        }
    }

    ~Convolution2DWorkload() override { release_device(); }

    std::string id() const override { return cfg_.id; }
    WorkloadType type() const override { return WorkloadType::Convolution2D; }

    std::string dimensions_description() const override {
        std::ostringstream oss;
        oss << cfg_.height << "x" << cfg_.width << " * " << cfg_.kernel_height << "x" << cfg_.kernel_width;
        return oss.str();
    }

    std::size_t estimated_vram_bytes() const override {
        return (image_elems_ * 2 + filter_elems_) * sizeof(float);
    }

    bool export_output_binary(const std::string& path) const override {
        if (!has_gpu_output_ || h_output_gpu_.empty()) {
            return false;
        }
        return write_binary_buffer(path, h_output_gpu_.data(), h_output_gpu_.size() * sizeof(float));
    }

protected:
    void prepare_host_data() override {
        has_gpu_output_ = false;
        if (!cfg_.external_input.empty()) {
            h_input_ = cfg_.external_input;
            h_filter_ = cfg_.external_filter;
            h_output_gpu_.assign(image_elems_, 0.0f);
            return;
        }

        h_input_.resize(image_elems_);
        h_filter_.resize(filter_elems_);
        h_output_gpu_.assign(image_elems_, 0.0f);

        for (std::size_t i = 0; i < image_elems_; ++i) {
            h_input_[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.1f;
        }
        const float norm = 1.0f / static_cast<float>(filter_elems_);
        for (std::size_t i = 0; i < filter_elems_; ++i) {
            h_filter_[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * norm + norm;
        }
    }

    void allocate_device() override {
        CUDA_CHECK(cudaMalloc(&d_input_, image_elems_ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_filter_, filter_elems_ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output_, image_elems_ * sizeof(float)));
    }

    void copy_h2d(cudaStream_t stream) override {
        CUDA_CHECK(cudaMemcpyAsync(
            d_input_, h_input_.data(), image_elems_ * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            d_filter_, h_filter_.data(), filter_elems_ * sizeof(float), cudaMemcpyHostToDevice, stream));
    }

    void launch_kernel(cudaStream_t stream) override {
        constexpr int kBlockDim = 16;
        const dim3 block(kBlockDim, kBlockDim);
        const dim3 grid(
            static_cast<unsigned int>((cfg_.width + kBlockDim - 1) / kBlockDim),
            static_cast<unsigned int>((cfg_.height + kBlockDim - 1) / kBlockDim));
        conv2d_zero_pad_kernel<<<grid, block, 0, stream>>>(
            d_input_, d_filter_, d_output_, cfg_.height, cfg_.width, cfg_.kernel_height, cfg_.kernel_width);
    }

    void copy_d2h(cudaStream_t stream) override {
        CUDA_CHECK(cudaMemcpyAsync(
            h_output_gpu_.data(), d_output_, image_elems_ * sizeof(float), cudaMemcpyDeviceToHost, stream));
        has_gpu_output_ = true;
    }

    void release_device() noexcept override {
        if (d_input_ != nullptr) {
            cudaFree(d_input_);
            d_input_ = nullptr;
        }
        if (d_filter_ != nullptr) {
            cudaFree(d_filter_);
            d_filter_ = nullptr;
        }
        if (d_output_ != nullptr) {
            cudaFree(d_output_);
            d_output_ = nullptr;
        }
    }

    ValidationMetrics validate_against_cpu() override {
        std::vector<float> h_output_cpu(image_elems_, 0.0f);
        const int pad_h = cfg_.kernel_height / 2;
        const int pad_w = cfg_.kernel_width / 2;

        for (int row = 0; row < cfg_.height; ++row) {
            for (int col = 0; col < cfg_.width; ++col) {
                float acc = 0.0f;
                for (int kr = 0; kr < cfg_.kernel_height; ++kr) {
                    const int in_r = row + kr - pad_h;
                    if (in_r >= 0 && in_r < cfg_.height) {
                        const std::size_t in_row_off =
                            static_cast<std::size_t>(in_r) * static_cast<std::size_t>(cfg_.width);
                        const std::size_t f_row_off =
                            static_cast<std::size_t>(kr) * static_cast<std::size_t>(cfg_.kernel_width);
                        for (int kc = 0; kc < cfg_.kernel_width; ++kc) {
                            const int in_c = col + kc - pad_w;
                            if (in_c >= 0 && in_c < cfg_.width) {
                                acc += h_input_[in_row_off + static_cast<std::size_t>(in_c)] *
                                       h_filter_[f_row_off + static_cast<std::size_t>(kc)];
                            }
                        }
                    }
                }
                h_output_cpu[static_cast<std::size_t>(row) * static_cast<std::size_t>(cfg_.width) +
                             static_cast<std::size_t>(col)] = acc;
            }
        }

        const double abs_tol = std::max(1e-4, static_cast<double>(filter_elems_) * 1e-5);
        return compare_float_buffers(h_output_gpu_, h_output_cpu, abs_tol, 1e-4);
    }

    KernelResourceProfile query_kernel_resources(int device_index) const override {
        constexpr int kBlockDim = 16;
        const unsigned int grid_x = static_cast<unsigned int>((cfg_.width + kBlockDim - 1) / kBlockDim);
        const unsigned int grid_y = static_cast<unsigned int>((cfg_.height + kBlockDim - 1) / kBlockDim);
        const double flops = 2.0 * static_cast<double>(image_elems_) * static_cast<double>(filter_elems_);
        const double bytes = static_cast<double>(estimated_vram_bytes());
        return query_cuda_kernel_resources(
            conv2d_zero_pad_kernel,
            kBlockDim * kBlockDim,
            grid_x * grid_y,
            0,
            device_index,
            flops,
            bytes);
    }

private:
    Convolution2DConfig cfg_;
    std::size_t image_elems_ = 0;
    std::size_t filter_elems_ = 0;

    std::vector<float> h_input_;
    std::vector<float> h_filter_;
    std::vector<float> h_output_gpu_;
    bool has_gpu_output_ = false;

    float* d_input_ = nullptr;
    float* d_filter_ = nullptr;
    float* d_output_ = nullptr;
};

}  // namespace

std::unique_ptr<IWorkload> create_convolution_2d_workload(const Convolution2DConfig& cfg) {
    return std::make_unique<Convolution2DWorkload>(cfg);
}

}  // namespace gpu_mgr
