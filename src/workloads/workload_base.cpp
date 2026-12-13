#include "workload_base.h"

#include "cuda_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu_mgr {

namespace {

struct ScopedCudaEvent {
    cudaEvent_t event = nullptr;
    ScopedCudaEvent() { CUDA_CHECK(cudaEventCreate(&event)); }
    ~ScopedCudaEvent() {
        if (event != nullptr) {
            cudaEventDestroy(event);
            event = nullptr;
        }
    }
    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
};

class ScopedDeviceGuard {
public:
    explicit ScopedDeviceGuard(std::function<void()> release_fn)
        : release_fn_(std::move(release_fn)) {}
    ~ScopedDeviceGuard() {
        if (active_ && release_fn_) {
            release_fn_();
        }
    }
    void dismiss() noexcept { active_ = false; }

private:
    std::function<void()> release_fn_;
    bool active_ = true;
};

double elapsed_ms(
    const std::chrono::steady_clock::time_point& start,
    const std::chrono::steady_clock::time_point& stop) {
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

double compute_sample_stddev(const std::vector<double>& values, double mean) {
    if (values.size() < 2) {
        return 0.0;
    }
    double sum_sq = 0.0;
    for (double v : values) {
        const double diff = v - mean;
        sum_sq += diff * diff;
    }
    return std::sqrt(sum_sq / static_cast<double>(values.size() - 1));
}

}  // namespace

void validate_external_float_buffer(
    const std::vector<float>& buffer,
    std::size_t expected_elements,
    const std::string& label) {
    if (buffer.size() != expected_elements) {
        std::ostringstream oss;
        oss << label << " size mismatch: expected " << expected_elements
            << " elements, got " << buffer.size() << ".";
        throw std::invalid_argument(oss.str());
    }
    for (std::size_t i = 0; i < buffer.size(); ++i) {
        if (!std::isfinite(buffer[i])) {
            std::ostringstream oss;
            oss << label << " contains non-finite value (NaN or Inf) at index " << i << ".";
            throw std::invalid_argument(oss.str());
        }
    }
}

std::vector<float> load_float32_binary(
    const std::string& file_path,
    std::size_t expected_elements,
    const std::string& label) {
    if (file_path.empty()) {
        throw std::invalid_argument(label + " binary file path cannot be empty.");
    }
    if (expected_elements > (std::numeric_limits<std::size_t>::max)() / sizeof(float)) {
        throw std::overflow_error(label + " expected binary byte count overflow.");
    }

    std::ifstream in(file_path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open " + label + " binary file: " + file_path);
    }

    const std::ifstream::pos_type end_pos = in.tellg();
    if (end_pos < 0) {
        throw std::runtime_error("Failed to determine byte size of " + label + " binary file: " + file_path);
    }
    const std::size_t file_bytes = static_cast<std::size_t>(end_pos);
    const std::size_t expected_bytes = expected_elements * sizeof(float);
    if (file_bytes != expected_bytes) {
        std::ostringstream oss;
        oss << label << " binary size mismatch in '" << file_path << "': expected "
            << expected_bytes << " bytes (" << expected_elements << " float32s), got "
            << file_bytes << " bytes.";
        throw std::invalid_argument(oss.str());
    }

    in.seekg(0, std::ios::beg);
    std::vector<float> data(expected_elements);
    if (expected_bytes > 0) {
        in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(expected_bytes));
        if (!in) {
            throw std::runtime_error("Failed while reading " + label + " binary file: " + file_path);
        }
    }
    validate_external_float_buffer(data, expected_elements, label);
    return data;
}

bool write_binary_buffer(
    const std::string& file_path,
    const void* data,
    std::size_t byte_count) {
    if (file_path.empty() || data == nullptr || byte_count == 0) {
        return false;
    }
    const std::filesystem::path p(file_path);
    if (!p.parent_path().empty()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(file_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(byte_count));
    return static_cast<bool>(out);
}

std::string workload_type_to_string(WorkloadType type) {
    switch (type) {
        case WorkloadType::MatrixMultiplication:
            return "matmul";
        case WorkloadType::Convolution2D:
            return "conv2d";
        case WorkloadType::VectorAddition:
            return "vecadd";
        case WorkloadType::ParallelReduction:
            return "reduction";
    }
    return "unknown";
}

WorkloadType parse_workload_type(const std::string& name) {
    if (name == "matmul" || name == "matrix_multiplication") {
        return WorkloadType::MatrixMultiplication;
    }
    if (name == "conv2d" || name == "convolution") {
        return WorkloadType::Convolution2D;
    }
    if (name == "vecadd" || name == "vector_addition") {
        return WorkloadType::VectorAddition;
    }
    if (name == "reduction" || name == "parallel_reduction") {
        return WorkloadType::ParallelReduction;
    }
    throw std::invalid_argument("Unknown workload type: " + name);
}

WorkloadExecutionResult WorkloadBase::run_benchmark(const WorkloadRunConfig& config) {
    if (config.warmup_runs < 0) {
        throw std::invalid_argument("warmup_runs must be >= 0.");
    }
    if (config.repetitions < 1) {
        throw std::invalid_argument("repetitions must be >= 1.");
    }

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (config.device_index < 0 || config.device_index >= device_count) {
        throw std::invalid_argument("CUDA device index out of range.");
    }

    CUDA_CHECK(cudaSetDevice(config.device_index));
    // Ensure CUDA context is initialized before checking free VRAM.
    CUDA_CHECK(cudaFree(nullptr));

    const std::size_t required_vram = estimated_vram_bytes();
    std::size_t free_vram = 0;
    std::size_t total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    if (required_vram > free_vram) {
        std::ostringstream oss;
        oss << "Insufficient GPU VRAM for workload '" << id() << "': required "
            << required_vram << " bytes, available " << free_vram << " bytes.";
        throw std::runtime_error(oss.str());
    }

    prepare_host_data();

    std::size_t peak_vram_used_bytes =
        (total_vram >= free_vram) ? ((total_vram - free_vram) + required_vram) : required_vram;

    // Warm-up executions (untimed) to stabilize driver, caches, and clock state.
    for (int w = 0; w < config.warmup_runs; ++w) {
        ScopedDeviceGuard guard([this]() { release_device(); });
        allocate_device();
        if (w == config.warmup_runs - 1) {
            std::size_t live_free = 0;
            std::size_t live_total = 0;
            if (cudaMemGetInfo(&live_free, &live_total) == cudaSuccess && live_total >= live_free) {
                peak_vram_used_bytes = live_total - live_free;
            }
        }
        copy_h2d(config.stream);
        launch_kernel(config.stream);
        CUDA_CHECK_LAST_KERNEL();
        copy_d2h(config.stream);
        CUDA_CHECK(cudaStreamSynchronize(config.stream));
        release_device();
        guard.dismiss();
    }

    ScopedCudaEvent h2d_start;
    ScopedCudaEvent h2d_stop;
    ScopedCudaEvent kernel_start;
    ScopedCudaEvent kernel_stop;
    ScopedCudaEvent d2h_start;
    ScopedCudaEvent d2h_stop;

    std::vector<double> alloc_samples;
    std::vector<double> h2d_samples;
    std::vector<double> kernel_samples;
    std::vector<double> d2h_samples;
    std::vector<double> free_samples;
    std::vector<double> e2e_samples;

    alloc_samples.reserve(static_cast<std::size_t>(config.repetitions));
    h2d_samples.reserve(static_cast<std::size_t>(config.repetitions));
    kernel_samples.reserve(static_cast<std::size_t>(config.repetitions));
    d2h_samples.reserve(static_cast<std::size_t>(config.repetitions));
    free_samples.reserve(static_cast<std::size_t>(config.repetitions));
    e2e_samples.reserve(static_cast<std::size_t>(config.repetitions));

    for (int rep = 0; rep < config.repetitions; ++rep) {
        ScopedDeviceGuard guard([this]() { release_device(); });

        const auto e2e_begin = std::chrono::steady_clock::now();

        const auto alloc_begin = std::chrono::steady_clock::now();
        allocate_device();
        const auto alloc_end = std::chrono::steady_clock::now();

        CUDA_CHECK(cudaEventRecord(h2d_start.event, config.stream));
        copy_h2d(config.stream);
        CUDA_CHECK(cudaEventRecord(h2d_stop.event, config.stream));

        CUDA_CHECK(cudaEventRecord(kernel_start.event, config.stream));
        launch_kernel(config.stream);
        CUDA_CHECK_LAST_KERNEL();
        CUDA_CHECK(cudaEventRecord(kernel_stop.event, config.stream));

        CUDA_CHECK(cudaEventRecord(d2h_start.event, config.stream));
        copy_d2h(config.stream);
        CUDA_CHECK(cudaEventRecord(d2h_stop.event, config.stream));

        CUDA_CHECK(cudaStreamSynchronize(config.stream));

        float h2d_ms = 0.0f;
        float kernel_ms = 0.0f;
        float d2h_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start.event, h2d_stop.event));
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, kernel_start.event, kernel_stop.event));
        CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start.event, d2h_stop.event));

        const auto free_begin = std::chrono::steady_clock::now();
        release_device();
        guard.dismiss();
        const auto free_end = std::chrono::steady_clock::now();

        const auto e2e_end = std::chrono::steady_clock::now();

        alloc_samples.push_back(elapsed_ms(alloc_begin, alloc_end));
        h2d_samples.push_back(static_cast<double>(h2d_ms));
        kernel_samples.push_back(static_cast<double>(kernel_ms));
        d2h_samples.push_back(static_cast<double>(d2h_ms));
        free_samples.push_back(elapsed_ms(free_begin, free_end));
        e2e_samples.push_back(elapsed_ms(e2e_begin, e2e_end));
    }

    auto mean_of = [](const std::vector<double>& v) {
        double sum = 0.0;
        for (double x : v) {
            sum += x;
        }
        return sum / static_cast<double>(v.size());
    };

    WorkloadExecutionResult result;
    result.workload_id = id();
    result.type = type();
    result.dimensions_summary = dimensions_description();
    result.estimated_vram_bytes = required_vram;
    result.peak_vram_used_bytes = peak_vram_used_bytes;
    result.warmup_runs = config.warmup_runs;
    result.repetitions = config.repetitions;
    result.kernel_resources = query_kernel_resources(config.device_index);

    result.average_timing.alloc_time_ms = mean_of(alloc_samples);
    result.average_timing.h2d_time_ms = mean_of(h2d_samples);
    result.average_timing.kernel_time_ms = mean_of(kernel_samples);
    result.average_timing.d2h_time_ms = mean_of(d2h_samples);
    result.average_timing.free_time_ms = mean_of(free_samples);
    result.average_timing.end_to_end_ms = mean_of(e2e_samples);

    const auto [min_it, max_it] = std::minmax_element(kernel_samples.begin(), kernel_samples.end());
    result.kernel_time_min_ms = *min_it;
    result.kernel_time_max_ms = *max_it;
    result.kernel_time_stddev_ms = compute_sample_stddev(kernel_samples, result.average_timing.kernel_time_ms);
    result.end_to_end_stddev_ms = compute_sample_stddev(e2e_samples, result.average_timing.end_to_end_ms);

    if (config.validate) {
        const ValidationMetrics metrics = validate_against_cpu();
        result.validated = true;
        result.validation_passed = metrics.passed;
        result.max_abs_error = metrics.max_abs_error;
        result.max_rel_error = metrics.max_rel_error;
    }

    return result;
}

}  // namespace gpu_mgr
