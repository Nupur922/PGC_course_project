#pragma once

#include "cuda_utils.h"
#include "scheduler.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

namespace gpu_mgr {
namespace detail {

struct ScopedCudaStream {
    cudaStream_t stream = nullptr;
    ScopedCudaStream() { CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~ScopedCudaStream() {
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }
    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
};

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

struct ScopedMultiDeviceGuard {
    std::vector<IWorkload*> workloads;
    bool active = true;
    explicit ScopedMultiDeviceGuard(std::vector<IWorkload*> list)
        : workloads(std::move(list)) {}
    ~ScopedMultiDeviceGuard() {
        if (active) {
            for (auto* w : workloads) {
                if (w != nullptr) {
                    w->release_device();
                }
            }
        }
    }
    void dismiss() noexcept { active = false; }
};

struct ConcurrentBatchResult {
    double kernel_makespan_ms = 0.0;
    double kernel_makespan_stddev_ms = 0.0;
    double e2e_makespan_ms = 0.0;
    double e2e_makespan_stddev_ms = 0.0;

    std::size_t peak_cuda_vram_used_bytes = 0;
    bool hardware_overlap_observed = false;
    double avg_overlap_ms = 0.0;
    bool all_validated = false;

    std::vector<double> per_workload_kernel_ms;
    std::vector<double> per_workload_e2e_ms;
    std::vector<bool> per_workload_validated;
    std::vector<double> per_workload_max_abs_err;
};

double elapsed_ms(
    const std::chrono::steady_clock::time_point& start,
    const std::chrono::steady_clock::time_point& stop);

double mean_of(const std::vector<double>& values);
double sample_stddev(const std::vector<double>& values, double mean);

std::string trim_copy(const std::string& s);
std::vector<std::string> split_csv_line(const std::string& line);
std::string csv_escape(const std::string& s);

const SoloBaselineEntry* find_baseline(
    const std::vector<SoloBaselineEntry>& baselines,
    const WorkloadProfileConfig& cfg);

/**
 * @brief Executes 2 or more workloads concurrently on separate non-blocking CUDA streams,
 *        measuring both isolated kernel-timeline overlap and end-to-end stream submission.
 */
ConcurrentBatchResult execute_concurrent_group(
    std::vector<IWorkload*>& workloads,
    const SchedulerOptions& options);

/**
 * @brief Builds WorkloadScheduleOutcome objects using measured timings and optional solo baselines.
 */
std::vector<WorkloadScheduleOutcome> build_outcomes(
    const std::vector<WorkloadProfileConfig>& configs,
    const std::vector<IWorkload*>& instances,
    const ConcurrentBatchResult& batch,
    const std::vector<SoloBaselineEntry>& baselines,
    const std::vector<int>& stream_indices);

}  // namespace detail
}  // namespace gpu_mgr
