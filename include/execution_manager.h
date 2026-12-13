#pragma once

#include "cuda_utils.h"
#include "gpu_monitor.h"
#include "profiler.h"
#include "scheduler.h"
#include "workload.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace gpu_mgr {

/**
 * @brief Execution lifecycle stages tracked by ExecutionManager.
 */
enum class ExecutionStage {
    Initialization,
    Planning,
    StreamSetup,
    Allocation,
    H2D,
    KernelExecution,
    D2H,
    Synchronization,
    Validation,
    Cleanup,
    Completed
};

/**
 * @brief Terminal or active status of a managed workload execution.
 */
enum class ExecutionStatus {
    Pending,
    Succeeded,
    Failed
};

std::string execution_stage_to_string(ExecutionStage stage);
std::string execution_status_to_string(ExecutionStatus status);

/**
 * @brief RAII move-only owner for a non-blocking CUDA stream.
 *
 * Ensures pending work is synchronized before destruction and prevents double destruction.
 */
class CudaStreamHandle {
public:
    CudaStreamHandle() = default;
    explicit CudaStreamHandle(unsigned int flags);
    ~CudaStreamHandle();

    CudaStreamHandle(const CudaStreamHandle&) = delete;
    CudaStreamHandle& operator=(const CudaStreamHandle&) = delete;
    CudaStreamHandle(CudaStreamHandle&& other) noexcept;
    CudaStreamHandle& operator=(CudaStreamHandle&& other) noexcept;

    void create(unsigned int flags = cudaStreamNonBlocking);
    void synchronize() const;
    void destroy() noexcept;

    cudaStream_t get() const noexcept { return stream_; }
    bool valid() const noexcept { return stream_ != nullptr; }
    std::string id_string() const;

private:
    cudaStream_t stream_ = nullptr;
};

/**
 * @brief RAII move-only owner for a CUDA event.
 */
class CudaEventHandle {
public:
    CudaEventHandle() = default;
    ~CudaEventHandle();

    CudaEventHandle(const CudaEventHandle&) = delete;
    CudaEventHandle& operator=(const CudaEventHandle&) = delete;
    CudaEventHandle(CudaEventHandle&& other) noexcept;
    CudaEventHandle& operator=(CudaEventHandle&& other) noexcept;

    void create();
    void destroy() noexcept;
    cudaEvent_t get() const noexcept { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

/**
 * @brief Manages a pool of RAII non-blocking CUDA streams on one physical GPU.
 */
class CudaStreamPool {
public:
    CudaStreamPool() = default;
    ~CudaStreamPool();

    CudaStreamPool(const CudaStreamPool&) = delete;
    CudaStreamPool& operator=(const CudaStreamPool&) = delete;

    void resize(std::size_t count, int device_index);
    void synchronize_all() const;
    void release_all() noexcept;

    std::size_t size() const noexcept { return streams_.size(); }
    const CudaStreamHandle& at(std::size_t index) const;

private:
    std::vector<CudaStreamHandle> streams_;
};

/**
 * @brief Structured execution record for one workload processed by ExecutionManager.
 *
 * Distinguishes CUDA-event GPU timings (h2d, kernel, d2h) from host-side steady_clock
 * elapsed timings (alloc, free, host_total_time_ms), and workload-exclusive VRAM from
 * device-wide peak VRAM.
 */
struct ExecutionRecord {
    std::string run_id;
    std::string workload_id;
    WorkloadType workload_type = WorkloadType::VectorAddition;
    std::string dimensions;
    std::string scheduler_name;

    ExecutionStatus status = ExecutionStatus::Pending;
    ExecutionStage last_stage = ExecutionStage::Initialization;
    ExecutionStage failed_stage = ExecutionStage::Completed;

    int stream_index = 0;
    std::string cuda_stream_id;

    // Host-side steady_clock timings (ms)
    double alloc_time_ms = 0.0;
    double free_time_ms = 0.0;
    double host_total_time_ms = 0.0;

    // CUDA-event timings (ms)
    double h2d_time_ms = 0.0;
    double kernel_time_ms = 0.0;
    double d2h_time_ms = 0.0;

    // Slowdowns vs solo baseline (1.0 when solo/sequential)
    double solo_kernel_ms = 0.0;
    double kernel_slowdown = 1.0;
    double solo_e2e_ms = 0.0;
    double e2e_slowdown = 1.0;

    // Memory measurements
    std::size_t workload_vram_bytes = 0;
    std::size_t device_peak_vram_used_bytes = 0;

    // Validation and error info
    bool validated = false;
    bool validation_passed = false;
    double max_abs_error = 0.0;
    std::string error_message;
};

/**
 * @brief Input submission supporting either config-based creation or pre-built IWorkload instances
 *        (useful for custom tests and fault injection).
 */
struct ManagedWorkloadSubmission {
    WorkloadProfileConfig config;
    std::shared_ptr<IWorkload> custom_instance;
};

/**
 * @brief Options controlling ExecutionManager runs and output artifacts.
 */
struct ExecutionManagerOptions {
    SchedulingStrategy strategy = SchedulingStrategy::Heuristic;
    SchedulerOptions scheduler_options;
    HeuristicPolicy heuristic_policy;
    std::string run_id;
    bool export_reports = true;
    bool enable_telemetry = true;
    std::size_t simulated_free_vram_override_bytes = 0;
};

/**
 * @brief Complete execution report for a batch managed by ExecutionManager.
 */
struct ExecutionBatchReport {
    std::string run_id;
    std::string scheduler_name;
    SchedulingStrategy strategy = SchedulingStrategy::Heuristic;

    bool all_succeeded = false;
    bool all_validated = false;
    bool hardware_overlap_observed = false;
    std::string error_summary;

    double scheduling_overhead_ms = 0.0;
    double execution_overhead_ms = 0.0;
    double telemetry_overhead_ms = 0.0;
    double total_kernel_makespan_ms = 0.0;
    double total_kernel_makespan_stddev_ms = 0.0;
    double total_host_makespan_ms = 0.0;
    double total_host_makespan_stddev_ms = 0.0;

    double kernel_throughput_wps = 0.0;
    double host_throughput_wps = 0.0;
    double avg_kernel_slowdown = 1.0;
    double max_kernel_slowdown = 1.0;

    std::size_t device_peak_vram_used_bytes = 0;

    std::vector<ExecutionRecord> records;
    std::vector<SchedulingDecisionRecord> decisions;
    GpuTelemetrySummary telemetry;
    std::vector<GpuTelemetrySample> telemetry_samples;
};

/**
 * @brief Centralized application-level CUDA execution manager for one physical GPU.
 *
 * Coordinates scheduler decision retrieval, CUDA stream pool ownership, 8-stage workload
 * lifecycle, error handling/recovery, validation, telemetry, and CSV/JSON logging.
 */
class ExecutionManager {
public:
    ExecutionManager() = default;

    /**
     * @brief Executes a list of workload configurations using the chosen scheduler strategy.
     */
    ExecutionBatchReport execute(
        const std::vector<WorkloadProfileConfig>& workloads,
        const ExecutionManagerOptions& options,
        const std::vector<SoloBaselineEntry>& baselines = {},
        const std::vector<PairwiseExperimentRecord>& compatibility_records = {});

    /**
     * @brief Executes explicit workload submissions (config or pre-built IWorkload instances).
     */
    ExecutionBatchReport execute_submissions(
        const std::vector<ManagedWorkloadSubmission>& submissions,
        const ExecutionManagerOptions& options,
        const std::vector<SoloBaselineEntry>& baselines = {},
        const std::vector<PairwiseExperimentRecord>& compatibility_records = {});

    static void write_execution_records_csv(
        const std::string& csv_path,
        const ExecutionBatchReport& report);

    static void write_execution_report_json(
        const std::string& json_path,
        const ExecutionBatchReport& report);
};

}  // namespace gpu_mgr
