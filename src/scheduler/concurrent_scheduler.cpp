#include "scheduler.h"
#include "scheduler_common.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace gpu_mgr {

ScheduleExecutionSummary ConcurrentScheduler::execute(
    const std::vector<WorkloadProfileConfig>& workloads,
    const SchedulerOptions& options) {
    if (workloads.empty()) {
        throw std::invalid_argument("ConcurrentScheduler requires at least one workload.");
    }

    const auto sched_start = std::chrono::steady_clock::now();
    std::vector<std::unique_ptr<IWorkload>> owned;
    std::vector<IWorkload*> ptrs;
    owned.reserve(workloads.size());
    ptrs.reserve(workloads.size());
    for (const auto& cfg : workloads) {
        owned.push_back(WorkloadProfiler::create_workload(cfg));
        ptrs.push_back(owned.back().get());
    }
    const auto sched_end = std::chrono::steady_clock::now();
    const double scheduling_overhead_ms = detail::elapsed_ms(sched_start, sched_end);

    std::vector<SoloBaselineEntry> baselines = baselines_;
    if (baselines.empty() && !options.profiling_csv_path.empty() &&
        std::filesystem::exists(options.profiling_csv_path)) {
        baselines = PairwiseAnalyzer::load_solo_baselines_csv(options.profiling_csv_path);
    }

    GpuMonitor monitor(options.device_index);
    monitor.initialize();
    GpuTelemetrySession telemetry(monitor, "concurrent_batch", "batch", options.sampling_interval_ms);
    telemetry.start();

    detail::ConcurrentBatchResult batch;
    try {
        batch = detail::execute_concurrent_group(ptrs, options);
    } catch (...) {
        telemetry.stop();
        throw;
    }
    telemetry.stop();

    std::vector<int> stream_indices(workloads.size());
    std::iota(stream_indices.begin(), stream_indices.end(), 0);

    ScheduleExecutionSummary summary;
    summary.strategy_name = name();
    summary.strategy = SchedulingStrategy::Concurrent;
    summary.warmup_runs = options.warmup_runs;
    summary.repetitions = options.repetitions;
    summary.scheduling_overhead_ms = scheduling_overhead_ms;
    summary.total_kernel_makespan_ms = batch.kernel_makespan_ms;
    summary.total_kernel_makespan_stddev_ms = batch.kernel_makespan_stddev_ms;
    summary.total_e2e_makespan_ms = batch.e2e_makespan_ms + scheduling_overhead_ms;
    summary.total_e2e_makespan_stddev_ms = batch.e2e_makespan_stddev_ms;
    summary.kernel_throughput_wps =
        (summary.total_kernel_makespan_ms > 0.0)
            ? (static_cast<double>(workloads.size()) / (summary.total_kernel_makespan_ms * 1e-3))
            : 0.0;
    summary.e2e_throughput_wps =
        (summary.total_e2e_makespan_ms > 0.0)
            ? (static_cast<double>(workloads.size()) / (summary.total_e2e_makespan_ms * 1e-3))
            : 0.0;
    summary.peak_cuda_vram_used_bytes = batch.peak_cuda_vram_used_bytes;
    summary.all_validated = batch.all_validated;
    summary.hardware_overlap_observed = batch.hardware_overlap_observed;
    summary.telemetry = telemetry.summarize();
    summary.outcomes = detail::build_outcomes(workloads, ptrs, batch, baselines, stream_indices);

    double sum_k_slow = 0.0;
    double max_k_slow = 0.0;
    double sum_e_slow = 0.0;
    double max_e_slow = 0.0;
    for (const auto& out : summary.outcomes) {
        sum_k_slow += out.kernel_slowdown;
        max_k_slow = (std::max)(max_k_slow, out.kernel_slowdown);
        sum_e_slow += out.e2e_slowdown;
        max_e_slow = (std::max)(max_e_slow, out.e2e_slowdown);
    }
    const double denom = static_cast<double>(summary.outcomes.size());
    summary.avg_kernel_slowdown = sum_k_slow / denom;
    summary.max_kernel_slowdown = max_k_slow;
    summary.avg_e2e_slowdown = sum_e_slow / denom;
    summary.max_e2e_slowdown = max_e_slow;

    SchedulingDecisionRecord dec;
    dec.step_index = 0;
    dec.action = "UNCONTROLLED_CONCURRENT";
    dec.workload_a_id = workloads.front().workload_id;
    dec.workload_b_id = (workloads.size() > 1) ? workloads.back().workload_id : "";
    dec.actual_makespan_ms = summary.total_e2e_makespan_ms;
    dec.reason = "Submitted all " + std::to_string(workloads.size()) +
                 " workloads to separate CUDA streams without compatibility filtering";
    summary.decisions.push_back(std::move(dec));

    if (!options.results_dir.empty()) {
        std::filesystem::create_directories(options.results_dir);
        HeuristicScheduler::write_schedule_summary_csv(
            (std::filesystem::path(options.results_dir) / "concurrent_results.csv").string(),
            summary);
    }

    return summary;
}

}  // namespace gpu_mgr
