#include "scheduler.h"
#include "scheduler_common.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

namespace gpu_mgr {

ScheduleExecutionSummary SequentialScheduler::execute(
    const std::vector<WorkloadProfileConfig>& workloads,
    const SchedulerOptions& options) {
    if (workloads.empty()) {
        throw std::invalid_argument("SequentialScheduler requires at least one workload.");
    }
    if (options.warmup_runs < 0 || options.repetitions < 1) {
        throw std::invalid_argument("Invalid warmup_runs or repetitions.");
    }

    CUDA_CHECK(cudaSetDevice(options.device_index));
    CUDA_CHECK(cudaFree(nullptr));

    const auto sched_start = std::chrono::steady_clock::now();
    std::vector<std::unique_ptr<IWorkload>> instances;
    instances.reserve(workloads.size());
    for (const auto& cfg : workloads) {
        instances.push_back(WorkloadProfiler::create_workload(cfg));
    }
    const auto sched_end = std::chrono::steady_clock::now();
    const double scheduling_overhead_ms = detail::elapsed_ms(sched_start, sched_end);

    for (auto& w : instances) {
        w->prepare_host_data();
    }

    detail::ScopedCudaStream stream;
    detail::ScopedCudaEvent k_start;
    detail::ScopedCudaEvent k_stop;

    GpuMonitor monitor(options.device_index);
    monitor.initialize();
    GpuTelemetrySession telemetry(monitor, "sequential_batch", "batch", options.sampling_interval_ms);
    telemetry.start();

    std::size_t peak_vram_used = 0;

    // Warm-up passes
    for (int w = 0; w < options.warmup_runs; ++w) {
        for (auto& wl : instances) {
            std::vector<IWorkload*> single = {wl.get()};
            detail::ScopedMultiDeviceGuard guard(single);
            wl->allocate_device();
            if (w == options.warmup_runs - 1) {
                std::size_t free_b = 0;
                std::size_t total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= free_b) {
                    peak_vram_used = (std::max)(peak_vram_used, total_b - free_b);
                }
            }
            wl->copy_h2d(stream.stream);
            wl->launch_kernel(stream.stream);
            CUDA_CHECK_LAST_KERNEL();
            wl->copy_d2h(stream.stream);
            CUDA_CHECK(cudaStreamSynchronize(stream.stream));
            wl->release_device();
            guard.dismiss();
        }
    }

    const std::size_t n = instances.size();
    std::vector<double> batch_kernel_ms;
    std::vector<double> batch_e2e_ms;
    std::vector<std::vector<double>> per_k_ms(n);
    std::vector<std::vector<double>> per_e2e_ms(n);

    batch_kernel_ms.reserve(static_cast<std::size_t>(options.repetitions));
    batch_e2e_ms.reserve(static_cast<std::size_t>(options.repetitions));

    for (int rep = 0; rep < options.repetitions; ++rep) {
        double rep_k_sum = 0.0;
        const auto batch_begin = std::chrono::steady_clock::now();

        for (std::size_t i = 0; i < n; ++i) {
            auto* wl = instances[i].get();
            std::vector<IWorkload*> single = {wl};
            detail::ScopedMultiDeviceGuard guard(single);

            const auto w_begin = std::chrono::steady_clock::now();
            wl->allocate_device();
            wl->copy_h2d(stream.stream);

            CUDA_CHECK(cudaEventRecord(k_start.event, stream.stream));
            wl->launch_kernel(stream.stream);
            CUDA_CHECK_LAST_KERNEL();
            CUDA_CHECK(cudaEventRecord(k_stop.event, stream.stream));

            wl->copy_d2h(stream.stream);
            CUDA_CHECK(cudaStreamSynchronize(stream.stream));

            float kms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&kms, k_start.event, k_stop.event));
            wl->release_device();
            guard.dismiss();
            const auto w_end = std::chrono::steady_clock::now();

            const double w_e2e = detail::elapsed_ms(w_begin, w_end);
            per_k_ms[i].push_back(static_cast<double>(kms));
            per_e2e_ms[i].push_back(w_e2e);
            rep_k_sum += static_cast<double>(kms);
        }

        const auto batch_end = std::chrono::steady_clock::now();
        batch_kernel_ms.push_back(rep_k_sum);
        batch_e2e_ms.push_back(detail::elapsed_ms(batch_begin, batch_end));
    }

    telemetry.stop();

    ScheduleExecutionSummary summary;
    summary.strategy_name = name();
    summary.strategy = SchedulingStrategy::Sequential;
    summary.warmup_runs = options.warmup_runs;
    summary.repetitions = options.repetitions;
    summary.scheduling_overhead_ms = scheduling_overhead_ms;
    summary.total_kernel_makespan_ms = detail::mean_of(batch_kernel_ms);
    summary.total_kernel_makespan_stddev_ms =
        detail::sample_stddev(batch_kernel_ms, summary.total_kernel_makespan_ms);
    summary.total_e2e_makespan_ms = detail::mean_of(batch_e2e_ms) + scheduling_overhead_ms;
    summary.total_e2e_makespan_stddev_ms =
        detail::sample_stddev(batch_e2e_ms, detail::mean_of(batch_e2e_ms));
    summary.kernel_throughput_wps =
        (summary.total_kernel_makespan_ms > 0.0)
            ? (static_cast<double>(n) / (summary.total_kernel_makespan_ms * 1e-3))
            : 0.0;
    summary.e2e_throughput_wps =
        (summary.total_e2e_makespan_ms > 0.0)
            ? (static_cast<double>(n) / (summary.total_e2e_makespan_ms * 1e-3))
            : 0.0;
    summary.peak_cuda_vram_used_bytes = peak_vram_used;
    summary.hardware_overlap_observed = false;
    summary.telemetry = telemetry.summarize();

    bool all_ok = true;
    for (std::size_t i = 0; i < n; ++i) {
        WorkloadScheduleOutcome out;
        out.workload_id = workloads[i].workload_id;
        out.type = workloads[i].type;
        out.dimensions = instances[i]->dimensions_description();
        out.estimated_vram_bytes = instances[i]->estimated_vram_bytes();
        out.assigned_stream_index = 0;

        out.solo_kernel_ms = detail::mean_of(per_k_ms[i]);
        out.shared_kernel_ms = out.solo_kernel_ms;
        out.kernel_slowdown = 1.0;
        out.kernel_interference_pct = 0.0;

        out.solo_e2e_ms = detail::mean_of(per_e2e_ms[i]);
        out.shared_e2e_ms = out.solo_e2e_ms;
        out.e2e_slowdown = 1.0;
        out.e2e_interference_pct = 0.0;

        if (options.validate) {
            const ValidationMetrics vm = instances[i]->validate_against_cpu();
            out.validated = true;
            out.validation_passed = vm.passed;
            out.max_abs_error = vm.max_abs_error;
            all_ok = all_ok && vm.passed;
        } else {
            out.validated = false;
            out.validation_passed = true;
        }
        summary.outcomes.push_back(std::move(out));

        SchedulingDecisionRecord dec;
        dec.step_index = static_cast<int>(i);
        dec.action = "SEQUENTIAL";
        dec.workload_a_id = workloads[i].workload_id;
        dec.required_vram_bytes = instances[i]->estimated_vram_bytes();
        dec.actual_makespan_ms = detail::mean_of(per_e2e_ms[i]);
        dec.reason = "Sequential baseline execution";
        summary.decisions.push_back(std::move(dec));
    }

    summary.all_validated = all_ok;

    if (!options.results_dir.empty()) {
        std::filesystem::create_directories(options.results_dir);
        HeuristicScheduler::write_schedule_summary_csv(
            (std::filesystem::path(options.results_dir) / "sequential_results.csv").string(),
            summary);
    }

    return summary;
}

}  // namespace gpu_mgr
