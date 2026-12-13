#include "scheduler_common.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace gpu_mgr {
namespace detail {

double elapsed_ms(
    const std::chrono::steady_clock::time_point& start,
    const std::chrono::steady_clock::time_point& stop) {
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

double mean_of(const std::vector<double>& values) {
    if (values.empty()) {
        return 0.0;
    }
    double sum = 0.0;
    for (double v : values) {
        sum += v;
    }
    return sum / static_cast<double>(values.size());
}

double sample_stddev(const std::vector<double>& values, double mean) {
    if (values.size() < 2) {
        return 0.0;
    }
    double sum_sq = 0.0;
    for (double v : values) {
        const double d = v - mean;
        sum_sq += d * d;
    }
    return std::sqrt(sum_sq / static_cast<double>(values.size() - 1));
}

std::string trim_copy(const std::string& s) {
    std::size_t begin = 0;
    while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin])) != 0) {
        ++begin;
    }
    std::size_t end = s.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1])) != 0) {
        --end;
    }
    return s.substr(begin, end - begin);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string current;
    bool in_quotes = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (ch == '"') {
            in_quotes = !in_quotes;
        } else if (ch == ',' && !in_quotes) {
            fields.push_back(trim_copy(current));
            current.clear();
        } else {
            current.push_back(ch);
        }
    }
    fields.push_back(trim_copy(current));
    return fields;
}

std::string csv_escape(const std::string& s) {
    if (s.find_first_of(",\"\n\r") == std::string::npos) {
        return s;
    }
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') {
            out += "\"\"";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

const SoloBaselineEntry* find_baseline(
    const std::vector<SoloBaselineEntry>& baselines,
    const WorkloadProfileConfig& cfg) {
    for (const auto& b : baselines) {
        if (b.workload_id == cfg.workload_id) {
            return &b;
        }
    }
    auto probe = WorkloadProfiler::create_workload(cfg);
    const std::string dims = probe->dimensions_description();
    for (const auto& b : baselines) {
        if (b.type == cfg.type && b.dimensions == dims) {
            return &b;
        }
    }
    return nullptr;
}

ConcurrentBatchResult execute_concurrent_group(
    std::vector<IWorkload*>& workloads,
    const SchedulerOptions& options) {
    const std::size_t count = workloads.size();
    if (count == 0) {
        throw std::invalid_argument("Concurrent group must contain at least one workload.");
    }
    if (options.warmup_runs < 0 || options.repetitions < 1) {
        throw std::invalid_argument("Invalid warmup_runs or repetitions.");
    }

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (options.device_index < 0 || options.device_index >= device_count) {
        throw std::invalid_argument("CUDA device index out of range.");
    }

    CUDA_CHECK(cudaSetDevice(options.device_index));
    CUDA_CHECK(cudaFree(nullptr));

    std::size_t total_required_vram = 0;
    for (const auto* w : workloads) {
        total_required_vram += w->estimated_vram_bytes();
    }

    std::size_t free_vram = 0;
    std::size_t total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    if (total_required_vram > free_vram) {
        std::ostringstream oss;
        oss << "Insufficient GPU VRAM for concurrent execution: required "
            << total_required_vram << " bytes, available " << free_vram << " bytes.";
        throw std::runtime_error(oss.str());
    }

    for (auto* w : workloads) {
        w->prepare_host_data();
    }

    std::vector<std::unique_ptr<ScopedCudaStream>> streams;
    streams.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        streams.push_back(std::make_unique<ScopedCudaStream>());
    }

    std::size_t peak_cuda_vram =
        (total_vram >= free_vram) ? ((total_vram - free_vram) + total_required_vram)
                                  : total_required_vram;

    // Warm-up iterations
    for (int w = 0; w < options.warmup_runs; ++w) {
        ScopedMultiDeviceGuard guard(workloads);
        for (auto* wl : workloads) {
            wl->allocate_device();
        }
        if (w == options.warmup_runs - 1) {
            std::size_t live_free = 0;
            std::size_t live_total = 0;
            if (cudaMemGetInfo(&live_free, &live_total) == cudaSuccess && live_total >= live_free) {
                peak_cuda_vram = live_total - live_free;
            }
        }
        for (std::size_t i = 0; i < count; ++i) {
            workloads[i]->copy_h2d(streams[i]->stream);
            workloads[i]->launch_kernel(streams[i]->stream);
            CUDA_CHECK_LAST_KERNEL();
            workloads[i]->copy_d2h(streams[i]->stream);
        }
        for (std::size_t i = 0; i < count; ++i) {
            CUDA_CHECK(cudaStreamSynchronize(streams[i]->stream));
        }
        for (auto* wl : workloads) {
            wl->release_device();
        }
        guard.dismiss();
    }

    ScopedCudaEvent common_k_start;
    ScopedCudaEvent common_k_stop;
    ScopedCudaEvent common_e2e_start;

    std::vector<std::unique_ptr<ScopedCudaEvent>> k_start(count);
    std::vector<std::unique_ptr<ScopedCudaEvent>> k_stop(count);
    std::vector<std::unique_ptr<ScopedCudaEvent>> pipe_start(count);
    std::vector<std::unique_ptr<ScopedCudaEvent>> pipe_stop(count);
    for (std::size_t i = 0; i < count; ++i) {
        k_start[i] = std::make_unique<ScopedCudaEvent>();
        k_stop[i] = std::make_unique<ScopedCudaEvent>();
        pipe_start[i] = std::make_unique<ScopedCudaEvent>();
        pipe_stop[i] = std::make_unique<ScopedCudaEvent>();
    }

    std::vector<double> kernel_makespan_samples;
    std::vector<double> e2e_makespan_samples;
    std::vector<double> overlap_samples;
    std::vector<std::vector<double>> per_k_samples(count);
    std::vector<std::vector<double>> per_e2e_samples(count);

    kernel_makespan_samples.reserve(static_cast<std::size_t>(options.repetitions));
    e2e_makespan_samples.reserve(static_cast<std::size_t>(options.repetitions));
    overlap_samples.reserve(static_cast<std::size_t>(options.repetitions));

    for (int rep = 0; rep < options.repetitions; ++rep) {
        std::vector<std::size_t> order(count);
        std::iota(order.begin(), order.end(), 0);
        if (options.alternate_submission_order && (rep % 2 == 1)) {
            std::reverse(order.begin(), order.end());
        }

        // 1. Isolated kernel-timeline concurrent execution (all buffers staged on GPU first)
        {
            ScopedMultiDeviceGuard guard(workloads);
            for (std::size_t idx : order) {
                workloads[idx]->allocate_device();
            }
            for (std::size_t idx : order) {
                workloads[idx]->copy_h2d(streams[idx]->stream);
            }
            for (std::size_t i = 0; i < count; ++i) {
                CUDA_CHECK(cudaStreamSynchronize(streams[i]->stream));
            }

            // Common GPU start barrier so all streams begin from the same hardware clock origin
            CUDA_CHECK(cudaEventRecord(common_k_start.event, 0));
            for (std::size_t idx : order) {
                CUDA_CHECK(cudaStreamWaitEvent(streams[idx]->stream, common_k_start.event, 0));
                CUDA_CHECK(cudaEventRecord(k_start[idx]->event, streams[idx]->stream));
                workloads[idx]->launch_kernel(streams[idx]->stream);
                CUDA_CHECK_LAST_KERNEL();
                CUDA_CHECK(cudaEventRecord(k_stop[idx]->event, streams[idx]->stream));
                CUDA_CHECK(cudaStreamWaitEvent(0, k_stop[idx]->event, 0));
            }
            CUDA_CHECK(cudaEventRecord(common_k_stop.event, 0));
            CUDA_CHECK(cudaEventSynchronize(common_k_stop.event));

            float total_k_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&total_k_ms, common_k_start.event, common_k_stop.event));
            kernel_makespan_samples.push_back(static_cast<double>(total_k_ms));

            std::vector<double> start_offsets(count, 0.0);
            std::vector<double> stop_offsets(count, 0.0);
            for (std::size_t i = 0; i < count; ++i) {
                float s_ms = 0.0f;
                float e_ms = 0.0f;
                float dur_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&s_ms, common_k_start.event, k_start[i]->event));
                CUDA_CHECK(cudaEventElapsedTime(&e_ms, common_k_start.event, k_stop[i]->event));
                CUDA_CHECK(cudaEventElapsedTime(&dur_ms, k_start[i]->event, k_stop[i]->event));
                start_offsets[i] = static_cast<double>(s_ms);
                stop_offsets[i] = static_cast<double>(e_ms);
                per_k_samples[i].push_back(static_cast<double>(dur_ms));
            }

            // Measure pairwise GPU timeline overlap [s_i, e_i] vs [s_j, e_j]
            double max_pair_overlap = 0.0;
            for (std::size_t i = 0; i < count; ++i) {
                for (std::size_t j = i + 1; j < count; ++j) {
                    const double ov_start = (std::max)(start_offsets[i], start_offsets[j]);
                    const double ov_end = (std::min)(stop_offsets[i], stop_offsets[j]);
                    if (ov_end > ov_start) {
                        max_pair_overlap = (std::max)(max_pair_overlap, ov_end - ov_start);
                    }
                }
            }
            overlap_samples.push_back(max_pair_overlap);

            for (std::size_t idx : order) {
                workloads[idx]->copy_d2h(streams[idx]->stream);
            }
            for (std::size_t i = 0; i < count; ++i) {
                CUDA_CHECK(cudaStreamSynchronize(streams[i]->stream));
            }
            for (auto* wl : workloads) {
                wl->release_device();
            }
            guard.dismiss();
        }

        // 2. End-to-end concurrent stream submission (alloc + H2D + kernel + D2H + free)
        {
            ScopedMultiDeviceGuard guard(workloads);
            std::vector<double> alloc_ms(count, 0.0);
            std::vector<double> free_ms(count, 0.0);

            const auto e2e_begin = std::chrono::steady_clock::now();
            for (std::size_t idx : order) {
                const auto a0 = std::chrono::steady_clock::now();
                workloads[idx]->allocate_device();
                const auto a1 = std::chrono::steady_clock::now();
                alloc_ms[idx] = elapsed_ms(a0, a1);
            }

            const auto submit_begin = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaEventRecord(common_e2e_start.event, 0));
            for (std::size_t idx : order) {
                CUDA_CHECK(cudaStreamWaitEvent(streams[idx]->stream, common_e2e_start.event, 0));
                CUDA_CHECK(cudaEventRecord(pipe_start[idx]->event, streams[idx]->stream));
                workloads[idx]->copy_h2d(streams[idx]->stream);
                workloads[idx]->launch_kernel(streams[idx]->stream);
                CUDA_CHECK_LAST_KERNEL();
                workloads[idx]->copy_d2h(streams[idx]->stream);
                CUDA_CHECK(cudaEventRecord(pipe_stop[idx]->event, streams[idx]->stream));
            }

            std::vector<bool> stream_done(count, false);
            std::vector<std::chrono::steady_clock::time_point> stream_done_tp(count);
            std::size_t remaining = count;
            while (remaining > 0) {
                for (std::size_t i = 0; i < count; ++i) {
                    if (stream_done[i]) {
                        continue;
                    }
                    const cudaError_t q = cudaEventQuery(pipe_stop[i]->event);
                    if (q == cudaSuccess) {
                        stream_done[i] = true;
                        stream_done_tp[i] = std::chrono::steady_clock::now();
                        --remaining;
                    } else if (q != cudaErrorNotReady) {
                        CUDA_CHECK(q);
                    }
                }
                if (remaining > 0) {
                    std::this_thread::yield();
                }
            }

            for (std::size_t idx : order) {
                const auto f0 = std::chrono::steady_clock::now();
                workloads[idx]->release_device();
                const auto f1 = std::chrono::steady_clock::now();
                free_ms[idx] = elapsed_ms(f0, f1);
            }
            guard.dismiss();
            const auto e2e_end = std::chrono::steady_clock::now();

            e2e_makespan_samples.push_back(elapsed_ms(e2e_begin, e2e_end));
            for (std::size_t i = 0; i < count; ++i) {
                per_e2e_samples[i].push_back(
                    alloc_ms[i] + elapsed_ms(submit_begin, stream_done_tp[i]) + free_ms[i]);
            }
        }
    }

    ConcurrentBatchResult res;
    res.kernel_makespan_ms = mean_of(kernel_makespan_samples);
    res.kernel_makespan_stddev_ms = sample_stddev(kernel_makespan_samples, res.kernel_makespan_ms);
    res.e2e_makespan_ms = mean_of(e2e_makespan_samples);
    res.e2e_makespan_stddev_ms = sample_stddev(e2e_makespan_samples, res.e2e_makespan_ms);
    res.peak_cuda_vram_used_bytes = peak_cuda_vram;
    res.avg_overlap_ms = mean_of(overlap_samples);
    res.hardware_overlap_observed = (res.avg_overlap_ms > 0.001);

    res.per_workload_kernel_ms.resize(count, 0.0);
    res.per_workload_e2e_ms.resize(count, 0.0);
    res.per_workload_validated.resize(count, false);
    res.per_workload_max_abs_err.resize(count, 0.0);

    bool all_ok = true;
    for (std::size_t i = 0; i < count; ++i) {
        res.per_workload_kernel_ms[i] = mean_of(per_k_samples[i]);
        res.per_workload_e2e_ms[i] = mean_of(per_e2e_samples[i]);
        if (options.validate) {
            const ValidationMetrics vm = workloads[i]->validate_against_cpu();
            res.per_workload_validated[i] = vm.passed;
            res.per_workload_max_abs_err[i] = vm.max_abs_error;
            all_ok = all_ok && vm.passed;
        } else {
            res.per_workload_validated[i] = true;
        }
    }
    res.all_validated = all_ok;
    return res;
}

std::vector<WorkloadScheduleOutcome> build_outcomes(
    const std::vector<WorkloadProfileConfig>& configs,
    const std::vector<IWorkload*>& instances,
    const ConcurrentBatchResult& batch,
    const std::vector<SoloBaselineEntry>& baselines,
    const std::vector<int>& stream_indices) {
    std::vector<WorkloadScheduleOutcome> outcomes;
    outcomes.reserve(configs.size());
    for (std::size_t i = 0; i < configs.size(); ++i) {
        WorkloadScheduleOutcome out;
        out.workload_id = configs[i].workload_id;
        out.type = configs[i].type;
        out.dimensions = instances[i]->dimensions_description();
        out.estimated_vram_bytes = instances[i]->estimated_vram_bytes();
        out.assigned_stream_index = stream_indices[i];

        out.shared_kernel_ms = batch.per_workload_kernel_ms[i];
        out.shared_e2e_ms = batch.per_workload_e2e_ms[i];

        const SoloBaselineEntry* base = find_baseline(baselines, configs[i]);
        out.solo_kernel_ms = (base != nullptr && base->solo_kernel_ms > 0.0)
                                 ? base->solo_kernel_ms
                                 : out.shared_kernel_ms;
        out.solo_e2e_ms =
            (base != nullptr && base->solo_e2e_ms > 0.0) ? base->solo_e2e_ms : out.shared_e2e_ms;

        out.kernel_slowdown =
            (out.solo_kernel_ms > 0.0) ? (out.shared_kernel_ms / out.solo_kernel_ms) : 1.0;
        out.kernel_interference_pct = (out.kernel_slowdown - 1.0) * 100.0;

        out.e2e_slowdown = (out.solo_e2e_ms > 0.0) ? (out.shared_e2e_ms / out.solo_e2e_ms) : 1.0;
        out.e2e_interference_pct = (out.e2e_slowdown - 1.0) * 100.0;

        out.validated = true;
        out.validation_passed = batch.per_workload_validated[i];
        out.max_abs_error = batch.per_workload_max_abs_err[i];
        outcomes.push_back(std::move(out));
    }
    return outcomes;
}

}  // namespace detail

std::string scheduling_strategy_to_string(SchedulingStrategy strategy) {
    switch (strategy) {
        case SchedulingStrategy::Sequential:
            return "sequential";
        case SchedulingStrategy::Concurrent:
            return "concurrent";
        case SchedulingStrategy::Heuristic:
            return "heuristic";
    }
    return "unknown";
}

std::string optimization_metric_to_string(OptimizationMetric metric) {
    switch (metric) {
        case OptimizationMetric::KernelTime:
            return "kernel";
        case OptimizationMetric::EndToEndTime:
            return "end_to_end";
    }
    return "kernel";
}

OptimizationMetric parse_optimization_metric(const std::string& name) {
    if (name == "kernel") {
        return OptimizationMetric::KernelTime;
    }
    if (name == "end_to_end" || name == "e2e") {
        return OptimizationMetric::EndToEndTime;
    }
    throw std::invalid_argument("Unknown optimization metric: " + name);
}

}  // namespace gpu_mgr
