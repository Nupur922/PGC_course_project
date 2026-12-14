#include "cuda_utils.h"
#include "execution_manager.h"
#include "foundation_check.h"
#include "gpu_monitor.h"
#include "profiler.h"
#include "scheduler.h"
#include "workload.h"
#include "workload_base.h"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

void print_help() {
    std::cout << "gpu_manager (Phase 5: Centralized Single-GPU Execution Management)\n"
              << "Usage:\n"
              << "  gpu_manager [options]\n\n"
              << "General & Foundation Options:\n"
              << "  --help                   Show this help message\n"
              << "  --device-info            Detect and print GPU, VRAM, CUDA, and NVML status\n"
              << "  --verify                 Run Phase 1 affine-transform verification kernel\n"
              << "  --device <index>         Target CUDA device ordinal (default: 0)\n\n"
              << "Profiling Options (Phase 3):\n"
              << "  --profile                Profile workloads independently and export CSV reports\n"
              << "  --config <csv>           Workload config CSV (default: experiments/workload_config.csv or scheduler_config.csv)\n"
              << "  --custom-config <csv>    Custom 15-col workload manifest CSV with external binary input paths\n"
              << "  --suite <tier>           Size tier filter: all, small, medium, large (default: all)\n"
              << "  --output-dir <dir>       Output directory for CSV/JSON results (default: results)\n"
              << "  --sample-ms <ms>         NVML periodic sampling interval in ms (default: 5)\n\n"
              << "Scheduling & Execution Management Options (Phase 4 & 5):\n"
              << "  --mode <strategy>        Run strategy directly: sequential, concurrent, pairwise, heuristic\n"
              << "  --exec <strategy>        Run via ExecutionManager: sequential, concurrent, heuristic\n"
              << "  --run-id <id>            Optional Run ID label for ExecutionManager logs\n"
              << "  --no-telemetry           Disable NVML periodic telemetry during ExecutionManager runs\n"
              << "  --profile-csv <csv>      Explicit solo profiling CSV path for heuristic/concurrent runs\n"
              << "  --compat-csv <csv>       Explicit compatibility matrix CSV path for heuristic runs\n"
              << "  --zero-cal               Enable Zero-Calibration analytical contention predictor for uncalibrated pairs\n"
              << "  --custom-calibrate       Measure solo & pairwise baselines into <output-dir>/calibration before --exec\n"
              << "  --compare                Run pairwise matrix + sequential + concurrent + heuristic comparison\n"
              << "  --metric <boundary>      Heuristic optimization target: kernel or end_to_end (default: kernel)\n"
              << "  --max-slowdown <ratio>   Max allowed per-workload slowdown (default: 1.35)\n"
              << "  --min-improvement <pct>  Min predicted makespan improvement % for co-location (default: 5.0)\n"
              << "  --vram-margin <frac>     Reserved free VRAM safety margin fraction (default: 0.10)\n\n"
              << "Single Workload Execution Options (Phase 2 & Custom Lab):\n"
              << "  --workload <name>        Run one independent workload: matmul, conv2d, vecadd, reduction\n"
              << "  --run-all-workloads      Run all four workloads independently in sequence\n"
              << "  --input-a <bin>          External float32 binary input A (MatMul A / Conv2D image / VecAdd A / Reduction)\n"
              << "  --input-b <bin>          External float32 binary input B (MatMul B / Conv2D filter / VecAdd B)\n"
              << "  --output-bin <bin>       Export GPU output binary after execution (float32 array, float64 scalar for reduction)\n"
              << "  --warmup <count>         Warm-up executions before timing (default: 2)\n"
              << "  --reps <count>           Timed repetitions (default: 5)\n"
              << "  --no-validate            Skip CPU reference validation\n\n"
              << "Workload Dimension Options:\n"
              << "  --m <int> --k <int> --n <int>       Matrix multiplication C(MxN) = A(MxK) * B(KxN) (default: 512 512 512)\n"
              << "  --height <int> --width <int>        2D convolution input dimensions (default: 512 512)\n"
              << "  --kh <int> --kw <int>               2D convolution filter dimensions (default: 5 5)\n"
              << "  --elements <N>                      Elements for vecadd, reduction, or --verify (default: 4194304)\n"
              << "\nIf no mode flag is provided, --device-info and --verify run.\n";
}

double bytes_to_mib(std::size_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

void print_device_report(int device_index) {
    const gpu_mgr::CudaDeviceSummary info = gpu_mgr::inspect_cuda_device(device_index);

    std::cout << "=== CUDA Device Detection ===\n";
    std::cout << "Detected CUDA devices  : " << info.device_count << "\n";
    std::cout << "Active device index    : " << info.device_index << "\n";
    std::cout << "GPU name               : " << info.name << "\n";
    std::cout << "Compute capability     : " << info.compute_major << "." << info.compute_minor << "\n";
    std::cout << "PCI Bus ID             : " << (info.pci_bus_id.empty() ? "unknown" : info.pci_bus_id) << "\n";
    std::cout << "SM count               : " << info.sm_count << "\n";
    std::cout << "Warp size              : " << info.warp_size << "\n";
    std::cout << "Max threads per block  : " << info.max_threads_per_block << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "L2 cache size          : " << bytes_to_mib(static_cast<std::size_t>(info.l2_cache_bytes))
              << " MiB (" << info.l2_cache_bytes << " bytes)\n";
    std::cout << "Concurrent kernels     : " << (info.concurrent_kernels ? "supported" : "not supported") << "\n";
    std::cout << "Async copy engines     : " << info.async_engine_count << "\n";
    std::cout << "VRAM total (CUDA)      : " << bytes_to_mib(info.vram_total_bytes) << " MiB ("
              << info.vram_total_bytes << " bytes)\n";
    std::cout << "VRAM free  (CUDA)      : " << bytes_to_mib(info.vram_free_bytes) << " MiB\n";
    std::cout << "VRAM used  (CUDA)      : " << bytes_to_mib(info.vram_used_bytes) << " MiB\n";
    std::cout << "CUDA Runtime version   : " << gpu_mgr::format_cuda_version(info.cuda_runtime_version)
              << " (" << info.cuda_runtime_version << ")\n";
    std::cout << "CUDA Driver version    : " << gpu_mgr::format_cuda_version(info.cuda_driver_version)
              << " (" << info.cuda_driver_version << ")\n";

    gpu_mgr::GpuMonitor monitor(device_index);
    const bool nvml_ok = monitor.initialize();
    const gpu_mgr::GpuTelemetrySnapshot snap = monitor.sample();

    std::cout << "\n=== NVML Resource Monitor Status ===\n";
    std::cout << "NVML available         : " << (nvml_ok ? "yes" : "no (fallback active)") << "\n";
    std::cout << "Monitor status         : " << monitor.status_message() << "\n";
    if (nvml_ok) {
        std::cout << "NVML driver version    : " << monitor.nvml_driver_version() << "\n";
        std::cout << "NVML device name       : " << monitor.nvml_device_name() << "\n";
    }
    if (snap.valid) {
        std::cout << "Telemetry source       : " << (snap.nvml_used ? "NVML" : "CUDA fallback") << "\n";
        std::cout << "VRAM total (Monitor)   : " << bytes_to_mib(snap.vram_total_bytes) << " MiB\n";
        std::cout << "VRAM free  (Monitor)   : " << bytes_to_mib(snap.vram_free_bytes) << " MiB\n";
        std::cout << "VRAM used  (Monitor)   : " << bytes_to_mib(snap.vram_used_bytes) << " MiB\n";
        if (snap.utilization_supported) {
            std::cout << "GPU utilization        : " << snap.gpu_utilization_pct << " %\n";
            std::cout << "Memory utilization     : " << snap.memory_utilization_pct << " %\n";
        }
        if (snap.temperature_supported) {
            std::cout << "GPU temperature        : " << snap.temperature_c << " C\n";
        }
        if (snap.power_supported) {
            std::cout << "Power draw             : " << (static_cast<double>(snap.power_mw) / 1000.0) << " W\n";
        }
        if (snap.power_limit_supported) {
            std::cout << "Power limit            : " << (static_cast<double>(snap.power_limit_mw) / 1000.0)
                      << " W\n";
        }
    }
}

bool run_verification(int device_index, std::size_t num_elements) {
    const gpu_mgr::FoundationKernelResult res =
        gpu_mgr::run_foundation_kernel_check(device_index, num_elements);

    std::cout << "\n=== Phase 1 CUDA Kernel Verification ===\n";
    std::cout << "Kernel                 : affine_transform_kernel (y = " << res.alpha << " * x + " << res.beta << ")\n";
    std::cout << "Elements               : " << res.num_elements << "\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Kernel time (CUDA Evt) : " << res.kernel_time_ms << " ms\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "Max absolute error     : " << res.max_abs_error << "\n";
    std::cout << "Validation status      : " << (res.passed ? "PASS" : "FAIL") << "\n";
    return res.passed;
}

void print_workload_result(const gpu_mgr::WorkloadExecutionResult& r) {
    std::cout << "\n=== Workload Execution Report: " << r.workload_id << " ===\n";
    std::cout << "Workload type          : " << gpu_mgr::workload_type_to_string(r.type) << "\n";
    std::cout << "Dimensions             : " << r.dimensions_summary << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Estimated VRAM         : " << bytes_to_mib(r.estimated_vram_bytes) << " MiB ("
              << r.estimated_vram_bytes << " bytes)\n";
    std::cout << "Peak VRAM used (CUDA)  : " << bytes_to_mib(r.peak_vram_used_bytes) << " MiB\n";
    std::cout << "Warmup / Repetitions   : " << r.warmup_runs << " / " << r.repetitions << "\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Avg Alloc time         : " << r.average_timing.alloc_time_ms << " ms\n";
    std::cout << "Avg H2D transfer       : " << r.average_timing.h2d_time_ms << " ms (CUDA Event)\n";
    std::cout << "Avg Kernel time        : " << r.average_timing.kernel_time_ms << " ms (CUDA Event"
              << ", min=" << r.kernel_time_min_ms
              << ", max=" << r.kernel_time_max_ms
              << ", stddev=" << r.kernel_time_stddev_ms << ")\n";
    std::cout << "Avg D2H transfer       : " << r.average_timing.d2h_time_ms << " ms (CUDA Event)\n";
    std::cout << "Avg Free time          : " << r.average_timing.free_time_ms << " ms\n";
    std::cout << "Avg End-to-End time    : " << r.average_timing.end_to_end_ms << " ms (stddev="
              << r.end_to_end_stddev_ms << ")\n";
    std::cout << "Kernel attributes      : regs/thread=" << r.kernel_resources.registers_per_thread
              << ", static_smem=" << r.kernel_resources.static_shared_mem_bytes << " B"
              << ", blocks/SM=" << r.kernel_resources.max_active_blocks_per_sm
              << ", theo_occ=" << std::setprecision(1) << r.kernel_resources.theoretical_occupancy_pct << "%\n";
    if (r.validated) {
        std::cout << std::scientific << std::setprecision(3);
        std::cout << "Max absolute error     : " << r.max_abs_error << "\n";
        std::cout << "Max relative error     : " << r.max_rel_error << "\n";
        std::cout << "Validation status      : " << (r.validation_passed ? "PASS" : "FAIL") << "\n";
    } else {
        std::cout << "Validation status      : SKIPPED\n";
    }
}

void print_profile_summary(
    const std::vector<gpu_mgr::WorkloadProfileRecord>& records,
    const std::string& results_dir) {
    std::cout << "\n=== Solo Workload Profiling Summary ===\n";
    for (const auto& r : records) {
        const auto& ex = r.execution;
        const auto& kr = ex.kernel_resources;
        const auto& tel = r.telemetry;
        std::cout << "\n[" << r.workload_id << "] (" << gpu_mgr::workload_type_to_string(r.type)
                  << ", " << r.size_tier << ", " << ex.dimensions_summary << ")\n";
        std::cout << std::fixed << std::setprecision(4)
                  << "  Timing (ms)  : kernel=" << ex.average_timing.kernel_time_ms
                  << " [min=" << ex.kernel_time_min_ms
                  << ", max=" << ex.kernel_time_max_ms
                  << ", std=" << ex.kernel_time_stddev_ms << "]"
                  << ", h2d=" << ex.average_timing.h2d_time_ms
                  << ", d2h=" << ex.average_timing.d2h_time_ms
                  << ", e2e=" << ex.average_timing.end_to_end_ms << "\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "  Resources    : regs=" << kr.registers_per_thread
                  << ", smem=" << kr.static_shared_mem_bytes << " B"
                  << ", occ=" << kr.theoretical_occupancy_pct << "%"
                  << ", est_vram=" << bytes_to_mib(ex.estimated_vram_bytes) << " MiB"
                  << ", peak_cuda_vram=" << bytes_to_mib(ex.peak_vram_used_bytes) << " MiB\n";
        std::cout << std::fixed << std::setprecision(3)
                  << "  Throughput   : AI=" << r.arithmetic_intensity_flops_per_byte << " FLOP/B"
                  << ", eff_GFLOPS=" << r.effective_gflops
                  << ", eff_BW=" << r.effective_dram_bandwidth_gbps << " GB/s\n";
        std::cout << std::fixed << std::setprecision(1)
                  << "  Telemetry    : src=" << (tel.nvml_used ? "NVML" : "CUDA_FALLBACK")
                  << ", samples=" << tel.sample_count << " (@" << tel.sampling_interval_ms << " ms)";
        if (tel.utilization_supported) {
            std::cout << ", gpu_util_avg=" << tel.gpu_util_avg_pct << "% (max=" << tel.gpu_util_max_pct << "%)"
                      << ", mem_util_avg=" << tel.mem_util_avg_pct << "% (max=" << tel.mem_util_max_pct << "%)";
        }
        if (tel.power_supported) {
            std::cout << ", power_avg=" << tel.power_avg_w << " W (max=" << tel.power_max_w << " W)";
        }
        if (tel.temperature_supported) {
            std::cout << ", temp_avg=" << tel.temp_avg_c << " C";
        }
        std::cout << "\n";
        std::cout << "  Validation   : "
                  << (ex.validated ? (ex.validation_passed ? "PASS" : "FAIL") : "SKIPPED")
                  << " | Classification: " << r.resource_classification << "\n";
    }
    std::cout << "\nExported CSVs to '" << results_dir << "/profiling_results.csv' and '"
              << results_dir << "/gpu_telemetry.csv'.\n";
}

void print_pairwise_summary(const std::vector<gpu_mgr::PairwiseExperimentRecord>& pairs) {
    std::cout << "\n=== Pairwise Interference & Compatibility Matrix ===\n";
    for (const auto& p : pairs) {
        std::cout << "\n[" << p.pair_id << "] (" << p.dimensions_a << " + " << p.dimensions_b << ")\n";
        std::cout << std::fixed << std::setprecision(4)
                  << "  Kernel (ms)  : solo=(" << p.solo_kernel_a_ms << ", " << p.solo_kernel_b_ms
                  << "), seq=" << p.seq_pair_kernel_makespan_ms
                  << ", conc=" << p.conc_pair_kernel_makespan_ms
                  << ", shared=(" << p.shared_kernel_a_ms << ", " << p.shared_kernel_b_ms << ")\n"
                  << "  Kernel ratio : slowdown=(" << p.kernel_slowdown_a << "x, " << p.kernel_slowdown_b
                  << "x), imp=" << std::setprecision(2) << p.kernel_makespan_improvement_pct << "%"
                  << ", score=" << std::setprecision(3) << p.kernel_compatibility_score
                  << ", overlap=" << (p.hardware_kernel_overlap_observed ? "YES" : "NO")
                  << " (" << std::setprecision(4) << p.avg_kernel_overlap_ms << " ms)\n"
                  << "  E2E (ms)     : solo=(" << p.solo_e2e_a_ms << ", " << p.solo_e2e_b_ms
                  << "), seq=" << p.seq_pair_e2e_makespan_ms
                  << ", conc=" << p.conc_pair_e2e_makespan_ms
                  << ", shared=(" << p.shared_e2e_a_ms << ", " << p.shared_e2e_b_ms << ")\n"
                  << "  E2E ratio    : slowdown=(" << p.e2e_slowdown_a << "x, " << p.e2e_slowdown_b
                  << "x), imp=" << std::setprecision(2) << p.e2e_makespan_improvement_pct << "%"
                  << ", score=" << std::setprecision(3) << p.e2e_compatibility_score << "\n"
                  << "  Beneficial   : kernel=" << (p.beneficial_kernel_policy ? "YES" : "NO")
                  << ", e2e=" << (p.beneficial_e2e_policy ? "YES" : "NO")
                  << " | Validated=" << (p.both_validated ? "PASS" : "FAIL") << "\n";
    }
}

void print_schedule_summary(const gpu_mgr::ScheduleExecutionSummary& s) {
    std::cout << "\n=== Schedule Summary: " << s.strategy_name << " ===\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Scheduling overhead    : " << s.scheduling_overhead_ms << " ms\n";
    std::cout << "Kernel makespan        : " << s.total_kernel_makespan_ms
              << " ms (stddev=" << s.total_kernel_makespan_stddev_ms << ")\n";
    std::cout << "End-to-End makespan    : " << s.total_e2e_makespan_ms
              << " ms (stddev=" << s.total_e2e_makespan_stddev_ms << ", includes sched overhead)\n";
    std::cout << std::setprecision(2);
    std::cout << "Kernel throughput      : " << s.kernel_throughput_wps << " workloads/s\n";
    std::cout << "E2E throughput         : " << s.e2e_throughput_wps << " workloads/s\n";
    std::cout << std::setprecision(4);
    std::cout << "Kernel slowdown        : avg=" << s.avg_kernel_slowdown
              << "x, max=" << s.max_kernel_slowdown << "x\n";
    std::cout << "E2E slowdown           : avg=" << s.avg_e2e_slowdown
              << "x, max=" << s.max_e2e_slowdown << "x\n";
    std::cout << std::setprecision(2);
    std::cout << "Peak CUDA VRAM used    : " << bytes_to_mib(s.peak_cuda_vram_used_bytes) << " MiB\n";
    std::cout << "Hardware overlap obs.  : " << (s.hardware_overlap_observed ? "YES" : "NO") << "\n";
    std::cout << "All outputs validated  : " << (s.all_validated ? "PASS" : "FAIL") << "\n";
    for (const auto& o : s.outcomes) {
        std::cout << "  - " << o.workload_id << " [stream " << o.assigned_stream_index << "]"
                  << std::setprecision(4)
                  << " k_shared=" << o.shared_kernel_ms << " ms (" << o.kernel_slowdown << "x)"
                  << ", e2e_shared=" << o.shared_e2e_ms << " ms (" << o.e2e_slowdown << "x)"
                  << ", valid=" << (o.validation_passed ? "PASS" : "FAIL") << "\n";
    }
    if (!s.decisions.empty() && s.strategy == gpu_mgr::SchedulingStrategy::Heuristic) {
        std::cout << "Decisions:\n";
        for (const auto& d : s.decisions) {
            std::cout << "  [" << d.step_index << "] " << d.action << " (" << d.workload_a_id;
            if (!d.workload_b_id.empty()) {
                std::cout << " + " << d.workload_b_id;
            }
            std::cout << ") pred_ms=" << d.predicted_conc_ms
                      << " actual_ms=" << d.actual_makespan_ms
                      << " | " << d.reason << "\n";
        }
    }
}

void print_execution_report(const gpu_mgr::ExecutionBatchReport& rep, const std::string& output_dir) {
    std::cout << "\n=== ExecutionManager Report [" << rep.run_id << "] ===\n";
    std::cout << "Scheduler              : " << rep.scheduler_name << "\n";
    std::cout << "Batch status           : " << (rep.all_succeeded ? "SUCCEEDED" : "FAILED") << "\n";
    std::cout << "All validated          : " << (rep.all_validated ? "PASS" : "FAIL/SKIPPED") << "\n";
    std::cout << "Hardware overlap obs.  : " << (rep.hardware_overlap_observed ? "YES" : "NO") << "\n";
    if (!rep.error_summary.empty()) {
        std::cout << "Error summary          : " << rep.error_summary << "\n";
    }
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Scheduling overhead    : " << rep.scheduling_overhead_ms << " ms\n";
    std::cout << "Execution overhead     : " << rep.execution_overhead_ms << " ms\n";
    std::cout << "Telemetry overhead     : " << rep.telemetry_overhead_ms << " ms\n";
    std::cout << "Kernel makespan (Evt)  : " << rep.total_kernel_makespan_ms
              << " ms (stddev=" << rep.total_kernel_makespan_stddev_ms << ")\n";
    std::cout << "Host makespan (Wall)   : " << rep.total_host_makespan_ms
              << " ms (stddev=" << rep.total_host_makespan_stddev_ms << ")\n";
    std::cout << std::setprecision(2);
    std::cout << "Kernel / Host thruput  : " << rep.kernel_throughput_wps << " / "
              << rep.host_throughput_wps << " workloads/s\n";
    std::cout << std::setprecision(4);
    std::cout << "Kernel slowdown        : avg=" << rep.avg_kernel_slowdown
              << "x, max=" << rep.max_kernel_slowdown << "x\n";
    std::cout << std::setprecision(2);
    std::cout << "Device peak VRAM used  : " << bytes_to_mib(rep.device_peak_vram_used_bytes) << " MiB\n";
    std::cout << "Records:\n";
    for (const auto& r : rep.records) {
        std::cout << "  - " << r.workload_id << " [" << gpu_mgr::execution_status_to_string(r.status)
                  << ", " << r.cuda_stream_id << "]"
                  << std::setprecision(4)
                  << " alloc=" << r.alloc_time_ms << " ms"
                  << ", h2d=" << r.h2d_time_ms << " ms"
                  << ", kernel=" << r.kernel_time_ms << " ms (" << r.kernel_slowdown << "x)"
                  << ", d2h=" << r.d2h_time_ms << " ms"
                  << ", host_total=" << r.host_total_time_ms << " ms"
                  << ", valid=" << (r.validation_passed ? "PASS" : "FAIL") << "\n";
        if (!r.error_message.empty()) {
            std::cout << "      error (" << gpu_mgr::execution_stage_to_string(r.failed_stage)
                      << "): " << r.error_message << "\n";
        }
    }
    std::cout << "Exported execution logs to '" << output_dir << "/execution_records.csv' and '"
              << output_dir << "/execution_report.json'.\n";
}

std::vector<gpu_mgr::WorkloadProfileConfig> load_scheduler_workloads(
    const std::string& config_csv_path,
    const std::string& custom_config_csv_path,
    const std::string& suite_tier,
    bool warmup_overridden,
    int warmup_runs,
    bool reps_overridden,
    int repetitions) {
    if (!config_csv_path.empty() && !custom_config_csv_path.empty()) {
        throw std::invalid_argument("Specify either --config or --custom-config, not both.");
    }
    std::vector<gpu_mgr::WorkloadProfileConfig> configs;
    if (!custom_config_csv_path.empty()) {
        configs = gpu_mgr::WorkloadProfiler::load_custom_workloads_csv(custom_config_csv_path);
    } else if (!config_csv_path.empty()) {
        configs = gpu_mgr::WorkloadProfiler::load_workload_configs_csv(config_csv_path);
    } else if (std::filesystem::exists("experiments/scheduler_config.csv")) {
        configs = gpu_mgr::WorkloadProfiler::load_workload_configs_csv(
            "experiments/scheduler_config.csv");
    } else {
        configs = gpu_mgr::WorkloadProfiler::default_workload_configs(
            suite_tier == "all" ? "large" : suite_tier);
    }

    if (suite_tier != "all" && custom_config_csv_path.empty()) {
        std::vector<gpu_mgr::WorkloadProfileConfig> filtered;
        for (const auto& c : configs) {
            if (c.size_tier == suite_tier) {
                filtered.push_back(c);
            }
        }
        if (!filtered.empty()) {
            configs = std::move(filtered);
        }
    }

    for (auto& c : configs) {
        if (warmup_overridden) {
            c.warmup_runs = warmup_runs;
        }
        if (reps_overridden) {
            c.repetitions = repetitions;
        }
    }
    return configs;
}

}  // namespace

int main(int argc, char** argv) {
    bool run_info = false;
    bool run_verify = false;
    bool run_profile = false;
    bool run_mode = false;
    bool run_exec = false;
    bool run_compare = false;
    bool run_single_workload = false;
    bool run_all_workloads = false;
    std::string workload_name;
    std::string mode_name;
    std::string exec_strategy_name;
    std::string run_id_arg;

    std::string config_csv_path;
    std::string custom_config_csv_path;
    std::string profile_csv_override;
    std::string compat_csv_override;
    bool custom_calibrate = false;
    std::string input_a_bin_path;
    std::string input_b_bin_path;
    std::string output_bin_path;
    std::string suite_tier = "all";
    std::string output_dir = "results";
    int sample_ms = 5;
    bool enable_telemetry = true;

    gpu_mgr::HeuristicPolicy heuristic_policy;

    int device_index = 0;
    int warmup_runs = 2;
    int repetitions = 5;
    bool warmup_overridden = false;
    bool reps_overridden = false;
    bool validate = true;

    gpu_mgr::MatrixMultiplicationConfig matmul_cfg;
    gpu_mgr::Convolution2DConfig conv_cfg;
    std::size_t elements_arg = 1U << 22;
    bool elements_overridden = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for argument: " + flag);
            }
            return argv[++i];
        };

        try {
            if (arg == "--help" || arg == "-h") {
                print_help();
                return 0;
            } else if (arg == "--device-info") {
                run_info = true;
            } else if (arg == "--verify") {
                run_verify = true;
            } else if (arg == "--profile") {
                run_profile = true;
            } else if (arg == "--mode") {
                run_mode = true;
                mode_name = require_value(arg);
            } else if (arg == "--exec") {
                run_exec = true;
                exec_strategy_name = require_value(arg);
            } else if (arg == "--run-id") {
                run_id_arg = require_value(arg);
            } else if (arg == "--no-telemetry") {
                enable_telemetry = false;
            } else if (arg == "--profile-csv") {
                profile_csv_override = require_value(arg);
            } else if (arg == "--compat-csv") {
                compat_csv_override = require_value(arg);
            } else if (arg == "--custom-config") {
                custom_config_csv_path = require_value(arg);
            } else if (arg == "--custom-calibrate") {
                custom_calibrate = true;
            } else if (arg == "--input-a") {
                input_a_bin_path = require_value(arg);
            } else if (arg == "--input-b") {
                input_b_bin_path = require_value(arg);
            } else if (arg == "--output-bin") {
                output_bin_path = require_value(arg);
            } else if (arg == "--compare") {
                run_compare = true;
            } else if (arg == "--metric") {
                heuristic_policy.metric_target =
                    gpu_mgr::parse_optimization_metric(require_value(arg));
            } else if (arg == "--max-slowdown") {
                heuristic_policy.max_slowdown_threshold = std::stod(require_value(arg));
            } else if (arg == "--min-improvement") {
                heuristic_policy.min_makespan_improvement_pct = std::stod(require_value(arg));
            } else if (arg == "--vram-margin") {
                heuristic_policy.vram_safety_margin_fraction = std::stod(require_value(arg));
            } else if (arg == "--zero-cal") {
                heuristic_policy.enable_zero_cal_fallback = true;
            } else if (arg == "--config") {
                config_csv_path = require_value(arg);
            } else if (arg == "--suite") {
                suite_tier = require_value(arg);
            } else if (arg == "--output-dir") {
                output_dir = require_value(arg);
            } else if (arg == "--sample-ms") {
                sample_ms = std::stoi(require_value(arg));
            } else if (arg == "--workload") {
                run_single_workload = true;
                workload_name = require_value(arg);
            } else if (arg == "--run-all-workloads") {
                run_all_workloads = true;
            } else if (arg == "--device") {
                device_index = std::stoi(require_value(arg));
            } else if (arg == "--warmup") {
                warmup_runs = std::stoi(require_value(arg));
                warmup_overridden = true;
            } else if (arg == "--reps") {
                repetitions = std::stoi(require_value(arg));
                reps_overridden = true;
            } else if (arg == "--no-validate") {
                validate = false;
            } else if (arg == "--m") {
                matmul_cfg.m = std::stoi(require_value(arg));
            } else if (arg == "--k") {
                matmul_cfg.k = std::stoi(require_value(arg));
            } else if (arg == "--n") {
                matmul_cfg.n = std::stoi(require_value(arg));
            } else if (arg == "--height") {
                conv_cfg.height = std::stoi(require_value(arg));
            } else if (arg == "--width") {
                conv_cfg.width = std::stoi(require_value(arg));
            } else if (arg == "--kh") {
                conv_cfg.kernel_height = std::stoi(require_value(arg));
            } else if (arg == "--kw") {
                conv_cfg.kernel_width = std::stoi(require_value(arg));
            } else if (arg == "--elements") {
                elements_arg = static_cast<std::size_t>(std::stoull(require_value(arg)));
                elements_overridden = true;
            } else {
                std::cerr << "Unknown argument: " << arg << "\n";
                print_help();
                return 2;
            }
        } catch (const std::exception& ex) {
            std::cerr << "Argument error: " << ex.what() << "\n";
            return 2;
        }
    }

    if (!run_info && !run_verify && !run_profile && !run_mode && !run_exec && !run_compare &&
        !run_single_workload && !run_all_workloads) {
        run_info = true;
        run_verify = true;
    }

    try {
        if (run_info) {
            print_device_report(device_index);
        }
        if (run_verify) {
            const std::size_t verify_elems = elements_overridden ? elements_arg : (1U << 20);
            if (!run_verification(device_index, verify_elems)) {
                return 1;
            }
        }

        if (run_profile) {
            if (!config_csv_path.empty() && !custom_config_csv_path.empty()) {
                throw std::invalid_argument("Specify either --config or --custom-config, not both.");
            }
            std::vector<gpu_mgr::WorkloadProfileConfig> configs;
            if (!custom_config_csv_path.empty()) {
                configs = gpu_mgr::WorkloadProfiler::load_custom_workloads_csv(
                    custom_config_csv_path);
            } else if (!config_csv_path.empty()) {
                configs = gpu_mgr::WorkloadProfiler::load_workload_configs_csv(config_csv_path);
            } else if (std::filesystem::exists("experiments/workload_config.csv")) {
                configs = gpu_mgr::WorkloadProfiler::load_workload_configs_csv(
                    "experiments/workload_config.csv");
            } else {
                configs = gpu_mgr::WorkloadProfiler::default_workload_configs("all");
            }

            if (suite_tier != "all" && custom_config_csv_path.empty()) {
                std::vector<gpu_mgr::WorkloadProfileConfig> filtered;
                for (const auto& c : configs) {
                    if (c.size_tier == suite_tier) {
                        filtered.push_back(c);
                    }
                }
                if (filtered.empty()) {
                    throw std::invalid_argument("No workload entries matched --suite " + suite_tier);
                }
                configs = std::move(filtered);
            }

            for (auto& c : configs) {
                if (warmup_overridden) {
                    c.warmup_runs = warmup_runs;
                }
                if (reps_overridden) {
                    c.repetitions = repetitions;
                }
            }

            gpu_mgr::ProfilerOptions prof_opts;
            prof_opts.device_index = device_index;
            prof_opts.sampling_interval_ms = sample_ms;
            prof_opts.validate = validate;
            prof_opts.results_dir = output_dir;

            gpu_mgr::WorkloadProfiler profiler;
            const auto records = profiler.profile_suite(configs, prof_opts);
            print_profile_summary(records, output_dir);
            for (const auto& r : records) {
                if (r.execution.validated && !r.execution.validation_passed) {
                    return 1;
                }
            }
        }

        if (run_exec) {
            const auto configs = load_scheduler_workloads(
                config_csv_path, custom_config_csv_path, suite_tier, warmup_overridden,
                warmup_runs, reps_overridden, repetitions);

            gpu_mgr::ExecutionManagerOptions exec_opts;
            if (exec_strategy_name == "sequential") {
                exec_opts.strategy = gpu_mgr::SchedulingStrategy::Sequential;
            } else if (exec_strategy_name == "concurrent") {
                exec_opts.strategy = gpu_mgr::SchedulingStrategy::Concurrent;
            } else if (exec_strategy_name == "heuristic") {
                exec_opts.strategy = gpu_mgr::SchedulingStrategy::Heuristic;
            } else {
                std::cerr << "Unknown --exec strategy: " << exec_strategy_name << "\n";
                return 2;
            }

            exec_opts.run_id = run_id_arg;
            exec_opts.enable_telemetry = enable_telemetry;
            exec_opts.heuristic_policy = heuristic_policy;
            exec_opts.scheduler_options.device_index = device_index;
            exec_opts.scheduler_options.warmup_runs = warmup_runs;
            exec_opts.scheduler_options.repetitions = repetitions;
            exec_opts.scheduler_options.sampling_interval_ms = sample_ms;
            exec_opts.scheduler_options.validate = validate;
            exec_opts.scheduler_options.results_dir = output_dir;
            exec_opts.scheduler_options.profiling_csv_path =
                profile_csv_override.empty()
                    ? (std::filesystem::path(output_dir) / "profiling_results.csv").string()
                    : profile_csv_override;
            exec_opts.scheduler_options.compatibility_csv_path =
                compat_csv_override.empty()
                    ? (heuristic_policy.enable_zero_cal_fallback && !custom_calibrate
                           ? std::string()
                           : (std::filesystem::path(output_dir) / "compatibility_matrix.csv").string())
                    : compat_csv_override;

            std::vector<gpu_mgr::SoloBaselineEntry> custom_baselines;
            std::vector<gpu_mgr::PairwiseExperimentRecord> custom_pairs;
            if (custom_calibrate) {
                const std::string cal_dir =
                    (std::filesystem::path(output_dir) / "calibration").string();
                std::filesystem::create_directories(cal_dir);

                gpu_mgr::ProfilerOptions prof_opts;
                prof_opts.device_index = device_index;
                prof_opts.sampling_interval_ms = sample_ms;
                prof_opts.validate = validate;
                prof_opts.results_dir = cal_dir;

                gpu_mgr::WorkloadProfiler profiler;
                profiler.profile_suite(configs, prof_opts);
                const std::string cal_prof_csv =
                    (std::filesystem::path(cal_dir) / "profiling_results.csv").string();
                custom_baselines =
                    gpu_mgr::PairwiseAnalyzer::load_solo_baselines_csv(cal_prof_csv);
                exec_opts.scheduler_options.profiling_csv_path = cal_prof_csv;

                if (configs.size() >= 2) {
                    gpu_mgr::SchedulerOptions cal_sched_opts = exec_opts.scheduler_options;
                    cal_sched_opts.results_dir = cal_dir;
                    custom_pairs = gpu_mgr::PairwiseAnalyzer::measure_all_pairs(
                        configs, custom_baselines, cal_sched_opts, heuristic_policy);
                    exec_opts.scheduler_options.compatibility_csv_path =
                        (std::filesystem::path(cal_dir) / "compatibility_matrix.csv").string();
                }
            }

            gpu_mgr::ExecutionManager manager;
            const auto rep = manager.execute(configs, exec_opts, custom_baselines, custom_pairs);
            print_execution_report(rep, output_dir);
            if (!rep.all_succeeded) {
                return 1;
            }
        }

        if (run_mode || run_compare) {
            const auto configs = load_scheduler_workloads(
                config_csv_path, custom_config_csv_path, suite_tier, warmup_overridden,
                warmup_runs, reps_overridden, repetitions);

            gpu_mgr::SchedulerOptions sched_opts;
            sched_opts.device_index = device_index;
            sched_opts.warmup_runs = warmup_runs;
            sched_opts.repetitions = repetitions;
            sched_opts.sampling_interval_ms = sample_ms;
            sched_opts.validate = validate;
            sched_opts.results_dir = output_dir;
            sched_opts.profiling_csv_path =
                profile_csv_override.empty()
                    ? (std::filesystem::path(output_dir) / "profiling_results.csv").string()
                    : profile_csv_override;
            sched_opts.compatibility_csv_path =
                compat_csv_override.empty()
                    ? (heuristic_policy.enable_zero_cal_fallback
                           ? std::string()
                           : (std::filesystem::path(output_dir) / "compatibility_matrix.csv").string())
                    : compat_csv_override;

            if (run_compare) {
                const auto baselines =
                    gpu_mgr::PairwiseAnalyzer::measure_solo_baselines(configs, sched_opts);
                const auto pairs = gpu_mgr::PairwiseAnalyzer::measure_all_pairs(
                    configs, baselines, sched_opts, heuristic_policy);
                print_pairwise_summary(pairs);

                gpu_mgr::SequentialScheduler seq;
                const auto seq_res = seq.execute(configs, sched_opts);
                print_schedule_summary(seq_res);

                gpu_mgr::ConcurrentScheduler conc(baselines);
                const auto conc_res = conc.execute(configs, sched_opts);
                print_schedule_summary(conc_res);

                gpu_mgr::HeuristicScheduler heur(heuristic_policy, baselines, pairs);
                const auto heur_res = heur.execute(configs, sched_opts);
                print_schedule_summary(heur_res);

                auto pct_imp = [](double base, double prop) {
                    return (base > 0.0) ? (((base - prop) / base) * 100.0) : 0.0;
                };
                std::cout << "\n=== Strategy Comparison Summary ===\n"
                          << std::fixed << std::setprecision(4)
                          << "Kernel Makespan (ms) : seq=" << seq_res.total_kernel_makespan_ms
                          << ", conc=" << conc_res.total_kernel_makespan_ms
                          << " (" << std::setprecision(2)
                          << pct_imp(seq_res.total_kernel_makespan_ms, conc_res.total_kernel_makespan_ms)
                          << "%)"
                          << ", heur=" << std::setprecision(4) << heur_res.total_kernel_makespan_ms
                          << " (" << std::setprecision(2)
                          << pct_imp(seq_res.total_kernel_makespan_ms, heur_res.total_kernel_makespan_ms)
                          << "%)\n"
                          << "E2E Makespan (ms)    : seq=" << std::setprecision(4)
                          << seq_res.total_e2e_makespan_ms
                          << ", conc=" << conc_res.total_e2e_makespan_ms
                          << " (" << std::setprecision(2)
                          << pct_imp(seq_res.total_e2e_makespan_ms, conc_res.total_e2e_makespan_ms)
                          << "%)"
                          << ", heur=" << std::setprecision(4) << heur_res.total_e2e_makespan_ms
                          << " (" << std::setprecision(2)
                          << pct_imp(seq_res.total_e2e_makespan_ms, heur_res.total_e2e_makespan_ms)
                          << "%)\n";

                if (!seq_res.all_validated || !conc_res.all_validated || !heur_res.all_validated) {
                    return 1;
                }
            } else if (mode_name == "sequential") {
                gpu_mgr::SequentialScheduler seq;
                const auto res = seq.execute(configs, sched_opts);
                print_schedule_summary(res);
                if (!res.all_validated) {
                    return 1;
                }
            } else if (mode_name == "concurrent") {
                gpu_mgr::ConcurrentScheduler conc;
                const auto res = conc.execute(configs, sched_opts);
                print_schedule_summary(res);
                if (!res.all_validated) {
                    return 1;
                }
            } else if (mode_name == "pairwise") {
                std::vector<gpu_mgr::SoloBaselineEntry> baselines;
                if (std::filesystem::exists(sched_opts.profiling_csv_path)) {
                    baselines = gpu_mgr::PairwiseAnalyzer::load_solo_baselines_csv(
                        sched_opts.profiling_csv_path);
                } else {
                    baselines =
                        gpu_mgr::PairwiseAnalyzer::measure_solo_baselines(configs, sched_opts);
                }
                const auto pairs = gpu_mgr::PairwiseAnalyzer::measure_all_pairs(
                    configs, baselines, sched_opts, heuristic_policy);
                print_pairwise_summary(pairs);
                for (const auto& p : pairs) {
                    if (!p.both_validated) {
                        return 1;
                    }
                }
            } else if (mode_name == "heuristic") {
                gpu_mgr::HeuristicScheduler heur(heuristic_policy);
                const auto res = heur.execute(configs, sched_opts);
                print_schedule_summary(res);
                if (!res.all_validated) {
                    return 1;
                }
            } else {
                std::cerr << "Unknown scheduler mode: " << mode_name << "\n";
                return 2;
            }
        }

        gpu_mgr::WorkloadRunConfig run_cfg;
        run_cfg.device_index = device_index;
        run_cfg.warmup_runs = warmup_runs;
        run_cfg.repetitions = repetitions;
        run_cfg.validate = validate;

        std::vector<std::unique_ptr<gpu_mgr::IWorkload>> workloads_to_run;
        if (run_single_workload) {
            const gpu_mgr::WorkloadType type = gpu_mgr::parse_workload_type(workload_name);
            switch (type) {
                case gpu_mgr::WorkloadType::MatrixMultiplication:
                    if (!input_a_bin_path.empty() || !input_b_bin_path.empty()) {
                        if (input_a_bin_path.empty() || input_b_bin_path.empty()) {
                            throw std::invalid_argument(
                                "MatMul external inputs require both --input-a and --input-b.");
                        }
                        if (matmul_cfg.m <= 0 || matmul_cfg.k <= 0 || matmul_cfg.n <= 0) {
                            throw std::invalid_argument("Matrix dimensions M, K, and N must all be > 0.");
                        }
                        matmul_cfg.external_a = gpu_mgr::load_float32_binary(
                            input_a_bin_path,
                            static_cast<std::size_t>(matmul_cfg.m) * static_cast<std::size_t>(matmul_cfg.k),
                            "MatMul A");
                        matmul_cfg.external_b = gpu_mgr::load_float32_binary(
                            input_b_bin_path,
                            static_cast<std::size_t>(matmul_cfg.k) * static_cast<std::size_t>(matmul_cfg.n),
                            "MatMul B");
                    }
                    workloads_to_run.push_back(gpu_mgr::create_matrix_multiplication_workload(matmul_cfg));
                    break;
                case gpu_mgr::WorkloadType::Convolution2D:
                    if (!input_a_bin_path.empty() || !input_b_bin_path.empty()) {
                        if (input_a_bin_path.empty() || input_b_bin_path.empty()) {
                            throw std::invalid_argument(
                                "Conv2D external inputs require both --input-a and --input-b.");
                        }
                        if (conv_cfg.height <= 0 || conv_cfg.width <= 0 ||
                            conv_cfg.kernel_height <= 0 || conv_cfg.kernel_width <= 0) {
                            throw std::invalid_argument(
                                "Conv2D input and kernel dimensions must all be > 0.");
                        }
                        conv_cfg.external_input = gpu_mgr::load_float32_binary(
                            input_a_bin_path,
                            static_cast<std::size_t>(conv_cfg.height) * static_cast<std::size_t>(conv_cfg.width),
                            "Conv2D input");
                        conv_cfg.external_filter = gpu_mgr::load_float32_binary(
                            input_b_bin_path,
                            static_cast<std::size_t>(conv_cfg.kernel_height) *
                                static_cast<std::size_t>(conv_cfg.kernel_width),
                            "Conv2D filter");
                    }
                    workloads_to_run.push_back(gpu_mgr::create_convolution_2d_workload(conv_cfg));
                    break;
                case gpu_mgr::WorkloadType::VectorAddition: {
                    gpu_mgr::VectorAdditionConfig vec_cfg;
                    vec_cfg.num_elements = elements_arg;
                    if (!input_a_bin_path.empty() || !input_b_bin_path.empty()) {
                        if (input_a_bin_path.empty() || input_b_bin_path.empty()) {
                            throw std::invalid_argument(
                                "VecAdd external inputs require both --input-a and --input-b.");
                        }
                        vec_cfg.external_a = gpu_mgr::load_float32_binary(
                            input_a_bin_path, vec_cfg.num_elements, "VecAdd A");
                        vec_cfg.external_b = gpu_mgr::load_float32_binary(
                            input_b_bin_path, vec_cfg.num_elements, "VecAdd B");
                    }
                    workloads_to_run.push_back(gpu_mgr::create_vector_addition_workload(vec_cfg));
                    break;
                }
                case gpu_mgr::WorkloadType::ParallelReduction: {
                    gpu_mgr::ParallelReductionConfig red_cfg;
                    red_cfg.num_elements = elements_arg;
                    if (!input_b_bin_path.empty()) {
                        throw std::invalid_argument(
                            "Parallel reduction accepts only --input-a; --input-b is invalid.");
                    }
                    if (!input_a_bin_path.empty()) {
                        red_cfg.external_input = gpu_mgr::load_float32_binary(
                            input_a_bin_path, red_cfg.num_elements, "Reduction input");
                    }
                    workloads_to_run.push_back(gpu_mgr::create_parallel_reduction_workload(red_cfg));
                    break;
                }
            }
        } else if (run_all_workloads) {
            if (!input_a_bin_path.empty() || !input_b_bin_path.empty() || !output_bin_path.empty()) {
                throw std::invalid_argument(
                    "--input-a, --input-b, and --output-bin only apply to single --workload or --custom-config runs.");
            }
            gpu_mgr::VectorAdditionConfig vec_cfg;
            vec_cfg.num_elements = elements_arg;
            gpu_mgr::ParallelReductionConfig red_cfg;
            red_cfg.num_elements = elements_arg;

            workloads_to_run.push_back(gpu_mgr::create_matrix_multiplication_workload(matmul_cfg));
            workloads_to_run.push_back(gpu_mgr::create_convolution_2d_workload(conv_cfg));
            workloads_to_run.push_back(gpu_mgr::create_vector_addition_workload(vec_cfg));
            workloads_to_run.push_back(gpu_mgr::create_parallel_reduction_workload(red_cfg));
        }

        for (auto& workload : workloads_to_run) {
            const gpu_mgr::WorkloadExecutionResult result = workload->run_benchmark(run_cfg);
            print_workload_result(result);
            if (result.validated && !result.validation_passed) {
                return 1;
            }
            if (run_single_workload && !output_bin_path.empty()) {
                if (!workload->export_output_binary(output_bin_path)) {
                    throw std::runtime_error("Failed to export output binary: " + output_bin_path);
                }
                std::cout << "Output binary exported : " << output_bin_path << "\n";
            }
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Fatal error: " << ex.what() << "\n";
        return 1;
    }
}
