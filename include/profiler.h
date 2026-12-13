#pragma once

#include "gpu_monitor.h"
#include "workload.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace gpu_mgr {

/**
 * @brief Configurable workload specification used by the solo WorkloadProfiler.
 */
struct WorkloadProfileConfig {
    std::string workload_id;
    WorkloadType type = WorkloadType::VectorAddition;
    std::string size_tier = "medium";

    // Matrix multiplication dimensions: C(m x n) = A(m x k) * B(k x n)
    int m = 0;
    int k = 0;
    int n = 0;

    // 2D convolution dimensions
    int height = 0;
    int width = 0;
    int kernel_height = 0;
    int kernel_width = 0;

    // 1D workload element count (vecadd, reduction)
    std::size_t num_elements = 0;

    int warmup_runs = 2;
    int repetitions = 10;

    // Optional external float32 binary input/output paths (Custom Workload Lab)
    std::string input_a_path;
    std::string input_b_path;
    std::string output_bin_path;
};

/**
 * @brief Complete solo profiling record combining CUDA Event timing, kernel resource
 *        introspection, derived throughput metrics, and device-level telemetry.
 */
struct WorkloadProfileRecord {
    std::string workload_id;
    WorkloadType type = WorkloadType::VectorAddition;
    std::string size_tier;

    WorkloadExecutionResult execution;
    GpuTelemetrySummary telemetry;

    double arithmetic_intensity_flops_per_byte = 0.0;
    double effective_gflops = 0.0;
    double effective_dram_bandwidth_gbps = 0.0;

    std::string resource_classification;
    std::string classification_evidence;
};

/**
 * @brief Options controlling a profiling run.
 */
struct ProfilerOptions {
    int device_index = 0;
    int sampling_interval_ms = 5;
    bool validate = true;
    std::string results_dir = "results";
};

/**
 * @brief Profiles CUDA workloads individually on a single GPU to establish solo baselines.
 */
class WorkloadProfiler {
public:
    /**
     * @brief Loads workload configurations from a CSV file (experiments/workload_config.csv).
     */
    static std::vector<WorkloadProfileConfig> load_workload_configs_csv(const std::string& csv_path);

    /**
     * @brief Loads custom workload configurations with external binary input/output paths (15 columns).
     */
    static std::vector<WorkloadProfileConfig> load_custom_workloads_csv(const std::string& csv_path);

    /**
     * @brief Returns built-in reproducible small/medium/large workload configurations.
     */
    static std::vector<WorkloadProfileConfig> default_workload_configs(
        const std::string& size_tier_filter = "all");

    /**
     * @brief Instantiates a concrete IWorkload from a WorkloadProfileConfig.
     */
    static std::unique_ptr<IWorkload> create_workload(const WorkloadProfileConfig& cfg);

    /**
     * @brief Classifies a profiled workload candidate based on measured throughput and
     *        operational intensity without hardcoding per-workload assumptions.
     */
    static std::string classify_workload_candidate(
        const WorkloadProfileRecord& rec,
        std::string& out_evidence);

    /**
     * @brief Profiles one workload independently while periodically sampling GPU telemetry.
     */
    WorkloadProfileRecord profile_single(
        const WorkloadProfileConfig& cfg,
        const GpuMonitor& monitor,
        const ProfilerOptions& options,
        std::vector<GpuTelemetrySample>* out_samples = nullptr) const;

    /**
     * @brief Profiles a suite of workloads sequentially (each solo) and writes CSV outputs.
     */
    std::vector<WorkloadProfileRecord> profile_suite(
        const std::vector<WorkloadProfileConfig>& configs,
        const ProfilerOptions& options) const;

    static void write_profiling_csv(
        const std::string& csv_path,
        const std::vector<WorkloadProfileRecord>& records);

    static void write_telemetry_csv(
        const std::string& csv_path,
        const std::vector<GpuTelemetrySample>& samples);
};

}  // namespace gpu_mgr
