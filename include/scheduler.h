#pragma once

#include "gpu_monitor.h"
#include "profiler.h"
#include "workload.h"

#include <cstddef>
#include <string>
#include <vector>

namespace gpu_mgr {

/**
 * @brief Supported single-GPU scheduling strategies.
 */
enum class SchedulingStrategy {
    Sequential,
    Concurrent,
    Heuristic
};

/**
 * @brief Timing boundary targeted by heuristic co-location comparisons.
 */
enum class OptimizationMetric {
    KernelTime,
    EndToEndTime
};

std::string scheduling_strategy_to_string(SchedulingStrategy strategy);
std::string optimization_metric_to_string(OptimizationMetric metric);
OptimizationMetric parse_optimization_metric(const std::string& name);

/**
 * @brief Common configuration options for scheduler and pairwise experiments.
 */
struct SchedulerOptions {
    int device_index = 0;
    int warmup_runs = 2;
    int repetitions = 5;
    int sampling_interval_ms = 5;
    bool validate = true;
    bool alternate_submission_order = true;
    std::string results_dir = "results";
    std::string profiling_csv_path = "results/profiling_results.csv";
    std::string compatibility_csv_path = "results/compatibility_matrix.csv";
};

/**
 * @brief Configurable thresholds governing the deterministic greedy pairwise heuristic.
 */
struct HeuristicPolicy {
    double max_slowdown_threshold = 1.35;
    double min_makespan_improvement_pct = 5.0;
    double vram_safety_margin_fraction = 0.10;
    OptimizationMetric metric_target = OptimizationMetric::KernelTime;
    bool enable_zero_cal_fallback = false;
};

/**
 * @brief Deterministic analytical contention prediction for an uncalibrated workload pair.
 */
struct ZeroCalPairPrediction {
    double sm_waves_a = 0.0;
    double sm_waves_b = 0.0;
    double arithmetic_intensity_a = 0.0;
    double arithmetic_intensity_b = 0.0;
    double duration_asymmetry = 1.0;
    double predicted_seq_ms = 0.0;
    double predicted_conc_ms = 0.0;
    double predicted_slowdown_a = 1.0;
    double predicted_slowdown_b = 1.0;
    double predicted_improvement_pct = 0.0;
    double compatibility_score = 0.0;
    std::string explanation;
};

/**
 * @brief Per-workload execution, slowdown, interference, and validation outcome.
 */
struct WorkloadScheduleOutcome {
    std::string workload_id;
    WorkloadType type = WorkloadType::VectorAddition;
    std::string dimensions;
    std::size_t estimated_vram_bytes = 0;
    int assigned_stream_index = 0;

    double solo_kernel_ms = 0.0;
    double shared_kernel_ms = 0.0;
    double kernel_slowdown = 1.0;
    double kernel_interference_pct = 0.0;

    double solo_e2e_ms = 0.0;
    double shared_e2e_ms = 0.0;
    double e2e_slowdown = 1.0;
    double e2e_interference_pct = 0.0;

    bool validated = false;
    bool validation_passed = false;
    double max_abs_error = 0.0;
};

/**
 * @brief Measured pairwise interference and derived compatibility record for two workloads.
 */
struct PairwiseExperimentRecord {
    std::string pair_id;
    WorkloadProfileConfig workload_a;
    WorkloadProfileConfig workload_b;
    std::string dimensions_a;
    std::string dimensions_b;

    std::size_t vram_a_bytes = 0;
    std::size_t vram_b_bytes = 0;
    std::size_t combined_vram_bytes = 0;
    std::size_t peak_cuda_vram_used_bytes = 0;

    int warmup_runs = 0;
    int repetitions = 0;

    // Kernel-stage timing boundary (CUDA Events with common GPU start barrier)
    double solo_kernel_a_ms = 0.0;
    double solo_kernel_b_ms = 0.0;
    double seq_pair_kernel_makespan_ms = 0.0;
    double shared_kernel_a_ms = 0.0;
    double shared_kernel_b_ms = 0.0;
    double conc_pair_kernel_makespan_ms = 0.0;
    double conc_pair_kernel_stddev_ms = 0.0;
    double kernel_slowdown_a = 1.0;
    double kernel_slowdown_b = 1.0;
    double kernel_interference_a_pct = 0.0;
    double kernel_interference_b_pct = 0.0;
    double kernel_makespan_improvement_pct = 0.0;
    double kernel_throughput_wps = 0.0;
    double kernel_compatibility_score = 0.0;
    bool hardware_kernel_overlap_observed = false;
    double avg_kernel_overlap_ms = 0.0;

    // End-to-end stream submission boundary (alloc + H2D + kernel + D2H + free)
    double solo_e2e_a_ms = 0.0;
    double solo_e2e_b_ms = 0.0;
    double seq_pair_e2e_makespan_ms = 0.0;
    double shared_e2e_a_ms = 0.0;
    double shared_e2e_b_ms = 0.0;
    double conc_pair_e2e_makespan_ms = 0.0;
    double conc_pair_e2e_stddev_ms = 0.0;
    double e2e_slowdown_a = 1.0;
    double e2e_slowdown_b = 1.0;
    double e2e_interference_a_pct = 0.0;
    double e2e_interference_b_pct = 0.0;
    double e2e_makespan_improvement_pct = 0.0;
    double e2e_throughput_wps = 0.0;
    double e2e_compatibility_score = 0.0;

    bool beneficial_kernel_policy = false;
    bool beneficial_e2e_policy = false;
    bool both_validated = false;
    GpuTelemetrySummary telemetry;
};

/**
 * @brief Logged heuristic decision record distinguishing predicted vs actual outcomes.
 */
struct SchedulingDecisionRecord {
    int step_index = 0;
    std::string action;  // CO_LOCATE, SEQUENTIAL, REJECT_PAIR
    std::string workload_a_id;
    std::string workload_b_id;
    std::size_t required_vram_bytes = 0;
    std::size_t available_vram_bytes = 0;

    double predicted_seq_ms = 0.0;
    double predicted_conc_ms = 0.0;
    double predicted_improvement_pct = 0.0;
    double predicted_slowdown_a = 1.0;
    double predicted_slowdown_b = 1.0;
    double compatibility_score = 0.0;

    double actual_makespan_ms = 0.0;
    double actual_slowdown_a = 1.0;
    double actual_slowdown_b = 1.0;
    std::string reason;
};

/**
 * @brief Aggregated result of running a scheduling strategy over a workload batch.
 */
struct ScheduleExecutionSummary {
    std::string strategy_name;
    SchedulingStrategy strategy = SchedulingStrategy::Sequential;
    int warmup_runs = 0;
    int repetitions = 0;

    double scheduling_overhead_ms = 0.0;
    double total_kernel_makespan_ms = 0.0;
    double total_kernel_makespan_stddev_ms = 0.0;
    double total_e2e_makespan_ms = 0.0;
    double total_e2e_makespan_stddev_ms = 0.0;

    double kernel_throughput_wps = 0.0;
    double e2e_throughput_wps = 0.0;
    double avg_kernel_slowdown = 1.0;
    double max_kernel_slowdown = 1.0;
    double avg_e2e_slowdown = 1.0;
    double max_e2e_slowdown = 1.0;

    std::size_t peak_cuda_vram_used_bytes = 0;
    bool all_validated = false;
    bool hardware_overlap_observed = false;

    std::vector<WorkloadScheduleOutcome> outcomes;
    std::vector<SchedulingDecisionRecord> decisions;
    GpuTelemetrySummary telemetry;
};

/**
 * @brief Solo timing baseline entry used for slowdown/interference calculations.
 */
struct SoloBaselineEntry {
    std::string workload_id;
    WorkloadType type = WorkloadType::VectorAddition;
    std::string dimensions;
    std::size_t estimated_vram_bytes = 0;
    double solo_kernel_ms = 0.0;
    double solo_e2e_ms = 0.0;
};

/**
 * @brief Common interface for single-GPU workload schedulers.
 */
class IScheduler {
public:
    virtual ~IScheduler() = default;
    virtual std::string name() const = 0;
    virtual ScheduleExecutionSummary execute(
        const std::vector<WorkloadProfileConfig>& workloads,
        const SchedulerOptions& options) = 0;
};

/**
 * @brief Baseline strategy: executes workloads sequentially one after another.
 */
class SequentialScheduler final : public IScheduler {
public:
    std::string name() const override { return "SequentialScheduler"; }
    ScheduleExecutionSummary execute(
        const std::vector<WorkloadProfileConfig>& workloads,
        const SchedulerOptions& options) override;
};

/**
 * @brief Uncontrolled concurrent strategy: submits all workloads to separate CUDA streams.
 */
class ConcurrentScheduler final : public IScheduler {
public:
    explicit ConcurrentScheduler(std::vector<SoloBaselineEntry> baselines = {})
        : baselines_(std::move(baselines)) {}

    std::string name() const override { return "ConcurrentScheduler"; }
    ScheduleExecutionSummary execute(
        const std::vector<WorkloadProfileConfig>& workloads,
        const SchedulerOptions& options) override;

private:
    std::vector<SoloBaselineEntry> baselines_;
};

/**
 * @brief Runs controlled solo baselines and all unique workload pairs to construct
 *        the empirical compatibility matrix.
 */
class PairwiseAnalyzer {
public:
    static std::vector<SoloBaselineEntry> measure_solo_baselines(
        const std::vector<WorkloadProfileConfig>& workloads,
        const SchedulerOptions& options);

    static std::vector<PairwiseExperimentRecord> measure_all_pairs(
        const std::vector<WorkloadProfileConfig>& workloads,
        const std::vector<SoloBaselineEntry>& solo_baselines,
        const SchedulerOptions& options,
        const HeuristicPolicy& policy = HeuristicPolicy{});

    static std::vector<SoloBaselineEntry> load_solo_baselines_csv(const std::string& csv_path);
    static std::vector<PairwiseExperimentRecord> load_compatibility_matrix_csv(
        const std::string& csv_path);

    static void write_pairwise_interference_csv(
        const std::string& csv_path,
        const std::vector<PairwiseExperimentRecord>& records);
    static void write_compatibility_matrix_csv(
        const std::string& csv_path,
        const std::vector<PairwiseExperimentRecord>& records,
        const HeuristicPolicy& policy);
};

/**
 * @brief Performance-aware greedy pairwise scheduler driven by solo profiles
 *        and measured pairwise compatibility data.
 */
class HeuristicScheduler final : public IScheduler {
public:
    explicit HeuristicScheduler(
        HeuristicPolicy policy = HeuristicPolicy{},
        std::vector<SoloBaselineEntry> baselines = {},
        std::vector<PairwiseExperimentRecord> compatibility_records = {},
        std::size_t simulated_free_vram_override_bytes = 0)
        : policy_(policy),
          baselines_(std::move(baselines)),
          compatibility_records_(std::move(compatibility_records)),
          simulated_free_vram_override_bytes_(simulated_free_vram_override_bytes) {}

    std::string name() const override { return "PerformanceAwareHeuristicScheduler"; }

    /**
     * @brief Plans greedy pairwise co-location and sequential fallback decisions without
     *        executing kernels (useful for deterministic unit testing and dry runs).
     */
    std::vector<SchedulingDecisionRecord> plan_decisions(
        const std::vector<WorkloadProfileConfig>& workloads,
        std::size_t available_vram_bytes,
        std::vector<std::vector<std::size_t>>& out_groups) const;

    /**
     * @brief Predicts pairwise contention and makespan analytically without running
     *        prior pairwise calibration benchmarks (Zero-Calibration Predictor).
     */
    static ZeroCalPairPrediction predict_pair_zero_cal(
        const IWorkload& workload_a,
        const IWorkload& workload_b,
        const HeuristicPolicy& policy,
        int device_index = 0);

    ScheduleExecutionSummary execute(
        const std::vector<WorkloadProfileConfig>& workloads,
        const SchedulerOptions& options) override;

    static void write_schedule_summary_csv(
        const std::string& csv_path,
        const ScheduleExecutionSummary& summary);
    static void write_decisions_csv(
        const std::string& csv_path,
        const std::vector<SchedulingDecisionRecord>& decisions);

private:
    HeuristicPolicy policy_;
    std::vector<SoloBaselineEntry> baselines_;
    std::vector<PairwiseExperimentRecord> compatibility_records_;
    std::size_t simulated_free_vram_override_bytes_ = 0;
};

}  // namespace gpu_mgr
