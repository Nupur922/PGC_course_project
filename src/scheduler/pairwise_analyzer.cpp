#include "scheduler.h"
#include "scheduler_common.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu_mgr {

namespace {

double compute_compatibility_score(double seq_ms, double conc_ms, double max_slowdown) {
    if (conc_ms <= 0.0 || max_slowdown <= 0.0) {
        return 0.0;
    }
    const double speedup_ratio = seq_ms / conc_ms;
    return speedup_ratio / max_slowdown;
}

}  // namespace

std::vector<SoloBaselineEntry> PairwiseAnalyzer::measure_solo_baselines(
    const std::vector<WorkloadProfileConfig>& workloads,
    const SchedulerOptions& options) {
    SchedulerOptions solo_opts = options;
    solo_opts.results_dir.clear();

    SequentialScheduler seq;
    const ScheduleExecutionSummary summary = seq.execute(workloads, solo_opts);

    std::vector<SoloBaselineEntry> baselines;
    baselines.reserve(summary.outcomes.size());
    for (const auto& out : summary.outcomes) {
        SoloBaselineEntry entry;
        entry.workload_id = out.workload_id;
        entry.type = out.type;
        entry.dimensions = out.dimensions;
        entry.estimated_vram_bytes = out.estimated_vram_bytes;
        entry.solo_kernel_ms = out.solo_kernel_ms;
        entry.solo_e2e_ms = out.solo_e2e_ms;
        baselines.push_back(std::move(entry));
    }
    return baselines;
}

std::vector<PairwiseExperimentRecord> PairwiseAnalyzer::measure_all_pairs(
    const std::vector<WorkloadProfileConfig>& workloads,
    const std::vector<SoloBaselineEntry>& solo_baselines,
    const SchedulerOptions& options,
    const HeuristicPolicy& policy) {
    if (workloads.size() < 2) {
        throw std::invalid_argument("measure_all_pairs requires at least 2 workloads.");
    }

    GpuMonitor monitor(options.device_index);
    monitor.initialize();

    std::vector<PairwiseExperimentRecord> records;
    const std::size_t n = workloads.size();
    records.reserve((n * (n - 1)) / 2);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const auto& cfg_a = workloads[i];
            const auto& cfg_b = workloads[j];

            auto inst_a = WorkloadProfiler::create_workload(cfg_a);
            auto inst_b = WorkloadProfiler::create_workload(cfg_b);
            std::vector<IWorkload*> pair_ptrs = {inst_a.get(), inst_b.get()};

            const std::string pair_id = cfg_a.workload_id + "+" + cfg_b.workload_id;
            GpuTelemetrySession telemetry(
                monitor, pair_id, "pair", options.sampling_interval_ms);
            telemetry.start();

            detail::ConcurrentBatchResult batch;
            try {
                batch = detail::execute_concurrent_group(pair_ptrs, options);
            } catch (...) {
                telemetry.stop();
                throw;
            }
            telemetry.stop();

            const SoloBaselineEntry* base_a = detail::find_baseline(solo_baselines, cfg_a);
            const SoloBaselineEntry* base_b = detail::find_baseline(solo_baselines, cfg_b);
            if (base_a == nullptr || base_b == nullptr) {
                throw std::runtime_error("Missing solo baseline for pair: " + pair_id);
            }

            PairwiseExperimentRecord rec;
            rec.pair_id = pair_id;
            rec.workload_a = cfg_a;
            rec.workload_b = cfg_b;
            rec.dimensions_a = inst_a->dimensions_description();
            rec.dimensions_b = inst_b->dimensions_description();
            rec.vram_a_bytes = inst_a->estimated_vram_bytes();
            rec.vram_b_bytes = inst_b->estimated_vram_bytes();
            rec.combined_vram_bytes = rec.vram_a_bytes + rec.vram_b_bytes;
            rec.peak_cuda_vram_used_bytes = batch.peak_cuda_vram_used_bytes;
            rec.warmup_runs = options.warmup_runs;
            rec.repetitions = options.repetitions;

            // Kernel-stage boundary
            rec.solo_kernel_a_ms = base_a->solo_kernel_ms;
            rec.solo_kernel_b_ms = base_b->solo_kernel_ms;
            rec.seq_pair_kernel_makespan_ms = rec.solo_kernel_a_ms + rec.solo_kernel_b_ms;
            rec.shared_kernel_a_ms = batch.per_workload_kernel_ms[0];
            rec.shared_kernel_b_ms = batch.per_workload_kernel_ms[1];
            rec.conc_pair_kernel_makespan_ms = batch.kernel_makespan_ms;
            rec.conc_pair_kernel_stddev_ms = batch.kernel_makespan_stddev_ms;

            rec.kernel_slowdown_a =
                (rec.solo_kernel_a_ms > 0.0) ? (rec.shared_kernel_a_ms / rec.solo_kernel_a_ms) : 1.0;
            rec.kernel_slowdown_b =
                (rec.solo_kernel_b_ms > 0.0) ? (rec.shared_kernel_b_ms / rec.solo_kernel_b_ms) : 1.0;
            rec.kernel_interference_a_pct = (rec.kernel_slowdown_a - 1.0) * 100.0;
            rec.kernel_interference_b_pct = (rec.kernel_slowdown_b - 1.0) * 100.0;

            rec.kernel_makespan_improvement_pct =
                (rec.seq_pair_kernel_makespan_ms > 0.0)
                    ? (((rec.seq_pair_kernel_makespan_ms - rec.conc_pair_kernel_makespan_ms) /
                        rec.seq_pair_kernel_makespan_ms) *
                       100.0)
                    : 0.0;
            rec.kernel_throughput_wps =
                (rec.conc_pair_kernel_makespan_ms > 0.0)
                    ? (2.0 / (rec.conc_pair_kernel_makespan_ms * 1e-3))
                    : 0.0;
            const double max_k_slow = (std::max)(rec.kernel_slowdown_a, rec.kernel_slowdown_b);
            rec.kernel_compatibility_score = compute_compatibility_score(
                rec.seq_pair_kernel_makespan_ms, rec.conc_pair_kernel_makespan_ms, max_k_slow);
            rec.hardware_kernel_overlap_observed = batch.hardware_overlap_observed;
            rec.avg_kernel_overlap_ms = batch.avg_overlap_ms;

            // End-to-end boundary
            rec.solo_e2e_a_ms = base_a->solo_e2e_ms;
            rec.solo_e2e_b_ms = base_b->solo_e2e_ms;
            rec.seq_pair_e2e_makespan_ms = rec.solo_e2e_a_ms + rec.solo_e2e_b_ms;
            rec.shared_e2e_a_ms = batch.per_workload_e2e_ms[0];
            rec.shared_e2e_b_ms = batch.per_workload_e2e_ms[1];
            rec.conc_pair_e2e_makespan_ms = batch.e2e_makespan_ms;
            rec.conc_pair_e2e_stddev_ms = batch.e2e_makespan_stddev_ms;

            rec.e2e_slowdown_a =
                (rec.solo_e2e_a_ms > 0.0) ? (rec.shared_e2e_a_ms / rec.solo_e2e_a_ms) : 1.0;
            rec.e2e_slowdown_b =
                (rec.solo_e2e_b_ms > 0.0) ? (rec.shared_e2e_b_ms / rec.solo_e2e_b_ms) : 1.0;
            rec.e2e_interference_a_pct = (rec.e2e_slowdown_a - 1.0) * 100.0;
            rec.e2e_interference_b_pct = (rec.e2e_slowdown_b - 1.0) * 100.0;

            rec.e2e_makespan_improvement_pct =
                (rec.seq_pair_e2e_makespan_ms > 0.0)
                    ? (((rec.seq_pair_e2e_makespan_ms - rec.conc_pair_e2e_makespan_ms) /
                        rec.seq_pair_e2e_makespan_ms) *
                       100.0)
                    : 0.0;
            rec.e2e_throughput_wps =
                (rec.conc_pair_e2e_makespan_ms > 0.0)
                    ? (2.0 / (rec.conc_pair_e2e_makespan_ms * 1e-3))
                    : 0.0;
            const double max_e_slow = (std::max)(rec.e2e_slowdown_a, rec.e2e_slowdown_b);
            rec.e2e_compatibility_score = compute_compatibility_score(
                rec.seq_pair_e2e_makespan_ms, rec.conc_pair_e2e_makespan_ms, max_e_slow);

            rec.beneficial_kernel_policy =
                (rec.kernel_makespan_improvement_pct >= policy.min_makespan_improvement_pct) &&
                (max_k_slow <= policy.max_slowdown_threshold);
            rec.beneficial_e2e_policy =
                (rec.e2e_makespan_improvement_pct >= policy.min_makespan_improvement_pct) &&
                (max_e_slow <= policy.max_slowdown_threshold);
            rec.both_validated = batch.all_validated;
            rec.telemetry = telemetry.summarize();

            records.push_back(std::move(rec));
        }
    }

    if (!options.results_dir.empty()) {
        std::filesystem::create_directories(options.results_dir);
        write_pairwise_interference_csv(
            (std::filesystem::path(options.results_dir) / "pairwise_interference.csv").string(),
            records);
        write_compatibility_matrix_csv(
            (std::filesystem::path(options.results_dir) / "compatibility_matrix.csv").string(),
            records,
            policy);
    }

    return records;
}

std::vector<SoloBaselineEntry> PairwiseAnalyzer::load_solo_baselines_csv(const std::string& csv_path) {
    std::ifstream in(csv_path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open profiling results CSV: " + csv_path);
    }

    std::string header_line;
    if (!std::getline(in, header_line)) {
        throw std::runtime_error("Empty profiling CSV: " + csv_path);
    }
    const auto headers = detail::split_csv_line(header_line);
    if (headers.size() < 17 || headers[0] != "workload_id") {
        throw std::runtime_error("Unexpected header in profiling CSV: " + csv_path);
    }

    std::vector<SoloBaselineEntry> baselines;
    std::string line;
    while (std::getline(in, line)) {
        const std::string trimmed = detail::trim_copy(line);
        if (trimmed.empty()) {
            continue;
        }
        const auto cols = detail::split_csv_line(trimmed);
        if (cols.size() < 17) {
            continue;
        }
        SoloBaselineEntry entry;
        entry.workload_id = cols[0];
        entry.type = parse_workload_type(cols[1]);
        entry.dimensions = cols[3];
        entry.solo_kernel_ms = std::stod(cols[8]);
        entry.solo_e2e_ms = std::stod(cols[14]);
        entry.estimated_vram_bytes = static_cast<std::size_t>(std::stoull(cols[16]));
        baselines.push_back(std::move(entry));
    }
    return baselines;
}

std::vector<PairwiseExperimentRecord> PairwiseAnalyzer::load_compatibility_matrix_csv(
    const std::string& csv_path) {
    std::ifstream in(csv_path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open compatibility matrix CSV: " + csv_path);
    }

    std::string header_line;
    if (!std::getline(in, header_line)) {
        throw std::runtime_error("Empty compatibility matrix CSV: " + csv_path);
    }

    std::vector<PairwiseExperimentRecord> records;
    std::string line;
    while (std::getline(in, line)) {
        const std::string trimmed = detail::trim_copy(line);
        if (trimmed.empty()) {
            continue;
        }
        const auto cols = detail::split_csv_line(trimmed);
        if (cols.size() < 28) {
            continue;
        }
        PairwiseExperimentRecord r;
        r.pair_id = cols[0];
        r.workload_a.workload_id = cols[1];
        r.workload_a.type = parse_workload_type(cols[2]);
        r.dimensions_a = cols[3];
        r.workload_b.workload_id = cols[4];
        r.workload_b.type = parse_workload_type(cols[5]);
        r.dimensions_b = cols[6];
        r.combined_vram_bytes = static_cast<std::size_t>(std::stoull(cols[7]));

        r.solo_kernel_a_ms = std::stod(cols[8]);
        r.solo_kernel_b_ms = std::stod(cols[9]);
        r.seq_pair_kernel_makespan_ms = std::stod(cols[10]);
        r.shared_kernel_a_ms = std::stod(cols[11]);
        r.shared_kernel_b_ms = std::stod(cols[12]);
        r.conc_pair_kernel_makespan_ms = std::stod(cols[13]);
        r.kernel_slowdown_a = std::stod(cols[14]);
        r.kernel_slowdown_b = std::stod(cols[15]);
        r.kernel_makespan_improvement_pct = std::stod(cols[16]);
        r.kernel_compatibility_score = std::stod(cols[17]);

        r.solo_e2e_a_ms = std::stod(cols[18]);
        r.solo_e2e_b_ms = std::stod(cols[19]);
        r.seq_pair_e2e_makespan_ms = std::stod(cols[20]);
        r.shared_e2e_a_ms = std::stod(cols[21]);
        r.shared_e2e_b_ms = std::stod(cols[22]);
        r.conc_pair_e2e_makespan_ms = std::stod(cols[23]);
        r.e2e_slowdown_a = std::stod(cols[24]);
        r.e2e_slowdown_b = std::stod(cols[25]);
        r.e2e_makespan_improvement_pct = std::stod(cols[26]);
        r.e2e_compatibility_score = std::stod(cols[27]);

        if (cols.size() >= 30) {
            r.beneficial_kernel_policy = (cols[28] == "1");
            r.beneficial_e2e_policy = (cols[29] == "1");
        }
        records.push_back(std::move(r));
    }
    return records;
}

void PairwiseAnalyzer::write_pairwise_interference_csv(
    const std::string& csv_path,
    const std::vector<PairwiseExperimentRecord>& records) {
    std::ofstream out(csv_path, std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open pairwise_interference.csv: " + csv_path);
    }

    out << "pair_id,workload_a,workload_b,dimensions_a,dimensions_b,"
        << "combined_vram_bytes,peak_cuda_vram_used_bytes,warmup_runs,repetitions,"
        << "solo_kernel_a_ms,solo_kernel_b_ms,seq_kernel_makespan_ms,"
        << "shared_kernel_a_ms,shared_kernel_b_ms,conc_kernel_makespan_ms,conc_kernel_stddev_ms,"
        << "kernel_slowdown_a,kernel_slowdown_b,kernel_interference_a_pct,kernel_interference_b_pct,"
        << "kernel_improvement_pct,kernel_throughput_wps,hardware_overlap_observed,avg_overlap_ms,"
        << "solo_e2e_a_ms,solo_e2e_b_ms,seq_e2e_makespan_ms,"
        << "shared_e2e_a_ms,shared_e2e_b_ms,conc_e2e_makespan_ms,conc_e2e_stddev_ms,"
        << "e2e_slowdown_a,e2e_slowdown_b,e2e_interference_a_pct,e2e_interference_b_pct,"
        << "e2e_improvement_pct,e2e_throughput_wps,"
        << "nvml_used,gpu_util_avg_pct,mem_util_avg_pct,power_avg_w,both_validated\n";

    for (const auto& r : records) {
        out << detail::csv_escape(r.pair_id) << ","
            << detail::csv_escape(r.workload_a.workload_id) << ","
            << detail::csv_escape(r.workload_b.workload_id) << ","
            << detail::csv_escape(r.dimensions_a) << ","
            << detail::csv_escape(r.dimensions_b) << ","
            << r.combined_vram_bytes << ","
            << r.peak_cuda_vram_used_bytes << ","
            << r.warmup_runs << ","
            << r.repetitions << ","
            << std::fixed << std::setprecision(6)
            << r.solo_kernel_a_ms << ","
            << r.solo_kernel_b_ms << ","
            << r.seq_pair_kernel_makespan_ms << ","
            << r.shared_kernel_a_ms << ","
            << r.shared_kernel_b_ms << ","
            << r.conc_pair_kernel_makespan_ms << ","
            << r.conc_pair_kernel_stddev_ms << ","
            << std::setprecision(4)
            << r.kernel_slowdown_a << ","
            << r.kernel_slowdown_b << ","
            << std::setprecision(2)
            << r.kernel_interference_a_pct << ","
            << r.kernel_interference_b_pct << ","
            << r.kernel_makespan_improvement_pct << ","
            << std::setprecision(3) << r.kernel_throughput_wps << ","
            << (r.hardware_kernel_overlap_observed ? 1 : 0) << ","
            << std::setprecision(6) << r.avg_kernel_overlap_ms << ","
            << r.solo_e2e_a_ms << ","
            << r.solo_e2e_b_ms << ","
            << r.seq_pair_e2e_makespan_ms << ","
            << r.shared_e2e_a_ms << ","
            << r.shared_e2e_b_ms << ","
            << r.conc_pair_e2e_makespan_ms << ","
            << r.conc_pair_e2e_stddev_ms << ","
            << std::setprecision(4)
            << r.e2e_slowdown_a << ","
            << r.e2e_slowdown_b << ","
            << std::setprecision(2)
            << r.e2e_interference_a_pct << ","
            << r.e2e_interference_b_pct << ","
            << r.e2e_makespan_improvement_pct << ","
            << std::setprecision(3) << r.e2e_throughput_wps << ","
            << (r.telemetry.nvml_used ? 1 : 0) << ",";

        if (r.telemetry.utilization_supported) {
            out << std::setprecision(2) << r.telemetry.gpu_util_avg_pct << ","
                << r.telemetry.mem_util_avg_pct << ",";
        } else {
            out << ",,";
        }
        if (r.telemetry.power_supported) {
            out << std::setprecision(2) << r.telemetry.power_avg_w << ",";
        } else {
            out << ",";
        }
        out << (r.both_validated ? 1 : 0) << "\n";
    }
}

void PairwiseAnalyzer::write_compatibility_matrix_csv(
    const std::string& csv_path,
    const std::vector<PairwiseExperimentRecord>& records,
    const HeuristicPolicy& policy) {
    std::ofstream out(csv_path, std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open compatibility_matrix.csv: " + csv_path);
    }

    out << "pair_id,workload_a,type_a,dimensions_a,workload_b,type_b,dimensions_b,combined_vram_bytes,"
        << "solo_kernel_a_ms,solo_kernel_b_ms,seq_kernel_ms,shared_kernel_a_ms,shared_kernel_b_ms,"
        << "conc_kernel_ms,kernel_slowdown_a,kernel_slowdown_b,kernel_improvement_pct,kernel_compatibility_score,"
        << "solo_e2e_a_ms,solo_e2e_b_ms,seq_e2e_ms,shared_e2e_a_ms,shared_e2e_b_ms,"
        << "conc_e2e_ms,e2e_slowdown_a,e2e_slowdown_b,e2e_improvement_pct,e2e_compatibility_score,"
        << "beneficial_kernel,beneficial_e2e,policy_max_slowdown,policy_min_improvement_pct\n";

    for (const auto& r : records) {
        out << detail::csv_escape(r.pair_id) << ","
            << detail::csv_escape(r.workload_a.workload_id) << ","
            << detail::csv_escape(workload_type_to_string(r.workload_a.type)) << ","
            << detail::csv_escape(r.dimensions_a) << ","
            << detail::csv_escape(r.workload_b.workload_id) << ","
            << detail::csv_escape(workload_type_to_string(r.workload_b.type)) << ","
            << detail::csv_escape(r.dimensions_b) << ","
            << r.combined_vram_bytes << ","
            << std::fixed << std::setprecision(6)
            << r.solo_kernel_a_ms << ","
            << r.solo_kernel_b_ms << ","
            << r.seq_pair_kernel_makespan_ms << ","
            << r.shared_kernel_a_ms << ","
            << r.shared_kernel_b_ms << ","
            << r.conc_pair_kernel_makespan_ms << ","
            << std::setprecision(4)
            << r.kernel_slowdown_a << ","
            << r.kernel_slowdown_b << ","
            << std::setprecision(2)
            << r.kernel_makespan_improvement_pct << ","
            << std::setprecision(4) << r.kernel_compatibility_score << ","
            << std::setprecision(6)
            << r.solo_e2e_a_ms << ","
            << r.solo_e2e_b_ms << ","
            << r.seq_pair_e2e_makespan_ms << ","
            << r.shared_e2e_a_ms << ","
            << r.shared_e2e_b_ms << ","
            << r.conc_pair_e2e_makespan_ms << ","
            << std::setprecision(4)
            << r.e2e_slowdown_a << ","
            << r.e2e_slowdown_b << ","
            << std::setprecision(2)
            << r.e2e_makespan_improvement_pct << ","
            << std::setprecision(4) << r.e2e_compatibility_score << ","
            << (r.beneficial_kernel_policy ? 1 : 0) << ","
            << (r.beneficial_e2e_policy ? 1 : 0) << ","
            << std::setprecision(2) << policy.max_slowdown_threshold << ","
            << policy.min_makespan_improvement_pct << "\n";
    }
}

}  // namespace gpu_mgr
