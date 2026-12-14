#include "scheduler.h"
#include "scheduler_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu_mgr {

namespace {

struct MatchedPairInfo {
    bool found = false;
    bool swapped = false;
    const PairwiseExperimentRecord* record = nullptr;
};

MatchedPairInfo find_pair_record(
    const std::vector<PairwiseExperimentRecord>& records,
    const WorkloadProfileConfig& a,
    const std::string& dims_a,
    const WorkloadProfileConfig& b,
    const std::string& dims_b) {
    for (const auto& r : records) {
        const bool direct_id =
            (r.workload_a.workload_id == a.workload_id && r.workload_b.workload_id == b.workload_id);
        const bool direct_dim =
            (r.workload_a.type == a.type && r.dimensions_a == dims_a &&
             r.workload_b.type == b.type && r.dimensions_b == dims_b);
        if (direct_id || direct_dim) {
            return {true, false, &r};
        }

        const bool rev_id =
            (r.workload_a.workload_id == b.workload_id && r.workload_b.workload_id == a.workload_id);
        const bool rev_dim =
            (r.workload_a.type == b.type && r.dimensions_a == dims_b &&
             r.workload_b.type == a.type && r.dimensions_b == dims_a);
        if (rev_id || rev_dim) {
            return {true, true, &r};
        }
    }
    return {};
}

}  // namespace

ZeroCalPairPrediction HeuristicScheduler::predict_pair_zero_cal(
    const IWorkload& workload_a,
    const IWorkload& workload_b,
    const HeuristicPolicy& policy,
    int device_index) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index));
    const int sm_count = (prop.multiProcessorCount > 0) ? prop.multiProcessorCount : 1;

    const KernelResourceProfile ka = workload_a.query_kernel_resources(device_index);
    const KernelResourceProfile kb = workload_b.query_kernel_resources(device_index);

    const double wave_cap_a = static_cast<double>(sm_count * (std::max)(1, ka.max_active_blocks_per_sm));
    const double wave_cap_b = static_cast<double>(sm_count * (std::max)(1, kb.max_active_blocks_per_sm));
    const double waves_a = static_cast<double>(ka.grid_blocks) / wave_cap_a;
    const double waves_b = static_cast<double>(kb.grid_blocks) / wave_cap_b;

    const double ai_a = (ka.estimated_global_bytes > 0.0)
                            ? (ka.estimated_flops / ka.estimated_global_bytes)
                            : 0.0;
    const double ai_b = (kb.estimated_global_bytes > 0.0)
                            ? (kb.estimated_flops / kb.estimated_global_bytes)
                            : 0.0;

    // Analytical roofline work proxies calibrated solely to device-class throughput scales
    // Compute scale ~2.0 TFLOP/s (2e9 FLOP/ms), DRAM scale ~400 GB/s (4e8 B/ms)
    const double raw_k_a = (std::max)(ka.estimated_flops / 2.0e9, ka.estimated_global_bytes / 4.0e8);
    const double raw_k_b = (std::max)(kb.estimated_flops / 2.0e9, kb.estimated_global_bytes / 4.0e8);
    constexpr double kLaunchFloorMs = 0.015;
    const double tau_k_a = raw_k_a + kLaunchFloorMs;
    const double tau_k_b = raw_k_b + kLaunchFloorMs;

    const double long_tau = (std::max)(tau_k_a, tau_k_b);
    const double short_tau = (std::min)(tau_k_a, tau_k_b);
    const double asym = long_tau / (std::max)(1e-4, short_tau);

    const bool use_e2e = (policy.metric_target == OptimizationMetric::EndToEndTime);
    const double bytes_a = static_cast<double>(workload_a.estimated_vram_bytes());
    const double bytes_b = static_cast<double>(workload_b.estimated_vram_bytes());

    ZeroCalPairPrediction pred;
    pred.sm_waves_a = waves_a;
    pred.sm_waves_b = waves_b;
    pred.arithmetic_intensity_a = ai_a;
    pred.arithmetic_intensity_b = ai_b;
    pred.duration_asymmetry = asym;

    if (use_e2e) {
        // Pageable PCIe transfer proxy (~6 GB/s = 6e6 B/ms) + alloc/launch fixed floor (0.35 ms)
        const double e2e_a = tau_k_a + (bytes_a / 6.0e6) + 0.35;
        const double e2e_b = tau_k_b + (bytes_b / 6.0e6) + 0.35;
        pred.predicted_seq_ms = e2e_a + e2e_b;

        const double pair_mb = (bytes_a + bytes_b) / (1024.0 * 1024.0);
        if (prop.asyncEngineCount <= 1 && pair_mb > 12.0) {
            // Single async DMA engine serializes large pageable H2D/D2H transfers
            pred.predicted_slowdown_a = (e2e_a <= e2e_b) ? 2.20 : 1.30;
            pred.predicted_slowdown_b = (e2e_b < e2e_a) ? 2.20 : 1.30;
            pred.predicted_conc_ms = pred.predicted_seq_ms * 0.98;
            pred.explanation = "[Zero-Cal] Single copy engine serializes >12 MiB E2E transfers";
        } else {
            // Modest E2E buffers overlap host alloc/driver setup overhead cleanly
            pred.predicted_slowdown_a = 1.18;
            pred.predicted_slowdown_b = 1.18;
            pred.predicted_conc_ms = (std::max)(e2e_a, e2e_b) + 0.35 * (std::min)(e2e_a, e2e_b);
            pred.explanation = "[Zero-Cal] Small E2E footprint overlaps host alloc/launch overhead";
        }
    } else {
        pred.predicted_seq_ms = tau_k_a + tau_k_b;
        const double heavy_waves = (tau_k_a >= tau_k_b) ? waves_a : waves_b;
        const bool both_dram_bound = (ai_a < 1.5 && ai_b < 1.5);
        const bool same_compute_saturated = (ai_a >= 2.0 && ai_b >= 2.0 && waves_a > 2.5 && waves_b > 2.5);
        const bool micro_kernel_barrier_dominated = ((std::min)(raw_k_a, raw_k_b) < 0.0020);

        if (micro_kernel_barrier_dominated) {
            const bool a_tiny = (raw_k_a <= raw_k_b);
            pred.predicted_slowdown_a = a_tiny ? 1.85 : 1.05;
            pred.predicted_slowdown_b = a_tiny ? 1.05 : 1.85;
            pred.predicted_conc_ms = pred.predicted_seq_ms * 1.15;
            pred.explanation = "[Zero-Cal] Sub-2us micro-kernel dominated by CUDA stream barrier latency";
        } else if (heavy_waves > 5.0 && asym > 3.5) {
            const double blocked_slow =
                (std::min)(35.0, 1.25 + 0.55 * asym * (std::min)(1.0, heavy_waves / 8.0));
            const bool a_longer = (tau_k_a >= tau_k_b);
            pred.predicted_slowdown_a = a_longer ? 1.04 : blocked_slow;
            pred.predicted_slowdown_b = a_longer ? blocked_slow : 1.04;
            pred.predicted_conc_ms = long_tau * 1.02 + 0.15 * short_tau;
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(1)
                << "[Zero-Cal] SM wave saturation (" << heavy_waves << " waves) + "
                << asym << "x asymmetry blocks short kernel";
            pred.explanation = oss.str();
        } else if (both_dram_bound && (waves_a + waves_b) > 10.0) {
            const double bw_pen = 1.55 + 0.10 * (std::min)(6.0, (waves_a + waves_b) / 20.0);
            pred.predicted_slowdown_a = 1.20;
            pred.predicted_slowdown_b = bw_pen;
            pred.predicted_conc_ms = pred.predicted_seq_ms * 1.04;
            pred.explanation = "[Zero-Cal] Both kernels DRAM-bandwidth-bound (AI < 1.5) -> bus contention";
        } else if (same_compute_saturated || ((waves_a + waves_b) > 40.0 && (std::min)(waves_a, waves_b) > 4.0)) {
            pred.predicted_slowdown_a = 1.45;
            pred.predicted_slowdown_b = 1.65;
            pred.predicted_conc_ms = pred.predicted_seq_ms * 1.01;
            pred.explanation = "[Zero-Cal] Combined multi-wave grid footprint oversubscribes all SMs";
        } else {
            // Complementary AI or low wave saturation -> safe co-location window
            pred.predicted_slowdown_a = 1.10;
            pred.predicted_slowdown_b = 1.15;
            pred.predicted_conc_ms = long_tau + 0.65 * short_tau;
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2)
                << "[Zero-Cal] Complementary AI (" << ai_a << " vs " << ai_b
                << " FLOP/B) & bounded waves -> co-location predicted beneficial";
            pred.explanation = oss.str();
        }
    }

    pred.predicted_improvement_pct =
        (pred.predicted_seq_ms > 0.0)
            ? (((pred.predicted_seq_ms - pred.predicted_conc_ms) / pred.predicted_seq_ms) * 100.0)
            : 0.0;
    const double max_s = (std::max)(pred.predicted_slowdown_a, pred.predicted_slowdown_b);
    if (pred.predicted_conc_ms > 0.0 && max_s > 0.0) {
        pred.compatibility_score = (pred.predicted_seq_ms / pred.predicted_conc_ms) / max_s;
    }
    return pred;
}

std::vector<SchedulingDecisionRecord> HeuristicScheduler::plan_decisions(
    const std::vector<WorkloadProfileConfig>& workloads,
    std::size_t available_vram_bytes,
    std::vector<std::vector<std::size_t>>& out_groups) const {
    if (workloads.empty()) {
        throw std::invalid_argument("HeuristicScheduler requires at least one workload.");
    }
    if (policy_.max_slowdown_threshold < 1.0) {
        throw std::invalid_argument("max_slowdown_threshold must be >= 1.0.");
    }
    if (policy_.vram_safety_margin_fraction < 0.0 || policy_.vram_safety_margin_fraction >= 1.0) {
        throw std::invalid_argument("vram_safety_margin_fraction must be in [0.0, 1.0).");
    }

    out_groups.clear();
    const std::size_t n = workloads.size();

    std::vector<std::unique_ptr<IWorkload>> instances;
    instances.reserve(n);
    std::vector<std::string> dims(n);
    std::vector<std::size_t> vrams(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        auto inst = WorkloadProfiler::create_workload(workloads[i]);
        dims[i] = inst->dimensions_description();
        vrams[i] = inst->estimated_vram_bytes();
        if (vrams[i] > available_vram_bytes) {
            std::ostringstream oss;
            oss << "Insufficient GPU VRAM even for solo workload '" << workloads[i].workload_id
                << "': required " << vrams[i] << " bytes, available " << available_vram_bytes << " bytes.";
            throw std::runtime_error(oss.str());
        }
        instances.push_back(std::move(inst));
    }

    const std::size_t usable_vram = static_cast<std::size_t>(
        static_cast<double>(available_vram_bytes) * (1.0 - policy_.vram_safety_margin_fraction));

    std::vector<bool> scheduled(n, false);
    std::vector<SchedulingDecisionRecord> decisions;
    int step = 0;

    while (true) {
        bool found_best = false;
        std::size_t best_i = 0;
        std::size_t best_j = 0;
        double best_score = -1.0;
        double best_imp = -1e9;
        SchedulingDecisionRecord best_decision;

        std::vector<SchedulingDecisionRecord> round_rejections;

        for (std::size_t i = 0; i < n; ++i) {
            if (scheduled[i]) {
                continue;
            }
            for (std::size_t j = i + 1; j < n; ++j) {
                if (scheduled[j]) {
                    continue;
                }

                const std::size_t pair_vram = vrams[i] + vrams[j];
                const MatchedPairInfo match =
                    find_pair_record(compatibility_records_, workloads[i], dims[i], workloads[j], dims[j]);

                SchedulingDecisionRecord cand;
                cand.workload_a_id = workloads[i].workload_id;
                cand.workload_b_id = workloads[j].workload_id;
                cand.required_vram_bytes = pair_vram;
                cand.available_vram_bytes = usable_vram;

                if (pair_vram > usable_vram) {
                    cand.action = "REJECT_PAIR";
                    cand.reason = "Combined VRAM (" + std::to_string(pair_vram) +
                                  " B) exceeds usable VRAM budget (" + std::to_string(usable_vram) + " B)";
                    round_rejections.push_back(std::move(cand));
                    continue;
                }

                double pred_seq = 0.0;
                double pred_conc = 0.0;
                double pred_imp = 0.0;
                double slow_a = 1.0;
                double slow_b = 1.0;
                double score = 0.0;
                std::string source_note;

                if (match.found && match.record != nullptr) {
                    const auto& r = *match.record;
                    const bool use_e2e = (policy_.metric_target == OptimizationMetric::EndToEndTime);

                    pred_seq = use_e2e ? r.seq_pair_e2e_makespan_ms : r.seq_pair_kernel_makespan_ms;
                    pred_conc = use_e2e ? r.conc_pair_e2e_makespan_ms : r.conc_pair_kernel_makespan_ms;
                    pred_imp =
                        use_e2e ? r.e2e_makespan_improvement_pct : r.kernel_makespan_improvement_pct;
                    slow_a =
                        use_e2e ? (match.swapped ? r.e2e_slowdown_b : r.e2e_slowdown_a)
                                : (match.swapped ? r.kernel_slowdown_b : r.kernel_slowdown_a);
                    slow_b =
                        use_e2e ? (match.swapped ? r.e2e_slowdown_a : r.e2e_slowdown_b)
                                : (match.swapped ? r.kernel_slowdown_a : r.kernel_slowdown_b);
                    score =
                        use_e2e ? r.e2e_compatibility_score : r.kernel_compatibility_score;
                } else if (policy_.enable_zero_cal_fallback) {
                    const ZeroCalPairPrediction zpred =
                        predict_pair_zero_cal(*instances[i], *instances[j], policy_, 0);
                    pred_seq = zpred.predicted_seq_ms;
                    pred_conc = zpred.predicted_conc_ms;
                    pred_imp = zpred.predicted_improvement_pct;
                    slow_a = zpred.predicted_slowdown_a;
                    slow_b = zpred.predicted_slowdown_b;
                    score = zpred.compatibility_score;
                    source_note = zpred.explanation;
                } else {
                    cand.action = "REJECT_PAIR";
                    cand.reason = "No measured compatibility record for pair";
                    round_rejections.push_back(std::move(cand));
                    continue;
                }

                cand.predicted_seq_ms = pred_seq;
                cand.predicted_conc_ms = pred_conc;
                cand.predicted_improvement_pct = pred_imp;
                cand.predicted_slowdown_a = slow_a;
                cand.predicted_slowdown_b = slow_b;
                cand.compatibility_score = score;

                if (slow_a > policy_.max_slowdown_threshold || slow_b > policy_.max_slowdown_threshold) {
                    std::ostringstream oss;
                    oss << std::fixed << std::setprecision(3);
                    if (!source_note.empty()) {
                        oss << source_note << " | ";
                    }
                    oss << "Slowdown limit exceeded (max(" << slow_a << ", " << slow_b
                        << ") > " << policy_.max_slowdown_threshold << ")";
                    cand.action = "REJECT_PAIR";
                    cand.reason = oss.str();
                    round_rejections.push_back(std::move(cand));
                    continue;
                }

                if (pred_imp < policy_.min_makespan_improvement_pct) {
                    std::ostringstream oss;
                    oss << std::fixed << std::setprecision(2);
                    if (!source_note.empty()) {
                        oss << source_note << " | ";
                    }
                    oss << "Predicted makespan improvement (" << pred_imp
                        << "%) < threshold (" << policy_.min_makespan_improvement_pct << "%)";
                    cand.action = "REJECT_PAIR";
                    cand.reason = oss.str();
                    round_rejections.push_back(std::move(cand));
                    continue;
                }

                if (!found_best || score > best_score || (score == best_score && pred_imp > best_imp)) {
                    found_best = true;
                    best_i = i;
                    best_j = j;
                    best_score = score;
                    best_imp = pred_imp;
                    cand.action = "CO_LOCATE";
                    std::ostringstream oss;
                    oss << std::fixed << std::setprecision(2);
                    if (!source_note.empty()) {
                        oss << source_note << " | ";
                    }
                    oss << "Selected greedy compatible pair (" << optimization_metric_to_string(policy_.metric_target)
                        << " improvement=" << pred_imp << "%, score=" << std::setprecision(3) << score << ")";
                    cand.reason = oss.str();
                    best_decision = std::move(cand);
                }
            }
        }

        if (!found_best) {
            for (auto& rej : round_rejections) {
                rej.step_index = step++;
                decisions.push_back(std::move(rej));
            }
            break;
        }

        best_decision.step_index = step++;
        decisions.push_back(std::move(best_decision));
        scheduled[best_i] = true;
        scheduled[best_j] = true;
        out_groups.push_back({best_i, best_j});
    }

    for (std::size_t i = 0; i < n; ++i) {
        if (!scheduled[i]) {
            SchedulingDecisionRecord dec;
            dec.step_index = step++;
            dec.action = "SEQUENTIAL";
            dec.workload_a_id = workloads[i].workload_id;
            dec.required_vram_bytes = vrams[i];
            dec.available_vram_bytes = usable_vram;
            const SoloBaselineEntry* base = detail::find_baseline(baselines_, workloads[i]);
            if (base != nullptr) {
                const double t = (policy_.metric_target == OptimizationMetric::EndToEndTime)
                                     ? base->solo_e2e_ms
                                     : base->solo_kernel_ms;
                dec.predicted_seq_ms = t;
                dec.predicted_conc_ms = t;
            }
            dec.reason = "No eligible compatible partner remaining; execute sequentially";
            decisions.push_back(std::move(dec));
            out_groups.push_back({i});
            scheduled[i] = true;
        }
    }

    return decisions;
}

ScheduleExecutionSummary HeuristicScheduler::execute(
    const std::vector<WorkloadProfileConfig>& workloads,
    const SchedulerOptions& options) {
    if (workloads.empty()) {
        throw std::invalid_argument("HeuristicScheduler requires at least one workload.");
    }

    CUDA_CHECK(cudaSetDevice(options.device_index));
    CUDA_CHECK(cudaFree(nullptr));

    if (baselines_.empty() && !options.profiling_csv_path.empty() &&
        std::filesystem::exists(options.profiling_csv_path)) {
        baselines_ = PairwiseAnalyzer::load_solo_baselines_csv(options.profiling_csv_path);
    }
    if (compatibility_records_.empty() && !options.compatibility_csv_path.empty() &&
        std::filesystem::exists(options.compatibility_csv_path)) {
        compatibility_records_ =
            PairwiseAnalyzer::load_compatibility_matrix_csv(options.compatibility_csv_path);
    }

    std::size_t free_vram = 0;
    std::size_t total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    const std::size_t planning_vram =
        (simulated_free_vram_override_bytes_ > 0) ? simulated_free_vram_override_bytes_ : free_vram;

    const auto plan_start = std::chrono::steady_clock::now();
    std::vector<std::vector<std::size_t>> groups;
    std::vector<SchedulingDecisionRecord> decisions =
        plan_decisions(workloads, planning_vram, groups);
    const auto plan_end = std::chrono::steady_clock::now();
    const double scheduling_overhead_ms = detail::elapsed_ms(plan_start, plan_end);

    GpuMonitor monitor(options.device_index);
    monitor.initialize();
    GpuTelemetrySession telemetry(monitor, "heuristic_batch", "batch", options.sampling_interval_ms);
    telemetry.start();

    double total_kernel_makespan_ms = 0.0;
    double total_e2e_makespan_ms = scheduling_overhead_ms;
    double sum_k_var = 0.0;
    double sum_e2e_var = 0.0;
    std::size_t peak_cuda_vram = 0;
    bool all_validated = true;
    bool any_overlap = false;

    std::vector<WorkloadScheduleOutcome> all_outcomes;
    all_outcomes.reserve(workloads.size());

    // Execute each planned group (co-located pair or sequential singleton) under one telemetry session.
    detail::ScopedCudaStream seq_stream;
    detail::ScopedCudaEvent seq_k_start;
    detail::ScopedCudaEvent seq_k_stop;

    for (const auto& grp : groups) {
        if (grp.size() == 1) {
            const auto& cfg = workloads[grp[0]];
            auto wl = WorkloadProfiler::create_workload(cfg);
            wl->prepare_host_data();

            for (int w = 0; w < options.warmup_runs; ++w) {
                std::vector<IWorkload*> single = {wl.get()};
                detail::ScopedMultiDeviceGuard guard(single);
                wl->allocate_device();
                if (w == options.warmup_runs - 1) {
                    std::size_t free_b = 0;
                    std::size_t total_b = 0;
                    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= free_b) {
                        peak_cuda_vram = (std::max)(peak_cuda_vram, total_b - free_b);
                    }
                }
                wl->copy_h2d(seq_stream.stream);
                wl->launch_kernel(seq_stream.stream);
                CUDA_CHECK_LAST_KERNEL();
                wl->copy_d2h(seq_stream.stream);
                CUDA_CHECK(cudaStreamSynchronize(seq_stream.stream));
                wl->release_device();
                guard.dismiss();
            }

            std::vector<double> k_samples;
            std::vector<double> e2e_samples;
            k_samples.reserve(static_cast<std::size_t>(options.repetitions));
            e2e_samples.reserve(static_cast<std::size_t>(options.repetitions));

            for (int rep = 0; rep < options.repetitions; ++rep) {
                std::vector<IWorkload*> single = {wl.get()};
                detail::ScopedMultiDeviceGuard guard(single);

                const auto t0 = std::chrono::steady_clock::now();
                wl->allocate_device();
                wl->copy_h2d(seq_stream.stream);
                CUDA_CHECK(cudaEventRecord(seq_k_start.event, seq_stream.stream));
                wl->launch_kernel(seq_stream.stream);
                CUDA_CHECK_LAST_KERNEL();
                CUDA_CHECK(cudaEventRecord(seq_k_stop.event, seq_stream.stream));
                wl->copy_d2h(seq_stream.stream);
                CUDA_CHECK(cudaStreamSynchronize(seq_stream.stream));

                float kms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&kms, seq_k_start.event, seq_k_stop.event));
                wl->release_device();
                guard.dismiss();
                const auto t1 = std::chrono::steady_clock::now();

                k_samples.push_back(static_cast<double>(kms));
                e2e_samples.push_back(detail::elapsed_ms(t0, t1));
            }

            const double k_mean = detail::mean_of(k_samples);
            const double k_std = detail::sample_stddev(k_samples, k_mean);
            const double e2e_mean = detail::mean_of(e2e_samples);
            const double e2e_std = detail::sample_stddev(e2e_samples, e2e_mean);

            total_kernel_makespan_ms += k_mean;
            total_e2e_makespan_ms += e2e_mean;
            sum_k_var += k_std * k_std;
            sum_e2e_var += e2e_std * e2e_std;

            WorkloadScheduleOutcome out;
            out.workload_id = cfg.workload_id;
            out.type = cfg.type;
            out.dimensions = wl->dimensions_description();
            out.estimated_vram_bytes = wl->estimated_vram_bytes();
            out.assigned_stream_index = 0;
            out.shared_kernel_ms = k_mean;
            out.shared_e2e_ms = e2e_mean;

            const SoloBaselineEntry* base = detail::find_baseline(baselines_, cfg);
            out.solo_kernel_ms = (base != nullptr && base->solo_kernel_ms > 0.0) ? base->solo_kernel_ms : k_mean;
            out.solo_e2e_ms = (base != nullptr && base->solo_e2e_ms > 0.0) ? base->solo_e2e_ms : e2e_mean;
            out.kernel_slowdown = (out.solo_kernel_ms > 0.0) ? (out.shared_kernel_ms / out.solo_kernel_ms) : 1.0;
            out.kernel_interference_pct = (out.kernel_slowdown - 1.0) * 100.0;
            out.e2e_slowdown = (out.solo_e2e_ms > 0.0) ? (out.shared_e2e_ms / out.solo_e2e_ms) : 1.0;
            out.e2e_interference_pct = (out.e2e_slowdown - 1.0) * 100.0;

            if (options.validate) {
                const ValidationMetrics vm = wl->validate_against_cpu();
                out.validated = true;
                out.validation_passed = vm.passed;
                out.max_abs_error = vm.max_abs_error;
                all_validated = all_validated && vm.passed;
            } else {
                out.validated = false;
                out.validation_passed = true;
            }
            all_outcomes.push_back(out);

            for (auto& d : decisions) {
                if (d.action == "SEQUENTIAL" && d.workload_a_id == cfg.workload_id) {
                    d.actual_makespan_ms =
                        (policy_.metric_target == OptimizationMetric::EndToEndTime)
                            ? out.shared_e2e_ms
                            : out.shared_kernel_ms;
                    d.actual_slowdown_a =
                        (policy_.metric_target == OptimizationMetric::EndToEndTime)
                            ? out.e2e_slowdown
                            : out.kernel_slowdown;
                }
            }
        } else {
            std::vector<WorkloadProfileConfig> sub_cfgs;
            std::vector<std::unique_ptr<IWorkload>> owned;
            std::vector<IWorkload*> ptrs;
            std::vector<int> streams;
            for (std::size_t idx = 0; idx < grp.size(); ++idx) {
                const auto& cfg = workloads[grp[idx]];
                sub_cfgs.push_back(cfg);
                owned.push_back(WorkloadProfiler::create_workload(cfg));
                ptrs.push_back(owned.back().get());
                streams.push_back(static_cast<int>(idx));
            }

            detail::ConcurrentBatchResult batch;
            try {
                batch = detail::execute_concurrent_group(ptrs, options);
            } catch (...) {
                telemetry.stop();
                throw;
            }

            total_kernel_makespan_ms += batch.kernel_makespan_ms;
            total_e2e_makespan_ms += batch.e2e_makespan_ms;
            sum_k_var += batch.kernel_makespan_stddev_ms * batch.kernel_makespan_stddev_ms;
            sum_e2e_var += batch.e2e_makespan_stddev_ms * batch.e2e_makespan_stddev_ms;
            peak_cuda_vram = (std::max)(peak_cuda_vram, batch.peak_cuda_vram_used_bytes);
            all_validated = all_validated && batch.all_validated;
            any_overlap = any_overlap || batch.hardware_overlap_observed;

            auto outcomes = detail::build_outcomes(sub_cfgs, ptrs, batch, baselines_, streams);
            for (const auto& o : outcomes) {
                all_outcomes.push_back(o);
            }

            for (auto& d : decisions) {
                if (d.action == "CO_LOCATE" && d.workload_a_id == sub_cfgs[0].workload_id &&
                    d.workload_b_id == sub_cfgs[1].workload_id) {
                    const bool use_e2e = (policy_.metric_target == OptimizationMetric::EndToEndTime);
                    d.actual_makespan_ms = use_e2e ? batch.e2e_makespan_ms : batch.kernel_makespan_ms;
                    d.actual_slowdown_a =
                        use_e2e ? outcomes[0].e2e_slowdown : outcomes[0].kernel_slowdown;
                    d.actual_slowdown_b =
                        use_e2e ? outcomes[1].e2e_slowdown : outcomes[1].kernel_slowdown;
                }
            }
        }
    }

    telemetry.stop();

    ScheduleExecutionSummary summary;
    summary.strategy_name = name();
    summary.strategy = SchedulingStrategy::Heuristic;
    summary.warmup_runs = options.warmup_runs;
    summary.repetitions = options.repetitions;
    summary.scheduling_overhead_ms = scheduling_overhead_ms;
    summary.total_kernel_makespan_ms = total_kernel_makespan_ms;
    summary.total_kernel_makespan_stddev_ms = std::sqrt(sum_k_var);
    summary.total_e2e_makespan_ms = total_e2e_makespan_ms;
    summary.total_e2e_makespan_stddev_ms = std::sqrt(sum_e2e_var);
    summary.kernel_throughput_wps =
        (total_kernel_makespan_ms > 0.0)
            ? (static_cast<double>(workloads.size()) / (total_kernel_makespan_ms * 1e-3))
            : 0.0;
    summary.e2e_throughput_wps =
        (total_e2e_makespan_ms > 0.0)
            ? (static_cast<double>(workloads.size()) / (total_e2e_makespan_ms * 1e-3))
            : 0.0;
    summary.peak_cuda_vram_used_bytes = peak_cuda_vram;
    summary.all_validated = all_validated;
    summary.hardware_overlap_observed = any_overlap;
    summary.outcomes = std::move(all_outcomes);
    summary.decisions = std::move(decisions);
    summary.telemetry = telemetry.summarize();

    double sum_k = 0.0;
    double max_k = 0.0;
    double sum_e = 0.0;
    double max_e = 0.0;
    for (const auto& out : summary.outcomes) {
        sum_k += out.kernel_slowdown;
        max_k = (std::max)(max_k, out.kernel_slowdown);
        sum_e += out.e2e_slowdown;
        max_e = (std::max)(max_e, out.e2e_slowdown);
    }
    const double denom = static_cast<double>(summary.outcomes.size());
    summary.avg_kernel_slowdown = sum_k / denom;
    summary.max_kernel_slowdown = max_k;
    summary.avg_e2e_slowdown = sum_e / denom;
    summary.max_e2e_slowdown = max_e;

    if (!options.results_dir.empty()) {
        std::filesystem::create_directories(options.results_dir);
        write_schedule_summary_csv(
            (std::filesystem::path(options.results_dir) / "heuristic_results.csv").string(),
            summary);
        write_decisions_csv(
            (std::filesystem::path(options.results_dir) / "scheduling_decisions.csv").string(),
            summary.decisions);
    }

    return summary;
}

void HeuristicScheduler::write_schedule_summary_csv(
    const std::string& csv_path,
    const ScheduleExecutionSummary& summary) {
    std::ofstream out(csv_path, std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open schedule summary CSV: " + csv_path);
    }

    out << "strategy,workload_id,workload_type,dimensions,assigned_stream_index,estimated_vram_bytes,"
        << "solo_kernel_ms,shared_kernel_ms,kernel_slowdown,kernel_interference_pct,"
        << "solo_e2e_ms,shared_e2e_ms,e2e_slowdown,e2e_interference_pct,"
        << "total_kernel_makespan_ms,total_kernel_makespan_stddev_ms,"
        << "total_e2e_makespan_ms,total_e2e_makespan_stddev_ms,"
        << "scheduling_overhead_ms,kernel_throughput_wps,e2e_throughput_wps,"
        << "avg_kernel_slowdown,max_kernel_slowdown,avg_e2e_slowdown,max_e2e_slowdown,"
        << "peak_cuda_vram_used_bytes,hardware_overlap_observed,validation_passed,max_abs_error\n";

    for (const auto& w : summary.outcomes) {
        out << detail::csv_escape(scheduling_strategy_to_string(summary.strategy)) << ","
            << detail::csv_escape(w.workload_id) << ","
            << detail::csv_escape(workload_type_to_string(w.type)) << ","
            << detail::csv_escape(w.dimensions) << ","
            << w.assigned_stream_index << ","
            << w.estimated_vram_bytes << ","
            << std::fixed << std::setprecision(6)
            << w.solo_kernel_ms << ","
            << w.shared_kernel_ms << ","
            << std::setprecision(4) << w.kernel_slowdown << ","
            << std::setprecision(2) << w.kernel_interference_pct << ","
            << std::setprecision(6)
            << w.solo_e2e_ms << ","
            << w.shared_e2e_ms << ","
            << std::setprecision(4) << w.e2e_slowdown << ","
            << std::setprecision(2) << w.e2e_interference_pct << ","
            << std::setprecision(6)
            << summary.total_kernel_makespan_ms << ","
            << summary.total_kernel_makespan_stddev_ms << ","
            << summary.total_e2e_makespan_ms << ","
            << summary.total_e2e_makespan_stddev_ms << ","
            << summary.scheduling_overhead_ms << ","
            << std::setprecision(3)
            << summary.kernel_throughput_wps << ","
            << summary.e2e_throughput_wps << ","
            << std::setprecision(4)
            << summary.avg_kernel_slowdown << ","
            << summary.max_kernel_slowdown << ","
            << summary.avg_e2e_slowdown << ","
            << summary.max_e2e_slowdown << ","
            << summary.peak_cuda_vram_used_bytes << ","
            << (summary.hardware_overlap_observed ? 1 : 0) << ","
            << (w.validation_passed ? 1 : 0) << ","
            << std::scientific << std::setprecision(3) << w.max_abs_error << "\n";
    }
}

void HeuristicScheduler::write_decisions_csv(
    const std::string& csv_path,
    const std::vector<SchedulingDecisionRecord>& decisions) {
    std::ofstream out(csv_path, std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open scheduling decisions CSV: " + csv_path);
    }

    out << "step_index,action,workload_a_id,workload_b_id,required_vram_bytes,available_vram_bytes,"
        << "predicted_seq_ms,predicted_conc_ms,predicted_improvement_pct,"
        << "predicted_slowdown_a,predicted_slowdown_b,compatibility_score,"
        << "actual_makespan_ms,actual_slowdown_a,actual_slowdown_b,reason\n";

    for (const auto& d : decisions) {
        out << d.step_index << ","
            << detail::csv_escape(d.action) << ","
            << detail::csv_escape(d.workload_a_id) << ","
            << detail::csv_escape(d.workload_b_id) << ","
            << d.required_vram_bytes << ","
            << d.available_vram_bytes << ","
            << std::fixed << std::setprecision(6)
            << d.predicted_seq_ms << ","
            << d.predicted_conc_ms << ","
            << std::setprecision(2) << d.predicted_improvement_pct << ","
            << std::setprecision(4)
            << d.predicted_slowdown_a << ","
            << d.predicted_slowdown_b << ","
            << d.compatibility_score << ","
            << std::setprecision(6) << d.actual_makespan_ms << ","
            << std::setprecision(4)
            << d.actual_slowdown_a << ","
            << d.actual_slowdown_b << ","
            << detail::csv_escape(d.reason) << "\n";
    }
}

}  // namespace gpu_mgr
