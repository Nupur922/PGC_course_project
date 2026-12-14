#include "profiler.h"
#include "scheduler.h"

#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool expect_true(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        return false;
    }
    return true;
}

template <typename Fn>
bool expect_throws(Fn&& fn, const std::string& msg) {
    try {
        fn();
        std::cerr << "[FAIL] Expected exception: " << msg << "\n";
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

std::vector<gpu_mgr::WorkloadProfileConfig> make_test_workloads() {
    return {
        {"mm_t", gpu_mgr::WorkloadType::MatrixMultiplication, "small", 128, 128, 128, 0, 0, 0, 0, 0, 1, 2},
        {"cv_t", gpu_mgr::WorkloadType::Convolution2D, "small", 0, 0, 0, 128, 128, 3, 3, 0, 1, 2},
        {"va_t", gpu_mgr::WorkloadType::VectorAddition, "small", 0, 0, 0, 0, 0, 0, 0, 65536, 1, 2},
        {"rd_t", gpu_mgr::WorkloadType::ParallelReduction, "small", 0, 0, 0, 0, 0, 0, 0, 65539, 1, 2},
    };
}

}  // namespace

int main() {
    try {
        int failures = 0;
        const auto workloads = make_test_workloads();

        // 1. Controlled unit tests for HeuristicScheduler::plan_decisions
        {
            std::vector<gpu_mgr::SoloBaselineEntry> fake_baselines = {
                {"mm_t", gpu_mgr::WorkloadType::MatrixMultiplication, "128x128 * 128x128", 196608, 1.0, 2.0},
                {"cv_t", gpu_mgr::WorkloadType::Convolution2D, "128x128 * 3x3", 131108, 0.5, 1.0},
                {"va_t", gpu_mgr::WorkloadType::VectorAddition, "65536 elements", 786432, 0.4, 1.5},
                {"rd_t", gpu_mgr::WorkloadType::ParallelReduction, "65539 elements", 262964, 0.3, 1.2},
            };

            gpu_mgr::PairwiseExperimentRecord good_pair;
            good_pair.pair_id = "mm_t+cv_t";
            good_pair.workload_a = workloads[0];
            good_pair.workload_b = workloads[1];
            good_pair.dimensions_a = "128x128 * 128x128";
            good_pair.dimensions_b = "128x128 * 3x3";
            good_pair.seq_pair_kernel_makespan_ms = 1.5;
            good_pair.conc_pair_kernel_makespan_ms = 1.1;
            good_pair.kernel_slowdown_a = 1.05;
            good_pair.kernel_slowdown_b = 1.10;
            good_pair.kernel_makespan_improvement_pct = 26.67;
            good_pair.kernel_compatibility_score = 1.24;

            gpu_mgr::PairwiseExperimentRecord slow_pair;
            slow_pair.pair_id = "va_t+rd_t";
            slow_pair.workload_a = workloads[2];
            slow_pair.workload_b = workloads[3];
            slow_pair.dimensions_a = "65536 elements";
            slow_pair.dimensions_b = "65539 elements";
            slow_pair.seq_pair_kernel_makespan_ms = 0.7;
            slow_pair.conc_pair_kernel_makespan_ms = 0.62;
            slow_pair.kernel_slowdown_a = 1.65;  // violates 1.35 limit
            slow_pair.kernel_slowdown_b = 1.20;
            slow_pair.kernel_makespan_improvement_pct = 11.43;
            slow_pair.kernel_compatibility_score = 0.68;

            gpu_mgr::PairwiseExperimentRecord tiny_gain_pair;
            tiny_gain_pair.pair_id = "mm_t+va_t";
            tiny_gain_pair.workload_a = workloads[0];
            tiny_gain_pair.workload_b = workloads[2];
            tiny_gain_pair.dimensions_a = "128x128 * 128x128";
            tiny_gain_pair.dimensions_b = "65536 elements";
            tiny_gain_pair.seq_pair_kernel_makespan_ms = 1.4;
            tiny_gain_pair.conc_pair_kernel_makespan_ms = 1.38;
            tiny_gain_pair.kernel_slowdown_a = 1.02;
            tiny_gain_pair.kernel_slowdown_b = 1.05;
            tiny_gain_pair.kernel_makespan_improvement_pct = 1.43;  // below 5.0% threshold
            tiny_gain_pair.kernel_compatibility_score = 0.96;

            gpu_mgr::HeuristicPolicy policy;
            policy.max_slowdown_threshold = 1.35;
            policy.min_makespan_improvement_pct = 5.0;
            policy.vram_safety_margin_fraction = 0.10;
            policy.metric_target = gpu_mgr::OptimizationMetric::KernelTime;

            gpu_mgr::HeuristicScheduler scheduler(
                policy, fake_baselines, {good_pair, slow_pair, tiny_gain_pair});

            std::vector<std::vector<std::size_t>> groups;
            const auto decisions =
                scheduler.plan_decisions(workloads, 1024ULL * 1024ULL * 1024ULL, groups);

            if (!expect_true(groups.size() == 3, "Expected 1 co-located pair + 2 sequential groups")) {
                ++failures;
            }
            if (!expect_true(groups[0].size() == 2 && groups[0][0] == 0 && groups[0][1] == 1,
                             "Expected mm_t+cv_t co-location")) {
                ++failures;
            }
            if (!expect_true(groups[1].size() == 1 && groups[2].size() == 1,
                             "Expected va_t and rd_t sequential fallback")) {
                ++failures;
            }

            bool saw_colocate = false;
            bool saw_reject = false;
            bool saw_seq = false;
            for (const auto& d : decisions) {
                saw_colocate |= (d.action == "CO_LOCATE");
                saw_reject |= (d.action == "REJECT_PAIR");
                saw_seq |= (d.action == "SEQUENTIAL");
            }
            if (!expect_true(saw_colocate && saw_reject && saw_seq,
                             "Expected CO_LOCATE, REJECT_PAIR, and SEQUENTIAL decisions")) {
                ++failures;
            }

            // Insufficient VRAM for pair -> rejects co-location, falls back to sequential
            std::vector<std::vector<std::size_t>> tight_groups;
            scheduler.plan_decisions(workloads, 900000ULL, tight_groups);
            // Note: mm_t(196608) + cv_t(131108) = 327716 <= 810000 so that pair fits;
            // test tighter limit where even mm_t+cv_t > usable (300000 * 0.9 = 270000 < 327716),
            // while va_t(786432) needs > 786432 -> use smaller single-workload test for VRAM rejection:
            const std::vector<gpu_mgr::WorkloadProfileConfig> two_wl = {workloads[0], workloads[1]};
            std::vector<std::vector<std::size_t>> pair_vram_groups;
            const auto vram_decs = scheduler.plan_decisions(two_wl, 300000ULL, pair_vram_groups);
            if (!expect_true(pair_vram_groups.size() == 2 && pair_vram_groups[0].size() == 1,
                             "Expected VRAM limit to reject pair and run sequentially")) {
                ++failures;
            }
            if (!expect_true(!vram_decs.empty() && vram_decs[0].action == "REJECT_PAIR",
                             "Expected REJECT_PAIR when pair VRAM exceeds budget")) {
                ++failures;
            }

            // Solo workload exceeding available VRAM must throw
            if (!expect_throws(
                    [&]() {
                        std::vector<std::vector<std::size_t>> g;
                        scheduler.plan_decisions(workloads, 1024ULL, g);
                    },
                    "Solo workload exceeding available VRAM")) {
                ++failures;
            }

            // Invalid policy thresholds must throw
            gpu_mgr::HeuristicPolicy bad_policy;
            bad_policy.max_slowdown_threshold = 0.8;
            gpu_mgr::HeuristicScheduler bad_sched(bad_policy, fake_baselines, {});
            if (!expect_throws(
                    [&]() {
                        std::vector<std::vector<std::size_t>> g;
                        bad_sched.plan_decisions(two_wl, 1024ULL * 1024ULL * 1024ULL, g);
                    },
                    "Invalid max_slowdown_threshold < 1.0")) {
                ++failures;
            }
        }

        // 2. End-to-end GPU integration tests: Sequential, Concurrent, Pairwise (6 pairs), Heuristic
        {
            const std::filesystem::path temp_dir =
                std::filesystem::temp_directory_path() / "gpu_mgr_scheduler_tests";
            std::filesystem::create_directories(temp_dir);

            gpu_mgr::SchedulerOptions opts;
            opts.device_index = 0;
            opts.warmup_runs = 1;
            opts.repetitions = 2;
            opts.sampling_interval_ms = 5;
            opts.validate = true;
            opts.results_dir = temp_dir.string();
            opts.profiling_csv_path.clear();
            opts.compatibility_csv_path.clear();

            const auto baselines =
                gpu_mgr::PairwiseAnalyzer::measure_solo_baselines(workloads, opts);
            if (!expect_true(baselines.size() == 4, "Expected 4 solo baselines")) {
                ++failures;
            }

            const gpu_mgr::HeuristicPolicy policy;
            const auto pairs = gpu_mgr::PairwiseAnalyzer::measure_all_pairs(
                workloads, baselines, opts, policy);
            if (!expect_true(pairs.size() == 6, "Expected all 6 unique workload pairs")) {
                ++failures;
            }
            for (const auto& p : pairs) {
                if (!expect_true(p.both_validated, "Pair validation failed: " + p.pair_id)) {
                    ++failures;
                }
                if (!expect_true(p.conc_pair_kernel_makespan_ms > 0.0 && p.conc_pair_e2e_makespan_ms > 0.0,
                                 "Expected positive makespans for pair: " + p.pair_id)) {
                    ++failures;
                }
            }

            gpu_mgr::SequentialScheduler seq_sched;
            const auto seq_res = seq_sched.execute(workloads, opts);
            if (!expect_true(seq_res.all_validated && seq_res.outcomes.size() == 4,
                             "SequentialScheduler integration check failed")) {
                ++failures;
            }

            gpu_mgr::ConcurrentScheduler conc_sched(baselines);
            const auto conc_res = conc_sched.execute(workloads, opts);
            if (!expect_true(conc_res.all_validated && conc_res.outcomes.size() == 4,
                             "ConcurrentScheduler integration check failed")) {
                ++failures;
            }

            opts.compatibility_csv_path = (temp_dir / "compatibility_matrix.csv").string();
            gpu_mgr::HeuristicScheduler heur_sched(policy, baselines);
            const auto heur_res = heur_sched.execute(workloads, opts);
            if (!expect_true(heur_res.all_validated && heur_res.outcomes.size() == 4,
                             "HeuristicScheduler integration check failed")) {
                ++failures;
            }

            const std::vector<std::string> expected_csvs = {
                "sequential_results.csv",
                "concurrent_results.csv",
                "pairwise_interference.csv",
                "compatibility_matrix.csv",
                "heuristic_results.csv",
                "scheduling_decisions.csv",
            };
            for (const auto& fname : expected_csvs) {
                if (!expect_true(std::filesystem::exists(temp_dir / fname),
                                 "Missing expected CSV output: " + fname)) {
                    ++failures;
                }
            }

            // Test HeuristicScheduler insufficient VRAM runtime guard
            gpu_mgr::HeuristicScheduler low_vram_sched(policy, baselines, pairs, 1024ULL);
            if (!expect_throws(
                    [&]() { low_vram_sched.execute(workloads, opts); },
                    "HeuristicScheduler insufficient VRAM override")) {
                ++failures;
            }

            // 3. Zero-Calibration Contention Predictor tests (no compatibility CSV)
            {
                gpu_mgr::HeuristicPolicy zero_pol;
                zero_pol.enable_zero_cal_fallback = true;
                gpu_mgr::HeuristicScheduler zero_sched(zero_pol, {}, {});

                const std::vector<gpu_mgr::WorkloadProfileConfig> small_comp_pair = {
                    {"mm_s", gpu_mgr::WorkloadType::MatrixMultiplication, "small", 256, 256, 256, 0, 0, 0, 0, 0, 1, 2},
                    {"rd_s", gpu_mgr::WorkloadType::ParallelReduction, "small", 0, 0, 0, 0, 0, 0, 0, 262147, 1, 2},
                };
                std::vector<std::vector<std::size_t>> z_small_groups;
                const auto z_small_decs = zero_sched.plan_decisions(
                    small_comp_pair, 1024ULL * 1024ULL * 1024ULL, z_small_groups);
                if (!expect_true(z_small_groups.size() == 1 && z_small_groups[0].size() == 2,
                                 "Zero-Cal should co-locate complementary small MatMul + Reduction")) {
                    ++failures;
                }
                if (!expect_true(!z_small_decs.empty() && z_small_decs[0].action == "CO_LOCATE" &&
                                     z_small_decs[0].reason.find("[Zero-Cal]") != std::string::npos,
                                 "Zero-Cal decision should tag [Zero-Cal] explanation")) {
                    ++failures;
                }

                const std::vector<gpu_mgr::WorkloadProfileConfig> large_harmful_pair = {
                    {"mm_l", gpu_mgr::WorkloadType::MatrixMultiplication, "large", 2048, 2048, 2048, 0, 0, 0, 0, 0, 1, 2},
                    {"rd_l", gpu_mgr::WorkloadType::ParallelReduction, "large", 0, 0, 0, 0, 0, 0, 0, 16777219, 1, 2},
                };
                std::vector<std::vector<std::size_t>> z_large_groups;
                const auto z_large_decs = zero_sched.plan_decisions(
                    large_harmful_pair, 4ULL * 1024ULL * 1024ULL * 1024ULL, z_large_groups);
                if (!expect_true(z_large_groups.size() == 2 && z_large_decs[0].action == "REJECT_PAIR",
                                 "Zero-Cal should REJECT asymmetric SM-saturating MatMul_Large + Reduction_Large")) {
                    ++failures;
                }

                const std::vector<gpu_mgr::WorkloadProfileConfig> large_bw_pair = {
                    {"va_l", gpu_mgr::WorkloadType::VectorAddition, "large", 0, 0, 0, 0, 0, 0, 0, 16777216, 1, 2},
                    {"rd_l", gpu_mgr::WorkloadType::ParallelReduction, "large", 0, 0, 0, 0, 0, 0, 0, 16777219, 1, 2},
                };
                std::vector<std::vector<std::size_t>> z_bw_groups;
                const auto z_bw_decs = zero_sched.plan_decisions(
                    large_bw_pair, 4ULL * 1024ULL * 1024ULL * 1024ULL, z_bw_groups);
                if (!expect_true(z_bw_groups.size() == 2 && z_bw_decs[0].action == "REJECT_PAIR",
                                 "Zero-Cal should REJECT DRAM-contending VecAdd_Large + Reduction_Large")) {
                    ++failures;
                }

                // Live GPU execution under Zero-Cal without compatibility CSV
                gpu_mgr::SchedulerOptions z_opts = opts;
                z_opts.results_dir.clear();
                z_opts.profiling_csv_path.clear();
                z_opts.compatibility_csv_path.clear();
                const auto z_exec = zero_sched.execute(workloads, z_opts);
                if (!expect_true(z_exec.all_validated && z_exec.outcomes.size() == 4,
                                 "Zero-Cal live GPU execution failed")) {
                    ++failures;
                }
            }

            std::filesystem::remove_all(temp_dir);
        }

        if (failures > 0) {
            std::cerr << "Scheduler tests FAILED (" << failures << " failure(s)).\n";
            return 1;
        }

        std::cout << "All Phase 4 scheduler unit and integration tests PASSED.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Unhandled exception in scheduler_tests: " << ex.what() << "\n";
        return 1;
    }
}
