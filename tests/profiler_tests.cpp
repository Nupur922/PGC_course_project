#include "gpu_monitor.h"
#include "profiler.h"

#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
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

std::size_t count_non_empty_lines(const std::string& path) {
    std::ifstream in(path);
    std::size_t count = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) {
            ++count;
        }
    }
    return count;
}

}  // namespace

int main() {
    try {
        int failures = 0;

        // 1. Validate default config presets & CSV config loading.
        const auto all_defaults = gpu_mgr::WorkloadProfiler::default_workload_configs("all");
        if (!expect_true(all_defaults.size() == 12, "Expected 12 default workload profiles")) {
            ++failures;
        }
        const auto small_defaults = gpu_mgr::WorkloadProfiler::default_workload_configs("small");
        if (!expect_true(small_defaults.size() == 4, "Expected 4 small workload profiles")) {
            ++failures;
        }
        if (!expect_throws(
                []() { gpu_mgr::WorkloadProfiler::default_workload_configs("nonexistent_tier"); },
                "Unknown size tier filter")) {
            ++failures;
        }

        const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() / "gpu_mgr_profiler_tests";
        std::filesystem::create_directories(temp_dir);

        const std::filesystem::path bad_csv = temp_dir / "bad_config.csv";
        {
            std::ofstream out(bad_csv);
            out << "wrong_header,b\n1,2\n";
        }
        if (!expect_throws(
                [&]() { gpu_mgr::WorkloadProfiler::load_workload_configs_csv(bad_csv.string()); },
                "Malformed CSV header")) {
            ++failures;
        }

        const std::filesystem::path good_csv = temp_dir / "test_config.csv";
        {
            std::ofstream out(good_csv);
            out << "workload_id,workload_type,size_tier,m,k,n,height,width,kernel_height,kernel_width,num_elements,repetitions\n"
                << "mm_test,matmul,small,64,64,64,0,0,0,0,0,3\n"
                << "cv_test,conv2d,small,0,0,0,64,64,3,3,0,3\n"
                << "va_test,vecadd,small,0,0,0,0,0,0,0,65536,3\n"
                << "rd_test,reduction,small,0,0,0,0,0,0,0,65539,3\n";
        }

        const auto loaded = gpu_mgr::WorkloadProfiler::load_workload_configs_csv(good_csv.string());
        if (!expect_true(loaded.size() == 4, "Expected 4 rows loaded from test_config.csv")) {
            ++failures;
        }

        // 2. Profile loaded suite and verify CSV outputs and kernel resource attributes.
        gpu_mgr::WorkloadProfiler profiler;
        gpu_mgr::ProfilerOptions opts;
        opts.device_index = 0;
        opts.sampling_interval_ms = 5;
        opts.validate = true;
        opts.results_dir = temp_dir.string();

        const auto records = profiler.profile_suite(loaded, opts);
        if (!expect_true(records.size() == 4, "Expected 4 profiling records")) {
            ++failures;
        }

        for (const auto& rec : records) {
            if (!expect_true(rec.execution.validation_passed, rec.workload_id + " validation failed")) {
                ++failures;
            }
            if (!expect_true(rec.execution.kernel_resources.registers_per_thread > 0,
                             rec.workload_id + " expected registers_per_thread > 0")) {
                ++failures;
            }
            if (!expect_true(rec.execution.kernel_resources.theoretical_occupancy_pct > 0.0,
                             rec.workload_id + " expected theoretical_occupancy_pct > 0")) {
                ++failures;
            }
            if (!expect_true(rec.execution.peak_vram_used_bytes > 0,
                             rec.workload_id + " expected peak_vram_used_bytes > 0")) {
                ++failures;
            }
            if (!expect_true(rec.telemetry.sample_count >= 2,
                             rec.workload_id + " expected >= 2 telemetry samples")) {
                ++failures;
            }
            if (!expect_true(!rec.resource_classification.empty(),
                             rec.workload_id + " expected non-empty classification")) {
                ++failures;
            }
        }

        const std::string prof_csv = (temp_dir / "profiling_results.csv").string();
        const std::string tel_csv = (temp_dir / "gpu_telemetry.csv").string();
        if (!expect_true(std::filesystem::exists(prof_csv), "Expected profiling_results.csv to exist")) {
            ++failures;
        }
        if (!expect_true(std::filesystem::exists(tel_csv), "Expected gpu_telemetry.csv to exist")) {
            ++failures;
        }
        if (!expect_true(count_non_empty_lines(prof_csv) == 5,
                         "Expected 1 header + 4 data rows in profiling_results.csv")) {
            ++failures;
        }
        if (!expect_true(count_non_empty_lines(tel_csv) >= 9,
                         "Expected header + >=8 telemetry sample rows in gpu_telemetry.csv")) {
            ++failures;
        }

        // 3. Verify profile_single works cleanly under CUDA fallback when NVML is unavailable.
        {
            gpu_mgr::GpuMonitor fallback_mon(0, "nonexistent_nvml_for_profiler_test.dll");
            fallback_mon.initialize();
            std::vector<gpu_mgr::GpuTelemetrySample> fallback_samples;
            const auto rec = profiler.profile_single(loaded.back(), fallback_mon, opts, &fallback_samples);
            if (!expect_true(!rec.telemetry.nvml_used, "Expected fallback mode nvml_used == false")) {
                ++failures;
            }
            if (!expect_true(rec.telemetry.sample_count >= 2 && !fallback_samples.empty(),
                             "Expected telemetry samples in CUDA fallback mode")) {
                ++failures;
            }
        }

        std::filesystem::remove_all(temp_dir);

        if (failures > 0) {
            std::cerr << "Profiler tests FAILED (" << failures << " failure(s)).\n";
            return 1;
        }

        std::cout << "All Phase 3 profiler tests PASSED.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Unhandled exception in profiler_tests: " << ex.what() << "\n";
        return 1;
    }
}
