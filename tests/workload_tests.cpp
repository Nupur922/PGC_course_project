#include "workload.h"
#include "workload_base.h"

#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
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
bool expect_throws_invalid_arg(Fn&& fn, const std::string& msg) {
    try {
        fn();
        std::cerr << "[FAIL] Expected std::invalid_argument: " << msg << "\n";
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] Expected std::invalid_argument (" << msg << "), got: " << ex.what() << "\n";
        return false;
    }
}

bool verify_workload_run(
    std::unique_ptr<gpu_mgr::IWorkload> workload,
    const gpu_mgr::WorkloadRunConfig& cfg,
    const std::string& label) {
    const gpu_mgr::WorkloadExecutionResult res = workload->run_benchmark(cfg);
    bool ok = true;
    ok &= expect_true(res.validated && res.validation_passed, label + " validation failed");
    ok &= expect_true(res.repetitions == cfg.repetitions, label + " repetition count mismatch");
    ok &= expect_true(res.average_timing.kernel_time_ms >= 0.0, label + " negative kernel time");
    ok &= expect_true(res.average_timing.end_to_end_ms > 0.0, label + " non-positive end-to-end time");
    std::cout << "[PASS] " << label << " (" << res.dimensions_summary << ")"
              << " kernel_avg=" << res.average_timing.kernel_time_ms << " ms"
              << " max_abs_err=" << res.max_abs_error << "\n";
    return ok;
}

}  // namespace

int main() {
    try {
        int failures = 0;

        gpu_mgr::WorkloadRunConfig fast_cfg;
        fast_cfg.device_index = 0;
        fast_cfg.warmup_runs = 1;
        fast_cfg.repetitions = 2;
        fast_cfg.validate = true;

        gpu_mgr::WorkloadRunConfig rep_cfg;
        rep_cfg.device_index = 0;
        rep_cfg.warmup_runs = 1;
        rep_cfg.repetitions = 3;
        rep_cfg.validate = true;

        // 1. Matrix Multiplication: small, boundary/non-multiple, medium, larger.
        const std::vector<gpu_mgr::MatrixMultiplicationConfig> matmul_cases = {
            {1, 1, 1, "matmul_1x1x1"},
            {17, 19, 23, "matmul_non_mult_17x19x23"},
            {129, 65, 33, "matmul_non_mult_129x65x33"},
            {256, 256, 256, "matmul_medium_256"},
            {512, 512, 512, "matmul_large_512"},
        };
        for (const auto& c : matmul_cases) {
            if (!verify_workload_run(gpu_mgr::create_matrix_multiplication_workload(c), fast_cfg, c.id)) {
                ++failures;
            }
        }

        // 2. 2D Convolution: small, non-square/even-filter boundary, medium, larger.
        const std::vector<gpu_mgr::Convolution2DConfig> conv_cases = {
            {1, 1, 3, 3, "conv2d_1x1_3x3"},
            {17, 29, 5, 5, "conv2d_non_square_17x29_5x5"},
            {31, 19, 2, 4, "conv2d_even_filter_31x19_2x4"},
            {256, 256, 5, 5, "conv2d_medium_256_5x5"},
            {512, 512, 7, 7, "conv2d_large_512_7x7"},
        };
        for (const auto& c : conv_cases) {
            if (!verify_workload_run(gpu_mgr::create_convolution_2d_workload(c), fast_cfg, c.id)) {
                ++failures;
            }
        }

        // 3. Vector Addition: small, boundary/non-multiple-of-block, medium, larger.
        const std::vector<gpu_mgr::VectorAdditionConfig> vecadd_cases = {
            {1, "vecadd_1"},
            {255, "vecadd_255"},
            {257, "vecadd_257"},
            {100003, "vecadd_100003"},
            {1U << 20, "vecadd_medium_1M"},
            {1U << 23, "vecadd_large_8M"},
        };
        for (const auto& c : vecadd_cases) {
            if (!verify_workload_run(gpu_mgr::create_vector_addition_workload(c), rep_cfg, c.id)) {
                ++failures;
            }
        }

        // 4. Parallel Reduction: small, non-power-of-two boundary cases, medium, larger.
        const std::vector<gpu_mgr::ParallelReductionConfig> reduction_cases = {
            {1, "reduction_1"},
            {2, "reduction_2"},
            {3, "reduction_3"},
            {255, "reduction_255"},
            {257, "reduction_257"},
            {1000, "reduction_1000"},
            {100003, "reduction_100003"},
            {1U << 20, "reduction_medium_1M"},
            {(1U << 23) + 17U, "reduction_large_8M_plus_17"},
        };
        for (const auto& c : reduction_cases) {
            if (!verify_workload_run(gpu_mgr::create_parallel_reduction_workload(c), rep_cfg, c.id)) {
                ++failures;
            }
        }

        // 5. Input validation & error handling tests.
        if (!expect_throws_invalid_arg(
                []() { gpu_mgr::create_matrix_multiplication_workload({0, 16, 16, "bad"}); },
                "matmul M=0")) {
            ++failures;
        }
        if (!expect_throws_invalid_arg(
                []() { gpu_mgr::create_matrix_multiplication_workload({16, -4, 16, "bad"}); },
                "matmul K<0")) {
            ++failures;
        }
        if (!expect_throws_invalid_arg(
                []() { gpu_mgr::create_convolution_2d_workload({0, 16, 3, 3, "bad"}); },
                "conv2d H=0")) {
            ++failures;
        }
        if (!expect_throws_invalid_arg(
                []() { gpu_mgr::create_convolution_2d_workload({16, 16, 3, 0, "bad"}); },
                "conv2d KW=0")) {
            ++failures;
        }
        if (!expect_throws_invalid_arg(
                []() { gpu_mgr::create_vector_addition_workload({0, "bad"}); },
                "vecadd N=0")) {
            ++failures;
        }
        if (!expect_throws_invalid_arg(
                []() { gpu_mgr::create_parallel_reduction_workload({0, "bad"}); },
                "reduction N=0")) {
            ++failures;
        }
        if (!expect_throws_invalid_arg(
                []() {
                    auto w = gpu_mgr::create_vector_addition_workload({16, "bad_cfg"});
                    gpu_mgr::WorkloadRunConfig bad;
                    bad.repetitions = 0;
                    w->run_benchmark(bad);
                },
                "run_benchmark repetitions=0")) {
            ++failures;
        }
        if (!expect_throws_invalid_arg(
                []() {
                    auto w = gpu_mgr::create_vector_addition_workload({16, "bad_cfg2"});
                    gpu_mgr::WorkloadRunConfig bad;
                    bad.warmup_runs = -1;
                    w->run_benchmark(bad);
                },
                "run_benchmark warmup_runs=-1")) {
            ++failures;
        }

        // 6. Custom external input buffer tests (known values, output export, and invalid inputs).
        {
            const std::filesystem::path tmp_dir =
                std::filesystem::temp_directory_path() / "gpu_mgr_custom_workload_tests";
            std::filesystem::create_directories(tmp_dir);

            // 6a. MatMul 2x3 * 3x2 = [[58, 64], [139, 154]]
            gpu_mgr::MatrixMultiplicationConfig mm_custom{2, 3, 2, "custom_mm"};
            mm_custom.external_a = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
            mm_custom.external_b = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
            auto mm_wl = gpu_mgr::create_matrix_multiplication_workload(mm_custom);
            const auto mm_res = mm_wl->run_benchmark(fast_cfg);
            const std::string mm_out = (tmp_dir / "mm_out.bin").string();
            if (!expect_true(mm_res.validated && mm_res.validation_passed && mm_wl->export_output_binary(mm_out),
                             "custom_mm export failed")) {
                ++failures;
            } else {
                const auto c_vals = gpu_mgr::load_float32_binary(mm_out, 4, "mm_out check");
                const std::vector<float> expected = {58.0f, 64.0f, 139.0f, 154.0f};
                for (std::size_t idx = 0; idx < expected.size(); ++idx) {
                    if (!expect_true(std::abs(c_vals[idx] - expected[idx]) < 1e-4f,
                                     "custom_mm output mismatch")) {
                        ++failures;
                    }
                }
            }

            // 6b. Conv2D 3x3 input * 3x3 impulse filter (identity center = 1.0)
            gpu_mgr::Convolution2DConfig conv_custom{3, 3, 3, 3, "custom_conv"};
            conv_custom.external_input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f};
            conv_custom.external_filter = {0.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            auto conv_wl = gpu_mgr::create_convolution_2d_workload(conv_custom);
            const auto conv_res = conv_wl->run_benchmark(fast_cfg);
            const std::string conv_out = (tmp_dir / "conv_out.bin").string();
            if (!expect_true(conv_res.validation_passed && conv_wl->export_output_binary(conv_out),
                             "custom_conv validation/export failed")) {
                ++failures;
            } else {
                const auto o_vals = gpu_mgr::load_float32_binary(conv_out, 9, "conv_out check");
                if (!expect_true(std::abs(o_vals[4] - 10.0f) < 1e-4f, "custom_conv center mismatch")) {
                    ++failures;
                }
            }

            // 6c. VecAdd custom 5-element vector
            gpu_mgr::VectorAdditionConfig vec_custom{5, "custom_vec"};
            vec_custom.external_a = {1.5f, -2.0f, 3.25f, 4.0f, 5.5f};
            vec_custom.external_b = {2.5f, 6.0f, -1.25f, 0.5f, 4.5f};
            auto vec_wl = gpu_mgr::create_vector_addition_workload(vec_custom);
            const auto vec_res = vec_wl->run_benchmark(fast_cfg);
            const std::string vec_out = (tmp_dir / "vec_out.bin").string();
            if (!expect_true(vec_res.validation_passed && vec_wl->export_output_binary(vec_out),
                             "custom_vec validation/export failed")) {
                ++failures;
            } else {
                const auto v_vals = gpu_mgr::load_float32_binary(vec_out, 5, "vec_out check");
                if (!expect_true(std::abs(v_vals[0] - 4.0f) < 1e-5f &&
                                     std::abs(v_vals[4] - 10.0f) < 1e-5f,
                                 "custom_vec output mismatch")) {
                    ++failures;
                }
            }

            // 6d. Reduction custom 7-element (non-power-of-two) vector -> sum = 28.0
            gpu_mgr::ParallelReductionConfig red_custom{7, "custom_red"};
            red_custom.external_input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
            auto red_wl = gpu_mgr::create_parallel_reduction_workload(red_custom);
            const auto red_res = red_wl->run_benchmark(fast_cfg);
            const std::string red_out = (tmp_dir / "red_out.bin").string();
            if (!expect_true(red_res.validation_passed && red_wl->export_output_binary(red_out),
                             "custom_red validation/export failed")) {
                ++failures;
            } else {
                std::ifstream fin(red_out, std::ios::binary);
                double sum_val = 0.0;
                fin.read(reinterpret_cast<char*>(&sum_val), sizeof(double));
                if (!expect_true(static_cast<bool>(fin) && std::abs(sum_val - 28.0) < 1e-6,
                                 "custom_red scalar output mismatch")) {
                    ++failures;
                }
            }

            // 6e. Invalid external buffers (size mismatch, partial pair, NaN)
            if (!expect_throws_invalid_arg(
                    []() {
                        gpu_mgr::MatrixMultiplicationConfig bad{2, 2, 2, "bad_mm_ext"};
                        bad.external_a = {1.0f, 2.0f, 3.0f};  // expects 4
                        bad.external_b = {1.0f, 2.0f, 3.0f, 4.0f};
                        gpu_mgr::create_matrix_multiplication_workload(bad);
                    },
                    "external_a size mismatch")) {
                ++failures;
            }
            if (!expect_throws_invalid_arg(
                    []() {
                        gpu_mgr::VectorAdditionConfig bad{3, "bad_vec_partial"};
                        bad.external_a = {1.0f, 2.0f, 3.0f};
                        gpu_mgr::create_vector_addition_workload(bad);
                    },
                    "partial vector external_a without external_b")) {
                ++failures;
            }
            if (!expect_throws_invalid_arg(
                    []() {
                        gpu_mgr::ParallelReductionConfig bad{3, "bad_red_nan"};
                        bad.external_input = {
                            1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f};
                        gpu_mgr::create_parallel_reduction_workload(bad);
                    },
                    "reduction NaN element rejection")) {
                ++failures;
            }

            std::filesystem::remove_all(tmp_dir);
        }

        if (failures > 0) {
            std::cerr << "Workload tests FAILED (" << failures << " failure(s)).\n";
            return 1;
        }

        std::cout << "All Phase 2 workload tests PASSED.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Unhandled exception in workload_tests: " << ex.what() << "\n";
        return 1;
    }
}
