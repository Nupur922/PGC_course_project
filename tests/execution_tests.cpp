#include "execution_manager.h"
#include "workload_base.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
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

std::string read_text_file(const std::string& path) {
    std::ifstream in(path);
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

enum class FaultMode {
    None,
    FailAlloc,
    FailKernelCudaLaunch,
    FailSync,
    FailValidation
};

/**
 * @brief Controlled test workload tracking allocate_device / release_device balance
 *        and injecting stage-specific failures.
 */
class TrackedFaultWorkload final : public gpu_mgr::IWorkload {
public:
    TrackedFaultWorkload(std::string id, FaultMode mode, std::size_t vram_bytes = 4096)
        : id_(std::move(id)), mode_(mode), vram_bytes_(vram_bytes) {}

    ~TrackedFaultWorkload() override { release_device(); }

    std::string id() const override { return id_; }
    gpu_mgr::WorkloadType type() const override { return gpu_mgr::WorkloadType::VectorAddition; }
    std::string dimensions_description() const override { return "1024 tracked"; }
    std::size_t estimated_vram_bytes() const override { return vram_bytes_; }

    void prepare_host_data() override {
        prepared_ = true;
    }

    void allocate_device() override {
        if (mode_ == FaultMode::FailAlloc) {
            throw std::runtime_error("Simulated CUDA allocation failure");
        }
        CUDA_CHECK(cudaMalloc(&d_buf_, vram_bytes_));
        ++alloc_calls;
    }

    void copy_h2d(cudaStream_t stream) override {
        CUDA_CHECK(cudaMemsetAsync(d_buf_, 1, vram_bytes_, stream));
    }

    void launch_kernel(cudaStream_t stream) override {
        if (mode_ == FaultMode::FailKernelCudaLaunch) {
            // Deliberately trigger a real CUDA runtime invalid-argument error without corrupting context.
            CUDA_CHECK(cudaMemsetAsync(nullptr, 0, 64, stream));
        }
        CUDA_CHECK(cudaMemsetAsync(d_buf_, 2, vram_bytes_, stream));
    }

    void copy_d2h(cudaStream_t stream) override {
        if (mode_ == FaultMode::FailSync) {
            throw std::runtime_error("Simulated synchronization / async execution failure");
        }
        char host_byte = 0;
        CUDA_CHECK(cudaMemcpyAsync(&host_byte, d_buf_, 1, cudaMemcpyDeviceToHost, stream));
    }

    void release_device() noexcept override {
        if (d_buf_ != nullptr) {
            cudaFree(d_buf_);
            d_buf_ = nullptr;
            ++release_calls;
        }
    }

    gpu_mgr::ValidationMetrics validate_against_cpu() override {
        gpu_mgr::ValidationMetrics vm;
        if (mode_ == FaultMode::FailValidation) {
            vm.passed = false;
            vm.max_abs_error = 1.25;
            vm.max_rel_error = 0.5;
            return vm;
        }
        vm.passed = true;
        vm.max_abs_error = 0.0;
        vm.max_rel_error = 0.0;
        return vm;
    }

    gpu_mgr::KernelResourceProfile query_kernel_resources(int) const override {
        return {};
    }

    gpu_mgr::WorkloadExecutionResult run_benchmark(const gpu_mgr::WorkloadRunConfig&) override {
        return {};
    }

    int alloc_calls = 0;
    int release_calls = 0;

private:
    std::string id_;
    FaultMode mode_ = FaultMode::None;
    std::size_t vram_bytes_ = 4096;
    bool prepared_ = false;
    void* d_buf_ = nullptr;
};

std::vector<gpu_mgr::WorkloadProfileConfig> make_small_suite() {
    return {
        {"mm_e", gpu_mgr::WorkloadType::MatrixMultiplication, "small", 128, 128, 128, 0, 0, 0, 0, 0, 1, 2},
        {"cv_e", gpu_mgr::WorkloadType::Convolution2D, "small", 0, 0, 0, 128, 128, 3, 3, 0, 1, 2},
        {"va_e", gpu_mgr::WorkloadType::VectorAddition, "small", 0, 0, 0, 0, 0, 0, 0, 65536, 1, 2},
        {"rd_e", gpu_mgr::WorkloadType::ParallelReduction, "small", 0, 0, 0, 0, 0, 0, 0, 65539, 1, 2},
    };
}

}  // namespace

int main() {
    try {
        int failures = 0;
        const std::filesystem::path temp_dir =
            std::filesystem::temp_directory_path() / "gpu_mgr_execution_tests";
        std::filesystem::create_directories(temp_dir);

        gpu_mgr::ExecutionManager manager;
        const auto suite = make_small_suite();

        // 1. Test CUDA stream lifecycle (RAII move semantics, no double destruction, pool sync/release)
        {
            gpu_mgr::CudaStreamHandle s1(cudaStreamNonBlocking);
            if (!expect_true(s1.valid(), "Expected valid CudaStreamHandle after create")) {
                ++failures;
            }
            gpu_mgr::CudaStreamHandle s2(std::move(s1));
            if (!expect_true(!s1.valid() && s2.valid(), "Expected move ctor to transfer stream ownership")) {
                ++failures;
            }
            s2.synchronize();
            s2.destroy();
            s2.destroy();  // idempotent destroy must be safe
            if (!expect_true(!s2.valid(), "Expected stream invalid after destroy")) {
                ++failures;
            }

            gpu_mgr::CudaStreamPool pool;
            pool.resize(3, 0);
            if (!expect_true(pool.size() == 3, "Expected stream pool size 3")) {
                ++failures;
            }
            pool.synchronize_all();
            pool.release_all();
            if (!expect_true(pool.size() == 0, "Expected empty stream pool after release_all")) {
                ++failures;
            }
        }

        // 2. Test each workload individually through ExecutionManager
        for (const auto& cfg : suite) {
            gpu_mgr::ExecutionManagerOptions opts;
            opts.strategy = gpu_mgr::SchedulingStrategy::Sequential;
            opts.run_id = "single_" + cfg.workload_id;
            opts.export_reports = false;
            opts.scheduler_options.warmup_runs = 1;
            opts.scheduler_options.repetitions = 2;
            opts.scheduler_options.validate = true;
            opts.scheduler_options.results_dir = temp_dir.string();

            const auto rep = manager.execute({cfg}, opts);
            if (!expect_true(rep.all_succeeded && rep.all_validated && rep.records.size() == 1,
                             "Single execution failed for " + cfg.workload_id)) {
                ++failures;
            }
            if (!expect_true(rep.records[0].status == gpu_mgr::ExecutionStatus::Succeeded &&
                                 rep.records[0].last_stage == gpu_mgr::ExecutionStage::Completed,
                             "Expected SUCCEEDED/Completed for " + cfg.workload_id)) {
                ++failures;
            }
        }

        // 3. Test all 4 workloads through Sequential, Concurrent, and Heuristic schedulers
        {
            gpu_mgr::ExecutionManagerOptions seq_opts;
            seq_opts.strategy = gpu_mgr::SchedulingStrategy::Sequential;
            seq_opts.run_id = "exec_seq_test";
            seq_opts.scheduler_options.warmup_runs = 1;
            seq_opts.scheduler_options.repetitions = 2;
            seq_opts.scheduler_options.results_dir = temp_dir.string();
            seq_opts.scheduler_options.profiling_csv_path.clear();

            const auto seq_rep = manager.execute(suite, seq_opts);
            if (!expect_true(seq_rep.all_succeeded && seq_rep.all_validated && seq_rep.records.size() == 4,
                             "ExecutionManager Sequential batch failed")) {
                ++failures;
            }

            gpu_mgr::ExecutionManagerOptions conc_opts = seq_opts;
            conc_opts.strategy = gpu_mgr::SchedulingStrategy::Concurrent;
            conc_opts.run_id = "exec_conc_test";
            const auto conc_rep = manager.execute(suite, conc_opts);
            if (!expect_true(conc_rep.all_succeeded && conc_rep.all_validated && conc_rep.records.size() == 4,
                             "ExecutionManager Concurrent batch failed")) {
                ++failures;
            }
            if (!expect_true(conc_rep.records[0].cuda_stream_id != conc_rep.records[1].cuda_stream_id,
                             "Expected distinct CUDA stream IDs in concurrent execution")) {
                ++failures;
            }

            gpu_mgr::ExecutionManagerOptions no_tel_opts = seq_opts;
            no_tel_opts.enable_telemetry = false;
            no_tel_opts.export_reports = false;
            no_tel_opts.run_id = "exec_no_tel_test";
            const auto no_tel_rep = manager.execute(suite, no_tel_opts);
            if (!expect_true(no_tel_rep.all_succeeded && no_tel_rep.telemetry_overhead_ms == 0.0 &&
                                 no_tel_rep.telemetry_samples.empty(),
                             "Expected zero telemetry overhead when telemetry is disabled")) {
                ++failures;
            }

            // Heuristic with 1 eligible CO_LOCATE pair + 2 SEQUENTIAL fallbacks
            gpu_mgr::PairwiseExperimentRecord compat_pair;
            compat_pair.pair_id = "mm_e+cv_e";
            compat_pair.workload_a = suite[0];
            compat_pair.workload_b = suite[1];
            compat_pair.dimensions_a = "128x128 * 128x128";
            compat_pair.dimensions_b = "128x128 * 3x3";
            compat_pair.seq_pair_kernel_makespan_ms = 1.0;
            compat_pair.conc_pair_kernel_makespan_ms = 0.7;
            compat_pair.kernel_slowdown_a = 1.05;
            compat_pair.kernel_slowdown_b = 1.10;
            compat_pair.kernel_makespan_improvement_pct = 30.0;
            compat_pair.kernel_compatibility_score = 1.30;

            gpu_mgr::ExecutionManagerOptions heur_opts = seq_opts;
            heur_opts.strategy = gpu_mgr::SchedulingStrategy::Heuristic;
            heur_opts.run_id = "exec_heur_test";
            heur_opts.scheduler_options.compatibility_csv_path.clear();

            const auto heur_rep = manager.execute(suite, heur_opts, {}, {compat_pair});
            if (!expect_true(heur_rep.all_succeeded && heur_rep.all_validated && heur_rep.records.size() == 4,
                             "ExecutionManager Heuristic batch failed")) {
                ++failures;
            }
            // Verify ExecutionManager respected CO_LOCATE(mm_e, cv_e) -> stream 0 & stream 1,
            // and SEQUENTIAL(va_e, rd_e) -> both on stream 0.
            if (!expect_true(heur_rep.records[0].stream_index == 0 &&
                                 heur_rep.records[1].stream_index == 1,
                             "Expected heuristic co-located pair on stream 0 and stream 1")) {
                ++failures;
            }
            if (!expect_true(heur_rep.records[2].stream_index == 0 &&
                                 heur_rep.records[3].stream_index == 0,
                             "Expected sequential fallback workloads on stream 0")) {
                ++failures;
            }

            const std::string csv_path = (temp_dir / "execution_records.csv").string();
            const std::string json_path = (temp_dir / "execution_report.json").string();
            if (!expect_true(std::filesystem::exists(csv_path) && std::filesystem::exists(json_path),
                             "Expected execution_records.csv and execution_report.json")) {
                ++failures;
            }
            const std::string json_txt = read_text_file(json_path);
            if (!expect_true(json_txt.find("\"run_id\": \"exec_heur_test\"") != std::string::npos &&
                                 json_txt.find("\"all_succeeded\": true") != std::string::npos,
                             "Unexpected JSON report contents")) {
                ++failures;
            }
        }

        // 4. Error handling, cleanup, and recovery tests
        {
            gpu_mgr::ExecutionManagerOptions err_opts;
            err_opts.strategy = gpu_mgr::SchedulingStrategy::Sequential;
            err_opts.export_reports = false;
            err_opts.scheduler_options.warmup_runs = 0;
            err_opts.scheduler_options.repetitions = 1;
            err_opts.scheduler_options.validate = true;
            err_opts.scheduler_options.results_dir.clear();

            // 4a. Invalid batch arguments throw
            if (!expect_throws(
                    [&]() { manager.execute({}, err_opts); },
                    "Empty workload list should throw")) {
                ++failures;
            }

            // 4b. Invalid workload config inside submission -> Failed at Initialization
            gpu_mgr::WorkloadProfileConfig bad_cfg = suite[0];
            bad_cfg.m = 0;
            const auto bad_init_rep = manager.execute({bad_cfg}, err_opts);
            if (!expect_true(!bad_init_rep.all_succeeded &&
                                 bad_init_rep.records[0].status == gpu_mgr::ExecutionStatus::Failed &&
                                 bad_init_rep.records[0].failed_stage == gpu_mgr::ExecutionStage::Initialization,
                             "Expected Initialization failure for m=0")) {
                ++failures;
            }

            // 4c. Allocation failure in concurrent pair -> partner must still clean up!
            auto healthy = std::make_shared<TrackedFaultWorkload>("healthy", FaultMode::None, 4096);
            auto fail_alloc = std::make_shared<TrackedFaultWorkload>("fail_alloc", FaultMode::FailAlloc, 4096);
            gpu_mgr::ExecutionManagerOptions conc_err_opts = err_opts;
            conc_err_opts.strategy = gpu_mgr::SchedulingStrategy::Concurrent;
            const auto alloc_rep = manager.execute_submissions(
                {{suite[2], healthy}, {suite[3], fail_alloc}}, conc_err_opts);
            if (!expect_true(!alloc_rep.all_succeeded &&
                                 alloc_rep.records[1].status == gpu_mgr::ExecutionStatus::Failed &&
                                 alloc_rep.records[1].failed_stage == gpu_mgr::ExecutionStage::Allocation,
                             "Expected Allocation failure record")) {
                ++failures;
            }
            if (!expect_true(healthy->alloc_calls == healthy->release_calls,
                             "Expected healthy partner device memory to be cleaned up on allocation failure")) {
                ++failures;
            }

            // 4d. Insufficient VRAM pre-check failure
            gpu_mgr::ExecutionManagerOptions low_vram_opts = err_opts;
            low_vram_opts.simulated_free_vram_override_bytes = 512;
            const auto low_vram_rep = manager.execute({suite[0]}, low_vram_opts);
            if (!expect_true(!low_vram_rep.all_succeeded &&
                                 low_vram_rep.records[0].status == gpu_mgr::ExecutionStatus::Failed &&
                                 low_vram_rep.records[0].failed_stage == gpu_mgr::ExecutionStage::Allocation,
                             "Expected Allocation failure on insufficient VRAM")) {
                ++failures;
            }

            // 4e. CUDA kernel launch error -> Failed at KernelExecution + cleanup
            auto fail_kern = std::make_shared<TrackedFaultWorkload>(
                "fail_kern", FaultMode::FailKernelCudaLaunch, 4096);
            const auto kern_rep = manager.execute_submissions({{suite[2], fail_kern}}, err_opts);
            if (!expect_true(!kern_rep.all_succeeded &&
                                 kern_rep.records[0].status == gpu_mgr::ExecutionStatus::Failed &&
                                 kern_rep.records[0].failed_stage == gpu_mgr::ExecutionStage::KernelExecution,
                             "Expected KernelExecution failure record")) {
                ++failures;
            }
            if (!expect_true(fail_kern->alloc_calls == 1 && fail_kern->release_calls == 1,
                             "Expected cleanup after kernel launch failure")) {
                ++failures;
            }

            // 4f. Async / Synchronization error -> Failed at Synchronization/D2H + cleanup
            auto fail_sync = std::make_shared<TrackedFaultWorkload>("fail_sync", FaultMode::FailSync, 4096);
            const auto sync_rep = manager.execute_submissions({{suite[2], fail_sync}}, err_opts);
            if (!expect_true(!sync_rep.all_succeeded &&
                                 sync_rep.records[0].status == gpu_mgr::ExecutionStatus::Failed,
                             "Expected sync failure record")) {
                ++failures;
            }
            if (!expect_true(fail_sync->alloc_calls == 1 && fail_sync->release_calls == 1,
                             "Expected cleanup after sync failure")) {
                ++failures;
            }

            // 4g. Validation failure -> Failed at Validation, never marked Succeeded
            auto fail_val = std::make_shared<TrackedFaultWorkload>(
                "fail_val", FaultMode::FailValidation, 4096);
            const auto val_rep = manager.execute_submissions({{suite[2], fail_val}}, err_opts);
            if (!expect_true(!val_rep.all_succeeded && !val_rep.all_validated &&
                                 val_rep.records[0].status == gpu_mgr::ExecutionStatus::Failed &&
                                 val_rep.records[0].failed_stage == gpu_mgr::ExecutionStage::Validation &&
                                 !val_rep.records[0].validation_passed,
                             "Expected Validation failure to mark status FAILED")) {
                ++failures;
            }
            if (!expect_true(fail_val->alloc_calls == 1 && fail_val->release_calls == 1,
                             "Expected cleanup after validation failure")) {
                ++failures;
            }
        }

        // 5. Repeated execution without VRAM or stream leaks (after prior error recovery!)
        {
            gpu_mgr::ExecutionManagerOptions rep_opts;
            rep_opts.strategy = gpu_mgr::SchedulingStrategy::Concurrent;
            rep_opts.export_reports = false;
            rep_opts.scheduler_options.warmup_runs = 1;
            rep_opts.scheduler_options.repetitions = 1;
            rep_opts.scheduler_options.validate = true;
            rep_opts.scheduler_options.results_dir.clear();

            // Prime context & measure baseline free VRAM
            const auto warm = manager.execute(suite, rep_opts);
            if (!expect_true(warm.all_succeeded, "Warm repeat execution failed")) {
                ++failures;
            }

            std::size_t free_before = 0;
            std::size_t total_vram = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_before, &total_vram));

            for (int iter = 0; iter < 8; ++iter) {
                const auto r = manager.execute(suite, rep_opts);
                if (!expect_true(r.all_succeeded && r.all_validated,
                                 "Repeated execution failed at iteration " + std::to_string(iter))) {
                    ++failures;
                    break;
                }
            }

            std::size_t free_after = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_after, &total_vram));
            // Allow small driver/WDDM margin (4 MiB), reject significant leaks
            const std::size_t leaked_bytes =
                (free_before > free_after) ? (free_before - free_after) : 0;
            if (!expect_true(leaked_bytes <= 4ULL * 1024ULL * 1024ULL,
                             "Unexpected VRAM drop after repeated executions: " +
                                 std::to_string(leaked_bytes) + " bytes")) {
                ++failures;
            }
        }

        // 6. Custom binary manifest loading + ExecutionManager batch + output export
        {
            const std::filesystem::path custom_dir = temp_dir / "custom_suite";
            std::filesystem::create_directories(custom_dir);

            const std::vector<float> mm_a = {1.0f, 2.0f, 3.0f, 4.0f};
            const std::vector<float> mm_b = {5.0f, 6.0f, 7.0f, 8.0f};
            const std::vector<float> va_a = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f};
            const std::vector<float> va_b = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
            const std::vector<float> rd_in = {2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f};

            gpu_mgr::write_binary_buffer((custom_dir / "mm_a.bin").string(), mm_a.data(), mm_a.size() * sizeof(float));
            gpu_mgr::write_binary_buffer((custom_dir / "mm_b.bin").string(), mm_b.data(), mm_b.size() * sizeof(float));
            gpu_mgr::write_binary_buffer((custom_dir / "va_a.bin").string(), va_a.data(), va_a.size() * sizeof(float));
            gpu_mgr::write_binary_buffer((custom_dir / "va_b.bin").string(), va_b.data(), va_b.size() * sizeof(float));
            gpu_mgr::write_binary_buffer((custom_dir / "rd_a.bin").string(), rd_in.data(), rd_in.size() * sizeof(float));

            const std::filesystem::path manifest = custom_dir / "custom_workloads.csv";
            {
                std::ofstream mcsv(manifest, std::ios::trunc);
                mcsv << "workload_id,workload_type,size_tier,m,k,n,height,width,kernel_height,kernel_width,num_elements,repetitions,input_a_path,input_b_path,output_bin_path\n";
                mcsv << "c_mm,matmul,custom,2,2,2,0,0,0,0,0,2,mm_a.bin,mm_b.bin,"
                     << (custom_dir / "c_mm_out.bin").string() << "\n";
                mcsv << "c_va,vecadd,custom,0,0,0,0,0,0,0,5,2,va_a.bin,va_b.bin,"
                     << (custom_dir / "c_va_out.bin").string() << "\n";
                mcsv << "c_rd,reduction,custom,0,0,0,0,0,0,0,6,2,rd_a.bin,,"
                     << (custom_dir / "c_rd_out.bin").string() << "\n";
            }

            const auto custom_cfgs = gpu_mgr::WorkloadProfiler::load_custom_workloads_csv(manifest.string());
            if (!expect_true(custom_cfgs.size() == 3, "Expected 3 custom configs from manifest")) {
                ++failures;
            }

            gpu_mgr::SchedulerOptions cal_opts;
            cal_opts.device_index = 0;
            cal_opts.warmup_runs = 1;
            cal_opts.repetitions = 2;
            cal_opts.validate = true;
            cal_opts.results_dir.clear();
            const auto baselines = gpu_mgr::PairwiseAnalyzer::measure_solo_baselines(custom_cfgs, cal_opts);
            const auto pairs = gpu_mgr::PairwiseAnalyzer::measure_all_pairs(custom_cfgs, baselines, cal_opts);

            for (auto strat : {gpu_mgr::SchedulingStrategy::Sequential,
                               gpu_mgr::SchedulingStrategy::Concurrent,
                               gpu_mgr::SchedulingStrategy::Heuristic}) {
                gpu_mgr::ExecutionManagerOptions c_opts;
                c_opts.strategy = strat;
                c_opts.enable_telemetry = false;
                c_opts.export_reports = false;
                c_opts.scheduler_options.warmup_runs = 1;
                c_opts.scheduler_options.repetitions = 2;
                c_opts.scheduler_options.validate = true;
                c_opts.scheduler_options.results_dir.clear();

                const auto c_rep = manager.execute(custom_cfgs, c_opts, baselines, pairs);
                if (!expect_true(c_rep.all_succeeded && c_rep.all_validated && c_rep.records.size() == 3,
                                 "Custom ExecutionManager run failed for strategy")) {
                    ++failures;
                }
            }

            const auto mm_out = gpu_mgr::load_float32_binary(
                (custom_dir / "c_mm_out.bin").string(), 4, "c_mm_out");
            if (!expect_true(std::abs(mm_out[0] - 19.0f) < 1e-4f && std::abs(mm_out[3] - 50.0f) < 1e-4f,
                             "Unexpected custom MatMul output through ExecutionManager")) {
                ++failures;
            }

            // Negative case: wrong binary size on custom manifest fails Initialization cleanly
            auto bad_custom = custom_cfgs[0];
            bad_custom.m = 4;  // binary only has 4 floats instead of 8
            gpu_mgr::ExecutionManagerOptions bad_opts;
            bad_opts.strategy = gpu_mgr::SchedulingStrategy::Sequential;
            bad_opts.enable_telemetry = false;
            bad_opts.export_reports = false;
            const auto bad_rep = manager.execute({bad_custom}, bad_opts);
            if (!expect_true(!bad_rep.all_succeeded &&
                                 bad_rep.records[0].status == gpu_mgr::ExecutionStatus::Failed &&
                                 bad_rep.records[0].failed_stage == gpu_mgr::ExecutionStage::Initialization,
                             "Expected Initialization failure on mismatched binary size")) {
                ++failures;
            }
        }

        std::filesystem::remove_all(temp_dir);

        if (failures > 0) {
            std::cerr << "ExecutionManager tests FAILED (" << failures << " failure(s)).\n";
            return 1;
        }

        std::cout << "All Phase 5 ExecutionManager unit and GPU integration tests PASSED.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Unhandled exception in execution_tests: " << ex.what() << "\n";
        return 1;
    }
}
