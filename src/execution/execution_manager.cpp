#include "execution_manager.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace gpu_mgr {

namespace {

double elapsed_ms(
    const std::chrono::steady_clock::time_point& start,
    const std::chrono::steady_clock::time_point& stop) {
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

double mean_of(const std::vector<double>& v) {
    if (v.empty()) {
        return 0.0;
    }
    double sum = 0.0;
    for (double x : v) {
        sum += x;
    }
    return sum / static_cast<double>(v.size());
}

double sample_stddev(const std::vector<double>& v, double mean) {
    if (v.size() < 2) {
        return 0.0;
    }
    double sum_sq = 0.0;
    for (double x : v) {
        const double d = x - mean;
        sum_sq += d * d;
    }
    return std::sqrt(sum_sq / static_cast<double>(v.size() - 1));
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

std::string json_escape(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '"':
                oss << "\\\"";
                break;
            case '\\':
                oss << "\\\\";
                break;
            case '\b':
                oss << "\\b";
                break;
            case '\f':
                oss << "\\f";
                break;
            case '\n':
                oss << "\\n";
                break;
            case '\r':
                oss << "\\r";
                break;
            case '\t':
                oss << "\\t";
                break;
            default:
                if (c < 0x20) {
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<unsigned int>(c) << std::dec;
                } else {
                    oss << static_cast<char>(c);
                }
                break;
        }
    }
    return oss.str();
}

const SoloBaselineEntry* lookup_baseline(
    const std::vector<SoloBaselineEntry>& baselines,
    const WorkloadProfileConfig& cfg,
    const std::string& dims) {
    for (const auto& b : baselines) {
        if (b.workload_id == cfg.workload_id) {
            return &b;
        }
    }
    for (const auto& b : baselines) {
        if (b.type == cfg.type && b.dimensions == dims) {
            return &b;
        }
    }
    return nullptr;
}

struct ScopedWorkloadCleanup {
    std::vector<IWorkload*> targets;
    bool active = true;
    explicit ScopedWorkloadCleanup(std::vector<IWorkload*> list)
        : targets(std::move(list)) {}
    ~ScopedWorkloadCleanup() {
        if (active) {
            for (auto* w : targets) {
                if (w != nullptr) {
                    w->release_device();
                }
            }
        }
    }
    void release_now() noexcept {
        for (auto* w : targets) {
            if (w != nullptr) {
                w->release_device();
            }
        }
        active = false;
    }
};

std::string default_run_id_now(SchedulingStrategy strategy) {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now.time_since_epoch())
                        .count();
    return scheduling_strategy_to_string(strategy) + "_" + std::to_string(ms);
}

}  // namespace

std::string execution_stage_to_string(ExecutionStage stage) {
    switch (stage) {
        case ExecutionStage::Initialization:
            return "Initialization";
        case ExecutionStage::Planning:
            return "Planning";
        case ExecutionStage::StreamSetup:
            return "StreamSetup";
        case ExecutionStage::Allocation:
            return "Allocation";
        case ExecutionStage::H2D:
            return "H2D";
        case ExecutionStage::KernelExecution:
            return "KernelExecution";
        case ExecutionStage::D2H:
            return "D2H";
        case ExecutionStage::Synchronization:
            return "Synchronization";
        case ExecutionStage::Validation:
            return "Validation";
        case ExecutionStage::Cleanup:
            return "Cleanup";
        case ExecutionStage::Completed:
            return "Completed";
    }
    return "Unknown";
}

std::string execution_status_to_string(ExecutionStatus status) {
    switch (status) {
        case ExecutionStatus::Pending:
            return "PENDING";
        case ExecutionStatus::Succeeded:
            return "SUCCEEDED";
        case ExecutionStatus::Failed:
            return "FAILED";
    }
    return "UNKNOWN";
}

// --- CudaStreamHandle ---

CudaStreamHandle::CudaStreamHandle(unsigned int flags) {
    create(flags);
}

CudaStreamHandle::~CudaStreamHandle() {
    destroy();
}

CudaStreamHandle::CudaStreamHandle(CudaStreamHandle&& other) noexcept
    : stream_(other.stream_) {
    other.stream_ = nullptr;
}

CudaStreamHandle& CudaStreamHandle::operator=(CudaStreamHandle&& other) noexcept {
    if (this != &other) {
        destroy();
        stream_ = other.stream_;
        other.stream_ = nullptr;
    }
    return *this;
}

void CudaStreamHandle::create(unsigned int flags) {
    destroy();
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags));
}

void CudaStreamHandle::synchronize() const {
    if (stream_ != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
}

void CudaStreamHandle::destroy() noexcept {
    if (stream_ != nullptr) {
        // Ensure no pending GPU work remains before destroying the stream.
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

std::string CudaStreamHandle::id_string() const {
    if (stream_ == nullptr) {
        return "null";
    }
    std::ostringstream oss;
    oss << "0x" << std::hex << reinterpret_cast<std::uintptr_t>(stream_);
    return oss.str();
}

// --- CudaEventHandle ---

CudaEventHandle::~CudaEventHandle() {
    destroy();
}

CudaEventHandle::CudaEventHandle(CudaEventHandle&& other) noexcept
    : event_(other.event_) {
    other.event_ = nullptr;
}

CudaEventHandle& CudaEventHandle::operator=(CudaEventHandle&& other) noexcept {
    if (this != &other) {
        destroy();
        event_ = other.event_;
        other.event_ = nullptr;
    }
    return *this;
}

void CudaEventHandle::create() {
    destroy();
    CUDA_CHECK(cudaEventCreate(&event_));
}

void CudaEventHandle::destroy() noexcept {
    if (event_ != nullptr) {
        cudaEventDestroy(event_);
        event_ = nullptr;
    }
}

// --- CudaStreamPool ---

CudaStreamPool::~CudaStreamPool() {
    release_all();
}

void CudaStreamPool::resize(std::size_t count, int device_index) {
    release_all();
    CUDA_CHECK(cudaSetDevice(device_index));
    streams_.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        streams_.emplace_back(cudaStreamNonBlocking);
    }
}

void CudaStreamPool::synchronize_all() const {
    for (const auto& s : streams_) {
        s.synchronize();
    }
}

void CudaStreamPool::release_all() noexcept {
    for (auto& s : streams_) {
        s.destroy();
    }
    streams_.clear();
}

const CudaStreamHandle& CudaStreamPool::at(std::size_t index) const {
    if (index >= streams_.size()) {
        throw std::out_of_range("Stream pool index out of range.");
    }
    return streams_[index];
}

// --- ExecutionManager ---

ExecutionBatchReport ExecutionManager::execute(
    const std::vector<WorkloadProfileConfig>& workloads,
    const ExecutionManagerOptions& options,
    const std::vector<SoloBaselineEntry>& baselines,
    const std::vector<PairwiseExperimentRecord>& compatibility_records) {
    std::vector<ManagedWorkloadSubmission> submissions;
    submissions.reserve(workloads.size());
    for (const auto& cfg : workloads) {
        ManagedWorkloadSubmission sub;
        sub.config = cfg;
        submissions.push_back(std::move(sub));
    }
    return execute_submissions(submissions, options, baselines, compatibility_records);
}

ExecutionBatchReport ExecutionManager::execute_submissions(
    const std::vector<ManagedWorkloadSubmission>& submissions,
    const ExecutionManagerOptions& options,
    const std::vector<SoloBaselineEntry>& baselines,
    const std::vector<PairwiseExperimentRecord>& compatibility_records) {
    const auto& sched_opts = options.scheduler_options;
    if (submissions.empty()) {
        throw std::invalid_argument("ExecutionManager requires at least one workload submission.");
    }
    if (sched_opts.warmup_runs < 0 || sched_opts.repetitions < 1) {
        throw std::invalid_argument("Invalid warmup_runs or repetitions.");
    }

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (sched_opts.device_index < 0 || sched_opts.device_index >= device_count) {
        throw std::invalid_argument("CUDA device index out of range.");
    }

    CUDA_CHECK(cudaSetDevice(sched_opts.device_index));
    CUDA_CHECK(cudaFree(nullptr));

    ExecutionBatchReport report;
    report.run_id =
        options.run_id.empty() ? default_run_id_now(options.strategy) : options.run_id;
    report.strategy = options.strategy;
    switch (options.strategy) {
        case SchedulingStrategy::Sequential:
            report.scheduler_name = "SequentialScheduler";
            break;
        case SchedulingStrategy::Concurrent:
            report.scheduler_name = "ConcurrentScheduler";
            break;
        case SchedulingStrategy::Heuristic:
            report.scheduler_name = "PerformanceAwareHeuristicScheduler";
            break;
    }

    const std::size_t n = submissions.size();
    report.records.resize(n);

    std::vector<WorkloadProfileConfig> configs;
    configs.reserve(n);
    std::vector<std::shared_ptr<IWorkload>> instances(n);
    bool init_failed = false;

    // 1. Workload Initialization stage
    for (std::size_t i = 0; i < n; ++i) {
        configs.push_back(submissions[i].config);
        auto& rec = report.records[i];
        rec.run_id = report.run_id;
        rec.workload_id = submissions[i].config.workload_id;
        rec.workload_type = submissions[i].config.type;
        rec.scheduler_name = report.scheduler_name;
        rec.status = ExecutionStatus::Pending;
        rec.last_stage = ExecutionStage::Initialization;

        try {
            if (submissions[i].custom_instance != nullptr) {
                instances[i] = submissions[i].custom_instance;
                if (rec.workload_id.empty()) {
                    rec.workload_id = instances[i]->id();
                    configs[i].workload_id = rec.workload_id;
                }
            } else {
                instances[i] = WorkloadProfiler::create_workload(submissions[i].config);
            }
            rec.workload_type = instances[i]->type();
            rec.dimensions = instances[i]->dimensions_description();
            rec.workload_vram_bytes = instances[i]->estimated_vram_bytes();
            instances[i]->prepare_host_data();
        } catch (const std::exception& ex) {
            rec.status = ExecutionStatus::Failed;
            rec.failed_stage = ExecutionStage::Initialization;
            rec.error_message = ex.what();
            init_failed = true;
            if (report.error_summary.empty()) {
                report.error_summary =
                    "Initialization failed for '" + rec.workload_id + "': " + ex.what();
            }
        }
    }

    if (init_failed) {
        for (auto& rec : report.records) {
            if (rec.status == ExecutionStatus::Pending) {
                rec.status = ExecutionStatus::Failed;
                rec.failed_stage = ExecutionStage::Initialization;
                rec.error_message = "Aborted due to batch initialization failure";
            }
        }
        report.all_succeeded = false;
        report.all_validated = false;
        if (options.export_reports && !sched_opts.results_dir.empty()) {
            std::filesystem::create_directories(sched_opts.results_dir);
            write_execution_records_csv(
                (std::filesystem::path(sched_opts.results_dir) / "execution_records.csv").string(),
                report);
            write_execution_report_json(
                (std::filesystem::path(sched_opts.results_dir) / "execution_report.json").string(),
                report);
        }
        return report;
    }

    // Load baselines & compatibility records when needed
    std::vector<SoloBaselineEntry> active_baselines = baselines;
    if (active_baselines.empty() && !sched_opts.profiling_csv_path.empty() &&
        std::filesystem::exists(sched_opts.profiling_csv_path)) {
        active_baselines =
            PairwiseAnalyzer::load_solo_baselines_csv(sched_opts.profiling_csv_path);
    }
    std::vector<PairwiseExperimentRecord> active_compat = compatibility_records;
    if (options.strategy == SchedulingStrategy::Heuristic && active_compat.empty() &&
        !sched_opts.compatibility_csv_path.empty() &&
        std::filesystem::exists(sched_opts.compatibility_csv_path)) {
        active_compat =
            PairwiseAnalyzer::load_compatibility_matrix_csv(sched_opts.compatibility_csv_path);
    }

    // 2. Planning stage (strictly delegated to selected scheduler policy, never overridden)
    std::vector<std::vector<std::size_t>> planned_groups;
    const auto plan_start = std::chrono::steady_clock::now();
    try {
        if (options.strategy == SchedulingStrategy::Sequential) {
            for (std::size_t i = 0; i < n; ++i) {
                planned_groups.push_back({i});
                SchedulingDecisionRecord d;
                d.step_index = static_cast<int>(i);
                d.action = "SEQUENTIAL";
                d.workload_a_id = configs[i].workload_id;
                d.required_vram_bytes = instances[i]->estimated_vram_bytes();
                d.reason = "SequentialScheduler policy";
                report.decisions.push_back(std::move(d));
            }
        } else if (options.strategy == SchedulingStrategy::Concurrent) {
            std::vector<std::size_t> all_indices(n);
            std::iota(all_indices.begin(), all_indices.end(), 0);
            planned_groups.push_back(std::move(all_indices));
            SchedulingDecisionRecord d;
            d.step_index = 0;
            d.action = "UNCONTROLLED_CONCURRENT";
            d.workload_a_id = configs.front().workload_id;
            d.workload_b_id = (n > 1) ? configs.back().workload_id : "";
            d.reason = "ConcurrentScheduler uncontrolled multi-stream policy";
            report.decisions.push_back(std::move(d));
        } else {
            std::size_t free_vram = 0;
            std::size_t total_vram = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
            const std::size_t planning_vram =
                (options.simulated_free_vram_override_bytes > 0)
                    ? options.simulated_free_vram_override_bytes
                    : free_vram;

            HeuristicScheduler planner(
                options.heuristic_policy, active_baselines, active_compat,
                options.simulated_free_vram_override_bytes);
            report.decisions = planner.plan_decisions(configs, planning_vram, planned_groups);
        }
    } catch (const std::exception& ex) {
        const auto plan_end = std::chrono::steady_clock::now();
        report.scheduling_overhead_ms = elapsed_ms(plan_start, plan_end);
        for (auto& rec : report.records) {
            rec.status = ExecutionStatus::Failed;
            rec.failed_stage = ExecutionStage::Planning;
            rec.error_message = ex.what();
        }
        report.all_succeeded = false;
        report.all_validated = false;
        report.error_summary = std::string("Scheduling planning failed: ") + ex.what();
        if (options.export_reports && !sched_opts.results_dir.empty()) {
            std::filesystem::create_directories(sched_opts.results_dir);
            write_execution_records_csv(
                (std::filesystem::path(sched_opts.results_dir) / "execution_records.csv").string(),
                report);
            write_execution_report_json(
                (std::filesystem::path(sched_opts.results_dir) / "execution_report.json").string(),
                report);
        }
        return report;
    }
    const auto plan_end = std::chrono::steady_clock::now();
    report.scheduling_overhead_ms = elapsed_ms(plan_start, plan_end);

    // 3. Stream Pool Setup + Telemetry Setup (measure execution overhead explicitly)
    const auto setup_start = std::chrono::steady_clock::now();
    std::size_t max_group_size = 1;
    for (const auto& grp : planned_groups) {
        max_group_size = (std::max)(max_group_size, grp.size());
    }

    CudaStreamPool stream_pool;
    try {
        stream_pool.resize(max_group_size, sched_opts.device_index);
    } catch (const std::exception& ex) {
        for (auto& rec : report.records) {
            rec.status = ExecutionStatus::Failed;
            rec.failed_stage = ExecutionStage::StreamSetup;
            rec.error_message = ex.what();
        }
        report.all_succeeded = false;
        report.error_summary = std::string("CUDA stream setup failed: ") + ex.what();
        if (options.export_reports && !sched_opts.results_dir.empty()) {
            std::filesystem::create_directories(sched_opts.results_dir);
            write_execution_records_csv(
                (std::filesystem::path(sched_opts.results_dir) / "execution_records.csv").string(),
                report);
            write_execution_report_json(
                (std::filesystem::path(sched_opts.results_dir) / "execution_report.json").string(),
                report);
        }
        return report;
    }

    const auto setup_end = std::chrono::steady_clock::now();
    double exec_overhead_ms = elapsed_ms(setup_start, setup_end);
    double telemetry_overhead_ms = 0.0;

    std::unique_ptr<GpuMonitor> monitor;
    std::unique_ptr<GpuTelemetrySession> telemetry;
    if (options.enable_telemetry) {
        const auto tel_start = std::chrono::steady_clock::now();
        monitor = std::make_unique<GpuMonitor>(sched_opts.device_index);
        monitor->initialize();
        telemetry = std::make_unique<GpuTelemetrySession>(
            *monitor, report.run_id, scheduling_strategy_to_string(options.strategy),
            sched_opts.sampling_interval_ms);
        telemetry->start();
        const auto tel_end = std::chrono::steady_clock::now();
        telemetry_overhead_ms += elapsed_ms(tel_start, tel_end);
    }

    double total_kernel_ms = 0.0;
    double total_host_ms = report.scheduling_overhead_ms;
    double sum_k_var = 0.0;
    double sum_h_var = 0.0;
    bool all_succeeded = true;
    bool all_validated = true;

    // 4. Execute each planned group through the 8-stage managed lifecycle
    for (const auto& grp : planned_groups) {
        const std::size_t m = grp.size();
        std::vector<IWorkload*> grp_ptrs(m);
        std::size_t grp_vram_required = 0;
        for (std::size_t k = 0; k < m; ++k) {
            const std::size_t idx = grp[k];
            grp_ptrs[k] = instances[idx].get();
            grp_vram_required += instances[idx]->estimated_vram_bytes();
            report.records[idx].stream_index = static_cast<int>(k);
            report.records[idx].cuda_stream_id =
                "stream_" + std::to_string(k) + " (" + stream_pool.at(k).id_string() + ")";
        }

        ExecutionStage current_stage = ExecutionStage::Allocation;
        std::size_t active_idx_for_error = grp[0];
        bool group_failed = false;

        try {
            // Pre-allocation device VRAM check
            std::size_t free_vram = 0;
            std::size_t total_vram = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
            if (options.simulated_free_vram_override_bytes > 0) {
                free_vram = (std::min)(free_vram, options.simulated_free_vram_override_bytes);
            }
            if (grp_vram_required > free_vram) {
                std::ostringstream oss;
                oss << "Insufficient GPU VRAM for group allocation: required "
                    << grp_vram_required << " bytes, available " << free_vram << " bytes.";
                throw std::runtime_error(oss.str());
            }

            std::size_t grp_peak_vram =
                (total_vram >= free_vram) ? ((total_vram - free_vram) + grp_vram_required)
                                          : grp_vram_required;

            // Warm-up iterations
            for (int w = 0; w < sched_opts.warmup_runs; ++w) {
                ScopedWorkloadCleanup cleanup(grp_ptrs);
                current_stage = ExecutionStage::Allocation;
                for (std::size_t k = 0; k < m; ++k) {
                    active_idx_for_error = grp[k];
                    grp_ptrs[k]->allocate_device();
                }
                if (w == sched_opts.warmup_runs - 1) {
                    std::size_t live_free = 0;
                    std::size_t live_total = 0;
                    if (cudaMemGetInfo(&live_free, &live_total) == cudaSuccess &&
                        live_total >= live_free) {
                        grp_peak_vram = (std::max)(grp_peak_vram, live_total - live_free);
                    }
                }
                for (std::size_t k = 0; k < m; ++k) {
                    active_idx_for_error = grp[k];
                    current_stage = ExecutionStage::H2D;
                    grp_ptrs[k]->copy_h2d(stream_pool.at(k).get());
                    current_stage = ExecutionStage::KernelExecution;
                    grp_ptrs[k]->launch_kernel(stream_pool.at(k).get());
                    CUDA_CHECK_LAST_KERNEL();
                    current_stage = ExecutionStage::D2H;
                    grp_ptrs[k]->copy_d2h(stream_pool.at(k).get());
                }
                current_stage = ExecutionStage::Synchronization;
                for (std::size_t k = 0; k < m; ++k) {
                    active_idx_for_error = grp[k];
                    stream_pool.at(k).synchronize();
                }
                current_stage = ExecutionStage::Cleanup;
                cleanup.release_now();
            }

            // Prepare CUDA Events (outside timed cycles)
            CudaEventHandle common_k_start;
            CudaEventHandle common_k_stop;
            CudaEventHandle common_e2e_start;
            common_k_start.create();
            common_k_stop.create();
            common_e2e_start.create();

            std::vector<CudaEventHandle> h2d_start(m);
            std::vector<CudaEventHandle> h2d_stop(m);
            std::vector<CudaEventHandle> k_start(m);
            std::vector<CudaEventHandle> k_stop(m);
            std::vector<CudaEventHandle> d2h_start(m);
            std::vector<CudaEventHandle> d2h_stop(m);
            for (std::size_t k = 0; k < m; ++k) {
                h2d_start[k].create();
                h2d_stop[k].create();
                k_start[k].create();
                k_stop[k].create();
                d2h_start[k].create();
                d2h_stop[k].create();
            }

            std::vector<double> grp_k_makespan_samples;
            std::vector<double> grp_h_makespan_samples;
            std::vector<double> overlap_samples;
            std::vector<std::vector<double>> per_alloc(m);
            std::vector<std::vector<double>> per_h2d(m);
            std::vector<std::vector<double>> per_k(m);
            std::vector<std::vector<double>> per_d2h(m);
            std::vector<std::vector<double>> per_free(m);
            std::vector<std::vector<double>> per_host_total(m);

            for (int rep = 0; rep < sched_opts.repetitions; ++rep) {
                std::vector<std::size_t> order(m);
                std::iota(order.begin(), order.end(), 0);
                if (m > 1 && sched_opts.alternate_submission_order && (rep % 2 == 1)) {
                    std::reverse(order.begin(), order.end());
                }

                // A. If concurrent group (m >= 2), run isolated kernel-timeline pass for overlap + pure shared kernel time
                if (m > 1) {
                    ScopedWorkloadCleanup cleanup(grp_ptrs);
                    current_stage = ExecutionStage::Allocation;
                    for (std::size_t k : order) {
                        active_idx_for_error = grp[k];
                        grp_ptrs[k]->allocate_device();
                    }
                    current_stage = ExecutionStage::H2D;
                    for (std::size_t k : order) {
                        active_idx_for_error = grp[k];
                        grp_ptrs[k]->copy_h2d(stream_pool.at(k).get());
                    }
                    current_stage = ExecutionStage::Synchronization;
                    for (std::size_t k = 0; k < m; ++k) {
                        active_idx_for_error = grp[k];
                        stream_pool.at(k).synchronize();
                    }

                    current_stage = ExecutionStage::KernelExecution;
                    CUDA_CHECK(cudaEventRecord(common_k_start.get(), 0));
                    for (std::size_t k : order) {
                        active_idx_for_error = grp[k];
                        CUDA_CHECK(cudaStreamWaitEvent(
                            stream_pool.at(k).get(), common_k_start.get(), 0));
                        CUDA_CHECK(cudaEventRecord(k_start[k].get(), stream_pool.at(k).get()));
                        grp_ptrs[k]->launch_kernel(stream_pool.at(k).get());
                        CUDA_CHECK_LAST_KERNEL();
                        CUDA_CHECK(cudaEventRecord(k_stop[k].get(), stream_pool.at(k).get()));
                        CUDA_CHECK(cudaStreamWaitEvent(0, k_stop[k].get(), 0));
                    }
                    CUDA_CHECK(cudaEventRecord(common_k_stop.get(), 0));
                    current_stage = ExecutionStage::Synchronization;
                    CUDA_CHECK(cudaEventSynchronize(common_k_stop.get()));

                    float k_mk = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&k_mk, common_k_start.get(), common_k_stop.get()));
                    grp_k_makespan_samples.push_back(static_cast<double>(k_mk));

                    std::vector<double> s_off(m, 0.0);
                    std::vector<double> e_off(m, 0.0);
                    for (std::size_t k = 0; k < m; ++k) {
                        float sm = 0.0f;
                        float em = 0.0f;
                        float dm = 0.0f;
                        CUDA_CHECK(cudaEventElapsedTime(&sm, common_k_start.get(), k_start[k].get()));
                        CUDA_CHECK(cudaEventElapsedTime(&em, common_k_start.get(), k_stop[k].get()));
                        CUDA_CHECK(cudaEventElapsedTime(&dm, k_start[k].get(), k_stop[k].get()));
                        s_off[k] = static_cast<double>(sm);
                        e_off[k] = static_cast<double>(em);
                        per_k[k].push_back(static_cast<double>(dm));
                    }

                    double max_ov = 0.0;
                    for (std::size_t a = 0; a < m; ++a) {
                        for (std::size_t b = a + 1; b < m; ++b) {
                            const double ov0 = (std::max)(s_off[a], s_off[b]);
                            const double ov1 = (std::min)(e_off[a], e_off[b]);
                            if (ov1 > ov0) {
                                max_ov = (std::max)(max_ov, ov1 - ov0);
                            }
                        }
                    }
                    overlap_samples.push_back(max_ov);

                    current_stage = ExecutionStage::D2H;
                    for (std::size_t k : order) {
                        active_idx_for_error = grp[k];
                        grp_ptrs[k]->copy_d2h(stream_pool.at(k).get());
                    }
                    current_stage = ExecutionStage::Synchronization;
                    for (std::size_t k = 0; k < m; ++k) {
                        active_idx_for_error = grp[k];
                        stream_pool.at(k).synchronize();
                    }
                    current_stage = ExecutionStage::Cleanup;
                    cleanup.release_now();
                }

                // B. Full end-to-end stream execution cycle (alloc -> H2D -> kernel -> D2H -> sync -> free)
                {
                    ScopedWorkloadCleanup cleanup(grp_ptrs);
                    std::vector<double> rep_alloc(m, 0.0);
                    std::vector<double> rep_free(m, 0.0);

                    const auto host_begin = std::chrono::steady_clock::now();
                    current_stage = ExecutionStage::Allocation;
                    for (std::size_t k : order) {
                        active_idx_for_error = grp[k];
                        const auto a0 = std::chrono::steady_clock::now();
                        grp_ptrs[k]->allocate_device();
                        const auto a1 = std::chrono::steady_clock::now();
                        rep_alloc[k] = elapsed_ms(a0, a1);
                    }

                    const auto submit_begin = std::chrono::steady_clock::now();
                    if (m > 1) {
                        CUDA_CHECK(cudaEventRecord(common_e2e_start.get(), 0));
                    }
                    for (std::size_t k : order) {
                        active_idx_for_error = grp[k];
                        cudaStream_t st = stream_pool.at(k).get();
                        if (m > 1) {
                            CUDA_CHECK(cudaStreamWaitEvent(st, common_e2e_start.get(), 0));
                        }
                        current_stage = ExecutionStage::H2D;
                        CUDA_CHECK(cudaEventRecord(h2d_start[k].get(), st));
                        grp_ptrs[k]->copy_h2d(st);
                        CUDA_CHECK(cudaEventRecord(h2d_stop[k].get(), st));

                        current_stage = ExecutionStage::KernelExecution;
                        CUDA_CHECK(cudaEventRecord(k_start[k].get(), st));
                        grp_ptrs[k]->launch_kernel(st);
                        CUDA_CHECK_LAST_KERNEL();
                        CUDA_CHECK(cudaEventRecord(k_stop[k].get(), st));

                        current_stage = ExecutionStage::D2H;
                        CUDA_CHECK(cudaEventRecord(d2h_start[k].get(), st));
                        grp_ptrs[k]->copy_d2h(st);
                        CUDA_CHECK(cudaEventRecord(d2h_stop[k].get(), st));
                    }

                    current_stage = ExecutionStage::Synchronization;
                    std::vector<bool> done(m, false);
                    std::vector<std::chrono::steady_clock::time_point> done_tp(m);
                    std::size_t remaining = m;
                    while (remaining > 0) {
                        for (std::size_t k = 0; k < m; ++k) {
                            if (done[k]) {
                                continue;
                            }
                            active_idx_for_error = grp[k];
                            const cudaError_t q = cudaEventQuery(d2h_stop[k].get());
                            if (q == cudaSuccess) {
                                done[k] = true;
                                done_tp[k] = std::chrono::steady_clock::now();
                                --remaining;
                            } else if (q != cudaErrorNotReady) {
                                CUDA_CHECK(q);
                            }
                        }
                        if (remaining > 0) {
                            std::this_thread::yield();
                        }
                    }

                    current_stage = ExecutionStage::Cleanup;
                    for (std::size_t k : order) {
                        active_idx_for_error = grp[k];
                        const auto f0 = std::chrono::steady_clock::now();
                        grp_ptrs[k]->release_device();
                        const auto f1 = std::chrono::steady_clock::now();
                        rep_free[k] = elapsed_ms(f0, f1);
                    }
                    cleanup.active = false;
                    const auto host_end = std::chrono::steady_clock::now();

                    grp_h_makespan_samples.push_back(elapsed_ms(host_begin, host_end));
                    for (std::size_t k = 0; k < m; ++k) {
                        float h2d_ms = 0.0f;
                        float k_ms = 0.0f;
                        float d2h_ms = 0.0f;
                        CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start[k].get(), h2d_stop[k].get()));
                        CUDA_CHECK(cudaEventElapsedTime(&k_ms, k_start[k].get(), k_stop[k].get()));
                        CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start[k].get(), d2h_stop[k].get()));

                        per_alloc[k].push_back(rep_alloc[k]);
                        per_h2d[k].push_back(static_cast<double>(h2d_ms));
                        if (m == 1) {
                            per_k[k].push_back(static_cast<double>(k_ms));
                        }
                        per_d2h[k].push_back(static_cast<double>(d2h_ms));
                        per_free[k].push_back(rep_free[k]);
                        per_host_total[k].push_back(
                            rep_alloc[k] + elapsed_ms(submit_begin, done_tp[k]) + rep_free[k]);
                    }
                    if (m == 1) {
                        grp_k_makespan_samples.push_back(per_k[0].back());
                    }
                }
            }

            const double grp_k_mean = mean_of(grp_k_makespan_samples);
            const double grp_k_std = sample_stddev(grp_k_makespan_samples, grp_k_mean);
            const double grp_h_mean = mean_of(grp_h_makespan_samples);
            const double grp_h_std = sample_stddev(grp_h_makespan_samples, grp_h_mean);

            total_kernel_ms += grp_k_mean;
            total_host_ms += grp_h_mean;
            sum_k_var += grp_k_std * grp_k_std;
            sum_h_var += grp_h_std * grp_h_std;
            report.device_peak_vram_used_bytes =
                (std::max)(report.device_peak_vram_used_bytes, grp_peak_vram);
            if (m > 1 && mean_of(overlap_samples) > 0.001) {
                report.hardware_overlap_observed = true;
            }

            // Validation stage
            current_stage = ExecutionStage::Validation;
            for (std::size_t k = 0; k < m; ++k) {
                const std::size_t idx = grp[k];
                active_idx_for_error = idx;
                auto& rec = report.records[idx];
                rec.alloc_time_ms = mean_of(per_alloc[k]);
                rec.h2d_time_ms = mean_of(per_h2d[k]);
                rec.kernel_time_ms = mean_of(per_k[k]);
                rec.d2h_time_ms = mean_of(per_d2h[k]);
                rec.free_time_ms = mean_of(per_free[k]);
                rec.host_total_time_ms = mean_of(per_host_total[k]);
                rec.device_peak_vram_used_bytes = grp_peak_vram;

                const SoloBaselineEntry* base =
                    lookup_baseline(active_baselines, configs[idx], rec.dimensions);
                rec.solo_kernel_ms = (base != nullptr && base->solo_kernel_ms > 0.0)
                                         ? base->solo_kernel_ms
                                         : rec.kernel_time_ms;
                rec.solo_e2e_ms = (base != nullptr && base->solo_e2e_ms > 0.0)
                                      ? base->solo_e2e_ms
                                      : rec.host_total_time_ms;
                rec.kernel_slowdown =
                    (rec.solo_kernel_ms > 0.0) ? (rec.kernel_time_ms / rec.solo_kernel_ms) : 1.0;
                rec.e2e_slowdown =
                    (rec.solo_e2e_ms > 0.0) ? (rec.host_total_time_ms / rec.solo_e2e_ms) : 1.0;

                if (sched_opts.validate) {
                    const ValidationMetrics vm = grp_ptrs[k]->validate_against_cpu();
                    rec.validated = true;
                    rec.validation_passed = vm.passed;
                    rec.max_abs_error = vm.max_abs_error;
                    if (!vm.passed) {
                        rec.status = ExecutionStatus::Failed;
                        rec.failed_stage = ExecutionStage::Validation;
                        std::ostringstream oss;
                        oss << "CPU reference validation failed (max_abs_error="
                            << std::scientific << std::setprecision(3) << vm.max_abs_error << ")";
                        rec.error_message = oss.str();
                        all_succeeded = false;
                        all_validated = false;
                        if (report.error_summary.empty()) {
                            report.error_summary =
                                "Validation failed for '" + rec.workload_id + "'";
                        }
                    } else {
                        rec.status = ExecutionStatus::Succeeded;
                        rec.last_stage = ExecutionStage::Completed;
                    }
                } else {
                    rec.validated = false;
                    rec.validation_passed = false;
                    rec.status = ExecutionStatus::Succeeded;
                    rec.last_stage = ExecutionStage::Completed;
                }
                if (rec.status == ExecutionStatus::Succeeded && !configs[idx].output_bin_path.empty()) {
                    if (!grp_ptrs[k]->export_output_binary(configs[idx].output_bin_path)) {
                        rec.status = ExecutionStatus::Failed;
                        rec.failed_stage = ExecutionStage::Validation;
                        rec.error_message =
                            "Failed to export output binary: " + configs[idx].output_bin_path;
                        all_succeeded = false;
                        if (report.error_summary.empty()) {
                            report.error_summary = rec.error_message;
                        }
                    }
                }
            }

            // Update decision actuals if heuristic
            for (auto& d : report.decisions) {
                if (m == 1 && d.action == "SEQUENTIAL" &&
                    d.workload_a_id == configs[grp[0]].workload_id) {
                    const bool use_e2e =
                        (options.heuristic_policy.metric_target == OptimizationMetric::EndToEndTime);
                    d.actual_makespan_ms =
                        use_e2e ? report.records[grp[0]].host_total_time_ms
                                : report.records[grp[0]].kernel_time_ms;
                    d.actual_slowdown_a =
                        use_e2e ? report.records[grp[0]].e2e_slowdown
                                : report.records[grp[0]].kernel_slowdown;
                } else if (m == 2 && d.action == "CO_LOCATE" &&
                           d.workload_a_id == configs[grp[0]].workload_id &&
                           d.workload_b_id == configs[grp[1]].workload_id) {
                    const bool use_e2e =
                        (options.heuristic_policy.metric_target == OptimizationMetric::EndToEndTime);
                    d.actual_makespan_ms = use_e2e ? grp_h_mean : grp_k_mean;
                    d.actual_slowdown_a =
                        use_e2e ? report.records[grp[0]].e2e_slowdown
                                : report.records[grp[0]].kernel_slowdown;
                    d.actual_slowdown_b =
                        use_e2e ? report.records[grp[1]].e2e_slowdown
                                : report.records[grp[1]].kernel_slowdown;
                }
            }
        } catch (const std::exception& ex) {
            group_failed = true;
            all_succeeded = false;
            all_validated = false;
            // Ensure device cleanup for all workloads in the failed group
            for (auto* w : grp_ptrs) {
                if (w != nullptr) {
                    w->release_device();
                }
            }
            for (std::size_t idx : grp) {
                auto& rec = report.records[idx];
                rec.status = ExecutionStatus::Failed;
                rec.failed_stage = current_stage;
                if (idx == active_idx_for_error) {
                    rec.error_message = ex.what();
                } else {
                    rec.error_message = "Aborted due to co-located group failure on '" +
                                        configs[active_idx_for_error].workload_id +
                                        "': " + ex.what();
                }
            }
            if (report.error_summary.empty()) {
                report.error_summary = "Execution failed for '" +
                                       configs[active_idx_for_error].workload_id + "' at stage " +
                                       execution_stage_to_string(current_stage) + ": " + ex.what();
            }
        }

        if (group_failed) {
            // Clear any sticky CUDA runtime error state before tearing down streams
            cudaGetLastError();
        }
    }

    if (options.enable_telemetry && telemetry != nullptr) {
        const auto tel_stop_start = std::chrono::steady_clock::now();
        telemetry->stop();
        report.telemetry = telemetry->summarize();
        report.telemetry_samples = telemetry->samples();
        telemetry.reset();
        monitor.reset();
        const auto tel_stop_end = std::chrono::steady_clock::now();
        telemetry_overhead_ms += elapsed_ms(tel_stop_start, tel_stop_end);
    }

    const auto teardown_start = std::chrono::steady_clock::now();
    stream_pool.release_all();
    const auto teardown_end = std::chrono::steady_clock::now();
    exec_overhead_ms += elapsed_ms(teardown_start, teardown_end);

    report.execution_overhead_ms = exec_overhead_ms;
    report.telemetry_overhead_ms = telemetry_overhead_ms;
    report.all_succeeded = all_succeeded;
    report.all_validated = all_validated;
    report.total_kernel_makespan_ms = total_kernel_ms;
    report.total_kernel_makespan_stddev_ms = std::sqrt(sum_k_var);
    report.total_host_makespan_ms = total_host_ms + exec_overhead_ms + telemetry_overhead_ms;
    report.total_host_makespan_stddev_ms = std::sqrt(sum_h_var);

    if (report.all_succeeded) {
        report.kernel_throughput_wps =
            (report.total_kernel_makespan_ms > 0.0)
                ? (static_cast<double>(n) / (report.total_kernel_makespan_ms * 1e-3))
                : 0.0;
        report.host_throughput_wps =
            (report.total_host_makespan_ms > 0.0)
                ? (static_cast<double>(n) / (report.total_host_makespan_ms * 1e-3))
                : 0.0;
    }

    double sum_k_slow = 0.0;
    double max_k_slow = 0.0;
    for (const auto& rec : report.records) {
        sum_k_slow += rec.kernel_slowdown;
        max_k_slow = (std::max)(max_k_slow, rec.kernel_slowdown);
    }
    report.avg_kernel_slowdown = sum_k_slow / static_cast<double>(n);
    report.max_kernel_slowdown = max_k_slow;

    if (options.export_reports && !sched_opts.results_dir.empty()) {
        std::filesystem::create_directories(sched_opts.results_dir);
        write_execution_records_csv(
            (std::filesystem::path(sched_opts.results_dir) / "execution_records.csv").string(),
            report);
        write_execution_report_json(
            (std::filesystem::path(sched_opts.results_dir) / "execution_report.json").string(),
            report);
        if (options.enable_telemetry && !report.telemetry_samples.empty()) {
            WorkloadProfiler::write_telemetry_csv(
                (std::filesystem::path(sched_opts.results_dir) / "execution_telemetry.csv").string(),
                report.telemetry_samples);
        }
    }

    return report;
}

void ExecutionManager::write_execution_records_csv(
    const std::string& csv_path,
    const ExecutionBatchReport& report) {
    std::ofstream out(csv_path, std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open execution records CSV: " + csv_path);
    }

    out << "run_id,workload_id,workload_type,dimensions,scheduler,status,last_stage,failed_stage,"
        << "stream_index,cuda_stream_id,alloc_ms,h2d_ms,kernel_ms,d2h_ms,free_ms,host_total_ms,"
        << "solo_kernel_ms,kernel_slowdown,solo_e2e_ms,e2e_slowdown,"
        << "workload_vram_bytes,device_peak_vram_used_bytes,validated,validation_passed,"
        << "max_abs_error,error_message\n";

    for (const auto& r : report.records) {
        out << csv_escape(r.run_id) << ","
            << csv_escape(r.workload_id) << ","
            << csv_escape(workload_type_to_string(r.workload_type)) << ","
            << csv_escape(r.dimensions) << ","
            << csv_escape(r.scheduler_name) << ","
            << csv_escape(execution_status_to_string(r.status)) << ","
            << csv_escape(execution_stage_to_string(r.last_stage)) << ","
            << csv_escape(execution_stage_to_string(r.failed_stage)) << ","
            << r.stream_index << ","
            << csv_escape(r.cuda_stream_id) << ","
            << std::fixed << std::setprecision(6)
            << r.alloc_time_ms << ","
            << r.h2d_time_ms << ","
            << r.kernel_time_ms << ","
            << r.d2h_time_ms << ","
            << r.free_time_ms << ","
            << r.host_total_time_ms << ","
            << r.solo_kernel_ms << ","
            << std::setprecision(4) << r.kernel_slowdown << ","
            << std::setprecision(6) << r.solo_e2e_ms << ","
            << std::setprecision(4) << r.e2e_slowdown << ","
            << r.workload_vram_bytes << ","
            << r.device_peak_vram_used_bytes << ","
            << (r.validated ? 1 : 0) << ","
            << (r.validation_passed ? 1 : 0) << ","
            << std::scientific << std::setprecision(3) << r.max_abs_error << ","
            << csv_escape(r.error_message) << "\n";
    }
}

void ExecutionManager::write_execution_report_json(
    const std::string& json_path,
    const ExecutionBatchReport& report) {
    std::ofstream out(json_path, std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open execution report JSON: " + json_path);
    }

    out << "{\n"
        << "  \"run_id\": \"" << json_escape(report.run_id) << "\",\n"
        << "  \"scheduler_name\": \"" << json_escape(report.scheduler_name) << "\",\n"
        << "  \"strategy\": \"" << json_escape(scheduling_strategy_to_string(report.strategy)) << "\",\n"
        << "  \"all_succeeded\": " << (report.all_succeeded ? "true" : "false") << ",\n"
        << "  \"all_validated\": " << (report.all_validated ? "true" : "false") << ",\n"
        << "  \"hardware_overlap_observed\": " << (report.hardware_overlap_observed ? "true" : "false") << ",\n"
        << "  \"error_summary\": \"" << json_escape(report.error_summary) << "\",\n"
        << std::fixed << std::setprecision(6)
        << "  \"scheduling_overhead_ms\": " << report.scheduling_overhead_ms << ",\n"
        << "  \"execution_overhead_ms\": " << report.execution_overhead_ms << ",\n"
        << "  \"telemetry_overhead_ms\": " << report.telemetry_overhead_ms << ",\n"
        << "  \"total_kernel_makespan_ms\": " << report.total_kernel_makespan_ms << ",\n"
        << "  \"total_kernel_makespan_stddev_ms\": " << report.total_kernel_makespan_stddev_ms << ",\n"
        << "  \"total_host_makespan_ms\": " << report.total_host_makespan_ms << ",\n"
        << "  \"total_host_makespan_stddev_ms\": " << report.total_host_makespan_stddev_ms << ",\n"
        << std::setprecision(3)
        << "  \"kernel_throughput_wps\": " << report.kernel_throughput_wps << ",\n"
        << "  \"host_throughput_wps\": " << report.host_throughput_wps << ",\n"
        << std::setprecision(4)
        << "  \"avg_kernel_slowdown\": " << report.avg_kernel_slowdown << ",\n"
        << "  \"max_kernel_slowdown\": " << report.max_kernel_slowdown << ",\n"
        << "  \"device_peak_vram_used_bytes\": " << report.device_peak_vram_used_bytes << ",\n"
        << "  \"decisions\": [\n";

    for (std::size_t i = 0; i < report.decisions.size(); ++i) {
        const auto& d = report.decisions[i];
        out << "    {\n"
            << "      \"step_index\": " << d.step_index << ",\n"
            << "      \"action\": \"" << json_escape(d.action) << "\",\n"
            << "      \"workload_a_id\": \"" << json_escape(d.workload_a_id) << "\",\n"
            << "      \"workload_b_id\": \"" << json_escape(d.workload_b_id) << "\",\n"
            << std::fixed << std::setprecision(6)
            << "      \"predicted_conc_ms\": " << d.predicted_conc_ms << ",\n"
            << "      \"actual_makespan_ms\": " << d.actual_makespan_ms << ",\n"
            << "      \"reason\": \"" << json_escape(d.reason) << "\"\n"
            << "    }" << (i + 1 < report.decisions.size() ? "," : "") << "\n";
    }

    out << "  ],\n"
        << "  \"records\": [\n";

    for (std::size_t i = 0; i < report.records.size(); ++i) {
        const auto& r = report.records[i];
        out << "    {\n"
            << "      \"run_id\": \"" << json_escape(r.run_id) << "\",\n"
            << "      \"workload_id\": \"" << json_escape(r.workload_id) << "\",\n"
            << "      \"workload_type\": \"" << json_escape(workload_type_to_string(r.workload_type)) << "\",\n"
            << "      \"dimensions\": \"" << json_escape(r.dimensions) << "\",\n"
            << "      \"scheduler\": \"" << json_escape(r.scheduler_name) << "\",\n"
            << "      \"status\": \"" << json_escape(execution_status_to_string(r.status)) << "\",\n"
            << "      \"last_stage\": \"" << json_escape(execution_stage_to_string(r.last_stage)) << "\",\n"
            << "      \"failed_stage\": \"" << json_escape(execution_stage_to_string(r.failed_stage)) << "\",\n"
            << "      \"stream_index\": " << r.stream_index << ",\n"
            << "      \"cuda_stream_id\": \"" << json_escape(r.cuda_stream_id) << "\",\n"
            << std::fixed << std::setprecision(6)
            << "      \"alloc_time_ms\": " << r.alloc_time_ms << ",\n"
            << "      \"h2d_time_ms\": " << r.h2d_time_ms << ",\n"
            << "      \"kernel_time_ms\": " << r.kernel_time_ms << ",\n"
            << "      \"d2h_time_ms\": " << r.d2h_time_ms << ",\n"
            << "      \"free_time_ms\": " << r.free_time_ms << ",\n"
            << "      \"host_total_time_ms\": " << r.host_total_time_ms << ",\n"
            << std::setprecision(4)
            << "      \"kernel_slowdown\": " << r.kernel_slowdown << ",\n"
            << "      \"e2e_slowdown\": " << r.e2e_slowdown << ",\n"
            << "      \"workload_vram_bytes\": " << r.workload_vram_bytes << ",\n"
            << "      \"device_peak_vram_used_bytes\": " << r.device_peak_vram_used_bytes << ",\n"
            << "      \"validated\": " << (r.validated ? "true" : "false") << ",\n"
            << "      \"validation_passed\": " << (r.validation_passed ? "true" : "false") << ",\n"
            << std::scientific << std::setprecision(3)
            << "      \"max_abs_error\": " << r.max_abs_error << ",\n"
            << "      \"error_message\": \"" << json_escape(r.error_message) << "\"\n"
            << "    }" << (i + 1 < report.records.size() ? "," : "") << "\n";
    }

    out << "  ]\n"
        << "}\n";
}

}  // namespace gpu_mgr
