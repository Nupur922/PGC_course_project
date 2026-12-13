#include "profiler.h"
#include "workload_base.h"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gpu_mgr {

namespace {

std::string trim_copy(const std::string& s) {
    std::size_t begin = 0;
    while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin])) != 0) {
        ++begin;
    }
    std::size_t end = s.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1])) != 0) {
        --end;
    }
    return s.substr(begin, end - begin);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string current;
    bool in_quotes = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (ch == '"') {
            in_quotes = !in_quotes;
        } else if (ch == ',' && !in_quotes) {
            fields.push_back(trim_copy(current));
            current.clear();
        } else {
            current.push_back(ch);
        }
    }
    fields.push_back(trim_copy(current));
    return fields;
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

double bytes_to_mb(std::size_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

std::size_t checked_mul_dims(int a, int b, const std::string& label) {
    if (a <= 0 || b <= 0) {
        throw std::invalid_argument(label + " dimensions must all be > 0.");
    }
    const std::size_t ua = static_cast<std::size_t>(a);
    const std::size_t ub = static_cast<std::size_t>(b);
    if (ua > (std::numeric_limits<std::size_t>::max)() / ub) {
        throw std::overflow_error(label + " element count overflow.");
    }
    return ua * ub;
}

WorkloadProfileConfig parse_base_workload_row(
    const std::vector<std::string>& cols,
    std::size_t line_no,
    const std::string& csv_path,
    std::size_t expected_cols) {
    if (cols.size() != expected_cols) {
        std::ostringstream oss;
        oss << "Invalid column count (" << cols.size() << ", expected " << expected_cols
            << ") at line " << line_no << " of " << csv_path;
        throw std::runtime_error(oss.str());
    }

    WorkloadProfileConfig cfg;
    cfg.workload_id = cols[0];
    cfg.type = parse_workload_type(cols[1]);
    cfg.size_tier = cols[2];
    cfg.m = std::stoi(cols[3]);
    cfg.k = std::stoi(cols[4]);
    cfg.n = std::stoi(cols[5]);
    cfg.height = std::stoi(cols[6]);
    cfg.width = std::stoi(cols[7]);
    cfg.kernel_height = std::stoi(cols[8]);
    cfg.kernel_width = std::stoi(cols[9]);
    cfg.num_elements = static_cast<std::size_t>(std::stoull(cols[10]));
    const int reps = std::stoi(cols[11]);
    if (reps < 1) {
        throw std::invalid_argument("CSV repetitions must be >= 1 for " + cfg.workload_id);
    }
    cfg.repetitions = reps;
    cfg.warmup_runs = 2;
    return cfg;
}

std::string resolve_csv_relative_path(
    const std::filesystem::path& csv_dir,
    const std::string& raw_path) {
    if (raw_path.empty()) {
        return {};
    }
    const std::filesystem::path p(raw_path);
    if (p.is_relative() && !csv_dir.empty() && !std::filesystem::exists(p)) {
        const std::filesystem::path candidate = csv_dir / p;
        if (std::filesystem::exists(candidate)) {
            return candidate.string();
        }
    }
    return raw_path;
}

}  // namespace

std::vector<WorkloadProfileConfig> WorkloadProfiler::load_workload_configs_csv(const std::string& csv_path) {
    std::ifstream in(csv_path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open workload config CSV: " + csv_path);
    }

    std::string header_line;
    while (std::getline(in, header_line)) {
        const std::string trimmed = trim_copy(header_line);
        if (!trimmed.empty() && trimmed[0] != '#') {
            break;
        }
    }
    if (header_line.empty()) {
        throw std::runtime_error("Workload config CSV is empty: " + csv_path);
    }

    const std::vector<std::string> headers = split_csv_line(header_line);
    if (headers.size() < 12 || headers[0] != "workload_id") {
        throw std::runtime_error("Invalid workload config CSV header in: " + csv_path);
    }

    std::vector<WorkloadProfileConfig> configs;
    std::string line;
    std::size_t line_no = 1;
    while (std::getline(in, line)) {
        ++line_no;
        const std::string trimmed = trim_copy(line);
        if (trimmed.empty() || trimmed[0] == '#') {
            continue;
        }
        const std::vector<std::string> cols = split_csv_line(trimmed);
        configs.push_back(parse_base_workload_row(cols, line_no, csv_path, 12));
    }

    if (configs.empty()) {
        throw std::runtime_error("No workload rows found in config CSV: " + csv_path);
    }
    return configs;
}

std::vector<WorkloadProfileConfig> WorkloadProfiler::load_custom_workloads_csv(const std::string& csv_path) {
    std::ifstream in(csv_path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open custom workload CSV: " + csv_path);
    }

    std::string header_line;
    while (std::getline(in, header_line)) {
        const std::string trimmed = trim_copy(header_line);
        if (!trimmed.empty() && trimmed[0] != '#') {
            break;
        }
    }
    if (header_line.empty()) {
        throw std::runtime_error("Custom workload CSV is empty: " + csv_path);
    }

    const std::vector<std::string> headers = split_csv_line(header_line);
    if (headers.size() != 15 || headers[0] != "workload_id" || headers[12] != "input_a_path" ||
        headers[13] != "input_b_path" || headers[14] != "output_bin_path") {
        throw std::runtime_error(
            "Invalid custom workload CSV header (expected 15 columns ending with input_a_path,input_b_path,output_bin_path) in: " +
            csv_path);
    }

    const std::filesystem::path csv_dir = std::filesystem::path(csv_path).parent_path();
    std::vector<WorkloadProfileConfig> configs;
    std::string line;
    std::size_t line_no = 1;
    while (std::getline(in, line)) {
        ++line_no;
        const std::string trimmed = trim_copy(line);
        if (trimmed.empty() || trimmed[0] == '#') {
            continue;
        }
        const std::vector<std::string> cols = split_csv_line(trimmed);
        WorkloadProfileConfig cfg = parse_base_workload_row(cols, line_no, csv_path, 15);
        cfg.input_a_path = resolve_csv_relative_path(csv_dir, cols[12]);
        cfg.input_b_path = resolve_csv_relative_path(csv_dir, cols[13]);
        cfg.output_bin_path = cols[14];
        configs.push_back(std::move(cfg));
    }

    if (configs.empty()) {
        throw std::runtime_error("No workload rows found in custom workload CSV: " + csv_path);
    }
    return configs;
}

std::vector<WorkloadProfileConfig> WorkloadProfiler::default_workload_configs(
    const std::string& size_tier_filter) {
    const std::vector<WorkloadProfileConfig> all = {
        {"matmul_small", WorkloadType::MatrixMultiplication, "small", 256, 256, 256, 0, 0, 0, 0, 0, 2, 10},
        {"matmul_medium", WorkloadType::MatrixMultiplication, "medium", 1024, 1024, 1024, 0, 0, 0, 0, 0, 2, 10},
        {"matmul_large", WorkloadType::MatrixMultiplication, "large", 2048, 2048, 2048, 0, 0, 0, 0, 0, 2, 5},

        {"conv2d_small", WorkloadType::Convolution2D, "small", 0, 0, 0, 256, 256, 3, 3, 0, 2, 10},
        {"conv2d_medium", WorkloadType::Convolution2D, "medium", 0, 0, 0, 1024, 1024, 5, 5, 0, 2, 10},
        {"conv2d_large", WorkloadType::Convolution2D, "large", 0, 0, 0, 2048, 2048, 7, 7, 0, 2, 10},

        {"vecadd_small", WorkloadType::VectorAddition, "small", 0, 0, 0, 0, 0, 0, 0, 262144, 2, 10},
        {"vecadd_medium", WorkloadType::VectorAddition, "medium", 0, 0, 0, 0, 0, 0, 0, 4194304, 2, 10},
        {"vecadd_large", WorkloadType::VectorAddition, "large", 0, 0, 0, 0, 0, 0, 0, 16777216, 2, 10},

        {"reduction_small", WorkloadType::ParallelReduction, "small", 0, 0, 0, 0, 0, 0, 0, 262147, 2, 10},
        {"reduction_medium", WorkloadType::ParallelReduction, "medium", 0, 0, 0, 0, 0, 0, 0, 4194307, 2, 10},
        {"reduction_large", WorkloadType::ParallelReduction, "large", 0, 0, 0, 0, 0, 0, 0, 16777219, 2, 10},
    };

    if (size_tier_filter.empty() || size_tier_filter == "all") {
        return all;
    }

    std::vector<WorkloadProfileConfig> filtered;
    for (const auto& cfg : all) {
        if (cfg.size_tier == size_tier_filter) {
            filtered.push_back(cfg);
        }
    }
    if (filtered.empty()) {
        throw std::invalid_argument("Unknown size tier filter: " + size_tier_filter);
    }
    return filtered;
}

std::unique_ptr<IWorkload> WorkloadProfiler::create_workload(const WorkloadProfileConfig& cfg) {
    switch (cfg.type) {
        case WorkloadType::MatrixMultiplication: {
            MatrixMultiplicationConfig mm_cfg{cfg.m, cfg.k, cfg.n, cfg.workload_id};
            if (!cfg.input_a_path.empty() || !cfg.input_b_path.empty()) {
                if (cfg.input_a_path.empty() || cfg.input_b_path.empty()) {
                    throw std::invalid_argument(
                        "MatrixMultiplication custom config requires both input_a_path and input_b_path.");
                }
                const std::size_t elems_a = checked_mul_dims(cfg.m, cfg.k, "Matrix A");
                const std::size_t elems_b = checked_mul_dims(cfg.k, cfg.n, "Matrix B");
                mm_cfg.external_a =
                    load_float32_binary(cfg.input_a_path, elems_a, cfg.workload_id + " input A");
                mm_cfg.external_b =
                    load_float32_binary(cfg.input_b_path, elems_b, cfg.workload_id + " input B");
            }
            return create_matrix_multiplication_workload(mm_cfg);
        }
        case WorkloadType::Convolution2D: {
            Convolution2DConfig conv_cfg{
                cfg.height, cfg.width, cfg.kernel_height, cfg.kernel_width, cfg.workload_id};
            if (!cfg.input_a_path.empty() || !cfg.input_b_path.empty()) {
                if (cfg.input_a_path.empty() || cfg.input_b_path.empty()) {
                    throw std::invalid_argument(
                        "Convolution2D custom config requires both input_a_path and input_b_path.");
                }
                const std::size_t elems_in = checked_mul_dims(cfg.height, cfg.width, "Conv2D input");
                const std::size_t elems_flt =
                    checked_mul_dims(cfg.kernel_height, cfg.kernel_width, "Conv2D filter");
                conv_cfg.external_input =
                    load_float32_binary(cfg.input_a_path, elems_in, cfg.workload_id + " input image");
                conv_cfg.external_filter =
                    load_float32_binary(cfg.input_b_path, elems_flt, cfg.workload_id + " filter kernel");
            }
            return create_convolution_2d_workload(conv_cfg);
        }
        case WorkloadType::VectorAddition: {
            VectorAdditionConfig vec_cfg{cfg.num_elements, cfg.workload_id};
            if (!cfg.input_a_path.empty() || !cfg.input_b_path.empty()) {
                if (cfg.input_a_path.empty() || cfg.input_b_path.empty()) {
                    throw std::invalid_argument(
                        "VectorAddition custom config requires both input_a_path and input_b_path.");
                }
                vec_cfg.external_a = load_float32_binary(
                    cfg.input_a_path, cfg.num_elements, cfg.workload_id + " vector A");
                vec_cfg.external_b = load_float32_binary(
                    cfg.input_b_path, cfg.num_elements, cfg.workload_id + " vector B");
            }
            return create_vector_addition_workload(vec_cfg);
        }
        case WorkloadType::ParallelReduction: {
            ParallelReductionConfig red_cfg{cfg.num_elements, cfg.workload_id};
            if (!cfg.input_b_path.empty()) {
                throw std::invalid_argument(
                    "ParallelReduction accepts only input_a_path; input_b_path must be empty.");
            }
            if (!cfg.input_a_path.empty()) {
                red_cfg.external_input = load_float32_binary(
                    cfg.input_a_path, cfg.num_elements, cfg.workload_id + " input vector");
            }
            return create_parallel_reduction_workload(red_cfg);
        }
    }
    throw std::invalid_argument("Unsupported workload type.");
}

std::string WorkloadProfiler::classify_workload_candidate(
    const WorkloadProfileRecord& rec,
    std::string& out_evidence) {
    const double ai = rec.arithmetic_intensity_flops_per_byte;
    const auto& kr = rec.execution.kernel_resources;

    std::ostringstream ev;
    ev << std::fixed << std::setprecision(2)
       << "AI=" << ai << " FLOP/B, eff_GFLOPS=" << rec.effective_gflops
       << ", eff_BW=" << rec.effective_dram_bandwidth_gbps << " GB/s"
       << ", regs=" << kr.registers_per_thread
       << ", smem=" << kr.static_shared_mem_bytes << " B"
       << ", theo_occ=" << kr.theoretical_occupancy_pct << "%";
    out_evidence = ev.str();

    if (ai < 1.0) {
        return "memory-bandwidth-intensive candidate";
    }
    if (ai >= 16.0) {
        return "compute-intensive candidate";
    }
    return "mixed compute/memory candidate";
}

WorkloadProfileRecord WorkloadProfiler::profile_single(
    const WorkloadProfileConfig& cfg,
    const GpuMonitor& monitor,
    const ProfilerOptions& options,
    std::vector<GpuTelemetrySample>* out_samples) const {
    if (options.sampling_interval_ms < 1) {
        throw std::invalid_argument("sampling_interval_ms must be >= 1.");
    }

    auto workload = create_workload(cfg);

    WorkloadRunConfig run_cfg;
    run_cfg.device_index = options.device_index;
    run_cfg.warmup_runs = cfg.warmup_runs;
    run_cfg.repetitions = cfg.repetitions;
    run_cfg.validate = options.validate;
    run_cfg.stream = nullptr;

    GpuTelemetrySession telemetry_session(
        monitor, cfg.workload_id, cfg.size_tier, options.sampling_interval_ms);
    telemetry_session.start();

    WorkloadExecutionResult exec_result;
    try {
        exec_result = workload->run_benchmark(run_cfg);
    } catch (...) {
        telemetry_session.stop();
        throw;
    }
    telemetry_session.stop();

    if (out_samples != nullptr) {
        const auto& captured = telemetry_session.samples();
        out_samples->insert(out_samples->end(), captured.begin(), captured.end());
    }

    WorkloadProfileRecord record;
    record.workload_id = cfg.workload_id;
    record.type = cfg.type;
    record.size_tier = cfg.size_tier;
    record.execution = exec_result;
    record.telemetry = telemetry_session.summarize();

    const double flops = exec_result.kernel_resources.estimated_flops;
    const double bytes = exec_result.kernel_resources.estimated_global_bytes;
    const double kernel_ms = exec_result.average_timing.kernel_time_ms;

    record.arithmetic_intensity_flops_per_byte = (bytes > 0.0) ? (flops / bytes) : 0.0;
    if (kernel_ms > 0.0) {
        const double kernel_s = kernel_ms * 1e-3;
        record.effective_gflops = flops / (kernel_s * 1e9);
        record.effective_dram_bandwidth_gbps = bytes / (kernel_s * 1e9);
    }

    record.resource_classification =
        classify_workload_candidate(record, record.classification_evidence);
    return record;
}

std::vector<WorkloadProfileRecord> WorkloadProfiler::profile_suite(
    const std::vector<WorkloadProfileConfig>& configs,
    const ProfilerOptions& options) const {
    if (configs.empty()) {
        throw std::invalid_argument("profile_suite requires at least one workload configuration.");
    }

    GpuMonitor monitor(options.device_index);
    monitor.initialize();

    std::vector<WorkloadProfileRecord> records;
    std::vector<GpuTelemetrySample> all_samples;
    records.reserve(configs.size());

    for (const auto& cfg : configs) {
        records.push_back(profile_single(cfg, monitor, options, &all_samples));
    }

    if (!options.results_dir.empty()) {
        const std::filesystem::path dir(options.results_dir);
        std::filesystem::create_directories(dir);
        write_profiling_csv((dir / "profiling_results.csv").string(), records);
        write_telemetry_csv((dir / "gpu_telemetry.csv").string(), all_samples);
    }

    return records;
}

void WorkloadProfiler::write_profiling_csv(
    const std::string& csv_path,
    const std::vector<WorkloadProfileRecord>& records) {
    std::ofstream out(csv_path, std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open profiling CSV for writing: " + csv_path);
    }

    out << "workload_id,workload_type,size_tier,dimensions,warmup_runs,repetitions,"
        << "alloc_ms,h2d_ms,kernel_avg_ms,kernel_min_ms,kernel_max_ms,kernel_stddev_ms,"
        << "d2h_ms,free_ms,end_to_end_avg_ms,end_to_end_stddev_ms,"
        << "estimated_vram_bytes,peak_vram_used_bytes,registers_per_thread,"
        << "static_shared_mem_bytes,local_mem_per_thread_bytes,block_threads,grid_blocks,"
        << "max_active_blocks_per_sm,theoretical_occupancy_pct,estimated_flops,"
        << "estimated_global_bytes,arithmetic_intensity_flops_per_byte,effective_gflops,"
        << "effective_dram_bandwidth_gbps,nvml_used,telemetry_samples,sampling_interval_ms,"
        << "gpu_util_avg_pct,gpu_util_max_pct,mem_util_avg_pct,mem_util_max_pct,"
        << "nvml_vram_used_peak_mb,temp_avg_c,power_avg_w,power_max_w,power_limit_w,"
        << "validated,validation_passed,max_abs_error,max_rel_error,"
        << "classification,classification_evidence\n";

    for (const auto& r : records) {
        const auto& e = r.execution;
        const auto& t = e.average_timing;
        const auto& kr = e.kernel_resources;
        const auto& tel = r.telemetry;

        out << csv_escape(r.workload_id) << ","
            << csv_escape(workload_type_to_string(r.type)) << ","
            << csv_escape(r.size_tier) << ","
            << csv_escape(e.dimensions_summary) << ","
            << e.warmup_runs << ","
            << e.repetitions << ","
            << std::fixed << std::setprecision(6)
            << t.alloc_time_ms << ","
            << t.h2d_time_ms << ","
            << t.kernel_time_ms << ","
            << e.kernel_time_min_ms << ","
            << e.kernel_time_max_ms << ","
            << e.kernel_time_stddev_ms << ","
            << t.d2h_time_ms << ","
            << t.free_time_ms << ","
            << t.end_to_end_ms << ","
            << e.end_to_end_stddev_ms << ","
            << e.estimated_vram_bytes << ","
            << e.peak_vram_used_bytes << ","
            << kr.registers_per_thread << ","
            << kr.static_shared_mem_bytes << ","
            << kr.local_mem_per_thread_bytes << ","
            << kr.block_threads << ","
            << kr.grid_blocks << ","
            << kr.max_active_blocks_per_sm << ","
            << std::setprecision(2) << kr.theoretical_occupancy_pct << ","
            << std::setprecision(0) << kr.estimated_flops << ","
            << kr.estimated_global_bytes << ","
            << std::setprecision(4) << r.arithmetic_intensity_flops_per_byte << ","
            << std::setprecision(3) << r.effective_gflops << ","
            << r.effective_dram_bandwidth_gbps << ","
            << (tel.nvml_used ? 1 : 0) << ","
            << tel.sample_count << ","
            << tel.sampling_interval_ms << ",";

        if (tel.utilization_supported) {
            out << std::setprecision(2) << tel.gpu_util_avg_pct << ","
                << tel.gpu_util_max_pct << ","
                << tel.mem_util_avg_pct << ","
                << tel.mem_util_max_pct << ",";
        } else {
            out << ",,,,";
        }

        out << std::setprecision(2) << bytes_to_mb(tel.vram_used_peak_bytes) << ",";

        if (tel.temperature_supported) {
            out << std::setprecision(2) << tel.temp_avg_c << ",";
        } else {
            out << ",";
        }

        if (tel.power_supported) {
            out << std::setprecision(2) << tel.power_avg_w << "," << tel.power_max_w << ",";
        } else {
            out << ",,";
        }

        if (tel.power_limit_supported) {
            out << std::setprecision(2) << tel.power_limit_w << ",";
        } else {
            out << ",";
        }

        out << (e.validated ? 1 : 0) << ","
            << (e.validation_passed ? 1 : 0) << ","
            << std::scientific << std::setprecision(3)
            << e.max_abs_error << ","
            << e.max_rel_error << ","
            << csv_escape(r.resource_classification) << ","
            << csv_escape(r.classification_evidence) << "\n";
    }
}

void WorkloadProfiler::write_telemetry_csv(
    const std::string& csv_path,
    const std::vector<GpuTelemetrySample>& samples) {
    std::ofstream out(csv_path, std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open telemetry CSV for writing: " + csv_path);
    }

    out << "workload_id,size_tier,sample_index,elapsed_ms,source,"
        << "vram_total_mb,vram_used_mb,vram_free_mb,"
        << "gpu_util_pct,mem_util_pct,temperature_c,power_w,power_limit_w\n";

    for (const auto& s : samples) {
        const auto& snap = s.snapshot;
        out << csv_escape(s.workload_id) << ","
            << csv_escape(s.size_tier) << ","
            << s.sample_index << ","
            << std::fixed << std::setprecision(3) << s.elapsed_ms << ","
            << (snap.nvml_used ? "NVML" : "CUDA_FALLBACK") << ","
            << std::setprecision(2)
            << bytes_to_mb(snap.vram_total_bytes) << ","
            << bytes_to_mb(snap.vram_used_bytes) << ","
            << bytes_to_mb(snap.vram_free_bytes) << ",";

        if (snap.utilization_supported) {
            out << snap.gpu_utilization_pct << "," << snap.memory_utilization_pct << ",";
        } else {
            out << ",,";
        }

        if (snap.temperature_supported) {
            out << snap.temperature_c << ",";
        } else {
            out << ",";
        }

        if (snap.power_supported) {
            out << std::setprecision(2) << (static_cast<double>(snap.power_mw) / 1000.0) << ",";
        } else {
            out << ",";
        }

        if (snap.power_limit_supported) {
            out << std::setprecision(2) << (static_cast<double>(snap.power_limit_mw) / 1000.0);
        }
        out << "\n";
    }
}

}  // namespace gpu_mgr
