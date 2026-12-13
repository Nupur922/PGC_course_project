#include "gpu_monitor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(GPU_MANAGER_HAS_NVML_HEADER) && GPU_MANAGER_HAS_NVML_HEADER
#include <nvml.h>
#endif

namespace gpu_mgr {

namespace {

#if defined(GPU_MANAGER_HAS_NVML_HEADER) && GPU_MANAGER_HAS_NVML_HEADER

#ifdef _WIN32
using NativeLibHandle = HMODULE;
NativeLibHandle load_library_path(const char* path) { return LoadLibraryA(path); }
void unload_library(NativeLibHandle handle) {
    if (handle != nullptr) {
        FreeLibrary(handle);
    }
}
template <typename Fn>
bool load_symbol(NativeLibHandle handle, const char* name, Fn& out_fn) {
    FARPROC proc = GetProcAddress(handle, name);
    out_fn = reinterpret_cast<Fn>(proc);
    return out_fn != nullptr;
}
#else
using NativeLibHandle = void*;
NativeLibHandle load_library_path(const char* path) { return dlopen(path, RTLD_LAZY); }
void unload_library(NativeLibHandle handle) {
    if (handle != nullptr) {
        dlclose(handle);
    }
}
template <typename Fn>
bool load_symbol(NativeLibHandle handle, const char* name, Fn& out_fn) {
    out_fn = reinterpret_cast<Fn>(dlsym(handle, name));
    return out_fn != nullptr;
}
#endif

struct NvmlApi {
    using FnInit = nvmlReturn_t (*)();
    using FnShutdown = nvmlReturn_t (*)();
    using FnErrorString = const char* (*)(nvmlReturn_t);
    using FnSystemGetDriverVersion = nvmlReturn_t (*)(char*, unsigned int);
    using FnDeviceGetHandleByIndex = nvmlReturn_t (*)(unsigned int, nvmlDevice_t*);
    using FnDeviceGetHandleByPciBusId = nvmlReturn_t (*)(const char*, nvmlDevice_t*);
    using FnDeviceGetName = nvmlReturn_t (*)(nvmlDevice_t, char*, unsigned int);
    using FnDeviceGetMemoryInfo = nvmlReturn_t (*)(nvmlDevice_t, nvmlMemory_t*);
    using FnDeviceGetUtilizationRates = nvmlReturn_t (*)(nvmlDevice_t, nvmlUtilization_t*);
    using FnDeviceGetTemperature = nvmlReturn_t (*)(nvmlDevice_t, nvmlTemperatureSensors_t, unsigned int*);
    using FnDeviceGetPowerUsage = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*);
    using FnDeviceGetPowerManagementLimit = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*);

    FnInit init = nullptr;
    FnShutdown shutdown = nullptr;
    FnErrorString error_string = nullptr;
    FnSystemGetDriverVersion get_driver_version = nullptr;
    FnDeviceGetHandleByIndex get_handle_by_index = nullptr;
    FnDeviceGetHandleByPciBusId get_handle_by_pci_bus_id = nullptr;
    FnDeviceGetName get_name = nullptr;
    FnDeviceGetMemoryInfo get_memory_info = nullptr;
    FnDeviceGetUtilizationRates get_utilization_rates = nullptr;
    FnDeviceGetTemperature get_temperature = nullptr;
    FnDeviceGetPowerUsage get_power_usage = nullptr;
    FnDeviceGetPowerManagementLimit get_power_limit = nullptr;
};

#endif  // GPU_MANAGER_HAS_NVML_HEADER

GpuTelemetrySnapshot sample_cuda_fallback(int cuda_device_index) {
    GpuTelemetrySnapshot snap;
    int prev_device = 0;
    bool switched = false;
    if (cudaGetDevice(&prev_device) == cudaSuccess && prev_device != cuda_device_index) {
        if (cudaSetDevice(cuda_device_index) == cudaSuccess) {
            switched = true;
        }
    }

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        snap.valid = true;
        snap.nvml_used = false;
        snap.vram_total_bytes = total_bytes;
        snap.vram_free_bytes = free_bytes;
        snap.vram_used_bytes = (total_bytes >= free_bytes) ? (total_bytes - free_bytes) : 0;
    }

    if (switched) {
        cudaSetDevice(prev_device);
    }
    return snap;
}

}  // namespace

struct GpuMonitor::Impl {
#if defined(GPU_MANAGER_HAS_NVML_HEADER) && GPU_MANAGER_HAS_NVML_HEADER
    NativeLibHandle library = nullptr;
    bool nvml_initialized = false;
    nvmlDevice_t device = nullptr;
    NvmlApi api;
#endif
};

GpuMonitor::GpuMonitor(int cuda_device_index, std::string nvml_library_override)
    : impl_(new Impl()),
      cuda_device_index_(cuda_device_index),
      nvml_library_override_(std::move(nvml_library_override)),
      status_message_("NVML not initialized") {}

GpuMonitor::~GpuMonitor() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool GpuMonitor::initialize() {
    if (initialized_attempted_) {
        return nvml_available_;
    }
    initialized_attempted_ = true;

#if !(defined(GPU_MANAGER_HAS_NVML_HEADER) && GPU_MANAGER_HAS_NVML_HEADER)
    nvml_available_ = false;
    status_message_ = "NVML header unavailable at build time; using CUDA runtime fallback";
    return false;
#else
    std::vector<std::string> candidate_paths;
    if (!nvml_library_override_.empty()) {
        candidate_paths.push_back(nvml_library_override_);
    } else {
#ifdef _WIN32
        candidate_paths.emplace_back("nvml.dll");
        char* program_files = nullptr;
        std::size_t program_files_len = 0;
        if (_dupenv_s(&program_files, &program_files_len, "ProgramFiles") == 0 && program_files != nullptr) {
            candidate_paths.emplace_back(std::string(program_files) +
                                         "\\NVIDIA Corporation\\NVSMI\\nvml.dll");
            std::free(program_files);
        }
#else
        candidate_paths.emplace_back("libnvidia-ml.so.1");
        candidate_paths.emplace_back("libnvidia-ml.so");
#endif
    }

    for (const auto& path : candidate_paths) {
        impl_->library = load_library_path(path.c_str());
        if (impl_->library != nullptr) {
            break;
        }
    }

    if (impl_->library == nullptr) {
        nvml_available_ = false;
        status_message_ = "NVML shared library could not be loaded; using CUDA runtime fallback";
        return false;
    }

    const bool required_loaded =
        load_symbol(impl_->library, "nvmlInit_v2", impl_->api.init) &&
        load_symbol(impl_->library, "nvmlShutdown", impl_->api.shutdown) &&
        load_symbol(impl_->library, "nvmlErrorString", impl_->api.error_string) &&
        load_symbol(impl_->library, "nvmlDeviceGetHandleByIndex_v2", impl_->api.get_handle_by_index) &&
        load_symbol(impl_->library, "nvmlDeviceGetMemoryInfo", impl_->api.get_memory_info);

    if (!required_loaded) {
        shutdown();
        status_message_ = "Required NVML symbols missing; using CUDA runtime fallback";
        return false;
    }

    // Optional symbols for extended telemetry.
    load_symbol(impl_->library, "nvmlSystemGetDriverVersion", impl_->api.get_driver_version);
    load_symbol(impl_->library, "nvmlDeviceGetHandleByPciBusId_v2", impl_->api.get_handle_by_pci_bus_id);
    load_symbol(impl_->library, "nvmlDeviceGetName", impl_->api.get_name);
    load_symbol(impl_->library, "nvmlDeviceGetUtilizationRates", impl_->api.get_utilization_rates);
    load_symbol(impl_->library, "nvmlDeviceGetTemperature", impl_->api.get_temperature);
    load_symbol(impl_->library, "nvmlDeviceGetPowerUsage", impl_->api.get_power_usage);
    load_symbol(impl_->library, "nvmlDeviceGetPowerManagementLimit", impl_->api.get_power_limit);

    const nvmlReturn_t init_rc = impl_->api.init();
    if (init_rc != NVML_SUCCESS) {
        const char* err_msg = impl_->api.error_string ? impl_->api.error_string(init_rc) : "unknown error";
        shutdown();
        status_message_ = std::string("nvmlInit_v2 failed (") + err_msg + "); using CUDA runtime fallback";
        return false;
    }
    impl_->nvml_initialized = true;

    nvmlReturn_t dev_rc = NVML_ERROR_UNKNOWN;
    std::array<char, 64> pci_bus_id{};
    if (impl_->api.get_handle_by_pci_bus_id != nullptr &&
        cudaDeviceGetPCIBusId(pci_bus_id.data(), static_cast<int>(pci_bus_id.size()), cuda_device_index_) ==
            cudaSuccess) {
        dev_rc = impl_->api.get_handle_by_pci_bus_id(pci_bus_id.data(), &impl_->device);
    }
    if (dev_rc != NVML_SUCCESS && cuda_device_index_ >= 0) {
        dev_rc = impl_->api.get_handle_by_index(static_cast<unsigned int>(cuda_device_index_), &impl_->device);
    }

    if (dev_rc != NVML_SUCCESS) {
        const char* err_msg = impl_->api.error_string ? impl_->api.error_string(dev_rc) : "unknown error";
        shutdown();
        status_message_ =
            std::string("NVML device handle lookup failed (") + err_msg + "); using CUDA runtime fallback";
        return false;
    }

    if (impl_->api.get_driver_version != nullptr) {
        std::array<char, 128> buf{};
        if (impl_->api.get_driver_version(buf.data(), static_cast<unsigned int>(buf.size())) == NVML_SUCCESS) {
            driver_version_ = buf.data();
        }
    }

    if (impl_->api.get_name != nullptr) {
        std::array<char, 128> buf{};
        if (impl_->api.get_name(impl_->device, buf.data(), static_cast<unsigned int>(buf.size())) == NVML_SUCCESS) {
            device_name_ = buf.data();
        }
    }

    nvml_available_ = true;
    status_message_ = "NVML initialized";
    return true;
#endif
}

void GpuMonitor::shutdown() {
#if defined(GPU_MANAGER_HAS_NVML_HEADER) && GPU_MANAGER_HAS_NVML_HEADER
    if (impl_ != nullptr) {
        if (impl_->nvml_initialized && impl_->api.shutdown != nullptr) {
            impl_->api.shutdown();
        }
        impl_->nvml_initialized = false;
        impl_->device = nullptr;
        if (impl_->library != nullptr) {
            unload_library(impl_->library);
            impl_->library = nullptr;
        }
    }
#endif
    nvml_available_ = false;
}

GpuTelemetrySnapshot GpuMonitor::sample() const {
#if defined(GPU_MANAGER_HAS_NVML_HEADER) && GPU_MANAGER_HAS_NVML_HEADER
    if (nvml_available_ && impl_ != nullptr && impl_->nvml_initialized) {
        GpuTelemetrySnapshot snap;
        nvmlMemory_t mem{};
        if (impl_->api.get_memory_info(impl_->device, &mem) == NVML_SUCCESS) {
            snap.valid = true;
            snap.nvml_used = true;
            snap.vram_total_bytes = static_cast<std::size_t>(mem.total);
            snap.vram_free_bytes = static_cast<std::size_t>(mem.free);
            snap.vram_used_bytes = static_cast<std::size_t>(mem.used);

            if (impl_->api.get_utilization_rates != nullptr) {
                nvmlUtilization_t util{};
                if (impl_->api.get_utilization_rates(impl_->device, &util) == NVML_SUCCESS) {
                    snap.utilization_supported = true;
                    snap.gpu_utilization_pct = util.gpu;
                    snap.memory_utilization_pct = util.memory;
                }
            }

            if (impl_->api.get_temperature != nullptr) {
                unsigned int temp = 0;
                if (impl_->api.get_temperature(impl_->device, NVML_TEMPERATURE_GPU, &temp) == NVML_SUCCESS) {
                    snap.temperature_supported = true;
                    snap.temperature_c = temp;
                }
            }

            if (impl_->api.get_power_usage != nullptr) {
                unsigned int power = 0;
                if (impl_->api.get_power_usage(impl_->device, &power) == NVML_SUCCESS) {
                    snap.power_supported = true;
                    snap.power_mw = power;
                }
            }

            if (impl_->api.get_power_limit != nullptr) {
                unsigned int limit = 0;
                if (impl_->api.get_power_limit(impl_->device, &limit) == NVML_SUCCESS) {
                    snap.power_limit_supported = true;
                    snap.power_limit_mw = limit;
                }
            }

            return snap;
        }
    }
#endif
    return sample_cuda_fallback(cuda_device_index_);
}

GpuTelemetrySession::GpuTelemetrySession(
    const GpuMonitor& monitor,
    std::string workload_id,
    std::string size_tier,
    int sampling_interval_ms)
    : monitor_(monitor),
      workload_id_(std::move(workload_id)),
      size_tier_(std::move(size_tier)),
      sampling_interval_ms_(sampling_interval_ms) {
    if (sampling_interval_ms_ < 1) {
        throw std::invalid_argument("sampling_interval_ms must be >= 1.");
    }
}

GpuTelemetrySession::~GpuTelemetrySession() {
    stop();
}

void GpuTelemetrySession::capture_one(double elapsed_ms) {
    const GpuTelemetrySnapshot snap = monitor_.sample();
    if (!snap.valid) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    GpuTelemetrySample entry;
    entry.workload_id = workload_id_;
    entry.size_tier = size_tier_;
    entry.sample_index = samples_.size();
    entry.elapsed_ms = elapsed_ms;
    entry.snapshot = snap;
    samples_.push_back(std::move(entry));
}

void GpuTelemetrySession::start() {
    if (running_.exchange(true)) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        samples_.clear();
    }

    start_tp_ = std::chrono::steady_clock::now();
    capture_one(0.0);

    worker_ = std::thread([this]() {
        while (running_.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sampling_interval_ms_));
            if (!running_.load()) {
                break;
            }
            const auto now_tp = std::chrono::steady_clock::now();
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(now_tp - start_tp_).count();
            capture_one(elapsed_ms);
        }
    });
}

void GpuTelemetrySession::stop() {
    if (!running_.exchange(false)) {
        return;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    const auto now_tp = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(now_tp - start_tp_).count();
    capture_one(elapsed_ms);
}

GpuTelemetrySummary GpuTelemetrySession::summarize() const {
    std::lock_guard<std::mutex> lock(mutex_);
    GpuTelemetrySummary summary;
    summary.sampling_interval_ms = sampling_interval_ms_;
    summary.sample_count = samples_.size();
    if (samples_.empty()) {
        return summary;
    }

    double sum_vram_used = 0.0;
    std::size_t min_vram_free = (std::numeric_limits<std::size_t>::max)();
    double sum_gpu_util = 0.0;
    double sum_mem_util = 0.0;
    std::size_t util_count = 0;
    double sum_temp = 0.0;
    std::size_t temp_count = 0;
    double sum_power_w = 0.0;
    std::size_t power_count = 0;

    for (const auto& s : samples_) {
        const auto& snap = s.snapshot;
        summary.nvml_used = summary.nvml_used || snap.nvml_used;
        summary.vram_total_bytes = (std::max)(summary.vram_total_bytes, snap.vram_total_bytes);
        summary.vram_used_peak_bytes = (std::max)(summary.vram_used_peak_bytes, snap.vram_used_bytes);
        min_vram_free = (std::min)(min_vram_free, snap.vram_free_bytes);
        sum_vram_used += static_cast<double>(snap.vram_used_bytes);

        if (snap.utilization_supported) {
            summary.utilization_supported = true;
            sum_gpu_util += static_cast<double>(snap.gpu_utilization_pct);
            sum_mem_util += static_cast<double>(snap.memory_utilization_pct);
            summary.gpu_util_max_pct = (std::max)(summary.gpu_util_max_pct, snap.gpu_utilization_pct);
            summary.mem_util_max_pct = (std::max)(summary.mem_util_max_pct, snap.memory_utilization_pct);
            ++util_count;
        }
        if (snap.temperature_supported) {
            summary.temperature_supported = true;
            sum_temp += static_cast<double>(snap.temperature_c);
            summary.temp_max_c = (std::max)(summary.temp_max_c, snap.temperature_c);
            ++temp_count;
        }
        if (snap.power_supported) {
            summary.power_supported = true;
            const double pw = static_cast<double>(snap.power_mw) / 1000.0;
            sum_power_w += pw;
            summary.power_max_w = (std::max)(summary.power_max_w, pw);
            ++power_count;
        }
        if (snap.power_limit_supported) {
            summary.power_limit_supported = true;
            summary.power_limit_w = static_cast<double>(snap.power_limit_mw) / 1000.0;
        }
    }

    summary.vram_used_avg_bytes =
        static_cast<std::size_t>(sum_vram_used / static_cast<double>(samples_.size()));
    summary.vram_free_min_bytes =
        (min_vram_free == (std::numeric_limits<std::size_t>::max)()) ? 0 : min_vram_free;

    if (util_count > 0) {
        summary.gpu_util_avg_pct = sum_gpu_util / static_cast<double>(util_count);
        summary.mem_util_avg_pct = sum_mem_util / static_cast<double>(util_count);
    }
    if (temp_count > 0) {
        summary.temp_avg_c = sum_temp / static_cast<double>(temp_count);
    }
    if (power_count > 0) {
        summary.power_avg_w = sum_power_w / static_cast<double>(power_count);
    }
    return summary;
}

}  // namespace gpu_mgr
