#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace gpu_mgr {

/**
 * @brief Point-in-time GPU telemetry sample from NVML (with CUDA memory fallback).
 */
struct GpuTelemetrySnapshot {
    bool valid = false;
    bool nvml_used = false;

    std::size_t vram_total_bytes = 0;
    std::size_t vram_free_bytes = 0;
    std::size_t vram_used_bytes = 0;

    bool utilization_supported = false;
    unsigned int gpu_utilization_pct = 0;
    unsigned int memory_utilization_pct = 0;

    bool temperature_supported = false;
    unsigned int temperature_c = 0;

    bool power_supported = false;
    unsigned int power_mw = 0;

    bool power_limit_supported = false;
    unsigned int power_limit_mw = 0;
};

/**
 * @brief Device-level GPU resource monitor backed by dynamically loaded NVML.
 *
 * If NVML cannot be loaded or initialized at runtime, the monitor degrades gracefully
 * and falls back to CUDA Runtime memory queries (cudaMemGetInfo) without failing.
 */
class GpuMonitor {
public:
    /**
     * @param cuda_device_index Target CUDA device ordinal.
     * @param nvml_library_override Optional library path/name override (useful for testing fallback).
     */
    explicit GpuMonitor(int cuda_device_index = 0, std::string nvml_library_override = "");
    ~GpuMonitor();

    GpuMonitor(const GpuMonitor&) = delete;
    GpuMonitor& operator=(const GpuMonitor&) = delete;
    GpuMonitor(GpuMonitor&&) = delete;
    GpuMonitor& operator=(GpuMonitor&&) = delete;

    /**
     * @brief Initializes NVML if available; safe to call multiple times.
     * @return true if NVML initialized successfully, false if using fallback mode.
     */
    bool initialize();

    /**
     * @brief Releases NVML resources if initialized.
     */
    void shutdown();

    bool is_nvml_available() const noexcept { return nvml_available_; }
    const std::string& status_message() const noexcept { return status_message_; }
    const std::string& nvml_driver_version() const noexcept { return driver_version_; }
    const std::string& nvml_device_name() const noexcept { return device_name_; }

    /**
     * @brief Collects a single telemetry snapshot from NVML or CUDA fallback.
     */
    GpuTelemetrySnapshot sample() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;

    int cuda_device_index_ = 0;
    std::string nvml_library_override_;
    bool initialized_attempted_ = false;
    bool nvml_available_ = false;
    std::string status_message_;
    std::string driver_version_;
    std::string device_name_;
};

/**
 * @brief Timestamped telemetry record captured during periodic monitoring.
 */
struct GpuTelemetrySample {
    std::string workload_id;
    std::string size_tier;
    std::size_t sample_index = 0;
    double elapsed_ms = 0.0;
    GpuTelemetrySnapshot snapshot;
};

/**
 * @brief Aggregated statistics over a periodic telemetry sampling session.
 */
struct GpuTelemetrySummary {
    bool nvml_used = false;
    int sampling_interval_ms = 0;
    std::size_t sample_count = 0;

    std::size_t vram_total_bytes = 0;
    std::size_t vram_used_avg_bytes = 0;
    std::size_t vram_used_peak_bytes = 0;
    std::size_t vram_free_min_bytes = 0;

    bool utilization_supported = false;
    double gpu_util_avg_pct = 0.0;
    unsigned int gpu_util_max_pct = 0;
    double mem_util_avg_pct = 0.0;
    unsigned int mem_util_max_pct = 0;

    bool temperature_supported = false;
    double temp_avg_c = 0.0;
    unsigned int temp_max_c = 0;

    bool power_supported = false;
    double power_avg_w = 0.0;
    double power_max_w = 0.0;
    bool power_limit_supported = false;
    double power_limit_w = 0.0;
};

/**
 * @brief Periodic background GPU resource sampler using NVML (with CUDA fallback).
 *
 * Note: NVML utilization metrics reflect device-level driver sampling windows,
 * not precise per-kernel resource attribution.
 */
class GpuTelemetrySession {
public:
    GpuTelemetrySession(
        const GpuMonitor& monitor,
        std::string workload_id,
        std::string size_tier,
        int sampling_interval_ms = 5);
    ~GpuTelemetrySession();

    GpuTelemetrySession(const GpuTelemetrySession&) = delete;
    GpuTelemetrySession& operator=(const GpuTelemetrySession&) = delete;

    void start();
    void stop();

    const std::vector<GpuTelemetrySample>& samples() const noexcept { return samples_; }
    GpuTelemetrySummary summarize() const;

private:
    void capture_one(double elapsed_ms);

    const GpuMonitor& monitor_;
    std::string workload_id_;
    std::string size_tier_;
    int sampling_interval_ms_ = 5;

    std::atomic<bool> running_{false};
    std::chrono::steady_clock::time_point start_tp_{};
    std::thread worker_;
    mutable std::mutex mutex_;
    std::vector<GpuTelemetrySample> samples_;
};

}  // namespace gpu_mgr
