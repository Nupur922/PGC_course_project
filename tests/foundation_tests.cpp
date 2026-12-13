#include "foundation_check.h"
#include "gpu_monitor.h"

#include <cstddef>
#include <exception>
#include <iostream>
#include <vector>

namespace {

bool check_condition(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        return false;
    }
    return true;
}

}  // namespace

int main() {
    try {
        int failures = 0;

        // 1. Device detection verification.
        const gpu_mgr::CudaDeviceSummary dev = gpu_mgr::inspect_cuda_device(0);
        if (!check_condition(dev.device_count >= 1, "Expected at least 1 CUDA device")) {
            ++failures;
        }
        if (!check_condition(!dev.name.empty(), "Expected non-empty GPU device name")) {
            ++failures;
        }
        if (!check_condition(dev.compute_major >= 1, "Expected valid compute capability major version")) {
            ++failures;
        }
        if (!check_condition(dev.vram_total_bytes > 0, "Expected non-zero total VRAM")) {
            ++failures;
        }
        if (!check_condition(dev.cuda_runtime_version > 0, "Expected valid CUDA runtime version")) {
            ++failures;
        }

        // 2. Kernel correctness across edge and non-multiple-of-block sizes.
        const std::vector<std::size_t> test_sizes = {1, 255, 256, 257, 4099, 100003};
        for (const std::size_t n : test_sizes) {
            const gpu_mgr::FoundationKernelResult res = gpu_mgr::run_foundation_kernel_check(0, n);
            if (!check_condition(res.passed, "Kernel verification failed for test size")) {
                std::cerr << "  Size=" << n << " max_abs_error=" << res.max_abs_error << "\n";
                ++failures;
            }
        }

        // 3. NVML monitor live path (on supported systems) and graceful fallback path.
        {
            gpu_mgr::GpuMonitor monitor(0);
            monitor.initialize();
            const gpu_mgr::GpuTelemetrySnapshot snap = monitor.sample();
            if (!check_condition(snap.valid, "Expected valid telemetry snapshot from GpuMonitor")) {
                ++failures;
            }
            if (!check_condition(snap.vram_total_bytes > 0, "Expected non-zero VRAM from GpuMonitor")) {
                ++failures;
            }
        }
        {
            gpu_mgr::GpuMonitor fallback_monitor(0, "nonexistent_nvml_library_test.dll");
            const bool nvml_ok = fallback_monitor.initialize();
            if (!check_condition(!nvml_ok, "Expected NVML initialization to return false for missing library")) {
                ++failures;
            }
            if (!check_condition(!fallback_monitor.is_nvml_available(),
                                 "Expected is_nvml_available() == false in fallback mode")) {
                ++failures;
            }
            const gpu_mgr::GpuTelemetrySnapshot fallback_snap = fallback_monitor.sample();
            if (!check_condition(fallback_snap.valid && !fallback_snap.nvml_used,
                                 "Expected valid CUDA fallback snapshot when NVML is unavailable")) {
                ++failures;
            }
            if (!check_condition(fallback_snap.vram_total_bytes > 0,
                                 "Expected non-zero VRAM in CUDA fallback snapshot")) {
                ++failures;
            }
        }

        if (failures > 0) {
            std::cerr << "Foundation tests FAILED (" << failures << " failure(s)).\n";
            return 1;
        }

        std::cout << "All Phase 1 foundation tests PASSED (" << test_sizes.size()
                  << " kernel sizes, device detection, NVML + fallback).\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Unhandled exception in foundation_tests: " << ex.what() << "\n";
        return 1;
    }
}
