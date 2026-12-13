#pragma once

#include "workload.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace gpu_mgr {

/**
 * @brief Compares GPU output buffer against CPU reference output using absolute and relative tolerances.
 */
inline ValidationMetrics compare_float_buffers(
    const std::vector<float>& gpu_output,
    const std::vector<float>& cpu_reference,
    double abs_tol,
    double rel_tol) {
    ValidationMetrics metrics;
    if (gpu_output.size() != cpu_reference.size()) {
        metrics.passed = false;
        return metrics;
    }

    bool all_ok = true;
    for (std::size_t i = 0; i < cpu_reference.size(); ++i) {
        const double g = static_cast<double>(gpu_output[i]);
        const double c = static_cast<double>(cpu_reference[i]);
        if (!std::isfinite(g) || !std::isfinite(c)) {
            metrics.passed = false;
            return metrics;
        }
        const double abs_err = std::abs(g - c);
        const double denom = std::max(1.0, std::abs(c));
        const double rel_err = abs_err / denom;

        metrics.max_abs_error = std::max(metrics.max_abs_error, abs_err);
        metrics.max_rel_error = std::max(metrics.max_rel_error, rel_err);

        if (abs_err > abs_tol && abs_err > rel_tol * std::abs(c)) {
            all_ok = false;
        }
    }

    metrics.passed = all_ok;
    return metrics;
}

}  // namespace gpu_mgr
