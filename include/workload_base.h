#pragma once

#include "workload.h"

#include <cstddef>
#include <string>
#include <vector>

namespace gpu_mgr {

/**
 * @brief Shared lifecycle and timing harness for CUDA workloads.
 *
 * Concrete workloads implement device allocation, H2D/kernel/D2H operations,
 * and CPU reference validation without duplicating CUDA event timing or statistics logic.
 */
class WorkloadBase : public IWorkload {
public:
    WorkloadExecutionResult run_benchmark(const WorkloadRunConfig& config) override;
};

/**
 * @brief Validates an external host float buffer size and finiteness (no NaN/Inf).
 */
void validate_external_float_buffer(
    const std::vector<float>& buffer,
    std::size_t expected_elements,
    const std::string& label);

/**
 * @brief Reads an exact-size little-endian float32 binary file and validates finiteness.
 */
std::vector<float> load_float32_binary(
    const std::string& file_path,
    std::size_t expected_elements,
    const std::string& label);

/**
 * @brief Writes a raw little-endian binary buffer, creating parent directories if needed.
 */
bool write_binary_buffer(
    const std::string& file_path,
    const void* data,
    std::size_t byte_count);

}  // namespace gpu_mgr
