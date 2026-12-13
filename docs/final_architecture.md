# Final System Architecture

**Project:** Performance-Aware GPU Workload Co-location and Execution Management  
**Target Platform:** Single NVIDIA GeForce RTX 5060 Ti (16 GB VRAM, Compute Capability `12.0` / `sm_120`, 36 SMs, 32 MiB L2 cache)

---

## 1. Architectural Scope & Design Principles

This system operates strictly at the **application level** on **one physical GPU**. It coordinates:
- Workload configuration and validation
- Solo resource profiling and device telemetry
- Empirical pairwise interference characterization
- Deterministic, explainable co-location decision-making
- RAII CUDA stream ownership and 8-stage execution lifecycle tracking

The application controls **admission, submission order, stream assignment, and synchronization**. It does **not** control hardware thread-block scheduling onto Streaming Multiprocessors (SMs), which remains under the NVIDIA driver and GPU hardware scheduler.

---

## 2. System Architecture Diagram

```mermaid
flowchart TD
    CLI["CLI Entry Point (src/main.cpp)"] --> Prof["WorkloadProfiler (src/profiler/profiler.cpp)"]
    CLI --> Pair["PairwiseAnalyzer (src/scheduler/pairwise_analyzer.cpp)"]
    CLI --> Exec["ExecutionManager (src/execution/execution_manager.cpp)"]

    Prof --> WL["IWorkload / WorkloadBase (include/workload.h)"]
    Prof --> Mon["GpuMonitor & GpuTelemetrySession (src/monitor/gpu_monitor.cpp)"]

    Pair --> WL
    Pair --> Mon

    Exec --> Sched["Schedulers (include/scheduler.h)"]
    Sched --> Seq["SequentialScheduler"]
    Sched --> Conc["ConcurrentScheduler"]
    Sched --> Heur["HeuristicScheduler"]

    Heur --> ProfCSV["Calibration CSV (profiling_results.csv)"]
    Heur --> CompatCSV["Compatibility Matrix (compatibility_matrix.csv)"]

    Exec --> Pool["CudaStreamPool & CudaStreamHandle (RAII)"]
    Exec --> WL
    Exec --> Mon

    WL --> MM["matrix_multiplication.cu"]
    WL --> CV["convolution.cu"]
    WL --> VA["vector_addition.cu"]
    WL --> RD["reduction.cu"]

    Exec --> Out["Execution Exports (execution_records.csv, execution_report.json, execution_telemetry.csv)"]
    Out --> Py["Python Analysis (analysis/analyze_results.py, generate_graphs.py)"]
```

---

## 3. Execution-Flow Lifecycle (`ExecutionManager`)

```mermaid
sequenceDiagram
    participant Caller
    participant EM as ExecutionManager
    participant Sched as Selected Scheduler
    participant Pool as CudaStreamPool
    participant GPU as RTX 5060 Ti

    Caller->>EM: execute(workloads, options)
    EM->>EM: Stage 1 Initialization (create IWorkload, prepare_host_data)
    EM->>Sched: Stage 2 Planning (groups + decisions)
    EM->>Pool: Stage 3 StreamSetup (cudaStreamNonBlocking RAII handles)
    loop For each planned group (1 or M workloads)
        EM->>GPU: Pre-check free VRAM (cudaMemGetInfo)
        EM->>GPU: Stage 4 Allocation (allocate_device)
        EM->>GPU: Stage 5 H2D (copy_h2d + CUDA Events)
        EM->>GPU: Stage 6 KernelExecution (launch_kernel + CUDA Events)
        EM->>GPU: Stage 7 D2H (copy_d2h + CUDA Events)
        EM->>GPU: Stage 8 Synchronization (cudaEventQuery / cudaStreamSynchronize)
        EM->>EM: Stage 9 Validation (validate_against_cpu)
        EM->>GPU: Stage 10 Cleanup (release_device via RAII guard)
    end
    EM->>Pool: Synchronize and destroy streams safely
    EM-->>Caller: ExecutionBatchReport + CSV/JSON exports
```

---

## 4. Core Modules & Responsibilities

| Module | Files | Responsibility |
|---|---|---|
| **Foundation & Error Utilities** | `include/cuda_utils.h`, `include/foundation_check.h`, `src/foundation_check.cu` | `CUDA_CHECK` error propagation, CUDA device inspection, Phase 1 affine-transform sanity check |
| **CUDA Workloads** | `include/workload.h`, `include/workload_base.h`, `src/workloads/*.cu`, `src/workloads/cuda_kernel_introspection.cuh`, `src/workloads/validation_utils.h` | Common `IWorkload` stage interface, 4 CUDA kernels (`matmul`, `conv2d`, `vecadd`, `reduction`), CPU references, `cudaFuncGetAttributes` & occupancy introspection |
| **GPU Resource Monitor** | `include/gpu_monitor.h`, `src/monitor/gpu_monitor.cpp` | Dynamic NVML loader (`nvml.dll` / `libnvidia-ml.so`) with `cudaMemGetInfo` fallback; periodic `GpuTelemetrySession` background thread |
| **Workload Profiler** | `include/profiler.h`, `src/profiler/profiler.cpp` | Solo baseline timing, telemetry collection, calculated operational intensity / GFLOP/s / effective DRAM BW, candidate classification, CSV exports |
| **Schedulers & Pairwise Analyzer** | `include/scheduler.h`, `src/scheduler/scheduler_common.*`, `sequential_scheduler.cpp`, `concurrent_scheduler.cpp`, `pairwise_analyzer.cpp`, `heuristic_scheduler.cpp` | Sequential baseline, uncontrolled multi-stream concurrency with `[s_i, e_i]` GPU overlap detection, 6-pair interference/compatibility builder, greedy pairwise heuristic |
| **Execution Manager** | `include/execution_manager.h`, `src/execution/execution_manager.cpp` | RAII `CudaStreamHandle`/`CudaEventHandle`/`CudaStreamPool`, 8-stage lifecycle, fault recovery/cleanup, separated overhead metrics, CSV/JSON execution reports |
| **Python Analysis** | `analysis/analyze_results.py`, `analysis/generate_graphs.py` | Aggregates Phase 6 CSV/JSON outputs and generates 7 Matplotlib plots (`csv`, `json`, `numpy`, `matplotlib`) |

---

## 5. Output Data Schemas

### A. `profiling_results.csv`
Columns:
`workload_id, workload_type, size_tier, dimensions, warmup_runs, repetitions, alloc_ms, h2d_ms, kernel_avg_ms, kernel_min_ms, kernel_max_ms, kernel_stddev_ms, d2h_ms, free_ms, end_to_end_avg_ms, end_to_end_stddev_ms, estimated_vram_bytes, peak_vram_used_bytes, registers_per_thread, static_shared_mem_bytes, local_mem_per_thread_bytes, block_threads, grid_blocks, max_active_blocks_per_sm, theoretical_occupancy_pct, estimated_flops, estimated_global_bytes, arithmetic_intensity_flops_per_byte, effective_gflops, effective_dram_bandwidth_gbps, nvml_used, telemetry_samples, sampling_interval_ms, gpu_util_avg_pct, gpu_util_max_pct, mem_util_avg_pct, mem_util_max_pct, nvml_vram_used_peak_mb, temp_avg_c, power_avg_w, power_max_w, power_limit_w, validated, validation_passed, max_abs_error, max_rel_error, classification, classification_evidence`

### B. `compatibility_matrix.csv`
Columns:
`pair_id, workload_a, type_a, dimensions_a, workload_b, type_b, dimensions_b, combined_vram_bytes, solo_kernel_a_ms, solo_kernel_b_ms, seq_kernel_ms, shared_kernel_a_ms, shared_kernel_b_ms, conc_kernel_ms, kernel_slowdown_a, kernel_slowdown_b, kernel_improvement_pct, kernel_compatibility_score, solo_e2e_a_ms, solo_e2e_b_ms, seq_e2e_ms, shared_e2e_a_ms, shared_e2e_b_ms, conc_e2e_ms, e2e_slowdown_a, e2e_slowdown_b, e2e_improvement_pct, e2e_compatibility_score, beneficial_kernel, beneficial_e2e, policy_max_slowdown, policy_min_improvement_pct`

### C. `execution_records.csv` & `execution_report.json`
- **`execution_records.csv`**: `run_id, workload_id, workload_type, dimensions, scheduler, status, last_stage, failed_stage, stream_index, cuda_stream_id, alloc_ms, h2d_ms, kernel_ms, d2h_ms, free_ms, host_total_ms, solo_kernel_ms, kernel_slowdown, solo_e2e_ms, e2e_slowdown, workload_vram_bytes, device_peak_vram_used_bytes, validated, validation_passed, max_abs_error, error_message`
- **`execution_report.json`**: Contains top-level batch summary (`run_id`, `scheduler_name`, `strategy`, `all_succeeded`, `all_validated`, `hardware_overlap_observed`, `error_summary`, `scheduling_overhead_ms`, `execution_overhead_ms`, `telemetry_overhead_ms`, `total_kernel_makespan_ms`, `total_host_makespan_ms`, `kernel_throughput_wps`, `host_throughput_wps`, `avg_kernel_slowdown`, `max_kernel_slowdown`, `device_peak_vram_used_bytes`), `decisions[]`, and `records[]`.
