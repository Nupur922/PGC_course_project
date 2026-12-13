# Phase 6: Experimental Evaluation and Performance Analysis Report

## 1. Research Objective
Investigate how workload profiling and measured pairwise performance interference can guide application-level CUDA workload co-location and execution decisions on a single physical GPU (**NVIDIA GeForce RTX 5060 Ti, 16 GB VRAM**), comparing:
1. **SequentialScheduler** (baseline one-at-a-time execution)
2. **ConcurrentScheduler** (uncontrolled multi-stream submission)
3. **PerformanceAwareHeuristicScheduler** (greedy pairwise admission using solo profiles, measured pairwise compatibility, VRAM headroom, and configurable slowdown/improvement bounds)

## 2. Experimental Setup
- **Calibration vs. Evaluation Separation**: Solo baselines and the 18 pairwise interference measurements (`6 pairs × 3 tiers`) were collected first into `results/phase6/calibration/<tier>/`. Held-out 4-workload batch evaluations (`results/phase6/eval/<tier>/<strategy>/`) and sensitivity sweeps (`results/phase6/sensitivity/<tier>/`) read calibration CSVs strictly as prediction inputs and never used evaluation outputs as prior knowledge.
- **Scheduler Order Alternation**:
  - `small`: `Sequential -> Concurrent -> Heuristic`
  - `medium`: `Concurrent -> Heuristic -> Sequential`
  - `large`: `Heuristic -> Sequential -> Concurrent`
- **Telemetry Isolation**: `medium` and `large` batch experiments were repeated with `--no-telemetry` (`results/phase6/no_telemetry/`) to isolate NVML/thread-join overhead from CUDA execution and scheduling overhead.

## 3. Hardware and Software Environment
- **OS**: Windows 11 Pro 64-bit (`Win32NT 10.0.26300.0`, 26H2)
- **CPU / RAM**: 13th Gen Intel Core i5-13400 (16 logical cores), 31.77 GiB RAM
- **GPU**: Single NVIDIA GeForce RTX 5060 Ti (`sm_120`, 36 SMs, 32 MiB L2 cache, 16311 MiB VRAM, 1 async copy engine, WDDM driver `610.88`)
- **Toolchain**: CUDA Toolkit `13.4` (`nvcc 13.4.92`, Runtime `13.3`), MSVC `19.44.35230.0`, CMake `3.31.6`, Ninja `1.12.1`, Release build (`-DCMAKE_CUDA_ARCHITECTURES=120`)
- **Analysis**: Python `3.11.9`, `numpy 2.4.6`, `matplotlib 3.11.2`

## 4. Experimental Methodology
- **Warm-up & Repetitions**: `2` untimed warm-up runs + `10` timed repetitions across all calibration, evaluation, and sensitivity runs.
- **Validation**: Every workload in every run was validated against its CPU reference (`100% PASS`).
- **Measurement Boundaries & Metric Provenance**:
  - *Measured CUDA Event values*: `kernel_time_ms`, `h2d_time_ms`, `d2h_time_ms`, `total_kernel_makespan_ms`, hardware kernel overlap `[s_i, e_i]`
  - *Measured Host `steady_clock` values*: `alloc_time_ms`, `free_time_ms`, `scheduling_overhead_ms`, `execution_overhead_ms`, `telemetry_overhead_ms`, `total_host_makespan_ms`
  - *Measured CUDA Runtime / NVML values*: `registers_per_thread`, `static_shared_mem_bytes`, `device_peak_vram_used_bytes` (`cudaMemGetInfo`), NVML GPU utilization/power/temperature (~`15.6 ms` Windows timer resolution)
  - *Calculated / Theoretical values*: Operational intensity (`AI`), `effective_gflops`, `effective_dram_bandwidth_gbps`, `theoretical_occupancy_pct` (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`), `workload_exclusive_vram_bytes`
  - *Unavailable hardware counters*: Live Nsight Compute counters remained blocked by `ERR_NVGPUCTRPERM`; no hardware counters were fabricated.

## 5. Workload Configurations
Matching [experiments/workload_config.csv](file:///C:/Users/User/GPU-scheduler/experiments/workload_config.csv):
- **Small**: `matmul_small` (`256×256×256`, `0.75 MiB`), `conv2d_small` (`256×256 * 3×3`, `0.50 MiB`), `vecadd_small` (`262,144`, `3.00 MiB`), `reduction_small` (`262,147`, `1.01 MiB`) — batch exclusive sum `5.26 MiB`.
- **Medium**: `matmul_medium` (`1024×1024×1024`, `12.00 MiB`), `conv2d_medium` (`1024×1024 * 5×5`, `8.00 MiB`), `vecadd_medium` (`4,194,304`, `48.00 MiB`), `reduction_medium` (`4,194,307`, `16.01 MiB`) — batch exclusive sum `84.01 MiB`.
- **Large**: `matmul_large` (`2048×2048×2048`, `48.00 MiB`), `conv2d_large` (`2048×2048 * 7×7`, `32.00 MiB`), `vecadd_large` (`16,777,216`, `192.00 MiB`), `reduction_large` (`16,777,219`, `64.01 MiB`) — batch exclusive sum `336.01 MiB`.

## 6. Results and Comparisons

### A. 18 Pairwise Interference Experiments (`results/phase6/all_pairwise_summary.csv`)
All 18 pairs observed hardware kernel overlap (`hardware_overlap_observed = 1`) and passed CPU validation (`both_validated = 1`):
- **Small Tier**:
  - `matmul_small + reduction_small` achieved `+6.59%` kernel improvement (`0.1465 -> 0.1369 ms`, slowdowns `0.916x, 0.635x`, score `1.169`) and `+33.25%` E2E improvement (`1.056 -> 0.705 ms`, score `1.154`) — **beneficial on both boundaries**.
  - `matmul_small + conv2d_small` gained `+26.40%` E2E (`0.916 -> 0.674 ms`) while kernel makespan degraded `-102.48%` due to barrier/launch latency on `0.0069 ms` `conv2d_small`.
- **Medium Tier**:
  - `conv2d_medium + vecadd_medium` achieved `+7.03%` kernel improvement (`0.2026 -> 0.1884 ms`, slowdowns `1.124x, 0.794x`, score `0.957`) — **beneficial on kernel boundary**, though E2E slowdown reached `5.14x` on `conv2d_medium` due to single-DMA-engine queuing behind `vecadd_medium`.
  - `matmul_medium + reduction_medium` caused `11.54x` kernel slowdown on `reduction_medium` (`-0.03%` makespan change).
- **Large Tier**:
  - **Zero pairs** satisfied `max_slowdown <= 1.35` and `improvement >= 5%`.
  - `matmul_large + reduction_large` inflicted `31.58x` kernel slowdown (`0.277 -> 8.746 ms`) with `-4.01%` makespan loss.
  - `vecadd_large + reduction_large` improved kernel makespan `+8.23%`, but inflicted `2.47x` slowdown on `reduction_large` (correctly rejected by fairness limit).

### B. 4-Workload Batch Comparison (`results/phase6/batch_comparison_summary.csv`)
- **Small (`telemetry_on`)**: `Sequential` `0.1452 ms` kernel (`39.25 ms` host) vs `Concurrent` `0.1843 ms` (`-26.97%`, `4.66x` max kernel slowdown) vs `Heuristic` `0.1817 ms` (`-25.12%`, `0.99x` max kernel slowdown, 1 co-located pair).
- **Medium (`telemetry_on`)**: `Sequential` `1.3030 ms` kernel (`52.02 ms` host) vs `Concurrent` `1.4569 ms` (`-11.81%`, **`12.17x` max kernel slowdown**, `9.64x` max E2E slowdown) vs `Heuristic` `1.3544 ms` (`-3.95%` kernel, **`+10.92%` host** at `46.34 ms`, **`1.23x` max kernel slowdown**).
- **Large (`telemetry_off`)**: `Sequential` `9.3284 ms` kernel (`71.72 ms` host) vs `Concurrent` `9.3076 ms` (`+0.22%` kernel, `70.88 ms` host, **`33.18x` max kernel slowdown**, `10.70x` max E2E slowdown) vs `Heuristic` `9.3193 ms` (`+0.10%` kernel, `70.75 ms` host, **`0.99x` max kernel slowdown**, `1.03x` max E2E slowdown).

### C. Overhead Decomposition (`telemetry_on` vs `telemetry_off`)
- `scheduling_overhead_ms`: `0.002–0.007 ms` (`Sequential`/`Concurrent`), `0.089–0.168 ms` (`Heuristic`).
- `execution_overhead_ms`: `0.041–0.248 ms` (stream pool setup/destruction).
- `telemetry_overhead_ms`: **`28.15–41.10 ms`** (NVML init/shutdown + thread `join()` on Windows `15.6 ms` timer tick).

### D. Heuristic Threshold Sensitivity (`results/phase6/sensitivity_summary.csv`)
- Across `max_slowdown` in `{1.15, 1.25, 1.35, 1.50}`:
  - `small` accepted `1` pair (`matmul+reduction`) at all 4 limits; `medium` accepted `1` pair (`conv2d+vecadd`) at all 4 limits; `large` rejected all `6` pairs (`0` accepted) at all 4 limits.
  - Raising `min_improvement` to `10.0%` caused `small` and `medium` to reject all pairs (`0` accepted).
  - **Predicted vs Actual Disagreements**: Occurred in `small` (calibration predicted `+5.06%` batch kernel gain vs evaluation `-24.8%` to `-36.1%` because calibration `reduction_small` solo average `0.0882 ms` included a `0.244 ms` outlier) and `medium` at `max_slowdown=1.25` (actual `1.3247x` exceeded `1.25x` due to WDDM/GPU clock variance).

## 7. Graphs and Analysis
All seven plots are saved under `results/phase6/plots/`:
- [01_scheduler_execution_time.png](file:///C:/Users/User/GPU-scheduler/results/phase6/plots/01_scheduler_execution_time.png)
- [02_pairwise_slowdown_comparison.png](file:///C:/Users/User/GPU-scheduler/results/phase6/plots/02_pairwise_slowdown_comparison.png)
- [03_makespan_improvement_by_pair.png](file:///C:/Users/User/GPU-scheduler/results/phase6/plots/03_makespan_improvement_by_pair.png)
- [04_throughput_comparison.png](file:///C:/Users/User/GPU-scheduler/results/phase6/plots/04_throughput_comparison.png)
- [05_gpu_utilization_over_time.png](file:///C:/Users/User/GPU-scheduler/results/phase6/plots/05_gpu_utilization_over_time.png)
- [06_vram_consumption_comparison.png](file:///C:/Users/User/GPU-scheduler/results/phase6/plots/06_vram_consumption_comparison.png)
- [07_heuristic_threshold_sensitivity.png](file:///C:/Users/User/GPU-scheduler/results/phase6/plots/07_heuristic_threshold_sensitivity.png)

## 8. Key Findings
1. **Compute vs. Memory Characterization**: `matmul` is compute-intensive (`AI = 42.7–341.3 FLOP/B`, up to `2077 GFLOP/s` calculated), `vecadd` and `reduction` are memory-bandwidth-intensive (`AI = 0.08–0.25 FLOP/B`, `vecadd_medium` reaching `442.65 GB/s` calculated effective bandwidth), and `conv2d` is mixed (`AI = 2.25–12.25 FLOP/B`, `42` regs/thread, `83.33%` theoretical occupancy).
2. **SM Saturation Causes Severe Tail Contention**: On `large` grids (`1,024–65,535` blocks on 36 SMs), uncontrolled concurrency delivers `< 1.2%` makespan change while inflicting up to **`33.18x` kernel slowdown** and **`10.94x` E2E slowdown**.
3. **Size-Dependent Compatibility**: Small/medium grids with complementary profiles (`matmul_small + reduction_small`, `conv2d_medium + vecadd_medium`) show measurable kernel-level overlap benefit (`+6.59%` and `+7.03%`), whereas large SM-saturating grids lose compatibility.
4. **Heuristic Value**: The primary benefit of `HeuristicScheduler` on this workload suite is **latency protection and tail-slowdown avoidance** (`<= 1.23x` on `medium`, `<= 0.99x` on `large` vs `12.17x–33.18x` uncontrolled), rather than large batch speedup on already-saturating kernels.
5. **Throughput vs. Individual Latency**: Even when concurrent batch E2E makespan improves slightly (`+1.18%`–`+3.16%`), individual workload E2E completion times slow down (`1.9x`–`10.9x`) because all concurrent streams queue behind shared WDDM/DMA resources.

## 9. Limitations
- **Windows WDDM & Pageable Host Memory**: Pageable `std::vector` buffers and a single async copy engine (`asyncEngineCount = 1`) serialize PCIe transfers and add occasional OS scheduling jitter.
- **NVML Sampling Lag & Overhead**: Driver-windowed NVML utilization lags sub-10 ms kernels, and Windows `15.6 ms` timer resolution adds `28–41 ms` thread-join overhead when telemetry is enabled.
- **Static Calibration Sensitivity**: One calibration outlier (`reduction_small`) shifted predicted vs. actual makespan ratios on sub-0.2 ms kernels.
- **Nsight Compute Counters**: Hardware SM/DRAM counter verification remained blocked by `ERR_NVGPUCTRPERM`.

## 10. Future Improvements
- Pinned host memory (`cudaHostAlloc`) to test genuine H2D/kernel/D2H pipeline overlap.
- Median-based or trimmed-mean calibration baselines to harden predictions against single-rep WDDM outliers.
- Under-provisioned/small-grid multi-tenant kernels (e.g., `< 36` blocks) where SM spatial sharing is physically unsaturated.
- Enabling GPU performance counters to cross-validate `ERR_NVGPUCTRPERM`-blocked Nsight Compute metrics.
