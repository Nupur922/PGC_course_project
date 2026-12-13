# Final Experimental Research Report

**Project:** Performance-Aware GPU Workload Co-location and Execution Management  
**Central Research Question:**  
> *How can workload profiling and measured performance interference be used to make better co-location and execution decisions for multiple CUDA workloads sharing a single GPU?*

---

## 1. Metric Provenance & Scientific Distinctions

To maintain strict empirical transparency, all reported values fall into four explicit categories:
1. **Measured Values**: CUDA Event kernel/H2D/D2H durations, CUDA Event overlap intervals `[s_i, e_i]`, host `steady_clock` wall-clock timings, `cudaMemGetInfo` device VRAM snapshots, `cudaFuncGetAttributes` register/shared-memory counts, and NVML device-level utilization/power/temperature samples.
2. **Calculated Estimates**: Workload-exclusive buffer bytes (`estimated_vram_bytes`), algorithmic FLOP and unique global-byte counts, operational intensity ($\text{AI} = \text{FLOPs} / \text{Unique Bytes}$), effective GFLOP/s, effective DRAM bandwidth (GB/s), slowdowns, interference %, and compatibility scores.
3. **Theoretical Values**: `cudaOccupancyMaxActiveBlocksPerMultiprocessor` occupancy upper bounds (`theoretical_occupancy_pct`). *(Not claimed as hardware achieved occupancy.)*
4. **Hypotheses / Explanations**: Physical interpretations attributing observed contention to SM wave saturation, shared memory/register pressure, single DMA engine serialization, and Windows WDDM scheduling.
5. **Unavailable Counters**: Live Nsight Compute SM/DRAM hardware counters remained blocked on this machine by `ERR_NVGPUCTRPERM` and were never fabricated.

---

## 2. Solo Workload Characteristics (Phase 3 & Phase 6 Calibration)

From [results/profiling_results.csv](file:///C:/Users/User/GPU-scheduler/results/profiling_results.csv) and `results/phase6/calibration/*/profiling_results.csv` (`2` warmups, `10` reps, `100%` CPU-validated):

| Workload (Medium / Large) | Regs / Thread | Static Smem / Block | Theo. Occ. (%) | Calc. AI (FLOP/B) | Measured Kernel Avg (ms) | Calc. Eff. GFLOP/s | Calc. Eff. DRAM BW (GB/s) | Evidence-Based Classification |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `matmul_medium` (`1024³`) | `38` | `2048 B` | `100.00%` | `170.67` | `1.0630` | `2020.24` | `11.84` | Compute-intensive candidate |
| `matmul_large` (`2048³`) | `38` | `2048 B` | `100.00%` | `341.33` | `8.2713` | `2077.04` | `6.09` | Compute-intensive candidate |
| `conv2d_medium` (`1024² * 5²`) | `42` | `0 B` | `83.33%` | `6.25` | `0.0602` | `870.38` | `139.26` | Mixed compute/memory candidate |
| `conv2d_large` (`2048² * 7²`) | `42` | `0 B` | `83.33%` | `12.25` | `0.3946` | `1041.65` | `85.03` | Mixed compute/memory candidate |
| `vecadd_medium` (`4.19M`) | `14` | `0 B` | `100.00%` | `0.08` | `0.1137` | `36.89` | `442.65` | Memory-bandwidth-intensive candidate |
| `vecadd_large` (`16.78M`) | `14` | `0 B` | `100.00%` | `0.08` | `0.5336` | `31.44` | `377.29` | Memory-bandwidth-intensive candidate |
| `reduction_medium` (`4.19M+3`) | `20` | `2048 B` | `100.00%` | `0.25` | `0.0988` | `42.47` | `169.94` | Memory-bandwidth-intensive candidate |
| `reduction_large` (`16.78M+3`) | `20` | `2048 B` | `100.00%` | `0.25` | `0.3051` | `54.99` | `220.00` | Memory-bandwidth-intensive candidate |

---

## 3. Pairwise Interference Across Workload Tiers (18 Pairs, `results/phase6/all_pairwise_summary.csv`)

Every pair demonstrated genuine hardware kernel overlap (`hardware_overlap_observed = 1`) and validated `PASS`:

- **Small Tier (`5.26 MiB` total batch exclusive VRAM)**:
  - `matmul_small + reduction_small`: **Beneficial on both boundaries** — `+6.59%` kernel improvement (`0.1465 -> 0.1369 ms`, slowdowns `0.916x` & `0.635x`, score `1.169`) and `+33.25%` E2E improvement (`1.056 -> 0.705 ms`, score `1.154`).
  - `matmul_small + conv2d_small`: `+26.40%` E2E improvement, `-102.48%` kernel loss due to stream-barrier latency exceeding `0.0069 ms` `conv2d_small`.
- **Medium Tier (`84.01 MiB` total batch exclusive VRAM)**:
  - `conv2d_medium + vecadd_medium`: **Beneficial on kernel boundary** — `+7.03%` kernel improvement (`0.2026 -> 0.1884 ms`, slowdowns `1.124x` & `0.794x`, score `0.957`), though E2E `conv2d_medium` slowed `5.14x` behind `vecadd_medium` H2D/D2H transfers on the single async copy engine.
  - `matmul_medium + reduction_medium`: `reduction_medium` suffered **`11.54x`** kernel slowdown (`-0.03%` makespan change).
- **Large Tier (`336.01 MiB` total batch exclusive VRAM)**:
  - **0/6 pairs** satisfied the `1.35x` slowdown + `5%` improvement policy.
  - `matmul_large + reduction_large`: `reduction_large` slowed **`31.58x`** (`0.277 -> 8.746 ms`) with `-4.01%` kernel makespan loss.
  - `vecadd_large + reduction_large`: `+8.23%` kernel makespan gain, **but** `reduction_large` suffered `2.47x` slowdown (rejected by fairness limit).

---

## 4. Scheduler Comparison (`results/phase6/batch_comparison_summary.csv`)

| Tier (Telemetry) | Strategy | Kernel Makespan (ms) | Host Makespan (ms) | Kernel Slowdown (Avg / Max) | E2E Slowdown (Avg / Max) | Peak Device VRAM (MiB) | Co-located / Rejected Pairs |
|---|---|---:|---:|---|---|---:|---|
| Small (`ON`) | Sequential | `0.1452` | `39.25` | `0.83x` / `0.96x` | `0.97x` / `1.07x` | `1140.56` | `0 / 0` |
| Small (`ON`) | Concurrent | `0.1843` (`-26.97%`) | `38.01` (`+3.16%`) | `1.84x` / `4.66x` | `2.76x` / `3.30x` | `1144.56` | `all 4` |
| Small (`ON`) | Heuristic | `0.1817` (`-25.12%`) | `43.30` (`-10.30%`) | `0.87x` / `0.99x` | `1.11x` / `1.36x` | `1140.56` | `1 / 1` |
| Medium (`ON`) | Sequential | `1.3030` | `52.02` | `0.89x` / `1.03x` | `0.96x` / `0.99x` | `1184.56` | `0 / 0` |
| Medium (`ON`) | Concurrent | `1.4569` (`-11.81%`) | `53.23` (`-2.33%`) | `5.07x` / **`12.17x`** | `5.84x` / `9.64x` | `1224.56` | `all 4` |
| Medium (`ON`) | Heuristic | `1.3544` (`-3.95%`) | `46.34` (`+10.92%`) | `1.01x` / `1.23x` | `2.21x` / `5.71x` | `1194.56` | `1 / 1` |
| Large (`OFF`) | Sequential | `9.3284` | `71.72` | `0.93x` / `0.99x` | `1.01x` / `1.03x` | `1328.56` | `0 / 0` |
| Large (`OFF`) | Concurrent | `9.3076` (`+0.22%`) | `70.88` (`+1.18%`) | `12.66x` / **`33.18x`** | `5.50x` / `10.70x` | `1476.56` | `all 4` |
| Large (`OFF`) | Heuristic | `9.3193` (`+0.10%`) | `70.75` (`+1.36%`) | `0.93x` / `0.99x` | `0.99x` / `1.03x` | `1328.56` | `0 / 6` |

---

## 5. Overhead Decomposition & Sensitivity Analysis

- **Overhead Isolation (`telemetry_on` vs `telemetry_off`)**:
  - `scheduling_overhead_ms`: `0.002–0.007 ms` (`Sequential`/`Concurrent`), `0.089–0.168 ms` (`Heuristic`)
  - `execution_overhead_ms`: `0.041–0.248 ms` (RAII stream pool creation/teardown)
  - `telemetry_overhead_ms`: `28.15–41.10 ms` (NVML init/shutdown + background thread `join()` waiting on Windows `15.625 ms` timer ticks)
- **Threshold Sensitivity (`results/phase6/sensitivity_summary.csv`)**:
  - `max_slowdown` (`1.15x`–`1.50x` at `min_imp=5%`) admitted `1` pair on `small`, `1` pair on `medium`, and `0` pairs on `large`. Raising `min_imp` to `10.0%` rejected all pairs across all 3 tiers.
  - **Prediction vs. Actual Discrepancy**: On `small`, calibration predicted `+5.06%` batch kernel improvement (`0.1813` vs `0.1910 ms` solo sum) because calibration's `reduction_small` solo mean (`0.0882 ms`) included a `0.244 ms` outlier, whereas evaluation sequential ran `0.1452 ms` (`-24.8%` to `-36.1%` vs sequential). On `medium` at `1.25x`, WDDM jitter pushed `actual_max_kernel_slowdown` to `1.325x`.

---

## 6. Academic Research Contributions

1. **Problem Addressed**: Preventing destructive single-GPU resource contention and tail-latency spikes when co-locating heterogeneous CUDA workloads on one shared GPU.
2. **Why Uncontrolled Co-location Is Harmful**: On RTX 5060 Ti (36 SMs), large grids saturate SMs; uncontrolled 4-way concurrency degraded kernel makespan on small/medium tiers and caused **`12.17x–33.18x` kernel slowdowns** and **`9.64x–10.70x` E2E slowdowns** on short co-located kernels.
3. **Why Compatibility Matters**: Resource interference depends heavily on operational intensity, register/shared-memory pressure, grid size, and DMA engine contention—some small/medium pairs overlap constructively (`+6.59%`, `+7.03%`), while large SM-saturating pairs contend severely.
4. **Pairwise Compatibility Analysis**: Measures all $\binom{N}{2}$ pairs under alternating submission order with common-origin CUDA Events (`[s_i, e_i]`) to verify hardware overlap and compute $\text{CompatibilityScore} = \frac{(T_A + T_B)/T_{AB}}{\max(\text{Slowdown}_A, \text{Slowdown}_B)}$.
5. **Performance-Aware Heuristic Decision Logic**: Uses held-out calibration profiles, free-VRAM headroom checks, `max_slowdown` fairness bounds, and `min_improvement` thresholds to greedily pair compatible workloads and fall back sequentially otherwise.
6. **Latency Protection**: Preserves `<= 1.23x` (`medium`) and `<= 1.00x` (`large`) max kernel slowdown vs `12.17x–33.18x` in uncontrolled concurrency.
7. **What Experiments Demonstrate**: Throughput or slight E2E makespan gains (`+1.18%`–`+3.16%`) do not imply lower individual latency; workload-aware admission primarily safeguards tail latency and identifies when sequential execution is strictly superior.
8. **Unresolved Aspects**: Calibration outlier sensitivity on sub-0.2 ms kernels, WDDM/pageable-memory transfer serialization, pairwise-only scope (does not directly model 3-way/4-way multi-tenant interference), and restricted `ERR_NVGPUCTRPERM` hardware counters.
