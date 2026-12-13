# Experiment Reproduction & Demonstration Guide

This guide allows a fresh evaluator to rebuild the project, verify all unit/integration tests, reproduce Phase 6 experiments, and walk through the 10-step evaluation demonstration.

> **Important Note on Original Results:**  
> Original Phase 6 research outputs used in [docs/final_experimental_report.md](file:///C:/Users/User/GPU-scheduler/docs/final_experimental_report.md) are preserved under `results/phase6/`. When running demonstration or verification commands, write to `results/demo/` so the archived Phase 6 dataset is not overwritten.

---

## 1. Hardware & Software Requirements

- **GPU**: Single NVIDIA GeForce RTX 5060 Ti (16 GB VRAM, Compute Capability `12.0` / `sm_120`, WDDM driver `610.88`)
- **CPU / RAM / OS**: Intel Core i5-13400, 32 GB RAM, Windows 11 Pro 64-bit (Build `26300`)
- **CUDA Toolkit**: `13.4` (`nvcc 13.4.92`, `nvml.h` present)
- **Compiler & Build Tools**: Visual Studio 2022 Build Tools (`MSVC 19.44.35230.0`), CMake `3.31.6`, Ninja `1.12.1`
- **Python (for Phase 6/7 analysis)**: Python `3.11.9` with `numpy 2.4.6` and `matplotlib 3.11.2`

---

## 2. Clean Build & CTest Commands

From the repository root `C:\Users\User\GPU-scheduler`:

```bat
rmdir /s /q build 2>nul
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build
ctest --test-dir build --output-on-failure -V
```

**Expected CTest Output:** `5/5` tests pass (`foundation_tests`, `workload_tests`, `profiler_tests`, `scheduler_tests`, `execution_tests`).

---

## 3. Reproducing Phase 6 Experiments & Plots

```powershell
# Runs calibration (solo + 18 pairs), alternating-order evals, --no-telemetry runs, and sensitivity sweeps
powershell -ExecutionPolicy Bypass -File .\experiments\run_phase6_experiments.ps1

# Aggregates CSV/JSON summaries and regenerates all 7 PNG figures
python analysis\analyze_results.py
python analysis\generate_graphs.py
```

**Expected Output Files:**
- `results/phase6/all_pairwise_summary.csv`
- `results/phase6/batch_comparison_summary.csv`
- `results/phase6/sensitivity_summary.csv`
- `results/phase6/telemetry_summary.csv`
- `results/phase6/plots/01_*.png` through `07_*.png`

---

## 4. Ten-Step Final Demonstration Sequence

Run each step from `C:\Users\User\GPU-scheduler` (using `--output-dir results\demo\...` to preserve `results\phase6\`):

### Step 1: GPU Detection & Telemetry Check
```powershell
.\build\gpu_manager.exe --device-info
```
**What to observe:** Detects `NVIDIA GeForce RTX 5060 Ti`, Compute Capability `12.0`, `36` SMs, `32.00 MiB` L2 cache, `16310.56 MiB` total VRAM, `Concurrent kernels: supported`, `Async copy engines: 1`, and live NVML status (`driver 610.88`, temperature, power draw).

### Step 2: Individual CUDA Workload Execution
```powershell
.\build\gpu_manager.exe --workload matmul --m 1024 --k 1024 --n 1024 --warmup 2 --reps 5
.\build\gpu_manager.exe --workload conv2d --height 1024 --width 1024 --kh 5 --kw 5 --warmup 2 --reps 5
.\build\gpu_manager.exe --workload vecadd --elements 16777216 --warmup 2 --reps 5
.\build\gpu_manager.exe --workload reduction --elements 16777219 --warmup 2 --reps 5
```
**What to observe:** Separate `Alloc`, `H2D`, `Kernel` (CUDA Event with min/max/stddev), `D2H`, `Free`, and `End-to-End` timings, kernel register/shared-memory attributes, and `Validation status: PASS` against CPU references.

### Step 3: Solo Profiling
```powershell
.\build\gpu_manager.exe --profile --config experiments\phase6_medium.csv --warmup 2 --reps 10 --output-dir results\demo\profile_medium
```
**What to observe:** Solo baselines, calculated operational intensity / effective GFLOP/s / effective DRAM GB/s, evidence-based classifications, and exported `profiling_results.csv` + `gpu_telemetry.csv`.

### Step 4: Sequential Scheduling (`ExecutionManager`)
```powershell
.\build\gpu_manager.exe --exec sequential --config experiments\phase6_large.csv --warmup 2 --reps 10 --no-telemetry --profile-csv results\phase6\calibration\large\profiling_results.csv --run-id demo_large_seq --output-dir results\demo\large_seq
```
**What to observe:** All 4 workloads run sequentially on `stream_0`, `Hardware overlap obs.: NO`, `Kernel slowdown` near `1.0x`, `All validated: PASS`.

### Step 5: Uncontrolled Concurrent Scheduling (`ExecutionManager`)
```powershell
.\build\gpu_manager.exe --exec concurrent --config experiments\phase6_large.csv --warmup 2 --reps 10 --no-telemetry --profile-csv results\phase6\calibration\large\profiling_results.csv --run-id demo_large_conc --output-dir results\demo\large_conc
```
**What to observe:** Distinct non-blocking CUDA streams (`stream_0`..`stream_3`), `Hardware overlap obs.: YES`, severe tail kernel slowdown (`~30x+` on `reduction_large`) and elevated `host_total` (`~68 ms` for all 4 workloads).

### Step 6: Performance-Aware Heuristic Scheduling (`ExecutionManager`)
```powershell
.\build\gpu_manager.exe --exec heuristic --config experiments\phase6_large.csv --warmup 2 --reps 10 --no-telemetry --profile-csv results\phase6\calibration\large\profiling_results.csv --compat-csv results\phase6\calibration\large\compatibility_matrix.csv --run-id demo_large_heur --output-dir results\demo\large_heur
```
**What to observe:** Inspect `results\demo\large_heur\execution_report.json` (`decisions` array). All 6 large pairs are rejected (`REJECT_PAIR`) for exceeding `1.35x` slowdown, so all 4 execute safely on `stream_0` with `max_kernel_slowdown ~ 1.0x`.

### Step 7: Beneficial Small/Medium Co-location Example
```powershell
.\build\gpu_manager.exe --exec heuristic --config experiments\phase6_small.csv --warmup 2 --reps 10 --no-telemetry --profile-csv results\phase6\calibration\small\profiling_results.csv --compat-csv results\phase6\calibration\small\compatibility_matrix.csv --run-id demo_small_heur --output-dir results\demo\small_heur
.\build\gpu_manager.exe --exec heuristic --config experiments\phase6_medium.csv --warmup 2 --reps 10 --no-telemetry --profile-csv results\phase6\calibration\medium\profiling_results.csv --compat-csv results\phase6\calibration\medium\compatibility_matrix.csv --run-id demo_medium_heur --output-dir results\demo\medium_heur
```
**What to observe:** `Hardware overlap obs.: YES`. In `small`, `matmul_small` (`stream_0`) and `reduction_small` (`stream_1`) co-locate (`max_kernel_slowdown < 1.0x`). In `medium`, `conv2d_medium` (`stream_0`) and `vecadd_medium` (`stream_1`) co-locate (`avg_kernel_slowdown ~ 1.02x`).

### Step 8: Harmful Large Co-location Example (Pairwise)
```powershell
.\build\gpu_manager.exe --mode pairwise --config experiments\phase6_large.csv --warmup 2 --reps 5 --output-dir results\demo\large_pairwise
```
**What to observe:** `[matmul_large+reduction_large]` exhibits hardware overlap (`~8.4 ms`) while `reduction_large` slows down `~31x` (`Beneficial: kernel=NO, e2e=NO`).

### Step 9: Heuristic Rejecting Unsuitable Pairs
Inspect `decisions` in `results\demo\large_heur\execution_report.json` (generated in Step 6): every pair reports `REJECT_PAIR` with exact predicted slowdowns exceeding `1.350`, followed by `SEQUENTIAL` fallbacks.

### Step 10: Generated Logs & Performance Graphs
Inspect:
- Execution logs: `results\demo\large_heur\execution_records.csv` & `execution_report.json`
- Archived Phase 6 summaries & 7 plots: `results\phase6\all_pairwise_summary.csv`, `batch_comparison_summary.csv`, `sensitivity_summary.csv`, and `results\phase6\plots\01_*.png`–`07_*.png`

---

## 5. Expected Run-to-Run Variance Notes

Exact millisecond figures may vary slightly across runs due to:
- **Windows WDDM display preemption** (`dwm.exe` sharing GPU memory/compute on the primary display adapter)
- **GPU Boost clock & thermal state transitions**
- **Pageable host memory staging** (`std::vector<float>` transfers)
- **Windows `15.625 ms` default timer tick** affecting NVML background telemetry sampling intervals and `telemetry_overhead_ms`
