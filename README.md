# Performance-Aware GPU Workload Co-location and Execution Management

An application-level CUDA C++ profiling, interference-analysis, scheduling, and execution-management system for a **single NVIDIA GeForce RTX 5060 Ti (16 GB VRAM, Compute Capability 12.0)** GPU.

**Central Research Question:**
> *How can workload profiling and measured performance interference be used to make better co-location and execution decisions for multiple CUDA workloads sharing a single GPU?*

---

## Project Scope

- **Single physical GPU**: All scheduling, memory checks, stream coordination, and telemetry target one NVIDIA RTX 5060 Ti GPU.
- **Application-level coordination**: Controls workload admission, stream assignment, ordering, and synchronization via CUDA Runtime API (`cudaStreamNonBlocking`, CUDA Events, `cudaMemGetInfo`) and NVML. Hardware thread-block scheduling onto SMs remains under the NVIDIA driver and GPU hardware.
- **Core stack**: CUDA C++17, C++17, CMake `3.31.6`, Ninja `1.12.1`, Visual Studio 2022 Build Tools (`MSVC 19.44`), Python `3.11.9` (`numpy`, `matplotlib`) for post-execution analysis.

---

## Visual Results & Dashboard Showcase

### 1. Live Interactive Dashboard (`http://localhost:8505`)

Launch locally on Windows with [`run_dashboard.bat`](run_dashboard.bat) (`dashboard\.venv\Scripts\streamlit.exe run dashboard/app.py`):

#### Overview & Live Device Telemetry
Shows live NVML hardware telemetry (VRAM usage, GPU/memory utilization, temperature, power), architecture/CTest status (`5/5 Passed`), and the four implemented CUDA workloads.

![Overview Dashboard](docs/images/dashboard_overview.png)

#### Live GPU Monitor
Polls whole-device NVML metrics (`nvidia-ml-py`) and plots GPU compute utilization, memory controller activity, VRAM occupancy, board power draw (W), and core temperature (°C) over time.

![Live GPU Monitor](docs/images/dashboard_gpu_monitor.png)

#### Scheduler Comparison & Heuristic Policy Controls
Provides one-click execution across **Sequential**, **Uncontrolled Concurrent**, and **Performance-Aware Heuristic** schedulers using identical tier configurations, warm-ups, and repetitions.

![Compare Schedulers](docs/images/dashboard_compare_schedulers.png)

#### Custom Workload Lab
Supports uploading custom CSV matrices/vectors or grayscale images (`[0, 1]` normalized or `[0, 255]` raw), validating inputs against GPU VRAM, exporting little-endian binary buffers to `gpu_manager.exe`, and checking CPU-vs-GPU correctness.

![Custom Workload Lab](docs/images/dashboard_custom_lab.png)

#### Research Results & Execution Logs
Displays archived Phase 6 benchmark comparisons (makespan and log-scale worst-case slowdown) alongside structured live/historical run logs with downloadable CSV and JSON reports.

![Research Results](docs/images/dashboard_research_results.png)

![Execution Logs](docs/images/dashboard_execution_logs.png)

---

### 2. Phase 6 Experimental Plots (`results/phase6/plots/`)

#### Pairwise Worst-Case Kernel Slowdown (Log Scale)
Compares worst-case per-workload slowdown (`T_shared / T_solo`) across all six workload pairs and tiers against the `1.35x` heuristic slowdown limit.

![Pairwise Slowdown Comparison](results/phase6/plots/02_pairwise_slowdown_comparison.png)

#### Pairwise Makespan Improvement vs. Sequential Execution
Separates kernel-only vs. end-to-end makespan changes against the `5%` minimum predicted improvement threshold.

![Pairwise Makespan Improvement](results/phase6/plots/03_makespan_improvement_by_pair.png)

#### Heuristic Slowdown Threshold Sensitivity (`1.15x` to `1.50x`)
Evaluates accepted pair count, makespan change, and actual maximum slowdown across threshold sweeps.

![Heuristic Threshold Sensitivity](results/phase6/plots/07_heuristic_threshold_sensitivity.png)

---

## Documentation Index

- **[docs/final_architecture.md](file:///C:/Users/User/GPU-scheduler/docs/final_architecture.md)** — Complete architecture, Mermaid system/sequence diagrams, module table, and CSV/JSON schemas.
- **[docs/final_experimental_report.md](file:///C:/Users/User/GPU-scheduler/docs/final_experimental_report.md)** — Consolidated Phase 3–6 research results, metric provenance, and academic contributions.
- **[docs/reproduction_guide.md](file:///C:/Users/User/GPU-scheduler/docs/reproduction_guide.md)** — Full clean-build, CTest, Phase 6 reproduction, and 10-step evaluator demonstration sequence.
- **[docs/limitations_and_future_work.md](file:///C:/Users/User/GPU-scheduler/docs/limitations_and_future_work.md)** — Hardware/WDDM/telemetry/heuristic limitations and future research directions.
- **[DEVELOPMENT_LOG.md](file:///C:/Users/User/GPU-scheduler/DEVELOPMENT_LOG.md)** — Chronological Phases 0–7 development record.

---

## Quick Start (Windows / MSVC 19.44 + Ninja)

### 1. Build
```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build
```

### 2. Run Automated Tests (5 CTest Suites)
```bat
ctest --test-dir build --output-on-failure -V
```

### 3. Essential CLI Commands
```powershell
# Device detection & NVML check
.\build\gpu_manager.exe --device-info

# Run any CUDA workload independently (matmul, conv2d, vecadd, reduction)
.\build\gpu_manager.exe --workload matmul --m 1024 --k 1024 --n 1024 --warmup 2 --reps 5

# Solo profiling (exports profiling_results.csv & gpu_telemetry.csv)
.\build\gpu_manager.exe --profile --config experiments\workload_config.csv --output-dir results\demo\profile

# Pairwise interference & compatibility matrix (6 unique pairs)
.\build\gpu_manager.exe --mode pairwise --config experiments\phase6_medium.csv --warmup 2 --reps 10 --output-dir results\demo\pairwise

# Centralized ExecutionManager (sequential, concurrent, or heuristic)
.\build\gpu_manager.exe --exec heuristic --config experiments\phase6_large.csv --warmup 2 --reps 10 --no-telemetry `
  --profile-csv results\phase6\calibration\large\profiling_results.csv `
  --compat-csv results\phase6\calibration\large\compatibility_matrix.csv `
  --run-id demo_large_heur --output-dir results\demo\large_heur
```

### 4. Custom External-Input CLI & Binary Format (Custom Workload Lab Step 1)

The C++/CUDA layer accepts validated external host buffers without altering any kernel implementation or scheduling policy:

- **Single-workload flags:**
  - `--input-a <bin>`: Little-endian `float32` input buffer A (MatMul `A`, Conv2D `input`, VecAdd `A`, Reduction `input`).
  - `--input-b <bin>`: Little-endian `float32` input buffer B (MatMul `B`, Conv2D `filter`, VecAdd `B`; disallowed for `reduction`).
  - `--output-bin <bin>`: Optional output binary export after execution (`float32` row-major array for `matmul`/`conv2d`/`vecadd`, `float64` scalar for `reduction`).
- **Batch manifest & calibration flags:**
  - `--custom-config <csv>`: 15-column custom manifest CSV extending the 12-column workload schema with `input_a_path,input_b_path,output_bin_path`.
  - `--custom-calibrate`: Measures solo baselines (`profiling_results.csv`) and pairwise interference (`compatibility_matrix.csv`) into `<output-dir>/calibration` before running `--exec`.

**Custom 15-column CSV manifest header:**
```csv
workload_id,workload_type,size_tier,m,k,n,height,width,kernel_height,kernel_width,num_elements,repetitions,input_a_path,input_b_path,output_bin_path
```
*(Relative `input_a_path` / `input_b_path` entries resolve relative to the manifest directory if not found from the current working directory.)*

**Binary buffer layout (little-endian):**
- **MatMul (`M x K * K x N`)**: `input_a` = `M*K` `float32` (row-major), `input_b` = `K*N` `float32` (row-major), `output` = `M*N` `float32`.
- **Conv2D (`H x W * KH x KW`)**: `input_a` = `H*W` `float32` (row-major), `input_b` = `KH*KW` `float32` (row-major), `output` = `H*W` `float32`.
- **VecAdd (`N` elements)**: `input_a` = `N` `float32`, `input_b` = `N` `float32`, `output` = `N` `float32`.
- **Reduction (`N` elements)**: `input_a` = `N` `float32`, `output` = `1` `float64` (`8` bytes).

```powershell
# Example single-workload runs with external binary inputs
.\build\gpu_manager.exe --workload matmul --m 128 --k 64 --n 128 --input-a inputs\a.bin --input-b inputs\b.bin --output-bin outputs\c.bin --warmup 2 --reps 5
.\build\gpu_manager.exe --workload conv2d --height 256 --width 256 --kh 3 --kw 3 --input-a inputs\img.bin --input-b inputs\flt.bin --output-bin outputs\conv.bin --warmup 2 --reps 5
.\build\gpu_manager.exe --workload vecadd --elements 1024 --input-a inputs\va.bin --input-b inputs\vb.bin --output-bin outputs\vc.bin --warmup 2 --reps 5
.\build\gpu_manager.exe --workload reduction --elements 1027 --input-a inputs\rd.bin --output-bin outputs\sum.bin --warmup 2 --reps 5

# Custom batch execution with live custom calibration
.\build\gpu_manager.exe --exec heuristic --custom-config custom_run\custom_workloads.csv --custom-calibrate --no-telemetry --warmup 2 --reps 5 --output-dir custom_run\heur_out
```

---

## Project Status

All **Phases 0–7** are complete, cleanly built (`0` warnings), verified (`5/5` CTest suites passing), and fully documented for evaluation and academic submission.
