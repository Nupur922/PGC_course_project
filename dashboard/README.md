# GPU Workload Scheduling & Performance Monitoring Dashboard

Interactive light-themed academic web dashboard for demonstrating **"Performance-Aware GPU Workload Co-location and Execution Management"** on a single physical **NVIDIA GeForce RTX 5060 Ti (16 GB)** GPU.

## Architecture & Separation of Concerns

- **Frontend (`dashboard/app.py`, `dashboard/pages/`, `dashboard/components/`)**: Streamlit + Plotly light academic UI with 7 modules (`Overview`, `Live GPU Monitor`, `Run Workloads`, `Custom Workload Lab`, `Compare Schedulers`, `Research Results`, `Execution Logs`).
- **Backend (`dashboard/backend/`)**:
  - `gpu_monitor.py`: Queries live NVML telemetry (`nvidia-ml-py`, with `nvidia-smi` fallback and graceful `UNAVAILABLE` handling) and static CUDA properties via `gpu_manager.exe --device-info`.
  - `executor.py`: Safely invokes the compiled `build/gpu_manager.exe` (`shell=False`, execution lock preventing concurrent runs, timeouts, input validation, unique output directories under `results/dashboard_runs/`).
  - `result_loader.py` & `analytics.py`: Strictly separates **LIVE HARDWARE TELEMETRY**, **LIVE CUDA EXECUTION**, and **HISTORICAL PHASE 3–6 DATA** (`results/phase6/`).

## Installation (Isolated Virtual Environment)

From the project root `C:\Users\User\GPU-scheduler`:

```bat
python -m venv dashboard\.venv
dashboard\.venv\Scripts\python.exe -m pip install -r dashboard\requirements.txt
```

## Startup

Run the launcher script from the project root:

```bat
run_dashboard.bat
```

Or launch directly:

```bat
dashboard\.venv\Scripts\streamlit.exe run dashboard\app.py --server.port 8501 --server.address localhost
```

Open **http://localhost:8501** in your browser.

## Testing

```bat
dashboard\.venv\Scripts\pytest.exe dashboard\tests\test_dashboard_backend.py -v
ctest --test-dir build --output-on-failure
```
