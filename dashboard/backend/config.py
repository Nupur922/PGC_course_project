"""Paths, exact workload specifications, and CLI integration constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DASHBOARD_ROOT: Path = PROJECT_ROOT / "dashboard"
DEFAULT_EXE_PATH: Path = PROJECT_ROOT / "build" / "gpu_manager.exe"

EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
PHASE6_DIR: Path = RESULTS_DIR / "phase6"
DEMO_DIR: Path = RESULTS_DIR / "demo"
DASHBOARD_RUNS_DIR: Path = RESULTS_DIR / "dashboard_runs"
LOGS_DIR: Path = DASHBOARD_RUNS_DIR / "_logs"

TIER_CONFIG_FILES: Dict[str, Path] = {
    "Small": EXPERIMENTS_DIR / "phase6_small.csv",
    "Medium": EXPERIMENTS_DIR / "phase6_medium.csv",
    "Large": EXPERIMENTS_DIR / "phase6_large.csv",
}

CALIBRATION_DIRS: Dict[str, Path] = {
    "Small": PHASE6_DIR / "calibration" / "small",
    "Medium": PHASE6_DIR / "calibration" / "medium",
    "Large": PHASE6_DIR / "calibration" / "large",
}


@dataclass(frozen=True)
class WorkloadPreset:
    key: str
    display_name: str
    description: str
    characteristics: str
    tier_params: Dict[str, Dict[str, int]]


WORKLOAD_SPECS: Dict[str, WorkloadPreset] = {
    "matmul": WorkloadPreset(
        key="matmul",
        display_name="Matrix Multiplication",
        description="C(M x N) = A(M x K) * B(K x N) using 16x16 shared-memory tiled CUDA SGEMM.",
        characteristics="Compute-intensive candidate (AI: 42.7-341.3 FLOP/B, 38 regs/thread, 2048 B shared mem).",
        tier_params={
            "Small": {"m": 256, "k": 256, "n": 256},
            "Medium": {"m": 1024, "k": 1024, "n": 1024},
            "Large": {"m": 2048, "k": 2048, "n": 2048},
        },
    ),
    "conv2d": WorkloadPreset(
        key="conv2d",
        display_name="2D Convolution",
        description="2D spatial filtering with zero-padded boundary handling across configurable filter sizes.",
        characteristics="Mixed compute/memory candidate (AI: 2.25-12.25 FLOP/B, 42 regs/thread, 83.3% theoretical occ.).",
        tier_params={
            "Small": {"height": 256, "width": 256, "kh": 3, "kw": 3},
            "Medium": {"height": 1024, "width": 1024, "kh": 5, "kw": 5},
            "Large": {"height": 2048, "width": 2048, "kh": 7, "kw": 7},
        },
    ),
    "vecadd": WorkloadPreset(
        key="vecadd",
        display_name="Vector Addition",
        description="Element-wise C[i] = A[i] + B[i] using a 256-thread grid-stride CUDA kernel.",
        characteristics="Memory-bandwidth-intensive candidate (AI: 0.083 FLOP/B, 14 regs/thread, 0 B shared mem).",
        tier_params={
            "Small": {"elements": 262144},
            "Medium": {"elements": 4194304},
            "Large": {"elements": 16777216},
        },
    ),
    "reduction": WorkloadPreset(
        key="reduction",
        display_name="Parallel Reduction",
        description="Two-stage double-accumulated tree sum supporting non-power-of-two array lengths.",
        characteristics="Memory-bandwidth-intensive candidate (AI: 0.250 FLOP/B, 20 regs/thread, 2048 B shared mem).",
        tier_params={
            "Small": {"elements": 262147},
            "Medium": {"elements": 4194307},
            "Large": {"elements": 16777219},
        },
    ),
}

SCHEDULER_STRATEGIES: Dict[str, str] = {
    "sequential": "Sequential Scheduler",
    "concurrent": "Concurrent Scheduler",
    "heuristic": "Performance-Aware Heuristic Scheduler",
}

DEFAULT_HEURISTIC_POLICY: Dict[str, object] = {
    "max_slowdown": 1.35,
    "min_improvement": 5.0,
    "vram_margin": 0.10,
    "metric": "kernel",
}

PAIR_DISPLAY_ORDER: List[str] = [
    "matmul+conv2d",
    "matmul+vecadd",
    "matmul+reduction",
    "conv2d+vecadd",
    "conv2d+reduction",
    "vecadd+reduction",
]
