"""Autonomous Continuous Workload Feeder & Closed-Loop Scheduling Agent.

Continuously synthesizes validated CUDA custom workloads (MatMul, Conv2D,
VecAdd, Reduction), inspects live NVML VRAM/utilization, dispatches batches
safely through executor.py -> gpu_manager.exe, observes actual contention and
correctness outcomes, and maintains an online compatibility memory.
"""

from __future__ import annotations

import copy
import shutil
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.config import DASHBOARD_RUNS_DIR, DEFAULT_EXE_PATH, DEFAULT_HEURISTIC_POLICY
from backend.dataset_loader import (
    PRESET_CONV_KERNELS,
    CustomWorkloadSpec,
    DatasetValidationError,
    build_custom_conv2d_spec,
    build_custom_matmul_spec,
    build_custom_reduction_spec,
    build_custom_vecadd_spec,
    validate_vram_budget,
)
from backend.executor import (
    SubprocessExecutionResult,
    run_custom_scheduler_experiment,
)
from backend.gpu_monitor import poll_live_telemetry


AGENT_RUNS_DIR = DASHBOARD_RUNS_DIR / "_agent_batches"

AGENT_PROFILES: Dict[str, str] = {
    "mixed_heterogeneous": "Mixed Heterogeneous (Compute + Memory + Mixed)",
    "small_bursts": "Small Constructive Bursts (Micro-Batch Co-location)",
    "heavy_contention": "Heavy Contention Stress (SM-Saturating Grids)",
    "random_adaptive": "Alternating Adaptive Mix (Small -> Heavy Shifts)",
}

AGENT_MODES: Dict[str, str] = {
    "compare_all": "Benchmark & Verdict (Run All 3 Strategies)",
    "autonomous_adaptive": "Autonomous Adaptive Dispatch (Select Strategy + Adapt Limit)",
}

PIPELINE_PHASES: List[str] = [
    "PERCEIVE",
    "GENERATE",
    "ADMISSION_CHECK",
    "EXECUTE",
    "ANALYZE",
    "LEARN",
]


def _now_hms() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _dims_label(spec: CustomWorkloadSpec) -> str:
    if spec.workload_type == "matmul":
        return f"{spec.m}x{spec.k}*{spec.k}x{spec.n}"
    if spec.workload_type == "conv2d":
        return f"{spec.height}x{spec.width}*{spec.kernel_height}x{spec.kernel_width}"
    return str(spec.num_elements)


@dataclass
class AgentConfig:
    profile: str = "mixed_heterogeneous"
    dispatch_mode: str = "compare_all"
    max_batches: int = 5
    workloads_per_batch: int = 3
    interval_sec: float = 2.0
    warmup: int = 1
    reps: int = 2
    enable_telemetry: bool = False
    calibrate: bool = True
    zero_cal: bool = False
    max_slowdown: float = float(DEFAULT_HEURISTIC_POLICY["max_slowdown"])
    min_improvement: float = float(DEFAULT_HEURISTIC_POLICY["min_improvement"])
    vram_margin: float = float(DEFAULT_HEURISTIC_POLICY["vram_margin"])
    metric: str = str(DEFAULT_HEURISTIC_POLICY["metric"])
    seed: int = 42
    keep_recent_runs: int = 15


def generate_workload_batch(
    batch_idx: int,
    profile: str,
    count: int,
    seed: int = 42,
) -> List[CustomWorkloadSpec]:
    """Synthesizes `count` distinct custom float32 CUDA workload specs for batch `batch_idx`."""
    if profile not in AGENT_PROFILES:
        raise ValueError(f"Unsupported agent profile: {profile}")
    if count < 2 or count > 4:
        raise ValueError("workloads_per_batch must be between 2 and 4.")

    rng = np.random.default_rng(int(seed) + int(batch_idx) * 997)

    effective_profile = profile
    if profile == "random_adaptive":
        effective_profile = (
            "small_bursts"
            if batch_idx % 3 == 1
            else ("heavy_contention" if batch_idx % 3 == 2 else "mixed_heterogeneous")
        )

    if effective_profile == "small_bursts":
        mm_shapes = [(64, 64, 64), (96, 64, 96), (128, 128, 128)]
        cv_shapes = [(128, 128, 3), (192, 192, 3), (256, 256, 3)]
        vec_sizes = [65536, 131072, 262144]
        red_sizes = [65539, 131075, 262147]
    elif effective_profile == "heavy_contention":
        mm_shapes = [(512, 512, 512), (640, 640, 640), (768, 512, 768)]
        cv_shapes = [(512, 512, 5), (768, 768, 5), (1024, 1024, 5)]
        vec_sizes = [1048576, 2097152, 3145728]
        red_sizes = [1048579, 2097155, 3145731]
    else:  # mixed_heterogeneous
        mm_shapes = [(128, 128, 128), (256, 256, 256), (384, 256, 384)]
        cv_shapes = [(256, 256, 3), (384, 384, 3), (512, 512, 5)]
        vec_sizes = [262144, 524288, 786432]
        red_sizes = [262147, 524291, 786437]

    # Pick distinct workload types for clean pairwise diversity (plus 4th when count == 4)
    all_ops = ["matmul", "conv2d", "vecadd", "reduction"]
    chosen_ops = list(rng.choice(all_ops, size=count, replace=False))
    preset_names = list(PRESET_CONV_KERNELS.keys())

    specs: List[CustomWorkloadSpec] = []
    for idx, op in enumerate(chosen_ops):
        wid = f"ag_b{batch_idx}_{op}_{idx + 1}"
        if op == "matmul":
            m, k, n = mm_shapes[int(rng.integers(0, len(mm_shapes)))]
            a = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
            b = rng.uniform(-1.0, 1.0, size=(k, n)).astype(np.float32)
            specs.append(
                build_custom_matmul_spec(
                    wid,
                    a,
                    {"filename": f"synth_{wid}_a.csv", "source_kind": "agent_synth"},
                    b,
                    {"filename": f"synth_{wid}_b.csv", "source_kind": "agent_synth"},
                )
            )
        elif op == "conv2d":
            h, w, ksize = cv_shapes[int(rng.integers(0, len(cv_shapes)))]
            img = rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)
            pname = preset_names[int(rng.integers(0, len(preset_names)))]
            base_flt = PRESET_CONV_KERNELS[pname]
            if ksize == 5:
                flt = np.full((5, 5), 1.0 / 25.0, dtype=np.float32)
            else:
                flt = base_flt.astype(np.float32)
            specs.append(
                build_custom_conv2d_spec(
                    wid,
                    img,
                    {"filename": f"synth_{wid}_img.png", "source_kind": "agent_synth", "image_scaling": "normalized_0_1"},
                    flt,
                    {"filename": f"preset_{pname}", "source_kind": "agent_preset"},
                )
            )
        elif op == "vecadd":
            nel = int(vec_sizes[int(rng.integers(0, len(vec_sizes)))])
            va = rng.uniform(-5.0, 5.0, size=(nel,)).astype(np.float32)
            vb = rng.uniform(-5.0, 5.0, size=(nel,)).astype(np.float32)
            specs.append(
                build_custom_vecadd_spec(
                    wid,
                    va,
                    {"filename": f"synth_{wid}_a.csv", "source_kind": "agent_synth"},
                    vb,
                    {"filename": f"synth_{wid}_b.csv", "source_kind": "agent_synth"},
                )
            )
        else:  # reduction
            nel = int(red_sizes[int(rng.integers(0, len(red_sizes)))])
            vr = rng.uniform(-2.0, 2.0, size=(nel,)).astype(np.float32)
            specs.append(
                build_custom_reduction_spec(
                    wid,
                    vr,
                    {"filename": f"synth_{wid}.csv", "source_kind": "agent_synth"},
                )
            )
    return specs


class ContinuousWorkloadAgent:
    """Thread-safe autonomous workload generator and closed-loop scheduler monitor."""

    def __init__(self, exe_path: Path = DEFAULT_EXE_PATH) -> None:
        self._exe_path = exe_path
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._state: str = "IDLE"
        self._current_phase: str = "IDLE"
        self._current_batch: int = 0
        self._config: AgentConfig = AgentConfig()
        self._adaptive_slowdown_limit: float = float(DEFAULT_HEURISTIC_POLICY["max_slowdown"])
        self._started_at: str = ""
        self._updated_at: str = ""
        self._next_arrival_in_s: float = 0.0
        self._current_strategy_in_flight: str = ""
        self._error_message: str = ""

        self._current_telemetry: Dict[str, Any] = {}
        self._current_queue: List[Dict[str, Any]] = []
        self._batch_history: List[Dict[str, Any]] = []
        self._activity_log: Deque[Dict[str, Any]] = deque(maxlen=120)
        self._compatibility_memory: Dict[str, Dict[str, Any]] = {}
        self._batch_dirs: List[Path] = []

        self._totals: Dict[str, int] = {
            "batches_done": 0,
            "batches_failed": 0,
            "workloads_dispatched": 0,
            "validations_passed": 0,
            "validations_total": 0,
            "co_located_pairs": 0,
            "rejected_pairs": 0,
            "spikes_prevented": 0,
        }

    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def _log(self, phase: str, message: str, level: str = "INFO", batch_idx: Optional[int] = None) -> None:
        with self._lock:
            self._current_phase = phase
            self._updated_at = _now_iso()
            b = self._current_batch if batch_idx is None else batch_idx
            self._activity_log.append(
                {
                    "time": _now_hms(),
                    "batch": b,
                    "phase": phase,
                    "level": level,
                    "message": message,
                }
            )

    def _rotate_old_batches(self, keep_recent: int) -> None:
        if keep_recent <= 0:
            return
        while len(self._batch_dirs) > keep_recent:
            old_dir = self._batch_dirs.pop(0)
            if old_dir.exists() and AGENT_RUNS_DIR in old_dir.parents:
                shutil.rmtree(old_dir, ignore_errors=True)

    def _dispatch_with_lock_retry(
        self,
        specs: List[CustomWorkloadSpec],
        strategy: str,
        cfg: AgentConfig,
        calibrate: bool,
        run_parent_dir: Path,
        slowdown_limit: float,
    ) -> SubprocessExecutionResult:
        for attempt in range(8):
            if self._stop_event.is_set():
                return SubprocessExecutionResult(
                    ok=False,
                    run_id="agent_stopped",
                    command=[],
                    return_code=-9,
                    stdout="",
                    stderr="",
                    error_message="Stopped by user before dispatch.",
                )
            res = run_custom_scheduler_experiment(
                specs=specs,
                strategy=strategy,
                warmup=cfg.warmup,
                reps=cfg.reps,
                enable_telemetry=cfg.enable_telemetry,
                calibrate=calibrate,
                max_slowdown=slowdown_limit,
                min_improvement=cfg.min_improvement,
                vram_margin=cfg.vram_margin,
                metric=cfg.metric,
                zero_cal=cfg.zero_cal,
                exe_path=self._exe_path,
                run_parent_dir=run_parent_dir,
            )
            if res.return_code != -1:
                return res
            self._log("EXECUTE", f"GPU execution lock busy (attempt {attempt + 1}/8); waiting 0.5s...", level="WARN")
            self._stop_event.wait(0.5)
        return res

    def _choose_autonomous_strategy(self, specs: List[CustomWorkloadSpec], cfg: AgentConfig) -> Tuple[str, str]:
        """Selects Sequential vs Heuristic using online compatibility memory and grid/VRAM cues."""
        all_known_bad = True
        saw_any = False
        for i in range(len(specs)):
            for j in range(i + 1, len(specs)):
                a, b = specs[i], specs[j]
                k_pair = " + ".join(sorted([f"{a.workload_type}:{_dims_label(a)}", f"{b.workload_type}:{_dims_label(b)}"]))
                mem = self._compatibility_memory.get(k_pair)
                if mem is None:
                    all_known_bad = False
                else:
                    saw_any = True
                    if mem.get("recommendation") == "CO_LOCATE":
                        all_known_bad = False
        if saw_any and all_known_bad:
            return "sequential", "Online memory shows all candidate pairs previously exceeded slowdown threshold -> dispatching Sequential directly."
        if cfg.zero_cal:
            return "heuristic", "Using Performance-Aware Heuristic with Zero-Cal Analytical Predictor (no pre-calibration)."
        return "heuristic", "Exploring/exploiting pairwise compatibility via Performance-Aware Heuristic + live calibration."

    def _update_compatibility_memory(
        self,
        specs: List[CustomWorkloadSpec],
        heur_res: Optional[SubprocessExecutionResult],
        slowdown_limit: float,
    ) -> Tuple[int, int, bool]:
        """Updates online pair memory from heuristic decisions & measured slowdowns."""
        co_located = 0
        rejected = 0
        drift_detected = False
        if not heur_res or not heur_res.ok or not heur_res.report_json:
            return co_located, rejected, drift_detected

        decisions = heur_res.report_json.get("decisions", [])
        records_by_id = {r["workload_id"]: r for r in heur_res.report_json.get("records", [])}
        spec_by_id = {s.workload_id: s for s in specs}

        for d in decisions:
            act = str(d.get("action", ""))
            wa = str(d.get("workload_a_id", ""))
            wb = str(d.get("workload_b_id", ""))
            if act == "CO_LOCATE":
                co_located += 1
            elif act == "REJECT_PAIR":
                rejected += 1

            sa = spec_by_id.get(wa)
            sb = spec_by_id.get(wb)
            if sa is None or sb is None:
                continue
            pair_sig = " + ".join(sorted([f"{sa.workload_type}:{_dims_label(sa)}", f"{sb.workload_type}:{_dims_label(sb)}"]))

            rec_a = records_by_id.get(wa, {})
            rec_b = records_by_id.get(wb, {})
            slow_a = float(rec_a.get("kernel_slowdown", d.get("actual_slowdown_a", 1.0)))
            slow_b = float(rec_b.get("kernel_slowdown", d.get("actual_slowdown_b", 1.0)))
            actual_max = max(slow_a, slow_b)

            if act == "CO_LOCATE" and actual_max > slowdown_limit:
                drift_detected = True

            prev = self._compatibility_memory.get(pair_sig)
            if prev is None:
                ema_slow = actual_max
                obs = 1
            else:
                obs = int(prev["observations"]) + 1
                ema_slow = 0.5 * float(prev["ema_max_slowdown"]) + 0.5 * actual_max

            rec_policy = "CO_LOCATE" if (act == "CO_LOCATE" and ema_slow <= slowdown_limit) else "SEQUENTIAL"
            self._compatibility_memory[pair_sig] = {
                "pair_signature": pair_sig,
                "observations": obs,
                "last_action": act,
                "ema_max_slowdown": round(ema_slow, 4),
                "last_actual_max_slowdown": round(actual_max, 4),
                "recommendation": rec_policy,
                "updated_at": _now_hms(),
            }
        return co_located, rejected, drift_detected

    def run_single_cycle_sync(self, batch_idx: int, cfg: Optional[AgentConfig] = None) -> Dict[str, Any]:
        """Executes one complete Perceive -> Generate -> Admit -> Execute -> Analyze -> Learn cycle."""
        active_cfg = cfg if cfg is not None else self._config
        with self._lock:
            self._current_batch = batch_idx
            if self._state == "IDLE":
                self._state = "RUNNING"
                self._adaptive_slowdown_limit = float(active_cfg.max_slowdown)

        # 1. PERCEIVE
        tel = poll_live_telemetry(0)
        tel_dict = {
            "telemetry_state": tel.telemetry_state,
            "device_name": tel.device_name,
            "gpu_util_pct": tel.gpu_util_pct,
            "mem_util_pct": tel.mem_util_pct,
            "vram_used_mib": tel.vram_used_mib,
            "vram_free_mib": tel.vram_free_mib,
            "vram_total_mib": tel.vram_total_mib,
            "temperature_c": tel.temperature_c,
            "power_w": tel.power_w,
            "timestamp_iso": tel.timestamp_iso,
        }
        with self._lock:
            self._current_telemetry = tel_dict
        if tel.telemetry_state == "LIVE":
            self._log(
                "PERCEIVE",
                f"Polled {tel.device_name}: Util {tel.gpu_util_pct:.0f}%, Free VRAM {tel.vram_free_mib:,.1f} MiB, Temp {tel.temperature_c:.0f}°C",
            )
        else:
            self._log("PERCEIVE", f"NVML unavailable ({tel.error_message}); falling back to CUDA admission defaults.", level="WARN")

        # 2. GENERATE
        specs = generate_workload_batch(batch_idx, active_cfg.profile, active_cfg.workloads_per_batch, active_cfg.seed)
        queue_summary = [
            {
                "workload_id": s.workload_id,
                "type": s.workload_type,
                "dimensions": _dims_label(s),
                "vram_mib": round(s.estimated_vram_bytes / (1024.0 * 1024.0), 4),
            }
            for s in specs
        ]
        total_vram_mib = sum(q["vram_mib"] for q in queue_summary)
        with self._lock:
            self._current_queue = queue_summary
        desc = ", ".join(f"{q['type']}({q['dimensions']})" for q in queue_summary)
        self._log("GENERATE", f"Synthesized {len(specs)} custom workloads: {desc} | Est. VRAM: {total_vram_mib:.3f} MiB")

        # 3. ADMISSION_CHECK
        avail_bytes = (
            int(tel.vram_free_mib * 1024 * 1024)
            if (tel.telemetry_state == "LIVE" and tel.vram_free_mib is not None)
            else None
        )
        try:
            vram_check = validate_vram_budget(
                specs,
                concurrent=True,
                vram_margin=active_cfg.vram_margin,
                available_vram_bytes=avail_bytes,
            )
            free_b = int(vram_check.get("available_vram_bytes", -1))
            if free_b > 0:
                usable_mib = (float(free_b) * (1.0 - active_cfg.vram_margin)) / (1024.0 * 1024.0)
                budget_msg = f"{usable_mib:,.1f} MiB usable budget"
            else:
                budget_msg = "CUDA runtime admission fallback"
            self._log(
                "ADMISSION_CHECK",
                f"VRAM Admission PASS: {total_vram_mib:.3f} MiB <= {budget_msg}.",
            )
        except DatasetValidationError as vex:
            self._log("ADMISSION_CHECK", f"Admission REJECTED batch: {vex}", level="ERROR")
            with self._lock:
                self._totals["batches_failed"] += 1
            return {"ok": False, "batch": batch_idx, "error": str(vex)}

        # 4. EXECUTE
        AGENT_RUNS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_parent = AGENT_RUNS_DIR / f"batch_{batch_idx:03d}_{stamp}_{uuid.uuid4().hex[:5]}"
        batch_parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._batch_dirs.append(batch_parent)
            current_limit = self._adaptive_slowdown_limit

        strategy_results: Dict[str, SubprocessExecutionResult] = {}
        run_ids: Dict[str, str] = {}

        if active_cfg.dispatch_mode == "compare_all":
            order = [
                ("sequential", False),
                ("concurrent", False),
                ("heuristic", active_cfg.calibrate and not active_cfg.zero_cal),
            ]
            for idx, (strat, use_cal) in enumerate(order):
                if self._stop_event.is_set():
                    break
                with self._lock:
                    self._current_strategy_in_flight = strat
                cal_note = (
                    " (Zero-Cal Analytical Predictor — skipped calibration)"
                    if (strat == "heuristic" and active_cfg.zero_cal and not use_cal)
                    else (" (+ live pairwise calibration)" if use_cal else "")
                )
                self._log("EXECUTE", f"Dispatching {strat.upper()} scheduler on RTX 5060 Ti{cal_note}...")
                res = self._dispatch_with_lock_retry(specs, strat, active_cfg, use_cal, batch_parent, current_limit)
                strategy_results[strat] = res
                run_ids[strat] = res.run_id
                if res.ok and res.report_json:
                    rep = res.report_json
                    self._log(
                        "EXECUTE",
                        f"{strat.capitalize()} finished: Kernel {rep.get('total_kernel_makespan_ms', 0.0):.4f} ms | "
                        f"Max Slowdown {rep.get('max_kernel_slowdown', 1.0):.2f}x | Validation {'PASS' if rep.get('all_validated') else 'FAIL'}",
                    )
                else:
                    self._log("EXECUTE", f"{strat.capitalize()} failed: {res.error_message}", level="ERROR")
        else:
            chosen_strat, strat_reason = self._choose_autonomous_strategy(specs, active_cfg)
            with self._lock:
                self._current_strategy_in_flight = chosen_strat
            self._log("EXECUTE", f"Autonomous decision -> {chosen_strat.upper()}: {strat_reason}")
            use_cal = active_cfg.calibrate and not active_cfg.zero_cal and chosen_strat == "heuristic"
            res = self._dispatch_with_lock_retry(specs, chosen_strat, active_cfg, use_cal, batch_parent, current_limit)
            strategy_results[chosen_strat] = res
            run_ids[chosen_strat] = res.run_id
            if res.ok and res.report_json:
                rep = res.report_json
                self._log(
                    "EXECUTE",
                    f"{chosen_strat.capitalize()} finished: Kernel {rep.get('total_kernel_makespan_ms', 0.0):.4f} ms | "
                    f"Max Slowdown {rep.get('max_kernel_slowdown', 1.0):.2f}x",
                )
            else:
                self._log("EXECUTE", f"{chosen_strat.capitalize()} failed: {res.error_message}", level="ERROR")

        with self._lock:
            self._current_strategy_in_flight = ""

        # 5. ANALYZE & 6. LEARN
        seq_rep = strategy_results.get("sequential").report_json if ("sequential" in strategy_results and strategy_results["sequential"].ok) else None
        conc_rep = strategy_results.get("concurrent").report_json if ("concurrent" in strategy_results and strategy_results["concurrent"].ok) else None
        heur_res = strategy_results.get("heuristic")
        heur_rep = heur_res.report_json if (heur_res is not None and heur_res.ok) else None

        all_ok = bool(strategy_results) and all(r.ok for r in strategy_results.values())
        all_val = all_ok and all(bool((r.report_json or {}).get("all_validated", False)) for r in strategy_results.values())

        co_loc, rej, drift = self._update_compatibility_memory(specs, heur_res, current_limit)

        spike_prevented = False
        verdict = ""
        if conc_rep and heur_rep:
            c_slow = float(conc_rep.get("max_kernel_slowdown", 1.0))
            h_slow = float(heur_rep.get("max_kernel_slowdown", 1.0))
            s_ms = float(seq_rep.get("total_kernel_makespan_ms", 0.0)) if seq_rep else 0.0
            h_ms = float(heur_rep.get("total_kernel_makespan_ms", 0.0))
            gain_vs_seq = ((s_ms - h_ms) / s_ms * 100.0) if s_ms > 0 else 0.0
            if c_slow > current_limit and h_slow <= current_limit:
                spike_prevented = True
                verdict = (
                    f"Heuristic protected latency ({h_slow:.2f}x vs Concurrent {c_slow:.2f}x spike); "
                    f"vs Seq {gain_vs_seq:+.1f}%."
                )
            elif h_ms > 0 and s_ms > 0 and h_ms < s_ms * 0.98 and h_slow <= current_limit:
                verdict = f"Beneficial co-location ({gain_vs_seq:+.1f}% faster than Sequential, max slowdown {h_slow:.2f}x)."
            else:
                verdict = f"Fairness preserved (Heuristic {h_slow:.2f}x, Concurrent {c_slow:.2f}x; {co_loc} co-located / {rej} rejected)."
        elif heur_rep:
            h_slow = float(heur_rep.get("max_kernel_slowdown", 1.0))
            verdict = f"Heuristic completed (max slowdown {h_slow:.2f}x; {co_loc} co-located / {rej} rejected)."
        elif seq_rep:
            verdict = "Sequential fallback executed based on prior contention history."
        else:
            verdict = "Batch execution encountered errors."

        self._log("ANALYZE", verdict, level="PASS" if all_val else "WARN")

        with self._lock:
            new_limit = self._adaptive_slowdown_limit
            if drift and self._adaptive_slowdown_limit > 1.15:
                new_limit = round(max(1.15, self._adaptive_slowdown_limit - 0.05), 2)
                self._adaptive_slowdown_limit = new_limit
                self._log(
                    "LEARN",
                    f"Contention drift observed (co-located slowdown exceeded {current_limit:.2f}x); tightened adaptive limit to {new_limit:.2f}x.",
                    level="WARN",
                )
            else:
                self._log(
                    "LEARN",
                    f"Updated compatibility memory ({len(self._compatibility_memory)} unique pair signatures tracked; limit {new_limit:.2f}x).",
                )

            primary_rep = heur_rep or seq_rep or conc_rep or {}
            entry = {
                "batch": batch_idx,
                "timestamp": _now_hms(),
                "workloads": desc,
                "workload_count": len(specs),
                "est_vram_mib": round(total_vram_mib, 3),
                "mode": active_cfg.dispatch_mode,
                "seq_kernel_ms": round(float(seq_rep["total_kernel_makespan_ms"]), 4) if seq_rep else None,
                "conc_kernel_ms": round(float(conc_rep["total_kernel_makespan_ms"]), 4) if conc_rep else None,
                "heur_kernel_ms": round(float(heur_rep["total_kernel_makespan_ms"]), 4) if heur_rep else None,
                "seq_max_slowdown": round(float(seq_rep["max_kernel_slowdown"]), 3) if seq_rep else None,
                "conc_max_slowdown": round(float(conc_rep["max_kernel_slowdown"]), 3) if conc_rep else None,
                "heur_max_slowdown": round(float(heur_rep["max_kernel_slowdown"]), 3) if heur_rep else None,
                "adaptive_limit": new_limit,
                "co_located_pairs": co_loc,
                "rejected_pairs": rej,
                "spike_prevented": spike_prevented,
                "all_validated": all_val,
                "vram_peak_mib": round(float(primary_rep.get("device_peak_vram_used_bytes", 0)) / (1024.0 * 1024.0), 2),
                "verdict": verdict,
                "run_ids": run_ids,
            }
            self._batch_history.append(entry)
            if all_ok:
                self._totals["batches_done"] += 1
            else:
                self._totals["batches_failed"] += 1
            self._totals["workloads_dispatched"] += len(specs) * max(1, len(strategy_results))
            self._totals["validations_total"] += len(strategy_results)
            if all_val:
                self._totals["validations_passed"] += len(strategy_results)
            self._totals["co_located_pairs"] += co_loc
            self._totals["rejected_pairs"] += rej
            if spike_prevented:
                self._totals["spikes_prevented"] += 1

            self._rotate_old_batches(active_cfg.keep_recent_runs)
            return entry

    def _worker_loop(self, cfg: AgentConfig) -> None:
        try:
            for batch_idx in range(1, cfg.max_batches + 1):
                if self._stop_event.is_set():
                    break
                self.run_single_cycle_sync(batch_idx, cfg)
                if self._stop_event.is_set() or batch_idx >= cfg.max_batches:
                    break
                if cfg.interval_sec > 0.0:
                    self._log("WAITING_NEXT", f"Waiting {cfg.interval_sec:.1f}s before synthesizing next batch...")
                    remaining = float(cfg.interval_sec)
                    while remaining > 0.0 and not self._stop_event.is_set():
                        with self._lock:
                            self._next_arrival_in_s = round(remaining, 1)
                        step = min(0.25, remaining)
                        self._stop_event.wait(step)
                        remaining -= step
                    with self._lock:
                        self._next_arrival_in_s = 0.0
            with self._lock:
                if self._stop_event.is_set():
                    self._state = "STOPPED"
                    self._current_phase = "STOPPED"
                    self._log("STOPPED", "Continuous Workload Agent stopped by user.", level="WARN")
                else:
                    self._state = "COMPLETED"
                    self._current_phase = "COMPLETED"
                    self._log("COMPLETED", f"Completed all {cfg.max_batches} autonomous workload batches cleanly.", level="PASS")
        except Exception as exc:
            with self._lock:
                self._state = "ERROR"
                self._current_phase = "ERROR"
                self._error_message = str(exc)
            self._log("ERROR", f"Agent stopped with error: {exc}", level="ERROR")

    def start(self, cfg: AgentConfig) -> bool:
        with self._lock:
            if self.is_running():
                return False
            self._stop_event.clear()
            self._config = copy.deepcopy(cfg)
            self._state = "RUNNING"
            self._current_phase = "STARTING"
            self._current_batch = 0
            self._adaptive_slowdown_limit = float(cfg.max_slowdown)
            self._started_at = _now_iso()
            self._updated_at = self._started_at
            self._next_arrival_in_s = 0.0
            self._current_strategy_in_flight = ""
            self._error_message = ""
            self._current_queue = []
            self._batch_history = []
            self._activity_log.clear()
            self._totals = {k: 0 for k in self._totals}
            self._log(
                "STARTING",
                f"Agent started | Profile={cfg.profile} | Mode={cfg.dispatch_mode} | Batches={cfg.max_batches} | Interval={cfg.interval_sec}s",
            )
            self._thread = threading.Thread(
                target=self._worker_loop,
                args=(self._config,),
                name="ContinuousWorkloadAgentThread",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            if self.is_running():
                self._log("STOPPING", "Stop requested — finishing current CUDA call cleanly...", level="WARN")

    def reset(self) -> None:
        with self._lock:
            if self.is_running():
                return
            self._state = "IDLE"
            self._current_phase = "IDLE"
            self._current_batch = 0
            self._error_message = ""
            self._current_queue = []
            self._batch_history = []
            self._activity_log.clear()
            self._compatibility_memory.clear()
            self._totals = {k: 0 for k in self._totals}

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "is_running": self.is_running(),
                "current_phase": self._current_phase,
                "current_batch": self._current_batch,
                "max_batches": self._config.max_batches,
                "profile": self._config.profile,
                "dispatch_mode": self._config.dispatch_mode,
                "adaptive_slowdown_limit": self._adaptive_slowdown_limit,
                "started_at": self._started_at,
                "updated_at": self._updated_at,
                "next_arrival_in_s": self._next_arrival_in_s,
                "current_strategy_in_flight": self._current_strategy_in_flight,
                "error_message": self._error_message,
                "current_telemetry": copy.deepcopy(self._current_telemetry),
                "current_queue": copy.deepcopy(self._current_queue),
                "batch_history": copy.deepcopy(self._batch_history),
                "activity_log": list(self._activity_log),
                "compatibility_memory": sorted(
                    copy.deepcopy(list(self._compatibility_memory.values())),
                    key=lambda r: (-int(r["observations"]), r["pair_signature"]),
                ),
                "totals": dict(self._totals),
            }


_GLOBAL_AGENT: Optional[ContinuousWorkloadAgent] = None
_GLOBAL_AGENT_LOCK = threading.Lock()


def get_continuous_agent() -> ContinuousWorkloadAgent:
    global _GLOBAL_AGENT
    with _GLOBAL_AGENT_LOCK:
        if _GLOBAL_AGENT is None:
            _GLOBAL_AGENT = ContinuousWorkloadAgent()
        return _GLOBAL_AGENT
