"""Safe subprocess execution bridge to the compiled gpu_manager.exe binary."""

from __future__ import annotations

import logging
import re
import subprocess
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from backend.config import (
    CALIBRATION_DIRS,
    DASHBOARD_RUNS_DIR,
    DEFAULT_EXE_PATH,
    LOGS_DIR,
    PROJECT_ROOT,
    TIER_CONFIG_FILES,
    WORKLOAD_SPECS,
)
from backend.dataset_loader import (
    CustomWorkloadSpec,
    DatasetValidationError,
    load_custom_output_array,
    serialize_custom_inputs,
    validate_vram_budget,
    write_custom_manifest_and_metadata,
)
from backend.result_loader import safe_read_csv, safe_read_json


_EXECUTION_LOCK = threading.Lock()


def _get_logger() -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("gpu_dashboard_executor")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(LOGS_DIR / "dashboard_executor.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)
    return logger


@dataclass
class SubprocessExecutionResult:
    ok: bool
    run_id: str
    command: List[str]
    return_code: int
    stdout: str
    stderr: str
    output_dir: Optional[Path] = None
    report_json: Optional[Dict[str, Any]] = None
    records_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    telemetry_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    parsed_workload_reports: List[Dict[str, Any]] = field(default_factory=list)
    custom_metadata: Optional[Dict[str, Any]] = None
    custom_outputs: Dict[str, Any] = field(default_factory=dict)
    error_message: str = ""


def parse_workload_stdout(stdout: str) -> List[Dict[str, Any]]:
    """Parses structured Workload Execution Report blocks emitted by gpu_manager.exe --workload."""
    blocks: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None

    for line in stdout.splitlines():
        header = re.match(r"^=== Workload Execution Report:\s*(.+?)\s*===$", line.strip())
        if header:
            if current is not None:
                blocks.append(current)
            current = {"workload_id": header.group(1)}
            continue
        if current is None:
            continue
        kv = re.match(r"^\s*([^:]+?)\s*:\s*(.+?)\s*$", line)
        if kv:
            key = kv.group(1).strip()
            val = kv.group(2).strip()
            current[key] = val

    if current is not None:
        blocks.append(current)
    return blocks


def validate_workload_args(
    workload_key: Optional[str],
    tier_label: str,
    warmup: int,
    reps: int,
    run_all: bool,
) -> Optional[str]:
    if tier_label not in TIER_CONFIG_FILES:
        return f"Unsupported tier '{tier_label}'. Must be one of {list(TIER_CONFIG_FILES.keys())}."
    if not run_all and workload_key not in WORKLOAD_SPECS:
        return f"Unsupported workload '{workload_key}'. Must be one of {list(WORKLOAD_SPECS.keys())}."
    if not isinstance(warmup, int) or warmup < 0 or warmup > 20:
        return "Warm-up count must be an integer between 0 and 20."
    if not isinstance(reps, int) or reps < 1 or reps > 50:
        return "Repetition count must be an integer between 1 and 50."
    return None


def _validate_common_exec_params(
    strategy: str,
    warmup: int,
    reps: int,
    max_slowdown: float,
    min_improvement: float,
    vram_margin: float,
    metric: str,
) -> Optional[str]:
    if strategy not in {"sequential", "concurrent", "heuristic"}:
        return f"Unsupported scheduling strategy '{strategy}'."
    if warmup < 0 or warmup > 20:
        return "Warm-up count must be between 0 and 20."
    if reps < 1 or reps > 50:
        return "Repetitions must be between 1 and 50."
    if max_slowdown < 1.0 or max_slowdown > 10.0:
        return "Max slowdown threshold must be between 1.0 and 10.0."
    if min_improvement < -50.0 or min_improvement > 90.0:
        return "Minimum improvement % must be between -50.0 and 90.0."
    if vram_margin < 0.0 or vram_margin >= 1.0:
        return "VRAM safety margin fraction must be in [0.0, 1.0)."
    if metric not in {"kernel", "end_to_end"}:
        return "Optimization metric must be 'kernel' or 'end_to_end'."
    return None


def validate_scheduler_args(
    strategy: str,
    tier_label: str,
    warmup: int,
    reps: int,
    max_slowdown: float,
    min_improvement: float,
    vram_margin: float,
    metric: str,
) -> Optional[str]:
    if tier_label not in TIER_CONFIG_FILES:
        return f"Unsupported tier '{tier_label}'."
    return _validate_common_exec_params(
        strategy, warmup, reps, max_slowdown, min_improvement, vram_margin, metric
    )


def validate_custom_execution_args(
    specs: Sequence[CustomWorkloadSpec],
    strategy: str,
    warmup: int,
    reps: int,
    max_slowdown: float,
    min_improvement: float,
    vram_margin: float,
    metric: str,
) -> Optional[str]:
    if not specs:
        return "At least one validated custom workload specification is required."
    return _validate_common_exec_params(
        strategy, warmup, reps, max_slowdown, min_improvement, vram_margin, metric
    )


def _run_locked_subprocess(
    cmd: List[str],
    run_id: str,
    timeout_s: int,
    output_dir: Optional[Path] = None,
) -> SubprocessExecutionResult:
    logger = _get_logger()
    exe_path = Path(cmd[0])
    if not exe_path.exists():
        msg = (
            f"Compiled CUDA executable not found at '{exe_path}'. "
            "Build the project first using CMake + Ninja + MSVC 19.44."
        )
        logger.error(msg)
        return SubprocessExecutionResult(
            ok=False,
            run_id=run_id,
            command=cmd,
            return_code=-1,
            stdout="",
            stderr="",
            output_dir=output_dir,
            error_message=msg,
        )

    acquired = _EXECUTION_LOCK.acquire(blocking=False)
    if not acquired:
        msg = "Another CUDA experiment is currently executing. Wait for it to finish before starting a new run."
        return SubprocessExecutionResult(
            ok=False,
            run_id=run_id,
            command=cmd,
            return_code=-2,
            stdout="",
            stderr="",
            output_dir=output_dir,
            error_message=msg,
        )

    try:
        logger.info("Launching run_id=%s cmd=%s", run_id, " ".join(cmd))
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            shell=False,
            check=False,
        )
        report_json = None
        records_df = pd.DataFrame()
        telemetry_df = pd.DataFrame()
        custom_meta = None
        custom_outputs: Dict[str, Any] = {}
        if output_dir is not None and output_dir.exists():
            report_json = safe_read_json(output_dir / "execution_report.json")
            records_df = safe_read_csv(output_dir / "execution_records.csv")
            telemetry_df = safe_read_csv(output_dir / "execution_telemetry.csv")
            custom_meta = safe_read_json(output_dir / "custom_metadata.json")
            if custom_meta:
                for w_entry in custom_meta.get("workloads", []):
                    out_p = Path(str(w_entry.get("output_bin", "")))
                    if out_p.exists():
                        try:
                            scalar, arr = load_custom_output_array(
                                out_p,
                                str(w_entry.get("workload_type", "")),
                                tuple(int(x) for x in w_entry.get("output_shape", [])),
                            )
                            custom_outputs[str(w_entry["workload_id"])] = {
                                "workload_type": w_entry.get("workload_type"),
                                "dtype": w_entry.get("output_dtype"),
                                "shape": list(arr.shape),
                                "scalar": scalar,
                                "array": arr,
                                "output_bin": str(out_p),
                            }
                        except Exception:
                            pass

        ok = proc.returncode == 0
        err_msg = ""
        if not ok:
            err_msg = proc.stderr.strip() or f"Process exited with code {proc.returncode}"
            logger.error("Run failed run_id=%s rc=%d err=%s", run_id, proc.returncode, err_msg)
        else:
            logger.info("Run succeeded run_id=%s", run_id)

        return SubprocessExecutionResult(
            ok=ok,
            run_id=run_id,
            command=cmd,
            return_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            output_dir=output_dir,
            report_json=report_json,
            records_df=records_df,
            telemetry_df=telemetry_df,
            parsed_workload_reports=parse_workload_stdout(proc.stdout),
            custom_metadata=custom_meta,
            custom_outputs=custom_outputs,
            error_message=err_msg,
        )
    except subprocess.TimeoutExpired as tex:
        msg = f"Execution timed out after {timeout_s} seconds."
        logger.error("Run timeout run_id=%s: %s", run_id, msg)
        return SubprocessExecutionResult(
            ok=False,
            run_id=run_id,
            command=cmd,
            return_code=-3,
            stdout=(tex.stdout or "") if isinstance(tex.stdout, str) else "",
            stderr=(tex.stderr or "") if isinstance(tex.stderr, str) else "",
            output_dir=output_dir,
            error_message=msg,
        )
    except Exception as exc:
        msg = f"Failed to execute subprocess: {exc}"
        logger.exception("Subprocess exception run_id=%s", run_id)
        return SubprocessExecutionResult(
            ok=False,
            run_id=run_id,
            command=cmd,
            return_code=-4,
            stdout="",
            stderr="",
            output_dir=output_dir,
            error_message=msg,
        )
    finally:
        _EXECUTION_LOCK.release()


def run_workload_experiment(
    workload_key: Optional[str],
    tier_label: str,
    warmup: int = 2,
    reps: int = 5,
    run_all: bool = False,
    exe_path: Path = DEFAULT_EXE_PATH,
    timeout_s: int = 120,
) -> SubprocessExecutionResult:
    """Executes an individual workload or the 4-workload suite via gpu_manager.exe."""
    err = validate_workload_args(workload_key, tier_label, warmup, reps, run_all)
    run_id = f"wl_{'all' if run_all else workload_key}_{tier_label.lower()}_{uuid.uuid4().hex[:6]}"
    if err is not None:
        return SubprocessExecutionResult(
            ok=False, run_id=run_id, command=[], return_code=-5, stdout="", stderr="", error_message=err
        )

    cmd = [str(exe_path)]
    if run_all:
        # Execute via --profile or --workload sequence? For exact tier dimensions across all 4,
        # use --profile into a unique dashboard run dir so all 4 run with exact tier dimensions & CPU validation.
        stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
        out_dir = DASHBOARD_RUNS_DIR / f"{stamp}_{run_id}"
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_csv = TIER_CONFIG_FILES[tier_label]
        cmd = [
            str(exe_path),
            "--profile",
            "--config",
            str(cfg_csv),
            "--warmup",
            str(warmup),
            "--reps",
            str(reps),
            "--output-dir",
            str(out_dir),
        ]
        res = _run_locked_subprocess(cmd, run_id=run_id, timeout_s=timeout_s, output_dir=out_dir)
        prof_df = safe_read_csv(out_dir / "profiling_results.csv")
        if not prof_df.empty:
            res.records_df = prof_df
        return res

    assert workload_key is not None
    preset = WORKLOAD_SPECS[workload_key]
    params = preset.tier_params[tier_label]
    cmd.extend(["--workload", workload_key])
    for flag, val in params.items():
        cmd.extend([f"--{flag}", str(val)])
    cmd.extend(["--warmup", str(warmup), "--reps", str(reps)])
    return _run_locked_subprocess(cmd, run_id=run_id, timeout_s=timeout_s)


def run_scheduler_experiment(
    strategy: str,
    tier_label: str,
    warmup: int = 2,
    reps: int = 5,
    enable_telemetry: bool = True,
    max_slowdown: float = 1.35,
    min_improvement: float = 5.0,
    vram_margin: float = 0.10,
    metric: str = "kernel",
    zero_cal: bool = False,
    exe_path: Path = DEFAULT_EXE_PATH,
    timeout_s: int = 180,
) -> SubprocessExecutionResult:
    """Executes one scheduling strategy via ExecutionManager (--exec) into a unique output directory."""
    err = validate_scheduler_args(
        strategy, tier_label, warmup, reps, max_slowdown, min_improvement, vram_margin, metric
    )
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
    run_id = f"live_{tier_label.lower()}_{strategy}_{stamp}_{uuid.uuid4().hex[:5]}"
    if err is not None:
        return SubprocessExecutionResult(
            ok=False, run_id=run_id, command=[], return_code=-5, stdout="", stderr="", error_message=err
        )

    cfg_csv = TIER_CONFIG_FILES[tier_label]
    cal_dir = CALIBRATION_DIRS[tier_label]
    prof_csv = cal_dir / "profiling_results.csv"
    compat_csv = cal_dir / "compatibility_matrix.csv"

    if not cfg_csv.exists():
        return SubprocessExecutionResult(
            ok=False,
            run_id=run_id,
            command=[],
            return_code=-6,
            stdout="",
            stderr="",
            error_message=f"Configuration CSV missing: {cfg_csv}",
        )
    if strategy == "heuristic" and not zero_cal and (not prof_csv.exists() or not compat_csv.exists()):
        return SubprocessExecutionResult(
            ok=False,
            run_id=run_id,
            command=[],
            return_code=-6,
            stdout="",
            stderr="",
            error_message=(
                f"Calibration data missing for {tier_label} heuristic run: "
                f"expected '{prof_csv}' and '{compat_csv}'."
            ),
        )

    out_dir = DASHBOARD_RUNS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe_path),
        "--exec",
        strategy,
        "--config",
        str(cfg_csv),
        "--warmup",
        str(warmup),
        "--reps",
        str(reps),
        "--run-id",
        run_id,
        "--output-dir",
        str(out_dir),
    ]
    if prof_csv.exists():
        cmd.extend(["--profile-csv", str(prof_csv)])
    if compat_csv.exists() and strategy == "heuristic" and not zero_cal:
        cmd.extend(["--compat-csv", str(compat_csv)])
    if not enable_telemetry:
        cmd.append("--no-telemetry")
    if strategy == "heuristic":
        cmd.extend([
            "--metric",
            metric,
            "--max-slowdown",
            f"{max_slowdown:.4f}",
            "--min-improvement",
            f"{min_improvement:.2f}",
            "--vram-margin",
            f"{vram_margin:.4f}",
        ])
        if zero_cal:
            cmd.append("--zero-cal")

    return _run_locked_subprocess(cmd, run_id=run_id, timeout_s=timeout_s, output_dir=out_dir)


def run_all_scheduler_comparisons(
    tier_label: str,
    warmup: int = 2,
    reps: int = 5,
    enable_telemetry: bool = True,
    max_slowdown: float = 1.35,
    min_improvement: float = 5.0,
    vram_margin: float = 0.10,
    metric: str = "kernel",
    zero_cal: bool = False,
    exe_path: Path = DEFAULT_EXE_PATH,
) -> Dict[str, SubprocessExecutionResult]:
    """Runs Sequential, Concurrent, and Heuristic schedulers sequentially under identical settings."""
    results: Dict[str, SubprocessExecutionResult] = {}
    for strat in ("sequential", "concurrent", "heuristic"):
        res = run_scheduler_experiment(
            strategy=strat,
            tier_label=tier_label,
            warmup=warmup,
            reps=reps,
            enable_telemetry=enable_telemetry,
            max_slowdown=max_slowdown,
            min_improvement=min_improvement,
            vram_margin=vram_margin,
            metric=metric,
            zero_cal=zero_cal,
            exe_path=exe_path,
        )
        results[strat] = res
        if not res.ok:
            break
    return results


def _dimension_cli_flags(spec: CustomWorkloadSpec) -> List[str]:
    if spec.workload_type == "matmul":
        return ["--m", str(spec.m), "--k", str(spec.k), "--n", str(spec.n)]
    if spec.workload_type == "conv2d":
        return [
            "--height", str(spec.height),
            "--width", str(spec.width),
            "--kh", str(spec.kernel_height),
            "--kw", str(spec.kernel_width),
        ]
    return ["--elements", str(spec.num_elements)]


def run_custom_workload_single(
    spec: CustomWorkloadSpec,
    warmup: int = 2,
    reps: int = 5,
    vram_margin: float = 0.10,
    available_vram_bytes: Optional[int] = None,
    exe_path: Path = DEFAULT_EXE_PATH,
    timeout_s: int = 180,
) -> SubprocessExecutionResult:
    """Executes one user-uploaded custom workload cleanly in a unique run directory."""
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
    run_id = f"custom_wl_{spec.workload_type}_{stamp}_{uuid.uuid4().hex[:6]}"
    err = validate_custom_execution_args([spec], "sequential", warmup, reps, 1.35, 5.0, vram_margin, "kernel")
    if err is not None:
        return SubprocessExecutionResult(
            ok=False, run_id=run_id, command=[], return_code=-5, stdout="", stderr="", error_message=err
        )

    try:
        vram_info = validate_vram_budget(
            [spec],
            concurrent=False,
            vram_margin=vram_margin,
            available_vram_bytes=available_vram_bytes,
        )
    except DatasetValidationError as vex:
        return SubprocessExecutionResult(
            ok=False, run_id=run_id, command=[], return_code=-6, stdout="", stderr="", error_message=str(vex)
        )

    out_dir = DASHBOARD_RUNS_DIR / run_id
    input_paths = serialize_custom_inputs([spec], out_dir / "inputs")
    _, _, output_paths = write_custom_manifest_and_metadata(
        [spec],
        input_paths,
        out_dir,
        run_id=run_id,
        warmup=warmup,
        reps=reps,
        settings={"mode": "single_workload", "vram_check": vram_info},
    )

    in_a, in_b = input_paths[spec.workload_id]
    out_bin = output_paths[spec.workload_id]
    cmd = [
        str(exe_path),
        "--workload",
        spec.workload_type,
        *_dimension_cli_flags(spec),
        "--input-a",
        str(in_a),
    ]
    if in_b is not None:
        cmd.extend(["--input-b", str(in_b)])
    cmd.extend([
        "--output-bin",
        str(out_bin),
        "--warmup",
        str(warmup),
        "--reps",
        str(reps),
    ])
    return _run_locked_subprocess(cmd, run_id=run_id, timeout_s=timeout_s, output_dir=out_dir)


def run_custom_calibration(
    custom_manifest_csv: Path,
    cal_dir: Path,
    warmup: int = 2,
    reps: int = 5,
    max_slowdown: float = 1.35,
    min_improvement: float = 5.0,
    vram_margin: float = 0.10,
    metric: str = "kernel",
    run_pairwise: bool = True,
    exe_path: Path = DEFAULT_EXE_PATH,
    timeout_s: int = 300,
) -> Dict[str, Any]:
    """Runs solo profiling and optional pairwise analysis using the exact same custom manifest."""
    cal_dir.mkdir(parents=True, exist_ok=True)
    prof_cmd = [
        str(exe_path),
        "--profile",
        "--custom-config",
        str(custom_manifest_csv),
        "--warmup",
        str(warmup),
        "--reps",
        str(reps),
        "--output-dir",
        str(cal_dir),
    ]
    prof_res = _run_locked_subprocess(
        prof_cmd, run_id=f"cal_prof_{uuid.uuid4().hex[:6]}", timeout_s=timeout_s, output_dir=cal_dir
    )
    prof_csv = cal_dir / "profiling_results.csv"
    compat_csv = cal_dir / "compatibility_matrix.csv"
    if not prof_res.ok or not prof_csv.exists():
        return {
            "ok": False,
            "profile_csv": None,
            "compat_csv": None,
            "error_message": prof_res.error_message or "Custom solo profiling failed.",
        }

    if run_pairwise:
        pair_cmd = [
            str(exe_path),
            "--mode",
            "pairwise",
            "--custom-config",
            str(custom_manifest_csv),
            "--profile-csv",
            str(prof_csv),
            "--warmup",
            str(warmup),
            "--reps",
            str(reps),
            "--metric",
            metric,
            "--max-slowdown",
            f"{max_slowdown:.4f}",
            "--min-improvement",
            f"{min_improvement:.2f}",
            "--vram-margin",
            f"{vram_margin:.4f}",
            "--output-dir",
            str(cal_dir),
        ]
        pair_res = _run_locked_subprocess(
            pair_cmd, run_id=f"cal_pair_{uuid.uuid4().hex[:6]}", timeout_s=timeout_s, output_dir=cal_dir
        )
        if not pair_res.ok or not compat_csv.exists():
            return {
                "ok": False,
                "profile_csv": prof_csv,
                "compat_csv": None,
                "error_message": pair_res.error_message or "Custom pairwise calibration failed.",
            }

    return {
        "ok": True,
        "profile_csv": prof_csv,
        "compat_csv": compat_csv if run_pairwise and compat_csv.exists() else None,
        "error_message": "",
    }


def run_custom_scheduler_experiment(
    specs: Sequence[CustomWorkloadSpec],
    strategy: str = "heuristic",
    warmup: int = 2,
    reps: int = 5,
    enable_telemetry: bool = False,
    calibrate: bool = True,
    max_slowdown: float = 1.35,
    min_improvement: float = 5.0,
    vram_margin: float = 0.10,
    metric: str = "kernel",
    zero_cal: bool = False,
    shared_inputs_dir: Optional[Path] = None,
    shared_input_paths: Optional[Dict[str, Any]] = None,
    shared_calibration_dir: Optional[Path] = None,
    run_parent_dir: Optional[Path] = None,
    available_vram_bytes: Optional[int] = None,
    exe_path: Path = DEFAULT_EXE_PATH,
    timeout_s: int = 300,
) -> SubprocessExecutionResult:
    """Runs a 1-to-N custom workload batch through ExecutionManager using safe custom binaries."""
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
    run_id = f"custom_{strategy}_{stamp}_{uuid.uuid4().hex[:5]}"

    err = validate_custom_execution_args(
        specs, strategy, warmup, reps, max_slowdown, min_improvement, vram_margin, metric
    )
    if err is not None:
        return SubprocessExecutionResult(
            ok=False, run_id=run_id, command=[], return_code=-5, stdout="", stderr="", error_message=err
        )

    try:
        vram_info = validate_vram_budget(
            specs,
            concurrent=(strategy == "concurrent"),
            vram_margin=vram_margin,
            available_vram_bytes=available_vram_bytes,
        )
    except DatasetValidationError as vex:
        return SubprocessExecutionResult(
            ok=False, run_id=run_id, command=[], return_code=-6, stdout="", stderr="", error_message=str(vex)
        )

    out_dir = (run_parent_dir / strategy) if run_parent_dir is not None else (DASHBOARD_RUNS_DIR / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    if shared_input_paths is not None:
        input_paths = shared_input_paths
    else:
        in_dir = shared_inputs_dir if shared_inputs_dir is not None else (out_dir / "inputs")
        input_paths = serialize_custom_inputs(specs, in_dir)

    manifest_path, _, _ = write_custom_manifest_and_metadata(
        specs,
        input_paths,
        out_dir,
        run_id=run_id,
        warmup=warmup,
        reps=reps,
        settings={
            "strategy": strategy,
            "enable_telemetry": enable_telemetry,
            "calibrate": calibrate,
            "max_slowdown": max_slowdown,
            "min_improvement": min_improvement,
            "vram_margin": vram_margin,
            "metric": metric,
            "zero_cal": zero_cal,
            "vram_check": vram_info,
        },
    )

    prof_csv: Optional[Path] = None
    compat_csv: Optional[Path] = None
    if calibrate:
        cal_dir = shared_calibration_dir if shared_calibration_dir is not None else (out_dir / "calibration")
        cal_prof = cal_dir / "profiling_results.csv"
        cal_compat = cal_dir / "compatibility_matrix.csv"
        needs_pairwise = len(specs) >= 2
        if cal_prof.exists() and (not needs_pairwise or cal_compat.exists()):
            prof_csv = cal_prof
            compat_csv = cal_compat if needs_pairwise else None
        else:
            cal_res = run_custom_calibration(
                manifest_path,
                cal_dir,
                warmup=warmup,
                reps=reps,
                max_slowdown=max_slowdown,
                min_improvement=min_improvement,
                vram_margin=vram_margin,
                metric=metric,
                run_pairwise=needs_pairwise,
                exe_path=exe_path,
                timeout_s=timeout_s,
            )
            if not cal_res["ok"]:
                return SubprocessExecutionResult(
                    ok=False,
                    run_id=run_id,
                    command=[],
                    return_code=-7,
                    stdout="",
                    stderr="",
                    output_dir=out_dir,
                    error_message=str(cal_res["error_message"]),
                )
            prof_csv = cal_res["profile_csv"]
            compat_csv = cal_res["compat_csv"]

    cmd = [
        str(exe_path),
        "--exec",
        strategy,
        "--custom-config",
        str(manifest_path),
        "--warmup",
        str(warmup),
        "--reps",
        str(reps),
        "--run-id",
        run_id,
        "--output-dir",
        str(out_dir),
    ]
    if prof_csv is not None and prof_csv.exists():
        cmd.extend(["--profile-csv", str(prof_csv)])
    if compat_csv is not None and compat_csv.exists() and strategy == "heuristic" and not (zero_cal and not calibrate):
        cmd.extend(["--compat-csv", str(compat_csv)])
    if not enable_telemetry:
        cmd.append("--no-telemetry")
    if strategy == "heuristic":
        cmd.extend([
            "--metric",
            metric,
            "--max-slowdown",
            f"{max_slowdown:.4f}",
            "--min-improvement",
            f"{min_improvement:.2f}",
            "--vram-margin",
            f"{vram_margin:.4f}",
        ])
        if zero_cal:
            cmd.append("--zero-cal")

    return _run_locked_subprocess(cmd, run_id=run_id, timeout_s=timeout_s, output_dir=out_dir)


def run_custom_scheduler_comparison(
    specs: Sequence[CustomWorkloadSpec],
    warmup: int = 2,
    reps: int = 5,
    enable_telemetry: bool = False,
    calibrate: bool = True,
    max_slowdown: float = 1.35,
    min_improvement: float = 5.0,
    vram_margin: float = 0.10,
    metric: str = "kernel",
    zero_cal: bool = False,
    available_vram_bytes: Optional[int] = None,
    exe_path: Path = DEFAULT_EXE_PATH,
) -> Dict[str, SubprocessExecutionResult]:
    """Compares Sequential, Concurrent, and Heuristic schedulers on identical uploaded inputs."""
    err = validate_custom_execution_args(
        specs, "heuristic", warmup, reps, max_slowdown, min_improvement, vram_margin, metric
    )
    if err is not None:
        return {
            "sequential": SubprocessExecutionResult(
                ok=False, run_id="invalid_custom_cmp", command=[], return_code=-5, stdout="", stderr="", error_message=err
            )
        }

    try:
        validate_vram_budget(
            specs,
            concurrent=True,
            vram_margin=vram_margin,
            available_vram_bytes=available_vram_bytes,
        )
    except DatasetValidationError as vex:
        return {
            "sequential": SubprocessExecutionResult(
                ok=False, run_id="vram_exceeded", command=[], return_code=-6, stdout="", stderr="", error_message=str(vex)
            )
        }

    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")
    bundle_dir = DASHBOARD_RUNS_DIR / f"custom_cmp_{stamp}_{uuid.uuid4().hex[:5]}"
    inputs_dir = bundle_dir / "inputs"
    cal_dir = bundle_dir / "calibration"
    shared_input_paths = serialize_custom_inputs(specs, inputs_dir)

    results: Dict[str, SubprocessExecutionResult] = {}
    for strat in ("sequential", "concurrent", "heuristic"):
        res = run_custom_scheduler_experiment(
            specs=specs,
            strategy=strat,
            warmup=warmup,
            reps=reps,
            enable_telemetry=enable_telemetry,
            calibrate=calibrate,
            max_slowdown=max_slowdown,
            min_improvement=min_improvement,
            vram_margin=vram_margin,
            metric=metric,
            zero_cal=zero_cal,
            shared_inputs_dir=inputs_dir,
            shared_input_paths=shared_input_paths,
            shared_calibration_dir=cal_dir,
            run_parent_dir=bundle_dir,
            available_vram_bytes=available_vram_bytes,
            exe_path=exe_path,
        )
        results[strat] = res
        if not res.ok:
            break
    return results
