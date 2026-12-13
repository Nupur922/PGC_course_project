"""Loaders for historical Phase 3-6 CSV/JSON outputs and live dashboard run logs."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from backend.config import (
    CALIBRATION_DIRS,
    DASHBOARD_RUNS_DIR,
    DEMO_DIR,
    PHASE6_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
)


def safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_phase3_profiling() -> pd.DataFrame:
    return safe_read_csv(RESULTS_DIR / "profiling_results.csv")


def load_phase6_pairwise_summary() -> pd.DataFrame:
    return safe_read_csv(PHASE6_DIR / "all_pairwise_summary.csv")


def load_phase6_batch_summary() -> pd.DataFrame:
    return safe_read_csv(PHASE6_DIR / "batch_comparison_summary.csv")


def load_phase6_sensitivity_summary() -> pd.DataFrame:
    return safe_read_csv(PHASE6_DIR / "sensitivity_summary.csv")


def load_phase6_telemetry_summary() -> pd.DataFrame:
    return safe_read_csv(PHASE6_DIR / "telemetry_summary.csv")


def load_calibration_profiling(tier_label: str) -> pd.DataFrame:
    cal_dir = CALIBRATION_DIRS.get(tier_label)
    if cal_dir is None:
        return pd.DataFrame()
    return safe_read_csv(cal_dir / "profiling_results.csv")


def load_calibration_compatibility(tier_label: str) -> pd.DataFrame:
    cal_dir = CALIBRATION_DIRS.get(tier_label)
    if cal_dir is None:
        return pd.DataFrame()
    return safe_read_csv(cal_dir / "compatibility_matrix.csv")


def load_large_eval_telemetry(strategy: str) -> pd.DataFrame:
    return safe_read_csv(PHASE6_DIR / "eval" / "large" / strategy / "execution_telemetry.csv")


def load_latest_ctest_status() -> Dict[str, Any]:
    """Reads the latest actual CTest log if present under build/Testing/Temporary/LastTest.log."""
    log_path = PROJECT_ROOT / "build" / "Testing" / "Temporary" / "LastTest.log"
    if not log_path.exists():
        return {
            "available": False,
            "summary": "No CTest log found",
            "passed_count": None,
            "total_count": None,
            "last_modified": "Unavailable",
            "tests": [],
        }

    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
        tests: List[Dict[str, str]] = []
        current_name: Optional[str] = None
        for line in text.splitlines():
            m = re.match(r"^(?:\d+/\d+\s+)?Test:\s+(.+?)\s*$", line)
            if m:
                current_name = m.group(1).strip()
            elif current_name and ("Test Passed." in line or "Test Failed." in line):
                status = "Passed" if "Test Passed." in line else "Failed"
                tests.append({"name": current_name, "status": status})
                current_name = None

        passed = sum(1 for t in tests if t["status"] == "Passed")
        total = len(tests)
        mtime = pd.to_datetime(os.path.getmtime(log_path), unit="s").strftime("%Y-%m-%d %H:%M:%S")
        return {
            "available": total > 0,
            "summary": f"{passed}/{total} Passed" if total > 0 else "Unavailable",
            "passed_count": passed,
            "total_count": total,
            "last_modified": mtime,
            "tests": tests,
        }
    except Exception:
        return {
            "available": False,
            "summary": "Unavailable",
            "passed_count": None,
            "total_count": None,
            "last_modified": "Unavailable",
            "tests": [],
        }


def discover_execution_reports(include_historical: bool = True) -> List[Dict[str, Any]]:
    """Discovers live dashboard execution runs and optionally archived Phase 6 / demo reports."""
    entries: List[Dict[str, Any]] = []
    search_roots: List[tuple[str, Path]] = []

    if DASHBOARD_RUNS_DIR.exists():
        search_roots.append(("LIVE_EXECUTION", DASHBOARD_RUNS_DIR))
    if include_historical:
        if (PHASE6_DIR / "eval").exists():
            search_roots.append(("HISTORICAL_PHASE6", PHASE6_DIR / "eval"))
        if DEMO_DIR.exists():
            search_roots.append(("HISTORICAL_DEMO", DEMO_DIR))

    seen_paths = set()
    for origin, root in search_roots:
        for report_json in root.rglob("execution_report.json"):
            if report_json in seen_paths:
                continue
            seen_paths.add(report_json)
            data = safe_read_json(report_json)
            if not data:
                continue
            records_csv = report_json.parent / "execution_records.csv"
            telemetry_csv = report_json.parent / "execution_telemetry.csv"
            custom_meta = (
                safe_read_json(report_json.parent / "custom_metadata.json")
                if origin == "LIVE_EXECUTION"
                else None
            )
            mtime = pd.to_datetime(os.path.getmtime(report_json), unit="s").strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            entries.append({
                "origin": origin,
                "run_id": data.get("run_id", report_json.parent.name),
                "scheduler": data.get("scheduler_name", "Unknown"),
                "strategy": data.get("strategy", ""),
                "timestamp": mtime,
                "is_custom": custom_meta is not None,
                "custom_metadata": custom_meta,
                "all_succeeded": bool(data.get("all_succeeded", False)),
                "all_validated": bool(data.get("all_validated", False)),
                "hardware_overlap_observed": bool(data.get("hardware_overlap_observed", False)),
                "total_kernel_makespan_ms": data.get("total_kernel_makespan_ms"),
                "total_host_makespan_ms": data.get("total_host_makespan_ms"),
                "scheduling_overhead_ms": data.get("scheduling_overhead_ms"),
                "execution_overhead_ms": data.get("execution_overhead_ms"),
                "telemetry_overhead_ms": data.get("telemetry_overhead_ms"),
                "kernel_throughput_wps": data.get("kernel_throughput_wps"),
                "host_throughput_wps": data.get("host_throughput_wps"),
                "avg_kernel_slowdown": data.get("avg_kernel_slowdown"),
                "max_kernel_slowdown": data.get("max_kernel_slowdown"),
                "device_peak_vram_used_bytes": data.get("device_peak_vram_used_bytes"),
                "report_json_path": report_json,
                "records_csv_path": records_csv if records_csv.exists() else None,
                "telemetry_csv_path": telemetry_csv if telemetry_csv.exists() else None,
                "report_data": data,
            })

    entries.sort(key=lambda e: (0 if e["origin"] == "LIVE_EXECUTION" else 1, e["timestamp"]), reverse=False)
    # Sort newest first within LIVE_EXECUTION, then historical
    live = sorted(
        [e for e in entries if e["origin"] == "LIVE_EXECUTION"],
        key=lambda e: e["timestamp"],
        reverse=True,
    )
    hist = sorted(
        [e for e in entries if e["origin"] != "LIVE_EXECUTION"],
        key=lambda e: e["timestamp"],
        reverse=True,
    )
    return live + hist
