"""Integration & unit tests for the Review-2 dashboard backend (zero fabricated data)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from backend.analytics import build_live_comparison_df, enrich_pairwise_for_tier
from backend.config import DASHBOARD_RUNS_DIR, DEFAULT_EXE_PATH, PHASE6_DIR
from backend.executor import (
    run_all_scheduler_comparisons,
    run_scheduler_experiment,
    run_workload_experiment,
    validate_scheduler_args,
    validate_workload_args,
)
from backend.gpu_monitor import poll_live_telemetry, query_cuda_device_info
from backend.result_loader import (
    discover_execution_reports,
    load_calibration_compatibility,
    load_latest_ctest_status,
    load_phase3_profiling,
    load_phase6_batch_summary,
    load_phase6_pairwise_summary,
    load_phase6_sensitivity_summary,
)


def test_historical_loaders_preserve_real_csvs() -> None:
    prof = load_phase3_profiling()
    pair = load_phase6_pairwise_summary()
    batch = load_phase6_batch_summary()
    sens = load_phase6_sensitivity_summary()

    assert len(prof) == 12
    assert len(pair) == 18
    assert len(batch) == 15
    assert len(sens) == 24

    compat_med = load_calibration_compatibility("Medium")
    enriched = enrich_pairwise_for_tier(pair, compat_med, batch.iloc[0:0], "medium")
    assert len(enriched) == 6
    assert set(enriched["original_decision"]).issubset({"ACCEPTED", "REJECTED", "UNAVAILABLE"})


def test_live_gpu_telemetry_and_cuda_device_info() -> None:
    tel = poll_live_telemetry(0)
    assert tel.telemetry_state in {"LIVE", "UNAVAILABLE"}
    if tel.telemetry_state == "LIVE":
        assert "RTX 5060 Ti" in tel.device_name
        assert tel.vram_total_mib is not None and tel.vram_total_mib > 0

    cuda_info = query_cuda_device_info(DEFAULT_EXE_PATH)
    assert cuda_info.get("status") == "LIVE"
    assert "RTX 5060 Ti" in cuda_info.get("GPU name", "")

    ctest = load_latest_ctest_status()
    assert ctest["available"] is True
    assert ctest["passed_count"] == ctest["total_count"]


def test_invalid_configurations_and_missing_executable() -> None:
    assert validate_workload_args("invalid_wl", "Medium", 2, 5, False) is not None
    assert validate_workload_args("matmul", "BadTier", 2, 5, False) is not None
    assert validate_workload_args("matmul", "Medium", -1, 5, False) is not None
    assert validate_workload_args("matmul", "Medium", 2, 0, False) is not None

    assert validate_scheduler_args("invalid_strat", "Medium", 2, 5, 1.35, 5.0, 0.1, "kernel") is not None
    assert validate_scheduler_args("heuristic", "Medium", 2, 5, 0.9, 5.0, 0.1, "kernel") is not None
    assert validate_scheduler_args("heuristic", "Medium", 2, 5, 1.35, 5.0, 1.0, "kernel") is not None

    missing_exe = Path("C:/nonexistent_dir_for_test/gpu_manager.exe")
    bad_wl = run_workload_experiment("vecadd", "Small", warmup=1, reps=1, exe_path=missing_exe)
    assert bad_wl.ok is False
    assert "not found" in bad_wl.error_message.lower()

    bad_sched = run_scheduler_experiment("sequential", "Small", warmup=1, reps=1, exe_path=missing_exe)
    assert bad_sched.ok is False
    assert "not found" in bad_sched.error_message.lower()


def test_live_workload_and_all_three_schedulers_and_comparison() -> None:
    created_dirs = []
    try:
        # 1. Single workload execution
        wl_res = run_workload_experiment("vecadd", "Small", warmup=1, reps=2)
        assert wl_res.ok is True
        assert len(wl_res.parsed_workload_reports) == 1
        assert wl_res.parsed_workload_reports[0].get("Validation status") == "PASS"

        # 2. Combined 3-scheduler comparison (Sequential, Concurrent, Heuristic) on Small tier
        before_phase6_mtimes = {
            p: p.stat().st_mtime for p in PHASE6_DIR.rglob("*.csv")
        }

        comp = run_all_scheduler_comparisons(
            tier_label="Small",
            warmup=1,
            reps=2,
            enable_telemetry=False,
        )
        assert set(comp.keys()) == {"sequential", "concurrent", "heuristic"}
        for strat, res in comp.items():
            if res.output_dir:
                created_dirs.append(res.output_dir)
            assert res.ok is True, f"{strat} failed: {res.error_message}"
            assert res.report_json is not None
            assert res.report_json["all_succeeded"] is True
            assert res.report_json["all_validated"] is True
            assert not res.records_df.empty

        comp_df = build_live_comparison_df(comp)
        assert len(comp_df) == 3

        # Verify discovered logs include these live runs and CSV/JSON files exist
        reports = discover_execution_reports(include_historical=True)
        live_ids = {r["run_id"] for r in reports if r["origin"] == "LIVE_EXECUTION"}
        for res in comp.values():
            assert res.run_id in live_ids
            assert (res.output_dir / "execution_records.csv").exists()
            assert (res.output_dir / "execution_report.json").exists()

        # Verify no Phase 6 historical CSVs were modified
        for p, old_mtime in before_phase6_mtimes.items():
            assert p.stat().st_mtime == old_mtime
    finally:
        for d in created_dirs:
            if d.exists() and DASHBOARD_RUNS_DIR in d.parents:
                shutil.rmtree(d, ignore_errors=True)
