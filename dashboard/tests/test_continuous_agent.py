"""Unit, live GPU execution, and Streamlit AppTest tests for ContinuousWorkloadAgent."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import pytest

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from backend.config import DASHBOARD_RUNS_DIR, PHASE6_DIR
from backend.continuous_agent import (
    AGENT_PROFILES,
    AGENT_RUNS_DIR,
    AgentConfig,
    ContinuousWorkloadAgent,
    generate_workload_batch,
    get_continuous_agent,
)
from backend.executor import run_scheduler_experiment


def test_generate_workload_batch_profiles_and_shapes() -> None:
    for profile in AGENT_PROFILES:
        specs = generate_workload_batch(batch_idx=1, profile=profile, count=4, seed=123)
        assert len(specs) == 4
        ids = [s.workload_id for s in specs]
        types = {s.workload_type for s in specs}
        assert len(set(ids)) == 4
        assert types == {"matmul", "conv2d", "vecadd", "reduction"}
        for s in specs:
            assert s.estimated_vram_bytes > 0

    with pytest.raises(ValueError):
        generate_workload_batch(1, "bad_profile", 3)
    with pytest.raises(ValueError):
        generate_workload_batch(1, "small_bursts", 1)


def test_live_continuous_agent_cycles_and_memory() -> None:
    before_phase6_mtimes = {p: p.stat().st_mtime for p in PHASE6_DIR.rglob("*.csv")}
    before_dirs = set(AGENT_RUNS_DIR.iterdir()) if AGENT_RUNS_DIR.exists() else set()
    agent = ContinuousWorkloadAgent()
    try:
        # 1. Benchmark & Verdict cycle (Compare All 3 Strategies)
        cfg_cmp = AgentConfig(
            profile="small_bursts",
            dispatch_mode="compare_all",
            max_batches=2,
            workloads_per_batch=2,
            interval_sec=0.0,
            warmup=1,
            reps=1,
            enable_telemetry=False,
            calibrate=True,
            seed=7,
        )
        res1 = agent.run_single_cycle_sync(1, cfg_cmp)
        assert res1["all_validated"] is True
        assert res1["seq_kernel_ms"] > 0
        assert res1["conc_kernel_ms"] > 0
        assert res1["heur_kernel_ms"] > 0

        # 2. Autonomous adaptive cycle using compatibility memory
        cfg_auto = AgentConfig(
            profile="small_bursts",
            dispatch_mode="autonomous_adaptive",
            max_batches=2,
            workloads_per_batch=2,
            interval_sec=0.0,
            warmup=1,
            reps=1,
            enable_telemetry=False,
            calibrate=True,
            seed=7,
        )
        res2 = agent.run_single_cycle_sync(2, cfg_auto)
        assert res2["all_validated"] is True

        snap = agent.snapshot()
        assert snap["totals"]["batches_done"] == 2
        assert snap["totals"]["validations_passed"] == snap["totals"]["validations_total"]
        assert len(snap["compatibility_memory"]) >= 1
        phases_seen = {entry["phase"] for entry in snap["activity_log"]}
        assert {"PERCEIVE", "GENERATE", "ADMISSION_CHECK", "EXECUTE", "ANALYZE", "LEARN"}.issubset(phases_seen)

        # 3. Background thread start -> stop lifecycle
        cfg_bg = AgentConfig(
            profile="small_bursts",
            dispatch_mode="autonomous_adaptive",
            max_batches=1,
            workloads_per_batch=2,
            interval_sec=0.0,
            warmup=1,
            reps=1,
            calibrate=True,
            seed=11,
        )
        assert agent.start(cfg_bg) is True
        deadline = time.time() + 45.0
        while agent.is_running() and time.time() < deadline:
            time.sleep(0.2)
        assert not agent.is_running()
        assert agent.snapshot()["state"] == "COMPLETED"

        # Verify historical Phase 6 CSVs stayed untouched
        for p, old_mtime in before_phase6_mtimes.items():
            assert p.stat().st_mtime == old_mtime
    finally:
        agent.stop()
        if AGENT_RUNS_DIR.exists():
            after_dirs = set(AGENT_RUNS_DIR.iterdir())
            for d in after_dirs - before_dirs:
                if d.is_dir():
                    shutil.rmtree(d, ignore_errors=True)


def test_streamlit_continuous_agent_ui_renders_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    get_continuous_agent().reset()
    app_path = DASHBOARD_DIR / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Compare Schedulers").run()
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "Manual Scheduler Comparison",
        "Continuous Workload Agent",
    ]
    assert any(b.key == "agent_start_btn" for b in at.button)
    assert any(b.key == "agent_stop_btn" for b in at.button)
    assert any(b.key == "agent_reset_btn" for b in at.button)
    assert any(c.key == "sc_zcal" for c in at.checkbox)
    assert any(c.key == "ag_zcal" for c in at.checkbox)


def test_zero_cal_scheduler_and_agent_execution() -> None:
    before_dirs = set(AGENT_RUNS_DIR.iterdir()) if AGENT_RUNS_DIR.exists() else set()
    created_run = None
    agent = ContinuousWorkloadAgent()
    try:
        res = run_scheduler_experiment(
            strategy="heuristic",
            tier_label="Large",
            warmup=1,
            reps=1,
            enable_telemetry=False,
            zero_cal=True,
        )
        created_run = res.output_dir
        assert res.ok is True, f"zero_cal scheduler failed: {res.error_message}"
        assert res.report_json is not None and res.report_json["all_validated"] is True
        decs = res.report_json.get("decisions", [])
        assert any("[Zero-Cal]" in str(d.get("reason", "")) for d in decs)
        assert "--zero-cal" in res.command

        cfg_z = AgentConfig(
            profile="small_bursts",
            dispatch_mode="autonomous_adaptive",
            max_batches=1,
            workloads_per_batch=2,
            interval_sec=0.0,
            warmup=1,
            reps=1,
            calibrate=False,
            zero_cal=True,
            seed=21,
        )
        out = agent.run_single_cycle_sync(1, cfg_z)
        assert out["all_validated"] is True
        assert any("Zero-Cal Analytical Predictor" in e["message"] for e in agent.snapshot()["activity_log"])
    finally:
        agent.stop()
        if created_run and created_run.exists() and DASHBOARD_RUNS_DIR in created_run.parents:
            shutil.rmtree(created_run, ignore_errors=True)
        if AGENT_RUNS_DIR.exists():
            for d in set(AGENT_RUNS_DIR.iterdir()) - before_dirs:
                if d.is_dir():
                    shutil.rmtree(d, ignore_errors=True)
