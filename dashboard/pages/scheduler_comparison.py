"""Page 4: Live Scheduler Comparison."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.analytics import build_live_comparison_df
from backend.config import DEFAULT_EXE_PATH, DEFAULT_HEURISTIC_POLICY, TIER_CONFIG_FILES
from backend.executor import (
    SubprocessExecutionResult,
    run_all_scheduler_comparisons,
    run_scheduler_experiment,
    validate_scheduler_args,
)
from components.charts import fig_live_scheduler_bars, fig_live_slowdown_bars
from components.status import badge_html, render_provenance_banner
from pages.agent_view import render_continuous_agent_tab


def _render_single_run_details(label: str, res: SubprocessExecutionResult) -> None:
    if not res.ok:
        st.error(f"**{label}** failed: {res.error_message}")
        if res.stderr:
            st.code(res.stderr, language="text")
        return

    rep = res.report_json or {}
    val_ok = bool(rep.get("all_validated", False))
    overlap = bool(rep.get("hardware_overlap_observed", False))
    st.markdown(
        f"<div class='dash-card'>"
        f"<b>{label}</b> &nbsp; "
        f"{badge_html('SUCCEEDED' if rep.get('all_succeeded') else 'FAILED', 'live' if rep.get('all_succeeded') else 'fail')} &nbsp; "
        f"{badge_html('CPU Validation: PASS' if val_ok else 'CPU Validation: FAIL', 'live' if val_ok else 'fail')} &nbsp; "
        f"{badge_html('HW Overlap: YES' if overlap else 'HW Overlap: NO', 'info' if overlap else 'unavailable')}<br>"
        f"<span style='font-size:12px;color:var(--text-muted);'>Run ID: <code>{res.run_id}</code> &nbsp;|&nbsp; "
        f"Output Dir: <code>{res.output_dir}</code></span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Kernel Makespan", f"{rep.get('total_kernel_makespan_ms', 0.0):.4f} ms")
    m2.metric("Host Makespan", f"{rep.get('total_host_makespan_ms', 0.0):.2f} ms")
    m3.metric("Max Kernel Slowdown", f"{rep.get('max_kernel_slowdown', 1.0):.4f}x")
    m4.metric("Host Throughput", f"{rep.get('host_throughput_wps', 0.0):.1f} w/s")
    peak_mib = float(rep.get("device_peak_vram_used_bytes", 0)) / (1024.0 * 1024.0)
    m5.metric("Device Peak VRAM", f"{peak_mib:.2f} MiB")

    if not res.records_df.empty:
        st.dataframe(res.records_df, width="stretch", hide_index=True)

    decisions = rep.get("decisions", [])
    if decisions:
        with st.expander(f"Scheduling Decisions ({label})", expanded=(rep.get("strategy") == "heuristic")):
            st.dataframe(pd.DataFrame(decisions), width="stretch", hide_index=True)

    with st.expander(f"CLI Command & Raw Output ({label})"):
        st.code(" ".join(res.command), language="powershell")
        if res.stdout:
            st.code(res.stdout, language="text")


def _render_manual_comparison_tab() -> None:
    if not DEFAULT_EXE_PATH.exists():
        render_provenance_banner(
            "UNAVAILABLE",
            f"Compiled CUDA executable not found at '{DEFAULT_EXE_PATH}'. "
            "Build the project with CMake + Ninja + MSVC 19.44 first.",
        )

    left_col, right_col = st.columns([1.35, 1.0])
    with left_col:
        c1, c2 = st.columns(2)
        with c1:
            tier_label = st.selectbox("Workload Size Tier", list(TIER_CONFIG_FILES.keys()), index=1)
        with c2:
            enable_telemetry = st.toggle(
                "Enable NVML Telemetry",
                value=False,
                help="Disable for clean timing without 28-41 ms NVML setup/teardown overhead.",
            )
        c3, c4 = st.columns(2)
        with c3:
            warmup = st.number_input("Warm-up Runs", min_value=0, max_value=20, value=2, step=1, key="sc_warm")
        with c4:
            reps = st.number_input("Repetitions", min_value=1, max_value=50, value=5, step=1, key="sc_reps")

        with st.expander("Heuristic Policy Thresholds (Defaults Match Phase 4-6 Policy)"):
            h1, h2, h3, h4 = st.columns(4)
            max_slowdown = h1.number_input(
                "Max Slowdown Limit (x)",
                min_value=1.0,
                max_value=5.0,
                value=float(DEFAULT_HEURISTIC_POLICY["max_slowdown"]),
                step=0.05,
            )
            min_improvement = h2.number_input(
                "Min Gain (%)",
                min_value=0.0,
                max_value=50.0,
                value=float(DEFAULT_HEURISTIC_POLICY["min_improvement"]),
                step=0.5,
            )
            vram_margin = h3.number_input(
                "VRAM Safety Margin",
                min_value=0.0,
                max_value=0.90,
                value=float(DEFAULT_HEURISTIC_POLICY["vram_margin"]),
                step=0.05,
            )
            metric_target = h4.selectbox("Target Metric", ["kernel", "end_to_end"], index=0)
            use_zero_cal = st.checkbox(
                "Zero-Calibration Predictor (Use static CUDA kernel/SM model instead of compatibility CSV)",
                value=False,
                key="sc_zcal",
                help="Predicts pairwise contention directly from CUDA Occupancy, SM wave count, and Arithmetic Intensity with zero prior calibration.",
            )

    with right_col:
        st.markdown(
            f"""
            <div class="dash-card">
                <div style="font-size:16px;font-weight:600;color:var(--navy);margin-bottom:8px;">Run summary</div>
                <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
                    <span class="tier-pill"><b>Tier:</b> {tier_label}</span>
                    <span class="tier-pill"><b>Warm-up:</b> {int(warmup)}</span>
                    <span class="tier-pill"><b>Reps:</b> {int(reps)}</span>
                    <span class="tier-pill"><b>Telemetry:</b> {'ON' if enable_telemetry else 'OFF'}</span>
                    <span class="tier-pill"><b>Limit:</b> {float(max_slowdown):.2f}x / {float(min_improvement):.1f}%</span>
                </div>
                <div style="font-size:13px;color:var(--text);line-height:1.5;">
                    <b>Sequential:</b> Runs each workload one after another on Stream 0 as the no-contention baseline.<br>
                    <b>Concurrent:</b> Launches all four workloads onto separate non-blocking streams without checks.<br>
                    <b>Heuristic:</b> Co-locates only beneficial pairs within the {float(max_slowdown):.2f}x slowdown and {int(float(vram_margin)*100)}% VRAM limits.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(key="action_dock_compare"):
        b1, b2, b3, b4 = st.columns([1, 1, 1, 1.35])

    def _run_one(strategy_key: str, display_name: str) -> None:
        err = validate_scheduler_args(
            strategy_key, tier_label, int(warmup), int(reps),
            float(max_slowdown), float(min_improvement), float(vram_margin), metric_target,
        )
        if err:
            st.error(err)
            return
        with st.spinner(f"Running {display_name} ({tier_label} tier)..."):
            res = run_scheduler_experiment(
                strategy=strategy_key,
                tier_label=tier_label,
                warmup=int(warmup),
                reps=int(reps),
                enable_telemetry=enable_telemetry,
                max_slowdown=float(max_slowdown),
                min_improvement=float(min_improvement),
                vram_margin=float(vram_margin),
                metric=metric_target,
                zero_cal=bool(use_zero_cal),
            )
        if "live_scheduler_runs" not in st.session_state:
            st.session_state["live_scheduler_runs"] = {}
        st.session_state["live_scheduler_runs"][strategy_key] = res

    if b1.button("RUN SEQUENTIAL", width="stretch"):
        _run_one("sequential", "Sequential Scheduler")
    if b2.button("RUN CONCURRENT", width="stretch"):
        _run_one("concurrent", "Concurrent Scheduler")
    if b3.button("RUN HEURISTIC", width="stretch"):
        _run_one("heuristic", "Performance-Aware Heuristic Scheduler")
    if b4.button("RUN ALL 3 COMPARISONS", type="primary", width="stretch"):
        err = validate_scheduler_args(
            "heuristic", tier_label, int(warmup), int(reps),
            float(max_slowdown), float(min_improvement), float(vram_margin), metric_target,
        )
        if err:
            st.error(err)
        else:
            with st.spinner(f"Running Sequential, Concurrent, and Heuristic on {tier_label} tier..."):
                all_res = run_all_scheduler_comparisons(
                    tier_label=tier_label,
                    warmup=int(warmup),
                    reps=int(reps),
                    enable_telemetry=enable_telemetry,
                    max_slowdown=float(max_slowdown),
                    min_improvement=float(min_improvement),
                    vram_margin=float(vram_margin),
                    metric=metric_target,
                    zero_cal=bool(use_zero_cal),
                )
            st.session_state["live_scheduler_runs"] = all_res

    runs = st.session_state.get("live_scheduler_runs", {})
    if not runs:
        render_provenance_banner(
            "HISTORICAL",
            "Click any RUN button above to execute live CUDA scheduling on the RTX 5060 Ti. "
            "Outputs are saved cleanly in results/dashboard_runs/ without changing historical data.",
        )
        return

    render_provenance_banner(
        "LIVE_EXECUTION",
        f"Showing {len(runs)} live ExecutionManager run(s) executed in this session.",
    )

    comp_df = build_live_comparison_df(runs)
    if not comp_df.empty:
        st.subheader("Live Comparison Summary")
        show_cols = [
            "strategy", "kernel_makespan_ms", "host_makespan_ms", "avg_kernel_slowdown",
            "max_kernel_slowdown", "host_throughput_wps", "device_peak_vram_mib",
            "hardware_overlap", "all_validated",
        ]
        st.dataframe(comp_df[show_cols], width="stretch", hide_index=True)

        # 3 concise, non-duplicate charts with clear explanations underneath
        ch1, ch2, ch3 = st.columns(3)
        with ch1:
            st.plotly_chart(
                fig_live_scheduler_bars(
                    comp_df, "kernel_makespan_ms", "kernel_makespan_stddev_ms",
                    "Kernel Makespan (ms)", "Kernel Makespan (ms)",
                ),
                width="stretch",
            )
            st.caption(
                "What this shows: Total GPU kernel execution time (CUDA Events, lower is faster). "
                "Shows whether overlapping streams actually shortened kernel runtime."
            )
        with ch2:
            st.plotly_chart(
                fig_live_scheduler_bars(
                    comp_df, "host_makespan_ms", "host_makespan_stddev_ms",
                    "End-to-End Makespan (ms)", "Wall-Clock Time (ms)",
                ),
                width="stretch",
            )
            st.caption(
                "What this shows: Full wall-clock latency including memory allocation, H2D/D2H transfers, "
                "and scheduling overhead (lower is faster)."
            )
        with ch3:
            st.plotly_chart(fig_live_slowdown_bars(comp_df), width="stretch")
            st.caption(
                "What this shows: Worst individual workload slowdown relative to solo execution (1.0x = no slowdown). "
                "Dashed line marks the 1.35x fairness limit."
            )

    st.subheader("Strategy Details")
    for key, title in [
        ("sequential", "A. Sequential Scheduler"),
        ("concurrent", "B. Uncontrolled Concurrent Scheduler"),
        ("heuristic", "C. Performance-Aware Heuristic Scheduler"),
    ]:
        if key in runs:
            _render_single_run_details(title, runs[key])


def render() -> None:
    st.title("Compare Schedulers")
    st.caption(
        "Run Sequential, Uncontrolled Concurrent, and Performance-Aware Heuristic schedulers manually or via the autonomous Continuous Workload Agent."
    )
    tab_manual, tab_agent = st.tabs(["Manual Scheduler Comparison", "Continuous Workload Agent"])
    with tab_manual:
        _render_manual_comparison_tab()
    with tab_agent:
        render_continuous_agent_tab()
