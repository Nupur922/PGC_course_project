"""Live Continuous Workload Feeder & Closed-Loop Scheduling Agent view."""

from __future__ import annotations

import html
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from backend.config import DEFAULT_EXE_PATH, DEFAULT_HEURISTIC_POLICY
from backend.continuous_agent import (
    AGENT_MODES,
    AGENT_PROFILES,
    PIPELINE_PHASES,
    AgentConfig,
    ContinuousWorkloadAgent,
    get_continuous_agent,
)
from components.charts import fig_agent_makespan_timeline, fig_agent_slowdown_timeline
from components.metric_cards import render_kpi_card
from components.status import badge_html, render_provenance_banner


def _render_pipeline_stepper(current_phase: str, state: str) -> None:
    try:
        active_idx = PIPELINE_PHASES.index(current_phase)
    except ValueError:
        active_idx = len(PIPELINE_PHASES) if state == "COMPLETED" else -1

    cells: List[str] = []
    for idx, phase in enumerate(PIPELINE_PHASES):
        label = phase.replace("_", " ")
        cls = "agent-step"
        if state == "COMPLETED":
            cls += " agent-step-done"
        elif idx == active_idx and state == "RUNNING":
            cls += " agent-step-active"
        elif active_idx >= 0 and idx < active_idx:
            cls += " agent-step-done"
        cells.append(f"<div class='{cls}'>{idx + 1}. {html.escape(label)}</div>")

    st.markdown(f"<div class='agent-stepper'>{''.join(cells)}</div>", unsafe_allow_html=True)


def _render_activity_stream(entries: List[Dict[str, Any]]) -> None:
    if not entries:
        st.markdown(
            "<div class='agent-terminal'>[IDLE] Click 'Start Autonomous Agent' to stream live Perceive -> Generate -> Execute -> Learn events.</div>",
            unsafe_allow_html=True,
        )
        return

    lines: List[str] = []
    for item in reversed(entries[-35:]):
        t = html.escape(str(item.get("time", "")))
        b = item.get("batch", 0)
        ph = html.escape(str(item.get("phase", "")))
        msg = html.escape(str(item.get("message", "")))
        lvl = str(item.get("level", "INFO"))
        lvl_tag = f"[{lvl}] " if lvl in {"WARN", "ERROR", "PASS"} else ""
        b_tag = f"B{b}" if b else "SYS"
        lines.append(f"<div><span style='opacity:0.7;'>[{t} | {b_tag} | {ph}]</span> {lvl_tag}{msg}</div>")

    st.markdown(f"<div class='agent-terminal'>{''.join(lines)}</div>", unsafe_allow_html=True)


def _render_live_agent_snapshot(agent: ContinuousWorkloadAgent) -> None:
    snap = agent.snapshot()
    state = snap["state"]
    phase = snap["current_phase"]
    cur_b = int(snap["current_batch"])
    max_b = max(1, int(snap["max_batches"]))
    totals = snap["totals"]

    if state == "RUNNING":
        in_flight = f" ({snap['current_strategy_in_flight'].upper()})" if snap["current_strategy_in_flight"] else ""
        wait_note = f" — next arrival in {snap['next_arrival_in_s']:.1f}s" if snap["next_arrival_in_s"] > 0 else ""
        render_provenance_banner(
            "LIVE",
            f"Agent RUNNING: Batch {cur_b}/{max_b} | Phase: {phase}{in_flight}{wait_note} | Updated {snap['updated_at']}",
        )
    elif state == "COMPLETED":
        render_provenance_banner(
            "LIVE_EXECUTION",
            f"Agent COMPLETED {totals['batches_done']}/{max_b} autonomous batches at {snap['updated_at']}. All artifacts saved under results/dashboard_runs/_agent_batches/.",
        )
    elif state == "STOPPED":
        render_provenance_banner(
            "UNAVAILABLE",
            f"Agent STOPPED after {totals['batches_done']} completed batch(es) ({snap['updated_at']}).",
        )
    elif state == "ERROR":
        render_provenance_banner(
            "FAIL",
            f"Agent ERROR: {snap['error_message'] or 'See activity stream below.'}",
        )
    else:
        render_provenance_banner(
            "HISTORICAL",
            "Agent is IDLE. Configure arrival stream above and click 'Start Autonomous Agent' for continuous live execution.",
        )

    _render_pipeline_stepper(phase, state)
    prog_val = min(1.0, float(totals["batches_done"] + totals["batches_failed"]) / float(max_b)) if state != "IDLE" else 0.0
    st.progress(prog_val, text=f"Batch Progress: {totals['batches_done']} completed / {max_b} scheduled")

    # 4 Live Agent KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    val_rate = (
        f"{totals['validations_passed']}/{totals['validations_total']} PASS"
        if totals["validations_total"] > 0
        else "0/0"
    )
    with k1:
        render_kpi_card(
            "Batches Completed",
            f"{totals['batches_done']} / {max_b}",
            f"Failed/Rejected: {totals['batches_failed']}",
            badge_label=state,
            badge_tone="live" if state in {"RUNNING", "COMPLETED"} else "unavailable",
            accent_color="var(--teal)",
        )
    with k2:
        render_kpi_card(
            "CUDA Workloads Validated",
            str(totals["workloads_dispatched"]),
            f"CPU Check: {val_rate}",
            accent_color="var(--teal)",
        )
    with k3:
        render_kpi_card(
            "Contention Spikes Guarded",
            str(totals["spikes_prevented"]),
            f"Co-located: {totals['co_located_pairs']} | Rejected: {totals['rejected_pairs']}",
            accent_color="var(--navy)",
        )
    with k4:
        render_kpi_card(
            "Adaptive Slowdown Guard",
            f"{snap['adaptive_slowdown_limit']:.2f}x",
            f"Pairs in Online Memory: {len(snap['compatibility_memory'])}",
            accent_color="var(--navy)",
        )

    # Current Queue + Live NVML vs Live Agent Activity Stream
    left_live, right_live = st.columns([1.05, 1.35])
    with left_live:
        st.subheader("Current Synthesized Batch & Live GPU")
        tel = snap["current_telemetry"]
        if tel and tel.get("telemetry_state") == "LIVE":
            st.markdown(
                f"<div class='dash-card'>"
                f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
                f"<span style='font-weight:600;color:var(--navy);'>{html.escape(str(tel.get('device_name', 'RTX 5060 Ti')))}</span>"
                f"{badge_html('LIVE NVML', 'live')}"
                f"</div>"
                f"<div class='mono' style='font-size:12px;color:var(--text-muted);margin-top:6px;'>"
                f"Util: {tel.get('gpu_util_pct', 0):.0f}% | Free VRAM: {tel.get('vram_free_mib', 0):,.1f} MiB | "
                f"Temp: {tel.get('temperature_c', 0):.0f}°C | Power: {tel.get('power_w', 0):.1f} W"
                f"</div></div>",
                unsafe_allow_html=True,
            )
        if snap["current_queue"]:
            st.dataframe(pd.DataFrame(snap["current_queue"]), width="stretch", hide_index=True)
        else:
            st.caption("No synthesized workload batch queued yet.")

        if snap["batch_history"]:
            latest = snap["batch_history"][-1]
            v_badge = badge_html("VERIFIED PASS", "live") if latest["all_validated"] else badge_html("CHECK", "warn")
            st.markdown(
                f"<div class='dash-card'>"
                f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
                f"<span style='font-weight:600;color:var(--navy);'>Latest Batch #{latest['batch']} Verdict</span>"
                f"{v_badge}</div>"
                f"<div style='font-size:13px;color:var(--text);margin-top:6px;'>{html.escape(str(latest['verdict']))}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    with right_live:
        st.subheader("Live Agent Activity Stream")
        _render_activity_stream(snap["activity_log"])

    # Live Charts + Tables
    history = snap["batch_history"]
    if history:
        hist_df = pd.DataFrame(history)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(fig_agent_makespan_timeline(hist_df), width="stretch")
            st.caption(
                "What this shows: Live GPU kernel makespan across synthesized agent batches (lower is faster)."
            )
        with c2:
            st.plotly_chart(
                fig_agent_slowdown_timeline(hist_df, float(snap["adaptive_slowdown_limit"])),
                width="stretch",
            )
            st.caption(
                "What this shows: Worst per-workload kernel slowdown per batch. Dashed orange line tracks the agent's active slowdown guard."
            )

        st.subheader("Agent Batch Execution History")
        disp_cols = [
            "batch", "timestamp", "workloads", "est_vram_mib",
            "seq_kernel_ms", "conc_kernel_ms", "heur_kernel_ms",
            "conc_max_slowdown", "heur_max_slowdown", "adaptive_limit",
            "co_located_pairs", "rejected_pairs", "all_validated", "verdict",
        ]
        avail_cols = [c for c in disp_cols if c in hist_df.columns]
        st.dataframe(hist_df[avail_cols], width="stretch", hide_index=True)

    mem_rows = snap["compatibility_memory"]
    if mem_rows:
        st.subheader("Online Compatibility Memory (Updated Across Batches)")
        st.dataframe(pd.DataFrame(mem_rows), width="stretch", hide_index=True)


@st.fragment(run_every=1.5)
def _render_live_agent_polling_fragment(agent: ContinuousWorkloadAgent) -> None:
    _render_live_agent_snapshot(agent)
    # Trigger one parent rerun once the background thread finishes so action dock buttons unlock cleanly
    if not agent.is_running() and st.session_state.get("_agent_was_running", False):
        st.session_state["_agent_was_running"] = False
        st.rerun()


def render_continuous_agent_tab() -> None:
    """Renders controls and real-time live observability for ContinuousWorkloadAgent."""
    agent = get_continuous_agent()
    running = agent.is_running()
    if running:
        st.session_state["_agent_was_running"] = True

    c1, c2, c3, c4, c5 = st.columns([1.4, 1.4, 0.8, 0.8, 0.9])
    with c1:
        profile = st.selectbox(
            "Workload Stream Profile",
            list(AGENT_PROFILES.keys()),
            format_func=lambda k: AGENT_PROFILES[k],
            disabled=running,
            key="ag_profile",
        )
    with c2:
        mode = st.selectbox(
            "Agent Dispatch Mode",
            list(AGENT_MODES.keys()),
            format_func=lambda k: AGENT_MODES[k],
            disabled=running,
            key="ag_mode",
        )
    with c3:
        max_batches = int(
            st.number_input("Batches", min_value=1, max_value=30, value=5, step=1, disabled=running, key="ag_batches")
        )
    with c4:
        wls_per_batch = int(
            st.number_input("WLs / Batch", min_value=2, max_value=4, value=3, step=1, disabled=running, key="ag_wls")
        )
    with c5:
        interval_sec = float(
            st.number_input("Interval (s)", min_value=0.0, max_value=30.0, value=1.5, step=0.5, disabled=running, key="ag_int")
        )

    with st.expander("Agent Execution & Adaptive Policy Settings"):
        p1, p2, p3, p4, p5, p6 = st.columns(6)
        warmup = int(p1.number_input("Warm-up", min_value=0, max_value=10, value=1, step=1, disabled=running, key="ag_warm"))
        reps = int(p2.number_input("Repetitions", min_value=1, max_value=20, value=2, step=1, disabled=running, key="ag_reps"))
        max_slow = float(
            p3.number_input(
                "Initial Slowdown Limit (x)",
                min_value=1.0,
                max_value=5.0,
                value=float(DEFAULT_HEURISTIC_POLICY["max_slowdown"]),
                step=0.05,
                disabled=running,
                key="ag_slow",
            )
        )
        min_imp = float(
            p4.number_input(
                "Min Gain (%)",
                min_value=0.0,
                max_value=50.0,
                value=float(DEFAULT_HEURISTIC_POLICY["min_improvement"]),
                step=0.5,
                disabled=running,
                key="ag_imp",
            )
        )
        metric = p5.selectbox("Target Metric", ["kernel", "end_to_end"], index=0, disabled=running, key="ag_metric")
        seed = int(p6.number_input("Seed", min_value=0, max_value=99999, value=42, step=1, disabled=running, key="ag_seed"))
        use_zero_cal = st.checkbox(
            "Zero-Calibration Predictor (Instant static contention prediction — skips pre-calibration)",
            value=False,
            disabled=running,
            key="ag_zcal",
        )

    with st.container(key="action_dock_agent"):
        b1, b2, b3 = st.columns([1.4, 1.0, 1.0])
        can_start = DEFAULT_EXE_PATH.exists() and not running
        if b1.button("Start Autonomous Agent", type="primary", disabled=not can_start, width="stretch", key="agent_start_btn"):
            cfg = AgentConfig(
                profile=profile,
                dispatch_mode=mode,
                max_batches=max_batches,
                workloads_per_batch=wls_per_batch,
                interval_sec=interval_sec,
                warmup=warmup,
                reps=reps,
                calibrate=(not use_zero_cal),
                zero_cal=use_zero_cal,
                max_slowdown=max_slow,
                min_improvement=min_imp,
                metric=metric,
                seed=seed,
            )
            agent.start(cfg)
            st.session_state["_agent_was_running"] = True
            st.rerun()
        if b2.button("Stop Agent", disabled=not running, width="stretch", key="agent_stop_btn"):
            agent.stop()
            st.rerun()
        if b3.button("Reset Agent History", disabled=running, width="stretch", key="agent_reset_btn"):
            agent.reset()
            st.session_state["_agent_was_running"] = False
            st.rerun()

    if agent.is_running():
        _render_live_agent_polling_fragment(agent)
    else:
        _render_live_agent_snapshot(agent)
