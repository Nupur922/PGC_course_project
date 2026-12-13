"""Page 3: Workload Manager."""

from __future__ import annotations

import streamlit as st

from backend.config import DEFAULT_EXE_PATH, TIER_CONFIG_FILES, WORKLOAD_SPECS
from backend.executor import run_workload_experiment, validate_workload_args
from components.status import badge_html, render_provenance_banner
from ui_theme import render_workload_metric_grid


def render() -> None:
    st.title("Run Workloads")
    st.caption(
        "Configure and run individual CUDA workloads or the complete 4-workload suite through gpu_manager.exe with CPU reference validation."
    )

    if not DEFAULT_EXE_PATH.exists():
        render_provenance_banner(
            "UNAVAILABLE",
            f"Compiled CUDA executable missing at '{DEFAULT_EXE_PATH}'. Build with CMake + Ninja + MSVC 19.44 first.",
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        mode_choice = st.selectbox(
            "Workload Selection",
            options=["matmul", "conv2d", "vecadd", "reduction", "ALL_4_WORKLOADS"],
            format_func=lambda k: (
                "Complete 4-Workload Suite (Solo Profile)"
                if k == "ALL_4_WORKLOADS"
                else f"{WORKLOAD_SPECS[k].display_name} ({k})"
            ),
        )
    with c2:
        tier_label = st.selectbox("Workload Size Tier", list(TIER_CONFIG_FILES.keys()), index=1)
    with c3:
        warmup = st.number_input("Warm-up Runs", min_value=0, max_value=20, value=2, step=1)
    with c4:
        reps = st.number_input("Repetitions", min_value=1, max_value=50, value=5, step=1)

    run_all = mode_choice == "ALL_4_WORKLOADS"
    workload_key = None if run_all else mode_choice

    st.subheader("Selected Configuration")
    cfg_col, act_col = st.columns([3, 2])
    with cfg_col:
        if run_all:
            st.info(
                f"Running complete 4-workload suite from `{TIER_CONFIG_FILES[tier_label].name}` "
                f"(Tier: **{tier_label}**, Warm-up: **{int(warmup)}**, Repetitions: **{int(reps)}**) with CPU reference validation."
            )
            rows = []
            for k, spec in WORKLOAD_SPECS.items():
                rows.append({
                    "Workload": spec.display_name,
                    "ID": k,
                    "Tier": tier_label,
                    "Parameters": ", ".join(f"{pk}={pv}" for pk, pv in spec.tier_params[tier_label].items()),
                    "Characteristics": spec.characteristics,
                })
            st.table(rows)
        else:
            spec = WORKLOAD_SPECS[workload_key]
            params = spec.tier_params[tier_label]
            chips = " ".join(f"<span class='tier-pill'><b>{k}</b>={v}</span>" for k, v in params.items())
            st.markdown(
                f"<div class='dash-card' style='padding:14px 16px;'>"
                f"<div style='display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px;'>"
                f"<span><b>{spec.display_name}</b> <span class='mono' style='font-size:12px;color:var(--text-muted);'>({spec.key} · {tier_label})</span></span>"
                f"<span>{chips} <span class='tier-pill'><b>warmup</b>={int(warmup)}</span> <span class='tier-pill'><b>reps</b>={int(reps)}</span></span>"
                f"</div>"
                f"<div style='color:var(--text-muted);font-size:12px;margin-top:6px;'>{spec.characteristics}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    with act_col:
        last_prev = st.session_state.get("last_workload_result")
        status_txt = (
            f"Last run `{last_prev.run_id}` finished ({'PASS' if last_prev.ok else 'FAIL'})."
            if last_prev is not None
            else "Ready to run on NVIDIA RTX 5060 Ti."
        )
        st.markdown(
            f"<div class='dash-card' style='padding:14px 16px;'>"
            f"<div style='font-size:12px;font-weight:600;text-transform:uppercase;color:var(--text-muted);'>Execution Readiness</div>"
            f"<div style='font-size:13px;color:var(--text);margin-top:4px;'>{status_txt}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with st.container(key="action_dock_run"):
        r_info, r_btn = st.columns([3, 1.4])
        with r_info:
            st.markdown(
                "<div style='font-size:13px;color:var(--text-muted);padding-top:10px;'>"
                "Executes live CUDA kernels via <code>gpu_manager.exe</code> with CPU reference validation."
                "</div>",
                unsafe_allow_html=True,
            )
        with r_btn:
            run_clicked = st.button("Run Workload Execution", type="primary", width="stretch")

    if run_clicked:
        val_err = validate_workload_args(workload_key, tier_label, int(warmup), int(reps), run_all)
        if val_err:
            st.error(val_err)
        else:
            with st.spinner("Executing CUDA workload(s) on NVIDIA RTX 5060 Ti..."):
                res = run_workload_experiment(
                    workload_key=workload_key,
                    tier_label=tier_label,
                    warmup=int(warmup),
                    reps=int(reps),
                    run_all=run_all,
                )
            st.session_state["last_workload_result"] = res

    last_res = st.session_state.get("last_workload_result")
    if last_res is not None:
        st.divider()
        st.subheader("Execution Output & CPU Validation")
        if last_res.ok:
            render_provenance_banner(
                "LIVE_EXECUTION",
                f"Run {last_res.run_id} completed (exit code 0). Command: {' '.join(last_res.command)}",
            )
        else:
            render_provenance_banner(
                "FAIL",
                f"Run {last_res.run_id} failed: {last_res.error_message}",
            )

        if not last_res.records_df.empty:
            st.dataframe(last_res.records_df, width="stretch", hide_index=True)
        elif last_res.parsed_workload_reports:
            for blk in last_res.parsed_workload_reports:
                render_workload_metric_grid(blk)

        with st.expander("Raw stdout / stderr"):
            if last_res.stdout:
                st.code(last_res.stdout, language="text")
            if last_res.stderr:
                st.code(last_res.stderr, language="text")
