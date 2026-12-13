"""Page 5: Historical Research Results (Consolidated Scheduler, Pairwise & Policy Findings)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.analytics import enrich_pairwise_for_tier
from backend.config import PHASE6_DIR, TIER_CONFIG_FILES
from backend.result_loader import (
    load_calibration_compatibility,
    load_large_eval_telemetry,
    load_phase6_batch_summary,
    load_phase6_pairwise_summary,
    load_phase6_sensitivity_summary,
    safe_read_json,
)
from components.charts import (
    fig_historical_batch_metric,
    fig_historical_sensitivity,
    fig_historical_telemetry_over_time,
    fig_pairwise_tier_bars,
)
from components.status import badge_html, render_provenance_banner


def render() -> None:
    st.title("Research Results")
    st.caption(
        "Consolidated Phase 3–6 benchmarks, pairwise interference findings, and heuristic policy validation on the RTX 5060 Ti."
    )

    render_provenance_banner(
        "HISTORICAL",
        "All charts below come directly from archived Phase 6 CSV/JSON experiment files (results/phase6/).",
    )

    batch_df = load_phase6_batch_summary()
    pairwise_df = load_phase6_pairwise_summary()
    sens_df = load_phase6_sensitivity_summary()

    tab_bench, tab_pairs, tab_vram = st.tabs(
        ["Scheduler Benchmarks", "Pairwise Co-location (6 Pairs)", "VRAM, Utilization & Policy"]
    )

    # --- Tab 1: Scheduler Benchmarks (2 crisp charts + summary table) ---
    with tab_bench:
        c_f1, c_f2 = st.columns([2, 1.4])
        with c_f1:
            sel_tiers = st.multiselect(
                "Tiers to Display",
                ["small", "medium", "large"],
                default=["small", "medium", "large"],
                key="rf_tiers",
            )
        with c_f2:
            tel_mode = st.radio(
                "Telemetry Mode (Host Timing)",
                ["telemetry_off", "telemetry_on"],
                horizontal=True,
                help="telemetry_on adds 28-41 ms NVML setup/thread-join host overhead.",
            )

        f_batch = (
            batch_df[batch_df["tier"].isin(sel_tiers) & (batch_df["telemetry_mode"] == tel_mode)].copy()
            if not batch_df.empty
            else pd.DataFrame()
        )

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                fig_historical_batch_metric(
                    f_batch,
                    "total_kernel_makespan_ms",
                    "total_kernel_makespan_stddev_ms",
                    "Kernel Makespan by Strategy & Tier",
                    "Kernel Makespan (ms)",
                ),
                width="stretch",
            )
            st.caption(
                "What this shows: Total GPU kernel execution time (lower is faster). "
                "On large SM-saturating grids, Concurrent (~9.3 ms) matches Sequential, showing streams alone do not double throughput."
            )
        with col2:
            st.plotly_chart(
                fig_historical_batch_metric(
                    f_batch,
                    "max_kernel_slowdown",
                    "",
                    "Worst Workload Slowdown (Log Scale)",
                    "Max Slowdown (x)",
                    log_y=True,
                ),
                width="stretch",
            )
            st.caption(
                "What this shows: Worst slowdown experienced by any individual workload (1.0x = solo speed). "
                "Uncontrolled concurrency causes 12.17x (Medium) and 33.18x (Large) delays, while Heuristic keeps slowdowns near 1.0x-1.23x."
            )

        if not f_batch.empty:
            st.subheader("Measured Benchmark Table")
            summary_cols = [
                "tier", "strategy", "total_kernel_makespan_ms", "total_host_makespan_ms",
                "host_throughput_wps", "avg_kernel_slowdown", "max_kernel_slowdown",
                "device_peak_vram_used_mb",
            ]
            st.dataframe(f_batch[summary_cols], width="stretch", hide_index=True)

    # --- Tab 2: Pairwise Co-location (6 Pairs, 2 charts + cards) ---
    with tab_pairs:
        tier_label = st.selectbox("Select Workload Tier", list(TIER_CONFIG_FILES.keys()), index=1)
        tier_lower = tier_label.lower()

        compat_df = load_calibration_compatibility(tier_label)
        eval_heur_json = safe_read_json(
            PHASE6_DIR / "eval" / tier_lower / "heuristic" / "execution_report.json"
        )
        decisions_df = (
            pd.DataFrame(eval_heur_json.get("decisions", []))
            if eval_heur_json
            else pd.DataFrame()
        )
        enriched = enrich_pairwise_for_tier(pairwise_df, compat_df, decisions_df, tier_lower)

        if enriched.empty:
            st.warning(f"No Phase 6 pairwise data found for {tier_label}.")
        else:
            st.subheader(f"Heuristic Pair Decisions ({tier_label} Tier)")
            rows_list = list(enriched.iterrows())
            for start_idx in range(0, len(rows_list), 3):
                cols = st.columns(3)
                for col_i, (_, row) in enumerate(rows_list[start_idx : start_idx + 3]):
                    dec = str(row["original_decision"])
                    tone = "live" if dec == "ACCEPTED" else ("fail" if dec == "REJECTED" else "unavailable")
                    border = "var(--teal)" if dec == "ACCEPTED" else ("var(--red)" if dec == "REJECTED" else "var(--navy)")
                    ov_txt = "Yes" if str(row["hardware_overlap_observed"]) == "1" else "No"
                    with cols[col_i]:
                        st.markdown(
                            f"""
                            <div class="dash-card" style="border-left: 4px solid {border}; min-height: 168px;">
                                <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;">
                                    <span style="font-weight:700;font-size:15px;color:var(--text);">{row['pair_label']}</span>
                                    {badge_html(dec, tone)}
                                </div>
                                <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;margin-bottom:8px;">
                                    <div>
                                        <div style="font-size:11px;text-transform:uppercase;color:var(--text-muted);font-weight:600;">Kernel Gain</div>
                                        <div class="mono" style="font-size:13px;font-weight:600;color:var(--text);">{float(row['kernel_improvement_pct']):+.2f}%</div>
                                    </div>
                                    <div>
                                        <div style="font-size:11px;text-transform:uppercase;color:var(--text-muted);font-weight:600;">Max Slowdown</div>
                                        <div class="mono" style="font-size:13px;font-weight:600;color:var(--text);">{float(row['kernel_max_slowdown']):.2f}x</div>
                                    </div>
                                    <div>
                                        <div style="font-size:11px;text-transform:uppercase;color:var(--text-muted);font-weight:600;">HW Overlap</div>
                                        <div class="mono" style="font-size:13px;font-weight:600;color:var(--text);">{ov_txt}</div>
                                    </div>
                                </div>
                                <div style="font-size:12px;color:var(--text-muted);line-height:1.35;">
                                    {row['decision_reason']}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            p1, p2 = st.columns(2)
            with p1:
                st.plotly_chart(
                    fig_pairwise_tier_bars(
                        enriched,
                        "kernel_improvement_pct",
                        f"Pairwise Kernel Speedup ({tier_label})",
                        "Makespan Gain vs. Sequential (%)",
                    ),
                    width="stretch",
                )
                st.caption(
                    "What this shows: Percentage kernel speedup when two workloads share the GPU. "
                    "Pairs must gain at least +5% (green dashed line) without excessive slowdown to be accepted."
                )
            with p2:
                st.plotly_chart(
                    fig_pairwise_tier_bars(
                        enriched,
                        "kernel_max_slowdown",
                        f"Pairwise Max Slowdown ({tier_label})",
                        "Worst Individual Slowdown (x)",
                    ),
                    width="stretch",
                )
                st.caption(
                    "What this shows: Highest slowdown on either workload in the pair. "
                    "Pairs above the 1.35x limit (red dashed line) are rejected to protect latency."
                )

    # --- Tab 3: VRAM, GPU Utilization & Threshold Sensitivity (3 distinct charts) ---
    with tab_vram:
        v_batch = (
            batch_df[batch_df["telemetry_mode"] == "telemetry_off"].copy()
            if not batch_df.empty
            else pd.DataFrame()
        )
        c_v1, c_v2 = st.columns(2)
        with c_v1:
            st.plotly_chart(
                fig_historical_batch_metric(
                    v_batch,
                    "device_peak_vram_used_mb",
                    "",
                    "Device-Wide Peak VRAM by Strategy",
                    "Peak Device VRAM (MiB)",
                ),
                width="stretch",
            )
            st.caption(
                "What this shows: Peak GPU memory used (including OS/WDDM). Concurrent allocates all 4 workloads together "
                "(1476.6 MiB on Large vs. 1328.6 MiB under Sequential/Heuristic)."
            )
        with c_v2:
            st.plotly_chart(
                fig_historical_sensitivity(sens_df, "max_slowdown"),
                width="stretch",
            )
            st.caption(
                "What this shows: How changing the heuristic slowdown cap (1.15x–1.50x) affects makespan gain. "
                "Large pairs suffer severe SM contention and stay rejected across all tested limits."
            )

        tel_frames = []
        for strat in ["sequential", "concurrent", "heuristic"]:
            df_t = load_large_eval_telemetry(strat)
            if not df_t.empty:
                df_t["strategy"] = strat
                tel_frames.append(df_t)
        if tel_frames:
            st.plotly_chart(
                fig_historical_telemetry_over_time(pd.concat(tel_frames, ignore_index=True)),
                width="stretch",
            )
            st.caption(
                "What this shows: Whole-GPU NVML utilization (%) sampled during Large-tier runs over Windows driver intervals (~15.6 ms), "
                "reflecting device-wide busy time rather than single-kernel SM attribution."
            )
