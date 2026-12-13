"""Page 7: Execution Logs & Report Viewer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.result_loader import discover_execution_reports, safe_read_csv
from components.status import badge_html, render_provenance_banner
from components.tables import render_csv_download, render_json_download
from ui_theme import PALETTE


def render() -> None:
    st.title("Execution Logs")
    st.caption(
        "Inspect and download actual CSV and JSON execution records from live dashboard runs and archived Phase 6/demo runs."
    )

    c1, c2 = st.columns([3, 1])
    with c1:
        include_hist = st.checkbox("Include Historical Phase 6 & Demo Reports", value=True)
    with c2:
        if st.button("Refresh Results", type="primary", width="stretch"):
            st.rerun()

    reports = discover_execution_reports(include_historical=include_hist)
    if not reports:
        render_provenance_banner("UNAVAILABLE", "No execution_report.json files found.")
        return

    summary_rows = []
    for r in reports:
        summary_rows.append({
            "Origin": r["origin"],
            "Run ID": r["run_id"],
            "Timestamp": r["timestamp"],
            "Strategy": r["scheduler"],
            "Kernel (ms)": round(float(r["total_kernel_makespan_ms"]), 4)
            if r["total_kernel_makespan_ms"] is not None else None,
            "Host E2E (ms)": round(float(r["total_host_makespan_ms"]), 2)
            if r["total_host_makespan_ms"] is not None else None,
            "Overlap": "YES" if r["hardware_overlap_observed"] else "NO",
            "Validation": "PASS" if r["all_validated"] else "FAIL",
            "Status": "SUCCEEDED" if r["all_succeeded"] else "FAILED",
        })

    st.subheader(f"Discovered Execution Runs ({len(summary_rows)})")
    summary_df = pd.DataFrame(summary_rows)

    def _style_status_cell(val: object) -> str:
        s = str(val)
        if s in {"SUCCEEDED", "PASS"}:
            return f"background-color: {PALETTE['success_bg']}; color: {PALETTE['success_text']}; font-weight: 600;"
        if s in {"FAILED", "FAIL"}:
            return f"background-color: {PALETTE['error_bg']}; color: {PALETTE['error_text']}; font-weight: 600;"
        if s == "YES":
            return f"background-color: {PALETTE['info_bg']}; color: {PALETTE['info_text']}; font-weight: 600;"
        if s == "NO":
            return f"background-color: {PALETTE['table_head']}; color: {PALETTE['navy']};"
        return ""

    styled_df = summary_df.style.map(_style_status_cell, subset=["Overlap", "Validation", "Status"])
    st.dataframe(
        styled_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Run ID": st.column_config.TextColumn("Run ID", width="medium"),
            "Strategy": st.column_config.TextColumn("Strategy", width="medium"),
            "Overlap": st.column_config.TextColumn("Overlap", width="small"),
            "Validation": st.column_config.TextColumn("Validation", width="small"),
            "Status": st.column_config.TextColumn("Status", width="medium"),
        },
    )

    options = list(range(len(reports)))
    selected_idx = st.selectbox(
        "Select Run to Inspect",
        options=options,
        format_func=lambda idx: f"[{reports[idx]['origin']}] {reports[idx]['run_id']} ({reports[idx]['scheduler']}) - {reports[idx]['timestamp']}",
    )
    entry = reports[selected_idx]

    if entry["origin"] == "LIVE_EXECUTION":
        render_provenance_banner(
            "LIVE_EXECUTION",
            f"Live execution run stored at {entry['report_json_path'].parent}",
        )
    else:
        render_provenance_banner(
            "HISTORICAL",
            f"Archived historical record ({entry['origin']}) stored at {entry['report_json_path'].parent}",
        )

    rep_data = entry["report_data"]
    records_df = safe_read_csv(entry["records_csv_path"]) if entry["records_csv_path"] else pd.DataFrame()

    with st.container(border=True, key="run_details_block"):
        hdr_col, dl_col = st.columns([3, 1], vertical_alignment="top")
        with hdr_col:
            st.markdown(
                f"<div style='display:grid;grid-template-columns:1.3fr 1.2fr 1fr;gap:10px;align-items:center;'>"
                f"<div><div style='font-size:11px;text-transform:uppercase;color:var(--text-muted);font-weight:600;'>Run ID</div>"
                f"<div class='mono' style='font-size:13px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;' title='{entry['run_id']}'>{entry['run_id']}</div></div>"
                f"<div><div style='font-size:11px;text-transform:uppercase;color:var(--text-muted);font-weight:600;'>Scheduler</div>"
                f"<div style='font-size:13px;font-weight:600;'>{entry['scheduler']}</div></div>"
                f"<div><div style='font-size:11px;text-transform:uppercase;color:var(--text-muted);font-weight:600;'>Timestamp</div>"
                f"<div class='mono' style='font-size:12px;'>{entry['timestamp']}</div></div>"
                f"</div>"
                f"<div style='margin-top:10px;display:flex;gap:8px;flex-wrap:wrap;'>"
                f"{badge_html('Status: ' + ('SUCCEEDED' if entry['all_succeeded'] else 'FAILED'), 'live' if entry['all_succeeded'] else 'fail')}"
                f"{badge_html('Validation: ' + ('PASS' if entry['all_validated'] else 'FAIL'), 'live' if entry['all_validated'] else 'fail')}"
                f"{badge_html('HW Overlap: ' + ('YES' if entry['hardware_overlap_observed'] else 'NO'), 'info' if entry['hardware_overlap_observed'] else 'unavailable')}"
                f"</div>",
                unsafe_allow_html=True,
            )
        with dl_col:
            with st.container(key="download_group", horizontal=True, horizontal_alignment="right", wrap=True):
                render_csv_download(records_df, f"{entry['run_id']}_records.csv", "Download Execution CSV", key="logs_csv_dl")
                render_json_download(rep_data, f"{entry['run_id']}_report.json", "Download Execution JSON", key="logs_json_dl")

    tab_csv, tab_json = st.tabs(["CSV Viewer (execution_records.csv)", "JSON Viewer (execution_report.json)"])
    with tab_csv:
        if records_df.empty:
            st.info("No execution_records.csv found for this run.")
        else:
            st.dataframe(records_df, width="stretch", hide_index=True)
    with tab_json:
        st.json(rep_data)
