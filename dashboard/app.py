"""Main Streamlit entrypoint for the GPU Workload Scheduling & Performance Monitoring Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from backend.config import DEFAULT_EXE_PATH
from components.status import badge_html, inject_dashboard_css
from pages import (
    custom_workload_lab,
    execution_logs,
    gpu_monitor,
    overview,
    research_findings,
    scheduler_comparison,
    workload_manager,
)
from ui_theme import PALETTE, apply_ui_theme


PAGES = {
    "Overview": overview.render,
    "Live GPU Monitor": gpu_monitor.render,
    "Run Workloads": workload_manager.render,
    "Custom Workload Lab": custom_workload_lab.render,
    "Compare Schedulers": scheduler_comparison.render,
    "Research Results": research_findings.render,
    "Execution Logs": execution_logs.render,
}


def main() -> None:
    st.set_page_config(
        page_title="GPU Workload Scheduling Dashboard",
        page_icon=":bar_chart:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_dashboard_css()
    apply_ui_theme()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding-bottom: 12px; margin-bottom: 10px; border-bottom: 1px solid {PALETTE['sidebar_divider']};">
                <div style="font-size:11px;font-weight:700;letter-spacing:0.08em;color:{PALETTE['mint']};text-transform:uppercase;">
                    Single-GPU Research Suite
                </div>
                <div style="font-size:20px;font-weight:700;color:{PALETTE['bg_card']};line-height:1.25;margin-top:4px;">
                    GPU Co-location Dashboard
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected = st.radio(
            "Navigation",
            list(PAGES.keys()),
            label_visibility="collapsed",
        )
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        exe_ok = DEFAULT_EXE_PATH.exists()
        ready_pill = (
            f"<span style='display:inline-flex;align-items:center;gap:6px;background:{PALETTE['success_bg']};color:{PALETTE['success_text']};"
            f"padding:3px 10px;border-radius:999px;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.04em;'>"
            f"<span style='width:7px;height:7px;border-radius:50%;background:{PALETTE['teal']};display:inline-block;'></span>READY</span>"
            if exe_ok
            else badge_html("MISSING", "fail")
        )
        st.markdown(
            f"""
            <div class="dash-card">
                <div style="font-size:11px;font-weight:700;color:{PALETTE['sidebar_text']};opacity:0.78;text-transform:uppercase;letter-spacing:0.06em;">
                    Active Environment
                </div>
                <div style="font-size:14px;font-weight:600;color:{PALETTE['bg_card']};margin-top:4px;">
                    NVIDIA RTX 5060 Ti (16 GB)
                </div>
                <div style="font-size:12px;color:{PALETTE['sidebar_text']};margin-top:10px;display:flex;align-items:center;justify-content:space-between;">
                    <span>CUDA Binary</span>
                    {ready_pill}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='font-size:12px;color:{PALETTE['sidebar_text']};opacity:0.82;line-height:1.4;padding:2px;'>"
            "Live runs write to <code>results/dashboard_runs/</code> and never alter historical Phase 3–6 CSVs."
            "</div>",
            unsafe_allow_html=True,
        )

    PAGES[selected]()


if __name__ == "__main__":
    main()
