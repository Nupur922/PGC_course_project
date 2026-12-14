"""Page 1: Overview Dashboard."""

from __future__ import annotations

import streamlit as st

from backend.config import DEFAULT_EXE_PATH, WORKLOAD_SPECS
from backend.continuous_agent import get_continuous_agent
from backend.gpu_monitor import poll_live_telemetry, query_cuda_device_info
from backend.result_loader import load_latest_ctest_status
from components.metric_cards import render_kpi_card, render_workload_card
from components.status import render_provenance_banner


def render() -> None:
    with st.container(key="overview_root"):
        st.title("Overview Dashboard")
        st.caption(
            "Performance-Aware GPU Workload Co-location and Execution Management — Single Physical GPU (NVIDIA GeForce RTX 5060 Ti 16 GB)"
        )

        agent_snap = get_continuous_agent().snapshot()
        if agent_snap["state"] != "IDLE":
            st.markdown(
                f"<div style='margin-bottom:8px;'>"
                f"<span class='dash-badge {'badge-live' if agent_snap['state'] in {'RUNNING', 'COMPLETED'} else 'badge-info'}'>"
                f"AGENT {agent_snap['state']}</span> &nbsp; "
                f"<span style='font-size:12.5px;color:var(--text-muted);'>"
                f"Batch {agent_snap['current_batch']}/{agent_snap['max_batches']} | Phase: {agent_snap['current_phase']} | "
                f"Completed: {agent_snap['totals']['batches_done']} (Compare Schedulers -> Continuous Workload Agent)"
                f"</span></div>",
                unsafe_allow_html=True,
            )

        live_tel = poll_live_telemetry(0)
        cuda_info = query_cuda_device_info(DEFAULT_EXE_PATH)
        ctest_info = load_latest_ctest_status()

        st.subheader("Hardware & Live Device Telemetry")
        with st.container(key="overview_live_banner"):
            if live_tel.telemetry_state == "LIVE":
                render_provenance_banner(
                    "LIVE",
                    f"Live hardware telemetry retrieved from {live_tel.source} at {live_tel.timestamp_iso}. "
                    "Device-level NVML utilization represents whole-GPU activity, not per-kernel attribution.",
                )
            else:
                render_provenance_banner(
                    "UNAVAILABLE",
                    f"Live GPU telemetry unavailable ({live_tel.error_message}). Displaying 'Unavailable' rather than fabricating metrics.",
                )

        with st.container(key="overview_telemetry"):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                gpu_name = cuda_info.get("GPU name") or live_tel.device_name
                cap = cuda_info.get("Compute capability", "Unavailable")
                render_kpi_card(
                    "GPU Device",
                    gpu_name if gpu_name != "Unavailable" else "Unavailable",
                    f"CUDA Capability: {cap} | SMs: {cuda_info.get('SM count', 'Unavailable')}",
                    badge_label="LIVE" if live_tel.telemetry_state == "LIVE" else "UNAVAILABLE",
                    badge_tone="live" if live_tel.telemetry_state == "LIVE" else "unavailable",
                    accent_color="var(--teal)",
                )
            with c2:
                vram_cap = (
                    f"{live_tel.vram_total_mib:,.1f} MiB"
                    if live_tel.vram_total_mib is not None
                    else cuda_info.get("VRAM total (CUDA)", "Unavailable")
                )
                vram_used = (
                    f"{live_tel.vram_used_mib:,.1f} MiB ({live_tel.vram_used_pct:.1f}%)"
                    if live_tel.vram_used_mib is not None and live_tel.vram_used_pct is not None
                    else "Unavailable"
                )
                render_kpi_card(
                    "VRAM Usage / Capacity",
                    vram_used,
                    f"Capacity: {vram_cap}",
                    badge_label=live_tel.telemetry_state,
                    badge_tone="live" if live_tel.telemetry_state == "LIVE" else "unavailable",
                    accent_color="var(--teal)",
                )
            with c3:
                gpu_util_val = (
                    f"{live_tel.gpu_util_pct:.0f} %" if live_tel.gpu_util_pct is not None else "Unavailable"
                )
                mem_util_val = (
                    f"{live_tel.mem_util_pct:.0f} %" if live_tel.mem_util_pct is not None else "Unavailable"
                )
                render_kpi_card(
                    "GPU Utilization (Device)",
                    gpu_util_val,
                    f"Memory Controller Util: {mem_util_val}",
                    badge_label=live_tel.telemetry_state,
                    badge_tone="live" if live_tel.telemetry_state == "LIVE" else "unavailable",
                    accent_color="var(--teal)",
                )
            with c4:
                temp_val = (
                    f"{live_tel.temperature_c:.0f} °C" if live_tel.temperature_c is not None else "Unavailable"
                )
                pwr_val = (
                    f"{live_tel.power_w:.1f} W / {live_tel.power_limit_w:.0f} W"
                    if live_tel.power_w is not None and live_tel.power_limit_w is not None
                    else "Unavailable"
                )
                render_kpi_card(
                    "Temperature & Power",
                    temp_val,
                    f"Power: {pwr_val}",
                    badge_label=live_tel.telemetry_state,
                    badge_tone="live" if live_tel.telemetry_state == "LIVE" else "unavailable",
                    accent_color="var(--teal)",
                )

        st.subheader("Project Architecture & Validation Status")
        with st.container(key="overview_arch"):
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                render_kpi_card("CUDA Workloads", "4", "MatMul, Conv2D, VecAdd, Reduction", accent_color="var(--navy)")
            with p2:
                render_kpi_card("Scheduling Strategies", "3", "Sequential, Concurrent, Heuristic", accent_color="var(--navy)")
            with p3:
                render_kpi_card("Experiment Tiers", "3", "Small, Medium, Large (18 pairs)", accent_color="var(--navy)")
            with p4:
                ct_ok = ctest_info["available"] and ctest_info["passed_count"] == ctest_info["total_count"]
                render_kpi_card(
                    "CTest Suite Status",
                    ctest_info["summary"],
                    f"Last log: {ctest_info['last_modified']}",
                    badge_label="PASS" if ct_ok else "CHECK",
                    badge_tone="success" if ct_ok else "warn",
                    accent_color="var(--navy)",
                )

        st.subheader("Implemented CUDA Workloads")
        with st.container(key="overview_workloads"):
            keys = ["matmul", "conv2d", "vecadd", "reduction"]
            row1 = st.columns(2)
            for idx in range(2):
                with row1[idx]:
                    render_workload_card(WORKLOAD_SPECS[keys[idx]])
            row2 = st.columns(2)
            for idx in range(2):
                with row2[idx]:
                    render_workload_card(WORKLOAD_SPECS[keys[idx + 2]])
