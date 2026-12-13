"""Page 2: Live GPU Resource Monitor."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.gpu_monitor import poll_live_telemetry
from components.charts import fig_live_power_temp_history, fig_live_telemetry_history
from components.metric_cards import render_kpi_card
from components.status import render_provenance_banner


def _append_sample_to_session(max_points: int = 120) -> dict:
    snap = poll_live_telemetry(0).to_dict()
    if "telemetry_history" not in st.session_state:
        st.session_state["telemetry_history"] = []
    if snap["telemetry_state"] == "LIVE":
        st.session_state["telemetry_history"].append(snap)
        st.session_state["telemetry_history"] = st.session_state["telemetry_history"][-max_points:]
    return snap


def render() -> None:
    st.title("Live GPU Monitor")
    st.caption(
        "Real-time hardware telemetry from your physical NVIDIA GeForce RTX 5060 Ti (16 GB)."
    )

    with st.container(border=True):
        ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.2, 1.0])
        with ctrl1:
            auto_refresh = st.toggle("Enable Periodic Auto-Refresh", value=False)
        with ctrl2:
            interval_s = st.selectbox("Refresh Interval (sec)", [1, 2, 5, 10], index=1)
        with ctrl3:
            if st.button("Clear History", width="stretch"):
                st.session_state["telemetry_history"] = []

    @st.fragment(run_every=interval_s if auto_refresh else None)
    def _live_panel() -> None:
        snap = _append_sample_to_session()
        if snap["telemetry_state"] == "LIVE":
            render_provenance_banner(
                "LIVE",
                f"LIVE telemetry via {snap['source']} at {snap['timestamp_iso']}. "
                "NVML reflects whole-device driver averaging windows rather than per-kernel attribution.",
            )
        else:
            render_provenance_banner(
                "UNAVAILABLE",
                f"Live NVML telemetry unavailable ({snap['error_message']}). Showing 'Unavailable'.",
            )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card(
                "Device",
                snap["device_name"],
                f"Driver: {snap['driver_version']}",
                badge_label=snap["telemetry_state"],
                badge_tone="live" if snap["telemetry_state"] == "LIVE" else "unavailable",
                accent_color="var(--teal)",
            )
        with c2:
            util_str = f"{snap['gpu_util_pct']:.0f} %" if snap["gpu_util_pct"] is not None else "Unavailable"
            mem_u_str = f"{snap['mem_util_pct']:.0f} %" if snap["mem_util_pct"] is not None else "Unavailable"
            render_kpi_card(
                "GPU Utilization",
                util_str,
                f"Memory Controller: {mem_u_str}",
                badge_label=snap["telemetry_state"],
                badge_tone="live" if snap["telemetry_state"] == "LIVE" else "unavailable",
                accent_color="var(--teal)",
            )
        with c3:
            if snap["vram_used_mib"] is not None and snap["vram_total_mib"] is not None:
                v_main = f"{snap['vram_used_mib']:,.1f} MiB ({snap['vram_used_pct']:.1f}%)"
                v_sub = f"Total: {snap['vram_total_mib']:,.1f} MiB | Free: {snap['vram_free_mib']:,.1f} MiB"
            else:
                v_main = "Unavailable"
                v_sub = "Total / Free: Unavailable"
            render_kpi_card(
                "VRAM Usage",
                v_main,
                v_sub,
                badge_label=snap["telemetry_state"],
                badge_tone="live" if snap["telemetry_state"] == "LIVE" else "unavailable",
                accent_color="var(--navy)",
            )
        with c4:
            t_str = f"{snap['temperature_c']:.0f} °C" if snap["temperature_c"] is not None else "Unavailable"
            p_str = (
                f"{snap['power_w']:.1f} W / {snap['power_limit_w']:.0f} W"
                if snap["power_w"] is not None and snap["power_limit_w"] is not None
                else "Unavailable"
            )
            render_kpi_card(
                "Temperature & Power",
                t_str,
                f"Power: {p_str}",
                badge_label=snap["telemetry_state"],
                badge_tone="live" if snap["telemetry_state"] == "LIVE" else "unavailable",
                accent_color="var(--orange)",
            )

        hist_df = pd.DataFrame(st.session_state.get("telemetry_history", []))
        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(fig_live_telemetry_history(hist_df), width="stretch")
            st.caption(
                "What this shows: Real-time compute utilization, memory controller activity, and percentage of 16 GB VRAM occupied on the whole GPU."
            )
        with ch2:
            st.plotly_chart(fig_live_power_temp_history(hist_df), width="stretch")
            st.caption(
                "What this shows: Live board power draw (W) and GPU core temperature (°C) across sampled timestamps."
            )

    _live_panel()

    with st.container(key="action_dock_live"):
        d_left, d_right = st.columns([3.2, 1.2])
        with d_left:
            st.markdown(
                "<div style='font-size:13px;color:var(--text-muted);padding-top:10px;'>"
                "Capture an immediate NVML sample or toggle Auto-Refresh above."
                "</div>",
                unsafe_allow_html=True,
            )
        with d_right:
            if st.button("Poll Telemetry Now", type="primary", width="stretch"):
                pass
