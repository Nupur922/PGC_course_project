"""Metric cards and workload cards styled via centralized ui_theme CSS tokens."""

from __future__ import annotations

import html
from typing import Optional

import streamlit as st

from backend.config import WorkloadPreset
from components.status import badge_html


def render_kpi_card(
    title: str,
    value: str,
    subtitle: str = "",
    badge_label: Optional[str] = None,
    badge_tone: str = "historical",
    accent_color: str = "var(--teal)",
) -> None:
    badge = badge_html(badge_label, badge_tone) if badge_label else ""
    sub_html = f'<div class="dash-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="dash-card" style="border-top: 3px solid {accent_color};">
            <div class="dash-kpi-title">
                <span>{html.escape(title)}</span>
                <span>{badge}</span>
            </div>
            <div class="dash-kpi-value" title="{html.escape(value)}">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_workload_card(preset: WorkloadPreset) -> None:
    small = preset.tier_params["Small"]
    med = preset.tier_params["Medium"]
    large = preset.tier_params["Large"]

    def fmt(p: dict) -> str:
        return ", ".join(f"{k}={v}" for k, v in p.items())

    st.markdown(
        f"""
        <div class="dash-card" style="border-left: 4px solid var(--teal);">
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">
                <span style="font-weight: 600; font-size: 16px; color: var(--navy);">
                    {html.escape(preset.display_name)}
                </span>
                <span class="dash-badge badge-info">{html.escape(preset.key)}</span>
            </div>
            <div style="font-size: 14px; color: var(--text); margin-bottom: 8px; line-height: 1.4;">
                {html.escape(preset.description)}
            </div>
            <div style="font-size: 12px; color: var(--info-text); background: var(--info-bg); padding: 6px 10px; border-radius: 8px; margin-bottom: 8px;">
                {html.escape(preset.characteristics)}
            </div>
            <div class="tier-row">
                <span class="tier-pill"><b>Small:</b> {html.escape(fmt(small))}</span>
                <span class="tier-pill"><b>Medium:</b> {html.escape(fmt(med))}</span>
                <span class="tier-pill"><b>Large:</b> {html.escape(fmt(large))}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
