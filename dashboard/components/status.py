"""Semantic badges and provenance banners (all colors centralized in ui_theme.PALETTE)."""

from __future__ import annotations

import html
import streamlit as st


def inject_dashboard_css() -> None:
    """Preserved entry point signature; styling is injected via ui_theme.apply_ui_theme()."""
    return


def badge_html(label: str, tone: str = "historical") -> str:
    cls_map = {
        "live": "badge-live",
        "success": "badge-live",
        "historical": "badge-historical",
        "info": "badge-historical",
        "unavailable": "badge-unavailable",
        "warn": "badge-warn",
        "fail": "badge-fail",
    }
    css_cls = cls_map.get(tone, "badge-unavailable")
    return f'<span class="dash-badge {css_cls}">{html.escape(label)}</span>'


def render_provenance_banner(kind: str, text: str) -> None:
    if kind == "LIVE":
        b = badge_html("LIVE", "live")
        cls = "banner-live"
    elif kind == "LIVE_EXECUTION":
        b = badge_html("LIVE CUDA EXECUTION", "info")
        cls = "banner-historical"
    elif kind == "HISTORICAL":
        b = badge_html("HISTORICAL DATA", "historical")
        cls = "banner-historical"
    elif kind == "UNAVAILABLE":
        b = badge_html("UNAVAILABLE", "warn")
        cls = "banner-warn"
    elif kind == "FAIL":
        b = badge_html("FAILED", "fail")
        cls = "banner-fail"
    else:
        b = badge_html(kind, "warn")
        cls = "banner-warn"

    st.markdown(
        f'<div class="dash-banner {cls}">{b}<span>{html.escape(text)}</span></div>',
        unsafe_allow_html=True,
    )
