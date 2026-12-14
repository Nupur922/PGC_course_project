"""Centralized UI/UX theme, design tokens, Plotly template, and layout helpers.

to change the theme, edit PALETTE only.
"""

from __future__ import annotations

import html
import re
from typing import Any, Dict

import plotly.io as pio
import streamlit as st


# to change the theme, edit PALETTE only
PALETTE: Dict[str, str] = {
    # Brand palette
    "red": "#D82927",
    "orange": "#FB8D00",
    "amber": "#FCC000",
    "mint": "#9EDAC4",
    "teal": "#00A39C",
    "navy": "#003453",
    # Derived tokens
    "teal_dark": "#007F7A",
    "teal_hover": "#00B8B0",
    "bg_page": "#F3F8F6",
    "bg_card": "#FFFFFF",
    "border": "#D9E6E2",
    "text": "#0B2233",
    "text_muted": "#4F6675",
    "sidebar_text": "#E8F1F4",
    "table_head": "#E6F3EE",
    "grid": "#E3ECE8",
    "terminal_bg": "#00263D",
    "disabled_bg": "#E4ECEA",
    "disabled_text": "#8A9BA6",
    # Translucent / overlay / shadow tokens
    "sidebar_divider": "rgba(255,255,255,0.14)",
    "sidebar_card_bg": "rgba(255,255,255,0.08)",
    "sidebar_card_border": "rgba(255,255,255,0.16)",
    "nav_hover_bg": "rgba(158,218,196,0.16)",
    "table_hover_bg": "rgba(158,218,196,0.25)",
    "dropzone_bg": "rgba(158,218,196,0.18)",
    "dock_bg": "rgba(255,255,255,0.92)",
    "card_shadow": "rgba(0,51,83,0.08)",
    "dock_shadow": "rgba(0,51,83,0.18)",
    # Semantic status pairs (text, background, accent)
    "success_text": "#00706B",
    "success_bg": "#DDF3EC",
    "warning_text": "#A15C00",
    "warning_bg": "#FFF1D6",
    "warning_accent": "#FB8D00",
    "error_text": "#B01E1C",
    "error_bg": "#FBE3E2",
    "error_accent": "#D82927",
    "info_text": "#003453",
    "info_bg": "#E1EBF1",
}

STRATEGY_COLORS: Dict[str, str] = {
    "sequential": PALETTE["navy"],
    "SequentialScheduler": PALETTE["navy"],
    "concurrent": PALETTE["red"],
    "ConcurrentScheduler": PALETTE["red"],
    "heuristic": PALETTE["teal"],
    "PerformanceAwareHeuristicScheduler": PALETTE["teal"],
}

TIER_COLORS: Dict[str, str] = {
    "small": PALETTE["mint"],
    "medium": PALETTE["teal"],
    "large": PALETTE["navy"],
}

PAIR_DECISION_COLORS: Dict[str, str] = {
    "ACCEPTED": PALETTE["teal"],
    "REJECTED": PALETTE["red"],
    "UNAVAILABLE": PALETTE["navy"],
}


def register_plotly_template() -> None:
    """Registers the global Plotly light research template driven strictly by PALETTE."""
    pio.templates["gpu_research"] = {
        "layout": {
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": PALETTE["bg_card"],
            "font": {
                "family": "Inter, system-ui, Segoe UI, sans-serif",
                "size": 12,
                "color": PALETTE["text"],
            },
            "title": {
                "font": {
                    "family": "Inter, system-ui, Segoe UI, sans-serif",
                    "size": 16,
                    "color": PALETTE["navy"],
                },
                "x": 0.0,
                "xanchor": "left",
            },
            "xaxis": {
                "showgrid": False,
                "showline": True,
                "linecolor": PALETTE["border"],
                "tickfont": {"size": 11, "color": PALETTE["text_muted"]},
                "title": {"font": {"size": 12, "color": PALETTE["text_muted"]}},
                "automargin": True,
            },
            "yaxis": {
                "showgrid": True,
                "gridcolor": PALETTE["grid"],
                "showline": False,
                "tickfont": {"size": 11, "color": PALETTE["text_muted"]},
                "title": {"font": {"size": 12, "color": PALETTE["text_muted"]}},
                "automargin": True,
            },
            "legend": {
                "orientation": "h",
                "yanchor": "top",
                "y": -0.25,
                "xanchor": "left",
                "x": 0.0,
                "font": {"size": 12, "color": PALETTE["text"]},
            },
            "margin": {"l": 56, "r": 24, "t": 40, "b": 56},
            "height": 340,
            "bargap": 0.28,
            "hoverlabel": {
                "bgcolor": PALETTE["bg_card"],
                "bordercolor": PALETTE["border"],
                "font": {"color": PALETTE["text"], "size": 12},
            },
        }
    }
    pio.templates.default = "gpu_research"


def apply_ui_theme() -> None:
    """Applies the centralized CSS design system and Plotly template once at app entry."""
    register_plotly_template()
    p = PALETTE

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {{
            --red: {p["red"]};
            --orange: {p["orange"]};
            --amber: {p["amber"]};
            --mint: {p["mint"]};
            --teal: {p["teal"]};
            --navy: {p["navy"]};
            --teal-dark: {p["teal_dark"]};
            --teal-hover: {p["teal_hover"]};
            --bg-page: {p["bg_page"]};
            --bg-card: {p["bg_card"]};
            --border: {p["border"]};
            --text: {p["text"]};
            --text-muted: {p["text_muted"]};
            --sidebar-text: {p["sidebar_text"]};
            --table-head: {p["table_head"]};
            --terminal-bg: {p["terminal_bg"]};
            --success-text: {p["success_text"]};
            --success-bg: {p["success_bg"]};
            --warning-text: {p["warning_text"]};
            --warning-bg: {p["warning_bg"]};
            --error-text: {p["error_text"]};
            --error-bg: {p["error_bg"]};
            --info-text: {p["info_text"]};
            --info-bg: {p["info_bg"]};
        }}

        #MainMenu, footer, [data-testid="stStatusWidget"] {{
            visibility: hidden;
            height: 0;
        }}

        html, body, .stApp {{
            font-family: 'Inter', system-ui, 'Segoe UI', sans-serif !important;
            background-color: var(--bg-page) !important;
            color: var(--text) !important;
            font-size: 14px;
        }}
        code, pre, kbd, .mono, .tier-pill {{
            font-family: 'JetBrains Mono', Consolas, monospace !important;
        }}

        /* Full-width content + extra bottom clearance for sticky action docks */
        .block-container {{
            max-width: 1680px !important;
            padding: 1.5rem 2.5rem 6rem 2.5rem !important;
            margin: 0 auto !important;
        }}
        div[data-testid="stVerticalBlock"] {{
            gap: 0.9rem;
        }}
        hr {{
            margin: 16px 0 !important;
            border-color: var(--border) !important;
        }}

        /* Typography Scale: 28 / 20 / 16 / 14 / 12 */
        h1 {{
            font-size: 28px !important;
            font-weight: 700 !important;
            line-height: 1.2 !important;
            color: var(--navy) !important;
            margin-top: 0 !important;
            margin-bottom: 4px !important;
        }}
        h2, h3 {{
            font-size: 20px !important;
            font-weight: 600 !important;
            line-height: 1.3 !important;
            color: var(--navy) !important;
            margin-top: 10px !important;
            margin-bottom: 6px !important;
        }}
        p, li {{
            font-size: 14px;
            font-weight: 400;
            color: var(--text);
        }}

        /* Sidebar Navigation — Streamlit 1.68.0 exact data-testid selectors */
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div:first-child,
        section[data-testid="stSidebar"] div[data-testid="stSidebarContent"] {{
            background-color: var(--navy) !important;
            color: var(--sidebar-text) !important;
            border-right: 1px solid {p["sidebar_divider"]} !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {{
            padding-top: 24px !important;
        }}
        section[data-testid="stSidebar"] * {{
            color: var(--sidebar-text);
        }}
        section[data-testid="stSidebar"] code {{
            background: rgba(255,255,255,0.12) !important;
            color: var(--mint) !important;
            padding: 1px 5px;
            border-radius: 4px;
        }}
        section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] {{
            gap: 4px !important;
        }}
        /* react-aria-RadioField wrapper inside stRadioGroup */
        section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] > div {{
            width: 100% !important;
        }}
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
            width: 100% !important;
            padding: 10px 14px !important;
            border-radius: 10px !important;
            border-left: 3px solid transparent !important;
            margin: 0 !important;
            cursor: pointer !important;
            transition: background-color 0.15s ease !important;
            background-color: transparent !important;
        }}
        /* Hide only the radio circle element (first child inside the flex row wrapper) */
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{
            display: none !important;
        }}
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div {{
            display: flex !important;
            align-items: center !important;
            gap: 10px !important;
            width: 100% !important;
        }}
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{
            font-size: 14px !important;
            font-weight: 500 !important;
            color: var(--sidebar-text) !important;
            margin: 0 !important;
        }}
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{
            background-color: {p["nav_hover_bg"]} !important;
        }}
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"],
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) {{
            background-color: var(--teal) !important;
            border-left-color: var(--amber) !important;
        }}
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p,
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) p,
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] > div::before,
        section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) > div::before {{
            color: var(--navy) !important;
            font-weight: 600 !important;
        }}

        /* Decorative nav icons (nth-child order over the 7 sidebar routes) */
        section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] > div:nth-child(1) label[data-testid="stRadioOption"] > div::before {{ content: "◈"; }}
        section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] > div:nth-child(2) label[data-testid="stRadioOption"] > div::before {{ content: "◔"; }}
        section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] > div:nth-child(3) label[data-testid="stRadioOption"] > div::before {{ content: "▶"; }}
        section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] > div:nth-child(4) label[data-testid="stRadioOption"] > div::before {{ content: "⚗"; }}
        section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] > div:nth-child(5) label[data-testid="stRadioOption"] > div::before {{ content: "⇄"; }}
        section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] > div:nth-child(6) label[data-testid="stRadioOption"] > div::before {{ content: "▤"; }}
        section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] > div:nth-child(7) label[data-testid="stRadioOption"] > div::before {{ content: "≡"; }}
        section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] > div label[data-testid="stRadioOption"] > div::before {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 18px;
            flex-shrink: 0;
            font-size: 14px;
            color: var(--sidebar-text);
        }}

        /* Active Environment translucent card inside sidebar */
        section[data-testid="stSidebar"] .dash-card {{
            background: {p["sidebar_card_bg"]} !important;
            border: 1px solid {p["sidebar_card_border"]} !important;
            border-radius: 12px !important;
            padding: 14px 16px !important;
            box-shadow: none !important;
        }}

        /* Cards & Equal-Height Multi-Column Rows (hug content, no fixed min-height) */
        div[data-testid="stHorizontalBlock"] {{
            align-items: stretch;
            gap: 16px;
        }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] > div {{
            height: 100%;
        }}
        .dash-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 1px 3px {p["card_shadow"]};
            margin-bottom: 12px;
        }}
        .dash-kpi-title {{
            font-size: 12px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--text-muted);
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }}
        .dash-kpi-value {{
            font-size: 28px;
            font-weight: 700;
            color: var(--navy);
            line-height: 1.2;
            word-break: break-word;
        }}
        .dash-kpi-sub {{
            font-size: 12px;
            color: var(--text-muted);
            margin-top: 6px;
        }}
        .gpu-name-kpi .dash-kpi-value {{
            font-size: 16px !important;
            line-height: 1.35 !important;
        }}
        .compact-kpi .dash-card {{
            padding: 16px 18px;
        }}
        .compact-kpi .dash-kpi-value {{
            font-size: 22px;
        }}

        /* Native st.metric Cards */
        div[data-testid="stMetric"] {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px 20px;
            box-shadow: 0 1px 3px {p["card_shadow"]};
        }}
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] label p {{
            font-size: 12px !important;
            font-weight: 600 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.04em !important;
            color: var(--text-muted) !important;
        }}
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
            font-size: 28px !important;
            font-weight: 700 !important;
            color: var(--navy) !important;
        }}

        /* Compact Toolbars with border=True */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            border-radius: 12px !important;
            border-color: var(--border) !important;
            background: var(--bg-card) !important;
        }}

        /* Semantic Pills / Badges */
        .dash-badge {{
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 3px 9px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            white-space: nowrap;
        }}
        .badge-live, .badge-success {{ background: var(--success-bg); color: var(--success-text); }}
        .badge-historical, .badge-info {{ background: var(--info-bg); color: var(--info-text); }}
        .badge-unavailable {{ background: var(--info-bg); color: var(--info-text); }}
        .badge-warn {{ background: var(--warning-bg); color: var(--warning-text); }}
        .badge-fail {{ background: var(--error-bg); color: var(--error-text); }}

        /* Provenance Strips: Compact pill + 13px line; full tinted banner only for warn/fail */
        .dash-banner {{
            display: flex;
            align-items: center;
            gap: 10px;
            border-radius: 10px;
            padding: 8px 14px;
            margin-bottom: 12px;
            font-size: 13px;
            color: var(--text);
            border: 1px solid var(--border);
            background: var(--bg-card);
            box-shadow: 0 1px 2px {p["card_shadow"]};
        }}
        .dash-banner.banner-warn {{
            background: var(--warning-bg);
            color: var(--warning-text);
            border: 1px solid {p["warning_accent"]};
            border-left: 4px solid {p["warning_accent"]};
            padding: 12px 16px;
        }}
        .dash-banner.banner-fail {{
            background: var(--error-bg);
            color: var(--error-text);
            border: 1px solid {p["error_accent"]};
            border-left: 4px solid {p["error_accent"]};
            padding: 12px 16px;
        }}

        /* Inline helper alerts (replaces heavy st.info block) */
        div[data-testid="stAlert"] {{
            background-color: var(--info-bg) !important;
            color: var(--info-text) !important;
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
            padding: 8px 14px !important;
        }}
        div[data-testid="stAlert"] p {{
            color: var(--info-text) !important;
            font-size: 13px !important;
        }}

        /* Floating / Sticky Action Docks */
        .st-key-action_dock_live,
        .st-key-action_dock_run,
        .st-key-action_dock_compare,
        .st-key-action_dock_agent,
        .st-key-action_dock_custom,
        .st-key-action_dock_custom_cmp {{
            position: sticky;
            bottom: 16px;
            z-index: 60;
            background: {p["dock_bg"]} !important;
            backdrop-filter: blur(8px);
            border: 1px solid var(--border) !important;
            border-radius: 16px !important;
            padding: 12px 16px !important;
            box-shadow: 0 8px 24px {p["dock_shadow"]} !important;
        }}

        /* Buttons: Primary/Secondary Pill Buttons; Download Buttons = 8px Uniform Rectangle */
        div.stButton > button {{
            min-height: 44px !important;
            height: 44px;
            border-radius: 999px !important;
            font-weight: 700 !important;
            font-size: 14px !important;
            padding: 0 20px !important;
            transition: background-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease !important;
        }}
        div.stButton > button[kind="primary"] {{
            background-color: var(--teal) !important;
            border: 1px solid var(--teal) !important;
            color: var(--navy) !important;
        }}
        div.stButton > button[kind="primary"]:hover:not(:disabled) {{
            background-color: var(--teal-hover) !important;
            border-color: var(--teal-hover) !important;
            transform: translateY(-1px);
            box-shadow: 0 4px 12px {p["dock_shadow"]} !important;
        }}
        div.stButton > button[kind="secondary"] {{
            background-color: var(--bg-card) !important;
            border: 1px solid var(--navy) !important;
            color: var(--navy) !important;
            font-weight: 600 !important;
        }}
        div.stButton > button[kind="secondary"]:hover:not(:disabled) {{
            background-color: var(--table-head) !important;
            color: var(--navy) !important;
            transform: translateY(-1px);
        }}
        div.stButton > button:disabled,
        div[data-testid="stDownloadButton"] button:disabled {{
            background-color: {p["disabled_bg"]} !important;
            border-color: {p["border"]} !important;
            color: {p["disabled_text"]} !important;
            opacity: 1 !important;
        }}

        /* Uniform Download Buttons & Attached Top-Right Group */
        .st-key-download_group,
        .st-key-download_group > div[data-testid="stVerticalBlock"],
        .st-key-download_group div[data-testid="stHorizontalBlock"] {{
            display: flex !important;
            flex-direction: row !important;
            gap: 10px !important;
            align-items: center !important;
            justify-content: flex-end !important;
            flex-wrap: wrap !important;
        }}
        .st-key-download_group div[data-testid="stElementContainer"] {{
            width: auto !important;
            flex: 0 0 auto !important;
            margin: 0 !important;
        }}
        div[data-testid="stDownloadButton"] button {{
            height: 40px !important;
            min-height: 40px !important;
            min-width: 190px !important;
            padding: 0 18px !important;
            border-radius: 8px !important;
            font-family: 'Inter', system-ui, 'Segoe UI', sans-serif !important;
            font-size: 14px !important;
            font-weight: 600 !important;
            background-color: var(--bg-card) !important;
            border: 1px solid var(--navy) !important;
            color: var(--navy) !important;
            box-shadow: 0 1px 2px {p["card_shadow"]} !important;
            transition: all 0.15s ease !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 8px !important;
        }}
        div[data-testid="stDownloadButton"] button::before {{
            content: "⬇";
            font-size: 16px;
            line-height: 1;
            display: inline-block;
        }}
        div[data-testid="stDownloadButton"] button:hover:not(:disabled) {{
            background-color: var(--teal) !important;
            border-color: var(--teal) !important;
            color: var(--navy) !important;
            box-shadow: 0 4px 12px {p["dock_shadow"]} !important;
            transform: translateY(-1px) !important;
        }}
        div[data-testid="stDownloadButton"] button:active:not(:disabled) {{
            background-color: var(--teal) !important;
            filter: brightness(0.92);
        }}
        div[data-testid="stDownloadButton"] button:focus-visible {{
            outline: 2px solid var(--teal-dark) !important;
            outline-offset: 2px !important;
        }}

        /* Inputs & Selects (40px height, 8px radius, focus ring) */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        .stNumberInput input,
        .stTextInput input {{
            min-height: 40px !important;
            border-radius: 8px !important;
            border-color: var(--border) !important;
            background-color: var(--bg-card) !important;
            color: var(--text) !important;
        }}
        div[data-baseweb="select"] > div:focus-within,
        div[data-baseweb="input"] > div:focus-within,
        button:focus-visible {{
            outline: 2px solid var(--teal-dark) !important;
            outline-offset: 1px;
        }}

        /* Tabs: 15px/600 with 3px Teal Underline */
        div[data-baseweb="tab-list"] {{
            gap: 8px;
            background: transparent;
            border-bottom: 1px solid var(--border);
            padding: 0 0 2px 0;
            margin-bottom: 12px;
        }}
        button[data-baseweb="tab"] {{
            font-size: 15px !important;
            font-weight: 600 !important;
            color: var(--text-muted) !important;
            padding: 10px 16px !important;
            border-bottom: 3px solid transparent !important;
            background: transparent !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--teal-dark) !important;
            border-bottom: 3px solid var(--teal) !important;
        }}

        /* Upload Drop Zones */
        section[data-testid="stFileUploaderDropzone"] {{
            border: 2px dashed var(--teal) !important;
            background-color: {p["dropzone_bg"]} !important;
            border-radius: 12px !important;
            padding: 16px !important;
        }}

        /* Tables & DataFrames */
        div[data-testid="stDataFrame"], div[data-testid="stTable"] {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow-x: auto !important;
        }}
        div[data-testid="stTable"] thead tr th {{
            background-color: var(--table-head) !important;
            color: var(--navy) !important;
            font-size: 12px !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        div[data-testid="stTable"] tbody tr:hover {{
            background-color: {p["table_hover_bg"]} !important;
        }}

        /* Expanders */
        div[data-testid="stExpander"] {{
            background: var(--bg-card) !important;
            border: 1px solid var(--border) !important;
            border-radius: 12px !important;
        }}
        div[data-testid="stExpander"] summary p {{
            font-size: 14px !important;
            font-weight: 600 !important;
            color: var(--navy) !important;
        }}

        /* Terminal / Raw Stdout Blocks */
        div[data-testid="stCodeBlock"], pre {{
            background-color: var(--terminal-bg) !important;
            color: var(--mint) !important;
            border-radius: 8px !important;
            padding: 16px !important;
            font-family: 'JetBrains Mono', Consolas, monospace !important;
            font-size: 13px !important;
        }}
        div[data-testid="stCodeBlock"] code, pre code {{
            color: var(--mint) !important;
            font-family: 'JetBrains Mono', Consolas, monospace !important;
            font-size: 13px !important;
        }}

        /* Plotly Chart Cards & "What this shows" Captions */
        div[data-testid="stPlotlyChart"] {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 12px 12px 6px 12px;
            box-shadow: 0 1px 3px {p["card_shadow"]};
        }}
        div[data-testid="stCaptionContainer"],
        div[data-testid="stCaptionContainer"] p {{
            font-size: 13px !important;
            color: var(--text-muted) !important;
            line-height: 1.4 !important;
            margin-top: 4px !important;
            margin-bottom: 10px !important;
        }}

        .tier-pill {{
            display: inline-block;
            background: var(--table-head);
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 3px 8px;
            font-size: 11px;
            color: var(--navy);
            margin-right: 6px;
            margin-top: 4px;
        }}

        /* --- PART 2: Compact Overview Sections & Stat Strip --- */
        @keyframes pulse-teal-dot {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.45; transform: scale(0.85); }}
        }}
        .st-key-overview_root div[data-testid="stVerticalBlock"] {{
            gap: 10px !important;
        }}
        .st-key-overview_root div[data-testid="stCaptionContainer"],
        .st-key-overview_root div[data-testid="stCaptionContainer"] p {{
            font-size: 13px !important;
            color: var(--text-muted) !important;
            margin: 0 0 8px 0 !important;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .st-key-overview_root h2,
        .st-key-overview_root h3 {{
            font-size: 18px !important;
            font-weight: 600 !important;
            margin: 16px 0 8px 0 !important;
        }}
        .st-key-overview_live_banner .dash-banner {{
            height: 36px !important;
            padding: 6px 12px !important;
            font-size: 12.5px !important;
            margin-bottom: 12px !important;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .st-key-overview_live_banner .dash-badge {{
            font-size: 10px !important;
            padding: 2px 7px !important;
        }}
        .st-key-overview_telemetry div[data-testid="stHorizontalBlock"] {{
            gap: 12px !important;
            align-items: stretch !important;
            margin-bottom: 8px !important;
        }}
        .st-key-overview_telemetry .dash-card {{
            padding: 12px 16px !important;
            min-height: 0 !important;
            height: 92px !important;
            margin-bottom: 0 !important;
            border-top: 2px solid var(--teal) !important;
            border-radius: 10px !important;
            box-shadow: 0 1px 2px {p["card_shadow"]} !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: space-between !important;
        }}
        .st-key-overview_telemetry .dash-kpi-title {{
            font-size: 11px !important;
            letter-spacing: 0.05em !important;
            margin-bottom: 0 !important;
            justify-content: flex-start !important;
        }}
        .st-key-overview_telemetry .dash-kpi-title > span:first-child {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }}
        .st-key-overview_telemetry .dash-kpi-title > span:first-child::before {{
            content: "";
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background-color: var(--teal);
            animation: pulse-teal-dot 2s infinite;
            flex-shrink: 0;
        }}
        .st-key-overview_telemetry .dash-kpi-title > span:nth-child(2) {{
            display: none !important;
        }}
        .st-key-overview_telemetry .dash-kpi-value {{
            font-size: 22px !important;
            font-weight: 700 !important;
            color: var(--navy) !important;
            line-height: 1.2 !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }}
        .st-key-overview_telemetry div[data-testid="stColumn"]:first-child .dash-kpi-value {{
            font-size: 18px !important;
        }}
        .st-key-overview_telemetry .dash-kpi-sub {{
            font-size: 11px !important;
            margin-top: 0 !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }}

        /* Architecture & Validation Stat Strip */
        .st-key-overview_arch div[data-testid="stHorizontalBlock"] {{
            gap: 12px !important;
            align-items: stretch !important;
            margin-bottom: 8px !important;
        }}
        .st-key-overview_arch .dash-card {{
            height: 64px !important;
            min-height: 0 !important;
            padding: 10px 16px !important;
            margin-bottom: 0 !important;
            border-top: 2px solid var(--navy) !important;
            border-radius: 10px !important;
            box-shadow: 0 1px 2px {p["card_shadow"]} !important;
            display: grid !important;
            grid-template-columns: auto 1fr auto !important;
            grid-template-rows: auto auto !important;
            column-gap: 14px !important;
            row-gap: 1px !important;
            align-items: center !important;
        }}
        .st-key-overview_arch .dash-kpi-value {{
            grid-column: 1 !important;
            grid-row: 1 / span 2 !important;
            font-size: 24px !important;
            font-weight: 700 !important;
            color: var(--navy) !important;
            line-height: 1.1 !important;
            white-space: nowrap !important;
        }}
        .st-key-overview_arch .dash-kpi-title {{
            display: contents !important;
        }}
        .st-key-overview_arch .dash-kpi-title > span:first-child {{
            grid-column: 2 !important;
            grid-row: 1 !important;
            font-size: 11px !important;
            font-weight: 600 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.04em !important;
            color: var(--text-muted) !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }}
        .st-key-overview_arch .dash-kpi-title > span:nth-child(2) {{
            grid-column: 3 !important;
            grid-row: 1 / span 2 !important;
            align-self: center !important;
        }}
        .st-key-overview_arch .dash-kpi-title .dash-badge {{
            font-size: 10px !important;
            padding: 2px 7px !important;
        }}
        .st-key-overview_arch .dash-kpi-sub {{
            grid-column: 2 !important;
            grid-row: 2 !important;
            margin-top: 0 !important;
            font-size: 11px !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }}

        /* Compact 2x2 Implemented Workloads Grid */
        .st-key-overview_workloads div[data-testid="stHorizontalBlock"] {{
            gap: 12px !important;
            align-items: stretch !important;
        }}
        .st-key-overview_workloads .dash-card {{
            padding: 14px 16px !important;
            margin-bottom: 0 !important;
            height: 100% !important;
        }}
        .st-key-overview_workloads .tier-row {{
            display: flex !important;
            flex-wrap: nowrap !important;
            gap: 6px !important;
            overflow-x: auto !important;
        }}
        .st-key-overview_workloads .tier-pill {{
            margin: 0 !important;
            white-space: nowrap !important;
            font-size: 11px !important;
        }}

        /* Responsive Breakpoints */
        @media (max-width: 1200px) {{
            .st-key-overview_telemetry div[data-testid="stHorizontalBlock"],
            .st-key-overview_arch div[data-testid="stHorizontalBlock"] {{
                display: grid !important;
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 12px !important;
            }}
            .st-key-overview_telemetry div[data-testid="stColumn"],
            .st-key-overview_arch div[data-testid="stColumn"] {{
                width: 100% !important;
                flex: none !important;
            }}
        }}
        @media (max-width: 1100px) {{
            .st-key-run_details_block div[data-testid="stHorizontalBlock"] {{
                flex-direction: column !important;
            }}
            .st-key-download_group,
            .st-key-download_group > div[data-testid="stVerticalBlock"],
            .st-key-download_group div[data-testid="stHorizontalBlock"] {{
                justify-content: flex-start !important;
            }}
        }}
        @media (max-width: 700px) {{
            .st-key-overview_telemetry div[data-testid="stHorizontalBlock"],
            .st-key-overview_arch div[data-testid="stHorizontalBlock"] {{
                grid-template-columns: 1fr !important;
            }}
            .st-key-download_group div[data-testid="stDownloadButton"],
            .st-key-download_group div[data-testid="stDownloadButton"] button {{
                width: 100% !important;
                min-width: 0 !important;
            }}
        }}

        /* Autonomous Agent Pipeline Stepper & Live Stream Terminal */
        .agent-stepper {{
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 8px;
            margin: 10px 0 14px 0;
        }}
        .agent-step {{
            border: 1px solid var(--border);
            background: var(--bg-card);
            border-radius: 10px;
            padding: 8px 10px;
            text-align: center;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: var(--text-muted);
        }}
        .agent-step-active {{
            border-color: var(--teal);
            background: var(--success-bg);
            color: var(--navy);
            box-shadow: 0 2px 8px {p["card_shadow"]};
        }}
        .agent-step-done {{
            border-color: var(--mint);
            background: var(--table-head);
            color: var(--success-text);
        }}
        .agent-terminal {{
            background: var(--terminal-bg);
            color: var(--mint);
            border-radius: 10px;
            padding: 12px 14px;
            font-family: 'JetBrains Mono', Consolas, monospace;
            font-size: 12px;
            line-height: 1.55;
            max-height: 310px;
            overflow-y: auto;
        }}
        @media (max-width: 1000px) {{
            .agent-stepper {{
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_workload_metric_grid(blk: Dict[str, Any], columns: int = 4) -> None:
    """Renders existing parsed workload report fields inside a multi-column grid."""
    attrs_raw = str(blk.get("Kernel attributes", ""))
    regs_match = re.search(r"regs/thread\s*=\s*([^,]+)", attrs_raw)
    occ_match = re.search(r"theo_occ\s*=\s*([^,]+)", attrs_raw)
    regs_val = regs_match.group(1).strip() if regs_match else "N/A"
    occ_val = occ_match.group(1).strip() if occ_match else "N/A"
    val_status = str(blk.get("Validation status", "UNKNOWN"))
    badge_cls = "badge-live" if val_status == "PASS" else "badge-fail"

    cells = [
        ("Avg Kernel", str(blk.get("Avg Kernel time", "N/A"))),
        ("End-to-End", str(blk.get("Avg End-to-End time", "N/A"))),
        ("Alloc", str(blk.get("Avg Alloc time", "N/A"))),
        ("H2D Transfer", str(blk.get("Avg H2D transfer", "N/A"))),
        ("D2H Transfer", str(blk.get("Avg D2H transfer", "N/A"))),
        ("Free", str(blk.get("Avg Free time", "N/A"))),
        ("Max Abs Error", str(blk.get("Max absolute error", "N/A"))),
        ("Regs / Thread", regs_val),
        ("Theo Occupancy", occ_val),
    ]
    cell_html = "".join(
        f"<div style='background:var(--bg-page);border:1px solid var(--border);border-radius:8px;padding:10px 12px;'>"
        f"<div style='font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;color:var(--text-muted);'>{html.escape(k)}</div>"
        f"<div class='mono' style='font-size:14px;font-weight:600;color:var(--navy);margin-top:3px;'>{html.escape(v)}</div>"
        f"</div>"
        for k, v in cells
    )
    st.markdown(
        f"<div class='dash-card'>"
        f"<div style='display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;'>"
        f"<span style='font-size:16px;font-weight:600;color:var(--navy);'>{html.escape(str(blk.get('workload_id', 'workload')))} "
        f"<span class='mono' style='font-size:12px;color:var(--text-muted);'>({html.escape(str(blk.get('Dimensions', 'N/A')))})</span></span>"
        f"<span class='dash-badge {badge_cls}'>Validation: {html.escape(val_status)}</span>"
        f"</div>"
        f"<div style='display:grid;grid-template-columns:repeat({columns},minmax(0,1fr));gap:10px;'>{cell_html}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
