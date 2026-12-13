"""Table and CSV/JSON download helpers."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st


def render_csv_download(df: pd.DataFrame, filename: str, label: str = "Download CSV", key: str = "") -> None:
    if df.empty:
        return
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=key or f"dl_csv_{filename}",
    )


def render_json_download(data: Optional[Dict[str, Any]], filename: str, label: str = "Download JSON", key: str = "") -> None:
    if not data:
        return
    json_bytes = json.dumps(data, indent=2).encode("utf-8")
    st.download_button(
        label=label,
        data=json_bytes,
        file_name=filename,
        mime="application/json",
        key=key or f"dl_json_{filename}",
    )
