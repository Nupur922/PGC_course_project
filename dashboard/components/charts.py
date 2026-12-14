"""Interactive Plotly chart builders using centralized colors from ui_theme.PALETTE."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from ui_theme import PAIR_DECISION_COLORS, PALETTE, STRATEGY_COLORS, TIER_COLORS


_SHORT_STRAT_LABEL = {
    "SequentialScheduler": "Sequential",
    "ConcurrentScheduler": "Concurrent",
    "PerformanceAwareHeuristicScheduler": "Heuristic",
    "sequential": "Sequential",
    "concurrent": "Concurrent",
    "heuristic": "Heuristic",
}


def _apply_layout(
    fig: go.Figure,
    title: str,
    y_title: str,
    x_title: str = "",
    height: int = 340,
) -> go.Figure:
    fig.update_layout(
        template="gpu_research",
        height=height,
        bargap=0.28,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PALETTE["bg_card"],
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=16, color=PALETTE["navy"])),
        xaxis_title=x_title,
        yaxis_title=y_title,
        margin=dict(l=56, r=24, t=40, b=56),
        legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="left", x=0.0),
    )
    return fig


def fig_live_telemetry_history(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df.empty:
        return _apply_layout(fig, "GPU Utilization & VRAM Over Time", "Percent (%)")

    if "gpu_util_pct" in df.columns and df["gpu_util_pct"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["timestamp_iso"],
                y=df["gpu_util_pct"],
                mode="lines+markers",
                name="GPU Utilization (%)",
                line=dict(color=PALETTE["navy"], width=2.2),
                marker=dict(size=5),
            )
        )
    if "mem_util_pct" in df.columns and df["mem_util_pct"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["timestamp_iso"],
                y=df["mem_util_pct"],
                mode="lines+markers",
                name="Memory Controller (%)",
                line=dict(color=PALETTE["teal"], width=2.2),
                marker=dict(size=5),
            )
        )
    if "vram_used_pct" in df.columns and df["vram_used_pct"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["timestamp_iso"],
                y=df["vram_used_pct"],
                mode="lines+markers",
                name="VRAM Used (%)",
                line=dict(color=PALETTE["amber"], width=2.2, dash="dot"),
                marker=dict(size=5),
            )
        )
    fig = _apply_layout(fig, "GPU Utilization & VRAM Over Time", "Percent (%)", "Sample Time")
    fig.update_xaxes(tickangle=0)
    return fig


def fig_live_power_temp_history(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df.empty:
        return _apply_layout(fig, "Power Draw (W) & GPU Temperature (C)", "Watts / Celsius")

    if "power_w" in df.columns and df["power_w"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["timestamp_iso"],
                y=df["power_w"],
                mode="lines+markers",
                name="Power Draw (W)",
                line=dict(color=PALETTE["orange"], width=2.2),
                marker=dict(size=5),
            )
        )
    if "temperature_c" in df.columns and df["temperature_c"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["timestamp_iso"],
                y=df["temperature_c"],
                mode="lines+markers",
                name="Temperature (C)",
                line=dict(color=PALETTE["red"], width=2.2),
                marker=dict(size=5),
            )
        )
    fig = _apply_layout(fig, "Power Draw (W) & GPU Temperature (C)", "Watts / Celsius", "Sample Time")
    fig.update_xaxes(tickangle=0)
    return fig


def fig_live_scheduler_bars(
    df: pd.DataFrame,
    y_col: str,
    err_col: str,
    title: str,
    y_label: str,
) -> go.Figure:
    fig = go.Figure()
    if df.empty:
        return _apply_layout(fig, title, y_label)

    raw_strats = df["strategy"].astype(str).tolist()
    colors = [STRATEGY_COLORS.get(str(s), PALETTE["navy"]) for s in df["strategy_key"]]
    fig.add_trace(
        go.Bar(
            x=raw_strats,
            y=df[y_col],
            error_y=dict(type="data", array=df[err_col], visible=True, color=PALETTE["text_muted"])
            if err_col and err_col in df.columns
            else None,
            marker_color=colors,
            text=[f"{v:.3f}" for v in df[y_col]],
            textposition="auto",
            showlegend=False,
        )
    )
    fig = _apply_layout(fig, title, y_label, "Strategy")
    fig.update_xaxes(
        tickmode="array",
        tickvals=raw_strats,
        ticktext=[_SHORT_STRAT_LABEL.get(s, s) for s in raw_strats],
        tickangle=0,
    )
    return fig


def fig_live_slowdown_bars(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df.empty:
        return _apply_layout(fig, "Max Individual Kernel Slowdown", "Slowdown (x)")

    raw_strats = df["strategy"].astype(str).tolist()
    colors = [STRATEGY_COLORS.get(str(s), PALETTE["navy"]) for s in df["strategy_key"]]
    fig.add_trace(
        go.Bar(
            x=raw_strats,
            y=df["max_kernel_slowdown"],
            name="Max Kernel Slowdown (x)",
            marker_color=colors,
            text=[f"{v:.2f}x" for v in df["max_kernel_slowdown"]],
            textposition="auto",
            showlegend=False,
        )
    )
    fig.add_hline(
        y=1.35,
        line_dash="dash",
        line_color=PALETTE["orange"],
        annotation_text="Policy Limit (1.35x)",
    )
    fig = _apply_layout(fig, "Max Individual Kernel Slowdown vs. Solo Baseline", "Slowdown (x)", "Strategy")
    fig.update_xaxes(
        tickmode="array",
        tickvals=raw_strats,
        ticktext=[_SHORT_STRAT_LABEL.get(s, s) for s in raw_strats],
        tickangle=0,
    )
    return fig


def fig_pairwise_tier_bars(df: pd.DataFrame, metric: str, title: str, y_label: str) -> go.Figure:
    if df.empty:
        return _apply_layout(go.Figure(), title, y_label)

    colors = [PAIR_DECISION_COLORS.get(str(d), PALETTE["navy"]) for d in df["original_decision"]]
    raw_pairs = df["pair_label"].astype(str).tolist()
    short_pairs = [p.replace("+", "<br>+ ") for p in raw_pairs]

    fig = go.Figure(
        data=[
            go.Bar(
                x=raw_pairs,
                y=df[metric].astype(float),
                marker_color=colors,
                text=[f"{float(v):.2f}" for v in df[metric]],
                textposition="auto",
                customdata=df["original_decision"],
                hovertemplate="<b>%{x}</b><br>Value: %{y:.3f}<br>Decision: %{customdata}<extra></extra>",
                showlegend=False,
            )
        ]
    )
    if "improvement" in metric:
        fig.add_hline(y=5.0, line_dash="dash", line_color=PALETTE["orange"], annotation_text="Min Gain (5%)")
        fig.add_hline(y=0.0, line_color=PALETTE["navy"], line_width=1)
    elif "slowdown" in metric:
        fig.add_hline(y=1.35, line_dash="dash", line_color=PALETTE["orange"], annotation_text="Limit (1.35x)")
    fig = _apply_layout(fig, title, y_label, "Workload Pair")
    fig.update_xaxes(tickmode="array", tickvals=raw_pairs, ticktext=short_pairs, tickangle=0)
    return fig


def fig_historical_batch_metric(
    df: pd.DataFrame,
    y_col: str,
    err_col: str,
    title: str,
    y_label: str,
    log_y: bool = False,
) -> go.Figure:
    if df.empty:
        return _apply_layout(go.Figure(), title, y_label)
    fig = px.bar(
        df,
        x="tier",
        y=y_col,
        color="strategy",
        barmode="group",
        error_y=err_col if err_col and err_col in df.columns else None,
        color_discrete_map=STRATEGY_COLORS,
        category_orders={"tier": ["small", "medium", "large"], "strategy": ["sequential", "concurrent", "heuristic"]},
        log_y=log_y,
    )
    fig = _apply_layout(fig, title, y_label, "Workload Tier")
    fig.update_xaxes(tickangle=0)
    if log_y:
        fig.update_yaxes(
            tickmode="array",
            tickvals=[1, 2, 5, 10, 20, 50],
            ticktext=["1", "2", "5", "10", "20", "50"],
        )
    return fig


def fig_historical_telemetry_over_time(df_all: pd.DataFrame) -> go.Figure:
    if df_all.empty:
        return _apply_layout(go.Figure(), "GPU Utilization Over Time", "GPU Utilization (%)")
    fig = px.line(
        df_all,
        x="elapsed_ms",
        y="gpu_util_pct",
        color="strategy",
        markers=True,
        color_discrete_map=STRATEGY_COLORS,
    )
    fig.update_traces(marker=dict(size=5), line=dict(width=2.2))
    return _apply_layout(fig, "GPU Utilization Over Time (Large Tier)", "GPU Utilization (%)", "Elapsed Time (ms)")


def fig_historical_sensitivity(df: pd.DataFrame, sweep_axis: str = "max_slowdown") -> go.Figure:
    sub = df[df["sweep_axis"] == sweep_axis].copy()
    if sub.empty:
        return _apply_layout(go.Figure(), "Heuristic Slowdown Limit Sensitivity", "Makespan Change (%)")

    x_col = "max_slowdown_threshold" if sweep_axis == "max_slowdown" else "min_improvement_pct_threshold"
    sub[x_col] = sub[x_col].astype(float)
    sub["actual_kernel_imp_vs_seq_pct"] = sub["actual_kernel_imp_vs_seq_pct"].astype(float)

    fig = px.line(
        sub,
        x=x_col,
        y="actual_kernel_imp_vs_seq_pct",
        color="tier",
        markers=True,
        hover_data=["accepted_pairs_count", "actual_max_kernel_slowdown"],
        color_discrete_map=TIER_COLORS,
    )
    fig.update_traces(marker=dict(size=6), line=dict(width=2.2))
    fig.add_hline(y=0.0, line_color=PALETTE["navy"], line_width=1)
    x_label = "Max Slowdown Limit (x)" if sweep_axis == "max_slowdown" else "Min Improvement Threshold (%)"
    fig = _apply_layout(
        fig,
        f"Heuristic Sensitivity ({x_label})",
        "Kernel Makespan Gain vs. Sequential (%)",
        x_label,
    )
    y_min = float(sub["actual_kernel_imp_vs_seq_pct"].min())
    y_max = float(sub["actual_kernel_imp_vs_seq_pct"].max())
    pad = max(1.5, (y_max - y_min) * 0.15)
    fig.update_yaxes(range=[y_min - pad, y_max + pad])
    return fig


def fig_custom_single_timing(timing_ms: Dict[str, float], title: str) -> go.Figure:
    stages = ["Alloc", "H2D Transfer", "Kernel", "D2H Transfer", "Free", "End-to-End"]
    values = [
        float(timing_ms.get("alloc_ms", 0.0)),
        float(timing_ms.get("h2d_ms", 0.0)),
        float(timing_ms.get("kernel_ms", 0.0)),
        float(timing_ms.get("d2h_ms", 0.0)),
        float(timing_ms.get("free_ms", 0.0)),
        float(timing_ms.get("e2e_ms", 0.0)),
    ]
    # Ordered so red and orange are never adjacent
    colors = [
        PALETTE["text_muted"],
        PALETTE["mint"],
        PALETTE["teal"],
        PALETTE["orange"],
        PALETTE["teal_dark"],
        PALETTE["navy"],
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=stages,
                y=values,
                marker_color=colors,
                text=[f"{v:.4f}" for v in values],
                textposition="auto",
                showlegend=False,
            )
        ]
    )
    fig = _apply_layout(fig, title, "Time (ms)", "Execution Stage")
    fig.update_xaxes(tickangle=0)
    return fig


def fig_custom_timing_breakdown(records_df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    if records_df.empty:
        return _apply_layout(fig, title, "Workload")

    # Never adjacent red/orange bars
    stage_specs = [
        ("alloc_ms", "Alloc", PALETTE["text_muted"]),
        ("h2d_ms", "H2D Transfer", PALETTE["mint"]),
        ("kernel_ms", "Kernel Execution", PALETTE["teal"]),
        ("d2h_ms", "D2H Transfer", PALETTE["orange"]),
        ("free_ms", "Free", PALETTE["navy"]),
    ]
    labels = records_df["workload_id"].astype(str).tolist()
    for col, label, color in stage_specs:
        if col in records_df.columns:
            fig.add_trace(
                go.Bar(
                    y=labels,
                    x=records_df[col].astype(float),
                    name=label,
                    orientation="h",
                    marker_color=color,
                )
            )
    fig.update_layout(barmode="stack")
    return _apply_layout(fig, title, "Workload", "Time (ms)")


def fig_custom_matrix_heatmap(arr: np.ndarray, title: str, colorscale: str = "Teal") -> go.Figure:
    disp = arr
    note = ""
    if arr.shape[0] > 128 or arr.shape[1] > 128:
        step_r = max(1, arr.shape[0] // 128)
        step_c = max(1, arr.shape[1] // 128)
        disp = arr[::step_r, ::step_c]
        note = f" (preview {disp.shape[0]}x{disp.shape[1]} of {arr.shape[0]}x{arr.shape[1]})"

    fig = px.imshow(disp, color_continuous_scale=colorscale, aspect="auto")
    return _apply_layout(fig, f"{title}{note}", "Row", "Column")


def fig_custom_vector_plot(
    vec_a: np.ndarray,
    vec_b: Optional[np.ndarray],
    vec_out: Optional[np.ndarray],
    title: str,
) -> go.Figure:
    fig = go.Figure()
    limit = min(200, int(vec_a.shape[0]))
    xs = list(range(limit))
    suffix = f" (first {limit} of {vec_a.shape[0]} elements)" if vec_a.shape[0] > limit else ""

    fig.add_trace(
        go.Scatter(x=xs, y=vec_a[:limit], mode="lines+markers", name="Input A", line=dict(color=PALETTE["navy"], width=2), marker=dict(size=4))
    )
    if vec_b is not None:
        fig.add_trace(
            go.Scatter(x=xs, y=vec_b[:limit], mode="lines+markers", name="Input B", line=dict(color=PALETTE["amber"], width=2), marker=dict(size=4))
        )
    if vec_out is not None:
        fig.add_trace(
            go.Scatter(x=xs, y=vec_out[:limit], mode="lines+markers", name="GPU Output C", line=dict(color=PALETTE["teal"], width=2.5), marker=dict(size=5))
        )
    return _apply_layout(fig, f"{title}{suffix}", "Value", "Element Index")


def fig_agent_makespan_timeline(batch_df: pd.DataFrame) -> go.Figure:
    """Plots live batch kernel makespan across autonomous agent arrivals."""
    fig = go.Figure()
    if batch_df.empty:
        return _apply_layout(fig, "Agent Batch Kernel Makespan (ms)", "Kernel Makespan (ms)", "Batch #")

    xs = batch_df["batch"].tolist()
    for col, label, color in [
        ("seq_kernel_ms", "Sequential", STRATEGY_COLORS["sequential"]),
        ("conc_kernel_ms", "Concurrent", STRATEGY_COLORS["concurrent"]),
        ("heur_kernel_ms", "Heuristic", STRATEGY_COLORS["heuristic"]),
    ]:
        if col in batch_df.columns and batch_df[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=batch_df[col],
                    mode="lines+markers",
                    name=label,
                    line=dict(color=color, width=2.4),
                    marker=dict(size=7),
                )
            )
    fig = _apply_layout(fig, "Agent Batch Kernel Makespan Over Time", "Kernel Makespan (ms)", "Agent Batch #")
    fig.update_xaxes(dtick=1)
    return fig


def fig_agent_slowdown_timeline(batch_df: pd.DataFrame, slowdown_limit: float) -> go.Figure:
    """Plots live worst-case kernel slowdown per batch alongside the adaptive slowdown guard."""
    fig = go.Figure()
    if batch_df.empty:
        return _apply_layout(fig, "Agent Contention Guard (Max Kernel Slowdown)", "Max Slowdown (x)", "Batch #")

    xs = batch_df["batch"].tolist()
    for col, label, color in [
        ("seq_max_slowdown", "Sequential", STRATEGY_COLORS["sequential"]),
        ("conc_max_slowdown", "Concurrent", STRATEGY_COLORS["concurrent"]),
        ("heur_max_slowdown", "Heuristic", STRATEGY_COLORS["heuristic"]),
    ]:
        if col in batch_df.columns and batch_df[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=batch_df[col],
                    mode="lines+markers",
                    name=label,
                    line=dict(color=color, width=2.4),
                    marker=dict(size=7),
                )
            )
    fig.add_hline(
        y=float(slowdown_limit),
        line_dash="dash",
        line_color=PALETTE["orange"],
        annotation_text=f"Guard ({slowdown_limit:.2f}x)",
        annotation_position="top left",
    )
    fig.add_hline(y=1.0, line_dash="dot", line_color=PALETTE["text_muted"])
    fig = _apply_layout(fig, "Live Tail-Latency Protection Across Batches", "Max Kernel Slowdown (x)", "Agent Batch #")
    fig.update_xaxes(dtick=1)
    return fig
