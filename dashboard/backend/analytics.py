"""Analytical transformations separating historical Phase 3-6 data from live execution runs."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from backend.config import PAIR_DISPLAY_ORDER
from backend.executor import SubprocessExecutionResult


def normalize_pair_name(pair_id: str) -> str:
    cleaned = pair_id
    for suffix in ("_small", "_medium", "_large"):
        cleaned = cleaned.replace(suffix, "")
    return cleaned


def build_live_comparison_df(results: Dict[str, SubprocessExecutionResult]) -> pd.DataFrame:
    """Builds a structured comparison DataFrame from live ExecutionManager runs."""
    rows: List[Dict[str, Any]] = []
    for strat, res in results.items():
        if not res.ok or not res.report_json:
            continue
        rep = res.report_json
        recs = rep.get("records", [])
        avg_e2e_slow = (
            sum(float(r.get("e2e_slowdown", 1.0)) for r in recs) / len(recs) if recs else None
        )
        max_e2e_slow = max((float(r.get("e2e_slowdown", 1.0)) for r in recs), default=None)
        rows.append({
            "strategy_key": strat,
            "strategy": rep.get("scheduler_name", strat),
            "run_id": rep.get("run_id", res.run_id),
            "kernel_makespan_ms": float(rep.get("total_kernel_makespan_ms", 0.0)),
            "kernel_makespan_stddev_ms": float(rep.get("total_kernel_makespan_stddev_ms", 0.0)),
            "host_makespan_ms": float(rep.get("total_host_makespan_ms", 0.0)),
            "host_makespan_stddev_ms": float(rep.get("total_host_makespan_stddev_ms", 0.0)),
            "scheduling_overhead_ms": float(rep.get("scheduling_overhead_ms", 0.0)),
            "execution_overhead_ms": float(rep.get("execution_overhead_ms", 0.0)),
            "telemetry_overhead_ms": float(rep.get("telemetry_overhead_ms", 0.0)),
            "kernel_throughput_wps": float(rep.get("kernel_throughput_wps", 0.0)),
            "host_throughput_wps": float(rep.get("host_throughput_wps", 0.0)),
            "avg_kernel_slowdown": float(rep.get("avg_kernel_slowdown", 1.0)),
            "max_kernel_slowdown": float(rep.get("max_kernel_slowdown", 1.0)),
            "avg_e2e_slowdown": avg_e2e_slow,
            "max_e2e_slowdown": max_e2e_slow,
            "device_peak_vram_mib": round(
                float(rep.get("device_peak_vram_used_bytes", 0)) / (1024.0 * 1024.0), 2
            ),
            "hardware_overlap": bool(rep.get("hardware_overlap_observed", False)),
            "all_validated": bool(rep.get("all_validated", False)),
            "all_succeeded": bool(rep.get("all_succeeded", False)),
        })
    return pd.DataFrame(rows)


def enrich_pairwise_for_tier(
    pairwise_df: pd.DataFrame,
    compat_df: pd.DataFrame,
    decisions_df: pd.DataFrame,
    tier_lower: str,
) -> pd.DataFrame:
    """Combines historical Phase 6 pairwise metrics with the original heuristic decisions for one tier."""
    if pairwise_df.empty:
        return pd.DataFrame()

    sub = pairwise_df[pairwise_df["tier"] == tier_lower].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["pair_label"] = sub["pair_id"].map(normalize_pair_name)

    decision_map: Dict[tuple[str, str], Dict[str, str]] = {}
    if not decisions_df.empty:
        for _, d in decisions_df.iterrows():
            action = str(d.get("action", ""))
            if action in {"CO_LOCATE", "REJECT_PAIR"}:
                a = str(d.get("workload_a_id", ""))
                b = str(d.get("workload_b_id", ""))
                decision_map[(a, b)] = {"action": action, "reason": str(d.get("reason", ""))}
                decision_map[(b, a)] = {"action": action, "reason": str(d.get("reason", ""))}

    compat_map: Dict[str, Dict[str, Any]] = {}
    if not compat_df.empty:
        for _, c in compat_df.iterrows():
            compat_map[str(c.get("pair_id", ""))] = c.to_dict()

    actions: List[str] = []
    reasons: List[str] = []
    scores: List[float] = []
    for _, row in sub.iterrows():
        wa = str(row["workload_a"])
        wb = str(row["workload_b"])
        pid = str(row["pair_id"])
        dec = decision_map.get((wa, wb))
        if dec is not None:
            actions.append("ACCEPTED" if dec["action"] == "CO_LOCATE" else "REJECTED")
            reasons.append(dec["reason"])
        else:
            # Fallback to original compatibility_matrix beneficial_kernel flag if no decision row
            benef = str(row.get("beneficial_kernel", ""))
            if benef == "1":
                actions.append("ACCEPTED")
                reasons.append("Beneficial under original kernel compatibility policy")
            elif benef == "0":
                actions.append("REJECTED")
                reasons.append("Rejected under original kernel compatibility policy")
            else:
                actions.append("UNAVAILABLE")
                reasons.append("Not evaluated")

        c_row = compat_map.get(pid, {})
        try:
            scores.append(float(c_row.get("kernel_compatibility_score", row.get("kernel_compatibility_score", 0.0))))
        except Exception:
            scores.append(0.0)

    sub["original_decision"] = actions
    sub["decision_reason"] = reasons
    sub["compatibility_score"] = scores

    order_index = {name: i for i, name in enumerate(PAIR_DISPLAY_ORDER)}
    sub["_sort_order"] = sub["pair_label"].map(lambda p: order_index.get(p, 99))
    sub = sub.sort_values("_sort_order").drop(columns=["_sort_order"]).reset_index(drop=True)
    return sub
