"""Aggregate Phase 6 experimental CSV/JSON outputs into clean summary tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path("results") / "phase6"
TIERS = ["small", "medium", "large"]
STRATEGIES = ["sequential", "concurrent", "heuristic"]


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_pairwise_summary() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for tier in TIERS:
        inter_path = ROOT / "calibration" / tier / "pairwise_interference.csv"
        compat_path = ROOT / "calibration" / tier / "compatibility_matrix.csv"
        inter_rows = read_csv_rows(inter_path)
        compat_map = {r["pair_id"]: r for r in read_csv_rows(compat_path)}

        for r in inter_rows:
            c = compat_map.get(r["pair_id"], {})
            rows.append({
                "tier": tier,
                "pair_id": r["pair_id"],
                "workload_a": r["workload_a"],
                "workload_b": r["workload_b"],
                "combined_vram_mb": f"{float(r['combined_vram_bytes']) / (1024.0 * 1024.0):.2f}",
                "peak_cuda_vram_mb": f"{float(r['peak_cuda_vram_used_bytes']) / (1024.0 * 1024.0):.2f}",
                "solo_kernel_a_ms": r["solo_kernel_a_ms"],
                "solo_kernel_b_ms": r["solo_kernel_b_ms"],
                "seq_kernel_ms": r["seq_kernel_makespan_ms"],
                "conc_kernel_ms": r["conc_kernel_makespan_ms"],
                "shared_kernel_a_ms": r["shared_kernel_a_ms"],
                "shared_kernel_b_ms": r["shared_kernel_b_ms"],
                "kernel_slowdown_a": r["kernel_slowdown_a"],
                "kernel_slowdown_b": r["kernel_slowdown_b"],
                "kernel_max_slowdown": f"{max(float(r['kernel_slowdown_a']), float(r['kernel_slowdown_b'])):.4f}",
                "kernel_improvement_pct": r["kernel_improvement_pct"],
                "kernel_compatibility_score": c.get("kernel_compatibility_score", ""),
                "hardware_overlap_observed": r["hardware_overlap_observed"],
                "avg_overlap_ms": r["avg_overlap_ms"],
                "solo_e2e_a_ms": r["solo_e2e_a_ms"],
                "solo_e2e_b_ms": r["solo_e2e_b_ms"],
                "seq_e2e_ms": r["seq_e2e_makespan_ms"],
                "conc_e2e_ms": r["conc_e2e_makespan_ms"],
                "e2e_slowdown_a": r["e2e_slowdown_a"],
                "e2e_slowdown_b": r["e2e_slowdown_b"],
                "e2e_max_slowdown": f"{max(float(r['e2e_slowdown_a']), float(r['e2e_slowdown_b'])):.4f}",
                "e2e_improvement_pct": r["e2e_improvement_pct"],
                "e2e_compatibility_score": c.get("e2e_compatibility_score", ""),
                "beneficial_kernel": c.get("beneficial_kernel", ""),
                "beneficial_e2e": c.get("beneficial_e2e", ""),
                "both_validated": r["both_validated"],
            })
    return rows


def extract_eval_row(tier: str, strategy: str, mode_label: str, report_dir: Path) -> Dict[str, Any]:
    rep = read_json(report_dir / "execution_report.json")
    recs = rep["records"]
    excl_vram_bytes = sum(int(r["workload_vram_bytes"]) for r in recs)
    max_e2e_slow = max(float(r["e2e_slowdown"]) for r in recs) if recs else 1.0
    avg_e2e_slow = sum(float(r["e2e_slowdown"]) for r in recs) / len(recs) if recs else 1.0
    sum_host_workloads = sum(float(r["host_total_time_ms"]) for r in recs)

    accepted = sum(1 for d in rep["decisions"] if d["action"] == "CO_LOCATE")
    rejected = sum(1 for d in rep["decisions"] if d["action"] == "REJECT_PAIR")

    return {
        "tier": tier,
        "telemetry_mode": mode_label,
        "strategy": strategy,
        "run_id": rep["run_id"],
        "all_succeeded": rep["all_succeeded"],
        "all_validated": rep["all_validated"],
        "hardware_overlap_observed": rep["hardware_overlap_observed"],
        "scheduling_overhead_ms": f"{float(rep['scheduling_overhead_ms']):.6f}",
        "execution_overhead_ms": f"{float(rep['execution_overhead_ms']):.6f}",
        "telemetry_overhead_ms": f"{float(rep['telemetry_overhead_ms']):.6f}",
        "total_kernel_makespan_ms": f"{float(rep['total_kernel_makespan_ms']):.6f}",
        "total_kernel_makespan_stddev_ms": f"{float(rep['total_kernel_makespan_stddev_ms']):.6f}",
        "total_host_makespan_ms": f"{float(rep['total_host_makespan_ms']):.6f}",
        "total_host_makespan_stddev_ms": f"{float(rep['total_host_makespan_stddev_ms']):.6f}",
        "sum_workload_host_ms": f"{sum_host_workloads:.6f}",
        "kernel_throughput_wps": f"{float(rep['kernel_throughput_wps']):.3f}",
        "host_throughput_wps": f"{float(rep['host_throughput_wps']):.3f}",
        "avg_kernel_slowdown": f"{float(rep['avg_kernel_slowdown']):.4f}",
        "max_kernel_slowdown": f"{float(rep['max_kernel_slowdown']):.4f}",
        "avg_e2e_slowdown": f"{avg_e2e_slow:.4f}",
        "max_e2e_slowdown": f"{max_e2e_slow:.4f}",
        "workload_exclusive_vram_sum_mb": f"{excl_vram_bytes / (1024.0 * 1024.0):.2f}",
        "device_peak_vram_used_mb": f"{int(rep['device_peak_vram_used_bytes']) / (1024.0 * 1024.0):.2f}",
        "colocated_pairs": accepted,
        "rejected_pairs": rejected,
    }


def build_batch_summary() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for tier in TIERS:
        seq_kernel_base = None
        seq_host_base = None
        tier_rows: List[Dict[str, Any]] = []
        for strat in STRATEGIES:
            row = extract_eval_row(tier, strat, "telemetry_on", ROOT / "eval" / tier / strat)
            if strat == "sequential":
                seq_kernel_base = float(row["total_kernel_makespan_ms"])
                seq_host_base = float(row["total_host_makespan_ms"])
            tier_rows.append(row)

        for row in tier_rows:
            km = float(row["total_kernel_makespan_ms"])
            hm = float(row["total_host_makespan_ms"])
            row["kernel_improvement_vs_seq_pct"] = (
                f"{((seq_kernel_base - km) / seq_kernel_base) * 100.0:.2f}"
                if seq_kernel_base and seq_kernel_base > 0 else "0.00"
            )
            row["host_improvement_vs_seq_pct"] = (
                f"{((seq_host_base - hm) / seq_host_base) * 100.0:.2f}"
                if seq_host_base and seq_host_base > 0 else "0.00"
            )
            rows.append(row)

        no_tel_dir = ROOT / "no_telemetry" / tier
        if no_tel_dir.exists():
            seq_nt_k = None
            seq_nt_h = None
            nt_rows: List[Dict[str, Any]] = []
            for strat in STRATEGIES:
                row = extract_eval_row(tier, strat, "telemetry_off", no_tel_dir / strat)
                if strat == "sequential":
                    seq_nt_k = float(row["total_kernel_makespan_ms"])
                    seq_nt_h = float(row["total_host_makespan_ms"])
                nt_rows.append(row)
            for row in nt_rows:
                km = float(row["total_kernel_makespan_ms"])
                hm = float(row["total_host_makespan_ms"])
                row["kernel_improvement_vs_seq_pct"] = (
                    f"{((seq_nt_k - km) / seq_nt_k) * 100.0:.2f}"
                    if seq_nt_k and seq_nt_k > 0 else "0.00"
                )
                row["host_improvement_vs_seq_pct"] = (
                    f"{((seq_nt_h - hm) / seq_nt_h) * 100.0:.2f}"
                    if seq_nt_h and seq_nt_h > 0 else "0.00"
                )
                rows.append(row)
    return rows


def build_sensitivity_summary() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for tier in TIERS:
        # Use calibration solo sum as baseline for predicted & sequential reference
        cal_prof = read_csv_rows(ROOT / "calibration" / tier / "profiling_results.csv")
        solo_k_sum = sum(float(r["kernel_avg_ms"]) for r in cal_prof)
        seq_eval = read_json(ROOT / "eval" / tier / "sequential" / "execution_report.json")
        seq_k_eval = float(seq_eval["total_kernel_makespan_ms"])

        sweep_specs = [
            ("max_slowdown", "1.15", "5.0", ROOT / "sensitivity" / tier / "slow_1_15"),
            ("max_slowdown", "1.25", "5.0", ROOT / "sensitivity" / tier / "slow_1_25"),
            ("max_slowdown", "1.35", "5.0", ROOT / "sensitivity" / tier / "slow_1_35"),
            ("max_slowdown", "1.50", "5.0", ROOT / "sensitivity" / tier / "slow_1_50"),
            ("min_improvement", "1.50", "0.0", ROOT / "sensitivity" / tier / "imp_0_0"),
            ("min_improvement", "1.50", "2.5", ROOT / "sensitivity" / tier / "imp_2_5"),
            ("min_improvement", "1.50", "5.0", ROOT / "sensitivity" / tier / "imp_5_0"),
            ("min_improvement", "1.50", "10.0", ROOT / "sensitivity" / tier / "imp_10_0"),
        ]

        for sweep_axis, slow_thr, imp_thr, rdir in sweep_specs:
            rep = read_json(rdir / "execution_report.json")
            decs = rep["decisions"]
            accepted = [d for d in decs if d["action"] == "CO_LOCATE"]
            rejected = [d for d in decs if d["action"] == "REJECT_PAIR"]
            seq_items = [d for d in decs if d["action"] == "SEQUENTIAL"]

            pred_k_ms = sum(float(d["predicted_conc_ms"]) for d in accepted) + sum(
                float(d["predicted_conc_ms"]) for d in seq_items
            )
            pred_imp_pct = ((solo_k_sum - pred_k_ms) / solo_k_sum * 100.0) if solo_k_sum > 0 else 0.0
            actual_k_ms = float(rep["total_kernel_makespan_ms"])
            actual_imp_vs_seq_pct = (
                ((seq_k_eval - actual_k_ms) / seq_k_eval) * 100.0 if seq_k_eval > 0 else 0.0
            )

            accepted_str = "; ".join(f"{d['workload_a_id']}+{d['workload_b_id']}" for d in accepted)
            disagree = (
                (pred_imp_pct >= float(imp_thr) and actual_imp_vs_seq_pct < 0.0)
                or (len(accepted) > 0 and float(rep["max_kernel_slowdown"]) > float(slow_thr))
            )

            rows.append({
                "tier": tier,
                "sweep_axis": sweep_axis,
                "max_slowdown_threshold": slow_thr,
                "min_improvement_pct_threshold": imp_thr,
                "accepted_pairs_count": len(accepted),
                "rejected_pairs_count": len(rejected),
                "accepted_pairs": accepted_str,
                "predicted_kernel_ms": f"{pred_k_ms:.6f}",
                "predicted_improvement_pct": f"{pred_imp_pct:.2f}",
                "actual_kernel_ms": f"{actual_k_ms:.6f}",
                "actual_kernel_imp_vs_seq_pct": f"{actual_imp_vs_seq_pct:.2f}",
                "actual_host_ms": f"{float(rep['total_host_makespan_ms']):.6f}",
                "actual_avg_kernel_slowdown": f"{float(rep['avg_kernel_slowdown']):.4f}",
                "actual_max_kernel_slowdown": f"{float(rep['max_kernel_slowdown']):.4f}",
                "pred_actual_disagreement": int(disagree),
                "all_validated": int(bool(rep["all_validated"])),
            })
    return rows


def build_telemetry_summary() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for tier in TIERS:
        for strat in STRATEGIES:
            tel_path = ROOT / "eval" / tier / strat / "execution_telemetry.csv"
            if not tel_path.exists():
                continue
            samples = read_csv_rows(tel_path)
            if not samples:
                continue
            gpu_utils = [float(s["gpu_util_pct"]) for s in samples if s["gpu_util_pct"] != ""]
            mem_utils = [float(s["mem_util_pct"]) for s in samples if s["mem_util_pct"] != ""]
            vram_used = [float(s["vram_used_mb"]) for s in samples]
            powers = [float(s["power_w"]) for s in samples if s["power_w"] != ""]
            temps = [float(s["temperature_c"]) for s in samples if s["temperature_c"] != ""]

            rows.append({
                "tier": tier,
                "strategy": strat,
                "sample_count": len(samples),
                "duration_ms": samples[-1]["elapsed_ms"],
                "gpu_util_avg_pct": f"{sum(gpu_utils) / len(gpu_utils):.2f}" if gpu_utils else "",
                "gpu_util_max_pct": f"{max(gpu_utils):.1f}" if gpu_utils else "",
                "mem_util_avg_pct": f"{sum(mem_utils) / len(mem_utils):.2f}" if mem_utils else "",
                "vram_used_peak_mb": f"{max(vram_used):.2f}",
                "power_avg_w": f"{sum(powers) / len(powers):.2f}" if powers else "",
                "power_max_w": f"{max(powers):.2f}" if powers else "",
                "temp_avg_c": f"{sum(temps) / len(temps):.2f}" if temps else "",
            })
    return rows


def main() -> None:
    pairwise_rows = build_pairwise_summary()
    write_csv(
        ROOT / "all_pairwise_summary.csv",
        list(pairwise_rows[0].keys()),
        pairwise_rows,
    )

    batch_rows = build_batch_summary()
    write_csv(
        ROOT / "batch_comparison_summary.csv",
        list(batch_rows[0].keys()),
        batch_rows,
    )

    sens_rows = build_sensitivity_summary()
    write_csv(
        ROOT / "sensitivity_summary.csv",
        list(sens_rows[0].keys()),
        sens_rows,
    )

    tel_rows = build_telemetry_summary()
    write_csv(
        ROOT / "telemetry_summary.csv",
        list(tel_rows[0].keys()),
        tel_rows,
    )

    print(f"Pairwise rows exported   : {len(pairwise_rows)}")
    print(f"Batch comparison rows    : {len(batch_rows)}")
    print(f"Sensitivity sweep rows   : {len(sens_rows)}")
    print(f"Telemetry summary rows   : {len(tel_rows)}")


if __name__ == "__main__":
    main()
