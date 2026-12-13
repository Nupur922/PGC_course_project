"""Generate Phase 6 performance plots using Matplotlib from measured CSV outputs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("results") / "phase6"
PLOT_DIR = ROOT / "plots"
TIERS = ["small", "medium", "large"]
STRATEGIES = ["sequential", "concurrent", "heuristic"]
STRAT_LABELS = {"sequential": "Sequential", "concurrent": "Concurrent", "heuristic": "Heuristic"}
COLORS = {"sequential": "#4C78A8", "concurrent": "#E45756", "heuristic": "#54A24B"}


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_1_execution_time(batch_rows: List[Dict[str, str]]) -> None:
    tel_on = [r for r in batch_rows if r["telemetry_mode"] == "telemetry_on"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    x = np.arange(len(TIERS))
    width = 0.25

    for idx, strat in enumerate(STRATEGIES):
        k_vals, k_errs, h_vals, h_errs = [], [], [], []
        for tier in TIERS:
            row = next(r for r in tel_on if r["tier"] == tier and r["strategy"] == strat)
            k_vals.append(float(row["total_kernel_makespan_ms"]))
            k_errs.append(float(row["total_kernel_makespan_stddev_ms"]))
            h_vals.append(float(row["total_host_makespan_ms"]))
            h_errs.append(float(row["total_host_makespan_stddev_ms"]))

        axes[0].bar(x + (idx - 1) * width, k_vals, width, yerr=k_errs, capsize=3,
                    label=STRAT_LABELS[strat], color=COLORS[strat])
        axes[1].bar(x + (idx - 1) * width, h_vals, width, yerr=h_errs, capsize=3,
                    label=STRAT_LABELS[strat], color=COLORS[strat])

    axes[0].set_title("Kernel Makespan (CUDA Events)")
    axes[0].set_ylabel("Makespan (ms)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([t.capitalize() for t in TIERS])
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Host End-to-End Makespan (Incl. Overheads)")
    axes[1].set_ylabel("Makespan (ms)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([t.capitalize() for t in TIERS])
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    fig.suptitle("Sequential vs Concurrent vs Heuristic Execution Time (RTX 5060 Ti)", fontsize=12)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "01_scheduler_execution_time.png", dpi=160)
    plt.close(fig)


def plot_2_pairwise_slowdown(pairwise_rows: List[Dict[str, str]]) -> None:
    pairs_order = [
        "matmul+conv2d",
        "matmul+vecadd",
        "matmul+reduction",
        "conv2d+vecadd",
        "conv2d+reduction",
        "vecadd+reduction",
    ]

    def normalize_pair(pid: str) -> str:
        for t in TIERS:
            pid = pid.replace("_" + t, "")
        return pid

    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(pairs_order))
    width = 0.25
    tier_colors = {"small": "#72B7B2", "medium": "#F58518", "large": "#E45756"}

    for idx, tier in enumerate(TIERS):
        vals = []
        for p_norm in pairs_order:
            row = next(r for r in pairwise_rows if r["tier"] == tier and normalize_pair(r["pair_id"]) == p_norm)
            vals.append(float(row["kernel_max_slowdown"]))
        ax.bar(x + (idx - 1) * width, vals, width, label=tier.capitalize(), color=tier_colors[tier])

    ax.axhline(1.35, color="black", linestyle="--", linewidth=1.2, label="Max Slowdown Limit (1.35x)")
    ax.set_yscale("log")
    ax.set_title("Pairwise Worst-Case Kernel Slowdown Across Workload Tiers (Log Scale)")
    ax.set_ylabel("Max(Slowdown_A, Slowdown_B) [x]")
    ax.set_xticks(x)
    ax.set_xticklabels(pairs_order, rotation=20, ha="right")
    ax.grid(axis="y", which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "02_pairwise_slowdown_comparison.png", dpi=160)
    plt.close(fig)


def plot_3_makespan_improvement(pairwise_rows: List[Dict[str, str]]) -> None:
    pairs_order = [
        "matmul+conv2d",
        "matmul+vecadd",
        "matmul+reduction",
        "conv2d+vecadd",
        "conv2d+reduction",
        "vecadd+reduction",
    ]

    def normalize_pair(pid: str) -> str:
        for t in TIERS:
            pid = pid.replace("_" + t, "")
        return pid

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(pairs_order))
    width = 0.25
    tier_colors = {"small": "#72B7B2", "medium": "#F58518", "large": "#E45756"}

    for idx, tier in enumerate(TIERS):
        k_imps, e_imps = [], []
        for p_norm in pairs_order:
            row = next(r for r in pairwise_rows if r["tier"] == tier and normalize_pair(r["pair_id"]) == p_norm)
            k_imps.append(float(row["kernel_improvement_pct"]))
            e_imps.append(float(row["e2e_improvement_pct"]))
        axes[0].bar(x + (idx - 1) * width, k_imps, width, label=tier.capitalize(), color=tier_colors[tier])
        axes[1].bar(x + (idx - 1) * width, e_imps, width, label=tier.capitalize(), color=tier_colors[tier])

    for ax, title in [
        (axes[0], "Kernel Makespan Improvement vs Sequential (%)"),
        (axes[1], "End-to-End Makespan Improvement vs Sequential (%)"),
    ]:
        ax.axhline(0.0, color="black", linewidth=0.9)
        ax.axhline(5.0, color="#54A24B", linestyle="--", linewidth=1.1, label="Min Improvement Threshold (5%)")
        ax.set_title(title)
        ax.set_ylabel("Improvement (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(pairs_order, rotation=22, ha="right")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    fig.suptitle("Pairwise Makespan Improvement by Workload Pair and Size Tier", fontsize=12)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "03_makespan_improvement_by_pair.png", dpi=160)
    plt.close(fig)


def plot_4_throughput(batch_rows: List[Dict[str, str]]) -> None:
    tel_on = [r for r in batch_rows if r["telemetry_mode"] == "telemetry_on"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(TIERS))
    width = 0.25

    for idx, strat in enumerate(STRATEGIES):
        k_tps, h_tps = [], []
        for tier in TIERS:
            row = next(r for r in tel_on if r["tier"] == tier and r["strategy"] == strat)
            k_tps.append(float(row["kernel_throughput_wps"]))
            h_tps.append(float(row["host_throughput_wps"]))
        axes[0].bar(x + (idx - 1) * width, k_tps, width, label=STRAT_LABELS[strat], color=COLORS[strat])
        axes[1].bar(x + (idx - 1) * width, h_tps, width, label=STRAT_LABELS[strat], color=COLORS[strat])

    axes[0].set_title("Kernel Throughput (Workloads / sec)")
    axes[0].set_ylabel("Workloads / sec")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([t.capitalize() for t in TIERS])
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Host End-to-End Throughput (Workloads / sec)")
    axes[1].set_ylabel("Workloads / sec")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([t.capitalize() for t in TIERS])
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    fig.suptitle("Throughput Comparison Across Scheduling Strategies", fontsize=12)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "04_throughput_comparison.png", dpi=160)
    plt.close(fig)


def plot_5_gpu_utilization_over_time() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)

    for strat in STRATEGIES:
        tel_path = ROOT / "eval" / "large" / strat / "execution_telemetry.csv"
        rows = read_csv_rows(tel_path)
        t_ms = [float(r["elapsed_ms"]) for r in rows]
        gpu_u = [float(r["gpu_util_pct"]) for r in rows if r["gpu_util_pct"] != ""]
        pwr_w = [float(r["power_w"]) for r in rows if r["power_w"] != ""]
        if len(gpu_u) == len(t_ms):
            axes[0].plot(t_ms, gpu_u, marker="o", markersize=3, label=STRAT_LABELS[strat], color=COLORS[strat])
        if len(pwr_w) == len(t_ms):
            axes[1].plot(t_ms, pwr_w, marker="s", markersize=3, label=STRAT_LABELS[strat], color=COLORS[strat])

    axes[0].set_title("Device-Level NVML GPU Utilization Over Time (Large Tier)")
    axes[0].set_ylabel("GPU Utilization (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Device-Level Power Draw Over Time (Large Tier)")
    axes[1].set_xlabel("Elapsed Time (ms)")
    axes[1].set_ylabel("Power Draw (W)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "05_gpu_utilization_over_time.png", dpi=160)
    plt.close(fig)


def plot_6_vram_comparison(batch_rows: List[Dict[str, str]]) -> None:
    tel_on = [r for r in batch_rows if r["telemetry_mode"] == "telemetry_on"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(TIERS))
    width = 0.25

    for idx, strat in enumerate(STRATEGIES):
        dev_peak, excl_sum = [], []
        for tier in TIERS:
            row = next(r for r in tel_on if r["tier"] == tier and r["strategy"] == strat)
            dev_peak.append(float(row["device_peak_vram_used_mb"]))
            excl_sum.append(float(row["workload_exclusive_vram_sum_mb"]))
        axes[0].bar(x + (idx - 1) * width, dev_peak, width, label=STRAT_LABELS[strat], color=COLORS[strat])
        if idx == 0:
            axes[1].bar(x, excl_sum, 0.45, label="Batch Exclusive Buffer Sum", color="#72B7B2")

    axes[0].set_title("Device-Wide Peak CUDA VRAM Used (Incl. Desktop/Driver)")
    axes[0].set_ylabel("VRAM (MiB)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([t.capitalize() for t in TIERS])
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Workload-Exclusive Allocated VRAM Sum (4 Workloads)")
    axes[1].set_ylabel("Allocated Buffers (MiB)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([t.capitalize() for t in TIERS])
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    fig.suptitle("Device-Wide Peak VRAM vs Workload-Exclusive Allocation", fontsize=12)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "06_vram_consumption_comparison.png", dpi=160)
    plt.close(fig)


def plot_7_sensitivity(sens_rows: List[Dict[str, str]]) -> None:
    slow_rows = [r for r in sens_rows if r["sweep_axis"] == "max_slowdown"]
    thresholds = ["1.15", "1.25", "1.35", "1.50"]
    tier_colors = {"small": "#72B7B2", "medium": "#F58518", "large": "#E45756"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    x = np.arange(len(thresholds))
    width = 0.25

    for idx, tier in enumerate(TIERS):
        acc_cnt, imps, max_slows = [], [], []
        for thr in thresholds:
            row = next(r for r in slow_rows if r["tier"] == tier and r["max_slowdown_threshold"] == thr)
            acc_cnt.append(int(row["accepted_pairs_count"]))
            imps.append(float(row["actual_kernel_imp_vs_seq_pct"]))
            max_slows.append(float(row["actual_max_kernel_slowdown"]))

        axes[0].bar(x + (idx - 1) * width, acc_cnt, width, label=tier.capitalize(), color=tier_colors[tier])
        axes[1].plot(thresholds, imps, marker="o", label=tier.capitalize(), color=tier_colors[tier])
        axes[2].plot(thresholds, max_slows, marker="s", label=tier.capitalize(), color=tier_colors[tier])

    axes[0].set_title("Accepted Co-location Pairs")
    axes[0].set_xlabel("Max Slowdown Threshold (x)")
    axes[0].set_ylabel("Pair Count")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(thresholds)
    axes[0].set_ylim(0, 2.5)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].axhline(0.0, color="black", linewidth=0.9)
    axes[1].set_title("Actual Kernel Makespan Change vs Seq (%)")
    axes[1].set_xlabel("Max Slowdown Threshold (x)")
    axes[1].set_ylabel("Improvement (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(thresholds, [float(t) for t in thresholds], linestyle="--", color="black", label="Threshold Limit")
    axes[2].set_title("Actual Max Kernel Slowdown")
    axes[2].set_xlabel("Max Slowdown Threshold (x)")
    axes[2].set_ylabel("Max Slowdown (x)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.suptitle("Heuristic Threshold Sensitivity (max_slowdown = 1.15x to 1.50x)", fontsize=12)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "07_heuristic_threshold_sensitivity.png", dpi=160)
    plt.close(fig)


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    batch_rows = read_csv_rows(ROOT / "batch_comparison_summary.csv")
    pairwise_rows = read_csv_rows(ROOT / "all_pairwise_summary.csv")
    sens_rows = read_csv_rows(ROOT / "sensitivity_summary.csv")

    plot_1_execution_time(batch_rows)
    plot_2_pairwise_slowdown(pairwise_rows)
    plot_3_makespan_improvement(pairwise_rows)
    plot_4_throughput(batch_rows)
    plot_5_gpu_utilization_over_time()
    plot_6_vram_comparison(batch_rows)
    plot_7_sensitivity(sens_rows)

    generated = sorted(p.name for p in PLOT_DIR.glob("*.png"))
    print("Generated plots:", ", ".join(generated))


if __name__ == "__main__":
    main()
