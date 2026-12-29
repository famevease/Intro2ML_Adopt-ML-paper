"""Generate 300-DPI publication figures and consolidated summary for Lab 2.

This module reads the verified JSON artifacts in ``poster/results/`` produced by
``src/stress_test_ood.py``, ``src/stress_test_extreme_ood.py``, and
``src/analyze_tradeoff_shots.py``, and exports:
    1. ``poster/results/summary.md``: Clean 2-decimal summary tables with W&B
       Run IDs and URLs for Poster A2 and README synchronization.
    2. Four 300-DPI PNG figures in ``poster/assets/``:
       - ``exp1a_svhn_ood.png``
       - ``exp1b_semantic_quartiles.png``
       - ``exp2a_tradeoff_rw_wr.png``
       - ``exp2b_kshot_crossover.png``
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


WANDB_BASE_URL = "https://wandb.ai/tghien/Intro2ML-Group05/runs"


def configure_plot_style() -> None:
    """Configure global Matplotlib typography and layout for A2 poster legibility.

    Returns:
        None
    """
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 12.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10.5,
            "figure.titlesize": 15.5,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_json(path: str) -> Dict[str, Any]:
    """Load a UTF-8 encoded JSON file from disk.

    Args:
        path: Relative or absolute path to the JSON file.

    Returns:
        Parsed dictionary containing metadata and experiment results.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_extreme_ds(extreme_data: Dict[str, Any], ds_name: str) -> Dict[str, Any]:
    """Extract dataset dictionary from extreme OOD JSON regardless of nesting.

    Args:
        extreme_data: Loaded dictionary from ``exp1_ood_extreme.json``.
        ds_name: Dataset key (``"FashionMNIST"`` or ``"MNIST"``).

    Returns:
        Dictionary mapping alpha strings to metric dictionaries.
    """
    if ds_name in extreme_data:
        return extreme_data[ds_name]
    return extreme_data.get("results", {}).get(ds_name, {})


def plot_exp1a_ood_spectrum(
    svhn_data: Dict[str, Any],
    extreme_data: Dict[str, Any],
    semantic_data: Dict[str, Any],
    out_path: str,
) -> None:
    """Plot Exp 1A multi-tier OOD domain shift spectrum and NAcc degradation.

    Args:
        svhn_data: Parsed dictionary from ``exp1_ood_svhn.json``.
        extreme_data: Parsed dictionary from ``exp1_ood_extreme.json``.
        semantic_data: Parsed dictionary from ``exp1_semantic_split.json``.
        out_path: Output PNG file path (saved at 300 DPI).

    Returns:
        None
    """
    svhn_id = svhn_data["metadata"]["wandb_run_id"]
    ext_id = extreme_data["metadata"]["wandb_run_id"]

    alphas = sorted(svhn_data["results"].keys(), key=float)
    x_vals = [float(a) for a in alphas]

    svhn_nacc0 = svhn_data["results"]["0.0"]["new_acc_mean"]
    svhn_delta = [
        svhn_data["results"][a].get(
            "delta_nacc_vs_alpha0",
            svhn_data["results"][a]["new_acc_mean"] - svhn_nacc0,
        )
        for a in alphas
    ]
    svhn_smax = svhn_data["results"]["0.0"]["mean_s_max"]

    fmnist_res = _get_extreme_ds(extreme_data, "FashionMNIST")
    mnist_res = _get_extreme_ds(extreme_data, "MNIST")

    fmnist_delta = [fmnist_res[a]["delta_nacc_vs_alpha0"] for a in alphas]
    mnist_delta = [mnist_res[a]["delta_nacc_vs_alpha0"] for a in alphas]
    fmnist_smax = fmnist_res["0.0"]["mean_s_max"]
    mnist_smax = mnist_res["0.0"]["mean_s_max"]

    q4_res = semantic_data["results"]["0.0"]["quartiles"]["Q4_highest_sim"]
    q4_smax = q4_res["mean_s_max"]
    q4_delta = [
        semantic_data["results"][a]["quartiles"]["Q4_highest_sim"]["delta_nacc_vs_alpha0"]
        for a in alphas
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)

    # Panel A: Calibration gain/drop trajectory across domain shift severity
    ax1.axhline(0.0, color="#333333", linewidth=1.2, linestyle="-", label="Uncalibrated Baseline (α = 0.0)")
    ax1.plot(
        x_vals,
        q4_delta,
        marker="o",
        linewidth=2.4,
        color="#1b7837",
        label=f"CIFAR-100 Q4 In-Domain (s_max={q4_smax:.2f})",
    )
    ax1.plot(
        x_vals,
        svhn_delta,
        marker="s",
        linewidth=2.4,
        color="#2166ac",
        label=f"SVHN RGB OOD (s_max={svhn_smax:.2f})",
    )
    ax1.plot(
        x_vals,
        mnist_delta,
        marker="^",
        linewidth=2.4,
        color="#d95f02",
        label=f"MNIST Extreme OOD (s_max={mnist_smax:.2f})",
    )
    ax1.plot(
        x_vals,
        fmnist_delta,
        marker="D",
        linewidth=2.4,
        color="#b2182b",
        label=f"FashionMNIST Extreme OOD (s_max={fmnist_smax:.2f})",
    )

    ax1.annotate(
        f"{fmnist_delta[-1]:+.2f} pp",
        xy=(x_vals[-1], fmnist_delta[-1]),
        xytext=(-46, 28),
        textcoords="offset points",
        fontsize=10.5,
        fontweight="bold",
        color="#b2182b",
        arrowprops=dict(arrowstyle="-", color="#b2182b", lw=0.9),
    )
    ax1.annotate(
        f"{mnist_delta[-1]:+.2f} pp",
        xy=(x_vals[-1], mnist_delta[-1]),
        xytext=(-82, -14),
        textcoords="offset points",
        fontsize=10.5,
        fontweight="bold",
        color="#d95f02",
        arrowprops=dict(arrowstyle="-", color="#d95f02", lw=0.9),
    )

    y_min_a = min(min(mnist_delta), min(fmnist_delta)) - 3.6
    y_max_a = max(q4_delta) + 1.8
    ax1.set_ylim(y_min_a, y_max_a)
    ax1.set_title("(a) Novel Accuracy Shift ΔNAcc(α) Across OOD Severity", fontsize=12.5, pad=10)
    ax1.set_xlabel("Calibration Weight α (Eq. 7)")
    ax1.set_ylabel("ΔNAcc vs. α = 0.0 (percentage points)")
    ax1.set_xticks(x_vals)
    ax1.legend(loc="lower left", fontsize=9.8, frameon=True, framealpha=0.94)

    # Panel B: Similarity illusion vs. Peak/Severe Calibration Effect at alpha = 0.9
    domains = ["CIFAR-100\n(Q4 High)", "SVHN\n(RGB OOD)", "MNIST\n(Grayscale)", "FashionMNIST\n(Grayscale)"]
    smax_vals = [q4_smax, svhn_smax, mnist_smax, fmnist_smax]
    delta_90 = [q4_delta[-1], svhn_delta[-1], mnist_delta[-1], fmnist_delta[-1]]
    colors = ["#1b7837", "#2166ac", "#d95f02", "#b2182b"]

    bars = ax2.bar(domains, delta_90, color=colors, width=0.52, edgecolor="#222222", linewidth=0.9)
    ax2.axhline(0.0, color="#333333", linewidth=1.2)
    for bar, d_val, s_val in zip(bars, delta_90, smax_vals):
        y_pos = d_val + 0.6 if d_val >= 0 else d_val - 0.8
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{d_val:+.2f} pp\n(s_max={s_val:.2f})",
            ha="center",
            va="bottom" if d_val >= 0 else "top",
            fontsize=10,
            fontweight="bold",
        )

    ax2.set_ylim(min(delta_90) - 5.0, max(delta_90) + 4.8)
    ax2.set_title(r"(b) Calibration Shift at $\alpha = 0.9$ by Mean $s_n^{\max}$", fontsize=12.5, pad=10)
    ax2.set_ylabel("ΔNAcc at α = 0.9 (percentage points)")

    fig.suptitle(
        f"Exp 1A: Softmax Sum-to-One Induces Negative Transfer Under Extreme OOD "
        f"[W&B Runs: {svhn_id}, {ext_id}]",
        fontsize=14.5,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.4)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_exp1b_semantic_quartiles(semantic_data: Dict[str, Any], out_path: str) -> None:
    """Plot Exp 1B semantic similarity quartile calibration gains on CIFAR-100.

    Args:
        semantic_data: Parsed dictionary from ``exp1_semantic_split.json``.
        out_path: Output PNG file path (saved at 300 DPI).

    Returns:
        None
    """
    run_id = semantic_data["metadata"]["wandb_run_id"]
    alphas = sorted(semantic_data["results"].keys(), key=float)
    x_vals = [float(a) for a in alphas]

    quartile_keys = [
        ("Q1_lowest_sim", "Q1 (Lowest Sim)", "#b2182b", "D"),
        ("Q2_low_mid_sim", "Q2 (Low-Mid Sim)", "#ef8a62", "^"),
        ("Q3_high_mid_sim", "Q3 (High-Mid Sim)", "#67a9cf", "s"),
        ("Q4_highest_sim", "Q4 (Highest Sim)", "#1b7837", "o"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=300)

    max_delta_a = 0.0
    for q_key, label, color, marker in quartile_keys:
        s_val = semantic_data["results"]["0.0"]["quartiles"][q_key]["mean_s_max"]
        deltas = [
            semantic_data["results"][a]["quartiles"][q_key]["delta_nacc_vs_alpha0"]
            for a in alphas
        ]
        max_delta_a = max(max_delta_a, max(deltas))
        ax1.plot(
            x_vals,
            deltas,
            marker=marker,
            linewidth=2.4,
            color=color,
            label=f"{label} (s_max={s_val:.3f})",
        )

    ax1.axhline(0.0, color="#333333", linewidth=1.1, linestyle="--")
    ax1.set_ylim(-0.5, max_delta_a + 1.8)
    ax1.set_title("(a) ΔNAcc(α) Trajectory Across Semantic Quartiles", fontsize=12.5, pad=10)
    ax1.set_xlabel("Calibration Weight α")
    ax1.set_ylabel("ΔNAcc vs. α = 0.0 (percentage points)")
    ax1.set_xticks(x_vals)
    ax1.legend(loc="upper left", fontsize=10, frameon=True, framealpha=0.94)

    # Panel B: Gain at optimal alpha = 0.7 by quartile
    target_alpha = "0.7" if "0.7" in semantic_data["results"] else alphas[-1]
    q_labels = ["Q1\n(Lowest)", "Q2\n(Low-Mid)", "Q3\n(High-Mid)", "Q4\n(Highest)"]
    gains_opt = [
        semantic_data["results"][target_alpha]["quartiles"][qk]["delta_nacc_vs_alpha0"]
        for qk, _, _, _ in quartile_keys
    ]
    smax_list = [
        semantic_data["results"][target_alpha]["quartiles"][qk]["mean_s_max"]
        for qk, _, _, _ in quartile_keys
    ]
    bar_colors = [c for _, _, c, _ in quartile_keys]

    bars = ax2.bar(q_labels, gains_opt, color=bar_colors, width=0.5, edgecolor="#222222", linewidth=0.9)
    for bar, g_val, s_val in zip(bars, gains_opt, smax_list):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            g_val + 0.25,
            f"{g_val:+.2f} pp\n(s={s_val:.3f})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax2.set_ylim(0, max(gains_opt) + 1.8)
    ax2.set_title(f"(b) Calibration Gain at α = {target_alpha} by Semantic Overlap", fontsize=12.5, pad=10)
    ax2.set_ylabel(f"ΔNAcc at α = {target_alpha} (percentage points)")

    fig.suptitle(
        f"Exp 1B: CIFAR-100 40 Novel Classes Split by Max Base Cosine Similarity "
        f"[W&B Run: {run_id}]",
        fontsize=14.5,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.4)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def _plot_exp2a_anatomy_panel(ax: plt.Axes, tradeoff_data: Dict[str, Any], title: str) -> None:
    """Plot a single Exp 2A transition-anatomy panel (Novel W->R, Base R->W, FNR)."""
    alphas = sorted(tradeoff_data["results"].keys(), key=float)
    x_vals = [float(a) for a in alphas]
    fnr = [tradeoff_data["results"][a]["session_8"]["fnr"] for a in alphas]
    base_rw = [tradeoff_data["results"][a]["session_8"]["base_rw_pct"] for a in alphas]
    new_wr = [tradeoff_data["results"][a]["session_8"]["new_wr_pct"] for a in alphas]

    ax.plot(
        x_vals,
        new_wr,
        marker="s",
        linewidth=2.4,
        color="#1b7837",
        label="Novel W→R (Wrong → Right Gain, %)",
    )
    ax.plot(
        x_vals,
        base_rw,
        marker="o",
        linewidth=2.4,
        color="#b2182b",
        label="Base R→W (Right → Wrong Forgetting, %)",
    )
    ax.plot(
        x_vals,
        fnr,
        marker="^",
        linewidth=2.2,
        linestyle="--",
        color="#7570b3",
        label="False Novel Rate FNR (Eq. 2, %)",
    )

    ax.annotate(
        f"W→R: {new_wr[-1]:.2f}%",
        xy=(x_vals[-1], new_wr[-1]),
        xytext=(-86, 18),
        textcoords="offset points",
        fontsize=10.0,
        fontweight="bold",
        color="#1b7837",
        arrowprops=dict(arrowstyle="-", color="#1b7837", lw=0.9),
    )
    ax.annotate(
        f"R→W: {base_rw[-1]:.2f}%",
        xy=(x_vals[-1], base_rw[-1]),
        xytext=(-78, -26),
        textcoords="offset points",
        fontsize=10.0,
        fontweight="bold",
        color="#b2182b",
        arrowprops=dict(arrowstyle="-", color="#b2182b", lw=0.9),
    )
    ax.set_ylim(-1.2, max(max(fnr), max(new_wr), max(base_rw)) + 2.5)
    ax.set_title(title, fontsize=12.5, pad=10)
    ax.set_xlabel("Calibration Weight α")
    ax.set_ylabel("Sample Rate (%)")
    ax.set_xticks(x_vals)
    ax.legend(loc="upper left", fontsize=9.6, frameon=True, framealpha=0.94)


def plot_exp2a_tradeoff_rw_wr(
    tradeoff_data: Dict[str, Any],
    out_path: str,
    mini_tradeoff_data: Optional[Dict[str, Any]] = None,
) -> None:
    """Plot Exp 2A Session 8 Base-New accuracy trade-off and R->W vs W->R shifts.

    When ``mini_tradeoff_data`` is provided, renders side-by-side transition anatomy
    for CIFAR-100 (left) and miniImageNet (right) to verify cross-dataset consistency.
    """
    run_id = tradeoff_data["metadata"]["wandb_run_id"]
    if mini_tradeoff_data is not None:
        mini_id = mini_tradeoff_data["metadata"]["wandb_run_id"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), dpi=300)
        _plot_exp2a_anatomy_panel(ax1, tradeoff_data, "(a) CIFAR-100 S8 (ResNet-20)")
        _plot_exp2a_anatomy_panel(ax2, mini_tradeoff_data, "(b) miniImageNet S8 (ResNet-18)")
        fig.suptitle(
            f"Exp 2A: Base–New Encroachment Anatomy Across Two Benchmarks "
            f"[W&B: {run_id}, {mini_id}]",
            fontsize=14.2,
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.4)
        plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        return

    alphas = sorted(tradeoff_data["results"].keys(), key=float)
    x_vals = [float(a) for a in alphas]

    bacc = [tradeoff_data["results"][a]["session_8"]["base_acc"] for a in alphas]
    nacc = [tradeoff_data["results"][a]["session_8"]["new_acc"] for a in alphas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), dpi=300)

    # Panel A: Dual-axis BAcc vs NAcc trade-off
    color_b = "#2166ac"
    color_n = "#b2182b"
    l1 = ax1.plot(
        x_vals, bacc, marker="o", linewidth=2.5, color=color_b, label="Base Accuracy (BAcc, 60 classes)"
    )
    ax1.set_xlabel("Calibration Weight α")
    ax1.set_ylabel("Base Accuracy BAcc (%)", color=color_b)
    ax1.tick_params(axis="y", labelcolor=color_b)
    ax1.set_xticks(x_vals)
    ax1.set_ylim(min(bacc) - 2.6, max(bacc) + 1.4)

    ax1_twin = ax1.twinx()
    ax1_twin.spines["top"].set_visible(False)
    ax1_twin.grid(False)
    l2 = ax1_twin.plot(
        x_vals, nacc, marker="s", linewidth=2.5, linestyle="-", color=color_n, label="Novel Accuracy (NAcc, 40 classes)"
    )
    ax1_twin.set_ylabel("Novel Accuracy NAcc (%)", color=color_n)
    ax1_twin.tick_params(axis="y", labelcolor=color_n)
    ax1_twin.set_ylim(min(nacc) - 2.1, max(nacc) + 1.2)

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="lower left", fontsize=9.8, frameon=True, framealpha=0.95)
    ax1.set_title("(a) Monotonic Base Erosion vs. Novel Gain (Session 8)", fontsize=12.5, pad=10)

    # Panel B: R->W (Base forgetting), W->R (Novel recovery), and FNR
    _plot_exp2a_anatomy_panel(ax2, tradeoff_data, "(b) Prediction Transition Anatomy (Sec. 5.2 & Eq. 2)")

    fig.suptitle(
        f"Exp 2A: Base–New Boundary Encroachment Trade-off on CIFAR-100 Session 8 "
        f"[W&B Run: {run_id}]",
        fontsize=14.5,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.6)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def _plot_exp2b_delta_panel(
    ax: plt.Axes,
    kshot_data: Dict[str, Any],
    style_map: Dict[str, Any],
    title: str,
) -> None:
    """Plot a single Exp 2B Delta-NAcc vs K panel highlighting crossover at large K."""
    k_keys = sorted(kshot_data["results"].keys(), key=int)
    k_vals = [int(k) for k in k_keys]
    x_idx = np.arange(len(k_vals))
    available_alphas = sorted(kshot_data["results"][k_keys[0]].keys(), key=float)
    target_alphas = [a for a in ["0.1", "0.5", "0.7"] if a in available_alphas]

    ax.axhline(0.0, color="#222222", linewidth=1.2, linestyle="--", label="Uncalibrated Reference (α = 0.0)")
    all_deltas = []
    for a in target_alphas:
        label, color, marker, _ = style_map[a]
        delta_series = [
            kshot_data["results"][k][a]["session_8"]["delta_nacc_vs_alpha0"] for k in k_keys
        ]
        all_deltas.extend(delta_series)
        ax.plot(
            x_idx,
            delta_series,
            marker=marker,
            linewidth=2.4,
            color=color,
            label=label,
        )

    ax.axvspan(len(k_vals) - 1.45, len(k_vals) - 0.55, color="#fddbc7", alpha=0.45, label="Crossover Regime (K = 50)")
    ax.set_ylim(min(min(all_deltas), 0.0) - 0.45, max(all_deltas) + 0.55)
    ax.set_title(title, fontsize=12.5, pad=10)
    ax.set_xlabel("Support Shots per Novel Class (K)")
    ax.set_ylabel("ΔNAcc vs. α = 0.0 (percentage points)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{k}-shot" for k in k_vals])
    ax.legend(loc="upper right", fontsize=9.4, frameon=True, framealpha=0.94)


def plot_exp2b_kshot_crossover(
    kshot_data: Dict[str, Any],
    out_path: str,
    mini_kshot_data: Optional[Dict[str, Any]] = None,
) -> None:
    """Plot Exp 2B K-shot sweep showing crossover where calibration turns harmful.

    When ``mini_kshot_data`` is provided, renders side-by-side Delta-NAcc(K) curves
    for CIFAR-100 (left) and miniImageNet (right).
    """
    run_id = kshot_data["metadata"]["wandb_run_id"]
    style_map = {
        "0.0": ("Uncalibrated (α = 0.0)", "#222222", "o", "--"),
        "0.1": ("Low Shrinkage (α = 0.1)", "#2166ac", "^", "-"),
        "0.5": ("Moderate Shrinkage (α = 0.5)", "#d95f02", "s", "-"),
        "0.7": ("Strong Shrinkage (α = 0.7)", "#b2182b", "D", "-"),
    }

    if mini_kshot_data is not None:
        mini_id = mini_kshot_data["metadata"]["wandb_run_id"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), dpi=300)
        _plot_exp2b_delta_panel(ax1, kshot_data, style_map, "(a) CIFAR-100 S8: ΔNAcc(α) vs. K")
        _plot_exp2b_delta_panel(ax2, mini_kshot_data, style_map, "(b) miniImageNet S8: ΔNAcc(α) vs. K")
        fig.suptitle(
            f"Exp 2B: K-Shot Variance Shrinkage Induces Crossover Across Both Datasets "
            f"[W&B: {run_id}, {mini_id}]",
            fontsize=14.2,
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.4)
        plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        return

    k_keys = sorted(kshot_data["results"].keys(), key=int)
    k_vals = [int(k) for k in k_keys]
    x_idx = np.arange(len(k_vals))

    available_alphas = sorted(kshot_data["results"][k_keys[0]].keys(), key=float)
    target_alphas = [a for a in ["0.0", "0.1", "0.5", "0.7"] if a in available_alphas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), dpi=300)

    # Panel A: Absolute Session 8 NAcc vs K
    for a in target_alphas:
        label, color, marker, ls = style_map.get(a, (f"α = {a}", "#555555", "o", "-"))
        nacc_series = [kshot_data["results"][k][a]["session_8"]["new_acc"] for k in k_keys]
        ax1.plot(
            x_idx,
            nacc_series,
            marker=marker,
            linestyle=ls,
            linewidth=2.4,
            color=color,
            label=label,
        )

    ax1.set_title("(a) Session 8 NAcc Across Support Size K", fontsize=12.5, pad=10)
    ax1.set_xlabel("Support Shots per Novel Class (K)")
    ax1.set_ylabel("Session 8 Novel Accuracy NAcc (%)")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"{k}-shot" for k in k_vals])
    ax1.legend(loc="upper left", fontsize=9.8, frameon=True, framealpha=0.94)

    # Panel B: Delta NAcc vs alpha=0.0 highlighting crossover at K=50
    _plot_exp2b_delta_panel(ax2, kshot_data, style_map, "(b) Gain ΔNAcc(α) Vanishes & Inverts at Large K")

    fig.suptitle(
        f"Exp 2B: K-Shot Variance Shrinkage Cov(c_n) = Σ_n / K Induces Crossover "
        f"[W&B Run: {run_id}]",
        fontsize=14.5,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93], w_pad=2.4)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def generate_summary_markdown(
    svhn_data: Dict[str, Any],
    extreme_data: Dict[str, Any],
    semantic_data: Dict[str, Any],
    tradeoff_data: Dict[str, Any],
    kshot_data: Dict[str, Any],
    out_md_path: str,
) -> None:
    """Write consolidated 2-decimal Markdown summary tables to ``poster/results/summary.md``.

    Args:
        svhn_data: Parsed dictionary from ``exp1_ood_svhn.json``.
        extreme_data: Parsed dictionary from ``exp1_ood_extreme.json``.
        semantic_data: Parsed dictionary from ``exp1_semantic_split.json``.
        tradeoff_data: Parsed dictionary from ``exp2_tradeoff_anatomy.json``.
        kshot_data: Parsed dictionary from ``exp2_kshot_sweep.json``.
        out_md_path: Output Markdown path (``poster/results/summary.md``).

    Returns:
        None
    """
    run_1ab = svhn_data["metadata"]["wandb_run_id"]
    run_1ext = extreme_data["metadata"]["wandb_run_id"]
    run_2ab = tradeoff_data["metadata"]["wandb_run_id"]

    lines: List[str] = [
        "# Lab 2 Consolidated Empirical Summary (Group 05 — TEEN)",
        "",
        "All experiments reuse `base_model.pth` from W&B run [`7p556r1c`](https://wandb.ai/tghien/Intro2ML-Group05/runs/7p556r1c) (`ResNet-20`, $d=64$, $\\tau=16.0$, `seed=2026`).",
        "",
        "## 1. W&B Experiment Traceability",
        "",
        "| Experiment | Script | JSON Artifact | W&B Run ID | Public URL |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| **Exp 1A (SVHN RGB OOD)** | `src/stress_test_ood.py` | `exp1_ood_svhn.json` | `{run_1ab}` | {WANDB_BASE_URL}/{run_1ab} |",
        f"| **Exp 1A-Ext (FashionMNIST & MNIST)** | `src/stress_test_extreme_ood.py` | `exp1_ood_extreme.json` | `{run_1ext}` | {WANDB_BASE_URL}/{run_1ext} |",
        f"| **Exp 1B (Semantic Quartiles)** | `src/stress_test_ood.py` | `exp1_semantic_split.json` | `{run_1ab}` | {WANDB_BASE_URL}/{run_1ab} |",
        f"| **Exp 2A (Trade-off Anatomy)** | `src/analyze_tradeoff_shots.py` | `exp2_tradeoff_anatomy.json` | `{run_2ab}` | {WANDB_BASE_URL}/{run_2ab} |",
        f"| **Exp 2B (K-Shot Sweep)** | `src/analyze_tradeoff_shots.py` | `exp2_kshot_sweep.json` | `{run_2ab}` | {WANDB_BASE_URL}/{run_2ab} |",
        "",
        "---",
        "",
        f"## 2. Exp 1A: Multi-Tier OOD Stress Test (`{run_1ab}` & `{run_1ext}`)",
        "",
        "### 2.1. SVHN (RGB Street Digits OOD, 2 Sessions 5-Way 5-Shot)",
        "",
        "| $\\alpha$ | Mean $s_n^{\\max}$ | `BAcc` (%) | `NAcc` (%) | $\\Delta\\text{NAcc}$ (pp) | `HMean` (%) | `AvgAcc` (%) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    svhn_nacc0 = svhn_data["results"]["0.0"]["new_acc_mean"]
    for a in sorted(svhn_data["results"].keys(), key=float):
        st = svhn_data["results"][a]
        delta_n = st.get("delta_nacc_vs_alpha0", st["new_acc_mean"] - svhn_nacc0)
        lines.append(
            f"| `{a}` | `{st['mean_s_max']:.4f}` | "
            f"`{st['base_acc_mean']:.2f} ± {st['base_acc_std']:.2f}` | "
            f"`{st['new_acc_mean']:.2f} ± {st['new_acc_std']:.2f}` | "
            f"`{delta_n:+.2f}` | `{st['hmean_mean']:.2f}` | `{st['avg_acc_mean']:.2f}` |"
        )

    for sub_idx, ds_name in enumerate(["FashionMNIST", "MNIST"], start=2):
        ds_res = _get_extreme_ds(extreme_data, ds_name)
        lines.extend(
            [
                "",
                f"### 2.{sub_idx}. {ds_name} (Grayscale Extreme OOD, Run `{run_1ext}`)",
                "",
                "| $\\alpha$ | Mean $s_n^{\\max}$ | `BAcc` (%) | $\\Delta\\text{BAcc}$ (pp) | `NAcc` (%) | $\\Delta\\text{NAcc}$ (pp) | `AvgAcc` (%) | $\\Delta\\text{AvgAcc}$ (pp) |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for a in sorted(ds_res.keys(), key=float):
            st = ds_res[a]
            lines.append(
                f"| `{a}` | `{st['mean_s_max']:.4f}` | "
                f"`{st['base_acc_mean']:.2f}` | `{st['delta_bacc_vs_alpha0']:+.2f}` | "
                f"`{st['new_acc_mean']:.2f}` | `{st['delta_nacc_vs_alpha0']:+.2f}` | "
                f"`{st['avg_acc_mean']:.2f}` | `{st['delta_avg_vs_alpha0']:+.2f}` |"
            )

    q_ref = semantic_data["results"]["0.0"]["quartiles"]
    q1_s = q_ref["Q1_lowest_sim"]["mean_s_max"]
    q2_s = q_ref["Q2_low_mid_sim"]["mean_s_max"]
    q3_s = q_ref["Q3_high_mid_sim"]["mean_s_max"]
    q4_s = q_ref["Q4_highest_sim"]["mean_s_max"]

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 3. Exp 1B: CIFAR-100 Semantic-Distance Quartile Split (`{run_1ab}`)",
            "",
            f"| $\\alpha$ | Q1 Lowest (`s={q1_s:.3f}`) | Q2 Low-Mid (`s={q2_s:.3f}`) | Q3 High-Mid (`s={q3_s:.3f}`) | Q4 Highest (`s={q4_s:.3f}`) |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for a in sorted(semantic_data["results"].keys(), key=float):
        q = semantic_data["results"][a]["quartiles"]
        lines.append(
            f"| `{a}` | "
            f"`{q['Q1_lowest_sim']['nacc']:.2f}% ({q['Q1_lowest_sim']['delta_nacc_vs_alpha0']:+.2f})` | "
            f"`{q['Q2_low_mid_sim']['nacc']:.2f}% ({q['Q2_low_mid_sim']['delta_nacc_vs_alpha0']:+.2f})` | "
            f"`{q['Q3_high_mid_sim']['nacc']:.2f}% ({q['Q3_high_mid_sim']['delta_nacc_vs_alpha0']:+.2f})` | "
            f"`{q['Q4_highest_sim']['nacc']:.2f}% ({q['Q4_highest_sim']['delta_nacc_vs_alpha0']:+.2f})` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 4. Exp 2A: Session 8 Base–New Trade-off Anatomy (`{run_2ab}`)",
            "",
            "| $\\alpha$ | `BAcc` (%) | `NAcc` (%) | `FNR` (%) | `FPR` (%) | Base `R→W` (%) | Novel `W→R` (%) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for a in sorted(tradeoff_data["results"].keys(), key=float):
        s8 = tradeoff_data["results"][a]["session_8"]
        lines.append(
            f"| `{a}` | `{s8['base_acc']:.2f}` | `{s8['new_acc']:.2f}` | "
            f"`{s8['fnr']:.2f}` | `{s8['fpr']:.2f}` | "
            f"`{s8['base_rw_pct']:.2f}` | `{s8['new_wr_pct']:.2f}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 5. Exp 2B: K-Shot Support Sweep at Session 8 (`{run_2ab}`)",
            "",
            "| Shots $K$ | $\\alpha = 0.0$ `NAcc` | $\\alpha = 0.1$ `NAcc` ($\\Delta$) | $\\alpha = 0.5$ `NAcc` ($\\Delta$) | $\\alpha = 0.7$ `NAcc` ($\\Delta$) |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for k in sorted(kshot_data["results"].keys(), key=int):
        row = kshot_data["results"][k]
        lines.append(
            f"| `{k}` | `{row['0.0']['session_8']['new_acc']:.2f}%` | "
            f"`{row['0.1']['session_8']['new_acc']:.2f}% ({row['0.1']['session_8']['delta_nacc_vs_alpha0']:+.2f})` | "
            f"`{row['0.5']['session_8']['new_acc']:.2f}% ({row['0.5']['session_8']['delta_nacc_vs_alpha0']:+.2f})` | "
            f"`{row['0.7']['session_8']['new_acc']:.2f}% ({row['0.7']['session_8']['delta_nacc_vs_alpha0']:+.2f})` |"
        )

    os.makedirs(os.path.dirname(out_md_path), exist_ok=True)
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    """Parse CLI arguments and generate all Lab 2 figures and Markdown summary.

    Returns:
        None
    """
    parser = argparse.ArgumentParser(
        description="Generate 300-DPI Lab 2 poster figures and consolidated summary.md."
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="poster/results",
        help="Directory containing Lab 2 JSON result files.",
    )
    parser.add_argument(
        "--assets_dir",
        type=str,
        default="poster/assets",
        help="Directory where 300-DPI PNG figures will be saved.",
    )
    args = parser.parse_args()

    configure_plot_style()
    os.makedirs(args.assets_dir, exist_ok=True)

    svhn_data = load_json(os.path.join(args.results_dir, "exp1_ood_svhn.json"))
    extreme_data = load_json(os.path.join(args.results_dir, "exp1_ood_extreme.json"))
    semantic_data = load_json(os.path.join(args.results_dir, "exp1_semantic_split.json"))
    tradeoff_data = load_json(os.path.join(args.results_dir, "exp2_tradeoff_anatomy.json"))
    kshot_data = load_json(os.path.join(args.results_dir, "exp2_kshot_sweep.json"))

    mini_tradeoff_path = os.path.join(args.results_dir, "exp2_tradeoff_anatomy_miniimagenet.json")
    mini_kshot_path = os.path.join(args.results_dir, "exp2_kshot_sweep_miniimagenet.json")
    mini_tradeoff_data = load_json(mini_tradeoff_path) if os.path.exists(mini_tradeoff_path) else None
    mini_kshot_data = load_json(mini_kshot_path) if os.path.exists(mini_kshot_path) else None

    plot_exp1a_ood_spectrum(
        svhn_data=svhn_data,
        extreme_data=extreme_data,
        semantic_data=semantic_data,
        out_path=os.path.join(args.assets_dir, "exp1a_svhn_ood.png"),
    )
    plot_exp1b_semantic_quartiles(
        semantic_data=semantic_data,
        out_path=os.path.join(args.assets_dir, "exp1b_semantic_quartiles.png"),
    )
    plot_exp2a_tradeoff_rw_wr(
        tradeoff_data=tradeoff_data,
        out_path=os.path.join(args.assets_dir, "exp2a_tradeoff_rw_wr.png"),
        mini_tradeoff_data=mini_tradeoff_data,
    )
    plot_exp2b_kshot_crossover(
        kshot_data=kshot_data,
        out_path=os.path.join(args.assets_dir, "exp2b_kshot_crossover.png"),
        mini_kshot_data=mini_kshot_data,
    )

    summary_path = os.path.join(args.results_dir, "summary.md")
    generate_summary_markdown(
        svhn_data=svhn_data,
        extreme_data=extreme_data,
        semantic_data=semantic_data,
        tradeoff_data=tradeoff_data,
        kshot_data=kshot_data,
        out_md_path=summary_path,
    )
    print(f"Successfully generated 4 figures in '{args.assets_dir}/' and '{summary_path}'.")


if __name__ == "__main__":
    main()