"""Vẽ 2 sơ đồ hình học minh họa + biểu đồ/bảng Exp 2C cho Poster A2 (Lab 2).

Output (300 DPI, lưu tại ``poster/assets/``):
    - diagram_ood_distortion.png       : OOD Vector Distortion (Limitation 1, Eq. 5-7).
    - diagram_boundary_encroachment.png: Base-New Boundary Encroachment R->W vs W->R
                                         (Limitation 2) + số liệu thật Exp 2A.
    - exp2c_adaptive_gate.png          : Biểu đồ + bảng Exp 2C (Similarity-Gated alpha_n).

Hai sơ đồ hình học là minh họa 2D (schematic) được tính đúng theo Eq. (5)-(7) của TEEN
(Wang et al., NeurIPS 2023) trên mặt phẳng; các panel số liệu đọc trực tiếp từ
``poster/results/*.json`` (W&B run ID được in lên chú thích).

Chạy:
    python -m src.plot_poster_figures --results_dir poster/results --out_dir poster/assets
"""

import argparse
import json
import os
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Wedge  # noqa: E402

DPI = 300
TAU = 16.0

C_BASE = "#3B6FB6"
C_NEW = "#E07B39"
C_TEEN = "#C0392B"
C_GATE = "#1E8449"
C_GREY = "#7F8C8D"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# ----------------------------------------------------------------------------
# Tiện ích hình học 2D
# ----------------------------------------------------------------------------
def unit(deg: float) -> np.ndarray:
    """Tạo vector đơn vị 2D tại góc ``deg`` (tính bằng độ).

    Args:
        deg (float): Góc cực tính theo đơn vị độ.

    Returns:
        np.ndarray: Vector đơn vị 2D dạng ``[cos(deg), sin(deg)]``.
    """
    r = np.deg2rad(deg)
    return np.array([np.cos(r), np.sin(r)])


def normalize(v: np.ndarray) -> np.ndarray:
    """Chuẩn hóa L2 cho vector 1D.

    Args:
        v (np.ndarray): Vector đầu vào cần chuẩn hóa.

    Returns:
        np.ndarray: Vector đã chia cho chuẩn Euclid ``max(1e-12, ||v||_2)``.
    """
    return v / max(1e-12, np.linalg.norm(v))


def teen_calibrate(
    c_n: np.ndarray, bases: np.ndarray, alpha: float, tau: float = TAU
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hiện thực hóa Eq. (5)-(7) của TEEN trên mặt phẳng 2D.

    Args:
        c_n (np.ndarray): Prototype thô của lớp mới trên mặt phẳng 2D, shape (2,).
        bases (np.ndarray): Ma trận prototypes các lớp cơ sở, shape (B, 2).
        alpha (float): Hệ số cường độ hiệu chuẩn trong đoạn ``[0, 1]``.
        tau (float): Hệ số nhiệt độ phóng đại độ tương đồng Cosine (mặc định: ``TAU``).

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Bộ ``(delta_c, c_bar, weights)`` gồm
            vector hiệu chuẩn ``delta_c`` chưa chuẩn hóa, ``c_bar`` đã chuẩn hóa L2 và
            trọng số Softmax ``weights``.
    """
    c_n = normalize(c_n)
    sims = bases @ c_n * tau
    w = np.exp(sims - sims.max())
    w = w / w.sum()
    delta_c = w @ bases
    c_bar = normalize((1 - alpha) * c_n + alpha * delta_c)
    return delta_c, c_bar, w


def draw_unit_circle(ax: plt.Axes) -> None:
    """Vẽ siêu cầu đơn vị (đường tròn) và dấu tâm hệ trục lên đối tượng Axes.

    Args:
        ax (plt.Axes): Trục Matplotlib dùng để vẽ minh họa 2D.

    Returns:
        None
    """
    ax.add_patch(Circle((0, 0), 1.0, fill=False, ls="--", lw=1.0, color=C_GREY, alpha=0.7))
    ax.plot([0], [0], "k+", ms=8)
    ax.set_aspect("equal")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.axis("off")


def arrow(ax: plt.Axes, v: np.ndarray, color: str, lw: float = 2.2, ls: str = "-",
          start: np.ndarray = None, z: int = 5) -> None:
    """Vẽ mũi tên vector từ ``start`` (mặc định gốc tọa độ) tới ``v``.

    Args:
        ax (plt.Axes): Trục Matplotlib đích.
        v (np.ndarray): Tọa độ điểm đầu mũi tên, shape (2,).
        color (str): Mã màu của mũi tên.
        lw (float): Độ dày nét vẽ (mặc định: 2.2).
        ls (str): Kiểu nét vẽ (mặc định: ``"-"``).
        start (np.ndarray): Điểm xuất phát; nếu ``None`` thì lấy gốc ``(0, 0)``.
        z (int): Thứ tự lớp hiển thị ``zorder`` (mặc định: 5).

    Returns:
        None
    """
    s = np.zeros(2) if start is None else start
    ax.annotate(
        "", xy=v, xytext=s,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=16),
        zorder=z,
    )


def angular_samples(rng: np.random.Generator, center_deg: float, spread_deg: float,
                    n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Sinh mẫu đặc trưng quanh một hướng (góc Gauss + nhiễu bán kính nhẹ).

    Args:
        rng (np.random.Generator): Bộ sinh số ngẫu nhiên NumPy.
        center_deg (float): Góc trung tâm của cụm mẫu (độ).
        spread_deg (float): Độ lệch chuẩn góc (độ).
        n (int): Số điểm mẫu cần sinh.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Bộ ``(pts, ang)`` gồm tọa độ 2D shape (n, 2)
            và mảng góc tương ứng shape (n,).
    """
    ang = rng.normal(center_deg, spread_deg, n)
    rad = rng.uniform(0.82, 1.08, n)
    pts = np.stack([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))], 1) * rad[:, None]
    return pts, ang


# ----------------------------------------------------------------------------
# Sơ đồ 1: OOD Vector Distortion
# ----------------------------------------------------------------------------
def plot_ood_distortion(out_path: str, stats: Dict) -> None:
    """Vẽ Sơ đồ 1: In-distribution vs OOD dưới phép hiệu chuẩn Eq. (5)-(7).

    Args:
        out_path (str): Đường dẫn lưu file ảnh PNG (300 DPI).
        stats (Dict): Từ điển chứa giá trị ``s_max`` thực đo và W&B Run ID để chú thích.

    Returns:
        None
    """
    rng = np.random.default_rng(2026)
    base_angles = np.array([35, 55, 75, 95, 115, 135])
    bases = np.stack([unit(a) for a in base_angles])
    alpha = 0.5
    gamma = 0.78

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))

    panels = [
        ("(a) Same-domain novel class (high overlap)", 2.0, 27.0),
        ("(b) OOD novel class (e.g. SVHN digit)", 285.0, 278.0),
    ]
    for ax, (title, est_deg, true_deg) in zip(axes, panels):
        draw_unit_circle(ax)

        # Base prototypes + cụm mẫu base
        for a in base_angles:
            pts, _ = angular_samples(rng, a, 4.0, 14)
            ax.scatter(pts[:, 0], pts[:, 1], s=7, color=C_BASE, alpha=0.25, lw=0)
            ax.plot(*unit(a), "o", color=C_BASE, ms=8, mec="white", mew=1.2, zorder=6)
        ax.text(*(unit(85) * 1.22), "Base prototypes $\\mathbf{c}_b$\n(frozen Session 0)",
                ha="center", va="center", color=C_BASE, fontsize=10)

        # Phân phối thật của lớp mới
        pts, _ = angular_samples(rng, true_deg, 9.0, 40)
        ax.scatter(pts[:, 0], pts[:, 1], s=10, color=C_NEW, alpha=0.35, lw=0)

        c_n = unit(est_deg)
        delta_c, c_bar, w = teen_calibrate(c_n, bases, alpha)
        s_max = float((bases @ c_n).max())

        arrow(ax, c_n, C_NEW, lw=2.6)
        arrow(ax, delta_c, C_GREY, lw=1.8, ls="--")
        arrow(ax, c_bar, C_TEEN, lw=2.6)

        ax.text(*(c_n * 1.17), "$\\mathbf{c}_n$ (5-shot)", color=C_NEW, ha="center",
                va="center", fontsize=11, fontweight="bold")
        ax.text(*(delta_c * 0.45 + np.array([-0.04, 0.1])),
                f"$\\Delta\\mathbf{{c}}_n=\\sum_b w_{{b,n}}\\mathbf{{c}}_b$\n"
                f"$\\|\\Delta\\mathbf{{c}}_n\\|={np.linalg.norm(delta_c):.2f}$",
                color=C_GREY, fontsize=9.5, ha="right", va="bottom")
        ax.text(*(c_bar * 1.2), "$\\bar{\\mathbf{c}}_n$ (TEEN)", color=C_TEEN,
                ha="center", va="center", fontsize=11, fontweight="bold")

        # Góc lệch so với tâm thật của lớp mới
        err_before = abs(((est_deg - true_deg) + 180) % 360 - 180)
        bar_deg = np.rad2deg(np.arctan2(c_bar[1], c_bar[0]))
        err_after = abs(((bar_deg - true_deg) + 180) % 360 - 180)

        ax.set_title(title, loc="left")
        txt = (f"$s_n^{{\\max}}$ (2D toy) = {s_max:+.2f},  $\\sum_b w_{{b,n}} = 1$\n"
               f"angle to true class centre:  {err_before:.0f}°  →  {err_after:.0f}° "
               f"(α = {alpha})")
        ax.text(0.0, -1.38, txt, ha="center", va="bottom", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.35", fc="#FBFCFC", ec=C_GREY, lw=0.8))

        if est_deg > 180:  # panel OOD: thêm cổng thích nghi
            ax.annotate(
                "Softmax still forces\nweights onto base anchors\n→ $\\bar{\\mathbf{c}}_n$ "
                "dragged off\nthe digit cluster",
                xy=c_bar * 0.75, xytext=(-1.42, -0.55), fontsize=9.5, color=C_TEEN,
                arrowprops=dict(arrowstyle="->", color=C_TEEN, lw=1.2),
            )
            ax.text(0.62, -0.62,
                    f"Adaptive gate (Exp 2C):\n$s_n^{{\\max}}<\\gamma={gamma}$ ⇒ $\\alpha_n=0$\n"
                    f"⇒ keep $\\mathbf{{c}}_n$",
                    color=C_GATE, fontsize=9.5, ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#EAF7EE", ec=C_GATE, lw=1.0))
        else:
            ax.annotate("Shrinkage toward a semantically\nrelated anchor corrects\nnoisy 5-shot estimate",
                        xy=c_bar * 0.6, xytext=(-0.2, -0.75), fontsize=9.5, color=C_GATE,
                        arrowprops=dict(arrowstyle="->", color=C_GATE, lw=1.2))

    # Chú giải chung
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=C_BASE, label="Base prototype / samples"),
        plt.Line2D([], [], marker="o", ls="", color=C_NEW, alpha=0.6, label="True novel-class samples"),
        plt.Line2D([], [], color=C_NEW, lw=2.6, label="Raw 5-shot prototype $\\mathbf{c}_n$"),
        plt.Line2D([], [], color=C_GREY, lw=1.8, ls="--", label="Base prior $\\Delta\\mathbf{c}_n$ (Eq. 6–7)"),
        plt.Line2D([], [], color=C_TEEN, lw=2.6, label="Calibrated $\\bar{\\mathbf{c}}_n$ (L2-normalised)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(
        "Limitation 1 — OOD Vector Distortion: Softmax sum-to-one forcing (Eq. 6) + L2 "
        "re-normalisation", fontsize=14, fontweight="bold", y=0.995)
    fig.text(
        0.5, 0.045,
        "Schematic 2D illustration computed with TEEN Eq. (5)–(7), τ = 16. Measured "
        f"(ResNet-20, 64-d): mean $s_n^{{\\max}}$ CIFAR-100 novel = {stats['cifar_smax']:.2f}, "
        f"SVHN = {stats['svhn_smax']:.2f}, FashionMNIST = {stats['fmnist_smax']:.2f} "
        f"(W&B {stats['run_1a']}, {stats['run_1x']}).",
        ha="center", fontsize=9, color="#444444", style="italic")
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Sơ đồ 2: Base–New Boundary Encroachment
# ----------------------------------------------------------------------------
def plot_boundary_encroachment(out_path: str, anatomy: Dict) -> None:
    """Vẽ Sơ đồ 2: Dịch chuyển biên quyết định Cosine kết hợp số liệu thật Exp 2A.

    Args:
        out_path (str): Đường dẫn lưu file ảnh PNG (300 DPI).
        anatomy (Dict): Dữ liệu JSON đọc từ ``exp2_tradeoff_anatomy.json``.

    Returns:
        None
    """
    rng = np.random.default_rng(7)
    base_deg, est_deg, true_deg = 60.0, 125.0, 100.0
    alpha = 0.5

    c_b = unit(base_deg)
    c_n = unit(est_deg)
    _, c_bar, _ = teen_calibrate(c_n, c_b[None, :], alpha)
    bar_deg = float(np.rad2deg(np.arctan2(c_bar[1], c_bar[0])))
    bound_old = (base_deg + est_deg) / 2
    bound_new = (base_deg + bar_deg) / 2

    base_pts, base_ang = angular_samples(rng, base_deg, 13.0, 160)
    new_pts, new_ang = angular_samples(rng, true_deg, 15.0, 90)

    def pred_is_base(ang: np.ndarray, boundary: float) -> np.ndarray:
        """Kiểm tra góc mẫu có nằm về phía lớp Base so với biên hay không.

        Args:
            ang (np.ndarray): Mảng góc cực của các điểm mẫu (độ).
            boundary (float): Góc biên phân tách giữa lớp Base và lớp mới (độ).

        Returns:
            np.ndarray: Mặt nạ boolean cho biết mẫu được dự đoán là Base.
        """
        return ang < boundary

    base_before = pred_is_base(base_ang, bound_old)
    base_after = pred_is_base(base_ang, bound_new)
    new_before = ~pred_is_base(new_ang, bound_old)
    new_after = ~pred_is_base(new_ang, bound_new)
    base_rw = base_before & ~base_after
    new_wr = ~new_before & new_after

    fig = plt.figure(figsize=(14, 6.4))
    ax = fig.add_axes([0.0, 0.08, 0.52, 0.84])
    ax2 = fig.add_axes([0.60, 0.17, 0.37, 0.70])

    # --- Panel (a): hình học ---
    ax.set_aspect("equal")
    ax.set_xlim(-1.25, 1.35)
    ax.set_ylim(-0.25, 1.4)
    ax.axis("off")
    th = np.linspace(0, np.pi, 300)
    ax.plot(np.cos(th), np.sin(th), "--", color=C_GREY, lw=1, alpha=0.6)
    ax.plot([-1.2, 1.2], [0, 0], color=C_GREY, lw=0.6, alpha=0.5)

    ax.add_patch(Wedge((0, 0), 1.25, bound_new, bound_old, color="#F5B7B1", alpha=0.45, lw=0))
    ax.text(*(unit((bound_new + bound_old) / 2) * 1.32), "encroached\nwedge",
            ha="center", va="center", fontsize=9.5, color=C_TEEN)

    for deg, ls, col, lab in [
        (bound_old, ":", C_GREY, "boundary (α = 0)"),
        (bound_new, "-", C_TEEN, f"boundary (α = {alpha})"),
    ]:
        ax.plot([0, 1.25 * np.cos(np.deg2rad(deg))], [0, 1.25 * np.sin(np.deg2rad(deg))],
                ls=ls, color=col, lw=2)
    ax.text(*(unit(bound_old) * 1.27 + np.array([-0.12, 0.02])), "old\nbisector",
            color=C_GREY, fontsize=9, ha="center")

    ok_b = ~base_rw
    ax.scatter(base_pts[ok_b, 0], base_pts[ok_b, 1], s=12, color=C_BASE, alpha=0.35, lw=0)
    ax.scatter(base_pts[base_rw, 0], base_pts[base_rw, 1], s=46, marker="X", color=C_TEEN,
               lw=0.4, ec="white", zorder=7, label=f"Base R→W ({base_rw.sum()} pts)")
    ok_n = ~new_wr
    ax.scatter(new_pts[ok_n, 0], new_pts[ok_n, 1], s=14, color=C_NEW, alpha=0.4, lw=0)
    ax.scatter(new_pts[new_wr, 0], new_pts[new_wr, 1], s=50, marker="*", color=C_GATE,
               zorder=7, label=f"Novel W→R ({new_wr.sum()} pts)")

    arrow(ax, c_b, C_BASE, lw=2.6)
    arrow(ax, c_n, C_NEW, lw=2.6)
    arrow(ax, c_bar, C_TEEN, lw=2.6)
    ax.text(*(c_b * 1.13), "$\\mathbf{c}_{b^*}$ (most similar base)", color=C_BASE,
            fontsize=10.5, fontweight="bold", ha="left")
    ax.text(*(c_n * 1.1 + np.array([-0.03, 0])), "$\\mathbf{c}_n$ (5-shot)", color=C_NEW,
            fontsize=12, fontweight="bold", ha="right")
    ax.text(*(c_bar * 1.1 + np.array([-0.04, 0.0])), "$\\bar{\\mathbf{c}}_n$", color=C_TEEN,
            fontsize=12, fontweight="bold", ha="right")
    ax.legend(loc="upper left", fontsize=9.5, frameon=False, bbox_to_anchor=(0.0, 1.0))
    ax.set_title("(a) Eq. (7) pulls $\\mathbf{c}_n$ toward $\\mathbf{c}_{b^*}$ → cosine "
                 "bisector rotates into the base cluster", loc="left", fontsize=12)
    ax.text(0.05, -0.12, "Schematic 2D toy (cosine classifier = nearest angle). "
            "Points inside the wedge flip their prediction.", fontsize=8.8,
            color="#444444", style="italic", ha="center")

    # --- Panel (b): số liệu thật Exp 2A ---
    res = anatomy["results"]
    alphas = sorted(float(a) for a in res.keys())
    s8 = [res[str(a)]["session_8"] for a in alphas]
    base_rw_pct = [d["base_rw_pct"] for d in s8]
    new_wr_pct = [d["new_wr_pct"] for d in s8]
    fnr = [d["fnr"] for d in s8]

    ax2.plot(alphas, base_rw_pct, "-o", color=C_TEEN, lw=2.2, label="Base R→W (% of base test)")
    ax2.plot(alphas, new_wr_pct, "-s", color=C_GATE, lw=2.2, label="Novel W→R (% of novel test)")
    ax2.set_xlabel("calibration strength α")
    ax2.set_ylabel("prediction flips vs. α = 0  (%)")
    ax2.grid(alpha=0.3)
    ax3 = ax2.twinx()
    ax3.plot(alphas, fnr, "--", color=C_BASE, lw=1.8, label="FNR (base → new, %)")
    ax3.set_ylabel("FNR (%)", color=C_BASE)
    ax3.tick_params(axis="y", colors=C_BASE)
    ax3.spines["right"].set_visible(True)

    i5 = alphas.index(0.5)
    n_base, n_new = 6000, 4000  # CIFAR-100 S8 test: 60x100 base, 40x100 novel
    net_base = (s8[i5]["base_acc"] - s8[0]["base_acc"]) / 100 * n_base
    net_new = (s8[i5]["new_acc"] - s8[0]["new_acc"]) / 100 * n_new
    net_avg = s8[i5]["avg_acc"] - s8[0]["avg_acc"]
    ax2.annotate(f"α=0.5 (net images): {net_base:+.0f} base vs {net_new:+.0f} novel\n"
                 f"⇒ AvgAcc {net_avg:+.2f} pp",
                 xy=(0.5, base_rw_pct[i5]), xytext=(0.42, 0.6), fontsize=9.5,
                 arrowprops=dict(arrowstyle="->", lw=1.1))
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9, frameon=False)
    ax2.set_title("(b) Measured on CIFAR-100, Session 8 (Exp 2A)", loc="left", fontsize=12)
    run_id = anatomy["metadata"].get("wandb_run_id", "n/a")
    ax2.text(0.0, -0.2, f"W&B run: {run_id} · seed 2026 · τ = 16 · FNR "
             f"{fnr[0]:.1f}% → {fnr[-1]:.1f}% (α 0 → 0.9)",
             transform=ax2.transAxes, fontsize=9, color="#444444", style="italic")

    fig.suptitle("Limitation 2 — Base–New Boundary Encroachment: novel gains (W→R) are "
                 "paid for by base losses (R→W)", fontsize=14, fontweight="bold", y=0.99)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Biểu đồ Exp 2C (2x2: kết quả thực nghiệm (a,b) + đường cong gating & decay (c,d))
# ----------------------------------------------------------------------------
def plot_exp2c(out_path: str, data: Dict) -> None:
    """Vẽ biểu đồ 2x2 cho Exp 2C: (a,b) kết quả thực nghiệm & (c,d) đường cong rule.

    Args:
        out_path (str): Đường dẫn lưu file ảnh PNG (300 DPI).
        data (Dict): Dữ liệu JSON đọc từ ``exp2_adaptive_gate.json``.

    Returns:
        None
    """
    meta = data["metadata"]
    cifar = data["results"]["cifar100"]
    svhn = data["results"]["svhn_ood"]
    ks = sorted(cifar.keys(), key=int)
    gamma = float(meta["gamma"])
    cmp_methods = ["fixed_0.1", "fixed_0.5", "adaptive_gate"]
    labels = {
        "uncalibrated": r"$\alpha=0$ (NCM)",
        "fixed_0.1": r"TEEN $\alpha=0.1$",
        "fixed_0.5": r"TEEN $\alpha=0.5$",
        "fixed_0.7": r"TEEN $\alpha=0.7$",
        "adaptive_gate": r"Adaptive $\alpha_n$",
    }
    colors = {
        "uncalibrated": C_GREY,
        "fixed_0.1": "#F0B27A",
        "fixed_0.5": C_TEEN,
        "fixed_0.7": "#922B21",
        "adaptive_gate": C_GATE,
    }

    fig = plt.figure(figsize=(11.2, 6.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.52, wspace=0.28)

    # (a) ΔAvgAcc vs α=0 trên CIFAR-100
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(ks))
    width = 0.26
    for j, m in enumerate(cmp_methods):
        vals = [cifar[k][m]["session_8"]["delta_avg_vs_alpha0"] for k in ks]
        bars = ax.bar(x + (j - 1) * width, vals, width, color=colors[m], label=labels[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.04 if v >= 0 else -0.04),
                    f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, [f"$K={k}$" for k in ks], fontsize=10)
    ax.set_ylabel(r"$\Delta\mathrm{AvgAcc}$ vs. $\alpha=0$ (pp)", fontsize=9.5)
    ax.set_title("(a) CIFAR-100 S8: AvgAcc shift", loc="left", fontsize=11)
    ax.legend(fontsize=8.3, frameon=False, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(-1.25, 0.48)

    # (b) mean α_n tự co lại theo K và theo OOD
    ax = fig.add_subplot(gs[0, 1])
    groups = [f"CIFAR\n$K={k}$" for k in ks] + ["SVHN\nOOD ($K=5$)"]
    alpha_vals = [cifar[k]["adaptive_gate"]["session_8"]["mean_alpha_n"] for k in ks]
    alpha_vals.append(svhn["adaptive_gate"]["mean_alpha_n"])
    smax_vals = [cifar[k]["adaptive_gate"]["session_8"]["mean_s_max"] for k in ks]
    smax_vals.append(svhn["adaptive_gate"]["mean_s_max"])
    bar_cols = [C_GATE] * len(ks) + ["#7DCEA0"]
    bars = ax.bar(np.arange(len(groups)), alpha_vals, color=bar_cols, width=0.58)
    for b, v, s in zip(bars, alpha_vals, smax_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008,
                f"{v:.3f}\n" + r"($\bar{s}$=" + f"{s:.2f})",
                ha="center", va="bottom", fontsize=8.3)
    ax.axhline(meta["alpha0"], color=C_TEEN, ls="--", lw=1.4)
    ax.text(len(groups) - 0.5, meta["alpha0"] - 0.015,
            rf"$\alpha_0 = {meta['alpha0']}$ (cap)",
            color=C_TEEN, ha="right", va="top", fontsize=9.2)
    ax.axhline(0.1, color="#F0B27A", ls=":", lw=1.5)
    ax.text(len(groups) - 0.5, 0.18, r"TEEN default $\alpha=0.1$", color="#B9770E",
            ha="right", va="bottom", fontsize=8.6)
    ax.set_xticks(np.arange(len(groups)), groups, fontsize=8.8)
    ax.set_ylabel(r"mean $\alpha_n$ (per class)", fontsize=9.5)
    ax.set_ylim(0, 0.58)
    ax.set_title(r"(b) Measured $\alpha_n$ shrinks automatically", loc="left", fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    # (c) Mini Gating Curve: ngưỡng tương đồng cosine γ = 0.78
    ax = fig.add_subplot(gs[1, 0])
    s_grid = np.linspace(0.60, 1.00, 300)
    gate_y = np.clip((s_grid - gamma) / (1.0 - gamma), 0.0, 1.0)
    ax.axvspan(0.60, gamma, color="#FADBD8", alpha=0.45, label="Gate = 0 (OOD cut-off)")
    ax.axvspan(gamma, 1.00, color="#D5F5E3", alpha=0.40, label="Active calibration")
    ax.plot(s_grid, gate_y, color=C_GATE, lw=2.5, zorder=4)
    ax.axvline(gamma, color=C_TEEN, ls="--", lw=1.5, zorder=3)
    ax.text(gamma - 0.008, 0.88, rf"$\gamma = {gamma:.2f}$", color=C_TEEN,
            ha="right", va="top", fontsize=9.5, fontweight="bold")
    # Đánh dấu các mốc mean s_max thực đo
    ax.scatter([0.699, 0.721, 0.762], [0.0, 0.0, 0.0], color=C_TEEN, s=36, zorder=5)
    ax.annotate("FMNIST\n(0.70)", xy=(0.699, 0.02), xytext=(0.625, 0.30),
                fontsize=7.8, color="#922B21", ha="center",
                arrowprops=dict(arrowstyle="->", color="#922B21", lw=0.9))
    ax.annotate("MNIST\n(0.72)", xy=(0.721, 0.02), xytext=(0.695, 0.55),
                fontsize=7.8, color="#922B21", ha="center",
                arrowprops=dict(arrowstyle="->", color="#922B21", lw=0.9))
    ax.annotate("SVHN\n(0.76)", xy=(0.762, 0.02), xytext=(0.742, 0.28),
                fontsize=7.8, color="#922B21", ha="center",
                arrowprops=dict(arrowstyle="->", color="#922B21", lw=0.9))
    # Đánh dấu vùng CIFAR-100 (Q4 = 0.884)
    q4_s = 0.884
    q4_g = (q4_s - gamma) / (1.0 - gamma)
    ax.scatter([q4_s], [q4_g], color=C_GATE, s=42, zorder=5)
    ax.annotate("CIFAR Q4\n(0.88)", xy=(q4_s, q4_g), xytext=(0.91, 0.22),
                fontsize=8, color="#145A32", ha="center",
                arrowprops=dict(arrowstyle="->", color="#145A32", lw=0.9))
    ax.set_xlim(0.60, 1.00)
    ax.set_ylim(-0.08, 1.10)
    ax.set_xlabel(r"Max cosine similarity $s_n^{\max} = \max_b \cos(\mathbf{c}_n, \mathbf{c}_b)$", fontsize=9)
    ax.set_ylabel(r"Gate $g(s_n^{\max})$", fontsize=9.5)
    ax.set_title(r"(c) Cosine-Similarity Gate (threshold $\gamma=0.78$)", loc="left", fontsize=11)
    ax.grid(alpha=0.25)

    # (d) Mini Decay Curve: suy giảm theo 1 / sqrt(K)
    ax = fig.add_subplot(gs[1, 1])
    k_grid = np.linspace(1.0, 52.0, 300)
    decay_y = np.minimum(1.0, np.sqrt(5.0 / k_grid))
    ax.plot(k_grid, decay_y, color=C_BASE, lw=2.5, zorder=4)
    ax.fill_between(k_grid, decay_y, 0, color=C_BASE, alpha=0.10)
    ax.axvline(5.0, color=C_GREY, ls=":", lw=1.2)
    k_pts = [5, 20, 50]
    y_pts = [min(1.0, np.sqrt(5.0 / k)) for k in k_pts]
    ax.scatter(k_pts, y_pts, color=C_BASE, s=45, zorder=5)
    offsets = [(4, -0.06), (3, 0.14), (-9, 0.14)]
    for kp, yp, (dx, dy) in zip(k_pts, y_pts, offsets):
        ax.annotate(f"$K={kp}$\n({yp:.2f}×)", xy=(kp, yp), xytext=(kp + dx, yp + dy),
                    fontsize=8.3, color="#1B4F72", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.9))
    ax.text(39, 0.92, r"$\min\!\left(1,\,\sqrt{5/K}\right)$" + "\n" + r"(variance $\propto 1/K$)",
            fontsize=8.8, color="#1B4F72", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="#EBF5FB", ec=C_BASE, lw=0.8))
    ax.set_xlim(0, 54)
    ax.set_ylim(0.0, 1.15)
    ax.set_xlabel(r"Support shots per novel class $K$", fontsize=9)
    ax.set_ylabel(r"Shot decay factor", fontsize=9.5)
    ax.set_title(r"(d) Inverse-$\sqrt{K}$ Shot-Decay Curve", loc="left", fontsize=11)
    ax.grid(alpha=0.25)

    fig.suptitle(
        r"Exp 2C Rule: $\alpha_n = \alpha_0 \cdot \mathrm{clip}\!\left(\frac{s_n^{\max}-\gamma}{1-\gamma}, 0, 1\right)$"
        r" [Gate (c)]  $\cdot\; \min\!\left(1, \sqrt{\frac{5}{K}}\right)$ [Decay (d)]",
        fontsize=11.8, fontweight="bold", y=0.995)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_json(path: str) -> Dict:
    """Đọc và giải mã file JSON mã hóa UTF-8.

    Args:
        path (str): Đường dẫn tới file JSON cần đọc.

    Returns:
        Dict: Từ điển dữ liệu đã được parse từ file JSON.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main(args: argparse.Namespace) -> None:
    """Sinh 3 hình minh họa và biểu đồ Exp 2C cho Poster từ ``poster/results``.

    Args:
        args (argparse.Namespace): Các tham số cấu hình dòng lệnh (``results_dir``,
            ``out_dir``).

    Returns:
        None
    """
    os.makedirs(args.out_dir, exist_ok=True)
    rd = args.results_dir

    adaptive = load_json(os.path.join(rd, "exp2_adaptive_gate.json"))
    anatomy = load_json(os.path.join(rd, "exp2_tradeoff_anatomy.json"))
    semantic = load_json(os.path.join(rd, "exp1_semantic_split.json"))
    svhn = load_json(os.path.join(rd, "exp1_ood_svhn.json"))
    extreme = load_json(os.path.join(rd, "exp1_ood_extreme.json"))

    per_cls = semantic["results"]["0.0"]["per_novel_class"]
    stats = {
        "cifar_smax": float(np.mean([c["s_max"] for c in per_cls])),
        "svhn_smax": float(svhn["results"]["0.0"]["mean_s_max"]),
        "fmnist_smax": float(extreme["FashionMNIST"]["0.0"]["mean_s_max"]),
        "run_1a": svhn["metadata"]["wandb_run_id"],
        "run_1x": extreme["metadata"]["wandb_run_id"],
    }

    outputs = {
        "diagram_ood_distortion.png": lambda p: plot_ood_distortion(p, stats),
        "diagram_boundary_encroachment.png": lambda p: plot_boundary_encroachment(p, anatomy),
        "exp2c_adaptive_gate.png": lambda p: plot_exp2c(p, adaptive),
    }
    for name, fn in outputs.items():
        path = os.path.join(args.out_dir, name)
        fn(path)
        print(f"Saved: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Poster figures: diagrams + Exp 2C")
    parser.add_argument("--results_dir", type=str, default="poster/results")
    parser.add_argument("--out_dir", type=str, default="poster/assets")
    main(parser.parse_args())
