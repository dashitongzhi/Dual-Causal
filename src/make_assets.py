"""Generate all 8 publication-grade vector PDF figures and 6 LaTeX tables for Paper 8 strictly from JSON results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np


# Okabe-Ito colorblind-safe publication palette
METHOD_ORDER = [
    "Dual-Causal",
    "Dual-Causal-Transfer",
    "scGPT-Adapter-Active",
    "CPA-Active",
    "GEARS-Active",
    "DCD-FG",
    "Greedy-Exploit",
    "Pure-EIG",
    "Random",
]

METHOD_LABELS = {
    "Dual-Causal": "Dual-Causal (Ours)",
    "Dual-Causal-Transfer": "Dual-Causal-Transfer",
    "scGPT-Adapter-Active": "scGPT-Adapter",
    "CPA-Active": "CPA-Active",
    "GEARS-Active": "GEARS-Active",
    "DCD-FG": "DCD-FG",
    "Greedy-Exploit": "Greedy-Exploit",
    "Pure-EIG": "Pure-EIG",
    "Random": "Random",
}

METHOD_SHORT = {
    "Dual-Causal": "Dual-Causal",
    "scGPT-Adapter-Active": "scGPT",
    "CPA-Active": "CPA",
    "GEARS-Active": "GEARS",
    "DCD-FG": "DCD-FG",
    "Greedy-Exploit": "Greedy",
    "Pure-EIG": "Pure-EIG",
    "Random": "Random",
}

METHOD_COLORS = {
    "Dual-Causal": "#D55E00",          # vermilion
    "Dual-Causal-Transfer": "#8B2500", # deep rust
    "scGPT-Adapter-Active": "#0072B2", # blue
    "CPA-Active": "#009E73",           # bluish green
    "GEARS-Active": "#CC79A7",         # reddish purple
    "DCD-FG": "#E69F00",               # amber-orange
    "Greedy-Exploit": "#56B4E9",       # sky blue
    "Pure-EIG": "#6C757D",             # slate gray
    "Random": "#ADB5BD",               # light gray
}

METHOD_STYLES = {
    "Dual-Causal": ("-", "o", 2.15),
    "Dual-Causal-Transfer": ("--", "s", 1.80),
    "scGPT-Adapter-Active": ("-", "^", 1.35),
    "CPA-Active": ("-.", "v", 1.35),
    "GEARS-Active": (":", "D", 1.35),
    "DCD-FG": ("--", "P", 1.30),
    "Greedy-Exploit": ("-.", "X", 1.25),
    "Pure-EIG": (":", "*", 1.25),
    "Random": (":", ".", 1.15),
}

ABL_ORDER = [
    "Dual-Causal",
    "Abl-FixedLambda",
    "Abl-NoSubmodular",
    "Abl-DAGOnly",
    "Abl-NoCyclic",
    "Abl-NoEIG",
]

ABL_LABELS = {
    "Dual-Causal": "Full Dual-Causal",
    "Abl-FixedLambda": r"Fixed $\lambda_t$",
    "Abl-NoSubmodular": "No Submod.",
    "Abl-DAGOnly": r"DAG-Only ($M_{\mathrm{tril}}$)",
    "Abl-NoCyclic": r"No Cyclic ($W=0$)",
    "Abl-NoEIG": r"No EIG ($I=0$)",
}

ABL_COLORS = {
    "Dual-Causal": "#D55E00",
    "Abl-FixedLambda": "#0072B2",
    "Abl-NoSubmodular": "#009E73",
    "Abl-DAGOnly": "#E69F00",
    "Abl-NoCyclic": "#56B4E9",
    "Abl-NoEIG": "#CC79A7",
}


def _configure_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.8,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#222222",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#CBD5E0",
        "grid.linestyle": "--",
        "grid.alpha": 0.45,
        "grid.linewidth": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.025,
    })


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _sig_stars(q: float) -> str:
    if q < 0.001:
        return r"$^{***}$"
    if q < 0.01:
        return r"$^{**}$"
    if q < 0.05:
        return r"$^{*}$"
    return ""


def _plain_stars(q: float) -> str:
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return ""


# ==============================================================================
# Figure 1: Closed-Loop Dual-Causal Systems & Network-Motif Architecture
# ==============================================================================
def make_fig1_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.16, 2.95))
    ax.set_xlim(0.0, 11.55)
    ax.set_ylim(0.05, 4.94)
    ax.axis("off")
    ax.grid(False)

    def box(x: float, y: float, w: float, h: float, title: str, fc: str, ec: str, title_c: str = "#111111", tf: float = 6.2) -> None:
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.11",
            facecolor=fc, edgecolor=ec, linewidth=1.25, zorder=2,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2, y + h - 0.10, title, ha="center", va="top",
            fontsize=tf, fontweight="bold", color=title_c, zorder=3,
        )

    def arrow(
        x1: float, y1: float, x2: float, y2: float, label: str = "",
        rad: float = 0.0, color: str = "#2D3748", lx: float | None = None,
        ly: float | None = None, fs: float = 5.4, ls: str = "-",
    ) -> None:
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.5,head_width=2.7",
            linewidth=1.15, linestyle=ls, color=color, zorder=4,
        )
        ax.add_patch(arr)
        if label:
            tx = lx if lx is not None else 0.5 * (x1 + x2)
            ty = ly if ly is not None else 0.5 * (y1 + y2)
            ax.text(
                tx, ty, label, ha="center", va="center", fontsize=fs, color=color,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="#CBD5E0", lw=0.45, alpha=0.96),
                zorder=6,
            )

    # Top row main pipeline (y: 1.88 -> 3.92) with generous inter-block channels
    # Block 1: x=0.12..2.32 (w=2.20)
    box(0.12, 1.88, 2.20, 2.02, "1. Zero-Leakage Prior", "#EEF4FB", "#2B6CB0", title_c="#1A365D", tf=6.1)
    rng = np.random.default_rng(7)
    mat = rng.uniform(0.22, 0.95, size=(4, 5))
    for r_i in range(4):
        for c_i in range(5):
            col = "#2B6CB0" if c_i < 3 else "#4299E1"
            ax.add_patch(FancyBboxPatch(
                (0.46 + c_i * 0.31, 2.94 + r_i * 0.145), 0.24, 0.10,
                boxstyle="round,pad=0.01", facecolor=col, alpha=float(mat[r_i, c_i]), edgecolor="none", zorder=3,
            ))
    ax.text(
        1.22, 2.34,
        "Enrichr 32-D SVD + deg\n"
        + r"$+$ 2-scale QR-orth. RFF $\psi(\phi)$" + "\n"
        + r"$\phi_i \in \mathbb{R}^{56}$ (strictly zero $Y$ leak)",
        ha="center", va="center", fontsize=5.2, color="#1A202C", linespacing=1.30, zorder=3,
    )

    # Block 2: x=2.82..5.54 (w=2.72)
    box(2.82, 1.88, 2.72, 2.02, "2. Cyclic SCM & Sylvester MAP", "#FFF5EB", "#D55E00", title_c="#7B341E", tf=6.1)
    nodes = [(3.32, 3.36), (3.98, 3.40), (3.98, 2.90), (3.32, 2.90)]
    for nx, ny in nodes:
        ax.add_patch(Circle((nx, ny), 0.105, facecolor="#FBD38D", edgecolor="#D55E00", lw=1.0, zorder=4))
    for (x1, y1), (x2, y2), rad in [
        ((3.43, 3.38), (3.87, 3.40), 0.18),
        ((3.98, 3.29), (3.98, 3.01), 0.0),
        ((3.87, 2.90), (3.43, 2.90), 0.0),
        ((3.32, 3.01), (3.32, 3.25), 0.0),
        ((3.87, 3.33), (3.43, 3.30), 0.22),
    ]:
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.85, color="#9C4221", zorder=5,
        ))
    ax.add_patch(Circle((4.90, 3.15), 0.37, facecolor="#FFFFFF", edgecolor="#C05621", ls="--", lw=0.90, zorder=3))
    ax.add_patch(Circle((4.90, 3.15), 0.29, facecolor="#FEEBC8", edgecolor="#D55E00", lw=0.90, zorder=3))
    ax.text(4.90, 3.15, r"$\rho\leq.72$", ha="center", va="center", fontsize=4.5, fontweight="bold", color="#7B341E", zorder=4)
    ax.text(
        4.18, 2.31,
        "4-fold 2SLS + LOO-GCV + EB:\n"
        + r"$\Theta_t = (I_d-W_t)^{-1}\tilde{B}_t,\ V_t^{-1}$",
        ha="center", va="center", fontsize=5.2, color="#1A202C", linespacing=1.32, zorder=3,
    )

    # Block 3: x=6.04..8.76 (w=2.72)
    box(6.04, 1.88, 2.72, 2.02, "3. Submodular Dual Control", "#EDF7F2", "#009E73", title_c="#004D38", tf=6.1)
    ax.add_patch(Ellipse((6.88, 3.16), 0.74, 0.34, angle=23, facecolor="#C6F6D5", edgecolor="#009E73", lw=1.0, zorder=3))
    ax.add_patch(FancyArrowPatch(
        (6.52, 2.99), (7.31, 3.34), arrowstyle="-|>,head_length=3.5,head_width=2.2", lw=1.1, color="#00664B", zorder=4,
    ))
    ax.text(7.39, 3.37, r"$y^\star$", fontsize=5.8, color="#00664B", fontweight="bold", zorder=4)
    for bi, h_b in enumerate((0.42, 0.33, 0.26, 0.19)):
        ax.add_patch(FancyBboxPatch(
            (7.72 + bi * 0.19, 2.90), 0.125, h_b, boxstyle="round,pad=0.01",
            facecolor="#009E73", alpha=0.86 - 0.14 * bi, edgecolor="none", zorder=3,
        ))
    ax.text(
        7.40, 2.46,
        r"$S_t = \arg\max_{|S|=B}\,[U_{\mathrm{ctrl}}(S;y^\star)+\lambda_t I_t(S)]$",
        ha="center", va="center", fontsize=5.15, color="#1A202C", zorder=3,
    )
    ax.text(
        7.40, 2.13,
        r"Rank-1 Woodbury $(1-1/e)$ & decay $\lambda_t$",
        ha="center", va="center", fontsize=5.15, color="#1A202C", zorder=3,
    )

    # Block 4: x=9.24..11.43 (w=2.19 -> clean padding around title)
    box(9.24, 1.88, 2.19, 2.02, "4. Perturb-seq Oracle", "#F9EEF7", "#9B2C7B", title_c="#521B41", tf=6.0)
    for r_i in range(3):
        for c_i in range(4):
            hit = (r_i, c_i) in ((0, 2), (1, 1), (2, 3))
            ax.add_patch(Circle(
                (9.81 + c_i * 0.35, 2.94 + r_i * 0.24), 0.075,
                facecolor="#9B2C7B" if hit else "#E9D8FD", edgecolor="#702459", lw=0.6, zorder=3,
            ))
    ax.text(
        10.33, 2.31,
        "Assay batch " + r"$S_t\ (|S_t|=B)$" + "\n" + r"Readout $y_i \in \mathbb{R}^{256}$ ($3.05\mathrm{M}$ cells)",
        ha="center", va="center", fontsize=5.1, color="#1A202C", linespacing=1.32, zorder=3,
    )

    # Bottom row boxes (y: 0.15 -> 1.38) with guaranteed horizontal padding
    box(0.85, 0.15, 4.42, 1.22, "Gene-Aligned Cross-Lineage EB Transfer", "#F7FAFC", "#4A5568", title_c="#1A202C", tf=5.8)
    ax.text(
        3.06, 0.62,
        r"Aligned $(\Theta_{\mathrm{src}}, V_{\mathrm{src}})$, gain $\hat{\beta}_{\mathrm{tr}}$, decay $\kappa_t = O(t^{-2})$" + "\n"
        + r"Error bounded by shared-gene rewiring $\Delta_{\mathrm{rew}}$",
        ha="center", va="center", fontsize=5.0, color="#2D3748", linespacing=1.32, zorder=3,
    )

    box(5.65, 0.15, 5.78, 1.22, "Closed-Loop Guarantees (Prop. 1 & Theorems 1-4)", "#FDFBE8", "#B7791F", title_c="#744210", tf=5.8)
    ax.text(
        8.54, 0.62,
        r"P1 & T1: Confounding-safe 2SLS & $O(t^{-1/2})$  |  T2: $(1-1/e)$ $O(BNr)$" + "\n"
        + r"T3: $\tilde{O}(\sqrt{T})$ no-replacement regret  |  T4: Rewiring-bounded transfer",
        ha="center", va="center", fontsize=4.9, color="#744210", linespacing=1.32, zorder=3,
    )

    # Connectors inside wide channels
    arrow(2.36, 2.89, 2.78, 2.89, r"$\Phi$", lx=2.57, ly=3.22, fs=5.1)
    arrow(5.58, 2.89, 6.00, 2.89, r"$\Theta_t, V_t^{-1}$", lx=5.79, ly=3.24, fs=4.9)
    arrow(8.80, 2.89, 9.20, 2.89, r"$S_t$", lx=9.00, ly=3.22, fs=5.1)
    arrow(4.18, 1.42, 4.18, 1.84, r"$B_0^{\mathrm{eff}}, V_0^{\mathrm{eff}}$", lx=3.45, ly=1.63, fs=5.0)

    # Top closed-loop feedback path
    ax.plot([10.33, 10.33, 4.18], [3.95, 4.46, 4.46], linestyle="--", linewidth=1.25, color="#9B2C7B", zorder=4)
    arrow(4.18, 4.46, 4.18, 3.94, ls="--", color="#9B2C7B")
    ax.text(
        7.25, 4.70,
        r"Closed-loop interventional feedback: $D_{t} = D_{t-1} \cup \{(i, y_i) : i \in S_t\}$",
        ha="center", va="center", fontsize=6.0, fontweight="bold", color="#702459",
        bbox=dict(boxstyle="round,pad=0.10", fc="#FFF5F7", ec="#D53F8C", lw=0.45, alpha=0.96),
        zorder=5,
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 2: Multi-Cohort Closed-Loop Cosine & Regret Reduction Curves
# ==============================================================================
def make_fig2_learning_curves(master: Dict, out_path: Path) -> None:
    cohorts = list(master["main_benchmark"].keys())
    n_c = len(cohorts)
    fig, axes = plt.subplots(2, n_c, figsize=(7.16, 3.55), sharex="col")
    if n_c == 1:
        axes = axes[:, None]

    plot_methods = [m for m in METHOD_ORDER if m != "Dual-Causal-Transfer"]

    for col, cname in enumerate(cohorts):
        curves = master["main_benchmark"][cname]["curves"]
        meta = master.get("cohorts", {}).get(cname, {})
        n_perts = int(meta.get("n_perts", 0))
        sub_lbl = "131 combos" if cname == "Norman-Combo" else (f"N={n_perts:,}" if n_perts > 0 else "")

        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        title_txt = f"{cname}\n({sub_lbl})" if sub_lbl else cname
        ax_top.set_title(title_txt, fontsize=6.9, fontweight="bold", pad=3.5, linespacing=1.12)

        rand_curve = curves.get("Random", [])
        rand_reg = np.array([r["cum_regret_mean"] for r in rand_curve], dtype=float) if rand_curve else None

        max_round = 12
        for m in reversed(plot_methods):
            if m not in curves:
                continue
            crows = curves[m]
            x = np.array([r["round"] for r in crows], dtype=float)
            max_round = int(np.max(x))
            cos_m = np.array([r["best_cos_mean"] for r in crows], dtype=float)
            reg_m = np.array([r["cum_regret_mean"] for r in crows], dtype=float)
            n_runs = max(1.0, float(master["main_benchmark"][cname]["summary"][m]["n_runs"]))
            cos_se = np.array([r["best_cos_std"] for r in crows], dtype=float) / np.sqrt(n_runs)
            reg_se = np.array([r["cum_regret_std"] for r in crows], dtype=float) / np.sqrt(n_runs)

            reg_red = (rand_reg[: len(reg_m)] - reg_m) if rand_reg is not None else -reg_m

            ls, mk, lw = METHOD_STYLES[m]
            col_c = METHOD_COLORS[m]
            zord = 10 if m == "Dual-Causal" else 3
            ax_top.plot(
                x, cos_m, linestyle=ls, marker=mk, markersize=2.2, linewidth=lw,
                color=col_c, label=METHOD_LABELS[m], zorder=zord,
                alpha=0.98 if m == "Dual-Causal" else 0.78,
            )
            ax_bot.plot(
                x, reg_red, linestyle=ls, marker=mk, markersize=2.2, linewidth=lw,
                color=col_c, zorder=zord, alpha=0.98 if m == "Dual-Causal" else 0.78,
            )
            if m == "Dual-Causal":
                ax_top.fill_between(x, cos_m - cos_se, cos_m + cos_se, color=col_c, alpha=0.16, zorder=2)
                ax_bot.fill_between(x, reg_red - reg_se, reg_red + reg_se, color=col_c, alpha=0.14, zorder=2)

        ax_bot.axhline(0.0, color="#555555", linewidth=0.75, linestyle=":")
        xticks = [1, 4, 8] if max_round <= 8 else [1, 4, 8, 12]
        ax_bot.set_xticks(xticks)
        ax_top.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax_top.tick_params(axis="both", labelsize=5.9, pad=1.5)
        ax_bot.tick_params(axis="both", labelsize=5.9, pad=1.5)
        ax_bot.set_xlabel("Round $t$", fontsize=6.6, labelpad=2)
        if col == 0:
            ax_top.set_ylabel(r"Best Cosine ($\uparrow$)", fontsize=6.9)
            ax_bot.set_ylabel(r"$\Delta$ Regret vs. Rand. ($\uparrow$)", fontsize=6.9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    order_idx = [labels.index(METHOD_LABELS[m]) for m in plot_methods if METHOD_LABELS[m] in labels]
    fig.legend(
        [handles[i] for i in order_idx],
        [labels[i] for i in order_idx],
        loc="lower center",
        bbox_to_anchor=(0.51, -0.02),
        ncol=4,
        frameon=False,
        fontsize=6.5,
        columnspacing=1.25,
    )
    fig.subplots_adjust(left=0.075, right=0.99, top=0.87, bottom=0.17, wspace=0.50, hspace=0.17)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 3: Cross-Cohort Recall, BH-FDR Matrix & Discovery-Control Pareto
# ==============================================================================
def make_fig3_pareto_summary(master: Dict, out_path: Path) -> None:
    cohorts = list(master["main_benchmark"].keys())
    methods = [m for m in METHOD_ORDER if m != "Dual-Causal-Transfer" and all(m in master["main_benchmark"][c]["summary"] for c in cohorts)]
    baselines = [m for m in methods if m != "Dual-Causal"]

    fig = plt.figure(figsize=(7.16, 2.68))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.18, 0.92, 0.045, 1.12], wspace=0.34)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[0, 3])
    # Tighten gap between heatmap ax2 and its colorbar cax2
    pos2 = ax2.get_position()
    posc = cax2.get_position()
    cax2.set_position([pos2.x1 + 0.008, pos2.y0, 0.012, pos2.height])

    # Panel A: Grouped bar chart of Top-10 Regulator Recall
    x = np.arange(len(cohorts))
    width = 0.095
    offsets = np.linspace(-0.5 * (len(methods) - 1), 0.5 * (len(methods) - 1), len(methods)) * width
    for i, m in enumerate(methods):
        vals = [master["main_benchmark"][c]["summary"][m]["top10_recall_mean"] for c in cohorts]
        ax1.bar(
            x + offsets[i], vals, width=width * 0.90, color=METHOD_COLORS[m],
            label=METHOD_LABELS[m], edgecolor="white", linewidth=0.25, zorder=3,
        )
    for sep_x in range(len(cohorts) - 1):
        ax1.axvline(sep_x + 0.5, color="#E2E8F0", linewidth=0.5, linestyle="-", zorder=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cohorts, rotation=24, ha="right", fontsize=6.1)
    ax1.set_ylabel(r"Top-10 Recall ($\uparrow$)", fontsize=7.0)
    ax1.set_title("(a) Top-10 Regulator Recall", fontsize=7.5, fontweight="bold")

    # Panel B: Paired Wilcoxon BH-FDR -log10(q) Matrix on Regret Reduction + Colorbar
    mat_q = np.zeros((len(cohorts), len(baselines)), dtype=float)
    q_txt = [["" for _ in baselines] for _ in cohorts]
    for ci, cname in enumerate(cohorts):
        wfdr = master["main_benchmark"][cname].get("wilcoxon_fdr", {})
        for bi, bm in enumerate(baselines):
            qv = float(wfdr.get(bm, {}).get("q_cum_regret", 1.0))
            val = float(np.clip(-np.log10(max(qv, 1e-10)), 0.0, 6.0))
            mat_q[ci, bi] = val
            q_txt[ci][bi] = "***" if qv < 0.001 else ("**" if qv < 0.01 else ("*" if qv < 0.05 else "ns"))

    im = ax2.imshow(mat_q, cmap="YlOrRd", vmin=0.0, vmax=6.0, aspect="auto")
    ax2.set_xticks(np.arange(len(baselines)))
    ax2.set_xticklabels([METHOD_SHORT.get(b, b) for b in baselines], rotation=28, ha="right", fontsize=5.9)
    ax2.set_yticks(np.arange(len(cohorts)))
    ax2.set_yticklabels(cohorts, fontsize=6.0)
    ax2.set_xticks(np.arange(-0.5, len(baselines), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(cohorts), 1), minor=True)
    ax2.grid(which="minor", color="white", linestyle="-", linewidth=0.8)
    ax2.tick_params(which="minor", bottom=False, left=False)
    ax2.grid(which="major", visible=False)
    for ci in range(len(cohorts)):
        for bi in range(len(baselines)):
            v = mat_q[ci, bi]
            ax2.text(
                bi, ci, q_txt[ci][bi], ha="center", va="center",
                fontsize=5.6, fontweight="bold" if "*" in q_txt[ci][bi] else "normal",
                color="white" if v > 3.1 else "#1A202C",
            )
    ax2.set_title(r"(b) Regret FDR ($-\log_{10} q$)", fontsize=7.5, fontweight="bold")
    cbar = fig.colorbar(im, cax=cax2)
    cbar.ax.tick_params(labelsize=5.5, pad=1.2)
    cbar.set_ticks([0, 2, 4, 6])
    cbar.set_ticklabels(["0", "2", "4", r"$\geq\!6$"])

    # Panel C: Discovery vs. Control Pareto Frontier with Cousineau-Morey within-cohort paired SEM
    r_mat = np.array([[master["main_benchmark"][c]["summary"][m]["heldout_pearson_mean"] for c in cohorts] for m in methods])
    reg_mat = np.array([
        [
            100.0 * (
                master["main_benchmark"][c]["summary"]["Random"]["cum_regret_mean"]
                - master["main_benchmark"][c]["summary"][m]["cum_regret_mean"]
            ) / max(1e-8, master["main_benchmark"][c]["summary"]["Random"]["cum_regret_mean"])
            for c in cohorts
        ]
        for m in methods
    ])
    n_m = max(2, len(methods))
    cm_corr = float(np.sqrt(n_m / (n_m - 1.0))) if len(cohorts) > 1 else 0.0
    r_dm = r_mat - r_mat.mean(axis=0, keepdims=True) + r_mat.mean()
    reg_dm = reg_mat - reg_mat.mean(axis=0, keepdims=True) + reg_mat.mean()

    pts = []
    for i, m in enumerate(methods):
        mp = float(np.mean(r_mat[i]))
        mr = float(np.mean(reg_mat[i]))
        sp = float(cm_corr * np.std(r_dm[i]) / np.sqrt(len(cohorts)))
        sr = float(cm_corr * np.std(reg_dm[i]) / np.sqrt(len(cohorts)))
        _, mk, _ = METHOD_STYLES[m]
        sz = 105 if m == "Dual-Causal" else 48
        ax3.errorbar(
            mp, mr, xerr=sp, yerr=sr, fmt="none", ecolor=METHOD_COLORS[m],
            elinewidth=0.85, capsize=1.6, alpha=0.65, zorder=4,
        )
        ax3.scatter(
            mp, mr, s=sz, color=METHOD_COLORS[m], marker=mk,
            edgecolors="#111111" if m == "Dual-Causal" else "white",
            linewidths=0.9 if m == "Dual-Causal" else 0.6, zorder=6,
        )
        pts.append((m, mp, mr))

    if pts:
        xs_all = [p[1] for p in pts]
        ys_all = [p[2] for p in pts]
        xr = max(1e-4, max(xs_all) - min(xs_all))
        yr = max(0.5, max(ys_all) - min(ys_all))
        ax3.set_xlim(min(xs_all) - 0.22 * xr, max(xs_all) + 0.28 * xr)
        ax3.set_ylim(min(ys_all) - 0.18 * yr, max(ys_all) + 0.24 * yr)

        # Highlight Dual-Causal #1 Regret Savings ceiling without dropping vertical spike to Random
        dc_pt = [p for p in pts if p[0] == "Dual-Causal"]
        if dc_pt:
            ax3.axhline(dc_pt[0][2], color="#D55E00", linestyle="--", linewidth=0.75, alpha=0.45, zorder=2)

        # Deterministic clean callout offsets in points (tailored to exact layout, fallback for smoke)
        custom_offsets = {
            "Dual-Causal": (-8, 12),
            "CPA-Active": (18, -11),
            "scGPT-Adapter-Active": (14, -14),
            "Greedy-Exploit": (6, 13),
            "GEARS-Active": (-10, -14),
            "DCD-FG": (-12, 13),
            "Random": (-12, 10),
            "Pure-EIG": (-14, -11),
        }
        for m, mp, mr in pts:
            dx, dy = custom_offsets.get(m, (0, 9))
            ax3.annotate(
                METHOD_SHORT.get(m, m), (mp, mr),
                xytext=(dx, dy), textcoords="offset points",
                ha="center", va="center",
                fontsize=5.8 if m != "Dual-Causal" else 6.2,
                fontweight="bold" if m == "Dual-Causal" else "normal",
                color="#8B2500" if m == "Dual-Causal" else "#1A202C",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#718096", shrinkA=1, shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.82),
                zorder=7,
            )

    ax3.axhline(0.0, color="#718096", linestyle=":", linewidth=0.7, zorder=1)
    ax3.set_xlabel(r"Mean Held-Out Pearson $R$ ($\uparrow$)", fontsize=6.8)
    ax3.set_ylabel("Regret Red. vs. Rand. (%) ($\\uparrow$)", fontsize=6.8)
    ax3.set_title("(c) Discovery-Control Pareto", fontsize=7.5, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.50, -0.03),
        ncol=4, frameon=False, fontsize=6.4, columnspacing=1.1,
    )
    fig.subplots_adjust(left=0.065, right=0.988, top=0.88, bottom=0.28)
    # Re-pin colorbar next to ax2 after subplots_adjust
    pos2 = ax2.get_position()
    cax2.set_position([pos2.x1 + 0.007, pos2.y0, 0.011, pos2.height])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 4: 6-Variant Component Ablation Study (With Excess Regret Panel C!)
# ==============================================================================
def make_fig4_ablations(master: Dict, out_path: Path) -> None:
    abl_data = master.get("ablations", {})
    cohorts = list(abl_data.keys())
    if not cohorts:
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.52))
    present_variants = [m for m in ABL_ORDER if all(m in abl_data[c]["summary"] for c in cohorts)]
    x = np.arange(len(cohorts))
    width = min(0.14, 0.80 / max(1, len(present_variants)))
    offsets = np.linspace(-0.5 * (len(present_variants) - 1), 0.5 * (len(present_variants) - 1), len(present_variants)) * width

    # Panel A & Panel B: Recall & Held-Out Pearson R
    for ax, mk, mlabel, q_key in (
        (ax1, "top10_recall", r"Top-10 Recall ($\uparrow$)", "q_best_cos"),
        (ax2, "heldout_pearson", r"Held-Out Pearson $R$ ($\uparrow$)", "q_pearson"),
    ):
        for i, m in enumerate(present_variants):
            vals = [abl_data[c]["summary"][m][f"{mk}_mean"] for c in cohorts]
            errs = [
                abl_data[c]["summary"][m][f"{mk}_std"] / np.sqrt(max(1.0, abl_data[c]["summary"][m]["n_runs"]))
                for c in cohorts
            ]
            bars = ax.bar(
                x + offsets[i], vals, width=width * 0.90, yerr=errs, capsize=1.3,
                color=ABL_COLORS[m], label=ABL_LABELS[m], edgecolor="white", linewidth=0.35,
                error_kw={"elinewidth": 0.65}, zorder=3,
            )
            if mk == "heldout_pearson" and m != "Dual-Causal":
                for ci, b_rect in enumerate(bars):
                    qv = float(abl_data[cohorts[ci]].get("wilcoxon_fdr", {}).get(m, {}).get(q_key, 1.0))
                    st_txt = _plain_stars(qv)
                    if st_txt:
                        ax.text(
                            b_rect.get_x() + b_rect.get_width() / 2, vals[ci] + errs[ci] + 0.008,
                            st_txt, ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#7B341E",
                        )
        ax.set_xticks(x)
        ax.set_xticklabels(cohorts, fontsize=6.6)
        ax.set_ylabel(mlabel, fontsize=7.0)

    # Panel C: Excess Cumulative Regret Delta = Reg(Ablation) - Reg(Full Dual-Causal) (>0 means worse regret)
    abl_non_full = [m for m in present_variants if m != "Dual-Causal"]
    w_c = min(0.155, 0.78 / max(1, len(abl_non_full)))
    off_c = np.linspace(-0.5 * (len(abl_non_full) - 1), 0.5 * (len(abl_non_full) - 1), len(abl_non_full)) * w_c
    max_delta = 0.5
    min_delta = -0.2
    for i, m in enumerate(abl_non_full):
        deltas = [
            abl_data[c]["summary"][m]["cum_regret_mean"] - abl_data[c]["summary"]["Dual-Causal"]["cum_regret_mean"]
            for c in cohorts
        ]
        max_delta = max(max_delta, max(deltas))
        min_delta = min(min_delta, min(deltas))
        bars = ax3.bar(
            x + off_c[i], deltas, width=w_c * 0.90, color=ABL_COLORS[m],
            edgecolor="white", linewidth=0.35, zorder=3,
        )
        for ci, b_rect in enumerate(bars):
            qv = float(abl_data[cohorts[ci]].get("wilcoxon_fdr", {}).get(m, {}).get("q_cum_regret", 1.0))
            st_txt = _plain_stars(qv)
            if st_txt:
                y_pos = max(0.0, deltas[ci]) + 0.18
                ax3.text(
                    b_rect.get_x() + b_rect.get_width() / 2, y_pos,
                    st_txt, ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#8B0000",
                )

    ax3.axhline(0.0, color="#D55E00", linestyle="--", linewidth=0.95, zorder=4)
    ax3.text(0.0, -0.18, "Full = 0", ha="center", va="top", fontsize=5.4, color="#8B2500", fontweight="bold")
    ax3.set_ylim(min(-0.85, min_delta * 1.45), max_delta * 1.24)
    ax3.set_xticks(x)
    ax3.set_xticklabels(cohorts, fontsize=6.6)
    ax3.set_ylabel(r"Excess Regret $\Delta\mathrm{Reg}$ vs. Full ($\downarrow$)", fontsize=6.9)

    ax1.set_title("(a) Regulator Hit Recall", fontsize=7.5, fontweight="bold")
    ax2.set_title("(b) Out-of-Sample Causal Prediction", fontsize=7.5, fontweight="bold")
    ax3.set_title("(c) Excess Regret Upon Ablation", fontsize=7.5, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.03),
        ncol=6, frameon=False, fontsize=6.1, columnspacing=0.85,
    )
    fig.subplots_adjust(left=0.072, right=0.99, top=0.87, bottom=0.23, wspace=0.31)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 5: Cross-Cell-Line Causal Transfer, Trajectory & Theorem 4 Scaling
# ==============================================================================
def make_fig5_transfer(master: Dict, out_path: Path) -> None:
    td = master.get("transfer_diagnostics", [])
    if not td:
        fig, ax = plt.subplots(figsize=(3.5, 2.0))
        ax.text(0.5, 0.5, "Smoke mode: transfer diagnostics omitted", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.42))

    # Panel A: Round-1 cold-start cosine gain (legend cleanly inside top-right)
    tgts = [str(row["target"]) for row in td]
    x = np.arange(len(tgts))
    w = 0.32
    gap = 0.06
    r1_scr = [float(row["round1_scratch_cos"]) for row in td]
    r1_tr = [float(row["round1_transfer_cos"]) for row in td]
    ax1.bar(x - w / 2 - gap / 2, r1_scr, width=w, color="#6C757D", label="Scratch", zorder=3)
    ax1.bar(x + w / 2 + gap / 2, r1_tr, width=w, color="#D55E00", label="K562 Transfer", zorder=3)
    for i, (s_v, t_v) in enumerate(zip(r1_scr, r1_tr)):
        pct = 100.0 * (t_v - s_v) / max(1e-6, s_v)
        sign_s = "+" if pct >= 0 else ""
        x_s = x[i] - w / 2 - gap / 2 - (0.03 if t_v < s_v else 0.0)
        x_t = x[i] + w / 2 + gap / 2 + (0.04 if t_v < s_v else 0.0)
        y_t = max(t_v + 0.004, s_v + 0.015) if t_v < s_v else t_v + 0.004
        ax1.text(x_s, s_v + 0.004, f"{s_v:.3f}", ha="center", va="bottom", fontsize=5.2, color="#2D3748")
        ax1.text(
            x_t, y_t, f"{t_v:.3f}\n({sign_s}{pct:.1f}%)",
            ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#8B2500", linespacing=0.98,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(tgts, fontsize=6.5)
    ax1.set_ylim(0.0, max(max(r1_scr), max(r1_tr)) * 1.34)
    ax1.set_ylabel(r"Round-1 Best Cosine ($\uparrow$)", fontsize=6.9)
    ax1.set_title("(a) Cold-Start Alignment Gain", fontsize=7.5, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=5.7, loc="upper right")

    # Panel B: Multi-round Regret Savings trajectory (Scratch - Transfer) with non-overlapping legend
    t_colors = ["#0072B2", "#009E73", "#CC79A7"]
    t_markers = ["o", "s", "^"]
    all_vals = [0.0]
    for col_c, mk_c, row in zip(t_colors, t_markers, td):
        tgt = str(row["target"])
        curves = master["main_benchmark"][tgt]["curves"]
        if "Dual-Causal" in curves and "Dual-Causal-Transfer" in curves:
            c_scr = np.array([r["cum_regret_mean"] for r in curves["Dual-Causal"]], dtype=float)
            c_tr = np.array([r["cum_regret_mean"] for r in curves["Dual-Causal-Transfer"]], dtype=float)
            rds = np.array([r["round"] for r in curves["Dual-Causal"]], dtype=float)
            diff_curve = c_scr - c_tr
            all_vals.extend(diff_curve.tolist())
            ax2.plot(rds, diff_curve, linestyle="-", marker=mk_c, markersize=2.6, linewidth=1.45, color=col_c, label=tgt)
    ax2.axhline(0.0, color="#444444", linestyle=":", linewidth=0.8)
    ax2.set_xticks([1, 3, 6, 9, 12])
    ax2.set_ylim(min(all_vals) - 0.11, max(all_vals) + 0.22)
    ax2.set_xlabel("Round $t$", fontsize=6.9)
    ax2.set_ylabel(r"Regret Savings $\mathrm{Reg}_{\mathrm{Scr}} - \mathrm{Reg}_{\mathrm{Tr}}$", fontsize=6.9)
    ax2.set_title("(b) Closed-Loop Transfer Trajectory", fontsize=7.5, fontweight="bold")
    ax2.legend(
        frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92,
        fontsize=5.6, loc="upper left", ncol=3, columnspacing=0.6, handletextpad=0.3, handlelength=1.2,
    )

    # Panel C: Rewiring distance vs final Regret Savings
    rew = [float(row["rewire_rel_l2"]) for row in td]
    scos = [float(row.get("shared_cos", 0.0)) for row in td]
    reg_delta = [float(row["scratch_regret"]) - float(row["transfer_regret"]) for row in td]
    xr_s = max(1e-4, max(rew) - min(rew))
    yr_s = max(0.1, max(reg_delta) - min(reg_delta))
    xlim_c = (min(rew) - 0.18 * xr_s, max(rew) + 0.22 * xr_s)
    ylim_c = (min(min(reg_delta), 0.0) - 0.28 * yr_s, max(max(reg_delta), 0.0) + 0.36 * yr_s)
    ax3.axhspan(0.0, ylim_c[1], color="#EDF7F2", alpha=0.55, zorder=0)
    ax3.scatter(rew, reg_delta, s=66, color=t_colors[: len(rew)], edgecolor="#111111", linewidth=0.75, zorder=4)
    for idx_r, (r_x, d_y, name, c_v) in enumerate(zip(rew, reg_delta, tgts, scos)):
        if idx_r == 0:
            dx, dy, ha_a = 8, 5, "left"
        elif idx_r == 1:
            dx, dy, ha_a = -4, -15, "center"
        else:
            dx, dy, ha_a = -8, 6, "right"
        ax3.annotate(
            f"{name}\n(cos={c_v:.2f})", (r_x, d_y), xytext=(dx, dy), textcoords="offset points",
            ha=ha_a, va="center", fontsize=5.7, fontweight="bold", linespacing=1.05,
        )
    if len(rew) >= 2:
        coef = np.polyfit(rew, reg_delta, 1)
        xs = np.linspace(xlim_c[0] + 0.01, xlim_c[1] - 0.01, 40)
        ax3.plot(xs, coef[0] * xs + coef[1], linestyle="--", color="#D55E00", linewidth=1.15, zorder=3)
    ax3.axhline(0.0, color="#555555", linewidth=0.8, linestyle=":")
    ax3.set_xlim(*xlim_c)
    ax3.set_ylim(*ylim_c)
    ax3.set_xlabel(r"Shared-Gene Rewiring $\Delta_{\mathrm{rew}}$", fontsize=6.8)
    ax3.set_ylabel("Final Regret Savings ($\\uparrow$)", fontsize=6.9)
    ax3.set_title("(c) Rewiring Bound (Theorem 4)", fontsize=7.5, fontweight="bold")

    fig.subplots_adjust(left=0.072, right=0.988, top=0.88, bottom=0.18, wspace=0.33)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 6: 2x2 Flagship Theoretical & Causal Stress Diagnostics
# ==============================================================================
def make_fig6_diagnostics(master: Dict, stress: Dict | None, out_path: Path) -> None:
    cohorts = list(master["main_benchmark"].keys())
    rep_cohorts = [c for c in ("K562-GWPS", "RPE1-Ess", "Jurkat-Ess", "HepG2-Ess") if c in cohorts]
    if not rep_cohorts:
        rep_cohorts = cohorts

    has_stress = bool(stress and stress.get("confounding_sweep"))
    if has_stress:
        fig, axes_2d = plt.subplots(2, 2, figsize=(7.16, 3.88))
        ax_a, ax_b = axes_2d[0, 0], axes_2d[0, 1]
        ax_c, ax_d = axes_2d[1, 0], axes_2d[1, 1]
    else:
        fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.16, 2.38))
        ax_d = None

    c_palette = ["#D55E00", "#0072B2", "#009E73", "#CC79A7"]
    r = np.array([1.0])
    min_ci = 0.85
    for col, cname in zip(c_palette, rep_cohorts):
        crows = master["main_benchmark"][cname]["curves"]["Dual-Causal"]
        r = np.array([row["round"] for row in crows], dtype=float)
        tr_inv = np.array([row.get("tr_Vt_inv_mean", 0.0) for row in crows], dtype=float)
        ci95 = np.array([row["ci95_cov_mean"] for row in crows], dtype=float)
        rho_w = np.array([row.get("rho_w_mean", 0.0) for row in crows], dtype=float)
        min_ci = min(min_ci, float(np.min(ci95)))

        ax_a.plot(r, tr_inv / max(1e-8, tr_inv[0]), "-o", markersize=2.5, linewidth=1.45, color=col, label=cname)
        ax_b.plot(r, ci95, "-s", markersize=2.5, linewidth=1.45, color=col, label=cname)
        ax_c.plot(r, rho_w, "-^", markersize=2.5, linewidth=1.45, color=col, label=cname)

    xticks_r = [1, 3, 6] if float(r[-1]) <= 8 else [1, 3, 6, 9, 12]
    ref_curve = 1.0 / np.maximum(1.0, r)
    ax_a.plot(r, ref_curve, linestyle=":", linewidth=1.05, color="#333333", label=r"$1/t$ guide")
    ax_a.set_xticks(xticks_r)
    ax_a.set_title(r"(a) Posterior Contraction ($\mathrm{tr}(V_t^{-1})/\mathrm{tr}(V_1^{-1})$)", fontsize=7.4, fontweight="bold")
    ax_a.set_xlabel("Round $t$")
    ax_a.set_ylabel("Norm. Epistemic Trace")
    ax_a.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=5.7, loc="upper right", ncol=2)

    # Panel B: Full unclipped 95% CI coverage showing LOO-GCV stabilization at t >= 2
    ax_b.axhspan(0.93, 0.97, color="#EDF2F7", alpha=0.80, zorder=0)
    ax_b.axhline(0.95, color="#111111", linestyle="--", linewidth=1.0)
    if float(r[-1]) >= 4:
        ax_b.axvline(2.0, color="#718096", linestyle=":", linewidth=0.85)
        ax_b.text(2.22, min_ci + 0.04, r"LOO-GCV active ($n_t\!\geq\!32$)", fontsize=5.4, color="#4A5568", va="bottom")
    ax_b.text(float(r[-1]) - 0.15, 0.924, "Nominal 0.95", fontsize=5.7, color="#111111", ha="right", va="top")
    ax_b.set_ylim(max(0.64, min_ci - 0.03), 1.012)
    ax_b.set_xticks(xticks_r)
    ax_b.set_title("(b) Empirical 95% Credible Interval Coverage", fontsize=7.4, fontweight="bold")
    ax_b.set_xlabel("Round $t$")
    ax_b.set_ylabel("Empirical Coverage")

    # Panel C: Cyclic coupling spectrum ||M_t||_2
    ax_c.axhline(0.72, color="#8B0000", linestyle="--", linewidth=1.05)
    ax_c.text(float(r[0]) + 0.1, 0.735, r"Contraction cap $\rho_{\max}=0.72$", fontsize=5.7, color="#8B0000", va="bottom")
    ax_c.set_ylim(-0.02, 0.82)
    ax_c.set_xticks(xticks_r)
    ax_c.set_title(r"(c) Cyclic Module Spectrum $\|M_t\|_2$", fontsize=7.4, fontweight="bold")
    ax_c.set_xlabel("Round $t$")
    ax_c.set_ylabel(r"Spectral Norm $\|M_t\|_2$")

    # Panel D: Controlled Cyclic-SCM Latent Confounding & Weak-Instrument Stress (Proposition 1)
    if ax_d is not None and stress is not None:
        crows_s = stress["confounding_sweep"]
        n_s = max(1.0, float(stress.get("environment", {}).get("n_seeds", 10)))
        s_xi = np.array([float(rw["sigma_xi"]) for rw in crows_s])
        for key_m, lbl_m, col_m, ls_m, mk_m in (
            ("dc_b_rel", "Dual-Causal (4-fold 2SLS)", "#D55E00", "-", "o"),
            ("dcdfg_b_rel", "DCD-FG (Acyclic DAG)", "#E69F00", "--", "P"),
            ("ols_b_rel", "Naive Cyclic OLS (Confounded)", "#0072B2", "-.", "^"),
        ):
            mu = np.array([float(rw[f"{key_m}_mean"]) for rw in crows_s])
            se = np.array([float(rw[f"{key_m}_std"]) / np.sqrt(n_s) for rw in crows_s])
            ax_d.errorbar(
                s_xi, mu, yerr=se, linestyle=ls_m, marker=mk_m, markersize=3.0,
                linewidth=1.5 if key_m == "dc_b_rel" else 1.25, capsize=1.6,
                color=col_m, label=lbl_m, zorder=5 if key_m == "dc_b_rel" else 3,
            )
        w_inst = stress.get("weak_instrument_sweep", [])
        if w_inst:
            w0 = w_inst[0]
            red_pct = 100.0 * (float(w0["u2sls_w_rel_mean"]) - float(w0["dc_w_rel_mean"])) / max(1e-6, float(w0["u2sls_w_rel_mean"]))
            ax_d.text(
                0.98, 0.05,
                rf"Weak inst. ($\kappa={float(w0['kappa_inst']):.2f}$): $\|W_T-W^\star\|_F$ $-{red_pct:.1f}\%$"
                + "\nvs. Unreg-2SLS",
                transform=ax_d.transAxes, ha="right", va="bottom", fontsize=5.2, fontweight="bold", color="#7B341E",
                linespacing=1.15,
                bbox=dict(boxstyle="round,pad=0.14", fc="#FFF5EB", ec="#D55E00", lw=0.55, alpha=0.96),
            )
        ax_d.set_xticks(s_xi)
        ax_d.set_xlabel(r"Unmeasured Confounder Scale $\sigma_\xi$")
        ax_d.set_ylabel(r"Direct Error $\|\hat{B}_T - B^\star\|_F / \|B^\star\|_F$ ($\downarrow$)")
        ax_d.set_title("(d) Confounded Cyclic-SCM Stress (Prop. 1)", fontsize=7.4, fontweight="bold")
        ax_d.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=5.5, loc="upper left")
        fig.subplots_adjust(left=0.08, right=0.988, top=0.93, bottom=0.10, wspace=0.26, hspace=0.38)
    else:
        fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.20, wspace=0.32)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 7: Single-GPU Scaling Latency, Peak VRAM & Convex lambda_0 Frontier
# ==============================================================================
def make_fig7_scaling(master: Dict, out_path: Path) -> None:
    sc = master.get("scaling", [])
    if not sc:
        return
    methods = ["Dual-Causal", "DCD-FG", "GEARS-Active", "CPA-Active", "scGPT-Adapter-Active"]
    ns = np.array([row["N_pool"] for row in sc], dtype=float)
    gpu_raw = str(master.get("environment", {}).get("cuda_name", "GPU"))
    gpu_name = gpu_raw.replace("NVIDIA ", "").replace("-SXM4-80GB", " 80GB").replace("Tesla ", "")

    sgrid = master.get("sensitivity_grid") or {}
    lam_gwps = sorted(
        [r for r in sgrid.get("lambda_sweep", []) if r.get("cohort") == "K562-GWPS"],
        key=lambda r: float(r["lambda_0"]),
    )
    lam_rpe1 = sorted(
        [r for r in sgrid.get("lambda_sweep", []) if r.get("cohort") == "RPE1-Ess"],
        key=lambda r: float(r["lambda_0"]),
    )
    has_panel_c = bool(lam_gwps or lam_rpe1)

    if has_panel_c:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.42))
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.35))

    for m in methods:
        ls, mk, lw = METHOD_STYLES[m]
        ms_vals = np.array([row.get(f"{m}_ms", 0.0) for row in sc], dtype=float)
        vram_vals = np.array([row.get(f"{m}_vram_mb", 0.0) for row in sc], dtype=float)
        ax1.plot(
            ns, np.maximum(ms_vals, 0.1), linestyle=ls, marker=mk, markersize=3.0, linewidth=lw,
            color=METHOD_COLORS[m], label=METHOD_LABELS[m],
        )
        ax2.plot(
            ns, vram_vals, linestyle=ls, marker=mk, markersize=3.0, linewidth=lw,
            color=METHOD_COLORS[m], label=METHOD_LABELS[m],
        )

    last = sc[-1]
    dc_ms = max(0.1, float(last.get("Dual-Causal_ms", 1.0)))
    gears_ms = float(last.get("GEARS-Active_ms", 1.0))
    scgpt_ms = float(last.get("scGPT-Adapter-Active_ms", 1.0))
    dc_mb = max(0.1, float(last.get("Dual-Causal_vram_mb", 1.0)))
    scgpt_mb = float(last.get("scGPT-Adapter-Active_vram_mb", 1.0))

    ax1.set_yscale("log")
    ax1.set_ylim(21.0, max(320.0, scgpt_ms * 1.35))
    ax1.annotate(
        f"Dual-Causal: {dc_ms:.1f} ms\n({gears_ms / dc_ms:.1f}x < GEARS, {scgpt_ms / dc_ms:.1f}x < scGPT)",
        xy=(ns[-1], dc_ms), xytext=(ns[0], 24.5),
        fontsize=5.1, fontweight="bold", color="#8B2500",
        arrowprops=dict(arrowstyle="->", lw=0.75, color="#8B2500"),
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFF5EB", ec="#D55E00", lw=0.6),
    )
    ax1.set_xlabel(r"Candidate Pool Size $N$", fontsize=6.8)
    ax1.set_ylabel("Round Latency (ms, log)", fontsize=6.8)
    ax1.set_title(f"(a) {gpu_name} Round Latency", fontsize=7.4, fontweight="bold")

    if scgpt_mb > 0:
        ax2.annotate(
            f"Dual-Causal: {dc_mb:.1f} MB\n({scgpt_mb / dc_mb:.1f}x < scGPT)",
            xy=(ns[-1], dc_mb), xytext=(ns[0] + 0.12 * (ns[-1] - ns[0]), scgpt_mb * 0.44),
            fontsize=5.1, fontweight="bold", color="#8B2500",
            arrowprops=dict(arrowstyle="->", lw=0.75, color="#8B2500"),
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFF5EB", ec="#D55E00", lw=0.6),
        )
    ax2.set_xlabel(r"Candidate Pool Size $N$", fontsize=6.8)
    ax2.set_ylabel("Peak GPU VRAM (MB)", fontsize=6.8)
    ax2.set_title(f"(b) {gpu_name} Peak Memory", fontsize=7.4, fontweight="bold")

    # Panel C: Clean dual-cohort convex U-curve excess regret vs. optimal default lambda_0 = 0.48
    if has_panel_c:
        l_ref = lam_gwps if lam_gwps else lam_rpe1
        xs_idx = np.arange(len(l_ref))
        lam_vals = [float(r["lambda_0"]) for r in l_ref]
        opt_idx = int(np.argmin([abs(v - 0.48) for v in lam_vals]))
        ax3.axvline(opt_idx, color="#2D3748", linestyle="--", linewidth=0.85, zorder=2)

        if lam_gwps:
            yg = np.array([float(r["cum_regret_mean"]) for r in lam_gwps])
            dg = yg - np.min(yg)
            ax3.plot(xs_idx, dg, "-o", markersize=3.5, linewidth=1.65, color="#D55E00", label="K562-GWPS", zorder=4)
            ax3.set_ylim(-0.35, max(dg) * 1.18)
        ax3.set_ylabel(r"GWPS Excess Regret $\Delta\mathrm{Reg}$ ($\downarrow$)", fontsize=6.6, color="#8B2500")
        ax3.tick_params(axis="y", colors="#8B2500")

        if lam_rpe1 and len(lam_rpe1) == len(xs_idx):
            ax3_r = ax3.twinx()
            ax3_r.spines["top"].set_visible(False)
            ax3_r.spines["right"].set_visible(True)
            ax3_r.spines["right"].set_color("#0072B2")
            ax3_r.spines["right"].set_linewidth(0.75)
            ax3_r.grid(False)
            yr = np.array([float(r["cum_regret_mean"]) for r in lam_rpe1])
            dr = yr - np.min(yr)
            ax3_r.plot(xs_idx, dr, "--s", markersize=3.2, linewidth=1.45, color="#0072B2", label="RPE1-Ess", zorder=4)
            ax3_r.set_ylim(-0.06, max(dr) * 1.22)
            ax3_r.set_ylabel(r"RPE1 Excess Regret $\Delta\mathrm{Reg}$ ($\downarrow$)", fontsize=6.5, color="#0072B2")
            ax3_r.tick_params(axis="y", colors="#0072B2", labelsize=6.0)

        ax3.text(opt_idx, ax3.get_ylim()[1] * 0.88, r"Default $\lambda_0^\star\!=\!0.48$", ha="center", va="top",
                 fontsize=5.3, fontweight="bold", color="#1A202C",
                 bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="#CBD5E0", lw=0.45, alpha=0.95), zorder=6)
        ax3.set_xticks(xs_idx)
        ax3.set_xticklabels([f"{v:.2f}" for v in lam_vals], fontsize=5.7)
        ax3.set_xlabel(r"Initial Dual Exploration Weight $\lambda_0$", fontsize=6.7)
        ax3.set_title(r"(c) Convex $\lambda_0$ Sensitivity", fontsize=7.4, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.03),
        ncol=5, frameon=False, fontsize=6.2, columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.072, right=0.925 if (has_panel_c and lam_rpe1) else 0.985, top=0.87, bottom=0.25, wspace=0.35)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 8: Real Hallmark Target Signature Steering Heatmaps (Collision-Free!)
# ==============================================================================
def make_fig8_biological_heatmap(master: Dict, out_path: Path) -> None:
    sp = master.get("signature_profiles", {})
    pref_order = ["K562-GWPS", "RPE1-Ess", "HepG2-Ess", "Norman-Combo"]
    chosen = [c for c in pref_order if c in sp]
    if not chosen:
        chosen = list(sp.keys())[:4]

    if not chosen:
        fig, ax = plt.subplots(figsize=(5.5, 2.2))
        ax.text(0.5, 0.5, "Signature profiles omitted in legacy run", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        return

    n_p = len(chosen)
    nrows = 2 if n_p > 2 else 1
    ncols = 2 if n_p >= 2 else 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.16, 1.68 * nrows))
    axes_arr = np.atleast_1d(axes).ravel()

    last_im = None
    for idx, cname in enumerate(chosen[: len(axes_arr)]):
        ax = axes_arr[idx]
        prof = sp[cname]
        genes = prof["genes"]
        t_vec = np.asarray(prof["target_vec"], dtype=float)
        rows = [
            t_vec,
            np.asarray(prof["oracle_vec"], dtype=float),
            np.asarray(prof["dc_vec1"], dtype=float),
            np.asarray(prof["dc_vec2"], dtype=float),
        ]
        rlabels = [
            r"Target $y^\star$",
            f"Oracle: {prof['oracle_pert']} ({prof['oracle_cos']:.3f})",
            f"DC #1: {prof['dc_pert1']} ({prof['dc_cos1']:.3f})",
            f"DC #2: {prof['dc_pert2']} ({prof['dc_cos2']:.3f})",
        ]
        if "rand_vec" in prof:
            rows.append(np.asarray(prof["rand_vec"], dtype=float))
            rlabels.append(f"Rand: {prof['rand_pert']} ({prof['rand_cos']:.3f})")

        mat = np.stack([rw / max(1e-6, float(np.max(np.abs(rw)))) for rw in rows], axis=0)
        last_im = ax.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")

        # Mark boundary between up-regulated (+1) and down-regulated (-1) Hallmark target genes
        n_pos = int(np.sum(t_vec > 0))
        if 0 < n_pos < len(genes):
            ax.axvline(n_pos - 0.5, color="#111111", linestyle="--", linewidth=0.95)
        ax.axhline(0.5, color="white", linewidth=1.1)

        ax.set_xticks(np.arange(len(genes)))
        ax.set_xticklabels(genes, rotation=32, ha="right", fontsize=5.4)
        ax.set_yticks(np.arange(len(rlabels)))
        ax.set_yticklabels(rlabels, fontsize=5.35)
        for tick_idx, lbl_obj in enumerate(ax.get_yticklabels()):
            if tick_idx in (2, 3):
                lbl_obj.set_fontweight("bold")
                lbl_obj.set_color("#8B2500")
        ax.grid(False)
        panel_tag = f"({chr(ord('a') + idx)})"
        ax.set_title(f"{panel_tag} {cname}: {prof['target_name']}", fontsize=6.15, fontweight="bold", pad=3)

    for j in range(len(chosen), len(axes_arr)):
        axes_arr[j].axis("off")

    if last_im is not None:
        cbar_ax = fig.add_axes([0.938, 0.16, 0.013, 0.72])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label(r"Row-Norm. $\Delta y$", fontsize=6.3)
        cbar.ax.tick_params(labelsize=5.8)

    # Generous wspace=0.86 guarantees zero collision between right-column y-labels and left-column heatmaps
    fig.subplots_adjust(left=0.22, right=0.912, top=0.91, bottom=0.16, wspace=0.86, hspace=0.48)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# LaTeX Tables Generation
# ==============================================================================
def make_tables(master: Dict, tab_dir: Path) -> None:
    cohorts = master["cohorts"]
    main_b = master["main_benchmark"]

    # Table 1: Cohorts Summary
    lines1 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Benchmark Perturb-seq Cohorts Evaluated in Closed-Loop Active Discovery (Zero Target Leakage)}",
        r"\label{tab:cohorts}",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\scriptsize",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Cohort & Cell Line & Cells & $N$ & Cov. & $M$ & $B$ & $T$ \\",
        r"\midrule",
    ]
    total_cells = 0
    for cname, meta in cohorts.items():
        cov = float(meta["extra"].get("pathway_coverage_frac", meta["extra"].get("prior_coverage", 0.0))) * 100.0
        total_cells += int(meta["n_cells_total"])
        lines1.append(
            f"{_tex_escape(cname)} & {_tex_escape(meta['cell_line'])} & "
            f"{int(meta['n_cells_total']):,} & {int(meta['n_perts']):,} & "
            f"{cov:.1f}\\% & {int(meta['n_targets'])} & {int(meta['batch_size'])} & {int(meta['n_rounds'])} \\\\"
        )
    lines1.extend([
        r"\midrule",
        rf"\multicolumn{{2}}{{l}}{{\textbf{{Total (6 cohorts)}}}} & \textbf{{{total_cells:,}}} & --- & --- & --- & --- & --- \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (tab_dir / "tab1_cohorts.tex").write_text("\n".join(lines1) + "\n")

    # Table 2: Main Benchmark Across All 6 Cohorts
    n_seeds = int(master.get("environment", {}).get("n_seeds", 5))
    methods_show = [m for m in METHOD_ORDER if m != "Dual-Causal-Transfer"]
    lines2 = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{Closed-Loop Performance Across Six Real Perturb-seq Screens (Mean $\pm$ Std Over {n_seeds} Seeds $\times$ Targets; BH-FDR Wilcoxon vs.\ Dual-Causal)}}",
        r"\label{tab:main_benchmark}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\scriptsize",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Cohort & Method & Best Cosine ($\uparrow$) & Top-10 Recall ($\uparrow$) & Cum.\ Regret ($\downarrow$) & Held-Out Pearson $R$ ($\uparrow$) & 95\% CI Cov. \\",
        r"\midrule",
    ]
    cnames = list(main_b.keys())
    for cidx, cname in enumerate(cnames):
        summ = main_b[cname]["summary"]
        wfdr = main_b[cname].get("wilcoxon_fdr", {})
        present = [m for m in methods_show if m in summ]
        best_vals: Dict[str, Tuple[str, str]] = {}
        for metric, higher in (("best_cos_mean", True), ("top10_recall_mean", True), ("cum_regret_mean", False), ("heldout_pearson_mean", True)):
            ordered = sorted(present, key=lambda mm: summ[mm][metric], reverse=higher)
            best_vals[metric] = (ordered[0], ordered[1] if len(ordered) > 1 else ordered[0])

        def fmt(mm: str, base_k: str, dec: int = 3, star_q_key: str | None = None) -> str:
            mu = summ[mm][f"{base_k}_mean"]
            sd = summ[mm][f"{base_k}_std"]
            val_str = f"{mu:.{dec}f}"
            b1, b2 = best_vals[f"{base_k}_mean"]
            if mm == b1:
                val_str = rf"\textbf{{{val_str}}}"
            elif mm == b2:
                val_str = rf"\underline{{{val_str}}}"
            stars = ""
            if star_q_key and mm in wfdr:
                stars = _sig_stars(float(wfdr[mm][star_q_key]))
            return rf"{val_str} $\pm$ {sd:.{dec}f}{stars}"

        for midx, m in enumerate(present):
            clbl = _tex_escape(cname) if midx == 0 else ""
            mlbl = rf"\textbf{{{METHOD_LABELS[m]}}}" if m == "Dual-Causal" else METHOD_LABELS[m]
            ci_str = f"{summ[m]['ci95_cov_mean']:.3f}"
            lines2.append(
                f"{clbl} & {mlbl} & "
                f"{fmt(m, 'best_cos', 3, 'q_best_cos')} & "
                f"{fmt(m, 'top10_recall', 3, None)} & "
                f"{fmt(m, 'cum_regret', 2, 'q_cum_regret')} & "
                f"{fmt(m, 'heldout_pearson', 3, 'q_pearson')} & "
                f"{ci_str} \\\\"
            )
        if cidx < len(cnames) - 1:
            lines2.append(r"\midrule")

    lines2.extend([
        r"\bottomrule",
        r"\multicolumn{7}{l}{\tiny Note: $^{***}\,q<0.001$, $^{**}\,q<0.01$, $^{*}\,q<0.05$ (paired one-sided Wilcoxon vs.\ Dual-Causal with Benjamini--Hochberg FDR). Bold best, underlined second-best.}",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    (tab_dir / "tab2_main_benchmark.tex").write_text("\n".join(lines2) + "\n")

    # Table 3: Ablation Study (6 variants with mean ± std & Wilcoxon BH-FDR)
    abl = master.get("ablations", {})
    lines3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Component Ablation Study Across Genome-Wide and Essential Perturb-seq Cohorts (10 Seeds $\times$ 8 Targets)}",
        r"\label{tab:ablations}",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\scriptsize",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Cohort & Variant & Cos ($\uparrow$) & Top-10 & Regret ($\downarrow$) & Pear.\ $R$ \\",
        r"\midrule",
    ]
    abl_names = list(abl.keys())
    for aidx, cname in enumerate(abl_names):
        summ = abl[cname]["summary"]
        wfdr = abl[cname].get("wilcoxon_fdr", {})
        pres = [m for m in ABL_ORDER if m in summ]
        best_cos = max(summ[m]["best_cos_mean"] for m in pres) if pres else 0.0
        best_t10 = max(summ[m]["top10_recall_mean"] for m in pres) if pres else 0.0
        best_reg = min(summ[m]["cum_regret_mean"] for m in pres) if pres else 0.0
        best_r = max(summ[m]["heldout_pearson_mean"] for m in pres) if pres else 0.0
        for midx, m in enumerate(pres):
            s = summ[m]
            clbl = _tex_escape(cname) if midx == 0 else ""
            mlbl = rf"\textbf{{{ABL_LABELS[m]}}}" if m == "Dual-Causal" else ABL_LABELS[m]
            cos_v, cos_sd = s["best_cos_mean"], s.get("best_cos_std", 0.0)
            cos_s = rf"\textbf{{{cos_v:.3f}}}" if abs(cos_v - best_cos) < 1e-6 else f"{cos_v:.3f}"
            cos_stars = _sig_stars(float(wfdr[m]["q_best_cos"])) if m in wfdr and "q_best_cos" in wfdr[m] else ""
            cos_cell = rf"{cos_s} $\pm$ {cos_sd:.3f}{cos_stars}"
            t10_v = s["top10_recall_mean"]
            t10_cell = rf"\textbf{{{t10_v:.3f}}}" if abs(t10_v - best_t10) < 1e-6 else f"{t10_v:.3f}"
            reg_v, reg_sd = s["cum_regret_mean"], s.get("cum_regret_std", 0.0)
            reg_s = rf"\textbf{{{reg_v:.2f}}}" if abs(reg_v - best_reg) < 1e-6 else f"{reg_v:.2f}"
            reg_stars = _sig_stars(float(wfdr[m]["q_cum_regret"])) if m in wfdr and "q_cum_regret" in wfdr[m] else ""
            reg_cell = rf"{reg_s} $\pm$ {reg_sd:.2f}{reg_stars}"
            pr_v = s["heldout_pearson_mean"]
            pr_stars = _sig_stars(float(wfdr[m]["q_pearson"])) if m in wfdr and "q_pearson" in wfdr[m] else ""
            pr_s = rf"\textbf{{{pr_v:.3f}}}" if abs(pr_v - best_r) < 1e-6 else f"{pr_v:.3f}"
            pr_cell = f"{pr_s}{pr_stars}"
            lines3.append(
                f"{clbl} & {mlbl} & {cos_cell} & {t10_cell} & {reg_cell} & {pr_cell} \\\\"
            )
        if aidx < len(abl_names) - 1:
            lines3.append(r"\midrule")
    lines3.extend([
        r"\bottomrule",
        r"\multicolumn{6}{l}{\tiny Note: $^{***}\,q<0.001$, $^{**}\,q<0.01$, $^{*}\,q<0.05$ (paired one-sided Wilcoxon vs.\ Dual-Causal, BH-FDR). Bold indicates best per cohort.}",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    (tab_dir / "tab3_ablations.tex").write_text("\n".join(lines3) + "\n")

    # Table 4: Cross-Cell-Line Transfer & Rewiring Diagnostics
    td = master.get("transfer_diagnostics", [])
    lines4 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Cross-Cell-Line Transfer From K562-Ess and Shared-Gene Normalized Operator Rewiring ($\Delta_{\mathrm{rew}}$; Theorem~4)}",
        r"\label{tab:transfer}",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\scriptsize",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Target & Rewire & Rd-1 Scr. & Rd-1 Tr. & Reg.\ Scr. & Reg.\ Tr. \\",
        r"\midrule",
    ]
    for row in td:
        r1_s, r1_t = float(row["round1_scratch_cos"]), float(row["round1_transfer_cos"])
        rg_s, rg_t = float(row["scratch_regret"]), float(row["transfer_regret"])
        r1_s_str = rf"\textbf{{{r1_s:.3f}}}" if r1_s > r1_t else f"{r1_s:.3f}"
        r1_t_str = rf"\textbf{{{r1_t:.3f}}}" if r1_t >= r1_s else f"{r1_t:.3f}"
        rg_s_str = rf"\textbf{{{rg_s:.2f}}}" if rg_s < rg_t else f"{rg_s:.2f}"
        rg_t_str = rf"\textbf{{{rg_t:.2f}}}" if rg_t <= rg_s else f"{rg_t:.2f}"
        lines4.append(
            f"{_tex_escape(str(row['target']))} & {float(row['rewire_rel_l2']):.3f} & "
            f"{r1_s_str} & {r1_t_str} & {rg_s_str} & {rg_t_str} \\\\"
        )
    lines4.extend([
        r"\bottomrule",
        r"\multicolumn{6}{l}{\tiny Scr.: Scratch; Tr.: Transfer. Regret reported over $T=12$ rounds ($\downarrow$).}",
        r"\end{tabular}",
        r"\end{table}",
    ])
    (tab_dir / "tab4_transfer.tex").write_text("\n".join(lines4) + "\n")

    # Table 5: Representative Biological Regulator Discoveries (Seed 1)
    cs = master.get("case_studies", {})
    lines5 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Representative Causal Regulators Discovered Online by Dual-Causal (Seed 1, Unseen Targets, Zero Leakage)}",
        r"\label{tab:case_studies}",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\scriptsize",
        r"\begin{tabular}{lllcc}",
        r"\toprule",
        r"Cohort & Target Program & Top-3 Online-Discovered Regulators & Best Cosine & Oracle Cosine \\",
        r"\midrule",
    ]
    for cname, items in cs.items():
        if not items:
            continue
        ranked_items = sorted(items, key=lambda x: -float(x["best_cos"]))[:2]
        for item in ranked_items:
            tname = str(item["target"])
            top3 = ", ".join(_tex_escape(str(d["pert"])) for d in item["top_discovered"][:3])
            lines5.append(
                f"{_tex_escape(cname)} & {_tex_escape(tname)} & {top3} & "
                f"{float(item['best_cos']):.3f} & {float(item['oracle_cos']):.3f} \\\\"
            )
    lines5.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    (tab_dir / "tab5_case_studies.tex").write_text("\n".join(lines5) + "\n")

    # Table 6: Sensitivity Grid (lambda_0 sweep & Iso-Budget (T, B) frontier)
    sgrid = master.get("sensitivity_grid") or {}
    if sgrid and (sgrid.get("lambda_sweep") or sgrid.get("isobudget_sweep")):
        lines6 = [
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{Sensitivity to Exploration Weight $\lambda_0$ and Iso-Budget Acquisition Schedule $(T, B)$ ({int(sgrid.get('n_seeds', n_seeds))} Seeds $\times$ 8 Targets)}}",
            r"\label{tab:sensitivity}",
            r"\setlength{\tabcolsep}{2.2pt}",
            r"\scriptsize",
            r"\begin{tabular}{llcccc}",
            r"\toprule",
            r"Cohort & Setting & Cos ($\uparrow$) & Top-10 & Regret ($\downarrow$) & Pear.\ $R$ \\",
            r"\midrule",
        ]
        for cname in ("K562-GWPS", "RPE1-Ess"):
            l_rows = [r for r in sgrid.get("lambda_sweep", []) if r.get("cohort") == cname]
            i_rows = [r for r in sgrid.get("isobudget_sweep", []) if r.get("cohort") == cname]
            if not l_rows and not i_rows:
                continue
            combined = [(f"$\\lambda_0={float(r['lambda_0']):.2f}$", r) for r in l_rows] + [
                (f"$T={int(r['n_rounds'])},B={int(r['batch_size'])}$", r) for r in i_rows
            ]
            best_reg = min(float(r["cum_regret_mean"]) for _, r in combined)
            for idx_r, (lbl, r) in enumerate(combined):
                clbl = _tex_escape(cname) if idx_r == 0 else ""
                rg = float(r["cum_regret_mean"])
                rg_s = rf"\textbf{{{rg:.2f}}}" if abs(rg - best_reg) < 1e-6 else f"{rg:.2f}"
                lines6.append(
                    f"{clbl} & {lbl} & {float(r['best_cos_mean']):.3f} & {float(r['top10_recall_mean']):.3f} & "
                    f"{rg_s} & {float(r['heldout_pearson_mean']):.3f} \\\\"
                )
            lines6.append(r"\midrule")
        if lines6[-1] == r"\midrule":
            lines6.pop()
        lines6.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ])
        (tab_dir / "tab6_sensitivity.tex").write_text("\n".join(lines6) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "results" / "dual_causal_master_results.json"),
    )
    parser.add_argument(
        "--stress-results",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "results" / "dual_causal_theory_stress.json"),
    )
    args = parser.parse_args()

    paper_dir = Path(__file__).resolve().parents[1]
    fig_dir = paper_dir / "manuscript" / "figures"
    tab_dir = paper_dir / "manuscript" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    _configure_rc()
    with open(args.results, "r", encoding="utf-8") as fh:
        master = json.load(fh)
    stress = None
    sp_path = Path(args.stress_results)
    if sp_path.exists():
        with open(sp_path, "r", encoding="utf-8") as fh:
            stress = json.load(fh)

    make_fig1_architecture(fig_dir / "fig1_dual_causal_architecture.pdf")
    make_fig2_learning_curves(master, fig_dir / "fig2_learning_regret_curves.pdf")
    make_fig3_pareto_summary(master, fig_dir / "fig3_benchmark_pareto_summary.pdf")
    make_fig4_ablations(master, fig_dir / "fig4_ablation_study.pdf")
    make_fig5_transfer(master, fig_dir / "fig5_cross_cell_line_transfer.pdf")
    make_fig6_diagnostics(master, stress, fig_dir / "fig6_theory_diagnostics.pdf")
    make_fig7_scaling(master, fig_dir / "fig7_gpu_scaling_latency.pdf")
    make_fig8_biological_heatmap(master, fig_dir / "fig8_biological_steering_heatmap.pdf")
    make_tables(master, tab_dir)
    print(f"Generated 8 figures in {fig_dir} and 6 tables in {tab_dir}.")


if __name__ == "__main__":
    main()
