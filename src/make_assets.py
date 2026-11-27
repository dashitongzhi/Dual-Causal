"""Generate all 8 publication-grade vector PDF figures and 5 LaTeX tables for Paper 8 strictly from JSON results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    "DCD-FG": "#E69F00",               # orange
    "Greedy-Exploit": "#56B4E9",       # sky blue
    "Pure-EIG": "#6C757D",             # slate gray
    "Random": "#ADB5BD",               # light gray
}

METHOD_STYLES = {
    "Dual-Causal": ("-", "o", 2.1),
    "Dual-Causal-Transfer": ("--", "s", 1.8),
    "scGPT-Adapter-Active": ("-", "^", 1.35),
    "CPA-Active": ("-.", "v", 1.35),
    "GEARS-Active": (":", "D", 1.35),
    "DCD-FG": ("--", "P", 1.3),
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
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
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


# ==============================================================================
# Figure 1: Closed-Loop Dual-Causal Systems & Network-Motif Architecture
# ==============================================================================
def make_fig1_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.16, 3.25))
    ax.set_xlim(0.0, 10.6)
    ax.set_ylim(0.0, 4.85)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, title, fc, ec, title_c="#111111", tf=6.1):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.11",
            facecolor=fc, edgecolor=ec, linewidth=1.25, zorder=2,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.11, title, ha="center", va="top",
                fontsize=tf, fontweight="bold", color=title_c, zorder=3)

    def arrow(x1, y1, x2, y2, label="", rad=0.0, color="#333333", lx=None, ly=None, fs=5.5, ls="-"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.6,head_width=2.8",
            linewidth=1.15, linestyle=ls, color=color, zorder=4,
        )
        ax.add_patch(arr)
        if label:
            tx = lx if lx is not None else 0.5 * (x1 + x2)
            ty = ly if ly is not None else 0.5 * (y1 + y2)
            ax.text(
                tx, ty, label, ha="center", va="center", fontsize=fs, color=color,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.90), zorder=5,
            )

    # Top row main pipeline (y: 1.90 -> 3.85)
    box(0.15, 1.90, 2.15, 1.95, "1. Zero-Leakage Prior", "#EEF4FB", "#2B6CB0")
    # Embedded pathway + RFF mini matrix inside Block 1
    rng = np.random.default_rng(7)
    mat = rng.uniform(0.15, 0.95, size=(4, 5))
    for r_i in range(4):
        for c_i in range(5):
            col = "#2B6CB0" if c_i < 3 else "#4299E1"
            ax.add_patch(FancyBboxPatch(
                (0.42 + c_i * 0.30, 2.90 + r_i * 0.14), 0.24, 0.10,
                boxstyle="round,pad=0.01", facecolor=col, alpha=float(mat[r_i, c_i]), edgecolor="none", zorder=3
            ))
    ax.text(1.22, 2.38,
            "Enrichr 32-D SVD + deg\n" + r"$+ 2$-scale orth. RFF $\psi(\phi)$" + "\n" + r"$\phi_i \in \mathbb{R}^{56}$ (zero $Y$ leak)",
            ha="center", va="center", fontsize=5.2, color="#1A202C", linespacing=1.22, zorder=3)

    box(2.70, 1.90, 2.55, 1.95, "2. Cyclic SCM & EB Posterior", "#FFF5EB", "#D55E00")
    # Embedded 4-node directed cyclic feedback motif inside Block 2
    nodes = [(3.20, 3.30), (3.85, 3.35), (3.85, 2.86), (3.20, 2.86)]
    for nx, ny in nodes:
        ax.add_patch(Circle((nx, ny), 0.11, facecolor="#FBD38D", edgecolor="#D55E00", lw=1.0, zorder=4))
    for (x1, y1), (x2, y2), rad in [
        ((3.31, 3.32), (3.74, 3.35), 0.18),
        ((3.85, 3.24), (3.85, 2.97), 0.0),
        ((3.74, 2.86), (3.31, 2.86), 0.0),
        ((3.20, 2.97), (3.20, 3.19), 0.0),
        ((3.74, 3.28), (3.31, 3.25), 0.22),
    ]:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.85, color="#9C4221", zorder=5))
    # Spectral radius disk icon next to cyclic motif
    ax.add_patch(Circle((4.65, 3.10), 0.26, facecolor="#FFF", edgecolor="#C05621", ls="--", lw=0.85, zorder=3))
    ax.add_patch(Circle((4.65, 3.10), 0.18, facecolor="#FEEBC8", edgecolor="#D55E00", lw=0.85, zorder=3))
    ax.text(4.65, 3.10, r"$\rho\leq .72$", ha="center", va="center", fontsize=4.1, color="#7B341E", zorder=4)
    ax.text(3.98, 2.30,
            "4-fold 2SLS + LOO-GCV EB:\n" + r"$\Theta_t = (I-W_t)^{-1}\tilde{B}_t,\ V_t^{-1}$",
            ha="center", va="center", fontsize=5.2, color="#1A202C", linespacing=1.24, zorder=3)

    box(5.65, 1.90, 2.55, 1.95, "3. Submodular Dual Control", "#EDF7F2", "#009E73")
    # Embedded confidence ellipsoid & steering target cone inside Block 3
    ax.add_patch(Ellipse((6.45, 3.12), 0.72, 0.34, angle=24, facecolor="#C6F6D5", edgecolor="#009E73", lw=1.0, zorder=3))
    ax.add_patch(FancyArrowPatch((6.10, 2.95), (6.88, 3.30), arrowstyle="-|>,head_length=3.5,head_width=2.2", lw=1.1, color="#00664B", zorder=4))
    ax.text(6.95, 3.34, r"$y^\star$", fontsize=5.5, color="#00664B", fontweight="bold", zorder=4)
    # Orthogonal batch diversity bars
    for bi, h_b in enumerate((0.40, 0.32, 0.26, 0.20)):
        ax.add_patch(FancyBboxPatch((7.22 + bi * 0.18, 2.86), 0.12, h_b, boxstyle="round,pad=0.01",
                                    facecolor="#009E73", alpha=0.85 - 0.14 * bi, edgecolor="none", zorder=3))
    ax.text(6.92, 2.32,
            r"$\max_{|S|=B} U_{\mathrm{ctrl}}(S;y^\star)+\lambda_t I(S;\Theta|D_t)$" + "\n"
            + r"Woodbury $(1-1/e)$ & decay $\lambda_t$",
            ha="center", va="center", fontsize=5.15, color="#1A202C", linespacing=1.24, zorder=3)

    box(8.60, 1.90, 1.85, 1.95, "4. Perturb-seq Oracle", "#F9EEF7", "#9B2C7B")
    # Embedded assay plate grid icon inside Block 4
    for r_i in range(3):
        for c_i in range(4):
            hit = (r_i, c_i) in ((0, 2), (1, 1), (2, 3))
            ax.add_patch(Circle((9.00 + c_i * 0.34, 2.90 + r_i * 0.24), 0.075,
                                facecolor="#9B2C7B" if hit else "#E9D8FD", edgecolor="#702459", lw=0.6, zorder=3))
    ax.text(9.52, 2.28,
            "Screen batch " + r"$S_t,\ |S_t|=B$" + "\n" + r"Noisy readout $y_i \in \mathbb{R}^{256}$",
            ha="center", va="center", fontsize=5.15, color="#1A202C", linespacing=1.24, zorder=3)

    # Bottom boxes (y: 0.18 -> 1.40)
    box(2.35, 0.18, 3.00, 1.20, "Cross-Cell-Line EB Transfer", "#F7FAFC", "#4A5568", tf=5.9)
    ax.text(3.85, 0.65,
            r"Source $(\Theta_{\mathrm{src}}, V_{\mathrm{src}})$ decay $\kappa_t \propto \frac{c_{\mathrm{sim}}^{+}}{1+(n_t/n_0)^2}$" + "\n"
            + r"Bounded by rewiring $\|\Theta_{\mathrm{tgt}}-\Theta_{\mathrm{src}}\|_F$",
            ha="center", va="center", fontsize=5.1, color="#2D3748", linespacing=1.25, zorder=3)

    box(5.65, 0.18, 4.80, 1.20, "Closed-Loop Theoretical Guarantees (Theorems 1-4)", "#FDFBE8", "#B7791F", tf=5.9)
    ax.text(8.05, 0.65,
            r"T1: Resolvent $O(r/t)$ contraction  |  T2: $(1-1/e)$ Woodbury $O(BNr)$" + "\n"
            + r"T3: $O(\sqrt{T\ln T})$ steering regret  |  T4: Transfer bias-variance bound",
            ha="center", va="center", fontsize=5.1, color="#744210", linespacing=1.25, zorder=3)

    arrow(2.34, 2.88, 2.66, 2.88)
    arrow(5.29, 2.88, 5.61, 2.88, r"$\Theta_t, V_t^{-1}$", lx=5.45, ly=3.20, fs=4.9)
    arrow(8.24, 2.88, 8.56, 2.88, r"$S_t$", lx=8.40, ly=3.14, fs=5.1)
    arrow(3.98, 1.43, 3.98, 1.86, r"$B_0^{\mathrm{eff}}, V_0^{\mathrm{eff}}$", lx=3.32, ly=1.64, fs=5.2)

    # Orthogonal top closed-loop feedback path in open sky
    ax.plot([9.52, 9.52, 3.98], [3.90, 4.44, 4.44], linestyle="--", linewidth=1.25, color="#9B2C7B", zorder=4)
    arrow(3.98, 4.44, 3.98, 3.91, ls="--", color="#9B2C7B")
    ax.text(6.75, 4.62, r"Closed-loop interventional feedback: $D_{t+1} = D_t \cup \{(i, y_i) : i \in S_t\}$",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color="#9B2C7B",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.95), zorder=5)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 2: Multi-Cohort Closed-Loop Cosine & Regret Reduction Curves
# ==============================================================================
def make_fig2_learning_curves(master: Dict, out_path: Path) -> None:
    cohorts = list(master["main_benchmark"].keys())
    n_c = len(cohorts)
    fig, axes = plt.subplots(2, n_c, figsize=(7.16, 3.80), sharex="col")
    if n_c == 1:
        axes = axes[:, None]

    plot_methods = [m for m in METHOD_ORDER if m != "Dual-Causal-Transfer"]

    for col, cname in enumerate(cohorts):
        curves = master["main_benchmark"][cname]["curves"]
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        ax_top.set_title(cname, fontsize=7.6, fontweight="bold", pad=4)

        rand_curve = curves.get("Random", [])
        rand_reg = np.array([r["cum_regret_mean"] for r in rand_curve], dtype=float) if rand_curve else None

        for m in reversed(plot_methods):
            if m not in curves:
                continue
            crows = curves[m]
            x = np.array([r["round"] for r in crows], dtype=float)
            cos_m = np.array([r["best_cos_mean"] for r in crows], dtype=float)
            reg_m = np.array([r["cum_regret_mean"] for r in crows], dtype=float)
            n_runs = max(1.0, float(master["main_benchmark"][cname]["summary"][m]["n_runs"]))
            cos_se = np.array([r["best_cos_std"] for r in crows], dtype=float) / np.sqrt(n_runs)
            reg_se = np.array([r["cum_regret_std"] for r in crows], dtype=float) / np.sqrt(n_runs)

            reg_red = (rand_reg[: len(reg_m)] - reg_m) if rand_reg is not None else -reg_m

            ls, mk, lw = METHOD_STYLES[m]
            col_c = METHOD_COLORS[m]
            zord = 10 if m == "Dual-Causal" else 3
            ax_top.plot(x, cos_m, linestyle=ls, marker=mk, markersize=2.3, linewidth=lw,
                        color=col_c, label=METHOD_LABELS[m], zorder=zord, alpha=0.98 if m == "Dual-Causal" else 0.78)
            ax_bot.plot(x, reg_red, linestyle=ls, marker=mk, markersize=2.3, linewidth=lw,
                        color=col_c, zorder=zord, alpha=0.98 if m == "Dual-Causal" else 0.78)
            if m == "Dual-Causal":
                ax_top.fill_between(x, cos_m - cos_se, cos_m + cos_se, color=col_c, alpha=0.16, zorder=2)
                ax_bot.fill_between(x, reg_red - reg_se, reg_red + reg_se, color=col_c, alpha=0.14, zorder=2)

        ax_bot.axhline(0.0, color="#666666", linewidth=0.7, linestyle=":")
        ax_top.tick_params(axis="both", labelsize=6.2)
        ax_bot.tick_params(axis="both", labelsize=6.2)
        ax_bot.set_xlabel("Round", fontsize=6.8)
        if col == 0:
            ax_top.set_ylabel(r"Best Cosine ($\uparrow$)", fontsize=7.0)
            ax_bot.set_ylabel(r"$\Delta$ Regret vs. Rand. ($\uparrow$)", fontsize=7.0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    order_idx = [labels.index(METHOD_LABELS[m]) for m in plot_methods if METHOD_LABELS[m] in labels]
    fig.legend(
        [handles[i] for i in order_idx],
        [labels[i] for i in order_idx],
        loc="lower center",
        bbox_to_anchor=(0.51, -0.02),
        ncol=4,
        frameon=False,
        fontsize=6.6,
        columnspacing=1.2,
    )
    fig.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.17, wspace=0.42, hspace=0.18)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 3: Cross-Cohort Recall, BH-FDR Matrix & Discovery-Control Pareto
# ==============================================================================
def make_fig3_pareto_summary(master: Dict, out_path: Path) -> None:
    cohorts = list(master["main_benchmark"].keys())
    methods = [m for m in METHOD_ORDER if m != "Dual-Causal-Transfer"]
    baselines = [m for m in methods if m != "Dual-Causal"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.72), gridspec_kw={"width_ratios": [1.15, 0.95, 1.05]})

    # Panel A: Grouped bar chart of Top-10 Regulator Recall
    x = np.arange(len(cohorts))
    width = 0.095
    offsets = np.linspace(-0.5 * (len(methods) - 1), 0.5 * (len(methods) - 1), len(methods)) * width
    for i, m in enumerate(methods):
        vals = [
            master["main_benchmark"][c]["summary"][m]["top10_recall_mean"]
            for c in cohorts if m in master["main_benchmark"][c]["summary"]
        ]
        if len(vals) == len(cohorts):
            ax1.bar(x + offsets[i], vals, width=width * 0.90, color=METHOD_COLORS[m],
                    label=METHOD_LABELS[m], edgecolor="white", linewidth=0.25, zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cohorts, rotation=24, ha="right", fontsize=6.3)
    ax1.set_ylabel(r"Top-10 Recall ($\uparrow$)", fontsize=7.2)
    ax1.set_title("(a) Top-10 Regulator Recall", fontsize=7.8, fontweight="bold")

    # Panel B: Paired Wilcoxon BH-FDR -log10(q) Matrix on Regret Reduction
    mat_q = np.zeros((len(cohorts), len(baselines)), dtype=float)
    q_txt = [["" for _ in baselines] for _ in cohorts]
    for ci, cname in enumerate(cohorts):
        wfdr = master["main_benchmark"][cname].get("wilcoxon_fdr", {})
        for bi, bm in enumerate(baselines):
            qv = float(wfdr.get(bm, {}).get("q_cum_regret", 1.0))
            val = float(np.clip(-np.log10(max(qv, 1e-10)), 0.0, 6.0))
            mat_q[ci, bi] = val
            q_txt[ci][bi] = "***" if qv < 0.001 else ("**" if qv < 0.01 else ("*" if qv < 0.05 else "ns"))

    im = ax2.imshow(mat_q, cmap="YlOrRd", vmin=0.0, vmax=5.5, aspect="auto")
    ax2.set_xticks(np.arange(len(baselines)))
    ax2.set_xticklabels([METHOD_SHORT[b] for b in baselines], rotation=28, ha="right", fontsize=6.1)
    ax2.set_yticks(np.arange(len(cohorts)))
    ax2.set_yticklabels(cohorts, fontsize=6.3)
    ax2.grid(False)
    for ci in range(len(cohorts)):
        for bi in range(len(baselines)):
            v = mat_q[ci, bi]
            ax2.text(bi, ci, q_txt[ci][bi], ha="center", va="center",
                     fontsize=5.8, fontweight="bold" if "*" in q_txt[ci][bi] else "normal",
                     color="white" if v > 3.2 else "#111111")
    ax2.set_title(r"(b) Regret FDR ($-\log_{10} q$)", fontsize=7.8, fontweight="bold")

    # Panel C: Discovery vs. Control Pareto Frontier with 2D SEM crosshairs
    pts = []
    for m in methods:
        pears, reg_reds = [], []
        for c in cohorts:
            summ = master["main_benchmark"][c]["summary"]
            if m not in summ:
                continue
            r_rand = summ["Random"]["cum_regret_mean"] + 1e-8
            pears.append(summ[m]["heldout_pearson_mean"])
            reg_reds.append(100.0 * (r_rand - summ[m]["cum_regret_mean"]) / r_rand)
        if not pears:
            continue
        mp, sp = float(np.mean(pears)), float(np.std(pears) / np.sqrt(len(pears)))
        mr, sr = float(np.mean(reg_reds)), float(np.std(reg_reds) / np.sqrt(len(reg_reds)))
        _, mk, _ = METHOD_STYLES[m]
        sz = 110 if m == "Dual-Causal" else 52
        ax3.errorbar(mp, mr, xerr=sp, yerr=sr, fmt="none", ecolor=METHOD_COLORS[m],
                     elinewidth=0.7, alpha=0.45, zorder=4)
        ax3.scatter(mp, mr, s=sz, color=METHOD_COLORS[m], marker=mk,
                    edgecolors="black" if m == "Dual-Causal" else "white", linewidths=0.75, zorder=6)
        pts.append((m, mp, mr))

    if pts:
        xs_all = [p[1] for p in pts]
        ys_all = [p[2] for p in pts]
        xr = max(1e-6, max(xs_all) - min(xs_all))
        yr = max(1e-6, max(ys_all) - min(ys_all))
        ax3.set_xlim(min(xs_all) - 0.18 * xr, max(xs_all) + 0.24 * xr)
        ax3.set_ylim(min(ys_all) - 0.16 * yr, max(ys_all) + 0.20 * yr)
        xl, xh = ax3.get_xlim()
        yl, yh = ax3.get_ylim()
        pos = np.array([[(p[1] - xl) / (xh - xl), (p[2] - yl) / (yh - yl)] for p in pts], dtype=float)
        orig = pos.copy()
        for idx_p, (pm, _, _) in enumerate(pts):
            pos[idx_p, 1] += 0.10 if pm == "Dual-Causal" else (-0.09 if pm in ("scGPT-Adapter-Active", "Pure-EIG") else 0.07)
        for _ in range(180):
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    diff = pos[i] - pos[j]
                    if abs(diff[0]) < 0.29 and abs(diff[1]) < 0.14:
                        sx = 0.010 * (1.0 if diff[0] >= 0 else -1.0)
                        sy = 0.014 * (1.0 if diff[1] >= 0 else -1.0)
                        pos[i, 0] += sx; pos[j, 0] -= sx
                        pos[i, 1] += sy; pos[j, 1] -= sy
                d_self = pos[i] - orig[i]
                if np.hypot(d_self[0], d_self[1]) < 0.095:
                    pos[i, 1] += 0.012 if d_self[1] >= 0 else -0.012
                pos[i, 0] = np.clip(pos[i, 0], 0.14, 0.85)
                pos[i, 1] = np.clip(pos[i, 1], 0.08, 0.92)
        for (m, mp, mr), (nx, ny) in zip(pts, pos):
            ax3.annotate(
                METHOD_SHORT[m], (mp, mr), xytext=(xl + nx * (xh - xl), yl + ny * (yh - yl)),
                ha="center", va="center", fontsize=5.8,
                fontweight="bold" if m == "Dual-Causal" else "normal",
                color=METHOD_COLORS[m] if m == "Dual-Causal" else "#222222",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#888888", shrinkA=2, shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.78),
                zorder=7,
            )

    ax3.set_xlabel(r"Mean Held-Out Pearson $R$ ($\uparrow$)", fontsize=7.0)
    ax3.set_ylabel("Regret Red. vs. Rand. (%) ($\\uparrow$)", fontsize=7.0)
    ax3.set_title("(c) Discovery-Control Pareto", fontsize=7.8, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.50, -0.03),
               ncol=4, frameon=False, fontsize=6.4, columnspacing=1.0)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.28, wspace=0.33)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 4: 6-Variant Component Ablation Study
# ==============================================================================
def make_fig4_ablations(master: Dict, out_path: Path) -> None:
    abl_data = master.get("ablations", {})
    cohorts = list(abl_data.keys())
    if not cohorts:
        return

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.55))
    metrics = [
        ("top10_recall", r"Top-10 Recall ($\uparrow$)"),
        ("heldout_pearson", r"Held-Out Pearson $R$ ($\uparrow$)"),
        ("cum_regret", r"Cum. Regret ($\downarrow$)"),
    ]
    present_variants = [m for m in ABL_ORDER if any(m in abl_data[c]["summary"] for c in cohorts)]
    x = np.arange(len(cohorts))
    width = min(0.145, 0.80 / max(1, len(present_variants)))
    offsets = np.linspace(-0.5 * (len(present_variants) - 1), 0.5 * (len(present_variants) - 1), len(present_variants)) * width

    for ax, (mk, mlabel) in zip(axes, metrics):
        for i, m in enumerate(present_variants):
            vals = [abl_data[c]["summary"][m][f"{mk}_mean"] for c in cohorts if m in abl_data[c]["summary"]]
            errs = [
                abl_data[c]["summary"][m][f"{mk}_std"] / np.sqrt(max(1.0, abl_data[c]["summary"][m]["n_runs"]))
                for c in cohorts if m in abl_data[c]["summary"]
            ]
            if len(vals) == len(cohorts):
                ax.bar(x + offsets[i], vals, width=width * 0.90, yerr=errs, capsize=1.3,
                       color=ABL_COLORS[m], label=ABL_LABELS[m], edgecolor="white", linewidth=0.35,
                       error_kw={"elinewidth": 0.65})
        ax.set_xticks(x)
        ax.set_xticklabels(cohorts, fontsize=6.8)
        ax.set_ylabel(mlabel, fontsize=7.1)

    axes[0].set_title("(a) Regulator Hit Recall", fontsize=7.8, fontweight="bold")
    axes[1].set_title("(b) Out-of-Sample Causal Prediction", fontsize=7.8, fontweight="bold")
    axes[2].set_title("(c) Closed-Loop Intervention Regret", fontsize=7.8, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.04),
               ncol=6, frameon=False, fontsize=6.1, columnspacing=0.8)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.86, bottom=0.23, wspace=0.30)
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

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.52))

    # Panel A: Round-1 cold-start cosine gain
    tgts = [row["target"] for row in td]
    x = np.arange(len(tgts))
    w = 0.33
    gap = 0.04
    r1_scr = [row["round1_scratch_cos"] for row in td]
    r1_tr = [row["round1_transfer_cos"] for row in td]
    ax1.bar(x - w / 2 - gap / 2, r1_scr, width=w, color="#6C757D", label="Scratch", zorder=3)
    ax1.bar(x + w / 2 + gap / 2, r1_tr, width=w, color="#D55E00", label="Transfer (K562 Warm-Start)", zorder=3)
    for i, (s_v, t_v) in enumerate(zip(r1_scr, r1_tr)):
        ax1.text(x[i] - w / 2 - gap / 2 - 0.03, s_v + 0.003, f"{s_v:.3f}", ha="center", va="bottom", fontsize=5.4)
        ax1.text(x[i] + w / 2 + gap / 2 + 0.03, t_v + 0.003, f"{t_v:.3f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#8B2500")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tgts, fontsize=6.6)
    ax1.set_ylim(0.0, max(max(r1_scr), max(r1_tr)) * 1.20)
    ax1.set_ylabel(r"Round-1 Best Cosine ($\uparrow$)", fontsize=7.1)
    ax1.set_title("(a) Cold-Start Cosine Gain", fontsize=7.8, fontweight="bold")

    # Panel B: Multi-round Regret Savings trajectory (Scratch - Transfer) over rounds t=1..12
    t_colors = ["#0072B2", "#009E73", "#CC79A7"]
    for col_c, row in zip(t_colors, td):
        tgt = row["target"]
        curves = master["main_benchmark"][tgt]["curves"]
        if "Dual-Causal" in curves and "Dual-Causal-Transfer" in curves:
            c_scr = np.array([r["cum_regret_mean"] for r in curves["Dual-Causal"]], dtype=float)
            c_tr = np.array([r["cum_regret_mean"] for r in curves["Dual-Causal-Transfer"]], dtype=float)
            rds = np.array([r["round"] for r in curves["Dual-Causal"]], dtype=float)
            ax2.plot(rds, c_scr - c_tr, "-o", markersize=2.5, linewidth=1.45, color=col_c, label=tgt)
    ax2.axhline(0.0, color="#444444", linestyle=":", linewidth=0.8)
    ax2.set_xlabel("Round", fontsize=7.0)
    ax2.set_ylabel(r"$\mathrm{Reg}_{\mathrm{Scr}}(t) - \mathrm{Reg}_{\mathrm{Tr}}(t)$", fontsize=7.0)
    ax2.set_title("(b) Closed-Loop Regret Trajectory", fontsize=7.8, fontweight="bold")
    ax2.legend(frameon=False, fontsize=6.0, loc="best")

    # Panel C: Rewiring distance vs final Regret Savings
    rew = [row["rewire_rel_l2"] for row in td]
    reg_delta = [row["scratch_regret"] - row["transfer_regret"] for row in td]
    ax3.scatter(rew, reg_delta, s=68, color="#0072B2", edgecolor="black", linewidth=0.7, zorder=4)
    for r_x, d_y, name in zip(rew, reg_delta, tgts):
        dx, dy = (-6, 6) if r_x > np.mean(rew) else (6, 6)
        ha_align = "right" if r_x > np.mean(rew) else "left"
        ax3.annotate(name, (r_x, d_y), xytext=(dx, dy), textcoords="offset points",
                     ha=ha_align, fontsize=6.4, fontweight="bold")
    if len(rew) >= 2:
        coef = np.polyfit(rew, reg_delta, 1)
        xs = np.linspace(min(rew) * 0.97, max(rew) * 1.03, 40)
        ax3.plot(xs, coef[0] * xs + coef[1], linestyle="--", color="#D55E00", linewidth=1.1)
    ax3.axhline(0.0, color="#666666", linewidth=0.8, linestyle=":")
    xr_s = max(1e-4, max(rew) - min(rew))
    yr_s = max(0.1, max(reg_delta) - min(reg_delta))
    ax3.set_xlim(min(rew) - 0.16 * xr_s, max(rew) + 0.18 * xr_s)
    ax3.set_ylim(min(min(reg_delta), 0.0) - 0.25 * yr_s, max(max(reg_delta), 0.0) + 0.35 * yr_s)
    ax3.set_xlabel(r"Shared-Gene Norm. Rewiring $\Delta_{\mathrm{rew}}$", fontsize=6.8)
    ax3.set_ylabel("Final Regret Savings", fontsize=7.0)
    ax3.set_title("(c) Rewiring Bound (Theorem 4)", fontsize=7.8, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.20, -0.04),
               ncol=2, frameon=False, fontsize=6.3)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.25, wspace=0.34)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 6: Theorems 1-3 Empirical Contraction, Calibration, and Spectrum
# ==============================================================================
def make_fig6_diagnostics(master: Dict, out_path: Path) -> None:
    cohorts = list(master["main_benchmark"].keys())
    rep_cohorts = [c for c in ("K562-GWPS", "RPE1-Ess", "Jurkat-Ess", "HepG2-Ess") if c in cohorts]
    if not rep_cohorts:
        rep_cohorts = cohorts

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.38))
    c_palette = ["#D55E00", "#0072B2", "#009E73", "#CC79A7"]

    r = np.array([1.0])
    for col, cname in zip(c_palette, rep_cohorts):
        crows = master["main_benchmark"][cname]["curves"]["Dual-Causal"]
        r = np.array([row["round"] for row in crows], dtype=float)
        tr_inv = np.array([row.get("tr_Vt_inv_mean", 0.0) for row in crows], dtype=float)
        ci95 = np.array([row["ci95_cov_mean"] for row in crows], dtype=float)
        rho_w = np.array([row.get("rho_w_mean", 0.0) for row in crows], dtype=float)

        axes[0].plot(r, tr_inv / max(1e-8, tr_inv[0]), "-o", markersize=2.4, linewidth=1.45, color=col, label=cname)
        axes[1].plot(r, ci95, "-s", markersize=2.4, linewidth=1.45, color=col, label=cname)
        axes[2].plot(r, rho_w, "-^", markersize=2.4, linewidth=1.45, color=col, label=cname)

    # Reference O(1/t) decay guide in Panel A
    ref_curve = 1.0 / np.maximum(1.0, r)
    axes[0].plot(r, ref_curve, linestyle=":", linewidth=1.0, color="#333333", label=r"$1/t$ ref.")
    axes[0].set_title(r"(a) Posterior Contraction ($\mathrm{tr}(V_t^{-1})/\mathrm{tr}(V_1^{-1})$)", fontsize=7.4, fontweight="bold")
    axes[0].set_xlabel("Round")
    axes[0].set_ylabel("Norm. Epistemic Trace")

    axes[1].axhspan(0.93, 0.97, color="#E2E8F0", alpha=0.55, zorder=0)
    axes[1].axhline(0.95, color="#111111", linestyle="--", linewidth=1.05)
    axes[1].text(float(r[-1]) - 0.2, 0.932, "Nominal 0.95", fontsize=5.8, color="#111111", ha="right", va="top")
    axes[1].set_ylim(0.84, 1.015)
    axes[1].set_title("(b) 95% Credible Interval Coverage", fontsize=7.4, fontweight="bold")
    axes[1].set_xlabel("Round")
    axes[1].set_ylabel("Empirical Coverage")

    axes[2].axhline(0.72, color="#8B0000", linestyle="--", linewidth=1.05)
    axes[2].text(float(r[0]), 0.735, r"Stability cap $\rho_{\max}=0.72$", fontsize=5.8, color="#8B0000", va="bottom")
    axes[2].set_ylim(-0.02, 0.81)
    axes[2].set_title(r"(c) Cyclic Coupling Spectrum $\|M_t\|_2$", fontsize=7.4, fontweight="bold")
    axes[2].set_xlabel("Round")
    axes[2].set_ylabel(r"Spectral Norm $\rho(M_t)$")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.04),
               ncol=5, frameon=False, fontsize=6.4)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.25, wspace=0.30)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 7: Single-GPU Scaling Latency, Peak VRAM & Sensitivity Frontier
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
    lam_rows = [r for r in sgrid.get("lambda_sweep", []) if r.get("cohort") == "K562-GWPS"]
    iso_rows = [r for r in sgrid.get("isobudget_sweep", []) if r.get("cohort") == "K562-GWPS"]
    has_panel_c = bool(lam_rows or iso_rows)

    if has_panel_c:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.38))
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.35))

    for m in methods:
        ls, mk, lw = METHOD_STYLES[m]
        ms_vals = np.array([row.get(f"{m}_ms", 0.0) for row in sc], dtype=float)
        vram_vals = np.array([row.get(f"{m}_vram_mb", 0.0) for row in sc], dtype=float)
        ax1.plot(ns, np.maximum(ms_vals, 0.1), linestyle=ls, marker=mk, markersize=3.1, linewidth=lw,
                 color=METHOD_COLORS[m], label=METHOD_LABELS[m])
        ax2.plot(ns, vram_vals, linestyle=ls, marker=mk, markersize=3.1, linewidth=lw,
                 color=METHOD_COLORS[m], label=METHOD_LABELS[m])

    last = sc[-1]
    dc_ms = max(0.1, float(last.get("Dual-Causal_ms", 1.0)))
    gears_ms = float(last.get("GEARS-Active_ms", 1.0))
    scgpt_ms = float(last.get("scGPT-Adapter-Active_ms", 1.0))
    ax1.set_yscale("log")
    ax1.set_ylim(21.0, max(320.0, scgpt_ms * 1.32))
    ax1.annotate(
        f"Dual-Causal: {dc_ms:.1f} ms\n({gears_ms / dc_ms:.1f}x vs GEARS, {scgpt_ms / dc_ms:.1f}x vs scGPT)",
        xy=(ns[-1], dc_ms), xytext=(ns[-1] * 0.10, 24.5),
        fontsize=5.0, fontweight="bold", color="#8B2500",
        arrowprops=dict(arrowstyle="->", lw=0.75, color="#8B2500"),
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFF5EB", ec="#D55E00", lw=0.6),
    )

    ax1.set_xlabel(r"Intervention Pool Size $N$", fontsize=6.8)
    ax1.set_ylabel("Round Time (ms, log)", fontsize=6.8)
    ax1.set_title(f"(a) {gpu_name} Round Latency", fontsize=7.4, fontweight="bold")

    ax2.set_xlabel(r"Intervention Pool Size $N$", fontsize=6.8)
    ax2.set_ylabel("Peak GPU VRAM (MB)", fontsize=6.8)
    ax2.set_title(f"(b) {gpu_name} Peak VRAM", fontsize=7.4, fontweight="bold")

    if has_panel_c:
        if lam_rows:
            lam_sorted = sorted(lam_rows, key=lambda r: float(r["lambda_0"]))
            xs_l = np.arange(len(lam_sorted))
            ys_l = np.array([float(r["cum_regret_mean"]) for r in lam_sorted])
            se_l = np.array([float(r["cum_regret_std"]) / np.sqrt(max(1.0, float(r["n_runs"]))) for r in lam_sorted])
            ax3.errorbar(xs_l, ys_l, yerr=se_l, fmt="-o", markersize=3.2, capsize=1.8, elinewidth=0.8,
                         linewidth=1.45, color="#D55E00", label=r"$\lambda_0$ sweep")
            ax3.set_xticks(xs_l)
            ax3.set_xticklabels([f"{float(r['lambda_0']):.2g}" for r in lam_sorted], fontsize=5.8)
            ax3.set_xlabel(r"Bottom: Dual Weight $\lambda_0$ (Top: Batch $B$)", fontsize=6.6)
        if iso_rows:
            iso_sorted = sorted(iso_rows, key=lambda r: int(r["batch_size"]))
            ax3_top = ax3.twiny()
            ax3_top.grid(False)
            xs_i = np.linspace(0.3, max(1.0, len(lam_rows) - 1.3), len(iso_sorted))
            ys_i = np.array([float(r["cum_regret_mean"]) for r in iso_sorted])
            se_i = np.array([float(r["cum_regret_std"]) / np.sqrt(max(1.0, float(r["n_runs"]))) for r in iso_sorted])
            ax3_top.errorbar(xs_i, ys_i, yerr=se_i, fmt="--s", markersize=3.0, capsize=1.6, elinewidth=0.8,
                             linewidth=1.25, color="#0072B2", label=r"Iso-budget $(T,B)$")
            ax3_top.set_xlim(ax3.get_xlim())
            ax3_top.set_xticks(xs_i)
            ax3_top.set_xticklabels([f"{int(r['batch_size'])}" for r in iso_sorted], fontsize=5.8, color="#0072B2")
            ax3_top.tick_params(axis="x", colors="#0072B2", pad=1)
        ax3.set_ylabel(r"K562-GWPS Regret ($\downarrow$)", fontsize=6.8)
        ax3.set_title(r"(c) $\lambda_0$ & Iso-Budget $(T, B)$", fontsize=7.4, fontweight="bold", pad=12)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.04),
               ncol=5, frameon=False, fontsize=6.2)
    if has_panel_c:
        fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.25, wspace=0.37)
    else:
        fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.25, wspace=0.27)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# Figure 8: Real Hallmark Target Signature Steering Heatmaps (New!)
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
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.16, 1.70 * nrows))
    axes_arr = np.atleast_1d(axes).ravel()

    last_im = None
    for idx, cname in enumerate(chosen[: len(axes_arr)]):
        ax = axes_arr[idx]
        prof = sp[cname]
        genes = prof["genes"]
        rows = [
            np.asarray(prof["target_vec"], dtype=float),
            np.asarray(prof["oracle_vec"], dtype=float),
            np.asarray(prof["dc_vec1"], dtype=float),
            np.asarray(prof["dc_vec2"], dtype=float),
        ]
        rlabels = [
            r"Target $y^\star$",
            f"Oracle: {prof['oracle_pert']} ({prof['oracle_cos']:.2f})",
            f"DC #1: {prof['dc_pert1']} ({prof['dc_cos1']:.2f})",
            f"DC #2: {prof['dc_pert2']} ({prof['dc_cos2']:.2f})",
        ]
        if "rand_vec" in prof:
            rows.append(np.asarray(prof["rand_vec"], dtype=float))
            rlabels.append(f"Rand: {prof['rand_pert']} ({prof['rand_cos']:.2f})")

        # Row-normalize by max(|row|) so directional alignment (activation/repression) compares cleanly
        mat = np.stack([rw / max(1e-6, float(np.max(np.abs(rw)))) for rw in rows], axis=0)
        last_im = ax.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(len(genes)))
        ax.set_xticklabels(genes, rotation=32, ha="right", fontsize=5.5)
        ax.set_yticks(np.arange(len(rlabels)))
        ax.set_yticklabels(rlabels, fontsize=5.6)
        ax.grid(False)
        ax.set_title(f"{cname}: {prof['target_name']}", fontsize=6.8, fontweight="bold", pad=3)

    for j in range(len(chosen), len(axes_arr)):
        axes_arr[j].axis("off")

    if last_im is not None:
        cbar_ax = fig.add_axes([0.935, 0.16, 0.014, 0.72])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label(r"Norm. Readout ($\Delta y$)", fontsize=6.4)
        cbar.ax.tick_params(labelsize=6.0)

    fig.subplots_adjust(left=0.20, right=0.905, top=0.91, bottom=0.16, wspace=0.62, hspace=0.45)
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
    print(f"Generated 8 figures in {fig_dir if 'fig_dir' in locals() else tab_dir.parent / 'figures'} and tables in {tab_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "results" / "dual_causal_master_results.json"),
    )
    args = parser.parse_args()

    paper_dir = Path(__file__).resolve().parents[1]
    fig_dir = paper_dir / "manuscript" / "figures"
    tab_dir = paper_dir / "manuscript" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    _configure_rc()
    with open(args.results, "r") as fh:
        master = json.load(fh)

    make_fig1_architecture(fig_dir / "fig1_dual_causal_architecture.pdf")
    make_fig2_learning_curves(master, fig_dir / "fig2_learning_regret_curves.pdf")
    make_fig3_pareto_summary(master, fig_dir / "fig3_benchmark_pareto_summary.pdf")
    make_fig4_ablations(master, fig_dir / "fig4_ablation_study.pdf")
    make_fig5_transfer(master, fig_dir / "fig5_cross_cell_line_transfer.pdf")
    make_fig6_diagnostics(master, fig_dir / "fig6_theory_diagnostics.pdf")
    make_fig7_scaling(master, fig_dir / "fig7_gpu_scaling_latency.pdf")
    make_fig8_biological_heatmap(master, fig_dir / "fig8_biological_steering_heatmap.pdf")
    make_tables(master, tab_dir)
    print(f"Generated 8 figures in {fig_dir} and 5 tables in {tab_dir}.")


if __name__ == "__main__":
    main()
