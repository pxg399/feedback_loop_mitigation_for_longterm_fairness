#!/usr/bin/env python3
"""
rq4_visualization.py
=====================
Publication-quality figures for RQ4 Ablation Study.

Figures generated per case study:
  1. Main grouped bar chart   — all variants × all metrics
  2. Convergence comparison   — objective vs evaluations (all 4 variants)
  3. Component contribution   — delta plots (vs Full method)
  4. Significance heatmap     — p-value + improvement% grids
  5. Radar chart              — multi-metric overview
  6. Evaluation efficiency    — loop_amp vs #evals scatter
  7. Component importance bar — ranked by degradation when removed

Usage:
  from rq4_visualization import make_rq4_figures
  make_rq4_figures(results, case_study="lending", output_dir=Path("rq4_results"))

Author: ASE 2025 submission
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

warnings.filterwarnings("ignore")

# ── Colour scheme (consistent across all ablation figures) ───────────────────
_VARIANT_COLORS = {
    "FULL":   "#27AE60",   # green   — our complete method
    "NO-VL":  "#E74C3C",   # red     — missing VARLiNGAM
    "NO-SCM": "#E67E22",   # orange  — missing SCM
    "NO-CMA": "#9B59B6",   # purple  — missing CMA-ES
}
_VARIANT_HATCHES = {
    "FULL":   "",
    "NO-VL":  "///",
    "NO-SCM": "xxx",
    "NO-CMA": "...",
}
_VARIANT_LABELS = {
    "FULL":   "Full Method\n(VARLiNGAM+SCM+CMA)",
    "NO-VL":  "No VARLiNGAM\n(Random loop)",
    "NO-SCM": "No SCM\n(Naive objective)",
    "NO-CMA": "No CMA-ES\n(Grid Search)",
}

# ── Case-study metric definitions ─────────────────────────────────────────────
_CS_METRICS = {
    "lending": [
        ("loop_amplification", "Loop Amplification\ngap(T)/gap(0)", True),
        ("demographic_parity", "DP Gap\n(approval rate)", True),
        ("avg_score_gap",      "Score Gap\n(credit)", True),
        ("total_utility",      "Utility\n(mean approval)", False),
    ],
    "opioid": [
        ("loop_amplification", "Loop Amplification\ngap(T)/gap(0)", True),
        ("risk_gap",           "Risk Gap\n(between genders)", True),
        ("tpr_gap",            "TPR Gap", True),
        ("fpr_gap",            "FPR Gap", True),
        ("total_utility",      "Utility\n(overall F1)", False),
    ],
    "policing": [
        ("loop_amplification", "Loop Amplification\ngap(T)/gap(0)", True),
        ("rln_gap",            "RLN Gap\n(district fairness)", True),
        ("n_correct_hs",       "Correct Hot Spots\n(prediction acc.)", False),
        ("total_utility",      "Discovery Rate\n(utility)", False),
    ],
}

_CS_TITLES = {
    "lending":  "Loan Lending",
    "opioid":   "Opioid Risk",
    "policing": "Predictive Policing",
}


def _c(tag: str) -> str:
    return _VARIANT_COLORS.get(tag, "#7F8C8D")


def _order(results: Dict) -> List:
    """Return results in canonical order: FULL, NO-VL, NO-SCM, NO-CMA."""
    order = ["FULL", "NO-VL", "NO-SCM", "NO-CMA"]
    return [(tag, r) for tag in order for t, r in results.items()
            if r.variant_tag == tag]


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 1: Main grouped bar chart (all variants × all metrics)
# ─────────────────────────────────────────────────────────────────────────────

def plot_main_comparison(
    results:    Dict,
    case_study: str,
    output_dir: Path,
) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    ordered  = _order(results)
    metrics  = _CS_METRICS.get(case_study, _CS_METRICS["lending"])
    n_met    = len(metrics)
    n_var    = len(ordered)

    fig, axes = plt.subplots(1, n_met, figsize=(4.0 * n_met, 5.5), sharey=False)
    if n_met == 1:
        axes = [axes]

    title = _CS_TITLES.get(case_study, case_study.title())
    fig.suptitle(
        f"RQ4 Ablation Study — {title}\n"
        f"Each bar removes one component; green = full method (target)",
        fontsize=12, fontweight="bold", y=1.01,
    )

    bar_w = 0.70 / n_var
    x     = np.arange(1)

    for col, (mkey, mlabel, lower_better) in enumerate(metrics):
        ax = axes[col]
        is_primary = (mkey == "loop_amplification")

        for vi, (tag, res) in enumerate(ordered):
            mean_v = float(res.metrics.get(mkey, float("nan")))
            std_v  = float(np.std(res.metric_samples.get(mkey, [mean_v])))
            offset = (vi - n_var / 2 + 0.5) * bar_w
            color  = _c(tag)

            bar = ax.bar(x + offset, mean_v, bar_w * 0.88,
                         color=color, alpha=0.87,
                         hatch=_VARIANT_HATCHES[tag],
                         edgecolor="white", linewidth=0.5)
            ax.errorbar(x + offset, mean_v, yerr=std_v,
                        fmt="none", color="#2C3E50", capsize=3,
                        linewidth=1.2, capthick=1.2, zorder=5)
            ax.text(x[0] + offset, mean_v + std_v + 0.003,
                    f"{mean_v:.3f}", ha="center", va="bottom",
                    fontsize=7, rotation=45, color="#2C3E50")

        ax.set_title(mlabel, fontsize=9,
                     fontweight="bold" if is_primary else "normal")
        ax.set_xticks([])
        ax.set_ylabel("Value" if col == 0 else "")
        ax.grid(True, axis="y", alpha=0.3, zorder=0)
        direction = "↓ lower = better" if lower_better else "↑ higher = better"
        ax.text(0.97, 0.97, direction, transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5, color="gray", style="italic")

        if is_primary:
            for spine in ax.spines.values():
                spine.set_edgecolor("#27AE60")
                spine.set_linewidth(2.0)

    handles = [mpatches.Patch(color=_c(tag),
                               hatch=_VARIANT_HATCHES[tag],
                               label=_VARIANT_LABELS[tag].replace("\n", " "))
               for tag, _ in ordered]
    fig.legend(handles=handles, loc="lower center", ncol=n_var,
               fontsize=8, bbox_to_anchor=(0.5, -0.06), frameon=True)

    fig.tight_layout()
    path = str(output_dir / f"rq4_{case_study}_main_comparison.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Main comparison   → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 2: Convergence comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_convergence(
    results:    Dict,
    case_study: str,
    output_dir: Path,
) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = _order(results)
    title   = _CS_TITLES.get(case_study, case_study.title())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    # Left: convergence curves
    for tag, res in ordered:
        h   = res.convergence_history
        c   = _c(tag)
        lbl = _VARIANT_LABELS[tag].replace("\n", " ")
        lw  = 2.5 if tag == "FULL" else 1.8
        ls  = "-"  if tag == "FULL" else "--"
        if h:
            ax1.plot(range(1, len(h) + 1), h,
                     color=c, lw=lw, ls=ls, label=lbl, zorder=5 if tag == "FULL" else 3)
            ax1.fill_between(range(1, len(h) + 1), h, alpha=0.07, color=c)

    ax1.set_xlabel("Evaluations", fontsize=10)
    ax1.set_ylabel("Best objective score (↓ lower = better)", fontsize=10)
    ax1.set_title(f"Convergence — {title}", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Right: final score + n_evals scatter
    for tag, res in ordered:
        ax2.scatter(res.n_evals, res.best_score,
                    color=_c(tag), s=130, zorder=5,
                    label=_VARIANT_LABELS[tag].replace("\n", " "),
                    edgecolors="#2C3E50", linewidths=0.8)
        ax2.annotate(_VARIANT_LABELS[tag].split("(")[0].strip(),
                     (res.n_evals, res.best_score),
                     textcoords="offset points", xytext=(6, 4), fontsize=8)

    ax2.set_xlabel("Total evaluations used", fontsize=10)
    ax2.set_ylabel("Best objective score achieved", fontsize=10)
    ax2.set_title(f"Efficiency: Score vs Evaluations — {title}",
                  fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    path = str(output_dir / f"rq4_{case_study}_convergence.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Convergence plot  → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 3: Component contribution — delta bars (Δ vs Full Method)
# ─────────────────────────────────────────────────────────────────────────────

def plot_component_contribution(
    results:    Dict,
    case_study: str,
    output_dir: Path,
) -> str:
    """
    For each ablated variant, show how much WORSE it is compared to Full.
    Positive Δ = ablation hurt performance (component was important).
    Negative Δ = ablation happened to help (component was hurting, rare).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = _order(results)
    metrics = _CS_METRICS.get(case_study, _CS_METRICS["lending"])
    title   = _CS_TITLES.get(case_study, case_study.title())

    full_res = next((r for tag, r in ordered if tag == "FULL"), None)
    if full_res is None:
        return ""

    ablated = [(tag, res) for tag, res in ordered if tag != "FULL"]
    n_ablate = len(ablated)
    n_met    = len(metrics)

    fig, axes = plt.subplots(1, n_met, figsize=(4.0 * n_met, 5.0), sharey=False)
    if n_met == 1:
        axes = [axes]

    fig.suptitle(
        f"RQ4 — Component Contribution (Δ vs Full Method): {title}\n"
        f"Bar height = performance degradation when component is removed\n"
        f"(positive = removing this component HURT; taller = more important)",
        fontsize=11, fontweight="bold", y=1.03,
    )

    x   = np.arange(n_ablate)
    bar_w = 0.55

    # Components removed labels
    comp_labels = [_VARIANT_LABELS[tag].split("(")[1].rstrip(")") if "(" in _VARIANT_LABELS[tag]
                   else tag for tag, _ in ablated]

    for col, (mkey, mlabel, lower_better) in enumerate(metrics):
        ax = axes[col]
        full_mean = float(full_res.metrics.get(mkey, float("nan")))

        deltas, colors, stds = [], [], []
        for tag, res in ablated:
            abl_mean = float(res.metrics.get(mkey, float("nan")))
            abl_std  = float(np.std(res.metric_samples.get(mkey, [abl_mean])))
            if lower_better:
                # Positive delta = ablation got WORSE (higher gap) = component was important
                delta = abl_mean - full_mean
            else:
                # For utility: positive delta = ablation got BETTER utility
                # We want "importance" = how much we LOST, so invert
                delta = full_mean - abl_mean
            deltas.append(delta)
            stds.append(abl_std)
            colors.append(_c(tag))

        bars = ax.bar(x, deltas, bar_w,
                      color=colors, alpha=0.85, edgecolor="white",
                      hatch=[_VARIANT_HATCHES[t] for t, _ in ablated])
        ax.errorbar(x, deltas, yerr=stds,
                    fmt="none", color="#2C3E50", capsize=4, linewidth=1.2)
        ax.bar_label(bars, labels=[f"{d:+.3f}" for d in deltas],
                     padding=3, fontsize=8, fontweight="bold")
        ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels(comp_labels, fontsize=8, rotation=15, ha="right")
        ax.set_title(mlabel, fontsize=9)
        ax.set_ylabel("Δ (ablated − full)\n↑ = more important" if col == 0 else "")
        ax.grid(True, axis="y", alpha=0.3)

        # Reference value annotation
        ax.text(0.97, 0.97, f"Full: {full_mean:.3f}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color="#27AE60", fontweight="bold")

    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(color=_c(tag), hatch=_VARIANT_HATCHES[tag],
                               label=f"Remove {_VARIANT_LABELS[tag].split('(')[0].strip()}")
               for tag, _ in ablated]
    fig.legend(handles=handles, loc="lower center", ncol=n_ablate,
               fontsize=8, bbox_to_anchor=(0.5, -0.05))

    fig.tight_layout()
    path = str(output_dir / f"rq4_{case_study}_component_contribution.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Component contrib → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 4: Significance heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_significance_heatmap(
    sig_df,
    case_study: str,
    output_dir: Path,
) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    if sig_df is None or len(sig_df) == 0:
        return ""

    variants = sig_df["variant_tag"].unique().tolist()
    metrics  = sig_df["metric"].unique().tolist()

    p_mat   = np.ones((len(variants), len(metrics)))
    imp_mat = np.zeros_like(p_mat)

    for _, row in sig_df.iterrows():
        vi = variants.index(row["variant_tag"])
        mi = metrics.index(row["metric"])
        p_mat[vi, mi]   = float(row["p_value"])
        imp_mat[vi, mi] = float(row["improvement_%"])

    title = _CS_TITLES.get(case_study, case_study.title())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 3.5 + len(variants) * 0.7))

    # p-value heatmap
    cmap1 = mcolors.LinearSegmentedColormap.from_list(
        "pval", ["#27AE60", "#F39C12", "#E74C3C"])
    im1 = ax1.imshow(p_mat, aspect="auto", cmap=cmap1, vmin=0.0, vmax=0.20)
    ax1.set_xticks(range(len(metrics)))
    ax1.set_xticklabels([m.replace("_", "\n") for m in metrics], fontsize=8)
    ax1.set_yticks(range(len(variants)))
    ax1.set_yticklabels([_VARIANT_LABELS.get(v, v).replace("\n", " ")
                          for v in variants], fontsize=8)
    for vi in range(len(variants)):
        for mi in range(len(metrics)):
            p = p_mat[vi, mi]
            star = "***" if p < 0.001 else ("**" if p < 0.01 else
                                             ("*" if p < 0.05 else "ns"))
            ax1.text(mi, vi, f"{p:.3f}\n{star}",
                     ha="center", va="center", fontsize=7,
                     color="white" if p < 0.05 else "black")
    plt.colorbar(im1, ax=ax1, label="p-value")
    ax1.set_title("p-values  (paired t-test: Full vs Ablated)\ngreen < 0.05 = significant",
                  fontsize=10, fontweight="bold")

    # Improvement% heatmap
    vabs = max(abs(imp_mat.min()), abs(imp_mat.max()), 1.0) + 1
    cmap2 = mcolors.LinearSegmentedColormap.from_list(
        "imp", ["#E74C3C", "white", "#27AE60"])
    im2 = ax2.imshow(imp_mat, aspect="auto", cmap=cmap2,
                     vmin=-vabs, vmax=vabs)
    ax2.set_xticks(range(len(metrics)))
    ax2.set_xticklabels([m.replace("_", "\n") for m in metrics], fontsize=8)
    ax2.set_yticks(range(len(variants)))
    ax2.set_yticklabels([_VARIANT_LABELS.get(v, v).replace("\n", " ")
                          for v in variants], fontsize=8)
    for vi in range(len(variants)):
        for mi in range(len(metrics)):
            v = imp_mat[vi, mi]
            ax2.text(mi, vi, f"{v:+.1f}%",
                     ha="center", va="center", fontsize=8,
                     color="white" if abs(v) > vabs * 0.6 else "black")
    plt.colorbar(im2, ax=ax2, label="Full method improvement over ablated (%)")
    ax2.set_title("Full Method Improvement over Ablated Variant\ngreen = Full wins",
                  fontsize=10, fontweight="bold")

    fig.suptitle(f"RQ4 Statistical Significance — {title}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    path = str(output_dir / f"rq4_{case_study}_significance_heatmap.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Significance map  → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 5: Radar / spider chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_radar(
    results:    Dict,
    case_study: str,
    output_dir: Path,
) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = _order(results)
    metrics = _CS_METRICS.get(case_study, _CS_METRICS["lending"])
    labels  = [m[1].replace("\n", " ") for m in metrics]
    n_ax    = len(labels)
    title   = _CS_TITLES.get(case_study, case_study.title())

    angles = np.linspace(0, 2 * np.pi, n_ax, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    # Normalise axes across all variants
    all_vals_per_axis = []
    for mkey, _, _ in metrics:
        col_all = []
        for _, res in ordered:
            v = float(res.metrics.get(mkey, 0.0))
            col_all.append(v)
        all_vals_per_axis.append(col_all)

    for vi, (tag, res) in enumerate(ordered):
        values_norm = []
        for col, (mkey, _, lower_better) in enumerate(metrics):
            col_all = all_vals_per_axis[col]
            lo, hi  = min(col_all), max(col_all)
            v       = float(res.metrics.get(mkey, 0.0))
            if hi - lo < 1e-9:
                norm = 0.5
            elif lower_better:
                norm = 1.0 - (v - lo) / (hi - lo)  # invert: lower raw = higher norm
            else:
                norm = (v - lo) / (hi - lo)
            values_norm.append(float(np.clip(norm, 0, 1)))

        values_norm += values_norm[:1]
        c   = _c(tag)
        lbl = _VARIANT_LABELS[tag].replace("\n", " ")
        lw  = 2.5 if tag == "FULL" else 1.8
        ax.plot(angles, values_norm, color=c, lw=lw,
                label=lbl, zorder=5 if tag == "FULL" else 3)
        ax.fill(angles, values_norm, color=c,
                alpha=0.15 if tag == "FULL" else 0.05)

    ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=7)
    ax.set_title(
        f"RQ4 — Multi-Metric Radar: {title}\n"
        f"(1.0 = best; all axes normalised; lower-is-better inverted)",
        fontsize=10, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.30, 1.15), fontsize=8)

    fig.tight_layout()
    path = str(output_dir / f"rq4_{case_study}_radar.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Radar chart       → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 6: Component importance bar (ranked by total degradation)
# ─────────────────────────────────────────────────────────────────────────────

def plot_component_importance(
    results:    Dict,
    case_study: str,
    output_dir: Path,
) -> str:
    """
    Summarise each component's importance as the normalised mean degradation
    across all metrics when that component is removed.
    Answers: "Which component matters most?"
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = _order(results)
    metrics = _CS_METRICS.get(case_study, _CS_METRICS["lending"])
    title   = _CS_TITLES.get(case_study, case_study.title())

    full_res = next((r for tag, r in ordered if tag == "FULL"), None)
    if full_res is None:
        return ""

    ablated = [(tag, res) for tag, res in ordered if tag != "FULL"]

    # Compute normalised importance per component
    importance = {}
    for tag, res in ablated:
        total_deg = 0.0
        count     = 0
        for mkey, _, lower_better in metrics:
            full_v = float(full_res.metrics.get(mkey, float("nan")))
            abl_v  = float(res.metrics.get(mkey, float("nan")))
            if full_v != full_v or abl_v != abl_v or abs(full_v) < 1e-9:
                continue
            if lower_better:
                deg = (abl_v - full_v) / (abs(full_v) + 1e-9)  # relative degradation
            else:
                deg = (full_v - abl_v) / (abs(full_v) + 1e-9)  # relative utility loss
            total_deg += max(0.0, deg)
            count += 1
        importance[tag] = total_deg / max(count, 1)

    # Sort by importance
    sorted_tags = sorted(importance, key=importance.get, reverse=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: importance bars
    comp_names = [_VARIANT_LABELS.get(t, t).replace("\n", "\n") for t in sorted_tags]
    imp_vals   = [importance[t] * 100 for t in sorted_tags]
    colors     = [_c(t) for t in sorted_tags]

    bars = ax1.bar(range(len(sorted_tags)), imp_vals, 0.60,
                   color=colors, alpha=0.87, edgecolor="white",
                   hatch=[_VARIANT_HATCHES[t] for t in sorted_tags])
    ax1.bar_label(bars, labels=[f"{v:.1f}%" for v in imp_vals],
                  padding=4, fontsize=10, fontweight="bold")
    ax1.set_xticks(range(len(sorted_tags)))
    ax1.set_xticklabels(comp_names, fontsize=9)
    ax1.set_ylabel("Mean relative degradation (%) when component removed", fontsize=9)
    ax1.set_title(f"Component Importance — {title}\n"
                  f"(taller = removing this component hurt more = more important)",
                  fontsize=10, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.set_ylim(bottom=0)

    # Add ranking annotation
    for i, (tag, imp) in enumerate(zip(sorted_tags, imp_vals)):
        rank = i + 1
        ax1.text(i, imp + 0.5, f"#{rank}", ha="center", va="bottom",
                 fontsize=11, fontweight="bold", color="#2C3E50")

    # Right: per-metric degradation heatmap
    n_comp = len(ablated)
    n_met  = len(metrics)
    deg_mat = np.zeros((n_comp, n_met))

    for ci, (tag, res) in enumerate(ablated):
        for mi, (mkey, _, lower_better) in enumerate(metrics):
            full_v = float(full_res.metrics.get(mkey, 0.0))
            abl_v  = float(res.metrics.get(mkey, 0.0))
            deg    = (abl_v - full_v) / (abs(full_v) + 1e-9) if lower_better \
                     else (full_v - abl_v) / (abs(full_v) + 1e-9)
            deg_mat[ci, mi] = deg * 100

    import matplotlib.colors as mcolors
    vabs = max(abs(deg_mat.min()), abs(deg_mat.max()), 1.0) + 2
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "deg", ["#27AE60", "white", "#E74C3C"])
    im = ax2.imshow(deg_mat, aspect="auto", cmap=cmap, vmin=-vabs, vmax=vabs)
    ax2.set_xticks(range(n_met))
    ax2.set_xticklabels([m[1].replace("\n", " ") for m in metrics], fontsize=8, rotation=20)
    ax2.set_yticks(range(n_comp))
    ax2.set_yticklabels([_VARIANT_LABELS.get(t, t).replace("\n", " ")
                          for t, _ in ablated], fontsize=8)
    for ci in range(n_comp):
        for mi in range(n_met):
            v = deg_mat[ci, mi]
            ax2.text(mi, ci, f"{v:+.1f}%",
                     ha="center", va="center", fontsize=8,
                     color="white" if abs(v) > vabs * 0.5 else "black")
    plt.colorbar(im, ax=ax2, label="Relative degradation % vs Full (red = worse)")
    ax2.set_title("Per-Metric Degradation Heatmap\nred = ablation hurt that metric",
                  fontsize=10, fontweight="bold")

    fig.tight_layout()
    path = str(output_dir / f"rq4_{case_study}_component_importance.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Component import  → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Save results table
# ─────────────────────────────────────────────────────────────────────────────

def save_results_table(
    results:    Dict,
    case_study: str,
    output_dir: Path,
) -> str:
    import pandas as pd

    rows = []
    metrics = _CS_METRICS.get(case_study, _CS_METRICS["lending"])
    for tag, res in _order(results):
        row = {
            "variant":     res.variant_name,
            "variant_tag": res.variant_tag,
            "best_score":  round(res.best_score, 6),
            "n_evals":     res.n_evals,
        }
        for mkey, _, _ in metrics:
            vals = res.metric_samples.get(mkey, [])
            row[f"{mkey}_mean"] = round(float(np.mean(vals)), 6) if vals else float("nan")
            row[f"{mkey}_std"]  = round(float(np.std(vals)),  6) if vals else float("nan")
        rows.append(row)

    df   = __import__("pandas").DataFrame(rows)
    path = str(output_dir / f"rq4_{case_study}_results_table.csv")
    df.to_csv(path, index=False)
    print(f"  Results table     → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Master entry point
# ─────────────────────────────────────────────────────────────────────────────

def make_rq4_figures(
    results:    Dict,
    case_study: str,
    output_dir: Path,
    sig_df=None,
) -> Dict[str, str]:
    """
    Generate all RQ4 ablation figures + tables for one case study.

    Parameters
    ----------
    results     : dict of variant_tag → AblationResult
    case_study  : "lending" | "opioid" | "policing"
    output_dir  : directory to write all outputs
    sig_df      : optional significance DataFrame from rq4_ablation

    Returns
    -------
    dict of figure_name → file_path
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[VIZ] Generating RQ4 figures for {case_study.upper()} ...")
    outputs = {}

    outputs["main_comparison"]        = plot_main_comparison(results, case_study, output_dir)
    outputs["convergence"]            = plot_convergence(results, case_study, output_dir)
    outputs["component_contribution"] = plot_component_contribution(results, case_study, output_dir)
    outputs["component_importance"]   = plot_component_importance(results, case_study, output_dir)
    outputs["radar"]                  = plot_radar(results, case_study, output_dir)

    if sig_df is not None and len(sig_df):
        outputs["significance_heatmap"] = plot_significance_heatmap(
            sig_df, case_study, output_dir)

    outputs["results_csv"] = save_results_table(results, case_study, output_dir)

    print(f"[VIZ] Done — {len(outputs)} outputs saved to {output_dir}")
    return outputs
