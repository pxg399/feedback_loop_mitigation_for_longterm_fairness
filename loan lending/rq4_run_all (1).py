#!/usr/bin/env python3
"""
rq4_run_all.py
==============
RQ4 — Ablation Study: unified runner for all three case studies.

Four variants:
  [FULL]   VARLiNGAM + SCM + CMA-ES     ← complete method
  [NO-VL]  Random loop + SCM + CMA-ES   ← ablate causal discovery
  [NO-SCM] VARLiNGAM + naive + CMA-ES   ← ablate causal proxy model
  [NO-CMA] VARLiNGAM + SCM + Grid Search← ablate evolution strategy

Usage
-----
  # All three case studies (recommended for paper)
  python rq4_run_all.py \\
      --case_studies lending opioid policing \\
      --lending_csv  all_params_w_utility.csv \\
      --opioid_csv   all_params_168_w_utility.csv \\
      --policing_csv all_params_w_utility105.csv \\
      --n_calls 50 --output_dir rq4_results

  # Single case study quick test
  python rq4_run_all.py --case_studies lending \\
      --lending_csv all_params_w_utility.csv \\
      --n_calls 10 --quick

  # sbatch (one per case study)
  sbatch --wrap="python rq4_run_all.py --case_studies lending --lending_csv ... --n_calls 50"
  sbatch --wrap="python rq4_run_all.py --case_studies opioid  --opioid_csv  ... --n_calls 50"
  sbatch --wrap="python rq4_run_all.py --case_studies policing --policing_csv ... --n_calls 50"

Outputs per case study (in output_dir/<case_study>/)
-----------------------------------------------------
  rq4_<cs>_main_comparison.png       ← all variants × all metrics bar chart
  rq4_<cs>_convergence.png           ← convergence curves + efficiency scatter
  rq4_<cs>_component_contribution.png← delta plots: degradation when removed
  rq4_<cs>_component_importance.png  ← ranked importance bars + heatmap
  rq4_<cs>_radar.png                 ← multi-metric spider chart
  rq4_<cs>_significance_heatmap.png  ← p-value + improvement% grids
  rq4_<cs>_significance.csv          ← paired t-test (p < 0.05)
  rq4_<cs>_results_table.csv         ← mean ± std per variant
  rq4_<cs>_ablation_results.pkl      ← full AblationResult objects
  rq4_all_case_studies_summary.png   ← cross-study overview

Author: ASE 2025 submission
"""

from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Ensure local modules are on path
_HERE = Path(__file__).parent.resolve()
for _d in [_HERE, _HERE / "outputs", Path("/mnt/user-data/outputs")]:
    if _d.exists() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))


# ─────────────────────────────────────────────────────────────────────────────
#  Cross-study summary figure
# ─────────────────────────────────────────────────────────────────────────────

def plot_cross_study_summary(
    all_results: Dict[str, Dict],
    output_dir:  Path,
) -> str:
    """
    3-row grid summary:  rows = case studies, cols = key metrics (loop amp + fairness).
    Shows all 4 variants side-by-side for each study.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    _COLORS = {
        "FULL":   "#27AE60",
        "NO-VL":  "#E74C3C",
        "NO-SCM": "#E67E22",
        "NO-CMA": "#9B59B6",
    }
    _ORDER = ["FULL", "NO-VL", "NO-SCM", "NO-CMA"]
    _LABELS = {
        "FULL":   "Full Method",
        "NO-VL":  "No VARLiNGAM",
        "NO-SCM": "No SCM",
        "NO-CMA": "No CMA-ES",
    }
    _PRIMARY_METRIC = {
        "lending":  ("loop_amplification", "Loop Amplification"),
        "opioid":   ("loop_amplification", "Loop Amplification"),
        "policing": ("loop_amplification", "Loop Amplification"),
    }
    _SECONDARY_METRIC = {
        "lending":  ("demographic_parity", "DP Gap"),
        "opioid":   ("risk_gap",           "Risk Gap"),
        "policing": ("rln_gap",            "RLN Gap"),
    }
    _TITLES = {
        "lending":  "Loan Lending",
        "opioid":   "Opioid Risk",
        "policing": "Predictive Policing",
    }

    case_studies = [cs for cs in ["lending", "opioid", "policing"]
                    if cs in all_results]
    if not case_studies:
        return ""

    fig, axes = plt.subplots(len(case_studies), 3,
                              figsize=(15, 4.5 * len(case_studies)))
    if len(case_studies) == 1:
        axes = [axes]

    fig.suptitle(
        "RQ4 Ablation Study — Cross-Study Summary\n"
        "Green = Full Method; others show degradation when that component is removed",
        fontsize=13, fontweight="bold", y=1.01,
    )

    for ri, cs in enumerate(case_studies):
        cs_results = all_results[cs]
        pm_key, pm_label  = _PRIMARY_METRIC[cs]
        sm_key, sm_label  = _SECONDARY_METRIC[cs]

        ordered = [(t, r) for t in _ORDER
                   for tag, r in cs_results.items() if r.variant_tag == t]

        # Col 0: loop amplification bars
        ax0 = axes[ri][0]
        tags   = [tag for tag, _ in ordered]
        means  = [float(r.metrics.get(pm_key, float("nan"))) for _, r in ordered]
        colors = [_COLORS[t] for t in tags]
        bars   = ax0.bar(range(len(ordered)), means, 0.65,
                          color=colors, alpha=0.85, edgecolor="white")
        ax0.bar_label(bars, labels=[f"{m:.3f}" for m in means],
                      padding=3, fontsize=8)
        ax0.set_xticks(range(len(ordered)))
        ax0.set_xticklabels([_LABELS[t] for t in tags], fontsize=8, rotation=20)
        ax0.set_title(f"{_TITLES[cs]}\n{pm_label} ↓", fontsize=10, fontweight="bold")
        ax0.set_ylabel("Value")
        ax0.grid(True, axis="y", alpha=0.3)
        ax0.set_ylim(bottom=0)

        # Col 1: secondary metric bars
        ax1 = axes[ri][1]
        means2 = [float(r.metrics.get(sm_key, float("nan"))) for _, r in ordered]
        bars2  = ax1.bar(range(len(ordered)), means2, 0.65,
                          color=colors, alpha=0.85, edgecolor="white")
        ax1.bar_label(bars2, labels=[f"{m:.3f}" for m in means2],
                       padding=3, fontsize=8)
        ax1.set_xticks(range(len(ordered)))
        ax1.set_xticklabels([_LABELS[t] for t in tags], fontsize=8, rotation=20)
        ax1.set_title(f"{_TITLES[cs]}\n{sm_label} ↓", fontsize=10, fontweight="bold")
        ax1.grid(True, axis="y", alpha=0.3)
        ax1.set_ylim(bottom=0)

        # Col 2: convergence curves
        ax2 = axes[ri][2]
        for tag, res in ordered:
            h = res.convergence_history
            if h:
                lw = 2.5 if tag == "FULL" else 1.5
                ls = "-"  if tag == "FULL" else "--"
                ax2.plot(range(1, len(h) + 1), h,
                         color=_COLORS[tag], lw=lw, ls=ls,
                         label=_LABELS[tag])
        ax2.set_title(f"{_TITLES[cs]}\nConvergence", fontsize=10, fontweight="bold")
        ax2.set_xlabel("Evaluations"); ax2.set_ylabel("Best score")
        ax2.grid(True, alpha=0.3)
        if ri == 0:
            ax2.legend(fontsize=7, loc="upper right")

    # Shared legend
    handles = [mpatches.Patch(color=_COLORS[t], label=_LABELS[t])
               for t in _ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=len(_ORDER),
               fontsize=9, bbox_to_anchor=(0.5, -0.03))

    fig.tight_layout()
    path = str(output_dir / "rq4_all_case_studies_summary.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"\n  Cross-study summary → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Run one case study
# ─────────────────────────────────────────────────────────────────────────────

def run_case_study(
    case_study:  str,
    csv_path:    str,
    output_dir:  Path,
    n_calls:     int  = 50,
    n_reps_stat: int  = 20,
    seed:        int  = 42,
    quick:       bool = False,
    verbose:     bool = True,
) -> Dict:
    """Load CSV, run all 4 ablation variants, generate figures."""
    from rq4_ablation import run_ablation_study, run_ablation_significance
    from rq4_visualization import make_rq4_figures

    cs_dir = output_dir / case_study
    cs_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"  RQ4 — {case_study.upper()} CASE STUDY")
    print(f"{'='*80}")

    # Load CSV
    print(f"  Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  CSV shape: {df.shape}")

    n   = max(5,  n_calls // 3) if quick else n_calls
    rep = max(3,  n_reps_stat // 4) if quick else n_reps_stat

    results = run_ablation_study(
        case_study  = case_study,
        df          = df,
        output_dir  = cs_dir,
        n_calls     = n,
        n_reps_stat = rep,
        seed        = seed,
        verbose     = verbose,
    )

    # Significance test (already run inside run_ablation_study, but re-run
    # here so we can pass it to the visualization module)
    try:
        sig_df = run_ablation_significance(results, verbose=False)
    except Exception:
        sig_df = None

    # Figures
    make_rq4_figures(
        results    = results,
        case_study = case_study,
        output_dir = cs_dir,
        sig_df     = sig_df,
    )

    print(f"\n  All outputs saved to: {cs_dir}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="RQ4 Ablation Study — component contribution across case studies",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full run — all three case studies
  python rq4_run_all.py \\
      --case_studies lending opioid policing \\
      --lending_csv  all_params_w_utility.csv \\
      --opioid_csv   all_params_168_w_utility.csv \\
      --policing_csv all_params_w_utility105.csv \\
      --n_calls 50 --n_reps_stat 20

  # Quick test (lending only, 10 calls)
  python rq4_run_all.py --case_studies lending \\
      --lending_csv all_params_w_utility.csv --n_calls 10 --quick

  # sbatch (one per study in parallel)
  sbatch --wrap="python rq4_run_all.py --case_studies lending --lending_csv ... --n_calls 50"

Outputs:
  rq4_<cs>_main_comparison.png       ← variants × metrics bar chart
  rq4_<cs>_convergence.png           ← convergence + efficiency scatter
  rq4_<cs>_component_contribution.png← delta bars: how much each removal hurts
  rq4_<cs>_component_importance.png  ← ranked importance bars + heatmap
  rq4_<cs>_radar.png                 ← spider chart
  rq4_<cs>_significance_heatmap.png  ← p-value + improvement% grids
  rq4_<cs>_significance.csv          ← paired t-test table
  rq4_<cs>_results_table.csv         ← mean ± std per variant
  rq4_<cs>_ablation_results.pkl      ← full AblationResult objects
  rq4_all_case_studies_summary.png   ← cross-study 3-panel overview
        """,
    )
    parser.add_argument("--case_studies", nargs="+",
                        choices=["lending", "opioid", "policing"],
                        default=["lending", "opioid", "policing"])
    # CSV paths per case study
    parser.add_argument("--lending_csv",  default=None,
                        help="CSV for loan lending (all_params_w_utility.csv)")
    parser.add_argument("--opioid_csv",   default=None,
                        help="CSV for opioid (all_params_168_w_utility.csv)")
    parser.add_argument("--policing_csv", default=None,
                        help="CSV for policing (all_params_w_utility105.csv)")
    # Run settings
    parser.add_argument("--n_calls",     type=int,  default=50)
    parser.add_argument("--n_reps_stat", type=int,  default=20)
    parser.add_argument("--seed",        type=int,  default=42)
    parser.add_argument("--output_dir",  default="rq4_results")
    parser.add_argument("--quick",       action="store_true",
                        help="Quick mode: fewer evaluations")
    parser.add_argument("--quiet",       action="store_true")
    args = parser.parse_args()

    # Map CSV paths
    csv_map = {
        "lending":  args.lending_csv  or "all_params_w_utility.csv",
        "opioid":   args.opioid_csv   or "all_params_168_w_utility.csv",
        "policing": args.policing_csv or "all_params_w_utility105.csv",
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results: Dict[str, Dict] = {}

    for cs in args.case_studies:
        csv_path = csv_map[cs]
        if not Path(csv_path).exists():
            print(f"[ERROR] CSV not found for {cs}: {csv_path}")
            print(f"  Use --{cs}_csv to specify the correct path.")
            continue
        try:
            all_results[cs] = run_case_study(
                case_study  = cs,
                csv_path    = csv_path,
                output_dir  = output_dir,
                n_calls     = args.n_calls,
                n_reps_stat = args.n_reps_stat,
                seed        = args.seed,
                quick       = args.quick,
                verbose     = not args.quiet,
            )
        except Exception as e:
            print(f"\n[ERROR] {cs} failed: {e}")
            import traceback
            traceback.print_exc()

    # Cross-study summary
    if len(all_results) > 1:
        plot_cross_study_summary(all_results, output_dir)

    # Save combined pkl
    combined_pkl = output_dir / "rq4_all_results_combined.pkl"
    with open(combined_pkl, "wb") as f:
        pickle.dump(all_results, f)
    print(f"\n  Combined pkl → {combined_pkl}")

    print("\n" + "=" * 80)
    print("  RQ4 ABLATION COMPLETE")
    print("=" * 80)
    print(f"  Outputs: {output_dir}/")
    print(f"  Studies: {list(all_results.keys())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
