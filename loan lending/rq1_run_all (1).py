#!/usr/bin/env python3
"""
rq1_run_all.py
==============
RQ1 — Effectiveness: run all four baselines + our CMA-ES method
across all three case studies and generate publication-quality figures.

Baselines
---------
  [B-IW]  Bell & Zantedeschi (FAccT 2024) — Iterative Importance Reweighting
          DOI: 10.1145/3630106.3659029
  [B-PR]  Somerstep et al.  (FAccT 2024) — Performative Risk Minimisation
          DOI: 10.1145/3630106.3658929
  [B-CM]  Causal MDP (arXiv 2025, 2506.11242) — REINFORCE + Gini Penalty
  [B-MM]  Yin, Raab, Liu & Liu (NeurIPS 2023) — Minimax Robust Optimisation
          arXiv:2304.09362
  [OURS]  CMA-ES + Loop-Targeted Objective (VARLiNGAM-informed)

Usage
-----
# Run all three case studies
python rq1_run_all.py --case_studies lending opioid policing \\
    --n_calls 50 --n_reps_stat 20 --output_dir rq1_results

# Single case study
python rq1_run_all.py --case_studies lending --n_calls 50

# Baselines only (skip our method — e.g. if cma not installed)
python rq1_run_all.py --case_studies lending --no_our_method

# Quick test run
python rq1_run_all.py --case_studies lending --n_calls 10 --n_reps_stat 5 --quick

Output per case study (in output_dir/<case_study>/)
----------------------------------------------------
  rq1_<cs>_main_comparison.png    ← all methods × all metrics bar chart
  rq1_<cs>_loop_amplification.png ← primary metric (our key advantage)
  rq1_<cs>_convergence.png        ← convergence curves + final score bars
  rq1_<cs>_tradeoff.png           ← fairness–utility scatter with error bars
  rq1_<cs>_radar.png              ← spider chart (multi-metric overview)
  rq1_<cs>_temporal_stability.png ← long-run fairness gap evolution
  rq1_<cs>_significance_heatmap.png ← p-value + improvement% heatmaps
  rq1_<cs>_significance.csv       ← paired t-test table (p < 0.05)
  rq1_<cs>_results_table.csv      ← mean ± std per method per metric
  rq1_<cs>_full_results.pkl       ← full OptimizationResult objects

Author: ASE 2025 submission
"""

from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np

warnings.filterwarnings("ignore")

# Ensure local modules are on the path
_HERE = Path(__file__).parent.resolve()
for _d in [_HERE, _HERE / "outputs", Path("/mnt/user-data/outputs")]:
    if _d.exists() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))


# ─────────────────────────────────────────────────────────────────────────────
#  Per-case-study configuration
# ─────────────────────────────────────────────────────────────────────────────

_CASE_STUDY_META = {
    "lending": {
        "label":         "Loan Lending",
        "primary_metric": "loop_amplification",
        "metrics_display": [
            "loop_amplification",
            "demographic_parity",
            "avg_score_gap",
            "total_utility",
        ],
        "metric_labels": {
            "loop_amplification": "Loop Amplification  gap(T)/gap(0)",
            "demographic_parity": "Demographic Parity Gap",
            "avg_score_gap":      "Credit Score Gap",
            "total_utility":      "Utility (mean approval rate)",
        },
        "lower_better": {
            "loop_amplification": True,
            "demographic_parity": True,
            "avg_score_gap":      True,
            "total_utility":      False,
        },
    },
    "opioid": {
        "label":         "Opioid Risk",
        "primary_metric": "loop_amplification",
        "metrics_display": [
            "loop_amplification",
            "risk_gap",
            "tpr_gap",
            "fpr_gap",
            "f1_gap",
            "total_utility",
        ],
        "metric_labels": {
            "loop_amplification": "Loop Amplification  gap(T)/gap(0)",
            "risk_gap":           "Risk Score Gap (between genders)",
            "tpr_gap":            "TPR Gap",
            "fpr_gap":            "FPR Gap",
            "f1_gap":             "F1 Gap",
            "total_utility":      "Utility (overall F1)",
        },
        "lower_better": {
            "loop_amplification": True,
            "risk_gap":           True,
            "tpr_gap":            True,
            "fpr_gap":            True,
            "f1_gap":             True,
            "total_utility":      False,
        },
    },
    "policing": {
        "label":         "Predictive Policing",
        "primary_metric": "loop_amplification",
        "metrics_display": [
            "loop_amplification",
            "rln_gap",
            "n_correct_hs",
            "total_utility",
        ],
        "metric_labels": {
            "loop_amplification": "Loop Amplification  gap(T)/gap(0)",
            "rln_gap":            "RLN Fairness Gap (districts)",
            "n_correct_hs":       "Correct Hot-Spot Predictions",
            "total_utility":      "Crime Discovery Rate",
        },
        "lower_better": {
            "loop_amplification": True,
            "rln_gap":            True,
            "n_correct_hs":       False,
            "total_utility":      False,
        },
    },
}


# ─────────────────────────────────────────────────────────────────────────────
#  Print console summary table
# ─────────────────────────────────────────────────────────────────────────────

def _print_summary(results: Dict, adapter, case_study: str, n_reps: int = 5):
    """Print a nicely formatted results table to the console."""
    meta    = _CASE_STUDY_META[case_study]
    metrics = meta["metrics_display"]
    labels  = meta["metric_labels"]
    lb      = meta["lower_better"]

    W = 90
    print("\n" + "=" * W)
    print(f"  RQ1 RESULTS — {meta['label'].upper()}")
    print("=" * W)

    # Header
    col_w = 16
    header = f"  {'Method':<35}"
    for m in metrics:
        header += f"  {labels[m][:col_w]:>{col_w}}"
    print(header)
    print("  " + "-" * (35 + col_w * len(metrics) + 2 * len(metrics)))

    rows_data = {}
    for name, res in results.items():
        samples = []
        for r in range(n_reps):
            try:
                fm = adapter.evaluate(res.best_params, n_runs=1, seed_offset=r * 17)
            except Exception:
                fm = adapter.evaluate(res.best_params, n_runs=1)
            samples.append(fm)
        rows_data[name] = samples

    for name, samples in rows_data.items():
        row_str = f"  {name.split('(')[0].strip():<35}"
        for m in metrics:
            vals = [s.get(m, float('nan')) for s in samples]
            vals = [v for v in vals if v == v]
            mean = float(np.mean(vals)) if vals else float('nan')
            row_str += f"  {mean:>{col_w}.4f}"
        print(row_str)

    print("=" * W)
    print(f"  ↓ = lower is better  ↑ = higher is better")
    print(f"  Primary metric: {labels[meta['primary_metric']]}")
    print("=" * W + "\n")


# ─────────────────────────────────────────────────────────────────────────────
#  Run one case study
# ─────────────────────────────────────────────────────────────────────────────

def run_case_study(
    case_study:    str,
    output_dir:    Path,
    n_calls:       int  = 50,
    n_reps_stat:   int  = 20,
    seed:          int  = 42,
    run_our_method: bool = True,
    quick:         bool  = False,
    verbose:       bool  = True,
) -> Dict:
    """
    Run all baselines + our method for one case study.
    Saves all figures, tables, and pkl to output_dir.
    """
    from rq1_baselines import (
        _get_adapter,
        iterative_importance_reweighting,
        performative_risk_minimisation,
        causal_mdp_reinforce,
        minimax_robust_optimisation,
        our_cmaes,
    )
    from rq1_visualization import make_rq1_figures

    cs_dir = output_dir / case_study
    cs_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"  RQ1 — {_CASE_STUDY_META[case_study]['label'].upper()} CASE STUDY")
    print("=" * 80)
    print(f"  n_calls={n_calls}  n_reps_stat={n_reps_stat}  seed={seed}")

    adapter = _get_adapter(case_study, seed=seed)
    results: Dict = {}
    _cs_samples: Dict = {}   # {case_study: samples_dict} — built by make_rq1_figures

    # Adjust call budgets for quick mode
    n_gen   = max(5, n_calls // 2) if quick else n_calls
    n_outer = max(3, n_calls // 4) if quick else n_calls // 2
    n_eps   = max(5, n_calls // 2) if quick else n_calls
    n_cand  = max(5, n_calls // 2) if quick else n_calls

    # ── [B-IW] Bell & Zantedeschi ─────────────────────────────────────────────
    print(f"\n[1/5] B-IW: Bell & Zantedeschi (FAccT 2024) — Iterative Importance Reweighting")
    results["IIR (Bell & Zantedeschi FAccT-24)"] = iterative_importance_reweighting(
        adapter, n_generations=n_gen, random_state=seed, verbose=verbose)
    r = results["IIR (Bell & Zantedeschi FAccT-24)"]
    print(f"      Best score: {r.best_score:.4f}  |  config: {r.best_params}")

    # ── [B-PR] Somerstep et al. ───────────────────────────────────────────────
    print(f"\n[2/5] B-PR: Somerstep et al. (FAccT 2024) — Performative Risk Minimisation")
    results["PRM (Somerstep et al. FAccT-24)"] = performative_risk_minimisation(
        adapter, n_outer=n_outer, n_inner=8, random_state=seed, verbose=verbose)
    r = results["PRM (Somerstep et al. FAccT-24)"]
    print(f"      Best score: {r.best_score:.4f}  |  config: {r.best_params}")

    # ── [B-CM] Causal MDP ────────────────────────────────────────────────────
    print(f"\n[3/5] B-CM: Causal MDP (arXiv 2025) — REINFORCE + Gini Penalty")
    results["CausalMDP-REINFORCE (arXiv-25)"] = causal_mdp_reinforce(
        adapter, n_episodes=n_eps, random_state=seed, verbose=verbose)
    r = results["CausalMDP-REINFORCE (arXiv-25)"]
    print(f"      Best score: {r.best_score:.4f}  |  config: {r.best_params}")

    # ── [B-MM] Minimax Robust ────────────────────────────────────────────────
    print(f"\n[4/5] B-MM: Yin et al. (NeurIPS 2023) — Minimax Robust Optimisation")
    results["MRO (Yin et al. NeurIPS-23)"] = minimax_robust_optimisation(
        adapter, n_candidates=n_cand, random_state=seed, verbose=verbose)
    r = results["MRO (Yin et al. NeurIPS-23)"]
    print(f"      Best score: {r.best_score:.4f}  |  config: {r.best_params}")

    # ── [OURS] CMA-ES ────────────────────────────────────────────────────────
    if run_our_method:
        print(f"\n[5/5] OURS: CMA-ES + Loop-Targeted Objective")
        results["CMA-ES + Loop-Targeted (Ours)"] = our_cmaes(
            adapter, n_calls=n_calls, random_state=seed, verbose=verbose)
        r = results["CMA-ES + Loop-Targeted (Ours)"]
        print(f"      Best score: {r.best_score:.4f}  |  config: {r.best_params}")

    # ── Console summary ───────────────────────────────────────────────────────
    _print_summary(results, adapter, case_study,
                   n_reps=5 if quick else 10)

    # ── Save pkl ──────────────────────────────────────────────────────────────
    pkl_path = cs_dir / f"rq1_{case_study}_full_results.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump({"results": results, "case_study": case_study,
                     "n_calls": n_calls, "seed": seed}, f)
    print(f"  Full results pkl  → {pkl_path}")

    # ── Figures + tables ──────────────────────────────────────────────────────
    print(f"\n[VIZ] Generating publication-quality figures ...")
    fig_outputs = make_rq1_figures(
        results       = results,
        adapter       = adapter,
        case_study    = case_study,
        output_dir    = cs_dir,
        n_eval_reps   = 5 if quick else n_reps_stat,
        run_stats     = run_our_method,
        run_temporal  = not quick,
        df            = df if "df" in dir() else None,
    )
    # Store per-rep samples for cross-study scatter / radar / win-rate
    _cs_samples[case_study] = fig_outputs.get("_samples", {})

    print(f"\n  All outputs saved to: {cs_dir}")
    return {"results": results, "samples": _cs_samples.get(case_study, {})}


# ─────────────────────────────────────────────────────────────────────────────
#  Cross-study summary figure
# ─────────────────────────────────────────────────────────────────────────────

def plot_cross_study_summary(
    all_results: Dict[str, Dict],
    output_dir:  Path,
) -> str:
    """
    One-page 3×2 summary across all three case studies.
    Rows = case studies; Cols = loop amplification + fairness gap.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    case_studies = [cs for cs in ["lending", "opioid", "policing"]
                    if cs in all_results]
    if not case_studies:
        return ""

    fig, axes = plt.subplots(len(case_studies), 2,
                              figsize=(14, 4.5 * len(case_studies)))
    if len(case_studies) == 1:
        axes = [axes]

    fig.suptitle("RQ1 — Effectiveness: All Case Studies",
                 fontsize=14, fontweight="bold", y=1.01)

    _METHOD_COLORS_LOCAL = {
        "IIR (Bell & Zantedeschi FAccT-24)": "#E74C3C",
        "PRM (Somerstep et al. FAccT-24)":   "#3498DB",
        "CausalMDP-REINFORCE (arXiv-25)":    "#9B59B6",
        "MRO (Yin et al. NeurIPS-23)":       "#F39C12",
        "CMA-ES + Loop-Targeted (Ours)":     "#27AE60",
    }

    for ri, cs in enumerate(case_studies):
        meta    = _CASE_STUDY_META[cs]
        results = all_results[cs]
        methods = list(results.keys())
        names_s = [n.split("(")[0].strip() for n in methods]
        colors  = [_METHOD_COLORS_LOCAL.get(n, "#95A5A6") for n in methods]

        # Col 0: loop amplification
        ax0 = axes[ri][0]
        scores = [results[m].best_score for m in methods]
        bars0  = ax0.barh(names_s, scores, color=colors, alpha=0.85, edgecolor="white")
        ax0.bar_label(bars0, fmt="%.4f", padding=3, fontsize=8)
        ax0.set_title(f"{meta['label']} — Objective Score (↓ better)",
                      fontsize=10, fontweight="bold")
        ax0.invert_xaxis()
        ax0.grid(True, axis="x", alpha=0.3)

        # Col 1: convergence mini
        ax1 = axes[ri][1]
        for i, (name, res) in enumerate(results.items()):
            h = res.convergence_history
            if h:
                c = _METHOD_COLORS_LOCAL.get(name, "#95A5A6")
                ax1.plot(range(1, len(h) + 1), h, color=c, lw=1.8,
                         label=name.split("(")[0].strip())
        ax1.set_title(f"{meta['label']} — Convergence", fontsize=10, fontweight="bold")
        ax1.set_xlabel("Iteration"); ax1.set_ylabel("Best score")
        ax1.grid(True, alpha=0.3)
        if ri == 0:
            ax1.legend(fontsize=7, ncol=1, loc="upper right")

    fig.tight_layout()
    path = str(output_dir / "rq1_all_case_studies_summary.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"\n  Cross-study summary → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="RQ1 — Effectiveness: all baselines vs our method",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # All three case studies, full run
  python rq1_run_all.py --case_studies lending opioid policing --n_calls 50

  # Quick test (fewer evaluations, no slow plots)
  python rq1_run_all.py --case_studies lending --n_calls 10 --quick

  # Baselines only (no CMA)
  python rq1_run_all.py --case_studies lending --no_our_method

Outputs (per case study):
  rq1_<cs>_main_comparison.png    ← all methods × all metrics bar chart
  rq1_<cs>_loop_amplification.png ← PRIMARY metric (our key advantage)
  rq1_<cs>_convergence.png        ← convergence curves
  rq1_<cs>_tradeoff.png           ← fairness–utility scatter
  rq1_<cs>_radar.png              ← multi-metric spider chart
  rq1_<cs>_temporal_stability.png ← long-run fairness evolution
  rq1_<cs>_significance_heatmap.png ← statistical significance
  rq1_<cs>_significance.csv       ← paired t-test (p < 0.05)
  rq1_<cs>_results_table.csv      ← mean ± std per method
  rq1_<cs>_full_results.pkl       ← full OptimizationResult objects
  rq1_all_case_studies_summary.png ← cross-study overview
        """,
    )
    parser.add_argument(
        "--case_studies", nargs="+",
        choices=["lending", "opioid", "policing"],
        default=["lending", "opioid", "policing"],
        help="Case studies to run (default: all three)",
    )
    parser.add_argument("--n_calls",      type=int,  default=50,
                        help="Evaluation budget per method (default: 50)")
    parser.add_argument("--n_reps_stat",  type=int,  default=20,
                        help="Repetitions for statistical tests (default: 20)")
    parser.add_argument("--seed",         type=int,  default=42)
    parser.add_argument("--output_dir",   default="rq1_results",
                        help="Root output directory (default: rq1_results)")
    parser.add_argument("--no_our_method", action="store_true",
                        help="Skip CMA-ES (our method) — baselines only")
    parser.add_argument("--quick",        action="store_true",
                        help="Quick mode: fewer evals, skip slow plots")
    parser.add_argument("--quiet",        action="store_true",
                        help="Suppress per-iteration verbose output")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results:    Dict[str, Dict] = {}
    all_cs_samples: Dict[str, Dict] = {}   # {cs: {method: {metric: [val, ...]}}}

    for cs in args.case_studies:
        try:
            cs_out = run_case_study(
                case_study     = cs,
                output_dir     = output_dir,
                n_calls        = args.n_calls,
                n_reps_stat    = args.n_reps_stat,
                seed           = args.seed,
                run_our_method = not args.no_our_method,
                quick          = args.quick,
                verbose        = not args.quiet,
            )
            # Support both old (plain dict) and new (dict with results+samples) format
            if isinstance(cs_out, dict) and "results" in cs_out:
                all_results[cs]  = cs_out["results"]
                all_cs_samples[cs] = cs_out.get("samples", {})
            else:
                all_results[cs]  = cs_out
                all_cs_samples[cs] = {}
        except Exception as e:
            print(f"\n[ERROR] {cs} failed: {e}")
            import traceback
            traceback.print_exc()

    # Cross-study summary figures
    if len(all_results) > 1:
        try:
            from rq1_visualization import plot_cross_study_summary_enhanced
            cross_paths = plot_cross_study_summary_enhanced(
                all_cs_samples, all_results, output_dir)
            print(f"  Cross-study figures: {len(cross_paths)} saved")
        except Exception as _e:
            print(f"  [WARN] Cross-study figures failed: {_e}")
            try:
                plot_cross_study_summary(all_results, output_dir)
            except Exception: pass

    # Save combined pkl
    combined_pkl = output_dir / "rq1_all_results_combined.pkl"
    with open(combined_pkl, "wb") as f:
        pickle.dump(all_results, f)
    print(f"\n  Combined pkl → {combined_pkl}")

    print("\n" + "=" * 80)
    print("  RQ1 COMPLETE")
    print("=" * 80)
    print(f"\n  All outputs in: {output_dir}/")
    print(f"  Case studies:   {list(all_results.keys())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
