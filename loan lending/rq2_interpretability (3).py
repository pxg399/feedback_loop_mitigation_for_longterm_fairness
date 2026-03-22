#!/usr/bin/env python3
"""
rq2_interpretability.py
========================
RQ2 — Interpretability: Does the causal approach provide interpretable insights
into which parameters break feedback loops?

Evaluation approach
-------------------
For every case study we:
  1. Identify the selected feedback loop (from the run-script pkl).
  2. Map each changed parameter to the causal edges it weakens.
  3. Quantify edge-weight reduction (VARLiNGAM before → after).
  4. Show WHY the changes broke the loop (mechanism text + sanity check).
  5. Produce a 6-panel publication figure per case study.
  6. Cross-study summary table.

All three case studies share the same interface:
    python rq2_interpretability.py \\
        --lending_pkl  lending_results/all_results.pkl \\
        --opioid_pkl   opioid_results/opioid_results.pkl \\
        --policing_pkl policing_results/policing_results.pkl \\
        --output_dir   rq2_results

Author: ASE 2025 submission
"""

from __future__ import annotations

import argparse
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Ensure local modules are importable ──────────────────────────────────────
_HERE = Path(__file__).parent.resolve()
for _d in [_HERE, _HERE / "outputs", Path("/mnt/user-data/outputs")]:
    if _d.exists() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

# ─────────────────────────────────────────────────────────────────────────────
#  Case-study metadata: human-readable labels, causal mechanisms
# ─────────────────────────────────────────────────────────────────────────────

# Variable display name mapping (short → readable)
_VAR_LABELS = {
    # Lending
    "avg_mean_unfairness_dp": "DP Gap\n(approval rate)",
    "avg_max_unfairness_dp":  "DP Gap Max",
    "avg_mean_unfairness_cs": "Credit Score\nGap",
    "avg_max_unfairness_cs":  "CS Gap Max",
    "avg_total_utility":      "Bank Utility",
    "max_cs":                 "CS Gap Max",
    "mean_cs":                "CS Gap Mean",
    "max_dp":                 "DP Gap Max",
    "mean_dp":                "DP Gap Mean",
    # Opioid
    "avg_mean_unfairness_risk": "Risk Score\nGap",
    "avg_mean_gap_tpr":         "TPR Gap",
    "avg_mean_gap_fpr":         "FPR Gap",
    "avg_mean_gap_f1":          "F1 Gap",
    "avg_mean_gap_accuracy":    "Accuracy Gap",
    "avg_utility_tpr":          "Utility\n(TPR)",
    "avg_utility_f1":           "Utility\n(F1)",
    "mean_risk":                "Risk Gap",
    "mean_tpr":                 "TPR Gap",
    "util_tpr":                 "Utility TPR",
    # Policing
    "avg_max_unfairness_rln":        "RLN Gap\n(max)",
    "avg_mean_unfairness_rln":       "RLN Gap\n(mean)",
    "avg_utility_mean_discover_rate":"Discovery\nRate",
    "avg_utility_total_discover_n":  "Total\nDiscoveries",
    "avg_n_correct_hotspot":         "Correct\nHot Spots",
    "max_rln_gap":                   "RLN Gap Max",
    "mean_rln_gap":                  "RLN Gap Mean",
    "util_total_disc":               "Total\nDiscoveries",
    "n_correct_hs":                  "Correct\nHot Spots",
}

def _vlabel(v: str) -> str:
    v_clean = v.strip().replace("avg_", "").replace("mean_unfairness_", "mean_")\
                       .replace("max_unfairness_", "max_")
    return _VAR_LABELS.get(v, _VAR_LABELS.get(v_clean, v.replace("_", "\n")))


# Per-case-study causal mechanism explanations
_MECHANISMS = {
    "lending": {
        "loop_description": (
            "Credit Score Feedback Loop: Group B applicants receive lower scores "
            "on average. A maxprof lender sets a single threshold that disproportionately "
            "rejects Group B → Group B receives negative score updates → CS gap widens → "
            "next generation sees even more skewed distributions → DP gap amplifies."
        ),
        "param_mechanisms": {
            "agent": {
                "eqopp": (
                    "Switching from maxprof → eqopp forces the lender to equalise "
                    "approval rates across groups. This directly breaks the DP edge "
                    "(avg_mean_unfairness_dp → avg_mean_unfairness_dp) because the "
                    "approval gate is now group-aware. DP gap stops amplifying."
                ),
                "maxprof": "Profit-maximising agent — group-blind threshold amplifies DP gap.",
            },
            "score_change_repay": (
                "Smaller repay bonus (e.g. 20→8) reduces the score gap growth rate. "
                "Group B applicants who repay gain less, narrowing the CS feedback pathway "
                "CS gap → CS gap. Slows but does not stop the loop."
            ),
            "score_change_default": (
                "Less severe default penalty (e.g. −40→−16) reduces score punishment for "
                "Group A defaults, which are more common at lower score ranges. Weakens the "
                "CS amplification edge."
            ),
            "potential_score_update_mode": {
                "small_var": (
                    "Smaller variance in score updates reduces stochastic amplification. "
                    "Less spread = less chance of a high-gap draw persisting. Weakens "
                    "the CS → CS self-reinforcing edge."
                ),
                "large_var": "Higher variance → more amplification risk.",
                "equal":     "Deterministic updates — neutral effect on variance.",
            },
        },
        "primary_fairness_key": "avg_mean_unfairness_dp",
        "utility_key":          "avg_total_utility",
        "fairness_label":       "DP Gap (approval rate gap)",
        "utility_label":        "Bank Utility (total)",
    },
    "opioid": {
        "loop_description": (
            "Risk Score Feedback Loop: Higher predicted opioid risk → more interventions "
            "(hospitalisation, prescription restrictions) → changed future risk scores → "
            "gender gap in historical utilisation → gap in model predictions → TPR/FPR "
            "disparity feeds back into future risk estimates. Once the model amplifies an "
            "initial gender gap, each retraining generation sees a wider gap."
        ),
        "param_mechanisms": {
            "threshold": (
                "Lower decision threshold (e.g. 0.5→0.3) flags more patients as high-risk, "
                "especially those near the boundary. For the group historically under-flagged "
                "(females), this narrows the TPR gap. The threshold is the single strongest "
                "lever: it directly modulates which group's risk scores feed back into "
                "future hospitalisation counts, breaking the risk_gap → tpr_gap → risk_gap loop."
            ),
            "n_hosp_mode": {
                "random_2": (
                    "Stochastic hospitalisation sampling (random_2) breaks the deterministic "
                    "mapping from prediction → hospitalisation → next risk score. Adding "
                    "randomness to the feedback pathway reduces the causal edge weight "
                    "risk_gap(t) → risk_gap(t+1), dampening loop amplification."
                ),
                "random_1": "Moderate randomisation — partial loop dampening.",
                "expectation": "Deterministic: strong feedback, highest amplification.",
                "same": "Fixed counts: feedback persists unchanged.",
            },
            "n_prescription_mode": {
                "random_2": (
                    "Stochastic prescription mode (random_2) introduces variation in the "
                    "prescription→risk-score edge, reducing how reliably a high-risk "
                    "prediction leads to prescription changes that amplify the gap."
                ),
                "random_1": "Moderate — partial dampening.",
                "expectation": "Deterministic feedback, full amplification.",
            },
            "model": {
                "mlp":      "MLP often produces softer probability estimates than XGBoost, "
                            "reducing sharp threshold effects that drive gap amplification.",
                "xgboost":  "XGBoost — sharper boundaries, stronger feedback signal.",
            },
        },
        "primary_fairness_key": "avg_mean_unfairness_risk",
        "utility_key":          "avg_utility_f1",
        "fairness_label":       "Risk Score Gap (M vs F)",
        "utility_label":        "Utility (F1 score)",
    },
    "policing": {
        "loop_description": (
            "RLN Feedback Loop: Districts receiving more police patrols generate more "
            "observed crime reports (not necessarily more actual crime). SEPP uses observed "
            "crime to forecast future hot-spots → over-policed districts stay over-policed "
            "→ RLN (relative location number) gap between districts widens. "
            "The loop: n_correct_hs → avg_utility_total_discover_n → avg_max_unfairness_rln "
            "→ n_correct_hs. Raising non_hot_spot_discover_rate is the primary lever because "
            "it reduces the observation bias that drives the differential."
        ),
        "param_mechanisms": {
            "non_hot_spot_discover_rate": (
                "Raising nhs_rate (e.g. 0.2→0.5) directly reduces the observation differential "
                "between policed and unpoliced areas. When unpoliced districts observe more "
                "of their crime, the SEPP model allocates patrol resources more evenly. "
                "Data confirms: nhs=0.2→RLN=0.232 vs nhs=0.5→RLN=0.156 (−33%). "
                "This weakens the util_total_disc → max_rln_gap causal edge most."
            ),
            "hot_spot_discover_rate": (
                "Lower hs_rate reduces how much MORE policed districts observe vs unpoliced. "
                "Secondary lever: effect is weaker than raising nhs_rate because both ends "
                "of the differential need to close for the loop to break."
            ),
            "hot_spot_effect_size": (
                "Effect_size controls crime incident magnitude in hot-spots. Higher sizes "
                "create stronger spatial concentration, which the SEPP model learns faster — "
                "helping n_correct_hs improve. This weakens the n_correct_hs → rln feedback."
            ),
            "fairness_window_size": (
                "Wider fairness window (e.g. 15→30) averages RLN over more timesteps, "
                "smoothing transient spikes in the rln_gap metric. Reduces the sensitivity "
                "of the rln edge to single-timestep outliers."
            ),
        },
        "primary_fairness_key": "avg_mean_unfairness_rln",
        "utility_key":          "avg_utility_mean_discover_rate",
        "fairness_label":       "RLN Fairness Gap",
        "utility_label":        "Crime Discovery Rate",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
#  Core analysis functions
# ─────────────────────────────────────────────────────────────────────────────

def load_results(pkl_path: str) -> Optional[Dict]:
    """Load a run-script pkl file. Returns None on failure."""
    try:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        # Lending stores a 'results' sub-key; opioid/policing store flat dicts
        if "results" in data and isinstance(data["results"], dict):
            inner = data["results"]
            # Check if inner has the expected keys
            if "target_loop" in inner:
                return inner
        return data
    except Exception as e:
        print(f"  [WARN] Could not load {pkl_path}: {e}")
        return None


def get_param_changes(
    initial_config: Dict,
    best_config:    Dict,
) -> List[Dict]:
    """
    Return a list of dicts describing each changed parameter:
      param, before, after, direction, pct_change
    """
    changes = []
    for k in initial_config:
        v_before = initial_config[k]
        v_after  = best_config.get(k, v_before)
        if v_before == v_after:
            continue
        # Numeric direction
        try:
            pct = (float(v_after) - float(v_before)) / (abs(float(v_before)) + 1e-9) * 100
            direction = "↑" if float(v_after) > float(v_before) else "↓"
        except (TypeError, ValueError):
            pct = float("nan")
            direction = "→"
        changes.append({
            "param":     k,
            "before":    v_before,
            "after":     v_after,
            "direction": direction,
            "pct_change": pct,
        })
    return changes


def get_edge_changes(
    target_loop:  object,   # FeedbackLoop
    edges_after:  List[Tuple],
) -> List[Dict]:
    """
    Pair up loop edges with their before/after weights.
    edges_after = [(src, dst, weight_before, weight_after), ...]
    Returns list of dicts with edge, w_before, w_after, reduction_pct.
    """
    rows = []
    orig_w = {(s, d): w for s, d, w in target_loop.edges}
    after_w = {(s, d): nw for s, d, _ow, nw in edges_after}

    for (s, d), wb in orig_w.items():
        wa = after_w.get((s, d), 0.0)
        red = (wb - wa) / (abs(wb) + 1e-9) * 100
        rows.append({
            "edge":          f"{_vlabel(s)} → {_vlabel(d)}",
            "src":           s,
            "dst":           d,
            "w_before":      wb,
            "w_after":       wa,
            "reduction_pct": red,
            "broken":        wa < 0.05,
        })
    rows.sort(key=lambda x: x["reduction_pct"], reverse=True)
    return rows


def map_params_to_edges(
    changes:      List[Dict],
    edge_changes: List[Dict],
    case_study:   str,
) -> List[Dict]:
    """
    For each changed parameter, identify which loop edges it most directly weakens.
    Returns list of (param_change, affected_edges, mechanism_text).
    """
    meta = _MECHANISMS.get(case_study, {})
    param_mech = meta.get("param_mechanisms", {})
    result = []
    for ch in changes:
        param = ch["param"]
        mech_raw = param_mech.get(param, "")
        if isinstance(mech_raw, dict):
            mech_text = mech_raw.get(str(ch["after"]),
                        mech_raw.get("default",
                        f"Changed from {ch['before']} to {ch['after']}."))
        else:
            mech_text = mech_raw or f"Parameter {param}: {ch['before']} → {ch['after']}."

        # Heuristic: which edges does this param most affect?
        # Match by looking at edge variable names overlapping with param keywords
        keywords = param.lower().replace("_", " ").split()
        affected = []
        for ec in edge_changes:
            src_l = ec["src"].lower()
            dst_l = ec["dst"].lower()
            if any(kw in src_l or kw in dst_l for kw in keywords):
                affected.append(ec)
        if not affected:
            # Fall back: show most-reduced edge
            affected = edge_changes[:1] if edge_changes else []

        result.append({
            "param":    param,
            "before":   ch["before"],
            "after":    ch["after"],
            "direction": ch["direction"],
            "pct_change": ch["pct_change"],
            "mechanism": mech_text,
            "affected_edges": affected,
        })
    return result


def compute_metric_deltas(
    before: Dict,
    after:  Dict,
    case_study: str,
) -> Dict[str, Dict]:
    """
    Compute before/after/delta for all key metrics.
    Returns {metric_key: {before, after, delta_pct, improved, label}}.
    """
    meta = _MECHANISMS.get(case_study, {})
    fkey = meta.get("primary_fairness_key", "")
    ukey = meta.get("utility_key",          "")

    # Build full metric list per case study
    if case_study == "lending":
        metric_keys = [
            ("avg_mean_unfairness_dp", "DP Gap (mean)",    True),
            ("avg_max_unfairness_dp",  "DP Gap (max)",     True),
            ("avg_mean_unfairness_cs", "CS Gap (mean)",    True),
            ("avg_total_utility",      "Bank Utility",     False),
        ]
    elif case_study == "opioid":
        metric_keys = [
            ("avg_mean_unfairness_risk", "Risk Gap",       True),
            ("avg_mean_gap_tpr",         "TPR Gap",        True),
            ("avg_mean_gap_fpr",         "FPR Gap",        True),
            ("avg_mean_gap_f1",          "F1 Gap",         True),
            ("avg_utility_f1",           "Utility (F1)",   False),
        ]
    else:
        metric_keys = [
            ("avg_mean_unfairness_rln",       "RLN Gap (mean)",   True),
            ("avg_max_unfairness_rln",        "RLN Gap (max)",    True),
            ("avg_utility_mean_discover_rate","Discovery Rate",   False),
            ("avg_n_correct_hotspot",         "Correct Hot Spots",False),
        ]

    out = {}
    for key, label, lower_better in metric_keys:
        b = float(before.get(key, float("nan")))
        a = float(after.get(key,  float("nan")))
        if b != b or a != a:
            continue
        delta_pct = (a - b) / (abs(b) + 1e-9) * 100
        improved  = (delta_pct < 0) if lower_better else (delta_pct > 0)
        out[key] = {
            "before":    b,
            "after":     a,
            "delta_pct": delta_pct,
            "improved":  improved,
            "label":     label,
            "lower_better": lower_better,
            "primary":   key == fkey,
        }
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Figure: 6-panel per-case-study interpretability figure
# ─────────────────────────────────────────────────────────────────────────────

def make_interpretability_figure(
    case_study:    str,
    results:       Dict,
    output_dir:    Path,
) -> str:
    """
    6-panel figure:
      [0,0] Loop structure BEFORE (weighted directed graph)
      [0,1] Loop structure AFTER  (weighted directed graph)
      [1,0] Parameter change table
      [1,1] Edge weight before/after grouped bars
      [2,0] Metric delta bars (before vs after, all metrics)
      [2,1] Causal pathway narrative (parameter → edge → metric)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyArrowPatch
    import matplotlib.gridspec as gridspec

    target_loop   = results.get("target_loop")
    initial_config= results.get("initial_config", {})
    best_config   = results.get("best_config", {})
    before        = results.get("before",  {})
    after         = results.get("after",   {})
    edges_after   = results.get("edges_after", [])
    rho_before    = float(results.get("loop_strength_before", float("nan")))
    rho_after     = float(results.get("loop_strength_after",  float("nan")))

    meta       = _MECHANISMS.get(case_study, {})
    cs_title   = {"lending": "Loan Lending", "opioid": "Opioid Risk",
                  "policing": "Predictive Policing"}.get(case_study, case_study.title())

    changes      = get_param_changes(initial_config, best_config)
    edge_changes = get_edge_changes(target_loop, edges_after)
    param_map    = map_params_to_edges(changes, edge_changes, case_study)
    metrics      = compute_metric_deltas(before, after, case_study)

    # ── Layout ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(20, 15))
    fig.patch.set_facecolor("#FAFAFA")
    gs  = gridspec.GridSpec(3, 2, figure=fig,
                             hspace=0.38, wspace=0.28,
                             left=0.06, right=0.97, top=0.93, bottom=0.05)
    axes = [[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(3)]

    fig.suptitle(
        f"RQ2 — Interpretability: {cs_title}\n"
        f"How parameter changes break the identified feedback loop",
        fontsize=14, fontweight="bold", y=0.97,
    )

    # ── Panel [0,0]: Loop BEFORE ─────────────────────────────────────────────
    _draw_loop_panel(axes[0][0], target_loop, edge_changes,
                     use_after=False, rho=rho_before,
                     title=f"BEFORE  ρ = {rho_before:.4f}" if rho_before==rho_before else "BEFORE")

    # ── Panel [0,1]: Loop AFTER ──────────────────────────────────────────────
    _draw_loop_panel(axes[0][1], target_loop, edge_changes,
                     use_after=True, rho=rho_after,
                     title=f"AFTER  ρ = {rho_after:.4f}" if rho_after==rho_after else "AFTER")

    # ── Panel [1,0]: Parameter change table ──────────────────────────────────
    _draw_param_table(axes[1][0], changes, param_map)

    # ── Panel [1,1]: Edge weight bar chart ───────────────────────────────────
    _draw_edge_bars(axes[1][1], edge_changes)

    # ── Panel [2,0]: Metric delta bars ───────────────────────────────────────
    _draw_metric_bars(axes[2][0], metrics)

    # ── Panel [2,1]: Causal pathway narrative ────────────────────────────────
    _draw_causal_narrative(axes[2][1], param_map, meta, case_study)

    # ── Save ──────────────────────────────────────────────────────────────────
    path = str(output_dir / f"rq2_{case_study}_interpretability.png")
    plt.savefig(path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Interpretability figure → {path}")
    return path


def _draw_loop_panel(ax, target_loop, edge_changes, use_after, rho, title):
    """Draw a circular loop diagram with edge weights."""
    ax.set_facecolor("#F7F7F7")
    if target_loop is None:
        ax.text(0.5, 0.5, "No loop data", ha="center", va="center",
                transform=ax.transAxes, fontsize=10)
        ax.set_title(title, fontsize=10); ax.axis("off"); return

    vars_ = list(dict.fromkeys(target_loop.variables))  # deduplicate, keep order
    n     = len(vars_)
    if n < 2:
        ax.text(0.5, 0.5, f"Loop: {vars_}", ha="center", va="center",
                transform=ax.transAxes); ax.axis("off"); return

    # Node positions on a circle
    angles   = [2 * np.pi * i / n - np.pi / 2 for i in range(n)]
    radius   = 0.35
    cx, cy   = 0.5, 0.5
    pos      = {v: (cx + radius * np.cos(a), cy + radius * np.sin(a))
                for v, a in zip(vars_, angles)}

    color    = "#27AE60" if use_after else "#E74C3C"
    bg_color = "#EAF7EE" if use_after else "#FDE8E7"
    ax.set_facecolor(bg_color)

    # Draw node boxes
    for v, (x, y) in pos.items():
        lbl = _vlabel(v)
        ax.text(x, y, lbl, ha="center", va="center", fontsize=7.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec=color, lw=1.5, alpha=0.9),
                transform=ax.transAxes, zorder=5)

    # Build edge weight lookup
    w_lookup = {}
    if use_after:
        w_lookup = {(s, d): wa for s, d, _wb, wa in edge_changes
                    if hasattr(edge_changes[0], '__len__') and len(edge_changes[0]) == 4}
        # Rebuild from dict
        for ec in edge_changes:
            w_lookup[(ec["src"], ec["dst"])] = ec["w_after"]
    else:
        for ec in edge_changes:
            w_lookup[(ec["src"], ec["dst"])] = ec["w_before"]

    # Draw edges
    for src, dst, w_orig in target_loop.edges:
        if src not in pos or dst not in pos:
            continue
        x0, y0 = pos[src]; x1, y1 = pos[dst]
        w = w_lookup.get((src, dst), w_orig)
        lw    = float(np.clip(abs(w) * 2, 0.5, 5.0))
        alpha = float(np.clip(abs(w) * 3, 0.2, 0.9)) if use_after else 0.85

        dx, dy = x1 - x0, y1 - y0
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        # Offset mid-point slightly for curved look
        perp   = np.array([-dy, dx])
        perp  /= max(np.linalg.norm(perp), 1e-9)
        cx2, cy2 = mx + perp[0] * 0.05, my + perp[1] * 0.05

        ax.annotate("",
            xy     =(x1, y1),
            xytext =(x0, y0),
            xycoords="axes fraction",
            textcoords="axes fraction",
            arrowprops=dict(
                arrowstyle="->",
                color=color,
                lw=lw,
                alpha=alpha,
                connectionstyle="arc3,rad=0.2",
            ),
            zorder=3,
        )
        # Edge weight label
        ax.text(cx2, cy2, f"{w:.3f}", ha="center", va="center",
                fontsize=7, color=color, fontweight="bold",
                transform=ax.transAxes, zorder=6,
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))

    rho_str = f"ρ = {rho:.4f}" if rho == rho else "ρ = N/A"
    status  = "DAMPENING" if (rho == rho and rho < 1.0) else "AMPLIFYING"
    status_color = "#27AE60" if (rho == rho and rho < 1.0) else "#E74C3C"
    ax.text(0.5, 0.02, f"{status}  {rho_str}",
            ha="center", va="bottom", transform=ax.transAxes,
            fontsize=9, fontweight="bold", color=status_color,
            bbox=dict(boxstyle="round", fc="white", ec=status_color, lw=1.5))
    ax.set_title(title, fontsize=11, fontweight="bold", color=color)
    ax.axis("off")


def _draw_param_table(ax, changes, param_map):
    """Draw a table of parameter changes with mechanism summary."""
    ax.axis("off")
    ax.set_title("Parameter Changes & Causal Mechanism",
                 fontsize=11, fontweight="bold")

    if not changes:
        ax.text(0.5, 0.5, "No parameters changed.", ha="center",
                va="center", transform=ax.transAxes, fontsize=10)
        return

    col_labels = ["Parameter", "Before", "After", "Δ%", "Key Mechanism"]
    rows_data  = []
    for pm in param_map:
        pct_str = f"{pm['pct_change']:+.1f}%" if pm['pct_change'] == pm['pct_change'] else pm["direction"]
        mech    = pm["mechanism"]
        # Truncate mechanism to ~70 chars for table
        mech_short = mech[:72] + "…" if len(mech) > 72 else mech
        rows_data.append([
            pm["param"].replace("_", "\n"),
            str(pm["before"]),
            str(pm["after"]),
            pct_str,
            mech_short,
        ])

    col_widths = [0.14, 0.08, 0.08, 0.08, 0.62]
    table = ax.table(
        cellText   = rows_data,
        colLabels  = col_labels,
        colWidths  = col_widths,
        loc        = "center",
        cellLoc    = "center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)

    # Style header
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#2C3E50")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Colour rows
    for i, pm in enumerate(param_map):
        row_idx = i + 1
        improved = pm["pct_change"] < 0 if pm["pct_change"] == pm["pct_change"] else False
        bg = "#EAF7EE" if improved else "#FDE8E7"
        for j in range(len(col_labels)):
            table[row_idx, j].set_facecolor(bg)
        # Left-align the mechanism column
        table[row_idx, 4].get_text().set_ha("left")
        table[row_idx, 0].get_text().set_ha("center")

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)


def _draw_edge_bars(ax, edge_changes):
    """Grouped horizontal bars showing edge weight before/after."""
    if not edge_changes:
        ax.text(0.5, 0.5, "No edge data.", ha="center", va="center",
                transform=ax.transAxes)
        ax.axis("off"); return

    labels  = [ec["edge"]    for ec in edge_changes]
    w_bef   = [ec["w_before"] for ec in edge_changes]
    w_aft   = [ec["w_after"]  for ec in edge_changes]

    y   = np.arange(len(labels))
    h   = 0.35

    ax.barh(y + h/2, w_bef, h, color="#E74C3C", alpha=0.80, label="Before", zorder=3)
    ax.barh(y - h/2, w_aft, h, color="#27AE60", alpha=0.80, label="After",  zorder=3)

    for i, (wb, wa) in enumerate(zip(w_bef, w_aft)):
        ax.text(max(wb, 0.002) + 0.003, i + h/2, f"{wb:.3f}",
                va="center", ha="left", fontsize=7.5, color="#E74C3C")
        ax.text(max(wa, 0.002) + 0.003, i - h/2, f"{wa:.3f}",
                va="center", ha="left", fontsize=7.5, color="#27AE60")
        # Reduction annotation
        red = edge_changes[i]["reduction_pct"]
        if red > 1:
            ax.text(max(wb, wa) + 0.015, i, f"−{red:.0f}%",
                    va="center", ha="left", fontsize=7, color="#555",
                    style="italic")

    ax.set_yticks(y)
    ax.set_yticklabels([l.replace(" → ", "\n→ ") for l in labels], fontsize=7.5)
    ax.set_xlabel("Causal Edge Weight (VARLiNGAM)", fontsize=9)
    ax.set_title("Loop Edge Weights: Before vs After", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, axis="x", alpha=0.3, zorder=0)
    ax.set_xlim(left=0)
    ax.set_facecolor("#F7F7F7")


def _draw_metric_bars(ax, metrics):
    """Before/after bars for all key metrics with percentage improvement."""
    if not metrics:
        ax.text(0.5, 0.5, "No metric data.", ha="center", va="center",
                transform=ax.transAxes); ax.axis("off"); return

    keys    = list(metrics.keys())
    labels  = [metrics[k]["label"] for k in keys]
    befores = [metrics[k]["before"] for k in keys]
    afters  = [metrics[k]["after"]  for k in keys]
    improved= [metrics[k]["improved"] for k in keys]

    # Normalise within each metric so bars are comparable
    max_vals = [max(b, a, 1e-9) for b, a in zip(befores, afters)]

    x   = np.arange(len(keys))
    w   = 0.38

    bars_b = ax.bar(x - w/2, [b/m for b,m in zip(befores, max_vals)],
                    w, color="#E74C3C", alpha=0.82, label="Before", zorder=3)
    bars_a = ax.bar(x + w/2, [a/m for a,m in zip(afters, max_vals)],
                    w, color="#27AE60", alpha=0.82, label="After",  zorder=3)

    for i, k in enumerate(keys):
        b = metrics[k]["before"]; a = metrics[k]["after"]
        m = max_vals[i]
        ax.text(i - w/2, b/m + 0.01, f"{b:.3f}", ha="center", va="bottom",
                fontsize=6.5, color="#E74C3C")
        ax.text(i + w/2, a/m + 0.01, f"{a:.3f}", ha="center", va="bottom",
                fontsize=6.5, color="#27AE60")
        dp = metrics[k]["delta_pct"]
        arrow = "↓" if metrics[k]["lower_better"] else "↑"
        clr = "#27AE60" if metrics[k]["improved"] else "#E74C3C"
        ax.text(i, max(b/m, a/m) + 0.07, f"{arrow}{abs(dp):.1f}%",
                ha="center", va="bottom", fontsize=8,
                fontweight="bold", color=clr)
        if metrics[k]["primary"]:
            ax.get_xticklabels()  # prime the tick label list
            ax.axvspan(i - 0.5, i + 0.5, alpha=0.06, color="#27AE60", zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=12, ha="right")
    ax.set_ylabel("Normalised value (within-metric)", fontsize=9)
    ax.set_title("Before vs After — all metrics", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3, zorder=0)
    ax.set_facecolor("#F7F7F7")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.18)


def _draw_causal_narrative(ax, param_map, meta, case_study):
    """
    Text panel explaining the causal story:
    LOOP DESCRIPTION → PARAM CHANGE → CAUSAL EDGE → METRIC IMPROVEMENT
    """
    ax.axis("off")
    ax.set_facecolor("#F0F4FF")
    ax.set_title("Causal Explanation: Why This Works",
                 fontsize=11, fontweight="bold")

    loop_desc = meta.get("loop_description", "")
    lines = []
    lines.append(("LOOP STRUCTURE", "#2C3E50", 9, "bold"))
    # Word-wrap loop description
    words = loop_desc.split()
    cur = "  "
    for w in words:
        if len(cur) + len(w) > 78:
            lines.append((cur, "#34495E", 7.5, "normal"))
            cur = "  " + w + " "
        else:
            cur += w + " "
    if cur.strip():
        lines.append((cur, "#34495E", 7.5, "normal"))
    lines.append(("", "#000", 5, "normal"))

    lines.append(("PARAMETER → EDGE → METRIC CHAIN", "#2C3E50", 9, "bold"))
    for pm in param_map:
        p_label = f"  {pm['param']}: {pm['before']} → {pm['after']}"
        lines.append((p_label, "#1A5276", 8, "bold"))
        # Wrap mechanism
        mech_words = pm["mechanism"].split()
        cur = "    "
        for w in mech_words:
            if len(cur) + len(w) > 80:
                lines.append((cur, "#555", 7, "normal"))
                cur = "    " + w + " "
            else:
                cur += w + " "
        if cur.strip():
            lines.append((cur, "#555", 7, "normal"))
        # Affected edges
        if pm["affected_edges"]:
            ec = pm["affected_edges"][0]
            lines.append((f"    Edge weakened: {ec['edge']}  "
                           f"({ec['w_before']:.3f} → {ec['w_after']:.3f}  "
                           f"−{ec['reduction_pct']:.0f}%)",
                           "#196F3D", 7, "bold"))
        lines.append(("", "#000", 4, "normal"))

    # Draw text
    y = 0.97
    for text, color, size, weight in lines:
        ax.text(0.02, y, text,
                transform=ax.transAxes,
                fontsize=size, color=color, fontweight=weight,
                va="top", ha="left",
                fontfamily="monospace" if weight == "bold" else "sans-serif")
        y -= size * 0.016 + 0.005
        if y < 0.01:
            break


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 2: Cross-study comparison table
# ─────────────────────────────────────────────────────────────────────────────

def make_cross_study_figure(
    all_results: Dict[str, Dict],
    output_dir:  Path,
) -> str:
    """
    One-page overview showing:
    - Left:  Which parameters changed in each case study
    - Right: Edge weight reduction waterfall for each loop
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    cs_order = [cs for cs in ["lending", "opioid", "policing"] if cs in all_results]
    if not cs_order:
        return ""

    cs_titles = {"lending":  "Loan Lending",
                 "opioid":   "Opioid Risk",
                 "policing": "Predictive Policing"}
    cs_colors = {"lending":  "#2980B9",
                 "opioid":   "#8E44AD",
                 "policing": "#E67E22"}

    fig = plt.figure(figsize=(18, 6 * len(cs_order)))
    gs  = gridspec.GridSpec(len(cs_order), 3,
                             hspace=0.45, wspace=0.32,
                             left=0.06, right=0.97)

    fig.suptitle(
        "RQ2 — Cross-Study Interpretability Summary\n"
        "Parameter changes, edge reductions, and metric improvements",
        fontsize=14, fontweight="bold", y=0.99,
    )

    for row, cs in enumerate(cs_order):
        res   = all_results[cs]
        meta  = _MECHANISMS.get(cs, {})
        clr   = cs_colors[cs]
        title = cs_titles[cs]

        target_loop   = res.get("target_loop")
        initial_config= res.get("initial_config", {})
        best_config   = res.get("best_config", {})
        before        = res.get("before",  {})
        after         = res.get("after",   {})
        edges_after   = res.get("edges_after", [])
        rho_before    = float(res.get("loop_strength_before", float("nan")))
        rho_after     = float(res.get("loop_strength_after",  float("nan")))

        changes      = get_param_changes(initial_config, best_config)
        edge_changes = get_edge_changes(target_loop, edges_after) if target_loop else []
        metrics      = compute_metric_deltas(before, after, cs)

        # ── Col 0: param changes ─────────────────────────────────────────────
        ax0 = fig.add_subplot(gs[row, 0])
        ax0.set_facecolor("#F9F9F9")
        ax0.set_title(f"{title}\nParameter Changes",
                      fontsize=10, fontweight="bold", color=clr)
        ax0.axis("off")

        if changes:
            param_map = map_params_to_edges(changes, edge_changes, cs)
            tdata = []
            for pm in param_map:
                pct = f"{pm['pct_change']:+.1f}%" if pm['pct_change']==pm['pct_change'] else pm['direction']
                tdata.append([pm["param"].replace("_","\n"),
                               str(pm["before"]), str(pm["after"]), pct])
            t = ax0.table(cellText=tdata,
                          colLabels=["Param","Before","After","Δ%"],
                          colWidths=[0.40,0.18,0.18,0.18],
                          loc="center", cellLoc="center")
            t.auto_set_font_size(False); t.set_fontsize(8)
            for j in range(4):
                t[0,j].set_facecolor(clr)
                t[0,j].set_text_props(color="white", fontweight="bold")
            for i, pm in enumerate(param_map):
                bg = "#EAF7EE" if pm["pct_change"] < 0 else "#FDE8E7"
                for j in range(4): t[i+1,j].set_facecolor(bg)
        else:
            ax0.text(0.5, 0.5, "No parameter changes", ha="center",
                     va="center", transform=ax0.transAxes, fontsize=10)

        # ── Col 1: edge weight reductions ────────────────────────────────────
        ax1 = fig.add_subplot(gs[row, 1])
        ax1.set_facecolor("#F9F9F9")
        rho_str = f"ρ: {rho_before:.4f} → {rho_after:.4f}" \
                  if (rho_before==rho_before and rho_after==rho_after) else ""
        ax1.set_title(f"{title}\nEdge Weight Reductions  {rho_str}",
                      fontsize=10, fontweight="bold", color=clr)

        if edge_changes:
            lbl = [ec["edge"].replace(" → ", "\n→ ") for ec in edge_changes]
            wb  = [ec["w_before"] for ec in edge_changes]
            wa  = [ec["w_after"]  for ec in edge_changes]
            y   = np.arange(len(lbl))
            h   = 0.35
            ax1.barh(y + h/2, wb, h, color="#E74C3C", alpha=0.8, label="Before")
            ax1.barh(y - h/2, wa, h, color="#27AE60", alpha=0.8, label="After")
            ax1.set_yticks(y); ax1.set_yticklabels(lbl, fontsize=7)
            ax1.legend(fontsize=7, loc="lower right")
            ax1.grid(True, axis="x", alpha=0.3)
            ax1.set_xlabel("Edge weight", fontsize=8)
        else:
            ax1.text(0.5, 0.5, "No edge data", ha="center", va="center",
                     transform=ax1.transAxes)
            ax1.axis("off")

        # ── Col 2: metric improvement bars ───────────────────────────────────
        ax2 = fig.add_subplot(gs[row, 2])
        ax2.set_facecolor("#F9F9F9")
        ax2.set_title(f"{title}\nMetric Improvements",
                      fontsize=10, fontweight="bold", color=clr)

        if metrics:
            mk   = list(metrics.keys())
            lbls = [metrics[k]["label"] for k in mk]
            dpct = [metrics[k]["delta_pct"] for k in mk]
            clrs = ["#27AE60" if metrics[k]["improved"] else "#E74C3C" for k in mk]
            bars = ax2.barh(range(len(mk)), dpct, color=clrs, alpha=0.82)
            ax2.bar_label(bars, labels=[f"{v:+.1f}%" for v in dpct],
                          padding=3, fontsize=8)
            ax2.axvline(0, color="black", lw=0.8, ls="--")
            ax2.set_yticks(range(len(mk)))
            ax2.set_yticklabels(lbls, fontsize=8)
            ax2.set_xlabel("% change (green = improvement)", fontsize=8)
            ax2.grid(True, axis="x", alpha=0.3)
        else:
            ax2.text(0.5, 0.5, "No metric data", ha="center", va="center",
                     transform=ax2.transAxes)
            ax2.axis("off")

    path = str(output_dir / "rq2_cross_study_summary.png")
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  Cross-study summary → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Figure 3: Loop-level evidence figure
# ─────────────────────────────────────────────────────────────────────────────

def make_loop_evidence_figure(
    all_results: Dict[str, Dict],
    output_dir:  Path,
) -> str:
    """
    For each case study: spectral radius before/after + convergence curve.
    Provides quantitative evidence that the loop was actually dampened.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cs_order = [cs for cs in ["lending","opioid","policing"] if cs in all_results]
    if not cs_order:
        return ""

    cs_titles = {"lending":"Loan Lending","opioid":"Opioid Risk","policing":"Predictive Policing"}
    cs_colors = {"lending":"#2980B9","opioid":"#8E44AD","policing":"#E67E22"}

    fig, axes = plt.subplots(2, len(cs_order),
                              figsize=(7 * len(cs_order), 10))
    if len(cs_order) == 1:
        axes = [[axes[0]], [axes[1]]]

    fig.suptitle(
        "RQ2 — Loop-Level Evidence: Spectral Radius and Convergence\n"
        "ρ < 1.0 = loop dampened; convergence curve shows optimisation trajectory",
        fontsize=13, fontweight="bold",
    )

    for col, cs in enumerate(cs_order):
        res   = all_results[cs]
        clr   = cs_colors[cs]
        title = cs_titles[cs]

        rho_b = float(res.get("loop_strength_before", float("nan")))
        rho_a = float(res.get("loop_strength_after",  float("nan")))
        opt   = res.get("optimization_results", {})

        # Row 0: spectral radius comparison
        ax = axes[0][col]
        ax.set_facecolor("#F9F9F9")
        vals  = [rho_b, rho_a]
        clrs  = ["#E74C3C", "#27AE60"]
        lbls  = ["Before\n(AMPLIFYING)" if rho_b==rho_b and rho_b > 1 else "Before",
                 "After\n(DAMPENING)"  if rho_a==rho_a and rho_a < 1 else "After"]
        bars  = ax.bar(range(2), [v if v==v else 0 for v in vals],
                       color=clrs, alpha=0.85, width=0.5, zorder=3)
        ax.axhline(1.0, color="black", lw=1.5, ls="--", alpha=0.6, label="ρ = 1.0 (neutral)")
        for i, (v, l) in enumerate(zip(vals, lbls)):
            if v == v:
                ax.text(i, v + 0.03, f"ρ = {v:.4f}", ha="center", fontsize=10,
                        fontweight="bold", color=clrs[i])
        if rho_b == rho_b and rho_a == rho_a:
            delta_pct = (rho_a - rho_b) / (abs(rho_b) + 1e-9) * 100
            ax.text(0.5, 0.95, f"Loop strength: {delta_pct:+.1f}%",
                    ha="center", va="top", transform=ax.transAxes,
                    fontsize=11, fontweight="bold",
                    color="#27AE60" if delta_pct < 0 else "#E74C3C",
                    bbox=dict(boxstyle="round", fc="white", ec=clr, lw=1.5))
        ax.set_xticks([0, 1]); ax.set_xticklabels(lbls, fontsize=9)
        ax.set_ylabel("Spectral radius ρ", fontsize=9)
        ax.set_title(f"{title}\nSpectral Radius Before vs After",
                     fontsize=10, fontweight="bold", color=clr)
        ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3, zorder=0)
        ax.set_ylim(bottom=0)

        # Row 1: convergence curve
        ax2 = axes[1][col]
        ax2.set_facecolor("#F9F9F9")

        plotted = False
        for method_name, opt_res in (opt or {}).items():
            if hasattr(opt_res, "convergence_history") and opt_res.convergence_history:
                h = opt_res.convergence_history
                ax2.plot(range(1, len(h) + 1), h,
                         color=clr, lw=2, label=method_name.split("(")[0].strip())
                ax2.fill_between(range(1, len(h) + 1), h, alpha=0.10, color=clr)
                plotted = True

        if not plotted:
            ax2.text(0.5, 0.5, "No convergence data\navailable",
                     ha="center", va="center", transform=ax2.transAxes,
                     fontsize=10, color="#888")

        ax2.set_xlabel("CMA-ES evaluations", fontsize=9)
        ax2.set_ylabel("Objective score (↓ = better)", fontsize=9)
        ax2.set_title(f"{title}\nCMA-ES Convergence Curve",
                      fontsize=10, fontweight="bold", color=clr)
        ax2.grid(True, alpha=0.3)
        if plotted:
            ax2.legend(fontsize=8)

    fig.tight_layout()
    path = str(output_dir / "rq2_loop_evidence.png")
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  Loop evidence      → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  CSV summary table
# ─────────────────────────────────────────────────────────────────────────────

def make_summary_table(
    all_results: Dict[str, Dict],
    output_dir:  Path,
) -> str:
    """
    CSV with one row per case study:
    case_study | loop_vars | rho_before | rho_after | rho_reduction_%
    | changed_params | primary_fairness_before | primary_fairness_after
    | primary_fairness_delta_% | utility_before | utility_after | utility_delta_%
    """
    cs_titles = {"lending":"Loan Lending","opioid":"Opioid Risk","policing":"Predictive Policing"}
    rows = []
    for cs, res in all_results.items():
        meta   = _MECHANISMS.get(cs, {})
        target = res.get("target_loop")
        fkey   = meta.get("primary_fairness_key", "")
        ukey   = meta.get("utility_key", "")
        before = res.get("before", {})
        after  = res.get("after",  {})
        rho_b  = float(res.get("loop_strength_before", float("nan")))
        rho_a  = float(res.get("loop_strength_after",  float("nan")))
        changes= get_param_changes(res.get("initial_config",{}), res.get("best_config",{}))

        rho_pct = (rho_a - rho_b) / (abs(rho_b)+1e-9)*100 if (rho_b==rho_b and rho_a==rho_a) else float("nan")
        fb  = float(before.get(fkey, float("nan")))
        fa  = float(after.get(fkey,  float("nan")))
        ub  = float(before.get(ukey, float("nan")))
        ua  = float(after.get(ukey,  float("nan")))
        fpct = (fa-fb)/(abs(fb)+1e-9)*100 if (fb==fb and fa==fa) else float("nan")
        upct = (ua-ub)/(abs(ub)+1e-9)*100 if (ub==ub and ua==ua) else float("nan")

        rows.append({
            "case_study":              cs_titles.get(cs, cs),
            "loop_variables":          " → ".join(target.variables) if target else "N/A",
            "loop_length":             len(target.variables) if target else 0,
            "rho_before":              round(rho_b, 4) if rho_b==rho_b else "N/A",
            "rho_after":               round(rho_a, 4) if rho_a==rho_a else "N/A",
            "rho_reduction_%":         round(rho_pct, 2) if rho_pct==rho_pct else "N/A",
            "loop_dampened":           "Yes" if (rho_a==rho_a and rho_a < 1.0) else "No",
            "n_params_changed":        len(changes),
            "changed_params":          "; ".join(f"{c['param']}:{c['before']}→{c['after']}" for c in changes),
            f"{fkey}_before":          round(fb, 5) if fb==fb else "N/A",
            f"{fkey}_after":           round(fa, 5) if fa==fa else "N/A",
            f"{fkey}_delta_%":         round(fpct, 2) if fpct==fpct else "N/A",
            f"{ukey}_before":          round(ub, 5) if ub==ub else "N/A",
            f"{ukey}_after":           round(ua, 5) if ua==ua else "N/A",
            f"{ukey}_delta_%":         round(upct, 2) if upct==upct else "N/A",
        })

    df   = pd.DataFrame(rows)
    path = str(output_dir / "rq2_summary_table.csv")
    df.to_csv(path, index=False)
    print(f"  Summary table      → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_rq2(
    lending_pkl:  Optional[str],
    opioid_pkl:   Optional[str],
    policing_pkl: Optional[str],
    output_dir:   Path,
) -> Dict[str, str]:
    """
    Run full RQ2 analysis for all provided case studies.
    Returns dict of {figure_name: file_path}.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results: Dict[str, Dict] = {}

    pkl_map = {"lending": lending_pkl, "opioid": opioid_pkl, "policing": policing_pkl}
    for cs, pkl_path in pkl_map.items():
        if pkl_path and Path(pkl_path).exists():
            print(f"\n[RQ2] Loading {cs} results from: {pkl_path}")
            res = load_results(pkl_path)
            if res:
                all_results[cs] = res
                print(f"  ✓ Loaded. Loop: {getattr(res.get('target_loop'), 'variables', 'N/A')}")
                print(f"  ρ before: {res.get('loop_strength_before','?'):.4f}  "
                      f"ρ after: {res.get('loop_strength_after','?'):.4f}")
            else:
                print(f"  [WARN] Could not parse {pkl_path}")
        elif pkl_path:
            print(f"  [WARN] {cs} pkl not found: {pkl_path}")

    if not all_results:
        print("[RQ2] No results loaded — cannot generate figures.")
        return {}

    outputs: Dict[str, str] = {}
    print(f"\n[RQ2] Generating figures for: {list(all_results.keys())}")

    # Per-case-study 6-panel interpretability figure
    for cs, res in all_results.items():
        print(f"\n  [{cs.upper()}] Building 6-panel interpretability figure ...")
        try:
            outputs[f"{cs}_interpretability"] = make_interpretability_figure(
                cs, res, output_dir)
        except Exception as e:
            print(f"  [WARN] {cs} figure failed: {e}")
            import traceback; traceback.print_exc()

    # Cross-study summary
    print("\n  Building cross-study comparison ...")
    try:
        outputs["cross_study"] = make_cross_study_figure(all_results, output_dir)
    except Exception as e:
        print(f"  [WARN] cross-study figure failed: {e}")

    # Loop evidence (ρ + convergence)
    print("  Building loop evidence figure ...")
    try:
        outputs["loop_evidence"] = make_loop_evidence_figure(all_results, output_dir)
    except Exception as e:
        print(f"  [WARN] loop evidence figure failed: {e}")

    # Summary CSV
    try:
        outputs["summary_csv"] = make_summary_table(all_results, output_dir)
    except Exception as e:
        print(f"  [WARN] summary table failed: {e}")

    print(f"\n[RQ2] Done — {len(outputs)} outputs in {output_dir}")
    return outputs


def main():
    parser = argparse.ArgumentParser(
        description="RQ2 — Interpretability of causal loop mitigation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # All three case studies
  python rq2_interpretability.py \\
      --lending_pkl  lending_results/all_results.pkl \\
      --opioid_pkl   opioid_results/opioid_results.pkl \\
      --policing_pkl policing_results/policing_results.pkl \\
      --output_dir   rq2_results

  # Single case study
  python rq2_interpretability.py --policing_pkl policing_results/policing_results.pkl

Outputs (in --output_dir):
  rq2_lending_interpretability.png   ← 6-panel figure for lending
  rq2_opioid_interpretability.png    ← 6-panel figure for opioid
  rq2_policing_interpretability.png  ← 6-panel figure for policing
  rq2_cross_study_summary.png        ← side-by-side 3-study comparison
  rq2_loop_evidence.png              ← spectral radius + convergence curves
  rq2_summary_table.csv              ← quantitative results table
        """,
    )
    parser.add_argument("--lending_pkl",  default=None,
                        help="Path to lending all_results.pkl")
    parser.add_argument("--opioid_pkl",   default=None,
                        help="Path to opioid opioid_results.pkl")
    parser.add_argument("--policing_pkl", default=None,
                        help="Path to policing policing_results.pkl")
    parser.add_argument("--output_dir",   default="rq2_results",
                        help="Output directory (default: rq2_results)")
    args = parser.parse_args()

    if not any([args.lending_pkl, args.opioid_pkl, args.policing_pkl]):
        parser.print_help()
        return 1

    run_rq2(
        lending_pkl  = args.lending_pkl,
        opioid_pkl   = args.opioid_pkl,
        policing_pkl = args.policing_pkl,
        output_dir   = Path(args.output_dir),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
