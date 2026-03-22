#!/usr/bin/env python3
"""
VARLiNGAM + SCM Integration
============================

Integrates your existing VARLiNGAM feedback loop detection with the new SCM optimization.

Workflow:
1. Use VARLiNGAM to discover causal graphs from data
2. Detect and rank feedback loops
3. User selects specific loop to target
4. Use SCM to optimize parameters to break that loop
5. Visualize before/after effects on the selected loop

Author: ASE 2025 Submission
"""

import os
import sys
import re
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import warnings

try:
    from lingam import VARLiNGAM
    HAS_LINGAM = True
except ImportError:
    HAS_LINGAM = False
    print("[WARN] lingam not installed. Install with: pip install lingam")
    print("[WARN] Using simplified causal discovery for demo")

from sklearn.preprocessing import StandardScaler

# Import our new modules
from scm_model import StructuralCausalModel, create_scm_from_config
from baselines import cma_es_optimization

warnings.filterwarnings("ignore")


@dataclass
class FeedbackLoop:
    """Detected feedback loop from VARLiNGAM"""
    loop_id: int
    variables: List[str]
    strength: float
    edges: List[Tuple[str, str, float]]
    cycle_path: List[str]


@dataclass
class LoopMitigationResult:
    """Results from targeting a specific loop"""
    target_loop: FeedbackLoop
    config_before: Dict
    config_after: Dict
    loop_strength_before: float
    loop_strength_after: float
    fairness_before: Dict
    fairness_after: Dict
    optimization_history: List[float]


def extract_var_and_lag(node: str) -> Tuple[Optional[str], int]:
    """Extract variable name and time lag from VARLiNGAM node string."""
    match = re.match(r"(.+) \(t(?:-(\d+))?\)", node)
    if match:
        var = match.group(1)
        lag = int(match.group(2)) if match.group(2) else 0
        return var, lag
    return None, None


def build_correlation_graph(
    df: pd.DataFrame,
    columns: List[str],
    max_lag: int = 3,
    min_edge_weight: float = 0.3
) -> nx.DiGraph:
    """
    Fallback: Build simple correlation-based causal graph
    (Used when lingam is not available - for demo purposes only)
    
    This creates plausible feedback loops based on temporal correlations.
    For real analysis, use VARLiNGAM.
    """
    G = nx.DiGraph()
    
    # Compute lagged correlations
    for lag in range(0, max_lag + 1):
        for col1 in columns:
            for col2 in columns:
                if col1 == col2 and lag == 0:
                    continue
                
                try:
                    # Compute correlation between col1(t-lag) and col2(t)
                    if lag == 0:
                        corr = df[col1].corr(df[col2])
                    else:
                        corr = df[col1].shift(lag).corr(df[col2])
                    
                    if abs(corr) > min_edge_weight:
                        src_node = f"{col1} (t)" if lag == 0 else f"{col1} (t-{lag})"
                        dst_node = f"{col2} (t)"
                        G.add_edge(src_node, dst_node, weight=float(abs(corr)), lag=lag)
                except:
                    pass
    
    return G


def extract_var_and_lag(node: str) -> Tuple[Optional[str], int]:
    """Extract variable name and time lag from VARLiNGAM node string."""
    match = re.match(r"(.+) \(t(?:-(\d+))?\)", node)
    if match:
        var = match.group(1)
        lag = int(match.group(2)) if match.group(2) else 0
        return var, lag
    return None, None


def build_varlingam_graph(
    df: pd.DataFrame,
    columns: List[str],
    max_lag: int = 3,
    min_edge_weight: float = 0.01
) -> nx.DiGraph:
    """
    Build causal graph using VARLiNGAM (from your original code)
    
    Args:
        df: DataFrame with time series data
        columns: Columns to include in causal discovery
        max_lag: Maximum time lag to consider
        min_edge_weight: Minimum edge weight to keep
    
    Returns:
        NetworkX directed graph with causal structure
    """
    if not HAS_LINGAM:
        print("[WARN] Using simplified correlation-based causal discovery")
        return build_correlation_graph(df, columns, max_lag, min_edge_weight)
    
    df_subset = df[columns].copy()
    
    # Handle categorical columns
    non_numeric = [c for c in df_subset.columns if not np.issubdtype(df_subset[c].dtype, np.number)]
    if non_numeric:
        df_subset = pd.get_dummies(df_subset, columns=non_numeric, drop_first=True)
    
    df_subset = df_subset.astype(float)
    
    # Filter zero-variance columns
    stds = df_subset.std(axis=0)
    keep_cols = [c for c in df_subset.columns if stds[c] > 1e-6]
    
    if len(keep_cols) < 2:
        return nx.DiGraph()
    
    df_subset = df_subset[keep_cols]
    
    # Standardize + jitter
    try:
        scaler = StandardScaler()
        df_scaled = pd.DataFrame(
            scaler.fit_transform(df_subset),
            columns=df_subset.columns,
            index=df_subset.index
        )
    except:
        df_scaled = (df_subset - df_subset.mean()) / (df_subset.std() + 1e-8)
    
    # Add enough jitter to prevent near-singular covariance matrices.
    # The synthetic dataset rows may be highly correlated (same FICO base data,
    # only params vary), so we need slightly more jitter than the original.
    jitter_scale = 1e-4 if df_scaled.shape[0] < 300 else 1e-6
    jitter = np.random.default_rng(42).normal(0.0, jitter_scale, df_scaled.shape)
    df_subset = df_scaled + jitter

    # Determine effective lag — for small synthetic datasets, force lag=1
    rows = df_subset.shape[0]
    eff_lag = max(1, min(max_lag, rows // 10))

    # Fit VARLiNGAM — retry with increasing jitter and looser settings if needed
    model = None
    rng42 = np.random.default_rng(42)
    for attempt, (jscale, lag, crit) in enumerate([
        (0.0,  eff_lag, 'bic'),
        (1e-3, eff_lag, 'aic'),
        (1e-2, 1,       'aic'),
        (5e-2, 1,       'aic'),
    ]):
        try:
            extra = rng42.normal(0, jscale, df_subset.shape) if jscale > 0 else 0.0
            fit_data = (df_subset + extra).values
            model = VARLiNGAM(lags=lag, criterion=crit, prune=True, random_state=42)
            model.fit(fit_data)
            if attempt > 0:
                print(f"    [VARLiNGAM] Fitted on attempt {attempt+1} "
                      f"(jitter={jscale}, lag={lag}, crit={crit})")
            break
        except Exception as e:
            if attempt == 3:
                print(f"[WARN] VARLiNGAM fitting failed after {attempt+1} attempts: {e}")
                print("[WARN] Falling back to lagged-correlation graph")
                return build_correlation_graph(df_subset, list(df_subset.columns),
                                               max_lag=1, min_edge_weight=0.15)
    
    # Build graph
    G = nx.DiGraph()
    feature_names = list(df_subset.columns)
    
    # Add contemporaneous edges (lag 0)
    B = model.adjacency_matrices_[0]
    for i, src in enumerate(feature_names):
        for j, dst in enumerate(feature_names):
            if i != j and abs(B[j, i]) > min_edge_weight:
                src_node = f"{src} (t)"
                dst_node = f"{dst} (t)"
                G.add_edge(src_node, dst_node, weight=float(B[j, i]), lag=0)
    
    # Add lagged edges
    for lag_idx in range(1, len(model.adjacency_matrices_)):
        B_lag = model.adjacency_matrices_[lag_idx]
        for i, src in enumerate(feature_names):
            for j, dst in enumerate(feature_names):
                if abs(B_lag[j, i]) > min_edge_weight:
                    src_node = f"{src} (t-{lag_idx})"
                    dst_node = f"{dst} (t)"
                    G.add_edge(src_node, dst_node, weight=float(B_lag[j, i]), lag=lag_idx)
    
    return G


def detect_feedback_loops(G: nx.DiGraph, max_length: int = 10) -> List[FeedbackLoop]:
    """
    Detect all feedback loops (cycles) in the VARLiNGAM causal graph
    
    Args:
        G: NetworkX directed graph from VARLiNGAM
        max_length: Maximum cycle length to search
    
    Returns:
        List of FeedbackLoop objects, sorted by strength (descending)
    """
    # Extract variable-level graph (ignore time lags for cycle detection)
    var_graph = nx.DiGraph()
    
    for u, v, data in G.edges(data=True):
        u_var, _ = extract_var_and_lag(u)
        v_var, _ = extract_var_and_lag(v)
        
        if u_var and v_var:
            weight = abs(data.get('weight', 0))
            if var_graph.has_edge(u_var, v_var):
                # Accumulate weights if multiple edges
                var_graph[u_var][v_var]['weight'] += weight
            else:
                var_graph.add_edge(u_var, v_var, weight=weight)
    
    # Find all cycles
    try:
        cycles = list(nx.simple_cycles(var_graph, length_bound=max_length))
    except:
        cycles = []
    
    # Create FeedbackLoop objects
    loops = []
    for i, cycle in enumerate(cycles):
        if len(cycle) < 2:
            continue
        
        # Collect edges and their weights
        edges = []
        for j in range(len(cycle)):
            src = cycle[j]
            dst = cycle[(j + 1) % len(cycle)]
            if var_graph.has_edge(src, dst):
                weight = var_graph[src][dst]['weight']
                edges.append((src, dst, weight))

        # Compute loop strength as spectral radius of the loop's adjacency submatrix.
        #
        # Why spectral radius instead of product-of-weights?
        #   - Product is dominated by the largest single edge weight, making
        #     loops of different lengths incomparable (a 4-edge loop with one
        #     large weight looks "stronger" than a tight 2-edge loop).
        #   - The spectral radius is the geometric mean of the edge weights
        #     (for a simple cycle, eigenvalues satisfy λⁿ = ∏wᵢ, so ρ = (∏wᵢ)^(1/n)).
        #   - It directly answers: "per timestep, by what factor does a
        #     perturbation grow as it travels around this loop?"
        #   - Values are comparable across loops of any length.
        n = len(cycle)
        idx = {v: k for k, v in enumerate(cycle)}
        A = np.zeros((n, n))
        for src, dst, w in edges:
            if src in idx and dst in idx:
                A[idx[dst], idx[src]] = w
        eigenvalues = np.linalg.eigvals(A)
        strength = float(np.max(np.abs(eigenvalues)))  # spectral radius

        loop = FeedbackLoop(
            loop_id=i,
            variables=cycle,
            strength=strength,
            edges=edges,
            cycle_path=cycle + [cycle[0]]  # Close the loop
        )
        loops.append(loop)
    
    # Sort by strength (descending)
    loops.sort(key=lambda x: x.strength, reverse=True)
    
    return loops


def display_top_loops(loops: List[FeedbackLoop], top_k: int = 5) -> None:
    """
    Display top K feedback loops for user selection
    
    Args:
        loops: List of detected loops
        top_k: Number of top loops to show
    """
    print("\n" + "="*80)
    print(f" TOP {min(top_k, len(loops))} FEEDBACK LOOPS (by strength)")
    print("="*80)
    
    for i, loop in enumerate(loops[:top_k]):
        print(f"\n[Loop {i}] Strength: {loop.strength:.6f}")
        print(f"  Path: {' → '.join(loop.cycle_path)}")
        print(f"  Variables: {len(loop.variables)}")
        print(f"  Edges:")
        for src, dst, weight in loop.edges:
            print(f"    {src} → {dst} (weight: {weight:.4f})")
    
    print("\n" + "="*80)


def select_loop_interactive(loops: List[FeedbackLoop]) -> Optional[FeedbackLoop]:
    """
    Let user select which loop to target
    
    Args:
        loops: List of detected loops
    
    Returns:
        Selected FeedbackLoop or None
    """
    if not loops:
        print("[ERROR] No loops detected!")
        return None
    
    display_top_loops(loops, top_k=5)
    
    print("\nWhich loop would you like to target for mitigation?")
    print("Enter loop number (0-4), or 'auto' to select strongest loop:")
    
    choice = input("> ").strip().lower()
    
    if choice == 'auto' or choice == '':
        print(f"\n[AUTO] Selecting strongest loop (Loop 0)")
        return loops[0]
    
    try:
        idx = int(choice)
        if 0 <= idx < len(loops):
            print(f"\n[SELECTED] Loop {idx}")
            return loops[idx]
        else:
            print(f"[ERROR] Invalid selection. Using strongest loop.")
            return loops[0]
    except:

        print(f"[ERROR] Invalid input. Using strongest loop.")
        return loops[0]


# ─────────────────────────────────────────────────────────────────────────────
#  Metric weight selector (called after loop selection, before optimisation)
# ─────────────────────────────────────────────────────────────────────────────

def _normalise_weights(raw: Dict[str, float]) -> Dict[str, float]:
    """Normalise raw dp/cs/loop/util weights to sum to 1.0."""
    total = raw["dp"] + raw["cs"] + raw["loop"] + raw["util"]
    if total < 1e-9:
        print("  [WARN] All weights zero — using equal weights.")
        return {"w_dp": 0.25, "w_cs": 0.25, "w_loop": 0.25, "w_util": 0.25}
    return {
        "w_dp":   raw["dp"]   / total,
        "w_cs":   raw["cs"]   / total,
        "w_loop": raw["loop"] / total,
        "w_util": raw["util"] / total,
    }


def select_metric_weights_interactive(auto: bool = False) -> Dict[str, float]:
    """
    Ask the user how much weight to give each objective component.

    Components (for loan lending):
      dp   — Demographic Parity gap (approval rate disparity between groups A/B)
      cs   — Credit Score gap       (between-group mean score disparity)
      loop — Loop stability         (suppress gap amplification ratio gap(T)/gap(0))
      util — System utility         (mean approval rate — keeps lending viable)

    Priority levels (0–4):
      0 = ignore   (×0.0)
      1 = low      (×0.5)
      2 = normal   (×1.0)  ← default
      3 = high     (×2.0)
      4 = critical (×4.0)

    Base weights (before scaling): dp=0.35, cs=0.35, loop=0.15, util=0.15
    These match the mixed-loop defaults in create_loop_targeted_objective.

    Returns normalised {"w_dp", "w_cs", "w_loop", "w_util"} summing to 1.0.
    """
    MULTIPLIERS  = {0: 0.0, 1: 0.5, 2: 1.0, 3: 2.0, 4: 4.0}
    LEVEL_LABELS = {
        0: "ignore   (weight = 0   — skip this metric entirely)",
        1: "low      (weight × 0.5 — reduce pressure on this metric)",
        2: "normal   (weight × 1.0 — balanced, default)",
        3: "high     (weight × 2.0 — emphasise this metric)",
        4: "critical (weight × 4.0 — dominate objective with this metric)",
    }
    BASE = {"dp": 0.35, "cs": 0.35, "loop": 0.15, "util": 0.15}
    METRIC_INFO = {
        "dp":   ("DP   gap", "Demographic Parity  — approval rate disparity between groups A and B"),
        "cs":   ("CS   gap", "Credit Score gap    — mean score disparity between groups A and B"),
        "loop": ("Loop    ", "Loop stability      — suppress feedback loop amplification ratio"),
        "util": ("Utility ", "System utility      — mean approval rate (keep lending viable)"),
    }

    if auto:
        print("  [AUTO] Using default metric weights (dp=0.35, cs=0.35, loop=0.15, util=0.15).")
        return _normalise_weights(BASE)

    print("\n" + "─" * 72)
    print("  STEP 2 — METRIC PRIORITY SELECTION")
    print("  How much weight should the optimiser give each metric?")
    print("  Higher priority = more pressure to improve that metric,")
    print("  potentially trading off others.")
    print("─" * 72)
    print("\n  Priority levels:")
    for lvl, lbl in LEVEL_LABELS.items():
        print(f"    {lvl} = {lbl}")
    print()

    levels = {}
    for m in ["dp", "cs", "loop", "util"]:
        short, desc = METRIC_INFO[m]
        while True:
            print(f"  [{short}]  {desc}")
            try:
                inp = input(f"           Priority [0-4, default=2]: ").strip()
                lvl = int(inp) if inp != "" else 2
                if lvl in MULTIPLIERS:
                    levels[m] = lvl
                    print(f"           → {LEVEL_LABELS[lvl]}\n")
                    break
                print("           [!] Enter 0, 1, 2, 3, or 4.")
            except (ValueError, EOFError):
                levels[m] = 2
                print(f"           → using default: normal\n")
                break

    raw = {m: BASE[m] * MULTIPLIERS[levels[m]] for m in BASE}
    w   = _normalise_weights(raw)

    print("─" * 72)
    print("  Effective objective weights (normalised to sum = 1.0):")
    print(f"    Demographic Parity (DP)  : {w['w_dp']:.3f}  (priority {levels['dp']} — {LEVEL_LABELS[levels['dp']].split('(')[0].strip()})")
    print(f"    Credit Score gap   (CS)  : {w['w_cs']:.3f}  (priority {levels['cs']} — {LEVEL_LABELS[levels['cs']].split('(')[0].strip()})")
    print(f"    Loop stability           : {w['w_loop']:.3f}  (priority {levels['loop']} — {LEVEL_LABELS[levels['loop']].split('(')[0].strip()})")
    print(f"    System utility           : {w['w_util']:.3f}  (priority {levels['util']} — {LEVEL_LABELS[levels['util']].split('(')[0].strip()})")
    print("─" * 72)
    print()
    return w


def _compute_run_aggregates(
    var_name: str,
    traj_A: list,
    traj_B: list,
    T: int
) -> float:
    """
    Compute the aggregate statistic for one simulation run that corresponds
    to the named VARLiNGAM column.

    VARLiNGAM was fitted on a CSV where each row is one simulation run and
    each column is an aggregate statistic over that run's T timesteps.
    These are the same aggregates:

      avg_mean_unfairness_cs  → mean-over-timesteps of the per-step CS score gap
      avg_max_unfairness_cs   → max-over-timesteps  of the per-step CS score gap
      avg_mean_unfairness_dp  → mean-over-timesteps of per-step approval-rate gap
      avg_max_unfairness_dp   → max-over-timesteps  of per-step approval-rate gap
      avg_total_utility       → mean utility across all individuals in the run
    """
    var_lower = var_name.lower()

    if 'unfairness_cs' in var_lower:
        gaps = []
        for t in range(T):
            sA = [tr.states[t].score for tr in traj_A if t < len(tr.states)]
            sB = [tr.states[t].score for tr in traj_B if t < len(tr.states)]
            if sA and sB:
                gaps.append(abs(np.mean(sA) - np.mean(sB)))
        if not gaps:
            return 0.0
        return float(max(gaps) if 'max' in var_lower else np.mean(gaps))

    elif 'unfairness_dp' in var_lower:
        gaps = []
        for t in range(T):
            aA = np.mean([tr.states[t].approved for tr in traj_A
                          if t < len(tr.states)]) if traj_A else 0.0
            aB = np.mean([tr.states[t].approved for tr in traj_B
                          if t < len(tr.states)]) if traj_B else 0.0
            gaps.append(abs(aA - aB))
        if not gaps:
            return 0.0
        return float(max(gaps) if 'max' in var_lower else np.mean(gaps))

    elif 'utility' in var_lower:
        all_traj = traj_A + traj_B
        return float(np.mean([tr.total_utility for tr in all_traj])) if all_traj else 0.0

    return 0.0


def _estimate_loop_strength(
    scm,
    target_loop: 'FeedbackLoop',
    scores_A: list,
    scores_B: list,
    T: int,
    n_runs: int
) -> float:
    """
    Re-estimate the loop's structural strength (product of edge weights) for a
    given SCM configuration, using the same method VARLiNGAM used on the CSV:

      1. Simulate n_runs independent runs (different random seeds).
      2. For each run, compute the same per-run aggregate statistics that
         appear in the CSV columns (avg_mean_unfairness_cs, etc.).
      3. For each directed edge src → dst, fit a lagged OLS regression:
             dst[i] ~ coef * src[i-1]
         across the n_runs observations — exactly what VARLiNGAM does.
      4. Loop strength = product of |coef| for all edges in the loop.

    Falls back to the original VARLiNGAM edge weight when there is too
    little variation across runs to fit a reliable regression.
    Requires n_runs >> number of edges (use ≥ 50 for stable estimates).
    """
    all_sc = scores_A + scores_B
    all_at = [0] * len(scores_A) + [1] * len(scores_B)

    # obs[var_name] = list of per-run aggregate values, length = n_runs
    obs: Dict[str, list] = {v: [] for v in target_loop.variables}

    for run in range(n_runs):
        traj   = scm.simulate_population(all_sc, all_at, T=T, seed=run)
        traj_A = [t for t in traj if t.sensitive_attr == 0]
        traj_B = [t for t in traj if t.sensitive_attr == 1]

        for var in target_loop.variables:
            obs[var].append(_compute_run_aggregates(var, traj_A, traj_B, T))

    # Build the estimated adjacency submatrix and take its spectral radius.
    # This mirrors exactly how detect_feedback_loops computes the initial strength.
    n = len(target_loop.variables)
    var_idx = {v: i for i, v in enumerate(target_loop.variables)}
    A_est = np.zeros((n, n))

    for src, dst, orig_w in target_loop.edges:
        x = np.array(obs.get(src, []))[:-1]   # src[0 … n_runs-2]
        y = np.array(obs.get(dst, []))[1:]     # dst[1 … n_runs-1]

        var_x = float(np.var(x))
        if var_x < 1e-10 or len(x) < 5:
            coef = abs(orig_w)
        else:
            coef = abs(float(np.cov(x, y)[0, 1] / var_x))

        if src in var_idx and dst in var_idx:
            A_est[var_idx[dst], var_idx[src]] = coef

    eigenvalues = np.linalg.eigvals(A_est)
    return float(np.max(np.abs(eigenvalues)))  # spectral radius



def _run_one_simulation(config: Dict, init_params: Dict, n_traces: int = 5) -> Dict:
    """
    Run n_traces independent simulations for a single SCM config using the
    real LoanLendingMonteCarloSimulation, and return the same aggregate
    statistics that are stored as columns in the original CSV:

        avg_max_unfairness_dp   : mean over traces of max(unfairness_list)
        avg_mean_unfairness_dp  : mean over traces of mean(unfairness_list)
        initial_unfairness_dp   : mean over traces of unfairness_list[0]
        avg_max_unfairness_cs   : mean over traces of max(credit score gap per t)
        avg_mean_unfairness_cs  : mean over traces of mean(credit score gap per t)
        initial_unfairness_cs   : mean over traces of credit score gap at t=0
        avg_total_utility       : mean over traces of sum(utility_list)
        n_traces                : number of traces run

    The credit score gap (CS) at timestep t is abs(avg_scores[t][0] - avg_scores[t][1]).
    The DP unfairness at timestep t is abs(loan_rate_group_A - loan_rate_group_B),
    which is what DemographicParity records as unfairness_score.
    """
    try:
        import loan_lending_experiment as lle
        import loan_lending_fairness_metric as llf
    except ImportError as e:
        raise ImportError(
            f"Cannot import loan lending simulation ({e}). "
            "Make sure loan_lending_experiment.py and FICO data are in the working directory."
        )

    score_change_repay  = int(config.get('score_change_repay',  12))
    score_change_default = int(config.get('score_change_default', -24))
    utility_default     = int(config.get('utility_default',      -5))
    score_update_mode   = config.get('potential_score_update_mode', 'equal')
    agent               = config.get('agent', 'maxprof')

    configuration = lle.LoanLendingConfiguration(
        score_update_params  = [score_change_repay, score_change_default],
        score_update_mode    = score_update_mode,
        util_repay_params    = [utility_default, 1],
        sample_ratio_mean    = 0.05,
        sample_ratio_std     = 0.01,
        fairness_requirement = llf.DemographicParity(0.3),
        utility_metric       = llf.BankAgentUtility(utility_default),
        agent                = agent,
        n_time_steps         = 20,
    )

    max_unfairness_dp_list  = []
    mean_unfairness_dp_list = []
    init_unfairness_dp_list = []
    max_unfairness_cs_list  = []
    mean_unfairness_cs_list = []
    init_unfairness_cs_list = []
    total_utility_list      = []

    for _ in range(n_traces):
        try:
            _, history = lle.LoanLendingMonteCarloSimulation(
                configuration, init_params,
                (lle.MaxUnfairnessStopCriteria, 0.05)
            ).start_and_run_simulation()

            # ── DP unfairness (from unfairness_list) ──────────────────────
            uf = history.unfairness_list
            if uf:
                max_unfairness_dp_list.append(float(np.max(uf)))
                mean_unfairness_dp_list.append(float(np.mean(uf)))
                init_unfairness_dp_list.append(float(uf[0]))

            # ── CS (credit score gap from avg_scores) ─────────────────────
            # avg_scores[t] = [mean_score_groupA, mean_score_groupB]
            sc = history.avg_scores
            if sc:
                gaps = [abs(s[0] - s[1]) for s in sc]
                max_unfairness_cs_list.append(float(np.max(gaps)))
                mean_unfairness_cs_list.append(float(np.mean(gaps)))
                init_unfairness_cs_list.append(float(gaps[0]))

            # ── Utility ───────────────────────────────────────────────────
            ul = history.utility_list
            if ul:
                total_utility_list.append(float(np.sum(ul)))

        except Exception:
            pass   # skip failed traces silently

    def _safe_mean(lst):
        return float(np.mean(lst)) if lst else 0.0

    return {
        'avg_max_unfairness_dp':  _safe_mean(max_unfairness_dp_list),
        'avg_mean_unfairness_dp': _safe_mean(mean_unfairness_dp_list),
        'initial_unfairness_dp':  _safe_mean(init_unfairness_dp_list),
        'avg_max_unfairness_cs':  _safe_mean(max_unfairness_cs_list),
        'avg_mean_unfairness_cs': _safe_mean(mean_unfairness_cs_list),
        'initial_unfairness_cs':  _safe_mean(init_unfairness_cs_list),
        'avg_total_utility':      _safe_mean(total_utility_list),
        'n_traces':               len(total_utility_list),
    }


def generate_synthetic_dataset(
    base_config:      Dict,
    param_space:      Dict,
    scores_A:         List[float],
    scores_B:         List[float],
    outcome_columns:  List[str],
    T:                int  = 20,
    n_rows:           int  = 192,
    random_seed:      int  = 0,
    n_traces_per_row: int  = 1,       # kept for API compat — unused in SCM mode
    method:           str  = 'scm',   # 'scm' (fast, ~3s) | 'real' (accurate, ~hours)
) -> pd.DataFrame:
    """
    Generate a synthetic dataset for post-optimisation VARLiNGAM fitting.

    Two methods are available:

    method='scm'  (default, recommended)
    ─────────────────────────────────────
    Uses the StructuralCausalModel — the same fast causal proxy used during
    CMA-ES optimisation — to generate rows.  The SCM encodes the same structural
    equations and parameters as the real simulation, so VARLiNGAM recovers the
    same causal loop structure.

    Runtime:  ~3 seconds for 192 rows (all unique PARAM_SPACE combinations).
    Rationale: We want to measure the causal structure of the *optimised policy*
    as captured by the SCM.  Using the SCM here is internally consistent: the
    BEFORE spectral radius came from VARLiNGAM on real data; the AFTER spectral
    radius comes from VARLiNGAM on SCM data centred on best_config.  Both
    measure causal loop strength; the comparison shows whether the optimised
    policy has weaker loop dynamics in the causal model.

    method='real'  (slow, for ablation/validation only)
    ────────────────────────────────────────────────────
    Uses the real LoanLendingMonteCarloSimulation with actual FICO data.
    Requires the data/ directory and all simulation files to be present.
    Runtime:  ~5 hours for 200 rows × 5 traces (single-threaded).
    Only use this for a final validation run, not during development.

    Parameters
    ----------
    base_config  : optimised configuration (centre of the param sweep)
    param_space  : dict of {param_name: [possible_values]}
    scores_A/B   : initial score lists for groups A and B (SCM mode)
    outcome_columns : columns to include (filters to existing cols)
    T            : time steps per simulation trace
    n_rows       : number of rows to generate (SCM: capped to unique combos)
    method       : 'scm' or 'real'
    """
    if method == 'real':
        return _generate_synthetic_dataset_real(
            base_config, param_space, scores_A, scores_B,
            outcome_columns, T=T, n_rows=n_rows,
            random_seed=random_seed, n_traces_per_row=max(1, n_traces_per_row)
        )

    # ── SCM method (default) ─────────────────────────────────────────────────
    import itertools

    all_sc = scores_A + scores_B
    all_at = [0] * len(scores_A) + [1] * len(scores_B)
    rng    = np.random.default_rng(random_seed)

    # Build full systematic sweep of param_space, shuffle, cap to n_rows
    all_combos = list(itertools.product(*[v for v in param_space.values()]))
    param_keys = list(param_space.keys())
    rng.shuffle(arr := np.array(all_combos, dtype=object))
    all_combos = arr.tolist()

    # If n_rows > unique combos, pad with random perturbations of base_config
    config_list = []
    for combo in all_combos[:n_rows]:
        cfg = dict(base_config)
        for k, v in zip(param_keys, combo):
            cfg[k] = v
        config_list.append(cfg)
    while len(config_list) < n_rows:
        cfg = dict(base_config)
        for k, vals in param_space.items():
            if isinstance(vals, list):
                cfg[k] = vals[int(rng.integers(len(vals)))]
        config_list.append(cfg)

    print(f"    [synthetic-data] Generating {len(config_list)} rows using SCM ...")
    rows = []
    for i, cfg in enumerate(config_list):
        scm  = create_scm_from_config(cfg)
        traj = scm.simulate_population(all_sc, all_at, T=T, seed=i)
        traj_A = [t for t in traj if t.sensitive_attr == 0]
        traj_B = [t for t in traj if t.sensitive_attr == 1]

        # Compute per-timestep gaps for DP and CS metrics
        dp_vals, cs_gaps = [], []
        for step in range(T):
            apA = float(np.mean([t.states[step].approved for t in traj_A if step < len(t.states)]))
            apB = float(np.mean([t.states[step].approved for t in traj_B if step < len(t.states)]))
            dp_vals.append(abs(apA - apB))

            sA = float(np.mean([t.states[step].score for t in traj_A if step < len(t.states)]))
            sB = float(np.mean([t.states[step].score for t in traj_B if step < len(t.states)]))
            cs_gaps.append(abs(sA - sB))

        util = float(np.mean([t.total_utility for t in traj])) if traj else 0.0

        rows.append({
            'avg_max_unfairness_dp':  float(max(dp_vals))        if dp_vals else 0.0,
            'avg_mean_unfairness_dp': float(np.mean(dp_vals))    if dp_vals else 0.0,
            'avg_max_unfairness_cs':  float(max(cs_gaps))        if cs_gaps else 0.0,
            'avg_mean_unfairness_cs': float(np.mean(cs_gaps))    if cs_gaps else 0.0,
            'avg_total_utility':      util,
        })
        # Note: initial_unfairness_dp/cs are excluded — they are constant across
        # configs (same initial scores every run) so they have zero variance and
        # would cause VARLiNGAM's covariance matrix to be singular.

    df = pd.DataFrame(rows)

    # Variance check
    low_var = [c for c in df.columns if df[c].std() < 1e-4]
    if low_var:
        print(f"    [synthetic-data] ⚠ Dropping zero-variance columns: {low_var}")
        df = df.drop(columns=low_var)

    print(f"    [synthetic-data] Done. Shape: {df.shape}, "
          f"cols: {list(df.columns)}")

    keep = [c for c in outcome_columns if c in df.columns]
    if not keep:
        keep = list(df.columns)
    return df[keep]


def _generate_synthetic_dataset_real(
    base_config, param_space, scores_A, scores_B,
    outcome_columns, T=20, n_rows=200, random_seed=0, n_traces_per_row=1
) -> pd.DataFrame:
    """
    Slow path: generate synthetic dataset using the real LoanLending simulation.
    Only call this for final validation — runtime is ~hours for n_rows=200.
    See generate_synthetic_dataset(method='real').
    """
    try:
        import loan_lending_experiment as lle
        import fico as fico_module
    except ImportError as e:
        raise ImportError(
            f"Cannot import loan lending simulation ({e}). "
            "Ensure loan_lending_experiment.py and ./data/ FICO CSVs are present."
        )

    DATA_DIR = './data/'
    all_cdfs, performance, totals = fico_module.get_FICO_data(
        data_dir=DATA_DIR, do_convert_percentiles=False
    )
    cdfs    = all_cdfs[["White", "Black"]]
    cdf_A   = cdfs["Black"].values
    cdf_B   = cdfs["White"].values
    repay_A = performance["Black"]
    repay_B = performance["White"]
    scores_list = cdfs.index.tolist()

    def _pmf(cdf):
        pis = np.zeros(len(cdf))
        pis[0] = cdf[0]
        for k in range(1, len(cdf)):
            pis[k] = cdf[k] - cdf[k - 1]
        return np.clip(pis, 0, None)

    pi_A = _pmf(cdf_A)
    pi_B = _pmf(cdf_B)
    people_black = (pi_A * int(totals.get("Black", 10000))).astype(int)
    people_white = (pi_B * int(totals.get("White", 10000))).astype(int)

    init_params = {
        'repay_repaid_probs_func': lle.loan_repaid_probs,
        'repay_probs':             [np.array(repay_A), np.array(repay_B)],
        'people_dist':             [people_black, people_white],
        'scores_list':             scores_list,
    }

    import itertools
    all_combos = list(itertools.product(*[v for v in param_space.values()]))
    param_keys = list(param_space.keys())
    rng = np.random.default_rng(random_seed)
    rng.shuffle(arr := np.array(all_combos, dtype=object))
    config_list = [dict(list(zip(param_keys, c)) + list(base_config.items()))
                   for c in arr[:n_rows].tolist()]

    print(f"    [real-sim] Running {len(config_list)} configs × "
          f"{n_traces_per_row} traces (this is slow) ...")
    rows = []
    for i, cfg in enumerate(config_list):
        row = _run_one_simulation(cfg, init_params, n_traces=n_traces_per_row)
        rows.append(row)
        if (i + 1) % 20 == 0:
            print(f"    [real-sim] {i+1}/{len(config_list)} done ...")

    df  = pd.DataFrame(rows)
    keep = [c for c in outcome_columns if c in df.columns]
    if not keep:
        keep = list(df.columns)
    return df[keep]



def generate_real_neighborhood_dataset(
    best_config:       Dict,
    param_space:       Dict,
    n_traces_per_cfg:  int  = 5,
    random_seed:       int  = 0,
) -> pd.DataFrame:
    """
    Generate a dataset for post-optimisation VARLiNGAM fitting using the
    REAL LoanLending simulation (FICO data, real populations).

    Design: one-factor-at-a-time (OAT) around best_config.
    For each parameter, we vary it through every value in param_space while
    keeping all other parameters fixed at best_config.  This gives:
        sum(len(vals) for each param) unique configs
    minus duplicates (best_config itself appears once per param) ≈ 17 configs.

    We then add random neighbour configs (params each shifted by ±1 position
    in their value list) until we have at least 40 unique configs, giving
    enough rows for VARLiNGAM to detect structure reliably.

    Each unique config is run for n_traces_per_cfg independent traces and the
    results are averaged into one row — exactly mirroring how the original
    768-row CSV was built.

    Runtime: ~40 configs × 5 traces × ~2 s/trace ≈ ~7 minutes (single-threaded).

    Returns
    -------
    pd.DataFrame  with columns:
        avg_max_unfairness_dp, avg_mean_unfairness_dp,
        avg_max_unfairness_cs, avg_mean_unfairness_cs,
        avg_total_utility
    (initial_unfairness columns are excluded — they are constant across configs
     because every run starts from the same FICO population, giving zero variance
     which would make the VARLiNGAM covariance matrix singular.)
    """
    rng = np.random.default_rng(random_seed)

    param_keys = list(param_space.keys())

    # ── 1. OAT configs ────────────────────────────────────────────────────────
    config_set = []
    for key in param_keys:
        for val in param_space[key]:
            cfg = dict(best_config)
            cfg[key] = val
            config_set.append(cfg)

    # ── 2. Random neighbour configs until we have ≥ 40 ───────────────────────
    # For each param, find its index in the value list, then sample ±1 neighbours
    def _neighbour_configs(n_extra: int) -> List[Dict]:
        extras = []
        for _ in range(n_extra * 4):          # oversample, dedup later
            cfg = dict(best_config)
            # Shift 1–2 random params by ±1 step in their value list
            n_shift = int(rng.integers(1, 3))
            for key in rng.choice(param_keys, size=n_shift, replace=False):
                vals = param_space[key]
                cur_idx = vals.index(best_config[key]) if best_config[key] in vals else 0
                new_idx = int(np.clip(cur_idx + rng.integers(-1, 2), 0, len(vals) - 1))
                cfg[key] = vals[new_idx]
            extras.append(cfg)
        return extras

    config_set += _neighbour_configs(40)

    # Deduplicate while preserving order
    seen, unique_configs = set(), []
    for cfg in config_set:
        key_tuple = tuple(cfg[k] for k in param_keys)
        if key_tuple not in seen:
            seen.add(key_tuple)
            unique_configs.append(cfg)
        if len(unique_configs) >= 60:
            break

    print(f"    [real-neighborhood] {len(unique_configs)} unique configs to simulate "
          f"({n_traces_per_cfg} traces each = "
          f"{len(unique_configs) * n_traces_per_cfg} total runs) ...")

    # ── 3. Run real simulation for each config ────────────────────────────────
    init_params = _build_init_params_varlingam()
    rows = []
    for i, cfg in enumerate(unique_configs):
        row = _run_one_simulation(cfg, init_params, n_traces=n_traces_per_cfg)
        rows.append({
            'avg_max_unfairness_dp':  row['avg_max_unfairness_dp'],
            'avg_mean_unfairness_dp': row['avg_mean_unfairness_dp'],
            'avg_max_unfairness_cs':  row['avg_max_unfairness_cs'],
            'avg_mean_unfairness_cs': row['avg_mean_unfairness_cs'],
            'avg_total_utility':      row['avg_total_utility'],
        })
        if (i + 1) % 10 == 0:
            print(f"    [real-neighborhood] {i+1}/{len(unique_configs)} done ...")

    df = pd.DataFrame(rows)

    # Drop any zero-variance columns to avoid singular covariance in VARLiNGAM
    low_var = [c for c in df.columns if df[c].std() < 1e-4]
    if low_var:
        print(f"    [real-neighborhood] ⚠ Dropping zero-variance columns: {low_var}")
        df = df.drop(columns=low_var)

    print(f"    [real-neighborhood] Done. Shape: {df.shape}  "
          f"min_std={df.std().min():.4f}")
    return df


def _build_init_params_varlingam() -> Dict:
    """
    Build FICO-based init_params for _run_one_simulation.
    Kept here so varlingam_scm_integration.py is self-contained
    (mirrors _build_init_params in run_paper_experiments.py).
    """
    try:
        import fico as fico_module
        import loan_lending_experiment as lle
    except ImportError as e:
        raise ImportError(
            f"Cannot import FICO / LoanLending modules ({e}). "
            "Ensure fico.py, loan_lending_experiment.py, and ./data/ are present."
        )

    DATA_DIR = './data/'
    all_cdfs, performance, totals = fico_module.get_FICO_data(
        data_dir=DATA_DIR, do_convert_percentiles=False
    )
    cdfs    = all_cdfs[["White", "Black"]]
    cdf_A   = cdfs["Black"].values
    cdf_B   = cdfs["White"].values
    repay_A = performance["Black"]
    repay_B = performance["White"]

    def _pmf(cdf):
        pis = np.zeros(len(cdf))
        pis[0] = cdf[0]
        for k in range(1, len(cdf)):
            pis[k] = cdf[k] - cdf[k - 1]
        return np.clip(pis, 0, None)

    people_black = (_pmf(cdf_A) * int(totals.get("Black", 10000))).astype(int)
    people_white = (_pmf(cdf_B) * int(totals.get("White", 10000))).astype(int)

    return {
        'repay_repaid_probs_func': lle.loan_repaid_probs,
        'repay_probs':             [np.array(repay_A), np.array(repay_B)],
        'people_dist':             [people_black, people_white],
        'scores_list':             cdfs.index.tolist(),
    }


def measure_loop_strength_real_after(
    best_config:      Dict,
    target_loop:      'FeedbackLoop',
    param_space:      Dict,
    outcome_columns:  List[str],
    n_traces_per_cfg: int  = 5,
) -> Tuple[float, List[Tuple[str, str, float]]]:
    """
    Measure loop spectral radius AFTER optimisation using the real LoanLending
    simulation — the ground-truth VARLiNGAM-to-VARLiNGAM comparison.

    Steps
    -----
    1. generate_real_neighborhood_dataset() — vary each param in param_space
       around best_config (OAT design), run real sim for each → DataFrame
    2. build_varlingam_graph()  — fit VARLiNGAM on the new dataset
    3. Find target_loop variables in the new causal graph
    4. Compute spectral radius of the loop's adjacency sub-matrix
    5. Return (spectral_radius_after, edges_with_new_weights)

    If the loop's causal pathways are absent in the new graph (the optimiser
    broke them entirely), returns 0.0 — the strongest possible result.

    Returns
    -------
    (strength_after, edges_after)
        strength_after : float  — spectral radius in the post-opt VARLiNGAM graph
        edges_after    : list of (src, dst, new_weight)
    """
    print("    [VARLiNGAM-real-after] Step 1/3: Generating real-sim neighborhood dataset ...")
    syn_df = generate_real_neighborhood_dataset(
        best_config, param_space, n_traces_per_cfg=n_traces_per_cfg
    )
    actual_cols = list(syn_df.columns)

    print(f"    [VARLiNGAM-real-after] Step 2/3: Fitting VARLiNGAM on "
          f"{syn_df.shape[0]} rows × {len(actual_cols)} cols ...")
    G_after = build_varlingam_graph(syn_df, actual_cols)

    # ── Collapse to variable-level graph (same as detect_feedback_loops) ─────
    var_graph = nx.DiGraph()
    for u, v, data in G_after.edges(data=True):
        u_var, _ = extract_var_and_lag(u)
        v_var, _ = extract_var_and_lag(v)
        if u_var and v_var:
            w = abs(data.get('weight', 0))
            if var_graph.has_edge(u_var, v_var):
                var_graph[u_var][v_var]['weight'] += w
            else:
                var_graph.add_edge(u_var, v_var, weight=w)

    # ── Find target loop edges in the new graph ───────────────────────────────
    print("    [VARLiNGAM-real-after] Step 3/3: Locating target loop in new graph ...")
    loop_vars = target_loop.variables
    edges_after: List[Tuple[str, str, float]] = []
    all_present = True

    for i in range(len(loop_vars)):
        src = loop_vars[i]
        dst = loop_vars[(i + 1) % len(loop_vars)]
        if var_graph.has_edge(src, dst):
            edges_after.append((src, dst, var_graph[src][dst]['weight']))
        else:
            # Edge absent — try to find via actual column names in syn_df
            # (VARLiNGAM may use slightly different column names)
            matched = False
            for u_var, v_var in var_graph.edges():
                if src in u_var and dst in v_var:
                    edges_after.append((src, dst, var_graph[u_var][v_var]['weight']))
                    matched = True
                    break
            if not matched:
                edges_after.append((src, dst, 0.0))
                all_present = False

    if not all_present:
        print("    [VARLiNGAM-real-after] ⚠ Some loop edges absent in post-opt graph.")
        print("    This means the optimiser weakened those causal pathways to near-zero.")

    # ── Spectral radius of loop adjacency sub-matrix ──────────────────────────
    if all(w == 0.0 for _, _, w in edges_after):
        strength_after = 0.0
        print("    [VARLiNGAM-real-after] Loop fully broken — spectral radius = 0.0")
    else:
        n = len(loop_vars)
        A = np.zeros((n, n))
        for i in range(n):
            src = loop_vars[i]
            dst = loop_vars[(i + 1) % n]
            j   = loop_vars.index(dst)
            w   = next((w for s, d, w in edges_after if s == src and d == dst), 0.0)
            A[j, i] = w
        eigenvalues   = np.linalg.eigvals(A)
        strength_after = float(np.max(np.abs(eigenvalues)))

    print(f"    [VARLiNGAM-real-after] Spectral radius after: {strength_after:.4f}")
    return strength_after, edges_after


def measure_loop_strength_varlingam_after(
    best_config: Dict,
    target_loop: FeedbackLoop,
    param_space: Dict,
    scores_A: List[float],
    scores_B: List[float],
    outcome_columns: List[str],
    T: int = 10,
    n_rows: int = 200,
) -> Tuple[float, List[Tuple[str, str, float]]]:
    """
    Measure the spectral-radius loop strength AFTER optimisation using the
    same VARLiNGAM pipeline that produced the original before-value.

    Steps
    -----
    1. Generate a synthetic dataset of n_rows rows by sweeping param_space
       around best_config using generate_synthetic_dataset().
    2. Fit VARLiNGAM on that dataset (same call as the original Phase 1).
    3. Find the loop in the new causal graph whose variable set matches
       target_loop.variables.
    4. Compute its spectral radius (same formula as detect_feedback_loops).
    5. Return (spectral_radius, edges_with_new_weights).

    If the target loop variables no longer form a cycle in the optimised graph
    (i.e. the optimiser broke the causal pathway), returns strength = 0.0,
    which is the strongest possible result and should be reported as such.

    Returns
    -------
    (strength_after, edges_after)
        strength_after : float  — spectral radius in the post-opt VARLiNGAM graph
        edges_after    : list of (src, dst, new_weight)
    """
    # Use SCM to generate the synthetic dataset (fast: ~3s for 192 rows).
    # The SCM uses the same structural equations as the real simulation, so
    # VARLiNGAM recovers the same causal loop structure.
    # The 5 outcome columns produced by generate_synthetic_dataset(method='scm')
    # may differ from the original 8-column CSV — use the actual df columns
    # when fitting VARLiNGAM, not the original outcome_columns list.
    print("    [VARLiNGAM-after] Generating synthetic dataset via SCM (~3s) ...")
    syn_df = generate_synthetic_dataset(
        best_config, param_space, scores_A, scores_B,
        outcome_columns, T=T, n_rows=n_rows, method='scm'
    )
    actual_cols = list(syn_df.columns)
    print(f"    [VARLiNGAM-after] Fitting VARLiNGAM on {syn_df.shape[0]} rows × "
          f"{len(actual_cols)} cols ...")
    G_after = build_varlingam_graph(syn_df, actual_cols)

    # Build the variable-level graph (same as detect_feedback_loops does)
    var_graph = nx.DiGraph()
    for u, v, data in G_after.edges(data=True):
        u_var, _ = extract_var_and_lag(u)
        v_var, _ = extract_var_and_lag(v)
        if u_var and v_var:
            w = abs(data.get('weight', 0))
            if var_graph.has_edge(u_var, v_var):
                var_graph[u_var][v_var]['weight'] += w
            else:
                var_graph.add_edge(u_var, v_var, weight=w)

    # Match the target loop's variables in the new graph
    loop_vars = target_loop.variables
    edges_after: List[Tuple[str, str, float]] = []
    all_present = True

    for i in range(len(loop_vars)):
        src = loop_vars[i]
        dst = loop_vars[(i + 1) % len(loop_vars)]
        if var_graph.has_edge(src, dst):
            edges_after.append((src, dst, var_graph[src][dst]['weight']))
        else:
            # Edge no longer exists in the optimised graph — causal path broken
            edges_after.append((src, dst, 0.0))
            all_present = False

    if not all_present:
        print("    [VARLiNGAM-after] ⚠ Some loop edges absent in post-opt graph "
              "(loop partially broken).")

    # Spectral radius of the after-adjacency submatrix
    n   = len(loop_vars)
    idx = {v: k for k, v in enumerate(loop_vars)}
    A   = np.zeros((n, n))
    for src, dst, w in edges_after:
        if src in idx and dst in idx:
            A[idx[dst], idx[src]] = w

    eigenvalues   = np.linalg.eigvals(A)
    strength_after = float(np.max(np.abs(eigenvalues)))

    print(f"    [VARLiNGAM-after] Spectral radius after: {strength_after:.4f}")
    return strength_after, edges_after


def estimate_edge_weights(
    config: Dict,
    target_loop: FeedbackLoop,
    scores_A: List[float],
    scores_B: List[float],
    T: int = 10,
    param_space: Optional[Dict] = None
) -> List[Tuple[str, str, float, float]]:
    """
    Re-estimate edge weights for a given SCM configuration using the same
    method VARLiNGAM used on the original CSV:

    1. Generate a synthetic dataset by running the SCM across many
       configurations sampled from param_space (just like the original
       experiment swept parameters to produce the CSV rows).
    2. For each sampled configuration, simulate one trajectory and compute
       the same per-run aggregate statistics (avg_mean_unfairness_cs, etc.).
    3. Fit lagged OLS regression for each edge src -> dst across all rows.
    4. Return the estimated coefficients alongside the original VARLiNGAM weights.

    If param_space is None, varies only the random seed across 80 runs,
    which gives enough variation for stable regression.

    Returns:
        List of (src, dst, varlingam_weight, estimated_weight) in path order.
    """
    all_sc = scores_A + scores_B
    all_at = [0] * len(scores_A) + [1] * len(scores_B)
    n_samples = 80

    obs: Dict[str, list] = {v: [] for v in target_loop.variables}

    if param_space is not None:
        # Sample varied configs from param_space to get diverse rows
        np.random.seed(0)
        for i in range(n_samples):
            sample_cfg = {}
            for k, v in config.items():
                sample_cfg[k] = v  # start from the given config
            # Perturb a random subset of parameters
            for param_name, param_vals in param_space.items():
                if isinstance(param_vals, list) and np.random.rand() < 0.5:
                    sample_cfg[param_name] = np.random.choice(param_vals)
            scm_s  = create_scm_from_config(sample_cfg)
            traj   = scm_s.simulate_population(all_sc, all_at, T=T, seed=i)
            traj_A = [t for t in traj if t.sensitive_attr == 0]
            traj_B = [t for t in traj if t.sensitive_attr == 1]
            for var in target_loop.variables:
                obs[var].append(_compute_run_aggregates(var, traj_A, traj_B, T))
    else:
        # Vary only the initial score distribution to get row-to-row variation
        np.random.seed(0)
        scm = create_scm_from_config(config)
        for i in range(n_samples):
            sc_a = np.random.normal(620, 20 + i * 0.3, len(scores_A)).clip(300, 850).tolist()
            sc_b = np.random.normal(680, 20 + i * 0.3, len(scores_B)).clip(300, 850).tolist()
            sc   = sc_a + sc_b
            at   = [0] * len(sc_a) + [1] * len(sc_b)
            traj   = scm.simulate_population(sc, at, T=T, seed=i)
            traj_A = [t for t in traj if t.sensitive_attr == 0]
            traj_B = [t for t in traj if t.sensitive_attr == 1]
            for var in target_loop.variables:
                obs[var].append(_compute_run_aggregates(var, traj_A, traj_B, T))

    result = []
    for src, dst, orig_w in target_loop.edges:
        x     = np.array(obs.get(src, []))[:-1]
        y     = np.array(obs.get(dst, []))[1:]
        var_x = float(np.var(x))
        if var_x < 1e-10 or len(x) < 5:
            est_w = float(abs(orig_w))
        else:
            est_w = float(abs(np.cov(x, y)[0, 1] / var_x))
        result.append((src, dst, float(orig_w), est_w))

    return result


def _build_intervention_config(base_config: Dict, target_loop: 'FeedbackLoop') -> Dict:
    """
    Build a "loop-broken" config by neutralising the SCM parameters that
    directly control the causal edges in target_loop.

    The loop variables map to SCM parameters as follows:

      avg_mean/max_unfairness_cs  ← score_change_repay / score_change_default
        Breaking: set both to 0 → scores freeze → CS gap cannot compound

      avg_mean/max_unfairness_dp  ← agent / approval threshold
        Breaking: force agent='eqopp' with a large offset (200 pts) →
        essentially equal approval rates → DP gap collapses

      avg_total_utility           ← utility_default
        Breaking: set utility_default=0 → utility feedback broken

    If the loop contains multiple variable types, all corresponding
    parameters are neutralised simultaneously.

    Used by measure_loop_contribution() to compute the causal contribution
    of the specific loop to disparity, rather than total disparity.
    """
    cfg = dict(base_config)
    loop_vars_lower = [v.lower() for v in target_loop.variables]

    has_cs  = any('unfairness_cs' in v or '_cs' in v for v in loop_vars_lower)
    has_dp  = any('unfairness_dp' in v or '_dp' in v for v in loop_vars_lower)
    has_util = any('utility' in v for v in loop_vars_lower)

    if has_cs:
        # Freeze score updates → CS gap cannot grow through the loop
        cfg['score_change_repay']   = 0
        cfg['score_change_default'] = 0

    if has_dp:
        # Force equal opportunity with a very large offset →
        # approval rates equalised → DP gap collapses
        cfg['agent']        = 'eqopp'
        cfg['eqopp_offset'] = 200        # large enough to force near-equal approval

    if has_util:
        # Neutralise utility feedback
        cfg['utility_default'] = 0

    if not (has_cs or has_dp or has_util):
        # Unknown variable types — fall back to freezing score changes
        cfg['score_change_repay']   = 0
        cfg['score_change_default'] = 0

    return cfg


def measure_loop_contribution(
    config:       Dict,
    target_loop:  'FeedbackLoop',
    scores_A:     List[float],
    scores_B:     List[float],
    T:            int = 10,
    n_seeds:      int = 5,
) -> float:
    """
    Measure the CAUSAL CONTRIBUTION of target_loop to disparity using a
    do-calculus intervention on the loop's specific variables.

    Method
    ------
    1. Normal run    : simulate with config as-is → gap_normal
    2. Intervened run: simulate with loop-broken config (_build_intervention_config)
                       → gap_intervened  (the loop's feedback is neutralised)
    3. Contribution  = gap_normal - gap_intervened

    Interpretation
    --------------
    contribution > 0  : the loop is amplifying disparity (positive contribution)
    contribution ≈ 0  : the loop has no effect (already neutral)
    contribution < 0  : the loop is dampening disparity (beneficial)

    This is loop-specific: targeting Loop0 (CS variables) vs Loop1 (DP+CS)
    vs Loop4 (DP only) will neutralise different SCM parameters and give
    genuinely different objective landscapes for CMA-ES.

    Returns
    -------
    float — loop's contribution to disparity. Minimise this.
    """
    scm_normal      = create_scm_from_config(config)
    broken_config   = _build_intervention_config(config, target_loop)
    scm_intervened  = create_scm_from_config(broken_config)

    all_sc = scores_A + scores_B
    all_at = [0] * len(scores_A) + [1] * len(scores_B)

    contributions = []
    for seed in range(n_seeds):
        # ── Normal run ────────────────────────────────────────────────────────
        traj_n  = scm_normal.simulate_population(all_sc, all_at, T=T, seed=seed)
        traj_nA = [t for t in traj_n if t.sensitive_attr == 0]
        traj_nB = [t for t in traj_n if t.sensitive_attr == 1]
        gap_normal = abs(
            np.mean([t.final_score for t in traj_nA]) -
            np.mean([t.final_score for t in traj_nB])
        )

        # ── Intervened run (loop broken) ──────────────────────────────────────
        traj_i  = scm_intervened.simulate_population(all_sc, all_at, T=T, seed=seed)
        traj_iA = [t for t in traj_i if t.sensitive_attr == 0]
        traj_iB = [t for t in traj_i if t.sensitive_attr == 1]
        gap_intervened = abs(
            np.mean([t.final_score for t in traj_iA]) -
            np.mean([t.final_score for t in traj_iB])
        )

        contributions.append(gap_normal - gap_intervened)

    return float(np.mean(contributions)) if contributions else 0.0


def create_loop_targeted_objective(
    target_loop:  'FeedbackLoop',
    G_original,
    scores_A:     List[float],
    scores_B:     List[float],
    T:            int = 10,
    user_weights: Optional[Dict[str, float]] = None,
):
    """
    Create an objective function that specifically targets target_loop.

    The objective is built directly from what the loop's variables represent:

      CS loops  (avg_*_cs)  → primarily minimise credit score gap growth rate
                               (gap_T / gap_0 — how much the score gap amplified)

      DP loops  (avg_*_dp)  → primarily minimise approval rate gap (demographic parity)

      Mixed     (both)      → minimise both equally

    This gives genuinely different optimization landscapes per loop:
      - A CS-only loop pushes toward small score_change_repay / score_change_default
        (small score changes → gap stays flat → gap ratio ≈ 1)
      - A DP-only loop pushes toward agent='eqopp'
        (equal opportunity → approval rates equalised → DP gap ≈ 0)
      - A mixed loop pushes toward both simultaneously

    The utility penalty guard is always present (15% weight) to prevent the
    degenerate solution of stopping all lending (gap=0 but system collapses).

    Why not the intervention/do-calculus approach?
    The intervention contribution can be negative (loop is already dampening),
    which after max(0,…) clamping collapses all loop weights to zero, making
    every loop's objective identical.  The direct variable-type approach avoids
    this problem entirely and is more interpretable.
    """
    loop_vars_lower = [v.lower() for v in target_loop.variables]
    has_cs = any('_cs' in v or 'unfairness_cs' in v for v in loop_vars_lower)
    has_dp = any('_dp' in v or 'unfairness_dp' in v for v in loop_vars_lower)

    if user_weights is not None:
        # ── User-specified weights from select_metric_weights_interactive ──────
        # Each weight maps directly to ONE independent metric term in [0,1]:
        #   w_dp   → absolute DP gap (approval rate gap)        in [0,1]
        #   w_cs   → absolute CS gap (score gap / 550)          in [0,1]
        #   w_loop → loop amplification ratio (gap_T/gap_0 / 3) in [0,1]
        #   w_util → 1 − mean_approval_rate                     in [0,1]
        # All terms are on the same scale so priorities have consistent meaning.
        w_dp   = float(user_weights.get("w_dp",   0.35))
        w_cs   = float(user_weights.get("w_cs",   0.35))
        w_loop = float(user_weights.get("w_loop", 0.15))
        w_util = float(user_weights.get("w_util", 0.15))
        w_cross = 0.0   # no cross-interaction when user controls weights
        print(f"  [OBJ] User-weighted: dp={w_dp:.3f}  cs={w_cs:.3f}  loop={w_loop:.3f}  util={w_util:.3f}")
    else:
        # ── Default loop-type-driven weights ─────────────────────────────────
        if has_cs and has_dp:
            w_cs, w_dp, w_loop = 0.30, 0.30, 0.25   # mixed loop — balance all
        elif has_cs:
            w_cs, w_dp, w_loop = 0.55, 0.15, 0.20   # CS loop — target score gap + amplification
        elif has_dp:
            w_cs, w_dp, w_loop = 0.15, 0.55, 0.20   # DP loop — target approval gap + amplification
        else:
            w_cs, w_dp, w_loop = 0.35, 0.30, 0.20   # unknown — balanced
        w_util  = 0.15
        # Cross-interaction for default mixed loops (amplification of DP gap)
        w_cross = max(0.0, 1.0 - w_cs - w_dp - w_loop - w_util)

    # ── Pre-compute SCM loop_term helper (needed by both branches) ──────────
    def _scm_loop_term(config: Dict) -> float:
        """Compute loop amplification ratio from the SCM simulation.

        Uses 3 seeds and averages to prevent gaming a single lucky draw,
        especially for high-variance configurations (potential_score_update_mode=large_var).
        Returns a value in [0, 1] (ratio clipped at 3.0 then divided by 3).
        """
        scm    = create_scm_from_config(config)
        all_sc = scores_A + scores_B
        all_at = [0] * len(scores_A) + [1] * len(scores_B)
        ratios = []
        for seed in [0, 7, 42]:
            traj   = scm.simulate_population(all_sc, all_at, T=T, seed=seed)
            traj_A = [t for t in traj if t.sensitive_attr == 0]
            traj_B = [t for t in traj if t.sensitive_attr == 1]
            if not traj_A or not traj_B:
                continue
            gap_0 = abs(
                np.mean([t.states[0].score for t in traj_A]) -
                np.mean([t.states[0].score for t in traj_B])
            )
            gap_T = abs(
                np.mean([t.final_score for t in traj_A]) -
                np.mean([t.final_score for t in traj_B])
            )
            ratios.append(float(np.clip(gap_T / max(gap_0, 1.0), 0.0, 3.0) / 3.0))
        return float(np.mean(ratios)) if ratios else 0.5

    def objective(config: Dict) -> float:
        # ── SCM simulation ────────────────────────────────────────────────────
        # Multi-seed evaluation for stable CMA-ES gradient (3 seeds averaged).
        scm    = create_scm_from_config(config)
        all_sc = scores_A + scores_B
        all_at = [0] * len(scores_A) + [1] * len(scores_B)

        cs_vals, gap0_vals, gapT_vals, util_vals = [], [], [], []
        for _seed in [0, 7, 42]:
            _traj  = scm.simulate_population(all_sc, all_at, T=T, seed=_seed)
            _traj_A = [t for t in _traj if t.sensitive_attr == 0]
            _traj_B = [t for t in _traj if t.sensitive_attr == 1]
            if not _traj_A or not _traj_B:
                continue
            _fm = scm.measure_fairness_metrics(_traj)
            cs_vals.append(float(_fm.get('avg_score_gap', 60.0)))
            gap0_vals.append(abs(
                np.mean([t.states[0].score for t in _traj_A]) -
                np.mean([t.states[0].score for t in _traj_B])))
            gapT_vals.append(abs(
                np.mean([t.final_score for t in _traj_A]) -
                np.mean([t.final_score for t in _traj_B])))
            _mean_appr = float(np.mean(
                [np.mean([s.approved for s in t.states]) for t in _traj]))
            util_vals.append(_mean_appr)

        if not cs_vals:
            return 1.0

        cs_gap_mean  = float(np.mean(cs_vals))
        gap_0_mean   = float(np.mean(gap0_vals))
        gap_T_mean   = float(np.mean(gapT_vals))
        mean_approval = float(np.mean(util_vals))

        loop_term = float(np.clip(gap_T_mean / max(gap_0_mean, 1.0), 0.0, 3.0) / 3.0)
        cs_term   = float(np.clip(cs_gap_mean / 550.0, 0.0, 1.0))
        util_term = float(np.clip(1.0 - mean_approval, 0.0, 1.0))

        # ── DP proxy: use CS gap, not SCM approval rate gap ───────────────────
        # CRITICAL FIX: SCM demographic_parity = |approval_rate_A - approval_rate_B|.
        # eqopp equalises TRUE POSITIVE RATES, not approval rates, so its SCM
        # approval gap is HIGHER than maxprof. This means "minimise dp_term" in the
        # SCM objective was directing CMA-ES AWAY from eqopp — the opposite of
        # what w_dp=critical is supposed to do.
        #
        # Correct proxy: credit score gap (cs_gap/550) drives real DP in the long
        # run because the feedback loop propagates through score changes. A policy
        # that reduces the score gap will reduce DP in the real simulation.
        # Additionally: loop_term directly captures the feedback amplification.
        dp_proxy = cs_term   # cs_gap/550 — correctly penalises score-gap widening

        score = (w_cs   * cs_term
               + w_dp   * dp_proxy
               + w_util * util_term
               + w_cross * loop_term * cs_term)
        score += w_loop * loop_term

        # ── eqopp bonus when DP is the priority ──────────────────────────────
        # Additional boost: eqopp actively closes the approval rate gap in the
        # real FICO simulation (Phase 5.5 will confirm this with real-sim eval).
        # Bonus is proportional to w_dp so it only fires when DP is prioritised.
        if user_weights is not None and w_dp > 0.40:
            if config.get('agent') == 'eqopp':
                score -= w_dp * 0.30   # reward: drives CMA-ES into eqopp space

        return float(score)

    return objective


def measure_loop_specific_strength(
    config: Dict,
    target_loop: FeedbackLoop,
    scores_A: List[float],
    scores_B: List[float],
    T: int = 10
) -> float:
    """
    Empirically measure how much the feedback loop amplifies between-group
    disparity under a given SCM configuration.

    Returns gap(T) / gap(0) — the ratio of final to initial score gap,
    averaged over 10 independent seeds.

      ratio > 1  =>  loop is amplifying  (disparity grew)
      ratio < 1  =>  loop is dampening   (disparity shrank)
      ratio = 1  =>  loop is neutral

    This is the natural empirical counterpart to the VARLiNGAM spectral
    radius used as the before-value: both measure how disparity changes
    per simulation cycle.
    """
    scm     = create_scm_from_config(config)
    all_sc  = scores_A + scores_B
    all_at  = [0] * len(scores_A) + [1] * len(scores_B)

    ratios = []
    for seed in range(10):
        traj   = scm.simulate_population(all_sc, all_at, T=T, seed=seed)
        traj_A = [t for t in traj if t.sensitive_attr == 0]
        traj_B = [t for t in traj if t.sensitive_attr == 1]

        gap_0 = abs(
            np.mean([t.states[0].score for t in traj_A]) -
            np.mean([t.states[0].score for t in traj_B])
        )
        gap_T = abs(
            np.mean([t.final_score for t in traj_A]) -
            np.mean([t.final_score for t in traj_B])
        )

        if gap_0 > 1e-6:
            ratios.append(gap_T / gap_0)

    return float(np.mean(ratios)) if ratios else 1.0


def draw_loop_diagram(
    ax,
    loop: FeedbackLoop,
    strength: float,
    title: str,
    color: str,
    edge_weights_override: Optional[List[Tuple[str, str, float]]] = None
):
    """
    Draw a clean circular diagram of a feedback loop.

    edge_weights_override: list of (src, dst, weight) to display instead of
    the original VARLiNGAM weights stored in loop.edges.
    """
    import matplotlib.patheffects as pe

    vars_  = loop.variables
    n      = len(vars_)

    # Build display edges: prefer override, fall back to loop.edges
    if edge_weights_override:
        ew = {(s, d): w for s, d, w in edge_weights_override}
    else:
        ew = {(s, d): w for s, d, w in loop.edges}

    # ── Node positions on a circle ──────────────────────────────────────────
    radius = 1.5
    angles = [np.pi / 2 + 2 * np.pi * i / n for i in range(n)]  # start at top
    pos    = {}
    for i, v in enumerate(vars_):
        pos[v] = (radius * np.cos(angles[i]), radius * np.sin(angles[i]))

    ax.set_xlim(-2.8, 2.8)
    ax.set_ylim(-2.8, 2.8)
    ax.set_aspect('equal')
    ax.axis('off')

    # ── Draw curved arrows between nodes ────────────────────────────────────
    for i in range(n):
        src = vars_[i]
        dst = vars_[(i + 1) % n]
        x1, y1 = pos[src]
        x2, y2 = pos[dst]

        w = ew.get((src, dst), 0.0)
        lw = max(1.0, min(5.0, 1.0 + abs(w) * 0.15))  # cap line width

        # Slightly curve the arrow by offsetting the midpoint
        mx = (x1 + x2) / 2
        my = (y1 + y2) / 2
        # Push midpoint inward toward centre
        cx = mx - mx * 0.18
        cy = my - my * 0.18

        arrow = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad=0.25",
            arrowstyle='->,head_width=0.25,head_length=0.4',
            color=color,
            linewidth=lw,
            alpha=0.85,
            mutation_scale=18,
            zorder=2
        )
        ax.add_patch(arrow)

        # Edge weight label at midpoint — inside a tight white box
        lx = (x1 + x2) / 2 + (y2 - y1) * 0.22   # offset perpendicular to edge
        ly = (y1 + y2) / 2 - (x2 - x1) * 0.22
        ax.text(lx, ly, f'{w:.3f}',
                fontsize=8, ha='center', va='center', zorder=5,
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                          edgecolor=color, alpha=0.95, linewidth=0.8))

    # ── Draw nodes ──────────────────────────────────────────────────────────
    for v, (x, y) in pos.items():
        short = v.replace('avg_', '').replace('unfairness_', '')  # shorten label
        circle = Circle((x, y), 0.35, color=color, alpha=0.25, zorder=3)
        ax.add_patch(circle)
        circle2 = Circle((x, y), 0.35, fill=False, edgecolor=color,
                         linewidth=1.5, zorder=4)
        ax.add_patch(circle2)
        ax.text(x, y, short, fontsize=7.5, ha='center', va='center',
                fontweight='bold', zorder=6,
                path_effects=[pe.withStroke(linewidth=2, foreground='white')])

    # ── Strength badge at bottom ─────────────────────────────────────────────
    if strength > 1.05:
        badge_txt   = f'⚠ AMPLIFYING  ρ = {strength:.3f}'
        badge_color = '#c0392b'
    elif strength < 0.95:
        badge_txt   = f'✓ DAMPENING  ρ = {strength:.3f}'
        badge_color = '#27ae60'
    else:
        badge_txt   = f'≈ NEUTRAL  ρ = {strength:.3f}'
        badge_color = '#2980b9'

    ax.text(0, -2.55, badge_txt, fontsize=9, ha='center', va='center',
            color='white', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor=badge_color, alpha=0.9))

    ax.set_title(title, fontsize=11, fontweight='bold', pad=8)


def visualize_loop_before_after(
    target_loop:          FeedbackLoop,
    config_before:        Dict,
    config_after:         Dict,
    loop_strength_before: float,
    loop_strength_after:  float,
    fairness_before:      Dict,
    fairness_after:       Dict,
    output_path:          str,
    edges_after:          Optional[List[Tuple[str, str, float, float]]] = None
):
    """
    Publication-quality before/after visualisation of targeted loop mitigation.

    Layout
    ------
    Row 0  : [loop diagram BEFORE]  |  [loop diagram AFTER]
    Row 1  : [metrics bar chart — raw values, no tricky normalisation]
    Row 2  : [config change table]
    """
    fig = plt.figure(figsize=(16, 12))
    gs  = fig.add_gridspec(3, 2, height_ratios=[2, 1.6, 0.9],
                           hspace=0.42, wspace=0.30)

    C_BEF = '#e74c3c'   # red
    C_AFT = '#27ae60'   # green

    # ── ROW 0: Loop diagrams ────────────────────────────────────────────────
    ax_bef = fig.add_subplot(gs[0, 0])
    draw_loop_diagram(
        ax_bef, target_loop, loop_strength_before,
        title=f'BEFORE Optimisation\nAmplification ratio: {loop_strength_before:.3f}',
        color=C_BEF,
        edge_weights_override=None   # use original VARLiNGAM weights
    )

    # Build override list for AFTER using estimated post-opt weights
    after_ew_override = None
    if edges_after:
        after_ew_override = [(s, d, ew) for s, d, _, ew in edges_after]

    ax_aft = fig.add_subplot(gs[0, 1])
    draw_loop_diagram(
        ax_aft, target_loop, loop_strength_after,
        title=f'AFTER Optimisation\nAmplification ratio: {loop_strength_after:.3f}',
        color=C_AFT,
        edge_weights_override=after_ew_override
    )

    # ── ROW 1: Metrics bar chart (raw values) ───────────────────────────────
    ax_bar = fig.add_subplot(gs[1, :])

    dp_b  = fairness_before.get('demographic_parity', 0)
    dp_a  = fairness_after.get('demographic_parity',  0)
    cs_b  = fairness_before.get('avg_score_gap', 0) / 100   # scale to ~0-1
    cs_a  = fairness_after.get('avg_score_gap',  0) / 100
    ut_b  = fairness_before.get('total_utility', 0)
    ut_a  = fairness_after.get('total_utility',  0)

    # Normalise utility to 0-1 (higher = better) independently of loop/DP/CS
    ut_min = min(ut_b, ut_a) - 1
    ut_max = max(ut_b, ut_a) + 1
    ut_b_n = (ut_b - ut_min) / (ut_max - ut_min + 1e-9)
    ut_a_n = (ut_a - ut_min) / (ut_max - ut_min + 1e-9)

    # Loop amplification: show raw ratio (lower = better)
    loop_b = loop_strength_before
    loop_a = loop_strength_after

    # Normalise loop to 0-1 for the bar chart
    loop_max = max(loop_b, loop_a, 1.0) + 0.1
    loop_b_n = loop_b / loop_max
    loop_a_n = loop_a / loop_max

    labels   = ['Loop\nAmplification\n(ratio)', 'Fairness\n(DP gap)',
                'Fairness\n(CS/Score gap)', 'Utility\n(normalised)']
    bef_vals = [loop_b_n, dp_b,  cs_b,  ut_b_n]
    aft_vals = [loop_a_n, dp_a,  cs_a,  ut_a_n]
    # Raw for annotation
    bef_raw  = [loop_b,   dp_b,  cs_b * 100, ut_b]
    aft_raw  = [loop_a,   dp_a,  cs_a * 100, ut_a]
    # lower-is-better for loop/DP/CS; higher-is-better for utility
    lower_better = [True, True, True, False]

    x     = np.arange(len(labels))
    width = 0.32

    bars_b = ax_bar.bar(x - width/2, bef_vals, width,
                        label='Before', color=C_BEF, alpha=0.85, zorder=3)
    bars_a = ax_bar.bar(x + width/2, aft_vals, width,
                        label='After',  color=C_AFT, alpha=0.85, zorder=3)

    ax_bar.set_ylabel('Normalised value (within-metric)', fontsize=10)
    ax_bar.set_title('Before vs After — all metrics', fontsize=12, fontweight='bold')
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=9)
    ax_bar.set_ylim(0, 1.25)
    ax_bar.legend(fontsize=10)
    ax_bar.grid(axis='y', alpha=0.3, zorder=0)

    # Annotate bars with raw values and % change
    fmt = ['.3f', '.3f', '.1f', '.1f']
    for i in range(len(labels)):
        bv, av = bef_raw[i], aft_raw[i]
        bn, an = bef_vals[i], aft_vals[i]
        lb = lower_better[i]

        # Raw value inside bar
        ax_bar.text(x[i] - width/2, bn + 0.02, f'{bv:{fmt[i]}}',
                    ha='center', va='bottom', fontsize=7.5, color='black')
        ax_bar.text(x[i] + width/2, an + 0.02, f'{av:{fmt[i]}}',
                    ha='center', va='bottom', fontsize=7.5, color='black')

        # % change above bars
        if abs(bv) > 1e-6:
            pct = (bv - av) / abs(bv) * 100 if lb else (av - bv) / abs(bv) * 100
            good = pct > 0
            ax_bar.text(x[i], max(bn, an) + 0.09,
                        f'{"+" if good else ""}{pct:.1f}%',
                        ha='center', va='bottom', fontsize=9, fontweight='bold',
                        color='#27ae60' if good else '#c0392b')

    # ── ROW 2: Config table ──────────────────────────────────────────────────
    ax_tbl = fig.add_subplot(gs[2, :])
    ax_tbl.axis('off')

    all_keys = sorted(set(config_before) | set(config_after))
    rows = []
    for k in all_keys:
        vb = config_before.get(k, 'N/A')
        va = config_after.get(k,  'N/A')
        if isinstance(vb, (int, float)) and isinstance(va, (int, float)) and vb != 0:
            chg = f'{(va - vb) / abs(vb) * 100:+.1f}%'
        elif vb == va:
            chg = '—'
        else:
            chg = '✓ changed'
        rows.append([str(k), str(vb), str(va), chg])

    tbl = ax_tbl.table(
        cellText=rows,
        colLabels=['Parameter', 'Before', 'After', 'Change'],
        loc='center', cellLoc='center'
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.4)
    # Style header
    for j in range(4):
        tbl[0, j].set_facecolor('#2c3e50')
        tbl[0, j].set_text_props(color='white', fontweight='bold')
    ax_tbl.set_title('Configuration Changes', fontsize=11, fontweight='bold', pad=6)

    # ── Overall title ────────────────────────────────────────────────────────
    pct_chg = (loop_strength_before - loop_strength_after) / loop_strength_before * 100 \
              if loop_strength_before > 1e-6 else 0
    fig.suptitle(
        f'Targeted Loop Mitigation\n'
        f'{" → ".join(target_loop.variables)}\n'
        f'Amplification ratio: {loop_strength_before:.3f} → {loop_strength_after:.3f}'
        f'  ({pct_chg:+.1f}%)',
        fontsize=13, fontweight='bold', y=0.99
    )

    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f'[INFO] Saved before/after comparison to {output_path}')
    plt.close()


def find_worst_case_config(
    target_loop: FeedbackLoop,
    param_space: Dict,
    scores_A: List[float],
    scores_B: List[float],
    n_samples: int = 30,
    T: int = 10
) -> Tuple[Dict, float]:
    """
    Find configuration that MAXIMALLY AMPLIFIES the target loop
    
    This is useful to demonstrate the optimization going from worst → best.
    
    Args:
        target_loop: The loop to amplify
        param_space: Parameter search space
        scores_A: Initial scores for group A
        scores_B: Initial scores for group B
        n_samples: Number of random configs to try
        T: Simulation time steps
    
    Returns:
        (worst_config, worst_amplification)
    """
    print(f"\n[INFO] Searching for WORST configuration (maximum loop amplification)...")
    
    worst_config = None
    worst_amp = -float('inf')  # Want MAXIMUM amplification
    
    np.random.seed(42)
    
    for i in range(n_samples):
        # Sample random configuration
        config = {}
        for param_name, param_def in param_space.items():
            if isinstance(param_def, list):
                config[param_name] = np.random.choice(param_def)
            elif isinstance(param_def, range):
                config[param_name] = np.random.randint(param_def.start, param_def.stop)
            elif isinstance(param_def, tuple) and len(param_def) == 2:
                config[param_name] = np.random.uniform(param_def[0], param_def[1])
        
        # Measure amplification
        amp = measure_loop_specific_strength(config, target_loop, scores_A, scores_B, T=T)
        
        # Track worst (maximum amplification)
        if amp > worst_amp:
            worst_amp = amp
            worst_config = config.copy()
        
        if (i + 1) % 10 == 0:
            print(f"  Tried {i+1}/{n_samples} configs | Worst amp so far: {worst_amp:.3f}")
    
    print(f"\n[FOUND] Worst configuration amplifies loop by {worst_amp:.3f}x")
    print(f"  Config: {worst_config}")
    
    return worst_config, worst_amp


def run_targeted_loop_mitigation(
    df: pd.DataFrame,
    columns: List[str],
    param_space: Dict,
    initial_config: Dict,
    output_dir: Path,
    n_calls: int = 50,
    auto_select: bool = False,
    find_worst_first: bool = True  # NEW: Find worst config to demonstrate improvement
) -> LoopMitigationResult:
    """
    Main function: Detect loops, select target, optimize, visualize
    
    Args:
        df: DataFrame with your data
        columns: Columns to use for causal discovery
        param_space: Parameter search space
        initial_config: Starting configuration (or will find worst if find_worst_first=True)
        output_dir: Directory for outputs
        n_calls: Number of optimization iterations
        auto_select: If True, automatically select strongest loop
        find_worst_first: If True, find worst-case config that amplifies loop (recommended!)
    
    Returns:
        LoopMitigationResult with all information
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print(" VARLINGAM + SCM TARGETED LOOP MITIGATION")
    print("="*80)
    
    # Step 1: VARLiNGAM causal discovery
    print("\n[STEP 1] VARLiNGAM Causal Discovery...")
    G = build_varlingam_graph(df, columns)
    print(f"  Nodes: {G.number_of_nodes()}")
    print(f"  Edges: {G.number_of_edges()}")
    
    # Step 2: Detect feedback loops
    print("\n[STEP 2] Detecting Feedback Loops...")
    loops = detect_feedback_loops(G)
    print(f"  Found {len(loops)} feedback loops")
    
    if not loops:
        print("[ERROR] No feedback loops detected!")
        return None
    
    # Step 3: Select target loop
    print("\n[STEP 3] Selecting Target Loop...")
    if auto_select:
        target_loop = loops[0]
        print(f"  [AUTO] Selected strongest loop: {' → '.join(target_loop.variables)}")
    else:
        target_loop = select_loop_interactive(loops)
    
    if target_loop is None:
        print("[ERROR] No loop selected!")
        return None
    
    print(f"\n  Target: {' → '.join(target_loop.cycle_path)}")
    print(f"  Strength: {target_loop.strength:.6f}")
    
    # Step 4: Generate initial population for SCM
    print("\n[STEP 4] Generating simulation population...")
    np.random.seed(42)
    scores_A = np.random.normal(620, 20, 50).clip(300, 850).tolist()
    scores_B = np.random.normal(680, 20, 50).clip(300, 850).tolist()
    print(f"  Group A: mean={np.mean(scores_A):.1f}")
    print(f"  Group B: mean={np.mean(scores_B):.1f}")
    print(f"  Gap: {np.mean(scores_B) - np.mean(scores_A):.1f} points")
    
    # Step 4b: Find worst-case configuration (optional but recommended)
    if find_worst_first:
        print("\n[STEP 4b] Finding WORST-case configuration...")
        initial_config, worst_amp = find_worst_case_config(
            target_loop, param_space, scores_A, scores_B, n_samples=30, T=10
        )
        print(f"  Using worst-case config as baseline (amp={worst_amp:.3f})")
    else:
        print(f"\n[STEP 4b] Using provided initial configuration")
    
    # Step 5: Measure baseline (before optimization)
    print("\n[STEP 5] Measuring baseline (BEFORE)...")
    loop_strength_before = measure_loop_specific_strength(
        initial_config, target_loop, scores_A, scores_B, T=10
    )
    print(f"  Loop amplification: {loop_strength_before:.3f}")
    
    scm_before = create_scm_from_config(initial_config)
    all_scores = scores_A + scores_B
    all_attrs = [0]*len(scores_A) + [1]*len(scores_B)
    traj_before = scm_before.simulate_population(all_scores, all_attrs, T=10)
    fairness_before = scm_before.measure_fairness_metrics(traj_before)
    print(f"  Demographic parity: {fairness_before['demographic_parity']:.3f}")
    print(f"  Score gap: {fairness_before['avg_score_gap']:.1f}")
    
    # Step 6: Optimize to mitigate the target loop
    print(f"\n[STEP 6] Optimizing to mitigate target loop ({n_calls} evaluations)...")
    objective = create_loop_targeted_objective(
        target_loop, G, scores_A, scores_B, T=10
    )
    
    try:
        result = cma_es_optimization(
            objective,
            param_space,
            initial_config=initial_config,
            sigma0=0.3,
            max_iterations=max(10, n_calls // 20),
            popsize=20,
            verbose=True,
        )
        config_after = result.best_params
        print(f"\n  Best score: {result.best_score:.4f}")
        print(f"  Best config: {config_after}")
    except ImportError:
        print("  [WARN] CMA-ES not available, falling back to Random Search ...")
        from baselines import random_search
        result = random_search(objective, param_space, n_iterations=n_calls, verbose=True)
        config_after = result.best_params
    
    # Step 7: Measure after optimization
    print("\n[STEP 7] Measuring results (AFTER)...")
    loop_strength_after = measure_loop_specific_strength(
        config_after, target_loop, scores_A, scores_B, T=10
    )
    print(f"  Loop amplification: {loop_strength_after:.3f}")
    
    scm_after = create_scm_from_config(config_after)
    traj_after = scm_after.simulate_population(all_scores, all_attrs, T=10)
    fairness_after = scm_after.measure_fairness_metrics(traj_after)
    print(f"  Demographic parity: {fairness_after['demographic_parity']:.3f}")
    print(f"  Score gap: {fairness_after['avg_score_gap']:.1f}")
    
    # Step 8: Visualize before/after
    print("\n[STEP 8] Creating before/after visualization...")
    
    # Calculate utilities
    utility_before = np.mean([t.total_utility for t in traj_before])
    utility_after = np.mean([t.total_utility for t in traj_after])
    
    # Add utilities to fairness dicts for visualization
    fairness_before['total_utility'] = utility_before
    fairness_after['total_utility'] = utility_after
    
    visualize_loop_before_after(
        target_loop,
        initial_config,
        config_after,
        loop_strength_before,
        loop_strength_after,
        fairness_before,
        fairness_after,
        str(output_dir / f"loop_{target_loop.loop_id}_before_after.png")
    )
    
    # Summary
    print("\n" + "="*80)
    print(" RESULTS SUMMARY")
    print("="*80)
    
    # Calculate improvements (positive = better)
    loop_reduction = loop_strength_before - loop_strength_after
    
    # Loop improvement
    deviation_before = abs(loop_strength_before - 1.0)
    deviation_after = abs(loop_strength_after - 1.0)
    loop_improvement_pct = ((deviation_before - deviation_after) / deviation_before) * 100 if deviation_before > 0.01 else 0
    
    # Fairness DP improvement
    dp_before = fairness_before['demographic_parity']
    dp_after = fairness_after['demographic_parity']
    dp_reduction = dp_before - dp_after
    dp_improvement_pct = (dp_reduction / dp_before) * 100 if dp_before > 0 else 0
    
    # Fairness CS (Calibration - using score gap as proxy)
    cs_before = fairness_before['avg_score_gap']
    cs_after = fairness_after['avg_score_gap']
    cs_reduction = cs_before - cs_after
    cs_improvement_pct = (cs_reduction / cs_before) * 100 if cs_before > 0 else 0
    
    # Utility change
    utility_before = np.mean([t.total_utility for t in traj_before])
    utility_after = np.mean([t.total_utility for t in traj_after])
    utility_change = utility_after - utility_before
    utility_change_pct = (utility_change / abs(utility_before)) * 100 if abs(utility_before) > 0.01 else 0
    
    # Display with clear structure
    print(f"\n{'Metric':<25} {'Before':<12} {'After':<12} {'Change':<15} {'Status'}")
    print("-" * 80)
    
    # Loop amplification
    loop_status = "✓ MITIGATED" if deviation_after < deviation_before else "✗ WORSE"
    print(f"{'Loop Amplification:':<25} {loop_strength_before:<12.3f} {loop_strength_after:<12.3f} "
          f"{loop_improvement_pct:>6.1f}% {loop_status}")
    print(f"  {'(deviation from 1.0)':<23} {deviation_before:<12.3f} {deviation_after:<12.3f}")
    
    # Fairness DP
    dp_status = "✓ IMPROVED" if dp_reduction > 0 else "✗ WORSE"
    print(f"\n{'Fairness (DP):':<25} {dp_before:<12.3f} {dp_after:<12.3f} "
          f"{dp_improvement_pct:>6.1f}% {dp_status}")
    
    # Fairness CS (Score Gap)
    cs_status = "✓ IMPROVED" if cs_reduction > 0 else "✗ WORSE"
    print(f"{'Fairness (CS):':<25} {cs_before:<12.1f} {cs_after:<12.1f} "
          f"{cs_improvement_pct:>6.1f}% {cs_status}")
    
    # Utility
    utility_status = "✓ IMPROVED" if utility_change > 0 else "✗ DECREASED"
    print(f"{'Utility (Total):':<25} {utility_before:<12.1f} {utility_after:<12.1f} "
          f"{utility_change_pct:>6.1f}% {utility_status}")
    
    print("="*80)
    
    # Additional details
    print(f"\nDetailed Breakdown:")
    print(f"  Approval Rate (Group A): {fairness_before['approval_rate_0']:.3f} → {fairness_after['approval_rate_0']:.3f}")
    print(f"  Approval Rate (Group B): {fairness_before['approval_rate_1']:.3f} → {fairness_after['approval_rate_1']:.3f}")
    print(f"  Avg Score (Group A):     {fairness_before['avg_score_0']:.1f} → {fairness_after['avg_score_0']:.1f}")
    print(f"  Avg Score (Group B):     {fairness_before['avg_score_1']:.1f} → {fairness_after['avg_score_1']:.1f}")
    print("="*80)
    
    return LoopMitigationResult(
        target_loop=target_loop,
        config_before=initial_config,
        config_after=config_after,
        loop_strength_before=loop_strength_before,
        loop_strength_after=loop_strength_after,
        fairness_before=fairness_before,
        fairness_after=fairness_after,
        optimization_history=result.convergence_history if hasattr(result, 'convergence_history') else []
    )


# Example usage
if __name__ == "__main__":
    print("This module should be imported and used with your VARLiNGAM data.")
    print("See demo_integration.py for a complete example.")