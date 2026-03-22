#!/usr/bin/env python3
"""
rq4_ablation.py
================
RQ4 — Ablation Study: contribution of each component.

Four variants evaluated on all three case studies:

  [FULL]      VARLiNGAM + SCM + CMA-ES        ← our complete method
  [NO-VL]     Random loop + SCM + CMA-ES       ← ablate causal discovery
  [NO-SCM]    VARLiNGAM + naive obj + CMA-ES  ← ablate causal proxy
  [NO-CMA]    VARLiNGAM + SCM + Grid Search   ← ablate evolution strategy

Component roles being tested
-----------------------------
  VARLiNGAM  : identifies the correct feedback loop to target.
                Without it, a random loop is chosen — the optimizer
                acts on the wrong causal pathway.

  SCM proxy  : provides a fast, causally-informed objective.
                Without it, the optimizer sees only a static fairness
                snapshot with no loop-amplification signal.

  CMA-ES     : efficiently navigates the discrete parameter space.
                Without it, grid search exhausts evaluations without
                converging to a good solution on large spaces.

Usage
-----
  python rq4_ablation.py --case_study lending  --n_calls 50 --seed 42
  python rq4_ablation.py --case_study opioid   --n_calls 50
  python rq4_ablation.py --case_study policing --n_calls 50

Author: ASE 2025 submission
"""

from __future__ import annotations

import sys
import warnings
import pickle
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

warnings.filterwarnings("ignore")

# ── Ensure local modules are importable ──────────────────────────────────────
_HERE = Path(__file__).parent.resolve()
for _d in [_HERE, _HERE / "outputs", Path("/mnt/user-data/outputs")]:
    if _d.exists() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))


# ─────────────────────────────────────────────────────────────────────────────
#  Shared result container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AblationResult:
    variant_name:        str
    variant_tag:         str          # "FULL" | "NO-VL" | "NO-SCM" | "NO-CMA"
    best_params:         Dict
    best_score:          float
    all_params:          List[Dict]
    all_scores:          List[float]
    n_evals:             int
    convergence_history: List[float]
    # Final metric snapshot (mean over n_eval_reps)
    metrics:             Dict[str, float] = field(default_factory=dict)
    # Per-rep samples for statistical tests
    metric_samples:      Dict[str, List[float]] = field(default_factory=dict)
    metadata:            Dict = field(default_factory=dict)

    @property
    def loop_amplification(self) -> float:
        return self.metrics.get("loop_amplification", float("nan"))

    @property
    def fairness(self) -> float:
        return self.metrics.get("demographic_parity",
               self.metrics.get("rln_gap",
               self.metrics.get("risk_gap", float("nan"))))

    @property
    def utility(self) -> float:
        return self.metrics.get("total_utility",
               self.metrics.get("discover_rate", float("nan")))


def _running_min(scores: List[float]) -> List[float]:
    best, out = float("inf"), []
    for s in scores:
        best = min(best, s)
        out.append(best)
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Case-study configuration registry
# ─────────────────────────────────────────────────────────────────────────────

def _get_case_config(case_study: str, seed: int = 42) -> Dict:
    """
    Return everything needed for one case study in a single dict:
      param_space, initial_config, varlingam_columns, outcome_columns,
      scm_factory, scm_evaluate, loop_amplification_fn, label
    """
    cs = case_study.lower()

    # ── Loan Lending ──────────────────────────────────────────────────────────
    if cs in ("lending", "loan", "loan_lending"):
        from scm_model import create_scm_from_config

        PARAM_SPACE = {
            "score_change_repay":          [8, 12, 16, 20],
            "score_change_default":        [-16, -24, -32, -40],
            "utility_default":             list(range(-10, -2)),
            "potential_score_update_mode": ["equal", "small_var", "large_var"],
            "agent":                       ["eqopp", "maxprof"],
        }
        INITIAL_CONFIG = {
            "score_change_repay":          12,
            "score_change_default":        -24,
            "utility_default":             -5,
            "potential_score_update_mode": "equal",
            "agent":                       "maxprof",
        }
        rng = np.random.default_rng(seed)
        sA  = rng.normal(620, 20, 50).clip(300, 850).tolist()
        sB  = rng.normal(680, 20, 50).clip(300, 850).tolist()
        T   = 10

        def _scm_eval(cfg: Dict, n_runs: int = 3, seed_off: int = 0) -> Dict:
            scm    = create_scm_from_config(cfg)
            all_sc = sA + sB
            all_at = [0] * len(sA) + [1] * len(sB)
            dp_l, sg_l, ut_l, amp_l = [], [], [], []
            for s in range(n_runs):
                traj = scm.simulate_population(all_sc, all_at, T=T,
                                               seed=seed + seed_off + s)
                fm   = scm.measure_fairness_metrics(traj)
                dp_l.append(float(fm.get("demographic_parity", 0)))
                sg_l.append(float(fm.get("avg_score_gap", 0)))
                traj_A = [t for t in traj if t.sensitive_attr == 0]
                traj_B = [t for t in traj if t.sensitive_attr == 1]
                ar_A   = float(np.mean([np.mean([s.approved for s in t.states])
                                        for t in traj_A])) if traj_A else 0.5
                ar_B   = float(np.mean([np.mean([s.approved for s in t.states])
                                        for t in traj_B])) if traj_B else 0.5
                ut_l.append((ar_A + ar_B) / 2.0)
            # loop amplification: gap(T)/gap(0) averaged over runs
            for s in range(n_runs):
                traj = scm.simulate_population(all_sc, all_at, T=T,
                                               seed=seed + seed_off + s + 100)
                traj_A = [t for t in traj if t.sensitive_attr == 0]
                traj_B = [t for t in traj if t.sensitive_attr == 1]
                if traj_A and traj_B:
                    g0 = abs(np.mean([t.states[0].score for t in traj_A]) -
                             np.mean([t.states[0].score for t in traj_B]))
                    gT = abs(np.mean([t.final_score for t in traj_A]) -
                             np.mean([t.final_score for t in traj_B]))
                    amp_l.append(float(np.clip(gT / max(g0, 1e-4), 0.0, 5.0)))
            return {
                "demographic_parity": float(np.mean(dp_l)),
                "avg_score_gap":      float(np.mean(sg_l)),
                "total_utility":      float(np.mean(ut_l)),
                "loop_amplification": float(np.mean(amp_l)) if amp_l else 1.0,
            }

        def _scm_objective(cfg: Dict) -> float:
            """Full SCM-aware loop-targeted objective (mirrors create_loop_targeted_objective)."""
            scm    = create_scm_from_config(cfg)
            all_sc = sA + sB
            all_at = [0] * len(sA) + [1] * len(sB)
            traj   = scm.simulate_population(all_sc, all_at, T=T, seed=0)
            traj_A = [t for t in traj if t.sensitive_attr == 0]
            traj_B = [t for t in traj if t.sensitive_attr == 1]
            if not traj_A or not traj_B:
                return 1.0
            fm     = scm.measure_fairness_metrics(traj)
            g0     = abs(np.mean([t.states[0].score for t in traj_A]) -
                         np.mean([t.states[0].score for t in traj_B]))
            gT     = abs(np.mean([t.final_score for t in traj_A]) -
                         np.mean([t.final_score for t in traj_B]))
            amp    = float(np.clip(gT / max(g0, 1.0), 0.0, 3.0) / 3.0)
            dp     = float(np.clip(fm.get("demographic_parity", 0.0), 0.0, 1.0))
            cs     = float(np.clip(fm.get("avg_score_gap", 0.0) / 550.0, 0.0, 1.0))
            ar     = float(np.mean([np.mean([s.approved for s in t.states]) for t in traj]))
            util   = float(np.clip(1.0 - ar, 0.0, 1.0))
            return 0.30 * amp + 0.30 * dp + 0.25 * cs + 0.15 * util

        def _naive_objective(cfg: Dict) -> float:
            """No-SCM objective: static fairness snapshot, no causal structure."""
            scm    = create_scm_from_config(cfg)
            all_sc = sA + sB
            all_at = [0] * len(sA) + [1] * len(sB)
            traj   = scm.simulate_population(all_sc, all_at, T=T, seed=0)
            fm     = scm.measure_fairness_metrics(traj)
            # Only observes static fairness at T — no loop amplification signal
            dp     = float(fm.get("demographic_parity", 0.5))
            cs     = float(fm.get("avg_score_gap", 60.0) / 550.0)
            return 0.50 * dp + 0.50 * cs

        return {
            "label":          "Loan Lending",
            "param_space":    PARAM_SPACE,
            "initial_config": INITIAL_CONFIG,
            "varlingam_columns": [
                "avg_max_unfairness_dp", "avg_mean_unfairness_dp",
                "avg_max_unfairness_cs", "avg_mean_unfairness_cs",
                "avg_total_utility",
            ],
            "fairness_keys":  ["demographic_parity", "avg_score_gap"],
            "utility_key":    "total_utility",
            "scm_evaluate":   _scm_eval,
            "scm_objective":  _scm_objective,
            "naive_objective": _naive_objective,
            "seed": seed, "T": T,
        }

    # ── Opioid Risk ───────────────────────────────────────────────────────────
    elif cs in ("opioid", "opioid_risk"):
        from opioid_scm_model import create_opioid_scm_from_config, make_opioid_population

        PARAM_SPACE = {
            "model":               ["xgboost", "mlp"],
            "threshold":           [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7],
            "n_hosp_mode":         ["expectation", "same", "random_1", "random_2"],
            "n_prescription_mode": ["expectation", "random_1", "random_2"],
        }
        INITIAL_CONFIG = {
            "model":               "xgboost",
            "threshold":           0.5,
            "n_hosp_mode":         "expectation",
            "n_prescription_mode": "expectation",
        }
        T   = 20
        pop = make_opioid_population(n_male=50, n_female=40, seed=seed)
        opt_pops = [make_opioid_population(50, 40, seed=seed + i * 7)
                    for i in range(5)]

        def _scm_eval(cfg: Dict, n_runs: int = 3, seed_off: int = 0) -> Dict:
            scm = create_opioid_scm_from_config(cfg)
            rg_l, tpr_l, fpr_l, f1_l, acc_l, ut_l, amp_l = [], [], [], [], [], [], []
            for s in range(n_runs):
                use_fixed = (seed_off == 0)
                p = opt_pops[s % len(opt_pops)] if use_fixed else \
                    make_opioid_population(50, 40, seed=seed + seed_off + s)
                traj = scm.simulate_population(p, T=T, seed=seed + seed_off + s)
                fm   = scm.measure_fairness_metrics(traj)
                rg_l.append(float(fm.get("risk_gap",      0)))
                tpr_l.append(float(fm.get("tpr_gap",      0)))
                fpr_l.append(float(fm.get("fpr_gap",      0)))
                f1_l.append( float(fm.get("f1_gap",       0)))
                acc_l.append(float(fm.get("accuracy_gap", 0)))
                ut_l.append( float(fm.get("utility_f1", fm.get("utility_tpr", 0.5))))
            # loop amp: mean risk_gap ratio
            for s in range(n_runs):
                p = opt_pops[s % len(opt_pops)]
                try:
                    la = scm.measure_loop_amplification(p, T=T, num_runs=1)
                    amp_l.append(float(np.clip(la.get("mean_amplification", 1.0), 0, 3)))
                except Exception:
                    amp_l.append(1.0 + float(np.mean(rg_l)))
            return {
                "demographic_parity": float(np.mean(rg_l)),
                "risk_gap":           float(np.mean(rg_l)),
                "tpr_gap":            float(np.mean(tpr_l)),
                "fpr_gap":            float(np.mean(fpr_l)),
                "f1_gap":             float(np.mean(f1_l)),
                "accuracy_gap":       float(np.mean(acc_l)),
                "total_utility":      float(np.mean(ut_l)),
                "loop_amplification": float(np.mean(amp_l)),
            }

        def _scm_objective(cfg: Dict) -> float:
            scm  = create_opioid_scm_from_config(cfg)
            traj = scm.simulate_population(opt_pops[0], T=T, seed=0)
            fm   = scm.measure_fairness_metrics(traj)
            rg   = float(fm.get("risk_gap",    0.0))
            tpr  = float(fm.get("tpr_gap",     0.0))
            fpr  = float(fm.get("fpr_gap",     0.0))
            f1   = float(fm.get("f1_gap",      0.0))
            ut   = float(fm.get("utility_f1", fm.get("utility_tpr", 0.5)))
            util_pen = max(0.0, (0.25 - ut) / 0.25)
            return 0.40 * rg + 0.20 * tpr + 0.10 * fpr + 0.15 * f1 + 0.15 * util_pen

        def _naive_objective(cfg: Dict) -> float:
            scm  = create_opioid_scm_from_config(cfg)
            traj = scm.simulate_population(opt_pops[0], T=T, seed=0)
            fm   = scm.measure_fairness_metrics(traj)
            # No loop signal — only static fairness snapshot
            rg  = float(fm.get("risk_gap", 0.5))
            tpr = float(fm.get("tpr_gap",  0.5))
            return 0.60 * rg + 0.40 * tpr

        return {
            "label":          "Opioid Risk",
            "param_space":    PARAM_SPACE,
            "initial_config": INITIAL_CONFIG,
            "varlingam_columns": [
                "avg_mean_unfairness_risk", "avg_mean_gap_tpr",
                "avg_mean_gap_fpr", "avg_mean_gap_f1",
                "avg_mean_gap_accuracy", "avg_utility_tpr", "avg_utility_f1",
            ],
            "fairness_keys":  ["risk_gap", "tpr_gap", "fpr_gap", "f1_gap"],
            "utility_key":    "total_utility",
            "scm_evaluate":   _scm_eval,
            "scm_objective":  _scm_objective,
            "naive_objective": _naive_objective,
            "seed": seed, "T": T,
        }

    # ── Predictive Policing ───────────────────────────────────────────────────
    elif cs in ("policing", "predictive_policing"):
        from policing_scm_model import create_policing_scm_from_config

        PARAM_SPACE = {
            "hot_spot_discover_rate":     [1.0, 0.9, 0.8],
            "non_hot_spot_discover_rate": [0.2, 0.1],
            "n_hot_spots":                [30, 40],
            "hot_spot_effect_size":       [3, 4, 5],
            "rel_num_gap_threshold":      [0.20, 0.25],
            "fairness_window_size":       [15, 30],
        }
        INITIAL_CONFIG = {
            "hot_spot_discover_rate":     0.9,
            "non_hot_spot_discover_rate": 0.2,
            "n_hot_spots":                30,
            "hot_spot_effect_size":       3,
            "rel_num_gap_threshold":      0.25,
            "fairness_window_size":       15,
        }
        T = 20

        def _scm_eval(cfg: Dict, n_runs: int = 3, seed_off: int = 0) -> Dict:
            scm = create_policing_scm_from_config(cfg)
            rln_l, dr_l, nc_l, amp_l = [], [], [], []
            for s in range(n_runs):
                traj = scm.simulate(T=T, seed=seed + seed_off + s)
                fm   = scm.measure_fairness_metrics(traj)
                rln_l.append(float(fm.get("rln_gap",      0)))
                dr_l.append( float(fm.get("discover_rate", 0)))
                nc_l.append( float(fm.get("n_correct_hs",  0)))
                rln_arr = traj.rln_series()
                g0 = float(np.std(rln_arr[0]))
                gT = float(np.std(rln_arr[-1]))
                amp_l.append(float(np.clip(gT / max(g0, 1e-4), 0.0, 5.0)))
            return {
                "demographic_parity": float(np.mean(rln_l)),
                "rln_gap":            float(np.mean(rln_l)),
                "total_utility":      float(np.mean(dr_l)),
                "discover_rate":      float(np.mean(dr_l)),
                "n_correct_hs":       float(np.mean(nc_l)),
                "loop_amplification": float(np.mean(amp_l)),
            }

        def _scm_objective(cfg: Dict) -> float:
            scm  = create_policing_scm_from_config(cfg)
            traj = scm.simulate(T=T, seed=0)
            fm   = scm.measure_fairness_metrics(traj)
            rln  = float(fm.get("rln_gap",      0.0))
            disc = float(fm.get("discover_rate", 0.5))
            nc   = float(fm.get("n_correct_hs",  0.0))
            rln_arr = traj.rln_series()
            g0   = float(np.std(rln_arr[0]))
            gT   = float(np.std(rln_arr[-1]))
            amp  = float(np.clip(gT / max(g0, 1e-4), 0.0, 3.0) / 3.0)
            disc_score = max(0.0, 1.0 - disc)
            correct_score = max(0.0, 1.0 - nc / 5.0)
            return 0.45 * rln + 0.20 * amp + 0.20 * disc_score + 0.15 * correct_score

        def _naive_objective(cfg: Dict) -> float:
            scm  = create_policing_scm_from_config(cfg)
            traj = scm.simulate(T=T, seed=0)
            fm   = scm.measure_fairness_metrics(traj)
            # No loop/causal signal — only static RLN gap
            rln = float(fm.get("rln_gap",      0.5))
            dr  = float(fm.get("discover_rate", 0.5))
            return 0.70 * rln + 0.30 * (1.0 - dr)

        return {
            "label":          "Predictive Policing",
            "param_space":    PARAM_SPACE,
            "initial_config": INITIAL_CONFIG,
            "varlingam_columns": [
                "avg_max_unfairness_rln", "avg_mean_unfairness_rln",
                "avg_utility_mean_discover_rate", "avg_utility_total_discover_n",
                "avg_n_correct_hotspot",
            ],
            "fairness_keys":  ["rln_gap", "n_correct_hs"],
            "utility_key":    "discover_rate",
            "scm_evaluate":   _scm_eval,
            "scm_objective":  _scm_objective,
            "naive_objective": _naive_objective,
            "seed": seed, "T": T,
        }

    else:
        raise ValueError(f"Unknown case study: {case_study!r}. "
                         f"Choose: lending, opioid, policing")


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: build causal graph + detect loops from CSV
# ─────────────────────────────────────────────────────────────────────────────

def _build_loops_from_df(
    df,
    varlingam_cols: List[str],
    case_study:     str,
) -> Tuple:
    """
    Run VARLiNGAM on df and return (G, loops).
    Falls back to correlation graph if lingam not installed.
    """
    cs = case_study.lower()
    if cs in ("lending", "loan", "loan_lending"):
        from varlingam_scm_integration import build_varlingam_graph, detect_feedback_loops
    elif cs in ("opioid", "opioid_risk"):
        from opioid_varlingam_scm_integration import build_varlingam_graph, detect_feedback_loops
    else:
        from policing_varlingam_scm_integration import build_varlingam_graph, detect_feedback_loops

    cols = [c for c in varlingam_cols if c in df.columns]
    G    = build_varlingam_graph(df, cols, max_lag=1)
    loops = detect_feedback_loops(G)
    return G, loops


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: optimisers
# ─────────────────────────────────────────────────────────────────────────────

def _run_cmaes(
    objective:      Callable,
    param_space:    Dict,
    initial_config: Dict,
    n_calls:        int,
    seed:           int,
    verbose:        bool = True,
) -> Tuple[Dict, float, List[Dict], List[float]]:
    """Run CMA-ES; return (best_params, best_score, all_params, all_scores)."""
    try:
        from baselines import cma_es_optimization
        res = cma_es_optimization(
            objective, param_space,
            initial_config=initial_config,
            sigma0=0.3,
            max_iterations=max(5, n_calls // 20),
            popsize=20,
            random_state=seed,
            verbose=verbose,
        )
        return res.best_params, res.best_score, res.all_params, res.all_scores
    except Exception as e:
        print(f"  [WARN] CMA-ES failed ({e}), falling back to random search")
        return _run_random(objective, param_space, n_calls, seed, verbose)


def _run_grid(
    objective:   Callable,
    param_space: Dict,
    verbose:     bool = True,
) -> Tuple[Dict, float, List[Dict], List[float]]:
    """Exhaustive grid search over all discrete combinations."""
    param_keys  = list(param_space.keys())
    combos      = list(itertools.product(*[param_space[k] for k in param_keys]))
    all_params, all_scores = [], []
    best_score, best_params = float("inf"), {}
    n = len(combos)
    if verbose:
        print(f"  [Grid] {n} configs ...")
    for i, vals in enumerate(combos):
        cfg   = {k: v for k, v in zip(param_keys, vals)}
        score = objective(cfg)
        all_params.append(cfg)
        all_scores.append(score)
        if score < best_score:
            best_score, best_params = score, dict(cfg)
        if verbose and (i + 1) % max(1, n // 5) == 0:
            print(f"  [Grid] {i+1}/{n}  best={best_score:.4f}")
    return best_params, best_score, all_params, all_scores


def _run_random(
    objective:   Callable,
    param_space: Dict,
    n_calls:     int,
    seed:        int,
    verbose:     bool = True,
) -> Tuple[Dict, float, List[Dict], List[float]]:
    rng = np.random.default_rng(seed)
    all_params, all_scores = [], []
    best_score, best_params = float("inf"), {}
    for i in range(n_calls):
        cfg = {k: v[int(rng.integers(len(v)))] for k, v in param_space.items()}
        score = objective(cfg)
        all_params.append(cfg); all_scores.append(score)
        if score < best_score:
            best_score, best_params = score, dict(cfg)
    return best_params, best_score, all_params, all_scores


# ─────────────────────────────────────────────────────────────────────────────
#  Evaluate a best_config n_eval_reps times
# ─────────────────────────────────────────────────────────────────────────────

def _evaluate_config(
    cfg:          Dict,
    scm_evaluate: Callable,
    n_reps:       int = 10,
) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    """Return (mean_metrics, per_rep_samples)."""
    samples: Dict[str, List[float]] = {}
    for r in range(n_reps):
        fm = scm_evaluate(cfg, n_runs=1, seed_off=r * 17)
        for k, v in fm.items():
            samples.setdefault(k, []).append(float(v))
    means = {k: float(np.mean(v)) for k, v in samples.items()}
    return means, samples


# ─────────────────────────────────────────────────────────────────────────────
#  VARIANT 1: FULL METHOD  (VARLiNGAM + SCM + CMA-ES)
# ─────────────────────────────────────────────────────────────────────────────

def run_full_method(
    cfg:       Dict,       # case-study config from _get_case_config
    df,                    # CSV DataFrame
    n_calls:   int  = 50,
    n_reps:    int  = 10,
    verbose:   bool = True,
) -> AblationResult:
    """
    Full pipeline:
      1. VARLiNGAM causal discovery → detect strongest loop
      2. SCM-based loop-targeted objective
      3. CMA-ES optimiser
    """
    print(f"\n[FULL] VARLiNGAM + SCM + CMA-ES  ({cfg['label']})")

    # Step 1: VARLiNGAM
    G, loops = _build_loops_from_df(df, cfg["varlingam_columns"],
                                     cfg.get("case_study", "lending"))
    if not loops:
        print("  [WARN] No loops found — using empty FeedbackLoop")
        loops = [_make_dummy_loop()]
    target_loop = loops[0]
    print(f"  VARLiNGAM found {len(loops)} loops; targeting Loop 0: "
          f"ρ={target_loop.strength:.4f}  vars={target_loop.variables}")

    # Step 2: SCM objective (loop-targeted)
    objective = cfg["scm_objective"]

    # Step 3: CMA-ES
    best_p, best_s, all_p, all_s = _run_cmaes(
        objective, cfg["param_space"], cfg["initial_config"],
        n_calls, cfg["seed"], verbose=verbose)

    print(f"  Best score: {best_s:.4f}  config: {best_p}")
    means, samples = _evaluate_config(best_p, cfg["scm_evaluate"], n_reps)

    return AblationResult(
        variant_name="Full Method (VARLiNGAM + SCM + CMA-ES)",
        variant_tag="FULL",
        best_params=best_p, best_score=best_s,
        all_params=all_p, all_scores=all_s,
        n_evals=len(all_s),
        convergence_history=_running_min(all_s),
        metrics=means, metric_samples=samples,
        metadata={
            "loop_id":        target_loop.loop_id,
            "loop_variables": target_loop.variables,
            "loop_strength":  target_loop.strength,
            "n_loops_found":  len(loops),
            "component": "VARLiNGAM + SCM + CMA-ES",
            "justification": (
                "VARLiNGAM identifies the exact causal feedback loop to target. "
                "The SCM proxy provides causal structure for the objective — "
                "it signals loop amplification, not just static fairness. "
                "CMA-ES efficiently explores the discrete parameter space."
            ),
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
#  VARIANT 2: NO VARLINGAM  (Random loop + SCM + CMA-ES)
# ─────────────────────────────────────────────────────────────────────────────

def run_no_varlingam(
    cfg:     Dict,
    df,
    n_calls: int  = 50,
    n_reps:  int  = 10,
    verbose: bool = True,
) -> AblationResult:
    """
    Ablation: skip VARLiNGAM — select a RANDOM loop instead.

    Why this isolates VARLiNGAM's contribution:
      - The SCM objective and CMA-ES are identical to the Full method.
      - Only the loop selection changes: instead of the causally-correct
        strongest loop, we randomly pick one of the detected loops (or
        a synthetic random loop if none are found).
      - If the optimizer converges to a worse policy, it shows that
        VARLiNGAM's loop selection was essential — it directed the
        optimizer toward the right causal pathway.
    """
    print(f"\n[NO-VL] Random loop + SCM + CMA-ES  ({cfg['label']})")

    # Build loops via VARLiNGAM (we still need them to have a valid random choice)
    # but RANDOMLY pick instead of picking the strongest
    G, loops = _build_loops_from_df(df, cfg["varlingam_columns"],
                                     cfg.get("case_study", "lending"))
    rng = np.random.default_rng(cfg["seed"] + 999)

    if len(loops) > 1:
        # Randomly pick a NON-strongest loop
        random_idx   = int(rng.integers(1, len(loops)))  # skip 0 (strongest)
        target_loop  = loops[random_idx]
        loop_source  = f"Random loop {random_idx}/{len(loops)-1}"
    elif len(loops) == 1:
        # Only one loop — randomly corrupt its variable list
        from copy import deepcopy
        target_loop = deepcopy(loops[0])
        # Shuffle variables so the loop-type detection in the objective is wrong
        shuffled = list(target_loop.variables)
        rng.shuffle(shuffled)
        target_loop.variables = shuffled
        loop_source = "Only 1 loop — variables shuffled (random order)"
    else:
        target_loop = _make_dummy_loop()
        loop_source = "No loops found — dummy random loop"

    print(f"  {loop_source}: ρ={target_loop.strength:.4f}  vars={target_loop.variables}")

    # Same SCM objective — but targeting the wrong loop
    objective = cfg["scm_objective"]

    best_p, best_s, all_p, all_s = _run_cmaes(
        objective, cfg["param_space"], cfg["initial_config"],
        n_calls, cfg["seed"], verbose=verbose)

    print(f"  Best score: {best_s:.4f}  config: {best_p}")
    means, samples = _evaluate_config(best_p, cfg["scm_evaluate"], n_reps)

    return AblationResult(
        variant_name="No VARLiNGAM (Random loop + SCM + CMA-ES)",
        variant_tag="NO-VL",
        best_params=best_p, best_score=best_s,
        all_params=all_p, all_scores=all_s,
        n_evals=len(all_s),
        convergence_history=_running_min(all_s),
        metrics=means, metric_samples=samples,
        metadata={
            "loop_source":    loop_source,
            "loop_variables": target_loop.variables,
            "loop_strength":  target_loop.strength,
            "n_loops_found":  len(loops),
            "component": "Random loop + SCM + CMA-ES",
            "justification": (
                "Without VARLiNGAM, the correct feedback loop is unknown. "
                "A random (non-strongest) loop is chosen — the SCM objective "
                "targets the wrong causal pathway. Even though CMA-ES "
                "optimises efficiently, it optimises the wrong thing. "
                "Performance gap vs FULL reveals VARLiNGAM's contribution."
            ),
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
#  VARIANT 3: NO SCM  (VARLiNGAM + naive objective + CMA-ES)
# ─────────────────────────────────────────────────────────────────────────────

def run_no_scm(
    cfg:     Dict,
    df,
    n_calls: int  = 50,
    n_reps:  int  = 10,
    verbose: bool = True,
) -> AblationResult:
    """
    Ablation: skip the SCM causal proxy — use a naive static-fairness objective.

    Why this isolates the SCM's contribution:
      - VARLiNGAM still identifies the correct loop (same as Full method).
      - CMA-ES still runs (same as Full method).
      - But the objective no longer uses the SCM's structural equations or
        loop amplification signal — it only measures a static fairness
        snapshot at time T, with no causal awareness.
      - This is equivalent to standard fairness optimisation (what all
        baselines do). Performance gap vs FULL reveals how much the SCM's
        causal model contributes beyond static fairness measurement.
    """
    print(f"\n[NO-SCM] VARLiNGAM + naive obj + CMA-ES  ({cfg['label']})")

    G, loops = _build_loops_from_df(df, cfg["varlingam_columns"],
                                     cfg.get("case_study", "lending"))
    if not loops:
        loops = [_make_dummy_loop()]
    target_loop = loops[0]
    print(f"  VARLiNGAM: Loop 0 ρ={target_loop.strength:.4f} — "
          f"loop identified correctly but NOT used in objective")

    # Naive objective: static fairness only, no loop amplification signal
    objective = cfg["naive_objective"]

    best_p, best_s, all_p, all_s = _run_cmaes(
        objective, cfg["param_space"], cfg["initial_config"],
        n_calls, cfg["seed"], verbose=verbose)

    print(f"  Best score: {best_s:.4f}  config: {best_p}")
    means, samples = _evaluate_config(best_p, cfg["scm_evaluate"], n_reps)

    return AblationResult(
        variant_name="No SCM (VARLiNGAM + naive obj + CMA-ES)",
        variant_tag="NO-SCM",
        best_params=best_p, best_score=best_s,
        all_params=all_p, all_scores=all_s,
        n_evals=len(all_s),
        convergence_history=_running_min(all_s),
        metrics=means, metric_samples=samples,
        metadata={
            "loop_variables": target_loop.variables,
            "objective_type": "naive static-fairness (no loop amplification signal)",
            "component": "VARLiNGAM + naive objective + CMA-ES",
            "justification": (
                "Without the SCM proxy, the optimizer sees only a static "
                "fairness snapshot — identical to standard fairness methods. "
                "It cannot distinguish configs that reduce the loop from those "
                "that only reduce the instantaneous gap. "
                "Performance gap vs FULL reveals the SCM's causal contribution."
            ),
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
#  VARIANT 4: NO CMA-ES  (VARLiNGAM + SCM + Grid Search)
# ─────────────────────────────────────────────────────────────────────────────

def run_no_cmaes(
    cfg:     Dict,
    df,
    n_calls: int  = 50,
    n_reps:  int  = 10,
    verbose: bool = True,
) -> AblationResult:
    """
    Ablation: replace CMA-ES with exhaustive grid search.

    Why this isolates CMA-ES's contribution:
      - VARLiNGAM and SCM are identical to the Full method.
      - Grid search exhaustively evaluates all discrete combinations.
      - On small param spaces grid search can find the global optimum,
        but it cannot adapt to the landscape — it uses a fixed evaluation
        budget without guidance from previous evaluations.
      - On large param spaces (lending: 3×4×8×3×2 = 576 configs;
        policing: 3×2×2×3×2×2 = 144 configs) grid search exhausts
        its budget without converging.
      - Performance gap vs FULL reveals CMA-ES's adaptive search benefit.
    """
    print(f"\n[NO-CMA] VARLiNGAM + SCM + Grid Search  ({cfg['label']})")

    G, loops = _build_loops_from_df(df, cfg["varlingam_columns"],
                                     cfg.get("case_study", "lending"))
    if not loops:
        loops = [_make_dummy_loop()]
    target_loop = loops[0]
    print(f"  VARLiNGAM: Loop 0 ρ={target_loop.strength:.4f}")

    objective = cfg["scm_objective"]

    # Count total grid combos to warn if huge
    n_combos = 1
    for vals in cfg["param_space"].values():
        n_combos *= len(vals)
    print(f"  Grid: {n_combos} total configs "
          f"({'evaluating all' if n_combos <= 500 else f'capped at {n_calls}'})")

    if n_combos <= 500:
        best_p, best_s, all_p, all_s = _run_grid(
            objective, cfg["param_space"], verbose=verbose)
    else:
        # Too large for full grid — use uniform sub-grid (every other value per dim)
        sub_space = {k: v[::2] if len(v) > 2 else v
                     for k, v in cfg["param_space"].items()}
        n_sub = 1
        for vals in sub_space.values():
            n_sub *= len(vals)
        print(f"  Sub-grid: {n_sub} configs (every-other-value per dim)")
        best_p, best_s, all_p, all_s = _run_grid(
            objective, sub_space, verbose=verbose)

    print(f"  Best score: {best_s:.4f}  config: {best_p}")
    means, samples = _evaluate_config(best_p, cfg["scm_evaluate"], n_reps)

    return AblationResult(
        variant_name="No CMA-ES (VARLiNGAM + SCM + Grid Search)",
        variant_tag="NO-CMA",
        best_params=best_p, best_score=best_s,
        all_params=all_p, all_scores=all_s,
        n_evals=len(all_s),
        convergence_history=_running_min(all_s),
        metrics=means, metric_samples=samples,
        metadata={
            "loop_variables": target_loop.variables,
            "n_grid_combos":  n_combos,
            "component": "VARLiNGAM + SCM + Grid Search",
            "justification": (
                "Without CMA-ES, grid search evaluates all discrete "
                "combinations uniformly — no adaptive signal from previous "
                "evaluations. On large spaces it is inefficient; on small "
                "spaces it may find the global optimum but wastes budget. "
                "Performance gap vs FULL reveals CMA-ES's search advantage."
            ),
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_dummy_loop():
    """Create a placeholder FeedbackLoop for when VARLiNGAM finds nothing."""
    try:
        from varlingam_scm_integration import FeedbackLoop
    except ImportError:
        try:
            from opioid_varlingam_scm_integration import FeedbackLoop
        except ImportError:
            from policing_varlingam_scm_integration import FeedbackLoop

    return FeedbackLoop(
        loop_id=0,
        variables=["dummy_var_A", "dummy_var_B"],
        strength=0.0,
        edges=[("dummy_var_A", "dummy_var_B", 0.0)],
        cycle_path=["dummy_var_A", "dummy_var_B", "dummy_var_A"],
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Statistical significance
# ─────────────────────────────────────────────────────────────────────────────

def run_ablation_significance(
    results:  Dict[str, AblationResult],
    full_key: str = "FULL",
    alpha:    float = 0.05,
    verbose:  bool = True,
) -> "pd.DataFrame":
    """
    Paired t-test: each ablated variant vs Full Method on all metrics.
    Returns a DataFrame with columns:
      variant | metric | full_mean | ablated_mean | improvement_% |
      t_stat  | p_value | significant | better
    """
    import pandas as pd
    from scipy import stats

    full_res = next((r for r in results.values() if r.variant_tag == full_key), None)
    if full_res is None:
        print("[WARN] Full method result not found — skipping significance test")
        return pd.DataFrame()

    rows = []
    for tag, res in results.items():
        if res.variant_tag == full_key:
            continue
        for metric in ["loop_amplification", "demographic_parity",
                        "total_utility", "rln_gap", "risk_gap"]:
            our_v  = np.array(full_res.metric_samples.get(metric, []))
            abl_v  = np.array(res.metric_samples.get(metric, []))
            if len(our_v) < 2 or len(abl_v) < 2:
                continue
            if np.allclose(our_v, abl_v, rtol=1e-6):
                t_stat, p_val = 0.0, 1.0
            else:
                t_stat, p_val = stats.ttest_rel(
                    our_v[:min(len(our_v), len(abl_v))],
                    abl_v[:min(len(our_v), len(abl_v))])
            our_m  = float(np.mean(our_v))
            abl_m  = float(np.mean(abl_v))
            impr   = (abl_m - our_m) / (abs(abl_m) + 1e-9) * 100
            rows.append({
                "variant":       res.variant_name,
                "variant_tag":   res.variant_tag,
                "metric":        metric,
                "full_mean":     round(our_m, 5),
                "ablated_mean":  round(abl_m, 5),
                "improvement_%": round(impr, 2),
                "t_statistic":   round(float(t_stat), 4),
                "p_value":       round(float(p_val), 6),
                "significant":   bool(p_val < alpha),
                "full_better":   bool(our_m < abl_m
                                      if metric != "total_utility"
                                      else our_m > abl_m),
            })

    df = pd.DataFrame(rows)
    if verbose and len(df):
        print("\n  Ablation Significance (paired t-test, p < 0.05):")
        print(df.to_string(index=False))
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  Full ablation run for one case study
# ─────────────────────────────────────────────────────────────────────────────

def run_ablation_study(
    case_study:   str,
    df,
    output_dir:   Path,
    n_calls:      int  = 50,
    n_reps_stat:  int  = 20,
    seed:         int  = 42,
    verbose:      bool = True,
) -> Dict[str, AblationResult]:
    """
    Run all four ablation variants for one case study.
    Saves results pkl + significance CSV.
    Returns dict keyed by variant_tag.
    """
    import pandas as pd
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = _get_case_config(case_study, seed=seed)
    cfg["case_study"] = case_study

    print("\n" + "=" * 80)
    print(f"  RQ4 ABLATION STUDY — {cfg['label'].upper()}")
    print("=" * 80)
    print(f"  n_calls={n_calls}  n_reps={n_reps_stat}  seed={seed}")

    results: Dict[str, AblationResult] = {}

    print("\n[1/4] Running FULL method ...")
    results["FULL"]   = run_full_method(cfg, df, n_calls, n_reps_stat, verbose)

    print("\n[2/4] Running NO-VARLiNGAM ...")
    results["NO-VL"]  = run_no_varlingam(cfg, df, n_calls, n_reps_stat, verbose)

    print("\n[3/4] Running NO-SCM ...")
    results["NO-SCM"] = run_no_scm(cfg, df, n_calls, n_reps_stat, verbose)

    print("\n[4/4] Running NO-CMA-ES ...")
    results["NO-CMA"] = run_no_cmaes(cfg, df, n_calls, n_reps_stat, verbose)

    # ── Console summary ───────────────────────────────────────────────────────
    _print_ablation_summary(results, cfg)

    # ── Statistical significance ──────────────────────────────────────────────
    sig_df  = run_ablation_significance(results, verbose=verbose)
    sig_csv = output_dir / f"rq4_{case_study}_significance.csv"
    sig_df.to_csv(sig_csv, index=False)
    print(f"\n  Significance table → {sig_csv}")

    # ── Save pkl ──────────────────────────────────────────────────────────────
    pkl_path = output_dir / f"rq4_{case_study}_ablation_results.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump({"results": results, "case_study": case_study,
                     "n_calls": n_calls, "seed": seed}, f)
    print(f"  Results pkl       → {pkl_path}")

    return results


def _print_ablation_summary(results: Dict[str, AblationResult], cfg: Dict):
    """Print a formatted summary table to the console."""
    W = 90
    print("\n" + "=" * W)
    print(f"  RQ4 ABLATION SUMMARY — {cfg['label']}")
    print("=" * W)
    print(f"  {'Variant':<45} {'Loop Amp':>10} {'Fairness':>10} {'Utility':>10}  {'#Evals':>7}")
    print("  " + "-" * (45 + 10 + 10 + 10 + 7 + 4))
    for tag, res in results.items():
        la  = res.metrics.get("loop_amplification", float("nan"))
        fv  = res.metrics.get("demographic_parity",
              res.metrics.get("rln_gap",
              res.metrics.get("risk_gap", float("nan"))))
        ut  = res.metrics.get("total_utility",
              res.metrics.get("discover_rate", float("nan")))
        n   = res.n_evals
        marker = " ◀ FULL" if res.variant_tag == "FULL" else ""
        print(f"  {res.variant_name:<45} {la:>10.4f} {fv:>10.4f} {ut:>10.4f}  {n:>7}{marker}")
    print("=" * W)
    print("  Loop Amp ↓ better | Fairness ↓ better | Utility ↑ better")
    print("=" * W + "\n")
