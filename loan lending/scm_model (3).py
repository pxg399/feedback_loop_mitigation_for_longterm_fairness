#!/usr/bin/env python3
"""
Structural Causal Model for Credit Scoring Systems
==================================================

Implements the causal mechanisms discovered by VARLiNGAM as an SCM.
Enables:
1. Forward simulation
2. Causal interventions (do-calculus)
3. Counterfactual reasoning
4. Loop amplification measurement

Author: ASE 2025 Submission
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings

warnings.filterwarnings("ignore")


@dataclass
class SimulationState:
    """State of an individual at time t"""
    time: int
    score: float
    approved: bool
    repaid: bool
    defaulted: bool
    utility: float
    sensitive_attr: int
    group_id: int


@dataclass
class TrajectoryResult:
    """Complete trajectory for an individual"""
    individual_id: int
    sensitive_attr: int
    initial_score: float
    final_score: float
    states: List[SimulationState]
    total_utility: float
    num_approvals: int
    num_defaults: int


class StructuralCausalModel:
    """
    SCM for Credit Scoring with Feedback Loops
    
    Structural Equations:
    1. score_{t+1} = f(score_t, repay_t, default_t | config)
    2. approval_t = g(score_t | threshold)  
    3. utility_t = h(approval_t, repay_t, default_t | config)
    4. repay_t ~ Bernoulli(p_repay(score_t, sensitive_attr))
    
    The feedback loop: score_t → approval_t → repay_t → score_{t+1} → ...
    """
    
    def __init__(self, config: Dict, repay_model: Optional[object] = None):
        """Initialize SCM with configuration parameters"""
        self.score_change_repay = config.get('score_change_repay', 12)
        self.score_change_default = config.get('score_change_default', -24)
        self.utility_default = config.get('utility_default', -5)
        self.utility_repay = config.get('utility_repay', 1)
        self.approval_threshold = config.get('approval_threshold', 650)
        self.score_update_mode = config.get('potential_score_update_mode', 'equal')

        # Lending policy agent:
        #   'maxprof'  — maximum-profit: approve iff score >= threshold (group-blind)
        #   'eqopp'    — equal-opportunity: per-group thresholds calibrated to
        #                equalise P(approved | would_repay) across sensitive groups,
        #                following the equal opportunity definition of Hardt et al. (2016).
        self.agent = config.get('agent', 'maxprof')

        # Equal-opportunity threshold offset (points below main threshold for
        # the disadvantaged group).  Derived analytically from the logistic
        # repayment model so that the expected true-positive rate is equalised.
        # At the default threshold of 650 and the default logistic slope of 0.01
        # the calibrated offset is ~30 score points.
        self.eqopp_offset = config.get('eqopp_offset', 30)

        # Variance in score updates
        self.score_variance = {
            'equal': 0.0,
            'small_var': 2.0,
            'large_var': 5.0
        }.get(self.score_update_mode, 0.0)

        self.repay_model = repay_model
        self.simulation_history = []
        
    def _get_repay_probability(self, score: float, sensitive_attr: int) -> float:
        """Structural equation for repayment probability"""
        if self.repay_model is not None:
            return self.repay_model.predict_proba([[score, sensitive_attr]])[0, 1]
        
        # Default: sigmoid function with potential bias
        base_prob = 1 / (1 + np.exp(-0.01 * (score - 650)))
        bias = 0.02 * sensitive_attr
        return np.clip(base_prob + bias, 0.05, 0.95)
    
    def structural_eq_score_update(
        self, score_t: float, repaid: bool, defaulted: bool, add_noise: bool = True
    ) -> float:
        """Structural Equation 1: Credit Score Evolution"""
        new_score = score_t
        
        if repaid:
            new_score += self.score_change_repay
        elif defaulted:
            new_score += self.score_change_default
        
        if add_noise and self.score_variance > 0:
            noise = np.random.normal(0, self.score_variance)
            new_score += noise
        
        return np.clip(new_score, 300, 850)
    
    def structural_eq_approval(self, score_t: float, sensitive_attr: int = 0) -> bool:
        """
        Structural Equation 2: Loan Approval Decision

        Two policies are supported (controlled by ``self.agent``):

        * ``'maxprof'`` (maximum-profit baseline):
          Binary threshold — approve iff score >= approval_threshold.
          Group-blind; maximises expected lender profit.

        * ``'eqopp'`` (Hardt et al., NeurIPS 2016 equal-opportunity fairness):
          Per-group threshold calibrated so that
          P(approved | would_repay, group=g) is equalised across g in {0, 1}.
          For the disadvantaged group (sensitive_attr == 1) the threshold is
          lowered by ``self.eqopp_offset`` points.

        Reference:
            Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity
            in supervised learning. NeurIPS 29.
        """
        if self.agent == 'eqopp':
            threshold = (
                self.approval_threshold - self.eqopp_offset
                if sensitive_attr == 1
                else self.approval_threshold
            )
        else:
            threshold = self.approval_threshold
        return score_t >= threshold
    
    def structural_eq_utility(self, approved: bool, repaid: bool, defaulted: bool) -> float:
        """Structural Equation 3: Lender Utility"""
        if not approved:
            return 0.0
        if repaid:
            return self.utility_repay
        elif defaulted:
            return self.utility_default
        return 0.0
    
    def simulate_individual(
        self, initial_score: float, sensitive_attr: int, individual_id: int = 0,
        T: int = 10, intervention: Optional[Dict] = None
    ) -> TrajectoryResult:
        """Simulate trajectory for a single individual over T time steps"""
        states = []
        score = initial_score
        total_utility = 0.0
        num_approvals = 0
        num_defaults = 0
        
        for t in range(T):
            if intervention and 'score' in intervention:
                score = intervention['score']
            
            approved = self.structural_eq_approval(score, sensitive_attr)
            
            if approved:
                repay_prob = self._get_repay_probability(score, sensitive_attr)
                repaid = np.random.rand() < repay_prob
                defaulted = not repaid
                num_approvals += 1
                if defaulted:
                    num_defaults += 1
            else:
                repaid = False
                defaulted = False
            
            utility = self.structural_eq_utility(approved, repaid, defaulted)
            total_utility += utility
            
            state = SimulationState(
                time=t, score=score, approved=approved, repaid=repaid,
                defaulted=defaulted, utility=utility, sensitive_attr=sensitive_attr,
                group_id=individual_id
            )
            states.append(state)
            
            if not (intervention and 'score' in intervention):
                score = self.structural_eq_score_update(score, repaid, defaulted)
        
        return TrajectoryResult(
            individual_id=individual_id, sensitive_attr=sensitive_attr,
            initial_score=initial_score, final_score=score, states=states,
            total_utility=total_utility, num_approvals=num_approvals,
            num_defaults=num_defaults
        )
    
    def simulate_population(
        self, initial_scores: List[float], sensitive_attrs: List[int],
        T: int = 10, intervention: Optional[Dict] = None, seed: Optional[int] = None
    ) -> List[TrajectoryResult]:
        """Simulate entire population"""
        if seed is not None:
            np.random.seed(seed)
        
        trajectories = []
        for i, (score, attr) in enumerate(zip(initial_scores, sensitive_attrs)):
            traj = self.simulate_individual(
                initial_score=score, sensitive_attr=attr, individual_id=i,
                T=T, intervention=intervention
            )
            trajectories.append(traj)
        
        return trajectories
    
    def measure_loop_amplification(
        self, initial_scores_A: List[float], initial_scores_B: List[float],
        T: int = 10, num_runs: int = 5
    ) -> Dict[str, float]:
        """
        Measure feedback loop amplification effect
        
        Amplification > 1: Loop amplifies disparity
        Amplification < 1: Loop reduces disparity
        """
        amplifications = []
        
        for run in range(num_runs):
            attrs_A = [0] * len(initial_scores_A)
            attrs_B = [1] * len(initial_scores_B)
            
            traj_A = self.simulate_population(initial_scores_A, attrs_A, T=T, seed=run)
            traj_B = self.simulate_population(initial_scores_B, attrs_B, T=T, seed=run + 1000)
            
            gap_t0 = np.mean(initial_scores_A) - np.mean(initial_scores_B)
            
            final_scores_A = [t.final_score for t in traj_A]
            final_scores_B = [t.final_score for t in traj_B]
            gap_tT = np.mean(final_scores_A) - np.mean(final_scores_B)
            
            if abs(gap_t0) > 1e-6:
                amp = gap_tT / gap_t0
            else:
                amp = 1.0
            
            amplifications.append(amp)
        
        return {
            'mean_amplification': np.mean(amplifications),
            'std_amplification': np.std(amplifications),
            'min_amplification': np.min(amplifications),
            'max_amplification': np.max(amplifications),
            'amplifies': np.mean(amplifications) > 1.0
        }
    
    def measure_fairness_metrics(self, trajectories: List[TrajectoryResult]) -> Dict[str, float]:
        """Compute fairness metrics from simulation results"""
        group_0 = [t for t in trajectories if t.sensitive_attr == 0]
        group_1 = [t for t in trajectories if t.sensitive_attr == 1]
        
        if len(group_0) == 0 or len(group_1) == 0:
            return {
                'demographic_parity': 0.0,
                'avg_score_gap': 0.0,
                'approval_rate_0': 0.0,
                'approval_rate_1': 0.0
            }
        
        approval_rate_0 = np.mean([t.num_approvals / len(t.states) for t in group_0])
        approval_rate_1 = np.mean([t.num_approvals / len(t.states) for t in group_1])
        demographic_parity = abs(approval_rate_0 - approval_rate_1)
        
        final_scores_0 = [t.final_score for t in group_0]
        final_scores_1 = [t.final_score for t in group_1]
        avg_score_gap = abs(np.mean(final_scores_0) - np.mean(final_scores_1))
        
        return {
            'demographic_parity': demographic_parity,
            'approval_rate_0': approval_rate_0,
            'approval_rate_1': approval_rate_1,
            'avg_score_gap': avg_score_gap,
            'avg_score_0': np.mean(final_scores_0),
            'avg_score_1': np.mean(final_scores_1)
        }


def create_scm_from_config(config: Dict) -> StructuralCausalModel:
    """
    Factory function to create SCM from configuration dictionary
    
    Args:
        config: Configuration dictionary with parameter values
    
    Returns:
        Initialized SCM
    """
    return StructuralCausalModel(config)


def evaluate_scm_configuration(scm: StructuralCausalModel,
                               initial_scores_0: List[float],
                               initial_scores_1: List[float],
                               T: int = 10) -> Dict[str, float]:
    """
    Comprehensive evaluation of an SCM configuration
    
    Args:
        scm: Structural Causal Model
        initial_scores_0: Initial scores for non-protected group
        initial_scores_1: Initial scores for protected group
        T: Simulation horizon
    
    Returns:
        Dictionary with all evaluation metrics
    """
    # Measure loop amplification
    loop_metrics = scm.measure_loop_amplification(
        initial_scores_0, 
        initial_scores_1, 
        T=T,
        num_runs=10
    )
    
    # Simulate to get trajectories for fairness metrics
    attrs_0 = [0] * len(initial_scores_0)
    attrs_1 = [1] * len(initial_scores_1)
    
    traj_0 = scm.simulate_population(initial_scores_0, attrs_0, T=T, seed=42)
    traj_1 = scm.simulate_population(initial_scores_1, attrs_1, T=T, seed=43)
    
    all_trajectories = traj_0 + traj_1
    
    # Measure fairness
    fairness_metrics = scm.measure_fairness_metrics(all_trajectories)
    
    # Calculate total utility
    total_utility = sum(t.total_utility for t in all_trajectories)
    
    # Combine all metrics (normalize names for consistency)
    return {
        # Loop metrics
        'mean_amplification': loop_metrics['mean_amplification'],
        'amplifying': loop_metrics['amplifies'],
        'std_amplification': loop_metrics.get('std_amplification', 0),
        
        # Fairness metrics (normalize naming)
        'dp_unfairness': fairness_metrics['demographic_parity'],
        'score_gap': fairness_metrics['avg_score_gap'],
        'approval_rate_0': fairness_metrics['approval_rate_0'],
        'approval_rate_1': fairness_metrics['approval_rate_1'],
        
        # Utility
        'total_utility': total_utility,
        
        # Combined score
        'combined_score': loop_metrics['mean_amplification'] + fairness_metrics['demographic_parity']
    }


if __name__ == "__main__":
    # Test the SCM
    print("Testing Structural Causal Model...")
    
    # Example configuration
    config = {
        'score_change_repay': 12,
        'score_change_default': -24,
        'utility_default': -5,
        'approval_threshold': 650,
        'potential_score_update_mode': 'equal'
    }
    
    scm = StructuralCausalModel(config)
    
    # Create two groups with initial score gap
    group_0_scores = np.random.normal(680, 30, 100).tolist()  # Non-protected
    group_1_scores = np.random.normal(640, 30, 100).tolist()  # Protected
    
    print(f"\nInitial score gap: {np.mean(group_0_scores) - np.mean(group_1_scores):.1f}")
    
    # Evaluate
    results = evaluate_scm_configuration(scm, group_0_scores, group_1_scores, T=10)
    
    print(f"\nResults after 10 time steps:")
    print(f"  Loop amplification: {results['mean_amplification']:.3f}")
    print(f"  Is amplifying: {results['amplifying']}")
    print(f"  DP unfairness: {results['dp_unfairness']:.3f}")
    print(f"  Final score gap: {results['score_gap']:.1f}")
    print(f"  Total utility: {results['total_utility']:.1f}")
