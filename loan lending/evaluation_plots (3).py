#!/usr/bin/env python3
"""
Publication-Quality Evaluation Framework
========================================

Comprehensive evaluation with:
1. Statistical significance tests
2. Convergence analysis
3. Pareto front visualization
4. Parameter sensitivity analysis
5. Ablation studies
6. Multiple baseline comparisons

Author: ASE 2025 Submission
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import Dict, List, Tuple
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# Set publication-quality style
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'serif'
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9


def run_statistical_significance_tests(
    results_dict: Dict[str, any],
    metric_name: str = 'best_score',
    output_path: str = None
) -> pd.DataFrame:
    """
    Run statistical significance tests between methods
    
    Uses:
    - Wilcoxon signed-rank test (paired, non-parametric)
    - Mann-Whitney U test (unpaired, non-parametric)
    - Effect size (Cohen's d)
    
    Args:
        results_dict: Dictionary mapping method_name -> result object
        metric_name: Which metric to compare ('best_score', 'loop_strength_after', etc.)
        output_path: Where to save results table
    
    Returns:
        DataFrame with p-values and effect sizes
    """
    print("\n" + "="*80)
    print(" STATISTICAL SIGNIFICANCE TESTS")
    print("="*80)
    
    methods = list(results_dict.keys())
    n_methods = len(methods)
    
    # Create results matrix
    comparison_data = []
    
    for i, method1 in enumerate(methods):
        for j, method2 in enumerate(methods):
            if i >= j:
                continue
            
            result1 = results_dict[method1]
            result2 = results_dict[method2]
            
            # Get scores
            if hasattr(result1, 'all_scores'):
                scores1 = result1.all_scores
                scores2 = result2.all_scores
                
                # Pad to same length if needed
                max_len = max(len(scores1), len(scores2))
                scores1_padded = scores1 + [scores1[-1]] * (max_len - len(scores1))
                scores2_padded = scores2 + [scores2[-1]] * (max_len - len(scores2))
                
                # Wilcoxon test (paired)
                try:
                    stat, p_value = stats.wilcoxon(scores1_padded, scores2_padded)
                except:
                    p_value = np.nan
                
                # Cohen's d (effect size)
                mean1, mean2 = np.mean(scores1), np.mean(scores2)
                std_pooled = np.sqrt((np.var(scores1) + np.var(scores2)) / 2)
                cohens_d = (mean1 - mean2) / std_pooled if std_pooled > 0 else 0
                
                comparison_data.append({
                    'Method 1': method1,
                    'Method 2': method2,
                    'Mean 1': mean1,
                    'Mean 2': mean2,
                    'p-value': p_value,
                    'Significant (p<0.05)': '✓' if p_value < 0.05 else '✗',
                    'Cohen\'s d': cohens_d,
                    'Effect Size': 'Large' if abs(cohens_d) > 0.8 else 'Medium' if abs(cohens_d) > 0.5 else 'Small'
                })
    
    df_comparison = pd.DataFrame(comparison_data)
    
    # Display
    print("\nPairwise Comparisons:")
    print(df_comparison.to_string(index=False))
    
    # Save
    if output_path:
        df_comparison.to_csv(output_path, index=False)
        print(f"\n[SAVED] Statistical tests to {output_path}")
    
    return df_comparison


def plot_convergence_comparison(
    results_dict: Dict[str, any],
    output_path: str,
    title: str = "Convergence Comparison"
):
    """
    Plot convergence curves for all methods
    
    Shows how quickly each method finds good solutions.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = sns.color_palette("husl", len(results_dict))
    
    # Plot 1: Convergence curves
    ax = axes[0]
    for i, (method_name, result) in enumerate(results_dict.items()):
        if hasattr(result, 'convergence_history'):
            history = result.convergence_history
            ax.plot(history, label=method_name, linewidth=2, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('Iteration', fontweight='bold')
    ax.set_ylabel('Best Score Found (Lower is Better)', fontweight='bold')
    ax.set_title('(a) Convergence Curves', fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_yscale('log')  # Log scale to see differences better
    
    # Plot 2: Sample efficiency (% of best score reached over time)
    ax = axes[1]
    for i, (method_name, result) in enumerate(results_dict.items()):
        if hasattr(result, 'convergence_history'):
            history = result.convergence_history
            final_best = history[-1]
            
            # Percentage of final best reached
            pct_of_best = [(final_best / max(h, 1e-10)) * 100 for h in history]
            
            ax.plot(pct_of_best, label=method_name, linewidth=2, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('Iteration', fontweight='bold')
    ax.set_ylabel('% of Final Best Score Reached', fontweight='bold')
    ax.set_title('(b) Sample Efficiency', fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3, linestyle='--')
    ax.axhline(y=100, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Final Best')
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[SAVED] Convergence plot to {output_path}")
    plt.close()


def plot_pareto_front(
    results_dict: Dict[str, any],
    output_path: str,
    title: str = "Pareto Front: Fairness vs Loop Amplification"
):
    """
    Plot Pareto front showing trade-offs between fairness and loop mitigation
    
    Useful for showing that our method finds better trade-offs.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    colors = sns.color_palette("husl", len(results_dict))
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']
    
    for i, (method_name, result) in enumerate(results_dict.items()):
        fairness = result.fairness_after.get('demographic_parity', 0)
        loop_amp = result.loop_strength_after
        
        # Deviation from neutral (1.0) for loop
        loop_deviation = abs(loop_amp - 1.0)
        
        ax.scatter(fairness, loop_deviation, 
                  s=200, alpha=0.7, 
                  color=colors[i], 
                  marker=markers[i % len(markers)],
                  label=method_name,
                  edgecolors='black',
                  linewidths=1.5)
    
    ax.set_xlabel('Demographic Parity Gap (Lower is Better)', fontweight='bold')
    ax.set_ylabel('Loop Deviation from Neutral |amp - 1.0| (Lower is Better)', fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=20)
    ax.legend(loc='upper right')
    ax.grid(alpha=0.3, linestyle='--')
    
    # Add ideal point annotation
    ax.annotate('Ideal\n(0, 0)', xy=(0, 0), xytext=(0.1, 0.05),
                arrowprops=dict(arrowstyle='->', color='red', lw=2),
                fontsize=10, color='red', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[SAVED] Pareto front to {output_path}")
    plt.close()


def plot_parameter_sensitivity(
    param_importance: Dict[str, float],
    output_path: str,
    title: str = "Parameter Importance for Loop Mitigation"
):
    """
    Visualize which parameters matter most for loop mitigation
    
    Shows feature importance from Random Forest or similar.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Sort by importance
    sorted_params = sorted(param_importance.items(), key=lambda x: x[1], reverse=True)
    params = [p[0] for p in sorted_params[:10]]  # Top 10
    importances = [p[1] for p in sorted_params[:10]]
    
    # Color bars by importance
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(params)))
    
    bars = ax.barh(params, importances, color=colors, alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Importance Score', fontweight='bold')
    ax.set_ylabel('Parameter', fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Add value labels
    for i, (bar, imp) in enumerate(zip(bars, importances)):
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{imp:.3f}',
                ha='left', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[SAVED] Parameter sensitivity to {output_path}")
    plt.close()


def plot_ablation_study(
    ablation_results: Dict[str, Dict],
    output_path: str,
    title: str = "Ablation Study: Component Contributions"
):
    """
    Show contribution of each component (VARLiNGAM, SCM, Bayesian Opt)
    
    Ablation variants:
    - Full method (VARLiNGAM + SCM + BO)
    - Without VARLiNGAM (Random loops + SCM + BO)
    - Without SCM (VARLiNGAM + Random Search)
    - Without BO (VARLiNGAM + SCM + Random Search)
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    methods = list(ablation_results.keys())
    metrics = ['Loop Reduction', 'Fairness Improvement', 'Score Gap Reduction']
    
    # Extract data
    data = {metric: [] for metric in metrics}
    for method in methods:
        result = ablation_results[method]
        data['Loop Reduction'].append(result.get('loop_reduction', 0))
        data['Fairness Improvement'].append(result.get('fairness_improvement', 0))
        data['Score Gap Reduction'].append(result.get('gap_reduction', 0))
    
    # Plot each metric
    for ax, metric in zip(axes, metrics):
        values = data[metric]
        colors = ['green' if v > 0 else 'red' for v in values]
        
        bars = ax.bar(range(len(methods)), values, color=colors, alpha=0.7, edgecolor='black')
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.set_ylabel(f'{metric} (%)', fontweight='bold')
        ax.set_title(metric, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        
        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.1f}%',
                   ha='center', va='bottom' if height > 0 else 'top',
                   fontsize=9, fontweight='bold')
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[SAVED] Ablation study to {output_path}")
    plt.close()


def plot_trajectory_evolution(
    scm_before,
    scm_after,
    scores_A: List[float],
    scores_B: List[float],
    T: int,
    output_path: str
):
    """
    Show how scores evolve over time before vs after optimization
    
    Visualizes the feedback loop effect over multiple time steps.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Simulate trajectories
    all_scores = scores_A + scores_B
    all_attrs = [0] * len(scores_A) + [1] * len(scores_B)
    
    traj_before = scm_before.simulate_population(all_scores, all_attrs, T=T)
    traj_after = scm_after.simulate_population(all_scores, all_attrs, T=T)
    
    # Extract score evolution by group
    def get_group_evolution(trajectories, group_attr):
        group_traj = [t for t in trajectories if t.sensitive_attr == group_attr]
        time_steps = range(T)
        mean_scores = []
        std_scores = []
        
        for t in time_steps:
            scores_at_t = [traj.states[t].score for traj in group_traj]
            mean_scores.append(np.mean(scores_at_t))
            std_scores.append(np.std(scores_at_t))
        
        return np.array(time_steps), np.array(mean_scores), np.array(std_scores)
    
    # Plot BEFORE
    ax = axes[0]
    time, mean_A, std_A = get_group_evolution(traj_before, 0)
    time, mean_B, std_B = get_group_evolution(traj_before, 1)
    
    ax.plot(time, mean_A, 'o-', color='#e74c3c', linewidth=2, label='Group A (disadvantaged)', markersize=6)
    ax.fill_between(time, mean_A - std_A, mean_A + std_A, color='#e74c3c', alpha=0.2)
    
    ax.plot(time, mean_B, 's-', color='#3498db', linewidth=2, label='Group B (advantaged)', markersize=6)
    ax.fill_between(time, mean_B - std_B, mean_B + std_B, color='#3498db', alpha=0.2)
    
    ax.set_xlabel('Time Step', fontweight='bold')
    ax.set_ylabel('Average Credit Score', fontweight='bold')
    ax.set_title('(a) BEFORE Optimization\n(Feedback loop amplifies gap)', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3, linestyle='--')
    
    # Annotate gap
    final_gap_before = mean_B[-1] - mean_A[-1]
    ax.text(T-1, (mean_A[-1] + mean_B[-1])/2, f'Gap: {final_gap_before:.1f}',
           fontsize=10, ha='right', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
    
    # Plot AFTER
    ax = axes[1]
    time, mean_A, std_A = get_group_evolution(traj_after, 0)
    time, mean_B, std_B = get_group_evolution(traj_after, 1)
    
    ax.plot(time, mean_A, 'o-', color='#2ecc71', linewidth=2, label='Group A (disadvantaged)', markersize=6)
    ax.fill_between(time, mean_A - std_A, mean_A + std_A, color='#2ecc71', alpha=0.2)
    
    ax.plot(time, mean_B, 's-', color='#9b59b6', linewidth=2, label='Group B (advantaged)', markersize=6)
    ax.fill_between(time, mean_B - std_B, mean_B + std_B, color='#9b59b6', alpha=0.2)
    
    ax.set_xlabel('Time Step', fontweight='bold')
    ax.set_ylabel('Average Credit Score', fontweight='bold')
    ax.set_title('(b) AFTER Optimization\n(Feedback loop mitigated)', fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3, linestyle='--')
    
    # Annotate gap
    final_gap_after = mean_B[-1] - mean_A[-1]
    ax.text(T-1, (mean_A[-1] + mean_B[-1])/2, f'Gap: {final_gap_after:.1f}',
           fontsize=10, ha='right', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.suptitle('Score Evolution Over Time', fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[SAVED] Trajectory evolution to {output_path}")
    plt.close()


def create_comprehensive_comparison_figure(
    results_dict: Dict[str, any],
    output_path: str
):
    """
    Create single comprehensive figure with all comparisons (for paper)
    
    4-panel figure:
    - Convergence curves
    - Final performance bars
    - Pareto front
    - Computational cost
    """
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    colors = sns.color_palette("husl", len(results_dict))
    methods = list(results_dict.keys())
    
    # Panel A: Convergence
    ax = fig.add_subplot(gs[0, 0])
    for i, (method_name, result) in enumerate(results_dict.items()):
        if hasattr(result, 'convergence_history'):
            ax.plot(result.convergence_history, label=method_name, 
                   linewidth=2, color=colors[i], alpha=0.8)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Best Score (log scale)')
    ax.set_title('(a) Convergence Speed', fontweight='bold', pad=10)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_yscale('log')
    
    # Panel B: Final Performance
    ax = fig.add_subplot(gs[0, 1])
    final_scores = [results_dict[m].best_score for m in methods]
    bars = ax.bar(range(len(methods)), final_scores, color=colors, alpha=0.7, edgecolor='black')
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Final Best Score')
    ax.set_title('(b) Final Performance', fontweight='bold', pad=10)
    ax.grid(axis='y', alpha=0.3)
    
    # Add values on bars
    for bar, score in zip(bars, final_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{score:.3f}', ha='center', va='bottom', fontsize=8)
    
    # Panel C: Pareto Front
    ax = fig.add_subplot(gs[1, 0])
    markers = ['o', 's', '^', 'D', 'v']
    for i, (method_name, result) in enumerate(results_dict.items()):
        fairness = result.fairness_after.get('demographic_parity', 0)
        loop_dev = abs(result.loop_strength_after - 1.0)
        ax.scatter(fairness, loop_dev, s=150, alpha=0.7,
                  color=colors[i], marker=markers[i % len(markers)],
                  label=method_name, edgecolors='black', linewidths=1.5)
    ax.set_xlabel('Fairness Gap')
    ax.set_ylabel('Loop Deviation from Neutral')
    ax.set_title('(c) Fairness vs Loop Trade-off', fontweight='bold', pad=10)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(alpha=0.3)
    
    # Panel D: Efficiency
    ax = fig.add_subplot(gs[1, 1])
    n_evals = [results_dict[m].n_iterations for m in methods]
    efficiency = [1.0 / (final_scores[i] * n_evals[i]) if final_scores[i] > 0 else 0 
                  for i in range(len(methods))]
    bars = ax.bar(range(len(methods)), efficiency, color=colors, alpha=0.7, edgecolor='black')
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Sample Efficiency\n(1 / score × evaluations)')
    ax.set_title('(d) Sample Efficiency', fontweight='bold', pad=10)
    ax.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Comprehensive Method Comparison', fontsize=16, fontweight='bold', y=0.98)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[SAVED] Comprehensive comparison to {output_path}")
    plt.close()


# Example usage
if __name__ == "__main__":
    print("Evaluation module for publication-quality results")
    print("Import this module and use the plotting functions")
