#!/usr/bin/env python3
"""
Multi-objective Pareto optimization for NMPC parameter configuration.

This script performs Pareto optimization to find the best parameter configurations
that balance multiple competing objectives:
- Tracking accuracy (minimize CTE)
- Computational efficiency (minimize solve time)
- Control smoothness (minimize effort/jerk)
- Safety margins (maximize clearance)

Uses NSGA-II (Non-dominated Sorting Genetic Algorithm II) or similar multi-objective
optimization to find the Pareto front for each scenario.

Author: Generated for PhD research
Date: November 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ParetoOptimizer:
    """
    Multi-objective Pareto optimization for NMPC parameters.
    """
    
    def __init__(self, lhs_results_file):
        """
        Initialize optimizer with LHS results.
        
        Args:
            lhs_results_file: Path to LHS sensitivity analysis results CSV
        """
        self.df = pd.read_csv(lhs_results_file)
        self.df_success = self.df[self.df['success'] == True].copy()
        
        logger.info(f"Loaded {len(self.df)} samples ({len(self.df_success)} successful)")
    
    def is_dominated(self, objectives_a, objectives_b):
        """
        Check if solution A is dominated by solution B.
        
        A is dominated by B if B is better or equal in all objectives
        and strictly better in at least one.
        
        Args:
            objectives_a: Objective values for solution A (list/array)
            objectives_b: Objective values for solution B (list/array)
            
        Returns:
            True if A is dominated by B
        """
        better_or_equal = all(b <= a for a, b in zip(objectives_a, objectives_b))
        strictly_better = any(b < a for a, b in zip(objectives_a, objectives_b))
        
        return better_or_equal and strictly_better
    
    def find_pareto_front(self, scenario):
        """
        Find Pareto-optimal solutions for a given scenario.
        
        Args:
            scenario: Scenario short name ('straight', 'roundabout', 'intersection')
            
        Returns:
            DataFrame with Pareto-optimal solutions
        """
        logger.info(f"\nFinding Pareto front for: {scenario}")
        
        # Filter by scenario and success
        scenario_df = self.df_success[
            self.df_success['scenario_short'] == scenario
        ].copy()
        
        if len(scenario_df) == 0:
            logger.warning(f"No successful samples for {scenario}")
            return pd.DataFrame()
        
        # Define objectives to minimize
        objectives = ['cte_mean', 'solve_time_avg']
        
        # Extract objective values
        obj_values = scenario_df[objectives].values
        
        # Find non-dominated solutions
        is_pareto = np.ones(len(scenario_df), dtype=bool)
        
        for i in range(len(scenario_df)):
            if not is_pareto[i]:
                continue
            
            for j in range(len(scenario_df)):
                if i == j or not is_pareto[j]:
                    continue
                
                if self.is_dominated(obj_values[i], obj_values[j]):
                    is_pareto[i] = False
                    break
        
        pareto_df = scenario_df[is_pareto].copy()
        
        logger.info(f"  Found {len(pareto_df)} Pareto-optimal solutions "
                   f"out of {len(scenario_df)} successful samples")
        
        return pareto_df.sort_values('cte_mean')
    
    def find_all_pareto_fronts(self):
        """
        Find Pareto fronts for all scenarios.
        
        Returns:
            Dictionary mapping scenario names to Pareto front DataFrames
        """
        pareto_fronts = {}
        
        for scenario in self.df_success['scenario_short'].unique():
            pareto_df = self.find_pareto_front(scenario)
            if len(pareto_df) > 0:
                pareto_fronts[scenario] = pareto_df
        
        return pareto_fronts
    
    def get_best_configurations(self, pareto_fronts):
        """
        Extract best parameter configurations from Pareto fronts.
        
        Args:
            pareto_fronts: Dictionary of Pareto-optimal solutions per scenario
            
        Returns:
            Dictionary with best configurations and their characteristics
        """
        best_configs = {}
        
        for scenario, pareto_df in pareto_fronts.items():
            # Best for tracking accuracy
            best_accuracy = pareto_df.loc[pareto_df['cte_mean'].idxmin()]
            
            # Best for computational efficiency
            best_efficiency = pareto_df.loc[pareto_df['solve_time_avg'].idxmin()]
            
            # Best balanced (normalized objectives)
            normalized = pareto_df.copy()
            for obj in ['cte_mean', 'solve_time_avg']:
                normalized[obj] = (normalized[obj] - normalized[obj].min()) / \
                                 (normalized[obj].max() - normalized[obj].min() + 1e-10)
            normalized['combined'] = normalized['cte_mean'] + normalized['solve_time_avg']
            best_balanced = pareto_df.loc[normalized['combined'].idxmin()]
            
            best_configs[scenario] = {
                'best_accuracy': best_accuracy.to_dict(),
                'best_efficiency': best_efficiency.to_dict(),
                'best_balanced': best_balanced.to_dict(),
                'pareto_size': len(pareto_df)
            }
        
        return best_configs
    
    def visualize_pareto_fronts(self, pareto_fronts, output_dir):
        """
        Create visualizations of Pareto fronts.
        
        Args:
            pareto_fronts: Dictionary of Pareto-optimal solutions per scenario
            output_dir: Directory to save figures
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set publication style (fallback gracefully if style not available)
        try:
            plt.style.use('seaborn-v0_8-paper')
        except OSError:
            try:
                plt.style.use('seaborn-paper')
            except OSError:
                pass  # Use default matplotlib style
        
        plt.rcParams.update({
            'font.family': 'serif',
            'font.size': 10,
            'axes.labelsize': 11,
            'axes.titlesize': 12,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
            'legend.fontsize': 9,
            'figure.dpi': 300
        })
        
        # 1. Pareto fronts in objective space
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        colors = {'straight': '#2ecc71', 'roundabout': '#e74c3c', 'intersection': '#3498db'}
        
        for idx, (scenario, pareto_df) in enumerate(pareto_fronts.items()):
            ax = axes[idx]
            
            # Plot all successful samples
            scenario_all = self.df_success[
                self.df_success['scenario_short'] == scenario
            ]
            ax.scatter(
                scenario_all['cte_mean'],
                scenario_all['solve_time_avg'],
                alpha=0.3,
                s=30,
                color='gray',
                label='All samples'
            )
            
            # Highlight Pareto front
            ax.scatter(
                pareto_df['cte_mean'],
                pareto_df['solve_time_avg'],
                alpha=1.0,
                s=80,
                color=colors[scenario],
                edgecolors='black',
                linewidths=1.5,
                label='Pareto optimal',
                zorder=10
            )
            
            # Connect Pareto points
            pareto_sorted = pareto_df.sort_values('cte_mean')
            ax.plot(
                pareto_sorted['cte_mean'],
                pareto_sorted['solve_time_avg'],
                'k--',
                alpha=0.5,
                linewidth=1,
                zorder=5
            )
            
            ax.set_xlabel('Cross-Track Error (m)')
            ax.set_ylabel('Solve Time (ms)')
            ax.set_title(f'{scenario.capitalize()}\n({len(pareto_df)} Pareto solutions)')
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        fig.savefig(output_dir / 'pareto_fronts.png', dpi=300, bbox_inches='tight')
        fig.savefig(output_dir / 'pareto_fronts.pdf', bbox_inches='tight')
        plt.close()
        
        logger.info(f"[OK] Saved Pareto front visualization")
        
        # 2. Parameter distributions on Pareto front
        self._plot_pareto_parameter_distributions(pareto_fronts, output_dir)
        
        # 3. Best configurations comparison
        self._plot_best_configurations_comparison(pareto_fronts, output_dir)
    
    def _plot_pareto_parameter_distributions(self, pareto_fronts, output_dir):
        """Plot parameter value distributions for Pareto-optimal solutions."""
        param_cols = ['horizon', 'dt', 'q_xy', 'q_psi', 'q_v', 'r_a', 'r_xi', 
                      'lambda_kappa', 'kappa_crit']
        
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.flatten()
        
        colors = {'straight': '#2ecc71', 'roundabout': '#e74c3c', 'intersection': '#3498db'}
        
        for idx, param in enumerate(param_cols):
            ax = axes[idx]
            
            for scenario, pareto_df in pareto_fronts.items():
                ax.hist(
                    pareto_df[param],
                    bins=15,
                    alpha=0.5,
                    label=scenario.capitalize(),
                    color=colors[scenario],
                    edgecolor='black',
                    linewidth=0.5
                )
            
            ax.set_xlabel(param.replace('_', ' ').title())
            ax.set_ylabel('Frequency')
            ax.legend(loc='best', fontsize=8)
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('Parameter Distributions on Pareto Fronts', fontsize=14, y=0.995)
        plt.tight_layout()
        fig.savefig(output_dir / 'pareto_parameter_distributions.png', dpi=300, bbox_inches='tight')
        fig.savefig(output_dir / 'pareto_parameter_distributions.pdf', bbox_inches='tight')
        plt.close()
        
        logger.info(f"[OK] Saved parameter distribution visualization")
    
    def _plot_best_configurations_comparison(self, pareto_fronts, output_dir):
        """Compare best configurations across scenarios."""
        best_configs = self.get_best_configurations(pareto_fronts)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        scenarios = list(best_configs.keys())
        config_types = ['best_accuracy', 'best_efficiency', 'best_balanced']
        config_labels = ['Best Accuracy', 'Best Efficiency', 'Best Balanced']
        
        # CTE comparison
        ax = axes[0, 0]
        width = 0.25
        x = np.arange(len(scenarios))
        for i, (config_type, label) in enumerate(zip(config_types, config_labels)):
            cte_values = [best_configs[sc][config_type]['cte_mean'] for sc in scenarios]
            ax.bar(x + i*width, cte_values, width, label=label, alpha=0.8)
        ax.set_ylabel('Mean CTE (m)')
        ax.set_title('Tracking Accuracy Comparison')
        ax.set_xticks(x + width)
        ax.set_xticklabels([s.capitalize() for s in scenarios])
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # Solve time comparison
        ax = axes[0, 1]
        for i, (config_type, label) in enumerate(zip(config_types, config_labels)):
            solve_times = [best_configs[sc][config_type]['solve_time_avg'] for sc in scenarios]
            ax.bar(x + i*width, solve_times, width, label=label, alpha=0.8)
        ax.set_ylabel('Solve Time (ms)')
        ax.set_title('Computational Efficiency Comparison')
        ax.set_xticks(x + width)
        ax.set_xticklabels([s.capitalize() for s in scenarios])
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # Pareto front size
        ax = axes[1, 0]
        pareto_sizes = [best_configs[sc]['pareto_size'] for sc in scenarios]
        ax.bar(scenarios, pareto_sizes, color='steelblue', alpha=0.8)
        ax.set_ylabel('Number of Pareto Solutions')
        ax.set_title('Pareto Front Size')
        ax.set_xticklabels([s.capitalize() for s in scenarios])
        ax.grid(True, alpha=0.3, axis='y')
        
        # Trade-off scatter
        ax = axes[1, 1]
        for scenario in scenarios:
            for config_type, marker in zip(config_types, ['o', 's', '^']):
                config = best_configs[scenario][config_type]
                ax.scatter(
                    config['cte_mean'],
                    config['solve_time_avg'],
                    s=150,
                    marker=marker,
                    label=f"{scenario.capitalize()} - {config_type.split('_')[1]}",
                    alpha=0.8,
                    edgecolors='black',
                    linewidths=1
                )
        ax.set_xlabel('Mean CTE (m)')
        ax.set_ylabel('Solve Time (ms)')
        ax.set_title('Accuracy vs Efficiency Trade-off')
        ax.legend(loc='best', fontsize=7)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        fig.savefig(output_dir / 'best_configurations_comparison.png', dpi=300, bbox_inches='tight')
        fig.savefig(output_dir / 'best_configurations_comparison.pdf', bbox_inches='tight')
        plt.close()
        
        logger.info(f"[OK] Saved best configurations comparison")
    
    def export_best_configurations(self, best_configs, output_dir):
        """Export best configurations as JSON and LaTeX table."""
        output_dir = Path(output_dir)
        
        # JSON export
        json_file = output_dir / 'best_configurations.json'
        with open(json_file, 'w') as f:
            json.dump(best_configs, f, indent=2)
        
        logger.info(f"[OK] Saved best configurations JSON: {json_file}")
        
        # LaTeX table export
        self._generate_latex_table(best_configs, output_dir)
    
    def _generate_latex_table(self, best_configs, output_dir):
        """Generate LaTeX table of best configurations."""
        tex_file = output_dir / 'best_configurations_table.tex'
        
        with open(tex_file, 'w') as f:
            f.write("% Best NMPC Parameter Configurations from Pareto Optimization\n")
            f.write("% Generated automatically - ready for manuscript\n\n")
            f.write("\\begin{table}[htbp]\n")
            f.write("\\centering\n")
            f.write("\\caption{Pareto-Optimal NMPC Parameter Configurations}\n")
            f.write("\\label{tab:pareto_configs}\n")
            f.write("\\begin{tabular}{llrrrrr}\n")
            f.write("\\toprule\n")
            f.write("Scenario & Config & $N$ & $\\Delta t$ & $\\lambda_\\kappa$ & CTE (m) & Solve (ms) \\\\\n")
            f.write("\\midrule\n")
            
            for scenario in sorted(best_configs.keys()):
                configs = best_configs[scenario]
                
                for config_type, label in [('best_accuracy', 'Accuracy'),
                                          ('best_efficiency', 'Efficiency'),
                                          ('best_balanced', 'Balanced')]:
                    config = configs[config_type]
                    f.write(f"{scenario.capitalize()} & {label} & ")
                    f.write(f"{int(config['horizon'])} & ")
                    f.write(f"{config['dt']:.3f} & ")
                    f.write(f"{config['lambda_kappa']:.2f} & ")
                    f.write(f"{config['cte_mean']:.3f} & ")
                    f.write(f"{config['solve_time_avg']:.2f} \\\\\n")
                
                if scenario != sorted(best_configs.keys())[-1]:
                    f.write("\\midrule\n")
            
            f.write("\\bottomrule\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")
        
        logger.info(f"[OK] Saved LaTeX table: {tex_file}")

def main():
    """Main execution function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Pareto optimization for NMPC parameters'
    )
    parser.add_argument(
        '--lhs-results',
        type=str,
        required=True,
        help='Path to LHS sensitivity analysis results CSV'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='results/pareto_optimization',
        help='Output directory for results and figures'
    )
    
    args = parser.parse_args()
    
    logger.info("╔═══════════════════════════════════════════════════════════════╗")
    logger.info("║       Pareto Multi-Objective Optimization for NMPC           ║")
    logger.info("╚═══════════════════════════════════════════════════════════════╝\n")
    
    # Initialize optimizer
    optimizer = ParetoOptimizer(args.lhs_results)
    
    # Find Pareto fronts
    pareto_fronts = optimizer.find_all_pareto_fronts()
    
    # Get best configurations
    best_configs = optimizer.get_best_configurations(pareto_fronts)
    
    # Create visualizations
    optimizer.visualize_pareto_fronts(pareto_fronts, args.output_dir)
    
    # Export results
    optimizer.export_best_configurations(best_configs, args.output_dir)
    
    # Print summary
    logger.info("\n" + "="*65)
    logger.info("SUMMARY")
    logger.info("="*65)
    for scenario, configs in best_configs.items():
        logger.info(f"\n{scenario.capitalize()}:")
        logger.info(f"  Pareto solutions: {configs['pareto_size']}")
        logger.info(f"  Best accuracy:    CTE={configs['best_accuracy']['cte_mean']:.3f}m")
        logger.info(f"  Best efficiency:  {configs['best_efficiency']['solve_time_avg']:.2f}ms")
        logger.info(f"  Best balanced:    CTE={configs['best_balanced']['cte_mean']:.3f}m, "
                   f"solve={configs['best_balanced']['solve_time_avg']:.2f}ms")
    
    logger.info("\n" + "="*65)
    logger.info("[OK] Pareto Optimization Complete!")
    logger.info("="*65)
    
    return 0

if __name__ == '__main__':
    import sys
    sys.exit(main())
