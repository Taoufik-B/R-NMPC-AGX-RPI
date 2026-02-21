#!/usr/bin/env python3
"""
Regenerate All Manuscript Figures

This script recreates all figures from the manuscript with publication quality.
All figures are exported as both PDF (vector) and PNG (600 DPI raster).

Figures Generated:
- Figure 1: NMPC validation trajectories (Section 4.2)
- Figure 2: Platform comparison RMSE (Section 4.3)
- Figure 3: Solver performance (Section 4.3)
- Figure 4: Ablation study results (Section 4.4)
- Figure 5: Sensitivity analysis bubble plots (Section 4.5)
- Figure 6: Control effort distributions (Section 4.5)
- Figure 7: Pareto frontier (Section 4.5)
- Figure 8+: NEW figures from ISS studies

Usage:
    python scripts/regenerate_figures.py --output figures/ --dpi 600
    python scripts/regenerate_figures.py --figures 1,2,3 --format pdf
    python scripts/regenerate_figures.py --all

Author: Taoufik Belkebir
Date: 2025-10-29
"""

import argparse
import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.history import History
from utils.config import Config
from utils.trajectory import ReferenceTrajectory
from utils.logger import get_logger, log_section_header

logger = get_logger(__name__)
from utils.publication_plots import (
    plot_trajectory_tracking,
    plot_platform_comparison,
    plot_ablation_study,
    plot_sensitivity_analysis,
    plot_pareto_frontier,
    plot_control_effort_distributions,
    setup_figure,
    save_figure,
    COLORS
)


def figure_1_nmpc_validation(output_dir, dpi=600, scenarios=None):
    """Generate Figure 1: NMPC validation trajectories.

    Manuscript: Section 4.2, Figure 1
    Shows path tracking, velocity regulation, heading control across scenarios.
    """
    logger.info("")
    logger.info("Generating Figure 1: NMPC Validation Trajectories...")
    
    if scenarios is None:
        scenarios = [
            'sc_carla_town_03_straight_0#010_10',
            'sc_carla_town_03_roundabout_0#010_10',
        ]
    
    for scenario in scenarios:
        logger.info(f"  Processing: {scenario}")

        # Load configuration
        config_path = f'config/sc_carla_town_03#/{scenario}.yaml'
        if not os.path.exists(config_path):
            logger.warning(f"    Config not found: {config_path}")
            continue
        
        cfg = Config(config_path)
        N = cfg.data['NMPC.internals']['N']
        dT = cfg.data['NMPC.internals']['dT']
        nstates = cfg.data['NMPC.internals']['nstates']
        ncontrols = cfg.data['NMPC.internals']['ncontrols']
        
        # Load trajectory
        try:
            traj_config = cfg.data['NMPC.environment']['trajectory']
            trajectory = ReferenceTrajectory(**traj_config)
        except Exception as e:
            logger.warning(f"    Could not load trajectory: {e}")
            continue
        
        # Load history
        history = History(N, nstates, ncontrols)
        try:
            history.load(scenario)
        except Exception as e:
            logger.warning(f"    History not found: {e}")
            continue
        
        # Generate time vector
        t = np.arange(history.x.shape[2]) * dT
        
        # Generate figure
        save_path = os.path.join(output_dir, f'fig1_{scenario}')
        plot_trajectory_tracking(
            x=history.x,
            p_x=history.p_x,
            trajectory=trajectory.path,
            t=t,
            dT=dT,
            N=N,
            scenario=scenario,
            save_path=save_path
        )
        logger.info(f"    Saved: {save_path}.pdf")


def figure_2_platform_comparison(output_dir, dpi=600):
    """Generate Figure 2: Platform comparison.

    Manuscript: Section 4.3, Figure 2
    Bar chart comparing RPi5 vs Xavier AGX performance.
    """
    logger.info("")
    logger.info("Generating Figure 2: Platform Comparison...")
    
    # Load or simulate platform data
    scenarios = ['Straight', 'Intersection', 'Roundabout']
    
    # Xavier AGX data (from Table 5)
    data_agx = {
        'Straight': {'solver_time': 60.6, 'iterations': 8.2},
        'Intersection': {'solver_time': 67.0, 'iterations': 9.2},
        'Roundabout': {'solver_time': 61.9, 'iterations': 8.4},
    }
    
    # RPi5 data (from Table 5)
    data_rpi = {
        'Straight': {'solver_time': 38.7, 'iterations': 8.2},
        'Intersection': {'solver_time': 44.4, 'iterations': 9.5},
        'Roundabout': {'solver_time': 38.8, 'iterations': 8.3},
    }
    
    save_path = os.path.join(output_dir, 'fig2_platform_comparison')
    plot_platform_comparison(
        data_agx=data_agx,
        data_rpi=data_rpi,
        scenarios=scenarios,
        metric='solver_time',
        save_path=save_path
    )
    logger.info(f"  Saved: {save_path}.pdf")


def figure_4_ablation_study(output_dir, dpi=600):
    """Generate Figure 4: Ablation study results.

    Manuscript: Section 4.4, Figure 4, Table 6
    Grouped bar chart showing component impact.
    """
    logger.info("")
    logger.info("Generating Figure 4: Ablation Study...")

    # Load ablation results
    results_path = 'results/ablation/sc_carla_town_03_roundabout_0#010_10/ablation_results.csv'

    if not os.path.exists(results_path):
        logger.warning(f"  Ablation results not found: {results_path}")
        logger.info("  Run ablation study first: python scripts/run_all_studies.py --studies ablation")
        return

    results_df = pd.read_csv(results_path)

    save_path = os.path.join(output_dir, 'fig4_ablation_study')
    plot_ablation_study(results_df, save_path=save_path)
    logger.info(f"  Saved: {save_path}.pdf")


def figure_5_sensitivity_analysis(output_dir, dpi=600):
    """Generate Figure 5: Sensitivity analysis.

    Manuscript: Section 4.5, Figure 5
    Bubble plots showing parameter effects on performance.
    """
    logger.info("")
    logger.info("Generating Figure 5: Sensitivity Analysis...")

    # Load sensitivity results
    results_path = 'results/sensitivity/sc_carla_town_03_roundabout_0#010_10/sensitivity_results.csv'

    if not os.path.exists(results_path):
        logger.warning(f"  Sensitivity results not found: {results_path}")
        logger.info("  Run sensitivity study first: python scripts/run_all_studies.py --studies sensitivity")
        return

    results_df = pd.read_csv(results_path)

    # Extract parameter scales from configurations
    # This requires parsing the configuration or storing in results
    # For now, use approximate values
    if 'N' not in results_df.columns:
        logger.warning("  Parameter columns missing in results")
        return

    save_path = os.path.join(output_dir, 'fig5_sensitivity_analysis')
    plot_sensitivity_analysis(results_df, save_path=save_path)
    logger.info(f"  Saved: {save_path}.pdf")


def figure_6_control_effort(output_dir, dpi=600):
    """Generate Figure 6: Control effort distributions.

    Manuscript: Section 4.5, Figure 6
    Violin plots of acceleration and steering efforts.
    """
    logger.info("")
    logger.info("Generating Figure 6: Control Effort Distributions...")

    # Load sensitivity results (contains control effort data)
    results_path = 'results/sensitivity/sc_carla_town_03_roundabout_0#010_10/sensitivity_results.csv'

    if not os.path.exists(results_path):
        logger.warning(f"  Results not found: {results_path}")
        return

    results_df = pd.read_csv(results_path)

    save_path = os.path.join(output_dir, 'fig6_control_effort')
    plot_control_effort_distributions(results_df, save_path=save_path)
    logger.info(f"  Saved: {save_path}.pdf")


def figure_7_pareto_frontier(output_dir, dpi=600):
    """Generate Figure 7: Pareto frontier.

    Manuscript: Section 4.5, Figure 7
    Trade-off between accuracy and computational cost.
    """
    logger.info("")
    logger.info("Generating Figure 7: Pareto Frontier...")

    # Load sensitivity results
    results_path = 'results/sensitivity/sc_carla_town_03_roundabout_0#010_10/sensitivity_results.csv'

    if not os.path.exists(results_path):
        logger.warning(f"  Results not found: {results_path}")
        return

    results_df = pd.read_csv(results_path)

    save_path = os.path.join(output_dir, 'fig7_pareto_frontier')
    plot_pareto_frontier(
        results_df,
        x_metric='mean_lateral_error',
        y_metric='mean_solver_time',
        save_path=save_path
    )
    logger.info(f"  Saved: {save_path}.pdf")


def figure_new_curvature_study(output_dir, dpi=600):
    """Generate NEW figure: Curvature study comparison.

    NEW: Hard vs soft constraint comparison
    """
    logger.info("")
    logger.info("Generating NEW Figure: Curvature Study...")

    results_path = 'results/curvature_study/curvature_study_results.csv'

    if not os.path.exists(results_path):
        logger.warning(f"  Results not found: {results_path}")
        logger.info("  Run curvature study first: python scripts/run_all_studies.py --studies curvature")
        return

    results_df = pd.read_csv(results_path)

    # Import plotting function from curvature study
    from studies.curvature_study import plot_curvature_comparison
    plot_curvature_comparison(results_df, output_dir)
    logger.info(f"  Saved: {output_dir}/curvature_comparison.pdf")


def figure_new_iss_validation(output_dir, dpi=600):
    """Generate NEW figures: ISS validation.

    NEW: Model mismatch and disturbance rejection
    """
    logger.info("")
    logger.info("Generating NEW Figures: ISS Validation...")

    # Model mismatch
    mm_results_path = 'results/model_mismatch/model_mismatch_results.csv'
    if os.path.exists(mm_results_path):
        from studies.model_mismatch_study import plot_iss_summary
        results_df = pd.read_csv(mm_results_path)
        plot_iss_summary(results_df, output_dir)
        logger.info(f"  Saved: {output_dir}/iss_summary.pdf")
    else:
        logger.warning(f"  Model mismatch results not found")

    # Disturbance rejection
    dist_results_path = 'results/disturbance_study/disturbance_study_results.csv'
    if os.path.exists(dist_results_path):
        from studies.disturbance_study import plot_disturbance_comparison
        results_df = pd.read_csv(dist_results_path)
        plot_disturbance_comparison(results_df, output_dir)
        logger.info(f"  Saved: {output_dir}/disturbance_comparison.pdf")
    else:
        logger.warning(f"  Disturbance results not found")


def regenerate_all(output_dir='figures', dpi=600, figures='all'):
    """Regenerate all manuscript figures.
    
    Args:
        output_dir: Output directory for figures
        dpi: Resolution for raster outputs
        figures: 'all' or comma-separated list of figure numbers
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    logger.info("")
    log_section_header(logger, "MANUSCRIPT FIGURE REGENERATION")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"DPI: {dpi}")
    logger.info("="*70)
    
    # Determine which figures to generate
    if figures == 'all':
        figure_list = [1, 2, 4, 5, 6, 7, 'new_curvature', 'new_iss']
    else:
        figure_list = [int(f) if f.isdigit() else f for f in figures.split(',')]
    
    # Generate figures
    if 1 in figure_list:
        figure_1_nmpc_validation(output_dir, dpi)
    
    if 2 in figure_list:
        figure_2_platform_comparison(output_dir, dpi)
    
    if 4 in figure_list:
        figure_4_ablation_study(output_dir, dpi)
    
    if 5 in figure_list:
        figure_5_sensitivity_analysis(output_dir, dpi)
    
    if 6 in figure_list:
        figure_6_control_effort(output_dir, dpi)
    
    if 7 in figure_list:
        figure_7_pareto_frontier(output_dir, dpi)
    
    if 'new_curvature' in figure_list or 'all' == figures:
        figure_new_curvature_study(output_dir, dpi)
    
    if 'new_iss' in figure_list or 'all' == figures:
        figure_new_iss_validation(output_dir, dpi)

    logger.info("")
    log_section_header(logger, "FIGURE REGENERATION COMPLETE")
    logger.info(f"  Output directory: {output_dir}")
    logger.info("")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Regenerate manuscript figures with publication quality',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Regenerate all figures
  python scripts/regenerate_figures.py --all
  
  # Specific figures
  python scripts/regenerate_figures.py --figures 1,2,4
  
  # Custom output directory and DPI
  python scripts/regenerate_figures.py --output figures/ --dpi 600
  
  # PDF only
  python scripts/regenerate_figures.py --format pdf

Figure Numbers:
  1: NMPC validation trajectories (Section 4.2)
  2: Platform comparison (Section 4.3)
  4: Ablation study (Section 4.4)
  5: Sensitivity analysis (Section 4.5)
  6: Control effort (Section 4.5)
  7: Pareto frontier (Section 4.5)
  new_curvature: Curvature study (NEW)
  new_iss: ISS validation (NEW)
        """
    )
    
    parser.add_argument('--output', default='figures',
                       help='Output directory (default: figures)')
    parser.add_argument('--dpi', type=int, default=600,
                       help='DPI for raster outputs (default: 600)')
    parser.add_argument('--figures', default='all',
                       help='Comma-separated figure list or "all" (default: all)')
    parser.add_argument('--format', default='pdf,png',
                       help='Output formats (default: pdf,png)')
    parser.add_argument('--all', action='store_true',
                       help='Regenerate all figures (equivalent to --figures all)')
    
    args = parser.parse_args()
    
    if args.all:
        args.figures = 'all'
    
    regenerate_all(
        output_dir=args.output,
        dpi=args.dpi,
        figures=args.figures
    )


if __name__ == '__main__':
    main()