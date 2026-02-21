#!/usr/bin/env python
"""
Generate MDPI-quality sensitivity analysis figures.

Creates Figures 5-7 for manuscript showing parameter sensitivity analysis
with scatter plots and Pareto frontier.

Improvements over notebook version:
- MDPI-compliant fonts and DPI (600 DPI, Arial/DejaVu Sans)
- Professional multi-panel labels (a), (b), (c), (d), (e), (f)
- High-contrast colors for publication
- Bubble size encoding for cross-parameter effects
- Pareto frontier identification and highlighting
- Consistent styling with other manuscript figures

Figures generated:
- Figure 5: Errors and Solver Time (6 panels)
- Figure 6: Control Efforts (6 panels)
- Figure 7: Pareto Front (1 panel)

Usage:
    python scripts/generate_sensitivity_figures.py

Author: Generated for MDPI submission
Date: 2025-10-31
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import cm
import re
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.logger import get_logger

logger = get_logger(__name__)

# MDPI publication standards
MDPI_DPI = 600
MDPI_FONT_SIZE = 10
MDPI_LABEL_SIZE = 10
MDPI_LEGEND_SIZE = 8
MDPI_LINE_WIDTH = 1.8

# Configure matplotlib
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
mpl.rcParams['font.size'] = MDPI_FONT_SIZE
mpl.rcParams['axes.labelsize'] = MDPI_LABEL_SIZE
mpl.rcParams['xtick.labelsize'] = MDPI_LABEL_SIZE - 1
mpl.rcParams['ytick.labelsize'] = MDPI_LABEL_SIZE - 1
mpl.rcParams['legend.fontsize'] = MDPI_LEGEND_SIZE
mpl.rcParams['lines.linewidth'] = MDPI_LINE_WIDTH
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42


def parse_np_array(s):
    """Parse numpy array string from CSV."""
    numbers = re.findall(r'np\.float64\((.*?)\)', s)
    return np.array([float(x) for x in numbers])


def load_sensitivity_data(scenario='sc_carla_town_03_roundabout_0#010_10', platform='TC'):
    """
    Load sensitivity analysis data.

    Args:
        scenario: Scenario name
        platform: Platform identifier

    Returns:
        Merged dataframe with configurations and results
    """
    results_dir = Path(f'results/sensitivity/{scenario}/{platform}')

    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    configs_path = results_dir / 'configurations.csv'
    results_path = results_dir / 'sensitivity_results.csv'

    if not configs_path.exists() or not results_path.exists():
        raise FileNotFoundError("configurations.csv or sensitivity_results.csv missing")

    # Load CSVs
    configs = pd.read_csv(configs_path)
    results = pd.read_csv(results_path)

    # Parse Q and R arrays
    configs['Q'] = configs['Q'].apply(parse_np_array)
    configs['R'] = configs['R'].apply(parse_np_array)

    # Compute mean scaling factors
    configs['Q_scale'] = configs['Q'].apply(np.mean)
    configs['R_scale'] = configs['R'].apply(np.mean)

    # Merge configurations with results
    data = pd.merge(configs, results, on='label')

    return data


def generate_errors_solver_figure(data, output_dir='figures'):
    """
    Generate Figure 5: Errors and Solver Time (6 panels).

    Args:
        data: Merged dataframe with configurations and results
        output_dir: Output directory
    """
    logger.info("\n" + "="*70)
    logger.info("GENERATING FIGURE 5: ERRORS AND SOLVER TIME")
    logger.info("="*70)

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Create figure with 2×3 grid
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    axes = axes.flatten()

    # Panel labels
    panel_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']

    # Color normalization based on mean lateral error
    norm = plt.Normalize(data['mean_lateral_error'].min(), data['mean_lateral_error'].max())
    cmap = plt.get_cmap('coolwarm')

    # Panel configurations
    panels = [
        {'ax_idx': 0, 'x': 'N', 'y': 'mean_lateral_error',
         'xlabel': 'Horizon Length N', 'ylabel': 'Mean Lateral Error [m]',
         'title': 'Mean Lateral Error vs N', 'bubble': 'R_scale'},
        {'ax_idx': 1, 'x': 'dT', 'y': 'max_lateral_error',
         'xlabel': 'Timestep dT [s]', 'ylabel': 'Max Lateral Error [m]',
         'title': 'Max Lateral Error vs dT', 'bubble': 'R_scale'},
        {'ax_idx': 2, 'x': 'Q_scale', 'y': 'mean_longitudinal_error',
         'xlabel': 'Q Scale', 'ylabel': 'Mean Longitudinal Error [m]',
         'title': 'Mean Longitudinal Error vs Q Scale', 'bubble': 'R_scale'},
        {'ax_idx': 3, 'x': 'R_scale', 'y': 'max_longitudinal_error',
         'xlabel': 'R Scale', 'ylabel': 'Max Longitudinal Error [m]',
         'title': 'Max Longitudinal Error vs R Scale', 'bubble': 'Q_scale'},
        {'ax_idx': 4, 'x': 'N', 'y': 'mean_solver_time',
         'xlabel': 'Horizon Length N', 'ylabel': 'Mean Solver Time [s]',
         'title': 'Mean Solver Time vs N', 'bubble': 'R_scale'},
        {'ax_idx': 5, 'x': 'dT', 'y': 'max_solver_time',
         'xlabel': 'Timestep dT [s]', 'ylabel': 'Max Solver Time [s]',
         'title': 'Max Solver Time vs dT', 'bubble': 'R_scale'}
    ]

    # Plot each panel
    for panel in panels:
        ax = axes[panel['ax_idx']]

        # Bubble size based on specified parameter
        bubble_scale = data[panel['bubble']]
        bubble_size = (bubble_scale - bubble_scale.min() + 1) * 25

        # Scatter plot
        sc = ax.scatter(data[panel['x']], data[panel['y']],
                       s=bubble_size, c=data['mean_lateral_error'],
                       cmap=cmap, norm=norm, alpha=0.8,
                       edgecolors='black', linewidths=0.7)

        # Formatting
        ax.set_xlabel(panel['xlabel'], fontsize=MDPI_LABEL_SIZE, fontweight='bold')
        ax.set_ylabel(panel['ylabel'], fontsize=MDPI_LABEL_SIZE, fontweight='bold')
        ax.set_title(panel['title'], fontsize=MDPI_LABEL_SIZE, fontweight='bold', pad=10)
        ax.grid(True, linestyle='--', alpha=0.3, linewidth=0.5)

        # Panel label
        ax.text(-0.12, 1.05, panel_labels[panel['ax_idx']], transform=ax.transAxes,
               fontsize=MDPI_LABEL_SIZE + 3, fontweight='bold')

        # Remove top/right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Add colorbar
    cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap),
                       ax=axes.tolist(), shrink=0.8, pad=0.02)
    cbar.set_label('Mean Lateral Error [m]', fontsize=MDPI_LABEL_SIZE, fontweight='bold')
    cbar.ax.tick_params(labelsize=MDPI_LEGEND_SIZE)

    # Overall title
    fig.suptitle('Sensitivity Analysis: Tracking Errors and Solver Performance\n' +
                '(bubble size encodes cross-parameter effects)',
                fontsize=MDPI_FONT_SIZE + 2, fontweight='bold', y=0.995)

    # Save
    output_filename = 'fig_05_sensitivity_errors'
    plt.savefig(output_path / f'{output_filename}.pdf', dpi=MDPI_DPI, bbox_inches='tight')
    plt.savefig(output_path / f'{output_filename}.png', dpi=MDPI_DPI, bbox_inches='tight')
    plt.close()

    logger.info(f"[OK] Saved: {output_filename}.pdf")


def generate_control_efforts_figure(data, output_dir='figures'):
    """
    Generate Figure 6: Control Efforts (6 panels).

    Args:
        data: Merged dataframe with configurations and results
        output_dir: Output directory
    """
    logger.info("\n" + "="*70)
    logger.info("GENERATING FIGURE 6: CONTROL EFFORTS")
    logger.info("="*70)

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Create figure with 2×3 grid
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    axes = axes.flatten()

    # Panel labels
    panel_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']

    # Color normalization based on mean lateral error
    norm = plt.Normalize(data['mean_lateral_error'].min(), data['mean_lateral_error'].max())
    cmap = plt.get_cmap('coolwarm')

    # Panel configurations
    panels = [
        {'ax_idx': 0, 'x': 'N', 'y': 'mean_yaw_error',
         'xlabel': 'Horizon Length N', 'ylabel': 'Mean Yaw Error [rad]',
         'title': 'Mean Yaw Error vs N', 'bubble': 'R_scale'},
        {'ax_idx': 1, 'x': 'dT', 'y': 'max_yaw_error',
         'xlabel': 'Timestep dT [s]', 'ylabel': 'Max Yaw Error [rad]',
         'title': 'Max Yaw Error vs dT', 'bubble': 'R_scale'},
        {'ax_idx': 2, 'x': 'Q_scale', 'y': 'mean_acc_effort',
         'xlabel': 'Q Scale', 'ylabel': 'Mean Acc Effort [m/s²]',
         'title': 'Mean Acceleration Effort vs Q Scale', 'bubble': 'R_scale'},
        {'ax_idx': 3, 'x': 'R_scale', 'y': 'max_acc_effort',
         'xlabel': 'R Scale', 'ylabel': 'Max Acc Effort [m/s²]',
         'title': 'Max Acceleration Effort vs R Scale', 'bubble': 'Q_scale'},
        {'ax_idx': 4, 'x': 'N', 'y': 'mean_steer_effort',
         'xlabel': 'Horizon Length N', 'ylabel': 'Mean Steering Effort [rad]',
         'title': 'Mean Steering Effort vs N', 'bubble': 'R_scale'},
        {'ax_idx': 5, 'x': 'dT', 'y': 'max_steer_effort',
         'xlabel': 'Timestep dT [s]', 'ylabel': 'Max Steering Effort [rad]',
         'title': 'Max Steering Effort vs dT', 'bubble': 'R_scale'}
    ]

    # Plot each panel
    for panel in panels:
        ax = axes[panel['ax_idx']]

        # Bubble size based on specified parameter
        bubble_scale = data[panel['bubble']]
        bubble_size = (bubble_scale - bubble_scale.min() + 1) * 25

        # Scatter plot
        sc = ax.scatter(data[panel['x']], data[panel['y']],
                       s=bubble_size, c=data['mean_lateral_error'],
                       cmap=cmap, norm=norm, alpha=0.8,
                       edgecolors='black', linewidths=0.7)

        # Formatting
        ax.set_xlabel(panel['xlabel'], fontsize=MDPI_LABEL_SIZE, fontweight='bold')
        ax.set_ylabel(panel['ylabel'], fontsize=MDPI_LABEL_SIZE, fontweight='bold')
        ax.set_title(panel['title'], fontsize=MDPI_LABEL_SIZE, fontweight='bold', pad=10)
        ax.grid(True, linestyle='--', alpha=0.3, linewidth=0.5)

        # Panel label
        ax.text(-0.12, 1.05, panel_labels[panel['ax_idx']], transform=ax.transAxes,
               fontsize=MDPI_LABEL_SIZE + 3, fontweight='bold')

        # Remove top/right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Add colorbar
    cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap),
                       ax=axes.tolist(), shrink=0.8, pad=0.02)
    cbar.set_label('Mean Lateral Error [m]', fontsize=MDPI_LABEL_SIZE, fontweight='bold')
    cbar.ax.tick_params(labelsize=MDPI_LEGEND_SIZE)

    # Overall title
    fig.suptitle('Sensitivity Analysis: Control Efforts\n' +
                '(bubble size encodes cross-parameter effects)',
                fontsize=MDPI_FONT_SIZE + 2, fontweight='bold', y=0.995)

    # Save
    output_filename = 'fig_06_sensitivity_controls'
    plt.savefig(output_path / f'{output_filename}.pdf', dpi=MDPI_DPI, bbox_inches='tight')
    plt.savefig(output_path / f'{output_filename}.png', dpi=MDPI_DPI, bbox_inches='tight')
    plt.close()

    logger.info(f"[OK] Saved: {output_filename}.pdf")


def is_pareto_efficient(costs):
    """
    Identify Pareto-efficient points.

    Args:
        costs: Nx2 array of costs (to be minimized)

    Returns:
        Boolean array indicating Pareto-efficient points
    """
    is_efficient = np.ones(costs.shape[0], dtype=bool)
    for i, c in enumerate(costs):
        if is_efficient[i]:
            # Remove dominated points
            is_efficient[is_efficient] = np.any(costs[is_efficient] < c, axis=1) | \
                                        np.all(costs[is_efficient] == c, axis=1)
            is_efficient[i] = True
    return is_efficient


def generate_pareto_figure(data, output_dir='figures'):
    """
    Generate Figure 7: Pareto Front (single panel).

    Args:
        data: Merged dataframe with configurations and results
        output_dir: Output directory
    """
    logger.info("\n" + "="*70)
    logger.info("GENERATING FIGURE 7: PARETO FRONT")
    logger.info("="*70)

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)

    # Color and size encoding
    norm_color = plt.Normalize(data['Q_scale'].min(), data['Q_scale'].max())
    cmap = plt.get_cmap('coolwarm')
    bubble_size = (data['R_scale'] - data['R_scale'].min() + 1) * 35

    # Determine Pareto front
    costs = data[['mean_lateral_error', 'mean_solver_time']].values
    pareto_mask = is_pareto_efficient(costs)
    pareto_data = data[pareto_mask]

    # Main scatter plot
    sc = ax.scatter(data['mean_lateral_error'], data['mean_solver_time'],
                   c=data['Q_scale'], s=bubble_size, cmap=cmap, norm=norm_color,
                   alpha=0.7, edgecolors='black', linewidths=0.7,
                   label='All Configurations')

    # Highlight Pareto optimal points
    ax.scatter(pareto_data['mean_lateral_error'], pareto_data['mean_solver_time'],
              facecolors='none', edgecolors='#00FF00', s=bubble_size[pareto_mask],
              linewidths=3, label=f'Pareto Optimal ({pareto_mask.sum()} configs)', zorder=10)

    # Formatting
    ax.set_xlabel('Mean Lateral Error [m]', fontsize=MDPI_LABEL_SIZE + 1, fontweight='bold')
    ax.set_ylabel('Mean Solver Time [s]', fontsize=MDPI_LABEL_SIZE + 1, fontweight='bold')
    ax.set_title('Pareto Front: Tracking Error vs Solver Time\n' +
                '(color encodes Q scale, size encodes R scale)',
                fontsize=MDPI_FONT_SIZE + 2, fontweight='bold', pad=15)
    ax.grid(True, linestyle='--', alpha=0.3, linewidth=0.5)

    # Colorbar
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label('Q Scale', fontsize=MDPI_LABEL_SIZE, fontweight='bold')
    cbar.ax.tick_params(labelsize=MDPI_LEGEND_SIZE)

    # Legend
    ax.legend(loc='upper right', fontsize=MDPI_LEGEND_SIZE + 1,
             frameon=True, framealpha=0.95, edgecolor='black')

    # Remove top/right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Save
    output_filename = 'fig_07_sensitivity_pareto'
    plt.savefig(output_path / f'{output_filename}.pdf', dpi=MDPI_DPI, bbox_inches='tight')
    plt.savefig(output_path / f'{output_filename}.png', dpi=MDPI_DPI, bbox_inches='tight')
    plt.close()

    logger.info(f"[OK] Saved: {output_filename}.pdf")
    logger.info(f"  Pareto optimal configurations: {pareto_mask.sum()}/{len(data)}")
    logger.info(f"  Best lateral error: {pareto_data['mean_lateral_error'].min():.4f} m")
    logger.info(f"  Best solver time: {pareto_data['mean_solver_time'].min():.4f} s")


def main():
    """Main execution."""
    scenario = 'sc_carla_town_03_roundabout_0#010_10'
    platform = 'TC'
    output_dir = 'figures'

    logger.info("\n" + "="*70)
    logger.info("SENSITIVITY ANALYSIS FIGURE GENERATION")
    logger.info("="*70)
    logger.info(f"Scenario: {scenario}")
    logger.info(f"Platform: {platform}")
    logger.info("="*70)

    try:
        # Load data
        logger.info("\nLoading sensitivity analysis data...")
        data = load_sensitivity_data(scenario, platform)
        logger.info(f"  Loaded {len(data)} configurations")

        # Generate figures
        generate_errors_solver_figure(data, output_dir)
        generate_control_efforts_figure(data, output_dir)
        generate_pareto_figure(data, output_dir)

        logger.info("\n" + "="*70)
        logger.info("SENSITIVITY ANALYSIS FIGURES COMPLETE")
        logger.info("="*70)
        logger.info("Generated:")
        logger.info("  - Figure 5: Errors and Solver Time (6 panels)")
        logger.info("  - Figure 6: Control Efforts (6 panels)")
        logger.info("  - Figure 7: Pareto Front (1 panel)")
        logger.info("="*70)

    except Exception as e:
        logger.error(f"Failed to generate sensitivity figures: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
