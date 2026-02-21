#!/usr/bin/env python
"""
Generate MDPI-quality ablation study figure.

Creates Figure 4 for manuscript showing performance degradation analysis
across different NMPC configurations with 2×2 panel layout.

Improvements over notebook version:
- MDPI-compliant fonts and DPI (600 DPI, Arial/DejaVu Sans)
- Professional multi-panel labels (a), (b), (c), (d)
- High-contrast colors for publication
- Dual axes showing absolute values and percentage degradation
- Clear annotations for significant degradations (≥5%)
- Consistent styling with other manuscript figures

Layout (4 panels):
(a) Lateral Tracking Error
(b) Longitudinal Tracking Error
(c) Control Effort
(d) Solver Time

Usage:
    python scripts/generate_ablation_figure.py

Author: Generated for MDPI submission
Date: 2025-10-31
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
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


def generate_ablation_figure(scenario='sc_carla_town_03_roundabout_0#010_10',
                            platform='TC',
                            output_dir='figures'):
    """
    Generate ablation study figure with 2×2 panel layout.

    Args:
        scenario: Scenario name
        platform: Platform identifier (TC = baseline)
        output_dir: Output directory
    """
    logger.info("="*70)
    logger.info("GENERATING ABLATION STUDY FIGURE")
    logger.info(f"Scenario: {scenario}")
    logger.info(f"Platform: {platform}")
    logger.info("="*70)

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Load data
    results_dir = Path(f'results/ablation/{scenario}/{platform}')

    if not results_dir.exists():
        logger.error(f"Results directory not found: {results_dir}")
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    configs_path = results_dir / 'configurations.csv'
    results_path = results_dir / 'ablation_results.csv'

    if not configs_path.exists() or not results_path.exists():
        logger.error("Required CSV files not found")
        raise FileNotFoundError("configurations.csv or ablation_results.csv missing")

    # Load CSVs
    configs = pd.read_csv(configs_path)
    results = pd.read_csv(results_path)

    # Ensure correct ordering by label
    results = results.set_index('label').loc[configs['label']].reset_index()

    # Numeric columns
    numeric_cols = [
        'mean_lateral_error', 'max_lateral_error',
        'mean_longitudinal_error', 'max_longitudinal_error',
        'mean_acc_effort', 'max_acc_effort',
        'mean_steer_effort', 'max_steer_effort',
        'mean_solver_time', 'max_solver_time'
    ]

    # Convert to numeric
    results[numeric_cols] = results[numeric_cols].apply(pd.to_numeric)

    # Compute percentage degradation relative to baseline (first config)
    baseline = results.iloc[0]
    results_pct = ((results[numeric_cols] - baseline[numeric_cols]) / baseline[numeric_cols]) * 100

    # Configuration labels
    labels = configs['label'].tolist()
    x = np.arange(len(labels))

    # MDPI-friendly colors and hatches
    colors = ['#2E86AB', '#A23B72', '#FF6B35', '#4ECDC4']
    hatches = ['/', '\\\\', 'x', '.']
    markers = ['o', 's', 'd', 'v']
    linestyles = ['-', '--', '-.', ':']
    line_colors = ['#1B4965', '#8B2C5D', '#D84315', '#00796B']

    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    # Panel labels
    panel_labels = ['(a)', '(b)', '(c)', '(d)']
    panel_titles = [
        'Lateral Tracking Error',
        'Longitudinal Tracking Error',
        'Control Effort',
        'Solver Time'
    ]

    width = 0.18  # Bar width
    threshold = 5  # Annotate if degradation ≥5%

    def annotate_bars(bars, ax, pct_values):
        """Annotate bars with percentage values if significant."""
        for bar, pct in zip(bars, pct_values):
            if abs(pct) >= threshold:
                height = bar.get_height()
                offset = 0.02 * height if height > 0 else -0.02 * abs(height)
                ax.text(bar.get_x() + bar.get_width()/2, height + offset,
                       f'{pct:+.1f}%', ha='center', va='bottom',
                       fontsize=MDPI_LEGEND_SIZE-1, color='black', fontweight='bold')

    def plot_panel(ax, ax_idx, y_cols, pct_cols, ylabel):
        """Plot one panel with bars and percentage lines."""
        # Add panel label
        ax.text(-0.10, 1.05, panel_labels[ax_idx], transform=ax.transAxes,
               fontsize=MDPI_LABEL_SIZE + 3, fontweight='bold')

        # Create twin axis for percentage
        ax2 = ax.twinx()

        # Plot bars (absolute values)
        bars = []
        for i, col in enumerate(y_cols):
            offset = -0.35 + i * width
            label = col.replace('_', ' ').replace('mean ', 'Mean ').replace('max ', 'Max ')
            bars_obj = ax.bar(x + offset, results[col], width,
                            label=label, color=colors[i % len(colors)],
                            hatch=hatches[i % len(hatches)], edgecolor='black',
                            linewidth=0.7, alpha=0.85)
            bars.append(bars_obj)
            annotate_bars(bars_obj, ax, results_pct[pct_cols[i]])

        # Plot percentage degradation lines
        for i, col in enumerate(pct_cols):
            label = col.replace('_', ' ').replace('mean ', 'Mean ').replace('max ', 'Max ') + ' (%)'
            ax2.plot(x, results_pct[col], markers[i], linestyle=linestyles[i],
                    color=line_colors[i], alpha=0.75, markersize=6,
                    linewidth=MDPI_LINE_WIDTH-0.5, label=label)

        # Formatting
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel(ylabel, fontsize=MDPI_LABEL_SIZE, fontweight='bold')
        ax2.set_ylabel('Percentage Degradation [%]', fontsize=MDPI_LABEL_SIZE,
                      fontweight='bold', color='#1B4965')
        ax.set_title(panel_titles[ax_idx], fontsize=MDPI_LABEL_SIZE + 1,
                    fontweight='bold', pad=12)

        # Grid
        ax.grid(True, linestyle='--', alpha=0.3, linewidth=0.5, axis='y')
        ax.set_axisbelow(True)

        # Legends
        ax.legend(loc='upper left', fontsize=MDPI_LEGEND_SIZE,
                 frameon=True, framealpha=0.95, edgecolor='black')
        ax2.legend(loc='upper right', fontsize=MDPI_LEGEND_SIZE,
                  frameon=True, framealpha=0.95, edgecolor='black')

        # Remove top/right spines
        ax.spines['top'].set_visible(False)
        ax2.spines['top'].set_visible(False)

        # Color the percentage axis
        ax2.tick_params(axis='y', labelcolor='#1B4965')

    # Panel (a): Lateral Error
    plot_panel(axes[0], 0,
              y_cols=['mean_lateral_error', 'max_lateral_error'],
              pct_cols=['mean_lateral_error', 'max_lateral_error'],
              ylabel='Lateral Error [m]')

    # Panel (b): Longitudinal Error
    plot_panel(axes[1], 1,
              y_cols=['mean_longitudinal_error', 'max_longitudinal_error'],
              pct_cols=['mean_longitudinal_error', 'max_longitudinal_error'],
              ylabel='Longitudinal Error [m]')

    # Panel (c): Control Effort
    plot_panel(axes[2], 2,
              y_cols=['mean_acc_effort', 'max_acc_effort',
                     'mean_steer_effort', 'max_steer_effort'],
              pct_cols=['mean_acc_effort', 'max_acc_effort',
                       'mean_steer_effort', 'max_steer_effort'],
              ylabel='Control Effort')

    # Panel (d): Solver Time
    plot_panel(axes[3], 3,
              y_cols=['mean_solver_time', 'max_solver_time'],
              pct_cols=['mean_solver_time', 'max_solver_time'],
              ylabel='Solver Time [s]')

    # Overall title
    scenario_short = scenario.replace('sc_carla_town_03_', '').replace('#010_10', '').replace('_', ' ').title()
    fig.suptitle(f'Ablation Study: Performance Degradation Analysis ({scenario_short})',
                fontsize=MDPI_FONT_SIZE + 3, fontweight='bold', y=0.995)

    plt.tight_layout(rect=[0, 0, 1, 0.99])

    # Save
    output_filename = 'fig_04_ablation_study'
    plt.savefig(output_path / f'{output_filename}.pdf', dpi=MDPI_DPI, bbox_inches='tight')
    plt.savefig(output_path / f'{output_filename}.png', dpi=MDPI_DPI, bbox_inches='tight')
    plt.close()

    logger.info(f"\n[OK] Saved: {output_filename}.pdf")
    logger.info(f"  Baseline (ablation_00):")
    logger.info(f"    Mean lateral error: {baseline['mean_lateral_error']:.3f} m")
    logger.info(f"    Mean solver time: {baseline['mean_solver_time']:.3f} s")
    logger.info(f"  Worst degradation:")
    worst_idx = results_pct['mean_lateral_error'].abs().idxmax()
    logger.info(f"    Config: {labels[worst_idx]}")
    logger.info(f"    Lateral error degradation: {results_pct.loc[worst_idx, 'mean_lateral_error']:+.1f}%")

    logger.info("="*70)
    logger.info("ABLATION STUDY FIGURE COMPLETE")
    logger.info("="*70)


def main():
    """Main execution."""
    scenario = 'sc_carla_town_03_roundabout_0#010_10'
    platform = 'TC'
    output_dir = 'figures'

    try:
        generate_ablation_figure(scenario, platform, output_dir)
    except Exception as e:
        logger.error(f"Failed to generate ablation figure: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
