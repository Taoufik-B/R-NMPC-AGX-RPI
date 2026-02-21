#!/usr/bin/env python
"""
Generate MDPI-quality solver performance figures (6-panel layout).

Creates Figure 3 for manuscript showing iteration count and execution time
across 3 scenarios (intersection, roundabout, straight) comparing RPi5 vs Xavier AGX.

Layout:
(a) Intersection - Iterations    (b) Intersection - Execution Time
(c) Roundabout - Iterations      (d) Roundabout - Execution Time
(e) Straight - Iterations        (f) Straight - Execution Time

Improvements:
- Professional 6-panel layout with clear (a)-(f) labels
- High-contrast colors for platform comparison
- MDPI-compliant fonts and DPI
- Consistent axis ranges for comparison
- Grid and proper legends

Usage:
    python scripts/generate_solver_performance.py

Author: Generated for MDPI submission
Date: 2025-10-31
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.config import Config
from utils.history import History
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


def generate_solver_performance_6panel(scenarios, platforms=['rpi', 'xavier'], output_dir='figures'):
    """
    Generate 6-panel solver performance figure.

    Args:
        scenarios: List of 3 scenario names [intersection, roundabout, straight]
        platforms: List of platforms to compare
        output_dir: Output directory
    """
    logger.info("="*70)
    logger.info("GENERATING 6-PANEL SOLVER PERFORMANCE FIGURE")
    logger.info("="*70)

    if len(scenarios) != 3:
        logger.error("Exactly 3 scenarios required for 6-panel layout")
        return

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Create figure with 3x2 layout
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))

    # Panel labels
    panel_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']

    # Scenario labels (short form)
    scenario_labels = {
        'intersection': 'Intersection',
        'roundabout': 'Roundabout',
        'straight': 'Straight'
    }

    # Platform styling
    platform_colors = {
        'rpi': '#2E86AB',      # Blue
        'xavier': '#A23B72'    # Purple
    }

    platform_labels = {
        'rpi': 'RPi5',
        'xavier': 'Xavier AGX'
    }

    platform_markers = {
        'rpi': 'o',
        'xavier': 's'
    }

    # Process each scenario (row)
    for row_idx, scenario in enumerate(scenarios):
        logger.info(f"\nProcessing scenario: {scenario}")

        # Extract scenario short name
        scenario_short = scenario.replace('sc_carla_town_03_', '').replace('_0#010_10', '').replace('_r#010_10', '').replace('_', ' ')
        scenario_key = 'intersection' if 'intersection' in scenario else ('roundabout' if 'roundabout' in scenario else 'straight')

        # Axes for this row
        ax_iter = axes[row_idx, 0]   # Iteration count
        ax_et = axes[row_idx, 1]     # Execution time

        # Add panel labels
        panel_iter = panel_labels[row_idx * 2]
        panel_et = panel_labels[row_idx * 2 + 1]

        ax_iter.text(-0.12, 1.08, panel_iter, transform=ax_iter.transAxes,
                    fontsize=MDPI_LABEL_SIZE + 3, fontweight='bold')
        ax_et.text(-0.12, 1.08, panel_et, transform=ax_et.transAxes,
                  fontsize=MDPI_LABEL_SIZE + 3, fontweight='bold')

        # Load and plot data for each platform
        for platform in platforms:
            label = f"{scenario}_{platform}_simulation"
            color = platform_colors[platform]
            marker = platform_markers[platform]
            plat_label = platform_labels[platform]

            try:
                # Load history
                config = Config(f'config/sc_carla_town_03#/{scenario}.yaml')
                N = config.data['NMPC.internals']['N']
                nstates = config.data['NMPC.internals']['nstates']
                ncontrols = config.data['NMPC.internals']['ncontrols']

                history = History(N, nstates, ncontrols)
                history.load(scenario, label=label)

                # Extract performance metrics
                iterations = history.performance[0, 0, :]  # Iteration count
                exec_time = history.performance[1, 0, :] * 1000  # Convert to ms

                # Extract distance
                x = history.x[:, 0, :]
                distance = np.cumsum(np.sqrt(np.diff(x[0, :])**2 + np.diff(x[1, :])**2))
                distance = np.insert(distance, 0, 0)

                # Plot iterations
                ax_iter.plot(distance, iterations, color=color, marker=marker,
                           markevery=max(1, len(distance)//20), markersize=5,
                           linewidth=MDPI_LINE_WIDTH, label=plat_label, alpha=0.85)

                # Plot execution time
                ax_et.plot(distance, exec_time, color=color, marker=marker,
                         markevery=max(1, len(distance)//20), markersize=5,
                         linewidth=MDPI_LINE_WIDTH, label=plat_label, alpha=0.85)

                # Log statistics
                mean_iter = np.mean(iterations)
                mean_et = np.mean(exec_time)
                logger.info(f"  {platform}: Iterations = {mean_iter:.1f} ± {np.std(iterations):.1f}, "
                          f"Exec Time = {mean_et:.2f} ± {np.std(exec_time):.2f} ms")

            except Exception as e:
                logger.warning(f"  Could not load {platform}: {e}")
                continue

        # Format iteration axis
        ax_iter.set_ylabel('Iteration Count', fontsize=MDPI_LABEL_SIZE)
        ax_iter.set_title(f'{scenario_labels[scenario_key]} - Iterations',
                         fontsize=MDPI_LABEL_SIZE, fontweight='bold', pad=8)
        ax_iter.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax_iter.legend(loc='best', frameon=True, framealpha=0.95, edgecolor='black')

        # Format execution time axis
        ax_et.set_ylabel('Execution Time (ms)', fontsize=MDPI_LABEL_SIZE)
        ax_et.set_title(f'{scenario_labels[scenario_key]} - Execution Time',
                       fontsize=MDPI_LABEL_SIZE, fontweight='bold', pad=8)
        ax_et.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax_et.legend(loc='best', frameon=True, framealpha=0.95, edgecolor='black')

        # Only bottom row gets x-labels
        if row_idx == 2:
            ax_iter.set_xlabel('Distance Traveled (m)', fontsize=MDPI_LABEL_SIZE, fontweight='bold')
            ax_et.set_xlabel('Distance Traveled (m)', fontsize=MDPI_LABEL_SIZE, fontweight='bold')
        else:
            ax_iter.set_xlabel('')
            ax_et.set_xlabel('')

    # Overall title
    fig.suptitle('Solver Performance Comparison: RPi5 vs Xavier AGX',
                fontsize=MDPI_FONT_SIZE + 2, fontweight='bold', y=0.995)

    plt.tight_layout(rect=[0, 0, 1, 0.99])

    # Save
    output_filename = 'fig_03_solver_performance_6panel'
    plt.savefig(output_path / f'{output_filename}.pdf', dpi=MDPI_DPI, bbox_inches='tight')
    plt.savefig(output_path / f'{output_filename}.png', dpi=MDPI_DPI, bbox_inches='tight')
    plt.close()

    logger.info(f"\n[OK] Saved: {output_filename}.pdf")
    logger.info("="*70)
    logger.info("6-PANEL SOLVER PERFORMANCE FIGURE COMPLETE")
    logger.info("="*70)


def main():
    """Main execution."""
    # Scenarios in order: intersection, roundabout, straight
    scenarios = [
        'sc_carla_town_03_intersection_r#010_10',
        'sc_carla_town_03_roundabout_0#010_10',
        'sc_carla_town_03_straight_0#010_10'
    ]

    platforms = ['rpi', 'xavier']
    output_dir = 'figures'

    generate_solver_performance_6panel(scenarios, platforms, output_dir)


if __name__ == '__main__':
    main()
