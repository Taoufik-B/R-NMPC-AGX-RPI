#!/usr/bin/env python
"""
Generate MDPI-quality RMSE comparison figures for manuscript.

Improvements over notebook version:
- Multi-panel layout with (a), (b), (c) labels
- MDPI-compliant fonts, DPI, and styling
- Professional color scheme with high contrast
- Consistent axis labels and legends
- Vector PDF output for publication

Usage:
    python scripts/generate_rmse_comparison.py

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
MDPI_LEGEND_SIZE = 9
MDPI_LINE_WIDTH = 1.8
MDPI_MARKER_SIZE = 4

# Configure matplotlib for MDPI
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
mpl.rcParams['font.size'] = MDPI_FONT_SIZE
mpl.rcParams['axes.labelsize'] = MDPI_LABEL_SIZE
mpl.rcParams['xtick.labelsize'] = MDPI_LABEL_SIZE - 1
mpl.rcParams['ytick.labelsize'] = MDPI_LABEL_SIZE - 1
mpl.rcParams['legend.fontsize'] = MDPI_LEGEND_SIZE
mpl.rcParams['lines.linewidth'] = MDPI_LINE_WIDTH
mpl.rcParams['lines.markersize'] = MDPI_MARKER_SIZE
mpl.rcParams['pdf.fonttype'] = 42  # TrueType fonts for PDF
mpl.rcParams['ps.fonttype'] = 42
mpl.rcParams['axes.grid'] = True
mpl.rcParams['grid.alpha'] = 0.3
mpl.rcParams['grid.linestyle'] = '--'


def generate_rmse_comparison_figure(scenarios, platforms=['rpi', 'xavier'], output_dir='figures'):
    """
    Generate RMSE comparison figure with (a), (b), (c) panels for each scenario.

    Args:
        scenarios: List of scenario names
        platforms: List of platforms to compare
        output_dir: Output directory for figures
    """
    logger.info("Generating RMSE comparison figures...")

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Colors for platforms
    platform_colors = {
        'rpi': '#2E86AB',      # Blue
        'xavier': '#A23B72'    # Purple
    }

    platform_labels = {
        'rpi': 'Raspberry Pi 5',
        'xavier': 'Jetson AGX Xavier'
    }

    for scenario in scenarios:
        logger.info(f"  Processing scenario: {scenario}")

        # Create figure with single subplot (will be labeled as panel in multi-scenario figure)
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))

        # Load data for each platform
        for platform in platforms:
            label = f"{scenario}_{platform}_simulation"

            try:
                # Load history
                config = Config(f'config/sc_carla_town_03#/{scenario}.yaml')
                N = config.data['NMPC.internals']['N']
                nstates = config.data['NMPC.internals']['nstates']
                ncontrols = config.data['NMPC.internals']['ncontrols']

                history = History(N, nstates, ncontrols)
                history.load(scenario, label=label)

                # Extract states and references
                x = history.x[:, 0, :]  # Actual states
                p_x = history.p_x[:, 1, :]  # Reference trajectory

                # Compute errors
                lateral_error = np.abs(x[0, :] - p_x[0, :])
                longitudinal_error = np.abs(x[1, :] - p_x[1, :])
                heading_error = np.abs(x[2, :] - p_x[2, :])

                # Distance traveled
                distance = np.cumsum(np.sqrt(np.diff(x[0, :])**2 + np.diff(x[1, :])**2))
                distance = np.insert(distance, 0, 0)

                # Plot with platform-specific color
                color = platform_colors[platform]
                label_text = platform_labels[platform]

                ax.plot(distance, lateral_error, color=color, linewidth=MDPI_LINE_WIDTH,
                       label=f'{label_text} - Lateral', alpha=0.8)
                ax.plot(distance, longitudinal_error, color=color, linewidth=MDPI_LINE_WIDTH,
                       linestyle='--', label=f'{label_text} - Longitudinal', alpha=0.8)

                # Compute RMSE
                lateral_rmse = np.sqrt(np.mean(lateral_error**2))
                long_rmse = np.sqrt(np.mean(longitudinal_error**2))

                logger.info(f"    {platform}: Lateral RMSE = {lateral_rmse:.3f} m, Longitudinal RMSE = {long_rmse:.3f} m")

            except Exception as e:
                logger.warning(f"    Could not load data for {platform}: {e}")
                continue

        # Format axes
        ax.set_xlabel('Distance Traveled (m)', fontsize=MDPI_LABEL_SIZE, fontweight='bold')
        ax.set_ylabel('Tracking Error (m)', fontsize=MDPI_LABEL_SIZE, fontweight='bold')

        # Title with scenario name
        scenario_name = scenario.replace('sc_carla_town_03_', '').replace('_0#010_10', '').replace('_r#010_10', '').title()
        ax.set_title(f'RMSE Tracking Performance - {scenario_name}',
                    fontsize=MDPI_FONT_SIZE + 1, fontweight='bold', pad=10)

        # Legend
        ax.legend(loc='upper right', frameon=True, fancybox=False, shadow=False,
                 framealpha=0.95, edgecolor='black')

        # Grid
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

        # Tight layout
        plt.tight_layout()

        # Save
        output_filename = f'fig_02_{scenario}_rmse_comparison'
        plt.savefig(output_path / f'{output_filename}.pdf', dpi=MDPI_DPI, bbox_inches='tight')
        plt.savefig(output_path / f'{output_filename}.png', dpi=MDPI_DPI, bbox_inches='tight')
        plt.close()

        logger.info(f"    [OK] Saved: {output_filename}.pdf")


def generate_combined_rmse_figure(scenarios, platforms=['rpi', 'xavier'], output_dir='figures'):
    """
    Generate combined RMSE figure with (a), (b), (c) panels.

    Args:
        scenarios: List of 3 scenario names
        platforms: List of platforms
        output_dir: Output directory
    """
    logger.info("\nGenerating combined RMSE comparison figure...")

    if len(scenarios) != 3:
        logger.warning("Combined figure requires exactly 3 scenarios. Skipping.")
        return

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Create figure with 3 panels
    fig, axes = plt.subplots(3, 1, figsize=(12, 14))

    panel_labels = ['(a)', '(b)', '(c)']
    platform_colors = {'rpi': '#2E86AB', 'xavier': '#A23B72'}
    platform_labels = {'rpi': 'RPi5', 'xavier': 'Xavier AGX'}

    for idx, (scenario, ax) in enumerate(zip(scenarios, axes)):
        logger.info(f"  Panel {panel_labels[idx]}: {scenario}")

        # Add panel label
        ax.text(-0.08, 1.05, panel_labels[idx], transform=ax.transAxes,
               fontsize=MDPI_LABEL_SIZE + 2, fontweight='bold')

        # Plot data for each platform
        for platform in platforms:
            label = f"{scenario}_{platform}_simulation"

            try:
                config = Config(f'config/sc_carla_town_03#/{scenario}.yaml')
                N = config.data['NMPC.internals']['N']
                nstates = config.data['NMPC.internals']['nstates']
                ncontrols = config.data['NMPC.internals']['ncontrols']

                history = History(N, nstates, ncontrols)
                history.load(scenario, label=label)

                x = history.x[:, 0, :]
                p_x = history.p_x[:, 1, :]

                lateral_error = np.abs(x[0, :] - p_x[0, :])
                distance = np.cumsum(np.sqrt(np.diff(x[0, :])**2 + np.diff(x[1, :])**2))
                distance = np.insert(distance, 0, 0)

                color = platform_colors[platform]
                ax.plot(distance, lateral_error, color=color, linewidth=MDPI_LINE_WIDTH,
                       label=platform_labels[platform], alpha=0.85)

            except Exception as e:
                logger.warning(f"    Could not load {platform}: {e}")

        # Format
        scenario_name = scenario.replace('sc_carla_town_03_', '').replace('_0#010_10', '').replace('_r#010_10', '').title()
        ax.set_title(scenario_name, fontsize=MDPI_LABEL_SIZE + 1, fontweight='bold', pad=8)
        ax.set_ylabel('Lateral Error (m)', fontsize=MDPI_LABEL_SIZE)
        ax.legend(loc='upper right', frameon=True, framealpha=0.95, edgecolor='black')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

        # Only bottom panel gets x-label
        if idx == 2:
            ax.set_xlabel('Distance Traveled (m)', fontsize=MDPI_LABEL_SIZE, fontweight='bold')

    plt.tight_layout()

    # Save
    output_filename = 'fig_02_rmse_comparison_combined'
    plt.savefig(output_path / f'{output_filename}.pdf', dpi=MDPI_DPI, bbox_inches='tight')
    plt.savefig(output_path / f'{output_filename}.png', dpi=MDPI_DPI, bbox_inches='tight')
    plt.close()

    logger.info(f"  [OK] Saved: {output_filename}.pdf")


def main():
    """Main execution."""
    scenarios = [
        'sc_carla_town_03_straight_0#010_10',
        'sc_carla_town_03_roundabout_0#010_10',
        'sc_carla_town_03_intersection_r#010_10'
    ]

    platforms = ['rpi', 'xavier']
    output_dir = 'figures'

    logger.info("="*70)
    logger.info("GENERATING MDPI-QUALITY RMSE COMPARISON FIGURES")
    logger.info("="*70)

    # Generate individual figures
    generate_rmse_comparison_figure(scenarios, platforms, output_dir)

    # Generate combined figure
    generate_combined_rmse_figure(scenarios, platforms, output_dir)

    logger.info("\n" + "="*70)
    logger.info("RMSE FIGURE GENERATION COMPLETE")
    logger.info("="*70)


if __name__ == '__main__':
    main()
