#!/usr/bin/env python
"""
Generate MDPI-quality trajectory visualization figures.

Creates Figure 1 for manuscript showing comprehensive NMPC simulation results
with multi-panel layout including path, velocity, heading, RMSE, and performance.

Improvements over notebook version:
- MDPI-compliant fonts and DPI (600 DPI, Arial/DejaVu Sans)
- Professional multi-panel labels (a), (b), (c), (d), (e)
- High-contrast colors for publication
- Uses History class for data loading
- Consistent styling with other manuscript figures
- Grid and proper legends

Layout (5-6 panels):
(a) Path with velocity colormap
(b) Velocity vs distance (with acceleration twin axis)
(c) Heading angle vs distance (with steering twin axis)
(d) RMSE tracking errors
(e) Solver iterations
(f) Execution time (optional, if present)

Usage:
    python scripts/generate_trajectory_viz.py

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


def generate_trajectory_visualization(scenario, platform='rpi', output_dir='figures'):
    """
    Generate comprehensive trajectory visualization figure.

    Args:
        scenario: Scenario name
        platform: Platform name ('rpi' or 'xavier')
        output_dir: Output directory
    """
    logger.info("="*70)
    logger.info(f"GENERATING TRAJECTORY VISUALIZATION: {scenario}")
    logger.info(f"Platform: {platform}")
    logger.info("="*70)

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    try:
        # Load configuration
        config = Config(f'config/sc_carla_town_03#/{scenario}.yaml')
        N = config.data['NMPC.internals']['N']
        nstates = config.data['NMPC.internals']['nstates']
        ncontrols = config.data['NMPC.internals']['ncontrols']

        # Load history
        label = f"{scenario}_{platform}_simulation"
        history = History(N, nstates, ncontrols)
        history.load(scenario, label=label)

        # Extract data
        x = history.x[:, 0, :]  # States (actual)
        p_x = history.p_x  # Reference states
        u = history.u[:, 0, :]  # Control inputs
        performance = history.performance  # [iterations, exec_time]

        # Compute travelled distance
        x_v = x[0, :]
        y_v = x[1, :]
        distance = np.concatenate((np.zeros(1), np.cumsum(np.hypot(np.ediff1d(x_v), np.ediff1d(y_v)))))

        # Compute RMSE
        # Extract reference trajectory (horizon N+1)
        p_x_actual = p_x[:3, :N+1, :]
        x_extended = x[:3, :p_x_actual.shape[2]]

        # Expand x to match prediction horizon for RMSE calculation
        x_for_rmse = np.repeat(x_extended[:, np.newaxis, :], N+1, axis=1)
        rmse_X = np.sqrt(np.mean(np.square(x_for_rmse - p_x_actual), axis=1))

        # Extract performance metrics
        iterations = performance[0, 0, :]
        exec_time = performance[1, 0, :] * 1000  # Convert to ms

        # Create figure with 6-panel mosaic layout
        fig, axs = plt.subplot_mosaic([
            ["path", "path", "velocity"],
            ["path", "path", "heading"],
            ["rmse", "rmse", "perf_iter"],
            ["rmse", "rmse", "perf_et"]
        ], figsize=(16, 12), constrained_layout=True)

        # Panel labels
        panel_labels = {
            'path': '(a)',
            'velocity': '(b)',
            'heading': '(c)',
            'rmse': '(d)',
            'perf_iter': '(e)',
            'perf_et': '(f)'
        }

        # Add panel labels to each subplot
        for key, label in panel_labels.items():
            axs[key].text(-0.08, 1.05, label, transform=axs[key].transAxes,
                         fontsize=MDPI_LABEL_SIZE + 3, fontweight='bold')

        # Style all axes: remove top/right spines, enable grid
        for ax in axs.values():
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            ax.grid(True, linestyle='--', alpha=0.3, linewidth=0.5)

        # === Panel (a): Path with velocity colormap ===
        axs["path"].set_title("Vehicle Path", fontsize=MDPI_LABEL_SIZE, fontweight='bold', pad=8)
        axs["path"].set_xlabel("x position (m)", fontsize=MDPI_LABEL_SIZE)
        axs["path"].set_ylabel("y position (m)", fontsize=MDPI_LABEL_SIZE)

        # Plot vehicle path
        axs["path"].plot(x[0, :], x[1, :], 'b', alpha=0.8, linewidth=MDPI_LINE_WIDTH, label="Vehicle Path")

        # Plot reference path with velocity colormap
        sc = axs["path"].scatter(p_x[0, 1, :], p_x[1, 1, :], alpha=0.4, c=x[3, :],
                                cmap='viridis', s=10, label="Reference Path")
        cbar = fig.colorbar(sc, ax=axs["path"], label='Velocity (m/s)')
        cbar.ax.tick_params(labelsize=MDPI_LEGEND_SIZE)

        # Start and finish markers
        axs["path"].scatter(p_x[0, 0, 0], p_x[1, 0, 0], c='green', marker='o',
                          s=150, label="Start", edgecolors='black', linewidths=1.5, zorder=10)
        axs["path"].scatter(p_x[0, 1, -1], p_x[1, 1, -1], c='red', marker='s',
                          s=150, label="Finish", edgecolors='black', linewidths=1.5, zorder=10)
        axs["path"].legend(loc="best", frameon=True, framealpha=0.95, edgecolor='black')
        axs["path"].axis('equal')

        # === Panel (b): Velocity with acceleration twin axis ===
        axs["velocity"].set_title("Velocity Profile", fontsize=MDPI_LABEL_SIZE, fontweight='bold', pad=8)
        axs["velocity"].set_xlabel("Travelled Distance (m)", fontsize=MDPI_LABEL_SIZE)
        axs["velocity"].set_ylabel("Velocity (m/s)", fontsize=MDPI_LABEL_SIZE, color='#2E86AB')

        axs["velocity"].plot(distance, x[3, :], '-', color='#2E86AB', alpha=0.85,
                           linewidth=MDPI_LINE_WIDTH, label="Velocity")
        axs["velocity"].plot(distance, p_x[3, 1, :], '--k', alpha=0.6,
                           linewidth=MDPI_LINE_WIDTH-0.3, label="Reference")
        axs["velocity"].tick_params(axis='y', labelcolor='#2E86AB')
        axs["velocity"].legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor='black')

        # Twin axis for acceleration
        acc_twin = axs["velocity"].twinx()
        acc_twin.step(distance, u[0, :], color='#A23B72', alpha=0.6,
                     linewidth=MDPI_LINE_WIDTH-0.3, label="Acceleration")
        acc_twin.set_ylabel('Acceleration (m/s²)', color='#A23B72', fontsize=MDPI_LABEL_SIZE)
        acc_twin.tick_params(axis='y', labelcolor='#A23B72')
        acc_twin.spines['top'].set_visible(False)
        acc_twin.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor='black')

        # === Panel (c): Heading angle with steering twin axis ===
        axs["heading"].set_title("Heading Angle", fontsize=MDPI_LABEL_SIZE, fontweight='bold', pad=8)
        axs["heading"].set_xlabel("Travelled Distance (m)", fontsize=MDPI_LABEL_SIZE)
        axs["heading"].set_ylabel(r"$\psi$ angle (rad)", fontsize=MDPI_LABEL_SIZE, color='#FF6B35')

        axs["heading"].plot(distance, x[2, :], color='#FF6B35', alpha=0.85,
                          linewidth=MDPI_LINE_WIDTH, label="Heading Angle")
        axs["heading"].plot(distance, p_x[2, 1, :], '--k', alpha=0.6,
                          linewidth=MDPI_LINE_WIDTH-0.3, label="Reference")
        axs["heading"].tick_params(axis='y', labelcolor='#FF6B35')
        axs["heading"].legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor='black')

        # Twin axis for steering
        delta_twin = axs["heading"].twinx()
        delta_twin.plot(distance, x[4, :], color='#2E86AB', alpha=0.7,
                       linewidth=MDPI_LINE_WIDTH-0.3, label="Steering Angle")
        delta_twin.plot(distance, u[1, :], color='#A23B72', alpha=0.5,
                       linewidth=MDPI_LINE_WIDTH-0.5, label="Steering Rate")
        delta_twin.set_ylabel(r'Steering $\delta$ (rad)', color='#2E86AB', fontsize=MDPI_LABEL_SIZE)
        delta_twin.tick_params(axis='y', labelcolor='#2E86AB')
        delta_twin.spines['top'].set_visible(False)
        delta_twin.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor='black')

        # === Panel (d): RMSE tracking errors ===
        axs["rmse"].set_title("Root Mean Square Error", fontsize=MDPI_LABEL_SIZE, fontweight='bold', pad=8)
        axs["rmse"].set_xlabel("Travelled Distance (m)", fontsize=MDPI_LABEL_SIZE)
        axs["rmse"].set_ylabel("RMSE (m or rad)", fontsize=MDPI_LABEL_SIZE)

        axs["rmse"].plot(distance, rmse_X[0, :], color='#2E86AB', alpha=0.85,
                       linewidth=MDPI_LINE_WIDTH, label="RMSE x")
        axs["rmse"].plot(distance, rmse_X[1, :], color='#A23B72', alpha=0.85,
                       linewidth=MDPI_LINE_WIDTH, label="RMSE y")
        axs["rmse"].plot(distance, rmse_X[2, :], color='#FF6B35', alpha=0.85,
                       linewidth=MDPI_LINE_WIDTH, label="RMSE ψ")
        axs["rmse"].axhline(0.5, color='red', linestyle='--', linewidth=1.5,
                          alpha=0.7, label="Threshold")
        axs["rmse"].legend(loc="best", frameon=True, framealpha=0.95, edgecolor='black')

        # === Panel (e): Solver iterations ===
        axs["perf_iter"].set_title("NMPC Solver Iterations", fontsize=MDPI_LABEL_SIZE, fontweight='bold', pad=8)
        axs["perf_iter"].set_xlabel("Travelled Distance (m)", fontsize=MDPI_LABEL_SIZE)
        axs["perf_iter"].set_ylabel("Iteration Count", fontsize=MDPI_LABEL_SIZE)

        axs["perf_iter"].step(distance, iterations, color='#2E86AB', alpha=0.7,
                            linewidth=MDPI_LINE_WIDTH-0.3, label="Iterations")
        axs["perf_iter"].axhline(15, color='red', linestyle='--', linewidth=1.5,
                               alpha=0.7, label="Limit")
        axs["perf_iter"].legend(loc="best", frameon=True, framealpha=0.95, edgecolor='black')

        # === Panel (f): Execution time ===
        axs["perf_et"].set_title("NMPC Execution Time", fontsize=MDPI_LABEL_SIZE, fontweight='bold', pad=8)
        axs["perf_et"].set_xlabel("Travelled Distance (m)", fontsize=MDPI_LABEL_SIZE)
        axs["perf_et"].set_ylabel("Execution Time (ms)", fontsize=MDPI_LABEL_SIZE)

        axs["perf_et"].step(distance, exec_time, color='#A23B72', alpha=0.7,
                          linewidth=MDPI_LINE_WIDTH-0.3, label="Exec Time")
        axs["perf_et"].axhline(100, color='red', linestyle='--', linewidth=1.5,
                             alpha=0.7, label="Threshold")
        axs["perf_et"].legend(loc="best", frameon=True, framealpha=0.95, edgecolor='black')

        # Overall title
        scenario_short = scenario.replace('sc_carla_town_03_', '').replace('#010_10', '').replace('_', ' ').title()
        platform_label = 'RPi5' if platform == 'rpi' else 'Xavier AGX'
        fig.suptitle(f'Trajectory Visualization: {scenario_short} ({platform_label})',
                    fontsize=MDPI_FONT_SIZE + 2, fontweight='bold', y=0.995)

        # Save figure
        output_filename = f'fig_01_{scenario.replace("sc_carla_town_03_", "").replace("#010_10", "")}_trajectory_{platform}'
        plt.savefig(output_path / f'{output_filename}.pdf', dpi=MDPI_DPI, bbox_inches='tight')
        plt.savefig(output_path / f'{output_filename}.png', dpi=MDPI_DPI, bbox_inches='tight')
        plt.close()

        logger.info(f"\n[OK] Saved: {output_filename}.pdf")
        logger.info(f"  Mean RMSE: x={np.mean(rmse_X[0, :]):.3f}m, y={np.mean(rmse_X[1, :]):.3f}m")
        logger.info(f"  Mean iterations: {np.mean(iterations):.1f}")
        logger.info(f"  Mean exec time: {np.mean(exec_time):.2f}ms")

    except Exception as e:
        logger.error(f"Failed to generate trajectory visualization: {e}")
        import traceback
        traceback.print_exc()
        raise


def main():
    """Main execution."""
    # Scenarios to generate
    scenarios = [
        'sc_carla_town_03_straight_0#010_10',
        'sc_carla_town_03_roundabout_0#010_10'
    ]

    platforms = ['rpi', 'xavier']
    output_dir = 'figures'

    logger.info("\n" + "="*70)
    logger.info("TRAJECTORY VISUALIZATION GENERATION")
    logger.info("="*70)
    logger.info(f"\nGenerating {len(scenarios)} × {len(platforms)} = {len(scenarios) * len(platforms)} figures")

    successful = 0
    failed = []

    for scenario in scenarios:
        for platform in platforms:
            try:
                generate_trajectory_visualization(scenario, platform, output_dir)
                successful += 1
            except Exception as e:
                logger.error(f"Failed: {scenario} ({platform})")
                failed.append(f"{scenario} ({platform})")

    # Summary
    logger.info("\n" + "="*70)
    logger.info("GENERATION SUMMARY")
    logger.info("="*70)
    logger.info(f"Successful: {successful}/{len(scenarios) * len(platforms)}")

    if failed:
        logger.info(f"Failed: {len(failed)}")
        for fail in failed:
            logger.info(f"  - {fail}")
    else:
        logger.info("All trajectory visualizations generated successfully!")

    logger.info("="*70)


if __name__ == '__main__':
    main()
