"""
Clean ISS Disturbance Study - Using New Architecture

This study validates Input-to-State Stability by injecting disturbances
through the new disturbance injection architecture in main_nmpc.py.

Features:
- Supports both simulation and CARLA modes
- Disturbances can be applied to input, output, or both
- Tests Gaussian, bounded, and sinusoidal noise
- Focuses on straight and roundabout scenarios
"""

import numpy as np
import pandas as pd
import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.config import Config
from utils.history import History
from main_nmpc import run
from utils.publication_plots import (setup_figure, save_figure, COLORS,
                                     add_panel_labels, apply_mdpi_styling, MDPI_DPI)
from utils.logger import get_logger, log_section_header
import matplotlib.pyplot as plt

logger = get_logger(__name__)


# Disturbance configurations to test
DISTURBANCE_CONFIGS = [
    {
        'label': 'baseline',
        'description': 'Baseline (no disturbance)',
        'config': {
            'enabled': False,
            'type': 'gaussian',
            'magnitude': 0.0,
            'apply_to': 'input'
        }
    },
    {
        'label': 'input_small_gaussian',
        'description': 'Input: Small Gaussian (σ=0.05)',
        'config': {
            'enabled': True,
            'type': 'gaussian',
            'magnitude': 0.05,
            'apply_to': 'input'
        }
    },
    {
        'label': 'input_medium_gaussian',
        'description': 'Input: Medium Gaussian (σ=0.15)',
        'config': {
            'enabled': True,
            'type': 'gaussian',
            'magnitude': 0.15,
            'apply_to': 'input'
        }
    },
    {
        'label': 'input_bounded',
        'description': 'Input: Bounded uniform (±0.2)',
        'config': {
            'enabled': True,
            'type': 'bounded',
            'magnitude': 0.2,
            'apply_to': 'input'
        }
    },
    {
        'label': 'output_gaussian',
        'description': 'Output: Gaussian measurement noise (σ=0.05)',
        'config': {
            'enabled': True,
            'type': 'gaussian',
            'magnitude': 0.05,
            'apply_to': 'output'
        }
    },
    {
        'label': 'both_gaussian',
        'description': 'Both: Input + Output Gaussian (σ=0.05)',
        'config': {
            'enabled': True,
            'type': 'gaussian',
            'magnitude': 0.05,
            'apply_to': 'both'
        }
    },
]


def run_iss_disturbance_study(
        scenarios=['sc_carla_town_03_straight_0#010_10',
                  'sc_carla_town_03_roundabout_0#010_10'],
        modes=['simulation', 'carla'],
        output_dir='results/iss_disturbance'):
    """Execute ISS disturbance study using clean architecture.

    Args:
        scenarios: List of scenarios to test
        modes: List of modes ('simulation', 'carla')
        output_dir: Output directory for results

    Returns:
        DataFrame with disturbance rejection metrics
    """
    logger.info("")
    log_section_header(logger, "ISS DISTURBANCE REJECTION STUDY (CLEAN)")
    logger.info(f"  Modes: {', '.join(modes)}")
    logger.info(f"  Scenarios: {', '.join([s.split('#')[0].split('_')[-1] for s in scenarios])}")
    logger.info("="*70)

    os.makedirs(output_dir, exist_ok=True)

    # Save configurations
    config_df = pd.DataFrame([{
        'label': d['label'],
        'description': d['description'],
        'type': d['config']['type'],
        'magnitude': d['config']['magnitude'],
        'apply_to': d['config']['apply_to']
    } for d in DISTURBANCE_CONFIGS])
    config_csv_path = os.path.join(output_dir, 'configurations.csv')
    config_df.to_csv(config_csv_path, index=False)
    logger.info(f"Saved configuration: {config_csv_path}")

    results = []

    for scenario in scenarios:
        logger.info("")
        logger.info(f"{'='*70}")
        logger.info(f"SCENARIO: {scenario}")
        logger.info(f"{'='*70}")

        config_path = f'config/sc_carla_town_03#/{scenario}.yaml'

        if not os.path.exists(config_path):
            logger.warning(f"Config not found: {config_path}")
            continue

        # Load configuration
        config = Config(config_path)
        N = config.data['NMPC.internals']['N']
        nstates = config.data['NMPC.internals']['nstates']
        ncontrols = config.data['NMPC.internals']['ncontrols']

        for mode in modes:
            logger.info("")
            logger.info(f"--- Mode: {mode.upper()} ---")

            for dist_cfg in DISTURBANCE_CONFIGS:
                logger.info("")
                logger.info(f"Testing: {dist_cfg['label']}")
                logger.info(f"  {dist_cfg['description']}")

                label = f"{scenario}_{dist_cfg['label']}_{mode}"

                try:
                    # Run simulation with disturbance injection
                    success = run(
                        config,
                        label=label,
                        mode=mode,
                        disturbance_config=dist_cfg['config']
                    )

                    if not success:
                        logger.warning(f"  [FAIL] Run failed")
                        continue

                    # Load history
                    history = History(N, nstates, ncontrols)
                    history.load(scenario, label=label)

                    # Compute metrics
                    metrics = compute_disturbance_metrics(history, dist_cfg['config'])

                    result = {
                        'scenario': scenario,
                        'mode': mode,
                        'disturbance_label': dist_cfg['label'],
                        'disturbance_description': dist_cfg['description'],
                        'disturbance_type': dist_cfg['config']['type'],
                        'disturbance_magnitude': dist_cfg['config']['magnitude'],
                        'apply_to': dist_cfg['config']['apply_to'],
                    }
                    result.update(metrics)
                    results.append(result)

                    logger.info(f"  [OK] Completed")
                    logger.info(f"    Tracking error: {metrics['mean_tracking_error']:.3f} m")
                    logger.info(f"    ISS gain: {metrics['iss_gain_estimate']:.2f}")

                except Exception as e:
                    logger.error(f"  [FAIL] Error: {e}")
                    import traceback
                    traceback.print_exc()

    # Create results DataFrame
    if not results:
        logger.error("No results generated!")
        return None

    results_df = pd.DataFrame(results)

    # Save results
    results_csv_path = os.path.join(output_dir, 'iss_disturbance_results.csv')
    results_df.to_csv(results_csv_path, index=False)
    logger.info("")
    logger.info(f"Saved results: {results_csv_path}")

    # Generate plots
    logger.info("")
    logger.info("Generating comparison plots...")
    plot_disturbance_comparison(results_df, output_dir)

    logger.info("")
    log_section_header(logger, "ISS DISTURBANCE STUDY COMPLETE")
    logger.info("")

    return results_df


def compute_disturbance_metrics(history, disturbance_config):
    """Compute disturbance rejection metrics from history.

    Args:
        history: Simulation history
        disturbance_config: Disturbance configuration

    Returns:
        Dictionary of metrics
    """
    x = history.x[:, 0, :]  # Actual states (first column of prediction horizon)
    u = history.u[:, 0, :]  # Control inputs
    # NOTE: P_x[:, 0, :] contains actual state from update_mpc
    # P_x[:, 1, :] contains first reference waypoint (one step ahead)
    # For tracking error, compare actual state against one-step-ahead reference
    p_x = history.p_x[:, 1, :]  # Reference trajectory (skip actual state at index 0)

    # Tracking error
    position_error = np.linalg.norm(x[0:2, :] - p_x[0:2, :], axis=0)

    # Velocity tracking
    if p_x.shape[0] > 3:
        velocity_error = np.abs(x[3, :] - p_x[3, :])
    else:
        velocity_error = np.zeros_like(position_error)

    # Control effort
    control_effort = np.mean(np.linalg.norm(u, axis=0))

    # ISS gain estimate (conservative)
    noise_magnitude = disturbance_config.get('magnitude', 0.0)
    if noise_magnitude > 0:
        # Gain = max_deviation / disturbance_magnitude
        iss_gain = np.max(position_error) / noise_magnitude
    else:
        iss_gain = 0.0

    # Recovery time (time to reach 2× steady-state error after peak)
    steady_state_error = np.median(position_error[-50:]) if len(position_error) > 50 else np.median(position_error)
    peak_idx = np.argmax(position_error)
    threshold = 2 * steady_state_error

    recovery_indices = np.where(position_error[peak_idx:] < threshold)[0]
    if len(recovery_indices) > 0:
        recovery_time = recovery_indices[0] * 0.1  # Convert to seconds
    else:
        recovery_time = np.inf

    metrics = {
        'mean_tracking_error': float(np.mean(position_error)),
        'max_tracking_error': float(np.max(position_error)),
        'std_tracking_error': float(np.std(position_error)),
        'mean_velocity_error': float(np.mean(velocity_error)),
        'max_velocity_error': float(np.max(velocity_error)),
        'control_effort': float(control_effort),
        'iss_gain_estimate': float(iss_gain),
        'recovery_time': float(recovery_time),
        'trajectory_length': int(x.shape[1]),
        'bounded_deviation': bool(recovery_time < np.inf and iss_gain < 50),
    }

    return metrics


def plot_disturbance_comparison(results_df, output_dir):
    """Generate comparison plots.

    Args:
        results_df: Results DataFrame
        output_dir: Output directory
    """
    scenarios = results_df['scenario'].unique()
    modes = results_df['mode'].unique()

    for scenario in scenarios:
        for mode in modes:
            scenario_mode_data = results_df[
                (results_df['scenario'] == scenario) &
                (results_df['mode'] == mode)
            ]

            if len(scenario_mode_data) == 0:
                continue

            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle(f'Disturbance Rejection: {scenario} ({mode})',
                        fontsize=14, fontweight='bold')

            labels = scenario_mode_data['disturbance_label'].values

            # Tracking error
            ax = axes[0, 0]
            x_pos = np.arange(len(labels))
            ax.bar(x_pos, scenario_mode_data['mean_tracking_error'], color=COLORS['blue'])
            ax.set_xlabel('Disturbance Type')
            ax.set_ylabel('Mean Tracking Error (m)')
            ax.set_title('Tracking Error')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.grid(True, alpha=0.3, axis='y')

            # ISS gain
            ax = axes[0, 1]
            non_baseline = scenario_mode_data[scenario_mode_data['disturbance_magnitude'] > 0]
            if len(non_baseline) > 0:
                x_pos = np.arange(len(non_baseline))
                ax.bar(x_pos, non_baseline['iss_gain_estimate'], color=COLORS['orange'])
                ax.set_xlabel('Disturbance Type')
                ax.set_ylabel('ISS Gain Estimate')
                ax.set_title('ISS Gain')
                ax.set_xticks(x_pos)
                ax.set_xticklabels(non_baseline['disturbance_label'], rotation=45, ha='right')
                ax.axhline(y=50, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Target (<50)')
                ax.legend()
                ax.grid(True, alpha=0.3, axis='y')

            # Control effort
            ax = axes[1, 0]
            x_pos = np.arange(len(labels))
            ax.bar(x_pos, scenario_mode_data['control_effort'], color=COLORS['green'])
            ax.set_xlabel('Disturbance Type')
            ax.set_ylabel('Mean Control Effort')
            ax.set_title('Control Effort')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.grid(True, alpha=0.3, axis='y')

            # Recovery time
            ax = axes[1, 1]
            finite_recovery = scenario_mode_data[scenario_mode_data['recovery_time'] < np.inf]
            if len(finite_recovery) > 0:
                x_pos = np.arange(len(finite_recovery))
                ax.bar(x_pos, finite_recovery['recovery_time'], color=COLORS['purple'])
                ax.set_xlabel('Disturbance Type')
                ax.set_ylabel('Recovery Time (s)')
                ax.set_title('Recovery Time')
                ax.set_xticks(x_pos)
                ax.set_xticklabels(finite_recovery['disturbance_label'], rotation=45, ha='right')
                ax.grid(True, alpha=0.3, axis='y')

            plt.tight_layout()

            # Save figure
            output_path = os.path.join(output_dir, f'disturbance_{mode}_{scenario}')
            save_figure(fig, output_path)
            logger.info(f"  Saved plot: {output_path}.pdf")


if __name__ == '__main__':
    # Run study with both simulation and CARLA modes
    run_iss_disturbance_study(
        scenarios=['sc_carla_town_03_straight_0#010_10',
                  'sc_carla_town_03_roundabout_0#010_10'],
        modes=['simulation', 'carla'],  # Both modes for complete validation
        output_dir='results/iss_disturbance'
    )
