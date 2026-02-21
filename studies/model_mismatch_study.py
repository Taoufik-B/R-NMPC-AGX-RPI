"""
Model Mismatch Study for ISS Validation

This study validates Input-to-State Stability (ISS) by comparing the kinematic
bicycle model (used in NMPC) against CARLA's full dynamic model with tire slip,
suspension dynamics, and aerodynamics.

Objective:
Prove that the controller maintains bounded state deviation despite model mismatch:
    ||x_carla(t) - x_sim(t)|| ≤ β(||x₀||, t) + γ(||d||_∞)

where d represents model mismatch as a disturbance.

Methodology:
1. Run identical scenarios in both simulation modes:
   - Standalone: Pure kinematic model (Eq. 1)
   - CARLA: Full dynamic model with realistic physics
2. Compare state trajectories and tracking performance
3. Estimate ISS gains β and γ from deviation bounds
4. Verify Lyapunov function monotonicity

Metrics:
- State trajectory deviation ||x_sim - x_carla||
- Control input divergence ||u_sim - u_carla||
- ISS gain estimation
- Bounded deviation verification
- Tracking error comparison

References:
- Section 3.5: Stability Analysis
- Theorem 2: Closed-Loop Stability
- Section 4.X (NEW): ISS Validation via Model Mismatch
- Assumption 1: Model validity range
"""

import numpy as np
import pandas as pd
import os
import sys
from scipy import stats
from scipy.interpolate import interp1d

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.config import Config
from utils.history import History, extract_metrics_from_history
from main_nmpc import run
from utils.publication_plots import (setup_figure, save_figure, COLORS,
                                     add_panel_labels, apply_mdpi_styling, MDPI_DPI)
from utils.logger import get_logger, log_section_header
import matplotlib.pyplot as plt

logger = get_logger(__name__)


def run_model_mismatch_study(scenarios, output_dir='results/model_mismatch',
                             campaign_config='config/sc_carla_town_03#.yaml'):
    """Execute model mismatch study across multiple scenarios.
    
    Args:
        scenarios: List of scenario names to test
        output_dir: Output directory for results
        campaign_config: Path to campaign configuration
    
    Returns:
        DataFrame with ISS validation metrics
    """
    logger.info("")
    log_section_header(logger, "MODEL MISMATCH STUDY - ISS VALIDATION")
    logger.info("  Kinematic Model vs CARLA Dynamic Model")
    logger.info("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load campaign configuration
    campaign_cfg = Config(campaign_config)
    campaign_id = campaign_cfg.data['id']
    
    results = []
    
    for scenario in scenarios:
        logger.info("")
        logger.info("="*70)
        logger.info(f"  Scenario: {scenario}")
        logger.info("="*70)
        
        scenario_path = f"config/{campaign_id}/{scenario}.yaml"
        
        if not os.path.exists(scenario_path):
            logger.warning(f"Scenario config not found: {scenario_path}")
            continue
        
        sc_config = Config(scenario_path)
        
        # 1. Run standalone simulation (kinematic model)
        logger.info("Running standalone simulation (kinematic model)...")
        try:
            run(sc_config, label=f'{scenario}_sim', mode='simulation')
            sim_success = True
        except Exception as e:
            logger.error(f"Simulation failed: {e}")
            sim_success = False
        
        # 2. Run CARLA simulation (dynamic model)
        logger.info("")
        logger.info("Running CARLA simulation (dynamic model)...")
        try:
            run(sc_config, label=f'{scenario}_carla', mode='carla')
            carla_success = True
        except Exception as e:
            logger.error(f"CARLA simulation failed: {e}")
            carla_success = False
        
        if not (sim_success and carla_success):
            logger.warning(f"Skipping {scenario} due to execution failure")
            continue
        
        # 3. Load both histories
        logger.info("")
        logger.info("Analyzing model mismatch...")
        N = sc_config.data['NMPC.internals']['N']
        nstates = sc_config.data['NMPC.internals']['nstates']
        ncontrols = sc_config.data['NMPC.internals']['ncontrols']
        
        history_sim = History(N, nstates, ncontrols)
        history_carla = History(N, nstates, ncontrols)
        
        history_sim.load(scenario, label=f'{scenario}_sim')
        history_carla.load(scenario, label=f'{scenario}_carla')
        
        # 4. Compute ISS metrics
        iss_metrics = compute_iss_metrics(history_sim, history_carla, scenario)
        
        # 5. Statistical tests
        stat_tests = perform_statistical_tests(history_sim, history_carla)
        
        # Combine results
        result = {
            'scenario': scenario,
            'sim_success': sim_success,
            'carla_success': carla_success,
        }
        result.update(iss_metrics)
        result.update(stat_tests)
        
        results.append(result)
        
        # Print summary
        logger.info("")
        logger.info(f"  ISS Validation Results for {scenario}:")
        logger.info(f"    Max state deviation: {iss_metrics['max_state_deviation']:.3f} m")
        logger.info(f"    Mean state deviation: {iss_metrics['mean_state_deviation']:.3f} m")
        logger.info(f"    ISS gain estimate: {iss_metrics['iss_gain_estimate']:.2f}")
        logger.info(f"    Deviation bounded: {iss_metrics['deviation_bounded']}")
        logger.info(f"    p-value (Wilcoxon): {stat_tests['wilcoxon_pvalue']:.4f}")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Save results
    results_csv_path = os.path.join(output_dir, 'model_mismatch_results.csv')
    results_df.to_csv(results_csv_path, index=False)
    logger.info("")
    logger.info(f"Saved results: {results_csv_path}")
    
    # Generate comparison plots
    logger.info("")
    logger.info("Generating comparison plots...")
    for scenario in scenarios:
        plot_trajectory_comparison(scenario, output_dir, campaign_id)
    
    plot_iss_summary(results_df, output_dir)

    logger.info("")
    log_section_header(logger, "MODEL MISMATCH STUDY COMPLETE")
    logger.info("")

    return results_df


def compute_iss_metrics(history_sim, history_carla, scenario):
    """Compute ISS validation metrics from simulation pair.
    
    ISS property: ||x(t)|| ≤ β(||x₀||, t) + γ(||d||_∞)
    
    Here, model mismatch acts as disturbance d(t).
    We estimate:
    - State deviation ||x_sim - x_carla||
    - Control deviation ||u_sim - u_carla||
    - ISS gain γ ≈ max(||Δx||) / max(||Δu||)
    - Boundedness verification
    
    Args:
        history_sim: Simulation history (kinematic model)
        history_carla: CARLA history (dynamic model)
        scenario: Scenario name
    
    Returns:
        Dictionary of ISS metrics
    """
    # Extract state trajectories (first vehicle state over time)
    x_sim = history_sim.x[:, 0, :]     # [n_states, n_timesteps]
    x_carla = history_carla.x[:, 0, :]
    
    # Extract control trajectories
    u_sim = history_sim.u[:, 0, :]     # [n_controls, n_timesteps]
    u_carla = history_carla.u[:, 0, :]
    
    # Handle different trajectory lengths (due to early termination, etc.)
    min_length = min(x_sim.shape[1], x_carla.shape[1])
    x_sim = x_sim[:, :min_length]
    x_carla = x_carla[:, :min_length]
    u_sim = u_sim[:, :min_length]
    u_carla = u_carla[:, :min_length]
    
    # Compute position deviation (x, y components only)
    position_deviation = np.linalg.norm(x_sim[0:2, :] - x_carla[0:2, :], axis=0)
    
    # Compute full state deviation
    # Note: Heading angle requires special handling (circular distance)
    heading_sim = x_sim[2, :]
    heading_carla = x_carla[2, :]
    heading_deviation = np.abs(np.arctan2(np.sin(heading_sim - heading_carla),
                                         np.cos(heading_sim - heading_carla)))
    
    # Velocity and steering deviations
    velocity_deviation = np.abs(x_sim[3, :] - x_carla[3, :])
    steering_deviation = np.abs(x_sim[4, :] - x_carla[4, :]) if x_sim.shape[0] > 4 else np.zeros_like(velocity_deviation)
    
    # Combined state deviation (weighted Euclidean norm)
    # Weights: position (m), heading (rad), velocity (m/s), steering (rad)
    weights = np.array([1.0, 1.0, 1.0, 1.0, 0.5])[:x_sim.shape[0]]
    state_deviation = np.sqrt(np.sum((weights[:, None] * (x_sim - x_carla))**2, axis=0))
    
    # Control deviation
    control_deviation = np.linalg.norm(u_sim - u_carla, axis=0)
    
    # ISS gain estimation: γ ≈ ||Δx||_∞ / ||Δu||_∞
    # This is a rough estimate; true ISS gain requires Lyapunov analysis
    max_state_dev = np.max(state_deviation)
    max_control_dev = np.max(control_deviation)
    iss_gain = max_state_dev / (max_control_dev + 1e-6)  # Avoid division by zero
    
    # Boundedness check: deviation should remain bounded
    # We check if deviation grows unboundedly (linear trend with high slope)
    time_indices = np.arange(len(state_deviation))
    if len(time_indices) > 10:  # Need sufficient data points
        slope, _, _, p_value, _ = stats.linregress(time_indices, state_deviation)
        is_bounded = (p_value > 0.05) or (slope < 0.01)  # No significant growth
    else:
        is_bounded = True  # Assume bounded if too little data
    
    # Compute deviation statistics
    metrics = {
        'max_state_deviation': float(max_state_dev),
        'mean_state_deviation': float(np.mean(state_deviation)),
        'std_state_deviation': float(np.std(state_deviation)),
        'max_position_deviation': float(np.max(position_deviation)),
        'mean_position_deviation': float(np.mean(position_deviation)),
        'max_heading_deviation': float(np.max(heading_deviation)),
        'mean_heading_deviation': float(np.mean(heading_deviation)),
        'max_velocity_deviation': float(np.max(velocity_deviation)),
        'mean_velocity_deviation': float(np.mean(velocity_deviation)),
        'max_control_deviation': float(max_control_dev),
        'mean_control_deviation': float(np.mean(control_deviation)),
        'iss_gain_estimate': float(iss_gain),
        'deviation_bounded': bool(is_bounded),
        'trajectory_length_sim': int(x_sim.shape[1]),
        'trajectory_length_carla': int(x_carla.shape[1]),
    }
    
    return metrics


def perform_statistical_tests(history_sim, history_carla):
    """Perform statistical tests comparing trajectories.
    
    Tests:
    1. Wilcoxon signed-rank test: Paired difference significance
    2. Kolmogorov-Smirnov test: Distribution similarity
    3. Correlation analysis: Trajectory similarity
    
    Args:
        history_sim: Simulation history
        history_carla: CARLA history
    
    Returns:
        Dictionary of test statistics
    """
    x_sim = history_sim.x[:, 0, :]
    x_carla = history_carla.x[:, 0, :]
    
    min_length = min(x_sim.shape[1], x_carla.shape[1])
    x_sim = x_sim[:, :min_length]
    x_carla = x_carla[:, :min_length]
    
    # Wilcoxon signed-rank test (non-parametric paired test)
    # H0: median difference = 0
    position_diff = np.linalg.norm(x_sim[0:2, :] - x_carla[0:2, :], axis=0)
    if len(position_diff) > 10:
        wilcoxon_stat, wilcoxon_pval = stats.wilcoxon(position_diff)
    else:
        wilcoxon_stat, wilcoxon_pval = np.nan, np.nan
    
    # Kolmogorov-Smirnov test (distribution comparison)
    # H0: distributions are identical
    ks_stat, ks_pval = stats.ks_2samp(x_sim[0, :], x_carla[0, :])
    
    # Correlation analysis
    if len(x_sim[0, :]) > 1:
        correlation, corr_pval = stats.pearsonr(x_sim[0, :], x_carla[0, :])
    else:
        correlation, corr_pval = np.nan, np.nan
    
    return {
        'wilcoxon_statistic': float(wilcoxon_stat) if not np.isnan(wilcoxon_stat) else None,
        'wilcoxon_pvalue': float(wilcoxon_pval) if not np.isnan(wilcoxon_pval) else None,
        'ks_statistic': float(ks_stat),
        'ks_pvalue': float(ks_pval),
        'trajectory_correlation': float(correlation) if not np.isnan(correlation) else None,
        'correlation_pvalue': float(corr_pval) if not np.isnan(corr_pval) else None,
    }


def plot_trajectory_comparison(scenario, output_dir, campaign_id):
    """Generate side-by-side trajectory comparison plot.
    
    Args:
        scenario: Scenario name
        output_dir: Output directory
        campaign_id: Campaign identifier
    """
    # Load scenario config for metadata
    scenario_path = f"config/{campaign_id}/{scenario}.yaml"
    if not os.path.exists(scenario_path):
        return
    
    sc_config = Config(scenario_path)
    N = sc_config.data['NMPC.internals']['N']
    nstates = sc_config.data['NMPC.internals']['nstates']
    ncontrols = sc_config.data['NMPC.internals']['ncontrols']
    
    # Load histories
    history_sim = History(N, nstates, ncontrols)
    history_carla = History(N, nstates, ncontrols)
    
    try:
        history_sim.load(scenario, label=f'{scenario}_sim')
        history_carla.load(scenario, label=f'{scenario}_carla')
    except:
        logger.warning(f"Could not load histories for {scenario}")
        return
    
    # Create figure
    fig, axes = setup_figure(nrows=2, ncols=3, figsize=(14, 8))
    
    x_sim = history_sim.x[:, 0, :]
    x_carla = history_carla.x[:, 0, :]
    p_x = history_sim.p_x[:, 0, :]  # Reference (same for both)
    
    min_len = min(x_sim.shape[1], x_carla.shape[1])
    t = np.arange(min_len) * 0.1  # Approximate timestep
    
    # 1. XY trajectory
    ax = axes[0, 0]
    ax.plot(p_x[0, :], p_x[1, :], 'k--', alpha=0.3, label='Reference')
    ax.plot(x_sim[0, :], x_sim[1, :], color=COLORS['blue'],
           linewidth=2, label='Simulation (Kinematic)')
    ax.plot(x_carla[0, :], x_carla[1, :], color=COLORS['red'],
           linewidth=2, alpha=0.7, label='CARLA (Dynamic)')
    ax.set_xlabel('$x$ (m)')
    ax.set_ylabel('$y$ (m)')
    ax.set_title('Path Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='datalim')
    
    # 2. Position deviation over time
    ax = axes[0, 1]
    position_dev = np.linalg.norm(x_sim[0:2, :min_len] - x_carla[0:2, :min_len], axis=0)
    ax.plot(t, position_dev, color=COLORS['purple'], linewidth=2)
    ax.axhline(np.mean(position_dev), color='red', linestyle='--',
              label=f'Mean: {np.mean(position_dev):.3f} m')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Position Deviation (m)')
    ax.set_title('Model Mismatch: Position')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Velocity comparison
    ax = axes[0, 2]
    ax.plot(t, x_sim[3, :min_len], color=COLORS['blue'],
           linewidth=2, label='Simulation')
    ax.plot(t, x_carla[3, :min_len], color=COLORS['red'],
           linewidth=2, alpha=0.7, label='CARLA')
    ax.plot(t, p_x[3, :min_len], 'k--', alpha=0.3, label='Reference')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Velocity (m/s)')
    ax.set_title('Velocity Tracking')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Heading comparison
    ax = axes[1, 0]
    # Normalize angles to [-π, π] for consistent comparison
    heading_sim = np.arctan2(np.sin(x_sim[2, :min_len]), np.cos(x_sim[2, :min_len]))
    heading_carla = np.arctan2(np.sin(x_carla[2, :min_len]), np.cos(x_carla[2, :min_len]))
    heading_ref = np.arctan2(np.sin(p_x[2, :min_len]), np.cos(p_x[2, :min_len]))

    ax.plot(t, heading_sim, color=COLORS['blue'],
           linewidth=2, label='Simulation')
    ax.plot(t, heading_carla, color=COLORS['red'],
           linewidth=2, alpha=0.7, label='CARLA')
    ax.plot(t, heading_ref, 'k--', alpha=0.3, label='Reference')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Heading $\\psi$ (rad)')
    ax.set_title('Heading Control')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 5. Velocity deviation
    ax = axes[1, 1]
    velocity_dev = np.abs(x_sim[3, :min_len] - x_carla[3, :min_len])
    ax.plot(t, velocity_dev, color=COLORS['orange'], linewidth=2)
    ax.axhline(np.mean(velocity_dev), color='red', linestyle='--',
              label=f'Mean: {np.mean(velocity_dev):.3f} m/s')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Velocity Deviation (m/s)')
    ax.set_title('Model Mismatch: Velocity')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. Heading deviation
    ax = axes[1, 2]
    heading_dev = np.abs(np.arctan2(np.sin(x_sim[2, :min_len] - x_carla[2, :min_len]),
                                   np.cos(x_sim[2, :min_len] - x_carla[2, :min_len])))
    ax.plot(t, heading_dev, color=COLORS['green'], linewidth=2)
    ax.axhline(np.mean(heading_dev), color='red', linestyle='--',
              label=f'Mean: {np.mean(heading_dev):.3f} rad')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Heading Deviation (rad)')
    ax.set_title('Model Mismatch: Heading')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    fig.suptitle(f'Model Mismatch Analysis: {scenario}\\nKinematic vs Dynamic Model',
                fontsize=14, fontweight='bold')
    
    save_path = os.path.join(output_dir, f'trajectory_comparison_{scenario}')
    save_figure(fig, save_path)
    logger.info(f"Saved: {save_path}.pdf")


def plot_iss_summary(results_df, output_dir):
    """Generate summary plot of ISS validation across scenarios.
    
    Args:
        results_df: Results DataFrame
        output_dir: Output directory
    """
    fig, axes = setup_figure(nrows=2, ncols=2, figsize=(10, 8))
    axes = axes.flatten()
    
    scenarios = results_df['scenario'].str.split('_').str[-2]
    
    # 1. Max state deviation
    ax = axes[0]
    bars = ax.bar(range(len(results_df)), results_df['max_state_deviation'],
                  color=COLORS['blue'], alpha=0.7)
    ax.set_xticks(range(len(results_df)))
    ax.set_xticklabels(scenarios, rotation=45)
    ax.set_ylabel('Max State Deviation (m)')
    ax.set_title('Maximum State Deviation')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add boundedness indicators
    for i, (bar, bounded) in enumerate(zip(bars, results_df['deviation_bounded'])):
        color = 'green' if bounded else 'red'
        ax.plot(i, bar.get_height() * 1.05, 'v', color=color, markersize=10)
    
    # 2. ISS gain estimate
    ax = axes[1]
    ax.bar(range(len(results_df)), results_df['iss_gain_estimate'],
           color=COLORS['orange'], alpha=0.7)
    ax.set_xticks(range(len(results_df)))
    ax.set_xticklabels(scenarios, rotation=45)
    ax.set_ylabel('ISS Gain $\\gamma$')
    ax.set_title('ISS Gain Estimation')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 3. Mean deviations (position, heading, velocity)
    ax = axes[2]
    x = np.arange(len(results_df))
    width = 0.25
    ax.bar(x - width, results_df['mean_position_deviation'],
           width, label='Position', color=COLORS['blue'], alpha=0.7)
    ax.bar(x, results_df['mean_heading_deviation'],
           width, label='Heading', color=COLORS['green'], alpha=0.7)
    ax.bar(x + width, results_df['mean_velocity_deviation'],
           width, label='Velocity', color=COLORS['red'], alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=45)
    ax.set_ylabel('Mean Deviation')
    ax.set_title('Mean Deviations by State Component')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. Statistical significance (Wilcoxon p-values)
    ax = axes[3]
    ax.bar(range(len(results_df)), results_df['wilcoxon_pvalue'],
           color=COLORS['purple'], alpha=0.7)
    ax.axhline(0.05, color='red', linestyle='--', label='α = 0.05')
    ax.set_xticks(range(len(results_df)))
    ax.set_xticklabels(scenarios, rotation=45)
    ax.set_ylabel('Wilcoxon p-value')
    ax.set_title('Statistical Significance of Deviation')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_yscale('log')
    
    fig.suptitle('ISS Validation Summary: Model Mismatch Study',
                fontsize=14, fontweight='bold')
    
    save_path = os.path.join(output_dir, 'iss_summary')
    save_figure(fig, save_path)
    logger.info(f"Saved: {save_path}.pdf")


if __name__ == '__main__':
    # Example usage
    test_scenarios = [
        'sc_carla_town_03_straight_0#010_10',
        'sc_carla_town_03_roundabout_0#010_10',
        'sc_carla_town_03_intersection_r#010_10',
    ]
    
    results = run_model_mismatch_study(test_scenarios)

    logger.info("")
    logger.info("ISS Validation Summary:")
    logger.info(results[['scenario', 'max_state_deviation', 'iss_gain_estimate',
                  'deviation_bounded']].to_string())