"""
Curvature-Aware Control Study: Hard vs Soft Constraints (3 Scenarios)

This study systematically compares the curvature-aware soft penalty approach (Eq. 8)
against hard lateral acceleration constraints across three curvature levels.

Study Design:
1. Baseline: Soft penalty ρ(κ) = λ_κ exp(|κ|/κ_crit) from Eq. (8)
2. No penalty: λ_κ = 0 (velocity planning decoupled)
3. Hard constraint: |a_lat| = |v²κ| ≤ a_lat_max
4. Aggressive penalty: Higher λ_κ, lower κ_crit
5. Conservative penalty: Lower λ_κ, higher κ_crit

Scenarios (balanced for length AND curvature ordering):
- Straight (κ_mean≈0.007):    ~413 m - Control case (nearly straight)
- Intersection (κ_mean≈0.029): ~127 m - Moderate case (gentle curves)
- Roundabout (κ_mean≈0.225):  ~195 m - Extreme case (sharp curves)

Note: Lengths reflect actual usable paths after config truncation (s_start/s_end)

Metrics Compared:
- Tracking accuracy (mean cross-track error / lateral MAE)
- Velocity smoothness (acceleration variance)
- Constraint violations (for hard constraints)
- Solver convergence rate
- Computational time
- Comfort metrics (jerk, lateral acceleration peaks)

References:
- Section 3.4.3: Cost Design (Eq. 7-8)
- Section 4.X (NEW): Hard vs Soft Constraint Comparison
"""

import numpy as np
import pandas as pd
import copy
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.config import Config
from utils.history import History, extract_metrics_from_history
from main_nmpc import run  # Updated to use new architecture
from utils.publication_plots import (setup_figure, save_figure, COLORS,
                                     add_panel_labels, apply_mdpi_styling, MDPI_DPI)
from utils.logger import get_logger, log_section_header
import matplotlib.pyplot as plt

logger = get_logger(__name__)


# Study configurations comparing different curvature handling strategies
# Note: All configurations now use optimized throttle mapping (max=2.0) as baseline
# This is the best configuration from velocity optimization study for curved scenarios
CURVATURE_STUDIES = [
    {
        'label': 'curv_00_baseline',
        'description': 'Baseline: Soft penalty (Eq. 8) + Optimized Throttle',
        'lambda_kappa': 1.0,
        'kappa_crit': 0.1,
        'hard_constraint': False,
        'a_lat_max': 3.0,  # Not enforced for soft penalty
        'carla_throttle_max': 2.0,  # Best config from velocity study
    },
    {
        'label': 'curv_01_no_penalty',
        'description': 'No curvature penalty (decoupled velocity) + Opt. Throttle',
        'lambda_kappa': 0.0,
        'kappa_crit': 0.1,
        'hard_constraint': False,
        'a_lat_max': 3.0,
        'carla_throttle_max': 2.0,
    },
    {
        'label': 'curv_02_hard_constraint',
        'description': 'Hard constraint: |v²κ| ≤ a_lat_max + Opt. Throttle',
        'lambda_kappa': 0.0,  # No soft penalty
        'kappa_crit': 0.1,
        'hard_constraint': True,
        'a_lat_max': 3.0,
        'carla_throttle_max': 2.0,
    },
    {
        'label': 'curv_03_aggressive',
        'description': 'Aggressive soft penalty + Opt. Throttle',
        'lambda_kappa': 10.0,  # 10× stronger penalty
        'kappa_crit': 0.05,    # Lower critical curvature
        'hard_constraint': False,
        'a_lat_max': 3.0,
        'carla_throttle_max': 2.0,
    },
    {
        'label': 'curv_04_conservative',
        'description': 'Conservative soft penalty + Opt. Throttle',
        'lambda_kappa': 0.1,   # 10× weaker penalty
        'kappa_crit': 0.2,     # Higher critical curvature
        'hard_constraint': False,
        'a_lat_max': 3.0,
        'carla_throttle_max': 2.0,
    },
    {
        'label': 'curv_05_hard_loose',
        'description': 'Hard constraint: relaxed a_lat_max = 5.0 m/s² + Opt. Throttle',
        'lambda_kappa': 0.0,
        'kappa_crit': 0.1,
        'hard_constraint': True,
        'a_lat_max': 5.0,
        'carla_throttle_max': 2.0,
    },
    {
        'label': 'curv_06_hard_strict',
        'description': 'Hard constraint: strict a_lat_max = 2.0 m/s² + Opt. Throttle',
        'lambda_kappa': 0.0,
        'kappa_crit': 0.1,
        'hard_constraint': True,
        'a_lat_max': 2.0,
        'carla_throttle_max': 2.0,
    },
]


def apply_curvature_config(curv_config):
    """Create runtime_mods dictionary from curvature study configuration.
    
    Args:
        curv_config: Curvature study configuration from CURVATURE_STUDIES
    
    Returns:
        runtime_mods dictionary for the run() function
    """
    runtime_mods = {
        'lambda_kappa': curv_config['lambda_kappa'],
        'kappa_crit': curv_config['kappa_crit'],
        'hard_constraint': curv_config['hard_constraint'],
        'a_lat_max': curv_config['a_lat_max'],
    }
    
    # Add throttle mapping optimization if present
    if 'carla_throttle_max' in curv_config:
        runtime_mods['carla_throttle_max'] = curv_config['carla_throttle_max']
    
    return runtime_mods


def compute_comfort_metrics(history_data):
    """Compute comfort-related metrics from trajectory history.
    
    Metrics:
    - Jerk (rate of acceleration change)
    - Lateral acceleration: v²κ or v²tan(δ)/L
    - Peak lateral acceleration
    - Lateral acceleration variance
    
    Args:
        history_data: Dictionary with x, u, p_x arrays
    
    Returns:
        Dictionary of comfort metrics
    """
    x = history_data['x']
    u = history_data['u']
    
    v = x[3, 0, :]  # velocity (m/s)
    a = u[0, 0, :]  # acceleration (m/s²)
    delta = x[4, 0, :]  # steering angle (rad) - THIS IS THE STATE, not control!
    # NOTE: u[1] is steering RATE (ξ), not angle. We need x[4] (δ) for lateral accel.
    
    # Longitudinal jerk (da/dt)
    dt = 0.1  # Approximate timestep
    jerk = np.diff(a) / dt
    
    # Lateral acceleration: a_lat ≈ v² * tan(δ) / L
    # For small angles (|δ| < ~0.3 rad), tan(δ) ≈ δ
    L = 2.9  # Vehicle wheelbase (from config)
    a_lat_raw = v**2 * np.tan(delta) / L
    
    # NOTE: In simulation mode, steering can hit bounds (±1.22 rad ≈ ±70°)
    # This creates unrealistic a_lat values (>50 m/s²). We cap for reporting
    # but also track constraint violations as a separate metric.
    # In CARLA mode, physics naturally prevent such extreme values.
    
    # Detect steering constraint violations (hitting ±1.22 rad bound)
    steering_bound = 1.22
    steering_saturated = np.abs(np.abs(delta) - steering_bound) < 0.01
    
    # Cap unrealistic lateral accelerations for metrics reporting
    # (but keep raw values for violation counting)
    a_lat_capped = np.where(np.abs(a_lat_raw) > 50, 
                             np.sign(a_lat_raw) * 50, 
                             a_lat_raw)
    
    # Comfort metrics
    metrics = {
        'mean_jerk': np.mean(np.abs(jerk)),
        'max_jerk': np.max(np.abs(jerk)),
        'mean_alat': np.mean(np.abs(a_lat_capped)),  # Use capped for realistic reporting
        'max_alat': np.max(np.abs(a_lat_capped)),
        'std_alat': np.std(a_lat_capped),
        'alat_violations': np.sum(np.abs(a_lat_raw) > 3.0),  # Count violations > 3 m/s²
        'alat_violation_rate': np.mean(np.abs(a_lat_raw) > 3.0) * 100,  # Percentage
        'steering_saturations': np.sum(steering_saturated),  # Constraint hits
        'max_steering_deg': np.rad2deg(np.max(np.abs(delta))),  # For debugging
    }
    
    return metrics


def compute_velocity_smoothness(history_data):
    """Compute velocity profile smoothness metrics.
    
    Metrics:
    - Velocity variance
    - Acceleration variance
    - Number of velocity oscillations (zero crossings in acceleration)
    - Speed deviation from reference
    
    Args:
        history_data: Dictionary with x, u, p_x arrays
    
    Returns:
        Dictionary of smoothness metrics
    """
    x = history_data['x']
    u = history_data['u']
    p_x = history_data['p_x']
    
    v = x[3, 0, :]
    v_ref = p_x[3, 0, :]
    a = u[0, 0, :]
    
    # Velocity tracking error
    v_error = v - v_ref
    
    # Oscillation detection (zero crossings in acceleration)
    a_sign_changes = np.sum(np.diff(np.sign(a)) != 0)
    
    metrics = {
        'velocity_variance': np.var(v),
        'acceleration_variance': np.var(a),
        'velocity_rmse': np.sqrt(np.mean(v_error**2)),
        'velocity_oscillations': a_sign_changes,
    }
    
    return metrics


def analyze_convergence(history_data, tproc_data):
    """Analyze solver convergence characteristics.
    
    Args:
        history_data: State/control history
        tproc_data: Solver performance data [iter_count, time]
    
    Returns:
        Dictionary of convergence metrics
    """
    iter_counts = tproc_data[0, 0, :]
    solve_times = tproc_data[1, 0, :]
    
    # Convergence failures (assuming max_iter = 200)
    convergence_failures = np.sum(iter_counts >= 200)
    
    metrics = {
        'mean_iterations': np.mean(iter_counts),
        'max_iterations': np.max(iter_counts),
        'mean_solve_time': np.mean(solve_times) * 1000,  # Convert to ms
        'max_solve_time': np.max(solve_times) * 1000,
        'convergence_failure_rate': (convergence_failures / len(iter_counts)) * 100,
        'time_variance': np.var(solve_times) * 1e6,  # ms²
    }
    
    return metrics


def run_curvature_study(scenario_config_path, output_dir='results/curvature_study',
                       mode='simulation'):
    """Execute complete curvature study.
    
    Args:
        scenario_config_path: Path to base scenario YAML config
        output_dir: Directory for results and figures
        mode: 'simulation' or 'carla'
    
    Returns:
        DataFrame with all results
    """
    logger.info("")
    log_section_header(logger, "CURVATURE-AWARE CONTROL STUDY")
    logger.info("  Hard vs Soft Constraints Comparison")
    logger.info("="*70)
    
    # Load base configuration
    base_config = Config(scenario_config_path)
    scenario_id = base_config.data['id']
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save study configurations
    config_df = pd.DataFrame([
        {
            'label': cfg['label'],
            'description': cfg['description'],
            'lambda_kappa': cfg['lambda_kappa'],
            'kappa_crit': cfg['kappa_crit'],
            'hard_constraint': cfg['hard_constraint'],
            'a_lat_max': cfg['a_lat_max'],
        }
        for cfg in CURVATURE_STUDIES
    ])
    config_csv_path = os.path.join(output_dir, 'configurations.csv')
    config_df.to_csv(config_csv_path, index=False)
    logger.info(f"")
    logger.info(f"Saved configuration: {config_csv_path}")

    # Run each configuration
    results = []
    for idx, curv_cfg in enumerate(CURVATURE_STUDIES):
        logger.info(f"")
        logger.info(f"[{idx+1}/{len(CURVATURE_STUDIES)}] Running: {curv_cfg['label']}")
        logger.info(f"  Description: {curv_cfg['description']}")
        
        # Create runtime modifications from curvature configuration
        runtime_mods = apply_curvature_config(curv_cfg)
        
        # Execute simulation with new run() function
        try:
            run(base_config, label=curv_cfg['label'], mode=mode, runtime_mods=runtime_mods)
            
            # Load full history for detailed metrics
            history = History(
                N=base_config.data['NMPC.internals']['N'],
                nstates=base_config.data['NMPC.internals']['nstates'],
                ncontrols=base_config.data['NMPC.internals']['ncontrols']
            )
            history.load(scenario_id, label=curv_cfg['label'])
            
            history_data = {
                'x': history.x,
                'u': history.u,
                'p_x': history.p_x,
            }
            
            # Extract basic tracking metrics
            metrics = extract_metrics_from_history(scenario_id, label=curv_cfg['label'])
            
            # Compute additional metrics
            comfort_metrics = compute_comfort_metrics(history_data)
            smoothness_metrics = compute_velocity_smoothness(history_data)
            convergence_metrics = analyze_convergence(history_data, history.tproc)
            
            # VALIDATION: Check if vehicle actually navigated
            # Hard constraints may be too restrictive and prevent turning
            x = history_data['x']
            delta = x[4, 0, :]  # Steering angles
            max_steering = np.max(np.abs(delta))
            max_alat = comfort_metrics.get('max_alat', 0)
            
            # If steering is near-zero and lateral accel is near-zero, vehicle didn't turn
            navigation_failed = (max_steering < 0.01 and max_alat < 0.1)  # <0.6° and <0.1 m/s²
            
            if navigation_failed:
                logger.warning(f"  [WARN] Navigation failure detected!")
                logger.warning(f"      Max steering: {np.rad2deg(max_steering):.2f}°, Max a_lat: {max_alat:.4f} m/s²")
                logger.warning(f"      Vehicle drove straight/stopped - did not navigate roundabout")
                
                # Mark as failure
                result = {
                    'label': curv_cfg['label'],
                    'description': curv_cfg['description'],
                    'lambda_kappa': curv_cfg['lambda_kappa'],
                    'kappa_crit': curv_cfg['kappa_crit'],
                    'hard_constraint': curv_cfg['hard_constraint'],
                    'a_lat_max': curv_cfg['a_lat_max'],
                    'convergence_failed': True,
                    'failure_message': f'Navigation failure: max_steering={np.rad2deg(max_steering):.2f}°, max_alat={max_alat:.4f}',
                }
                # Keep actual metrics but flag as failed
                result.update(metrics)
                result.update(comfort_metrics)
                result.update(smoothness_metrics)
                result.update(convergence_metrics)
            else:
                # Successful navigation
                result = {
                    'label': curv_cfg['label'],
                    'description': curv_cfg['description'],
                    'lambda_kappa': curv_cfg['lambda_kappa'],
                    'kappa_crit': curv_cfg['kappa_crit'],
                    'hard_constraint': curv_cfg['hard_constraint'],
                    'a_lat_max': curv_cfg['a_lat_max'],
                    'convergence_failed': False,  # Mark as successful
                }
                result.update(metrics)
                result.update(comfort_metrics)
                result.update(smoothness_metrics)
                result.update(convergence_metrics)
            
            results.append(result)

            if not navigation_failed:
                logger.info(f"  Mean CTE: {metrics.get('mean_cross_track_error', 0):.4f} m")
                logger.info(f"  Solver time: {convergence_metrics['mean_solve_time']:.2f} ms")
                logger.info(f"  Lateral accel violations: {comfort_metrics['alat_violation_rate']:.1f}%")
            
        except Exception as e:
            logger.error(f"  Failed: {str(e)}")
            
            # Record failure with NaN metrics
            result = {
                'label': curv_cfg['label'],
                'description': curv_cfg['description'],
                'lambda_kappa': curv_cfg['lambda_kappa'],
                'kappa_crit': curv_cfg['kappa_crit'],
                'hard_constraint': curv_cfg['hard_constraint'],
                'a_lat_max': curv_cfg['a_lat_max'],
                'convergence_failed': True,
                'failure_message': str(e)[:100],  # Truncate error message
            }
            # Fill missing metrics with NaN
            for key in ['mean_cross_track_error', 'max_cross_track_error', 
                       'mean_solver_time', 'max_solver_time', 'mean_jerk',
                       'max_alat', 'alat_violation_rate', 'velocity_variance',
                       'velocity_oscillations', 'convergence_failure_rate']:
                result[key] = np.nan
            
            results.append(result)
            continue

    # Create results DataFrame
    results_df = pd.DataFrame(results)

    # Save results
    results_csv_path = os.path.join(output_dir, 'curvature_study_results.csv')
    results_df.to_csv(results_csv_path, index=False)
    logger.info("")
    logger.info(f"Saved results: {results_csv_path}")

    # Generate comparison plots
    logger.info("")
    logger.info("Generating comparison plots...")
    plot_curvature_comparison(results_df, output_dir)

    # Print summary statistics
    logger.info("")
    log_section_header(logger, "STUDY SUMMARY")
    n_total = len(results_df)
    n_success = len(results_df[~results_df['convergence_failed']])
    n_failed = n_total - n_success
    logger.info(f"Total configurations: {n_total}")
    logger.info(f"Successful: {n_success} ({n_success/n_total*100:.1f}%)")
    logger.info(f"Failed: {n_failed} ({n_failed/n_total*100:.1f}%)")
    
    if n_failed > 0:
        logger.info("")
        logger.info("Failed configurations:")
        for _, row in results_df[results_df['convergence_failed']].iterrows():
            logger.info(f"  - {row['label']}: {row['description']}")
    
    logger.info("")
    log_section_header(logger, "CURVATURE STUDY COMPLETE")
    logger.info("")

    return results_df


def plot_curvature_comparison(results_df, output_dir):
    """Generate MDPI-compliant comparison plots for curvature study.

    Creates:
    1. Tracking accuracy comparison (4 panels with (a)-(d) labels)
    2. Comfort metrics comparison (3 panels with (a)-(c) labels)
    3. Computational performance
    4. Constraint violation rates (for hard constraints)

    Args:
        results_df: Results DataFrame
        output_dir: Output directory for figures
    """
    # Filter out failed configurations for detailed plots (but keep for summary)
    success_df = results_df[~results_df['convergence_failed']].copy()
    
    if len(success_df) == 0:
        logger.warning("No successful configurations to plot!")
        return
    
    logger.info(f"Plotting {len(success_df)}/{len(results_df)} successful configurations")
    
    # 1. Tracking accuracy comparison
    fig, axes = setup_figure(nrows=2, ncols=2, figsize=(10, 8), dpi=MDPI_DPI)
    axes = axes.flatten()

    # Add MDPI panel labels
    add_panel_labels(axes)

    labels = success_df['label'].str.replace('curv_', '').str.replace('_', '\n')

    # Cross-track error (lateral tracking error)
    ax = axes[0]
    bars = ax.bar(range(len(success_df)), success_df['mean_cross_track_error'],
                  color=[COLORS['blue'] if not hc else COLORS['red']
                        for hc in success_df['hard_constraint']],
                  alpha=0.85, edgecolor='black', linewidth=0.7)
    ax.set_xticks(range(len(success_df)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Mean Cross-Track Error (m)', fontweight='bold')
    ax.set_title('Tracking Accuracy', fontweight='bold', pad=10)
    apply_mdpi_styling(ax)

    # Velocity smoothness
    ax = axes[1]
    ax.bar(range(len(success_df)), success_df['velocity_variance'],
           color=[COLORS['blue'] if not hc else COLORS['red']
                 for hc in success_df['hard_constraint']],
           alpha=0.85, edgecolor='black', linewidth=0.7)
    ax.set_xticks(range(len(success_df)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Velocity Variance (m²/s²)', fontweight='bold')
    ax.set_title('Velocity Smoothness', fontweight='bold', pad=10)
    apply_mdpi_styling(ax)

    # Lateral acceleration violations
    ax = axes[2]
    ax.bar(range(len(success_df)), success_df['alat_violation_rate'],
           color=[COLORS['blue'] if not hc else COLORS['red']
                 for hc in success_df['hard_constraint']],
           alpha=0.85, edgecolor='black', linewidth=0.7)
    ax.set_xticks(range(len(success_df)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Violation Rate (%)', fontweight='bold')
    ax.set_title('Lateral Acceleration Violations (>3 m/s²)', fontweight='bold', pad=10)
    apply_mdpi_styling(ax)

    # Solver time
    ax = axes[3]
    ax.bar(range(len(success_df)), success_df['mean_solve_time'],
           color=[COLORS['blue'] if not hc else COLORS['red']
                 for hc in success_df['hard_constraint']],
           alpha=0.85, edgecolor='black', linewidth=0.7)
    ax.set_xticks(range(len(success_df)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Mean Solver Time (ms)', fontweight='bold')
    ax.set_title('Computational Performance', fontweight='bold', pad=10)
    apply_mdpi_styling(ax)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLORS['blue'], alpha=0.85, edgecolor='black', linewidth=0.7, label='Soft Constraint'),
        Patch(facecolor=COLORS['red'], alpha=0.85, edgecolor='black', linewidth=0.7, label='Hard Constraint')
    ]
    fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98),
              frameon=True, framealpha=0.95, edgecolor='black')

    fig.suptitle('Curvature-Aware Control: Hard vs Soft Constraints',
                fontsize=12, fontweight='bold')

    save_path = os.path.join(output_dir, 'fig_08_curvature_comparison')
    save_figure(fig, save_path)

    # 2. Detailed comfort metrics
    fig, axes = setup_figure(nrows=1, ncols=3, figsize=(12, 4), dpi=MDPI_DPI)

    # Add MDPI panel labels
    add_panel_labels(axes)

    metrics_to_plot = [
        ('max_alat', 'Max Lateral Accel. (m/s²)'),
        ('mean_jerk', 'Mean Jerk (m/s³)'),
        ('velocity_oscillations', 'Velocity Oscillations')
    ]
    
    # Recompute labels for success_df
    comfort_labels = success_df['label'].str.replace('curv_', '').str.replace('_', '\n')

    for idx, (metric, title) in enumerate(metrics_to_plot):
        ax = axes[idx]
        ax.bar(range(len(success_df)), success_df[metric],
               color=[COLORS['blue'] if not hc else COLORS['red']
                     for hc in success_df['hard_constraint']],
               alpha=0.85, edgecolor='black', linewidth=0.7)
        ax.set_xticks(range(len(success_df)))
        ax.set_xticklabels(comfort_labels, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel(title, fontweight='bold')
        ax.set_title(title, fontweight='bold', pad=10)
        apply_mdpi_styling(ax)

    fig.suptitle('Comfort Metrics Comparison', fontsize=12, fontweight='bold')
    save_path = os.path.join(output_dir, 'fig_08_comfort_metrics')
    save_figure(fig, save_path)
    
    # 3. Convergence Success Rate (all configurations including failures)
    fig, ax = setup_figure(nrows=1, ncols=1, figsize=(8, 5), dpi=MDPI_DPI)
    
    all_labels = results_df['label'].str.replace('curv_', '').str.replace('_', '\n')
    success_rate = [(0 if failed else 100) for failed in results_df['convergence_failed']]
    colors = [COLORS['red'] if failed else COLORS['green'] 
              for failed in results_df['convergence_failed']]
    
    bars = ax.bar(range(len(results_df)), success_rate, color=colors, 
                  alpha=0.85, edgecolor='black', linewidth=0.7)
    ax.set_xticks(range(len(results_df)))
    ax.set_xticklabels(all_labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Success Rate (%)', fontweight='bold')
    ax.set_title('Convergence Success Rate by Configuration', fontweight='bold', pad=10)
    ax.set_ylim([0, 110])
    ax.axhline(y=100, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    apply_mdpi_styling(ax)
    
    # Add text annotations for failures
    for i, (success, label) in enumerate(zip(success_rate, results_df['label'])):
        if success == 0:
            ax.text(i, 5, 'FAILED', ha='center', va='bottom', 
                   fontsize=8, fontweight='bold', color='white')
    
    save_path = os.path.join(output_dir, 'fig_08_convergence_success')
    save_figure(fig, save_path)

    logger.info(f"Saved: {output_dir}/fig_08_curvature_comparison.pdf")
    logger.info(f"Saved: {output_dir}/fig_08_comfort_metrics.pdf")
    logger.info(f"Saved: {output_dir}/fig_08_convergence_success.pdf")


def run_multi_scenario_study(scenarios, output_dir='results/curvature_study', mode='carla'):
    """Run curvature study across multiple scenarios.
    
    Args:
        scenarios: List of (name, path, curvature) tuples
        output_dir: Base output directory
        mode: 'simulation' or 'carla'
    
    Returns:
        Combined DataFrame with all results
    """
    all_results = []
    
    for scenario_name, scenario_path, expected_curvature in scenarios:
        logger.info("")
        logger.info("="*80)
        logger.info(f"SCENARIO: {scenario_name} (κ_mean ≈ {expected_curvature:.4f} rad/m)")
        logger.info("="*80)
        
        # Run study for this scenario
        scenario_output_dir = os.path.join(output_dir, scenario_name)
        results_df = run_curvature_study(scenario_path, output_dir=scenario_output_dir, mode=mode)
        
        # Add scenario metadata
        results_df['scenario'] = scenario_name
        results_df['scenario_curvature'] = expected_curvature
        
        all_results.append(results_df)
    
    # Combine all results
    combined_df = pd.concat(all_results, ignore_index=True)
    
    # Save combined results
    combined_csv_path = os.path.join(output_dir, 'curvature_study_all_scenarios.csv')
    combined_df.to_csv(combined_csv_path, index=False)
    logger.info("")
    logger.info(f"Saved combined results: {combined_csv_path}")
    
    # Summary by scenario and constraint type
    logger.info("")
    logger.info("="*80)
    logger.info("SUMMARY: SUCCESS RATES BY SCENARIO AND CONSTRAINT TYPE")
    logger.info("="*80)
    
    for scenario_name in combined_df['scenario'].unique():
        scenario_results = combined_df[combined_df['scenario'] == scenario_name]
        
        hard_results = scenario_results[scenario_results['hard_constraint'] == True]
        soft_results = scenario_results[scenario_results['hard_constraint'] == False]
        
        hard_success_rate = 100 * (1 - hard_results['convergence_failed'].mean())
        soft_success_rate = 100 * (1 - soft_results['convergence_failed'].mean())
        
        logger.info(f"\n{scenario_name}:")
        logger.info(f"  Hard constraints: {hard_success_rate:.0f}% success ({len(hard_results) - hard_results['convergence_failed'].sum()}/{len(hard_results)})")
        logger.info(f"  Soft penalties:   {soft_success_rate:.0f}% success ({len(soft_results) - soft_results['convergence_failed'].sum()}/{len(soft_results)})")
    
    return combined_df


if __name__ == '__main__':
    import sys
    
    # Parse command line argument for mode
    mode = 'carla'  # Default to CARLA mode for realistic physics
    if len(sys.argv) > 1:
        mode = sys.argv[1]
        if mode not in ['simulation', 'carla']:
            logger.error(f"Invalid mode: {mode}. Use 'simulation' or 'carla'")
            sys.exit(1)
    
    logger.info(f"Running curvature study in {mode.upper()} mode")
    logger.info("NOTE: CARLA mode provides realistic lateral acceleration values.")
    logger.info("      Using 3 scenarios to demonstrate curvature-dependent behavior.")
    
    # Define scenarios: (name, path, expected_mean_curvature)
    # Selected to balance path length AND proper curvature ordering
    # NOTE: Lengths reflect actual usable path after s_start/s_end truncation
    scenarios = [
        ('straight', 
         'config/sc_carla_town_03#/sc_carla_town_03_straight_0#010_10.yaml',
         0.0067),  # κ_mean = 0.0067 rad/m, Length: ~413 m (s_start=200 truncation)
        
        ('intersection', 
         'config/sc_carla_town_03#/sc_carla_town_03_intersection_g#010_10.yaml',
         0.0288),  # κ_mean = 0.0288 rad/m, Length: ~127 m
        
        ('roundabout', 
         'config/sc_carla_town_03#/sc_carla_town_03_roundabout_b#010_10.yaml',
         0.2247),  # κ_mean = 0.2247 rad/m, Length: ~195 m
    ]
    
    # Validate all scenario paths exist
    missing = []
    for name, path, _ in scenarios:
        if not os.path.exists(path):
            logger.error(f"Scenario config not found: {path}")
            missing.append(name)
    
    if missing:
        logger.error(f"Missing scenarios: {', '.join(missing)}")
        logger.error("Please adjust paths or run from project root (sc.3/)")
        sys.exit(1)
    
    # Run multi-scenario study
    results = run_multi_scenario_study(scenarios, mode=mode)
    
    logger.info("")
    logger.info("="*80)
    logger.info("STUDY COMPLETE!")
    logger.info("="*80)
    logger.info(f"Total experiments: {len(results)}")
    logger.info(f"Scenarios: {len(scenarios)}")
    logger.info(f"Configurations per scenario: {len(CURVATURE_STUDIES)}")
    logger.info("")
    logger.info("Results saved in: results/curvature_study/")
    logger.info("  • Individual scenario subdirectories")
    logger.info("  • Combined results: curvature_study_all_scenarios.csv")