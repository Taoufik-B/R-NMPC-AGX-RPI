"""
Maximum Velocity Study
Tests controller performance at different target velocities across key scenarios

This script:
1. Tests multiple velocity targets: v_ref ∈ {5, 8, 10, 12, 15, 18, 20} m/s
2. Runs on 3 key scenarios: straight_0, intersection_g, roundabout_r
3. Executes in CARLA mode for realistic physics
4. Generates comprehensive plots for each scenario showing:
   - Velocity profile (actual vs target)
   - Cross-track error (CTE)
   - Heading error
   - Acceleration effort
   - Steering effort
   - Solver time
   - Path completion percentage

Expected insights:
- Maximum safe velocity for each scenario type (breaking point)
- Trade-offs between speed and tracking accuracy
- Computational feasibility at high speeds (up to 35 m/s)
- Scenario-specific velocity limits (straight vs curved paths)
- Controller degradation patterns as velocity increases

Usage:
    python scripts/run_max_velocity_study.py
"""

import subprocess
import argparse
import time
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import matplotlib.gridspec as gridspec

# Scenarios for velocity study
SCENARIOS = [
    ('sc_carla_town_03_straight_0#010_10', 'straight_0', 410.09),
    ('sc_carla_town_03_intersection_g#010_10', 'intersection_g', 117.50),
    ('sc_carla_town_03_roundabout_r#010_10', 'roundabout_r', 143.75)
]

# Velocity targets to test (m/s) - from 8 to 35 m/s to find breaking point
VELOCITY_TARGETS = [8.0, 10.0, 12.0, 15.0, 18.0, 20.0, 22.0, 25.0, 28.0, 30.0, 32.0, 35.0]

def parse_output(stdout):
    """Extract metrics from main_nmpc.py output"""
    metrics = {}
    
    # Distance traveled
    match = re.search(r'Distance traveled:\s*(\d+\.?\d*)m', stdout)
    if match:
        metrics['distance_traveled'] = float(match.group(1))
    
    # Final velocity
    match = re.search(r'Final velocity:\s*(\d+\.?\d*)m/s', stdout)
    if match:
        metrics['final_velocity'] = float(match.group(1))
    
    # Cross-track error
    match = re.search(r'Cross-track error \(CTE\): mean=(\d+\.?\d*)m, max=(\d+\.?\d*)m', stdout)
    if match:
        metrics['cte_mean'] = float(match.group(1))
        metrics['cte_max'] = float(match.group(2))
    
    # Along-track error
    match = re.search(r'Along-track error \(ATE\): mean=(\d+\.?\d*)m, max=(\d+\.?\d*)m', stdout)
    if match:
        metrics['ate_mean'] = float(match.group(1))
        metrics['ate_max'] = float(match.group(2))
    
    # Heading error (radians)
    match = re.search(r'Heading error:\s+mean=(\d+\.?\d*)rad, max=(\d+\.?\d*)rad', stdout)
    if match:
        metrics['heading_error_mean'] = float(match.group(1))
        metrics['heading_error_max'] = float(match.group(2))
    
    # Average solver time
    match = re.search(r'Average solver time:\s*(\d+\.?\d*)ms', stdout)
    if match:
        metrics['avg_solver_time'] = float(match.group(1))
    
    # Max solver time
    match = re.search(r'Max solver time:\s*(\d+\.?\d*)ms', stdout)
    if match:
        metrics['max_solver_time'] = float(match.group(1))
    
    # Control efforts
    match = re.search(r'Control effort: acc_mean=(\d+\.?\d*)m/s², steer_mean=(\d+\.?\d*)rad', stdout)
    if match:
        metrics['acc_mean'] = float(match.group(1))
        metrics['steer_mean'] = float(match.group(2))
    
    return metrics


def run_velocity_test(scenario_full, scenario_short, v_target, timeout=180):
    """Run single velocity test"""
    print(f"  v={v_target:5.1f}m/s: ", end='', flush=True)
    
    # Create label to avoid overwriting history files
    label = f"vel_{int(v_target):02d}ms_carla"
    
    cmd = [
        '/home/taoufik/projects/_phd/R-NMPC-AGX-RPI/.venv/bin/python',
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario_full,
        '--mode', 'carla',
        '--v-ref', str(v_target),
        '--label', label
    ]
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd='/home/taoufik/projects/_phd/R-NMPC-AGX-RPI/sc.3'
        )
        
        elapsed = time.time() - start_time
        
        # Parse output
        metrics = parse_output(result.stdout)
        
        if metrics and 'distance_traveled' in metrics:
            # Check if test was successful (completed path)
            completion = (metrics['distance_traveled'] / 
                         {'straight_0': 410.09, 'intersection_g': 117.50, 'roundabout_r': 143.75}[scenario_short]) * 100
            
            success = completion >= 95.0
            
            status = '[OK]' if success else '[WARN]'
            print(f"{status} dist={metrics['distance_traveled']:6.1f}m ({completion:5.1f}%) "
                  f"CTE={metrics.get('cte_mean', 0):.3f}m solver={metrics.get('avg_solver_time', 0):.1f}ms ({elapsed:.1f}s)")
            
            return {
                'scenario': scenario_short,
                'v_target': v_target,
                'success': success,
                'completion_pct': completion,
                'elapsed_time': elapsed,
                'label': label,
                **metrics
            }
        else:
            print(f"[FAIL] FAIL (no metrics)")
            return {
                'scenario': scenario_short,
                'v_target': v_target,
                'success': False,
                'completion_pct': 0.0,
                'elapsed_time': elapsed,
                'label': label
            }
    
    except subprocess.TimeoutExpired:
        print(f"[FAIL] TIMEOUT")
        return {
            'scenario': scenario_short,
            'v_target': v_target,
            'success': False,
            'completion_pct': 0.0,
            'elapsed_time': timeout,
            'label': f"vel_{int(v_target):02d}ms_carla"
        }
    except Exception as e:
        print(f"[FAIL] ERROR: {str(e)[:40]}")
        return {
            'scenario': scenario_short,
            'v_target': v_target,
            'success': False,
            'completion_pct': 0.0,
            'elapsed_time': 0.0,
            'label': f"vel_{int(v_target):02d}ms_carla"
        }


def load_history_data(scenario_id, label):
    """Load detailed history data for plotting"""
    try:
        x = np.load(f'data/histories/x_{scenario_id}_{label}.npy')
        u = np.load(f'data/histories/u_{scenario_id}_{label}.npy')
        p_x = np.load(f'data/histories/p_x_{scenario_id}_{label}.npy')
        tproc = np.load(f'data/histories/tproc_{scenario_id}_{label}.npy')
        
        # Extract time series
        n_steps = x.shape[2]
        dt = 0.1  # Default timestep
        time = np.arange(n_steps) * dt
        
        # State variables
        pos_x = x[0, 0, :]
        pos_y = x[1, 0, :]
        yaw = x[2, 0, :]
        velocity = x[3, 0, :]
        
        # Reference trajectory
        ref_x = p_x[0, 0, :]
        ref_y = p_x[1, 0, :]
        ref_yaw = p_x[2, 0, :]
        ref_v = p_x[3, 0, :]
        
        # Control inputs
        acceleration = u[0, 0, :]
        steering = u[1, 0, :]
        
        # Solver time
        solver_time = tproc[1, 0, :]
        
        # Compute errors
        dx = pos_x - ref_x
        dy = pos_y - ref_y
        
        # Cross-track error (perpendicular to reference path)
        cte = -dx * np.sin(ref_yaw) + dy * np.cos(ref_yaw)
        
        # Heading error (wrapped to [-pi, pi])
        heading_error = np.arctan2(np.sin(yaw - ref_yaw), np.cos(yaw - ref_yaw))
        
        # Velocity error
        velocity_error = velocity - ref_v
        
        return {
            'time': time,
            'pos_x': pos_x,
            'pos_y': pos_y,
            'velocity': velocity,
            'ref_v': ref_v,
            'cte': cte,
            'heading_error': heading_error,
            'velocity_error': velocity_error,
            'acceleration': acceleration,
            'steering': steering,
            'solver_time': solver_time,
            'success': True
        }
    except Exception as e:
        print(f"    Warning: Could not load history for {label}: {e}")
        return None


def plot_scenario_results(scenario_short, results_df, output_dir):
    """Generate comprehensive plots for a scenario across all velocities"""
    
    scenario_data = results_df[results_df['scenario'] == scenario_short].copy()
    # Filter out skipped tests (if 'skipped' column exists)
    if 'skipped' in scenario_data.columns:
        scenario_data = scenario_data[scenario_data['skipped'] != True].copy()
    scenario_data = scenario_data.sort_values('v_target')
    
    if scenario_data.empty:
        print(f"  No data for {scenario_short}")
        return
    
    print(f"\n  Generating plots for {scenario_short}...")
    
    # Find breaking point (first failure after successes)
    breaking_point = None
    successful_velocities = scenario_data[scenario_data['success'] == True]['v_target'].values
    if len(successful_velocities) > 0:
        max_success_v = successful_velocities.max()
        failed_after_success = scenario_data[(scenario_data['v_target'] > max_success_v) & 
                                             (scenario_data['success'] == False)]
        if not failed_after_success.empty:
            breaking_point = failed_after_success['v_target'].min()
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.35, wspace=0.3)
    
    # Get scenario ID
    scenario_id_map = {
        'straight_0': 'sc_carla_town_03_straight_0#010_10',
        'intersection_g': 'sc_carla_town_03_intersection_g#010_10',
        'roundabout_r': 'sc_carla_town_03_roundabout_r#010_10'
    }
    scenario_id = scenario_id_map[scenario_short]
    
    # Load detailed history for successful runs
    history_data = {}
    for _, row in scenario_data.iterrows():
        if row['success'] and 'label' in row:
            data = load_history_data(scenario_id, row['label'])
            if data:
                history_data[row['v_target']] = data
    
    # Color scheme
    colors = plt.cm.viridis(np.linspace(0, 1, len(VELOCITY_TARGETS)))
    
    # Plot 1: Completion percentage vs target velocity
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(scenario_data['v_target'], scenario_data['completion_pct'], 'o-', linewidth=2, markersize=8)
    ax1.axhline(y=100, color='green', linestyle='--', alpha=0.5, label='100% completion')
    ax1.axhline(y=95, color='orange', linestyle='--', alpha=0.5, label='95% threshold')
    
    # Mark breaking point if found
    if breaking_point is not None:
        ax1.axvline(x=breaking_point, color='red', linestyle=':', linewidth=2, alpha=0.7, label=f'Breaking point: {breaking_point:.0f} m/s')
    
    ax1.set_xlabel('Target Velocity (m/s)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Path Completion (%)', fontsize=11, fontweight='bold')
    ax1.set_title(f'{scenario_short.upper()}: Path Completion vs Velocity', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)
    
    # Plot 2: Cross-track error vs target velocity
    ax2 = fig.add_subplot(gs[0, 1])
    successful_runs = scenario_data[scenario_data['success'] == True]
    if not successful_runs.empty:
        ax2.plot(successful_runs['v_target'], successful_runs['cte_mean'], 'o-', 
                label='Mean CTE', linewidth=2, markersize=8, color='blue')
        ax2.plot(successful_runs['v_target'], successful_runs['cte_max'], 's--', 
                label='Max CTE', linewidth=2, markersize=6, color='red', alpha=0.7)
        ax2.set_xlabel('Target Velocity (m/s)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Cross-Track Error (m)', fontsize=11, fontweight='bold')
        ax2.set_title(f'{scenario_short.upper()}: Tracking Error', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=9)
    
    # Plot 3: Velocity time series
    ax3 = fig.add_subplot(gs[1, :])
    if history_data:
        for i, (v_target, data) in enumerate(sorted(history_data.items())):
            if data and data['success']:
                ax3.plot(data['time'], data['velocity'], label=f'v_ref={v_target:.0f}m/s', 
                        linewidth=1.5, color=colors[VELOCITY_TARGETS.index(v_target)])
        ax3.set_xlabel('Time (s)', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Velocity (m/s)', fontsize=11, fontweight='bold')
        ax3.set_title(f'{scenario_short.upper()}: Velocity Profiles', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.legend(fontsize=8, ncol=len(history_data), loc='upper right')
    
    # Plot 4: CTE time series
    ax4 = fig.add_subplot(gs[2, 0])
    if history_data:
        for i, (v_target, data) in enumerate(sorted(history_data.items())):
            if data and data['success']:
                ax4.plot(data['time'], data['cte'], label=f'{v_target:.0f}m/s', 
                        linewidth=1.5, color=colors[VELOCITY_TARGETS.index(v_target)])
        ax4.set_xlabel('Time (s)', fontsize=11, fontweight='bold')
        ax4.set_ylabel('Cross-Track Error (m)', fontsize=11, fontweight='bold')
        ax4.set_title(f'{scenario_short.upper()}: CTE Over Time', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        ax4.legend(fontsize=8, ncol=2)
    
    # Plot 5: Heading error time series
    ax5 = fig.add_subplot(gs[2, 1])
    if history_data:
        for i, (v_target, data) in enumerate(sorted(history_data.items())):
            if data and data['success']:
                ax5.plot(data['time'], np.degrees(data['heading_error']), 
                        label=f'{v_target:.0f}m/s', linewidth=1.5, 
                        color=colors[VELOCITY_TARGETS.index(v_target)])
        ax5.set_xlabel('Time (s)', fontsize=11, fontweight='bold')
        ax5.set_ylabel('Heading Error (deg)', fontsize=11, fontweight='bold')
        ax5.set_title(f'{scenario_short.upper()}: Heading Error', fontsize=12, fontweight='bold')
        ax5.grid(True, alpha=0.3)
        ax5.legend(fontsize=8, ncol=2)
    
    # Plot 6: Acceleration effort
    ax6 = fig.add_subplot(gs[3, 0])
    if history_data:
        for i, (v_target, data) in enumerate(sorted(history_data.items())):
            if data and data['success']:
                ax6.plot(data['time'], data['acceleration'], label=f'{v_target:.0f}m/s', 
                        linewidth=1.5, color=colors[VELOCITY_TARGETS.index(v_target)])
        ax6.set_xlabel('Time (s)', fontsize=11, fontweight='bold')
        ax6.set_ylabel('Acceleration (m/s²)', fontsize=11, fontweight='bold')
        ax6.set_title(f'{scenario_short.upper()}: Acceleration Effort', fontsize=12, fontweight='bold')
        ax6.grid(True, alpha=0.3)
        ax6.legend(fontsize=8, ncol=2)
    
    # Plot 7: Solver time statistics
    ax7 = fig.add_subplot(gs[3, 1])
    if not successful_runs.empty:
        ax7.bar(successful_runs['v_target'], successful_runs['avg_solver_time'], 
               width=1.5, alpha=0.7, label='Avg Solver Time')
        if 'max_solver_time' in successful_runs.columns:
            ax7.scatter(successful_runs['v_target'], successful_runs['max_solver_time'], 
                       color='red', marker='x', s=100, label='Max Solver Time')
        ax7.axhline(y=100, color='red', linestyle='--', alpha=0.5, label='100ms (10Hz limit)')
        ax7.set_xlabel('Target Velocity (m/s)', fontsize=11, fontweight='bold')
        ax7.set_ylabel('Solver Time (ms)', fontsize=11, fontweight='bold')
        ax7.set_title(f'{scenario_short.upper()}: Computational Performance', fontsize=12, fontweight='bold')
        ax7.grid(True, alpha=0.3)
        ax7.legend(fontsize=9)
    
    # Overall title
    title = f'Maximum Velocity Study: {scenario_short.upper()}'
    if breaking_point is not None:
        max_v = successful_velocities.max() if len(successful_velocities) > 0 else 0
        title += f' (Max: {max_v:.0f} m/s, Breaking: {breaking_point:.0f} m/s)'
    else:
        max_v = successful_velocities.max() if len(successful_velocities) > 0 else 0
        title += f' (Max: {max_v:.0f} m/s)'
    
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    
    # Save figure
    plot_path = output_dir / f'velocity_study_{scenario_short}.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    [OK] Saved: {plot_path}")


def generate_summary_plots(results_df, output_dir):
    """Generate summary plots across all scenarios"""
    
    print("\n  Generating summary plots...")
    
    # Create summary figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Maximum Velocity Study: Cross-Scenario Summary', 
                fontsize=14, fontweight='bold')
    
    scenarios = results_df['scenario'].unique()
    colors_map = {'straight_0': 'blue', 'intersection_g': 'green', 'roundabout_r': 'red'}
    markers_map = {'straight_0': 'o', 'intersection_g': 's', 'roundabout_r': '^'}
    
    # Plot 1: Completion vs velocity
    ax1 = axes[0, 0]
    for scenario in scenarios:
        data = results_df[results_df['scenario'] == scenario]
        ax1.plot(data['v_target'], data['completion_pct'], 
                marker=markers_map[scenario], label=scenario, 
                linewidth=2, markersize=8, color=colors_map[scenario])
    ax1.axhline(y=100, color='black', linestyle='--', alpha=0.3)
    ax1.axhline(y=95, color='gray', linestyle='--', alpha=0.3)
    ax1.set_xlabel('Target Velocity (m/s)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Path Completion (%)', fontsize=11, fontweight='bold')
    ax1.set_title('Path Completion vs Velocity', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)
    
    # Plot 2: Mean CTE vs velocity
    ax2 = axes[0, 1]
    for scenario in scenarios:
        data = results_df[(results_df['scenario'] == scenario) & (results_df['success'] == True)]
        if not data.empty:
            ax2.plot(data['v_target'], data['cte_mean'], 
                    marker=markers_map[scenario], label=scenario, 
                    linewidth=2, markersize=8, color=colors_map[scenario])
    ax2.set_xlabel('Target Velocity (m/s)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Mean CTE (m)', fontsize=11, fontweight='bold')
    ax2.set_title('Tracking Accuracy vs Velocity', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9)
    
    # Plot 3: Solver time vs velocity
    ax3 = axes[1, 0]
    for scenario in scenarios:
        data = results_df[(results_df['scenario'] == scenario) & (results_df['success'] == True)]
        if not data.empty:
            ax3.plot(data['v_target'], data['avg_solver_time'], 
                    marker=markers_map[scenario], label=scenario, 
                    linewidth=2, markersize=8, color=colors_map[scenario])
    ax3.axhline(y=100, color='red', linestyle='--', alpha=0.5, label='100ms (RT limit)')
    ax3.set_xlabel('Target Velocity (m/s)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Avg Solver Time (ms)', fontsize=11, fontweight='bold')
    ax3.set_title('Computational Cost vs Velocity', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=9)
    
    # Plot 4: Success rate per scenario
    ax4 = axes[1, 1]
    success_rates = []
    for scenario in scenarios:
        data = results_df[results_df['scenario'] == scenario]
        success_rate = (data['success'].sum() / len(data)) * 100
        success_rates.append(success_rate)
    
    bars = ax4.bar(range(len(scenarios)), success_rates, 
                   color=[colors_map[s] for s in scenarios], alpha=0.7)
    ax4.set_xticks(range(len(scenarios)))
    ax4.set_xticklabels(scenarios, fontsize=10)
    ax4.set_ylabel('Success Rate (%)', fontsize=11, fontweight='bold')
    ax4.set_title('Success Rate by Scenario', fontsize=12, fontweight='bold')
    ax4.set_ylim([0, 105])
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, rate) in enumerate(zip(bars, success_rates)):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{rate:.0f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    plot_path = output_dir / 'velocity_study_summary.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    [OK] Saved: {plot_path}")


def main():
    parser = argparse.ArgumentParser(description='Maximum Velocity Study')
    parser.add_argument('--velocities', nargs='+', type=float,
                       help='Specific velocities to test (default: 8-35 m/s range)')
    parser.add_argument('--scenarios', nargs='+',
                       help='Specific scenarios to test (default: all 3)')
    parser.add_argument('--stop-on-fail', type=int, default=2,
                       help='Stop testing higher velocities after N consecutive failures (default: 2)')
    args = parser.parse_args()
    
    # Select velocities
    velocities = args.velocities if args.velocities else VELOCITY_TARGETS
    
    # Select scenarios
    if args.scenarios:
        selected = [s for s in SCENARIOS if s[1] in args.scenarios]
    else:
        selected = SCENARIOS
    
    print()
    print('='*100)
    print(' '*30 + 'MAXIMUM VELOCITY STUDY')
    print('='*100)
    print(f"Mode: CARLA (Hardware-in-Loop)")
    print(f"Scenarios: {', '.join([s[1] for s in selected])}")
    print(f"Velocity range: {min(velocities):.0f} - {max(velocities):.0f} m/s ({len(velocities)} targets)")
    print(f"Stop on {args.stop_on_fail} consecutive failures")
    print(f"Maximum tests: {len(selected) * len(velocities)}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print('='*100)
    print()
    
    results = []
    total_start = time.time()
    
    for idx, (scenario_full, scenario_short, expected_dist) in enumerate(selected, 1):
        print(f"[{idx}/{len(selected)}] {scenario_short:<18} (path: {expected_dist:>7.2f}m)")
        print(f"{'─'*100}")
        
        consecutive_failures = 0
        scenario_max_velocity = 0
        
        for v_target in velocities:
            result = run_velocity_test(scenario_full, scenario_short, v_target)
            results.append(result)
            
            # Track consecutive failures to stop early
            if result['success']:
                consecutive_failures = 0
                scenario_max_velocity = v_target
            else:
                consecutive_failures += 1
            
            # Stop testing higher velocities if we've failed too many times
            if consecutive_failures >= args.stop_on_fail:
                print(f"  [WARN] Stopping velocity tests for {scenario_short} (max safe velocity: {scenario_max_velocity:.0f} m/s)")
                # Fill remaining velocities as not tested
                remaining_velocities = [v for v in velocities if v > v_target]
                for v_remaining in remaining_velocities:
                    results.append({
                        'scenario': scenario_short,
                        'v_target': v_remaining,
                        'success': False,
                        'completion_pct': 0.0,
                        'elapsed_time': 0.0,
                        'label': f"vel_{int(v_remaining):02d}ms_carla",
                        'skipped': True
                    })
                break
        
        print()
    
    total_elapsed = time.time() - total_start
    
    # Save raw results
    results_df = pd.DataFrame(results)
    output_dir = Path('results/velocity_study')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = output_dir / f'max_velocity_results_{timestamp}.csv'
    results_df.to_csv(results_file, index=False)
    
    # Print summary
    print()
    print('='*100)
    print(' '*35 + 'STUDY SUMMARY')
    print('='*100)
    print()
    
    # Filter out skipped tests
    tested_results = [r for r in results if not r.get('skipped', False)]
    success_rate = (sum(1 for r in tested_results if r['success']) / len(tested_results)) * 100 if tested_results else 0
    
    print(f"OVERALL STATISTICS:")
    print(f"   Tests performed: {len(tested_results)}/{len(results)}")
    print(f"   Success rate: {success_rate:.1f}%")
    print(f"   Total time: {total_elapsed/60:.1f} minutes")
    print()
    
    # Per-scenario summary with max velocity achieved
    print(f"PER-SCENARIO SUMMARY:")
    print()
    print(f"{'Scenario':<18} {'Tests':<8} {'Success':<10} {'Max Velocity':<15} {'CTE @ Max':<12} {'Status'}")
    print('─'*100)
    
    for scenario_short in sorted(set([r['scenario'] for r in results])):
        scenario_data = [r for r in results if r['scenario'] == scenario_short and not r.get('skipped', False)]
        if not scenario_data:
            continue
            
        scenario_success = sum(1 for r in scenario_data if r['success'])
        scenario_total = len(scenario_data)
        scenario_rate = (scenario_success / scenario_total) * 100 if scenario_total > 0 else 0
        
        # Find max successful velocity
        successful_runs = [r for r in scenario_data if r['success']]
        if successful_runs:
            max_v = max(r['v_target'] for r in successful_runs)
            max_v_data = next(r for r in successful_runs if r['v_target'] == max_v)
            status = '[OK]' if scenario_rate == 100 else ('[WARN]' if scenario_rate >= 50 else '[FAIL]')
            print(f"{scenario_short:<18} {scenario_total:<8} {scenario_success}/{scenario_total} ({scenario_rate:>5.1f}%)  "
                  f"{max_v:>5.0f} m/s         {max_v_data.get('cte_mean', 0):>6.3f}m     {status}")
        else:
            print(f"{scenario_short:<18} {scenario_total:<8} {scenario_success}/{scenario_total} ({scenario_rate:>5.1f}%)  "
                  f"{'NONE':<15} {'N/A':<12} [FAIL]")
    
    print()
    print('─'*100)
    print('Legend: [OK] All passed | [WARN] Partially passed | [FAIL] All failed')
    print()
    
    # Generate plots
    print('='*100)
    print(' '*35 + 'GENERATING PLOTS')
    print('='*100)
    
    # Per-scenario detailed plots
    for scenario_short in results_df['scenario'].unique():
        plot_scenario_results(scenario_short, results_df, output_dir)
    
    # Summary plots
    generate_summary_plots(results_df, output_dir)
    
    print()
    print('='*100)
    print(f"[OK] Study complete!")
    print(f"Results saved to: {results_file}")
    print(f"Plots saved to: {output_dir}/")
    print('='*100)
    print()


if __name__ == '__main__':
    main()
