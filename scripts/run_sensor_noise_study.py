"""
Experiment 1c: Sensor Noise Study
Tests ISS property with measurement uncertainties

This script:
1. Runs each scenario with different sensor noise levels: σ ∈ {0, 0.05, 0.1, 0.15} m
2. Applies Gaussian noise to position (x, y) and heading (ψ) measurements
3. Collects tracking error metrics for each run
4. Computes ISS gain: γ = ||e||_∞ / ||d||_∞
5. Generates Figure 8(c): RMSE vs sensor noise
6. Exports Table 12 data (rows 5-6)

Expected behavior: ISS gain should remain bounded for realistic noise levels

Usage:
    python scripts/run_sensor_noise_study.py --mode simulation
    python scripts/run_sensor_noise_study.py --mode carla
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

# Scenarios from Phase 3 baseline validation
SCENARIOS = [
    ('sc_carla_town_03_straight_0#010_10', 'straight_0', 410.09),
    ('sc_carla_town_03_intersection_g#010_10', 'intersection_g', 117.50),
    ('sc_carla_town_03_intersection_b#010_10', 'intersection_b', 98.36),
    ('sc_carla_town_03_intersection_r#010_10', 'intersection_r', 31.93),
    ('sc_carla_town_03_roundabout_g#010_10', 'roundabout_g', 92.25),
    ('sc_carla_town_03_roundabout_b#010_10', 'roundabout_b', 173.98),
    ('sc_carla_town_03_roundabout_r#010_10', 'roundabout_r', 143.75)
]

# Sensor noise standard deviations to test (meters)
SENSOR_NOISE_LEVELS = [0.0, 0.05, 0.1, 0.15]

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
    
    return metrics


def run_experiment(scenario_full, scenario_short, mode, sigma, timeout=120):
    """Run single experiment with specified sensor noise"""
    print(f"  σ={sigma:>5.2f}m: ", end='', flush=True)
    
    # Create label to avoid overwriting history files
    label = f"sensor_sigma{sigma:.2f}".replace('.', 'p')
    
    cmd = [
        '/home/taoufik/projects/_phd/R-NMPC-AGX-RPI/.venv/bin/python',
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario_full,
        '--mode', mode,
        '--sensor-noise', str(sigma),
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
        
        if metrics:
            print(f"[OK] CTE={metrics.get('cte_mean', 0):.3f}m ({elapsed:.1f}s)")
            return {
                'scenario': scenario_short,
                'sensor_noise': sigma,
                'success': True,
                'elapsed_time': elapsed,
                **metrics
            }
        else:
            print(f"[FAIL] FAIL (no metrics)")
            return {
                'scenario': scenario_short,
                'sensor_noise': sigma,
                'success': False,
                'elapsed_time': elapsed
            }
    
    except subprocess.TimeoutExpired:
        print(f"[FAIL] TIMEOUT")
        return {
            'scenario': scenario_short,
            'sensor_noise': sigma,
            'success': False,
            'elapsed_time': timeout
        }
    except Exception as e:
        print(f"[FAIL] ERROR: {str(e)[:40]}")
        return {
            'scenario': scenario_short,
            'sensor_noise': sigma,
            'success': False,
            'elapsed_time': 0.0
        }


def compute_iss_gain(results_df, scenario):
    """
    Compute ISS gain γ = ||e||_∞ / ||d||_∞
    where e is tracking error and d is sensor noise magnitude
    """
    scenario_data = results_df[results_df['scenario'] == scenario]
    
    # Baseline (no disturbance)
    baseline = scenario_data[scenario_data['sensor_noise'] == 0.0]
    if baseline.empty:
        return None
    
    baseline_error = baseline.iloc[0]['cte_max']
    
    # For each disturbance level
    iss_gains = []
    for _, row in scenario_data[scenario_data['sensor_noise'] > 0].iterrows():
        sigma = row['sensor_noise']
        error_with_disturbance = row['cte_max']
        
        # ISS gain: γ = (e_disturbed - e_baseline) / ||d||_∞
        # For Gaussian noise N(0, σ), practical worst-case ||d||_∞ ≈ 3σ (99.7% bound)
        delta_error = error_with_disturbance - baseline_error
        iss_gain = delta_error / (3 * sigma)  # Using 3-sigma bound
        
        iss_gains.append({
            'scenario': scenario,
            'sensor_noise': sigma,
            'baseline_error': baseline_error,
            'perturbed_error': error_with_disturbance,
            'delta_error': delta_error,
            'iss_gain': iss_gain
        })
    
    return pd.DataFrame(iss_gains)


def generate_figure_8c(results_df, output_dir):
    """Generate Figure 8(c): RMSE vs Sensor Noise"""
    plt.figure(figsize=(8, 6))
    
    # Group by scenario type
    scenario_types = {
        'Straight': ['straight_0'],
        'Intersection': ['intersection_g', 'intersection_b', 'intersection_r'],
        'Roundabout': ['roundabout_g', 'roundabout_b', 'roundabout_r']
    }
    
    colors = {'Straight': 'blue', 'Intersection': 'green', 'Roundabout': 'red'}
    
    for type_name, scenarios in scenario_types.items():
        type_data = results_df[results_df['scenario'].isin(scenarios)]
        
        # Compute mean and std for each σ
        grouped = type_data.groupby('sensor_noise').agg({
            'cte_mean': ['mean', 'std'],
            'cte_max': ['mean', 'std']
        }).reset_index()
        
        noise_vals = grouped['sensor_noise']
        cte_mean = grouped['cte_mean']['mean']
        cte_std = grouped['cte_mean']['std']
        
        plt.errorbar(noise_vals, cte_mean, yerr=cte_std, 
                    marker='o', label=type_name, color=colors[type_name],
                    capsize=5, linewidth=2, markersize=8)
    
    plt.xlabel('Sensor Noise σ (m)', fontsize=12)
    plt.ylabel('Mean Cross-Track Error (m)', fontsize=12)
    plt.title('ISS Validation: Sensor Noise', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    figure_path = output_dir / 'figure_8c_sensor_noise.png'
    plt.savefig(figure_path, dpi=300, bbox_inches='tight')
    print(f"\nFigure 8(c) saved: {figure_path}")
    plt.close()


def generate_table_12_rows(iss_gains_df, output_dir):
    """Generate Table 12 rows 5-6 (sensor noise results)"""
    
    # Row 5: σ = 0.05m
    row5_data = iss_gains_df[iss_gains_df['sensor_noise'] == 0.05]
    if not row5_data.empty:
        gamma_mean = row5_data['iss_gain'].mean()
        gamma_std = row5_data['iss_gain'].std()
        print(f"\nTable 12 Row 5 (σ = 0.05m):")
        print(f"   ISS Gain γ: {gamma_mean:.3f} ± {gamma_std:.3f}")
    
    # Row 6: σ = 0.1m
    row6_data = iss_gains_df[iss_gains_df['sensor_noise'] == 0.1]
    if not row6_data.empty:
        gamma_mean = row6_data['iss_gain'].mean()
        gamma_std = row6_data['iss_gain'].std()
        print(f"\nTable 12 Row 6 (σ = 0.1m):")
        print(f"   ISS Gain γ: {gamma_mean:.3f} ± {gamma_std:.3f}")
    
    # Save full table data
    table_path = output_dir / 'table_12_sensor_noise_rows.csv'
    summary = iss_gains_df.groupby('sensor_noise').agg({
        'iss_gain': ['mean', 'std', 'min', 'max']
    }).reset_index()
    summary.to_csv(table_path, index=False)
    print(f"\nTable 12 data saved: {table_path}")


def main():
    parser = argparse.ArgumentParser(description='ISS Experiment 1c: Sensor Noise Study')
    parser.add_argument('--mode', choices=['simulation', 'carla'], default='simulation',
                       help='Execution mode')
    parser.add_argument('--scenarios', nargs='+', 
                       help='Specific scenarios to test (default: all)')
    args = parser.parse_args()
    
    # Select scenarios
    if args.scenarios:
        selected = [s for s in SCENARIOS if s[1] in args.scenarios]
    else:
        selected = SCENARIOS
    
    print()
    print('='*100)
    print(' '*30 + 'ISS EXPERIMENT 1c: SENSOR NOISE')
    print('='*100)
    print(f"Mode: {args.mode.upper()}")
    print(f"Scenarios: {len(selected)}")
    print(f"Sensor noise levels: {SENSOR_NOISE_LEVELS}")
    print(f"Total tests: {len(selected) * len(SENSOR_NOISE_LEVELS)}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print('='*100)
    print()
    
    results = []
    total_start = time.time()
    
    for idx, (scenario_full, scenario_short, expected_dist) in enumerate(selected, 1):
        print(f"[{idx}/{len(selected)}] {scenario_short:<18} (path: {expected_dist:>7.2f}m)")
        
        for sigma in SENSOR_NOISE_LEVELS:
            result = run_experiment(scenario_full, scenario_short, args.mode, sigma)
            results.append(result)
        
        print()
    
    total_elapsed = time.time() - total_start
    
    # Save raw results
    results_df = pd.DataFrame(results)
    output_dir = Path('results/iss_experiments/experiment_1c')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = output_dir / f'sensor_noise_results_{args.mode}_{timestamp}.csv'
    results_df.to_csv(results_file, index=False)
    
    # Compute ISS gains
    iss_gains_list = []
    for scenario_short in results_df['scenario'].unique():
        gains = compute_iss_gain(results_df, scenario_short)
        if gains is not None:
            iss_gains_list.append(gains)
    
    if iss_gains_list:
        iss_gains_df = pd.concat(iss_gains_list, ignore_index=True)
        gains_file = output_dir / f'iss_gains_{args.mode}_{timestamp}.csv'
        iss_gains_df.to_csv(gains_file, index=False)
    
    # Print summary
    print()
    print('='*100)
    print(' '*35 + 'EXPERIMENT SUMMARY')
    print('='*100)
    print()
    
    success_rate = results_df['success'].sum() / len(results_df) * 100
    print(f"OVERALL STATISTICS:")
    print(f"   Total tests: {len(results_df)}")
    print(f"   Success rate: {success_rate:.1f}%")
    print(f"   Total time: {total_elapsed/60:.1f} minutes")
    print()
    
    # Generate figures and tables
    if success_rate > 80:
        generate_figure_8c(results_df, output_dir)
        if iss_gains_list:
            generate_table_12_rows(iss_gains_df, output_dir)
    else:
        print("[WARN] Low success rate - skipping figure generation")
    
    print()
    print(f"Raw results saved: {results_file}")
    if iss_gains_list:
        print(f"ISS gains saved: {gains_file}")
    print('='*100)
    print()


if __name__ == '__main__':
    main()
