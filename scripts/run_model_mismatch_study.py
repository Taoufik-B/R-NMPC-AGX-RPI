"""
Experiment 1b: Model Mismatch Study
Tests ISS property with vehicle parameter uncertainties

This script:
1. Runs each scenario with different model errors: δ ∈ {0, 5, 10, 15}%
2. Applies error to wheelbase parameters (l_f, l_r, L)
3. Collects tracking error metrics for each run
4. Computes ISS gain: γ = ||e||_∞ / ||d||_∞
5. Generates Figure 8(b): RMSE vs model error
6. Exports Table 12 data (rows 3-4)

Expected behavior: ISS gain should remain bounded for small parameter errors

Usage:
    python scripts/run_model_mismatch_study.py --mode simulation
    python scripts/run_model_mismatch_study.py --mode carla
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

# Scenarios from Phase 3 baseline validation (3 key scenarios for manuscript)
SCENARIOS = [
    ('sc_carla_town_03_straight_0#010_10', 'straight_0', 410.09),
    ('sc_carla_town_03_intersection_g#010_10', 'intersection_g', 117.50),
    ('sc_carla_town_03_roundabout_r#010_10', 'roundabout_r', 143.75)
]

# Model error percentages to test
MODEL_ERRORS = [0.0, 5.0, 10.0, 15.0]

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


def run_experiment(scenario_full, scenario_short, mode, model_error, timeout=120):
    """Run single experiment with specified model error"""
    print(f"  δ={model_error:>5.1f}%: ", end='', flush=True)
    
    # Create label to avoid overwriting history files
    label = f"model_delta{int(model_error)}"
    
    cmd = [
        '/home/taoufik/projects/_phd/R-NMPC-AGX-RPI/.venv/bin/python',
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario_full,
        '--mode', mode,
        '--model-error', str(model_error),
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
                'model_error': model_error,
                'success': True,
                'elapsed_time': elapsed,
                **metrics
            }
        else:
            print(f"[FAIL] FAIL (no metrics)")
            return {
                'scenario': scenario_short,
                'model_error': model_error,
                'success': False,
                'elapsed_time': elapsed
            }
    
    except subprocess.TimeoutExpired:
        print(f"[FAIL] TIMEOUT")
        return {
            'scenario': scenario_short,
            'model_error': model_error,
            'success': False,
            'elapsed_time': timeout
        }
    except Exception as e:
        print(f"[FAIL] ERROR: {str(e)[:40]}")
        return {
            'scenario': scenario_short,
            'model_error': model_error,
            'success': False,
            'elapsed_time': 0.0
        }


def compute_iss_gain(results_df, scenario):
    """
    Compute ISS gain γ = ||e||_∞ / ||d||_∞
    where e is tracking error and d is model mismatch magnitude
    """
    scenario_data = results_df[results_df['scenario'] == scenario]
    
    # Baseline (no disturbance)
    baseline = scenario_data[scenario_data['model_error'] == 0.0]
    if baseline.empty:
        return None
    
    baseline_error = baseline.iloc[0]['cte_max']
    
    # For each disturbance level
    iss_gains = []
    for _, row in scenario_data[scenario_data['model_error'] > 0].iterrows():
        delta_percent = row['model_error']
        error_with_disturbance = row['cte_max']
        
        # ISS gain: γ = (e_disturbed - e_baseline) / ||d||
        # For percentage error, ||d|| = delta_percent/100
        delta_error = error_with_disturbance - baseline_error
        iss_gain = delta_error / (delta_percent / 100.0)
        
        iss_gains.append({
            'scenario': scenario,
            'model_error': delta_percent,
            'baseline_error': baseline_error,
            'perturbed_error': error_with_disturbance,
            'delta_error': delta_error,
            'iss_gain': iss_gain
        })
    
    return pd.DataFrame(iss_gains)


def generate_figure_8b(results_df, output_dir):
    """Generate Figure 8(b): RMSE vs Model Error"""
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
        
        # Compute mean and std for each δ
        grouped = type_data.groupby('model_error').agg({
            'cte_mean': ['mean', 'std'],
            'cte_max': ['mean', 'std']
        }).reset_index()
        
        error_vals = grouped['model_error']
        cte_mean = grouped['cte_mean']['mean']
        cte_std = grouped['cte_mean']['std']
        
        plt.errorbar(error_vals, cte_mean, yerr=cte_std, 
                    marker='s', label=type_name, color=colors[type_name],
                    capsize=5, linewidth=2, markersize=8)
    
    plt.xlabel('Model Parameter Error δ (%)', fontsize=12)
    plt.ylabel('Mean Cross-Track Error (m)', fontsize=12)
    plt.title('ISS Validation: Model Mismatch', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    figure_path = output_dir / 'figure_8b_model_mismatch.png'
    plt.savefig(figure_path, dpi=300, bbox_inches='tight')
    print(f"\nFigure 8(b) saved: {figure_path}")
    plt.close()


def generate_table_12_rows(iss_gains_df, output_dir):
    """Generate Table 12 rows 3-4 (model mismatch results)"""
    
    # Row 3: δ = 5%
    row3_data = iss_gains_df[iss_gains_df['model_error'] == 5.0]
    if not row3_data.empty:
        gamma_mean = row3_data['iss_gain'].mean()
        gamma_std = row3_data['iss_gain'].std()
        print(f"\nTable 12 Row 3 (δ = 5%):")
        print(f"   ISS Gain γ: {gamma_mean:.3f} ± {gamma_std:.3f}")
    
    # Row 4: δ = 10%
    row4_data = iss_gains_df[iss_gains_df['model_error'] == 10.0]
    if not row4_data.empty:
        gamma_mean = row4_data['iss_gain'].mean()
        gamma_std = row4_data['iss_gain'].std()
        print(f"\nTable 12 Row 4 (δ = 10%):")
        print(f"   ISS Gain γ: {gamma_mean:.3f} ± {gamma_std:.3f}")
    
    # Save full table data
    table_path = output_dir / 'table_12_model_mismatch_rows.csv'
    summary = iss_gains_df.groupby('model_error').agg({
        'iss_gain': ['mean', 'std', 'min', 'max']
    }).reset_index()
    summary.to_csv(table_path, index=False)
    print(f"\nTable 12 data saved: {table_path}")


def main():
    parser = argparse.ArgumentParser(description='ISS Experiment 1b: Model Mismatch Study')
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
    print(' '*30 + 'ISS EXPERIMENT 1b: MODEL MISMATCH')
    print('='*100)
    print(f"Mode: {args.mode.upper()}")
    print(f"Scenarios: {len(selected)}")
    print(f"Model errors: {MODEL_ERRORS}")
    print(f"Total tests: {len(selected) * len(MODEL_ERRORS)}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print('='*100)
    print()
    
    results = []
    total_start = time.time()
    
    for idx, (scenario_full, scenario_short, expected_dist) in enumerate(selected, 1):
        print(f"[{idx}/{len(selected)}] {scenario_short:<18} (path: {expected_dist:>7.2f}m)")
        
        for delta in MODEL_ERRORS:
            result = run_experiment(scenario_full, scenario_short, args.mode, delta)
            results.append(result)
        
        print()
    
    total_elapsed = time.time() - total_start
    
    # Save raw results
    results_df = pd.DataFrame(results)
    output_dir = Path('results/iss_experiments/experiment_1b')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = output_dir / f'model_mismatch_results_{args.mode}_{timestamp}.csv'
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
        generate_figure_8b(results_df, output_dir)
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
