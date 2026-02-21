"""
Experiment 1a: Curvature Estimation Error Study
Tests ISS property with varying curvature estimation errors

This script:
1. Runs each scenario with different curvature error magnitudes: ε_κ ∈ {0, 0.01, 0.02, 0.05}
2. Collects tracking error metrics for each run
3. Computes ISS gain: γ = ||e||_∞ / ||d||_∞
4. Generates Figure 8(a): RMSE vs ε_κ
5. Exports Table 12 data (rows 1-2)

Expected theoretical bound: ε_κ = 0.02 → γ ≈ 0.87 m (using C_κ ≈ 2.9)

Usage:
    python scripts/run_curvature_study.py --mode simulation
    python scripts/run_curvature_study.py --mode carla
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

# Curvature error magnitudes to test (m^-1)
EPSILON_KAPPA = [0.0, 0.01, 0.02, 0.05]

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


def run_experiment(scenario_full, scenario_short, mode, epsilon_kappa, timeout=120):
    """Run single experiment with specified curvature error"""
    print(f"  ε_κ={epsilon_kappa:.3f}: ", end='', flush=True)
    
    # Create label to avoid overwriting history files
    label = f"curv_eps{epsilon_kappa:.3f}".replace('.', 'p')
    
    cmd = [
        '/home/taoufik/projects/_phd/R-NMPC-AGX-RPI/.venv/bin/python',
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario_full,
        '--mode', mode,
        '--curvature-error', str(epsilon_kappa),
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
                'epsilon_kappa': epsilon_kappa,
                'success': True,
                'elapsed_time': elapsed,
                **metrics
            }
        else:
            print(f"[FAIL] FAIL (no metrics)")
            return {
                'scenario': scenario_short,
                'epsilon_kappa': epsilon_kappa,
                'success': False,
                'elapsed_time': elapsed
            }
    
    except subprocess.TimeoutExpired:
        print(f"[FAIL] TIMEOUT")
        return {
            'scenario': scenario_short,
            'epsilon_kappa': epsilon_kappa,
            'success': False,
            'elapsed_time': timeout
        }
    except Exception as e:
        print(f"[FAIL] ERROR: {str(e)[:40]}")
        return {
            'scenario': scenario_short,
            'epsilon_kappa': epsilon_kappa,
            'success': False,
            'elapsed_time': 0.0
        }


def compute_iss_gain(results_df, scenario):
    """
    Compute ISS gain γ = ||e||_∞ / ||d||_∞
    where e is tracking error and d is disturbance magnitude
    """
    scenario_data = results_df[results_df['scenario'] == scenario]
    
    # Baseline (no disturbance)
    baseline = scenario_data[scenario_data['epsilon_kappa'] == 0.0]
    if baseline.empty:
        return None
    
    baseline_error = baseline.iloc[0]['cte_max']
    
    # For each disturbance level
    iss_gains = []
    for _, row in scenario_data[scenario_data['epsilon_kappa'] > 0].iterrows():
        epsilon = row['epsilon_kappa']
        error_with_disturbance = row['cte_max']
        
        # ISS gain: γ = (e_disturbed - e_baseline) / ||d||_∞
        # For uniform disturbance U[-ε, ε], ||d||_∞ = ε
        delta_error = error_with_disturbance - baseline_error
        iss_gain = delta_error / epsilon
        
        iss_gains.append({
            'scenario': scenario,
            'epsilon_kappa': epsilon,
            'baseline_error': baseline_error,
            'perturbed_error': error_with_disturbance,
            'delta_error': delta_error,
            'iss_gain': iss_gain
        })
    
    return pd.DataFrame(iss_gains)


def generate_figure_8a(results_df, output_dir):
    """Generate Figure 8(a): RMSE vs Curvature Error"""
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
        
        # Compute mean and std for each ε_κ
        grouped = type_data.groupby('epsilon_kappa').agg({
            'cte_mean': ['mean', 'std'],
            'cte_max': ['mean', 'std']
        }).reset_index()
        
        epsilon_vals = grouped['epsilon_kappa']
        cte_mean = grouped['cte_mean']['mean']
        cte_std = grouped['cte_mean']['std']
        
        plt.errorbar(epsilon_vals, cte_mean, yerr=cte_std, 
                    marker='o', label=type_name, color=colors[type_name],
                    capsize=5, linewidth=2, markersize=8)
    
    # Theoretical bound line (if C_κ ≈ 2.9)
    # γ_theoretical ≈ C_κ * ε_κ = 2.9 * ε_κ
    epsilon_theory = np.linspace(0, 0.05, 50)
    gamma_theory = 2.9 * epsilon_theory
    plt.plot(epsilon_theory, gamma_theory, 'k--', linewidth=1.5, 
            label='Theoretical bound (γ = 2.9·ε_κ)', alpha=0.7)
    
    plt.xlabel('Curvature Error ε_κ (m⁻¹)', fontsize=12)
    plt.ylabel('Mean Cross-Track Error (m)', fontsize=12)
    plt.title('ISS Validation: Curvature Estimation Error', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    figure_path = output_dir / 'figure_8a_curvature_error.png'
    plt.savefig(figure_path, dpi=300, bbox_inches='tight')
    print(f"\nFigure 8(a) saved: {figure_path}")
    plt.close()


def generate_table_12_rows(iss_gains_df, output_dir):
    """Generate Table 12 rows 1-2 (curvature disturbance results)"""
    
    # Row 1: ε_κ = 0.01
    row1_data = iss_gains_df[iss_gains_df['epsilon_kappa'] == 0.01]
    if not row1_data.empty:
        gamma_mean = row1_data['iss_gain'].mean()
        gamma_std = row1_data['iss_gain'].std()
        print(f"\nTable 12 Row 1 (ε_κ = 0.01):")
        print(f"   ISS Gain γ: {gamma_mean:.3f} ± {gamma_std:.3f}")
    
    # Row 2: ε_κ = 0.02
    row2_data = iss_gains_df[iss_gains_df['epsilon_kappa'] == 0.02]
    if not row2_data.empty:
        gamma_mean = row2_data['iss_gain'].mean()
        gamma_std = row2_data['iss_gain'].std()
        print(f"\nTable 12 Row 2 (ε_κ = 0.02):")
        print(f"   ISS Gain γ: {gamma_mean:.3f} ± {gamma_std:.3f}")
        print(f"   Expected: γ ≈ 0.87 m (C_κ ≈ 2.9)")
    
    # Save full table data
    table_path = output_dir / 'table_12_curvature_rows.csv'
    summary = iss_gains_df.groupby('epsilon_kappa').agg({
        'iss_gain': ['mean', 'std', 'min', 'max']
    }).reset_index()
    summary.to_csv(table_path, index=False)
    print(f"\nTable 12 data saved: {table_path}")


def main():
    parser = argparse.ArgumentParser(description='ISS Experiment 1a: Curvature Error Study')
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
    print(' '*25 + 'ISS EXPERIMENT 1a: CURVATURE ESTIMATION ERROR')
    print('='*100)
    print(f"Mode: {args.mode.upper()}")
    print(f"Scenarios: {len(selected)}")
    print(f"Curvature errors: {EPSILON_KAPPA}")
    print(f"Total tests: {len(selected) * len(EPSILON_KAPPA)}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print('='*100)
    print()
    
    results = []
    total_start = time.time()
    
    for idx, (scenario_full, scenario_short, expected_dist) in enumerate(selected, 1):
        print(f"[{idx}/{len(selected)}] {scenario_short:<18} (path: {expected_dist:>7.2f}m)")
        
        for epsilon in EPSILON_KAPPA:
            result = run_experiment(scenario_full, scenario_short, args.mode, epsilon)
            results.append(result)
        
        print()
    
    total_elapsed = time.time() - total_start
    
    # Save raw results
    results_df = pd.DataFrame(results)
    output_dir = Path('results/iss_experiments/experiment_1a')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = output_dir / f'curvature_error_results_{args.mode}_{timestamp}.csv'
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
        generate_figure_8a(results_df, output_dir)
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
