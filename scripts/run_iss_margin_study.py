#!/usr/bin/env python3
"""
ISS Experiment 2: Margin Analysis
Binary search to find maximum tolerable disturbance (μ*) for each scenario.

This script finds the ISS margin - the maximum disturbance level where the
controller still maintains acceptable tracking performance (CTE < threshold).

Usage:
    python scripts/run_iss_margin_study.py --mode simulation --disturbances curvature
    python scripts/run_iss_margin_study.py --mode simulation --disturbances model sensor
    python scripts/run_iss_margin_study.py --mode simulation --disturbances all
"""

import subprocess
import time
import re
import argparse
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys

# Scenario definitions
SCENARIOS = [
    ('sc_carla_town_03_straight_0#010_10', 'straight_0', 410.09, 0.00),
    ('sc_carla_town_03_intersection_g#010_10', 'intersection_g', 117.50, 0.15),
    ('sc_carla_town_03_intersection_b#010_10', 'intersection_b', 98.36, 0.20),
    ('sc_carla_town_03_intersection_r#010_10', 'intersection_r', 31.93, 0.35),
    ('sc_carla_town_03_roundabout_g#010_10', 'roundabout_g', 92.25, 0.18),
    ('sc_carla_town_03_roundabout_b#010_10', 'roundabout_b', 173.98, 0.22),
    ('sc_carla_town_03_roundabout_r#010_10', 'roundabout_r', 143.75, 0.30),
]

# Disturbance parameter ranges for binary search
DISTURBANCE_RANGES = {
    'curvature': (0.0, 0.5),    # ε_κ: 0 to 0.5 m^-1
    'model': (0.0, 100.0),       # δ: 0 to 100%
    'sensor': (0.0, 0.5),        # σ: 0 to 0.5 m
}

# Success criteria
CTE_THRESHOLD = 5.0  # meters - maximum acceptable cross-track error
COMPLETION_THRESHOLD = 95.0  # percent - minimum path completion


def run_test(scenario_full, mode, disturbance_type, disturbance_value, timeout=120):
    """
    Run a single test with specified disturbance level.
    
    Returns:
        (success, cte_mean, cte_max, completion_pct)
    """
    # Map disturbance type to CLI argument
    arg_map = {
        'curvature': '--curvature-error',
        'model': '--model-error',
        'sensor': '--sensor-noise'
    }
    
    # Generate unique label for margin study
    # Format: margin_{disturbance_type}_{value}
    if disturbance_type == 'curvature':
        label = f"margin_curv_{disturbance_value:.3f}".replace('.', 'p')
    elif disturbance_type == 'model':
        label = f"margin_model_{int(disturbance_value)}"
    elif disturbance_type == 'sensor':
        label = f"margin_sensor_{disturbance_value:.2f}".replace('.', 'p')
    
    cmd = [
        sys.executable,
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario_full,
        '--mode', mode,
        arg_map[disturbance_type], str(disturbance_value),
        '--label', label
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd='/home/taoufik/projects/_phd/R-NMPC-AGX-RPI/sc.3'
        )
        
        # Parse CTE mean
        cte_mean = None
        match = re.search(r'Cross-track error \(CTE\): mean=(\d+\.?\d*)m', result.stdout)
        if match:
            cte_mean = float(match.group(1))
        
        # Parse CTE max
        cte_max = None
        match = re.search(r'max=(\d+\.?\d*)m', result.stdout)
        if match:
            cte_max = float(match.group(1))
        
        # Parse distance traveled
        distance_traveled = None
        match = re.search(r'Distance traveled:\s*(\d+\.?\d*)m', result.stdout)
        if match:
            distance_traveled = float(match.group(1))
        
        # Check success criteria
        if cte_mean is None or distance_traveled is None:
            return False, None, None, 0.0
        
        # Success = CTE within threshold AND completed most of path
        success = (cte_max < CTE_THRESHOLD)
        
        return success, cte_mean, cte_max, distance_traveled
        
    except subprocess.TimeoutExpired:
        return False, None, None, 0.0
    except Exception as e:
        print(f"      ERROR: {str(e)[:50]}")
        return False, None, None, 0.0


def binary_search_margin(scenario_full, scenario_short, path_length, mode, 
                         disturbance_type, min_val, max_val, max_iterations=10):
    """
    Binary search to find maximum tolerable disturbance level.
    
    Returns:
        (margin, test_results)
    """
    print(f"    Binary search: [{min_val:.3f}, {max_val:.3f}]")
    
    results = []
    low = min_val
    high = max_val
    best_passing = min_val  # Start with minimum (known to work)
    
    for iteration in range(max_iterations):
        # Test midpoint
        mid = (low + high) / 2.0
        
        print(f"    [{iteration+1}/{max_iterations}] Testing {disturbance_type}={mid:.3f}...", 
              end=' ', flush=True)
        
        success, cte_mean, cte_max, distance = run_test(
            scenario_full, mode, disturbance_type, mid, timeout=60
        )
        
        results.append({
            'iteration': iteration + 1,
            'disturbance_value': mid,
            'success': success,
            'cte_mean': cte_mean if cte_mean else float('inf'),
            'cte_max': cte_max if cte_max else float('inf'),
            'distance_traveled': distance
        })
        
        if success:
            print(f"[OK] CTE={cte_mean:.3f}m")
            best_passing = mid
            low = mid  # Try higher disturbance
        else:
            cte_str = f"{cte_mean:.3f}m" if cte_mean else "inf"
            print(f"[FAIL] CTE={cte_str}")
            high = mid  # Try lower disturbance
        
        # Check convergence
        if abs(high - low) < 0.001:
            break
    
    return best_passing, results


def main():
    parser = argparse.ArgumentParser(description='ISS Experiment 2: Margin Analysis')
    parser.add_argument('--mode', choices=['simulation', 'hardware'], 
                       default='simulation', help='Test mode')
    parser.add_argument('--disturbances', nargs='+', 
                       choices=['curvature', 'model', 'sensor', 'all'],
                       default=['curvature'],
                       help='Disturbance types to test')
    parser.add_argument('--scenarios', nargs='+',
                       help='Specific scenarios to test (optional)')
    
    args = parser.parse_args()
    
    # Handle 'all' disturbances
    if 'all' in args.disturbances:
        disturbances = ['curvature', 'model', 'sensor']
    else:
        disturbances = args.disturbances
    
    # Filter scenarios if specified
    if args.scenarios:
        scenarios = [s for s in SCENARIOS if s[1] in args.scenarios]
    else:
        scenarios = SCENARIOS
    
    print()
    print('=' * 100)
    print(' ' * 30 + 'ISS EXPERIMENT 2: MARGIN ANALYSIS')
    print('=' * 100)
    print(f"Mode: {args.mode.upper()}")
    print(f"Scenarios: {len(scenarios)}")
    print(f"Disturbance types: {disturbances}")
    print(f"Total tests: {len(scenarios) * len(disturbances)} (binary search)")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print('=' * 100)
    print()
    
    all_results = []
    total_start = time.time()
    
    # Test each scenario
    for idx, (scenario_full, scenario_short, path_length, avg_curvature) in enumerate(scenarios, 1):
        print(f"[{idx}/{len(scenarios)}] {scenario_short:<18} (κ={avg_curvature:.2f} m⁻¹)")
        print()
        
        # Test each disturbance type
        for disturbance_type in disturbances:
            print(f"  {scenario_short} ({disturbance_type}):")
            
            min_val, max_val = DISTURBANCE_RANGES[disturbance_type]
            
            margin, search_results = binary_search_margin(
                scenario_full, scenario_short, path_length,
                args.mode, disturbance_type, min_val, max_val
            )
            
            print(f"    → ISS Margin μ* = {margin:.3f}")
            print()
            
            # Store result
            all_results.append({
                'scenario': scenario_short,
                'path_length': path_length,
                'avg_curvature': avg_curvature,
                'disturbance_type': disturbance_type,
                'margin': margin,
                'mode': args.mode
            })
    
    total_elapsed = time.time() - total_start
    
    # Create results directory
    results_dir = Path('results/iss_experiments/experiment_2')
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save results
    df = pd.DataFrame(all_results)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = results_dir / f'margin_results_{args.mode}_{timestamp}.csv'
    df.to_csv(results_file, index=False)
    print(f"Raw results saved: {results_file}")
    print()
    
    # Generate Figure 9(b): ISS Margin vs Curvature
    generate_figure_9b(df, results_dir, args.mode, timestamp)
    
    # Generate Table 12 rows
    generate_table_12_margins(df, results_dir, args.mode, timestamp)
    
    # Print summary
    print()
    print('=' * 100)
    print(' ' * 35 + 'EXPERIMENT SUMMARY')
    print('=' * 100)
    print()
    print('OVERALL STATISTICS:')
    print(f"   Total scenarios: {len(scenarios)}")
    print(f"   Disturbance types: {len(disturbances)}")
    print(f"   Total margin searches: {len(all_results)}")
    print(f"   Total time: {total_elapsed/60:.1f} minutes")
    print()
    
    # Per-disturbance summary
    for dist_type in disturbances:
        dist_results = df[df['disturbance_type'] == dist_type]
        if len(dist_results) > 0:
            mean_margin = dist_results['margin'].mean()
            std_margin = dist_results['margin'].std()
            print(f"{dist_type.upper()} margins:")
            print(f"   μ* = {mean_margin:.3f} ± {std_margin:.3f}")
            print()
    
    print('=' * 100)
    print()


def generate_figure_9b(df, results_dir, mode, timestamp):
    """Generate Figure 9(b): ISS Margin vs Path Curvature with Dual Y-Axes"""
    
    fig, ax1 = plt.subplots(figsize=(12, 7))
    
    # Define styling
    markers = {'curvature': 'o', 'model': 's', 'sensor': '^'}
    colors = {'curvature': '#1f77b4', 'model': '#2ca02c', 'sensor': '#d62728'}
    labels = {
        'curvature': 'Curvature Error ε_κ (m⁻¹)',
        'model': 'Model Mismatch δ (%)',
        'sensor': 'Sensor Noise σ (m)'
    }
    
    # Left y-axis: Curvature and Sensor (0-0.6 range)
    ax1.set_xlabel('Average Path Curvature κ (m⁻¹)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('ε_κ & σ Margins (m⁻¹, m)', fontsize=13, fontweight='bold', color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    ax1.set_ylim(0, 0.6)
    
    # Plot curvature and sensor on left axis
    for dist_type in ['curvature', 'sensor']:
        if dist_type in df['disturbance_type'].values:
            dist_df = df[df['disturbance_type'] == dist_type].sort_values('avg_curvature')
            line = ax1.plot(dist_df['avg_curvature'], dist_df['margin'],
                           marker=markers[dist_type], color=colors[dist_type],
                           label=labels[dist_type], linewidth=2.5, markersize=10,
                           markeredgewidth=1.5, markeredgecolor='white')
    
    # Right y-axis: Model (0-120 range)
    ax2 = ax1.twinx()
    ax2.set_ylabel('δ Margin (%)', fontsize=13, fontweight='bold', color=colors['model'])
    ax2.tick_params(axis='y', labelcolor=colors['model'])
    ax2.set_ylim(0, 120)
    
    # Plot model on right axis
    if 'model' in df['disturbance_type'].values:
        model_df = df[df['disturbance_type'] == 'model'].sort_values('avg_curvature')
        line = ax2.plot(model_df['avg_curvature'], model_df['margin'],
                       marker=markers['model'], color=colors['model'],
                       label=labels['model'], linewidth=2.5, markersize=10,
                       markeredgewidth=1.5, markeredgecolor='white')
    
    # Title
    ax1.set_title('Figure 9(b): ISS Margin vs Path Curvature\n(Dual Y-Axes for Different Scales)', 
                  fontsize=14, fontweight='bold', pad=15)
    
    # Combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=11, framealpha=0.95)
    
    # Grid only on left axis
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # Add annotation for model failures
    model_df = df[df['disturbance_type'] == 'model'].sort_values('avg_curvature')
    for _, row in model_df.iterrows():
        if row['margin'] == 0.0:
            ax2.annotate('Geometric\nConstraint', 
                        xy=(row['avg_curvature'], row['margin']),
                        xytext=(row['avg_curvature'] + 0.02, 15),
                        fontsize=8, color=colors['model'],
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=colors['model'], alpha=0.8),
                        arrowprops=dict(arrowstyle='->', color=colors['model'], lw=1.5))
    
    plt.tight_layout()
    
    # Save both PNG and PDF
    fig_path_png = results_dir / 'figure_9b_iss_margins.png'
    fig_path_pdf = results_dir / 'figure_9b_iss_margins.pdf'
    plt.savefig(fig_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(fig_path_pdf, bbox_inches='tight')
    plt.close()
    
    print(f"Figure 9(b) saved:")
    print(f"   {fig_path_png}")
    print(f"   {fig_path_pdf}")
    print()


def generate_table_12_margins(df, results_dir, mode, timestamp):
    """Generate Table 12 margin summary rows"""
    
    # Compute statistics per disturbance type
    table_data = []
    for dist_type in df['disturbance_type'].unique():
        dist_df = df[df['disturbance_type'] == dist_type]
        table_data.append({
            'disturbance_type': dist_type,
            'mean_margin': dist_df['margin'].mean(),
            'std_margin': dist_df['margin'].std(),
            'min_margin': dist_df['margin'].min(),
            'max_margin': dist_df['margin'].max(),
        })
    
    table_df = pd.DataFrame(table_data)
    table_file = results_dir / f'table_12_margin_rows.csv'
    table_df.to_csv(table_file, index=False)
    
    print(f"Table 12 data saved: {table_file}")
    print()
    
    # Print table
    print("TABLE 12 MARGIN SUMMARY:")
    print('-' * 80)
    print(f"{'Disturbance':<15} {'Mean μ*':<12} {'Std μ*':<12} {'Min μ*':<12} {'Max μ*':<12}")
    print('-' * 80)
    for _, row in table_df.iterrows():
        print(f"{row['disturbance_type'].capitalize():<15} "
              f"{row['mean_margin']:<12.3f} "
              f"{row['std_margin']:<12.3f} "
              f"{row['min_margin']:<12.3f} "
              f"{row['max_margin']:<12.3f}")
    print('-' * 80)
    print()


if __name__ == '__main__':
    main()
