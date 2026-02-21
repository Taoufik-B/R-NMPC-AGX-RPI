"""
Hard Constraint Sensitivity Study

Test different a_lat_max values to find feasibility threshold
This will help us understand if hard constraints can work with proper tuning,
or if they're fundamentally problematic.
"""

import subprocess
import time
import re
from datetime import datetime
from pathlib import Path
import json

# Focus on scenarios that failed hardest
SCENARIOS = [
    ('sc_carla_town_03_straight_0#010_10', 'straight_0', 410.09),
    ('sc_carla_town_03_intersection_g#010_10', 'intersection_g', 117.50),
    ('sc_carla_town_03_roundabout_r#010_10', 'roundabout_r', 143.75)
]

# Test different hard constraint values (m/s²)
A_LAT_MAX_VALUES = [3.0, 5.0, 7.0, 10.0, 15.0, 20.0]  # Current is 3.0

# Single curvature error level (worst case)
EPSILON_KAPPA = [0.0, 0.05]  # Baseline and worst

MODE = 'simulation'


def run_single_experiment(scenario_full, scenario_short, epsilon_kappa, 
                          a_lat_max, timeout=120):
    """Run with specific hard constraint value"""
    
    label = f"hard_alat{a_lat_max:.1f}_eps{epsilon_kappa:.3f}".replace('.', 'p')
    
    cmd = [
        '/home/taoufik/projects/_phd/R-NMPC-AGX-RPI/.venv/bin/python',
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario_full,
        '--mode', MODE,
        '--curvature-error', str(epsilon_kappa),
        '--hard-constraint',
        '--lambda-kappa', '0.0',  # Disable soft penalty
        '--a-lat-max', str(a_lat_max),  # Set hard constraint limit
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
        
        # Parse metrics
        distance_traveled = None
        match = re.search(r'Distance traveled:\s*(\d+\.?\d*)m', result.stdout)
        if match:
            distance_traveled = float(match.group(1))
        
        cte_mean = None
        match = re.search(r'Cross-track error \(CTE\): mean=(\d+\.?\d*)m', result.stdout)
        if match:
            cte_mean = float(match.group(1))
        
        solver_time = None
        match = re.search(r'Average solver time:\s*(\d+\.?\d*)ms', result.stdout)
        if match:
            solver_time = float(match.group(1))
        
        if distance_traveled and cte_mean:
            return {
                'success': True,
                'distance': distance_traveled,
                'cte_mean': cte_mean,
                'solver_time': solver_time,
                'elapsed': elapsed
            }
        else:
            return {'success': False, 'elapsed': elapsed}
        
    except subprocess.TimeoutExpired:
        return {'success': False, 'elapsed': timeout, 'error': 'timeout'}
    except Exception as e:
        return {'success': False, 'elapsed': 0, 'error': str(e)}


def main():
    """Run hard constraint sensitivity study"""
    
    print("\n" + "="*80)
    print(" "*15 + "HARD CONSTRAINT SENSITIVITY STUDY")
    print(" "*20 + "(a_lat_max Sweep)")
    print("="*80)
    print()
    print(f"Mode: {MODE}")
    print(f"Scenarios: {len(SCENARIOS)}")
    print(f"a_lat_max values: {A_LAT_MAX_VALUES} m/s²")
    print(f"Curvature errors: {EPSILON_KAPPA}")
    print()
    
    total_experiments = len(SCENARIOS) * len(EPSILON_KAPPA) * len(A_LAT_MAX_VALUES)
    print(f"Total experiments: {total_experiments}")
    print()
    print("NOTE: This tests if hard constraints can be made feasible")
    print("      by relaxing the a_lat_max limit.")
    print()
    print("="*80)
    print()
    
    print("="*80)
    print("STARTING EXPERIMENTS")
    print("="*80)
    print()
    
    start_time = time.time()
    completed = 0
    all_results = []
    
    for scenario_full, scenario_short, expected_dist in SCENARIOS:
        print(f"\n{'='*80}")
        print(f"Scenario: {scenario_short}")
        print(f"{'='*80}")
        
        for eps_kappa in EPSILON_KAPPA:
            print(f"\n  ε_κ = {eps_kappa:.3f} m⁻¹:")
            
            for a_lat_max in A_LAT_MAX_VALUES:
                completed += 1
                print(f"    [{completed}/{total_experiments}] a_lat={a_lat_max:5.1f} m/s² ... ", 
                      end='', flush=True)
                
                result = run_single_experiment(
                    scenario_full, scenario_short, eps_kappa, a_lat_max
                )
                
                # Store result
                all_results.append({
                    'scenario': scenario_short,
                    'epsilon_kappa': eps_kappa,
                    'a_lat_max': a_lat_max,
                    'expected_dist': expected_dist,
                    **result
                })
                
                if result['success']:
                    completion_pct = (result['distance'] / expected_dist) * 100
                    status = '[OK]' if 95 <= completion_pct <= 105 else '[WARN]'
                    
                    print(f"{status} {result['distance']:6.1f}m ({completion_pct:5.1f}%) "
                          f"CTE={result['cte_mean']:.3f}m ({result['elapsed']:.1f}s)")
                else:
                    print(f"[FAIL] FAILED")
    
    total_time = time.time() - start_time
    
    # Save results
    output_dir = Path('results/curvature_study')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = output_dir / f'hard_constraint_sensitivity_{timestamp}.json'
    
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n" + "="*80)
    print("[OK] EXPERIMENTS COMPLETE")
    print("="*80)
    print()
    print(f"Total experiments: {total_experiments}")
    print(f"Completed: {completed}")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print()
    print(f"Results saved: {results_file}")
    print()
    print("Next: Analyze to find minimum feasible a_lat_max")
    print()
    print("="*80)
    print()


if __name__ == '__main__':
    main()
