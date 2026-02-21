"""
Run Curvature Error Experiments for 3 Scenarios
Minimal and focused for reviewer response
"""

import subprocess
import time
import re
from datetime import datetime
from pathlib import Path

# Focus on 3 representative scenarios
SCENARIOS = [
    ('sc_carla_town_03_straight_0#010_10', 'straight_0', 410.09),
    ('sc_carla_town_03_intersection_g#010_10', 'intersection_g', 117.50),
    ('sc_carla_town_03_roundabout_r#010_10', 'roundabout_r', 143.75)
]

# Curvature error levels (matching ISS theory)
EPSILON_KAPPA = [0.0, 0.01, 0.02, 0.05]  # m^-1

MODE = 'simulation'  # Use simulation mode for reproducibility


def run_single_experiment(scenario_full, scenario_short, epsilon_kappa, timeout=120):
    """Run single experiment with specified curvature error"""
    
    # Create label to avoid overwriting history files
    label = f"curv_eps{epsilon_kappa:.3f}".replace('.', 'p')
    
    cmd = [
        '/home/taoufik/projects/_phd/R-NMPC-AGX-RPI/.venv/bin/python',
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario_full,
        '--mode', MODE,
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
        
        # Parse distance
        distance_traveled = None
        match = re.search(r'Distance traveled:\s*(\d+\.?\d*)m', result.stdout)
        if match:
            distance_traveled = float(match.group(1))
        
        # Parse CTE
        cte_mean = None
        match = re.search(r'Cross-track error \(CTE\): mean=(\d+\.?\d*)m', result.stdout)
        if match:
            cte_mean = float(match.group(1))
        
        if distance_traveled and cte_mean:
            return {
                'success': True,
                'distance': distance_traveled,
                'cte_mean': cte_mean,
                'elapsed': elapsed
            }
        else:
            return {'success': False, 'elapsed': elapsed}
        
    except subprocess.TimeoutExpired:
        return {'success': False, 'elapsed': timeout, 'error': 'timeout'}
    except Exception as e:
        return {'success': False, 'elapsed': 0, 'error': str(e)}


def main():
    """Run experiments for all 3 scenarios and curvature errors"""
    
    print("\n" + "="*80)
    print(" "*15 + "CURVATURE ERROR EXPERIMENTS (3 SCENARIOS)")
    print("="*80)
    print()
    print(f"Mode: {MODE}")
    print(f"Scenarios: {len(SCENARIOS)}")
    print(f"Curvature errors: {EPSILON_KAPPA}")
    print(f"Total experiments: {len(SCENARIOS) * len(EPSILON_KAPPA)}")
    print()
    print("="*80)
    print()
    
    start_time = time.time()
    completed = 0
    total = len(SCENARIOS) * len(EPSILON_KAPPA)
    
    for scenario_full, scenario_short, expected_dist in SCENARIOS:
        print(f"\n{'='*80}")
        print(f"Scenario: {scenario_short} (path: {expected_dist:.2f}m)")
        print(f"{'='*80}")
        
        for eps_kappa in EPSILON_KAPPA:
            completed += 1
            print(f"[{completed}/{total}] ε_κ = {eps_kappa:.3f} m⁻¹ ... ", end='', flush=True)
            
            result = run_single_experiment(scenario_full, scenario_short, eps_kappa)
            
            if result['success']:
                completion_pct = (result['distance'] / expected_dist) * 100
                status = '[OK]' if 95 <= completion_pct <= 105 else '[WARN]'
                print(f"{status} {result['distance']:.1f}m ({completion_pct:.1f}%) " +
                      f"CTE={result['cte_mean']:.3f}m ({result['elapsed']:.1f}s)")
            else:
                error_msg = result.get('error', 'unknown')
                print(f"[FAIL] FAILED ({error_msg})")
    
    total_time = time.time() - start_time
    
    print("\n" + "="*80)
    print("[OK] EXPERIMENTS COMPLETE")
    print("="*80)
    print()
    print(f"Total experiments: {total}")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"Average time: {total_time/total:.1f}s per experiment")
    print()
    print("Next step: Run analysis script")
    print("  python scripts/analyze_curvature_constraints_3scenarios.py")
    print()
    print("="*80)
    print()


if __name__ == '__main__':
    main()
