"""
Soft vs Hard Constraint Curvature Study (Reviewer Response)

PURPOSE:
Compare soft constraint (curvature penalty in cost) vs hard constraint 
(lateral acceleration limit) approaches for NMPC under curvature errors.

CLAIM TO VALIDATE:
"Soft curvature-aware penalty (Eq. 8) provides better tracking performance
and robustness compared to hard lateral acceleration constraints."

METHODOLOGY:
1. Run each scenario with BOTH formulations:
   - Soft: lambda_kappa > 0, hard_constraint=False (our approach)
   - Hard: lambda_kappa = 0, hard_constraint=True (baseline)
   
2. Test under curvature errors: ε_κ ∈ {0, 0.01, 0.02, 0.05} m⁻¹

3. Compare metrics:
   - Tracking error (CTE, ATE)
   - Solver success rate (hard constraints may cause infeasibility)
   - Computational time
   - Smoothness (control effort)

EXPECTED OUTCOME:
- Soft: Better tracking, more robust, always feasible
- Hard: May fail under high curvature errors, less smooth
"""

import subprocess
import time
import re
from datetime import datetime
from pathlib import Path
import json

# Focus on 3 representative scenarios
SCENARIOS = [
    ('sc_carla_town_03_straight_0#010_10', 'straight_0', 410.09),
    ('sc_carla_town_03_intersection_g#010_10', 'intersection_g', 117.50),
    ('sc_carla_town_03_roundabout_r#010_10', 'roundabout_r', 143.75)
]

# Curvature error levels
EPSILON_KAPPA = [0.0, 0.01, 0.02, 0.05]  # m^-1

# Constraint types to compare
CONSTRAINT_MODES = [
    {
        'name': 'soft',
        'label': 'soft',
        'config_override': {
            'lambda_kappa': 1.0,
            'hard_constraint': False
        },
        'description': 'Soft curvature penalty (Eq. 8)'
    },
    {
        'name': 'hard',
        'label': 'hard',
        'config_override': {
            'lambda_kappa': 0.0,  # Disable soft penalty
            'hard_constraint': True,
            'a_lat_max': 3.0  # Hard lateral accel limit
        },
        'description': 'Hard lateral acceleration constraint'
    }
]

MODE = 'simulation'  # Use simulation for reproducibility


def run_single_experiment(scenario_full, scenario_short, epsilon_kappa, 
                          constraint_mode, timeout=120):
    """Run single experiment with specified constraint formulation"""
    
    # Create label to identify this specific run
    label = f"{constraint_mode['label']}_eps{epsilon_kappa:.3f}".replace('.', 'p')
    
    cmd = [
        '/home/taoufik/projects/_phd/R-NMPC-AGX-RPI/.venv/bin/python',
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario_full,
        '--mode', MODE,
        '--curvature-error', str(epsilon_kappa),
        '--label', label
    ]
    
    # Add constraint mode overrides
    if constraint_mode['config_override']['hard_constraint']:
        cmd.extend(['--hard-constraint'])
    if 'lambda_kappa' in constraint_mode['config_override']:
        cmd.extend(['--lambda-kappa', str(constraint_mode['config_override']['lambda_kappa'])])
    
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
        
        # Check for solver failures (infeasibility)
        solver_failed = 'Infeasible' in result.stdout or 'Failed' in result.stdout
        
        # Parse metrics
        distance_traveled = None
        match = re.search(r'Distance traveled:\s*(\d+\.?\d*)m', result.stdout)
        if match:
            distance_traveled = float(match.group(1))
        
        cte_mean = None
        cte_max = None
        match = re.search(r'Cross-track error \(CTE\): mean=(\d+\.?\d*)m, max=(\d+\.?\d*)m', result.stdout)
        if match:
            cte_mean = float(match.group(1))
            cte_max = float(match.group(2))
        
        ate_mean = None
        match = re.search(r'Along-track error \(ATE\): mean=(\d+\.?\d*)m', result.stdout)
        if match:
            ate_mean = float(match.group(1))
        
        solver_time = None
        match = re.search(r'Average solver time:\s*(\d+\.?\d*)ms', result.stdout)
        if match:
            solver_time = float(match.group(1))
        
        # Control effort (steering rate)
        steering_rate = None
        match = re.search(r'Steering rate: mean=(\d+\.?\d*)rad/s', result.stdout)
        if match:
            steering_rate = float(match.group(1))
        
        if distance_traveled and cte_mean:
            return {
                'success': True,
                'solver_failed': solver_failed,
                'distance': distance_traveled,
                'cte_mean': cte_mean,
                'cte_max': cte_max,
                'ate_mean': ate_mean,
                'solver_time': solver_time,
                'steering_rate': steering_rate,
                'elapsed': elapsed
            }
        else:
            return {
                'success': False,
                'solver_failed': solver_failed,
                'elapsed': elapsed,
                'error': 'parsing_failed'
            }
        
    except subprocess.TimeoutExpired:
        return {
            'success': False,
            'solver_failed': False,
            'elapsed': timeout,
            'error': 'timeout'
        }
    except Exception as e:
        return {
            'success': False,
            'solver_failed': False,
            'elapsed': 0,
            'error': str(e)
        }


def main():
    """Run comparative study: soft vs hard constraints"""
    
    print("\n" + "="*80)
    print(" "*15 + "SOFT vs HARD CONSTRAINT STUDY")
    print(" "*20 + "(Reviewer Response)")
    print("="*80)
    print()
    print(f"Mode: {MODE}")
    print(f"Scenarios: {len(SCENARIOS)}")
    print(f"Curvature errors: {EPSILON_KAPPA}")
    print(f"Constraint modes: {len(CONSTRAINT_MODES)}")
    print()
    print("Constraint Formulations:")
    for mode in CONSTRAINT_MODES:
        print(f"  • {mode['name'].upper()}: {mode['description']}")
    print()
    total_experiments = len(SCENARIOS) * len(EPSILON_KAPPA) * len(CONSTRAINT_MODES)
    print(f"Total experiments: {total_experiments}")
    print()
    print("="*80)
    print()
    
    start_time = time.time()
    completed = 0
    all_results = []
    
    for scenario_full, scenario_short, expected_dist in SCENARIOS:
        print(f"\n{'='*80}")
        print(f"Scenario: {scenario_short} (path: {expected_dist:.2f}m)")
        print(f"{'='*80}")
        
        for eps_kappa in EPSILON_KAPPA:
            print(f"\n  Curvature Error ε_κ = {eps_kappa:.3f} m⁻¹:")
            
            for constraint_mode in CONSTRAINT_MODES:
                completed += 1
                mode_name = constraint_mode['name'].upper()
                
                print(f"    [{completed}/{total_experiments}] {mode_name:4s} ... ", 
                      end='', flush=True)
                
                result = run_single_experiment(
                    scenario_full, scenario_short, eps_kappa, 
                    constraint_mode
                )
                
                # Store result
                all_results.append({
                    'scenario': scenario_short,
                    'epsilon_kappa': eps_kappa,
                    'constraint_mode': constraint_mode['name'],
                    'expected_dist': expected_dist,
                    **result
                })
                
                if result['success']:
                    completion_pct = (result['distance'] / expected_dist) * 100
                    status = '[OK]' if 95 <= completion_pct <= 105 else '[WARN]'
                    
                    info = f"{status} {result['distance']:.1f}m ({completion_pct:.1f}%) "
                    info += f"CTE={result['cte_mean']:.3f}m "
                    info += f"solver={result['solver_time']:.1f}ms "
                    info += f"({result['elapsed']:.1f}s)"
                    
                    if result['solver_failed']:
                        info += " [WARN] SOLVER ISSUES"
                    
                    print(info)
                else:
                    error_msg = result.get('error', 'unknown')
                    print(f"[FAIL] FAILED ({error_msg})")
    
    total_time = time.time() - start_time
    
    # Save results
    output_dir = Path('results/curvature_study')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = output_dir / f'soft_vs_hard_results_{timestamp}.json'
    
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n" + "="*80)
    print("[OK] EXPERIMENTS COMPLETE")
    print("="*80)
    print()
    print(f"Total experiments: {total_experiments}")
    print(f"Completed: {completed}")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"Average time: {total_time/total_experiments:.1f}s per experiment")
    print()
    print(f"Results saved: {results_file}")
    print()
    print("Next step: Run analysis")
    print("  python scripts/analyze_soft_vs_hard_constraints.py")
    print()
    print("="*80)
    print()


if __name__ == '__main__':
    main()
