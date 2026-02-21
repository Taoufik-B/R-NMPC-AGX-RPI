#!/usr/bin/env python3
"""
Velocity Tracking Weight Ablation Study (q_v)

Tests the impact of velocity tracking weight on controller behavior.

Velocity weight q_v (Q[3]) determines the priority given to maintaining
the reference velocity vs path tracking accuracy.

Weight values tested: q_v ∈ {0, 3, 6, 12} (baseline: 6)

Trade-offs:
- Higher q_v: Stronger velocity regulation, may compromise path tracking
- Lower q_v: Better path tracking, velocity tracking less strict
- q_v = 0: Velocity not penalized, pure path following

Expected findings:
- q_v = 0: Best path tracking, velocity may deviate significantly
- q_v = 3: Balanced, slightly favors path over velocity
- q_v = 6: Nominal balance (current default)
- q_v = 12: Strong velocity tracking, may sacrifice path accuracy

Reference: Verschueren et al. (2022), "Multi-Objective Tuning in MPC"

Author: Generated from scientific ablation design
Date: 2025-11-09
"""

import sys
import os
from pathlib import Path
import subprocess
import json
import time
import numpy as np
import pandas as pd
from datetime import datetime

# Add project root to path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.logger import get_logger, log_section_header

logger = get_logger(__name__)


# ============================================================================
# CONFIGURATION
# ============================================================================

# Velocity weight values to test (Q[3])
Q_V_VALUES = [0, 3, 6, 12]

TEST_SCENARIOS = [
    'sc_carla_town_03_straight_0#010_10',      # Low curvature - baseline
    'sc_carla_town_03_intersection_g#010_10',  # Medium curvature
    'sc_carla_town_03_roundabout_r#010_10',    # High curvature - critical test
]

EXPECTED_DISTANCES = {
    'sc_carla_town_03_straight_0#010_10': 410.09,
    'sc_carla_town_03_intersection_g#010_10': 117.50,
    'sc_carla_town_03_roundabout_r#010_10': 143.75,
}


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def run_single_experiment(scenario, q_v, mode='carla'):
    """Run a single velocity weight ablation experiment."""
    
    scenario_short = scenario.split('_')[-2] + '_' + scenario.split('_')[-1].split('#')[0]
    logger.info(f"  q_v = {q_v:4.1f} on {scenario_short}")
    
    # Create unique label
    label = f"velocity_weight_qv{int(q_v):02d}"
    
    cmd = [
        sys.executable,
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario,
        '--mode', mode,
        '--label', label,
        '--lambda-v', str(q_v)  # Override velocity tracking weight
    ]
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=300
        )
        
        elapsed = time.time() - start_time
        
        # Parse results from stdout
        distance = None
        avg_solve_time = None
        max_cte = None
        mean_cte = None
        final_velocity = None
        total_iterations = None
        
        for line in result.stdout.split('\n'):
            if 'Distance traveled:' in line:
                try:
                    distance = float(line.split(':')[1].strip().rstrip('m'))
                except:
                    pass
            elif 'Average solve time:' in line or 'Average solver time:' in line:
                try:
                    avg_solve_time = float(line.split(':')[1].strip().split()[0].rstrip('ms'))
                except:
                    pass
            elif 'Cross-track error (CTE):' in line:
                # Parse: "Cross-track error (CTE): mean=0.125m, max=4.023m"
                try:
                    parts = line.split(',')
                    for part in parts:
                        if 'mean=' in part:
                            mean_cte = float(part.split('mean=')[1].strip().rstrip('m'))
                        elif 'max=' in part:
                            max_cte = float(part.split('max=')[1].strip().rstrip('m'))
                except:
                    pass
            elif 'Final velocity:' in line:
                try:
                    final_velocity = float(line.split(':')[1].strip().split()[0])
                except:
                    pass
            elif 'Total iterations:' in line:
                try:
                    total_iterations = int(line.split(':')[1].strip())
                except:
                    pass
        
        success = result.returncode == 0 and distance is not None
        
        return {
            'scenario': scenario,
            'scenario_short': scenario_short,
            'q_v': q_v,
            'success': success,
            'distance': distance or 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': (distance / EXPECTED_DISTANCES.get(scenario, 1.0)) * 100 if distance else 0.0,
            'avg_solve_time': avg_solve_time or 999.0,
            'max_cte': max_cte or 999.0,
            'mean_cte': mean_cte or 999.0,
            'final_velocity': final_velocity or 0.0,
            'total_iterations': total_iterations or 0,
            'elapsed_time': elapsed,
            'returncode': result.returncode,
            'mode': mode
        }
        
    except subprocess.TimeoutExpired:
        logger.warning(f"    TIMEOUT (>300s)")
        return {
            'scenario': scenario,
            'scenario_short': scenario_short,
            'q_v': q_v,
            'success': False,
            'distance': 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': 0.0,
            'avg_solve_time': 999.0,
            'max_cte': 999.0,
            'mean_cte': 999.0,
            'final_velocity': 0.0,
            'total_iterations': 0,
            'elapsed_time': 300.0,
            'returncode': -1,
            'mode': mode
        }
    
    except Exception as e:
        logger.error(f"    ERROR: {e}")
        return {
            'scenario': scenario,
            'scenario_short': scenario_short,
            'q_v': q_v,
            'success': False,
            'distance': 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': 0.0,
            'avg_solve_time': 999.0,
            'max_cte': 999.0,
            'mean_cte': 999.0,
            'final_velocity': 0.0,
            'total_iterations': 0,
            'elapsed_time': 0.0,
            'returncode': -999,
            'mode': mode
        }


def main():
    """Main execution function."""
    
    import argparse
    parser = argparse.ArgumentParser(description='Velocity tracking weight ablation study')
    parser.add_argument('--mode', default='carla', choices=['simulation', 'carla', 'hardware'])
    parser.add_argument('--scenarios', default='all')
    parser.add_argument('--weights', default='all', help='Comma-separated q_v values')
    args = parser.parse_args()
    
    # Determine scenarios and weights to test
    scenarios = TEST_SCENARIOS if args.scenarios == 'all' else args.scenarios.split(',')
    q_v_values = Q_V_VALUES if args.weights == 'all' else [float(x) for x in args.weights.split(',')]
    
    total_experiments = len(scenarios) * len(q_v_values)
    
    logger.info("")
    log_section_header(logger, "VELOCITY WEIGHT ABLATION STUDY (q_v)")
    logger.info(f"Total experiments: {total_experiments} ({len(q_v_values)} weights × {len(scenarios)} scenarios)")
    logger.info(f"q_v values: {q_v_values} (baseline: 6)")
    logger.info(f"Scenarios: {len(scenarios)}")
    logger.info(f"Mode: {args.mode}")
    logger.info("")
    logger.info(" This study analyzes velocity tracking priority vs path following")
    logger.info("="*70)
    
    # Run experiments
    results = []
    start_time = time.time()
    
    for exp_num, (scenario, q_v) in enumerate(
        [(s, q) for s in scenarios for q in q_v_values], 1
    ):
        logger.info(f"\n[{exp_num}/{total_experiments}] {scenario.split('#')[0].split('_')[-1]} q_v={q_v:.1f}")
        
        result = run_single_experiment(scenario, q_v, args.mode)
        results.append(result)
        
        status = "[OK]" if result['success'] else "[FAIL]"
        logger.info(f"    {status} {result['distance']:.1f}m ({result['completion_pct']:.1f}%) "
                   f"CTE={result['max_cte']:.3f}m solve={result['avg_solve_time']:.2f}ms v_f={result['final_velocity']:.2f}m/s")
    
    total_elapsed = time.time() - start_time
    
    # Save results
    output_dir = PROJECT_ROOT / 'results' / 'ablation' / 'velocity_weight'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save as CSV
    df = pd.DataFrame(results)
    csv_path = output_dir / f'velocity_weight_ablation_{timestamp}.csv'
    df.to_csv(csv_path, index=False)
    
    # Save as JSON
    json_path = output_dir / f'velocity_weight_ablation_{timestamp}.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    logger.info("")
    log_section_header(logger, "VELOCITY WEIGHT ABLATION RESULTS")
    logger.info(f"Total experiments: {total_experiments}")
    logger.info(f"Successful: {sum(1 for r in results if r['success'])}/{total_experiments}")
    logger.info(f"Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    logger.info("")
    
    # Summary by weight
    logger.info("Performance by velocity weight:")
    logger.info(f"{'q_v':<8} {'Avg CTE':<12} {'Avg Velocity':<15} {'Success Rate'}")
    logger.info("-" * 70)
    
    for q_v in sorted(set(r['q_v'] for r in results)):
        qv_results = [r for r in results if r['q_v'] == q_v]
        avg_cte = np.mean([r['max_cte'] for r in qv_results if r['success']])
        avg_vel = np.mean([r['final_velocity'] for r in qv_results if r['success']])
        success_rate = sum(1 for r in qv_results if r['success']) / len(qv_results) * 100
        
        logger.info(f"{q_v:<8.1f} {avg_cte:>8.3f}m    {avg_vel:>10.2f}m/s    {success_rate:>5.1f}%")
    
    logger.info("")
    logger.info(f"Results saved:")
    logger.info(f"  CSV: {csv_path}")
    logger.info(f"  JSON: {json_path}")
    logger.info("="*70)
    
    logger.info("\nAnalysis recommendations:")
    logger.info("  1. Compare CTE vs q_v: does higher weight compromise path tracking?")
    logger.info("  2. Analyze final velocity: does q_v improve velocity regulation?")
    logger.info("  3. Check q_v=0 case: validates importance of velocity tracking")
    logger.info("  4. Evaluate trade-off: path accuracy vs velocity tracking")
    
    return {'status': 'success', 'output_dir': str(output_dir)}


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
