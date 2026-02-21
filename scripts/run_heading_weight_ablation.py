#!/usr/bin/env python3
"""
Heading Weight Ablation Study (q_ψ)

Tests the impact of heading tracking weight on controller behavior.

Heading weight q_ψ (Q[2]) penalizes deviations from the reference heading angle.

Weight values tested: q_ψ ∈ {3, 6, 12, 24} (baseline: 6)

Trade-offs:
- Higher q_ψ: Stricter heading tracking, may sacrifice lateral position
- Lower q_ψ: More relaxed heading, better lateral position tracking

Expected findings:
- q_ψ = 3: Relaxed heading, prioritizes lateral position
- q_ψ = 6: Nominal balance (current default)
- q_ψ = 12: Stricter heading control
- q_ψ = 24: Very tight heading tracking, may compromise lateral accuracy

This is particularly important for understanding the relative weighting
between lateral position (q_x, q_y) and heading orientation (q_ψ).

Reference: Falcone et al. (2007), "Predictive Active Steering Control"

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

# Heading tracking weight values to test (Q[2])
Q_PSI_VALUES = [3, 6, 12, 24]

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

def run_single_experiment(scenario, q_psi, mode='carla'):
    """Run a single heading weight ablation experiment."""
    
    scenario_short = scenario.split('_')[-2] + '_' + scenario.split('_')[-1].split('#')[0]
    logger.info(f"  q_ψ = {q_psi:5.1f} on {scenario_short}")
    
    # Create unique label
    label = f"heading_weight_qpsi{int(q_psi):02d}"
    
    cmd = [
        sys.executable,
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario,
        '--mode', mode,
        '--label', label,
        '--q-psi', str(q_psi)  # Override heading tracking weight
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
            'q_psi': q_psi,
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
            'q_psi': q_psi,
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
            'q_psi': q_psi,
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
    parser = argparse.ArgumentParser(description='Heading weight ablation study')
    parser.add_argument('--mode', default='carla', choices=['simulation', 'carla', 'hardware'])
    parser.add_argument('--scenarios', default='all')
    parser.add_argument('--weights', default='all', help='Comma-separated q_ψ values')
    args = parser.parse_args()
    
    # Determine scenarios and weights to test
    scenarios = TEST_SCENARIOS if args.scenarios == 'all' else args.scenarios.split(',')
    q_psi_values = Q_PSI_VALUES if args.weights == 'all' else [float(x) for x in args.weights.split(',')]
    
    total_experiments = len(scenarios) * len(q_psi_values)
    
    logger.info("")
    log_section_header(logger, "HEADING WEIGHT ABLATION STUDY (q_ψ)")
    logger.info(f"Total experiments: {total_experiments} ({len(q_psi_values)} weights × {len(scenarios)} scenarios)")
    logger.info(f"q_ψ values: {q_psi_values} (baseline: 6)")
    logger.info(f"Scenarios: {len(scenarios)}")
    logger.info(f"Mode: {args.mode}")
    logger.info("")
    logger.info(" This study analyzes heading vs lateral position trade-off")
    logger.info("="*70)
    
    # Run experiments
    results = []
    start_time = time.time()
    
    for exp_num, (scenario, q_psi) in enumerate(
        [(s, q) for s in scenarios for q in q_psi_values], 1
    ):
        logger.info(f"\n[{exp_num}/{total_experiments}] {scenario.split('#')[0].split('_')[-1]} q_ψ={q_psi:.1f}")
        
        result = run_single_experiment(scenario, q_psi, args.mode)
        results.append(result)
        
        status = "[OK]" if result['success'] else "[FAIL]"
        logger.info(f"    {status} {result['distance']:.1f}m ({result['completion_pct']:.1f}%) "
                   f"CTE={result['max_cte']:.3f}m solve={result['avg_solve_time']:.2f}ms")
    
    total_elapsed = time.time() - start_time
    
    # Save results
    output_dir = PROJECT_ROOT / 'results' / 'ablation' / 'heading_weight'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save as CSV
    df = pd.DataFrame(results)
    csv_path = output_dir / f'heading_weight_ablation_{timestamp}.csv'
    df.to_csv(csv_path, index=False)
    
    # Save as JSON
    json_path = output_dir / f'heading_weight_ablation_{timestamp}.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    logger.info("")
    log_section_header(logger, "HEADING WEIGHT ABLATION RESULTS")
    logger.info(f"Total experiments: {total_experiments}")
    logger.info(f"Successful: {sum(1 for r in results if r['success'])}/{total_experiments}")
    logger.info(f"Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    logger.info("")
    
    # Summary by weight
    logger.info("Performance by heading weight:")
    logger.info(f"{'q_ψ':<10} {'Avg CTE':<12} {'Avg Time':<12} {'Success Rate'}")
    logger.info("-" * 70)
    
    for q_psi in sorted(set(r['q_psi'] for r in results)):
        qpsi_results = [r for r in results if r['q_psi'] == q_psi]
        avg_cte = np.mean([r['max_cte'] for r in qpsi_results if r['success']])
        avg_time = np.mean([r['elapsed_time'] for r in qpsi_results if r['success']])
        success_rate = sum(1 for r in qpsi_results if r['success']) / len(qpsi_results) * 100
        
        logger.info(f"{q_psi:<10.1f} {avg_cte:>8.3f}m    {avg_time:>8.2f}s    {success_rate:>5.1f}%")
    
    logger.info("")
    logger.info(f"Results saved:")
    logger.info(f"  CSV: {csv_path}")
    logger.info(f"  JSON: {json_path}")
    logger.info("="*70)
    
    logger.info("\nAnalysis recommendations:")
    logger.info("  1. Compare CTE vs q_ψ: heading control effect on lateral tracking")
    logger.info("  2. Analyze heading errors: direct measurement of heading tracking")
    logger.info("  3. Check intersection/roundabout: heading importance in turns")
    logger.info("  4. Evaluate trade-off: heading accuracy vs lateral position")
    
    return {'status': 'success', 'output_dir': str(output_dir)}


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
