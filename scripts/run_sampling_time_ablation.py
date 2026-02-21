#!/usr/bin/env python3
"""
Sampling Time Ablation Study (dT)

Tests the impact of discretization timestep on tracking performance and
computational burden.

Sampling times tested: dT ∈ {0.05, 0.1, 0.15, 0.2} seconds

Trade-offs:
- Smaller dT (0.05s): Better discretization accuracy, more frequent updates,
  but higher computational load (solver must run at 20 Hz)
- Larger dT (0.2s): Faster computation (5 Hz), but coarser discretization
  and potentially worse tracking

Expected findings:
- dT = 0.05s: Best tracking accuracy, highest computational cost
- dT = 0.10s: Good balance (current default, 10 Hz control)
- dT = 0.15s: Moderate performance, acceptable for most scenarios
- dT = 0.20s: Fastest, but may struggle with high-curvature paths

Critical for real-time feasibility analysis on embedded systems (Xavier AGX, RPi5).

Reference: Rawlings & Mayne (2009), "Model Predictive Control"

Author: Generated from scientific analysis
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

# Sampling time values to test (seconds)
DT_VALUES = [0.05, 0.1, 0.15, 0.2]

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

def run_single_experiment(scenario, dt, mode='carla'):
    """Run a single sampling time ablation experiment."""
    
    scenario_short = scenario.split('_')[-2] + '_' + scenario.split('_')[-1].split('#')[0]
    logger.info(f"  dT = {dt:5.2f}s on {scenario_short}")
    
    # Create unique label
    label = f"sampling_time_dt{int(dt*1000):03d}ms"
    
    cmd = [
        sys.executable,
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario,
        '--mode', mode,
        '--label', label,
        '--dt', str(dt)  # Override sampling time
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
        
        # Control frequency (Hz)
        control_freq = 1.0 / dt if dt > 0 else 0.0
        
        return {
            'scenario': scenario,
            'scenario_short': scenario_short,
            'dt': dt,
            'control_freq_hz': control_freq,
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
            'dt': dt,
            'control_freq_hz': 1.0/dt if dt > 0 else 0.0,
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
            'dt': dt,
            'control_freq_hz': 1.0/dt if dt > 0 else 0.0,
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
    parser = argparse.ArgumentParser(description='Sampling time ablation study')
    parser.add_argument('--mode', default='carla', choices=['simulation', 'carla', 'hardware'])
    parser.add_argument('--scenarios', default='all')
    parser.add_argument('--dts', default='all', help='Comma-separated dT values')
    args = parser.parse_args()
    
    # Determine scenarios and dT values to test
    scenarios = TEST_SCENARIOS if args.scenarios == 'all' else args.scenarios.split(',')
    dt_values = DT_VALUES if args.dts == 'all' else [float(x) for x in args.dts.split(',')]
    
    total_experiments = len(scenarios) * len(dt_values)
    
    logger.info("")
    log_section_header(logger, "SAMPLING TIME ABLATION STUDY (dT)")
    logger.info(f"Total experiments: {total_experiments} ({len(dt_values)} dT values × {len(scenarios)} scenarios)")
    logger.info(f"dT values (s): {dt_values}")
    logger.info(f"Control frequencies (Hz): {[f'{1.0/dt:.1f}' for dt in dt_values]}")
    logger.info(f"Scenarios: {len(scenarios)}")
    logger.info(f"Mode: {args.mode}")
    logger.info("")
    logger.info(" This study analyzes discretization vs computational trade-off")
    logger.info("="*70)
    
    # Run experiments
    results = []
    start_time = time.time()
    
    for exp_num, (scenario, dt) in enumerate(
        [(s, d) for s in scenarios for d in dt_values], 1
    ):
        logger.info(f"\n[{exp_num}/{total_experiments}] {scenario.split('#')[0].split('_')[-1]} dT={dt:.2f}s ({1.0/dt:.1f}Hz)")
        
        result = run_single_experiment(scenario, dt, args.mode)
        results.append(result)
        
        status = "[OK]" if result['success'] else "[FAIL]"
        logger.info(f"    {status} {result['distance']:.1f}m ({result['completion_pct']:.1f}%) "
                   f"CTE={result['max_cte']:.3f}m solve={result['avg_solve_time']:.2f}ms iters={result['total_iterations']}")
    
    total_elapsed = time.time() - start_time
    
    # Save results
    output_dir = PROJECT_ROOT / 'results' / 'ablation' / 'sampling_time'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save as CSV
    df = pd.DataFrame(results)
    csv_path = output_dir / f'sampling_time_ablation_{timestamp}.csv'
    df.to_csv(csv_path, index=False)
    
    # Save as JSON
    json_path = output_dir / f'sampling_time_ablation_{timestamp}.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    logger.info("")
    log_section_header(logger, "SAMPLING TIME ABLATION RESULTS")
    logger.info(f"Total experiments: {total_experiments}")
    logger.info(f"Successful: {sum(1 for r in results if r['success'])}/{total_experiments}")
    logger.info(f"Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    logger.info("")
    
    # Summary by dT
    logger.info("Performance by sampling time:")
    logger.info(f"{'dT (s)':<10} {'Freq (Hz)':<12} {'Avg CTE':<12} {'Avg Solve':<12} {'Success Rate'}")
    logger.info("-" * 70)
    
    for dt in sorted(set(r['dt'] for r in results)):
        dt_results = [r for r in results if r['dt'] == dt]
        freq = 1.0 / dt
        avg_cte = np.mean([r['max_cte'] for r in dt_results if r['success']])
        avg_solve = np.mean([r['avg_solve_time'] for r in dt_results if r['success']])
        success_rate = sum(1 for r in dt_results if r['success']) / len(dt_results) * 100
        
        logger.info(f"{dt:<10.2f} {freq:>8.1f}     {avg_cte:>8.3f}m    {avg_solve:>8.2f}ms    {success_rate:>5.1f}%")
    
    logger.info("")
    logger.info(f"Results saved:")
    logger.info(f"  CSV: {csv_path}")
    logger.info(f"  JSON: {json_path}")
    logger.info("="*70)
    
    logger.info("\nAnalysis recommendations:")
    logger.info("  1. Compare CTE vs dT: does smaller timestep improve tracking?")
    logger.info("  2. Analyze solve time vs dT: computational feasibility")
    logger.info("  3. Check iterations: smaller dT → more control updates")
    logger.info("  4. Real-time budget: is avg_solve_time < dT * 1000 (ms)?")
    
    return {'status': 'success', 'output_dir': str(output_dir)}


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
