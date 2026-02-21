#!/usr/bin/env python3
"""
Sampling Time Sensitivity Analysis

Tests the impact of control update frequency (sampling time dt) on:
- Tracking performance
- Computational feasibility
- Control stability

Sampling times tested: dt ∈ {0.05, 0.1, 0.15} seconds
Corresponding frequencies: {20, 10, 6.67} Hz

Expected findings:
- Shorter dt (higher freq): Better tracking but higher computational load
- Longer dt (lower freq): Reduced computation but potential instability
- Critical for embedded system deployment

Author: Generated
Date: 2025-11-08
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

SAMPLING_TIMES = {
    'fast': 0.05,      # 20 Hz - High frequency
    'nominal': 0.1,    # 10 Hz - Standard
    'slow': 0.15,      # 6.67 Hz - Low frequency
}

TEST_SCENARIOS = [
    'sc_carla_town_03_straight_0#010_10',
    'sc_carla_town_03_intersection_g#010_10',
    'sc_carla_town_03_roundabout_r#010_10',
]

EXPECTED_DISTANCES = {
    'sc_carla_town_03_straight_0#010_10': 410.09,
    'sc_carla_town_03_intersection_g#010_10': 117.50,
    'sc_carla_town_03_roundabout_r#010_10': 143.75,
}


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def run_single_experiment(scenario, dt_name, dt_value, mode='simulation'):
    """Run a single sampling time experiment."""
    
    scenario_short = scenario.split('_')[-2]
    freq = 1.0 / dt_value
    logger.info(f"  dt={dt_value:.3f}s ({freq:.1f} Hz) on {scenario_short}")
    
    # Create unique label to avoid overwriting history files
    dt_str = f"{int(dt_value*1000):03d}ms"  # e.g., 0.05 -> "050ms", 0.1 -> "100ms"
    label = f"dt_{dt_str}"
    
    
    cmd = [
        sys.executable,
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario,
        '--mode', mode,
        '--label', label,  # Unique identifier for history files
        '--dt', str(dt_value)  # Override sampling time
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
        
        # Parse results
        distance = None
        avg_solve_time = None
        max_cte = None
        mean_cte = None
        
        for line in result.stdout.split('\n'):
            if 'Distance traveled:' in line:
                distance = float(line.split(':')[1].strip().rstrip('m'))
            elif 'Average solve time:' in line:
                avg_solve_time = float(line.split(':')[1].strip().rstrip('ms'))
            elif 'Max CTE:' in line:
                max_cte = float(line.split(':')[1].strip().rstrip('m'))
            elif 'Mean CTE:' in line:
                mean_cte = float(line.split(':')[1].strip().rstrip('m'))
        
        success = result.returncode == 0 and distance is not None
        
        # Check real-time feasibility
        rt_budget = dt_value * 1000  # Convert to ms
        rt_feasible = avg_solve_time and avg_solve_time < rt_budget
        
        return {
            'scenario': scenario,
            'dt_name': dt_name,
            'dt_value': dt_value,
            'frequency': 1.0 / dt_value,
            'success': success,
            'rt_feasible': rt_feasible,
            'distance': distance or 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': (distance / EXPECTED_DISTANCES.get(scenario, 1.0)) * 100 if distance else 0.0,
            'avg_solve_time': avg_solve_time or 999.0,
            'rt_budget': rt_budget,
            'rt_margin': rt_budget - (avg_solve_time or 999.0),
            'max_cte': max_cte or 999.0,
            'mean_cte': mean_cte or 999.0,
            'elapsed_time': elapsed,
            'returncode': result.returncode
        }
        
    except Exception as e:
        logger.error(f"    ERROR: {e}")
        return {
            'scenario': scenario,
            'dt_name': dt_name,
            'dt_value': dt_value,
            'frequency': 1.0 / dt_value,
            'success': False,
            'rt_feasible': False,
            'distance': 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': 0.0,
            'avg_solve_time': 999.0,
            'rt_budget': dt_value * 1000,
            'rt_margin': -999.0,
            'max_cte': 999.0,
            'mean_cte': 999.0,
            'elapsed_time': 0.0,
            'returncode': -999
        }


def main():
    """Main execution function."""
    
    import argparse
    parser = argparse.ArgumentParser(description='Sampling time sensitivity analysis')
    parser.add_argument('--mode', default='simulation', choices=['simulation', 'hardware'])
    parser.add_argument('--scenarios', default='all')
    args = parser.parse_args()
    
    scenarios = TEST_SCENARIOS if args.scenarios == 'all' else args.scenarios.split(',')
    
    total_experiments = len(scenarios) * len(SAMPLING_TIMES)
    
    logger.info("")
    log_section_header(logger, "SAMPLING TIME SENSITIVITY")
    logger.info(f"Total experiments: {total_experiments}")
    logger.info(f"Sampling times: {list(SAMPLING_TIMES.keys())}")
    logger.info(f"Mode: {args.mode}")
    logger.info("="*70)
    
    results = []
    start_time = time.time()
    
    exp_num = 0
    for dt_name, dt_value in SAMPLING_TIMES.items():
        freq = 1.0 / dt_value
        logger.info(f"\n{'='*70}")
        logger.info(f"TESTING: {dt_name.upper()} (dt={dt_value:.3f}s, {freq:.1f} Hz)")
        logger.info(f"{'='*70}")
        
        for scenario in scenarios:
            exp_num += 1
            logger.info(f"\n[{exp_num}/{total_experiments}]")
            
            result = run_single_experiment(scenario, dt_name, dt_value, args.mode)
            results.append(result)
            
            status = "[OK]" if result['success'] else "[FAIL]"
            rt_icon = "" if result['rt_feasible'] else "[SLOW]"
            logger.info(f"    {status}{rt_icon} solve: {result['avg_solve_time']:.2f}ms "
                       f"(budget: {result['rt_budget']:.1f}ms) CTE: {result['mean_cte']:.3f}m")
    
    total_elapsed = time.time() - start_time
    
    # Save results
    output_dir = PROJECT_ROOT / 'results' / 'sensitivity' / 'sampling_time'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = output_dir / f'sampling_time_{timestamp}.csv'
    json_path = output_dir / f'sampling_time_{timestamp}.json'
    
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    logger.info("")
    log_section_header(logger, "SAMPLING TIME RESULTS")
    logger.info(f"Total experiments: {total_experiments}")
    logger.info(f"Successful: {sum(1 for r in results if r['success'])}/{total_experiments}")
    logger.info(f"RT feasible: {sum(1 for r in results if r['rt_feasible'])}/{total_experiments}")
    logger.info(f"Total time: {total_elapsed:.1f}s")
    logger.info("")
    
    # Summary by sampling time
    logger.info("Performance vs Sampling Time:")
    logger.info(f"{'dt (s)':<10} {'Freq (Hz)':<12} {'Avg CTE':<12} {'Avg Solve':<12} {'RT?'}")
    logger.info("-" * 70)
    
    for dt_name in SAMPLING_TIMES.keys():
        dt_results = [r for r in results if r['dt_name'] == dt_name]
        if dt_results:
            avg_cte = np.mean([r['mean_cte'] for r in dt_results if r['success']])
            avg_solve = np.mean([r['avg_solve_time'] for r in dt_results if r['success']])
            rt_rate = sum(1 for r in dt_results if r['rt_feasible']) / len(dt_results) * 100
            freq = dt_results[0]['frequency']
            
            rt_icon = "" if rt_rate > 90 else "[SLOW]"
            logger.info(f"{dt_results[0]['dt_value']:<10.3f} {freq:<12.1f} "
                       f"{avg_cte:>8.3f}m   {avg_solve:>8.2f}ms   {rt_icon} {rt_rate:>4.0f}%")
    
    logger.info("")
    logger.info(f"Results saved:")
    logger.info(f"  CSV: {csv_path}")
    logger.info(f"  JSON: {json_path}")
    logger.info("="*70)
    
    logger.info("\nKey Findings:")
    # Find best trade-off
    successful = [r for r in results if r['success'] and r['rt_feasible']]
    if successful:
        best = min(successful, key=lambda r: r['mean_cte'])
        logger.info(f"  Best RT-feasible: dt={best['dt_value']:.3f}s ({best['frequency']:.1f} Hz)")
        logger.info(f"     CTE={best['mean_cte']:.3f}m, solve={best['avg_solve_time']:.1f}ms")
    
    logger.info("\nNext steps:")
    logger.info("  1. Validate recommended dt on embedded hardware")
    logger.info("  2. Consider adaptive sampling rate based on scenario complexity")
    logger.info("  3. Test on Xavier AGX and RPi5 with actual timing constraints")
    
    return {'status': 'success', 'output_dir': str(output_dir)}


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
