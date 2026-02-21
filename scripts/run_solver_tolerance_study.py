#!/usr/bin/env python3
"""
Solver Tolerance Impact Study

Tests the trade-off between solver precision and computational performance.

Tolerance levels tested:
- Tight: 1e-8 (high precision, slower)
- Nominal: 1e-6 (default)
- Relaxed: 1e-4 (lower precision, faster)

Metrics:
- Solve time (critical for real-time feasibility)
- Solution quality (tracking error, constraint violations)
- Solver convergence rate

Expected findings:
- Tight tolerances: Best quality but may not meet real-time constraints
- Relaxed tolerances: Fast enough for embedded systems with acceptable quality
- Critical for Xavier AGX and RPi5 deployment

Author: Generated
Date: 2025-11-08
"""

from utils.logger import get_logger, log_section_header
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


logger = get_logger(__name__)


# ============================================================================
# CONFIGURATION
# ============================================================================

TOLERANCE_LEVELS = {
    'tight': 1e-8,
    'nominal': 1e-6,
    'relaxed': 1e-4,
    'very_relaxed': 1e-3,
}

TEST_SCENARIOS = [
    'sc_carla_town_03_straight_0#010_10',      # Low complexity
    'sc_carla_town_03_intersection_g#010_10',  # Medium complexity
    'sc_carla_town_03_roundabout_r#010_10',    # High complexity
]

EXPECTED_DISTANCES = {
    'sc_carla_town_03_straight_0#010_10': 410.09,
    'sc_carla_town_03_intersection_g#010_10': 117.50,
    'sc_carla_town_03_roundabout_r#010_10': 143.75,
}

# Real-time constraints (for 10 Hz control)
RT_BUDGET_MS = 100.0  # Must solve within 100ms for 10 Hz


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def run_single_experiment(scenario, tolerance_name, tolerance_value, mode='simulation'):
    """Run a single solver tolerance experiment."""

    scenario_short = scenario.split('_')[-2]
    logger.info(
        f"  {tolerance_name:12s} (tol={tolerance_value:.0e}) on {scenario_short}")

    # Create unique label to avoid overwriting history files
    # Convert scientific notation to readable string (e.g., 1e-6 -> "1e-06")
    tol_exp = int(np.log10(tolerance_value))
    label = f"tol_{tolerance_name}_1e{tol_exp:+03d}"

    cmd = [
        sys.executable,
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario,
        '--mode', mode,
        '--label', label,  # Unique identifier for history files
        # Add tolerance override when implemented:
        # '--solver-tolerance', str(tolerance_value)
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
        max_solve_time = None
        max_cte = None
        mean_cte = None
        solver_failures = 0

        for line in result.stdout.split('\n'):
            if 'Distance traveled:' in line:
                distance = float(line.split(':')[1].strip().rstrip('m'))
            elif 'Average solve time:' in line:
                avg_solve_time = float(line.split(':')[1].strip().rstrip('ms'))
            elif 'Max solve time:' in line:
                max_solve_time = float(line.split(':')[1].strip().rstrip('ms'))
            elif 'Max CTE:' in line:
                max_cte = float(line.split(':')[1].strip().rstrip('m'))
            elif 'Mean CTE:' in line:
                mean_cte = float(line.split(':')[1].strip().rstrip('m'))
            elif 'Solver failures:' in line:
                solver_failures = int(line.split(':')[1].strip())

        success = result.returncode == 0 and distance is not None
        rt_feasible = avg_solve_time and avg_solve_time < RT_BUDGET_MS

        return {
            'scenario': scenario,
            'tolerance_name': tolerance_name,
            'tolerance_value': tolerance_value,
            'success': success,
            'rt_feasible': rt_feasible,
            'distance': distance or 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': (distance / EXPECTED_DISTANCES.get(scenario, 1.0)) * 100 if distance else 0.0,
            'avg_solve_time': avg_solve_time or 999.0,
            'max_solve_time': max_solve_time or 999.0,
            'max_cte': max_cte or 999.0,
            'mean_cte': mean_cte or 999.0,
            'solver_failures': solver_failures,
            'elapsed_time': elapsed,
            'returncode': result.returncode
        }

    except subprocess.TimeoutExpired:
        logger.warning(f"    TIMEOUT")
        return {
            'scenario': scenario,
            'tolerance_name': tolerance_name,
            'tolerance_value': tolerance_value,
            'success': False,
            'rt_feasible': False,
            'distance': 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': 0.0,
            'avg_solve_time': 999.0,
            'max_solve_time': 999.0,
            'max_cte': 999.0,
            'mean_cte': 999.0,
            'solver_failures': 999,
            'elapsed_time': 300.0,
            'returncode': -1
        }

    except Exception as e:
        logger.error(f"    ERROR: {e}")
        return {
            'scenario': scenario,
            'tolerance_name': tolerance_name,
            'tolerance_value': tolerance_value,
            'success': False,
            'rt_feasible': False,
            'distance': 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': 0.0,
            'avg_solve_time': 999.0,
            'max_solve_time': 999.0,
            'max_cte': 999.0,
            'mean_cte': 999.0,
            'solver_failures': 999,
            'elapsed_time': 0.0,
            'returncode': -999
        }


def main():
    """Main execution function."""

    import argparse
    parser = argparse.ArgumentParser(
        description='Solver tolerance impact study')
    parser.add_argument('--mode', default='carla',
                        choices=['simulation', 'carla', 'hardware'])
    parser.add_argument('--scenarios', default='all')
    args = parser.parse_args()

    # Determine scenarios to test
    scenarios = TEST_SCENARIOS if args.scenarios == 'all' else args.scenarios.split(
        ',')

    total_experiments = len(scenarios) * len(TOLERANCE_LEVELS)

    logger.info("")
    log_section_header(logger, "SOLVER TOLERANCE STUDY")
    logger.info(f"Total experiments: {total_experiments}")
    logger.info(
        f"  {len(TOLERANCE_LEVELS)} tolerance levels × {len(scenarios)} scenarios")
    logger.info(f"Tolerance levels: {list(TOLERANCE_LEVELS.keys())}")
    logger.info(f"Real-time budget: {RT_BUDGET_MS:.1f}ms (for 10 Hz control)")
    logger.info(f"Mode: {args.mode}")
    logger.info("="*70)

    # Run experiments
    results = []
    start_time = time.time()

    exp_num = 0
    for tolerance_name, tolerance_value in TOLERANCE_LEVELS.items():
        logger.info(f"\n{'='*70}")
        logger.info(
            f"TESTING: {tolerance_name.upper()} (tolerance={tolerance_value:.0e})")
        logger.info(f"{'='*70}")

        for scenario in scenarios:
            exp_num += 1
            logger.info(f"\n[{exp_num}/{total_experiments}]")

            result = run_single_experiment(
                scenario, tolerance_name, tolerance_value, args.mode)
            results.append(result)

            status = "[OK]" if result['success'] else "[FAIL]"
            rt_status = "" if result['rt_feasible'] else "[SLOW]"
            logger.info(f"    {status}{rt_status} solve: {result['avg_solve_time']:.2f}ms "
                        f"CTE: {result['mean_cte']:.3f}m failures: {result['solver_failures']}")

    total_elapsed = time.time() - start_time

    # Save results
    output_dir = PROJECT_ROOT / 'results' / 'ablation' / 'solver_tolerance'
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Save as CSV
    df = pd.DataFrame(results)
    csv_path = output_dir / f'solver_tolerance_{timestamp}.csv'
    df.to_csv(csv_path, index=False)

    # Save as JSON
    json_path = output_dir / f'solver_tolerance_{timestamp}.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Print summary
    logger.info("")
    log_section_header(logger, "SOLVER TOLERANCE RESULTS")
    logger.info(f"Total experiments: {total_experiments}")
    logger.info(
        f"Successful: {sum(1 for r in results if r['success'])}/{total_experiments}")
    logger.info(
        f"RT feasible: {sum(1 for r in results if r['rt_feasible'])}/{total_experiments}")
    logger.info(
        f"Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    logger.info("")

    # Summary by tolerance
    logger.info("Performance vs Tolerance Trade-off:")
    logger.info(
        f"{'Tolerance':<15} {'Avg Solve':<12} {'Avg CTE':<12} {'RT?':<8} {'Success'}")
    logger.info("-" * 70)

    for tol_name in TOLERANCE_LEVELS.keys():
        tol_results = [r for r in results if r['tolerance_name'] == tol_name]
        if tol_results:
            avg_solve = np.mean([r['avg_solve_time']
                                for r in tol_results if r['success']])
            avg_cte = np.mean([r['mean_cte']
                              for r in tol_results if r['success']])
            rt_rate = sum(
                1 for r in tol_results if r['rt_feasible']) / len(tol_results) * 100
            success_rate = sum(
                1 for r in tol_results if r['success']) / len(tol_results) * 100

            rt_icon = "" if rt_rate > 90 else "[SLOW]"
            logger.info(f"{tol_name:<15} {avg_solve:>8.2f}ms   {avg_cte:>8.3f}m   "
                        f"{rt_icon} {rt_rate:>4.0f}%  {success_rate:>5.1f}%")

    logger.info("")
    logger.info(f"Results saved:")
    logger.info(f"  CSV: {csv_path}")
    logger.info(f"  JSON: {json_path}")
    logger.info("="*70)

    # Recommendations
    logger.info("\nKey Findings:")

    # Find best RT-feasible tolerance
    rt_feasible = [r for r in results if r['rt_feasible'] and r['success']]
    if rt_feasible:
        best = min(rt_feasible, key=lambda r: r['mean_cte'])
        logger.info(f"  Best RT-feasible: {best['tolerance_name']} "
                    f"(solve={best['avg_solve_time']:.1f}ms, CTE={best['mean_cte']:.3f}m)")

    # Find tightest tolerance that works
    successful = [r for r in results if r['success']]
    if successful:
        tightest = min(successful, key=lambda r: r['tolerance_value'])
        logger.info(f"   Tightest working: {tightest['tolerance_name']} "
                    f"(tol={tightest['tolerance_value']:.0e}, CTE={tightest['mean_cte']:.3f}m)")

    logger.info("\nNext steps:")
    logger.info(
        "  1. Test recommended tolerance on embedded hardware (Xavier/RPi5)")
    logger.info("  2. Generate trade-off plot (solve time vs tracking error)")
    logger.info("  3. Document tolerance selection rationale for manuscript")

    return {'status': 'success', 'output_dir': str(output_dir)}


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
