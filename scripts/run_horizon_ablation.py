#!/usr/bin/env python3
"""
Prediction Horizon Ablation Study

Tests the impact of prediction horizon N on:
- Tracking performance (CTE, heading error)
- Computational efficiency (solve time)
- Control stability (constraint violations)

Horizons tested: N ∈ {10, 15, 20, 25, 30} steps

Expected findings:
- Longer horizons: Better tracking but slower solve times
- Shorter horizons: Faster but more reactive/aggressive
- Sweet spot: Balance between performance and real-time feasibility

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

HORIZONS_TO_TEST = [10, 15, 20, 25, 30]

TEST_SCENARIOS = [
    'sc_carla_town_03_straight_0#010_10',      # Low curvature - straight road
    'sc_carla_town_03_intersection_g#010_10',  # Medium curvature - intersection
    'sc_carla_town_03_roundabout_r#010_10',    # High curvature - roundabout
]

EXPECTED_DISTANCES = {
    'sc_carla_town_03_straight_0#010_10': 410.09,
    'sc_carla_town_03_intersection_g#010_10': 117.50,
    'sc_carla_town_03_roundabout_r#010_10': 143.75,
}

# Main manuscript scenarios (no euler/extra scenarios)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def run_single_experiment(scenario, horizon, mode='simulation'):
    """Run a single horizon ablation experiment."""

    logger.info(
        f"  Testing N={horizon:2d} on {scenario.split('_')[-2]}_{scenario.split('_')[-1][:10]}")

    # Create unique label to avoid overwriting history files
    label = f"horizon_N{horizon:02d}"

    cmd = [
        sys.executable,
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario,
        '--mode', mode,
        '--label', label,  # Unique identifier for history files
        '--horizon', str(horizon)  # Override prediction horizon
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

        for line in result.stdout.split('\n'):
            if 'Distance traveled:' in line:
                distance = float(line.split(':')[1].strip().rstrip('m'))
            elif 'Average solve time:' in line or 'Average solver time:' in line:
                avg_solve_time = float(line.split(
                    ':')[1].strip().split()[0].rstrip('ms'))
            elif 'Cross-track error (CTE):' in line:
                # Parse: "Cross-track error (CTE): mean=0.125m, max=4.023m"
                try:
                    parts = line.split(',')
                    for part in parts:
                        if 'mean=' in part:
                            mean_cte = float(part.split('mean=')[
                                             1].strip().rstrip('m'))
                        elif 'max=' in part:
                            max_cte = float(part.split('max=')[
                                            1].strip().rstrip('m'))
                except:
                    pass

        success = result.returncode == 0 and distance is not None

        return {
            'scenario': scenario,
            'horizon': horizon,
            'success': success,
            'distance': distance or 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': (distance / EXPECTED_DISTANCES.get(scenario, 1.0)) * 100 if distance else 0.0,
            'avg_solve_time': avg_solve_time or 0.0,
            'max_cte': max_cte or 999.0,
            'mean_cte': mean_cte or 999.0,
            'elapsed_time': elapsed,
            'returncode': result.returncode
        }

    except subprocess.TimeoutExpired:
        logger.warning(f"    TIMEOUT (>300s)")
        return {
            'scenario': scenario,
            'horizon': horizon,
            'success': False,
            'distance': 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': 0.0,
            'avg_solve_time': 999.0,
            'max_cte': 999.0,
            'mean_cte': 999.0,
            'elapsed_time': 300.0,
            'returncode': -1
        }

    except Exception as e:
        logger.error(f"    ERROR: {e}")
        return {
            'scenario': scenario,
            'horizon': horizon,
            'success': False,
            'distance': 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': 0.0,
            'avg_solve_time': 999.0,
            'max_cte': 999.0,
            'mean_cte': 999.0,
            'elapsed_time': 0.0,
            'returncode': -999
        }


def main():
    """Main execution function."""

    import argparse
    parser = argparse.ArgumentParser(
        description='Prediction horizon ablation study')
    parser.add_argument('--mode', default='carla',
                        choices=['simulation', 'carla', 'hardware'])
    parser.add_argument('--scenarios', default='all')
    parser.add_argument('--horizons', default='all',
                        help='Comma-separated horizon values')
    args = parser.parse_args()

    # Determine scenarios and horizons to test
    scenarios = TEST_SCENARIOS if args.scenarios == 'all' else args.scenarios.split(
        ',')
    horizons = HORIZONS_TO_TEST if args.horizons == 'all' else [
        int(h) for h in args.horizons.split(',')]

    total_experiments = len(scenarios) * len(horizons)

    logger.info("")
    log_section_header(logger, "HORIZON ABLATION STUDY")
    logger.info(
        f"Total experiments: {total_experiments} ({len(horizons)} horizons × {len(scenarios)} scenarios)")
    logger.info(f"Horizons: {horizons}")
    logger.info(f"Scenarios: {len(scenarios)}")
    logger.info(f"Mode: {args.mode}")
    logger.info("="*70)

    # Run experiments
    results = []
    start_time = time.time()

    for exp_num, (scenario, horizon) in enumerate(
        [(s, h) for s in scenarios for h in horizons], 1
    ):
        logger.info(
            f"\n[{exp_num}/{total_experiments}] {scenario.split('#')[0].split('_')[-1]} N={horizon}")

        result = run_single_experiment(scenario, horizon, args.mode)
        results.append(result)

        status = "[OK]" if result['success'] else "[FAIL]"
        logger.info(f"    {status} {result['distance']:.1f}m ({result['completion_pct']:.1f}%) "
                    f"solve={result['avg_solve_time']:.2f}ms CTE={result['max_cte']:.3f}m")

    total_elapsed = time.time() - start_time

    # Save results
    output_dir = PROJECT_ROOT / 'results' / 'ablation' / 'horizon'
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Save as CSV
    df = pd.DataFrame(results)
    csv_path = output_dir / f'horizon_ablation_{timestamp}.csv'
    df.to_csv(csv_path, index=False)

    # Save as JSON
    json_path = output_dir / f'horizon_ablation_{timestamp}.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Print summary
    logger.info("")
    log_section_header(logger, "HORIZON ABLATION RESULTS")
    logger.info(f"Total experiments: {total_experiments}")
    logger.info(
        f"Successful: {sum(1 for r in results if r['success'])}/{total_experiments}")
    logger.info(
        f"Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    logger.info("")

    # Summary by horizon
    logger.info("Performance by horizon:")
    logger.info(
        f"{'Horizon':<10} {'Avg CTE':<12} {'Avg Solve':<12} {'Success Rate'}")
    logger.info("-" * 70)

    for horizon in sorted(set(r['horizon'] for r in results)):
        horizon_results = [r for r in results if r['horizon'] == horizon]
        avg_cte = np.mean([r['max_cte']
                          for r in horizon_results if r['success']])
        avg_solve = np.mean([r['avg_solve_time']
                            for r in horizon_results if r['success']])
        success_rate = sum(
            1 for r in horizon_results if r['success']) / len(horizon_results) * 100

        logger.info(
            f"N={horizon:<7} {avg_cte:>8.3f}m    {avg_solve:>8.2f}ms    {success_rate:>5.1f}%")

    logger.info("")
    logger.info(f"Results saved:")
    logger.info(f"  CSV: {csv_path}")
    logger.info(f"  JSON: {json_path}")
    logger.info("="*70)

    return {'status': 'success', 'output_dir': str(output_dir)}


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
