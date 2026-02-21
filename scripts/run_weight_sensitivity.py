#!/usr/bin/env python3
"""
Weight Parameter Sensitivity Analysis

Tests the impact of cost function weights on controller performance:
- λ_κ: Curvature tracking weight
- λ_v: Velocity tracking weight
- λ_δ: Steering smoothness weight
- λ_a: Acceleration smoothness weight

Strategy: One-at-a-time sensitivity analysis
- Vary each weight around nominal value (0.5×, 1×, 2×, 5×)
- Keep other weights constant

Expected findings:
- High λ_κ: Tighter curvature tracking, more aggressive steering
- High λ_v: Better speed tracking, potentially worse path following
- High λ_δ, λ_a: Smoother controls, potentially worse tracking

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

# Nominal weight values (from your current config)
NOMINAL_WEIGHTS = {
    'lambda_kappa': 1.0,
    'lambda_v': 1.0,
    'lambda_delta': 0.1,
    'lambda_a': 0.1,
}

# Sensitivity multipliers
MULTIPLIERS = [0.5, 1.0, 2.0, 5.0]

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

def run_single_experiment(scenario, weight_name, multiplier, mode='simulation'):
    """Run a single weight sensitivity experiment."""

    scenario_short = scenario.split('_')[-2]
    logger.info(f"  {weight_name:15s} × {multiplier:3.1f} on {scenario_short}")

    # Create unique label to avoid overwriting history files
    weight_short = weight_name.replace('lambda_', '')
    label = f"weight_{weight_short}_x{multiplier:.1f}".replace('.', 'p')

    # Calculate weight override value
    weight_value = NOMINAL_WEIGHTS[weight_name] * multiplier

    cmd = [
        sys.executable,
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario,
        '--mode', mode,
        '--label', label,  # Unique identifier for history files
        # Override weight parameter
        f'--{weight_name.replace("_", "-")}', str(weight_value)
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
        max_cte = None
        mean_cte = None
        max_delta = None
        max_delta_rate = None

        for line in result.stdout.split('\n'):
            if 'Distance traveled:' in line:
                distance = float(line.split(':')[1].strip().rstrip('m'))
            elif 'Max CTE:' in line:
                max_cte = float(line.split(':')[1].strip().rstrip('m'))
            elif 'Mean CTE:' in line:
                mean_cte = float(line.split(':')[1].strip().rstrip('m'))

        success = result.returncode == 0 and distance is not None

        return {
            'scenario': scenario,
            'weight_name': weight_name,
            'multiplier': multiplier,
            'weight_value': NOMINAL_WEIGHTS[weight_name] * multiplier,
            'success': success,
            'distance': distance or 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': (distance / EXPECTED_DISTANCES.get(scenario, 1.0)) * 100 if distance else 0.0,
            'max_cte': max_cte or 999.0,
            'mean_cte': mean_cte or 999.0,
            'elapsed_time': elapsed,
            'returncode': result.returncode
        }

    except subprocess.TimeoutExpired:
        logger.warning(f"    TIMEOUT")
        return {
            'scenario': scenario,
            'weight_name': weight_name,
            'multiplier': multiplier,
            'weight_value': NOMINAL_WEIGHTS[weight_name] * multiplier,
            'success': False,
            'distance': 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': 0.0,
            'max_cte': 999.0,
            'mean_cte': 999.0,
            'elapsed_time': 300.0,
            'returncode': -1
        }

    except Exception as e:
        logger.error(f"    ERROR: {e}")
        return {
            'scenario': scenario,
            'weight_name': weight_name,
            'multiplier': multiplier,
            'weight_value': NOMINAL_WEIGHTS[weight_name] * multiplier,
            'success': False,
            'distance': 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': 0.0,
            'max_cte': 999.0,
            'mean_cte': 999.0,
            'elapsed_time': 0.0,
            'returncode': -999
        }


def main():
    """Main execution function."""

    import argparse
    parser = argparse.ArgumentParser(
        description='Weight parameter sensitivity analysis')
    parser.add_argument('--mode', default='carla',
                        choices=['simulation', 'carla', 'hardware'])
    parser.add_argument('--scenarios', default='all')
    parser.add_argument('--weights', default='all',
                        help='Comma-separated weight names')
    args = parser.parse_args()

    # Determine scenarios and weights to test
    scenarios = TEST_SCENARIOS if args.scenarios == 'all' else args.scenarios.split(
        ',')
    weights = list(NOMINAL_WEIGHTS.keys()
                   ) if args.weights == 'all' else args.weights.split(',')

    total_experiments = len(scenarios) * len(weights) * len(MULTIPLIERS)

    logger.info("")
    log_section_header(logger, "WEIGHT SENSITIVITY ANALYSIS")
    logger.info(f"Total experiments: {total_experiments}")
    logger.info(
        f"  {len(weights)} weights × {len(MULTIPLIERS)} multipliers × {len(scenarios)} scenarios")
    logger.info(f"Weights: {', '.join(weights)}")
    logger.info(f"Multipliers: {MULTIPLIERS}")
    logger.info(f"Mode: {args.mode}")
    logger.info("="*70)

    # Run experiments
    results = []
    start_time = time.time()

    exp_num = 0
    for weight_name in weights:
        logger.info(f"\n{'='*70}")
        logger.info(f"TESTING: {weight_name}")
        logger.info(f"{'='*70}")

        for scenario in scenarios:
            for multiplier in MULTIPLIERS:
                exp_num += 1
                logger.info(f"\n[{exp_num}/{total_experiments}]")

                result = run_single_experiment(
                    scenario, weight_name, multiplier, args.mode)
                results.append(result)

                status = "[OK]" if result['success'] else "[FAIL]"
                logger.info(
                    f"    {status} CTE: {result['mean_cte']:.3f}m (max: {result['max_cte']:.3f}m)")

    total_elapsed = time.time() - start_time

    # Save results
    output_dir = PROJECT_ROOT / 'results' / 'sensitivity' / 'weights'
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Save as CSV
    df = pd.DataFrame(results)
    csv_path = output_dir / f'weight_sensitivity_{timestamp}.csv'
    df.to_csv(csv_path, index=False)

    # Save as JSON
    json_path = output_dir / f'weight_sensitivity_{timestamp}.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Print summary
    logger.info("")
    log_section_header(logger, "WEIGHT SENSITIVITY RESULTS")
    logger.info(f"Total experiments: {total_experiments}")
    logger.info(
        f"Successful: {sum(1 for r in results if r['success'])}/{total_experiments}")
    logger.info(
        f"Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    logger.info("")

    # Summary by weight
    logger.info("Sensitivity by weight parameter:")
    logger.info(
        f"{'Weight':<20} {'Multiplier':<12} {'Avg CTE':<12} {'Success Rate'}")
    logger.info("-" * 70)

    for weight_name in weights:
        for multiplier in MULTIPLIERS:
            weight_results = [r for r in results
                              if r['weight_name'] == weight_name and r['multiplier'] == multiplier]
            if weight_results:
                avg_cte = np.mean([r['mean_cte']
                                  for r in weight_results if r['success']])
                success_rate = sum(
                    1 for r in weight_results if r['success']) / len(weight_results) * 100

                logger.info(
                    f"{weight_name:<20} {multiplier:<12.1f} {avg_cte:>8.3f}m    {success_rate:>5.1f}%")

    logger.info("")
    logger.info(f"Results saved:")
    logger.info(f"  CSV: {csv_path}")
    logger.info(f"  JSON: {json_path}")
    logger.info("="*70)

    logger.info("\nNext steps:")
    logger.info("  1. Generate sensitivity plots (weight vs CTE)")
    logger.info("  2. Identify acceptable weight ranges")
    logger.info("  3. Check for interactions between weights")

    return {'status': 'success', 'output_dir': str(output_dir)}


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
