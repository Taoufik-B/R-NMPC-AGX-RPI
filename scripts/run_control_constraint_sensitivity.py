#!/usr/bin/env python3
"""
Control Constraint Sensitivity Analysis

Tests the impact of control input limits on performance:
- δ_max: Maximum steering angle
- δ_rate_max: Maximum steering rate
- a_max: Maximum acceleration/deceleration

Expected findings:
- Tighter constraints: Safer but may reduce tracking performance
- Looser constraints: Better tracking but potential safety issues
- Critical for understanding control authority requirements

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

# Control constraint variations
CONSTRAINT_TESTS = {
    'steering_angle': {
        'nominal': 0.6,  # rad (≈34°)
        'conservative': 0.4,  # rad (≈23°)
        'aggressive': 0.8,  # rad (≈46°)
    },
    'steering_rate': {
        'nominal': 0.5,  # rad/s
        'conservative': 0.3,  # rad/s
        'aggressive': 0.7,  # rad/s
    },
    'acceleration': {
        'nominal': 3.0,  # m/s²
        'conservative': 2.0,  # m/s²
        'aggressive': 4.0,  # m/s²
    },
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

def run_single_experiment(scenario, constraint_type, constraint_level, constraint_value, mode='simulation'):
    """Run a single control constraint experiment."""
    
    scenario_short = scenario.split('_')[-2]
    logger.info(f"  {constraint_type:15s} {constraint_level:12s} ({constraint_value}) on {scenario_short}")
    
    # Create unique label to avoid overwriting history files
    type_short = constraint_type.replace('_', '')[:8]  # e.g., "steering" -> "steering"
    level_short = constraint_level[:4]  # "nominal" -> "nomi", "conservative" -> "cons"
    label = f"ctrl_{type_short}_{level_short}"
    
    # Map constraint type to argument name
    constraint_arg_map = {
        'steering_angle': '--delta-max',
        'steering_rate': '--delta-rate-max',
        'acceleration': '--a-max'
    }
    
    cmd = [
        sys.executable,
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario,
        '--mode', mode,
        '--label', label,  # Unique identifier for history files
        constraint_arg_map[constraint_type], str(constraint_value)  # Override constraint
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
        constraint_violations = 0
        
        for line in result.stdout.split('\n'):
            if 'Distance traveled:' in line:
                distance = float(line.split(':')[1].strip().rstrip('m'))
            elif 'Max CTE:' in line:
                max_cte = float(line.split(':')[1].strip().rstrip('m'))
            elif 'Mean CTE:' in line:
                mean_cte = float(line.split(':')[1].strip().rstrip('m'))
            elif 'Constraint violations:' in line:
                constraint_violations = int(line.split(':')[1].strip())
        
        success = result.returncode == 0 and distance is not None
        
        return {
            'scenario': scenario,
            'constraint_type': constraint_type,
            'constraint_level': constraint_level,
            'constraint_value': constraint_value,
            'success': success,
            'distance': distance or 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': (distance / EXPECTED_DISTANCES.get(scenario, 1.0)) * 100 if distance else 0.0,
            'max_cte': max_cte or 999.0,
            'mean_cte': mean_cte or 999.0,
            'constraint_violations': constraint_violations,
            'elapsed_time': elapsed,
            'returncode': result.returncode
        }
        
    except Exception as e:
        logger.error(f"    ERROR: {e}")
        return {
            'scenario': scenario,
            'constraint_type': constraint_type,
            'constraint_level': constraint_level,
            'constraint_value': constraint_value,
            'success': False,
            'distance': 0.0,
            'expected_distance': EXPECTED_DISTANCES.get(scenario, 0.0),
            'completion_pct': 0.0,
            'max_cte': 999.0,
            'mean_cte': 999.0,
            'constraint_violations': 999,
            'elapsed_time': 0.0,
            'returncode': -999
        }


def main():
    """Main execution function."""
    
    import argparse
    parser = argparse.ArgumentParser(description='Control constraint sensitivity analysis')
    parser.add_argument('--mode', default='simulation', choices=['simulation', 'hardware'])
    parser.add_argument('--scenarios', default='all')
    args = parser.parse_args()
    
    scenarios = TEST_SCENARIOS if args.scenarios == 'all' else args.scenarios.split(',')
    
    total_experiments = len(scenarios) * sum(len(v) for v in CONSTRAINT_TESTS.values())
    
    logger.info("")
    log_section_header(logger, "CONTROL CONSTRAINT SENSITIVITY")
    logger.info(f"Total experiments: {total_experiments}")
    logger.info(f"Testing: {list(CONSTRAINT_TESTS.keys())}")
    logger.info(f"Mode: {args.mode}")
    logger.info("="*70)
    
    results = []
    start_time = time.time()
    
    exp_num = 0
    for constraint_type, levels in CONSTRAINT_TESTS.items():
        logger.info(f"\n{'='*70}")
        logger.info(f"TESTING: {constraint_type.upper()}")
        logger.info(f"{'='*70}")
        
        for level_name, value in levels.items():
            for scenario in scenarios:
                exp_num += 1
                logger.info(f"\n[{exp_num}/{total_experiments}]")
                
                result = run_single_experiment(scenario, constraint_type, level_name, value, args.mode)
                results.append(result)
                
                status = "[OK]" if result['success'] else "[FAIL]"
                logger.info(f"    {status} CTE: {result['mean_cte']:.3f}m violations: {result['constraint_violations']}")
    
    total_elapsed = time.time() - start_time
    
    # Save results
    output_dir = PROJECT_ROOT / 'results' / 'sensitivity' / 'control_constraints'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = output_dir / f'control_constraints_{timestamp}.csv'
    json_path = output_dir / f'control_constraints_{timestamp}.json'
    
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info("")
    log_section_header(logger, "RESULTS")
    logger.info(f"Total time: {total_elapsed:.1f}s")
    logger.info(f"Results saved to: {output_dir}")
    logger.info("="*70)
    
    return {'status': 'success', 'output_dir': str(output_dir)}


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
