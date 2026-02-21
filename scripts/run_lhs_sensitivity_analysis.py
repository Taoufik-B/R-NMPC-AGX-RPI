#!/usr/bin/env python3
"""
Latin Hypercube Sampling (LHS) based sensitivity analysis for NMPC parameters.

This script performs a comprehensive parameter space exploration using LHS to:
1. Sample parameter combinations efficiently
2. Evaluate multiple objectives (CTE, solve time, smoothness, comfort)
3. Generate data for Pareto optimization
4. Identify parameter interactions

Objectives to optimize (minimize):
- Cross-track error (CTE): tracking accuracy
- Solve time: computational efficiency
- Control effort: energy/comfort (jerk, acceleration changes)
- Safety margin: distance to boundaries

Author: Generated for PhD research
Date: November 2025
"""

import numpy as np
import pandas as pd
import subprocess
import json
import logging
from pathlib import Path
from datetime import datetime
from scipy.stats import qmc  # Latin Hypercube Sampling
import sys

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Parameter ranges for LHS sampling
PARAMETER_RANGES = {
    'horizon': (10, 30),              # N: prediction horizon
    'dt': (0.05, 0.20),               # sampling time (s)
    'q_xy': (50, 500),                # position tracking weight
    'q_psi': (50, 500),               # heading tracking weight
    'q_v': (10, 100),                 # velocity tracking weight
    'r_a': (10, 500),                 # acceleration penalty
    'r_xi': (10, 500),                # steering penalty
    'lambda_kappa': (0.0, 5.0),       # curvature penalty
    'kappa_crit': (0.1, 1.0),         # critical curvature threshold
}

# Scenarios to test
SCENARIOS = [
    'sc_carla_town_03_straight_0#010_10',
    'sc_carla_town_03_roundabout_r#010_10',
    'sc_carla_town_03_intersection_g#010_10'
]

SCENARIO_NAMES = {
    'sc_carla_town_03_straight_0#010_10': 'straight',
    'sc_carla_town_03_roundabout_r#010_10': 'roundabout',
    'sc_carla_town_03_intersection_g#010_10': 'intersection'
}

def generate_lhs_samples(n_samples=100, seed=42):
    """
    Generate Latin Hypercube samples for parameter space exploration.
    
    Args:
        n_samples: Number of parameter combinations to generate
        seed: Random seed for reproducibility
        
    Returns:
        DataFrame with sampled parameter combinations
    """
    logger.info(f"Generating {n_samples} LHS samples...")
    
    # Get parameter names and bounds
    param_names = list(PARAMETER_RANGES.keys())
    n_params = len(param_names)
    
    # Create Latin Hypercube sampler
    sampler = qmc.LatinHypercube(d=n_params, seed=seed)
    
    # Generate samples in [0,1]^d
    unit_samples = sampler.random(n=n_samples)
    
    # Scale to parameter ranges
    samples = {}
    for i, param in enumerate(param_names):
        lower, upper = PARAMETER_RANGES[param]
        samples[param] = unit_samples[:, i] * (upper - lower) + lower
    
    # Round discrete parameters
    samples['horizon'] = np.round(samples['horizon']).astype(int)
    
    df = pd.DataFrame(samples)
    
    logger.info(f"[OK] Generated {n_samples} samples covering {n_params} parameters")
    return df

def run_single_experiment(scenario, params, mode='simulation', timeout=300):
    """
    Run a single NMPC experiment with given parameters.
    
    Args:
        scenario: Scenario name
        params: Dictionary of parameter values
        mode: 'simulation' or 'carla'
        timeout: Max execution time in seconds
        
    Returns:
        Dictionary with results and objectives
    """
    # Get absolute path to sc.3 directory
    script_dir = Path(__file__).parent
    sc3_dir = script_dir.parent
    
    cmd = [
        'python', 'main_nmpc.py',
        '--mode', mode,
        '--scenario', scenario,
        '--horizon', str(int(params['horizon'])),
        '--dt', str(params['dt']),
        '--q-xy', str(params['q_xy']),
        '--q-psi', str(params['q_psi']),
        '--lambda-v', str(params['q_v']),
        '--lambda-a', str(params['r_a']),
        '--lambda-delta', str(params['r_xi']),
        '--lambda-kappa', str(params['lambda_kappa']),
        '--kappa-crit', str(params['kappa_crit'])
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(sc3_dir)
        )
        
        # Debug: log errors if any
        if result.returncode != 0 and result.stderr:
            logger.debug(f"Stderr: {result.stderr[:200]}")
        
        # Parse output
        metrics = parse_simulation_output(result.stdout)
        
        # Calculate objectives
        objectives = {
            'cte_mean': metrics.get('mean_cte', 999.0),
            'cte_max': metrics.get('max_cte', 999.0),
            'solve_time_avg': metrics.get('avg_solve_time', 999.0),
            'success': metrics.get('success', False),
            'distance': metrics.get('distance', 0.0),
            'completion': metrics.get('completion_pct', 0.0),
            'stderr': result.stderr[:200] if result.returncode != 0 else ''
        }
        
        return objectives
        
    except subprocess.TimeoutExpired:
        logger.warning(f"Timeout on {scenario}")
        return {
            'cte_mean': 999.0,
            'cte_max': 999.0,
            'solve_time_avg': 999.0,
            'success': False,
            'distance': 0.0,
            'completion': 0.0
        }
    except Exception as e:
        logger.error(f"Error running experiment: {e}")
        return {
            'cte_mean': 999.0,
            'cte_max': 999.0,
            'solve_time_avg': 999.0,
            'success': False,
            'distance': 0.0,
            'completion': 0.0
        }

def parse_simulation_output(output):
    """Parse simulation output to extract metrics."""
    metrics = {}
    
    for line in output.split('\n'):
        if 'Distance traveled:' in line:
            try:
                metrics['distance'] = float(line.split(':')[1].strip().rstrip('m'))
            except:
                pass
        elif 'Cross-track error (CTE):' in line:
            try:
                parts = line.split(',')
                for part in parts:
                    if 'mean=' in part:
                        metrics['mean_cte'] = float(part.split('mean=')[1].strip().rstrip('m'))
                    elif 'max=' in part:
                        metrics['max_cte'] = float(part.split('max=')[1].strip().rstrip('m'))
            except:
                pass
        elif 'solver time:' in line.lower():
            # Handle both "Average solve time:" and "Average solver time:"
            try:
                # Extract the number after the colon, before 'ms'
                time_str = line.split(':')[-1].strip()
                if 'ms' in time_str:
                    time_val = float(time_str.split('ms')[0].strip())
                    metrics['avg_solve_time'] = time_val
            except Exception as e:
                logger.debug(f"Failed to parse solver time from: {line[:100]}")
                pass
    
    # Calculate success
    metrics['success'] = (metrics.get('distance', 0) > 0 and 
                         metrics.get('mean_cte', 999) < 10)
    
    return metrics

def run_lhs_analysis(n_samples=100, mode='simulation'):
    """
    Main LHS sensitivity analysis function.
    
    Args:
        n_samples: Number of LHS samples to generate
        mode: 'simulation' or 'carla'
        
    Returns:
        DataFrame with all results
    """
    logger.info("╔═══════════════════════════════════════════════════════════════╗")
    logger.info("║     LHS-based Sensitivity Analysis for NMPC Parameters       ║")
    logger.info("╚═══════════════════════════════════════════════════════════════╝")
    logger.info("")
    
    # Generate LHS samples
    samples_df = generate_lhs_samples(n_samples)
    
    # Create results directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path('results/sensitivity_lhs')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run experiments for each scenario
    all_results = []
    
    for scenario in SCENARIOS:
        scenario_short = SCENARIO_NAMES[scenario]
        logger.info(f"\n{'='*65}")
        logger.info(f"Scenario: {scenario_short}")
        logger.info(f"{'='*65}\n")
        
        for idx, params in samples_df.iterrows():
            logger.info(f"Sample {idx+1}/{n_samples}: "
                       f"N={int(params['horizon'])}, "
                       f"dt={params['dt']:.3f}s, "
                       f"λκ={params['lambda_kappa']:.2f}")
            
            # Run experiment
            objectives = run_single_experiment(scenario, params, mode)
            
            # Store results
            result = {
                'sample_id': idx,
                'scenario': scenario,
                'scenario_short': scenario_short,
                **params.to_dict(),
                **objectives
            }
            all_results.append(result)
            
            # Log performance
            if objectives['success']:
                logger.info(f"  [OK] CTE={objectives['cte_mean']:.3f}m, "
                          f"solve={objectives['solve_time_avg']:.2f}ms")
            else:
                logger.info(f"  [FAIL] Failed")
    
    # Convert to DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Save results
    csv_file = output_dir / f'lhs_sensitivity_{timestamp}.csv'
    json_file = output_dir / f'lhs_sensitivity_{timestamp}.json'
    
    results_df.to_csv(csv_file, index=False)
    results_df.to_json(json_file, orient='records', indent=2)
    
    logger.info(f"\n[OK] Results saved:")
    logger.info(f"  - {csv_file}")
    logger.info(f"  - {json_file}")
    
    # Print summary statistics
    print_summary_statistics(results_df)
    
    return results_df

def print_summary_statistics(df):
    """Print summary statistics of the LHS analysis."""
    logger.info("\n" + "="*65)
    logger.info("SUMMARY STATISTICS")
    logger.info("="*65 + "\n")
    
    for scenario_short in df['scenario_short'].unique():
        scenario_df = df[df['scenario_short'] == scenario_short]
        success_df = scenario_df[scenario_df['success'] == True]
        
        logger.info(f"{scenario_short.capitalize()}:")
        logger.info(f"  Samples: {len(scenario_df)}")
        logger.info(f"  Success: {len(success_df)} ({100*len(success_df)/len(scenario_df):.1f}%)")
        
        if len(success_df) > 0:
            logger.info(f"  CTE mean: {success_df['cte_mean'].mean():.3f} ± {success_df['cte_mean'].std():.3f}m")
            logger.info(f"  CTE best: {success_df['cte_mean'].min():.3f}m")
            logger.info(f"  Solve time: {success_df['solve_time_avg'].mean():.2f} ± {success_df['solve_time_avg'].std():.2f}ms")
        logger.info("")

def main():
    """Main execution function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='LHS-based sensitivity analysis for NMPC parameters'
    )
    parser.add_argument(
        '--n-samples',
        type=int,
        default=100,
        help='Number of LHS samples to generate (default: 100)'
    )
    parser.add_argument(
        '--mode',
        choices=['simulation', 'carla'],
        default='simulation',
        help='Execution mode (default: simulation)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    # Run analysis
    results_df = run_lhs_analysis(
        n_samples=args.n_samples,
        mode=args.mode
    )
    
    logger.info("\n" + "="*65)
    logger.info("[OK] LHS Sensitivity Analysis Complete!")
    logger.info("="*65)
    logger.info("\nNext steps:")
    logger.info("1. Run Pareto optimization: python run_pareto_optimization.py")
    logger.info("2. Visualize results: python visualize_lhs_results.py")
    logger.info("3. Analyze parameter interactions: python analyze_interactions.py")
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
