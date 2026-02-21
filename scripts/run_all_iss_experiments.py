#!/usr/bin/env python3
"""
Run ALL ISS Experiments in Sequence
- Experiment 1a: Curvature Error (ε_κ)
- Experiment 1b: Model Mismatch (δ)
- Experiment 1c: Sensor Noise (σ)
- Experiment 2: ISS Margin Study

This runs the complete ISS characterization suite for the paper.
"""

import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent

EXPERIMENTS = [
    {
        'name': 'Experiment 1a: Curvature Error',
        'script': 'scripts/run_curvature_study.py',
        'description': 'Tests ε_κ ∈ {0, 0.01, 0.02, 0.05} for 7 scenarios (28 tests)',
    },
    {
        'name': 'Experiment 1b: Model Mismatch',
        'script': 'scripts/run_model_mismatch_study.py',
        'description': 'Tests δ ∈ {0, 2, 5, 10}% for 7 scenarios (28 tests)',
    },
    {
        'name': 'Experiment 1c: Sensor Noise',
        'script': 'scripts/run_sensor_noise_study.py',
        'description': 'Tests σ ∈ {0, 0.05, 0.1, 0.2}m for 7 scenarios (28 tests)',
    },
    {
        'name': 'Experiment 2: ISS Margin Study',
        'script': 'scripts/run_iss_margin_study.py',
        'description': 'Tests multiple disturbance combinations for margin analysis',
    }
]

def run_experiment(exp):
    """Run a single ISS experiment."""
    print("\n" + "=" * 100)
    print(f"  {exp['name']}")
    print("=" * 100)
    print(f"  {exp['description']}")
    print(f"  Script: {exp['script']}")
    print("=" * 100)
    print()
    
    script_path = PROJECT_ROOT / exp['script']
    if not script_path.exists():
        print(f"  [FAIL] Script not found: {script_path}")
        return False
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path), '--mode', 'simulation'],
            cwd=PROJECT_ROOT,
            timeout=3600  # 1 hour timeout per experiment
        )
        
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            print(f"\n  [OK] {exp['name']} completed successfully")
            print(f"   Time: {elapsed:.1f}s ({elapsed/60:.1f} minutes)")
            return True
        else:
            print(f"\n  [FAIL] {exp['name']} failed (return code {result.returncode})")
            print(f"   Time: {elapsed:.1f}s")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"\n  [FAIL] {exp['name']} timeout (>1 hour)")
        return False
    except Exception as e:
        print(f"\n  [FAIL] {exp['name']} exception: {e}")
        return False

def main():
    """Run all ISS experiments sequentially."""
    print()
    print("=" * 100)
    print(" " * 30 + "ISS EXPERIMENT SUITE - FULL RUN")
    print("=" * 100)
    print(f"  Experiments: {len(EXPERIMENTS)}")
    print(f"  Mode: SIMULATION")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)
    
    results = []
    total_start = time.time()
    
    for i, exp in enumerate(EXPERIMENTS, 1):
        print(f"\n[{i}/{len(EXPERIMENTS)}] Starting: {exp['name']}")
        success = run_experiment(exp)
        results.append({
            'name': exp['name'],
            'success': success
        })
        
        if not success:
            print(f"\n[WARN] Experiment failed. Continuing to next experiment...")
    
    total_elapsed = time.time() - total_start
    
    # Summary
    print("\n\n" + "=" * 100)
    print(" " * 40 + "FINAL SUMMARY")
    print("=" * 100)
    print()
    
    success_count = sum(1 for r in results if r['success'])
    print(f"  Total experiments: {len(results)}")
    print(f"  Successful: {success_count}/{len(results)}")
    print(f"  Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} minutes)")
    print()
    
    print("  Results:")
    for r in results:
        status = '[OK] PASS' if r['success'] else '[FAIL] FAIL'
        print(f"    {status}  {r['name']}")
    
    print()
    print("=" * 100)
    
    if success_count == len(results):
        print()
        print("SUCCESS - ALL ISS EXPERIMENTS COMPLETED!")
        print()
        print("[OK] Generated data for:")
        print("   • Figure 8 (a,b,c): ISS tracking performance")
        print("   • Table 12: ISS characterization metrics")
        print("   • Figure 9(a): Spatial trajectories with disturbances")
        print("   • Figure 9(b): ISS margin analysis")
        print()
        print("Results saved in:")
        print("   • results/iss_experiments/experiment_1a/")
        print("   • results/iss_experiments/experiment_1b/")
        print("   • results/iss_experiments/experiment_1c/")
        print("   • results/iss_experiments/experiment_2/")
        print()
        print("History files saved in:")
        print("   • data/histories/ (for trajectory plots)")
        print()
        print("=" * 100)
        return 0
    else:
        print()
        print(f"[WARN] {len(results) - success_count} experiment(s) failed")
        print("=" * 100)
        return 1

if __name__ == '__main__':
    sys.exit(main())
