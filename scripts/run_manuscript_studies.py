#!/usr/bin/env python3
"""
Complete Manuscript Study Execution
Runs all required studies for 3 scenarios: straight_0, roundabout_r, intersection_g
Studies: Curvature, Model Mismatch, Velocity (CARLA), Ablation, Sensitivity
"""

import subprocess
import sys
from pathlib import Path
from datetime import datetime

# Set working directory
sc3_dir = Path(__file__).parent.parent
print(f"Working directory: {sc3_dir}")

# Define 3 key scenarios for manuscript
SCENARIOS = [
    ('sc_carla_town_03_straight_0#010_10', 'straight_0', 410.09),
    ('sc_carla_town_03_roundabout_r#010_10', 'roundabout_r', 143.75),
    ('sc_carla_town_03_intersection_g#010_10', 'intersection_g', 117.50),
]

def run_study(script_name, study_name, mode='simulation', extra_args=None):
    """Run a study script and report results"""
    print("\n" + "="*100)
    print(f"{'RUNNING: ' + study_name:^100}")
    print("="*100)
    print(f"Script: {script_name}")
    print(f"Mode: {mode}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*100 + "\n")
    
    cmd = [sys.executable, f'scripts/{script_name}', '--mode', mode]
    if extra_args:
        cmd.extend(extra_args)
    
    try:
        result = subprocess.run(
            cmd,
            cwd=sc3_dir,
            capture_output=False,  # Show output in real-time
            text=True,
            timeout=3600  # 1 hour max per study
        )
        
        if result.returncode == 0:
            print(f"\n[OK] {study_name} completed successfully!")
            return True
        else:
            print(f"\n[FAIL] {study_name} failed with return code {result.returncode}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"\n{study_name} timed out after 1 hour")
        return False
    except Exception as e:
        print(f"\n[FAIL] {study_name} error: {str(e)}")
        return False

def main():
    print("\n" + "╔" + "="*98 + "╗")
    print("║" + " "*20 + "MANUSCRIPT STUDY EXECUTION PLAN" + " "*47 + "║")
    print("╚" + "="*98 + "╝\n")
    
    print("STUDIES TO RUN:")
    print("  1. Curvature Error Study (3 scenarios, simulation)")
    print("  2. Model Mismatch Study (3 scenarios, simulation)")
    print("  3. Velocity Study (3 scenarios, CARLA for realism)")
    print("  4. Ablation Study (3 scenarios, simulation)")
    print("  5. Sensitivity Analysis (3 scenarios, simulation)")
    print()
    print(" SCENARIOS: straight_0, roundabout_r, intersection_g")
    print()
    
    input("Press ENTER to start execution...")
    
    results = {}
    
    # Study 1: Curvature Error (Simulation - fastest, accurate enough)
    results['curvature'] = run_study(
        'run_curvature_study.py',
        'Curvature Error Study',
        mode='simulation'
    )
    
    # Study 2: Model Mismatch (Simulation - parameter variation)
    results['model_mismatch'] = run_study(
        'run_model_mismatch_study.py',
        'Model Mismatch Study',
        mode='simulation'
    )
    
    # Study 3: Velocity Study (CARLA - dynamic behavior needs realism)
    print("\n[WARN] VELOCITY STUDY REQUIRES CARLA - Ensure CARLA is running!")
    input("Press ENTER when CARLA is ready...")
    
    results['velocity'] = run_study(
        'run_max_velocity_study.py',
        'Maximum Velocity Study',
        mode='carla'
    )
    
    # Study 4: Ablation Study (Simulation - systematic component testing)
    results['ablation'] = run_study(
        'run_horizon_ablation.py',
        'Ablation Study',
        mode='simulation'
    )
    
    # Study 5: Sensitivity Analysis (Simulation - parameter space exploration)
    results['sensitivity'] = run_study(
        'run_weight_sensitivity.py',
        'Sensitivity Analysis',
        mode='simulation'
    )
    
    # Summary
    print("\n" + "╔" + "="*98 + "╗")
    print("║" + " "*35 + "EXECUTION SUMMARY" + " "*47 + "║")
    print("╚" + "="*98 + "╝\n")
    
    for study, success in results.items():
        status = "[OK] SUCCESS" if success else "[FAIL] FAILED"
        print(f"  {study.upper():<20} {status}")
    
    successful = sum(1 for s in results.values() if s)
    print(f"\n  Total: {successful}/{len(results)} studies completed successfully")
    
    if successful == len(results):
        print("\nALL STUDIES COMPLETED! Manuscript data is ready.")
    else:
        print("\n[WARN] Some studies failed. Review logs above.")
    
    print()

if __name__ == '__main__':
    main()
