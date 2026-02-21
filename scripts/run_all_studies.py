#!/usr/bin/env python3
"""
Master Script for Reproducing All Manuscript Studies

Comprehensive study orchestration including:
- Completed studies: curvature, model_mismatch, ISS validation
- Ablation studies: horizon, weights, solver tolerance
- Sensitivity studies: control constraints, sampling time

Updated: 2025-11-08
"""

import argparse
import sys
import os
import time
import subprocess
from datetime import datetime
from pathlib import Path

# Fix imports by adding project root to path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# Add project root to path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Change to project root directory
os.chdir(PROJECT_ROOT)

# Now imports should work
try:
    from utils.logger import get_logger, log_section_header
except ImportError as e:
    print(f"Import error: {e}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Current directory: {os.getcwd()}")
    print(f"Python path: {sys.path[:3]}")
    sys.exit(1)

logger = get_logger(__name__)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def run_script(script_name, args=None, description=None):
    """Run a Python script with optional arguments."""
    if description:
        logger.info(f"  {description}")
    
    cmd = [sys.executable, f"scripts/{script_name}"]
    if args:
        cmd.extend(args)
    
    logger.info(f"  Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=3600  # 1 hour timeout
        )
        
        if result.returncode == 0:
            logger.info(f"  [OK] {script_name} completed successfully")
            return {'status': 'success', 'output': result.stdout}
        else:
            logger.error(f"  [FAIL] {script_name} failed with return code {result.returncode}")
            logger.error(f"  Error output: {result.stderr[:500]}")
            return {'status': 'failed', 'error': result.stderr}
    
    except subprocess.TimeoutExpired:
        logger.error(f"  [FAIL] {script_name} timed out after 1 hour")
        return {'status': 'timeout', 'error': 'Execution timeout'}
    
    except Exception as e:
        logger.error(f"  [FAIL] {script_name} failed: {e}")
        return {'status': 'error', 'error': str(e)}


# ============================================================================
# COMPLETED STUDIES (Already Conducted)
# ============================================================================

def run_curvature_study(scenarios='all', export_figures=False, **kwargs):
    """
    Execute curvature constraint study.
    
    COMPLETED: Hard vs soft constraint comparison
    - Tests: 36 experiments across 3 scenarios
    - Output: results/curvature_study/
    - Figures: hard_constraint_combined_analysis_*.pdf
    """
    logger.info("")
    log_section_header(logger, "CURVATURE STUDY - Hard vs Soft Constraints")
    logger.info("  Status: [OK] COMPLETED")
    logger.info("  Reference: Section X.X, Figure X")
    logger.info("  Results: results/curvature_study/")
    logger.info("="*70)
    
    start_time = time.time()
    
    result = run_script(
        'run_curvature_study.py',
        ['--mode', 'simulation'],
        "Running curvature constraint analysis..."
    )
    
    result['duration'] = time.time() - start_time
    return result


def run_hard_constraint_sensitivity(scenarios='all', export_figures=False, **kwargs):
    """
    Execute hard constraint sensitivity analysis.
    
    COMPLETED: Threshold sensitivity across scenarios
    - Tests: 6 thresholds × 3 scenarios = 18 experiments
    - Key findings: 7× variation, 3.4× CTE degradation
    - Output: results/curvature_study/
    """
    logger.info("")
    log_section_header(logger, "HARD CONSTRAINT SENSITIVITY")
    logger.info("  Status: [OK] COMPLETED")
    logger.info("  Tests: 18 experiments (6 thresholds × 3 scenarios)")
    logger.info("  Results: results/curvature_study/sensitivity_results_*.json")
    logger.info("="*70)
    
    start_time = time.time()
    
    result = run_script(
        'run_hard_constraint_sensitivity.py',
        None,
        "Running hard constraint sensitivity sweep..."
    )
    
    result['duration'] = time.time() - start_time
    return result


def run_model_mismatch_study(scenarios='all', export_figures=False, **kwargs):
    """
    Execute model mismatch study (ISS validation).
    
    COMPLETED: Kinematic vs dynamic model comparison
    - Tests: Multiple model mismatch levels
    - Output: results/model_mismatch/
    """
    logger.info("")
    log_section_header(logger, "MODEL MISMATCH STUDY - ISS Validation")
    logger.info("  Status: [OK] COMPLETED")
    logger.info("  Reference: Section X.X, Figure X")
    logger.info("  Results: results/model_mismatch/")
    logger.info("="*70)
    
    start_time = time.time()
    
    result = run_script(
        'run_model_mismatch_study.py',
        ['--mode', 'simulation'],
        "Running model mismatch experiments..."
    )
    
    result['duration'] = time.time() - start_time
    return result


def run_sensor_noise_study(scenarios='all', export_figures=False, **kwargs):
    """
    Execute sensor noise study (ISS validation).
    
    COMPLETED: Sensor uncertainty robustness
    - Tests: Various noise levels
    - Output: results/sensor_noise/
    """
    logger.info("")
    log_section_header(logger, "SENSOR NOISE STUDY - ISS Validation")
    logger.info("  Status: [OK] COMPLETED")
    logger.info("  Reference: Section X.X, Figure X")
    logger.info("  Results: results/sensor_noise/")
    logger.info("="*70)
    
    start_time = time.time()
    
    result = run_script(
        'run_sensor_noise_study.py',
        ['--mode', 'simulation'],
        "Running sensor noise experiments..."
    )
    
    result['duration'] = time.time() - start_time
    return result


def run_iss_margin_study(scenarios='all', export_figures=False, **kwargs):
    """
    Execute ISS margin study with disturbance injection.
    
    COMPLETED: Disturbance rejection analysis
    - Tests: Multiple disturbance types and magnitudes
    - Output: results/iss_validation/
    """
    logger.info("")
    log_section_header(logger, "ISS MARGIN STUDY - Disturbance Rejection")
    logger.info("  Status: [OK] COMPLETED")
    logger.info("  Reference: Section X.X, Figure X")
    logger.info("  Results: results/iss_validation/")
    logger.info("="*70)
    
    start_time = time.time()
    
    result = run_script(
        'run_iss_margin_study.py',
        ['--mode', 'simulation', '--disturbances', 'all'],
        "Running ISS margin experiments..."
    )
    
    result['duration'] = time.time() - start_time
    return result


def run_velocity_study(scenarios='all', export_figures=False, **kwargs):
    """
    Execute maximum velocity study (breaking point analysis).
    
    NEW: Test controller performance at increasing velocities
    - Tests: v ∈ {8, 10, 12, 15, 18, 20, 22, 25, 28, 30, 32, 35} m/s
    - Mode: CARLA (realistic physics for velocity dynamics)
    - Scenarios: 3 key scenarios (straight, intersection, roundabout)
    - Early stopping: After 2 consecutive failures per scenario
    - Metrics: Breaking point velocity, tracking degradation, solve time scaling
    - Critical for: Understanding performance limits, real-world deployment
    """
    logger.info("")
    log_section_header(logger, "VELOCITY STUDY - Breaking Point Analysis (CARLA)")
    logger.info("  Status: NEW STUDY")
    logger.info("  Tests: 12 velocities × 3 scenarios (max 36, fewer with early stopping)")
    logger.info("  Velocities: 8-35 m/s (finding breaking point)")
    logger.info("  Mode: CARLA (realistic physics)")
    logger.info("  Output: results/velocity_study/")
    logger.info("  [WARN] Requires CARLA running - estimated time: 2-4 hours")
    logger.info("="*70)
    
    # Check if user wants to proceed with CARLA study
    try:
        confirm = input("\n[WARN] CARLA mode required. Is CARLA running? [y/N]: ")
        if confirm.lower() != 'y':
            logger.info("Velocity study skipped (CARLA not running)")
            return {'status': 'skipped', 'reason': 'CARLA not running', 'duration': 0}
    except KeyboardInterrupt:
        logger.info("\nVelocity study cancelled")
        return {'status': 'cancelled', 'duration': 0}
    
    start_time = time.time()
    
    result = run_script(
        'run_max_velocity_study.py',
        None,  # Script uses CARLA by default
        "Running velocity breaking point analysis in CARLA..."
    )
    
    result['duration'] = time.time() - start_time
    return result


# ============================================================================
# NEW STUDIES - HIGH PRIORITY
# ============================================================================

def run_horizon_ablation(scenarios='all', export_figures=False, **kwargs):
    """
    Execute prediction horizon ablation study.
    
    NEW: Test impact of prediction horizon N
    - Tests: N ∈ {10, 15, 20, 25, 30} steps
    - Metrics: Tracking performance, solve time, stability
    - Expected: Trade-off between performance and computation
    """
    logger.info("")
    log_section_header(logger, "HORIZON ABLATION - Prediction Window Impact")
    logger.info("  Status: NEW STUDY")
    logger.info("  Tests: 5 horizons × 3 scenarios = 15 experiments")
    logger.info("  Parameters: N ∈ {10, 15, 20, 25, 30} steps")
    logger.info("  Mode: CARLA (Hardware-in-Loop)")
    logger.info("  Output: results/ablation/horizon/")
    logger.info("="*70)
    
    # Confirm CARLA availability
    print("\n[WARN] This study requires CARLA to be running.")
    print("    Please ensure CARLA is started before continuing.")
    response = input("\nIs CARLA running and ready? (y/n): ").strip().lower()
    if response != 'y':
        logger.warning("User indicated CARLA is not ready. Aborting study.")
        return {'status': 'skipped', 'reason': 'CARLA not available'}
    
    start_time = time.time()
    
    result = run_script(
        'run_horizon_ablation.py',
        ['--mode', 'carla'],
        "Running prediction horizon ablation..."
    )
    
    result['duration'] = time.time() - start_time
    return result


def run_weight_sensitivity(scenarios='all', export_figures=False, **kwargs):
    """
    Execute weight parameter sensitivity analysis.
    
    NEW: Test impact of cost function weights
    - Parameters: λ_κ (curvature), λ_v (velocity), λ_δ (steering), λ_a (acceleration)
    - Tests: Grid search or one-at-a-time sensitivity
    - Metrics: Tracking error, control smoothness, constraint violations
    """
    logger.info("")
    log_section_header(logger, "WEIGHT SENSITIVITY - Cost Function Tuning")
    logger.info("  Status: NEW STUDY")
    logger.info("  Parameters: λ_κ, λ_v, λ_δ, λ_a")
    logger.info("  Strategy: One-at-a-time sensitivity analysis")
    logger.info("  Mode: CARLA (Hardware-in-Loop)")
    logger.info("  Output: results/sensitivity/weights/")
    logger.info("="*70)
    
    # Confirm CARLA availability
    print("\n[WARN] This study requires CARLA to be running.")
    print("    Please ensure CARLA is started before continuing.")
    response = input("\nIs CARLA running and ready? (y/n): ").strip().lower()
    if response != 'y':
        logger.warning("User indicated CARLA is not ready. Aborting study.")
        return {'status': 'skipped', 'reason': 'CARLA not available'}
    
    start_time = time.time()
    
    result = run_script(
        'run_weight_sensitivity.py',
        ['--mode', 'carla'],
        "Running weight parameter sensitivity..."
    )
    
    result['duration'] = time.time() - start_time
    return result


def run_curvature_penalty_ablation(scenarios='all', export_figures=False, **kwargs):
    """
    Execute curvature penalty weight ablation (λ_κ) - NOVEL CONTRIBUTION.
    
    NEW: Test impact of curvature-aware velocity adaptation (Eq. 8, Section 3.4.3)
    - Tests: λ_κ ∈ {0.0, 0.5, 1.0, 2.0, 5.0}
    - Scenarios: straight, intersection, roundabout (different curvatures)
    - Metrics: CTE, solve time, velocity profiles, completion rate
    - HIGHEST PRIORITY: Validates manuscript's key innovation
    """
    logger.info("")
    log_section_header(logger, "CURVATURE PENALTY ABLATION - Novel Contribution")
    logger.info("  Status: NEW STUDY - Validates Eq. 8")
    logger.info("  Tests: 5 λ_κ values × 3 scenarios = 15 experiments")
    logger.info("  Parameters: λ_κ ∈ {0.0, 0.5, 1.0, 2.0, 5.0}")
    logger.info("  Mode: CARLA (Hardware-in-Loop)")
    logger.info("  Output: results/ablation/curvature_penalty/")
    logger.info("   HIGHEST PRIORITY: Validates novel contribution!")
    logger.info("="*70)
    
    # Confirm CARLA availability
    print("\n[WARN] This study requires CARLA to be running.")
    print("    Please ensure CARLA is started before continuing.")
    response = input("\nIs CARLA running and ready? (y/n): ").strip().lower()
    if response != 'y':
        logger.warning("User indicated CARLA is not ready. Aborting study.")
        return {'status': 'skipped', 'reason': 'CARLA not available'}
    
    start_time = time.time()
    
    result = run_script(
        'run_curvature_penalty_ablation.py',
        ['--mode', 'carla'],
        "Running curvature penalty ablation..."
    )
    
    result['duration'] = time.time() - start_time
    return result


def run_sampling_time_ablation(scenarios='all', export_figures=False, **kwargs):
    """
    Execute sampling time ablation study (dT).
    
    NEW: Test impact of discretization timestep
    - Tests: dT ∈ {0.05, 0.1, 0.15, 0.2} seconds
    - Frequencies: 20Hz, 10Hz, 6.7Hz, 5Hz
    - Trade-offs: Accuracy vs computational load
    - Critical for real-time feasibility analysis
    """
    logger.info("")
    log_section_header(logger, "SAMPLING TIME ABLATION - Discretization Impact")
    logger.info("  Status: NEW STUDY")
    logger.info("  Tests: 4 dT values × 3 scenarios = 12 experiments")
    logger.info("  Parameters: dT ∈ {0.05, 0.1, 0.15, 0.2} s")
    logger.info("  Control Frequencies: 20Hz, 10Hz, 6.7Hz, 5Hz")
    logger.info("  Mode: CARLA (Hardware-in-Loop)")
    logger.info("  Output: results/ablation/sampling_time/")
    logger.info("="*70)
    
    # Confirm CARLA availability
    print("\n[WARN] This study requires CARLA to be running.")
    print("    Please ensure CARLA is started before continuing.")
    response = input("\nIs CARLA running and ready? (y/n): ").strip().lower()
    if response != 'y':
        logger.warning("User indicated CARLA is not ready. Aborting study.")
        return {'status': 'skipped', 'reason': 'CARLA not available'}
    
    start_time = time.time()
    
    result = run_script(
        'run_sampling_time_ablation.py',
        ['--mode', 'carla'],
        "Running sampling time ablation..."
    )
    
    result['duration'] = time.time() - start_time
    return result


def run_solver_tolerance_study(scenarios='all', export_figures=False, **kwargs):
    """
    Execute solver tolerance impact study.
    
    NEW: Test solver precision vs performance trade-off
    - Parameters: Tolerance levels (tight, nominal, relaxed)
    - Metrics: Solve time, solution quality, real-time feasibility
    - Critical for real-time deployment on embedded systems
    - NOTE: May need --solver-tolerance parameter implementation
    """
    logger.info("")
    log_section_header(logger, "SOLVER TOLERANCE - Real-Time Feasibility")
    logger.info("  Status: [WARN] NEW STUDY - Parameter not yet implemented")
    logger.info("  Tests: Multiple tolerance levels")
    logger.info("  Focus: Solve time vs solution quality trade-off")
    logger.info("  Mode: CARLA (Hardware-in-Loop)")
    logger.info("  Output: results/ablation/solver_tolerance/")
    logger.info("  Recommendation: SKIP unless --solver-tolerance is added")
    logger.info("="*70)
    
    # Confirm CARLA availability
    print("\n[WARN] This study requires CARLA to be running.")
    print("    Please ensure CARLA is started before continuing.")
    response = input("\nIs CARLA running and ready? (y/n): ").strip().lower()
    if response != 'y':
        logger.warning("User indicated CARLA is not ready. Aborting study.")
        return {'status': 'skipped', 'reason': 'CARLA not available'}
    
    start_time = time.time()
    
    result = run_script(
        'run_solver_tolerance_study.py',
        ['--mode', 'carla'],
        "Running solver tolerance analysis..."
    )
    
    result['duration'] = time.time() - start_time
    return result


# ============================================================================
# NEW STUDIES - MEDIUM PRIORITY
# ============================================================================

def run_control_constraint_sensitivity(scenarios='all', export_figures=False, **kwargs):
    """
    Execute control input constraint sensitivity.
    
    NEW: Test impact of control limits
    - Parameters: Steering rate limits, acceleration bounds
    - Metrics: Tracking performance, constraint violations, safety margins
    """
    logger.info("")
    log_section_header(logger, "CONTROL CONSTRAINT SENSITIVITY")
    logger.info("  Status: NEW STUDY")
    logger.info("  Parameters: δ_max, δ_rate, a_max")
    logger.info("  Output: results/sensitivity/control_constraints/")
    logger.info("="*70)
    
    start_time = time.time()
    
    result = run_script(
        'run_control_constraint_sensitivity.py',
        ['--mode', 'simulation'],
        "Running control constraint sensitivity..."
    )
    
    result['duration'] = time.time() - start_time
    return result


def run_sampling_time_sensitivity(scenarios='all', export_figures=False, **kwargs):
    """
    Execute sampling time sensitivity analysis.
    
    NEW: Test impact of control update frequency
    - Parameters: dt ∈ {0.05, 0.1, 0.15} seconds
    - Metrics: Tracking performance, computational load, stability
    - Critical for embedded deployment
    """
    logger.info("")
    log_section_header(logger, "SAMPLING TIME SENSITIVITY")
    logger.info("  Status: NEW STUDY")
    logger.info("  Parameters: dt ∈ {0.05, 0.1, 0.15} seconds")
    logger.info("  Output: results/sensitivity/sampling_time/")
    logger.info("="*70)
    
    start_time = time.time()
    
    result = run_script(
        'run_sampling_time_sensitivity.py',
        ['--mode', 'simulation'],
        "Running sampling time sensitivity..."
    )
    
    result['duration'] = time.time() - start_time
    return result


# ============================================================================
# STUDY REGISTRY
# ============================================================================

STUDIES = {
    # Completed studies
    'curvature': run_curvature_study,
    'hard_constraint_sensitivity': run_hard_constraint_sensitivity,
    'model_mismatch': run_model_mismatch_study,
    'sensor_noise': run_sensor_noise_study,
    'iss_margin': run_iss_margin_study,
    
    # New studies - HIGH PRIORITY
    'velocity': run_velocity_study,  # CARLA mode - breaking point analysis
    'curvature_penalty': run_curvature_penalty_ablation,  # NOVEL CONTRIBUTION
    'horizon_ablation': run_horizon_ablation,
    'sampling_time_ablation': run_sampling_time_ablation,
    'weight_sensitivity': run_weight_sensitivity,
    'solver_tolerance': run_solver_tolerance_study,  # [WARN] May need parameter implementation
    
    # New sensitivity studies (MEDIUM PRIORITY)
    'control_constraints': run_control_constraint_sensitivity,
    'sampling_time': run_sampling_time_sensitivity,  # Different from sampling_time_ablation
}

# Study groups for convenience
STUDY_GROUPS = {
    'completed': [
        'curvature',
        'hard_constraint_sensitivity',
        'model_mismatch',
        'sensor_noise',
        'iss_margin',
    ],
    'ablation': [
        'curvature_penalty',  # HIGHEST PRIORITY - validates novel contribution
        'horizon_ablation',
        'sampling_time_ablation',
        'weight_sensitivity',
        # 'solver_tolerance',  # Commented out - needs parameter implementation
    ],
    'sensitivity': [
        'control_constraints',
        'sampling_time',
    ],
    'high_priority': [
        'velocity',  # CARLA mode - most critical for manuscript (DONE [OK])
        'curvature_penalty',  # NOVEL CONTRIBUTION (NEW - HIGHEST PRIORITY)
        'horizon_ablation',
        'sampling_time_ablation',
    ],
    'medium_priority': [
        'weight_sensitivity',
        # 'solver_tolerance',  # Skip unless --solver-tolerance parameter added
        'control_constraints',
        'sampling_time',
    ],
    'manuscript': [
        'velocity',  # Breaking point analysis (CARLA) - DONE [OK]
        'curvature_penalty',  # Novel contribution validation (Eq. 8)
        'horizon_ablation',  # Prediction window impact
        'sampling_time_ablation',  # Discretization accuracy
    ],
    'core_ablation': [
        'curvature_penalty',  # MUST RUN - validates Eq. 8
        'horizon_ablation',   # Standard MPC parameter
        'sampling_time_ablation',  # Real-time feasibility
    ],
}


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Master script for reproducing all manuscript studies',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all completed studies
  python run_all_studies.py --group completed
  
  # Run high-priority ablation studies
  python run_all_studies.py --group high_priority
  
  # Run specific studies
  python run_all_studies.py --studies curvature,model_mismatch
  
  # Run all studies
  python run_all_studies.py --studies all
  
Study Groups:
  completed       - All completed studies (curvature, model_mismatch, etc.)
  ablation        - Ablation studies (horizon, weights, solver)
  sensitivity     - Sensitivity studies (control constraints, sampling time)
  high_priority   - High-priority new studies
  medium_priority - Medium-priority new studies
        """
    )
    
    parser.add_argument('--studies', default=None,
                       help='Comma-separated study list or "all" (default: prompt user)')
    parser.add_argument('--group', default=None,
                       choices=list(STUDY_GROUPS.keys()),
                       help='Run a predefined study group')
    parser.add_argument('--scenarios', default='all',
                       help='Comma-separated scenario list or "all" (default: all)')
    parser.add_argument('--export-figures', action='store_true',
                       help='Generate publication-quality figures')
    parser.add_argument('--dpi', type=int, default=600,
                       help='Figure resolution for raster outputs (default: 600)')
    parser.add_argument('--output-dir', default='results',
                       help='Base output directory (default: results)')
    parser.add_argument('--dry-run', action='store_true',
                       help='Print execution plan without running')
    parser.add_argument('--list', action='store_true',
                       help='List all available studies and groups')
    
    args = parser.parse_args()
    
    # List studies and exit
    if args.list:
        print("")
        print("=" * 70)
        print("AVAILABLE STUDIES")
        print("=" * 70)
        
        print("\nCOMPLETED STUDIES:")
        for study in STUDY_GROUPS['completed']:
            print(f"  - {study}")
        
        print("\nNEW ABLATION STUDIES (High Priority):")
        for study in STUDY_GROUPS['high_priority']:
            print(f"  - {study}")
        
        print("\nNEW SENSITIVITY STUDIES (Medium Priority):")
        for study in STUDY_GROUPS['medium_priority']:
            print(f"  - {study}")
        
        print("\nSTUDY GROUPS:")
        for group_name, studies in STUDY_GROUPS.items():
            print(f"  - {group_name}: {len(studies)} studies")
        
        print("\n" + "=" * 70)
        return 0
    
    # Determine which studies to run
    if args.group:
        studies_to_run = STUDY_GROUPS[args.group]
        print(f"Running study group: {args.group}")
    elif args.studies:
        if args.studies == 'all':
            studies_to_run = list(STUDIES.keys())
        else:
            studies_to_run = [s.strip() for s in args.studies.split(',')]
    else:
        # Interactive mode
        print("")
        print("=" * 70)
        print("INTERACTIVE STUDY SELECTION")
        print("=" * 70)
        print("\nAvailable study groups:")
        for i, (group_name, studies) in enumerate(STUDY_GROUPS.items(), 1):
            print(f"  {i}. {group_name:<20} ({len(studies)} studies)")
        print(f"  {len(STUDY_GROUPS)+1}. all                  (all {len(STUDIES)} studies)")
        print(f"  {len(STUDY_GROUPS)+2}. custom              (enter study names)")
        
        try:
            choice = input("\nSelect option (1-{}): ".format(len(STUDY_GROUPS)+2))
            choice_num = int(choice)
            
            if 1 <= choice_num <= len(STUDY_GROUPS):
                group_name = list(STUDY_GROUPS.keys())[choice_num - 1]
                studies_to_run = STUDY_GROUPS[group_name]
                print(f"Selected: {group_name}")
            elif choice_num == len(STUDY_GROUPS) + 1:
                studies_to_run = list(STUDIES.keys())
                print("Selected: all studies")
            elif choice_num == len(STUDY_GROUPS) + 2:
                custom = input("Enter study names (comma-separated): ")
                studies_to_run = [s.strip() for s in custom.split(',')]
            else:
                print("Invalid choice")
                return 1
        except (ValueError, KeyboardInterrupt):
            print("\nCancelled")
            return 0
    
    # Validate study names
    invalid_studies = [s for s in studies_to_run if s not in STUDIES]
    if invalid_studies:
        print(f"Error: Invalid study names: {invalid_studies}")
        print(f"   Valid studies: {list(STUDIES.keys())}")
        print(f"   Use --list to see all available studies")
        return 1
    
    # Print execution plan
    print("")
    print("=" * 70)
    print("MANUSCRIPT REPRODUCIBILITY - EXECUTION PLAN")
    print("=" * 70)
    print(f"Studies to run: {len(studies_to_run)}")
    for idx, study in enumerate(studies_to_run, 1):
        status = "[OK]" if study in STUDY_GROUPS['completed'] else ""
        print(f"  {idx}. {status} {study}")
    print(f"\nScenarios: {args.scenarios}")
    print(f"Export figures: {args.export_figures}")
    print(f"Output directory: {args.output_dir}")
    print(f"Working directory: {os.getcwd()}")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)

    if args.dry_run:
        print("\nDRY RUN MODE - No studies will be executed")
        for study_name in studies_to_run:
            status = "COMPLETED" if study_name in STUDY_GROUPS['completed'] else "NEW"
            print(f"  [{status}] {study_name}")
        return 0
    
    # Confirm execution for new studies
    new_studies = [s for s in studies_to_run if s not in STUDY_GROUPS['completed']]
    if new_studies and not args.dry_run:
        logger.info(f"\n[WARN] {len(new_studies)} NEW studies will be executed:")
        for study in new_studies:
            logger.info(f"  - {study}")
        
        try:
            confirm = input("\nProceed? [y/N]: ")
            if confirm.lower() != 'y':
                logger.info("Cancelled")
                return 0
        except KeyboardInterrupt:
            logger.info("\nCancelled")
            return 0
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Execute studies
    start_time = time.time()
    results = {}
    
    for idx, study_name in enumerate(studies_to_run, 1):
        logger.info("")
        logger.info('#'*70)
        logger.info(f"  STUDY {idx}/{len(studies_to_run)}: {study_name.upper()}")
        logger.info('#'*70)
        
        study_start = time.time()
        
        try:
            result = STUDIES[study_name](
                scenarios=args.scenarios,
                export_figures=args.export_figures,
                dpi=args.dpi,
                output_dir=args.output_dir
            )
            
            if result and isinstance(result, dict) and result.get('status') == 'success':
                status = 'success'
            elif result and isinstance(result, dict) and 'status' in result:
                status = result.get('status', 'unknown')
            else:
                status = 'success'  # Assume success if no explicit status
            
            results[study_name] = {
                'status': status,
                'result': result,
                'duration': time.time() - study_start
            }
            
        except Exception as e:
            logger.error(f"Study '{study_name}' failed with error: {e}")
            import traceback
            traceback.print_exc()
            results[study_name] = {
                'status': 'failed',
                'error': str(e),
                'duration': time.time() - study_start
            }
    
    # Print summary
    total_duration = time.time() - start_time

    logger.info("")
    log_section_header(logger, "EXECUTION SUMMARY")
    logger.info(f"Total duration: {total_duration/60:.2f} minutes")
    logger.info("")
    logger.info("Results:")

    success_count = 0
    for study_name, result in results.items():
        status_icon = "[OK]" if result['status'] == 'success' else "[FAIL]"
        logger.info(f"  {status_icon} {study_name:<30} {result['status']:<10} "
              f"({result['duration']:.1f}s)")
        if result['status'] == 'success':
            success_count += 1

    logger.info(f"\nSuccess rate: {success_count}/{len(studies_to_run)} "
          f"({100*success_count/len(studies_to_run):.0f}%)")
    logger.info("="*70)
    
    # Save execution log
    log_path = os.path.join(args.output_dir, 
                           f'execution_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
    with open(log_path, 'w') as f:
        f.write(f"Execution timestamp: {datetime.now().isoformat()}\n")
        f.write(f"Studies: {', '.join(studies_to_run)}\n")
        f.write(f"Total duration: {total_duration:.2f}s ({total_duration/60:.2f} min)\n\n")
        f.write("Results:\n")
        for study_name, result in results.items():
            f.write(f"  {study_name}: {result['status']} ({result['duration']:.1f}s)\n")
            if 'error' in result:
                f.write(f"    Error: {result['error']}\n")

    logger.info(f"\nExecution log saved: {log_path}")

    return 0 if success_count == len(studies_to_run) else 1


if __name__ == '__main__':
    sys.exit(main())