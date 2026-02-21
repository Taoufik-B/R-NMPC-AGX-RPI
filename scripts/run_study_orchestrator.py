#!/usr/bin/env python3
"""
Study Orchestrator - Run ISS, Model Mismatch, and Curvature Studies

This script provides fine-grained control over study execution with support for:
- Parallel execution for simulation-based studies
- Sequential execution for CARLA-based studies  
- Automatic CARLA server detection
- Progress tracking and error recovery

Usage:
    # Run all studies with CARLA (recommended)
    python run_study_orchestrator.py --all --mode carla
    
    # Run specific study
    python run_study_orchestrator.py --study iss --mode simulation
    python run_study_orchestrator.py --study model_mismatch --mode carla
    python run_study_orchestrator.py --study curvature --mode carla
    
    # Dry run to see what will be executed
    python run_study_orchestrator.py --all --mode carla --dry-run
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime
import json

# Study configurations
STUDIES = {
    'iss': {
        'name': 'ISS Margin Study',
        'script': 'run_iss_margin_study.py',
        'modes': ['simulation', 'hardware'],
        'preferred_mode': 'simulation',
        'requires_carla': False,
        'parallel': True,
        'est_time_sim': '30-45 min',
        'est_time_carla': 'N/A',
        'default_args': ['--disturbances', 'position', 'velocity', 'heading', 'steering']
    },
    'model_mismatch': {
        'name': 'Model Mismatch Study',
        'script': 'run_model_mismatch_study.py',
        'modes': ['simulation', 'carla'],
        'preferred_mode': 'carla',
        'requires_carla': True,
        'parallel': False,
        'est_time_sim': '15-20 min',
        'est_time_carla': '60-90 min',
        'default_args': ['--scenarios', 'straight_0', 'roundabout_r', 'intersection_g']
    },
    'curvature': {
        'name': 'Curvature Analysis Study',
        'script': 'run_curvature_study.py',
        'modes': ['simulation', 'carla'],
        'preferred_mode': 'carla',
        'requires_carla': True,
        'parallel': False,
        'est_time_sim': '15-20 min',
        'est_time_carla': '60-90 min',
        'default_args': ['--scenarios', 'straight_0', 'roundabout_r', 'intersection_g']
    }
}


def check_carla_running():
    """Check if CARLA server is running"""
    try:
        import socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1)
        result = sock.connect_ex(('localhost', 2000))
        sock.close()
        return result == 0
    except:
        return False


def run_study(study_key, mode, dry_run=False, verbose=True):
    """Run a single study"""
    
    if study_key not in STUDIES:
        print(f"[FAIL] Unknown study: {study_key}")
        print(f"Available studies: {', '.join(STUDIES.keys())}")
        return False
    
    study = STUDIES[study_key]
    
    # Validate mode
    if mode not in study['modes']:
        print(f"[FAIL] Study '{study_key}' does not support mode '{mode}'")
        print(f"   Supported modes: {', '.join(study['modes'])}")
        return False
    
    # Check CARLA if needed
    if mode == 'carla' and study['requires_carla']:
        if not check_carla_running():
            print(f"[WARN] CARLA server not detected on localhost:2000")
            print(f"   Please start CARLA before running this study:")
            print(f"   cd /home/taoufik/CARLA_0.9.15 && ./CarlaUE4.sh -quality-level=Low")
            response = input("Continue anyway? (y/n): ")
            if response.lower() != 'y':
                return False
    
    # Prepare command
    script_path = Path(__file__).parent / study['script']
    
    if not script_path.exists():
        print(f"[FAIL] Script not found: {script_path}")
        return False
    
    cmd = [
        sys.executable,
        str(script_path),
        '--mode', mode
    ] + study['default_args']
    
    # Print info
    print()
    print("="*80)
    print(f"  {study['name']}")
    print("="*80)
    print(f"Mode:           {mode}")
    print(f"Script:         {study['script']}")
    print(f"Parallel:       {'Yes' if study['parallel'] else 'No'}")
    
    if mode == 'carla':
        print(f"Est. Duration:  {study['est_time_carla']}")
    else:
        print(f"Est. Duration:  {study['est_time_sim']}")
    
    print(f"Command:        {' '.join(cmd)}")
    print()
    
    if dry_run:
        print("DRY RUN - Command would be executed but skipping actual run")
        return True
    
    # Create log file
    logs_dir = Path(__file__).parent.parent / 'logs' / 'studies'
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = logs_dir / f"{study_key}_{mode}_{timestamp}.log"
    
    print(f"Logging to: {log_file}")
    print()
    
    # Run study
    start_time = time.time()
    
    try:
        with open(log_file, 'w') as f:
            f.write(f"Study: {study['name']}\n")
            f.write(f"Mode: {mode}\n")
            f.write(f"Started: {datetime.now().isoformat()}\n")
            f.write(f"Command: {' '.join(cmd)}\n")
            f.write("="*80 + "\n\n")
            f.flush()
            
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1
            )
            
            # Stream output
            for line in process.stdout:
                if verbose:
                    print(line, end='')
                f.write(line)
                f.flush()
            
            process.wait()
            
            elapsed = time.time() - start_time
            f.write(f"\n{'='*80}\n")
            f.write(f"Completed: {datetime.now().isoformat()}\n")
            f.write(f"Duration: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)\n")
            f.write(f"Exit code: {process.returncode}\n")
        
        if process.returncode == 0:
            print()
            print(f"[OK] {study['name']} completed successfully!")
            print(f"   Duration: {elapsed/60:.1f} minutes")
            print(f"   Log: {log_file}")
            return True
        else:
            print()
            print(f"[FAIL] {study['name']} failed with exit code {process.returncode}")
            print(f"   Check log for details: {log_file}")
            return False
            
    except KeyboardInterrupt:
        print()
        print("[WARN] Study interrupted by user")
        return False
    except Exception as e:
        print()
        print(f"[FAIL] Error running study: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Run ISS, Model Mismatch, and Curvature studies',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument('--study', choices=list(STUDIES.keys()) + ['all'],
                       help='Study to run (or "all" for all studies)')
    parser.add_argument('--all', action='store_true',
                       help='Run all studies (equivalent to --study all)')
    parser.add_argument('--mode', choices=['simulation', 'carla'],
                       default='carla',
                       help='Execution mode (default: carla for realism)')
    parser.add_argument('--dry-run', action='store_true',
                       help='Print what would be executed without running')
    parser.add_argument('--quiet', action='store_true',
                       help='Suppress study output (still logged)')
    
    args = parser.parse_args()
    
    # Determine which studies to run
    if args.all or args.study == 'all':
        studies_to_run = list(STUDIES.keys())
    elif args.study:
        studies_to_run = [args.study]
    else:
        parser.print_help()
        print()
        print("Error: Must specify --study or --all")
        return 1
    
    # Print header
    print()
    print("="*80)
    print("  STUDY ORCHESTRATOR - Running Remaining Studies")
    print("="*80)
    print()
    print(f"Studies to run: {', '.join(s.upper() for s in studies_to_run)}")
    print(f"Mode: {args.mode}")
    print(f"Dry run: {args.dry_run}")
    print()
    
    if not args.dry_run:
        response = input("Continue? (y/n): ")
        if response.lower() != 'y':
            print("Aborted.")
            return 0
    
    # Run studies
    results = {}
    
    for study_key in studies_to_run:
        success = run_study(
            study_key, 
            args.mode, 
            dry_run=args.dry_run,
            verbose=not args.quiet
        )
        results[study_key] = success
        
        if not success and not args.dry_run:
            print()
            response = input(f"Study '{study_key}' failed. Continue with remaining studies? (y/n): ")
            if response.lower() != 'y':
                break
    
    # Print summary
    print()
    print("="*80)
    print("  EXECUTION SUMMARY")
    print("="*80)
    print()
    
    for study_key, success in results.items():
        status = "[OK] SUCCESS" if success else "[FAIL] FAILED"
        print(f"  {STUDIES[study_key]['name']:<30} {status}")
    
    print()
    
    # Save results
    if not args.dry_run:
        results_dir = Path(__file__).parent.parent / 'results'
        summary_file = results_dir / f'study_execution_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        
        with open(summary_file, 'w') as f:
            json.dump({
                'timestamp': datetime.now().isoformat(),
                'mode': args.mode,
                'studies': results
            }, f, indent=2)
        
        print(f"Execution summary saved to: {summary_file}")
        print()
    
    # Return exit code
    return 0 if all(results.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
