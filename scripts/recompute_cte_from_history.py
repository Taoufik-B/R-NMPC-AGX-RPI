#!/usr/bin/env python3
"""
Recompute CTE Metrics from Existing History Files

This script fixes the CTE computation bug WITHOUT re-running experiments.
It loads existing .npy history files and recalculates tracking errors using
the CORRECT indexing (actual states vs predicted states).

Usage:
    python scripts/recompute_cte_from_history.py --study velocity
    python scripts/recompute_cte_from_history.py --study ablation --ablation-type sampling_time
    python scripts/recompute_cte_from_history.py --all  # Process all available
"""

import numpy as np
import pandas as pd
from pathlib import Path
import argparse
import sys

# Try to import tqdm, but don't fail if not available
try:
    from tqdm import tqdm
except ImportError:
    # Fallback: simple progress indicator
    def tqdm(iterable, total=None, desc=''):
        for i, item in enumerate(iterable):
            if desc and total:
                print(f"\r{desc}: {i+1}/{total}", end='', flush=True)
            yield item
        if desc:
            print()  # New line after completion

def load_history_data(scenario_id: str, label: str, histories_dir: Path):
    """Load x, u, p_x, tproc history arrays for a specific experiment."""
    try:
        x = np.load(histories_dir / f'x_{scenario_id}_{label}.npy')
        u = np.load(histories_dir / f'u_{scenario_id}_{label}.npy')
        p_x = np.load(histories_dir / f'p_x_{scenario_id}_{label}.npy')
        tproc = np.load(histories_dir / f'tproc_{scenario_id}_{label}.npy')
        
        # Check if files are empty (size 128 bytes = empty array)
        if x.size == 0 or p_x.size == 0:
            return None
        
        return {'x': x, 'u': u, 'p_x': p_x, 'tproc': tproc}
    except FileNotFoundError:
        return None

def compute_correct_cte(history_data: dict):
    """
    Compute CTE with CORRECT indexing.
    
    Bug was: dx = history.x[0, 1:, :] - history.p_x[0, 1:, :]
              (comparing ALL predictions to reference)
    
    Fix is:  dx = history.x[0, 0, :] - history.p_x[0, 1, :]
              (comparing ACTUAL position to reference)
    
    Returns dict with: cte_mean, cte_max, ate_mean, ate_max, 
                       heading_error_mean, heading_error_max
    """
    x = history_data['x']
    p_x = history_data['p_x']
    
    # Extract actual trajectory (index 0 of prediction horizon)
    # x.shape = (n_controls, n_horizon+1, n_timesteps)
    # We want the actual state at each timestep: x[:, 0, :]
    
    # Position errors (CTE - Cross Track Error)
    dx = x[0, 0, :] - p_x[0, 1, :]  # x position: actual - reference
    dy = x[1, 0, :] - p_x[1, 1, :]  # y position: actual - reference
    cte = np.sqrt(dx**2 + dy**2)
    
    # Along-track error (ATE)
    # Reference velocity at each point
    ref_vx = p_x[0, 2, :] - p_x[0, 1, :]
    ref_vy = p_x[1, 2, :] - p_x[1, 1, :]
    ref_v_norm = np.sqrt(ref_vx**2 + ref_vy**2)
    ref_v_norm[ref_v_norm < 1e-6] = 1e-6  # Avoid division by zero
    
    # Unit tangent vector
    tx = ref_vx / ref_v_norm
    ty = ref_vy / ref_v_norm
    
    # Along-track error = projection of position error onto tangent
    ate = np.abs(dx * tx + dy * ty)
    
    # Heading error
    heading_actual = x[2, 0, :]
    heading_ref = p_x[2, 1, :]
    heading_error_raw = heading_actual - heading_ref
    
    # Normalize to [-pi, pi]
    heading_error = np.arctan2(np.sin(heading_error_raw), np.cos(heading_error_raw))
    heading_error_deg = np.abs(np.rad2deg(heading_error))
    
    return {
        'cte_mean': float(np.mean(cte)),
        'cte_max': float(np.max(cte)),
        'ate_mean': float(np.mean(ate)),
        'ate_max': float(np.max(ate)),
        'heading_error_mean': float(np.mean(heading_error_deg)),
        'heading_error_max': float(np.max(heading_error_deg))
    }

def infer_label_from_row(row: pd.Series, csv_stem: str) -> str:
    """
    Infer the label from row data based on the study type.
    
    For ablation studies, the label is constructed from the parameter name.
    E.g., curvature_penalty -> "curvature_penalty_lk2p0" for lambda_kappa=2.0
    """
    # Extract study type from CSV filename
    if 'sampling_time' in csv_stem:
        # dt = 0.050 -> "sampling_time_dt050ms"
        dt_val = int(row['dt'] * 1000)  # Convert to ms
        return f"sampling_time_dt{dt_val:03d}ms"
    
    elif 'position_' in csv_stem or 'position_weight' in csv_stem:
        # q_xy = 50 -> "position_weight_qxy050"
        qxy = int(row['q_xy'])
        return f"position_weight_qxy{qxy:03d}"
    
    elif 'heading' in csv_stem:
        # q_psi = 3 -> "heading_weight_qpsi03"
        qpsi = int(row['q_psi'])
        return f"heading_weight_qpsi{qpsi:02d}"
    
    elif 'velocity_weight' in csv_stem:
        # q_v = 10 -> "velocity_weight_qv010"
        qv = int(row['q_v'])
        return f"velocity_weight_qv{qv:03d}"
    
    elif 'acceleration' in csv_stem or 'accel' in csv_stem:
        # r_a = 50 -> "accel_weight_ra050"
        ra = int(row['r_a'])
        return f"accel_weight_ra{ra:03d}"
    
    elif 'steering' in csv_stem:
        # r_xi = 50 -> "steering_weight_rxi050"
        rxi = int(row['r_xi'])
        return f"steering_weight_rxi{rxi:03d}"
    
    elif 'curvature_penalty' in csv_stem:
        # lambda_kappa = 2.0 -> "curvature_penalty_lk2p0"
        lk = row['lambda_kappa']
        lk_str = f"{lk:.1f}".replace('.', 'p')
        return f"curvature_penalty_lk{lk_str}"
    
    elif 'critical_curvature' in csv_stem or 'kappa_crit' in csv_stem:
        # kappa_crit = 0.05 -> "kappa_crit_0p05"
        kc = row['kappa_crit']
        kc_str = f"{kc:.2f}".replace('.', 'p')
        return f"kappa_crit_{kc_str}"
    
    elif 'horizon' in csv_stem:
        # horizon = 20 -> "horizon_N20"
        n = int(row.get('N', row.get('horizon', 0)))
        return f"horizon_N{n}"
    
    elif 'comparative' in csv_stem:
        # Skip comparative analysis - it's a meta-study
        return None
    
    # Fallback: check if 'label' column exists
    if 'label' in row:
        return row['label']
    
    return None

def process_csv_with_history(csv_path: Path, histories_dir: Path, output_suffix: str = "_corrected"):
    """
    Process a CSV results file and recompute metrics from history files.
    
    Returns:
        tuple: (n_processed, n_missing, output_path)
    """
    print(f"\n{'='*80}")
    print(f"Processing: {csv_path.name}")
    print(f"{'='*80}")
    
    # Load CSV
    df = pd.read_csv(csv_path)
    
    # Check required columns
    if 'scenario' not in df.columns:
        print("[FAIL] CSV missing 'scenario' column")
        return 0, len(df), None
    
    n_processed = 0
    n_missing = 0
    missing_files = []
    
    # Process each row
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Recomputing"):
        scenario = row['scenario']
        
        # Infer label from row data
        label = infer_label_from_row(row, csv_path.stem)
        
        if label is None:
            print(f"\n[WARN] Cannot infer label for row {idx}: {row.to_dict()}")
            n_missing += 1
            continue
        
        # Extract scenario_id from full scenario name
        # Format: sc_carla_town_03_intersection_g#010_10 -> intersection_g
        if '#' in scenario:
            scenario_base = scenario.split('#')[0].split('_')[-1]
        else:
            scenario_base = scenario.split('_')[-1]
        
        scenario_id = scenario  # Use full scenario name as-is
        
        # Try to load history
        history = load_history_data(scenario_id, label, histories_dir)
        
        if history is None:
            n_missing += 1
            missing_files.append(f"{scenario_id}_{label}")
            continue
        
        # Recompute metrics
        try:
            corrected_metrics = compute_correct_cte(history)
            
            # Update dataframe
            for metric, value in corrected_metrics.items():
                # Map metric names to CSV column names
                csv_col = metric.replace('_', '_')  # Already matches
                if csv_col in df.columns:
                    df.at[idx, csv_col] = value
            
            n_processed += 1
        except Exception as e:
            print(f"\n[WARN] Error processing {scenario_id}_{label}: {e}")
            n_missing += 1
    
    # Summary
    print(f"\n{'─'*80}")
    print(f"[OK] Recomputed: {n_processed}/{len(df)} experiments")
    print(f"[FAIL] Missing history: {n_missing}/{len(df)} experiments")
    
    if missing_files and n_missing <= 10:
        print(f"\nMissing history files:")
        for f in missing_files:
            print(f"  - {f}")
    elif n_missing > 10:
        print(f"\n(Too many missing files to list - {n_missing} total)")
    
    # Save corrected CSV
    if n_processed > 0:
        output_path = csv_path.parent / f"{csv_path.stem}{output_suffix}.csv"
        df.to_csv(output_path, index=False)
        print(f"\nSaved corrected results to: {output_path.name}")
        
        # Show before/after comparison
        if 'cte_max' in df.columns and n_processed > 0:
            corrected_rows = df.iloc[:n_processed]
            print(f"\nCTE Statistics (corrected data):")
            print(f"   Mean CTE: {corrected_rows['cte_mean'].mean():.3f}m (was likely ~2-3x higher)")
            print(f"   Max CTE:  {corrected_rows['cte_max'].max():.3f}m (was likely ~2-5x higher)")
        
        return n_processed, n_missing, output_path
    else:
        print(f"\n[WARN] No files recomputed - output not saved")
        return 0, n_missing, None

def process_ablation_study(ablation_type: str, results_dir: Path, histories_dir: Path):
    """Process all CSV files for a specific ablation study."""
    ablation_dir = results_dir / "ablation" / ablation_type
    
    if not ablation_dir.exists():
        print(f"[FAIL] Ablation directory not found: {ablation_dir}")
        return
    
    csv_files = list(ablation_dir.glob("*.csv"))
    if not csv_files:
        print(f"[FAIL] No CSV files found in {ablation_dir}")
        return
    
    # Get most recent CSV
    recent_csv = max(csv_files, key=lambda p: p.stat().st_mtime)
    
    process_csv_with_history(recent_csv, histories_dir)

def process_velocity_study(results_dir: Path, histories_dir: Path):
    """Process velocity study results."""
    velocity_dir = results_dir / "velocity_study"
    
    if not velocity_dir.exists():
        print(f"[FAIL] Velocity study directory not found: {velocity_dir}")
        return
    
    csv_files = list(velocity_dir.glob("max_velocity_results_*.csv"))
    if not csv_files:
        print(f"[FAIL] No velocity study CSV files found")
        return
    
    # Get most recent CSV
    recent_csv = max(csv_files, key=lambda p: p.stat().st_mtime)
    
    n_proc, n_miss, out_path = process_csv_with_history(recent_csv, histories_dir)
    
    if n_miss == len(pd.read_csv(recent_csv)):
        print(f"\n{'='*80}")
        print(f"[WARN] VELOCITY STUDY: NO HISTORY FILES FOUND")
        print(f"{'='*80}")
        print(f"The velocity study experiments did NOT save history files.")
        print(f"You will need to RE-RUN the velocity study to get corrected data.")
        print(f"\nTo re-run:")
        print(f"  python scripts/run_max_velocity_study.py --mode carla")

def process_all(results_dir: Path, histories_dir: Path):
    """Process all available studies."""
    print(f"\n{'═'*80}")
    print(f"RECOMPUTING CTE FROM ALL AVAILABLE HISTORY FILES")
    print(f"{'═'*80}")
    
    # Check ablation studies
    ablation_dir = results_dir / "ablation"
    if ablation_dir.exists():
        ablation_types = [d.name for d in ablation_dir.iterdir() if d.is_dir()]
        
        print(f"\nFound {len(ablation_types)} ablation studies:")
        for abl_type in ablation_types:
            print(f"  - {abl_type}")
        
        for abl_type in ablation_types:
            process_ablation_study(abl_type, results_dir, histories_dir)
    
    # Check velocity study
    print(f"\n{'─'*80}")
    print(f"Checking velocity study...")
    process_velocity_study(results_dir, histories_dir)

def main():
    parser = argparse.ArgumentParser(
        description="Recompute CTE metrics from existing history files (fixes bug without re-running)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Recompute specific ablation study
  python scripts/recompute_cte_from_history.py --study ablation --ablation-type sampling_time
  
  # Recompute velocity study (will report if history missing)
  python scripts/recompute_cte_from_history.py --study velocity
  
  # Process everything available
  python scripts/recompute_cte_from_history.py --all
        """
    )
    
    parser.add_argument('--study', choices=['velocity', 'ablation'], 
                       help='Which study to process')
    parser.add_argument('--ablation-type', type=str,
                       help='Specific ablation study (e.g., sampling_time, position_tracking)')
    parser.add_argument('--all', action='store_true',
                       help='Process all available studies')
    parser.add_argument('--results-dir', type=Path, default=Path('results'),
                       help='Results directory (default: results/)')
    parser.add_argument('--histories-dir', type=Path, default=Path('data/histories'),
                       help='Histories directory (default: data/histories/)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.all and not args.study:
        parser.error("Must specify --study or --all")
    
    if args.study == 'ablation' and not args.ablation_type:
        parser.error("--ablation-type required when --study ablation")
    
    # Check directories
    if not args.histories_dir.exists():
        print(f"[FAIL] Histories directory not found: {args.histories_dir}")
        sys.exit(1)
    
    if not args.results_dir.exists():
        print(f"[FAIL] Results directory not found: {args.results_dir}")
        sys.exit(1)
    
    # Process
    if args.all:
        process_all(args.results_dir, args.histories_dir)
    elif args.study == 'velocity':
        process_velocity_study(args.results_dir, args.histories_dir)
    elif args.study == 'ablation':
        process_ablation_study(args.ablation_type, args.results_dir, args.histories_dir)
    
    print(f"\n{'═'*80}")
    print(f"[OK] RECOMPUTATION COMPLETE")
    print(f"{'═'*80}")

if __name__ == '__main__':
    main()
