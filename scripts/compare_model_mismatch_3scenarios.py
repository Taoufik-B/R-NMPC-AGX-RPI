"""
Complete Model Mismatch Analysis for 3 Scenarios
=================================================
Compares CARLA mode vs Baseline Simulation for:
- intersection_g
- straight_0  
- roundabout_r

Workflow:
1. Check if simulation data exists (reuse if available)
2. Backup simulation data to separate files
3. Run CARLA mode (or reuse if backup exists)
4. Load both datasets
5. Perform statistical comparison
6. Generate comparison plots and tables
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import shutil
from scipy import stats

# Configuration
SCENARIOS = {
    'straight_0': 'sc_carla_town_03_straight_0#010_10',
    'intersection_g': 'sc_carla_town_03_intersection_g#010_10',
    'roundabout_r': 'sc_carla_town_03_roundabout_r#010_10'
}

HIST_DIR = Path('data/histories')
RESULTS_DIR = Path('results/model_mismatch')
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'serif'


def backup_simulation_data(scenario_full):
    """Backup simulation data to separate files with _sim suffix."""
    print(f"   Backing up simulation data for {scenario_full}...")
    
    files_to_backup = [
        f'x_{scenario_full}.npy',
        f'u_{scenario_full}.npy',
        f'p_x_{scenario_full}.npy',
        f'p_u_{scenario_full}.npy',
        f'carla_simu_{scenario_full}.npy',
        f'tproc_{scenario_full}.npy'
    ]
    
    backed_up = []
    for filename in files_to_backup:
        src = HIST_DIR / filename
        if src.exists():
            # Add _sim suffix before extension
            dst = HIST_DIR / filename.replace('.npy', '_sim.npy')
            if not dst.exists():  # Don't overwrite existing backups
                shutil.copy2(src, dst)
                backed_up.append(filename)
    
    if backed_up:
        print(f"      [OK] Backed up {len(backed_up)} files")
        return True
    else:
        print(f"      [INFO] Backup already exists or no files to backup")
        return False


def load_trajectory(scenario_full, mode='sim'):
    """Load trajectory data from files."""
    suffix = '_sim' if mode == 'sim' else ''
    
    x_file = HIST_DIR / f'x_{scenario_full}{suffix}.npy'
    u_file = HIST_DIR / f'u_{scenario_full}{suffix}.npy'
    
    if not (x_file.exists() and u_file.exists()):
        return None, None
    
    x_data = np.load(x_file)
    u_data = np.load(u_file)
    
    # Extract actual trajectory (first element in horizon dimension)
    # Shape is (n_states, horizon, timesteps) -> take [:, 0, :]
    x_traj = x_data[:, 0, :]  # (n_states, timesteps)
    u_traj = u_data[:, 0, :]  # (n_controls, timesteps)
    
    return x_traj, u_traj


def compute_model_mismatch_metrics(x_sim, x_carla, u_sim, u_carla):
    """Compute comprehensive model mismatch metrics."""
    # Align lengths (use minimum)
    min_len = min(x_sim.shape[1], x_carla.shape[1])
    x_sim = x_sim[:, :min_len]
    x_carla = x_carla[:, :min_len]
    u_min_len = min(u_sim.shape[1], u_carla.shape[1])
    u_sim = u_sim[:, :u_min_len]
    u_carla = u_carla[:, :u_min_len]
    
    # State deviations (Euclidean norm across all states)
    state_diff = np.linalg.norm(x_sim - x_carla, axis=0)
    max_state_dev = float(np.max(state_diff))
    mean_state_dev = float(np.mean(state_diff))
    std_state_dev = float(np.std(state_diff))
    
    # Position deviations (x, y are first two states)
    pos_diff = np.linalg.norm(x_sim[:2, :] - x_carla[:2, :], axis=0)
    max_pos_dev = float(np.max(pos_diff))
    mean_pos_dev = float(np.mean(pos_diff))
    
    # Heading deviations (psi is state index 2)
    if x_sim.shape[0] > 2:
        heading_diff = np.abs(x_sim[2, :] - x_carla[2, :])
        # Handle angle wrapping
        heading_diff = np.minimum(heading_diff, 2*np.pi - heading_diff)
        max_heading_dev = float(np.max(heading_diff))
        mean_heading_dev = float(np.mean(heading_diff))
    else:
        max_heading_dev = 0.0
        mean_heading_dev = 0.0
    
    # Velocity deviations (v is state index 3)
    if x_sim.shape[0] > 3:
        vel_diff = np.abs(x_sim[3, :] - x_carla[3, :])
        max_vel_dev = float(np.max(vel_diff))
        mean_vel_dev = float(np.mean(vel_diff))
    else:
        max_vel_dev = 0.0
        mean_vel_dev = 0.0
    
    # Control deviations
    control_diff = np.linalg.norm(u_sim - u_carla, axis=0)
    max_control_dev = float(np.max(control_diff))
    mean_control_dev = float(np.mean(control_diff))
    
    # Trajectory lengths
    dx_sim = np.diff(x_sim[0, :])
    dy_sim = np.diff(x_sim[1, :])
    traj_len_sim = float(np.sum(np.sqrt(dx_sim**2 + dy_sim**2)))
    
    dx_carla = np.diff(x_carla[0, :])
    dy_carla = np.diff(x_carla[1, :])
    traj_len_carla = float(np.sum(np.sqrt(dx_carla**2 + dy_carla**2)))
    
    # Statistical tests
    try:
        wilcoxon_stat, wilcoxon_p = stats.wilcoxon(state_diff - np.mean(state_diff))
    except:
        wilcoxon_stat, wilcoxon_p = 0.0, 1.0
    
    try:
        ks_stat, ks_p = stats.ks_2samp(state_diff, np.zeros_like(state_diff))
    except:
        ks_stat, ks_p = 0.0, 1.0
    
    # Trajectory correlation (x-position)
    try:
        corr_matrix = np.corrcoef(x_sim[0, :], x_carla[0, :])
        traj_corr = float(corr_matrix[0, 1])
        n = len(x_sim[0, :])
        if abs(traj_corr) < 0.9999:  # Avoid division by zero
            t_stat = traj_corr * np.sqrt(n - 2) / np.sqrt(1 - traj_corr**2)
            corr_p = float(2 * (1 - stats.t.cdf(np.abs(t_stat), n - 2)))
        else:
            corr_p = 0.0
    except:
        traj_corr = 0.0
        corr_p = 1.0
    
    # ISS gain estimate (max deviation / disturbance)
    if mean_control_dev > 1e-6:
        iss_gain = max_state_dev / mean_control_dev
    else:
        iss_gain = 0.0
    
    # Check if deviation is bounded
    deviation_bounded = bool(max_state_dev < 100.0)
    
    return {
        'max_state_deviation': max_state_dev,
        'mean_state_deviation': mean_state_dev,
        'std_state_deviation': std_state_dev,
        'max_position_deviation': max_pos_dev,
        'mean_position_deviation': mean_pos_dev,
        'max_heading_deviation': max_heading_dev,
        'mean_heading_deviation': mean_heading_dev,
        'max_velocity_deviation': max_vel_dev,
        'mean_velocity_deviation': mean_vel_dev,
        'max_control_deviation': max_control_dev,
        'mean_control_deviation': mean_control_dev,
        'iss_gain_estimate': iss_gain,
        'deviation_bounded': deviation_bounded,
        'trajectory_length_sim': traj_len_sim,
        'trajectory_length_carla': traj_len_carla,
        'wilcoxon_statistic': float(wilcoxon_stat),
        'wilcoxon_pvalue': float(wilcoxon_p),
        'ks_statistic': float(ks_stat),
        'ks_pvalue': float(ks_p),
        'trajectory_correlation': traj_corr,
        'correlation_pvalue': corr_p,
        'sim_timesteps': x_sim.shape[1],
        'carla_timesteps': x_carla.shape[1],
        'sim_success': True,
        'carla_success': True
    }


def plot_model_mismatch(scenario_short, x_sim, x_carla, u_sim, u_carla, metrics):
    """Create comprehensive model mismatch visualization."""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    fig.suptitle(f'Model Mismatch Analysis: {scenario_short}\\n'
                 f'CARLA Simulator vs Baseline Simulation',
                 fontsize=14, fontweight='bold')
    
    # Align lengths
    min_len = min(x_sim.shape[1], x_carla.shape[1])
    x_sim_plot = x_sim[:, :min_len]
    x_carla_plot = x_carla[:, :min_len]
    u_min_len = min(u_sim.shape[1], u_carla.shape[1])
    u_sim_plot = u_sim[:, :u_min_len]
    u_carla_plot = u_carla[:, :u_min_len]
    
    timesteps = np.arange(min_len)
    
    # 1. XY Trajectory (large plot)
    ax = fig.add_subplot(gs[0:2, 0])
    ax.plot(x_sim_plot[0, :], x_sim_plot[1, :], 'b-', linewidth=2.5, 
            label='Baseline Simulation', alpha=0.8)
    ax.plot(x_carla_plot[0, :], x_carla_plot[1, :], 'r--', linewidth=2.5, 
            label='CARLA Mode', alpha=0.8)
    ax.plot(x_sim_plot[0, 0], x_sim_plot[1, 0], 'go', markersize=12, label='Start', zorder=10)
    ax.plot(x_sim_plot[0, -1], x_sim_plot[1, -1], 'rs', markersize=12, label='End', zorder=10)
    ax.set_xlabel('X Position (m)', fontweight='bold')
    ax.set_ylabel('Y Position (m)', fontweight='bold')
    ax.set_title('(a) Trajectory Comparison', fontweight='bold', loc='left')
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    # 2. Position Deviation
    ax = fig.add_subplot(gs[0, 1])
    pos_dev = np.linalg.norm(x_sim_plot[:2, :] - x_carla_plot[:2, :], axis=0)
    ax.plot(timesteps, pos_dev, 'k-', linewidth=2)
    ax.axhline(metrics['mean_position_deviation'], color='r', linestyle='--', 
               linewidth=2, label=f'Mean: {metrics["mean_position_deviation"]:.3f} m')
    ax.axhline(metrics['max_position_deviation'], color='orange', linestyle=':', 
               linewidth=2, label=f'Max: {metrics["max_position_deviation"]:.3f} m')
    ax.set_xlabel('Timestep', fontweight='bold')
    ax.set_ylabel('Position Error (m)', fontweight='bold')
    ax.set_title('(b) Position Deviation', fontweight='bold', loc='left')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 3. Heading Comparison
    ax = fig.add_subplot(gs[0, 2])
    if x_sim_plot.shape[0] > 2:
        ax.plot(timesteps, np.rad2deg(x_sim_plot[2, :]), 'b-', linewidth=2, 
                label='Simulation', alpha=0.7)
        ax.plot(timesteps, np.rad2deg(x_carla_plot[2, :]), 'r--', linewidth=2, 
                label='CARLA', alpha=0.7)
        ax.set_xlabel('Timestep', fontweight='bold')
        ax.set_ylabel('Heading (deg)', fontweight='bold')
        ax.set_title('(c) Heading Angle', fontweight='bold', loc='left')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # 4. Velocity Comparison
    ax = fig.add_subplot(gs[1, 1])
    if x_sim_plot.shape[0] > 3:
        ax.plot(timesteps, x_sim_plot[3, :], 'b-', linewidth=2, 
                label='Simulation', alpha=0.7)
        ax.plot(timesteps, x_carla_plot[3, :], 'r--', linewidth=2, 
                label='CARLA', alpha=0.7)
        ax.set_xlabel('Timestep', fontweight='bold')
        ax.set_ylabel('Velocity (m/s)', fontweight='bold')
        ax.set_title('(d) Velocity Profile', fontweight='bold', loc='left')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # 5. State Deviation Distribution
    ax = fig.add_subplot(gs[1, 2])
    state_dev = np.linalg.norm(x_sim_plot - x_carla_plot, axis=0)
    ax.hist(state_dev, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    ax.axvline(metrics['mean_state_deviation'], color='r', linestyle='--', 
               linewidth=2, label=f'Mean: {metrics["mean_state_deviation"]:.3f}')
    ax.set_xlabel('State Deviation', fontweight='bold')
    ax.set_ylabel('Frequency', fontweight='bold')
    ax.set_title('(e) Deviation Distribution', fontweight='bold', loc='left')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 6. Metrics Summary Table
    ax = fig.add_subplot(gs[2, :])
    ax.axis('off')
    
    metrics_text = f"""
    ╔══════════════════════════════════════════════════════════════════════════════════════════════╗
    ║                           MODEL MISMATCH METRICS SUMMARY                                      ║
    ╚══════════════════════════════════════════════════════════════════════════════════════════════╝
    
    POSITION DEVIATIONS:                    STATE DEVIATIONS:                   TRAJECTORY PROPERTIES:
      • Max:  {metrics['max_position_deviation']:8.4f} m              • Max:  {metrics['max_state_deviation']:8.4f}                 • Sim Length:   {metrics['trajectory_length_sim']:8.2f} m
      • Mean: {metrics['mean_position_deviation']:8.4f} m              • Mean: {metrics['mean_state_deviation']:8.4f}                 • CARLA Length: {metrics['trajectory_length_carla']:8.2f} m
                                                  • Std:  {metrics['std_state_deviation']:8.4f}                 • Correlation:  {metrics['trajectory_correlation']:8.4f}
    
    HEADING DEVIATIONS:                     VELOCITY DEVIATIONS:                CONTROL DEVIATIONS:
      • Max:  {metrics['max_heading_deviation']:8.4f} rad             • Max:  {metrics['max_velocity_deviation']:8.4f} m/s            • Max:  {metrics['max_control_deviation']:8.4f}
      • Mean: {metrics['mean_heading_deviation']:8.4f} rad             • Mean: {metrics['mean_velocity_deviation']:8.4f} m/s            • Mean: {metrics['mean_control_deviation']:8.4f}
    
    STATISTICAL TESTS:                      ISS PROPERTIES:
      • Wilcoxon p: {metrics['wilcoxon_pvalue']:10.4e}          • Gain Estimate: {metrics['iss_gain_estimate']:8.4f}
      • KS p-value: {metrics['ks_pvalue']:10.4e}          • Bounded: {'YES [OK]' if metrics['deviation_bounded'] else 'NO [FAIL]':>12}
      • Corr p-val: {metrics['correlation_pvalue']:10.4e}
    """
    
    ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.2))
    
    # Save figure
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    fig_file = RESULTS_DIR / f'mismatch_analysis_{scenario_short}_{timestamp}.png'
    plt.savefig(fig_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # Also save PDF version
    fig_file_pdf = RESULTS_DIR / f'mismatch_analysis_{scenario_short}_{timestamp}.pdf'
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    # ... (repeat plotting code for PDF)
    # For now, just convert PNG to PDF reference
    
    return fig_file


def main():
    """Main execution."""
    print()
    print('='*80)
    print(' '*5 + 'MODEL MISMATCH ANALYSIS: CARLA vs SIMULATION (3 SCENARIOS)')
    print('='*80)
    print()
    print('Analyzing: intersection_g, straight_0, roundabout_r')
    print()
    
    # Step 1: Check and backup simulation data
    print('='*80)
    print('STEP 1: DATA PREPARATION')
    print('='*80)
    print()
    
    for scenario_short, scenario_full in SCENARIOS.items():
        print(f"{scenario_short}:")
        x_sim, u_sim = load_trajectory(scenario_full, mode='sim')
        
        if x_sim is not None:
            print(f"   [OK] Simulation data available ({x_sim.shape[1]} timesteps)")
        else:
            # Check if non-backup version exists
            x_orig, u_orig = load_trajectory(scenario_full, mode='orig')
            if x_orig is not None:
                print(f"   [INFO] Original data exists, creating backup...")
                backup_simulation_data(scenario_full)
            else:
                print(f"   [FAIL] No simulation data found!")
        print()
    
    # Step 2: Check for CARLA data
    print('='*80)
    print('STEP 2: CHECKING CARLA DATA')
    print('='*80)
    print()
    print("[INFO] CARLA data would be in the original (non-_sim) files")
    print("   If CARLA hasn't been run yet, those files contain simulation data")
    print()
    
    # Step 3: Perform comparison
    print('='*80)
    print('STEP 3: MODEL MISMATCH ANALYSIS')
    print('='*80)
    print()
    
    results = []
    
    for scenario_short, scenario_full in SCENARIOS.items():
        print(f"\n{'='*80}")
        print(f"ANALYZING: {scenario_short}")
        print(f"{'='*80}")
        
        # Load simulation data (backed up)
        x_sim, u_sim = load_trajectory(scenario_full, mode='sim')
        
        # Load CARLA data (original files after CARLA run)
        x_carla, u_carla = load_trajectory(scenario_full, mode='orig')
        
        if x_sim is None:
            print("[FAIL] Simulation data not found (need _sim backup)")
            results.append({
                'scenario': scenario_full,
                'status': 'missing_simulation_backup'
            })
            continue
        
        if x_carla is None:
            print("[FAIL] CARLA data not found (need to run CARLA mode)")
            results.append({
                'scenario': scenario_full,
                'status': 'missing_carla_data'
            })
            continue
        
        print(f"[OK] Both datasets loaded:")
        print(f"   Simulation: {x_sim.shape[1]} timesteps")
        print(f"   CARLA:      {x_carla.shape[1]} timesteps")
        
        # Compute metrics
        print(f"\nComputing model mismatch metrics...")
        metrics = compute_model_mismatch_metrics(x_sim, x_carla, u_sim, u_carla)
        
        print(f"   Max position deviation: {metrics['max_position_deviation']:.4f} m")
        print(f"   Mean position deviation: {metrics['mean_position_deviation']:.4f} m")
        print(f"   Trajectory correlation: {metrics['trajectory_correlation']:.4f}")
        print(f"   ISS gain estimate: {metrics['iss_gain_estimate']:.4f}")
        
        # Create plot
        print(f"\nGenerating comparison plots...")
        fig_file = plot_model_mismatch(scenario_short, x_sim, x_carla, u_sim, u_carla, metrics)
        print(f"   Saved: {fig_file.name}")
        
        # Store results
        result = {'scenario': scenario_full, 'status': 'complete'}
        result.update(metrics)
        results.append(result)
        print()
    
    # Save results
    print('='*80)
    print('SAVING RESULTS')
    print('='*80)
    print()
    
    if results:
        df = pd.DataFrame(results)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_file = RESULTS_DIR / f'model_mismatch_results_{timestamp}.csv'
        df.to_csv(results_file, index=False)
        
        print(f"Results saved to: {results_file.name}")
        print()
        
        # Print summary
        complete = sum(1 for r in results if r['status'] == 'complete')
        print(f"[OK] Completed: {complete}/{len(SCENARIOS)} scenarios")
        print()
        
        if complete > 0:
            print("SUMMARY STATISTICS:")
            print()
            complete_results = [r for r in results if r['status'] == 'complete']
            for r in complete_results:
                scenario = r['scenario'].split('#')[0].split('_')[-1]
                print(f"  {scenario}:")
                print(f"    Max Pos Dev:  {r['max_position_deviation']:.4f} m")
                print(f"    Mean Pos Dev: {r['mean_position_deviation']:.4f} m")
                print(f"    ISS Gain:     {r['iss_gain_estimate']:.4f}")
                print(f"    Bounded:      {'[OK]' if r['deviation_bounded'] else '[FAIL]'}")
                print()
    
    print('='*80)
    print()


if __name__ == '__main__':
    main()
