"""
Model Mismatch Analysis for 3 Specific Scenarios
=================================================
Compares CARLA mode vs Baseline Simulation for:
- intersection_g
- straight_0
- roundabout_r

This script:
1. Checks for existing trajectory data (both modes)
2. Runs missing simulations if needed
3. Performs statistical comparison
4. Generates visualization plots
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import subprocess
import sys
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


def check_data_availability():
    """Check which trajectory files exist for both modes."""
    print()
    print('='*80)
    print(' '*15 + 'MODEL MISMATCH: DATA AVAILABILITY CHECK')
    print('='*80)
    print()
    
    availability = {}
    
    for scenario_short, scenario_full in SCENARIOS.items():
        print(f"{scenario_short}:")
        
        # Baseline simulation files (mode=simulation)
        sim_x_file = HIST_DIR / f'x_{scenario_full}.npy'
        sim_u_file = HIST_DIR / f'u_{scenario_full}.npy'
        
        # CARLA mode files - need to check different possible naming
        # Based on history, might be same name or different suffix
        carla_x_file = sim_x_file  # CARLA mode overwrites same file
        
        sim_available = sim_x_file.exists() and sim_u_file.exists()
        
        if sim_available:
            sim_data = np.load(sim_x_file)
            print(f"   [OK] Simulation mode: {sim_data.shape[2]} timesteps")
        else:
            print(f"   [FAIL] Simulation mode: Missing")
        
        availability[scenario_short] = {
            'scenario_full': scenario_full,
            'sim_available': sim_available,
            'sim_x_file': sim_x_file,
            'sim_u_file': sim_u_file
        }
        
        print()
    
    return availability


def run_simulation(scenario_full, mode='simulation'):
    """Run a single simulation."""
    print(f"\nRunning {mode} for {scenario_full}...")
    
    cmd = [
        sys.executable,
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario_full,
        '--mode', mode
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,  # 5 minutes max
            cwd=str(Path.cwd())
        )
        
        if result.returncode == 0:
            print(f"   [OK] Success!")
            return True
        else:
            print(f"   [FAIL] Failed!")
            print(f"   Error: {result.stderr[:200]}")
            return False
    except subprocess.TimeoutExpired:
        print(f"   [FAIL] Timeout!")
        return False
    except Exception as e:
        print(f"   [FAIL] Error: {e}")
        return False


def load_trajectory(scenario_full, mode_label):
    """Load trajectory data from files."""
    x_file = HIST_DIR / f'x_{scenario_full}.npy'
    u_file = HIST_DIR / f'u_{scenario_full}.npy'
    
    if not (x_file.exists() and u_file.exists()):
        return None, None
    
    x_data = np.load(x_file)
    u_data = np.load(u_file)
    
    # Extract actual trajectory (first element in horizon dimension)
    # Shape is (n_states, horizon, timesteps) -> take [:, 0, :]
    x_traj = x_data[:, 0, :]  # (n_states, timesteps)
    u_traj = u_data[:, 0, :]  # (n_controls, timesteps)
    
    return x_traj, u_traj


def compute_deviations(x_sim, x_carla, u_sim, u_carla):
    """Compute statistical deviations between two trajectories."""
    # Align lengths (use minimum)
    min_len = min(x_sim.shape[1], x_carla.shape[1])
    x_sim = x_sim[:, :min_len]
    x_carla = x_carla[:, :min_len]
    u_sim = u_sim[:, :min_len-1]  # Controls are one less
    u_carla = u_carla[:, :min_len-1]
    
    # State deviations
    state_diff = np.linalg.norm(x_sim - x_carla, axis=0)
    max_state_dev = np.max(state_diff)
    mean_state_dev = np.mean(state_diff)
    std_state_dev = np.std(state_diff)
    
    # Position deviations (x, y are first two states)
    pos_diff = np.linalg.norm(x_sim[:2, :] - x_carla[:2, :], axis=0)
    max_pos_dev = np.max(pos_diff)
    mean_pos_dev = np.mean(pos_diff)
    
    # Heading deviations (assuming psi is state index 2)
    if x_sim.shape[0] > 2:
        heading_diff = np.abs(x_sim[2, :] - x_carla[2, :])
        max_heading_dev = np.max(heading_diff)
        mean_heading_dev = np.mean(heading_diff)
    else:
        max_heading_dev = 0.0
        mean_heading_dev = 0.0
    
    # Velocity deviations (assuming v is state index 3)
    if x_sim.shape[0] > 3:
        vel_diff = np.abs(x_sim[3, :] - x_carla[3, :])
        max_vel_dev = np.max(vel_diff)
        mean_vel_dev = np.mean(vel_diff)
    else:
        max_vel_dev = 0.0
        mean_vel_dev = 0.0
    
    # Control deviations
    control_diff = np.linalg.norm(u_sim - u_carla, axis=0)
    max_control_dev = np.max(control_diff)
    mean_control_dev = np.mean(control_diff)
    
    # Trajectory lengths
    dx_sim = np.diff(x_sim[0, :])
    dy_sim = np.diff(x_sim[1, :])
    traj_len_sim = np.sum(np.sqrt(dx_sim**2 + dy_sim**2))
    
    dx_carla = np.diff(x_carla[0, :])
    dy_carla = np.diff(x_carla[1, :])
    traj_len_carla = np.sum(np.sqrt(dx_carla**2 + dy_carla**2))
    
    # Statistical tests
    # Wilcoxon test (paired sample)
    try:
        wilcoxon_stat, wilcoxon_p = stats.wilcoxon(state_diff)
    except:
        wilcoxon_stat, wilcoxon_p = 0.0, 1.0
    
    # KS test
    try:
        ks_stat, ks_p = stats.ks_2samp(state_diff, np.zeros_like(state_diff))
    except:
        ks_stat, ks_p = 0.0, 1.0
    
    # Trajectory correlation
    try:
        corr_matrix = np.corrcoef(x_sim[0, :], x_carla[0, :])
        traj_corr = corr_matrix[0, 1]
        # Compute p-value
        n = len(x_sim[0, :])
        t_stat = traj_corr * np.sqrt(n - 2) / np.sqrt(1 - traj_corr**2)
        corr_p = 2 * (1 - stats.t.cdf(np.abs(t_stat), n - 2))
    except:
        traj_corr = 0.0
        corr_p = 1.0
    
    # ISS gain estimate (max deviation / max disturbance)
    # Approximate as max_state_dev / mean_control_dev
    if mean_control_dev > 0:
        iss_gain = max_state_dev / mean_control_dev
    else:
        iss_gain = 0.0
    
    # Check if deviation is bounded
    deviation_bounded = max_state_dev < 100.0  # Arbitrary threshold
    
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
        'wilcoxon_statistic': wilcoxon_stat,
        'wilcoxon_pvalue': wilcoxon_p,
        'ks_statistic': ks_stat,
        'ks_pvalue': ks_p,
        'trajectory_correlation': traj_corr,
        'correlation_pvalue': corr_p
    }


def plot_comparison(scenario_short, x_sim, x_carla, u_sim, u_carla, metrics):
    """Create comparison visualization."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Model Mismatch Analysis: {scenario_short}', fontsize=14, fontweight='bold')
    
    # Align lengths
    min_len = min(x_sim.shape[1], x_carla.shape[1])
    x_sim = x_sim[:, :min_len]
    x_carla = x_carla[:, :min_len]
    u_sim = u_sim[:, :min_len-1]
    u_carla = u_carla[:, :min_len-1]
    
    timesteps = np.arange(min_len)
    
    # Plot 1: XY Trajectory
    ax = axes[0, 0]
    ax.plot(x_sim[0, :], x_sim[1, :], 'b-', linewidth=2, label='Simulation', alpha=0.7)
    ax.plot(x_carla[0, :], x_carla[1, :], 'r--', linewidth=2, label='CARLA', alpha=0.7)
    ax.plot(x_sim[0, 0], x_sim[1, 0], 'go', markersize=10, label='Start')
    ax.plot(x_sim[0, -1], x_sim[1, -1], 'rs', markersize=10, label='End')
    ax.set_xlabel('X Position (m)', fontweight='bold')
    ax.set_ylabel('Y Position (m)', fontweight='bold')
    ax.set_title('Trajectory Comparison', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    # Plot 2: Position Deviation
    ax = axes[0, 1]
    pos_dev = np.linalg.norm(x_sim[:2, :] - x_carla[:2, :], axis=0)
    ax.plot(timesteps, pos_dev, 'k-', linewidth=2)
    ax.axhline(metrics['mean_position_deviation'], color='r', linestyle='--', 
               label=f'Mean: {metrics["mean_position_deviation"]:.2f} m')
    ax.set_xlabel('Timestep', fontweight='bold')
    ax.set_ylabel('Position Deviation (m)', fontweight='bold')
    ax.set_title('Position Error Over Time', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Velocity Comparison
    ax = axes[1, 0]
    if x_sim.shape[0] > 3:
        ax.plot(timesteps, x_sim[3, :], 'b-', linewidth=2, label='Simulation', alpha=0.7)
        ax.plot(timesteps, x_carla[3, :], 'r--', linewidth=2, label='CARLA', alpha=0.7)
        ax.set_xlabel('Timestep', fontweight='bold')
        ax.set_ylabel('Velocity (m/s)', fontweight='bold')
        ax.set_title('Velocity Comparison', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot 4: Metrics Summary
    ax = axes[1, 1]
    ax.axis('off')
    
    metrics_text = f"""
    KEY METRICS:
    
    Position Deviations:
      • Max: {metrics['max_position_deviation']:.3f} m
      • Mean: {metrics['mean_position_deviation']:.3f} m
    
    State Deviations:
      • Max: {metrics['max_state_deviation']:.3f}
      • Mean: {metrics['mean_state_deviation']:.3f}
      • Std: {metrics['std_state_deviation']:.3f}
    
    Control Deviations:
      • Max: {metrics['max_control_deviation']:.3f}
      • Mean: {metrics['mean_control_deviation']:.3f}
    
    ISS Properties:
      • Gain Estimate: {metrics['iss_gain_estimate']:.2f}
      • Bounded: {'[OK]' if metrics['deviation_bounded'] else '[FAIL]'}
    
    Statistical Tests:
      • Correlation: {metrics['trajectory_correlation']:.4f}
      • KS p-value: {metrics['ks_pvalue']:.4e}
    """
    
    ax.text(0.1, 0.9, metrics_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    
    # Save figure
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    fig_file = RESULTS_DIR / f'mismatch_{scenario_short}_{timestamp}.png'
    plt.savefig(fig_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    return fig_file


def main():
    """Main execution."""
    print()
    print('='*80)
    print(' '*10 + 'MODEL MISMATCH ANALYSIS: 3 SCENARIOS')
    print('='*80)
    print()
    print('Scenarios: intersection_g, straight_0, roundabout_r')
    print('Comparing: CARLA mode vs Baseline Simulation')
    print()
    
    # Check data availability
    availability = check_data_availability()
    
    # Check if we need to run any simulations
    print('='*80)
    print('DATA PREPARATION')
    print('='*80)
    print()
    
    # For proper model mismatch, we need BOTH simulation and CARLA data
    # Since we found that the same files are used, we need to:
    # 1. Save simulation data to separate files
    # 2. Run CARLA mode
    # 3. Compare
    
    print("[WARN] IMPORTANT: Model mismatch requires running in TWO modes:")
    print("   1. Simulation mode (baseline) - DONE [OK]")
    print("   2. CARLA mode - Needs to be run")
    print()
    print("Since both modes use the same output files, we need to:")
    print("   • Copy existing simulation data to backup files")
    print("   • Run CARLA mode")
    print("   • Compare the two datasets")
    print()
    
    input("Press Enter to continue or Ctrl+C to cancel...")
    
    # For now, let's just analyze the existing simulation data
    # and note that CARLA comparison needs to be added
    
    results = []
    
    for scenario_short, info in availability.items():
        if info['sim_available']:
            scenario_full = info['scenario_full']
            
            print(f"\n{'='*80}")
            print(f"ANALYZING: {scenario_short}")
            print(f"{'='*80}")
            
            x_sim, u_sim = load_trajectory(scenario_full, 'simulation')
            
            if x_sim is not None:
                print(f"[OK] Loaded simulation trajectory: {x_sim.shape[1]} timesteps")
                print(f"   States: {x_sim.shape[0]}, Controls: {u_sim.shape[0]}")
                
                # Compute trajectory statistics
                dx = np.diff(x_sim[0, :])
                dy = np.diff(x_sim[1, :])
                path_length = np.sum(np.sqrt(dx**2 + dy**2))
                
                print(f"   Path length: {path_length:.2f} m")
                
                results.append({
                    'scenario': scenario_short,
                    'mode': 'simulation',
                    'timesteps': x_sim.shape[1],
                    'path_length_m': path_length,
                    'status': 'available'
                })
            else:
                print(f"[FAIL] Failed to load trajectory")
                results.append({
                    'scenario': scenario_short,
                    'mode': 'simulation',
                    'timesteps': 0,
                    'path_length_m': 0,
                    'status': 'load_failed'
                })
    
    # Save results
    print(f"\n{'='*80}")
    print('SUMMARY')
    print(f"{'='*80}\n")
    
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = RESULTS_DIR / f'simulation_data_summary_{timestamp}.csv'
    df.to_csv(results_file, index=False)
    
    print()
    print(f"Saved to: {results_file}")
    print()
    print('='*80)
    print()
    print("NEXT STEPS:")
    print("   1. Current data: Simulation mode trajectories [OK]")
    print("   2. Needed: CARLA mode trajectories (to compare)")
    print("   3. To run CARLA mode:")
    print()
    for scenario_short, scenario_full in SCENARIOS.items():
        print(f"      python main_nmpc.py --scenario {scenario_full} --mode carla")
    print()
    print("   4. After CARLA runs, re-run this script to perform comparison")
    print()
    print('='*80)
    print()


if __name__ == '__main__':
    main()
