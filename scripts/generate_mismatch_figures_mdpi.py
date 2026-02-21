"""
Generate Model Mismatch Comparison Figures for MDPI Publication
- PDF format at 300 DPI
- 5-panel layout (no metrics text panel)
- MDPI-compliant styling
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

# MDPI style settings
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 10,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 12,
    'lines.linewidth': 1.5,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.3
})

def load_trajectory(scenario, suffix=''):
    """Load trajectory data for a scenario"""
    data_dir = Path('data/histories')
    
    # State trajectory: [5, N_horizon+1, N_timesteps]
    x_file = data_dir / f'x_{scenario}{suffix}.npy'
    x = np.load(x_file)
    
    # Control inputs: [2, N_horizon, N_timesteps]
    u_file = data_dir / f'u_{scenario}{suffix}.npy'
    u = np.load(u_file)
    
    # Extract actual states (first element of horizon)
    states = x[:, 0, :]  # [5, N_timesteps]
    controls = u[:, 0, :]  # [2, N_timesteps]
    
    return states, controls

def plot_mismatch_comparison_mdpi(scenario, sim_states, carla_states, sim_controls, carla_controls, metrics):
    """
    Create 5-panel comparison plot in MDPI style (without metrics text panel)
    
    Panels:
    1. XY trajectory comparison
    2. Position deviation over time
    3. Velocity comparison
    4. Acceleration control comparison
    5. Steering control comparison
    """
    
    # Create figure with 5 panels (2 rows x 3 columns, using 5 subplots)
    fig = plt.figure(figsize=(11, 7))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.35, 
                          left=0.08, right=0.97, top=0.93, bottom=0.08)
    
    # Extract data
    sim_x = sim_states[0, :]
    sim_y = sim_states[1, :]
    sim_v = sim_states[3, :]
    
    carla_x = carla_states[0, :]
    carla_y = carla_states[1, :]
    carla_v = carla_states[3, :]
    
    sim_acc = sim_controls[0, :]
    sim_steer = sim_controls[1, :]
    
    carla_acc = carla_controls[0, :]
    carla_steer = carla_controls[1, :]
    
    # Compute position deviations
    min_len = min(len(sim_x), len(carla_x))
    pos_dev = np.sqrt((carla_x[:min_len] - sim_x[:min_len])**2 + 
                      (carla_y[:min_len] - sim_y[:min_len])**2)
    time = np.arange(min_len) * 0.1  # Assuming 10 Hz
    
    # Colors
    color_sim = '#2E86AB'  # Blue
    color_carla = '#A23B72'  # Purple/magenta
    color_dev = '#F18F01'  # Orange
    
    # Panel 1: XY Trajectory Comparison
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(sim_x, sim_y, '-', color=color_sim, label='Simulation', linewidth=1.5, alpha=0.8)
    ax1.plot(carla_x, carla_y, '--', color=color_carla, label='CARLA', linewidth=1.5, alpha=0.8)
    ax1.set_xlabel('X Position (m)')
    ax1.set_ylabel('Y Position (m)')
    ax1.set_title('(a) Trajectory Comparison')
    ax1.legend(loc='best', framealpha=0.9)
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal', adjustable='datalim')
    
    # Panel 2: Position Deviation
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(time, pos_dev, '-', color=color_dev, linewidth=1.5)
    ax2.axhline(metrics['mean_position_deviation'], color='red', 
                linestyle=':', linewidth=1.0, alpha=0.7, label=f'Mean: {metrics["mean_position_deviation"]:.2f}m')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Position Deviation (m)')
    ax2.set_title('(b) Position Deviation Over Time')
    ax2.legend(loc='best', framealpha=0.9)
    ax2.grid(True, alpha=0.3)
    
    # Panel 3: Velocity Comparison
    ax3 = fig.add_subplot(gs[0, 2])
    time_sim = np.arange(len(sim_v)) * 0.1
    time_carla = np.arange(len(carla_v)) * 0.1
    ax3.plot(time_sim, sim_v, '-', color=color_sim, label='Simulation', linewidth=1.5, alpha=0.8)
    ax3.plot(time_carla, carla_v, '--', color=color_carla, label='CARLA', linewidth=1.5, alpha=0.8)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Velocity (m/s)')
    ax3.set_title('(c) Velocity Comparison')
    ax3.legend(loc='best', framealpha=0.9)
    ax3.grid(True, alpha=0.3)
    
    # Panel 4: Acceleration Control
    ax4 = fig.add_subplot(gs[1, 0])
    time_sim = np.arange(len(sim_acc)) * 0.1
    time_carla = np.arange(len(carla_acc)) * 0.1
    ax4.plot(time_sim, sim_acc, '-', color=color_sim, label='Simulation', linewidth=1.5, alpha=0.8)
    ax4.plot(time_carla, carla_acc, '--', color=color_carla, label='CARLA', linewidth=1.5, alpha=0.8)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Acceleration (m/s²)')
    ax4.set_title('(d) Acceleration Control')
    ax4.legend(loc='best', framealpha=0.9)
    ax4.grid(True, alpha=0.3)
    
    # Panel 5: Steering Control
    ax5 = fig.add_subplot(gs[1, 1])
    time_sim = np.arange(len(sim_steer)) * 0.1
    time_carla = np.arange(len(carla_steer)) * 0.1
    ax5.plot(time_sim, sim_steer, '-', color=color_sim, label='Simulation', linewidth=1.5, alpha=0.8)
    ax5.plot(time_carla, carla_steer, '--', color=color_carla, label='CARLA', linewidth=1.5, alpha=0.8)
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Steering Angle (rad)')
    ax5.set_title('(e) Steering Control')
    ax5.legend(loc='best', framealpha=0.9)
    ax5.grid(True, alpha=0.3)
    
    # Add overall title with scenario name
    scenario_name = scenario.split('_')[-2]  # Extract scenario type
    fig.suptitle(f'Model Mismatch Analysis: {scenario_name.capitalize()}', 
                 fontsize=12, fontweight='bold')
    
    return fig

def compute_mismatch_metrics(sim_states, carla_states, sim_controls, carla_controls):
    """Compute mismatch metrics between simulation and CARLA"""
    
    # Align timesteps
    min_timesteps = min(sim_states.shape[1], carla_states.shape[1])
    sim_states = sim_states[:, :min_timesteps]
    carla_states = carla_states[:, :min_timesteps]
    sim_controls = sim_controls[:, :min_timesteps]
    carla_controls = carla_controls[:, :min_timesteps]
    
    # Position deviation (XY)
    pos_dev = np.sqrt((carla_states[0, :] - sim_states[0, :])**2 + 
                      (carla_states[1, :] - sim_states[1, :])**2)
    
    # State deviation (all states)
    state_dev = np.linalg.norm(carla_states - sim_states, axis=0)
    
    # Control deviation
    control_dev = np.linalg.norm(carla_controls - sim_controls, axis=0)
    
    # ISS gain estimate (max output dev / max input dev)
    # Treating model mismatch as "input disturbance"
    iss_gain = np.max(state_dev) / (np.max(control_dev) + 1e-6)
    
    metrics = {
        'max_position_deviation': np.max(pos_dev),
        'mean_position_deviation': np.mean(pos_dev),
        'std_position_deviation': np.std(pos_dev),
        'max_state_deviation': np.max(state_dev),
        'mean_state_deviation': np.mean(state_dev),
        'iss_gain': iss_gain,
    }
    
    return metrics

def main():
    """Generate MDPI-compliant figures for all 3 scenarios"""
    
    scenarios = [
        'sc_carla_town_03_straight_0#010_10',
        'sc_carla_town_03_intersection_g#010_10',
        'sc_carla_town_03_roundabout_r#010_10'
    ]
    
    output_dir = Path('results/model_mismatch')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    print()
    print("=" * 80)
    print(" " * 20 + "MDPI FIGURE GENERATION")
    print("=" * 80)
    print()
    print("Configuration:")
    print("  • Format: PDF at 300 DPI")
    print("  • Layout: 5-panel (no metrics text)")
    print("  • Style: MDPI-compliant")
    print("  • Scenarios: 3 (straight, intersection, roundabout)")
    print()
    print("=" * 80)
    print()
    
    for idx, scenario in enumerate(scenarios, 1):
        scenario_short = scenario.split('_')[-2]
        print(f"[{idx}/3] Processing {scenario_short}...", end=' ', flush=True)
        
        try:
            # Load simulation data (backed up)
            sim_states, sim_controls = load_trajectory(scenario, suffix='_sim')
            
            # Load CARLA data (original files)
            carla_states, carla_controls = load_trajectory(scenario, suffix='')
            
            # Compute metrics
            metrics = compute_mismatch_metrics(sim_states, carla_states, 
                                              sim_controls, carla_controls)
            
            # Generate plot
            fig = plot_mismatch_comparison_mdpi(scenario, sim_states, carla_states,
                                               sim_controls, carla_controls, metrics)
            
            # Save as PDF
            pdf_file = output_dir / f'figure_mismatch_{scenario_short}_mdpi.pdf'
            fig.savefig(pdf_file, format='pdf', dpi=300, bbox_inches='tight')
            plt.close(fig)
            
            print(f"[OK] Saved: {pdf_file.name}")
            
        except Exception as e:
            print(f"[FAIL] Error: {str(e)}")
    
    print()
    print("=" * 80)
    print("[OK] MDPI Figure Generation Complete!")
    print()
    print(f"Output directory: {output_dir}")
    print()
    print("Generated files:")
    for pdf in sorted(output_dir.glob('figure_mismatch_*_mdpi.pdf')):
        size_kb = pdf.stat().st_size / 1024
        print(f"  • {pdf.name} ({size_kb:.1f} KB)")
    print()
    print("=" * 80)
    print()

if __name__ == '__main__':
    main()
