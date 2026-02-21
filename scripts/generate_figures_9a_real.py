#!/usr/bin/env python3
"""
Generate Figure 9(a) for ALL Scenarios using ACTUAL trajectory data

Loads saved .npy history files from simulations to plot real trajectories.
Generates both PNG (300 DPI) and PDF (vector) formats.
"""

import subprocess
import re
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

# Configure matplotlib for publication
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10

# All scenarios
SCENARIOS = [
    ('sc_carla_town_03_straight_0#010_10', 'straight_0', 'Straight'),
    ('sc_carla_town_03_intersection_g#010_10', 'intersection_g', 'Intersection (green)'),
    ('sc_carla_town_03_intersection_b#010_10', 'intersection_b', 'Intersection (blue)'),
    ('sc_carla_town_03_intersection_r#010_10', 'intersection_r', 'Intersection (red)'),
    ('sc_carla_town_03_roundabout_g#010_10', 'roundabout_g', 'Roundabout (green)'),
    ('sc_carla_town_03_roundabout_b#010_10', 'roundabout_b', 'Roundabout (blue)'),
    ('sc_carla_town_03_roundabout_r#010_10', 'roundabout_r', 'Roundabout (red)'),
]

# Disturbance configurations
DISTURBANCES = [
    {'name': 'Baseline', 'args': [], 'color': 'black', 'style': '-', 'linewidth': 2.5, 'alpha': 1.0},
    {'name': 'Curvature ε=0.1', 'args': ['--curvature-error', '0.1'], 'color': '#2E86AB', 'style': '--', 'linewidth': 2, 'alpha': 0.9},
    {'name': 'Model δ=10%', 'args': ['--model-error', '10.0'], 'color': '#A23B72', 'style': '-.', 'linewidth': 2, 'alpha': 0.9},
    {'name': 'Sensor σ=0.1m', 'args': ['--sensor-noise', '0.1'], 'color': '#F18F01', 'style': ':', 'linewidth': 2.5, 'alpha': 0.9},
]


def run_simulation_and_save(scenario_full, disturbance_config, label):
    """Run simulation with --save-history to generate trajectory data."""
    
    cmd = [
        sys.executable,
        'main_nmpc.py',
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', scenario_full,
        '--mode', 'simulation',
        '--label', label,
    ] + disturbance_config['args']
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
            cwd='/home/taoufik/projects/_phd/R-NMPC-AGX-RPI/sc.3'
        )
        
        # Parse CTE from output
        cte_mean = None
        for line in result.stdout.split('\n'):
            if 'Cross-track error (CTE): mean=' in line:
                match = re.search(r'mean=(\d+\.?\d*)m', line)
                if match:
                    cte_mean = float(match.group(1))
        
        return {'success': cte_mean is not None, 'cte_mean': cte_mean or 0.0}
        
    except Exception as e:
        print(f"      [FAIL] Error: {str(e)[:50]}")
        return {'success': False, 'cte_mean': 0.0}


def load_trajectory_data(scenario_full, label):
    """Load actual trajectory data from .npy files."""
    
    # Construct file paths
    hist_dir = Path('data/histories')
    x_file = hist_dir / f'x_{scenario_full}_{label}.npy'
    p_x_file = hist_dir / f'p_x_{scenario_full}_{label}.npy'
    u_file = hist_dir / f'u_{scenario_full}_{label}.npy'
    
    if not x_file.exists() or not p_x_file.exists():
        return None
    
    # Load data: shape is (nstates, N+1, timesteps)
    x = np.load(x_file)  # [x, y, psi, v]
    p_x = np.load(p_x_file)  # reference trajectory
    
    # Extract trajectories (take first state from prediction horizon at each timestep)
    x_actual = x[0, 0, :]  # x position
    y_actual = x[1, 0, :]  # y position
    v_actual = x[3, 0, :]  # velocity
    psi_actual = x[2, 0, :]  # heading
    
    # Extract reference path
    x_ref = p_x[0, 1, :]  # reference x (skip first which is current state)
    y_ref = p_x[1, 1, :]  # reference y
    
    # Time vector
    dt = 0.068  # control timestep
    time = np.arange(len(x_actual)) * dt
    
    return {
        'x_actual': x_actual,
        'y_actual': y_actual,
        'x_ref': x_ref,
        'y_ref': y_ref,
        'velocity': v_actual,
        'heading': psi_actual,
        'time': time,
    }


def plot_figure_9a_single_scenario(scenario_info, trajectories, output_dir):
    """Generate Figure 9(a) for a single scenario using REAL data."""
    
    scenario_full, scenario_short, display_name = scenario_info
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Panel 1: X-Y Trajectory
    ax1 = fig.add_subplot(gs[0, :])
    
    # Reference path (from first trajectory)
    if trajectories[0] is not None:
        ax1.plot(trajectories[0]['x_ref'], trajectories[0]['y_ref'], 
                'k--', linewidth=1.5, alpha=0.4, label='Reference Path')
    
    # Actual trajectories
    for dist_config, traj in zip(DISTURBANCES, trajectories):
        if traj is not None:
            ax1.plot(traj['x_actual'], traj['y_actual'],
                    color=dist_config['color'], linestyle=dist_config['style'], 
                    linewidth=dist_config['linewidth'], alpha=dist_config['alpha'],
                    label=dist_config['name'])
    
    ax1.set_xlabel('X Position (m)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Y Position (m)', fontsize=12, fontweight='bold')
    ax1.set_title('(a) Spatial Trajectory', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10, loc='best', framealpha=0.9)
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax1.axis('equal')
    
    # Panel 2: Velocity vs Time
    ax2 = fig.add_subplot(gs[1, 0])
    
    for dist_config, traj in zip(DISTURBANCES, trajectories):
        if traj is not None:
            ax2.plot(traj['time'], traj['velocity'],
                    color=dist_config['color'], linestyle=dist_config['style'],
                    linewidth=dist_config['linewidth'], alpha=dist_config['alpha'],
                    label=dist_config['name'])
    
    ax2.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Velocity (m/s)', fontsize=12, fontweight='bold')
    ax2.set_title('(b) Velocity Profile', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9, loc='best', framealpha=0.9)
    ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax2.set_ylim([0, 16])
    
    # Panel 3: Heading vs Time
    ax3 = fig.add_subplot(gs[1, 1])
    
    for dist_config, traj in zip(DISTURBANCES, trajectories):
        if traj is not None:
            heading_deg = np.rad2deg(traj['heading'])
            ax3.plot(traj['time'], heading_deg,
                    color=dist_config['color'], linestyle=dist_config['style'],
                    linewidth=dist_config['linewidth'], alpha=dist_config['alpha'],
                    label=dist_config['name'])
    
    ax3.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Heading (deg)', fontsize=12, fontweight='bold')
    ax3.set_title('(c) Heading Angle', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=9, loc='best', framealpha=0.9)
    ax3.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    
    # Overall title
    fig.suptitle(f'Figure 9(a): State Trajectories - {display_name}',
                fontsize=15, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save PNG
    output_file_png = output_dir / f'figure_9a_{scenario_short}.png'
    plt.savefig(output_file_png, dpi=300, bbox_inches='tight', facecolor='white')
    
    # Save PDF
    output_file_pdf = output_dir / f'figure_9a_{scenario_short}.pdf'
    plt.savefig(output_file_pdf, bbox_inches='tight', facecolor='white')
    
    plt.close()
    
    return output_file_png, output_file_pdf


def main():
    print()
    print('=' * 100)
    print(' ' * 20 + 'GENERATE FIGURE 9(a) FOR ALL SCENARIOS (REAL DATA)')
    print('=' * 100)
    print(f"Scenarios: {len(SCENARIOS)}")
    print(f"Disturbances per scenario: {len(DISTURBANCES)}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print('=' * 100)
    print()
    
    # Create output directory
    output_dir = Path('results/iss_experiments/all_figures_9_real')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate Figure 9(a) for each scenario
    print("GENERATING FIGURE 9(a) WITH REAL TRAJECTORY DATA:")
    print()
    
    all_files = []
    
    for idx, scenario_info in enumerate(SCENARIOS, 1):
        scenario_full, scenario_short, display_name = scenario_info
        
        print(f"[{idx}/{len(SCENARIOS)}] {display_name}")
        print(f"  Scenario: {scenario_short}")
        
        # Run simulations and collect trajectories
        trajectories = []
        for dist_idx, dist_config in enumerate(DISTURBANCES):
            label = f"fig9a_{dist_idx}"
            print(f"    • {dist_config['name']:<20}", end=' ', flush=True)
            
            # Run simulation
            result = run_simulation_and_save(scenario_full, dist_config, label)
            
            if result['success']:
                print(f"[OK] CTE: {result['cte_mean']:.3f}m", end='')
                
                # Load trajectory data
                traj = load_trajectory_data(scenario_full, label)
                if traj is not None:
                    print(f" (loaded {len(traj['x_actual'])} points)")
                    trajectories.append(traj)
                else:
                    print(" [WARN] Failed to load")
                    trajectories.append(None)
            else:
                print("[FAIL] Failed")
                trajectories.append(None)
        
        # Generate figure if we have at least one trajectory
        if any(t is not None for t in trajectories):
            print("  Creating figure...", end=' ', flush=True)
            png_file, pdf_file = plot_figure_9a_single_scenario(scenario_info, trajectories, output_dir)
            print(f"[OK]")
            print(f"    PNG: {png_file.name}")
            print(f"    PDF: {pdf_file.name}")
            all_files.append((scenario_short, png_file, pdf_file))
        else:
            print("  [WARN] No trajectories available, skipping figure")
        
        print()
    
    # Summary
    print('=' * 100)
    print(' ' * 35 + 'SUMMARY')
    print('=' * 100)
    print()
    print(f"[OK] Generated {len(all_files)} Figure 9(a) variants using REAL trajectory data")
    print(f"[OK] All figures in PNG (300 DPI) and PDF (vector) formats")
    print()
    print("OUTPUT DIRECTORY:")
    print(f"   {output_dir}")
    print()
    print("FILES:")
    for scenario_short, png_file, pdf_file in all_files:
        print(f"   {scenario_short:<18}: {png_file.name}, {pdf_file.name}")
    print()
    print('=' * 100)
    print()


if __name__ == '__main__':
    main()
