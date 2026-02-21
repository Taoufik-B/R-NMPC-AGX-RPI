#!/usr/bin/env python3
"""
Generate Figure 9(a) for roundabout_b scenario with real trajectory data.
This is the PRIMARY figure for the paper showing spatial tracking performance.

Runs 4 simulations:
1. Baseline (no disturbance)
2. Curvature error (ε=0.1)
3. Model mismatch (δ=10%)
4. Sensor noise (σ=0.1m)

Each simulation saves history, then loads the actual trajectory data to plot.
"""

import subprocess
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
HISTORY_DIR = PROJECT_ROOT / 'data' / 'histories'
OUTPUT_DIR = PROJECT_ROOT / 'results' / 'iss_experiments' / 'figure_9a_roundabout_b'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Scenario configuration
SCENARIO = 'sc_carla_town_03_roundabout_b#010_10'
SCENARIO_SHORT = 'roundabout_b'

# Disturbance configurations matching Figure 8
DISTURBANCES = [
    {
        'label': 'baseline',
        'name': 'Baseline',
        'description': 'No disturbance',
        'args': [],
        'color': '#2ecc71',  # Green
        'linestyle': '-',
        'linewidth': 2.5
    },
    {
        'label': 'curvature_eps01',
        'name': 'Curvature ε=0.1',
        'description': 'Curvature estimation error',
        'args': ['--curvature-error', '0.1'],
        'color': '#3498db',  # Blue
        'linestyle': '--',
        'linewidth': 2.0
    },
    {
        'label': 'model_delta10',
        'name': 'Model δ=10%',
        'description': 'Model mismatch (10% parameter error)',
        'args': ['--model-mismatch', '0.1'],
        'color': '#e74c3c',  # Red
        'linestyle': ':',
        'linewidth': 2.0
    },
    {
        'label': 'sensor_sigma01',
        'name': 'Sensor σ=0.1m',
        'description': 'Measurement noise',
        'args': ['--sensor-noise', '0.1'],
        'color': '#f39c12',  # Orange
        'linestyle': '-.',
        'linewidth': 2.0
    }
]

def run_simulation(scenario, label, extra_args):
    """Run simulation and save history."""
    print(f"\n  Running: {label}")
    print(f"    Scenario: {scenario}")
    print(f"    Args: {' '.join(extra_args)}")
    
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / 'main_nmpc.py'),
        '--scenario', scenario,
        '--label', label,
        '--mode', 'simulation',
        '--save-history',
    ] + extra_args
    
    try:
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=120
        )
        
        if result.returncode == 0:
            print(f"    [OK] Success")
            return True
        else:
            print(f"    [FAIL] Failed (return code {result.returncode})")
            if result.stderr:
                print(f"    Error: {result.stderr[:200]}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"    [FAIL] Timeout (>120s)")
        return False
    except Exception as e:
        print(f"    [FAIL] Exception: {e}")
        return False

def load_trajectory_data(scenario, label):
    """Load actual trajectory data from saved history files."""
    try:
        x_file = HISTORY_DIR / f'x_{scenario}_{label}.npy'
        p_x_file = HISTORY_DIR / f'p_x_{scenario}_{label}.npy'
        
        if not x_file.exists() or not p_x_file.exists():
            print(f"    [WARN] History files not found for {label}")
            return None
        
        # Load arrays: shape (nstates, N+1, timesteps)
        # States: [x, y, psi, v]
        x = np.load(x_file)
        p_x = np.load(p_x_file)
        
        # Extract actual and reference trajectories
        # x[:, 0, :] = first prediction at each timestep (actual trajectory)
        # p_x[:, 1, :] = reference path (skip index 0 which is current state)
        data = {
            'x_actual': x[0, 0, :],
            'y_actual': x[1, 0, :],
            'psi_actual': x[2, 0, :],
            'v_actual': x[3, 0, :],
            'x_ref': p_x[0, 1, :],
            'y_ref': p_x[1, 1, :],
            'timesteps': x.shape[2]
        }
        
        print(f"    [OK] Loaded {data['timesteps']} timesteps")
        return data
        
    except Exception as e:
        print(f"    [FAIL] Error loading data: {e}")
        return None

def plot_figure_9a(trajectories):
    """Create Figure 9(a): Spatial trajectory plot."""
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    # Plot reference path (from baseline)
    if 'baseline' in trajectories and trajectories['baseline'] is not None:
        ref_data = trajectories['baseline']
        ax.plot(
            ref_data['x_ref'], ref_data['y_ref'],
            color='#95a5a6',  # Gray
            linewidth=3.0,
            linestyle='-',
            label='Reference Path',
            alpha=0.6,
            zorder=1
        )
    
    # Plot each disturbance trajectory
    for dist in DISTURBANCES:
        label = dist['label']
        if label not in trajectories or trajectories[label] is None:
            continue
            
        data = trajectories[label]
        ax.plot(
            data['x_actual'], data['y_actual'],
            color=dist['color'],
            linewidth=dist['linewidth'],
            linestyle=dist['linestyle'],
            label=dist['name'],
            alpha=0.9,
            zorder=2
        )
    
    # Formatting
    ax.set_xlabel('X Position (m)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Y Position (m)', fontsize=14, fontweight='bold')
    ax.set_title(
        'Figure 9(a): Spatial Tracking Performance\nRoundabout Blue Scenario',
        fontsize=16,
        fontweight='bold',
        pad=20
    )
    ax.legend(
        loc='upper right',
        fontsize=12,
        framealpha=0.95,
        edgecolor='black',
        fancybox=True
    )
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_aspect('equal', adjustable='box')
    
    # Add scenario info
    info_text = (
        f"Scenario: Roundabout (Blue)\n"
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    )
    ax.text(
        0.02, 0.02, info_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment='bottom',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
    )
    
    plt.tight_layout()
    return fig

def main():
    """Main execution."""
    print("=" * 100)
    print("GENERATE FIGURE 9(a): ROUNDABOUT_B SPATIAL TRAJECTORIES (REAL DATA)")
    print("=" * 100)
    print(f"Scenario: {SCENARIO_SHORT}")
    print(f"Disturbances: {len(DISTURBANCES)}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)
    
    # Step 1: Run simulations
    print("\nRUNNING SIMULATIONS:")
    for i, dist in enumerate(DISTURBANCES, 1):
        print(f"\n[{i}/{len(DISTURBANCES)}] {dist['name']}")
        success = run_simulation(SCENARIO, dist['label'], dist['args'])
        dist['success'] = success
    
    # Step 2: Load trajectory data
    print("\n\nLOADING TRAJECTORY DATA:")
    trajectories = {}
    for dist in DISTURBANCES:
        print(f"\n  Loading: {dist['label']}")
        if dist['success']:
            data = load_trajectory_data(SCENARIO, dist['label'])
            trajectories[dist['label']] = data
        else:
            trajectories[dist['label']] = None
    
    # Check if we have any valid trajectories
    valid_trajectories = sum(1 for v in trajectories.values() if v is not None)
    if valid_trajectories == 0:
        print("\n[FAIL] No valid trajectories available. Cannot generate figure.")
        return 1
    
    print(f"\n[OK] Loaded {valid_trajectories}/{len(DISTURBANCES)} trajectories")
    
    # Step 3: Generate figure
    print("\n\nGENERATING FIGURE:")
    fig = plot_figure_9a(trajectories)
    
    # Save in both formats
    png_file = OUTPUT_DIR / 'figure_9a_roundabout_b.png'
    pdf_file = OUTPUT_DIR / 'figure_9a_roundabout_b.pdf'
    
    fig.savefig(png_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  [OK] Saved PNG: {png_file}")
    
    fig.savefig(pdf_file, bbox_inches='tight', facecolor='white')
    print(f"  [OK] Saved PDF: {pdf_file}")
    
    plt.close(fig)
    
    # Summary
    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)
    print(f"[OK] Generated Figure 9(a) with REAL trajectory data")
    print(f"[OK] Valid trajectories: {valid_trajectories}/{len(DISTURBANCES)}")
    print(f"\nOUTPUT DIRECTORY:")
    print(f"   {OUTPUT_DIR}")
    print(f"\nFILES:")
    print(f"   • figure_9a_roundabout_b.png (300 DPI)")
    print(f"   • figure_9a_roundabout_b.pdf (vector)")
    print("=" * 100)
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
