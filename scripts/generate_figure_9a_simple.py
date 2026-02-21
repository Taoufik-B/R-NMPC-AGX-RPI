#!/usr/bin/env python3
"""
Generate Figure 9(a) for roundabout_b using existing + new baseline data.
Simple approach: Run baseline fresh, use existing curv_00_baseline for comparison.
"""

import subprocess
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
HISTORY_DIR = PROJECT_ROOT / 'data' / 'histories'
OUTPUT_DIR = PROJECT_ROOT / 'results' / 'iss_experiments' / 'figure_9a_roundabout_b'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Scenario
SCENARIO = 'sc_carla_town_03_roundabout_b#010_10'

def run_baseline():
    """Run baseline simulation to generate fresh history."""
    print("\nRunning baseline simulation...")
    print(f"   Scenario: {SCENARIO}")
    
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / 'main_nmpc.py'),
        '--config', 'sc_carla_town_03#.yaml',
        '--scenario', SCENARIO,
        '--mode', 'simulation'
    ]
    
    try:
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=120
        )
        
        if result.returncode == 0:
            print(f"   [OK] Baseline completed successfully")
            return True
        else:
            print(f"   [FAIL] Baseline failed (return code {result.returncode})")
            if result.stderr:
                print(f"   Error: {result.stderr[:200]}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"   [FAIL] Baseline timeout (>120s)")
        return False
    except Exception as e:
        print(f"   [FAIL] Exception: {e}")
        return False

def load_trajectory(filename):
    """Load trajectory from history file."""
    try:
        x_file = HISTORY_DIR / filename
        p_x_file = HISTORY_DIR / filename.replace('x_', 'p_x_')
        
        if not x_file.exists():
            print(f"   [WARN] File not found: {filename}")
            return None
        if not p_x_file.exists():
            print(f"   [WARN] Reference file not found: {filename.replace('x_', 'p_x_')}")
            return None
        
        # Load arrays: shape (nstates, N+1, timesteps)
        x = np.load(x_file)
        p_x = np.load(p_x_file)
        
        # Extract trajectories
        data = {
            'x': x[0, 0, :],  # Actual x positions
            'y': x[1, 0, :],  # Actual y positions
            'x_ref': p_x[0, 1, :],  # Reference x
            'y_ref': p_x[1, 1, :],  # Reference y
            'timesteps': x.shape[2]
        }
        
        print(f"   [OK] Loaded {data['timesteps']} timesteps from {filename}")
        return data
        
    except Exception as e:
        print(f"   [FAIL] Error loading {filename}: {e}")
        return None

def plot_figure_9a(trajectories):
    """Create Figure 9(a): Spatial trajectory comparison."""
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    # Plot reference path (from baseline)
    if 'baseline' in trajectories and trajectories['baseline'] is not None:
        ref = trajectories['baseline']
        ax.plot(
            ref['x_ref'], ref['y_ref'],
            color='#95a5a6',  # Gray
            linewidth=3.5,
            linestyle='-',
            label='Reference Path',
            alpha=0.6,
            zorder=1
        )
    
    # Plot trajectories
    configs = [
        ('baseline', 'Baseline (Fresh Run)', '#2ecc71', '-', 2.5),
        ('curv_baseline', 'Baseline (Curvature Study)', '#3498db', '--', 2.0),
    ]
    
    for key, label, color, linestyle, linewidth in configs:
        if key in trajectories and trajectories[key] is not None:
            data = trajectories[key]
            ax.plot(
                data['x'], data['y'],
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
                label=label,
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
    
    # Add info
    info_text = (
        f"Scenario: Roundabout Blue\n"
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
    print(" " * 30 + "GENERATE FIGURE 9(a): ROUNDABOUT_B")
    print("=" * 100)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)
    
    trajectories = {}
    
    # Step 1: Run fresh baseline
    if run_baseline():
        # Load the fresh baseline (should be without label)
        baseline_data = load_trajectory(f'x_{SCENARIO}.npy')
        if baseline_data:
            trajectories['baseline'] = baseline_data
    
    # Step 2: Load existing curvature study baseline
    print("\nLoading existing baseline from curvature study...")
    curv_baseline = load_trajectory(f'x_{SCENARIO}_curv_00_baseline.npy')
    if curv_baseline:
        trajectories['curv_baseline'] = curv_baseline
    
    # Check if we have any data
    if not trajectories:
        print("\n[FAIL] No trajectory data available. Cannot generate figure.")
        return 1
    
    print(f"\n[OK] Loaded {len(trajectories)} trajectories")
    
    # Step 3: Generate figure
    print("\nGenerating Figure 9(a)...")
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
    print(" " * 40 + "SUMMARY")
    print("=" * 100)
    print(f"[OK] Generated Figure 9(a) with REAL trajectory data")
    print(f"[OK] Trajectories plotted: {len(trajectories)}")
    print(f"\nOUTPUT:")
    print(f"   {OUTPUT_DIR}/")
    print(f"   • figure_9a_roundabout_b.png (300 DPI)")
    print(f"   • figure_9a_roundabout_b.pdf (vector)")
    print("=" * 100)
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
