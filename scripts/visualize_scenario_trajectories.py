"""
Visualize Spatial Trajectories and Curvature Profiles for Manuscript Introduction

Creates a publication-ready figure showing:
- Top row: Spatial trajectories (X-Y plane) for 3 scenarios
- Bottom row: Curvature profiles along path distance

Scenarios: straight_0, intersection_g, roundabout_r
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from pathlib import Path
from scipy.ndimage import uniform_filter1d


def load_map_data(scenario_short):
    """Load reference trajectory from map file"""
    map_file = Path(f'maps/carla_town03_{scenario_short}.npy')
    if not map_file.exists():
        raise FileNotFoundError(f"Map file not found: {map_file}")
    return np.load(map_file)


def compute_curvature(waypoints, smooth_window=5):
    """
    Compute curvature using finite differences with smoothing
    κ = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
    
    Applies moving average to reduce numerical noise
    """
    x = waypoints[:, 0]
    y = waypoints[:, 1]
    
    # Smooth coordinates to reduce numerical noise
    if smooth_window > 1:
        from scipy.ndimage import uniform_filter1d
        x = uniform_filter1d(x, size=smooth_window, mode='nearest')
        y = uniform_filter1d(y, size=smooth_window, mode='nearest')
    
    # First derivatives (forward differences)
    dx = np.gradient(x)
    dy = np.gradient(y)
    
    # Second derivatives
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    
    # Curvature formula
    numerator = np.abs(dx * ddy - dy * ddx)
    denominator = (dx**2 + dy**2)**(3/2)
    
    # Avoid division by zero
    denominator = np.where(denominator < 1e-10, 1e-10, denominator)
    curvature = numerator / denominator
    
    # Cap maximum curvature to physically reasonable values
    # Max curvature ~1.0 m⁻¹ for tight turns (10m radius)
    curvature = np.clip(curvature, 0, 1.0)
    
    return curvature


def compute_path_distance(waypoints):
    """Compute cumulative distance along path"""
    dx = np.diff(waypoints[:, 0])
    dy = np.diff(waypoints[:, 1])
    segment_lengths = np.sqrt(dx**2 + dy**2)
    distance = np.concatenate([[0], np.cumsum(segment_lengths)])
    return distance


def create_trajectory_visualization():
    """Create comprehensive trajectory and curvature visualization"""
    
    # Scenarios to visualize
    scenarios = [
        ('straight_0', 'Straight Road', 'Minimal Curvature'),
        ('intersection_g', 'Gentle Intersection', 'Moderate Curvature'),
        ('roundabout_r', 'Regular Roundabout', 'High Curvature')
    ]
    
    # Load data
    print("\n" + "="*80)
    print("LOADING TRAJECTORY DATA")
    print("="*80)
    
    data = []
    for scenario_short, label, description in scenarios:
        waypoints = load_map_data(scenario_short)
        curvature = compute_curvature(waypoints)
        distance = compute_path_distance(waypoints)
        
        print(f"\n{label}:")
        print(f"  Waypoints: {len(waypoints)}")
        print(f"  Path length: {distance[-1]:.2f} m")
        print(f"  Curvature range: [{curvature.min():.4f}, {curvature.max():.4f}] m⁻¹")
        print(f"  Mean curvature: {curvature.mean():.4f} m⁻¹")
        
        data.append({
            'scenario': scenario_short,
            'label': label,
            'description': description,
            'waypoints': waypoints,
            'curvature': curvature,
            'distance': distance
        })
    
    print("\n" + "="*80)
    print("CREATING FIGURE")
    print("="*80)
    
    # Create figure with 2x3 layout
    fig = plt.figure(figsize=(10, 6.5))
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.30,
                          left=0.08, right=0.98, top=0.85, bottom=0.08)
    
    # Color scheme
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, Orange, Green
    
    # Top row: Spatial trajectories
    for idx, d in enumerate(data):
        ax = fig.add_subplot(gs[0, idx])
        
        x = d['waypoints'][:, 0]
        y = d['waypoints'][:, 1]
        
        # Plot trajectory
        ax.plot(x, y, '-', color=colors[idx], linewidth=2.5, alpha=0.8)
        
        # Mark start with circle
        ax.plot(x[0], y[0], 'o', color=colors[idx], markersize=10, 
                markeredgecolor='white', markeredgewidth=2, label='Start', zorder=5)
        
        # Mark end with square
        ax.plot(x[-1], y[-1], 's', color=colors[idx], markersize=10,
                markeredgecolor='white', markeredgewidth=2, label='End', zorder=5)
        
        # Add direction arrow at midpoint
        mid_idx = len(x) // 2
        arrow_dx = x[mid_idx+5] - x[mid_idx]
        arrow_dy = y[mid_idx+5] - y[mid_idx]
        arrow_length = np.sqrt(arrow_dx**2 + arrow_dy**2)
        if arrow_length > 0:
            arrow = FancyArrowPatch(
                (x[mid_idx], y[mid_idx]),
                (x[mid_idx] + arrow_dx, y[mid_idx] + arrow_dy),
                arrowstyle='->', mutation_scale=20, linewidth=2,
                color=colors[idx], alpha=0.7, zorder=4
            )
            ax.add_patch(arrow)
        
        # Formatting
        ax.set_xlabel('X Position (m)', fontsize=9)
        ax.set_ylabel('Y Position (m)', fontsize=9)
        ax.set_title(f'({chr(97+idx)}) {d["label"]}', fontsize=10, fontweight='bold', 
                    loc='left', pad=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # Use equal aspect ratio but allow axis to adjust bounds
        ax.set_aspect('equal', adjustable='datalim')
        
        # Set reasonable axis limits with padding
        x_range = x.max() - x.min()
        y_range = y.max() - y.min()
        max_range = max(x_range, y_range)
        
        x_center = (x.max() + x.min()) / 2
        y_center = (y.max() + y.min()) / 2
        
        padding = 0.15  # 15% padding
        half_range = max_range * (1 + padding) / 2
        
        ax.set_xlim(x_center - half_range, x_center + half_range)
        ax.set_ylim(y_center - half_range, y_center + half_range)
        
        ax.tick_params(labelsize=8)
        
        # Add legend only to first panel
        if idx == 0:
            ax.legend(loc='best', fontsize=8, framealpha=0.9)
    
    # Bottom row: Curvature profiles
    for idx, d in enumerate(data):
        ax = fig.add_subplot(gs[1, idx])
        
        # Plot curvature
        ax.plot(d['distance'], d['curvature'], '-', color=colors[idx], 
                linewidth=2, alpha=0.8)
        ax.fill_between(d['distance'], 0, d['curvature'], 
                        color=colors[idx], alpha=0.2)
        
        # Add mean curvature line
        mean_curv = d['curvature'].mean()
        ax.axhline(mean_curv, color=colors[idx], linestyle='--', 
                  linewidth=1.5, alpha=0.6, label=f'Mean: {mean_curv:.4f} m⁻¹')
        
        # Formatting
        ax.set_xlabel('Path Distance (m)', fontsize=9)
        ax.set_ylabel('Curvature κ (m⁻¹)', fontsize=9)
        ax.set_title(f'({chr(100+idx)}) {d["description"]}', fontsize=10, 
                    fontweight='bold', loc='left', pad=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(labelsize=8)
        ax.legend(loc='best', fontsize=8, framealpha=0.9)
        
        # Set reasonable y-axis limits
        max_curv = d['curvature'].max()
        ax.set_ylim(-0.002, max_curv * 1.1)
    
    # Overall title with more space
    fig.suptitle('Reference Trajectory Characteristics for NMPC Path Tracking Study',
                fontsize=12, fontweight='bold', y=0.96)
    
    # Save figure
    output_dir = Path('results/trajectory_visualization')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # High-resolution PDF for manuscript
    output_file = output_dir / 'scenario_trajectories_and_curvature.pdf'
    plt.savefig(output_file, dpi=600, bbox_inches='tight')
    print(f"\n[OK] Saved PDF: {output_file}")
    
    # PNG for quick preview
    output_png = output_dir / 'scenario_trajectories_and_curvature.png'
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    print(f"[OK] Saved PNG: {output_png}")
    
    plt.close()
    
    # Generate statistics summary
    print("\n" + "="*80)
    print("TRAJECTORY STATISTICS SUMMARY")
    print("="*80)
    
    summary_file = output_dir / 'trajectory_statistics.txt'
    with open(summary_file, 'w') as f:
        f.write("Trajectory Statistics Summary\n")
        f.write("=" * 80 + "\n\n")
        
        for d in data:
            f.write(f"{d['label']} ({d['scenario']})\n")
            f.write("-" * 40 + "\n")
            f.write(f"  Path length: {d['distance'][-1]:.2f} m\n")
            f.write(f"  Waypoints: {len(d['waypoints'])}\n")
            f.write(f"  Curvature statistics:\n")
            f.write(f"    Mean: {d['curvature'].mean():.6f} m⁻¹\n")
            f.write(f"    Std: {d['curvature'].std():.6f} m⁻¹\n")
            f.write(f"    Min: {d['curvature'].min():.6f} m⁻¹\n")
            f.write(f"    Max: {d['curvature'].max():.6f} m⁻¹\n")
            f.write(f"    Median: {np.median(d['curvature']):.6f} m⁻¹\n")
            f.write(f"    90th percentile: {np.percentile(d['curvature'], 90):.6f} m⁻¹\n")
            
            # Lateral acceleration at target velocity (10 m/s)
            v_target = 10.0  # m/s
            a_lat_max = d['curvature'].max() * v_target**2
            a_lat_mean = d['curvature'].mean() * v_target**2
            f.write(f"  Lateral acceleration at v={v_target} m/s:\n")
            f.write(f"    Mean: {a_lat_mean:.3f} m/s²\n")
            f.write(f"    Max: {a_lat_max:.3f} m/s²\n")
            
            f.write("\n")
    
    print(f"\n[OK] Saved statistics: {summary_file}")
    
    print("\n" + "="*80)
    print("[OK] VISUALIZATION COMPLETE")
    print("="*80)
    print()
    print("Generated files:")
    print(f"  1. {output_file.name} (600 DPI PDF for manuscript)")
    print(f"  2. {output_png.name} (300 DPI PNG for preview)")
    print(f"  3. {summary_file.name} (statistical summary)")
    print()
    print("Figure structure:")
    print("  • Top row (a-c): Spatial trajectories in X-Y plane")
    print("  • Bottom row (d-f): Curvature profiles along path distance")
    print("  • Shows progression: minimal → moderate → high curvature")
    print()


if __name__ == '__main__':
    create_trajectory_visualization()
