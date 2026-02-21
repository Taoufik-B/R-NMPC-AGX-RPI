"""
Generate Combined Figure 8: Tracking Performance Under Disturbances
Creates a 3-panel figure showing RMSE vs disturbance magnitude for:
- (a) Curvature error
- (b) Model mismatch
- (c) Sensor noise

Publication-ready figure at 300 DPI.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Configure matplotlib for publication quality
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.titlesize'] = 14

def load_experiment_data(experiment_name, file_pattern):
    """Load ISS experiment results."""
    results_dir = Path('results/iss_experiments') / experiment_name
    
    if not results_dir.exists():
        print(f"[FAIL] ERROR: Results directory not found: {results_dir}")
        return None
    
    # Find the results CSV file with the specific pattern
    csv_files = list(results_dir.glob(file_pattern))
    if not csv_files:
        print(f"[FAIL] ERROR: No results CSV found matching '{file_pattern}' in {results_dir}")
        return None
    
    # Use the most recent file
    csv_file = sorted(csv_files)[-1]
    print(f"   Loading: {csv_file.name}")
    
    df = pd.read_csv(csv_file)
    return df

def compute_iss_statistics(df, disturbance_col, rmse_col='cte_mean'):
    """Compute mean and std of RMSE for each disturbance level."""
    stats = df.groupby(disturbance_col)[rmse_col].agg(['mean', 'std', 'count']).reset_index()
    return stats

def plot_panel(ax, stats, disturbance_col, xlabel, title, panel_label):
    """Plot a single panel of the combined figure."""
    
    x = stats[disturbance_col].values
    y_mean = stats['mean'].values
    y_std = stats['std'].values
    n = stats['count'].values
    
    # Standard error for error bars
    y_err = y_std / np.sqrt(n)
    
    # Main line plot with error bars
    ax.errorbar(x, y_mean, yerr=y_err, 
                marker='o', markersize=6, linewidth=2, 
                capsize=4, capthick=1.5,
                color='#2E86AB', ecolor='#A23B72',
                label='Mean RMSE ± SE')
    
    # Shaded region for ±1 std
    ax.fill_between(x, y_mean - y_std, y_mean + y_std, 
                     alpha=0.2, color='#2E86AB', label='±1 SD')
    
    # Grid
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    
    # Labels
    ax.set_xlabel(xlabel, fontweight='bold')
    ax.set_ylabel('Lateral RMSE (m)', fontweight='bold')
    ax.set_title(title, fontweight='bold', pad=10)
    
    # Panel label (a), (b), (c)
    ax.text(0.02, 0.98, panel_label, 
            transform=ax.transAxes, fontsize=14, fontweight='bold',
            verticalalignment='top', 
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Legend
    ax.legend(loc='best', framealpha=0.9)
    
    # Set y-axis to start at 0
    ylim = ax.get_ylim()
    ax.set_ylim(0, ylim[1])

def create_combined_figure():
    """Create the combined Figure 8 with all three panels."""
    
    print()
    print('='*80)
    print(' '*20 + 'GENERATING COMBINED FIGURE 8')
    print('='*80)
    print()
    
    # Load data for all three experiments
    print("Loading experiment data...")
    print()
    
    print("  [1/3] Experiment 1a: Curvature Error")
    df_curvature = load_experiment_data('experiment_1a', 'curvature_error_results_*.csv')
    
    print("  [2/3] Experiment 1b: Model Mismatch")
    df_model = load_experiment_data('experiment_1b', 'model_mismatch_results_*.csv')
    
    print("  [3/3] Experiment 1c: Sensor Noise")
    df_sensor = load_experiment_data('experiment_1c', 'sensor_noise_results_*.csv')
    
    if df_curvature is None or df_model is None or df_sensor is None:
        print("\n[FAIL] ERROR: Could not load all experiment data")
        return False
    
    print()
    print("[OK] All data loaded successfully")
    print()
    
    # Compute statistics
    print("Computing statistics...")
    stats_curvature = compute_iss_statistics(df_curvature, 'epsilon_kappa')
    stats_model = compute_iss_statistics(df_model, 'model_error')
    stats_sensor = compute_iss_statistics(df_sensor, 'sensor_noise')
    
    print(f"   Curvature: {len(stats_curvature)} disturbance levels")
    print(f"   Model: {len(stats_model)} disturbance levels")
    print(f"   Sensor: {len(stats_sensor)} disturbance levels")
    print()
    
    # Create figure with 3 panels
    print("Creating combined figure...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle('Figure 8: Tracking Performance Under Systematic Disturbances', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    # Panel (a): Curvature Error
    plot_panel(axes[0], stats_curvature, 'epsilon_kappa',
               'Curvature Error ε_κ (m⁻¹)',
               'Curvature Uncertainty',
               '(a)')
    
    # Panel (b): Model Mismatch
    plot_panel(axes[1], stats_model, 'model_error',
               'Model Error δ (%)',
               'Model Mismatch',
               '(b)')
    
    # Panel (c): Sensor Noise
    plot_panel(axes[2], stats_sensor, 'sensor_noise',
               'Sensor Noise σ (m)',
               'Measurement Noise',
               '(c)')
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    
    # Save figure
    output_dir = Path('results/iss_experiments/combined_figures')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / 'figure_8_combined.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   Saved: {output_file}")
    
    # Also save as PDF for publication
    output_file_pdf = output_dir / 'figure_8_combined.pdf'
    plt.savefig(output_file_pdf, bbox_inches='tight', facecolor='white')
    print(f"   Saved: {output_file_pdf}")
    
    plt.close()
    
    print()
    print('='*80)
    print(' '*25 + '[OK] FIGURE GENERATION COMPLETE')
    print('='*80)
    print()
    
    # Print summary statistics
    print("KEY OBSERVATIONS:")
    print()
    
    # Curvature - check for negative ISS gain
    if len(stats_curvature) >= 2:
        rmse_baseline = stats_curvature.iloc[0]['mean']
        rmse_max = stats_curvature['mean'].max()
        if stats_curvature.iloc[-1]['mean'] < rmse_baseline:
            print("  (a) Curvature Error:")
            print(f"      • NEGATIVE ISS GAIN observed!")
            print(f"      • RMSE decreases from {rmse_baseline:.4f}m to {stats_curvature.iloc[-1]['mean']:.4f}m")
            print(f"      • Performance IMPROVES under disturbance (cautious ISS)")
        else:
            print(f"  (a) Curvature Error: RMSE range {stats_curvature['mean'].min():.4f}m - {rmse_max:.4f}m")
    
    print()
    
    # Model mismatch - check for robustness
    if len(stats_model) >= 2:
        rmse_baseline = stats_model.iloc[0]['mean']
        rmse_100pct = stats_model[stats_model['model_error'] == 100.0]['mean'].values
        if len(rmse_100pct) > 0:
            degradation = ((rmse_100pct[0] - rmse_baseline) / rmse_baseline) * 100
            print("  (b) Model Mismatch:")
            print(f"      • RMSE at 100% error: {rmse_100pct[0]:.4f}m")
            print(f"      • Degradation: {degradation:.1f}%")
            if degradation < 10:
                print(f"      • EXTREME ROBUSTNESS: <10% degradation at 100% error!")
        rmse_max = stats_model['mean'].max()
        print(f"      • RMSE range: {stats_model['mean'].min():.4f}m - {rmse_max:.4f}m")
    
    print()
    
    # Sensor noise - check for immunity
    if len(stats_sensor) >= 2:
        rmse_baseline = stats_sensor.iloc[0]['mean']
        rmse_max = stats_sensor['mean'].max()
        slope = (stats_sensor.iloc[-1]['mean'] - rmse_baseline) / (stats_sensor.iloc[-1]['sensor_noise'] - stats_sensor.iloc[0]['sensor_noise'])
        print("  (c) Sensor Noise:")
        print(f"      • RMSE range: {stats_sensor['mean'].min():.4f}m - {rmse_max:.4f}m")
        print(f"      • Slope: {slope:.4f} m/m (RMSE per unit noise)")
        if abs(slope) < 0.1:
            print(f"      • NOISE IMMUNITY: Near-zero sensitivity (ISS gain ≈ 0)")
    
    print()
    print("="*80)
    print()
    
    # Print file locations
    print("OUTPUT FILES:")
    print(f"   PNG (300 DPI): {output_file}")
    print(f"   PDF (vector):  {output_file_pdf}")
    print()
    print("[OK] Ready for publication!")
    print()
    
    return True

if __name__ == '__main__':
    success = create_combined_figure()
    sys.exit(0 if success else 1)
