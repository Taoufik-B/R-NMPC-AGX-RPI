#!/usr/bin/env python3
"""
Generate Figure: Disturbance Attenuation Bar Chart

Shows relative RMSE degradation under disturbances compared to baseline.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime


def load_latest_results(exp_name, results_dir):
    """Load the most recent experiment results."""
    exp_dir = results_dir / exp_name
    result_files = sorted(exp_dir.glob('*_results_simulation_*.csv'))
    if not result_files:
        return None
    return pd.read_csv(result_files[-1])


def generate_attenuation_figure(results_dir, output_dir):
    """Generate disturbance attenuation comparison figure."""
    print("\n" + "="*80)
    print("GENERATING DISTURBANCE ATTENUATION FIGURE")
    print("="*80)
    
    # Load data
    experiments = {
        'Curvature\nε=0.02m⁻¹': ('experiment_1a', 'epsilon_kappa', 0.02),
        'Model\nδ=10%': ('experiment_1b', 'model_error', 10.0),
        'Sensor\nσ=0.10m': ('experiment_1c', 'sensor_noise', 0.10)
    }
    
    baseline_rmse = []
    disturbed_rmse = []
    labels = []
    
    for label, (exp_name, dist_col, dist_value) in experiments.items():
        df = load_latest_results(exp_name, results_dir)
        if df is None:
            continue
        
        # Get baseline and disturbed RMSE
        baseline = df[df[dist_col] == 0]['cte_mean'].mean()
        disturbed = df[df[dist_col] == dist_value]['cte_mean'].mean()
        
        baseline_rmse.append(baseline)
        disturbed_rmse.append(disturbed)
        labels.append(label)
        
        degradation_pct = ((disturbed - baseline) / baseline) * 100
        print(f"{label:20s}: Baseline={baseline:.3f}m, Disturbed={disturbed:.3f}m, "
              f"Degradation={degradation_pct:+.1f}%")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(labels))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, baseline_rmse, width, label='Baseline', 
                   color='#2ecc71', alpha=0.8, edgecolor='black', linewidth=1.2)
    bars2 = ax.bar(x + width/2, disturbed_rmse, width, label='Disturbed',
                   color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1.2)
    
    # Add degradation percentages on top
    for i, (baseline, disturbed) in enumerate(zip(baseline_rmse, disturbed_rmse)):
        degradation_pct = ((disturbed - baseline) / baseline) * 100
        y_pos = max(baseline, disturbed) + 0.02
        color = '#e74c3c' if degradation_pct > 0 else '#2ecc71'
        ax.text(x[i], y_pos, f'{degradation_pct:+.1f}%', 
                ha='center', va='bottom', fontsize=11, fontweight='bold', color=color)
    
    # Customize plot
    ax.set_xlabel('Disturbance Type', fontsize=13, fontweight='bold')
    ax.set_ylabel('RMSE (m)', fontsize=13, fontweight='bold')
    ax.set_title('Tracking Performance Under Disturbances', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, max(max(baseline_rmse), max(disturbed_rmse)) * 1.15)
    
    # Add horizontal line at baseline average
    avg_baseline = np.mean(baseline_rmse)
    ax.axhline(y=avg_baseline, color='gray', linestyle='--', linewidth=1, alpha=0.5, 
               label=f'Avg Baseline: {avg_baseline:.3f}m')
    
    plt.tight_layout()
    
    # Save figure
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # High-res PNG
    png_file = output_dir / f'figure_disturbance_attenuation_{timestamp}.png'
    plt.savefig(png_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"[OK] Saved PNG: {png_file}")
    
    # Vector PDF
    pdf_file = output_dir / f'figure_disturbance_attenuation_{timestamp}.pdf'
    plt.savefig(pdf_file, format='pdf', bbox_inches='tight')
    print(f"[OK] Saved PDF: {pdf_file}")
    
    plt.close()
    
    # Print summary
    print("\n" + "="*80)
    print("ATTENUATION SUMMARY")
    print("="*80)
    for i, label in enumerate(labels):
        degradation_pct = ((disturbed_rmse[i] - baseline_rmse[i]) / baseline_rmse[i]) * 100
        if abs(degradation_pct) < 2:
            assessment = "EXCELLENT - Near-zero degradation"
        elif abs(degradation_pct) < 5:
            assessment = "GOOD - Minimal degradation"
        elif degradation_pct < 0:
            assessment = "CAUTIOUS ISS - Performance improvement"
        else:
            assessment = "MODERATE - Bounded degradation"
        
        print(f"{label:20s}: {degradation_pct:+6.2f}% ({assessment})")
    
    print("="*80)


def main():
    """Main execution."""
    base_dir = Path(__file__).parent.parent
    results_dir = base_dir / 'results' / 'iss_experiments'
    output_dir = results_dir / 'figures'
    output_dir.mkdir(exist_ok=True)
    
    print(f"Results directory: {results_dir}")
    print(f"Output directory: {output_dir}")
    
    generate_attenuation_figure(results_dir, output_dir)
    
    print("\n[OK] Disturbance attenuation figure generated successfully!")


if __name__ == '__main__':
    main()
