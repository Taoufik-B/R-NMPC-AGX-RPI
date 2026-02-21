#!/usr/bin/env python3
"""
Quick Analysis Script for ISS Experiment 2 Results

Usage:
    python scripts/analyze_experiment2_results.py
    python scripts/analyze_experiment2_results.py --export-latex
    python scripts/analyze_experiment2_results.py --plot
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse


def load_results():
    """Load the latest Experiment 2 results"""
    results_dir = Path('results/iss_experiments/experiment_2')
    
    # Find latest margin results file
    margin_files = sorted(results_dir.glob('margin_results_simulation_*.csv'))
    if not margin_files:
        raise FileNotFoundError("No margin results found!")
    
    latest_file = margin_files[-1]
    print(f"Loading: {latest_file}")
    
    return pd.read_csv(latest_file)


def print_summary(df):
    """Print formatted summary statistics"""
    print()
    print('=' * 90)
    print(' ' * 25 + 'ISS EXPERIMENT 2: MARGIN SUMMARY')
    print('=' * 90)
    print()
    
    # Overall statistics
    print('OVERALL STATISTICS:')
    print(f"   Total scenarios: {df['scenario'].nunique()}")
    print(f"   Disturbance types: {df['disturbance_type'].nunique()}")
    print(f"   Total tests: {len(df)}")
    print()
    
    # Per-disturbance summary
    print('MARGINS BY DISTURBANCE TYPE:')
    print('-' * 90)
    print(f"{'Disturbance':<15} {'Mean μ*':<15} {'Std μ*':<15} {'Min μ*':<15} {'Max μ*':<15}")
    print('-' * 90)
    
    for dist_type in ['curvature', 'model', 'sensor']:
        dist_df = df[df['disturbance_type'] == dist_type]
        if len(dist_df) > 0:
            mean_margin = dist_df['margin'].mean()
            std_margin = dist_df['margin'].std()
            min_margin = dist_df['margin'].min()
            max_margin = dist_df['margin'].max()
            
            # Format units
            if dist_type == 'curvature':
                unit = 'm⁻¹'
            elif dist_type == 'model':
                unit = '%'
            else:  # sensor
                unit = 'm'
            
            print(f"{dist_type.capitalize():<15} "
                  f"{mean_margin:>8.2f} {unit:<5} "
                  f"{std_margin:>8.2f} {unit:<5} "
                  f"{min_margin:>8.2f} {unit:<5} "
                  f"{max_margin:>8.2f} {unit:<5}")
    
    print('-' * 90)
    print()


def print_by_scenario(df):
    """Print margins organized by scenario"""
    print('MARGINS BY SCENARIO:')
    print('-' * 90)
    
    for scenario in df['scenario'].unique():
        scenario_df = df[df['scenario'] == scenario]
        curvature = scenario_df['avg_curvature'].iloc[0]
        
        print(f"\n{scenario:<20} (κ = {curvature:.2f} m⁻¹):")
        
        for dist_type in ['curvature', 'model', 'sensor']:
            margin_row = scenario_df[scenario_df['disturbance_type'] == dist_type]
            if len(margin_row) > 0:
                margin = margin_row['margin'].iloc[0]
                
                # Format with appropriate units
                if dist_type == 'curvature':
                    margin_str = f"{margin:.3f} m⁻¹"
                    status = "[OK]" if margin >= 0.49 else "[WARN]"
                elif dist_type == 'model':
                    margin_str = f"{margin:.1f}%"
                    status = "[OK]" if margin > 50 else ("[WARN]" if margin > 10 else "")
                else:  # sensor
                    margin_str = f"{margin:.3f} m"
                    status = "[OK]" if margin > 0.3 else ("[WARN]" if margin > 0.1 else "")
                
                print(f"  {status} {dist_type.capitalize():<12}: μ* = {margin_str:>15}")
    
    print()
    print('-' * 90)
    print()


def export_latex_table(df):
    """Generate LaTeX table for manuscript"""
    print()
    print('LATEX TABLE (Table 12):')
    print('=' * 90)
    print()
    print('\\begin{table}[htbp]')
    print('\\centering')
    print('\\caption{ISS Margin Summary: Maximum Tolerable Disturbance Levels}')
    print('\\label{tab:iss_margins}')
    print('\\begin{tabular}{lccc}')
    print('\\toprule')
    print('Disturbance Type & Mean $\\mu^*$ & Std. Dev. & Range \\\\')
    print('\\midrule')
    
    for dist_type in ['curvature', 'model', 'sensor']:
        dist_df = df[df['disturbance_type'] == dist_type]
        if len(dist_df) > 0:
            mean_margin = dist_df['margin'].mean()
            std_margin = dist_df['margin'].std()
            min_margin = dist_df['margin'].min()
            max_margin = dist_df['margin'].max()
            
            # Format for LaTeX
            if dist_type == 'curvature':
                label = 'Curvature Error ($\\epsilon_\\kappa$)'
                values = f'{mean_margin:.2f} $\\pm$ {std_margin:.2f} m$^{{-1}}$'
                range_str = f'[{min_margin:.2f}, {max_margin:.2f}]'
            elif dist_type == 'model':
                label = 'Model Mismatch ($\\delta$)'
                values = f'{mean_margin:.1f} $\\pm$ {std_margin:.1f}\\%'
                range_str = f'[{min_margin:.1f}, {max_margin:.1f}]'
            else:  # sensor
                label = 'Sensor Noise ($\\sigma$)'
                values = f'{mean_margin:.2f} $\\pm$ {std_margin:.2f} m'
                range_str = f'[{min_margin:.2f}, {max_margin:.2f}]'
            
            print(f'{label} & {values} & {range_str} \\\\')
    
    print('\\bottomrule')
    print('\\end{tabular}')
    print('\\end{table}')
    print()
    print('=' * 90)
    print()


def plot_detailed_analysis(df):
    """Create comprehensive analysis plots with 3 panels"""
    fig = plt.figure(figsize=(18, 6))
    
    # 1. Margin vs Curvature with DUAL Y-AXES (left)
    ax1 = plt.subplot(1, 3, 1)
    ax1_right = ax1.twinx()
    
    # Left axis: Curvature and Sensor
    for dist_type in ['curvature', 'sensor']:
        if dist_type in df['disturbance_type'].values:
            dist_df = df[df['disturbance_type'] == dist_type].sort_values('avg_curvature')
            ax1.plot(dist_df['avg_curvature'], dist_df['margin'], 
                    marker='o' if dist_type == 'curvature' else '^', 
                    label=f'{dist_type.capitalize()} (left)', linewidth=2.5, markersize=10)
    ax1.set_ylabel('ε_κ & σ Margins (m⁻¹, m)', color='black', fontsize=12, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='black', labelsize=11)
    ax1.set_ylim(0, 0.6)
    
    # Right axis: Model
    if 'model' in df['disturbance_type'].values:
        model_df = df[df['disturbance_type'] == 'model'].sort_values('avg_curvature')
        ax1_right.plot(model_df['avg_curvature'], model_df['margin'], 
                      marker='s', label='Model (right)', linewidth=2.5, markersize=10, color='#2ca02c')
    ax1_right.set_ylabel('δ Margin (%)', color='#2ca02c', fontsize=12, fontweight='bold')
    ax1_right.tick_params(axis='y', labelcolor='#2ca02c', labelsize=11)
    ax1_right.set_ylim(0, 120)
    
    ax1.set_xlabel('Path Curvature κ (m⁻¹)', fontsize=12, fontweight='bold')
    ax1.set_title('(a) Margin vs Path Curvature (Dual Axes)', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_right.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
    
    # 2. Margin distribution by disturbance - SEPARATE SCALES (middle)
    ax2 = plt.subplot(1, 3, 2)
    
    # Create normalized view (0-100% of max for each disturbance)
    normalized_data = []
    dist_types = ['curvature', 'model', 'sensor']
    for dt in dist_types:
        if dt in df['disturbance_type'].values:
            margins = df[df['disturbance_type'] == dt]['margin'].values
            max_val = margins.max() if margins.max() > 0 else 1.0
            normalized = (margins / max_val) * 100
            normalized_data.append(normalized)
        else:
            normalized_data.append([0])
    
    bp = ax2.boxplot(normalized_data, tick_labels=['Curvature\n(max=0.5 m⁻¹)', 'Model\n(max=100%)', 'Sensor\n(max=0.5 m)'],
                     patch_artist=True)
    
    # Color the boxes
    colors = ['#1f77b4', '#2ca02c', '#d62728']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.set_ylabel('Normalized Margin (% of max)', fontsize=12, fontweight='bold')
    ax2.set_title('(b) Margin Distribution (Normalized)', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_ylim(0, 110)
    ax2.tick_params(labelsize=10)
    
    # 3. Scenario comparison with DUAL Y-AXES (right)
    ax3 = plt.subplot(1, 3, 3)
    ax3_right = ax3.twinx()
    
    scenarios = df['scenario'].unique()
    x_pos = np.arange(len(scenarios))
    width = 0.28
    
    # Left axis: Curvature and Sensor (same scale)
    curv_margins = [df[(df['scenario'] == s) & 
                       (df['disturbance_type'] == 'curvature')]['margin'].iloc[0] 
                   for s in scenarios]
    sensor_margins = [df[(df['scenario'] == s) & 
                         (df['disturbance_type'] == 'sensor')]['margin'].iloc[0] 
                     for s in scenarios]
    
    ax3.bar(x_pos - width, curv_margins, width, label='Curvature (left)', 
            color='#1f77b4', alpha=0.8)
    ax3.bar(x_pos, sensor_margins, width, label='Sensor (left)', 
            color='#d62728', alpha=0.8)
    
    ax3.set_ylabel('ε_κ & σ Margins (m⁻¹, m)', fontsize=12, fontweight='bold')
    ax3.tick_params(axis='y', labelsize=11)
    ax3.set_ylim(0, 0.6)
    
    # Right axis: Model (different scale)
    model_margins = [df[(df['scenario'] == s) & 
                        (df['disturbance_type'] == 'model')]['margin'].iloc[0] 
                    for s in scenarios]
    
    ax3_right.bar(x_pos + width, model_margins, width, label='Model (right)', 
                  color='#2ca02c', alpha=0.8)
    ax3_right.set_ylabel('δ Margin (%)', color='#2ca02c', fontsize=12, fontweight='bold')
    ax3_right.tick_params(axis='y', labelcolor='#2ca02c', labelsize=11)
    ax3_right.set_ylim(0, 120)
    
    ax3.set_xlabel('Scenario', fontsize=12, fontweight='bold')
    ax3.set_title('(c) Margins by Scenario (Dual Axes)', fontsize=13, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(scenarios, rotation=45, ha='right', fontsize=10)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Combine legends
    lines3, labels3 = ax3.get_legend_handles_labels()
    lines4, labels4 = ax3_right.get_legend_handles_labels()
    ax3.legend(lines3 + lines4, labels3 + labels4, loc='upper left', fontsize=10)
    
    plt.tight_layout()
    
    # Save
    output_dir = Path('results/iss_experiments/experiment_2')
    output_file = output_dir / 'detailed_margin_analysis.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.savefig(output_file.with_suffix('.pdf'), bbox_inches='tight')
    
    print(f"Detailed analysis plots saved:")
    print(f"   {output_file}")
    print(f"   {output_file.with_suffix('.pdf')}")
    print()
    
    plt.close()


def identify_patterns(df):
    """Identify interesting patterns in the data"""
    print()
    print('PATTERN ANALYSIS:')
    print('=' * 90)
    print()
    
    # 1. Check for curvature dependency
    print('1. CURVATURE DEPENDENCY:')
    for dist_type in df['disturbance_type'].unique():
        dist_df = df[df['disturbance_type'] == dist_type]
        correlation = np.corrcoef(dist_df['avg_curvature'], dist_df['margin'])[0, 1]
        print(f"   {dist_type.capitalize():<12}: r = {correlation:>6.3f} ", end='')
        if abs(correlation) < 0.3:
            print("(weak)")
        elif abs(correlation) < 0.7:
            print("(moderate)")
        else:
            print("(strong)")
    print()
    
    # 2. Check for scenarios hitting limits
    print('2. SCENARIOS HITTING SEARCH LIMITS:')
    curv_max = df[df['disturbance_type'] == 'curvature']['margin'].max()
    model_max = df[df['disturbance_type'] == 'model']['margin'].max()
    sensor_max = df[df['disturbance_type'] == 'sensor']['margin'].max()
    
    if curv_max >= 0.49:
        count = len(df[(df['disturbance_type'] == 'curvature') & (df['margin'] >= 0.49)])
        print(f"   Curvature: {count}/{df['scenario'].nunique()} scenarios at upper limit (≥0.49 m⁻¹)")
        print(f"              → True margin likely HIGHER than 0.5 m⁻¹")
    
    if model_max >= 99:
        count = len(df[(df['disturbance_type'] == 'model') & (df['margin'] >= 99)])
        print(f"   Model: {count}/{df['scenario'].nunique()} scenarios at upper limit (≥99%)")
        print(f"          → Stress test shows tolerance >200%")
    
    if sensor_max >= 0.49:
        count = len(df[(df['disturbance_type'] == 'sensor') & (df['margin'] >= 0.49)])
        print(f"   Sensor: {count}/{df['scenario'].nunique()} scenarios at upper limit (≥0.49 m)")
    print()
    
    # 3. Check for failures
    print('3. LOW MARGIN SCENARIOS:')
    for dist_type in df['disturbance_type'].unique():
        dist_df = df[df['disturbance_type'] == dist_type]
        failures = dist_df[dist_df['margin'] < 1.0]
        if len(failures) > 0:
            print(f"   {dist_type.capitalize()}:")
            for _, row in failures.iterrows():
                print(f"      {row['scenario']:<20}: μ* = {row['margin']:.2f} (κ = {row['avg_curvature']:.2f} m⁻¹)")
    print()
    
    # 4. Best/worst scenarios
    print('4. BEST/WORST PERFORMING SCENARIOS:')
    for dist_type in df['disturbance_type'].unique():
        dist_df = df[df['disturbance_type'] == dist_type]
        best = dist_df.loc[dist_df['margin'].idxmax()]
        worst = dist_df.loc[dist_df['margin'].idxmin()]
        
        print(f"   {dist_type.capitalize()}:")
        print(f"      Best:  {best['scenario']:<20} μ* = {best['margin']:>8.2f}")
        print(f"      Worst: {worst['scenario']:<20} μ* = {worst['margin']:>8.2f}")
    print()
    
    print('=' * 90)
    print()


def main():
    parser = argparse.ArgumentParser(description='Analyze ISS Experiment 2 Results')
    parser.add_argument('--export-latex', action='store_true', 
                       help='Export LaTeX table')
    parser.add_argument('--plot', action='store_true',
                       help='Generate detailed analysis plots')
    parser.add_argument('--all', action='store_true',
                       help='Show all analysis (summary + patterns + plots + LaTeX)')
    
    args = parser.parse_args()
    
    # Load data
    df = load_results()
    
    # Always show summary
    print_summary(df)
    print_by_scenario(df)
    
    # Pattern analysis
    if args.all or not (args.export_latex or args.plot):
        identify_patterns(df)
    
    # Optional outputs
    if args.export_latex or args.all:
        export_latex_table(df)
    
    if args.plot or args.all:
        plot_detailed_analysis(df)
    
    print()
    print('[OK] Analysis complete!')
    print()


if __name__ == '__main__':
    main()
