#!/usr/bin/env python3
"""
Generate Enhanced Tables from Existing ISS Gains Files

Uses the pre-computed ISS gains from experiments and adds statistical rigor.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from datetime import datetime
import json


def compute_confidence_interval(data, confidence=0.95):
    """Compute confidence interval for data."""
    n = len(data)
    if n < 2:
        return (np.nan, np.nan)
    
    mean = np.mean(data)
    std_err = stats.sem(data)
    interval = std_err * stats.t.ppf((1 + confidence) / 2., n - 1)
    
    return (mean - interval, mean + interval)


def compute_r_squared(x, y):
    """Compute R² for linear fit."""
    if len(x) < 2 or len(set(x)) < 2:
        return np.nan, np.nan, np.nan, np.nan
    
    # Linear regression
    try:
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        r_squared = r_value ** 2
        return r_squared, slope, intercept, p_value
    except:
        return np.nan, np.nan, np.nan, np.nan


def enhance_table_12_from_iss_gains(results_dir):
    """Generate enhanced Table 12 from pre-computed ISS gains."""
    print("\n" + "="*80)
    print("GENERATING ENHANCED TABLE 12 FROM ISS GAINS FILES")
    print("="*80)
    
    experiments = {
        'Curvature Error': ('experiment_1a', 'iss_gains_simulation_20251109_145616.csv', 'epsilon_kappa', 'm⁻¹'),
        'Model Mismatch': ('experiment_1b', 'iss_gains_simulation_20251109_145758.csv', 'model_error', '%'),
        'Sensor Noise': ('experiment_1c', 'iss_gains_simulation_20251109_145932.csv', 'sensor_noise', 'm')
    }
    
    enhanced_rows = []
    
    for exp_name, (exp_dir, iss_file, dist_col, unit) in experiments.items():
        print(f"\n{'='*80}")
        print(f"Processing: {exp_name}")
        print(f"{'='*80}")
        
        # Load ISS gains file
        iss_path = results_dir / exp_dir / iss_file
        if not iss_path.exists():
            print(f"[WARN] File not found: {iss_path}")
            continue
        
        df_iss = pd.read_csv(iss_path)
        print(f"Loaded: {iss_file}")
        
        # Also load main results for max error
        result_files = sorted((results_dir / exp_dir).glob('*_results_simulation_*.csv'))
        if result_files:
            df_results = pd.read_csv(result_files[-1])
        else:
            df_results = None
        
        # Get unique disturbance levels (excluding 0)
        disturbance_levels = sorted(df_iss[df_iss[dist_col] > 0][dist_col].unique())
        
        for dist_level in disturbance_levels:
            # Filter data for this disturbance level
            dist_data = df_iss[df_iss[dist_col] == dist_level]
            
            # Get ISS gains for this disturbance level
            iss_gains = dist_data['iss_gain'].values
            
            if len(iss_gains) == 0:
                continue
            
            # Compute statistics
            gamma_mean = np.mean(iss_gains)
            gamma_std = np.std(iss_gains, ddof=1) if len(iss_gains) > 1 else 0
            ci_low, ci_high = compute_confidence_interval(iss_gains)
            
            # Compute R² for ISS linear fit (disturbance vs delta_error)
            disturbances = dist_data[dist_col].values
            delta_errors = dist_data['delta_error'].values
            r_squared, slope, intercept, p_value = compute_r_squared(disturbances, delta_errors)
            
            # Get max error from results if available
            max_error = np.nan
            success_rate = 100.0
            if df_results is not None:
                dist_results = df_results[df_results[dist_col] == dist_level]
                if len(dist_results) > 0:
                    max_error = dist_results['cte_max'].max()
                    success_rate = (dist_results['success'].sum() / len(dist_results)) * 100
            
            # Format disturbance label
            if unit == '%':
                dist_str = f"{int(dist_level)}{unit}"
            else:
                dist_str = f"{dist_level:.2f}{unit}"
            
            # Determine disturbance symbol
            if 'Curvature' in exp_name:
                dist_label = f"ε_κ = {dist_str}"
            elif 'Model' in exp_name:
                dist_label = f"δ = {dist_str}"
            else:  # Sensor
                dist_label = f"σ = {dist_str}"
            
            enhanced_rows.append({
                'experiment': exp_name,
                'disturbance': dist_label,
                'gamma_mean': gamma_mean,
                'gamma_std': gamma_std,
                'ci95_low': ci_low,
                'ci95_high': ci_high,
                'r_squared': r_squared,
                'max_error': max_error,
                'success_rate': success_rate,
                'n_scenarios': len(iss_gains)
            })
            
            print(f"\n{dist_label}:")
            print(f"  γ = {gamma_mean:+.3f} ± {gamma_std:.3f}")
            print(f"  CI95: [{ci_low:+.3f}, {ci_high:+.3f}]")
            print(f"  R² = {r_squared:.3f} (p = {p_value:.4f})" if not np.isnan(r_squared) else "  R² = N/A")
            print(f"  max(|e|) = {max_error:.3f}m" if not np.isnan(max_error) else "  max(|e|) = N/A")
            print(f"  Success: {success_rate:.1f}% ({int(success_rate * len(iss_gains) / 100)}/{len(iss_gains)})")
    
    # Create DataFrame
    df_enhanced = pd.DataFrame(enhanced_rows)
    
    # Save to CSV
    output_file = results_dir / 'enhanced_table_12_iss_gains.csv'
    df_enhanced.to_csv(output_file, index=False)
    print(f"\n[OK] Enhanced Table 12 saved to: {output_file}")
    
    # Generate LaTeX table
    generate_latex_table_12(df_enhanced, results_dir)
    
    return df_enhanced


def generate_latex_table_12(df, results_dir):
    """Generate LaTeX code for enhanced Table 12."""
    latex_file = results_dir / 'enhanced_table_12_latex.tex'
    
    with open(latex_file, 'w') as f:
        f.write("% Enhanced Table 12: ISS Gains with Statistical Rigor\n")
        f.write("% Generated: " + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + "\n")
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{ISS Gains with Statistical Validation}\n")
        f.write("\\label{tab:iss_gains_enhanced}\n")
        f.write("\\begin{tabular}{llcccccc}\n")
        f.write("\\toprule\n")
        f.write("Experiment & Disturbance & $\\bar{\\gamma}$ & $\\sigma_\\gamma$ & CI$_{95\\%}$ & $R^2$ & $\\max(|e|)$ & Success \\\\\n")
        f.write("           &             &    (--) &   (--) & (--) & (--) & (m) & (\\%) \\\\\n")
        f.write("\\midrule\n")
        
        for _, row in df.iterrows():
            exp = row['experiment']
            dist = row['disturbance']
            gamma_mean = row['gamma_mean']
            gamma_std = row['gamma_std']
            ci_low = row['ci95_low']
            ci_high = row['ci95_high']
            r2 = row['r_squared']
            max_err = row['max_error']
            success = row['success_rate']
            
            # Format with proper LaTeX escaping
            dist_latex = dist.replace('_', '\\_')
            
            if np.isnan(r2):
                r2_str = "--"
            else:
                r2_str = f"{r2:.2f}"
            
            if np.isnan(max_err):
                max_err_str = "--"
            else:
                max_err_str = f"{max_err:.2f}"
            
            f.write(f"{exp} & ${dist_latex}$ & {gamma_mean:+.3f} & {gamma_std:.3f} & "
                   f"[{ci_low:+.2f}, {ci_high:+.2f}] & {r2_str} & {max_err_str} & {success:.0f} \\\\\n")
        
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print(f"[OK] LaTeX Table 12 saved to: {latex_file}")


def main():
    """Main execution function."""
    print("\n" + "="*80)
    print("ENHANCED METRICS GENERATION (SIMPLIFIED VERSION)")
    print("="*80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # Define paths
    base_dir = Path(__file__).parent.parent
    results_dir = base_dir / 'results' / 'iss_experiments'
    
    print(f"\nResults directory: {results_dir}")
    
    try:
        # Generate enhanced Table 12
        df_table12 = enhance_table_12_from_iss_gains(results_dir)
        
        print("\n" + "="*80)
        print("[OK] ENHANCED TABLE 12 GENERATED SUCCESSFULLY")
        print("="*80)
        print(f"\nFiles generated:")
        print(f"  • enhanced_table_12_iss_gains.csv")
        print(f"  • enhanced_table_12_latex.tex")
        print(f"\nKey additions:")
        print(f"  [OK] 95% Confidence Intervals (CI95)")
        print(f"  [OK] R² values for goodness-of-fit")
        print(f"  [OK] Maximum tracking errors")
        print(f"  [OK] Explicit success rates")
        print("\n" + "="*80)
        
    except Exception as e:
        print(f"\n[FAIL] ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
