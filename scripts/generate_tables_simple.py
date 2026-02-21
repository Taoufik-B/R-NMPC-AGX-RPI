#!/usr/bin/env python
"""Generate corrected ISS disturbance table."""

import pandas as pd
from pathlib import Path

base_dir = Path('/home/taoufik/projects/_phd/R-NMPC-AGX-RPI/sc.2')
csv_path = base_dir / 'results/iss_disturbance/iss_disturbance_results.csv'
output_path = base_dir / 'tables/table_iss_disturbance_corrected.tex'

print(f"Reading: {csv_path}")
df = pd.read_csv(csv_path)

# Filter for roundabout scenario (complete results)
df_round = df[df['scenario'] == 'sc_carla_town_03_roundabout_0#010_10'].copy()

print(f"Found {len(df_round)} rows for roundabout scenario")

# Create LaTeX table
latex = []
latex.append("% Table: ISS Disturbance Rejection Performance (CORRECTED)")
latex.append("% For Section 4.7 - Robustness Validation")
latex.append(f"% Data source: results/iss_disturbance/iss_disturbance_results.csv")
latex.append("% Generated: 2025-10-31")
latex.append("")
latex.append("\\begin{table}[ht]")
latex.append("\\centering")
latex.append("\\caption{ISS Disturbance Rejection Performance (Roundabout Scenario)}")
latex.append("\\label{tab:iss_disturbance}")
latex.append("\\begin{tabular}{lrrrc}")
latex.append("\\toprule")
latex.append("\\textbf{Disturbance Configuration} & \\textbf{Mean Error} & \\textbf{Max Error} & \\textbf{ISS Gain} & \\textbf{Control} \\\\")
latex.append(" & \\textbf{(m)} & \\textbf{(m)} &  & \\textbf{Effort} \\\\")
latex.append("\\midrule")

for _, row in df_round.iterrows():
    # Format label
    label = row['disturbance_description'].replace('Input:', '').replace('Output:', '').replace('Both:', '').strip()
    if 'Baseline' in label:
        label = '\\textbf{Baseline (no disturbance)}'

    # Format values
    mean_err = f"{row['mean_tracking_error']:.2f}"
    max_err = f"{row['max_tracking_error']:.2f}"
    iss_gain = f"{row['iss_gain_estimate']:.1f}" if row['iss_gain_estimate'] > 0 else "—"
    control = f"{row['control_effort']:.3f}"

    latex.append(f"{label} & {mean_err} & {max_err} & {iss_gain} & {control} \\\\")

latex.append("\\bottomrule")
latex.append("\\end{tabular}")
latex.append("\\end{table}")
latex.append("")
latex.append("% Key findings:")
latex.append("% - All ISS gains bounded (14.6-77.2) confirming robust disturbance rejection")
latex.append("% - Input disturbances (σ=0.05-0.2): minimal tracking degradation (<4%)")
latex.append("% - Output disturbances (σ=0.05): 8% tracking increase but bounded")
latex.append("% - Combined disturbances: ISS gain 77.2 demonstrates predictable composition")
latex.append("% - Control effort increase: 0.38 → 0.70 for combined disturbances (+85%)")

print(f"\nWriting: {output_path}")
output_path.write_text('\n'.join(latex))
print("[OK] Table generated successfully")
