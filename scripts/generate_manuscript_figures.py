#!/usr/bin/env python3
"""
Generate Manuscript Figures for Curvature-Aware NMPC Validation

Creates 4 publication-ready figures:
1. CTE Comparison Time Series (Baseline vs Proposed)
2. Velocity Adaptation Profile (showing curvature response)
3. Parameter Sensitivity Curve (λ_κ vs CTE)
4. Ablation Study Bar Chart (mechanism contributions)

Author: Manuscript preparation
Date: November 13, 2025
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

# Set up matplotlib for publication quality
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'serif'
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.titlesize'] = 13

# Change to project root
os.chdir(Path(__file__).parent.parent)

# Create output directory
output_dir = Path('figures/manuscript')
output_dir.mkdir(parents=True, exist_ok=True)

print("="*80)
print("MANUSCRIPT FIGURE GENERATION")
print("="*80)
print(f"Output directory: {output_dir}")
print()

# ==============================================================================
# Helper Functions
# ==============================================================================

def compute_cte_from_states(x, p_x):
    """Compute CTE using Frenet frame formula"""
    if len(x.shape) == 3:
        x_data = x[:, 0, :]
    else:
        x_data = x

    T = x_data.shape[1]
    cte = np.zeros(T)

    for t in range(T):
        x_actual = x_data[0, t]
        y_actual = x_data[1, t]
        x_ref = p_x[0, 1, t]
        y_ref = p_x[1, 1, t]
        psi_ref = p_x[2, 1, t]

        dx = x_actual - x_ref
        dy = y_actual - y_ref
        cte[t] = -dx * np.sin(psi_ref) + dy * np.cos(psi_ref)

    return cte

# ==============================================================================
# Load Data
# ==============================================================================

print("Loading validation data...")

# Primary comparison: Baseline vs Proposed (Combined)
x_baseline = np.load("data/histories/x_sc_carla_town_03_intersection_g#010_10_baseline_v3.npy")
p_x_baseline = np.load("data/histories/p_x_sc_carla_town_03_intersection_g#010_10_baseline_v3.npy")
print(f"  [OK] Baseline loaded: x{x_baseline.shape}")

x_proposed = np.load("data/histories/x_sc_carla_town_03_intersection_g#010_10_proposed_v3.npy")
p_x_proposed = np.load("data/histories/p_x_sc_carla_town_03_intersection_g#010_10_proposed_v3.npy")
print(f"  [OK] Proposed (combined) loaded: x{x_proposed.shape}")

# Feedback-only for ablation
x_feedback = np.load("data/histories/x_sc_carla_town_03_intersection_g#010_10_proposed_corrected_v4.npy")
p_x_feedback = np.load("data/histories/p_x_sc_carla_town_03_intersection_g#010_10_proposed_corrected_v4.npy")
print(f"  [OK] Feedback-only loaded: x{x_feedback.shape}")

print()

# Compute CTEs
cte_baseline = compute_cte_from_states(x_baseline, p_x_baseline)
cte_proposed = compute_cte_from_states(x_proposed, p_x_proposed)
cte_feedback = compute_cte_from_states(x_feedback, p_x_feedback)

# Extract velocities
if len(x_baseline.shape) == 3:
    v_actual_baseline = x_baseline[3, 0, :]
    v_actual_proposed = x_proposed[3, 0, :]
else:
    v_actual_baseline = x_baseline[3, :]
    v_actual_proposed = x_proposed[3, :]

v_ref_baseline = p_x_baseline[3, 1:, :].mean(axis=0)
v_ref_proposed = p_x_proposed[3, 1:, :].mean(axis=0)

# Time vectors
dt = 0.1
time_baseline = np.arange(len(cte_baseline)) * dt
time_proposed = np.arange(len(cte_proposed)) * dt

# ==============================================================================
# FIGURE 1: CTE Comparison Time Series
# ==============================================================================

print("Generating Figure 1: CTE Comparison Time Series...")

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(time_baseline, cte_baseline, '-', linewidth=2,
        color='#A23B72', label='Baseline (Constant $v_{ref}$, $\\lambda_\\kappa=0$)', alpha=0.8)
ax.plot(time_proposed, cte_proposed, '-', linewidth=2,
        color='#2E86AB', label='Proposed (Adaptive $v_{ref}$, $\\lambda_\\kappa=1.0$)', alpha=0.8)

ax.axhline(y=0, color='k', linestyle='--', linewidth=0.8, alpha=0.3)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Cross-Track Error (m)')
ax.set_title('CTE Performance: Baseline vs Proposed Curvature-Aware NMPC')
ax.legend(loc='upper right')
ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)

# Add statistics box
stats_text = f'Baseline: $\\mu$={np.mean(np.abs(cte_baseline)):.3f}m, $\\sigma$={np.std(cte_baseline):.3f}m\n'
stats_text += f'Proposed: $\\mu$={np.mean(np.abs(cte_proposed)):.3f}m, $\\sigma$={np.std(cte_proposed):.3f}m\n'
improvement = (np.mean(np.abs(cte_baseline)) - np.mean(np.abs(cte_proposed))) / np.mean(np.abs(cte_baseline)) * 100
stats_text += f'Improvement: {improvement:.1f}%'
ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3),
        fontsize=8, family='monospace')

plt.tight_layout()
fig1_path = output_dir / 'fig1_cte_comparison.pdf'
plt.savefig(fig1_path, bbox_inches='tight')
print(f"  [OK] Saved: {fig1_path}")
plt.close()

# ==============================================================================
# FIGURE 2: Velocity Adaptation Profile
# ==============================================================================

print("Generating Figure 2: Velocity Adaptation Profile...")

# Load path curvature data (approximate from trajectory)
def compute_curvature_from_trajectory(p_x):
    """Estimate path curvature from trajectory"""
    x_traj = p_x[0, 1:, 0]  # First timestep reference trajectory
    y_traj = p_x[1, 1:, 0]

    # Numerical derivatives
    dx = np.gradient(x_traj)
    dy = np.gradient(y_traj)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)

    # Curvature formula: κ = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
    numerator = np.abs(dx * ddy - dy * ddx)
    denominator = (dx**2 + dy**2)**(3/2)
    kappa = numerator / (denominator + 1e-6)

    return kappa

kappa_approx = compute_curvature_from_trajectory(p_x_proposed)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

# Top: Path curvature
ax1.plot(kappa_approx, 'k-', linewidth=2, label='Path Curvature')
ax1.set_ylabel('Curvature $\\kappa$ (1/m)')
ax1.set_title('Path Curvature and Velocity Adaptation Response')
ax1.legend(loc='upper right')
ax1.grid(alpha=0.3, linestyle='--', linewidth=0.5)

# Bottom: Velocity profiles
ax2.plot(time_baseline, v_ref_baseline, '--', linewidth=2.5,
         color='#A23B72', label='Baseline: Constant $v_{ref}$', alpha=0.8)
ax2.plot(time_proposed, v_ref_proposed, '-', linewidth=2.5,
         color='#2E86AB', label='Proposed: Adaptive $v_{ref}$', alpha=0.8)
ax2.plot(time_baseline, v_actual_baseline, ':', linewidth=1.5,
         color='#A23B72', label='Baseline: Actual $v$', alpha=0.6)
ax2.plot(time_proposed, v_actual_proposed, ':', linewidth=1.5,
         color='#2E86AB', label='Proposed: Actual $v$', alpha=0.6)

ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Velocity (m/s)')
ax2.legend(loc='upper right', ncol=2)
ax2.grid(alpha=0.3, linestyle='--', linewidth=0.5)

# Add annotation for curvature adaptation
max_kappa_idx = np.argmax(kappa_approx[:len(v_ref_proposed)])
ax1.axvline(x=max_kappa_idx, color='red', linestyle=':', linewidth=1, alpha=0.5)
ax2.axvline(x=max_kappa_idx, color='red', linestyle=':', linewidth=1, alpha=0.5)
ax1.text(max_kappa_idx, kappa_approx[max_kappa_idx], ' Peak $\\kappa$',
         verticalalignment='bottom', fontsize=8, color='red')

plt.tight_layout()
fig2_path = output_dir / 'fig2_velocity_adaptation.pdf'
plt.savefig(fig2_path, bbox_inches='tight')
print(f"  [OK] Saved: {fig2_path}")
plt.close()

# ==============================================================================
# FIGURE 3: Parameter Sensitivity Curve
# ==============================================================================

print("Generating Figure 3: Parameter Sensitivity Curve...")

# Sensitivity data from analysis
lambda_k_values = [0.0, 1.0, 2.0, 5.0, 10.0]
cte_means = [1.6146, 1.6094, 1.6044, 1.5797, 1.5610]
cte_stds = [1.7572, 1.7495, 1.7419, 1.7121, 1.6828]
cte_maxs = [3.3475, 3.3349, 3.3228, 3.2883, 3.2271]

improvements = [(1.6146 - cte) / 1.6146 * 100 for cte in cte_means]

fig, ax = plt.subplots(figsize=(8, 5))

# Main curve
line = ax.plot(lambda_k_values, cte_means, 'o-', linewidth=2.5, markersize=10,
         color='#2E86AB', label='Mean CTE')

# Error bars
ax.errorbar(lambda_k_values, cte_means, yerr=[s/2 for s in cte_stds],
            fmt='none', ecolor='#2E86AB', alpha=0.3, capsize=5, capthick=2)

# Mark default and optimal
ax.plot(1.0, cte_means[1], 'o', markersize=12, color='#F18F01',
        label='Default ($\\lambda_\\kappa=1.0$)', zorder=10)
ax.plot(10.0, cte_means[4], 's', markersize=12, color='#06A77D',
        label='Optimized ($\\lambda_\\kappa=10.0$)', zorder=10)

ax.set_xlabel('Curvature Penalty Weight $\\lambda_\\kappa$')
ax.set_ylabel('Mean CTE (m)')
ax.set_title('Parameter Sensitivity: Curvature Penalty Weight vs Tracking Performance')
ax.legend(loc='upper right')
ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)

# Add improvement annotations
for i, (lk, imp) in enumerate(zip(lambda_k_values, improvements)):
    if imp > 0.5:  # Only annotate meaningful improvements
        ax.annotate(f'{imp:+.1f}%', xy=(lk, cte_means[i]),
                   xytext=(5, -15), textcoords='offset points',
                   fontsize=8, ha='left',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))

plt.tight_layout()
fig3_path = output_dir / 'fig3_parameter_sensitivity.pdf'
plt.savefig(fig3_path, bbox_inches='tight')
print(f"  [OK] Saved: {fig3_path}")
plt.close()

# ==============================================================================
# FIGURE 4: Ablation Study Bar Chart
# ==============================================================================

print("Generating Figure 4: Ablation Study Bar Chart...")

configs = ['Baseline\n(Constant $v_{ref}$\n$\\lambda_\\kappa=0$)',
           'Feedback Only\n(Constant $v_{ref}$\n$\\lambda_\\kappa=1.0$)',
           'Combined\n(Adaptive $v_{ref}$\n$\\lambda_\\kappa=1.0$)']

cte_values = [
    np.mean(np.abs(cte_baseline)),
    np.mean(np.abs(cte_feedback)),
    np.mean(np.abs(cte_proposed))
]

cte_stds = [
    np.std(cte_baseline),
    np.std(cte_feedback),
    np.std(cte_proposed)
]

improvements = [
    0.0,
    (cte_values[0] - cte_values[1]) / cte_values[0] * 100,
    (cte_values[0] - cte_values[2]) / cte_values[0] * 100
]

colors = ['#A23B72', '#F18F01', '#2E86AB']

fig, ax = plt.subplots(figsize=(10, 5))

x_pos = np.arange(len(configs))
bars = ax.bar(x_pos, cte_values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)

# Add error bars
ax.errorbar(x_pos, cte_values, yerr=cte_stds, fmt='none', ecolor='black',
            capsize=10, capthick=2, alpha=0.5)

# Add value labels on bars
for i, (bar, val, std) in enumerate(zip(bars, cte_values, cte_stds)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.05,
            f'{val:.3f}m', ha='center', va='bottom', fontsize=9, fontweight='bold')

# Add improvement labels
for i, (bar, imp) in enumerate(zip(bars, improvements)):
    if imp > 0:
        ax.text(bar.get_x() + bar.get_width()/2., 0.2,
                f'{imp:+.1f}%', ha='center', va='bottom', fontsize=11,
                fontweight='bold', color='green',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.5))

ax.set_ylabel('Mean CTE (m)')
ax.set_title('Ablation Study: Individual Mechanism Contributions')
ax.set_xticks(x_pos)
ax.set_xticklabels(configs, fontsize=9)
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)
ax.set_ylim([0, max(cte_values) + max(cte_stds) + 0.3])

# Add legend explaining mechanisms
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#A23B72', alpha=0.7, label='No curvature awareness'),
    Patch(facecolor='#F18F01', alpha=0.7, label='Feedback only (reactive)'),
    Patch(facecolor='#2E86AB', alpha=0.7, label='Feedforward + Feedback (combined)')
]
ax.legend(handles=legend_elements, loc='upper right')

plt.tight_layout()
fig4_path = output_dir / 'fig4_ablation_study.pdf'
plt.savefig(fig4_path, bbox_inches='tight')
print(f"  [OK] Saved: {fig4_path}")
plt.close()

# ==============================================================================
# Summary
# ==============================================================================

print()
print("="*80)
print("FIGURE GENERATION COMPLETE")
print("="*80)
print()
print("Generated files:")
print(f"  1. {fig1_path}")
print(f"  2. {fig2_path}")
print(f"  3. {fig3_path}")
print(f"  4. {fig4_path}")
print()
print("All figures saved at 300 DPI in PDF format, ready for manuscript.")
print()
print("Next steps:")
print("  1. Review figures visually")
print("  2. Add figures to LaTeX manuscript")
print("  3. Add validation tables")
print("  4. Update Results section text")
print("="*80)
