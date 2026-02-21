"""
Publication-Quality Plotting Utilities - MDPI Compliant

High-resolution figure generation for Q1 academic journal submission.
All figures follow MDPI publication standards for professional quality.

MDPI Compliance Features:
- 600 DPI resolution for vector (PDF) and raster (PNG) outputs
- Sans-serif fonts: Arial / DejaVu Sans (MDPI standard)
- TrueType font embedding (pdf.fonttype = 42)
- Multi-panel labels: bold (a), (b), (c) at consistent positions
- High-contrast colorblind-friendly palette
- Professional grid styling (30% alpha, dashed lines)
- Consistent line widths (1.8pt main, 0.7pt secondary)

References manuscript figures:
- Figure 1: NMPC validation trajectories
- Figure 2: Platform comparison RMSE
- Figure 3: Solver performance
- Figure 4: Ablation study results
- Figure 5: Sensitivity analysis
- Figure 6: Control effort distributions
- Figure 7: Pareto frontier
- Figures 8-11: Study-specific analyses

Author: MDPI-compliant update
Date: 2025-11-01
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import patches
from scipy import stats
import seaborn as sns

# ============================================================================
# MDPI PUBLICATION STANDARDS
# ============================================================================

MDPI_DPI = 600  # 600 DPI for both PDF and PNG
MDPI_FONT_SIZE = 10
MDPI_LABEL_SIZE = 10
MDPI_LEGEND_SIZE = 8
MDPI_LINE_WIDTH = 1.8
MDPI_LINE_WIDTH_SECONDARY = 0.7

# Configure matplotlib for MDPI compliance
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Helvetica', 'Liberation Sans']
mpl.rcParams['font.size'] = MDPI_FONT_SIZE
mpl.rcParams['axes.labelsize'] = MDPI_LABEL_SIZE
mpl.rcParams['axes.titlesize'] = MDPI_LABEL_SIZE + 1
mpl.rcParams['xtick.labelsize'] = MDPI_LABEL_SIZE - 1
mpl.rcParams['ytick.labelsize'] = MDPI_LABEL_SIZE - 1
mpl.rcParams['legend.fontsize'] = MDPI_LEGEND_SIZE
mpl.rcParams['figure.titlesize'] = MDPI_FONT_SIZE + 2
mpl.rcParams['lines.linewidth'] = MDPI_LINE_WIDTH
mpl.rcParams['lines.markersize'] = 6
mpl.rcParams['grid.alpha'] = 0.3
mpl.rcParams['grid.linestyle'] = '--'
mpl.rcParams['grid.linewidth'] = 0.5

# TrueType font embedding for PDF (MDPI requirement)
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42

# High-contrast colorblind-friendly palette (MDPI-optimized)
COLORS = {
    'blue': '#2E86AB',      # Primary data (RPi5, main metrics)
    'purple': '#A23B72',    # Secondary data (Xavier AGX)
    'orange': '#FF6B35',    # Tertiary data, highlights
    'green': '#00FF00',     # Success, Pareto frontier
    'red': '#CC3333',       # Errors, violations, failures
    'cyan': '#4ECDC4',      # Additional data
    'yellow': '#F4A259',    # Warnings, annotations
    'gray': '#949494',      # Background, reference
    'dark_blue': '#1B4965', # Secondary lines, annotations
    'dark_purple': '#8B2C5D' # Secondary lines
}


def setup_figure(nrows=1, ncols=1, figsize=None, dpi=MDPI_DPI):
    """Create figure with MDPI publication settings.

    Args:
        nrows: Number of subplot rows
        ncols: Number of subplot columns
        figsize: Figure size in inches (auto if None)
        dpi: Dots per inch for raster output (default: 600 DPI)

    Returns:
        fig, axes: Matplotlib figure and axes objects
    """
    if figsize is None:
        # MDPI column width: ~3.5", full page: ~7"
        width = 3.5 if ncols == 1 else (7.0 if ncols == 2 else 10.0)
        height = 2.5 * nrows
        figsize = (width, height)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=dpi,
                            constrained_layout=True)
    return fig, axes


def save_figure(fig, filepath, formats=['pdf', 'png'], dpi=MDPI_DPI):
    """Save figure in multiple formats with MDPI compliance.

    Args:
        fig: Matplotlib figure object
        filepath: Output path without extension
        formats: List of formats to export (default: ['pdf', 'png'])
        dpi: Resolution for raster formats (default: 600 DPI)
    """
    for fmt in formats:
        output_path = f"{filepath}.{fmt}"
        fig.savefig(output_path, format=fmt,
                   dpi=dpi if fmt == 'png' else None,
                   bbox_inches='tight', pad_inches=0.05)
        print(f"[OK] Saved: {output_path}")


def add_panel_labels(axes, labels=None, x=-0.10, y=1.05, fontsize=None):
    """Add MDPI-compliant panel labels (a), (b), (c) to subplots.

    Args:
        axes: Single axis or array of axes
        labels: List of labels (default: ['(a)', '(b)', ...])
        x: X position in axes coordinates (default: -0.10)
        y: Y position in axes coordinates (default: 1.05)
        fontsize: Font size (default: MDPI_LABEL_SIZE + 3)
    """
    if fontsize is None:
        fontsize = MDPI_LABEL_SIZE + 3

    # Handle single axis
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    axes_flat = axes.flatten()

    if labels is None:
        labels = [f'({chr(97 + i)})' for i in range(len(axes_flat))]

    for ax, label in zip(axes_flat, labels):
        ax.text(x, y, label, transform=ax.transAxes,
               fontsize=fontsize, fontweight='bold')


def apply_mdpi_styling(ax):
    """Apply MDPI styling to an axis: grid, spines removal.

    Args:
        ax: Matplotlib axis object
    """
    # Grid with MDPI specifications
    ax.grid(True, linestyle='--', alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)

    # Remove top and right spines for cleaner look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def plot_trajectory_tracking(x, p_x, trajectory, t, dT, N, scenario, save_path=None):
    """Generate Figure 1: NMPC validation trajectories (MDPI quality).

    Recreates manuscript Figure 1 with enhanced MDPI compliance.
    Shows path tracking, velocity regulation, heading control,
    solver performance, and control inputs.

    Args:
        x: State history [n_states, N+1, n_iter]
        p_x: Reference trajectory [n_states, N+1, n_iter]
        trajectory: Original waypoints
        t: Time vector
        dT: Timestep
        N: Horizon length
        scenario: Scenario name for title
        save_path: Output path (None = display only)
    """
    fig = plt.figure(figsize=(14, 10), dpi=MDPI_DPI)
    gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)

    # 1. Path tracking (large subplot)
    ax_path = fig.add_subplot(gs[:2, 0])
    ax_path.plot(trajectory[:, 0], trajectory[:, 1], 'o',
                color=COLORS['gray'], alpha=0.3, markersize=3,
                label='Waypoints')
    ax_path.plot(x[0, 0, :], x[1, 0, :], color=COLORS['blue'],
                linewidth=MDPI_LINE_WIDTH, label='Vehicle path')
    ax_path.plot(p_x[0, 0, :], p_x[1, 0, :], '--',
                color=COLORS['orange'], linewidth=MDPI_LINE_WIDTH_SECONDARY + 0.5,
                label='Reference')
    ax_path.scatter(x[0, 0, 0], x[1, 0, 0], c='green', s=150,
                   marker='o', zorder=5, label='Start', edgecolors='black', linewidths=1.5)
    ax_path.scatter(x[0, 0, -1], x[1, 0, -1], c='red', s=150,
                   marker='s', zorder=5, label='End', edgecolors='black', linewidths=1.5)
    ax_path.set_xlabel('$x$ position (m)', fontweight='bold')
    ax_path.set_ylabel('$y$ position (m)', fontweight='bold')
    ax_path.set_title('Path Tracking', fontweight='bold')
    ax_path.legend(loc='best', framealpha=0.95, edgecolor='black')
    apply_mdpi_styling(ax_path)
    ax_path.set_aspect('equal', adjustable='datalim')

    # 2. Velocity tracking
    ax_vel = fig.add_subplot(gs[0, 1])
    ax_vel.plot(t, x[3, 0, :], color=COLORS['blue'],
               linewidth=MDPI_LINE_WIDTH, label='Vehicle')
    ax_vel.plot(t, p_x[3, 0, :], '--', color=COLORS['orange'],
               linewidth=MDPI_LINE_WIDTH_SECONDARY + 0.5, label='Reference')
    ax_vel.set_xlabel('Time (s)', fontweight='bold')
    ax_vel.set_ylabel('Velocity (m/s)', fontweight='bold')
    ax_vel.set_title('Velocity Regulation', fontweight='bold')
    ax_vel.legend(loc='best', framealpha=0.95, edgecolor='black')
    apply_mdpi_styling(ax_vel)

    # 3. Heading tracking
    ax_heading = fig.add_subplot(gs[1, 1])
    ax_heading.plot(t, x[2, 0, :], color=COLORS['blue'],
                   linewidth=MDPI_LINE_WIDTH, label='Vehicle')
    ax_heading.plot(t, p_x[2, 0, :], '--', color=COLORS['orange'],
                   linewidth=MDPI_LINE_WIDTH_SECONDARY + 0.5, label='Reference')
    ax_heading.set_xlabel('Time (s)', fontweight='bold')
    ax_heading.set_ylabel('Heading $\\psi$ (rad)', fontweight='bold')
    ax_heading.set_title('Heading Control', fontweight='bold')
    ax_heading.legend(loc='best', framealpha=0.95, edgecolor='black')
    apply_mdpi_styling(ax_heading)

    # 4. RMSE over time
    ax_rmse = fig.add_subplot(gs[2, 1])
    rmse_x = np.sqrt(np.mean((x[0, :, :] - p_x[0, :, :])**2, axis=0))
    rmse_y = np.sqrt(np.mean((x[1, :, :] - p_x[1, :, :])**2, axis=0))
    rmse_total = np.sqrt(rmse_x**2 + rmse_y**2)
    ax_rmse.plot(t, rmse_x, color=COLORS['blue'], label='RMSE $x$',
                linewidth=MDPI_LINE_WIDTH-0.3)
    ax_rmse.plot(t, rmse_y, color=COLORS['purple'], label='RMSE $y$',
                linewidth=MDPI_LINE_WIDTH-0.3)
    ax_rmse.plot(t, rmse_total, color=COLORS['red'],
                linewidth=MDPI_LINE_WIDTH, label='Total RMSE')
    ax_rmse.axhline(0.5, color='red', linestyle=':', alpha=0.5,
                   linewidth=1.5, label='Target (0.5 m)')
    ax_rmse.set_xlabel('Time (s)', fontweight='bold')
    ax_rmse.set_ylabel('RMSE (m)', fontweight='bold')
    ax_rmse.set_title('Tracking Error', fontweight='bold')
    ax_rmse.legend(loc='best', framealpha=0.95, edgecolor='black')
    apply_mdpi_styling(ax_rmse)

    # 5. Steering angle (if available in state history)
    if x.shape[0] > 4:
        ax_steer = fig.add_subplot(gs[3, 1])
        ax_steer.plot(t, x[4, 0, :], color=COLORS['purple'],
                     linewidth=MDPI_LINE_WIDTH)
        ax_steer.set_xlabel('Time (s)', fontweight='bold')
        ax_steer.set_ylabel('Steering $\\delta$ (rad)', fontweight='bold')
        ax_steer.set_title('Steering Angle', fontweight='bold')
        apply_mdpi_styling(ax_steer)

    fig.suptitle(f'{scenario}\\n$N={N}$, $\\Delta t={dT:.3f}$ s',
                fontsize=MDPI_FONT_SIZE + 2, fontweight='bold')

    if save_path:
        save_figure(fig, save_path)
    else:
        plt.show()

    plt.close(fig)


def plot_platform_comparison(data_agx, data_rpi, scenarios, metric='solver_time',
                            save_path=None):
    """Generate Figure 2/3: Platform comparison (MDPI quality).

    Creates bar chart comparing RPi5 vs Xavier AGX performance.

    Args:
        data_agx: Dictionary with AGX metrics per scenario
        data_rpi: Dictionary with RPi5 metrics per scenario
        scenarios: List of scenario names
        metric: Metric to plot ('solver_time', 'rmse', etc.)
        save_path: Output path
    """
    fig, ax = setup_figure(figsize=(7, 4))

    x = np.arange(len(scenarios))
    width = 0.35

    agx_vals = [data_agx[s][metric] for s in scenarios]
    rpi_vals = [data_rpi[s][metric] for s in scenarios]

    bars1 = ax.bar(x - width/2, agx_vals, width, label='Xavier AGX',
                  color=COLORS['purple'], alpha=0.85, edgecolor='black', linewidth=MDPI_LINE_WIDTH_SECONDARY)
    bars2 = ax.bar(x + width/2, rpi_vals, width, label='Raspberry Pi 5',
                  color=COLORS['blue'], alpha=0.85, edgecolor='black', linewidth=MDPI_LINE_WIDTH_SECONDARY)

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}',
                   ha='center', va='bottom', fontsize=MDPI_LEGEND_SIZE)

    ax.set_xlabel('Scenario', fontweight='bold')
    ax.set_ylabel('Solver Time (ms)' if metric == 'solver_time' else metric, fontweight='bold')
    ax.set_title('Computational Performance Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([s.split('_')[-2] for s in scenarios], rotation=45)
    ax.legend(framealpha=0.95, edgecolor='black')
    apply_mdpi_styling(ax)

    if save_path:
        save_figure(fig, save_path)
    else:
        plt.show()

    plt.close(fig)


def plot_ablation_study(results_df, save_path=None):
    """Generate Figure 4: Ablation study results (MDPI quality).

    Creates grouped bar chart showing impact of each component.

    Args:
        results_df: DataFrame with columns: label, metric, value
        save_path: Output path
    """
    fig, axes = setup_figure(nrows=2, ncols=2, figsize=(10, 8))
    axes = axes.flatten()

    # Add panel labels
    add_panel_labels(axes)

    metrics = ['lateral_rmse', 'solver_time', 'acc_effort', 'steer_effort']
    titles = ['Lateral RMSE (m)', 'Solver Time (ms)',
             'Acceleration Effort (m/s²)', 'Steering Effort (rad)']

    baseline_label = 'ablation_00'

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx]

        # Filter data for this metric
        data = results_df[['label', metric]].copy()
        baseline_val = data[data['label'] == baseline_label][metric].values[0]

        # Compute percentage change
        data['pct_change'] = ((data[metric] - baseline_val) / baseline_val) * 100

        # Plot bars
        colors = [COLORS['green'] if x <= 0 else COLORS['red']
                 for x in data['pct_change']]
        bars = ax.barh(data['label'], data['pct_change'], color=colors, alpha=0.7,
                      edgecolor='black', linewidth=MDPI_LINE_WIDTH_SECONDARY)

        # Add value labels
        for bar, val in zip(bars, data['pct_change']):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2,
                   f'{val:+.1f}%',
                   ha='left' if width > 0 else 'right',
                   va='center', fontsize=MDPI_LEGEND_SIZE)

        ax.axvline(0, color='black', linewidth=0.8)
        ax.set_xlabel('Change from Baseline (%)', fontweight='bold')
        ax.set_title(title, fontweight='bold', pad=10)
        apply_mdpi_styling(ax)

    fig.suptitle('Ablation Study: Component Impact', fontsize=MDPI_FONT_SIZE + 2, fontweight='bold')

    if save_path:
        save_figure(fig, save_path)
    else:
        plt.show()

    plt.close(fig)


def plot_sensitivity_analysis(results_df, save_path=None):
    """Generate Figure 5: Sensitivity analysis bubble plots (MDPI quality).

    Shows relationships between parameters and performance metrics.

    Args:
        results_df: DataFrame with columns: N, dT, Q_scale, R_scale, metrics
        save_path: Output path
    """
    fig, axes = setup_figure(nrows=2, ncols=3, figsize=(12, 8))
    axes = axes.flatten()

    # Add panel labels
    add_panel_labels(axes)

    # Define plot configurations
    plots = [
        {'x': 'N', 'y': 'mean_lateral_error', 'size': 'R_scale',
         'xlabel': 'Horizon $N$', 'ylabel': 'Mean Lateral Error (m)'},
        {'x': 'dT', 'y': 'max_lateral_error', 'size': 'R_scale',
         'xlabel': 'Timestep $\\Delta t$ (s)', 'ylabel': 'Max Lateral Error (m)'},
        {'x': 'Q_scale', 'y': 'mean_longitudinal_error', 'size': 'R_scale',
         'xlabel': '$Q$ Scale Factor', 'ylabel': 'Mean Long. Error (m)'},
        {'x': 'R_scale', 'y': 'max_longitudinal_error', 'size': 'Q_scale',
         'xlabel': '$R$ Scale Factor', 'ylabel': 'Max Long. Error (m)'},
        {'x': 'N', 'y': 'mean_solver_time', 'size': 'R_scale',
         'xlabel': 'Horizon $N$', 'ylabel': 'Mean Solver Time (s)'},
        {'x': 'dT', 'y': 'max_solver_time', 'size': 'R_scale',
         'xlabel': 'Timestep $\\Delta t$ (s)', 'ylabel': 'Max Solver Time (s)'},
    ]

    for idx, config in enumerate(plots):
        ax = axes[idx]

        scatter = ax.scatter(results_df[config['x']],
                           results_df[config['y']],
                           s=results_df[config['size']] * 50,
                           c=results_df[config['size']],
                           cmap='coolwarm', alpha=0.8,
                           edgecolors='black', linewidths=MDPI_LINE_WIDTH_SECONDARY)

        ax.set_xlabel(config['xlabel'], fontweight='bold')
        ax.set_ylabel(config['ylabel'], fontweight='bold')
        apply_mdpi_styling(ax)

        # Add colorbar
        if idx % 3 == 2:  # Right column
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label(f"{config['size'].replace('_', ' ').title()}", fontweight='bold')

    fig.suptitle('Sensitivity Analysis: Parameter Effects',
                fontsize=MDPI_FONT_SIZE + 2, fontweight='bold')

    if save_path:
        save_figure(fig, save_path)
    else:
        plt.show()

    plt.close(fig)


def plot_pareto_frontier(results_df, x_metric='mean_lateral_error',
                        y_metric='mean_solver_time', save_path=None):
    """Generate Figure 7: Pareto frontier (MDPI quality).

    Shows trade-off between accuracy and computational cost.

    Args:
        results_df: DataFrame with performance metrics
        x_metric: Metric for x-axis (accuracy)
        y_metric: Metric for y-axis (computation)
        save_path: Output path
    """
    fig, ax = setup_figure(figsize=(7, 5))

    # Find Pareto-optimal points
    is_pareto = np.ones(len(results_df), dtype=bool)
    for i, row_i in results_df.iterrows():
        for j, row_j in results_df.iterrows():
            if i != j:
                # Point j dominates i if better on both metrics
                if (row_j[x_metric] <= row_i[x_metric] and
                    row_j[y_metric] <= row_i[y_metric] and
                    (row_j[x_metric] < row_i[x_metric] or
                     row_j[y_metric] < row_i[y_metric])):
                    is_pareto[i] = False
                    break

    # Plot all points
    ax.scatter(results_df[~is_pareto][x_metric],
              results_df[~is_pareto][y_metric],
              c=COLORS['gray'], s=50, alpha=0.4,
              label='Dominated', edgecolors='black', linewidths=MDPI_LINE_WIDTH_SECONDARY)

    # Plot Pareto-optimal points
    pareto_df = results_df[is_pareto].sort_values(x_metric)
    ax.scatter(pareto_df[x_metric], pareto_df[y_metric],
              c=COLORS['green'], s=150, marker='*',
              edgecolors='black', linewidth=1.5,
              label='Pareto Optimal', zorder=5)

    # Connect Pareto frontier
    ax.plot(pareto_df[x_metric], pareto_df[y_metric],
           color=COLORS['green'], linestyle='--', alpha=0.7,
           linewidth=MDPI_LINE_WIDTH, zorder=4)

    # Annotate key points
    for _, row in pareto_df.iterrows():
        ax.annotate(row['label'],
                   (row[x_metric], row[y_metric]),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=MDPI_LEGEND_SIZE, alpha=0.8)

    ax.set_xlabel(x_metric.replace('_', ' ').title(), fontweight='bold')
    ax.set_ylabel(y_metric.replace('_', ' ').title(), fontweight='bold')
    ax.set_title('Pareto Frontier: Accuracy vs Efficiency Trade-off', fontweight='bold')
    ax.legend(framealpha=0.95, edgecolor='black')
    apply_mdpi_styling(ax)

    if save_path:
        save_figure(fig, save_path)
    else:
        plt.show()

    plt.close(fig)


def plot_control_effort_distributions(results_df, save_path=None):
    """Generate Figure 6: Control effort distributions (MDPI quality).

    Shows violin plots of control efforts across configurations.

    Args:
        results_df: DataFrame with control effort metrics
        save_path: Output path
    """
    fig, axes = setup_figure(nrows=1, ncols=2, figsize=(10, 4))

    # Add panel labels
    add_panel_labels(axes)

    # Acceleration effort
    ax = axes[0]
    parts = ax.violinplot([results_df['mean_acc_effort'],
                           results_df['max_acc_effort']],
                          positions=[1, 2], widths=0.7,
                          showmeans=True, showmedians=True)
    for pc in parts['bodies']:
        pc.set_facecolor(COLORS['blue'])
        pc.set_alpha(0.7)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['Mean', 'Max'])
    ax.set_ylabel('Acceleration Effort (m/s²)', fontweight='bold')
    ax.set_title('Acceleration Effort Distribution', fontweight='bold')
    apply_mdpi_styling(ax)

    # Steering effort
    ax = axes[1]
    parts = ax.violinplot([results_df['mean_steer_effort'],
                           results_df['max_steer_effort']],
                          positions=[1, 2], widths=0.7,
                          showmeans=True, showmedians=True)
    for pc in parts['bodies']:
        pc.set_facecolor(COLORS['purple'])
        pc.set_alpha(0.7)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['Mean', 'Max'])
    ax.set_ylabel('Steering Effort (rad)', fontweight='bold')
    ax.set_title('Steering Effort Distribution', fontweight='bold')
    apply_mdpi_styling(ax)

    fig.suptitle('Control Effort Analysis', fontsize=MDPI_FONT_SIZE + 2, fontweight='bold')

    if save_path:
        save_figure(fig, save_path)
    else:
        plt.show()

    plt.close(fig)


if __name__ == '__main__':
    # Example usage and testing
    print("Publication plots module loaded successfully (MDPI-compliant)")
    print(f"MDPI Standards: {MDPI_DPI} DPI, sans-serif fonts, TrueType embedding")
    print("Available functions:")
    print("  - plot_trajectory_tracking()")
    print("  - plot_platform_comparison()")
    print("  - plot_ablation_study()")
    print("  - plot_sensitivity_analysis()")
    print("  - plot_pareto_frontier()")
    print("  - plot_control_effort_distributions()")
    print("  - add_panel_labels()  [NEW: MDPI multi-panel support]")
    print("  - apply_mdpi_styling() [NEW: MDPI grid and spines]")
