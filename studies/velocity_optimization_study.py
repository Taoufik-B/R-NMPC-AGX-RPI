"""
Velocity Optimization Study: 15 m/s Performance Improvements

This study implements and evaluates the recommendations from velocity_limit_comparison.md
to improve NMPC performance at higher speeds (15 m/s target).

Improvements tested:
1. Baseline: Current configuration (v_road_speed_limit = 15 m/s)
2. Increased control bounds (acceleration ±5 m/s², steering rate unchanged)
3. Enhanced PID gains for CARLA throttle control
4. Aerodynamic drag in kinematic model
5. Improved CARLA throttle mapping (higher saturation)
6. Combined: All improvements together

Methodology:
- Run each configuration on straight and roundabout scenarios
- Compare ISS metrics, tracking performance, solver stability
- Generate comparison plots and summary tables

References:
- velocity_limit_comparison.md: Initial analysis at 15 m/s
- model_mismatch_study.py: Base ISS validation framework
"""

import numpy as np
import pandas as pd
import os
import sys
import copy
from scipy import stats

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.config import Config
from utils.history import History, extract_metrics_from_history
from main_nmpc import run
from utils.publication_plots import (setup_figure, save_figure, COLORS,
                                     apply_mdpi_styling, MDPI_DPI)
from utils.logger import get_logger, log_section_header
import matplotlib.pyplot as plt

logger = get_logger(__name__)


class VelocityOptimizationStudy:
    """Manages velocity optimization experiments and analysis."""
    
    def __init__(self, output_dir='results/velocity_optimization', 
                 base_config_path='config/sc_carla_town_03#.yaml'):
        self.output_dir = output_dir
        self.base_config_path = base_config_path
        os.makedirs(output_dir, exist_ok=True)
        
        # Study configurations
        self.configurations = self._define_configurations()
        self.test_scenarios = [
            'sc_carla_town_03_straight_0#010_10',
            'sc_carla_town_03_roundabout_0#010_10',
        ]
        
    def _define_configurations(self):
        """Define all configurations to test."""
        configs = {
            'baseline': {
                'name': 'Baseline (12 m/s)',
                'description': 'Current configuration with v_road_speed_limit=12 (CARLA-safe)',
                'v_road_speed_limit': 12,  # Reduced from 15 for CARLA stability
                'modifications': {},
                'color': COLORS['red']
            },
            'control_bounds': {
                'name': 'Increased Control Bounds',
                'description': 'Acceleration bounds [-5, 5] m/s²',
                'v_road_speed_limit': 12,  # CARLA-safe speed
                'modifications': {
                    'NMPC.externals.vehicle.bounds.u': [[-5, -10], [5, 10]]
                },
                'color': COLORS['blue']
            },
            'pid_tuned': {
                'name': 'Enhanced PID Gains',
                'description': 'Kp=1.2, Ki=0.002 for CARLA',
                'v_road_speed_limit': 12,  # CARLA-safe speed
                'modifications': {
                    'carla_pid_kp': 1.2,
                    'carla_pid_ki': 0.002,
                    'carla_pid_kd': 0.035
                },
                'color': COLORS['green']
            },
            'drag_model': {
                'name': 'Aerodynamic Drag',
                'description': 'Drag force in kinematic model',
                'v_road_speed_limit': 12,  # CARLA-safe speed
                'modifications': {
                    'vehicle_drag_enabled': True,
                    'vehicle_drag_coeff': 0.3,
                    'vehicle_frontal_area': 2.3,
                    'vehicle_mass': 1850
                },
                'color': COLORS['orange']
            },
            'throttle_mapping': {
                'name': 'Improved Throttle Mapping',
                'description': 'CARLA throttle saturation [0, 2.0]',
                'v_road_speed_limit': 12,  # CARLA-safe speed
                'modifications': {
                    'carla_throttle_max': 2.0
                },
                'color': COLORS['purple']
            },
            'carla_optimized': {
                'name': 'CARLA Optimized (PID + Control Bounds)',
                'description': 'Best CARLA improvements: Enhanced PID + Increased Control Bounds',
                'v_road_speed_limit': 12,  # CARLA-safe speed
                'modifications': {
                    'NMPC.externals.vehicle.bounds.u': [[-5, -10], [5, 10]],
                    'carla_pid_kp': 1.2,
                    'carla_pid_ki': 0.002,
                    'carla_pid_kd': 0.035
                },
                'color': COLORS['dark_purple']
            },
            'combined': {
                'name': 'All Improvements',
                'description': 'Combined configuration',
                'v_road_speed_limit': 12,  # CARLA-safe speed
                'modifications': {
                    'NMPC.externals.vehicle.bounds.u': [[-5, -10], [5, 10]],
                    'carla_pid_kp': 1.2,
                    'carla_pid_ki': 0.002,
                    'carla_pid_kd': 0.035,
                    'vehicle_drag_enabled': True,
                    'vehicle_drag_coeff': 0.3,
                    'vehicle_frontal_area': 2.3,
                    'vehicle_mass': 1850,
                    'carla_throttle_max': 2.0
                },
                'color': COLORS['cyan']
            }
        }
        return configs
    
    def run_study(self):
        """Execute the complete velocity optimization study."""
        logger.info("")
        log_section_header(logger, "VELOCITY OPTIMIZATION STUDY - 15 m/s")
        logger.info("  Testing Performance Improvements")
        logger.info("="*70)
        
        results = []
        
        for config_name, config_def in self.configurations.items():
            logger.info("")
            logger.info("="*70)
            logger.info(f"  Configuration: {config_def['name']}")
            logger.info(f"  Description: {config_def['description']}")
            logger.info("="*70)
            
            for scenario in self.test_scenarios:
                logger.info("")
                logger.info(f"Testing scenario: {scenario}")
                
                # Create modified configuration
                scenario_config = self._create_scenario_config(scenario, config_def)
                
                if scenario_config is None:
                    logger.warning(f"Scenario config not found: {scenario}")
                    continue
                
                # Run both simulation and CARLA modes
                base_label = f"{scenario}_{config_name}"
                
                sim_result = self._run_experiment(
                    scenario_config, 
                    f"{base_label}_sim",
                    mode='simulation',
                    config_def=config_def
                )
                
                carla_result = self._run_experiment(
                    scenario_config,
                    f"{base_label}_carla",
                    mode='carla',
                    config_def=config_def
                )
                
                if sim_result:
                    # Extract tracking metrics from simulation
                    sim_metrics = self._extract_simulation_metrics(
                        scenario, config_name, config_def
                    )
                    if sim_metrics:
                        sim_metrics['mode'] = 'simulation'
                        results.append(sim_metrics)
                
                if carla_result:
                    # Extract tracking metrics from CARLA
                    carla_metrics = self._extract_carla_metrics(
                        scenario, config_name, config_def
                    )
                    if carla_metrics:
                        carla_metrics['mode'] = 'carla'
                        results.append(carla_metrics)
        
        # Save results
        results_df = pd.DataFrame(results)
        results_csv = os.path.join(self.output_dir, 'velocity_optimization_results.csv')
        results_df.to_csv(results_csv, index=False)
        logger.info(f"\nSaved results: {results_csv}")
        
        # Generate comparison plots
        self._generate_comparison_plots(results_df)
        
        # Generate summary report
        self._generate_summary_report(results_df)
        
        logger.info("")
        log_section_header(logger, "VELOCITY OPTIMIZATION STUDY COMPLETE")
        logger.info("")
        
        return results_df
    
    def _create_scenario_config(self, scenario, config_def):
        """Create a modified scenario configuration."""
        campaign_cfg = Config(self.base_config_path)
        campaign_id = campaign_cfg.data['id']
        scenario_path = f"config/{campaign_id}/{scenario}.yaml"
        
        if not os.path.exists(scenario_path):
            return None
        
        config = Config(scenario_path)
        
        # Apply modifications
        modifications = config_def.get('modifications', {})
        
        # Handle nested path updates
        for key, value in modifications.items():
            if '.' in key:
                # Config uses dot-notation keys like 'NMPC.externals'
                # Split into dot-notation base and nested path
                # e.g., 'NMPC.externals.vehicle.bounds.u' -> 'NMPC.externals' + ['vehicle', 'bounds', 'u']
                parts = key.split('.')
                
                # Try to find the correct dot-notation base key
                # Check if 'NMPC.externals' exists (most common case)
                if '.'.join(parts[:2]) in config.data:
                    base_key = '.'.join(parts[:2])  # 'NMPC.externals'
                    nested_parts = parts[2:]  # ['vehicle', 'bounds', 'u']
                    
                    current = config.data[base_key]
                    for part in nested_parts[:-1]:
                        if part not in current:
                            current[part] = {}
                        current = current[part]
                    current[nested_parts[-1]] = value
                else:
                    # Fallback: treat as fully nested path
                    current = config.data
                    for part in parts[:-1]:
                        if part not in current:
                            current[part] = {}
                        current = current[part]
                    current[parts[-1]] = value
            else:
                # Top-level key (for custom flags)
                config.data[key] = value
        
        # Always set v_road_speed_limit (stored as global parameter)
        config.data['v_road_speed_limit'] = config_def['v_road_speed_limit']
        
        # Debug: Log if control bounds were modified
        if 'NMPC.externals.vehicle.bounds.u' in modifications:
            actual_bounds = config.data.get('NMPC.externals', {}).get('vehicle', {}).get('bounds', {}).get('u', 'NOT FOUND')
            logger.info(f"  Control bounds modified: {actual_bounds}")
        
        return config
    
    def _run_experiment(self, config, label, mode, config_def):
        """Run a single experiment (simulation or CARLA)."""
        try:
            logger.info(f"Running {mode} mode: {label}")
            
            # Pass config_def for runtime modifications (PID, throttle, drag)
            success = run(config, label=label, mode=mode, 
                         runtime_mods=config_def.get('modifications', {}))
            
            if success:
                logger.info(f"[OK] {mode} completed successfully")
                return True
            else:
                logger.warning(f"[FAIL] {mode} failed or incomplete")
                return False
                
        except Exception as e:
            logger.error(f"Error in {mode}: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _extract_simulation_metrics(self, scenario, config_name, config_def):
        """Extract tracking and solver metrics from simulation history."""
        try:
            # Use the extract_metrics_from_history utility function
            # Label already has _sim suffix from _run_experiment
            label = f"{scenario}_{config_name}_sim"
            metrics = extract_metrics_from_history(scenario, label=label)
            
            # Ensure 'scenario' key exists (extract_metrics_from_history should provide it)
            if 'scenario' not in metrics:
                metrics['scenario'] = scenario
            
            # Add configuration info
            metrics['configuration'] = config_name
            metrics['config_name'] = config_def['name']
            metrics['v_road_speed_limit'] = config_def['v_road_speed_limit']
            
            logger.info(f"  SIM Metrics: CTE={metrics['mean_cross_track_error']:.3f}m, "
                       f"Solver={metrics['mean_solver_time']*1000:.1f}ms")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error extracting simulation metrics: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _extract_carla_metrics(self, scenario, config_name, config_def):
        """Extract tracking and solver metrics from CARLA history."""
        try:
            # Use the extract_metrics_from_history utility function
            # Label already has _carla suffix from _run_experiment
            label = f"{scenario}_{config_name}_carla"
            metrics = extract_metrics_from_history(scenario, label=label)
            
            # Ensure 'scenario' key exists
            if 'scenario' not in metrics:
                metrics['scenario'] = scenario
            
            # Add configuration info
            metrics['configuration'] = config_name
            metrics['config_name'] = config_def['name']
            metrics['v_road_speed_limit'] = config_def['v_road_speed_limit']
            
            logger.info(f"  CARLA Metrics: CTE={metrics['mean_cross_track_error']:.3f}m, "
                       f"Solver={metrics['mean_solver_time']*1000:.1f}ms")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error extracting CARLA metrics: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _compute_comparison_metrics(self, scenario, config_name, config_def):
        """Compute ISS and performance metrics for a configuration."""
        try:
            # Load campaign config to get NMPC parameters
            campaign_cfg = Config(self.base_config_path)
            campaign_id = campaign_cfg.data['id']
            scenario_path = f"config/{campaign_id}/{scenario}.yaml"
            sc_config = Config(scenario_path)
            
            N = sc_config.data['NMPC.internals']['N']
            nstates = sc_config.data['NMPC.internals']['nstates']
            ncontrols = sc_config.data['NMPC.internals']['ncontrols']
            
            # Load histories
            history_sim = History(N, nstates, ncontrols)
            history_carla = History(N, nstates, ncontrols)
            
            sim_label = f"{scenario}_{config_name}_sim"
            carla_label = f"{scenario}_{config_name}_carla"
            
            history_sim.load(scenario, label=sim_label)
            history_carla.load(scenario, label=carla_label)
            
            # Extract state trajectories
            x_sim = history_sim.x[:, 0, :]
            x_carla = history_carla.x[:, 0, :]
            
            min_length = min(x_sim.shape[1], x_carla.shape[1])
            x_sim = x_sim[:, :min_length]
            x_carla = x_carla[:, :min_length]
            
            # Position deviation
            position_deviation = np.linalg.norm(x_sim[0:2, :] - x_carla[0:2, :], axis=0)
            
            # Heading deviation (circular distance)
            heading_deviation = np.abs(np.arctan2(
                np.sin(x_sim[2, :] - x_carla[2, :]),
                np.cos(x_sim[2, :] - x_carla[2, :])
            ))
            
            # Velocity deviation
            velocity_deviation = np.abs(x_sim[3, :] - x_carla[3, :])
            
            # State deviation (weighted norm)
            weights = np.array([1.0, 1.0, 1.0, 1.0, 0.5])[:nstates]
            state_deviation = np.sqrt(np.sum((weights[:, None] * (x_sim - x_carla))**2, axis=0))
            
            # Control deviation
            u_sim = history_sim.u[:, 0, :min_length]
            u_carla = history_carla.u[:, 0, :min_length]
            control_deviation = np.linalg.norm(u_sim - u_carla, axis=0)
            
            # ISS gain
            max_state_dev = np.max(state_deviation)
            max_control_dev = np.max(control_deviation)
            iss_gain = max_state_dev / (max_control_dev + 1e-6)
            
            # Boundedness check
            time_indices = np.arange(len(state_deviation))
            if len(time_indices) > 10:
                slope, _, _, p_value, _ = stats.linregress(time_indices, state_deviation)
                is_bounded = (p_value > 0.05) or (slope < 0.01)
            else:
                is_bounded = True
            
            # Solver performance
            solver_times = history_sim.tproc[1, 0, :]
            mean_solver_time = np.mean(solver_times)
            max_solver_time = np.max(solver_times)
            solver_failures = np.sum(solver_times > 1.0)  # Timeouts
            
            metrics = {
                'scenario': scenario,
                'configuration': config_name,
                'config_name': config_def['name'],
                'max_position_deviation': float(np.max(position_deviation)),
                'mean_position_deviation': float(np.mean(position_deviation)),
                'std_position_deviation': float(np.std(position_deviation)),
                'max_velocity_deviation': float(np.max(velocity_deviation)),
                'mean_velocity_deviation': float(np.mean(velocity_deviation)),
                'std_velocity_deviation': float(np.std(velocity_deviation)),
                'max_heading_deviation': float(np.max(heading_deviation)),
                'mean_heading_deviation': float(np.mean(heading_deviation)),
                'max_state_deviation': float(max_state_dev),
                'mean_state_deviation': float(np.mean(state_deviation)),
                'iss_gain': float(iss_gain),
                'deviation_bounded': bool(is_bounded),
                'trajectory_length': int(min_length),
                'mean_solver_time_ms': float(mean_solver_time * 1000),
                'max_solver_time_ms': float(max_solver_time * 1000),
                'solver_failures': int(solver_failures)
            }
            
            logger.info(f"  Metrics computed: ISS gain={iss_gain:.2f}, "
                       f"Mean pos dev={np.mean(position_deviation):.3f}m, "
                       f"Bounded={is_bounded}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error computing metrics: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _generate_comparison_plots(self, results_df):
        """Generate comparison plots across configurations."""
        logger.info("")
        logger.info("Generating comparison plots...")
        
        # Check if dataframe is empty or missing 'scenario' column
        if results_df.empty:
            logger.warning("No results to plot - dataframe is empty")
            return
        
        if 'scenario' not in results_df.columns:
            logger.error(f"Missing 'scenario' column. Available columns: {list(results_df.columns)}")
            return
        
        # Group by scenario
        scenarios = results_df['scenario'].unique()
        
        for scenario in scenarios:
            scenario_data = results_df[results_df['scenario'] == scenario]
            self._plot_scenario_comparison(scenario_data, scenario)
        
        # Overall summary
        self._plot_overall_summary(results_df)
    
    def _plot_scenario_comparison(self, data, scenario):
        """Generate comparison plots for a specific scenario (simulation metrics only)."""
        try:
            fig, axes = setup_figure(nrows=2, ncols=2, figsize=(12, 10))
            
            configs = data['configuration'].values
            config_names = data['config_name'].values
            x_pos = np.arange(len(configs))
            colors = [self.configurations[c]['color'] for c in configs]
            
            # 1. Cross-track error (CTE)
            ax = axes[0, 0]
            means = data['mean_cross_track_error'].values * 100  # Convert to cm
            bars = ax.bar(x_pos, means, color=colors, alpha=0.7)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(config_names, rotation=45, ha='right')
            ax.set_ylabel('Cross-Track Error (cm)')
            ax.set_title('Mean CTE')
            ax.grid(True, alpha=0.3, axis='y')
            
            # 2. Heading error  
            ax = axes[0, 1]
            means = data['mean_yaw_error'].values * 57.2958  # Convert to degrees
            bars = ax.bar(x_pos, means, color=colors, alpha=0.7)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(config_names, rotation=45, ha='right')
            ax.set_ylabel('Heading Error (deg)')
            ax.set_title('Mean Heading Error')
            ax.grid(True, alpha=0.3, axis='y')
            
            # 3. Solver performance (mean)
            ax = axes[1, 0]
            means = data['mean_solver_time'].values * 1000  # Convert to ms
            bars = ax.bar(x_pos, means, color=colors, alpha=0.7)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(config_names, rotation=45, ha='right')
            ax.set_ylabel('Solver Time (ms)')
            ax.set_title('Mean Solver Time')
            ax.grid(True, alpha=0.3, axis='y')
            ax.axhline(100, color='red', linestyle='--', alpha=0.3, label='100Hz limit')
            ax.legend()
            
            # 4. Max solver time
            ax = axes[1, 1]
            maxs = data['max_solver_time'].values * 1000  # Convert to ms
            bars = ax.bar(x_pos, maxs, color=colors, alpha=0.7)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(config_names, rotation=45, ha='right')
            ax.set_ylabel('Max Solver Time (ms)')
            ax.set_title('Peak Solver Time')
            ax.grid(True, alpha=0.3, axis='y')
            ax.axhline(100, color='red', linestyle='--', alpha=0.3, label='100Hz limit')
            ax.legend()
            
            fig.suptitle(f'Velocity Optimization Study: {scenario}',
                        fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            save_path = os.path.join(self.output_dir, f'comparison_{scenario}')
            save_figure(fig, save_path)
            logger.info(f"Saved: {save_path}.pdf")
        except Exception as e:
            logger.warning(f"Could not generate plots for {scenario}: {e}")
    
    def _plot_overall_summary(self, results_df):
        """Generate overall summary plot (simulation metrics only)."""
        try:
            logger.info("Generating overall summary plot...")
            fig, ax = setup_figure(nrows=1, ncols=1, figsize=(12, 8))
            
            # Group by configuration and compute means across scenarios
            summary = results_df.groupby('configuration').agg({
                'mean_cross_track_error': 'mean',
                'mean_yaw_error': 'mean',
                'mean_solver_time': 'mean',
            }).reset_index()
            
            configs = summary['configuration'].values
            config_names = [self.configurations[c]['name'] for c in configs]
            colors = [self.configurations[c]['color'] for c in configs]
            x_pos = np.arange(len(configs))
            
            # Plot CTE and solver time side by side
            ax1 = ax
            ax1.bar(x_pos - 0.2, summary['mean_cross_track_error'].values * 100, 
                   width=0.4, color=colors, alpha=0.7, label='CTE (cm)')
            ax1.set_ylabel('Cross-Track Error (cm)', color='C0')
            ax1.tick_params(axis='y', labelcolor='C0')
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(config_names, rotation=45, ha='right')
            ax1.grid(True, alpha=0.3, axis='y')
            
            # Second axis for solver time
            ax2 = ax1.twinx()
            ax2.bar(x_pos + 0.2, summary['mean_solver_time'].values * 1000,
                   width=0.4, color='gray', alpha=0.5, label='Solver (ms)')
            ax2.set_ylabel('Solver Time (ms)', color='gray')
            ax2.tick_params(axis='y', labelcolor='gray')
            ax2.axhline(100, color='red', linestyle='--', alpha=0.3)
            
            ax1.set_title('Overall Performance Summary (Average Across Scenarios)')
            fig.tight_layout()
            
            save_path = os.path.join(self.output_dir, 'overall_summary')
            save_figure(fig, save_path)
            logger.info(f"Saved: {save_path}.pdf")
        except Exception as e:
            logger.warning(f"Could not generate overall summary plot: {e}")
        ax.set_title('ISS Boundedness Success Rate')
        ax.set_ylim([0, 105])
        ax.axhline(100, color='green', linestyle='--', alpha=0.5, label='Target')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend()
        
        fig.suptitle('Velocity Optimization Study: Overall Summary',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, 'overall_summary')
        save_figure(fig, save_path)
        logger.info(f"Saved: {save_path}.pdf")
    
    def _generate_summary_report(self, results_df):
        """Generate markdown summary report."""
        report_path = os.path.join(self.output_dir, 'optimization_study_report.md')
        
        with open(report_path, 'w') as f:
            f.write("# Velocity Optimization Study Report\n\n")
            f.write("## Study Overview\n\n")
            f.write("This study evaluates performance improvements for NMPC at 15 m/s ")
            f.write("by implementing recommendations from velocity_limit_comparison.md.\n\n")
            
            f.write("## Configurations Tested\n\n")
            for config_name, config_def in self.configurations.items():
                f.write(f"### {config_def['name']}\n")
                f.write(f"- **Description**: {config_def['description']}\n")
                f.write(f"- **Modifications**: {config_def.get('modifications', 'None')}\n\n")
            
            f.write("## Results Summary\n\n")
            
            f.write("### Performance Metrics by Configuration\n\n")
            f.write("| Configuration | CTE (cm) | Heading (deg) | Solver (ms) |\n")
            f.write("|---------------|----------|---------------|-------------|\n")
            
            for config_name in self.configurations.keys():
                if config_name not in results_df['configuration'].values:
                    continue
                    
                config_data = results_df[results_df['configuration'] == config_name]
                cte_mean = config_data['mean_cross_track_error'].mean() * 100  # Convert to cm
                heading_mean = config_data['mean_yaw_error'].mean() * 57.2958  # Convert to degrees
                solver_mean = config_data['mean_solver_time'].mean() * 1000  # Convert to ms
                total_count = len(config_data)
                
                f.write(f"| {self.configurations[config_name]['name']} | "
                       f"{cte_mean:.2f} | {heading_mean:.2f} | {solver_mean:.2f} |\n")
            
            f.write("\n## Improvement Analysis\n\n")
            
            # Calculate improvements vs baseline
            baseline_data = results_df[results_df['configuration'] == 'baseline']
            if len(baseline_data) > 0:
                baseline_cte = baseline_data['mean_cross_track_error'].mean()
                baseline_heading = baseline_data['mean_yaw_error'].mean()
                baseline_solver = baseline_data['mean_solver_time'].mean()
                
                f.write("### Improvements vs Baseline\n\n")
                f.write("| Configuration | CTE Δ | Heading Δ | Solver Δ |\n")
                f.write("|---------------|-------|-----------|----------|\n")
                
                for config_name in self.configurations.keys():
                    if config_name == 'baseline' or config_name not in results_df['configuration'].values:
                        continue
                    
                    config_data = results_df[results_df['configuration'] == config_name]
                    cte_improvement = (baseline_cte - config_data['mean_cross_track_error'].mean()) / baseline_cte * 100
                    heading_improvement = (baseline_heading - config_data['mean_yaw_error'].mean()) / baseline_heading * 100
                    solver_improvement = (baseline_solver - config_data['mean_solver_time'].mean()) / baseline_solver * 100
                    
                    f.write(f"| {self.configurations[config_name]['name']} | "
                           f"{cte_improvement:+.1f}% | {heading_improvement:+.1f}% | {solver_improvement:+.1f}% |\n")
            
            f.write("\n## Conclusions\n\n")
            f.write("*To be completed after reviewing results*\n\n")
            
            f.write("---\n")
            f.write(f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        logger.info(f"Saved report: {report_path}")


def main():
    """Run the velocity optimization study."""
    study = VelocityOptimizationStudy()
    results = study.run_study()
    
    logger.info("")
    logger.info("Study complete! Results saved to:")
    logger.info(f"  - {study.output_dir}/velocity_optimization_results.csv")
    logger.info(f"  - {study.output_dir}/optimization_study_report.md")
    logger.info(f"  - {study.output_dir}/comparison_*.pdf")
    logger.info(f"  - {study.output_dir}/overall_summary.pdf")
    
    return results


if __name__ == '__main__':
    main()
