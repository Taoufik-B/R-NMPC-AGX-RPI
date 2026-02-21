"""
Unified NMPC Main Runner
Supports both standalone simulation and CARLA hardware-in-the-loop

Usage:
    # Standalone simulation (fast, no visualization)
    python main_nmpc.py --config sc_carla_town_03#.yaml --mode simulation
    
    # CARLA simulation (realistic physics + 3D visualization)
    python main_nmpc.py --config sc_carla_town_03#.yaml --mode carla
    
    # Run specific scenario
    python main_nmpc.py --scenario sc_carla_town_03_straight_0#010_10 --mode simulation
    
    # Run with studies (ablation/sensitivity)
    python main_nmpc.py --config sc_carla_town_03#.yaml --study ablation --mode simulation
"""

import argparse
import logging
from casadi import *
from time import time
import numpy as np
import os
import copy
import itertools
import pandas as pd

# Internal modules imports
from model.vehicle import KinematicBicycleModel
from controller.nmpc_controller import NMPC
from utils.history import History, extract_metrics_from_history
from utils.config import Config
from utils.trajectory import ReferenceTrajectory
from utils.visualization import plot_simulate
from utils.logger import get_logger, setup_logging, log_section_header, log_metrics


def run(config, label=None, mode='simulation', disturbance_config=None, runtime_mods=None, curvature_error=0.0, model_error=0.0, sensor_noise=0.0):
    """
    Execute a single NMPC simulation based on a scenario configuration.

    Args:
        config: Configuration object
        label: Optional label for saving results
        mode: 'simulation' or 'carla' - determines execution mode
        disturbance_config: Optional dictionary for disturbance injection:
            - enabled: bool
            - type: 'gaussian', 'bounded', 'sinusoidal'
            - magnitude: float
            - frequency: float (for sinusoidal)
            - apply_to: 'input', 'output', 'both'
        runtime_mods: Optional dictionary for runtime modifications:
            - carla_pid_kp, carla_pid_ki, carla_pid_kd: PID gains
            - carla_throttle_max: Throttle saturation limit
            - vehicle_drag_enabled, vehicle_drag_coeff, etc.: Drag parameters
        curvature_error: Curvature estimation error magnitude ε_κ (m^-1) for Experiment 1a
        model_error: Model mismatch percentage for Experiment 1b (e.g., 5.0 = 5% error)
        sensor_noise: Sensor noise standard deviation σ (m) for Experiment 1c

    High-level steps:
    - Read scenario and NMPC parameters from the configuration object.
    - Initialize model, trajectory and NMPC solver.
    - Optionally attach CARLA simulator (if mode='carla').
    - Loop: get reference waypoints, compute control with NMPC, apply first control step,
      update history and termination conditions.
    - Save history and export figures when done.
    """
    logger = get_logger(__name__)

    # Extract top-level scenario parameters
    SCENARIO_id = config.data['id']
    SCENARIO_OBJ = config.data['objective']
    NMPC_internals = config.data['NMPC.internals']
    NMPC_externals = config.data['NMPC.externals']
    VEHICULE_model = config.data['NMPC.externals']['vehicle']
    PATH_data = config.data['NMPC.environment']['trajectory']
    CARLA_map = config.data['NMPC.environment'].get('world_map', 'Town03_Opt')
    FIGURE_Export = config.data['NMPC.environment'].get('figure_export', False)

    # Override CARLA setting based on mode
    CARLA_simu = (mode == 'carla')
    
    # Apply N and dT overrides from runtime_mods BEFORE extracting them
    # (These must be updated before History object creation)
    if runtime_mods:
        if 'N' in runtime_mods:
            NMPC_internals['N'] = runtime_mods['N']
        if 'dT' in runtime_mods:
            NMPC_internals['dT'] = runtime_mods['dT']

    # NMPC dimensions and horizon (now with potential overrides applied)
    N_STATES = NMPC_internals['nstates']
    N_CONTROLS = NMPC_internals['ncontrols']
    N = NMPC_internals['N']
    dT = NMPC_internals['dT']

    logger.info("")
    log_section_header(logger, f"NMPC SIMULATION - Mode: {mode.upper()}")
    logger.info(f"Scenario: {SCENARIO_id}")
    logger.info(f"Objective: {SCENARIO_OBJ}")
    logger.info(f"Horizon N={N}, Timestep dT={dT}s")
    if label:
        logger.info(f"Label: {label}")
    
    # Log ISS experiments if active
    if curvature_error > 0.0:
        logger.info(f"ISS Experiment 1a: Curvature error ε_κ={curvature_error:.3f} m^-1")
    if model_error > 0.0:
        logger.info(f"ISS Experiment 1b: Model error δ={model_error:.1f}%")
    if sensor_noise > 0.0:
        logger.info(f"ISS Experiment 1c: Sensor noise σ={sensor_noise:.3f} m")
    
    logger.info("="*70)
    logger.info("")

    # Prepare history and reference trajectory objects
    history = History(N, N_STATES, N_CONTROLS)
    path = ReferenceTrajectory(**PATH_data)
    
    # Apply runtime modifications to vehicle model if provided
    vehicle_config = VEHICULE_model.copy()
    
    # Create base configuration (apply runtime mods to both true and controller models)
    if runtime_mods:
        if 'vehicle_drag_enabled' in runtime_mods:
            vehicle_config['drag_enabled'] = runtime_mods['vehicle_drag_enabled']
        if 'vehicle_drag_coeff' in runtime_mods:
            vehicle_config['C_d'] = runtime_mods['vehicle_drag_coeff']
        if 'vehicle_frontal_area' in runtime_mods:
            vehicle_config['A'] = runtime_mods['vehicle_frontal_area']
        if 'vehicle_mass' in runtime_mods:
            vehicle_config['mass'] = runtime_mods['vehicle_mass']
        
        # Apply control constraint overrides
        if 'delta_max' in runtime_mods or 'delta_rate_max' in runtime_mods or 'a_max' in runtime_mods:
            bounds = vehicle_config.get('bounds', {})
            
            # Update state bounds (steering angle is at index 4)
            if 'delta_max' in runtime_mods:
                delta_max = runtime_mods['delta_max']
                if 'x' in bounds:
                    bounds['x'][0][4] = -delta_max  # Lower bound
                    bounds['x'][1][4] = delta_max   # Upper bound
            
            # Update control bounds (acceleration at index 0, steering rate at index 1)
            if 'a_max' in runtime_mods:
                a_max = runtime_mods['a_max']
                if 'u' in bounds:
                    bounds['u'][0][0] = -a_max  # Lower bound
                    bounds['u'][1][0] = a_max   # Upper bound
            
            if 'delta_rate_max' in runtime_mods:
                delta_rate_max = runtime_mods['delta_rate_max']
                if 'u' in bounds:
                    bounds['u'][0][1] = -delta_rate_max  # Lower bound
                    bounds['u'][1][1] = delta_rate_max   # Upper bound
            
            vehicle_config['bounds'] = bounds
    
    # Experiment 1b: Create separate models for controller and plant
    # TRUE MODEL (for simulation/plant) - uses original parameters
    vehicle_config_true = vehicle_config.copy()
    dae_true = KinematicBicycleModel(vehicle_config_true)
    
    # CONTROLLER MODEL (for NMPC) - may have model error injected
    if model_error != 0.0:
        error_factor = 1.0 + (model_error / 100.0)
        logger.info(f"Injecting model mismatch: {model_error:.1f}% error (factor={error_factor:.3f})")
        logger.info(f"  Controller will use WRONG model with {model_error:.1f}% error")
        logger.info(f"  Plant will use TRUE model (no error)")
        
        # Create controller config with error
        vehicle_config_controller = vehicle_config.copy()
        
        # Apply error to wheelbase components (Lr and L)
        # Note: The kinematic bicycle model uses Lr (rear axle to CoG) and L (wheelbase)
        if 'Lr' in vehicle_config_controller:
            original_Lr = vehicle_config_controller['Lr']
            vehicle_config_controller['Lr'] = original_Lr * error_factor
            logger.info(f"  Controller Lr: {original_Lr:.4f} → {vehicle_config_controller['Lr']:.4f} m")
        if 'L' in vehicle_config_controller:
            original_L = vehicle_config_controller['L']
            vehicle_config_controller['L'] = original_L * error_factor
            logger.info(f"  Controller L: {original_L:.4f} → {vehicle_config_controller['L']:.4f} m")
        
        dae_controller = KinematicBicycleModel(vehicle_config_controller)
    else:
        # No model error - controller and plant use same true model
        vehicle_config_controller = vehicle_config_true
        dae_controller = dae_true
    
    # Use controller model for NMPC (the one with potential error)
    dae = dae_controller

    # Initial extended state (inject zeros for controls' placeholders)
    x0_res = vertcat(path.x0, 0, 0)

    # Copy NMPC internals (remove label before passing to NMPC constructor)
    NMPC_internals = NMPC_internals.copy()
    nmpc_label = NMPC_internals.pop('label', None)
    
    # Apply runtime modifications if provided
    if runtime_mods:
        # Curvature-related parameters
        if 'lambda_kappa' in runtime_mods:
            NMPC_internals['lambda_kappa'] = runtime_mods['lambda_kappa']
        if 'kappa_crit' in runtime_mods:
            NMPC_internals['kappa_crit'] = runtime_mods['kappa_crit']
        if 'hard_constraint' in runtime_mods:
            NMPC_internals['hard_constraint'] = runtime_mods['hard_constraint']
        if 'a_lat_max' in runtime_mods:
            NMPC_internals['a_lat_max'] = runtime_mods['a_lat_max']
        
        # Note: N and dT are already applied earlier (before History creation)
        # No need to update them again here
        
        # Weight parameters (modify Q and R matrices)
        # Make a copy to avoid modifying the original lists
        Q = list(NMPC_internals.get('Q', [125, 125, 6, 6, 0]))
        R = list(NMPC_internals.get('R', [125, 25]))
        
        weight_modified = False
        if 'Q_v' in runtime_mods:
            Q[3] = runtime_mods['Q_v']  # Velocity weight (index 3)
            weight_modified = True
        if 'Q_xy' in runtime_mods:
            Q[0] = Q[1] = runtime_mods['Q_xy']  # Position weights (indices 0, 1)
            weight_modified = True
        if 'Q_psi' in runtime_mods:
            Q[2] = runtime_mods['Q_psi']  # Heading weight (index 2)
            weight_modified = True
        if 'R_a' in runtime_mods:
            R[0] = runtime_mods['R_a']  # Acceleration weight (index 0)
            weight_modified = True
        if 'R_delta' in runtime_mods:
            R[1] = runtime_mods['R_delta']  # Steering rate weight (index 1)
            weight_modified = True
        
        # Only update if something was modified
        if weight_modified:
            NMPC_internals['Q'] = Q
            NMPC_internals['R'] = R
            logger.info(f"Controller weights modified:")
            logger.info(f"   Q = {Q} (state penalties)")
            logger.info(f"   R = {R} (control penalties)")
    
    # Pass both controller model and true model to NMPC
    # Controller uses dae (possibly with error), simulation uses dae_true
    nmpc = NMPC(dae, x0_res, dae_true=dae_true, **NMPC_internals)

    # Setup execution mode: CARLA or Standalone
    # Check if disturbance injection is enabled
    disturbance_enabled = disturbance_config and disturbance_config.get('enabled', False)

    if CARLA_simu:
        logger.info("Initializing CARLA Simulator...")
        try:
            from simu.carla_simu import Simulation
            sim = Simulation(map_name=CARLA_map)
            
            # Apply runtime modifications to CARLA simulator if provided
            if runtime_mods:
                sim.apply_runtime_modifications(runtime_mods)
                logger.info(f"Applied runtime modifications to CARLA")
            
            sim.setup(nmpc, path.x0, path.path)

            # Choose run_step function based on disturbance mode
            if disturbance_enabled:
                logger.info(f"CARLA mode with DISTURBANCE injection enabled:")
                logger.info(f"  Type: {disturbance_config['type']}")
                logger.info(f"  Magnitude: {disturbance_config['magnitude']}")
                logger.info(f"  Apply to: {disturbance_config.get('apply_to', 'input')}")
                simu_run_step = lambda X, u, p_x, t=0, distance_to_goal=None: sim.run_disturbed_step(X, u, p_x, disturbance_config, t)
            else:
                simu_run_step = sim.run_step

            logger.info("CARLA connected and ready")
        except ImportError:
            logger.error("CARLA simulation requested but simu.carla_simu not found")
            exit(1)

        except Exception as e:
            logger.error(f"Failed to initialize CARLA: {e}")
            exit(1)
    else:
        logger.info("Using Standalone Simulation (kinematic model)")

        # Choose run_step function based on disturbance mode
        if disturbance_enabled:
            logger.info(f"Simulation mode with DISTURBANCE injection enabled:")
            logger.info(f"  Type: {disturbance_config['type']}")
            logger.info(f"  Magnitude: {disturbance_config['magnitude']}")
            logger.info(f"  Apply to: {disturbance_config.get('apply_to', 'input')}")
            simu_run_step = lambda X, u, p_x, t=0, distance_to_goal=None: nmpc.run_disturbed_step(X, u, p_x, disturbance_config, t)
        else:
            simu_run_step = nmpc.run_step

    # Build initial references and guesses for the solver
    reference = path.get_reference()
    t = []
    mpciter = 0
    t0 = dT
    distance_s = 0.0
    v = 0.1
    a_lat_max = 3
    # Get v_road_speed_limit from config or runtime_mods
    v_road_speed_limit_original = config.data.get('v_road_speed_limit', 15)  # speed limit (m/s)
    if runtime_mods and 'v_road_speed_limit' in runtime_mods:
        v_road_speed_limit_original = runtime_mods['v_road_speed_limit']
    
    # Adaptive velocity settings
    v_road_speed_limit = v_road_speed_limit_original
    v_min_limit = 5.0  # Minimum speed limit (m/s)
    v_reduction_step = 1.0  # Reduce by 1 m/s on infeasibility
    infeasibility_counter = 0
    max_consecutive_infeasibilities = 3
    
    acc = NMPC_externals['u_ref'][0]
    xi = NMPC_externals['u_ref'][1]
    d = 1

    x_init = vertcat(path.x0, v, 0)
    u_init = vertcat(acc, xi)

    # Replicate initial guesses across the prediction horizon
    x_init = repmat(x_init, 1, N+1)
    u_init = repmat(u_init, 1, N)

    logger.info("Initial state:")
    logger.info(f"  Position: ({float(path.x0[0]):.2f}, {float(path.x0[1]):.2f})")
    logger.info(f"  Heading: {float(path.x0[2]):.3f} rad")
    logger.info(f"  Velocity: {v:.2f} m/s")
    logger.info("\nGoal state:")
    logger.info(f"  Position: ({float(path.xs[0]):.2f}, {float(path.xs[1]):.2f})")
    logger.info(f"  Path length: {path.distance[-1]:.2f} m\n")

    X0 = x_init
    v_agent = v
    x_next = x0_res.T
    dist_init = 1
    p_u_ref = np.ndarray((2, N))
    p_u_ref[:, :] = 0
    u_opt = u_init

    # Counters to detect if vehicle gets stuck (low velocity for many consecutive iterations)
    stuck_counter = 0
    stuck_limit = 5  # consecutive iterations threshold

    # Maximum iterations safety limit
    max_iterations = 2000

    try:
        # Main control loop
        while mpciter < max_iterations:
            if mpciter % 10 == 0:
                logger.info("")
                logger.info("─"*70)
                logger.info(f"Iter {mpciter:4d} | t={t0*mpciter:7.2f}s | s={distance_s:7.2f}m | v={v_agent:6.2f}m/s")
                logger.info("─"*70)

            t.append(t0 * mpciter)

            # ============= DECELERATION ZONE LOGIC =============
            # Smoothly reduce target velocity as approaching goal to prevent oscillation
            # Calculate distance using numpy arrays for consistent dimensions
            goal_pos = np.array([path.xs[0], path.xs[1]]).reshape(2, 1)
            curr_pos = np.array([float(x_next[0]), float(x_next[1])]).reshape(2, 1)
            distance_to_goal = float(norm_2(goal_pos - curr_pos))
            v_target_adjusted = v_road_speed_limit
            
            # IMPROVED: Adaptive deceleration zone based on path length
            # Use 10% of total path length or 20m minimum, 50m maximum
            path_length = path.distance[-1]
            decel_zone_distance = np.clip(0.1 * path_length, 20.0, 50.0)
            
            if distance_to_goal < decel_zone_distance:
                # Exponential deceleration with minimum speed to ensure smooth approach
                # Minimum speed: 2 m/s for long paths (>200m), 1.5 m/s for medium, 1.0 m/s for short
                min_speed_ratio = 1.0 / v_road_speed_limit if path_length < 100 else \
                                 1.5 / v_road_speed_limit if path_length < 200 else \
                                 2.0 / v_road_speed_limit
                
                decel_factor = max(min_speed_ratio, (distance_to_goal / decel_zone_distance) ** 1.5)
                v_target_adjusted = v_road_speed_limit * decel_factor
                
                if mpciter % 10 == 0:  # Log occasionally to monitor deceleration
                    logger.info(f"Decel zone: dist={distance_to_goal:.1f}m, "
                               f"zone={decel_zone_distance:.0f}m, v_target={v_target_adjusted:.2f}m/s")
            # ===================================================

            # Get next reference waypoints along the trajectory for the upcoming horizon
            if mpciter % 10 == 0:
                logger.debug("Computing reference waypoints...")

            # Determine if curvature-aware velocity adaptation should be used
            # This controls the feedforward velocity planning in the reference trajectory
            use_curvature_adaptation = runtime_mods.get('use_curvature_adaptation', True)

            p_x_ref = path.get_next_wps(distance_s, v, v_agent, dT, N, a_lat_max, v_target_adjusted,
                                       curvature_error=curvature_error,
                                       use_curvature_adaptation=use_curvature_adaptation)

            # Compute optimal control sequence from NMPC
            if mpciter % 10 == 0:
                logger.debug("Solving NMPC optimization...")
            
            try:
                sol, iter_count, t_proc_total = nmpc.compute_control(X0, u_opt, p_x_ref, p_u_ref)
                
                # Extract solution from solver
                u_opt = sol.value(nmpc.U)
                X0_predicted = sol.value(nmpc.X)  # Store predicted trajectory
                
                # Reset infeasibility counter on success
                infeasibility_counter = 0
                
            except RuntimeError as e:
                # Check if it's an infeasibility error
                if "Infeasible_Problem_Detected" in str(e):
                    infeasibility_counter += 1
                    logger.warning(f"Solver infeasibility detected (count: {infeasibility_counter}/{max_consecutive_infeasibilities})")
                    
                    # If too many consecutive infeasibilities, reduce speed limit
                    if infeasibility_counter >= max_consecutive_infeasibilities:
                        old_limit = v_road_speed_limit
                        v_road_speed_limit = max(v_min_limit, v_road_speed_limit - v_reduction_step)
                        
                        if v_road_speed_limit < old_limit:
                            logger.warning(f"Adaptive velocity: Reducing speed limit from {old_limit:.1f} to {v_road_speed_limit:.1f} m/s")
                            infeasibility_counter = 0  # Reset counter after adaptation
                        else:
                            logger.error(f"Already at minimum speed limit ({v_min_limit} m/s), cannot reduce further")
                            raise  # Re-raise if we can't adapt anymore
                    
                    # Use previous solution and continue (graceful degradation)
                    logger.info("Using previous control solution")
                    # Keep u_opt and X0 from previous iteration
                    iter_count = 0
                    t_proc_total = 0.0
                else:
                    # Other RuntimeError, re-raise
                    raise

            # Retrieve predicted trajectories and inputs as stored by the solver
            # NOTE: P_x[0] contains actual state (from update_mpc), P_x[1:] contains reference waypoints
            p_x = sol.value(nmpc.P_x)
            p_u = sol.value(nmpc.P_u)

            # Distance between final predicted state and last reference waypoint (used for termination)
            dist_init = norm_2(X0_predicted[0:2, -1] - p_x[0:2, -1])

            # Store iteration timing and iteration count
            tproc = vertcat(iter_count, t_proc_total)

            # Append the solver results to history
            # P_x contains [actual_state, ref1, ref2, ..., refN], so disturbance metrics must skip P_x[:,0,:]
            history.add(X0_predicted, u_opt, p_x, p_u, tproc)

            if mpciter % 10 == 0:
                logger.info(f"  Solver: {iter_count} iterations, {t_proc_total*1000:.2f}ms")
                logger.info(f"  Tracking error: {float(dist_init):.3f}m")

            # Apply the first control action: either to CARLA or to the internal simulation stepper
            # Pass time parameter for time-varying disturbances and distance_to_goal for holding brake
            current_time = t0 * mpciter

            if CARLA_simu:
                if disturbance_enabled:
                    x_next, throttle, brake, acc_measured = simu_run_step(X0_predicted, u_opt, p_x, t=current_time, distance_to_goal=distance_to_goal)
                else:
                    x_next, throttle, brake, acc_measured = simu_run_step(X0_predicted, u_opt, p_x, distance_to_goal=distance_to_goal)
                # Convert x_next to numpy array if it's a list
                if isinstance(x_next, (list, tuple)):
                    x_next = np.array(x_next).flatten()
                carla_measure = vertcat(throttle, brake, acc_measured)
                history.add_measurement(carla_measure)
            else:
                if disturbance_enabled:
                    x_next = simu_run_step(X0_predicted, u_opt, p_x, t=current_time)
                else:
                    x_next = simu_run_step(X0_predicted, u_opt, p_x)
            
            # Ensure x_next is a numpy array for consistent handling
            if not isinstance(x_next, np.ndarray):
                x_next = np.array(x_next).flatten()
            
            # Experiment 1c: Inject sensor noise on state measurements
            if sensor_noise > 0.0:
                # Add Gaussian noise to position (x, y) and heading (ψ)
                noise = np.random.normal(0, sensor_noise, 3)
                x_next[0] += noise[0]  # x position
                x_next[1] += noise[1]  # y position
                x_next[2] += noise[2]  # heading (using same σ)
            
            # Update actual measured state in history (p_x[:,0,:] should be actual, not predicted)
            history.update_actual_state(x_next)
            
            # [OK] FIX: Feed actual measurement (with noise if any) back to MPC for next iteration
            # Use predicted trajectory but replace initial state with actual noisy measurement
            # This ensures controller experiences sensor noise in closed-loop feedback
            X0 = X0_predicted.copy()
            # Replace each element of first column with corresponding element from x_next
            for i in range(x_next.shape[0]):
                X0[i, 0] = x_next[i]

            # Update traveled distance and vehicle velocity
            v_agent = float(x_next[3])
            v = v_agent
            distance_s += v_agent * dT

            # Distance from current position to the final goal of the path
            # Calculate distance using numpy arrays for consistent dimensions
            goal_pos = np.array([path.xs[0], path.xs[1]]).reshape(2, 1)
            curr_pos = np.array([float(x_next[0]), float(x_next[1])]).reshape(2, 1)
            distance_to_end = float(norm_2(goal_pos - curr_pos))

            if mpciter % 10 == 0:
                logger.info(f"  Current position: ({float(x_next[0]):.2f}, {float(x_next[1]):.2f})")
                logger.info(f"  Distance to goal: {float(distance_to_end):.2f}m")

            # Termination conditions
            # SUCCESS: Goal reached with clean stop (close to goal AND nearly stopped)
            if distance_to_end < 1e-2 and v_agent < 0.5:
                logger.info("")
                log_section_header(logger, "SUCCESS: Goal reached with clean stop!")
                logger.info(f"  Target distance: {path.distance[-1]:.2f}m")
                logger.info(f"  Traveled distance: {distance_s:.2f}m")
                logger.info(f"  Final velocity: {v_agent:.2f}m/s")
                logger.info(f"  Error: {abs(distance_s - path.distance[-1]):.2f}m")
                logger.info("="*70)
                logger.info("")
                break

            if v_agent < 1e-4:
                logger.warning("Vehicle stopped (v ≈ 0)")

            # Path completed: terminate when we've traveled past the target distance
            # Simplified to match sc.2 behavior
            if distance_s > path.distance[-1]:
                logger.info("")
                log_section_header(logger, "Path completed")
                logger.info(f"  Target distance: {path.distance[-1]:.2f}m")
                logger.info(f"  Traveled distance: {distance_s:.2f}m")
                logger.info("="*70)
                logger.info("")
                break

            # Stuck detection: increment counter when agent speed is very low
            if v_agent < 2e-1:
                stuck_counter += 1
            else:
                stuck_counter = 0

            if stuck_counter >= stuck_limit:
                logger.warning(f"Vehicle stuck for {stuck_limit} iterations (not near goal)")
                logger.warning("Terminating simulation")
                break

            mpciter += 1

        # Check if max iterations reached
        if mpciter >= max_iterations:
            logger.warning(f"Maximum iterations ({max_iterations}) reached")

    except KeyboardInterrupt:
        logger.warning(f"Simulation interrupted by user at iteration {mpciter}")
        return False  # Indicate failure

    except Exception as e:
        # Catch and log any exceptions without changing control logic
        logger.error(f"ERROR at iteration {mpciter}: {e}")
        import traceback
        traceback.print_exc()
        return False  # Indicate failure

    finally:
        # Clean up simulator if used, then save history and optionally export figures
        if CARLA_simu:
            logger.info("")
            logger.info("Cleaning up CARLA...")
            try:
                sim.teardown()
                logger.info("CARLA cleanup complete")
            except Exception as e:
                logger.warning(f"Warning during CARLA cleanup: {e}")

        if history and len(t) > 0:
            logger.info("")
            log_section_header(logger, "Saving Results")

            # Create directories
            os.makedirs('data/histories', exist_ok=True)
            os.makedirs('data/figures', exist_ok=True)

            # Save history
            history.save(SCENARIO_id, label)
            logger.info(f"History saved: data/histories/{SCENARIO_id}")
            if label:
                logger.info(f"  Label: {label}")

            # Generate visualization
            if FIGURE_Export:
                logger.info("")
                logger.info("Generating visualization...")
                try:
                    plot_simulate(
                        trajectory=path.path,
                        p_x=history.p_x,
                        p_u=history.p_u,
                        cat_states=history.x,
                        cat_controls=history.u,
                        t=t,
                        step_horizon=dT,
                        N=N,
                        reference=reference,
                        performance=history.tproc,
                        scenario=SCENARIO_id,
                        save=True
                    )
                    logger.info(f"Figure saved: data/figures/fig_{SCENARIO_id}.png")
                except Exception as e:
                    logger.warning(f"Could not generate figure: {e}")
            
            # Print summary statistics
            logger.info("")
            log_section_header(logger, "SIMULATION SUMMARY")
            logger.info(f"Mode: {mode.upper()}")
            logger.info(f"Total iterations: {mpciter}")
            logger.info(f"Simulation time: {t[-1]:.2f}s ({mpciter*dT:.2f}s expected)")
            logger.info(f"Distance traveled: {distance_s:.2f}m")
            logger.info(f"Final velocity: {v_agent:.2f}m/s")
            
            # Log adaptive velocity info
            if v_road_speed_limit < v_road_speed_limit_original:
                logger.info(f"Speed limit: {v_road_speed_limit:.1f}m/s (adapted from {v_road_speed_limit_original:.1f}m/s)")
            else:
                logger.info(f"Speed limit: {v_road_speed_limit:.1f}m/s")
            
            logger.info(f"Average solver time: {np.mean(history.tproc[1,0,:])*1000:.2f}ms")
            logger.info(f"Max solver time: {np.max(history.tproc[1,0,:])*1000:.2f}ms")

            if len(history.x[0, 0, :]) > 0:
                # Compute tracking errors
                # NOTE: history.x[:,0,:] = actual state at each time step
                #       history.p_x[:,1,:] = reference waypoint (next target)
                # We want to compare ACTUAL vehicle position vs REFERENCE, not predictions vs reference
                
                # Position differences in global frame (actual - reference)
                dx = history.x[0, 0, :] - history.p_x[0, 1, :]  # x actual - x reference
                dy = history.x[1, 0, :] - history.p_x[1, 1, :]  # y actual - y reference
                heading_error_raw = history.x[2, 0, :] - history.p_x[2, 1, :]  # psi actual - psi reference
                
                # Wrap heading error to [-pi, pi] to handle angle discontinuities
                heading_error = np.arctan2(np.sin(heading_error_raw), np.cos(heading_error_raw))
                
                # Get reference heading to compute Frenet frame errors
                psi_ref = history.p_x[2, 1, :]
                
                # Cross-track error (lateral): perpendicular to path
                # CTE = -dx * sin(psi_ref) + dy * cos(psi_ref)
                cross_track_error = -dx * np.sin(psi_ref) + dy * np.cos(psi_ref)
                
                # Along-track error (longitudinal): along the path
                # ATE = dx * cos(psi_ref) + dy * sin(psi_ref)
                along_track_error = dx * np.cos(psi_ref) + dy * np.sin(psi_ref)

                logger.info("")
                logger.info("Tracking Performance:")
                logger.info(f"  Cross-track error (CTE): mean={np.mean(np.abs(cross_track_error)):.3f}m, max={np.max(np.abs(cross_track_error)):.3f}m")
                logger.info(f"  Along-track error (ATE): mean={np.mean(np.abs(along_track_error)):.3f}m, max={np.max(np.abs(along_track_error)):.3f}m")
                logger.info(f"  Heading error:           mean={np.mean(np.abs(heading_error)):.3f}rad, max={np.max(np.abs(heading_error)):.3f}rad")
                logger.info(f"                           mean={np.rad2deg(np.mean(np.abs(heading_error))):.2f}°, max={np.rad2deg(np.max(np.abs(heading_error))):.2f}°")

                # Control effort
                acc_effort = history.u[0, 0, :]
                steer_effort = history.u[1, 0, :]
                logger.info("")
                logger.info("Control Effort:")
                logger.info(f"  Acceleration:   mean={np.mean(np.abs(acc_effort)):.3f}m/s², max={np.max(np.abs(acc_effort)):.3f}m/s²")
                logger.info(f"  Steering rate:  mean={np.mean(np.abs(steer_effort)):.3f}rad/s, max={np.max(np.abs(steer_effort)):.3f}rad/s")

            logger.info("="*70)
            logger.info("")

    return True  # Indicate success


# -----------------------------
# Ablation & Sensitivity utilities
# -----------------------------
def generate_ablation_configs(base_cfg, ablations):
    """
    Generate a list of scenario config copies with ablation modifications.

    ablations: list of dictionaries { top_level_key: [dict1, dict2, ...] }
    Returns a flat list of modified config dictionaries.
    """
    configs = []
    for study in ablations:
        for top_key, val_list in study.items():
            if top_key not in base_cfg:
                raise KeyError(f"Key {top_key} not found in config.")
            for val_dict in val_list:
                cfg_copy = copy.deepcopy(base_cfg)
                cfg_copy[top_key].update(val_dict)
                configs.append(cfg_copy)
    return configs


def run_and_log(cfg_dict, label, mode='simulation'):
    """
    Helper that wraps a config dict into Config, runs a single simulation and extracts metrics.
    Returns extracted metrics or None on error.
    """
    logger = get_logger(__name__)
    try:
        logger.info("")
        logger.info("#"*70)
        logger.info(f"  Running study: {label}")
        logger.info("#"*70)
        cfg = Config()
        cfg.data = cfg_dict
        run(cfg, label, mode=mode)
        metrics = extract_metrics_from_history(cfg.data['id'], label=label)
        return metrics
    except Exception as e:
        logger.error(f"Error in run {label}: {e}")
        import traceback
        traceback.print_exc()
        return None


# -----------------------------
# Main function
# -----------------------------
def main():
    # Parse command-line arguments and set up logging
    argparser = argparse.ArgumentParser(
        description='NMPC Simulation - Unified runner for standalone and CARLA modes',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standalone simulation (fast)
  python main_nmpc.py --mode simulation
  
  # CARLA simulation (realistic)
  python main_nmpc.py --mode carla
  
  # Specific scenario
  python main_nmpc.py --scenario sc_carla_town_03_straight_0#010_10 --mode simulation
  
  # Ablation study
  python main_nmpc.py --study ablation --mode simulation
        """
    )
    
    argparser.add_argument('-v', '--verbose', action='store_true', dest='debug',
                          help='print debug information')
    argparser.add_argument('-c', '--config', metavar='cfg', default='sc_carla_town_03#.yaml',
                          help='configuration file in yaml form under ./config')
    argparser.add_argument('--mode', choices=['simulation', 'carla'], default='simulation',
                          help='execution mode: simulation (standalone) or carla (hardware-in-loop)')
    argparser.add_argument('--scenario', default=None,
                          help='run specific scenario (overrides config scenarios list)')
    argparser.add_argument('--study', choices=['none', 'ablation', 'sensitivity'], default='none',
                          help='Run ablation or sensitivity study')
    
    # Runtime parameter overrides for studies
    argparser.add_argument('--v-ref', type=float, default=None,
                          help='Override reference velocity (m/s)')
    argparser.add_argument('--label', type=str, default=None,
                          help='Label suffix for saving history files (for study experiments)')
    
    # ISS Experiment 1a: Curvature estimation error
    argparser.add_argument('--curvature-error', type=float, default=0.0, metavar='ε_κ',
                          help='Curvature estimation error magnitude (m^-1) for Experiment 1a')

    # Curvature-aware velocity adaptation control (for baseline validation)
    argparser.add_argument('--no-curvature-adaptation', action='store_true',
                          help='Disable curvature-aware velocity adaptation in reference trajectory (baseline mode)')

    # ISS Experiment 1b: Model mismatch
    argparser.add_argument('--model-error', type=float, default=0.0, metavar='δ',
                          help='Model parameter error percentage (e.g., 5.0 = 5%%) for Experiment 1b')
    
    # ISS Experiment 1c: Sensor noise
    argparser.add_argument('--sensor-noise', type=float, default=0.0, metavar='σ',
                          help='Sensor noise standard deviation (m) for Experiment 1c')
    
    # Constraint study parameters
    argparser.add_argument('--hard-constraint', action='store_true',
                          help='Use hard lateral acceleration constraint (for soft vs hard study)')
    argparser.add_argument('--lambda-kappa', type=float, default=None,
                          help='Override curvature penalty weight (default from config)')
    argparser.add_argument('--a-lat-max', type=float, default=None,
                          help='Override hard constraint a_lat_max value (m/s²)')
    
    # Ablation and sensitivity study parameters
    argparser.add_argument('--horizon', type=int, default=None,
                          help='Override prediction horizon N (steps)')
    argparser.add_argument('--dt', type=float, default=None,
                          help='Override sampling time / discretization timestep (seconds)')
    
    # Weight sensitivity parameters
    argparser.add_argument('--lambda-v', type=float, default=None,
                          help='Override velocity tracking weight (Q[3])')
    argparser.add_argument('--lambda-delta', type=float, default=None,
                          help='Override steering smoothness weight (R[1])')
    argparser.add_argument('--lambda-a', type=float, default=None,
                          help='Override acceleration smoothness weight (R[0])')
    argparser.add_argument('--q-xy', type=float, default=None,
                          help='Override position tracking weights (Q[0:2])')
    argparser.add_argument('--q-psi', type=float, default=None,
                          help='Override heading tracking weight (Q[2])')
    argparser.add_argument('--kappa-crit', type=float, default=None,
                          help='Override critical curvature threshold (m^-1)')
    
    # Control constraint sensitivity parameters
    argparser.add_argument('--delta-max', type=float, default=None,
                          help='Override maximum steering angle (rad)')
    argparser.add_argument('--delta-rate-max', type=float, default=None,
                          help='Override maximum steering rate (rad/s)')
    argparser.add_argument('--a-max', type=float, default=None,
                          help='Override maximum acceleration (m/s²)')

    args = argparser.parse_args()
    log_level = logging.DEBUG if args.debug else logging.INFO

    # Setup centralized logging
    os.makedirs('logs', exist_ok=True)
    log_file = f'logs/{args.config}.log'
    setup_logging(level=log_level, log_file=log_file, console=True)

    logger = get_logger(__name__)

    logger.info("")
    log_section_header(logger, "NMPC CONTROLLER - UNIFIED RUNNER")
    logger.info(f"Mode: {args.mode.upper()}")
    logger.info(f"Config: {args.config}")
    if args.study != 'none':
        logger.info(f"Study: {args.study}")
    logger.info("="*70)
    logger.info("")

    # Load the campaign-level configuration that lists scenarios
    cp_config = Config(f"config/{args.config}")
    campaign = cp_config.data

    # Decide which scenarios to run depending on study mode
    if args.scenario:
        # Override with specific scenario
        selected_scenarios = [args.scenario]
        logger.info(f"Running specific scenario: {args.scenario}")
        logger.info("")
    elif args.study == 'none':
        selected_scenarios = campaign['scenarios']
        logger.info(f"Running {len(selected_scenarios)} scenarios from campaign")
        logger.info("")
    else:
        study_scenario_map = {
            'ablation': campaign.get('scenario_ablation', campaign['scenarios'][0]),
            'sensitivity': campaign.get('scenario_sensitivity', campaign['scenarios'][0])
        }
        selected_scenarios = [study_scenario_map[args.study]]
        logger.info(f"Running {args.study} study on scenario: {selected_scenarios[0]}")
        logger.info("")

    # Iterate over selected scenarios
    for sc in selected_scenarios:
        sc_config_path = f"config/{campaign['id']}/{sc}.yaml"

        if not os.path.exists(sc_config_path):
            logger.error(f"Config file not found: {sc_config_path}")
            continue
            
        sc_config = Config(sc_config_path)
        base_cfg = sc_config.data

        study_results_dir = f"results/{args.study}/{sc}"
        os.makedirs(study_results_dir, exist_ok=True)

        # Prepare runtime modifications from command-line arguments
        runtime_mods = {}
        if args.v_ref is not None:
            runtime_mods['v_road_speed_limit'] = args.v_ref
        if args.curvature_error is not None:
            runtime_mods['curvature_error'] = args.curvature_error

        # Curvature-aware velocity adaptation control
        if args.no_curvature_adaptation:
            runtime_mods['use_curvature_adaptation'] = False
        else:
            runtime_mods['use_curvature_adaptation'] = True

        # If no study requested, just run the scenario normally
        if args.study == 'none':
            # Build runtime_mods from command-line arguments (combine both ISS and parameter override features)
            if args.hard_constraint:
                runtime_mods['hard_constraint'] = True
            if args.lambda_kappa is not None:
                runtime_mods['lambda_kappa'] = args.lambda_kappa
            if args.a_lat_max is not None:
                runtime_mods['a_lat_max'] = args.a_lat_max
            
            # Horizon and sampling time
            if args.horizon is not None:
                runtime_mods['N'] = args.horizon
            if args.dt is not None:
                runtime_mods['dT'] = args.dt
            
            # Weight parameters
            if args.lambda_v is not None:
                runtime_mods['Q_v'] = args.lambda_v
            if args.lambda_delta is not None:
                runtime_mods['R_delta'] = args.lambda_delta
            if args.lambda_a is not None:
                runtime_mods['R_a'] = args.lambda_a
            if args.q_xy is not None:
                runtime_mods['Q_xy'] = args.q_xy
            if args.q_psi is not None:
                runtime_mods['Q_psi'] = args.q_psi
            if args.kappa_crit is not None:
                runtime_mods['kappa_crit'] = args.kappa_crit
            
            # Control constraints
            if args.delta_max is not None:
                runtime_mods['delta_max'] = args.delta_max
            if args.delta_rate_max is not None:
                runtime_mods['delta_rate_max'] = args.delta_rate_max
            if args.a_max is not None:
                runtime_mods['a_max'] = args.a_max
            
            run(sc_config, label=args.label, mode=args.mode, 
                runtime_mods=runtime_mods if runtime_mods else None,
                curvature_error=args.curvature_error, 
                model_error=args.model_error, sensor_noise=args.sensor_noise)
        else:
            study_results_dir = f"results/{args.study}/{sc}"
            os.makedirs(study_results_dir, exist_ok=True)

            # Prepare study configurations depending on type
            if args.study == 'ablation':
                logger.info("")
                log_section_header(logger, "ABLATION STUDY")
                logger.info("")

                # Define a few ablation experiments by modifying NMPC internals
                ablation_studies = [
                    {"NMPC.internals": [
                        {"Q": [0, 0, 0, 0, 0]},
                        {"Q": base_cfg['NMPC.internals']['Q']}
                    ]},
                    {"NMPC.internals": [
                        {"R": [0, 0]},
                        {"R": base_cfg['NMPC.internals']['R']}
                    ]},
                    {"NMPC.internals": [
                        {"only_euler": True},
                        {"only_euler": False}
                    ]},
                ]
                study_configs = generate_ablation_configs(base_cfg, ablation_studies)
                logger.info(f"Generated {len(study_configs)} ablation configurations")
                logger.info("")

                # Assign labels and save a CSV describing the configurations
                for idx, cfg in enumerate(study_configs):
                    cfg['NMPC.internals']['label'] = f"ablation_{idx:02d}"

                config_log = []
                for cfg in study_configs:
                    ni = cfg['NMPC.internals']
                    config_log.append({
                        "label": ni.get('label', ""),
                        "Q": ni.get('Q', ""),
                        "R": ni.get('R', ""),
                        "only_euler": ni.get('only_euler', "")
                    })
                config_csv_path = os.path.join(study_results_dir, "configurations.csv")
                pd.DataFrame(config_log).to_csv(config_csv_path, index=False)
                logger.info(f"Saved ablation configuration CSV: {config_csv_path}")
                logger.info("")

            elif args.study == 'sensitivity':
                logger.info("")
                log_section_header(logger, "SENSITIVITY STUDY")
                logger.info("")
                
                # Latin Hypercube Sampling based sensitivity study to cover parameter space
                from pyDOE import lhs
                num_samples = 20
                lhs_samples = lhs(4, samples=num_samples)
                N_min, N_max = 5, 20
                dT_min, dT_max = 0.05, 0.15
                Q_scale_min, Q_scale_max = 0.5, 1.5
                R_scale_min, R_scale_max = 0.5, 1.5

                study_configs = []
                for idx, sample in enumerate(lhs_samples):
                    N = int(N_min + sample[0] * (N_max - N_min))
                    dT = dT_min + sample[1] * (dT_max - dT_min)
                    Q_scale = Q_scale_min + sample[2] * (Q_scale_max - Q_scale_min)
                    R_scale = R_scale_min + sample[3] * (R_scale_max - R_scale_min)
                    Q = [q * Q_scale for q in base_cfg['NMPC.internals']['Q']]
                    R = [r * R_scale for r in base_cfg['NMPC.internals']['R']]

                    cfg_copy = copy.deepcopy(base_cfg)
                    cfg_copy['NMPC.internals'].update({
                        "N": N, "dT": dT, "Q": Q, "R": R, "label": f"sens_{idx:02d}"
                    })
                    study_configs.append(cfg_copy)

                logger.info(f"Generated {len(study_configs)} sensitivity configurations")
                logger.info("")

                # Save sensitivity configurations to CSV for record-keeping
                config_log = []
                for cfg in study_configs:
                    ni = cfg['NMPC.internals']
                    config_log.append({
                        "label": ni.get('label', ""),
                        "N": ni['N'],
                        "dT": ni['dT'],
                        "Q": ni['Q'],
                        "R": ni['R']
                    })

                config_csv_path = os.path.join(study_results_dir, "configurations.csv")
                pd.DataFrame(config_log).to_csv(config_csv_path, index=False)
                logger.info(f"Saved configuration CSV: {config_csv_path}")
                logger.info("")

            # Run the experiments generated for the study and collect metrics
            results = []
            for idx, cfg in enumerate(study_configs):
                label = cfg['NMPC.internals']['label']
                logger.info(f"[{idx+1}/{len(study_configs)}] Running: {label}")
                metrics = run_and_log(cfg, label, mode=args.mode)
                if metrics:
                    metrics['label'] = label
                    results.append(metrics)

            results_csv_path = os.path.join(study_results_dir, f"{args.study}_results.csv")
            pd.DataFrame(results).to_csv(results_csv_path, index=False)
            logger.info("")
            log_section_header(logger, f"{args.study.capitalize()} study completed for scenario {sc}")
            logger.info(f"  Results saved: {results_csv_path}")
            logger.info("="*70)
            logger.info("")

    logger.info("")
    log_section_header(logger, "ALL SIMULATIONS COMPLETE")
    logger.info("")


if __name__ == '__main__':
    main()