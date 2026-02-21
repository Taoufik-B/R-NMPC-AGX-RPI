import sys
import os

import carla
import numpy as np
from .carla_utils import *

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.disturbance_injector import DisturbanceInjector   


# CARLA_SERVER_IP = '192.168.10.13'
CARLA_SERVER_IP = '192.168.11.106'
SPAWNING_POINT_INDEX = 10

class Simulation:
    def __init__(self, map_name) -> None:
        # Basic simulation bookkeeping and initial state containers
        self.N = 10
        self.done = False
        self.world = None
        self.spectator = None
        self.ego_vehicle = None
        self.lead_vehicle = None
        self.setting = None
        self.actor_list = []
        self.controller = None
        self.iteration = 0
        self.target_state = [0, 0, 0]
        self.map_name = map_name
        self.vehicle_position = np.zeros((0, 4))
        self.controls = np.zeros((0, 2))
        self._init_world()

    def _init_world(self, sync=True):
        # Connect to the CARLA server and load the requested map.
        client = carla.Client(CARLA_SERVER_IP, 2000)
        client.set_timeout(10.0)
        self.world = client.get_world()
        self.world = client.load_world(self.map_name)

        # Optionally switch the world to synchronous mode with a fixed timestep.
        if sync:
            self.settings = self.world.get_settings()
            settings = self.world.get_settings()
            if not settings.synchronous_mode:
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = 0.1
                settings.rendering = True
            self.world.apply_settings(settings)

        # Spectator and map objects used by other methods
        self.spectator = self.world.get_spectator()
        try:
            self.map = self.world.get_map()
        except RuntimeError as error:
            # If the map cannot be loaded, inform the user and exit.
            print('RuntimeError: {}'.format(error))
            print('  The server could not send the OpenDRIVE (.xodr) file:')
            print('  Make sure it exists, has the same name of your town, and is correct.')
            sys.exit(1)

    def _update_camera_bird_view(self):
        # Position the spectator high above the ego vehicle for a bird's-eye view.
        ego_t = self.ego_vehicle.get_transform()
        spect_location = ego_t.location + carla.Location(z=25)
        spect_rotation = carla.Rotation(yaw=ego_t.rotation.yaw, pitch=-85)
        spect_t = carla.Transform(spect_location, spect_rotation)
        self.spectator.set_transform(spect_t)

    def _update_camera_front_view(self):
        # Position the spectator ahead/above the ego vehicle for a front-ish view.
        ego_t = self.ego_vehicle.get_transform()
        spect_location = ego_t.location + carla.Location(z=20)
        spect_rotation = carla.Rotation(yaw=ego_t.rotation.yaw, pitch=-60)
        spect_t = carla.Transform(spect_location, spect_rotation)
        self.spectator.set_transform(spect_t)

    def _spawn_vehicle(self, spawn_point, filter="vehicle.*", role="hero"):
        # Spawn a vehicle at the provided spawn_point (x, y, yaw).
        blueprint_library = self.world.get_blueprint_library()
        bp_vehicle = blueprint_library.filter(filter).find('vehicle.audi.etron')
        bp_vehicle.set_attribute('role_name', role)
        bp_vehicle.set_attribute('color', '48, 80, 114')

        spawn_points = self.map.get_spawn_points()
        lead_spawn_point = spawn_points[0]
        lead_spawn_point.location.x = spawn_point[0]
        lead_spawn_point.location.y = spawn_point[1]
        lead_spawn_point.rotation.yaw = np.rad2deg(spawn_point[2])
        print("Lead spawn point :: ", lead_spawn_point)

        # Try spawning the ego vehicle until successful.
        while self.ego_vehicle is None:
            self.ego_vehicle = self.world.try_spawn_actor(bp_vehicle, lead_spawn_point)
            if self.ego_vehicle:
                self.actor_list.append(self.ego_vehicle)

    def set_ackermann_control(self):
        # Configure default ackermann controller gains (kept as a simple helper).
        carla.AckermannControllerSettings(
            speed_kp=0.1, speed_ki=0.01, speed_kd=0.5,
            accel_kp=0.001, accel_ki=0.5, accel_kd=0.5
        )

    def warmup(self):
        # Apply a small constant ackermann control and tick the world a few times
        # to let physics settle before starting closed-loop control.
        control = carla.VehicleAckermannControl(steer=0, steer_speed=0, speed=1, acceleration=0, jerk=0.0)
        self.ego_vehicle.apply_ackermann_control(control)
        self.world.tick()
        self.world.tick()
        self.world.tick()
        self.world.tick()
        self.world.tick()

    def apply_runtime_modifications(self, runtime_mods):
        """
        Apply runtime modifications to the CARLA simulator.
        
        Parameters
        ----------
        runtime_mods : dict
            Dictionary containing runtime modification parameters:
            - carla_pid_kp: Proportional gain for throttle PID controller
            - carla_pid_ki: Integral gain for throttle PID controller
            - carla_pid_kd: Derivative gain for throttle PID controller
            - carla_throttle_max: Maximum throttle value (default 1.0)
        """
        if not runtime_mods:
            return
            
        # Apply PID gains if provided
        if 'carla_pid_kp' in runtime_mods:
            self._kp = runtime_mods['carla_pid_kp']
            print(f"Applied runtime modification: carla_pid_kp = {self._kp}")
            
        if 'carla_pid_ki' in runtime_mods:
            self._ki = runtime_mods['carla_pid_ki']
            print(f"Applied runtime modification: carla_pid_ki = {self._ki}")
            
        if 'carla_pid_kd' in runtime_mods:
            self._kd = runtime_mods['carla_pid_kd']
            print(f"Applied runtime modification: carla_pid_kd = {self._kd}")
            
        # Store throttle limit if provided (will be used in run_step)
        if 'carla_throttle_max' in runtime_mods:
            self._throttle_max = runtime_mods['carla_throttle_max']
            print(f"Applied runtime modification: carla_throttle_max = {self._throttle_max}")
        else:
            self._throttle_max = 1.0
            
    def setup(self, controller, spawn_point, wps):
        # Store controller and spawn the ego vehicle, then draw the reference waypoints.
        self.controller = controller
        self._spawn_vehicle(spawn_point)
        draw_wps(self.world, wps, is_line=True)

        # PID tuning constants for throttle control (kept here for clarity).
        Kc = 1.629
        Pu = 0.666
        # Proportional, integral, derivative gains (experimentally tuned).
        # These will be overridden if apply_runtime_modifications was called
        if not hasattr(self, '_kp'):
            self._kp = 0.85
        if not hasattr(self, '_ki'):
            self._ki = 0.0012
        if not hasattr(self, '_kd'):
            self._kd = 0.025
        if not hasattr(self, '_throttle_max'):
            self._throttle_max = 1.0
        # Derived terms for integral/derivative handling
        self._kt = np.sqrt(self._kd / self._ki)
        self.prev_error = None
        self.v_int = 0
        self.v_dv = 0

    def run_step(self, X, u, p_x, distance_to_goal=None):
        # One simulation step:
        # - update the camera,
        # - draw diagnostic overlays,
        # - compute throttle/steer commands,
        # - apply controls,
        # - advance the world and return the new vehicle state.

        tolerance = 1
        self._update_camera_front_view()

        # Diagnostic visualization for debugging and monitoring.
        print("u :: ", u)
        draw_horizon(self.world, X, lifespan=0.2)
        draw_veh_path(self.world, X[:, 0], lifespan=-1)
        draw_reference(self.world, p_x, lifespan=0.2)
        draw_ref_path(self.world, p_x[:, 1], lifespan=-1)

        # Extract vehicle and control-related values from input arrays.
        v = X[3, 0]
        xi = u[1, 0]
        delta = np.clip(X[4, 0] / 1.22 + xi * 0.1, -1, 1)
        acc = u[0, 0]

        # Compute speed error relative to the planned/reference speed.
        # CRITICAL: Use signed error (positive = need acceleration, negative = need braking)
        # Use the maximum reference velocity as target (not instantaneous waypoint velocity)
        v_target = np.max(p_x[3, :])  # Target is the max speed in reference trajectory
        v_error = v_target - v  # Signed error

        # Anti-windup and integral update logic for the speed controller.
        if abs(v_error) <= 0.5:
            self.v_int += self._ki * self._kt * v_error
            print(f"------ Windup {self.v_int} ------")
        if abs(v_error) < 1e-1:
            self.v_int = 0
        if self.prev_error is not None:
            self.v_dv = (v_error - self.prev_error) * self._kd

        # PID-like throttle command combining P, I and D contributions, with a small
        # feedforward from the acceleration command.
        command = self._kp * v_error + self.v_int * 0.1 + self.v_dv / 0.1
        command = command + (acc / 3.0) * 0.1
        
        # ============= GOAL HOLDING BRAKE =============
        # Apply strong brake when very close to goal to ensure clean final stop
        # Triggers at 2m distance with strong progressive braking
        if distance_to_goal is not None and distance_to_goal < 2.0:
            # Strong progressive braking: increases rapidly as we get closer
            # At 2m: 0.6 brake, At 0m: 1.0 brake
            brake_strength = min(1.0, 0.6 + (2.0 - distance_to_goal) * 0.2)
            command_throtle = 0
            command_brake = brake_strength
            print(f">>> GOAL HOLDING BRAKE: dist={distance_to_goal:.2f}m, v={v:.2f}m/s, brake={brake_strength:.2f} <<<")
        # ==============================================
        # CRITICAL FIX: Separate throttle and brake based on command sign
        elif command > 0.05:
            # Need acceleration (lowered threshold to 0.05 to allow initial movement)
            command_throtle = np.clip(command, 0, self._throttle_max)
            command_brake = 0
        elif command < -0.3:
            # Need braking (going too fast) - lowered threshold for more responsive braking
            command_throtle = 0
            command_brake = np.clip(-command * 0.5, 0, 1.0)  # Increased brake scaling for better deceleration
        else:
            # Coast (small error, let vehicle settle)
            command_throtle = 0
            command_brake = 0

        print(f"v :: {v} acc :: {acc} xi :: {xi} delta :: {delta} command :: {command} command_throtle :: {command_throtle} command_brake :: {command_brake} v_error :: {v_error}")

        # Apply the computed control to the vehicle using the standard VehicleControl interface.
        control = carla.VehicleControl(
            throttle=command_throtle,
            steer=delta,
            brake=command_brake,
            hand_brake=False,
            reverse=False,
            manual_gear_shift=False,
            gear=0
        )
        self.ego_vehicle.apply_control(control)

        # Advance the simulation and read back the updated vehicle state.
        self.world.tick()
        x_next = get_vehicle_state(self.ego_vehicle)

        # Update the acceleration estimate and notify the MPC/controller with the new state.
        print("p_x_v :: ", p_x[3, :])
        print("x_v :: ", X[3, :])
        print("previous speed:: ", v)
        print("Current speed:: ", x_next[3])
        u[0, :] = self.ego_vehicle.get_acceleration().length()
        print("current acc:: ", u[0, 0])
        self.controller.update_mpc(x_next, u)

        # Store last error for derivative computation next step.
        self.prev_error = v_error

        return x_next, command_throtle, command_brake, u[0, 0]

    def run_disturbed_step(self, X, u, p_x, disturbance_config, t=0, distance_to_goal=None):
        """Run one CARLA simulation step with disturbance injection.

        Used for ISS robustness validation. Applies disturbances to:
        - Input: u_disturbed = u + d_u (control disturbance before CARLA)
        - Output: x_disturbed = x_next + d_x (state measurement noise after CARLA)
        - Both: Apply both input and output disturbances

        Args:
            X: Current state trajectory (first column is current state)
            u: Control input [acc, xi]
            p_x: Reference trajectory
            disturbance_config: Dictionary with:
                - enabled: bool
                - type: 'gaussian', 'bounded', 'sinusoidal'
                - magnitude: float
                - frequency: float (for sinusoidal)
                - apply_to: 'input', 'output', 'both'
            t: Current time (for time-varying disturbances)
            distance_to_goal: Distance to goal point (for holding brake)

        Returns:
            x_next: Next state (possibly disturbed)
            command_throtle: Throttle command applied
            command_brake: Brake command applied
            acc_measured: Measured acceleration
        """
        # Initialize disturbance injector
        injector = DisturbanceInjector(disturbance_config)

        if not injector.enabled:
            # No disturbance - fall back to normal run_step
            return self.run_step(X, u, p_x, distance_to_goal=distance_to_goal)

        apply_to = disturbance_config.get('apply_to', 'input')

        # Apply input disturbance if requested
        if apply_to in ['input', 'both']:
            u_disturbed = u.copy()
            u_disturbed[:, 0] = injector.apply(u[:, 0], t=t)
        else:
            u_disturbed = u

        # Run normal CARLA step with (possibly disturbed) control
        # Note: We need to modify the run_step logic inline here

        tolerance = 1
        self._update_camera_front_view()

        # Diagnostic visualization
        print("u :: ", u_disturbed)
        draw_horizon(self.world, X, lifespan=0.2)
        draw_veh_path(self.world, X[:, 0], lifespan=-1)
        draw_reference(self.world, p_x, lifespan=0.2)
        draw_ref_path(self.world, p_x[:, 1], lifespan=-1)

        # Extract vehicle and control-related values (using disturbed control)
        v = X[3, 0]
        xi = u_disturbed[1, 0]
        delta = np.clip(X[4, 0] / 1.22 + xi * 0.1, -1, 1)
        acc = u_disturbed[0, 0]

        # Compute speed error (signed)
        # Use the maximum reference velocity as target (not instantaneous waypoint velocity)
        v_target = np.max(p_x[3, :])  # Target is the max speed in reference trajectory
        v_error = v_target - v  # Signed error

        # Anti-windup and integral update logic
        if abs(v_error) <= 0.5:
            self.v_int += self._ki * self._kt * v_error
            print(f"------ Windup {self.v_int} ------")
        if abs(v_error) < 1e-1:
            self.v_int = 0
        if self.prev_error is not None:
            self.v_dv = (v_error - self.prev_error) * self._kd

        # PID throttle command
        command = self._kp * v_error + self.v_int * 0.1 + self.v_dv / 0.1
        command = command + (acc / 3.0) * 0.1
        
        # ============= GOAL HOLDING BRAKE (Disturbed Step) =============
        # Apply strong brake when very close to goal to ensure clean final stop
        # Triggers at 2m distance with strong progressive braking
        if distance_to_goal is not None and distance_to_goal < 2.0:
            # Strong progressive braking: increases rapidly as we get closer
            # At 2m: 0.6 brake, At 0m: 1.0 brake
            brake_strength = min(1.0, 0.6 + (2.0 - distance_to_goal) * 0.2)
            command_throtle = 0
            command_brake = brake_strength
            print(f">>> GOAL HOLDING BRAKE: dist={distance_to_goal:.2f}m, v={v:.2f}m/s, brake={brake_strength:.2f} <<<")
        # ===============================================================
        # Separate throttle and brake (consistent with run_step)
        elif command > 0.05:
            command_throtle = np.clip(command, 0, 1)
            command_brake = 0
        elif command < -0.3:
            command_throtle = 0
            command_brake = np.clip(-command * 0.5, 0, 1.0)
        else:
            command_throtle = 0
            command_brake = 0

        print(f"v :: {v} acc :: {acc} xi :: {xi} delta :: {delta} command :: {command} command_throtle :: {command_throtle} command_brake :: {command_brake} v_error :: {v_error}")

        # Apply control to CARLA vehicle
        control = carla.VehicleControl(
            throttle=command_throtle,
            steer=delta,
            brake=command_brake,
            hand_brake=False,
            reverse=False,
            manual_gear_shift=False,
            gear=0
        )
        self.ego_vehicle.apply_control(control)

        # Advance simulation
        self.world.tick()
        x_next = get_vehicle_state(self.ego_vehicle)

        # Apply output disturbance if requested
        if apply_to in ['output', 'both']:
            x_next_disturbed = injector.apply(x_next, t=t)
            x_next = x_next_disturbed

        # Update acceleration estimate and MPC
        print("p_x_v :: ", p_x[3, :])
        print("x_v :: ", X[3, :])
        print("previous speed:: ", v)
        print("Current speed:: ", x_next[3])
        u_disturbed[0, :] = self.ego_vehicle.get_acceleration().length()
        print("current acc:: ", u_disturbed[0, 0])
        self.controller.update_mpc(x_next, u_disturbed)

        # Store last error
        self.prev_error = v_error

        return x_next, command_throtle, command_brake, u_disturbed[0, 0]

    def teardown(self):
        # Restore previous world settings and destroy spawned actors.
        if self.settings:
            self.rendering = False
            self.world.apply_settings(self.settings)
            self.settings = None
        for actor in self.actor_list:
            actor.destroy()
