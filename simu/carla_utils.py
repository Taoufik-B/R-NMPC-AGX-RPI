# carla_utils.py
import carla
import random
import math
import numpy as np


# Initialize and spawn a vehicle in the CARLA world.
# vehicle_type defaults to 'model3' (Tesla Model 3). If spawn_point is None,
# a random spawn point from the map is used.
def initialize_vehicle(world, vehicle_type='model3', spawn_point=None):
    blueprint_library = world.get_blueprint_library()
    vehicle_model = blueprint_library.filter(vehicle_type)[0]

    if spawn_point is None:
        spawn_points = world.get_map().get_spawn_points()
        spawn_point = random.choice(spawn_points)

    vehicle = world.spawn_actor(vehicle_model, spawn_point)
    return vehicle


# Get the current vehicle state: x, y, heading (radians), speed, and steering.
def get_vehicle_state(vehicle):
    loc = vehicle.get_location()
    rot = np.deg2rad(vehicle.get_transform().rotation.yaw)
    v = vehicle.get_velocity().length()
    delta = vehicle.get_control().steer
    return [loc.x, loc.y, rot, v, delta]


# Placeholder for road boundary extraction from a waypoint/reference.
# Implement as needed for your application.
def get_road_boundaries(wp_reference):
    pass


# Apply control commands (throttle, steer, brake) to the vehicle.
def apply_control_to_vehicle(vehicle, control):
    carla_control = carla.VehicleControl()
    carla_control.throttle = control.get('throttle', 0.0)
    carla_control.steer = control.get('steer', 0.0)
    carla_control.brake = control.get('brake', 0.0)
    vehicle.apply_control(carla_control)


# Set a target velocity for the vehicle.
# Note: current implementation sets a fixed vector; adjust if dynamic behavior is needed.
def apply_target_speed(vehicle, speed=0):
    vehicle.set_target_velocity(carla.Vector3D(-4, 0, 0))


# Move the spectator camera to a bird's-eye view above the vehicle.
def update_camera_view(vehicle, spectator):
    ego_t = vehicle.get_transform()
    spect_location = ego_t.location + carla.Location(z=45)
    spect_rotation = carla.Rotation(yaw=ego_t.rotation.yaw, pitch=-85)
    spect_t = carla.Transform(spect_location, spect_rotation)
    spectator.set_transform(spect_t)


# Compute speed in Km/h from the vehicle's velocity vector.
def get_speed(vehicle):
    vel = vehicle.get_velocity()
    return 3.6 * vel.length()


# Teleport the vehicle to a given state [x, y, theta, ...].
# Small x values (near zero) are ignored to avoid unintended teleports.
def teleport(vehicle, to_state):
    if vehicle is None:
        return
    if abs(to_state[0]) <= 0.001:
        return
    vehicle_t = vehicle.get_transform()
    vehicle_t.location.x = float(to_state[0])
    vehicle_t.location.y = float(to_state[1])
    vehicle_t.rotation.yaw = np.rad2deg(float(to_state[2]))
    print(' Teleporting to : ', vehicle_t)
    vehicle.set_transform(vehicle_t)


# Draw waypoints using the CARLA debug API. If is_line is True, draw points;
# otherwise draw arrows indicating orientation.
def draw_waypoints(world, waypoints, z=0.5, lifespan=1.0, is_line=False):
    for wpt in waypoints:
        wpt_t = wpt.transform
        begin = wpt_t.location + carla.Location(z=z)
        angle = math.radians(wpt_t.rotation.yaw)
        end = begin + carla.Location(x=math.cos(angle), y=math.sin(angle))
        if is_line:
            world.debug.draw_point(begin, size=0.2, color=carla.Color(0, 100, 50, 150), life_time=lifespan)
        else:
            world.debug.draw_arrow(begin, end, arrow_size=0.3, life_time=lifespan)


# Draw a list of waypoint-like tuples/lists [x, y, yaw].
def draw_wps(world, waypoints, z=0.3, lifespan=0.0, is_line=False):
    for wpt in waypoints:
        begin = carla.Location(x=wpt[0], y=wpt[1], z=z)
        end = begin + carla.Location(x=math.cos(wpt[2]), y=math.sin(wpt[2]))
        if is_line:
            world.debug.draw_point(begin, size=0.08, color=carla.Color(0, 255, 255, 51), life_time=lifespan)
        else:
            world.debug.draw_arrow(begin, end, arrow_size=0.3, life_time=lifespan)


# Draw the vehicle horizon points contained in Xhorizon (columns are points).
def draw_horizon(world, Xhorizon, z=1.0, lifespan=0.0):
    for x in Xhorizon.T:
        begin = carla.Location(x[0], y=x[1], z=0.1)
        end = begin + carla.Location(x=math.cos(x[2]), y=math.sin(x[2]))
        world.debug.draw_point(begin, size=0.08, color=carla.Color(255, 191, 0, 51), life_time=lifespan)


# Draw a single vehicle path point.
def draw_veh_path(world, x, z=1.0, lifespan=0.0):
    begin = carla.Location(x[0], y=x[1], z=0.1)
    world.debug.draw_point(begin, size=0.08, color=carla.Color(255, 191, 0, 51), life_time=lifespan)


# Draw a single reference path point.
def draw_ref_path(world, x, z=1.0, lifespan=0.0):
    begin = carla.Location(x[0], y=x[1], z=0.1)
    world.debug.draw_point(begin, size=0.08, color=carla.Color(0, 255, 255, 51), life_time=lifespan)


# Draw reference horizon points from Xhorizon.
def draw_reference(world, Xhorizon, z=1.0, lifespan=0.0):
    for x in Xhorizon.T:
        begin = carla.Location(x[0], y=x[1], z=0.1)
        end = begin + carla.Location(x=math.cos(x[2]), y=math.sin(x[2]))
        world.debug.draw_point(begin, size=0.08, color=carla.Color(0, 255, 255, 51), life_time=lifespan)


# Draw a full path (list of waypoint tuples where each element has a transform at index 0).
# Also moves the spectator to view the start point.
def draw_path(world, wps, z=0.5, lifespan=1.0, is_line=False):
    spectator = world.get_spectator()
    wpt_s = wps[0][0].transform
    spect_location = wpt_s.location + carla.Location(z=45)
    spect_rotation = carla.Rotation(yaw=wpt_s.rotation.yaw, pitch=-85)
    spect_t = carla.Transform(spect_location, spect_rotation)
    spectator.set_transform(spect_t)
    for i, wpt in enumerate(wps):
        wpt_t = wpt[0].transform
        begin = wpt_t.location + carla.Location(z=z)
        angle = math.radians(wpt_t.rotation.yaw)
        end = begin + carla.Location(x=math.cos(angle), y=math.sin(angle))
        if is_line:
            world.debug.draw_point(begin, size=0.2, color=carla.Color(0, 100, 50, 150), life_time=lifespan)
        else:
            world.debug.draw_arrow(begin, end, arrow_size=0.3, life_time=lifespan)
        world.debug.draw_string(begin, f"{i}", color=carla.Color(255, 0, 0), life_time=lifespan)


# Draw waypoints and label them with their index.
def draw_waypoints_index(world, waypoints, z=0.5, lifespan=1.0, is_line=False):
    for i, wpt in enumerate(waypoints):
        wpt_t = wpt.transform
        begin = wpt_t.location + carla.Location(z=z)
        angle = math.radians(wpt_t.rotation.yaw)
        end = begin + carla.Location(x=math.cos(angle), y=math.sin(angle))
        if is_line:
            world.debug.draw_point(begin, size=0.2, color=carla.Color(0, 100, 50, 150), life_time=lifespan)
        else:
            world.debug.draw_arrow(begin, end, arrow_size=0.3, life_time=lifespan)
        world.debug.draw_string(begin, f"{i}", color=carla.Color(255, 0, 0), life_time=lifespan)
