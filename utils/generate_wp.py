import carla
import sys

import numpy as np

sys.path.append('../nmpc')

from agents.navigation.global_route_planner import GlobalRoutePlanner

from simu.carla_utils import *




STARTING_LOCATION_POINT = carla.Location(x=7.086513,y=-200.483002)
END_LOCATIN_POINT= carla.Location(x=28.10,y=30.20) 

START_INDEX = 0
END_INDEX = 20
ds = 5

def print_road_coordinates(carla_map):
    """
    plot waypoint on the Carla Map to pig the starting and end Point you want

    """
    # Get the map and its topology
    # carla_map = world.get_map()
    topology = carla_map.get_topology()

    for segment in topology:
        for waypoint in segment:
            location = waypoint.transform.location
            world.debug.draw_string(
                carla.Vector3D(location.x, location.y, location.z + 1),
                # f"X: {location.x:.2f}, Y: {location.y:.2f}",
                f"Waypoint: {waypoint.id}, X: {location.x:.2f}, Y: {location.y:.2f}",
                color=carla.Color(255, 0, 0), life_time=100
            )
    # print(f"Waypoint: {waypoint.id}, X: {location.x}, Y: {location.y}")
CARLA_SERVER_IP = 'localhost'
# CARLA_SERVER_IP = '192.168.1.136'

if __name__ == "__main__":
    # Connect to the CARLA server

    client = carla.Client(CARLA_SERVER_IP, 2000)
    client.set_timeout(10.0)
    town = 'Town10HD'
    # town = 'Town01'
    world = client.load_world(town)
    waypoints_file = f'carla_{town}_10082024'  # File path to save the waypoints

    carla_map = world.get_map()
    sampling_resolution = ds # distance betw Point
    grp = GlobalRoutePlanner(carla_map,sampling_resolution)
    # grp.setup()
    spawn_points = carla_map.get_spawn_points()
        #    draw spawn points
    for i, point in enumerate(spawn_points):
        world.debug.draw_string(point.location, f'O-{i}', draw_shadow=False, color=carla.Color(r=255, g=0, b=0), life_time=120.0, persistent_lines=True)
        print(i, point.location)
    print("Spawn point 50 :: ", spawn_points[50])

   #spawn_points[desired_road_id].location  #carla.Location(x=69.44,y=-180.75)

    starting_wayPoint = spawn_points[START_INDEX]
    end_WayPoint = spawn_points[END_INDEX]

    wps = grp.trace_route(starting_wayPoint.location, end_WayPoint.location)
    # print(wps[0])

    # draw_path(world, wps, lifespan=100, is_line=True)

    wps_gen = np.zeros((len(wps), 3))

    try:
        print_road_coordinates(carla_map)

        for i,wp in enumerate(wps):
            location = wp[0].transform.location
            # yaw = np.deg2rad(wp[0].transform.rotation.yaw) %(2*np.pi)
            yaw = np.deg2rad(wp[0].transform.rotation.yaw)
            # yaw = np.mod(yaw,2*np.pi)
            wps_gen[i,:] = [location.x, location.y, yaw]

        # with open(waypoints_file, 'w') as file:
        #     for waypoint in w1:
        #         location = waypoint[0].transform.location
        #         rotation = waypoint[0].transform.rotation
        #         line = f"{location.x},{location.y},{location.z},{rotation.pitch},{rotation.roll},{rotation.yaw}\n"  
        #         file.write(line)
        
        np.save(f'maps/{waypoints_file}', wps_gen)
        print("Waypoints saved to file:", waypoints_file)
        

    finally:
        # Clean up
        print("OUT")
        # client.disconnect()






