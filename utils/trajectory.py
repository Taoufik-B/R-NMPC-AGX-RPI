# trajectory.py
import numpy as np
import casadi as ca

from scipy.interpolate import CubicSpline, splrep, splev


class ReferenceTrajectory:
    def __init__(self, wps_file, wps_factor, wps_ds, s_start=0, s_end=-1) -> None:
        self.path = None
        self.trajectory = None
        self.ds=wps_ds
        self._load(wps_file, wps_factor, s_start=s_start, s_end=s_end)
        self._generate_spline()
        self._set_initial_and_final_states()



    def _load(self, wps_file, wps_factor, s_start=0, s_end=0):
        self.raw_path = np.load(wps_file)
        self.path = self.raw_path[s_start:s_end, :]
        self.path = self.path[::wps_factor, :]

    def _generate_spline(self):
        tolerance = 1e-4
        self.x  =self.path[:,0]
        self.y  =self.path[:,1]
        self.psi=self.path[:,2]
        self.distance = np.concatenate((np.zeros(1), np.cumsum(np.hypot(np.ediff1d(self.x), np.ediff1d(self.y)))))
        idx_to_remove = np.where(abs(np.diff(self.distance)) <= tolerance)
        self.distance = np.delete(self.distance, idx_to_remove)
        self.x, self.y, self.psi = np.delete(self.x, idx_to_remove), np.delete(self.y, idx_to_remove), np.delete(self.psi, idx_to_remove)
        dx,dy = np.gradient(self.x), np.gradient(self.y)
        # yaw = np.arctan2(-dy,dx)
        yaw = np.arctan2(dy,dx)
        # yaw = np.arctan2(-dx,dy)
        # yaw = np.where(abs(yaw) <= tolerance, 0, yaw)
        # yaw = np.mod(yaw, 2*np.pi)
        self.psi = yaw
        # self.psi = np.where(abs(self.psi) <= tolerance, 0, self.psi)
        # self.psi = np.mod(self.psi, 2*np.pi)
        points = np.array([self.x, self.y, self.psi]).T
        self.distance = np.concatenate((np.zeros(1), np.cumsum(np.hypot(np.ediff1d(self.x), np.ediff1d(self.y)))))
        self.s = np.arange(0, self.distance[-1], self.ds)   
        try:
            self.cs = CubicSpline(self.distance, points, bc_type="natural", axis=0, extrapolate=False)
            self.dx, self.dy, self.dpsi = self.cs.derivative(1)(self.distance).T
            self.ddx, self.ddy, self.ddpsi = self.cs.derivative(2)(self.distance).T
            self.curvature = (self.ddy*self.dx - self.ddx*self.dy) / ((self.dx*self.dx + self.dy*self.dy)**1.5)
            pass

        except ValueError as e:
            print(points.shape)
            print(self.s, self.s.shape)
            print(self.distance, self.distance.shape)
            print(self.x[:3], self.y[:3], self.psi[:3])
            raise ValueError(f"{e} If you are getting a sequence error, do check if your input dataset contains consecutive duplicate(s).")
    
    def _set_initial_and_final_states(self):
        self.x0 = self.path[0,:]
        self.xs = self.path[-1,:]
        self.us = [0,0]
        self.size = self.distance[-1]

    def get_reference(self):
        return ca.vertcat(self.x0, self.xs).full()[:,0] 
    

        
    def get_next_wps(self, travelled_distance, velocity, v_agent, dT, N, a_lat_max, v_road_speed_limit,
                     curvature_error=0.0, use_curvature_adaptation=True):
        """
        Generate reference waypoints for NMPC horizon.

        Args:
            travelled_distance: Current distance along path (m)
            velocity: Current velocity (m/s)
            v_agent: Agent velocity (m/s)
            dT: Sampling time (s)
            N: Prediction horizon length
            a_lat_max: Maximum lateral acceleration (m/s^2)
            v_road_speed_limit: Maximum velocity (m/s)
            curvature_error: Curvature estimation error for ISS experiments (m^-1)
            use_curvature_adaptation: If True, adapt velocity based on path curvature (proposed method).
                                     If False, use constant velocity reference (baseline).
                                     This controls feedforward velocity planning.

        Returns:
            p_x_ref: Reference state trajectory [x, y, psi, v, delta] × N
        """
        p_x_ref = np.ndarray((5, N))
        # p_u_ref = np.ndarray((2,N))
        tolerance = 1e-3

        # Use simpler sc.2 approach: uniform spacing then adjust for curvature
        s = travelled_distance + np.linspace(0, velocity*dT*(N), N+1)
        dx, dy, _ = self.cs.derivative(1)(s).T
        ddx, ddy, _ = self.cs.derivative(2)(s).T
        curvature = (ddy*dx - ddx*dy) / ((dx*dx + dy*dy)**1.5)
        # replace nan value in curvature
        curvature = np.abs(np.nan_to_num(curvature, nan=0.5*tolerance))

        # Inject curvature estimation error (Experiment 1a)
        if curvature_error > 0:
            # Add uniform random perturbation: κ_measured = κ_true + Δκ
            perturbation = np.random.uniform(-curvature_error, curvature_error, size=curvature.shape)
            curvature = np.abs(curvature + perturbation)

        # Cap maximum curvature to prevent numerical artifacts from causing extreme slowdowns
        max_curvature = 0.5  # Realistic maximum for tight curves
        curvature = np.minimum(curvature, max_curvature)

        # CONDITIONAL VELOCITY ADAPTATION (FIX for curvature validation)
        if use_curvature_adaptation:
            # Proposed Method: Curvature-aware velocity adaptation
            # v_ref = sqrt(a_lat_max / κ) for κ > threshold
            cal_speed = np.where(curvature < tolerance, v_road_speed_limit, np.sqrt(a_lat_max/curvature))
            cal_speed = np.clip(cal_speed, 0, v_road_speed_limit)
        else:
            # Baseline: Constant velocity reference (no curvature awareness)
            cal_speed = np.full_like(curvature, v_road_speed_limit)

        # generate s based on the calculated speed
        s = travelled_distance + np.cumsum(cal_speed*dT)
        s = s[:-1]

        ##############################
        # Track if endpoint handling modifies positions
        endpoint_handling_triggered = False

        # Check if near end of trajectory
        if self.distance[-1]-travelled_distance < velocity*dT:
            s[:] = self.distance[-1]
            endpoint_handling_triggered = True

        # Ensure no horizon point exceeds trajectory end
        s_index = s > self.distance[-1]
        if np.any(s_index):
            s = np.linspace(travelled_distance, self.distance[-1], N)
            endpoint_handling_triggered = True

        # Velocity reference computation
        if endpoint_handling_triggered:
            # Endpoint handling changed positions, so velocity reference must be recomputed
            # For baseline (constant velocity), use v_road_speed_limit
            # For proposed (adaptive), recompute from actual distances
            if use_curvature_adaptation:
                # Adaptive: Recompute from modified positions
                v_ref = np.diff(s, prepend=travelled_distance) / dT
            else:
                # Baseline: Maintain constant velocity
                v_ref = np.full(N, v_road_speed_limit)
        else:
            # Normal case: use cal_speed directly (no endpoint handling)
            # This preserves the baseline (constant) or proposed (adaptive) velocity profile
            v_ref = cal_speed[:-1]  # Use cal_speed directly (already has correct size after s[:-1])

        # reference states
        p_x_ref[0:3,:] = self.cs(s).T
        # smothing the yaw
        # p_x_ref[2,:] = splev(s, splrep(s, p_x_ref[2,:], s=0.1))
        # dx, dy = np.gradient(p_x_ref[0,:]), np.gradient(p_x_ref[1,:])
        # p_x_ref[2,:] = np.arctan2(dy,dx)
        p_x_ref[3,:] = v_ref
        p_x_ref[4,:] = 0
        # reference control
        # p_u_ref[:,:] = 0
        # print(f"p_u_ref :: {p_u_ref}")
        return p_x_ref
        # return p_x_ref, p_u_ref
    
    
  


def main():
    
    from matplotlib import pyplot as plt

    # wps_file = "maps/carla_town05_02012024.wps"
    # wps_file = "maps/carla_town05_01022024.npy"
    wps_file = "maps/carla_Town10HD_05022024.npy"
    wps_factor = 2
    ds = 5

    trajectory = ReferenceTrajectory(wps_file, wps_factor, ds)
    # print(trajectory.s)
    # print(trajectory.x0)
    # print(trajectory.raw_path[0,:])
    # print(trajectory.path[0,:])
    # print(trajectory.cs(trajectory.s[-1]))
    # print(trajectory.raw_path[-1,:])
    # print(trajectory.xs)
 
    px,py,cpsi= trajectory.cs(trajectory.s).T
    # py = trajectory.cy
    dx,dy,dpsi = trajectory.cs.derivative(1)(trajectory.s).T
    compsi = np.arctan2(dy,dx)
    # np.clip(compsi, -np.pi, np.pi)
    # print(compsi, np.min(compsi), np.max(compsi))
    # print(dx, min(dx), max(dx))
    # print(dy, min(dy), max(dy))

    # print(trajectory.cs(trajectory.s))
    # numpy replace 0 with another value
    # compsi = compsi%(2*np.pi)-2*np.pi
    # compsi=compsi%(2*np.pi)
    # compsi = np.remainder(compsi,2*np.pi)
    # compsi= compsi + compsi
    # compsi = compsi%6.26
    compsi = np.where(compsi> 0, -compsi, compsi)
    # compsi = (compsi - np.pi) % (2 * np.pi) - np.pi
    # print(compsi[-1])

    # compsi = np.fmod(compsi,2*np.pi)

    x = trajectory.x
    y = trajectory.y
    psi = trajectory.psi

    xraw = trajectory.raw_path[:,0]
    yraw = trajectory.raw_path[:,1]
    psiraw = trajectory.raw_path[:,2]
    psirawcomp = np.arctan2(np.gradient(yraw), np.gradient(xraw))
    # psirawcomp = psirawcomp%(2*np.pi)
    psiraw = psiraw%(2*np.pi)

    cpsi = cpsi%(2*np.pi)

    # print(compsi, np.min(compsi), np.max(compsi))
    # shift the range from -[pi,pi] to [0,2pi]
    # compsi = compsi%(2*np.pi)
    # compsi = np.fmod(compsi,2*np.pi)
    # print(compsi, np.min(compsi), np.max(compsi))
    # print(cpsi, np.min(cpsi), np.max(cpsi))
    # print(psi, np.min(psi), np.max(psi))
    # print(psiraw, np.min(psiraw), np.max(psiraw))
    # print(cpsi.size, compsi.size, psi.size, psiraw.size)



    # pyaw = trajectory.yaw
    # pk = trajectory.curvature
    dT=0.5
    distance = 0
    

    ## vehicle model
    v = 5
    L=2.8
    xv=[x[0]]
    yv=[y[0]]
    for i,pv in enumerate(psi):     
        xv.append(v*np.cos(pv)+xv[i])
        yv.append(v*np.sin(pv)+yv[i])
    # yawv = v/L*tan()

    fig, ax = plt.subplots(1, 3, figsize=(10, 5))
    plt.style.use('seaborn-pastel')

    ax[0].set_box_aspect(1)
    ax[0].set_title('Geometry')
    ax[0].plot(px, py, c='m')
    # ax[0].scatter(px, py, c='b')
    ax[0].plot(xraw, yraw, c='b')
    # ax[0].plot(xv, yv, 'x-g')
    # ax[0].plot(x, y, c='red')
    # ax[0].plot(px+3, py, c='m')
    # ax[0].plot(px-3, py, c='m')

    ax[1].set_box_aspect(1)
    ax[1].set_title('Yaw')
    # ax[1].plot(cpsi, c='m')
    # ax[1].plot(psiraw, c='b')
    ax[1].plot(psirawcomp, c='m')
    ax[1].plot(compsi, c='red')

    ax[2].set_box_aspect(1)
    ax[2].set_title('Curvature')
    # ax[2].plot(pk, c='m')
    
    plt.show()

if __name__ == '__main__':
    main()

