import numpy as np
class History:
    def __init__(self, N, nstates, ncontrols) -> None:
        self.x = np.zeros((nstates, N+1, 0))
        self.u = np.zeros((ncontrols, N, 0))
        self.p_x = np.zeros((nstates, N+1, 0))
        self.p_u = np.zeros((ncontrols, N, 0))
        self.tproc = np.zeros((2, 1, 0))
        self.carla_simu = np.zeros((3, 1, 0))
        self.label = None  # <-- NEW: label for study config

    def init(self, x, u, p_x, p_u, tproc):
        self.x = np.dstack((self.x, x))
        self.u = np.dstack((self.u, u))
        self.p_x = np.dstack((self.p_x, p_x))
        self.p_u = np.dstack((self.p_u, p_u))
        self.tproc = np.dstack((self.tproc, tproc))

    def add_measurement(self, measurement):
        self.carla_simu = np.dstack((self.carla_simu, measurement))

    def add(self, x, u, p_x, p_u, tproc):
        self.x = np.dstack((self.x, x))
        self.u = np.dstack((self.u, u))
        self.p_x = np.dstack((self.p_x, p_x))
        self.p_u = np.dstack((self.p_u, p_u))
        self.tproc = np.dstack((self.tproc, tproc))
    
    def update_actual_state(self, x_actual):
        """Update the actual state in p_x[:,0,:] for the most recent timestep.
        
        This should be called after getting the measurement from CARLA/simulation
        to replace the predicted state with the actual measured state.
        """
        if self.p_x.shape[2] > 0:
            # Convert to numpy array if needed
            if isinstance(x_actual, list):
                x_actual = np.array(x_actual)
            elif hasattr(x_actual, 'full'):  # CasADi DM type
                x_actual = np.array(x_actual.full()).flatten()
            else:
                x_actual = np.array(x_actual).flatten()
            
            self.p_x[:, 0, -1] = x_actual

    def save(self, scenario, label=None):
        """Save history with optional label suffix."""
        suffix = f"_{label}" if label else ""
        np.save(f"data/histories/x_{scenario}{suffix}", self.x)
        np.save(f"data/histories/u_{scenario}{suffix}", self.u)
        np.save(f"data/histories/p_x_{scenario}{suffix}", self.p_x)
        np.save(f"data/histories/p_u_{scenario}{suffix}", self.p_u)
        np.save(f"data/histories/tproc_{scenario}{suffix}", self.tproc)
        np.save(f"data/histories/carla_simu_{scenario}{suffix}", self.carla_simu)

    def load(self, scenario, label=None):
        """Load history with optional label suffix."""
        suffix = f"_{label}" if label else ""
        self.x = np.load(f"data/histories/x_{scenario}{suffix}.npy")
        self.u = np.load(f"data/histories/u_{scenario}{suffix}.npy")
        self.p_x = np.load(f"data/histories/p_x_{scenario}{suffix}.npy")
        self.p_u = np.load(f"data/histories/p_u_{scenario}{suffix}.npy")
        self.tproc = np.load(f"data/histories/tproc_{scenario}{suffix}.npy")
        self.carla_simu = np.load(f"data/histories/carla_simu_{scenario}{suffix}.npy")


def extract_metrics_from_history(scenario_id, label=None):
    """
    Extract metrics from History files for a given scenario + optional study label.
    
    Args:
        scenario_id: Scenario identifier
        label: Optional label suffix (should include mode suffix like _sim or _carla if needed)
    """
    suffix = f"_{label}" if label else ""

    # Load History
    x = np.load(f"data/histories/x_{scenario_id}{suffix}.npy")
    u = np.load(f"data/histories/u_{scenario_id}{suffix}.npy")
    p_x = np.load(f"data/histories/p_x_{scenario_id}{suffix}.npy")
    tproc = np.load(f"data/histories/tproc_{scenario_id}{suffix}.npy")

    # Compute errors
    # NOTE: p_x[:,0,:] = actual state, p_x[:,1:,:] = reference trajectory
    # Compare predicted trajectory X[:,1:,:] with reference P_x[:,1:,:]
    
    # Position differences in global frame
    dx = x[0, 1:, :] - p_x[0, 1:, :]
    dy = x[1, 1:, :] - p_x[1, 1:, :]
    yaw_error_raw = x[2, 1:, :] - p_x[2, 1:, :]
    # Wrap yaw error to [-pi, pi]
    yaw_error = np.arctan2(np.sin(yaw_error_raw), np.cos(yaw_error_raw))
    
    # Compute Frenet frame errors (cross-track and along-track)
    psi_ref = p_x[2, 1:, :]
    cross_track_error = -dx * np.sin(psi_ref) + dy * np.cos(psi_ref)
    along_track_error = dx * np.cos(psi_ref) + dy * np.sin(psi_ref)

    acc_effort = u[0, :, :]
    steer_effort = u[1, :, :]

    solver_time = tproc[1, :, :]

    metrics = {
        "scenario": scenario_id,
        "label": label if label else "base",
        "mean_cross_track_error": np.mean(np.abs(cross_track_error)),
        "max_cross_track_error": np.max(np.abs(cross_track_error)),
        "mean_along_track_error": np.mean(np.abs(along_track_error)),
        "max_along_track_error": np.max(np.abs(along_track_error)),
        "mean_yaw_error": np.mean(np.abs(yaw_error)),
        "max_yaw_error": np.max(np.abs(yaw_error)),
        "mean_acc_effort": np.mean(np.abs(acc_effort)),
        "max_acc_effort": np.max(np.abs(acc_effort)),
        "mean_steer_effort": np.mean(np.abs(steer_effort)),
        "max_steer_effort": np.max(np.abs(steer_effort)),
        "mean_solver_time": np.mean(solver_time),
        "max_solver_time": np.max(solver_time),
    }

    return metrics
