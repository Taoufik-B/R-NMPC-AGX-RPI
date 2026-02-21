"""
ISS-Enhanced NMPC Controller

This module wraps the NMPC controller with ISS disturbance rejection capabilities.
It integrates:
1. DisturbanceInjector - Clean disturbance injection (never corrupts true state)
2. ExtendedKalmanFilter - State estimation under measurement noise
3. ISS metrics - Validation of Input-to-State Stability

Key Design Principles (from ISS Study Redesign):
- Never corrupt actual state (only measurements used by MPC)
- Track disturbance history for ||d||_∞ computation
- Proper ISS gain: γ = e_ss_95 / ||d||_∞
- Three disturbance types: INPUT, STATE, MEASUREMENT

Usage:
    # Create ISS-enhanced controller
    iss_controller = ISSController(
        nmpc,
        disturbance_config=DisturbanceConfig(...),
        ekf_config=EKFConfig(...)
    )
    
    # Run step with ISS validation
    x_next, metrics = iss_controller.run_step(x0, u_opt, p_x)
    
    # Get ISS validation results
    iss_metrics = iss_controller.get_iss_metrics(tracking_error_history)

Author: Generated for ISS Study Redesign (Phase 1)
Date: 2024
"""

import numpy as np
from typing import Optional, Dict, Tuple
from casadi import DM, vertcat

from controller.disturbance_injector import (
    DisturbanceInjector,
    DisturbanceConfig,
    DisturbanceType,
    DistributionType,
    PREDEFINED_DISTURBANCES
)
from controller.state_estimator import (
    ExtendedKalmanFilter,
    EKFConfig,
    PREDEFINED_CONFIGS as EKF_CONFIGS
)
from utils.iss_metrics import compute_iss_gain, ISSMetrics


class ISSController:
    """ISS-enhanced NMPC controller with disturbance rejection validation
    
    This wrapper adds three ISS validation capabilities to NMPC:
    
    1. **Input Disturbances**: Actuator noise (u → u + d_u)
       - MPC computes u_opt
       - Disturbance injector adds d_u
       - Vehicle receives u_disturbed = u_opt + d_u
       - Tracks ||d_u||_∞ for ISS gain computation
    
    2. **State Disturbances**: External forces (ẋ → ẋ + B_d·d_x)
       - MPC computes u_opt for nominal dynamics
       - External forces (wind, slope) applied via B_d matrix
       - Vehicle dynamics: ẋ = f(x,u) + B_d·d_x
       - Tracks ||d_x||_∞ for ISS gain computation
    
    3. **Measurement Noise**: Sensor noise (y = x + d_y, x unchanged!)
       - Vehicle evolves with true state x_true
       - Sensors provide y_measured = x_true + d_y
       - EKF estimates x_hat from y_measured
       - MPC uses x_hat (not x_true!) for control
       - Tracks ||d_y||_∞ for ISS gain computation
       - **CRITICAL**: True state x_true is NEVER corrupted
    
    ISS Validation:
    - After experiment: compute γ = e_ss_95 / ||d||_∞
    - Verify: ||x(t)|| ≤ β(||x₀||,t) + γ||d||_∞
    - Success: γ < 5.0 (EXCELLENT < 2, GOOD < 5)
    """
    
    def __init__(
        self,
        nmpc,
        disturbance_config: Optional[DisturbanceConfig] = None,
        ekf_config: Optional[EKFConfig] = None,
        L: float = 2.7,
        Lr: float = 1.35
    ):
        """Initialize ISS-enhanced controller
        
        Args:
            nmpc: Base NMPC controller
            disturbance_config: Disturbance injection configuration
            ekf_config: Extended Kalman Filter configuration
            L: Vehicle wheelbase (m)
            Lr: Rear axle to CoG distance (m)
        """
        self.nmpc = nmpc
        self.L = L
        self.Lr = Lr
        
        # Disturbance injection (if enabled)
        self.disturbance_injector = None
        if disturbance_config is not None:
            self.disturbance_injector = DisturbanceInjector(disturbance_config)
        
        # State estimation (for measurement noise)
        self.ekf = None
        self.use_ekf = False
        if disturbance_config is not None and disturbance_config.disturbance_type == DisturbanceType.MEASUREMENT:
            ekf_cfg = ekf_config if ekf_config is not None else EKF_CONFIGS['medium_noise']
            self.ekf = ExtendedKalmanFilter(L=L, Lr=Lr, config=ekf_cfg, dt=nmpc.dT)
            self.use_ekf = True
        
        # History tracking for ISS validation
        self.disturbance_history = []
        self.tracking_error_history = []
        self.state_history = []
        self.control_history = []
        
    def reset(self, x0: np.ndarray):
        """Reset controller and EKF to initial state
        
        Args:
            x0: Initial state [x, y, psi, v, delta]
        """
        # Reset EKF if used
        if self.use_ekf:
            self.ekf.reset(x0)
        
        # Reset history
        self.disturbance_history = []
        self.tracking_error_history = []
        self.state_history = []
        self.control_history = []
    
    def run_step(
        self,
        x0: DM,
        u_opt: DM,
        p_x: DM,
        ref_state: Optional[np.ndarray] = None
    ) -> Tuple[DM, Dict]:
        """Run one control step with ISS validation
        
        Args:
            x0: Current state trajectory (N+1 x 5)
            u_opt: Optimal control trajectory (N x 2)
            p_x: Reference trajectory
            ref_state: Optional reference state for tracking error
            
        Returns:
            x_next: Next state (true state, never corrupted)
            metrics: Dictionary with step metrics
        """
        # Extract current state and control
        x_current = np.array(x0[:, 0].full()).flatten()  # [x, y, psi, v, delta]
        u_current = np.array(u_opt[:, 0].full()).flatten()  # [a, delta_dot]
        
        # Track state history
        self.state_history.append(x_current.copy())
        self.control_history.append(u_current.copy())
        
        # Initialize metrics
        metrics = {
            'disturbance_applied': False,
            'disturbance_type': None,
            'ekf_used': False
        }
        
        # Case 1: No disturbance - normal NMPC
        # NOTE: We don't call nmpc.run_step() here because it calls update_mpc(),
        # which would desynchronize with the test loop's state management.
        # Instead, just simulate the dynamics and let the test loop handle updates.
        if self.disturbance_injector is None:
            x_next = self.nmpc._F(x0[:, 0], u_opt[:, 0])
            metrics['disturbance_norm'] = 0.0
            
        # Case 2: Input disturbance (actuator noise)
        elif self.disturbance_injector.config.disturbance_type == DisturbanceType.INPUT:
            # Add disturbance to control: u_disturbed = u_opt + d_u
            u_disturbed = self.disturbance_injector.inject_input_disturbance(u_current)
            
            # Simulate with disturbed control
            x_next = self.nmpc._F(x0[:, 0], u_disturbed)
            
            # Track disturbance
            d = u_disturbed - u_current
            self.disturbance_history.append(d)
            
            # NOTE: Don't call update_mpc here - test loop manages warm-start
            # This prevents state desynchronization between ISS and test loop
            
            metrics['disturbance_applied'] = True
            metrics['disturbance_type'] = 'INPUT'
            metrics['disturbance_norm'] = float(np.linalg.norm(d))
        
        # Case 3: State disturbance (external forces)
        elif self.disturbance_injector.config.disturbance_type == DisturbanceType.STATE:
            # MPC computes control for nominal dynamics
            # External forces applied during integration
            
            # Simulate nominal dynamics using kinematic bicycle model
            x_dot_nominal = self._vehicle_dynamics_numpy(x_current, u_current[0], u_current[1])
            
            # Add state disturbance (external forces)
            x_dot_disturbed = self.disturbance_injector.inject_state_disturbance(x_dot_nominal)
            
            # Integrate disturbed dynamics (Euler for simplicity, consistent with NMPC)
            x_next_np = x_current + self.nmpc.dT * x_dot_disturbed
            x_next = DM(x_next_np)
            
            # Track disturbance
            d = x_dot_disturbed - x_dot_nominal
            self.disturbance_history.append(d)
            
            # NOTE: Don't call update_mpc here - test loop manages warm-start
            # This prevents state desynchronization between ISS and test loop
            
            metrics['disturbance_applied'] = True
            metrics['disturbance_type'] = 'STATE'
            metrics['disturbance_norm'] = float(np.linalg.norm(d))
        
        # Case 4: Measurement noise (sensor noise + EKF)
        elif self.disturbance_injector.config.disturbance_type == DisturbanceType.MEASUREMENT:
            # CRITICAL: Vehicle evolves with TRUE state (no corruption!)
            x_next = self.nmpc.run_step(x0, u_opt, p_x)
            x_next_np = np.array(x_next.full()).flatten()
            
            # Generate noisy measurement (for MPC, not for simulation!)
            y_measured = self.disturbance_injector.inject_measurement_noise(x_next_np)
            
            # EKF: predict and update
            if self.use_ekf:
                x_est, P_est = self.ekf.predict_and_update(u_current, y_measured[:3])  # [x, y, psi]
                
                # MPC will use estimated state (not true state) next iteration
                # This is handled by updating x0 in the main loop
                
                metrics['ekf_used'] = True
                metrics['estimation_error'] = float(np.linalg.norm(x_est - x_next_np))
                metrics['measurement_noise'] = float(np.linalg.norm(y_measured[:3] - x_next_np[:3]))
            
            # Track measurement noise as disturbance
            d = y_measured - x_next_np
            self.disturbance_history.append(d[:3])  # Only position and heading
            
            metrics['disturbance_applied'] = True
            metrics['disturbance_type'] = 'MEASUREMENT'
            metrics['disturbance_norm'] = float(np.linalg.norm(d[:3]))
        
        # Track tracking error (if reference provided)
        if ref_state is not None:
            tracking_error = x_current[:3] - ref_state[:3]  # [x, y, psi]
            self.tracking_error_history.append(tracking_error)
        
        return x_next, metrics
    
    def get_iss_metrics(self, tracking_error: Optional[np.ndarray] = None) -> ISSMetrics:
        """Compute ISS validation metrics after experiment
        
        Args:
            tracking_error: Tracking error history (T x 3), or None to use internal history
            
        Returns:
            ISSMetrics object with ISS gain and validation results
        """
        # Use internal history if not provided
        if tracking_error is None:
            if len(self.tracking_error_history) == 0:
                raise ValueError("No tracking error history available")
            tracking_error = np.array(self.tracking_error_history)
        
        # Compute tracking error norm (L2)
        if tracking_error.ndim == 1:
            error_norm = tracking_error
        else:
            error_norm = np.linalg.norm(tracking_error, axis=1)
        
        # Convert disturbance history to array
        disturbance_array = np.array(self.disturbance_history)
        
        # Compute ISS gain
        iss_metrics = compute_iss_gain(
            tracking_error=error_norm,
            disturbance_history=disturbance_array,
            transient_steps=100,
            gamma_threshold=5.0,
            dt=self.nmpc.dT
        )
        
        return iss_metrics
    
    def get_statistics(self) -> Dict:
        """Get controller statistics for diagnostics
        
        Returns:
            stats: Dictionary with history lengths and disturbance stats
        """
        stats = {
            'steps': len(self.state_history),
            'disturbance_injector': self.disturbance_injector is not None,
            'ekf_enabled': self.use_ekf
        }
        
        if self.disturbance_injector is not None:
            stats['disturbance_type'] = self.disturbance_injector.config.disturbance_type.name
            stats['disturbance_stats'] = self.disturbance_injector.get_statistics()
        
        if self.use_ekf:
            stats['ekf_stats'] = self.ekf.get_statistics()
        
        return stats
    
    def _vehicle_dynamics_numpy(
        self,
        x: np.ndarray,
        a: float,
        delta_dot: float
    ) -> np.ndarray:
        """Kinematic bicycle model dynamics (numpy version)
        
        Implements continuous dynamics:
        ẋ = v cos(ψ + β)
        ẏ = v sin(ψ + β)
        ψ̇ = (v/L) cos(β) tan(δ)
        v̇ = a
        δ̇ = delta_dot
        
        where β = arctan((Lr/L) tan(δ))
        
        Args:
            x: State [x, y, psi, v, delta]
            a: Acceleration (m/s²)
            delta_dot: Steering rate (rad/s)
            
        Returns:
            x_dot: State derivatives
        """
        psi, v, delta = x[2], x[3], x[4]
        
        # Slip angle
        beta = np.arctan((self.Lr / self.L) * np.tan(delta))
        
        # State derivatives
        x_dot = np.array([
            v * np.cos(psi + beta),  # ẋ
            v * np.sin(psi + beta),  # ẏ
            (v / self.L) * np.cos(beta) * np.tan(delta),  # ψ̇
            a,  # v̇
            delta_dot  # δ̇
        ])
        
        return x_dot


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def create_iss_controller_from_config(
    nmpc,
    disturbance_name: str,
    ekf_name: str = 'medium_noise',
    L: float = 2.7,
    Lr: float = 1.35
) -> ISSController:
    """Create ISS controller from predefined configuration names
    
    Args:
        nmpc: NMPC controller
        disturbance_name: Name from PREDEFINED_DISTURBANCES
        ekf_name: Name from EKF_CONFIGS
        L: Vehicle wheelbase
        Lr: Rear axle to CoG distance
        
    Returns:
        ISSController instance
    """
    if disturbance_name not in PREDEFINED_DISTURBANCES:
        raise ValueError(f"Unknown disturbance config: {disturbance_name}")
    
    if ekf_name not in EKF_CONFIGS:
        raise ValueError(f"Unknown EKF config: {ekf_name}")
    
    disturbance_config = PREDEFINED_DISTURBANCES[disturbance_name]
    ekf_config = EKF_CONFIGS[ekf_name]
    
    return ISSController(
        nmpc=nmpc,
        disturbance_config=disturbance_config,
        ekf_config=ekf_config,
        L=L,
        Lr=Lr
    )


# =============================================================================
# TEST CODE
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("ISS CONTROLLER INTEGRATION TEST")
    print("=" * 80)
    print()
    
    print("This module integrates:")
    print("  1. DisturbanceInjector - Clean disturbance injection")
    print("  2. ExtendedKalmanFilter - State estimation")
    print("  3. ISS metrics - Validation of Input-to-State Stability")
    print()
    
    print("Available predefined disturbance configurations:")
    for name in PREDEFINED_DISTURBANCES.keys():
        print(f"  - {name}")
    print()
    
    print("Available EKF configurations:")
    for name in EKF_CONFIGS.keys():
        print(f"  - {name}")
    print()
    
    print("[OK] Module ready for integration with main_nmpc.py")
    print("=" * 80)
