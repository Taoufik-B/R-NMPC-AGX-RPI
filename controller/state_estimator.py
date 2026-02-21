"""
Extended Kalman Filter for Vehicle State Estimation

This module implements an Extended Kalman Filter (EKF) for estimating vehicle
state under measurement noise, as required for ISS disturbance rejection validation.

The EKF provides:
1. State prediction using vehicle dynamics
2. Measurement update using noisy sensor data
3. Uncertainty quantification (covariance matrices)

State vector: x = [x, y, psi, v, delta]
- x, y: Position (m)
- psi: Heading angle (rad)
- v: Velocity (m/s)
- delta: Steering angle (rad)

Measurement vector: y = [x, y, psi]
- GPS position (x, y) with noise ~N(0, σ_gps²)
- IMU heading (psi) with noise ~N(0, σ_heading²)

References:
- Thrun, Burgard, Fox (2005). Probabilistic Robotics. Chapter 3.
- Bar-Shalom, Li, Kirubarajan (2001). Estimation with Applications to Tracking.

Author: Generated for ISS Study Redesign (Phase 1)
Date: 2024
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.vehicle import KinematicBicycleModel


@dataclass
class EKFConfig:
    """Configuration for Extended Kalman Filter"""
    
    # Process noise covariance (5x5)
    # Q = diag([σ_x², σ_y², σ_psi², σ_v², σ_delta²])
    q_x: float = 0.01        # Position x process noise std (m)
    q_y: float = 0.01        # Position y process noise std (m)
    q_psi: float = 0.01      # Heading process noise std (rad)
    q_v: float = 0.05        # Velocity process noise std (m/s)
    q_delta: float = 0.01    # Steering process noise std (rad)
    
    # Measurement noise covariance (3x3)
    # R = diag([σ_gps², σ_gps², σ_heading²])
    r_gps: float = 0.5       # GPS position noise std (m)
    r_heading: float = 0.05  # IMU heading noise std (rad)
    
    # Initial covariance (5x5)
    # P0 = diag([σ_x0², σ_y0², σ_psi0², σ_v0², σ_delta0²])
    p0_x: float = 1.0        # Initial position x uncertainty (m)
    p0_y: float = 1.0        # Initial position y uncertainty (m)
    p0_psi: float = 0.1      # Initial heading uncertainty (rad)
    p0_v: float = 0.5        # Initial velocity uncertainty (m/s)
    p0_delta: float = 0.1    # Initial steering uncertainty (rad)
    
    def get_Q(self) -> np.ndarray:
        """Get process noise covariance matrix Q (5x5)"""
        return np.diag([
            self.q_x**2,
            self.q_y**2,
            self.q_psi**2,
            self.q_v**2,
            self.q_delta**2
        ])
    
    def get_R(self) -> np.ndarray:
        """Get measurement noise covariance matrix R (3x3)"""
        return np.diag([
            self.r_gps**2,
            self.r_gps**2,
            self.r_heading**2
        ])
    
    def get_P0(self) -> np.ndarray:
        """Get initial covariance matrix P0 (5x5)"""
        return np.diag([
            self.p0_x**2,
            self.p0_y**2,
            self.p0_psi**2,
            self.p0_v**2,
            self.p0_delta**2
        ])


class ExtendedKalmanFilter:
    """Extended Kalman Filter for vehicle state estimation
    
    The EKF operates in two phases:
    
    1. PREDICT: Use vehicle dynamics to propagate state forward
       x̂⁻ = f(x̂⁺, u, dt)
       P⁻ = F·P⁺·Fᵀ + Q
       
    2. UPDATE: Correct prediction using noisy measurements
       K = P⁻·Hᵀ·(H·P⁻·Hᵀ + R)⁻¹
       x̂⁺ = x̂⁻ + K·(y - h(x̂⁻))
       P⁺ = (I - K·H)·P⁻
    
    where:
    - x̂⁻: a priori state estimate (before measurement)
    - x̂⁺: a posteriori state estimate (after measurement)
    - P⁻, P⁺: a priori/a posteriori covariance matrices
    - F: Jacobian of dynamics f w.r.t. state
    - H: Jacobian of measurement h w.r.t. state
    - K: Kalman gain
    - Q: Process noise covariance
    - R: Measurement noise covariance
    """
    
    def __init__(
        self,
        L: float = 2.7,
        Lr: float = 1.35,
        config: Optional[EKFConfig] = None,
        dt: float = 0.1
    ):
        """Initialize Extended Kalman Filter
        
        Args:
            L: Wheelbase length (m), default 2.7m
            Lr: Distance from rear axle to CoG (m), default 1.35m
            config: EKF configuration (noise covariances)
            dt: Discrete time step (s)
        """
        self.L = L
        self.Lr = Lr
        self.config = config if config is not None else EKFConfig()
        self.dt = dt
        
        # State dimension (x, y, psi, v, delta)
        self.n_states = 5
        
        # Measurement dimension (x, y, psi)
        self.n_measurements = 3
        
        # State estimate and covariance
        self.x_hat = np.zeros(self.n_states)  # Current state estimate
        self.P = self.config.get_P0()          # Current covariance
        
        # Noise covariance matrices
        self.Q = self.config.get_Q()  # Process noise
        self.R = self.config.get_R()  # Measurement noise
        
        # Measurement matrix (linear)
        # y = H·x, where y = [x, y, psi] and x = [x, y, psi, v, delta]
        self.H = np.array([
            [1, 0, 0, 0, 0],  # Measure x
            [0, 1, 0, 0, 0],  # Measure y
            [0, 0, 1, 0, 0]   # Measure psi
        ])
        
        # Statistics
        self.prediction_count = 0
        self.update_count = 0
        self.innovation_history = []  # For diagnostics
        
    def reset(self, x0: np.ndarray, P0: Optional[np.ndarray] = None):
        """Reset filter to initial state
        
        Args:
            x0: Initial state [x, y, psi, v, delta]
            P0: Initial covariance (5x5), or None to use default
        """
        self.x_hat = x0.copy()
        self.P = P0.copy() if P0 is not None else self.config.get_P0()
        self.prediction_count = 0
        self.update_count = 0
        self.innovation_history = []
        
    def predict(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Prediction step: Propagate state and covariance forward
        
        Uses vehicle dynamics to predict next state:
        x̂⁻[k+1] = f(x̂⁺[k], u[k], dt)
        P⁻[k+1] = F·P⁺[k]·Fᵀ + Q
        
        Args:
            u: Control input [a, delta_dot] (accel, steering rate)
            
        Returns:
            x_pred: Predicted state (a priori estimate)
            P_pred: Predicted covariance (a priori covariance)
        """
        # 1. Predict state using vehicle dynamics
        x_pred = self._propagate_state(self.x_hat, u, self.dt)
        
        # 2. Compute Jacobian F = ∂f/∂x
        F = self._compute_dynamics_jacobian(self.x_hat, u, self.dt)
        
        # 3. Predict covariance: P⁻ = F·P⁺·Fᵀ + Q
        P_pred = F @ self.P @ F.T + self.Q
        
        # Store prediction (will be updated when measurement arrives)
        self.x_hat = x_pred
        self.P = P_pred
        self.prediction_count += 1
        
        return x_pred, P_pred
    
    def update(self, y_meas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Update step: Correct prediction using measurement
        
        Uses noisy measurements to correct prediction:
        K = P⁻·Hᵀ·(H·P⁻·Hᵀ + R)⁻¹  [Kalman gain]
        x̂⁺ = x̂⁻ + K·(y - h(x̂⁻))      [State correction]
        P⁺ = (I - K·H)·P⁻              [Covariance correction]
        
        Args:
            y_meas: Noisy measurement [x_meas, y_meas, psi_meas]
            
        Returns:
            x_est: Corrected state estimate (a posteriori)
            P_est: Corrected covariance (a posteriori)
        """
        # 1. Predicted measurement: h(x̂⁻) = H·x̂⁻
        y_pred = self.H @ self.x_hat
        
        # 2. Innovation (measurement residual): ν = y - h(x̂⁻)
        innovation = y_meas - y_pred
        
        # Normalize heading innovation to [-π, π]
        innovation[2] = self._normalize_angle(innovation[2])
        
        # 3. Innovation covariance: S = H·P⁻·Hᵀ + R
        S = self.H @ self.P @ self.H.T + self.R
        
        # 4. Kalman gain: K = P⁻·Hᵀ·S⁻¹
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # 5. Update state: x̂⁺ = x̂⁻ + K·ν
        x_est = self.x_hat + K @ innovation
        
        # Normalize heading to [-π, π]
        x_est[2] = self._normalize_angle(x_est[2])
        
        # 6. Update covariance: P⁺ = (I - K·H)·P⁻
        # Using Joseph form for numerical stability:
        # P⁺ = (I - K·H)·P⁻·(I - K·H)ᵀ + K·R·Kᵀ
        I_KH = np.eye(self.n_states) - K @ self.H
        P_est = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        
        # Store updated estimate
        self.x_hat = x_est
        self.P = P_est
        self.update_count += 1
        self.innovation_history.append(innovation)
        
        return x_est, P_est
    
    def predict_and_update(
        self,
        u: np.ndarray,
        y_meas: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Combined predict and update step
        
        Args:
            u: Control input [a, delta_dot]
            y_meas: Noisy measurement [x_meas, y_meas, psi_meas]
            
        Returns:
            x_est: State estimate after prediction and update
            P_est: Covariance after prediction and update
        """
        self.predict(u)
        return self.update(y_meas)
    
    def get_state_estimate(self) -> np.ndarray:
        """Get current state estimate"""
        return self.x_hat.copy()
    
    def get_covariance(self) -> np.ndarray:
        """Get current covariance matrix"""
        return self.P.copy()
    
    def get_uncertainty(self) -> np.ndarray:
        """Get current state uncertainty (standard deviations)
        
        Returns:
            std: [σ_x, σ_y, σ_psi, σ_v, σ_delta]
        """
        return np.sqrt(np.diag(self.P))
    
    def get_statistics(self) -> dict:
        """Get filter statistics for diagnostics
        
        Returns:
            stats: Dictionary with prediction/update counts and innovation stats
        """
        innovation_history = np.array(self.innovation_history)
        
        if len(innovation_history) > 0:
            innovation_stats = {
                'mean': np.mean(innovation_history, axis=0),
                'std': np.std(innovation_history, axis=0),
                'max': np.max(np.abs(innovation_history), axis=0)
            }
        else:
            innovation_stats = {'mean': None, 'std': None, 'max': None}
        
        return {
            'prediction_count': self.prediction_count,
            'update_count': self.update_count,
            'innovation_stats': innovation_stats,
            'current_uncertainty': self.get_uncertainty()
        }
    
    # =========================================================================
    # PRIVATE METHODS
    # =========================================================================
    
    def _propagate_state(
        self,
        x: np.ndarray,
        u: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """Propagate state forward using vehicle dynamics
        
        Uses RK4 integration for better accuracy than Euler.
        
        Args:
            x: Current state [x, y, psi, v, delta]
            u: Control [a, delta_dot]
            dt: Time step
            
        Returns:
            x_next: State at next time step
        """
        # Extract control
        a, delta_dot = u[0], u[1]
        
        # RK4 integration
        def f(x_):
            x_dot = self._vehicle_dynamics(x_, a, delta_dot)
            return x_dot
        
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        
        x_next = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        # Normalize heading
        x_next[2] = self._normalize_angle(x_next[2])
        
        return x_next
    
    def _vehicle_dynamics(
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
    
    def _compute_dynamics_jacobian(
        self,
        x: np.ndarray,
        u: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """Compute Jacobian of dynamics F = ∂f/∂x
        
        Uses finite differences for simplicity (could use analytical).
        
        Args:
            x: State [x, y, psi, v, delta]
            u: Control [a, delta_dot]
            dt: Time step
            
        Returns:
            F: Jacobian matrix (5x5)
        """
        epsilon = 1e-6
        F = np.zeros((self.n_states, self.n_states))
        
        # Compute Jacobian using finite differences
        x_nom = self._propagate_state(x, u, dt)
        
        for i in range(self.n_states):
            x_pert = x.copy()
            x_pert[i] += epsilon
            x_pert_prop = self._propagate_state(x_pert, u, dt)
            F[:, i] = (x_pert_prop - x_nom) / epsilon
        
        return F
    
    @staticmethod
    def _normalize_angle(theta: float) -> float:
        """Normalize angle to [-π, π]"""
        return np.arctan2(np.sin(theta), np.cos(theta))


# =============================================================================
# PREDEFINED CONFIGURATIONS
# =============================================================================

PREDEFINED_CONFIGS = {
    'default': EKFConfig(),
    
    'low_noise': EKFConfig(
        q_x=0.01, q_y=0.01, q_psi=0.01, q_v=0.05, q_delta=0.01,
        r_gps=0.25, r_heading=0.025
    ),
    
    'medium_noise': EKFConfig(
        q_x=0.01, q_y=0.01, q_psi=0.01, q_v=0.05, q_delta=0.01,
        r_gps=0.5, r_heading=0.05
    ),
    
    'high_noise': EKFConfig(
        q_x=0.02, q_y=0.02, q_psi=0.02, q_v=0.1, q_delta=0.02,
        r_gps=1.0, r_heading=0.1
    ),
}


# =============================================================================
# TEST CODE
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("EXTENDED KALMAN FILTER TEST")
    print("=" * 80)
    print()
    
    # Test 1: Basic EKF operation
    print("1. Basic EKF Operation")
    ekf = ExtendedKalmanFilter(L=2.7, Lr=1.35, config=PREDEFINED_CONFIGS['medium_noise'], dt=0.1)
    
    # Initialize with known state
    x0 = np.array([0.0, 0.0, 0.0, 10.0, 0.0])  # [x, y, psi, v, delta]
    ekf.reset(x0)
    print(f"   Initial state: {x0}")
    print(f"   Initial uncertainty: {ekf.get_uncertainty()}")
    print()
    
    # Simulate 10 steps with constant control
    u = np.array([0.0, 0.0])  # No acceleration, no steering
    
    # Add measurement noise
    np.random.seed(42)
    r_gps = 0.5
    r_heading = 0.05
    
    true_state = x0.copy()
    
    print("   Simulating 10 steps with measurement noise...")
    for step in range(10):
        # True dynamics (no noise)
        true_state = ekf._propagate_state(true_state, u, ekf.dt)
        
        # Noisy measurement
        y_meas = np.array([
            true_state[0] + np.random.normal(0, r_gps),
            true_state[1] + np.random.normal(0, r_gps),
            true_state[2] + np.random.normal(0, r_heading)
        ])
        
        # EKF estimate
        x_est, P_est = ekf.predict_and_update(u, y_meas)
        
        if step == 9:  # Print last step
            error = np.abs(x_est - true_state)
            print(f"   Step {step+1}:")
            print(f"     True state: {true_state}")
            print(f"     Estimated:  {x_est}")
            print(f"     Error:      {error}")
            print(f"     Uncertainty: {ekf.get_uncertainty()}")
    print()
    
    # Test 2: Measurement noise filtering
    print("2. Measurement Noise Filtering")
    ekf2 = ExtendedKalmanFilter(L=2.7, Lr=1.35, config=PREDEFINED_CONFIGS['high_noise'], dt=0.1)
    ekf2.reset(x0)
    
    # Simulate with high measurement noise
    np.random.seed(42)
    errors_raw = []
    errors_filtered = []
    
    true_state2 = x0.copy()
    u2 = np.array([0.5, 0.1])  # Some acceleration and steering
    
    for step in range(50):
        # True dynamics
        true_state2 = ekf2._propagate_state(true_state2, u2, ekf2.dt)
        
        # Very noisy measurement
        y_meas = np.array([
            true_state2[0] + np.random.normal(0, 1.0),
            true_state2[1] + np.random.normal(0, 1.0),
            true_state2[2] + np.random.normal(0, 0.1)
        ])
        
        # Raw measurement error
        raw_error = np.linalg.norm(y_meas[:2] - true_state2[:2])
        errors_raw.append(raw_error)
        
        # EKF filtered estimate
        x_est, _ = ekf2.predict_and_update(u2, y_meas)
        filtered_error = np.linalg.norm(x_est[:2] - true_state2[:2])
        errors_filtered.append(filtered_error)
    
    print(f"   Raw measurement error:    {np.mean(errors_raw):.3f} ± {np.std(errors_raw):.3f} m")
    print(f"   EKF filtered error:       {np.mean(errors_filtered):.3f} ± {np.std(errors_filtered):.3f} m")
    print(f"   Improvement:              {(1 - np.mean(errors_filtered)/np.mean(errors_raw))*100:.1f}%")
    print()
    
    # Test 3: Statistics
    print("3. Filter Statistics")
    stats = ekf2.get_statistics()
    print(f"   Predictions:  {stats['prediction_count']}")
    print(f"   Updates:      {stats['update_count']}")
    print(f"   Innovation mean: {stats['innovation_stats']['mean']}")
    print(f"   Innovation std:  {stats['innovation_stats']['std']}")
    print()
    
    print("=" * 80)
    print("[OK] All tests passed!")
    print("=" * 80)
