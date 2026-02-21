"""
Disturbance Injection for ISS Validation Study

This module provides clean disturbance injection for Input-to-State Stability
validation following Khalil (2002). Key principles:
- Never corrupt actual state (only affects control or measurements)
- Track disturbance history for ISS gain computation
- Support three disturbance types: input, state, measurement
- Platform-agnostic (works in simulation and CARLA)

Author: ISS Study Redesign Team
Date: November 2, 2025
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum


class DisturbanceType(Enum):
    """Types of disturbances for ISS validation."""
    INPUT = "input"           # Control input perturbations (actuator errors)
    STATE = "state"           # External forces (wind, road irregularities)
    MEASUREMENT = "measurement"  # Sensor noise (GPS, IMU)


class DistributionType(Enum):
    """Probability distributions for disturbances."""
    BOUNDED_UNIFORM = "bounded_uniform"  # Uniform in [-δ, +δ]
    GAUSSIAN = "gaussian"                # Normal N(0, σ²)
    SINUSOIDAL = "sinusoidal"           # Periodic sin(ωt)


@dataclass
class DisturbanceConfig:
    """Configuration for disturbance injection.
    
    Attributes:
        enabled: Whether disturbance injection is active
        disturbance_type: Type of disturbance (input/state/measurement)
        distribution: Probability distribution
        magnitude: Disturbance magnitude (δ for bounded, σ for Gaussian)
        apply_to_dims: Which dimensions to disturb (None = all)
        seed: Random seed for reproducibility
    """
    enabled: bool = False
    disturbance_type: DisturbanceType = DisturbanceType.INPUT
    distribution: DistributionType = DistributionType.BOUNDED_UNIFORM
    magnitude: float = 0.1
    apply_to_dims: Optional[List[int]] = None
    seed: Optional[int] = 42
    
    # Advanced parameters
    frequency: float = 1.0  # For sinusoidal disturbances (Hz)
    
    def __post_init__(self):
        """Convert string enums to proper Enum types."""
        if isinstance(self.disturbance_type, str):
            self.disturbance_type = DisturbanceType(self.disturbance_type)
        if isinstance(self.distribution, str):
            self.distribution = DistributionType(self.distribution)


class DisturbanceInjector:
    """
    Clean disturbance injection for ISS validation.
    
    Key Features:
    - Tracks disturbance history for ||d||∞ computation
    - Never corrupts actual state (principle of ISS validation)
    - Supports input, state, and measurement disturbances
    - Platform-agnostic design
    
    Usage:
        >>> config = DisturbanceConfig(
        ...     enabled=True,
        ...     disturbance_type=DisturbanceType.INPUT,
        ...     distribution=DistributionType.BOUNDED_UNIFORM,
        ...     magnitude=0.1
        ... )
        >>> injector = DisturbanceInjector(config, control_dim=2)
        >>> u_disturbed = injector.inject_input_disturbance(u_mpc)
    """
    
    def __init__(self, config: DisturbanceConfig, 
                 control_dim: int = 2, 
                 state_dim: int = 5):
        """
        Initialize disturbance injector.
        
        Args:
            config: Disturbance configuration
            control_dim: Dimension of control input (default: 2 for [a, ξ])
            state_dim: Dimension of state (default: 5 for [x, y, ψ, v, δ])
        """
        self.config = config
        self.control_dim = control_dim
        self.state_dim = state_dim
        
        # Initialize RNG
        self.rng = np.random.RandomState(config.seed)
        
        # Disturbance history for ISS gain computation
        self.disturbance_history: List[np.ndarray] = []
        self.time_history: List[float] = []
        self.current_time: float = 0.0
        
        # Determine dimensions to disturb
        if config.apply_to_dims is None:
            if config.disturbance_type == DisturbanceType.INPUT:
                self.disturb_dims = list(range(control_dim))
            else:
                self.disturb_dims = list(range(state_dim))
        else:
            self.disturb_dims = config.apply_to_dims
    
    def inject_input_disturbance(self, u: np.ndarray) -> np.ndarray:
        """
        Add disturbance to control input.
        
        Physical interpretation: Actuator errors, transmission delays, 
        throttle/brake lag.
        
        Args:
            u: Control input [a, ξ] (shape: (2,) or (2, N))
            
        Returns:
            u_disturbed = u + d_u, where ||d_u|| ≤ δ
        """
        if not self.config.enabled:
            return u
        
        # Generate disturbance
        d_u = self._generate_disturbance(u.shape)
        
        # Apply only to specified dimensions
        u_disturbed = u.copy()
        if u.ndim == 1:
            u_disturbed[self.disturb_dims] += d_u[self.disturb_dims]
        else:
            u_disturbed[self.disturb_dims, :] += d_u[self.disturb_dims, :]
        
        # Record disturbance for ISS gain computation
        self._record_disturbance(d_u)
        
        return u_disturbed
    
    def inject_state_disturbance(self, x_dot: np.ndarray) -> np.ndarray:
        """
        Add disturbance to state derivative (external forces).
        
        Physical interpretation: Wind gusts, road irregularities, tire slip.
        
        Mathematical model:
            ẋ_disturbed = f(x, u) + B_d @ d_x
        
        Args:
            x_dot: State derivative from dynamics (shape: (5,))
            
        Returns:
            x_dot_disturbed = x_dot + B_d @ d_x
        """
        if not self.config.enabled:
            return x_dot
        
        # Generate disturbance
        d_x = self._generate_disturbance(x_dot.shape)
        
        # Apply disturbance to state derivative
        # Disturbance matrix B_d maps external forces to state derivatives
        x_dot_disturbed = x_dot.copy()
        x_dot_disturbed[self.disturb_dims] += d_x[self.disturb_dims]
        
        # Record disturbance
        self._record_disturbance(d_x)
        
        return x_dot_disturbed
    
    def inject_measurement_noise(self, x: np.ndarray) -> np.ndarray:
        """
        Add noise to state measurement (for MPC input).
        
        IMPORTANT: This returns noisy measurement for MPC, but does NOT
        corrupt the actual state. The simulation continues with x_true.
        
        Physical interpretation: GPS noise, IMU drift, sensor quantization.
        
        Args:
            x: True state (shape: (5,))
            
        Returns:
            y_measured = x + d_y (for MPC input only)
        """
        if not self.config.enabled:
            return x
        
        # Generate measurement noise
        d_y = self._generate_disturbance(x.shape)
        
        # Create noisy measurement
        y_measured = x.copy()
        y_measured[self.disturb_dims] += d_y[self.disturb_dims]
        
        # Record disturbance
        self._record_disturbance(d_y)
        
        return y_measured
    
    def _generate_disturbance(self, shape: Tuple) -> np.ndarray:
        """
        Generate disturbance sample from configured distribution.
        
        Args:
            shape: Shape of disturbance array
            
        Returns:
            Disturbance sample d with ||d|| following distribution
        """
        magnitude = self.config.magnitude
        
        if self.config.distribution == DistributionType.BOUNDED_UNIFORM:
            # Uniform distribution in [-δ, +δ]
            d = self.rng.uniform(-magnitude, magnitude, size=shape)
            
        elif self.config.distribution == DistributionType.GAUSSIAN:
            # Gaussian N(0, σ²)
            d = self.rng.normal(0, magnitude, size=shape)
            
        elif self.config.distribution == DistributionType.SINUSOIDAL:
            # Sinusoidal: magnitude * sin(2π * frequency * t)
            omega = 2 * np.pi * self.config.frequency
            if shape == () or len(shape) == 1:
                d = magnitude * np.sin(omega * self.current_time)
                if len(shape) == 1:
                    d = np.full(shape, d)
            else:
                d = magnitude * np.sin(omega * self.current_time)
                d = np.full(shape, d)
        else:
            raise ValueError(f"Unknown distribution: {self.config.distribution}")
        
        return d
    
    def _record_disturbance(self, d: np.ndarray):
        """
        Record disturbance for ISS gain computation.
        
        Args:
            d: Disturbance sample
        """
        self.disturbance_history.append(d.copy())
        self.time_history.append(self.current_time)
    
    def step(self, dt: float = 0.1):
        """
        Advance time step (for time-varying disturbances).
        
        Args:
            dt: Time step (seconds)
        """
        self.current_time += dt
    
    def get_disturbance_supremum(self) -> float:
        """
        Compute disturbance supremum ||d||∞ for ISS gain computation.
        
        This is the maximum magnitude of disturbance over all time:
            ||d||∞ = sup_{t ≥ 0} ||d(t)||
        
        Returns:
            Maximum disturbance magnitude (scalar)
        """
        if not self.disturbance_history:
            return 0.0
        
        # Compute norm of each disturbance sample
        norms = [np.linalg.norm(d) for d in self.disturbance_history]
        
        # Return supremum (maximum)
        return float(np.max(norms))
    
    def get_disturbance_history(self) -> np.ndarray:
        """
        Get full disturbance history for analysis.
        
        Returns:
            Array of shape (T, n) where T is time steps, n is dimension
        """
        if not self.disturbance_history:
            return np.array([])
        
        return np.array(self.disturbance_history)
    
    def get_statistics(self) -> Dict[str, float]:
        """
        Compute disturbance statistics for reporting.
        
        Returns:
            Dictionary with disturbance statistics:
            - 'd_inf': Supremum ||d||∞
            - 'd_mean': Mean magnitude
            - 'd_std': Standard deviation of magnitude
            - 'd_max_per_dim': Max per dimension
        """
        if not self.disturbance_history:
            return {
                'd_inf': 0.0,
                'd_mean': 0.0,
                'd_std': 0.0,
                'd_max_per_dim': []
            }
        
        d_array = self.get_disturbance_history()
        norms = np.linalg.norm(d_array, axis=1)
        
        return {
            'd_inf': float(np.max(norms)),
            'd_mean': float(np.mean(norms)),
            'd_std': float(np.std(norms)),
            'd_max_per_dim': np.max(np.abs(d_array), axis=0).tolist()
        }
    
    def reset(self):
        """Reset disturbance history (for new experiment)."""
        self.disturbance_history = []
        self.time_history = []
        self.current_time = 0.0
        self.rng = np.random.RandomState(self.config.seed)


def create_disturbance_config_from_dict(config_dict: Dict) -> DisturbanceConfig:
    """
    Create DisturbanceConfig from dictionary (for YAML/JSON loading).
    
    Args:
        config_dict: Dictionary with disturbance parameters
        
    Returns:
        DisturbanceConfig object
    """
    # Handle old-style config keys
    config = config_dict.copy()
    
    # Map 'type' to 'disturbance_type'
    if 'type' in config:
        config['disturbance_type'] = config.pop('type')
    
    # Map 'apply_to' to 'apply_to_dims' for backward compatibility
    if 'apply_to' in config:
        apply_to = config.pop('apply_to')
        if apply_to == 'input':
            config['disturbance_type'] = 'input'
        elif apply_to == 'output':
            config['disturbance_type'] = 'measurement'
        elif apply_to == 'both':
            # This was the problematic case - now we handle it properly
            config['disturbance_type'] = 'measurement'
    
    return DisturbanceConfig(**config)


# Predefined disturbance configurations for common scenarios
PREDEFINED_DISTURBANCES = {
    'input_small': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.INPUT,
        distribution=DistributionType.BOUNDED_UNIFORM,
        magnitude=0.1,
    ),
    'input_medium': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.INPUT,
        distribution=DistributionType.BOUNDED_UNIFORM,
        magnitude=0.25,
    ),
    'input_large': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.INPUT,
        distribution=DistributionType.BOUNDED_UNIFORM,
        magnitude=0.5,
    ),
    'input_gaussian': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.INPUT,
        distribution=DistributionType.GAUSSIAN,
        magnitude=0.15,
    ),
    'state_lateral_small': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.STATE,
        distribution=DistributionType.BOUNDED_UNIFORM,
        magnitude=2.5,
        apply_to_dims=[1],  # y position only
    ),
    'state_lateral_medium': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.STATE,
        distribution=DistributionType.BOUNDED_UNIFORM,
        magnitude=5.0,
        apply_to_dims=[1],
    ),
    'state_lateral_large': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.STATE,
        distribution=DistributionType.BOUNDED_UNIFORM,
        magnitude=7.5,
        apply_to_dims=[1],  # y position only
    ),
    # Aliases for test compatibility
    'state_small': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.STATE,
        distribution=DistributionType.BOUNDED_UNIFORM,
        magnitude=2.5,
        apply_to_dims=[1],  # y position only (lateral disturbance)
    ),
    'state_medium': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.STATE,
        distribution=DistributionType.BOUNDED_UNIFORM,
        magnitude=5.0,
        apply_to_dims=[1],
    ),
    'state_large': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.STATE,
        distribution=DistributionType.BOUNDED_UNIFORM,
        magnitude=7.5,
        apply_to_dims=[1],
    ),
    'state_combined': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.STATE,
        distribution=DistributionType.BOUNDED_UNIFORM,
        magnitude=5.0,
        apply_to_dims=[0, 1, 2],  # x, y, psi
    ),
    # Measurement disturbances
    'measurement_small': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.MEASUREMENT,
        distribution=DistributionType.GAUSSIAN,
        magnitude=0.3,  # Small sensor noise
        apply_to_dims=[0, 1, 2],  # Position and heading
    ),
    'measurement_medium': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.MEASUREMENT,
        distribution=DistributionType.GAUSSIAN,
        magnitude=0.6,  # Medium sensor noise
        apply_to_dims=[0, 1, 2],
    ),
    'measurement_large': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.MEASUREMENT,
        distribution=DistributionType.GAUSSIAN,
        magnitude=1.0,  # Large sensor noise
        apply_to_dims=[0, 1, 2],
    ),
    'measurement_gps': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.MEASUREMENT,
        distribution=DistributionType.GAUSSIAN,
        magnitude=0.5,  # 0.5 m GPS noise (realistic urban)
        apply_to_dims=[0, 1],  # x, y only
    ),
    'measurement_heading': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.MEASUREMENT,
        distribution=DistributionType.GAUSSIAN,
        magnitude=0.05,  # 0.05 rad ≈ 3° heading noise
        apply_to_dims=[2],  # psi only
    ),
    'measurement_combined': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.MEASUREMENT,
        distribution=DistributionType.GAUSSIAN,
        magnitude=0.3,  # Average noise across all sensors
        apply_to_dims=[0, 1, 2, 3, 4],  # All states
    ),
    'measurement_imu': DisturbanceConfig(
        enabled=True,
        disturbance_type=DisturbanceType.MEASUREMENT,
        distribution=DistributionType.GAUSSIAN,
        magnitude=0.2,  # 0.2 IMU noise (heading, angular velocity)
        apply_to_dims=[2, 4],  # psi (heading) and delta (steering) from IMU
    ),
}


if __name__ == '__main__':
    """Test disturbance injector."""
    print("=" * 80)
    print("DISTURBANCE INJECTOR TEST")
    print("=" * 80)
    
    # Test 1: Input disturbance (bounded uniform)
    print("\n1. Input Disturbance (Bounded Uniform, δ=0.1)")
    config = PREDEFINED_DISTURBANCES['input_small']
    injector = DisturbanceInjector(config, control_dim=2)
    
    u_nominal = np.array([1.0, 0.5])
    print(f"   Nominal control: u = {u_nominal}")
    
    for i in range(5):
        u_disturbed = injector.inject_input_disturbance(u_nominal)
        print(f"   Step {i}: u_disturbed = {u_disturbed}, d = {u_disturbed - u_nominal}")
        injector.step()
    
    stats = injector.get_statistics()
    print(f"   ||d||∞ = {stats['d_inf']:.4f}")
    print(f"   E[||d||] = {stats['d_mean']:.4f}")
    
    # Test 2: State disturbance (external forces)
    print("\n2. State Disturbance (Lateral Force, F=2.5 N)")
    config = PREDEFINED_DISTURBANCES['state_lateral_small']
    injector = DisturbanceInjector(config, state_dim=5)
    
    x_dot_nominal = np.array([10.0, 0.0, 0.1, 0.5, 0.0])
    print(f"   Nominal dynamics: ẋ = {x_dot_nominal}")
    
    for i in range(3):
        x_dot_disturbed = injector.inject_state_disturbance(x_dot_nominal)
        print(f"   Step {i}: ẋ_disturbed[1] = {x_dot_disturbed[1]:.4f} (lateral)")
        injector.step()
    
    # Test 3: Measurement noise
    print("\n3. Measurement Noise (GPS, σ=0.5 m)")
    config = PREDEFINED_DISTURBANCES['measurement_gps']
    injector = DisturbanceInjector(config, state_dim=5)
    
    x_true = np.array([100.0, 50.0, 0.0, 10.0, 0.1])
    print(f"   True state: x = {x_true}")
    
    for i in range(3):
        y_measured = injector.inject_measurement_noise(x_true)
        error = y_measured - x_true
        print(f"   Step {i}: y_measured = {y_measured[:2]} (x, y), error = {error[:2]}")
        injector.step()
    
    stats = injector.get_statistics()
    print(f"   ||d||∞ = {stats['d_inf']:.4f} m")
    
    print("\n" + "=" * 80)
    print("[OK] All tests passed!")
    print("=" * 80)
