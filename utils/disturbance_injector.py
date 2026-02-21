"""
Disturbance Injection Utility

This module provides disturbance injection for ISS validation studies.
Disturbances are applied to control inputs before they reach the plant.

Disturbance Types:
1. Gaussian noise: u_disturbed = u + N(0, σ²)
2. Bounded uniform: u_disturbed = u + U[-d, d]
3. Sinusoidal: u_disturbed = u + A·sin(ωt)

Usage:
    injector = DisturbanceInjector(config)
    u_disturbed = injector.apply(u_nominal, t)
"""

import numpy as np
from utils.logger import get_logger

logger = get_logger(__name__)


class DisturbanceInjector:
    """Injects disturbances to control inputs for ISS validation."""

    def __init__(self, disturbance_config=None):
        """Initialize disturbance injector.

        Args:
            disturbance_config: Dictionary with:
                - enabled: bool
                - type: 'none', 'gaussian', 'bounded', 'sinusoidal'
                - magnitude: float (σ for gaussian, range for bounded, amplitude for sinusoidal)
                - frequency: float (for sinusoidal only)
        """
        self.config = disturbance_config or {'enabled': False}
        self.enabled = self.config.get('enabled', False)
        self.noise_type = self.config.get('type', 'none')
        self.magnitude = self.config.get('magnitude', 0.0)
        self.frequency = self.config.get('frequency', 0.5)  # Hz

        self.iteration = 0
        self.disturbance_history = []

        if self.enabled:
            logger.info(f"Disturbance injector initialized: {self.noise_type}, magnitude={self.magnitude}")

    def apply(self, u_nominal, t=None):
        """Apply disturbance to control input.

        Args:
            u_nominal: Nominal control input [2 x 1] or [2,]
            t: Current time (for sinusoidal disturbance)

        Returns:
            Disturbed control input
        """
        if not self.enabled or self.noise_type == 'none':
            return u_nominal

        # Convert to numpy array if needed
        u_nominal = np.asarray(u_nominal)
        
        # Ensure u is 1D array
        u_shape = u_nominal.shape
        u = np.atleast_1d(u_nominal.flatten())

        # Generate disturbance based on type
        if self.noise_type == 'gaussian':
            disturbance = np.random.normal(0, self.magnitude, u.shape)

        elif self.noise_type == 'bounded':
            disturbance = np.random.uniform(-self.magnitude, self.magnitude, u.shape)

        elif self.noise_type == 'sinusoidal':
            if t is None:
                t = self.iteration * 0.1  # Approximate time
            omega = 2 * np.pi * self.frequency
            disturbance = self.magnitude * np.sin(omega * t) * np.ones(u.shape)

        else:
            disturbance = np.zeros(u.shape)

        # Apply disturbance
        u_disturbed = u + disturbance

        # Log disturbance
        self.disturbance_history.append(disturbance.copy())
        self.iteration += 1

        # Reshape to original shape
        return u_disturbed.reshape(u_shape)

    def get_disturbance_magnitude(self):
        """Get RMS magnitude of applied disturbances.

        Returns:
            RMS magnitude of disturbances
        """
        if len(self.disturbance_history) == 0:
            return 0.0

        disturbances = np.array(self.disturbance_history)
        return float(np.sqrt(np.mean(disturbances**2)))

    def reset(self):
        """Reset disturbance history."""
        self.iteration = 0
        self.disturbance_history = []
