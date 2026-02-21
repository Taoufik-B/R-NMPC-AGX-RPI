"""
Kinematic Bicycle Vehicle Model

This module implements the vehicle dynamics model from Section 3.2 of the manuscript.

Key equations implemented:
- Eq. (1): Augmented kinematic bicycle model continuous dynamics
- Eq. (2): Slip angle β computation
- Eq. (3): State and control vector definitions

References:
- Section 3.2: Enhanced Kinematic Bicycle Model
- Section 3.2.1: State-Space Formulation
- Section 3.2.2: Control Input Selection
- Assumption 1: Model validity range
"""

from casadi import *


class KinematicBicycleModel:
    """Kinematic bicycle vehicle model with rate-based control inputs.
    
    Implements the augmented model from Section 3.2 where control inputs are
    rates (acceleration a = v̇ and steering rate ξ = δ̇) rather than direct
    setpoints. This formulation captures practical actuator behavior.
    
    State vector (Eq. 3): X = [x, y, ψ, v, δ]ᵀ where:
        x, y: Position in global frame (m)
        ψ: Heading angle (rad)
        v: Longitudinal velocity (m/s)
        δ: Steering angle (rad)
    
    Control vector (Eq. 3): U = [a, ξ]ᵀ where:
        a: Longitudinal acceleration (m/s²)
        ξ: Steering rate (rad/s)
    
    Attributes:
        L: Wheelbase length (m) = l_f + l_r
        Lr: Distance from rear axle to center of gravity (m)
        type: Kinematic variant ('cog', 'fac', or 'rac')
        x_bounds: State box constraints [lb, ub]
        u_bounds: Control box constraints [lb, ub]
    """

    def __init__(self, model) -> None:
        """Initialize kinematic bicycle model.
        
        Args:
            model: Dictionary containing:
                - L: Wheelbase length (m)
                - Lr: Rear axle to CoG distance (m)
                - model_type: Kinematic variant ('cog', 'fac', 'rac')
                - bounds: Dict with 'x' and 'u' constraint lists
                - drag_enabled: (optional) Enable aerodynamic drag (default False)
                - C_d: (optional) Drag coefficient (default 0.3)
                - A: (optional) Frontal area in m² (default 2.5)
                - mass: (optional) Vehicle mass in kg (default 1850)
        """
        # Geometry and model configuration (Section 3.2.1)
        self.L = model['L']      # Wheelbase L = l_f + l_r
        self.Lr = model['Lr']    # Rear axle to CoG distance l_r
        self.type = model['model_type']

        # Store bounds (used by NMPC for constraint enforcement)
        # Section 3.4.1: X_k ∈ X, U_k ∈ U
        self.x_bounds = model['bounds']['x']  # [[x_min,...], [x_max,...]]
        self.u_bounds = model['bounds']['u']  # [[a_min, ξ_min], [a_max, ξ_max]]
        
        # Aerodynamic drag parameters (optional)
        self.drag_enabled = model.get('drag_enabled', False)
        self.C_d = model.get('C_d', 0.3)      # Drag coefficient (dimensionless)
        self.A = model.get('A', 2.5)           # Frontal area (m²)
        self.mass = model.get('mass', 1850)    # Vehicle mass (kg)
        self.rho = 1.225                        # Air density at sea level (kg/m³)

    def ode(self, st, con):
        """Full state ODE used for integration in the controller.
        
        Implements Eq. (1): Continuous-time dynamics of augmented model
        
        ẋ = v cos(ψ + β)
        ẏ = v sin(ψ + β)
        ψ̇ = (v/L) cos(β) tan(δ)
        v̇ = a
        δ̇ = ξ
        
        where slip angle β is given by Eq. (2):
            β = arctan((l_r / L) tan(δ))
        
        This formulation is valid under Assumption 1: v ∈ [0, 15] m/s
        where tire slip is negligible.
        
        Args:
            st: Full state vector [x, y, ψ, v, δ]ᵀ (Eq. 3)
            con: Control vector [a, ξ]ᵀ (Eq. 3)
        
        Returns:
            State derivative [ẋ, ẏ, ψ̇, v̇, δ̇]ᵀ as CasADi vertcat
        """
        # Extract state components (Eq. 3)
        # st = [x, y, ψ, v, δ]ᵀ where indices are [0, 1, 2, 3, 4]
        psi, v, delta = st[2], st[3], st[4]
        
        # Extract control inputs (Eq. 3)
        # con = [a, ξ]ᵀ where indices are [0, 1]
        a, xi = con[0], con[1]

        # Eq. (2): Slip angle β from rear-axle-to-CoG geometry
        # β = arctan((l_r / L) tan(δ))
        # This accounts for the offset between rear axle and center of gravity
        beta = atan(self.Lr / self.L * tan(delta))

        # Unit direction vector of velocity (heading + slip)
        # This gives the actual velocity direction considering slip angle
        self.dx = cos(psi + beta)  # x-component of velocity direction
        self.dy = sin(psi + beta)  # y-component of velocity direction

        # Eq. (1): Yaw rate from kinematic bicycle geometry
        # ψ̇ = (v/L) cos(β) tan(δ)
        self.dpsi = v / self.L * cos(beta) * tan(delta)

        # Compute aerodynamic drag if enabled
        # F_drag = 0.5 * ρ * C_d * A * v²
        # a_drag = F_drag / mass
        if self.drag_enabled:
            a_drag = 0.5 * self.rho * self.C_d * self.A * v**2 / self.mass
            a_net = a - a_drag  # Net acceleration considering drag
        else:
            a_net = a  # Pure kinematic (no drag)

        # Return time derivatives of full augmented state (Eq. 1)
        return vertcat(
            v * self.dx,   # ẋ = v cos(ψ + β)
            v * self.dy,   # ẏ = v sin(ψ + β)
            self.dpsi,     # ψ̇ = (v/L) cos(β) tan(δ)
            a_net,         # v̇ = a - a_drag (with optional drag)
            xi             # δ̇ = ξ (direct control of steering rate)
        )

    def f(self, st, con):
        """Reduced dynamics used for prediction (legacy function).
        
        Returns only kinematic states [ẋ, ẏ, ψ̇] for compatibility with
        older code that treats velocity and steering as controls directly.
        
        Note: Different control convention than ode()
        - Here: con = [v, δ] (velocity and steering as inputs)
        - In ode(): con = [a, ξ] (acceleration and steering rate)
        
        This function preserves original behavior for backward compatibility
        but is not used in the main NMPC loop (which uses ode()).
        
        Args:
            st: State vector where ψ is at index 2
            con: Control vector [v, δ] (different from ode convention!)
        
        Returns:
            Kinematic derivatives [ẋ, ẏ, ψ̇]ᵀ
        """
        psi = st[2]
        v, delta = con[0], con[1]

        # Initialize attributes for explicit state tracking
        self.dx = None
        self.dy = None
        self.dpsi = None

        # Choose kinematic variant based on model type:
        
        # 'cog' -> Center-of-gravity model (default, uses slip angle β)
        if self.type == 'cog':
            # Eq. (2): Account for rear-axle offset
            beta = atan(self.Lr / self.L * tan(delta))
            self.dx = cos(psi + beta)
            self.dy = sin(psi + beta)
            self.dpsi = v / self.L * cos(beta) * tan(delta)

        # 'fac' -> Front-axle approximation (heading + steering angle)
        # Simpler model assuming front wheel is reference point
        if self.type == 'fac':
            self.dx = cos(psi + delta)
            self.dy = sin(psi + delta)
            self.dpsi = v / self.L * sin(delta)

        # 'rac' -> Rear-axle / unicycle-like model (no slip or offset)
        # Simplest model, often used for path planning
        if self.type == 'rac':
            self.dx = cos(psi)
            self.dy = sin(psi)
            self.dpsi = v / self.L * tan(delta)

        # Return reduced kinematic derivatives
        return vertcat(
            v * self.dx,   # ẋ
            v * self.dy,   # ẏ
            self.dpsi      # ψ̇
        )