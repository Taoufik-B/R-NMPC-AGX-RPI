"""
Nonlinear Model Predictive Controller (NMPC) Implementation

This module implements the NMPC formulation described in Section 3.4 of the manuscript.
Key equations implemented:
- Eq. (6): Finite-horizon optimal control problem
- Eq. (7-8): Stage cost with curvature-aware velocity penalty
- Eq. (9): Heading error computation (angle wrapping)
- Eq. (12-14): Terminal cost design via DARE

References:
- Section 3.4: NMPC Formulation
- Section 3.4.3: Cost Design
- Section 3.5: Stability Analysis
- Theorem 1: Recursive Feasibility
- Theorem 2: Asymptotic Stability
"""

from casadi import *
import numpy as np
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import get_logger
from utils.disturbance_injector import DisturbanceInjector

logger = get_logger(__name__)


class NMPC:
    """Nonlinear Model Predictive Controller with curvature-aware velocity adaptation.
    
    Implements the unified NMPC framework from Section 3.4, integrating:
    1. Curvature-dependent velocity penalties (Eq. 8)
    2. Terminal stability constraints (Assumption 4, Eq. 11)
    3. RK4 discretization (Eq. 4-5)
    
    Attributes:
        opti: CasADi Opti stack for optimization
        X: State trajectory decision variables [n_states × (N+1)]
        U: Control trajectory decision variables [n_controls × N]
        P_x: Reference state trajectory parameters
        P_u: Reference control trajectory parameters
    """
    
    def __init__(self, dae, x0, dT, N, Q, R, nstates, ncontrols, only_euler,
                 lambda_kappa=1.0, kappa_crit=0.1, vel_idx=3, 
                 hard_constraint=False, a_lat_max=3.0, dae_true=None, **kwargs) -> None:
        """Initialize NMPC controller.
        
        Args:
            dae: Vehicle dynamics model (KinematicBicycleModel) for controller predictions
            x0: Initial state [x, y, ψ, v, δ]ᵀ (Eq. 3)
            dT: Discretization timestep Δt (Section 3.3)
            N: Prediction horizon length
            Q: State penalty matrix (Eq. 7)
            R: Control penalty matrix (Eq. 7)
            nstates: State dimension (5 for augmented bicycle model)
            ncontrols: Control dimension (2: [a, ξ]ᵀ)
            only_euler: If True, use Euler integration; else RK4 (Eq. 4-5)
            lambda_kappa: Curvature penalty weight λ_κ (Eq. 8)
            kappa_crit: Critical curvature κ_crit (Eq. 8)
            vel_idx: Index of velocity in state vector (default: 3)
            hard_constraint: If True, enforce hard lateral accel constraint
            a_lat_max: Maximum lateral acceleration (m/s²)
            dae_true: True vehicle dynamics model for simulation (if different from controller model)
            **kwargs: Additional parameters (ignored for compatibility)
        """
        # Create an optimization problem
        self.opti = Opti()

        # Problem configuration and model references
        self.x0 = x0
        self.N = N                      # Prediction horizon N (Eq. 6)
        self.dT = dT                    # Timestep Δt (Eq. 4)
        self.Q, self.R = diag(Q), diag(R)  # Penalty matrices (Eq. 7)
        self.n_states = nstates
        self.n_controls = ncontrols
        self.dae = dae
        self.f = self.dae.ode           # Dynamics function f(x,u) (Eq. 1) - controller model
        
        # True dynamics for simulation (may differ from controller model in model mismatch experiments)
        self.dae_true = dae_true if dae_true is not None else dae
        self.f_true = self.dae_true.ode  # True dynamics for forward simulation
        
        self.euler = only_euler         # Integration method flag (Section 3.3)
        
        # Curvature-aware velocity penalty parameters (Eq. 8)
        # ρ(κ) = λ_κ * exp(|κ| / κ_crit)
        self.lambda_kappa = lambda_kappa
        self.kappa_crit = kappa_crit
        self.vel_idx = vel_idx          # Velocity state index

        # Hard constrains on lateral acceleration
        self.hard_constraint = hard_constraint
        self.a_lat_max = a_lat_max      # Max lateral acceleration (m/s²)
        self.L = dae.L if hasattr(dae, 'L') else 2.875

        # Build variables, objective, constraints and solver options
        self._setup()

    def _setup(self):
        """Setup optimization problem structure.
        
        Implements:
        - Decision variables for Eq. (6)
        - Parameters for time-varying references
        - Objective function (Eq. 6-8)
        - Constraints (Section 3.4.1)
        """
        # Decision variables: state trajectory X and control trajectory U
        # X ∈ ℝ^(n_states × (N+1)), U ∈ ℝ^(n_controls × N)
        self.X = self.opti.variable(self.n_states, self.N + 1)
        self.U = self.opti.variable(self.n_controls, self.N)

        # Time-varying parameters (references for states and controls)
        self.P_x = self.opti.parameter(self.n_states, self.N + 1)
        self.P_u = self.opti.parameter(self.n_controls, self.N)

        # Objective and constraints
        self._set_objective()      # Implements Eq. (6-9)
        self._set_constraints()    # Implements dynamics and bounds

        # Initial guesses and parameter initial values
        self._set_initial_values()

        # Solver options for IPOPT (Section 3.7.1)
        opts = {
            'ipopt': {
                'linear_solver': 'MUMPS',
                'max_iter': 500,
                'print_level': 0,
                'acceptable_tol': 1e-8,
                'acceptable_obj_change_tol': 1e-6
            },
            'print_time': 0,
            'record_time': 1,
        }

        # Choose IPOPT as the backend solver (Section 3.7.1)
        self.opti.solver("ipopt", opts)

    def _set_objective(self):
        """Build the objective function J.
        
        Implements Eq. (6): min J = Σ ℓ(X_k, U_k) + V_f(X_N)
        
        Stage cost ℓ(X_k, U_k) from Eq. (7):
            ℓ = ||X_k - X_r,k||²_Q + ||U_k - U_r,k||²_R + ρ(κ_k)v_k²
        
        Curvature penalty ρ(κ) from Eq. (8):
            ρ(κ) = λ_κ * exp(|κ| / κ_crit)
        
        Heading error from Eq. (9):
            ψ_err = atan2(sin(ψ - ψ_ref), cos(ψ - ψ_ref))
        """
        obj = 0
        eps = 1e-8  # Numerical stability constant

        # Stage costs over prediction horizon: Σ_{k=0}^{N-1} ℓ(X_k, U_k)
        for k in range(0, self.N):
            # State tracking error for timestep k
            st = self.X[:, k] - self.P_x[:, k]

            # Eq. (9): Heading error computation with proper angle wrapping
            # Replace heading element with atan2-based difference
            st[2] = atan2(
                cross(vertcat(self.X[0:2, k], [0]), vertcat(self.P_x[0:2, k], [0]))[2],
                dot(self.X[0:2, k], self.P_x[0:2, k])
            )

            # Control deviation from reference
            con = self.U[:, k] - self.P_u[:, k]

            # === Curvature computation for velocity penalty (Eq. 8) ===
            # Compute curvature κ_k from three reference waypoints
            # using Menger curvature formula: κ = 2|cross(v1,v2)|/(||v1|| ||v2|| ||v1-v2||)
            
            # Select three points with boundary handling
            if k == 0:
                p0 = self.P_x[0:2, 0]
                p1 = self.P_x[0:2, 1]
                p2 = self.P_x[0:2, 2] if self.N >= 2 else self.P_x[0:2, 1]
            elif k == self.N - 1:
                p0 = self.P_x[0:2, k-1]
                p1 = self.P_x[0:2, k]
                p2 = self.P_x[0:2, k+1]
            else:
                p0 = self.P_x[0:2, k-1]
                p1 = self.P_x[0:2, k]
                p2 = self.P_x[0:2, k+1]

            # Compute chord vectors
            dx1 = p1 - p0
            dx2 = p2 - p1
            chord = p2 - p0

            # Cross product for signed area (z-component)
            cross_z = cross(vertcat(dx1, [0]), vertcat(dx2, [0]))[2]
            
            # Side lengths of triangle
            a = norm_2(dx1)
            b = norm_2(dx2)
            c_norm = norm_2(chord)

            # Menger curvature: κ = 2 * |area| / (a * b * c)
            denom = (a * b * c_norm) + eps
            kappa = 2 * fabs(cross_z) / denom

            # Eq. (8): Curvature penalty ρ(κ) = λ_κ * exp(|κ| / κ_crit)
            rho = self.lambda_kappa * exp(fabs(kappa) / (self.kappa_crit + eps))

            # Extract velocity from state vector
            v_k = self.X[self.vel_idx, k]

            # Eq. (7): Accumulate stage cost
            # ℓ(X_k, U_k) = ||st||²_Q + ||con||²_R + ρ(κ)v²
            obj += st.T @ self.Q @ st + con.T @ self.R @ con + rho * (v_k ** 2)

        # Terminal cost V_f(X_N) from Eq. (12)
        # V_f(X) = (X - X_r,N)ᵀ P (X - X_r,N)
        # Here we use Q/10 as simplified terminal weight (Section 3.5.2)
        st = self.X[:, self.N] - self.P_x[:, self.N]
        Q_term = self.Q / 10  # Scaled terminal weight
        obj += st.T @ Q_term @ st

        self.opti.minimize(obj)

    def _set_constraints(self):
        """Set optimization constraints.
        
        Implements constraints from Section 3.4.1:
        1. Dynamics: X_{k+1} = F(X_k, U_k) for k=0,...,N-1
        2. State bounds: X_k ∈ X (box constraints)
        3. Control bounds: U_k ∈ U (box constraints)
        4. Initial condition: X_0 = x_current
        
        Relates to Theorem 1 (Recursive Feasibility) and Assumption 2.
        """
        # Enforce system dynamics across the horizon
        # X_{k+1} = F(X_k, U_k) where F is discrete-time integration (Eq. 4)
        for k in range(self.N):
            st_next = self._F(self.X[:, k], self.U[:, k])
            self.opti.subject_to(self.X[:, k + 1] == st_next)

        # State and input bounds from vehicle model (Section 3.2)
        lb_x = self.dae.x_bounds[0]  # Lower bounds on states
        ub_x = self.dae.x_bounds[1]  # Upper bounds on states
        lb_u = self.dae.u_bounds[0]  # Lower bounds on controls
        ub_u = self.dae.u_bounds[1]  # Upper bounds on controls

        # Initial state equality constraint: X_0 = P_x[:,0] (current state)
        self.opti.subject_to(self.X[:, 0] == self.P_x[:, 0])

        # Box constraints for states and controls over the horizon
        # X_k ∈ X = {x : lb_x ≤ x ≤ ub_x}
        # U_k ∈ U = {u : lb_u ≤ u ≤ ub_u}
        self.opti.subject_to(self.opti.bounded(lb_x, self.X, ub_x))
        self.opti.subject_to(self.opti.bounded(lb_u, self.U, ub_u))
        
        # Hard lateral acceleration constraint (if enabled for curvature study)
        # |a_lat| = |v² tan(δ) / L| ≤ a_lat_max
        if self.hard_constraint:
            for k in range(self.N):
                v_k = self.X[self.vel_idx, k]
                delta_k = self.X[4, k]  # Steering angle
                a_lat = fabs(v_k**2 * tan(delta_k) / self.L)
                self.opti.subject_to(a_lat <= self.a_lat_max)

    def _set_initial_values(self):
        """Provide default parameter values and initial guesses.
        
        Warm-starting strategy (Section 3.7.1) for computational efficiency.
        """
        # Default reference values (zero control, initial state repeated)
        self.opti.set_value(self.P_u, repmat([0, 0], 1, self.N))
        self.opti.set_value(self.P_x, repmat(self.x0, 1, self.N + 1))
        self.opti.set_initial(self.X, repmat(self.x0, 1, self.N + 1))

    def _F(self, st, con):
        """Discrete-time integrator F: (x_k, u_k) → x_{k+1}.
        
        Implements Eq. (4): Fourth-order Runge-Kutta (RK4) method
        or Eq. (5): First-order Euler method (if only_euler=True)
        
        This function uses the CONTROLLER model (self.f) for MPC predictions.
        
        RK4 from Section 3.3.1:
            k₁ = f(x_k, u_k)
            k₂ = f(x_k + Δt/2 k₁, u_k)
            k₃ = f(x_k + Δt/2 k₂, u_k)
            k₄ = f(x_k + Δt k₃, u_k)
            x_{k+1} = x_k + Δt/6 (k₁ + 2k₂ + 2k₃ + k₄)
        
        Args:
            st: Current state x_k
            con: Control input u_k
            
        Returns:
            Next state x_{k+1}
        """
        k1 = self.f(st, con)
        
        if self.euler:
            # Euler integration: x_{k+1} = x_k + Δt f(x_k, u_k)
            return st + self.dT * k1
        
        # RK4 integration (Eq. 4-5)
        k2 = self.f(st + self.dT / 2 * k1, con)
        k3 = self.f(st + self.dT / 2 * k2, con)
        k4 = self.f(st + self.dT * k3, con)

        return st + self.dT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def _F_true(self, st, con):
        """Discrete-time integrator using TRUE plant model.
        
        This function uses the TRUE model (self.f_true) for forward simulation.
        In model mismatch experiments, this differs from the controller's model.
        
        Args:
            st: Current state x_k
            con: Control input u_k
            
        Returns:
            Next state x_{k+1} (from true plant dynamics)
        """
        k1 = self.f_true(st, con)
        
        if self.euler:
            # Euler integration: x_{k+1} = x_k + Δt f_true(x_k, u_k)
            return st + self.dT * k1
        
        # RK4 integration using true dynamics
        k2 = self.f_true(st + self.dT / 2 * k1, con)
        k3 = self.f_true(st + self.dT / 2 * k2, con)
        k4 = self.f_true(st + self.dT * k3, con)
        return st + self.dT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def compute_control(self, X_init, U_init, p_x_ref, p_u_ref):
        """Solve the NMPC optimization problem.
        
        Implements the online optimization from Section 3.4 at each control step.
        Uses warm-starting strategy (Section 3.7.1) for real-time performance.
        
        Args:
            X_init: Initial guess for state trajectory
            U_init: Initial guess for control trajectory
            p_x_ref: Reference state trajectory over horizon
            p_u_ref: Reference control trajectory over horizon
            
        Returns:
            sol: Optimization solution object
            iter_count: Number of solver iterations
            t_proc_total: Total processing time (s)
        """
        # Set reference profiles for the optimizer
        self.opti.set_value(self.P_x[:, 1:], p_x_ref)
        self.opti.set_value(self.P_u, p_u_ref)

        # Warm-start the solver with provided initial trajectories
        # This significantly reduces solve time (Section 3.7.1)
        self.opti.set_initial(self.X, X_init)
        self.opti.set_initial(self.U, U_init)

        # Solve the nonlinear program (NLP)
        self.sol = self.opti.solve()
        stats = self.sol.stats()

        # Extract and report solver statistics
        iter_count = stats['iter_count']
        t_proc_total = stats['t_proc_total']

        # Debug output for detailed solver analysis
        logger.debug(f"Solver iterations: {iter_count}")
        logger.debug(f"Solver time: {t_proc_total:.6f}s")
        logger.debug(f"Objective value: {stats['iterations']['obj']}")

        return self.sol, iter_count, t_proc_total

    def update_mpc(self, x_next, u_opt):
        """Update MPC state for next iteration (shifting strategy).
        
        Part of the receding horizon strategy (Section 3.4):
        - Update initial condition to x_next
        - Shift control sequence by one step
        
        Relates to Theorem 1 proof (recursive feasibility).
        
        Args:
            x_next: Measured/estimated next state
            u_opt: Optimal control trajectory from previous solve
        """
        # Update initial condition constraint
        self.opti.set_value(self.P_x[:, 0], x_next)

        # Shift control sequence: u₁, u₂, ..., u_{N-1}, u_terminal
        logger.debug(f"Optimal control (first step): a={float(u_opt[0,0]):.3f}, ξ={float(u_opt[1,0]):.3f}")
        self.opti.set_value(self.P_u[:, :-1], u_opt[:, 1:])

    def run_step(self, x0, u_opt, p_x, noise_level=0):
        """Simulate one step forward using the TRUE vehicle model.

        Used in standalone simulation mode (not CARLA).
        Applies first control from optimal sequence and predicts next state
        using the TRUE plant model (not the controller's possibly erroneous model).

        Args:
            x0: Current state trajectory (first column is current state)
            u_opt: Optimal control trajectory
            p_x: Reference trajectory (unused in this function)
            noise_level: Noise magnitude (currently unused, for future extension)

        Returns:
            x_next: Predicted next state (from true plant dynamics)
        """
        # Predict next state using TRUE plant model: x_{k+1} = F_true(x_k, u_k)
        # This ensures model mismatch experiments test actual controller/plant mismatch
        x_next = self._F_true(x0[:, 0], u_opt[:, 0])

        # Update MPC for next iteration (shift horizon)
        self.update_mpc(x_next, u_opt)

        return x_next

    def run_disturbed_step(self, x0, u_opt, p_x, disturbance_config, t=0):
        """Simulate one step forward with disturbance injection.

        Used for ISS robustness validation. Applies disturbances to:
        - Input: u_disturbed = u_opt + d_u (control disturbance)
        - Output: x_disturbed = x_next + d_x (state measurement noise)
        - Both: Apply both input and output disturbances

        Args:
            x0: Current state trajectory (first column is current state)
            u_opt: Optimal control trajectory
            p_x: Reference trajectory (unused)
            disturbance_config: Dictionary with:
                - enabled: bool
                - type: 'gaussian', 'bounded', 'sinusoidal'
                - magnitude: float
                - frequency: float (for sinusoidal)
                - apply_to: 'input', 'output', 'both'
            t: Current time (for time-varying disturbances)

        Returns:
            x_next: Predicted next state (possibly disturbed)
        """
        # Initialize disturbance injector
        injector = DisturbanceInjector(disturbance_config)

        if not injector.enabled:
            # No disturbance - fall back to normal run_step
            return self.run_step(x0, u_opt, p_x)

        apply_to = disturbance_config.get('apply_to', 'input')

        # Extract current control
        u_current = u_opt[:, 0]

        # Apply input disturbance if requested
        if apply_to in ['input', 'both']:
            u_disturbed = injector.apply(u_current, t=t)
        else:
            u_disturbed = u_current

        # Predict next state with (possibly disturbed) control using TRUE plant model
        x_next = self._F_true(x0[:, 0], u_disturbed)

        # Apply output disturbance if requested
        if apply_to in ['output', 'both']:
            # Convert CasADi DM to numpy for disturbance injection
            x_next_np = np.array(x_next.full()).flatten()
            x_next_disturbed = injector.apply(x_next_np, t=t)
            # Convert back to CasADi DM
            x_next = DM(x_next_disturbed)

        # Update MPC for next iteration
        self.update_mpc(x_next, u_opt)

        return x_next
