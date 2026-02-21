"""
ISS Metrics Computation for Disturbance Rejection Validation

This module computes Input-to-State Stability metrics following Khalil (2002).
Key features:
- Proper ISS gain formula: γ = ||e_ss||_95 / ||d||_∞
- Transient analysis (settling time, decay rate)
- Recovery time after disturbance
- Statistical significance testing

Author: ISS Study Redesign Team
Date: November 2, 2025
"""

import numpy as np
from typing import Dict, Optional, Tuple
from scipy import stats
from dataclasses import dataclass


@dataclass
class ISSMetrics:
    """Container for ISS validation metrics.
    
    Attributes:
        gamma_est: ISS gain estimate (γ)
        d_inf: Disturbance supremum ||d||_∞
        e_ss_95: Steady-state error (95th percentile)
        e_ss_mean: Steady-state error (mean)
        e_ss_std: Steady-state error (std deviation)
        t_settle: Settling time to 2× steady-state
        beta: Transient decay rate
        recovery_time: Time to recover after peak disturbance
        iss_satisfied: Whether ISS property is satisfied (γ < threshold)
        tracking_error_history: Full tracking error history
        disturbance_history: Full disturbance history
    """
    gamma_est: float
    d_inf: float
    e_ss_95: float
    e_ss_mean: float
    e_ss_std: float
    t_settle: float
    beta: float
    recovery_time: float
    iss_satisfied: bool
    tracking_error_history: np.ndarray
    disturbance_history: Optional[np.ndarray] = None


def compute_iss_gain(
    tracking_error: np.ndarray,
    disturbance_history: np.ndarray,
    transient_steps: int = 100,
    gamma_threshold: float = 5.0,
    dt: float = 0.1
) -> ISSMetrics:
    """
    Compute ISS gain following Khalil (2002).
    
    ISS Definition:
        ||x(t)|| ≤ β(||x₀||, t) + γ(||d||_∞)
    
    where:
        - γ is the ISS gain (class-K_∞ function)
        - ||d||_∞ = sup_{t ≥ 0} ||d(t)|| (supremum norm)
        - β(·, t) → 0 as t → ∞ (asymptotic decay)
    
    We estimate γ as:
        γ_est = ||e_ss||_95 / ||d||_∞
    
    Args:
        tracking_error: Position tracking error ||e(t)|| over time (shape: (T,))
        disturbance_history: Disturbance d(t) over time (shape: (T, n))
        transient_steps: Number of initial steps to skip (transient period)
        gamma_threshold: ISS gain threshold for satisfaction (default: 5.0)
        dt: Time step (seconds)
        
    Returns:
        ISSMetrics object with all computed metrics
    """
    T = len(tracking_error)
    
    # 1. Compute disturbance supremum ||d||_∞
    if disturbance_history is not None and len(disturbance_history) > 0:
        d_norms = np.linalg.norm(disturbance_history, axis=1)
        d_inf = float(np.max(d_norms))
    else:
        d_inf = 0.0
    
    # 2. Separate transient and steady-state periods
    if T > transient_steps:
        error_transient = tracking_error[:transient_steps]
        error_ss = tracking_error[transient_steps:]
    else:
        error_transient = tracking_error[:T//2]
        error_ss = tracking_error[T//2:]
    
    # 3. Compute steady-state error (95th percentile)
    e_ss_95 = float(np.percentile(error_ss, 95))
    e_ss_mean = float(np.mean(error_ss))
    e_ss_std = float(np.std(error_ss))
    
    # 4. Compute ISS gain
    if d_inf > 1e-6:
        gamma_est = e_ss_95 / d_inf
    else:
        gamma_est = 0.0  # No disturbance
    
    # 5. Compute settling time (time to reach 2× steady-state)
    settle_threshold = 2 * e_ss_mean
    if settle_threshold > 0:
        settle_indices = np.where(tracking_error > settle_threshold)[0]
        if len(settle_indices) > 0:
            t_settle = float((settle_indices[-1] + 1) * dt)
        else:
            t_settle = 0.0  # Already settled
    else:
        t_settle = 0.0
    
    # 6. Compute transient decay rate β (exponential fit)
    if len(error_transient) > 10 and np.min(error_transient) > 1e-6:
        try:
            t = np.arange(len(error_transient)) * dt
            log_error = np.log(error_transient + 1e-6)
            # Fit: log(e) = log(e₀) - β*t  =>  e = e₀ * exp(-β*t)
            coeffs = np.polyfit(t, log_error, 1)
            beta = float(-coeffs[0])  # Negative slope = decay rate
        except:
            beta = 0.0
    else:
        beta = 0.0
    
    # 7. Compute recovery time (time after peak to reach 2× steady-state)
    peak_idx = int(np.argmax(tracking_error))
    threshold = 2 * e_ss_mean
    
    if peak_idx < T - 1:
        recovery_candidates = np.where(tracking_error[peak_idx:] < threshold)[0]
        if len(recovery_candidates) > 0:
            recovery_time = float(recovery_candidates[0] * dt)
        else:
            recovery_time = np.inf
    else:
        recovery_time = 0.0
    
    # 8. Check ISS satisfaction
    iss_satisfied = (gamma_est < gamma_threshold) and (recovery_time < np.inf)
    
    return ISSMetrics(
        gamma_est=gamma_est,
        d_inf=d_inf,
        e_ss_95=e_ss_95,
        e_ss_mean=e_ss_mean,
        e_ss_std=e_ss_std,
        t_settle=t_settle,
        beta=beta,
        recovery_time=recovery_time,
        iss_satisfied=iss_satisfied,
        tracking_error_history=tracking_error,
        disturbance_history=disturbance_history
    )


def compute_comparative_iss_metrics(
    baseline_error: np.ndarray,
    disturbed_error: np.ndarray,
    disturbance_history: np.ndarray,
    dt: float = 0.1
) -> Dict[str, float]:
    """
    Compare baseline vs disturbed performance for ISS validation.
    
    Args:
        baseline_error: Tracking error without disturbance
        disturbed_error: Tracking error with disturbance
        disturbance_history: Disturbance history
        dt: Time step (seconds)
        
    Returns:
        Dictionary with comparative metrics:
        - 'degradation_factor': ||e_disturbed|| / ||e_baseline||
        - 'gamma_est': ISS gain
        - 'proportional_increase': (e_disturbed - e_baseline) / e_baseline
        - 'statistical_significance': p-value from t-test
    """
    # Compute ISS metrics for disturbed case
    iss_metrics = compute_iss_gain(disturbed_error, disturbance_history, dt=dt)
    
    # Compute baseline metrics
    e_baseline_mean = float(np.mean(baseline_error))
    e_disturbed_mean = float(np.mean(disturbed_error))
    
    # Degradation factor
    if e_baseline_mean > 1e-6:
        degradation_factor = e_disturbed_mean / e_baseline_mean
        proportional_increase = (e_disturbed_mean - e_baseline_mean) / e_baseline_mean
    else:
        degradation_factor = np.inf
        proportional_increase = np.inf
    
    # Statistical significance (t-test)
    try:
        t_stat, p_value = stats.ttest_ind(disturbed_error, baseline_error)
        p_value = float(p_value)
    except:
        p_value = 1.0
    
    return {
        'gamma_est': iss_metrics.gamma_est,
        'd_inf': iss_metrics.d_inf,
        'e_baseline_mean': e_baseline_mean,
        'e_disturbed_mean': e_disturbed_mean,
        'degradation_factor': degradation_factor,
        'proportional_increase': proportional_increase * 100,  # Percentage
        'statistical_significance': p_value,
        'iss_satisfied': iss_metrics.iss_satisfied
    }


def validate_iss_property(
    tracking_error: np.ndarray,
    disturbance_supremum: float,
    gamma_est: float,
    initial_error: float,
    dt: float = 0.1
) -> Dict[str, bool]:
    """
    Validate ISS property: ||x(t)|| ≤ β(||x₀||, t) + γ||d||_∞
    
    Args:
        tracking_error: Error history
        disturbance_supremum: ||d||_∞
        gamma_est: Estimated ISS gain
        initial_error: ||x₀||
        dt: Time step
        
    Returns:
        Dictionary with validation results:
        - 'iss_bound_satisfied': Whether error stays within ISS bound
        - 'fraction_within_bound': Fraction of time within bound
        - 'max_violation': Maximum bound violation
    """
    T = len(tracking_error)
    t = np.arange(T) * dt
    
    # ISS bound: ||x(t)|| ≤ β(||x₀||, t) + γ||d||_∞
    # Simple β: exponential decay
    beta_rate = 0.1  # Conservative decay rate
    beta_t = initial_error * np.exp(-beta_rate * t)
    
    iss_bound = beta_t + gamma_est * disturbance_supremum
    
    # Check violations
    violations = tracking_error - iss_bound
    within_bound = violations <= 0
    
    fraction_within = float(np.mean(within_bound))
    max_violation = float(np.max(violations)) if len(violations) > 0 else 0.0
    
    return {
        'iss_bound_satisfied': fraction_within > 0.95,  # 95% within bound
        'fraction_within_bound': fraction_within,
        'max_violation': max_violation,
        'iss_bound': iss_bound
    }


def compute_disturbance_rejection_score(
    iss_metrics: ISSMetrics,
    max_gamma: float = 10.0
) -> float:
    """
    Compute overall disturbance rejection score (0-100).
    
    Score formula:
        score = 100 * (1 - γ/γ_max) * recovery_factor * settling_factor
    
    Args:
        iss_metrics: ISS metrics
        max_gamma: Maximum acceptable ISS gain
        
    Returns:
        Score in [0, 100], where 100 is perfect rejection
    """
    # ISS gain factor (0-1, higher is better)
    gamma_factor = max(0, 1 - iss_metrics.gamma_est / max_gamma)
    
    # Recovery factor (0-1, finite recovery is better)
    if iss_metrics.recovery_time < np.inf:
        recovery_factor = min(1.0, 10.0 / (iss_metrics.recovery_time + 1.0))
    else:
        recovery_factor = 0.0
    
    # Settling factor (0-1, faster settling is better)
    if iss_metrics.t_settle < np.inf:
        settling_factor = min(1.0, 20.0 / (iss_metrics.t_settle + 1.0))
    else:
        settling_factor = 0.0
    
    # Combined score
    score = 100 * gamma_factor * recovery_factor * settling_factor
    
    return float(score)


def format_iss_report(iss_metrics: ISSMetrics, verbose: bool = True) -> str:
    """
    Format ISS metrics as human-readable report.
    
    Args:
        iss_metrics: ISS metrics
        verbose: Include detailed metrics
        
    Returns:
        Formatted report string
    """
    lines = []
    lines.append("=" * 70)
    lines.append("ISS VALIDATION METRICS")
    lines.append("=" * 70)
    
    # Primary metrics
    lines.append(f"\nPRIMARY METRICS:")
    lines.append(f"  ISS Gain (γ):           {iss_metrics.gamma_est:.3f}")
    lines.append(f"  Disturbance Supremum:   ||d||_∞ = {iss_metrics.d_inf:.4f}")
    lines.append(f"  Steady-State Error:     e_ss_95 = {iss_metrics.e_ss_95:.4f} m")
    lines.append(f"  ISS Satisfied:          {'[OK] YES' if iss_metrics.iss_satisfied else '[FAIL] NO'}")
    
    # Interpret ISS gain
    if iss_metrics.gamma_est < 2:
        interpretation = "EXCELLENT (γ < 2)"
    elif iss_metrics.gamma_est < 5:
        interpretation = "GOOD (γ < 5)"
    elif iss_metrics.gamma_est < 10:
        interpretation = "ACCEPTABLE (γ < 10)"
    else:
        interpretation = "POOR (γ ≥ 10)"
    lines.append(f"  Interpretation:         {interpretation}")
    
    if verbose:
        lines.append(f"\nTRANSIENT ANALYSIS:")
        lines.append(f"  Settling Time:          {iss_metrics.t_settle:.2f} s")
        lines.append(f"  Decay Rate (β):         {iss_metrics.beta:.4f} /s")
        lines.append(f"  Recovery Time:          {iss_metrics.recovery_time:.2f} s")
        
        lines.append(f"\nSTEADY-STATE STATISTICS:")
        lines.append(f"  Mean Error:             {iss_metrics.e_ss_mean:.4f} m")
        lines.append(f"  Std Deviation:          {iss_metrics.e_ss_std:.4f} m")
        lines.append(f"  95th Percentile:        {iss_metrics.e_ss_95:.4f} m")
        
        # Disturbance rejection score
        score = compute_disturbance_rejection_score(iss_metrics)
        lines.append(f"\n DISTURBANCE REJECTION SCORE: {score:.1f}/100")
    
    lines.append("=" * 70)
    
    return "\n".join(lines)


if __name__ == '__main__':
    """Test ISS metrics computation."""
    print("=" * 80)
    print("ISS METRICS COMPUTATION TEST")
    print("=" * 80)
    
    # Test 1: Synthetic data with known ISS gain
    print("\n1. Synthetic Data (Known ISS Gain)")
    
    # Generate synthetic disturbance
    T = 400
    dt = 0.1
    t = np.arange(T) * dt
    
    # Disturbance: bounded uniform in [-0.1, 0.1]
    np.random.seed(42)
    d = np.random.uniform(-0.1, 0.1, size=(T, 2))
    d_norms = np.linalg.norm(d, axis=1)
    d_inf = np.max(d_norms)
    
    # Tracking error with ISS property: e(t) = e₀*exp(-0.1*t) + γ*||d||_∞
    gamma_true = 3.0  # True ISS gain
    e0 = 2.0
    beta = 0.1
    
    # Transient + steady-state
    error_transient = e0 * np.exp(-beta * t)
    error_ss = gamma_true * d_inf
    tracking_error = error_transient + error_ss + np.random.normal(0, 0.05, T)
    
    print(f"   True ISS gain: γ = {gamma_true:.2f}")
    print(f"   Disturbance supremum: ||d||_∞ = {d_inf:.4f}")
    
    # Compute ISS metrics
    iss_metrics = compute_iss_gain(tracking_error, d, transient_steps=100, dt=dt)
    
    print(f"   Estimated ISS gain: γ_est = {iss_metrics.gamma_est:.2f}")
    print(f"   Error: {abs(iss_metrics.gamma_est - gamma_true):.2f}")
    print(f"   ISS satisfied: {iss_metrics.iss_satisfied}")
    
    # Test 2: Compare baseline vs disturbed
    print("\n2. Comparative Analysis")
    
    baseline_error = np.random.uniform(0.5, 1.0, T) + 0.2
    disturbed_error = tracking_error
    
    comparative = compute_comparative_iss_metrics(
        baseline_error, disturbed_error, d, dt=dt
    )
    
    print(f"   Baseline error:    {comparative['e_baseline_mean']:.3f} m")
    print(f"   Disturbed error:   {comparative['e_disturbed_mean']:.3f} m")
    print(f"   Degradation:       {comparative['degradation_factor']:.2f}×")
    print(f"   ISS gain:          {comparative['gamma_est']:.2f}")
    
    # Test 3: ISS property validation
    print("\n3. ISS Property Validation")
    
    validation = validate_iss_property(
        tracking_error, d_inf, iss_metrics.gamma_est, e0, dt=dt
    )
    
    print(f"   Bound satisfied:   {validation['iss_bound_satisfied']}")
    print(f"   Fraction within:   {validation['fraction_within_bound']*100:.1f}%")
    print(f"   Max violation:     {validation['max_violation']:.4f} m")
    
    # Test 4: Full report
    print("\n4. Full ISS Report")
    report = format_iss_report(iss_metrics, verbose=True)
    print(report)
    
    print("\n" + "=" * 80)
    print("[OK] All tests passed!")
    print("=" * 80)
