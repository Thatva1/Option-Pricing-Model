"""
Finite Difference Methods (FDM) for Option Pricing.

Solves the Black-Scholes PDE numerically on a grid:
    ∂V/∂t + 0.5 σ² S² ∂²V/∂S² + (r-q) S ∂V/∂S - rV = 0

Schemes implemented:
    1. Explicit (FTCS) — conditionally stable, fast, lower accuracy
    2. Implicit (BTCS) — unconditionally stable, slower, good accuracy
    3. Crank-Nicolson  — unconditionally stable, medium speed, O(Δt²) best accuracy

Supports:
    - European and American options (call/put)
    - Continuous dividend yield
    - Complex boundary conditions

References:
    Wilmott, P. (2006). "Paul Wilmott on Quantitative Finance."
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded


# ---------------------------------------------------------------------------
# Explicit FTCS (Forward Time, Central Space)
# ---------------------------------------------------------------------------

def explicit_fdm(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    american: bool = False,
    N_S: int = 200,
    N_t: int = 2000,
    S_max_mult: float = 3.0,
) -> float:
    """
    Price an option using the Explicit (FTCS) finite difference scheme.

    Conditionally stable: requires dt <= dS² / (σ² S_max²) approximately.
    We use a high N_t by default to ensure stability.

    Parameters
    ----------
    S : float
        Current spot price.
    K : float
        Strike price.
    T : float
        Time to expiry (years).
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    q : float
        Dividend yield.
    option_type : str
        'call' or 'put'.
    american : bool
        If True, check for early exercise at each time step.
    N_S : int
        Number of price grid points.
    N_t : int
        Number of time steps.
    S_max_mult : float
        S_max = S_max_mult * K.

    Returns
    -------
    float
        Option price.
    """
    is_call = option_type.lower() == "call"
    S_max = S_max_mult * K
    dS = S_max / N_S
    dt = T / N_t

    # Price grid
    S_grid = np.linspace(0, S_max, N_S + 1)
    j_indices = np.arange(N_S + 1)

    # Terminal condition (payoff at T)
    if is_call:
        V = np.maximum(S_grid - K, 0.0)
    else:
        V = np.maximum(K - S_grid, 0.0)

    # Coefficients for interior nodes (j = 1, ..., N_S-1)
    j = j_indices[1:-1]
    a_j = 0.5 * dt * (sigma**2 * j**2 - (r - q) * j)
    b_j = 1 - dt * (sigma**2 * j**2 + r)
    c_j = 0.5 * dt * (sigma**2 * j**2 + (r - q) * j)

    # Time-stepping (backward from T to 0)
    for _ in range(N_t):
        V_new = np.zeros_like(V)
        V_new[1:-1] = a_j * V[:-2] + b_j * V[1:-1] + c_j * V[2:]

        # Boundary conditions
        if is_call:
            V_new[0] = 0.0
            V_new[-1] = S_max - K * np.exp(-r * (_ + 1) * dt)
        else:
            V_new[0] = K * np.exp(-r * (_ + 1) * dt)
            V_new[-1] = 0.0

        # American early exercise
        if american:
            if is_call:
                intrinsic = np.maximum(S_grid - K, 0.0)
            else:
                intrinsic = np.maximum(K - S_grid, 0.0)
            V_new = np.maximum(V_new, intrinsic)

        V = V_new

    # Interpolate to get price at S
    idx = int(S / dS)
    idx = min(idx, N_S - 1)
    weight = (S - S_grid[idx]) / dS
    return float(V[idx] + weight * (V[idx + 1] - V[idx]))


# ---------------------------------------------------------------------------
# Implicit BTCS (Backward Time, Central Space)
# ---------------------------------------------------------------------------

def implicit_fdm(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    american: bool = False,
    N_S: int = 200,
    N_t: int = 500,
    S_max_mult: float = 3.0,
) -> float:
    """
    Price an option using the Implicit (BTCS) finite difference scheme.

    Unconditionally stable — allows larger time steps than explicit.

    Solves a tridiagonal system at each time step via Thomas algorithm.
    """
    is_call = option_type.lower() == "call"
    S_max = S_max_mult * K
    dS = S_max / N_S
    dt = T / N_t

    S_grid = np.linspace(0, S_max, N_S + 1)

    # Terminal condition
    if is_call:
        V = np.maximum(S_grid - K, 0.0)
    else:
        V = np.maximum(K - S_grid, 0.0)

    # Coefficients for interior nodes
    j = np.arange(1, N_S)
    a_j = -0.5 * dt * (sigma**2 * j**2 - (r - q) * j)
    b_j = 1 + dt * (sigma**2 * j**2 + r)
    c_j = -0.5 * dt * (sigma**2 * j**2 + (r - q) * j)

    # Build banded matrix for solve_banded
    # Shape: (3, N_S - 1) for tridiagonal
    M = N_S - 1  # interior points
    ab = np.zeros((3, M))
    ab[0, 1:] = c_j[:-1]   # upper diagonal
    ab[1, :] = b_j          # main diagonal
    ab[2, :-1] = a_j[1:]    # lower diagonal

    for n in range(N_t):
        rhs = V[1:-1].copy()

        # Boundary conditions
        if is_call:
            bc_low = 0.0
            bc_high = S_max - K * np.exp(-r * (n + 1) * dt)
        else:
            bc_low = K * np.exp(-r * (n + 1) * dt)
            bc_high = 0.0

        rhs[0] -= a_j[0] * bc_low
        rhs[-1] -= c_j[-1] * bc_high

        # Solve tridiagonal system
        V_interior = solve_banded((1, 1), ab, rhs)

        V[0] = bc_low
        V[1:-1] = V_interior
        V[-1] = bc_high

        # American early exercise
        if american:
            if is_call:
                intrinsic = np.maximum(S_grid - K, 0.0)
            else:
                intrinsic = np.maximum(K - S_grid, 0.0)
            V = np.maximum(V, intrinsic)

    # Interpolate
    idx = int(S / dS)
    idx = min(idx, N_S - 1)
    weight = (S - S_grid[idx]) / dS
    return float(V[idx] + weight * (V[idx + 1] - V[idx]))


# ---------------------------------------------------------------------------
# Crank-Nicolson (average of explicit + implicit)
# ---------------------------------------------------------------------------

def crank_nicolson(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    american: bool = False,
    N_S: int = 200,
    N_t: int = 500,
    S_max_mult: float = 3.0,
    theta_weight: float = 0.5,
) -> float:
    """
    Price an option using the Crank-Nicolson finite difference scheme.

    Unconditionally stable with O(Δt²) accuracy — best of the three schemes.

    Uses theta_weight = 0.5 (classic Crank-Nicolson). Set to 1.0 for
    fully implicit, 0.0 for fully explicit.

    Parameters
    ----------
    theta_weight : float
        Blending parameter (0 = explicit, 0.5 = CN, 1 = implicit).
    """
    is_call = option_type.lower() == "call"
    th = theta_weight
    S_max = S_max_mult * K
    dS = S_max / N_S
    dt = T / N_t

    S_grid = np.linspace(0, S_max, N_S + 1)

    # Terminal condition
    if is_call:
        V = np.maximum(S_grid - K, 0.0)
    else:
        V = np.maximum(K - S_grid, 0.0)

    # Coefficients
    j = np.arange(1, N_S)
    alpha_j = 0.5 * dt * (sigma**2 * j**2 - (r - q) * j)
    beta_j = dt * (sigma**2 * j**2 + r)
    gamma_j = 0.5 * dt * (sigma**2 * j**2 + (r - q) * j)

    # LHS (implicit) tridiagonal matrix coefficients
    M = N_S - 1
    ab_lhs = np.zeros((3, M))
    ab_lhs[0, 1:] = -th * gamma_j[:-1]      # upper
    ab_lhs[1, :] = 1 + th * beta_j           # main
    ab_lhs[2, :-1] = -th * alpha_j[1:]       # lower

    for n in range(N_t):
        # RHS: (1 - theta) * explicit contribution
        rhs = np.zeros(M)
        rhs += (1 - th) * alpha_j * V[:-2]
        rhs += (1 - (1 - th) * beta_j) * V[1:-1]
        rhs += (1 - th) * gamma_j * V[2:]

        # Boundary conditions
        if is_call:
            bc_low = 0.0
            bc_high = S_max - K * np.exp(-r * (n + 1) * dt)
        else:
            bc_low = K * np.exp(-r * (n + 1) * dt)
            bc_high = 0.0

        rhs[0] += th * alpha_j[0] * bc_low + (1 - th) * alpha_j[0] * V[0]
        rhs[-1] += th * gamma_j[-1] * bc_high + (1 - th) * gamma_j[-1] * V[-1]

        # Correct: subtract old boundary contribution already in rhs, add new
        # Actually the explicit part already uses V[0] and V[-1], so we need
        # to adjust for the implicit side
        rhs[0] = rhs[0] - (1 - th) * alpha_j[0] * V[0] + th * alpha_j[0] * bc_low
        rhs[-1] = rhs[-1] - (1 - th) * gamma_j[-1] * V[-1] + th * gamma_j[-1] * bc_high

        # Rebuild rhs properly
        rhs = np.zeros(M)
        rhs += (1 - th) * alpha_j * V[:-2]
        rhs += (1 - (1 - th) * beta_j) * V[1:-1]
        rhs += (1 - th) * gamma_j * V[2:]
        rhs[0] += th * alpha_j[0] * bc_low
        rhs[-1] += th * gamma_j[-1] * bc_high

        # Solve
        V_interior = solve_banded((1, 1), ab_lhs, rhs)

        V[0] = bc_low
        V[1:-1] = V_interior
        V[-1] = bc_high

        # American early exercise
        if american:
            if is_call:
                intrinsic = np.maximum(S_grid - K, 0.0)
            else:
                intrinsic = np.maximum(K - S_grid, 0.0)
            V = np.maximum(V, intrinsic)

    # Interpolate
    idx = int(S / dS)
    idx = min(idx, N_S - 1)
    weight = (S - S_grid[idx]) / dS
    return float(V[idx] + weight * (V[idx + 1] - V[idx]))


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    american: bool = False,
    method: str = "crank-nicolson",
    N_S: int = 200,
    N_t: int = 500,
) -> float:
    """
    Price an option using finite differences.

    Parameters
    ----------
    method : str
        'explicit', 'implicit', or 'crank-nicolson'.
    """
    method = method.lower().strip().replace("_", "-")
    if method == "explicit":
        return explicit_fdm(S, K, T, r, sigma, q, option_type, american, N_S, max(N_t, 2000))
    elif method == "implicit":
        return implicit_fdm(S, K, T, r, sigma, q, option_type, american, N_S, N_t)
    elif method in ("crank-nicolson", "cn"):
        return crank_nicolson(S, K, T, r, sigma, q, option_type, american, N_S, N_t)
    else:
        raise ValueError(f"method must be 'explicit', 'implicit', or 'crank-nicolson', got '{method}'")
