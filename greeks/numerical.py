"""
Numerical Greeks via finite differences.

Used for models without closed-form Greek solutions (Monte Carlo,
Finite Difference, Heston, etc.). Also useful for validating
analytical Greeks.

Methods:
    Central difference:  f'(x) ≈ [f(x+h) - f(x-h)] / (2h)
    Second derivative:   f''(x) ≈ [f(x+h) - 2f(x) + f(x-h)] / h²
"""

from __future__ import annotations

from typing import Callable


def numerical_delta(
    pricer: Callable[..., float],
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    h: float | None = None,
) -> float:
    """
    Delta via central difference on S.

    Parameters
    ----------
    pricer : callable
        Pricing function with signature pricer(S, K, T, r, sigma, q, option_type).
    h : float or None
        Bump size. Defaults to 0.01 * S.
    """
    if h is None:
        h = 0.01 * S
    p_up = pricer(S + h, K, T, r, sigma, q, option_type=option_type)
    p_dn = pricer(S - h, K, T, r, sigma, q, option_type=option_type)
    return (p_up - p_dn) / (2 * h)


def numerical_gamma(
    pricer: Callable[..., float],
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    h: float | None = None,
) -> float:
    """Gamma via central second difference on S."""
    if h is None:
        h = 0.01 * S
    p_up = pricer(S + h, K, T, r, sigma, q, option_type=option_type)
    p_mid = pricer(S, K, T, r, sigma, q, option_type=option_type)
    p_dn = pricer(S - h, K, T, r, sigma, q, option_type=option_type)
    return (p_up - 2 * p_mid + p_dn) / (h**2)


def numerical_theta(
    pricer: Callable[..., float],
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    dt: float = 1 / 365,
) -> float:
    """
    Theta via forward difference on T (per calendar day).

    Computes [P(T - dt) - P(T)] / dt, then divides by 365 for daily.
    """
    p_now = pricer(S, K, T, r, sigma, q, option_type=option_type)
    p_later = pricer(S, K, T - dt, r, sigma, q, option_type=option_type)
    return (p_later - p_now) / 365


def numerical_vega(
    pricer: Callable[..., float],
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    h: float = 0.01,
) -> float:
    """Vega via central difference on sigma (per 1pp move, so / 100)."""
    p_up = pricer(S, K, T, r, sigma + h, q, option_type=option_type)
    p_dn = pricer(S, K, T, r, sigma - h, q, option_type=option_type)
    return (p_up - p_dn) / (2 * h) / 100


def numerical_rho(
    pricer: Callable[..., float],
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    h: float = 0.0001,
) -> float:
    """Rho via central difference on r (per 1pp move, so / 100)."""
    p_up = pricer(S, K, T, r + h, sigma, q, option_type=option_type)
    p_dn = pricer(S, K, T, r - h, sigma, q, option_type=option_type)
    return (p_up - p_dn) / (2 * h) / 100


def all_numerical_greeks(
    pricer: Callable[..., float],
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
) -> dict[str, float]:
    """Compute all first-order Greeks numerically."""
    return {
        "delta": numerical_delta(pricer, S, K, T, r, sigma, q, option_type),
        "gamma": numerical_gamma(pricer, S, K, T, r, sigma, q, option_type),
        "theta": numerical_theta(pricer, S, K, T, r, sigma, q, option_type),
        "vega": numerical_vega(pricer, S, K, T, r, sigma, q, option_type),
        "rho": numerical_rho(pricer, S, K, T, r, sigma, q, option_type),
    }
