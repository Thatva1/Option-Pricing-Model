"""
Implied Volatility Solver.

Primary method: Newton-Raphson (fast convergence for near-ATM options).
Fallback: Brent's method via scipy.optimize.brentq (robust for deep ITM/OTM).

Usage:
    from volatility.implied_vol import implied_vol
    iv = implied_vol(market_price=10.5, S=100, K=105, T=0.25, r=0.05, option_type='call')
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from models.bsm import call_price, put_price


def _vega_raw(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """Unscaled vega for Newton-Raphson (not divided by 100)."""
    from scipy.stats import norm

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S * np.sqrt(T) * norm.pdf(d1) * np.exp(-q * T)


def implied_vol_newton(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
    tol: float = 1e-8,
    max_iter: int = 100,
    initial_guess: float = 0.2,
) -> float:
    """
    Solve for implied volatility using Newton-Raphson.

    Parameters
    ----------
    market_price : float
        Observed market price of the option.
    S, K, T, r, q : float
        BSM input parameters.
    option_type : str
        'call' or 'put'.
    tol : float
        Convergence tolerance.
    max_iter : int
        Maximum iterations.
    initial_guess : float
        Starting volatility guess.

    Returns
    -------
    float
        Implied volatility.

    Raises
    ------
    ValueError
        If the solver fails to converge.
    """
    pricer = call_price if option_type.lower() == "call" else put_price
    sigma = initial_guess

    for _ in range(max_iter):
        price = pricer(S, K, T, r, sigma, q)
        vega = _vega_raw(S, K, T, r, sigma, q)

        if abs(vega) < 1e-12:
            break  # vega too small — switch to Brent's

        diff = price - market_price
        if abs(diff) < tol:
            return sigma

        sigma = sigma - diff / vega

        # Guard against negative or exploding vol
        sigma = max(sigma, 1e-6)
        sigma = min(sigma, 10.0)

    raise ValueError(
        f"Newton-Raphson did not converge after {max_iter} iterations. "
        f"Last sigma={sigma:.6f}, diff={diff:.2e}"
    )


def implied_vol_brent(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
    sigma_low: float = 1e-6,
    sigma_high: float = 5.0,
    tol: float = 1e-8,
) -> float:
    """
    Solve for implied volatility using Brent's method (bisection-based).

    More robust than Newton-Raphson for deep ITM/OTM options where
    vega is near zero.

    Parameters
    ----------
    market_price : float
        Observed market price of the option.
    S, K, T, r, q : float
        BSM input parameters.
    option_type : str
        'call' or 'put'.
    sigma_low, sigma_high : float
        Bracket for the root search.
    tol : float
        Convergence tolerance.

    Returns
    -------
    float
        Implied volatility.
    """
    pricer = call_price if option_type.lower() == "call" else put_price

    def objective(sigma: float) -> float:
        return pricer(S, K, T, r, sigma, q) - market_price

    return brentq(objective, sigma_low, sigma_high, xtol=tol)


def implied_vol(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
    tol: float = 1e-8,
) -> float:
    """
    Compute implied volatility — tries Newton-Raphson first, falls back to Brent.

    This is the recommended entry point.

    Parameters
    ----------
    market_price : float
        Observed market price of the option.
    S, K, T, r, q : float
        BSM input parameters.
    option_type : str
        'call' or 'put'.
    tol : float
        Convergence tolerance.

    Returns
    -------
    float
        Implied volatility (annualised).
    """
    try:
        return implied_vol_newton(market_price, S, K, T, r, q, option_type, tol=tol)
    except (ValueError, RuntimeError):
        return implied_vol_brent(market_price, S, K, T, r, q, option_type, tol=tol)
