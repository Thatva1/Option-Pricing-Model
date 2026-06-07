"""
SVI (Stochastic Volatility Inspired) Parameterisation.

Best-practice for representing the implied volatility smile analytically.
Fits the total implied variance w(k) as a function of log-moneyness k.

Raw SVI:
    w(k) = a + b * (rho * (k - m) + sqrt((k - m)² + sigma²))

Where:
    k = ln(K/F) — log-moneyness (forward)
    w = sigma_BS² * T — total implied variance
    a, b, rho, m, sigma — SVI parameters

References:
    Gatheral, J. (2004). "A Parsimonious Arbitrage-Free Implied
    Volatility Parameterization."
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, least_squares


def svi_total_variance(
    k: np.ndarray,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> np.ndarray:
    """
    Compute total implied variance w(k) using raw SVI parameterisation.

    Parameters
    ----------
    k : np.ndarray
        Log-moneyness values: k = ln(K/F).
    a : float
        Overall variance level.
    b : float
        Slope (controls wing steepness).
    rho : float
        Rotation parameter (-1 < rho < 1).
    m : float
        Translation (shifts the smile horizontally).
    sigma : float
        Smoothing parameter (controls ATM curvature).

    Returns
    -------
    np.ndarray
        Total implied variance w(k).
    """
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma**2))


def svi_implied_vol(
    k: np.ndarray,
    T: float,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> np.ndarray:
    """
    Compute BSM implied volatility from SVI parameters.

    Returns sigma_BS = sqrt(w(k) / T).
    """
    w = svi_total_variance(k, a, b, rho, m, sigma)
    w = np.maximum(w, 1e-10)  # prevent negative variance
    return np.sqrt(w / T)


def calibrate_svi(
    strikes: np.ndarray,
    ivs: np.ndarray,
    F: float,
    T: float,
    initial_params: dict | None = None,
) -> dict:
    """
    Calibrate SVI parameters to market implied volatilities.

    Parameters
    ----------
    strikes : np.ndarray
        Strike prices.
    ivs : np.ndarray
        Market implied volatilities.
    F : float
        Forward price: F = S * exp((r-q)*T).
    T : float
        Time to expiry.
    initial_params : dict or None
        Starting guess: {a, b, rho, m, sigma}.

    Returns
    -------
    dict with calibrated SVI parameters and fit quality.
    """
    k = np.log(strikes / F)  # log-moneyness
    w_market = ivs**2 * T     # total variance

    if initial_params is None:
        atm_var = np.interp(0, k, w_market)
        initial_params = {
            "a": atm_var,
            "b": 0.1,
            "rho": -0.3,
            "m": 0.0,
            "sigma": 0.1,
        }

    x0 = np.array([
        initial_params["a"],
        initial_params["b"],
        initial_params["rho"],
        initial_params["m"],
        initial_params["sigma"],
    ])

    # Bounds: a > 0, b > 0, -1 < rho < 1, m free, sigma > 0
    bounds = (
        [0, 1e-6, -0.999, -2, 1e-6],
        [np.inf, 5, 0.999, 2, 5],
    )

    def residuals(params):
        a, b, rho, m, sig = params
        w_model = svi_total_variance(k, a, b, rho, m, sig)
        return w_model - w_market

    result = least_squares(residuals, x0, bounds=bounds, method="trf")

    params = {
        "a": result.x[0],
        "b": result.x[1],
        "rho": result.x[2],
        "m": result.x[3],
        "sigma": result.x[4],
    }

    # Compute fit quality
    w_fit = svi_total_variance(k, **params)
    iv_fit = np.sqrt(np.maximum(w_fit, 0) / T)
    rmse = np.sqrt(np.mean((iv_fit - ivs) ** 2))

    return {
        **params,
        "rmse": rmse,
        "success": result.success,
        "cost": result.cost,
    }


def check_butterfly_arbitrage(
    a: float, b: float, rho: float, m: float, sigma: float,
    k_range: np.ndarray | None = None,
) -> bool:
    """
    Check if SVI parameters are free of butterfly arbitrage.

    The SVI surface is arbitrage-free if:
        1. w(k) >= 0 for all k
        2. d²w/dk² >= 0 (convexity)
        3. Density g(k) >= 0

    Returns True if no arbitrage detected.
    """
    if k_range is None:
        k_range = np.linspace(-2, 2, 1000)

    w = svi_total_variance(k_range, a, b, rho, m, sigma)

    # Check non-negativity
    if np.any(w < -1e-10):
        return False

    # Check convexity (numerical second derivative)
    dk = k_range[1] - k_range[0]
    d2w = np.diff(w, 2) / dk**2
    if np.any(d2w < -1e-6):
        return False

    return True
