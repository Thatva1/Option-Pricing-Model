"""
SABR Stochastic Volatility Model.

Widely used on rates desks for implied volatility approximation.
Provides a closed-form approximation for IV given model parameters.

Dynamics:
    dF = α F^β dW_1
    dα = ν α dW_2
    corr(dW_1, dW_2) = ρ

Parameters:
    α (alpha) — Initial volatility
    β (beta)  — CEV exponent (0 = normal, 1 = log-normal)
    ρ (rho)   — Correlation between forward and vol
    ν (nu)    — Vol of vol

References:
    Hagan, P. et al. (2002). "Managing Smile Risk."
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def sabr_implied_vol(
    F: float,
    K: float,
    T: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> float:
    """
    Compute SABR implied volatility using Hagan's approximation.

    Parameters
    ----------
    F : float
        Forward price.
    K : float
        Strike price.
    T : float
        Time to expiry (years).
    alpha : float
        Initial volatility level.
    beta : float
        CEV exponent (0 ≤ β ≤ 1).
    rho : float
        Forward-vol correlation (-1 < ρ < 1).
    nu : float
        Vol of vol.

    Returns
    -------
    float
        Black-equivalent implied volatility.
    """
    # Handle ATM case
    if abs(F - K) < 1e-12:
        FK_mid = F
        one_beta = 1 - beta

        term1 = alpha / FK_mid**one_beta
        term2 = 1 + T * (
            one_beta**2 * alpha**2 / (24 * FK_mid ** (2 * one_beta))
            + rho * beta * nu * alpha / (4 * FK_mid**one_beta)
            + (2 - 3 * rho**2) * nu**2 / 24
        )
        return float(term1 * term2)

    one_beta = 1 - beta
    FK = F * K
    FK_mid = np.sqrt(FK)
    log_FK = np.log(F / K)

    # z and x(z)
    z = (nu / alpha) * FK_mid**one_beta * log_FK
    x_z = np.log((np.sqrt(1 - 2 * rho * z + z**2) + z - rho) / (1 - rho))

    if abs(x_z) < 1e-12:
        # Fallback for near-ATM
        zx_ratio = 1.0
    else:
        zx_ratio = z / x_z

    # Prefix
    prefix = alpha / (
        FK_mid**one_beta
        * (1 + one_beta**2 / 24 * log_FK**2 + one_beta**4 / 1920 * log_FK**4)
    )

    # Correction term
    correction = 1 + T * (
        one_beta**2 * alpha**2 / (24 * FK_mid ** (2 * one_beta))
        + rho * beta * nu * alpha / (4 * FK_mid**one_beta)
        + (2 - 3 * rho**2) * nu**2 / 24
    )

    return float(prefix * zx_ratio * correction)


def sabr_smile(
    F: float,
    strikes: np.ndarray,
    T: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> np.ndarray:
    """Compute SABR implied vols for an array of strikes."""
    return np.array([
        sabr_implied_vol(F, K, T, alpha, beta, rho, nu) for K in strikes
    ])


def calibrate_sabr(
    F: float,
    strikes: np.ndarray,
    market_ivs: np.ndarray,
    T: float,
    beta: float = 0.5,
    initial_params: dict | None = None,
) -> dict:
    """
    Calibrate SABR parameters (α, ρ, ν) to market implied vols.

    β is typically fixed (e.g., 0.5 for rates, 1.0 for equities).

    Parameters
    ----------
    F : float
        Forward price.
    strikes : np.ndarray
        Strike prices.
    market_ivs : np.ndarray
        Market implied volatilities.
    T : float
        Time to expiry.
    beta : float
        Fixed CEV exponent.
    initial_params : dict or None
        Starting guess: {alpha, rho, nu}.

    Returns
    -------
    dict with calibrated parameters and fit quality.
    """
    if initial_params is None:
        # Estimate ATM vol for alpha guess
        atm_idx = np.argmin(np.abs(strikes - F))
        initial_params = {
            "alpha": market_ivs[atm_idx] * F ** (1 - beta),
            "rho": -0.3,
            "nu": 0.4,
        }

    x0 = np.array([initial_params["alpha"], initial_params["rho"], initial_params["nu"]])

    bounds = [
        (1e-6, 5.0),      # alpha
        (-0.999, 0.999),   # rho
        (1e-6, 5.0),       # nu
    ]

    def objective(params):
        alpha, rho, nu = params
        model_ivs = sabr_smile(F, strikes, T, alpha, beta, rho, nu)
        return np.sum((model_ivs - market_ivs) ** 2)

    result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 500})

    params = {
        "alpha": result.x[0],
        "beta": beta,
        "rho": result.x[1],
        "nu": result.x[2],
    }

    # Fit quality
    model_ivs = sabr_smile(F, strikes, T, params["alpha"], beta, params["rho"], params["nu"])
    rmse = np.sqrt(np.mean((model_ivs - market_ivs) ** 2))

    return {
        **params,
        "rmse": rmse,
        "success": result.success,
        "fun": result.fun,
    }
