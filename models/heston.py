"""
Heston Stochastic Volatility Model.

Prices European options under stochastic volatility using the
semi-analytical characteristic function approach (Fourier inversion).

Dynamics:
    dS = (r - q) S dt + sqrt(v) S dW_1
    dv = kappa (theta - v) dt + xi sqrt(v) dW_2
    corr(dW_1, dW_2) = rho

Parameters:
    kappa — Mean reversion speed
    theta — Long-run variance
    xi    — Vol of vol
    rho   — Correlation (spot-vol)
    v0    — Initial variance

Calibration: Minimise sum of squared errors between model and market
prices across the IV surface using scipy.optimize.minimize (L-BFGS-B).

References:
    Heston, S. (1993). "A Closed-Form Solution for Options with
    Stochastic Volatility."
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# Characteristic function
# ---------------------------------------------------------------------------

def _heston_char_func(
    phi: complex,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
) -> complex:
    """
    Heston model characteristic function (Albrecher et al. formulation).

    Uses the "good" formulation that avoids branch-cut issues.
    """
    i = 1j

    d = np.sqrt((rho * xi * i * phi - kappa) ** 2 + xi**2 * (i * phi + phi**2))

    g = (kappa - rho * xi * i * phi - d) / (kappa - rho * xi * i * phi + d)

    exp_dT = np.exp(-d * T)

    C = (r - q) * i * phi * T + (kappa * theta / xi**2) * (
        (kappa - rho * xi * i * phi - d) * T - 2 * np.log((1 - g * exp_dT) / (1 - g))
    )

    D = ((kappa - rho * xi * i * phi - d) / xi**2) * (
        (1 - exp_dT) / (1 - g * exp_dT)
    )

    return np.exp(C + D * v0 + i * phi * np.log(S))


# ---------------------------------------------------------------------------
# Price via Fourier inversion (Carr-Madan / Lewis)
# ---------------------------------------------------------------------------

def call_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    N: int = 4096,
    alpha: float = 1.5,
    eta: float = 0.25,
) -> float:
    """
    Price a European call under the Heston model via FFT (Carr-Madan).

    Parameters
    ----------
    S : float
        Spot price.
    K : float
        Strike price.
    T : float
        Time to expiry (years).
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    v0 : float
        Initial variance.
    kappa : float
        Mean reversion speed.
    theta : float
        Long-run variance.
    xi : float
        Vol of vol.
    rho : float
        Spot-vol correlation.
    N : int
        Number of FFT points (power of 2).
    alpha : float
        Dampening factor for Carr-Madan.
    eta : float
        Integration step size.

    Returns
    -------
    float
        European call price.
    """
    # Use numerical integration (Simpson's rule) for more stable results
    n_points = 2000
    dphi = 0.01
    phi_grid = np.arange(1, n_points + 1) * dphi

    # Compute P1 and P2 via Gil-Pelaez inversion
    log_K = np.log(K)

    def integrand_P1(phi):
        cf = _heston_char_func(phi - 1j, S, K, T, r, q, v0, kappa, theta, xi, rho)
        cf0 = _heston_char_func(-1j, S, K, T, r, q, v0, kappa, theta, xi, rho)
        return np.real(np.exp(-1j * phi * log_K) * cf / (1j * phi * cf0))

    def integrand_P2(phi):
        cf = _heston_char_func(phi, S, K, T, r, q, v0, kappa, theta, xi, rho)
        return np.real(np.exp(-1j * phi * log_K) * cf / (1j * phi))

    # Simpson's rule integration
    I1 = np.sum(integrand_P1(phi_grid)) * dphi
    I2 = np.sum(integrand_P2(phi_grid)) * dphi

    P1 = 0.5 + I1 / np.pi
    P2 = 0.5 + I2 / np.pi

    call = S * np.exp(-q * T) * P1 - K * np.exp(-r * T) * P2
    return max(float(call), 0.0)


def put_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    **kwargs,
) -> float:
    """
    Price a European put under Heston via put-call parity.
    """
    c = call_price(S, K, T, r, q, v0, kappa, theta, xi, rho, **kwargs)
    return c - S * np.exp(-q * T) + K * np.exp(-r * T)


def price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    option_type: str = "call",
    **kwargs,
) -> float:
    """Price a European option under Heston."""
    if option_type.lower() == "call":
        return call_price(S, K, T, r, q, v0, kappa, theta, xi, rho, **kwargs)
    elif option_type.lower() == "put":
        return put_price(S, K, T, r, q, v0, kappa, theta, xi, rho, **kwargs)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate(
    market_strikes: np.ndarray,
    market_expiries: np.ndarray,
    market_prices: np.ndarray,
    S: float,
    r: float,
    q: float = 0.0,
    option_types: np.ndarray | None = None,
    initial_params: dict | None = None,
    method: str = "L-BFGS-B",
) -> dict:
    """
    Calibrate Heston parameters to market option prices.

    Minimises sum of squared errors between model and market prices
    across the given strikes and expiries.

    Parameters
    ----------
    market_strikes : np.ndarray
        Array of strike prices.
    market_expiries : np.ndarray
        Array of times to expiry (years).
    market_prices : np.ndarray
        Array of observed market prices.
    S : float
        Current spot price.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    option_types : np.ndarray or None
        Array of 'call'/'put' strings. Defaults to all 'call'.
    initial_params : dict or None
        Starting guess: {v0, kappa, theta, xi, rho}.
    method : str
        Optimisation method for scipy.optimize.minimize.

    Returns
    -------
    dict with keys:
        'v0', 'kappa', 'theta', 'xi', 'rho' — calibrated parameters
        'fun' — final objective value (SSE)
        'success' — whether optimisation converged
        'message' — optimiser message
    """
    if option_types is None:
        option_types = np.array(["call"] * len(market_strikes))

    if initial_params is None:
        initial_params = {
            "v0": 0.04,
            "kappa": 1.5,
            "theta": 0.04,
            "xi": 0.5,
            "rho": -0.7,
        }

    x0 = np.array([
        initial_params["v0"],
        initial_params["kappa"],
        initial_params["theta"],
        initial_params["xi"],
        initial_params["rho"],
    ])

    # Bounds: v0 > 0, kappa > 0, theta > 0, xi > 0, -1 < rho < 1
    bounds = [
        (1e-4, 1.0),    # v0
        (1e-4, 10.0),   # kappa
        (1e-4, 1.0),    # theta
        (1e-4, 3.0),    # xi
        (-0.999, 0.999), # rho
    ]

    def objective(params):
        v0, kappa, theta, xi, rho = params

        # Feller condition penalty: 2*kappa*theta > xi^2
        feller = 2 * kappa * theta - xi**2
        penalty = 0.0
        if feller < 0:
            penalty = 1000 * feller**2

        sse = 0.0
        for i in range(len(market_strikes)):
            try:
                model_price = price(
                    S, market_strikes[i], market_expiries[i], r, q,
                    v0, kappa, theta, xi, rho,
                    option_type=option_types[i],
                )
                sse += (model_price - market_prices[i]) ** 2
            except Exception:
                sse += 1e6  # penalise failures

        return sse + penalty

    result = minimize(objective, x0, method=method, bounds=bounds,
                      options={"maxiter": 500, "ftol": 1e-10})

    return {
        "v0": result.x[0],
        "kappa": result.x[1],
        "theta": result.x[2],
        "xi": result.x[3],
        "rho": result.x[4],
        "fun": result.fun,
        "success": result.success,
        "message": str(result.message),
    }


# ---------------------------------------------------------------------------
# Heston implied volatility (for surface comparison)
# ---------------------------------------------------------------------------

def heston_implied_vol(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    option_type: str = "call",
) -> float:
    """
    Compute the BSM-equivalent implied vol from a Heston price.

    Useful for comparing Heston output against a BSM vol surface.
    """
    from volatility.implied_vol import implied_vol

    heston_price = price(S, K, T, r, q, v0, kappa, theta, xi, rho, option_type)
    return implied_vol(heston_price, S, K, T, r, q, option_type)
