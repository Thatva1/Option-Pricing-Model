"""
Black-Scholes-Merton (BSM) Option Pricing Model.

Prices European vanilla options (call & put) using the closed-form
analytical solution. Assumes log-normal returns, constant volatility,
no jumps, and continuous dividend yield.

References:
    Black, F. & Scholes, M. (1973). "The Pricing of Options and Corporate Liabilities."
    Merton, R.C. (1973). "Theory of Rational Option Pricing."
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """Compute d1 in the BSM formula."""
    return (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def _d2(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """Compute d2 in the BSM formula."""
    return _d1(S, K, T, r, sigma, q) - sigma * np.sqrt(T)


def call_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> float:
    """
    Price a European call option using Black-Scholes-Merton.

    Parameters
    ----------
    S : float
        Current spot price of the underlying.
    K : float
        Strike price.
    T : float
        Time to expiry in years.
    r : float
        Risk-free interest rate (annualised, continuous compounding).
    sigma : float
        Volatility of the underlying (annualised).
    q : float, optional
        Continuous dividend yield (default 0).

    Returns
    -------
    float
        Call option price.
    """
    if T <= 0:
        return max(S * np.exp(-q * T) - K, 0.0)
    d1 = _d1(S, K, T, r, sigma, q)
    d2 = d1 - sigma * np.sqrt(T)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def put_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> float:
    """
    Price a European put option using Black-Scholes-Merton.

    Parameters
    ----------
    S : float
        Current spot price of the underlying.
    K : float
        Strike price.
    T : float
        Time to expiry in years.
    r : float
        Risk-free interest rate (annualised, continuous compounding).
    sigma : float
        Volatility of the underlying (annualised).
    q : float, optional
        Continuous dividend yield (default 0).

    Returns
    -------
    float
        Put option price.
    """
    if T <= 0:
        return max(K - S * np.exp(-q * T), 0.0)
    d1 = _d1(S, K, T, r, sigma, q)
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
) -> float:
    """
    Price a European option (call or put).

    Parameters
    ----------
    S, K, T, r, sigma, q :
        See call_price / put_price.
    option_type : str
        'call' or 'put'.

    Returns
    -------
    float
        Option price.

    Raises
    ------
    ValueError
        If option_type is not 'call' or 'put'.
    """
    option_type = option_type.lower().strip()
    if option_type == "call":
        return call_price(S, K, T, r, sigma, q)
    elif option_type == "put":
        return put_price(S, K, T, r, sigma, q)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")


# ---------------------------------------------------------------------------
# Vectorised variants (accept numpy arrays for any parameter)
# ---------------------------------------------------------------------------

def call_price_vec(
    S: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: np.ndarray,
    sigma: np.ndarray,
    q: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Vectorised European call price — all inputs broadcast together."""
    S, K, T, r, sigma, q = np.broadcast_arrays(S, K, T, r, sigma, q)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def put_price_vec(
    S: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: np.ndarray,
    sigma: np.ndarray,
    q: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Vectorised European put price — all inputs broadcast together."""
    S, K, T, r, sigma, q = np.broadcast_arrays(S, K, T, r, sigma, q)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
