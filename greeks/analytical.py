"""
Analytical (closed-form) Greeks for the Black-Scholes-Merton model.

First-order Greeks:  Delta, Theta, Vega, Rho, Gamma
Second-order Greeks: Vanna, Volga/Vomma, Charm, Speed, Color, Ultima

All formulas assume continuous dividend yield q.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _d1(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    return (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def _d2(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    return _d1(S, K, T, r, sigma, q) - sigma * np.sqrt(T)


# ---------------------------------------------------------------------------
# First-order Greeks
# ---------------------------------------------------------------------------

def delta(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
) -> float:
    """
    Delta — price sensitivity to spot.

    Call: N(d1) * e^(-qT)
    Put:  (N(d1) - 1) * e^(-qT)
    """
    d1 = _d1(S, K, T, r, sigma, q)
    if option_type.lower() == "call":
        return np.exp(-q * T) * norm.cdf(d1)
    else:
        return np.exp(-q * T) * (norm.cdf(d1) - 1)


def gamma(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, **_kwargs,
) -> float:
    """
    Gamma — delta's rate of change (same for call and put).

    N'(d1) * e^(-qT) / (S * sigma * sqrt(T))
    """
    d1 = _d1(S, K, T, r, sigma, q)
    return np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))


def theta(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
) -> float:
    """
    Theta — time decay (per calendar day).

    Call: -S*sigma*N'(d1)*e^(-qT) / (2*sqrt(T))
          - r*K*e^(-rT)*N(d2) + q*S*e^(-qT)*N(d1)
    Put:  -S*sigma*N'(d1)*e^(-qT) / (2*sqrt(T))
          + r*K*e^(-rT)*N(-d2) - q*S*e^(-qT)*N(-d1)

    Returned per calendar day (divided by 365).
    """
    d1 = _d1(S, K, T, r, sigma, q)
    d2 = d1 - sigma * np.sqrt(T)
    common = -S * sigma * norm.pdf(d1) * np.exp(-q * T) / (2 * np.sqrt(T))

    if option_type.lower() == "call":
        th = common - r * K * np.exp(-r * T) * norm.cdf(d2) + q * S * np.exp(-q * T) * norm.cdf(d1)
    else:
        th = common + r * K * np.exp(-r * T) * norm.cdf(-d2) - q * S * np.exp(-q * T) * norm.cdf(-d1)

    return th / 365  # per calendar day


def vega(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, **_kwargs,
) -> float:
    """
    Vega — sensitivity to volatility (same for call and put).

    S * sqrt(T) * N'(d1) * e^(-qT) / 100

    Returned per 1 percentage-point move in vol (i.e. divided by 100).
    """
    d1 = _d1(S, K, T, r, sigma, q)
    return S * np.sqrt(T) * norm.pdf(d1) * np.exp(-q * T) / 100


def rho(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
) -> float:
    """
    Rho — sensitivity to interest rates.

    Call:  K * T * e^(-rT) * N(d2) / 100
    Put:  -K * T * e^(-rT) * N(-d2) / 100

    Returned per 1 percentage-point move in rate (divided by 100).
    """
    d2 = _d2(S, K, T, r, sigma, q)
    if option_type.lower() == "call":
        return K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    else:
        return -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100


# ---------------------------------------------------------------------------
# Second-order Greeks
# ---------------------------------------------------------------------------

def vanna(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, **_kwargs,
) -> float:
    """Vanna — delta sensitivity to vol (also = vega sensitivity to S)."""
    d1 = _d1(S, K, T, r, sigma, q)
    d2 = d1 - sigma * np.sqrt(T)
    return -np.exp(-q * T) * norm.pdf(d1) * d2 / sigma


def volga(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, **_kwargs,
) -> float:
    """Volga (Vomma) — vega sensitivity to vol (convexity in vol)."""
    d1 = _d1(S, K, T, r, sigma, q)
    d2 = d1 - sigma * np.sqrt(T)
    v = S * np.sqrt(T) * norm.pdf(d1) * np.exp(-q * T)
    return v * d1 * d2 / sigma


def charm(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
) -> float:
    """Charm — delta decay over time."""
    d1 = _d1(S, K, T, r, sigma, q)
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)

    common = -q * np.exp(-q * T) * norm.cdf(d1 if option_type.lower() == "call" else -d1)
    drift = np.exp(-q * T) * pdf_d1 * (2 * (r - q) * T - d2 * sigma * np.sqrt(T)) / (
        2 * T * sigma * np.sqrt(T)
    )

    if option_type.lower() == "call":
        return -(common + drift) / 365
    else:
        sign = 1 if option_type.lower() == "call" else -1
        return -(common - drift) / 365


def speed(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, **_kwargs,
) -> float:
    """Speed — gamma sensitivity to S."""
    d1 = _d1(S, K, T, r, sigma, q)
    g = gamma(S, K, T, r, sigma, q)
    return -g / S * (d1 / (sigma * np.sqrt(T)) + 1)


def color(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, **_kwargs,
) -> float:
    """Color — gamma decay over time."""
    d1 = _d1(S, K, T, r, sigma, q)
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    return (
        -np.exp(-q * T)
        * pdf_d1
        / (2 * S * T * sigma * np.sqrt(T))
        * (2 * q * T + 1 + d1 * (2 * (r - q) * T - d2 * sigma * np.sqrt(T)) / (sigma * np.sqrt(T)))
    ) / 365


def ultima(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, **_kwargs,
) -> float:
    """Ultima — volga sensitivity to vol."""
    d1 = _d1(S, K, T, r, sigma, q)
    d2 = d1 - sigma * np.sqrt(T)
    v = vega(S, K, T, r, sigma, q) * 100  # un-scale vega for formula
    return -v / (sigma**2) * (d1 * d2 * (1 - d1 * d2) + d1**2 + d2**2)


# ---------------------------------------------------------------------------
# Convenience: compute all first-order Greeks at once
# ---------------------------------------------------------------------------

def all_greeks(
    S: float, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
) -> dict[str, float]:
    """Return a dict of all first-order Greeks."""
    return {
        "delta": delta(S, K, T, r, sigma, q, option_type=option_type),
        "gamma": gamma(S, K, T, r, sigma, q),
        "theta": theta(S, K, T, r, sigma, q, option_type=option_type),
        "vega": vega(S, K, T, r, sigma, q),
        "rho": rho(S, K, T, r, sigma, q, option_type=option_type),
    }
