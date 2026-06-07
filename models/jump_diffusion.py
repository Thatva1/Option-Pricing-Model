"""
Merton Jump Diffusion Model.

Extends BSM by adding a Poisson jump process to capture fat tails
and crash risk that BSM cannot model.

Dynamics:
    dS/S = (r - q - λ*m) dt + σ dW + J dN

Where:
    λ  — Jump intensity (average jumps per year)
    J  — Jump size distribution (log-normal)
    dN — Poisson process with intensity λ
    m  — E[e^J - 1], compensator for risk-neutral pricing

The price is an infinite sum of BSM prices weighted by Poisson
probabilities, each with adjusted vol and drift.

References:
    Merton, R.C. (1976). "Option Pricing when Underlying Stock
    Returns are Discontinuous."
"""

from __future__ import annotations

import numpy as np
from scipy.stats import poisson

from models.bsm import call_price as bsm_call, put_price as bsm_put


def call_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    lam: float = 1.0,
    mu_j: float = -0.1,
    sigma_j: float = 0.15,
    n_terms: int = 50,
) -> float:
    """
    Price a European call under Merton's jump diffusion model.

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
    sigma : float
        Diffusion volatility.
    q : float
        Dividend yield.
    lam : float
        Jump intensity (expected number of jumps per year).
    mu_j : float
        Mean of the log-jump size (negative = downward jumps).
    sigma_j : float
        Std deviation of the log-jump size.
    n_terms : int
        Number of terms in the Poisson sum (truncation point).

    Returns
    -------
    float
        European call price under jump diffusion.
    """
    # m = E[e^J - 1] where J ~ N(mu_j, sigma_j^2)
    m = np.exp(mu_j + 0.5 * sigma_j**2) - 1

    # Risk-neutral drift adjustment
    lam_prime = lam * (1 + m)

    price_sum = 0.0
    for k in range(n_terms):
        # Poisson weight
        weight = poisson.pmf(k, lam_prime * T)
        if weight < 1e-15:
            continue

        # Adjusted parameters for k jumps
        sigma_k = np.sqrt(sigma**2 + k * sigma_j**2 / T)
        r_k = r - lam * m + k * (mu_j + 0.5 * sigma_j**2) / T

        price_sum += weight * bsm_call(S, K, T, r_k, sigma_k, q)

    return float(price_sum)


def put_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    lam: float = 1.0,
    mu_j: float = -0.1,
    sigma_j: float = 0.15,
    n_terms: int = 50,
) -> float:
    """
    Price a European put under Merton's jump diffusion model.

    Uses the same Poisson-weighted BSM sum approach.
    """
    m = np.exp(mu_j + 0.5 * sigma_j**2) - 1
    lam_prime = lam * (1 + m)

    price_sum = 0.0
    for k in range(n_terms):
        weight = poisson.pmf(k, lam_prime * T)
        if weight < 1e-15:
            continue

        sigma_k = np.sqrt(sigma**2 + k * sigma_j**2 / T)
        r_k = r - lam * m + k * (mu_j + 0.5 * sigma_j**2) / T

        price_sum += weight * bsm_put(S, K, T, r_k, sigma_k, q)

    return float(price_sum)


def price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    lam: float = 1.0,
    mu_j: float = -0.1,
    sigma_j: float = 0.15,
    option_type: str = "call",
    n_terms: int = 50,
) -> float:
    """Price a European option under Merton jump diffusion."""
    if option_type.lower() == "call":
        return call_price(S, K, T, r, sigma, q, lam, mu_j, sigma_j, n_terms)
    elif option_type.lower() == "put":
        return put_price(S, K, T, r, sigma, q, lam, mu_j, sigma_j, n_terms)
    else:
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")


def implied_vol_smile(
    S: float,
    K_range: np.ndarray,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    lam: float = 1.0,
    mu_j: float = -0.1,
    sigma_j: float = 0.15,
) -> np.ndarray:
    """
    Compute the implied volatility smile from jump diffusion prices.

    Shows how the model generates a smile/skew that BSM cannot.

    Returns
    -------
    np.ndarray
        Array of BSM-equivalent implied vols for each strike.
    """
    from volatility.implied_vol import implied_vol

    ivs = []
    for K in K_range:
        jd_price = call_price(S, K, T, r, sigma, q, lam, mu_j, sigma_j)
        try:
            iv = implied_vol(jd_price, S, K, T, r, q, option_type="call")
        except (ValueError, RuntimeError):
            iv = np.nan
        ivs.append(iv)

    return np.array(ivs)
