"""
Binomial Option Pricing Model (BOPM).

Implements two variants:
    1. Cox-Ross-Rubinstein (CRR) — standard recombining tree
    2. Leisen-Reimer (LR) — faster convergence, fewer steps needed

Supports:
    - European call/put
    - American call/put (early exercise)
    - Continuous dividend yield

References:
    Cox, J., Ross, S. & Rubinstein, M. (1979).
    Leisen, D. & Reimer, M. (1996).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Cox-Ross-Rubinstein (CRR)
# ---------------------------------------------------------------------------

def crr_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    american: bool = False,
    N: int = 200,
) -> float:
    """
    Price an option using the Cox-Ross-Rubinstein binomial tree.

    Parameters
    ----------
    S : float
        Current spot price.
    K : float
        Strike price.
    T : float
        Time to expiry (years).
    r : float
        Risk-free rate (annualised, continuous).
    sigma : float
        Volatility (annualised).
    q : float
        Continuous dividend yield.
    option_type : str
        'call' or 'put'.
    american : bool
        If True, allow early exercise at each node.
    N : int
        Number of time steps.

    Returns
    -------
    float
        Option price.
    """
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))       # up factor
    d = 1 / u                              # down factor
    p = (np.exp((r - q) * dt) - d) / (u - d)  # risk-neutral probability

    # Discount factor per step
    disc = np.exp(-r * dt)

    # Build asset prices at maturity (vectorised)
    # S * u^j * d^(N-j) for j = 0, 1, ..., N
    j = np.arange(N + 1)
    ST = S * u ** (2 * j - N)  # equivalent to S * u^j * d^(N-j)

    # Option values at maturity
    if option_type.lower() == "call":
        values = np.maximum(ST - K, 0.0)
    else:
        values = np.maximum(K - ST, 0.0)

    # Backward induction
    for i in range(N - 1, -1, -1):
        values = disc * (p * values[1:] + (1 - p) * values[:-1])

        if american:
            # Asset prices at step i
            S_i = S * u ** (2 * np.arange(i + 1) - i)
            if option_type.lower() == "call":
                intrinsic = np.maximum(S_i - K, 0.0)
            else:
                intrinsic = np.maximum(K - S_i, 0.0)
            values = np.maximum(values, intrinsic)

    return float(values[0])


# ---------------------------------------------------------------------------
# Leisen-Reimer (LR) — faster convergence
# ---------------------------------------------------------------------------

def _peizer_pratt_inversion(z: float, n: int) -> float:
    """
    Peizer-Pratt inversion formula for Leisen-Reimer tree.

    Converts a standard normal quantile z into a binomial probability
    that converges faster than CRR.
    """
    # Ensure n is odd for best convergence
    if n % 2 == 0:
        n += 1

    # Peizer-Pratt method 2 (1999)
    term = z / (n + 1.0 / 3.0 + 0.1 / (n + 1))
    return 0.5 + np.sign(z) * 0.5 * np.sqrt(1.0 - np.exp(-term**2 * (n + 1.0 / 6.0)))


def lr_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    american: bool = False,
    N: int = 201,
) -> float:
    """
    Price an option using the Leisen-Reimer binomial tree.

    Converges to BSM faster than CRR — typically needs ~50 steps
    for 4-digit accuracy vs ~200 for CRR.

    Parameters
    ----------
    S, K, T, r, sigma, q, option_type, american :
        Same as crr_price.
    N : int
        Number of steps (forced to be odd).

    Returns
    -------
    float
        Option price.
    """
    # Force N to be odd
    if N % 2 == 0:
        N += 1

    dt = T / N

    # BSM d1, d2
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    # Leisen-Reimer probabilities
    p_prime = _peizer_pratt_inversion(d1, N)  # probability associated with d1
    p = _peizer_pratt_inversion(d2, N)        # probability associated with d2

    # Tree parameters
    u = np.exp((r - q) * dt) * p_prime / p
    d = (np.exp((r - q) * dt) - p * u) / (1 - p)
    disc = np.exp(-r * dt)

    # Build asset prices at maturity
    j = np.arange(N + 1)
    ST = S * u**j * d ** (N - j)

    # Option values at maturity
    if option_type.lower() == "call":
        values = np.maximum(ST - K, 0.0)
    else:
        values = np.maximum(K - ST, 0.0)

    # Backward induction
    for i in range(N - 1, -1, -1):
        values = disc * (p * values[1:] + (1 - p) * values[:-1])

        if american:
            S_i = S * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1))
            if option_type.lower() == "call":
                intrinsic = np.maximum(S_i - K, 0.0)
            else:
                intrinsic = np.maximum(K - S_i, 0.0)
            values = np.maximum(values, intrinsic)

    return float(values[0])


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
    method: str = "crr",
    N: int = 200,
) -> float:
    """
    Price an option using a binomial tree.

    Parameters
    ----------
    method : str
        'crr' for Cox-Ross-Rubinstein, 'lr' for Leisen-Reimer.
    N : int
        Number of time steps.

    Returns
    -------
    float
        Option price.
    """
    method = method.lower().strip()
    if method == "crr":
        return crr_price(S, K, T, r, sigma, q, option_type, american, N)
    elif method == "lr":
        return lr_price(S, K, T, r, sigma, q, option_type, american, N)
    else:
        raise ValueError(f"method must be 'crr' or 'lr', got '{method}'")


# ---------------------------------------------------------------------------
# Tree extraction (for visualization)
# ---------------------------------------------------------------------------

def build_tree(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    american: bool = False,
    N: int = 10,
) -> dict:
    """
    Build and return the full CRR tree for visualization.

    Returns
    -------
    dict with keys:
        'asset_tree': list of arrays — asset prices at each step
        'option_tree': list of arrays — option values at each step
        'exercise_tree': list of arrays — True where early exercise is optimal
        'params': dict of tree parameters (u, d, p, dt)
    """
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)

    # Forward pass: build asset tree
    asset_tree = []
    for i in range(N + 1):
        j = np.arange(i + 1)
        prices = S * u**j * d ** (i - j)
        asset_tree.append(prices)

    # Terminal option values
    ST = asset_tree[N]
    if option_type.lower() == "call":
        values = np.maximum(ST - K, 0.0)
    else:
        values = np.maximum(K - ST, 0.0)

    option_tree = [None] * (N + 1)
    exercise_tree = [None] * (N + 1)
    option_tree[N] = values.copy()
    exercise_tree[N] = values > 0

    # Backward pass
    for i in range(N - 1, -1, -1):
        continuation = disc * (p * values[1:] + (1 - p) * values[:-1])
        S_i = asset_tree[i]

        if option_type.lower() == "call":
            intrinsic = np.maximum(S_i - K, 0.0)
        else:
            intrinsic = np.maximum(K - S_i, 0.0)

        if american:
            exercise = intrinsic > continuation
            values = np.where(exercise, intrinsic, continuation)
        else:
            exercise = np.zeros(len(continuation), dtype=bool)
            values = continuation

        option_tree[i] = values.copy()
        exercise_tree[i] = exercise

    return {
        "asset_tree": asset_tree,
        "option_tree": option_tree,
        "exercise_tree": exercise_tree,
        "params": {"u": u, "d": d, "p": p, "dt": dt, "disc": disc},
    }
