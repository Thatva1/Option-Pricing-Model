"""
Lookback Option Pricing.

Lookback options have payoffs that depend on the maximum or minimum
price of the underlying over the option's life.

Types:
    - Fixed strike call: payoff = max(S_max - K, 0)
    - Fixed strike put: payoff = max(K - S_min, 0)
    - Floating strike call: payoff = S_T - S_min
    - Floating strike put: payoff = S_max - S_T
"""

from __future__ import annotations

from models.monte_carlo import mc_lookback


def price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    n_paths: int = 100_000,
    n_steps: int = 252,
    antithetic: bool = True,
    seed: int | None = None,
) -> dict:
    """
    Price a lookback (fixed strike) option.

    Delegates to Monte Carlo engine.
    """
    return mc_lookback(S, K, T, r, sigma, q, option_type, n_paths, n_steps,
                       antithetic, seed)
