"""
Asian Option Pricing.

Asian options have payoffs that depend on the average price of the
underlying over some period. No closed-form for arithmetic average;
uses Monte Carlo from models.monte_carlo.

Types:
    - Fixed strike: payoff = max(A - K, 0)  [call]
    - Floating strike: payoff = max(S_T - A, 0)  [call]

Where A = arithmetic average of S over monitoring dates.
"""

from __future__ import annotations

from models.monte_carlo import mc_asian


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
    Price an Asian (arithmetic average) option.

    Delegates to Monte Carlo engine.
    """
    return mc_asian(S, K, T, r, sigma, q, option_type, n_paths, n_steps,
                    antithetic, seed)
