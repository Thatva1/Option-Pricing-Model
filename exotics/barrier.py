"""
Barrier Option Pricing.

Barrier options are activated (knock-in) or deactivated (knock-out)
when the underlying hits a specified barrier level.

Types:
    - Up-and-out: knocked out if S >= B
    - Up-and-in: knocked in if S >= B
    - Down-and-out: knocked out if S <= B
    - Down-and-in: knocked in if S <= B

Key identity: KI + KO = European (same barrier).
"""

from __future__ import annotations

from models.monte_carlo import mc_barrier


def price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    barrier: float,
    q: float = 0.0,
    option_type: str = "call",
    barrier_type: str = "up-and-out",
    n_paths: int = 100_000,
    n_steps: int = 252,
    antithetic: bool = True,
    seed: int | None = None,
) -> dict:
    """
    Price a barrier option.

    Delegates to Monte Carlo engine.
    """
    return mc_barrier(S, K, T, r, sigma, barrier, q, option_type, barrier_type,
                      n_paths, n_steps, antithetic, seed)
