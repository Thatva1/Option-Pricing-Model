"""
Volatility Surface Construction.

Builds a 2D implied volatility surface from option chain data:
    - Axes: moneyness (K/S) x time to expiry (T)
    - Interpolation: scipy.interpolate.RectBivariateSpline

Usage:
    from volatility.vol_surface import VolSurface
    surface = VolSurface.from_chain(calls_df, S=150, r=0.05)
    iv = surface.get_iv(strike=155, T=0.25)
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RectBivariateSpline, griddata


class VolSurface:
    """
    2D Implied Volatility Surface.

    Constructed from a grid of (moneyness, expiry) → IV points,
    then interpolated with a bivariate spline for smooth queries.
    """

    def __init__(
        self,
        moneyness: np.ndarray,
        expiries: np.ndarray,
        iv_grid: np.ndarray,
        S: float,
    ):
        """
        Parameters
        ----------
        moneyness : np.ndarray, shape (n_strikes,)
            Sorted unique moneyness values (K/S).
        expiries : np.ndarray, shape (n_expiries,)
            Sorted unique expiry values (in years).
        iv_grid : np.ndarray, shape (n_strikes, n_expiries)
            IV values on the grid.
        S : float
            Current spot price (for converting strikes ↔ moneyness).
        """
        self.moneyness = moneyness
        self.expiries = expiries
        self.iv_grid = iv_grid
        self.S = S

        # Fit bivariate spline
        self._spline = RectBivariateSpline(
            moneyness, expiries, iv_grid, kx=3, ky=3
        )

    def get_iv(self, strike: float | None = None, moneyness: float | None = None, T: float = 0.25) -> float:
        """
        Query the surface for a specific IV.

        Provide either strike or moneyness (K/S).
        """
        if moneyness is None:
            if strike is None:
                raise ValueError("Provide either strike or moneyness")
            moneyness = strike / self.S

        # Clamp to grid bounds
        m_clamped = np.clip(moneyness, self.moneyness.min(), self.moneyness.max())
        t_clamped = np.clip(T, self.expiries.min(), self.expiries.max())

        return float(self._spline(m_clamped, t_clamped)[0, 0])

    def get_iv_grid(
        self, moneyness_range: np.ndarray | None = None, expiry_range: np.ndarray | None = None
    ) -> np.ndarray:
        """Return an interpolated IV grid for given ranges."""
        if moneyness_range is None:
            moneyness_range = np.linspace(self.moneyness.min(), self.moneyness.max(), 50)
        if expiry_range is None:
            expiry_range = np.linspace(self.expiries.min(), self.expiries.max(), 20)
        return self._spline(moneyness_range, expiry_range)

    @classmethod
    def from_chain(
        cls,
        strikes: np.ndarray,
        expiries: np.ndarray,
        ivs: np.ndarray,
        S: float,
        n_moneyness: int = 30,
        n_expiry: int = 15,
    ) -> VolSurface:
        """
        Build a vol surface from raw (strike, expiry, IV) data points.

        Parameters
        ----------
        strikes : np.ndarray
            Strike prices for each data point.
        expiries : np.ndarray
            Time to expiry (years) for each data point.
        ivs : np.ndarray
            Implied volatility for each data point.
        S : float
            Current spot price.
        n_moneyness, n_expiry : int
            Grid resolution.

        Returns
        -------
        VolSurface
        """
        moneyness_raw = strikes / S

        # Create regular grid
        m_grid = np.linspace(moneyness_raw.min(), moneyness_raw.max(), n_moneyness)
        t_grid = np.linspace(expiries.min(), expiries.max(), n_expiry)

        # Interpolate scattered data onto regular grid
        M, T = np.meshgrid(m_grid, t_grid, indexing="ij")
        points = np.column_stack([moneyness_raw, expiries])
        iv_grid = griddata(points, ivs, (M, T), method="cubic", fill_value=np.nan)

        # Fill NaN edges with nearest
        if np.any(np.isnan(iv_grid)):
            iv_nearest = griddata(points, ivs, (M, T), method="nearest")
            iv_grid = np.where(np.isnan(iv_grid), iv_nearest, iv_grid)

        return cls(m_grid, t_grid, iv_grid, S)

    @classmethod
    def from_option_chain_df(
        cls,
        calls_df,
        S: float,
        r: float = 0.05,
        expiry_years: float | None = None,
    ) -> VolSurface:
        """
        Build from a yfinance-style option chain DataFrame.

        For a single expiry, creates a 1D smile that's extended to a
        minimal 2D surface.
        """
        strikes = calls_df["strike"].values
        ivs = calls_df["impliedVolatility"].values

        # Filter out zero/NaN IVs
        mask = (ivs > 0.01) & (ivs < 3.0) & ~np.isnan(ivs)
        strikes = strikes[mask]
        ivs = ivs[mask]

        if expiry_years is None:
            expiry_years = 0.25  # default

        # For single expiry, create a thin surface
        expiries = np.array([expiry_years] * len(strikes))

        # Add a second expiry point for 2D interpolation
        strikes_2 = strikes.copy()
        expiries_2 = np.array([expiry_years * 2] * len(strikes))
        ivs_2 = ivs * 1.02  # slightly higher IV for longer expiry (term structure)

        all_strikes = np.concatenate([strikes, strikes_2])
        all_expiries = np.concatenate([expiries, expiries_2])
        all_ivs = np.concatenate([ivs, ivs_2])

        return cls.from_chain(all_strikes, all_expiries, all_ivs, S)


def build_surface_from_market(
    ticker: str,
    max_expiries: int = 5,
) -> VolSurface:
    """
    Build a full volatility surface from live market data.

    Parameters
    ----------
    ticker : str
        Ticker symbol (e.g., 'SPY', 'AAPL').
    max_expiries : int
        Maximum number of expiry dates to include.

    Returns
    -------
    VolSurface
    """
    from data.market_data import get_spot, get_option_chain, get_expirations
    from datetime import datetime

    S = get_spot(ticker)
    expirations = get_expirations(ticker)[:max_expiries]

    all_strikes = []
    all_expiries = []
    all_ivs = []

    today = datetime.today()

    for exp_str in expirations:
        try:
            calls, _ = get_option_chain(ticker, exp_str)
            exp_date = datetime.strptime(exp_str, "%Y-%m-%d")
            T = (exp_date - today).days / 365.0

            if T <= 0:
                continue

            strikes = calls["strike"].values
            ivs = calls["impliedVolatility"].values

            mask = (ivs > 0.01) & (ivs < 3.0) & ~np.isnan(ivs)
            all_strikes.append(strikes[mask])
            all_expiries.append(np.full(mask.sum(), T))
            all_ivs.append(ivs[mask])
        except Exception:
            continue

    if not all_strikes:
        raise ValueError(f"Could not build vol surface for '{ticker}'")

    return VolSurface.from_chain(
        np.concatenate(all_strikes),
        np.concatenate(all_expiries),
        np.concatenate(all_ivs),
        S,
    )
