"""
ATM Volatility Term Structure.

Fits a smooth curve through ATM implied volatilities across expiries.
Uses cubic spline or Nelson-Siegel-style parametric framework.

Usage:
    from volatility.term_structure import VolTermStructure
    ts = VolTermStructure(expiries, atm_ivs)
    iv = ts.get_iv(T=0.5)
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize


class VolTermStructure:
    """
    ATM implied volatility term structure.

    Interpolates ATM IVs across expiries using cubic spline.
    """

    def __init__(self, expiries: np.ndarray, atm_ivs: np.ndarray):
        """
        Parameters
        ----------
        expiries : np.ndarray
            Times to expiry (years), sorted ascending.
        atm_ivs : np.ndarray
            ATM implied volatilities at each expiry.
        """
        sort_idx = np.argsort(expiries)
        self.expiries = expiries[sort_idx]
        self.atm_ivs = atm_ivs[sort_idx]

        if len(self.expiries) < 2:
            raise ValueError("Need at least 2 expiry points for term structure")

        self._spline = CubicSpline(
            self.expiries, self.atm_ivs, bc_type="natural"
        )

    def get_iv(self, T: float) -> float:
        """Get ATM IV at a specific expiry via interpolation."""
        T_clamped = np.clip(T, self.expiries.min(), self.expiries.max())
        return float(self._spline(T_clamped))

    def get_iv_curve(self, T_range: np.ndarray | None = None) -> np.ndarray:
        """Get smooth IV curve over a range of expiries."""
        if T_range is None:
            T_range = np.linspace(self.expiries.min(), self.expiries.max(), 100)
        return self._spline(T_range)

    def forward_vol(self, T1: float, T2: float) -> float:
        """
        Compute forward volatility between T1 and T2.

        σ_fwd = sqrt((σ2² T2 - σ1² T1) / (T2 - T1))
        """
        if T2 <= T1:
            raise ValueError("T2 must be > T1")
        v1 = self.get_iv(T1) ** 2 * T1
        v2 = self.get_iv(T2) ** 2 * T2
        fwd_var = (v2 - v1) / (T2 - T1)
        return float(np.sqrt(max(fwd_var, 0)))

    def total_variance(self, T: float) -> float:
        """Total implied variance: w(T) = σ(T)² × T."""
        return float(self.get_iv(T) ** 2 * T)


class NelsonSiegelVol:
    """
    Nelson-Siegel parametric vol term structure.

    σ(T) = β0 + β1 * (1 - exp(-T/τ)) / (T/τ) + β2 * ((1 - exp(-T/τ)) / (T/τ) - exp(-T/τ))

    Good for smooth, parsimonious fits with economic interpretation.
    """

    def __init__(self, beta0: float, beta1: float, beta2: float, tau: float):
        self.beta0 = beta0
        self.beta1 = beta1
        self.beta2 = beta2
        self.tau = tau

    def get_iv(self, T: float) -> float:
        """Compute IV at expiry T."""
        if T < 1e-10:
            return float(self.beta0 + self.beta1)  # limit as T → 0

        x = T / self.tau
        factor1 = (1 - np.exp(-x)) / x
        factor2 = factor1 - np.exp(-x)
        return float(self.beta0 + self.beta1 * factor1 + self.beta2 * factor2)

    def get_iv_curve(self, T_range: np.ndarray) -> np.ndarray:
        return np.array([self.get_iv(t) for t in T_range])

    @classmethod
    def fit(cls, expiries: np.ndarray, atm_ivs: np.ndarray) -> NelsonSiegelVol:
        """Fit Nelson-Siegel parameters to market ATM IVs."""
        def objective(params):
            b0, b1, b2, tau = params
            ns = cls(b0, b1, b2, tau)
            model_ivs = ns.get_iv_curve(expiries)
            return np.sum((model_ivs - atm_ivs) ** 2)

        x0 = [atm_ivs.mean(), 0.0, 0.0, 1.0]
        bounds = [
            (0.01, 2.0),     # beta0
            (-1.0, 1.0),     # beta1
            (-1.0, 1.0),     # beta2
            (0.01, 10.0),    # tau
        ]

        result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
        return cls(*result.x)
