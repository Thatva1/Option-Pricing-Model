"""
Tests for analytical and numerical Greeks.

Validation tests (from spec §11):
    1. Greeks finite-diff check: Numerical Greeks must match analytical
    2. Delta hedge P&L: Delta-hedged portfolio P&L should be zero under BSM
    3. Greek sum identities and boundary checks
"""

from __future__ import annotations

import numpy as np
import pytest

from greeks.analytical import (
    delta,
    gamma,
    theta,
    vega,
    rho,
    all_greeks,
    vanna,
    volga,
)
from greeks.numerical import all_numerical_greeks
from models.bsm import price as bsm_price


# Standard test params: (S, K, T, r, sigma, q)
PARAMS = [
    (100, 100, 1.0, 0.05, 0.20, 0.0),
    (100, 110, 0.5, 0.05, 0.25, 0.0),
    (100, 90, 0.5, 0.05, 0.25, 0.0),
    (100, 100, 0.25, 0.05, 0.30, 0.02),
]


class TestAnalyticalGreeks:
    """Test analytical Greek values and basic properties."""

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_call_delta_range(self, S, K, T, r, sigma, q):
        """Call delta should be in [0, 1]."""
        d = delta(S, K, T, r, sigma, q, option_type="call")
        assert 0 <= d <= 1, f"Call delta={d} out of range"

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_put_delta_range(self, S, K, T, r, sigma, q):
        """Put delta should be in [-1, 0]."""
        d = delta(S, K, T, r, sigma, q, option_type="put")
        assert -1 <= d <= 0, f"Put delta={d} out of range"

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_call_put_delta_relationship(self, S, K, T, r, sigma, q):
        """Call delta - Put delta = e^(-qT)."""
        d_call = delta(S, K, T, r, sigma, q, option_type="call")
        d_put = delta(S, K, T, r, sigma, q, option_type="put")
        expected = np.exp(-q * T)
        assert abs(d_call - d_put - expected) < 1e-10

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_gamma_positive(self, S, K, T, r, sigma, q):
        """Gamma should always be positive."""
        g = gamma(S, K, T, r, sigma, q)
        assert g > 0, f"Gamma={g} should be > 0"

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_vega_positive(self, S, K, T, r, sigma, q):
        """Vega should always be positive."""
        v = vega(S, K, T, r, sigma, q)
        assert v > 0, f"Vega={v} should be > 0"

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_call_theta_negative(self, S, K, T, r, sigma, q):
        """Call theta is typically negative (time decay)."""
        th = theta(S, K, T, r, sigma, q, option_type="call")
        # Deep ITM puts can have positive theta, but ATM/OTM calls are negative
        if abs(S - K) / K < 0.2:  # near ATM
            assert th < 0, f"ATM call theta={th} should be < 0"


class TestNumericalVsAnalytical:
    """Numerical Greeks should match analytical Greeks closely."""

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_greeks_match(self, S, K, T, r, sigma, q):
        """All first-order numerical Greeks should match analytical within tolerance."""
        analytical = all_greeks(S, K, T, r, sigma, q, option_type="call")
        numerical = all_numerical_greeks(bsm_price, S, K, T, r, sigma, q, option_type="call")

        for greek_name in ["delta", "gamma", "vega", "rho"]:
            a_val = analytical[greek_name]
            n_val = numerical[greek_name]
            # Use relative tolerance for non-tiny values
            if abs(a_val) > 1e-6:
                rel_err = abs(a_val - n_val) / abs(a_val)
                assert rel_err < 0.01, (
                    f"{greek_name}: analytical={a_val:.8f}, numerical={n_val:.8f}, "
                    f"rel_err={rel_err:.4e}"
                )
            else:
                assert abs(a_val - n_val) < 1e-6

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_put_greeks_match(self, S, K, T, r, sigma, q):
        """Put Greeks should also match."""
        analytical = all_greeks(S, K, T, r, sigma, q, option_type="put")
        numerical = all_numerical_greeks(bsm_price, S, K, T, r, sigma, q, option_type="put")

        for greek_name in ["delta", "gamma", "vega", "rho"]:
            a_val = analytical[greek_name]
            n_val = numerical[greek_name]
            if abs(a_val) > 1e-6:
                rel_err = abs(a_val - n_val) / abs(a_val)
                assert rel_err < 0.01, (
                    f"Put {greek_name}: analytical={a_val:.8f}, numerical={n_val:.8f}"
                )


class TestDeltaHedgePnL:
    """
    Delta hedge P&L test.

    A delta-hedged portfolio under BSM assumptions should have near-zero
    P&L when the underlying moves by a small amount.
    """

    def test_delta_hedge_pnl(self):
        """Portfolio: long 1 call, short Δ shares. P&L ≈ 0.5·Γ·(dS)² for small dS."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        dS = 0.5  # small move

        from models.bsm import call_price

        c0 = call_price(S, K, T, r, sigma)
        d = delta(S, K, T, r, sigma, option_type="call")
        g = gamma(S, K, T, r, sigma)

        c1 = call_price(S + dS, K, T, r, sigma)
        portfolio_pnl = (c1 - c0) - d * dS

        # Should be approximately 0.5 * gamma * dS^2
        expected_pnl = 0.5 * g * dS**2
        assert abs(portfolio_pnl - expected_pnl) < 0.001, (
            f"Delta hedge P&L={portfolio_pnl:.6f}, expected≈{expected_pnl:.6f}"
        )


class TestSecondOrderGreeks:
    """Basic sanity checks for second-order Greeks."""

    def test_vanna_finite_diff(self):
        """Vanna should match finite-difference approximation."""
        S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.20, 0.0
        h = 0.001
        d_up = delta(S, K, T, r, sigma + h, q, option_type="call")
        d_dn = delta(S, K, T, r, sigma - h, q, option_type="call")
        fd_vanna = (d_up - d_dn) / (2 * h)

        analytical_vanna = vanna(S, K, T, r, sigma, q)
        assert abs(fd_vanna - analytical_vanna) / abs(analytical_vanna) < 0.01

    def test_volga_finite_diff(self):
        """Volga should match finite-difference approximation of vega."""
        S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.20, 0.0
        h = 0.001
        v_up = vega(S, K, T, r, sigma + h, q) * 100  # unscale
        v_dn = vega(S, K, T, r, sigma - h, q) * 100
        fd_volga = (v_up - v_dn) / (2 * h)

        analytical_volga = volga(S, K, T, r, sigma, q)
        if abs(analytical_volga) > 1e-6:
            assert abs(fd_volga - analytical_volga) / abs(analytical_volga) < 0.05
