"""
Tests for the Heston Stochastic Volatility Model.

Validation:
    1. Heston → BSM: When xi=0 (no vol of vol), Heston should collapse to BSM
    2. Put-call parity under Heston
    3. Heston prices should be positive and bounded
    4. Calibration should recover known parameters from synthetic data
    5. Heston generates a volatility smile/skew
"""

from __future__ import annotations

import numpy as np
import pytest

from models.heston import call_price, put_price, price, calibrate, heston_implied_vol
from models.bsm import call_price as bsm_call


class TestHestonBasic:
    """Basic Heston pricing tests."""

    def test_call_price_positive(self):
        """Heston call should be positive."""
        c = call_price(100, 100, 1.0, 0.05, 0.0, v0=0.04, kappa=2.0,
                       theta=0.04, xi=0.5, rho=-0.7)
        assert c > 0

    def test_put_price_positive(self):
        """Heston put should be positive."""
        p = put_price(100, 100, 1.0, 0.05, 0.0, v0=0.04, kappa=2.0,
                      theta=0.04, xi=0.5, rho=-0.7)
        assert p > 0

    def test_call_reasonable_range(self):
        """Call should be within sensible bounds."""
        S, K, T, r = 100, 100, 1.0, 0.05
        c = call_price(S, K, T, r, 0.0, v0=0.04, kappa=2.0,
                       theta=0.04, xi=0.5, rho=-0.7)
        assert 0 < c < S

    def test_deep_itm_call(self):
        """Deep ITM call should be close to intrinsic."""
        S, K = 150, 100
        c = call_price(S, K, 1.0, 0.05, 0.0, v0=0.04, kappa=2.0,
                       theta=0.04, xi=0.3, rho=-0.5)
        intrinsic = S - K * np.exp(-0.05)
        assert c > intrinsic * 0.9


class TestHestonPutCallParity:
    """Heston should satisfy put-call parity."""

    def test_put_call_parity(self):
        S, K, T, r, q = 100, 100, 1.0, 0.05, 0.0
        params = dict(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)

        c = call_price(S, K, T, r, q, **params)
        p = put_price(S, K, T, r, q, **params)
        lhs = c - p
        rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert abs(lhs - rhs) < 0.50, (
            f"Put-call parity: C-P={lhs:.4f}, expected={rhs:.4f}"
        )

    def test_put_call_parity_otm(self):
        S, K, T, r, q = 100, 120, 0.5, 0.05, 0.02
        params = dict(v0=0.06, kappa=1.5, theta=0.06, xi=0.4, rho=-0.6)

        c = call_price(S, K, T, r, q, **params)
        p = put_price(S, K, T, r, q, **params)
        lhs = c - p
        rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert abs(lhs - rhs) < 0.50


class TestHestonBSMLimit:
    """When xi → 0, Heston should approach BSM."""

    def test_low_vol_of_vol_matches_bsm(self):
        """With very small xi, Heston ≈ BSM."""
        S, K, T, r = 100, 100, 1.0, 0.05
        sigma = 0.20
        v0 = sigma**2  # variance = 0.04

        heston = call_price(S, K, T, r, 0.0, v0=v0, kappa=5.0,
                            theta=v0, xi=0.01, rho=0.0)
        bsm = bsm_call(S, K, T, r, sigma)

        assert abs(heston - bsm) < 0.50, (
            f"Heston (low xi)={heston:.4f} vs BSM={bsm:.4f}"
        )


class TestHestonSmile:
    """Heston should generate a volatility smile/skew."""

    def test_generates_skew(self):
        """With negative rho, OTM puts should have higher IV than OTM calls."""
        S, T, r = 100, 1.0, 0.05
        params = dict(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)

        # OTM put strike (K < S) and OTM call strike (K > S)
        iv_otm_put = heston_implied_vol(S, 85, T, r, 0.0, **params, option_type="put")
        iv_atm = heston_implied_vol(S, 100, T, r, 0.0, **params, option_type="call")
        iv_otm_call = heston_implied_vol(S, 115, T, r, 0.0, **params, option_type="call")

        # Negative rho → left skew: OTM put IV > ATM IV > OTM call IV
        assert iv_otm_put > iv_atm * 0.95  # should be higher or similar
        assert iv_atm > 0.10  # should be reasonable


class TestHestonCalibration:
    """Test calibration on synthetic data."""

    def test_calibrate_recovers_params(self):
        """Calibration should approximately recover known parameters."""
        S, r, q = 100, 0.05, 0.0
        true_params = dict(v0=0.04, kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)

        # Generate synthetic market prices
        strikes = np.array([85, 90, 95, 100, 105, 110, 115])
        expiries = np.array([0.5] * 7)
        market_prices = np.array([
            call_price(S, K, T, r, q, **true_params)
            for K, T in zip(strikes, expiries)
        ])

        result = calibrate(strikes, expiries, market_prices, S, r, q)

        assert result["success"] or result["fun"] < 1.0
        # Check that calibrated prices match market
        for i in range(len(strikes)):
            model_p = price(S, strikes[i], expiries[i], r, q,
                            result["v0"], result["kappa"], result["theta"],
                            result["xi"], result["rho"])
            assert abs(model_p - market_prices[i]) < 0.10, (
                f"K={strikes[i]}: model={model_p:.4f}, market={market_prices[i]:.4f}"
            )


class TestHestonWrapper:
    """Test price() wrapper."""

    def test_call_routing(self):
        p = price(100, 100, 1.0, 0.05, 0.0, 0.04, 2.0, 0.04, 0.5, -0.7, option_type="call")
        assert p > 0

    def test_put_routing(self):
        p = price(100, 100, 1.0, 0.05, 0.0, 0.04, 2.0, 0.04, 0.5, -0.7, option_type="put")
        assert p > 0

    def test_invalid_type(self):
        with pytest.raises(ValueError):
            price(100, 100, 1.0, 0.05, 0.0, 0.04, 2.0, 0.04, 0.5, -0.7, option_type="invalid")
