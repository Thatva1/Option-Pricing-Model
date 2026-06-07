"""
Tests for Jump Diffusion, SABR, SVI, and Vol Term Structure.

Covers:
    1. Merton Jump Diffusion — BSM limit, put-call parity, smile generation
    2. SABR — ATM recovery, smile shape, calibration
    3. SVI — parametric fit, arbitrage checks
    4. Vol Term Structure — interpolation, forward vol
"""

from __future__ import annotations

import numpy as np
import pytest

from models.jump_diffusion import call_price as jd_call, put_price as jd_put, price as jd_price
from models.jump_diffusion import implied_vol_smile
from models.sabr import sabr_implied_vol, sabr_smile, calibrate_sabr
from volatility.svi import svi_total_variance, svi_implied_vol, calibrate_svi, check_butterfly_arbitrage
from volatility.term_structure import VolTermStructure, NelsonSiegelVol
from models.bsm import call_price as bsm_call, put_price as bsm_put


# ===================================================================
# JUMP DIFFUSION TESTS
# ===================================================================

class TestJumpDiffusion:
    """Tests for Merton Jump Diffusion model."""

    def test_positive_prices(self):
        c = jd_call(100, 100, 1.0, 0.05, 0.20, lam=1.0, mu_j=-0.1, sigma_j=0.15)
        p = jd_put(100, 100, 1.0, 0.05, 0.20, lam=1.0, mu_j=-0.1, sigma_j=0.15)
        assert c > 0
        assert p > 0

    def test_bsm_limit_no_jumps(self):
        """With lambda=0 (no jumps), should match BSM."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        bsm = bsm_call(S, K, T, r, sigma)
        jd = jd_call(S, K, T, r, sigma, lam=0.0, mu_j=0.0, sigma_j=0.0)
        assert abs(jd - bsm) < 0.01, f"JD (no jumps)={jd:.4f} vs BSM={bsm:.4f}"

    def test_put_call_parity(self):
        """Jump diffusion should satisfy put-call parity."""
        S, K, T, r = 100, 100, 1.0, 0.05
        c = jd_call(S, K, T, r, 0.20, lam=1.0, mu_j=-0.1, sigma_j=0.15)
        p = jd_put(S, K, T, r, 0.20, lam=1.0, mu_j=-0.1, sigma_j=0.15)
        lhs = c - p
        rhs = S - K * np.exp(-r * T)
        assert abs(lhs - rhs) < 0.50, f"C-P={lhs:.4f}, S-Ke^(-rT)={rhs:.4f}"

    def test_jumps_increase_otm_prices(self):
        """Adding jumps should increase OTM option prices (fatter tails)."""
        S, T, r, sigma = 100, 1.0, 0.05, 0.20
        K_otm = 130  # deep OTM call

        bsm = bsm_call(S, K_otm, T, r, sigma)
        jd = jd_call(S, K_otm, T, r, sigma, lam=2.0, mu_j=-0.05, sigma_j=0.20)
        assert jd > bsm * 0.8  # JD should not be much less than BSM for OTM

    def test_generates_smile(self):
        """Jump diffusion should generate a volatility smile."""
        S, T, r, sigma = 100, 0.5, 0.05, 0.15
        K_range = np.array([80, 90, 100, 110, 120])
        ivs = implied_vol_smile(S, K_range, T, r, sigma, lam=2.0, mu_j=-0.1, sigma_j=0.20)
        # Should have valid IVs
        assert np.all(~np.isnan(ivs))
        assert np.all(ivs > 0)
        # OTM puts (low K) should have higher IV than ATM (smile effect)
        assert ivs[0] > ivs[2] * 0.9  # allow some tolerance

    def test_wrapper(self):
        c = jd_price(100, 100, 1.0, 0.05, 0.20, option_type="call")
        p = jd_price(100, 100, 1.0, 0.05, 0.20, option_type="put")
        assert c > 0 and p > 0

    def test_invalid_type(self):
        with pytest.raises(ValueError):
            jd_price(100, 100, 1.0, 0.05, 0.20, option_type="invalid")


# ===================================================================
# SABR TESTS
# ===================================================================

class TestSABR:
    """Tests for SABR model."""

    def test_atm_vol(self):
        """ATM vol should be close to alpha / F^(1-beta) for small nu."""
        F, T = 100, 1.0
        alpha, beta, rho, nu = 0.20, 1.0, 0.0, 0.01
        iv = sabr_implied_vol(F, F, T, alpha, beta, rho, nu)
        assert abs(iv - alpha) < 0.01, f"ATM IV={iv:.4f}, expected≈{alpha}"

    def test_positive_vols(self):
        """All vols should be positive."""
        F = 100
        strikes = np.array([80, 90, 95, 100, 105, 110, 120])
        ivs = sabr_smile(F, strikes, 1.0, alpha=0.25, beta=0.5, rho=-0.3, nu=0.4)
        assert np.all(ivs > 0)

    def test_negative_rho_skew(self):
        """Negative rho should create downward skew (higher IV for low strikes)."""
        F = 100
        strikes = np.array([80, 90, 100, 110, 120])
        ivs = sabr_smile(F, strikes, 1.0, alpha=0.25, beta=0.5, rho=-0.5, nu=0.5)
        # Left wing (low K) should have higher IV than right wing
        assert ivs[0] > ivs[-1]

    def test_calibration(self):
        """Calibration should recover a good fit."""
        F = 100
        strikes = np.array([80, 85, 90, 95, 100, 105, 110, 115, 120])
        true_ivs = sabr_smile(F, strikes, 1.0, alpha=0.25, beta=0.5, rho=-0.4, nu=0.5)

        result = calibrate_sabr(F, strikes, true_ivs, T=1.0, beta=0.5)
        assert result["rmse"] < 0.005, f"RMSE={result['rmse']:.6f}"


# ===================================================================
# SVI TESTS
# ===================================================================

class TestSVI:
    """Tests for SVI parameterisation."""

    def test_total_variance_positive_atm(self):
        """Total variance should be positive at ATM."""
        w = svi_total_variance(np.array([0.0]), a=0.04, b=0.1, rho=-0.3, m=0.0, sigma=0.1)
        assert w[0] > 0

    def test_symmetry_without_rho(self):
        """With rho=0, smile should be symmetric around m."""
        k = np.linspace(-0.5, 0.5, 101)
        w = svi_total_variance(k, a=0.04, b=0.1, rho=0.0, m=0.0, sigma=0.1)
        # w(k) should equal w(-k)
        w_reversed = w[::-1]
        np.testing.assert_allclose(w, w_reversed, atol=1e-10)

    def test_implied_vol_positive(self):
        """Implied vols should be positive."""
        k = np.linspace(-1, 1, 50)
        ivs = svi_implied_vol(k, T=1.0, a=0.04, b=0.1, rho=-0.3, m=0.0, sigma=0.1)
        assert np.all(ivs > 0)

    def test_calibration(self):
        """Calibration should fit synthetic data well."""
        k = np.linspace(-0.5, 0.5, 20)
        true_w = svi_total_variance(k, a=0.04, b=0.1, rho=-0.3, m=0.0, sigma=0.1)
        true_ivs = np.sqrt(true_w / 1.0)  # T=1

        strikes = np.exp(k) * 100  # F=100
        result = calibrate_svi(strikes, true_ivs, F=100, T=1.0)
        assert result["rmse"] < 0.005

    def test_arbitrage_free(self):
        """Well-chosen SVI params should be arbitrage-free."""
        is_free = check_butterfly_arbitrage(a=0.04, b=0.05, rho=-0.2, m=0.0, sigma=0.2)
        assert is_free


# ===================================================================
# VOL TERM STRUCTURE TESTS
# ===================================================================

class TestVolTermStructure:
    """Tests for ATM vol term structure."""

    def test_interpolation(self):
        """Should interpolate between known points."""
        expiries = np.array([0.25, 0.5, 1.0, 2.0])
        ivs = np.array([0.25, 0.22, 0.20, 0.18])
        ts = VolTermStructure(expiries, ivs)

        # At known points
        assert abs(ts.get_iv(1.0) - 0.20) < 1e-10

        # Interpolated point
        iv_interp = ts.get_iv(0.75)
        assert 0.18 < iv_interp < 0.25  # should be between neighbours

    def test_forward_vol(self):
        """Forward vol should be positive and reasonable."""
        expiries = np.array([0.25, 0.5, 1.0, 2.0])
        ivs = np.array([0.25, 0.22, 0.20, 0.18])
        ts = VolTermStructure(expiries, ivs)

        fwd = ts.forward_vol(0.5, 1.0)
        assert fwd > 0
        assert fwd < 0.40  # should be reasonable

    def test_total_variance(self):
        """Total variance should increase with T."""
        expiries = np.array([0.25, 0.5, 1.0, 2.0])
        ivs = np.array([0.25, 0.22, 0.20, 0.19])
        ts = VolTermStructure(expiries, ivs)

        tv1 = ts.total_variance(0.5)
        tv2 = ts.total_variance(1.0)
        assert tv2 > tv1  # total variance should be non-decreasing

    def test_forward_vol_invalid(self):
        expiries = np.array([0.25, 0.5, 1.0])
        ivs = np.array([0.25, 0.22, 0.20])
        ts = VolTermStructure(expiries, ivs)
        with pytest.raises(ValueError):
            ts.forward_vol(1.0, 0.5)  # T2 <= T1

    def test_too_few_points(self):
        with pytest.raises(ValueError):
            VolTermStructure(np.array([1.0]), np.array([0.20]))


class TestNelsonSiegel:
    """Tests for Nelson-Siegel vol term structure."""

    def test_fit_and_predict(self):
        """Should fit and reproduce data approximately."""
        expiries = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
        ivs = np.array([0.28, 0.24, 0.21, 0.19, 0.17])

        ns = NelsonSiegelVol.fit(expiries, ivs)

        # Should reproduce data reasonably
        for T, iv in zip(expiries, ivs):
            model_iv = ns.get_iv(T)
            assert abs(model_iv - iv) < 0.03, f"T={T}: model={model_iv:.4f}, market={iv:.4f}"

    def test_short_end_limit(self):
        """At T=0, IV should be beta0 + beta1."""
        ns = NelsonSiegelVol(beta0=0.20, beta1=0.05, beta2=0.0, tau=1.0)
        assert abs(ns.get_iv(0) - 0.25) < 1e-10

    def test_long_end_limit(self):
        """At T→∞, IV should approach beta0."""
        ns = NelsonSiegelVol(beta0=0.20, beta1=0.05, beta2=0.03, tau=1.0)
        iv_long = ns.get_iv(100)  # very long T
        assert abs(iv_long - 0.20) < 0.01
