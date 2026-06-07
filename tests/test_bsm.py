"""
Tests for the Black-Scholes-Merton pricing model.

Validation tests (from spec §11):
    1. Put-Call Parity:  C - P = S·e^(-qT) - K·e^(-rT)
    2. Intrinsic value bound:  Price >= max(S-K, 0) for calls
    3. IV round-trip:  BSM(S,K,T,σ) → market price → IV solver → σ must recover original σ
    4. Known reference values (Hull textbook examples)
"""

from __future__ import annotations

import numpy as np
import pytest

from models.bsm import call_price, put_price, price, call_price_vec, put_price_vec


# ---------------------------------------------------------------------------
# Test parameters — standard cases
# ---------------------------------------------------------------------------

# (S, K, T, r, sigma, q)
STANDARD_PARAMS = [
    (100, 100, 1.0, 0.05, 0.20, 0.0),    # ATM, no dividend
    (100, 110, 0.5, 0.05, 0.25, 0.0),     # OTM call
    (100, 90, 0.5, 0.05, 0.25, 0.0),      # ITM call
    (100, 100, 0.25, 0.05, 0.30, 0.02),   # ATM with dividend
    (50, 55, 1.0, 0.08, 0.30, 0.0),       # Deep OTM call
    (150, 100, 2.0, 0.03, 0.15, 0.01),    # Deep ITM call
]


class TestBSMPricing:
    """Core BSM pricing tests."""

    def test_call_price_positive(self):
        """Call price should always be positive."""
        for params in STANDARD_PARAMS:
            c = call_price(*params)
            assert c > 0, f"Call price should be > 0, got {c} for params {params}"

    def test_put_price_positive(self):
        """Put price should always be positive."""
        for params in STANDARD_PARAMS:
            p = put_price(*params)
            assert p > 0, f"Put price should be > 0, got {p} for params {params}"

    def test_call_upper_bound(self):
        """Call price <= S (discounted by dividend)."""
        for S, K, T, r, sigma, q in STANDARD_PARAMS:
            c = call_price(S, K, T, r, sigma, q)
            assert c <= S * np.exp(-q * T) + 1e-10

    def test_put_upper_bound(self):
        """Put price <= K * e^(-rT)."""
        for S, K, T, r, sigma, q in STANDARD_PARAMS:
            p = put_price(S, K, T, r, sigma, q)
            assert p <= K * np.exp(-r * T) + 1e-10

    def test_call_intrinsic_bound(self):
        """Call price >= max(S·e^(-qT) - K·e^(-rT), 0)."""
        for S, K, T, r, sigma, q in STANDARD_PARAMS:
            c = call_price(S, K, T, r, sigma, q)
            intrinsic = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0)
            assert c >= intrinsic - 1e-10


class TestPutCallParity:
    """Put-Call Parity: C - P = S·e^(-qT) - K·e^(-rT)."""

    @pytest.mark.parametrize("S,K,T,r,sigma,q", STANDARD_PARAMS)
    def test_put_call_parity(self, S, K, T, r, sigma, q):
        c = call_price(S, K, T, r, sigma, q)
        p = put_price(S, K, T, r, sigma, q)
        lhs = c - p
        rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert abs(lhs - rhs) < 1e-10, (
            f"Put-call parity violated: C-P={lhs:.10f}, S*e^(-qT)-K*e^(-rT)={rhs:.10f}"
        )


class TestIVRoundTrip:
    """IV Round-Trip: BSM → price → IV solver → must recover original σ."""

    @pytest.mark.parametrize("S,K,T,r,sigma,q", STANDARD_PARAMS)
    def test_iv_round_trip_call(self, S, K, T, r, sigma, q):
        from volatility.implied_vol import implied_vol

        market_price = call_price(S, K, T, r, sigma, q)
        recovered_sigma = implied_vol(market_price, S, K, T, r, q, option_type="call")
        assert abs(recovered_sigma - sigma) < 1e-6, (
            f"IV round-trip failed: original σ={sigma}, recovered σ={recovered_sigma:.8f}"
        )

    @pytest.mark.parametrize("S,K,T,r,sigma,q", STANDARD_PARAMS)
    def test_iv_round_trip_put(self, S, K, T, r, sigma, q):
        from volatility.implied_vol import implied_vol

        market_price = put_price(S, K, T, r, sigma, q)
        recovered_sigma = implied_vol(market_price, S, K, T, r, q, option_type="put")
        assert abs(recovered_sigma - sigma) < 1e-6, (
            f"IV round-trip failed: original σ={sigma}, recovered σ={recovered_sigma:.8f}"
        )


class TestKnownValues:
    """Test against known textbook values (Hull, 10th ed examples)."""

    def test_hull_example_call(self):
        """Hull Example: S=42, K=40, T=0.5, r=0.10, σ=0.20 → C ≈ 4.76."""
        c = call_price(42, 40, 0.5, 0.10, 0.20)
        assert abs(c - 4.76) < 0.01, f"Expected ~4.76, got {c:.4f}"

    def test_hull_example_put(self):
        """Hull Example: S=42, K=40, T=0.5, r=0.10, σ=0.20 → P ≈ 0.81."""
        p = put_price(42, 40, 0.5, 0.10, 0.20)
        assert abs(p - 0.81) < 0.01, f"Expected ~0.81, got {p:.4f}"


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_at_expiry(self):
        """At T=0, price should equal intrinsic value."""
        assert call_price(105, 100, 0, 0.05, 0.20) == pytest.approx(5.0, abs=1e-10)
        assert put_price(95, 100, 0, 0.05, 0.20) == pytest.approx(5.0, abs=1e-10)
        assert call_price(95, 100, 0, 0.05, 0.20) == pytest.approx(0.0, abs=1e-10)
        assert put_price(105, 100, 0, 0.05, 0.20) == pytest.approx(0.0, abs=1e-10)

    def test_deep_itm_call(self):
        """Deep ITM call should be close to S - K·e^(-rT)."""
        c = call_price(200, 100, 1.0, 0.05, 0.20)
        expected = 200 - 100 * np.exp(-0.05)
        assert abs(c - expected) < 1.0  # within $1

    def test_deep_otm_call_near_zero(self):
        """Deep OTM call should be near zero."""
        c = call_price(50, 200, 0.1, 0.05, 0.20)
        assert c < 0.01

    def test_price_function_routing(self):
        """price() should correctly route to call or put."""
        c = price(100, 100, 1.0, 0.05, 0.20, option_type="call")
        p = price(100, 100, 1.0, 0.05, 0.20, option_type="put")
        assert c == call_price(100, 100, 1.0, 0.05, 0.20)
        assert p == put_price(100, 100, 1.0, 0.05, 0.20)

    def test_invalid_option_type(self):
        with pytest.raises(ValueError):
            price(100, 100, 1.0, 0.05, 0.20, option_type="invalid")

    def test_increasing_vol_increases_price(self):
        """Higher volatility → higher option price (for both call and put)."""
        c_low = call_price(100, 100, 1.0, 0.05, 0.10)
        c_high = call_price(100, 100, 1.0, 0.05, 0.40)
        assert c_high > c_low

        p_low = put_price(100, 100, 1.0, 0.05, 0.10)
        p_high = put_price(100, 100, 1.0, 0.05, 0.40)
        assert p_high > p_low


class TestVectorised:
    """Test vectorised pricing functions."""

    def test_vec_matches_scalar(self):
        """Vectorised output should match scalar loop."""
        S = np.array([100, 110, 90])
        K = np.array([100, 100, 100])
        T = np.array([1.0, 0.5, 0.25])
        r = np.array([0.05, 0.05, 0.05])
        sigma = np.array([0.20, 0.25, 0.30])

        vec_calls = call_price_vec(S, K, T, r, sigma)
        vec_puts = put_price_vec(S, K, T, r, sigma)

        for i in range(3):
            scalar_c = call_price(S[i], K[i], T[i], r[i], sigma[i])
            scalar_p = put_price(S[i], K[i], T[i], r[i], sigma[i])
            assert abs(vec_calls[i] - scalar_c) < 1e-10
            assert abs(vec_puts[i] - scalar_p) < 1e-10
