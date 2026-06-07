"""
Tests for the Binomial Option Pricing Model (BOPM).

Validation tests (from spec §11):
    1. BOPM → BSM convergence: As N→∞, BOPM price must converge to BSM
    2. American >= European: American option price >= European price
    3. Put-call parity for European BOPM
    4. Early exercise: American put on non-dividend stock can be optimal
"""

from __future__ import annotations

import numpy as np
import pytest

from models.bopm import crr_price, lr_price, price, build_tree
from models.bsm import call_price as bsm_call, put_price as bsm_put


# Standard params
PARAMS = [
    (100, 100, 1.0, 0.05, 0.20, 0.0),   # ATM
    (100, 110, 0.5, 0.05, 0.25, 0.0),    # OTM call
    (100, 90, 0.5, 0.05, 0.25, 0.0),     # ITM call
    (100, 100, 0.25, 0.05, 0.30, 0.02),  # with dividend
]


class TestCRRConvergence:
    """CRR should converge to BSM as N increases."""

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_crr_call_converges_to_bsm(self, S, K, T, r, sigma, q):
        bsm = bsm_call(S, K, T, r, sigma, q)
        crr = crr_price(S, K, T, r, sigma, q, option_type="call", american=False, N=500)
        assert abs(crr - bsm) < 0.05, (
            f"CRR call={crr:.4f} vs BSM={bsm:.4f}, diff={abs(crr-bsm):.4f}"
        )

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_crr_put_converges_to_bsm(self, S, K, T, r, sigma, q):
        bsm = bsm_put(S, K, T, r, sigma, q)
        crr = crr_price(S, K, T, r, sigma, q, option_type="put", american=False, N=500)
        assert abs(crr - bsm) < 0.05, (
            f"CRR put={crr:.4f} vs BSM={bsm:.4f}, diff={abs(crr-bsm):.4f}"
        )

    def test_crr_convergence_monotonic(self):
        """Error should decrease as N increases."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        bsm = bsm_call(S, K, T, r, sigma)

        errors = []
        for N in [50, 100, 200, 500]:
            crr = crr_price(S, K, T, r, sigma, N=N)
            errors.append(abs(crr - bsm))

        # Error at N=500 should be smaller than at N=50
        assert errors[-1] < errors[0]


class TestLRConvergence:
    """Leisen-Reimer should converge faster than CRR."""

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_lr_call_converges_to_bsm(self, S, K, T, r, sigma, q):
        bsm = bsm_call(S, K, T, r, sigma, q)
        lr = lr_price(S, K, T, r, sigma, q, option_type="call", american=False, N=51)
        assert abs(lr - bsm) < 0.05, (
            f"LR call={lr:.4f} vs BSM={bsm:.4f} (with only 51 steps)"
        )

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_lr_put_converges_to_bsm(self, S, K, T, r, sigma, q):
        bsm = bsm_put(S, K, T, r, sigma, q)
        lr = lr_price(S, K, T, r, sigma, q, option_type="put", american=False, N=51)
        assert abs(lr - bsm) < 0.05, (
            f"LR put={lr:.4f} vs BSM={bsm:.4f} (with only 51 steps)"
        )

    def test_lr_faster_convergence_than_crr(self):
        """LR at 51 steps should be closer to BSM than CRR at 51 steps."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        bsm = bsm_call(S, K, T, r, sigma)

        crr = crr_price(S, K, T, r, sigma, N=51)
        lr = lr_price(S, K, T, r, sigma, N=51)

        assert abs(lr - bsm) < abs(crr - bsm), (
            f"LR error={abs(lr-bsm):.6f} should be < CRR error={abs(crr-bsm):.6f}"
        )


class TestAmericanOptions:
    """American option specific tests."""

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_american_geq_european_call(self, S, K, T, r, sigma, q):
        """American call >= European call."""
        eu = crr_price(S, K, T, r, sigma, q, option_type="call", american=False, N=200)
        am = crr_price(S, K, T, r, sigma, q, option_type="call", american=True, N=200)
        assert am >= eu - 1e-10

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_american_geq_european_put(self, S, K, T, r, sigma, q):
        """American put >= European put."""
        eu = crr_price(S, K, T, r, sigma, q, option_type="put", american=False, N=200)
        am = crr_price(S, K, T, r, sigma, q, option_type="put", american=True, N=200)
        assert am >= eu - 1e-10

    def test_american_call_no_dividend_equals_european(self):
        """Without dividends, American call = European call."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        eu = crr_price(S, K, T, r, sigma, option_type="call", american=False, N=300)
        am = crr_price(S, K, T, r, sigma, option_type="call", american=True, N=300)
        # Should be essentially equal (never optimal to exercise early without dividends)
        assert abs(am - eu) < 0.01

    def test_american_put_greater_than_european(self):
        """For deep ITM put, American > European due to early exercise value."""
        S, K, T, r, sigma = 80, 100, 1.0, 0.08, 0.20
        eu = crr_price(S, K, T, r, sigma, option_type="put", american=False, N=300)
        am = crr_price(S, K, T, r, sigma, option_type="put", american=True, N=300)
        assert am > eu + 0.01, (
            f"Deep ITM American put={am:.4f} should be > European put={eu:.4f}"
        )

    def test_american_put_geq_intrinsic(self):
        """American put price >= intrinsic value."""
        S, K, T, r, sigma = 80, 100, 1.0, 0.05, 0.20
        am = crr_price(S, K, T, r, sigma, option_type="put", american=True, N=200)
        intrinsic = max(K - S, 0)
        assert am >= intrinsic - 1e-10


class TestBOPMPutCallParity:
    """European BOPM should satisfy put-call parity."""

    @pytest.mark.parametrize("S,K,T,r,sigma,q", PARAMS)
    def test_european_put_call_parity(self, S, K, T, r, sigma, q):
        c = crr_price(S, K, T, r, sigma, q, option_type="call", american=False, N=500)
        p = crr_price(S, K, T, r, sigma, q, option_type="put", american=False, N=500)
        lhs = c - p
        rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
        assert abs(lhs - rhs) < 0.10, (
            f"Put-call parity: C-P={lhs:.4f}, S*e^(-qT)-K*e^(-rT)={rhs:.4f}"
        )


class TestBuildTree:
    """Test tree visualization helper."""

    def test_tree_structure(self):
        tree = build_tree(100, 100, 1.0, 0.05, 0.20, N=5)
        assert len(tree["asset_tree"]) == 6  # N+1 steps
        assert len(tree["option_tree"]) == 6
        assert len(tree["asset_tree"][0]) == 1  # root
        assert len(tree["asset_tree"][5]) == 6  # N+1 nodes at maturity
        assert tree["params"]["u"] > 1
        assert tree["params"]["d"] < 1

    def test_tree_root_equals_price(self):
        """Tree root option value should equal the price function."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20
        N = 50
        tree = build_tree(S, K, T, r, sigma, N=N)
        tree_price = tree["option_tree"][0][0]
        func_price = crr_price(S, K, T, r, sigma, N=N)
        assert abs(tree_price - func_price) < 1e-10


class TestPriceWrapper:
    """Test the convenience price() wrapper."""

    def test_crr_routing(self):
        p1 = price(100, 100, 1.0, 0.05, 0.20, method="crr", N=100)
        p2 = crr_price(100, 100, 1.0, 0.05, 0.20, N=100)
        assert p1 == p2

    def test_lr_routing(self):
        p1 = price(100, 100, 1.0, 0.05, 0.20, method="lr", N=101)
        p2 = lr_price(100, 100, 1.0, 0.05, 0.20, N=101)
        assert p1 == p2

    def test_invalid_method(self):
        with pytest.raises(ValueError):
            price(100, 100, 1.0, 0.05, 0.20, method="invalid")
