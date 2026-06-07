"""
POST /greeks — Compute option Greeks.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.schemas import GreeksRequest, GreeksResponse

router = APIRouter()


@router.post("/greeks", response_model=GreeksResponse)
def compute_greeks(req: GreeksRequest) -> GreeksResponse:
    """
    Compute first-order Greeks (Delta, Gamma, Theta, Vega, Rho).

    Set numerical=true to use finite-difference Greeks instead of analytical.
    """
    try:
        if req.numerical:
            from greeks.numerical import all_numerical_greeks
            from models.bsm import price as bsm_price

            g = all_numerical_greeks(
                bsm_price, req.S, req.K, req.T, req.r, req.sigma,
                req.q, req.option_type.value,
            )
            method = "numerical"
        else:
            from greeks.analytical import all_greeks

            g = all_greeks(
                req.S, req.K, req.T, req.r, req.sigma,
                req.q, req.option_type.value,
            )
            method = "analytical"

        return GreeksResponse(
            delta=g["delta"],
            gamma=g["gamma"],
            theta=g["theta"],
            vega=g["vega"],
            rho=g["rho"],
            method=method,
        )
    except Exception as e:
        raise HTTPException(500, f"Greeks computation error: {str(e)}")
