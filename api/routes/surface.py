"""
GET /vol-surface — Build and return a volatility surface.
POST /implied-vol — Solve for implied volatility.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from api.schemas import VolSurfaceResponse, IVRequest, IVResponse

router = APIRouter()


@router.get("/vol-surface", response_model=VolSurfaceResponse)
def get_vol_surface(
    ticker: str = Query(..., description="Ticker symbol"),
    max_expiries: int = Query(5, ge=1, le=12),
) -> VolSurfaceResponse:
    """
    Build a volatility surface from live market data.

    Returns a 2D grid of implied volatilities indexed by moneyness and expiry.
    """
    try:
        from volatility.vol_surface import build_surface_from_market

        surface = build_surface_from_market(ticker, max_expiries)

        return VolSurfaceResponse(
            ticker=ticker,
            spot=surface.S,
            moneyness=surface.moneyness.tolist(),
            expiries=surface.expiries.tolist(),
            iv_grid=surface.iv_grid.tolist(),
        )
    except Exception as e:
        raise HTTPException(500, f"Vol surface error: {str(e)}")


@router.post("/implied-vol", response_model=IVResponse)
def compute_implied_vol(req: IVRequest) -> IVResponse:
    """Solve for implied volatility from a market price."""
    try:
        from volatility.implied_vol import implied_vol

        iv = implied_vol(
            req.market_price, req.S, req.K, req.T, req.r,
            req.q, req.option_type.value,
        )
        return IVResponse(implied_vol=iv, option_type=req.option_type.value)
    except Exception as e:
        raise HTTPException(500, f"IV solver error: {str(e)}")
