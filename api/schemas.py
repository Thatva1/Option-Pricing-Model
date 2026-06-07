"""
Pydantic v2 request/response schemas for the API.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class OptionType(str, Enum):
    call = "call"
    put = "put"


class PricingModel(str, Enum):
    bsm = "bsm"
    bopm_crr = "bopm_crr"
    bopm_lr = "bopm_lr"
    monte_carlo = "monte_carlo"
    finite_difference = "finite_difference"
    heston = "heston"
    jump_diffusion = "jump_diffusion"


class FDMMethod(str, Enum):
    explicit = "explicit"
    implicit = "implicit"
    crank_nicolson = "crank-nicolson"


class ExoticType(str, Enum):
    european = "european"
    asian = "asian"
    barrier = "barrier"
    lookback = "lookback"


# ---------------------------------------------------------------------------
# Price request / response
# ---------------------------------------------------------------------------

class PriceRequest(BaseModel):
    """Request body for POST /price."""
    S: float = Field(..., gt=0, description="Spot price")
    K: float = Field(..., gt=0, description="Strike price")
    T: float = Field(..., gt=0, description="Time to expiry (years)")
    r: float = Field(..., description="Risk-free rate (annualised)")
    sigma: float = Field(..., gt=0, description="Volatility (annualised)")
    q: float = Field(0.0, ge=0, description="Continuous dividend yield")
    option_type: OptionType = Field(OptionType.call, description="Call or put")
    model: PricingModel = Field(PricingModel.bsm, description="Pricing model")
    american: bool = Field(False, description="American exercise (BOPM/FDM only)")

    # Model-specific optional params
    N: int = Field(200, ge=10, description="Steps (BOPM) or grid points (FDM)")
    n_paths: int = Field(100_000, ge=1000, description="MC paths")
    n_steps: int = Field(252, ge=10, description="MC time steps")
    fdm_method: FDMMethod = Field(FDMMethod.crank_nicolson, description="FDM scheme")
    exotic: ExoticType = Field(ExoticType.european, description="Exotic type (MC only)")
    barrier: Optional[float] = Field(None, description="Barrier level (barrier options)")
    barrier_type: str = Field("up-and-out", description="Barrier type")

    # Heston params
    v0: Optional[float] = Field(None, gt=0, description="Heston: initial variance")
    kappa: Optional[float] = Field(None, gt=0, description="Heston: mean reversion speed")
    theta: Optional[float] = Field(None, gt=0, description="Heston: long-run variance")
    xi: Optional[float] = Field(None, gt=0, description="Heston: vol of vol")
    rho: Optional[float] = Field(None, ge=-1, le=1, description="Heston: spot-vol correlation")

    # Jump diffusion params
    lam: Optional[float] = Field(None, ge=0, description="Jump intensity")
    mu_j: Optional[float] = Field(None, description="Mean log-jump size")
    sigma_j: Optional[float] = Field(None, ge=0, description="Std of log-jump size")


class PriceResponse(BaseModel):
    """Response for POST /price."""
    price: float
    model: str
    option_type: str
    std_error: Optional[float] = None
    ci_95_low: Optional[float] = None
    ci_95_high: Optional[float] = None


# ---------------------------------------------------------------------------
# Greeks request / response
# ---------------------------------------------------------------------------

class GreeksRequest(BaseModel):
    """Request body for POST /greeks."""
    S: float = Field(..., gt=0)
    K: float = Field(..., gt=0)
    T: float = Field(..., gt=0)
    r: float = Field(...)
    sigma: float = Field(..., gt=0)
    q: float = Field(0.0, ge=0)
    option_type: OptionType = Field(OptionType.call)
    numerical: bool = Field(False, description="Use numerical Greeks instead of analytical")


class GreeksResponse(BaseModel):
    """Response for POST /greeks."""
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float
    method: str  # "analytical" or "numerical"


# ---------------------------------------------------------------------------
# Vol surface request / response
# ---------------------------------------------------------------------------

class VolSurfaceRequest(BaseModel):
    """Request body for GET /vol-surface."""
    ticker: str = Field(..., description="Ticker symbol (e.g. SPY, AAPL)")
    max_expiries: int = Field(5, ge=1, le=12, description="Max expiry dates to include")


class VolSurfaceResponse(BaseModel):
    """Response for GET /vol-surface."""
    ticker: str
    spot: float
    moneyness: list[float]
    expiries: list[float]
    iv_grid: list[list[float]]


# ---------------------------------------------------------------------------
# IV solver
# ---------------------------------------------------------------------------

class IVRequest(BaseModel):
    """Request body for POST /implied-vol."""
    market_price: float = Field(..., gt=0)
    S: float = Field(..., gt=0)
    K: float = Field(..., gt=0)
    T: float = Field(..., gt=0)
    r: float = Field(...)
    q: float = Field(0.0, ge=0)
    option_type: OptionType = Field(OptionType.call)


class IVResponse(BaseModel):
    """Response for POST /implied-vol."""
    implied_vol: float
    option_type: str
