"""
POST /price — Unified option pricing endpoint.

Supports all 6 pricing models with a single request schema.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.schemas import PriceRequest, PriceResponse

router = APIRouter()


@router.post("/price", response_model=PriceResponse)
def compute_price(req: PriceRequest) -> PriceResponse:
    """
    Price an option using the selected model.

    Models: bsm, bopm_crr, bopm_lr, monte_carlo, finite_difference, heston, jump_diffusion
    """
    try:
        if req.model == "bsm":
            from models.bsm import price
            p = price(req.S, req.K, req.T, req.r, req.sigma, req.q, req.option_type.value)
            return PriceResponse(price=p, model="bsm", option_type=req.option_type.value)

        elif req.model in ("bopm_crr", "bopm_lr"):
            from models.bopm import price
            method = "crr" if req.model == "bopm_crr" else "lr"
            p = price(req.S, req.K, req.T, req.r, req.sigma, req.q,
                      req.option_type.value, req.american, method, req.N)
            return PriceResponse(price=p, model=req.model, option_type=req.option_type.value)

        elif req.model == "monte_carlo":
            from models.monte_carlo import price
            result = price(
                req.S, req.K, req.T, req.r, req.sigma, req.q,
                req.option_type.value,
                exotic=req.exotic.value,
                barrier=req.barrier,
                barrier_type=req.barrier_type,
                n_paths=req.n_paths,
                n_steps=req.n_steps,
            )
            return PriceResponse(
                price=result["price"],
                model="monte_carlo",
                option_type=req.option_type.value,
                std_error=result["std_error"],
                ci_95_low=result["ci_95"][0],
                ci_95_high=result["ci_95"][1],
            )

        elif req.model == "finite_difference":
            from models.finite_difference import price
            p = price(req.S, req.K, req.T, req.r, req.sigma, req.q,
                      req.option_type.value, req.american, req.fdm_method.value,
                      N_S=req.N, N_t=req.N * 3)
            return PriceResponse(price=p, model="finite_difference",
                                 option_type=req.option_type.value)

        elif req.model == "heston":
            from models.heston import price
            if any(v is None for v in [req.v0, req.kappa, req.theta, req.xi, req.rho]):
                raise HTTPException(400, "Heston requires v0, kappa, theta, xi, rho")
            p = price(req.S, req.K, req.T, req.r, req.q,
                      req.v0, req.kappa, req.theta, req.xi, req.rho,
                      req.option_type.value)
            return PriceResponse(price=p, model="heston", option_type=req.option_type.value)

        elif req.model == "jump_diffusion":
            from models.jump_diffusion import price
            p = price(req.S, req.K, req.T, req.r, req.sigma, req.q,
                      lam=req.lam or 1.0,
                      mu_j=req.mu_j or -0.1,
                      sigma_j=req.sigma_j or 0.15,
                      option_type=req.option_type.value)
            return PriceResponse(price=p, model="jump_diffusion",
                                 option_type=req.option_type.value)

        else:
            raise HTTPException(400, f"Unknown model: {req.model}")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Pricing error: {str(e)}")
