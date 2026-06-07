"""
FastAPI application for the Option Pricing Model.

Run with:
    uvicorn api.main:app --reload --port 8000

Endpoints:
    POST /price          — Price an option (all models)
    POST /greeks         — Compute Greeks
    GET  /vol-surface    — Build vol surface from market data
    POST /implied-vol    — Solve for implied volatility
    GET  /health         — Health check
    GET  /docs           — Interactive API docs (Swagger UI)
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import price, greeks, surface

app = FastAPI(
    title="Option Pricing Model API",
    description=(
        "Comprehensive option pricing API supporting BSM, Binomial (CRR/LR), "
        "Monte Carlo, Finite Difference, Heston, and Jump Diffusion models. "
        "Includes Greeks computation, implied volatility solver, and "
        "volatility surface construction."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow dashboard and local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(price.router, tags=["Pricing"])
app.include_router(greeks.router, tags=["Greeks"])
app.include_router(surface.router, tags=["Volatility"])


@app.get("/health", tags=["System"])
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models": [
            "bsm", "bopm_crr", "bopm_lr", "monte_carlo",
            "finite_difference", "heston", "jump_diffusion",
        ],
        "version": "0.1.0",
    }


@app.get("/models", tags=["System"])
def list_models():
    """List all available pricing models and their capabilities."""
    return {
        "models": {
            "bsm": {
                "name": "Black-Scholes-Merton",
                "scope": "European vanilla (call/put)",
                "method": "Closed-form analytical",
            },
            "bopm_crr": {
                "name": "Binomial (Cox-Ross-Rubinstein)",
                "scope": "European + American",
                "method": "Recombining tree",
            },
            "bopm_lr": {
                "name": "Binomial (Leisen-Reimer)",
                "scope": "European + American",
                "method": "Recombining tree (faster convergence)",
            },
            "monte_carlo": {
                "name": "Monte Carlo Simulation",
                "scope": "European + Exotics (Asian, Barrier, Lookback)",
                "method": "Numba JIT-compiled path simulation",
            },
            "finite_difference": {
                "name": "Finite Difference Methods",
                "scope": "European + American",
                "method": "PDE solver (Explicit/Implicit/Crank-Nicolson)",
            },
            "heston": {
                "name": "Heston Stochastic Volatility",
                "scope": "European (with vol smile/skew)",
                "method": "Fourier inversion (characteristic function)",
            },
            "jump_diffusion": {
                "name": "Merton Jump Diffusion",
                "scope": "European (with fat tails)",
                "method": "Poisson-weighted BSM sum",
            },
        }
    }
