# Option Pricing Model

A comprehensive Python option pricing library implementing 6 pricing models, a full Greeks engine, volatility surface construction, and an interactive web dashboard.

## Models

| Model | Scope | Method |
|-------|-------|--------|
| **Black-Scholes-Merton** | European vanilla (call/put) | Closed-form analytical |
| **Binomial (CRR & Leisen-Reimer)** | European + American | Recombining tree |
| **Monte Carlo** | European + Exotics (Asian, Barrier, Lookback) | Numba JIT path simulation |
| **Finite Difference** | European + American | PDE solver (Explicit/Implicit/Crank-Nicolson) |
| **Heston Stochastic Volatility** | European (with vol smile/skew) | Fourier inversion |
| **Merton Jump Diffusion** | European (with fat tails) | Poisson-weighted BSM sum |

## Features

- **Greeks Engine** - 11 analytical Greeks (Delta, Gamma, Theta, Vega, Rho, Vanna, Volga, Charm, Speed, Color, Ultima) + numerical finite-difference Greeks for any model
- **Implied Volatility Solver** - Newton-Raphson with Brent's method fallback
- **Volatility Surface** - 2D spline interpolation from market data
- **SVI & SABR** - Parametric vol smile models with calibration
- **Vol Term Structure** - Cubic spline + Nelson-Siegel parameterisation
- **6 Historical Vol Estimators** - Close-to-Close, Parkinson, Garman-Klass, Yang-Zhang, EWMA, GARCH(1,1)
- **Market Data** - yfinance (spot, chains), FRED (risk-free rates), dividend yields
- **FastAPI Backend** - REST API with Pydantic v2 schemas
- **Streamlit Dashboard** - Interactive pricer, Greeks plots, payoff diagrams, 3D vol surface, model comparison

## Quick Start

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/option-pricing-model.git
cd option-pricing-model

# Install
pip install -e ".[all]"

# Run tests
pytest

# Start API
uvicorn api.main:app --reload --port 8000

# Start dashboard
streamlit run dashboard/app.py
```

## Project Structure

```
option-pricing-model/
├── models/
│   ├── bsm.py                 # Black-Scholes-Merton
│   ├── bopm.py                # Binomial (CRR & Leisen-Reimer)
│   ├── monte_carlo.py         # Monte Carlo + variance reduction
│   ├── finite_difference.py   # Explicit, Implicit, Crank-Nicolson
│   ├── heston.py              # Heston stochastic vol + calibration
│   ├── jump_diffusion.py      # Merton jump diffusion
│   └── sabr.py                # SABR model
├── greeks/
│   ├── analytical.py          # Closed-form BSM Greeks
│   └── numerical.py           # Finite-difference Greeks
├── volatility/
│   ├── implied_vol.py         # Newton-Raphson + Brent IV solver
│   ├── vol_surface.py         # 2D surface interpolation
│   ├── svi.py                 # SVI parameterisation
│   └── term_structure.py      # ATM vol term structure
├── data/
│   ├── market_data.py         # yfinance + FRED data fetchers
│   ├── vol_estimators.py      # 6 historical vol estimators
│   └── data_cache.py          # TTL price cache
├── exotics/
│   ├── asian.py               # Asian (average price) options
│   ├── barrier.py             # Barrier (knock-in/out) options
│   └── lookback.py            # Lookback (fixed strike) options
├── api/
│   ├── main.py                # FastAPI app
│   ├── schemas.py             # Pydantic v2 models
│   └── routes/
│       ├── price.py           # POST /price
│       ├── greeks.py          # POST /greeks
│       └── surface.py         # GET /vol-surface, POST /implied-vol
├── dashboard/
│   └── app.py                 # Streamlit dashboard
├── tests/
│   ├── test_bsm.py            # Put-call parity, IV round-trip, Hull examples
│   ├── test_greeks.py         # Analytical vs numerical, delta hedge P&L
│   ├── test_bopm.py           # BSM convergence, American options
│   ├── test_monte_carlo.py    # BSM convergence, barrier identity, exotics
│   ├── test_finite_difference.py  # Scheme convergence, American options
│   ├── test_heston.py         # BSM limit, calibration, smile generation
│   └── test_advanced.py       # Jump diffusion, SABR, SVI, term structure
├── pyproject.toml
├── requirements.txt
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/price` | Price an option with any model |
| POST | `/greeks` | Compute first-order Greeks |
| GET | `/vol-surface?ticker=SPY` | Build IV surface from market data |
| POST | `/implied-vol` | Solve for implied volatility |
| GET | `/health` | Health check |
| GET | `/models` | List available models |

## Validation Tests (183 tests)

| Test | What It Verifies |
|------|-----------------|
| Put-Call Parity | C - P = Se^(-qT) - Ke^(-rT) to machine precision |
| Intrinsic Value Bound | Price >= max(S-K, 0) for calls |
| BOPM -> BSM Convergence | As N -> infinity, BOPM converges to BSM |
| MC -> BSM Convergence | As paths -> infinity, MC converges to BSM |
| FDM -> BSM Convergence | All 3 schemes converge to BSM |
| Greeks Finite-Diff Check | Numerical Greeks match analytical within 1% |
| IV Round-Trip | BSM -> price -> IV solver recovers original sigma |
| Delta Hedge P&L | Delta-hedged portfolio P&L is near zero |
| Barrier Identity | Knock-In + Knock-Out = European |
| Heston BSM Limit | When xi -> 0, Heston collapses to BSM |
| Heston Calibration | Recovers parameters from synthetic data |

## Tech Stack

- **Python 3.11+** with NumPy, SciPy, Pandas
- **Numba** for JIT-compiled Monte Carlo paths
- **FastAPI** + Pydantic v2 for the REST API
- **Streamlit** + Plotly for the interactive dashboard
- **pytest** for testing

## License

MIT
