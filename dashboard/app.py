"""
Streamlit Dashboard for the Option Pricing Model.

Run with:
    streamlit run dashboard/app.py

Features:
    1. Option Pricer — price with any model, compare results
    2. Greeks Visualiser — interactive Greeks plots across spot/vol/time
    3. Payoff Diagrams — call/put payoff at expiry + current value
    4. Volatility Surface — 3D interactive IV surface
    5. Model Comparison — side-by-side model prices
"""

from __future__ import annotations

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from models.bsm import call_price, put_price
from models.bopm import crr_price, lr_price
from models.monte_carlo import mc_european
from models.finite_difference import crank_nicolson
from models.heston import call_price as heston_call, put_price as heston_put
from models.jump_diffusion import call_price as jd_call, put_price as jd_put
from greeks.analytical import delta, gamma, theta, vega, rho, all_greeks
from volatility.implied_vol import implied_vol


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Option Pricing Model",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Option Pricing Model")
st.markdown("*Comprehensive option pricing — BSM, Binomial, Monte Carlo, FDM, Heston, Jump Diffusion*")

# ---------------------------------------------------------------------------
# Sidebar — common inputs
# ---------------------------------------------------------------------------

st.sidebar.header("Option Parameters")

S = st.sidebar.number_input("Spot Price (S)", value=100.0, min_value=0.01, step=1.0)
K = st.sidebar.number_input("Strike Price (K)", value=100.0, min_value=0.01, step=1.0)
T = st.sidebar.number_input("Time to Expiry (years)", value=1.0, min_value=0.01, step=0.25)
r = st.sidebar.number_input("Risk-Free Rate", value=0.05, step=0.01, format="%.4f")
sigma = st.sidebar.number_input("Volatility (sigma)", value=0.20, min_value=0.01, step=0.01, format="%.4f")
q = st.sidebar.number_input("Dividend Yield", value=0.0, min_value=0.0, step=0.005, format="%.4f")
option_type = st.sidebar.selectbox("Option Type", ["call", "put"])

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Option Pricer", "Greeks", "Payoff Diagram",
    "Vol Surface", "Model Comparison",
])

# ===================================================================
# TAB 1: OPTION PRICER
# ===================================================================

with tab1:
    st.header("Option Pricer")

    model = st.selectbox("Pricing Model", [
        "Black-Scholes-Merton",
        "Binomial (CRR)",
        "Binomial (Leisen-Reimer)",
        "Monte Carlo",
        "Crank-Nicolson FDM",
        "Heston",
        "Jump Diffusion",
    ])

    col1, col2 = st.columns(2)

    with col1:
        if model in ["Binomial (CRR)", "Binomial (Leisen-Reimer)", "Crank-Nicolson FDM"]:
            american = st.checkbox("American Exercise", value=False)
        else:
            american = False

        if model == "Monte Carlo":
            n_paths = st.number_input("Number of Paths", value=100_000, step=10_000)
        else:
            n_paths = 100_000

    with col2:
        if model == "Heston":
            v0 = st.number_input("Initial Variance (v0)", value=0.04, step=0.01, format="%.4f")
            kappa = st.number_input("Mean Reversion (kappa)", value=2.0, step=0.1)
            theta_h = st.number_input("Long-run Variance (theta)", value=0.04, step=0.01, format="%.4f")
            xi = st.number_input("Vol of Vol (xi)", value=0.5, step=0.1)
            rho_h = st.number_input("Correlation (rho)", value=-0.7, step=0.1, min_value=-0.99, max_value=0.99)

        if model == "Jump Diffusion":
            lam = st.number_input("Jump Intensity (lambda)", value=1.0, step=0.1)
            mu_j = st.number_input("Mean Jump Size (mu_j)", value=-0.10, step=0.01, format="%.4f")
            sigma_j = st.number_input("Jump Vol (sigma_j)", value=0.15, step=0.01, format="%.4f")

    if st.button("Calculate Price", type="primary"):
        try:
            pricer = call_price if option_type == "call" else put_price

            if model == "Black-Scholes-Merton":
                result_price = pricer(S, K, T, r, sigma, q)
                st.metric("Option Price", f"${result_price:.4f}")

            elif model == "Binomial (CRR)":
                result_price = crr_price(S, K, T, r, sigma, q, option_type, american, N=500)
                st.metric("Option Price", f"${result_price:.4f}")

            elif model == "Binomial (Leisen-Reimer)":
                result_price = lr_price(S, K, T, r, sigma, q, option_type, american, N=201)
                st.metric("Option Price", f"${result_price:.4f}")

            elif model == "Monte Carlo":
                result = mc_european(S, K, T, r, sigma, q, option_type, n_paths=n_paths, seed=42)
                c1, c2, c3 = st.columns(3)
                c1.metric("Price", f"${result['price']:.4f}")
                c2.metric("Std Error", f"${result['std_error']:.4f}")
                c3.metric("95% CI", f"[{result['ci_95'][0]:.2f}, {result['ci_95'][1]:.2f}]")

            elif model == "Crank-Nicolson FDM":
                result_price = crank_nicolson(S, K, T, r, sigma, q, option_type, american, N_S=300, N_t=600)
                st.metric("Option Price", f"${result_price:.4f}")

            elif model == "Heston":
                h_pricer = heston_call if option_type == "call" else heston_put
                result_price = h_pricer(S, K, T, r, q, v0, kappa, theta_h, xi, rho_h)
                st.metric("Option Price", f"${result_price:.4f}")

            elif model == "Jump Diffusion":
                jd_pricer = jd_call if option_type == "call" else jd_put
                result_price = jd_pricer(S, K, T, r, sigma, q, lam, mu_j, sigma_j)
                st.metric("Option Price", f"${result_price:.4f}")

            # Show Greeks for the current parameters
            st.subheader("Greeks (BSM Analytical)")
            g = all_greeks(S, K, T, r, sigma, q, option_type)
            gcols = st.columns(5)
            for i, (name, val) in enumerate(g.items()):
                gcols[i].metric(name.capitalize(), f"{val:.6f}")

        except Exception as e:
            st.error(f"Error: {e}")


# ===================================================================
# TAB 2: GREEKS VISUALISER
# ===================================================================

with tab2:
    st.header("Greeks Visualiser")

    greek_choice = st.selectbox("Select Greek", ["Delta", "Gamma", "Theta", "Vega", "Rho"])
    x_axis = st.selectbox("X-Axis", ["Spot Price", "Volatility", "Time to Expiry"])

    greek_fn = {"Delta": delta, "Gamma": gamma, "Theta": theta, "Vega": vega, "Rho": rho}[greek_choice]

    if x_axis == "Spot Price":
        x_vals = np.linspace(S * 0.5, S * 1.5, 100)
        y_vals = [greek_fn(s, K, T, r, sigma, q, option_type=option_type) for s in x_vals]
        x_label = "Spot Price ($)"
    elif x_axis == "Volatility":
        x_vals = np.linspace(0.05, 0.80, 100)
        y_vals = [greek_fn(S, K, T, r, sig, q, option_type=option_type) for sig in x_vals]
        x_label = "Volatility"
    else:
        x_vals = np.linspace(0.01, T * 2, 100)
        y_vals = [greek_fn(S, K, t, r, sigma, q, option_type=option_type) for t in x_vals]
        x_label = "Time to Expiry (years)"

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode="lines",
                             name=greek_choice, line=dict(width=3, color="#1f77b4")))
    fig.update_layout(
        title=f"{greek_choice} vs {x_axis}",
        xaxis_title=x_label,
        yaxis_title=greek_choice,
        template="plotly_white",
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)


# ===================================================================
# TAB 3: PAYOFF DIAGRAM
# ===================================================================

with tab3:
    st.header("Payoff Diagram")

    spot_range = np.linspace(K * 0.5, K * 1.5, 200)

    # Payoff at expiry
    if option_type == "call":
        intrinsic = np.maximum(spot_range - K, 0)
    else:
        intrinsic = np.maximum(K - spot_range, 0)

    # Current option value across spot prices
    pricer_fn = call_price if option_type == "call" else put_price
    current_value = np.array([pricer_fn(s, K, T, r, sigma, q) for s in spot_range])

    # Cost of the option (at current S)
    premium = pricer_fn(S, K, T, r, sigma, q)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=spot_range, y=intrinsic - premium, mode="lines",
                             name="P&L at Expiry", line=dict(width=2, color="#d62728")))
    fig.add_trace(go.Scatter(x=spot_range, y=current_value - premium, mode="lines",
                             name="Current Value - Premium", line=dict(width=2, color="#1f77b4")))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.add_vline(x=K, line_dash="dash", line_color="gray", annotation_text="Strike")
    fig.update_layout(
        title=f"{option_type.capitalize()} Option Payoff (Premium: ${premium:.2f})",
        xaxis_title="Spot Price at Expiry ($)",
        yaxis_title="Profit / Loss ($)",
        template="plotly_white",
        height=500,
    )
    st.plotly_chart(fig, use_container_width=True)


# ===================================================================
# TAB 4: VOLATILITY SURFACE
# ===================================================================

with tab4:
    st.header("Implied Volatility Surface")
    st.markdown("Generates a synthetic vol surface based on current parameters with vol smile/skew.")

    # Generate a synthetic surface using jump diffusion implied vols
    moneyness_range = np.linspace(0.80, 1.20, 30)
    expiry_range = np.linspace(0.1, 2.0, 20)

    iv_grid = np.zeros((len(moneyness_range), len(expiry_range)))

    for i, m in enumerate(moneyness_range):
        for j, t in enumerate(expiry_range):
            strike = m * S
            # Create a skewed smile using sigma adjustment
            skew = 0.15 * (1 - m) + 0.02 * (1 - m) ** 2
            term_adj = -0.02 * np.log(t)  # term structure effect
            iv_grid[i, j] = max(sigma + skew + term_adj, 0.05)

    M, E = np.meshgrid(moneyness_range, expiry_range, indexing="ij")

    fig = go.Figure(data=[go.Surface(
        x=moneyness_range,
        y=expiry_range,
        z=iv_grid,
        colorscale="Viridis",
        colorbar=dict(title="IV"),
    )])
    fig.update_layout(
        title="Implied Volatility Surface",
        scene=dict(
            xaxis_title="Moneyness (K/S)",
            yaxis_title="Expiry (years)",
            zaxis_title="Implied Volatility",
        ),
        height=600,
    )
    st.plotly_chart(fig, use_container_width=True)


# ===================================================================
# TAB 5: MODEL COMPARISON
# ===================================================================

with tab5:
    st.header("Model Comparison")
    st.markdown("Compare prices across all models for the same option.")

    if st.button("Run All Models", type="primary"):
        results = {}

        pricer_fn = call_price if option_type == "call" else put_price

        # BSM
        results["BSM"] = pricer_fn(S, K, T, r, sigma, q)

        # BOPM CRR
        results["BOPM (CRR, N=500)"] = crr_price(S, K, T, r, sigma, q, option_type, N=500)

        # BOPM LR
        results["BOPM (LR, N=201)"] = lr_price(S, K, T, r, sigma, q, option_type, N=201)

        # Monte Carlo
        mc_result = mc_european(S, K, T, r, sigma, q, option_type, n_paths=200_000, seed=42)
        results["Monte Carlo (200K)"] = mc_result["price"]

        # Crank-Nicolson
        results["Crank-Nicolson FDM"] = crank_nicolson(S, K, T, r, sigma, q, option_type, N_S=300, N_t=600)

        # Jump Diffusion (default params)
        jd_fn = jd_call if option_type == "call" else jd_put
        results["Jump Diffusion"] = jd_fn(S, K, T, r, sigma, q, lam=1.0, mu_j=-0.1, sigma_j=0.15)

        # Display
        bsm_price = results["BSM"]
        st.subheader("Results")

        for model_name, price_val in results.items():
            diff = price_val - bsm_price
            col1, col2, col3 = st.columns([3, 2, 2])
            col1.write(f"**{model_name}**")
            col2.metric("Price", f"${price_val:.4f}")
            col3.metric("vs BSM", f"${diff:+.4f}")

        # Bar chart
        fig = go.Figure(data=[go.Bar(
            x=list(results.keys()),
            y=list(results.values()),
            marker_color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"],
        )])
        fig.add_hline(y=bsm_price, line_dash="dash", line_color="red",
                      annotation_text=f"BSM: ${bsm_price:.4f}")
        fig.update_layout(
            title="Price Comparison Across Models",
            yaxis_title="Option Price ($)",
            template="plotly_white",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)
