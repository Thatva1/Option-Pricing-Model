"""
Historical Volatility Estimators.

Implements multiple estimators for comparison (spec §8):
    1. Close-to-Close (standard)
    2. Parkinson (High-Low range)
    3. Garman-Klass (OHLC)
    4. Yang-Zhang (overnight gap + intraday)
    5. EWMA (Exponentially Weighted, RiskMetrics λ=0.94)
    6. GARCH(1,1) — via arch library

All estimators return annualised volatility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def close_to_close(prices: pd.Series, window: int = 252) -> float:
    """
    Standard close-to-close historical volatility.

    Formula: std(ln(Ct/Ct-1)) × √252

    Parameters
    ----------
    prices : pd.Series
        Series of closing prices.
    window : int
        Lookback window in trading days.

    Returns
    -------
    float
        Annualised volatility.
    """
    log_returns = np.log(prices / prices.shift(1)).dropna()
    if len(log_returns) < 2:
        raise ValueError("Need at least 2 prices to compute volatility")
    return float(log_returns.tail(window).std() * np.sqrt(252))


def parkinson(high: pd.Series, low: pd.Series, window: int = 252) -> float:
    """
    Parkinson volatility estimator (uses High-Low range).

    More efficient than close-to-close as it uses intraday range.

    Parameters
    ----------
    high, low : pd.Series
        Series of daily high and low prices.
    window : int
        Lookback window.

    Returns
    -------
    float
        Annualised volatility.
    """
    log_hl = np.log(high / low) ** 2
    n = min(len(log_hl), window)
    return float(np.sqrt(log_hl.tail(n).mean() / (4 * np.log(2)) * 252))


def garman_klass(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 252,
) -> float:
    """
    Garman-Klass volatility estimator (uses OHLC).

    Best for continuous trading (no overnight gaps).

    Parameters
    ----------
    open_, high, low, close : pd.Series
        OHLC price series.
    window : int
        Lookback window.

    Returns
    -------
    float
        Annualised volatility.
    """
    log_hl = np.log(high / low) ** 2
    log_co = np.log(close / open_) ** 2

    n = min(len(log_hl), window)
    gk = 0.5 * log_hl.tail(n) - (2 * np.log(2) - 1) * log_co.tail(n)
    return float(np.sqrt(gk.mean() * 252))


def yang_zhang(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 252,
) -> float:
    """
    Yang-Zhang volatility estimator.

    Most efficient overall — accounts for overnight gaps + intraday.

    Parameters
    ----------
    open_, high, low, close : pd.Series
        OHLC price series.
    window : int
        Lookback window.

    Returns
    -------
    float
        Annualised volatility.
    """
    n = min(len(close) - 1, window)

    log_oc = np.log(open_ / close.shift(1)).dropna().tail(n)  # overnight
    log_co = np.log(close / open_).tail(n)  # close-open
    log_ho = np.log(high / open_).tail(n)
    log_lo = np.log(low / open_).tail(n)
    log_hc = np.log(high / close).tail(n)
    log_lc = np.log(low / close).tail(n)

    # Rogers-Satchell
    rs = (log_ho * log_hc + log_lo * log_lc).mean()

    # Overnight variance
    overnight_var = log_oc.var()

    # Open-close variance
    oc_var = log_co.var()

    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    yz_var = overnight_var + k * oc_var + (1 - k) * rs

    return float(np.sqrt(max(yz_var, 0) * 252))


def ewma(prices: pd.Series, lam: float = 0.94, window: int = 252) -> float:
    """
    Exponentially Weighted Moving Average volatility (RiskMetrics).

    Parameters
    ----------
    prices : pd.Series
        Closing prices.
    lam : float
        Decay factor (default 0.94 per RiskMetrics).
    window : int
        Lookback window.

    Returns
    -------
    float
        Annualised volatility.
    """
    log_returns = np.log(prices / prices.shift(1)).dropna().tail(window)

    var = log_returns.iloc[0] ** 2
    for ret in log_returns.iloc[1:]:
        var = lam * var + (1 - lam) * ret**2

    return float(np.sqrt(var * 252))


def garch_vol(prices: pd.Series, window: int = 252) -> float:
    """
    GARCH(1,1) conditional volatility.

    Uses the `arch` library. Returns the latest conditional volatility forecast.

    Parameters
    ----------
    prices : pd.Series
        Closing prices.
    window : int
        Lookback window for fitting.

    Returns
    -------
    float
        Annualised volatility.
    """
    try:
        from arch import arch_model
    except ImportError:
        raise ImportError("Install the 'arch' library: pip install arch")

    log_returns = np.log(prices / prices.shift(1)).dropna().tail(window) * 100  # scale for GARCH

    model = arch_model(log_returns, vol="Garch", p=1, q=1, dist="normal")
    result = model.fit(disp="off")

    # Latest conditional variance (daily, in % terms)
    latest_var = result.conditional_volatility.iloc[-1] ** 2
    return float(np.sqrt(latest_var * 252) / 100)  # annualise and un-scale
