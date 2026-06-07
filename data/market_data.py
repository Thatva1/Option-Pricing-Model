"""
Market Data Fetcher.

Retrieves spot prices, option chains, risk-free rates, and historical data
from free sources (yfinance, FRED via pandas-datareader).

Usage:
    from data.market_data import get_spot, get_option_chain, get_risk_free_rate
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd


def get_spot(ticker: str) -> float:
    """
    Fetch the current spot price for a ticker.

    Parameters
    ----------
    ticker : str
        Stock/ETF ticker symbol (e.g. 'AAPL', 'SPY').

    Returns
    -------
    float
        Latest available price.
    """
    import yfinance as yf

    stock = yf.Ticker(ticker)
    hist = stock.history(period="1d")
    if hist.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'")
    return float(hist["Close"].iloc[-1])


def get_historical(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Fetch historical OHLCV data.

    Parameters
    ----------
    ticker : str
        Ticker symbol.
    period : str
        Lookback period ('1mo', '3mo', '6mo', '1y', '2y', '5y', 'max').
    interval : str
        Data interval ('1d', '1wk', '1mo').

    Returns
    -------
    pd.DataFrame
        DataFrame with Date index, OHLCV columns.
    """
    import yfinance as yf

    stock = yf.Ticker(ticker)
    hist = stock.history(period=period, interval=interval)
    if hist.empty:
        raise ValueError(f"No historical data for '{ticker}'")
    return hist


def get_option_chain(
    ticker: str,
    expiry: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch the option chain (calls and puts) for a ticker.

    Parameters
    ----------
    ticker : str
        Ticker symbol.
    expiry : str or None
        Expiration date as 'YYYY-MM-DD'. If None, uses the nearest expiry.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (calls_df, puts_df) with columns: strike, lastPrice, bid, ask,
        volume, openInterest, impliedVolatility, etc.
    """
    import yfinance as yf

    stock = yf.Ticker(ticker)
    expirations = stock.options

    if not expirations:
        raise ValueError(f"No options data available for '{ticker}'")

    if expiry is None:
        expiry = expirations[0]
    elif expiry not in expirations:
        raise ValueError(
            f"Expiry '{expiry}' not available. Choose from: {expirations[:5]}..."
        )

    chain = stock.option_chain(expiry)
    return chain.calls, chain.puts


def get_expirations(ticker: str) -> list[str]:
    """Return all available option expiration dates for a ticker."""
    import yfinance as yf

    stock = yf.Ticker(ticker)
    return list(stock.options)


def get_risk_free_rate(maturity: str = "3m") -> float:
    """
    Fetch the current risk-free rate from FRED (US Treasury / SOFR).

    Parameters
    ----------
    maturity : str
        Desired maturity: '1m', '3m', '6m', '1y', '2y', '5y', '10y'.

    Returns
    -------
    float
        Annualised risk-free rate as a decimal (e.g. 0.0525 for 5.25%).
    """
    import pandas_datareader.data as web

    # FRED series IDs for Treasury constant-maturity rates
    series_map = {
        "1m": "DGS1MO",
        "3m": "DGS3MO",
        "6m": "DGS6MO",
        "1y": "DGS1",
        "2y": "DGS2",
        "5y": "DGS5",
        "10y": "DGS10",
    }

    series_id = series_map.get(maturity.lower())
    if series_id is None:
        raise ValueError(f"Unknown maturity '{maturity}'. Choose from {list(series_map.keys())}")

    end = datetime.today()
    start = pd.Timestamp(end) - pd.Timedelta(days=30)

    df = web.DataReader(series_id, "fred", start, end)
    rate = df.dropna().iloc[-1, 0]
    return float(rate) / 100  # convert from percentage to decimal


def get_dividend_yield(ticker: str) -> float:
    """
    Fetch the trailing dividend yield for a ticker.

    Returns
    -------
    float
        Dividend yield as a decimal (e.g. 0.015 for 1.5%).
        Returns 0.0 if no dividend data is available.
    """
    import yfinance as yf

    stock = yf.Ticker(ticker)
    info = stock.info
    return float(info.get("dividendYield", 0.0) or 0.0)
