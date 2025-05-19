"""
Stock price ingestion via yfinance.

Fetches OHLCV data and computes daily returns, which we correlate against
daily sentiment to answer the question:
    "Does Reddit sentiment for ticker X predict X's next-day return?"
"""
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any

import pandas as pd
import yfinance as yf


logger = logging.getLogger(__name__)


def fetch_price_history(
    ticker: str,
    days: int = 90,
) -> pd.DataFrame:
    """
    Fetch daily OHLCV data for `ticker` over the last `days` days.

    Returns a DataFrame with columns:
        date, open, high, low, close, volume, daily_return
    where daily_return is the percent change from the previous close.
    """
    end = datetime.utcnow().date()
    start = end - timedelta(days=days + 5)  # buffer for weekends/holidays

    try:
        df = yf.download(
            ticker,
            start=start,
            end=end,
            progress=False,
            auto_adjust=False,
        )
    except Exception as e:
        logger.error(f"yfinance failed for {ticker}: {e}")
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    # yfinance returns a MultiIndex column when there's just one ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]
    df = df.rename(columns={"adj close": "adj_close"})

    df["daily_return"] = df["close"].pct_change()
    df["ticker"] = ticker
    df["date"] = pd.to_datetime(df["date"]).dt.date

    return df[["ticker", "date", "open", "high", "low",
               "close", "volume", "daily_return"]]


def fetch_prices_for_tickers(
    tickers: List[str],
    days: int = 90,
) -> List[Dict[str, Any]]:
    """Fetch prices for many tickers; returns a flat list of row dicts."""
    rows: List[Dict[str, Any]] = []
    for t in tickers:
        df = fetch_price_history(t, days=days)
        if df.empty:
            logger.warning(f"No price data for {t}")
            continue
        rows.extend(df.to_dict("records"))
        logger.info(f"Fetched {len(df)} price rows for {t}")
    return rows
