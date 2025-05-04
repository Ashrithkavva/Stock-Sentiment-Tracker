"""
Sentiment vs price-return correlation analysis.

The core research question this module answers:
    Does Reddit sentiment on day t predict next-day return for ticker X?

We compute Pearson correlation between (avg sentiment on day t) and
(daily_return on day t+1) for each ticker, over a rolling window.
"""
import logging
from typing import List, Dict, Any

import pandas as pd

from src.database import (
    fetch_daily_sentiment_for_ticker,
    fetch_price_history_db,
)


logger = logging.getLogger(__name__)


def compute_sentiment_price_correlation(
    ticker: str,
    days: int = 60,
    lag: int = 1,
) -> Dict[str, Any]:
    """
    Correlate `ticker`'s daily sentiment with its `lag`-day-forward return.

    Returns a dict with the correlation coefficient, sample size, and the
    joined dataframe (as records) so callers can plot it.
    """
    sentiment = pd.DataFrame(fetch_daily_sentiment_for_ticker(ticker, days=days))
    prices = pd.DataFrame(fetch_price_history_db(ticker, days=days))

    if sentiment.empty or prices.empty:
        return {
            "ticker": ticker,
            "n_obs": 0,
            "correlation": None,
            "data": [],
            "note": "insufficient data",
        }

    sentiment["date"] = pd.to_datetime(sentiment["date"])
    prices["date"] = pd.to_datetime(prices["date"])

    # Shift returns backward by `lag` so today's sentiment lines up with
    # the return `lag` days later.
    prices = prices.sort_values("date").copy()
    prices["forward_return"] = prices["daily_return"].shift(-lag)

    merged = sentiment.merge(prices, on="date", how="inner")
    merged = merged.dropna(subset=["avg_sentiment", "forward_return"])

    if len(merged) < 5:
        return {
            "ticker": ticker,
            "n_obs": len(merged),
            "correlation": None,
            "data": merged.to_dict("records"),
            "note": "need >= 5 paired observations",
        }

    corr = merged["avg_sentiment"].corr(merged["forward_return"])

    return {
        "ticker": ticker,
        "n_obs": int(len(merged)),
        "correlation": round(float(corr), 4),
        "lag_days": lag,
        "data": merged.to_dict("records"),
    }


def compute_correlations_for_tickers(
    tickers: List[str],
    days: int = 60,
    lag: int = 1,
) -> List[Dict[str, Any]]:
    """Compute correlation for each ticker. Skips ones with too little data."""
    results = []
    for t in tickers:
        result = compute_sentiment_price_correlation(t, days=days, lag=lag)
        if result.get("correlation") is not None:
            results.append({
                "ticker":      result["ticker"],
                "n_obs":       result["n_obs"],
                "correlation": result["correlation"],
                "lag_days":    result["lag_days"],
            })
    # Strongest absolute correlation first
    results.sort(key=lambda r: abs(r["correlation"]), reverse=True)
    return results
