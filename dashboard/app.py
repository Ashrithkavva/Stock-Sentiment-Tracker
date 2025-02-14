"""
Streamlit dashboard for the stock sentiment data.

Two views:
  - Overview:       leaderboard, sentiment distribution, top tickers
  - Ticker deep-dive: sentiment-over-time overlaid with price

Run with:  streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.database import (
    fetch_sentiment_summary,
    fetch_daily_sentiment_for_ticker,
    fetch_price_history_db,
    get_top_tickers,
)
from src.analysis import compute_sentiment_price_correlation


st.set_page_config(
    page_title="Reddit Stock Sentiment",
    layout="wide",
)


# ─── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Reddit Stock Sentiment")
    view = st.radio("View", ["Overview", "Ticker Deep-Dive"])
    days = st.slider("Time window (days)", 1, 90, 14)
    min_mentions = st.number_input(
        "Minimum mentions", min_value=1, max_value=100, value=3
    )


@st.cache_data(ttl=300)
def load_summary(days: int) -> pd.DataFrame:
    return pd.DataFrame(fetch_sentiment_summary(days=days))


# ─── Overview view ─────────────────────────────────────────────────────────
if view == "Overview":
    st.header("Market Sentiment Overview")
    st.caption(
        f"Aggregated from r/wallstreetbets, r/stocks, and r/investing "
        f"over the last {days} days."
    )

    df = load_summary(days)
    if df.empty:
        st.warning("No data yet. Run the pipeline to ingest some posts:")
        st.code("python scripts/run_pipeline.py --sample-data", language="bash")
        st.stop()

    df = df[df["post_count"] >= min_mentions].copy()
    df["avg_sentiment"] = df["avg_sentiment"].astype(float)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tickers Tracked",  len(df))
    c2.metric("Total Mentions",   int(df["post_count"].sum()))
    c3.metric("Avg Sentiment",    f"{df['avg_sentiment'].mean():.3f}")
    c4.metric("Most Mentioned",   df.iloc[0]["ticker"] if len(df) else "-")

    left, right = st.columns(2)

    with left:
        st.subheader("Most Mentioned Tickers")
        top10 = df.head(10)
        fig = px.bar(
            top10, x="ticker", y="post_count",
            color="avg_sentiment",
            color_continuous_scale="RdYlGn",
            range_color=[-1, 1],
            labels={
                "post_count":    "Mentions",
                "avg_sentiment": "Avg sentiment",
                "ticker":        "Ticker",
            },
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Sentiment Distribution")
        dist = pd.DataFrame({
            "Sentiment": ["Positive", "Neutral", "Negative"],
            "Count": [
                int(df["positive_count"].sum()),
                int(df["neutral_count"].sum()),
                int(df["negative_count"].sum()),
            ],
        })
        fig = px.pie(
            dist, values="Count", names="Sentiment",
            color="Sentiment",
            color_discrete_map={
                "Positive": "#22c55e",
                "Neutral":  "#94a3b8",
                "Negative": "#ef4444",
            },
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detailed Breakdown")
    display = df.copy()
    display["avg_sentiment"] = display["avg_sentiment"].round(3)
    st.dataframe(display, use_container_width=True)


# ─── Ticker deep-dive view ─────────────────────────────────────────────────
else:
    st.header("Ticker Deep-Dive")

    top_tickers = get_top_tickers(days=90, limit=30)
    if not top_tickers:
        st.warning("No ticker data yet. Run the pipeline first.")
        st.stop()

    ticker = st.selectbox("Choose a ticker", top_tickers)

    sentiment_df = pd.DataFrame(
        fetch_daily_sentiment_for_ticker(ticker, days=days)
    )
    price_df = pd.DataFrame(fetch_price_history_db(ticker, days=days))

    if sentiment_df.empty:
        st.warning(f"No sentiment data for {ticker} yet.")
        st.stop()

    sentiment_df["date"] = pd.to_datetime(sentiment_df["date"])
    if not price_df.empty:
        price_df["date"] = pd.to_datetime(price_df["date"])

    # Combined chart: sentiment (bar) + price (line) on dual y-axes
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=sentiment_df["date"],
            y=sentiment_df["avg_sentiment"],
            name="Avg sentiment",
            marker_color=[
                "#22c55e" if v > 0 else "#ef4444"
                for v in sentiment_df["avg_sentiment"]
            ],
            opacity=0.7,
        ),
        secondary_y=False,
    )

    if not price_df.empty:
        fig.add_trace(
            go.Scatter(
                x=price_df["date"],
                y=price_df["close"],
                name=f"{ticker} close",
                line=dict(color="#3b82f6", width=2),
            ),
            secondary_y=True,
        )

    fig.update_yaxes(title_text="Avg sentiment (-1 to 1)", secondary_y=False)
    fig.update_yaxes(title_text="Price ($)", secondary_y=True)
    fig.update_layout(
        title=f"{ticker}: sentiment vs price over {days} days",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Correlation metric
    st.subheader("Predictive Correlation")
    st.caption(
        "Pearson correlation between day-t sentiment and (t+1)-day price return."
    )

    result = compute_sentiment_price_correlation(ticker, days=days, lag=1)
    if result["correlation"] is None:
        st.info(f"Not enough data ({result['n_obs']} paired observations).")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Correlation", f"{result['correlation']:.4f}")
        c2.metric("Sample size", result["n_obs"])
        c3.metric("Lag (days)", result["lag_days"])

        if abs(result["correlation"]) < 0.1:
            st.info("Weak relationship - sentiment doesn't reliably lead price for this ticker.")
        elif abs(result["correlation"]) < 0.3:
            st.info("Modest relationship. Could be noise; needs more data to confirm.")
        else:
            st.success("Notable relationship between sentiment and next-day returns.")
