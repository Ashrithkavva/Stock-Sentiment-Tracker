"""
End-to-end ETL pipeline.

Functions in this module are the units of work that the Airflow DAG
schedules. They can also be run directly via scripts/run_pipeline.py for
local testing without Airflow.
"""
import logging
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd

from src.config import config
from src.database import (
    initialize_database,
    insert_posts,
    insert_sentiment,
    insert_ticker_mentions,
    get_unanalyzed_posts,
)
from src.sentiment_model import SentimentClassifier
from src.ticker_extractor import extract_tickers
from src.vader_analyzer import analyze_vader


logger = logging.getLogger(__name__)


def ingest_from_reddit() -> int:
    """Fetch posts from configured subreddits and store in DB."""
    from src.reddit_client import fetch_subreddit_posts  # lazy import

    all_posts: List[Dict[str, Any]] = []
    for subreddit in config.subreddits:
        try:
            posts = list(fetch_subreddit_posts(subreddit, limit=config.post_limit))
            logger.info(f"Fetched {len(posts)} posts from r/{subreddit}")
            all_posts.extend(posts)
        except Exception as e:
            logger.error(f"Failed to fetch r/{subreddit}: {e}")

    inserted = insert_posts(all_posts)
    logger.info(f"Inserted {inserted} new posts total")
    return inserted


def ingest_from_csv(csv_path: str) -> int:
    """Load posts from CSV (useful for testing without Reddit API)."""
    df = pd.read_csv(csv_path)
    df["created_utc"] = pd.to_datetime(df["created_utc"])
    posts = df.to_dict("records")
    inserted = insert_posts(posts)
    logger.info(f"Inserted {inserted} new posts from {csv_path}")
    return inserted


def analyze_pending_posts(batch_size: int = 500) -> int:
    """Run sentiment analysis + ticker extraction on unanalyzed posts."""
    posts = get_unanalyzed_posts(limit=batch_size)
    if not posts:
        logger.info("No posts pending analysis")
        return 0

    logger.info(f"Analyzing {len(posts)} posts")

    ml_classifier = SentimentClassifier()

    sentiment_records: List[Dict[str, Any]] = []
    ticker_records:    List[Dict[str, Any]] = []

    for post in posts:
        combined = f"{post['title']} {post['body'] or ''}".strip()

        vader_score, vader_label = analyze_vader(combined)
        ml_score, ml_label       = ml_classifier.predict(combined)

        sentiment_records.append({
            "post_id":        post["post_id"],
            "vader_compound": vader_score,
            "vader_label":    vader_label,
            "ml_score":       ml_score,
            "ml_label":       ml_label,
        })

        for ticker, count in extract_tickers(combined).items():
            ticker_records.append({
                "post_id":       post["post_id"],
                "ticker":        ticker,
                "mention_count": count,
            })

    insert_sentiment(sentiment_records)
    insert_ticker_mentions(ticker_records)

    logger.info(
        f"Analyzed {len(sentiment_records)} posts, "
        f"recorded {len(ticker_records)} ticker mentions"
    )
    return len(sentiment_records)


def run_full_pipeline(use_sample_data: bool = False) -> None:
    """Run the complete pipeline end-to-end (init -> ingest -> analyze)."""
    logger.info("Starting pipeline")
    initialize_database()

    if use_sample_data:
        sample = Path(__file__).resolve().parent.parent / "data" / "sample_reddit_posts.csv"
        ingest_from_csv(str(sample))
    else:
        ingest_from_reddit()

    analyze_pending_posts()
    logger.info("Pipeline complete")


def ingest_prices_for_top_tickers(days: int = 90, top_n: int = 20) -> int:
    """
    Fetch price history for the most-mentioned tickers and load into DB.
    Runs after sentiment analysis so we know which tickers to fetch.
    """
    from src.database import get_top_tickers, initialize_price_table, insert_prices
    from src.price_data import fetch_prices_for_tickers

    initialize_price_table()

    tickers = get_top_tickers(days=days, limit=top_n)
    if not tickers:
        logger.info("No tickers found yet; skipping price ingestion")
        return 0

    logger.info(f"Fetching prices for: {tickers}")
    rows = fetch_prices_for_tickers(tickers, days=days)
    return insert_prices(rows)
