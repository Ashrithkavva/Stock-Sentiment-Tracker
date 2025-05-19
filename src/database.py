"""
PostgreSQL data access layer.

Schema:
    reddit_posts        - raw post metadata from Reddit
    sentiment_analysis  - per-post VADER + ML sentiment scores
    ticker_mentions     - ticker symbols extracted from each post
"""
import logging
from contextlib import contextmanager
from typing import Iterator, List, Dict, Any

import psycopg2
from psycopg2.extras import execute_values, RealDictCursor

from src.config import config

logger = logging.getLogger(__name__)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS reddit_posts (
    post_id       VARCHAR(50) PRIMARY KEY,
    subreddit     VARCHAR(100) NOT NULL,
    title         TEXT NOT NULL,
    body          TEXT,
    author        VARCHAR(100),
    score         INTEGER DEFAULT 0,
    num_comments  INTEGER DEFAULT 0,
    created_utc   TIMESTAMP NOT NULL,
    url           TEXT,
    ingested_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS sentiment_analysis (
    id              SERIAL PRIMARY KEY,
    post_id         VARCHAR(50) REFERENCES reddit_posts(post_id) ON DELETE CASCADE,
    vader_compound  FLOAT NOT NULL,
    vader_label     VARCHAR(20) NOT NULL,
    ml_score        FLOAT,
    ml_label        VARCHAR(20),
    analyzed_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(post_id)
);

CREATE TABLE IF NOT EXISTS ticker_mentions (
    id             SERIAL PRIMARY KEY,
    post_id        VARCHAR(50) REFERENCES reddit_posts(post_id) ON DELETE CASCADE,
    ticker         VARCHAR(10) NOT NULL,
    mention_count  INTEGER DEFAULT 1,
    created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_posts_created    ON reddit_posts(created_utc);
CREATE INDEX IF NOT EXISTS idx_posts_subreddit  ON reddit_posts(subreddit);
CREATE INDEX IF NOT EXISTS idx_sentiment_post   ON sentiment_analysis(post_id);
CREATE INDEX IF NOT EXISTS idx_ticker           ON ticker_mentions(ticker);
CREATE INDEX IF NOT EXISTS idx_ticker_post      ON ticker_mentions(post_id);
"""


@contextmanager
def get_connection() -> Iterator[psycopg2.extensions.connection]:
    """Yield a connection that auto-commits on success and rolls back on error."""
    conn = psycopg2.connect(
        host=config.postgres_host,
        port=config.postgres_port,
        database=config.postgres_db,
        user=config.postgres_user,
        password=config.postgres_password,
    )
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_database() -> None:
    """Create tables and indexes if they don't exist. Idempotent."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
    logger.info("Database schema initialized")


def insert_posts(posts: List[Dict[str, Any]]) -> int:
    """Bulk-insert posts, skipping duplicates by post_id. Returns insert count."""
    if not posts:
        return 0

    rows = [
        (
            p["post_id"],
            p["subreddit"],
            p["title"],
            p.get("body", ""),
            p.get("author", "[deleted]"),
            p.get("score", 0),
            p.get("num_comments", 0),
            p["created_utc"],
            p.get("url", ""),
        )
        for p in posts
    ]

    query = """
        INSERT INTO reddit_posts
            (post_id, subreddit, title, body, author, score,
             num_comments, created_utc, url)
        VALUES %s
        ON CONFLICT (post_id) DO NOTHING
        RETURNING post_id;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            execute_values(cur, query, rows)
            inserted = cur.fetchall()
    logger.info(f"Inserted {len(inserted)}/{len(rows)} posts (rest were duplicates)")
    return len(inserted)


def insert_sentiment(records: List[Dict[str, Any]]) -> None:
    """Upsert sentiment analysis results keyed by post_id."""
    if not records:
        return

    rows = [
        (
            r["post_id"],
            r["vader_compound"],
            r["vader_label"],
            r.get("ml_score"),
            r.get("ml_label"),
        )
        for r in records
    ]

    query = """
        INSERT INTO sentiment_analysis
            (post_id, vader_compound, vader_label, ml_score, ml_label)
        VALUES %s
        ON CONFLICT (post_id) DO UPDATE SET
            vader_compound = EXCLUDED.vader_compound,
            vader_label    = EXCLUDED.vader_label,
            ml_score       = EXCLUDED.ml_score,
            ml_label       = EXCLUDED.ml_label,
            analyzed_at    = CURRENT_TIMESTAMP;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            execute_values(cur, query, rows)


def insert_ticker_mentions(records: List[Dict[str, Any]]) -> None:
    """Insert one row per (post, ticker) pair."""
    if not records:
        return

    rows = [(r["post_id"], r["ticker"], r["mention_count"]) for r in records]
    query = """
        INSERT INTO ticker_mentions (post_id, ticker, mention_count)
        VALUES %s;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            execute_values(cur, query, rows)


def get_unanalyzed_posts(limit: int = 500) -> List[Dict[str, Any]]:
    """Return posts that don't yet have a sentiment_analysis row."""
    query = """
        SELECT p.post_id, p.title, p.body
        FROM reddit_posts p
        LEFT JOIN sentiment_analysis s ON p.post_id = s.post_id
        WHERE s.post_id IS NULL
        LIMIT %s;
    """
    with get_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, (limit,))
            return [dict(row) for row in cur.fetchall()]


def fetch_sentiment_summary(days: int = 7) -> List[Dict[str, Any]]:
    """Aggregate sentiment per ticker over a rolling window (for the dashboard)."""
    query = """
        SELECT
            tm.ticker,
            COUNT(DISTINCT tm.post_id) AS post_count,
            AVG(sa.vader_compound)    AS avg_sentiment,
            SUM(CASE WHEN sa.vader_label = 'POSITIVE' THEN 1 ELSE 0 END) AS positive_count,
            SUM(CASE WHEN sa.vader_label = 'NEGATIVE' THEN 1 ELSE 0 END) AS negative_count,
            SUM(CASE WHEN sa.vader_label = 'NEUTRAL'  THEN 1 ELSE 0 END) AS neutral_count
        FROM ticker_mentions tm
        JOIN sentiment_analysis sa ON tm.post_id = sa.post_id
        JOIN reddit_posts p        ON tm.post_id = p.post_id
        WHERE p.created_utc >= NOW() - (%s || ' days')::INTERVAL
        GROUP BY tm.ticker
        ORDER BY post_count DESC;
    """
    with get_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, (days,))
            return [dict(row) for row in cur.fetchall()]


# ─── Price data extensions ─────────────────────────────────────────────────

PRICE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS stock_prices (
    ticker        VARCHAR(10) NOT NULL,
    date          DATE        NOT NULL,
    open          FLOAT,
    high          FLOAT,
    low           FLOAT,
    close         FLOAT,
    volume        BIGINT,
    daily_return  FLOAT,
    PRIMARY KEY (ticker, date)
);

CREATE INDEX IF NOT EXISTS idx_prices_ticker_date ON stock_prices(ticker, date);
"""


def initialize_price_table() -> None:
    """Create the stock_prices table if it does not exist."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(PRICE_SCHEMA_SQL)
    logger.info("Price table initialized")


def insert_prices(rows: List[Dict[str, Any]]) -> int:
    """Upsert price rows. Returns number affected."""
    if not rows:
        return 0

    tuples = [
        (
            r["ticker"], r["date"],
            r.get("open"), r.get("high"), r.get("low"),
            r.get("close"), r.get("volume"), r.get("daily_return"),
        )
        for r in rows
    ]

    query = """
        INSERT INTO stock_prices
            (ticker, date, open, high, low, close, volume, daily_return)
        VALUES %s
        ON CONFLICT (ticker, date) DO UPDATE SET
            open         = EXCLUDED.open,
            high         = EXCLUDED.high,
            low          = EXCLUDED.low,
            close        = EXCLUDED.close,
            volume       = EXCLUDED.volume,
            daily_return = EXCLUDED.daily_return;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            execute_values(cur, query, tuples)
    logger.info(f"Inserted/updated {len(tuples)} price rows")
    return len(tuples)


def get_top_tickers(days: int = 30, limit: int = 20) -> List[str]:
    """Return the most-mentioned tickers in the last `days`."""
    query = """
        SELECT tm.ticker, COUNT(*) AS mentions
        FROM ticker_mentions tm
        JOIN reddit_posts p ON tm.post_id = p.post_id
        WHERE p.created_utc >= NOW() - (%s || ' days')::INTERVAL
        GROUP BY tm.ticker
        ORDER BY mentions DESC
        LIMIT %s;
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (days, limit))
            return [row[0] for row in cur.fetchall()]


def fetch_daily_sentiment_for_ticker(
    ticker: str, days: int = 60
) -> List[Dict[str, Any]]:
    """
    Return one row per day for `ticker` with daily aggregated sentiment.
    """
    query = """
        SELECT
            DATE(p.created_utc) AS date,
            COUNT(DISTINCT p.post_id) AS post_count,
            AVG(sa.vader_compound)    AS avg_sentiment
        FROM ticker_mentions tm
        JOIN reddit_posts p        ON tm.post_id = p.post_id
        JOIN sentiment_analysis sa ON tm.post_id = sa.post_id
        WHERE tm.ticker = %s
          AND p.created_utc >= NOW() - (%s || ' days')::INTERVAL
        GROUP BY DATE(p.created_utc)
        ORDER BY date;
    """
    with get_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, (ticker, days))
            return [dict(r) for r in cur.fetchall()]


def fetch_price_history_db(ticker: str, days: int = 60) -> List[Dict[str, Any]]:
    """Pull stored price history for a ticker."""
    query = """
        SELECT date, open, high, low, close, volume, daily_return
        FROM stock_prices
        WHERE ticker = %s
          AND date >= CURRENT_DATE - (%s || ' days')::INTERVAL
        ORDER BY date;
    """
    with get_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(query, (ticker, days))
            return [dict(r) for r in cur.fetchall()]
