"""
Airflow DAG for the Reddit stock sentiment ETL.

Runs daily:
  1. Ensure database schemas exist.
  2. Ingest recent posts from configured subreddits.
  3. Run VADER + ML sentiment scoring and ticker extraction.
  4. Pull stock prices for the most-mentioned tickers (for correlation analysis).
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.database import initialize_database
from src.pipeline import (
    analyze_pending_posts,
    ingest_from_reddit,
    ingest_prices_for_top_tickers,
)


default_args = {
    "owner": "data-eng",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="reddit_stock_sentiment_etl",
    default_args=default_args,
    description="Ingest, analyze, and store Reddit stock sentiment + prices",
    schedule_interval="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["sentiment", "nlp", "stocks"],
) as dag:

    setup_db = PythonOperator(
        task_id="initialize_database",
        python_callable=initialize_database,
    )

    ingest_reddit = PythonOperator(
        task_id="ingest_reddit_posts",
        python_callable=ingest_from_reddit,
    )

    analyze = PythonOperator(
        task_id="analyze_sentiment_and_tickers",
        python_callable=analyze_pending_posts,
    )

    ingest_prices = PythonOperator(
        task_id="ingest_stock_prices",
        python_callable=ingest_prices_for_top_tickers,
    )

    setup_db >> ingest_reddit >> analyze >> ingest_prices
