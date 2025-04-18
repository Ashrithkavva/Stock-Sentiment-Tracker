"""
Run the ETL pipeline end-to-end without Airflow.

Useful for local development, debugging, and demos. Use --sample-data to
skip the Reddit API entirely (handy if you don't have credentials yet).
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import run_full_pipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the sentiment ETL pipeline")
    parser.add_argument(
        "--sample-data",
        action="store_true",
        help="Use bundled sample data instead of fetching from Reddit",
    )
    args = parser.parse_args()

    run_full_pipeline(use_sample_data=args.sample_data)
