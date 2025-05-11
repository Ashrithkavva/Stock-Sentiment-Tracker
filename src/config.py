"""
Centralized configuration.

Reads from environment variables (and a .env file if present) so we never
hard-code credentials in source code.
"""
import os
from dataclasses import dataclass, field
from typing import List

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # PostgreSQL
    postgres_host: str = os.getenv("POSTGRES_HOST", "localhost")
    postgres_port: int = int(os.getenv("POSTGRES_PORT", "5432"))
    postgres_db: str = os.getenv("POSTGRES_DB", "sentiment_db")
    postgres_user: str = os.getenv("POSTGRES_USER", "postgres")
    postgres_password: str = os.getenv("POSTGRES_PASSWORD", "postgres")

    # Reddit
    reddit_client_id: str = os.getenv("REDDIT_CLIENT_ID", "")
    reddit_client_secret: str = os.getenv("REDDIT_CLIENT_SECRET", "")
    reddit_user_agent: str = os.getenv(
        "REDDIT_USER_AGENT", "sentiment-tracker:v1.0"
    )

    # Pipeline
    post_limit: int = int(os.getenv("POST_LIMIT", "100"))
    subreddits: List[str] = field(
        default_factory=lambda: ["wallstreetbets", "stocks", "investing"]
    )


config = Config()
