"""
Reddit ingestion via PRAW.

PRAW is the official Python wrapper for the Reddit API. We use read-only
access - no login required - which is enough for fetching public posts.

Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in your .env (obtain them
at https://www.reddit.com/prefs/apps; choose "script" type).
"""
import logging
from datetime import datetime
from typing import Iterator, Dict, Any

import praw

from src.config import config


logger = logging.getLogger(__name__)


def get_reddit_client() -> praw.Reddit:
    """Build a read-only PRAW client. Raises ValueError if credentials missing."""
    if not config.reddit_client_id or not config.reddit_client_secret:
        raise ValueError(
            "Reddit credentials not configured. "
            "Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in your .env file. "
            "Register an app at https://www.reddit.com/prefs/apps"
        )

    return praw.Reddit(
        client_id=config.reddit_client_id,
        client_secret=config.reddit_client_secret,
        user_agent=config.reddit_user_agent,
    )


def fetch_subreddit_posts(
    subreddit: str,
    limit: int = 100,
    sort: str = "new",
) -> Iterator[Dict[str, Any]]:
    """
    Yield posts from subreddit as dicts ready for insert_posts.

    sort is one of: new, hot, top, rising.
    """
    reddit = get_reddit_client()
    sub = reddit.subreddit(subreddit)

    sort_method = {
        "new": sub.new,
        "hot": sub.hot,
        "top": sub.top,
        "rising": sub.rising,
    }.get(sort, sub.new)

    for submission in sort_method(limit=limit):
        yield {
            "post_id": submission.id,
            "subreddit": subreddit,
            "title": submission.title,
            "body": submission.selftext or "",
            "author": str(submission.author) if submission.author else "[deleted]",
            "score": submission.score,
            "num_comments": submission.num_comments,
            "created_utc": datetime.fromtimestamp(submission.created_utc),
            "url": submission.url,
        }
