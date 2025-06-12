"""
Extract stock tickers from text.

Two detection strategies:
  1. $TICKER prefix  - treat any 1-5 letter uppercase token after $ as a
                       ticker (the user explicitly cashtagged it).
  2. Bare TICKER     - treat 1-5 letter uppercase tokens as tickers only
                       if they appear in our KNOWN_TICKERS whitelist.

Both strategies exclude any token in TICKER_BLACKLIST - common acronyms
that pattern-match a ticker but almost never refer to one (CEO, IPO, USA,
etc.).
"""
import re
from collections import Counter
from typing import Dict


# Common large-cap, mid-cap, and "meme" tickers. Extend freely.
KNOWN_TICKERS = {
    # Mega-cap tech
    "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "META", "TSLA", "NVDA",
    # Finance
    "JPM", "BAC", "GS", "MS", "V", "MA", "WFC", "AXP",
    # Healthcare / consumer
    "JNJ", "PFE", "MRK", "LLY", "ABBV", "UNH",
    "WMT", "PG", "KO", "PEP", "MCD", "SBUX", "NKE", "HD",
    # Energy / industrials
    "XOM", "CVX", "BA", "CAT", "GE", "F", "GM",
    # Media / comms
    "DIS", "NFLX", "T", "VZ", "CMCSA",
    # Software / semis
    "AMD", "INTC", "ADBE", "CRM", "ORCL", "CSCO", "PYPL", "IBM",
    "QCOM", "TXN", "AVGO", "MU",
    # ETFs
    "SPY", "QQQ", "VOO", "VTI", "IWM", "DIA", "ARKK",
    # Meme / retail favorites
    "GME", "AMC", "BB", "PLTR", "COIN", "HOOD", "RBLX", "SOFI",
    # Recent IPOs / EVs / China
    "UBER", "LYFT", "ABNB", "SHOP", "SQ", "RIVN", "LCID", "NIO",
    "BABA", "BIDU", "PDD",
}


# Tokens that pattern-match a ticker but almost never refer to one.
TICKER_BLACKLIST = {
    "A", "I", "AM", "PM", "AH", "OK", "NO", "GO", "DO", "BE", "TO",
    "OF", "ON", "OR", "AS", "AT", "BY", "IF", "IN", "IS", "IT", "MY",
    "WE", "US", "UK", "EU", "UN", "AI", "ML", "EV", "VR", "AR",
    "CEO", "CFO", "CTO", "COO", "CIO", "VP", "HR", "PR", "OP",
    "IPO", "ETF", "USA", "USD", "EUR", "GBP", "JPY", "GDP", "CPI",
    "IRA", "ROTH", "TFSA", "TSP",
    "EOD", "EOM", "EOY", "ATH", "ATL", "YTD", "YOY",
    "DD", "TLDR", "TLDW", "FOMO", "YOLO", "WSB", "FUD", "HODL",
    "EPS", "PE", "PEG", "EBIT", "ROI", "ROE", "CAGR",
    "FAQ", "API", "URL", "HTTP", "HTTPS", "ASAP",
    "PDT", "EST", "PST", "EDT", "CDT", "MDT", "CET", "GMT", "UTC",
    "ETA", "JK", "TBH", "IMO", "IIRC", "AFAIK", "TIL",
    "NYC", "SF", "DC", "NJ", "CA", "TX", "FL", "NY",
    "AND", "FOR", "NOT", "BUT", "ALL", "ANY", "CAN", "DID", "GET",
    "HAS", "HAD", "HER", "HIM", "HIS", "HOW", "ITS", "LET", "MAY",
    "NEW", "NOW", "OUR", "OUT", "SEE", "SHE", "THE", "TOO", "TWO",
    "USE", "WAS", "WAY", "WHO", "YES", "YOU", "MAX", "MIN", "AVG",
    "JUST", "WITH", "FROM", "INTO", "OVER", "ABOUT",
}


# Match `$TICKER` (high-confidence cashtag).
_CASHTAG = re.compile(r"\$([A-Z]{1,5})\b")

# Match a bare uppercase token. Negative lookbehind on $ prevents
# double-counting tokens already captured as cashtags.
_BARE = re.compile(r"(?<![A-Za-z$])([A-Z]{1,5})(?![A-Za-z])")


def extract_tickers(text: str) -> Dict[str, int]:
    """
    Return {ticker: count} for all tickers detected in text.
    Empty or falsy input returns {}.
    """
    if not text:
        return {}

    counter: Counter = Counter()

    # $TICKER (always counts unless blacklisted)
    for match in _CASHTAG.finditer(text):
        token = match.group(1)
        if token not in TICKER_BLACKLIST:
            counter[token] += 1

    # Bare TICKER (only if in whitelist)
    for match in _BARE.finditer(text):
        token = match.group(1)
        if token in KNOWN_TICKERS and token not in TICKER_BLACKLIST:
            counter[token] += 1

    return dict(counter)
