"""
VADER sentiment analyzer.

VADER is a rule/lexicon-based sentiment analyzer that's well-tuned for
social media. We extend its lexicon with finance-specific terms (bullish,
bearish, dump, moon, etc.) so it scores stock-related posts more
accurately.
"""
from typing import Tuple

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# Finance / WSB-specific lexicon. VADER lexicon scores range -4 to +4.
FINANCE_LEXICON = {
    "bullish": 3.0,   "bearish": -3.0,
    "moon":    2.5,   "moons":    2.5,
    "tendies": 2.5,
    "calls":   1.5,   "puts":    -1.5,
    "diamond": 2.0,   "rocket":   2.5,
    "dump":   -2.5,   "pump":     1.5,
    "rug":    -3.0,   "rugged":  -3.0,
    "long":    1.0,   "short":   -1.0,
    "buy":     1.5,   "sell":    -1.5,
    "rip":    -2.0,   "tank":    -2.5,
    "rally":   2.0,   "crash":   -3.0,
    "squeeze": 2.0,   "hodl":     1.5,
    "fud":    -2.0,   "yolo":     1.0,
    "stonks":  1.5,   "bagholder": -2.0,
    "printing": 2.0,  "dip":     -1.0,
    "ath":     2.0,   "drilling": -2.0,
}


_analyzer = SentimentIntensityAnalyzer()
_analyzer.lexicon.update(FINANCE_LEXICON)


def analyze_vader(text: str) -> Tuple[float, str]:
    """
    Return (compound_score, label) for text.

    compound_score is in [-1, 1]. The label is one of
    POSITIVE / NEGATIVE / NEUTRAL using standard VADER thresholds.
    """
    if not text or not text.strip():
        return 0.0, "NEUTRAL"

    compound = _analyzer.polarity_scores(text)["compound"]

    if compound >= 0.05:
        label = "POSITIVE"
    elif compound <= -0.05:
        label = "NEGATIVE"
    else:
        label = "NEUTRAL"

    return round(compound, 4), label
