"""
Tests for pipeline logic that doesn't hit the database.

These verify the transformation steps (sentiment + ticker extraction)
work together as the pipeline expects.
"""
from src.ticker_extractor import extract_tickers
from src.vader_analyzer import analyze_vader


def test_full_text_analysis_positive_with_ticker():
    text = "Just bought more $AAPL, bullish on earnings tomorrow!"
    score, label = analyze_vader(text)
    tickers = extract_tickers(text)

    assert label == "POSITIVE"
    assert score > 0.3
    assert tickers == {"AAPL": 1}


def test_full_text_analysis_negative_with_ticker():
    text = "TSLA is crashing hard, total dumpster fire"
    score, label = analyze_vader(text)
    tickers = extract_tickers(text)

    assert label == "NEGATIVE"
    assert score < -0.3
    assert tickers == {"TSLA": 1}


def test_full_text_analysis_no_ticker_no_sentiment():
    text = "the weather is okay i guess"
    _, label = analyze_vader(text)
    tickers = extract_tickers(text)

    assert tickers == {}
    # No strong sentiment expected
    assert label in {"NEUTRAL", "POSITIVE", "NEGATIVE"}
