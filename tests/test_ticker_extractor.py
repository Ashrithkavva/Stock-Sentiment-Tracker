"""Tests for the ticker extraction module."""
import pytest

from src.ticker_extractor import extract_tickers


def test_cashtag_is_extracted():
    result = extract_tickers("I'm bullish on $AAPL right now")
    assert result == {"AAPL": 1}


def test_bare_ticker_in_whitelist_is_extracted():
    result = extract_tickers("TSLA earnings will be wild")
    assert result == {"TSLA": 1}


def test_blacklisted_acronym_is_ignored():
    result = extract_tickers("CEO told us the IPO is delayed in the USA")
    assert result == {}


def test_multiple_mentions_are_counted():
    result = extract_tickers("AAPL is good. AAPL is great. $AAPL all day.")
    assert result == {"AAPL": 3}


def test_multiple_tickers_detected_independently():
    result = extract_tickers("AAPL up, TSLA down, NVDA flat")
    assert result == {"AAPL": 1, "TSLA": 1, "NVDA": 1}


def test_empty_input_returns_empty_dict():
    assert extract_tickers("") == {}
    assert extract_tickers(None) == {}


def test_cashtag_unknown_ticker_still_captured():
    # $XYZ isn't in the whitelist, but the $ prefix makes it high-confidence
    result = extract_tickers("Watching $XYZ closely")
    assert result == {"XYZ": 1}


def test_bare_unknown_ticker_is_ignored():
    # XYZ without $ and not in whitelist should NOT match
    result = extract_tickers("Watching XYZ closely")
    assert result == {}


def test_lowercase_ticker_is_ignored():
    # Lowercase 'aapl' shouldn't match without $ prefix
    result = extract_tickers("i think aapl is going up")
    assert result == {}


def test_ticker_inside_word_is_ignored():
    # CAT is a known ticker but shouldn't match inside CATEGORY or APPLEs
    result = extract_tickers("CATEGORY of stocks including APPLEs is broad")
    assert "CAT" not in result
