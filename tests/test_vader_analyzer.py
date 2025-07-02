"""Tests for the VADER analyzer with our finance lexicon."""
from src.vader_analyzer import analyze_vader


def test_positive_text_labeled_positive():
    score, label = analyze_vader("This stock is amazing, great earnings!")
    assert score > 0.05
    assert label == "POSITIVE"


def test_negative_text_labeled_negative():
    score, label = analyze_vader("Terrible quarter, this company is doomed")
    assert score < -0.05
    assert label == "NEGATIVE"


def test_factual_text_labeled_neutral():
    _, label = analyze_vader("The earnings report was released today.")
    assert label == "NEUTRAL"


def test_empty_input_returns_neutral_zero():
    score, label = analyze_vader("")
    assert score == 0.0
    assert label == "NEUTRAL"


def test_finance_lexicon_picks_up_bullish():
    # Without our custom lexicon, 'bullish' would barely move the score
    score, label = analyze_vader("Bullish on this name")
    assert score > 0.3
    assert label == "POSITIVE"


def test_finance_lexicon_picks_up_bearish():
    score, label = analyze_vader("Bearish on the whole sector")
    assert score < -0.3
    assert label == "NEGATIVE"
