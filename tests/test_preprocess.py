"""Tests for text cleaning."""

from fake_reviews.preprocess import clean_text


def test_clean_text_lowercases():
    assert clean_text("HELLO World") == "hello world"


def test_clean_text_strips_html_entities():
    assert "&amp;" not in clean_text("Tom &amp; Jerry")
    assert clean_text("Tom &amp; Jerry") == "tom jerry"


def test_clean_text_removes_urls():
    out = clean_text("Buy at https://example.com/page?id=5 today")
    assert "https" not in out
    assert "example.com" not in out
    assert out.startswith("buy at")
    assert out.endswith("today")


def test_clean_text_collapses_repeated_punctuation():
    out = clean_text("amazing!!! so good...")
    assert "!!!" not in out
    assert "..." not in out


def test_clean_text_handles_empty():
    assert clean_text("") == ""
    assert clean_text(None) == ""  # type: ignore[arg-type]
    assert clean_text(123) == ""  # type: ignore[arg-type]


def test_clean_text_keeps_apostrophes():
    out = clean_text("I don't like it")
    assert "don't" in out
