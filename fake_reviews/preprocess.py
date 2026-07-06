"""Text cleaning for TF-IDF vectorization."""

from __future__ import annotations

import html
import re

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^a-z0-9\s']")
_REPEAT_PUNCT_RE = re.compile(r"([!?.])\1{2,}")


def clean_text(text: str) -> str:
    """Lowercase, strip HTML entities, URLs, collapse repeated punctuation.

    Keeps alphanumerics and apostrophes (so contractions survive), collapses
    whitespace. Returns an empty string for non-string or empty input so the
    vectorizer does not crash.
    """
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _REPEAT_PUNCT_RE.sub(r"\1", text)
    text = _NON_WORD_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text
