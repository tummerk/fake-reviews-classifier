"""TF-IDF feature construction."""

from __future__ import annotations

from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer

from . import config


def build_vectorizer() -> TfidfVectorizer:
    """Build a TF-IDF vectorizer with the project's defaults.

    1-2-grams, ``sublinear_tf=True`` to dampen very common terms, English stop
    words removed, ``min_df=2`` to drop hapax junk.
    """
    return TfidfVectorizer(
        ngram_range=config.NGRAM_RANGE,
        max_features=config.MAX_FEATURES,
        min_df=config.MIN_DF,
        sublinear_tf=config.SUBLINEAR_TF,
        stop_words="english",
        lowercase=False,
    )


def fit_transform_vectorizer(
    texts: Iterable[str], vectorizer: TfidfVectorizer | None = None
) -> tuple[TfidfVectorizer, "scipy.sparse.csr_matrix"]:
    import scipy.sparse  # noqa: F401  (type-only, no runtime cost)

    if vectorizer is None:
        vectorizer = build_vectorizer()
    matrix = vectorizer.fit_transform(list(texts))
    return vectorizer, matrix


def transform_vectorizer(
    texts: Iterable[str], vectorizer: TfidfVectorizer
) -> "scipy.sparse.csr_matrix":
    return vectorizer.transform(list(texts))
