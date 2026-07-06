"""Tests for the TF-IDF feature pipeline."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from fake_reviews.features import build_vectorizer, fit_transform_vectorizer, transform_vectorizer


SAMPLE_TEXTS = [
    "this product is amazing and great",
    "amazing product great value here",
    "broken terrible product do not buy",
    "terrible broken product worst ever",
]


def _small_vectorizer() -> TfidfVectorizer:
    """Vectorizer tuned for tiny samples — bypasses production min_df=2."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        lowercase=False,
    )


def test_vectorizer_default_config():
    vec = build_vectorizer()
    assert vec.ngram_range == (1, 2)
    assert vec.max_features == 50000
    assert vec.sublinear_tf is True
    assert vec.min_df == 2


def test_fit_transform_shapes():
    vec, matrix = fit_transform_vectorizer(SAMPLE_TEXTS, _small_vectorizer())
    assert matrix.shape[0] == len(SAMPLE_TEXTS)
    assert matrix.shape[1] > 0
    assert matrix.shape[1] == len(vec.vocabulary_)


def test_transform_uses_same_vocabulary():
    vec, _ = fit_transform_vectorizer(SAMPLE_TEXTS, _small_vectorizer())
    new = transform_vectorizer(["brand new text never seen"], vec)
    assert new.shape[0] == 1
    assert new.shape[1] == len(vec.vocabulary_)


def test_matrix_is_sparse_nonneg():
    vec, matrix = fit_transform_vectorizer(SAMPLE_TEXTS, _small_vectorizer())
    coo = matrix.tocoo()
    assert np.all(coo.data >= 0)
    assert np.all(coo.data <= 1.0 + 1e-9)
