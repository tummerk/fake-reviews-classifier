"""Tests for predict.predict_single using a tiny dummy bundle."""

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from fake_reviews.predict import predict_batch, predict_single


def _make_dummy_bundle(tmp_path: Path) -> Path:
    texts = [
        "amazing wonderful love great product",
        "love this amazing great wonderful product",
        "broken terrible worst hate garbage",
        "terrible broken worst garbage hate product",
    ]
    labels = [0, 0, 1, 1]
    # Use min_df=1 so the dummy data keeps enough terms to fit LogReg.
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, lowercase=False)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=200)
    clf.fit(X, labels)
    bundle = {
        "vectorizer": vec,
        "model": clf,
        "model_name": "dummy",
        "label_map": {0: "real", 1: "fake"},
    }
    path = tmp_path / "dummy_bundle.pkl"
    joblib.dump(bundle, path)
    return path


def test_predict_single_returns_expected_keys(tmp_path: Path):
    path = _make_dummy_bundle(tmp_path)
    import fake_reviews.predict as pred_module

    bundle = pred_module.load_model(path)
    result = predict_single("amazing wonderful love it", bundle)
    assert set(result) == {"text", "label", "probability_fake", "probability_real"}
    assert result["label"] in {"fake", "real"}
    assert 0.0 <= result["probability_fake"] <= 1.0
    assert abs(result["probability_fake"] + result["probability_real"] - 1.0) < 1e-6


def test_predict_single_can_classify_obvious_example(tmp_path: Path):
    import fake_reviews.predict as pred_module

    bundle = pred_module.load_model(_make_dummy_bundle(tmp_path))
    fake_like = predict_single("worst terrible broken hate", bundle)
    real_like = predict_single("amazing great wonderful love", bundle)
    assert fake_like["label"] == "fake"
    assert real_like["label"] == "real"


def test_predict_batch_consistent_with_single(tmp_path: Path):
    import fake_reviews.predict as pred_module

    bundle = pred_module.load_model(_make_dummy_bundle(tmp_path))
    texts = ["worst terrible broken hate", "amazing great wonderful love"]
    batch = predict_batch(texts, bundle)
    assert len(batch) == 2
    assert {r["label"] for r in batch} == {"fake", "real"}
