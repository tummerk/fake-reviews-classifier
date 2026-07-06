"""Model registry and per-model training/evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC

from . import config


@dataclass
class EvalResult:
    """Single-model evaluation summary."""

    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float


def get_models() -> dict[str, Any]:
    """Return the set of candidate estimators to compare.

    ``LinearSVC`` is wrapped in ``CalibratedClassifierCV`` so it can produce
    probabilities (needed for ROC-AUC and confidence output in the CLI).
    """
    svc = LinearSVC(random_state=config.RANDOM_STATE)
    svc_calibrated = CalibratedClassifierCV(svc, cv=3)
    return {
        "logreg": LogisticRegression(
            max_iter=1000, C=1.0, random_state=config.RANDOM_STATE
        ),
        "multinomial_nb": MultinomialNB(),
        "complement_nb": ComplementNB(),
        "linear_svc": svc_calibrated,
        "lightgbm": LGBMClassifier(
            n_estimators=300,
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
            verbose=-1,
        ),
    }


def predict_proba_safe(model: Any, X) -> np.ndarray:
    """Return P(class=1) for any of the candidate models."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        return proba[:, 1]
    decision = model.decision_function(X)
    if decision.ndim == 2:
        decision = decision[:, 1]
    return (decision - decision.min()) / (np.ptp(decision) + 1e-12)
