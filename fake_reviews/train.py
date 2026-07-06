"""Train candidate models, compare via CV, persist the best one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from . import config
from .features import build_vectorizer
from .models import EvalResult, get_models, predict_proba_safe
from .preprocess import clean_text


def _clean_series(texts: pd.Series) -> list[str]:
    return [clean_text(t) for t in texts]


def compare_all_models(
    train_df: pd.DataFrame,
    cv_folds: int = config.CV_FOLDS,
    progress: bool = True,
) -> pd.DataFrame:
    """Cross-validate every candidate on the train set.

    Each model is wrapped in a ``Pipeline([tfidf, model])`` so the vectorizer
    is refit inside every CV fold — no vocabulary leakage between folds.

    Returns a DataFrame sorted by F1 (descending), one row per model.
    """
    X_text = _clean_series(train_df[config.TEXT_COL])
    y = train_df[config.LABEL_COL].to_numpy()

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.RANDOM_STATE)
    rows: list[dict[str, Any]] = []
    models = get_models()
    for i, (name, model) in enumerate(models.items(), 1):
        if progress:
            print(f"[train] ({i}/{len(models)}) CV: {name}")
        pipe = Pipeline([("tfidf", build_vectorizer()), ("clf", model)])
        proba = cross_val_predict(
            pipe, X_text, y, cv=skf, method="predict_proba", n_jobs=-1
        )
        p1 = proba[:, 1] if proba.ndim == 2 else proba
        pred = (p1 >= 0.5).astype(int)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y, pred),
                "precision": precision_score(y, pred),
                "recall": recall_score(y, pred),
                "f1": f1_score(y, pred),
                "roc_auc": roc_auc_score(y, p1),
            }
        )

    results = (
        pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    )
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.COMPARISON_CSV, index=False)
    print(f"[train] comparison written to {config.COMPARISON_CSV}")
    print(results.to_string(index=False))
    return results


def _plot_comparison(results: pd.DataFrame) -> None:
    config.REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    melted = results.melt(id_vars="model", var_name="metric", value_name="score")
    plt.figure(figsize=(10, 5))
    sns.barplot(data=melted, x="model", y="score", hue="metric")
    plt.ylim(0, 1)
    plt.title("Cross-validated metrics by model")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(config.COMPARISON_FIG, dpi=120)
    plt.close()
    print(f"[train] comparison plot written to {config.COMPARISON_FIG}")


def evaluate_on_test(
    model: Any, vectorizer, test_df: pd.DataFrame
) -> tuple[EvalResult, np.ndarray, np.ndarray]:
    X_test_text = _clean_series(test_df[config.TEXT_COL])
    X_test = vectorizer.transform(X_test_text)
    y_test = test_df[config.LABEL_COL].to_numpy()
    p1 = predict_proba_safe(model, X_test)
    pred = (p1 >= 0.5).astype(int)
    result = EvalResult(
        name="best_on_test",
        accuracy=accuracy_score(y_test, pred),
        precision=precision_score(y_test, pred),
        recall=recall_score(y_test, pred),
        f1=f1_score(y_test, pred),
        roc_auc=roc_auc_score(y_test, p1),
    )
    return result, pred, y_test


def _plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, name: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    labels = [config.LABEL_REAL, config.LABEL_FAKE]
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=labels,
        yticklabels=labels,
        cmap="Blues",
    )
    plt.xlabel("predicted")
    plt.ylabel("actual")
    plt.title(f"Confusion matrix — {name}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def save_artifact(
    vectorizer, model: Any, model_name: str, path: Path = config.BEST_MODEL_PATH
) -> None:
    """Persist vectorizer + trained model + metadata in a single joblib file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "vectorizer": vectorizer,
        "model": model,
        "model_name": model_name,
        "label_map": {0: config.LABEL_REAL, 1: config.LABEL_FAKE},
    }
    joblib.dump(bundle, path)
    print(f"[train] saved best model '{model_name}' to {path}")


def train_and_select(train_df: pd.DataFrame, test_df: pd.DataFrame) -> str:
    """Compare models, retrain the best on full train, evaluate on test, save artifact."""
    results = compare_all_models(train_df)
    _plot_comparison(results)

    best_name = results.iloc[0]["model"]
    print(f"[train] best model by CV F1: {best_name}")
    print(f"[train] retraining {best_name} on full train ({len(train_df)} rows)")

    X_train_text = _clean_series(train_df[config.TEXT_COL])
    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(X_train_text)

    best_model = get_models()[best_name]
    best_model.fit(X_train, train_df[config.LABEL_COL].to_numpy())

    eval_result, y_pred, y_true = evaluate_on_test(best_model, vectorizer, test_df)
    print(
        f"[train] test metrics — acc={eval_result.accuracy:.4f} "
        f"f1={eval_result.f1:.4f} roc_auc={eval_result.roc_auc:.4f}"
    )

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.TEST_METRICS_JSON, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "model": best_name,
                "accuracy": eval_result.accuracy,
                "precision": eval_result.precision,
                "recall": eval_result.recall,
                "f1": eval_result.f1,
                "roc_auc": eval_result.roc_auc,
                "n_test": int(len(test_df)),
            },
            fh,
            indent=2,
        )
    _plot_confusion(y_true, y_pred, best_name, config.CONFUSION_FIG)

    save_artifact(vectorizer, best_model, best_name)
    return best_name
