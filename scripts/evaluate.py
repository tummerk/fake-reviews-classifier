"""CLI: evaluate the trained model on the test split, print metrics + confusion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fake_reviews import config, data, predict
from fake_reviews.models import predict_proba_safe
from fake_reviews.train import _plot_confusion
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=config.BEST_MODEL_PATH,
        help="Path to a model artifact .pkl.",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=config.TEST_CSV,
        help="Path to a test CSV with 'text' and 'label' columns.",
    )
    args = parser.parse_args()

    bundle = predict.load_model(args.model)
    test_df = pd.read_csv(args.test_csv)
    if config.TEXT_COL not in test_df.columns or config.LABEL_COL not in test_df.columns:
        raise ValueError(
            f"test CSV must have {config.TEXT_COL!r} and {config.LABEL_COL!r} columns"
        )

    from fake_reviews.preprocess import clean_text

    X_test = bundle["vectorizer"].transform(
        [clean_text(t) for t in test_df[config.TEXT_COL]]
    )
    y_true = test_df[config.LABEL_COL].to_numpy()
    p1 = predict_proba_safe(bundle["model"], X_test)
    y_pred = (p1 >= 0.5).astype(int)

    metrics = {
        "model": bundle["model_name"],
        "n_test": int(len(test_df)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, p1),
    }
    print("[evaluate] metrics:")
    print(json.dumps(metrics, indent=2))
    print()
    print("[evaluate] classification report:")
    print(
        classification_report(
            y_true, y_pred, target_names=[config.LABEL_REAL, config.LABEL_FAKE]
        )
    )

    _plot_confusion(y_true, y_pred, bundle["model_name"], config.CONFUSION_FIG)
    print(f"[evaluate] confusion matrix saved to {config.CONFUSION_FIG}")


if __name__ == "__main__":
    main()
