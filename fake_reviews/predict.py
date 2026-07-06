"""Load a trained model and predict fake/real labels via CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from . import config
from .models import predict_proba_safe
from .preprocess import clean_text


def load_model(path: Path = config.BEST_MODEL_PATH) -> dict[str, Any]:
    """Load the model bundle produced by ``train.save_artifact``."""
    if not path.exists():
        raise FileNotFoundError(
            f"model artifact not found at {path}. "
            "Run `python scripts/train.py` first."
        )
    return joblib.load(path)


def predict_single(text: str, bundle: dict[str, Any]) -> dict[str, Any]:
    """Predict label and confidence for one review."""
    cleaned = clean_text(text)
    X = bundle["vectorizer"].transform([cleaned])
    p1 = float(predict_proba_safe(bundle["model"], X)[0])
    pred = int(p1 >= 0.5)
    label = bundle["label_map"][pred]
    return {
        "text": text,
        "label": label,
        "probability_fake": p1,
        "probability_real": 1.0 - p1,
    }


def predict_batch(
    texts: list[str], bundle: dict[str, Any]
) -> list[dict[str, Any]]:
    cleaned = [clean_text(t) for t in texts]
    X = bundle["vectorizer"].transform(cleaned)
    p1 = predict_proba_safe(bundle["model"], X)
    rows = []
    label_map = bundle["label_map"]
    for text, prob_fake in zip(texts, p1):
        pred = int(prob_fake >= 0.5)
        rows.append(
            {
                "text": text,
                "label": label_map[pred],
                "probability_fake": float(prob_fake),
            }
        )
    return rows


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fake_reviews.predict",
        description="Predict whether a review is fake or real.",
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Review text to classify. If omitted, use --file for batch mode.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Path to a CSV with a 'text' column for batch prediction.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("predictions.csv"),
        help="Output CSV path for batch mode (default: predictions.csv).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=config.BEST_MODEL_PATH,
        help="Path to a model artifact .pkl (default: models/best_model.pkl).",
    )
    parser.add_argument(
        "--text-col",
        default=config.TEXT_COL,
        help="Column name containing review text in --file CSV.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if not args.text and args.file is None:
        print(
            "error: provide review text or --file. "
            "Use --help for usage.",
            file=sys.stderr,
        )
        return 2

    bundle = load_model(args.model)

    if args.text is not None:
        result = predict_single(args.text, bundle)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if not args.file.exists():
        print(f"error: file not found: {args.file}", file=sys.stderr)
        return 2

    df = pd.read_csv(args.file)
    if args.text_col not in df.columns:
        print(
            f"error: column {args.text_col!r} not in {args.file}. "
            f"got: {list(df.columns)}",
            file=sys.stderr,
        )
        return 2

    texts = df[args.text_col].astype(str).tolist()
    rows = predict_batch(texts, bundle)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out, index=False)
    print(f"[predict] wrote {len(out_df)} predictions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
