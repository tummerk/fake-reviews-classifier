"""CLI: train candidate models, pick the best by CV F1, persist it."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from fake_reviews import data, train


def _ensure_ascii_joblib_temp() -> None:
    """Point joblib at an ASCII temp dir.

    joblib's resource tracker encodes its temp paths as ASCII, so parallel
    CV crashes when %TEMP% contains non-ASCII characters (e.g. a Cyrillic
    Windows username).
    """
    tmp = os.environ.get("JOBLIB_TEMP_FOLDER") or tempfile.gettempdir()
    if not tmp.isascii():
        fallback = Path("C:/Temp/joblib") if os.name == "nt" else Path("/tmp/joblib")
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["JOBLIB_TEMP_FOLDER"] = str(fallback)


def main() -> None:
    _ensure_ascii_joblib_temp()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild-splits",
        action="store_true",
        help="Rebuild train/test splits from raw before training.",
    )
    args = parser.parse_args()

    if args.rebuild_splits:
        df = data.load_raw()
        train_df, test_df = data.make_splits(df)
    else:
        train_df, test_df = data.load_train_test()

    best = train.train_and_select(train_df, test_df)
    print(f"[train] done. best model: {best}")


if __name__ == "__main__":
    main()
