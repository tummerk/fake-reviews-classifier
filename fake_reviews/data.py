"""Dataset download, parsing, and train/test split."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


_LABEL_MAP = {"CG": 1, "OR": 0}
_LABEL_INT_TO_STR = {0: config.LABEL_REAL, 1: config.LABEL_FAKE}


def _find_raw_csv() -> Path | None:
    candidates = list(config.DATA_RAW_DIR.glob("*.csv"))
    return candidates[0] if candidates else None


def download_dataset() -> Path:
    """Download the fake reviews dataset from Kaggle.

    Requires the `kaggle` package and a valid API token at
    ``~/.kaggle/kaggle.json``. If the token is missing, prints
    manual-download instructions and exits.
    """
    config.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing = _find_raw_csv()
    if existing is not None:
        print(f"[data] raw CSV already present: {existing}")
        return existing

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print(
            "[data] kaggle package not installed. Install with: pip install kaggle",
            file=sys.stderr,
        )
        sys.exit(1)

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:
        print(
            f"[data] Kaggle authentication failed: {exc}\n"
            "Manual fallback:\n"
            f"  1. Go to https://www.kaggle.com/datasets/{config.KAGGLE_DATASET}\n"
            "  2. Sign in and click 'Download'\n"
            f"  3. Unzip the CSV into: {config.DATA_RAW_DIR}\n"
            "  4. Re-run this script.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"[data] downloading {config.KAGGLE_DATASET} from Kaggle...")
    api.dataset_download_files(
        config.KAGGLE_DATASET,
        path=str(config.DATA_RAW_DIR),
        unzip=True,
    )

    for zip_path in config.DATA_RAW_DIR.glob("*.zip"):
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(config.DATA_RAW_DIR)
        zip_path.unlink()

    csv_path = _find_raw_csv()
    if csv_path is None:
        print(
            f"[data] download finished but no CSV found in {config.DATA_RAW_DIR}",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"[data] raw CSV ready: {csv_path}")
    return csv_path


def load_raw(csv_path: Path | None = None) -> pd.DataFrame:
    """Load raw CSV and normalise columns to ``{label, text}``.

    The source dataset uses ``label in {CG, OR}`` where ``CG`` is a
    computer-generated (fake) review and ``OR`` is original (real).
    """
    if csv_path is None:
        csv_path = _find_raw_csv()
        if csv_path is None:
            csv_path = download_dataset()

    df = pd.read_csv(csv_path)
    # The source CSV names the text column "text_" (trailing underscore).
    if "text_" in df.columns and config.TEXT_COL not in df.columns:
        df = df.rename(columns={"text_": config.TEXT_COL})
    missing = {config.LABEL_COL, config.TEXT_COL} - set(df.columns)
    if missing:
        raise ValueError(
            f"expected columns {missing!r} missing in {csv_path.name}; "
            f"got {list(df.columns)}"
        )

    df = df[[config.LABEL_COL, config.TEXT_COL]].copy()
    df[config.TEXT_COL] = df[config.TEXT_COL].astype(str).str.strip()
    df[config.LABEL_COL] = (
        df[config.LABEL_COL].astype(str).str.strip().str.upper().map(_LABEL_MAP)
    )
    df = df.dropna(subset=[config.LABEL_COL, config.TEXT_COL])
    df = df[df[config.TEXT_COL].str.len() > 0]
    df[config.LABEL_COL] = df[config.LABEL_COL].astype(int)
    return df.reset_index(drop=True)


def make_splits(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split and persistence to processed/."""
    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[config.LABEL_COL],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    train_df.to_csv(config.TRAIN_CSV, index=False)
    test_df.to_csv(config.TEST_CSV, index=False)
    print(
        f"[data] train={len(train_df)} ({(train_df[config.LABEL_COL]==1).mean():.2%} fake) "
        f"test={len(test_df)} ({(test_df[config.LABEL_COL]==1).mean():.2%} fake)"
    )
    return train_df, test_df


def load_train_test(
    train_path: Path = config.TRAIN_CSV, test_path: Path = config.TEST_CSV
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read processed train/test CSVs (created by ``make_splits``)."""
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "processed splits not found. Run scripts/download_data.py first."
        )
    return pd.read_csv(train_path), pd.read_csv(test_path)


def int_label_to_str(label: int) -> str:
    return _LABEL_INT_TO_STR[int(label)]
