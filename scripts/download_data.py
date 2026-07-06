"""CLI: download the fake reviews dataset and create train/test splits."""

from __future__ import annotations

import argparse

from fake_reviews import config, data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild train/test splits even if processed CSVs already exist.",
    )
    args = parser.parse_args()

    if not args.force and config.TRAIN_CSV.exists() and config.TEST_CSV.exists():
        print(
            f"[download_data] splits already exist at {config.DATA_PROCESSED_DIR}. "
            "Use --force to rebuild."
        )
        return

    csv_path = data.download_dataset()
    df = data.load_raw(csv_path)
    print(f"[download_data] loaded {len(df)} reviews "
          f"({(df['label']==1).mean():.2%} fake)")
    data.make_splits(df)


if __name__ == "__main__":
    main()
