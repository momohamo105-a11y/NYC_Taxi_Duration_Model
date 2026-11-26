"""Create reproducible local splits from Kaggle's labeled training file."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split Kaggle's labeled NYC taxi training data into local train, validation, "
            "and holdout test CSV files."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/train.zip"),
        help="Path to Kaggle's labeled train.csv or train.zip (default: data/raw/train.zip).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory for train.csv, val.csv, and test.csv (default: data).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing split files in the output directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(
            f"Input file not found: {args.input}\n"
            "Download Kaggle's labeled train.zip and save it at that path, "
            "or pass its location with --input."
        )

    output_paths = {
        "train": args.output_dir / "train.csv",
        "val": args.output_dir / "val.csv",
        "test": args.output_dir / "test.csv",
    }
    existing = [path for path in output_paths.values() if path.exists()]
    if existing and not args.overwrite:
        names = ", ".join(str(path) for path in existing)
        raise SystemExit(
            f"Split file(s) already exist: {names}\n"
            "Move or remove them, choose another --output-dir, or pass --overwrite."
        )

    data = pd.read_csv(args.input)
    if "trip_duration" not in data.columns:
        raise SystemExit("The input must be Kaggle's labeled training data with trip_duration.")
    if len(data) < 3:
        raise SystemExit("The input must contain at least three rows to create the splits.")

    train_df, heldout_df = train_test_split(
        data,
        test_size=0.30,
        random_state=args.seed,
        shuffle=True,
    )
    val_df, test_df = train_test_split(
        heldout_df,
        test_size=0.50,
        random_state=args.seed,
        shuffle=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train_df), ("val", val_df), ("test", test_df)):
        split.to_csv(output_paths[name], index=False)
        print(f"{name}: {len(split):,} rows -> {output_paths[name]}")


if __name__ == "__main__":
    main()
