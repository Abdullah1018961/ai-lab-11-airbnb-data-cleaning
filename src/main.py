"""Command line entry point: clean the raw file, print a summary, save the result."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from cleaning import CleaningResult, clean_listings, load_listings, missing_counts

ROOT = Path(__file__).resolve().parent.parent


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Define and read the command line options."""
    parser = argparse.ArgumentParser(description="Clean the NYC Airbnb listings file.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "NYC_Airbnb.csv.gz")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "NYC_Airbnb_Cleaned.csv")
    parser.add_argument("--plots", action="store_true", help="also redraw the images in assets/")
    return parser.parse_args(argv)


def print_summary(raw: pd.DataFrame, result: CleaningResult) -> None:
    """Print the same facts the lab report lists, measured on this run."""
    print(f"Raw shape: {raw.shape}")
    print(f"Duplicate rows: {raw.duplicated().sum()}")
    print(f"Duplicate IDs: {raw['id'].duplicated().sum()}")
    print("Missing values:")
    for column, count in missing_counts(raw).items():
        print(f"  {column:<18}{count:>7,}")
    print(f"Median reviews_per_month used: {result.median_reviews}")
    print(f"Zero-price rows removed: {result.zero_prices}")
    for p in result.passes:
        print(
            f"IQR pass {p.number}: Q1={p.q1:g} Q3={p.q3:g} upper limit={p.high:g} "
            f"removed={p.removed:,} rows left={p.rows_after:,}"
        )
    share = result.rows_removed / result.rows_raw * 100
    print(f"Final shape: {result.data.shape} | removed {result.rows_removed:,} rows ({share:.2f}%)")
    before, after = raw["price"], result.data["price"]
    print(f"Mean price: ${before.mean():.2f} -> ${after.mean():.2f}")
    print(f"Std price:  ${before.std():.2f} -> ${after.std():.2f}")


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline and return a process exit code."""
    args = parse_args(argv)
    try:
        raw = load_listings(args.data)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    result = clean_listings(raw)
    print_summary(raw, result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.data.to_csv(args.out, index=False)
    print(f"Saved {args.out}")
    if args.plots:
        from plots import save_all

        for path in save_all(raw, result, ROOT / "assets"):
            print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
