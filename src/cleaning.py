"""Cleaning steps for the NYC Airbnb listings, in the order used in the lab."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("id", "name", "host_name", "price", "reviews_per_month")


@dataclass(frozen=True)
class IqrPass:
    """What one pass of the IQR rule saw and removed."""

    number: int
    q1: float
    q3: float
    low: float
    high: float
    removed: int
    rows_after: int


@dataclass(frozen=True)
class CleaningResult:
    """The cleaned table and the numbers needed to explain how it was made."""

    data: pd.DataFrame
    rows_raw: int
    median_reviews: float
    zero_prices: int
    passes: list[IqrPass]

    @property
    def rows_removed(self) -> int:
        """Total rows dropped by the zero-price filter and the IQR passes."""
        return self.rows_raw - len(self.data)


def load_listings(path: str | Path) -> pd.DataFrame:
    """Read a listings CSV (plain or gzipped) and check the columns we rely on."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Listings file not found: {path}")
    df = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    return df


def missing_counts(df: pd.DataFrame) -> pd.Series:
    """Count empty cells, keeping only the columns that have some."""
    counts = df.isnull().sum()
    return counts[counts > 0]


def fill_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Fill text with 'Unknown' and reviews_per_month with its median.

    last_review stays empty on purpose: a listing with no reviews has no review date.
    """
    clean = df.copy()
    clean["name"] = clean["name"].fillna("Unknown")
    clean["host_name"] = clean["host_name"].fillna("Unknown")
    median = float(clean["reviews_per_month"].median())
    clean["reviews_per_month"] = clean["reviews_per_month"].fillna(median)
    return clean, median


def remove_zero_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Drop listings whose nightly price is not a positive number."""
    return df[df["price"] > 0]


def iqr_limits(prices: pd.Series) -> tuple[float, float, float, float]:
    """Return Q1, Q3 and the limits Q1 - 1.5*IQR and Q3 + 1.5*IQR."""
    q1, q3 = prices.quantile([0.25, 0.75])
    iqr = q3 - q1
    return float(q1), float(q3), float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def remove_price_outliers(
    df: pd.DataFrame, max_passes: int | None = None
) -> tuple[pd.DataFrame, list[IqrPass]]:
    """Apply the IQR rule again and again until a pass removes nothing.

    Dropping outliers moves the quartiles, so each pass works out new limits.
    `max_passes` stops early; `max_passes=1` is the usual textbook version.
    """
    clean = df
    passes: list[IqrPass] = []
    while max_passes is None or len(passes) < max_passes:
        q1, q3, low, high = iqr_limits(clean["price"])
        before = len(clean)
        clean = clean[(clean["price"] >= low) & (clean["price"] <= high)]
        removed = before - len(clean)
        passes.append(IqrPass(len(passes) + 1, q1, q3, low, high, removed, len(clean)))
        if removed == 0:
            break
    return clean, passes


def clean_listings(raw: pd.DataFrame, max_passes: int | None = None) -> CleaningResult:
    """Run the whole pipeline: fill gaps, drop zero prices, remove outliers."""
    filled, median = fill_missing(raw)
    priced = remove_zero_prices(filled)
    clean, passes = remove_price_outliers(priced, max_passes)
    return CleaningResult(
        data=clean.reset_index(drop=True),
        rows_raw=len(raw),
        median_reviews=median,
        zero_prices=len(filled) - len(priced),
        passes=passes,
    )
