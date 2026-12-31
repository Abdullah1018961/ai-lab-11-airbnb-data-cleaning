"""Unit tests on tiny hand-made tables."""

import pandas as pd
import pytest

from cleaning import (
    clean_listings,
    fill_missing,
    iqr_limits,
    load_listings,
    missing_counts,
    remove_price_outliers,
    remove_zero_prices,
)


def make_listings(prices: list[int]) -> pd.DataFrame:
    count = len(prices)
    return pd.DataFrame(
        {
            "id": range(count),
            "name": ["Flat"] * count,
            "host_name": ["Sam"] * count,
            "price": prices,
            "last_review": ["2019-01-01"] * count,
            "reviews_per_month": [1.0] * count,
        }
    )


def test_fill_missing_uses_unknown_and_median():
    df = make_listings([50, 60, 70, 80])
    df.loc[0, "name"] = None
    df.loc[1, "host_name"] = None
    df["reviews_per_month"] = [1.0, 2.0, 9.0, None]
    df.loc[3, "last_review"] = None
    clean, median = fill_missing(df)
    assert median == 2.0
    assert clean.loc[0, "name"] == "Unknown"
    assert clean.loc[1, "host_name"] == "Unknown"
    assert clean.loc[3, "reviews_per_month"] == 2.0
    assert missing_counts(clean).to_dict() == {"last_review": 1}


def test_fill_missing_does_not_change_the_input():
    df = make_listings([50])
    df["name"] = [None]
    fill_missing(df)
    assert df["name"].isna().all()


def test_zero_prices_are_removed():
    assert remove_zero_prices(make_listings([0, 10, 0, 25]))["price"].tolist() == [10, 25]


def test_iqr_limits_by_hand():
    # Q1 = 2, Q3 = 4, IQR = 2, so the limits are 2 - 3 and 4 + 3.
    assert iqr_limits(pd.Series([1, 2, 3, 4, 5])) == (2.0, 4.0, -1.0, 7.0)


def test_limits_themselves_are_kept():
    # Q1 = 2 and Q3 = 4, so 7 sits exactly on the upper limit.
    clean, _ = remove_price_outliers(make_listings([2, 2, 4, 4, 7]), max_passes=1)
    assert 7 in clean["price"].tolist()


def test_second_pass_finds_what_the_first_one_hid():
    # 100 stretches the quartiles enough to hide 16 until 100 is gone.
    df = make_listings([10, 10, 11, 11, 12, 12, 16, 100])
    one, _ = remove_price_outliers(df, max_passes=1)
    stable, passes = remove_price_outliers(df)
    assert one["price"].max() == 16
    assert stable["price"].max() == 12
    assert [p.removed for p in passes] == [1, 1, 0]


def test_no_outliers_stops_after_one_pass():
    clean, passes = remove_price_outliers(make_listings([10, 11, 12, 13]))
    assert len(clean) == 4
    assert [p.removed for p in passes] == [0]


def test_all_zero_prices_gives_an_empty_table():
    result = clean_listings(make_listings([0, 0]))
    assert result.data.empty
    assert result.rows_removed == 2


def test_missing_file_has_a_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="Listings file not found"):
        load_listings(tmp_path / "nothing.csv")


def test_missing_column_is_named(tmp_path):
    path = tmp_path / "bad.csv"
    make_listings([10]).drop(columns="price").to_csv(path, index=False)
    with pytest.raises(ValueError, match="price"):
        load_listings(path)
