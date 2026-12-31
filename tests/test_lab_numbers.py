"""Run the pipeline on the real file and compare with the numbers in the lab report."""

from pathlib import Path

import pytest

from cleaning import clean_listings, load_listings, missing_counts
from main import main

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def raw():
    return load_listings(ROOT / "data" / "NYC_Airbnb.csv.gz")


@pytest.fixture(scope="module")
def result(raw):
    return clean_listings(raw)


def test_raw_file_matches_the_report(raw):
    assert raw.shape == (48895, 16)
    assert missing_counts(raw).to_dict() == {
        "name": 16,
        "host_name": 21,
        "last_review": 10052,
        "reviews_per_month": 10052,
    }
    assert raw["id"].is_unique


def test_missing_reviews_are_exactly_the_never_reviewed_listings(raw):
    never_reviewed = raw["number_of_reviews"] == 0
    assert raw["reviews_per_month"].isna().equals(never_reviewed)
    assert raw["last_review"].isna().equals(never_reviewed)


def test_rows_removed_at_each_step(result):
    assert result.median_reviews == 0.72
    assert result.zero_prices == 11
    assert [p.removed for p in result.passes] == [2972, 385, 868, 328, 0]
    assert [p.high for p in result.passes] == [334.0, 300.0, 290.0, 277.5, 277.5]


def test_final_table(raw, result):
    assert result.data.shape == (44331, 16)
    assert result.rows_removed == 4564
    assert round(raw["price"].mean(), 2) == 152.72
    assert round(result.data["price"].mean(), 2) == 113.55
    assert round(result.data["price"].std(), 2) == 59.94
    assert (result.data["price"].min(), result.data["price"].max()) == (10, 277)


def test_room_type_means(result):
    means = result.data.groupby("room_type")["price"].mean().round(1).to_dict()
    assert means == {"Entire home/apt": 153.1, "Private room": 77.8, "Shared room": 57.9}


def test_result_equals_the_provided_file(result):
    """Task 12: every row and every value matches the cleaned file provided with the lab."""
    given = load_listings(ROOT / "reference" / "NYC_Airbnb_Cleaned_given.csv.gz")
    assert result.data.reset_index(drop=True).equals(given)


def test_cli_writes_the_cleaned_csv(tmp_path, capsys):
    out = tmp_path / "clean.csv"
    assert main(["--out", str(out)]) == 0
    assert len(load_listings(out)) == 44331
    assert "44331" in capsys.readouterr().out


def test_cli_reports_a_missing_file(tmp_path, capsys):
    assert main(["--data", str(tmp_path / "none.csv")]) == 1
    assert "not found" in capsys.readouterr().err
