# Lab 11: Cleaning the NYC Airbnb Dataset

A small pandas pipeline that fills missing values, drops impossible prices and removes price outliers from 48,895 New York Airbnb listings, leaving 44,331 rows ready for machine learning.

[![CI](https://github.com/Abdullah1018961/ai-lab-11-airbnb-data-cleaning/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdullah1018961/ai-lab-11-airbnb-data-cleaning/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-4f46e5)
[![License: MIT](https://img.shields.io/badge/license-MIT-0f766e)](LICENSE)

![Price histograms of the raw and cleaned listings on the same price axis](assets/price_before_after.png)

## Results

All numbers below come from running `python src/main.py` on the file in `data/`.

| Step | Rows before | Rows after | Change |
|---|---:|---:|---|
| Fill `name` and `host_name` with `Unknown` | 48,895 | 48,895 | 37 cells filled |
| Fill `reviews_per_month` with the median (0.72) | 48,895 | 48,895 | 10,052 cells filled |
| Drop listings with price $0 | 48,895 | 48,884 | 11 rows |
| IQR pass 1, upper limit $334 | 48,884 | 45,912 | 2,972 rows |
| IQR pass 2, upper limit $300 | 45,912 | 45,527 | 385 rows |
| IQR pass 3, upper limit $290 | 45,527 | 44,659 | 868 rows |
| IQR pass 4, upper limit $277.5 | 44,659 | 44,331 | 328 rows |
| IQR pass 5, upper limit $277.5 | 44,331 | 44,331 | nothing left to remove |

| Price | Raw | Cleaned |
|---|---:|---:|
| Mean | $152.72 | $113.55 |
| Standard deviation | $240.15 | $59.94 |
| Median | $106 | $100 |
| Minimum | $0 | $10 |
| Maximum | $10,000 | $277 |

The result is identical to the cleaned file provided with the lab. In total 4,564 rows (9.33%) were removed. The raw file had no duplicate rows and no duplicate listing IDs.

## How it works

```mermaid
flowchart LR
    A[Raw CSV<br/>48,895 rows] --> B[Fill missing<br/>text and reviews]
    B --> C[Drop price = 0<br/>48,884 rows]
    C --> D[Compute Q1, Q3, IQR<br/>drop prices outside limits]
    D -->|rows were removed| D
    D -->|nothing removed| E[Clean CSV<br/>44,331 rows]
```

**Missing values.** The median is used for `reviews_per_month` because the column is skewed and a mean would be pulled up by a few busy listings. `last_review` stays empty: the 10,052 rows without a date are exactly the listings that have never been reviewed, so there is no date to fill in.

**Outliers.** With `IQR = Q3 - Q1`, a price is kept when

```math
Q_1 - 1.5 \times IQR \le price \le Q_3 + 1.5 \times IQR
```

**Why the rule is repeated.** Removing the highest prices moves Q3 down, so the next limit is lower and new outliers appear. The loop stops when a pass removes nothing.

![Rows removed and upper limit for each IQR pass](assets/iqr_passes.png)

### What the clean data shows

Entire homes cost about twice as much as private rooms, and Manhattan is the most expensive borough.

![Average price by room type and borough](assets/price_by_group.png)

<details>
<summary>More figures: missing values and a map of the listings</summary>

![Missing values per column](assets/missing_values.png)

![Map of listings coloured by borough](assets/listing_map.png)

</details>

## Quick start

You need Python 3.12 or newer.

```bash
git clone https://github.com/Abdullah1018961/ai-lab-11-airbnb-data-cleaning.git
cd ai-lab-11-airbnb-data-cleaning
pip install -r requirements.txt
python src/main.py
```

This prints every step and writes `output/NYC_Airbnb_Cleaned.csv`.

| Option | Meaning |
|---|---|
| `--data FILE` | clean another CSV with the same columns |
| `--out FILE` | choose where the cleaned CSV goes |
| `--plots` | redraw the images in `assets/` |

To open the notebook, also run `pip install notebook` and start it with `jupyter notebook notebooks/`.

## Project structure

```text
src/cleaning.py     the cleaning steps, one function each
src/plots.py        the figures in this README
src/main.py         command line entry point
tests/              unit tests and a check against the lab numbers
notebooks/          the lab, task by task, with saved outputs
data/               raw course file (gzipped)
reference/          the cleaned file provided with the lab, used as a cross-check
report/             the lab report as submitted
```

The two Airbnb reports have their own numbering, so this cover says "Lab Report 01".

The notebook was rebuilt from the code printed in the lab report and run again.

## Tests

```bash
pip install pytest ruff
ruff check .
pytest -q
```

The 18 tests cover the hand-calculated IQR limits, values exactly on a limit, empty results, missing files and columns, and the row counts and prices from the lab report.

**Cross-check with the provided file.** `reference/NYC_Airbnb_Cleaned_given.csv.gz` is the cleaned file provided with the lab. This pipeline reproduces it exactly: the same 44,331 rows and the same value in every cell. A test checks that.

## What I learned and limitations

- One pass of the IQR rule is not enough on skewed data: passes 2 to 4 removed 1,581 more rows.
- The standard deviation fell from $240 to $60, so the statistics now describe a typical listing instead of a few extreme ones.
- Listings above $277 are not all mistakes. Many are real expensive homes, so the clean file should not be used to study the luxury end of the market.
- Filling `reviews_per_month` with 0.72 gives never-reviewed listings a rate they do not have. Zero would also be a reasonable choice.
- Only `price` was checked for outliers. `minimum_nights` still goes up to 1,250.

## Data

New York City Airbnb Open Data (Inside Airbnb, shared on Kaggle as `AB_NYC_2019`), provided by the course. The MIT licence covers the code, not the data.

---

**Abdullah Haider** · 2025(S)-CYS-69 · Section B<br>
CYS-241L Artificial Intelligence · Instructor: Hafiz Muhammad Mubashar Imran<br>
Department of Cyber Security, University of Engineering and Technology (UET), Lahore<br>
Next lab: [machine learning on this data](https://github.com/Abdullah1018961/ai-lab-12-airbnb-machine-learning) · [All labs](https://github.com/Abdullah1018961/AI_ML_LAB_CYS_69)
