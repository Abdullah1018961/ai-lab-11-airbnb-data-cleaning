"""Figures for the README, drawn from the raw and cleaned tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cleaning import CleaningResult, missing_counts

TEAL, INDIGO, AMBER, RED, SLATE = "#0f766e", "#4f46e5", "#f59e0b", "#ef4444", "#64748b"
INK = "#1e293b"
BOROUGH_COLOURS = {
    "Manhattan": INDIGO,
    "Brooklyn": TEAL,
    "Queens": AMBER,
    "Bronx": RED,
    "Staten Island": SLATE,
}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#cbd5e1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "xtick.color": SLATE,
        "ytick.color": SLATE,
    }
)


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_before_after(raw: pd.DataFrame, result: CleaningResult, path: Path) -> Path:
    """Price histograms before and after cleaning on one shared price axis."""
    shown_max = 1000
    bins = np.arange(0, shown_max + 1, 20)
    limit = result.passes[-1].high
    hidden = int((raw["price"] > shown_max).sum())
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, sharey=True)
    panels = [
        (axes[0], raw["price"], SLATE, "Raw file"),
        (axes[1], result.data["price"], TEAL, "After cleaning"),
    ]
    for ax, prices, colour, label in panels:
        ax.hist(prices[prices <= shown_max], bins=bins, color=colour, edgecolor="white", lw=0.6)
        ax.axvline(limit, color=RED, ls="--", lw=1.4)
        ax.set_title(f"{label}: {len(prices):,} listings")
        ax.set_ylabel("Listings")
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
        ax.text(
            0.98,
            0.86,
            f"mean ${prices.mean():.2f}\nstd ${prices.std():.2f}\nmax ${prices.max():,}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            linespacing=1.5,
        )
    axes[0].text(limit + 8, axes[0].get_ylim()[1] * 0.88, f"final upper limit ${limit:.1f}")
    axes[0].text(
        0.98,
        0.3,
        f"{hidden} listings above ${shown_max:,} are off the chart",
        transform=axes[0].transAxes,
        ha="right",
        color=SLATE,
        fontsize=9,
    )
    axes[1].set_xlabel("Nightly price (US dollars, $20 bins)")
    axes[1].set_xlim(0, shown_max)
    fig.tight_layout()
    return _save(fig, path)


def plot_iqr_passes(result: CleaningResult, path: Path) -> Path:
    """Rows removed and upper price limit for every pass of the IQR rule."""
    numbers = [f"Pass {p.number}" for p in result.passes]
    removed = [p.removed for p in result.passes]
    limits = [p.high for p in result.passes]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    bars = axes[0].bar(numbers, removed, color=TEAL, width=0.6)
    axes[0].bar_label(bars, labels=[f"{count:,}" for count in removed], padding=3)
    axes[0].set_title("Rows removed")
    axes[1].plot(numbers, limits, color=INDIGO, marker="o", lw=2)
    for x, limit in enumerate(limits):
        axes[1].annotate(f"${limit:g}", (x, limit), xytext=(6, 8), textcoords="offset points")
    axes[1].set_title("Upper price limit")
    axes[1].set_ylim(250, 350)
    axes[1].yaxis.set_major_formatter(lambda value, _: f"${value:.0f}")
    axes[1].margins(x=0.12)
    axes[0].margins(y=0.15)
    axes[0].yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    fig.tight_layout()
    return _save(fig, path)


def plot_missing(raw: pd.DataFrame, path: Path) -> Path:
    """Missing cells per column in the raw file."""
    counts = missing_counts(raw).sort_values()
    fig, ax = plt.subplots(figsize=(8, 2.6))
    bars = ax.barh(counts.index, counts, color=TEAL, height=0.6)
    ax.bar_label(bars, labels=[f"{count:,}" for count in counts], padding=4)
    ax.set_title("Missing values per column (raw file)")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    ax.margins(x=0.12)
    return _save(fig, path)


def plot_room_and_borough(clean: pd.DataFrame, path: Path) -> Path:
    """Average cleaned price by room type and by borough."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
    for ax, column, title in (
        (axes[0], "room_type", "Average price by room type"),
        (axes[1], "neighbourhood_group", "Average price by borough"),
    ):
        means = clean.groupby(column)["price"].mean().sort_values()
        bars = ax.barh(means.index, means, color=TEAL, height=0.6)
        ax.bar_label(bars, labels=[f"${mean:.0f}" for mean in means], padding=4)
        ax.set_title(title)
        ax.xaxis.set_major_formatter(lambda value, _: f"${value:.0f}")
        ax.margins(x=0.12)
    fig.tight_layout()
    return _save(fig, path)


def plot_map(clean: pd.DataFrame, path: Path) -> Path:
    """Listing locations coloured by borough (same 8,000-row sample as the lab)."""
    sample = clean.sample(min(8000, len(clean)), random_state=42)
    fig, ax = plt.subplots(figsize=(8, 6.6))
    for borough, colour in BOROUGH_COLOURS.items():
        part = sample[sample["neighbourhood_group"] == borough]
        ax.scatter(
            part["longitude"], part["latitude"], s=5, color=colour, linewidths=0, label=borough
        )
    ax.legend(loc="upper left", markerscale=4, frameon=False, fontsize=11)
    ax.set_title(f"Cleaned listings by borough (random sample of {len(sample):,})")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect(1.32)
    return _save(fig, path)


def save_all(raw: pd.DataFrame, result: CleaningResult, folder: str | Path) -> list[Path]:
    """Write every figure into `folder` and return the paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return [
        plot_before_after(raw, result, folder / "price_before_after.png"),
        plot_iqr_passes(result, folder / "iqr_passes.png"),
        plot_missing(raw, folder / "missing_values.png"),
        plot_room_and_borough(result.data, folder / "price_by_group.png"),
        plot_map(result.data, folder / "listing_map.png"),
    ]
