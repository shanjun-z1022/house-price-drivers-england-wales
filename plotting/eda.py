"""
Plotting functions for the exploratory data analysis.

Every plot function accepts ``save_path``: if given, the figure is saved there (parent
folders are created) before it is shown, so that every figure in the report is produced
by code.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from plotting._layout import tidy_layout
from preprocessing.summaries import missing_by_lad

LOG_COLS = {"tfarea", "priceper", "floor_per_room"}
# Original authors' (Chi and Dennett) thresholds, for reference only.
# Source: https://reshare.ukdataservice.ac.uk/854942/
REF_LINES: dict[str, tuple[float | None, float | None]] = {
    "tfarea": (9, 974),
    "priceper": (200, 50_000),
    "floor_per_room": (6.51, 100),
    "numberrooms": (0, 20),
}


def _finish(fig: Figure, save_path: Path | str | None) -> None:
    """Save the figure if a path is given, then show it."""
    tidy_layout(fig, tight=False)  # only adds room when there is a main title
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_target_distribution(
    df: pd.DataFrame,
    col: str = "priceper",
    bins: int = 100,
    clip_quantiles: tuple[float, float] | None = None,
    save_path: Path | str | None = None,
) -> None:
    """
    Plot the distribution of the target on a linear and a log10 scale.

    Parameters
    ----------
    col
        Target column (``priceper`` raw, or ``priceper_w`` winsorised).
    clip_quantiles
        If given, the linear panel is clipped at these quantiles so the long tail
        does not squash the histogram. Not needed for winsorised columns.
    """
    s = pd.to_numeric(df[col], errors="coerce")
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    s = s[s > 0]

    shown = s
    left_title = f"{col} (n = {len(s):,})"
    if clip_quantiles is not None:
        lo, hi = s.quantile(list(clip_quantiles))
        shown = s.clip(lo, hi)
        left_title = (
            f"{col} (clipped at {clip_quantiles[0]:.0%}/{clip_quantiles[1]:.0%} "
            "quantiles)"
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(shown, bins=bins)
    axes[0].set(title=left_title, xlabel="£ per m²", ylabel="Number of sales")
    axes[1].hist(np.log10(s), bins=bins)
    axes[1].set(
        title=f"{col} (log10 scale, all positive values)",
        xlabel="log10(£ per m²)",
        ylabel="Number of sales",
    )
    plt.tight_layout()
    _finish(fig, save_path)


def plot_missing_by_lad(
    df: pd.DataFrame,
    col: str = "numberrooms",
    name_col: str = "LAD23NM",
    top_n: int = 50,
    save_path: Path | str | None = None,
) -> pd.DataFrame:
    """
    Plot the % of missing ``col`` by LAD.

    Left panel: the ``top_n`` LADs with the highest % missing.
    Right panel: histogram of % missing across all LADs.
    """
    stats = missing_by_lad(df, col, name_col)

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [2, 1]}
    )
    stats["pct_missing"].head(top_n).iloc[::-1].plot.barh(ax=axes[0])
    axes[0].set(
        title=f"% missing {col}: top {top_n} LADs", xlabel="% missing", ylabel=""
    )
    axes[1].hist(stats["pct_missing"], bins=40)
    axes[1].set(
        title=f"% missing {col} across all LADs",
        xlabel="% missing",
        ylabel="Number of LADs",
    )
    plt.tight_layout()
    _finish(fig, save_path)
    return stats


def plot_linkage_quality(
    df: pd.DataFrame, save_path: Path | str | None = None
) -> pd.DataFrame:
    """
    Plot linked sales and the share of one-to-one links (classt == 11) by year.

    Returns
    -------
    pd.DataFrame
        Table with the number of linked sales and % classt == 11 by year.
    """
    out = pd.DataFrame(
        {
            "n_linked": df.groupby("year").size(),
            "pct_classt_11": (df["classt"] == 11).groupby(df["year"]).mean() * 100,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(out.index, out["n_linked"])
    axes[0].set(title="Linked sales per year", xlabel="Year", ylabel="Number of sales")
    axes[1].plot(out.index, out["pct_classt_11"], marker="o")
    axes[1].set(
        title="% one-to-one links (classt = 11)",
        xlabel="Year",
        ylabel="% of linked sales",
        ylim=(0, 100),
    )
    plt.tight_layout()
    _finish(fig, save_path)
    return out


def build_series(df: pd.DataFrame, cols: list[str]) -> dict[str, pd.Series]:
    """Series to plot (finite values only), creating ``floor_per_room`` if needed."""
    out = {}
    for c in cols:
        if c == "floor_per_room" and c not in df.columns:
            out[c] = df["tfarea"] / df["numberrooms"]
        else:
            out[c] = df[c]
    return {k: v.replace([np.inf, -np.inf], np.nan).dropna() for k, v in out.items()}


def box_stats(
    s: pd.Series, n_fliers: int = 3000, seed: int = 0
) -> tuple[dict[str, float | np.ndarray], float]:
    """Boxplot statistics from the full data, and the % of points beyond whiskers."""
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outside = s[(s < lo) | (s > hi)]
    inside = s[(s >= lo) & (s <= hi)]
    fliers = outside.sample(min(n_fliers, len(outside)), random_state=seed)
    fliers_arr = np.append(fliers.to_numpy(), [s.min(), s.max()])  # show extremes
    stats = dict(
        med=med,
        q1=q1,
        q3=q3,
        whislo=inside.min(),
        whishi=inside.max(),
        fliers=fliers_arr,
    )
    return stats, len(outside) / len(s) * 100


def plot_boxplots(
    df: pd.DataFrame, cols: list[str], save_path: Path | str | None = None
) -> pd.DataFrame:
    """
    One boxplot per variable (log scale for strictly positive, skewed ones).

    The dashed red lines are the original authors' thresholds. Returns a table of
    quantiles (min, 0.01%, 0.1%, ..., 99.99%, max) to help choose winsorising limits.
    """
    series = build_series(df, cols)
    fig, axes = plt.subplots(1, len(series), figsize=(3.2 * len(series), 6))
    for ax, (name, s) in zip(np.atleast_1d(axes), series.items()):
        if name in LOG_COLS:
            s = s[s > 0]
            ax.set_yscale("log")
        stats, pct_out = box_stats(s)
        ax.bxp(
            [stats],
            flierprops=dict(marker=".", markersize=2, alpha=0.3),
            showfliers=True,
        )
        for ref in REF_LINES.get(name, ()):
            if ref is not None:
                ax.axhline(ref, color="red", ls="--", lw=0.8)
        ax.set_title(f"{name}\n{pct_out:.1f}% beyond whiskers", fontsize=10)
        ax.set_xticks([])
    plt.tight_layout()
    _finish(fig, save_path)

    qs = [0, 0.0001, 0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999, 0.9999, 0.99999, 1]
    return pd.DataFrame({k: v.quantile(qs) for k, v in series.items()}).T.round(2)


def plot_price_map(
    stats: pd.DataFrame,
    bounds: gpd.GeoDataFrame,
    value: str = "median_priceper",
    london_only: bool = False,
    save_path: Path | str | None = None,
) -> None:
    """Choropleth of price per square metre by local authority."""
    shapes = bounds.merge(stats, on="LAD23CD", how="inner")
    if london_only:
        shapes = shapes[shapes["LAD23CD"].str.startswith("E09")]

    fig, ax = plt.subplots(figsize=(10, 10))
    shapes.plot(
        column=value,
        cmap="viridis",
        legend=True,
        legend_kwds={"label": f"{value} (£ per m²)", "shrink": 0.6},
        vmax=shapes[value].quantile(0.98),
        linewidth=0.2,
        edgecolor="white",
        ax=ax,
    )
    if london_only:  # label each borough
        for _, row in shapes.iterrows():
            x, y = row.geometry.representative_point().coords[0]
            ax.annotate(row["LAD23NM"], (x, y), ha="center", fontsize=6)
    ax.set_title(f"{value} by local authority")
    ax.set_axis_off()
    _finish(fig, save_path)


def plot_priceper_by_feature(
    df: pd.DataFrame,
    detrend: bool = False,
    save_path: Path | str | None = None,
) -> None:
    """
    Median priceper_w by year; mean priceper_w by each candidate feature.

    Parameters
    ----------
    detrend
        If True, divide priceper_w by that year's median first, so the strong
        nominal price trend over time does not drive the comparison.
    """
    y = df["priceper_w"]
    if detrend:
        y = y / y.groupby(df["year"]).transform("median")
    y = y.dropna()
    d = df.loc[y.index]

    keys = {
        "year": d["year"],
        "propertytype": d["propertytype"],
        "duration": d["duration"],
        "numberrooms": d["numberrooms_w"].where(d["numberrooms_missing"] == 0).round(),
        "CURRENT_ENERGY_BAND": d["CURRENT_ENERGY_BAND"],
        "POTENTIAL_ENERGY_BAND": d["POTENTIAL_ENERGY_BAND"],
        "CONSTRUCTION_AGE_BAND": d["CONSTRUCTION_AGE_BAND_clean"],
    }

    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    for ax, (name, key) in zip(axes.ravel(), keys.items()):
        stat = "median" if name == "year" else "mean"
        result = y.groupby(key, observed=True).agg(stat)
        colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(result)))
        ax.bar(result.index.astype(str), result.values, color=colors)
        ax.set_title(f"{stat} priceper_w by {name}", fontsize=10)
        ax.set_ylabel("£ per m²" if not detrend else "relative to year median")
        ax.tick_params(axis="x", rotation=90)
    axes.ravel()[-1].axis("off")  # 7 charts on a 2x4 grid
    plt.tight_layout()
    _finish(fig, save_path)


def plot_price_vs_size(
    df: pd.DataFrame,
    n_bins: int = 50,
    sample: int = 1_000_000,
    save_path: Path | str | None = None,
) -> float:
    """
    Median price by floor area and by number of rooms; returns the size elasticity.

    The elasticity is the slope of log(price) on log(tfarea_w). A value of 1 means price
    rises in proportion to floor area (constant price per m2); below 1 means price per
    m2 falls as homes get larger.
    """
    d = df[["price", "tfarea_w", "numberrooms_w", "numberrooms_missing"]]
    d = d[d["price"] > 0].dropna(subset=["tfarea_w"])

    bins = pd.qcut(d["tfarea_w"], n_bins, duplicates="drop")
    by_area = d.groupby(bins, observed=True).agg(
        tfarea=("tfarea_w", "mean"), price=("price", "median")
    )
    observed = d[d["numberrooms_missing"] == 0]
    rooms = observed["numberrooms_w"].round()
    by_rooms = observed.groupby(rooms, observed=True)["price"].median()

    s = d.sample(min(sample, len(d)), random_state=0)
    slope, _ = np.polyfit(np.log(s["tfarea_w"]), np.log(s["price"]), 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(by_area["tfarea"], by_area["price"], marker="o", markersize=3)
    axes[0].set(
        xscale="log",
        yscale="log",
        title=f"Median price by floor area (elasticity = {slope:.2f})",
        xlabel="Floor area, tfarea_w (m², log)",
        ylabel="Median price (£, log)",
    )
    axes[1].plot(by_rooms.index, by_rooms.values, marker="o")
    axes[1].set(
        yscale="log",
        title="Median price by number of rooms (observed values)",
        xlabel="numberrooms_w",
        ylabel="Median price (£, log)",
    )
    plt.tight_layout()
    _finish(fig, save_path)
    return float(slope)
