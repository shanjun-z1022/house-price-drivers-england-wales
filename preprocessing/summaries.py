"""Summary tables used in the exploratory data analysis."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd


def count_pct(s: pd.Series, sort_by_value: bool = False) -> pd.DataFrame:
    """Count and % of each distinct value, including missing values."""
    vc = s.value_counts(dropna=False)
    if sort_by_value:
        vc = vc.sort_index()
    out = vc.to_frame("n")
    out["pct"] = (vc / vc.sum() * 100).round(2)
    return out


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Count and % of missing values for each column, largest first."""
    out = df.isna().sum().to_frame("n_missing")
    out["pct"] = (out["n_missing"] / len(df) * 100).round(2)
    return out.sort_values("n_missing", ascending=False)


def missing_by_lad(
    df: pd.DataFrame, col: str = "numberrooms", name_col: str = "LAD23NM"
) -> pd.DataFrame:
    """Count and percentage of missing values in ``col`` for each local authority."""
    miss = df[col].isna()
    out: pd.DataFrame = (
        miss.groupby(df[name_col], observed=True)
        .agg(n_missing="sum", n_total="size", pct_missing="mean")
        .assign(pct_missing=lambda x: (x["pct_missing"] * 100).round(2))
        .sort_values("pct_missing", ascending=False)
    )
    return out


def _pct_missing(miss: pd.Series, by: pd.Series) -> pd.DataFrame:
    """Counts and % missing of ``miss`` for each level of ``by``."""
    g = cast(
        pd.DataFrame,
        miss.groupby(by, observed=True, dropna=False).agg(
            n="size", n_missing="sum", pct_missing="mean"
        ),
    )
    g["pct_missing"] = (g["pct_missing"] * 100).round(1)
    g.index = g.index.astype(str).rename("level")
    return g


def missing_numberrooms_profile(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """One table per feature: % missing numberrooms by each level of the feature."""
    miss = df["numberrooms"].isna()
    return {
        "year": _pct_missing(miss, df["year"]),
        "duration": _pct_missing(miss, df["duration"]),
        "propertytype": _pct_missing(miss, df["propertytype"]),
        "classt": _pct_missing(miss, df["classt"]),
        "CONSTRUCTION_AGE_BAND": _pct_missing(miss, df["CONSTRUCTION_AGE_BAND"]),
    }


def compare_periods(df: pd.DataFrame, split_year: int = 2008) -> pd.DataFrame:
    """
    Compare property mix and data quality before and from ``split_year``.

    Returns a table of percentages, means and medians, with a difference column.
    """
    period = pd.Series(
        np.where(
            df["year"] < split_year,
            f"{df['year'].min()}-{split_year - 1}",
            f"{split_year} onwards",
        ),
        index=df.index,
    )
    pt = df["propertytype"]

    # shares (in %)
    shares = pd.DataFrame(
        {
            "% detached": pt.eq("D"),
            "% semi-detached": pt.eq("S"),
            "% terraced": pt.eq("T"),
            "% flats": pt.eq("F"),
            "% leasehold": df["duration"].eq("L"),
            "% London (E09)": df["lad23cd"].str.startswith("E09"),
            "% missing numberrooms": df["numberrooms"].isna(),
            "% classt = 11": df["classt"].eq(11),
        }
    ).mul(100)
    shares = shares.groupby(period).mean().T

    # numeric characteristics (positive, finite values only)
    floor_per_room = (df["tfarea"] / df["numberrooms"]).replace(
        [np.inf, -np.inf], np.nan
    )
    num = pd.DataFrame(
        {
            "tfarea (m2)": df["tfarea"].where(df["tfarea"] > 0),
            "numberrooms": df["numberrooms"].where(df["numberrooms"] > 0),
            "floor area per room (m2)": floor_per_room,
            "current energy efficiency": df["CURRENT_ENERGY_EFFICIENCY"],
            "potential energy efficiency": df["POTENTIAL_ENERGY_EFFICIENCY"],
        }
    )
    stats = num.groupby(period).agg(["mean", "median"])
    stats.columns = stats.columns.map(": ".join)  # (column, statistic) -> label

    out = pd.concat([shares, stats.T]).round(1)
    out["difference"] = (out.iloc[:, 1] - out.iloc[:, 0]).round(1)
    return out


def price_by_lad(
    df: pd.DataFrame, code_col: str = "lad23cd", value_col: str = "priceper_w"
) -> pd.DataFrame:
    """Median and mean of ``value_col``, and number of sales, by local authority."""
    out = (
        df.groupby(code_col, observed=True)[value_col]
        .agg(median_priceper="median", mean_priceper="mean", n="size")
        .reset_index()
        .rename(columns={code_col: "LAD23CD"})
    )
    return out


# LAD23NM of each city (London is the set of London boroughs: ``is_london``)
CITY_LADS: dict[str, str] = {
    "Manchester": "Manchester",
    "Birmingham": "Birmingham",
    "Bristol": "Bristol, City of",
    "York": "York",
}


def city_labels(df: pd.DataFrame) -> pd.Series:
    """City name of each sale (London, Manchester, ...), or missing for others."""
    # np.select takes the first true condition, so London wins over the others
    conditions = [df["is_london"].astype(bool).to_numpy()]
    conditions += [(df["LAD23NM"] == lad).to_numpy() for lad in CITY_LADS.values()]
    choices = ["London", *CITY_LADS]
    label = pd.Series(
        np.select(conditions, choices, default=""), index=df.index, dtype="object"
    )
    return label.mask(label == "")  # sales outside the five cities -> missing


def median_by_city_year(df: pd.DataFrame, value_col: str = "price") -> pd.DataFrame:
    """Median of ``value_col`` per year (rows) and city (columns)."""
    city = city_labels(df)
    out = df.groupby([df["year"], city.rename("city")], observed=True)[value_col]
    return out.median().unstack("city")


def save_table(df: pd.DataFrame, path: Path | str) -> None:
    """
    Save a table to csv (parent folders are created).

    Used so that every table in the report is produced by code.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
