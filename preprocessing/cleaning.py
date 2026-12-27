"""
Cleaning functions: raw UCL linked dataset to prepared dataset.

All ``add_*``, ``parse_*``, ``impute_*``, ``winsorise`` and ``recalculate`` functions
modify the dataframe in place. ``clean_dataset`` runs them in order.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

SPLIT_YEAR = 2008

# Winsorising quantiles (lower, upper), computed on observed positive values.
QUANTILES: dict[str, tuple[float, float]] = {
    "tfarea": (0.001, 0.9999),
    "numberrooms": (0.0, 0.9999),
    "priceper": (0.01, 0.9999),
}
MIN_ALLOWED: dict[str, float] = {"numberrooms": 1}  # a dwelling has >= 1 room

# EPC energy efficiency bands.
# Source: ONS, Energy efficiency of housing in England and Wales: 2024
BANDS = pd.DataFrame(
    {
        "band": list("ABCDEFG"),
        "min_score": [92, 81, 69, 55, 39, 21, 1],
        "max_score": [np.inf, 91, 80, 68, 54, 38, 20],
    }
)

# Construction age bands (chronological) and the edges used for plain years.
AGE_ORDER = [
    "before 1900",
    "1900-1929",
    "1930-1949",
    "1950-1966",
    "1967-1975",
    "1976-1982",
    "1983-1990",
    "1991-1995",
    "1996-2002",
    "2003-2006",
    "2007 onwards",
]
AGE_EDGES = [
    -np.inf,
    1899,
    1929,
    1949,
    1966,
    1975,
    1982,
    1990,
    1995,
    2002,
    2006,
    np.inf,
]
LABEL_MAP = {label: label for label in AGE_ORDER} | {
    "2007-2011": "2007 onwards",  # collapse the later bands
    "2012 onwards": "2007 onwards",
}

# Rooms are grouped because the relationship with price per m2 is not monotonic.
ROOM_BINS = [0, 1, 2, 3, 6, 9, 13, np.inf]
ROOM_LABELS = ["1", "2", "3", "4-6", "7-9", "10-13", "14+"]


def add_lad_names(
    df: pd.DataFrame, bounds: pd.DataFrame, code_col: str = "lad23cd"
) -> None:
    """
    Add the local authority name and a London flag to ``df`` (in place).

    London boroughs have ONS codes starting with ``E09``. Rows whose code is not in
    ``bounds`` get a missing name.
    """
    lookup = bounds.set_index("LAD23CD")["LAD23NM"]
    df["LAD23NM"] = df[code_col].map(lookup)
    df["is_london"] = df[code_col].str.startswith("E09")


def parse_transfer_date(df: pd.DataFrame) -> None:
    """Convert ``dateoftransfer`` to datetime (in place)."""
    df["dateoftransfer"] = pd.to_datetime(df["dateoftransfer"])


def add_period_flag(
    df: pd.DataFrame, split_year: int = SPLIT_YEAR, year_col: str = "year"
) -> None:
    """
    Flag sales before or from ``split_year`` (in place).

    Adds ``post_<split_year>`` (0/1) and ``period`` (labelled category). Sales in
    ``split_year`` count as the later period.
    """
    before = df[year_col] < split_year
    first = f"{df[year_col].min()}-{split_year - 1}"
    second = f"{split_year} onwards"
    df[f"post_{split_year}"] = (~before).astype("int8")
    df["period"] = pd.Categorical(
        np.where(before, first, second), categories=[first, second]
    )


def impute_zeros(
    df: pd.DataFrame, cols: tuple[str, ...] = ("tfarea", "numberrooms")
) -> None:
    """
    Treat zeros as missing and mean-impute (in place).

    Adds ``<col>_imputed`` and a 0/1 ``<col>_missing`` indicator, which is 1 for
    originally missing values and for zeros.
    """
    for c in cols:
        s = df[c].replace([np.inf, -np.inf], np.nan)
        s = s.mask(s <= 0)
        df[f"{c}_missing"] = s.isna().astype("int8")
        imputer = SimpleImputer(strategy="mean")
        df[f"{c}_imputed"] = imputer.fit_transform(s.to_frame())[:, 0]


def winsorise(
    df: pd.DataFrame, quantiles: dict[str, tuple[float, float]] = QUANTILES
) -> pd.DataFrame:
    """
    Winsorise columns at quantiles of their observed values (in place).

    Adds ``<col>_w`` and returns the limits used. Imputed columns use their
    ``<col>_imputed`` values, with limits computed on the observed values only.
    """
    rows = {}
    for col, (q_lo, q_hi) in quantiles.items():
        if f"{col}_imputed" in df:
            source = df[f"{col}_imputed"]
            observed = source[df[f"{col}_missing"] == 0]
        else:  # priceper: positive finite values
            source = df[col].replace([np.inf, -np.inf], np.nan)
            observed = source[source > 0]
        lo = max(cast(float, observed.quantile(q_lo)), MIN_ALLOWED.get(col, -np.inf))
        hi = cast(float, observed.quantile(q_hi))
        df[f"{col}_w"] = source.clip(lo, hi)
        changed = (source < lo) | (source > hi)
        rows[col] = {
            "lower": lo,
            "upper": hi,
            "pct_changed": round(changed.mean() * 100, 3),
        }
    return pd.DataFrame(rows).T


def recalculate(df: pd.DataFrame, limits: pd.DataFrame) -> None:
    """
    Recompute ratios from the winsorised components (in place).

    ``priceper_w`` is price / tfarea_w, clipped to the price per m2 limits.
    ``floor_per_room_w`` is tfarea_w / numberrooms_w.
    """
    ratio = df["price"].where(df["price"] > 0) / df["tfarea_w"]
    lower = cast(float, limits.loc["priceper", "lower"])
    upper = cast(float, limits.loc["priceper", "upper"])
    df["priceper_w"] = ratio.clip(lower, upper)
    df["floor_per_room_w"] = df["tfarea_w"] / df["numberrooms_w"]


def assign_energy_bands(df: pd.DataFrame, bands: pd.DataFrame = BANDS) -> None:
    """
    Add CURRENT_ENERGY_BAND and POTENTIAL_ENERGY_BAND (in place).

    Bands are ordered categories from G (least efficient) to A (most efficient). Scores
    below 1 are not in any band and get a missing band.
    """
    order = bands.sort_values("min_score")
    edges = [0, *order["max_score"]]  # (0, 20], (20, 38], ... (91, inf]
    labels = order["band"].tolist()  # G, F, E, D, C, B, A
    pairs = {
        "CURRENT_ENERGY_EFFICIENCY": "CURRENT_ENERGY_BAND",
        "POTENTIAL_ENERGY_EFFICIENCY": "POTENTIAL_ENERGY_BAND",
    }
    for score_col, band_col in pairs.items():
        df[band_col] = pd.cut(df[score_col], bins=edges, labels=labels)


def clean_age_band(s: pd.Series, last_year: int = 2024) -> pd.Series:
    """
    Map CONSTRUCTION_AGE_BAND to mutually exclusive bands.

    - The 'England and Wales: ' prefix is removed.
    - '2007-2011' and '2012 onwards' are merged into '2007 onwards'.
    - Plain years (e.g. '2018') are assigned to their band; years after
      ``last_year`` are invalid.
    - 'NO DATA!', 'INVALID!' and missing values become NA.
    """
    band = (
        s.astype("string")
        .str.replace(r"^England and Wales:\s*", "", regex=True)
        .str.strip()
    )
    from_label = band.map(LABEL_MAP).astype("object")

    plain_year = band.where(band.str.fullmatch(r"\d{4}", na=False))
    year = pd.to_numeric(plain_year, errors="coerce")
    year = year.where(year <= last_year)
    from_year = pd.cut(year, bins=AGE_EDGES, labels=AGE_ORDER).astype("object")

    out = from_label.where(from_label.notna(), from_year)
    return pd.Series(
        pd.Categorical(out, categories=AGE_ORDER, ordered=True), index=s.index
    )


def add_age_band_clean(df: pd.DataFrame) -> None:
    """Add ``CONSTRUCTION_AGE_BAND_clean`` (in place)."""
    df["CONSTRUCTION_AGE_BAND_clean"] = clean_age_band(df["CONSTRUCTION_AGE_BAND"])


def add_rooms_group(df: pd.DataFrame) -> None:
    """
    Add ``rooms_group``: observed rooms grouped into bands (in place).

    Rooms are the winsorised value, rounded to a whole number. Rows whose number of
    rooms was missing (and so imputed) get the level ``"Missing"``;
    ``numberrooms_missing`` stays available as the indicator.
    """
    rooms = df["numberrooms_w"].where(df["numberrooms_missing"] == 0).round()
    group = pd.cut(rooms, bins=ROOM_BINS, labels=ROOM_LABELS)
    df["rooms_group"] = group.cat.add_categories("Missing").fillna("Missing")


def clean_dataset(df: pd.DataFrame, bounds: pd.DataFrame) -> pd.DataFrame:
    """
    Run all cleaning steps in order (in place).

    Returns
    -------
    pd.DataFrame
        The winsorising limits used and the share of values changed.
    """
    add_lad_names(df, bounds)
    parse_transfer_date(df)
    add_period_flag(df)
    impute_zeros(df)
    limits = winsorise(df)
    recalculate(df, limits)
    assign_energy_bands(df)
    add_age_band_clean(df)
    add_rooms_group(df)
    return limits
