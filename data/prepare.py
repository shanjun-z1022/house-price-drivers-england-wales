"""
Build the prepared dataset used for modelling: data/prepared_v1.parquet.

Run from the project root to rebuild it from the raw download::

    python -m data.prepare
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data.load_data import load, load_lad_names
from preprocessing.cleaning import clean_dataset

OUT_PATH = Path(__file__).resolve().parent / "prepared_v1.parquet"

# Columns kept in the prepared dataset (identifier, target, features, flags).
PREPARED_COLUMNS = [
    "transactionid",
    "year",
    "dateoftransfer",
    "period",
    "post_2008",
    "priceper_w",  # target
    "price",
    "propertytype",
    "duration",
    "lad23cd",
    "LAD23NM",
    "is_london",
    "rooms_group",
    "numberrooms_w",
    "numberrooms_missing",
    "tfarea_w",
    "tfarea_missing",
    "CURRENT_ENERGY_BAND",
    "POTENTIAL_ENERGY_BAND",
    "CONSTRUCTION_AGE_BAND_clean",
    "classt",
]


def prepare_dataset(nrows: int | None = None) -> pd.DataFrame:
    """
    Raw UCL data to prepared dataset (deterministic, no random steps).

    Parameters
    ----------
    nrows
        Rows to read per raw CSV. Use a small number for quick tests only; the
        winsorising limits then differ from the full-data limits.
    """
    df = load(nrows=nrows)
    clean_dataset(df, load_lad_names())  # names only: no geometry needed
    return df[PREPARED_COLUMNS]


def save_prepared(df: pd.DataFrame, path: Path = OUT_PATH) -> Path:
    """Write the prepared columns of ``df`` to parquet."""
    df[PREPARED_COLUMNS].to_parquet(path, index=False, compression="zstd")
    return path


if __name__ == "__main__":
    print("Saved", save_prepared(prepare_dataset()))
