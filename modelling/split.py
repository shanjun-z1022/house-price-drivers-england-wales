"""ID-based train/test split."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def create_sample_split(
    df: pd.DataFrame, id_column: str, training_frac: float = 0.8
) -> pd.DataFrame:
    """
    Create a sample split based on an ID column.

    The split is deterministic: the same ID always lands in the same sample, so it
    does not depend on row order or a random seed.

    Parameters
    ----------
    df
        Data to split.
    id_column
        Name of the ID column.
    training_frac
        Fraction to use for training, by default 0.8.

    Returns
    -------
    pd.DataFrame
        ``df`` with a ``sample`` column containing "train" or "test".
    """
    if df[id_column].dtype == np.int64:
        modulo = df[id_column] % 100
    else:
        modulo = df[id_column].apply(
            lambda x: int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 100
        )

    df["sample"] = np.where(modulo < training_frac * 100, "train", "test")

    return df
