"""Feature definitions and preprocessing pipelines for the GLM and LGBM."""

from __future__ import annotations

from typing import Any, Literal

from dask_ml.preprocessing import Categorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from feature_engineering.transformers import SimpleMinMaxScaler

TARGET = "priceper_w"

# tfarea and floor_per_room are excluded: they enter the target mechanically.
CATEGORICAL = [
    "propertytype",
    "duration",
    "LAD23NM",  # local authority name (the code lad23cd is equivalent)
    "CURRENT_ENERGY_BAND",
    "POTENTIAL_ENERGY_BAND",
    "CONSTRUCTION_AGE_BAND_clean",
]
# is_london is not a feature: it is a function of the local authority (redundant)
# post_2008 is not a feature either: the 2008 break is a sensitivity analysis
# (model_training.py --sample post2008)
# rooms_group is not a feature: it duplicates numberrooms_w (and its "Missing"
# level duplicates numberrooms_missing), which makes the GLM redundant
NUMERIC = ["year", "numberrooms_w", "numberrooms_missing"]
FEATURES = NUMERIC + CATEGORICAL

# Columns that get a spline basis in the spline GLM
SPLINE_COLS = ["year", "numberrooms_w"]
FLAGS = ["numberrooms_missing"]

# Numeric columns with only a few distinct values: profiles use observed values
DISCRETE = ["year"] + FLAGS

Kind = Literal["glm", "glm_spline", "lgbm"]


def make_preprocessor(kind: Kind) -> Any:
    """
    Build the feature-engineering step.

    ``glm``: year (fixed effects) and all categoricals are one-hot encoded
    (``drop="first"``); the remaining numerics are min-max scaled.

    ``glm_spline``: year and number of rooms get a min-max scale followed by a cubic
    spline basis (quantile knots), so effects can be non-linear and non-monotone. The
    categoricals are one-hot encoded.

    ``lgbm``: categoricals become pandas ``category`` dtype (native LightGBM handling);
    numerics pass through, as trees need no scaling.
    """
    if kind == "lgbm":
        return Categorizer(columns=CATEGORICAL)

    onehot = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=True)
    if kind == "glm":
        return ColumnTransformer(
            [
                ("cat", onehot, ["year"] + CATEGORICAL),
                ("num", SimpleMinMaxScaler(), ["numberrooms_w"] + FLAGS),
            ]
        )

    spline = Pipeline(
        [
            ("scale", SimpleMinMaxScaler()),
            ("spline", SplineTransformer(include_bias=False, knots="quantile")),
        ]
    )
    return ColumnTransformer(
        [
            ("spline", spline, SPLINE_COLS),
            ("cat", onehot, CATEGORICAL),
            ("flags", "passthrough", FLAGS),
        ]
    )
