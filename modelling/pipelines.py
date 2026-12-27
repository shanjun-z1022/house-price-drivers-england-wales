"""Estimator pipelines (feature engineering + model) for the GLM and LGBM."""

from __future__ import annotations

from typing import Literal

from glum import GeneralizedLinearRegressor
from lightgbm import LGBMRegressor
from sklearn.pipeline import Pipeline

from feature_engineering import make_preprocessor

RANDOM_STATE = 1209

# Fixed (not tuned) regularisation of LightGBM's categorical splits. Local
# authorities with few sales (e.g. City of London) otherwise get noisy effects:
# cat_smooth shrinks a rare category's statistic towards the mean, and
# min_data_per_group requires enough observations per category group.
LGBM_FIXED = {"cat_smooth": 50.0, "min_data_per_group": 200}


def make_glm_pipeline(
    spline: bool = False, alpha: float = 1e-4, l1_ratio: float = 0.0
) -> Pipeline:
    """
    Gamma GLM with log link and elastic-net penalty.

    The target (price per m2) is strictly positive and right-skewed, so a gamma deviance
    loss with a log link is used. ``spline=True`` swaps in spline bases for year and
    number of rooms.
    """
    glm = GeneralizedLinearRegressor(
        family="gamma",
        link="log",
        alpha=alpha,
        l1_ratio=l1_ratio,
        fit_intercept=True,
    )
    kind: Literal["glm", "glm_spline"] = "glm_spline" if spline else "glm"
    return Pipeline([("prep", make_preprocessor(kind)), ("model", glm)])


def make_lgbm_pipeline(**params: float) -> Pipeline:
    """LGBM with gamma objective (log link internally), fixed random_state."""
    lgbm = LGBMRegressor(
        objective="gamma",
        random_state=RANDOM_STATE,
        verbose=-1,
        **LGBM_FIXED,
        **params,
    )
    return Pipeline([("prep", make_preprocessor("lgbm")), ("model", lgbm)])
