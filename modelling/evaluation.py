"""Evaluation metrics and dalex-based interpretation helpers."""

from __future__ import annotations

from typing import Any, cast

import dalex as dx
import numpy as np
import pandas as pd
from glum import TweedieDistribution
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from feature_engineering.pipelines import DISCRETE
from modelling.pipelines import RANDOM_STATE


def evaluate_predictions(
    df: pd.DataFrame,
    outcome_column: str,
    *,
    preds_column: str | None = None,
    model: Any = None,
    tweedie_power: float = 2.0,
    exposure_column: str | None = None,
) -> pd.DataFrame:
    """
    Evaluate predictions against actual outcomes.

    Parameters
    ----------
    df
        Evaluation data (features and outcome; predictions if ``preds_column``).
    outcome_column
        Name of the outcome column.
    preds_column
        Name of a column of pre-computed predictions.
    model
        Fitted model to predict from, used if ``preds_column`` is not given.
    tweedie_power
        Tweedie power for the deviance; 2 is the gamma distribution.
    exposure_column
        Optional column of weights (for example exposures); unweighted if None.

    Returns
    -------
    pd.DataFrame
        One column of metrics: mean prediction, mean outcome, relative bias,
        MSE, RMSE, MAE, deviance (per unit weight) and deviance explained (D2),
        the deviance reduction relative to predicting the (weighted) mean outcome.
        There is no Gini: observations are not ranked.
    """
    if preds_column is None and model is None:
        raise ValueError("Provide either preds_column or a fitted model.")

    preds = df[preds_column] if preds_column is not None else model.predict(df)
    actual = df[outcome_column]
    weights = df[exposure_column] if exposure_column else np.ones(len(df))
    dist = TweedieDistribution(tweedie_power)

    evals: dict[str, float] = {}
    evals["mean_preds"] = np.average(preds, weights=weights)
    evals["mean_outcome"] = np.average(actual, weights=weights)
    evals["bias"] = (evals["mean_preds"] - evals["mean_outcome"]) / evals[
        "mean_outcome"
    ]
    evals["mse"] = np.average((preds - actual) ** 2, weights=weights)
    evals["rmse"] = np.sqrt(evals["mse"])
    evals["mae"] = np.average(np.abs(preds - actual), weights=weights)
    evals["deviance"] = dist.deviance(actual, preds, sample_weight=weights) / np.sum(
        weights
    )
    null_dev = dist.deviance(
        actual,
        np.full(len(actual), evals["mean_outcome"]),
        sample_weight=weights,
    ) / np.sum(weights)
    evals["d2"] = 1 - evals["deviance"] / null_dev
    return pd.DataFrame(evals, index=[0]).T


def make_explainer(model: Any, X: pd.DataFrame, y: pd.Series, label: str) -> Any:
    """Wrap a fitted pipeline in a dalex Explainer."""
    return dx.Explainer(model, X, y, label=label, verbose=False)


def top_features(explainer: Any, n: int = 5, random_state: int = 1209) -> pd.DataFrame:
    """Permutation importance (loss: RMSE) on original features, ranked."""
    parts = explainer.model_parts(random_state=random_state)
    imp: pd.DataFrame = parts.result
    imp = imp[~imp["variable"].isin(["_full_model_", "_baseline_"])]
    ranked = cast(
        pd.DataFrame, imp.groupby("variable", as_index=False)["dropout_loss"].mean()
    )
    return ranked.sort_values("dropout_loss", ascending=False).reset_index(drop=True)


# Rows used per profile. Dalex's default (300) is too few for features with many
# levels such as the 361 local authorities (most levels would not appear at all).
PROFILE_ROWS = 3000
# Quantile grid points for continuous numeric variables (as dalex's default)
GRID_POINTS = 101


def _profiles(explainer: Any, variables: list[str], kind: str) -> pd.DataFrame:
    """
    Dalex profiles (``kind``: "partial" or "accumulated") as one tidy frame.

    Dalex only profiles numerical variables by default, so categorical variables (and
    discrete numeric ones such as year and the 0/1 flags) are profiled in a second call
    over their observed values. Using a continuous grid for them would create impossible
    values (e.g. year 2003.4) that one-hot encoders ignore.
    """
    data = explainer.data
    cats = [v for v in variables if not pd.api.types.is_numeric_dtype(data[v])]
    nums = [v for v in variables if v not in cats]
    # Explicit grid for EVERY numeric variable: dalex profiles only the variables
    # that appear in ``variable_splits`` once it is given, so a partial dict would
    # silently drop the others (e.g. numberrooms_w next to year).
    # Discrete variables use their observed values; continuous ones a quantile grid.
    splits = {}
    for v in nums:
        if v in DISCRETE:
            splits[v] = sorted(data[v].unique().tolist())
        else:
            grid = np.quantile(data[v], np.linspace(0, 1, GRID_POINTS))
            splits[v] = np.unique(grid).tolist()
    frames: list[pd.DataFrame] = []
    for vars_, vtype in [(nums, "numerical"), (cats, "categorical")]:
        if vars_:
            prof = explainer.model_profile(
                variables=vars_,
                type=kind,
                variable_type=vtype,
                variable_splits=splits if vtype == "numerical" and splits else None,
                N=PROFILE_ROWS,
                random_state=RANDOM_STATE,
                verbose=False,
            )
            frames.append(prof.result)
    return pd.concat(frames, ignore_index=True)


def partial_dependence(explainer: Any, variables: list[str]) -> pd.DataFrame:
    """Partial dependence profiles for ``variables`` as a tidy frame."""
    return _profiles(explainer, variables, "partial")


def mean_abs_shap(
    explainer: Any,
    X: pd.DataFrame,
    n_obs: int = 30,
    B: int = 10,
    random_state: int = 1209,
) -> pd.DataFrame:
    """
    Global SHAP importance: mean absolute SHAP value per feature.

    dalex computes SHAP one observation at a time (``B`` random orderings each), so this
    averages ``|contribution|`` over ``n_obs`` random rows of ``X``.
    """
    sample = X.sample(n=min(n_obs, len(X)), random_state=random_state)
    frames: list[pd.DataFrame] = []
    for i in range(len(sample)):
        res = explainer.predict_parts(
            sample.iloc[[i]], type="shap", B=B, random_state=random_state
        ).result
        frames.append(res[["variable_name", "contribution"]])
    contrib = pd.concat(frames)
    mean_abs = cast(
        pd.DataFrame,
        contrib.assign(abs_contribution=contrib["contribution"].abs())
        .groupby("variable_name", as_index=False)["abs_contribution"]
        .mean(),
    )
    out = mean_abs.rename(columns={"variable_name": "variable"})
    return out.sort_values("abs_contribution", ascending=False).reset_index(drop=True)


def importance_comparison(
    permutation: pd.DataFrame, shap_imp: pd.DataFrame
) -> pd.DataFrame:
    """
    One table of both importance measures per feature, ranked by mean |SHAP|.

    ``permutation`` comes from :func:`top_features` (RMSE after permuting the feature)
    and ``shap_imp`` from :func:`mean_abs_shap` (£/m²).
    """
    merged = shap_imp.merge(permutation, on="variable", how="outer")
    merged = merged.rename(
        columns={
            "abs_contribution": "mean_abs_shap",
            "dropout_loss": "permutation_rmse",
        }
    )
    return merged.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def shap_observation(
    explainer: Any, row: pd.DataFrame, B: int = 25, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, float, float]:
    """
    Dalex SHAP decomposition of one observation (one-row frame ``row``).

    Contributions are measured from the average prediction over the explainer's
    data, averaged over ``B`` random feature orderings. Returns the contributions
    (columns ``variable`` as "name = value" and ``contribution``), the average
    prediction (intercept) and the model's prediction for ``row``.
    """
    res = explainer.predict_parts(
        row, type="shap", B=B, random_state=random_state
    ).result
    names = ["intercept", "prediction"]
    special = res["variable"].isin(names) | res["variable_name"].isin(names)
    feats = (
        res[~special]
        .groupby("variable", as_index=False)["contribution"]
        .mean()
        .sort_values("contribution")
    )
    feats["variable"] = feats["variable"].str.replace(r"\.0$", "", regex=True)
    # Every ordering's contributions sum to prediction - average prediction, so
    # the average prediction follows from the prediction and the contributions.
    pred = float(np.asarray(explainer.predict(row))[0])
    base = pred - float(feats["contribution"].sum())
    return feats, base, pred


def calibration_by_group(
    y_true: pd.Series, preds: dict[str, np.ndarray], groups: pd.Series
) -> pd.DataFrame:
    """Number of sales, mean actual and mean predicted price per group."""
    df = pd.DataFrame({"actual": y_true.to_numpy(), "group": groups.to_numpy()})
    for name, pred in preds.items():
        df[name] = pred
    out = df.groupby("group").agg(
        n=("actual", "size"), **{c: (c, "mean") for c in ["actual", *preds]}
    )
    return out.sort_values("n")


def lgbm_learning_curve(
    pipe: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_rows: int = 1_000_000,
    val_frac: float = 0.1,
    extra: float = 2.0,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, dict[str, list[float]]], int]:
    """
    Refit the tuned LGBM with a validation set to record its learning curve.

    A random sample of ``n_rows`` training rows is split into fit and validation parts
    (the test set is not used). The model is trained for ``extra`` times the tuned
    number of trees, so the curve also shows what happens beyond it: a validation curve
    that flattens at the tuned value indicates convergence; one that turns upward while
    the training curve keeps falling indicates overfitting.

    Returns the recorded metrics ({"train"/"validation": {metric: values}}) and the
    tuned number of trees.
    """
    X_s = X.sample(n=min(n_rows, len(X)), random_state=random_state)
    y_s = y.loc[X_s.index]
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_s, y_s, test_size=val_frac, random_state=random_state
    )
    prep = clone(pipe.named_steps["prep"]).fit(X_tr)
    model = clone(pipe.named_steps["model"])
    n_tuned = int(model.get_params()["n_estimators"])
    model.set_params(n_estimators=min(int(n_tuned * extra), 5000))
    Xt_tr, Xt_va = prep.transform(X_tr), prep.transform(X_va)
    model.fit(
        Xt_tr,
        y_tr,
        eval_set=[(Xt_tr, y_tr), (Xt_va, y_va)],
        eval_names=["train", "validation"],
        eval_metric="gamma_deviance",
    )
    # LightGBM's gamma_deviance is a sum over rows: divide by the set size so the
    # training and validation curves (different sizes) are comparable.
    sizes = {"train": len(X_tr), "validation": len(X_va)}
    evals = {
        split: {m: [v / sizes[split] for v in vals] for m, vals in metrics.items()}
        for split, metrics in model.evals_result_.items()
    }
    return evals, n_tuned
